import csv
import math
import os
import random
import sys
from pathlib import Path

import numpy as np

# Must be set before importing the legacy CARLA protobuf modules.
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

PACKAGE_DIR = Path(__file__).resolve().parent
PYTHON_CLIENT_DIR = PACKAGE_DIR.parent
if str(PYTHON_CLIENT_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_CLIENT_DIR))

try:
    from config import CONFIG
except ImportError:
    from .config import CONFIG

from carla.client import VehicleControl, make_carla_client
from carla.settings import CarlaSettings


EPSILON = 1e-6
OBS_BASE_DIM = 13
ACTION_DIM = 3
KMH_TO_MPS = 1.0 / 3.6
MPS_TO_KMH = 3.6


class BoxSpace(object):
    def __init__(self, low, high, shape, dtype=np.float32):
        self.low = np.full(shape, low, dtype=dtype)
        self.high = np.full(shape, high, dtype=dtype)
        self.shape = tuple(shape)
        self.dtype = dtype

    def sample(self):
        return np.random.uniform(self.low, self.high).astype(self.dtype)


def clamp(value, lower, upper):
    return max(lower, min(upper, value))


def normalize_angle(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def resolve_path(path):
    path = Path(path)
    return path if path.is_absolute() or path.exists() else PYTHON_CLIENT_DIR / path


def distance_xy(a, b):
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


def speed_setting_mps(settings, kmh_key, legacy_mps_key):
    if kmh_key in settings:
        return float(settings[kmh_key]) * KMH_TO_MPS
    if legacy_mps_key in settings:
        return float(settings[legacy_mps_key])
    legacy_kmh_key = legacy_mps_key.replace("_mps", "_kmh")
    return float(settings[legacy_kmh_key]) * KMH_TO_MPS


def line_side(point, line_a, line_b):
    ax, ay = line_a
    bx, by = line_b
    px, py = point
    return (bx - ax) * (py - ay) - (by - ay) * (px - ax)


def segment_crosses_goal(p0, p1, goal_line, extension_margin):
    goal_a, goal_b = goal_line
    s0, s1 = line_side(p0, goal_a, goal_b), line_side(p1, goal_a, goal_b)
    if abs(s0) < EPSILON:
        intersection = np.asarray(p0, dtype=np.float32)
    elif s0 * s1 > 0.0 or abs(s0 - s1) < EPSILON:
        return None
    else:
        t = s0 / (s0 - s1)
        if t < -EPSILON or t > 1.0 + EPSILON:
            return None
        p0_array = np.asarray(p0, dtype=np.float32)
        intersection = p0_array + float(t) * (np.asarray(p1, dtype=np.float32) - p0_array)

    goal_a = np.asarray(goal_a, dtype=np.float32)
    goal_b = np.asarray(goal_b, dtype=np.float32)
    goal_vec = goal_b - goal_a
    goal_len = np.linalg.norm(goal_vec)
    if goal_len < EPSILON:
        return None

    projection = float(np.dot(intersection - goal_a, goal_vec) / (goal_len ** 2))
    margin_fraction = extension_margin / goal_len
    return None if projection < -margin_fraction or projection > 1.0 + margin_fraction else intersection


def segment_intersects(a0, a1, b0, b1):
    a0, a1 = np.asarray(a0, dtype=np.float32), np.asarray(a1, dtype=np.float32)
    b0, b1 = np.asarray(b0, dtype=np.float32), np.asarray(b1, dtype=np.float32)
    da, db = a1 - a0, b1 - b0
    denom = da[0] * db[1] - da[1] * db[0]
    if abs(float(denom)) < EPSILON:
        return False
    delta = b0 - a0
    t = (delta[0] * db[1] - delta[1] * db[0]) / denom
    u = (delta[0] * da[1] - delta[1] * da[0]) / denom
    return -EPSILON <= t <= 1.0 + EPSILON and -EPSILON <= u <= 1.0 + EPSILON


def clean_points(points, min_distance):
    cleaned = []
    for point in points:
        if not cleaned or distance_xy(cleaned[-1], point) >= min_distance:
            cleaned.append(point)
    return np.asarray(cleaned, dtype=np.float32)


def cumulative_s(points):
    if len(points) == 0:
        return np.asarray([], dtype=np.float32)
    distances = [0.0]
    for index in range(1, len(points)):
        distances.append(distances[-1] + distance_xy(points[index - 1], points[index]))
    return np.asarray(distances, dtype=np.float32)


def crop_one_lap(points, goal_line, extension_margin):
    crossings = [
        (index, intersection)
        for index in range(1, len(points))
        for intersection in [segment_crosses_goal(points[index - 1], points[index], goal_line, extension_margin)]
        if intersection is not None
    ]
    if len(crossings) < 2:
        raise RuntimeError("track limit needs two goal-line crossings, found {}".format(len(crossings)))

    start_index, start_point = crossings[0]
    end_index, end_point = crossings[-1]
    if end_index <= start_index:
        raise RuntimeError("invalid track-limit goal crossing order")
    return np.asarray([start_point, *points[start_index:end_index], end_point], dtype=np.float32)


def sample_polyline(points, sample_count):
    s_values = cumulative_s(points)
    total = float(s_values[-1])
    if total < EPSILON:
        raise RuntimeError("track limit has zero length")
    targets = np.linspace(0.0, total, sample_count, dtype=np.float32)
    return np.stack([
        np.interp(targets, s_values, points[:, 0]),
        np.interp(targets, s_values, points[:, 1]),
    ], axis=1).astype(np.float32)


class TrackGeometry(object):
    def __init__(self, config):
        self.config = config
        geometry = config["geometry"]
        self.goal_line = tuple(tuple(float(value) for value in point) for point in geometry["goal_line"])
        self.lookahead_distances = tuple(float(v) for v in geometry["lookahead_distances"])
        self.max_speed_mps = speed_setting_mps(geometry, "max_speed_kmh", "max_speed_mps")
        self.attitude_norm_deg = float(geometry["attitude_norm_deg"])

        raw = self._load_limits(resolve_path(config["paths"]["track_limits_csv"]))
        left = clean_points(raw["left"], float(geometry["min_point_distance"]))
        right = clean_points(raw["right"], float(geometry["min_point_distance"]))
        left = crop_one_lap(left, self.goal_line, float(geometry["goal_extension_margin"]))
        right = crop_one_lap(right, self.goal_line, float(geometry["goal_extension_margin"]))

        self.left = sample_polyline(left, int(geometry["resampled_points"]))
        self.right = sample_polyline(right, int(geometry["resampled_points"]))
        if self._mean_pair_distance(self.left, self.right[::-1]) < self._mean_pair_distance(self.left, self.right):
            self.right = self.right[::-1].copy()

        self.center = 0.5 * (self.left + self.right)
        self.s = cumulative_s(self.center)
        self.total_length = float(self.s[-1])
        self.heading = self._compute_headings(self.center)
        self.curvature = self._compute_curvatures()
        self._build_widths()

        mins, maxs = self.center.min(axis=0), self.center.max(axis=0)
        self.position_center = 0.5 * (mins + maxs)
        self.position_scale = max(float(np.max(maxs - mins)) * 0.5, 1.0)
        self.max_width = max(float(np.max(self.track_width)), 1.0)
        self.mean_width = float(np.mean(self.track_width))

    def _load_limits(self, path):
        points = {"left": [], "right": []}
        with path.open("r", newline="") as csv_file:
            for row in csv.DictReader(csv_file):
                side = row.get("side", "").strip().lower()
                if side in points:
                    points[side].append([float(row["x"]), float(row["y"])])
        if len(points["left"]) < 3 or len(points["right"]) < 3:
            raise RuntimeError("track_limits.csv must contain left and right points")
        return points

    @staticmethod
    def _mean_pair_distance(a, b):
        return float(np.mean(np.linalg.norm(a - b, axis=1)))

    @staticmethod
    def _compute_headings(points):
        delta = np.vstack([points[1:], points[-1]]) - np.vstack([points[0], points[:-1]])
        return np.arctan2(delta[:, 1], delta[:, 0]).astype(np.float32)

    def _compute_curvatures(self):
        curvatures = np.zeros(len(self.center), dtype=np.float32)
        for index in range(1, len(self.center) - 1):
            d_heading = normalize_angle(float(self.heading[index + 1] - self.heading[index - 1]))
            curvatures[index] = d_heading / max(float(self.s[index + 1] - self.s[index - 1]), EPSILON)
        return curvatures

    def _build_widths(self):
        normals = np.stack([-np.sin(self.heading), np.cos(self.heading)], axis=1)
        left_sign = 1.0 if float(np.mean(np.sum((self.left - self.center) * normals, axis=1))) >= 0.0 else -1.0
        self.left_normals = (left_sign * normals).astype(np.float32)
        self.left_half_width = np.abs(np.sum((self.left - self.center) * self.left_normals, axis=1))
        self.right_half_width = np.abs(np.sum((self.right - self.center) * self.left_normals, axis=1))
        self.track_width = np.maximum(self.left_half_width + self.right_half_width, 1.0).astype(np.float32)

    def nearest_index(self, x, y):
        deltas = self.center - np.asarray([x, y], dtype=np.float32)
        return int(np.argmin(np.sum(deltas * deltas, axis=1)))

    def index_at_s(self, target_s):
        index = int(np.searchsorted(self.s, clamp(float(target_s), 0.0, self.total_length), side="left"))
        return max(0, min(index, len(self.s) - 1))

    def sample_at_s(self, target_s):
        return self.index_at_s(target_s)

    def lookahead_curvature(self, current_s):
        return max(
            abs(float(self.curvature[self.sample_at_s(current_s + distance)]))
            for distance in self.lookahead_distances)

    def track_state(self, x, y, yaw_rad):
        index = self.nearest_index(x, y)
        delta = np.asarray([x, y], dtype=np.float32) - self.center[index]
        signed_lateral = float(np.dot(delta, self.left_normals[index]))
        return {
            "index": index,
            "s": float(self.s[index]),
            "progress_fraction": float(self.s[index] / max(self.total_length, EPSILON)),
            "signed_lateral": signed_lateral,
            "left_distance": float(self.left_half_width[index] - signed_lateral),
            "right_distance": float(self.right_half_width[index] + signed_lateral),
            "track_width": float(self.track_width[index]),
            "heading_error": normalize_angle(float(self.heading[index]) - yaw_rad),
            "curvature": float(self.curvature[index]),
        }

    def observation(self, vehicle_state):
        x, y, yaw = vehicle_state["x"], vehicle_state["y"], vehicle_state["yaw_rad"]
        track = self.track_state(x, y, yaw)
        width = max(track["track_width"], 1.0)
        cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)
        obs = [
            (x - float(self.position_center[0])) / self.position_scale,
            (y - float(self.position_center[1])) / self.position_scale,
            clamp(vehicle_state["speed_mps"] / self.max_speed_mps, -1.0, 2.0),
            clamp(vehicle_state["pitch_deg"] / self.attitude_norm_deg, -2.0, 2.0),
            clamp(vehicle_state["roll_deg"] / self.attitude_norm_deg, -2.0, 2.0),
            math.sin(yaw), math.cos(yaw), track["progress_fraction"],
            clamp(track["signed_lateral"] / (0.5 * width), -3.0, 3.0),
            clamp(track["left_distance"] / width, -2.0, 2.0),
            clamp(track["right_distance"] / width, -2.0, 2.0),
            math.sin(track["heading_error"]), math.cos(track["heading_error"]),
        ]
        for distance in self.lookahead_distances:
            target_index = self.sample_at_s(track["s"] + distance)
            dx, dy = self.center[target_index] - np.asarray([x, y], dtype=np.float32)
            obs.extend([
                clamp((cos_yaw * dx + sin_yaw * dy) / max(distance, 1.0), -5.0, 5.0),
                clamp((-sin_yaw * dx + cos_yaw * dy) / max(distance, 1.0), -5.0, 5.0),
                clamp(float(self.track_width[target_index]) / self.max_width, 0.0, 2.0),
                clamp(float(self.curvature[target_index]) * 25.0, -5.0, 5.0),
            ])
        return np.asarray(obs, dtype=np.float32), track

    def summary(self):
        return {
            "points": len(self.center),
            "length_m": self.total_length,
            "mean_width_m": self.mean_width,
            "max_width_m": self.max_width,
            "goal_line": self.goal_line,
        }


class CarlaTrackEnv(object):
    def __init__(self, config=None, connect=True):
        self.config = config if config is not None else CONFIG
        self.geometry = TrackGeometry(self.config)
        self.observation_space = BoxSpace(-np.inf, np.inf, (OBS_BASE_DIM + 4 * len(self.geometry.lookahead_distances),))
        self.action_space = BoxSpace(-1.0, 1.0, (ACTION_DIM,))
        self._client_manager = self.client = self.scene = None
        self._step_count = self._stuck_count = self._no_progress_count = 0
        self._previous_position = None
        self._previous_progress_s = self._episode_progress_s = self._best_episode_progress_s = 0.0
        self._previous_collision_total = self._previous_steer = 0.0
        self._best_lap_steps = None
        self._current_player_start = self._current_start_mode = self._current_target_start_s = None
        self._last_observation = None
        self._last_info = {}
        if connect:
            self._ensure_client()

    def _ensure_client(self):
        if self.client is not None:
            return
        carla = self.config["carla"]
        self._client_manager = make_carla_client(carla["host"], carla["port"], carla["timeout"])
        self.client = self._client_manager.__enter__()

    def close(self):
        if self._client_manager is not None:
            self._client_manager.__exit__(None, None, None)
        self._client_manager = self.client = None

    def _make_settings(self):
        carla = self.config["carla"]
        settings = CarlaSettings()
        settings.set(
            SynchronousMode=carla["synchronous_mode"],
            SendNonPlayerAgentsInfo=False,
            NumberOfVehicles=carla["vehicles"],
            NumberOfPedestrians=carla["pedestrians"],
            WeatherId=carla["weather"],
            QualityLevel=carla["quality_level"])
        settings.randomize_seeds()
        return settings

    def _nearest_start_index(self, target_point):
        if self.scene is None or len(self.scene.player_start_spots) == 0:
            raise RuntimeError("CARLA did not return any player_start_spots")
        distances = [
            (float(spot.location.x) - float(target_point[0])) ** 2 +
            (float(spot.location.y) - float(target_point[1])) ** 2
            for spot in self.scene.player_start_spots
        ]
        return int(np.argmin(distances))

    def _select_player_start(self):
        carla = self.config["carla"]
        if carla["player_start"] is not None:
            return int(carla["player_start"]), "fixed", None

        mode = carla.get("player_start_mode", "fixed")
        if mode not in {"track_start", "random_track"}:
            raise ValueError("unknown player_start_mode: {}".format(mode))
        target_s = 0.0 if mode == "track_start" else float(np.random.uniform(0.0, self.geometry.total_length))
        return self._nearest_start_index(self.geometry.center[self.geometry.index_at_s(target_s)]), mode, target_s

    def reset(self, seed=None):
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        self._ensure_client()
        self.scene = self.client.load_settings(self._make_settings())
        player_start, start_mode, target_s = self._select_player_start()
        self._current_player_start, self._current_start_mode = player_start, start_mode
        self._current_target_start_s = target_s
        self.client.start_episode(player_start)
        measurements, _ = self.client.read_data()
        player = measurements.player_measurements
        vehicle_state = self._vehicle_state(player)
        observation, track = self.geometry.observation(vehicle_state)
        if self._current_target_start_s is None:
            self._current_target_start_s = track["s"]
        self._reset_episode_state(player, vehicle_state, track)
        self._last_observation = observation
        self._last_info = self._make_info(vehicle_state, track)
        self._last_info.update({
            "player_start": player_start,
            "player_start_mode": start_mode,
            "target_start_s": self._current_target_start_s,
        })
        return observation, dict(self._last_info)

    def step(self, action):
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if action.shape[0] != ACTION_DIM:
            raise ValueError("expected action shape ({},), got {}".format(ACTION_DIM, action.shape))

        control, action_info = self._action_to_control(action)
        self.client.send_control(control)
        measurements, _ = self.client.read_data()
        self._step_count += 1

        player = measurements.player_measurements
        vehicle_state = self._vehicle_state(player)
        observation, track = self.geometry.observation(vehicle_state)
        reward, terminated, reward_info = self._reward_and_done(player, vehicle_state, track, control, action_info)
        truncated = self._step_count >= int(self.config["training"]["max_steps"])

        info = self._make_info(vehicle_state, track)
        info.update(action_info)
        info.update(reward_info)
        info.update({
            "truncated": truncated,
            "episode_progress_m": self._episode_progress_s,
            "player_start": self._current_player_start,
            "player_start_mode": self._current_start_mode,
            "target_start_s": self._current_target_start_s,
        })
        if truncated and not terminated:
            info["done_reason"] = "max_steps"

        self._previous_position = np.asarray([vehicle_state["x"], vehicle_state["y"]], dtype=np.float32)
        self._previous_progress_s = track["s"]
        self._previous_collision_total = self._collision_total(player)
        self._previous_steer = control.steer
        self._last_observation, self._last_info = observation, info
        return observation, float(reward), bool(terminated), bool(truncated), info

    def _reset_episode_state(self, player, vehicle_state, track):
        self._step_count = self._stuck_count = self._no_progress_count = 0
        self._previous_position = np.asarray([vehicle_state["x"], vehicle_state["y"]], dtype=np.float32)
        self._previous_progress_s = track["s"]
        self._episode_progress_s = 0.0
        self._previous_collision_total = self._collision_total(player)
        self._previous_steer = 0.0

    def _vehicle_state(self, player):
        transform = player.transform
        return {
            "x": float(transform.location.x),
            "y": float(transform.location.y),
            "z": float(transform.location.z),
            "yaw_rad": math.radians(float(transform.rotation.yaw)),
            "pitch_deg": float(transform.rotation.pitch),
            "roll_deg": float(transform.rotation.roll),
            "speed_mps": float(player.forward_speed),
        }

    @staticmethod
    def _collision_total(player):
        return float(player.collision_vehicles + player.collision_pedestrians + player.collision_other)

    def _action_to_control(self, action):
        actions = self.config["actions"]
        steer = clamp(float(action[0]), -1.0, 1.0)
        steer = clamp(steer, self._previous_steer - float(actions["steer_rate_limit"]),
                      self._previous_steer + float(actions["steer_rate_limit"]))
        throttle_raw = 0.5 * (clamp(float(action[1]), -1.0, 1.0) + 1.0)
        brake_raw = 0.5 * (clamp(float(action[2]), -1.0, 1.0) + 1.0)
        throttle_raw = 0.0 if throttle_raw < float(actions["throttle_deadband"]) else throttle_raw
        brake_raw = 0.0 if brake_raw < float(actions["brake_deadband"]) else brake_raw
        throttle, brake = (throttle_raw, 0.0) if throttle_raw >= brake_raw else (0.0, brake_raw)

        control = VehicleControl()
        control.steer = steer
        control.throttle = clamp(throttle, 0.0, 1.0)
        control.brake = clamp(brake, 0.0, 1.0)
        control.hand_brake = False
        control.reverse = False
        return control, {
            "steer": control.steer,
            "throttle": control.throttle,
            "brake": control.brake,
            "raw_throttle": throttle_raw,
            "raw_brake": brake_raw,
            "control_conflict": min(throttle_raw, brake_raw),
        }

    def _progress_metrics(self, track):
        rewards = self.config["rewards"]
        raw_delta = track["s"] - self._previous_progress_s
        delta = self._circular_progress_delta(self._previous_progress_s, track["s"])
        self._episode_progress_s += max(0.0, delta)
        lateral_ratio = abs(track["signed_lateral"]) / (0.5 * max(track["track_width"], 1.0))
        min_edge_distance = min(track["left_distance"], track["right_distance"])
        return {
            "raw_progress_delta": raw_delta,
            "progress_delta": delta,
            "forward_progress": max(0.0, delta),
            "lateral_ratio": lateral_ratio,
            "min_edge_distance": min_edge_distance,
            "best_progress_multiplier": self._best_progress_multiplier(),
        }

    def get_best_lap_steps(self):
        return self._best_lap_steps

    def set_best_lap_steps(self, best_lap_steps):
        self._best_lap_steps = best_lap_steps

    def _lap_time_reward(self, rewards, negative_scale):
        lap_steps = self._step_count
        previous_best = self._best_lap_steps
        if previous_best is None:
            self._best_lap_steps = lap_steps
            return 0.0, lap_steps, 0.0, True

        delta = float(lap_steps - previous_best)
        if lap_steps < previous_best:
            improvement = (previous_best - lap_steps) / max(float(previous_best), EPSILON)
            bonus = float(rewards["best_lap_time_bonus"])
            bonus += float(rewards["best_lap_time_improvement_scale"]) * improvement
            self._best_lap_steps = lap_steps
            return bonus, lap_steps, delta, True

        penalty = float(rewards["slower_lap_time_penalty"]) * (delta / max(float(previous_best), EPSILON))
        penalty = negative_scale * min(penalty, float(rewards["max_slower_lap_time_penalty"]))
        return -penalty, previous_best, delta, False

    def _curve_overspeed(self, speed_mps, track, negative_scale):
        rewards = self.config["rewards"]
        curvature = self.geometry.lookahead_curvature(track["s"])
        straight_speed = max(speed_setting_mps(rewards, "min_speed_kmh", "speed_target_mps"), EPSILON)
        speed_limit = straight_speed / (1.0 + float(rewards["curve_speed_curvature_scale"]) * curvature)
        speed_limit = clamp(
            speed_limit,
            speed_setting_mps(rewards, "curve_speed_min_kmh", "curve_speed_min_mps"),
            straight_speed)
        overspeed_ratio = max(0.0, (float(speed_mps) - speed_limit) / max(speed_limit, EPSILON))
        penalty = min(
            float(rewards["curve_overspeed_penalty"]) * overspeed_ratio ** 2,
            float(rewards["max_curve_overspeed_penalty_per_step"]))
        return negative_scale * penalty, curvature, speed_limit

    def _out_of_bounds_info(self, track, termination):
        margin = float(termination["out_of_bounds_margin_m"])
        left_out, right_out = track["left_distance"] < -margin, track["right_distance"] < -margin
        if left_out and right_out:
            return True, "both"
        if left_out:
            return True, "left"
        if right_out:
            return True, "right"
        return False, ""

    def _update_stuck_count(self, vehicle_state, termination):
        stuck_speed = speed_setting_mps(termination, "stuck_speed_kmh", "stuck_speed_mps")
        if (vehicle_state["speed_mps"] < stuck_speed and
                self._step_count > int(termination["stuck_warmup_steps"])):
            self._stuck_count += 1
        else:
            self._stuck_count = 0
        return self._stuck_count >= int(termination["stuck_steps"])

    def _update_no_progress_count(self, progress_delta, termination):
        if progress_delta >= float(termination["min_progress_delta_m"]):
            self._no_progress_count = 0
        elif self._step_count > int(termination["no_progress_warmup_steps"]):
            self._no_progress_count += 1
        return self._no_progress_count >= int(termination["no_progress_steps"])

    def _goal_status(self, vehicle_state):
        current_position = np.asarray([vehicle_state["x"], vehicle_state["y"]], dtype=np.float32)
        crossed_goal = (
            self._previous_position is not None and
            segment_intersects(self._previous_position, current_position, *self.geometry.goal_line))
        enough_progress = (
            self._episode_progress_s >=
            float(self.config["geometry"]["finish_min_progress_fraction"]) * self.geometry.total_length)
        return crossed_goal, crossed_goal and enough_progress

    def _reward_and_done(self, player, vehicle_state, track, control, action_info):
        rewards, termination = self.config["rewards"], self.config["termination"]
        negative_scale = float(rewards["negative_reward_scale"])
        progress = self._progress_metrics(track)
        delta, forward = progress["progress_delta"], progress["forward_progress"]

        if delta >= 0.0:
            reward = float(rewards["progress_scale"]) * delta
            reward *= progress["best_progress_multiplier"]
            if delta >= float(termination["min_progress_delta_m"]):
                reward += float(rewards["small_forward_bonus"])
        else:
            reward = negative_scale * float(rewards["reverse_progress_scale"]) * delta
        reward -= negative_scale * float(rewards["time_penalty"])
        speed_reward = self._speed_reward(vehicle_state["speed_mps"], negative_scale)
        reward += speed_reward
        curve_penalty, lookahead_curvature, curve_speed_limit_mps = self._curve_overspeed(
            vehicle_state["speed_mps"],
            track,
            negative_scale)
        reward -= curve_penalty

        reward -= negative_scale * float(rewards["lateral_penalty"]) * progress["lateral_ratio"] ** 2 * forward
        attitude = abs(vehicle_state["roll_deg"]) + abs(vehicle_state["pitch_deg"])
        reward -= negative_scale * float(rewards["heading_penalty"]) * abs(math.sin(track["heading_error"])) * forward
        reward -= (
            negative_scale * float(rewards["attitude_penalty"]) *
            attitude / max(self.geometry.attitude_norm_deg, 1.0))
        reward -= negative_scale * float(rewards["steer_change_penalty"]) * abs(control.steer - self._previous_steer)
        reward -= negative_scale * float(rewards["control_conflict_penalty"]) * action_info["control_conflict"]

        collision_delta = self._collision_total(player) - self._previous_collision_total
        collision = collision_delta > float(termination["collision_delta_threshold"])
        out_of_bounds, out_side = self._out_of_bounds_info(track, termination)
        unstable = (
            abs(vehicle_state["roll_deg"]) > float(termination["max_abs_roll_deg"]) or
            abs(vehicle_state["pitch_deg"]) > float(termination["max_abs_pitch_deg"]))
        stuck = self._update_stuck_count(vehicle_state, termination)
        no_progress = self._update_no_progress_count(delta, termination)
        crossed_goal, reached_goal = self._goal_status(vehicle_state)

        lap_fraction = clamp(self._episode_progress_s / max(self.geometry.total_length, EPSILON), 0.0, 1.0)
        unfinished_penalty = negative_scale * float(rewards["unfinished_lap_penalty"]) * (1.0 - lap_fraction)
        lap_time_reward = 0.0
        best_lap_steps = self._best_lap_steps
        lap_time_delta = math.nan
        improved_lap_time = False
        out_of_bounds_speed_penalty = 0.0
        terminated, done_reason = False, "running"
        if reached_goal:
            reward += float(rewards["finish_bonus"])
            lap_time_reward, best_lap_steps, lap_time_delta, improved_lap_time = self._lap_time_reward(
                rewards,
                negative_scale)
            reward += lap_time_reward
            terminated, done_reason = True, "finish"
        elif collision:
            reward -= negative_scale * float(rewards["collision_penalty"]) + unfinished_penalty
            terminated, done_reason = True, "collision"
        elif out_of_bounds or unstable:
            out_of_bounds_speed_penalty = (
                self._out_of_bounds_speed_penalty(vehicle_state["speed_mps"], rewards, negative_scale)
                if out_of_bounds else 0.0)
            reward -= (
                negative_scale * float(rewards["out_of_bounds_penalty"]) +
                out_of_bounds_speed_penalty +
                unfinished_penalty)
            terminated = True
            done_reason = "unstable"
            if out_of_bounds and not unstable:
                done_reason = "out_of_bounds_{}".format(out_side) if out_side else "out_of_bounds"
        elif stuck:
            reward -= negative_scale * float(rewards["stuck_penalty"]) + unfinished_penalty
            terminated, done_reason = True, "stuck"
        elif no_progress:
            reward -= negative_scale * float(rewards["no_progress_penalty"]) + unfinished_penalty
            terminated, done_reason = True, "no_progress"

        self._best_episode_progress_s = max(self._best_episode_progress_s, self._episode_progress_s)
        return reward, terminated, {
            **{key: progress[key] for key in (
                "raw_progress_delta", "progress_delta", "lateral_ratio",
                "min_edge_distance", "best_progress_multiplier")},
            "reached_goal": reached_goal,
            "collision": collision,
            "out_of_bounds": out_of_bounds,
            "out_of_bounds_side": out_side,
            "unstable": unstable,
            "stuck": stuck,
            "no_progress": no_progress,
            "no_progress_count": self._no_progress_count,
            "best_episode_progress_m": self._best_episode_progress_s,
            "speed_reward": speed_reward,
            "lap_time_reward": lap_time_reward,
            "best_lap_time": best_lap_steps if best_lap_steps is not None else math.nan,
            "lap_time_delta": lap_time_delta,
            "improved_lap_time": improved_lap_time,
            "lookahead_curvature": lookahead_curvature,
            "curve_speed_limit_kmh": curve_speed_limit_mps * MPS_TO_KMH,
            "curve_overspeed_penalty": curve_penalty,
            "out_of_bounds_speed_penalty": out_of_bounds_speed_penalty,
            "crossed_goal": crossed_goal,
            "lap_fraction": lap_fraction,
            "unfinished_penalty": unfinished_penalty if terminated and not reached_goal else 0.0,
            "done_reason": done_reason,
        }

    def _best_progress_multiplier(self):
        rewards = self.config["rewards"]
        if self._best_episode_progress_s <= float(rewards["best_progress_warmup_m"]):
            return 1.0
        min_multiplier = float(rewards["best_progress_min_multiplier"])
        progress_ratio = clamp(self._episode_progress_s / max(self._best_episode_progress_s, EPSILON), 0.0, 1.0)
        return min_multiplier + (1.0 - min_multiplier) * progress_ratio

    def _speed_reward(self, speed_mps, negative_scale):
        rewards = self.config["rewards"]
        min_speed = speed_setting_mps(rewards, "min_speed_kmh", "speed_target_mps")
        if float(speed_mps) >= max(min_speed, EPSILON):
            return float(rewards["min_speed_bonus"])
        return -negative_scale * float(rewards["low_speed_penalty"])

    def _out_of_bounds_speed_penalty(self, speed_mps, rewards, negative_scale):
        penalty = float(speed_mps) * MPS_TO_KMH * float(rewards["out_of_bounds_speed_penalty_per_kmh"])
        penalty = min(penalty, float(rewards["max_out_of_bounds_speed_penalty"]))
        return negative_scale * penalty

    def _circular_progress_delta(self, previous_s, current_s):
        delta = float(current_s) - float(previous_s)
        half_length = 0.5 * self.geometry.total_length
        if delta < -half_length:
            delta += self.geometry.total_length
        elif delta > half_length:
            delta -= self.geometry.total_length
        return delta

    def _make_info(self, vehicle_state, track):
        return {
            "x": vehicle_state["x"],
            "y": vehicle_state["y"],
            "speed_mps": vehicle_state["speed_mps"],
            "progress": track["progress_fraction"],
            "track_s": track["s"],
            "signed_lateral": track["signed_lateral"],
            "left_distance": track["left_distance"],
            "right_distance": track["right_distance"],
            "min_edge_distance": min(track["left_distance"], track["right_distance"]),
            "track_width": track["track_width"],
            "heading_error": track["heading_error"],
            "lap_time": self._step_count,
            "done_reason": "running",
            "track_out_distance": max(0.0, -track["left_distance"], -track["right_distance"]),
        }


def main():
    geometry = TrackGeometry(CONFIG)
    print("Track geometry loaded:")
    for key, value in sorted(geometry.summary().items()):
        print("  {}: {}".format(key, value))
    print("Observation dim:", OBS_BASE_DIM + 4 * len(geometry.lookahead_distances))
    print("Action dim:", ACTION_DIM)


if __name__ == "__main__":
    main()
