#!/usr/bin/env python3

from __future__ import print_function

import csv
import logging
import math
import os
import time

# Must be set before importing the legacy CARLA protobuf modules.
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

from carla.client import make_carla_client, VehicleControl
from carla.settings import CarlaSettings
from carla.tcp import TCPConnectionError
from carla.util import print_over_same_line


CONFIG = {
    # CARLA / route
    'host': 'localhost',
    'port': 2000,
    'waypoints_csv': './waypoints_28_05.csv',
    'quality_level': 'Low',
    'vehicles': 0,
    'pedestrians': 0,
    'weather': 1,
    'player_start': None,
    'max_frames': 400000,
    'synchronous_mode': False,
    'debug': False,

    # RaceTrack lap timer. Goal line from the PPO RaceTrack geometry.
    'finish_line': ((-187.0, -12.0), (-174.0, -12.0)),
    'finish_zone_half_width_m': 2.5,
    'finish_zone_extension_m': 2.5,
    'lap_min_distance_m': 200.0,

    # Time attack speed planning
    'mu': 0.97,
    'speed_safety': 1,
    'max_speed_kmh': 200.0,
    'max_decel_mps2': 5.0,
    'max_accel_mps2': 16.0,
    'max_throttle': 1.0,
    'max_brake': 1.0,
    'min_curve_speed_kmh': 95.0,
    'use_recorded_speed_limit': False,
    'recorded_speed_margin_kmh': 8.0,

    # Vehicle / lateral control
    'wheelbase': 2.875,
    'max_steer_angle_deg': 70.0,
    'max_steer': 1.0,
    'steer_rate_limit': 0.08,
    'pure_pursuit_weight': 0.72,
    'stanley_weight': 0.28,
    'stanley_gain': 0.85,
    'stanley_softening_mps': 8.0,
    'invert_steer': True,

    # Waypoint tracking
    'filter_distance': 0.5,
    'reached_distance': 2.0,
    'stop_distance': 3.0,
    'loop_waypoints': True,
    'route_laps': 4,
    'loop_join_distance': 180.0,
    'loop_min_distance_m': 200.0,
    'lookahead_base': 4.0,
    'lookahead_speed_gain': 0.35,
    'lookahead_min': 6.0,
    'lookahead_max': 25.0,
    'nearest_search_back': 8,
    'nearest_search_forward': 90,
    'curvature_smoothing_window': 6,

    # Dynamic safety trims from available CARLA measurements
    'roll_slowdown_deg': 8.0,
    'pitch_slowdown_deg': 10.0,
    'dynamic_slowdown_floor': 0.72,
    'lateral_accel_margin': 0.98,

    # Longitudinal control
    'cruise_throttle': 0.38,
    'throttle_gain': 0.18,
    'brake_gain': 0.22,
    'full_throttle_error_mps': 2.0,
    'brake_deadband_mps': 0.25,
}

GRAVITY = 9.81
EPSILON = 1e-6


def clamp(value, lower, upper):
    return max(lower, min(upper, value))


def normalize_angle(angle):
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


def distance_xy(a, b):
    return math.hypot(a['x'] - b['x'], a['y'] - b['y'])


def resolve_path(path):
    if os.path.isabs(path) or os.path.exists(path):
        return path
    script_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(script_dir, path)


def kmh_to_mps(speed_kmh):
    return speed_kmh / 3.6


def mps_to_kmh(speed_mps):
    return speed_mps * 3.6


def format_lap_time(seconds):
    if seconds <= 0.0:
        return '00:00.000'
    minutes = int(seconds // 60.0)
    remainder = seconds - minutes * 60.0
    return '{:02d}:{:06.3f}'.format(minutes, remainder)


class LapTimer(object):
    def __init__(
            self,
            finish_line=((-187.0, -12.0), (-174.0, -12.0)),
            zone_half_width_m=2.5,
            zone_extension_m=2.5,
            min_lap_distance_m=200.0):
        self._finish_a = tuple(float(value) for value in finish_line[0])
        self._finish_b = tuple(float(value) for value in finish_line[1])
        self._zone_half_width_m = float(zone_half_width_m)
        self._zone_extension_m = float(zone_extension_m)
        self._min_lap_distance_m = float(min_lap_distance_m)
        self._started = False
        self._inside_zone = False
        self._lap_count = 0
        self._lap_start_time = None
        self._lap_distance_m = 0.0
        self._last_position = None
        self._last_times = []

    def update(self, x, y):
        now = time.time()
        position = (float(x), float(y))
        inside_zone = self._is_inside_finish_zone(position)

        if self._started and self._last_position is not None:
            self._lap_distance_m += math.hypot(
                position[0] - self._last_position[0],
                position[1] - self._last_position[1])

        if inside_zone and not self._inside_zone:
            if not self._started:
                self._started = True
                self._lap_start_time = now
                self._lap_distance_m = 0.0
            elif self._lap_distance_m >= self._min_lap_distance_m:
                self._last_times.append(now - self._lap_start_time)
                self._lap_count += 1
                self._lap_start_time = now
                self._lap_distance_m = 0.0

        self._inside_zone = inside_zone
        self._last_position = position

    def get_lap_count(self):
        return self._lap_count

    def get_elapsed(self):
        if not self._started:
            return 0.0
        return time.time() - self._lap_start_time

    def get_last_times(self, n=3):
        return self._last_times[-n:]

    def is_started(self):
        return self._started

    def _is_inside_finish_zone(self, position):
        ax, ay = self._finish_a
        bx, by = self._finish_b
        px, py = position
        dx = bx - ax
        dy = by - ay
        length = math.hypot(dx, dy)
        if length < EPSILON:
            return False

        along = ((px - ax) * dx + (py - ay) * dy) / length
        distance = abs((px - ax) * dy - (py - ay) * dx) / length
        return (
            -self._zone_extension_m <= along <= length + self._zone_extension_m and
            distance <= self._zone_half_width_m)


def render_hud(lap_timer, state, waypoint_index, total_waypoints, target_index):
    status = 'RUN' if lap_timer.is_started() else 'WAIT_META'
    current_lap = lap_timer.get_lap_count() + (1 if lap_timer.is_started() else 0)
    last_times = lap_timer.get_last_times(3)
    if last_times:
        last_times_text = ', '.join(format_lap_time(value) for value in last_times)
    else:
        last_times_text = '--'

    message = (
        'Timer {status} | lap {lap} | partial {partial} | '
        'speed {speed:.1f} km/h | pos X {x:.2f} Y {y:.2f} | '
        'nearest wp {wp}/{total} target {target} | last3 [{last_times}]')
    print_over_same_line(message.format(
        status=status,
        lap=current_lap,
        partial=format_lap_time(lap_timer.get_elapsed()),
        speed=mps_to_kmh(state['speed_mps']),
        x=state['x'],
        y=state['y'],
        wp=waypoint_index,
        total=total_waypoints,
        target=target_index,
        last_times=last_times_text))


def load_waypoints(filename, min_distance):
    filename = resolve_path(filename)
    waypoints = []
    with open(filename, 'r') as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            waypoint = {
                'x': float(row['x']),
                'y': float(row['y']),
                'yaw': float(row.get('yaw', 0.0)),
                'speed_kmh': abs(float(row.get('speed_kmh', 0.0))),
            }
            if not waypoints or distance_xy(waypoints[-1], waypoint) >= min_distance:
                waypoints.append(waypoint)

    if len(waypoints) < 3:
        raise RuntimeError('need at least three waypoints after filtering')
    return waypoints, filename


def clone_waypoint(waypoint):
    return {
        'x': waypoint['x'],
        'y': waypoint['y'],
        'yaw': waypoint['yaw'],
        'speed_kmh': waypoint['speed_kmh'],
    }


def route_length(waypoints):
    return sum(
        distance_xy(waypoints[index - 1], waypoints[index])
        for index in range(1, len(waypoints)))


def find_loop_end_index(waypoints, join_distance, min_distance):
    start = waypoints[0]
    distance_from_start = 0.0
    best_index = None
    best_distance = None

    for index in range(1, len(waypoints)):
        distance_from_start += distance_xy(waypoints[index - 1], waypoints[index])
        if distance_from_start < min_distance:
            continue

        distance_to_start = distance_xy(start, waypoints[index])
        if distance_to_start > join_distance:
            continue
        if best_distance is None or distance_to_start < best_distance:
            best_index = index
            best_distance = distance_to_start

    return best_index, best_distance


def build_looped_waypoints(waypoints, config):
    if not config['loop_waypoints']:
        return waypoints

    laps = max(1, int(config['route_laps']))
    loop_end_index, join_distance = find_loop_end_index(
        waypoints,
        config['loop_join_distance'],
        config['loop_min_distance_m'])
    if loop_end_index is None:
        logging.warning(
            'waypoints do not return within %.1f m of the start; route stays open',
            config['loop_join_distance'])
        return waypoints

    base_loop = waypoints[:loop_end_index + 1]
    if len(base_loop) < 3:
        logging.warning('detected loop is too short; route stays open')
        return waypoints

    loop_length = route_length(base_loop)
    logging.info(
        'closed waypoint loop at index %d: %.1f m lap, %.2f m join to start',
        loop_end_index,
        loop_length,
        join_distance)
    if laps == 1:
        return base_loop

    loop_segment = base_loop[:-1]
    looped = []
    for _lap in range(laps):
        looped.extend(clone_waypoint(waypoint) for waypoint in loop_segment)
    logging.info(
        'expanded waypoint loop to %d laps (%d waypoints)',
        laps,
        len(looped))
    return looped


def path_heading(waypoints, index):
    if index <= 0:
        dx = waypoints[1]['x'] - waypoints[0]['x']
        dy = waypoints[1]['y'] - waypoints[0]['y']
    elif index >= len(waypoints) - 1:
        dx = waypoints[-1]['x'] - waypoints[-2]['x']
        dy = waypoints[-1]['y'] - waypoints[-2]['y']
    else:
        dx = waypoints[index + 1]['x'] - waypoints[index - 1]['x']
        dy = waypoints[index + 1]['y'] - waypoints[index - 1]['y']
    return math.atan2(dy, dx)


def signed_curvature(p0, p1, p2):
    ax = p1['x'] - p0['x']
    ay = p1['y'] - p0['y']
    bx = p2['x'] - p1['x']
    by = p2['y'] - p1['y']
    cx = p2['x'] - p0['x']
    cy = p2['y'] - p0['y']
    a = math.hypot(ax, ay)
    b = math.hypot(bx, by)
    c = math.hypot(cx, cy)
    if a * b * c < EPSILON:
        return 0.0
    cross = ax * cy - ay * cx
    return 2.0 * cross / (a * b * c)


def smooth_curvatures(curvatures, window):
    if window <= 0:
        return curvatures
    smoothed = []
    for index in range(len(curvatures)):
        start = max(0, index - window)
        end = min(len(curvatures), index + window + 1)
        values = curvatures[start:end]
        smoothed.append(sum(values) / float(len(values)))
    return smoothed


def preprocess_waypoints(waypoints, config):
    total_s = 0.0
    waypoints[0]['s'] = 0.0
    for index in range(1, len(waypoints)):
        total_s += distance_xy(waypoints[index - 1], waypoints[index])
        waypoints[index]['s'] = total_s

    raw_curvatures = []
    for index in range(len(waypoints)):
        if index == 0 or index == len(waypoints) - 1:
            raw_curvatures.append(0.0)
        else:
            raw_curvatures.append(
                signed_curvature(
                    waypoints[index - 1],
                    waypoints[index],
                    waypoints[index + 1]))

    curvatures = smooth_curvatures(
        raw_curvatures,
        config['curvature_smoothing_window'])
    for index, waypoint in enumerate(waypoints):
        waypoint['heading_rad'] = path_heading(waypoints, index)
        waypoint['curvature'] = curvatures[index]

    speed_profile = build_speed_profile(waypoints, config)
    for waypoint, speed_mps in zip(waypoints, speed_profile):
        waypoint['target_speed_mps'] = speed_mps


def build_speed_profile(waypoints, config):
    max_speed_mps = kmh_to_mps(config['max_speed_kmh'])
    min_curve_speed_mps = kmh_to_mps(config['min_curve_speed_kmh'])
    grip_accel = max(0.1, config['mu'] * GRAVITY)
    raw_limits = []

    for waypoint in waypoints:
        curvature = abs(waypoint['curvature'])
        if curvature < 1e-5:
            speed_mps = max_speed_mps
        else:
            speed_mps = math.sqrt(grip_accel / curvature) * config['speed_safety']
            speed_mps = clamp(speed_mps, min_curve_speed_mps, max_speed_mps)

        if config['use_recorded_speed_limit'] and waypoint['speed_kmh'] > 0.0:
            recorded_limit = kmh_to_mps(
                waypoint['speed_kmh'] + config['recorded_speed_margin_kmh'])
            speed_mps = min(speed_mps, recorded_limit)

        raw_limits.append(speed_mps)

    profile = list(raw_limits)
    profile[-1] = min(profile[-1], 0.0)

    for index in range(len(profile) - 2, -1, -1):
        ds = max(EPSILON, waypoints[index + 1]['s'] - waypoints[index]['s'])
        braking_limit = math.sqrt(
            profile[index + 1] ** 2 + 2.0 * config['max_decel_mps2'] * ds)
        profile[index] = min(profile[index], braking_limit)

    profile[0] = min(profile[0], 0.0)
    for index in range(1, len(profile)):
        ds = max(EPSILON, waypoints[index]['s'] - waypoints[index - 1]['s'])
        accel_limit = math.sqrt(
            profile[index - 1] ** 2 + 2.0 * config['max_accel_mps2'] * ds)
        profile[index] = min(profile[index], accel_limit)

    return profile


def make_carla_settings(config):
    settings = CarlaSettings()
    settings.set(
        SynchronousMode=config['synchronous_mode'],
        SendNonPlayerAgentsInfo=False,
        NumberOfVehicles=config['vehicles'],
        NumberOfPedestrians=config['pedestrians'],
        WeatherId=config['weather'],
        QualityLevel=config['quality_level'])
    settings.randomize_seeds()
    return settings


def nearest_start_index(scene, first_waypoint):
    best_index = 0
    best_distance = None
    for index, start in enumerate(scene.player_start_spots):
        dx = start.location.x - first_waypoint['x']
        dy = start.location.y - first_waypoint['y']
        distance = math.hypot(dx, dy)
        if best_distance is None or distance < best_distance:
            best_index = index
            best_distance = distance
    return best_index, best_distance


def current_state(player_measurements):
    transform = player_measurements.transform
    acceleration = player_measurements.acceleration
    return {
        'x': transform.location.x,
        'y': transform.location.y,
        'yaw_rad': math.radians(transform.rotation.yaw),
        'pitch_deg': transform.rotation.pitch,
        'roll_deg': transform.rotation.roll,
        'speed_mps': max(0.0, player_measurements.forward_speed),
        'accel_x': acceleration.x,
        'accel_y': acceleration.y,
        'accel_z': acceleration.z,
    }


def nearest_waypoint_index(state, waypoints, current_index, config):
    start = max(0, current_index - config['nearest_search_back'])
    end = min(
        len(waypoints) - 1,
        current_index + config['nearest_search_forward'])
    best_index = current_index
    best_distance = None
    for index in range(start, end + 1):
        dx = waypoints[index]['x'] - state['x']
        dy = waypoints[index]['y'] - state['y']
        distance = dx * dx + dy * dy
        if best_distance is None or distance < best_distance:
            best_index = index
            best_distance = distance
    return max(current_index, best_index)


def advance_waypoint_index(state, waypoints, current_index, config):
    nearest_index = nearest_waypoint_index(state, waypoints, current_index, config)
    while nearest_index < len(waypoints) - 1:
        waypoint = waypoints[nearest_index]
        distance = math.hypot(waypoint['x'] - state['x'], waypoint['y'] - state['y'])
        if distance > config['reached_distance']:
            break
        nearest_index += 1
    return nearest_index


def index_at_distance(waypoints, start_index, lookahead_distance):
    target_s = waypoints[start_index]['s'] + lookahead_distance
    index = start_index
    while index < len(waypoints) - 1 and waypoints[index]['s'] < target_s:
        index += 1
    return index


def dynamic_lookahead(state, config):
    lookahead = (
        config['lookahead_base'] +
        config['lookahead_speed_gain'] * state['speed_mps'])
    return clamp(lookahead, config['lookahead_min'], config['lookahead_max'])


def cross_track_error(state, waypoint):
    dx = state['x'] - waypoint['x']
    dy = state['y'] - waypoint['y']
    heading = waypoint['heading_rad']
    return -math.sin(heading) * dx + math.cos(heading) * dy


def pure_pursuit_angle(state, target, lookahead_distance, config):
    dx = target['x'] - state['x']
    dy = target['y'] - state['y']
    cos_yaw = math.cos(state['yaw_rad'])
    sin_yaw = math.sin(state['yaw_rad'])
    local_y = -sin_yaw * dx + cos_yaw * dy
    curvature = 2.0 * local_y / max(lookahead_distance ** 2, EPSILON)
    return math.atan(config['wheelbase'] * curvature)


def stanley_angle(state, nearest, cte, config):
    heading_error = normalize_angle(nearest['heading_rad'] - state['yaw_rad'])
    cte_term = math.atan2(
        config['stanley_gain'] * cte,
        state['speed_mps'] + config['stanley_softening_mps'])
    return heading_error + cte_term


def steering_control(state, nearest, target, lookahead_distance,
                     previous_steer, config):
    cte = cross_track_error(state, nearest)
    pure_angle = pure_pursuit_angle(state, target, lookahead_distance, config)
    stanley = stanley_angle(state, nearest, cte, config)
    desired_angle = (
        config['pure_pursuit_weight'] * pure_angle +
        config['stanley_weight'] * stanley)

    max_angle = math.radians(config['max_steer_angle_deg'])
    steer = -desired_angle / max(max_angle, EPSILON)
    if config['invert_steer']:
        steer = -steer
    steer = clamp(steer, -config['max_steer'], config['max_steer'])

    max_delta = config['steer_rate_limit']
    steer = clamp(steer, previous_steer - max_delta, previous_steer + max_delta)
    return clamp(steer, -config['max_steer'], config['max_steer']), cte, desired_angle


def dynamic_speed_scale(state, curvature, config):
    grip_limit = max(0.1, config['mu'] * GRAVITY * config['lateral_accel_margin'])
    lateral_accel = state['speed_mps'] ** 2 * abs(curvature)
    scale = 1.0

    if lateral_accel > grip_limit:
        scale = min(scale, math.sqrt(grip_limit / max(lateral_accel, EPSILON)))

    roll_ratio = abs(state['roll_deg']) / max(config['roll_slowdown_deg'], EPSILON)
    pitch_ratio = abs(state['pitch_deg']) / max(config['pitch_slowdown_deg'], EPSILON)
    attitude_ratio = max(roll_ratio, pitch_ratio)
    if attitude_ratio > 1.0:
        scale = min(scale, 1.0 / attitude_ratio)

    return clamp(scale, config['dynamic_slowdown_floor'], 1.0), lateral_accel


def reference_speed(waypoints, current_index, target_index, state, config):
    end = min(len(waypoints) - 1, max(current_index, target_index))
    planned_speed = min(
        waypoint['target_speed_mps']
        for waypoint in waypoints[current_index:end + 1])
    curvature = max(
        abs(waypoint['curvature'])
        for waypoint in waypoints[current_index:end + 1])
    scale, lateral_accel = dynamic_speed_scale(state, curvature, config)
    return planned_speed * scale, lateral_accel, curvature


def longitudinal_control(state, target_speed_mps, config):
    speed_error = target_speed_mps - state['speed_mps']

    if speed_error >= config['full_throttle_error_mps']:
        return config['max_throttle'], 0.0

    if speed_error >= -config['brake_deadband_mps']:
        throttle = config['cruise_throttle'] + config['throttle_gain'] * max(0.0, speed_error)
        return clamp(throttle, 0.0, config['max_throttle']), 0.0

    brake = config['brake_gain'] * (-speed_error - config['brake_deadband_mps'])
    return 0.0, clamp(brake, 0.0, config['max_brake'])


def build_control(state, waypoints, current_index, target_index,
                  previous_steer, config):
    lookahead = dynamic_lookahead(state, config)
    nearest = waypoints[current_index]
    target = waypoints[target_index]
    steer, cte, steer_angle = steering_control(
        state, nearest, target, lookahead, previous_steer, config)
    target_speed_mps, lateral_accel, curvature = reference_speed(
        waypoints, current_index, target_index, state, config)
    throttle, brake = longitudinal_control(state, target_speed_mps, config)

    control = VehicleControl()
    control.steer = steer
    control.throttle = throttle
    control.brake = brake
    control.hand_brake = False
    control.reverse = False

    debug = {
        'lookahead': lookahead,
        'cte': cte,
        'steer_angle_deg': math.degrees(steer_angle),
        'target_speed_mps': target_speed_mps,
        'lateral_accel': lateral_accel,
        'curvature': curvature,
    }
    return control, debug


def stop_control(config):
    control = VehicleControl()
    control.steer = 0.0
    control.throttle = 0.0
    control.brake = config['max_brake']
    control.hand_brake = False
    control.reverse = False
    return control


def run(config):
    waypoints, filename = load_waypoints(
        config['waypoints_csv'],
        config['filter_distance'])
    waypoints = build_looped_waypoints(waypoints, config)
    preprocess_waypoints(waypoints, config)

    logging.info('loaded %d waypoints from %s', len(waypoints), filename)
    logging.info(
        'route length %.1f m, max planned speed %.1f km/h, mu %.2f',
        waypoints[-1]['s'],
        max(mps_to_kmh(wp['target_speed_mps']) for wp in waypoints),
        config['mu'])
    finish_a, finish_b = config['finish_line']
    logging.info(
        'lap timer finish line: (%.1f, %.1f) to (%.1f, %.1f), zone +/- %.1f m',
        finish_a[0],
        finish_a[1],
        finish_b[0],
        finish_b[1],
        config['finish_zone_half_width_m'])

    settings = make_carla_settings(config)

    while True:
        try:
            with make_carla_client(config['host'], config['port']) as client:
                scene = client.load_settings(settings)
                if config['player_start'] is None:
                    player_start, start_distance = nearest_start_index(
                        scene, waypoints[0])
                    logging.info(
                        'using player start %d, %.2f m from first waypoint',
                        player_start,
                        start_distance)
                else:
                    player_start = config['player_start']
                client.start_episode(player_start)

                waypoint_index = 0
                previous_steer = 0.0
                lap_timer = LapTimer(
                    finish_line=config['finish_line'],
                    zone_half_width_m=config['finish_zone_half_width_m'],
                    zone_extension_m=config['finish_zone_extension_m'],
                    min_lap_distance_m=config['lap_min_distance_m'])

                for frame in range(config['max_frames']):
                    measurements, _ = client.read_data()

                    player = measurements.player_measurements
                    state = current_state(player)
                    lap_timer.update(state['x'], state['y'])
                    waypoint_index = advance_waypoint_index(
                        state, waypoints, waypoint_index, config)
                    lookahead = dynamic_lookahead(state, config)
                    target_index = index_at_distance(
                        waypoints, waypoint_index, lookahead)

                    distance_to_goal = math.hypot(
                        waypoints[-1]['x'] - state['x'],
                        waypoints[-1]['y'] - state['y'])
                    if (target_index >= len(waypoints) - 1 and
                            distance_to_goal <= config['stop_distance']):
                        client.send_control(stop_control(config))
                        print('\nReached final waypoint.')
                        return

                    control, _debug = build_control(
                        state,
                        waypoints,
                        waypoint_index,
                        target_index,
                        previous_steer,
                        config)
                    previous_steer = control.steer
                    client.send_control(control)

                    render_hud(
                        lap_timer,
                        state,
                        waypoint_index,
                        len(waypoints) - 1,
                        target_index)

                print('\nStopped after max frames.')
                return

        except TCPConnectionError as error:
            logging.error(error)
            time.sleep(1)


def main():
    log_level = logging.DEBUG if CONFIG['debug'] else logging.INFO
    logging.basicConfig(format='%(levelname)s: %(message)s', level=log_level)
    logging.info('listening to server %s:%s', CONFIG['host'], CONFIG['port'])
    run(CONFIG)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\nCancelled by user. Bye!')
