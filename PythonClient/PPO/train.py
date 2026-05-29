import argparse
import copy
import csv
import math
import pprint
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch


PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if __package__ in {None, ""}:
    from buffer import RolloutBuffer
    from carla_track_env import CarlaTrackEnv
    from config import CONFIG
    from logic import PPOLogic
    from network import ActorCritic
else:
    from .buffer import RolloutBuffer
    from .carla_track_env import CarlaTrackEnv
    from .config import CONFIG
    from .logic import PPOLogic
    from .network import ActorCritic


BOOL_METRICS = (
    "reached_goal",
    "collision",
    "out_of_bounds",
    "stuck",
    "no_progress",
    "unstable",
    "improved_lap_time",
)
STATE_FLOAT_METRICS = (
    ("progress", 0.0),
    ("episode_progress_m", 0.0),
    ("progress_delta", 0.0),
    ("raw_progress_delta", 0.0),
    ("lap_fraction", 0.0),
    ("unfinished_penalty", 0.0),
    ("lap_time", None),
    ("track_out_distance", 0.0),
    ("x", math.nan),
    ("y", math.nan),
    ("speed_mps", math.nan),
    ("signed_lateral", math.nan),
    ("left_distance", math.nan),
    ("right_distance", math.nan),
    ("min_edge_distance", math.nan),
    ("lateral_ratio", math.nan),
    ("best_progress_multiplier", math.nan),
    ("best_episode_progress_m", math.nan),
    ("speed_reward", math.nan),
    ("lap_time_reward", 0.0),
    ("best_lap_time", math.nan),
    ("lap_time_delta", math.nan),
    ("lookahead_curvature", math.nan),
    ("curve_speed_limit_kmh", math.nan),
    ("curve_overspeed_penalty", 0.0),
    ("out_of_bounds_speed_penalty", 0.0),
    ("heading_error", math.nan),
)
ACTION_FLOAT_METRICS = (
    ("steer", math.nan),
    ("throttle", math.nan),
    ("brake", math.nan),
    ("target_start_s", math.nan),
)
FLOAT_METRICS = STATE_FLOAT_METRICS + ACTION_FLOAT_METRICS
UPDATE_FIELDS = ("updates", "loss", "actor_loss", "critic_loss", "entropy")
METRIC_FIELDS = [
    "episode", "episode_reward", "episode_length", "terminated", "truncated",
    *BOOL_METRICS, "done_reason", *(name for name, _ in STATE_FLOAT_METRICS),
    "out_of_bounds_side", *(name for name, _ in ACTION_FLOAT_METRICS[:3]),
    "player_start", "target_start_s", *UPDATE_FIELDS,
    "eval_mean_reward", "eval_success_rate", "best_eval_mean_reward",
]


def default_update_stats():
    stats = {key: 0.0 for key in UPDATE_FIELDS}
    stats["updates"] = 0
    return stats


def empty_eval_stats():
    return {"eval_mean_reward": math.nan, "eval_success_rate": math.nan}


def choose_device(device_arg):
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_arg == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Se pidio CUDA, pero CUDA no esta disponible.")
    return torch.device(device_arg)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def next_run_name(runs_dir):
    runs_dir.mkdir(parents=True, exist_ok=True)
    numbers = (
        int(child.name[len("Carla_"):])
        for child in runs_dir.iterdir()
        if child.is_dir() and child.name.startswith("Carla_") and child.name[len("Carla_"):].isdigit()
    )
    return "Carla_{}".format(max(numbers, default=0) + 1)


def make_run_dir(config):
    paths = config["paths"]
    run_dir = Path(paths["runs_dir"]) / (paths["run_name"] or next_run_name(Path(paths["runs_dir"])))
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def config_for_checkpoint(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: config_for_checkpoint(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [config_for_checkpoint(item) for item in value]
    return value


def write_config_snapshot(run_dir, config):
    (run_dir / "config_snapshot.txt").write_text(
        pprint.pformat(config_for_checkpoint(config), width=100),
        encoding="utf-8")


def write_metric(metrics_path, row):
    exists = metrics_path.exists()
    with metrics_path.open("a", newline="", encoding="utf-8") as metrics_file:
        writer = csv.DictWriter(metrics_file, fieldnames=METRIC_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow({field: row.get(field, math.nan) for field in METRIC_FIELDS})


def build_metric_row(
    episode, episode_reward, episode_length, terminated, truncated,
    info, update_stats, eval_stats, best_eval_mean_reward,
):
    row = {
        "episode": episode,
        "episode_reward": episode_reward,
        "episode_length": episode_length,
        "terminated": int(terminated),
        "truncated": int(truncated),
        "done_reason": info.get("done_reason", "max_steps" if truncated else "running"),
        "out_of_bounds_side": info.get("out_of_bounds_side", ""),
        "player_start": info.get("player_start", math.nan),
        "best_eval_mean_reward": best_eval_mean_reward if math.isfinite(best_eval_mean_reward) else math.nan,
        **eval_stats,
        **{key: update_stats[key] for key in UPDATE_FIELDS},
    }
    row.update({key: int(bool(info.get(key, False))) for key in BOOL_METRICS})
    row.update({
        key: float(info.get(key, episode_length if default is None else default))
        for key, default in FLOAT_METRICS
    })
    return row


def save_checkpoint(path, network, ppo, config, episode, best_eval_mean_reward):
    torch.save({
        "episode": episode,
        "model_state_dict": network.state_dict(),
        "optimizer_state_dict": ppo.optimizer.state_dict(),
        "best_eval_mean_reward": best_eval_mean_reward,
        "config": config_for_checkpoint(config),
    }, path)


def load_checkpoint(path, network, ppo, device):
    checkpoint_path = Path(path).expanduser()
    if not checkpoint_path.is_absolute():
        checkpoint_path = Path.cwd() / checkpoint_path
    checkpoint = torch.load(checkpoint_path, map_location=device)
    network.load_state_dict(checkpoint["model_state_dict"])
    if "optimizer_state_dict" in checkpoint:
        ppo.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return {
        "path": checkpoint_path,
        "episode": int(checkpoint.get("episode", 0)),
        "best_eval_mean_reward": float(checkpoint.get("best_eval_mean_reward", -math.inf)),
    }


def assert_finite(name, value):
    values = value if torch.is_tensor(value) else np.asarray(value, dtype=np.float32)
    is_ok = torch.isfinite(values).all().item() if torch.is_tensor(values) else np.isfinite(values).all()
    if not is_ok:
        raise FloatingPointError("{} contiene NaN o infinito.".format(name))


def validate_update_stats(update_stats):
    for name, value in update_stats.items():
        assert_finite(name, value)


def build_agent(env, config, device):
    training = config["training"]
    network = ActorCritic(
        state_dim=env.observation_space.shape[0],
        action_dim=env.action_space.shape[0],
        hidden_dim=int(training["hidden_dim"]),
    ).to(device)
    return network, PPOLogic(
        network=network,
        lr=float(training["lr"]),
        eps=float(training["eps"]),
        gamma=float(training["gamma"]),
        lam=float(training["lam"]),
        value_coef=float(training["value_coef"]),
        entropy_coef=float(training["entropy_coef"]),
        max_grad_norm=float(training["max_grad_norm"]),
        ppo_epochs=int(training["ppo_epochs"]),
        minibatch_size=int(training["minibatch_size"]),
    )


def evaluate_policy(network, env, config):
    training = config["training"]
    rewards, successes = [], []
    best_lap_steps = env.get_best_lap_steps()
    network.eval()
    try:
        for eval_episode in range(int(training["eval_episodes"])):
            observation, _ = env.reset(seed=int(training["seed"]) + 100000 + eval_episode)
            total_reward, reached_goal = 0.0, False
            for _ in range(int(training["max_steps"])):
                action, _, _ = network.get_action(observation, deterministic=True)
                action_np = action.numpy().astype(np.float32)
                assert_finite("eval_action", action_np)
                observation, reward, terminated, truncated, info = env.step(action_np)
                total_reward += float(reward)
                reached_goal = bool(info.get("reached_goal", False))
                if terminated or truncated:
                    break
            rewards.append(total_reward)
            successes.append(float(reached_goal))
    finally:
        env.set_best_lap_steps(best_lap_steps)
        network.train()

    return {
        "eval_mean_reward": float(np.mean(rewards)) if rewards else math.nan,
        "eval_success_rate": float(np.mean(successes)) if successes else math.nan,
    }


def print_run_header(device, run_dir, env, resume_info):
    print("Device: {}".format(device))
    print("Run dir: {}".format(run_dir))
    print("Observation shape: {}".format(env.observation_space.shape))
    print("Action shape: {}".format(env.action_space.shape))
    print("Track length: {:.1f} m".format(env.geometry.total_length))
    print("Track mean width: {:.1f} m".format(env.geometry.mean_width))
    if resume_info is not None:
        print("Resumed from: {}".format(resume_info["path"]))
        print("Checkpoint episode: {}".format(resume_info["episode"]))


def print_episode(episode, reward, elapsed_s, row):
    print(
        "episode={:5d} | reward={:8.2f} | time={:7.2f}s | progress={:6.1f}m | best={:6.1f}m".format(
            episode,
            reward,
            elapsed_s,
            row["episode_progress_m"],
            row["best_episode_progress_m"]))


def train(config=None, resume_path=None):
    config = copy.deepcopy(config if config is not None else CONFIG)
    if resume_path is not None:
        config.setdefault("training", {})["resume_checkpoint"] = str(resume_path)

    training = config["training"]
    set_seed(int(training["seed"]))
    device = choose_device(training["device"])
    run_dir = make_run_dir(config)
    write_config_snapshot(run_dir, config)
    metrics_path = run_dir / "metrics.csv"
    last_model_path = run_dir / "last_model.pt"
    best_model_path = run_dir / "best_model.pt"

    env = CarlaTrackEnv(config=config, connect=True)
    network, ppo = build_agent(env, config, device)
    buffer = RolloutBuffer()
    resume_info = load_checkpoint(resume_path, network, ppo, device) if resume_path else None
    print_run_header(device, run_dir, env, resume_info)

    best_eval_mean_reward = resume_info["best_eval_mean_reward"] if resume_info else -math.inf
    best_selection_score = -math.inf
    update_stats = default_update_stats()
    last_observation, last_done = None, True

    try:
        for episode in range(1, int(training["episodes"]) + 1):
            episode_started = time.perf_counter()
            observation, _ = env.reset(seed=int(training["seed"]) if episode == 1 else None)
            episode_reward, episode_length = 0.0, 0
            terminated, truncated, info = False, False, {}

            for _ in range(int(training["max_steps"])):
                action, logprob, value = network.get_action(observation, deterministic=False)
                action_np = action.numpy().astype(np.float32)
                assert_finite("action", action_np)
                next_observation, reward, terminated, truncated, info = env.step(action_np)
                done = terminated or truncated

                buffer.store(observation, action_np, logprob, reward, done, value)
                episode_reward += float(reward)
                episode_length += 1
                observation = last_observation = next_observation
                last_done = done

                if len(buffer) >= int(training["rollout_steps"]):
                    update_stats = ppo.train_buffer(
                        buffer,
                        last_value=None if done else network.get_value(observation))
                    validate_update_stats(update_stats)
                if done:
                    break
            episode_elapsed_s = time.perf_counter() - episode_started

            evaluated = int(training["eval_every"]) > 0 and episode % int(training["eval_every"]) == 0
            eval_stats = evaluate_policy(network, env, config) if evaluated else empty_eval_stats()
            if eval_stats["eval_mean_reward"] > best_eval_mean_reward:
                best_eval_mean_reward = eval_stats["eval_mean_reward"]

            selection_score = (
                eval_stats["eval_mean_reward"]
                if evaluated and math.isfinite(eval_stats["eval_mean_reward"])
                else episode_reward)
            if selection_score > best_selection_score:
                best_selection_score = selection_score
                save_checkpoint(best_model_path, network, ppo, config, episode, best_eval_mean_reward)
            save_checkpoint(last_model_path, network, ppo, config, episode, best_eval_mean_reward)

            row = build_metric_row(
                episode, episode_reward, episode_length, terminated, truncated,
                info, update_stats, eval_stats, best_eval_mean_reward)
            write_metric(metrics_path, row)
            print_episode(episode, episode_reward, episode_elapsed_s, row)

        if len(buffer) > 0:
            update_stats = ppo.train_buffer(
                buffer,
                last_value=None if last_done else network.get_value(last_observation))
            validate_update_stats(update_stats)
            save_checkpoint(last_model_path, network, ppo, config, int(training["episodes"]), best_eval_mean_reward)
    finally:
        env.close()

    print("Training finished.")
    print("Metrics: {}".format(metrics_path))
    print("Last model: {}".format(last_model_path))
    print("Best model: {}".format(best_model_path))
    return network, ppo


def parse_args():
    parser = argparse.ArgumentParser(description="Entrena PPO en CARLA usando CONFIG de config.py.")
    parser.add_argument("--resume", type=Path, default=None, help="checkpoint .pt para continuar entrenamiento")
    return parser.parse_args()


def main():
    args = parse_args()
    train(CONFIG, resume_path=args.resume)


if __name__ == "__main__":
    main()
