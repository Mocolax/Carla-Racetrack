import argparse
import copy
import csv
import math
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
    from carla_track_env import CarlaTrackEnv
    from config import CONFIG
    from network import ActorCritic
    from train import assert_finite, choose_device, set_seed
else:
    from .carla_track_env import CarlaTrackEnv
    from .config import CONFIG
    from .network import ActorCritic
    from .train import assert_finite, choose_device, set_seed


CSV_FIELDS = (
    "episode",
    "reward",
    "steps",
    "elapsed_s",
    "done_reason",
    "reached_goal",
    "progress",
    "episode_progress_m",
    "best_episode_progress_m",
    "lap_time",
    "speed_mps",
    "curve_speed_limit_kmh",
    "curve_overspeed_penalty",
    "out_of_bounds_speed_penalty",
    "steer",
    "throttle",
    "brake",
)


def resolve_checkpoint(path):
    checkpoint_path = Path(path).expanduser()
    if not checkpoint_path.is_absolute():
        checkpoint_path = Path.cwd() / checkpoint_path
    if not checkpoint_path.exists():
        raise FileNotFoundError("No existe el checkpoint: {}".format(checkpoint_path))
    return checkpoint_path


def build_network(env, config, device):
    training = config["training"]
    return ActorCritic(
        state_dim=env.observation_space.shape[0],
        action_dim=env.action_space.shape[0],
        hidden_dim=int(training["hidden_dim"]),
    ).to(device)


def load_model(checkpoint_path, env, config, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model_config = copy.deepcopy(config)
    saved_config = checkpoint.get("config", {})
    if isinstance(saved_config, dict):
        saved_training = saved_config.get("training", {})
        if "hidden_dim" in saved_training:
            model_config["training"]["hidden_dim"] = saved_training["hidden_dim"]
    network = build_network(env, model_config, device)
    network.load_state_dict(state_dict)
    network.eval()
    return network, checkpoint


def value(info, key, default=math.nan):
    item = info.get(key, default)
    return default if item is None else item


def episode_row(episode, reward, steps, elapsed_s, info):
    return {
        "episode": episode,
        "reward": reward,
        "steps": steps,
        "elapsed_s": elapsed_s,
        "done_reason": info.get("done_reason", "running"),
        "reached_goal": int(bool(info.get("reached_goal", False))),
        "progress": value(info, "progress", 0.0),
        "episode_progress_m": value(info, "episode_progress_m", 0.0),
        "best_episode_progress_m": value(info, "best_episode_progress_m", 0.0),
        "lap_time": value(info, "lap_time"),
        "speed_mps": value(info, "speed_mps"),
        "curve_speed_limit_kmh": value(info, "curve_speed_limit_kmh"),
        "curve_overspeed_penalty": value(info, "curve_overspeed_penalty", 0.0),
        "out_of_bounds_speed_penalty": value(info, "out_of_bounds_speed_penalty", 0.0),
        "steer": value(info, "steer"),
        "throttle": value(info, "throttle"),
        "brake": value(info, "brake"),
    }


def run_episode(network, env, config, episode, deterministic, reset_best_time):
    if reset_best_time:
        env.set_best_lap_steps(None)

    started = time.perf_counter()
    observation, info = env.reset(seed=int(config["training"]["seed"]) + episode)
    total_reward, steps = 0.0, 0

    for _ in range(int(config["training"]["max_steps"])):
        action, _, _ = network.get_action(observation, deterministic=deterministic)
        action_np = action.numpy().astype(np.float32)
        assert_finite("eval_action", action_np)

        observation, reward, terminated, truncated, info = env.step(action_np)
        total_reward += float(reward)
        steps += 1
        if terminated or truncated:
            break

    return episode_row(episode, total_reward, steps, time.perf_counter() - started, info)


def print_episode(row):
    print(
        "eval_ep={:3d} | reward={:9.2f} | time={:7.2f}s | steps={:5d} | "
        "progress={:7.1f}m | done={}".format(
            row["episode"],
            row["reward"],
            row["elapsed_s"],
            row["steps"],
            row["episode_progress_m"],
            row["done_reason"],
        )
    )


def print_summary(rows, checkpoint_path, checkpoint):
    rewards = [row["reward"] for row in rows]
    successes = [row["reached_goal"] for row in rows]
    best_lap = min((row["lap_time"] for row in rows if row["reached_goal"]), default=math.nan)
    print("\nCheckpoint: {}".format(checkpoint_path))
    if "episode" in checkpoint:
        print("Entrenado hasta episodio: {}".format(checkpoint["episode"]))
    print("Reward medio: {:.2f}".format(float(np.mean(rewards)) if rewards else math.nan))
    print("Exito: {:.1f}%".format(100.0 * float(np.mean(successes)) if successes else 0.0))
    print("Mejor vuelta evaluada: {}".format(best_lap if math.isfinite(best_lap) else "sin terminar"))


def write_csv(path, rows):
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows({field: row.get(field, math.nan) for field in CSV_FIELDS} for row in rows)
    print("CSV: {}".format(path))


def evaluate(args):
    config = copy.deepcopy(CONFIG)
    config["training"]["episodes"] = int(args.episodes)
    config["training"]["max_steps"] = int(args.max_steps or config["training"]["max_steps"])
    config["training"]["seed"] = int(args.seed)

    set_seed(int(args.seed))
    device = choose_device(args.device)
    checkpoint_path = resolve_checkpoint(args.checkpoint)

    env = CarlaTrackEnv(config=config, connect=True)
    try:
        network, checkpoint = load_model(checkpoint_path, env, config, device)
        print("Device: {}".format(device))
        print("Observation shape: {}".format(env.observation_space.shape))
        print("Action shape: {}".format(env.action_space.shape))
        print("Track length: {:.1f} m".format(env.geometry.total_length))

        rows = [
            run_episode(
                network=network,
                env=env,
                config=config,
                episode=episode,
                deterministic=not args.stochastic,
                reset_best_time=not args.stateful_best_time,
            )
            for episode in range(1, int(args.episodes) + 1)
        ]
    finally:
        env.close()

    for row in rows:
        print_episode(row)
    print_summary(rows, checkpoint_path, checkpoint)
    if args.csv is not None:
        write_csv(args.csv, rows)


def parse_args():
    parser = argparse.ArgumentParser(description="Evalua un modelo PPO en CARLA sin entrenarlo.")
    parser.add_argument("checkpoint", type=Path, help="checkpoint .pt, por ejemplo runs/Carla_1/best_model.pt")
    parser.add_argument("--episodes", type=int, default=3, help="episodios de evaluacion")
    parser.add_argument("--max-steps", type=int, default=None, help="limite de pasos por episodio")
    parser.add_argument("--seed", type=int, default=int(CONFIG["training"]["seed"]), help="semilla base")
    parser.add_argument("--device", default=CONFIG["training"]["device"], help="auto, cpu o cuda")
    parser.add_argument("--csv", type=Path, default=None, help="ruta opcional para guardar metricas CSV")
    parser.add_argument("--stochastic", action="store_true", help="usa acciones muestreadas en vez de deterministicas")
    parser.add_argument(
        "--stateful-best-time",
        action="store_true",
        help="mantiene el mejor tiempo entre episodios para incluir esa recompensa de forma acumulada",
    )
    return parser.parse_args()


def main():
    evaluate(parse_args())


if __name__ == "__main__":
    main()
