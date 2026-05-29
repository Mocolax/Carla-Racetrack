import math
import os
import sys
import unittest

import numpy as np
import torch
import torch.nn as nn


PYTHON_CLIENT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PPO_DIR = os.path.join(PYTHON_CLIENT_DIR, "PPO")
if PPO_DIR not in sys.path:
    sys.path.insert(0, PPO_DIR)
if PYTHON_CLIENT_DIR not in sys.path:
    sys.path.insert(0, PYTHON_CLIENT_DIR)

from buffer import RolloutBuffer
from carla_track_env import CarlaTrackEnv, speed_setting_mps, normalize_angle, segment_intersects
from logic import PPOLogic


class TestRolloutBuffer(unittest.TestCase):
    def test_get_all_returns_stable_shapes(self):
        buffer = RolloutBuffer()
        buffer.store(
            state=np.array([1.0, 2.0], dtype=np.float32),
            action=np.array([[0.1, 0.2, 0.3]], dtype=np.float32),
            logprob=torch.tensor([[0.5]]),
            reward=1.25,
            done=False,
            value=torch.tensor([[0.75]]),
        )

        states, actions, logprobs, rewards, dones, values = buffer.get_all()

        self.assertEqual(tuple(states.shape), (1, 2))
        self.assertEqual(tuple(actions.shape), (1, 3))
        self.assertEqual(tuple(logprobs.shape), (1, 1))
        self.assertEqual(tuple(rewards.shape), (1, 1))
        self.assertEqual(tuple(dones.shape), (1, 1))
        self.assertEqual(tuple(values.shape), (1, 1))
        self.assertAlmostEqual(float(rewards[0, 0]), 1.25)


class TestPPOLogic(unittest.TestCase):
    def test_compute_gae_with_terminal_step_does_not_bootstrap(self):
        ppo = PPOLogic(nn.Linear(1, 1), gamma=0.9, lam=0.95)
        rewards = torch.tensor([[1.0], [2.0]])
        values = torch.tensor([[0.5], [0.25]])
        dones = torch.tensor([[0.0], [1.0]])

        advantages, returns = ppo.compute_gae(
            rewards=rewards,
            values=values,
            dones=dones,
            last_value=torch.tensor([10.0]),
        )

        expected_advantages = torch.tensor([[2.22125], [1.75]])
        expected_returns = torch.tensor([[2.72125], [2.0]])
        self.assertTrue(torch.allclose(advantages, expected_advantages, atol=1e-6))
        self.assertTrue(torch.allclose(returns, expected_returns, atol=1e-6))


class TestGeometryHelpers(unittest.TestCase):
    def test_speed_setting_uses_kmh_with_legacy_mps_fallback(self):
        self.assertAlmostEqual(speed_setting_mps({"speed_kmh": 72.0}, "speed_kmh", "speed_mps"), 20.0)
        self.assertAlmostEqual(speed_setting_mps({"speed_mps": 20.0}, "speed_kmh", "speed_mps"), 20.0)

    def test_normalize_angle_wraps_to_pi_interval(self):
        self.assertAlmostEqual(normalize_angle(3.0 * math.pi), -math.pi)
        self.assertAlmostEqual(normalize_angle(-3.0 * math.pi), -math.pi)
        self.assertAlmostEqual(normalize_angle(0.25 * math.pi), 0.25 * math.pi)

    def test_segment_intersects_detects_crossing_and_parallel(self):
        self.assertTrue(segment_intersects((0, 0), (2, 2), (0, 2), (2, 0)))
        self.assertFalse(segment_intersects((0, 0), (2, 0), (0, 1), (2, 1)))


class TestLapTimeReward(unittest.TestCase):
    def test_lap_time_reward_tracks_best_training_lap(self):
        env = CarlaTrackEnv.__new__(CarlaTrackEnv)
        env._best_lap_steps = None
        rewards = {
            "best_lap_time_bonus": 100.0,
            "best_lap_time_improvement_scale": 100.0,
            "slower_lap_time_penalty": 50.0,
            "max_slower_lap_time_penalty": 10.0,
        }

        env._step_count = 100
        reward, best, delta, improved = env._lap_time_reward(rewards, negative_scale=0.5)
        self.assertEqual((reward, best, delta, improved), (0.0, 100, 0.0, True))

        env._step_count = 80
        reward, best, delta, improved = env._lap_time_reward(rewards, negative_scale=0.5)
        self.assertGreater(reward, 0.0)
        self.assertEqual((best, delta, improved, env._best_lap_steps), (80, -20.0, True, 80))

        env._step_count = 100
        reward, best, delta, improved = env._lap_time_reward(rewards, negative_scale=0.5)
        self.assertLess(reward, 0.0)
        self.assertEqual((best, delta, improved, env._best_lap_steps), (80, 20.0, False, 80))


class TestRewardShaping(unittest.TestCase):
    def test_speed_reward_is_threshold_based(self):
        env = CarlaTrackEnv.__new__(CarlaTrackEnv)
        env.config = {
            "rewards": {
                "min_speed_kmh": 72.0,
                "min_speed_bonus": 0.2,
                "low_speed_penalty": 0.4,
            }
        }

        self.assertAlmostEqual(env._speed_reward(20.0, negative_scale=0.5), 0.2)
        self.assertAlmostEqual(env._speed_reward(19.9, negative_scale=0.5), -0.2)

    def test_out_of_bounds_speed_penalty_grows_with_speed(self):
        env = CarlaTrackEnv.__new__(CarlaTrackEnv)
        rewards = {
            "out_of_bounds_speed_penalty_per_kmh": 2.0,
            "max_out_of_bounds_speed_penalty": 1000.0,
        }

        slow = env._out_of_bounds_speed_penalty(10.0, rewards, negative_scale=0.5)
        fast = env._out_of_bounds_speed_penalty(20.0, rewards, negative_scale=0.5)

        self.assertGreater(fast, slow)
        self.assertAlmostEqual(slow, 36.0)
        self.assertAlmostEqual(fast, 72.0)


if __name__ == "__main__":
    unittest.main()
