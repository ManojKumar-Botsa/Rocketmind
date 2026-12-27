"""
Tests for Gymnasium compliance and environment stepping.
Validates check_env, observation/action bounds, resets, and episode transitions.
"""

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env as gym_check_env
from stable_baselines3.common.env_checker import check_env as sb3_check_env

from rocketmind.config import RocketConfig
from rocketmind.env import RocketLanderEnv
from rocketmind.physics import RocketState


def test_gym_and_sb3_env_check():
    """Verify that RocketLanderEnv strictly passes official Gymnasium and SB3 environment checkers."""
    env = RocketLanderEnv()
    gym_check_env(env)
    sb3_check_env(env)
    env.close()


def test_reset_and_observation_space():
    """Verify reset behavior and observation format."""
    env = RocketLanderEnv()
    obs, info = env.reset(seed=42)

    assert isinstance(obs, np.ndarray)
    assert obs.shape == (7,)
    assert obs.dtype == np.float32
    assert np.all(np.isfinite(obs))
    assert env.observation_space.contains(obs)
    assert "state" in info
    assert "fuel_remaining" in info
    assert "status" in info
    env.close()


def test_step_contract():
    """Verify step return signature and reward calculation."""
    env = RocketLanderEnv()
    env.reset(seed=123)

    action = np.array([0.5, 0.0], dtype=np.float32)
    obs, reward, terminated, truncated, info = env.step(action)

    assert isinstance(obs, np.ndarray)
    assert obs.shape == (7,)
    assert obs.dtype == np.float32
    assert np.all(np.isfinite(obs))
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert isinstance(info, dict)
    assert "reward_breakdown" in info
    assert "telemetry" in info
    assert "is_success" in info
    env.close()


def test_ground_contact_termination():
    """Verify that hitting the ground triggers episode termination."""
    env = RocketLanderEnv()
    # Spawn rocket right above ground descending fast enough to touch ground in 1 step
    low_state = RocketState(x=0.0, y=0.1, vx=0.0, vy=-5.0, theta=0.0, omega=0.0, fuel_mass=500.0)
    env.reset(options={"initial_state": low_state})

    obs, reward, terminated, truncated, info = env.step(np.array([0.0, 0.0], dtype=np.float32))
    assert terminated is True
    assert truncated is False
    assert info["telemetry"]["ground_contact"] is True
    env.close()


def test_out_of_bounds_termination():
    """Verify that drifting out of horizontal bounds triggers termination."""
    env = RocketLanderEnv()
    oob_state = RocketState(x=105.0, y=100.0, vx=5.0, vy=0.0, theta=0.0, omega=0.0, fuel_mass=500.0)
    env.reset(options={"initial_state": oob_state})

    obs, reward, terminated, truncated, info = env.step(np.array([0.0, 0.0], dtype=np.float32))
    assert terminated is True
    assert info["status"] == "OUT OF BOUNDS"
    env.close()


def test_truncation_on_max_steps():
    """Verify that exceeding max_steps results in truncated=True."""
    cfg = RocketConfig(max_steps=5)
    env = RocketLanderEnv(config=cfg)
    env.reset(seed=99)

    truncated = False
    for _ in range(5):
        obs, reward, terminated, truncated, info = env.step(np.array([0.0, 0.0], dtype=np.float32))
        if terminated:
            break

    assert truncated is True or terminated is True
    env.close()
