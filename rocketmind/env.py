"""
Gymnasium environment for RocketMind RL.
Complies with Gymnasium API and Stable-Baselines3 environment requirements.
"""

from typing import Any, Dict, Optional, Tuple
import gymnasium as gym
from gymnasium import spaces
import numpy as np

from rocketmind.config import RocketConfig
from rocketmind.physics import RocketPhysics, RocketState
from rocketmind.rewards import RewardCalculator


class RocketLanderEnv(gym.Env):
    """
    Continuous 2D Rocket Landing Environment.
    
    Action Space:
        Box(2,):
        - action[0]: Continuous Throttle in [0.0, 1.0]
        - action[1]: Continuous Torque Command in [-1.0, 1.0]

    Observation Space:
        Box(7,):
        - obs[0]: Normalized horizontal displacement from landing pad (x / 50.0)
        - obs[1]: Normalized altitude (y / 100.0)
        - obs[2]: Normalized horizontal velocity (vx / 20.0)
        - obs[3]: Normalized vertical velocity (vy / 20.0)
        - obs[4]: Normalized body tilt angle (theta / pi)
        - obs[5]: Normalized angular velocity (omega / 2pi)
        - obs[6]: Normalized remaining fuel mass (fuel / initial_fuel)
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 20}

    def __init__(self, config: Optional[RocketConfig] = None, render_mode: Optional[str] = None):
        super().__init__()
        self.cfg = config if config is not None else RocketConfig()
        self.render_mode = render_mode

        # Define Action Space: [throttle, torque]
        self.action_space = spaces.Box(
            low=np.array([0.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

        # Define Observation Space: 7 continuous variables
        # Using unbounded Box for observation space ensures safety for any stray trajectory,
        # but typical values fall within [-2.0, 2.0].
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(7,),
            dtype=np.float32,
        )

        # Physics and Reward Engines
        self.physics = RocketPhysics(self.cfg)
        self.reward_calc = RewardCalculator(self.cfg)

        # Episode tracking variables
        self.step_count = 0
        self.total_episode_reward = 0.0
        self.renderer = None
        self.last_action = np.zeros(2, dtype=np.float32)
        self.last_reward = 0.0
        self.last_status = "READY"

    def _get_obs(self) -> np.ndarray:
        """Constructs and returns normalized 7-dimensional observation vector."""
        state = self.physics.state
        norm_x = (state.x - self.cfg.pad_x) / self.cfg.scale_x
        norm_y = state.y / self.cfg.scale_y
        norm_vx = state.vx / self.cfg.scale_vx
        norm_vy = state.vy / self.cfg.scale_vy
        norm_theta = state.theta / self.cfg.scale_theta
        norm_omega = state.omega / self.cfg.scale_omega
        norm_fuel = state.fuel_mass / self.cfg.initial_fuel_mass

        obs = np.array(
            [norm_x, norm_y, norm_vx, norm_vy, norm_theta, norm_omega, norm_fuel],
            dtype=np.float32,
        )
        return obs

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Resets the environment to randomized initial conditions."""
        super().reset(seed=seed)

        # Use Gymnasium's seeded np_random generator
        custom_state = options.get("initial_state") if options else None
        if custom_state is not None:
            self.physics.reset(custom_state)
        else:
            self.physics.reset_random(self.np_random)

        self.reward_calc.reset(self.physics.state)
        self.step_count = 0
        self.total_episode_reward = 0.0
        self.last_action = np.zeros(2, dtype=np.float32)
        self.last_reward = 0.0
        self.last_status = "IN FLIGHT"

        obs = self._get_obs()
        info = {
            "state": self.physics.state.to_array(),
            "fuel_remaining": self.physics.state.fuel_mass,
            "status": self.last_status,
        }

        if self.render_mode == "human":
            self.render()

        return obs, info

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Executes one action step in the environment.
        Advances physics, checks terminal conditions, computes reward, and updates info.
        """
        # Ensure action is valid array format
        action = np.asarray(action, dtype=np.float32)
        throttle = float(np.clip(action[0], 0.0, 1.0))
        torque_cmd = float(np.clip(action[1], -1.0, 1.0))
        self.last_action = np.array([throttle, torque_cmd], dtype=np.float32)

        # Advance physics simulation
        state, telemetry = self.physics.step(throttle, torque_cmd)
        self.step_count += 1

        # Check Termination conditions
        ground_contact = telemetry["ground_contact"]
        out_of_bounds = self.physics.is_out_of_bounds()
        is_success = False

        terminated = False
        if ground_contact:
            terminated = True
            if self.physics.check_landing_success():
                is_success = True
                self.last_status = "LANDED SAFELY"
            else:
                self.last_status = "CRASHED"
        elif out_of_bounds:
            terminated = True
            self.last_status = "OUT OF BOUNDS"
        else:
            self.last_status = "IN FLIGHT"

        # Check Truncation (Time limit)
        truncated = self.step_count >= self.cfg.max_steps
        if truncated and not terminated:
            self.last_status = "TIMEOUT"

        # Calculate reward
        reward, reward_breakdown = self.reward_calc.compute_reward(
            physics=self.physics,
            throttle=throttle,
            torque_cmd=torque_cmd,
            ground_contact=ground_contact,
            out_of_bounds=out_of_bounds,
            terminated=terminated,
        )

        self.last_reward = reward
        self.total_episode_reward += reward

        obs = self._get_obs()
        info = {
            "state": state.to_array(),
            "telemetry": telemetry,
            "is_success": is_success,
            "status": self.last_status,
            "reward_breakdown": reward_breakdown,
            "step": self.step_count,
            "fuel_remaining": state.fuel_mass,
            "total_reward": self.total_episode_reward,
        }

        if self.render_mode == "human":
            self.render()

        return obs, reward, terminated, truncated, info

    def render(self):
        """Renders the environment according to render_mode."""
        if self.render_mode is None:
            return None

        if self.renderer is None:
            from rocketmind.renderer import RocketRenderer
            self.renderer = RocketRenderer(self.cfg, render_fps=self.metadata["render_fps"])

        return self.renderer.render(
            physics=self.physics,
            action=self.last_action,
            reward=self.last_reward,
            total_reward=self.total_episode_reward,
            step_count=self.step_count,
            status_text=self.last_status,
            mode_text="AGENT (PPO)",
        )

    def close(self):
        """Shuts down renderer and releases window resources."""
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
