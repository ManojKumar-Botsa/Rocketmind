"""
Reward calculation and diagnostic breakdown for RocketMind RL.
Implements dense shaping, flight stability penalties, step costs,
fuel efficiency incentives, and terminal rewards for safe touchdown and crash prevention.
"""

from typing import Dict, Tuple
import numpy as np

from rocketmind.config import RocketConfig
from rocketmind.physics import RocketPhysics, RocketState


class RewardCalculator:
    """
    Computes dense and sparse rewards per PRD Section 9.
    Provides complete diagnostic breakdown for monitoring and debugging.
    """

    def __init__(self, config: RocketConfig = None):
        self.cfg = config if config is not None else RocketConfig()
        self.prev_dist: float = 0.0

    def reset(self, initial_state: RocketState):
        """Reset internal tracking for potential-based shaping."""
        self.prev_dist = np.hypot(initial_state.x - self.cfg.pad_x, initial_state.y - self.cfg.pad_y)

    def compute_reward(
        self,
        physics: RocketPhysics,
        throttle: float,
        torque_cmd: float,
        ground_contact: bool,
        out_of_bounds: bool,
        terminated: bool,
    ) -> Tuple[float, Dict[str, float]]:
        """
        Calculates step reward and returns (total_reward, reward_breakdown_dict).
        """
        state = physics.state
        
        # 1. Distance shaping (relative to landing pad)
        curr_dist = float(np.hypot(state.x - self.cfg.pad_x, state.y - self.cfg.pad_y))
        dist_progress = (self.prev_dist - curr_dist) / 10.0  # Positive when closing in on the pad
        self.prev_dist = curr_dist

        norm_dist_x = abs(state.x - self.cfg.pad_x) / self.cfg.scale_x
        norm_dist_y = state.y / self.cfg.scale_y
        dist_penalty = -(self.cfg.w_dist_x * norm_dist_x + self.cfg.w_dist_y * norm_dist_y)

        # 2. Velocity penalties: discourage dangerous lateral skid and severe plunge
        norm_vel_x = abs(state.vx) / self.cfg.scale_vx
        
        # Safe descent window: penalize steep dive (> 3 m/s downward) or flying upward
        excess_descent = max(0.0, -state.vy - 3.0)
        excess_ascent = max(0.0, state.vy)
        norm_vel_y = (excess_descent + excess_ascent) / self.cfg.scale_vy
        vel_penalty = -(self.cfg.w_vel_x * norm_vel_x + self.cfg.w_vel_y * norm_vel_y)

        # 3. Attitude penalties: keep rocket upright and prevent spin
        norm_angle = abs(state.theta) / self.cfg.scale_theta
        norm_omega = abs(state.omega) / self.cfg.scale_omega
        attitude_penalty = -(self.cfg.w_angle * norm_angle + self.cfg.w_omega * norm_omega)

        # 4. Step and Fuel costs: incentivize time efficiency and thruster moderation
        step_cost = -self.cfg.w_step_cost
        fuel_cost = -self.cfg.w_fuel_cost * float(np.clip(throttle, 0.0, 1.0))

        # Base dense reward
        dense_reward = dist_progress + dist_penalty + vel_penalty + attitude_penalty + step_cost + fuel_cost

        # 5. Terminal rewards
        terminal_reward = 0.0
        terminal_reason = "in_flight"

        if ground_contact:
            if physics.check_landing_success():
                # Safe landing success: strong bonus + fuel economy incentive
                fuel_ratio = state.fuel_mass / self.cfg.initial_fuel_mass
                terminal_reward = self.cfg.reward_terminal_success + 20.0 * fuel_ratio
                terminal_reason = "safe_landing"
            else:
                # Ground crash: impact velocity and angle penalties
                impact_pen = 5.0 * max(0.0, abs(state.vy) - self.cfg.success_max_vy)
                tilt_pen = 20.0 * (abs(state.theta) / np.pi)
                terminal_reward = self.cfg.reward_terminal_crash - impact_pen - tilt_pen
                terminal_reason = "crash"
        elif out_of_bounds:
            terminal_reward = self.cfg.reward_terminal_out_of_bounds
            terminal_reason = "out_of_bounds"

        total_reward = float(dense_reward + terminal_reward)

        breakdown = {
            "dist_progress": float(dist_progress),
            "dist_penalty": float(dist_penalty),
            "vel_penalty": float(vel_penalty),
            "attitude_penalty": float(attitude_penalty),
            "step_cost": float(step_cost),
            "fuel_cost": float(fuel_cost),
            "terminal_reward": float(terminal_reward),
            "terminal_reason": terminal_reason,
            "total_reward": total_reward,
        }

        return total_reward, breakdown
