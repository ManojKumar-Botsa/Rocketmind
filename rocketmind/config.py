"""
Configuration parameters for RocketMind RL physics, environment, and rewards.
All constants, units, and coordinate conventions are documented here.
"""

from dataclasses import dataclass
import numpy as np


@dataclass
class RocketConfig:
    """
    Configuration and physical constants for the RocketMind RL simulation.
    
    Coordinate System:
    - Origin (0, 0) is at the center of the landing pad at ground level.
    - +x points to the right (East), -x points to the left (West).
    - +y points upward (Altitude), y = 0 represents ground level.
    - Angle theta = 0 rad points straight up (+y).
    - Positive theta represents counter-clockwise tilt (top tilts left, engine thrust tilts right).
    - Thrust force vector at angle theta: Fx = -T * sin(theta), Fy = T * cos(theta).
      (Note: when rocket tilts CCW by theta > 0, the body vector is [-sin(theta), cos(theta)],
       so pushing out exhaust pushes rocket in the body's heading direction).
    """

    # --- Environment Selection ---
    environment: str = "earth"  # "earth" or "moon"

    # --- Simulation Step ---
    sim_dt: float = 0.05  # Timestep in seconds (20 Hz physics rate)
    max_steps: int = 500  # Max steps per episode (25 seconds of simulated flight)

    # --- Gravity and Atmosphere ---
    gravity: float = 9.81  # Surface gravity: Earth 9.81 m/s^2, Moon 1.62 m/s^2
    air_density: float = 1.225  # Atmospheric density: Earth 1.225 kg/m^3, Moon 0.0 kg/m^3 (vacuum)
    drag_coefficient: float = 0.5  # Drag coefficient Cd: Earth 0.5, Moon 0.0 (no drag)

    # --- Rocket Dimensions and Mass ---
    dry_mass: float = 1000.0  # Mass of empty rocket structure in kg
    initial_fuel_mass: float = 500.0  # Initial fuel mass in kg
    rocket_height: float = 10.0  # Total rocket height in meters
    rocket_width: float = 2.0  # Rocket fuselage diameter in meters

    # --- Propulsion and Actuation ---
    # With dry mass 1000kg and full fuel 500kg (total 1500kg), weight is 1500 * 9.81 = 14,715 N.
    # Max thrust 28,000 N gives initial T/W ratio ~1.9, and dry T/W ratio ~2.85.
    max_thrust: float = 28000.0  # Maximum engine thrust in Newtons (N)
    isp: float = 300.0  # Specific impulse in seconds (typical sea-level methane/LOX or kerosene)
    g0: float = 9.81  # Standard gravity constant for rocket mass depletion (m/s^2). MUST be 9.81 for both Earth & Moon!
    max_torque: float = 3500.0  # Maximum control torque in N*m (reaction control thrusters / gimbal)

    def __post_init__(self):
        env_lower = self.environment.lower().strip()
        if env_lower == "moon":
            self.environment = "moon"
            self.gravity = 1.62  # Lunar surface gravity (m/s^2)
            self.air_density = 0.0  # Lunar atmospheric density (vacuum)
            self.drag_coefficient = 0.0  # Zero aerodynamic drag in vacuum
            # g0 remains 9.81 m/s^2 (Standard gravity defining Isp)
        else:
            self.environment = "earth"
            if self.gravity == 1.62:
                self.gravity = 9.81
            if self.air_density == 0.0:
                self.air_density = 1.225
            if self.drag_coefficient == 0.0:
                self.drag_coefficient = 0.5

    @classmethod
    def earth(cls, **kwargs) -> "RocketConfig":
        """Factory for Earth environment configuration."""
        return cls(environment="earth", **kwargs)

    @classmethod
    def moon(cls, **kwargs) -> "RocketConfig":
        """Factory for Moon environment configuration."""
        return cls(environment="moon", **kwargs)

    @classmethod
    def for_env(cls, env_name: str, **kwargs) -> "RocketConfig":
        """Factory resolving configuration by name ('earth' or 'moon')."""
        env_clean = str(env_name).lower().strip()
        if env_clean == "moon":
            return cls.moon(**kwargs)
        return cls.earth(**kwargs)

    # --- Landing Pad and World Bounds ---
    pad_x: float = 0.0  # Landing pad center X coordinate in meters
    pad_y: float = 0.0  # Landing pad surface Y coordinate in meters
    pad_width: float = 18.0  # Landing pad width in meters (-9m to +9m)
    
    # World boundaries
    x_min: float = -100.0  # Minimum allowed horizontal position (m)
    x_max: float = 100.0   # Maximum allowed horizontal position (m)
    y_min: float = 0.0     # Ground level (m)
    y_max: float = 220.0   # Flight ceiling (m)

    # --- Initial Spawn Conditions (Randomized ranges) ---
    spawn_x_range: tuple = (-25.0, 25.0)  # Starting horizontal displacement (m)
    spawn_y_range: tuple = (90.0, 130.0)  # Starting altitude (m)
    spawn_vx_range: tuple = (-4.0, 4.0)   # Starting horizontal velocity (m/s)
    spawn_vy_range: tuple = (-10.0, -2.0) # Starting descent velocity (m/s)
    spawn_theta_deg_range: tuple = (-15.0, 15.0) # Starting tilt angle in degrees
    spawn_omega_deg_range: tuple = (-10.0, 10.0) # Starting angular velocity (deg/s)

    # --- Landing Success Criteria (From PRD Section 9, broadened landing area) ---
    success_max_pad_dist: float = 6.0  # |x - pad_x| <= 6.0 m
    success_max_vy: float = 2.5        # |vy| <= 2.5 m/s (soft touchdown)
    success_max_vx: float = 1.5        # |vx| <= 1.5 m/s (low lateral skid)
    success_max_theta_rad: float = np.deg2rad(8.0)   # |theta| <= 8 degrees (~0.1396 rad)
    success_max_omega_rad: float = 0.25              # |omega| <= 0.25 rad/s

    # --- Observation Normalization Scales (PRD Section 8) ---
    scale_x: float = 50.0       # Normalizer for horizontal position
    scale_y: float = 100.0      # Normalizer for altitude
    scale_vx: float = 20.0      # Normalizer for lateral velocity
    scale_vy: float = 20.0      # Normalizer for vertical velocity
    scale_theta: float = np.pi  # Normalizer for tilt angle
    scale_omega: float = 2.0 * np.pi  # Normalizer for angular velocity

    # --- Reward Weights ---
    reward_terminal_success: float = 200.0   # Reward for safe landing
    reward_terminal_crash: float = -100.0    # Penalty for ground crash / hard impact
    reward_terminal_out_of_bounds: float = -100.0  # Penalty for straying out of bounds
    
    # Step penalties / shaping
    w_dist_x: float = 0.04      # Weight for distance from pad
    w_dist_y: float = 0.01      # Weight for altitude
    w_vel_x: float = 0.03       # Weight for excessive horizontal speed
    w_vel_y: float = 0.02       # Weight for excessive vertical speed
    w_angle: float = 0.05       # Weight for body tilt angle
    w_omega: float = 0.03       # Weight for angular velocity
    w_step_cost: float = 0.05   # Modest step penalty to incentivize time efficiency
    w_fuel_cost: float = 0.02   # Modest fuel consumption cost
