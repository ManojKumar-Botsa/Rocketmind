"""
Explicit 2D Rocket Physics Simulation.
Implements gravity, thrust, aerodynamic drag, attitude dynamics, changing mass,
fuel depletion, symplectic Euler numerical integration, and ground collision.

Documented Simplifications (as required by PRD Section 7):
1. 2D planar motion (horizontal x, vertical y, planar rotation theta).
2. Constant atmospheric density rho (no barometric lapse rate over the 150m flight envelope).
3. Rigid body cylinder approximation for mass distribution and moment of inertia.
4. Aerodynamic drag uses a fixed reference area and constant drag coefficient Cd,
   acting directly opposing the velocity vector.
5. Gimbal/RCS control is modeled as an abstract bounded control torque tau.
6. Ground is modeled as an inelastic boundary at y = 0 m.
"""

from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np

from rocketmind.config import RocketConfig


@dataclass
class RocketState:
    """Complete physical state of the rocket at any instant."""
    x: float = 0.0          # Horizontal position relative to pad center (m)
    y: float = 100.0        # Altitude above ground (m), ground at y=0
    vx: float = 0.0         # Horizontal velocity (m/s)
    vy: float = -5.0        # Vertical velocity (m/s), negative is downward
    theta: float = 0.0      # Tilt angle in radians (0 is upright, + is CCW)
    omega: float = 0.0      # Angular velocity in rad/s
    fuel_mass: float = 500.0 # Usable fuel mass in kg

    def to_array(self) -> np.ndarray:
        return np.array([self.x, self.y, self.vx, self.vy, self.theta, self.omega, self.fuel_mass], dtype=np.float64)

    @classmethod
    def from_array(cls, arr: np.ndarray) -> "RocketState":
        return cls(
            x=float(arr[0]),
            y=float(arr[1]),
            vx=float(arr[2]),
            vy=float(arr[3]),
            theta=float(arr[4]),
            omega=float(arr[5]),
            fuel_mass=float(arr[6]),
        )


class RocketPhysics:
    """
    Deterministic physics engine for 2D rocket landing dynamics.
    Handles forces, torques, mass depletion, numerical integration, and boundary collision.
    """

    def __init__(self, config: RocketConfig = None):
        self.cfg = config if config is not None else RocketConfig()
        self.state = RocketState()
        self.cross_sectional_area = np.pi * ((self.cfg.rocket_width / 2.0) ** 2)

    def reset(self, initial_state: RocketState = None) -> RocketState:
        """Reset the physical state to a specific or default state."""
        if initial_state is not None:
            self.state = RocketState(
                x=initial_state.x,
                y=initial_state.y,
                vx=initial_state.vx,
                vy=initial_state.vy,
                theta=initial_state.theta,
                omega=initial_state.omega,
                fuel_mass=initial_state.fuel_mass,
            )
        else:
            self.state = RocketState(fuel_mass=self.cfg.initial_fuel_mass)
        return self.state

    def reset_random(self, rng: np.random.Generator = None) -> RocketState:
        """Spawn rocket with randomized initial conditions per config ranges."""
        if rng is None:
            rng = np.random.default_rng()

        x = float(rng.uniform(*self.cfg.spawn_x_range))
        y = float(rng.uniform(*self.cfg.spawn_y_range))
        vx = float(rng.uniform(*self.cfg.spawn_vx_range))
        vy = float(rng.uniform(*self.cfg.spawn_vy_range))
        theta_deg = float(rng.uniform(*self.cfg.spawn_theta_deg_range))
        omega_deg = float(rng.uniform(*self.cfg.spawn_omega_deg_range))

        self.state = RocketState(
            x=x,
            y=y,
            vx=vx,
            vy=vy,
            theta=float(np.deg2rad(theta_deg)),
            omega=float(np.deg2rad(omega_deg)),
            fuel_mass=float(self.cfg.initial_fuel_mass),
        )
        return self.state

    @property
    def total_mass(self) -> float:
        """Total current mass: dry mass + remaining fuel mass."""
        return self.cfg.dry_mass + max(0.0, self.state.fuel_mass)

    @property
    def moment_of_inertia(self) -> float:
        """
        Moment of inertia of a uniform solid cylinder about its central transverse axis:
        I = m * (1/12 * h^2 + 1/4 * r^2)
        Dynamically updates as fuel mass decreases.
        """
        m = self.total_mass
        h = self.cfg.rocket_height
        r = self.cfg.rocket_width / 2.0
        return m * ((1.0 / 12.0) * (h ** 2) + 0.25 * (r ** 2))

    def compute_forces_and_torques(
        self, throttle: float, torque_cmd: float
    ) -> Tuple[float, float, float, float, float]:
        """
        Calculates all instantaneous forces and torques acting on the rocket.
        Returns:
            (ax, ay, alpha, thrust_force, fuel_mass_flow_rate)
        """
        # 1. Action clipping to valid bounds (PRD requirement)
        clamped_throttle = float(np.clip(throttle, 0.0, 1.0))
        clamped_torque = float(np.clip(torque_cmd, -1.0, 1.0))

        # 2. Thrust and Fuel Depletion
        # Thrust is only available if fuel is remaining
        if self.state.fuel_mass > 0.0 and clamped_throttle > 0.0:
            thrust = clamped_throttle * self.cfg.max_thrust
            # Fuel mass flow: mdot = T / (Isp * g0)
            mdot = thrust / (self.cfg.isp * self.cfg.g0)
        else:
            thrust = 0.0
            mdot = 0.0

        # Thrust vector components per PRD line 87-88:
        # ax = (T * sin(theta) + drag_x) / mass
        # ay = (T * cos(theta) + drag_y) / mass - g
        f_thrust_x = thrust * np.sin(self.state.theta)
        f_thrust_y = thrust * np.cos(self.state.theta)

        # 3. Aerodynamic Drag Model per PRD line 84:
        # Fd = 0.5 * rho * Cd * A * speed^2, acting opposite to velocity vector
        speed_sq = self.state.vx ** 2 + self.state.vy ** 2
        speed = np.sqrt(speed_sq)

        # Smooth division avoiding zero division at near-zero speeds (PRD line 99)
        eps = 1e-7
        v_safe = np.sqrt(speed_sq + eps)
        unit_vx = self.state.vx / v_safe
        unit_vy = self.state.vy / v_safe

        f_drag_mag = 0.5 * self.cfg.air_density * self.cfg.drag_coefficient * self.cross_sectional_area * speed_sq
        self.last_drag_force = float(f_drag_mag)
        f_drag_x = -f_drag_mag * unit_vx
        f_drag_y = -f_drag_mag * unit_vy

        # 4. Total Linear Acceleration
        m = self.total_mass
        ax = (f_thrust_x + f_drag_x) / m
        ay = (f_thrust_y + f_drag_y) / m - self.cfg.gravity

        # 5. Angular Acceleration
        # Torque tau = torque_cmd * max_torque
        torque = clamped_torque * self.cfg.max_torque
        # alpha = torque / inertia (PRD line 91)
        inertia = self.moment_of_inertia
        alpha = torque / inertia

        return ax, ay, alpha, thrust, mdot

    def step(self, throttle: float, torque_cmd: float) -> Tuple[RocketState, Dict[str, float]]:
        """
        Advance physics by one simulation timestep dt using Symplectic Euler integration.
        Returns:
            (new_state, telemetry_dict)
        """
        dt = self.cfg.sim_dt

        # Compute accelerations
        ax, ay, alpha, thrust, mdot = self.compute_forces_and_torques(throttle, torque_cmd)
        f_drag_mag = getattr(self, "last_drag_force", 0.0)

        # Mass depletion update (finite and clipped to available fuel)
        consumed_fuel = mdot * dt
        new_fuel_mass = max(0.0, self.state.fuel_mass - consumed_fuel)

        # Symplectic Euler: update velocities first, then update positions
        new_vx = self.state.vx + ax * dt
        new_vy = self.state.vy + ay * dt
        new_omega = self.state.omega + alpha * dt

        new_x = self.state.x + new_vx * dt
        new_y = self.state.y + new_vy * dt
        new_theta = self.state.theta + new_omega * dt

        # Wrap angle to [-pi, pi] to avoid unwrapped angle drift
        new_theta = float(np.arctan2(np.sin(new_theta), np.cos(new_theta)))

        # Ground collision handling
        ground_contact = False
        if new_y <= self.cfg.y_min:
            new_y = self.cfg.y_min
            ground_contact = True
            # Inelastic ground contact stops vertical velocity
            new_vy = min(0.0, new_vy)

        self.state = RocketState(
            x=new_x,
            y=new_y,
            vx=new_vx,
            vy=new_vy,
            theta=new_theta,
            omega=new_omega,
            fuel_mass=new_fuel_mass,
        )

        telemetry = {
            "ax": ax,
            "ay": ay,
            "alpha": alpha,
            "thrust": thrust,
            "drag_force": f_drag_mag,
            "gravity": self.cfg.gravity,
            "environment": self.cfg.environment,
            "fuel_consumed": consumed_fuel,
            "ground_contact": ground_contact,
        }
        return self.state, telemetry

    def check_landing_success(self) -> bool:
        """
        Evaluates whether the current state meets all 5 safe landing constraints (PRD Section 9):
        1. |x - pad_x| <= 4.0 m
        2. |vy| <= 2.5 m/s
        3. |vx| <= 1.5 m/s
        4. |theta| <= 8 deg (~0.1396 rad)
        5. |omega| <= 0.25 rad/s
        """
        dist_x_ok = abs(self.state.x - self.cfg.pad_x) <= self.cfg.success_max_pad_dist
        vy_ok = abs(self.state.vy) <= self.cfg.success_max_vy
        vx_ok = abs(self.state.vx) <= self.cfg.success_max_vx
        theta_ok = abs(self.state.theta) <= self.cfg.success_max_theta_rad
        omega_ok = abs(self.state.omega) <= self.cfg.success_max_omega_rad

        return bool(dist_x_ok and vy_ok and vx_ok and theta_ok and omega_ok)

    def is_out_of_bounds(self) -> bool:
        """Checks if rocket drifted out of allowed world boundaries."""
        return bool(
            self.state.x < self.cfg.x_min
            or self.state.x > self.cfg.x_max
            or self.state.y > self.cfg.y_max
        )
