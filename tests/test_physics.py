"""
Unit tests for explicit 2D rocket physics simulation.
Verifies gravity, thrust direction, aerodynamic drag, fuel depletion,
action clipping, ground collision, and landing success criteria.
"""

import math
import numpy as np
import pytest

from rocketmind.config import RocketConfig
from rocketmind.physics import RocketPhysics, RocketState


def test_freefall_gravity():
    """Verify that with zero thrust, initial vertical acceleration equals -g."""
    cfg = RocketConfig()
    physics = RocketPhysics(cfg)
    physics.reset(RocketState(x=0.0, y=100.0, vx=0.0, vy=0.0, theta=0.0, omega=0.0, fuel_mass=500.0))

    ax, ay, alpha, thrust, mdot = physics.compute_forces_and_torques(throttle=0.0, torque_cmd=0.0)
    assert ax == pytest.approx(0.0, abs=1e-5)
    assert ay == pytest.approx(-cfg.gravity, abs=1e-4)
    assert alpha == pytest.approx(0.0, abs=1e-5)
    assert thrust == 0.0
    assert mdot == 0.0


def test_vertical_thrust():
    """Verify that vertical thrust opposes gravity and produces upward acceleration."""
    cfg = RocketConfig()
    physics = RocketPhysics(cfg)
    # Total mass = 1000 + 500 = 1500 kg. Max thrust = 28,000 N.
    # ay = 28000 / 1500 - 9.81 = 18.6667 - 9.81 = +8.8567 m/s^2.
    physics.reset(RocketState(x=0.0, y=100.0, vx=0.0, vy=0.0, theta=0.0, omega=0.0, fuel_mass=500.0))

    ax, ay, alpha, thrust, mdot = physics.compute_forces_and_torques(throttle=1.0, torque_cmd=0.0)
    expected_ay = (cfg.max_thrust / 1500.0) - cfg.gravity
    assert ax == pytest.approx(0.0, abs=1e-5)
    assert ay == pytest.approx(expected_ay, abs=1e-4)
    assert thrust == pytest.approx(cfg.max_thrust, abs=1e-4)
    assert mdot == pytest.approx(cfg.max_thrust / (cfg.isp * cfg.g0), abs=1e-4)


def test_thrust_direction_tilted():
    """Verify thrust vector components when tilted by angle theta."""
    cfg = RocketConfig()
    physics = RocketPhysics(cfg)
    theta = math.radians(30.0)  # 30 degrees tilt
    physics.reset(RocketState(x=0.0, y=100.0, vx=0.0, vy=0.0, theta=theta, omega=0.0, fuel_mass=500.0))

    ax, ay, alpha, thrust, mdot = physics.compute_forces_and_torques(throttle=1.0, torque_cmd=0.0)
    expected_ax = (cfg.max_thrust * math.sin(theta)) / 1500.0
    expected_ay = ((cfg.max_thrust * math.cos(theta)) / 1500.0) - cfg.gravity

    assert ax == pytest.approx(expected_ax, abs=1e-3)
    assert ay == pytest.approx(expected_ay, abs=1e-3)


def test_aerodynamic_drag():
    """Verify that aerodynamic drag opposes horizontal and vertical velocity."""
    cfg = RocketConfig()
    physics = RocketPhysics(cfg)

    # Rocket moving right (+vx) and upward (+vy) with zero thrust
    physics.reset(RocketState(x=0.0, y=100.0, vx=20.0, vy=10.0, theta=0.0, omega=0.0, fuel_mass=500.0))
    ax, ay, alpha, thrust, _ = physics.compute_forces_and_torques(throttle=0.0, torque_cmd=0.0)

    # Drag must push in -x direction (ax < 0)
    assert ax < 0.0
    # Drag must push in -y direction, adding to gravity (ay < -g)
    assert ay < -cfg.gravity


def test_fuel_depletion():
    """Verify that fuel mass depletes properly and clamps at zero."""
    cfg = RocketConfig()
    physics = RocketPhysics(cfg)
    physics.reset(RocketState(x=0.0, y=100.0, vx=0.0, vy=0.0, theta=0.0, omega=0.0, fuel_mass=1.0))

    # Run steps until fuel runs out
    for _ in range(50):
        state, _ = physics.step(throttle=1.0, torque_cmd=0.0)

    assert state.fuel_mass == 0.0
    # Once fuel is zero, thrust must be zero even if throttle = 1.0
    ax, ay, alpha, thrust, mdot = physics.compute_forces_and_torques(throttle=1.0, torque_cmd=0.0)
    assert thrust == 0.0
    assert mdot == 0.0


def test_action_clipping():
    """Verify that extreme action commands outside [-1, 1] are clipped safely."""
    cfg = RocketConfig()
    physics = RocketPhysics(cfg)
    physics.reset(RocketState(x=0.0, y=100.0, vx=0.0, vy=0.0, theta=0.0, omega=0.0, fuel_mass=500.0))

    # Throttle = 5.0 (should clamp to 1.0), Torque = -10.0 (should clamp to -1.0)
    ax, ay, alpha, thrust, mdot = physics.compute_forces_and_torques(throttle=5.0, torque_cmd=-10.0)
    assert thrust == pytest.approx(cfg.max_thrust, abs=1e-4)
    expected_alpha = -cfg.max_torque / physics.moment_of_inertia
    assert alpha == pytest.approx(expected_alpha, abs=1e-4)


def test_ground_collision():
    """Verify that when altitude reaches y <= 0, collision is handled and clamped."""
    cfg = RocketConfig()
    physics = RocketPhysics(cfg)
    physics.reset(RocketState(x=0.0, y=0.1, vx=0.0, vy=-10.0, theta=0.0, omega=0.0, fuel_mass=500.0))

    state, telemetry = physics.step(throttle=0.0, torque_cmd=0.0)
    assert telemetry["ground_contact"] is True
    assert state.y == cfg.y_min
    assert state.vy <= 0.0


def test_landing_success_criteria():
    """Verify that landing success is accurately detected across all 5 thresholds."""
    cfg = RocketConfig()
    physics = RocketPhysics(cfg)

    # 1. Perfectly within constraints
    physics.reset(RocketState(x=2.0, y=0.0, vx=0.8, vy=-1.5, theta=math.radians(4.0), omega=0.1, fuel_mass=100.0))
    assert physics.check_landing_success() is True

    # 2. Too far from pad (|x| > success_max_pad_dist)
    physics.reset(RocketState(x=cfg.success_max_pad_dist + 2.5, y=0.0, vx=0.8, vy=-1.5, theta=0.0, omega=0.0, fuel_mass=100.0))
    assert physics.check_landing_success() is False

    # 3. Too high vertical speed (|vy| > 2.5 m/s)
    physics.reset(RocketState(x=0.0, y=0.0, vx=0.5, vy=-3.8, theta=0.0, omega=0.0, fuel_mass=100.0))
    assert physics.check_landing_success() is False

    # 4. Too high horizontal speed (|vx| > 1.5 m/s)
    physics.reset(RocketState(x=0.0, y=0.0, vx=2.2, vy=-1.0, theta=0.0, omega=0.0, fuel_mass=100.0))
    assert physics.check_landing_success() is False

    # 5. Too steep tilt angle (|theta| > 8 deg)
    physics.reset(RocketState(x=0.0, y=0.0, vx=0.0, vy=-1.0, theta=math.radians(15.0), omega=0.0, fuel_mass=100.0))
    assert physics.check_landing_success() is False

    # 6. Too high angular velocity (|omega| > 0.25 rad/s)
    physics.reset(RocketState(x=0.0, y=0.0, vx=0.0, vy=-1.0, theta=0.0, omega=0.5, fuel_mass=100.0))
    assert physics.check_landing_success() is False
