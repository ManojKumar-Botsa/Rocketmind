"""
Evaluation script for RocketMind RL.
Runs deterministic policy evaluation across seeded, randomized episodes.
Measures and reports success rate, returns, touchdown velocities, pad error, fuel remaining,
and complete outcome classifications without fabricated metrics.
"""

import argparse
import math
import os
import sys
from typing import Dict, List, Optional
import numpy as np
from stable_baselines3 import PPO

from rocketmind.config import RocketConfig
from rocketmind.env import RocketLanderEnv


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def evaluate(
    model_path: str,
    episodes: int = 20,
    seed: int = 100,
    render: bool = False,
    env_name: Optional[str] = None,
) -> Dict[str, float]:
    """Evaluates a trained or random agent on randomized test environments."""
    if not os.path.exists(model_path):
        print(f"[!] Error: Model file not found at '{model_path}'")
        print("Please train a model first using: python train.py --steps 1000")
        sys.exit(1)

    if not env_name:
        env_name = "moon" if "moon" in model_path.lower() else "earth"

    cfg = RocketConfig.for_env(env_name)

    print("=" * 70)
    print("         [*] RocketMind RL - Quantitative Policy Evaluation          ")
    print("=" * 70)
    print(f"Target Environment: {env_name.upper()} (gravity={cfg.gravity} m/s^2, air_density={cfg.air_density})")
    print(f"Model Path       : {model_path}")
    print(f"Test Episodes    : {episodes}")
    print(f"Evaluation Seed  : {seed}")
    print(f"Rendering Mode   : {'human' if render else 'headless'}")
    print("=" * 70)

    render_mode = "human" if render else None
    env = RocketLanderEnv(config=cfg, render_mode=render_mode)

    print(f"Loading trained weights from {model_path}...")
    model = PPO.load(model_path)

    returns: List[float] = []
    episode_lengths: List[int] = []
    landing_vx: List[float] = []
    landing_vy: List[float] = []
    landing_dist_x: List[float] = []
    landing_tilt_deg: List[float] = []
    fuel_remaining_pct: List[float] = []

    outcomes = {
        "LANDED SAFELY": 0,
        "CRASHED": 0,
        "OUT OF BOUNDS": 0,
        "TIMEOUT": 0,
    }

    print("\nRunning evaluation episodes...")
    for ep in range(episodes):
        ep_seed = seed + ep * 7
        obs, info = env.reset(seed=ep_seed)
        terminated = False
        truncated = False
        ep_rew = 0.0
        steps = 0

        while not (terminated or truncated):
            # Deterministic action prediction (no exploratory noise)
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_rew += reward
            steps += 1

        returns.append(ep_rew)
        episode_lengths.append(steps)

        final_state = env.physics.state
        status = info.get("status", "UNKNOWN")
        if status in outcomes:
            outcomes[status] += 1
        else:
            outcomes["CRASHED"] += 1

        landing_vx.append(abs(final_state.vx))
        landing_vy.append(abs(final_state.vy))
        landing_dist_x.append(abs(final_state.x - cfg.pad_x))
        landing_tilt_deg.append(abs(math.degrees(final_state.theta)))
        fuel_remaining_pct.append((final_state.fuel_mass / cfg.initial_fuel_mass) * 100.0)

        # Print episode summary line
        status_symbol = "[OK]" if status == "LANDED SAFELY" else "[X]"
        print(
            f"  Ep {ep+1:2d}/{episodes:2d} | Return: {ep_rew:+7.1f} | Steps: {steps:3d} | "
            f"Pad Err: {landing_dist_x[-1]:4.1f}m | Vy: {landing_vy[-1]:4.1f}m/s | "
            f"Tilt: {landing_tilt_deg[-1]:4.1f} deg | Fuel: {fuel_remaining_pct[-1]:3.0f}% | {status_symbol} {status}"
        )

    env.close()

    # Aggregate Statistics
    success_rate = (outcomes["LANDED SAFELY"] / float(episodes)) * 100.0
    mean_return = float(np.mean(returns))
    std_return = float(np.std(returns))
    mean_len = float(np.mean(episode_lengths))
    mean_vx = float(np.mean(landing_vx))
    mean_vy = float(np.mean(landing_vy))
    mean_dist_x = float(np.mean(landing_dist_x))
    mean_tilt = float(np.mean(landing_tilt_deg))
    mean_fuel = float(np.mean(fuel_remaining_pct))

    print("\n" + "=" * 70)
    print("                    FINAL EVALUATION REPORT                    ")
    print("=" * 70)
    print(f"Success Rate (Safe Landings) : {success_rate:5.1f}%  ({outcomes['LANDED SAFELY']}/{episodes})")
    print(f"Mean Episode Return          : {mean_return:+6.2f} +/- {std_return:5.2f}")
    print(f"Mean Episode Duration        : {mean_len:5.1f} steps ({mean_len * cfg.sim_dt:4.1f} s)")
    print(f"Mean Final Pad Distance Err  : {mean_dist_x:5.2f} m  (Limit: {cfg.success_max_pad_dist} m)")
    print(f"Mean Final Touchdown |Vy|    : {mean_vy:5.2f} m/s (Limit: {cfg.success_max_vy} m/s)")
    print(f"Mean Final Touchdown |Vx|    : {mean_vx:5.2f} m/s (Limit: {cfg.success_max_vx} m/s)")
    print(f"Mean Final Body Tilt         : {mean_tilt:5.2f} deg (Limit: 8.0 deg)")
    print(f"Mean Remaining Fuel          : {mean_fuel:5.1f}%")
    print("-" * 70)
    print("Outcome Breakdown:")
    for outcome_name, count in outcomes.items():
        pct = (count / float(episodes)) * 100.0
        print(f"  - {outcome_name:<16}: {count:2d} ({pct:5.1f}%)")
    print("=" * 70)

    summary_metrics = {
        "success_rate": success_rate,
        "mean_return": mean_return,
        "std_return": std_return,
        "mean_length": mean_len,
        "mean_pad_dist": mean_dist_x,
        "mean_vy": mean_vy,
        "mean_vx": mean_vx,
        "mean_tilt": mean_tilt,
        "mean_fuel": mean_fuel,
    }
    return summary_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate RocketMind RL agent.")
    parser.add_argument("--model", type=str, default="models/ppo_rocket.zip", help="Path to trained PPO model zip")
    parser.add_argument("--episodes", type=int, default=20, help="Number of evaluation episodes (default: 20)")
    parser.add_argument("--seed", type=int, default=100, help="Evaluation random seed")
    parser.add_argument("--render", action="store_true", help="Visualize evaluation in Pygame window")
    parser.add_argument("--env", type=str, default=None, choices=["earth", "moon"], help="Environment type: 'earth' or 'moon' (default: auto-detected from model name)")

    args = parser.parse_args()
    evaluate(
        model_path=args.model,
        episodes=args.episodes,
        seed=args.seed,
        render=args.render,
        env_name=args.env,
    )
