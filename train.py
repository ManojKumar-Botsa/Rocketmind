"""
Training script for RocketMind RL using Stable-Baselines3 PPO.
Trains a continuous control policy from scratch without hardcoded controller heuristics.
Saves model checkpoints, evaluation metrics, and CSV/TensorBoard logs.
"""

import argparse
import os
import sys
import time
from typing import Optional
import gymnasium as gym
import numpy as np
import torch

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor

from rocketmind.config import RocketConfig
from rocketmind.env import RocketLanderEnv


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


class EpisodeLogCallback(BaseCallback):
    """
    Logs episode completion statistics to console and CSV file.
    Tracks return, length, and success rates.
    """

    def __init__(self, log_csv_path: str, verbose: int = 1):
        super().__init__(verbose)
        self.log_csv_path = log_csv_path
        self.episode_count = 0
        self.success_count = 0
        self.csv_file = None

    def _on_training_start(self) -> None:
        os.makedirs(os.path.dirname(self.log_csv_path), exist_ok=True)
        self.csv_file = open(self.log_csv_path, "w", buffering=1, encoding="utf-8")
        self.csv_file.write("timestep,episode,ep_rew_mean,ep_len_mean,success_rate\n")

    def _on_step(self) -> bool:
        # Check infos for episode outcomes
        for info in self.locals.get("infos", []):
            if "episode" in info:
                self.episode_count += 1
                if info.get("is_success", False):
                    self.success_count += 1

                # Periodically write mean statistics
                if self.episode_count % 10 == 0:
                    ep_rew = self.model.ep_info_buffer
                    if len(ep_rew) > 0:
                        mean_r = np.mean([ep["r"] for ep in ep_rew])
                        mean_l = np.mean([ep["l"] for ep in ep_rew])
                        succ_rate = (self.success_count / float(self.episode_count)) * 100.0
                        self.csv_file.write(
                            f"{self.num_timesteps},{self.episode_count},{mean_r:.2f},{mean_l:.1f},{succ_rate:.1f}\n"
                        )
                        if self.verbose > 0 and self.episode_count % 50 == 0:
                            print(
                                f"Step: {self.num_timesteps:7d} | Ep: {self.episode_count:5d} | "
                                f"Rew Mean: {mean_r:7.2f} | Ep Len: {mean_l:5.1f} | "
                                f"Success Rate: {succ_rate:4.1f}%"
                            )
        return True

    def _on_training_end(self) -> None:
        if self.csv_file is not None and not self.csv_file.closed:
            self.csv_file.close()


def train(
    total_timesteps: int = 100_000,
    seed: int = 42,
    out_model_path: str = "models/ppo_rocket.zip",
    save_freq: int = 20_000,
    log_dir: str = "logs/",
    load_model_path: Optional[str] = None,
    n_envs: int = 4,
    learning_rate: float = 3e-4,
    render: bool = False,
    fps: int = 60,
):
    """Initializes environment and runs PPO continuous control policy training."""
    print("=" * 65)
    print("       [*] RocketMind RL - PPO Continuous Training Pipeline       ")
    print("=" * 65)
    print(f"Total Timesteps  : {total_timesteps:,}")
    print(f"Random Seed      : {seed}")
    print(f"Rendering Mode   : {'Live Pygame Window' if render else 'Headless (Fast)'}")
    print(f"Parallel Envs    : {1 if render else n_envs}")
    print(f"Learning Rate    : {learning_rate}")
    print(f"Model Output     : {out_model_path}")
    print(f"Log Directory    : {log_dir}")
    print(f"Resuming From    : {load_model_path if load_model_path else 'None (Fresh Random Policy)'}")
    print("=" * 65)

    os.makedirs(os.path.dirname(out_model_path) or ".", exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    # 1. Environment initialization (Live rendering vs. Vectorized Headless)
    if render:
        # Single environment with Pygame rendering enabled
        cfg = RocketConfig()
        base_env = RocketLanderEnv(config=cfg, render_mode="human")
        if hasattr(base_env, "metadata"):
            base_env.metadata["render_fps"] = fps
        env = Monitor(base_env, filename=os.path.join(log_dir, "env_0"))
    else:
        # Vectorized environments for fast headless training
        def make_env(rank: int):
            def _init():
                cfg = RocketConfig()
                env_inst = RocketLanderEnv(config=cfg)
                env_inst.reset(seed=seed + rank)
                monitor_path = os.path.join(log_dir, f"env_{rank}")
                return Monitor(env_inst, filename=monitor_path)
            return _init

        if n_envs > 1:
            env = make_vec_env(make_env(0), n_envs=n_envs, seed=seed)
        else:
            cfg = RocketConfig()
            env = Monitor(RocketLanderEnv(config=cfg), filename=os.path.join(log_dir, "env_0"))

    # 2. Initialize or Load PPO Policy
    # Modest MLP architecture [128, 128] per PRD Section 10
    policy_kwargs = dict(
        net_arch=dict(pi=[128, 128], vf=[128, 128]),
        activation_fn=torch.nn.Tanh,
    )

    if load_model_path and os.path.exists(load_model_path):
        print(f"Loading checkpoint from: {load_model_path}")
        model = PPO.load(load_model_path, env=env, learning_rate=learning_rate)
    else:
        print("Initializing fresh PPO policy with random neural network weights...")
        n_steps_val = min(1024, max(64, total_timesteps))
        batch_size_val = min(64, n_steps_val)
        model = PPO(
            policy="MlpPolicy",
            env=env,
            learning_rate=learning_rate,
            n_steps=n_steps_val,
            batch_size=batch_size_val,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.005,
            policy_kwargs=policy_kwargs,
            verbose=0,
            seed=seed,
            tensorboard_log=log_dir,
        )

    # 3. Callbacks for Checkpointing and Logging
    csv_log_path = os.path.join(log_dir, "training_metrics.csv")
    episode_cb = EpisodeLogCallback(log_csv_path=csv_log_path, verbose=1)

    checkpoint_cb = CheckpointCallback(
        save_freq=max(1000, save_freq // n_envs),
        save_path=os.path.join(os.path.dirname(out_model_path) or ".", "checkpoints"),
        name_prefix="ppo_rocket_step",
    )

    callbacks = [episode_cb, checkpoint_cb]

    # 4. Execute Headless Training
    start_time = time.time()
    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=callbacks,
            progress_bar=False,
            reset_num_timesteps=load_model_path is None,
        )
    except KeyboardInterrupt:
        print("\n[!] Training manually interrupted by user. Saving current model state...")

    elapsed = time.time() - start_time
    print(f"\n[OK] Training completed in {elapsed:.2f} seconds ({total_timesteps / max(elapsed, 0.001):.0f} steps/sec).")

    # 5. Save Final Model Checkpoint
    model.save(out_model_path)
    print(f"[OK] Final model saved successfully to: {out_model_path}")

    env.close()
    return out_model_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train RocketMind RL continuous landing agent using PPO.")
    parser.add_argument("--steps", type=int, default=100_000, help="Total training timesteps (e.g. 1000 for smoke test)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--out", type=str, default="models/ppo_rocket.zip", help="Output path for trained model zip")
    parser.add_argument("--save-freq", type=int, default=20_000, help="Frequency of intermediate checkpoint saves")
    parser.add_argument("--log-dir", type=str, default="logs/", help="Directory to save TensorBoard and CSV logs")
    parser.add_argument("--load", type=str, default=None, help="Path to checkpoint model to resume from")
    parser.add_argument("--n-envs", type=int, default=4, help="Number of parallel environments for training")
    parser.add_argument("--lr", type=float, default=3e-4, help="PPO learning rate")
    parser.add_argument("--render", action="store_true", help="Open a live Pygame window to watch the rocket learn in real time")
    parser.add_argument("--fps", type=int, default=60, help="Target FPS for live rendering (default: 60)")

    args = parser.parse_args()
    train(
        total_timesteps=args.steps,
        seed=args.seed,
        out_model_path=args.out,
        save_freq=args.save_freq,
        log_dir=args.log_dir,
        load_model_path=args.load,
        n_envs=args.n_envs,
        learning_rate=args.lr,
        render=args.render,
        fps=args.fps,
    )
