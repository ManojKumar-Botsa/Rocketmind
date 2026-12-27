"""
Interactive Desktop Simulation and Playback for RocketMind RL.
Supports Agent Mode (PPO autonomous landing) and Manual Pilot Mode for comparison/debugging.
Includes interactive controls: Pause, Reset, Mode Toggle, and Real-time Telemetry HUD.
"""

import argparse
import os
import sys
import numpy as np

try:
    import pygame
except ImportError:
    pygame = None

from stable_baselines3 import PPO

from rocketmind.config import RocketConfig
from rocketmind.env import RocketLanderEnv
from rocketmind.renderer import RocketRenderer


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def run_interactive_player(
    model_path: str = "models/ppo_rocket.zip",
    start_manual: bool = False,
    fps: int = 30,
    seed: int = 42,
):
    """Runs interactive Pygame application with Agent and Manual control options."""
    if pygame is None:
        print("[!] Error: Pygame is required for desktop simulation window.")
        sys.exit(1)

    print("=" * 70)
    print("      [*] RocketMind RL - Interactive Desktop Flight Simulator        ")
    print("=" * 70)
    print("Controls:")
    print("  [SPACE]        : Pause / Resume simulation")
    print("  [R]            : Reset to new initial state")
    print("  [M]            : Toggle between Agent Mode and Manual Pilot Mode")
    print("  [W] or [UP]    : Main Engine Throttle (Manual Mode)")
    print("  [S] or [DOWN]  : Engine Cut / Idle (Manual Mode)")
    print("  [A] or [LEFT]  : Steer Left / CCW Torque (Manual Mode)")
    print("  [D] or [RIGHT] : Steer Right / CW Torque (Manual Mode)")
    print("  [ESC]          : Exit simulation")
    print("=" * 70)

    # Check model file availability
    model = None
    is_manual = start_manual

    if not is_manual:
        if os.path.exists(model_path):
            print(f"[OK] Loading PPO policy from: {model_path}")
            try:
                model = PPO.load(model_path)
            except Exception as e:
                print(f"[!] Warning: Failed to load model ({e}). Starting in Manual Pilot mode.")
                is_manual = True
        else:
            print(f"[!] Notice: Model not found at '{model_path}'.")
            print("    Starting in Manual Pilot mode. (You can train a model with 'python train.py')")
            is_manual = True

    cfg = RocketConfig()
    env = RocketLanderEnv(config=cfg)
    renderer = RocketRenderer(config=cfg, render_fps=fps)

    # Initialize Pygame window
    renderer.init_display()

    # Manual control variables
    manual_throttle = 0.0
    manual_torque = 0.0

    current_seed = seed
    obs, info = env.reset(seed=current_seed)
    is_paused = False
    running = True

    while running:
        # 1. Event Handling
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    is_paused = not is_paused
                elif event.key == pygame.K_r:
                    current_seed += 1
                    obs, info = env.reset(seed=current_seed)
                    manual_throttle = 0.0
                    manual_torque = 0.0
                elif event.key == pygame.K_m:
                    if model is not None:
                        is_manual = not is_manual
                        manual_throttle = 0.0
                        manual_torque = 0.0
                        print(f"[*] Switched to: {'MANUAL PILOT' if is_manual else 'AGENT (PPO)'}")
                    else:
                        print("[!] Cannot switch to Agent mode: No trained model loaded.")

        # 2. Manual Controls Input Polling
        keys = pygame.key.get_pressed()
        if is_manual:
            # Throttle control
            if keys[pygame.K_w] or keys[pygame.K_UP]:
                manual_throttle = min(1.0, manual_throttle + 0.05)
            elif keys[pygame.K_s] or keys[pygame.K_DOWN]:
                manual_throttle = max(0.0, manual_throttle - 0.1)
            else:
                # Slowly decay throttle if key not held
                manual_throttle = max(0.0, manual_throttle - 0.02)

            # Steering / Torque control
            if keys[pygame.K_a] or keys[pygame.K_LEFT]:
                manual_torque = max(-1.0, manual_torque - 0.2)
            elif keys[pygame.K_d] or keys[pygame.K_RIGHT]:
                manual_torque = min(1.0, manual_torque + 0.2)
            else:
                manual_torque = 0.0

            action = np.array([manual_throttle, manual_torque], dtype=np.float32)
            mode_text = "MANUAL PILOT"
        else:
            # Autonomous Agent Control
            if model is not None:
                action, _ = model.predict(obs, deterministic=True)
            else:
                action = np.zeros(2, dtype=np.float32)
            mode_text = "AGENT (PPO)"

        # 3. Step Simulation if not paused
        if not is_paused:
            obs, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                # Briefly pause on terminal outcome before reset
                for _ in range(int(fps * 1.2)):
                    renderer.render(
                        physics=env.physics,
                        action=action,
                        reward=env.last_reward,
                        total_reward=env.total_episode_reward,
                        step_count=env.step_count,
                        status_text=env.last_status,
                        mode_text=mode_text,
                        is_paused=False,
                    )
                    pygame.event.pump()
                    if not pygame.get_init():
                        break

                current_seed += 1
                obs, info = env.reset(seed=current_seed)
                manual_throttle = 0.0
                manual_torque = 0.0

        # 4. Render Frame
        renderer.render(
            physics=env.physics,
            action=action,
            reward=env.last_reward,
            total_reward=env.total_episode_reward,
            step_count=env.step_count,
            status_text=env.last_status,
            mode_text=mode_text,
            is_paused=is_paused,
        )

    renderer.close()
    env.close()
    print("[OK] Simulation closed cleanly.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Interactive RocketMind RL player and manual flight simulator.")
    parser.add_argument("--model", type=str, default="models/ppo_rocket.zip", help="Path to trained PPO model zip")
    parser.add_argument("--manual", action="store_true", help="Start directly in manual pilot comparison mode")
    parser.add_argument("--fps", type=int, default=30, help="Simulation render FPS (default: 30)")
    parser.add_argument("--seed", type=int, default=42, help="Initial environment seed")

    args = parser.parse_args()
    run_interactive_player(
        model_path=args.model,
        start_manual=args.manual,
        fps=args.fps,
        seed=args.seed,
    )
