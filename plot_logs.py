"""
Visualization utility to plot training returns, episode lengths, and success rates from logs.
Generates publication-quality charts using Matplotlib.
"""

import argparse
import glob
import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def plot_training_logs(log_dir: str = "logs/", out_image: str = "training_progress.png", show: bool = False):
    """Parses training logs and creates multi-panel progress visualization."""
    csv_path = os.path.join(log_dir, "training_metrics.csv")
    monitor_files = glob.glob(os.path.join(log_dir, "*.monitor.csv"))
    
    has_metrics_csv = os.path.exists(csv_path) and os.path.getsize(csv_path) > 60
    has_monitor_csv = len(monitor_files) > 0

    if not has_metrics_csv and not has_monitor_csv:
        print(f"[!] No valid log files found in '{log_dir}'.")
        print("Please run training first: python train.py --steps 5000")
        return

    print(f"Loading training logs from '{log_dir}'...")

    plt.style.use("seaborn-v0_8-darkgrid" if "seaborn-v0_8-darkgrid" in plt.style.available else "default")

    if has_metrics_csv:
        try:
            df = pd.read_csv(csv_path, on_bad_lines="skip")
        except Exception:
            df = pd.read_csv(csv_path)
        fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=False)
        fig.suptitle("RocketMind RL - Training Convergence & Performance", fontsize=14, fontweight="bold", y=0.98)

        # 1. Episode Return Plot
        axes[0].plot(df["timestep"], df["ep_rew_mean"], color="#007acc", lw=2, label="Mean Episode Return")
        axes[0].set_ylabel("Mean Return", fontsize=11, fontweight="bold")
        axes[0].set_title("Training Reward Progression", fontsize=12)
        axes[0].grid(True, linestyle="--", alpha=0.6)
        axes[0].legend(loc="upper left")

        # 2. Episode Length Plot
        axes[1].plot(df["timestep"], df["ep_len_mean"], color="#e67e22", lw=2, label="Mean Episode Length (Steps)")
        axes[1].set_ylabel("Steps per Episode", fontsize=11, fontweight="bold")
        axes[1].set_title("Flight Duration Evolution", fontsize=12)
        axes[1].grid(True, linestyle="--", alpha=0.6)
        axes[1].legend(loc="upper left")

        # 3. Success Rate Plot
        axes[2].plot(df["timestep"], df["success_rate"], color="#27ae60", lw=2, label="Landing Success Rate (%)")
        axes[2].set_xlabel("Total Training Timesteps", fontsize=11, fontweight="bold")
        axes[2].set_ylabel("Success Rate (%)", fontsize=11, fontweight="bold")
        axes[2].set_ylim(0, 105)
        axes[2].set_title("Autonomous Landing Success Rate", fontsize=12)
        axes[2].grid(True, linestyle="--", alpha=0.6)
        axes[2].legend(loc="upper left")
    else:
        # Load from monitor csv files
        all_dfs = []
        for mf in monitor_files:
            try:
                m_df = pd.read_csv(mf, skiprows=1)
                all_dfs.append(m_df)
            except Exception:
                pass
        
        if not all_dfs:
            print("[!] Unable to parse monitor CSV files.")
            return

        combined = pd.concat(all_dfs, ignore_index=True)
        fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=False)
        fig.suptitle("RocketMind RL - Episode Logs (Monitor)", fontsize=14, fontweight="bold", y=0.98)

        axes[0].plot(combined.index + 1, combined["r"], color="#007acc", lw=1.5, marker="o", markersize=3, label="Episode Return")
        axes[0].set_ylabel("Return", fontsize=11, fontweight="bold")
        axes[0].set_title("Episode Reward", fontsize=12)
        axes[0].grid(True, linestyle="--", alpha=0.6)
        axes[0].legend(loc="upper left")

        axes[1].plot(combined.index + 1, combined["l"], color="#e67e22", lw=1.5, marker="s", markersize=3, label="Episode Length")
        axes[1].set_xlabel("Episode Number", fontsize=11, fontweight="bold")
        axes[1].set_ylabel("Steps", fontsize=11, fontweight="bold")
        axes[1].set_title("Episode Flight Steps", fontsize=12)
        axes[1].grid(True, linestyle="--", alpha=0.6)
        axes[1].legend(loc="upper left")

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(out_image, dpi=200)
    print(f"[OK] Plot successfully saved to: {out_image}")

    if show and not plt.fignum_exists(fig.number):
        plt.show()
    return fig


def watch_training_logs(log_dir: str = "logs/", interval_sec: int = 3):
    """Continuously monitors log directory and auto-refreshes charts live on screen."""
    print(f"[*] Starting live log monitor on '{log_dir}' (auto-refreshing every {interval_sec}s)...")
    print("    Press Ctrl+C or close the window to stop.")
    plt.ion()

    fig = None
    try:
        while True:
            if fig is not None:
                plt.close(fig)
            fig = plot_training_logs(log_dir=log_dir, show=False)
            if fig is not None:
                plt.pause(interval_sec)
            else:
                import time
                time.sleep(interval_sec)
    except KeyboardInterrupt:
        print("\n[OK] Live monitor stopped.")
    finally:
        plt.ioff()
        if fig is not None:
            plt.close("all")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot RocketMind RL training performance.")
    parser.add_argument("--log-dir", type=str, default="logs/", help="Directory containing training logs")
    parser.add_argument("--out", type=str, default="training_progress.png", help="Output file path for generated chart")
    parser.add_argument("--show", action="store_true", help="Display the plot window")
    parser.add_argument("--watch", action="store_true", help="Continuously auto-refresh plot window as new episodes complete")
    parser.add_argument("--interval", type=int, default=3, help="Refresh interval in seconds for --watch (default: 3)")

    args = parser.parse_args()
    if args.watch:
        watch_training_logs(log_dir=args.log_dir, interval_sec=args.interval)
    else:
        plot_training_logs(log_dir=args.log_dir, out_image=args.out, show=args.show)
