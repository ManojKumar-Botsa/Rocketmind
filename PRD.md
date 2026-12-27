# RocketMind RL — Product Requirements Document (PRD)

**Version:** 1.0  
**Status:** Implementation specification  
**Product type:** Local desktop simulation + reinforcement-learning training environment  
**Primary stack:** Python, Gymnasium, Stable-Baselines3, PPO, Pygame, NumPy, Matplotlib

## 1. Product vision

Build an interactive 2D rocket landing simulator where a reinforcement-learning agent learns to land a rocket safely under a simplified, explicit physics model. The agent must start untrained and improve through repeated environment interaction, reward feedback, and policy updates.

The application should make the RL process observable: users can inspect the rocket, physics telemetry, episode outcomes, training reward, success rate, and model checkpoints.

This is an educational simulation, not a certified aerospace simulator or a controller for real rockets.

## 2. Goals

1. Implement a deterministic, testable physics environment with randomized initial conditions.
2. Expose a Gymnasium-compliant API: `reset()` and `step()`.
3. Train a genuine continuous-control agent using PPO from a newly initialized policy.
4. Visualize the simulation in Pygame without tying training speed to rendering speed.
5. Record metrics and evaluate the trained model on held-out randomized episodes.
6. Provide simple setup/run commands and clear troubleshooting documentation.
7. Make the architecture modular so future physics, reward, or algorithm changes are manageable.

## 3. Non-goals

- Controlling a real rocket or providing flight-qualified dynamics.
- Claiming full compliance with every real-world aerospace law or engineering effect.
- Hardcoded rules that steer the rocket to a successful landing.
- A prerecorded animation presented as agent learning.
- Guaranteed success after a fixed number of timesteps.
- 3D graphics, multiplayer, cloud accounts, or online services in v1.

## 4. Target users

- Students learning reinforcement learning and dynamics.
- Developers demonstrating PPO continuous control.
- Hackathon judges evaluating real learning behavior, reproducibility, and observability.

## 5. User experience

The user can:
- Install dependencies in a virtual environment.
- Train a new policy from scratch.
- Watch an untrained or trained agent in a 2D Pygame window.
- Pause, resume, reset, and step through episodes.
- Use manual controls as a comparison/debug mode.
- See altitude, position, horizontal/vertical velocity, angle, angular velocity, fuel, throttle, reward, episode, and terminal status.
- Evaluate on randomized initial states.
- Plot training returns and inspect saved checkpoints.
- Save and reload models without retraining.

## 6. System architecture

### 6.1 Physics environment
Owns state transitions, physical parameters, reward computation, episode termination, random initialization, and info metrics. Must not contain a hand-authored landing policy.

### 6.2 RL trainer
Uses Stable-Baselines3 PPO with an MLP policy and continuous Gymnasium `Box` actions. Initializes a fresh policy unless the user explicitly requests loading a checkpoint. Saves model checkpoints and TensorBoard/CSV logs.

### 6.3 Pygame renderer
Displays the current environment state. Rendering is separate from training so headless training can run faster than real time. Supports agent and manual modes.

### 6.4 Evaluation
Runs deterministic policy evaluation across seeded, randomized episodes. Reports success rate, average return, return standard deviation, landing horizontal/vertical speed, landing position error, fuel remaining, and outcome counts.

### 6.5 Utilities
Plot training returns and provide CLI arguments for training steps, model path, episode count, rendering mode, and random seeds.

## 7. Physics requirements

Use a 2D model with:
- Horizontal position `x` in meters.
- Altitude `y` in meters, with ground at `y = 0`.
- Horizontal velocity `vx` and vertical velocity `vy` in m/s.
- Body angle `theta` in radians, where zero points upright.
- Angular velocity `omega` in rad/s.
- Fuel mass and total mass in kg.

Initial Earth-gravity target: `g = 9.81 m/s²`.

A simplified drag model may use:
`Fd = 0.5 * rho * Cd * A * speed²`, acting opposite the velocity vector.

For thrust `T` and angle `theta`:
`ax = (T * sin(theta) + drag_x) / mass`
`ay = (T * cos(theta) + drag_y) / mass - g`

For an abstract torque action:
`alpha = torque / inertia`

Fuel flow approximation:
`mdot = T / (Isp * g0)`

Integrate using a documented numerical method and fixed timestep. State units, sign conventions, constants, and simplifications must be documented. Never describe the simplified model as fully realistic. Keep constants configurable.

Important implementation quality:
- Avoid division by zero at near-zero speed.
- Clip actions to valid bounds.
- Ensure state values remain finite.
- Treat ground contact as a terminal event.
- Define success from landing conditions, not just touching the ground.
- Add unit tests for gravity, thrust direction, fuel depletion, action clipping, terminal conditions, and observation bounds.

## 8. Observation and action space

Continuous action space:
- `throttle ∈ [0, 1]`
- `torque_command ∈ [-1, 1]`

Observation should include enough state for control:
- normalized horizontal position
- normalized altitude
- normalized horizontal velocity
- normalized vertical velocity
- normalized angle
- normalized angular velocity
- normalized remaining fuel

Use finite `float32` observations and a Gymnasium `Box` observation space. The environment must pass `stable_baselines3.common.env_checker.check_env`.

Do not hide important dynamics from the agent without explicitly treating the environment as partially observable.

## 9. Reward design

Use a documented reward with:
- Dense shaping for moving toward the landing pad.
- Penalties for high horizontal and vertical speed.
- Penalties for excessive tilt and angular velocity.
- A modest per-step cost to encourage efficient landing.
- Fuel-use penalty that does not overwhelm safe control.
- Strong terminal positive reward for safe landing.
- Strong terminal negative reward for crash, out-of-bounds, or unsafe ground contact.

Initial success constraints (tunable):
- `abs(x - pad_x) <= 4 m`
- `abs(vy) <= 2.5 m/s`
- `abs(vx) <= 1.5 m/s`
- `abs(theta) <= 8 degrees`
- `abs(omega) <= 0.25 rad/s`

Reward shaping must not accidentally reward reckless descent, spinning, hovering forever, or simply maximizing episode length. Add tests and inspect rollouts. Report reward components in `info` for debugging when practical.

## 10. Training requirements

- Algorithm: PPO as default; continuous actions.
- Policy: MLP, modest architecture such as `[128, 128]`.
- Fresh training starts with random policy weights.
- CLI supports `--steps`, `--seed`, `--out`, and optional resume/load.
- Checkpoints are saved periodically.
- Log episode return, episode length, terminal status, success rate where possible, and training timesteps.
- Training must work without opening Pygame.
- Set and document random seeds for reproducibility.
- Provide a short smoke-test mode and a longer training command.
- Do not claim a model is trained unless training actually ran and produced a checkpoint.
- Add optional SAC only after PPO baseline works; do not implement multiple algorithms at the expense of a tested core.

## 11. Visualization requirements

Pygame window should show:
- Rocket and landing pad, with rocket angle and thrust flame.
- Terrain/ground and a simple background.
- Telemetry panel.
- Current action, reward, fuel, episode status.
- Training/inference mode label.
- Controls: Space pause/resume, R reset, Esc quit; document any additional controls.
- Manual mode with clear controls for thrust and torque.

The renderer must tolerate terminal states and avoid crashing if a model file is missing. Provide a helpful error message and manual mode fallback.

## 12. Evaluation and acceptance criteria

### Engineering acceptance
- All Python files compile.
- Environment passes Gymnasium and Stable-Baselines3 environment checks.
- Unit tests pass.
- `python train.py --steps 1000` completes as a smoke test and saves a model.
- Pygame manual mode launches.
- Agent mode loads a saved model and runs episodes.
- Evaluation completes on at least 10 seeded episodes and prints a summary.
- CSV/log plotting works when logs exist.
- README commands match actual CLI behavior.

### Learning acceptance
- Metrics reflect actual model/environment interaction.
- No hardcoded controller is used for agent mode.
- Success rate and landing speeds are measured on multiple randomized initial states.
- If the first training budget does not yield reliable landings, report that honestly and provide diagnostics rather than falsifying success.

### Quality acceptance
- Clear modular code, type hints where useful, docstrings, and informative errors.
- No hidden network calls or required API keys.
- Dependencies are pinned or bounded sensibly.
- Constants and reward weights are centralized and documented.
- No unexplained magic numbers where configuration would be clearer.

## 13. Deliverables

1. Complete runnable source tree.
2. `requirements.txt` or `pyproject.toml`.
3. README with Windows PowerShell and Linux/macOS instructions.
4. Environment unit tests and environment-check script.
5. PPO training script with checkpointing/logging.
6. Pygame visualization with manual and agent modes.
7. Evaluation CLI and plotting utility.
8. Sample configuration or documented defaults.
9. Honest notes on limitations and training outcomes.

## 14. Suggested project structure

```text
rocketmind-rl/
  rocketmind/
    __init__.py
    env.py
    physics.py
    config.py
    rewards.py
    renderer.py
  tests/
    test_physics.py
    test_env.py
  train.py
  evaluate.py
  play.py
  plot_logs.py
  requirements.txt
  README.md
  .gitignore
```

## 15. Risks and mitigations

- **Unstable learning:** reward shaping, randomized starts, inspect trajectories, evaluate separately, and tune based on evidence.
- **Reward hacking:** measure success conditions directly; inspect unsuccessful terminal states.
- **Incorrect physics assumptions:** document simplifications and test signs/units.
- **Slow training:** separate rendering, keep networks modest, use headless training.
- **False claims:** distinguish “code runs,” “training ran,” and “policy learned reliable landings.”
- **Overfitting to initial states:** evaluate with held-out random seeds and vary starting conditions.

## 16. Future enhancements

After the baseline works:
- Curriculum learning (start near pad, then increase altitude/initial velocity range).
- SAC comparison.
- Wind and variable-density atmosphere.
- Engine throttle lag and actuator limits.
- Observation noise and sensor delay.
- Trajectory plotting and replay.
- Ablation experiments comparing reward terms.
- Configurable Earth/Moon gravity.
