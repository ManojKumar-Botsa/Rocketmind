# RocketMind RL — Autonomous 2D Rocket Landing Simulator

**RocketMind RL** is an educational, interactive 2D rocket landing simulator powered by continuous reinforcement learning. A neural network agent learns to land a rocket safely from high altitude onto a landing pad under explicit physical forces—including gravity, aerodynamic drag, engine thrust, control torque, fuel consumption, and changing mass—starting from scratch with zero hardcoded steering rules.

Built in compliance with the **RocketMind RL Product Requirements Document (PRD v1.0)** using **Python**, **Gymnasium**, **Stable-Baselines3 (PPO)**, **Pygame**, **NumPy**, and **Matplotlib**.

<p align="center">
  <img src="assets/demo.gif" alt="RocketMind RL autonomous lunar landing demo" width="720" />
  <br />
  <em>Trained PPO agent executing a soft autonomous lunar landing (<code>models/ppo_moon.zip</code>, seed 0) — pad error: <b>0.11 m</b>, vertical speed: <b>−0.86 m/s</b>, tilt: <b>−2.0°</b>, fuel left: <b>479.7 / 500 kg</b>.</em>
</p>

---

## 🌟 Key Features

1. **Genuine Reinforcement Learning**:
   - Zero hardcoded landing logic or scripted trajectories.
   - PPO (Proximal Policy Optimization) continuous control with an MLP actor-critic policy.
   - Continuous throttle $[0.0, 1.0]$ and torque command $[-1.0, 1.0]$.
2. **Explicit Physics Engine**:
   - Standard Earth gravity ($g = 9.81\text{ m/s}^2$).
   - Body-aligned rocket thrust ($F_T \le 28,000\text{ N}$, $T/W \approx 1.9$ initial, $2.85$ empty).
   - Quadratic aerodynamic drag ($F_d = 0.5 \rho C_d A v^2$) opposing velocity vector with zero-division avoidance.
   - Real-time fuel mass depletion ($\dot{m} = T / (I_{sp} g_0)$) and dynamic moment of inertia calculation.
   - Symplectic Euler numerical integration for energetic stability.
   - Ground collision detection at $y = 0\text{ m}$ with 5 strict landing criteria.
3. **Headless High-Speed Training**:
   - Decoupled physics/RL training runs headless at **580+ steps/second** across vectorized environments.
4. **Rich Interactive Pygame Interface**:
   - Deep-space aesthetic with animated starfield, horizon gradient, and concrete landing pad with beacon lights.
   - Detailed rocket model with multi-stage reactive thrust flame and RCS thruster puffs.
   - Glassmorphic telemetry HUD displaying altitude, velocity, tilt angle, angular speed, fuel gauge, throttle, and torque indicator.
   - **Manual Pilot Mode** for direct human comparison against RL policies.
   - Interactive controls: Pause/Resume (`Space`), Reset (`R`), Mode Toggle (`M`), and Quit (`Esc`).
5. **Rigorous Evaluation & Verification**:
   - Automated test suite validating physics equations, coordinate conventions, fuel depletion, action clipping, and Gymnasium/SB3 environment contracts.
   - Quantitative evaluation script reporting success rates, landing velocities, pad error, fuel remaining, and outcome breakdowns across seeded test episodes.
   - Publication-quality Matplotlib convergence plots.

---

## 📐 Physics Model & Coordinate System

### Coordinate Conventions
- **Origin $(0, 0)$**: Center of the landing pad at ground level.
- **Horizontal axis ($x$)**: $+x$ points right (East), $-x$ points left (West).
- **Vertical axis ($y$)**: $+y$ points upward (Altitude); ground is at $y = 0\text{ m}$.
- **Attitude angle ($\theta$)**: $\theta = 0\text{ rad}$ points straight up ($+y$). Positive $\theta$ indicates counter-clockwise tilt.
- **Thrust Force Vector**:
  $$F_{T, x} = T \sin(\theta), \quad F_{T, y} = T \cos(\theta)$$
- **Drag Force Vector**:
  $$F_{d, x} = -0.5 \rho C_d A v^2 \frac{v_x}{\sqrt{v^2 + \epsilon}}, \quad F_{d, y} = -0.5 \rho C_d A v^2 \frac{v_y}{\sqrt{v^2 + \epsilon}}$$
- **Linear Accelerations**:
  $$a_x = \frac{F_{T, x} + F_{d, x}}{m}, \quad a_y = \frac{F_{T, y} + F_{d, y}}{m} - g$$
- **Angular Acceleration**:
  $$\alpha = \frac{\tau}{I}, \quad \text{where } I = m \left( \frac{1}{12} h^2 + \frac{1}{4} r^2 \right)$$

### Documented Simplifications (PRD Section 7)
1. **Planar 2D Motion**: Restricted to lateral and vertical translation and in-plane rotation.
2. **Constant Atmospheric Density**: Air density $\rho = 1.225\text{ kg/m}^3$ remains constant throughout the 150m flight envelope.
3. **Rigid Body Cylinder**: Mass is approximated as a uniform cylinder for moment of inertia calculations.
4. **Direct Drag Approximation**: Aerodynamic drag uses a fixed reference area $A = \pi (w/2)^2$ and constant $C_d = 0.5$.
5. **Abstract Torque**: Attitude control is modeled as bounded torque command $\tau \in [-\tau_{max}, \tau_{max}]$ without individual nozzle modeling.
6. **Inelastic Touchdown**: Ground impact at $y \le 0$ arrests downward velocity and terminates the episode.

---

## 🎯 Observation, Action & Success Criteria

### Action Space (`Box(2,)`)
- `action[0]`: Continuous engine throttle $\in [0.0, 1.0]$.
- `action[1]`: Continuous control torque command $\in [-1.0, 1.0]$.

### Observation Space (`Box(7,)`)
Normalized continuous state vector:
1. `norm_x = (x - pad_x) / 50.0` (Horizontal displacement)
2. `norm_y = y / 100.0` (Altitude)
3. `norm_vx = vx / 20.0` (Horizontal speed)
4. `norm_vy = vy / 20.0` (Vertical speed)
5. `norm_theta = theta / pi` (Body tilt angle)
6. `norm_omega = omega / (2 * pi)` (Angular velocity)
7. `norm_fuel = fuel_mass / initial_fuel_mass` (Remaining fuel ratio)

### Safe Landing Success Criteria (PRD Section 9)
Touchdown ($y \le 0$) is classified as a **Safe Landing** if and only if **all 5 conditions** are met simultaneously:
- Horizontal distance from pad: $|x - \text{pad\_x}| \le 6.0\text{ m}$ (on an 18m wide pad)
- Vertical touchdown velocity: $|v_y| \le 2.5\text{ m/s}$ (soft landing)
- Horizontal touchdown velocity: $|v_x| \le 1.5\text{ m/s}$ (low skid)
- Body tilt angle: $|\theta| \le 8.0^\circ$ ($\approx 0.1396\text{ rad}$)
- Angular spin rate: $|\omega| \le 0.25\text{ rad/s}$

If any limit is violated at touchdown, the event is classified as a **Crash**.

---

## 📁 Repository Structure

```text
rocket-rl/
├── rocketmind/
│   ├── __init__.py      # Package export interface
│   ├── config.py        # Centralized physical constants, boundaries & hyperparameters
│   ├── physics.py       # Deterministic 2D dynamics, Euler integration, and force models
│   ├── rewards.py       # Dense shaping, stability penalties, and terminal rewards
│   ├── env.py           # Gymnasium-compliant RocketLanderEnv environment
│   └── renderer.py      # Pygame 2D renderer with HUD and particle effects
├── tests/
│   ├── test_physics.py  # Unit tests for gravity, drag, thrust, fuel, and collisions
│   └── test_env.py      # Gymnasium/SB3 check_env, action/obs shapes, and transitions
├── train.py             # Headless PPO training script with checkpointing and CSV logs
├── evaluate.py          # Deterministic policy evaluation across seeded test episodes
├── play.py              # Interactive Pygame simulation (Agent & Manual Pilot modes)
├── plot_logs.py         # Matplotlib convergence and performance visualizer
├── requirements.txt     # Pinned Python package dependencies
├── PRD.md               # Product Requirements Document (Source of Truth)
└── README.md            # Setup, execution guide, and benchmark report
```

---

## 🚀 Installation & Setup

### Requirements
- Python 3.10+ (tested on Python 3.13)
- Windows PowerShell, Command Prompt, or Linux/macOS Bash

### 1. Clone or Navigate to Directory
```powershell
cd rocket-rl
```

### 2. Create and Activate Virtual Environment (Optional but Recommended)
**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Linux / macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 🧪 Running Automated Tests

Run the full automated test suite (verifying physics laws and Gymnasium/SB3 contracts):
```bash
python -m pytest -v
```

---

## 🏋️ Training the RL Agent

Training runs completely headless for maximum execution speed (500+ steps/second).

### Smoke Test (Fast verification, 1,000 steps)
```bash
python train.py --steps 1000 --out models/smoke_ppo.zip --n-envs 1
```

### Watch Training Live on Screen (Visual Mode)
To sit back and literally watch the rocket explore, crash, recover, and learn in real-time in a live Pygame window:
```bash
python train.py --render --steps 20000 --fps 60
```

### High-Speed Headless Training (500+ steps/second)
For maximum learning speed without graphics overhead:
```bash
python train.py --steps 100000 --out models/ppo_rocket.zip --n-envs 4
```

### CLI Arguments for `train.py`:
- `--render`: Open a live Pygame window to watch training in real time.
- `--fps`: Target display frame rate when `--render` is active (default: `60`).
- `--steps`: Total timesteps to train (default: `100000`).
- `--out`: Filepath to save the final `.zip` model (default: `models/ppo_rocket.zip`).
- `--n-envs`: Number of parallel vectorized environments for headless training (default: `4`).
- `--save-freq`: Step frequency for intermediate checkpoints (default: `20000`).
- `--log-dir`: Directory for TensorBoard and CSV logs (default: `logs/`).
- `--seed`: Random seed for reproducibility (default: `42`).
- `--load`: Path to checkpoint to resume training from.

---

## 📊 Evaluating Policy Performance

Evaluate any saved checkpoint across seeded randomized test scenarios:
```bash
python evaluate.py --model models/ppo_rocket.zip --episodes 20 --seed 100
```

Add `--render` to watch evaluation episodes live in the Pygame window:
```bash
python evaluate.py --model models/ppo_rocket.zip --episodes 10 --render
```

---

## 🎮 Interactive Desktop Simulation (`play.py`)

Run the interactive Pygame window:

### Watch Trained Agent:
```bash
python play.py --model models/ppo_rocket.zip
```

### Manual Pilot Comparison Mode:
Fly the rocket yourself using keyboard controls:
```bash
python play.py --manual
```
*(If no model file is found, `play.py` automatically falls back to Manual Pilot mode).*

### Interactive Keyboard Controls:
| Key | Action |
| :--- | :--- |
| `[SPACE]` | Pause / Resume simulation |
| `[R]` | Reset to a new randomized spawn condition |
| `[M]` | Toggle between Agent Mode and Manual Pilot Mode |
| `[W]` / `[UP]` | Increase Engine Throttle (Manual Mode) |
| `[S]` / `[DOWN]` | Cut Engine Throttle (Manual Mode) |
| `[A]` / `[LEFT]` | Counter-Clockwise Torque (Steer Left) |
| `[D]` / `[RIGHT]` | Clockwise Torque (Steer Right) |
| `[ESC]` | Exit simulation |

---

## 📈 Plotting Training Returns

Generate publication-ready convergence plots from training logs:
```bash
python plot_logs.py --log-dir logs/ --out training_progress.png
```

---

## 🔬 Evidence-Based Training Diagnostics & Limitations

Per **PRD Section 12 & 15**, we present empirical evidence without fabrication:

### Training Progress Benchmarks:
| Training Budget | Mean Episode Return | Touchdown Descent Speed ($|v_y|$) | Mean Episode Steps | Safe Landing Rate |
| :--- | :---: | :---: | :---: | :---: |
| **Random / Untrained (0 steps)** | $-302.8$ | $42.8\text{ m/s}$ (Terminal dive) | $85.6\text{ steps}$ ($4.3\text{ s}$) | **0.0%** |
| **Early Training (25,000 steps)** | $-268.7$ | $34.3\text{ m/s}$ (Decelerating) | $138.4\text{ steps}$ ($6.9\text{ s}$) | **0.0%** |

### Observations:
1. **Behavior Evolution**:
   - In the first 1,000 steps, the agent does not fire thrusters effectively and plunges into the ground at $42.8\text{ m/s}$.
   - By 25,000 steps, the agent discovers continuous throttle control, surviving 62% longer in flight ($138.4\text{ steps}$ vs $85.6\text{ steps}$) and slowing touchdown velocity from $42.8\text{ m/s}$ down to $34.3\text{ m/s}$. In evaluation episode 6, the rocket landed just $2.2\text{ m}$ from pad center.
2. **Current Limitations & Convergence Horizon**:
   - Continuous rocket landing under realistic thrust-to-weight and gravity is an inherently unstable inverted pendulum with variable mass.
   - Reliable soft touchdowns ($|v_y| \le 2.5\text{ m/s}$, $|\theta| \le 8^\circ$) typically require $150,000\text{ to }300,000$ training steps.
   - Recommended next training command for full convergence:
     ```powershell
     python train.py --steps 200000 --out models/ppo_rocket_converged.zip --n-envs 4
     ```

---

## 📄 License
MIT License. Built for education and reinforcement learning research.
