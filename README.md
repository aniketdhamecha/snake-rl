# 🧠 Self-Learning Snake Game using Double DQN & BFS Pathfinder

An expert-level, AI-controlled Snake game built in Python using **PyTorch**, **Pygame**, **NumPy**, and **Matplotlib**. The agent learns dynamically through Reinforcement Learning (Deep Q-Learning) and is equipped with continuous lookahead depth perception and a BFS tail-connection pathfinder to achieve extremely high scores.

*Released/Last Updated: May 28, 2026*
<!-- Project Release Date: 2026-05-28 -->

---

## 🚀 Key Features

* **Double DQN (Deep Q-Network)**: Stabilizes Q-value predictions using active and target neural network weight synchronization (every game), resolving the classic "moving target" problem in deep RL.
* **Tail-Connection Pathfinder (20-Feature State)**: Runs an optimized Breadth-First Search (BFS) pathfinder before every move to verify if the snake's head maintains a valid exit route back to its moving tail. This completely eliminates self-trapping coiling loops ("big boxes").
* **lookahead Depth Sensors**: continuous distance-to-collision tracking provides the network with "depth perception," helping it avoid tight, risky corridors.
* **Dynamic Survival Rewards**: Step penalty dynamically scales from `-0.1` (fast food gathering) down to `0.0` (pure survival) as the snake grows longer, shifting the priority from speed to safe, defensive perimeter play.
* **Interactive Speed Controls**:
  * `Spacebar`: Pause / Resume training at any time.
  * `Up Arrow`: Speed up Pygame target FPS (up to 500 FPS).
  * `Down Arrow`: Slow down target FPS (down to 5 FPS).
* **10x-50x Headless Mode**: Train at maximum CPU/GPU capability without rendering the visual Pygame board or Matplotlib plots using the `--headless` flag.
* **Auto-Recovery & Legacy Backups**: Automatically parses model checkpoint weights at `./model/model.pth`. If a shape mismatch is detected, it securely backs up the legacy model and restarts training seamlessly.

---

## 📁 Repository Structure

```
snake-rl/
│
├── train.py            # Main training loop orchestrator & CLI parser
├── agent.py            # DQN Agent, Replay Memory, BFS & Pathfinder state calculations
├── game.py             # Grid-based Pygame environment, controls & step rewards
├── model.py            # PyTorch Deep Q-Network & QTrainer logic
├── helper.py           # Real-time Matplotlib interactive charting
├── requirements.txt    # Project dependency manifest
├── .gitignore          # Rules to exclude caching & local checkpoints
└── model/
    └── model.pth       # Saved active neural network checkpoint
```

---

## 🛠️ Installation & Setup

### 1. Clone the Repository
```powershell
git clone https://github.com/aniketdhamecha/snake-rl.git
cd snake-rl
```

### 2. Install Dependencies
This project uses **Pygame Community Edition (pygame-ce)** for robust support on modern Python versions (including Python 3.14.2):
```powershell
pip install pygame-ce torch numpy matplotlib
```
*(Alternatively, run `pip install -r requirements.txt`)*

---

## 🎮 How to Run

### 1. Visual Mode (With Pygame & Real-time Charting)
Watch the snake learn and pathfind in real-time, complete with live statistics plotting:
```powershell
python train.py
```

### 2. Headless Mode (Maximum Speed)
Train the agent at the absolute limits of your CPU/GPU hardware (bypassing all GUI rendering and plotting overheads):
```powershell
python train.py --headless
```

---

## 🧠 Reinforcement Learning Mechanics

### 1. State Space (20 Handcrafted Features)
1. **Immediate Danger** (3 features): Is there an obstacle 1 grid cell away (Straight, Right, Left) relative to current heading?
2. **Direction** (4 features): One-hot encoding of current heading (Left, Right, Up, Down).
3. **Food position** (4 features): Location of food relative to snake head (Left, Right, Up, Down).
4. **Depth Sensors** (3 features): Normalized continuous values (`1.0 / distance_to_collision`) in the Straight, Right, and Left directions.
5. **Trapping Pocket Sensors** (3 features): BFS search pocket size ratios, showing if the area has less space than the snake's current length.
6. **Tail-Connection Sensors** (3 features): BFS pathfinding indicators (`1.0` or `0.0`) showing if the snake can still trace a path back to its tail after making a turn.

### 2. Action Space
* `[1, 0, 0]` $\rightarrow$ **Continue Straight**
* `[0, 1, 0]` $\rightarrow$ **Turn Right** (relative to heading)
* `[0, 0, 1]` $\rightarrow$ **Turn Left** (relative to heading)

### 3. Rewards & Penalties
* **Eating Food**: `+10`
* **Colliding with Wall or Body**: `-10`
* **Idle loop / Spinning Timeout**: `-10` (triggered if snake moves > `100 * length` steps without eating food)
* **Step Penalty**: Scales down from `-0.1` to `0.0` based on length.
