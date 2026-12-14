# Winking Snake RL

A reinforcement learning playground built around a custom Snake variant where the snake can do more than just move: it can `wink` and `poop` to create strategic trade-offs, avoid danger, and optimize long-term reward. This project is designed for experimentation, learning, and comparing RL algorithms on a non-trivial environment inspired by classic Snake but enriched with new mechanics.

## Why this project exists

This repository is not just a toy snake clone. It is an RL research / learning sandbox for exploring how agents behave in a more interesting environment where simple movement decisions are no longer enough.

The snake is given a special ability:

- `wink`: a tactical body-shrinking move that can reduce the snake's length and create a new kind of strategic decision
- `poop`: a hazard/obstacle created by the wink process, which changes the environment and introduces additional planning pressure

The goal is to teach an agent to balance:

- collecting apples
- surviving collisions and walls
- managing body length
- interpreting environmental hazards
- choosing when a special move is actually worth it

This makes the game feel closer to a lightweight RL challenge environment than a simple arcade game.

## Core idea

Classic Snake only asks the agent to maximize food intake while avoiding death. In this project, the environment evolves into a more expressive RL task:

- the snake can move normally (`ahead`, `left`, `right`)
- the snake also has a `wink` action that can shrink its size and create additional complexity
- in advanced variants, `poop` is placed in the environment, blocking space and changing the state distribution

The project is built around the idea that RL agents should be tested on environments that are interesting, partially adversarial, and rich enough to highlight learning behavior.

## What is included

The repo currently includes:

- multiple Snake environment variants with increasing complexity
- a DQN implementation with replay memory and target network
- RL-Glue style training abstraction
- live visual training / demo rendering with pygame
- model checkpointing and logging
- evaluation of saved models
- experimental environments for comparing algorithms on the same task

## Environment progression

The project includes a staged set of environments:

### 1. `SimpleSnake`

Basic snake environment with:

- 3 actions: `ahead`, `right`, `left`
- a compact observation vector capturing food direction, danger, and grid fullness

### 2. `SimpleSnake2`

A position-independent variant with a smaller observation space.

### 3. `WinkerSnake`

Adds the special `wink` capability.

- 4 actions: `ahead`, `right`, `left`, `wink`
- the model must learn whether shrinking the body is beneficial or harmful
- reward structure accounts for both regular food gains and the penalty of using `wink`

### 4. `WinkerSnake2`

Position-independent version of the wink environment.

### 5. `WinkNPoopSnake`

Adds the poop mechanic.

- `wink` can create visible poop tiles
- poison-like obstacle cells affect path planning and decision-making
- state representation includes poop awareness

### 6. `WinkNPoopSnake2`

The most advanced environment in the repo.

- includes the canditional representation of poop hazard information
- builds a richer state signal for the agent
- used as the main experimental environment in training

## RL setup

The project uses a standard Deep Q-Network agent plus experience replay:

- `agents/dqn_agent.py`
- replay buffer for transitions
- target network synchronization
- epsilon-greedy exploration
- training checkpoint saving

This is the current baseline, and the repository is explicitly designed to support adding more algorithms such as:

- Actor-Critic
- PPO
- Q-planning / model-based variants
- other comparison baselines for the same environment

The open-source orientation is deliberate: this repo is meant to be extended and benchmarked, not just solved once.

## Repository structure

```text
.
├── agents/
│   └── dqn_agent.py                 # DQN implementation
├── config/
│   ├── __init__.py
│   └── settings.py                  # single source of truth loading `.env`
├── environment/
│   ├── __init__.py
│   ├── snake.py                    # Snake mechanics: body movement, wink, poop
│   └── snake_env.py                # RL environments and reward logic
├── visualizer/
│   └── pygame_visualizer.py        # GUI renderer for live training/demo
├── rlglue/
│   ├── agent.py
│   ├── environment.py
│   └── rl_glue.py
├── models/                         # trained checkpoints + log
├── results/
├── old_approaches/                 # older experiments / prototypes
├── temp_folder/                    # scratch code and exploratory work
├── train.py                        # main training entry point
├── test.py                         # evaluate a saved model
├── debug.py                        # manual environment debugging / controls
├── runner.py                       # quick runner script for a simple loop
├── fine_tune.py                    # finetuning workflow for saved models
├── .env.example                    # template for all experimentation settings
├── .env                            # local experimentation config (git-ignored)
├── Readme.md
└── requirements (if present in environment) or project dependencies
```

## Configuration (`.env` + `config/settings.py`)

All experimentation constants (environment selection, grid size, apple count, episode counts, DQN hyperparameters, fine-tuning overrides, and visualizer FPS/headless toggles) are centralized in `.env` and loaded through `config/settings.py` as a single source of truth.

- Copy `.env.example` to `.env` and edit values there - no need to modify Python scripts to run new experiments.
- `config/settings.py` automatically reads `.env` (with sensible defaults if `.env` is absent) and feeds `train.py`, `test.py`, `fine_tune.py`, `debug.py`, and `runner.py`.

## Training workflow

The main training entry point is `train.py`.

Via `.env` (`config/settings.py`), you can configure:

- environment type (`SELECTED_ENV`)
- agent type (`SELECTED_AGENT`)
- grid size (`GRID_ROWS`, `GRID_COLS`)
- apple count (`APPLE_COUNT`)
- episode count (`NUM_EPISODES`) and DQN hyperparameters
- headless vs. live rendering (`HEADLESS`, `DEMO_FPS`, `TRAIN_FPS`)

The current default training configuration selects the richer `WinkNPoopSnake2` environment with a DQN agent.

Training features include:

- headless mode for fast runs
- live window rendering when desired
- periodic episode summaries
- greedy demo episodes after checkpoints
- model and CSV logging in `models/`

## Quick start

### 1. Install dependencies

Use Python 3.10+ and install the main dependencies:

```bash
pip install numpy pandas pygame torch
```

If you are using a project-specific environment, also make sure your package environment has the same dependencies.

### 2. Configure your experiment (optional)

Copy `.env.example` to `.env` and adjust any parameters (environment, grid size, episodes, learning rate, `HEADLESS=true/false`, etc.):

```bash
cp .env.example .env
```

If you skip this step, `config/settings.py` uses the default values.

### 3. Train a model

```bash
python train.py
```

This will start training using the settings defined in `.env` / `config/settings.py`.

### 4. Test a saved model

```bash
python test.py
```

The script loads a saved checkpoint from `models/` and runs a greedy policy evaluation.

### 5. Debug or control the environment manually

```bash
python debug.py
```

This is especially useful for inspecting the custom environment behavior, especially the `wink` and `poop` logic (configure `DEBUG_ENV`, `DEBUG_GRID_ROWS`, `DEBUG_GRID_COLS`, and `DEBUG_FPS` in `.env`).

### 6. Fine-tune a saved model

Set `FINETUNE_MODEL_NAME`, `FINETUNE_ENV`, and fine-tuning hyperparameters in `.env`, then run:

```bash
python fine_tune.py
```

### 7. Run a quick manual episode

```bash
python runner.py
```

## How the special abilities affect learning

The environment is designed to reward strategic behavior rather than purely greedy movement.

- `wink` is not free: it has a penalty and can help reduce length when it is beneficial
- `poop` adds an environmental hazard to the state space and makes path planning more interesting
- the agent must learn when to exploit the special move and when to avoid it

This creates a richer learning task than ordinary Snake and is a good candidate for benchmarking RL algorithms under a shared set of rules and reward dynamics.

## Research / experimentation goals

This repository is aimed at:

- learning and comparing RL algorithms on a custom environment
- building benchmark conditions for different policy architectures
- understanding how environment design affects RL behavior
- creating a fun and educational sandbox for experimentation

The current baseline is DQN, but the project is intentionally structured so newer approaches can be added and compared on the same task.

## Notes for contributors

If you want to contribute:

- add new environment variants under `environment/`
- keep reward logic consistent and interpretable
- post new model checkpoints under `models/`
- log results clearly for comparison
- document algorithm-specific training settings

The repository is best understood as an open-ended RL experimentation project rather than a single fixed game implementation.

## Acknowledgement

This project blends classic Snake gameplay with RL experimentation and a custom twist: strategic `wink` and `poop` mechanics. The result is a lightweight but insightful environment for learning and benchmarking reinforcement learning agents.

---
### Author
- Rohan Sali
