import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def _load_dotenv_file(env_path: Path) -> None:
    """Load key=value pairs from `.env` into os.environ without overwriting existing env vars."""
    try:
        from dotenv import load_dotenv
        load_dotenv(dotenv_path=env_path, override=False)
        return
    except ImportError:
        pass

    if not env_path.exists():
        return

    with open(env_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            os.environ.setdefault(key, value)


_load_dotenv_file(ROOT_DIR / ".env")


def _get_str(key: str, default: str) -> str:
    return os.environ.get(key, default).strip()


def _get_int(key: str, default: int) -> int:
    val = os.environ.get(key)
    return int(val.strip()) if val is not None and val.strip() != "" else default


def _get_float(key: str, default: float) -> float:
    val = os.environ.get(key)
    return float(val.strip()) if val is not None and val.strip() != "" else default


def _get_bool(key: str, default: bool) -> bool:
    val = os.environ.get(key)
    if val is None or val.strip() == "":
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


# ---------------------------------------------------------------------------
# Project Paths
# ---------------------------------------------------------------------------
MODELS_DIR = ROOT_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

RESULTS_DIR = ROOT_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

TRAINING_LOG_PATH = MODELS_DIR / "trained_model_log.csv"


# ---------------------------------------------------------------------------
# Registries (Environments & Agents)
# ---------------------------------------------------------------------------
from environment.snake_env import (
    SimpleSnake,
    SimpleSnake2,
    WinkerSnake,
    WinkerSnake2,
    WinkNPoopSnake,
    WinkNPoopSnake2,
)
from agents.dqn_agent import DQNAgent
from visualizer.pygame_visualizer import GRID_LOC, GRID_SIZE

ENVS = {
    "SimpleSnake": {"class": SimpleSnake, "states": 13, "actions": 3, "code": "SS"},
    "SimpleSnake2": {"class": SimpleSnake2, "states": 11, "actions": 3, "code": "SS2"},
    "WinkerSnake": {"class": WinkerSnake, "states": 13, "actions": 4, "code": "WS"},
    "WinkerSnake2": {"class": WinkerSnake2, "states": 11, "actions": 4, "code": "WS2"},
    "WinkNPoopSnake": {"class": WinkNPoopSnake, "states": 17, "actions": 4, "code": "WPS"},
    "WinkNPoopSnake2": {"class": WinkNPoopSnake2, "states": 15, "actions": 4, "code": "WPS2"},
}

AGENTS = {
    "DQNAgent": {"class": DQNAgent, "code": "DQN"},
}


# ---------------------------------------------------------------------------
# Training Settings (train.py)
# ---------------------------------------------------------------------------
SELECTED_ENV = _get_str("SELECTED_ENV", "WinkNPoopSnake2")
SELECTED_AGENT = _get_str("SELECTED_AGENT", "DQNAgent")

GRID_LAYOUT = (_get_int("GRID_ROWS", 20), _get_int("GRID_COLS", 20))
APPLE_COUNT = _get_int("APPLE_COUNT", 10)

NUM_EPISODES = _get_int("NUM_EPISODES", 2500)
PRINT_EVERY = _get_int("PRINT_EVERY", 500)
HEADLESS = _get_bool("HEADLESS", False)
DEMO_FPS = _get_int("DEMO_FPS", 60)
TRAIN_FPS = _get_int("TRAIN_FPS", 0)

ENV_INFO = {
    "grid_layout": GRID_LAYOUT,
    "grid_size": GRID_SIZE,
    "grid_location": GRID_LOC,
    "apple_count": APPLE_COUNT,
}

CELLS = GRID_LAYOUT[0] * GRID_LAYOUT[1]
MAX_STEPS_PER_EPISODE = _get_int("MAX_STEPS_MULTIPLIER", 10) * CELLS

AGENT_INFO = {
    "state_size": ENVS[SELECTED_ENV]["states"],
    "num_actions": ENVS[SELECTED_ENV]["actions"],
    "hidden_size": _get_int("HIDDEN_SIZE", 128),
    "lr": _get_float("LR", 1e-3),
    "gamma": _get_float("GAMMA", 0.99),
    "epsilon_start": _get_float("EPSILON_START", 1.0),
    "epsilon_end": _get_float("EPSILON_END", 0.05),
    "epsilon_decay_steps": _get_int("EPSILON_DECAY_MULTIPLIER", 300) * CELLS,
    "buffer_capacity": max(
        _get_int("BUFFER_CAPACITY_MIN", 50_000),
        _get_int("BUFFER_CAPACITY_MULTIPLIER", 100) * CELLS,
    ),
    "batch_size": _get_int("BATCH_SIZE", 64),
    "min_buffer_size": max(
        _get_int("MIN_BUFFER_SIZE_MIN", 1000),
        _get_int("MIN_BUFFER_SIZE_MULTIPLIER", 10) * CELLS,
    ),
    "target_sync_every": max(_get_int("TARGET_SYNC_MIN", 500), CELLS),
    "seed": _get_int("SEED", 0),
}


# ---------------------------------------------------------------------------
# Fine-Tuning Settings (fine_tune.py)
# ---------------------------------------------------------------------------
FINETUNE_ENV = _get_str("FINETUNE_ENV", "WinkerSnake")
FINETUNE_MODEL_NAME = _get_str(
    "FINETUNE_MODEL_NAME", "model_WinkerSnake_DQNAgent_YYYY-MM-DD_HH-MM-SS.pt"
)
LOAD_MODEL_PATH = MODELS_DIR / FINETUNE_MODEL_NAME

FINETUNE_ENV_INFO = {
    "grid_layout": (_get_int("FINETUNE_GRID_ROWS", 10), _get_int("FINETUNE_GRID_COLS", 10)),
    "grid_size": GRID_SIZE,
    "grid_location": GRID_LOC,
    "apple_count": _get_int("FINETUNE_APPLE_COUNT", 1),
}

FINETUNE_AGENT_OVERRIDES = {
    "lr": _get_float("FINETUNE_LR", 1e-4),
    "epsilon_start": _get_float("FINETUNE_EPSILON_START", 0.3),
    "epsilon_end": _get_float("FINETUNE_EPSILON_END", 0.05),
    "epsilon_decay_steps": _get_int("FINETUNE_EPSILON_DECAY_STEPS", 10_000),
    "buffer_capacity": _get_int("FINETUNE_BUFFER_CAPACITY", 50_000),
    "batch_size": _get_int("FINETUNE_BATCH_SIZE", 64),
    "min_buffer_size": _get_int("FINETUNE_MIN_BUFFER_SIZE", 500),
    "target_sync_every": _get_int("FINETUNE_TARGET_SYNC_EVERY", 500),
    "gamma": _get_float("FINETUNE_GAMMA", 0.99),
}

FINETUNE_NUM_EPISODES = _get_int("FINETUNE_NUM_EPISODES", 1_000)
FINETUNE_MAX_STEPS_PER_EPISODE = _get_int("FINETUNE_MAX_STEPS_PER_EPISODE", 500)
FINETUNE_PRINT_EVERY = _get_int("FINETUNE_PRINT_EVERY", 100)
FINETUNE_HEADLESS = _get_bool("FINETUNE_HEADLESS", False)
FINETUNE_DEMO_FPS = _get_int("FINETUNE_DEMO_FPS", 5)


# ---------------------------------------------------------------------------
# Evaluation Settings (test.py)
# ---------------------------------------------------------------------------
TEST_GRID_LAYOUT = (_get_int("TEST_GRID_ROWS", 5), _get_int("TEST_GRID_COLS", 5))
TEST_APPLE_COUNT = _get_int("TEST_APPLE_COUNT", 1)
TEST_NUM_EPISODES = _get_int("TEST_NUM_EPISODES", 5)
TEST_FPS = _get_int("TEST_FPS", 15)


# ---------------------------------------------------------------------------
# Manual Debugging Settings (debug.py)
# ---------------------------------------------------------------------------
DEBUG_ENV = _get_str("DEBUG_ENV", "WinkNPoopSnake2")
DEBUG_GRID_LAYOUT = (_get_int("DEBUG_GRID_ROWS", 5), _get_int("DEBUG_GRID_COLS", 5))
DEBUG_APPLE_COUNT = _get_int("DEBUG_APPLE_COUNT", 1)
DEBUG_FPS = _get_int("DEBUG_FPS", 2)


# ---------------------------------------------------------------------------
# Quick Runner Settings (runner.py)
# ---------------------------------------------------------------------------
RUNNER_GRID_NAME = _get_str("RUNNER_GRID_NAME", "Grid_10.png")
RUNNER_GRID_LAYOUT = (_get_int("RUNNER_GRID_ROWS", 10), _get_int("RUNNER_GRID_COLS", 10))
RUNNER_APPLE_COUNT = _get_int("RUNNER_APPLE_COUNT", 90)
RUNNER_FPS = _get_int("RUNNER_FPS", 5)
RUNNER_RENDER = _get_bool("RUNNER_RENDER", True)
