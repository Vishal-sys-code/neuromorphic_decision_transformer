"""
Offline RL package for Neuromorphic Decision Transformer on MuJoCo / D4RL benchmarks.
Designed and isolated for high-fidelity continuous control robotics experimentation.
"""

from importlib import import_module
from pathlib import Path
from typing import Any, Dict, Tuple

__version__ = (Path(__file__).resolve().parent.parent / "VERSION").read_text(
    encoding="utf-8"
).strip()

_API_EXPORTS: Dict[str, Tuple[str, str]] = {
    "SNNDTMuJoCo": ("offline_rl.models.snn_dt_mujoco", "SNNDTMuJoCo"),
    "ContinuousSnnDecisionTransformer": (
        "offline_rl.models.snn_dt_mujoco",
        "ContinuousSnnDecisionTransformer",
    ),
    "get_env_dims": ("offline_rl.models.snn_dt_mujoco", "get_env_dims"),
    "train_offline": ("offline_rl.training.train_offline", "train_offline"),
    "evaluate_mujoco": ("offline_rl.evaluation.evaluate_mujoco", "evaluate_mujoco"),
}

__all__ = ["__version__", *_API_EXPORTS]


def __getattr__(name: str) -> Any:
    if name not in _API_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    module_name, attribute_name = _API_EXPORTS[name]
    value = getattr(import_module(module_name), attribute_name)
    globals()[name] = value
    return value


def __dir__():
    return sorted((*globals(), *_API_EXPORTS))
