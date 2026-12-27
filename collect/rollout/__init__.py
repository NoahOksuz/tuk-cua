"""cua22 rollout service: N tasks x K samples on the shared VM pool (queue-backed). See docs/ROLLOUT_SERVICE.md."""
from .service import RolloutError, RolloutService, load_task_index, parse_task  # noqa: F401

__all__ = ["RolloutService", "RolloutError", "parse_task", "load_task_index"]
