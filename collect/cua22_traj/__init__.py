"""cua22_traj: trajectory store, rejection-sampling filter and SFT converters for cua22 rollouts.

Public API (stable names, used by the rollout service):
    load_task_dir(task_dir, *, meta=None, success_threshold=1.0) -> record | None
    reward_from_task_dir(task_dir) -> (reward | None, status)
    ingest(path, store_dir, *, source, split, split_map=None, teacher_model=None, copy_images=False, ...)
    filter_store(store_dir, out_path, **options) / select_records(records, **options)
    iter_sft_holo(records, **options) / iter_sft_qwen35(records, **options)
    Store(store_dir).iter_records()
See docs/TRAJ.md.
"""
from .filt import FilterOptions, filter_store, select_records  # noqa: F401
from .holo import rebuild_holo_requests, verify_holo  # noqa: F401
from .loader import load_legacy_task_dir, load_task_dir, reward_from_task_dir  # noqa: F401
from .qwen35 import rebuild_qwen_requests, verify_qwen  # noqa: F401
from .sft import SFTOptions, Stats, iter_sft_holo, iter_sft_qwen35  # noqa: F401
from .store import Store, discover_task_dirs, ingest  # noqa: F401
from .util import SCHEMA, STORE_SCHEMA  # noqa: F401

__all__ = ["load_task_dir", "load_legacy_task_dir", "reward_from_task_dir", "ingest", "filter_store",
           "select_records", "FilterOptions", "iter_sft_holo", "iter_sft_qwen35", "SFTOptions", "Stats",
           "Store", "discover_task_dirs", "rebuild_holo_requests", "rebuild_qwen_requests", "verify_holo",
           "verify_qwen", "SCHEMA", "STORE_SCHEMA"]
