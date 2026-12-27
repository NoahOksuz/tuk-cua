#!/usr/bin/env python3
"""Rollout profiles: runner flags + per-task step cap for one kind of rollout (configs/rollout_profiles.json).

    python3 lib/rollout_profiles.py show [PROFILE]                 the profile (default: the config's default_profile)
    python3 lib/rollout_profiles.py args PROFILE                   its extra runner args, one per line (for `worker ... -- $(...)`)
    python3 lib/rollout_profiles.py caps PROFILE TASK_ID...        "<task_id> <max_steps>" per task (step-cap profiles)

The config path is $CUA22_ROLLOUT_PROFILES or configs/rollout_profiles.json next to lib/.
"""
from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, Iterable, List, Optional

ORCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class ProfileError(Exception):
    pass


def config_path() -> str:
    return os.environ.get("CUA22_ROLLOUT_PROFILES") or os.path.join(ORCH, "configs", "rollout_profiles.json")


def load(path: Optional[str] = None) -> Dict[str, Any]:
    p = path or config_path()
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError) as e:
        raise ProfileError(f"cannot read rollout profiles {p}: {e}") from None


def get(name: Optional[str] = None, path: Optional[str] = None) -> Dict[str, Any]:
    """The profile `name` (None or "default": the config's default_profile), with "name" and "manifests" filled in."""
    cfg = load(path)
    if not name or name == "default":
        name = cfg.get("default_profile")
    prof = (cfg.get("profiles") or {}).get(name or "")
    if prof is None:
        raise ProfileError(f"unknown rollout profile '{name}' (have: {', '.join(sorted(cfg.get('profiles') or {}))})")
    out = dict(prof, name=name)
    out.setdefault("manifests", cfg.get("manifests") or [])
    return out


def extra_args(prof: Dict[str, Any]) -> List[str]:
    return [str(x) for x in prof.get("extra_args") or []]


def has_max_steps(args: Iterable[str]) -> bool:
    return any(str(a) == "--max_steps" or str(a).startswith("--max_steps=") for a in args)


_EST_CACHE: Dict[tuple, Dict[str, int]] = {}


def load_est_steps(paths: Iterable[str]) -> Dict[str, int]:
    """task id -> est_steps from task-generator manifest.jsonl files (missing files are skipped)."""
    key = tuple(os.path.expanduser(p) for p in paths)
    if key in _EST_CACHE:
        return _EST_CACHE[key]
    est: Dict[str, int] = {}
    for p in key:
        if not os.path.isfile(p):
            continue
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r.get("id") and isinstance(r.get("est_steps"), (int, float)):
                    est[str(r["id"])] = int(r["est_steps"])
    _EST_CACHE[key] = est
    return est


def step_cap(prof: Dict[str, Any], est: Optional[int]) -> Optional[int]:
    """min(max, a * est + b); max when est is unknown; None when the profile has no step cap."""
    sc = prof.get("step_cap")
    if not sc:
        return None
    mx = int(sc.get("max", 50))
    if est is None:
        return mx
    return max(1, min(mx, int(sc.get("a", 3)) * int(est) + int(sc.get("b", 10))))


def caps_for(prof: Dict[str, Any], task_ids: Iterable[str], est: Optional[Dict[str, int]] = None) -> Dict[str, int]:
    """task id -> max_steps for a step-cap profile ({} when the profile has none)."""
    if not prof.get("step_cap"):
        return {}
    if est is None:
        est = load_est_steps(prof.get("manifests") or [])
    return {t: step_cap(prof, est.get(t)) for t in task_ids}


def main(argv: List[str]) -> int:
    if not argv or argv[0] not in ("show", "args", "caps"):
        print(__doc__.strip(), file=sys.stderr)
        return 2
    try:
        prof = get(argv[1] if len(argv) > 1 else None)
    except ProfileError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    if argv[0] == "show":
        print(json.dumps(prof, indent=1))
    elif argv[0] == "args":
        print("\n".join(extra_args(prof)))
    else:
        for t, c in caps_for(prof, argv[2:]).items():
            print(t, c)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
