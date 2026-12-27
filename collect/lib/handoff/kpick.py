"""k for a mixed-policy (handoff) episode, drawn from a prior FAILED student attempt (P3 design, strategy §3.5).
THE single loop definition of P3 (coordinator decision 2026-12-07): used by the runner's queue builder
(handoff_queue.py) and by the pool agent's diagnostics (~/cua22/p3/pool/handoff_jobs.py imports this file).

    k = 0                                   with p_zero    (default 0.3; 0.1 for tasks that already have a verified
                                                            clean-start teacher success from P1: plan field
                                                            clean_teacher=true, the 0.2 moves to the uniform branch)
    k ~ uniform{2 .. min(T, 15)}            with p_uniform (default 0.5; 0.7 with clean_teacher; T < 2 -> k = 0)
    k = d - 1                               with p_loop    (0.2; d = the step where the first loop starts; no loop ->
                                                            the uniform branch; capped at LOOP_K_CAP = 40)
T = model steps of the failed attempt (agent_steps.jsonl records).

Loop (deterministic, on the prior attempt):
  * an ACTION = the step's tool calls except update_plan and answer, compared call by call: same tool names in the same
    order; coordinate arguments (x, y, x1, y1, x2, y2, start_x/_y, end_x/_y, to_x/_y) within COORD_TOL = 15 units of the
    0-1000 grid; every other argument (text, keys, button, direction, amount, ...) identical; the free-text `element`
    description (`element`, `description`) is ignored; coordinates given as numeric strings count as numbers. A step without such calls has no action and never takes part in a loop.
  * two observations (the screenshot the model saw at those steps) are near-identical when their sha256 is equal or the
    mean absolute difference of 64x36 grayscale thumbnails is < 1% (NEAR_MAD = 0.01 on a 0..1 scale).
  * repeat: at step j, the same action (within tolerance) on a near-identical observation occurs for the 3rd time
    within the 6-step window j-5..j (j itself counted): j and at least two earlier steps i in the window with
    action_i ~ action_j and obs_i ~ obs_j                                                        -> loop starts at j;
  * A-B-A-B cycle completes at j: action_j ~ action_{j-2}, action_{j-1} ~ action_{j-3}, action_j !~ action_{j-1},
    obs_j ~ obs_{j-2} and obs_{j-1} ~ obs_{j-3}                                                  -> loop starts at j.
  d = the smallest such j (1-based step numbers); k = d - 1: the student acts up to the step before, the teacher takes
  over at the step where the loop shows.
Stdlib + PIL (thumbnails); reads agent_steps.jsonl directly.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
from typing import Any, Dict, List, Optional, Tuple

P_ZERO, P_UNIFORM, P_LOOP = 0.3, 0.5, 0.2
P_CLEAN_TEACHER = (0.1, 0.7, 0.2)        # tasks with a verified clean-start P1 teacher success
UNIFORM_MAX = 15
COORD_TOL = 15
FREE_TEXT = {"element", "description"}   # free-text target descriptions: not part of the action
REPEAT_N, REPEAT_W = 3, 6
COORD_KEYS = {"x", "y", "x1", "y1", "x2", "y2", "start_x", "start_y", "end_x", "end_y", "to_x", "to_y",
              "from_x", "from_y"}
LOOP_K_CAP = 40
NEAR_MAD = 0.01
THUMB = (64, 36)
OBS_OPEN = "<observation>\n"


def _args(raw: Any) -> Dict[str, Any]:
    try:
        a = json.loads(raw) if isinstance(raw, str) else (raw or {})
    except (json.JSONDecodeError, TypeError):
        return {"__raw__": str(raw)}
    if not isinstance(a, dict):
        return {"__raw__": json.dumps(a, sort_keys=True)}
    return {k: v for k, v in a.items() if k not in FREE_TEXT}


def action(record: Dict[str, Any]) -> Optional[List[Tuple[str, Dict[str, Any]]]]:
    """[(tool, args without element), ...] of the step's calls except update_plan/answer; None if there is none."""
    out = []
    for tc in record.get("tool_calls") or []:
        fn = tc.get("function") or {}
        if fn.get("name") in ("update_plan", "answer"):
            continue
        out.append((fn.get("name"), _args(fn.get("arguments"))))
    return out or None


def _num(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            return None
    return None


def same_action(a, b) -> bool:
    if a is None or b is None or len(a) != len(b):
        return False
    for (na, xa), (nb, xb) in zip(a, b):
        if na != nb or set(xa) != set(xb):
            return False
        for k, va in xa.items():
            vb = xb[k]
            if k in COORD_KEYS and _num(va) is not None and _num(vb) is not None:
                if abs(_num(va) - _num(vb)) > COORD_TOL:
                    return False
            elif va != vb:
                return False
    return True


def signature(record: Dict[str, Any]) -> Optional[str]:
    """Exact canonical text of the action (for logs)."""
    a = action(record)
    return None if a is None else "|".join(f"{n}:{json.dumps(x, sort_keys=True)}" for n, x in a)


def obs_file(record: Dict[str, Any]) -> Optional[str]:
    atts = record.get("attempts") or []
    msgs = (atts[-1] if atts else {}).get("request_messages") or []
    for m in reversed(msgs):
        c = m.get("content")
        if m.get("role") == "user" and isinstance(c, list) and c and isinstance(c[0], dict) and c[0].get("text") == OBS_OPEN:
            for ch in c:
                if isinstance(ch, dict) and ch.get("type") == "image_ref":
                    return ch.get("file")
            return None
    return None


def read_steps(task_dir: str) -> List[Dict[str, Any]]:
    out = []
    with open(os.path.join(task_dir, "agent_steps.jsonl"), encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                break                        # truncated tail
    return out


class _Obs:
    def __init__(self, task_dir: str):
        self.task_dir = task_dir
        self.cache: Dict[str, Tuple[Optional[str], Optional[List[int]]]] = {}

    def get(self, fname: Optional[str]):
        if not fname:
            return None, None
        if fname not in self.cache:
            path = os.path.join(self.task_dir, fname)
            sha = thumb = None
            try:
                with open(path, "rb") as f:
                    raw = f.read()
                sha = hashlib.sha256(raw).hexdigest()
                from PIL import Image
                import io
                im = Image.open(io.BytesIO(raw)).convert("L").resize(THUMB, Image.BILINEAR)
                thumb = list(im.getdata())
            except Exception:  # noqa: BLE001 - a missing screenshot just means "not comparable"
                pass
            self.cache[fname] = (sha, thumb)
        return self.cache[fname]


def near(a, b) -> bool:
    (sa, ta), (sb, tb) = a, b
    if sa is not None and sa == sb:
        return True
    if ta is None or tb is None or len(ta) != len(tb):
        return False
    mad = sum(abs(x - y) for x, y in zip(ta, tb)) / (255.0 * len(ta))
    return mad < NEAR_MAD


def first_loop_step(task_dir: str, records: Optional[List[Dict[str, Any]]] = None) -> Optional[Dict[str, Any]]:
    """{"step": d, "kind": "repeat"|"cycle"} for the first loop start (definition in the module doc), or None."""
    recs = records if records is not None else read_steps(task_dir)
    acts = [action(r) for r in recs]
    steps = [int(r.get("step") or i + 1) for i, r in enumerate(recs)]
    cache = _Obs(task_dir)
    files = [obs_file(r) for r in recs]

    class _Lazy:                      # thumbnails only for steps whose actions match (most steps never need one)
        def __getitem__(self, i):
            return cache.get(files[i])
    obs = _Lazy()
    for j in range(len(recs)):
        if acts[j] is None:
            continue
        n = 1 + sum(1 for i in range(max(0, j - REPEAT_W + 1), j)
                    if same_action(acts[i], acts[j]) and near(obs[i], obs[j]))
        if n >= REPEAT_N:
            return {"step": steps[j], "kind": "repeat"}
        if j >= 3 and same_action(acts[j], acts[j - 2]) and same_action(acts[j - 1], acts[j - 3]) \
                and not same_action(acts[j], acts[j - 1]) and near(obs[j], obs[j - 2]) and near(obs[j - 1], obs[j - 3]):
            return {"step": steps[j], "kind": "cycle"}
    return None


def probs_for(clean_teacher: bool = False) -> Tuple[float, float, float]:
    return P_CLEAN_TEACHER if clean_teacher else (P_ZERO, P_UNIFORM, P_LOOP)


def draw_k(T: int, loop_step: Optional[int], rng: random.Random,
           probs: Optional[Tuple[float, float, float]] = None) -> Dict[str, Any]:
    """The P3 rule. Returns {"k", "mode", "u", "probs"} (u = the branch draw, for the record)."""
    pz, pu, _pl = probs or (P_ZERO, P_UNIFORM, P_LOOP)
    u = rng.random()

    def uniform(mode="uniform"):
        hi = min(T, UNIFORM_MAX)
        if hi < 2:
            return {"k": 0, "mode": mode + "_fallback0" if mode == "uniform" else "loop_fallback0", "u": u}
        return {"k": rng.randint(2, hi), "mode": mode, "u": u}

    if u < pz:
        return {"k": 0, "mode": "zero", "u": u}
    if u < pz + pu:
        return uniform()
    if loop_step is not None and loop_step >= 2:
        k = min(loop_step - 1, LOOP_K_CAP)
        return {"k": k, "mode": "loop" if k == loop_step - 1 else "loop_capped", "u": u}
    return uniform("loop_fallback_uniform")


def k_from_prior(task_dir: str, rng: random.Random, clean_teacher: bool = False,
                 probs: Optional[Tuple[float, float, float]] = None) -> Dict[str, Any]:
    recs = read_steps(task_dir)
    T = len(recs)
    lp = first_loop_step(task_dir, recs)
    pr = tuple(probs) if probs else probs_for(clean_teacher)
    d = draw_k(T, lp["step"] if lp else None, rng, pr)
    d.update({"T": T, "loop": lp, "probs": list(pr)})
    return d


if __name__ == "__main__":
    import sys
    for td in sys.argv[1:]:
        print(json.dumps({"dir": td, "T": len(read_steps(td)), "loop": first_loop_step(td)}))
