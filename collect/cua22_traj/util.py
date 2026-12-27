"""Small stdlib helpers shared by the cua22_traj modules."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from typing import Any, Dict, Iterator, List, Optional, Tuple

SCHEMA = "cua22.traj/1"
STORE_SCHEMA = "cua22.traj.store/1"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: str, bufsize: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(bufsize)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def canon_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)


def read_json(path: str, default: Any = None) -> Any:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return default


def read_jsonl(path: str) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Parse a JSONL file tolerantly. Returns (records, {"corrupt": n, "truncated_tail": 0|1}).

    The runner appends one line per model call, so a task that is still running (or was
    killed) can end in a half-written line; that is reported, not raised."""
    recs: List[Dict[str, Any]] = []
    corrupt = 0
    tail = 0
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = f.read().split("\n")
    nonempty = [(i, ln) for i, ln in enumerate(lines) if ln.strip()]
    for pos, (i, ln) in enumerate(nonempty):
        try:
            recs.append(json.loads(ln))
        except json.JSONDecodeError:
            if pos == len(nonempty) - 1:
                tail = 1
            else:
                corrupt += 1
    return recs, {"corrupt": corrupt, "truncated_tail": tail}


def write_json_atomic(path: str, obj: Any, indent: Optional[int] = None) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=indent)
    os.replace(tmp, path)


def deepcopy(o: Any) -> Any:
    return copy.deepcopy(o)


def iter_image_chunks(messages: List[Dict[str, Any]]) -> Iterator[Dict[str, Any]]:
    """Yield every image chunk (image_ref / image_url / image) in a message list, in order."""
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            for ch in c:
                if isinstance(ch, dict) and ch.get("type") in ("image_ref", "image_url", "image"):
                    yield ch


def strip_paths(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Copy of `messages` without the `path` annotation we add to image refs (for exact comparison
    against the logged request)."""
    out = copy.deepcopy(messages)
    for ch in iter_image_chunks(out):
        ch.pop("path", None)
    return out


def first_diff(a: Any, b: Any, path: str = "") -> Optional[str]:
    """Human-readable location of the first difference between two JSON values (None if equal)."""
    if type(a) is not type(b):
        return f"{path or '.'}: type {type(a).__name__} != {type(b).__name__}"
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k not in a:
                return f"{path}.{k}: missing on left"
            if k not in b:
                return f"{path}.{k}: missing on right"
            d = first_diff(a[k], b[k], f"{path}.{k}")
            if d:
                return d
        return None
    if isinstance(a, list):
        if len(a) != len(b):
            return f"{path or '.'}: len {len(a)} != {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            d = first_diff(x, y, f"{path}[{i}]")
            if d:
                return d
        return None
    if a != b:
        sa, sb = repr(a), repr(b)
        return f"{path or '.'}: {sa[:80]} != {sb[:80]}"
    return None


def jsonable(o: Any) -> Any:
    """Round-trip through JSON so tuples/ints compare like data read back from disk."""
    return json.loads(json.dumps(o, ensure_ascii=False, default=str))
