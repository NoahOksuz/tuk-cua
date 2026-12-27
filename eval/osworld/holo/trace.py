"""Per-step trace logging shared by the cua22 agents (Holo and Qwen3.5).

Goal: a task's result dir must allow an exact replay of what the model saw.
Each request is logged with its full message list; every inline image is
replaced by a reference {"type": "image_ref", "file": ..., "sha256": ...} that
points at a PNG in the same result dir whose bytes are exactly the bytes that
were base64-encoded into the request (sha256 over the decoded bytes).
Screenshots the runner already saved (step_*.png) are reused through
`register`, so nothing is stored twice.
"""
from __future__ import annotations

import base64
import copy
import hashlib
import json
import os
from typing import Any, Dict, List, Optional


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def png_data_url(png_bytes: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")


def decode_data_url(url: str) -> Optional[bytes]:
    if not isinstance(url, str) or not url.startswith("data:"):
        return None
    try:
        return base64.b64decode(url.split(",", 1)[1])
    except Exception:
        return None


class ImageStore:
    """Maps image bytes (by sha256) to a file in the result dir."""

    def __init__(self, result_dir: Optional[str]):
        self.result_dir = result_dir
        self.by_sha: Dict[str, str] = {}
        self.derived: Dict[str, Dict[str, str]] = {}

    def register_derived(self, derived_bytes: bytes, source_file: str, transform: str) -> str:
        """Images that are a deterministic transform of a saved file are logged as
        {file: source_file, transform: ...} instead of being stored again."""
        sha = sha256_bytes(derived_bytes)
        self.derived.setdefault(sha, {"source_file": source_file, "transform": transform})
        return sha

    def register(self, png_bytes: bytes, filename: str) -> str:
        sha = sha256_bytes(png_bytes)
        self.by_sha.setdefault(sha, filename)
        return sha

    def ref(self, png_bytes: bytes, hint: str = "img") -> Dict[str, Any]:
        sha = sha256_bytes(png_bytes)
        if sha in self.derived and sha not in self.by_sha:
            d = self.derived[sha]
            return {"type": "image_ref", "file": d["source_file"], "transform": d["transform"], "sha256": sha}
        fname = self.by_sha.get(sha)
        if fname is None:
            fname = f"{hint}_{sha[:16]}.png"
            if self.result_dir:
                path = os.path.join(self.result_dir, fname)
                if not os.path.exists(path):
                    with open(path, "wb") as f:
                        f.write(png_bytes)
            self.by_sha[sha] = fname
        return {"type": "image_ref", "file": fname, "sha256": sha}


def messages_for_log(messages: List[Dict], store: ImageStore, hint: str = "img") -> List[Dict]:
    """Deep copy of the request messages with inline images replaced by file refs."""
    out = copy.deepcopy(messages)
    for msg in out:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for i, chunk in enumerate(content):
            if isinstance(chunk, dict) and chunk.get("type") == "image_url":
                url = (chunk.get("image_url") or {}).get("url", "")
                raw = decode_data_url(url)
                if raw is None:
                    content[i] = {"type": "image_ref", "url": url}
                else:
                    ref = store.ref(raw, hint)
                    ref["mime"] = url[5:url.index(";")] if ";" in url[:40] else None
                    content[i] = ref
    return out


def response_to_dict(resp: Any) -> Any:
    """Raw chat completion as returned by the server (openai SDK object or dict)."""
    if resp is None:
        return None
    if hasattr(resp, "model_dump"):
        try:
            return resp.model_dump(mode="json", exclude_unset=False)
        except Exception:
            return resp.model_dump()
    if isinstance(resp, dict):
        return resp
    return str(resp)


class StepLog:
    """Appends one JSON line per model call to <result_dir>/<name>."""

    def __init__(self, result_dir: Optional[str], name: str = "agent_steps.jsonl"):
        self.path = os.path.join(result_dir, name) if result_dir else None

    def write(self, record: Dict[str, Any]) -> None:
        if not self.path:
            return
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str))
            f.write("\n")

    def write_json(self, name: str, obj: Any) -> None:
        if not self.path:
            return
        with open(os.path.join(os.path.dirname(self.path), name), "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=1, default=str)
