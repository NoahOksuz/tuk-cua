"""Trajectory store: discovery of result dirs, incremental ingest, JSONL persistence.

Layout of a store directory:
    manifest.json          schema, counters, created/updated
    index.json             {traj_id: {"hash": ..., "task_id", "domain", "success", "n_steps", "agent", ...}}
    trajectories.jsonl     one compact record per line (static request info replaced by `static_id`)
    statics/<id>.json      deduplicated system prompt / tools / sampling / config (id = sha256[:16])
    images/<ab>/<sha>.png  only with copy_images (content-addressed copy/hardlink/symlink); records then
                           carry store-relative `path` values, otherwise absolute paths of the result dirs
"""
from __future__ import annotations

import fcntl
import json
import os
import re
import shutil
import time
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional, Tuple

from .loader import load_legacy_task_dir, load_task_dir
from .util import STORE_SCHEMA, canon_json, read_json, sha256_bytes, sha256_file, write_json_atomic

TASK_MARKERS = ("agent_steps.jsonl", "result.txt", "traj.jsonl")
_SAMPLE_RE = re.compile(r"^s(\d+)$")


# --------------------------------------------------------------------------- discovery

def is_task_dir(path: str) -> bool:
    try:
        names = set(os.listdir(path))
    except OSError:
        return False
    return any(m in names for m in TASK_MARKERS)


def find_run_dir(path: str, max_up: int = 6) -> Optional[str]:
    """Nearest ancestor-or-self that looks like a queue run dir (queue/ plus claims/ or results/)."""
    p = os.path.abspath(path)
    for _ in range(max_up + 1):
        if os.path.isdir(os.path.join(p, "queue")) and (os.path.isdir(os.path.join(p, "claims"))
                                                        or os.path.isdir(os.path.join(p, "results"))):
            return p
        parent = os.path.dirname(p)
        if parent == p:
            break
        p = parent
    return None


def discover_task_dirs(path: str) -> List[str]:
    path = os.path.abspath(path)
    if is_task_dir(path):
        return [path]
    out: List[str] = []
    for root, dirs, _files in os.walk(path):
        dirs.sort()
        keep = []
        for d in dirs:
            full = os.path.join(root, d)
            if is_task_dir(full):
                out.append(full)
            else:
                keep.append(d)
        dirs[:] = keep
    return sorted(out)


def _owner_machine(text: str) -> Optional[str]:
    tok = (text.split() or [""])[0]
    m = re.match(r"[A-Za-z][A-Za-z0-9_]*", tok)
    return m.group(0) if m else None


def run_batch_map(run_dir: str) -> Dict[Tuple[str, str], List[Dict[str, Any]]]:
    """(domain, task_id) -> [{batch, machine, vms, result_subdir}] from queue/ claims/ done/."""
    out: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    qdir = os.path.join(run_dir, "queue")
    if not os.path.isdir(qdir):
        return out
    for fn in sorted(os.listdir(qdir)):
        if not fn.endswith(".json") or fn.endswith(".opts.json") or fn.endswith(".meta.json"):
            continue
        b = fn[:-5]
        meta = read_json(os.path.join(qdir, fn), None)
        if not isinstance(meta, dict):
            continue
        opts = read_json(os.path.join(qdir, b + ".opts.json"), {}) or {}
        machine = vms = None
        try:
            with open(os.path.join(run_dir, "claims", b, "owner"), encoding="utf-8") as f:
                txt = f.read()
            machine = _owner_machine(txt)
            m = re.search(r"vms=(\d+)", txt)
            vms = int(m.group(1)) if m else None
        except OSError:
            pass
        try:
            with open(os.path.join(run_dir, "done", b), encoding="utf-8") as f:
                txt = f.read()
            m = re.search(r"vms=(\d+)", txt)
            if m:
                vms = int(m.group(1))
            mm = re.search(r"machine=(\w+)", txt)
            if mm:
                machine = mm.group(1)
            elif machine is None:
                mm = re.search(r"\b(server|laptop)\b", txt)
                machine = mm.group(1) if mm else None
        except OSError:
            pass
        for domain, ids in meta.items():
            if not isinstance(ids, list):
                continue
            for tid in ids:
                out.setdefault((domain, tid), []).append(
                    {"batch": b, "machine": machine, "vms": vms, "result_subdir": opts.get("result_subdir")})
    return out


def sample_idx_of(task_dir: str) -> int:
    parts = os.path.abspath(task_dir).split(os.sep)[:-3]  # drop model/domain/task
    for p in reversed(parts):
        m = _SAMPLE_RE.match(p)
        if m:
            return int(m.group(1))
    return 0


def sample_subdir_of(task_dir: str) -> Optional[str]:
    parts = os.path.abspath(task_dir).split(os.sep)[:-3]
    for p in reversed(parts):
        if _SAMPLE_RE.match(p):
            return p
    return None


# --------------------------------------------------------------------------- store

class Store:
    def __init__(self, path: str, create: bool = False):
        self.path = os.path.abspath(path)
        self.traj_path = os.path.join(self.path, "trajectories.jsonl")
        self.index_path = os.path.join(self.path, "index.json")
        self.manifest_path = os.path.join(self.path, "manifest.json")
        self.static_dir = os.path.join(self.path, "statics")
        self.image_dir = os.path.join(self.path, "images")
        if create:
            os.makedirs(self.static_dir, exist_ok=True)
            if not os.path.exists(self.manifest_path):
                write_json_atomic(self.manifest_path, {"schema": STORE_SCHEMA, "created": time.time(), "n_records": 0})
        elif not os.path.isdir(self.path):
            raise FileNotFoundError(f"no such store: {self.path}")
        self._statics: Dict[str, Dict[str, Any]] = {}

    # ---- index / statics
    def index(self) -> Dict[str, Dict[str, Any]]:
        return read_json(self.index_path, {}) or {}

    def get_static(self, static_id: Optional[str]) -> Optional[Dict[str, Any]]:
        if not static_id:
            return None
        if static_id not in self._statics:
            self._statics[static_id] = read_json(os.path.join(self.static_dir, static_id + ".json"), None)
        return self._statics[static_id]

    def put_static(self, static_id: str, static: Dict[str, Any]) -> None:
        p = os.path.join(self.static_dir, static_id + ".json")
        if not os.path.exists(p):
            write_json_atomic(p, static, indent=1)

    # ---- reading
    def abs_path(self, rel: str) -> str:
        return rel if os.path.isabs(rel) else os.path.join(self.path, rel)

    def iter_records(self, resolve_static: bool = True, resolve_paths: bool = True) -> Iterator[Dict[str, Any]]:
        if not os.path.exists(self.traj_path):
            return
        with open(self.traj_path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if resolve_static:
                    rec["static"] = self.get_static(rec.get("static_id"))
                if resolve_paths:
                    self._resolve_paths(rec)
                yield rec

    def _resolve_paths(self, rec: Dict[str, Any]) -> None:
        for st in rec.get("steps") or []:
            refs = [st.get("obs")] if st.get("obs") else []
            for c in st.get("calls") or []:
                tr = c.get("tool_result")
                if isinstance(tr, list):
                    refs.extend(x for x in tr if isinstance(x, dict) and x.get("type") == "image_ref")
            for r in refs:
                if r.get("path") and not os.path.isabs(r["path"]):
                    r["path"] = self.abs_path(r["path"])

    # ---- writing
    @contextmanager
    def lock(self):
        os.makedirs(self.path, exist_ok=True)
        fd = os.open(os.path.join(self.path, ".lock"), os.O_CREAT | os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    def write_records(self, recs: List[Dict[str, Any]], hashes: Dict[str, str]) -> Tuple[int, int]:
        """Append new records, replace changed ones. Returns (added, replaced)."""
        if not recs:
            return 0, 0
        with self.lock():
            idx = self.index()
            replace_ids = {r["traj_id"] for r in recs if r["traj_id"] in idx}
            if replace_ids and os.path.exists(self.traj_path):
                tmp = self.traj_path + ".tmp"
                with open(self.traj_path, encoding="utf-8") as src, open(tmp, "w", encoding="utf-8") as dst:
                    for line in src:
                        if not line.strip():
                            continue
                        if json.loads(line).get("traj_id") in replace_ids:
                            continue
                        dst.write(line)
                os.replace(tmp, self.traj_path)
            with open(self.traj_path, "a", encoding="utf-8") as f:
                for r in recs:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    o = r.get("outcome") or {}
                    idx[r["traj_id"]] = {"hash": hashes[r["traj_id"]], "task_id": r["task_id"], "domain": r["domain"],
                                         "agent": r["agent"], "success": o.get("success"), "result": o.get("result"),
                                         "n_steps": o.get("n_steps"), "format_verified": r.get("format_verified"),
                                         "sample_idx": r.get("sample_idx")}
            write_json_atomic(self.index_path, idx)
            man = read_json(self.manifest_path, {}) or {}
            man.update({"schema": STORE_SCHEMA, "updated": time.time(), "n_records": len(idx)})
            write_json_atomic(self.manifest_path, man)
        return len(recs) - len(replace_ids), len(replace_ids)


def _task_dir_hash(task_dir: str, meta_fp: Dict[str, Any]) -> str:
    parts = []
    for fn in ("agent_steps.jsonl", "agent_request_static.json", "result.txt", "summary.json", "traj.jsonl"):
        p = os.path.join(task_dir, fn)
        if os.path.isfile(p):
            parts.append(f"{fn}:{sha256_file(p)}")
    parts.append(canon_json(meta_fp))
    return sha256_bytes("\n".join(parts).encode("utf-8"))


def _refs_of(rec: Dict[str, Any]) -> List[Dict[str, Any]]:
    refs = []
    for st in rec.get("steps") or []:
        if st.get("obs"):
            refs.append(st["obs"])
        for c in st.get("calls") or []:
            tr = c.get("tool_result")
            if isinstance(tr, list):
                refs.extend(x for x in tr if isinstance(x, dict) and x.get("type") == "image_ref")
    return refs


def _store_image(store: Store, ref: Dict[str, Any], mode: Any) -> None:
    src = ref.get("path")
    if not src or not os.path.isfile(src):
        return
    sha = sha256_file(src)  # raw bytes (differs from ref sha for `transform` refs)
    dst_rel = os.path.join("images", sha[:2], sha + ".png")
    dst = os.path.join(store.path, dst_rel)
    if not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if mode == "hardlink":
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
        elif mode == "symlink":
            os.symlink(src, dst)
        else:
            shutil.copy2(src, dst)
    ref["path"] = dst_rel
    ref["store_sha256"] = sha


def ingest(path: str, store_dir: str, *, source: Optional[str] = None, split: Optional[str] = None,
           split_map: Optional[Dict[str, str]] = None, teacher_model: Optional[str] = None,
           copy_images: Any = False, include_incomplete: bool = False, include_legacy: bool = False,
           success_threshold: float = 1.0, verify: bool = True, keep_reasoning: bool = True,
           run_name: Optional[str] = None, force: bool = False, quiet: bool = True,
           loop: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
    """Ingest a run dir, a results root or a single task dir into `store_dir` (idempotent).

    copy_images: False (reference the result dirs by absolute path) | True/"copy" | "hardlink" | "symlink".
    Returns counters: scanned, ingested, updated, unchanged, skipped_incomplete, skipped_legacy,
    skipped_no_log, verified_ok, verified_bad, errors."""
    path = os.path.abspath(path)
    store = Store(store_dir, create=True)
    idx = store.index()
    mode = "copy" if copy_images is True else copy_images
    stats: Dict[str, Any] = {"scanned": 0, "ingested": 0, "updated": 0, "unchanged": 0, "skipped_incomplete": 0,
                             "skipped_legacy": 0, "skipped_no_log": 0, "verified_ok": 0, "verified_bad": 0,
                             "errors": []}
    run_dir = find_run_dir(path) if os.path.isdir(path) else None
    bmap = run_batch_map(run_dir) if run_dir else {}
    run = run_name or (os.path.basename(run_dir) if run_dir else None)
    new_recs: List[Dict[str, Any]] = []
    hashes: Dict[str, str] = {}
    for td in discover_task_dirs(path):
        stats["scanned"] += 1
        try:
            sidx = sample_idx_of(td)
            ssub = sample_subdir_of(td)
            parts = td.split(os.sep)
            domain, task_id, model_dir = parts[-2], parts[-1], parts[-3] if len(parts) >= 3 else ""
            cand = bmap.get((domain, task_id), [])
            if len(cand) > 1:
                m = [c for c in cand if (c.get("result_subdir") or None) == ssub]
                cand = m or ([] if ssub else cand[:1])
            b = cand[0] if cand else {}
            this_split = (split_map or {}).get(task_id) or (split_map or {}).get(f"{domain}/{task_id}") or split
            meta = {"source": source, "split": this_split, "run": run, "machine": b.get("machine"),
                    "batch": b.get("batch"), "batch_vms": b.get("vms"), "sample_idx": sidx,
                    "teacher_model": teacher_model}
            fp = dict(meta, success_threshold=success_threshold, copy=str(mode), keep_reasoning=keep_reasoning,
                      include_incomplete=include_incomplete, schema="v1")
            from .loader import make_traj_id
            tid = make_traj_id(run, model_dir, domain, task_id, sidx)
            h = _task_dir_hash(td, fp)
            if not force and idx.get(tid, {}).get("hash") == h:
                stats["unchanged"] += 1
                continue
            has_log = os.path.isfile(os.path.join(td, "agent_steps.jsonl"))
            if has_log:
                rec = load_task_dir(td, meta=dict(meta, traj_id=tid), success_threshold=success_threshold,
                                    verify=verify, keep_reasoning=keep_reasoning, loop=loop)
            elif include_legacy:
                rec = load_legacy_task_dir(td, meta=dict(meta, traj_id=tid), success_threshold=success_threshold)
            else:
                stats["skipped_legacy" if os.path.isfile(os.path.join(td, "traj.jsonl")) else "skipped_no_log"] += 1
                continue
            if rec is None:
                stats["skipped_no_log"] += 1
                continue
            if not rec["complete"] and not include_incomplete:
                stats["skipped_incomplete"] += 1
                continue
            if rec["agent"] != "legacy":
                stats["verified_ok" if rec["format_verified"] else "verified_bad"] += 1
            if mode:
                for ref in _refs_of(rec):
                    _store_image(store, ref, mode)
            sid = rec.get("static_id")
            if sid and rec.get("static"):
                store.put_static(sid, rec["static"])
            rec.pop("static", None)
            rec["content_hash"] = h
            rec["ingested_at"] = time.time()
            new_recs.append(rec)
            hashes[rec["traj_id"]] = h
        except Exception as e:  # one broken dir must not stop a 10k-dir ingest
            stats["errors"].append(f"{td}: {type(e).__name__}: {e}")
    added, replaced = store.write_records(new_recs, hashes)
    stats["ingested"], stats["updated"] = added, replaced
    stats["store"] = store.path
    stats["n_records"] = len(store.index())
    return stats
