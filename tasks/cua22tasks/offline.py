"""Offline (no-VM) evaluation of OSWorld task evaluators against file end states.

The real OSWorld metric functions are imported by path from the OSWorld clone *without*
running desktop_env/evaluators/metrics/__init__.py (which would pull easyocr/torch etc.):
stub packages are registered for desktop_env, desktop_env.evaluators and
desktop_env.evaluators.metrics with __path__ pointing into the clone, so each metric
submodule (table.py, docs.py, ...) is loaded individually. A few heavy, unused third-party
imports (easyocr, borb, librosa, acoustid, fastdtw) are stubbed.

Getters are emulated from an in-memory VM state {vm_path: local_file | None}:
  vm_file / local_file / rule / vm_command_line (python -c listing scripts, run against a
  materialised copy of the state) / bookmarks / active_tab_info (virtual state).
"""
from __future__ import annotations

import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
from typing import Any, Dict, Optional

from .core import HOME, VIRTUAL_PREFIX

OSWORLD_DEFAULT = os.path.expanduser("~/cua22/OSWorld")
_METRIC_MODULES = ["basic_os", "chrome", "docs", "general", "gimp", "libreoffice", "others", "pdf", "slides",
                   "table", "thunderbird", "vlc", "vscode"]
_loaded: Dict[str, Any] = {}


def _stub(name: str, **attrs):
    m = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(m, k, v)
    sys.modules.setdefault(name, m)
    return m


def load_osworld_metrics(osworld_root: str = OSWORLD_DEFAULT) -> Dict[str, Any]:
    if _loaded:
        return _loaded
    root = os.path.abspath(osworld_root)
    for name, sub in [("desktop_env", "desktop_env"), ("desktop_env.evaluators", "desktop_env/evaluators"),
                      ("desktop_env.evaluators.metrics", "desktop_env/evaluators/metrics")]:
        if name not in sys.modules:
            m = types.ModuleType(name)
            m.__path__ = [os.path.join(root, sub)]
            sys.modules[name] = m
    for heavy in ["easyocr", "acoustid", "librosa", "fastdtw"]:
        try:
            importlib.import_module(heavy)
        except Exception:
            _stub(heavy, fastdtw=lambda *a, **k: (0, []), Reader=None)
    try:
        importlib.import_module("borb.pdf")
    except Exception:
        _stub("borb")
        _stub("borb.pdf", Document=None, PDF=None)
    funcs: Dict[str, Any] = {}
    errors = {}
    for mod in _METRIC_MODULES:
        try:
            m = importlib.import_module(f"desktop_env.evaluators.metrics.{mod}")
        except Exception as e:  # report, keep going
            errors[mod] = repr(e)
            continue
        for k, v in vars(m).items():
            if callable(v) and not k.startswith("_") and getattr(v, "__module__", "") == m.__name__:
                funcs.setdefault(k, v)
    from . import metrics_ext
    for n in metrics_ext.__all__:
        if n.startswith("cua22_"):
            funcs[n] = getattr(metrics_ext, n)
    _loaded.update(funcs)
    _loaded["__errors__"] = errors
    return _loaded


class OfflineEnv:
    def __init__(self, state: Dict[str, Optional[str]], workdir: str):
        self.state = state
        self.cache_dir = workdir
        self._mat: Optional[str] = None

    # ------------------------------------------------------------------ helpers
    def materialise(self) -> str:
        if self._mat is None:
            self._mat = os.path.join(self.cache_dir, "_vmroot")
            for vp, lp in self.state.items():
                if lp is None or vp.startswith(VIRTUAL_PREFIX):
                    continue
                dst = os.path.join(self._mat, vp.lstrip("/"))
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copyfile(lp, dst)
        return self._mat

    def _fetch(self, vm_path: str, dest: str) -> Optional[str]:
        lp = self.state.get(vm_path)
        if lp is None or not os.path.exists(lp):
            return None
        out = os.path.join(self.cache_dir, dest)
        shutil.copyfile(lp, out)
        return out

    # ------------------------------------------------------------------ getters
    def get(self, cfg: Dict[str, Any]) -> Any:
        t = cfg["type"]
        if t == "vm_file":
            if cfg.get("multi"):
                outs = [self._fetch(p, d) for p, d in zip(cfg["path"], cfg["dest"])]
                gives = cfg.get("gives", [0])
                sel = [outs[i] for i in gives]
                return sel[0] if len(sel) == 1 else sel
            return self._fetch(cfg["path"], cfg["dest"])
        if t == "local_file":
            p = cfg["path"]
            if not os.path.exists(p):
                return None
            out = os.path.join(self.cache_dir, cfg.get("dest", os.path.basename(p)))
            shutil.copyfile(p, out)
            return out
        if t == "rule":
            return cfg["rules"]
        if t == "vm_command_line":
            cmd = cfg["command"]
            if not (isinstance(cmd, list) and cmd[:2] == ["python", "-c"]):
                raise NotImplementedError(f"offline vm_command_line only supports python -c: {cmd}")
            mat = self.materialise()
            args = [os.path.join(mat, a.lstrip("/")) if a.startswith(HOME) else a for a in cmd[3:]]
            r = subprocess.run([sys.executable, "-I", "-c", cmd[2]] + args, capture_output=True, text=True, timeout=60)
            return r.stdout
        if t == "bookmarks":
            lp = self.state.get(HOME + "/.config/google-chrome/Default/Bookmarks")
            if not lp:
                return []
            with open(lp) as f:
                return json.load(f).get("roots", {})
        if t in ("active_tab_info", "active_url_from_accessTree"):
            lp = self.state.get(VIRTUAL_PREFIX + "chrome_active_url")
            if not lp:
                return None
            url = open(lp).read().strip()
            return {"url": url, "title": "", "content": ""} if t == "active_tab_info" else url
        raise NotImplementedError(f"offline getter {t}")


def evaluate(evaluator: Dict[str, Any], state: Dict[str, Optional[str]], metrics: Dict[str, Any],
             declared_infeasible: bool = False) -> float:
    """Mirror of DesktopEnv.evaluate() minus postconfig. `declared_infeasible` stands for the
    agent's last action being FAIL (OSWorld: infeasible tasks score 1 iff FAIL; feasible tasks
    score 0 when the agent declares FAIL)."""
    if evaluator.get("func") == "infeasible":
        return 1.0 if declared_infeasible else 0.0
    if declared_infeasible:
        return 0.0
    work = tempfile.mkdtemp(prefix="cua22off_")
    try:
        env = OfflineEnv(state, work)
        func = evaluator["func"]
        if isinstance(func, list):
            conj = evaluator.get("conj", "and")
            res_cfgs = evaluator["result"]
            exp_cfgs = evaluator.get("expected") or [None] * len(func)
            opts = evaluator.get("options") or [{}] * len(func)
            scores = []
            for i, fn in enumerate(func):
                try:
                    r = env.get(res_cfgs[i])
                except FileNotFoundError:
                    if conj == "and":
                        return 0.0
                    scores.append(0.0)
                    continue
                o = opts[i] or {}
                if exp_cfgs[i]:
                    s = metrics[fn](r, env.get(exp_cfgs[i]), **o)
                else:
                    s = metrics[fn](r, **o)
                if conj == "and" and float(s) == 0.0:
                    return 0.0
                if conj == "or" and float(s) == 1.0:
                    return 1.0
                scores.append(float(s))
            return sum(scores) / len(scores) if conj == "and" else max(scores)
        try:
            r = env.get(evaluator["result"])
        except FileNotFoundError:
            return 0.0
        o = evaluator.get("options", {}) or {}
        if evaluator.get("expected"):
            return float(metrics[func](r, env.get(evaluator["expected"]), **o))
        return float(metrics[func](r, **o))
    finally:
        shutil.rmtree(work, ignore_errors=True)


def overlay(initial: Dict[str, Optional[str]], changes: Dict[str, Optional[str]]) -> Dict[str, Optional[str]]:
    s = dict(initial)
    s.update(changes)
    return s
