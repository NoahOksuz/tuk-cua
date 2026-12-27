"""Family / Builder framework that emits OSWorld-format task JSON plus sidecars.

Layout of one generated task (all under <root>/tasks/<family>/<task_id>/):
  task.json     OSWorld task config (id, instruction, config, evaluator, ...) + "cua22" metadata
  oracle.json   offline states (initial / oracle / perturbations as vm_path -> local file)
                and the VM oracle (a list of OSWorld setup steps that reach the goal state)
  init/ gold/ oracle/ perturb/<k>/   the files referenced above
Setup files are pushed with OSWorld's own `upload_file` setup step (absolute local_path on
the host that runs the harness; see scripts/relocate.py when moving the data root).
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import uuid
from typing import Any, Callable, Dict, List, Optional

from . import grammar
from .vocab import Vocab

NS = uuid.UUID("6f1b6c1e-2a8e-4a51-9f1e-c0a22c0a22c0")
HOME = "/home/user"
VIRTUAL_PREFIX = "__virtual__/"  # offline-only pseudo paths (e.g. chrome active url)

REGISTRY: Dict[str, "Family"] = {}


def register(cls):
    inst = cls()
    assert inst.name and inst.name not in REGISTRY, inst.name
    REGISTRY[inst.name] = inst
    return cls


def difficulty_bucket(steps: int) -> str:
    return "easy" if steps <= 5 else "medium" if steps <= 12 else "hard"


class Family:
    name: str = ""
    domain: str = ""          # OSWorld-style domain folder: libreoffice_calc, chrome, multi_apps, ...
    apps: List[str] = []
    skills: List[str] = []
    clauses: List[str] = []
    n_dev_clauses: int = 1
    ext_metrics: bool = False   # True if the evaluator uses cua22_* metrics (needs register())
    offline_checkable: bool = True  # False if the checker reads live app state (CDP, etc.)
    vm_oracle_kind: str = "file"    # file | lo_roundtrip | http | gui | mixed | declare
    notes: str = ""
    generation: str = "v1"          # which task set the family belongs to: v1 | v2 | infeasible
    pair: bool = False              # infeasible families: each seed yields an (infeasible, feasible twin) pair

    def sample(self, b: "Builder") -> Dict[str, Any]:
        raise NotImplementedError

    def build(self, p: Dict[str, Any], b: "Builder") -> None:
        raise NotImplementedError


class Builder:
    def __init__(self, family: Family, split: str, seed: int, root: str, vocab_side: str, tag: str = ""):
        self.family = family
        self.split = split
        self.seed = seed
        # the rng does not depend on `tag`, so the two members of an infeasible/twin pair build
        # the same scenario and the same sentence frame; only the task id differs
        self.rng = random.Random(f"{family.name}:{split}:{seed}")
        self.v = Vocab(self.rng, vocab_side)
        self.task_id = str(uuid.uuid5(NS, f"{family.name}:{split}:{seed}" + (f":{tag}" if tag else "")))
        self.dir = os.path.join(root, "tasks", family.name, self.task_id)
        self.config: List[Dict[str, Any]] = []
        self._uploads: List[Dict[str, str]] = []
        self._upload_inserted = False
        self.instruction: str = ""
        self.evaluator: Dict[str, Any] = {}
        self.init_state: Dict[str, Optional[str]] = {}
        self.oracle_changes: Dict[str, Optional[str]] = {}
        self.perturbs: List[Dict[str, Any]] = []
        self.alternatives: List[Dict[str, Any]] = []   # other end states that must also score 1
        self._say_args: Optional[Dict[str, Any]] = None
        self.vm_oracle: List[Dict[str, Any]] = []
        self.est_steps: int = 5
        self.related_apps: List[str] = list(family.apps)
        self.extra_meta: Dict[str, Any] = {}
        self._n = 0
        self.check_targets: List[str] = []  # canonical strings for contamination guard

    # ------------------------------------------------------------------ files
    def _write(self, sub: str, name: str, data: bytes) -> str:
        self._n += 1
        d = os.path.join(self.dir, sub)
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, f"{self._n:02d}_{os.path.basename(name)}")
        with open(path, "wb") as f:
            f.write(data if isinstance(data, bytes) else data.encode("utf-8"))
        return path

    def put(self, vm_path: str, data, upload: bool = True) -> str:
        """An initial-state file. Uploaded to the VM unless upload=False (e.g. the web
        app's state file, which the app itself creates at start)."""
        local = self._write("init", vm_path, data)
        self.init_state[vm_path] = local
        if upload:
            self._uploads.append({"local_path": local, "path": vm_path})
        else:  # created inside the VM by the task's own app/server at start
            self.extra_meta.setdefault("created_in_vm", []).append(vm_path)
        return local

    def gold(self, name: str, data) -> str:
        return self._write("gold", name, data)

    def oracle(self, vm_path: str, data) -> str:
        """End-state file after a correct solution (None data = file deleted)."""
        if data is None:
            self.oracle_changes[vm_path] = None
            return ""
        local = self._write("oracle", vm_path, data)
        self.oracle_changes[vm_path] = local
        return local

    def perturb(self, label: str, changes: Dict[str, Any]) -> None:
        """A near-miss end state. changes: vm_path -> bytes | None (deleted) | 'ORACLE'
        (take the oracle file). Paths not mentioned keep their *initial* content."""
        k = len(self.perturbs)
        out: Dict[str, Optional[str]] = {}
        for vm_path, data in changes.items():
            if data is None:
                out[vm_path] = None
            elif isinstance(data, str) and data == "ORACLE":
                out[vm_path] = self.oracle_changes[vm_path]
            else:
                out[vm_path] = self._write(f"perturb/{k}", vm_path, data)
        self.perturbs.append({"label": label, "changes": out})

    def alt(self, label: str, changes: Dict[str, Any]) -> None:
        """A *valid alternative* end state (same encoding as perturb); the checker must give 1."""
        self.perturb("__alt__" + label, changes)
        self.alternatives.append(self.perturbs.pop())
        self.alternatives[-1]["label"] = label

    def alt_oracle(self, label: str, changes: Dict[str, Any]) -> None:
        merged: Dict[str, Any] = {p: "ORACLE" if v is not None else None for p, v in self.oracle_changes.items()}
        merged.update(changes)
        self.alt(label, merged)

    def perturb_oracle(self, label: str, changes: Dict[str, Any]) -> None:
        """Near miss = oracle end state with some paths overridden."""
        merged: Dict[str, Any] = {p: "ORACLE" if v is not None else None for p, v in self.oracle_changes.items()}
        merged.update(changes)
        self.perturb(label, merged)

    def virtual(self, key: str) -> str:
        return VIRTUAL_PREFIX + key

    # ------------------------------------------------------------------ config steps
    def flush_uploads(self) -> None:
        if self._uploads:
            self.config.append({"type": "upload_file", "parameters": {"files": list(self._uploads)}})
            self._uploads = []

    def step(self, type_: str, **params) -> None:
        self.flush_uploads()
        self.config.append({"type": type_, "parameters": params})

    def open(self, vm_path: str) -> None:
        self.step("open", path=vm_path)

    def launch(self, command, shell: bool = False) -> None:
        self.step("launch", command=command, shell=shell)

    def execute(self, command, shell: bool = False) -> None:
        self.step("execute", command=command, shell=shell)

    def sleep(self, seconds: float) -> None:
        self.step("sleep", seconds=seconds)

    def activate(self, window_name: str, strict: bool = False) -> None:
        self.step("activate_window", window_name=window_name, strict=strict)

    # ------------------------------------------------------------------ instruction
    def say(self, clauses=None, context: str = "", suffix: str = "", **slots) -> str:
        clauses = clauses or self.family.clauses
        train_c, dev_c = grammar.split_templates(clauses, self.family.n_dev_clauses)
        use = dev_c if (self.split == "dev" and not self.extra_meta.get("dev_family")) else train_c
        if self.extra_meta.get("dev_family"):
            use = list(clauses)
        self.instruction = grammar.render(use, self.rng, context=context, suffix=suffix, **slots)
        self._say_args = {"use": use, "context": context, "suffix": suffix, "slots": slots}
        return self.instruction

    def paraphrases(self, n: int = 3) -> List[str]:
        """Up to n other renderings of the same instruction (same slots, other templates and
        frames), drawn from a separate rng so the main instruction stream is unchanged."""
        if not self._say_args:
            return []
        a = self._say_args
        prng = random.Random(f"para:{self.task_id}")
        out: List[str] = []
        for _ in range(8 * n):
            try:
                txt = grammar.render(a["use"], prng, context=a["context"], suffix=a["suffix"], **a["slots"])
            except Exception:
                break
            if txt != self.instruction and txt not in out:
                out.append(txt)
            if len(out) >= n:
                break
        return out

    # ------------------------------------------------------------------ output
    def finalize(self) -> Dict[str, Any]:
        if self._uploads:
            self.config.insert(0, {"type": "upload_file", "parameters": {"files": list(self._uploads)}})
            self._uploads = []
        fam = self.family
        task = {
            "id": self.task_id,
            "snapshot": fam.domain,
            "instruction": self.instruction,
            "source": f"cua22-synthetic:{fam.name}",
            "config": self.config,
            "trajectory": "trajectories/",
            "related_apps": self.related_apps,
            "evaluator": self.evaluator,
            "proxy": False,
            "fixed_ip": False,
            "possibility_of_env_change": "low",
            "cua22": {
                "family": fam.name,
                "domain": fam.domain,
                "split": self.split,
                "seed": self.seed,
                "skills": fam.skills,
                "apps": fam.apps,
                "est_steps": self.est_steps,
                "difficulty": difficulty_bucket(self.est_steps),
                "requires_ext_metrics": fam.ext_metrics,
                "offline_checkable": fam.offline_checkable,
                "vm_oracle_kind": fam.vm_oracle_kind,
                "check_targets": self.check_targets,
                "generation": fam.generation,
                "paraphrases": self.paraphrases(3),
                **self.extra_meta,
            },
        }
        side = {
            "task_id": self.task_id,
            "initial": self.init_state,
            "oracle": self.oracle_changes,
            "perturbations": self.perturbs,
            "alternatives": self.alternatives,
            "vm_oracle": self.vm_oracle,
        }
        os.makedirs(self.dir, exist_ok=True)
        with open(os.path.join(self.dir, "task.json"), "w") as f:
            json.dump(task, f, indent=1)
        with open(os.path.join(self.dir, "oracle.json"), "w") as f:
            json.dump(side, f, indent=1)
        return task


# ---------------------------------------------------------------------- evaluator helpers

def vm_file(vm_path: str, dest: Optional[str] = None) -> Dict[str, Any]:
    return {"type": "vm_file", "path": vm_path, "dest": dest or ("result_" + os.path.basename(vm_path))}


def local_file(path: str, dest: Optional[str] = None) -> Dict[str, Any]:
    return {"type": "local_file", "path": path, "dest": dest or ("gold_" + os.path.basename(path))}


def rule(rules: Any) -> Dict[str, Any]:
    return {"type": "rule", "rules": rules}


# Ctrl+S on an .xlsx/.docx/.pptx can raise LibreOffice's "Keep current format" dialog. The
# OSWorld image may have that warning disabled (its own tasks press only Ctrl+S); to be safe the
# postconfig presses Enter (= the default "Use <format>!" button, i.e. keep the format) only if a
# window with that title is present after the save. Pressing nothing when there is no dialog
# keeps the document untouched.
_SAVE_KEEP_FORMAT = (
    "import pyautogui,time,subprocess\n"
    "pyautogui.hotkey('ctrl','s'); time.sleep(1.5)\n"
    "w=subprocess.run(['wmctrl','-l'],capture_output=True,text=True).stdout.lower()\n"
    "if 'keep current format' in w:\n"
    "    pyautogui.press('enter'); time.sleep(1.5)\n")


def lo_save_postconfig(window_title: str) -> List[Dict[str, Any]]:
    """Same pattern as OSWorld's LibreOffice tasks (focus the document window, Ctrl+S), plus
    accepting the keep-format dialog if it appears."""
    return [
        {"type": "activate_window", "parameters": {"window_name": window_title, "strict": True}},
        {"type": "sleep", "parameters": {"seconds": 0.5}},
        {"type": "execute", "parameters": {"command": ["python", "-c", _SAVE_KEEP_FORMAT]}},
        {"type": "sleep", "parameters": {"seconds": 0.5}},
    ]


LO_APP_TITLE = {"xlsx": "LibreOffice Calc", "csv": "LibreOffice Calc", "ods": "LibreOffice Calc",
                "docx": "LibreOffice Writer", "odt": "LibreOffice Writer",
                "pptx": "LibreOffice Impress", "odp": "LibreOffice Impress"}
LO_FILTER = {"xlsx": "xlsx:Calc MS Excel 2007 XML", "docx": "docx:MS Word 2007 XML",
             "pptx": "pptx:Impress MS PowerPoint 2007 XML", "csv": "csv:Text - txt - csv (StarCalc):44,34,76,1",
             "pdf": "pdf"}


def lo_window(vm_path: str) -> str:
    ext = vm_path.rsplit(".", 1)[-1].lower()
    return f"{os.path.basename(vm_path)} - {LO_APP_TITLE[ext]}"


def vm_oracle_upload(b: Builder, reopen: Optional[str] = None, kill: Optional[str] = None) -> None:
    """VM oracle = push the oracle end-state files (direct file manipulation)."""
    steps: List[Dict[str, Any]] = []
    if kill:
        steps += [{"type": "execute", "parameters": {"command": ["pkill", "-f", kill], "shell": False}},
                  {"type": "sleep", "parameters": {"seconds": 2}}]
    ups = [{"local_path": lp, "path": vp} for vp, lp in b.oracle_changes.items() if lp]
    dels = [vp for vp, lp in b.oracle_changes.items() if lp is None and not vp.startswith(VIRTUAL_PREFIX)]
    if dels:
        steps.append({"type": "execute", "parameters": {"command": ["rm", "-rf"] + dels, "shell": False}})
    ups = [u for u in ups if not u["path"].startswith(VIRTUAL_PREFIX)]
    if ups:
        steps.append({"type": "upload_file", "parameters": {"files": ups}})
    if reopen:
        steps.append({"type": "open", "parameters": {"path": reopen}})
        steps.append({"type": "sleep", "parameters": {"seconds": 3}})
    b.vm_oracle = steps


LO_PROFILE = "/home/user/.config/libreoffice/4/user"
# Remove RecoveryList / RecoveryInfo items (one <item> per line in registrymodifications.xcu) and
# the emergency-save backups, so a restarted LibreOffice does not offer document recovery.
LO_CLEAR_RECOVERY = (f"sed -i '/org.openoffice.Office.Recovery\\/Recovery/d' {LO_PROFILE}/registrymodifications.xcu 2>/dev/null;"
                     f" rm -rf {LO_PROFILE}/backup/* 2>/dev/null;")


def vm_oracle_lo_roundtrip(b: Builder, vm_path: str, extra_paths: Optional[List[str]] = None,
                           convert: bool = True) -> None:
    """VM oracle for a document open in LibreOffice: close LO, convert the oracle file with a
    headless LO (separate profile) so the checked file has LibreOffice's own serialisation,
    then reopen it so the task's Ctrl+S postconfig has its window. Exercises getter, LO
    round-trip and postconfig together."""
    ext = vm_path.rsplit(".", 1)[-1].lower()
    tmpdir = "/tmp/cua22_oracle"
    src = f"{tmpdir}/{os.path.basename(vm_path)}"
    outdir = os.path.dirname(vm_path)
    steps: List[Dict[str, Any]] = [
        # Killing the GUI LibreOffice leaves it marked as crashed: the next start shows the modal
        # "Document Recovery" dialog, open_file never sees the document's window title and
        # /setup/open_file hangs for its 30-minute TIMEOUT (VM run1). So after the kill we
        # (a) wipe the recovery state from the user profile and (b) restart with --norestore.
        {"type": "execute", "parameters": {"command": ["pkill", "-f", "soffice"], "shell": False}},
        {"type": "sleep", "parameters": {"seconds": 3}},
        {"type": "execute", "parameters": {"command": ["pkill", "-9", "-f", "soffice"], "shell": False}},
        {"type": "execute", "parameters": {"command": LO_CLEAR_RECOVERY + f" rm -f '{outdir}'/.~lock.* /tmp/cua22_oracle/*",
                                           "shell": True}},
    ]
    if convert:
        steps += [
            {"type": "upload_file", "parameters": {"files": [{"local_path": b.oracle_changes[vm_path], "path": src}]}},
            {"type": "execute", "parameters": {"command": [
                "soffice", "--headless", "-env:UserInstallation=file:///tmp/cua22_lo_profile",
                "--convert-to", LO_FILTER[ext], "--outdir", outdir, src], "shell": False}}]
    else:
        # view-only settings (frozen panes) are dropped by a headless conversion, which has no
        # view; push the oracle file as written by openpyxl instead.
        steps.append({"type": "upload_file", "parameters": {"files": [{"local_path": b.oracle_changes[vm_path], "path": vm_path}]}})
    for p in extra_paths or []:
        lp = b.oracle_changes.get(p)
        if lp:
            steps.append({"type": "upload_file", "parameters": {"files": [{"local_path": lp, "path": p}]}})
    steps += [{"type": "launch", "parameters": {"command": ["soffice", "--norestore", vm_path], "shell": False}},
              {"type": "sleep", "parameters": {"seconds": 5}},
              # open_file waits for the window title; with LO already up it just focuses the document
              {"type": "open", "parameters": {"path": vm_path}},
              {"type": "sleep", "parameters": {"seconds": 3}}]
    b.vm_oracle = steps


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
