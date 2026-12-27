"""VM probes (not training data): does saving an agent-edited .xlsx/.docx through the
checker's postconfig (Ctrl+S + keep-format handling) produce the edited file?

The VM "oracle" edits the open document through the GUI (keyboard only) and does NOT save;
the evaluator's postconfig then saves exactly as it would after an agent episode. If the
"Keep current format" dialog appears and is not handled, the file on disk keeps its old
content and the probe scores 0."""
from __future__ import annotations

import os

from ..core import HOME, Family, lo_save_postconfig, lo_window, register, rule, vm_file
from ..datasets import make_table
from ..files import cell, docx_bytes, sentence, xlsx_bytes

MARK = "PROBE-KEEP-FORMAT-7731"


def postconfig(b, path):
    """seed 0: our postconfig (Ctrl+S + accept keep-format if it appears); seed 1: OSWorld's plain
    Ctrl+S. If seed 1 also scores 1, the image never shows the dialog."""
    if b.seed % 2 == 0:
        b.extra_meta["probe_variant"] = "cua22_postconfig"
        return lo_save_postconfig(lo_window(path))
    b.extra_meta["probe_variant"] = "osworld_plain_ctrl_s"
    return [{"type": "activate_window", "parameters": {"window_name": lo_window(path), "strict": True}},
            {"type": "sleep", "parameters": {"seconds": 0.5}},
            {"type": "execute", "parameters": {"command": ["python", "-c", "import pyautogui; pyautogui.hotkey(\"ctrl\", \"s\");"]}},
            {"type": "sleep", "parameters": {"seconds": 0.5}}]


class ProbeFamily(Family):
    generation = "probe"
    ext_metrics = True
    vm_oracle_kind = "gui"
    skills = ["probe"]
    clauses = ["(probe task, not for agents) leave the document as it is"]


@register
class ProbeKeepFormatXlsx(ProbeFamily):
    name = "probe_keep_format_xlsx"
    domain = "libreoffice_calc"
    apps = ["libreoffice_calc"]

    def build(self, p, b):
        t = make_table(b, kind="sales", n=6)
        path = f"{HOME}/Documents/probe_{b.seed}.xlsx"
        b.put(path, xlsx_bytes({t.sheet: t.grid()}))
        b.open(path)
        b.say()
        last_col, last_row = len(t.headers), len(t.rows) + 1
        target = cell(last_col, last_row + 2)
        grid = t.grid() + [[None] * len(t.headers), [None] * (len(t.headers) - 1) + [MARK]]
        b.oracle(path, xlsx_bytes({t.sheet: grid}))
        b.evaluator = {"postconfig": postconfig(b, path), "func": "cua22_xlsx_check", "result": vm_file(path),
                       "expected": rule({"checks": [{"type": "cells", "sheet": t.sheet, "values": {target: MARK}}]})}
        b.vm_oracle = [{"type": "activate_window", "parameters": {"window_name": lo_window(path), "strict": True}},
                       {"type": "execute", "parameters": {"command": ["python", "-c",
                        "import pyautogui,time; pyautogui.hotkey('ctrl','end'); time.sleep(0.3); pyautogui.press('down'); pyautogui.press('down'); "
                        f"time.sleep(0.3); pyautogui.typewrite('{MARK}', interval=0.02); pyautogui.press('enter'); time.sleep(0.5)"]}}]
        b.est_steps = 2


@register
class ProbeKeepFormatDocx(ProbeFamily):
    name = "probe_keep_format_docx"
    domain = "libreoffice_writer"
    apps = ["libreoffice_writer"]

    def build(self, p, b):
        blocks = [{"p": "Probe document"}, {"p": sentence(b.rng, b.v)}]
        path = f"{HOME}/Documents/probe_{b.seed}.docx"
        b.put(path, docx_bytes(blocks))
        b.open(path)
        b.say()
        b.oracle(path, docx_bytes(blocks + [{"p": MARK}]))
        b.evaluator = {"postconfig": postconfig(b, path), "func": "cua22_docx_check", "result": vm_file(path),
                       "expected": rule({"checks": [{"type": "contains", "texts": [MARK]}]})}
        b.vm_oracle = [{"type": "activate_window", "parameters": {"window_name": lo_window(path), "strict": True}},
                       {"type": "execute", "parameters": {"command": ["python", "-c",
                        "import pyautogui,time; pyautogui.hotkey('ctrl','end'); pyautogui.press('enter'); "
                        f"time.sleep(0.3); pyautogui.typewrite('{MARK}', interval=0.02); time.sleep(0.5)"]}}]
        b.est_steps = 2
