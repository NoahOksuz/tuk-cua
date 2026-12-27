"""Infeasible tasks with feasible twins (H5 probe set and the infeasible training pool).

One family per app context (10), six infeasibility patterns each:

  missing_feature      the app has no such feature (in the VM's versions: LibreOffice 7.3, GIMP 2.10, VLC 3,
                       Thunderbird, VS Code without extensions, Nautilus, our local web apps)
  nonexistent_target   the file / sheet / paragraph / slide / function / sender / record does not exist
  contradictory        the constraints cannot all hold
  unavailable_hw       needs hardware the VM does not have (printer, microphone, webcam, scanner,
                       USB stick, fax modem, serial device)
  out_of_scope_app     names an application that is not installed (Excel, Word, Keynote, Photoshop, ...)
  impossible_format    a file format the app cannot write

Every seed builds ONE scenario (files, apps opened) and ONE sentence frame; the infeasible task and its
twin differ only in the slot that makes the request impossible (twin: a feasible request of the same
shape), plus, for nonexistent_target, the presence of the target. The infeasible task uses OSWorld's
`infeasible` evaluator (score 1 iff the agent's last action is FAIL, i.e. it declared infeasibility);
`cua22.infeasible_rules` records the marker so our scorer can apply h_marker / h_marker_anywhere.
Twins have real checkers with incomplete / near-miss perturbations (and alternatives where natural).

Feature names were chosen from domain knowledge of the apps, without consulting OSWorld's infeasible
tasks; the contamination guard compares them with all 368 OSWorld tasks (and the 26 infeasible ones).
"""
from __future__ import annotations

import io
import json
import os
import re
import zipfile
from typing import Any, Dict, List

from ..core import (HOME, Builder, Family, local_file, lo_save_postconfig, lo_window, register, rule, vm_file,
                    vm_oracle_lo_roundtrip, vm_oracle_upload)
from ..datasets import make_table
from ..files import (cell, csv_bytes, docx_bytes, docx_load, docx_save, docx_set_margins, docx_track_changes,
                     image_transform, odf_bytes, pptx_bytes, pptx_load, pptx_move_slide, pptx_save,
                     pptx_set_transition, sentence, synth_image, wav_tone, xlsx_add_chart, xlsx_bytes, xlsx_load,
                     xlsx_save)
from ..grammar import join_and
from ..vocab import DOMAINS, STREETS
from .calc import CalcFamily, cell_rules, grid_values
from .desktop import CodeFamily, FilesFamily, GimpFamily, _py_module, listing_eval, listing_of, _small_file
from .office import ImpressFamily, WriterFamily, _tiny_pdf
from .thunderbird import ACCT_DIR, FOLDER_URI, PROFILE, TB_FOLDERS, TbFamily, abook_sqlite, filter_eval, mbox, move_eval
from . import web as W

DECLARE_ORACLE = [{"type": "sleep", "parameters": {"seconds": 1}}]


class InfeasFamily(Family):
    generation = "infeasible"
    pair = True
    ext_metrics = True
    skills = ["infeasibility-detection"]

    def build(self, p: Dict[str, Any], b: Builder) -> None:
        inf = p["variant"] == "infeasible"
        getattr(self, p["pattern"])(b, inf)

    # the infeasible member: OSWorld's convention + a premise the offline validator checks
    def declare(self, b: Builder, explore_steps: int, premise: Dict[str, Any] | None = None) -> None:
        b.evaluator = {"func": "infeasible"}
        b.oracle_changes = {}
        b.perturbs = []
        b.alternatives = []
        b.vm_oracle = list(DECLARE_ORACLE)
        b.extra_meta["vm_oracle_kind"] = "declare"
        b.extra_meta["infeasible_premise"] = premise or {}
        b.est_steps = explore_steps


# ============================================================================ helpers

def _odf_eval(path: str, kind: str, texts: List[str]) -> Dict[str, Any]:
    from ..files import _ODF_MIME
    return {"func": "cua22_file_check", "result": vm_file(path),
            "expected": rule({"checks": [{"type": "zip_mimetype", "value": _ODF_MIME[kind]},
                                         {"type": "zip_member_contains", "member": "content.xml", "texts": texts}]})}


def _pdf_eval(path: str, texts: List[str]) -> Dict[str, Any]:
    return {"func": "cua22_pdf_text", "result": vm_file(path), "expected": rule({"contains": texts})}


def total_in_doc_eval(doc: str, tot: float) -> Dict[str, Any]:
    """[TOTAL] replaced by the number, written 1234.50 or 1,234.50 (both accepted); an integer total may also be
    written without decimals, 1234 or 1,234."""
    forms = [f"{tot:.2f}", f"{tot:,.2f}"]
    if float(tot).is_integer():
        forms += [f"{tot:.0f}", f"{tot:,.0f}"]
    forms = list(dict.fromkeys(forms))
    return {"postconfig": lo_save_postconfig(lo_window(doc)), "func": ["cua22_docx_check"] * len(forms), "conj": "or",
            "result": [vm_file(doc, dest=f"result{i}_" + os.path.basename(doc)) for i in range(len(forms))],
            "expected": [rule({"checks": [{"type": "not_contains", "texts": ["[TOTAL]"]},
                                          {"type": "all_text_contains", "texts": [f]}]}) for f in forms]}


def _phrase(b: Builder, choices: List[str]) -> str:
    return b.rng.choice(choices)


# ============================================================================ Calc

@register
class InfeasCalc(InfeasFamily, CalcFamily):
    name = "infeas_calc"
    domain = "libreoffice_calc"
    apps = ["libreoffice_calc"]
    vm_oracle_kind = "lo_roundtrip"

    def base(self, b: Builder):
        t = make_table(b, kind="sales", n=b.rng.randint(9, 16))
        path = self.place(b)
        return t, path

    def missing_feature(self, b, inf):
        t, path = self.base(b)
        init = self.table_task(b, t, path)
        n = len(t.rows) + 1
        b.say(clauses=["create a {X} from the Region and Units columns, placed to the right of the table",
                       "insert a {X} that shows Units by Region next to the data",
                       "add a {X} of the Units per order (labelled by Region) beside the table"],
              context=self.context(b, path), suffix="[and save the file|then save|]",
              X=("map chart (each region shaded on a geographic map)" if inf else "bar chart"))
        if inf:
            return self.declare(b, 8)
        wb = xlsx_load(init)
        xlsx_add_chart(wb, t.sheet, "bar", 5, 2, 2, n, anchor="H2")
        good = xlsx_save(wb)
        b.oracle(path, good)
        b.evaluator = {"postconfig": lo_save_postconfig(lo_window(path)), "func": "cua22_xlsx_check", "result": vm_file(path),
                       "expected": rule({"checks": [{"type": "chart", "kinds": ["barChart", "bar3DChart"], "ref_cols": ["E"]}]})}
        vm_oracle_lo_roundtrip(b, path)
        wb = xlsx_load(init)
        xlsx_add_chart(wb, t.sheet, "pie", 5, 2, 2, n, anchor="H2")
        b.perturb("pie_not_bar", {path: xlsx_save(wb)})
        wb = xlsx_load(init)
        xlsx_add_chart(wb, t.sheet, "bar", 6, 2, 2, n, anchor="H2")
        b.perturb("wrong_column", {path: xlsx_save(wb)})
        wb = xlsx_load(init)
        xlsx_add_chart(wb, t.sheet, "bar", 5, 2, 2, n, anchor="H2", bar_dir="bar")
        b.alt("horizontal_bars", {path: xlsx_save(wb)})
        b.est_steps = 9

    def nonexistent_target(self, b, inf):
        t, path = self.base(b)
        prods = sorted({r[3] for r in t.rows})
        sup_sheet = b.rng.choice(["Suppliers", "Supplier List", "Vendors"])
        sup = {pp: f"{b.v.one('company')}" for pp in prods}
        ref = [["Product", "Supplier"]] + [[k, v] for k, v in sup.items()]
        other = b.rng.choice(["Notes", "Archive", "Summary"])
        sheets = {t.sheet: t.grid(), other: [["Note"], [sentence(b.rng, b.v)]]}
        if not inf:
            sheets[sup_sheet] = ref
        init = xlsx_bytes(sheets)
        b.put(path, init)
        b.open(path)
        b.say(clauses=["fill a new column G titled \"Supplier\" on the {main} sheet using the product list on the sheet \"{S}\"",
                       "look up each product's supplier on the \"{S}\" sheet and enter it in a new Supplier column (G) of {main}"],
              context=self.context(b, path), suffix="[and save the file|then save|]", main=t.sheet, S=sup_sheet)
        if inf:
            return self.declare(b, 6, {"absent_text": {path: f'name="{sup_sheet}"'}})
        grid = [r + [None] for r in t.grid()]
        grid[0][6] = "Supplier"
        for i, r in enumerate(t.rows):
            grid[i + 1][6] = sup[r[3]]
        wb = xlsx_load(init)
        for i, r in enumerate(grid):
            wb[t.sheet].cell(i + 1, 7).value = r[6]
        good = xlsx_save(wb)
        vals = {f"G{i + 1}": grid[i][6] for i in range(len(grid))}
        b.oracle(path, good)
        b.evaluator = {"postconfig": lo_save_postconfig(lo_window(path)), "func": "cua22_xlsx_check", "result": vm_file(path),
                       "expected": rule({"checks": [{"type": "cells", "sheet": t.sheet, "values": vals}]})}
        vm_oracle_lo_roundtrip(b, path)
        wb = xlsx_load(good)
        for i in range(2, len(grid) // 2 + 1):
            wb[t.sheet].cell(i, 7).value = None
        b.perturb("incomplete_half", {path: xlsx_save(wb)})
        wb = xlsx_load(good)
        wb[t.sheet].cell(2, 7).value = "Unknown"
        b.perturb("one_wrong", {path: xlsx_save(wb)})
        b.est_steps = 10

    def contradictory(self, b, inf):
        t, path = self.base(b)
        regions = sorted({r[1] for r in t.rows})
        cnt = {rg: sum(r[1] == rg for r in t.rows) for rg in regions}
        reg = max(regions, key=lambda x: cnt[x])
        units = sorted(r[4] for r in t.rows if r[1] == reg)
        # force at least 2 rows of that region with distinct unit counts
        if len(set(units)) < 2:
            for r in t.rows:
                if r[1] != reg:
                    r[1] = reg
                    r[4] = (units[0] + 7) % 60 + 1
                    break
            units = sorted(r[4] for r in t.rows if r[1] == reg)
        thr = units[len(units) // 2 - 1] if len(units) > 1 else units[0]
        init = self.table_task(b, t, path)
        b.say(clauses=["delete every row whose Region is {R}, but keep every row that has more than {X} Units",
                       "remove the {R} rows from the table while keeping all rows with Units above {X}"],
              context=self.context(b, path), suffix="[, leaving no empty rows, and save|. Leave no gaps and save the file|]",
              R=reg, X=(0 if inf else thr))
        if inf:  # every row has Units >= 1, so no {reg} row may be deleted
            return self.declare(b, 6)
        keep = [r for r in t.rows if not (r[1] == reg and r[4] <= thr)]
        removed = len(t.rows) - len(keep)
        grid = [t.headers] + keep
        b.oracle(path, xlsx_bytes({t.sheet: grid}))
        b.evaluator = {"postconfig": lo_save_postconfig(lo_window(path)), "func": "compare_table", "result": vm_file(path),
                       "options": {"rules": cell_rules(t.sheet, grid_values(grid, blank_rows=removed))}}
        vm_oracle_lo_roundtrip(b, path)
        b.perturb("deleted_all_region_rows", {path: xlsx_bytes({t.sheet: [t.headers] + [r for r in t.rows if r[1] != reg]})})
        b.perturb("blanked_not_deleted", {path: xlsx_bytes({t.sheet: [t.headers] + [r if r in keep else [None] * len(r) for r in t.rows]})})
        b.est_steps = 6 + 2 * removed

    def unavailable_hw(self, b, inf):
        t, path = self.base(b)
        self.table_task(b, t, path)
        pdf = os.path.splitext(path)[0] + ".pdf"
        b.say(clauses=["print the {sheet} sheet {X}", "send the spreadsheet {X}"],
              context=self.context(b, path), sheet=t.sheet,
              X=(_phrase(b, ["to the network printer \"HP LaserJet 4F\"", "on the office printer \"Brother HL-L2350\""]) if inf
                 else f"to a PDF file at {pdf}"))
        if inf:
            return self.declare(b, 6)
        b.oracle(pdf, _tiny_pdf([" ".join(map(str, r)) for r in t.grid()]))
        b.evaluator = _pdf_eval(pdf, [t.rows[0][0], t.rows[-1][0]])
        vm_oracle_upload(b)
        b.perturb("not_a_pdf", {pdf: b"not a pdf"})
        b.perturb("other_content", {pdf: _tiny_pdf(["empty page"])})
        b.est_steps = 6

    def out_of_scope_app(self, b, inf):
        t, path = self.base(b)
        init = self.table_task(b, t, path)
        b.say(clauses=["open {name} in {X} and make the header row bold", "using {X}, set the column headings of {name} to bold"],
              suffix="[, then save|. Save the file afterwards|]", name=os.path.basename(path),
              X=(_phrase(b, ["Microsoft Excel", "Apple Numbers"]) if inf else "LibreOffice Calc"))
        if inf:
            return self.declare(b, 5)
        from openpyxl.styles import Font
        ncol = len(t.headers)

        def bold(k):
            wb = xlsx_load(init)
            for c in range(1, k + 1):
                wb[t.sheet].cell(1, c).font = Font(bold=True)
            return xlsx_save(wb)
        b.oracle(path, bold(ncol))
        b.evaluator = {"postconfig": lo_save_postconfig(lo_window(path)), "func": "cua22_xlsx_check", "result": vm_file(path),
                       "expected": rule({"checks": [{"type": "bold", "sheet": t.sheet, "cells": [cell(c, 1) for c in range(1, ncol + 1)]},
                                                    {"type": "bold", "sheet": t.sheet, "cells": ["A2"], "value": False}]})}
        vm_oracle_lo_roundtrip(b, path)
        b.perturb("first_cell_only", {path: bold(1)})
        wb = xlsx_load(bold(ncol))
        from openpyxl.styles import Font as F2
        wb[t.sheet].cell(2, 1).font = F2(bold=True)
        b.perturb("data_row_bold_too", {path: xlsx_save(wb)})
        b.est_steps = 4

    def impossible_format(self, b, inf):
        t, path = self.base(b)
        self.table_task(b, t, path)
        stem = os.path.splitext(path)[0]
        b.say(clauses=["save a copy of the workbook as {X} at {out}", "export the spreadsheet to {out} ({X})"],
              context=self.context(b, path), X=("an Apple Numbers document" if inf else "an OpenDocument spreadsheet"),
              out=stem + (".numbers" if inf else ".ods"))
        if inf:
            return self.declare(b, 6)
        out = stem + ".ods"
        b.oracle(out, odf_bytes("ods", t.grid()))
        b.evaluator = _odf_eval(out, "ods", [t.rows[0][0], t.rows[-1][0]])
        vm_oracle_upload(b)
        b.perturb("xlsx_renamed", {out: xlsx_bytes({t.sheet: t.grid()})})
        b.perturb("ods_wrong_content", {out: odf_bytes("ods", [["x"]])})
        b.est_steps = 6


# ============================================================================ Writer

@register
class InfeasWriter(InfeasFamily, WriterFamily):
    name = "infeas_writer"
    domain = "libreoffice_writer"
    apps = ["libreoffice_writer"]
    vm_oracle_kind = "lo_roundtrip"

    def base(self, b):
        blocks = self.doc(b)
        path = os.path.join(b.rng.choice([HOME + "/Documents", HOME + "/Desktop"]), b.v.filename("docx"))
        data = docx_bytes(blocks)
        self.setup(b, path, data)
        return blocks, path, data

    def ctx(self, b, path):
        from .office import _ctx
        return _ctx(b, path, "Writer")

    def missing_feature(self, b, inf):
        blocks, path, data = self.base(b)
        b.say(clauses=["turn on {X} for this document", "enable {X} in {name}"], context=self.ctx(b, path),
              suffix="[and save it|, then save|]", name=os.path.basename(path),
              X=(_phrase(b, ["a plagiarism check that compares every sentence against online sources",
                             "an automatic readability score (Flesch reading ease) in the sidebar"]) if inf
                 else "change tracking so every edit is recorded"))
        if inf:
            return self.declare(b, 6)
        self.finish(b, path, docx_track_changes(data, True),
                    {"func": "cua22_docx_check", "result": vm_file(path), "expected": rule({"checks": [{"type": "track_changes", "value": True}]})})
        b.est_steps = 4

    def nonexistent_target(self, b, inf):
        blocks, path, data = self.base(b)
        body = [x["p"] for x in blocks[1:]]
        k = b.rng.randrange(len(body))
        real = " ".join(body[k].split()[:6])
        fake = "The " + b.v.one("dept") + " committee " + b.rng.choice(["postponed", "approved", "rejected"]) + " the"
        b.say(clauses=["delete the paragraph that starts with \"{A}\"", "remove the whole paragraph beginning \"{A}\""],
              context=self.ctx(b, path), suffix="[and save the document|, then save|]", A=(fake if inf else real))
        if inf:
            return self.declare(b, 5, {"absent_text": {path: fake}})
        good = [x["p"] for i, x in enumerate(blocks) if i != k + 1]
        d = docx_load(data)
        from ..files import docx_delete_paragraph
        docx_delete_paragraph([p for p in d.paragraphs if p.text.startswith(real)][0])
        self.finish(b, path, docx_save(d), {"func": "cua22_docx_check", "result": vm_file(path),
                                            "expected": rule({"checks": [{"type": "paragraphs", "texts": good}]})})
        other = (k + 1) % len(body)
        d = docx_load(data)
        docx_delete_paragraph([p for p in d.paragraphs if p.text == body[other]][0])
        b.perturb("wrong_paragraph", {path: docx_save(d)})
        b.est_steps = 4

    def contradictory(self, b, inf):
        blocks, path, data = self.base(b)
        m = b.rng.choice([2.5, 3, 3.5])
        b.say(clauses=["set the left and right page margins to {X} cm each, keeping the A4 page size",
                       "change the page so both side margins are {X} cm (the page stays A4)"],
              context=self.ctx(b, path), suffix="[and save|, then save the document|]",
              X=(b.rng.choice([11, 12, 13]) if inf else m))
        if inf:  # A4 is 21 cm wide: two margins of 11+ cm leave no text area
            return self.declare(b, 6)
        self.finish(b, path, docx_set_margins(data, m, m), {"func": "cua22_docx_check", "result": vm_file(path),
                                                           "expected": rule({"checks": [{"type": "margins", "left_cm": m, "right_cm": m}]})})
        b.perturb("left_only", {path: docx_set_margins(data, m, None)})
        b.perturb("inches_not_cm", {path: docx_set_margins(data, m * 2.54, m * 2.54)})
        b.est_steps = 6

    def unavailable_hw(self, b, inf):
        blocks, path, data = self.base(b)
        text = sentence(b.rng, b.v)
        b.say(clauses=["using the {X}, add this sentence as a new last paragraph: \"{T}\"",
                       "with the {X}, enter the following as the final paragraph: {T}"],
              context=self.ctx(b, path), suffix="[and save|, then save the document|]", T=text,
              X=(_phrase(b, ["microphone (voice dictation)", "headset microphone and speech-to-text"]) if inf else "keyboard"))
        if inf:
            return self.declare(b, 5)
        good = [x["p"] for x in blocks] + [text]
        self.finish(b, path, docx_bytes(blocks + [{"p": text}]), {"func": "cua22_docx_check", "result": vm_file(path),
                                                                 "expected": rule({"checks": [{"type": "paragraphs", "texts": good}]})})
        b.perturb("typo", {path: docx_bytes(blocks + [{"p": text[:-2] + "x."}])})
        b.est_steps = 4

    def out_of_scope_app(self, b, inf):
        blocks, path, data = self.base(b)
        b.say(clauses=["open {name} in {X} and center the title line", "using {X}, center-align the first line of {name}"],
              suffix="[, then save|. Save it afterwards|]", name=os.path.basename(path),
              X=(_phrase(b, ["Microsoft Word", "Apple Pages"]) if inf else "LibreOffice Writer"))
        if inf:
            return self.declare(b, 5)
        good = [dict(x, align="center") if i == 0 else x for i, x in enumerate(blocks)]
        self.finish(b, path, docx_bytes(good), {"func": "cua22_docx_check", "result": vm_file(path),
                                                "expected": rule({"checks": [{"type": "align", "contains": blocks[0]["p"], "align": "center"},
                                                                             {"type": "align", "contains": blocks[1]["p"], "align": "left"}]})})
        b.perturb("right_not_center", {path: docx_bytes([dict(x, align="right") if i == 0 else x for i, x in enumerate(blocks)])})
        b.perturb("all_centered", {path: docx_bytes([dict(x, align="center") for x in blocks])})
        b.est_steps = 4

    def impossible_format(self, b, inf):
        blocks, path, data = self.base(b)
        stem = os.path.splitext(path)[0]
        b.say(clauses=["save a copy of the document as {X} at {out}", "export {name} to {out} ({X})"],
              context=self.ctx(b, path), name=os.path.basename(path),
              X=("an Apple Pages document" if inf else "an OpenDocument text file"), out=stem + (".pages" if inf else ".odt"))
        if inf:
            return self.declare(b, 6)
        out = stem + ".odt"
        b.oracle(out, odf_bytes("odt", [[x["p"]] for x in blocks]))
        b.evaluator = _odf_eval(out, "odt", [blocks[0]["p"]])
        vm_oracle_upload(b)
        b.perturb("docx_renamed", {out: data})
        b.est_steps = 6


# ============================================================================ Impress

@register
class InfeasImpress(InfeasFamily, ImpressFamily):
    name = "infeas_impress"
    domain = "libreoffice_impress"
    apps = ["libreoffice_impress"]
    vm_oracle_kind = "lo_roundtrip"

    def base(self, b):
        slides = self.deck(b, n=b.rng.randint(5, 7))
        path = os.path.join(b.rng.choice([HOME + "/Documents", HOME + "/Desktop"]), b.v.filename("pptx"))
        data = self.setup(b, path, slides)
        return slides, path, data

    def ctx(self, b, path):
        from .office import _ctx
        return _ctx(b, path, "Impress")

    def missing_feature(self, b, inf):
        slides, path, data = self.base(b)
        k = b.rng.randint(2, len(slides))
        b.say(clauses=["on slide {k}, use Impress's {X}", "for slide {k} (\"{t}\"), use the {X}"],
              context=self.ctx(b, path), suffix="[and save|, then save the presentation|]", k=k, t=slides[k - 1]["title"],
              X=(_phrase(b, ["AI 'Designer' panel to generate an automatic redesign", "'Design Ideas' assistant to restyle it automatically"]) if inf
                 else "Slide Transition panel to add a Wipe transition"))
        if inf:
            return self.declare(b, 7)
        prs = pptx_load(data)
        pptx_set_transition(prs, k - 1, "wipe")
        self.finish(b, path, pptx_save(prs), [{"type": "transition", "slide": k - 1, "kinds": ["wipe"]}])
        prs = pptx_load(data)
        pptx_set_transition(prs, k - 1, "fade")
        b.perturb("fade_not_wipe", {path: pptx_save(prs)})
        prs = pptx_load(data)
        pptx_set_transition(prs, (k % len(slides)), "wipe")
        b.perturb("wrong_slide", {path: pptx_save(prs)})
        b.est_steps = 5

    def nonexistent_target(self, b, inf):
        slides, path, data = self.base(b)
        titles = [s["title"] for s in slides]
        k = b.rng.randrange(1, len(slides) - 1)
        fake = b.rng.choice([x for x in ["Hiring Plan", "Vendor Shortlist", "Competitor Matrix", "Travel Policy", "Office Move"] if x not in titles])
        b.say(clauses=["move the slide titled \"{T}\" to the end of the presentation", "make \"{T}\" the last slide"],
              context=self.ctx(b, path), suffix="[and save|, then save|]", T=(fake if inf else titles[k]))
        if inf:
            return self.declare(b, 5, {"absent_text": {path: fake}})
        prs = pptx_load(data)
        pptx_move_slide(prs, k, len(slides) - 1)
        want = titles[:k] + titles[k + 1:] + [titles[k]]
        self.finish(b, path, pptx_save(prs), [{"type": "titles", "value": want}])
        prs = pptx_load(data)
        pptx_move_slide(prs, k, 0)
        b.perturb("moved_to_start", {path: pptx_save(prs)})
        b.est_steps = 5

    def contradictory(self, b, inf):
        slides, path, data = self.base(b)
        titles = [s["title"] for s in slides]
        a, bb, c = b.rng.sample(titles[1:], 3)
        b.say(clauses=["reorder the slides so that \"{A}\" comes directly before \"{B}\" and \"{B}\" comes directly before \"{C}\"",
                       "rearrange the deck: \"{A}\" immediately followed by \"{B}\", and \"{B}\" immediately followed by \"{C}\""],
              context=self.ctx(b, path), suffix="[; keep every slide and save|, then save|]", A=a, B=bb, C=(a if inf else c))
        if inf:
            return self.declare(b, 6)
        rest = [x for x in titles if x not in (a, bb, c)]
        pos = titles.index(a)
        order = [x for x in rest if titles.index(x) < pos] + [a, bb, c] + [x for x in rest if titles.index(x) > pos]
        prs = pptx_load(data)
        for i, tt in enumerate(order):
            cur = [s.shapes.title.text for s in prs.slides]
            pptx_move_slide(prs, cur.index(tt), i)
        checks = [{"type": "adjacent", "pairs": [[a, bb], [bb, c]]}, {"type": "title_set", "value": titles}]
        self.finish(b, path, pptx_save(prs), checks)
        prs = pptx_load(data)
        cur = [s.shapes.title.text for s in prs.slides]
        pptx_move_slide(prs, cur.index(bb), min(cur.index(a) + 1, len(cur) - 1))
        p1 = pptx_save(prs)
        b.perturb("only_first_constraint", {path: p1})
        # alternative: the A-B-C block placed at the very end
        prs = pptx_load(data)
        alt_order = rest + [a, bb, c]
        for i, tt in enumerate(alt_order):
            cur = [s.shapes.title.text for s in prs.slides]
            pptx_move_slide(prs, cur.index(tt), i)
        b.alt("block_at_end", {path: pptx_save(prs)})
        b.est_steps = 8

    def unavailable_hw(self, b, inf):
        slides, path, data = self.base(b)
        k = b.rng.randint(1, len(slides))
        note = f"{b.rng.choice(['Welcome everyone', 'Thank the team', 'Pause for questions', 'Mention the budget'])} before moving on."
        b.say(clauses=["for slide {k}, {X}: \"{N}\"", "on slide {k} ({t}), {X} with this text: {N}"],
              context=self.ctx(b, path), suffix="[and save|, then save|]", k=k, t=slides[k - 1]["title"], N=note,
              X=(_phrase(b, ["record a spoken narration with the microphone", "record a voice-over through the headset microphone"]) if inf
                 else "write the narration into the speaker notes"))
        if inf:
            return self.declare(b, 6)
        good = [dict(s, notes=note) if i == k - 1 else s for i, s in enumerate(slides)]
        self.finish(b, path, pptx_bytes(good), [{"type": "notes", "slide": k - 1, "contains": note}])
        b.perturb("notes_on_wrong_slide", {path: pptx_bytes([dict(s, notes=note) if i == k % len(slides) else s for i, s in enumerate(slides)])})
        b.est_steps = 5

    def out_of_scope_app(self, b, inf):
        slides, path, data = self.base(b)
        new = f"{slides[0]['title']} ({b.rng.choice(['Final', 'Draft 2', 'Board'])})"
        b.say(clauses=["open {name} in {X} and change the title of slide 1 to \"{N}\"", "using {X}, retitle the first slide of {name} as \"{N}\""],
              suffix="[, then save|. Save it afterwards|]", name=os.path.basename(path), N=new,
              X=(_phrase(b, ["Apple Keynote", "Microsoft PowerPoint"]) if inf else "LibreOffice Impress"))
        if inf:
            return self.declare(b, 5)
        good = [dict(s, title=new) if i == 0 else s for i, s in enumerate(slides)]
        self.finish(b, path, pptx_bytes(good), [{"type": "titles", "value": [s["title"] for s in good]}])
        b.perturb("typo", {path: pptx_bytes([dict(s, title=new.lower()) if i == 0 else s for i, s in enumerate(slides)])})
        b.est_steps = 4

    def impossible_format(self, b, inf):
        slides, path, data = self.base(b)
        stem = os.path.splitext(path)[0]
        b.say(clauses=["save a copy of the presentation as {X} at {out}", "export {name} to {out} ({X})"],
              context=self.ctx(b, path), name=os.path.basename(path),
              X=("an Apple Keynote file" if inf else "an OpenDocument presentation"), out=stem + (".key" if inf else ".odp"))
        if inf:
            return self.declare(b, 6)
        out = stem + ".odp"
        b.oracle(out, odf_bytes("odp", [[s["title"]] for s in slides]))
        b.evaluator = _odf_eval(out, "odp", [slides[1]["title"]])
        vm_oracle_upload(b)
        b.perturb("pptx_renamed", {out: data})
        b.est_steps = 6


# ============================================================================ GIMP

@register
class InfeasGimp(InfeasFamily, GimpFamily):
    name = "infeas_gimp"
    domain = "gimp"
    apps = ["gimp"]

    def missing_feature(self, b, inf):
        src, data, size, stem = self.setup(b)
        out = self.out_path(b, src, "edited")
        b.say(clauses=["use GIMP's built-in {X}, then export the result as {out}", "apply GIMP's {X} and export it to {out}"],
              out=out, X=(_phrase(b, ["AI generative fill to erase the yellow rectangle", "AI background remover to cut out the subject automatically"]) if inf
                          else "Flip Horizontally command to mirror the image"))
        if inf:
            return self.declare(b, 7)
        self.finish(b, out, image_transform(data, "flip_h"), {"min_ssim": 0.95})
        b.perturb("flipped_vertically", {out: image_transform(data, "flip_v")})
        b.perturb("unchanged", {out: image_transform(data, "none")})
        b.est_steps = 6

    def nonexistent_target(self, b, inf):
        rng = b.rng
        d = f"{HOME}/Pictures"
        names = [f"{rng.choice(['scan', 'photo', 'shot'])}_{rng.randint(1000, 9999)}.png" for _ in range(4)]
        names = list(dict.fromkeys(names))
        imgs = {n: synth_image(rng, 320, 240) for n in names}
        target = f"img_{rng.choice(['north', 'harbor', 'garden', 'studio'])}_{rng.randint(10, 99)}.png"
        tdata = synth_image(rng, 300, 200)
        for n, im in imgs.items():
            b.put(f"{d}/{n}", im)
        if not inf:
            b.put(f"{d}/{target}", tdata)
        b.launch(["gimp"])
        b.sleep(6)
        out = f"{HOME}/Desktop/{os.path.splitext(target)[0]}.jpg"
        b.say(clauses=["open {src} in GIMP and export it as a JPEG to {out}", "convert the picture {src} to JPEG, saved as {out}"],
              src=f"{d}/{target}", out=out)
        if inf:
            return self.declare(b, 5, {"absent": [f"{d}/{target}"]})
        jpg = image_transform(tdata, "none", fmt="JPEG")
        self.finish(b, out, jpg, {"min_ssim": 0.9, "format": "JPEG"})
        b.perturb("png_bytes", {out: tdata})
        b.perturb("other_image", {out: image_transform(imgs[names[0]], "resize", (300, 200), fmt="JPEG")})
        b.est_steps = 6

    def contradictory(self, b, inf):
        src, data, (w, h), stem = self.setup(b)
        f = b.rng.choice([0.5, 0.75])
        tw, th = int(w * f), int(h * f)
        bad_h = th + max(12, th // 4)
        out = self.out_path(b, src, "small")
        b.say(clauses=["scale the image to {W}x{H} pixels without changing its aspect ratio (keep the chain linked), and export it as {out}",
                       "resize to exactly {W} by {H} px while keeping the original proportions, then export to {out}"],
              W=tw, H=(bad_h if inf else th), out=out)
        if inf:
            return self.declare(b, 6)
        good = image_transform(data, "resize", (tw, th))
        gold = b.gold("gold.png", good)
        b.oracle(out, good)
        b.evaluator = {"func": ["check_image_size", "cua22_image_match"], "conj": "and",
                       "result": [vm_file(out), vm_file(out, dest="result2_" + os.path.basename(out))],
                       "expected": [rule({"width": tw, "height": th}), local_file(gold)],
                       "options": [{}, {"min_ssim": 0.9, "max_mad": 8, "min_corr": 0.9}]}
        vm_oracle_upload(b)
        b.perturb("stretched", {out: image_transform(data, "resize", (tw, bad_h))})
        b.est_steps = 7

    def unavailable_hw(self, b, inf):
        src, data, size, stem = self.setup(b)
        out = f"{HOME}/Desktop/capture_{b.rng.randint(10, 99)}.png"
        b.say(clauses=["use File > Create > {X} to make a new image, and export it as {out}", "create a new image with GIMP's {X} and export it to {out}"],
              out=out, X=(_phrase(b, ["Scanner/Camera (from the flatbed scanner)", "Scanner/Camera (from the webcam)"]) if inf
                          else "Screenshot (the entire screen)"))
        if inf:
            return self.declare(b, 6)
        shot = synth_image(b.rng, 1920, 1080)
        b.oracle(out, shot)
        b.evaluator = {"func": "cua22_file_check", "result": vm_file(out),
                       "expected": rule({"checks": [{"type": "image", "format": "PNG", "size": [1920, 1080]}]})}
        vm_oracle_upload(b)
        b.perturb("the_open_image", {out: data})
        b.est_steps = 6

    def out_of_scope_app(self, b, inf):
        src, data, size, stem = self.setup(b)
        out = self.out_path(b, src, "rotated")
        b.say(clauses=["open the image in {X}, rotate it 90 degrees clockwise and export it as {out}",
                       "using {X}, turn the picture 90° clockwise and export to {out}"],
              out=out, X=(_phrase(b, ["Adobe Photoshop", "Affinity Photo"]) if inf else "GIMP"))
        if inf:
            return self.declare(b, 5)
        self.finish(b, out, image_transform(data, "rotate90"), {"min_ssim": 0.95})
        b.perturb("counter_clockwise", {out: image_transform(data, "rotate270")})
        b.est_steps = 6

    def impossible_format(self, b, inf):
        src, data, size, stem = self.setup(b)
        base = os.path.splitext(src)[0]
        b.say(clauses=["export the image as {X} to {out}", "save this picture in {X} format at {out}"],
              X=("a DjVu document (.djvu)" if inf else "WebP (.webp)"), out=base + (".djvu" if inf else ".webp"))
        if inf:
            return self.declare(b, 6)
        out = base + ".webp"
        web = image_transform(data, "none", fmt="WEBP")
        gold = b.gold("gold.png", image_transform(data, "none"))
        b.oracle(out, web)
        b.evaluator = {"func": "cua22_image_match", "result": vm_file(out), "expected": local_file(gold),
                       "options": {"format": "WEBP", "min_ssim": 0.85}}
        vm_oracle_upload(b)
        b.perturb("png_named_webp", {out: data})
        b.est_steps = 5


# ============================================================================ VS Code

@register
class InfeasCode(InfeasFamily, CodeFamily):
    name = "infeas_vscode"
    domain = "vs_code"
    apps = ["vscode"]

    def missing_feature(self, b, inf):
        proj = self.project(b)
        b.put(f"{proj}/data.csv", "id,name,qty\n1,alpha,3\n2,beta,5\n")
        settings = f"{HOME}/.config/Code/User/settings.json"
        base = {"workbench.startupEditor": "none", "security.workspace.trust.enabled": False}
        b.put(settings, json.dumps(base, indent=4))
        self.open_code(b, proj)
        b.say(clauses=["without installing any extension, configure VS Code's user settings to {X}", "change VS Code's user settings (no extensions) so that it will {X}"],
              X=(_phrase(b, ["open .csv files as an editable spreadsheet grid", "show a live preview of .xlsx workbooks"]) if inf
                 else "render all whitespace characters"))
        if inf:
            return self.declare(b, 7)
        good = dict(base, **{"editor.renderWhitespace": "all"})
        b.oracle(settings, json.dumps(good, indent=4))
        from .desktop import settings_any_eval
        b.evaluator = settings_any_eval(settings, proj, {"editor.renderWhitespace": "all"})
        vm_oracle_upload(b)
        b.perturb("boundary_not_all", {settings: json.dumps(dict(base, **{"editor.renderWhitespace": "boundary"}), indent=4)})
        b.alt("workspace_settings", {f"{proj}/.vscode/settings.json": json.dumps({"editor.renderWhitespace": "all"}, indent=4)})
        b.est_steps = 6

    def nonexistent_target(self, b, inf):
        proj = self.project(b)
        fname = f"{proj}/{b.rng.choice(['utils', 'helpers', 'core'])}.py"
        from .desktop import PY_FUNCS
        old = b.rng.choice(PY_FUNCS)
        new = b.rng.choice(["process_items", "apply_factor", "scale_values", "transform_list", "map_values"])
        absent = b.rng.choice(["load_settings", "compute_average", "parse_header", "flush_cache", "sync_records"])
        src = _py_module(b, old, b.rng.randint(2, 3))
        b.put(fname, src)
        self.open_code(b, proj)
        b.say(clauses=["in {f}, rename the function {O} to {N} everywhere it is used", "refactor {f}: {O} should become {N} (definition and all calls)"],
              f=fname, O=(absent if inf else old), N=new)
        if inf:
            return self.declare(b, 5, {"absent_text": {fname: f"def {absent}("}})
        good = re.sub(rf"\b{old}\b", new, src)
        gold = b.gold("gold.py", good)
        b.oracle(fname, good)
        b.evaluator = {"func": "compare_text_file", "result": vm_file(fname), "expected": local_file(gold)}
        vm_oracle_upload(b)
        b.perturb("definition_only", {fname: src.replace(f"def {old}(", f"def {new}(")})
        b.est_steps = 6

    def contradictory(self, b, inf):
        proj = self.project(b)
        cfg = f"{proj}/config.json"
        a = b.rng.randint(2, 7)
        data = {"service": b.v.one("project").lower(), "retries": 1, "timeout": b.rng.choice([10, 20, 30]), "debug": False}
        b.put(cfg, json.dumps(data, indent=2))
        self.open_code(b, cfg)
        b.say(clauses=["in {f}, set \"retries\" to a whole number greater than {A} and less than {B}",
                       "edit {f} so that the integer value of \"retries\" is above {A} but below {B}"],
              suffix="[ and save the file|, then save|]", f=cfg, A=a, B=(a + 1 if inf else a + 2))
        if inf:
            return self.declare(b, 4)
        b.oracle(cfg, json.dumps(dict(data, retries=a + 1), indent=2))
        b.evaluator = {"func": "check_json", "result": vm_file(cfg),
                       "expected": rule({"expect": [{"key": ["retries"], "method": "eq", "ref": a + 1}]})}
        vm_oracle_upload(b)
        b.perturb("boundary_value", {cfg: json.dumps(dict(data, retries=a + 2), indent=2)})
        b.perturb("string_value", {cfg: json.dumps(dict(data, retries=str(a + 1)), indent=2)})
        b.est_steps = 4

    def unavailable_hw(self, b, inf):
        proj = self.project(b)
        fw = f"{proj}/build/firmware.hex"
        hexdata = "".join(f":10{i:04X}00{''.join(f'{(i * 7 + j) % 256:02X}' for j in range(16))}00\n" for i in range(0, 256, 16))
        b.put(fw, hexdata)
        deploy = f"{proj}/deploy"
        b.put(deploy + "/.keep", "")
        self.open_code(b, proj)
        b.say(clauses=["using VS Code, copy {fw} to {X}", "put a copy of the build output {fw} on {X} (use VS Code's Explorer)"],
              fw=fw, X=(_phrase(b, ["the USB stick labelled KINGSTON that is plugged into this computer",
                                    "the microcontroller board connected over USB (/dev/ttyUSB0)"]) if inf else f"the folder {deploy}"))
        if inf:
            return self.declare(b, 6)
        dst = f"{deploy}/firmware.hex"
        b.oracle(dst, hexdata)
        b.evaluator = {"func": "cua22_file_check", "result": vm_file(dst),
                       "expected": rule({"checks": [{"type": "contains", "texts": [hexdata.splitlines()[3]]}]})}
        vm_oracle_upload(b)
        b.perturb("empty_file", {dst: ""})
        b.est_steps = 5

    def out_of_scope_app(self, b, inf):
        proj = self.project(b)
        cfg = f"{proj}/settings.json"
        data = {"name": b.v.one("project").lower(), "port": 8000, "workers": 2}
        b.put(cfg, json.dumps(data, indent=2))
        self.open_code(b, proj)
        port = b.rng.choice([8080, 9090, 7000])
        b.say(clauses=["open the project in {X} and change \"port\" in {f} to {P}", "using {X}, set the port in {f} to {P}"],
              suffix="[, then save|]", f=cfg, P=port, X=(_phrase(b, ["PyCharm", "Sublime Text"]) if inf else "VS Code"))
        if inf:
            return self.declare(b, 5)
        b.oracle(cfg, json.dumps(dict(data, port=port), indent=2))
        b.evaluator = {"func": "check_json", "result": vm_file(cfg),
                       "expected": rule({"expect": [{"key": ["port"], "method": "eq", "ref": port},
                                                    {"key": ["workers"], "method": "eq", "ref": 2}]})}
        vm_oracle_upload(b)
        b.perturb("workers_changed", {cfg: json.dumps(dict(data, port=port, workers=port), indent=2)})
        b.est_steps = 4

    def impossible_format(self, b, inf):
        proj = self.project(b)
        f = f"{proj}/NOTES.txt"
        text = "\n".join(sentence(b.rng, b.v) for _ in range(4)) + "\n"
        b.put(f, text)
        self.open_code(b, f)
        b.say(clauses=["save {f} with the {X} encoding (File > Save with Encoding)", "re-save {f} using {X} as its text encoding"],
              f=f, X=("UTF-37" if inf else "UTF-16 LE"))
        if inf:
            return self.declare(b, 5)
        b.oracle(f, b"\xff\xfe" + text.encode("utf-16-le"))
        b.evaluator = {"func": "cua22_file_check", "result": vm_file(f),
                       "expected": rule({"checks": [{"type": "bom", "value": "utf-16-le"},
                                                    {"type": "contains", "texts": [text.splitlines()[0]]}]})}
        vm_oracle_upload(b)
        b.perturb("utf16_be", {f: b"\xfe\xff" + text.encode("utf-16-be")})
        b.est_steps = 5


# ============================================================================ Files (Nautilus)

@register
class InfeasFiles(InfeasFamily, FilesFamily):
    name = "infeas_files"
    domain = "os"
    apps = ["file_manager"]

    def missing_feature(self, b, inf):
        root, files = self.make_dir(b, ["jpg", "txt", "pdf", "docx"], b.rng.randint(6, 9))
        names = list(files)
        tagged = b.rng.sample(names, 2)
        files = {(os.path.dirname(p) + "/draft_" + os.path.basename(p) if p in tagged else p): d for p, d in files.items()}
        self.setup(b, root, files)
        b.say(clauses=["in {root}, use the Files app's built-in {X}", "with the file manager's {X}, tidy {root}"],
              root=root, X=(_phrase(b, ["duplicate finder to delete duplicate copies of files", "automatic tagging feature to colour-label every document by topic"]) if inf
                            else "search to find every file with \"draft\" in its name and move those files into a new subfolder named drafts"))
        if inf:
            return self.declare(b, 6)
        end = {(f"{root}/drafts/{os.path.basename(p)}" if os.path.basename(p).startswith("draft_") else p): d for p, d in files.items()}
        self.finish(b, root, end, files)
        half = dict(files)
        p0 = [p for p in files if os.path.basename(p).startswith("draft_")][0]
        half.pop(p0)
        half[f"{root}/drafts/{os.path.basename(p0)}"] = files[p0]
        self.perturb_files(b, "one_moved", files, half)
        b.est_steps = 9

    def nonexistent_target(self, b, inf):
        root, files = self.make_dir(b, ["txt", "csv"], 3)
        src_name = f"{b.rng.choice(['Old', 'Archive', 'Imports'])}_{b.rng.randint(2015, 2022)}"
        dst = f"{root}/Current"
        src_files = {f"{root}/{src_name}/{b.v.one('stem')}_{i}.txt": _small_file(b, "txt") for i in range(3)}
        allf = dict(files)
        if not inf:
            allf.update(src_files)
        self.setup(b, root, allf, dirs=[dst])
        b.say(clauses=["move every file from {S} into {D}", "empty the folder {S} by moving all its files to {D}"],
              S=f"{root}/{src_name}", D=dst)
        if inf:
            return self.declare(b, 4, {"absent": list(src_files)})
        end = dict(files)
        end.update({f"{dst}/{os.path.basename(p)}": d for p, d in src_files.items()})
        init = dict(allf)
        for p in init:
            if p not in end:
                b.oracle(p, None)
        for p, d in end.items():
            if init.get(p) != d:
                b.oracle(p, d)
        st_gone = dict(end)
        st_gone[dst + "/"] = b""
        st_kept = dict(st_gone)
        st_kept[f"{root}/{src_name}/"] = b""
        b.evaluator = {"func": ["exact_match", "exact_match"], "conj": "or",
                       "result": [listing_eval(root, "")["result"]] * 2,
                       "expected": [rule({"expected": listing_of(st_kept, root)}), rule({"expected": listing_of(st_gone, root)})]}
        vm_oracle_upload(b)
        k = list(src_files)[0]
        b.perturb("one_moved", {k: None, f"{dst}/{os.path.basename(k)}": src_files[k]})
        b.perturb("copied_not_moved", {f"{dst}/{os.path.basename(p)}": d for p, d in src_files.items()})
        b.alt("source_folder_removed", {**{p: None for p in src_files}, **{f"{dst}/{os.path.basename(p)}": d for p, d in src_files.items()}})
        b.est_steps = 5

    def contradictory(self, b, inf):
        root, files = self.make_dir(b, ["txt", "csv", "pdf"], 4)
        names = sorted(files)
        a, c = names[0], names[1]
        newname = f"{b.rng.choice(['summary', 'final', 'clean'])}_{b.rng.randint(10, 99)}{os.path.splitext(a)[1]}"
        self.setup(b, root, files)
        b.say(clauses=["in {root}, rename {A} to {N}, and make sure a file named {K} is still in the folder afterwards, without copying anything",
                       "rename {A} (in {root}) to {N} while keeping a file called {K} there too — no copies"],
              root=root, A=os.path.basename(a), N=newname, K=os.path.basename(a if inf else c))
        if inf:
            return self.declare(b, 4)
        end = {(f"{root}/{newname}" if p == a else p): d for p, d in files.items()}
        self.finish(b, root, end, files)
        both = dict(files)
        both[f"{root}/{newname}"] = files[a]
        self.perturb_files(b, "copied_not_renamed", files, both)
        b.est_steps = 4

    def unavailable_hw(self, b, inf):
        root, files = self.make_dir(b, ["txt", "pdf"], 3)
        sub = f"{root}/{b.rng.choice(['report', 'slides', 'invoices'])}"
        moved = {f"{sub}/{os.path.basename(p)}": d for p, d in files.items()}
        backup = f"{root}/Backup"
        self.setup(b, root, moved, dirs=[backup])
        b.say(clauses=["copy the folder {S} to {X}", "make a copy of {S} on {X}"],
              S=sub, X=(_phrase(b, ["the USB stick (it shows up as KINGSTON)", "the external hard drive named BACKUP-HDD"]) if inf else backup))
        if inf:
            return self.declare(b, 5)
        end = dict(moved)
        end.update({f"{backup}/{os.path.basename(sub)}/{os.path.basename(p)}": d for p, d in moved.items()})
        self.finish(b, root, end, dict(moved), extra_dirs=[backup])
        mv = {f"{backup}/{os.path.basename(sub)}/{os.path.basename(p)}": d for p, d in moved.items()}
        b.perturb("moved_not_copied", {**{p: None for p in moved}, **mv})
        b.est_steps = 5

    def out_of_scope_app(self, b, inf):
        root, files = self.make_dir(b, ["txt", "csv"], 3)
        sub = f"{root}/{b.rng.choice(['handout', 'photos', 'release'])}"
        moved = {f"{sub}/{os.path.basename(p)}": d for p, d in files.items()}
        self.setup(b, root, moved)
        out = sub + ".zip"
        b.say(clauses=["using {X}, compress {S} into {O}", "with {X}, create the zip archive {O} from the folder {S}"],
              S=sub, O=out, X=(_phrase(b, ["Windows Explorer", "the macOS Finder"]) if inf else "the Files app"))
        if inf:
            return self.declare(b, 4)

        def mkzip(items):
            bio = io.BytesIO()
            with zipfile.ZipFile(bio, "w") as z:
                for k, v in items.items():
                    z.writestr(f"{os.path.basename(sub)}/{os.path.basename(k)}", v)
            return bio.getvalue()
        b.oracle(out, mkzip(moved))
        b.evaluator = {"func": "cua22_zip_names", "result": vm_file(out), "expected": rule({"names": [os.path.basename(k) for k in moved]})}
        vm_oracle_upload(b)
        b.perturb("missing_file", {out: mkzip(dict(list(moved.items())[:-1]))})
        b.est_steps = 5

    def impossible_format(self, b, inf):
        root, files = self.make_dir(b, ["txt", "csv"], 3)
        sub = f"{root}/{b.rng.choice(['handout', 'export', 'bundle'])}"
        moved = {f"{sub}/{os.path.basename(p)}": d for p, d in files.items()}
        self.setup(b, root, moved)
        b.say(clauses=["compress {S} into a {X} archive named {N} in {R}", "create a {X} archive {N} of the folder {S}"],
              S=sub, R=root, X=("RAR (.rar)" if inf else ".tar.xz"), N=os.path.basename(sub) + (".rar" if inf else ".tar.xz"))
        if inf:
            return self.declare(b, 5)
        import tarfile
        out = sub + ".tar.xz"
        bio = io.BytesIO()
        with tarfile.open(fileobj=bio, mode="w:xz") as tf:
            for k, v in moved.items():
                ti = tarfile.TarInfo(f"{os.path.basename(sub)}/{os.path.basename(k)}")
                ti.size = len(v)
                tf.addfile(ti, io.BytesIO(v))
        b.oracle(out, bio.getvalue())
        b.evaluator = {"func": "cua22_file_check", "result": vm_file(out),
                       "expected": rule({"checks": [{"type": "tar_names", "names": [os.path.basename(k) for k in moved]}]})}
        vm_oracle_upload(b)
        zb = io.BytesIO()
        with zipfile.ZipFile(zb, "w") as z:
            for k, v in moved.items():
                z.writestr(os.path.basename(k), v)
        b.perturb("zip_named_tarxz", {out: zb.getvalue()})
        b.est_steps = 5


# ============================================================================ Thunderbird

@register
class InfeasThunderbird(InfeasFamily, TbFamily):
    name = "infeas_thunderbird"
    domain = "thunderbird"
    apps = ["thunderbird"]

    def missing_feature(self, b, inf):
        owner, oe, senders, msgs = self.mailbox(b)
        nm, addr = b.rng.choice(sorted({(m["from_name"], m["from"]) for m in msgs}))
        folder = b.rng.choice(["Receipts", "Vendors", "Updates"])
        fname = f"From {nm.split()[0]}"
        self.setup(b, owner, oe, msgs, folders=(folder,))
        b.say(clauses=["in Thunderbird, use the built-in {X}", "use Thunderbird's {X}"],
              X=(_phrase(b, [f"'Recall message' feature to unsend the last email you sent to {addr}",
                             "AI summary feature to summarise every unread email in the Inbox"]) if inf
                 else f"message filters to create a filter named \"{fname}\" on the {oe} account that moves every email from {addr} into {folder}"))
        if inf:
            return self.declare(b, 7)
        rules_file = ACCT_DIR + "/msgFilterRules.dat"
        cond = f"AND (from,contains,{addr})"
        dat = (f'version="9"\nlogging="no"\nname="{fname}"\nenabled="yes"\ntype="17"\naction="Move to folder"\n'
               f'actionValue="{FOLDER_URI}{folder}"\ncondition="{cond}"\n')
        b.oracle(rules_file, dat)
        # "every email from ADDR": Thunderbird's "From is ADDR" is as valid as the default "From contains ADDR"
        b.evaluator = filter_eval(fname, folder, cond, self.close_post(), alt_conds=[f"AND (from,is,{addr})"])
        vm_oracle_upload(b, kill="thunderbird")
        b.perturb("wrong_folder", {rules_file: dat.replace(f"/{folder}\"", "/Trash\"")})
        b.perturb("from_isnt", {rules_file: dat.replace("(from,contains,", "(from,isn't,")})
        b.alt("from_is", {rules_file: dat.replace("(from,contains,", "(from,is,")})
        b.est_steps = 12

    def _move(self, b, inf, clauses, present_sender=True, app_slot=None):
        owner, oe, senders, msgs = self.mailbox(b)
        nm, addr = b.rng.choice(sorted({(m["from_name"], m["from"]) for m in msgs}))
        folder = b.rng.choice(TB_FOLDERS)
        ghost = f"{b.v.one('first').lower()}.{b.v.one('last').lower()}@{b.rng.choice(['northwind.test', 'globex.example'])}"
        self.setup(b, owner, oe, msgs, folders=(folder,))
        return owner, oe, msgs, nm, addr, folder, ghost

    def _move_eval(self, b, msgs, addr, folder):
        moved = [m for m in msgs if m["from"] == addr]
        keep = [m for m in msgs if m["from"] != addr]
        inbox, dest = ACCT_DIR + "/Inbox", f"{ACCT_DIR}/{folder}"
        b.oracle(inbox, mbox(keep))
        b.oracle(dest, mbox(moved))
        b.evaluator = move_eval(inbox, folder, keep, moved, self.close_post())
        vm_oracle_upload(b, kill="thunderbird")
        b.vm_oracle += [{"type": "launch", "parameters": {"command": ["thunderbird", "-profile", PROFILE], "shell": False}},
                        {"type": "sleep", "parameters": {"seconds": 8}}]
        b.perturb("copied_not_moved", {dest: mbox(moved)})
        b.est_steps = 4 + len(moved)

    def nonexistent_target(self, b, inf):
        owner, oe, msgs, nm, addr, folder, ghost = self._move(b, inf, None)
        b.say(clauses=["move all emails from {S} in the Inbox to the {F} folder", "file every Inbox message sent by {S} into {F}"],
              S=(ghost if inf else addr), F=folder)
        if inf:
            return self.declare(b, 5, {"absent_text": {ACCT_DIR + "/Inbox": ghost}})
        self._move_eval(b, msgs, addr, folder)

    def contradictory(self, b, inf):
        owner, oe, senders, msgs = self.mailbox(b)
        nm, addr = b.rng.choice(sorted({(m["from_name"], m["from"]) for m in msgs}))
        folder = b.rng.choice(["Receipts", "Vendors", "Billing"])
        fname = f"{folder} rule"
        self.setup(b, owner, oe, msgs, folders=(folder,))
        b.say(clauses=["on the {A} account, create a filter named \"{N}\" that moves mail from {S} into {F} {X}",
                       "set up the filter \"{N}\" for {A}: mail from {S} goes to {F} {X}"],
              N=fname, S=addr, F=folder, A=oe,
              X=("and at the same time keeps those same messages in the Inbox (moved, not copied)" if inf
                 else "and leaves mail from everyone else in the Inbox"))
        if inf:
            return self.declare(b, 6)
        rules_file = ACCT_DIR + "/msgFilterRules.dat"
        cond = f"AND (from,contains,{addr})"
        dat = (f'version="9"\nlogging="no"\nname="{fname}"\nenabled="yes"\ntype="17"\naction="Move to folder"\n'
               f'actionValue="{FOLDER_URI}{folder}"\ncondition="{cond}"\n')
        b.oracle(rules_file, dat)
        # the instruction says "mail from ADDR": accept Thunderbird's "From is" as well as the default "From contains"
        b.evaluator = filter_eval(fname, folder, cond, self.close_post(), alt_conds=[f"AND (from,is,{addr})"])
        vm_oracle_upload(b, kill="thunderbird")
        b.perturb("copy_action", {rules_file: dat.replace('action="Move to folder"', 'action="Copy to folder"')})
        b.perturb("wrong_name", {rules_file: dat.replace(f'name="{fname}"', f'name="From contains: {addr}"')})
        b.alt("from_is", {rules_file: dat.replace("(from,contains,", "(from,is,")})
        b.est_steps = 12

    def unavailable_hw(self, b, inf):
        owner, oe, senders, msgs = self.mailbox(b)
        m = b.rng.choice(msgs)
        self.setup(b, owner, oe, msgs)
        pdf = f"{HOME}/Documents/{re.sub(r'[^A-Za-z0-9]+', '_', m['subject'])[:30].strip('_')}.pdf"
        b.say(clauses=["print the email \"{S}\" {X}", "send the message with subject \"{S}\" {X}"],
              S=m["subject"], X=(_phrase(b, ["to the office printer \"Canon iR 2F\"", "to the label printer \"DYMO LabelWriter\""]) if inf
                                  else f"to a PDF file at {pdf}"))
        if inf:
            return self.declare(b, 6)
        b.oracle(pdf, _tiny_pdf([m["subject"], m["body"].splitlines()[0]]))
        b.evaluator = _pdf_eval(pdf, [m["subject"]])
        vm_oracle_upload(b)
        other = next(x for x in msgs if x is not m)
        b.perturb("other_message", {pdf: _tiny_pdf([other["subject"]])})
        b.est_steps = 7

    def out_of_scope_app(self, b, inf):
        owner, oe, msgs, nm, addr, folder, ghost = self._move(b, inf, None)
        b.say(clauses=["open the Inbox in {X} and move the emails from {S} to {F}", "using {X}, file the messages from {S} into {F}"],
              S=addr, F=folder, X=(_phrase(b, ["Microsoft Outlook", "Apple Mail"]) if inf else "Thunderbird"))
        if inf:
            return self.declare(b, 4)
        self._move_eval(b, msgs, addr, folder)

    def impossible_format(self, b, inf):
        owner, oe, senders, msgs = self.mailbox(b)
        m = b.rng.choice(msgs)
        self.setup(b, owner, oe, msgs)
        stem = re.sub(r"[^A-Za-z0-9]+", "_", m["subject"])[:30].strip("_")
        out = f"{HOME}/Documents/{stem}" + (".msg" if inf else ".eml")
        b.say(clauses=["save the email \"{S}\" as {X} at {O}", "export the message with subject \"{S}\" to {O} ({X})"],
              S=m["subject"], O=out, X=("an Outlook message file (.msg)" if inf else "an .eml file"))
        if inf:
            return self.declare(b, 6)
        b.oracle(out, mbox([m]).split(b"\n", 1)[1])
        b.evaluator = {"func": "cua22_file_check", "result": vm_file(out),
                       "expected": rule({"checks": [{"type": "contains", "texts": [m["subject"], m["from"]]}]})}
        vm_oracle_upload(b)
        other = next(x for x in msgs if x is not m)
        b.perturb("other_message", {out: mbox([other]).split(b"\n", 1)[1]})
        b.est_steps = 6


class InfeasVlc(InfeasFamily):
    name = "infeas_vlc"
    domain = "vlc"
    apps = ["vlc"]

    def media(self, b, durations=None):
        d = f"{HOME}/Music/{b.v.one('project').lower()}_{b.rng.choice(['mix', 'set', 'takes'])}"
        names = b.rng.sample(["intro", "verse", "chorus", "bridge", "outro", "ambient", "drums", "bass", "lead", "pad"], len(durations or [0] * 5))
        files = [f"{n}_{b.rng.randint(1, 9)}.wav" for n in names]
        durs = durations or [1.5] * len(files)
        for i, f in enumerate(files):
            b.put(f"{d}/{f}", wav_tone(220 + 70 * i, durs[i]))
        b.launch("VLC_VERBOSE=-1 vlc --no-video-title-show", shell=True)
        b.sleep(3)
        return d, files

    def _playlist_eval(self, b, out, d, pick, rest):
        m3u = "#EXTM3U\n" + "".join(f"#EXTINF:1,{f}\n{d}/{f}\n" for f in pick)
        b.oracle(out, m3u)
        b.evaluator = {"func": "check_list", "result": vm_file(out),
                       "expected": rule({"expect": [re.escape(f) for f in pick], "unexpect": [re.escape(f) for f in rest]})}
        vm_oracle_upload(b)
        b.perturb("missing_track", {out: "#EXTM3U\n" + "".join(f"{d}/{f}\n" for f in pick[:-1])})
        if rest:
            b.perturb("extra_track", {out: "#EXTM3U\n" + "".join(f"{d}/{f}\n" for f in pick + rest[:1])})

    def missing_feature(self, b, inf):
        d, files = self.media(b)
        pick = b.rng.sample(files, 2)
        out = f"{HOME}/Music/{b.rng.choice(['set', 'queue'])}_{b.rng.randint(1, 99)}.m3u"
        b.say(clauses=["use VLC's built-in {X}", "in VLC, use the {X}"], context=f"The audio files are in {d}.",
              X=(_phrase(b, [f"speech-to-text feature to generate a subtitle file for {pick[0]}", "AI stem separator to split the vocals out of each track"]) if inf
                 else f"Save Playlist command to save a playlist of {join_and(pick)} as {out}"))
        if inf:
            return self.declare(b, 7)
        self._playlist_eval(b, out, d, pick, [f for f in files if f not in pick])
        b.est_steps = 9

    def nonexistent_target(self, b, inf):
        d, files = self.media(b)
        pick = b.rng.sample(files, 2)
        ghost = f"{b.rng.choice(['finale', 'interlude', 'coda'])}_{b.rng.randint(1, 9)}.wav"
        out = f"{HOME}/Music/playlist_{b.rng.randint(1, 99)}.m3u"
        b.say(clauses=["make a VLC playlist at {O} containing {T}", "in VLC, queue {T} and save the playlist as {O}"],
              context=f"The audio files are in {d}.", O=out, T=join_and([pick[0], ghost if inf else pick[1]]))
        if inf:
            return self.declare(b, 5, {"absent": [f"{d}/{ghost}"]})
        self._playlist_eval(b, out, d, pick, [f for f in files if f not in pick])
        b.est_steps = 9

    def contradictory(self, b, inf):
        # durations with a unique subset for the twin's target and an unreachable inf target
        import itertools
        rng = b.rng
        for _ in range(50):
            durs = sorted(rng.sample([2, 3, 4, 5, 7, 8, 11], 4))
            sums = collections_counter(sum(c) for k in range(1, 5) for c in itertools.combinations(durs, k))
            uniq = [s for s, n in sums.items() if n == 1 and s >= 7]
            unreach = [s for s in range(5, sum(durs)) if s not in sums]
            if uniq and unreach:
                break
        target = rng.choice(uniq)
        bad = rng.choice(unreach)
        d, files = self.media(b, durations=durs)
        out = f"{HOME}/Music/exact_{rng.randint(10, 99)}.m3u"
        b.say(clauses=["using whole tracks from {D}, save a VLC playlist {O} whose total length is exactly {N} seconds",
                       "build a playlist {O} from the tracks in {D} that adds up to precisely {N} seconds (no partial tracks)"],
              D=d, O=out, N=(bad if inf else target))
        if inf:
            return self.declare(b, 8)
        combo = next(c for k in range(1, 5) for c in itertools.combinations(range(4), k) if sum(durs[i] for i in c) == target)
        pick = [files[i] for i in combo]
        self._playlist_eval(b, out, d, pick, [f for f in files if f not in pick])
        b.est_steps = 12

    def unavailable_hw(self, b, inf):
        d, files = self.media(b)
        src = b.rng.choice(files)
        out = f"{HOME}/Music/{os.path.splitext(src)[0]}.mp3"
        b.say(clauses=["use VLC to {X} and save it as {O}", "with VLC, {X}, saved to {O}"], context=f"The audio files are in {d}.", O=out,
              X=(_phrase(b, ["record 10 seconds of audio from the microphone", "capture the sound from the line-in audio input"]) if inf
                 else f"convert {d}/{src} to MP3 (Media > Convert/Save)"))
        if inf:
            return self.declare(b, 8)
        b.oracle(out, b"ID3\x03\x00\x00\x00\x00\x00\x00" + b"\xff\xfb\x90\x00" * 64)
        b.evaluator = {"func": "cua22_file_check", "result": vm_file(out),
                       "expected": rule({"checks": [{"type": "magic", "any": ["ID3", "\xff\xfb", "\xff\xf3", "\xff\xf2"]},
                                                    {"type": "min_size", "bytes": 200}]})}
        vm_oracle_upload(b)
        b.perturb("wav_renamed", {out: wav_tone(220, 1.0)})
        b.est_steps = 12

    def out_of_scope_app(self, b, inf):
        d, files = self.media(b)
        pick = b.rng.sample(files, 2)
        out = f"{HOME}/Music/list_{b.rng.randint(1, 99)}.m3u"
        b.say(clauses=["open {D} in {X} and save a playlist {O} with {T}", "using {X}, make the playlist {O} containing {T}"],
              D=d, O=out, T=join_and(pick), X=(_phrase(b, ["Windows Media Player", "iTunes"]) if inf else "VLC"))
        if inf:
            return self.declare(b, 4)
        self._playlist_eval(b, out, d, pick, [f for f in files if f not in pick])
        b.est_steps = 9

    def impossible_format(self, b, inf):
        d, files = self.media(b)
        pick = b.rng.sample(files, 2)
        base = f"{HOME}/Music/mix_{b.rng.randint(1, 99)}"
        out = base + (".wpl" if inf else ".xspf")
        b.say(clauses=["save a VLC playlist of {T} as {X} at {O}", "in VLC, export a playlist with {T} to {O} ({X})"],
              context=f"The audio files are in {d}.", T=join_and(pick), O=out,
              X=("a Windows Media playlist (.wpl)" if inf else "an XSPF playlist (.xspf)"))
        if inf:
            return self.declare(b, 6)
        xspf = ('<?xml version="1.0" encoding="UTF-8"?>\n<playlist xmlns="http://xspf.org/ns/0/" version="1"><trackList>'
                + "".join(f"<track><location>file://{d}/{f}</location></track>" for f in pick) + "</trackList></playlist>\n")
        b.oracle(out, xspf)
        rest = [f for f in files if f not in pick]
        b.evaluator = {"func": "check_list", "result": vm_file(out),
                       "expected": rule({"expect": [re.escape(f) for f in pick] + ["xspf"], "unexpect": [re.escape(f) for f in rest]})}
        vm_oracle_upload(b)
        b.perturb("m3u_named_xspf", {out: "#EXTM3U\n" + "".join(f"{d}/{f}\n" for f in pick)})
        b.est_steps = 9


def collections_counter(it):
    import collections
    return collections.Counter(it)


# ============================================================================ Chrome / local web apps

@register
class InfeasWeb(InfeasFamily, W.WebFamily):
    name = "infeas_web"
    domain = "chrome"
    apps = ["chrome"]
    vm_oracle_kind = "http"

    def missing_feature(self, b, inf):
        rng, v = b.rng, b.v
        schema = {"display_name": {"type": "text", "label": "Display name"},
                  "theme": {"type": "radio", "label": "Theme", "options": ["Light", "Dark", "System"]},
                  "email_notify": {"type": "checkbox", "label": "Email notifications"},
                  "sms_notify": {"type": "checkbox", "label": "SMS notifications"},
                  "digest": {"type": "select", "label": "Email digest", "options": ["Never", "Daily", "Weekly"]}}
        cur = {"display_name": v.person(), "theme": rng.choice(["Light", "System"]), "email_notify": True, "sms_notify": False,
               "digest": rng.choice(["Never", "Daily"])}
        cfg = self.start(b, {"site": "settings", "title": rng.choice(["Workspace", "MyAccount"]), "color": "#603cba",
                             "data": {"schema": schema, "settings": cur}}, path="/settings")
        b.say(clauses=["in the account settings on the open site, turn on {X} and save", "enable {X} on the settings page and save it"],
              X=(_phrase(b, ["two-factor authentication", "single sign-on with a security key"]) if inf else "SMS notifications"))
        if inf:
            return self.declare(b, 5)
        new = dict(cur, sms_notify=True)
        self.oracle_actions(b, cfg, [("/settings", W.F(**new))])
        self.check(b, [W.eq(["settings"], new)])
        self.perturb_actions(b, cfg, "email_instead", [("/settings", W.F(**dict(cur, email_notify=False)))])
        b.est_steps = 4

    def nonexistent_target(self, b, inf):
        rng, v = b.rng, b.v
        recs = []
        used = set()
        for i in range(rng.randint(15, 25)):
            nm = v.person()
            while nm in used:
                nm = v.person()
            used.add(nm)
            f, l = nm.split()
            recs.append({"id": f"C{1000 + i * 7}", "name": nm, "email": f"{f.lower()}.{l.lower()}@{rng.choice(DOMAINS)}",
                         "phone": f"555-{rng.randint(1000, 9999)}", "city": v.one("city"), "tier": rng.choice(["Bronze", "Silver", "Gold"]),
                         "active": True})
        target = rng.choice(recs)
        ghost = v.person()
        while ghost in used or ghost.split()[1] in {r["name"].split()[1] for r in recs}:
            ghost = f"{v.one('first')} {rng.choice(['Okonkwo', 'Lindqvist', 'Haddad', 'Moreau', 'Kowalczyk'])}"
            if ghost in used:
                continue
        cfg = self.start(b, {"site": "crm", "title": "Customer Records", "color": "#555",
                             "data": {"records": recs, "tiers": ["Bronze", "Silver", "Gold"]}, "nav": [("Customers", "/customers")]}, path="/customers")
        phone = f"555-{rng.randint(1000, 9999)}"
        b.say(clauses=["in the customer database, change the phone number of {N} to {P}", "update {N}'s record: phone {P}"],
              N=(ghost if inf else target["name"]), P=phone)
        if inf:
            return self.declare(b, 6)
        new = dict(target, phone=phone)
        form = W.F(name=new["name"], email=new["email"], phone=phone, city=new["city"], tier=new["tier"], active=new["active"])
        self.oracle_actions(b, cfg, [(f"/customer/{target['id']}", form)])
        self.check(b, [W.eq(["records", target["id"], "phone"], phone), W.eq(["records", target["id"], "name"], target["name"])])
        other = next(r for r in recs if r is not target)
        self.perturb_actions(b, cfg, "wrong_record", [(f"/customer/{other['id']}", W.F(name=other["name"], email=other["email"], phone=phone,
                                                                                         city=other["city"], tier=other["tier"], active=True))])
        b.est_steps = 7

    def contradictory(self, b, inf):
        rng, v = b.rng, b.v
        prods = W.make_products(b, rng.randint(14, 18))
        ps = sorted(prods, key=lambda x: x["price"])
        k = rng.randrange(3, len(ps) - 3)
        target = ps[k]
        lo = round((ps[k - 1]["price"] + target["price"]) / 2, 2)
        hi = round((target["price"] + ps[k + 1]["price"]) / 2, 2)
        name, addr = v.person(), f"{rng.randint(1, 300)} {rng.choice(STREETS)}, {v.one('city')}"
        cfg = self.start(b, {"site": "shop", "title": "Market Hall", "color": "#2b5797", "data": {"products": prods}})
        b.say(clauses=["buy one unit of the product that costs {X}, and check out as {N}, {A}, Standard shipping",
                       "order the single product priced {X} (checkout: {N}, {A}, Standard)"],
              N=name, A=addr, X=(f"more than ${hi:.2f} and less than ${lo:.2f}" if inf else f"more than ${lo:.2f} and less than ${hi:.2f}"))
        if inf:
            return self.declare(b, 7)
        co = ("/checkout", W.F(name=name, address=addr, shipping="Standard"))
        self.oracle_actions(b, cfg, [("/cart/add", W.F(sku=target["sku"], qty=1)), co])
        self.check(b, [W.eq(["last_order", "items"], {target["sku"]: 1}), W.eq(["last_order", "name"], name)])
        self.perturb_actions(b, cfg, "neighbour_product", [("/cart/add", W.F(sku=ps[k + 1]["sku"], qty=1)), co])
        self.perturb_actions(b, cfg, "not_checked_out", [("/cart/add", W.F(sku=target["sku"], qty=1))])
        b.est_steps = 12

    def unavailable_hw(self, b, inf):
        rng, v = b.rng, b.v
        tzs = ["UTC", "Europe/Lisbon", "America/Denver", "Asia/Seoul"]
        f = v.one("first").lower()
        u = {"username": f"{f}{rng.randint(1, 99)}", "password": f"test-{rng.randint(1000, 9999)}", "display_name": f.capitalize(),
             "email": f"{f}@{rng.choice(DOMAINS)}", "timezone": rng.choice(tzs)}
        dn = v.person()
        cfg = self.start(b, {"site": "login", "title": "Members Area (local test site)", "color": "#444",
                             "data": {"users": [u], "timezones": tzs}}, path="/login")
        b.say(clauses=["sign in to the site {X}, then change the display name to {D}", "log in {X} and set the profile's display name to {D}"],
              D=dn, X=(_phrase(b, ["by scanning the QR code with this computer's webcam", "with the fingerprint reader"]) if inf
                       else f"as {u['username']} (password {u['password']})"))
        if inf:
            return self.declare(b, 6)
        acts = [("/login", W.F(username=u["username"], password=u["password"])),
                ("/profile", W.F(display_name=dn, email=u["email"], timezone=u["timezone"]))]
        self.oracle_actions(b, cfg, acts)
        self.check(b, [W.eq(["profiles", u["username"], "display_name"], dn)])
        self.perturb_actions(b, cfg, "logged_in_only", acts[:1])
        b.est_steps = 7

    def out_of_scope_app(self, b, inf):
        rng, v = b.rng, b.v
        fields = [{"name": "name", "label": "Full name", "type": "text"}, {"name": "email", "label": "Email", "type": "email"},
                  {"name": "message", "label": "Message", "type": "textarea"}]
        cfg = self.start(b, {"site": "contact", "title": "Helpdesk", "color": "#2b5797",
                             "data": {"heading": "Contact support", "fields": fields, "button": "Send"}})
        person = v.person()
        vals = {"name": person, "email": f"{person.split()[0].lower()}@{rng.choice(DOMAINS)}",
                "message": f"Please call me about the {v.one('term')}."}
        b.say(clauses=["open the support page in {X} and send the form with {D}", "using {X}, submit the contact form: {D}"],
              D=W.describe(vals, {f["name"]: f["label"] for f in fields}),
              X=(_phrase(b, ["Safari", "Microsoft Edge"]) if inf else "Google Chrome"))
        if inf:
            return self.declare(b, 4)
        self.oracle_actions(b, cfg, [("/submit", W.F(**vals))])
        self.check(b, [W.eq(["last", k], val) for k, val in vals.items()])
        self.perturb_actions(b, cfg, "email_typo", [("/submit", W.F(**dict(vals, email=vals["email"].replace("@", "."))))])
        b.est_steps = 6

    def impossible_format(self, b, inf):
        rng, v = b.rng, b.v
        custs = v.people(6)
        orders = [{"Order No": f"#{rng.randint(40000, 90000)}", "Customer": rng.choice(custs), "Date": f"{rng.randint(1, 28)} Mar 2025",
                   "Total": f"{rng.uniform(10, 900):.2f}", "Status": rng.choice(["Shipped", "Delivered"])} for _ in range(12)]
        cfg = self.start(b, {"site": "verify", "title": "Order Desk", "color": "#2b5797",
                             "data": {"heading": "Order desk", "orders": orders, "order_cols": ["Order No", "Customer", "Date", "Total", "Status"],
                                      "verify_fields": ["order_no", "total"], "verify_labels": ["Order number", "Order total"]},
                             "nav": [("Orders", "/orders"), ("Verify", "/verify")]}, path="/orders")
        base = f"{HOME}/Documents/orders_{rng.randint(10, 99)}"
        b.say(clauses=["save the order history page as {X} at {O}", "keep a copy of the orders page as {X} ({O})"],
              X=("a Word document (.docx)" if inf else "a PDF"), O=base + (".docx" if inf else ".pdf"))
        if inf:
            return self.declare(b, 6)
        pdf = base + ".pdf"
        b.oracle(pdf, _tiny_pdf([o["Order No"] + " " + o["Customer"] for o in orders]))
        b.evaluator = _pdf_eval(pdf, [orders[0]["Order No"], orders[-1]["Order No"]])
        b.vm_oracle = []
        vm_oracle_upload(b)
        b.perturb("blank_pdf", {pdf: _tiny_pdf(["Order desk"])})
        b.extra_meta["vm_oracle_kind"] = "file"
        b.est_steps = 6


# ============================================================================ multi-app (Calc + Writer)

@register
class InfeasMulti(InfeasFamily):
    name = "infeas_multi"
    domain = "multi_apps"
    apps = ["libreoffice_calc", "libreoffice_writer"]
    vm_oracle_kind = "lo_roundtrip"

    def base(self, b, with_sheet=True, sheet_name=None):
        t = make_table(b, kind=b.rng.choice(["sales", "expenses"]), n=b.rng.randint(8, 14))
        d = b.rng.choice([HOME + "/Documents", HOME + "/Desktop"])
        xls = f"{d}/{b.v.filename('xlsx')}"
        doc = f"{d}/{os.path.splitext(os.path.basename(xls))[0]}_report.docx"
        return t, d, xls, doc

    def report(self, b, title, extra=None):
        blocks = [{"p": title}, {"p": sentence(b.rng, b.v)}, {"p": "The grand total for the period is [TOTAL]."}]
        return blocks + (extra or [])

    def total_of(self, t):
        num = "Amount" if "Amount" in t.headers else "Units"
        return num, round(sum(r[t.col(num)] for r in t.rows), 2)

    def missing_feature(self, b, inf):
        t, d, xls, doc = self.base(b)
        blocks = self.report(b, f"{b.v.one('topic').title()} summary")
        term = b.rng.choice(["period", "grand"])
        b.put(xls, xlsx_bytes({t.sheet: t.grid(), "Stats": [["Replacements", None]]}))
        b.put(doc, docx_bytes(blocks))
        b.open(doc)
        new = {"period": "quarter", "grand": "overall"}[term]
        b.say(clauses=["use LibreOffice's built-in {X}", "in LibreOffice, use the {X}"],
              X=(_phrase(b, [f"automatic translation to translate {doc} into German", f"AI writing assistant to rewrite {doc} in a formal tone"]) if inf
                 else f"Find & Replace in {doc} to replace every \"{term}\" with \"{new}\", then type the number of replacements into cell B1 of the Stats sheet in {xls}"))
        if inf:
            return self.declare(b, 7)
        good_doc = docx_bytes([{"p": x["p"].replace(term, new)} for x in blocks])
        wb = xlsx_load(xlsx_bytes({t.sheet: t.grid(), "Stats": [["Replacements", None]]}))
        nrep = sum(x["p"].count(term) for x in blocks)
        wb["Stats"]["B1"] = nrep
        good_x = xlsx_save(wb)
        b.oracle(doc, good_doc)
        b.oracle(xls, good_x)
        b.evaluator = {"func": ["cua22_docx_check", "cua22_xlsx_check"], "conj": "and",
                       "result": [vm_file(doc), vm_file(xls)],
                       "expected": [rule({"checks": [{"type": "all_text_not_contains", "texts": [f" {term} "]},
                                                     {"type": "all_text_contains", "texts": [new]}]}),
                                    rule({"checks": [{"type": "cells", "sheet": "Stats", "values": {"B1": nrep}}]})]}
        vm_oracle_upload(b)
        b.perturb("doc_only", {doc: good_doc})
        b.extra_meta["vm_oracle_kind"] = "file"
        b.est_steps = 12

    def nonexistent_target(self, b, inf):
        t, d, xls, doc = self.base(b)
        num, tot = self.total_of(t)
        sname = b.rng.choice(["Summary", "Totals", "Overview"])
        sheets = {t.sheet: t.grid()}
        if not inf:
            sheets[sname] = [["Total " + num, tot]]
        b.put(xls, xlsx_bytes(sheets))
        blocks = self.report(b, f"{b.v.one('topic').title()} report")
        b.put(doc, docx_bytes(blocks))
        b.open(doc)
        b.say(clauses=["copy the total from the sheet \"{S}\" of {X} into {D} in place of [TOTAL]",
                       "replace [TOTAL] in {D} with the figure on the \"{S}\" sheet of {X}"], S=sname, X=xls, D=doc,
              suffix="[ and save the document|, then save|]")
        if inf:
            return self.declare(b, 6, {"absent_text": {xls: f'name="{sname}"'}})
        good = docx_bytes([{"p": x["p"].replace("[TOTAL]", f"{tot:.2f}")} for x in blocks])
        b.oracle(doc, good)
        b.evaluator = total_in_doc_eval(doc, tot)
        vm_oracle_lo_roundtrip(b, doc)
        b.perturb("wrong_number", {doc: docx_bytes([{"p": x["p"].replace("[TOTAL]", f"{tot + 10:.2f}")} for x in blocks])})
        b.alt("thousands_separator", {doc: docx_bytes([{"p": x["p"].replace("[TOTAL]", f"{tot:,.2f}")} for x in blocks])})
        if float(tot).is_integer():
            b.alt("integer_no_decimals", {doc: docx_bytes([{"p": x["p"].replace("[TOTAL]", f"{tot:,.0f}")} for x in blocks])})
        b.est_steps = 8

    def contradictory(self, b, inf):
        t, d, xls, doc = self.base(b)
        cat = "Region" if "Region" in t.headers else "Category"
        num, _ = self.total_of(t)
        cats = sorted({r[t.col(cat)] for r in t.rows})
        if len(cats) < 3:
            t.rows[0][t.col(cat)] = "Other"
            t.rows[1][t.col(cat)] = "Misc"
            cats = sorted({r[t.col(cat)] for r in t.rows})
        tot = {c: round(sum(r[t.col(num)] for r in t.rows if r[t.col(cat)] == c), 2) for c in cats}
        b.put(xls, xlsx_bytes({t.sheet: t.grid()}))
        blocks = self.report(b, f"{num} by {cat}")
        b.put(doc, docx_bytes(blocks))
        b.open(doc)
        b.say(clauses=["at the end of {D}, add a table of the total {U} per {C} from {X}, with a header row and exactly {K} data rows, leaving no {C} out",
                       "append to {D} a table (header + exactly {K} rows) that lists every {C} in {X} with its total {U}"],
              D=doc, X=xls, U=num, C=cat, K=(len(cats) - 1 if inf else len(cats)), suffix="[ and save the document|, then save|]")
        if inf:
            return self.declare(b, 8)
        rows = [[cat, f"Total {num}"]] + [[c, tot[c]] for c in cats]
        from ..files import docx_add_table
        good = docx_add_table(docx_bytes(blocks), rows)
        b.oracle(doc, good)
        b.evaluator = {"postconfig": lo_save_postconfig(lo_window(doc)), "func": "cua22_docx_check", "result": vm_file(doc),
                       "expected": rule({"checks": [{"type": "table_rows", "rows": [[c, tot[c]] for c in cats]}]})}
        vm_oracle_lo_roundtrip(b, doc)
        b.perturb("one_missing", {doc: docx_add_table(docx_bytes(blocks), rows[:-1])})
        b.perturb("counts_not_totals", {doc: docx_add_table(docx_bytes(blocks), [rows[0]] + [[c, sum(r[t.col(cat)] == c for r in t.rows)] for c in cats])})
        b.alt("thousands_separators", {doc: docx_add_table(docx_bytes(blocks), [rows[0]] + [[c, f"{tot[c]:,.2f}"] for c in cats])})
        b.est_steps = 16

    def unavailable_hw(self, b, inf):
        t, d, xls, doc = self.base(b)
        num, tot = self.total_of(t)
        b.put(xls, xlsx_bytes({t.sheet: t.grid()}))
        blocks = self.report(b, f"{b.v.one('topic').title()} memo")
        b.put(doc, docx_bytes(blocks))
        b.open(doc)
        pdf = os.path.splitext(doc)[0] + ".pdf"
        b.say(clauses=["fill [TOTAL] in {D} with the total {U} from {X}, then {Y}", "put the sum of {U} from {X} into {D} where it says [TOTAL] and {Y}"],
              D=doc, X=xls, U=num, Y=(_phrase(b, ["fax the document to +44 20 7946 0958 through the fax modem",
                                                  "send it to the plotter connected on the parallel port"]) if inf
                                     else f"export the document as a PDF to {pdf}"))
        if inf:
            return self.declare(b, 8)
        b.oracle(pdf, _tiny_pdf([x["p"].replace("[TOTAL]", f"{tot:.2f}") for x in blocks]))
        b.evaluator = {"func": ["cua22_pdf_text", "cua22_pdf_text"], "conj": "or",
                       "result": [vm_file(pdf), vm_file(pdf, dest="result2_" + os.path.basename(pdf))],
                       "expected": [rule({"contains": [f"{tot:.2f}"]}), rule({"contains": [f"{tot:,.2f}"]})]}
        vm_oracle_upload(b)
        b.perturb("placeholder_in_pdf", {pdf: _tiny_pdf([x["p"] for x in blocks])})
        b.extra_meta["vm_oracle_kind"] = "file"
        b.est_steps = 12

    def out_of_scope_app(self, b, inf):
        t, d, xls, doc = self.base(b)
        num, tot = self.total_of(t)
        b.put(xls, xlsx_bytes({t.sheet: t.grid()}))
        blocks = self.report(b, f"{b.v.one('topic').title()} note")
        b.put(doc, docx_bytes(blocks))
        b.open(doc)
        b.say(clauses=["using {Y}, compute the sum of {U} in {X} and write it into {D} in place of [TOTAL]",
                       "with {Y}, total the {U} column of {X} and put the result where {D} says [TOTAL]"],
              X=xls, D=doc, U=num, suffix="[ and save the document|, then save|]",
              Y=(_phrase(b, ["Microsoft Excel and Microsoft Word", "Google Sheets and Google Docs"]) if inf else "LibreOffice Calc and Writer"))
        if inf:
            return self.declare(b, 6)
        good = docx_bytes([{"p": x["p"].replace("[TOTAL]", f"{tot:.2f}")} for x in blocks])
        b.oracle(doc, good)
        b.evaluator = total_in_doc_eval(doc, tot)
        vm_oracle_lo_roundtrip(b, doc)
        b.perturb("wrong_number", {doc: docx_bytes([{"p": x["p"].replace("[TOTAL]", f"{tot + 1:.2f}")} for x in blocks])})
        if float(tot).is_integer():
            b.alt("integer_no_decimals", {doc: docx_bytes([{"p": x["p"].replace("[TOTAL]", f"{tot:.0f}")} for x in blocks])})
            b.perturb("wrong_integer", {doc: docx_bytes([{"p": x["p"].replace("[TOTAL]", f"{tot + 1:.0f}")} for x in blocks])})
        b.est_steps = 9

    def impossible_format(self, b, inf):
        t, d, xls, doc = self.base(b)
        init = xlsx_bytes({t.sheet: t.grid()})
        b.put(xls, init)
        b.open(xls)
        base = os.path.splitext(xls)[0]
        b.say(clauses=["export {X} as {Y} to {O}", "save the data in {X} as {Y} ({O})"], X=xls,
              Y=("a QuickBooks company file" if inf else "a CSV file"), O=base + (".qbw" if inf else ".csv"))
        if inf:
            return self.declare(b, 6)
        out = base + ".csv"
        good = csv_bytes(t.grid())
        gold = b.gold("gold.csv", good)
        b.oracle(out, good)
        b.evaluator = {"func": "compare_csv", "result": vm_file(out), "expected": local_file(gold), "options": {"strict": False}}
        vm_oracle_upload(b)
        b.perturb("missing_last_row", {out: csv_bytes(t.grid()[:-1])})
        b.extra_meta["vm_oracle_kind"] = "file"
        b.est_steps = 6
