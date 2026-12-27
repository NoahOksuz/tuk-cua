"""Generator v2: long-horizon compositions (15-40 estimated steps).

Each task chains 4-7 operations on one document, listed in the instruction in the order they
should be done. The oracle is the document after all operations; the checker is the AND of every
operation's own check, evaluated on the final file. Controls:
  * incomplete_<op>   the final state with one operation skipped (several per task) -> must fail
  * near misses       from the individual operations (wrong value, wrong range, ...)
  * alternatives      e.g. horizontal vs vertical bars when "a bar or column chart" was asked
"""
from __future__ import annotations

import copy
import os
from typing import Any, Callable, Dict, List

from ..core import (HOME, Builder, lo_save_postconfig, lo_window, register, rule, vm_file, vm_oracle_lo_roundtrip)
from ..datasets import make_table
from ..files import (cell, docx_add_table, docx_bytes, docx_format_term, docx_load, docx_save, docx_set_margins,
                     pptx_add_table, pptx_bytes, pptx_load, pptx_save, pptx_set_background, pptx_set_transition,
                     sentence, xlsx_add_chart, xlsx_add_condfmt, xlsx_add_list_validation, xlsx_bytes, xlsx_load,
                     xlsx_save)
from ..grammar import join_and, ordinal
from .calc import CalcFamily
from .office import ImpressFamily, WriterFamily, _ctx, _tiny_pdf


def numbered(steps: List[str]) -> str:
    return " ".join(f"({i + 1}) {s[0].upper() + s[1:]}." for i, s in enumerate(steps))


# ============================================================================ Calc pipeline

class CalcModel:
    def __init__(self, t):
        self.sheet = t.sheet
        self.headers = list(t.headers)
        self.kinds = list(t.kinds)
        self.rows = [list(r) for r in t.rows]
        self.total = None          # (label, {col_index: value})
        self.bold_header = False
        self.condfmt = None        # (col_letter, op, value)
        self.validation = None     # (col_letter, items)
        self.autofilter = False
        self.chart = None          # (data_col_index, cat_col_index)

    def grid(self):
        g = [list(self.headers)] + [list(r) for r in self.rows]
        if self.total:
            tr = [None] * len(self.headers)
            tr[0] = self.total[0]
            for ci, v in self.total[1].items():
                tr[ci] = v
            g.append(tr)
        return g

    def to_xlsx(self, alt_bar=False) -> bytes:
        def deco(wb):
            ws = wb[self.sheet]
            if self.bold_header:
                from openpyxl.styles import Font
                for c in range(1, len(self.headers) + 1):
                    ws.cell(1, c).font = Font(bold=True)
            n = len(self.rows) + 1
            if self.condfmt:
                L, op, v = self.condfmt
                xlsx_add_condfmt(wb, self.sheet, f"{L}2:{L}{n}", op, v)
            if self.validation:
                L, items = self.validation
                xlsx_add_list_validation(wb, self.sheet, f"{L}2:{L}{n}", items)
            if self.autofilter:
                ws.auto_filter.ref = f"A1:{cell(len(self.headers), n)}"
            if self.chart:
                dc, cc = self.chart
                xlsx_add_chart(wb, self.sheet, "bar", dc + 1, cc + 1, 2, n, anchor=cell(len(self.headers) + 2, 2),
                               bar_dir="bar" if alt_bar else "col")
        return xlsx_bytes({self.sheet: self.grid()}, mutate=deco)

    def checks(self) -> List[Dict[str, Any]]:
        g = self.grid()
        vals = {cell(j + 1, i + 1): v for i, r in enumerate(g) for j, v in enumerate(r)}
        n = len(self.rows) + 1
        out = [{"type": "sheets", "names": [self.sheet], "exact": True},
               {"type": "cells", "sheet": self.sheet, "values": vals}]
        # no stray rows below the table
        out[1]["values"].update({cell(j + 1, len(g) + 1): None for j in range(len(self.headers))})
        if self.bold_header:
            out.append({"type": "bold", "sheet": self.sheet, "cells": [cell(c, 1) for c in range(1, len(self.headers) + 1)]})
        if self.condfmt:
            L, op, v = self.condfmt
            out.append({"type": "condfmt", "sheet": self.sheet, "cells": [f"{L}2", f"{L}{n}"], "op": op, "value": v})
        if self.validation:
            L, items = self.validation
            out.append({"type": "validation", "sheet": self.sheet, "cells": [f"{L}2", f"{L}{n}"], "list": items})
        if self.autofilter:
            out.append({"type": "autofilter", "sheet": self.sheet})
        if self.chart:
            out.append({"type": "chart", "kinds": ["barChart", "bar3DChart"], "ref_cols": [cell(self.chart[0] + 1, 1)[:-1]]})
        return out


OPW = {"greaterThan": "greater than", "lessThan": "less than"}


@register
class LongCalcPipeline(CalcFamily):
    name = "long_calc_pipeline"
    generation = "v2"
    ext_metrics = True
    skills = ["multi-step", "formulas", "sorting", "formatting", "charts", "data-validation", "conditional-formatting"]
    clauses = [
        "do the following, in this order: {steps} Save the workbook as .xlsx when you are done",
        "work through these steps on the workbook: {steps} Then save it (same file, .xlsx)",
        "make several changes to the workbook: {steps} Keep the file in .xlsx format and save",
        "apply the following edits one after another: {steps} Finally save the file",
        "carry out this checklist on the spreadsheet: {steps} Save it in place as .xlsx",
    ]
    n_dev_clauses = 1

    def build(self, p, b):
        rng = b.rng
        t = make_table(b, kind=rng.choice(["sales", "staff", "inventory", "expenses", "projects"]), n=rng.randint(12, 22))
        path = self.place(b)
        init = xlsx_bytes({t.sheet: t.grid()})
        b.put(path, init)
        b.open(path)
        cat = rng.choice(t.cats())
        nums = t.numeric()
        num = rng.choice(nums)
        ops_avail = ["replace", "delete", "formula", "sort", "total", "rename", "bold", "condfmt", "validation", "autofilter", "chart"]
        k = rng.randint(4, 7)
        chosen = set(rng.sample(ops_avail, k))
        if "sort" not in chosen and rng.random() < 0.6:
            chosen.add("sort")
        order = [o for o in ops_avail if o in chosen]
        # parameters (fixed up front so that "skip op" replays are comparable)
        ci = t.col(cat)
        catvals = sorted({r[ci] for r in t.rows})
        rep_old = rng.choice(catvals)
        rep_new = rep_old + " " + rng.choice(["Group", "Unit", "Team", "Zone"])
        del_val = rng.choice([c for c in catvals if c != rep_old] or catvals)
        sort_col = rng.choice(nums)
        sort_desc = rng.random() < 0.5
        new_sheet = rng.choice(["Clean", "Final", "Prepared", t.sheet + " 2"])
        f_hdr, f_kind = rng.choice([("Doubled", "x2"), ("With VAT", "vat"), ("Plus 10", "p10")])
        cf_op = rng.choice(["greaterThan", "lessThan"])

        def run(skip=None):
            m = CalcModel(t)
            steps, est = [], 0
            for op in order:
                if op == skip:
                    continue
                if op == "replace":
                    for r in m.rows:
                        if r[ci] == rep_old:
                            r[ci] = rep_new
                    steps.append(f"in the {cat} column, replace every \"{rep_old}\" with \"{rep_new}\"")
                    est += 5
                elif op == "delete":
                    before = len(m.rows)
                    m.rows = [r for r in m.rows if r[ci] != del_val]
                    steps.append(f"delete all rows whose {cat} is \"{del_val}\" (no blank rows left)")
                    est += 3 + min(6, before - len(m.rows))
                elif op == "formula":
                    ni = m.headers.index(num)
                    fn = {"x2": lambda x: round(x * 2, 2), "vat": lambda x: round(x * 1.2, 2), "p10": lambda x: round(x + 10, 2)}[f_kind]
                    desc = {"x2": f"{num} multiplied by 2", "vat": f"{num} plus 20% VAT (×1.2)", "p10": f"{num} plus 10"}[f_kind]
                    m.headers.append(f_hdr)
                    m.kinds.append("money")
                    for r in m.rows:
                        r.append(fn(r[ni]))
                    steps.append(f"add a column \"{f_hdr}\" right after the last column holding {desc} for every row")
                    est += 6
                elif op == "sort":
                    si = m.headers.index(sort_col)
                    m.rows.sort(key=lambda r: r[si], reverse=sort_desc)
                    steps.append(f"sort the data rows by {sort_col}, {'largest' if sort_desc else 'smallest'} first")
                    est += 5
                elif op == "total":
                    ni = m.headers.index(num)
                    m.total = ("Total", {ni: round(sum(r[ni] for r in m.rows), 2)})
                    steps.append(f"add a last row labelled \"Total\" in column A with the sum of {num} in the {num} column (nothing else in that row)")
                    est += 5
                elif op == "rename":
                    m.sheet = new_sheet
                    steps.append(f"rename the sheet to \"{new_sheet}\"")
                    est += 3
                elif op == "bold":
                    m.bold_header = True
                    steps.append("make the header row bold")
                    est += 3
                elif op == "condfmt":
                    ni = m.headers.index(num)
                    vals = sorted(r[ni] for r in m.rows)
                    thr = round(vals[len(vals) // 2])
                    op_ = cf_op
                    m.condfmt = (cell(ni + 1, 1)[:-1], op_, thr)
                    steps.append(f"highlight the {num} cells of the data rows that are {OPW[op_]} {thr} with conditional formatting")
                    est += 8
                elif op == "validation":
                    items = sorted({r[ci] for r in m.rows}) + ["Other"]
                    items = list(dict.fromkeys(items))
                    m.validation = (cell(ci + 1, 1)[:-1], items)
                    steps.append(f"restrict the {cat} cells of the data rows to a drop-down list of {join_and([chr(34) + x + chr(34) for x in items])}")
                    est += 8
                elif op == "autofilter":
                    m.autofilter = True
                    steps.append("turn on AutoFilter for the table")
                    est += 3
                elif op == "chart":
                    m.chart = (m.headers.index(num), 0)
                    steps.append(f"insert a column or bar chart of {num} for the data rows (not a Total row)")
                    est += 9
            return m, steps, est + 1

        m, steps, est = run()
        b.say(context=self.context(b, path), steps=numbered(steps))
        b.oracle(path, m.to_xlsx())
        b.evaluator = {"postconfig": lo_save_postconfig(lo_window(path)), "func": "cua22_xlsx_check",
                       "result": vm_file(path), "expected": rule({"checks": m.checks()})}
        vm_oracle_lo_roundtrip(b, path)
        good = m.to_xlsx()
        for op in rng.sample(order, min(3, len(order))):
            mk, _, _ = run(skip=op)
            data = mk.to_xlsx()
            if data != good:
                b.perturb(f"incomplete_{op}", {path: data})
        if m.chart:
            b.alt("horizontal_bars", {path: m.to_xlsx(alt_bar=True)})
        b.est_steps = est
        b.extra_meta["ops"] = order


# ============================================================================ Writer pipeline

@register
class LongWriterPipeline(WriterFamily):
    name = "long_writer_pipeline"
    generation = "v2"
    ext_metrics = True
    skills = ["multi-step", "styles", "find-replace", "tables", "page-layout", "export"]
    clauses = [
        "make these edits in order: {steps}",
        "work through the following list: {steps}",
        "revise the document as follows: {steps}",
        "apply these changes one by one: {steps}",
        "carry out this editing checklist: {steps}",
    ]
    n_dev_clauses = 1

    def build(self, p, b):
        rng, v = b.rng, b.v
        heads = rng.sample(["Background", "Goals", "Timeline", "Budget", "Risks", "Team", "Scope", "Results"], 3)
        title = f"{v.one('topic').title()} - {v.one('project')}"
        blocks = [{"p": title}]
        for h in heads:
            blocks.append({"p": h})
            for _ in range(rng.randint(1, 2)):
                blocks.append({"p": " ".join(sentence(rng, v) for _ in range(2))})
        full = " ".join(x["p"] for x in blocks)
        cands = [w for w in ["budget", "milestone", "deadline", "invoice", "forecast", "warranty", "shipment", "contract", "quota",
                             "handover", "allowance", "appendix", "ledger"] if f" {w} " in f" {full} "]
        path = os.path.join(rng.choice([HOME + "/Documents", HOME + "/Desktop"]), v.filename("docx"))
        b.put(path, docx_bytes(blocks))
        b.open(path)
        ops_avail = ["replace", "headings", "center", "insert", "margins", "table", "boldterm", "pdf"]
        k = rng.randint(4, 6)
        order = [o for o in ops_avail if o in set(rng.sample(ops_avail, k))]
        if not cands:
            order = [o for o in order if o not in ("replace", "boldterm")] or ["headings", "center", "table", "pdf"]
        rep_old = cands[0] if cands else None
        rep_new = rng.choice(["schedule", "estimate", "roadmap", "proposal"])
        bold_term = cands[1] if len(cands) > 1 else None
        if bold_term is None:
            order = [o for o in order if o != "boldterm"]
        hstyle = rng.choice(["Heading 1", "Heading 2"])
        anchor_i = rng.randrange(1, len(blocks))
        new_par = sentence(rng, v)
        m_cm = rng.choice([2.0, 2.5, 3.0])
        tbl = [["Owner", "Task", "Due"]] + [[v.person().split()[0], v.one("term").capitalize(), f"{rng.randint(1, 28)} {rng.choice(['May', 'June', 'July'])}"]
                                           for _ in range(rng.randint(2, 3))]
        pdf = os.path.splitext(path)[0] + ".pdf"

        def run(skip=None):
            bl = copy.deepcopy(blocks)
            steps, est, post = [], 0, {}
            for op in order:
                if op == skip:
                    continue
                if op == "replace":
                    for x in bl:
                        x["p"] = x["p"].replace(rep_old, rep_new)
                    steps.append(f"replace every occurrence of \"{rep_old}\" with \"{rep_new}\"")
                    est += 5
                elif op == "headings":
                    for x in bl:
                        if x["p"] in heads:
                            x["style"] = hstyle
                    steps.append(f"format the section titles {join_and([chr(34) + h + chr(34) for h in heads])} with the paragraph style {hstyle}")
                    est += 2 + 2 * len(heads)
                elif op == "center":
                    bl[0]["align"] = "center"
                    steps.append("center the first line (the document title)")
                    est += 2
                elif op == "insert":
                    anchor = blocks[anchor_i]["p"]
                    j = next(i for i, x in enumerate(bl) if x["p"] == anchor or x["p"] == anchor.replace(rep_old or "@@", rep_new))
                    cur_txt = bl[j]["p"]
                    bl.insert(j + 1, {"p": new_par})
                    steps.append(f"after the paragraph that begins \"{' '.join(cur_txt.split()[:5])}\", insert a new paragraph: \"{new_par}\"")
                    est += 4
                elif op == "margins":
                    post["margins"] = m_cm
                    steps.append(f"set the left and right page margins to {m_cm:g} cm")
                    est += 6
                elif op == "table":
                    post["table"] = tbl
                    steps.append("at the end of the document add a table with these rows: " + "; ".join(", ".join(r) for r in tbl))
                    est += 4 + 3 * len(tbl)
                elif op == "boldterm":
                    post["bold"] = bold_term
                    steps.append(f"make every occurrence of the word \"{bold_term}\" bold (only that word)")
                    est += 6
                elif op == "pdf":
                    post["pdf"] = True
                    steps.append(f"save the document, then also export it as a PDF to {pdf}")
                    est += 5
            if "pdf" not in post:
                steps.append("save the document")
            return bl, post, steps, est + 1

        def render(bl, post):
            data = docx_bytes(bl)
            if post.get("bold"):
                d = docx_load(data)
                for para in d.paragraphs:
                    if post["bold"] in para.text:
                        docx_format_term(para, post["bold"], "bold")
                data = docx_save(d)
            if post.get("margins"):
                data = docx_set_margins(data, post["margins"], post["margins"])
            if post.get("table"):
                data = docx_add_table(data, post["table"])
            return data

        def checks(bl, post):
            out = [{"type": "paragraphs", "texts": [x["p"] for x in bl]}]
            if "headings" in order:
                out += [{"type": "style", "contains": h, "style": hstyle} for h in heads]
            if "center" in order:
                out.append({"type": "align", "contains": bl[0]["p"], "align": "center"})
            if post.get("margins"):
                out.append({"type": "margins", "left_cm": m_cm, "right_cm": m_cm})
            if post.get("table"):
                out.append({"type": "table_rows", "rows": post["table"]})
            if post.get("bold"):
                out.append({"type": "term_format", "term": post["bold"], "prop": "bold", "others": False})
            return out

        bl, post, steps, est = run()
        b.say(context=_ctx(b, path, "Writer"), steps=numbered(steps))
        good = render(bl, post)
        b.oracle(path, good)
        ev_doc = {"func": "cua22_docx_check", "result": vm_file(path), "expected": rule({"checks": checks(bl, post)})}
        if post.get("pdf"):
            pdf_bytes = _tiny_pdf([x["p"] for x in bl][:8])
            b.oracle(pdf, pdf_bytes)
            b.evaluator = {"postconfig": lo_save_postconfig(lo_window(path)), "func": ["cua22_docx_check", "cua22_pdf_text"], "conj": "and",
                           "result": [vm_file(path), vm_file(pdf)],
                           "expected": [ev_doc["expected"], rule({"contains": [bl[0]["p"], " ".join(bl[1]["p"].split()[:4])]})]}
            vm_oracle_lo_roundtrip(b, path, extra_paths=[pdf])
        else:
            b.evaluator = {"postconfig": lo_save_postconfig(lo_window(path)), **ev_doc}
            vm_oracle_lo_roundtrip(b, path)
        for op in rng.sample(order, min(3, len(order))):
            bl2, post2, _, _ = run(skip=op)
            ch = {path: render(bl2, post2)}
            if op == "pdf":
                ch[pdf] = None
            elif post.get("pdf"):
                ch[pdf] = "ORACLE"
            if ch[path] != good or op == "pdf":
                b.perturb(f"incomplete_{op}", ch)
        b.est_steps = est
        b.extra_meta["ops"] = order


# ============================================================================ Impress build

@register
class LongImpressBuild(ImpressFamily):
    name = "long_impress_build"
    generation = "v2"
    skills = ["multi-step", "slides", "transitions", "tables", "notes-view", "backgrounds"]
    clauses = [
        "update the deck step by step: {steps} Save it as .pptx at the end",
        "carry out these changes in order: {steps} Then save the presentation",
        "make the following edits to the slides: {steps} Keep the .pptx format and save",
        "work through this list on the presentation: {steps} Save when done",
        "apply this checklist to the deck: {steps} Save it in place",
    ]
    n_dev_clauses = 1

    def build(self, p, b):
        rng, v = b.rng, b.v
        slides = self.deck(b, n=rng.randint(5, 7))
        path = os.path.join(rng.choice([HOME + "/Documents", HOME + "/Desktop"]), v.filename("pptx"))
        data = self.setup(b, path, slides)
        ops_avail = ["add", "delete", "move", "retitle", "notes", "transition", "background", "table"]
        order = [o for o in ops_avail if o in set(rng.sample(ops_avail, rng.randint(4, 6)))]
        titles = [s["title"] for s in slides]
        del_t = rng.choice(titles[1:])
        mv_t = rng.choice([t for t in titles[1:] if t != del_t])
        new_title = rng.choice(["Summary", "Decisions", "Action Items", "Q&A", "Appendix"])
        while new_title in titles:
            new_title += " 2"
        new_bul = [sentence(rng, v).rstrip(".") for _ in range(2)]
        re_t = rng.choice([t for t in titles[1:] if t not in (del_t, mv_t)] or titles[:1])
        re_new = re_t + " " + rng.choice(["(updated)", "and Outlook", "Review"])
        note_t = rng.choice([t for t in titles if t not in (del_t,)])
        note = sentence(rng, v)
        tr_kind = rng.choice(["fade", "wipe", "push"])
        bg = rng.choice(["1F3864", "D9D9D9", "FFF2CC"])
        tb_t = rng.choice([t for t in titles[1:] if t not in (del_t,)])
        tbl = [["Item", "Status"]] + [[v.one("term").capitalize(), rng.choice(["Done", "Open", "Blocked"])] for _ in range(2)]

        def run(skip=None):
            sl = copy.deepcopy(slides)
            deco = {}
            steps, est = [], 0
            cur = lambda t: next(i for i, s in enumerate(sl) if s["title"] in (t, re_new if t == re_t else t))  # noqa: E731
            for op in order:
                if op == skip:
                    continue
                if op == "add":
                    sl.append({"title": new_title, "bullets": new_bul})
                    steps.append(f"add a new last slide titled \"{new_title}\" with the bullet points \"{new_bul[0]}\" and \"{new_bul[1]}\"")
                    est += 8
                elif op == "delete":
                    sl.pop(cur(del_t))
                    steps.append(f"delete the slide \"{del_t}\"")
                    est += 3
                elif op == "move":
                    s = sl.pop(cur(mv_t))
                    sl.insert(1, s)
                    steps.append(f"move the slide \"{mv_t}\" so that it becomes slide 2")
                    est += 4
                elif op == "retitle":
                    sl[cur(re_t)]["title"] = re_new
                    steps.append(f"change the title \"{re_t}\" to \"{re_new}\"")
                    est += 3
                elif op == "notes":
                    sl[cur(note_t)]["notes"] = note
                    steps.append(f"add the speaker note \"{note}\" to the slide \"{note_t}\"")
                    est += 4
                elif op == "transition":
                    deco["transition"] = tr_kind
                    steps.append(f"give every slide a {tr_kind.capitalize()} transition")
                    est += 5
                elif op == "background":
                    deco["background"] = bg
                    steps.append(f"set the background of all slides to the solid colour #{bg}")
                    est += 7
                elif op == "table":
                    deco["table"] = tb_t
                    steps.append(f"on the slide \"{tb_t}\" insert a table with the rows " + "; ".join(", ".join(r) for r in tbl))
                    est += 5 + 2 * len(tbl) * 2
            return sl, deco, steps, est + 1

        def render(sl, deco):
            prs = pptx_load(pptx_bytes(sl))
            if deco.get("transition"):
                for i in range(len(sl)):
                    pptx_set_transition(prs, i, deco["transition"])
            if deco.get("background"):
                pptx_set_background(prs, deco["background"])
            if deco.get("table"):
                tt = deco["table"]
                idx = next(i for i, s in enumerate(sl) if s["title"] in (tt, re_new if tt == re_t else tt))
                pptx_add_table(prs, idx, tbl)
            return pptx_save(prs)

        def checks(sl, deco):
            out = [{"type": "titles", "value": [s["title"] for s in sl]}]
            for i, s in enumerate(sl):
                if s.get("notes"):
                    out.append({"type": "notes", "slide": i, "contains": s["notes"]})
            if deco.get("transition"):
                out.append({"type": "transition", "all": True, "kinds": [deco["transition"]]})
            if deco.get("background"):
                out.append({"type": "background", "all": True, "rgb": deco["background"]})
            if deco.get("table"):
                tt = deco["table"]
                idx = next(i for i, s in enumerate(sl) if s["title"] in (tt, re_new if tt == re_t else tt))
                out.append({"type": "table", "slide": idx, "contains": [x for r in tbl for x in r]})
            return out

        sl, deco, steps, est = run()
        b.say(context=_ctx(b, path, "Impress"), steps=numbered(steps))
        good = render(sl, deco)
        self.finish(b, path, good, checks(sl, deco))
        for op in rng.sample(order, min(3, len(order))):
            sl2, deco2, _, _ = run(skip=op)
            d2 = render(sl2, deco2)
            if d2 != good:
                b.perturb(f"incomplete_{op}", {path: d2})
        b.est_steps = est
        b.extra_meta["ops"] = order
