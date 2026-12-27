"""Generator v2: hard Calc families (charts, pivot-style summaries, conditional formatting, data
validation, multi-key sorts, cross-sheet formulas, shares/ranks, subtotal sheets).

All checkers are cua22_xlsx_check combinations, read on the file LibreOffice saved (postconfig
Ctrl+S, keep-format dialog accepted). Placement-free checks ("pairs") are used wherever a person
could reasonably put the answer somewhere else."""
from __future__ import annotations

import collections
import os
from typing import Any, Dict, List

from ..core import Builder, lo_save_postconfig, lo_window, register, rule, vm_file, vm_oracle_lo_roundtrip
from ..datasets import make_table
from ..files import (cell, xlsx_add_chart, xlsx_add_condfmt, xlsx_add_list_validation, xlsx_bytes, xlsx_cache_values,
                     xlsx_load, xlsx_save)
from ..grammar import join_and
from .calc import CalcFamily, edit

SAVE = "[and save the file|then save it|. Save the workbook in its current .xlsx format|, then save|]"


class V2Calc(CalcFamily):
    generation = "v2"
    ext_metrics = True

    def check_eval(self, b: Builder, path: str, good: bytes, checks: List[Dict[str, Any]]) -> None:
        b.oracle(path, good)
        b.evaluator = {"postconfig": lo_save_postconfig(lo_window(path)), "func": "cua22_xlsx_check",
                       "result": vm_file(path), "expected": rule({"checks": checks})}
        vm_oracle_lo_roundtrip(b, path)

    def table(self, b, kinds=None, n=None):
        t = make_table(b, kind=b.rng.choice(kinds or ["sales", "staff", "inventory", "grades", "expenses", "projects"]), n=n)
        path = self.place(b)
        init = self.table_task(b, t, path)
        return t, path, init


LABEL_COL = {"sales": "Order ID", "staff": "Employee", "inventory": "Item", "grades": "Student", "expenses": "Ref", "projects": "Project"}


@register
class CalcChartBuild(V2Calc):
    name = "calc_chart_build"
    skills = ["charts", "chart-wizard", "data-ranges"]
    clauses = [
        "create a {kind} chart of {num} by {lab} from the table, titled \"{title}\"",
        "insert a {kind} chart showing each row's {num} (categories: {lab}) with the chart title \"{title}\"",
        "make a {kind} chart that plots the {num} column against {lab}; set its title to \"{title}\"",
        "add a chart next to the data: type {kind}, values from {num}, labels from {lab}, title \"{title}\"",
        "build a {kind} chart for {num} per {lab} and call it \"{title}\"",
        "visualise {num} by {lab} as a {kind} chart named \"{title}\"",
    ]
    n_dev_clauses = 2

    def build(self, p, b):
        t, path, init = self.table(b, n=b.rng.randint(6, 12))
        lab = LABEL_COL[t.kind]
        num = b.rng.choice(t.numeric())
        kind = b.rng.choice(["column", "bar", "line", "pie"])
        title = f"{num} by {lab}" if b.rng.random() < 0.5 else f"{b.v.one('project')} {num.lower()}"
        b.say(context=self.context(b, path), suffix=SAVE, kind=kind, num=num, lab=lab, title=title)
        n = len(t.rows) + 1
        dc, cc = t.col(num) + 1, t.col(lab) + 1
        L = cell(dc, 1)[:-1]
        spec = {"column": ("bar", ["barChart", "bar3DChart"], "col"), "bar": ("bar", ["barChart", "bar3DChart"], "bar"),
                "line": ("line", ["lineChart", "line3DChart"], None), "pie": ("pie", ["pieChart", "pie3DChart"], None)}[kind]

        def with_chart(k, col, ttl, bdir="col"):
            wb = xlsx_load(init)
            xlsx_add_chart(wb, t.sheet, k, col, cc, 2, n, anchor=cell(len(t.headers) + 2, 2), title=ttl, bar_dir=bdir)
            return xlsx_save(wb)
        chk = {"type": "chart", "kinds": spec[1], "ref_cols": [L], "title": title}
        if spec[2]:
            chk["bar_dir"] = spec[2]
        self.check_eval(b, path, with_chart(spec[0], dc, title, spec[2] or "col"), [chk])
        other_kind = {"bar": "line", "line": "pie", "pie": "bar"}[spec[0]]
        b.perturb("wrong_type", {path: with_chart(other_kind, dc, title)})
        other_num = [h for h in t.numeric() if h != num]
        if other_num:
            b.perturb("wrong_series", {path: with_chart(spec[0], t.col(other_num[0]) + 1, title, spec[2] or "col")})
        b.perturb("no_title", {path: with_chart(spec[0], dc, None, spec[2] or "col")})
        if spec[0] == "bar":
            b.perturb("bar_direction", {path: with_chart("bar", dc, title, "bar" if spec[2] == "col" else "col")})
        b.est_steps = 11


@register
class CalcPivotSummary(V2Calc):
    name = "calc_pivot_summary"
    skills = ["pivot-table", "aggregation", "multi-sheet"]
    clauses = [
        "on a new sheet named \"{S}\", summarise the data: one row per {cat} with the total {num} (a pivot table is fine)",
        "build a pivot table on a new sheet \"{S}\" that shows the sum of {num} for each {cat}",
        "add a sheet called {S} listing every {cat} next to its total {num} — use a pivot table or formulas",
        "create a summary sheet {S}: for each {cat}, the sum of {num}",
        "using the DataPilot / pivot table, put the {num} totals per {cat} on a new sheet named {S}",
    ]
    n_dev_clauses = 1

    def build(self, p, b):
        t, path, init = self.table(b, kinds=["sales", "expenses", "staff", "projects", "inventory"], n=b.rng.randint(12, 22))
        cat = b.rng.choice(t.cats())
        num = b.rng.choice(t.numeric())
        S = b.rng.choice(["Summary", "Pivot", "Totals", f"{cat} totals"])
        b.say(context=self.context(b, path), suffix=SAVE, S=S, cat=cat, num=num)
        groups = collections.defaultdict(float)
        for r in t.rows:
            groups[r[t.col(cat)]] += r[t.col(num)]
        cats = sorted(groups)
        tot = {c: round(groups[c], 2) for c in cats}

        def with_sheet(rows, name=S):
            wb = xlsx_load(init)
            ws = wb.create_sheet(name)
            for r in rows:
                ws.append(r)
            return xlsx_save(wb)
        good = with_sheet([[cat, f"Sum - {num}"]] + [[c, tot[c]] for c in cats] + [["Total Result", round(sum(tot.values()), 2)]])
        self.check_eval(b, path, good, [{"type": "sheets", "names": [S]},
                                        {"type": "pairs", "sheet": S, "pairs": [[c, tot[c]] for c in cats]}])
        cnt = collections.Counter(r[t.col(cat)] for r in t.rows)
        b.perturb("counts_not_sums", {path: with_sheet([[cat, "Count"]] + [[c, cnt[c]] for c in cats])})
        b.perturb("one_missing", {path: with_sheet([[cat, num]] + [[c, tot[c]] for c in cats[:-1]])})
        b.perturb("wrong_sheet_name", {path: with_sheet([[cat, num]] + [[c, tot[c]] for c in cats], name="Sheet2")})
        b.alt("offset_layout", {path: with_sheet([[], ["Report"], [], [None, None, cat, "Total"]] + [[None, None, c, tot[c]] for c in cats])})
        b.est_steps = 14


OPS = {"greaterThan": "greater than", "lessThan": "less than", "greaterThanOrEqual": "at least", "lessThanOrEqual": "at most"}


@register
class CalcCondFormat(V2Calc):
    name = "calc_condformat"
    skills = ["conditional-formatting", "formatting"]
    clauses = [
        "use conditional formatting to highlight the {num} cells that are {opw} {thr} (any fill colour)",
        "apply a conditional format to {cells_ref}: cells with a value {opw} {thr} get a coloured background",
        "make Calc colour every {num} value {opw} {thr} automatically (Format > Conditional)",
        "set up a conditional formatting rule on the {num} column (rows 2-{last}) for values {opw} {thr}",
        "highlight, via conditional formatting, all {num} entries {opw} {thr}",
    ]

    def build(self, p, b):
        t, path, init = self.table(b, n=b.rng.randint(10, 20))
        num = b.rng.choice(t.numeric())
        col = t.col(num) + 1
        L = cell(col, 1)[:-1]
        last = len(t.rows) + 1
        vals = sorted(r[t.col(num)] for r in t.rows)
        thr = vals[len(vals) // 2]
        thr = int(thr) if isinstance(thr, int) or float(thr).is_integer() else round(thr)
        op = b.rng.choice(list(OPS))
        rng_ref = f"{L}2:{L}{last}"
        b.say(context=self.context(b, path), suffix=SAVE, num=num, opw=OPS[op], thr=thr, cells_ref=rng_ref, last=last)
        cells = [f"{L}{i}" for i in range(2, last + 1)]

        def cf(ref, o=op, v=thr):
            wb = xlsx_load(init)
            xlsx_add_condfmt(wb, t.sheet, ref, o, v)
            return xlsx_save(wb)
        self.check_eval(b, path, cf(rng_ref), [{"type": "condfmt", "sheet": t.sheet, "cells": cells, "op": op, "value": thr}])
        b.perturb("half_range", {path: cf(f"{L}2:{L}{max(2, last // 2)}")})
        b.perturb("wrong_operator", {path: cf(rng_ref, o={"greaterThan": "lessThan", "lessThan": "greaterThan",
                                                           "greaterThanOrEqual": "lessThanOrEqual", "lessThanOrEqual": "greaterThanOrEqual"}[op])})
        b.perturb("wrong_threshold", {path: cf(rng_ref, v=thr + 10)})

        def manual(wb):
            from openpyxl.styles import PatternFill
            for i in range(2, last + 1):
                v = wb[t.sheet].cell(i, col).value
                if {"greaterThan": v > thr, "lessThan": v < thr, "greaterThanOrEqual": v >= thr, "lessThanOrEqual": v <= thr}[op]:
                    wb[t.sheet].cell(i, col).fill = PatternFill(start_color="FFC7CE", end_color="FFC7CE", fill_type="solid")
        b.perturb("manual_fill_not_rule", {path: edit(init, manual)})
        b.alt("whole_column", {path: cf(f"{L}1:{L}1048576")})
        b.est_steps = 10


@register
class CalcValidationList(V2Calc):
    name = "calc_validation_list"
    skills = ["data-validation", "dialogs"]
    clauses = [
        "restrict the {cat} cells ({cells_ref}) to a drop-down list with exactly these options: {opts}",
        "add data validation to {cells_ref} so that only {opts} can be chosen (as a list)",
        "make the {cat} column a dropdown: allowed values {opts}, applied to rows 2 to {last}",
        "set up a validity rule (list) on {cells_ref} with the entries {opts}",
        "use Data > Validity to limit {cat} in {cells_ref} to the list {opts}",
    ]

    def build(self, p, b):
        t, path, init = self.table(b, kinds=["sales", "staff", "expenses", "projects", "inventory"], n=b.rng.randint(8, 16))
        cat = b.rng.choice(t.cats())
        col = t.col(cat) + 1
        L = cell(col, 1)[:-1]
        last = len(t.rows) + 1
        items = sorted({r[col - 1] for r in t.rows})
        extra = b.rng.choice(["Other", "Unassigned", "Pending review", "TBD"])
        if extra not in items:
            items.append(extra)
        ref = f"{L}2:{L}{last}"
        b.say(context=self.context(b, path), suffix=SAVE, cat=cat, cells_ref=ref, opts=join_and([f"\"{x}\"" for x in items]), last=last)
        cells = [f"{L}2", f"{L}{last}", f"{L}{(2 + last) // 2}"]

        def dv(r, its=items):
            wb = xlsx_load(init)
            xlsx_add_list_validation(wb, t.sheet, r, its)
            return xlsx_save(wb)
        self.check_eval(b, path, dv(ref), [{"type": "validation", "sheet": t.sheet, "cells": cells, "list": items}])
        b.perturb("missing_option", {path: dv(ref, items[:-1])})
        b.perturb("first_row_only", {path: dv(f"{L}2:{L}2")})

        def ranged(wb):
            from openpyxl.worksheet.datavalidation import DataValidation
            ws = wb[t.sheet]
            hc = len(t.headers) + 3
            for i, it in enumerate(items):
                ws.cell(i + 1, hc).value = it
            HL = cell(hc, 1)[:-1]
            d = DataValidation(type="list", formula1=f"${HL}$1:${HL}${len(items)}")
            ws.add_data_validation(d)
            d.add(ref)
        b.alt("list_from_cell_range", {path: edit(init, ranged)})
        b.est_steps = 10


@register
class CalcMultiSort(V2Calc):
    name = "calc_multi_sort"
    skills = ["sorting", "multi-key-sort", "data-tools"]
    clauses = [
        "sort the table by {k1} ({d1}), then by {k2} ({d2}) within each {k1}",
        "order the rows first by {k1} {d1} and second by {k2} {d2}",
        "apply a two-level sort: primary key {k1} ({d1}), secondary key {k2} ({d2})",
        "rearrange the data so it is grouped by {k1} ({d1}) and, inside each group, ordered by {k2} {d2}",
        "use Data > Sort with two keys: {k1} {d1}, then {k2} {d2}",
    ]

    def build(self, p, b):
        t = make_table(b, kind=b.rng.choice(["sales", "staff", "expenses", "projects", "inventory", "grades"]), n=b.rng.randint(10, 18))
        k1 = b.rng.choice(t.cats())
        k2 = b.rng.choice(t.numeric())
        i1, i2 = t.col(k1), t.col(k2)
        seen = set()
        for r in t.rows:  # unique secondary key -> one correct order
            while r[i2] in seen:
                r[i2] = r[i2] + (1 if isinstance(r[i2], int) else 0.01)
                r[i2] = round(r[i2], 2)
            seen.add(r[i2])
        path = self.place(b)
        init = self.table_task(b, t, path)
        d1, d2 = b.rng.choice(["ascending", "descending"]), b.rng.choice(["ascending", "descending"])
        b.say(context=self.context(b, path), suffix=SAVE, k1=k1, k2=k2, d1=d1, d2=d2)
        srt = sorted(t.rows, key=lambda r: r[i2], reverse=d2 == "descending")
        srt = sorted(srt, key=lambda r: str(r[i1]).lower(), reverse=d1 == "descending")
        grid = [t.headers] + srt

        def vals(g):
            return {cell(j + 1, i + 1): v for i, r in enumerate(g) for j, v in enumerate(r)}
        self.check_eval(b, path, xlsx_bytes({t.sheet: grid}), [{"type": "cells", "sheet": t.sheet, "values": vals(grid)}])
        only1 = [t.headers] + sorted(t.rows, key=lambda r: str(r[i1]).lower(), reverse=d1 == "descending")
        if only1 != grid:
            b.perturb("primary_key_only", {path: xlsx_bytes({t.sheet: only1})})
        only2 = [t.headers] + sorted(t.rows, key=lambda r: r[i2], reverse=d2 == "descending")
        if only2 != grid:
            b.perturb("secondary_key_only", {path: xlsx_bytes({t.sheet: only2})})
        flip = sorted(t.rows, key=lambda r: r[i2], reverse=d2 != "descending")
        flip = [t.headers] + sorted(flip, key=lambda r: str(r[i1]).lower(), reverse=d1 == "descending")
        b.perturb("secondary_direction", {path: xlsx_bytes({t.sheet: flip})})
        b.est_steps = 9


@register
class CalcCrossSheetFormula(V2Calc):
    name = "calc_crosssheet_formula"
    skills = ["formulas", "cross-sheet", "conditional-aggregation"]
    clauses = [
        "on the {S} sheet, fill column B with formulas that total {num} from {data} for each {cat} in column A",
        "complete {S}!B2:B{last} using formulas (e.g. SUMIF) over the {data} sheet: total {num} per {cat}",
        "next to each {cat} on {S}, write a formula that sums the matching {num} values from {data}",
        "use cross-sheet formulas so that {S} column B shows the total {num} for every {cat} listed in A",
        "fill the totals on {S} with formulas referencing {data} (sum of {num} by {cat}); typed numbers are not enough",
    ]

    def build(self, p, b):
        t = make_table(b, kind=b.rng.choice(["sales", "expenses", "staff", "projects"]), n=b.rng.randint(12, 22))
        cat = b.rng.choice(t.cats())
        num = b.rng.choice(t.numeric())
        data, S = t.sheet, b.rng.choice(["Summary", "Report", "Totals"])
        cats = sorted({r[t.col(cat)] for r in t.rows})
        tot = {c: round(sum(r[t.col(num)] for r in t.rows if r[t.col(cat)] == c), 2) for c in cats}
        path = self.place(b)
        init = xlsx_bytes({data: t.grid(), S: [[cat, f"Total {num}"]] + [[c, None] for c in cats]})
        b.put(path, init)
        b.open(path)
        last = len(cats) + 1
        b.say(context=self.context(b, path), suffix=SAVE, S=S, data=data, num=num, cat=cat, last=last)
        cc = cell(t.col(cat) + 1, 1)[:-1]
        nc = cell(t.col(num) + 1, 1)[:-1]
        n = len(t.rows) + 1

        def formulas(fn):
            wb = xlsx_load(init)
            for i, c in enumerate(cats):
                wb[S].cell(i + 2, 2).value = fn(i + 2)
            return xlsx_save(wb)
        good = formulas(lambda r: f"=SUMIF('{data}'!${cc}$2:${cc}${n},A{r},'{data}'!${nc}$2:${nc}${n})")
        good = xlsx_cache_values(good, {S: {f"B{i + 2}": tot[c] for i, c in enumerate(cats)}})
        checks = [{"type": "cells", "sheet": S, "values": {f"B{i + 2}": tot[c] for i, c in enumerate(cats)}},
                  {"type": "formula", "sheet": S, "cells": [f"B{i + 2}" for i in range(len(cats))], "pattern": "!"}]
        self.check_eval(b, path, good, checks)
        wb = xlsx_load(init)
        for i, c in enumerate(cats):
            wb[S].cell(i + 2, 2).value = tot[c]
        b.perturb("typed_values_no_formulas", {path: xlsx_save(wb)})
        short = formulas(lambda r: f"=SUMIF('{data}'!${cc}$2:${cc}${n - 2},A{r},'{data}'!${nc}$2:${nc}${n - 2})")
        short_tot = {c: round(sum(rr[t.col(num)] for rr in t.rows[:-2] if rr[t.col(cat)] == c), 2) for c in cats}
        if short_tot != tot:
            b.perturb("range_too_short", {path: xlsx_cache_values(short, {S: {f"B{i + 2}": short_tot[c] for i, c in enumerate(cats)}})})
        alt = formulas(lambda r: f"=SUMPRODUCT(('{data}'!{cc}2:{cc}{n}=A{r})*'{data}'!{nc}2:{nc}{n})")
        b.alt("sumproduct", {path: xlsx_cache_values(alt, {S: {f"B{i + 2}": tot[c] for i, c in enumerate(cats)}})})
        b.est_steps = 10 + len(cats)


@register
class CalcShareRank(V2Calc):
    name = "calc_share_rank"
    skills = ["formulas", "percentages", "ranking"]
    clauses = [
        "add two columns: \"{h1}\" in {c1} with each row's share of the total {num} (as a percentage) and \"{h2}\" in {c2} with its rank (1 = largest {num})",
        "in {c1} compute every row's percentage of the overall {num} (header {h1}); in {c2} rank the rows by {num}, largest first (header {h2})",
        "create {h1} (column {c1}): {num} divided by the column total, shown as %; and {h2} (column {c2}): RANK of {num}, 1 for the biggest",
        "work out each record's share of total {num} into {c1} and its position in a descending ranking into {c2}; headers {h1} and {h2}",
        "fill {c1} with the % of total {num} per row and {c2} with the descending rank, using the headings {h1} / {h2}",
    ]

    def build(self, p, b):
        t = make_table(b, kind=b.rng.choice(["sales", "staff", "projects", "expenses", "inventory"]), n=b.rng.randint(8, 15),
                       unique_cols=())
        num = b.rng.choice(t.numeric())
        i = t.col(num)
        seen = set()
        for r in t.rows:
            while r[i] in seen:
                r[i] = round(r[i] + 1, 2)
            seen.add(r[i])
        path = self.place(b)
        init = self.table_task(b, t, path)
        nc = len(t.headers)
        c1, c2 = cell(nc + 1, 1)[:-1], cell(nc + 2, 1)[:-1]
        h1, h2 = b.rng.choice(["Share", "% of Total", "Percent"]), b.rng.choice(["Rank", "Position"])
        b.say(context=self.context(b, path), suffix=SAVE, h1=h1, h2=h2, c1=c1, c2=c2, num=num)
        total = sum(r[i] for r in t.rows)
        order = sorted(t.rows, key=lambda r: -r[i])
        share = [r[i] / total for r in t.rows]
        rank = [order.index(r) + 1 for r in t.rows]

        def filled(sh, rk):
            def f(wb):
                ws = wb[t.sheet]
                ws.cell(1, nc + 1).value, ws.cell(1, nc + 2).value = h1, h2
                for k in range(len(t.rows)):
                    ws.cell(k + 2, nc + 1).value = sh[k]
                    ws.cell(k + 2, nc + 2).value = rk[k]
            return edit(init, f)
        frac = {f"{c1}{k + 2}": round(share[k], 4) for k in range(len(t.rows))}
        pct = {f"{c1}{k + 2}": round(100 * share[k], 2) for k in range(len(t.rows))}
        rk = {f"{c2}{k + 2}": rank[k] for k in range(len(t.rows))}
        b.oracle(path, filled([round(s, 6) for s in share], rank))
        b.evaluator = {"postconfig": lo_save_postconfig(lo_window(path)), "func": ["cua22_xlsx_check", "cua22_xlsx_check"], "conj": "or",
                       "result": [vm_file(path), vm_file(path, dest="result2_" + os.path.basename(path))],
                       "expected": [rule({"checks": [{"type": "cells", "sheet": t.sheet, "values": {**frac, **rk}, "tol": 0.002}]}),
                                    rule({"checks": [{"type": "cells", "sheet": t.sheet, "values": {**pct, **rk}, "tol": 0.2}]})]}
        vm_oracle_lo_roundtrip(b, path)
        b.perturb("ascending_rank", {path: filled([round(s, 6) for s in share], [len(t.rows) + 1 - x for x in rank])})
        b.perturb("share_only", {path: filled([round(s, 6) for s in share], [None] * len(t.rows))})
        b.alt("percent_numbers", {path: filled([round(100 * s, 3) for s in share], rank)})
        b.est_steps = 12


@register
class CalcSubtotalSheet(V2Calc):
    name = "calc_subtotal_sheet"
    skills = ["aggregation", "multi-sheet", "counting", "sorting"]
    clauses = [
        "create a sheet \"{S}\" with the headers {cat} | Count | Total {num} in row 1, one row per {cat} in alphabetical order, and a last row \"Total\" with the overall count and sum",
        "on a new sheet {S}, list every {cat} (A–Z) with how many records it has and the sum of {num}; finish with a Total row. Headers: {cat}, Count, Total {num}",
        "summarise by {cat} on a new sheet {S}: columns {cat}, Count, Total {num}; sorted alphabetically; plus a closing Total row",
        "build {S}: per {cat} (alphabetical) the number of rows and the total {num}, then a Total line; use the headings {cat} / Count / Total {num}",
        "add the sheet {S} that groups the data by {cat}, giving Count and Total {num} for each group (alphabetical) and a final Total row",
    ]

    def build(self, p, b):
        t, path, init = self.table(b, kinds=["sales", "expenses", "staff", "projects", "inventory"], n=b.rng.randint(12, 24))
        cat, num = b.rng.choice(t.cats()), b.rng.choice(t.numeric())
        S = b.rng.choice(["By " + cat, "Subtotals", "Group summary"])
        b.say(context=self.context(b, path), suffix=SAVE, S=S, cat=cat, num=num)
        cats = sorted({r[t.col(cat)] for r in t.rows}, key=lambda x: str(x).lower())
        cnt = {c: sum(r[t.col(cat)] == c for r in t.rows) for c in cats}
        tot = {c: round(sum(r[t.col(num)] for r in t.rows if r[t.col(cat)] == c), 2) for c in cats}
        rows = [[cat, "Count", f"Total {num}"]] + [[c, cnt[c], tot[c]] for c in cats] + [["Total", len(t.rows), round(sum(tot.values()), 2)]]

        def sheet(rs, name=S):
            wb = xlsx_load(init)
            ws = wb.create_sheet(name)
            for r in rs:
                ws.append(r)
            return xlsx_save(wb)
        vals = {cell(j + 1, i + 1): v for i, r in enumerate(rows) for j, v in enumerate(r)}
        self.check_eval(b, path, sheet(rows), [{"type": "cells", "sheet": S, "values": vals}])
        b.perturb("no_total_row", {path: sheet(rows[:-1])})
        b.perturb("unsorted", {path: sheet([rows[0]] + list(reversed(rows[1:-1])) + [rows[-1]])}) if len(cats) > 1 else None
        b.perturb("sum_in_count", {path: sheet([rows[0]] + [[c, tot[c], tot[c]] for c in cats] + [rows[-1]])})
        b.est_steps = 16 + 2 * len(cats)
