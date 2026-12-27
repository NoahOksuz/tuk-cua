"""LibreOffice Calc families (spreadsheets are EvoCUA's weakest category)."""
from __future__ import annotations

import statistics
from typing import Any, Dict, List

from openpyxl.styles import Font
from openpyxl.utils import get_column_letter

from ..core import (HOME, Builder, Family, lo_save_postconfig, lo_window, register, vm_file, local_file,
                    vm_oracle_lo_roundtrip, vm_oracle_upload)
from ..datasets import make_table
from ..files import cell, csv_bytes, xlsx_bytes, xlsx_load, xlsx_save
from ..grammar import join_and


def vrule(x: Any) -> Dict[str, Any]:
    if x is None:
        return {"method": "eq", "ref": None}
    if isinstance(x, bool):
        return {"method": "eq", "ref": str(x).upper()}
    if isinstance(x, (int, float)):
        return {"method": "approx:0.01", "ref": float(x)}
    return {"method": "eq", "ref": str(x)}


def cell_rules(sheet: str, values: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [{"type": "check_cell", "sheet_idx": "RN" + sheet, "coordinate": c, "props": {"value": vrule(v)}}
            for c, v in values.items()]


def grid_values(grid: List[List[Any]], top: int = 1, left: int = 1, blank_rows: int = 0) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for i, row in enumerate(grid):
        for j, v in enumerate(row):
            out[cell(left + j, top + i)] = v
    ncol = max(len(r) for r in grid) if grid else 1
    for k in range(blank_rows):
        for j in range(ncol):
            out[cell(left + j, top + len(grid) + k)] = None
    return out


class CalcFamily(Family):
    domain = "libreoffice_calc"
    apps = ["libreoffice_calc"]
    vm_oracle_kind = "lo_roundtrip"

    def place(self, b: Builder, ext: str = "xlsx") -> str:
        d = b.rng.choice([HOME + "/Desktop", HOME + "/Documents", HOME])
        return f"{d}/{b.v.filename(ext)}"

    def context(self, b: Builder, vm_path: str) -> str:
        import os
        name = os.path.basename(vm_path)
        return b.rng.choice([f"The spreadsheet {name} is open in LibreOffice Calc.",
                             f"{name} is open in Calc.", f"In the open workbook {name}:", ""])

    def finish(self, b: Builder, vm_path: str, oracle_bytes: bytes, rules, func: str = "compare_table"):
        b.oracle(vm_path, oracle_bytes)
        b.evaluator = {"postconfig": lo_save_postconfig(lo_window(vm_path)), "func": func,
                       "result": vm_file(vm_path), "options": {"rules": rules}}
        vm_oracle_lo_roundtrip(b, vm_path)

    def table_task(self, b: Builder, t, vm_path: str, mutate=None) -> bytes:
        data = xlsx_bytes({t.sheet: t.grid()}, mutate=mutate)
        b.put(vm_path, data)
        b.open(vm_path)
        return data


def edit(data: bytes, fn) -> bytes:
    wb = xlsx_load(data)
    fn(wb)
    return xlsx_save(wb)


SAVE = "[and save the file|then save|and save it|]"

# --------------------------------------------------------------------------- formulas

DERIVED = {
    "sales": [("Revenue", lambda r: r[4] * r[5], "Units multiplied by Unit Price"),
              ("Units x 2", lambda r: r[4] * 2, "twice the Units")],
    "staff": [("Monthly Salary", lambda r: round(r[3] / 12, 2), "Salary divided by 12"),
              ("Raised Salary", lambda r: round(r[3] * 1.04, 2), "Salary increased by 4%")],
    "inventory": [("Stock Value", lambda r: round(r[3] * r[5], 2), "Stock times Unit Cost"),
                  ("Shortfall", lambda r: r[4] - r[3], "Reorder Level minus Stock")],
    "grades": [("Total", lambda r: r[2] + r[3] + r[4], "the sum of Math, Science and English"),
               ("Average", lambda r: round((r[2] + r[3] + r[4]) / 3, 2), "the average of the three subject scores")],
    "expenses": [("With Tax", lambda r: round(r[3] * 1.2, 2), "Amount plus 20% tax"),
                 ("Half Amount", lambda r: round(r[3] / 2, 2), "half of the Amount")],
    "projects": [("Remaining", lambda r: r[3] - r[4], "Budget minus Spent"),
                 ("Used %", lambda r: round(r[4] / r[3] * 100, 2), "Spent as a percentage of Budget (0-100, not a fraction)")],
}


@register
class CalcFormulaColumn(CalcFamily):
    name = "calc_formula_column"
    skills = ["formulas", "fill-down", "editing"]
    clauses = [
        "add a new column \"{h}\" right after the last column, where each row holds {desc}",
        "[create|insert] a column titled \"{h}\" in column {col} that [contains|shows] {desc} for every row",
        "in column {col}, add the header \"{h}\" and fill it with {desc} for each record",
        "compute {desc} for each row in a new column {col} with the heading \"{h}\"",
        "put {desc} into a new \"{h}\" column (column {col}) for all rows",
    ]

    def build(self, p, b):
        t = make_table(b)
        h, fn, desc = b.rng.choice(DERIVED[t.kind])
        path = self.place(b)
        init = self.table_task(b, t, path)
        ncol = len(t.headers) + 1
        col = get_column_letter(ncol)
        vals = [fn(r) for r in t.rows]
        b.say(context=self.context(b, path), suffix=SAVE, h=h, col=col, desc=desc)
        exp = {f"{col}1": h}
        exp.update({f"{col}{i + 2}": v for i, v in enumerate(vals)})

        def good(wb):
            ws = wb[t.sheet]
            ws[f"{col}1"] = h
            for i, v in enumerate(vals):
                ws[f"{col}{i + 2}"] = v
        self.finish(b, path, edit(init, good), cell_rules(t.sheet, exp))
        b.perturb_oracle("one_row_wrong", {path: edit(init, lambda wb: (good(wb), wb[t.sheet].__setitem__(f"{col}{len(vals)+1}", vals[-1] + 1)))})
        b.perturb_oracle("missing_header", {path: edit(init, lambda wb: (good(wb), wb[t.sheet].__setitem__(f"{col}1", None)))})
        nxt = get_column_letter(ncol + 1)

        def shifted(wb):
            ws = wb[t.sheet]
            ws[f"{nxt}1"] = h
            for i, v in enumerate(vals):
                ws[f"{nxt}{i + 2}"] = v
        b.perturb_oracle("wrong_column", {path: edit(init, shifted)})
        b.est_steps = 6


AGGS = {"sum": ("total", sum), "average": ("average", statistics.mean), "maximum": ("largest value", max),
        "minimum": ("smallest value", min), "median": ("median", statistics.median), "count": ("number of entries", len)}


@register
class CalcColumnAggregate(CalcFamily):
    name = "calc_column_aggregate"
    skills = ["formulas", "aggregation"]
    clauses = [
        "in cell {target}, calculate the {aggname} of the {colname} column",
        "put the {aggname} of all {colname} values into {target}",
        "write a formula in {target} that returns the {aggname} of {colname}",
        "fill {target} with the {aggname} of the values in the {colname} column[ (rows 2 to {last})|]",
        "use cell {target} to show the {aggname} of {colname}[, and put the label \"{label}\" in {labelcell}|]",
    ]

    def build(self, p, b):
        t = make_table(b)
        colname = b.rng.choice(t.numeric())
        agg = b.rng.choice(list(AGGS))
        aggname, fn = AGGS[agg]
        vals = t.values(colname)
        res = fn(vals)
        path = self.place(b)
        init = self.table_task(b, t, path)
        tcol = len(t.headers) + 2
        trow = b.rng.randint(2, 5)
        target = cell(tcol, trow)
        label = f"{agg.capitalize()} {colname}"
        labelcell = cell(tcol - 1, trow) if False else cell(tcol, trow - 1)
        b.say(context=self.context(b, path), suffix=SAVE, target=target, aggname=aggname if agg != "count" else "count of entries",
              colname=colname, last=len(vals) + 1, label=label, labelcell=labelcell)

        def put(v, where=target):
            return edit(init, lambda wb: wb[t.sheet].__setitem__(where, v))
        self.finish(b, path, put(res), cell_rules(t.sheet, {target: res}))
        other = [a for a in AGGS if AGGS[a][1](vals) != res and abs(AGGS[a][1](vals) - res) > 0.02]
        if other:
            b.perturb("wrong_aggregate", {path: put(AGGS[b.rng.choice(other)][1](vals))})
        if abs(fn(vals[:-1]) - res) > 0.02:
            b.perturb("range_misses_last_row", {path: put(fn(vals[:-1]))})
        b.perturb("wrong_cell", {path: put(res, cell(tcol + 1, trow))})
        b.est_steps = 4


@register
class CalcConditionalAggregate(CalcFamily):
    name = "calc_conditional_aggregate"
    skills = ["formulas", "conditional-aggregation"]
    clauses = [
        "in {target}, compute the {aggname} of {num} for rows where {cat} is \"{val}\"",
        "put the {aggname} of {num} for the {val} {cat} into cell {target}",
        "use a formula in {target} to get the {aggname} of {num} restricted to {cat} = {val}",
        "write into {target} the {aggname} of the {num} column, counting only rows whose {cat} equals {val}",
    ]

    def build(self, p, b):
        t = make_table(b, kind=b.rng.choice(["sales", "staff", "inventory", "expenses", "projects", "grades"]))
        cat = b.rng.choice(t.cats())
        num = b.rng.choice(t.numeric())
        ci, ni = t.col(cat), t.col(num)
        val = b.rng.choice(sorted({r[ci] for r in t.rows}))
        agg = b.rng.choice(["sum", "count", "average"])
        sel = [r[ni] for r in t.rows if r[ci] == val]
        res = {"sum": sum(sel), "count": len(sel), "average": statistics.mean(sel)}[agg]
        aggname = {"sum": "total", "count": "number of rows", "average": "average"}[agg]
        path = self.place(b)
        init = self.table_task(b, t, path)
        target = cell(len(t.headers) + 2, b.rng.randint(2, 6))
        if agg == "count":
            b.say(clauses=["in {target}, count how many rows have {cat} equal to \"{val}\"",
                           "put the number of rows whose {cat} is {val} into {target}",
                           "use a formula in {target} to count the rows where {cat} = {val}",
                           "write into {target} how many records belong to {cat} \"{val}\""],
                  context=self.context(b, path), suffix=SAVE, target=target, cat=cat, val=val)
        else:
            b.say(context=self.context(b, path), suffix=SAVE, target=target, aggname=aggname, num=num, cat=cat, val=val)
        put = lambda v: edit(init, lambda wb: wb[t.sheet].__setitem__(target, v))
        self.finish(b, path, put(res), cell_rules(t.sheet, {target: res}))
        allv = {"sum": sum(t.values(num)), "count": len(t.rows), "average": statistics.mean(t.values(num))}[agg]
        if abs(allv - res) > 0.02:
            b.perturb("unconditional", {path: put(allv)})
        others = [x for x in {r[ci] for r in t.rows} if x != val]
        if others:
            o = [r[ni] for r in t.rows if r[ci] == others[0]]
            ov = {"sum": sum(o), "count": len(o), "average": statistics.mean(o)}[agg]
            if abs(ov - res) > 0.02:
                b.perturb("other_category", {path: put(ov)})
        b.est_steps = 6


@register
class CalcSortTable(CalcFamily):
    name = "calc_sort_table"
    skills = ["sorting", "data-tools"]
    clauses = [
        "sort the table by {col} in {dir} order, keeping each row together",
        "[reorder|arrange] the rows so that {col} goes from {dirdesc}",
        "sort all records by the {col} column ({dir})[ without touching the header row|]",
        "order the data rows by {col}, {dir}[, keeping rows intact|]",
        "rearrange the list by {col} ({dirdesc}), keeping the header in row 1",
    ]

    def build(self, p, b):
        t0 = make_table(b)
        col = b.rng.choice(t0.numeric() + t0.texts())
        t = t0
        # rebuild with a unique key column to avoid tie ambiguity
        from ..datasets import Table
        i = t.col(col)
        seen, rows = set(), []
        for r in t.rows:
            if r[i] in seen:
                continue
            seen.add(r[i])
            rows.append(r)
        t = Table(t.kind, t.sheet, t.headers, t.kinds, rows)
        desc = b.rng.random() < 0.5
        numeric = col in t.numeric()
        dirw = "descending" if desc else "ascending"
        dirdesc = ("largest to smallest" if desc else "smallest to largest") if numeric else ("Z to A" if desc else "A to Z")
        path = self.place(b)
        init = self.table_task(b, t, path)
        srt = sorted(t.rows, key=lambda r: (r[i].lower() if isinstance(r[i], str) else r[i]), reverse=desc)
        if srt == t.rows:
            srt, t.rows = srt, list(reversed(t.rows))
            init = xlsx_bytes({t.sheet: t.grid()})
            b.init_state.clear(); b._uploads.clear(); b.config.clear()
            b.put(path, init); b.open(path)
        b.say(context=self.context(b, path), suffix=SAVE, col=col, dir=dirw, dirdesc=dirdesc)
        grid = [t.headers] + srt
        self.finish(b, path, xlsx_bytes({t.sheet: grid}), cell_rules(t.sheet, grid_values(grid)))
        broken = [t.headers] + [list(r) for r in t.rows]
        keys = [r[i] for r in srt]
        for k, r in enumerate(broken[1:]):
            r[i] = keys[k]
        b.perturb("only_key_column_sorted", {path: xlsx_bytes({t.sheet: broken})})
        b.perturb("reverse_order", {path: xlsx_bytes({t.sheet: [t.headers] + srt[::-1]})})
        hdr_sorted = sorted(grid, key=lambda r: str(r[i]), reverse=desc)
        if hdr_sorted != grid:
            b.perturb("header_sorted_into_data", {path: xlsx_bytes({t.sheet: hdr_sorted})})
        b.est_steps = 6


@register
class CalcDeleteRows(CalcFamily):
    name = "calc_delete_rows"
    skills = ["row-operations", "filtering"]
    clauses = [
        "delete every row whose {cat} is \"{val}\", leaving no empty rows behind",
        "remove all {val} records ({cat} column) from the table[ so the remaining rows stay contiguous|]",
        "get rid of the rows where {cat} = {val}[; the other rows should move up|]",
        "drop all entries with {cat} \"{val}\" from the sheet without leaving gaps",
    ]

    def build(self, p, b):
        t = make_table(b, n=b.rng.randint(10, 22))
        cat = b.rng.choice(t.cats())
        ci = t.col(cat)
        vals = sorted({r[ci] for r in t.rows})
        val = b.rng.choice([x for x in vals if 1 < sum(r[ci] == x for r in t.rows) < len(t.rows)]
                           or [x for x in vals if 0 < sum(r[ci] == x for r in t.rows) < len(t.rows)] or vals)
        keep = [r for r in t.rows if r[ci] != val]
        removed = len(t.rows) - len(keep)
        path = self.place(b)
        self.table_task(b, t, path)
        b.say(context=self.context(b, path), suffix=SAVE, cat=cat, val=val)
        grid = [t.headers] + keep
        self.finish(b, path, xlsx_bytes({t.sheet: grid}), cell_rules(t.sheet, grid_values(grid, blank_rows=removed)))
        blanked = [t.headers] + [r if r[ci] != val else [None] * len(r) for r in t.rows]
        b.perturb("cleared_not_deleted", {path: xlsx_bytes({t.sheet: blanked})})
        if len(keep) > 1:
            b.perturb("one_too_many_deleted", {path: xlsx_bytes({t.sheet: [t.headers] + keep[:-1]})})
        if removed > 1:
            first = [j for j, x in enumerate(t.rows) if x[ci] == val][0]
            b.perturb("only_first_match_deleted", {path: xlsx_bytes({t.sheet: [t.headers] + [r for k, r in enumerate(t.rows) if k != first]})})
        b.est_steps = 4 + 2 * removed if removed < 4 else 10


@register
class CalcLookupFill(CalcFamily):
    name = "calc_lookup_fill"
    skills = ["lookup", "cross-sheet", "formulas"]
    clauses = [
        "fill the empty {col} column on the {sheet} sheet using the price list on the {ref} sheet",
        "look up each product's price from the {ref} sheet and enter it in the {col} column of {sheet}",
        "complete column {letter} ({col}) of {sheet} with the matching prices from {ref}[, e.g. with VLOOKUP|]",
        "using the table on sheet {ref}, populate {col} for every row on {sheet}",
    ]

    def build(self, p, b):
        rng, v = b.rng, b.v
        prods = v.products(rng.randint(5, 9))
        prices = {pp: round(rng.uniform(2, 300), 2) for pp in prods}
        n = rng.randint(8, 18)
        sheet = rng.choice(["Orders", "Requests", "Sheet1"])
        ref = rng.choice(["Prices", "Price List", "Catalog"])
        col = rng.choice(["Unit Price", "Price", "List Price"])
        base = rng.randint(100, 900)
        rows = [[f"R-{base + i}", rng.choice(prods), rng.randint(1, 25), None] for i in range(n)]
        headers = ["Request", "Product", "Qty", col]
        reft = [["Product", "Price"]] + sorted([[k, vv] for k, vv in prices.items()], key=lambda x: rng.random())
        path = self.place(b)
        init = xlsx_bytes({sheet: [headers] + rows, ref: reft})
        b.put(path, init)
        b.open(path)
        b.say(context=self.context(b, path), suffix=SAVE, col=col, sheet=sheet, ref=ref, letter="D")
        filled = [[r[0], r[1], r[2], prices[r[1]]] for r in rows]
        exp = {f"D{i + 2}": r[3] for i, r in enumerate(filled)}
        self.finish(b, path, xlsx_bytes({sheet: [headers] + filled, ref: reft}), cell_rules(sheet, exp))
        bad = [list(r) for r in filled]
        bad[-1][3] = None
        b.perturb("last_row_missing", {path: xlsx_bytes({sheet: [headers] + bad, ref: reft})})
        shifted = [[r[0], r[1], r[2], reft[1 + (k % (len(reft) - 1))][1]] for k, r in enumerate(rows)]
        if shifted != filled:
            b.perturb("misaligned_lookup", {path: xlsx_bytes({sheet: [headers] + shifted, ref: reft})})
        b.est_steps = 8


NUMFMT = {
    "currency": ("[a currency format with two decimals|currency with 2 decimal places|a currency format showing cents]",
                 r"[$€£]|\[\$|CUR", "[$$-409]#,##0.00"),
    "two_decimals": ("[a number format with exactly two decimal places|two decimal places|fixed 2-decimal numbers]",
                     r"^(#,##)?0\.00$", "0.00"),
    "thousands": ("[a number format with a thousands separator and no decimals|thousands separators (no decimals)]",
                  r"^#,##0$", "#,##0"),
    "percent": ("[percentage format|a percent format with no decimals|percentages]", r"%", "0%"),
}


@register
class CalcNumberFormat(CalcFamily):
    name = "calc_number_format"
    skills = ["formatting", "number-formats"]
    clauses = [
        "format the {col} values ({rng_}) with {fmt}",
        "apply {fmt} to the cells {rng_} in the {col} column",
        "change the number format of {rng_} to {fmt}",
        "make the {col} column (cells {rng_}) display as {fmt}",
    ]

    def build(self, p, b):
        kind = b.rng.choice(list(NUMFMT))
        if kind == "percent":
            from ..datasets import Table
            t = make_table(b, kind="projects")
            t.headers = t.headers + ["Share Used"]
            t.kinds = t.kinds + ["money"]
            for r in t.rows:
                r.append(round(r[4] / r[3], 4))
            colname = "Share Used"
        else:
            t = make_table(b, kind=b.rng.choice(["sales", "staff", "inventory", "expenses", "projects"]))
            colname = b.rng.choice([c for c in t.numeric() if c != "Years"] or t.numeric())
        ci = t.col(colname) + 1
        L = get_column_letter(ci)
        last = len(t.rows) + 1
        path = self.place(b)
        init = self.table_task(b, t, path)
        fmtdesc, regex, code = NUMFMT[kind]
        b.say(context=self.context(b, path), suffix=SAVE, col=colname, rng_=f"{L}2:{L}{last}", fmt=fmtdesc)
        from ..grammar import expand
        b.instruction = expand(b.instruction, b.rng)
        rules = [{"type": "check_cell", "sheet_idx": "RN" + t.sheet, "coordinate": f"{L}{r}",
                  "props": {"number_format": {"method": "re", "ref": regex},
                            "value": vrule(t.rows[r - 2][ci - 1])}} for r in range(2, last + 1)]

        def fmt(upto, code_=code):
            def f(wb):
                for r in range(2, upto + 1):
                    wb[t.sheet][f"{L}{r}"].number_format = code_
            return f
        self.finish(b, path, edit(init, fmt(last)), rules)
        b.perturb("half_formatted", {path: edit(init, fmt(1 + len(t.rows) // 2))})
        wrong = {"currency": "0.00", "two_decimals": "0.000", "thousands": "0.00", "percent": "0.00"}[kind]
        b.perturb("wrong_format", {path: edit(init, fmt(last, wrong))})
        b.est_steps = 6


@register
class CalcHeaderStyle(CalcFamily):
    name = "calc_header_style"
    skills = ["formatting", "fonts"]
    clauses = [
        "make the header row (row 1) bold{sz}",
        "bold every column heading in row 1{sz}",
        "format the titles in the first row as bold{sz}",
        "set the header cells {rng_} to bold{sz}",
    ]

    def build(self, p, b):
        t = make_table(b)
        size = b.rng.choice([None, 12, 14, 16])
        n = len(t.headers)
        path = self.place(b)
        init = self.table_task(b, t, path)
        sz = f" and set their font size to {size} pt" if size else ""
        b.say(context=self.context(b, path), suffix=SAVE, sz=sz, rng_=f"A1:{get_column_letter(n)}1")
        rules = []
        for c in range(1, n + 1):
            props = {"font_bold": {"method": "eq", "ref": True}}
            if size:
                props["font_size"] = {"method": "eq", "ref": float(size)}
            rules.append({"type": "check_cell", "sheet_idx": "RN" + t.sheet, "coordinate": cell(c, 1), "props": props})
        rules.append({"type": "check_cell", "sheet_idx": "RN" + t.sheet, "coordinate": "A2",
                      "props": {"font_bold": {"method": "ne", "ref": True}}})

        def style(cols, row=1, sz_=size):
            def f(wb):
                for c in cols:
                    wb[t.sheet][cell(c, row)].font = Font(bold=True, size=sz_ or 10)
            return f
        self.finish(b, path, edit(init, style(range(1, n + 1))), rules)
        b.perturb("partial_header", {path: edit(init, style(range(1, n)))})
        b.perturb("styled_wrong_row", {path: edit(init, style(range(1, n + 1), row=2))})
        if size:
            b.perturb("wrong_size", {path: edit(init, style(range(1, n + 1), sz_=size + 2))})
        b.perturb("whole_sheet_bold", {path: edit(init, lambda wb: [setattr(c, "font", Font(bold=True, size=size or 10)) for row in wb[t.sheet].iter_rows() for c in row])})
        b.est_steps = 4 if not size else 6


@register
class CalcSheetRenameAdd(CalcFamily):
    name = "calc_sheet_rename_add"
    skills = ["sheets", "workbook-structure"]
    clauses = [
        "rename the sheet \"{old}\" to \"{new}\" and add a new empty sheet named \"{add}\" after it",
        "change the tab name {old} to {new}, then insert another sheet called {add} at the end",
        "the first sheet should be called \"{new}\" instead of \"{old}\"; also create a second sheet \"{add}\"",
        "give sheet {old} the name {new} and append a blank sheet named {add}",
    ]

    def build(self, p, b):
        t = make_table(b)
        old = t.sheet
        new = b.rng.choice([f"{b.v.one('region')} {b.rng.choice(['Data', 'Q1', 'Q2', 'Q3', 'Q4', 'FY'])}",
                            f"{b.v.one('project')} {b.rng.choice(['2024', '2025', '2026', 'Main'])}"])
        add = b.rng.choice(["Notes", "Summary", "Archive", "Charts", "Review", "Pivot", "Draft", "Backup"])
        path = self.place(b)
        self.table_task(b, t, path)
        b.say(context=self.context(b, path), suffix=SAVE, old=old, new=new, add=add)
        good = xlsx_bytes({new: t.grid(), add: []})
        gold = b.gold("gold.xlsx", good)
        b.oracle(path, good)
        b.evaluator = {"postconfig": lo_save_postconfig(lo_window(path)), "func": "compare_table",
                       "result": vm_file(path), "expected": local_file(gold),
                       "options": {"rules": [{"type": "sheet_name"},
                                             {"type": "check_cell", "sheet_idx": "RN" + new, "coordinate": "A2",
                                              "props": {"value": vrule(t.rows[0][0])}}]}}
        vm_oracle_lo_roundtrip(b, path)
        b.perturb("rename_only", {path: xlsx_bytes({new: t.grid()})})
        b.perturb("added_first", {path: xlsx_bytes({add: [], new: t.grid()})})
        b.perturb("typo", {path: xlsx_bytes({new.lower(): t.grid(), add: []})})
        b.est_steps = 7


@register
class CalcFreezePanes(CalcFamily):
    name = "calc_freeze_panes"
    skills = ["view-settings", "freeze-panes"]
    ext_metrics = True
    clauses = [
        "freeze {what} so {it_stays} visible while scrolling",
        "lock {what} in place when scrolling",
        "set up frozen panes so that {what} {is_are} always visible",
        "keep {what} on screen while scrolling by freezing {it_them}",
    ]
    OPTS = [(1, 0, "the header row"), (0, 1, "the first column"), (1, 1, "both the header row and the first column"),
            (2, 0, "the first two rows"), (1, 2, "the top row and the first two columns")]

    def build(self, p, b):
        t = make_table(b, n=b.rng.randint(20, 30))
        rows, cols, what = b.rng.choice(self.OPTS)
        path = self.place(b)
        init = self.table_task(b, t, path)
        plural = rows + cols > 1
        b.say(context=self.context(b, path), suffix=SAVE, what=what, it_stays="they stay" if plural else "it stays",
              is_are="are" if plural else "is", it_them="them" if plural else "it")
        b.oracle(path, edit(init, lambda wb: setattr(wb[t.sheet], "freeze_panes", cell(cols + 1, rows + 1))))
        b.evaluator = {"postconfig": lo_save_postconfig(lo_window(path)), "func": "cua22_xlsx_freeze",
                       "result": vm_file(path), "expected": {"type": "rule", "rules": {"sheet": t.sheet, "rows": rows, "cols": cols}}}
        vm_oracle_lo_roundtrip(b, path, convert=False)
        alt = [o for o in self.OPTS if (o[0], o[1]) != (rows, cols)]
        r2, c2, _ = b.rng.choice(alt)
        b.perturb("wrong_split", {path: edit(init, lambda wb: setattr(wb[t.sheet], "freeze_panes", cell(c2 + 1, r2 + 1)))})
        b.est_steps = 4


@register
class CalcSplitNames(CalcFamily):
    name = "calc_split_names"
    skills = ["text-functions", "data-cleaning"]
    clauses = [
        "split the \"{src}\" column (written as \"Last, First\") into \"First Name\" in column {c1} and \"Last Name\" in column {c2}",
        "column A holds names like \"Last, First\"; put the first names in {c1} and last names in {c2}, with headers First Name and Last Name",
        "separate each {src} into a First Name column ({c1}) and a Last Name column ({c2})[ and add those two headers|]",
        "fill {c1} with first names and {c2} with last names taken from the {src} column, using the headers First Name / Last Name",
    ]

    def build(self, p, b):
        n = b.rng.randint(8, 18)
        names = [(b.v.one("first"), b.v.one("last")) for _ in range(n)]
        src = b.rng.choice(["Name", "Full Name", "Contact"])
        extra_h = b.rng.choice(["Email Opt-in", "Team", "Badge"])
        extra = {"Email Opt-in": ["Yes", "No"], "Team": ["Blue", "Green", "Red"], "Badge": ["A", "B", "C"]}[extra_h]
        rows = [[f"{l}, {f}", b.rng.choice(extra)] for f, l in names]
        sheet = b.rng.choice(["Contacts", "People", "Sheet1"])
        path = self.place(b)
        init = xlsx_bytes({sheet: [[src, extra_h]] + rows})
        b.put(path, init)
        b.open(path)
        b.say(context=self.context(b, path), suffix=SAVE, src=src, c1="C", c2="D")
        good = [[src, extra_h, "First Name", "Last Name"]] + [[r[0], r[1], f, l] for r, (f, l) in zip(rows, names)]
        exp = {}
        for i, row in enumerate(good):
            exp[f"C{i + 1}"] = row[2]
            exp[f"D{i + 1}"] = row[3]
        self.finish(b, path, xlsx_bytes({sheet: good}), cell_rules(sheet, exp))
        swapped = [g[:2] + [g[3], g[2]] if i else g for i, g in enumerate(good)]
        b.perturb("swapped", {path: xlsx_bytes({sheet: swapped})})
        spaced = [g[:2] + [" " + g[2], g[3]] if i else g for i, g in enumerate(good)]
        b.perturb("leading_space", {path: xlsx_bytes({sheet: spaced})})
        b.est_steps = 9


@register
class CalcBuildEmail(CalcFamily):
    name = "calc_build_email"
    skills = ["text-functions", "concatenation"]
    clauses = [
        "fill column {col} (header \"Email\") with addresses of the form firstname.lastname@{dom} in lowercase",
        "create an Email column in {col}: lowercase first name, a dot, lowercase last name, then @{dom}",
        "generate an email for every person in column {col} following first.last@{dom} (all lowercase), header Email",
        "in column {col} build each person's address as <first>.<last>@{dom}, all lower case, under the heading Email",
    ]

    def build(self, p, b):
        from ..vocab import DOMAINS
        n = b.rng.randint(8, 18)
        people = [(b.v.one("first"), b.v.one("last")) for _ in range(n)]
        dom = b.rng.choice(DOMAINS)
        dept = b.v.some("dept", 3)
        rows = [[f, l, b.rng.choice(dept)] for f, l in people]
        sheet = b.rng.choice(["Directory", "Team", "Sheet1"])
        path = self.place(b)
        init = xlsx_bytes({sheet: [["First", "Last", "Department"]] + rows})
        b.put(path, init)
        b.open(path)
        b.say(context=self.context(b, path), suffix=SAVE, col="D", dom=dom)
        emails = [f"{f.lower()}.{l.lower()}@{dom}" for f, l in people]
        exp = {"D1": "Email"}
        exp.update({f"D{i + 2}": e for i, e in enumerate(emails)})
        good = [["First", "Last", "Department", "Email"]] + [r + [e] for r, e in zip(rows, emails)]
        self.finish(b, path, xlsx_bytes({sheet: good}), cell_rules(sheet, exp))
        b.perturb("not_lowercase", {path: xlsx_bytes({sheet: [good[0]] + [r[:3] + [f"{r[0]}.{r[1]}@{dom}"] for r in rows]})})
        b.perturb("no_dot", {path: xlsx_bytes({sheet: [good[0]] + [r[:3] + [f"{r[0].lower()}{r[1].lower()}@{dom}"] for r in rows]})})
        b.est_steps = 6


@register
class CalcFillIds(CalcFamily):
    name = "calc_fill_ids"
    skills = ["fill-series", "text-functions"]
    clauses = [
        "fill the empty ID column with {pre}{first} for the first row, {pre}{second} for the second, and so on",
        "number the rows in column A as {pre}{first}, {pre}{second}, ... down to the last record",
        "give every record an ID in column A, starting at {pre}{first} and increasing by one each row[ (keep the zero padding)|]",
        "complete column A with sequential identifiers {pre}{first}, {pre}{second}, {pre}{third}, ...",
    ]

    def build(self, p, b):
        t = make_table(b)
        pre = b.rng.choice(["ID-", "REC-", "T", "#", "A-", "N"])
        width = b.rng.choice([3, 4])
        start = b.rng.choice([1, 1, 10, 100, 500])
        ids = [f"{pre}{str(start + i).zfill(width)}" for i in range(len(t.rows))]
        headers = ["ID"] + t.headers
        rows0 = [[None] + r for r in t.rows]
        path = self.place(b)
        init = xlsx_bytes({t.sheet: [headers] + rows0})
        b.put(path, init)
        b.open(path)
        b.say(context=self.context(b, path), suffix=SAVE, pre=pre, first=ids[0][len(pre):], second=ids[1][len(pre):],
              third=ids[2][len(pre):] if len(ids) > 2 else "")
        good = [headers] + [[i] + r for i, r in zip(ids, t.rows)]
        exp = {f"A{k + 2}": i for k, i in enumerate(ids)}
        self.finish(b, path, xlsx_bytes({t.sheet: good}), cell_rules(t.sheet, exp))
        nopad = [headers] + [[f"{pre}{start + k}"] + r for k, r in enumerate(t.rows)]
        if nopad != good:
            b.perturb("lost_padding", {path: xlsx_bytes({t.sheet: nopad})})
        b.perturb("off_by_one", {path: xlsx_bytes({t.sheet: [headers] + [[f"{pre}{str(start + k + 1).zfill(width)}"] + r for k, r in enumerate(t.rows)]})})
        b.est_steps = 5


@register
class CalcExportCsv(CalcFamily):
    name = "calc_export_csv"
    skills = ["file-formats", "save-as", "file-operations"]
    vm_oracle_kind = "file"
    clauses = [
        "save a copy of the sheet as a CSV file at {out}",
        "export the data to comma-separated values, saved as {out}",
        "[create|write] {out} as a CSV version of this spreadsheet",
        "use Save As to store the table in CSV format under {out}[, keeping the workbook open is fine|]",
    ]

    def build(self, p, b):
        t = make_table(b, kind=b.rng.choice(["grades", "staff", "projects"]))
        path = self.place(b)
        self.table_task(b, t, path)
        import os
        out = os.path.join(os.path.dirname(path), os.path.splitext(os.path.basename(path))[0] + b.rng.choice(["", "_export", "-csv"]) + ".csv")
        b.say(context=self.context(b, path), out=out)
        good = csv_bytes(t.grid())
        gold = b.gold("gold.csv", good)
        b.oracle(out, good)
        b.evaluator = {"func": "compare_csv", "result": vm_file(out), "expected": local_file(gold), "options": {"strict": False}}
        vm_oracle_upload(b)
        b.perturb("semicolon_delimited", {out: csv_bytes(t.grid(), delim=";")})
        b.perturb("missing_last_row", {out: csv_bytes(t.grid()[:-1])})
        b.perturb("no_header", {out: csv_bytes(t.grid()[1:])})
        b.est_steps = 7


@register
class CalcSummaryTable(CalcFamily):
    name = "calc_summary_table"
    skills = ["pivot", "aggregation", "multi-step"]
    clauses = [
        "on a new sheet named \"Summary\", list each {cat} (sorted A to Z) in column A with the total {num} next to it in column B; use the headers \"{cat}\" and \"Total {num}\" in row 1",
        "build a summary on a new sheet called Summary: one row per {cat} in alphabetical order, column B holding the sum of {num}, headers {cat} / Total {num}",
        "add a sheet \"Summary\" that totals {num} by {cat}: column A the {cat} names (A-Z), column B the totals, with row 1 headers \"{cat}\" and \"Total {num}\"",
        "summarise {num} per {cat} on a new Summary sheet (alphabetical order, headers {cat} and Total {num})",
    ]

    def build(self, p, b):
        t = make_table(b, n=b.rng.randint(12, 26))
        cat = b.rng.choice(t.cats())
        num = b.rng.choice(t.numeric())
        ci, ni = t.col(cat), t.col(num)
        groups: Dict[str, float] = {}
        for r in t.rows:
            groups[r[ci]] = groups.get(r[ci], 0) + r[ni]
        keys = sorted(groups)
        summ = [[cat, f"Total {num}"]] + [[k, round(groups[k], 2)] for k in keys]
        path = self.place(b)
        self.table_task(b, t, path)
        b.say(context=self.context(b, path), suffix=SAVE, cat=cat, num=num)
        self.finish(b, path, xlsx_bytes({t.sheet: t.grid(), "Summary": summ}),
                    cell_rules("Summary", grid_values(summ, blank_rows=1)))
        b.perturb("unsorted", {path: xlsx_bytes({t.sheet: t.grid(), "Summary": [summ[0]] + summ[1:][::-1]})} if len(keys) > 1 else {path: xlsx_bytes({t.sheet: t.grid()})})
        cnt = [[cat, f"Total {num}"]] + [[k, sum(1 for r in t.rows if r[ci] == k)] for k in keys]
        b.perturb("counts_not_sums", {path: xlsx_bytes({t.sheet: t.grid(), "Summary": cnt})})
        b.perturb("missing_group", {path: xlsx_bytes({t.sheet: t.grid(), "Summary": summ[:-1]})})
        b.est_steps = 14


@register
class CalcAppendRecords(CalcFamily):
    name = "calc_append_records"
    skills = ["data-entry", "editing"]
    clauses = [
        "add the following {nrec} at the bottom of the table: {recs}",
        "append {nrec} directly below the last row: {recs}",
        "enter the following new {nrec} after the existing data — {recs}",
        "the table is missing {nrec}; add them as new rows at the end: {recs}",
    ]

    def build(self, p, b):
        t = make_table(b, kind=b.rng.choice(["staff", "grades", "projects", "inventory"]))
        k = b.rng.randint(1, 3)
        t2 = make_table(b, kind=t.kind, n=k)
        new = t2.rows
        if t.kind == "inventory":
            for r in new:
                r[0] = r[0] + "9"
        path = self.place(b)
        init = self.table_task(b, t, path)

        def fmt(r):
            return "(" + ", ".join(f"{h}: {x}" for h, x in zip(t.headers, r)) + ")"
        recs = "; ".join(fmt(r) for r in new)
        b.say(context=self.context(b, path), suffix=SAVE, nrec="record" if k == 1 else f"{k} records", recs=recs)
        good = t.grid() + new
        exp = grid_values(new, top=len(t.rows) + 2, blank_rows=1)
        exp["A1"] = t.headers[0]
        exp[f"A{len(t.rows) + 1}"] = t.rows[-1][0]
        self.finish(b, path, xlsx_bytes({t.sheet: good}), cell_rules(t.sheet, exp))
        b.perturb("inserted_at_top", {path: xlsx_bytes({t.sheet: [t.headers] + new + t.rows})})
        bad = [list(r) for r in new]
        j = next(i for i, kk in enumerate(t.kinds) if kk in ("int", "money"))
        bad[0][j] = bad[0][j] + 1
        b.perturb("typo_in_number", {path: xlsx_bytes({t.sheet: t.grid() + bad})})
        b.perturb("overwrote_last_row", {path: xlsx_bytes({t.sheet: t.grid()[:-1] + new})})
        b.est_steps = 3 + 2 * k * len(t.headers) // 3


@register
class CalcMergeTitle(CalcFamily):
    name = "calc_merge_title"
    skills = ["row-operations", "merge-cells", "formatting"]
    clauses = [
        "insert a new row above the table and put the title \"{title}\" in it, merged across columns A to {last}",
        "add a title row at the very top reading \"{title}\", with cells A1:{last}1 merged",
        "push the table down one row and write \"{title}\" in a merged A1:{last}1 heading",
        "give the sheet a merged title \"{title}\" spanning A1 through {last}1 in a newly inserted first row",
    ]

    def build(self, p, b):
        t = make_table(b)
        title = b.rng.choice([f"{b.v.one('company')} {t.sheet} {b.rng.randint(2023, 2027)}",
                              f"{t.kind.capitalize()} overview - {b.v.one('city')}",
                              f"Q{b.rng.randint(1, 4)} {t.kind} report"])
        last = get_column_letter(len(t.headers))
        path = self.place(b)
        self.table_task(b, t, path)
        b.say(context=self.context(b, path), suffix=SAVE, title=title, last=last)

        def merged(wb):
            wb[t.sheet].merge_cells(f"A1:{last}1")
        good = xlsx_bytes({t.sheet: [[title]] + t.grid()}, mutate=merged)
        rules = [{"type": "check_cell", "sheet_idx": "RN" + t.sheet, "coordinate": "A1",
                  "props": {"value": vrule(title), "merged_range": {"method": "eq", "ref": f"A1:{last}1"}}}]
        rules += cell_rules(t.sheet, {"A2": t.headers[0], f"{last}2": t.headers[-1], f"A{len(t.rows) + 2}": t.rows[-1][0]})
        self.finish(b, path, good, rules)
        b.perturb("not_merged", {path: xlsx_bytes({t.sheet: [[title]] + t.grid()})})
        b.perturb("overwrote_header", {path: xlsx_bytes({t.sheet: [[title]] + t.grid()[1:]}, mutate=merged)})
        b.est_steps = 7


@register
class CalcRemoveDuplicates(CalcFamily):
    name = "calc_remove_duplicates"
    skills = ["data-cleaning", "row-operations"]
    clauses = [
        "some rows are exact duplicates; delete the repeated copies so each record appears once, keeping the first occurrence and leaving no blank rows",
        "remove duplicate rows from the table (keep the first copy of each, no empty rows left behind)",
        "clean up the sheet by deleting rows that repeat an earlier row exactly",
        "de-duplicate the records: every row should be unique, original order kept, no gaps",
    ]

    def build(self, p, b):
        t = make_table(b, n=b.rng.randint(8, 16))
        rows = [list(r) for r in t.rows]
        ndup = b.rng.randint(2, 4)
        dup_rows = list(rows)
        for _ in range(ndup):
            src = b.rng.choice(rows)
            lo = dup_rows.index(src) + 1
            dup_rows.insert(b.rng.randint(lo, max(lo, len(dup_rows) - 1)), list(src))
        path = self.place(b)
        init = xlsx_bytes({t.sheet: [t.headers] + dup_rows})
        b.put(path, init)
        b.open(path)
        b.say(context=self.context(b, path), suffix=SAVE)
        uniq = []
        for r in dup_rows:
            if r not in uniq:
                uniq.append(r)
        grid = [t.headers] + uniq
        self.finish(b, path, xlsx_bytes({t.sheet: grid}), cell_rules(t.sheet, grid_values(grid, blank_rows=len(dup_rows) - len(uniq))))
        blanks = [t.headers] + [r if dup_rows.index(r) == k else [None] * len(r) for k, r in enumerate(dup_rows)]
        trimmed = list(blanks)
        while trimmed and all(x is None for x in trimmed[-1]):
            trimmed.pop()
        if trimmed != grid:
            b.perturb("blanked_not_deleted", {path: xlsx_bytes({t.sheet: blanks})})
        last_kept = []
        for r in reversed(dup_rows):
            if r not in last_kept:
                last_kept.insert(0, r)
        if last_kept != uniq:
            b.perturb("kept_last_occurrence", {path: xlsx_bytes({t.sheet: [t.headers] + last_kept})})
        b.perturb("one_dup_left", {path: xlsx_bytes({t.sheet: [t.headers] + uniq + [uniq[0]]})})
        b.est_steps = 4 + 2 * ndup


@register
class CalcIfFlag(CalcFamily):
    name = "calc_if_flag"
    skills = ["formulas", "conditional-logic"]
    clauses = [
        "add a column \"{h}\" in {col} that says \"{yes}\" when {num} is {cmpw} {thr} and \"{no}\" otherwise",
        "in column {col} (header {h}), mark each row \"{yes}\" if its {num} is {cmpw} {thr}, else \"{no}\"",
        "flag rows with {num} {cmpw} {thr}: write {yes}/{no} into a new {h} column ({col})",
        "create the {h} column in {col} using an IF: \"{yes}\" for {num} {cmpw} {thr}, otherwise \"{no}\"",
    ]

    def build(self, p, b):
        t = make_table(b)
        num = b.rng.choice(t.numeric())
        ni = t.col(num)
        vals = sorted(t.values(num))
        thr = vals[len(vals) // 2]
        if isinstance(thr, float):
            thr = round(thr, 2)
        cmp_ = b.rng.choice([">=", "<="])
        cmpw = {">=": "greater than or equal to", "<=": "less than or equal to"}[cmp_]
        h, yes, no = b.rng.choice([("Flag", "Yes", "No"), ("Level", "High", "Low"), ("Check", "OK", "Review"),
                                    ("Band", "Above", "Below")])
        if cmp_ == "<=" and h == "Level":
            yes, no = "Low", "High"
        col = get_column_letter(len(t.headers) + 1)
        path = self.place(b)
        init = self.table_task(b, t, path)
        b.say(context=self.context(b, path), suffix=SAVE, h=h, col=col, yes=yes, no=no, num=num, cmpw=cmpw, thr=thr)
        f = (lambda x: x >= thr) if cmp_ == ">=" else (lambda x: x <= thr)
        flags = [yes if f(r[ni]) else no for r in t.rows]
        exp = {f"{col}1": h}
        exp.update({f"{col}{i + 2}": v for i, v in enumerate(flags)})

        def put(fl):
            def g(wb):
                wb[t.sheet][f"{col}1"] = h
                for i, v in enumerate(fl):
                    wb[t.sheet][f"{col}{i + 2}"] = v
            return edit(init, g)
        self.finish(b, path, put(flags), cell_rules(t.sheet, exp))
        strict = [yes if ((r[ni] > thr) if cmp_ == ">=" else (r[ni] < thr)) else no for r in t.rows]
        if strict != flags:
            b.perturb("strict_comparison", {path: put(strict)})
        b.perturb("inverted", {path: put([no if x == yes else yes for x in flags])})
        b.est_steps = 6


@register
class CalcFindReplace(CalcFamily):
    name = "calc_find_replace"
    skills = ["find-replace", "editing"]
    clauses = [
        "replace every \"{old}\" in the {cat} column with \"{new}\"",
        "the {cat} value {old} has been renamed to {new}; update all matching cells",
        "change all occurrences of {old} to {new} in column {letter}",
        "use find & replace so that no cell in {cat} says \"{old}\" anymore — it should read \"{new}\"",
    ]

    def build(self, p, b):
        t = make_table(b)
        cat = b.rng.choice(t.cats())
        ci = t.col(cat)
        old = b.rng.choice(sorted({r[ci] for r in t.rows}))
        new = b.rng.choice([f"{old} Group", f"New {old}", b.v.one("region") + " Zone", old.upper() if len(old) > 3 else old + "X"])
        if new == old:
            new = old + " 2"
        path = self.place(b)
        self.table_task(b, t, path)
        b.say(context=self.context(b, path), suffix=SAVE, old=old, new=new, cat=cat, letter=get_column_letter(ci + 1))
        good = [t.headers] + [[new if (j == ci and x == old) else x for j, x in enumerate(r)] for r in t.rows]
        self.finish(b, path, xlsx_bytes({t.sheet: good}), cell_rules(t.sheet, grid_values(good)))
        firstonly, done = [t.headers], False
        for r in t.rows:
            if r[ci] == old and not done:
                firstonly.append([new if j == ci else x for j, x in enumerate(r)])
                done = True
            else:
                firstonly.append(list(r))
        if firstonly != good:
            b.perturb("first_only", {path: xlsx_bytes({t.sheet: firstonly})})
        b.perturb("partial_word", {path: xlsx_bytes({t.sheet: [t.headers] + [[(new + " ") if (j == ci and x == old) else x for j, x in enumerate(r)] for r in t.rows]})})
        b.est_steps = 5
