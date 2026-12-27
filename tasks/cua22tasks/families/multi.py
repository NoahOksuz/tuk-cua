"""Multi-application families (cross-app data movement). EvoCUA's other weak spot."""
from __future__ import annotations

import json
import os
import statistics

from ..core import (HOME, Builder, Family, lo_save_postconfig, lo_window, local_file, register, rule, vm_file,
                    vm_oracle_lo_roundtrip, vm_oracle_upload)
from ..datasets import make_table
from ..files import csv_bytes, docx_bytes, paragraph, pptx_bytes, synth_image, xlsx_bytes
from ..grammar import join_and
from .calc import cell_rules, grid_values
from .office import _tiny_pdf
from .web import F, STATE, URL, WebFamily, chrome_steps, eq


class MultiFamily(Family):
    domain = "multi_apps"


def _dir(b):
    return b.rng.choice([HOME + "/Desktop", HOME + "/Documents"])


@register
class CsvToXlsxTotal(MultiFamily):
    name = "multi_csv_to_xlsx_total"
    apps = ["file_manager", "libreoffice_calc"]
    skills = ["file-formats", "formulas", "save-as"]
    vm_oracle_kind = "file"
    clauses = [
        "open {csv} in LibreOffice Calc, add a row at the bottom with \"Total\" in column A and the sum of {num} in column {L}, and save it as an Excel workbook at {out}",
        "turn {csv} into {out}: same data plus a final row labelled Total that sums the {num} column (column {L})",
        "using Calc, load {csv}, append a Total row (label in A, sum of {num} under {L}) and save as xlsx to {out}",
        "I need {out} — the contents of {csv} with an extra last row: 'Total' and the {num} sum in column {L}",
    ]

    def build(self, p, b):
        t = make_table(b, kind=b.rng.choice(["grades", "staff", "projects"]))
        num = b.rng.choice(t.numeric())
        L = chr(ord("A") + t.col(num))
        d = _dir(b)
        stem = b.v.filename("csv").rsplit(".", 1)[0]
        csvp, out = f"{d}/{stem}.csv", f"{d}/{stem}{b.rng.choice(['', '_total', '-summary'])}.xlsx"
        b.put(csvp, csv_bytes(t.grid()))
        b.launch(["nautilus", d])
        b.sleep(2)
        b.say(csv=csvp, out=out, num=num, L=L)
        total = sum(t.values(num))
        last = len(t.rows) + 2
        good = t.grid() + [["Total"] + [None] * (t.col(num) - 1) + [total]]
        b.oracle(out, xlsx_bytes({stem: good}))
        exp = {f"A{last}": "Total", f"{L}{last}": total, "A1": t.headers[0], f"A{last - 1}": t.rows[-1][0]}
        b.evaluator = {"func": "compare_table", "result": vm_file(out), "options": {"rules": [
            {"type": "check_cell", "sheet_idx": 0, "coordinate": c, "props": {"value": {"method": "approx:0.01", "ref": float(v)} if isinstance(v, (int, float)) else {"method": "eq", "ref": v}}}
            for c, v in exp.items()]}}
        vm_oracle_upload(b)
        b.perturb("csv_saved_with_xlsx_name", {out: csv_bytes(good)})
        b.perturb("total_off", {out: xlsx_bytes({stem: t.grid() + [["Total"] + [None] * (t.col(num) - 1) + [total - t.rows[-1][t.col(num)]]]})})
        b.est_steps = 12


@register
class XlsxToDocxFill(MultiFamily):
    name = "multi_xlsx_to_docx_fill"
    apps = ["libreoffice_calc", "libreoffice_writer"]
    skills = ["cross-app", "aggregation", "editing"]
    vm_oracle_kind = "lo_roundtrip"
    clauses = [
        "fill in the placeholders in {doc} using the data in {xls}: replace [TOTAL] with the total {num} and [TOP] with the {cat} that has the highest total {num}",
        "complete {doc}: [TOTAL] should become the sum of {num} from {xls}, and [TOP] the {cat} with the largest {num} total",
        "update the report {doc} from the spreadsheet {xls} — put the overall {num} total where it says [TOTAL] and the best {cat} by {num} where it says [TOP]",
        "use {xls} to replace the two placeholders in {doc} ([TOTAL] = total {num}, [TOP] = top {cat} by total {num})",
    ]

    def build(self, p, b):
        t = make_table(b, kind=b.rng.choice(["sales", "staff", "projects", "inventory"]))
        num = b.rng.choice([c for c in t.numeric() if c not in ("Unit Price", "Unit Cost")] or t.numeric())
        cat = b.rng.choice(t.cats())
        ci, ni = t.col(cat), t.col(num)
        tot = {}
        for r in t.rows:
            tot[r[ci]] = tot.get(r[ci], 0) + r[ni]
        top = max(tot, key=lambda k: (tot[k], k))
        if list(tot.values()).count(tot[top]) > 1:
            t.rows[0][ni] += 1
            tot[t.rows[0][ci]] += 1
            top = max(tot, key=lambda k: tot[k])
        total = sum(r[ni] for r in t.rows)
        total_s = f"{total:.2f}" if isinstance(total, float) and not float(total).is_integer() else str(int(total))
        d = _dir(b)
        xls, doc = f"{d}/{b.v.filename('xlsx')}", f"{d}/{b.v.filename('docx', '_report')}"
        b.put(xls, xlsx_bytes({t.sheet: t.grid()}))
        lines = [f"{b.v.one('topic').title()} report", f"Prepared for {b.v.person()}.",
                 f"The total {num.lower()} this period was [TOTAL].", f"The leading {cat.lower()} was [TOP].",
                 paragraph(b.rng, b.v, 2)]
        init = docx_bytes([{"p": x} for x in lines])
        b.put(doc, init)
        b.open(xls)
        b.open(doc)
        b.say(doc=doc, xls=xls, num=num, cat=cat)
        good_lines = [x.replace("[TOTAL]", total_s).replace("[TOP]", top) for x in lines]
        good = docx_bytes([{"p": x} for x in good_lines])
        gold = b.gold("gold.docx", good)
        b.oracle(doc, good)
        b.evaluator = {"postconfig": lo_save_postconfig(lo_window(doc)), "func": "compare_docx_files",
                       "result": vm_file(doc), "expected": local_file(gold)}
        vm_oracle_lo_roundtrip(b, doc)
        wrong_top = min(tot, key=lambda k: tot[k])
        if wrong_top != top:
            b.perturb("wrong_top", {doc: docx_bytes([{"p": x.replace("[TOTAL]", total_s).replace("[TOP]", wrong_top)} for x in lines])})
        b.perturb("placeholder_left", {doc: docx_bytes([{"p": x.replace("[TOTAL]", total_s)} for x in lines])})
        b.perturb("brackets_kept", {doc: docx_bytes([{"p": x.replace("[TOTAL]", f"[{total_s}]").replace("[TOP]", top)} for x in lines])})
        b.est_steps = 16


@register
class WebTableToCalc(MultiFamily, WebFamily):
    name = "multi_web_table_to_calc"
    domain = "multi_apps"
    apps = ["chrome", "libreoffice_calc"]
    skills = ["cross-app", "data-entry", "reading"]
    vm_oracle_kind = "file"
    clauses = [
        "copy the price table from the web page into a new spreadsheet (headers in row 1, starting at A1) and save it as {out}",
        "create {out} containing the table shown in Chrome, with the same columns and header row",
        "transfer the table on the open page into LibreOffice Calc (cell A1 = first header) and save the workbook to {out}",
        "put the web page's table into a spreadsheet at {out}, keeping its header row and column order",
    ]

    def build(self, p, b):
        rng, v = b.rng, b.v
        items = v.products(rng.randint(4, 6))
        head = rng.choice([["Item", "Price", "Stock"], ["Product", "Unit Price", "Qty"], ["Name", "Cost", "Units"]])
        rows = [[it, round(rng.uniform(2, 200), 2), rng.randint(0, 80)] for it in items]
        tr = "".join(f"<tr><td>{r[0]}</td><td>{r[1]:.2f}</td><td>{r[2]}</td></tr>" for r in rows)
        html = f"<h2>Current price list</h2><table><tr>{''.join(f'<th>{h}</th>' for h in head)}</tr>{tr}</table>"
        cfg = self.start(b, {"site": "static", "title": v.one("company") + " Supplies", "data": {"pages": {"/": {"title": "Prices", "html": html}}}})
        out = f"{_dir(b)}/{b.v.filename('xlsx', '_prices')}"
        b.say(out=out)
        grid = [head] + rows
        b.oracle(out, xlsx_bytes({"Sheet1": grid}))
        b.evaluator = {"func": "compare_table", "result": vm_file(out),
                       "options": {"rules": [dict(r, sheet_idx=0) for r in cell_rules("x", grid_values(grid))]}}
        vm_oracle_upload(b)
        bad = [list(r) for r in grid]
        bad[2][1] = round(bad[2][1] + 1, 2)
        b.perturb("one_price_wrong", {out: xlsx_bytes({"Sheet1": bad})})
        b.perturb("no_header", {out: xlsx_bytes({"Sheet1": grid[1:]})})
        b.est_steps = 6 + 3 * len(rows)


@register
class CalcToWebForm(MultiFamily, WebFamily):
    name = "multi_calc_to_web_form"
    domain = "multi_apps"
    apps = ["libreoffice_calc", "chrome"]
    skills = ["cross-app", "lookup", "form-filling"]
    vm_oracle_kind = "http"
    clauses = [
        "{xls} lists applicants. Submit the web form for the applicant with the highest {num}, using their name, email and city from the sheet",
        "find the person with the top {num} in {xls} and register them through the form in Chrome (name, email, city)",
        "using {xls}, pick the row with the largest {num} and enter that person's details into the open web form, then submit",
        "the web form needs the details (name, email, city) of whoever has the highest {num} in {xls}; fill it in and submit",
    ]

    def build(self, p, b):
        rng, v = b.rng, b.v
        n = rng.randint(6, 14)
        num = rng.choice(["Score", "Points", "Rating"])
        people = v.people(n)
        vals = rng.sample(range(40, 100), n)
        rows = [[pp, f"{pp.split()[0].lower()}.{pp.split()[1].lower()}@mail.test", v.one("city"), vals[i]] for i, pp in enumerate(people)]
        xls = f"{_dir(b)}/{b.v.filename('xlsx', '_applicants')}"
        b.put(xls, xlsx_bytes({"Applicants": [["Name", "Email", "City", num]] + rows}))
        fields = [{"name": "name", "label": "Name", "type": "text"}, {"name": "email", "label": "Email", "type": "email"},
                  {"name": "city", "label": "City", "type": "text"}]
        cfg = self.start(b, {"site": "contact", "title": "Program Registration", "color": "#1e7145",
                             "data": {"heading": "Register a participant", "fields": fields, "button": "Register"}})
        b.open(xls)
        b.say(xls=xls, num=num)
        best = max(rows, key=lambda r: r[3])
        self.oracle_actions(b, cfg, [("/submit", F(name=best[0], email=best[1], city=best[2]))])
        self.check(b, [eq(["last", "name"], best[0]), eq(["last", "email"], best[1]), eq(["last", "city"], best[2])])
        worst = min(rows, key=lambda r: r[3])
        self.perturb_actions(b, cfg, "lowest_instead", [("/submit", F(name=worst[0], email=worst[1], city=worst[2]))])
        self.perturb_actions(b, cfg, "first_row", [("/submit", F(name=rows[0][0], email=rows[0][1], city=rows[0][2]))] if rows[0] != best else
                             [("/submit", F(name=best[0], email=best[1], city=""))])
        b.est_steps = 10


@register
class DocxBulletsToTxt(MultiFamily):
    name = "multi_docx_list_to_txt"
    apps = ["libreoffice_writer", "vscode"]
    skills = ["cross-app", "copy-paste", "text-editing"]
    ext_metrics = True
    vm_oracle_kind = "file"
    clauses = [
        "copy the bulleted list from {doc} into a plain text file {out}, one item per line, without bullet characters",
        "create {out} containing the items of the bullet list in {doc}, each on its own line",
        "extract the list items from {doc} and save them line by line to {out}",
        "write the bullet points of {doc} into {out} (plain text, one per line, same order)",
    ]

    def build(self, p, b):
        rng, v = b.rng, b.v
        items = [f"{rng.choice(['Order', 'Check', 'Email', 'Update', 'Print', 'Book'])} {v.one('term')} for {v.one('city')}" for _ in range(rng.randint(3, 6))]
        items = list(dict.fromkeys(items))
        d = _dir(b)
        doc, out = f"{d}/{b.v.filename('docx', '_checklist')}", f"{d}/{b.rng.choice(['items', 'checklist', 'todo', 'list'])}_{rng.randint(1, 99)}.txt"
        b.put(doc, docx_bytes([{"p": f"{v.one('topic').title()} checklist"}, {"p": "Things to do this week:"}, {"bullets": items},
                               {"p": paragraph(rng, v, 1)}]))
        b.open(doc)
        b.say(doc=doc, out=out)
        b.oracle(out, "\n".join(items) + "\n")
        b.evaluator = {"func": "cua22_text_lines", "result": vm_file(out), "expected": rule({"lines": items, "ordered": True})}
        vm_oracle_upload(b)
        b.perturb("with_bullets", {out: "".join(f"• {x}\n" for x in items)})
        b.perturb("missing_item", {out: "\n".join(items[:-1]) + "\n"})
        b.est_steps = 9


@register
class ImageIntoSlide(MultiFamily):
    name = "multi_image_into_slide"
    apps = ["libreoffice_impress", "file_manager"]
    skills = ["cross-app", "insert-image"]
    ext_metrics = True
    vm_oracle_kind = "lo_roundtrip"
    clauses = [
        "insert the picture {img} into slide {k} of {deck}",
        "add the image {img} to the slide titled \"{t}\" in {deck}",
        "put {img} on slide {k} ({t}) of the presentation {deck}",
        "the slide \"{t}\" in {deck} needs the image {img}; insert it there",
    ]

    def build(self, p, b):
        from .office import ImpressFamily
        rng = b.rng
        slides = ImpressFamily().deck(b)
        k = rng.randint(2, len(slides))
        d = _dir(b)
        deck = f"{d}/{b.v.filename('pptx')}"
        img = f"{HOME}/Pictures/{rng.choice(['diagram', 'photo', 'chart', 'logo', 'map'])}_{rng.randint(1, 99)}.png"
        imgdata = synth_image(rng, 320, 200)
        b.put(img, imgdata)
        b.put(deck, pptx_bytes(slides))
        b.open(deck)
        b.say(img=img, k=k, deck=deck, t=slides[k - 1]["title"])
        from ..files import pptx_load, pptx_save
        import io

        def with_pic(idx):
            prs = pptx_load(pptx_bytes(slides))
            from pptx.util import Inches
            prs.slides[idx].shapes.add_picture(io.BytesIO(imgdata), Inches(5), Inches(3), width=Inches(3))
            return pptx_save(prs)
        b.oracle(deck, with_pic(k - 1))
        checks = [{"type": "pictures", "slide": k - 1, "min": 1}, {"type": "titles", "value": [s["title"] for s in slides]}]
        b.evaluator = {"postconfig": lo_save_postconfig(lo_window(deck)), "func": "cua22_pptx_check", "result": vm_file(deck),
                       "expected": rule({"checks": checks})}
        vm_oracle_lo_roundtrip(b, deck)
        b.perturb("wrong_slide", {deck: with_pic(k - 2 if k > 1 else k)})
        b.est_steps = 8


@register
class DocxToPdfFolder(MultiFamily):
    name = "multi_docx_to_pdf_folder"
    apps = ["libreoffice_writer", "file_manager"]
    skills = ["export", "folders", "cross-app"]
    ext_metrics = True
    vm_oracle_kind = "file"
    clauses = [
        "create a folder {folder} and export {doc} as a PDF into it (same base name)",
        "make the directory {folder}, then save a PDF version of {doc} there as {pdfname}",
        "export {doc} to PDF inside a new folder {folder}",
        "put a PDF copy of {doc}, named {pdfname}, into a newly created folder {folder}",
    ]

    def build(self, p, b):
        rng, v = b.rng, b.v
        d = _dir(b)
        doc = f"{d}/{b.v.filename('docx')}"
        title = f"{v.one('topic').title()} - {v.one('city')}"
        body = paragraph(rng, v, 2)
        b.put(doc, docx_bytes([{"p": title}, {"p": body}]))
        b.launch(["nautilus", d])
        b.sleep(2)
        folder = f"{d}/{rng.choice(['PDF', 'Exports', 'Print', 'Shared', 'Outbox'])}_{rng.randint(2024, 2030)}"
        pdfname = os.path.splitext(os.path.basename(doc))[0] + ".pdf"
        out = f"{folder}/{pdfname}"
        b.say(folder=folder, doc=doc, pdfname=pdfname)
        b.oracle(out, _tiny_pdf([title, body[:70]]))
        b.evaluator = {"func": "cua22_pdf_text", "result": vm_file(out), "expected": rule({"contains": [title], "min_pages": 1})}
        vm_oracle_upload(b)
        b.perturb("pdf_in_wrong_place", {f"{d}/{pdfname}": _tiny_pdf([title, body[:70]])})
        b.perturb("docx_copied", {out: docx_bytes([{"p": title}])})
        b.est_steps = 10


@register
class LogToCalcCounts(MultiFamily):
    name = "multi_log_to_calc_counts"
    apps = ["vscode", "libreoffice_calc"]
    skills = ["cross-app", "counting", "data-entry"]
    vm_oracle_kind = "lo_roundtrip"
    clauses = [
        "count how many lines in {log} have each level ({levels}) and enter the counts in column B of {xls} next to the matching level",
        "{xls} has a row per log level; fill in column B with how often each level appears in {log}",
        "using the log file {log}, complete the Count column of {xls} for every level listed",
        "tally the {levels} entries of {log} and write the numbers into {xls} (column B)",
    ]

    def build(self, p, b):
        rng, v = b.rng, b.v
        levels = rng.sample(["INFO", "WARN", "ERROR", "DEBUG"], rng.randint(2, 3))
        counts = {lv: rng.randint(1, 7) for lv in levels}
        lines = []
        for lv, c in counts.items():
            for _ in range(c):
                lines.append((rng.randint(0, 86399), lv))
        for _ in range(rng.randint(0, 4)):
            lines.append((rng.randint(0, 86399), rng.choice([x for x in ["TRACE", "NOTICE"]])))
        lines.sort()
        svc = rng.choice(["auth", "billing", "search", "ingest", "mailer"])
        text = "".join(f"2025-09-{rng.randint(1, 28):02d} {s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d} {lv:<5} {svc}: "
                       f"{rng.choice(['request handled', 'cache miss', 'retrying job', 'disk usage high', 'user login', 'timeout from upstream'])}\n"
                       for s, lv in lines)
        d = _dir(b)
        log = f"{d}/{svc}_{rng.randint(1, 30)}.log"
        xls = f"{d}/{b.v.filename('xlsx', '_levels')}"
        grid0 = [["Level", "Count"]] + [[lv, None] for lv in levels]
        b.put(log, text)
        b.put(xls, xlsx_bytes({"Counts": grid0}))
        b.launch(["code", log])
        b.sleep(4)
        b.open(xls)
        b.say(log=log, xls=xls, levels=join_and(levels))
        grid = [["Level", "Count"]] + [[lv, counts[lv]] for lv in levels]
        b.oracle(xls, xlsx_bytes({"Counts": grid}))
        b.evaluator = {"postconfig": lo_save_postconfig(lo_window(xls)), "func": "compare_table", "result": vm_file(xls),
                       "options": {"rules": cell_rules("Counts", {f"B{i + 2}": counts[lv] for i, lv in enumerate(levels)})}}
        vm_oracle_lo_roundtrip(b, xls)
        bad = [list(r) for r in grid]
        bad[1][1] += 1
        b.perturb("miscount", {xls: xlsx_bytes({"Counts": bad})})
        b.est_steps = 10


@register
class WebDownloadFile(MultiFamily, WebFamily):
    name = "multi_web_download_file"
    domain = "multi_apps"
    apps = ["chrome", "file_manager"]
    skills = ["download", "file-management", "cross-app"]
    vm_oracle_kind = "file"
    clauses = [
        "download \"{label}\" from the intranet page and put it in {dest} (keep the file name)",
        "get the file {label} from the open site and move the downloaded file into {dest}",
        "save the {label} download from the web page into the folder {dest}",
        "fetch {fname} from the downloads page and store it in {dest}",
    ]

    def build(self, p, b):
        rng, v = b.rng, b.v
        n = rng.randint(3, 5)
        files = {}
        labels = {}
        for i in range(n):
            t = make_table(b, kind=rng.choice(["grades", "staff", "projects"]), n=rng.randint(4, 8))
            fname = f"{rng.choice(['q1', 'q2', 'q3', 'q4', 'h1', 'h2'])}_{t.kind}_{rng.randint(10, 99)}.csv"
            while fname in files:
                fname = "x" + fname
            files[fname] = csv_bytes(t.grid())
            labels[fname] = f"{t.kind.capitalize()} export ({fname.split('_')[0].upper()})"
        srv = HOME + "/.cua22web/files"
        for fn, data in files.items():
            b.put(f"{srv}/{fn}", data)
        links = "".join(f"<li><a href='/files/{fn}'>{labels[fn]}</a> <span class='muted'>{fn}</span></li>" for fn in files)
        cfg = self.start(b, {"site": "static", "title": "Intranet", "data": {"pages": {"/": {"title": "Downloads", "html": f"<h2>Downloads</h2><ul>{links}</ul>"}}}},
                         files_dir=srv)
        fname = rng.choice(list(files))
        dest = f"{HOME}/Documents/{rng.choice(['Reports', 'Inbox', 'Data', 'Imports'])}_{v.one('project')}"
        b.put(dest + "/.keep", "")
        b.say(label=labels[fname], fname=fname, dest=dest)
        gold = b.gold(fname, files[fname])
        b.oracle(f"{dest}/{fname}", files[fname])
        b.evaluator = {"func": "compare_csv", "result": vm_file(f"{dest}/{fname}"), "expected": local_file(gold), "options": {"strict": False}}
        vm_oracle_upload(b)
        other = [f for f in files if f != fname][0]
        b.perturb("wrong_file_renamed", {f"{dest}/{fname}": files[other]})
        b.perturb("left_in_downloads", {f"{HOME}/Downloads/{fname}": files[fname]})
        b.est_steps = 8


@register
class JsonFromSheet(MultiFamily):
    name = "multi_sheet_to_json_config"
    apps = ["libreoffice_calc", "vscode"]
    skills = ["cross-app", "json", "lookup"]
    vm_oracle_kind = "file"
    clauses = [
        "{xls} lists the new limits per service; update {cfg} so each service's \"limit\" matches the sheet",
        "apply the limits from the spreadsheet {xls} to the JSON file {cfg} (field services.<name>.limit)",
        "edit {cfg} in VS Code: set every service's limit to the value given in {xls}",
        "sync {cfg} with {xls} — each service's limit should equal the number in the sheet",
    ]

    def build(self, p, b):
        rng = b.rng
        svcs = rng.sample(["auth", "search", "billing", "mailer", "upload", "reports", "chat", "export"], rng.randint(3, 5))
        old = {s: rng.choice([50, 100, 200, 500]) for s in svcs}
        new = {s: old[s] + rng.choice([-25, 25, 50, 150, 300]) for s in svcs}
        unchanged = rng.choice(svcs)
        new[unchanged] = old[unchanged]
        proj = f"{HOME}/projects/{b.v.one('project').lower()}-gateway"
        cfgp = f"{proj}/limits.json"
        conf = {"version": 2, "services": {s: {"limit": old[s], "enabled": True} for s in svcs}}
        xls = f"{proj}/new_limits.xlsx"
        order = list(svcs)
        rng.shuffle(order)
        b.put(cfgp, json.dumps(conf, indent=2) + "\n")
        b.put(xls, xlsx_bytes({"Limits": [["Service", "Limit"]] + [[s, new[s]] for s in order]}))
        b.launch(["code", proj])
        b.sleep(4)
        b.open(xls)
        b.say(xls=xls, cfg=cfgp)
        good = {"version": 2, "services": {s: {"limit": new[s], "enabled": True} for s in svcs}}
        b.oracle(cfgp, json.dumps(good, indent=2) + "\n")
        rules = {"expect": [{"key": ["services", s, "limit"], "method": "eq", "ref": new[s]} for s in svcs] +
                 [{"key": ["services", s, "enabled"], "method": "eq", "ref": True} for s in svcs]}
        b.evaluator = {"func": "check_json", "result": vm_file(cfgp), "expected": rule(rules)}
        vm_oracle_upload(b)
        changed = [s for s in svcs if s != unchanged]
        half = json.loads(json.dumps(good))
        half["services"][changed[0]]["limit"] = old[changed[0]]
        b.perturb("one_not_updated", {cfgp: json.dumps(half, indent=2)})
        strs = json.loads(json.dumps(good))
        strs["services"][changed[-1]]["limit"] = str(new[changed[-1]])
        b.perturb("string_number", {cfgp: json.dumps(strs, indent=2)})
        b.est_steps = 4 + 3 * len(changed)
