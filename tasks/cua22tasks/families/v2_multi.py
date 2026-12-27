"""Generator v2: multi-app families. Each passes an artifact between two (or three) apps and is
checked on the final artifact, with near misses for "did only the first half" and for the
usual reading/copying errors."""
from __future__ import annotations

import collections
import email.utils
import io
import json
import os
import re
from email.message import EmailMessage
from typing import Any, Dict, List

from ..core import (HOME, Builder, Family, local_file, lo_save_postconfig, lo_window, register, rule, vm_file,
                    vm_oracle_lo_roundtrip, vm_oracle_upload)
from ..datasets import make_table
from ..files import (cell, csv_bytes, docx_add_table, docx_bytes, image_transform, pptx_add_picture, pptx_bytes,
                     pptx_load, pptx_save, sentence, synth_image, xlsx_bytes)
from ..grammar import join_and
from ..vocab import DOMAINS
from .desktop import listing_eval, listing_of
from .office import ImpressFamily
from .thunderbird import ACCT_DIR, OWNER_USER, PROFILE, FOLDER_URI, mbox, prefs_js
from . import web as W

SINK_DIR = HOME + "/.cua22smtp"
SINK_OUT = SINK_DIR + "/outbox.mbox"
SINK_PORT = 2525
with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "smtp_sink.py")) as _f:
    SINK_SRC = _f.read()


class V2Multi(Family):
    generation = "v2"
    domain = "multi_apps"
    ext_metrics = True
    vm_oracle_kind = "file"

    def place_dir(self, b):
        return b.rng.choice([HOME + "/Documents", HOME + "/Desktop"])

    # ------------------------------------------------------------------ thunderbird with an SMTP sink
    def tb_setup(self, b: Builder, owner, owner_email, msgs, folders=(), smtp=False, inbox_bytes=None):
        b.put(HOME + "/.thunderbird/profiles.ini",
              "[Profile0]\nName=cua22\nIsRelative=1\nPath=cua22.default\nDefault=1\n\n[General]\nStartWithLastProfile=1\nVersion=2\n")
        prefs = prefs_js(owner, owner_email)
        if smtp:
            extra = {"mail.smtpservers": "smtp1", "mail.smtp.defaultserver": "smtp1",
                     "mail.smtpserver.smtp1.hostname": "127.0.0.1", "mail.smtpserver.smtp1.port": SINK_PORT,
                     "mail.smtpserver.smtp1.authMethod": 1, "mail.smtpserver.smtp1.try_ssl": 0,
                     "mail.smtpserver.smtp1.username": "", "mail.smtpserver.smtp1.description": "Local relay",
                     "mail.identity.id1.smtpServer": "smtp1", "mail.identity.id1.compose_html": False,
                     "mail.default_send_format": 1, "mailnews.sendInBackground": False,
                     "mail.identity.id1.fcc": True}
            prefs += "".join(f'user_pref("{k}", {json.dumps(v)});\n' for k, v in extra.items())
            b.put(SINK_DIR + "/sink.py", SINK_SRC)
            b.put(SINK_OUT, b"", upload=False)
            b.launch(["python", SINK_DIR + "/sink.py", str(SINK_PORT), SINK_OUT])
            b.sleep(1)
        b.put(PROFILE + "/prefs.js", prefs)
        b.put(ACCT_DIR + "/Inbox", inbox_bytes if inbox_bytes is not None else mbox(msgs))
        for f in ("Drafts", "Sent", "Trash") + tuple(folders):
            b.put(f"{ACCT_DIR}/{f}", b"")
        b.put(PROFILE + "/Mail/Local Folders/Trash", b"")
        b.launch(["thunderbird", "-profile", PROFILE])
        b.sleep(8)

    def owner(self, b):
        o = b.v.person()
        return o, f"{o.split()[0].lower()}@{b.rng.choice(DOMAINS)}"


def _mail(i, b, frm_name, frm, to, subject, body, day=None, attach=None):
    day = day or b.rng.randint(1, 28)
    return {"from_name": frm_name, "from": frm, "to": to, "subject": subject, "id": f"v2{b.task_id[:8]}{i}",
            "date": f"Tue, {day:02d} Oct 2025 {b.rng.randint(8, 18):02d}:{b.rng.randint(0, 59):02d}:00 +0000",
            "date_mbox": f"Tue Oct {day:2d} 10:00:00 2025", "body": body}


def mbox_mime(messages: List[Dict[str, Any]]) -> bytes:
    """mbox where messages may carry attachments: m['attach'] = [(filename, bytes, maintype, subtype)]."""
    out = []
    for m in messages:
        em = EmailMessage()
        em["Date"] = m["date"]
        em["From"] = f"{m['from_name']} <{m['from']}>"
        em["To"] = m["to"]
        em["Subject"] = m["subject"]
        em["Message-ID"] = f"<{m['id']}@cua22.test>"
        em.set_content(m["body"])
        for fn, data, mt, st in m.get("attach", []):
            em.add_attachment(data, maintype=mt, subtype=st, filename=fn)
        raw = em.as_bytes().replace(b"\r\n", b"\n")
        raw = b"\n".join((b">" + ln if ln.startswith(b"From ") else ln) for ln in raw.split(b"\n"))
        out.append(f"From - {m['date_mbox']}\nX-Mozilla-Status: 0001\nX-Mozilla-Status2: 00000000\n".encode() + raw + b"\n\n")
    return b"".join(out)


# ============================================================================ Calc -> Writer report

@register
class MultiCalcReportWriter(V2Multi):
    name = "multi_calc_report_writer"
    apps = ["libreoffice_calc", "libreoffice_writer"]
    skills = ["cross-app", "aggregation", "tables", "report-writing"]
    vm_oracle_kind = "lo_roundtrip"
    clauses = [
        "using the data in {xls}, add to {doc} a table with a header row and one row per {cat} giving its total {num}, then replace [TOP] with the {cat} that has the highest total",
        "complete the report {doc}: insert a table of total {num} by {cat} (from {xls}, header row included) and fill [TOP] with the best {cat}",
        "summarise {xls} in {doc} — a two-column table ({cat}, total {num}) plus the name of the top {cat} where it says [TOP]",
        "compute the total {num} for each {cat} in {xls}, put the results in a table in {doc}, and write the leading {cat} in place of [TOP]",
        "{doc} needs a {cat}-by-{cat} table of {num} totals taken from {xls}, and [TOP] replaced by the {cat} with the largest total",
        "build the {num} per {cat} table in {doc} from the spreadsheet {xls}; the placeholder [TOP] becomes the highest-scoring {cat}",
    ]
    n_dev_clauses = 2

    def build(self, p, b):
        t = make_table(b, kind=b.rng.choice(["sales", "expenses", "staff", "projects"]), n=b.rng.randint(10, 20))
        cat, num = b.rng.choice(t.cats()), b.rng.choice(t.numeric())
        d = self.place_dir(b)
        xls = f"{d}/{b.v.filename('xlsx')}"
        doc = f"{d}/{b.v.filename('docx')}"
        if doc.rsplit(".", 1)[0] == xls.rsplit(".", 1)[0]:
            doc = doc.replace(".docx", "_report.docx")
        tot = collections.defaultdict(float)
        for r in t.rows:
            tot[r[t.col(cat)]] += r[t.col(num)]
        tot = {k: round(v, 2) for k, v in tot.items()}
        while len(set(tot.values())) < len(tot):  # unique top
            k0 = sorted(tot)[0]
            tot[k0] = round(tot[k0] + 0.5, 2)
            t.rows[[r[t.col(cat)] for r in t.rows].index(k0)][t.col(num)] += 0.5
        top = max(tot, key=lambda k: tot[k])
        blocks = [{"p": f"{num} report"}, {"p": sentence(b.rng, b.v)}, {"p": f"The leading {cat.lower()} this period was [TOP]."}]
        b.put(xls, xlsx_bytes({t.sheet: t.grid()}))
        b.put(doc, docx_bytes(blocks))
        b.open(xls)
        b.open(doc)
        b.say(context="", suffix="[ Save the document.|]", xls=xls, doc=doc, cat=cat, num=num)
        rows = [[cat, f"Total {num}"]] + [[k, tot[k]] for k in sorted(tot, key=lambda k: -tot[k])]
        filled = [dict(x, p=x["p"].replace("[TOP]", top)) for x in blocks]
        good = docx_add_table(docx_bytes(filled), rows)
        b.oracle(doc, good)
        b.evaluator = {"postconfig": lo_save_postconfig(lo_window(doc)), "func": "cua22_docx_check", "result": vm_file(doc),
                       "expected": rule({"checks": [{"type": "table_rows", "rows": [[k, v] for k, v in tot.items()]},
                                                    {"type": "contains", "texts": [f"was {top}."]},
                                                    {"type": "not_contains", "texts": ["[TOP]"]}]})}
        vm_oracle_lo_roundtrip(b, doc)
        b.perturb("table_only", {doc: docx_add_table(docx_bytes(blocks), rows)})
        b.perturb("top_only", {doc: docx_bytes(filled)})
        second = sorted(tot, key=lambda k: -tot[k])[1]
        b.perturb("wrong_top", {doc: docx_add_table(docx_bytes([dict(x, p=x["p"].replace("[TOP]", second)) for x in blocks]), rows)})
        b.perturb("one_row_missing", {doc: docx_add_table(docx_bytes(filled), rows[:-1])})
        b.alt("thousands_separators_unsorted", {doc: docx_add_table(docx_bytes(filled), [rows[0]] + [[k, f"{v:,.2f}"] for k, v in sorted(tot.items())])})
        b.est_steps = 14 + 2 * len(tot)


# ============================================================================ Thunderbird -> Calc

@register
class MultiMailToCalc(V2Multi):
    name = "multi_mail_to_calc"
    apps = ["thunderbird", "libreoffice_calc"]
    skills = ["cross-app", "email", "data-entry", "reading"]
    vm_oracle_kind = "lo_roundtrip"
    clauses = [
        "every email in the Inbox whose subject starts with \"Order\" describes one order; enter each into {xls} (columns Order, Customer, Product, Qty), one row per order, sorted by order number",
        "copy the orders from the \"Order ...\" emails in Thunderbird into the sheet {xls}: order number, customer, product, quantity — sorted by order number",
        "transcribe all order confirmation emails into {xls} under the existing headers, ordered by the order number",
        "go through the Inbox and log every order email in {xls} (one row each, ascending order number)",
        "fill {xls} from the order emails in Thunderbird: Order | Customer | Product | Qty, sorted by order",
    ]

    def build(self, p, b):
        rng, v = b.rng, b.v
        owner, oe = self.owner(b)
        prods = v.products(5)
        n = rng.randint(3, 5)
        base = rng.randint(2000, 8000)
        orders = []
        for i in range(n):
            cust = v.person()
            orders.append([f"PO-{base + rng.randint(1, 900) * 3 + i}", cust, rng.choice(prods), rng.randint(1, 40)])
        msgs = []
        for i, o in enumerate(orders):
            body = (f"Hello,\n\nplease register the following order.\n\nOrder number: {o[0]}\nCustomer: {o[1]}\n"
                    f"Product: {o[2]}\nQuantity: {o[3]}\n\nThanks,\nSales desk")
            msgs.append(_mail(i, b, "Sales Desk", f"sales@{rng.choice(DOMAINS)}", oe, f"Order {o[0]}", body))
        for j in range(rng.randint(2, 4)):
            nm = v.person()
            msgs.append(_mail(10 + j, b, nm, f"{nm.split()[0].lower()}@{rng.choice(DOMAINS)}", oe,
                              rng.choice(["Lunch on Friday?", f"Re: {v.one('topic')}", "Holiday schedule"]),
                              f"Hi,\n\n{sentence(rng, v)}\n\n{nm}"))
        rng.shuffle(msgs)
        self.tb_setup(b, owner, oe, msgs)
        xls = f"{self.place_dir(b)}/{rng.choice(['orders', 'order_log', 'po_register'])}_{rng.randint(10, 99)}.xlsx"
        hdr = ["Order", "Customer", "Product", "Qty"]
        b.put(xls, xlsx_bytes({"Orders": [hdr]}))
        b.open(xls)
        b.say(xls=xls, suffix="[ Save the spreadsheet.|]")
        srt = sorted(orders, key=lambda o: o[0])
        grid = [hdr] + srt
        b.oracle(xls, xlsx_bytes({"Orders": grid}))
        vals = {cell(j + 1, i + 1): x for i, r in enumerate(grid) for j, x in enumerate(r)}
        b.evaluator = {"postconfig": lo_save_postconfig(lo_window(xls)), "func": "cua22_xlsx_check", "result": vm_file(xls),
                       "expected": rule({"checks": [{"type": "cells", "sheet": "Orders", "values": vals}]})}
        vm_oracle_lo_roundtrip(b, xls)
        b.perturb("unsorted", {xls: xlsx_bytes({"Orders": [hdr] + orders})}) if orders != srt else None
        b.perturb("one_missing", {xls: xlsx_bytes({"Orders": [hdr] + srt[:-1]})})
        bad = [list(r) for r in srt]
        bad[0][3] += 1
        b.perturb("qty_typo", {xls: xlsx_bytes({"Orders": [hdr] + bad})})
        b.est_steps = 6 + 6 * n


# ============================================================================ Calc chart -> Impress

@register
class MultiChartToSlide(V2Multi):
    name = "multi_chart_to_slide"
    apps = ["libreoffice_calc", "libreoffice_impress"]
    skills = ["cross-app", "charts", "copy-paste", "slides"]
    vm_oracle_kind = "lo_roundtrip"
    clauses = [
        "make a chart of {num} by {lab} from {xls} and put it on slide {k} (\"{t}\") of {deck}",
        "create a column chart from the {num} column of {xls} and paste it into {deck} on slide {k}",
        "chart {num} per {lab} in Calc ({xls}) and place the chart on the \"{t}\" slide of {deck}",
        "slide {k} of {deck} should show a chart of {num} by {lab}; build it from {xls} and insert it there",
        "copy a chart of the {num} values in {xls} onto slide {k} of the presentation {deck}",
    ]

    def build(self, p, b):
        t = make_table(b, kind=b.rng.choice(["sales", "staff", "projects", "grades"]), n=b.rng.randint(5, 9))
        lab = {"sales": "Order ID", "staff": "Employee", "projects": "Project", "grades": "Student"}[t.kind]
        num = b.rng.choice(t.numeric())
        d = self.place_dir(b)
        xls = f"{d}/{b.v.filename('xlsx')}"
        deck = f"{d}/{b.v.filename('pptx')}"
        slides = ImpressFamily.deck(self, b, n=b.rng.randint(4, 6))
        k = b.rng.randint(2, len(slides))
        data = pptx_bytes(slides)
        b.put(xls, xlsx_bytes({t.sheet: t.grid()}))
        b.put(deck, data)
        b.open(xls)
        b.open(deck)
        b.say(xls=xls, deck=deck, num=num, lab=lab, k=k, t=slides[k - 1]["title"], suffix="[ Save the presentation.|]")
        chart_png = synth_image(b.rng, 480, 320)

        def with_pic(idx):
            prs = pptx_load(data)
            pptx_add_picture(prs, idx, chart_png)
            return pptx_save(prs)
        b.oracle(deck, with_pic(k - 1))
        b.evaluator = {"postconfig": lo_save_postconfig(lo_window(deck)), "func": "cua22_pptx_check", "result": vm_file(deck),
                       "expected": rule({"checks": [{"type": "chart_or_picture", "slide": k - 1, "kind": "any"},
                                                    {"type": "count", "value": len(slides)},
                                                    {"type": "titles", "value": [s["title"] for s in slides]}]})}
        vm_oracle_lo_roundtrip(b, deck)
        b.perturb("wrong_slide", {deck: with_pic(k % len(slides))})
        b.perturb("new_slide_instead", {deck: pptx_bytes(slides + [{"title": "Chart"}])})
        b.est_steps = 16
        b.extra_meta["checker_note"] = "accepts an embedded chart, OLE object or a picture of the chart on that slide"


# ============================================================================ files + Calc: consolidate CSVs

@register
class MultiCsvConsolidate(V2Multi):
    name = "multi_csv_consolidate"
    apps = ["file_manager", "libreoffice_calc"]
    skills = ["cross-app", "file-management", "aggregation", "save-as"]
    clauses = [
        "the folder {dir} holds one CSV per month; create {out} with a header row Month | Total and one row per CSV file (Month = file name without .csv, Total = sum of its amount column), in chronological order",
        "summarise the monthly CSV files in {dir} into a new spreadsheet {out}: columns Month and Total, months in order, totals = sum of amount",
        "make {out} listing each monthly file in {dir} (name without extension) with the sum of its amount values; headers Month, Total; oldest month first",
        "consolidate {dir}: for every month file, its total amount, saved as {out} (Month | Total, chronological)",
        "open each CSV in {dir}, add up its amount column, and record the results in a new workbook {out} with the headers Month and Total",
    ]

    def build(self, p, b):
        rng, v = b.rng, b.v
        d = f"{HOME}/Documents/{v.one('project').lower()}_monthly"
        year = rng.choice([2024, 2025])
        start = rng.randint(1, 8)
        months = [f"{year}-{m:02d}" for m in range(start, start + rng.randint(3, 5))]
        tot = {}
        for mth in months:
            rows = [["date", "item", "amount"]]
            s = 0.0
            for i in range(rng.randint(4, 9)):
                amt = round(rng.uniform(5, 400), 2)
                s += amt
                rows.append([f"{mth}-{rng.randint(1, 28):02d}", v.one("product"), amt])
            tot[mth] = round(s, 2)
            b.put(f"{d}/{mth}.csv", csv_bytes(rows))
        b.put(f"{d}/README.txt", "Monthly exports. Amounts in EUR.\n")
        b.launch(["nautilus", d])
        b.sleep(3)
        out = f"{HOME}/Documents/monthly_totals_{rng.randint(10, 99)}.xlsx"
        b.say(dir=d, out=out)
        grid = [["Month", "Total"]] + [[mth, tot[mth]] for mth in months]
        b.oracle(out, xlsx_bytes({"Sheet1": grid}))
        vals = {cell(j + 1, i + 1): x for i, r in enumerate(grid) for j, x in enumerate(r)}
        b.evaluator = {"func": "cua22_xlsx_check", "result": vm_file(out),
                       "expected": rule({"checks": [{"type": "cells", "any_sheet": True, "values": vals}]})}
        vm_oracle_upload(b)
        b.perturb("one_month_missing", {out: xlsx_bytes({"Sheet1": grid[:-1]})})
        b.perturb("reverse_order", {out: xlsx_bytes({"Sheet1": [grid[0]] + grid[1:][::-1]})})
        b.perturb("csv_not_xlsx", {out: csv_bytes(grid)})
        b.est_steps = 8 + 5 * len(months)


# ============================================================================ Calc -> Thunderbird compose (SMTP sink)

@register
class MultiSendReportEmail(V2Multi):
    name = "multi_send_report_email"
    apps = ["libreoffice_calc", "thunderbird"]
    skills = ["cross-app", "email-compose", "attachments", "reading"]
    clauses = [
        "email {to} with the subject \"{subj}\", attach {xls}, and state the grand total of {num} from that file in the message body",
        "send {xls} to {to} (subject: {subj}); in the body, mention the total {num} shown in the spreadsheet",
        "write to {to} from Thunderbird: subject \"{subj}\", the file {xls} attached, and the overall {num} total in the text",
        "compose and send a mail to {to} titled \"{subj}\" with {xls} as an attachment; include the sum of {num} in the message",
        "share the spreadsheet {xls} with {to} by email (subject \"{subj}\") and put its total {num} in the body",
    ]

    def build(self, p, b):
        rng, v = b.rng, b.v
        owner, oe = self.owner(b)
        t = make_table(b, kind=rng.choice(["sales", "expenses", "projects"]), n=rng.randint(6, 12))
        num = rng.choice(t.numeric())
        total = round(sum(r[t.col(num)] for r in t.rows), 2)
        xls = f"{HOME}/Documents/{v.filename('xlsx')}"
        b.put(xls, xlsx_bytes({t.sheet: t.grid()}))
        msgs = [_mail(i, b, nm, f"{nm.split()[0].lower()}@{rng.choice(DOMAINS)}", oe, f"Re: {v.one('topic')}", sentence(rng, v))
                for i, nm in enumerate(v.people(3))]
        self.tb_setup(b, owner, oe, msgs, smtp=True)
        b.open(xls)
        to_name = v.person()
        to = f"{to_name.split()[0].lower()}.{to_name.split()[1].lower()}@{rng.choice(DOMAINS)}"
        subj = rng.choice([f"{num} summary", f"{v.one('project')} figures", f"Report for {v.one('city')}"])
        b.say(to=to, subj=subj, xls=xls, num=num)
        forms = [f"{total:.2f}", f"{total:,.2f}"]
        if float(total).is_integer():                       # 1464887 and 1,464,887 (and $1,464,887) too
            forms += [f"{total:.0f}", f"{total:,.0f}"]
        forms = list(dict.fromkeys(forms))
        em = EmailMessage()
        em["From"], em["To"], em["Subject"] = oe, to, subj
        em.set_content(f"Hi,\n\nattached is the file. The total {num} is {total:.2f}.\n\n{owner}")
        em.add_attachment(b"PK\x03\x04", maintype="application", subtype="vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                          filename=os.path.basename(xls))
        raw = em.as_bytes().replace(b"\r\n", b"\n")
        sent = b"From cua22-sink Tue Oct  7 10:00:00 2025\nX-Cua22-Rcpt: " + to.encode() + b"\n" + raw + b"\n\n"
        b.oracle(SINK_OUT, sent)
        b.evaluator = {"func": ["cua22_eml_check"] * len(forms), "conj": "or",
                       "result": [vm_file(SINK_OUT, dest=f"outbox{i}.mbox") for i in range(len(forms))],
                       "expected": [rule({"messages": [{"to": [to], "subject_contains": subj, "body_contains": [f],
                                                        "attachments": [os.path.basename(xls)]}]}) for f in forms]}
        vm_oracle_upload(b)

        def variant(body=None, att=True, to_=to):
            e = EmailMessage()
            e["From"], e["To"], e["Subject"] = oe, to_, subj
            e.set_content(body or f"Total {num}: {total:.2f}")
            if att:
                e.add_attachment(b"PK\x03\x04", maintype="application", subtype="octet-stream", filename=os.path.basename(xls))
            return b"From cua22-sink Tue Oct  7 10:00:00 2025\nX-Cua22-Rcpt: " + to_.encode() + b"\n" + e.as_bytes().replace(b"\r\n", b"\n") + b"\n\n"
        b.perturb("no_attachment", {SINK_OUT: variant(att=False)})
        b.perturb("wrong_total", {SINK_OUT: variant(body=f"Total {num}: {total + 1:.2f}")})
        b.perturb("wrong_recipient", {SINK_OUT: variant(to_="someone@else.test")})
        b.alt("thousands_separator", {SINK_OUT: variant(body=f"Grand total of {num} = {total:,.2f}")})
        if float(total).is_integer():
            b.alt("integer_thousands_separator", {SINK_OUT: variant(body=f"The total {num} is ${total:,.0f}.")})
        b.est_steps = 18
        b.extra_meta["checker_note"] = "reads the local SMTP sink's mbox; Thunderbird is configured with an unauthenticated relay on 127.0.0.1:2525"


# ============================================================================ Writer table -> Calc

@register
class MultiDocxTableToCalc(V2Multi):
    name = "multi_docx_table_to_calc"
    apps = ["libreoffice_writer", "libreoffice_calc"]
    skills = ["cross-app", "copy-paste", "formulas", "save-as"]
    clauses = [
        "copy the table in {doc} into a new spreadsheet {out}, add a column Amount (= Qty × Unit Price) and a final row \"Total\" with the sum of Amount",
        "turn the table from {doc} into the workbook {out}: same columns plus Amount = Qty * Unit Price, and a Total row at the bottom",
        "move the price table of {doc} to Calc and save it as {out}, with an extra Amount column and a Total line summing it",
        "create {out} from the table in {doc}; compute Amount for each row (quantity times unit price) and the grand total in a last row labelled Total",
        "extract the table of {doc} into {out}, then add Amount (Qty x Unit Price) per row and a Total row",
    ]

    def build(self, p, b):
        rng, v = b.rng, b.v
        d = self.place_dir(b)
        doc = f"{d}/{v.filename('docx')}"
        out = f"{d}/{os.path.splitext(os.path.basename(doc))[0]}_table.xlsx"
        items = v.products(rng.randint(4, 7))
        rows = [["Item", "Qty", "Unit Price"]] + [[it, rng.randint(1, 30), round(rng.uniform(2, 120), 2)] for it in items]
        data = docx_add_table(docx_bytes([{"p": f"Quote for {v.one('company')}"}, {"p": sentence(rng, v)}]), rows)
        b.put(doc, data)
        b.open(doc)
        b.say(doc=doc, out=out)
        grid = [rows[0] + ["Amount"]] + [r + [round(r[1] * r[2], 2)] for r in rows[1:]]
        total = round(sum(r[3] for r in grid[1:]), 2)
        grid.append(["Total", None, None, total])
        b.oracle(out, xlsx_bytes({"Sheet1": grid}))
        vals = {cell(j + 1, i + 1): x for i, r in enumerate(grid[:-1]) for j, x in enumerate(r)}
        b.evaluator = {"func": "cua22_xlsx_check", "result": vm_file(out),
                       "expected": rule({"checks": [{"type": "cells", "any_sheet": True, "values": vals},
                                                    {"type": "pairs", "sheet": None, "pairs": [["Total", total]]}]})}
        vm_oracle_upload(b)
        b.perturb("no_total", {out: xlsx_bytes({"Sheet1": grid[:-1]})})
        b.perturb("no_amount", {out: xlsx_bytes({"Sheet1": rows})})
        b.alt("total_label_in_C", {out: xlsx_bytes({"Sheet1": grid[:-1] + [[None, None, "Total", total]]})})
        b.est_steps = 16


# ============================================================================ web app -> Writer memo

@register
class MultiWebOrdersToWriter(V2Multi):
    name = "multi_web_orders_to_writer"
    apps = ["chrome", "libreoffice_writer"]
    domain = "multi_apps"
    skills = ["cross-app", "web", "information-extraction", "tables"]
    vm_oracle_kind = "lo_roundtrip"
    clauses = [
        "look up all orders of {cust} on the Order Desk site and add them to {doc} as a table with the columns Order No and Total",
        "in {doc}, insert a table listing every order placed by {cust} (order number and total), using the order history in Chrome",
        "find {cust}'s orders on the open web page and record them in {doc} — one table row per order with its number and total",
        "copy each of {cust}'s orders (number + total) from the Order Desk into a table in {doc}",
        "the memo {doc} must contain a table of {cust}'s orders (Order No, Total) taken from the order history site",
    ]

    def build(self, p, b):
        rng, v = b.rng, b.v
        custs = v.people(rng.randint(6, 10))
        target = custs[0]
        orders = []
        base = rng.randint(40000, 90000)
        for i in range(rng.randint(25, 40)):
            orders.append({"Order No": f"#{base + i * 3}", "Customer": rng.choice(custs[1:]), "Date": f"{rng.randint(1, 28)} Jun 2025",
                           "Total": f"{rng.uniform(10, 900):.2f}", "Status": rng.choice(["Shipped", "Delivered", "Processing"])})
        for j in rng.sample(range(len(orders)), rng.randint(2, 4)):
            orders[j]["Customer"] = target
        mine = [o for o in orders if o["Customer"] == target]
        wf = W.WebFamily()
        wf.start(b, {"site": "verify", "title": "Order Desk", "color": "#2b5797",
                     "data": {"heading": "Order desk", "orders": orders, "order_cols": ["Order No", "Customer", "Date", "Total", "Status"],
                              "verify_fields": ["order_no", "total"], "verify_labels": ["Order number", "Order total"]},
                     "nav": [("Orders", "/orders"), ("Verify", "/verify")]}, path="/orders")
        doc = f"{HOME}/Documents/{v.filename('docx')}"
        blocks = [{"p": f"Account review: {target}"}, {"p": sentence(rng, v)}]
        data = docx_bytes(blocks)
        b.put(doc, data)
        b.open(doc)
        b.say(cust=target, doc=doc, suffix="[ Save the document.|]")
        rows = [["Order No", "Total"]] + [[o["Order No"], o["Total"]] for o in mine]
        b.oracle(doc, docx_add_table(data, rows))
        b.evaluator = {"postconfig": lo_save_postconfig(lo_window(doc)), "func": "cua22_docx_check", "result": vm_file(doc),
                       "expected": rule({"checks": [{"type": "table_rows", "rows": [[o["Order No"], o["Total"]] for o in mine]}]})}
        vm_oracle_lo_roundtrip(b, doc)
        b.perturb("one_order_missing", {doc: docx_add_table(data, rows[:-1])})
        other = next(o for o in orders if o["Customer"] != target)
        b.perturb("wrong_customer_row", {doc: docx_add_table(data, rows[:-1] + [[other["Order No"], other["Total"]]])})
        b.alt("extra_columns", {doc: docx_add_table(data, [["Order No", "Date", "Total"]] + [[o["Order No"], o["Date"], o["Total"]] for o in mine])})
        b.est_steps = 10 + 5 * len(mine)


# ============================================================================ Calc mapping -> Files rename

@register
class MultiRenameFromSheet(V2Multi):
    name = "multi_rename_from_sheet"
    apps = ["libreoffice_calc", "file_manager"]
    domain = "multi_apps"
    skills = ["cross-app", "file-management", "rename", "reading"]
    clauses = [
        "rename the files in {dir} according to the table in {xls} (Old Name → New Name)",
        "{xls} lists old and new file names; apply those renames to the files in {dir}",
        "use the mapping sheet {xls} to rename every listed file in {dir}; leave other files alone",
        "follow the rename plan in {xls} for the folder {dir}",
        "go through {xls} and rename each file in {dir} from its Old Name to its New Name",
    ]

    def build(self, p, b):
        rng, v = b.rng, b.v
        d = f"{HOME}/Documents/{v.one('project')}_{rng.choice(['scans', 'exports', 'drafts'])}"
        names = list(dict.fromkeys(f"{rng.choice(['IMG', 'DOC', 'SCAN', 'file'])}_{rng.randint(100, 999)}.{rng.choice(['txt', 'pdf', 'csv'])}" for _ in range(8)))[:rng.randint(5, 7)]
        from .desktop import _small_file
        files = {f"{d}/{n}": _small_file(b, n.rsplit(".", 1)[1]) for n in names}
        k = rng.randint(3, min(4, len(names) - 1))
        chosen = rng.sample(names, k)
        new = {o: f"{v.one('topic').replace(' ', '_')}_{i + 1}.{o.rsplit('.', 1)[1]}" for i, o in enumerate(chosen)}
        xls = f"{HOME}/Documents/rename_plan_{rng.randint(10, 99)}.xlsx"
        for pth, dat in files.items():
            b.put(pth, dat)
        b.put(xls, xlsx_bytes({"Plan": [["Old Name", "New Name"]] + [[o, new[o]] for o in chosen]}))
        b.open(xls)
        b.launch(["nautilus", d])
        b.sleep(3)
        b.say(dir=d, xls=xls)
        end = {(f"{d}/{new[os.path.basename(pth)]}" if os.path.basename(pth) in new else pth): dat for pth, dat in files.items()}
        for pth in files:
            if pth not in end:
                b.oracle(pth, None)
        for pth, dat in end.items():
            if pth not in files:
                b.oracle(pth, dat)
        b.evaluator = listing_eval(d, listing_of(end, d))
        vm_oracle_upload(b)
        o0 = chosen[0]
        b.perturb("one_not_renamed", {f"{d}/{new[o]}": files[f"{d}/{o}"] for o in chosen[1:]} | {f"{d}/{o}": None for o in chosen[1:]})
        b.perturb("extension_dropped", {f"{d}/{o0}": None, f"{d}/{new[o0].rsplit('.', 1)[0]}": files[f"{d}/{o0}"],
                                        **{f"{d}/{new[o]}": files[f"{d}/{o}"] for o in chosen[1:]}, **{f"{d}/{o}": None for o in chosen[1:]}})
        b.est_steps = 5 + 4 * k


# ============================================================================ Impress -> Writer outline

@register
class MultiSlidesToOutline(V2Multi):
    name = "multi_slides_to_outline"
    apps = ["libreoffice_impress", "libreoffice_writer"]
    skills = ["cross-app", "styles", "reading", "typing"]
    vm_oracle_kind = "lo_roundtrip"
    clauses = [
        "write the title of every slide in {deck} into {doc}, in slide order, each as a Heading 1 paragraph",
        "build an outline in {doc}: one Heading 1 per slide of {deck}, using the slide titles in order",
        "copy the slide titles of {deck} into {doc} as Heading 1 headings (same order as the slides)",
        "{doc} should list the titles of all slides in {deck}, formatted as Heading 1, in order",
        "create a table-of-contents style outline in {doc} from the slide titles of {deck} (Heading 1 each)",
    ]

    def build(self, p, b):
        rng, v = b.rng, b.v
        d = self.place_dir(b)
        deck = f"{d}/{v.filename('pptx')}"
        doc = f"{d}/{os.path.splitext(os.path.basename(deck))[0]}_outline.docx"
        slides = ImpressFamily.deck(self, b, n=rng.randint(4, 7))
        b.put(deck, pptx_bytes(slides))
        blocks = [{"p": "Presentation outline"}]
        b.put(doc, docx_bytes(blocks))
        b.open(deck)
        b.open(doc)
        b.say(deck=deck, doc=doc, suffix="[ Save the document.|]")
        titles = [s["title"] for s in slides]
        b.oracle(doc, docx_bytes(blocks + [{"p": tt, "style": "Heading 1"} for tt in titles]))
        b.evaluator = {"postconfig": lo_save_postconfig(lo_window(doc)), "func": "cua22_docx_check", "result": vm_file(doc),
                       "expected": rule({"checks": [{"type": "heading_texts", "level": 1, "texts": titles}]})}
        vm_oracle_lo_roundtrip(b, doc)
        b.perturb("plain_paragraphs", {doc: docx_bytes(blocks + [{"p": tt} for tt in titles])})
        b.perturb("one_missing", {doc: docx_bytes(blocks + [{"p": tt, "style": "Heading 1"} for tt in titles[:-1]])})
        b.perturb("heading2", {doc: docx_bytes(blocks + [{"p": tt, "style": "Heading 2"} for tt in titles])})
        b.est_steps = 6 + 3 * len(titles)


# ============================================================================ Thunderbird attachment -> folder

@register
class MultiMailAttachmentSave(V2Multi):
    name = "multi_mail_attachment_save"
    apps = ["thunderbird", "file_manager"]
    skills = ["cross-app", "email", "attachments", "file-dialogs"]
    clauses = [
        "save the attachment of the email \"{subj}\" from {sender} into the folder {dest} (keep its file name)",
        "the message from {sender} titled \"{subj}\" has a file attached; store it in {dest}",
        "download the attached file from \"{subj}\" ({sender}) to {dest}",
        "put the attachment that {sender} sent in \"{subj}\" into {dest}, same name",
        "from Thunderbird, save the file attached to \"{subj}\" in {dest}",
    ]

    def build(self, p, b):
        rng, v = b.rng, b.v
        owner, oe = self.owner(b)
        nm = v.person()
        sender = f"{nm.split()[0].lower()}.{nm.split()[1].lower()}@{rng.choice(DOMAINS)}"
        fname = f"{rng.choice(['budget', 'roster', 'prices', 'schedule'])}_{rng.randint(100, 999)}.csv"
        content = csv_bytes([["name", "value"]] + [[v.one("product"), rng.randint(1, 500)] for _ in range(5)])
        decoy = f"{rng.choice(['notes', 'agenda'])}_{rng.randint(100, 999)}.csv"
        subj = rng.choice([f"{v.one('topic').capitalize()} data", "Updated figures", f"File for {v.one('project')}"])
        msgs = [dict(_mail(0, b, nm, sender, oe, subj, "Hi,\n\nsee the attached file.\n"), attach=[(fname, content, "text", "csv")]),
                dict(_mail(1, b, v.person(), f"office@{rng.choice(DOMAINS)}", oe, "Re: " + subj, "Another version.\n"),
                     attach=[(decoy, csv_bytes([["x"], [1]]), "text", "csv")])]
        msgs += [_mail(2 + i, b, n2, f"{n2.split()[0].lower()}@{rng.choice(DOMAINS)}", oe, f"Re: {v.one('topic')}", sentence(rng, v))
                 for i, n2 in enumerate(v.people(3))]
        rng.shuffle(msgs)
        dest = f"{HOME}/Documents/{rng.choice(['Incoming', 'From_email', 'Received'])}"
        b.put(dest + "/.keep", "")
        self.tb_setup(b, owner, oe, msgs, inbox_bytes=mbox_mime(msgs))
        b.say(subj=subj, sender=sender, dest=dest)
        out = f"{dest}/{fname}"
        b.oracle(out, content)
        b.evaluator = {"func": "cua22_file_check", "result": vm_file(out),
                       "expected": rule({"checks": [{"type": "contains", "texts": [content.decode().splitlines()[2]]}]})}
        vm_oracle_upload(b)
        b.perturb("empty_file", {out: b""})
        b.est_steps = 8
