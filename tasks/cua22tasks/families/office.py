"""LibreOffice Writer and Impress families."""
from __future__ import annotations

import os

from ..core import (HOME, Builder, Family, lo_save_postconfig, lo_window, local_file, register, rule, vm_file,
                    vm_oracle_lo_roundtrip, vm_oracle_upload)
from ..files import (docx_bytes, docx_delete_paragraph, docx_format_term, docx_insert_paragraph_after, docx_load,
                     docx_save, docx_set_text, paragraph, pptx_bytes, pptx_delete_slide, pptx_load, pptx_move_slide,
                     pptx_save, sentence)
from ..grammar import join_and, ordinal

SAVE = "[and save the document|then save it|and save|]"


def _place(b: Builder, ext: str) -> str:
    d = b.rng.choice([HOME + "/Desktop", HOME + "/Documents", HOME])
    return f"{d}/{b.v.filename(ext)}"


def _ctx(b: Builder, path: str, app: str) -> str:
    n = os.path.basename(path)
    return b.rng.choice([f"{n} is open in LibreOffice {app}.", f"The document {n} is open.", f"In {n}:", ""])


class WriterFamily(Family):
    domain = "libreoffice_writer"
    apps = ["libreoffice_writer"]
    vm_oracle_kind = "lo_roundtrip"

    def doc(self, b: Builder, n_par=None, title=True, term=None, k_term=0):
        """Generate a short report: title + paragraphs (some containing `term`)."""
        rng, v = b.rng, b.v
        blocks = []
        topic = v.one("topic")
        if title:
            blocks.append({"p": f"{topic.title()} - {v.one('project')}"})
        n_par = n_par or rng.randint(4, 7)
        term_pars = set(rng.sample(range(n_par), min(k_term, n_par))) if k_term else set()
        for i in range(n_par):
            ss = [sentence(rng, v, topic=topic) for _ in range(rng.randint(2, 3))]
            if i in term_pars:
                j = rng.randrange(len(ss))
                ss[j] = sentence(rng, v, topic=topic, term=term) if "{term}" else ss[j]
                if term not in ss[j]:
                    ss[j] = ss[j][:-1] + f", including the {term}."
            text = " ".join(ss)
            if term and i not in term_pars:
                text = text.replace(term, "plan")
            blocks.append({"p": text})
        return blocks

    def setup(self, b: Builder, path: str, data: bytes):
        b.put(path, data)
        b.open(path)

    def finish(self, b: Builder, path: str, good: bytes, evaluator: dict):
        b.oracle(path, good)
        ev = {"postconfig": lo_save_postconfig(lo_window(path))}
        ev.update(evaluator)
        b.evaluator = ev
        vm_oracle_lo_roundtrip(b, path)

    def docx_gold_eval(self, b, path, good):
        gold = b.gold("gold.docx", good)
        return {"func": "compare_docx_files", "result": vm_file(path), "expected": local_file(gold)}


@register
class WriterReplaceTerm(WriterFamily):
    name = "writer_replace_term"
    skills = ["find-replace", "editing"]
    clauses = [
        "replace every occurrence of \"{old}\" with \"{new}\" in the document",
        "change all instances of the word {old} to {new}",
        "the term \"{old}\" should be \"{new}\" throughout the text; fix every occurrence",
        "use Find & Replace to swap {old} for {new} everywhere",
        "update the document so it says \"{new}\" wherever it currently says \"{old}\"",
    ]

    def build(self, p, b):
        old = b.v.one("term")
        new = b.rng.choice([t for t in b.v.items("term") if t != old] + ["timeline", "roadmap", "allowance"])
        blocks = self.doc(b, term=old, k_term=b.rng.randint(2, 4))
        path = _place(b, "docx")
        init = docx_bytes(blocks)
        self.setup(b, path, init)
        b.say(context=_ctx(b, path, "Writer"), suffix=SAVE, old=old, new=new)
        good_blocks = [{"p": blk["p"].replace(old, new)} for blk in blocks]
        good = docx_bytes(good_blocks)
        self.finish(b, path, good, self.docx_gold_eval(b, path, good))
        first = []
        done = False
        for blk in blocks:
            t = blk["p"]
            if old in t and not done:
                t = t.replace(old, new, 1)
                done = True
            first.append({"p": t})
        b.perturb("first_only", {path: docx_bytes(first)})
        b.perturb("capitalised", {path: docx_bytes([{"p": blk["p"].replace(old, new.capitalize())} for blk in blocks])})
        b.est_steps = 6


@register
class WriterInsertParagraph(WriterFamily):
    name = "writer_insert_paragraph"
    skills = ["editing", "typing"]
    clauses = [
        "add a new paragraph right after the paragraph that begins with \"{anchor}\", reading: {text}",
        "insert the sentence \"{text}\" as its own paragraph directly below the one starting \"{anchor}\"",
        "after the paragraph beginning \"{anchor}\", put a new paragraph with exactly this text: {text}",
        "type a new paragraph \"{text}\" immediately following the paragraph that starts with \"{anchor}\"",
    ]

    def build(self, p, b):
        blocks = self.doc(b)
        k = b.rng.randint(1, len(blocks) - 2)
        anchor = " ".join(blocks[k]["p"].split()[:5])
        text = sentence(b.rng, b.v)
        path = _place(b, "docx")
        self.setup(b, path, docx_bytes(blocks))
        b.say(context=_ctx(b, path, "Writer"), suffix=SAVE, anchor=anchor, text=text)
        good = docx_bytes(blocks[:k + 1] + [{"p": text}] + blocks[k + 1:])
        self.finish(b, path, good, self.docx_gold_eval(b, path, good))
        b.perturb("appended_at_end", {path: docx_bytes(blocks + [{"p": text}])})
        b.perturb("typo", {path: docx_bytes(blocks[:k + 1] + [{"p": text.replace(" ", "  ", 1).rstrip('.')}] + blocks[k + 1:])})
        b.perturb("merged_into_anchor", {path: docx_bytes(blocks[:k] + [{"p": blocks[k]["p"] + " " + text + "x"}] + blocks[k + 1:])})
        b.est_steps = 5


@register
class WriterDeleteParagraph(WriterFamily):
    name = "writer_delete_paragraph"
    skills = ["editing", "selection"]
    clauses = [
        "delete the paragraph that starts with \"{anchor}\"",
        "remove the whole paragraph beginning \"{anchor}\" from the document",
        "the paragraph starting with \"{anchor}\" is outdated; take it out completely",
        "cut the {ord} paragraph after the title (the one beginning \"{anchor}\")",
    ]

    def build(self, p, b):
        blocks = self.doc(b)
        k = b.rng.randint(1, len(blocks) - 1)
        anchor = " ".join(blocks[k]["p"].split()[:5])
        path = _place(b, "docx")
        self.setup(b, path, docx_bytes(blocks))
        b.say(context=_ctx(b, path, "Writer"), suffix=SAVE, anchor=anchor, ord=ordinal(k))
        good = docx_bytes(blocks[:k] + blocks[k + 1:])
        self.finish(b, path, good, self.docx_gold_eval(b, path, good))
        kk = k + 1 if k + 1 < len(blocks) else k - 1
        b.perturb("deleted_neighbour", {path: docx_bytes(blocks[:kk] + blocks[kk + 1:])})
        first_sentence_left = blocks[:k] + [{"p": blocks[k]["p"].split(". ")[0] + "."}] + blocks[k + 1:]
        b.perturb("partial_delete", {path: docx_bytes(first_sentence_left)})
        b.est_steps = 4


@register
class WriterHeadingStyles(WriterFamily):
    name = "writer_heading_styles"
    skills = ["styles", "formatting"]
    ext_metrics = True
    clauses = [
        "apply the paragraph style \"{style}\" to the section titles {heads}",
        "format the lines {heads} as {style} (use the paragraph style, not just bold)",
        "turn {heads} into proper {style} headings using the styles list",
        "set the style of the section headings ({heads}) to {style}",
    ]

    def build(self, p, b):
        rng, v = b.rng, b.v
        style = rng.choice(["Heading 1", "Heading 2"])
        heads = rng.sample(["Background", "Goals", "Timeline", "Budget", "Risks", "Next Steps", "Team", "Scope",
                            "Results", "Open Questions"], rng.randint(2, 4))
        blocks = [{"p": f"{v.one('topic').title()} Notes"}]
        for h in heads:
            blocks.append({"p": h})
            blocks.append({"p": paragraph(rng, v, 2)})
        path = _place(b, "docx")
        self.setup(b, path, docx_bytes(blocks))
        b.say(context=_ctx(b, path, "Writer"), suffix=SAVE, style=style, heads=join_and([f'"{h}"' for h in heads]))
        good_blocks = [dict(x, style=style) if x["p"] in heads else x for x in blocks]
        checks = [{"type": "style", "contains": h, "style": style} for h in heads]
        checks.append({"type": "style_count", "style": style, "count": len(heads)})
        checks.append({"type": "paragraphs", "texts": [x["p"] for x in blocks]})
        self.finish(b, path, docx_bytes(good_blocks),
                    {"func": "cua22_docx_check", "result": vm_file(path), "expected": rule({"checks": checks})})
        b.perturb("one_missed", {path: docx_bytes([dict(x, style=style) if x["p"] in heads[1:] else x for x in blocks])})
        b.perturb("wrong_level", {path: docx_bytes([dict(x, style="Heading 3") if x["p"] in heads else x for x in blocks])})
        b.perturb("body_styled_too", {path: docx_bytes([dict(x, style=style) if (x["p"] in heads or i == 2) else x for i, x in enumerate(blocks)])})
        b.est_steps = 3 * len(heads)


@register
class WriterTermFormat(WriterFamily):
    name = "writer_term_format"
    skills = ["character-formatting", "find-replace"]
    ext_metrics = True
    clauses = [
        "make every occurrence of the word \"{term}\" {fmt}, and nothing else",
        "format all instances of \"{term}\" in the body text as {fmt}",
        "{fmt_cap} each \"{term}\" in the document (only that word)",
        "highlight the word {term} by making it {fmt} wherever it appears",
    ]

    def build(self, p, b):
        term = b.v.one("term")
        prop, fmt = b.rng.choice([("bold", "bold"), ("italic", "italic"), ("underline", "underlined")])
        blocks = self.doc(b, title=False, term=term, k_term=b.rng.randint(2, 4))
        path = _place(b, "docx")
        init = docx_bytes(blocks)
        self.setup(b, path, init)
        b.say(context=_ctx(b, path, "Writer"), suffix=SAVE, term=term, fmt=fmt, fmt_cap={"bold": "Bold", "italic": "Italicise", "underline": "Underline"}[prop])

        def fmt_doc(only_first=False, whole=False):
            d = docx_load(init)
            done = False
            for para in d.paragraphs:
                if term in para.text and not (only_first and done):
                    if whole:
                        for r in para.runs:
                            setattr(r, prop, True)
                    else:
                        docx_format_term(para, term, prop)
                    done = True
            return docx_save(d)
        n_occ = sum(blk["p"].count(term) for blk in blocks)
        checks = [{"type": "term_format", "term": term, "prop": prop, "others": False, "min_occurrences": n_occ},
                  {"type": "paragraphs", "texts": [x["p"] for x in blocks]}]
        self.finish(b, path, fmt_doc(), {"func": "cua22_docx_check", "result": vm_file(path), "expected": rule({"checks": checks})})
        b.perturb("first_only", {path: fmt_doc(only_first=True)})
        b.perturb("whole_paragraphs", {path: fmt_doc(whole=True)})
        b.est_steps = 4 + 2 * n_occ


@register
class WriterAlignment(WriterFamily):
    name = "writer_alignment"
    skills = ["paragraph-formatting"]
    ext_metrics = True
    clauses = [
        "{a1} the title line and {a2} the line \"{sig}\"",
        "make the title {a1w} and the closing line \"{sig}\" {a2w}",
        "set the alignment of the first line to {a1w} and of \"{sig}\" to {a2w}",
        "align the heading {a1w} and the signature line ({sig}) {a2w}",
    ]
    VERB = {"center": ("center", "centered"), "right": ("right-align", "right-aligned"), "justify": ("justify", "justified")}

    def build(self, p, b):
        a1 = b.rng.choice(["center", "right"])
        a2 = b.rng.choice(["right", "center"])
        blocks = self.doc(b, n_par=b.rng.randint(2, 4))
        sig = f"{b.v.person()}, {b.v.one('dept')}"
        blocks.append({"p": sig})
        title = blocks[0]["p"]
        path = _place(b, "docx")
        self.setup(b, path, docx_bytes(blocks))
        b.say(context=_ctx(b, path, "Writer"), suffix=SAVE, a1=self.VERB[a1][0], a2=self.VERB[a2][0],
              a1w=self.VERB[a1][1], a2w=self.VERB[a2][1], sig=sig)
        good = [dict(blocks[0], align=a1)] + blocks[1:-1] + [dict(blocks[-1], align=a2)]
        checks = [{"type": "align", "contains": title, "align": a1}, {"type": "align", "contains": sig, "align": a2},
                  {"type": "align", "contains": blocks[1]["p"][:40], "align": "left"},
                  {"type": "paragraphs", "texts": [x["p"] for x in blocks]}]
        self.finish(b, path, docx_bytes(good), {"func": "cua22_docx_check", "result": vm_file(path), "expected": rule({"checks": checks})})
        b.perturb("swapped", {path: docx_bytes([dict(blocks[0], align=a2)] + blocks[1:-1] + [dict(blocks[-1], align=a1 if a1 != a2 else "justify")])})
        b.perturb("everything_aligned", {path: docx_bytes([dict(x, align=a1) for x in blocks[:-1]] + [dict(blocks[-1], align=a2)])})
        b.est_steps = 5


@register
class WriterTableFill(WriterFamily):
    name = "writer_table_fill"
    skills = ["tables", "arithmetic", "editing"]
    clauses = [
        "fill in the empty Total column of the table (Quantity x Unit Price, written with two decimals like 12.50)",
        "complete the table: every row's Total should be Quantity times Unit Price, shown with 2 decimal places",
        "compute the missing totals in the table (qty x price) and type them in with two decimals",
        "the Total cells in the table are blank; enter quantity multiplied by unit price for each row, formatted like 7.00",
    ]

    def build(self, p, b):
        items = b.v.products(b.rng.randint(3, 6))
        rows = [[it, b.rng.randint(1, 12), round(b.rng.uniform(1, 90), 2)] for it in items]
        head = ["Item", "Quantity", "Unit Price", "Total"]
        tbl0 = [head] + [[r[0], str(r[1]), f"{r[2]:.2f}", ""] for r in rows]
        tbl1 = [head] + [[r[0], str(r[1]), f"{r[2]:.2f}", f"{r[1] * r[2]:.2f}"] for r in rows]
        intro = {"p": f"Purchase request for the {b.v.one('dept')} team, prepared by {b.v.person()}."}
        path = _place(b, "docx")
        self.setup(b, path, docx_bytes([intro, {"table": tbl0}]))
        b.say(context=_ctx(b, path, "Writer"), suffix=SAVE)
        good = docx_bytes([intro, {"table": tbl1}])
        gold = b.gold("gold.docx", good)
        self.finish(b, path, good, {"func": "compare_docx_tables", "result": vm_file(path), "expected": local_file(gold)})
        bad = [list(r) for r in tbl1]
        bad[-1][3] = f"{float(bad[-1][3]) + 1:.2f}"
        b.perturb("one_wrong", {path: docx_bytes([intro, {"table": bad}])})
        nodec = [head] + [[r[0], str(r[1]), f"{r[2]:.2f}", f"{r[1] * r[2]:g}"] for r in rows]
        if nodec != tbl1:
            b.perturb("no_two_decimals", {path: docx_bytes([intro, {"table": nodec}])})
        b.est_steps = 3 + 2 * len(rows)


@register
class WriterExportPdf(WriterFamily):
    name = "writer_export_pdf"
    skills = ["export", "file-formats"]
    ext_metrics = True
    vm_oracle_kind = "file"
    clauses = [
        "export this document as a PDF to {out}",
        "save a PDF version of the document at {out}",
        "create {out} by exporting the open document to PDF",
        "produce a PDF copy named {name} in {dir}",
    ]

    def build(self, p, b):
        blocks = self.doc(b)
        path = _place(b, "docx")
        self.setup(b, path, docx_bytes(blocks))
        outdir = b.rng.choice([os.path.dirname(path), HOME + "/Documents", HOME + "/Desktop"])
        name = os.path.splitext(os.path.basename(path))[0] + b.rng.choice(["", "_final", "-print"]) + ".pdf"
        out = f"{outdir}/{name}"
        b.say(context=_ctx(b, path, "Writer"), out=out, name=name, dir=outdir)
        pdf = _tiny_pdf([blocks[0]["p"], blocks[1]["p"][:60]])
        b.oracle(out, pdf)
        b.evaluator = {"func": "cua22_pdf_text", "result": vm_file(out),
                       "expected": rule({"contains": [blocks[0]["p"], " ".join(blocks[1]["p"].split()[:6])], "min_pages": 1})}
        vm_oracle_upload(b)
        b.perturb("docx_renamed_to_pdf", {out: docx_bytes(blocks)})
        b.perturb("wrong_document", {out: _tiny_pdf(["Unrelated text", "nothing here"])})
        b.est_steps = 6


def _tiny_pdf(lines) -> bytes:
    """Minimal valid single-page PDF with the given text lines (Helvetica)."""
    def esc(s):
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    y = 750
    content = "BT /F1 11 Tf "
    for ln in lines:
        content += f"1 0 0 1 50 {y} Tm ({esc(ln)}) Tj "
        y -= 18
    content += "ET"
    objs = ["<< /Type /Catalog /Pages 2 0 R >>", "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
            f"<< /Length {len(content)} >>\nstream\n{content}\nendstream",
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out = "%PDF-1.4\n"
    offs = []
    for i, o in enumerate(objs, 1):
        offs.append(len(out))
        out += f"{i} 0 obj\n{o}\nendobj\n"
    x = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n" + "".join(f"{o:010d} 00000 n \n" for o in offs)
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{x}\n%%EOF\n"
    return out.encode("latin-1")


# =============================================================================== Impress

# LibreOffice AutoCorrect ("Replace dashes", on by default) turns a typed "A - B" into "A \u2013 B" (en dash) as soon as
# the next word is typed; manual repairs can leave other dash characters. cua22_pptx_check compares text literally, so
# expected strings with a spaced ASCII hyphen are also accepted with U+2010-U+2015 or U+2212 in its place: one
# alternative per dash character (the same character in every string of it); negative checks stay literal.
DASHES = ("\u2010", "\u2011", "\u2012", "\u2013", "\u2014", "\u2015", "\u2212")
_DASH_KEYS = {"text_contains": "texts", "titles": "value", "title_set": "value", "notes": "contains"}


def _dash_strings(chk):
    k = _DASH_KEYS.get(chk.get("type"))
    v = chk.get(k) if k else None
    return k, ([v] if isinstance(v, str) else list(v or []))


def dash_variants(checks):
    """[checks] plus one copy per DASHES character with " - " replaced in the positive text checks (only when some
    expected string contains " - ")."""
    if not any(" - " in x for c in checks for x in _dash_strings(c)[1]):
        return [checks]
    out = [checks]
    for d in DASHES:
        alt = []
        for c in checks:
            k, xs = _dash_strings(c)
            if k and any(" - " in x for x in xs):
                v = c[k]
                c = dict(c, **{k: v.replace(" - ", f" {d} ") if isinstance(v, str) else [x.replace(" - ", f" {d} ") for x in v]})
            alt.append(c)
        out.append(alt)
    return out


def pptx_eval(path, check_sets, postconfig=None, result=None) -> dict:
    """cua22_pptx_check evaluator. check_sets: accepted alternatives (lists of checks); one -> a single metric (the
    original form), several -> one cua22_pptx_check per alternative on the same file, conj "or"."""
    post = lo_save_postconfig(lo_window(path)) if postconfig is None else postconfig
    res = vm_file(path) if result is None else result
    if len(check_sets) == 1:
        return {"postconfig": post, "func": "cua22_pptx_check", "result": res, "expected": rule({"checks": check_sets[0]})}
    return {"postconfig": post, "func": ["cua22_pptx_check"] * len(check_sets), "conj": "or",
            "result": [res] * len(check_sets), "expected": [rule({"checks": c}) for c in check_sets]}


class ImpressFamily(Family):
    domain = "libreoffice_impress"
    apps = ["libreoffice_impress"]
    vm_oracle_kind = "lo_roundtrip"
    ext_metrics = True

    def deck(self, b: Builder, n=None):
        rng, v = b.rng, b.v
        n = n or rng.randint(4, 7)
        proj = v.one("project")
        titles = rng.sample(["Agenda", "Overview", "Market Context", "Customer Feedback", "Timeline", "Budget",
                             "Risks", "Team", "Results", "Next Steps", "Open Questions", "Roadmap", "Metrics",
                             "Lessons Learned", "Partners", "Pricing"], n - 1)
        slides = [{"title": f"Project {proj} {rng.choice(['Update', 'Review', 'Kickoff', 'Summary'])}"}]
        for t in titles:
            slides.append({"title": t, "bullets": [sentence(rng, v).rstrip(".") for _ in range(rng.randint(2, 3))]})
        return slides

    def setup(self, b, path, slides):
        data = pptx_bytes(slides)
        b.put(path, data)
        b.open(path)
        return data

    def finish(self, b, path, good, checks, alternatives=()):
        """alternatives: further accepted check lists (conj "or"), next to the dash variants of `checks`."""
        b.oracle(path, good)
        b.evaluator = pptx_eval(path, dash_variants(checks) + [list(a) for a in alternatives])
        vm_oracle_lo_roundtrip(b, path)


@register
class ImpressEditTitle(ImpressFamily):
    name = "impress_edit_title"
    skills = ["editing", "slides"]
    clauses = [
        "change the title of slide {k} from \"{old}\" to \"{new}\"",
        "rename the slide titled \"{old}\" to \"{new}\"",
        "on the {ord} slide, replace the heading {old} with {new}",
        "the title \"{old}\" (slide {k}) should read \"{new}\" instead",
    ]

    def build(self, p, b):
        slides = self.deck(b)
        k = b.rng.randint(2, len(slides))
        old = slides[k - 1]["title"]
        new = b.rng.choice([f"{old} ({b.v.one('city')})", f"{b.v.one('topic').title()}", f"{old} {b.rng.randint(2024, 2028)}"])
        path = _place(b, "pptx")
        self.setup(b, path, slides)
        b.say(context=_ctx(b, path, "Impress"), suffix=SAVE.replace("document", "presentation"), k=k, old=old, new=new, ord=ordinal(k))
        good = [dict(s) for s in slides]
        good[k - 1]["title"] = new
        titles = [s["title"] for s in good]
        self.finish(b, path, pptx_bytes(good), [{"type": "titles", "value": titles}])
        wrong = [dict(s) for s in slides]
        j = k - 2 if k > 1 else k
        wrong[j]["title"] = new
        b.perturb("wrong_slide", {path: pptx_bytes(wrong)})
        app = [dict(s) for s in slides]
        app[k - 1]["title"] = old + " " + new
        b.perturb("appended_not_replaced", {path: pptx_bytes(app)})
        b.est_steps = 4


@register
class ImpressAddSlide(ImpressFamily):
    name = "impress_add_slide"
    skills = ["slides", "layout", "typing"]
    clauses = [
        "add a new slide at the end with the title \"{title}\" and the bullet points {bul}",
        "append a slide titled {title} whose content lists {bul}",
        "create one more slide after the last one: title \"{title}\", body {bul}",
        "insert a final slide named \"{title}\" containing the points {bul}",
    ]

    def build(self, p, b):
        slides = self.deck(b)
        title = b.rng.choice(["Summary", "Action Items", "Contacts", "Decisions", "Q&A", "Appendix", "Thank You"])
        while title in [s["title"] for s in slides]:
            title += " 2"
        # "Name: term", not "Name - term": AutoCorrect rewrites a typed " - " as an en dash (audit 2026-12-06: every
        # teacher demo had a dash-repair detour); a colon followed by a lower-case word triggers no AutoCorrect rule.
        bullets = [b.v.person() + ": " + b.v.one("term"), f"{b.v.one('topic').capitalize()} by {b.rng.choice(['May', 'June', 'July', 'Q3', 'Q4'])}"]
        path = _place(b, "pptx")
        self.setup(b, path, slides)
        b.say(context=_ctx(b, path, "Impress"), suffix=SAVE.replace("document", "presentation"), title=title,
              bul=join_and([f'"{x}"' for x in bullets]))
        good = slides + [{"title": title, "bullets": bullets}]
        checks = [{"type": "count", "value": len(good)}, {"type": "titles", "value": [s["title"] for s in good]},
                  {"type": "text_contains", "slide": len(good) - 1, "texts": bullets}]
        self.finish(b, path, pptx_bytes(good), checks)
        b.perturb("inserted_first", {path: pptx_bytes([good[-1]] + slides)})
        b.perturb("missing_bullet", {path: pptx_bytes(slides + [{"title": title, "bullets": bullets[:1]}])})
        b.est_steps = 7


@register
class ImpressDeleteSlide(ImpressFamily):
    name = "impress_delete_slide"
    skills = ["slides", "slide-sorter"]
    clauses = [
        "delete the slide titled \"{t}\"",
        "remove the \"{t}\" slide from the presentation",
        "the slide called {t} is no longer needed; delete it",
        "take out slide {k} ({t})",
    ]

    def build(self, p, b):
        slides = self.deck(b)
        k = b.rng.randint(2, len(slides))
        path = _place(b, "pptx")
        init = self.setup(b, path, slides)
        b.say(context=_ctx(b, path, "Impress"), suffix=SAVE.replace("document", "presentation"), t=slides[k - 1]["title"], k=k)
        good = slides[:k - 1] + slides[k:]
        self.finish(b, path, pptx_bytes(good), [{"type": "titles", "value": [s["title"] for s in good]}])
        kk = k if k < len(slides) else k - 2
        b.perturb("deleted_wrong", {path: pptx_bytes(slides[:kk] + slides[kk + 1:])})
        emptied = [dict(s) for s in slides]
        emptied[k - 1] = {"title": ""}
        b.perturb("emptied_not_deleted", {path: pptx_bytes(emptied)})
        b.est_steps = 3


@register
class ImpressMoveSlide(ImpressFamily):
    name = "impress_move_slide"
    skills = ["slides", "reordering", "drag-and-drop"]
    clauses = [
        "move the slide \"{t}\" so that it becomes slide {pos}",
        "reorder the deck: \"{t}\" should be the {ord} slide",
        "drag the {t} slide to position {pos}",
        "put slide {k} ({t}) at position {pos}, keeping the other slides in their current order",
    ]

    def build(self, p, b):
        slides = self.deck(b, n=b.rng.randint(5, 7))
        k = b.rng.randint(2, len(slides))
        pos = b.rng.choice([x for x in range(2, len(slides) + 1) if x != k])
        path = _place(b, "pptx")
        self.setup(b, path, slides)
        b.say(context=_ctx(b, path, "Impress"), suffix=SAVE.replace("document", "presentation"), t=slides[k - 1]["title"], pos=pos, ord=ordinal(pos), k=k)
        good = list(slides)
        s = good.pop(k - 1)
        good.insert(pos - 1, s)
        self.finish(b, path, pptx_bytes(good), [{"type": "titles", "value": [x["title"] for x in good]}])
        off = list(slides)
        s2 = off.pop(k - 1)
        off.insert(pos if pos < len(slides) else pos - 2, s2)
        if off != good:
            b.perturb("off_by_one", {path: pptx_bytes(off)})
        b.perturb("duplicated", {path: pptx_bytes(good[:pos] + [s] + good[pos:])})
        b.est_steps = 4


@register
class ImpressSpeakerNotes(ImpressFamily):
    name = "impress_speaker_notes"
    skills = ["slides", "notes-view"]
    clauses = [
        "add the speaker note \"{note}\" to slide {k}",
        "put \"{note}\" into the notes of the slide titled {t}",
        "write the presenter note {note} for the {ord} slide",
        "slide {k} ({t}) needs speaker notes saying: {note}",
    ]

    def build(self, p, b):
        slides = self.deck(b)
        k = b.rng.randint(1, len(slides))
        note = b.rng.choice([f"Mention the {b.v.one('term')} from {b.v.one('city')}.", f"Ask {b.v.person()} to cover this part.",
                             f"Pause here for questions about the {b.v.one('topic')}.", f"Remember: {b.rng.randint(3, 40)} minutes max."])
        path = _place(b, "pptx")
        self.setup(b, path, slides)
        b.say(context=_ctx(b, path, "Impress"), suffix=SAVE.replace("document", "presentation"), note=note, k=k, t=slides[k - 1]["title"], ord=ordinal(k))
        good = [dict(s) for s in slides]
        good[k - 1]["notes"] = note
        checks = [{"type": "notes", "slide": k - 1, "contains": note}, {"type": "titles", "value": [s["title"] for s in slides]},
                  {"type": "text_not_contains", "slide": k - 1, "texts": [note]}]
        self.finish(b, path, pptx_bytes(good), checks)
        wrong = [dict(s) for s in slides]
        wrong[(k % len(slides))]["notes"] = note
        b.perturb("wrong_slide_notes", {path: pptx_bytes(wrong)})
        body = [dict(s) for s in slides]
        body[k - 1] = dict(body[k - 1], bullets=(body[k - 1].get("bullets") or []) + [note])
        b.perturb("typed_on_slide", {path: pptx_bytes(body)})
        b.est_steps = 5


@register
class ImpressTitleBold(ImpressFamily):
    name = "impress_title_format"
    skills = ["character-formatting", "slides"]
    clauses = [
        "make the title of slide {k} {fmt}",
        "format the heading \"{t}\" as {fmt}",
        "on the {ord} slide set the title text to {fmt}",
        "the title {t} should be {fmt}; change only that slide",
    ]

    def build(self, p, b):
        slides = self.deck(b)
        k = b.rng.randint(1, len(slides))
        prop, fmt = b.rng.choice([("bold", "bold"), ("italic", "italic"), ("underline", "underlined")])
        path = _place(b, "pptx")
        init = self.setup(b, path, slides)
        b.say(context=_ctx(b, path, "Impress"), suffix=SAVE.replace("document", "presentation"), k=k, fmt=fmt, t=slides[k - 1]["title"], ord=ordinal(k))

        def styled(idx):
            prs = pptx_load(init)
            for i in idx:
                for para in prs.slides[i].shapes.title.text_frame.paragraphs:
                    for r in para.runs:
                        setattr(r.font, prop, True)
            return pptx_save(prs)
        others = [i for i in range(len(slides)) if i != k - 1][:2]
        checks = [{"type": "title_prop", "slide": k - 1, "prop": prop, "value": True}]
        checks += [{"type": "title_prop", "slide": i, "prop": prop, "value": False} for i in others]
        checks.append({"type": "titles", "value": [s["title"] for s in slides]})
        self.finish(b, path, styled([k - 1]), checks)
        b.perturb("all_titles", {path: styled(range(len(slides)))})
        b.perturb("wrong_slide", {path: styled([others[0]])})
        b.est_steps = 4
