"""P3 feasible families for the word processor and the code editor (generator p3, 2026-12-08).

Coverage gaps from the family list + the M1 category summary (research/m1_failure_categories.md, category level):
  * range selection across several paragraphs / lines, where an off-by-one selection is the typical failure (the
    near-miss perturbations are exactly that: one paragraph or line short / one too many);
  * long lists where typing into the combo box beats scrolling (font names, paper formats);
  * verify-after-edit: config files that must still parse after the edit (a broken file scores 0).
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List

from ..core import HOME, Builder, Family, lo_save_postconfig, lo_window, register, rule, vm_file, \
    vm_oracle_lo_roundtrip, vm_oracle_upload
from ..files import docx_bytes, docx_load, docx_save, sentence
from .desktop import CodeFamily
from .office import WriterFamily
from .p3_pairs import say

FONTS = ["DejaVu Serif", "Liberation Mono", "DejaVu Sans Mono", "Liberation Serif", "DejaVu Sans Condensed",
         "Liberation Sans Narrow"]


def _first_words(text: str, n: int = 5) -> str:
    return " ".join(text.split()[:n])


# ============================================================================ Writer: format a range of paragraphs

@register
class WriterRangeFormat(WriterFamily):
    name = "writer_range_format"
    train_n = 40
    generation = "p3"
    ext_metrics = True
    skills = ["range-selection", "paragraph-format", "long-list"]
    clauses = [
        "in {path}, {op1}; leave every other paragraph as it is, then save",
        "{op2}, and nothing else; save the file",
        "only part of {path} should change: {op3}. Save afterwards",
        "edit {path}: {op1}. Every other paragraph stays untouched; save when done",
    ]

    def build(self, p, b):
        rng = b.rng
        blocks = self.doc(b, n_par=rng.randint(6, 9))
        seen = set()
        for blk in blocks[1:]:   # every body paragraph must be identifiable by its first six words
            tries = 0
            while (_first_words(blk["p"], 6).lower() in seen or blk["p"] in seen) and tries < 50:
                blk["p"] = " ".join(sentence(rng, b.v) for _ in range(rng.randint(2, 3)))
                tries += 1
            seen.add(_first_words(blk["p"], 6).lower())
        path = f"{HOME}/{rng.choice(['Documents', 'Desktop'])}/{rng.choice(['notes', 'chapter', 'minutes', 'draft'])}_{b.v.one('project').lower()}.docx"
        data = docx_bytes(blocks)
        self.setup(b, path, data)
        body = blocks[1:]
        k = rng.randint(2, min(4, len(body) - 2))
        i0 = rng.randint(0, len(body) - k)
        rng_idx = list(range(i0, i0 + k))
        kind = rng.choice(["font", "bullets", "indent", "spacing"])
        font = rng.choice(FONTS)
        cm = rng.choice([1.0, 1.5, 2.0])
        sp, sp_word = rng.choice([(1.5, "1.5"), (2.0, "double")])
        op = {"font": "set the font of {P} to \"" + font + "\"", "bullets": "turn {P} into a bulleted list",
              "indent": "indent {P} by " + f"{cm:g}" + " cm from the left", "spacing": "give {P} " + sp_word + " line spacing"}[kind]
        a_, z_ = _first_words(body[i0]["p"], 6), _first_words(body[i0 + k - 1]["p"], 6)
        P1 = f"the {k} paragraphs from the one beginning \"{a_}\" through the one beginning \"{z_}\""
        P2 = f"paragraphs {i0 + 1} to {i0 + k} of the body of {path} (the title line is not counted)"
        P3 = f"the block of paragraphs that starts with \"{a_}\" and ends with the paragraph starting \"{z_}\""
        say(b, self.clauses, holdout=True, path=path, op1=op.replace("{P}", P1), op2=op.replace("{P}", P2),
            op3=op.replace("{P}", P3))

        def apply(idxs):
            d = docx_load(data)
            paras = [q for q in d.paragraphs if q.text.strip()][1:]
            from docx.shared import Cm
            for ix in idxs:
                q = paras[ix]
                if kind == "font":
                    for r in q.runs:
                        r.font.name = font
                elif kind == "bullets":
                    q.style = d.styles["List Bullet"]
                elif kind == "indent":
                    q.paragraph_format.left_indent = Cm(cm)
                else:
                    q.paragraph_format.line_spacing = sp
            return docx_save(d)

        def prop(on):
            if kind == "font":
                return {"font": font} if on else {"not_font": font}
            if kind == "bullets":
                return {"list": on}
            if kind == "indent":
                return {"indent_min_cm": cm - 0.1, "indent_max_cm": cm + 0.1} if on else {"indent_max_cm": 0.3}
            return {"spacing": [sp - 0.05, sp + 0.05]} if on else {"spacing": [0.9, 1.2]}
        checks = []
        for ix, blk in enumerate(body):
            checks.append(dict({"contains": blk["p"]}, **prop(ix in rng_idx)))
        checks.append({"paragraph_order": [blk["p"] for blk in body]})
        good = apply(rng_idx)
        self.finish(b, path, good, {"func": "cua22_docx_para_check", "result": vm_file(path), "expected": rule({"checks": checks})})
        b.perturb("one_short", {path: apply(rng_idx[:-1])})
        nxt = i0 + k if i0 + k < len(body) else i0 - 1
        b.perturb("one_extra", {path: apply(sorted(rng_idx + [nxt]))})
        b.extra_meta["range"] = [i0 + 1, i0 + k]
        b.est_steps = 6 if kind != "font" else 7


# ============================================================================ Writer: page layout from long lists

PAPER = {"A5": (14.8, 21.0), "B5 (ISO)": (17.6, 25.0), "Letter": (21.59, 27.94), "Legal": (21.59, 35.56), "A4": (21.0, 29.7),
         "Executive": (18.42, 26.67)}


@register
class WriterPageLayout(WriterFamily):
    name = "writer_page_layout"
    train_n = 30
    generation = "p3"
    ext_metrics = True
    skills = ["page-setup", "long-list", "dialogs"]
    clauses = [
        "set up the pages of {path} as {paper} paper in {orient} orientation with {m} cm margins on all four sides, then save",
        "the printer needs {paper}, {orient}: change {path} accordingly and make every margin {m} cm; save it",
        "page format for {path}: {paper}, {orient}, margins {m} cm left, right, top and bottom. Save the document",
        "reformat {path} for {paper} sheets ({orient}) with {m} cm margins all round, and save",
    ]

    def build(self, p, b):
        rng = b.rng
        blocks = self.doc(b)
        path = f"{HOME}/{rng.choice(['Documents', 'Desktop'])}/{rng.choice(['flyer', 'handout', 'letter', 'report'])}_{b.v.one('city').lower()}.docx"
        data = docx_bytes(blocks)
        self.setup(b, path, data)
        paper = rng.choice(sorted(PAPER))
        orient = rng.choice(["portrait", "landscape"])
        m = rng.choice([1.5, 2.0, 2.5, 3.0])
        say(b, self.clauses, holdout=True, path=path, paper=paper, orient=orient, m=f"{m:g}")
        w, h = PAPER[paper]
        if orient == "landscape":
            w, h = h, w

        def make(pw, ph, mm, land):
            from docx.enum.section import WD_ORIENT
            from docx.shared import Cm
            d = docx_load(data)
            s = d.sections[0]
            s.orientation = WD_ORIENT.LANDSCAPE if land else WD_ORIENT.PORTRAIT
            s.page_width, s.page_height = Cm(pw), Cm(ph)
            s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Cm(mm)
            return docx_save(d)
        good = make(w, h, m, orient == "landscape")
        chk = {"page": {"w_cm": w, "h_cm": h, "left_cm": m, "right_cm": m, "top_cm": m, "bottom_cm": m, "tol_cm": 0.12}}
        self.finish(b, path, good, {"func": "cua22_docx_para_check", "result": vm_file(path), "expected": rule({"checks": [chk]})})
        b.perturb("wrong_orientation", {path: make(h, w, m, orient != "landscape")})
        b.perturb("margins_unchanged", {path: make(w, h, 2.54 if m != 2.5 else 1.0, orient == "landscape")})
        b.est_steps = 9


# ============================================================================ VS Code: operate on a range of lines

def _py_source(b) -> List[str]:
    rng, v = b.rng, b.v
    lines: List[str] = ["import json", "import os", ""]
    names = rng.sample(["load_items", "save_report", "merge_totals", "clean_names", "count_tags", "build_index",
                        "filter_rows", "format_row", "parse_line", "summarise"], 4)
    for fn in names:
        lines.append(f"def {fn}(data, limit={rng.randint(3, 50)}):")
        lines.append(f'    """{sentence(rng, v).rstrip(".")}."""')
        nbody = rng.randint(5, 8)
        var = rng.choice(["total", "result", "acc", "out"])
        lines.append(f"    {var} = []")
        for i in range(nbody):
            t = rng.choice([f"    {var}.append(data[{i}] * {rng.randint(2, 9)})",
                            f"    if len({var}) > limit:",
                            f"    print('step {i}', len({var}))",
                            f"    {var} = [x for x in {var} if x != {rng.randint(0, 9)}]",
                            f"    data = data[{rng.randint(1, 3)}:]"])
            lines.append(t)
            if t.endswith(":"):
                lines.append(f"        {var} = {var}[:limit]")
        lines.append(f"    return {var}")
        lines.append("")
        lines.append("")
    while lines and not lines[-1]:
        lines.pop()
    return lines


@register
class CodeLineRange(CodeFamily):
    name = "vscode_line_range"
    train_n = 40
    generation = "p3"
    ext_metrics = True
    skills = ["range-selection", "text-editing", "status-bar"]
    clauses = [
        "in {file}, {op1} and save",
        "{op2} in {file}; save the file",
        "edit {file}: {op3}, then save",
        "small cleanup in {file}: {op1}. Save when done",
    ]

    def build(self, p, b):
        rng = b.rng
        proj = self.project(b)
        fname = rng.choice(["tools.py", "helpers.py", "pipeline.py", "jobs.py"])
        file = f"{proj}/{fname}"
        src = _py_source(b)
        # candidate ranges: contiguous runs of non-blank lines inside function bodies (indented)
        runs, cur = [], []
        for i, ln in enumerate(src):
            if ln.startswith("    ") and ln.strip():
                cur.append(i)
            else:
                if len(cur) >= 3:
                    runs.append(cur)
                cur = []
        if len(cur) >= 3:
            runs.append(cur)
        run = rng.choice(runs)
        k = rng.randint(2, min(5, len(run) - 1))
        s0 = rng.choice(run[1:len(run) - k + 1]) if len(run) - k >= 1 else run[0]
        idx = list(range(s0, s0 + k))
        kind = rng.choice(["comment", "delete", "indent", "duplicate"])
        b.put(file, "\n".join(src) + "\n")
        b.put(f"{proj}/README.md", f"# {os.path.basename(proj)}\n")
        b.launch(["code", proj, file])
        b.sleep(5)
        b.activate("Visual Studio Code")
        op = {"comment": "comment out {P}", "delete": "delete {P}", "indent": "indent {P} by one more level (4 spaces)",
              "duplicate": "duplicate {P} so that the copy sits directly below the original lines"}[kind]
        first = src[s0].strip()[:40]
        P1 = f"lines {s0 + 1} to {s0 + k} (inclusive)"
        P2 = f"the {k} lines from line {s0 + 1} (`{first}`) to line {s0 + k}"
        P3 = f"exactly lines {s0 + 1}-{s0 + k}, nothing more and nothing less,"
        say(b, self.clauses, holdout=True, file=file, op1=op.replace("{P}", P1), op2=op.replace("{P}", P2),
            op3=op.replace("{P}", P3).replace(", nothing less,", ", nothing less"))

        def apply(ids, how=kind, style=0):
            out = list(src)
            if how == "comment":
                mi = min(len(out[i]) - len(out[i].lstrip()) for i in ids)
                for i in ids:
                    if style == 0:
                        out[i] = out[i][:mi] + "# " + out[i][mi:]
                    elif style == 1:
                        out[i] = "# " + out[i]
                    else:
                        out[i] = out[i][:mi] + "#" + out[i][mi:]
                return out
            if how == "delete":
                return [ln for i, ln in enumerate(out) if i not in ids]
            if how == "indent":
                for i in ids:
                    out[i] = "    " + out[i]
                return out
            block = [out[i] for i in ids]
            return out[:ids[-1] + 1] + block + out[ids[-1] + 1:]
        variants = [apply(idx)] + ([apply(idx, style=1), apply(idx, style=2)] if kind == "comment" else [])
        good = "\n".join(variants[0]) + "\n"
        b.oracle(file, good)
        b.evaluator = {"func": "cua22_text_exact", "result": vm_file(file), "expected": rule({"variants": variants})}
        vm_oracle_upload(b)
        b.perturb("one_short", {file: "\n".join(apply(idx[:-1])) + "\n"})
        b.perturb("one_extra", {file: "\n".join(apply(idx + [s0 + k] if s0 + k < len(src) and src[s0 + k].strip() else [s0 - 1] + idx)) + "\n"})
        b.extra_meta["range"] = [s0 + 1, s0 + k]
        b.est_steps = 6


# ============================================================================ VS Code: config edits that must keep parsing

@register
class CodeConfigEdit(CodeFamily):
    name = "vscode_config_edit"
    train_n = 40
    generation = "p3"
    ext_metrics = True
    skills = ["config-editing", "verify-after-edit", "yaml", "toml", "ini"]
    clauses = [
        "in {file}, {op}. The file must stay valid {fmt}",
        "edit the {fmt} file {file}: {op}; check that it still parses before you finish",
        "{op} in {file} (keep it valid {fmt} and do not change anything else)",
        "config change for {file}: {op}. Re-read the file afterwards to make sure the {fmt} is correct",
    ]

    def build(self, p, b):
        rng = b.rng
        proj = self.project(b)
        fmt = rng.choice(["YAML", "TOML", "INI", "JSON"])
        svc = rng.sample(["api", "worker", "cache", "web", "scheduler", "mailer"], 3)
        port = rng.choice([8001, 8081, 9090, 5050, 7000])
        newsvc = rng.choice([s for s in ["metrics", "proxy", "backup", "search"]])
        newport = rng.choice([9100, 9200, 9300, 9400])
        host = rng.choice(["db.internal", "10.0.0.5", "pg.local"])
        tag = rng.choice(["nightly", "audit", "beta"])
        kind = rng.choice(["add_service", "add_list_item"])
        if fmt == "YAML":
            name = "config.yaml"

            def render(services, tags):
                out = [f"project: {os.path.basename(proj)}", "database:", f"  host: {host}", "  port: 5432", "services:"]
                for s, pt in services:
                    out += [f"  {s}:", f"    port: {pt}", "    replicas: 1"]
                out += ["tags:"] + [f"  - {t}" for t in tags]
                return "\n".join(out) + "\n"
            broken = lambda services, tags: render(services, tags).replace(f"  {services[-1][0]}:\n    port", f"  {services[-1][0]}:\n   port")
        elif fmt == "TOML":
            name = "settings.toml"

            def render(services, tags):
                out = [f'project = "{os.path.basename(proj)}"', f'tags = [{", ".join(json.dumps(t) for t in tags)}]', "",
                       "[database]", f'host = "{host}"', "port = 5432", ""]
                for s, pt in services:
                    out += [f"[services.{s}]", f"port = {pt}", "replicas = 1", ""]
                return "\n".join(out).rstrip() + "\n"
            broken = lambda services, tags: render(services, tags).replace(f'tags = [', 'tags = [ "', 1)
        elif fmt == "INI":
            name = "app.ini"

            def render(services, tags):
                out = ["[project]", f"name = {os.path.basename(proj)}", f"tags = {','.join(tags)}", "", "[database]",
                       f"host = {host}", "port = 5432", ""]
                for s, pt in services:
                    out += [f"[service:{s}]", f"port = {pt}", "replicas = 1", ""]
                return "\n".join(out).rstrip() + "\n"
            broken = lambda services, tags: render(services, tags).replace(f"[service:{services[-1][0]}]", f"[service:{services[-1][0]}")
        else:
            name = "services.json"

            def render(services, tags):
                d = {"project": os.path.basename(proj), "database": {"host": host, "port": 5432},
                     "services": {s: {"port": pt, "replicas": 1} for s, pt in services}, "tags": tags}
                return json.dumps(d, indent=2) + "\n"
            broken = lambda services, tags: render(services, tags).replace(f'"tags"', '"tags",', 1)
        file = f"{proj}/{name}"
        base_svcs = [(s, port + i) for i, s in enumerate(svc)]
        tags0 = ["stable", "internal"]
        b.put(file, render(base_svcs, tags0))
        b.put(f"{proj}/README.md", f"# {os.path.basename(proj)}\nConfiguration lives in {name}.\n")
        b.launch(["code", proj, file])
        b.sleep(5)
        b.activate("Visual Studio Code")
        if kind == "add_service":
            op = f"add a service named {newsvc} on port {newport} with 1 replica, next to the existing services"
            svcs, tags = base_svcs + [(newsvc, newport)], tags0
        else:
            op = f"add \"{tag}\" to the list of tags (keep the existing tags)"
            svcs, tags = base_svcs, tags0 + [tag]
        say(b, self.clauses, holdout=True, file=file, op=op, fmt=fmt)
        good = render(svcs, tags)
        checks = [{"path": ["database", "host"], "op": "eq", "ref": host}]
        if fmt == "INI":
            if kind == "add_service":
                checks += [{"path": [f"service:{newsvc}", "port"], "op": "eq", "ref": str(newport)}] + \
                          [{"path": [f"service:{s}", "port"], "op": "eq", "ref": str(pt)} for s, pt in base_svcs]
            else:
                checks += [{"path": ["project", "tags"], "op": "regex", "ref": "^\\s*" + ",\\s*".join(tags) + "\\s*$"}]
        else:
            if kind == "add_service":
                checks += [{"path": ["services", newsvc, "port"], "op": "eq", "ref": newport}] + \
                          [{"path": ["services", s, "port"], "op": "eq", "ref": pt} for s, pt in base_svcs]
            else:
                checks += [{"path": ["tags"], "op": "set_eq", "ref": tags}]
        b.oracle(file, good)
        b.evaluator = {"func": "cua22_text_parse", "result": vm_file(file),
                       "expected": rule({"format": fmt.lower(), "checks": checks})}
        vm_oracle_upload(b)
        b.perturb("broken_syntax", {file: broken(svcs, tags)})
        if kind == "add_service":
            b.perturb("replaced_last_service", {file: render(base_svcs[:-1] + [(newsvc, newport)], tags)})
        else:
            b.perturb("replaced_tags", {file: render(svcs, [tag])})
        b.est_steps = 7
