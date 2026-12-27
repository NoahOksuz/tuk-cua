"""cua22 metric functions that OSWorld does not have.

They follow OSWorld's metric conventions -- metric(result, expected, **options) -> float in
[0, 1], where `result` / `expected` come from OSWorld getters (vm_file, local_file, rule).
OSWorld files are never edited: call `register()` once in the process that builds the
DesktopEnv, which attaches these functions to `desktop_env.evaluators.metrics` so a task's
evaluator can name them in "func".

Only dependencies already present in envs/osworld are used (openpyxl, python-docx,
python-pptx, Pillow, numpy, scikit-image, pdfplumber).
"""
from __future__ import annotations

import io
import logging
import os
import re
import zipfile
from typing import Any, Dict, List, Optional

logger = logging.getLogger("cua22.metrics")

__all__ = ["cua22_xlsx_freeze", "cua22_docx_check", "cua22_pptx_check", "cua22_image_match",
           "cua22_pdf_text", "cua22_mbox_check", "cua22_zip_names", "cua22_text_lines",
           "cua22_xlsx_check", "cua22_file_check", "cua22_eml_check", "cua22_tb_contact", "cua22_json_settings_any",
           "register"]


def register() -> List[str]:
    """Attach cua22_* metrics to OSWorld's metrics module (call before DesktopEnv(...))."""
    from desktop_env.evaluators import metrics as osw_metrics
    names = [n for n in __all__ if n.startswith("cua22_")]
    for n in names:
        setattr(osw_metrics, n, globals()[n])
    return names


def _norm(s: Optional[str]) -> str:
    return re.sub(r"\s+", " ", (s or "").replace(" ", " ")).strip()


# ---------------------------------------------------------------------- xlsx

def cua22_xlsx_freeze(result: Optional[str], rules: Dict[str, Any]) -> float:
    """Frozen panes by split counts (xSplit/ySplit) rather than topLeftCell, which LibreOffice
    writes as the first *visible* cell and therefore depends on scroll position."""
    if not result or not os.path.exists(result):
        return 0.0
    try:
        import openpyxl
        wb = openpyxl.load_workbook(result)
        ws = wb[rules["sheet"]] if rules.get("sheet") in wb.sheetnames else None
        if ws is None:
            return 0.0
        pane = ws.sheet_view.pane
        if pane is None or pane.state not in ("frozen", "frozenSplit"):
            return 0.0
        rows = int(pane.ySplit or 0)
        cols = int(pane.xSplit or 0)
        return float(rows == int(rules["rows"]) and cols == int(rules["cols"]))
    except Exception as e:  # corrupt file etc.
        logger.warning("cua22_xlsx_freeze: %s", e)
        return 0.0


# ---------------------------------------------------------------------- docx

def _docx_body_paragraphs(doc):
    return [p for p in doc.paragraphs]


def _eff(run, para, prop: str) -> bool:
    """Effective bold/italic/underline of a run (direct -> char style -> para style chain)."""
    v = getattr(run.font, prop)
    if v is not None:
        return bool(v)
    st = run.style
    while st is not None:
        v = getattr(st.font, prop, None)
        if v is not None:
            return bool(v)
        st = st.base_style
    st = para.style
    while st is not None:
        v = getattr(st.font, prop, None)
        if v is not None:
            return bool(v)
        st = st.base_style
    return False


def _char_props(para, prop: str) -> List[bool]:
    out: List[bool] = []
    for r in para.runs:
        out += [_eff(r, para, prop)] * len(r.text)
    return out


def _align_name(para) -> str:
    a = para.alignment
    if a is None:
        st = para.style
        while st is not None and a is None:
            a = st.paragraph_format.alignment
            st = st.base_style
    if a is None:
        return "left"
    n = str(a).split(".")[-1].split(" ")[0].lower()
    return {"justify": "justify", "both": "justify", "distribute": "justify", "start": "left", "end": "right"}.get(n, n)


def cua22_docx_check(result: Optional[str], rules: Dict[str, Any]) -> float:
    """rules = {"checks": [...]} with check types:
      {"type": "paragraphs", "texts": [...]}                 non-empty paragraph texts, in order (whitespace-normalised)
      {"type": "style", "contains": s, "style": "Heading 1"} paragraph equal to s (else every paragraph containing s)
                                                             has that style (name match, case-insensitive)
      {"type": "style_count", "style": s, "count": n}        exactly n non-empty paragraphs with style s
      {"type": "align", "contains": s, "align": "center"}
      {"type": "term_format", "term": t, "prop": "bold", "others": False}
            every occurrence of t is fully formatted; if others is False no other body character is
      {"type": "contains", "texts": [...]} / {"type": "not_contains", "texts": [...]}
    """
    if not result or not os.path.exists(result):
        return 0.0
    try:
        import docx
        doc = docx.Document(result)
    except Exception as e:
        logger.warning("cua22_docx_check: cannot open %s: %s", result, e)
        return 0.0
    paras = _docx_body_paragraphs(doc)
    full = "\n".join(p.text for p in paras)
    for chk in rules.get("checks", []):
        t = chk["type"]
        if t in _DOCX_EXTRA:
            try:
                if not _docx_extra(result, doc, chk):
                    return 0.0
            except Exception as e:
                logger.warning("cua22_docx_check %s: %s", t, e)
                return 0.0
            continue
        if t == "paragraphs":
            got = [_norm(p.text) for p in paras if _norm(p.text)]
            if got != [_norm(x) for x in chk["texts"]]:
                logger.info("paragraphs mismatch: %s", got)
                return 0.0
        elif t in ("style", "align"):
            needle = _norm(chk["contains"])
            # a paragraph that *is* the needle wins over paragraphs that merely contain it
            hits = [p for p in paras if _norm(p.text) == needle] or [p for p in paras if needle in _norm(p.text)]
            if not hits:
                return 0.0
            for p in hits:
                if t == "style":
                    names = []
                    st = p.style
                    if st is not None:
                        names = [st.name or "", st.style_id or ""]
                    want = chk["style"].lower().replace(" ", "")
                    if not any(n.lower().replace(" ", "") == want for n in names):
                        return 0.0
                else:
                    if _align_name(p) != chk["align"]:
                        return 0.0
        elif t == "style_count":
            want = chk["style"].lower().replace(" ", "")
            n = sum(1 for p in paras if _norm(p.text) and p.style is not None and
                    want in ((p.style.name or "").lower().replace(" ", ""), (p.style.style_id or "").lower()))
            if n != chk["count"]:
                return 0.0
        elif t == "term_format":
            term, prop = chk["term"], chk["prop"]
            found = 0
            for p in paras:
                if p.style is not None and (p.style.name or "").lower().startswith(("heading", "title")):
                    continue
                flags = _char_props(p, prop)
                text = "".join(r.text for r in p.runs)
                if len(flags) != len(text):
                    continue
                covered = [False] * len(text)
                for m in re.finditer(re.escape(term), text):
                    found += 1
                    if not all(flags[m.start():m.end()]):
                        return 0.0
                    for k in range(m.start(), m.end()):
                        covered[k] = True
                if not chk.get("others", False):
                    for k, ch in enumerate(text):
                        if not covered[k] and flags[k] and ch.strip():
                            return 0.0
            if found < chk.get("min_occurrences", 1):
                return 0.0
        elif t == "contains":
            if not all(_norm(x) in _norm(full) for x in chk["texts"]):
                return 0.0
        elif t == "not_contains":
            if any(_norm(x) in _norm(full) for x in chk["texts"]):
                return 0.0
        else:
            raise ValueError(f"unknown docx check {t}")
    return 1.0


_DOCX_EXTRA = {"track_changes", "margins", "table_rows", "all_text_contains", "all_text_not_contains", "heading_texts"}


def _docx_extra(path: str, doc, chk) -> bool:
    """v2 docx checks:
      track_changes {"value": True}                 settings.xml records changes (w:trackRevisions)
      margins {"left_cm", "right_cm", "tol_cm"}     first section's page margins
      table_rows {"rows": [[...]], "tol"}           some table has a row matching each expected row (cells compared
                                                    as numbers when both parse, else text; row may have extra cells)
      all_text_contains / all_text_not_contains {"texts"}   body paragraphs + table cells
      heading_texts {"level": n|None, "texts": [...]}       heading paragraphs, in order
    """
    t = chk["type"]
    if t == "track_changes":
        with zipfile.ZipFile(path) as z:
            xml = z.read("word/settings.xml").decode("utf-8", errors="replace") if "word/settings.xml" in z.namelist() else ""
        m = re.search(r"<w:trackRevisions(\s[^>]*)?/?>", xml)
        on = bool(m) and not re.search(r'w:val="(false|0|off)"', m.group(0))
        return on == bool(chk.get("value", True))
    if t == "margins":
        sec = doc.sections[0]
        tol = chk.get("tol_cm", 0.15)
        ok = True
        for side in ("left", "right", "top", "bottom"):
            if f"{side}_cm" in chk:
                v = getattr(sec, f"{side}_margin")
                ok &= v is not None and abs(v.cm - chk[f"{side}_cm"]) <= tol
        return ok
    if t == "table_rows":
        tol = chk.get("tol", 0.01)
        rows = [[_norm(c.text) for c in r.cells] for tb in doc.tables for r in tb.rows]
        for want in chk["rows"]:
            if not any(_row_match(r, want, tol) for r in rows):
                logger.info("table_rows: %r not found", want)
                return False
        return True
    if t in ("all_text_contains", "all_text_not_contains"):
        blob = [_norm(p.text) for p in doc.paragraphs]
        blob += [_norm(c.text) for tb in doc.tables for r in tb.rows for c in r.cells]
        txt = " ".join(blob).lower()
        hit = [_norm(x).lower() in txt for x in chk["texts"]]
        return all(hit) if t == "all_text_contains" else not any(hit)
    if t == "heading_texts":
        lvl = chk.get("level")
        got = []
        for p in doc.paragraphs:
            nm = (p.style.name or "").lower() if p.style is not None else ""
            if nm.startswith("heading") and _norm(p.text):
                if lvl is None or nm.replace(" ", "") == f"heading{lvl}":
                    got.append(_norm(p.text))
        return got == [_norm(x) for x in chk["texts"]]
    return False


def _row_match(cells: List[str], want: List[Any], tol: float) -> bool:
    """want's items must appear in order as cells of the row (row may have extra cells)."""
    j = 0
    for c in cells:
        if j < len(want) and _same(c, want[j], tol):
            j += 1
    return j == len(want)


# ---------------------------------------------------------------------- pptx

def _slide_title(slide) -> str:
    try:
        if slide.shapes.title is not None:
            return _norm(slide.shapes.title.text_frame.text)
    except Exception:
        pass
    for sh in slide.shapes:  # fallback: first placeholder / text shape
        if sh.has_text_frame and _norm(sh.text_frame.text):
            return _norm(sh.text_frame.text)
    return ""


def _slide_texts(slide) -> List[str]:
    out = []
    for sh in slide.shapes:
        if sh.has_text_frame:
            for p in sh.text_frame.paragraphs:
                t = _norm("".join(r.text for r in p.runs))
                if t:
                    out.append(t)
    return out


def cua22_pptx_check(result: Optional[str], rules: Dict[str, Any]) -> float:
    """rules = {"checks": [...]}:
      {"type": "count", "value": n}
      {"type": "titles", "value": [...]}                          slide titles in order
      {"type": "text_contains", "slide": i, "texts": [...]}      0-based slide index
      {"type": "text_not_contains", "slide": i, "texts": [...]}
      {"type": "notes", "slide": i, "contains": s}
      {"type": "title_prop", "slide": i, "prop": "bold"|"italic"|"underline", "value": True}
      {"type": "title_color", "slide": i, "rgb": "FF0000"}
      {"type": "pictures", "slide": i, "min": 1}
    """
    if not result or not os.path.exists(result):
        return 0.0
    try:
        from pptx import Presentation
        prs = Presentation(result)
    except Exception as e:
        logger.warning("cua22_pptx_check: %s", e)
        return 0.0
    slides = list(prs.slides)
    for chk in rules.get("checks", []):
        t = chk["type"]
        i = chk.get("slide", 0)
        if t in _PPTX_EXTRA:
            try:
                if not _pptx_extra(prs, slides, chk):
                    return 0.0
            except Exception as e:
                logger.warning("cua22_pptx_check %s: %s", t, e)
                return 0.0
            continue
        if t != "count" and t != "titles" and i >= len(slides):
            return 0.0
        if t == "count":
            if len(slides) != chk["value"]:
                return 0.0
        elif t == "titles":
            if [_slide_title(s) for s in slides] != [_norm(x) for x in chk["value"]]:
                return 0.0
        elif t == "text_contains":
            blob = " ".join(_slide_texts(slides[i]))
            if not all(_norm(x) in blob for x in chk["texts"]):
                return 0.0
        elif t == "text_not_contains":
            blob = " ".join(_slide_texts(slides[i]))
            if any(_norm(x) in blob for x in chk["texts"]):
                return 0.0
        elif t == "notes":
            s = slides[i]
            if not s.has_notes_slide:
                return 0.0
            if _norm(chk["contains"]) not in _norm(s.notes_slide.notes_text_frame.text):
                return 0.0
        elif t in ("title_prop", "title_color"):
            title = slides[i].shapes.title
            if title is None:
                return 0.0
            runs = [r for p in title.text_frame.paragraphs for r in p.runs if r.text.strip()]
            if not runs:
                return 0.0
            for r in runs:
                if t == "title_prop":
                    if bool(getattr(r.font, chk["prop"])) != bool(chk["value"]):
                        return 0.0
                else:
                    try:
                        rgb = str(r.font.color.rgb)
                    except Exception:
                        return 0.0
                    if rgb.upper() != chk["rgb"].upper():
                        return 0.0
        elif t == "pictures":
            from pptx.enum.shapes import MSO_SHAPE_TYPE
            n = 0
            for sh in slides[i].shapes:
                if sh.shape_type == MSO_SHAPE_TYPE.PICTURE:
                    n += 1
                elif getattr(sh, "is_placeholder", False):
                    try:
                        if sh.image is not None:
                            n += 1
                    except Exception:
                        pass
            if n < chk.get("min", 1):
                return 0.0
        else:
            raise ValueError(f"unknown pptx check {t}")
    return 1.0


# ---------------------------------------------------------------------- images

def _img_small(im, side: int = 64):
    import numpy as np
    from PIL import Image
    im = im.convert("L")
    w, h = im.size
    k = max(1, max(w, h) // side)
    return np.asarray(im.resize((max(1, w // k), max(1, h // k)), Image.BOX), dtype=np.float64)


def cua22_image_match(result: Optional[str], expected: Optional[str], **options) -> float:
    """Result image must match the gold image.

    The gold file may be a multi-frame TIFF holding several acceptable variants (e.g. the
    different desaturation formulas GIMP offers); the result passes if it matches any frame.
    Match = identical size AND, on the luminance channel,
      * SSIM (full resolution)            >= min_ssim (default 0.9)
      * mean |diff| on a <=64px thumbnail <= max_mad  (default 10 grey levels)
      * Pearson corr on the thumbnail     >= min_corr (default 0.9; skipped for flat golds)
    SSIM alone is not enough: smooth gradients give high SSIM even for inverted images.
    Options: format ("PNG"/"JPEG": container must match), grayscale (result must have no colour).
    """
    if not result or not os.path.exists(result):
        return 0.0
    if not expected or not os.path.exists(expected):
        raise ValueError("gold image missing")
    try:
        import numpy as np
        from PIL import Image, ImageSequence
        from skimage.metrics import structural_similarity as ssim
        im = Image.open(result)
        fmt = (im.format or "").upper()
        if options.get("format") and fmt != options["format"].upper():
            return 0.0
        if options.get("grayscale"):
            rgb = np.asarray(im.convert("RGB"), dtype=np.int16)
            if np.abs(rgb[..., 0] - rgb[..., 1]).mean() > 2 or np.abs(rgb[..., 1] - rgb[..., 2]).mean() > 2:
                return 0.0
        a_full = np.asarray(im.convert("L"), dtype=np.float64)
        a_small = _img_small(im)
        gold_img = Image.open(expected)
        for frame in ImageSequence.Iterator(gold_img):
            g = frame.copy()
            if im.size != g.size:
                continue
            g_full = np.asarray(g.convert("L"), dtype=np.float64)
            g_small = _img_small(g)
            mad = float(np.abs(a_small - g_small).mean())
            if mad > options.get("max_mad", 10.0):
                continue
            if g_small.std() > 3 and a_small.std() > 0:
                corr = float(np.corrcoef(a_small.ravel(), g_small.ravel())[0, 1])
                if corr < options.get("min_corr", 0.9):
                    continue
            if min(a_full.shape) >= 7 and ssim(a_full, g_full, data_range=255) < options.get("min_ssim", 0.9):
                continue
            return 1.0
        return 0.0
    except Exception as e:
        logger.warning("cua22_image_match: %s", e)
        return 0.0


# ---------------------------------------------------------------------- pdf

def cua22_pdf_text(result: Optional[str], rules: Dict[str, Any]) -> float:
    """PDF exists, is a real PDF, has >= min_pages pages and contains every string in `contains`."""
    if not result or not os.path.exists(result):
        return 0.0
    try:
        with open(result, "rb") as f:
            if f.read(5) != b"%PDF-":
                return 0.0
        import pdfplumber
        with pdfplumber.open(result) as pdf:
            if len(pdf.pages) < rules.get("min_pages", 1):
                return 0.0
            text = " ".join((pg.extract_text() or "") for pg in pdf.pages)
        text = _norm(text)
        return float(all(_norm(s) in text for s in rules.get("contains", [])))
    except Exception as e:
        logger.warning("cua22_pdf_text: %s", e)
        return 0.0


# ---------------------------------------------------------------------- thunderbird mbox

def _mbox_messages(path: str) -> List[Dict[str, Any]]:
    import email
    from email.header import decode_header, make_header
    with open(path, "rb") as f:
        data = f.read().replace(b"\r\n", b"\n")
    chunks = re.split(rb"(?m)^From [^\n]*\n", data)
    out = []
    for ch in chunks:
        if not ch.strip():
            continue
        msg = email.message_from_bytes(ch)
        st = msg.get("X-Mozilla-Status")
        deleted = False
        if st:
            try:
                deleted = bool(int(st.strip(), 16) & 0x0008)
            except ValueError:
                pass
        try:
            subj = str(make_header(decode_header(msg.get("Subject", ""))))
        except Exception:
            subj = msg.get("Subject", "")
        out.append({"subject": _norm(subj), "from": _norm(msg.get("From", "")), "deleted": deleted})
    return out


def cua22_mbox_check(result: Any, rules: Dict[str, Any]) -> float:
    """result: path (or list of paths) to Thunderbird mbox files (None = missing folder).
    rules: {"folders": [{"subjects": [...], "exact": bool}, ...]} parallel to result list.
    Deleted-flagged messages (not yet compacted) are ignored; duplicates are collapsed."""
    paths = result if isinstance(result, list) else [result]
    specs = rules["folders"]
    if len(paths) != len(specs):
        return 0.0
    for p, spec in zip(paths, specs):
        want = sorted({_norm(s) for s in spec["subjects"]})
        if p is None or not os.path.exists(p):
            if want:
                return 0.0
            continue
        got = sorted({m["subject"] for m in _mbox_messages(p) if not m["deleted"]})
        if spec.get("exact", True):
            if got != want:
                return 0.0
        elif not set(want) <= set(got):
            return 0.0
    return 1.0


# ---------------------------------------------------------------------- zip / text

def cua22_zip_names(result: Optional[str], rules: Dict[str, Any]) -> float:
    """Zip archive whose member basenames (files only) equal rules['names'] as a set."""
    if not result or not os.path.exists(result):
        return 0.0
    try:
        with zipfile.ZipFile(result) as z:
            names = {os.path.basename(n) for n in z.namelist() if not n.endswith("/")}
            bad = z.testzip()
        if bad is not None:
            return 0.0
        return float(names == set(rules["names"]))
    except Exception:
        return 0.0


def cua22_text_lines(result: Optional[str], rules: Dict[str, Any]) -> float:
    """Non-empty, whitespace-stripped lines equal rules['lines'] (ordered unless ordered=False)."""
    if not result or not os.path.exists(result):
        return 0.0
    try:
        with open(result, encoding="utf-8", errors="replace") as f:
            lines = [_norm(l) for l in f.read().splitlines() if _norm(l)]
    except Exception:
        return 0.0
    want = [_norm(x) for x in rules["lines"]]
    if rules.get("ignore_case"):
        lines = [l.lower() for l in lines]
        want = [w.lower() for w in want]
    if rules.get("ordered", True):
        return float(lines == want)
    return float(sorted(lines) == sorted(want))


# ====================================================================== v2 metrics
# ---------------------------------------------------------------------- shared helpers

def _num(x: Any) -> Optional[float]:
    """Parse numbers the way people type them: 1,234.50 / $12 / 12.5% -> float (None if not a number)."""
    if isinstance(x, bool) or x is None:
        return None
    if isinstance(x, (int, float)):
        return float(x)
    s = str(x).strip().replace(" ", "").replace(" ", "")
    s = re.sub(r"^[\$€£]", "", s)
    s = s.replace(",", "")
    if s.endswith("%"):
        s = s[:-1]
    try:
        return float(s)
    except ValueError:
        return None


def _same(a: Any, b: Any, tol: float = 0.01) -> bool:
    na, nb = _num(a), _num(b)
    if na is not None and nb is not None:
        return abs(na - nb) <= tol + 1e-9
    if (a is None or str(a).strip() == "") and (b is None or str(b).strip() == ""):
        return True
    return _norm(str(a)).lower() == _norm(str(b)).lower()


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _sqref_cells(sqref: str):
    from openpyxl.utils.cell import range_boundaries
    out = []
    for part in (sqref or "").replace(",", " ").split():
        part = part.split("!")[-1].replace("$", "")
        try:
            c1, r1, c2, r2 = range_boundaries(part)
        except Exception:
            continue
        out.append((c1, r1, c2, r2))
    return out


def _covers(sqref: str, cell: str) -> bool:
    from openpyxl.utils.cell import coordinate_from_string, column_index_from_string
    col, row = coordinate_from_string(cell)
    c = column_index_from_string(col)
    return any(c1 <= c <= c2 and r1 <= row <= r2 for c1, r1, c2, r2 in _sqref_cells(sqref))


# ---------------------------------------------------------------------- xlsx (generic)

def _xlsx_sheet_parts(z: zipfile.ZipFile) -> Dict[str, str]:
    """sheet name -> zip member of its worksheet XML."""
    from xml.etree import ElementTree as ET
    wb = ET.fromstring(z.read("xl/workbook.xml"))
    rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
    rid2t = {r.get("Id"): r.get("Target") for r in rels}
    out = {}
    for el in wb.iter():
        if _local(el.tag) == "sheet":
            rid = next((v for k, v in el.attrib.items() if k.endswith("}id")), None)
            t = rid2t.get(rid, "")
            t = t.lstrip("/")
            out[el.get("name")] = t if t.startswith("xl/") else "xl/" + t
    return out


def _rels_targets(z: zipfile.ZipFile, part: str) -> List[str]:
    from xml.etree import ElementTree as ET
    d, f = os.path.split(part)
    rp = f"{d}/_rels/{f}.rels"
    if rp not in z.namelist():
        return []
    out = []
    for r in ET.fromstring(z.read(rp)):
        t = r.get("Target", "")
        if t.startswith("/"):
            out.append(t.lstrip("/"))
        else:
            out.append(os.path.normpath(os.path.join(d, t)).replace("\\", "/"))
    return out


def _charts_of(z: zipfile.ZipFile, sheet_part: Optional[str]) -> List[str]:
    if sheet_part is None:
        return sorted(n for n in z.namelist() if re.match(r"xl/charts/chart\d+\.xml$", n))
    charts = []
    for t in _rels_targets(z, sheet_part):
        if "/drawings/" in t and t.endswith(".xml"):
            charts += [c for c in _rels_targets(z, t) if "/charts/" in c and c.endswith(".xml")]
    return charts


def _chart_info(xml: bytes) -> Dict[str, Any]:
    from xml.etree import ElementTree as ET
    root = ET.fromstring(xml)
    kinds, refs, title, bar_dir = [], [], "", ""
    for el in root.iter():
        ln = _local(el.tag)
        if ln == "plotArea":
            kinds += [_local(c.tag) for c in el if _local(c.tag).endswith("Chart")]
        elif ln == "f" and el.text:
            refs.append(el.text)
        elif ln == "barDir":
            bar_dir = el.get("val", "")
    for el in root.iter():
        if _local(el.tag) == "title":
            title = " ".join(t.text for t in el.iter() if _local(t.tag) == "t" and t.text)
            break
    return {"kinds": kinds, "refs": refs, "title": _norm(title), "bar_dir": bar_dir}


def cua22_xlsx_check(result: Optional[str], rules: Dict[str, Any]) -> float:
    """rules = {"checks": [...]}, all must hold. Check types:
      cells       {"sheet", "values": {"B2": v, ...}, "tol"}       cached values (numbers ~tol, text case-insens.)
      pairs       {"sheet"|None, "pairs": [[label, value]], "tol"} some row has a cell == label and, to its right,
                                                                   a cell == value (placement-free; pivot/summary output)
      chart       {"sheet"|None, "kinds": [...]|None, "min": 1, "ref_cols": [...], "title"}
      pivot       {"min": 1}                                       pivot table parts present
      condfmt     {"sheet", "cells": [...], "op", "value"}        a cellIs rule with that operator/value covers every cell
      validation  {"sheet", "cells": [...], "list": [...]}        list validation with exactly these items covers the cells
      sheets      {"names": [...], "exact": bool}
      formula     {"sheet", "cells": [...], "pattern": regex}      cell holds a formula matching the pattern
      bold        {"sheet", "cells": [...], "value": True}
      autofilter  {"sheet"}
    """
    if not result or not os.path.exists(result):
        return 0.0
    try:
        import openpyxl
        wb_v = openpyxl.load_workbook(result, data_only=True)
        wb_f = openpyxl.load_workbook(result, data_only=False)
        z = zipfile.ZipFile(result)
        parts = _xlsx_sheet_parts(z)
    except Exception as e:
        logger.warning("cua22_xlsx_check: cannot open %s: %s", result, e)
        return 0.0
    from xml.etree import ElementTree as ET

    def ws(wbk, name):
        if name is None:
            return wbk.worksheets[0]
        for w in wbk.worksheets:
            if w.title.strip().lower() == str(name).strip().lower():
                return w
        return None

    def sheet_xml(name):
        for n, pth in parts.items():
            if n.strip().lower() == str(name).strip().lower():
                return ET.fromstring(z.read(pth))
        return None

    for chk in rules.get("checks", []):
        t = chk["type"]
        tol = chk.get("tol", 0.01)
        try:
            if t == "cells":
                cands = list(wb_v.worksheets) if chk.get("any_sheet") else [ws(wb_v, chk.get("sheet"))]
                if not any(w is not None and all(_same(w[c].value, v, tol) for c, v in chk["values"].items()) for w in cands):
                    logger.info("cells: no sheet matches %s", list(chk["values"].items())[:3])
                    return 0.0
            elif t == "pairs":
                sheets = [ws(wb_v, chk["sheet"])] if chk.get("sheet") else list(wb_v.worksheets)
                if any(s is None for s in sheets):
                    return 0.0
                for label, val in chk["pairs"]:
                    ok = False
                    for w in sheets:
                        for row in w.iter_rows(values_only=True):
                            cells = list(row)
                            for i, cv in enumerate(cells):
                                if cv is not None and _norm(str(cv)).lower() == _norm(str(label)).lower():
                                    if any(_num(x) is not None and _same(x, val, tol) for x in cells[i + 1:]):
                                        ok = True
                                        break
                            if ok:
                                break
                        if ok:
                            break
                    if not ok:
                        logger.info("pairs: %r -> %r not found", label, val)
                        return 0.0
            elif t == "chart":
                sp = None
                if chk.get("sheet"):
                    sp = next((pth for n, pth in parts.items() if n.lower() == chk["sheet"].lower()), None)
                    if sp is None:
                        return 0.0
                infos = [_chart_info(z.read(c)) for c in _charts_of(z, sp) if c in z.namelist()]
                good = []
                for inf in infos:
                    if chk.get("kinds") and not any(k in chk["kinds"] for k in inf["kinds"]):
                        continue
                    if chk.get("ref_cols"):
                        cols = {m.group(1) for r in inf["refs"] for m in re.finditer(r"\$?([A-Z]{1,3})\$?\d+", r.split("!")[-1])}
                        if not set(chk["ref_cols"]) <= cols:
                            continue
                    if chk.get("title") and _norm(chk["title"]).lower() not in inf["title"].lower():
                        continue
                    if chk.get("bar_dir") and inf["bar_dir"] != chk["bar_dir"]:
                        continue
                    good.append(inf)
                if len(good) < chk.get("min", 1):
                    return 0.0
            elif t == "pivot":
                n = sum(1 for m in z.namelist() if re.match(r"xl/pivotTables/pivotTable\d+\.xml$", m))
                if n < chk.get("min", 1):
                    return 0.0
            elif t == "condfmt":
                root = sheet_xml(chk["sheet"])
                if root is None:
                    return 0.0
                want_op, want_v = chk["op"], _num(chk["value"])
                rules_found = []
                for cf in root.iter():
                    if _local(cf.tag) != "conditionalFormatting":
                        continue
                    sq = cf.get("sqref", "")
                    for r in cf:
                        if _local(r.tag) == "cfRule" and r.get("type") == "cellIs" and r.get("operator") == want_op:
                            fs = [f.text for f in r if _local(f.tag) == "formula"]
                            if fs and _num(fs[0]) is not None and abs(_num(fs[0]) - want_v) < 1e-9:
                                rules_found.append(sq)
                if not all(any(_covers(sq, c) for sq in rules_found) for c in chk["cells"]):
                    return 0.0
            elif t == "validation":
                root = sheet_xml(chk["sheet"])
                if root is None:
                    return 0.0
                want = sorted(_norm(x).lower() for x in chk["list"])
                found = []
                for dv in root.iter():
                    if _local(dv.tag) != "dataValidation" or dv.get("type") != "list":
                        continue
                    f1 = next((f.text for f in dv if _local(f.tag) == "formula1"), "") or ""
                    if f1.startswith('"'):
                        items = [x.strip().strip('"') for x in re.split(r'[,;]', f1.strip('"'))]
                    else:
                        ref = f1.split("!")
                        w = ws(wb_v, ref[0].strip("'")) if len(ref) == 2 else ws(wb_v, chk["sheet"])
                        items = []
                        if w is not None:
                            for c1, r1, c2, r2 in _sqref_cells(ref[-1]):
                                for rr in range(r1, r2 + 1):
                                    for cc in range(c1, c2 + 1):
                                        v = w.cell(rr, cc).value
                                        if v is not None:
                                            items.append(str(v))
                    if sorted(_norm(x).lower() for x in items if x) == want:
                        found.append(dv.get("sqref", ""))
                if not all(any(_covers(sq, c) for sq in found) for c in chk["cells"]):
                    return 0.0
            elif t == "sheets":
                names = [w.title for w in wb_v.worksheets]
                want = chk["names"]
                if chk.get("exact"):
                    if [n.lower() for n in names] != [n.lower() for n in want]:
                        return 0.0
                elif not {n.lower() for n in want} <= {n.lower() for n in names}:
                    return 0.0
            elif t == "formula":
                w = ws(wb_f, chk.get("sheet"))
                if w is None:
                    return 0.0
                for c in chk["cells"]:
                    v = w[c].value
                    if not (isinstance(v, str) and v.startswith("=") and re.search(chk.get("pattern", "."), v, re.I)):
                        return 0.0
            elif t == "bold":
                w = ws(wb_f, chk.get("sheet"))
                if w is None:
                    return 0.0
                for c in chk["cells"]:
                    if bool(w[c].font and w[c].font.b) != bool(chk.get("value", True)):
                        return 0.0
            elif t == "autofilter":
                w = ws(wb_f, chk.get("sheet"))
                if w is None or not w.auto_filter or not w.auto_filter.ref:
                    return 0.0
            else:
                logger.warning("cua22_xlsx_check: unknown check %s", t)
                return 0.0
        except Exception as e:
            logger.warning("cua22_xlsx_check %s: %s", t, e)
            return 0.0
    return 1.0


# ---------------------------------------------------------------------- pptx (v2 additions)

_PPTX_EXTRA = {"transition", "no_transition", "table", "chart_or_picture", "background", "filled_bodies",
               "adjacent", "title_set", "titles_color_all"}


def _slide_transitions(slide) -> List[str]:
    kinds = []
    for el in slide._element.iter():
        if _local(el.tag) == "transition":
            ch = [_local(c.tag).lower() for c in el if _local(c.tag) not in ("sndAc", "extLst")]
            kinds += ch or ["(none)"]
    return kinds


def _rgb_of_bg(el) -> Optional[str]:
    if el is None:
        return None
    for x in el.iter():
        if _local(x.tag) == "bg":
            for y in x.iter():
                if _local(y.tag) == "srgbClr":
                    return (y.get("val") or "").upper()
            return "(non-solid)"
    return None


def _slide_bg(slide) -> Optional[str]:
    for part in (slide, slide.slide_layout, slide.slide_layout.slide_master):
        c = _rgb_of_bg(part._element)
        if c:
            return c
    return None


def _rgb_close(a: str, b: str, tol: int = 24) -> bool:
    try:
        return all(abs(int(a[i:i + 2], 16) - int(b[i:i + 2], 16)) <= tol for i in (0, 2, 4))
    except Exception:
        return False


def _pptx_extra(prs, slides, chk) -> bool:
    t = chk["type"]
    idx = range(len(slides)) if chk.get("all") else [chk.get("slide", 0)]
    if t == "adjacent":
        titles = [_slide_title(s) for s in slides]
        for a, b in chk["pairs"]:
            a, b = _norm(a), _norm(b)
            if a not in titles or b not in titles or titles.index(b) != titles.index(a) + 1:
                return False
        return True
    if t == "title_set":
        return sorted(_slide_title(s) for s in slides) == sorted(_norm(x) for x in chk["value"])
    for i in idx:
        if i >= len(slides):
            return False
        s = slides[i]
        if t == "transition":
            ks = _slide_transitions(s)
            if not ks:
                return False
            if chk.get("kinds") and not any(k in [x.lower() for x in chk["kinds"]] for k in ks):
                return False
        elif t == "no_transition":
            if _slide_transitions(s):
                return False
        elif t == "table":
            tables = [sh.table for sh in s.shapes if getattr(sh, "has_table", False) and sh.has_table]
            ok = False
            for tb in tables:
                cells = [[_norm(c.text) for c in r.cells] for r in tb.rows]
                if chk.get("rows") and len(cells) != chk["rows"]:
                    continue
                if chk.get("cols") and (not cells or len(cells[0]) != chk["cols"]):
                    continue
                pool = [c.lower() for r in cells for c in r]
                good_tb = True
                for x in chk.get("contains", []):  # multiset match: each expected cell uses up one table cell
                    j = next((k for k, c in enumerate(pool) if _same(x, c)), None)
                    if j is None:
                        good_tb = False
                        break
                    pool.pop(j)
                if good_tb:
                    ok = True
                    break
            if not ok:
                return False
        elif t == "chart_or_picture":
            kind = chk.get("kind", "any")
            has_chart = any(getattr(sh, "has_chart", False) and sh.has_chart for sh in s.shapes)
            has_ole = any(sh.shape_type is not None and "OLE" in str(sh.shape_type) for sh in s.shapes)
            has_pic = any(sh.shape_type is not None and "PICTURE" in str(sh.shape_type) for sh in s.shapes)
            if kind == "chart" and not (has_chart or has_ole):
                return False
            if kind == "picture" and not has_pic:
                return False
            if kind == "any" and not (has_chart or has_ole or has_pic):
                return False
        elif t == "background":
            c = _slide_bg(s)
            if not c or not _rgb_close(c, chk["rgb"].upper(), chk.get("tol", 24)):
                return False
        elif t == "filled_bodies":
            title = s.shapes.title
            tid = title.shape_id if title is not None else None
            n = sum(1 for sh in s.shapes if sh.has_text_frame and sh.shape_id != tid and _norm(sh.text_frame.text)
                    and getattr(sh, "is_placeholder", False))
            if n < chk["min"]:
                return False
        elif t == "titles_color_all":
            title = s.shapes.title
            if title is None:
                return False
            runs = [r for p in title.text_frame.paragraphs for r in p.runs if r.text.strip()]
            for r in runs:
                try:
                    rgb = str(r.font.color.rgb)
                except Exception:
                    rgb = ""
                if not rgb or not _rgb_close(rgb, chk["rgb"].upper(), chk.get("tol", 24)):
                    # inherited from the master/layout title style
                    m = _master_title_rgb(s)
                    if not (m and _rgb_close(m, chk["rgb"].upper(), chk.get("tol", 24)) and not rgb):
                        return False
    return True


def _master_title_rgb(slide) -> Optional[str]:
    for part in (slide.slide_layout, slide.slide_layout.slide_master):
        el = part._element
        for x in el.iter():
            if _local(x.tag) in ("titleStyle",):
                for y in x.iter():
                    if _local(y.tag) == "srgbClr":
                        return (y.get("val") or "").upper()
        for sh in part.placeholders:
            try:
                if sh.placeholder_format.type is not None and "TITLE" in str(sh.placeholder_format.type):
                    for y in sh._element.iter():
                        if _local(y.tag) == "srgbClr":
                            return (y.get("val") or "").upper()
            except Exception:
                continue
    return None


# ---------------------------------------------------------------------- generic files

def _decode_text(data: bytes) -> str:
    for bom, enc in ((b"\xff\xfe", "utf-16-le"), (b"\xfe\xff", "utf-16-be"), (b"\xef\xbb\xbf", "utf-8-sig")):
        if data.startswith(bom):
            return data[len(bom):].decode(enc, errors="replace")
    return data.decode("utf-8", errors="replace")


def cua22_file_check(result: Optional[str], rules: Dict[str, Any]) -> float:
    """rules = {"checks": [...]} on one file:
      magic {"any": ["%PDF", ...]} (bytes prefixes, latin-1 strings) | zip_mimetype {"value"} (ODF)
      zip_member_contains {"member", "texts"} | contains {"texts"} | not_contains {"texts"}
      bom {"value": "utf-16-le"|"utf-16-be"|"utf-8-sig"} | tar_names {"names"} | image {"format", "size"}
      min_size {"bytes"}
    """
    if not result or not os.path.exists(result):
        return 0.0
    try:
        data = open(result, "rb").read()
    except Exception:
        return 0.0
    for chk in rules.get("checks", []):
        t = chk["type"]
        try:
            if t == "magic":
                if not any(data.startswith(m.encode("latin-1")) for m in chk["any"]):
                    return 0.0
            elif t == "min_size":
                if len(data) < chk["bytes"]:
                    return 0.0
            elif t == "zip_mimetype":
                with zipfile.ZipFile(result) as z:
                    if z.read("mimetype").decode().strip() != chk["value"]:
                        return 0.0
            elif t == "zip_member_contains":
                with zipfile.ZipFile(result) as z:
                    txt = re.sub(r"<[^>]+>", " ", z.read(chk["member"]).decode("utf-8", errors="replace"))
                    txt = _norm(html_unescape(txt)).lower()
                if not all(_norm(x).lower() in txt for x in chk["texts"]):
                    return 0.0
            elif t in ("contains", "not_contains"):
                txt = _norm(_decode_text(data)).lower()
                hit = [_norm(x).lower() in txt for x in chk["texts"]]
                if (t == "contains" and not all(hit)) or (t == "not_contains" and any(hit)):
                    return 0.0
            elif t == "bom":
                boms = {"utf-16-le": b"\xff\xfe", "utf-16-be": b"\xfe\xff", "utf-8-sig": b"\xef\xbb\xbf"}
                if not data.startswith(boms[chk["value"]]):
                    return 0.0
            elif t == "tar_names":
                import tarfile
                with tarfile.open(result) as tf:
                    names = {os.path.basename(m.name) for m in tf.getmembers() if m.isfile()}
                if names != set(chk["names"]):
                    return 0.0
            elif t == "image":
                from PIL import Image
                im = Image.open(result)
                if chk.get("format") and (im.format or "").upper() != chk["format"].upper():
                    return 0.0
                if chk.get("size") and list(im.size) != list(chk["size"]):
                    return 0.0
            else:
                logger.warning("cua22_file_check: unknown check %s", t)
                return 0.0
        except Exception as e:
            logger.info("cua22_file_check %s: %s", t, e)
            return 0.0
    return 1.0


def html_unescape(s: str) -> str:
    import html
    return html.unescape(s)


# ---------------------------------------------------------------------- SMTP sink (sent mail)

def _eml_parts(msg):
    body, atts = [], []
    for part in msg.walk():
        if part.is_multipart():
            continue
        fn = part.get_filename()
        if fn:
            atts.append(fn)
            continue
        ct = part.get_content_type()
        if ct in ("text/plain", "text/html"):
            try:
                txt = part.get_payload(decode=True).decode(part.get_content_charset() or "utf-8", errors="replace")
            except Exception:
                txt = str(part.get_payload())
            if ct == "text/html":
                txt = html_unescape(re.sub(r"<[^>]+>", " ", txt))
            body.append(txt)
    return _norm(" ".join(body)).lower(), atts


def cua22_eml_check(result: Optional[str], rules: Dict[str, Any]) -> float:
    """result: the mbox written by the cua22 SMTP sink (every message the client sent).
    rules = {"messages": [{"to": [...], "subject_contains", "body_contains": [...], "attachments": [...]}],
             "exact_count": bool}. Expected messages are matched to distinct sent messages."""
    if not result or not os.path.exists(result):
        return 0.0
    import mailbox
    from email.utils import getaddresses
    try:
        sent = []
        for m in mailbox.mbox(result):
            rcpt = {a.lower() for _, a in getaddresses(m.get_all("To", []) + m.get_all("Cc", []) + m.get_all("X-Cua22-Rcpt", []))}
            body, atts = _eml_parts(m)
            sent.append({"to": rcpt, "subject": _norm(str(m.get("Subject", ""))).lower(), "body": body,
                         "atts": [os.path.basename(a).lower() for a in atts]})
    except Exception as e:
        logger.warning("cua22_eml_check: %s", e)
        return 0.0
    want = rules.get("messages", [])
    if rules.get("exact_count") and len(sent) != len(want):
        return 0.0
    used = set()
    for w in want:
        hit = None
        for i, s in enumerate(sent):
            if i in used:
                continue
            if not {a.lower() for a in w.get("to", [])} <= s["to"]:
                continue
            if w.get("subject_contains") and _norm(w["subject_contains"]).lower() not in s["subject"]:
                continue
            if not all(_norm(x).lower() in s["body"] for x in w.get("body_contains", [])):
                continue
            if not all(a.lower() in s["atts"] for a in w.get("attachments", [])):
                continue
            hit = i
            break
        if hit is None:
            return 0.0
        used.add(hit)
    return 1.0


# ---------------------------------------------------------------------- Thunderbird address books

def cua22_tb_contact(result: Any, rules: Dict[str, Any]) -> float:
    """result: [abook.sqlite, abook.sqlite-wal, history.sqlite, history.sqlite-wal] (None = missing).
    Thunderbird keeps its address books in WAL mode, so a contact can sit in the -wal file until
    the app checkpoints; each db is re-assembled with its -wal before reading. Passes if any book
    (Personal Address Book or Collected Addresses) has a card with this primary email and name
    (DisplayName == "First Last", or FirstName/LastName, or LastName)."""
    import shutil
    import sqlite3
    import tempfile
    paths = result if isinstance(result, list) else [result]
    email, first, last = rules["email"].lower(), rules.get("first", ""), rules.get("last", "")
    for i in range(0, len(paths), 2):
        db = paths[i]
        wal = paths[i + 1] if i + 1 < len(paths) else None
        if not db or not os.path.exists(db):
            continue
        tmp = tempfile.mkdtemp(prefix="cua22tb_")
        try:
            shutil.copyfile(db, os.path.join(tmp, "book.sqlite"))
            if wal and os.path.exists(wal) and os.path.getsize(wal) > 0:
                shutil.copyfile(wal, os.path.join(tmp, "book.sqlite-wal"))
            con = sqlite3.connect(os.path.join(tmp, "book.sqlite"))
            rows = con.execute("SELECT card, name, value FROM properties").fetchall()
            con.close()
        except Exception as e:
            logger.info("cua22_tb_contact: %s: %s", db, e)
            continue
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        cards: Dict[str, Dict[str, str]] = {}
        for card, name, value in rows:
            cards.setdefault(card, {})[name] = value or ""
        for c in cards.values():
            emails = {c.get("PrimaryEmail", "").lower(), c.get("SecondEmail", "").lower()}
            vc = c.get("_vCard", "")
            emails |= {m.lower() for m in re.findall(r"EMAIL[^:\r\n]*:([^\r\n]+)", vc)}
            if email not in emails:
                continue
            dn = _norm(c.get("DisplayName", "") or (re.search(r"\nFN[^:]*:([^\r\n]+)", "\n" + vc) or [None, ""])[1])
            fn, ln = _norm(c.get("FirstName", "")), _norm(c.get("LastName", ""))
            if dn.lower() == f"{first} {last}".lower() or (fn.lower(), ln.lower()) == (first.lower(), last.lower()) \
                    or (ln and ln.lower() == last.lower()) or f";{first};".lower() in vc.lower() and last.lower() in vc.lower():
                return 1.0
    return 0.0


# ---------------------------------------------------------------------- VS Code settings in any scope

def _jsonc(text: str) -> Any:
    import json
    text = re.sub(r"(?m)^\s*//.*$", "", text)
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r",(\s*[}\]])", r"\1", text)
    return json.loads(text) if text.strip() else {}


def cua22_json_settings_any(result: Any, rules: Dict[str, Any]) -> float:
    """result: list of settings.json paths (user, workspace .vscode/settings.json; None = missing).
    Passes if one file has every expected key/value (VS Code's JSON-with-comments accepted)."""
    for p in (result if isinstance(result, list) else [result]):
        if not p or not os.path.exists(p):
            continue
        try:
            with open(p, encoding="utf-8") as f:
                data = _jsonc(f.read())
        except Exception:
            continue
        if isinstance(data, dict) and all(k in data and data[k] == v for k, v in rules["expected"].items()):
            return 1.0
    return 0.0


# ---------------------------------------------------------------------- P3 metrics (generator p3 / h5c probe)
# Defined in metrics_p3.py; re-exported here so register() (which walks __all__) attaches them as well.
from .metrics_p3 import (cua22_prefs_check, cua22_zipxml_check, cua22_image_props, cua22_pdf_check,  # noqa: E402
                         cua22_docx_para_check, cua22_text_parse, cua22_text_exact)
__all__ += ["cua22_prefs_check", "cua22_zipxml_check", "cua22_image_props", "cua22_pdf_check",
            "cua22_docx_para_check", "cua22_text_parse", "cua22_text_exact"]
