"""cua22 metrics added for P3 (generator p3 / h5c probe), 2026-12-08.

Same conventions as metrics_ext (metric(result, rules) -> float in [0, 1]); metrics_ext imports this module and
lists these names in its __all__, so register() attaches them too. Only stdlib + Pillow / python-docx / pdfplumber
(already in envs/osworld) are used.

  cua22_prefs_check     JSON (Chrome Preferences / Local State, VS Code JSON-with-comments), Mozilla prefs.js, plain
                        text: path checks with ops (eq, in, range, regex, list_has, dict_match, items_match, lines_have)
  cua22_zipxml_check    regex checks on members of a zip container (docx / pptx / odt / epub)
  cua22_image_props     image properties (format, size, mode, dpi, colour count, transparency share)
  cua22_pdf_check       PDF text / page count / orientation
  cua22_docx_para_check per-paragraph properties of a .docx (font, list membership, indent, line spacing)
  cua22_text_parse      a text file must parse as json / yaml / ini / toml and hold the expected values
"""
from __future__ import annotations

import fnmatch
import json
import logging
import os
import re
import zipfile
from typing import Any, Dict, List, Optional

logger = logging.getLogger("cua22.metrics_p3")

__all__ = ["cua22_prefs_check", "cua22_zipxml_check", "cua22_image_props", "cua22_pdf_check",
           "cua22_docx_para_check", "cua22_text_parse", "cua22_text_exact"]

_MISSING = object()


def _norm(s: Optional[str]) -> str:
    return re.sub(r"\s+", " ", (s or "").replace(" ", " ")).strip()


def _jsonc(text: str) -> Any:
    out, i, n, in_str = [], 0, len(text), False
    while i < n:  # strip // and /* */ comments outside strings
        c = text[i]
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
            continue
        if c == '"':
            in_str = True
            out.append(c)
            i += 1
        elif text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j < 0 else j
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            i = n if j < 0 else j + 2
        else:
            out.append(c)
            i += 1
    t = re.sub(r",(\s*[}\]])", r"\1", "".join(out))
    return json.loads(t) if t.strip() else {}


_PREF = re.compile(r'^\s*user_pref\(\s*"((?:[^"\\]|\\.)*)"\s*,\s*(.*?)\s*\)\s*;\s*$')


def parse_prefs_js(text: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for line in text.splitlines():
        m = _PREF.match(line)
        if not m:
            continue
        k, raw = m.group(1), m.group(2)
        try:
            out[k] = json.loads(raw)
        except ValueError:
            out[k] = raw
    return out


def _load_any(path: Optional[str]) -> Any:
    """dict for JSON / prefs.js, {"__text__": str} otherwise; None if missing."""
    if not path or not os.path.exists(path):
        return None
    try:
        raw = open(path, "rb").read().decode("utf-8", errors="replace")
    except Exception:
        return None
    if "user_pref(" in raw:
        return parse_prefs_js(raw)
    try:
        v = _jsonc(raw)
        return v if isinstance(v, (dict, list)) else {"__text__": raw}
    except Exception:
        return {"__text__": raw}


def _get(doc: Any, path: List[Any]) -> Any:
    v = doc
    for k in path:
        if isinstance(v, dict) and k in v:
            v = v[k]
        elif isinstance(v, list) and isinstance(k, int) and -len(v) <= k < len(v):
            v = v[k]
        else:
            return _MISSING
    return v


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _op(value: Any, op: str, ref: Any) -> bool:
    if op == "absent":
        return value is _MISSING
    if op == "present":
        return value is not _MISSING
    if op == "falsy":
        return value is _MISSING or not value
    if op == "eqd":   # eq, or absent because the application dropped a line equal to its built-in default
        return value is _MISSING or _op(value, "eq", ref)
    if value is _MISSING:
        return False
    if op == "eq":
        if isinstance(ref, (int, float)) and not isinstance(ref, bool) and _num(value) is not None and not isinstance(value, bool):
            return abs(_num(value) - ref) < 1e-9
        if isinstance(ref, str) and isinstance(value, str):
            return value.strip() == ref.strip()
        return value == ref
    if op == "ieq":
        return isinstance(value, str) and value.strip().lower() == str(ref).strip().lower()
    if op == "ne":
        return value != ref
    if op == "set_eq":
        return isinstance(value, list) and sorted(map(str, value)) == sorted(map(str, ref))
    if op == "truthy":
        return bool(value)
    if op == "in":
        return value in ref
    if op == "range":
        x = _num(value)
        return x is not None and not isinstance(value, bool) and ref[0] <= x <= ref[1]
    if op == "regex":
        return isinstance(value, (str, int, float)) and re.search(ref, str(value), re.I) is not None
    if op == "list_has":   # list of strings: every ref item present (prefix match allowed with a trailing '*')
        if not isinstance(value, list):
            return False
        refs = ref if isinstance(ref, list) else [ref]
        for r in refs:
            if r.endswith("*"):
                if not any(isinstance(x, str) and x.startswith(r[:-1]) for x in value):
                    return False
            elif r not in value:
                return False
        return True
    if op == "list_has_not":
        refs = ref if isinstance(ref, list) else [ref]
        return not isinstance(value, list) or not any(
            (isinstance(x, str) and (x.startswith(r[:-1]) if r.endswith("*") else x == r)) for r in refs for x in value)
    if op == "dict_match":  # some key containing ref["key_contains"] whose sub-path value satisfies ref["op"]/["value"]
        if not isinstance(value, dict):
            return False
        for k, v in value.items():
            if ref.get("key_contains", "").lower() in str(k).lower():
                sv = _get(v, ref.get("sub", []))
                if _op(sv, ref.get("op", "eq"), ref.get("value")):
                    return True
        return False
    if op == "dict_none":   # no key containing key_contains has a sub value satisfying op/value
        if not isinstance(value, dict):
            return True
        return not _op(value, "dict_match", ref)
    if op == "items_match":  # list of dicts: some item has every field of ref (ieq on strings)
        if not isinstance(value, list):
            return False
        for it in value:
            if isinstance(it, dict) and all(
                    (isinstance(v, str) and isinstance(it.get(k), str) and _norm(it[k]).lower() == _norm(v).lower())
                    or it.get(k) == v for k, v in ref.items()):
                return True
        return False
    if op == "any_value_match":  # dict of dicts: some value has sub-path satisfying ref
        if not isinstance(value, dict):
            return False
        return any(_op(_get(v, ref.get("sub", [])), ref.get("op", "eq"), ref.get("value")) for v in value.values())
    if op == "lines_have":   # text: every ref line present as a (stripped) line
        txt = value if isinstance(value, str) else ""
        lines = {l.strip().lower() for l in txt.splitlines()}
        return all(str(r).strip().lower() in lines for r in (ref if isinstance(ref, list) else [ref]))
    if op == "text_contains":
        txt = _norm(value if isinstance(value, str) else json.dumps(value)).lower()
        return all(_norm(str(r)).lower() in txt for r in (ref if isinstance(ref, list) else [ref]))
    raise ValueError(f"unknown op {op}")


def cua22_prefs_check(result: Any, rules: Dict[str, Any]) -> float:
    """result: a path or a list of paths (None = missing). rules:
      {"checks": [{"file": i, "path": [...], "op": "eq", "ref": v}, ...],   every check must hold
       "any_file": False}
    With "file": "any" a check passes if it holds in any of the files. A text file is {"__text__": content}, so
    use "path": ["__text__"] with ops lines_have / text_contains."""
    files = result if isinstance(result, list) else [result]
    docs = [_load_any(p) for p in files]
    for chk in rules.get("checks", []):
        idxs = range(len(docs)) if chk.get("file", 0) == "any" else [chk.get("file", 0)]
        ok = False
        for i in idxs:
            d = docs[i] if i < len(docs) else None
            if d is None:
                if chk.get("op") in ("absent", "falsy", "eqd", "list_has_not", "dict_none"):
                    ok = True
                continue
            try:
                if _op(_get(d, chk.get("path", [])), chk.get("op", "eq"), chk.get("ref")):
                    ok = True
                    break
            except Exception as e:
                logger.info("cua22_prefs_check %s: %s", chk, e)
        if not ok:
            return 0.0
    return 1.0


# ---------------------------------------------------------------------- zip containers

def cua22_zipxml_check(result: Optional[str], rules: Dict[str, Any]) -> float:
    """rules = {"checks": [{"member": glob, "regex": p, "min": 1, "max": None}, {"member": glob, "absent_regex": p},
                           {"member": glob, "attr_ratio": {"regex": 2-group numeric, "range": [lo, hi]}},
                           {"member": glob, "text_contains": [...]},
                           {"mimetype": "application/epub+zip"}, {"members_min": {"glob": "ppt/slides/slide*.xml", "n": 3}}]}
    regex counts are summed over every member matching the glob (case-insensitive regex, DOTALL)."""
    if not result or not os.path.exists(result) or not zipfile.is_zipfile(result):
        return 0.0
    try:
        with zipfile.ZipFile(result) as z:
            names = z.namelist()
            cache: Dict[str, str] = {}

            def blob(glob):
                out = []
                for n in names:
                    if fnmatch.fnmatch(n, glob):
                        if n not in cache:
                            cache[n] = z.read(n).decode("utf-8", errors="replace")
                        out.append(cache[n])
                return out
            for chk in rules.get("checks", []):
                if "mimetype" in chk:
                    if "mimetype" not in names or z.read("mimetype").decode().strip() != chk["mimetype"]:
                        return 0.0
                    continue
                if "members_min" in chk:
                    g = chk["members_min"]
                    if sum(fnmatch.fnmatch(n, g["glob"]) for n in names) < g["n"]:
                        return 0.0
                    continue
                texts = blob(chk["member"])
                if "attr_ratio" in chk:   # first match of a 2-group numeric regex: group1/group2 within range
                    ar = chk["attr_ratio"]
                    m = next((re.search(ar["regex"], t, re.I | re.S) for t in texts if re.search(ar["regex"], t, re.I | re.S)), None)
                    if not m or float(m.group(2)) == 0:
                        return 0.0
                    r = float(m.group(1)) / float(m.group(2))
                    if not (ar["range"][0] <= r <= ar["range"][1]):
                        return 0.0
                if "regex" in chk:
                    if not texts:
                        return 0.0
                    if chk.get("every") and not all(re.search(chk["regex"], t, re.I | re.S) for t in texts):
                        return 0.0   # every matching member must contain it (robust to mc:AlternateContent duplicates)
                    n = sum(len(re.findall(chk["regex"], t, re.I | re.S)) for t in texts)
                    if n < chk.get("min", 1) or (chk.get("max") is not None and n > chk["max"]):
                        return 0.0
                if "absent_regex" in chk:
                    if any(re.search(chk["absent_regex"], t, re.I | re.S) for t in texts):
                        return 0.0
                if "text_contains" in chk:   # tag-stripped text of the matching members
                    tx = _norm(" ".join(re.sub(r"<[^>]+>", " ", t) for t in texts)).lower()
                    import html
                    tx = html.unescape(tx)
                    if not all(_norm(s).lower() in tx for s in chk["text_contains"]):
                        return 0.0
    except Exception as e:
        logger.warning("cua22_zipxml_check: %s", e)
        return 0.0
    return 1.0


# ---------------------------------------------------------------------- images

def cua22_image_props(result: Optional[str], rules: Dict[str, Any]) -> float:
    """rules: format ("PNG" | list), size [w, h] (+ size_tol px), mode_in [...], dpi [value, tol], max_colors n,
    min_colors n, transparent_share [lo, hi] (share of pixels with alpha < 32), magic [prefixes as latin-1]."""
    if not result or not os.path.exists(result):
        return 0.0
    try:
        data = open(result, "rb").read()
        if rules.get("magic") and not any(data.startswith(m.encode("latin-1")) for m in rules["magic"]):
            return 0.0
        from PIL import Image
        im = Image.open(result)
        fmts = rules.get("format")
        if fmts:
            fmts = [fmts] if isinstance(fmts, str) else fmts
            if (im.format or "").upper() not in [f.upper() for f in fmts]:
                return 0.0
        if rules.get("size"):
            tol = rules.get("size_tol", 0)
            if abs(im.size[0] - rules["size"][0]) > tol or abs(im.size[1] - rules["size"][1]) > tol:
                return 0.0
        if rules.get("mode_in") and im.mode not in rules["mode_in"]:
            return 0.0
        if rules.get("dpi"):
            want, tol = rules["dpi"]
            dpi = im.info.get("dpi")
            if not dpi or abs(float(dpi[0]) - want) > tol or abs(float(dpi[1]) - want) > tol:
                return 0.0
        if rules.get("max_colors") or rules.get("min_colors"):
            rgb = im.convert("RGBA")
            cols = rgb.getcolors(maxcolors=1 << 20)
            n = len(cols) if cols else 1 << 20
            if rules.get("max_colors") and n > rules["max_colors"]:
                return 0.0
            if rules.get("min_colors") and n < rules["min_colors"]:
                return 0.0
        if rules.get("transparent_share"):
            lo, hi = rules["transparent_share"]
            if "A" not in im.getbands() and not (im.mode == "P" and "transparency" in im.info):
                return 0.0 if lo > 0 else 1.0
            a = im.convert("RGBA").getchannel("A")
            hist = a.histogram()
            share = sum(hist[:32]) / float(im.size[0] * im.size[1])
            if not (lo <= share <= hi):
                return 0.0
    except Exception as e:
        logger.info("cua22_image_props: %s", e)
        return 0.0
    return 1.0


# ---------------------------------------------------------------------- pdf

def cua22_pdf_check(result: Optional[str], rules: Dict[str, Any]) -> float:
    """rules: contains [...], not_contains [...], pages n | pages_range [lo, hi], landscape bool."""
    if not result or not os.path.exists(result):
        return 0.0
    try:
        with open(result, "rb") as f:
            if f.read(5) != b"%PDF-":
                return 0.0
        import pdfplumber
        with pdfplumber.open(result) as pdf:
            n = len(pdf.pages)
            if "pages" in rules and n != rules["pages"]:
                return 0.0
            if "pages_range" in rules and not (rules["pages_range"][0] <= n <= rules["pages_range"][1]):
                return 0.0
            if "landscape" in rules:
                for pg in pdf.pages:
                    if (pg.width > pg.height) != bool(rules["landscape"]):
                        return 0.0
            text = _norm(" ".join((pg.extract_text() or "") for pg in pdf.pages)).lower()
        if not all(_norm(s).lower() in text for s in rules.get("contains", [])):
            return 0.0
        if any(_norm(s).lower() in text for s in rules.get("not_contains", [])):
            return 0.0
    except Exception as e:
        logger.info("cua22_pdf_check: %s", e)
        return 0.0
    return 1.0


# ---------------------------------------------------------------------- docx paragraphs

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _para_font(p) -> Optional[str]:
    """The font of every non-empty run of the paragraph (direct run formatting, else paragraph style chain),
    or None if runs differ."""
    fonts = set()
    for r in p.runs:
        if not r.text.strip():
            continue
        f = None
        rpr = r._r.find(_W + "rPr")
        if rpr is not None:
            rf = rpr.find(_W + "rFonts")
            if rf is not None:
                f = rf.get(_W + "ascii") or rf.get(_W + "hAnsi")
        if f is None:
            st = p.style
            while st is not None and f is None:
                f = st.font.name
                st = st.base_style
        fonts.add(f)
    return fonts.pop() if len(fonts) == 1 else None


def _is_list(p) -> bool:
    ppr = p._p.find(_W + "pPr")
    if ppr is not None and ppr.find(_W + "numPr") is not None:
        num = ppr.find(_W + "numPr").find(_W + "numId")
        if num is None or num.get(_W + "val") != "0":
            return True
    st = p.style
    while st is not None:
        if st.element.find(_W + "pPr") is not None and st.element.find(_W + "pPr").find(_W + "numPr") is not None:
            return True
        if (st.name or "").lower().startswith(("list bullet", "list number")):
            return True
        st = st.base_style
    return False


def _indent_cm(p) -> float:
    ppr = p._p.find(_W + "pPr")
    if ppr is not None:
        ind = ppr.find(_W + "ind")
        if ind is not None:
            v = ind.get(_W + "left") or ind.get(_W + "start")
            if v is not None:
                try:
                    return int(v) / 567.0
                except ValueError:
                    pass
    return 0.0


def _line_spacing(p) -> Optional[float]:
    """Proportional line spacing as a multiple (1.0, 1.5, 2.0); None if not proportional/not set."""
    ppr = p._p.find(_W + "pPr")
    sp = ppr.find(_W + "spacing") if ppr is not None else None
    st = p.style
    while sp is None and st is not None:
        sppr = st.element.find(_W + "pPr")
        sp = sppr.find(_W + "spacing") if sppr is not None else None
        st = st.base_style
    if sp is None or sp.get(_W + "line") is None:
        return 1.0
    rule = sp.get(_W + "lineRule") or "auto"
    if rule != "auto":
        return None
    return int(sp.get(_W + "line")) / 240.0


def cua22_docx_para_check(result: Optional[str], rules: Dict[str, Any]) -> float:
    """rules = {"checks": [{"contains": s, <props>}]}. Each check selects the body paragraphs whose normalised text
    contains s (at least one must exist) and requires every one of them to have all given props:
      font (case-insensitive name), not_font, list (bool), indent_min_cm, indent_max_cm, spacing [lo, hi] (multiple)
    plus {"paragraph_order": [s1, s2, ...]} (paragraphs containing these appear in this order)."""
    if not result or not os.path.exists(result):
        return 0.0
    try:
        import docx
        doc = docx.Document(result)
    except Exception as e:
        logger.info("cua22_docx_para_check: %s", e)
        return 0.0
    paras = [p for p in doc.paragraphs if _norm(p.text)]
    try:
        for chk in rules.get("checks", []):
            if "page" in chk:   # {"w_cm", "h_cm", "tol_cm", "left_cm", "right_cm", "top_cm", "bottom_cm"}
                pg, sec = chk["page"], doc.sections[0]
                tol = pg.get("tol_cm", 0.15)
                for key, attr in (("w_cm", "page_width"), ("h_cm", "page_height"), ("left_cm", "left_margin"),
                                  ("right_cm", "right_margin"), ("top_cm", "top_margin"), ("bottom_cm", "bottom_margin")):
                    if key in pg:
                        v = getattr(sec, attr)
                        if v is None or abs(v.cm - pg[key]) > tol:
                            return 0.0
                continue
            if "paragraph_order" in chk:
                pos = []
                for s in chk["paragraph_order"]:
                    idx = [i for i, p in enumerate(paras) if _norm(s).lower() in _norm(p.text).lower()]
                    if not idx:
                        return 0.0
                    pos.append(idx[0])
                if pos != sorted(pos):
                    return 0.0
                continue
            hits = [p for p in paras if _norm(chk["contains"]).lower() in _norm(p.text).lower()]
            if not hits:
                return 0.0
            for p in hits:
                if "font" in chk:
                    f = _para_font(p)
                    if f is None or f.lower() != chk["font"].lower():
                        return 0.0
                if "not_font" in chk:
                    f = _para_font(p)
                    if f is not None and f.lower() == chk["not_font"].lower():
                        return 0.0
                if "list" in chk and _is_list(p) != bool(chk["list"]):
                    return 0.0
                if "indent_min_cm" in chk and _indent_cm(p) < chk["indent_min_cm"]:
                    return 0.0
                if "indent_max_cm" in chk and _indent_cm(p) > chk["indent_max_cm"]:
                    return 0.0
                if "spacing" in chk:
                    s = _line_spacing(p)
                    if s is None or not (chk["spacing"][0] <= s <= chk["spacing"][1]):
                        return 0.0
    except Exception as e:
        logger.info("cua22_docx_para_check: %s", e)
        return 0.0
    return 1.0


# ---------------------------------------------------------------------- parsed text configs

def cua22_text_parse(result: Optional[str], rules: Dict[str, Any]) -> float:
    """rules = {"format": "json"|"yaml"|"ini"|"toml", "checks": [{"path": [...], "op": "eq", "ref": v}]}.
    The file must parse (strict JSON for json); then cua22_prefs_check-style path checks. For ini the document is
    {section: {key: value-string}}."""
    if not result or not os.path.exists(result):
        return 0.0
    try:
        raw = open(result, encoding="utf-8").read()
        fmt = rules.get("format", "json")
        if fmt == "json":
            doc = json.loads(raw)
        elif fmt == "yaml":
            import yaml
            doc = yaml.safe_load(raw)
        elif fmt == "ini":
            import configparser
            cp = configparser.ConfigParser(interpolation=None)
            cp.optionxform = str
            cp.read_string(raw)
            doc = {s: dict(cp[s]) for s in cp.sections()}
        elif fmt == "toml":
            try:
                import tomllib as tl
            except ImportError:
                import tomli as tl  # type: ignore
            doc = tl.loads(raw)
        else:
            return 0.0
    except Exception as e:
        logger.info("cua22_text_parse: parse failed: %s", e)
        return 0.0
    for chk in rules.get("checks", []):
        try:
            if not _op(_get(doc, chk.get("path", [])), chk.get("op", "eq"), chk.get("ref")):
                return 0.0
        except Exception:
            return 0.0
    return 1.0


# ---------------------------------------------------------------------- exact text (indentation matters)

def cua22_text_exact(result: Optional[str], rules: Dict[str, Any]) -> float:
    """rules = {"variants": [[line, ...], ...]}: the file's lines (trailing whitespace stripped, tabs expanded to 4
    spaces, trailing empty lines dropped) equal one of the variants."""
    if not result or not os.path.exists(result):
        return 0.0
    try:
        raw = open(result, encoding="utf-8", errors="replace").read()
    except Exception:
        return 0.0

    def canon(lines):
        out = [l.expandtabs(4).rstrip() for l in lines]
        while out and not out[-1]:
            out.pop()
        return out
    got = canon(raw.splitlines())
    return float(any(got == canon(v) for v in rules.get("variants", [])))
