"""Helpers that build office/image/audio files as bytes."""
from __future__ import annotations

import io
import math
import random
import struct
import wave
from typing import Any, Dict, List, Optional, Sequence

import openpyxl
from openpyxl.utils import get_column_letter


# ---------------------------------------------------------------------- xlsx

def xlsx_bytes(sheets: Dict[str, List[List[Any]]], widths: bool = True,
               mutate=None) -> bytes:
    """sheets: ordered {name: rows}. mutate(wb) may post-process (styles, freeze...)."""
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    for name, rows in sheets.items():
        ws = wb.create_sheet(name)
        for r in rows:
            ws.append(list(r))
        if widths and rows:
            ncol = max(len(r) for r in rows)
            for c in range(1, ncol + 1):
                longest = max((len(str(r[c - 1])) for r in rows if len(r) >= c and r[c - 1] is not None), default=6)
                ws.column_dimensions[get_column_letter(c)].width = min(max(10, longest + 2), 40)
    if mutate:
        mutate(wb)
    bio = io.BytesIO()
    wb.save(bio)
    return bio.getvalue()


def xlsx_load(data: bytes):
    return openpyxl.load_workbook(io.BytesIO(data))


def xlsx_save(wb) -> bytes:
    bio = io.BytesIO()
    wb.save(bio)
    return bio.getvalue()


def cell(col: int, row: int) -> str:
    """1-based col/row -> 'B3'."""
    return f"{get_column_letter(col)}{row}"


def csv_bytes(rows: List[List[Any]], delim: str = ",") -> bytes:
    import csv
    bio = io.StringIO()
    w = csv.writer(bio, delimiter=delim, lineterminator="\n")
    for r in rows:
        w.writerow([fmt_num(x) for x in r])
    return bio.getvalue().encode()


def fmt_num(x: Any) -> Any:
    if isinstance(x, float):
        if x.is_integer():
            return str(int(x))
        return repr(round(x, 6))
    return x


# ---------------------------------------------------------------------- docx

def docx_bytes(blocks: List[Dict[str, Any]]) -> bytes:
    """blocks: {"p": text, "style": optional, "bold_terms": [...]} | {"table": rows, "header": True}
    | {"bullets": [...]} ."""
    import docx
    d = docx.Document()
    for blk in blocks:
        if "table" in blk:
            rows = blk["table"]
            t = d.add_table(rows=len(rows), cols=len(rows[0]))
            t.style = "Table Grid"
            for i, r in enumerate(rows):
                for j, v in enumerate(r):
                    t.cell(i, j).text = "" if v is None else str(v)
        elif "bullets" in blk:
            for item in blk["bullets"]:
                d.add_paragraph(item, style="List Bullet")
        else:
            p = d.add_paragraph(style=blk.get("style"))
            p.add_run(blk["p"])
            if blk.get("align"):
                from docx.enum.text import WD_ALIGN_PARAGRAPH
                p.alignment = getattr(WD_ALIGN_PARAGRAPH, blk["align"].upper())
    bio = io.BytesIO()
    d.save(bio)
    return bio.getvalue()


def docx_load(data: bytes):
    import docx
    return docx.Document(io.BytesIO(data))


def docx_save(doc) -> bytes:
    bio = io.BytesIO()
    doc.save(bio)
    return bio.getvalue()


def docx_set_text(paragraph, text: str) -> None:
    """Replace a paragraph's text keeping the first run's formatting."""
    runs = paragraph.runs
    if not runs:
        paragraph.add_run(text)
        return
    runs[0].text = text
    for r in runs[1:]:
        r._element.getparent().remove(r._element)


def docx_insert_paragraph_after(paragraph, text: str, style: Optional[str] = None):
    from docx.oxml import OxmlElement
    from docx.text.paragraph import Paragraph
    new_p = OxmlElement("w:p")
    paragraph._p.addnext(new_p)
    para = Paragraph(new_p, paragraph._parent)
    para.add_run(text)
    if style:
        para.style = style
    return para


def docx_delete_paragraph(paragraph) -> None:
    el = paragraph._element
    el.getparent().remove(el)


def docx_format_term(paragraph, term: str, prop: str) -> None:
    """Rebuild runs so every occurrence of term gets prop=True (bold/italic/underline)."""
    text = paragraph.text
    for r in list(paragraph.runs):
        r._element.getparent().remove(r._element)
    i = 0
    while True:
        j = text.find(term, i)
        if j < 0:
            if i < len(text):
                paragraph.add_run(text[i:])
            break
        if j > i:
            paragraph.add_run(text[i:j])
        run = paragraph.add_run(term)
        setattr(run, prop, True)
        i = j + len(term)


# ---------------------------------------------------------------------- pptx

def pptx_bytes(slides: List[Dict[str, Any]]) -> bytes:
    """slides: {"title": str, "bullets": [...], "notes": str}"""
    from pptx import Presentation
    prs = Presentation()
    for s in slides:
        layout = prs.slide_layouts[1] if s.get("bullets") else prs.slide_layouts[5]
        slide = prs.slides.add_slide(layout)
        slide.shapes.title.text = s["title"]
        if s.get("bullets"):
            body = slide.placeholders[1].text_frame
            body.text = s["bullets"][0]
            for b in s["bullets"][1:]:
                body.add_paragraph().text = b
        if s.get("notes"):
            slide.notes_slide.notes_text_frame.text = s["notes"]
    bio = io.BytesIO()
    prs.save(bio)
    return bio.getvalue()


def pptx_load(data: bytes):
    from pptx import Presentation
    return Presentation(io.BytesIO(data))


def pptx_save(prs) -> bytes:
    bio = io.BytesIO()
    prs.save(bio)
    return bio.getvalue()


def pptx_move_slide(prs, old: int, new: int) -> None:
    sldIdLst = prs.slides._sldIdLst
    items = list(sldIdLst)
    el = items[old]
    sldIdLst.remove(el)
    sldIdLst.insert(new, el)


def pptx_delete_slide(prs, idx: int) -> None:
    sldIdLst = prs.slides._sldIdLst
    el = list(sldIdLst)[idx]
    rId = el.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")
    prs.part.drop_rel(rId)
    sldIdLst.remove(el)


# ---------------------------------------------------------------------- images

def synth_image(rng: random.Random, w: int, h: int, fmt: str = "PNG", asym: bool = True) -> bytes:
    """Synthetic picture with gradient background and random shapes. Asymmetric by
    construction so flips/rotations are detectable."""
    from PIL import Image, ImageDraw
    c1 = tuple(rng.randint(30, 225) for _ in range(3))
    c2 = tuple(rng.randint(30, 225) for _ in range(3))
    img = Image.new("RGB", (w, h))
    px = img.load()
    for y in range(h):
        t = y / max(1, h - 1)
        for x in range(0, w):
            u = x / max(1, w - 1)
            px[x, y] = tuple(int(c1[k] * (1 - t) * (1 - 0.3 * u) + c2[k] * t + 40 * u) % 256 for k in range(3))
    d = ImageDraw.Draw(img)
    for _ in range(rng.randint(5, 9)):
        x0, y0 = rng.randint(0, max(1, w - 20)), rng.randint(0, max(1, h - 20))
        x1, y1 = x0 + rng.randint(4, max(5, w // 3)), y0 + rng.randint(4, max(5, h // 3))
        col = tuple(rng.randint(0, 255) for _ in range(3))
        kind = rng.choice(["rect", "ellipse", "line"])
        if kind == "rect":
            d.rectangle([x0, y0, x1, y1], fill=col)
        elif kind == "ellipse":
            d.ellipse([x0, y0, x1, y1], fill=col)
        else:
            d.line([x0, y0, x1, y1], fill=col, width=rng.randint(3, 9))
    if asym:  # strong asymmetric marker in the top-left quadrant
        d.rectangle([w // 16, h // 16, w // 16 + w // 6, h // 16 + h // 10], fill=(250, 250, 20))
        d.polygon([(w // 10, h // 3), (w // 3, h // 3), (w // 10, h // 2)], fill=(20, 20, 240))
    bio = io.BytesIO()
    img.save(bio, fmt, **({"quality": 92} if fmt.upper() in ("JPEG", "JPG") else {}))
    return bio.getvalue()


def image_transform(data: bytes, op: str, arg: Any = None, fmt: str = "PNG") -> bytes:
    from PIL import Image, ImageOps
    img = Image.open(io.BytesIO(data)).convert("RGB")
    if op == "flip_h":
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    elif op == "flip_v":
        img = img.transpose(Image.FLIP_TOP_BOTTOM)
    elif op == "rotate90":   # 90 degrees clockwise
        img = img.transpose(Image.ROTATE_270)
    elif op == "rotate180":
        img = img.transpose(Image.ROTATE_180)
    elif op == "rotate270":  # 90 degrees counter-clockwise
        img = img.transpose(Image.ROTATE_90)
    elif op == "grayscale":
        img = ImageOps.grayscale(img).convert("RGB") if arg == "rgb" else ImageOps.grayscale(img)
    elif op == "resize":
        img = img.resize(tuple(arg), Image.LANCZOS)
    elif op == "crop":
        img = img.crop(tuple(arg))
    elif op == "invert":
        img = ImageOps.invert(img)
    elif op == "none":
        pass
    else:
        raise ValueError(op)
    bio = io.BytesIO()
    img.save(bio, fmt, **({"quality": 92} if fmt.upper() in ("JPEG", "JPG") else {}))
    return bio.getvalue()


def grayscale_variants(data: bytes) -> List[Any]:
    """The desaturations a user may reasonably produce (GIMP Image>Mode>Grayscale = luminance
    in linear light; Colors>Desaturate offers luminance/luma/lightness/average/value)."""
    import numpy as np
    from PIL import Image
    x = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"), dtype=np.float64) / 255.0
    lin = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    y_lin = lin @ [0.2126, 0.7152, 0.0722]
    luminance = np.where(y_lin <= 0.0031308, 12.92 * y_lin, 1.055 * y_lin ** (1 / 2.4) - 0.055)
    outs = [luminance, x @ [0.2126, 0.7152, 0.0722], x @ [0.299, 0.587, 0.114],
            (x.max(2) + x.min(2)) / 2, x.mean(2), x.max(2)]
    return [Image.fromarray(np.clip(o * 255 + 0.5, 0, 255).astype(np.uint8), "L") for o in outs]


def multiframe_tiff(images: List[Any]) -> bytes:
    bio = io.BytesIO()
    images[0].save(bio, "TIFF", save_all=True, append_images=images[1:])
    return bio.getvalue()


# ---------------------------------------------------------------------- audio

def wav_tone(freq: float, seconds: float = 2.0, rate: int = 8000) -> bytes:
    bio = io.BytesIO()
    with wave.open(bio, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        frames = b"".join(struct.pack("<h", int(8000 * math.sin(2 * math.pi * freq * i / rate)))
                          for i in range(int(seconds * rate)))
        w.writeframes(frames)
    return bio.getvalue()


# ---------------------------------------------------------------------- text

SENTENCES = [
    "The {topic} for {project} is scheduled to wrap up before the end of the quarter.",
    "{person} will coordinate the {topic} with the {dept} team.",
    "Our current {term} assumes a {n}% increase over last year.",
    "Feedback from the {city} office suggests the {topic} needs more time.",
    "Please review the attached {term} before the next meeting.",
    "The {dept} group has already approved the revised {term}.",
    "We expect the {topic} to reduce costs by roughly {n} percent.",
    "{person} raised concerns about the {term} during the last review.",
    "A short summary of the {topic} will be shared with all staff.",
    "The {project} team met in {city} to discuss the next {term}.",
    "Any changes to the {term} must be signed off by {person}.",
    "The first phase of the {topic} finished {n} days ahead of plan.",
    "Several vendors submitted proposals for the {topic} last month.",
    "The {dept} lead asked for a clearer {term} for each milestone.",
    "We will revisit the {topic} once the {term} is confirmed.",
    "Results from the pilot in {city} were better than expected.",
]


def sentence(rng: random.Random, v, **fixed) -> str:
    slots = dict(topic=v.one("topic"), project=v.one("project"), person=v.person(), dept=v.one("dept"),
                 term=v.one("term"), city=v.one("city"), n=rng.randint(3, 40))
    slots.update(fixed)
    return rng.choice(SENTENCES).format(**slots)


def paragraph(rng: random.Random, v, k: int = 3, **fixed) -> str:
    return " ".join(sentence(rng, v, **fixed) for _ in range(k))


# ====================================================================== v2 helpers

_ODF_MIME = {"ods": "application/vnd.oasis.opendocument.spreadsheet",
             "odt": "application/vnd.oasis.opendocument.text",
             "odp": "application/vnd.oasis.opendocument.presentation"}


def odf_bytes(kind: str, rows: List[List[Any]]) -> bytes:
    """Minimal but valid ODF package (ods: a table; odt: paragraphs; odp: one text box per slide)
    used as an oracle end state for 'save as ODF' twins."""
    import html
    import zipfile
    esc = lambda x: html.escape("" if x is None else str(x))  # noqa: E731
    ns = ('xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
          'xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" '
          'xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" '
          'xmlns:draw="urn:oasis:names:tc:opendocument:xmlns:drawing:1.0" '
          'xmlns:svg="urn:oasis:names:tc:opendocument:xmlns:svg-compatible:1.0" '
          'xmlns:presentation="urn:oasis:names:tc:opendocument:xmlns:presentation:1.0" office:version="1.2"')
    if kind == "ods":
        body = "<office:spreadsheet><table:table table:name=\"Sheet1\">" + "".join(
            "<table:table-row>" + "".join(f"<table:table-cell office:value-type=\"string\"><text:p>{esc(c)}</text:p></table:table-cell>" for c in r)
            + "</table:table-row>" for r in rows) + "</table:table></office:spreadsheet>"
    elif kind == "odt":
        body = "<office:text>" + "".join(f"<text:p>{esc(' '.join(map(str, r)))}</text:p>" for r in rows) + "</office:text>"
    else:
        body = "<office:presentation>" + "".join(
            f"<draw:page draw:name=\"page{i + 1}\"><draw:frame svg:width=\"20cm\" svg:height=\"3cm\" svg:x=\"1cm\" svg:y=\"1cm\">"
            f"<draw:text-box><text:p>{esc(' '.join(map(str, r)))}</text:p></draw:text-box></draw:frame></draw:page>"
            for i, r in enumerate(rows)) + "</office:presentation>"
    content = f'<?xml version="1.0" encoding="UTF-8"?><office:document-content {ns}><office:body>{body}</office:body></office:document-content>'
    manifest = ('<?xml version="1.0" encoding="UTF-8"?><manifest:manifest xmlns:manifest="urn:oasis:names:tc:opendocument:xmlns:manifest:1.0" manifest:version="1.2">'
                f'<manifest:file-entry manifest:full-path="/" manifest:media-type="{_ODF_MIME[kind]}"/>'
                '<manifest:file-entry manifest:full-path="content.xml" manifest:media-type="text/xml"/></manifest:manifest>')
    bio = io.BytesIO()
    with zipfile.ZipFile(bio, "w") as z:
        z.writestr(zipfile.ZipInfo("mimetype"), _ODF_MIME[kind])  # stored, first
        z.writestr("content.xml", content, compress_type=zipfile.ZIP_DEFLATED)
        z.writestr("META-INF/manifest.xml", manifest, compress_type=zipfile.ZIP_DEFLATED)
    return bio.getvalue()


def xlsx_add_chart(wb, sheet: str, kind: str, data_col: int, cat_col: int, first_row: int, last_row: int,
                   anchor: str = "H2", title: str | None = None, bar_dir: str = "col") -> None:
    from openpyxl.chart import BarChart, LineChart, PieChart, Reference
    ws = wb[sheet]
    ch = {"bar": BarChart, "line": LineChart, "pie": PieChart}[kind]()
    if kind == "bar":
        ch.type = bar_dir
    data = Reference(ws, min_col=data_col, min_row=first_row - 1, max_row=last_row)
    cats = Reference(ws, min_col=cat_col, min_row=first_row, max_row=last_row)
    ch.add_data(data, titles_from_data=True)
    ch.set_categories(cats)
    if title:
        ch.title = title
    ws.add_chart(ch, anchor)


def xlsx_add_condfmt(wb, sheet: str, rng_ref: str, op: str, value: Any, color: str = "FFC7CE") -> None:
    from openpyxl.formatting.rule import CellIsRule
    from openpyxl.styles import PatternFill
    wb[sheet].conditional_formatting.add(rng_ref, CellIsRule(operator=op, formula=[str(value)],
                                                             fill=PatternFill(start_color=color, end_color=color, fill_type="solid")))


def xlsx_add_list_validation(wb, sheet: str, rng_ref: str, items: List[str]) -> None:
    from openpyxl.worksheet.datavalidation import DataValidation
    dv = DataValidation(type="list", formula1='"' + ",".join(items) + '"', allow_blank=True)
    wb[sheet].add_data_validation(dv)
    dv.add(rng_ref)


def docx_track_changes(data: bytes, on: bool = True) -> bytes:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    d = docx_load(data)
    st = d.settings.element
    for el in st.findall(qn("w:trackRevisions")):
        st.remove(el)
    if on:
        st.insert(0, OxmlElement("w:trackRevisions"))
    return docx_save(d)


def docx_set_margins(data: bytes, left_cm: float | None = None, right_cm: float | None = None) -> bytes:
    from docx.shared import Cm
    d = docx_load(data)
    for s in d.sections:
        if left_cm is not None:
            s.left_margin = Cm(left_cm)
        if right_cm is not None:
            s.right_margin = Cm(right_cm)
    return docx_save(d)


def docx_add_table(data: bytes, rows: List[List[Any]], after_text: str | None = None) -> bytes:
    d = docx_load(data)
    t = d.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Table Grid"
    for i, r in enumerate(rows):
        for j, v in enumerate(r):
            t.cell(i, j).text = "" if v is None else str(v)
    if after_text:
        for p in d.paragraphs:
            if after_text in p.text:
                p._p.addnext(t._tbl)
                break
    return docx_save(d)


def pptx_set_transition(prs, idx: int, kind: str = "wipe") -> None:
    """Add <p:transition><p:{kind}/></p:transition> to slide idx (schema position: after clrMapOvr)."""
    from pptx.oxml.ns import qn
    from lxml import etree
    sld = prs.slides[idx]._element
    for old in sld.findall(qn("p:transition")):
        sld.remove(old)
    tr = etree.SubElement(sld, qn("p:transition"))
    tr.set("spd", "med")
    etree.SubElement(tr, qn(f"p:{kind}"))
    anchor = sld.find(qn("p:clrMapOvr"))
    if anchor is None:
        anchor = sld.find(qn("p:cSld"))
    anchor.addnext(tr)


def pptx_add_table(prs, idx: int, rows: List[List[Any]]) -> None:
    from pptx.util import Inches
    s = prs.slides[idx]
    shp = s.shapes.add_table(len(rows), len(rows[0]), Inches(1), Inches(2), Inches(8), Inches(0.4 * len(rows)))
    for i, r in enumerate(rows):
        for j, v in enumerate(r):
            shp.table.cell(i, j).text = "" if v is None else str(v)


def pptx_add_picture(prs, idx: int, img: bytes) -> None:
    from pptx.util import Inches
    prs.slides[idx].shapes.add_picture(io.BytesIO(img), Inches(5), Inches(2), width=Inches(3))


def pptx_set_background(prs, rgb: str, idx: int | None = None) -> None:
    """Solid background on the master (idx None) or one slide."""
    from pptx.dml.color import RGBColor
    targets = [prs.slide_master] if idx is None else [prs.slides[idx]]
    for t in targets:
        fill = t.background.fill
        fill.solid()
        fill.fore_color.rgb = RGBColor.from_string(rgb)


def xlsx_cache_values(data: bytes, values: Dict[str, Dict[str, Any]]) -> bytes:
    """openpyxl writes formulas without cached results (<v></v>). LibreOffice writes both. To
    emulate a LibreOffice-saved file offline, fill in cached values: values = {sheet: {cell: v}}."""
    import re as _re
    import zipfile
    from xml.etree import ElementTree as ET
    zin = zipfile.ZipFile(io.BytesIO(data))
    wbx = ET.fromstring(zin.read("xl/workbook.xml"))
    rels = ET.fromstring(zin.read("xl/_rels/workbook.xml.rels"))
    rid2t = {r.get("Id"): r.get("Target") for r in rels}
    name2part = {}
    for el in wbx.iter():
        if el.tag.endswith("}sheet"):
            rid = next(v for k, v in el.attrib.items() if k.endswith("}id"))
            t = rid2t[rid].lstrip("/")
            name2part[el.get("name")] = t if t.startswith("xl/") else "xl/" + t
    patch = {name2part[s]: cells for s, cells in values.items()}
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zo:
        for item in zin.infolist():
            buf = zin.read(item.filename)
            if item.filename in patch:
                xml = buf.decode("utf-8")
                for ref, v in patch[item.filename].items():
                    if isinstance(v, str):
                        rep = rf'<c r="{ref}" t="str"\1><f>\2</f><v>{v}</v></c>'
                    else:
                        rep = rf'<c r="{ref}"\1><f>\2</f><v>{v}</v></c>'
                    xml = _re.sub(rf'<c r="{ref}"([^>]*)><f>(.*?)</f>(?:<v></v>|<v/>|<v />)?</c>', lambda m, rep=rep: _re.sub(
                        r"\\([12])", lambda g: m.group(int(g.group(1))), rep), xml, count=1)
                buf = xml.encode("utf-8")
            zo.writestr(item, buf)
    return out.getvalue()
