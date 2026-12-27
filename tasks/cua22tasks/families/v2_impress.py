"""Generator v2: Impress depth (transitions, two-content layouts, tables, images, backgrounds,
notes on several slides, title colours through the master, slide duplication)."""
from __future__ import annotations

import os

from ..core import HOME, Builder, register
from ..files import (pptx_add_picture, pptx_add_table, pptx_bytes, pptx_load, pptx_save, pptx_set_background,
                     pptx_set_transition, sentence, synth_image)
from ..grammar import join_and, ordinal
from .office import ImpressFamily, _ctx

SAVE = "[and save the presentation|, then save it|. Keep it as .pptx and save|]"


class V2Impress(ImpressFamily):
    generation = "v2"

    def base(self, b: Builder, n=None):
        slides = self.deck(b, n=n or b.rng.randint(5, 8))
        path = os.path.join(b.rng.choice([HOME + "/Documents", HOME + "/Desktop"]), b.v.filename("pptx"))
        data = self.setup(b, path, slides)
        return slides, path, data

    def ctx(self, b, path):
        return _ctx(b, path, "Impress")


TRANS = {"wipe": "Wipe", "fade": "Fade", "push": "Push", "cover": "Cover", "split": "Split", "dissolve": "Dissolve"}


def _lo_no_transition(prs, idx: int) -> None:
    """LibreOffice's serialisation of a slide without an effect: an empty <p:transition spd="slow"/>."""
    from pptx.oxml.ns import qn
    pptx_set_transition(prs, idx, "fade")
    tr = prs.slides[idx]._element.find(qn("p:transition"))
    for ch in list(tr):
        tr.remove(ch)
    tr.set("spd", "slow")


@register
class ImpressTransitionsAll(V2Impress):
    name = "impress_transitions_set"
    skills = ["transitions", "slide-sorter", "multi-select"]
    clauses = [
        "give {which} a {T} transition",
        "apply the {T} slide transition to {which}",
        "set the transition effect of {which} to {T}",
        "use the Slide Transition panel to add {T} to {which}",
        "{which} should open with a {T} transition; set that up",
        "add a {T} transition on {which} (leave the other slides without transitions)",
    ]
    n_dev_clauses = 2

    def build(self, p, b):
        slides, path, data = self.base(b)
        kind = b.rng.choice(list(TRANS))
        n = len(slides)
        mode = b.rng.choice(["all", "range", "list"])
        if mode == "all":
            idx, which = list(range(n)), "every slide"
        elif mode == "range":
            a = b.rng.randint(2, n - 2)
            idx, which = list(range(a - 1, n)), f"slides {a} to {n}"
        else:
            idx = sorted(b.rng.sample(range(1, n), 2))
            which = "slides " + join_and([str(i + 1) for i in idx])
        b.say(context=self.ctx(b, path), suffix=SAVE, T=TRANS[kind], which=which)

        def with_tr(ix, k=kind):
            prs = pptx_load(data)
            for i in ix:
                pptx_set_transition(prs, i, k)
            return pptx_save(prs)
        checks = [{"type": "transition", "slide": i, "kinds": [kind]} for i in idx]
        rest = [i for i in range(n) if i not in idx]
        checks += [{"type": "no_transition", "slide": i} for i in rest]
        # LibreOffice saves every slide without an effect with an empty <p:transition> (reported as "(none)"), so
        # no_transition never holds on a saved deck: 2nd alternative = the other slides carry exactly that element.
        lo = [c for c in checks if c["type"] == "transition"]
        lo += [{"type": "transition", "slide": i, "kinds": ["(none)"]} for i in rest]
        self.finish(b, path, with_tr(idx), checks, alternatives=[lo] if rest else ())

        def with_tr_lo(ix, k=kind):
            prs = pptx_load(with_tr(ix, k))
            for i in range(n):
                if i not in ix:
                    _lo_no_transition(prs, i)
            return pptx_save(prs)
        b.perturb("one_missing", {path: with_tr(idx[:-1])})
        b.perturb("wrong_effect", {path: with_tr(idx, "cover" if kind != "cover" else "fade")})
        if len(idx) < n:
            b.perturb("applied_to_all", {path: with_tr(range(n))})
            b.alt("lo_empty_transitions", {path: with_tr_lo(idx)})
            b.perturb("lo_one_missing", {path: with_tr_lo(idx[:-1])})
            b.perturb("lo_wrong_effect", {path: with_tr_lo(idx, "cover" if kind != "cover" else "fade")})
            b.perturb("lo_extra_slide", {path: with_tr_lo(idx + rest[:1])})
            b.perturb("lo_applied_to_all", {path: with_tr_lo(range(n))})
        b.est_steps = 4 + 2 * len(idx) if mode != "all" else 7


@register
class ImpressTwoContent(V2Impress):
    name = "impress_two_content_slide"
    skills = ["layouts", "typing", "slides"]
    clauses = [
        "insert a new slide after slide {k} using the \"Title, 2 Content\" layout: title \"{T}\", left box {L}, right box {R}",
        "add a two-column slide (layout Title, 2 Content) as slide {k1} titled \"{T}\" — left column: {L}; right column: {R}",
        "after \"{after}\", create a slide with two content boxes: title {T}; left: {L}; right: {R}",
        "put a new slide in position {k1} with the title \"{T}\" and two text columns ({L} on the left, {R} on the right)",
        "create slide {k1} with the 'Title, 2 Content' layout, heading \"{T}\", left items {L}, right items {R}",
    ]

    def build(self, p, b):
        slides, path, data = self.base(b, n=b.rng.randint(4, 6))
        k = b.rng.randint(1, len(slides) - 1)
        T = b.rng.choice(["Pros and Cons", "Before and After", "Options Compared", "Now vs Next", "Risks and Mitigations"])
        left = [b.v.one("term").capitalize() for _ in range(2)]
        right = [b.v.one("topic").capitalize() for _ in range(2)]
        left, right = list(dict.fromkeys(left)), list(dict.fromkeys(right))
        b.say(context=self.ctx(b, path), suffix=SAVE, k=k, k1=k + 1, after=slides[k - 1]["title"], T=T,
              L=join_and([f'"{x}"' for x in left]), R=join_and([f'"{x}"' for x in right]))
        from pptx.util import Inches
        prs = pptx_load(data)
        lay = next((l for l in prs.slide_layouts if "Two" in l.name or "2 Content" in l.name), prs.slide_layouts[3])
        s = prs.slides.add_slide(lay)
        s.shapes.title.text = T
        bodies = [ph for ph in s.placeholders if ph.placeholder_format.idx != 0]
        bodies[0].text_frame.text = "\n".join(left)
        bodies[1].text_frame.text = "\n".join(right)
        from ..files import pptx_move_slide
        pptx_move_slide(prs, len(prs.slides) - 1, k)
        good = pptx_save(prs)
        titles = [x["title"] for x in slides[:k]] + [T] + [x["title"] for x in slides[k:]]
        self.finish(b, path, good, [{"type": "titles", "value": titles}, {"type": "filled_bodies", "slide": k, "min": 2},
                                    {"type": "text_contains", "slide": k, "texts": left + right}])
        one = slides[:k] + [{"title": T, "bullets": left + right}] + slides[k:]
        b.perturb("one_content_box", {path: pptx_bytes(one)})
        end = slides + [{"title": T, "bullets": left + right}]
        b.perturb("at_the_end", {path: pptx_bytes(end)})
        b.est_steps = 14


@register
class ImpressTableSlide(V2Impress):
    name = "impress_table_slide"
    skills = ["tables", "typing", "slides"]
    clauses = [
        "on slide {k} (\"{t}\"), insert a table with {r} rows and {c} columns containing: {data}",
        "add a {r}x{c} table to slide {k} and fill it as follows — {data}",
        "slide {k} needs a table ({r} rows × {c} columns) with these cells: {data}",
        "create a table on the \"{t}\" slide holding {data}",
        "insert this data as a table on slide {k}: {data}",
    ]

    def build(self, p, b):
        slides, path, data = self.base(b)
        k = b.rng.randint(2, len(slides))
        c = b.rng.choice([2, 3])
        hdr = b.rng.choice([["Item", "Owner", "Due"], ["Metric", "Q1", "Q2"], ["Region", "Target", "Actual"]])[:c]
        r = b.rng.randint(3, 4)
        rows = [hdr]
        for _ in range(r - 1):
            row = [b.v.one("term").capitalize()] + ([b.v.person().split()[0], f"{b.rng.randint(1, 28)} May"] if hdr[0] == "Item"
                                                     else [str(b.rng.randint(10, 99)), str(b.rng.randint(10, 99))])[:c - 1]
            rows.append(row)
        desc = "; ".join(f"row {i + 1}: " + ", ".join(x) for i, x in enumerate(rows))
        b.say(context=self.ctx(b, path), suffix=SAVE, k=k, t=slides[k - 1]["title"], r=r, c=c, data=desc)

        def with_table(rs, idx=k - 1):
            prs = pptx_load(data)
            pptx_add_table(prs, idx, rs)
            return pptx_save(prs)
        flat = [x for row in rows for x in row]
        self.finish(b, path, with_table(rows), [{"type": "table", "slide": k - 1, "rows": r, "cols": c, "contains": flat}])
        b.perturb("missing_row", {path: with_table(rows[:-1])})
        b.perturb("wrong_slide", {path: with_table(rows, idx=(k % len(slides)))})
        bad = [list(x) for x in rows]
        bad[-1][-1] = bad[-1][-1] + "0"
        b.perturb("typo_in_cell", {path: with_table(bad)})
        b.est_steps = 6 + r * c


@register
class ImpressInsertImage(V2Impress):
    name = "impress_insert_image"
    skills = ["insert-image", "file-dialogs", "slides"]
    clauses = [
        "insert the picture {img} on slide {k}",
        "put the image file {img} onto the \"{t}\" slide",
        "add {img} to slide {k} (Insert > Image)",
        "place the photo {img} on slide {k} of the deck",
        "slide {k} should show the image {img}; insert it",
    ]

    def build(self, p, b):
        slides, path, data = self.base(b)
        k = b.rng.randint(1, len(slides))
        img = f"{HOME}/Pictures/{b.rng.choice(['chart', 'team', 'office', 'map', 'product'])}_{b.rng.randint(10, 99)}.png"
        pic = synth_image(b.rng, 400, 300)
        b.put(img, pic)
        b.say(context=self.ctx(b, path), suffix=SAVE, img=img, k=k, t=slides[k - 1]["title"])

        def with_pic(idx):
            prs = pptx_load(data)
            pptx_add_picture(prs, idx, pic)
            return pptx_save(prs)
        self.finish(b, path, with_pic(k - 1), [{"type": "pictures", "slide": k - 1, "min": 1}, {"type": "count", "value": len(slides)}])
        b.perturb("wrong_slide", {path: with_pic(k % len(slides))})
        b.est_steps = 8


COLORS = {"dark blue": "1F3864", "light grey": "D9D9D9", "pale yellow": "FFF2CC", "dark green": "375623", "black": "000000"}


@register
class ImpressBackgroundAll(V2Impress):
    name = "impress_background_all"
    skills = ["master-slides", "backgrounds", "formatting"]
    clauses = [
        "change the background of every slide to a solid {cname} (hex #{hx})",
        "give all slides a plain {cname} background (#{hx}) — the master slide is the quickest way",
        "set a solid background colour #{hx} ({cname}) on all slides of the deck",
        "make the whole presentation use a {cname} background, colour code {hx}",
        "via the slide master, set the background fill to #{hx} for all slides",
    ]

    def build(self, p, b):
        slides, path, data = self.base(b)
        cname, hx = b.rng.choice(list(COLORS.items()))
        b.say(context=self.ctx(b, path), suffix=SAVE, cname=cname, hx=hx)

        def bg(master=True, idx=None, color=hx):
            prs = pptx_load(data)
            if master:
                pptx_set_background(prs, color)
            for i in idx or []:
                pptx_set_background(prs, color, i)
            return pptx_save(prs)
        self.finish(b, path, bg(True), [{"type": "background", "all": True, "rgb": hx}])
        b.perturb("first_slide_only", {path: bg(False, [0])})
        other = next(v for v in COLORS.values() if v != hx)
        b.perturb("wrong_colour", {path: bg(True, color=other)})
        b.alt("each_slide_individually", {path: bg(False, list(range(len(slides))))})
        b.est_steps = 8


@register
class ImpressNotesMulti(V2Impress):
    name = "impress_notes_multi"
    skills = ["notes-view", "typing", "slides"]
    clauses = [
        "add speaker notes: {spec}",
        "write these presenter notes into the deck — {spec}",
        "in the Notes view, enter {spec}",
        "the speaker notes should read as follows: {spec}",
        "put notes on several slides: {spec}",
    ]

    def build(self, p, b):
        slides, path, data = self.base(b)
        idx = sorted(b.rng.sample(range(len(slides)), b.rng.randint(2, 3)))
        notes = {i: sentence(b.rng, b.v) for i in idx}
        spec = "; ".join(f"slide {i + 1}: \"{notes[i]}\"" for i in idx)
        b.say(context=self.ctx(b, path), suffix=SAVE, spec=spec)
        good = [dict(s, notes=notes[i]) if i in idx else s for i, s in enumerate(slides)]
        self.finish(b, path, pptx_bytes(good), [{"type": "notes", "slide": i, "contains": notes[i]} for i in idx])
        part = [dict(s, notes=notes[i]) if i in idx[:-1] else s for i, s in enumerate(slides)]
        b.perturb("last_note_missing", {path: pptx_bytes(part)})
        swap = [dict(s, notes=notes[idx[(idx.index(i) + 1) % len(idx)]]) if i in idx else s for i, s in enumerate(slides)]
        b.perturb("notes_swapped", {path: pptx_bytes(swap)})
        b.est_steps = 3 + 4 * len(idx)


@register
class ImpressTitleColorAll(V2Impress):
    name = "impress_title_color_all"
    skills = ["master-slides", "character-formatting"]
    clauses = [
        "make the title text of every slide {cname} (#{hx})",
        "change all slide titles to the font colour #{hx} ({cname})",
        "recolour the titles on all slides to {cname}, hex {hx} — editing the master is fine",
        "every slide title should be written in {cname} (#{hx}); apply it",
        "set the title font colour to #{hx} throughout the presentation",
    ]

    def build(self, p, b):
        slides, path, data = self.base(b)
        cols = {"red": "C00000", "dark blue": "1F3864", "green": "00B050", "orange": "ED7D31", "purple": "7030A0"}
        cname, hx = b.rng.choice(list(cols.items()))
        b.say(context=self.ctx(b, path), suffix=SAVE, cname=cname, hx=hx)
        from pptx.dml.color import RGBColor

        def colour(idx, c=hx):
            prs = pptx_load(data)
            for i, s in enumerate(prs.slides):
                if i in idx:
                    for para in s.shapes.title.text_frame.paragraphs:
                        for r in para.runs:
                            r.font.color.rgb = RGBColor.from_string(c)
            return pptx_save(prs)
        n = len(slides)
        self.finish(b, path, colour(range(n)), [{"type": "titles_color_all", "all": True, "rgb": hx}])
        b.perturb("first_slide_only", {path: colour([0])})
        other = next(v for v in cols.values() if v != hx)
        b.perturb("wrong_colour", {path: colour(range(n), other)})
        b.est_steps = 4 + 2 * n if n < 6 else 10


@register
class ImpressDuplicateEdit(V2Impress):
    name = "impress_duplicate_edit"
    skills = ["slides", "duplicate", "editing"]
    clauses = [
        "duplicate slide {k} and change the copy's title to \"{N}\"",
        "make a copy of the \"{t}\" slide right after it and retitle the copy \"{N}\"",
        "use Duplicate Slide on slide {k}; the new slide's title must be \"{N}\"",
        "clone slide {k} ({t}) and rename the clone to \"{N}\"",
        "create a duplicate of slide {k} directly after it, titled \"{N}\"",
    ]

    def build(self, p, b):
        slides, path, data = self.base(b)
        k = b.rng.randint(2, len(slides))
        src = slides[k - 1]
        N = f"{src['title']} ({b.rng.choice(['continued', 'part 2', 'details', 'backup'])})"
        b.say(context=self.ctx(b, path), suffix=SAVE, k=k, t=src["title"], N=N)
        good = slides[:k] + [dict(src, title=N)] + slides[k:]
        checks = [{"type": "titles", "value": [s["title"] for s in good]}]
        if src.get("bullets"):
            checks.append({"type": "text_contains", "slide": k, "texts": src["bullets"][:1]})
        self.finish(b, path, pptx_bytes(good), checks)
        b.perturb("renamed_original", {path: pptx_bytes(slides[:k - 1] + [dict(src, title=N)] + slides[k - 1:])})
        b.perturb("empty_copy", {path: pptx_bytes(slides[:k] + [{"title": N}] + slides[k:])}) if src.get("bullets") else None
        b.perturb("copy_at_end", {path: pptx_bytes(slides + [dict(src, title=N)])}) if k < len(slides) else None
        b.est_steps = 6
