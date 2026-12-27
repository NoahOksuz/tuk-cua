"""GIMP, VLC, VS Code and file-manager (os) families."""
from __future__ import annotations

import io
import json
import os

from ..core import HOME, Builder, Family, local_file, register, rule, vm_file, vm_oracle_upload
from ..files import docx_bytes, grayscale_variants, image_transform, multiframe_tiff, synth_image, wav_tone
from ..grammar import join_and
from .office import _tiny_pdf

# =============================================================================== GIMP


class GimpFamily(Family):
    domain = "gimp"
    apps = ["gimp"]
    ext_metrics = True

    def setup(self, b: Builder, fmt="PNG"):
        w, h = b.rng.choice([(320, 240), (400, 300), (480, 320), (360, 360), (300, 420)])
        ext = "png" if fmt == "PNG" else "jpg"
        stem = b.rng.choice(["photo", "scan", "banner", "poster", "sketch", "logo", "chart", "cover", "tile", "badge"])
        name = f"{stem}_{b.v.one('city').lower()}.{ext}"
        src = f"{HOME}/Desktop/{name}" if b.rng.random() < 0.6 else f"{HOME}/Pictures/{name}"
        data = synth_image(b.rng, w, h, fmt)
        b.put(src, data)
        b.launch(["gimp", src])
        b.sleep(5)
        return src, data, (w, h), stem

    def out_path(self, b, src, suffix, ext="png"):
        d = os.path.dirname(src)
        stem = os.path.splitext(os.path.basename(src))[0]
        return f"{d}/{stem}_{suffix}.{ext}"

    def finish(self, b, out, gold_bytes, options, extra=None, gold_file=None):
        gold = b.gold("gold.png", gold_bytes) if gold_file is None else gold_file
        b.oracle(out, gold_bytes)
        b.evaluator = {"func": "cua22_image_match", "result": vm_file(out), "expected": local_file(gold), "options": options}
        if extra:
            b.evaluator = extra(b.evaluator)
        vm_oracle_upload(b)


@register
class GimpFlip(GimpFamily):
    name = "gimp_flip"
    skills = ["image-transform", "export"]
    clauses = [
        "flip the image {dirw} and export the result as {out}",
        "mirror the picture {dirw}, then export it to {out}",
        "create a copy of the image flipped {dirw} and save it as {out}",
        "use GIMP to flip this image {dirw} and export it as a PNG named {name}, in the same folder",
    ]

    def build(self, p, b):
        src, data, size, stem = self.setup(b)
        op = b.rng.choice(["flip_h", "flip_v"])
        dirw = "horizontally" if op == "flip_h" else "vertically"
        out = self.out_path(b, src, b.rng.choice(["flipped", "mirror", "flip"]))
        b.say(dirw=dirw, out=out, name=os.path.basename(out))
        good = image_transform(data, op)
        if op == "flip_h":  # OSWorld's own mirror metric for the horizontal case
            orig = b.gold("original.png", image_transform(data, "none"))
            b.oracle(out, good)
            b.evaluator = {"func": "check_image_mirror", "result": vm_file(out), "expected": local_file(orig)}
            vm_oracle_upload(b)
        else:
            self.finish(b, out, good, {"min_ssim": 0.95})
        other = "flip_v" if op == "flip_h" else "flip_h"
        b.perturb("wrong_axis", {out: image_transform(data, other)})
        b.perturb("unchanged_export", {out: image_transform(data, "none")})
        b.est_steps = 6


@register
class GimpRotate(GimpFamily):
    name = "gimp_rotate"
    skills = ["image-transform", "export"]
    clauses = [
        "rotate the image {angle} and export it as {out}",
        "turn the picture {angle}, then export the rotated version to {out}",
        "export a copy of the image rotated {angle} to {out}",
        "the photo is sideways; rotate it {angle} and export as {name} next to the original",
    ]

    def build(self, p, b):
        src, data, size, stem = self.setup(b)
        op, angle = b.rng.choice([("rotate90", "90 degrees clockwise"), ("rotate270", "90 degrees counter-clockwise"),
                                  ("rotate180", "180 degrees")])
        out = self.out_path(b, src, "rotated")
        b.say(angle=angle, out=out, name=os.path.basename(out))
        self.finish(b, out, image_transform(data, op), {"min_ssim": 0.95})
        wrong = {"rotate90": "rotate270", "rotate270": "rotate90", "rotate180": "flip_v"}[op]
        b.perturb("wrong_direction", {out: image_transform(data, wrong)})
        b.perturb("unchanged", {out: image_transform(data, "none")})
        b.est_steps = 6


@register
class GimpScale(GimpFamily):
    name = "gimp_scale"
    skills = ["image-size", "export", "dialogs"]
    clauses = [
        "scale the image to {w}x{h} pixels and export it as {out}",
        "resize the picture to exactly {w} by {h} px and export the result to {out}",
        "make a {w}x{h} version of this image saved as {out}",
        "change the image size to width {w} and height {h} (unlink the chain if needed) and export it as {name}",
    ]

    def build(self, p, b):
        src, data, (w0, h0), stem = self.setup(b)
        f = b.rng.choice([0.5, 0.75, 1.5, 0.6])
        w, h = int(w0 * f), int(h0 * f)
        if b.rng.random() < 0.3:
            h = int(h0 * f * b.rng.choice([0.8, 1.25]))
        out = self.out_path(b, src, f"{w}x{h}")
        b.say(w=w, h=h, out=out, name=os.path.basename(out))
        good = image_transform(data, "resize", (w, h))
        gold = b.gold("gold.png", good)
        b.oracle(out, good)
        b.evaluator = {"func": ["check_image_size", "cua22_image_match"], "conj": "and",
                       "result": [vm_file(out), vm_file(out, dest="result2_" + os.path.basename(out))],
                       "expected": [rule({"width": w, "height": h}), local_file(gold)],
                       "options": [{}, {"min_ssim": 0.9, "max_mad": 8, "min_corr": 0.9}]}
        vm_oracle_upload(b)
        b.perturb("off_by_one_px", {out: image_transform(data, "resize", (w + 1, h))})
        b.perturb("kept_aspect_wrong_h", {out: image_transform(data, "resize", (w, int(h0 * w / w0) + (3 if int(h0 * w / w0) == h else 0)))})
        b.perturb("wrong_content", {out: image_transform(image_transform(data, "flip_v"), "resize", (w, h))})
        b.est_steps = 8


@register
class GimpGrayscale(GimpFamily):
    name = "gimp_grayscale"
    skills = ["color-adjustment", "export"]
    clauses = [
        "convert the image to grayscale and export it as {out}",
        "make a black-and-white (grayscale) copy of the picture at {out}",
        "desaturate the image completely and export the result to {out}",
        "remove all color from this image and export it as {name} in the same folder",
    ]

    def build(self, p, b):
        src, data, size, stem = self.setup(b)
        out = self.out_path(b, src, b.rng.choice(["gray", "bw", "grayscale"]))
        b.say(out=out, name=os.path.basename(out))
        variants = grayscale_variants(data)
        gold = b.gold("gold_variants.tiff", multiframe_tiff(variants))
        oracle_png = io.BytesIO()
        variants[0].save(oracle_png, "PNG")
        self.finish(b, out, oracle_png.getvalue(), {"min_ssim": 0.9, "max_mad": 8, "min_corr": 0.95, "grayscale": True},
                    gold_file=gold)
        b.perturb("still_color", {out: image_transform(data, "none")})
        b.perturb("inverted_gray", {out: image_transform(image_transform(data, "grayscale", "rgb"), "invert")})
        b.est_steps = 6


@register
class GimpCrop(GimpFamily):
    name = "gimp_crop"
    skills = ["selection", "crop", "export"]
    clauses = [
        "crop the image to its {part} half (a {w}x{h} region) and export it as {out}",
        "keep only the {part} half of the picture, {w} by {h} pixels, and export it to {out}",
        "cut the image down to the {part} {w}x{h} pixels and export as {out}",
        "export just the {part} half of this image ({w}x{h} px) as {name}",
    ]

    def build(self, p, b):
        src, data, (w0, h0), stem = self.setup(b)
        part = b.rng.choice(["left", "right", "top", "bottom"])
        box = {"left": (0, 0, w0 // 2, h0), "right": (w0 - w0 // 2, 0, w0, h0), "top": (0, 0, w0, h0 // 2),
               "bottom": (0, h0 - h0 // 2, w0, h0)}[part]
        w, h = box[2] - box[0], box[3] - box[1]
        out = self.out_path(b, src, part)
        b.say(part=part, w=w, h=h, out=out, name=os.path.basename(out))
        self.finish(b, out, image_transform(data, "crop", box), {"min_ssim": 0.85})
        opp = {"left": "right", "right": "left", "top": "bottom", "bottom": "top"}[part]
        obox = {"left": (0, 0, w0 // 2, h0), "right": (w0 - w0 // 2, 0, w0, h0), "top": (0, 0, w0, h0 // 2),
                "bottom": (0, h0 - h0 // 2, w0, h0)}[opp]
        b.perturb("opposite_half", {out: image_transform(data, "crop", obox)})
        b.perturb("scaled_not_cropped", {out: image_transform(data, "resize", (w, h))})
        b.est_steps = 9


@register
class GimpExportJpeg(GimpFamily):
    name = "gimp_export_jpeg"
    skills = ["export", "file-formats"]
    clauses = [
        "export this image as a JPEG file at {out}",
        "save a JPG version of the picture to {out}",
        "convert the image to JPEG format, exported as {out}",
        "produce {name} (JPEG) from this image in the same folder",
    ]

    def build(self, p, b):
        src, data, size, stem = self.setup(b)
        out = self.out_path(b, src, b.rng.choice(["web", "export", "final"]), ext="jpg")
        b.say(out=out, name=os.path.basename(out))
        self.finish(b, out, image_transform(data, "none", fmt="JPEG"), {"min_ssim": 0.9, "format": "JPEG"})
        b.perturb("png_with_jpg_name", {out: image_transform(data, "none", fmt="PNG")})
        b.perturb("wrong_image", {out: image_transform(data, "flip_h", fmt="JPEG")})
        b.est_steps = 6


# =============================================================================== VLC

@register
class VlcSavePlaylist(Family):
    name = "vlc_save_playlist"
    domain = "vlc"
    apps = ["vlc"]
    skills = ["media-player", "playlists", "file-dialogs"]
    clauses = [
        "in VLC, build a playlist containing {tracks} and save it as {out}",
        "add {tracks} to VLC's playlist and save the playlist to {out}",
        "make a VLC playlist file at {out} with exactly these tracks: {tracks}",
        "queue {tracks} in VLC, then use Save Playlist to write {out}",
    ]

    def build(self, p, b):
        d = f"{HOME}/Music/{b.v.one('project').lower()}_{b.rng.choice(['mix', 'set', 'demos', 'takes'])}"
        names = b.rng.sample(["intro", "verse", "chorus", "bridge", "outro", "ambient", "drums", "bass", "lead", "pad",
                              "loop", "sketch", "theme", "reprise"], b.rng.randint(4, 6))
        files = [f"{n}_{b.rng.randint(1, 9)}.wav" for n in names]
        for i, f in enumerate(files):
            b.put(f"{d}/{f}", wav_tone(220 + 70 * i, 1.5))
        pick = b.rng.sample(files, b.rng.randint(2, 3))
        rest = [f for f in files if f not in pick]
        out = f"{HOME}/Music/{b.rng.choice(['playlist', 'favorites', 'session', 'queue'])}_{b.rng.randint(1, 99)}.m3u"
        b.launch("VLC_VERBOSE=-1 vlc --no-video-title-show", shell=True)
        b.sleep(3)
        b.say(context=f"The audio files are in {d}.", tracks=join_and(pick), out=out)
        import re
        rules = {"expect": [re.escape(f) for f in pick], "unexpect": [re.escape(f) for f in rest]}
        m3u = "#EXTM3U\n" + "".join(f"#EXTINF:1,{f}\n{d}/{f}\n" for f in pick)
        b.oracle(out, m3u)
        b.evaluator = {"func": "check_list", "result": vm_file(out), "expected": rule(rules)}
        vm_oracle_upload(b)
        b.perturb("missing_track", {out: "#EXTM3U\n" + "".join(f"{d}/{f}\n" for f in pick[:-1])})
        b.perturb("extra_track", {out: "#EXTM3U\n" + "".join(f"{d}/{f}\n" for f in pick + rest[:1])})
        b.est_steps = 10


# =============================================================================== VS Code

class CodeFamily(Family):
    domain = "vs_code"
    apps = ["vscode"]

    def project(self, b: Builder) -> str:
        return f"{HOME}/{b.rng.choice(['projects', 'code', 'work'])}/{b.v.one('project').lower()}-{b.rng.choice(['api', 'tool', 'service', 'app', 'scripts'])}"

    def open_code(self, b, path):
        b.launch(["code", path])
        b.sleep(5)
        b.activate("Visual Studio Code")


@register
class CodeJsonEdit(CodeFamily):
    name = "vscode_json_edit"
    skills = ["text-editing", "json", "config"]
    clauses = [
        "in {file}, set {k1} to {v1} and {k2} to {v2}",
        "edit the JSON config {file}: change {k1} to {v1} and {k2} to {v2}, keeping the file valid JSON",
        "update {file} so that {k1} is {v1} and {k2} is {v2}",
        "open {file} in VS Code and change two settings: {k1} = {v1}, {k2} = {v2}",
    ]

    def build(self, p, b):
        rng = b.rng
        proj = self.project(b)
        cfg = {"name": os.path.basename(proj), "version": f"{rng.randint(0, 3)}.{rng.randint(0, 9)}.{rng.randint(0, 20)}",
               "server": {"host": "127.0.0.1", "port": rng.choice([8000, 8080, 5000, 3000]), "workers": rng.randint(1, 8)},
               "logging": {"level": rng.choice(["info", "warning"]), "file": "logs/app.log"},
               "features": {"cache": rng.choice([True, False]), "beta": False}, "retries": rng.randint(1, 5)}
        cands = [(["server", "port"], rng.choice([8081, 9000, 7070, 8443])), (["server", "workers"], rng.randint(9, 16)),
                 (["logging", "level"], rng.choice(["debug", "error"])), (["features", "beta"], True),
                 (["features", "cache"], not cfg["features"]["cache"]), (["retries"], rng.randint(6, 10)),
                 (["server", "host"], "0.0.0.0")]
        (k1, v1), (k2, v2) = rng.sample(cands, 2)
        file = f"{proj}/config.json"
        b.put(file, json.dumps(cfg, indent=2) + "\n")
        b.put(f"{proj}/README.md", f"# {cfg['name']}\n\nService configuration lives in config.json.\n")
        self.open_code(b, proj)
        fmt = lambda v: json.dumps(v)
        b.say(file=file, k1=".".join(k1), v1=fmt(v1), k2=".".join(k2), v2=fmt(v2))
        good = json.loads(json.dumps(cfg))

        def setk(d, ks, v):
            for k in ks[:-1]:
                d = d[k]
            d[ks[-1]] = v
        setk(good, k1, v1)
        setk(good, k2, v2)
        rules = {"expect": [{"key": k1, "method": "eq", "ref": v1}, {"key": k2, "method": "eq", "ref": v2},
                            {"key": ["name"], "method": "eq", "ref": cfg["name"]}]}
        b.oracle(file, json.dumps(good, indent=2) + "\n")
        b.evaluator = {"func": "check_json", "result": vm_file(file), "expected": rule(rules)}
        vm_oracle_upload(b)
        half = json.loads(json.dumps(cfg))
        setk(half, k1, v1)
        b.perturb("only_one_changed", {file: json.dumps(half, indent=2)})
        strv = json.loads(json.dumps(good))
        setk(strv, k1, str(v1) if not isinstance(v1, str) else v1 + " ")
        b.perturb("wrong_type", {file: json.dumps(strv, indent=2)})
        b.perturb("invalid_json", {file: json.dumps(good, indent=2)[:-3]})
        b.est_steps = 7


PY_FUNCS = ["load_records", "parse_line", "compute_total", "normalize_name", "fetch_rates", "build_index",
            "clean_rows", "summarize", "export_report", "read_config", "merge_tables", "validate_entry"]


def _py_module(b, fname, uses):
    rng = b.rng
    other = rng.sample([f for f in PY_FUNCS if f != fname], 2)
    lines = ['"""Utilities for the %s pipeline."""' % b.v.one("project").lower(), "import json", "", "",
             f"def {fname}(items, factor=1):",
             f"    \"\"\"Return the processed values.\"\"\"",
             "    out = []", "    for item in items:", "        out.append(item * factor)", "    return out", "", ""]
    lines += [f"def {other[0]}(path):", "    with open(path) as fh:", f"        data = {fname}(json.load(fh))",
              "    return data", "", ""]
    for i in range(uses - 1):
        lines += [f"def {other[1]}_{i}(rows):", f"    return sum({fname}(rows, {i + 2}))", "", ""]
    lines += ["if __name__ == \"__main__\":", f"    print({fname}([1, 2, 3]))", ""]
    return "\n".join(lines)


@register
class CodeRenameSymbol(CodeFamily):
    name = "vscode_rename_symbol"
    skills = ["code-editing", "refactoring"]
    clauses = [
        "rename the function {old} to {new} in {file}, including every call to it",
        "in {file}, change the name {old} to {new} everywhere (definition and all uses)",
        "refactor {file}: the function {old} should be called {new}; update all references",
        "use rename symbol (F2) or find/replace so that {old} becomes {new} throughout {file}",
    ]

    def build(self, p, b):
        old = b.rng.choice(PY_FUNCS)
        new = b.rng.choice(["process_items", "apply_factor", "scale_values", "transform_list", "map_values", "run_step"])
        proj = self.project(b)
        file = f"{proj}/{b.rng.choice(['utils', 'helpers', 'pipeline', 'core'])}.py"
        src = _py_module(b, old, b.rng.randint(2, 4))
        b.put(file, src)
        self.open_code(b, proj)
        b.say(old=old, new=new, file=file)
        good = src.replace(old, new)
        gold = b.gold("gold.py", good)
        b.oracle(file, good)
        b.evaluator = {"func": "compare_text_file", "result": vm_file(file), "expected": local_file(gold)}
        vm_oracle_upload(b)
        b.perturb("definition_only", {file: src.replace(f"def {old}(", f"def {new}(")})
        b.perturb("one_call_missed", {file: good.replace(new, old, 2).replace(old, new, 1)})
        b.est_steps = 6


@register
class CodeEnvEdit(CodeFamily):
    name = "vscode_env_edit"
    skills = ["text-editing", "config"]
    ext_metrics = True
    clauses = [
        "in {file}, change {k1} to {v1} and add a new line {k2}={v2}",
        "edit {file}: set {k1}={v1}, and append the variable {k2} with value {v2}",
        "update the environment file {file} so {k1} is {v1}; also define {k2}={v2}",
        "open {file}, replace the value of {k1} with {v1}, and add {k2}={v2} on its own line",
    ]

    def build(self, p, b):
        rng = b.rng
        proj = self.project(b)
        file = f"{proj}/.env" if rng.random() < 0.5 else f"{proj}/settings.ini"
        keys = {"APP_ENV": "staging", "DB_HOST": "db.internal", "DB_PORT": str(rng.choice([5432, 3306])),
                "CACHE_TTL": str(rng.randint(30, 600)), "LOG_LEVEL": "info", "MAX_UPLOAD_MB": str(rng.randint(5, 50)),
                "REGION": b.v.one("city").lower()}
        items = list(keys.items())
        rng.shuffle(items)
        k1 = rng.choice([k for k, _ in items])
        v1 = {"APP_ENV": "production", "DB_HOST": "db-replica.internal", "DB_PORT": "6432", "CACHE_TTL": str(rng.randint(700, 3600)),
              "LOG_LEVEL": "debug", "MAX_UPLOAD_MB": str(rng.randint(60, 200)), "REGION": b.v.one("city").lower() + "2"}[k1]
        k2, v2 = rng.choice([("FEATURE_FLAGS", "beta,search"), ("TIMEZONE", "UTC"), ("SMTP_PORT", "2525"),
                             ("WORKERS", str(rng.randint(2, 12))), ("API_TIMEOUT", str(rng.randint(5, 60)))])
        src = "".join(f"{k}={v}\n" for k, v in items)
        b.put(file, src)
        self.open_code(b, proj)
        b.say(file=file, k1=k1, v1=v1, k2=k2, v2=v2)
        good_lines = [f"{k}={v1 if k == k1 else v}" for k, v in items] + [f"{k2}={v2}"]
        b.oracle(file, "\n".join(good_lines) + "\n")
        b.evaluator = {"func": "cua22_text_lines", "result": vm_file(file), "expected": rule({"lines": good_lines, "ordered": False})}
        vm_oracle_upload(b)
        b.perturb("added_not_changed", {file: src + f"{k2}={v2}\n"})
        b.perturb("duplicate_key", {file: src + f"{k1}={v1}\n{k2}={v2}\n"})
        b.perturb("spaces_around_eq", {file: "\n".join(good_lines[:-1] + [f"{k2} = {v2}"]) + "\n"})
        b.est_steps = 6


@register
class CodeCreateFile(CodeFamily):
    name = "vscode_create_file"
    skills = ["file-creation", "typing"]
    ext_metrics = True
    clauses = [
        "create a new file {file} containing these lines, in order: {lines}",
        "add the file {name} to the {proj} folder with one entry per line: {lines}",
        "make {file} and write the following lines into it: {lines}",
        "in VS Code, create {file} listing {lines}, each on its own line",
    ]

    def build(self, p, b):
        rng = b.rng
        proj = self.project(b)
        kind = rng.choice(["requirements", "gitignore", "authors", "todo"])
        if kind == "requirements":
            name = "requirements.txt"
            lines = [f"{p_}=={rng.randint(1, 4)}.{rng.randint(0, 12)}.{rng.randint(0, 9)}" for p_ in rng.sample(
                ["requests", "flask", "numpy", "pandas", "pyyaml", "click", "rich", "httpx", "pydantic", "jinja2"], rng.randint(2, 4))]
        elif kind == "gitignore":
            name = ".gitignore"
            lines = rng.sample(["__pycache__/", "*.log", ".env", "build/", "dist/", "*.tmp", ".venv/", "node_modules/", "coverage/"], rng.randint(3, 5))
        elif kind == "authors":
            name = "AUTHORS"
            lines = [f"{b.v.person()} <{b.v.one('first').lower()}@{rng.choice(['example.org', 'corp.example'])}>" for _ in range(rng.randint(2, 3))]
        else:
            name = "TODO.txt"
            lines = [f"- {b.v.one('term')} for {b.v.one('topic')}" for _ in range(rng.randint(2, 4))]
        b.put(f"{proj}/README.md", f"# {os.path.basename(proj)}\n")
        file = f"{proj}/{name}"
        self.open_code(b, proj)
        b.say(file=file, name=name, proj=os.path.basename(proj), lines=join_and([f'"{x}"' for x in lines]))
        b.oracle(file, "\n".join(lines) + "\n")
        b.evaluator = {"func": "cua22_text_lines", "result": vm_file(file), "expected": rule({"lines": lines, "ordered": True})}
        vm_oracle_upload(b)
        b.perturb("wrong_order", {file: "\n".join(lines[::-1]) + "\n"} if len(lines) > 1 else {file: ""})
        b.perturb("one_line", {file: " ".join(lines) + "\n"})
        b.perturb("wrong_name", {f"{proj}/{name}.txt": "\n".join(lines) + "\n"})
        b.est_steps = 4 + len(lines)


@register
class CodeRemoveDebug(CodeFamily):
    name = "vscode_remove_debug_lines"
    skills = ["code-editing", "search"]
    ext_metrics = True
    clauses = [
        "delete every line in {file} that contains {marker}",
        "clean up {file} by removing all the {what} lines (the ones with {marker})",
        "remove the {what} statements from {file}; leave everything else unchanged",
        "strip all lines containing {marker} out of {file}",
    ]

    def build(self, p, b):
        rng = b.rng
        proj = self.project(b)
        lang = rng.choice(["py", "js"])
        marker, what = ("print(\"DEBUG", "debug print") if lang == "py" else ("console.log(", "console.log")
        body = []
        names = rng.sample(["total", "count", "rows", "price", "items", "cache", "result", "offset"], 5)
        for i, n in enumerate(names):
            if lang == "py":
                body.append(f"{n} = compute_{n}(data)")
                if rng.random() < 0.6 or i == 0:
                    body.append(f"print(\"DEBUG {n}\", {n})")
            else:
                body.append(f"const {n} = compute{n.capitalize()}(data);")
                if rng.random() < 0.6 or i == 0:
                    body.append(f"console.log('{n}', {n});")
        if lang == "py":
            lines = ["def run(data):"] + ["    " + x for x in body] + ["    return total", ""]
        else:
            lines = ["function run(data) {"] + ["  " + x for x in body] + ["  return total;", "}", ""]
        src = "\n".join(lines)
        file = f"{proj}/{rng.choice(['main', 'report', 'job'])}.{lang}"
        b.put(file, src)
        self.open_code(b, proj)
        b.say(file=file, marker=marker if lang == "js" else "print(\"DEBUG", what=what)
        keep = [l for l in lines if marker not in l]
        b.oracle(file, "\n".join(keep))
        b.evaluator = {"func": "cua22_text_lines", "result": vm_file(file),
                       "expected": rule({"lines": [l for l in keep if l.strip()], "ordered": True})}
        vm_oracle_upload(b)
        dbg = [l for l in lines if marker in l]
        b.perturb("one_left", {file: "\n".join([l for l in lines if marker not in l or l == dbg[-1]])})
        b.perturb("commented_out", {file: "\n".join([("# " if lang == "py" else "// ") + l if marker in l else l for l in lines])})
        b.est_steps = 3 + 2 * len(dbg)


def settings_any_eval(user_settings: str, project: str, expected: dict) -> dict:
    """User settings are asked for, but the same keys in the open folder's workspace settings are
    accepted too (the Settings editor has a User/Workspace switch)."""
    paths = [user_settings, f"{project}/.vscode/settings.json"]
    return {"func": "cua22_json_settings_any",
            "result": {"type": "vm_file", "path": paths, "dest": ["user_settings.json", "workspace_settings.json"],
                       "multi": True, "gives": [0, 1]},
            "expected": rule({"expected": expected})}


VSC_SETTINGS = [("editor.renderWhitespace", "all", "render all whitespace characters"),
                ("editor.cursorStyle", "block", "use a block cursor"),
                ("editor.lineNumbers", "relative", "show relative line numbers"),
                ("editor.minimap.enabled", False, "hide the minimap"),
                ("files.trimTrailingWhitespace", True, "trim trailing whitespace when saving"),
                ("editor.formatOnSave", True, "format files on save"),
                ("explorer.confirmDelete", False, "stop asking for confirmation when deleting files in the explorer"),
                ("editor.smoothScrolling", True, "enable smooth scrolling in the editor"),
                ("editor.cursorBlinking", "solid", "make the cursor stop blinking (solid)"),
                ("workbench.editor.showTabs", "single", "show only a single editor tab"),
                ("editor.stickyScroll.enabled", False, "turn off sticky scroll"),
                ("files.insertFinalNewline", True, "always insert a final newline when saving"),
                ("editor.fontSize", 17, "set the editor font size to 17"),
                ("editor.tabSize", 3, "set the tab size to 3 spaces"),
                ("editor.rulers", [100], "show a vertical ruler at column 100"),
                ("terminal.integrated.fontSize", 15, "set the integrated terminal font size to 15")]


@register
class CodeUserSetting(CodeFamily):
    name = "vscode_user_setting"
    skills = ["settings", "app-configuration"]
    ext_metrics = True
    clauses = [
        "change VS Code's user settings to {d1} and {d2}",
        "configure VS Code (user settings, not workspace) to {d1}; also {d2}",
        "in VS Code's user preferences, {d1} and {d2}",
        "adjust the editor in your user settings: {d1}, and {d2}",
    ]

    def build(self, p, b):
        (k1, v1, d1), (k2, v2, d2) = b.rng.sample(VSC_SETTINGS, 2)
        settings = f"{HOME}/.config/Code/User/settings.json"
        base = {"workbench.startupEditor": "none", "security.workspace.trust.enabled": False}
        b.put(settings, json.dumps(base, indent=4))
        proj = self.project(b)
        b.put(f"{proj}/notes.md", "# notes\n")
        self.open_code(b, proj)
        b.say(d1=d1, d2=d2)
        good = dict(base, **{k1: v1, k2: v2})
        b.oracle(settings, json.dumps(good, indent=4))
        b.evaluator = settings_any_eval(settings, proj, {k1: v1, k2: v2})
        vm_oracle_upload(b)
        b.perturb("only_first", {settings: json.dumps(dict(base, **{k1: v1}), indent=4)})
        b.alt("workspace_settings", {f"{proj}/.vscode/settings.json": "// workspace\n" + json.dumps({k1: v1, k2: v2}, indent=4)})
        b.est_steps = 8


# =============================================================================== file manager (os)

LISTING = ("import os,sys,json\n"
           "r=sys.argv[1]\n"
           "o=[]\n"
           "if os.path.isdir(r):\n"
           " for d,ds,fs in os.walk(r):\n"
           "  ds[:]=[x for x in ds if not x.startswith('.')]\n"
           "  rel=os.path.relpath(d,r)\n"
           "  if rel!='.': o.append(rel+'/')\n"
           "  for f in fs:\n"
           "   if not f.startswith('.'): o.append(os.path.normpath(os.path.join(rel,f))+':'+str(os.path.getsize(os.path.join(d,f))))\n"
           "sys.stdout.write(json.dumps(sorted(o)))\n")


def listing_of(files: dict, root: str) -> str:
    """Offline twin of LISTING for a {vm_path: bytes|None} map; dirs: keys ending with '/'."""
    o = set()
    for p, data in files.items():
        if data is None or not p.startswith(root + "/"):
            continue
        rel = p[len(root) + 1:]
        parts = rel.rstrip("/").split("/")
        for i in range(1, len(parts)):
            o.add("/".join(parts[:i]) + "/")
        if p.endswith("/"):
            o.add(rel)
        else:
            o.add(rel + ":" + str(len(data)))
    return json.dumps(sorted(o))


def listing_eval(root: str, expected: str):
    return {"func": "exact_match", "result": {"type": "vm_command_line", "command": ["python", "-c", LISTING, root]},
            "expected": rule({"expected": expected})}


def _small_file(b, ext):
    d = _small_file_raw(b, ext)
    return d.encode() if isinstance(d, str) else d


def _small_file_raw(b, ext):
    rng = b.rng
    if ext == "pdf":
        return _tiny_pdf([f"{b.v.one('topic')} {rng.randint(1, 999)}"])
    if ext in ("jpg", "png"):
        return synth_image(rng, 48, 36, "JPEG" if ext == "jpg" else "PNG", asym=False)
    if ext == "docx":
        return docx_bytes([{"p": f"{b.v.one('topic')} notes {rng.randint(1, 99)}"}])
    if ext == "csv":
        return f"id,value\n{rng.randint(1, 9)},{rng.randint(10, 99)}\n"
    if ext == "wav":
        return wav_tone(330, 0.2)
    return f"{b.v.one('topic')} - {b.v.person()} - {rng.randint(1, 9999)}\n"


class FilesFamily(Family):
    domain = "os"
    apps = ["file_manager"]

    def make_dir(self, b, exts, n, words=None):
        root = f"{HOME}/{b.rng.choice(['Documents', 'Desktop', 'Downloads'])}/{b.v.one('project')}_{b.rng.choice(['files', 'share', 'archive', 'inbox'])}"
        words = words or [b.v.one("stem") for _ in range(n)]
        files = {}
        for i in range(n):
            ext = exts[i % len(exts)]
            name = f"{words[i]}_{b.rng.randint(10, 99)}.{ext}"
            while f"{root}/{name}" in files:
                name = f"{words[i]}_{b.rng.randint(100, 999)}.{ext}"
            files[f"{root}/{name}"] = _small_file(b, ext)
        return root, files

    def setup(self, b, root, files, dirs=()):
        for p, d in files.items():
            b.put(p, d)
        for dd in dirs:
            b.put(dd + "/.keep", "")
        b.launch(["nautilus", root])
        b.sleep(3)

    def finish(self, b, root, end_files: dict, init_files: dict, extra_dirs=()):
        for p in init_files:
            if p not in end_files:
                b.oracle(p, None)
        for p, d in end_files.items():
            if d is not None and init_files.get(p) != d:
                b.oracle(p, d)
        for dd in extra_dirs:
            b.oracle(dd + "/.keep", "")
        state = dict(end_files)
        for dd in extra_dirs:
            state[dd + "/"] = b""
        b.evaluator = listing_eval(root, listing_of(state, root))
        vm_oracle_upload(b)

    def perturb_files(self, b, label, init_files, end_files, extra_dirs=()):
        ch = {}
        for p in init_files:
            if p not in end_files:
                ch[p] = None
        for p, d in end_files.items():
            if init_files.get(p) != d:
                ch[p] = d
        for dd in extra_dirs:
            ch[dd + "/.keep"] = ""
        b.perturb(label, ch)


@register
class FilesMoveByExt(FilesFamily):
    name = "files_move_by_extension"
    skills = ["file-management", "selection", "move"]
    clauses = [
        "move all the .{ext} files from {root} into the subfolder {sub}",
        "put every {ext} file in {root} into a folder named {sub} inside it[ (create the folder if needed)|]",
        "in {root}, collect all .{ext} files into {root}/{sub}",
        "tidy {root}: the .{ext} files belong in its {sub} subfolder; move them there",
    ]

    def build(self, p, b):
        exts = b.rng.sample(["pdf", "txt", "jpg", "docx", "csv"], 3)
        root, files = self.make_dir(b, exts, b.rng.randint(6, 10))
        ext = exts[0]
        sub = {"pdf": "PDFs", "txt": "Text", "jpg": "Photos", "docx": "Documents", "csv": "Data"}[ext]
        exists = b.rng.random() < 0.5
        self.setup(b, root, files, dirs=[f"{root}/{sub}"] if exists else [])
        b.say(ext=ext, root=root, sub=sub)
        end = {}
        for pth, d in files.items():
            end[f"{root}/{sub}/{os.path.basename(pth)}" if pth.endswith("." + ext) else pth] = d
        self.finish(b, root, end, files, extra_dirs=[f"{root}/{sub}"])
        moved = [pp for pp in files if pp.endswith("." + ext)]
        part = {(f"{root}/{sub}/{os.path.basename(pp)}" if pp in moved[1:] else pp): d for pp, d in files.items()}
        self.perturb_files(b, "one_left_behind", files, part, extra_dirs=[f"{root}/{sub}"])
        copied = dict(files)
        copied.update({f"{root}/{sub}/{os.path.basename(pp)}": files[pp] for pp in moved})
        self.perturb_files(b, "copied_not_moved", files, copied, extra_dirs=[f"{root}/{sub}"])
        b.est_steps = 6 + len(moved)


@register
class FilesRename(FilesFamily):
    name = "files_rename"
    skills = ["file-management", "rename"]
    clauses = [
        "rename {old} in {root} to {new}",
        "in the folder {root}, change the file name {old} to {new}",
        "give the file {old} (in {root}) the new name {new}",
        "the file {root}/{old} should be called {new}; rename it",
    ]

    def build(self, p, b):
        root, files = self.make_dir(b, ["txt", "pdf", "docx", "csv"], b.rng.randint(4, 7))
        oldp = b.rng.choice(list(files))
        old = os.path.basename(oldp)
        ext = old.rsplit(".", 1)[1]
        new = f"{b.v.one('stem')}_{b.rng.choice(['final', 'v2', 'approved', 'signed', str(b.rng.randint(2024, 2030))])}.{ext}"
        self.setup(b, root, files)
        b.say(old=old, new=new, root=root)
        end = {(f"{root}/{new}" if pth == oldp else pth): d for pth, d in files.items()}
        self.finish(b, root, end, files)
        self.perturb_files(b, "lost_extension", files, {(f"{root}/{new[:-len(ext) - 1]}" if pth == oldp else pth): d for pth, d in files.items()})
        dup = dict(files)
        dup[f"{root}/{new}"] = files[oldp]
        self.perturb_files(b, "copy_instead_of_rename", files, dup)
        b.est_steps = 4


@register
class FilesMakeFolders(FilesFamily):
    name = "files_make_folders"
    skills = ["file-management", "folders"]
    clauses = [
        "inside {root}, create the folders {tree}",
        "set up this folder structure in {root}: {tree}",
        "make new directories under {root}: {tree}",
        "organise {root} by creating {tree}",
    ]

    def build(self, p, b):
        root, files = self.make_dir(b, ["txt"], b.rng.randint(1, 3))
        top = b.rng.choice([[str(y) for y in b.rng.sample(range(2021, 2031), 2)], ["Invoices", "Receipts"],
                            ["Clients", "Internal"], [b.v.one("city") for _ in range(2)]])
        top = list(dict.fromkeys(top))
        subs = b.rng.choice([["Q1", "Q2"], ["Q1", "Q2", "Q3", "Q4"], ["Paid", "Unpaid"], ["Drafts", "Final"], []])
        dirs = []
        for t in top:
            dirs.append(f"{root}/{t}")
            for s in subs:
                dirs.append(f"{root}/{t}/{s}")
        tree = join_and([f"{t}" + (f" (with subfolders {join_and(subs)})" if subs else "") for t in top])
        self.setup(b, root, files)
        b.say(root=root, tree=tree)
        self.finish(b, root, dict(files), files, extra_dirs=dirs)
        self.perturb_files(b, "missing_subfolder", files, dict(files), extra_dirs=dirs[:-1])
        self.perturb_files(b, "wrong_name_case", files, dict(files), extra_dirs=[d.replace(top[0], top[0].lower() if top[0] != top[0].lower() else top[0] + "x") for d in dirs])
        b.est_steps = 3 * len(dirs)


@register
class FilesDeleteMatching(FilesFamily):
    name = "files_delete_matching"
    skills = ["file-management", "delete", "selection"]
    clauses = [
        "delete every file in {root} whose name contains \"{tag}\" (moving them to the Trash is fine)",
        "remove all the {tag} files from {root}",
        "clean out {root}: get rid of the files with \"{tag}\" in their name and keep the rest",
        "trash all files named like *{tag}* in {root}",
    ]

    def build(self, p, b):
        root, files = self.make_dir(b, ["txt", "pdf", "docx", "jpg"], b.rng.randint(5, 8))
        tag = b.rng.choice(["old", "copy", "backup", "tmp"])
        extra = {}
        for pth in b.rng.sample(list(files), b.rng.randint(2, 3)):
            base = os.path.basename(pth)
            stem, ext = base.rsplit(".", 1)
            extra[f"{root}/{stem}_{tag}.{ext}"] = files[pth] + b"x"
        allf = dict(files, **extra)
        self.setup(b, root, allf)
        b.say(root=root, tag=tag)
        self.finish(b, root, dict(files), allf)
        one = dict(files)
        k0 = list(extra)[0]
        one[k0] = extra[k0]
        self.perturb_files(b, "one_missed", allf, one)
        over = {k: v for k, v in files.items() if k != list(files)[0]}
        self.perturb_files(b, "deleted_too_much", allf, over)
        b.est_steps = 3 + len(extra)


@register
class FilesCopyBackup(FilesFamily):
    name = "files_copy_backup"
    skills = ["file-management", "copy"]
    clauses = [
        "copy {names} into a new folder {root}/{sub}, keeping the originals where they are",
        "make backup copies of {names} in the subfolder {sub} of {root}",
        "duplicate {names} into {root}/{sub} (create it; do not move the originals)",
        "create {sub} inside {root} and copy {names} there",
    ]

    def build(self, p, b):
        root, files = self.make_dir(b, ["txt", "docx", "pdf", "csv"], b.rng.randint(4, 7))
        pick = b.rng.sample(list(files), b.rng.randint(2, 3))
        sub = b.rng.choice(["backup", "Backup", "copies", "safe", "archive"])
        self.setup(b, root, files)
        b.say(root=root, sub=sub, names=join_and([os.path.basename(x) for x in pick]))
        end = dict(files)
        for x in pick:
            end[f"{root}/{sub}/{os.path.basename(x)}"] = files[x]
        self.finish(b, root, end, files, extra_dirs=[f"{root}/{sub}"])
        moved = {k: v for k, v in end.items() if k not in pick}
        self.perturb_files(b, "moved_not_copied", files, moved, extra_dirs=[f"{root}/{sub}"])
        short = {k: v for k, v in end.items() if k != f"{root}/{sub}/{os.path.basename(pick[-1])}"}
        self.perturb_files(b, "one_missing", files, short, extra_dirs=[f"{root}/{sub}"])
        b.est_steps = 5 + len(pick)


@register
class FilesSortByType(FilesFamily):
    name = "files_sort_by_type"
    skills = ["file-management", "move", "multi-step"]
    clauses = [
        "sort the files in {root} into subfolders by type: {mapping}",
        "organise {root}: {mapping}",
        "create subfolders in {root} and move files by kind — {mapping}",
        "tidy up {root} so that {mapping}",
    ]

    def build(self, p, b):
        groups = b.rng.sample([("Images", ["jpg", "png"]), ("Documents", ["pdf", "docx", "txt"]), ("Audio", ["wav"]),
                               ("Data", ["csv"])], 2)
        exts = [e for _, es in groups for e in es]
        root, files = self.make_dir(b, exts, b.rng.randint(5, 9))
        self.setup(b, root, files)
        mapping = join_and([f"{'/'.join('.' + e for e in es)} files go into {g}" for g, es in groups])
        b.say(root=root, mapping=mapping)
        end = {}
        for pth, d in files.items():
            e = pth.rsplit(".", 1)[1]
            g = next(g for g, es in groups if e in es)
            end[f"{root}/{g}/{os.path.basename(pth)}"] = d
        dirs = [f"{root}/{g}" for g, _ in groups]
        self.finish(b, root, end, files, extra_dirs=dirs)
        swapped = {}
        for pth, d in files.items():
            e = pth.rsplit(".", 1)[1]
            g = next(g for g, es in groups if e not in es)
            swapped[f"{root}/{g}/{os.path.basename(pth)}"] = d
        self.perturb_files(b, "swapped_groups", files, swapped, extra_dirs=dirs)
        half = {k: v for k, v in end.items()}
        first = next(iter(files))
        e = first.rsplit(".", 1)[1]
        g = next(g for g, es in groups if e in es)
        half.pop(f"{root}/{g}/{os.path.basename(first)}")
        half[first] = files[first]
        self.perturb_files(b, "one_unsorted", files, half, extra_dirs=dirs)
        b.est_steps = 6 + len(files)


@register
class FilesZipFolder(FilesFamily):
    name = "files_zip_folder"
    skills = ["file-management", "compression"]
    ext_metrics = True
    clauses = [
        "compress the folder {folder} into a zip archive {out}",
        "create {out} containing the contents of {folder}",
        "make a .zip of {folder} saved as {out}",
        "archive {folder} as a zip file named {name} next to it",
    ]

    def build(self, p, b):
        root, files = self.make_dir(b, ["txt", "csv", "pdf"], b.rng.randint(3, 5))
        sub = b.rng.choice(["report", "submission", "photos", "handout", "release"])
        moved = {f"{root}/{sub}/{os.path.basename(k)}": v for k, v in files.items()}
        self.setup(b, root, moved)
        folder = f"{root}/{sub}"
        out = f"{root}/{sub}.zip"
        b.say(folder=folder, out=out, name=f"{sub}.zip")
        import io
        import zipfile

        def mkzip(items):
            bio = io.BytesIO()
            with zipfile.ZipFile(bio, "w") as z:
                for k, v in items.items():
                    z.writestr(f"{sub}/{os.path.basename(k)}", v)
            return bio.getvalue()
        b.oracle(out, mkzip(moved))
        b.evaluator = {"func": "cua22_zip_names", "result": vm_file(out),
                       "expected": rule({"names": [os.path.basename(k) for k in moved]})}
        vm_oracle_upload(b)
        b.perturb("missing_file", {out: mkzip(dict(list(moved.items())[:-1]))})
        b.perturb("not_a_zip", {out: b"PK-not-really"})
        b.est_steps = 5
