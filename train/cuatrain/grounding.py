"""Single-step grounding tasks, click parsing and rewards for GRPO."""
from __future__ import annotations

import json
import random
import re
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont

from . import holo_format as H

GROUNDING_SYSTEM = ("You are Holo, a computer-use agent designed by H Company. You see a screenshot of a 1920x1080 "
                    "desktop. Coordinates are integers in [0, 1000] relative to the screenshot. Perform the user's "
                    "instruction with exactly one tool call.")


def click_tool() -> Dict[str, Any]:
    _, T = H.holo_modules()
    return [t for t in T.build_tools() if t["function"]["name"] == "click_desktop"][0]


def grounding_sample(image, instruction: str) -> Dict[str, Any]:
    """Holo-format request: system, user instruction, observation with the screenshot."""
    P, _ = H.holo_modules()
    return {"tools": [click_tool()],
            "messages": [{"role": "system", "content": GROUNDING_SYSTEM},
                         {"role": "user", "content": instruction},
                         {"role": "user", "content": [{"type": "text", "text": P.OBS_OPEN},
                                                      {"type": "image", "image": image},
                                                      {"type": "text", "text": P.OBS_CLOSE}]}]}


_COLORS = {"red": (220, 30, 30), "green": (20, 160, 60), "blue": (30, 70, 220), "orange": (240, 140, 0),
           "purple": (140, 40, 180)}
_WORDS = ["GO", "OK", "SAVE", "NEXT", "SEND", "EXIT", "HELP", "MENU"]


def synthetic_task(screen_path: str, rng: random.Random, n_buttons: int = 4) -> Dict[str, Any]:
    """Paint n small labelled coloured buttons onto a real screenshot and ask for one of them; box in [0,1000]
    coords (x0,y0,x1,y1). Stand-in for the grounding-data agent's (screenshot, instruction, bbox) records."""
    im = Image.open(screen_path).convert("RGB")
    W, Hh = im.size
    d = ImageDraw.Draw(im)
    try:
        font = ImageFont.load_default(size=14)
    except TypeError:
        font = ImageFont.load_default()
    combos = rng.sample([(c, w) for c in _COLORS for w in _WORDS], n_buttons)
    boxes = []
    for cname, word in combos:
        w, h = rng.randint(44, 80), rng.randint(20, 30)
        x0, y0 = rng.randint(0, W - w), rng.randint(0, Hh - h)
        d.rectangle([x0, y0, x0 + w, y0 + h], fill=_COLORS[cname], outline=(0, 0, 0), width=1)
        d.text((x0 + 5, y0 + h // 2 - 8), word, fill=(255, 255, 255), font=font)
        boxes.append([x0 / W * 1000, y0 / Hh * 1000, (x0 + w) / W * 1000, (y0 + h) / Hh * 1000])
    i = rng.randrange(n_buttons)
    cname, word = combos[i]
    return {"image": im, "instruction": f"Click the {cname} button labelled \"{word}\".", "box": boxes[i]}


_X = re.compile(r"<parameter=x>\s*(-?\d+(?:\.\d+)?)\s*</parameter>")
_Y = re.compile(r"<parameter=y>\s*(-?\d+(?:\.\d+)?)\s*</parameter>")
_FN = re.compile(r"<function=([^>\s]+)>")


def parse_click(text: str) -> Optional[Tuple[float, float]]:
    f = _FN.search(text)
    if not f or f.group(1) != "click_desktop":
        return None
    x, y = _X.search(text), _Y.search(text)
    if not x or not y:
        return None
    return float(x.group(1)), float(y.group(1))


def click_reward(text: str, box: List[float], shaping: float = 0.0) -> Tuple[float, Dict[str, Any]]:
    """1 if the click lands in the box, else 0 (+ optional distance shaping in [0, shaping]); -0.0 if unparsable."""
    pt = parse_click(text)
    if pt is None:
        return 0.0, {"parsed": False}
    x, y = pt
    hit = box[0] <= x <= box[2] and box[1] <= y <= box[3]
    r = 1.0 if hit else 0.0
    if not hit and shaping > 0:
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        dist = ((x - cx) ** 2 + (y - cy) ** 2) ** 0.5
        r = shaping * max(0.0, 1 - dist / 500)
    return r, {"parsed": True, "hit": hit, "xy": pt}
