"""Chat sample -> model inputs with an assistant-only loss mask.

The chat template renders text with one <|image_pad|> per image; the processor expands each to the
image's merged-patch count. The loss mask is computed on the final token ids by scanning for
`<|im_start|>assistant\\n ... <|im_end|>` spans, so it is exact for whatever the template produced:
every token of the assistant turn (think block, content, <tool_call> XML) plus the closing <|im_end|>
is trained; system, user, observation, image and <tool_response> tokens are not.
"""
from __future__ import annotations

import base64
import io
from typing import Any, Dict, List, Optional

import torch
from PIL import Image

IGNORE = -100


def load_image(src: Any) -> Image.Image:
    if isinstance(src, Image.Image):
        return src.convert("RGB")
    if isinstance(src, str) and src.startswith("data:"):
        return Image.open(io.BytesIO(base64.b64decode(src.split(",", 1)[1]))).convert("RGB")
    return Image.open(src).convert("RGB")


def collect_images(messages: List[Dict[str, Any]]) -> List[Image.Image]:
    """Images in template order (the template walks messages and parts in order)."""
    imgs = []
    for m in messages:
        if isinstance(m.get("content"), list):
            for c in m["content"]:
                if c.get("type") == "image":
                    imgs.append(load_image(c["image"]))
    return imgs


class Encoder:
    def __init__(self, processor, max_pixels: Optional[int] = None, min_pixels: Optional[int] = None):
        self.proc = processor
        self.tok = processor.tokenizer
        self.im_start = self.tok.convert_tokens_to_ids("<|im_start|>")
        self.im_end = self.tok.convert_tokens_to_ids("<|im_end|>")
        self.asst_hdr = self.tok.encode("assistant\n", add_special_tokens=False)
        self.img_kw = {}
        if max_pixels:
            self.img_kw["max_pixels"] = max_pixels
        if min_pixels:
            self.img_kw["min_pixels"] = min_pixels

    def render(self, sample: Dict[str, Any], add_generation_prompt: bool = False, enable_thinking: bool = True) -> str:
        # the sample's chat_template_kwargs (cua22_traj) win; on the Qwen3.5/Holo-3.1 student template only
        # enable_thinking matters (it has no reasoning_effort / preserve_thinking switches)
        kw = {"enable_thinking": enable_thinking, **(sample.get("chat_template_kwargs") or {})}
        return self.tok.apply_chat_template(sample["messages"], tools=sample.get("tools"), tokenize=False,
                                            add_generation_prompt=add_generation_prompt, **kw)

    def assistant_spans(self, ids: List[int]) -> List[tuple]:
        """[(start, end)) token spans of assistant turn bodies, end includes <|im_end|>."""
        spans, n, h = [], len(ids), len(self.asst_hdr)
        i = 0
        while i < n:
            if ids[i] == self.im_start and ids[i + 1:i + 1 + h] == self.asst_hdr:
                s = i + 1 + h
                e = s
                while e < n and ids[e] != self.im_end:
                    e += 1
                spans.append((s, min(e + 1, n)))
                i = e
            i += 1
        return spans

    def token_weights(self, ids: List[int], spans: List[tuple], reasoning_weight: float) -> torch.Tensor:
        """Per-token loss weights over the trained spans (P2 SFT-v1): action tokens 1.0, reasoning tokens
        `reasoning_weight`. Action = every token from <tool_call> to </tool_call> inclusive (tool name, arguments,
        including the `answer` text and its [TASK=INFEASIBLE] marker) plus the closing <|im_end|>. Reasoning =
        everything else in the assistant turn: the <think> block with its tags and any free message text."""
        w = torch.zeros(len(ids), dtype=torch.float32)
        tc_open = self.tok.convert_tokens_to_ids("<tool_call>")
        tc_close = self.tok.convert_tokens_to_ids("</tool_call>")
        for s, e in spans:
            inside = False
            for i in range(s, e):
                t = ids[i]
                if t == tc_open:
                    inside = True
                if inside or t == self.im_end:
                    w[i] = 1.0
                else:
                    w[i] = reasoning_weight
                if t == tc_close:
                    inside = False
        return w

    def encode(self, sample: Dict[str, Any], loss_on: str = "last", images: Optional[List[Image.Image]] = None,
               reasoning_weight: Optional[float] = None) -> Dict[str, torch.Tensor]:
        """loss_on: 'last' (target turn only; right for per-step samples), 'all' (every assistant turn),
        'none' (prompt only, e.g. for generation).
        reasoning_weight: None (default) = no per-token weights; a float adds out["loss_weights"] [1, T]
        (1.0 action tokens, reasoning_weight on reasoning tokens, 0 elsewhere; see token_weights)."""
        text = self.render(sample)
        if images is None:
            images = collect_images(sample["messages"])
        enc = self.proc(text=[text], images=images or None, return_tensors="pt", **({"images_kwargs": self.img_kw} if self.img_kw else {}))
        ids = enc["input_ids"][0]
        labels = torch.full_like(ids, IGNORE)
        spans = self.assistant_spans(ids.tolist())
        if loss_on == "last":
            spans = spans[-1:]
        elif loss_on == "none":
            spans = []
        for s, e in spans:
            labels[s:e] = ids[s:e]
        out = {k: v for k, v in enc.items()}
        out["labels"] = labels[None]
        if reasoning_weight is not None:
            w = self.token_weights(ids.tolist(), spans, reasoning_weight)
            out["loss_weights"] = w[None]
            out["n_action_tokens"] = int((w == 1.0).sum())
        out["n_loss_tokens"] = int((labels != IGNORE).sum())
        out["n_image_tokens"] = int((ids == self.tok.convert_tokens_to_ids("<|image_pad|>")).sum())
        return out

    def encode_prompt(self, sample: Dict[str, Any], enable_thinking: bool = True,
                      images: Optional[List[Image.Image]] = None) -> Dict[str, torch.Tensor]:
        """Generation prompt (messages without target), as vLLM would build it."""
        text = self.render(sample, add_generation_prompt=True, enable_thinking=enable_thinking)
        if images is None:
            images = collect_images(sample["messages"])
        return dict(self.proc(text=[text], images=images or None, return_tensors="pt",
                              **({"images_kwargs": self.img_kw} if self.img_kw else {})))


def debug_render_mask(tok, input_ids: torch.Tensor, labels: torch.Tensor, max_chars: int = 3000) -> str:
    """Visualise the mask: trained text wrapped in [[ ]] (image pads collapsed)."""
    ids, lab = input_ids[0].tolist(), labels[0].tolist()
    pad = tok.convert_tokens_to_ids("<|image_pad|>")
    out, cur, cur_on, npad = [], [], None, 0
    for t, l in zip(ids, lab):
        if t == pad:
            npad += 1
            continue
        if npad:
            cur.append(f"<|image_pad|>x{npad}")
            npad = 0
        on = l != IGNORE
        if on != cur_on and cur:
            s = tok.decode([0]) if False else ""
            out.append(("[[" if cur_on else "") + "".join(cur) + ("]]" if cur_on else ""))
            cur = []
        cur_on = on
        cur.append(tok.decode([t]))
    if cur:
        out.append(("[[" if cur_on else "") + "".join(cur) + ("]]" if cur_on else ""))
    s = "".join(out)
    return s if len(s) <= max_chars else s[:max_chars // 2] + "\n...\n" + s[-max_chars // 2:]
