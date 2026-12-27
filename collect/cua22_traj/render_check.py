"""Optional check: render SFT samples with a model's chat_template.jinja (jinja2 only, no torch/transformers)
and confirm the structural promises of the converter:

  1. prompt = render(messages[:-1], add_generation_prompt=True) is a prefix of render(messages)
     -> the target turn continues exactly where the generation prompt stops;
  2. no history turn carries non-empty reasoning (every closed <think> block in the prompt is empty);
  3. the number of <|image_pad|> in the prompt equals meta.n_images_in_prompt;
  4. the rendered target ends with <|im_end|>.

Templates: tests/fixtures/chat_templates/{holo4-27b,qwen3.5-4b}.jinja (copies from the HF cache).
The samples must use image_url/image chunks and --arguments-format dict (the templates iterate `arguments|items`).
"""
from __future__ import annotations

import copy
import json
import re
from typing import Any, Dict, List, Optional

from .sft import arguments_to_dict


def _env():
    import jinja2
    import jinja2.exceptions
    import jinja2.sandbox

    def raise_exception(msg):
        raise jinja2.exceptions.TemplateError(msg)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    env = jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                                       extensions=["jinja2.ext.loopcontrols"])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    return env


def load_template(path: str):
    with open(path, encoding="utf-8") as f:
        return _env().from_string(f.read())


def render(template, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]],
           add_generation_prompt: bool, **kwargs) -> str:
    return template.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt, **kwargs)


_THINK = re.compile(r"<think>\n(.*?)\n?</think>", re.DOTALL)


def check_sample(template, sample: Dict[str, Any]) -> List[str]:
    problems: List[str] = []
    msgs = copy.deepcopy(sample["messages"])
    arguments_to_dict(msgs)
    tools = copy.deepcopy(sample.get("tools"))
    kw = dict(sample.get("chat_template_kwargs") or {})
    try:
        prompt = render(template, msgs[:-1], tools, True, **kw)
        full = render(template, msgs, tools, False, **kw)
    except Exception as e:  # e.g. a history/target tool call with non-JSON arguments
        return [f"template render failed: {type(e).__name__}: {e}"]
    if not full.startswith(prompt):
        n = next((i for i, (a, b) in enumerate(zip(prompt, full)) if a != b), min(len(prompt), len(full)))
        problems.append(f"prompt is not a prefix of the full render (diverges at char {n}: "
                        f"{prompt[max(0, n - 30):n + 30]!r} vs {full[max(0, n - 30):n + 30]!r})")
    for blk in _THINK.findall(prompt):
        if blk.strip():
            problems.append("non-empty <think> block in the prompt (reasoning leaked into history)")
            break
    n_pad = prompt.count("<|image_pad|>")
    want = (sample.get("meta") or {}).get("n_images_in_prompt")
    if want is not None and n_pad != want:
        problems.append(f"{n_pad} <|image_pad|> in prompt, meta says {want}")
    tail = full.rsplit("<|im_start|>assistant\n", 1)[-1]
    if tail.count("<think>") != 1 or tail.count("</think>") != 1:
        problems.append(f"target turn has {tail.count('<think>')} <think> / {tail.count('</think>')} </think> "
                        "(expected exactly one block: this template does not split think tags out of content; "
                        "use reasoning_content)")
    if not full.rstrip("\n").endswith("<|im_end|>"):
        problems.append("rendered target does not end with <|im_end|>")
    return problems
