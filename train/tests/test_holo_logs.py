"""Round trip: the real HoloAgent (OSWorld/mm_agents/holo, used read-only) writes agent_steps.jsonl with a mocked
model client; our converter turns it into samples; the encoder masks exactly the assistant turns.
  python tests/test_holo_logs.py   (CPU only, needs the Holo-3.1-0.8B processor in the HF cache)"""
import json, os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cuatrain import holo_format as H
from cuatrain import encode as E


class _Completions:
    def __init__(self):
        self.n = 0

    def create(self, **kw):
        self.n += 1
        args = json.dumps({"element": f"button {self.n}", "x": 100 + self.n, "y": 200})
        return {"choices": [{"finish_reason": "tool_calls", "message": {
            "content": f"I will click button {self.n}.", "reasoning": f"Reasoning for step {self.n}.",
            "tool_calls": [{"id": f"call{self.n}", "type": "function",
                            "function": {"name": "click_desktop", "arguments": args}}]}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1}}


class _Client:
    def __init__(self):
        self.chat = type("C", (), {"completions": _Completions()})()


def main():
    H.holo_modules()
    from holo.agent import HoloAgent  # type: ignore
    screens = H.find_screens(8)
    d = tempfile.mkdtemp(prefix="holo_log_test_")
    ag = HoloAgent(client=_Client(), date="Tuesday, December 01, 2026")
    ag.reset(result_dir=d)
    for i in range(5):
        ag.predict("Open the settings.", {"screenshot": open(screens[i], "rb").read()})
    samples = list(H.samples_from_result_dir(d))
    assert len(samples) == 5, len(samples)
    s = samples[-1]
    roles = [m["role"] for m in s["messages"]]
    n_img = sum(1 for m in s["messages"] if isinstance(m["content"], list) for c in m["content"] if c["type"] == "image")
    assert n_img == 3, n_img  # last 3 screenshots kept, older evicted
    from transformers import AutoProcessor
    from cuatrain import modeling as M
    enc = E.Encoder(AutoProcessor.from_pretrained(M.resolve_model_path("Hcompany/Holo-3.1-0.8B")))
    b = enc.encode(s, loss_on="last")
    txt = E.debug_render_mask(enc.tok, b["input_ids"], b["labels"], max_chars=10**6)
    trained = txt[txt.index("[["):]
    assert "Reasoning for step 5." in trained and "<parameter=x>\n105\n</parameter>" in trained, trained[:500]
    assert "Reasoning for step 4." not in txt  # past reasoning dropped by the template
    b_all = enc.encode(s, loss_on="all")
    print("ok: roles", roles[:6], "...", "seq", b["input_ids"].shape[1], "loss tokens last/all",
          b["n_loss_tokens"], b_all["n_loss_tokens"], "images", n_img)
    import shutil; shutil.rmtree(d)


if __name__ == "__main__":
    main()
