"""Render samples with the real chat templates (copied from the HF cache) and check the structural promises."""
import os
import unittest

from tests.traj.common import HOLO_RUN, QWEN_RUN, TEMPLATES, TmpCase

import cua22_traj as T
from cua22_traj import Stats, iter_sft_holo, iter_sft_qwen35
from cua22_traj.store import Store

try:
    import jinja2  # noqa: F401
    from cua22_traj import render_check as R
except ImportError:  # pragma: no cover
    R = None


@unittest.skipIf(R is None, "jinja2 not installed")
class TestTemplates(TmpCase):
    def setUp(self):
        super().setUp()
        self.sd = os.path.join(self.tmp, "s")
        T.ingest(HOLO_RUN, self.sd, source="x", split="train")
        T.ingest(QWEN_RUN, self.sd, source="x", split="train")
        self.recs = list(Store(self.sd).iter_records())
        self.holo4 = R.load_template(os.path.join(TEMPLATES, "holo4-27b.jinja"))
        self.qwen = R.load_template(os.path.join(TEMPLATES, "qwen3.5-4b.jinja"))

    def problems(self, tpl, samples):
        bad = [(s["sample_id"], R.check_sample(tpl, s)) for s in samples]
        return [b for b in bad if b[1]]

    def test_holo_samples_render_with_both_templates(self):
        for kw in ({}, {"keep_reasoning": True}):
            samples = list(iter_sft_holo(self.recs, arguments_format="dict", **kw))
            self.assertGreater(len(samples), 20)
            self.assertEqual(self.problems(self.holo4, samples), [], kw)
            self.assertEqual(self.problems(self.qwen, samples), [], kw)  # Holo-3.1 / Qwen3.5 template

    def test_think_tags_is_only_valid_for_templates_that_split_content(self):
        samples = list(iter_sft_holo(self.recs, arguments_format="dict", keep_reasoning=True,
                                     reasoning_format="think_tags"))
        self.assertEqual(self.problems(self.qwen, samples), [])
        bad = self.problems(self.holo4, samples)
        self.assertEqual(len(bad), len(samples))  # Holo4's template would wrap the think block a second time
        self.assertIn("exactly one block", bad[0][1][0])

    def test_rendered_prompt_shape(self):
        s = next(s for s in iter_sft_holo(self.recs, arguments_format="dict", keep_reasoning=True)
                 if s["sample_id"].endswith("t-done-0001#4"))
        import copy
        msgs = copy.deepcopy(s["messages"])
        text = R.render(self.holo4, msgs[:-1], s["tools"], True, **s["chat_template_kwargs"])
        self.assertTrue(text.startswith("<|im_start|>system\nReasoning effort is set to xhigh."))
        self.assertTrue(text.endswith("<|im_start|>assistant\n<think>\n"))
        self.assertEqual(text.count("<|image_pad|>"), 3)
        self.assertIn("[screenshot evicted]", text)
        self.assertIn("<tool_response>", text)
        full = R.render(self.holo4, msgs, s["tools"], False, **s["chat_template_kwargs"])
        self.assertIn("SECRET-REASONING-4", full[len(text):])
        self.assertNotIn("SECRET-REASONING", text)

    def test_qwen_samples_render(self):
        for kw in ({}, {"keep_reasoning": True}, {"keep_reasoning": True, "reasoning_format": "think_tags"}):
            samples = list(iter_sft_qwen35(self.recs, **kw))
            self.assertGreater(len(samples), 3)
            self.assertEqual(self.problems(self.qwen, samples), [], kw)

    def test_leaked_reasoning_in_history_is_flagged(self):
        s = next(s for s in iter_sft_holo(self.recs, arguments_format="dict")
                 if s["sample_id"].endswith("t-done-0001#4"))
        for m in s["messages"][:-1]:
            if m["role"] == "assistant":
                m["reasoning_content"] = "LEAKED"
                break
        pr = R.check_sample(self.holo4, s)
        self.assertTrue(any("reasoning leaked" in p for p in pr))
