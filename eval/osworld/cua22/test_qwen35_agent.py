"""Offline tests for mm_agents/qwen35 (Qwen35Agent over OSWorld's QwenAgent)."""
from __future__ import annotations

import base64
import copy
import json
import os
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(__file__))
from fixtures import Args, FakeClient, FakeEnv, make_png, vllm_completion  # noqa: E402

from mm_agents.holo.trace import ImageStore, png_data_url, sha256_bytes  # noqa: E402
from mm_agents.qwen.images import process_image  # noqa: E402
from mm_agents.qwen35.agent import Qwen35Agent  # noqa: E402
import lib_run_single_cua22 as lrs  # noqa: E402


def xml_call(action, **params):
    body = f"<parameter=action>\n{action}\n</parameter>\n"
    for k, v in params.items():
        body += f"<parameter={k}>\n{json.dumps(v) if not isinstance(v, str) else v}\n</parameter>\n"
    return f"<tool_call>\n<function=computer_use>\n{body}</function>\n</tool_call>"


def qresp(action_line, call, reasoning="Looking at the screen.\n", **kw):
    # Qwen35Agent sends no `tools`, so vLLM leaves the XML in content; only reasoning is split off.
    return vllm_completion(content=f"Action: {action_line}\n{call}", reasoning=reasoning, finish_reason="stop",
                           model="qwen3.5-4b", **kw)


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.cwd = os.getcwd()
        os.chdir(self.tmp)  # QwenAgent dumps debug messages into ./draft/

    def tearDown(self):
        os.chdir(self.cwd)
        shutil.rmtree(self.tmp)

    def agent(self, script, **kw):
        client = FakeClient(script)
        a = Qwen35Agent(model="qwen3.5-4b", client=client, api_retries=2, temperature=0.6, top_p=0.95,
                        max_tokens=16384, **kw)
        self.store = ImageStore(self.tmp)
        a.reset(None, result_dir=self.tmp, image_store=self.store)
        return a, client


class TestQwen35(Base):
    def test_request_shape_and_history(self):
        n = 5
        script = [qresp(f"click {i}", xml_call("left_click", coordinate=[500, 500]), reasoning=f"SECRET-{i}\n")
                  for i in range(n)]
        a, client = self.agent(script)
        for i in range(n):
            png = make_png(i)
            self.store.register(png, f"step_{i}.png")
            rec, codes = a.predict("Open the file.", {"screenshot": png})
            self.assertEqual(codes, ["pyautogui.click(960, 540)"])  # 500/999*1920, Qwen's own scaling
        for k, req in enumerate(client.requests):
            self.assertNotIn("tools", req)
            self.assertEqual(req["extra_body"], {"chat_template_kwargs": {"enable_thinking": True}, "top_k": 20})
            self.assertEqual((req["temperature"], req["top_p"], req["max_tokens"]), (0.6, 0.95, 16384))
            msgs = req["messages"]
            self.assertEqual(msgs[0]["role"], "system")
            self.assertIn("computer_use", msgs[0]["content"][0]["text"])
            self.assertEqual([m["role"] for m in msgs[1:]], ["user", "assistant"] * k + ["user"])
            dump = json.dumps(msgs)
            self.assertNotIn("SECRET-", dump)  # reasoning dropped from history
            for m in msgs:
                if m["role"] == "assistant":
                    self.assertTrue(m["content"][0]["text"].startswith("<think>\n\n</think>\n\nAction: click"))

    def test_keep_reasoning_option(self):
        a, client = self.agent([qresp("c", xml_call("left_click", coordinate=[1, 1]), reasoning="KEEPME\n"),
                                qresp("c", xml_call("left_click", coordinate=[1, 1]))], history_reasoning="keep")
        a.predict("t", {"screenshot": make_png(0)})
        a.predict("t", {"screenshot": make_png(1)})
        asst = client.requests[1]["messages"][2]
        self.assertTrue(asst["content"][0]["text"].startswith("<think>\nKEEPME\n</think>\n\nAction: c"))

    def test_thinking_off_and_no_top_k(self):
        a, client = self.agent([qresp("c", xml_call("left_click", coordinate=[1, 1]))], enable_thinking=False,
                               top_k=None, presence_penalty=1.5)
        a.predict("t", {"screenshot": make_png(0)})
        req = client.requests[0]
        self.assertEqual(req["extra_body"], {"chat_template_kwargs": {"enable_thinking": False}})
        self.assertEqual(req["presence_penalty"], 1.5)

    def test_terminate_paths(self):
        for status, want in (("success", "DONE"), ("failure", "FAIL")):
            a, _ = self.agent([qresp("finish", xml_call("terminate", status=status))])
            rec, codes = a.predict("t", {"screenshot": make_png(0)})
            self.assertEqual(codes, [want])
            self.assertEqual(rec["terminal"], want)

    def test_unparseable_and_infeasible_text(self):
        a, _ = self.agent([vllm_completion(content="I am not sure.", reasoning="r", finish_reason="stop"),
                           vllm_completion(content="This task is infeasible.", reasoning="r", finish_reason="stop"),
                           vllm_completion(content=None, reasoning="cut off", finish_reason="length")])
        self.assertEqual(a.predict("t", {"screenshot": make_png(0)})[1], ["WAIT"])
        self.assertEqual(a.predict("t", {"screenshot": make_png(1)})[1], ["FAIL"])
        self.assertEqual(a.predict("t", {"screenshot": make_png(2)})[1], [])

    def test_final_step_policy(self):
        a, _ = self.agent([qresp("c", xml_call("left_click", coordinate=[1, 1]))])
        rec, codes = a.predict("t", {"screenshot": make_png(0)}, is_last_step=True)
        self.assertEqual(codes, ["FAIL"])
        self.assertEqual(rec["final_step_override"]["replaced_actions"], ["pyautogui.click(1, 1)"])
        a, _ = self.agent([qresp("c", xml_call("left_click", coordinate=[1, 1]))], final_step_policy="none")
        self.assertEqual(a.predict("t", {"screenshot": make_png(0)}, is_last_step=True)[1], ["pyautogui.click(1, 1)"])

    def test_actions(self):
        cases = [
            (xml_call("type", text="hi\nthere"), ['pyautogui.typewrite("hi")', 'pyautogui.press("enter")',
                                                  'pyautogui.typewrite("there")']),
            (xml_call("key", keys=["ctrl", "s"]), ['pyautogui.hotkey("ctrl", "s")']),
            (xml_call("scroll", pixels=-5), ["pyautogui.scroll(-5)"]),
            (xml_call("double_click", coordinate=[999, 999]), ["pyautogui.doubleClick(1920, 1080)"]),
            (xml_call("right_click", coordinate=[0, 0]), ["pyautogui.rightClick(0, 0)"]),
            (xml_call("wait", time=2), ["WAIT"]),
        ]
        for call, want in cases:
            with self.subTest(call=call):
                a, _ = self.agent([qresp("x", call)])
                self.assertEqual(a.predict("t", {"screenshot": make_png(0)})[1], want)

    def test_log_replays_exact_request(self):
        a, client = self.agent([qresp("c", xml_call("left_click", coordinate=[1, 1])) for _ in range(3)])
        for i in range(3):
            png = make_png(i)
            fname = f"step_{i}.png"
            with open(os.path.join(self.tmp, fname), "wb") as f:
                f.write(png)
            self.store.register(png, fname)
            a.predict("t", {"screenshot": png})
        with open(os.path.join(self.tmp, "agent_steps.jsonl")) as f:
            recs = [json.loads(l) for l in f]
        with open(os.path.join(self.tmp, "agent_request_static.json")) as f:
            static = json.load(f)
        self.assertEqual(static["sampling"]["extra_body"]["chat_template_kwargs"], {"enable_thinking": True})
        for rec, sent in zip(recs, client.requests):
            call = rec["attempts"][0]
            rebuilt = copy.deepcopy(call["request_messages"])
            for m in rebuilt:
                for i, c in enumerate(m["content"] if isinstance(m["content"], list) else []):
                    if c.get("type") == "image_ref":
                        with open(os.path.join(self.tmp, c["file"]), "rb") as f:
                            raw = f.read()
                        if "transform" in c:  # deterministic resize of the raw screenshot
                            data = base64.b64decode(process_image(raw))
                        else:
                            data = raw
                        self.assertEqual(sha256_bytes(data), c["sha256"])
                        m["content"][i] = {"type": "image_url", "image_url": {"url": png_data_url(data)}}
            self.assertEqual(rebuilt, sent["messages"])
            self.assertEqual(call["reasoning"], "Looking at the screen.\n")
            self.assertEqual(call["usage"]["prompt_tokens"], 9000)
        self.assertEqual(sorted(f for f in os.listdir(self.tmp) if f.endswith(".png")),
                         ["step_0.png", "step_1.png", "step_2.png"])

    def test_run_loop_end_to_end(self):
        a, client = self.agent([qresp("c", xml_call("left_click", coordinate=[1, 1])),
                                qresp("done", xml_call("terminate", status="success"))])
        env = FakeEnv(feasible=True)
        rdir = os.path.join(self.tmp, "res")
        os.makedirs(rdir)
        scores = []
        res = lrs.run_single_example_cua22(a, env, {"id": "q1"}, 10, "Do it.", Args(), rdir, scores,
                                           sleep_fn=lambda s: None)
        self.assertEqual(res, 1)
        self.assertEqual(env.action_history, ["pyautogui.click(1, 1)", "DONE"])
        with open(os.path.join(rdir, "summary.json")) as f:
            s = json.load(f)
        self.assertEqual((s["agent"], s["terminal"], s["model_calls"]), ("Qwen35Agent", "DONE", 2))


if __name__ == "__main__":
    unittest.main()
