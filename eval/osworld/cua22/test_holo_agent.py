"""Offline tests for mm_agents/holo (HoloAgent) and lib_run_single_cua22 with the Holo agent.

Run:  python -m unittest discover -s tests/cua22 -t .     (from the OSWorld dir)
No GPU, no VM, no network: the model is a FakeClient returning vLLM-shaped completions.
"""
from __future__ import annotations

import base64
import copy
import io
import json
import os
import shutil
import sys
import tempfile
import types
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(__file__))
from fixtures import Args, FakeClient, FakeEnv, make_png, vllm_completion  # noqa: E402

import openai  # noqa: E402
from PIL import Image  # noqa: E402

from mm_agents.holo import prompts as P  # noqa: E402
from mm_agents.holo import tools as T  # noqa: E402
from mm_agents.holo.agent import HoloAgent, parse_qwen3_coder_text  # noqa: E402
from mm_agents.holo.trace import ImageStore, png_data_url, sha256_bytes  # noqa: E402
import lib_run_single_cua22 as lrs  # noqa: E402

W, H = 1920, 1080


def click(x=100, y=200, el="OK button"):
    return ("click_desktop", {"element": el, "x": x, "y": y, "button": "left"})


def answer(text):
    return ("answer", {"content": text})


def resp(*calls, content="Doing the next thing.", reasoning="Thinking about the screen.\n", **kw):
    return vllm_completion(content=content, reasoning=reasoning, tool_calls=calls, **kw)


def make_agent(script, tmp=None, **kw):
    client = FakeClient(script)
    kw.setdefault("date", "2026-12-01")
    agent = HoloAgent(client=client, api_retries=3, **kw)
    store = ImageStore(tmp)
    agent.reset(None, result_dir=tmp, image_store=store)
    return agent, client, store


def read_text(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def obs(i):
    return {"screenshot": make_png(i)}


def images_in(messages):
    out = []
    for m in messages:
        if isinstance(m.get("content"), list):
            for c in m["content"]:
                if c.get("type") == "image_url":
                    out.append(base64.b64decode(c["image_url"]["url"].split(",", 1)[1]))
    return out


# ------------------------------------------------------------------ stub pyautogui


class Recorder:
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)

        def f(*a, **k):
            self.calls.append((name, a, k))
        return f


def run_code(code):
    """Exec a generated action the way DesktopEnv's python controller would
    (`import pyautogui; import time; ...`), against recording stubs."""
    pg, tm, sp = Recorder(), Recorder(), Recorder()
    fake_sp = types.ModuleType("subprocess")
    fake_sp.run = lambda *a, **k: sp.calls.append(("run", a, k))
    compile(code, "<action>", "exec")
    with mock.patch.dict(sys.modules, {"subprocess": fake_sp}):
        exec(code, {"pyautogui": pg, "time": tm})
    return pg.calls, tm.calls, sp.calls


# ================================================================== message construction


class TestMessages(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_six_steps_structure_trim_and_dropped_reasoning(self):
        n = 6
        script = [resp(click(10 * i, 20 * i), reasoning=f"SECRET-REASONING-{i}\n") for i in range(n)]
        agent, client, store = make_agent(script, self.tmp)
        shots = []
        for i in range(n):
            png = make_png(i)
            shots.append(png)
            store.register(png, f"step_{i}.png")
            rec, actions = agent.predict("Open the settings.", {"screenshot": png})
            self.assertEqual(len(actions), 1)
            self.assertTrue(actions[0].startswith("pyautogui.click("))

        self.assertEqual(len(client.requests), n)
        for k, req in enumerate(client.requests):
            # request kwargs: H's documented loop
            self.assertEqual(req["tool_choice"], "required")
            self.assertEqual(req["temperature"], 0.8)
            self.assertEqual(req["extra_body"]["chat_template_kwargs"], {"enable_thinking": True})
            self.assertEqual(req["model"], "holo4-27b")
            self.assertEqual([t["function"]["name"] for t in req["tools"]][-1], "answer")
            self.assertNotIn("shell", [t["function"]["name"] for t in req["tools"]])
            msgs = req["messages"]
            # [system, user(task), (obs, assistant, tool) * k, obs]
            self.assertEqual(msgs[0]["role"], "system")
            self.assertEqual(msgs[1], {"role": "user", "content": "Open the settings."})
            self.assertEqual(len(msgs), 2 + 3 * k + 1)
            for j in range(k):
                o, a, t = msgs[2 + 3 * j: 5 + 3 * j]
                self.assertEqual(o["role"], "user")
                self.assertEqual(o["content"][0], {"type": "text", "text": "<observation>\n"})
                self.assertEqual(o["content"][2], {"type": "text", "text": "\n</observation>"})
                self.assertEqual(a["role"], "assistant")
                self.assertEqual(set(a), {"role", "content", "tool_calls"})  # no reasoning key
                self.assertEqual(a["content"], "Doing the next thing.")
                self.assertEqual(t, {"role": "tool", "tool_call_id": a["tool_calls"][0]["id"], "content": ""})
            self.assertNotIn("SECRET-REASONING", json.dumps(msgs))
            last = msgs[-1]
            self.assertEqual(last["content"][1]["type"], "image_url")
            # only the last 3 screenshots, in order, and they are the right ones
            imgs = images_in(msgs)
            self.assertEqual(imgs, shots[max(0, k - 2): k + 1])
            evicted = [c for m in msgs if isinstance(m.get("content"), list) for c in m["content"]
                       if c.get("text") == "[screenshot evicted]"]
            self.assertEqual(len(evicted), max(0, k + 1 - 3))

        # the tool-call ids are the server's, and the arguments string is passed back verbatim
        a0 = client.requests[1]["messages"][3]
        self.assertRegex(a0["tool_calls"][0]["id"], r"^chatcmpl-tool-[0-9a-f]{16}$")
        self.assertEqual(json.loads(a0["tool_calls"][0]["function"]["arguments"])["x"], 0)

    def test_trim_helper_matches_h_docs(self):
        msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "task"}]
        for i in range(5):
            msgs.append(P.observation_message(png_data_url(make_png(i, (8, 8)))))
        self.assertEqual(P.trim_to_last_n_images(msgs, 3), 2)
        self.assertEqual(P.trim_to_last_n_images(msgs, 3), 0)  # idempotent
        self.assertEqual(len(images_in(msgs)), 3)
        self.assertEqual(msgs[2]["content"][1], {"type": "text", "text": "[screenshot evicted]"})

    def test_hysteresis_image_eviction_preserves_prefix_cache(self):
        n = 9
        script = [resp(click(10 * i, 20 * i)) for i in range(n)]
        agent, client, _ = make_agent(script, self.tmp, max_images=3, max_images_high=5, max_tokens=2048)
        evicted_counts = []
        img_counts = []
        for i in range(n):
            rec, _ = agent.predict("Open the settings.", obs(i))
            evicted_counts.append(rec["images_evicted_this_step"])
            img_counts.append(len(images_in(client.requests[i]["messages"])))
        # Steps 0..4: 1,2,3,4,5 live images (0 evictions)
        # Step 5 (6th image > 5): evict 3 oldest -> 3 live images
        # Steps 6..7: 4,5 live images (0 evictions)
        # Step 8 (6th image > 5): evict 3 oldest -> 3 live images
        self.assertEqual(img_counts, [1, 2, 3, 4, 5, 3, 4, 5, 3])
        self.assertEqual(evicted_counts, [0, 0, 0, 0, 0, 3, 0, 0, 3])
        self.assertEqual(client.requests[0]["max_tokens"], 2048)
        self.assertEqual(agent.config()["max_images_high"], 5)
        # Prefix immutability on non-eviction steps (e.g. step 4 extends step 3 verbatim; step 7 extends step 6 verbatim)
        for prev_i, next_i in ((2, 3), (3, 4), (5, 6), (6, 7)):
            prev_msgs = client.requests[prev_i]["messages"]
            next_msgs = client.requests[next_i]["messages"]
            self.assertEqual(next_msgs[:len(prev_msgs)], prev_msgs)

        with self.assertRaises(ValueError):
            HoloAgent(max_images=4, max_images_high=3)

    def test_replay_from_log_is_exact(self):
        """agent_steps.jsonl + the PNGs in the result dir rebuild every request byte for byte."""
        n = 5
        script = [resp(click(500, 500)) for _ in range(n - 1)] + [resp(answer("Done."))]
        agent, client, store = make_agent(script, self.tmp)
        for i in range(n):
            png = make_png(i)
            fname = f"step_{i}_x.png"
            open(os.path.join(self.tmp, fname), "wb").write(png)
            store.register(png, fname)
            agent.predict("task", {"screenshot": png})
        static = json.load(open(os.path.join(self.tmp, "agent_request_static.json")))
        recs = [json.loads(l) for l in open(os.path.join(self.tmp, "agent_steps.jsonl"))]
        self.assertEqual(len(recs), n)
        for rec, sent in zip(recs, client.requests):
            att = rec["attempts"][0]
            rebuilt = copy.deepcopy(att["request_messages"])
            for m in rebuilt:
                if isinstance(m.get("content"), list):
                    for i, c in enumerate(m["content"]):
                        if c.get("type") == "image_ref":
                            data = open(os.path.join(self.tmp, c["file"]), "rb").read()
                            self.assertEqual(sha256_bytes(data), c["sha256"])
                            m["content"][i] = {"type": "image_url", "image_url": {"url": png_data_url(data)}}
            self.assertEqual(rebuilt, sent["messages"])
            self.assertEqual(static["tools"], sent["tools"])
            self.assertEqual(static["tool_choice"], sent["tool_choice"])
            self.assertEqual({k: v for k, v in rec["request"].items() if k not in ("model", "tool_choice", "tools_ref")},
                             {k: v for k, v in sent.items() if k not in ("model", "messages", "tools", "tool_choice")})
            # raw response incl. reasoning and usage
            self.assertEqual(att["response"]["choices"][0]["message"]["reasoning"], "Thinking about the screen.\n")
            self.assertEqual(rec["reasoning"], "Thinking about the screen.\n")
            self.assertEqual(rec["usage"]["prompt_tokens"], 9000)
            self.assertEqual(rec["usage"]["completion_tokens"], 120)
        self.assertEqual(recs[-1]["terminal"], "DONE")
        self.assertEqual(static["system_prompt"], client.requests[0]["messages"][0]["content"])
        # no extra image copies: every ref pointed at a runner-saved step_*.png
        self.assertEqual(sorted(f for f in os.listdir(self.tmp) if f.endswith(".png")),
                         [f"step_{i}_x.png" for i in range(n)])

    def test_system_prompt_variants(self):
        for variant in ("holo_gui", "minimal"):
            sp = P.build_system_prompt(variant, width=W, height=H, password="password", max_steps=50,
                                       enable_zoom=True, enable_plan=True, budget_alert=False, date="2026-12-01")
            self.assertIn("Holo", sp)
            self.assertNotIn("shell", sp.lower().replace("shell-like", ""))
            self.assertNotIn("osworld-public-evaluation", sp)
        sp = P.build_system_prompt("holo_gui", width=W, height=H, password="password", max_steps=50,
                                   enable_zoom=False, enable_plan=False, budget_alert=True, date="2026-12-01")
        self.assertIn("50", sp)
        self.assertNotIn("zoom_desktop", sp)
        self.assertNotIn("update_plan", sp)


# ================================================================== parsing


class TestParsing(unittest.TestCase):
    def test_malformed_json_arguments_give_error_and_skip_rest(self):
        bad = ("click_desktop", '{"element": "x", "x": 10, "y":')
        agent, client, _ = make_agent([resp(bad, click(1, 2)), resp(click(3, 4))])
        rec, actions = agent.predict("t", obs(0))
        self.assertEqual(actions, [])
        self.assertEqual([e["status"] for e in rec["executed"]], ["error", "skipped"])
        tool_msgs = [m for m in agent.messages if m["role"] == "tool"]
        self.assertEqual(len(tool_msgs), 2)
        self.assertTrue(tool_msgs[0]["content"].startswith('<error tool="click_desktop">\nOrigin: tool\nError: Arguments are not valid JSON'))
        self.assertIn("Origin: harness", tool_msgs[1]["content"])
        # next step still works and the error is visible to the model
        rec, actions = agent.predict("t", obs(1))
        self.assertEqual(len(actions), 1)
        self.assertIn("<error tool=", json.dumps(client.requests[1]["messages"]))

    def test_unknown_tool_and_bad_args(self):
        cases = [("shell", {"command": "ls"}), ("click_desktop", {"element": "a", "y": 3}),
                 ("hotkey_desktop", {"keys": ["ctrl", "hyperkey"]}), ("scroll_desktop", {"x": 1, "y": 1, "direction": "diag", "scroll_size": 3}),
                 ("click_desktop", {"x": True, "y": 3}), ("click_desktop", '["not", "an", "object"]'),
                 ("answer", {"text": "no content key"}), ("zoom_desktop", {"x": 1, "y": 1, "zoom_factor": 0.5}),
                 ("update_plan", {"goals": []})]
        for name, args in cases:
            with self.subTest(name=name, args=args):
                agent, _, _ = make_agent([resp((name, args))])
                rec, actions = agent.predict("t", obs(0))
                self.assertEqual(actions, [])
                self.assertEqual(rec["executed"][0]["status"], "error")
                self.assertIn(f'<error tool="{name}">', agent.messages[-1]["content"])
                self.assertIsNone(rec["terminal"])

    def test_no_tool_call_length_cutoff_keeps_looping(self):
        trunc = vllm_completion(content=None, reasoning="I am still thinking about", finish_reason="length",
                                completion_tokens=8192)
        agent, client, _ = make_agent([trunc, resp(click())])
        rec, actions = agent.predict("t", obs(0))
        self.assertEqual(actions, [])
        self.assertEqual(rec["finish_reason"], "length")
        self.assertIsNone(rec["terminal"])
        self.assertFalse(agent.done)
        self.assertEqual(agent.messages[-1], {"role": "assistant", "content": ""})
        rec, actions = agent.predict("t", obs(1))
        self.assertEqual(len(actions), 1)
        # history: obs, assistant(""), obs -> the model sees its empty turn and a new observation
        roles = [m["role"] for m in client.requests[1]["messages"]]
        self.assertEqual(roles, ["system", "user", "user", "assistant", "user"])

    def test_malformed_retries_resample(self):
        trunc = vllm_completion(content="hmm", reasoning="r", finish_reason="stop")
        agent, client, _ = make_agent([trunc, resp(click(5, 5))], malformed_retries=1)
        rec, actions = agent.predict("t", obs(0))
        self.assertEqual(len(actions), 1)
        self.assertEqual(len(rec["attempts"]), 2)
        self.assertEqual(len(client.requests), 2)
        self.assertEqual(client.requests[0]["messages"], client.requests[1]["messages"])
        # the discarded sample does not enter history
        self.assertEqual([m["role"] for m in agent.messages].count("assistant"), 1)

    def test_transport_errors_are_retried_not_steps(self):
        import httpx
        req = httpx.Request("POST", "http://x/v1/chat/completions")
        err = openai.APIConnectionError(request=req)
        agent, client, _ = make_agent([err, err, resp(click())])
        with mock.patch("mm_agents.holo.agent.time.sleep") as sl:
            rec, actions = agent.predict("t", obs(0))
        self.assertEqual(sl.call_count, 2)
        self.assertEqual(rec["attempts"][0]["api_attempts"], 3)
        self.assertEqual(len(actions), 1)
        agent, client, _ = make_agent([err, err, err])
        with mock.patch("mm_agents.holo.agent.time.sleep"):
            with self.assertRaises(RuntimeError):
                agent.predict("t", obs(0))

    def test_reasoning_left_in_content_is_split(self):
        r = vllm_completion(content="<think>\nZQX-hidden\n</think>\n\nClick OK.", reasoning=None,
                            tool_calls=[click(1, 1)])
        agent, _, _ = make_agent([r])
        rec, _ = agent.predict("t", obs(0))
        self.assertEqual(rec["reasoning"], "ZQX-hidden")
        self.assertEqual(rec["content"], "Click OK.")
        self.assertNotIn("ZQX-hidden", json.dumps(agent.messages))

    def test_qwen3_coder_xml_fallback(self):
        text = ("I will click.\n<tool_call>\n<function=click_desktop>\n<parameter=element>\nOK button\n</parameter>\n"
                "<parameter=x>\n932\n</parameter>\n<parameter=y>\n880\n</parameter>\n</function>\n</tool_call>\n"
                "<tool_call>\n<function=answer>\n<parameter=content>\n42\n</parameter>\n</function>\n</tool_call>")
        content, calls = parse_qwen3_coder_text(text, T.build_tools())
        self.assertEqual(content, "I will click.")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"element": "OK button", "x": 932, "y": 880})
        self.assertEqual(json.loads(calls[1]["function"]["arguments"]), {"content": "42"})  # string schema stays str
        r = vllm_completion(content=text, reasoning="r", finish_reason="stop")
        agent, _, _ = make_agent([r])
        rec, actions = agent.predict("t", obs(0))
        self.assertEqual(actions[0], "pyautogui.click(1789, 950, button=\"left\")")
        self.assertEqual(actions[1], "DONE")
        self.assertIn("fallback", rec["parse_notes"][0])

    def test_sdk_object_and_dict_responses(self):
        from fixtures import as_sdk
        r = resp(click(500, 500))
        for item in (r, as_sdk(copy.deepcopy(r))):
            agent, _, _ = make_agent([item])
            _, actions = agent.predict("t", obs(0))
            self.assertEqual(actions, ['pyautogui.click(960, 540, button="left")'])

    def test_multiple_calls_in_one_step(self):
        agent, _, _ = make_agent([resp(("update_plan", {"goals": [{"title": "Open app", "status": "running"}]}),
                                       click(500, 500), ("write_desktop", {"content": "hi", "press_enter": True}))])
        rec, actions = agent.predict("t", obs(0))
        self.assertEqual(len(actions), 2)
        tool_msgs = [m for m in agent.messages if m["role"] == "tool"]
        self.assertEqual(tool_msgs[0]["content"], "1. Open app [running]")
        self.assertEqual([m["content"] for m in tool_msgs[1:]], ["", ""])


# ================================================================== coordinates


class TestCoordinates(unittest.TestCase):
    def test_h_doc_example(self):
        # H docs: 932/1000 * 1440 = 1342, 880/1000 * 900 = 792
        self.assertEqual(T.to_pixels(932, 880, 1440, 900), (1342, 792))

    def test_osworld_screen(self):
        self.assertEqual(T.to_pixels(0, 0, W, H), (0, 0))
        self.assertEqual(T.to_pixels(500, 500, W, H), (960, 540))
        self.assertEqual(T.to_pixels(1000, 1000, W, H), (1919, 1079))
        self.assertEqual(T.to_pixels(999, 999, W, H), (1918, 1078))
        self.assertEqual(T.to_pixels(1200, -5, W, H), (1919, 0))
        self.assertEqual(T.to_pixels("250", 750.4, W, H), (480, 810))
        with self.assertRaises(T.ToolError):
            T.to_pixels(True, 1, W, H)
        with self.assertRaises(T.ToolError):
            T.to_pixels("left", 1, W, H)

    def test_scaling_uses_screenshot_size(self):
        agent, _, _ = make_agent([resp(click(500, 250))])
        _, actions = agent.predict("t", {"screenshot": make_png(0, (1280, 720))})
        self.assertEqual(actions, ['pyautogui.click(640, 180, button="left")'])


# ================================================================== action mapping


class TestActionMapping(unittest.TestCase):
    def m(self, name, args):
        return T.action_to_pyautogui(name, args, W, H)

    def test_every_gui_tool_is_mapped_and_runs(self):
        cases = {
            "click_desktop": ({"element": "e", "x": 500, "y": 500, "button": "right"},
                              [("click", (960, 540), {"button": "right"})], []),
            "double_click_desktop": ({"element": "e", "x": 100, "y": 100},
                                     [("doubleClick", (192, 108), {})], []),
            "write_at_desktop": ({"element": "e", "x": 500, "y": 500, "content": "abc", "overwrite": True,
                                  "press_enter": True},
                                 [("click", (960, 540), {}), ("hotkey", ("ctrl", "a"), {}), ("press", ("backspace",), {}),
                                  ("write", ("abc",), {"interval": 0.01}), ("press", ("enter",), {})],
                                 [("sleep", (0.3,), {})]),
            "write_desktop": ({"content": "a\tb\nc", "press_enter": False},
                              [("write", ("a",), {"interval": 0.01}), ("press", ("tab",), {}),
                               ("write", ("b",), {"interval": 0.01}), ("press", ("enter",), {}),
                               ("write", ("c",), {"interval": 0.01})], []),
            "scroll_desktop": ({"element": "e", "x": 500, "y": 500, "direction": "down", "scroll_size": 5},
                               [("moveTo", (960, 540), {}), ("scroll", (-5,), {})], []),
            "move_to_desktop": ({"element": "e", "x": 10, "y": 990}, [("moveTo", (19, 1069), {})], []),
            "drag_to_desktop": ({"element": "e", "x": 1000, "y": 0},
                                [("mouseDown", (), {"button": "left"}), ("moveTo", (1919, 0), {"duration": 0.5}),
                                 ("mouseUp", (), {"button": "left"})], []),
            "drag_and_drop": ({"description": "d", "x1": 0, "y1": 0, "x2": 500, "y2": 500, "hold_keys": ["shift"]},
                              [("keyDown", ("shift",), {}), ("moveTo", (0, 0), {}), ("mouseDown", (), {"button": "left"}),
                               ("moveTo", (960, 540), {"duration": 0.5}), ("mouseUp", (), {"button": "left"}),
                               ("keyUp", ("shift",), {})], []),
            "key_down_desktop": ({"key": "Control"}, [("keyDown", ("ctrl",), {})], []),
            "key_up_desktop": ({"key": "ctrl"}, [("keyUp", ("ctrl",), {})], []),
            "hotkey_desktop": ({"keys": ["ctrl", "S"]}, [("hotkey", ("ctrl", "s"), {})], []),
            "hold_and_tap_key_desktop": ({"hold_keys": ["alt"], "tap_keys": ["tab", "tab"]},
                                         [("keyDown", ("alt",), {}), ("press", ("tab",), {}), ("press", ("tab",), {}),
                                          ("keyUp", ("alt",), {})], []),
            "mouse_down_desktop": ({"button": "left"}, [("mouseDown", (), {"button": "left"})], []),
            "mouse_up_desktop": ({}, [("mouseUp", (), {"button": "left"})], []),
            "wait_desktop": ({"seconds": 2}, [], [("sleep", (2.0,), {})]),
        }
        self.assertEqual(set(cases), T.GUI_TOOLS)
        schema_names = {t["function"]["name"] for t in T.build_tools()}
        self.assertEqual(schema_names, T.GUI_TOOLS | T.HARNESS_TOOLS)
        for name, (args, want_pg, want_time) in cases.items():
            with self.subTest(name):
                code = self.m(name, args)
                pg, tm, sp = run_code(code)
                self.assertEqual(pg, want_pg)
                self.assertEqual(tm, want_time)
                self.assertEqual(sp, [])

    def test_schemas_require_what_the_mapper_requires(self):
        for t in T.build_tools():
            fn = t["function"]
            self.assertEqual(fn["parameters"]["type"], "object")
            for r in fn["parameters"]["required"]:
                self.assertIn(r, fn["parameters"]["properties"])
            if fn["name"] in T.GUI_TOOLS and fn["parameters"]["required"]:
                with self.assertRaises(T.ToolError):
                    self.m(fn["name"], {})

    def test_scroll_directions(self):
        base = {"element": "e", "x": 0, "y": 0, "scroll_size": 3}
        self.assertTrue(self.m("scroll_desktop", {**base, "direction": "up"}).endswith("pyautogui.scroll(3)"))
        self.assertTrue(self.m("scroll_desktop", {**base, "direction": "left"}).endswith("pyautogui.hscroll(-3)"))
        self.assertTrue(self.m("scroll_desktop", {**base, "direction": "right"}).endswith("pyautogui.hscroll(3)"))

    def test_hotkey_repeat_and_aliases(self):
        self.assertEqual(self.m("hotkey_desktop", {"keys": ["Down"], "repeat_count": 3}), "\n".join(["pyautogui.press(\"down\")"] * 3))
        self.assertEqual(self.m("hotkey_desktop", {"keys": "ctrl+minus"}), 'pyautogui.hotkey("ctrl", "-")')
        self.assertEqual(self.m("hotkey_desktop", {"keys": ["super"]}), 'pyautogui.press("winleft")')
        self.assertEqual(self.m("hotkey_desktop", {"keys": ["ctrl", "shift", "grave"]}), 'pyautogui.hotkey("ctrl", "shift", "`")')
        self.assertEqual(self.m("hotkey_desktop", {"keys": ["Page_Down"]}), 'pyautogui.press("pagedown")')
        self.assertEqual(self.m("hotkey_desktop", {"keys": ["+"]}), 'pyautogui.press("+")')
        for bad in ({"keys": []}, {"keys": ["a"] * 6}, {"keys": ["a"], "repeat_count": 0},
                    {"keys": ["a"], "repeat_count": 51}):
            with self.assertRaises(T.ToolError):
                self.m("hotkey_desktop", bad)

    def test_text_typing_escapes_and_unicode(self):
        code = self.m("write_desktop", {"content": 'He said "hi" \\ \'ok\' café ✓\n'})
        pg, tm, sp = run_code(code)
        self.assertEqual(pg[0], ("write", ('He said "hi" \\ \'ok\' caf',), {"interval": 0.01}))
        self.assertEqual(sp[0][1][0], ["xdotool", "type", "--delay", "20", "--", "é"])
        self.assertEqual(pg[1], ("write", (" ",), {"interval": 0.01}))
        self.assertEqual(sp[1][1][0][-1], "✓")
        self.assertEqual(pg[-1], ("press", ("enter",), {}))
        # the controller runs commands through `python -c`: the code must survive as one argv string
        self.assertNotIn("\x00", code)

    def test_wait_is_capped(self):
        self.assertEqual(self.m("wait_desktop", {"seconds": 600}), "time.sleep(60.0)")
        with self.assertRaises(T.ToolError):
            self.m("wait_desktop", {"seconds": -1})

    def test_zoom_returns_image_in_tool_message_and_counts_for_trim(self):
        tmp = tempfile.mkdtemp()
        try:
            script = [resp(("zoom_desktop", {"x": 500, "y": 500, "zoom_factor": 2})), resp(click()), resp(click())]
            agent, client, store = make_agent(script, tmp)
            rec, actions = agent.predict("t", obs(0))
            self.assertEqual(actions, [])
            self.assertEqual(rec["executed"][0]["zoom_box"], [480, 270, 1440, 810])
            tm = agent.messages[-1]
            self.assertEqual(tm["role"], "tool")
            self.assertEqual(tm["content"][1]["type"], "image_url")
            zoom = Image.open(io.BytesIO(base64.b64decode(tm["content"][1]["image_url"]["url"].split(",")[1])))
            self.assertEqual(zoom.size, (W, H))
            self.assertTrue(os.path.exists(os.path.join(tmp, rec["executed"][0]["tool_result"][1]["file"])))
            agent.predict("t", obs(1))
            agent.predict("t", obs(2))
            # 3 observations + 1 zoom image = 4 images -> the oldest (obs 0) is evicted
            imgs = images_in(client.requests[2]["messages"])
            self.assertEqual(len(imgs), 3)
            self.assertEqual(imgs[-1], make_png(2))
        finally:
            shutil.rmtree(tmp)


# ================================================================== terminal paths


class TestTerminal(unittest.TestCase):
    def test_answer_rules(self):
        self.assertEqual(T.answer_to_terminal("The file is saved."), "DONE")
        self.assertEqual(T.answer_to_terminal("No such setting exists.\n[TASK=INFEASIBLE]\n"), "FAIL")
        self.assertEqual(T.answer_to_terminal("[TASK=INFEASIBLE] maybe\nbut done"), "DONE")
        self.assertEqual(T.answer_to_terminal("[TASK=INFEASIBLE] maybe\nbut done", "h_marker_anywhere"), "FAIL")
        self.assertEqual(T.answer_to_terminal("x\n[TASK=INFEASIBLE]", "never"), "DONE")
        self.assertEqual(T.answer_to_terminal({"a": 1}), "DONE")

    def test_answer_done_and_fail_paths(self):
        for text, want in (("All set.", "DONE"), ("Cannot be done.\n[TASK=INFEASIBLE]", "FAIL")):
            agent, _, _ = make_agent([resp(click(), answer(text))])
            rec, actions = agent.predict("t", obs(0))
            self.assertEqual(actions[-1], want)
            self.assertEqual(rec["terminal"], want)
            self.assertTrue(agent.done)

    def test_calls_after_answer_are_not_run(self):
        agent, _, _ = make_agent([resp(answer("ok"), click())])
        rec, actions = agent.predict("t", obs(0))
        self.assertEqual(actions, ["DONE"])
        self.assertEqual(rec["executed"][1]["status"], "not_run_after_answer")

    def test_final_step_policies(self):
        # evocua_fail (default): non-answer on the last step -> FAIL, step actions dropped
        agent, client, _ = make_agent([resp(click())])
        rec, actions = agent.predict("t", obs(0), is_last_step=True)
        self.assertEqual(actions, ["FAIL"])
        self.assertEqual(rec["final_step_override"]["replaced_actions"], ['pyautogui.click(192, 216, button="left")'])
        self.assertNotIn("system_alert", json.dumps(client.requests[0]["messages"]))
        # a real answer on the last step is kept
        agent, _, _ = make_agent([resp(answer("fine"))])
        self.assertEqual(agent.predict("t", obs(0), is_last_step=True)[1], ["DONE"])
        # alert_then_fail: the alert is sent, then FAIL if still no answer
        agent, client, _ = make_agent([resp(click())], final_step_policy="alert_then_fail")
        rec, actions = agent.predict("t", obs(0), is_last_step=True)
        self.assertEqual(actions, ["FAIL"])
        self.assertTrue(rec["budget_alert_sent"])
        self.assertEqual(client.requests[0]["messages"][-1], {"role": "user", "content": P.ALERT_TEXT})
        # alert_only: alert, but the action runs
        agent, _, _ = make_agent([resp(click())], final_step_policy="alert_only")
        self.assertTrue(agent.predict("t", obs(0), is_last_step=True)[1][0].startswith("pyautogui.click"))
        # none: no alert, no override
        agent, client, _ = make_agent([resp(click())], final_step_policy="none")
        rec, actions = agent.predict("t", obs(0), is_last_step=True)
        self.assertIsNone(rec["final_step_override"])
        self.assertNotIn("system_alert", json.dumps(client.requests[0]["messages"]))

    def test_sampling_options(self):
        agent, client, _ = make_agent([resp(click())], reasoning_effort="medium", top_k=None, temperature=0.6)
        agent.predict("t", obs(0))
        req = client.requests[0]
        self.assertEqual(req["extra_body"], {"chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "medium"}})
        self.assertEqual(req["temperature"], 0.6)
        self.assertEqual(req["top_p"], 0.95)
        self.assertEqual(req["max_tokens"], 8192)


# ================================================================== run loop end to end


class TestRunLoop(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def run_task(self, script, env, max_steps=5, example=None, **kw):
        agent, client, _ = make_agent(script, **kw)
        scores = []
        sleeps = []
        example = example or {"id": "task-1", "evaluator": {"func": "compare_text_file"}}
        res = lrs.run_single_example_cua22(agent, env, example, max_steps, "Do the thing.", Args(),
                                           self.tmp, scores, sleep_fn=sleeps.append)
        return res, scores, client, sleeps

    def test_done_path(self):
        env = FakeEnv(feasible=True)
        res, scores, client, sleeps = self.run_task([resp(click()), resp(answer("finished"))], env)
        self.assertEqual(res, 1)
        self.assertEqual(scores, [1])
        self.assertEqual(env.action_history, ['pyautogui.click(192, 216, button="left")', "DONE"])
        self.assertEqual(sleeps, [0, 0])  # settle_after_reset, settle_before_eval (Args sets 0)
        files = os.listdir(self.tmp)
        for f in ("result.txt", "traj.jsonl", "agent_steps.jsonl", "agent_request_static.json", "summary.json", "runtime.log"):
            self.assertIn(f, files)
        summ = json.load(open(os.path.join(self.tmp, "summary.json")))
        self.assertEqual((summ["steps"], summ["terminal"], summ["model_calls"], summ["prompt_tokens"]), (2, "DONE", 2, 18000))
        traj = [json.loads(l) for l in open(os.path.join(self.tmp, "traj.jsonl"))]
        self.assertEqual([t["action"] for t in traj], [env.action_history[0], "DONE"])
        for t in traj:
            self.assertTrue(os.path.exists(os.path.join(self.tmp, t["screenshot_file"])))
        # the step-2 request's latest image is the screenshot saved after step 1's action
        recs = [json.loads(l) for l in open(os.path.join(self.tmp, "agent_steps.jsonl"))]
        last_img = [c for c in recs[1]["attempts"][0]["request_messages"][-1]["content"] if c["type"] == "image_ref"][0]
        self.assertEqual(last_img["file"], traj[0]["screenshot_file"])
        first_img = [c for c in recs[0]["attempts"][0]["request_messages"][-1]["content"] if c["type"] == "image_ref"][0]
        self.assertTrue(first_img["file"].startswith("step_0_initial_"))

    def test_infeasible_fail_path(self):
        env = FakeEnv(feasible=False)
        res, *_ = self.run_task([resp(answer("There is no such option.\n[TASK=INFEASIBLE]"))], env,
                                example={"id": "inf", "evaluator": {"func": "infeasible"}})
        self.assertEqual(res, 1)
        self.assertEqual(env.action_history, ["FAIL"])
        self.assertTrue(json.load(open(os.path.join(self.tmp, "summary.json")))["infeasible_task"])

    def test_fail_on_feasible_scores_zero(self):
        env = FakeEnv(feasible=True)
        res, *_ = self.run_task([resp(answer("Impossible.\n[TASK=INFEASIBLE]"))], env)
        self.assertEqual(res, 0)

    def test_step_limit_forces_fail_like_evocua(self):
        env = FakeEnv(feasible=False)
        res, scores, client, _ = self.run_task([resp(click(i, i)) for i in range(3)], env, max_steps=3)
        self.assertEqual(len(client.requests), 3)
        self.assertEqual(env.action_history[-1], "FAIL")
        self.assertEqual(len(env.action_history), 3)
        self.assertEqual(res, 1)  # the same free infeasible credit EvoCUA gets
        env = FakeEnv(feasible=False)
        res, *_ = self.run_task([resp(click(i, i)) for i in range(3)], env, max_steps=3, final_step_policy="none")
        self.assertEqual(res, 0)
        self.assertNotIn("FAIL", env.action_history)

    def test_no_action_step_takes_fresh_screenshot(self):
        env = FakeEnv()
        trunc = vllm_completion(content=None, reasoning="...", finish_reason="length")
        res, scores, client, _ = self.run_task([trunc, resp(answer("ok"))], env)
        self.assertEqual(res, 1)
        self.assertTrue(any(f.startswith("step_1_noaction_") for f in os.listdir(self.tmp)))
        traj = [json.loads(l) for l in open(os.path.join(self.tmp, "traj.jsonl"))]
        self.assertIsNone(traj[0]["action"])
        self.assertEqual(len(client.requests), 2)


if __name__ == "__main__":
    unittest.main()
