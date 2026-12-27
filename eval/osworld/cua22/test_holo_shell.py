"""Offline tests for the opt-in Holo shell tool (hybrid probe). No GPU, no VM, no network.

The VM is replaced by a mock controller (LocalExecute) that serves the /execute endpoint's contract
({"command": argv, "shell": false} -> {"output", "error", "returncode"}) by running argv with the local
bash, so the real VM-side scripts (launch, detach, timeout, tails, base64) are exercised end to end.
Run:  cd OSWorld && python -m pytest -q tests/cua22/test_holo_shell.py   (or python tests/cua22/test_holo_shell.py)
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

sys.path.insert(0, os.path.dirname(__file__))
from fixtures import Args, FakeClient, FakeEnv, make_png, vllm_completion  # noqa: E402

from mm_agents.holo import prompts as P  # noqa: E402
from mm_agents.holo import shell as S  # noqa: E402
from mm_agents.holo.agent import HoloAgent, parse_qwen3_coder_text  # noqa: E402
from mm_agents.holo.hybrid_agent import HoloShellAgent  # noqa: E402
from mm_agents.holo.tools import ToolError, build_tools  # noqa: E402
from mm_agents.holo.trace import ImageStore  # noqa: E402
import lib_run_single_cua22 as lrs  # noqa: E402


class LocalExecute:
    """Mock VM controller: /execute served by the local bash (argv, no shell), with /execute's 120 s cap."""

    def __init__(self, events=None, fail_with=None):
        self.calls = []
        self.events = events
        self.fail_with = fail_with

    def __call__(self, argv, timeout):
        self.calls.append({"argv0": argv[:3], "http_timeout": timeout})
        if self.fail_with is not None:
            raise self.fail_with
        if self.events is not None and "HOLO_SHELL_STARTED" in argv[2]:
            self.events.append("shell")
        r = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=120)
        return {"status": "success", "output": r.stdout, "error": r.stderr, "returncode": r.returncode}


class Tmp(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.cwd = os.path.join(self.tmp, "home")
        os.makedirs(self.cwd)
        self.base = os.path.join(self.tmp, "vmtmp")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def executor(self, post=None, **kw):
        return S.ShellExecutor(post or LocalExecute(), cwd=self.cwd, base_dir=self.base, **kw)


# ================================================================== schema and prompt


class TestSchema(unittest.TestCase):
    def test_shell_tool_schema(self):
        t = S.shell_tool(120)
        self.assertEqual(t["type"], "function")
        f = t["function"]
        self.assertEqual(f["name"], "shell")
        self.assertEqual(f["parameters"]["required"], ["command"])
        self.assertEqual(f["parameters"]["properties"]["command"]["type"], "string")
        self.assertEqual(f["parameters"]["properties"]["timeout_ms"]["type"], "integer")
        self.assertIn("120000", f["parameters"]["properties"]["timeout_ms"]["description"])
        json.dumps(t)

    def test_tool_list_is_base_plus_shell_before_answer(self):
        base = HoloAgent(client=object()).tools
        hyb = HoloShellAgent(client=object()).tools
        self.assertEqual([t for t in hyb if t["function"]["name"] != "shell"], base)
        names = [t["function"]["name"] for t in hyb]
        self.assertEqual(names[-2:], ["shell", "answer"])
        self.assertNotIn("shell", [t["function"]["name"] for t in build_tools()])
        off = HoloShellAgent(client=object(), enable_shell=False)
        self.assertEqual(off.tools, base)

    def test_hybrid_prompt(self):
        gui = P.build_system_prompt("holo_gui", date="2026-12-01")
        hyb = S.hybrid_system_prompt(gui, 120, 4000, allow_sudo=False)
        self.assertNotIn(S.ENV_GUI_SENTENCE, hyb)
        self.assertIn(S.ENV_HYBRID_SENTENCE, hyb)
        self.assertIn("## Shell", hyb)
        self.assertIn("## GUI vs shell", hyb)
        self.assertIn("killed after 120 seconds", hyb)
        self.assertIn("last 4000 characters", hyb)
        self.assertIn("`sudo`, `su` and `pkexec` are rejected", hyb)
        self.assertLess(hyb.index("## GUI vs shell"), hyb.index("# Principles"))
        self.assertGreater(hyb.index("## Shell"), hyb.index("## Browser"))
        # only additions: removing the new sections gives back the GUI prompt
        stripped = hyb.replace(S.ENV_HYBRID_SENTENCE, S.ENV_GUI_SENTENCE)
        sec = S.HYBRID_SECTIONS.format(timeout_s=120, max_chars=4000, sudo_bullet=S.SUDO_BULLET)
        self.assertEqual(stripped.replace("\n\n" + sec, ""), gui)
        self.assertNotIn("rejected", S.hybrid_system_prompt(gui, allow_sudo=True))
        with self.assertRaises(ValueError):
            S.hybrid_system_prompt(P.build_system_prompt("minimal", date="x"))
        with self.assertRaises(ValueError):
            HoloShellAgent(client=object(), system_prompt_variant="minimal")


# ================================================================== argument parsing


class TestArgs(unittest.TestCase):
    def p(self, **a):
        return S.parse_shell_args(a, 120.0, allow_sudo=False)

    def test_timeout_forms(self):
        self.assertEqual(self.p(command="ls")["timeout_s"], 120.0)
        self.assertEqual(self.p(command="ls", timeout_ms=30000)["timeout_s"], 30.0)
        self.assertEqual(self.p(command="ls", timeout_ms="30000")["timeout_s"], 30.0)   # string-typed number
        self.assertEqual(self.p(command="ls", timeout_ms=30000.0)["timeout_s"], 30.0)
        self.assertEqual(self.p(command="ls", timeout_ms=10 ** 9)["timeout_s"], 120.0)  # clamped to the max
        self.assertEqual(self.p(command="ls", timeout_ms=5)["timeout_s"], 1.0)          # floor 1 s
        self.assertEqual(self.p(command="ls", timeout_ms=None)["timeout_s"], 120.0)
        for bad in (True, "True", "soon", [1]):
            with self.assertRaises(ToolError):
                self.p(command="ls", timeout_ms=bad)

    def test_command_checks(self):
        with self.assertRaises(ToolError):
            S.parse_shell_args({}, 120)
        for bad in ("", "   \n", 42, None, {"a": 1}):
            with self.assertRaises(ToolError):
                self.p(command=bad)
        with self.assertRaises(ToolError):
            self.p(command="x" * (S.MAX_COMMAND_CHARS + 1))
        self.assertEqual(self.p(command=["cd /tmp", "ls"])["command"], "cd /tmp\nls")
        self.assertEqual(self.p(command="ls", wait_ms=0)["ignored"], ["wait_ms"])

    def test_sudo_rejected_in_command_position_only(self):
        for cmd in ("sudo apt-get install -y jq", "echo password | sudo -S ls /root", "cd /; su -c id",
                    "ls && sudo true", "pkexec bash", "x=$(sudo cat /etc/shadow)", "ls\n  sudo reboot",
                    "env sudo id", "(sudo id)"):
            with self.assertRaises(ToolError, msg=cmd):
                self.p(command=cmd)
        for cmd in ("grep sudo /etc/group", "echo pseudo", "visudo --help", "ls /usr/bin/sudo", "id -nG | grep -w sudo",
                    "cat ~/.sudo_as_admin_successful"):
            self.assertEqual(self.p(command=cmd)["command"], cmd)
        self.assertEqual(S.parse_shell_args({"command": "sudo id"}, 120, allow_sudo=True)["command"], "sudo id")


# ================================================================== executor (mock controller, real bash)


class TestExecutor(Tmp):
    def test_stdout_stderr_exit_code_cwd_display(self):
        r = self.executor().run('echo out; echo err >&2; pwd; echo "D=$DISPLAY"; exit 3', 10)
        self.assertEqual(r.state, "completed")
        self.assertEqual(r.exit_code, 3)
        self.assertEqual(r.stdout, f"out\n{self.cwd}\nD={os.environ.get('DISPLAY') or ':0'}\n")
        self.assertEqual(r.stderr, "err\n")
        self.assertFalse(r.stdout_truncated or r.stderr_truncated)
        self.assertTrue(os.path.isfile(os.path.join(r.log_dir, "out")))
        self.assertEqual(r.requests, 1)
        txt = S.format_result(r)
        self.assertTrue(txt.startswith(f"out\n{self.cwd}\n"))
        self.assertIn("[stderr]\nerr", txt)
        self.assertIn("[Execution receipt]\nexecution_id: sh-", txt)
        self.assertIn("state: completed", txt)
        self.assertIn("exit_code: 3", txt)
        self.assertIn("output_truncated: false", txt)

    def test_exact_transport_of_awkward_scripts(self):
        script = ("A='single \"double\" $HOME `x`'\nprintf '%s\\n' \"$A\"\ncat <<'EOF'\n</parameter> <tool_call> & | ;\nEOF\n"
                  "echo 'ünïcødé ✓ 日本'")
        r = self.executor().run(script, 10)
        self.assertEqual(r.exit_code, 0, r.stderr)
        self.assertEqual(r.stdout, 'single "double" $HOME `x`\n</parameter> <tool_call> & | ;\nünïcødé ✓ 日本\n')

    def test_no_output(self):
        r = self.executor().run("true", 10)
        self.assertIn("(no output)", S.format_result(r))

    def test_truncation_keeps_the_last_chars_of_each_stream(self):
        r = self.executor(max_chars=4000).run(
            "python3 -c \"import sys; print('A'*6000 + 'END'); sys.stderr.write('é'*5000 + 'TAIL')\"", 20)
        self.assertEqual(len(r.stdout), 4000)
        self.assertTrue(r.stdout.endswith("AEND\n"))
        self.assertTrue(r.stdout_truncated)
        self.assertEqual(r.stdout_bytes, 6004)
        self.assertEqual(len(r.stderr), 4000)
        self.assertTrue(r.stderr.endswith("éTAIL"))
        self.assertNotIn("�", r.stderr)  # a cut multi-byte char never reaches the model
        self.assertEqual(r.stderr_bytes, 2 * 5000 + 4)
        txt = S.format_result(r)
        self.assertIn("output_truncated: true", txt)
        self.assertIn(f"output_artifact_path: {r.log_dir}/out", txt)
        self.assertIn(f"output_artifact_path: {r.log_dir}/err", txt)
        with open(os.path.join(r.log_dir, "out")) as f:
            self.assertEqual(len(f.read()), 6004)
        # exactly at the limit: not truncated
        r2 = self.executor(max_chars=10).run("printf 0123456789", 10)
        self.assertEqual((r2.stdout, r2.stdout_truncated), ("0123456789", False))

    def test_timeout(self):
        t0 = time.time()
        r = self.executor().run("echo started; sleep 30; echo never", 1.5)
        self.assertLess(time.time() - t0, 12)
        self.assertEqual(r.state, "timed_out")
        self.assertEqual(r.exit_code, 124)
        self.assertEqual(r.stdout, "started\n")
        txt = S.format_result(r)
        self.assertIn("state: timed_out", txt)
        self.assertIn("the command was killed", txt)
        # a command that itself exits 124 quickly is not a timeout
        self.assertEqual(self.executor().run("exit 124", 10).state, "completed")

    def test_term_ignoring_command_is_killed_after_grace(self):
        r = self.executor().run("trap '' TERM; sleep 30", 1)
        self.assertEqual(r.state, "timed_out")
        self.assertEqual(r.exit_code, 137)

    def test_background_child_does_not_hang_and_survives(self):
        t0 = time.time()
        marker = os.path.join(self.cwd, "bg_alive")
        r = self.executor().run(f"(sleep 2; touch {marker}) & echo launched", 30)
        self.assertLess(time.time() - t0, 2.0)
        self.assertEqual(r.stdout, "launched\n")
        deadline = time.time() + 6
        while time.time() < deadline and not os.path.exists(marker):
            time.sleep(0.2)
        self.assertTrue(os.path.exists(marker))

    def test_empty_stdin(self):
        t0 = time.time()
        r = self.executor().run('read -r x; echo "rc=$?"', 20)
        self.assertEqual(r.stdout, "rc=1\n")
        self.assertLess(time.time() - t0, 5)

    def test_long_command_polls_with_bounded_requests(self):
        post = LocalExecute()
        r = self.executor(post=post, poll_wait_s=1).run("sleep 3; echo done", 20)
        self.assertEqual(r.stdout, "done\n")
        self.assertGreater(r.requests, 1)
        self.assertTrue(all(c["http_timeout"] <= 1 + S.HTTP_SLACK_S for c in post.calls))
        # default wait: no single /execute request can approach the server's 120 s limit
        self.assertLessEqual(S.POLL_WAIT_S + 6, 120)

    def test_launch_not_retried_after_it_may_have_reached_the_vm(self):
        import requests
        post = LocalExecute(fail_with=requests.exceptions.ReadTimeout("lost reply"))
        with self.assertRaises(S.ShellTransportError):
            self.executor(post=post, sleep_fn=lambda s: None).run("echo once", 5)
        self.assertEqual(len(post.calls), 1)
        post = LocalExecute(fail_with=requests.exceptions.ConnectTimeout("never connected"))
        with self.assertRaises(S.ShellTransportError):
            self.executor(post=post, sleep_fn=lambda s: None).run("echo once", 5)
        self.assertEqual(len(post.calls), 2)

    def test_unexpected_reply(self):
        ex = self.executor(post=lambda argv, t: {"status": "error", "message": "boom"})
        with self.assertRaises(S.ShellTransportError):
            ex.run("echo x", 5)


# ================================================================== agent dispatch and trace


def resp(*calls, content=None, reasoning="Thinking.\n"):
    return vllm_completion(content=content, reasoning=reasoning, tool_calls=calls)


def click(x=100, y=200):
    return ("click_desktop", {"element": "OK button", "x": x, "y": y})


def sh(cmd, **kw):
    return ("shell", {"command": cmd, **kw})


class EventEnv(FakeEnv):
    def __init__(self, events):
        super().__init__()
        self.events = events

    def step(self, action, pause=2):
        self.events.append(("gui", action))
        return super().step(action, pause)


class TestAgent(Tmp):
    def make(self, script, events=None, **kw):
        client = FakeClient(script)
        post = LocalExecute(events=events)
        agent = HoloShellAgent(client=client, api_retries=1, date="2026-12-01",
                               shell_executor=S.ShellExecutor(post, cwd=self.cwd, base_dir=self.base),
                               shell_flush_pause=0, **kw)
        self.rd = os.path.join(self.tmp, "res")
        os.makedirs(self.rd, exist_ok=True)
        agent.reset(None, result_dir=self.rd, image_store=ImageStore(self.rd))
        return agent, client

    def steps(self):
        with open(os.path.join(self.rd, "agent_steps.jsonl")) as f:
            return [json.loads(l) for l in f]

    def test_shell_only_step(self):
        agent, client = self.make([resp(sh("echo hello; echo oops >&2"), content="Checking files.")])
        rec, actions = agent.predict("Do it.", {"screenshot": make_png(0)})
        self.assertEqual(actions, [])
        tool_msgs = [m for m in agent.messages if m["role"] == "tool"]
        self.assertEqual(len(tool_msgs), 1)
        self.assertTrue(tool_msgs[0]["content"].startswith("hello\n\n[stderr]\noops\n\n[Execution receipt]"))
        r = self.steps()[0]
        self.assertEqual(r["actions"], ["shell: echo hello; echo oops >&2"])
        self.assertEqual(r["runner_actions"], [])
        self.assertEqual(len(r["shell"]), 1)
        s = r["shell"][0]
        self.assertEqual((s["command"], s["exit_code"], s["state"], s["timeout_s"]), ("echo hello; echo oops >&2", 0, "completed", 120.0))
        it = r["executed"][0]
        self.assertEqual((it["name"], it["status"]), ("shell", "ok"))
        self.assertEqual(it["tool_result"], tool_msgs[0]["content"])
        with open(os.path.join(self.rd, "agent_request_static.json")) as f:
            static = json.load(f)
        self.assertEqual([t["function"]["name"] for t in static["tools"]][-2:], ["shell", "answer"])
        self.assertIn("## Shell", static["system_prompt"])
        self.assertEqual(static["system_prompt"], client.requests[0]["messages"][0]["content"])
        self.assertTrue(static["config"]["enable_shell"])
        self.assertEqual(static["hybrid"], {"shell": True, "tool": "shell"})
        self.assertEqual(client.requests[0]["tools"], agent.tools)

    def test_in_order_execution_gui_shell_gui(self):
        events = []
        agent, _ = self.make([resp(click(1, 1), sh("echo mid"), click(2, 2))], events=events)
        agent.attach_env(EventEnv(events))
        rec, actions = agent.predict("Do it.", {"screenshot": make_png(0)})
        c1, c2 = rec["executed"][0]["pyautogui"], rec["executed"][2]["pyautogui"]
        self.assertEqual(events, [("gui", c1), "shell"])        # click 1 ran before the shell
        self.assertEqual(actions, [c2])                          # click 2 left to the runner
        r = self.steps()[0]
        self.assertEqual(r["actions"], [c1, "shell: echo mid", c2])
        self.assertEqual(r["runner_actions"], [c2])
        self.assertTrue(r["executed"][0]["flushed_before_shell"])
        self.assertNotIn("flushed_before_shell", r["executed"][2])

    def test_shell_error_skips_rest_and_does_not_flush(self):
        events = []
        agent, _ = self.make([resp(click(), sh("sudo ls"), click(3, 3))], events=events)
        agent.attach_env(EventEnv(events))
        rec, actions = agent.predict("Do it.", {"screenshot": make_png(0)})
        self.assertEqual(events, [])
        self.assertEqual(actions, [rec["executed"][0]["pyautogui"]])
        st = [it["status"] for it in rec["executed"]]
        self.assertEqual(st, ["ok", "error", "skipped"])
        self.assertIn('<error tool="shell">', rec["executed"][1]["tool_result"])
        self.assertEqual(rec["shell"][0]["state"], "error")
        self.assertEqual(len([m for m in agent.messages if m["role"] == "tool"]), 3)

    def test_nonzero_exit_and_timeout_are_results_not_failures(self):
        agent, _ = self.make([resp(sh("exit 2"), sh("sleep 20", timeout_ms=1000), click())])
        rec, actions = agent.predict("Do it.", {"screenshot": make_png(0)})
        self.assertEqual([it["status"] for it in rec["executed"]], ["ok", "ok", "ok"])
        self.assertEqual([s["state"] for s in rec["shell"]], ["completed", "timed_out"])
        self.assertEqual(len(actions), 1)

    def test_answer_then_shell_not_run(self):
        agent, _ = self.make([resp(("answer", {"content": "done"}), sh("echo no"))])
        rec, actions = agent.predict("Do it.", {"screenshot": make_png(0)})
        self.assertEqual(actions, ["DONE"])
        self.assertEqual(rec["executed"][1]["status"], "not_run_after_answer")
        self.assertEqual(rec["shell"], [])

    def test_shell_then_answer(self):
        agent, _ = self.make([resp(sh("echo verify"), ("answer", {"content": "done"}))])
        rec, actions = agent.predict("Do it.", {"screenshot": make_png(0)})
        self.assertEqual(actions, ["DONE"])
        self.assertEqual(rec["actions"], ["shell: echo verify", "DONE"])

    def test_last_step_policy(self):
        agent, _ = self.make([resp(sh("echo x"))], final_step_policy="evocua_fail")
        rec, actions = agent.predict("Do it.", {"screenshot": make_png(0)}, is_last_step=True)
        self.assertEqual(actions, ["FAIL"])
        self.assertEqual(rec["executed"][0]["status"], "error")
        self.assertIn("step limit", rec["executed"][0]["tool_result"])
        agent, _ = self.make([resp(sh("echo x"))], final_step_policy="none")
        rec, actions = agent.predict("Do it.", {"screenshot": make_png(0)}, is_last_step=True)
        self.assertEqual((actions, rec["shell"][0]["state"]), ([], "completed"))

    def test_no_env_is_a_hard_error(self):
        agent = HoloShellAgent(client=FakeClient([resp(sh("echo x"))]), api_retries=1)
        agent.reset(None)
        with self.assertRaises(RuntimeError):
            agent.predict("Do it.", {"screenshot": make_png(0)})

    def test_gui_only_steps_match_holoagent(self):
        """A step without a shell call goes through HoloAgent._dispatch unchanged."""
        script = [resp(click(), ("write_desktop", {"content": "hi", "press_enter": True}))]
        agent, _ = self.make(list(script))
        base = HoloAgent(client=FakeClient(list(script)), api_retries=1, date="2026-12-01")
        base.reset(None)
        r1, a1 = agent.predict("Do it.", {"screenshot": make_png(0)})
        r2, a2 = base.predict("Do it.", {"screenshot": make_png(0)})
        self.assertEqual(a1, a2)
        strip = lambda ex: [{k: v for k, v in it.items() if k not in ("tool_call_id", "raw_arguments")} for it in ex]
        self.assertEqual(strip(r1["executed"]), strip(r2["executed"]))


class TestChatTemplateArgs(Tmp):
    """Holo-3.1 (Qwen3.5 template) renders booleans as True, Holo4 as true. vLLM's qwen3_coder parser
    lowercases schema-boolean values; our fallback parser and _as_bool must cope with both, and the
    shell's string/integer arguments must survive either rendering."""

    def block(self, overwrite, timeout):
        return ("<tool_call>\n<function=write_desktop>\n<parameter=content>\nabc\n</parameter>\n"
                f"<parameter=overwrite>\n{overwrite}\n</parameter>\n</function>\n</tool_call>\n"
                "<tool_call>\n<function=shell>\n<parameter=command>\nprintf '%s\\n' \"a<b>&c\"\necho 42\n</parameter>\n"
                f"<parameter=timeout_ms>\n{timeout}\n</parameter>\n</function>\n</tool_call>")

    def test_fallback_parser_both_renderings(self):
        for ow, to in (("True", "30000"), ("true", "30000"), ("False", 5000), ("false", "5000")):
            agent, _ = self.make_agent_with(vllm_completion(content="Typing.\n" + self.block(ow, to), tool_calls=()))
            rec, actions = agent.predict("Do it.", {"screenshot": make_png(0)})
            self.assertIn("fallback", " ".join(rec["parse_notes"]))
            self.assertEqual([it["status"] for it in rec["executed"]], ["ok", "ok"], rec["executed"])
            want_ow = ow.lower() == "true"
            self.assertEqual("pyautogui.hotkey('ctrl', 'a')" in rec["executed"][0]["pyautogui"], want_ow)
            self.assertEqual(rec["shell"][0]["command"], "printf '%s\\n' \"a<b>&c\"\necho 42")
            self.assertEqual(rec["shell"][0]["timeout_s"], float(to) / 1000)
            self.assertTrue(rec["executed"][1]["tool_result"].startswith("a<b>&c\n42\n"))

    def test_command_that_looks_like_json_stays_a_string(self):
        tools = HoloShellAgent(client=object()).tools
        for raw in ("42", "true", "[1, 2]", '{"a": 1}', "null"):
            _, calls = parse_qwen3_coder_text(
                f"<tool_call>\n<function=shell>\n<parameter=command>\n{raw}\n</parameter>\n</function>\n</tool_call>", tools)
            self.assertEqual(json.loads(calls[0]["function"]["arguments"])["command"], raw)

    def make_agent_with(self, *script):
        client = FakeClient(list(script))
        agent = HoloShellAgent(client=client, api_retries=1, date="2026-12-01",
                               shell_executor=S.ShellExecutor(LocalExecute(), cwd=self.cwd, base_dir=self.base),
                               shell_flush_pause=0)
        agent.reset(None)
        agent.attach_env(FakeEnv())
        return agent, client


# ================================================================== runner wrapper


class TestRunnerWrapper(Tmp):
    @classmethod
    def setUpClass(cls):
        import importlib.util
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        spec = importlib.util.spec_from_file_location("rmhs", os.path.join(root, "mm_agents", "holo",
                                                                             "run_multienv_holo_shell.py"))
        cls.W = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.W)

    def argv(self, *extra):
        return ["--agent", "holo", "--provider_name", "docker", "--headless", "--max_steps", "50",
                "--sleep_after_execution", "5", "--test_all_meta_path", "x.json", "--result_dir", "r",
                "--num_envs", "1", *extra]

    def test_preset_args_build_the_shell_agent(self):
        W = self.W
        a = W.build_parser().parse_args(self.argv("--model", "holo-3.1-4b-bash", "--served_model", "holo-3.1-4b",
                                                  "--enable_shell", "true", "--final_step_policy", "none",
                                                  "--infeasible_rule", "h_marker_anywhere"))
        ag = W.build_agent(a)
        self.assertIsInstance(ag, HoloShellAgent)
        self.assertEqual(ag.model, "holo-3.1-4b")
        self.assertEqual((ag.final_step_policy, ag.infeasible_rule), ("none", "h_marker_anywhere"))
        self.assertEqual((ag.shell_timeout_s, ag.shell_max_chars, ag.shell_allow_sudo, ag.shell_flush_pause),
                         (120.0, 4000, False, 5.0))
        # same GUI agent settings as the original builder for the same arguments
        b = W.rmh.build_parser().parse_args(self.argv("--model", "holo-3.1-4b", "--final_step_policy", "none",
                                                      "--infeasible_rule", "h_marker_anywhere"))
        base = W._orig_build_agent(b)
        self.assertIs(type(base), HoloAgent)
        cfg = {k: v for k, v in ag.config().items() if k in base.config()}
        self.assertEqual(cfg, base.config())
        for k in ("base_url", "api_key", "password", "api_retries", "request_timeout", "_sampling"):
            va, vb = getattr(ag, k), getattr(base, k)
            self.assertEqual(va() if callable(va) else va, vb() if callable(vb) else vb, k)
        self.assertEqual([t for t in ag.tools if t["function"]["name"] != "shell"], base.tools)

    def test_shell_off_is_the_original_builder(self):
        W = self.W
        a = W.build_parser().parse_args(self.argv("--model", "holo4-27b"))
        self.assertFalse(a.enable_shell)
        self.assertIs(type(W.build_agent(a)), HoloAgent)

    def test_attach_env_before_the_loop(self):
        W = self.W
        env = FakeEnv()
        seen = {}

        class Probe(HoloShellAgent):
            def attach_env(self, e):
                seen["env"] = e
                super().attach_env(e)

        client = FakeClient([resp(sh("echo hi")), resp(("answer", {"content": "ok"}))])
        ag = Probe(client=client, api_retries=1, date="2026-12-01",
                   shell_executor=S.ShellExecutor(LocalExecute(), cwd=self.cwd, base_dir=self.base))
        rd = os.path.join(self.tmp, "task")
        os.makedirs(rd)
        res = W.rmh.lrs.run_single_example_cua22(ag, env, {"id": "t", "evaluator": {"func": "x"}}, 5, "Do.",
                                                 Args(), rd, [], sleep_fn=lambda s: None)
        self.assertIs(seen["env"], env)
        self.assertEqual(res, 1)
        self.assertEqual(env.action_history, ["DONE"])
        self.assertTrue(any(f.startswith("step_1_noaction_") for f in os.listdir(rd)))  # fresh screenshot after shell
        with open(os.path.join(rd, "agent_steps.jsonl")) as f:
            recs = [json.loads(l) for l in f]
        self.assertEqual([r["actions"] for r in recs], [["shell: echo hi"], ["DONE"]])

    def test_served_model_check(self):
        W = self.W
        a = W.build_parser().parse_args(self.argv("--model", "holo4-27b-bash", "--served_model", "holo4-27b",
                                                  "--enable_shell", "true", "--base_url", "http://x/v1"))

        class R:
            def __init__(self, ids):
                self.ids = ids

            def json(self):
                return {"data": [{"id": i} for i in self.ids]}

        import requests
        from unittest import mock
        with mock.patch.object(requests, "get", return_value=R(["holo4-27b"])):
            W.check_served_model(a)
        with mock.patch.object(requests, "get", return_value=R(["holo-3.1-4b"])):
            with self.assertRaises(SystemExit):
                W.check_served_model(a)


if __name__ == "__main__":
    unittest.main()
