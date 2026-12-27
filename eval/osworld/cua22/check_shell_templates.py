"""Round trip of the shell tool through both models' real chat templates and vLLM's qwen3_coder parser.

Run in the vLLM env (CPU only, no model weights loaded, no GPU):
    cd OSWorld && ~/cua22/envs/serve/bin/python tests/cua22/check_shell_templates.py

For Holo4-27B and Holo-3.1-4B:
  1. render a conversation whose history holds a `write_desktop{overwrite, press_enter}` + `shell{command,
     timeout_ms}` call with the model's own chat_template.jinja, tools = HoloShellAgent's tool list;
  2. report how booleans are rendered (Holo-3.1: True, Holo4: true) and that `shell` is in the tool list;
  3. take the rendered tool-call block (what the model imitates when it emits calls), also in the other
     model's boolean spelling, and parse it with vLLM's qwen3_coder tool parser and with our fallback parser;
  4. dispatch the parsed calls through HoloShellAgent with a local mock controller and check the command
     runs byte-exact, timeout_ms becomes 30 s and the booleans arrive as booleans.
Exit code 0 = all good.
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(1, os.path.dirname(__file__))

from fixtures import FakeClient, FakeEnv, make_png, vllm_completion  # noqa: E402
from mm_agents.holo import shell as S  # noqa: E402
from mm_agents.holo.agent import parse_qwen3_coder_text  # noqa: E402
from mm_agents.holo.hybrid_agent import HoloShellAgent  # noqa: E402
from test_holo_shell import LocalExecute  # noqa: E402

HUB = os.path.expanduser("~/.cache/huggingface/hub")
MODELS = {"holo4-27b": "models--Hcompany--Holo4-27B-NVFP4", "holo-3.1-4b": "models--Hcompany--Holo-3.1-4B"}
# (a literal "</parameter>" inside a command is inherently ambiguous in the qwen3_coder format; not tested)
CMD = "cd /tmp && printf '%s\\n' \"a<b>&c 'q'\" && echo 42\ncat <<'EOF'\n<tool_call> {\"x\": true} $HOME `id -u`\nEOF"


def snapshot(repo: str) -> str:
    snaps = sorted(glob.glob(os.path.join(HUB, repo, "snapshots", "*", "chat_template.jinja")))
    if not snaps:
        raise SystemExit(f"no chat_template.jinja for {repo}")
    return os.path.dirname(snaps[-1])


def main() -> int:
    from transformers import AutoTokenizer
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest  # noqa: F401
    from vllm.tool_parsers import ToolParserManager

    tools = HoloShellAgent(client=object()).tools
    ok = True
    blocks = {}
    for name, repo in MODELS.items():
        tok = AutoTokenizer.from_pretrained(snapshot(repo))
        msgs = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "Task."},
                {"role": "assistant", "content": "Checking.", "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "write_desktop", "arguments": {
                        "content": "abc", "overwrite": True, "press_enter": False}}},
                    {"id": "c2", "type": "function", "function": {"name": "shell", "arguments": {
                        "command": CMD, "timeout_ms": 30000}}}]},
                {"role": "tool", "tool_call_id": "c1", "content": ""},
                {"role": "tool", "tool_call_id": "c2", "content": "out\n\n[Execution receipt]\nexit_code: 0"},
                {"role": "user", "content": "<observation>\n</observation>"}]
        text = tok.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=True)
        has_shell = '"name": "shell"' in text or "<name>shell</name>" in text or '"shell"' in text
        # the history's assistant calls (the system part also holds a format example with <tool_call>)
        m = re.search(r"(<tool_call>\s*<function=write_desktop>.*?</tool_call>\s*<tool_call>\s*<function=shell>.*?</tool_call>)",
                      text, re.S)
        block = m.group(1) if m else ""
        bool_spelling = re.findall(r"<parameter=overwrite>\s*(\w+)\s*</parameter>", block)
        print(f"{name}: shell tool rendered in tools: {has_shell}; overwrite rendered as {bool_spelling}")
        ok &= has_shell and bool(block)
        blocks[name] = block

    for src, block in blocks.items():
        for spelling in ("True", "true"):
            out = re.sub(r"(<parameter=(?:overwrite|press_enter)>\s*)(True|true|False|false)",
                         lambda mm: mm.group(1) + {("True", "true"): "True", ("True", "false"): "False", ("true", "true"): "true",
                                                         ("true", "false"): "false"}[(spelling, mm.group(2).lower())], block)
            out = "I will type and check.\n" + out
            # vLLM qwen3_coder parser (the server's --tool-call-parser)
            parser_cls = ToolParserManager.get_tool_parser("qwen3_coder")
            tok = AutoTokenizer.from_pretrained(snapshot(MODELS[src]))
            try:
                parser = parser_cls(tok, tools)
            except TypeError:
                parser = parser_cls(tok)
            from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
            req = ChatCompletionRequest(model=src, messages=[{"role": "user", "content": "x"}], tools=tools)
            if hasattr(parser, "adjust_request"):
                req = parser.adjust_request(req)
            info = parser.extract_tool_calls(out, req)
            vcalls = [(tc.function.name, tc.function.arguments) for tc in info.tool_calls]
            _, fcalls = parse_qwen3_coder_text(out, tools)
            fcalls = [(c["function"]["name"], c["function"]["arguments"]) for c in fcalls]
            for label, calls in (("vllm", vcalls), ("fallback", fcalls)):
                args = {n: json.loads(a) for n, a in calls}
                tmp = tempfile.mkdtemp()
                os.makedirs(os.path.join(tmp, "home"))
                client = FakeClient([vllm_completion(content="I will type and check.", tool_calls=[(n, a) for n, a in calls])])
                agent = HoloShellAgent(client=client, api_retries=1, date="2026-12-01", shell_flush_pause=0,
                                       shell_executor=S.ShellExecutor(LocalExecute(), cwd=os.path.join(tmp, "home"),
                                                                      base_dir=os.path.join(tmp, "vm")))
                agent.reset(None)
                agent.attach_env(FakeEnv())
                rec, actions = agent.predict("Task.", {"screenshot": make_png(0)})
                sh = rec["shell"][0] if rec["shell"] else {}
                good = (args.get("shell", {}).get("command") == CMD and sh.get("timeout_s") == 30.0
                        and sh.get("exit_code") == 0 and [it["status"] for it in rec["executed"]] == ["ok", "ok"]
                        and "pyautogui.hotkey('ctrl', 'a')" in rec["executed"][0].get("pyautogui", "")
                        and rec["executed"][1]["tool_result"].startswith("a<b>&c 'q'\n42\n<tool_call> {\"x\": true} $HOME `id -u`\n"))
                if not good:
                    print("   parsed command:", repr(args.get("shell", {}).get("command")), "\n   result:",
                          repr(rec["executed"][1].get("tool_result", ""))[:300])
                ok &= good
                print(f"  {src} block, booleans as {spelling!r}, {label:8s}: write_desktop={args.get('write_desktop')} "
                      f"timeout_ms={args.get('shell', {}).get('timeout_ms')!r} command_exact={args.get('shell', {}).get('command') == CMD} "
                      f"-> {'OK' if good else 'FAIL'}")
    print("RESULT:", "OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
