"""Opt-in shell tool for the Holo agent (cua22 hybrid probe). Nothing here is used unless a run
passes --enable_shell (presets holo4-27b-bash / holo-3.1-4b-bash); the GUI-only agent never imports it.

Native format. H's own OSWorld harness gives Holo4 a `shell` tool. Its published Holo4 OSWorld
trajectories (HF dataset Hcompany/trajectories, fields `system` and `steps[].calls`) show
`shell{command}` (sometimes with `timeout_ms` or `wait_ms`), output returned as plain text followed
by an `[Execution receipt]` block (`execution_id`, `state`, `cwd`, `exit_code`, `output_truncated`,
`output_artifact_path`, ...), plus companions we do NOT expose (`read_file`, `write_file`,
`poll_execution`, `send_execution_input`, `terminate_execution`). We keep the native tool name, the
argument names and the receipt style, and expose only the one synchronous tool.

Execution. Commands go through the VM server's `/execute` endpoint (present on every OSWorld
image; the controller sends every pyautogui action through it), never through typed keystrokes:
  1. one request writes the script to /tmp/.holo_shell/<id>/cmd.sh and starts it detached
     (`setsid nohup`), with stdout/stderr redirected to files, stdin </dev/null, cwd /home/user,
     DISPLAY (default :0) and the session D-Bus exported, under `timeout -k 5 <T>`;
  2. the same request (and, for long commands, follow-up requests) waits up to 20 s server-side for
     the exit-code file, then returns the exit code, the byte sizes and the last bytes of both
     streams, base64-encoded.
Files instead of pipes mean a command that leaves a background process (`soffice x &`) cannot hang
the call, and no request ever approaches /execute's own 120 s limit, whatever the command timeout.
`/run_bash_script` is not used: it merges stderr into stdout, pipes the output (background children
hang it until the timeout) and may be missing from older VM images.
"""
from __future__ import annotations

import base64
import json
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from .tools import ToolError, _as_int, _fn

SHELL_TOOL = "shell"
DEFAULT_TIMEOUT_S = 120.0
MIN_TIMEOUT_S = 1.0
DEFAULT_MAX_CHARS = 4000
MAX_COMMAND_CHARS = 32768
DEFAULT_CWD = "/home/user"
DEFAULT_BASE_DIR = "/tmp/.holo_shell"
POLL_WAIT_S = 20.0          # server-side wait per /execute request (well under /execute's 120 s cap)
HTTP_SLACK_S = 30.0         # HTTP timeout = server-side wait + this
DEADLINE_SLACK_S = 25.0     # give up this long after the command's own timeout (+5 s kill grace)

# --------------------------------------------------------------------------- schema


def shell_tool(timeout_s: float = DEFAULT_TIMEOUT_S) -> Dict[str, Any]:
    t_ms = int(round(timeout_s * 1000))
    return _fn(
        SHELL_TOOL,
        "Run a bash script on the desktop machine and return its stdout, stderr and exit code. It runs as the "
        "desktop user in /home/user, shares the GUI session (DISPLAY=:0), has no terminal and an empty stdin, and "
        f"is killed after {int(timeout_s)} seconds. Output is text only, never a screenshot",
        {"command": {"type": "string", "description": "Bash script to run; may span several lines"},
         "timeout_ms": {"type": "integer",
                        "description": f"Time limit in milliseconds, at most {t_ms} (the default)"}},
        ["command"])


def add_shell_tool(tools: List[Dict[str, Any]], timeout_s: float = DEFAULT_TIMEOUT_S) -> List[Dict[str, Any]]:
    """The GUI tool list with `shell` inserted just before `answer` (answer stays last)."""
    out = [t for t in tools if t["function"]["name"] != SHELL_TOOL]
    idx = next((i for i, t in enumerate(out) if t["function"]["name"] == "answer"), len(out))
    return out[:idx] + [shell_tool(timeout_s)] + out[idx:]


# --------------------------------------------------------------------------- prompt

ENV_GUI_SENTENCE = "You control a full Linux desktop through GUI tools that drive the mouse and keyboard."
ENV_HYBRID_SENTENCE = ("You control a full Linux desktop through two surfaces: GUI tools that drive the mouse and "
                       "keyboard, and a `shell` tool that runs commands on the same machine.")
INSERT_BEFORE = "\n\n# Principles\n"

HYBRID_SECTIONS = """## Shell

The `shell` tool runs a bash script on this desktop as the same user, starting in /home/user, inside the GUI session: commands read and write the files the applications use, and can open windows.

- A shell call returns text only: stdout, stderr and an execution receipt with the exit code. Exit code 0 says the command ran, not that the desktop is in the state you meant. After a command that changes the screen, read the next screenshot before deciding what happened.
- Each call is a fresh `bash` without a terminal: no tty, no shell history, nothing carried over between calls (variables, `cd`), and an empty stdin, so interactive prompts fail. A command is killed after {timeout_s} seconds. Start long-running programs and GUI applications detached (`setsid <command> >/dev/null 2>&1 &`) and check on them in a later step.
- Output is cut to the last {max_chars} characters of stdout and of stderr; the receipt names the file holding the full output. Print only what you need.{sudo_bullet}
- Never kill by pattern (`pkill -f`, `killall`): the pattern can match your own command. Find the exact pid with `pgrep -a`, then `kill` it, or close the window through the GUI.

## GUI vs shell

Either surface can do most of the work. Choose whichever completes it most reliably, and make sure the machine ends in the state the task asks for.

- Use the shell to inspect and verify: list and read files, check exact values, read a saved file back. Script bulk edits, exact values and repetitive work as one command.
- A task that names a method ("in the terminal", "in GIMP", "using the settings") is graded on the method as well as the result. Do that step through the named method even when the shell is faster; a command the task says to run in the terminal is typed into a visible Terminal window.
- Something an application creates (a style, a chart, a filter, a setting) is made through that application. A file built by a script that only looks the same can fail.
- Applications hold open documents and their settings in memory. A file you change on disk while its application has it open is not seen by the application and can be overwritten when it saves or exits. Close the document first and reopen it after the edit, or make the change in the application.
- The evaluation reads the machine right after you stop. Save every file at its required path, and when the task's result is something shown in an application (an open document, a page, a setting), leave it there, visible."""

SUDO_BULLET = "\n- Administrator rights are not available through the shell: `sudo`, `su` and `pkexec` are rejected."


def hybrid_system_prompt(gui_prompt: str, timeout_s: float = DEFAULT_TIMEOUT_S, max_chars: int = DEFAULT_MAX_CHARS,
                         allow_sudo: bool = False) -> str:
    """The GUI prompt with the hybrid sections. Raises if the GUI prompt's anchors moved (so a prompt edit
    cannot silently drop the shell instructions)."""
    if gui_prompt.count(ENV_GUI_SENTENCE) != 1 or gui_prompt.count(INSERT_BEFORE) != 1:
        raise ValueError("hybrid_system_prompt: GUI prompt anchors not found exactly once "
                         "(only the holo_gui system prompt variant supports the shell sections)")
    sections = HYBRID_SECTIONS.format(timeout_s=int(timeout_s), max_chars=max_chars,
                                      sudo_bullet="" if allow_sudo else SUDO_BULLET)
    out = gui_prompt.replace(ENV_GUI_SENTENCE, ENV_HYBRID_SENTENCE)
    return out.replace(INSERT_BEFORE, "\n\n" + sections + INSERT_BEFORE)


# --------------------------------------------------------------------------- argument checks

# sudo/su/pkexec/doas in command position: start of a line or after ; & | ( ` $( && ||, optional env/space.
_PRIV_RE = re.compile(r"(?:^|[;&|(`\n]|\$\()\s*(?:(?:env|exec|command|nohup|time|setsid)\s+)*(sudo|su|pkexec|doas)(?=\s|$|;)",
                      re.M)


def parse_shell_args(args: Dict[str, Any], max_timeout_s: float = DEFAULT_TIMEOUT_S,
                     allow_sudo: bool = False) -> Dict[str, Any]:
    """Validate a `shell` call. Returns {command, timeout_s, ignored}. Raises ToolError."""
    if "command" not in args:
        raise ToolError("Missing required parameter(s): command.")
    cmd = args["command"]
    if isinstance(cmd, list) and all(isinstance(c, str) for c in cmd):
        cmd = "\n".join(cmd)  # tolerate a list of lines
    if not isinstance(cmd, str):
        raise ToolError("`command` must be a string holding a bash script.")
    if not cmd.strip():
        raise ToolError("`command` is empty.")
    if len(cmd) > MAX_COMMAND_CHARS:
        raise ToolError(f"`command` is limited to {MAX_COMMAND_CHARS} characters; write long content in steps.")
    if not allow_sudo:
        m = _PRIV_RE.search(cmd)
        if m:
            raise ToolError(f"`{m.group(1)}` is not available through the shell tool (no administrator rights).")
    timeout_s = max_timeout_s
    if args.get("timeout_ms") is not None:
        ms = _as_int(args["timeout_ms"], "timeout_ms")
        timeout_s = min(max(ms / 1000.0, MIN_TIMEOUT_S), max_timeout_s)
    ignored = sorted(k for k in args if k not in ("command", "timeout_ms"))
    return {"command": cmd, "timeout_s": timeout_s, "ignored": ignored}


# --------------------------------------------------------------------------- VM-side scripts

# Positional args of RUN: $1 dir, $2 timeout seconds, $3 cwd.
RUN_SH = r"""#!/bin/bash
D="$1"; T="$2"; CWD="$3"
cd "$CWD" 2>/dev/null || cd "$HOME" 2>/dev/null || cd /
export DISPLAY="${DISPLAY:-:0}"
if [ -z "${DBUS_SESSION_BUS_ADDRESS:-}" ] && [ -S "/run/user/$(id -u)/bus" ]; then
  export DBUS_SESSION_BUS_ADDRESS="unix:path=/run/user/$(id -u)/bus"
fi
export TERM=dumb PAGER=cat GIT_PAGER=cat SYSTEMD_PAGER=cat
date +%s.%N > "$D/start"
timeout -k 5 "$T" /bin/bash "$D/cmd.sh" > "$D/out" 2> "$D/err" < /dev/null
rc=$?
date +%s.%N > "$D/end"
echo "$rc" > "$D/rc.tmp" && mv -f "$D/rc.tmp" "$D/rc"
"""

# Positional args of WAIT: $1 dir, $2 max seconds to wait here, $3 tail bytes.
WAIT_SH = r"""D="$1"; W="$2"; N="$3"
end=$(( $(date +%s) + W ))
while [ ! -f "$D/rc" ] && [ "$(date +%s)" -lt "$end" ]; do sleep 0.2; done
if [ -f "$D/rc" ]; then
  s=$(cat "$D/start" 2>/dev/null || echo 0); e=$(cat "$D/end" 2>/dev/null || echo 0)
  echo "HOLO_SHELL_DONE $(cat "$D/rc") $(stat -c %s "$D/out" 2>/dev/null || echo 0) $(stat -c %s "$D/err" 2>/dev/null || echo 0) $s $e"
  echo "HOLO_SHELL_OUT $(tail -c "$N" "$D/out" 2>/dev/null | base64 -w0)"
  echo "HOLO_SHELL_ERR $(tail -c "$N" "$D/err" 2>/dev/null | base64 -w0)"
else
  echo "HOLO_SHELL_RUNNING"
fi
"""

# Positional args of LAUNCH: $1 dir, $2 cmd b64, $3 run.sh b64, $4 timeout s, $5 cwd, $6 wait s, $7 tail bytes.
LAUNCH_SH = r"""D="$1"
mkdir -p "$D" && chmod 700 "$D" || { echo "HOLO_SHELL_LAUNCH_FAILED mkdir"; exit 3; }
printf %s "$2" | base64 -d > "$D/cmd.sh" || { echo "HOLO_SHELL_LAUNCH_FAILED cmd"; exit 3; }
printf %s "$3" | base64 -d > "$D/run.sh" || { echo "HOLO_SHELL_LAUNCH_FAILED run"; exit 3; }
setsid nohup /bin/bash "$D/run.sh" "$D" "$4" "$5" > /dev/null 2>&1 < /dev/null &
echo "HOLO_SHELL_STARTED"
set -- "$D" "$6" "$7"
""" + WAIT_SH


def _b64(s: str) -> str:
    return base64.b64encode(s.encode("utf-8")).decode("ascii")


@dataclass
class ShellResult:
    execution_id: str
    command: str
    timeout_s: float
    state: str                      # completed | timed_out
    exit_code: Optional[int]
    stdout: str
    stderr: str
    stdout_bytes: int
    stderr_bytes: int
    stdout_truncated: bool
    stderr_truncated: bool
    duration_s: Optional[float]
    cwd: str
    log_dir: str
    requests: int = 0
    wall_s: float = 0.0
    notes: List[str] = field(default_factory=list)

    def record(self) -> Dict[str, Any]:
        """Everything except the (already logged) output text."""
        d = asdict(self)
        d.pop("stdout")
        d.pop("stderr")
        return d


class ShellTransportError(RuntimeError):
    pass


PostFn = Callable[[List[str], float], Dict[str, Any]]


def http_post_fn(http_server: str) -> PostFn:
    """POST /execute {"command": argv, "shell": false} -> the server's JSON (output/error/returncode)."""
    import requests

    def post(argv: List[str], timeout: float) -> Dict[str, Any]:
        r = requests.post(http_server + "/execute", headers={"Content-Type": "application/json"},
                          data=json.dumps({"command": argv, "shell": False}), timeout=timeout,
                          allow_redirects=False)
        if r.status_code != 200:
            raise ShellTransportError(f"/execute HTTP {r.status_code}: {r.text[:300]}")
        return r.json()
    return post


def _never_reached(e: BaseException) -> bool:
    try:
        from desktop_env.controllers.python import _failed_before_sending
        return bool(_failed_before_sending(e))
    except Exception:
        try:
            import requests
            return isinstance(e, requests.exceptions.ConnectTimeout)
        except Exception:
            return False


class ShellExecutor:
    """Runs one shell command on the VM through a POST function (real: /execute; tests: a local mock)."""

    def __init__(self, post: PostFn, cwd: str = DEFAULT_CWD, base_dir: str = DEFAULT_BASE_DIR,
                 max_chars: int = DEFAULT_MAX_CHARS, poll_wait_s: float = POLL_WAIT_S,
                 sleep_fn: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic):
        self.post = post
        self.cwd = cwd
        self.base_dir = base_dir.rstrip("/")
        self.max_chars = max_chars
        self.tail_bytes = max_chars * 4  # UTF-8 worst case; trimmed to max_chars after decoding
        self.poll_wait_s = poll_wait_s
        self.sleep_fn = sleep_fn
        self.clock = clock

    @classmethod
    def for_env(cls, env: Any, **kw: Any) -> "ShellExecutor":
        return cls(http_post_fn(env.controller.http_server), **kw)

    # -- one /execute round trip
    def _request(self, argv: List[str], wait_s: float, idempotent: bool) -> str:
        tries = 3 if idempotent else 2
        last: Optional[BaseException] = None
        for attempt in range(tries):
            try:
                res = self.post(argv, wait_s + HTTP_SLACK_S)
            except ShellTransportError as e:
                last = e
                if not idempotent:
                    break
            except Exception as e:  # transport
                last = e
                if not idempotent and not _never_reached(e):
                    break
            else:
                out = (res or {}).get("output")
                if not isinstance(out, str) or "HOLO_SHELL_" not in out:
                    raise ShellTransportError(f"unexpected /execute reply: {json.dumps(res)[:400]}")
                return out
            self.sleep_fn(2.0 * (attempt + 1))
        raise ShellTransportError(f"/execute failed: {last}")

    def _decode(self, b64: str, total: int) -> Tuple[str, bool]:
        raw = base64.b64decode(b64.strip() or "")
        text = raw.decode("utf-8", errors="replace")
        truncated = total > len(raw) or len(text) > self.max_chars
        if len(text) > self.max_chars:
            text = text[-self.max_chars:]
        return text, truncated

    def run(self, command: str, timeout_s: float = DEFAULT_TIMEOUT_S) -> ShellResult:
        eid = f"sh-{uuid.uuid4().hex[:12]}"
        d = f"{self.base_dir}/{eid}"
        t0 = self.clock()
        deadline = t0 + timeout_s + DEADLINE_SLACK_S
        tsec = f"{timeout_s:g}"
        wait = min(self.poll_wait_s, timeout_s + 6.0)
        argv = ["/bin/bash", "-c", LAUNCH_SH, "holo_shell", d, _b64(command), _b64(RUN_SH), tsec, self.cwd,
                f"{int(wait)}", str(self.tail_bytes)]
        out = self._request(argv, wait, idempotent=False)
        if "HOLO_SHELL_LAUNCH_FAILED" in out:
            raise ShellTransportError(f"could not start the command: {out.strip()[:300]}")
        n = 1
        while "HOLO_SHELL_DONE" not in out:
            left = deadline - self.clock()
            if left <= 0:
                raise ShellTransportError(f"no exit status {timeout_s + DEADLINE_SLACK_S:g} s after start "
                                          f"(execution {eid})")
            w = max(1, int(min(self.poll_wait_s, left)))
            out = self._request(["/bin/bash", "-c", WAIT_SH, "holo_shell_wait", d, str(w), str(self.tail_bytes)],
                                w, idempotent=True)
            n += 1
        fields: Dict[str, str] = {}
        for line in out.splitlines():
            if line.startswith("HOLO_SHELL_"):
                k, _, v = line.partition(" ")
                fields[k] = v
        try:
            rc_s, ob, eb, start, end = (fields["HOLO_SHELL_DONE"].split() + ["0", "0"])[:5]
            rc, ob_i, eb_i = int(rc_s), int(ob), int(eb)
        except Exception as e:
            raise ShellTransportError(f"unparsable status line {fields.get('HOLO_SHELL_DONE')!r}: {e}")
        stdout, so_tr = self._decode(fields.get("HOLO_SHELL_OUT", ""), ob_i)
        stderr, se_tr = self._decode(fields.get("HOLO_SHELL_ERR", ""), eb_i)
        try:
            dur = round(float(end) - float(start), 3) if float(start) > 0 and float(end) > 0 else None
        except ValueError:
            dur = None
        # GNU timeout: 124 = TERM after the limit, 137 = KILL after the 5 s grace
        state = "timed_out" if rc in (124, 137) and dur is not None and dur >= timeout_s - 0.5 else "completed"
        return ShellResult(eid, command, timeout_s, state, rc, stdout, stderr, ob_i, eb_i, so_tr, se_tr, dur,
                           self.cwd, d, requests=n, wall_s=round(self.clock() - t0, 3))


# --------------------------------------------------------------------------- tool result text


def format_result(r: ShellResult) -> str:
    """Plain output, then an `[Execution receipt]` in the style of H's harness."""
    parts: List[str] = []
    if r.stdout:
        parts.append(r.stdout.rstrip("\n"))
    if r.stderr:
        parts.append("[stderr]\n" + r.stderr.rstrip("\n"))
    if not parts:
        parts.append("(no output)")
    rec = ["[Execution receipt]", f"execution_id: {r.execution_id}", f"state: {r.state}", f"cwd: {r.cwd}",
           f"exit_code: {r.exit_code}"]
    if r.state == "timed_out":
        rec.append(f"timeout_s: {r.timeout_s:g} (the command was killed)")
    rec.append(f"output_truncated: {'true' if (r.stdout_truncated or r.stderr_truncated) else 'false'}")
    if r.stdout_truncated:
        rec.append(f"stdout: last {len(r.stdout)} characters of {r.stdout_bytes} bytes; "
                   f"output_artifact_path: {r.log_dir}/out")
    if r.stderr_truncated:
        rec.append(f"stderr: last {len(r.stderr)} characters of {r.stderr_bytes} bytes; "
                   f"output_artifact_path: {r.log_dir}/err")
    return "\n\n".join(parts) + "\n\n" + "\n".join(rec)
