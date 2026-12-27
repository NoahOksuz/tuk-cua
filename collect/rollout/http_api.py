"""Stdlib JSON/HTTP front end for RolloutService (localhost, no auth, no extra dependencies).

    python -m rollout serve --run rollout --preset holo-3.1-4b [--port 8765] [--runs-dir ~/cua22/runs]

Routes (all JSON; errors are {"error": "..."} with a 4xx/5xx status):
    POST   /v1/rollouts                  body: {tasks, samples, policy, priority, batch_size, tag, task_config_dir}
                                         -> 202 {"job": "j...", "total": N*K}
    GET    /v1/rollouts                  -> {"jobs": [status, ...]}
    GET    /v1/rollouts/<job>[?detail=1&wait=SECS]   status (optionally long-poll until done)
    GET    /v1/rollouts/<job>/results[?since=N&include=reward|trajectory|path&wait=SECS]
    DELETE /v1/rollouts/<job>            withdraw unclaimed batches
    GET    /v1/pool                      machines / VMs / queue depth
    POST   /v1/pool/scale                {"machine": "laptop", "vms": 3, "drain": false}
    POST   /v1/pool/pause                {"drain": true}      (e.g. around a weight swap)
    POST   /v1/pool/resume               {"vms": {"server": "auto", "laptop": 5}}
"""
from __future__ import annotations

import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Tuple
from urllib.parse import parse_qs, urlparse

from .service import RolloutError, RolloutService


def make_handler(svc: RolloutService):
    lock = threading.Lock()   # the service reads/writes small files; serialise writers, readers are cheap

    class H(BaseHTTPRequestHandler):
        server_version = "cua22-rollout/0.1"

        def log_message(self, fmt, *args):  # quiet
            pass

        def _send(self, code: int, obj: Any) -> None:
            body = json.dumps(obj, default=str).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _body(self) -> Dict[str, Any]:
            n = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(n) or b"{}") if n else {}

        def _route(self, method: str) -> Tuple[int, Any]:
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            path = u.path.rstrip("/")
            if method == "POST" and path == "/v1/rollouts":
                b = self._body()
                with lock:
                    job = svc.submit(b["tasks"], int(b.get("samples", 1)), b.get("policy"), int(b.get("priority", 5)),
                                     b.get("batch_size"), b.get("tag", ""), b.get("task_config_dir"),
                                     b.get("extra_args"), b.get("profile"))
                    return 202, {"job": job, "total": len(b["tasks"]) * int(b.get("samples", 1))}
            if method == "GET" and path == "/v1/rollouts":
                return 200, {"jobs": [svc.status(j) for j in svc.jobs()]}
            m = re.match(r"^/v1/rollouts/(j\d+)(/results)?$", path)
            if m:
                job, res = m.group(1), m.group(2)
                if method == "GET" and not res:
                    if "wait" in q:
                        return 200, svc.wait(job, float(q["wait"]))
                    return 200, svc.status(job, detail=q.get("detail") == "1")
                if method == "GET" and res:
                    since, end = int(q.get("since", 0)), time.time() + float(q.get("wait", 0))
                    while True:
                        out = svc.results(job, since, q.get("include", "reward"))
                        if out["items"] or time.time() >= end or svc.status(job)["state"] in ("done", "cancelled"):
                            return 200, out
                        time.sleep(1.0)
                if method == "DELETE" and not res:
                    with lock:
                        return 200, svc.cancel(job)
            if method == "GET" and path == "/v1/pool":
                return 200, svc.pool()
            if method == "POST" and path == "/v1/pool/scale":
                b = self._body()
                with lock:
                    return 200, svc.scale(b["machine"], b["vms"], bool(b.get("drain", False)))
            if method == "POST" and path == "/v1/pool/pause":
                with lock:
                    return 200, svc.pause(bool(self._body().get("drain", False)))
            if method == "POST" and path == "/v1/pool/resume":
                with lock:
                    return 200, svc.resume(self._body().get("vms"))
            return 404, {"error": f"no route {method} {path}"}

        def _handle(self, method: str) -> None:
            try:
                code, obj = self._route(method)
            except RolloutError as e:
                code, obj = 400, {"error": str(e)}
            except KeyError as e:
                code, obj = 400, {"error": f"missing field {e}"}
            except Exception as e:  # pragma: no cover
                code, obj = 500, {"error": f"{type(e).__name__}: {e}"}
            self._send(code, obj)

        def do_GET(self):
            self._handle("GET")

        def do_POST(self):
            self._handle("POST")

        def do_DELETE(self):
            self._handle("DELETE")

    return H


def serve(svc: RolloutService, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    httpd = ThreadingHTTPServer((host, port), make_handler(svc))
    return httpd
