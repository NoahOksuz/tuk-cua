"""python -m rollout serve|submit|status|results|pool ... (thin CLI over RolloutService; run on the server)."""
from __future__ import annotations

import argparse
import json
import os
import sys

from .http_api import serve
from .service import RolloutService, load_task_index


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rollout")
    ap.add_argument("--run", default="rollout")
    ap.add_argument("--runs-dir", default=None)
    ap.add_argument("--preset", default=None)
    ap.add_argument("--task-meta", action="append", default=[], help="OSWorld meta json(s) to resolve bare task ids")
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("serve")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p = sp.add_parser("submit")
    p.add_argument("--tasks", required=True, help="json file: list of 'domain/id' or an OSWorld meta dict")
    p.add_argument("--samples", type=int, default=1)
    p.add_argument("--policy", default="{}", help="json object")
    p.add_argument("--priority", type=int, default=5)
    p = sp.add_parser("status")
    p.add_argument("job")
    p = sp.add_parser("results")
    p.add_argument("job")
    p.add_argument("--include", default="reward")
    sp.add_parser("pool")
    a = ap.parse_args(argv)
    svc = RolloutService(a.run, a.runs_dir, a.preset, task_index=load_task_index(a.task_meta))
    if a.cmd == "serve":
        httpd = serve(svc, a.host, a.port)
        print(f"rollout service on http://{a.host}:{a.port} (run {a.run}, preset {svc.preset})", flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        return 0
    if a.cmd == "submit":
        tasks = json.load(open(a.tasks))
        if isinstance(tasks, dict):
            tasks = [f"{d}/{i}" for d, ids in tasks.items() for i in ids]
        print(svc.submit(tasks, a.samples, json.loads(a.policy), a.priority))
    elif a.cmd == "status":
        print(json.dumps(svc.status(a.job, detail=True), indent=1, default=str))
    elif a.cmd == "results":
        print(json.dumps(svc.results(a.job, include=a.include), indent=1, default=str))
    elif a.cmd == "pool":
        print(json.dumps(svc.pool(), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
