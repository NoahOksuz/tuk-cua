"""Tiny client for the rollout HTTP API (stdlib only)."""
from __future__ import annotations

import json
import time
import urllib.request
from typing import Any, Dict, Iterator, List, Optional


class RolloutClient:
    def __init__(self, url: str = "http://127.0.0.1:8765"):
        self.url = url.rstrip("/")

    def _req(self, method: str, path: str, body: Optional[Dict[str, Any]] = None, timeout: float = 120.0) -> Any:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.url + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"{e.code}: {e.read().decode()}") from None

    def submit(self, tasks: List[Any], samples: int = 1, policy: Optional[Dict[str, Any]] = None, **kw: Any) -> str:
        return self._req("POST", "/v1/rollouts", {"tasks": tasks, "samples": samples, "policy": policy or {}, **kw})["job"]

    def status(self, job: str, detail: bool = False) -> Dict[str, Any]:
        return self._req("GET", f"/v1/rollouts/{job}" + ("?detail=1" if detail else ""))

    def wait(self, job: str, timeout: float = 3600.0) -> Dict[str, Any]:
        return self._req("GET", f"/v1/rollouts/{job}?wait={timeout}", timeout=timeout + 30)

    def results(self, job: str, since: int = 0, include: str = "reward", wait: float = 0.0) -> Dict[str, Any]:
        return self._req("GET", f"/v1/rollouts/{job}/results?since={since}&include={include}&wait={wait}",
                         timeout=wait + 60)

    def iter_finished(self, job: str, include: str = "reward", poll: float = 20.0) -> Iterator[Dict[str, Any]]:
        cur = 0
        while True:
            out = self.results(job, cur, include, wait=poll)
            for it in out["items"]:
                yield it
            cur = out["next"]
            if not out["items"] and self.status(job)["state"] in ("done", "cancelled"):
                return

    def cancel(self, job: str) -> Dict[str, Any]:
        return self._req("DELETE", f"/v1/rollouts/{job}")

    def pool(self) -> Dict[str, Any]:
        return self._req("GET", "/v1/pool")

    def scale(self, machine: str, vms: Any, drain: bool = False) -> Dict[str, Any]:
        return self._req("POST", "/v1/pool/scale", {"machine": machine, "vms": vms, "drain": drain})

    def pause(self, drain: bool = False) -> Dict[str, Any]:
        return self._req("POST", "/v1/pool/pause", {"drain": drain})

    def resume(self, vms: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return self._req("POST", "/v1/pool/resume", {"vms": vms})
