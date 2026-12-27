"""The container-labelling shim (lib/pysite/sitecustomize.py) against the REAL docker SDK, without a docker daemon:
ContainerCollection.create is called with a mock API client and we look at what would be sent to the daemon.

    python -m unittest tests.test_sitecustomize     (needs the `docker` python package; skipped otherwise)
"""
import json
import os
import subprocess
import sys
import unittest

ORCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PYSITE = os.path.join(ORCH, "lib", "pysite")

PROBE = r'''
import json, sys
from unittest import mock
import docker
from docker.models.containers import ContainerCollection
api = mock.MagicMock()
api._version = "1.45"
api.create_container.return_value = {"Id": "abc123"}
api.inspect_container.return_value = {"Id": "abc123", "Config": {}}
client = mock.MagicMock()
client.api = api
coll = ContainerCollection(client=client)
call = lambda **kw: coll.create("happysixd/osworld-docker", **kw)
out = {"patched": bool(getattr(ContainerCollection, "_cua22_labelled", False))}
for name, kw in (("none", {}), ("dict", {"labels": {"mine": "1", "cua22.run": "evil"}}), ("list", {"labels": ["x", "y"]})):
    api.create_container.reset_mock()
    try:
        call(**kw)
    except Exception:
        pass
    out[name] = api.create_container.call_args.kwargs.get("labels")
# the OSWorld provider's cap_add retry path creates twice: both must be labelled
api.create_container.reset_mock()
for _ in range(2):
    try:
        call(cap_add=["NET_ADMIN"], detach=True)
    except Exception:
        pass
out["calls_labelled"] = [c.kwargs.get("labels", {}).get("cua22.worker") for c in api.create_container.call_args_list]
print(json.dumps(out))
'''


def run_probe(env_extra, pythonpath=PYSITE):
    env = dict(os.environ, **env_extra)
    env["PYTHONPATH"] = pythonpath
    py = os.environ.get("CUA22_TEST_PYTHON") or "/path/to/cua22-local/vmhost/.venv/bin/python"
    if not os.path.exists(py):
        py = sys.executable
    r = subprocess.run([py, "-c", PROBE], env=env, capture_output=True, text=True, timeout=60)
    return r


def have_docker_sdk():
    py = os.environ.get("CUA22_TEST_PYTHON") or "/path/to/cua22-local/vmhost/.venv/bin/python"
    if not os.path.exists(py):
        py = sys.executable
    return subprocess.run([py, "-c", "import docker"], capture_output=True).returncode == 0


@unittest.skipUnless(have_docker_sdk(), "docker python SDK not installed")
class SiteCustomizeTest(unittest.TestCase):
    def test_labels_added_to_every_create(self):
        r = run_probe({"CUA22_CONTAINER_LABELS": "cua22.managed=1,cua22.run=r1,cua22.machine=laptop,cua22.worker=laptop.42,cua22.batch=b007"})
        self.assertEqual(r.returncode, 0, r.stderr)
        out = json.loads(r.stdout.strip().splitlines()[-1])
        self.assertTrue(out["patched"])
        want = {"cua22.managed": "1", "cua22.run": "r1", "cua22.machine": "laptop", "cua22.worker": "laptop.42",
                "cua22.batch": "b007"}
        self.assertEqual(out["none"], want)
        self.assertEqual(out["dict"], dict(want, mine="1"), "ours win on conflict, others are kept")
        self.assertEqual(out["list"], dict(want, x="", y=""))
        self.assertEqual(out["calls_labelled"], ["laptop.42", "laptop.42"])

    def test_inert_without_env(self):
        r = run_probe({"CUA22_CONTAINER_LABELS": ""})
        self.assertEqual(r.returncode, 0, r.stderr)
        out = json.loads(r.stdout.strip().splitlines()[-1])
        self.assertFalse(out["patched"])
        self.assertIsNone(out["none"])

    def test_no_pythonpath_no_patch(self):
        r = run_probe({"CUA22_CONTAINER_LABELS": "cua22.managed=1"}, pythonpath="")
        out = json.loads(r.stdout.strip().splitlines()[-1])
        self.assertFalse(out["patched"])


if __name__ == "__main__":
    unittest.main()
