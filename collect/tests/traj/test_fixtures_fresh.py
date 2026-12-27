"""Regenerate fixtures with the CURRENT agent code (needs the OSWorld clone) and check they still verify.
Skipped when the clone / its deps are not importable (e.g. on a machine without OSWorld)."""
import os
import subprocess
import sys
import unittest

from tests.traj.common import HERE, TmpCase

OSW = os.environ.get("CUA22_OSWORLD", "/path/to/cua22-local/vmhost/OSWorld")


def _can_run() -> bool:
    if not os.path.isdir(os.path.join(OSW, "mm_agents", "holo")):
        return False
    probe = subprocess.run([sys.executable, "-c", "import PIL, openai"], capture_output=True)
    return probe.returncode == 0


@unittest.skipUnless(_can_run(), "OSWorld clone or PIL/openai not available")
class TestFresh(TmpCase):
    def test_regenerated_logs_verify(self):
        import cua22_traj as T
        out = os.path.join(self.tmp, "fx")
        r = subprocess.run([sys.executable, os.path.join(HERE, "make_fixtures.py"), "--out", out],
                           capture_output=True, text=True, env=dict(os.environ, CUA22_OSWORLD=OSW))
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        for run in ("traj_run_holo", "traj_run_qwen"):
            st = T.ingest(os.path.join(out, run), os.path.join(self.tmp, "st"), source="fresh", split="test",
                          include_incomplete=True)
            self.assertEqual(st["verified_bad"], 0, st)
            self.assertEqual(st["errors"], [])
        self.assertGreaterEqual(st["n_records"], 15)
