#!/usr/bin/env python
"""Rewrite the absolute host paths inside a task set after copying it to another machine.

Task files reference host-side files by absolute path (config upload_file local_path,
evaluator local_file gold paths, oracle.json state maps, vm_oracle uploads). Generation records
its root in <root>/GENERATED_ROOT; this script replaces that prefix with the new location in
every tasks/**/task.json, tasks/**/oracle.json and osworld/examples/**/*.json.

  rsync -a server:cua22/data/tasks/v1/ /path/to/cua22-local/data/tasks/v1/
  python scripts/relocate.py --root /path/to/cua22-local/data/tasks/v1
"""
import argparse
import glob
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="the task-set directory in its new location")
    ap.add_argument("--from", dest="old", default="", help="old root (default: read GENERATED_ROOT)")
    a = ap.parse_args()
    new = os.path.abspath(os.path.expanduser(a.root))
    marker = os.path.join(new, "GENERATED_ROOT")
    old = a.old or open(marker).read().strip()
    if old.rstrip("/") == new.rstrip("/"):
        print("already at", new)
        return
    old_q, new_q = json.dumps(old.rstrip("/"))[1:-1], json.dumps(new.rstrip("/"))[1:-1]
    files = (glob.glob(os.path.join(new, "tasks", "*", "*", "task.json")) + glob.glob(os.path.join(new, "tasks", "*", "*", "oracle.json"))
             + glob.glob(os.path.join(new, "osworld", "examples", "*", "*.json")))
    n = 0
    for p in files:
        with open(p) as f:
            s = f.read()
        s2 = s.replace(old_q + "/", new_q + "/")
        if s2 != s:
            with open(p + ".tmp", "w") as f:
                f.write(s2)
            os.replace(p + ".tmp", p)
            n += 1
    with open(marker, "w") as f:
        f.write(new + "\n")
    print(f"rewrote {n}/{len(files)} files: {old} -> {new}")


if __name__ == "__main__":
    main()
