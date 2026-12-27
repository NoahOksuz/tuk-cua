#!/usr/bin/env bash
# Install the tuk-cua evaluation harness into an OSWorld checkout (tested at the commit in status.txt).
#   bash eval/osworld/install.sh /path/to/OSWorld
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OSW=${1:?usage: install.sh /path/to/OSWorld}
cp -r "$HERE/holo" "$HERE/qwen35" "$OSW/mm_agents/"
cp "$HERE/lib_run_single_cua22.py" "$OSW/"
cp "$HERE/run_multienv_holo.py" "$OSW/scripts/python/"
mkdir -p "$OSW/tests/cua22" && cp "$HERE"/cua22/*.py "$OSW/tests/cua22/"
# loopback-only VM ports for the docker provider (+ a small change to the EvoCUA runner)
(cd "$OSW" && git apply --check "$HERE/osworld_tracked.diff" && git apply "$HERE/osworld_tracked.diff") \
  || echo "note: osworld_tracked.diff did not apply cleanly (already applied, or a different OSWorld commit)"
echo "installed into $OSW"
