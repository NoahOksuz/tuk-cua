#!/usr/bin/env bash
# runners/run_cua22_agent_api.sh (holo4-27b-api preset, 2026-12-05): argument contract with a stub python and a stub
# run_cua22_agent.sh. No VMs, no network.   bash tests/test_runner_api.sh
cd "$(dirname "$0")/.." || exit 1
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
PASS=0; FAIL=0
ok()   { PASS=$((PASS + 1)); printf '  ok   %s\n' "$1"; }
bad()  { FAIL=$((FAIL + 1)); printf '  FAIL %s\n' "$1"; }
has()  { grep -qxF -- "$2" "$T/argv" && ok "$1" || bad "$1 (missing '$2')"; }
mkdir -p "$T/os/scripts/python" "$T/bin"
cp runners/run_cua22_agent_api.sh "$T/bin/"
printf '#!/usr/bin/env bash\nprintf "%%s\\n" "$@" > "%s/argv"; echo "URL=$OPENAI_BASE_URL" >> "%s/argv"\n' "$T" "$T" > "$T/py"
printf '#!/usr/bin/env bash\necho "DELEGATED $*" > "%s/argv"\n' "$T" > "$T/bin/run_cua22_agent.sh"
chmod +x "$T/py" "$T/bin/"*.sh
R() { OSWORLD_DIR=$T/os PYTHON=$T/py "$T/bin/run_cua22_agent_api.sh" "$@"; }

echo "### holo4-27b-api preset"
OPENAI_BASE_URL=http://127.0.0.1:18083/v1 R holo4-27b-api meta.json /res 4 --max_steps 30 --settle_after_reset 20; rc=$?
[ $rc = 0 ] && ok "runs (rc 0)" || bad "rc $rc"
has "holo agent" "holo"; has "model = preset name" "holo4-27b-api"; has "T 0.8" "0.8"; has "top_p 0.95" "0.95"
has "top_k 20" "20"; has "thinking on" "true"; has "3 images" "3"; has "protocol P final step" "none"
has "protocol P infeasible rule" "h_marker_anywhere"; has "endpoint passed through" "URL=http://127.0.0.1:18083/v1"
has "extra args appended (step cap wins)" "30"
[ "$(grep -n -xF -- --max_steps "$T/argv" | tail -1 | cut -d: -f1)" -gt "$(grep -n -xF -- 50 "$T/argv" | head -1 | cut -d: -f1)" ] \
  && ok "extra --max_steps comes after the default 50" || bad "extra --max_steps order"

echo "### wrong endpoint refused"
rm -f "$T/argv"
OPENAI_BASE_URL=http://127.0.0.1:18082/v1 R holo4-27b-api meta.json /res 4 2>/dev/null; rc=$?
[ $rc = 2 ] && [ ! -e "$T/argv" ] && ok "local teacher port refused (rc 2, nothing started)" || bad "rc $rc"

echo "### other presets delegated unchanged"
R holo4-27b meta.json /res 3 --x y; grep -qxF "DELEGATED holo4-27b meta.json /res 3 --x y" "$T/argv" && ok "delegated to run_cua22_agent.sh" || bad "delegation: $(cat "$T/argv")"

echo "runner_api: $PASS passed, $FAIL failed"
[ $FAIL = 0 ]
