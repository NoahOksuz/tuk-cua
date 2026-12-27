#!/usr/bin/env bash
# Fake `ssh <opts> user@box bash -s` for the remote role tests: a local bash whose HOME is the fake box home and whose
# environment is scrubbed like a real login (only FAKE_* knobs and CUA22_SKIP_KVM are passed through), so the box-side
# scripts cannot accidentally depend on server-side variables.  `-N` (the tunnel) becomes a long sleep whose PID is recorded
# in $FAKE_TUNNEL_PIDS.  While $FAKE_BOX_DOWN_FILE exists every connection fails like a preempted Spot VM (rc 255).
[ -e "${FAKE_BOX_DOWN_FILE:-/nonexistent}" ] && { echo "fake box ssh: connection timed out" >&2; exit 255; }
for a in "$@"; do
  if [ "$a" = -N ]; then
    [ -n "${FAKE_TUNNEL_PIDS:-}" ] && echo $$ >> "$FAKE_TUNNEL_PIDS"
    exec sleep 1000000
  fi
done
envs=()
while IFS='=' read -r k v; do case $k in FAKE_*|CUA22_SKIP_KVM) envs+=("$k=$v") ;; esac; done < <(env)
exec env -i PATH="$PATH" HOME="${FAKE_BOX_HOME:?}" "${envs[@]}" bash -s
