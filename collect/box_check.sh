#!/usr/bin/env bash
# box_check.sh [host]   read-only readiness report of a VM host driven by the remote role (default: gcp).
# Run on the SERVER. Exit status 1 if anything needed is missing. Starts nothing, changes nothing on the box.
# Playwright (2026-12-04): OSWorld's Chrome setup steps and several checkers drive Chrome through Playwright, whose bundled node
# driver needs libatomic.so.1. gcpb/gcpc lacked libatomic1 (Dec 3): every such task failed or scored a silent 0 while all other
# checks passed. So we check the library AND that the venv's Playwright driver really starts (a few seconds, no browser).
set -u
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/lib/common.sh"
BOX_NAME=${1:-gcp}; RUN=_
load_host || exit 1
BAD=0
chk() { local what=$1 out; shift; if out=$("$@" 2>&1); then printf '  ok    %-34s %s\n' "$what" "$(head -c 150 <<<"$out" | tr '\n' ' ')"; else printf '  FAIL  %-34s %s\n' "$what" "$(head -c 150 <<<"$out" | tr '\n' ' ')"; BAD=1; fi; }
echo "box $BOX_NAME = $BOX_USER@$BOX_ADDR (key $BOX_KEY, vmhost ~/$BOX_VMHOST_REL, cap $BOX_CAP, default $BOX_DEFAULT_VMS VMs)"
chk "ssh" H_exec 'echo "$(hostname) $(uname -r) up $(uptime -p)"'
chk "cpu / memory" H_exec 'echo "$(nproc) vCPU, $(free -g | awk "/Mem/{print \$2}") GB RAM, swap $(free -g | awk "/Swap/{print \$2}") GB"'
chk "/dev/kvm usable" H_exec 'test -c /dev/kvm && test -w /dev/kvm && echo present+writable'
chk "docker (no sudo)" H_exec "timeout 30 $BOX_DOCKER ps -q | wc -l | sed 's/^/running containers: /'"
chk "osworld image" H_exec "$BOX_DOCKER image inspect happysixd/osworld-docker --format '{{.Id}}' | cut -c1-19"
chk "vm image (qcow2)" H_exec "f=\"$BH/$BOX_VMHOST_REL/OSWorld/docker_vm_data/Ubuntu.qcow2\"; test -r \"\$f\" && ls -laL \"\$f\" | awk '{print \$5\" bytes\"}'"
chk "venv imports" H_exec "cd \"$BH/$BOX_VMHOST_REL/OSWorld\" && ../.venv/bin/python -c 'import desktop_env, mm_agents.holo.agent, mm_agents.qwen35.agent, docker; print(\"desktop_env, holo, qwen35, docker ok\")'"
read -r -d '' LIBATOMIC_SH <<'EOS'
p=$( (ldconfig -p 2>/dev/null || /sbin/ldconfig -p 2>/dev/null) | awk '/libatomic\.so\.1 /{print $NF; exit}')
[ -z "$p" ] && for f in /usr/lib/x86_64-linux-gnu/libatomic.so.1 /lib/x86_64-linux-gnu/libatomic.so.1 /usr/lib64/libatomic.so.1; do [ -e "$f" ] && { p=$f; break; }; done
if [ -n "$p" ]; then echo "$p"; else echo "libatomic.so.1 missing: Playwright's node driver cannot start (fix: sudo apt-get install -y libatomic1)"; exit 1; fi
EOS
read -r -d '' PLAYWRIGHT_SH <<'EOS'
cd "$HOME/__VMHOST__/OSWorld" || exit 1
out=$(timeout 60 ../.venv/bin/python -c 'import importlib.metadata as m; from playwright.sync_api import sync_playwright; p = sync_playwright().start(); p.stop(); print("driver started and stopped (playwright %s)" % m.version("playwright"))' 2>&1); rc=$?
if [ $rc = 0 ]; then echo "$out" | tail -n 1; else [ $rc = 124 ] && echo "timeout after 60 s;"; echo "$out" | grep -m1 -iE 'libatomic|error' || echo "$out" | tail -n 1; exit 1; fi
EOS
PLAYWRIGHT_SH=${PLAYWRIGHT_SH//__VMHOST__/$BOX_VMHOST_REL}
chk "libatomic.so.1 (playwright node)" H_exec "$LIBATOMIC_SH"
chk "playwright driver starts (venv)" H_exec "$PLAYWRIGHT_SH"
chk "runner wrapper + script" H_exec "test -x \"$BH/$BOX_VMHOST_REL/cua22_scripts/run_cua22_agent.sh\" && test -f \"$BH/$BOX_VMHOST_REL/OSWorld/scripts/python/run_multienv_holo.py\" && echo present"
chk "rsync/setsid/nohup" H_exec 'command -v rsync setsid nohup | tr "\n" " "'
chk "disk free (home)" H_exec 'df -BG --output=avail "$HOME" | tail -1 | tr -d " "'
chk "orchestration lib on the box" H_exec "if [ -f \"$BH/$BOX_ORCH_REL/lib/remote_ctl.sh\" ]; then echo synced; else echo 'not synced yet (the worker syncs it at start; fine)'; fi"
VU=${CUA22_BOX_VLLM_URL:-${BOX_VLLM_URL:-http://127.0.0.1:18080/v1}}
chk "vLLM as seen from the box" H_exec "out=\$(curl -sf --max-time 8 $VU/models | grep -o '\"id\":\"[^\"]*\"' | grep -v modelperm | head -3 | tr '\n' ' '); [ -n \"\$out\" ] && echo \"\$out\" || { echo 'nothing answers on $VU (reverse tunnel: tunnel.sh $BOX_NAME; or vllm= in hosts.conf)'; false; }"
chk "leftover cua22 containers" H_exec "n=\$($BOX_DOCKER ps -aq --filter label=cua22.managed=1 | wc -l); echo \"\$n labelled\"; test \"\$n\" = 0"
chk "foreign osworld containers" H_exec "n=\$($BOX_DOCKER ps -q --filter ancestor=happysixd/osworld-docker | wc -l); echo \"\$n running\"; test \"\$n\" = 0"
chk "no login to the server from the box" H_exec "ls ~/.ssh 2>/dev/null | grep -vE '^(authorized_keys|known_hosts.*)\$' | tr '\n' ' ' | sed 's/^\$/(no private keys)/'"
[ "$BAD" = 0 ] && echo "box ready" || { echo "box NOT ready"; exit 1; }
