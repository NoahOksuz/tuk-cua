#!/usr/bin/env bash
# `ssh <opts> host bash -s` -> run the script locally (the "queue host" of the tests is this machine).
{ [ "${FAKE_SSH_DOWN:-0}" = 1 ] || [ -e "${FAKE_SSH_DOWN_FILE:-/nonexistent}" ]; } && { echo "fake ssh: connection refused" >&2; exit 255; }
exec bash -s
