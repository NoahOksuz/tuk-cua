#!/usr/bin/env bash
# `docker` on the box: used as $DOCKER by the remote role so that remove_labeled / containers_with / count_foreign work
# unchanged. Exit status and output are those of the remote docker; 255/124 = the box did not answer.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
BOX_NAME=${CUA22_BOX_NAME:-gcp}; RUN=${CUA22_RUN_FOR_HOST:-_}
load_host || exit 255
H_exec "exec ${BOX_DOCKER:-docker} $(printf '%q ' "$@")"
