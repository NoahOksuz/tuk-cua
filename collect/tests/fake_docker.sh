#!/usr/bin/env bash
# Fake `docker` CLI for the orchestration tests: containers are directories under $FAKE_DOCKER_DIR/c/<id>/.
# Supports the subset the orchestration uses: ps [-a] [-q] [--filter label=K=V|ancestor=IMG]..., rm [-f] [-v] ID...,
# run -d [--label K=V]... [--name N] IMAGE [cmd], and `create`-like `fake_add_foreign` helper for tests.
D=${FAKE_DOCKER_DIR:?FAKE_DOCKER_DIR}/c
mkdir -p "$D"
cmd=${1:-}; shift || true
case $cmd in
  ps)
    quiet=0; filters=()
    while [ $# -gt 0 ]; do
      case $1 in
        -q|-aq|-qa) quiet=1 ;;
        -a) ;;
        --filter) filters+=("$2"); shift ;;
        --format) shift ;;
      esac
      shift
    done
    for dir in "$D"/*/; do
      [ -d "$dir" ] || continue
      id=$(basename "$dir"); ok=1
      for f in "${filters[@]}"; do
        case $f in
          label=*) grep -qxF -- "${f#label=}" "$dir/labels" 2>/dev/null || ok=0 ;;
          ancestor=*) [ "$(cat "$dir/image")" = "${f#ancestor=}" ] || ok=0 ;;
        esac
      done
      [ $ok = 1 ] && { [ $quiet = 1 ] && echo "$id" || echo "$id $(cat "$dir/image")"; }
    done | sort ;;
  rm)
    while [ $# -gt 0 ]; do case $1 in -*) ;; *) rm -rf "$D/$1" ;; esac; shift; done ;;
  stop) ;;
  run)
    labels=(); image=""
    while [ $# -gt 0 ]; do
      case $1 in
        -d) ;;
        --label) labels+=("$2"); shift ;;
        --name) shift ;;
        -*) ;;
        *) [ -z "$image" ] && image=$1 ;;
      esac
      shift
    done
    id=$(head -c 6 /dev/urandom | od -An -tx1 | tr -d ' \n')
    mkdir -p "$D/$id"; printf '%s\n' "${labels[@]}" > "$D/$id/labels"; echo "$image" > "$D/$id/image"
    echo "$id" ;;
  *) echo "fake docker: unsupported: $cmd $*" >&2; exit 1 ;;
esac
