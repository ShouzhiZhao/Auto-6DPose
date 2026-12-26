#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export DINOV3_SOURCE="${DINOV3_SOURCE:-$root/.deps_dino}"
if [[ -n ${AUTO6D_CACHE:-} ]];then
    mkdir -pm700 "$AUTO6D_CACHE"
    export TMPDIR="$AUTO6D_CACHE" CUDA_CACHE_PATH="$AUTO6D_CACHE/cuda" TRITON_CACHE_DIR="$AUTO6D_CACHE/triton" XDG_CACHE_HOME="$AUTO6D_CACHE/cache"
fi
# Prefer this installation even if the calling directory contains another SDK.
exec "${PYTHON:-python3}" -B -c '
import sys
sys.path.insert(0, sys.argv.pop(1))
from auto6d.__main__ import main
main()
' "$root" "$@"
