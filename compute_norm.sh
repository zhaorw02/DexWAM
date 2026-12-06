#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
python scripts/compute_norm.py --root TODO \
 --task your_task --qpos-repr absolute --output TODO "$@"
