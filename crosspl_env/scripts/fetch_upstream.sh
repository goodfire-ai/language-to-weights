#!/usr/bin/env bash
# Clone the official CrossPL repo at the exact commit we vendored (never edited). Needs
# outbound git access.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
DST=$ROOT/vendor/crosspl
COMMIT=7b7c94f8abdc41264e2d969a929e7a622905fea8
if [ -d "$DST/.git" ]; then
  echo "[fetch] $DST exists"
else
  mkdir -p "$ROOT/vendor"
  git clone --quiet https://github.com/newxzh/crosspl.git "$DST"
fi
git -C "$DST" fetch --quiet origin "$COMMIT" 2>/dev/null || true
git -C "$DST" checkout --quiet "$COMMIT"
n=$(ls "$DST/PolyBench/FFI_Bench"/FFI_*.json | wc -l)
[ "$n" = 522 ] || {
  echo "expected 522 FFI task files, found $n"
  exit 1
}
echo "[fetch] crosspl @ $(git -C "$DST" rev-parse --short HEAD): $n FFI tasks"
