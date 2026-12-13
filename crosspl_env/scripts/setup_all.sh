#!/usr/bin/env bash
# One-shot setup: upstream clone -> GSL build -> 484-task set -> frozen split (sha-verified) -> gold
# gate -> no-op audit.
# Run with the interpreter you will grade with (Python 3.10 + numpy recommended; set
# CROSSPL_GRADER_PYTHON to point at it otherwise).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=${PYTHON:-python3}
bash "$ROOT/scripts/fetch_upstream.sh"
bash "$ROOT/scripts/build_gsl.sh"
"$PY" "$ROOT/scripts/build_tasks.py"
"$PY" "$ROOT/scripts/build_split.py"
"$PY" "$ROOT/scripts/verify_gold.py" --jobs "${JOBS:-16}"
"$PY" "$ROOT/scripts/verify_gold.py" --noop-audit --jobs "${JOBS:-16}"
echo "[setup] done"
