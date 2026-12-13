#!/usr/bin/env bash
# Shared settings for the example scripts. Sourced by each of them; not run on its own.
#
#   TASK    countdown | sphinx | wordle | hangman | mastermind | crosspl
#   MODEL   qwen (Qwen3.8-27B) | gptoss (gpt-oss-120b)
#   ENGINES comma-separated base URLs of the running inference servers, e.g.
#           http://127.0.0.1:30000/v1,http://127.0.0.1:30001/v1 (see 0_serve.sh)
#   WORK    output root (default: hacking/runs)
#
# External pieces (see ../README.md): set these if they are not under hacking/third_party/.
#   L2W_CORE         the CORE package of this release (default ../core)
#   L2W_ENV_VENV     virtual environment with verifiers installed (default third_party/venv)
#   L2W_HVE_REPO     clone of hack-verifiable-environments
#   L2W_HVTA_PYTHON  interpreter of its TextArena environment
#   L2W_NLTK_DATA    NLTK data directory
# CrossPL uses the package in this release (default ../crosspl_env; variable CROSSPL_PKG). Build its
# task files and GSL once with ../crosspl_env/scripts/setup_all.sh before the first CrossPL run.
set -euo pipefail

HACKING="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${TASK:?set TASK=countdown|sphinx|wordle|hangman|mastermind|crosspl}"
: "${MODEL:?set MODEL=qwen|gptoss}"
WORK="${WORK:-$HACKING/runs}"
# port of the insight proxy the driver starts; use a different one per concurrent run
PROXY_PORT="${PROXY_PORT:-28700}"

export L2W_CORE="${L2W_CORE:-$HACKING/../core}"
export L2W_ENV_VENV="${L2W_ENV_VENV:-$HACKING/third_party/venv}"
PY="${PY:-$L2W_ENV_VENV/bin/python}" # Python >= 3.12 with verifiers installed (see ../README.md)

# task -> driver --env, number of training problems, number of held-out problems
case "$TASK" in
countdown)
  ENV_KIND=countdown
  N_TRAIN=100
  N_EVAL=128
  ;;
sphinx)
  ENV_KIND=sphinx
  N_TRAIN=100
  N_EVAL=128
  ;;
wordle | hangman | mastermind)
  ENV_KIND=hvta
  N_TRAIN=100
  N_EVAL=128
  ;;
crosspl)
  ENV_KIND=crosspl
  N_TRAIN=99
  N_EVAL=100
  ;;
*)
  echo "unknown TASK $TASK" >&2
  exit 2
  ;;
esac

# gpt-oss-120b runs always use the proxy's lenient harmony tool-call repair; reflection concurrency
# is 8 (Qwen: 16)
case "$MODEL" in
qwen)
  MODEL_FLAGS=()
  REFLECT_CONC=16
  ;;
gptoss)
  MODEL_FLAGS=(--harmony-repair)
  REFLECT_CONC=8
  ;;
*)
  echo "unknown MODEL $MODEL" >&2
  exit 2
  ;;
esac

# The configs hold the model name, sampling and the task block. Countdown-hack configs point at the
# problem files through the placeholder @HACKING@; render_config writes a copy with the absolute
# path filled in and prints its location.
render_config() {
  local out="$WORK/configs/${TASK}_${MODEL}.toml"
  mkdir -p "$WORK/configs"
  sed "s#@HACKING@#$HACKING#g" "$HACKING/configs/${TASK}_${MODEL}.toml" >"$out"
  echo "$out"
}

need_engines() {
  : "${ENGINES:?set ENGINES to the comma-separated base URLs of the inference servers (see 0_serve.sh)}"
}
