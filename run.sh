#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

if [[ $# -lt 1 ]]; then
  echo "Usage: ./run.sh <entry> [args...]"
  echo "Examples:"
  echo "  ./run.sh pipeline --pipeline-cfg configs/pipeline.json"
  echo "  ./run.sh experiments/tune_pipeline_cv.py --config configs/cv_run.json --output-dir assets/cv_tune"
  echo "  ./run.sh experiments/round17_retain_k_sweep.py --datasets dataset_v0 --retain-k 1 2 3 --output-root assets/retain_k_sweep"
  exit 1
fi

ENTRY="$1"
shift
ADD_OUTPUT_ARG=false

if [[ "$ENTRY" == "pipeline" ]]; then
  ENTRY="experiments/run_pipeline.py"
  OUT_PREFIX="pipeline_experiment"
  ADD_OUTPUT_ARG=true
else
  OUT_PREFIX="$(basename "$ENTRY" .py)"
fi

timestamp="$(date +%Y%m%d_%H%M%S)"
out_dir="$ROOT_DIR/assets/${OUT_PREFIX}_${timestamp}"
mkdir -p "$out_dir"

echo "Starting run: $ENTRY"
echo "Output dir: $out_dir"

EXTRA_ARGS=()
if [[ "$ADD_OUTPUT_ARG" == "true" && " $* " != *" --output-dir "* ]]; then
  EXTRA_ARGS+=(--output-dir "$out_dir")
fi

PIPELINE_OUTPUT_DIR="$out_dir" \
  python "$ENTRY" "${EXTRA_ARGS[@]}" "$@"
