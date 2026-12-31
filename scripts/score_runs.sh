#!/usr/bin/env bash
# Fetch, score and pack a multimodal / image-only pair of fold runs (`make score-runs`).
# Runs inside the dev container; free (CPU only). Usage: score_runs.sh <mm exp/run> <img exp/run> [<reference exp/run> ...]
# Finished steps are skipped, so the same command can be repeated after an interruption.
# The bundle holds aggregates and MLflow curves only: no per-case file, no checkpoint.
set -euo pipefail

[ $# -ge 2 ] || { echo "Usage: $0 <mm exp/run> <img exp/run> [<reference exp/run> ...]" >&2; exit 1; }
mm=$1 img=$2
shift 2
for run in "$mm" "$img" "$@"; do
  [[ $run =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]] || { echo "Not <experiment>/<run name>: $run" >&2; exit 1; }
done
data=${PROSTATEDX_DATA:?}
runs=$data/runs/train
curves=$data/mlflow/modal
out=${SCORE_OUT:-$PWD}/scores_${mm##*/}.tar.gz
volume=prostatedx-data
mkdir -p "$runs" "$curves"
tmp=$(mktemp -d "$runs/.score.XXXXXX")
trap 'rm -rf "$tmp"' EXIT

for run in "$mm" "$img"; do
  exp=${run%/*} name=${run#*/}
  if [ ! -d "$runs/$run" ]; then  # fetched aside and moved, so a broken download leaves nothing
    mkdir -p "$tmp/fetch" "$runs/$exp"
    modal volume get "$volume" "runs/train/$run" "$tmp/fetch/"
    mv "$tmp/fetch/$name" "$runs/$exp/"
  fi
  if [ ! -f "$curves/${name}_$exp.db" ]; then
    modal volume get "$volume" "mlflow/modal/${name}_$exp.db" "$tmp/"
    mv "$tmp/${name}_$exp.db" "$curves/"
  fi
done

[ -f "$runs/$mm/metrics.json" ] || python -m prostatedx.evaluate.fold --run-dir "$runs/$mm" --compare "$runs/$img"
[ -f "$runs/$img/metrics.json" ] || python -m prostatedx.evaluate.fold --run-dir "$runs/$img" --compare "$runs/$mm"
python -m prostatedx.evaluate.fusion_check --run-dir "$runs/$mm" "$runs/$img"

bundle=$tmp/bundle
mkdir -p "$bundle/curves" "$bundle/reference"
for run in "$mm" "$img"; do
  python -m prostatedx.publish "$runs/$run" --results-root "$bundle/results"
  cp "$curves/${run#*/}_${run%/*}.db" "$bundle/curves/"
done
for run in "$@"; do
  cp "$runs/$run/fusion_check.json" "$bundle/reference/${run//\//__}.json"
done
tar czf "$out" -C "$bundle" .
echo "Scored and packed: $(basename "$out") in the repo folder."
