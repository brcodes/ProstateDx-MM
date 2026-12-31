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
out=${SCORE_OUT:-$PWD}/scores_${mm%/*}_${mm##*/}.tar.gz
volume=prostatedx-data

stop() { echo "$1" >&2; exit 1; }
# Written at the end of training; without them the run is unfinished or half copied.
complete() { [ -f "$1/oof.csv" ] && [ -f "$1/timing.json" ] && [ -f "$1/checkpoints/last.ckpt" ]; }
head=$(git rev-parse HEAD)
scored() {  # <run folder> <exp/run>: metrics.json is from this code, full bootstrap, against that run
  [ -f "$1/metrics.json" ] && grep -Eq "\"a\": *\"$2\"" "$1/metrics.json" \
    && grep -Eq "\"git_sha\": *\"$head\"" "$1/metrics.json" \
    && grep -Eq "\"n_boot\": *2000\b" "$1/metrics.json" && echo "Reusing $1/metrics.json"
}

# Everything that could stop the last step is checked before the first one.
[ -z "$(git status --porcelain --untracked-files=no)" ] || stop "Uncommitted changes in the repo: commit or undo them first (git status)."
for run in "$@"; do
  [ -f "$runs/$run/fusion_check.json" ] || stop "No fusion_check.json for $run: run make fusion-check RUNS=runs/train/$run"
done
mkdir -p "$runs" "$curves"
tmp=$(mktemp -d "$runs/.score.XXXXXX")
trap 'rm -rf "$tmp"' EXIT

for run in "$mm" "$img"; do
  exp=${run%/*} name=${run#*/}
  if [ ! -d "$runs/$run" ]; then  # fetched aside and moved, so a broken download leaves nothing
    mkdir -p "$tmp/fetch" "$runs/$exp"
    modal volume get "$volume" "runs/train/$run" "$tmp/fetch/"
    complete "$tmp/fetch/$name" || stop "$run has not finished on Modal: repeat this command when it has."
    mv "$tmp/fetch/$name" "$runs/$exp/"
    rm -f "$curves/${name}_$exp.db"
  fi
  complete "$runs/$run" || stop "$runs/$run is an incomplete copy: move that folder away, then repeat this command."
  if [ ! -f "$curves/${name}_$exp.db" ]; then
    modal volume get "$volume" "mlflow/modal/${name}_$exp.db" "$tmp/"
    mv "$tmp/${name}_$exp.db" "$curves/"
  fi
done

for run in "$mm" "$img"; do  # a run that may not be published is refused now, not after an hour
  python -m prostatedx.publish "$runs/$run" --results-root "$tmp/check" --dry-run
done
[ -z "${CHECK_ONLY:-}" ] || { echo "Fetched and checked: $mm $img"; exit 0; }  # used by score_folds.sh
scored "$runs/$mm" "$img" || python -m prostatedx.evaluate.fold --run-dir "$runs/$mm" --compare "$runs/$img"
scored "$runs/$img" "$mm" || python -m prostatedx.evaluate.fold --run-dir "$runs/$img" --compare "$runs/$mm"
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
