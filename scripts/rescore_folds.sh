#!/usr/bin/env bash
# Rescore the development folds on the service's crop and pack the aggregates
# (`make rescore-folds`). Free, CPU only. Usage: rescore_folds.sh <workers> <run folder> ...
# A trial on 6 studies per fold comes first, so a problem shows within minutes, not hours.
# Finished studies are kept: the same command can be repeated after an interruption.
set -euo pipefail

data=${PROSTATEDX_DATA:?}
out=${SCORE_OUT:-$PWD}/rescore_folds.tar.gz
stop() { echo "$1" >&2; exit 1; }
workers=$1
shift
[ -z "$(git status --porcelain --untracked-files=no)" ] || stop "Uncommitted changes in the repo: commit or undo them first (git status)."
for d in "$@"; do
  for f in oof.csv provenance.json metrics.json checkpoints/last.ckpt; do [ -f "$d/$f" ] || stop "Missing $d/$f"; done
done

mkdir -p "$data/runs"
work=$(mktemp -d "$data/runs/.rescore.XXXXXX")
trap 'rm -rf "$work"' EXIT
echo "Trial on 6 studies per fold (a few minutes) ..."
python -m prostatedx.evaluate.rescore --run-dir "$@" --workers "$workers" --experiment scratch --limit 6 --n-boot 20 --out "$work/trial"
rm -rf "$work/trial"
echo "Trial passed. All development studies now; keep the Mac awake and do not pull or edit the repo meanwhile."
python -m prostatedx.evaluate.rescore --run-dir "$@" --workers "$workers" --out "$work/made"
made=("$work"/made/rescore_service_crop/*/)
python -m prostatedx.publish "${made[0]%/}" --results-root "$work/bundle/results"
mkdir -p "$data/runs/rescore_service_crop"  # kept only once the publisher has accepted it
mv "${made[0]%/}" "$data/runs/rescore_service_crop/"
tar czf "$out" -C "$work/bundle" .
echo "Rescored and packed: $(basename "$out") in the repo folder."
