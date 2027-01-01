#!/usr/bin/env bash
# Fetch, score and pack the six fold 1-3 runs of ADR-0015 (`make score-folds`). Free (CPU only).
# The run names come from the logs that `make train-folds` left behind. Finished steps are skipped,
# so the same command can be repeated after an interruption. Aggregates only in the bundle.
# An approved repeat of a crashed run is named by hand: score_folds.sh mm_fold2=<run name> ...
set -euo pipefail

data=${PROSTATEDX_DATA:?}
runs=$data/runs/train
logs=$data/launches/adr0015-attempt2
out=${SCORE_OUT:-$PWD}/scores_folds123.tar.gz
fold0=20261231T035303Z_d1237c1  # the fold 0 pair that ADR-0015 names
stop() { echo "$1" >&2; exit 1; }

[ -f src/prostatedx/evaluate/fusion_nested.py ] || stop "The across-folds scoring (make fusion-nested) is not in this copy of the repo: merge its pull request and git pull first."
[ -z "$(git status --porcelain --untracked-files=no)" ] || stop "Uncommitted changes in the repo: commit or undo them first (git status)."
main=("$runs/img_fold0/$fold0") compare=("$runs/mm_fold0/$fold0")
for d in "${main[@]}" "${compare[@]}"; do [ -f "$d/oof.csv" ] || stop "Missing $d/oof.csv"; done

for a in "$@"; do
  [[ $a =~ ^(mm|img)_fold[123]=[A-Za-z0-9_]+$ ]] || stop "Not <experiment>=<run name>: $a"
done
named=("$@")
run_of() {  # <experiment> -> <experiment>/<run name>, as named by hand or from its launch log
  local name a
  for a in ${named[@]+"${named[@]}"}; do
    [ "${a%%=*}" != "$1" ] || { echo "$1/${a#*=}"; return 0; }
  done
  name=$(sed -n 's/^launching run \([A-Za-z0-9_]*\).*/\1/p' "$logs/$1.log" 2>/dev/null | tail -n 1)
  [ -n "$name" ] || return 1
  echo "$1/$name"
}
mm=() img=()
for k in 1 2 3; do
  mm+=("$(run_of "mm_fold$k")") || stop "No launch of mm_fold$k in $logs: run make train-folds first."
  img+=("$(run_of "img_fold$k")") || stop "No launch of img_fold$k in $logs: run make train-folds first."
done

work=$(mktemp -d "$runs/.folds.XXXXXX")
trap 'rm -rf "$work"' EXIT
bundle=$work/bundle
mkdir -p "$bundle"
for i in 0 1 2; do  # fetch and check all six before the first hour of scoring
  CHECK_ONLY=1 bash "$(dirname "$0")/score_runs.sh" "${mm[$i]}" "${img[$i]}"
done
for i in 0 1 2; do
  echo "Fold $((i + 1)) of 3: ${mm[$i]} and ${img[$i]}"
  SCORE_OUT=$work bash "$(dirname "$0")/score_runs.sh" "${mm[$i]}" "${img[$i]}"
  tar xzf "$work/scores_${mm[$i]%/*}_${mm[$i]#*/}.tar.gz" -C "$bundle"
  main+=("$runs/${img[$i]}") compare+=("$runs/${mm[$i]}")
done

# One official comparison per code version and set of runs: an earlier one is reused.
head=$(git rev-parse HEAD)
nested=
for d in "$data"/runs/fusion_nested/*_"${head:0:7}"; do
  [ -f "$d/metrics.json" ] || continue
  same=1
  grep -Eq '"n_boot": *2000\b' "$d/provenance.json" || same=
  for r in "${main[@]}" "${compare[@]}"; do grep -qF "\"${r#"$runs"/}\"" "$d/metrics.json" || same=; done
  [ -z "$same" ] || nested=$d
done
if [ -n "$nested" ]; then
  echo "Reusing $nested"
  python -m prostatedx.publish "$nested" --results-root "$bundle/results"
else
  python -m prostatedx.evaluate.fusion_nested --run-dir "${main[@]}" --compare-run-dir "${compare[@]}" --out "$work/nested"
  made=("$work"/nested/fusion_nested/*/)
  python -m prostatedx.publish "${made[0]%/}" --results-root "$bundle/results"
  mkdir -p "$data/runs/fusion_nested"  # kept only once the publisher has accepted it
  mv "${made[0]%/}" "$data/runs/fusion_nested/"
fi
tar czf "$out" -C "$bundle" .
echo "Scored and packed: $(basename "$out") in the repo folder."
