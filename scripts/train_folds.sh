#!/usr/bin/env bash
# Launch the six fold 1-3 runs of ADR-0015 side by side on Modal (`make train-folds`). PAID.
# Without --confirm-cost it only prints the estimate. Each run is launched once: a log that shows
# a launch makes this script refuse to start anything, because a repeat needs B's approval.
# Runs are detached, so they go on if this Mac disconnects.
set -euo pipefail

exps=(mm_fold1 img_fold1 mm_fold2 img_fold2 mm_fold3 img_fold3)
logs=${PROSTATEDX_DATA:?}/launches/adr0015
stop() { echo "$1" >&2; exit 1; }
launched() { grep -q "^launching run" "$logs/$1.log" 2>/dev/null; }

python - "${exps[@]}" <<'PY'
import sys

from prostatedx.train.run import compose_config, plan_cost

plans = [plan_cost(compose_config(e, [])) for e in sys.argv[1:]]
for name, p in zip(sys.argv[1:], plans, strict=True):
    print(f"{name}: ~{p.gpu_hours:.2f} GPU-h, ~${p.usd:.2f}, timeout {p.timeout_s} s")
print(f"Total: ~{sum(p.gpu_hours for p in plans):.1f} GPU-h, ~${sum(p.usd for p in plans):.2f} at list rates")
PY
[ "${1:-}" = --confirm-cost ] || { echo "Estimate only, nothing launched."; exit 0; }

[ -z "$(git status --porcelain --untracked-files=no)" ] || stop "Uncommitted changes in the repo: commit or undo them first (git status)."
mkdir -p "$logs"
for e in "${exps[@]}"; do
  ! launched "$e" || stop "$e was already launched ($logs/$e.log). Nothing started."
done
mkdir "$logs/.lock" 2>/dev/null || stop "Another launch is in progress, or one was cut off ($logs/.lock). Nothing started: check the Modal dashboard first."
trap 'rmdir "$logs/.lock"' EXIT

launch() {
  modal run --detach infra/modal_app.py::train --experiment="$1" --no-dry-run --confirm-cost > "$logs/$1.log" 2>&1 &
  pids+=($!)
}
pids=()
# The first run builds the image and proves the login; the others start once it is launched.
launch "${exps[0]}"
echo "Building the image and starting ${exps[0]} ..."
until launched "${exps[0]}"; do
  if ! kill -0 "${pids[0]}" 2>/dev/null && ! launched "${exps[0]}"; then
    tail -n 20 "$logs/${exps[0]}.log" >&2
    stop "${exps[0]} did not start, so nothing was launched."
  fi
  sleep "${POLL_SECONDS:-5}"
done
for e in "${exps[@]:1}"; do launch "$e"; done
echo "All six started. This waits until they finish (about 45 minutes)."

failed=0
for i in "${!exps[@]}"; do
  wait "${pids[$i]}" || { failed=1; echo "${exps[$i]} FAILED:"; tail -n 20 "$logs/${exps[$i]}.log"; }
done
echo
echo "Copy everything below into the thread:"
for e in "${exps[@]}"; do
  echo "$e: $(grep -E '^launching run' "$logs/$e.log" || echo 'not launched') $(grep -oE '^done in [0-9.]+ h' "$logs/$e.log" || echo 'NOT FINISHED')"
done
exit $failed
