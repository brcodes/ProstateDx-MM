#!/usr/bin/env bash
# Launch the six fold 1-3 runs of ADR-0015 side by side on Modal (`make train-folds`). PAID.
# Without --confirm-cost it only prints the estimate. Each run is launched once: a run whose log
# shows a launch is skipped, because a repeat needs B's approval.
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
# The logs are the memory of what was launched, so they must not land in a folder that disappears.
[ -d "$PROSTATEDX_DATA/runs/train" ] || stop "No runs/train in $PROSTATEDX_DATA: run this from the Mac terminal, not inside make shell. Nothing started."
mkdir -p "$logs"
todo=()
for e in "${exps[@]}"; do
  if launched "$e"; then echo "$e was already launched: skipped."; else todo+=("$e"); fi
done
[ ${#todo[@]} -gt 0 ] || stop "All six were already launched (logs in $logs). Nothing started."
mkdir "$logs/.lock" 2>/dev/null || stop "Another launch is in progress, or one was cut off ($logs/.lock). Nothing started: check the Modal dashboard first."
trap 'rmdir "$logs/.lock"' EXIT

launch() {
  # Unbuffered: the "launching run" line must reach the log at once, it is the guard's memory.
  PYTHONUNBUFFERED=1 modal run --detach infra/modal_app.py::train --experiment="$1" --no-dry-run --confirm-cost > "$logs/$1.log" 2>&1 &
  pids+=($!)
}
pids=()
# The first run builds the image and proves the login; the others start once it is launched.
launch "${todo[0]}"
echo "Building the image and starting ${todo[0]} ..."
until launched "${todo[0]}"; do
  if ! kill -0 "${pids[0]}" 2>/dev/null && ! launched "${todo[0]}"; then
    tail -n 20 "$logs/${todo[0]}.log" >&2
    stop "${todo[0]} did not start, so nothing was launched."
  fi
  sleep "${POLL_SECONDS:-5}"
done
for e in "${todo[@]:1}"; do launch "$e"; done
echo "Started: ${todo[*]}. This waits until they finish (about 45 minutes)."

failed=0
for i in "${!todo[@]}"; do
  e=${todo[$i]}
  wait "${pids[$i]}" && continue
  failed=1
  tail -n 20 "$logs/$e.log"
  if launched "$e"; then
    echo "$e: lost contact or crashed (lines above). It may still be running: check the Modal dashboard, do not start it again."
  else
    echo "$e: did not start (lines above)."
  fi
done
echo
echo "Copy everything below into the thread:"
for e in "${exps[@]}"; do
  echo "$e: $(grep -E '^launching run' "$logs/$e.log" || echo 'not launched') $(grep -oE '^done in [0-9.]+ h' "$logs/$e.log" || echo 'NO END SEEN')"
done
exit $failed
