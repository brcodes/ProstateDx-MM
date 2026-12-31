#!/usr/bin/env bash
# Launch the six fold 1-3 runs of ADR-0015 side by side on Modal (`make train-folds`). PAID.
# Without --confirm-cost it only prints the estimate. Each run is launched once: a run whose log
# shows a launch is skipped, because a repeat needs B's approval.
# Before anything paid starts, a probe on a small CPU container (under a cent) proves that a Modal
# call survives when its client on this Mac is killed. The first attempt (31 Dec 2026, logs in
# launches/adr0015) had no such check: Modal cancelled all six runs when the container here died.
set -euo pipefail

exps=(mm_fold1 img_fold1 mm_fold2 img_fold2 mm_fold3 img_fold3)
logs=${PROSTATEDX_DATA:?}/launches/adr0015-attempt2
stop() { echo "$1" >&2; exit 1; }
launched() { grep -q "^launching run" "$logs/$1.log" 2>/dev/null; }  # printed just before the call
on_modal() { grep -q "^function call" "$logs/$1.log" 2>/dev/null; }  # printed once Modal has the job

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
mkdir "$logs/.lock" 2>/dev/null || stop "Another launch is in progress, or one was cut off ($logs/.lock). Nothing started: check the Modal dashboard first."
trap 'rmdir "$logs/.lock"' EXIT

todo=()
for e in "${exps[@]}"; do
  if launched "$e" && ! on_modal "$e"; then
    stop "$e was cut off while it was being launched, so it may or may not be running. Nothing started: paste this into the thread. (Once it is certain that Modal has no such run, delete $logs/$e.log and repeat.)"
  fi
  if launched "$e"; then echo "$e was already launched: skipped."; else todo+=("$e"); fi
done
[ ${#todo[@]} -gt 0 ] || stop "All six were already launched (logs in $logs). Nothing started."

# Kill the client without warning, as a dying container would, then ask Modal for the answer.
echo "Building the image, then testing that a job survives without this Mac (about 5 minutes) ..."
probe=$logs/survival_probe.log
rm -f "$probe"  # an earlier answer must not pass for this one
PYTHONUNBUFFERED=1 modal run --detach infra/modal_app.py::survival_probe > "$probe" 2>&1 &
client=$!
until grep -q "^probe call" "$probe" 2>/dev/null; do
  kill -0 "$client" 2>/dev/null || grep -q "^probe call" "$probe" || { tail -n 20 "$probe" >&2; stop "The survival test did not start, so nothing was launched."; }
  sleep "${POLL_SECONDS:-5}"
done
kill -9 "$client"
wait "$client" 2>/dev/null || true
call=$(sed -n 's/^probe call \([A-Za-z0-9-]*\).*/\1/p' "$probe")
python - "$call" <<'PY' || stop "The test job was cancelled when its client was killed, or its answer did not arrive, so nothing was launched. Paste this into the thread."
import sys

import modal

print("Survival test:", modal.FunctionCall.from_id(sys.argv[1]).get(timeout=420))
PY

launch() {
  # Unbuffered: the "launching run" line must reach the log at once, it is the guard's memory.
  PYTHONUNBUFFERED=1 modal run --detach infra/modal_app.py::train --experiment="$1" --no-dry-run --confirm-cost > "$logs/$1.log" 2>&1 &
  pids+=($!)
}
pids=()
# The others start once the first one is launched.
launch "${todo[0]}"
echo "Starting ${todo[0]} ..."
until on_modal "${todo[0]}"; do
  if ! kill -0 "${pids[0]}" 2>/dev/null && ! on_modal "${todo[0]}"; then
    tail -n 20 "$logs/${todo[0]}.log" >&2
    stop "${todo[0]} did not start (lines above); the other runs were not tried."
  fi
  sleep "${POLL_SECONDS:-5}"
done
for e in "${todo[@]:1}"; do launch "$e"; done
started=()
for i in "${!todo[@]}"; do  # name only the runs that Modal has confirmed
  until on_modal "${todo[$i]}" || ! kill -0 "${pids[$i]}" 2>/dev/null; do sleep "${POLL_SECONDS:-5}"; done
  if on_modal "${todo[$i]}"; then started+=("${todo[$i]}"); fi
done
echo "Running on Modal (${#started[@]} of ${#todo[@]}): ${started[*]}. They no longer need this Mac. This waits until they finish (about 45 minutes)."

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
