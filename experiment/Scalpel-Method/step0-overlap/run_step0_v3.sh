#!/usr/bin/env bash
# Host-side driver for Step 0 v3 (08-step0-v3-proposal.md). Same retry/resume
# behaviour as run_step0.sh. C2 (mask_eval_v3.py) runs only if the scorer is
# accepted by analyze_v3.py --stage scorer (exit 10 = stop condition, no retry).
set -u
CONTAINER=rocm-MELM-Laboratory
WORKDIR=/workspace/Scalpel-Method/step0-overlap
PY=/opt/rocm-venv/bin/python_wrapper.sh
SMOKE="${1:-}"
OUT=artifacts/$([ -n "$SMOKE" ] && echo smoke_v3 || echo run_v3)
MAX_TRIES=6

stage() {
  local try
  for try in $(seq 1 $MAX_TRIES); do
    if [ "$(docker inspect -f '{{.State.Running}}' $CONTAINER 2>/dev/null)" != "true" ]; then
      echo "[driver] container not running; starting it" >&2
      docker start $CONTAINER >/dev/null || { sleep 30; continue; }
      sleep 5
    fi
    echo "[driver] $(date -Is) stage: $* (try $try)"
    docker exec -w $WORKDIR $CONTAINER bash -c \
      "mkdir -p $OUT && set -o pipefail && $PY $* 2>&1 | tee -a $OUT/driver.log"
    local rc=$?
    [ $rc -eq 0 ] && return 0
    echo "[driver] stage failed with exit code $rc" >&2
    [ $rc -eq 3 ] || [ $rc -eq 10 ] && return $rc
    sleep 30
  done
  return 1
}

stage design_v3.py $SMOKE                   || exit $?
stage validate_v3.py $SMOKE                 || exit $?
stage analyze_v3.py $SMOKE --stage scorer   || { rc=$?; echo "[driver] stopped before C2 (rc=$rc)"; exit $rc; }
stage mask_eval_v3.py $SMOKE                || exit $?
stage analyze_v3.py $SMOKE                  || exit $?
echo "[driver] $(date -Is) all v3 stages complete"
