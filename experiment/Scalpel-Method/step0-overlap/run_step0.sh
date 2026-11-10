#!/usr/bin/env bash
# Host-side driver for the Step 0 measurement. Run from anywhere:
#   bash run_step0.sh            full measurement
#   bash run_step0.sh --smoke    same stages on random tokens (measures nothing)
#
# Each stage runs inside the existing ROCm container and is retried if the
# container dies (it has exited with code 137 before). Stages resume from their
# checkpoints. The container is only started, never rebuilt or reconfigured.
# Exit code 3 from a stage means the frozen inputs changed: no retry.
set -u
CONTAINER=rocm-MELM-Laboratory
WORKDIR=/workspace/Scalpel-Method/step0-overlap
PY=/opt/rocm-venv/bin/python_wrapper.sh
SMOKE="${1:-}"
OUT=artifacts/$([ -n "$SMOKE" ] && echo smoke || echo run)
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
    [ $rc -eq 3 ] && return 3
    sleep 30
  done
  return 1
}

stage score.py $SMOKE                                            || exit $?
stage score.py $SMOKE --tag rerun --subsets score_0 --no-shuffle || exit $?
stage score.py $SMOKE --validate                                 || exit $?
stage mask_eval.py $SMOKE                                        || exit $?
stage analyze.py $SMOKE --rerun-tag rerun                        || exit $?
echo "[driver] $(date -Is) all stages complete"
