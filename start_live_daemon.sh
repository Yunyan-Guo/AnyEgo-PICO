#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "$SCRIPT_DIR/.env" ]; then
  set -a; source "$SCRIPT_DIR/.env"; set +a
fi

if [ -n "${DOCKER_BIN_DIR:-}" ]; then
  export PATH="$DOCKER_BIN_DIR:$PATH"
fi
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
if [ -z "${DOCKER_HOST:-}" ] && [ -S "$XDG_RUNTIME_DIR/docker.sock" ]; then
  export DOCKER_HOST="unix://$XDG_RUNTIME_DIR/docker.sock"
fi
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1

FFS_PYTHON="${FFS_PYTHON:-$(command -v python3)}"
BACKEND_DIR="${BACKEND_DIR:-$SCRIPT_DIR/../stereo_slam_backend}"
STEREO_ENGINE="${STEREO_ENGINE:-$SCRIPT_DIR/weights/ffs_480x864_b1.engine}"
RAW="${RAW:-$SCRIPT_DIR/batches/default/raw}"
OUT="${OUT:-$SCRIPT_DIR/batches/default/out}"

EXTRA=()
[ -n "${POSE_BACKEND:-}" ]     && EXTRA+=(--pose-backend "$POSE_BACKEND")
[ -n "${POSE_HANDOFF_DIR:-}" ] && EXTRA+=(--handoff-dir "$POSE_HANDOFF_DIR")
[ -n "${GRAPH_PYTHON:-}" ]     && EXTRA+=(--graph-python "$GRAPH_PYTHON")
[ -n "${LOOP_PYTHON:-}" ]      && EXTRA+=(--loop-python "$LOOP_PYTHON")
[ -n "${RAW_LOOP_PYTHON:-}" ]  && EXTRA+=(--raw-loop-python "$RAW_LOOP_PYTHON")
[ -n "${LOOP_REPO:-}" ]        && EXTRA+=(--loop-repo "$LOOP_REPO")
[ -n "${LOOP_WEIGHTS:-}" ]     && EXTRA+=(--loop-weights "$LOOP_WEIGHTS")
[ -n "${BOARD_FILE:-}" ]       && EXTRA+=(--board "$BOARD_FILE")
[ -n "${LOOP_MASK:-}" ]        && EXTRA+=(--loop-mask "$LOOP_MASK")
[ -n "${LOOP_STRIDE:-}" ]      && EXTRA+=(--loop-stride "$LOOP_STRIDE")
[ -n "${PREP_WORKERS:-}" ]     && EXTRA+=(--prep-workers "$PREP_WORKERS")
[ -n "${FFS_STREAMS:-}" ]      && EXTRA+=(--ffs-streams "$FFS_STREAMS")
[ -n "${GPU_LOCK_FILE:-}" ]    && EXTRA+=(--gpu-lock "$GPU_LOCK_FILE")

mkdir -p "$RAW" "$OUT"
exec nice -n 10 "$FFS_PYTHON" "$SCRIPT_DIR/live_daemon.py" \
  --backend-dir "$BACKEND_DIR" \
  --raw "$RAW" \
  --out "$OUT" \
  --engine "$STEREO_ENGINE" \
  "${EXTRA[@]}" \
  "$@"
