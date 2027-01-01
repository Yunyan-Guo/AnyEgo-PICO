#!/usr/bin/env bash
# 交付前一键验收：支持普通相机批次校验（summary.json + color.mp4 + SHA256SUMS）以及后台深度+SLAM 紧凑包验收
# 用法: bash ./04_verify_batch.sh --batch batch_01
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "$SCRIPT_DIR/.env" ]; then
  set -a; source "$SCRIPT_DIR/.env"; set +a
fi

BATCH_BASE="${BATCH_BASE:-$SCRIPT_DIR/batches}"
CAPTURE_PYTHON="${CAPTURE_PYTHON:-$SCRIPT_DIR/.venv-capture/bin/python}"
if [ ! -x "$CAPTURE_PYTHON" ]; then
  CAPTURE_PYTHON="$(command -v python3)"
fi
FFS_PYTHON="${FFS_PYTHON:-$(command -v python3)}"
BACKEND_DIR="${BACKEND_DIR:-$SCRIPT_DIR/../stereo_slam_backend}"

BATCH=""
while [ $# -gt 0 ]; do
  case "$1" in
    --batch)   BATCH="${2:-}"; shift $(( $# >= 2 ? 2 : 1 )) ;;
    -h|--help) sed -n '2,3p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *)         BATCH="$1"; shift 1 ;;
  esac
done

if [ -z "$BATCH" ] && [ -f "$BATCH_BASE/.current_batch" ]; then
  BATCH="$(cat "$BATCH_BASE/.current_batch")"
fi
if [ -z "$BATCH" ]; then
  echo "用法: bash $0 --batch <批次名>" >&2
  exit 2
fi

RAW_ROOT="$BATCH_BASE/$BATCH/raw"
UPLOAD_DIR="$BATCH_BASE/$BATCH/out/upload"

# 模式 A：若存在后台深度+SLAM 紧凑交付目录，执行后端校验 + SHA256SUMS
if [ -d "$UPLOAD_DIR" ] && [ -f "$UPLOAD_DIR/SHA256SUMS" ]; then
  pending="0"
  preview_cnt="0"
  if [ -d "$RAW_ROOT" ]; then
    pending="$(find "$RAW_ROOT" -maxdepth 3 -name 'summary.json' 2>/dev/null | wc -l)"
    preview_cnt="$(find "$RAW_ROOT" -maxdepth 2 -type f -name '*.mp4' 2>/dev/null | wc -l)"
  fi
  if [ "$pending" != "0" ]; then
    echo "注意：本批次 $RAW_ROOT 中仍有 $pending 条未处理或失败的原始轨迹，请先用 03_status.sh 检查。" >&2
  fi
  if [ "$preview_cnt" != "0" ]; then
    echo "提示：$RAW_ROOT 中保留有 $preview_cnt 条质检预览 MP4（仅供人工回看，无需交付下游；删某条请用 05_delete_clip.sh）。"
  fi

  VERIFY_SCRIPT=""
  for cand in "verify.py" "cli.py" "d455.py"; do
    if [ -f "$BACKEND_DIR/$cand" ]; then
      VERIFY_SCRIPT="$BACKEND_DIR/$cand"
      break
    fi
  done
  if [ -n "$VERIFY_SCRIPT" ]; then
    echo "=== 1. 运行下游后端校验 $UPLOAD_DIR ==="
    "$FFS_PYTHON" "$VERIFY_SCRIPT" verify "$UPLOAD_DIR"
  else
    echo "=== 1. 未配置下游后端校验脚本，跳过格式专项校验 ==="
  fi
  echo "=== 2. 校验 SHA256SUMS ==="
  (cd "$UPLOAD_DIR" && sha256sum -c SHA256SUMS)
  echo "=== 3. 本批次可直接交付目录 ==="
  echo "  $UPLOAD_DIR"
  du -sh "$UPLOAD_DIR"
  exit 0
fi

# 模式 B：通用相机批次校验（直接校验 raw/ 下全部已完成轨迹并生成 SHA256SUMS）
if [ ! -d "$RAW_ROOT" ]; then
  echo "错误：未找到批次目录 $RAW_ROOT" >&2
  exit 2
fi

echo "=== 1. 校验通用相机批次 $RAW_ROOT ==="
"$CAPTURE_PYTHON" - "$RAW_ROOT" <<'PY'
import json, pathlib, sys

raw_root = pathlib.Path(sys.argv[1])
summaries = sorted(raw_root.rglob("summary.json"))
if not summaries:
    raise SystemExit(f"错误：在 {raw_root} 中未找到任何已完成轨迹 (summary.json)。")

bad = 0
for sf in summaries:
    clip = sf.parent
    info = json.loads(sf.read_text(encoding="utf-8-sig"))
    ok = bool(info.get("complete")) and bool(info.get("capture_complete", True))
    mp4 = clip / (info.get("mp4") or "color.mp4")
    if not ok or not mp4.is_file() or mp4.stat().st_size == 0:
        print(f"  [FAIL] {clip.relative_to(raw_root)} (complete={ok}, mp4_ok={mp4.is_file()})")
        bad += 1
    else:
        frames = info.get("frames", info.get("saved_frames", "?"))
        print(f"  [OK]   {clip.relative_to(raw_root)} ({frames} frames, {mp4.stat().st_size / (1024*1024):.1f} MiB)")

if bad:
    raise SystemExit(f"校验失败：{bad} 条轨迹不完整。")
print(f"共校验通过 {len(summaries)} 条轨迹。")
PY

echo "=== 2. 生成并校验 SHA256SUMS ==="
(
  cd "$RAW_ROOT"
  find . -type f ! -name 'SHA256SUMS' | sort | sed 's|^\./||' | xargs -r sha256sum > SHA256SUMS
  sha256sum -c SHA256SUMS >/dev/null
)
echo "=== 3. 本批次可直接交付目录 ==="
echo "  $RAW_ROOT"
du -sh "$RAW_ROOT"
