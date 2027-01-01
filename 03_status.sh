#!/usr/bin/env bash
# 查看指定批次或当前活跃批次的采集数量、后台处理进度、交付目录和磁盘空间
# 用法:
#   bash ./03_status.sh                  # 自动查看最近启动的批次
#   bash ./03_status.sh --batch batch_01 # 查看指定批次
#   bash ./03_status.sh --all            # 列出全部批次摘要
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "$SCRIPT_DIR/.env" ]; then
  set -a; source "$SCRIPT_DIR/.env"; set +a
fi

BATCH_BASE="${BATCH_BASE:-$SCRIPT_DIR/batches}"
BATCH=""
SHOW_ALL="0"

while [ $# -gt 0 ]; do
  case "$1" in
    --batch)   BATCH="${2:-}"; shift $(( $# >= 2 ? 2 : 1 )) ;;
    --all)     SHOW_ALL="1"; shift 1 ;;
    -h|--help) sed -n '2,6p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *)         BATCH="$1"; shift 1 ;;
  esac
done

echo "=== 后台深度+SLAM 守护进程 ==="
pgrep -af '[l]ive_daemon.py' || echo "当前无运行中的后台守护进程"
echo "=== 数据盘剩余空间 ($BATCH_BASE) ==="
mkdir -p "$BATCH_BASE"
df -h "$BATCH_BASE"

if [ "$SHOW_ALL" = "1" ]; then
  echo "=== 全部批次 ($BATCH_BASE) ==="
  if [ -d "$BATCH_BASE" ]; then
    found=0
    for d in "$BATCH_BASE"/*; do
      [ -d "$d" ] || continue
      found=1
      b="$(basename "$d")"
      up="$d/out/upload"
      sz="0"
      cnt="0"
      if [ -d "$up" ]; then
        sz="$(du -sh "$up" 2>/dev/null | awk '{print $1}')"
        cnt="$(find "$up" -name '*.zip' 2>/dev/null | wc -l)"
      fi
      raw_cnt="0"
      raw_sz="0"
      mp4_cnt="0"
      mp4_sz="0"
      if [ -d "$d/raw" ]; then
        raw_sz="$(du -sh "$d/raw" 2>/dev/null | awk '{print $1}')"
        raw_cnt="$(find "$d/raw" -maxdepth 3 -name 'summary.json' 2>/dev/null | wc -l)"
        mp4_cnt="$(find "$d/raw" -maxdepth 2 -type f -name '*.mp4' 2>/dev/null | wc -l)"
        mp4_sz="$(find "$d/raw" -maxdepth 2 -type f -name '*.mp4' -print0 2>/dev/null | du -ch --files0-from=- 2>/dev/null | tail -n 1 | awk '{print $1}')"
        [ -z "$mp4_sz" ] && mp4_sz="0"
      fi
      echo "  $b | 已保存本地轨迹: ${raw_cnt} 条 (${raw_sz}) | 质检预览MP4: ${mp4_cnt} 条 (${mp4_sz}) | 后台紧凑包: ${cnt} 条 (${sz}) | 路径: $d"
    done
    if [ "$found" = "0" ]; then
      echo "尚无任何批次"
    fi
  else
    echo "尚无任何批次"
  fi
  exit 0
fi

if [ -z "$BATCH" ]; then
  if [ -f "$BATCH_BASE/.current_batch" ]; then
    BATCH="$(cat "$BATCH_BASE/.current_batch")"
  else
    echo "尚无活跃批次，请先运行 02_start_capture.sh --batch <批次名> --task <任务名>"
    exit 0
  fi
fi

RAW_ROOT="$BATCH_BASE/$BATCH/raw"
OUT_ROOT="$BATCH_BASE/$BATCH/out"
echo "=== 当前查看批次: $BATCH ==="
echo "--- 录制目录 ($RAW_ROOT) ---"
if [ -d "$RAW_ROOT" ]; then
  du -sh "$RAW_ROOT" 2>/dev/null || echo "0"
  find "$RAW_ROOT" -maxdepth 2 -mindepth 2 -type d 2>/dev/null | sort || true
  mp4_cnt="$(find "$RAW_ROOT" -maxdepth 2 -type f -name '*.mp4' 2>/dev/null | wc -l)"
  if [ "$mp4_cnt" -gt 0 ]; then
    mp4_sz="$(find "$RAW_ROOT" -maxdepth 2 -type f -name '*.mp4' -print0 2>/dev/null | du -ch --files0-from=- 2>/dev/null | tail -n 1 | awk '{print $1}')"
    echo "已留存质检预览视频 (${mp4_cnt} 条, ${mp4_sz}；删某条请用 05_delete_clip.sh):"
    find "$RAW_ROOT" -maxdepth 2 -type f -name '*.mp4' 2>/dev/null | sort
  fi
else
  echo "0 (目录尚未创建)"
fi
echo "--- 后台处理进度 ($OUT_ROOT/progress.json) ---"
if [ -f "$OUT_ROOT/progress.json" ]; then
  cat "$OUT_ROOT/progress.json"
else
  echo "未启用后台深度+SLAM 或尚无处理记录"
fi
echo ""
echo "--- 后台紧凑交付目录 ($OUT_ROOT/upload) ---"
if [ -d "$OUT_ROOT/upload" ]; then
  du -sh "$OUT_ROOT/upload" 2>/dev/null || true
  ls -lh "$OUT_ROOT/upload" "$OUT_ROOT/upload"/* 2>/dev/null || true
else
  echo "尚未生成紧凑交付包（纯相机录制请直接交付 raw/ 目录）"
fi
