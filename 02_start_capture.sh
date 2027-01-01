#!/usr/bin/env bash
# 一键启动：通用相机采集 (UVC/工业相机/采集卡/双目RGB-D) + PICO 4 Ultra 无线预览与按键控制（可选后台双目深度 & ORB-SLAM3）
#
# 用法:
#   bash ./02_start_capture.sh --batch <批次名> --task <任务名> [选项]
#
# 常用参数:
#   --batch          <名称>    批次目录名（必填，如 batch_01；每批拥有独立存储目录与校验清单）
#   --task           <名称>    任务目录名（必填，如 pick_and_place；同一任务中断后用相同参数即可无覆盖续采）
#   --backend        <模式>    相机后端：auto（默认，自动检测）| uvc（任意 USB/UVC/采集卡/RTSP）| realsense（可选双目RGB-D+IMU）
#   --device         <设备>    uvc 后端设备号、/dev/videoN 或视频/RTSP 路径（默认 0）
#   --width          <宽>      uvc 后端采集宽度（默认 1280）
#   --height         <高>      uvc 后端采集高度（默认 720）
#   --fps            <帧率>    采集帧率（默认 30；realsense 后端支持 30 或 60）
#   --serial         <序列号>  指定目标相机序列号（多相机环境可选）
#   --exclude-serial <序列号>  忽略指定相机序列号（可重复指定，或通过 .env 中 CAMERA_EXCLUDE_SERIALS 配置）
#   --with-daemon              启用后台双目深度(2流官方FP32 TensorRT FFS) + LoopMap-Graph 守护进程（需在 .env 配置路径）
#   --no-daemon                强制关闭后台守护进程，仅本地采集 + PICO 预览
#   --pose-backend   <后端>    后台位姿后端：loopmap-graph（默认，无需 Docker）| loopmap-metric | orb-slam3
#   --loop-mask      <模式>    LoopMap 掩码模式：tag（默认，54/54 零退化）| geo
#   --loop-stride    <N>       LoopMap 滑窗步长（默认 2 即 >40fps 走 30Hz SE(3) 补全，<=40fps 自动退回 1）
#   --board          <路径>    指定共享标定板 board.json（与 --auto-board 互斥）
#   --auto-board               按任务动态估计 2-Tag 标定板（与 --board 互斥）
#   --board-tags     <ID列表>  在 PICO 预览 HUD 中实时预检 AprilTag 36h11（如 0,1 或 0,1,3；留空 "" 关闭）
#   --board-tags-mode <模式>   HUD Tag 预检匹配模式：all（默认，全见）| any（任一可见）
#   --rgb            <h264|lossless>  后台打包 RGB 编码（默认 h264）
#   --keep-raw                 调试用：后台验完后保留全部原始帧（默认验完删重帧与缓存，仅留 raw/<task>/<clip>.mp4 质检预览）
#   --local                    不使用 PICO，仅本机键盘 R(开录/保存) / X(放弃) / Q(退出) 采集
#   --demo                     不接相机，发送测试彩条画面验证 PICO 无线预览与顶栏 HUD
#   --bind           <IP>      指定主机监听 IP（默认自动检测活跃局域网网卡）
#   --port           <端口>    指定 PICO 通信端口（默认 8765）
#
# 示例:
#   bash ./02_start_capture.sh --backend uvc --device /dev/video0 --batch batch_01 --task pick_and_place
#   bash ./02_start_capture.sh --backend realsense --fps 60 --with-daemon --batch batch_01 --task T1-1
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "$SCRIPT_DIR/.env" ]; then
  set -a; source "$SCRIPT_DIR/.env"; set +a
fi

CAPTURE_PYTHON="${CAPTURE_PYTHON:-$SCRIPT_DIR/.venv-capture/bin/python}"
if [ ! -x "$CAPTURE_PYTHON" ]; then
  CAPTURE_PYTHON="$(command -v python3)"
fi

usage() {
  sed -n '2,28p' "$0" | sed 's/^# \{0,1\}//'
}

require_val() {
  if [ "$2" -lt 2 ]; then
    echo "错误：参数 $1 缺少取值" >&2
    exit 2
  fi
}

BATCH=""
TASK=""
BACKEND="${CAMERA_BACKEND:-auto}"
DEVICE="${CAMERA_DEVICE:-}"
WIDTH="${CAMERA_WIDTH:-}"
HEIGHT="${CAMERA_HEIGHT:-}"
FPS=""
SERIAL="${CAMERA_SERIAL:-}"
EXCLUDE_SERIALS=()
RGB_MODE="h264"
KEEP_RAW="0"
DAEMON_MODE="auto"   # auto | on | off
POSE_BACKEND="${POSE_BACKEND:-loopmap-graph}"
LOOP_MASK="${LOOP_MASK:-}"
LOOP_STRIDE="${LOOP_STRIDE:-}"
BOARD_PATH="${BOARD_FILE:-}"
BOARD_SET="0"
AUTO_BOARD="0"
BOARD_TAGS=""
BOARD_TAGS_SET="0"
BOARD_TAGS_MODE=""
PICO_EXTRA=()

while [ $# -gt 0 ]; do
  case "$1" in
    --batch)          require_val "$1" $#; BATCH="$2"; shift 2 ;;
    --task)           require_val "$1" $#; TASK="$2"; shift 2 ;;
    --backend)        require_val "$1" $#; BACKEND="$2"; shift 2 ;;
    --device)         require_val "$1" $#; DEVICE="$2"; shift 2 ;;
    --width)          require_val "$1" $#; WIDTH="$2"; shift 2 ;;
    --height)         require_val "$1" $#; HEIGHT="$2"; shift 2 ;;
    --fps)            require_val "$1" $#; FPS="$2"; shift 2 ;;
    --serial)         require_val "$1" $#; SERIAL="$2"; shift 2 ;;
    --exclude-serial) require_val "$1" $#; EXCLUDE_SERIALS+=("$2"); shift 2 ;;
    --rgb)            require_val "$1" $#; RGB_MODE="$2"; shift 2 ;;
    --pose-backend)   require_val "$1" $#; POSE_BACKEND="$2"; shift 2 ;;
    --loop-mask)      require_val "$1" $#; LOOP_MASK="$2"; shift 2 ;;
    --loop-stride)    require_val "$1" $#; LOOP_STRIDE="$2"; shift 2 ;;
    --board)          require_val "$1" $#; BOARD_PATH="$2"; BOARD_SET="1"; shift 2 ;;
    --auto-board)     AUTO_BOARD="1"; shift 1 ;;
    --keep-raw)       KEEP_RAW="1"; shift 1 ;;
    --with-daemon)    DAEMON_MODE="on"; shift 1 ;;
    --no-daemon)      DAEMON_MODE="off"; shift 1 ;;
    --board-tags)     require_val "$1" $#; BOARD_TAGS="$2"; BOARD_TAGS_SET="1"; shift 2 ;;
    --board-tags-mode) require_val "$1" $#; BOARD_TAGS_MODE="$2"; shift 2 ;;
    --local|--cpu|--demo|--open) PICO_EXTRA+=("$1"); shift 1 ;;
    --bind|--port)    require_val "$1" $#; PICO_EXTRA+=("$1" "$2"); shift 2 ;;
    -h|--help)        usage; exit 0 ;;
    *)                echo "未知参数: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [ -z "$BATCH" ] || [ -z "$TASK" ]; then
  echo "错误：必须同时指定 --batch <批次名> 和 --task <任务名>。" >&2
  echo "示例：bash $0 --batch batch_01 --task pick_and_place" >&2
  exit 2
fi

for label_val in "batch:$BATCH" "task:$TASK"; do
  name="${label_val%%:*}"
  val="${label_val#*:}"
  if ! [[ "$val" =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "错误：--$name 只能包含字母、数字、点、下划线和短横线（收到: $val）" >&2
    exit 2
  fi
done

if [ "$BACKEND" != "auto" ] && [ "$BACKEND" != "uvc" ] && [ "$BACKEND" != "realsense" ]; then
  echo "错误：--backend 仅支持 auto、uvc 或 realsense（收到: $BACKEND）" >&2
  exit 2
fi

if [ -z "$FPS" ]; then
  if [ "$BACKEND" = "realsense" ]; then
    FPS="60"
  else
    FPS="30"
  fi
fi

if ! [[ "$FPS" =~ ^[0-9]+$ ]] || [ "$FPS" -lt 1 ]; then
  echo "错误：--fps 必须为正整数（收到: $FPS）" >&2
  exit 2
fi

if [ "$RGB_MODE" != "h264" ] && [ "$RGB_MODE" != "lossless" ]; then
  echo "错误：--rgb 仅支持 h264 或 lossless（收到: $RGB_MODE）" >&2
  exit 2
fi

if [ "$POSE_BACKEND" != "loopmap-graph" ] && [ "$POSE_BACKEND" != "loopmap-metric" ] && [ "$POSE_BACKEND" != "orb-slam3" ]; then
  echo "错误：--pose-backend 仅支持 loopmap-graph、loopmap-metric 或 orb-slam3（收到: $POSE_BACKEND）" >&2
  exit 2
fi

if [ "$BOARD_SET" = "1" ] && [ "$AUTO_BOARD" = "1" ]; then
  echo "错误：--board 与 --auto-board 互斥，请只指定其中之一。" >&2
  exit 2
fi

if [ -n "$BOARD_TAGS_MODE" ] && [ "$BOARD_TAGS_MODE" != "all" ] && [ "$BOARD_TAGS_MODE" != "any" ]; then
  echo "错误：--board-tags-mode 仅支持 all 或 any（收到: $BOARD_TAGS_MODE）" >&2
  exit 2
fi

BATCH_BASE="${BATCH_BASE:-$SCRIPT_DIR/batches}"
RAW_ROOT="$BATCH_BASE/$BATCH/raw"
OUT_ROOT="$BATCH_BASE/$BATCH/out"
mkdir -p "$RAW_ROOT/$TASK" "$OUT_ROOT"
printf '%s\n' "$BATCH" > "$BATCH_BASE/.current_batch"

BACKEND_DIR="${BACKEND_DIR:-$SCRIPT_DIR/../stereo_slam_backend}"
USE_DAEMON="0"
if [ "$DAEMON_MODE" = "on" ]; then
  USE_DAEMON="1"
elif [ "$DAEMON_MODE" = "auto" ] && [ "$BACKEND" = "realsense" ] && [ -d "$BACKEND_DIR" ]; then
  USE_DAEMON="1"
fi

if [ "$USE_DAEMON" = "1" ]; then
  # 1. 释放其他已完成/空闲的旧批次守护进程以释放显存；正在算的旧批次绝不打断
  for pid in $(pgrep -f '[l]ive_daemon.py' || true); do
    cmdline="$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)"
    if [[ "$cmdline" != *"--raw $RAW_ROOT "* && "$cmdline" != *"--raw $RAW_ROOT" ]]; then
      old_raw="$(printf '%s\n' "$cmdline" | sed -n 's/.*--raw \([^ ]*\).*/\1/p')"
      old_out="$(printf '%s\n' "$cmdline" | sed -n 's/.*--out \([^ ]*\).*/\1/p')"
      pending=0
      if [ -n "$old_raw" ] && [ -d "$old_raw" ]; then
        pending="$(find "$old_raw" -maxdepth 2 -type d \( -name 'clip_*' -o -name '*_rgbd_*' \) 2>/dev/null | wc -l)"
      fi
      running=0
      if [ -n "$old_out" ] && [ -f "$old_out/progress.json" ]; then
        running="$("$CAPTURE_PYTHON" -c "import json; d=json.load(open('$old_out/progress.json')); print(d.get('running', 0))" 2>/dev/null || echo 0)"
      fi
      if [ "$pending" = "0" ] && [ "$running" = "0" ]; then
        echo ">>> 释放空闲的旧批次守护进程 (PID $pid)"
        kill "$pid" 2>/dev/null || true
        sleep 1
      elif [ "$running" = "0" ] && [ -n "$old_raw" ] && [ -n "$old_out" ] && [ -f "$old_out/progress.json" ]; then
        unhandled="$("$CAPTURE_PYTHON" - "$old_raw" "$old_out/progress.json" <<'PY' 2>/dev/null || echo 1
import json, pathlib, sys
raw = pathlib.Path(sys.argv[1])
done = {c.get("clip") for c in json.loads(pathlib.Path(sys.argv[2]).read_text()).get("clips", []) if c.get("status") in ("ok", "failed")}
cnt = 0
for sf in raw.rglob("summary.json"):
    d = sf.parent
    if d.is_dir():
        key = d.relative_to(raw).as_posix()
        if key not in done:
            cnt += 1
print(cnt)
PY
)"
        if [ "$unhandled" = "0" ]; then
          echo ">>> 释放已完成/已收尾的旧批次守护进程 (PID $pid)"
          kill "$pid" 2>/dev/null || true
          sleep 1
        else
          echo ">>> 提示：上一批次守护进程 (PID $pid) 仍有 $unhandled 条待处理，保持其继续运行，新批次独立启动。"
        fi
      else
        echo ">>> 提示：上一批次守护进程 (PID $pid) 仍在后台收尾，保持其继续运行，新批次独立启动。"
      fi
    fi
  done

  # 2. 启动或复用当前批次的后台两级并发守护进程（默认：常驻 LoopMap-Graph + 双流官方 FP32 FFS）
  if ! pgrep -f "[l]ive_daemon.py.*--raw $RAW_ROOT" >/dev/null 2>&1; then
    DAEMON_ARGS=(--rgb "$RGB_MODE" --pose-backend "$POSE_BACKEND")
    if [ -n "$LOOP_MASK" ]; then
      DAEMON_ARGS+=(--loop-mask "$LOOP_MASK")
    fi
    if [ -n "$LOOP_STRIDE" ]; then
      DAEMON_ARGS+=(--loop-stride "$LOOP_STRIDE")
    fi
    if [ "$AUTO_BOARD" = "1" ]; then
      DAEMON_ARGS+=(--auto-board)
    elif [ -n "$BOARD_PATH" ]; then
      DAEMON_ARGS+=(--board "$BOARD_PATH")
    fi
    if [ "$KEEP_RAW" = "1" ]; then
      DAEMON_ARGS+=(--keep-raw)
    fi
    echo ">>> 启动本批次 ($BATCH) 后台双目深度 + ${POSE_BACKEND} 守护进程..."
    RAW="$RAW_ROOT" OUT="$OUT_ROOT" \
      nohup bash "$SCRIPT_DIR/start_live_daemon.sh" "${DAEMON_ARGS[@]}" \
      >> "$OUT_ROOT/live_daemon.log" 2>&1 < /dev/null &
    sleep 2
  fi
fi

FREE_GB=$(df -BG "$BATCH_BASE" | awk 'NR==2{print $4}')
echo "================================================================"
echo "  批次 (--batch)  : $BATCH"
echo "  任务 (--task)   : $TASK"
echo "  相机 (--backend): $BACKEND${DEVICE:+ (device=$DEVICE)} | ${FPS} fps"
if [ "$USE_DAEMON" = "1" ]; then
  echo "  后台处理守护    : 已启用 (交付目录: $OUT_ROOT/upload/ | 验完删重帧留 <clip>.mp4 预览 | 日志: $OUT_ROOT/live_daemon.log)"
else
  echo "  后台处理守护    : 未启用（直接保存原始录制到 $RAW_ROOT/$TASK/）"
fi
echo "  PICO 按键       : 音量＋ 开始录制 | 录制中按音量＋ 保存 | 按音量－ 放弃不保存"
echo "  磁盘剩余空间    : $FREE_GB"
echo "================================================================"

# 3. 启动前台通用相机采集 + PICO 无线预览
CAP_ARGS=(--backend "$BACKEND" --output "$RAW_ROOT/$TASK" --batch "$BATCH" --task "$TASK" --upload-dir "$OUT_ROOT/upload/$TASK" --progress-file "$OUT_ROOT/progress.json" --fps "$FPS")
if [ "$BACKEND" = "realsense" ] || [ "$USE_DAEMON" = "1" ]; then
  CAP_ARGS+=(--ir --ir-streams 1 2)
fi
if [ "$USE_DAEMON" = "1" ]; then
  CAP_ARGS+=(--daemon-enabled)
fi
if [ "$BOARD_TAGS_SET" = "1" ]; then
  CAP_ARGS+=(--board-tags "$BOARD_TAGS")
elif [ "$BACKEND" = "realsense" ] || [ "$USE_DAEMON" = "1" ]; then
  if [ "$AUTO_BOARD" = "0" ] && [ -n "$BOARD_PATH" ] && [ "$POSE_BACKEND" != "orb-slam3" ]; then
    CAP_ARGS+=(--board-tags "0,1,3")
    [ -z "$BOARD_TAGS_MODE" ] && BOARD_TAGS_MODE="any"
  else
    CAP_ARGS+=(--board-tags "0,1")
  fi
fi
if [ -n "$BOARD_TAGS_MODE" ]; then
  CAP_ARGS+=(--board-tags-mode "$BOARD_TAGS_MODE")
fi
if [ -n "$DEVICE" ]; then
  CAP_ARGS+=(--device "$DEVICE")
fi
if [ -n "$WIDTH" ]; then
  CAP_ARGS+=(--width "$WIDTH")
fi
if [ -n "$HEIGHT" ]; then
  CAP_ARGS+=(--height "$HEIGHT")
fi
if [ -n "$SERIAL" ]; then
  CAP_ARGS+=(--serial "$SERIAL")
fi
if [ "${#EXCLUDE_SERIALS[@]}" -gt 0 ]; then
  for ex in "${EXCLUDE_SERIALS[@]}"; do
    CAP_ARGS+=(--exclude-serial "$ex")
  done
fi
if [ -n "${BIND_IP:-}" ] && [[ " ${PICO_EXTRA[*]:-} " != *" --bind "* ]]; then
  PICO_EXTRA+=(--bind "$BIND_IP")
fi

export PYTHONUNBUFFERED=1
exec "$CAPTURE_PYTHON" "$SCRIPT_DIR/pico_pc_linux.py" "${CAP_ARGS[@]}" "${PICO_EXTRA[@]}"
