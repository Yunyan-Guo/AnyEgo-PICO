# AnyEgo-PICO

**Universal Egocentric Data-Collection Pipeline for Any Camera + PICO 4 Ultra**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](#prerequisites)
[![Platform: Ubuntu Linux](https://img.shields.io/badge/Platform-Ubuntu%20Linux-orange.svg)](#prerequisites)

**AnyEgo-PICO** is a universal **Any-Camera + PICO 4 Ultra** Linux egocentric data-collection pipeline featuring **low-latency NVIDIA NVENC wireless preview**, **zero-occlusion top-bar HUD**, **headset Vol+/Vol− save & instant-discard controls**, **batch-isolated incremental recording**, and an **optional high-throughput background daemon combining persistent `LoopMap-Graph` (GTSAM multi-tag) + 2-stream async official FP32 TensorRT Fast-FoundationStereo**.

> **Camera-Agnostic by Design**: Works out of the box with **any USB/UVC webcam, industrial camera, HDMI/SDI capture card, or RTSP stream** via OpenCV (`--backend uvc`), includes an optional synchronized **Stereo RGB-D + IR + IMU** plugin (`--backend realsense`, **1:1 aligned `848×480` across both 60 fps and 30 fps**), and exposes a clean `BaseCameraBackend` interface in [`camera_backends.py`](camera_backends.py) to plug in any custom camera SDK (ZED, Orbbec, OAK-D, GoPro, ROS 2, etc.).

---

## Key Features

- **Pluggable Camera Backends (`--backend auto | uvc | realsense`)**:
  - **`uvc` (Built-In, Zero Proprietary SDK)**: Captures from any `/dev/video*` USB/UVC camera, capture card, or video/RTSP source at configurable resolution and framerate (`color.mp4` + `frames.csv` + `metadata.json` + atomic `summary.json`).
  - **`realsense` (Optional Stereo RGB-D + IMU Plugin)**: Synchronized `RGB + Depth + Stereo IR1/IR2` (`848×480 @ 60 fps` or `848×480 @ 30 fps`, 1:1 RGB/IR resolution alignment) + 400 Hz IMU streams with multi-camera serial isolation (`--serial` / `--exclude-serial`). Legacy `1280×800 @ 30 fps` clips remain supported by `check_d455_pc.py` via `LEGACY_PROFILES`.
  - **Custom SDK Adapter**: Implement 4 methods on `BaseCameraBackend` (`start`, `close`, `set_recording`, `discard_recording`) to connect any sensor to the PICO wireless preview and batch workflow.
- **PICO 4 Ultra Wireless Preview & Headset Control**:
  - Hardware-accelerated low-latency `h264_nvenc` (with automatic `libx264` fallback) over TLS with certificate pinning and 256-bit token authentication.
  - **Zero-Occlusion Top HUD Bar**: Patched OpenXR HUD layout (`uv.y = 0.01~0.15`) paired with a reserved top header bar so the status overlay never blocks the camera view.
  - **Live Task, Progress & Multi-Tag AprilTag Precheck HUD**: Displays current task name, live counters (`total / valid / queued`, silently purging clips that fail background verification so they leave zero trace in counts or output manifests), real-time `tag36h11` board visibility precheck (`--board-tags` with `--board-tags-mode all|any`), recording timer, and button hints.
  - **Save / Discard Button Workflow**:
    - Standby → **Volume +**: Start recording (1.0 s anti-bounce guard).
    - Recording → **Volume +**: Stop and save (`summary.json` written atomically).
    - Recording → **Volume −**: **Immediately abort and delete** all temporary files without writing `summary.json` (clip count unchanged).
- **Batch-Isolated Incremental Delivery (`--batch` & `--task`)**:
  - Every batch gets an isolated directory (`batches/<batch>/`) with independent manifests and `SHA256SUMS`; re-running the same `--batch` and `--task` resumes seamlessly without overwriting existing clips.
- **High-Throughput Stereo Depth + Persistent LoopMap-Graph Daemon (`live_daemon.py`)**:
  - **Stage 1 (`fast_pose_runner.py` + `fast_loopmap_server.py`)**: Default `--pose-backend loopmap-graph` with `--loop-mask tag`, `/dev/shm` tmpfs lossless PNG-0 scratch, 12-thread `observe` & optical flow, **persistent Unix-socket GPU LoopMap K4 server** (auto `stride=2` → 30 Hz `k=4` + exact timestamp SE(3) SLERP for `>40 fps`, `stride=1` for `<=40 fps`), and GTSAM fixed multi-tag board optimization (no Docker required; legacy `--pose-backend orb-slam3` remains available).
  - **Stage 2 (`fast_ffs_stage2.py`)**: Reuses the untouched official static FP32 `b1` TensorRT engine (**bit-exact `depth_pixels_sha256`**) with **2 concurrent CUDA streams**, pre-allocated pinned ring buffers, GPU-side pad/normalize, 10-thread PNG prefetch, 10-thread Z-buffer alignment, `/dev/shm` H.264/FFV1 ZIP packaging, and fine-grained `.gpu.lock` locking.
  - **End-to-End Benchmark (54 recordings / 13 tasks on RTX 5090, 50×60 fps + 4×30 fps)**:
    - **54 / 54 (100%)** verified pass rate (0 errors/discards, 0 engine mismatches, bit-exact FP32 depth);
    - **~83.3 s / clip** steady-state throughput (**~43.2 clips / hr**, **7.1× faster** than baseline ~9.8 min/clip; 75.1 min total for all 54 clips);
    - **9.08 / 46.58 mm** held-out P50/P95 error across 20,833 paired frames (**6.23 / 21.21 mm** multi-tag dual views, **0.86 px** post-graph flow P95, **0** real large drifts).

---

## Architecture

```mermaid
flowchart LR
    CAM["Any Camera Source\nUSB/UVC · Capture Card · RTSP\nor Stereo RGB-D + IMU Plugin"] --> BE["Pluggable Backend\ncamera_backends.py"]
    BE --> CAP["Capture & Stream Server\npico_pc_linux.py"]
    CAP -- "h264_nvenc + TLS\nTop-Bar HUD (all/any Tag)" --> PICO["PICO 4 Ultra\nWireless Preview & Control"]
    PICO -- "Vol+ / Vol-" --> CAP
    CAP -- "Vol- Discard" --> DEL["Abort & Delete Temp Dir\n(No summary.json)"]
    CAP -- "Vol+ Save" --> RAW["batches/<batch>/raw/<task>/\nclip_*/ (color.mp4 + frames.csv + summary.json)"]
    RAW -. "Optional: Fast Daemon" .-> SLAM["Stage 1: Persistent LoopMap-Graph\n(/dev/shm + 12t + GTSAM, no Docker)\nStage 2: 2-Stream Official FP32 TRT FFS\n(10t prefetch/align + /dev/shm ZIP)"]
    SLAM -. "Verify & Auto-Cleanup" .-> UP["batches/<batch>/out/upload/"]
```

---

## Repository Structure

```text
.
├── 01_pair_pico.sh                 # One-time USB pairing & PICO client installation
├── 02_start_capture.sh             # Main entry: Any camera + PICO wireless preview/control (+ optional daemon)
├── 03_status.sh                    # Inspect current/specific/all batch progress, preview MP4s & disk usage
├── 04_verify_batch.sh              # Pre-delivery batch verification & SHA256SUMS check
├── 05_delete_clip.sh               # Zero-trace purge of flagged clips (upload zip, manifests, preview MP4, cache)
├── camera_backends.py              # BaseCameraBackend + built-in UVC/OpenCV backend + optional RealSense plugin
├── pico_pc_linux.py                # Linux capture server + TLS PICO streamer + top-bar HUD & AprilTag (all/any)
├── pico_media_linux.py             # Pure-PyAV NVIDIA NVENC (with libx264 fallback) H.264 encoder
├── live_daemon.py                  # Two-stage parallel daemon (LoopMap-Graph || 2-stream FP32 TRT FFS)
├── fast_loopmap_server.py          # Persistent GPU LoopMap K4 Unix-socket server (auto stride 2/1 + SE(3) SLERP)
├── fast_pose_runner.py             # Fast Stage 1 runner (/dev/shm + PNG-0 + multi-thread observe/flow)
├── fast_ffs_stage2.py              # Bit-exact 2-stream async official FP32 TensorRT FFS Stage 2 pipeline
├── start_live_daemon.sh            # Environment wrapper for live_daemon.py
├── recorder_app/                   # PICO client APK & stereo RGB-D+IMU modules (aligned 848x480 @ 30 & 60 fps)
├── scripts/
│   ├── patch_pico_apk.py           # Reproducible APK patcher for top-bar HUD & Vol+/- save/discard
│   └── docker_rootless_wrapper.sh  # Optional Rootless Docker wrapper (legacy orb-slam3 mode only)
├── .env.example                    # Template for local paths, camera backend, and LoopMap/FFS config
├── requirements.txt                # Base Python dependencies (camera-agnostic)
└── LICENSE                         # MIT License (+ OpenXR Loader Apache-2.0 notice)
```

---

## Prerequisites

1. **Hardware**:
   - Linux host (tested on Ubuntu 24.04; NVIDIA GPU recommended for `h264_nvenc`, automatic CPU `libx264` fallback if absent).
   - **Any camera**: USB/UVC webcam, industrial camera, HDMI/SDI capture card, RTSP feed, or an optional stereo RGB-D + IMU camera.
   - PICO 4 Ultra headset on the same private LAN / routable Wi-Fi.

2. **System Packages**:
   ```bash
   sudo apt-get update && sudo apt-get install -y android-tools-adb zip
   sudo usermod -aG video,plugdev "$USER"
   # Log out and log back in if your user was not already in the video group
   ```

3. **Clone & Setup Capture Virtual Environment (Base — Works for Any USB/UVC Camera)**:
   ```bash
   git clone https://github.com/Yunyan-Guo/AnyEgo-PICO.git
   cd AnyEgo-PICO
   python3 -m venv .venv-capture
   .venv-capture/bin/pip install -U pip
   .venv-capture/bin/pip install -r requirements.txt
   ```

4. **Optional Stereo RGB-D + IMU & Background Depth/Pose Backend**:
   - Only needed if using `--backend realsense` or the background LoopMap-Graph + TensorRT FFS daemon:
     ```bash
     .venv-capture/bin/pip install pyrealsense2>=2.55.1
     ```
   - Configure `BACKEND_DIR`, `STEREO_ENGINE`, `FFS_PYTHON`, `POSE_HANDOFF_DIR`, `GRAPH_PYTHON`, `LOOP_PYTHON`, and `BOARD_FILE` in `.env` (no Docker needed for default `loopmap-graph` mode).

5. **Configure `.env`** *(optional — defaults work out of the box for local UVC capture)*:
   ```bash
   cp .env.example .env
   ```

---

## Quick Start

### 1. List Connected Cameras
```bash
.venv-capture/bin/python pico_pc_linux.py --list-cameras
```

### 2. First-Time PICO 4 Ultra USB Pairing
Enable **USB Debugging** on PICO 4 Ultra, connect via USB-C, accept the debugging prompt in the headset, and run once:
```bash
adb devices -l
bash ./01_pair_pico.sh
```
Unplug the USB cable once pairing completes—day-to-day capture is completely wireless over Wi-Fi.

### 3. Start Live Capture with Any Camera + PICO 4 Ultra

**Option A — Any USB / UVC / Industrial Camera or Capture Card (Default / General Mode)**:
```bash
bash ./02_start_capture.sh \
  --backend uvc \
  --device /dev/video0 \
  --width 1280 --height 720 --fps 30 \
  --batch batch_01 \
  --task pick_and_place
```

**Option B — Auto-Detect Camera (`--backend auto`, default)**:
```bash
bash ./02_start_capture.sh --batch batch_01 --task pick_and_place
```

**Option C — Stereo RGB-D + IMU + Persistent LoopMap-Graph & 2-Stream FP32 FFS Daemon**:
```bash
bash ./02_start_capture.sh \
  --backend realsense \
  --batch batch_01 \
  --task T1-1 \
  --fps 60 \
  --pose-backend loopmap-graph \
  --board-tags 0,1,3 --board-tags-mode any \
  --with-daemon
```

**Headset & Keyboard Controls**:
| Action | PICO 4 Ultra Button | Host Keyboard (`--local` / fallback) |
|---|---|---|
| Start recording | **Volume +** | **`R`** |
| Stop & save | **Volume +** (after 1 s) | **`R`** |
| Mistake: stop & discard (deletes temp files) | **Volume −** | **`X`** |
| Quit capture server | — | **`Q`** |

**Common CLI Options (`02_start_capture.sh`)**:
- `--batch <name>` *(required)*: Batch directory name (`batches/<batch>/`).
- `--task <name>` *(required)*: Task directory name (`raw/<task>/`, resumes seamlessly without overwriting).
- `--backend <auto|uvc|realsense>`: Camera capture backend (default: `auto`).
- `--device <idx|path|url>`: Camera index, `/dev/videoN`, or RTSP/file path for `uvc` backend (default: `0`).
- `--width <W>` / `--height <H>` / `--fps <N>`: Capture resolution and framerate (`realsense` aligns both `60` and `30` fps to `848×480` RGB/Depth/IR).
- `--serial <sn>` / `--exclude-serial <sn>`: Target or ignore specific cameras on multi-camera hosts.
- `--with-daemon` / `--no-daemon`: Enable or disable background Stereo Depth + Pose processing.
- `--pose-backend <loopmap-graph|loopmap-metric|orb-slam3>`: Pose backend (default: `loopmap-graph`).
- `--loop-mask <tag|geo>` / `--loop-stride <N>`: LoopMap mask mode (default: `tag`) and native window stride (default: `2`, auto-falls back to `1` for `<=40 fps`).
- `--board <path>` / `--auto-board`: Fixed multi-tag `board.json` or per-task dynamic 2-tag estimation.
- `--board-tags <ids>` / `--board-tags-mode <all|any>`: AprilTag `tag36h11` HUD precheck IDs and match rule.
- `--local`: Keyboard-only capture on the Linux host without PICO.
- `--demo`: Stream a synthetic test pattern to PICO to verify wireless preview without any camera attached.
- `--bind <IP>` / `--port <port>`: Override host LAN bind address / port (default port `8765`).

**Daemon Fallback Switches (`live_daemon.py`)**: `--loop-mask geo`, `--loop-stride 1`, `--no-persistent-loopmap`, `--legacy-ffs`, `--double-verify`.

### 4. Monitor Batch Progress
```bash
bash ./03_status.sh                  # Current active batch
bash ./03_status.sh --batch batch_01 # Specific batch
bash ./03_status.sh --all            # Summary across all batches
```

### 5. Review Preview Videos & Verify Before Delivery
After background verification completes, heavy raw frames and work caches are automatically deleted while each clip's flat preview video is retained at `batches/<batch>/raw/<task>/<clip>.mp4` for quick visual quality review (pass `--no-keep-preview` to `live_daemon.py` to disable, or `--keep-raw` to keep everything). Failed clips still purge completely including preview MP4s.

If any recorded clip fails your visual review, purge it completely so it leaves zero trace anywhere (`upload/*.zip`, `index.json`, `SHA256SUMS`, `progress.json`, `work/<task>/<clip>/`, `raw/<task>/<clip>.mp4`, and live daemon / PICO HUD counts):
```bash
bash ./05_delete_clip.sh --batch batch_01 --list
bash ./05_delete_clip.sh --batch batch_01 --dry-run <uid_or_clip>
bash ./05_delete_clip.sh --batch batch_01 <uid_or_clip>
```
When ready to deliver:
```bash
bash ./04_verify_batch.sh --batch batch_01
```
- For **standard camera batches**, verifies every saved `clip_*/summary.json` & `color.mp4` and generates/checks `SHA256SUMS`.
- For **Stereo Depth + Pose batches**, runs the configured downstream verifier and checks `upload/SHA256SUMS`.

---

## Adding Your Own Camera SDK

To integrate any other camera (e.g., Stereolabs ZED, Orbbec, Luxonis OAK-D, GoPro capture card, or ROS 2 image topic), subclass `BaseCameraBackend` in [`camera_backends.py`](camera_backends.py):

```python
from camera_backends import BaseCameraBackend

class MyCameraBackend(BaseCameraBackend):
    def start(self) -> None:
        # Open your SDK and spawn a capture thread that calls self.preview_cb(bgr_frame)
        ...

    def set_recording(self, active: bool) -> bool:
        # Start writing a clip directory on True; finalize and write summary.json on False
        ...

    def discard_recording(self) -> bool:
        # Abort and delete the temporary clip directory without writing summary.json
        ...

    def close(self) -> None:
        # Release hardware cleanly
        ...
```

Register your backend name in `create_camera_backend()` and pass `--backend <name>` to `02_start_capture.sh`.

---

## License

This project is licensed under the [MIT License](LICENSE). See `recorder_app/LICENSE-openxr-loader.txt` for the Apache-2.0 license notice of the OpenXR loader bundled in `recorder_app/pico_client.apk`.
