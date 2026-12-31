# AnyEgo-PICO

**Universal Egocentric Data-Collection Pipeline for Any Camera + PICO 4 Ultra**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](#prerequisites)
[![Platform: Ubuntu Linux](https://img.shields.io/badge/Platform-Ubuntu%20Linux-orange.svg)](#prerequisites)

**AnyEgo-PICO** is a universal **Any-Camera + PICO 4 Ultra** Linux egocentric data-collection pipeline featuring **low-latency NVIDIA NVENC wireless preview**, **zero-occlusion top-bar HUD**, **headset Vol+/Vol− save & instant-discard controls**, **batch-isolated incremental recording**, and an **optional two-stage parallel Stereo Depth (TensorRT Fast-FoundationStereo) + ORB-SLAM3 + AprilTag post-processing daemon**.

> **Camera-Agnostic by Design**: Works out of the box with **any USB/UVC webcam, industrial camera, HDMI/SDI capture card, or RTSP stream** via OpenCV (`--backend uvc`), includes an optional synchronized **Stereo RGB-D + IR + IMU** plugin (`--backend realsense`), and exposes a clean `BaseCameraBackend` interface in [`camera_backends.py`](camera_backends.py) to plug in any custom camera SDK (ZED, Orbbec, OAK-D, GoPro, ROS 2, etc.).

---

## Key Features

- **Pluggable Camera Backends (`--backend auto | uvc | realsense`)**:
  - **`uvc` (Built-In, Zero Proprietary SDK)**: Captures from any `/dev/video*` USB/UVC camera, capture card, or video/RTSP source at configurable resolution and framerate (`color.mp4` + `frames.csv` + `metadata.json` + atomic `summary.json`).
  - **`realsense` (Optional Stereo RGB-D + IMU Plugin)**: Synchronized `RGB + Depth + Stereo IR1/IR2` (`848×480 @ 60 fps` or `1280×800 @ 30 fps`) + 400 Hz IMU streams with multi-camera serial isolation (`--serial` / `--exclude-serial`).
  - **Custom SDK Adapter**: Implement 4 methods on `BaseCameraBackend` (`start`, `close`, `set_recording`, `discard_recording`) to connect any sensor to the PICO wireless preview and batch workflow.
- **PICO 4 Ultra Wireless Preview & Headset Control**:
  - Hardware-accelerated low-latency `h264_nvenc` (with automatic `libx264` fallback) over TLS with certificate pinning and 256-bit token authentication.
  - **Zero-Occlusion Top HUD Bar**: Patched OpenXR HUD layout (`uv.y = 0.01~0.15`) paired with a reserved top header bar so the status overlay never blocks the camera view.
  - **Live Task, Progress & AprilTag Precheck HUD**: Displays current task name, live counters (`total / valid / queued`, silently purging clips that fail background board/SLAM verification so they leave zero trace in counts or output manifests), real-time `tag36h11` board visibility precheck (`--board-tags 0,1`), recording timer, and button hints.
  - **Save / Discard Button Workflow**:
    - Standby → **Volume +**: Start recording (1.0 s anti-bounce guard).
    - Recording → **Volume +**: Stop and save (`summary.json` written atomically).
    - Recording → **Volume −**: **Immediately abort and delete** all temporary files without writing `summary.json` (clip count unchanged).
- **Batch-Isolated Incremental Delivery (`--batch` & `--task`)**:
  - Every batch gets an isolated directory (`batches/<batch>/`) with independent manifests and `SHA256SUMS`; re-running the same `--batch` and `--task` resumes seamlessly without overwriting existing clips.
- **Optional Real-Time Stereo Depth + ORB-SLAM3 Background Daemon (`live_daemon.py`)**:
  - When paired with stereo-IR + IMU capture and a downstream TensorRT Fast-FoundationStereo + ORB-SLAM3 backend, automatically runs **Stage 1 (CPU 2× ORB-SLAM3 + AprilTag)** in parallel with **Stage 2 (GPU TensorRT Stereo Depth + compact ZIP + verification)** and auto-cleans raw frames after passing full integrity checks (~95% storage reduction).

---

## Architecture

```mermaid
flowchart LR
    CAM["Any Camera Source\nUSB/UVC · Capture Card · RTSP\nor Stereo RGB-D + IMU Plugin"] --> BE["Pluggable Backend\ncamera_backends.py"]
    BE --> CAP["Capture & Stream Server\npico_pc_linux.py"]
    CAP -- "h264_nvenc + TLS\nTop-Bar HUD" --> PICO["PICO 4 Ultra\nWireless Preview & Control"]
    PICO -- "Vol+ / Vol-" --> CAP
    CAP -- "Vol- Discard" --> DEL["Abort & Delete Temp Dir\n(No summary.json)"]
    CAP -- "Vol+ Save" --> RAW["batches/<batch>/raw/<task>/\nclip_*/ (color.mp4 + frames.csv + summary.json)"]
    RAW -. "Optional: Stereo+SLAM Daemon" .-> SLAM["Stage 1: CPU ORB-SLAM3 + AprilTag\nStage 2: GPU TRT Depth + Compact ZIP"]
    SLAM -. "Pass & Auto-Cleanup" .-> UP["batches/<batch>/out/upload/"]
```

---

## Repository Structure

```text
.
├── 01_pair_pico.sh                 # One-time USB pairing & PICO client installation
├── 02_start_capture.sh             # Main entry: Any camera + PICO wireless preview/control (+ optional daemon)
├── 03_status.sh                    # Inspect current/specific/all batch progress & disk usage
├── 04_verify_batch.sh              # Pre-delivery batch verification & SHA256SUMS check
├── camera_backends.py              # BaseCameraBackend + built-in UVC/OpenCV backend + optional RealSense plugin
├── pico_pc_linux.py                # Linux capture server + TLS PICO streamer + top-bar HUD generator
├── pico_media_linux.py             # Pure-PyAV NVIDIA NVENC (with libx264 fallback) H.264 encoder
├── live_daemon.py                  # Optional two-stage parallel CPU SLAM || GPU TRT Stereo Depth daemon
├── start_live_daemon.sh            # Environment wrapper for live_daemon.py
├── recorder_app/                   # PICO client APK & optional stereo RGB-D+IMU capture modules
├── scripts/
│   ├── patch_pico_apk.py           # Reproducible APK patcher for top-bar HUD & Vol+/- save/discard
│   └── docker_rootless_wrapper.sh  # Optional Rootless Docker `--user` wrapper
├── .env.example                    # Template for local paths, camera backend, and network config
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

4. **Optional Stereo RGB-D + IMU & Background Depth/SLAM Backend**:
   - Only needed if using `--backend realsense` or the background Stereo Depth + ORB-SLAM3 daemon:
     ```bash
     .venv-capture/bin/pip install pyrealsense2>=2.55.1
     ```
   - Configure `BACKEND_DIR`, `STEREO_ENGINE`, and `FFS_PYTHON` in `.env`. If using Rootless Docker, copy `scripts/docker_rootless_wrapper.sh` to `~/bin/docker` (`chmod +x ~/bin/docker`) and set `DOCKER_BIN_DIR=~/bin`.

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

**Option C — Stereo RGB-D + IMU + Real-Time Background Depth & SLAM**:
```bash
bash ./02_start_capture.sh \
  --backend realsense \
  --batch batch_01 \
  --task T1-1 \
  --fps 60 \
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
- `--width <W>` / `--height <H>` / `--fps <N>`: Capture resolution and framerate.
- `--serial <sn>` / `--exclude-serial <sn>`: Target or ignore specific cameras on multi-camera hosts.
- `--with-daemon` / `--no-daemon`: Enable or disable background Stereo Depth + ORB-SLAM3 processing.
- `--local`: Keyboard-only capture on the Linux host without PICO.
- `--demo`: Stream a synthetic test pattern to PICO to verify wireless preview without any camera attached.
- `--bind <IP>` / `--port <port>`: Override host LAN bind address / port (default port `8765`).

### 4. Monitor Batch Progress
```bash
bash ./03_status.sh                  # Current active batch
bash ./03_status.sh --batch batch_01 # Specific batch
bash ./03_status.sh --all            # Summary across all batches
```

### 5. Verify Before Delivery
```bash
bash ./04_verify_batch.sh --batch batch_01
```
- For **standard camera batches**, verifies every saved `clip_*/summary.json` & `color.mp4` and generates/checks `SHA256SUMS`.
- For **Stereo Depth + SLAM batches**, runs the configured downstream verifier and checks `upload/SHA256SUMS`.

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
