"""Pluggable camera backends for Camera + PICO 4 Ultra live data collection.

Built-in backends:
  - ``uvc`` (OpenCV / V4L2): works out of the box with any USB/UVC webcam,
    industrial camera, HDMI/SDI capture card, RTSP stream, or video file.
  - ``realsense`` (optional plugin): synchronized RGB-D + stereo IR + IMU
    capture via Intel RealSense SDK (``pyrealsense2`` + ``recorder_app/``).

To integrate another camera SDK (e.g., ZED, Orbbec, OAK-D, GoPro, ROS 2),
subclass ``BaseCameraBackend`` and register it in ``create_camera_backend()``.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
import csv
from datetime import datetime
from fractions import Fraction
import glob
import json
import os
from pathlib import Path
import queue
import re
import shutil
import threading
import time

import cv2
import numpy as np


class BaseCameraBackend(ABC):
    """Abstract interface expected by ``pico_pc_linux.Server``."""

    state: str = "starting"          # starting | preview | recording | saving | discarding | error | stopped
    count: int = 0                   # frames recorded in the current/last clip
    pair_count: int = 0              # total frames captured since startup (for live FPS)
    fps: int = 30
    mode: str = "Camera"
    error: Exception | None = None
    record_error: str = ""
    last_summary: dict | None = None
    last_discarded: bool = False
    depth_warning: bool = False
    ir_streams: tuple[int, ...] = ()
    with_imu: bool = False
    frame_unit: str = "帧"

    @abstractmethod
    def start(self) -> None:
        """Start camera capture thread."""

    @abstractmethod
    def close(self) -> None:
        """Stop capture cleanly and release hardware resources."""

    @abstractmethod
    def set_recording(self, active: bool) -> bool:
        """Start recording (active=True) or stop and save (active=False)."""

    @abstractmethod
    def discard_recording(self) -> bool:
        """Abort current recording and delete temporary files without saving."""


class _MP4Writer(threading.Thread):
    """Asynchronous MP4 writer (PyAV libx264 with OpenCV mp4v fallback)."""

    def __init__(self, path: Path, size: tuple[int, int], fps: int):
        super().__init__(name="uvc-mp4-writer", daemon=True)
        self.path = path
        self.part = path.with_name(path.stem + ".partial" + path.suffix)
        self.size = size  # (width, height)
        self.fps = max(1, int(fps))
        self.frames: queue.Queue = queue.Queue(maxsize=max(60, self.fps * 2))
        self.count = 0
        self.codec = ""
        self.issue = ""
        self.ok = False
        self._aborted = False

    def submit(self, bgr: np.ndarray) -> None:
        if self.issue or self._aborted:
            return
        try:
            self.frames.put_nowait(bgr.copy())
        except queue.Full:
            self.issue = "MP4 编码队列已满，部分视频帧被丢弃。"

    def finish(self, abort: bool = False) -> None:
        self._aborted = abort
        if abort:
            while True:
                try:
                    self.frames.get_nowait()
                except queue.Empty:
                    break
        try:
            self.frames.put(None, timeout=2.0)
        except queue.Full:
            pass
        self.join(timeout=15.0)
        if abort and self.part.exists():
            self.part.unlink(missing_ok=True)

    def _iter_frames(self):
        while not self._aborted:
            item = self.frames.get()
            if item is None:
                return
            yield item
            self.count += 1

    def _encode_pyav(self) -> bool:
        try:
            import av
            av.codec.Codec("libx264", "w")
        except Exception:
            return False

        w, h = self.size
        # Ensure even dimensions for yuv420p
        enc_w = w - (w % 2)
        enc_h = h - (h % 2)
        with av.open(str(self.part), "w", format="mp4") as container:
            stream = container.add_stream("libx264", rate=self.fps)
            stream.width = enc_w
            stream.height = enc_h
            stream.pix_fmt = "yuv420p"
            stream.time_base = Fraction(1, self.fps)
            stream.options = {"preset": "veryfast", "crf": "18"}
            for i, bgr in enumerate(self._iter_frames()):
                if bgr.shape[1] != enc_w or bgr.shape[0] != enc_h:
                    bgr = cv2.resize(bgr, (enc_w, enc_h), interpolation=cv2.INTER_AREA)
                frame = av.VideoFrame.from_ndarray(bgr, format="bgr24")
                frame.pts = i
                for pkt in stream.encode(frame):
                    container.mux(pkt)
            if not self._aborted:
                for pkt in stream.encode():
                    container.mux(pkt)
        self.codec = "h264"
        return True

    def _encode_cv2(self) -> bool:
        w, h = self.size
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(self.part), fourcc, float(self.fps), (w, h))
        if not writer.isOpened():
            self.issue = "无法打开 OpenCV MP4 编码器。"
            return False
        try:
            for bgr in self._iter_frames():
                if bgr.shape[1] != w or bgr.shape[0] != h:
                    bgr = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)
                writer.write(bgr)
        finally:
            writer.release()
        self.codec = "mp4v"
        return True

    def run(self) -> None:
        try:
            encoded = self._encode_pyav()
            if not encoded and not self._aborted:
                encoded = self._encode_cv2()
            if self._aborted:
                self.part.unlink(missing_ok=True)
                self.ok = False
                return
            if encoded and self.count > 0 and self.part.is_file():
                self.part.replace(self.path)
                self.ok = True
            else:
                self.part.unlink(missing_ok=True)
                self.ok = False
        except Exception as exc:
            self.issue = f"MP4 编码失败: {exc}"
            self.part.unlink(missing_ok=True)
            self.ok = False


class UVCCameraBackend(BaseCameraBackend):
    """Generic USB/UVC/V4L2/RTSP camera backend powered by OpenCV + PyAV.

    Records each trajectory to ``clip_<YYYYMMDD_HHMMSS_fff>/`` containing:
      - ``color.mp4``     : H.264 (or mp4v fallback) RGB video
      - ``frames.csv``    : per-frame index, monotonic/wall timestamps
      - ``metadata.json`` : camera source, resolution, fps, task metadata
      - ``summary.json``  : written atomically only on Save (never on Discard)
    """

    def __init__(
        self,
        preview_cb,
        output_dir: Path,
        log_fn,
        *,
        device: str | int = 0,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        task_name: str = "",
        batch_name: str = "",
    ):
        self.preview_cb = preview_cb
        self.output_dir = Path(output_dir)
        self.log = log_fn
        self.device = self._parse_device(device)
        self.req_width = int(width)
        self.req_height = int(height)
        self.fps = int(fps)
        self.task_name = task_name
        self.batch_name = batch_name

        self.state = "starting"
        self.count = 0
        self.pair_count = 0
        self.mode = f"UVC({self.device})"
        self.error = None
        self.record_error = ""
        self.last_summary = None
        self.last_discarded = False
        self.depth_warning = False
        self.ir_streams = ()
        self.with_imu = False
        self.frame_unit = "帧"

        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._cmd_queue: queue.Queue[str] = queue.Queue()

        # Active recording state (capture thread only)
        self._rec_dir: Path | None = None
        self._rec_writer: _MP4Writer | None = None
        self._rec_csv_file = None
        self._rec_csv_writer = None
        self._rec_t0: float = 0.0
        self._actual_size: tuple[int, int] = (self.req_width, self.req_height)

    @staticmethod
    def _parse_device(device: str | int) -> str | int:
        if isinstance(device, int):
            return device
        s = str(device).strip()
        if s.isdigit():
            return int(s)
        return s

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="uvc-camera-capture", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._stop_evt.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=10.0)

    def set_recording(self, active: bool) -> bool:
        with self._lock:
            if active and self.state == "preview":
                self._cmd_queue.put("start")
                return True
            if not active and self.state == "recording":
                self._cmd_queue.put("save")
                return True
            return False

    def discard_recording(self) -> bool:
        with self._lock:
            if self.state == "recording":
                self._cmd_queue.put("discard")
                return True
            return False

    def _begin_clip(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        clip_dir = self.output_dir / f"clip_{stamp}"
        clip_dir.mkdir(parents=True, exist_ok=True)

        self._rec_dir = clip_dir
        self._rec_t0 = time.monotonic()
        self.count = 0
        self.record_error = ""
        self.last_discarded = False

        csv_path = clip_dir / "frames.csv"
        self._rec_csv_file = csv_path.open("w", newline="", encoding="utf-8")
        self._rec_csv_writer = csv.writer(self._rec_csv_file)
        self._rec_csv_writer.writerow(["frame_idx", "host_time_ns", "elapsed_s"])

        meta = {
            "backend": "uvc",
            "device": str(self.device),
            "width": self._actual_size[0],
            "height": self._actual_size[1],
            "requested_fps": self.fps,
            "batch": self.batch_name,
            "task": self.task_name,
            "started_at": datetime.now().isoformat(timespec="milliseconds"),
        }
        (clip_dir / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

        self._rec_writer = _MP4Writer(clip_dir / "color.mp4", self._actual_size, self.fps)
        self._rec_writer.start()
        self.state = "recording"
        self.log(f"开始录制 -> {clip_dir.name}")

    def _finish_clip(self, discard: bool) -> None:
        clip_dir = self._rec_dir
        writer = self._rec_writer
        csv_file = self._rec_csv_file
        self._rec_dir = None
        self._rec_writer = None
        self._rec_csv_file = None
        self._rec_csv_writer = None

        self.state = "discarding" if discard else "saving"
        try:
            if csv_file is not None:
                csv_file.close()
        except Exception:
            pass

        if writer is not None:
            writer.finish(abort=discard)

        if discard:
            self.last_discarded = True
            self.last_summary = None
            if clip_dir and clip_dir.exists():
                shutil.rmtree(clip_dir, ignore_errors=True)
            self.log(f"已放弃录制并清理临时目录: {clip_dir.name if clip_dir else ''}")
            self.state = "preview"
            return

        elapsed = max(0.001, time.monotonic() - self._rec_t0)
        mp4_ok = bool(writer and writer.ok)
        if writer and writer.issue:
            self.record_error = writer.issue
        summary = {
            "schema": "camera.generic.v1",
            "backend": "uvc",
            "device": str(self.device),
            "complete": True,
            "capture_complete": bool(self.count > 0 and mp4_ok),
            "frames": self.count,
            "duration_s": round(elapsed, 3),
            "avg_fps": round(self.count / elapsed, 2),
            "width": self._actual_size[0],
            "height": self._actual_size[1],
            "mp4": "color.mp4" if mp4_ok else "",
            "codec": writer.codec if writer else "",
            "finished_at": datetime.now().isoformat(timespec="milliseconds"),
        }
        self.last_summary = summary
        if clip_dir and clip_dir.is_dir():
            part = clip_dir / "summary.json.part"
            part.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
            part.replace(clip_dir / "summary.json")
        self.log(f"已保存 {clip_dir.name if clip_dir else ''}: {self.count} 帧 ({elapsed:.1f}s)")
        self.state = "preview"

    def _open_capture(self) -> cv2.VideoCapture:
        if isinstance(self.device, int) and os.name == "posix":
            cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
            if not cap.isOpened():
                cap = cv2.VideoCapture(self.device)
        else:
            cap = cv2.VideoCapture(self.device)
        if not cap.isOpened():
            raise RuntimeError(
                f"无法打开通用相机设备 {self.device}。请检查 USB 连接或使用 --list-cameras 查看可用设备。"
            )
        if isinstance(self.device, int) or str(self.device).startswith("/dev/video"):
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.req_width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.req_height)
            cap.set(cv2.CAP_PROP_FPS, self.fps)
        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or self.req_width
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or self.req_height
        actual_fps = cap.get(cv2.CAP_PROP_FPS)
        if actual_fps and actual_fps > 1:
            self.fps = int(round(actual_fps))
        self._actual_size = (actual_w, actual_h)
        self.mode = f"UVC {actual_w}x{actual_h}"
        return cap

    def _run(self) -> None:
        cap = None
        try:
            cap = self._open_capture()
            self.state = "preview"
            self.log(f"已打开通用相机 {self.device} ({self._actual_size[0]}x{self._actual_size[1]} @ {self.fps} fps)")
            while not self._stop_evt.is_set():
                try:
                    cmd = self._cmd_queue.get_nowait()
                except queue.Empty:
                    cmd = None
                if cmd == "start" and self.state == "preview":
                    self._begin_clip()
                elif cmd == "save" and self.state == "recording":
                    self._finish_clip(discard=False)
                elif cmd == "discard" and self.state == "recording":
                    self._finish_clip(discard=True)

                ok, frame = cap.read()
                if not ok or frame is None:
                    # If reading from a static video file in test/replay mode, loop cleanly
                    if isinstance(self.device, str) and Path(self.device).is_file():
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    time.sleep(0.01)
                    continue

                if frame.shape[1] != self._actual_size[0] or frame.shape[0] != self._actual_size[1]:
                    self._actual_size = (frame.shape[1], frame.shape[0])

                self.pair_count += 1
                if self.preview_cb is not None:
                    self.preview_cb(frame)

                if self.state == "recording" and self._rec_writer is not None:
                    now_ns = time.time_ns()
                    elapsed = time.monotonic() - self._rec_t0
                    self._rec_writer.submit(frame)
                    if self._rec_csv_writer is not None:
                        self._rec_csv_writer.writerow([self.count, now_ns, f"{elapsed:.6f}"])
                    self.count += 1

            if self.state == "recording":
                self._finish_clip(discard=False)
            self.state = "stopped"
        except Exception as exc:
            self.error = exc
            self.state = "error"
            if self._rec_dir is not None:
                try:
                    self._finish_clip(discard=True)
                except Exception:
                    pass
        finally:
            if cap is not None:
                cap.release()


def _device_serials(rs, device) -> set[str]:
    vals = set()
    for key in (rs.camera_info.serial_number, rs.camera_info.asic_serial_number):
        if device.supports(key):
            s = device.get_info(key)
            if s:
                vals.add(s)
    return vals


def _patch_realsense_selector(target_serial: str | None, excluded_serials: frozenset[str] = frozenset()):
    import pyrealsense2 as rs
    import pico_pc_capture as cap

    def _select_stereo_camera(devices):
        all_cams = [
            d for d in devices
            if d.supports(rs.camera_info.serial_number)
        ]
        if target_serial:
            matches = [d for d in all_cams if target_serial in _device_serials(rs, d)]
            if not matches:
                raise RuntimeError(f"未找到序列号为 {target_serial} 的深度/双目相机，请检查 USB 3.x 连接。")
        else:
            matches = [d for d in all_cams if not (_device_serials(rs, d) & excluded_serials)]
            if not matches:
                if all_cams and excluded_serials:
                    ignored = [d.get_info(rs.camera_info.serial_number) for d in all_cams]
                    raise RuntimeError(
                        f"未找到可用的目标相机（已按配置忽略 {', '.join(ignored)}）。"
                        "请检查相机是否已插入 USB 3.x 接口，或使用 --serial 手动指定。"
                    )
                raise RuntimeError("未找到可用的 RealSense 深度/双目相机。如需使用普通 USB 相机，请加 --backend uvc。")
        if len(matches) != 1:
            serials = [d.get_info(rs.camera_info.serial_number) for d in matches]
            raise RuntimeError(
                f"检测到 {len(matches)} 台可用相机 ({', '.join(serials)})。请加 --serial 指定目标相机，或配置 --exclude-serial。"
            )
        device = matches[0]
        serial = device.get_info(rs.camera_info.serial_number)
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", serial):
            raise RuntimeError("无法读取相机序列号，请重新连接相机后重试。")
        return device, serial

    cap._select_d455 = _select_stereo_camera


def _has_realsense_device(excluded_serials: frozenset[str] = frozenset(), target_serial: str | None = None) -> bool:
    try:
        import pyrealsense2 as rs
        devs = list(rs.context().query_devices())
    except Exception:
        return False
    for d in devs:
        sns = _device_serials(rs, d)
        if target_serial and target_serial in sns:
            return True
        if not target_serial and sns and not (sns & excluded_serials):
            return True
    return False


def list_available_cameras(excluded_serials: frozenset[str] = frozenset()) -> None:
    """Print both standard V4L2/UVC cameras and optional RealSense stereo cameras."""
    print("=== Standard USB / UVC Cameras (--backend uvc) ===")
    v4l_paths = sorted(glob.glob("/dev/video*"), key=lambda p: (len(p), p))
    if v4l_paths:
        for path in v4l_paths:
            name_file = Path("/sys/class/video4linux") / Path(path).name / "name"
            label = name_file.read_text(encoding="utf-8", errors="ignore").strip() if name_file.is_file() else "V4L2 video device"
            print(f"  {path} | {label}")
    else:
        found_any = False
        for idx in range(4):
            cap = cv2.VideoCapture(idx)
            if cap.isOpened():
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                print(f"  device={idx} | OpenCV Camera ({w}x{h})")
                found_any = True
            cap.release()
        if not found_any:
            print("  (none detected)")

    print("=== Optional Multi-Stream Stereo RGB-D + IMU Cameras (--backend realsense) ===")
    try:
        import pyrealsense2 as rs
        devs = list(rs.context().query_devices())
        if not devs:
            print("  (none connected)")
        for d in devs:
            sn = d.get_info(rs.camera_info.serial_number)
            asic = d.get_info(rs.camera_info.asic_serial_number) if d.supports(rs.camera_info.asic_serial_number) else "?"
            usb = d.get_info(rs.camera_info.usb_type_descriptor)
            tag = " [ignored via CAMERA_EXCLUDE_SERIALS]" if ({sn, asic} & excluded_serials) else ""
            print(f"  {d.get_info(rs.camera_info.name)} | serial={sn} | usb_asic={asic} | USB {usb}{tag}")
    except ImportError:
        print("  (pyrealsense2 not installed — optional, only needed for RealSense stereo RGB-D+IMU mode)")


def create_camera_backend(args, preview_cb, log_fn, *, excluded_serials: frozenset[str], target_serial: str | None):
    """Instantiate the selected camera backend (``auto``, ``uvc``, or ``realsense``)."""
    backend = (getattr(args, "backend", None) or os.environ.get("CAMERA_BACKEND", "auto")).strip().lower()
    explicit_device = getattr(args, "device", None)

    if backend == "auto":
        if explicit_device is not None:
            backend = "uvc"
        elif _has_realsense_device(excluded_serials, target_serial):
            backend = "realsense"
        else:
            backend = "uvc"
        log_fn(f"自动选择相机后端: {backend}")

    if backend == "uvc":
        device = explicit_device if explicit_device is not None else os.environ.get("CAMERA_DEVICE", "0")
        width = getattr(args, "width", None) or int(os.environ.get("CAMERA_WIDTH", "1280"))
        height = getattr(args, "height", None) or int(os.environ.get("CAMERA_HEIGHT", "720"))
        fps = getattr(args, "fps", 30) or 30
        return UVCCameraBackend(
            preview_cb,
            args.output,
            log_fn,
            device=device,
            width=width,
            height=height,
            fps=fps,
            task_name=getattr(args, "task", "") or args.output.name,
            batch_name=getattr(args, "batch", "") or "",
        )

    if backend == "realsense":
        _patch_realsense_selector(target_serial, excluded_serials)
        from pico_pc_capture import D455Capture
        fps = 60 if getattr(args, "fps", 60) >= 45 else 30
        cam = D455Capture(
            preview_cb,
            args.output,
            log_fn,
            fps=fps,
            manual_color=getattr(args, "manual_color", None),
            ir_streams=getattr(args, "ir_streams", ()),
            video_only=getattr(args, "video_only", False),
        )
        return cam

    raise ValueError(f"不支持的相机后端 --backend={backend}（可选: auto, uvc, realsense）")
