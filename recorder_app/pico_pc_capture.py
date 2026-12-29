"""D455 recording for the PC-assisted OpenXR viewer.

The preview callback must publish to a latest-frame mailbox and return promptly.
Only the capture thread touches camera frames. Stereo IR recordings keep the four
native streams for offline reconstruction. Other modes keep SDK alignment.
"""

import csv
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import queue
import re
import shutil
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pyrealsense2 as rs

import record_realsense as camera
import record_rgbd as rgbd
import record_ir
import d455_segment


DEPTH = (848, 480)
STEREO_IR = (1, 2)
COMPACT_PROFILE = "compact_ir_v1"
MODES = {
    # RGB size and fixed SDK exposure (100 us), gain and white balance.
    30: ((1280, 800), (312., 64., 5600.)),
    60: ((848, 480), (156., 96., 5600.)),
}
MAX_PENDING = 60  # two seconds at 30 fps, scaled for smaller 60 fps frames
PNG_WORKERS = min(10, max(rgbd.ENCODERS, (os.cpu_count() or 1) // 2))


def _select_d455(devices):
    """Resolve the current SDK camera, never the USB hub's serial number."""
    matches = [d for d in devices if d.supports(rs.camera_info.product_id)
               and d.get_info(rs.camera_info.product_id).upper() in camera.CAMERA_PIDS["d455"]]
    if not matches:
        raise RuntimeError("未找到 D455。请将 D455 直接连接到电脑的 USB 3.x 接口。")
    if len(matches) != 1:
        raise RuntimeError(f"检测到 {len(matches)} 台 D455。请只保留要采集的那一台，然后重新启动。")
    device = matches[0]
    if not re.search(r"\bD455\b", device.get_info(rs.camera_info.name), re.IGNORECASE):
        raise RuntimeError("相机型号与 D455 产品编号不一致，已停止启动。")
    serial = device.get_info(rs.camera_info.serial_number) if device.supports(rs.camera_info.serial_number) else ""
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", serial):
        raise RuntimeError("无法读取 D455 序列号。请重新连接相机后再启动。")
    return device, serial


class _FrameSource:
    """Short SDK FIFO for 60 Hz. Keep original framesets intact through alignment."""
    def __init__(self):
        self.queue = rs.frame_queue(8, True)

    def wait_for_frames(self, timeout):
        return self.queue.wait_for_frame(timeout).as_frameset()

    def try_wait_for_frames(self, timeout):
        ok, frame = self.queue.try_wait_for_frame(timeout)
        return ok, frame.as_frameset() if ok else None


class _Replay(threading.Thread):
    """Independent replay encoder. A slow/failing MP4 must never stall the PNGs."""
    def __init__(self, session, size, fps):
        super().__init__(name="D455 PC replay")
        self.size, self.fps = size, fps
        self.path = session / "color.mp4"
        self.part = session / "color.partial.mp4"
        self.images = queue.Queue(fps + 1)
        self.issue = ""
        self.count = 0
        self.codec = ""
        self.ok = False

    def submit(self, bgr):
        if not self.issue:
            if self.images.qsize() >= self.fps:
                self.issue = "MP4 编码积压，已保留 RGB-D 原图。"
            else:
                self.images.put_nowait(bgr)

    def finish(self):
        if self.issue:
            while True:
                try:
                    self.images.get_nowait()
                except queue.Empty:
                    break
        try:
            self.images.put_nowait(None)  # dedicated final slot
        except queue.Full:
            pass
        self.join()

    def _frames(self):
        while not self.issue:
            bgr = self.images.get()
            if bgr is None:
                return
            yield bgr
            self.count += 1

    def _encode(self):
        try:
            import av
            av.codec.Codec("libx264", "w")
        except (ImportError, ValueError):
            self.codec = "mp4v"
            writer = cv2.VideoWriter(str(self.part), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, self.size)
            try:
                if not writer.isOpened():
                    raise OSError("无法打开 MP4 编码器")
                for bgr in self._frames():
                    writer.write(bgr)
            finally:
                writer.release()
            return
        self.codec = "libx264"
        with av.open(str(self.part), "w", format="mp4") as container:
            stream = container.add_stream("libx264", rate=self.fps)
            stream.width, stream.height = self.size
            stream.pix_fmt = "yuv420p"
            stream.codec_context.thread_count = 3
            stream.options = {"preset": "ultrafast", "tune": "zerolatency",
                              "profile": "baseline", "crf": "16" if self.fps == 60 else "18"}
            for bgr in self._frames():
                frame = av.VideoFrame.from_ndarray(bgr, format="bgr24")
                frame.pts, frame.time_base = self.count, Fraction(1, self.fps)
                for packet in stream.encode(frame):
                    container.mux(packet)
            for packet in stream.encode(None):
                container.mux(packet)

    def run(self):
        try:
            self._encode()
            if self.issue or not self.count:
                return
            cap = cv2.VideoCapture(str(self.part))
            try:
                if not cap.isOpened() or round(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != self.count:
                    raise RuntimeError("MP4 帧数异常")
                ok, frame = cap.read()
                if abs(cap.get(cv2.CAP_PROP_FPS) - self.fps) > .01:
                    raise RuntimeError("MP4 播放帧率与录制设置不符")
                if not ok or frame.shape != (self.size[1], self.size[0], 3):
                    raise RuntimeError("MP4 回读失败")
            finally:
                cap.release()
            self.part.replace(self.path)
            self.ok = True
        except Exception as exc:
            self.issue = str(exc) or type(exc).__name__


class _Recording(threading.Thread):
    """Own a single clip, bounded detached work queue and ordered manifest."""
    def __init__(self, root, calibration, align, log, motion=None):
        super().__init__(name="D455 PC writer")
        self.session = root / datetime.now().strftime("d455_rgbd_%Y%m%d_%H%M%S_%f_pc_848x480")
        self.calibration, self.log = dict(calibration), log
        self.fps = calibration["color_fps"]
        self.ir = record_ir.Saved(calibration.get("ir_streams", ()), len(rgbd.FRAME_FIELDS))
        self.align = align
        if self.ir.streams == STEREO_IR:
            self.align = None
            self.calibration["storage_profile"] = COMPACT_PROFILE
            self.calibration.pop("aligned_depth_geometry", None)
        elif self.align is None:
            raise ValueError("普通 RGB-D 录制需要 SDK 深度对齐。")
        intrinsics = calibration["color_intrinsics"]
        self.limit = MAX_PENDING * self.fps // 30
        self.jobs = queue.Queue(self.limit + 1)
        self.encoders = ThreadPoolExecutor(PNG_WORKERS, thread_name_prefix="D455 PC png")
        self.movie = _Replay(self.session, (intrinsics["width"], intrinsics["height"]), self.fps)
        self.started_at = time.monotonic()
        self.count = self.accepted = self.rgb_gaps = self.depth_gaps = 0
        self.peak_queue = 0
        self.seen_ids = [-1, -1]
        self.received = [0, 0]
        self.first_seen = [None, None]
        self.last_seen = [None, None]
        self.max_skew = self.coverage = self.window_coverage = 0.
        self.warned = False
        self.first = self.last = self.error = None
        self.stopping = False
        self.discarding = False
        self.segment = d455_segment.Segment(motion)

    def observe(self, color, depth):
        """Count each delivered frame once, including retries with a better match."""
        for index, frame in enumerate((color, depth)):
            if frame and (number := frame.get_frame_number()) > self.seen_ids[index]:
                self.received[index] += 1
                self.seen_ids[index] = number
                stamp = frame.get_timestamp()
                if self.first_seen[index] is None:
                    self.first_seen[index] = stamp
                self.last_seen[index] = stamp

    def submit(self, frames, color, depth, ir_frames=None):
        if self.stopping or self.error:
            return False
        if self.jobs.qsize() >= self.limit:
            self.error = RuntimeError("电脑端 RGB-D 编码或写盘积压，已停止并保存已接收的帧。")
            return False
        try:
            if tuple(sorted(ir_frames or {})) != self.ir.streams:
                raise RuntimeError("缺少已请求的红外帧，已停止本段。")
            aligned = None
            if self.align is not None:
                aligned = self.align.process(frames).get_depth_frame()
                if not aligned:
                    raise RuntimeError("未得到对齐深度图。")
            ratio = rgbd._depth_coverage(depth)
            job = rgbd._queue_pair(self.encoders, self.accepted, (color, depth, aligned), ir_frames)
            job = self.segment.extend(job, color, depth, ir_frames)
            self.jobs.put_nowait((job, ratio))
            self.accepted += 1
            self.peak_queue = max(self.peak_queue, self.jobs.qsize())
            return True
        except Exception as exc:
            # The writer can report the underlying I/O error and close the
            # executor between acquiring this pair and scheduling its PNGs.
            self.error = self.error or exc.with_traceback(None)
            return False

    def finish(self):
        if not self.stopping:
            self.segment.stop()
            self.stopping = True
            self.jobs.put_nowait(None)

    def abort(self):
        self.discarding = True
        self.movie.issue = "discarded"
        if not self.stopping:
            self.segment.stop()
            self.stopping = True
            while True:
                try:
                    self.jobs.get_nowait()
                except queue.Empty:
                    break
            try:
                self.jobs.put_nowait(None)
            except queue.Full:
                pass

    def run(self):
        try:
            self._write()
        except Exception as exc:
            self.error = exc.with_traceback(None)
        finally:
            self.encoders.shutdown(wait=True, cancel_futures=True)
            if self.movie.ident is not None:
                self.movie.finish()

    def _write(self):
        entry = self.jobs.get()
        if entry is None or self.discarding:
            return
        entry[0][0].result()  # prevent empty folders if encoding the first pair fails
        if self.discarding:
            return
        self.session.mkdir(parents=True)
        for name in ("rgb", "depth_raw"):
            (self.session / name).mkdir()
        if self.align is not None:
            (self.session / "depth_aligned").mkdir()
        record_ir.prepare(self.session, self.ir.streams)
        (self.session / "calibration.json").write_text(
            json.dumps(self.calibration, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        self.movie.start()
        with (self.session / "frames.csv").open("w", encoding="utf-8", newline="") as f:
            manifest = csv.writer(f)
            manifest.writerow(rgbd.FRAME_FIELDS + record_ir.fields(self.ir.streams) + self.segment.fields)
            while entry is not None:
                if self.discarding:
                    break
                job, ratio = entry
                image = rgbd._save_pair(self.session, job, manifest, f)
                row = job[2]
                self.segment.committed(row)
                self.ir.update(row, self.last)
                if self.last is not None:
                    self.rgb_gaps += max(0, row[8] - self.last[8] - 1)
                    self.depth_gaps += max(0, row[9] - self.last[9] - 1)
                else:
                    self.first = row
                self.last = row
                self.max_skew = max(self.max_skew, abs(row[4] - row[5]))
                self.count += 1
                self.coverage += ratio
                self.window_coverage += ratio
                if self.count % self.fps == 0:
                    if self.window_coverage / self.fps < 0.1 and not self.warned:
                        self.warned = True
                        self.log("提示：最近一秒的有效深度低于 10%，请检查距离及镜头遮挡。")
                    self.window_coverage = 0.
                self.movie.submit(image)
                entry = self.jobs.get()

    def summarize(self, issue):
        def fps(i):
            dt = self.last[i] - self.first[i] if self.count else 0
            return 1000 * (self.count - 1) / dt if dt > 0 else 0
        def incoming(i):
            if self.received[i] < 2:
                return 0.
            dt = self.last_seen[i] - self.first_seen[i]
            return 1000 * (self.received[i] - 1) / dt if dt > 0 and math.isfinite(dt) else 0.
        result = dict(complete=issue is None and self.count > 0, synthetic=False, pairs=self.count,
                      device=self.calibration["device"],
                      problem=str(issue) if issue else "", mp4=self.movie.ok,
                      mp4_issue=self.movie.issue, mp4_codec=self.movie.codec,
                      color_fps=fps(4), depth_fps=fps(5), max_skew_ms=self.max_skew,
                      received_color_fps=incoming(0), received_depth_fps=incoming(1),
                      color_counter_gaps=self.rgb_gaps, depth_counter_gaps=self.depth_gaps,
                      unmatched_color=max(0, self.received[0] - self.accepted),
                      unmatched_depth=max(0, self.received[1] - self.accepted),
                      accepted_pairs=self.accepted, png_workers=PNG_WORKERS,
                      raw_valid_fraction_sampled=self.coverage / self.count if self.count else 0.,
                      elapsed_sec=time.monotonic() - self.started_at, peak_queue_pairs=self.peak_queue,
                      queue_limit_pairs=self.limit, target_fps=self.fps)
        result.update(self.ir.summary(self.count, fps))
        if self.ir.streams == STEREO_IR:
            result["storage_profile"] = COMPACT_PROFILE
        self.segment.finalize(self.session, result)
        if self.session.is_dir():
            tmp = self.session / "summary.json.part"
            tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            tmp.replace(self.session / "summary.json")
        return result


class D455Capture:
    """Run one physical camera and stream detached frames to a nonblocking callback."""
    def __init__(self, on_rgb, output_dir=Path.home()/"Videos"/"camera_slam", log=print, *, fps=30,
                 manual_color=None, ir_streams=(), video_only=False):
        self.on_rgb, self.output_dir, self.log = on_rgb, Path(output_dir), log
        if fps not in MODES:
            raise ValueError("D455 PC 支持双 30 或双 60 fps。")
        self.fps = fps
        self.rgb, default_color = MODES[fps]
        self.depth = DEPTH
        self.ir_streams = tuple(sorted(ir_streams))
        if self.ir_streams not in ((), (1,), (2,), (1, 2)):
            raise ValueError("IR 流索引仅支持 1、2 或 1 2。")
        self.mode = "RGB-D" + (" + " + record_ir.label(self.ir_streams) if self.ir_streams else "")
        self.with_imu = self.ir_streams == STEREO_IR and not video_only
        self._motion = None
        if self.with_imu:
            self.mode += " + IMU"
        self.color = tuple(manual_color) if manual_color is not None else default_color
        if (len(self.color) != 3 or not all(math.isfinite(x) for x in self.color)
                or not 1 <= self.color[0] <= 10000 // fps):
            raise ValueError(f"请指定有效的曝光、增益和白平衡。{fps} fps 的曝光上限为 {10000//fps}。")
        self.max_skew_ms = 500 / fps
        self.pair_count = 0
        self.state = "starting"
        self.depth_warning = False
        self.error = self.record_error = self.last_session = self.last_summary = None
        self.last_discarded = False
        self._discard_pending = False
        self._writer = None
        self._last_count = 0
        self._lock = threading.Lock()
        self._closing = threading.Event()
        self._thread = threading.Thread(target=self._run, name="D455 PC capture")

    @property
    def count(self):
        writer = self._writer
        return writer.count if writer is not None else self._last_count

    def start(self):
        self._thread.start()

    def toggle(self):
        return self._change(None)

    def set_recording(self, enabled: bool) -> bool:
        """Return true only when a state transition actually occurred."""
        return isinstance(enabled, bool) and self._change(enabled)

    def discard_recording(self) -> bool:
        """Stop the active recording and delete all temporary files without saving."""
        with self._lock:
            if self._closing.is_set() or self.error is not None:
                return False
            if self.state != "recording":
                return False
            self._discard_pending = True
            self.state = "discarding"
        self.log(f"放弃本段 {self.mode} 录制：正在清理临时文件（不保存）…")
        return True

    def _change(self, enabled):
        with self._lock:
            if self._closing.is_set() or self.error is not None:
                return False
            if self.state == "preview" and enabled is not False:
                self.record_error = self.last_summary = self.last_session = None
                self.last_discarded = False
                self._discard_pending = False
                self._last_count = 0
                self.state = "recording"
                message = f"开始录制 {self.mode}，头显音量＋停止保存，音量－放弃不保存（电脑 R 保存 / X 放弃）。"
            elif self.state == "recording" and enabled is not True:
                self._discard_pending = False
                self.state = "saving"
                message = f"正在保存本段 {self.mode} 数据…"
            else:
                return False
        self.log(message)
        return True

    def close(self):
        self._closing.set()
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join()

    def _run(self):
        try:
            self._open_camera()
        except Exception as exc:
            self.error = exc.with_traceback(None)
        finally:
            self.state = "error" if self.error is not None else "closed"

    def _open_camera(self):
        context = rs.context()
        device, serial = _select_d455(context.query_devices())
        usb = camera.usb_type(device)
        if not usb.startswith("3"):
            raise RuntimeError(f"D455 当前是 USB {usb}。高清 RGB-D 需要 USB 3.x，请检查数据线和接口后重新启动。")
        self.log(f"已识别 D455，序列号 {serial}，USB {usb}。")
        cfg = rs.config()
        cfg.enable_device(serial)
        requested = ((rs.stream.color, self.rgb, rs.format.bgr8), (rs.stream.depth, self.depth, rs.format.z16))
        for stream, size, fmt in requested:
            cfg.enable_stream(stream, *size, fmt, self.fps)
        if self.ir_streams:
            record_ir.enable(cfg, self.ir_streams, self.depth, self.fps)
            self.log(f"请求 {self.mode}，红外 Y8 848×480 @ {self.fps} fps。")
        pipe = rs.pipeline(context)
        source = _FrameSource() if self.fps == 60 else pipe
        try:
            active = pipe.start(cfg, source.queue) if self.fps == 60 else pipe.start(cfg)
        except RuntimeError as exc:
            if not self.ir_streams:
                raise
            raise RuntimeError(f"无法启动 {self.mode} @ {self.fps} fps。请检查 USB 3.x、相机占用并运行 IR 检测。"
                               f"未自动降帧或关闭 IR。SDK 详情 {exc}") from exc
        try:
            active_device, active_serial = _select_d455([active.get_device()])
            if active_serial != serial:
                raise RuntimeError("启动过程中 D455 已变更。请检查连接并重新启动。")
            for stream, size, fmt in requested:
                p = active.get_stream(stream).as_video_stream_profile()
                if (p.width(), p.height(), p.fps(), p.format()) != (*size, self.fps, fmt):
                    raise RuntimeError(f"{stream} 实际视频格式与请求不一致。")
            args = SimpleNamespace(auto_color=False, fixed_color=True, manual_color=list(self.color))
            with camera.color_controls(source, active, args) as settings:
                actual = tuple(settings[k] for k in camera.COLOR_FIELDS)
                if actual != self.color:
                    raise RuntimeError(f"相机回读参数 {actual} 与请求的曝光、增益及白平衡 {self.color} 不同。")
                self._calibration = rgbd._calibration(active)
                record_ir.calibrate(self._calibration, active, self.ir_streams, rgbd._intrinsics)
                info = self._calibration["device"]
                if info["serial_number"] != serial:
                    raise RuntimeError("D455 标定信息中的序列号与当前相机不一致。")
                info["product_id"] = active_device.get_info(rs.camera_info.product_id).upper()
                self._calibration.update(color_settings=settings, recording_device="D455 PC",
                                         requested_color=dict(zip(camera.COLOR_FIELDS, self.color)),
                                         pairing={"max_skew_ms": self.max_skew_ms})
                with d455_segment.motion_stream(active, self.with_imu) as motion:
                    self._motion = motion
                    d455_segment.calibrate(active, self._calibration, motion)
                    if motion is not None:
                        streams = motion.calibration["streams"]
                        self.log(f"IMU 已启动，陀螺仪 {streams['gyro']['fps']} Hz，"
                                 f"加速度计 {streams['accel']['fps']} Hz。按各自采样率记录。")
                        for warning in motion.calibration["warnings"]:
                            self.log(warning)
                    try:
                        self._capture(source)
                    except Exception as exc:
                        if self._writer is not None:
                            self.record_error = exc.with_traceback(None)
                        raise
                    finally:
                        self._flush(wait=True)
                        self._motion = None
        finally:
            pipe.stop()

    def _flush(self, wait=False):
        writer = self._writer
        if self._discard_pending:
            if writer is not None:
                writer.abort()
                if not wait and writer.is_alive():
                    return
                writer.join()
                if writer.segment.motion is not None:
                    try:
                        writer.segment.motion.end(None)
                    except Exception:
                        pass
                session = writer.session
                self._writer = None
                if session.exists():
                    shutil.rmtree(session, ignore_errors=True)
                self.log(f"已放弃本段录制并删除临时目录 {session.name}（未保存，不计入条数）。")
            self._last_count = 0
            self.last_session = None
            self.last_summary = None
            self.record_error = None
            self.last_discarded = True
            self._discard_pending = False
            if not wait:
                with self._lock:
                    self.state = "preview"
            return
        if writer is not None:
            writer.finish()
            if not wait and writer.is_alive():
                return
            writer.join()
            self._last_count = writer.count
            self._writer = None
            self.last_discarded = False
            self.record_error = writer.error or self.record_error
            if not writer.count and not self.record_error:
                self.record_error = RuntimeError("未收到完整 RGB-D 帧。")
            if writer.count:
                self.last_session = writer.session
                self.log(f"已保存 {writer.count} 组 {self.mode} 至 {writer.session}")
                if not writer.movie.ok:
                    self.log(f"MP4 未完成，RGB-D 图像已保留。{writer.movie.issue}")
                if writer.rgb_gaps or writer.depth_gaps:
                    self.log(f"帧号间隔，RGB 缺 {writer.rgb_gaps} 帧，深度缺 {writer.depth_gaps} 帧。")
            try:
                self.last_summary = writer.summarize(self.record_error)
                if self.with_imu and writer.count:
                    imu = self.last_summary["imu"]
                    self.log(f"IMU 实存样本数 {imu['counts']}，帧号缺口 {imu['counter_gaps']}。")
                    if not self.last_summary["capture_complete"]:
                        self.log(f"注意，IMU 或硬件时间戳不完整，请运行质检。"
                                 f"视频硬件戳缺失 {self.last_summary['video_hardware_missing']}。"
                                 f"IMU 异常 {imu.get('errors', [])}")
                if self.ir_streams:
                    stats = self.last_summary
                    for key, rate in stats["ir_fps"].items():
                        self.log(f"实存 IR{key} 共 {writer.count} 帧，{rate:.2f} fps，"
                                 f"帧号缺口 {stats['ir_counter_gaps'][key]}，"
                                 f"与深度最大时差 {stats['ir_max_skew_ms'][key]:.2f} ms。")
                    if writer.ir.skipped:
                        self.log(f"有 {writer.ir.skipped} 个候选帧组因红外缺失、重复或不同步被跳过。")
                if writer.count > 1:
                    stats = self.last_summary
                    self.log(f"实存 RGB {stats['color_fps']:.2f} fps，深度 {stats['depth_fps']:.2f} fps，"
                             f"队列峰值 {writer.peak_queue}/{writer.limit}。")
            except Exception as exc:
                self.record_error = exc.with_traceback(None)
            if self.record_error:
                self.log(f"本段录制异常：{self.record_error}")
        elif not wait:
            self.record_error = self.record_error or RuntimeError("未收到完整 RGB-D 帧。")
        if not wait:
            with self._lock:
                self.state = "preview"

    def _capture(self, pipe):
        align = None if self.ir_streams == STEREO_IR else rs.align(rs.stream.color)
        if self.ir_streams == STEREO_IR:
            self.log(f"保存 {self.mode} 和 MP4 预览。原始图像、标定和 IMU 文件请一并保留。")
        ir = record_ir.Matcher(self.ir_streams, self.max_skew_ms)
        last_rgb = paired_rgb = paired_depth = -1
        samples = coverage = 0
        last_live = last_pair = time.monotonic()
        timeout = rgbd.FRAME_TIMEOUT_MS / 1000
        imu_deadline = last_live + timeout
        while not self._closing.is_set():
            if self._writer is not None and self._writer.error and self.state == "recording":
                self.set_recording(False)
            if self.state in ("saving", "discarding"):
                self._flush()
            ok, frames = pipe.try_wait_for_frames(100)
            if self._closing.is_set():
                break
            now = time.monotonic()
            if now - last_live > timeout:
                raise RuntimeError("等待彩色画面超时，请检查 D455 连接。")
            if now - last_pair > timeout:
                if self.ir_streams:
                    raise RuntimeError(f"等待完整 {self.mode} 超时。{ir.reason or 'RGB 与深度未配对'}。请检查 USB 或试用 30 帧档。")
                raise RuntimeError("等待配对深度超时，请检查相机。")
            if not ok:
                continue
            color = frames.get_color_frame()
            depth = frames.get_depth_frame()
            recording = self.state == "recording"
            if recording:
                if self._writer is None:
                    self._writer = _Recording(self.output_dir, self._calibration, align, self.log, self._motion)
                    self._writer.start()
                    self.log(f"本段目录：{self._writer.session}")
                self._writer.observe(color, depth)
            if not color:
                continue
            ci = color.get_frame_number()
            if ci > last_rgb:
                last_rgb, last_live = ci, now
                if self.on_rgb is not None:
                    self.on_rgb(np.array(color.get_data(), copy=True))
            if not depth or ci <= paired_rgb or depth.get_frame_number() <= paired_depth:
                continue
            skew = abs(color.get_timestamp() - depth.get_timestamp())
            if (color.get_frame_timestamp_domain() != depth.get_frame_timestamp_domain() or
                    not math.isfinite(skew) or skew > self.max_skew_ms):
                continue
            # Fetch both native Y8 images before alignment. Only accept complete sets.
            ir_frames = ir.match(frames, depth) if self.ir_streams else {}
            if ir_frames is None:
                if recording:
                    self._writer.ir.skipped += 1
                continue
            last_pair = now
            paired_rgb, paired_depth = ci, depth.get_frame_number()
            self.pair_count += 1
            # Only a warning is sent to the HUD. Depth pixels never leave this PC.
            coverage += rgbd._depth_coverage(depth)
            samples += 1
            if samples == self.fps:
                self.depth_warning = coverage / samples < .1
                samples = coverage = 0
            if self.state == "starting":
                if self._motion is not None:
                    missing = self._motion.missing_streams()
                    if missing:
                        if now >= imu_deadline:
                            raise RuntimeError(f"未收到 IMU 样本 {', '.join(missing)}，请检查 IMU 驱动和连接。")
                        continue
                self.state = "preview"
                domain = str(depth.get_frame_timestamp_domain()).split(".")[-1]
                self.log(f"相机时间域 {domain}。")
                if domain == "system_time":
                    self.log("注意：正在使用电脑软件时间戳。若同步检查出现缺帧，请检查这台相机在 Windows 的帧元数据设置。")
                self.log(f"D455 {self.mode} 已就绪，RGB {self.rgb[0]}×{self.rgb[1]}，"
                         f"深度 {self.depth[0]}×{self.depth[1]}，目标 {self.fps} fps。")
                continue
            if not recording or self.state != "recording":
                continue
            if not self._writer.submit(frames, color, depth, ir_frames):
                self.set_recording(False)
            del color, depth, frames, ir_frames
