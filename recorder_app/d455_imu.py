"""Record native D455 motion samples independently of the video synchronizer."""
from __future__ import annotations

import csv
import math
from pathlib import Path
from collections import deque
import queue
import shutil
import tempfile
import threading
import time

import pyrealsense2 as rs


FIELDS = ("frame_number", "timestamp_ms", "timestamp_domain", "hardware_timestamp_ms",
          "x", "y", "z", "hardware_timestamp_source")
UNITS = {"gyro": "rad/s", "accel": "m/s^2"}
NAMES = {rs.stream.gyro: "gyro", rs.stream.accel: "accel"}
PRE_ROLL_MS = 80
WRAP_MS = 2**32 / 1000.


def _profiles(device):
    """Use a separate sensor. Do not open or alter any active video sensor."""
    for sensor in device.query_sensors():
        streams = sensor.get_stream_profiles()
        if any(p.stream_type() in (rs.stream.color, rs.stream.depth, rs.stream.infrared) for p in streams):
            continue
        by_name = {name: [] for name in UNITS}
        for p in streams:
            name = NAMES.get(p.stream_type())
            if name and p.format() == rs.format.motion_xyz32f and p.fps() > 0:
                by_name[name].append(p)
        if all(by_name.values()):
            return sensor, {name: max(options, key=lambda p: p.fps()) for name, options in by_name.items()}
    raise RuntimeError("D455 未提供独立的陀螺仪和加速度计 XYZ32F 数据流，请检查 IMU 驱动及连接。")


def _finite(values, length):
    out = [float(v) for v in values]
    if len(out) != length or not all(math.isfinite(v) for v in out):
        raise ValueError("标定参数无效")
    return out


def _stream_info(profile, color, name, warnings):
    d = dict(fps=profile.fps(), unit=UNITS[name], format="motion_xyz32f",
             path=f"imu/{name}.csv", intrinsics=None, to_color=None)
    try:
        ext = profile.get_extrinsics_to(color)
        d["to_color"] = dict(rotation_column_major=_finite(ext.rotation, 9),
                             translation_m=_finite(ext.translation, 3))
    except (RuntimeError, ValueError, TypeError) as exc:
        warnings.append(f"{name} 到 RGB 的外参不可用。{exc}")
    try:
        intr = profile.as_motion_stream_profile().get_motion_intrinsics()
        data = [_finite(row, 4) for row in intr.data]
        if len(data) != 3:
            raise ValueError("IMU 内参矩阵尺寸无效")
        d["intrinsics"] = dict(data=data, noise_variances=_finite(intr.noise_variances, 3),
                               bias_variances=_finite(intr.bias_variances, 3))
    except (RuntimeError, ValueError, TypeError) as exc:
        warnings.append(f"{name} 内参不可用。{exc}")
    return d


def _sample(frame):
    name = NAMES[frame.get_profile().stream_type()]
    number = frame.get_frame_number()
    stamp = float(frame.get_timestamp())
    domain = frame.get_frame_timestamp_domain()
    vector = frame.as_motion_frame().get_motion_data()
    if not all(map(math.isfinite, (stamp, vector.x, vector.y, vector.z))):
        raise ValueError(f"{name} 时间戳或测量值无效")
    hw, source = None, ""
    if domain == rs.timestamp_domain.hardware_clock and stamp >= 0:
        hw, source = stamp, "hardware_clock"
    else:
        # RS2_FRAME_METADATA_FRAME_TIMESTAMP is device readout time in microseconds.
        key = rs.frame_metadata_value.frame_timestamp
        try:
            if frame.supports_frame_metadata(key):
                value = float(frame.get_frame_metadata(key)) / 1000.
                if math.isfinite(value) and value >= 0:
                    hw, source = value, "frame_timestamp"
        except (RuntimeError, ValueError, TypeError, OverflowError):
            pass
    return name, (number, stamp, str(domain), hw, vector.x, vector.y, vector.z, source)


class _Segment:
    """Detach numeric values in the callback. Only the worker touches temporary files."""
    def __init__(self):
        self.q = queue.Queue(8192)
        self.files = {}
        self.counts = dict.fromkeys(UNITS, 0)
        self.gaps = dict.fromkeys(UNITS, 0)
        self.missing = dict.fromkeys(UNITS, 0)
        self.dropped = 0
        self.decode_error = None
        self.errors = set()
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self._write, name="D455 motion CSV")
        self.thread.start()

    def put(self, entry):
        try:
            self.q.put_nowait(entry)
        except queue.Full:
            self.dropped += 1

    def _write(self):
        try:
            writers = {}
            for name in UNITS:
                f = self.files[name] = tempfile.TemporaryFile(mode="w+", encoding="utf8", newline="")
                writers[name] = csv.writer(f)
                writers[name].writerow(FIELDS)
            previous = {}
            while True:
                try:
                    name, row = self.q.get(timeout=.05)
                except queue.Empty:
                    if self.stopped.is_set() and self.q.empty():
                        break
                    continue
                number, stamp, domain, hw = row[:4]
                writers[name].writerow(row)
                self.counts[name] += 1
                self.missing[name] += int(hw is None)
                if name in previous:
                    n, last, clock, prev_hw = previous[name]
                    self.gaps[name] += max(0, number-n-1)
                    if number <= n or domain != clock:
                        self.errors.add(f"{name} 帧号未递增或时钟域变化")
                    wrap = (prev_hw is not None and hw is not None
                            and WRAP_MS - 1000 <= prev_hw < WRAP_MS and 0 <= hw < 1000)
                    if (stamp <= last and not (wrap and row[-1] == "hardware_clock")
                            or prev_hw is not None and hw is not None and hw <= prev_hw and not wrap):
                        self.errors.add(f"{name} 时间戳未递增")
                previous[name] = row[:4]
        except Exception as exc:
            self.errors.add(f"IMU 写入失败。{exc}")

    def finish(self, session):
        self.stopped.set()
        self.thread.join()
        try:
            if session is not None and set(self.files) == set(UNITS):
                with tempfile.TemporaryDirectory(dir=session, prefix=".imu-") as tmp:
                    staged = Path(tmp) / "samples"
                    staged.mkdir()
                    for name, f in self.files.items():
                        f.seek(0)
                        with (staged / f"{name}.csv").open("w", encoding="utf8", newline="") as dest:
                            shutil.copyfileobj(f, dest)
                    path = Path(session) / "imu"
                    if path.exists():
                        raise FileExistsError("本段已存在 imu 文件夹，未覆盖。")
                    staged.rename(path)
        finally:
            for f in self.files.values():
                f.close()
        if self.dropped:
            self.errors.add(f"IMU 写入积压，丢弃 {self.dropped} 条样本")
        if self.decode_error:
            self.errors.add(self.decode_error)
        for name in UNITS:
            if not self.counts[name]:
                self.errors.add(f"未收到 {name} 样本")
            if self.gaps[name]:
                self.errors.add(f"{name} 帧号缺口 {self.gaps[name]}")
            if self.missing[name]:
                self.errors.add(f"{name} 缺少 {self.missing[name]} 个硬件时间戳")
        return dict(complete=not self.errors and session is not None, counts=self.counts,
                    hardware_missing=self.missing, counter_gaps=self.gaps, queue_drops=self.dropped,
                    errors=sorted(self.errors))


class Motion:
    """One sensor lifetime, any number of independent press-to-record segments."""
    def __init__(self, active):
        self.active = active
        self.sensor = None
        self._opened = self._started = False
        self._restore = {}
        self._lock = threading.Lock()
        self._recent = deque(maxlen=512)
        self._segment = None
        self._accept = False
        self.calibration = dict(schema=1, streams={}, pre_roll_ms=PRE_ROLL_MS,
                                options={}, warnings=[], columns=list(FIELDS),
                                hardware_timestamp_ms="SDK hardware_clock or device frame_timestamp in us divided by 1000. Blank if unavailable.",
                                timestamp_ms="Unmodified SDK sample time in timestamp_domain",
                                sampling="independent SDK XYZ samples, no resampling or fusion")

    def _configure(self, option, label):
        warnings = self.calibration["warnings"]
        value = None
        try:
            if self.sensor.supports(option):
                value = float(self.sensor.get_option(option))
                if value != 0 and not self.sensor.is_option_read_only(option):
                    self._restore[option] = value
                    self.sensor.set_option(option, 0.)
                    value = float(self.sensor.get_option(option))
        except RuntimeError as exc:
            value = None
            warnings.append(f"IMU {label} 无法配置。{exc}")
        if value is None or not math.isfinite(value):
            value = None
            warnings.append(f"IMU {label} 无法回读")
        elif value:
            warnings.append(f"IMU {label} 仍已开启")
        self.calibration["options"][label] = value

    def __enter__(self):
        self.sensor, profiles = _profiles(self.active.get_device())
        try:
            self._configure(rs.option.global_time_enabled, "global_time_enabled")
            self._configure(rs.option.enable_motion_correction, "enable_motion_correction")
            color = self.active.get_stream(rs.stream.color)
            self.calibration["streams"] = {
                name: _stream_info(p, color, name, self.calibration["warnings"])
                for name, p in profiles.items()}
            self.sensor.open(list(profiles.values()))
            self._opened = True
            self.sensor.start(self._receive)
            self._started = True
        except Exception as exc:
            self._close()
            raise RuntimeError(f"无法开启 D455 独立 IMU 数据流。{exc}") from exc
        return self

    def _receive(self, frame):
        with self._lock:
            try:
                record = _sample(frame)
                self._recent.append((time.monotonic(), record))
                if self._accept:
                    self._segment.put(record)
            except Exception as exc:
                if self._accept:
                    self._segment.decode_error = f"IMU 读取失败。{exc}"

    def missing_streams(self):
        """A successful sensor.start() alone does not imply samples are arriving."""
        cutoff = time.monotonic() - .5
        with self._lock:
            live = {name for arrival, (name, _) in self._recent if arrival >= cutoff}
        return sorted(set(UNITS) - live)

    def begin(self):
        if not self._started or self._segment is not None:
            raise RuntimeError("IMU 尚未就绪或上一段尚未完成。")
        segment = _Segment()
        with self._lock:
            self._segment = segment
            cutoff = time.monotonic() - PRE_ROLL_MS / 1000.
            for arrival, record in self._recent:
                if arrival >= cutoff:
                    segment.put(record)
            self._accept = True

    def stop_segment(self):
        with self._lock:
            if self._accept:
                self._accept = False
                self._recent.clear()
                self._segment.stopped.set()

    def end(self, session):
        self.stop_segment()
        if self._segment is None:
            raise RuntimeError("没有待保存的 IMU 数据。")
        segment, self._segment = self._segment, None
        return segment.finish(session)

    def _close(self):
        try:
            if self._segment is not None:
                self.end(None)
        finally:
            try:
                if self._started:
                    self._started = False
                    self.sensor.stop()
            finally:
                try:
                    if self._opened:
                        self._opened = False
                        self.sensor.close()
                finally:
                    for option, value in self._restore.items():
                        try:
                            self.sensor.set_option(option, value)
                        except RuntimeError as exc:
                            self.calibration["warnings"].append(f"IMU 选项恢复失败。{exc}")
                    self._restore.clear()

    def __exit__(self, kind, error, tb):
        self._close()
