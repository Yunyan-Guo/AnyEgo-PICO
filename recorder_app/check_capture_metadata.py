"""Offline checks shared by the D455 quality report and dataset export.

Hardware clock values are checked separately from SDK-domain timestamps.
No camera is opened and raw samples are never altered or resampled.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

from ffs_geometry import _camera, _pose

from d455_segment import SCHEMA
VIDEO = ("color", "depth", "ir1", "ir2")
IMU = {"gyro": "rad/s", "accel": "m/s^2"}
WRAP_MS = (2**32) / 1000


def _number(value, label):
    try:
        val = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{label} 缺失或不是数值。") from None
    if not math.isfinite(val):
        raise ValueError(f"{label} 不是有限数值。")
    return val


def _elapsed(prev, cur, label):
    if cur > prev:
        return cur - prev
    # Raw 32-bit microsecond counters can roll over. Never accept arbitrary resets.
    if WRAP_MS - 1000 <= prev < WRAP_MS and 0 <= cur < 1000:
        return cur + WRAP_MS - prev
    raise ValueError(f"{label} 时间戳未递增。")


class _Stream:
    def __init__(self, name):
        self.name = name
        self.count = 0
        self.duration = 0.
        self.sources = set()

    def add(self, row, prefix=""):
        label = f"{self.name} 第 {self.count} 条"
        try:
            frame = int(row[prefix + "frame_number"])
        except (TypeError, ValueError):
            raise ValueError(f"{label} 帧号无效。") from None
        if frame < 0 or (self.count and frame != self.frame + 1):
            raise ValueError(f"{label} 帧号缺失、重复或倒退。")
        domain = row[prefix + "timestamp_domain"]
        ts = _number(row[prefix + "timestamp_ms"], label + " SDK 时间")
        hw = _number(row[prefix + "hardware_timestamp_ms"], label + " 硬件时间")
        src = row[prefix + "hardware_timestamp_source"]
        if not domain or (self.count and self.domain != domain):
            raise ValueError(f"{label} 时钟域缺失或发生变化。")
        if hw < 0 or src not in ("hardware_clock", "frame_timestamp"):
            raise ValueError(f"{label} 硬件时间戳来源无效。")
        if src == "hardware_clock":
            if domain.split(".")[-1] != "hardware_clock" or abs(ts - hw) > 1e-6:
                raise ValueError(f"{label} 不是设备硬件时钟或与原始时间戳不符。")
        elif prefix:
            us = _number(row[prefix + "frame_timestamp_us"], label + " 帧时间元数据")
            if abs(us / 1000 - hw) > 1e-6:
                raise ValueError(f"{label} 硬件时间戳与原始微秒值不符。")
        if self.count:
            _elapsed(self.ts, ts, label + " SDK")
            self.duration += _elapsed(self.hw, hw, label + " 硬件")
        self.count += 1
        self.frame, self.domain, self.ts, self.hw = frame, domain, ts, hw
        self.sources.add(src)

    @property
    def rate(self):
        return (self.count - 1) * 1000 / self.duration if self.duration else 0.


def _stereo(cal):
    _camera(cal["color_intrinsics"], "RGB")
    depth = _camera(cal["depth_intrinsics"], "Depth")
    rd, td = _pose(cal["depth_to_color"])
    rl, tl = _pose(cal["ir1_to_ir2"])
    baseline = _number(cal["video_metadata"]["stereo_baseline_m"], "双目基线")
    declared = _number(cal.get("stereo_baseline_m", baseline), "标定文件双目基线")
    if not math.isclose(declared, baseline, abs_tol=1e-6):
        raise ValueError("标定文件中的两处双目基线不一致。")
    if (baseline <= 0 or not np.allclose(rl, np.eye(3), atol=1e-5)
            or not np.allclose(tl, [-baseline, 0., 0.], rtol=1e-5, atol=1e-6)):
        raise ValueError("双目基线与 IR1 到 IR2 外参不一致。")
    poses = []
    for eye in ("1", "2"):
        intr = _camera(cal["ir_intrinsics"][eye], "IR" + eye)
        if (intr.width, intr.height) != (depth.width, depth.height):
            raise ValueError(f"IR{eye} 标定尺寸与深度不一致。")
        ri, ti = _pose(cal["ir_to_depth"][eye])
        rc, tc = _pose(cal["ir_to_color"][eye])
        if not (np.allclose(rd @ ri, rc, atol=1e-5) and np.allclose(rd @ ti + td, tc, atol=1e-5)):
            raise ValueError(f"IR{eye} 到 RGB 外参与经过深度相机的变换不一致。")
        poses.append((rc, tc))
    (r1, t1), (r2, t2) = poses
    if not (np.allclose(r2 @ rl, r1, atol=1e-5) and np.allclose(r2 @ tl + t2, t1, atol=1e-5)):
        raise ValueError("左右目到 RGB 外参与双目标定不一致。")
    return baseline


def _video(rows, meta, result):
    from d455_frame_details import FIELDS

    if tuple(meta.get("frame_fields", FIELDS)) != FIELDS:
        raise ValueError("标定文件声明的视频元数据列与采集格式不一致。")
    missing = set(FIELDS) - rows[0].keys()
    if missing:
        raise ValueError("frames.csv 缺少列 " + ", ".join(sorted(missing)))
    streams = {k: _Stream(k) for k in VIDEO}
    # The stereo imager's exposure and gain apply to depth and both IR streams.
    settings = {
        "color_exposure": ("color", "exposure", ["color_actual_exposure_us"]),
        "color_gain": ("color", "gain", ["color_gain_level"]),
        "depth_exposure": ("depth", "exposure", [k+"_actual_exposure_us" for k in VIDEO[1:]]),
        "depth_gain": ("depth", "gain", [k+"_gain_level" for k in VIDEO[1:]]),
        "depth_emitter": ("depth", "emitter_enabled", ["depth_frame_emitter_mode", "depth_frame_laser_power_mode"]),
    }
    measured = dict.fromkeys(settings, 0)
    for i, row in enumerate(rows):
        if None in row or None in row.values():
            raise ValueError(f"frames.csv 第 {i} 行列数不符。")
        for key, stream in streams.items():
            stream.add(row, key + "_")
        for key, (_, _, fields) in settings.items():
            values = [_number(row[name], name) for name in fields if row[name] != ""]
            if any(v < 0 or (v == 0 and key.endswith("exposure")) for v in values):
                raise ValueError(f"第 {i} 帧 {key} 元数据越界。")
            measured[key] += bool(values)
    for name, stream in streams.items():
        result[name + "_hardware_fps"] = stream.rate
        result[name + "_hardware_source"] = "+".join(sorted(stream.sources))
    for key, (sensor, option, _) in settings.items():
        readback = meta[sensor + "_options"].get(option)
        if readback is not None:
            val = _number(readback, key)
            if val < 0 or (option == "exposure" and val == 0):
                raise ValueError(f"相机回读参数 {key} 越界。")
            result[key + "_readback"] = val
        count = measured[key]
        if count < len(rows) and readback is None:
            raise ValueError(f"{key} 缺少逐帧元数据，且没有可用的 SDK 选项回读。")
        result[key + "_metadata_frames"] = count
        result[key + "_source"] = ("frame" if count == len(rows) else
                                   "frame+option" if count else "option")
    return streams["color"].duration


def _motion(folder, cal, saved, video_ms, result):
    if cal["schema"] != 1 or set(cal["streams"]) != set(IMU):
        raise ValueError("IMU 标定缺少陀螺仪或加速度计配置。")
    for name, unit in IMU.items():
        spec = cal["streams"][name]
        rate = _number(spec["fps"], name + " 标称采样率")
        path = f"imu/{name}.csv"
        if (rate <= 0 or spec["path"] != path or spec["format"] != "motion_xyz32f"
                or spec["unit"] != unit):
            raise ValueError(f"{name} 的路径、单位、格式或采样率不正确。")
        state = _Stream(name)
        with (folder / path).open(encoding="utf-8-sig", newline="") as src:
            reader = csv.DictReader(src)
            fields = reader.fieldnames or []
            required = {"frame_number", "timestamp_ms", "timestamp_domain", "hardware_timestamp_ms",
                        "hardware_timestamp_source", "x", "y", "z"}
            if not required.issubset(fields) or len(fields) != len(set(fields)):
                raise ValueError(f"{path} 缺少必需列或存在重复列。")
            for row in reader:
                if None in row or None in row.values():
                    raise ValueError(f"{path} 第 {state.count} 条样本列数不符。")
                for axis in "xyz":
                    _number(row[axis], f"{name} 第 {state.count} 条 {axis}")
                state.add(row)
        if state.count < 2 or state.count != saved["counts"][name]:
            raise ValueError(f"{name} 样本数不足或不符合 summary.json。")
        if saved["counter_gaps"][name] != 0 or saved["hardware_missing"][name] != 0:
            raise ValueError(f"{name} 存在帧号缺口或缺少硬件时间戳。")
        # Check for truncated streams without assuming a common timestamp epoch.
        if state.duration + 2 * 1000 / rate + 2 * 1000 / result["capture_video_fps"] < video_ms:
            raise ValueError(f"{name} 样本时长不足以覆盖本段视频。")
        result[name + "_frames"] = state.count
        result[name + "_fps"] = state.rate
        result[name + "_target_fps"] = rate
        result[name + "_seconds"] = state.duration / 1000
        result[name + "_hardware_source"] = "+".join(sorted(state.sources))
        result[name + "_clock"] = state.domain
        result[name + "_csv_MB"] = (folder / path).stat().st_size / 1e6
    if saved.get("queue_drops", 0) != 0:
        raise ValueError("IMU 写入队列发生丢包。")
    if saved.get("complete") is not True or saved.get("errors"):
        raise ValueError("IMU 采集不完整。" + " ".join(map(str, saved.get("errors") or [])))


def inspect_metadata(folder, cal, summary, rows):
    """Return scalar metrics for stereo + IMU clips; older layouts return {}."""
    if "capture_schema" not in cal and "capture_schema" not in summary:
        if ("imu" in cal or "imu" in summary or "video_metadata" in cal
                or (rows and "color_hardware_timestamp_ms" in rows[0])):
            raise ValueError("含新版采集字段但缺少 capture_schema。")
        return {}
    if any(d.get("capture_schema") != SCHEMA or d.get("storage_profile") != "compact_ir_v1"
           or d.get("ir_streams") != [1, 2] for d in (cal, summary)):
        raise ValueError("capture_schema、存储格式或双目标记不一致。")
    if not rows or summary.get("pairs") != len(rows):
        raise ValueError("采集帧数与清单不一致。")
    try:
        result = dict(capture_schema=SCHEMA, stereo_baseline_m=_stereo(cal),
                      capture_video_fps=_number(cal["color_fps"], "视频帧率"))
        if result["capture_video_fps"] <= 0:
            raise ValueError("标定视频帧率无效。")
        video_ms = _video(rows, cal["video_metadata"], result)
        if summary["video_hardware_missing"] != dict.fromkeys(VIDEO, 0):
            raise ValueError("视频各路硬件时间戳缺失或计数不一致。")
        _motion(Path(folder), cal["imu"], summary["imu"], video_ms, result)
        if summary.get("capture_complete") is not True:
            raise ValueError("summary.json 标记本段采集不完整。")
        return result
    except (OSError, KeyError, AttributeError, TypeError, OverflowError, csv.Error) as exc:
        raise ValueError(f"采集元数据或 IMU 文件缺失、格式不正确。{exc}") from exc
