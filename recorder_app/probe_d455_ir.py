"""D455 四路视频、硬件时间、曝光参数与 IMU 短测，不改曝光、不录图、不需要 PICO。"""
import argparse
from contextlib import nullcontext
from datetime import datetime
import json
import math
import os
from pathlib import Path
import re
import time

import numpy as np
import pyrealsense2 as rs

import check_capture_metadata as checks
import d455_frame_details as details
import d455_imu as imu


class ProbeError(Exception):
    """Only fixed, non-identifying messages may enter the shared report."""


class ProbeMotion(imu.Motion):
    """Use the recorder's sensor setup and decoder without writing sample files."""
    def __init__(self, active):
        super().__init__(active)
        self.testing = False
        self.states = {name: checks._Stream(name) for name in imu.UNITS}
        self.stats = {name: dict(xyz=0, hardware_missing=0, invalid=0, continuous=True)
                      for name in imu.UNITS}
        self.unknown = 0

    def _receive(self, frame):
        with self._lock:
            if not self.testing:
                return
            stat = None
            try:
                name = imu.NAMES[frame.get_profile().stream_type()]
                stat = self.stats[name]
                _, row = imu._sample(frame)
                stat["xyz"] += 1
                stat["hardware_missing"] += int(row[3] is None)
                if stat["continuous"]:
                    try:
                        self.states[name].add(dict(zip(imu.FIELDS, row)))
                    except ValueError:
                        stat["continuous"] = False
            except Exception:
                if stat is None:
                    self.unknown += 1
                else:
                    stat["invalid"] += 1

    def finish(self, elapsed, report):
        with self._lock:
            self.testing = False
        report.update(imu=self.stats, imu_unknown_samples=self.unknown)
        good = not self.unknown
        for name, s in self.stats.items():
            target = self.calibration["streams"][name]["fps"]
            rate = self.states[name].rate if s["continuous"] else 0.
            s.update(target_fps=target, hardware_fps=round(rate, 3),
                     hardware_sources=sorted(self.states[name].sources))
            good &= (not s["invalid"] and not s["hardware_missing"] and s["continuous"]
                     and s["xyz"] >= max(2, .95 * target * elapsed - 2)
                     and math.isclose(rate, target, rel_tol=.05))
            hz = f"{rate:.2f}" if s["continuous"] and rate else "不可用"
            print(f"IMU {name}  有效 XYZ {s['xyz']} 条  无效 {s['invalid']} 条  "
                  f"硬件时间戳缺失 {s['hardware_missing']}  实测/目标 {hz}/{target} Hz")
        return good


def video_metadata(rows, config, report):
    """Use the same continuity and parameter checks as dataset export."""
    stats = report["video_metadata"] = {"stereo_baseline_m": config["stereo_baseline_m"]}
    print(f"双目基线 {config['stereo_baseline_m'] * 1000:.3f} mm")
    for name in details.STREAMS:
        count = sum(row[name + "_hardware_timestamp_ms"] != "" for row in rows)
        stats[name + "_hardware_frames"] = count
        print(f"{name}  硬件时间戳 {count}/{len(rows)}")
    for sensor in ("color", "depth"):
        options = config[sensor + "_options"]
        keys = ("exposure", "gain") if sensor == "color" else ("exposure", "gain", "emitter_enabled", "laser_power")
        stats[sensor + "_options"] = {k: options[k] for k in keys}
        unit = "×100 µs" if sensor == "color" else "µs"
        print(f"{sensor}  SDK 回读  曝光({unit}) {options['exposure']}  增益 {options['gain']}"
              + (f"  投射器模式 {options['emitter_enabled']}  激光功率 {options['laser_power']}"
                 if sensor == "depth" else ""))
    try:
        checks._video(rows, config, stats)
    except ValueError:
        print("视频帧号、硬件时间戳或曝光、增益、投射器信息未通过交付检查。")
        stats["valid"] = False
        return False
    stats["valid"] = True
    for name in ("color_exposure", "color_gain", "depth_exposure", "depth_gain", "depth_emitter"):
        print(f"{name}  逐帧元数据 {stats[name + '_metadata_frames']}/{len(rows)}  "
              f"来源 {stats[name + '_source']}")
    return True


def modes(fps):
    rgb = (848, 480) if fps == 60 else (1280, 800)
    return {
        "RGB": (rs.stream.color, 0, *rgb, rs.format.bgr8),
        "Depth": (rs.stream.depth, 0, 848, 480, rs.format.z16),
        "IR1": (rs.stream.infrared, 1, 848, 480, rs.format.y8),
        "IR2": (rs.stream.infrared, 2, 848, 480, rs.format.y8),
    }


def matches(profile, spec, fps):
    stream, index, w, h, fmt = spec
    if profile.stream_type() != stream or (index and profile.stream_index() != index):
        return False
    p = profile.as_video_stream_profile()
    return (p.width(), p.height(), p.format(), p.fps()) == (w, h, fmt, fps)


def check_image(frame, spec, name, fps):
    _, _, w, h, fmt = spec
    image = np.asanyarray(frame.get_data())
    shape = (h, w, 3) if name == "RGB" else (h, w)
    dtype = np.uint16 if name == "Depth" else np.uint8
    if (not matches(frame.get_profile(), spec, fps)
            or image.shape != shape or image.dtype != dtype):
        raise ProbeError(f"{name} 实际图像类型、尺寸或通道编号与请求不符。")
    return f"{w}x{h} {fmt.name.upper()} {image.dtype}"


class Samples:
    def __init__(self, fps, video_only=False):
        self.fps = fps
        self.specs = modes(fps)
        self.stats = {name: dict(frames=0, gaps=0, image=None) for name in self.specs}
        self.first = {}
        self.last = {}
        self.matches = {n: dict(count=0, max_skew_ms=None, domain_errors=0)
                        for n in ("RGB", "IR1", "IR2")}
        self.used = {}
        self.complete = 0
        self.rows = None if video_only else []

    def add(self, frames):
        current = {}
        color, depth = frames.get_color_frame(), frames.get_depth_frame()
        eyes = {i: frames.get_infrared_frame(i) for i in (1, 2)}
        for name, f in (("RGB", color), ("Depth", depth), ("IR1", eyes[1]), ("IR2", eyes[2])):
            if not f:
                continue
            stat = self.stats[name]
            if not stat["image"]:
                stat["image"] = check_image(f, self.specs[name], name, self.fps)
            num, ts, domain = f.get_frame_number(), f.get_timestamp(), f.get_frame_timestamp_domain()
            if not math.isfinite(ts):
                raise ProbeError(f"{name} 时间戳无效。请重新接入相机并复测。")
            prev = self.last.get(name)
            if prev and (num < prev[0] or domain != prev[2] or (num > prev[0] and ts <= prev[1])):
                raise ProbeError(f"{name} 帧号、时钟域或时间戳异常。请重新接入相机并复测。")
            current[name] = (num, ts, domain)
            if prev and num == prev[0]:
                continue
            self.first.setdefault(name, ts)
            self.last[name] = current[name]
            stat["frames"] += 1
            stat["gaps"] += num - prev[0] - 1 if prev else 0

        if "Depth" not in current:
            return
        dnum, dts, domain = current["Depth"]
        valid = set()
        for name, pair in self.matches.items():
            if name not in current:
                continue
            num, ts, clock = current[name]
            if domain != clock:
                pair["domain_errors"] += 1
                continue
            skew = abs(ts - dts)
            pair["max_skew_ms"] = max(pair["max_skew_ms"] or 0., skew)
            if skew <= 500 / self.fps:
                valid.add(name)
                a, b = self.used.get(name, (-1, -1))
                if num > a and dnum > b:
                    self.used[name] = (num, dnum)
                    pair["count"] += 1
        if (len(valid) == 3 and abs(current["IR1"][1]-current["IR2"][1]) <= 500/self.fps and
                all(row[0] > self.used.get(("all", n), -1) for n, row in current.items())):
            for n, row in current.items():
                self.used["all", n] = row[0]
            self.complete += 1
            if self.rows is not None:
                item = dict(zip(details.FIELDS, details.values(color, depth, eyes)))
                for name, stream in zip(self.specs, details.STREAMS):
                    num, ts, clock = current[name]
                    item[stream + "_frame_number"] = num
                    item[stream + "_timestamp_ms"] = ts
                    item[stream + "_timestamp_domain"] = str(clock)
                self.rows.append(item)

    def finish(self, elapsed, report):
        report.update(streams=self.stats, pairs_with_depth=self.matches,
                      paired_sets=self.complete, elapsed_s=round(elapsed, 3),
                      max_allowed_skew_ms=500 / self.fps)
        good = self.complete >= math.floor(self.fps * elapsed * .97)
        for name, stat in self.stats.items():
            dt = self.last[name][1] - self.first[name] if name in self.first else 0
            rate = (stat["frames"] - 1) * 1000 / dt if dt > 0 else 0
            stat["fps"] = round(rate, 3)
            good &= not stat["gaps"] and rate >= .983 * self.fps and stat["frames"] <= self.complete + 1
            print(f"{name}  {stat['image'] or '未收到画面'}  {stat['frames']} 帧  "
                  f"{rate:.2f} fps  帧号缺口 {stat['gaps']}")
        for name, pair in self.matches.items():
            skew = pair["max_skew_ms"]
            msg = "无同域时间戳" if skew is None else f"最大时差 {skew:.3f} ms"
            print(f"{name} 与 Depth 有效配对 {pair['count']}  {msg}")
        print(f"四路同时有效 {self.complete} 组")
        if not self.complete:
            raise ProbeError("未得到有效四路帧组。请检查 USB 连接、帧率及各路时间戳。")
        return good


def probe(fps, seconds, report, video_only=False):
    ctx = rs.context()
    info = rs.camera_info
    cameras = [d for d in ctx.query_devices() if d.supports(info.product_id)
               and d.get_info(info.product_id).upper() == "0B5C"]
    if len(cameras) != 1:
        raise ProbeError("未找到 D455。" if not cameras else "检测到多台 D455，请仅连接一台。")
    device = cameras[0]
    serial = device.get_info(info.serial_number)
    usb = device.get_info(info.usb_type_descriptor) if device.supports(info.usb_type_descriptor) else ""
    report["usb"] = usb if re.fullmatch(r"\d\.\d{1,2}", usb) else "unknown"
    if not serial or not report["usb"].startswith("3."):
        raise ProbeError("无法确认 D455 通过 USB 3.x 连接，请检查数据线和接口。")
    print(f"D455  USB {usb}  四路目标 {fps} fps")
    samples = Samples(fps, video_only)
    profiles = [p for sensor in device.query_sensors() for p in sensor.get_stream_profiles()]
    cfg = rs.config()
    cfg.enable_device(serial)
    report["listed"] = {}
    for name, spec in samples.specs.items():
        report["listed"][name] = any(matches(p, spec, fps) for p in profiles)
        stream, index, w, h, fmt = spec
        print(f"{name}  {w}×{h}  {fmt.name.upper()}  "
              f"{'SDK 已列出' if report['listed'][name] else '未单独列出，将尝试实际开启'}")
        if index:
            cfg.enable_stream(stream, index, w, h, fmt, fps)
        else:
            cfg.enable_stream(stream, w, h, fmt, fps)
    pipe = rs.pipeline(ctx)
    queue = rs.frame_queue(8, True)
    report["stage"] = "启动四路"
    active = pipe.start(cfg, queue)
    try:
        report["stage"] = "核验模式"
        if active.get_device().get_info(info.serial_number) != serial:
            raise ProbeError("启动过程中设备已变化，请只接一台 D455。")
        for name, spec in samples.specs.items():
            if not matches(active.get_stream(spec[0], spec[1] or -1), spec, fps):
                raise ProbeError(f"{name} 实际启用模式与请求不符。")
        if not video_only:
            report["stage"] = "启动 IMU"
        with nullcontext() if video_only else ProbeMotion(active) as motion:
            if motion is not None:
                report["stage"] = "读取双目标定与相机参数"
                left, right = (active.get_stream(rs.stream.infrared, i) for i in (1, 2))
                config = details.capture_config(active, {
                    "ir1_to_ir2": {"translation_m": left.get_extrinsics_to(right).translation}})
            report["stage"] = "读取画面"
            print(f"四路模式核验通过。预热 2 秒，随后检测 {seconds:g} 秒。")
            until = time.monotonic() + 2
            while time.monotonic() < until:
                queue.try_wait_for_frame(100)
            if motion is not None:
                with motion._lock:
                    motion.testing = True
            start = time.monotonic()
            while time.monotonic() < start + seconds:
                ok, frame = queue.try_wait_for_frame(100)
                if ok:
                    samples.add(frame.as_frameset())
            elapsed = time.monotonic() - start
            good = motion is None or motion.finish(elapsed, report)
            good &= samples.finish(elapsed, report)
            if motion is not None:
                good &= video_metadata(samples.rows, config, report)
            return good
    finally:
        pipe.stop()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fps", type=int, choices=[60, 30], default=60)
    parser.add_argument("--seconds", type=float, default=5.)
    parser.add_argument("--video-only", action="store_true", help="按旧版仅检测四路视频，不检查 IMU 和新增元数据")
    args = parser.parse_args(argv)
    if not 1 <= args.seconds <= 120:
        parser.error("检测时长应在 1 至 120 秒之间。")
    report = dict(target_fps=args.fps, seconds=args.seconds, video_only=args.video_only, stage="检查设备", status="failed")
    print("请先关闭其他占用相机的应用。本次保留相机当前曝光，不保存图像。")
    print("仅检测旧版四路视频。" if args.video_only else "同时检测 IMU 和视频元数据，不保存 IMU 原始样本。")
    try:
        passed = probe(args.fps, args.seconds, report, args.video_only)
        report["status"] = "pass" if passed else "review"
        code = 0 if passed else 1
        print("短测通过。" if passed else "部分检查未通过，请查看上方统计并复测。")
        print("现场光照和自动曝光可能影响短测。请用正式入口试录并检查最新录制，确认锁定曝光后的帧率和写盘能力。")
    except Exception as exc:
        # SDK messages can contain serial numbers and local paths.
        report["error"] = str(exc) if isinstance(exc, ProbeError) else "SDK 调用失败"
        print(f"{report['stage']}失败  {report['error']}")
        if report["stage"] == "启动 IMU":
            print("请检查 IMU 驱动。如需单独排查四路视频，可加 --video-only。")
        print("请关闭采集及 RealSense Viewer，确认只接一台 D455，使用 USB 3.x 数据线直连电脑后重试。")
        code = 2
    if code and args.fps == 60:
        print("如仍异常，可另行测试 30 fps 档。此工具不会自动降档。")
    try:
        folder = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "D455Pico" / "diagnostics"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / datetime.now().strftime("probe_ir_%Y%m%d_%H%M%S_%f.json")
        path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), "utf-8")
        print("可转发的诊断报告", path)
    except OSError:
        print("诊断报告写入失败，请检查用户目录写入权限。")
        return 2
    return code


if __name__ == "__main__":
    raise SystemExit(main())
