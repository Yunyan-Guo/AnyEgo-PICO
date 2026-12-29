"""Probe a RealSense camera, record video, or capture an RGB-D dataset."""

import argparse
from contextlib import contextmanager
from datetime import datetime
import json
import math
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile
import time

import cv2
import numpy as np
import pyrealsense2 as rs

from record_rgbd import write_rgbd
import record_ir


OUTPUT_DIR = Path.home()/"Videos"/"camera_slam"
VGA_SIZE = (640, 480)
HD_COLOR_SIZES = {
    "0B5C": (1280, 800),  # D455
    "0B3A": (1280, 720),  # D435i
}
FPS = 30
USB2_RGBD_FPS = 15
FRAME_TIMEOUT_MS = 5000
D430I_PID = "0B4B"
CAMERA_PIDS = {
    "d435i": {"0B3A", D430I_PID},
    "d455": {"0B5C"},
}
AUTO_CONTROLS = (rs.option.enable_auto_exposure, rs.option.enable_auto_white_balance)
MANUAL_CONTROLS = (rs.option.exposure, rs.option.gain, rs.option.white_balance)
COLOR_FIELDS = ("exposure", "gain", "white_balance")


def load_color_profile(path: Path, camera: str, serial: str) -> list[float]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["camera"] != camera or data["serial_number"] != serial:
            raise ValueError("different camera")
        values = [data[k] for k in COLOR_FIELDS]
        if not all(type(x) in (float, int) and math.isfinite(x) for x in values):
            raise ValueError("invalid settings")
        return values
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise RuntimeError(f"Invalid RGB profile {path}. Use --recalibrate to replace it.") from exc


def save_color_profile(path: Path, camera: str, serial: str, settings: dict):
    data = {"camera": camera, "serial_number": serial, **{k: settings[k] for k in COLOR_FIELDS}}
    path.parent.mkdir(parents=True, exist_ok=True)
    # Preserve the previous preset if writing a replacement fails.
    tmp = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    try:
        with tmp:
            json.dump(data, tmp, indent=2, allow_nan=False)
            tmp.write("\n")
        Path(tmp.name).replace(path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    print(f"Saved fixed RGB settings to {path}", flush=True)


def positive_seconds(value: str) -> float:
    seconds = float(value)
    if seconds <= 0 or not math.isfinite(seconds * FPS):
        raise argparse.ArgumentTypeError("enter a finite number of seconds greater than zero")
    return seconds


def get_profiles(device: rs.device) -> list[rs.stream_profile]:
    return [
        profile
        for sensor in device.query_sensors()
        for profile in sensor.get_stream_profiles()
    ]


def has_rgb(profiles: list[rs.stream_profile]) -> bool:
    return any(profile.stream_type() == rs.stream.color for profile in profiles)


def has_depth(profiles: list[rs.stream_profile]) -> bool:
    return any(
        profile.stream_type() == rs.stream.depth and profile.format() == rs.format.z16
        for profile in profiles
    )


def has_left_ir(profiles: list[rs.stream_profile]) -> bool:
    return any(
        profile.stream_type() == rs.stream.infrared
        and profile.stream_index() == 1
        and profile.format() == rs.format.y8
        for profile in profiles
    )


def describe(device: rs.device) -> str:
    name = device.get_info(rs.camera_info.name)
    product_id = device.get_info(rs.camera_info.product_id)
    return f"{name} (PID {product_id})"


def usb_type(device: rs.device) -> str:
    info = rs.camera_info.usb_type_descriptor
    return device.get_info(info) if device.supports(info) else "unknown"


def color_profile(device: rs.device, rgbd: bool) -> tuple[int, int, int]:
    if usb_type(device).startswith("2"):
        return (*VGA_SIZE, USB2_RGBD_FPS if rgbd else FPS)
    pid = device.get_info(rs.camera_info.product_id).upper()
    return (*HD_COLOR_SIZES.get(pid, VGA_SIZE), FPS)


def supports_depth_profile(profiles, size, fps):
    for profile in profiles:
        if profile.stream_type() == rs.stream.depth and profile.format() == rs.format.z16:
            depth = profile.as_video_stream_profile()
            if (depth.width(), depth.height(), depth.fps()) == (*size, fps):
                return True
    return False


def wait_for_color_frames(pipeline, count: int):
    """Discard startup/transition frames, counting each color frame only once."""
    deadline = time.monotonic() + 10
    last_number = None
    while count:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError("Timed out waiting for the color sensor to settle.")
        frame = pipeline.wait_for_frames(max(1, int(remaining * 1000))).get_color_frame()
        if frame and (last_number is None or frame.get_frame_number() > last_number):
            last_number = frame.get_frame_number()
            count -= 1
    return frame


def metered_settings(sensor, frame, fps):
    # D400 RGB auto-exposure metadata may be missing or reflect an old manual
    # setting. Use the SDK readings as a starting point and check the image below.
    values = {option: sensor.get_option(option) for option in MANUAL_CONTROLS}
    values[rs.option.exposure] = min(values[rs.option.exposure], 10000 // fps)
    for option, metadata in (
        (rs.option.gain, rs.frame_metadata_value.gain_level),
        (rs.option.white_balance, rs.frame_metadata_value.white_balance),
    ):
        if frame.supports_frame_metadata(metadata):
            measured = frame.get_frame_metadata(metadata)
            limits = sensor.get_option_range(option)
            if measured > 0 and limits.min <= measured <= limits.max:
                values[option] = measured
    return values


def scene_stats(frame) -> tuple[float, float]:
    """Use the same scene under automatic controls as a brightness and color reference."""
    sample = np.asanyarray(frame.get_data())[::8, ::8]
    blue, green, red, _ = cv2.mean(sample)
    luminance = 0.114 * blue + 0.587 * green + 0.299 * red
    return luminance, (red - blue) / max(red + blue, 1)


def set_manual_option(sensor, option, value):
    limits = sensor.get_option_range(option)
    if not limits.min <= value <= limits.max:
        raise RuntimeError(f"{option} must be in [{limits.min:g}, {limits.max:g}], got {value:g}.")
    if limits.step > 0:
        value = limits.min + round((value - limits.min) / limits.step) * limits.step
    sensor.set_option(option, min(value, limits.max))


def match_scene(pipeline, sensor, frame, reference, fps):
    """Approximate the metered view when the camera reports stale auto settings."""
    target, target_balance = reference
    level, balance = scene_stats(frame)
    tolerance = max(5, 0.05 * target)

    def adjust(option, requested, maximum=math.inf):
        limits = sensor.get_option_range(option)
        value = max(limits.min, min(requested, limits.max, maximum))
        before = sensor.get_option(option)
        if abs(before - value) < limits.step:
            return False
        set_manual_option(sensor, option, value)
        return sensor.get_option(option) != before

    # Keep exposure within the frame period. Windows may quantize it to very
    # coarse steps, so use gain for the remaining error after measuring again.
    if abs(target - level) > tolerance:
        exposure = sensor.get_option(rs.option.exposure)
        if adjust(rs.option.exposure, exposure * (target / max(level, 1)) ** 2, 10000 // fps):
            level, balance = scene_stats(wait_for_color_frames(pipeline, 5))

    for _ in range(3):
        changed = False
        if abs(target - level) > tolerance:
            gain = sensor.get_option(rs.option.gain)
            changed = adjust(rs.option.gain, gain + max(gain, 32) * (target / max(level, 1) - 1))
        # Match the red/blue ratio of the reference, including colored scenes.
        # Only take small, bounded steps and re-measure before each correction.
        if level >= 30 and abs(target_balance - balance) > 0.025:
            wb = sensor.get_option(rs.option.white_balance)
            delta = max(-1000, min(1000, 15000 * (target_balance - balance)))
            changed = adjust(rs.option.white_balance, wb + delta) or changed
        if not changed:
            break
        level, balance = scene_stats(wait_for_color_frames(pipeline, 5))
    if abs(target - level) > max(8, 0.15 * target) or abs(target_balance - balance) > 0.08:
        print("Manual color differs from the metered scene. Check lighting or use --manual-color.")
        return False
    return True


@contextmanager
def color_controls(pipeline, active, args):
    """Apply RGB controls for this recording only, including on interrupted runs."""
    sensor = active.get_device().first_color_sensor()
    previous = {}
    for option in AUTO_CONTROLS + MANUAL_CONTROLS:
        if not sensor.supports(option) or sensor.is_option_read_only(option):
            if args.auto_color and option in MANUAL_CONTROLS:
                continue
            raise RuntimeError(f"RGB camera cannot set {option}. Check the camera or use --auto-color.")
        previous[option] = sensor.get_option(option)
    priority = rs.option.auto_exposure_priority
    if sensor.supports(priority) and not sensor.is_option_read_only(priority):
        previous[priority] = sensor.get_option(priority)
    try:
        if priority in previous:
            sensor.set_option(priority, 0)
        if args.manual_color is None:
            for option in AUTO_CONTROLS:
                sensor.set_option(option, 1)
        if args.auto_color:
            yield {"mode": "auto"}
            return

        fps = active.get_stream(rs.stream.color).fps()
        if args.manual_color is None:
            print("Metering RGB for about 2 seconds. Keep the scene and lighting steady.", flush=True)
            frame = wait_for_color_frames(pipeline, 2 * fps)
            reference = scene_stats(frame)
            targets = metered_settings(sensor, frame, fps)
        else:
            targets = dict(zip(MANUAL_CONTROLS, args.manual_color, strict=True))
            # The RGB exposure option is expressed in units of 100 microseconds.
            if targets[rs.option.exposure] > 10000 // fps:
                raise RuntimeError(f"RGB exposure must be in the frame period (up to {10000 // fps} at {fps} fps).")
        for option in AUTO_CONTROLS:
            sensor.set_option(option, 0)
        for option, value in targets.items():
            set_manual_option(sensor, option, value)
        # On preset reuse the automatic warm-up was skipped. Discard the
        # first two seconds in this case too, especially for D435i startup.
        use_preset = args.fixed_color and args.manual_color is not None
        if use_preset:
            print("Warming up with fixed RGB settings for about 2 seconds.", flush=True)
        settled = wait_for_color_frames(pipeline, 2 * fps if use_preset else 5)
        matched = True
        if args.manual_color is None:
            matched = match_scene(pipeline, sensor, settled, reference, fps)
        if any(sensor.get_option(option) != 0 for option in AUTO_CONTROLS):
            raise RuntimeError("The RGB camera did not lock exposure and white balance.")
        settings = {
            "mode": "locked",
            "exposure": sensor.get_option(rs.option.exposure),
            "gain": sensor.get_option(rs.option.gain),
            "white_balance": sensor.get_option(rs.option.white_balance),
            "source": "manual" if args.manual_color is not None else "warmup",
        }
        if args.fixed_color and not matched:
            settings["metering_matched"] = False
            print("Warning: recording this session only. Fixed RGB settings will not be saved. "
                  "Check lighting, then run with --recalibrate.", flush=True)
        print(
            f"RGB locked (SDK values): --manual-color {settings['exposure']:g} "
            f"{settings['gain']:g} {settings['white_balance']:g}",
            flush=True,
        )
        yield settings
    finally:
        # Setting gain or exposure can disable auto mode, so restore the flags last.
        for option, value in reversed(previous.items()):
            try:
                if sensor.get_option(option) != value:
                    sensor.set_option(option, value)
            except RuntimeError as exc:
                print(f"Could not restore RGB {option}: {exc}", file=sys.stderr)


def read_image(pipeline: rs.pipeline, left_ir: bool) -> np.ndarray:
    frames = pipeline.wait_for_frames(FRAME_TIMEOUT_MS)
    frame = frames.get_infrared_frame(1) if left_ir else frames.get_color_frame()
    if not frame:
        stream_name = "left infrared" if left_ir else "RGB color"
        raise RuntimeError(f"The RealSense pipeline did not deliver a {stream_name} frame.")
    image = np.asanyarray(frame.get_data())
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if left_ir else image


def write_mp4(
    pipeline: rs.pipeline, seconds: float | None, fps: int, camera: str | None, left_ir: bool
) -> None:
    # Wait for the first frame before creating a video file.
    image = read_image(pipeline, left_ir)
    size = (image.shape[1], image.shape[0])
    max_frames = math.ceil(seconds * fps) if seconds is not None else None
    mode = "ir_left" if left_ir else "rgb"
    prefix = f"{camera}_{mode}" if camera else "realsense"
    stream_name = "left infrared (grayscale)" if left_ir else "RGB"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    destination = OUTPUT_DIR / f"{prefix}_{timestamp}.mp4"
    staging = destination.with_suffix(".part.mp4")
    writer = cv2.VideoWriter()
    frames_written = 0
    try:
        codec = cv2.VideoWriter_fourcc(*"mp4v")
        if not writer.open(str(staging), codec, fps, size):
            raise RuntimeError(f"Could not open the MP4 writer for {staging}.")
        print(
            f"Recording {stream_name} at {size[0]}x{size[1]} @ {fps} fps. Press Ctrl+C to stop.",
            flush=True,
        )
        while True:
            writer.write(image)
            frames_written += 1
            if max_frames is not None and frames_written >= max_frames:
                break
            image = read_image(pipeline, left_ir)
    except KeyboardInterrupt:
        print("\nStopping recording...", flush=True)
    finally:
        writer.release()
        if frames_written == 0:
            staging.unlink(missing_ok=True)
        else:
            # Publish the recording only after closing the writer and decoding a frame.
            video = cv2.VideoCapture(str(staging))
            try:
                readable, _ = video.read()
            finally:
                video.release()
            if not readable:
                staging.unlink(missing_ok=True)
                raise RuntimeError("The MP4 writer did not produce a playable recording.")
            staging.rename(destination)
            print(f"Saved {frames_written} frames to {destination}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    record_ir.add_arguments(parser)
    parser.add_argument("--video-only", action="store_true", help="Explicitly omit IMU in D455 stereo IR mode")
    parser.add_argument(
        "--camera", choices=CAMERA_PIDS, help="select the camera by model, including D430i mode for d435i"
    )
    parser.add_argument(
        "--mode", choices=("video", "rgbd"), default="video",
        help="record a standalone MP4 or a paired RGB-D dataset",
    )
    parser.add_argument(
        "--depth-width", type=int, choices=(640, 848), default=640,
        help="raw Z16 width for RGB-D capture (height 480, default width 640)",
    )
    parser.add_argument(
        "--preview", action="store_true",
        help="open the live RGB-D viewer; R toggles recording, Q exits. --seconds limits each recording",
    )
    lighting = parser.add_mutually_exclusive_group()
    lighting.add_argument(
        "--auto-color", action="store_true",
        help="keep RGB exposure and white balance automatic instead of locking them after warm-up",
    )
    lighting.add_argument(
        "--manual-color", type=float, nargs=3, metavar=("EXPOSURE", "GAIN", "WHITE_BALANCE"),
        help="reuse the three RGB settings printed by an earlier recording, in SDK units",
    )
    parser.add_argument(
        "--fixed-color", action="store_true",
        help="record HD RGB-D, saving and reusing exposure, gain and white balance per camera (default D455)",
    )
    parser.add_argument(
        "--recalibrate", action="store_true",
        help="meter the scene again and replace this camera's fixed settings after a successful recording",
    )
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--probe", action="store_true", help="show camera model, USB speed and stream availability")
    options.add_argument("--seconds", type=positive_seconds, help="capture this many seconds at the selected frame rate")
    args = parser.parse_args()
    ir_streams = record_ir.selected(parser, args)
    if ir_streams and args.mode != "rgbd":
        parser.error("--ir requires --mode rgbd")
    if args.preview and args.mode != "rgbd":
        parser.error("--preview requires --mode rgbd")
    depth_size = (args.depth_width, 480)
    if args.mode != "rgbd" and args.depth_width != 640:
        parser.error("--depth-width 848 requires --mode rgbd")
    if args.fixed_color:
        args.camera = args.camera or "d455"
        if args.mode != "rgbd" or args.auto_color:
            parser.error("--fixed-color requires --mode rgbd and cannot be used with --auto-color")
    if args.recalibrate and (not args.fixed_color or args.manual_color is not None or args.probe):
        parser.error("--recalibrate requires --fixed-color without --manual-color or --probe")

    try:
        context = rs.context()
        devices = list(context.query_devices())
        if not devices:
            raise RuntimeError("No connected RealSense camera was found.")

        if args.camera:
            pids = CAMERA_PIDS[args.camera]
            devices = [
                device for device in devices
                if device.get_info(rs.camera_info.product_id).upper() in pids
            ]
            if not devices:
                raise RuntimeError(f"No connected RealSense matches --camera {args.camera}.")

        if args.probe:
            for device in devices:
                profiles = get_profiles(device)
                rgb = "available" if has_rgb(profiles) else "unavailable"
                message = f"{describe(device)} | USB {usb_type(device)} | RGB: {rgb}"
                if args.mode == "rgbd":
                    depth = "available" if has_depth(profiles) else "unavailable"
                    message += f" | Z16 depth: {depth}"
                if args.camera == "d435i":
                    ir = "available" if has_left_ir(profiles) else "unavailable"
                    message += f" | Left IR: {ir}"
                if has_rgb(profiles):
                    width, height, rate = color_profile(device, args.mode == "rgbd")
                    if args.fixed_color and width != 1280:
                        message += " | Fixed HD recording unavailable. Connect via USB 3.x."
                    else:
                        message += f" | RGB target: {width}x{height} @ {rate} fps"
                        if args.mode == "rgbd":
                            supported = supports_depth_profile(profiles, depth_size, rate)
                            status = "available" if supported else "unavailable"
                            message += f" | Z16 {args.depth_width}x480 @ {rate} fps: {status}"
                            for i in ir_streams:
                                listed = any(p.stream_type() == rs.stream.infrared and p.stream_index() == i
                                             and p.format() == rs.format.y8 and p.fps() == rate
                                             and (p.as_video_stream_profile().width(),p.as_video_stream_profile().height()) == depth_size
                                             for p in profiles)
                                message += f" | IR{i} Y8 listed: {listed}"
                print(message)
            return 0

        if len(devices) != 1:
            if args.camera:
                raise RuntimeError(f"More than one device matches --camera {args.camera}.")
            raise RuntimeError("Connect only the RealSense camera you want to record.")
        device = devices[0]
        profiles = get_profiles(device)
        config = rs.config()
        serial = device.get_info(rs.camera_info.serial_number)
        config.enable_device(serial)
        preset = None
        reuse = False
        left_ir = False
        rgbd = args.mode == "rgbd"
        if rgbd:
            if not has_rgb(profiles):
                raise RuntimeError(
                    f"RGB-D requires a color stream, which is unavailable on {describe(device)}. "
                    "Use --mode video for the standalone video mode."
                )
            if not has_depth(profiles):
                raise RuntimeError(f"RGB-D requires Z16 depth, which is unavailable on {describe(device)}.")
        if has_rgb(profiles):
            width, height, capture_fps = color_profile(device, rgbd)
            if args.fixed_color:
                if width != 1280 or capture_fps != FPS:
                    raise RuntimeError("Fixed recording requires HD at 30 fps. Connect via USB 3.x.")
                if not re.fullmatch(r"[A-Za-z0-9_-]+", serial):
                    raise RuntimeError("Missing or invalid camera serial number for fixed settings.")
                preset = OUTPUT_DIR / "_color_profiles" / f"{args.camera}_{serial}.json"
                reuse = args.manual_color is None and not args.recalibrate and preset.exists()
                if reuse:
                    args.manual_color = load_color_profile(preset, args.camera, serial)
                    print(f"Using saved RGB settings from {preset}", flush=True)
            if rgbd and args.depth_width == 848 and not supports_depth_profile(profiles, depth_size, capture_fps):
                raise RuntimeError(
                    f"{describe(device)} does not advertise 848x480 Z16 at {capture_fps} fps. "
                    "Check USB 3.x or use record_fixed.cmd for 640x480."
                )
            if usb_type(device).startswith("2"):
                print(
                    f"USB {usb_type(device)} detected. Using {width}x{height} @ {capture_fps} fps. "
                    "Connect via USB 3.x for HD RGB at 30 fps.", flush=True,
                )
            config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, capture_fps)
            if rgbd:
                config.enable_stream(rs.stream.depth, *depth_size, rs.format.z16, capture_fps)
                if ir_streams and not usb_type(device).startswith("3"):
                    raise RuntimeError("RGB-D + IR requires a USB 3.x data connection for this recorder.")
                record_ir.enable(config, ir_streams, depth_size, capture_fps)
        elif args.camera == "d435i" and device.get_info(rs.camera_info.product_id).upper() == D430I_PID:
            if not has_left_ir(profiles):
                raise RuntimeError(f"Left infrared stream unavailable on {describe(device)}.")
            left_ir = True
            config.enable_stream(rs.stream.infrared, 1, rs.format.y8, 0)
            print(f"{describe(device)} has no RGB stream. Using left infrared (grayscale).", flush=True)
        else:
            raise RuntimeError(f"RGB color stream unavailable on {describe(device)}.")

        pipeline = rs.pipeline(context)
        try:
            active = pipeline.start(config)
        except RuntimeError as exc:
            raise RuntimeError(f"Could not start recording on {describe(device)}: {exc}") from exc
        try:
            if left_ir:
                fps = active.get_stream(rs.stream.infrared).fps()
                write_mp4(pipeline, args.seconds, fps, args.camera, True)
                return 0

            color = active.get_stream(rs.stream.color).as_video_stream_profile()
            if (color.width(), color.height(), color.fps()) != (width, height, capture_fps):
                raise RuntimeError("Active RGB resolution or frame rate differs from the requested profile.")
            if rgbd:
                depth = active.get_stream(rs.stream.depth).as_video_stream_profile()
                if (depth.width(), depth.height(), depth.fps()) != (*depth_size, capture_fps) or depth.format() != rs.format.z16:
                    raise RuntimeError(
                        f"Expected {args.depth_width}x480 Z16 at {capture_fps} fps, got "
                        f"{depth.width()}x{depth.height()} {depth.format()} at {depth.fps()} fps."
                    )
            with color_controls(pipeline, active, args) as settings:
                if reuse:
                    if [settings[k] for k in COLOR_FIELDS] != args.manual_color:
                        raise RuntimeError("Camera did not apply the saved RGB settings. Check the device or use --recalibrate.")
                    settings["source"] = "saved"
                if rgbd:
                    capture = write_rgbd
                    if args.preview:
                        from live_rgbd import run_preview
                        capture = run_preview
                    session = capture(
                        pipeline, active, OUTPUT_DIR, args.camera or "realsense", args.seconds,
                        color_settings=settings, ir_streams=ir_streams, video_only=args.video_only,
                    )
                    if (session is not None and preset is not None and not reuse and settings.get("metering_matched", True)
                            and (session / "rgb" / "000000.png").exists()):
                        save_color_profile(preset, args.camera, serial, settings)
                else:
                    write_mp4(pipeline, args.seconds, color.fps(), args.camera, False)
        finally:
            pipeline.stop()
        return 0
    except KeyboardInterrupt:
        print("\nRecording canceled.", file=sys.stderr)
        return 130
    except (RuntimeError, OSError, cv2.error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
