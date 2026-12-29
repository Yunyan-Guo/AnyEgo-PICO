"""Record paired RealSense RGB and depth frames for offline processing."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import pyrealsense2 as rs
import record_ir
import d455_segment

if sys.platform == "win32":
    import msvcrt


FRAME_TIMEOUT_MS = 5000
PNG_OPTIONS = [
    cv2.IMWRITE_PNG_COMPRESSION, 1,
    cv2.IMWRITE_PNG_STRATEGY, cv2.IMWRITE_PNG_STRATEGY_RLE,
]
ENCODERS = 6
FRAME_FIELDS = (
    "index",
    "color_path",
    "depth_raw_path",
    "depth_aligned_path",
    "color_timestamp_ms",
    "depth_timestamp_ms",
    "color_timestamp_domain",
    "depth_timestamp_domain",
    "color_frame_number",
    "depth_frame_number",
)


def _intrinsics(profile):
    intrinsics = profile.get_intrinsics()
    return {
        "width": intrinsics.width,
        "height": intrinsics.height,
        "fx": intrinsics.fx,
        "fy": intrinsics.fy,
        "cx": intrinsics.ppx,
        "cy": intrinsics.ppy,
        "distortion_model": str(intrinsics.model),
        "distortion_coefficients": list(intrinsics.coeffs),
    }


def _calibration(active):
    color = active.get_stream(rs.stream.color).as_video_stream_profile()
    depth = active.get_stream(rs.stream.depth).as_video_stream_profile()
    depth_to_color = depth.get_extrinsics_to(color)
    device = active.get_device()
    return {
        "device": {
            "name": device.get_info(rs.camera_info.name),
            "serial_number": device.get_info(rs.camera_info.serial_number),
        },
        "color_intrinsics": _intrinsics(color),
        "depth_intrinsics": _intrinsics(depth),
        "depth_to_color": {
            "rotation_column_major": list(depth_to_color.rotation),
            "translation_m": list(depth_to_color.translation),
        },
        "depth_scale_m_per_unit": device.first_depth_sensor().get_depth_scale(),
        "color_fps": color.fps(),
        "depth_fps": depth.fps(),
        "aligned_depth_geometry": {
            "pixel_grid": "color_intrinsics",
            "depth_values": "Original depth-camera Z values resampled onto the color grid.",
            "invalid_value": 0,
        },
    }


def _wait_for_pair(
    pipeline, align, max_skew_ms: float, after_frame_numbers: tuple[int, int] | None = None,
    *, cancelled=None, infrared=None,
):
    """Return None on a requested stop, even if the camera is not delivering frames."""
    deadline = time.monotonic() + FRAME_TIMEOUT_MS / 1000
    while time.monotonic() < deadline:
        remaining_ms = max(1, math.ceil((deadline - time.monotonic()) * 1000))
        if cancelled is None:
            frames = pipeline.wait_for_frames(remaining_ms)
        else:
            if cancelled():
                return None
            ok, frames = pipeline.try_wait_for_frames(min(100, remaining_ms))
            if not ok:
                continue
        color = frames.get_color_frame()
        depth = frames.get_depth_frame()
        if not color or not depth:
            continue
        if after_frame_numbers is not None:
            last_color, last_depth = after_frame_numbers
            if color.get_frame_number() <= last_color or depth.get_frame_number() <= last_depth:
                continue
        if color.get_frame_timestamp_domain() == depth.get_frame_timestamp_domain():
            skew_ms = abs(color.get_timestamp() - depth.get_timestamp())
            if not math.isfinite(skew_ms) or skew_ms > max_skew_ms:
                continue
        elif infrared:
            continue
        if infrared:
            eyes = infrared.match(frames, depth)
            if eyes is None:
                continue
            if align is None:
                return color, depth, None, eyes
        aligned_depth = align.process(frames).get_depth_frame()
        if aligned_depth:
            if infrared:
                return color, depth, aligned_depth, eyes
            return color, depth, aligned_depth
    if cancelled is not None and cancelled():
        return None
    if infrared:
        raise RuntimeError(f"Timed out waiting for synchronized RGB, depth and IR. {infrared.reason}")
    raise RuntimeError("Timed out waiting for new, time-matched RGB and depth frames.")


def _encode_images(images):
    buffers = []
    for image in images:
        ok, encoded = cv2.imencode(".png", image, PNG_OPTIONS)
        if not ok:
            raise RuntimeError("Failed to encode an RGB-D image as PNG.")
        buffers.append(encoded)
    return buffers


def _depth_coverage(frame):
    """Estimate scene coverage without modifying the raw Z16 depth image."""
    sample = np.asanyarray(frame.get_data())[::4, ::4]
    return float(np.mean((sample > 0) & (sample < 65535)))


def _stop_pressed():
    """Read a Windows console key without interrupting a file write."""
    while msvcrt.kbhit():
        key = msvcrt.getwch()
        if key in ("\x00", "\xe0"):
            msvcrt.getwch()  # Discard the second byte of an extended key.
        elif key in ("q", "Q"):
            return True
    return False


def _queue_pair(pool, index, pair, ir_frames=None):
    color, depth, aligned = pair
    # Detach from RealSense's small buffer pool before encoding in the background.
    color_image = np.array(color.get_data(), copy=True)
    depth_image = np.array(depth.get_data(), copy=True)
    if color_image.ndim != 3 or color_image.shape[2] != 3 or color_image.dtype != np.uint8:
        raise RuntimeError("Expected an 8-bit, three-channel color image.")
    if depth_image.ndim != 2 or depth_image.dtype != np.uint16:
        raise RuntimeError("Expected an unsigned 16-bit single-channel raw depth image.")
    filename = f"{index:06d}.png"
    paths = [Path(folder) / filename for folder in ("rgb", "depth_raw")]
    images = [color_image, depth_image]
    aligned_path = ""
    if aligned is not None:
        aligned_image = np.array(aligned.get_data(), copy=True)
        if aligned_image.shape != color_image.shape[:2] or aligned_image.dtype != np.uint16:
            raise RuntimeError("Expected a 16-bit depth image matching the color pixel grid.")
        paths.append(Path("depth_aligned") / filename)
        images.append(aligned_image)
        aligned_path = paths[-1].as_posix()
    elif set(ir_frames or ()) != {1, 2}:
        raise RuntimeError("Only stereo IR recordings can omit the SDK aligned depth image.")
    # Keep the CSV field positions stable even when there is no aligned PNG.
    row = (
        index,
        paths[0].as_posix(),
        paths[1].as_posix(),
        aligned_path,
        color.get_timestamp(),
        depth.get_timestamp(),
        str(color.get_frame_timestamp_domain()),
        str(depth.get_frame_timestamp_domain()),
        color.get_frame_number(),
        depth.get_frame_number(),
    )
    for stream, frame in sorted((ir_frames or {}).items()):
        # Do not keep SDK frame handles in the encoder queue.
        raw = np.array(frame.get_data(), copy=True)
        if raw.dtype != np.uint8 or raw.shape != depth_image.shape:
            raise RuntimeError(f"IR{stream} must be a single-channel Y8 image on the native depth grid.")
        path = Path("ir") / f"ir{stream}" / filename
        paths.append(path)
        images.append(raw)
        row += (path.as_posix(), frame.get_timestamp(), str(frame.get_frame_timestamp_domain()),
                frame.get_frame_number())
    return pool.submit(_encode_images, images), paths, row, color_image


def _save_pair(session, pending, manifest, manifest_file):
    encoded_images, paths, row, color_image = pending
    buffers = encoded_images.result()
    manifest_position = manifest_file.tell()
    try:
        for path, encoded in zip(paths, buffers, strict=True):
            (session / path).write_bytes(encoded)
        manifest.writerow(row)
        manifest_file.flush()
    except (KeyboardInterrupt, OSError, RuntimeError, cv2.error):
        manifest_file.seek(manifest_position)
        manifest_file.truncate()
        for path in paths:
            (session / path).unlink(missing_ok=True)
        raise
    return color_image


def write_rgbd(
    pipeline, active, output_dir: Path, camera: str, seconds: float | None,
    *, color_settings: dict | None = None, on_frame=None, stop_requested=None, ir_streams=(), video_only=False,
) -> Path | None:
    """Save an RGB-D dataset. A true on_frame(pair, accepted_count) stops after this pair."""
    enabled = camera == "d455" and tuple(sorted(ir_streams or ())) == (1, 2) and not video_only
    with d455_segment.motion_stream(active, enabled) as motion:
        return _write_session(pipeline, active, output_dir, camera, seconds, color_settings, on_frame,
                              stop_requested, ir_streams, motion)


def _write_session(pipeline, active, output_dir, camera, seconds, color_settings, on_frame,
                   stop_requested, ir_streams, motion):
    calibration = _calibration(active)
    if color_settings is not None:
        calibration["color_settings"] = color_settings
    fps = calibration["color_fps"]
    max_skew_ms = 500 / fps
    compact = camera == "d455" and tuple(sorted(ir_streams or ())) == (1, 2)
    if compact:
        ir_streams = (1, 2)
        calibration["storage_profile"] = "compact_ir_v1"
        calibration.pop("aligned_depth_geometry", None)
    infrared = record_ir.Matcher(ir_streams, max_skew_ms) if ir_streams else None
    if infrared:
        record_ir.calibrate(calibration, active, ir_streams, _intrinsics)
        calibration["pairing"] = {"max_skew_ms": max_skew_ms}
        print(f"Recording native Y8 infrared streams {ir_streams} at {fps} fps.", flush=True)
    d455_segment.calibrate(active, calibration, motion)
    max_pairs = math.ceil(seconds * fps) if seconds is not None else None
    # The desktop preview still needs the SDK aligned depth in memory.
    align = None if compact and on_frame is None else rs.align(rs.stream.color)
    pair = _wait_for_pair(pipeline, align, max_skew_ms, cancelled=stop_requested, infrared=infrared)
    if pair is None:
        return None
    segment = d455_segment.Segment(motion)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    depth_size = calibration["depth_intrinsics"]
    suffix = "_848x480" if depth_size["width"] == 848 else ""
    session = output_dir / f"{camera}_rgbd_{timestamp}{suffix}"
    session.mkdir(parents=True)
    for folder in ("rgb", "depth_raw"):
        (session / folder).mkdir()
    if not compact:
        (session / "depth_aligned").mkdir()
    record_ir.prepare(session, ir_streams)
    (session / "calibration.json").write_text(
        json.dumps(calibration, indent=2) + "\n", encoding="utf-8"
    )

    preview_path = session / "color.mp4"
    codec = cv2.VideoWriter_fourcc(*"mp4v")
    size = (calibration["color_intrinsics"]["width"], calibration["color_intrinsics"]["height"])
    preview = cv2.VideoWriter(str(preview_path), codec, fps, size)
    count = 0
    completed = False
    try:
        if not preview.isOpened():
            print("Warning: could not open the MP4 preview writer. RGB-D PNG capture will continue.")
        console = sys.platform == "win32" and sys.stdin is not None and sys.stdin.isatty()
        stop_key = "Q or Ctrl+C" if console else "Ctrl+C"
        if stop_requested is not None:
            stop_key = "R in the preview window"
        streams = "RGB" if compact else "RGB and aligned depth"
        print(
            f"Recording RGB-D at {fps} fps. {streams}: {size[0]}x{size[1]}, "
            f"raw depth: {depth_size['width']}x{depth_size['height']}. Press {stop_key} to stop.",
            flush=True,
        )
        print(f"Session folder: {session}", flush=True)
        with (session / "frames.csv").open("w", encoding="utf-8", newline="") as manifest_file:
            manifest = csv.writer(manifest_file)
            manifest.writerow(FRAME_FIELDS + record_ir.fields(ir_streams) + segment.fields)
            pending = deque()
            capture_error = None
            coverage = []
            warned = False
            with ThreadPoolExecutor(max_workers=ENCODERS) as pool:
                while True:
                    index = count + len(pending)
                    if not warned:
                        coverage.append(_depth_coverage(pair[1]))
                        if len(coverage) == fps:
                            mean_coverage = sum(coverage) / fps
                            coverage.clear()
                            if mean_coverage < 0.10:
                                print(
                                    f"Warning: only {mean_coverage:.1%} raw depth coverage over the last second. "
                                    "Check both depth lenses and scene distance. Recording continues.",
                                    flush=True,
                                )
                                warned = True
                    saved_pair = (pair[0], pair[1], None) if compact else pair[:3]
                    job = _queue_pair(pool, index, saved_pair, pair[3] if infrared else None)
                    pending.append(segment.extend(job, pair[0], pair[1], pair[3] if infrared else None))
                    del job
                    del saved_pair
                    last_numbers = pair[0].get_frame_number(), pair[1].get_frame_number()
                    finished = max_pairs is not None and count + len(pending) >= max_pairs
                    if on_frame is not None and on_frame(pair[:3], index + 1):
                        finished = True
                    if not finished and console and _stop_pressed():
                        print("Stopping and saving pending frames...", flush=True)
                        finished = True
                    if not finished:
                        try:
                            pair = _wait_for_pair(pipeline, align, max_skew_ms, last_numbers,
                                                  cancelled=stop_requested, infrared=infrared)
                            if pair is None:
                                finished = True
                        except KeyboardInterrupt:
                            finished = True
                        except RuntimeError as exc:
                            capture_error = exc
                            finished = True

                    # Commit in order, draining all accepted frames on stop or disconnect.
                    if finished:
                        segment.stop()
                    while pending:
                        if not finished and len(pending) < 2 * ENCODERS and not pending[0][0].done():
                            break
                        pending_job = pending.popleft()
                        color_image = _save_pair(session, pending_job, manifest, manifest_file)
                        segment.committed(pending_job[2])
                        del pending_job
                        count += 1
                        if preview.isOpened():
                            preview.write(color_image)
                    if finished:
                        break
            if capture_error is not None:
                raise capture_error
        # All accepted groups are committed and the manifest has closed cleanly.
        completed = count > 0
    except KeyboardInterrupt:
        pass
    finally:
        segment.stop()
        had_preview = preview.isOpened()
        preview.release()
        if not had_preview or count == 0:
            preview_path.unlink(missing_ok=True)
        if compact:
            summary = dict(storage_profile=calibration["storage_profile"], complete=completed,
                           pairs=count, ir_streams=list(ir_streams))
            segment.finalize(session, summary)
            if summary.get("capture_complete") is False:
                print("Warning: IMU or hardware timestamps incomplete. Check summary.json.", flush=True)
            tmp = session / "summary.json.part"
            tmp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            tmp.replace(session / "summary.json")
        print(f"Saved {count} RGB-D pairs in {session}", flush=True)
    return session
