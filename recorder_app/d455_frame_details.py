"""Per-frame D455 video metadata and read-only sensor option snapshots.

All SDK frame handles stay on the caller's capture thread. No sensor query is
made by values(), which returns only scalars for appending to frames.csv.
"""
from functools import lru_cache
import math


STREAMS = ("color", "depth", "ir1", "ir2")
_RAW = (
    ("frame_timestamp_us", "frame_timestamp"),
    ("sensor_timestamp_us", "sensor_timestamp"),
    ("frame_counter", "frame_counter"),
    ("actual_exposure_us", "actual_exposure"),
    ("gain_level", "gain_level"),
    ("auto_exposure", "auto_exposure"),
)
_EMITTER = ("frame_emitter_mode", "frame_laser_power_mode", "frame_laser_power")
_SUFFIXES = ("hardware_timestamp_ms", "hardware_timestamp_source") + tuple(k for k, _ in _RAW)
FIELDS = (tuple(f"{s}_{k}" for s in STREAMS for k in _SUFFIXES)
          + tuple("depth_" + k for k in _EMITTER))
_OPTIONS = ("exposure", "gain", "enable_auto_exposure", "global_time_enabled")


def _read_options(sensor, names, rs):
    values = {}
    for name in names:
        key = getattr(rs.option, name, None)
        value = None
        if key is not None:
            try:
                if sensor.supports(key):
                    value = float(sensor.get_option(key))
            except (RuntimeError, ValueError, TypeError, OverflowError):
                pass
        values[name] = value if value is not None and math.isfinite(value) else None
    return values


def capture_config(active, cal):
    """Read current settings after RGB control and profile negotiation."""
    import pyrealsense2 as rs

    t = tuple(float(v) for v in cal["ir1_to_ir2"]["translation_m"])
    if len(t) != 3 or not all(map(math.isfinite, t)) or math.hypot(*t) <= 0:
        raise ValueError("Invalid IR1-to-IR2 translation for stereo baseline.")
    device = active.get_device()
    rgb = _read_options(device.first_color_sensor(), _OPTIONS + (
        "white_balance", "enable_auto_white_balance"), rs)
    depth = _read_options(device.first_depth_sensor(), _OPTIONS + (
        "emitter_enabled", "laser_power", "emitter_on_off", "emitter_always_on"), rs)
    return {
        "stereo_baseline_m": math.hypot(*t),
        "color_options": rgb,
        "depth_options": depth,
        "option_source": "Read-only SDK option snapshot. Depth and both IR streams use the stereo sensor.",
        "option_units": {
            "color_options.exposure": "100 us per UVC option unit",
            "depth_options.exposure": "us",
            "white_balance": "K",
            "gain": "SDK gain level",
            "laser_power": "SDK laser power setting",
            "emitter_enabled": "SDK emitter mode, 0 off, 1 laser, 2 automatic, 3 LED if supported",
        },
        "frame_fields": list(FIELDS),
        "metadata_source": "frame.get_frame_metadata, original integer values, including zero",
        "unavailable": "Empty CSV field or null JSON value. Option snapshots are not per-frame measurements.",
        "hardware_timestamp_ms": {
            "frame_timestamp": "Device readout timestamp in us divided by 1000. Raw counter may wrap at 2^32 us.",
            "hardware_clock": "SDK get_timestamp in ms only for timestamp_domain.hardware_clock.",
        },
        "frame_units": {
            "frame_timestamp_us": "us, device readout start",
            "sensor_timestamp_us": "us, device exposure midpoint",
            "frame_counter": "original device counter, separate from SDK frame_number",
            "actual_exposure_us": "SDK ACTUAL_EXPOSURE in us, stored as received",
            "gain_level": "relative gain",
            "auto_exposure": "SDK AE mode, 0 off",
            "depth_frame_emitter_mode": "0 off, 1 laser, 2 automatic, 3 LED if supported",
            "depth_frame_laser_power_mode": "legacy SDK laser state, 0 off, 1 on",
            "depth_frame_laser_power": "SDK laser power value",
        },
    }


@lru_cache(maxsize=1)
def _sdk_keys():
    # Keep FIELDS importable by offline validation tools even without the SDK.
    import pyrealsense2 as rs

    md = rs.frame_metadata_value
    return (tuple(getattr(md, name, None) for _, name in _RAW),
            tuple(getattr(md, name, None) for name in _EMITTER),
            rs.timestamp_domain.hardware_clock)


def _read(frame, key):
    if key is not None:
        try:
            if frame.supports_frame_metadata(key):
                return int(frame.get_frame_metadata(key))
        except (RuntimeError, ValueError, TypeError, OverflowError):
            pass
    return ""


def values(color, depth, ir_frames):
    """Append once per accepted four-stream set, before releasing SDK frames."""
    keys, emitter, hardware_clock = _sdk_keys()
    result = []
    for frame in (color, depth, ir_frames[1], ir_frames[2]):
        raw = [_read(frame, key) for key in keys]
        stamp, source = "", ""
        # A global timestamp can be Unix-scale even with valid device metadata.
        # Never relabel it as a hardware timestamp, or mix in exposure midpoint.
        if raw[0] != "" and raw[0] >= 0:
            stamp, source = raw[0] / 1000., "frame_timestamp"
        elif frame.get_frame_timestamp_domain() == hardware_clock:
            t = frame.get_timestamp()
            if math.isfinite(t) and t >= 0:
                stamp, source = t, "hardware_clock"
        result.extend((stamp, source))
        result.extend(raw)
    result.extend(_read(depth, key) for key in emitter)
    return tuple(result)
