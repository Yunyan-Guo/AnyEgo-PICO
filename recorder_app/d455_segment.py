"""Metadata for one stereo recording. No interpolation between motion and video."""
from contextlib import nullcontext

import d455_frame_details as details


SCHEMA = "d455_stereo_imu_v1"
IMAGES = ("color", "depth", "ir1", "ir2")


def motion_stream(active, enabled):
    if not enabled:
        return nullcontext(None)
    from d455_imu import Motion
    return Motion(active)


def calibrate(active, cal, motion):
    if motion is not None:
        config = details.capture_config(active, cal)
        cal.update(capture_schema=SCHEMA, video_metadata=config,
                   stereo_baseline_m=config["stereo_baseline_m"], imu=motion.calibration)


class Segment:
    """Keep expensive frame reads out of the asynchronous PNG writer."""
    def __init__(self, motion):
        self.motion = motion
        self.fields = tuple(details.FIELDS) if motion is not None else ()
        self.missing = dict.fromkeys(IMAGES, 0)
        self.indices = {s: self.fields.index(s+"_hardware_timestamp_ms")-len(self.fields)
                        for s in IMAGES} if self.fields else {}
        self.stopped = False
        if motion is not None:
            motion.begin()

    def extend(self, job, color, depth, eyes):
        if self.motion is None:
            return job
        values = tuple(details.values(color, depth, eyes))
        if len(values) != len(self.fields):
            raise RuntimeError("视频帧元数据列数与清单不符。")
        enc, paths, row, bgr = job
        return enc, paths, row + values, bgr

    def committed(self, row):
        for stream, index in self.indices.items():
            if row[index] in (None, ""):
                self.missing[stream] += 1

    def stop(self):
        if self.motion is not None and not self.stopped:
            self.motion.stop_segment()
            self.stopped = True

    def finalize(self, session, summary):
        if self.motion is None:
            return
        self.stop()
        imu = self.motion.end(session if session.is_dir() else None)
        summary.update(capture_schema=SCHEMA, imu=imu, video_hardware_missing=self.missing,
                       capture_complete=bool(summary["complete"] and imu and imu.get("complete")
                                             and not any(self.missing.values())))
