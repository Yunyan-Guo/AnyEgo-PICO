"""Optional raw IR channels for the RealSense recorders. No changes to camera controls."""
import math


def add_arguments(parser):
    parser.add_argument("--ir", action="store_true", help="Save both original infrared Y8 streams with RGB-D")
    parser.add_argument("--ir-streams", type=int, choices=(1, 2), nargs="+",
                        help="IR stream index or indices, e.g. --ir --ir-streams 1 2 (implies --ir)")


def selected(parser, args):
    if args.ir_streams is None:
        return (1, 2) if args.ir else ()
    if len(set(args.ir_streams)) != len(args.ir_streams):
        parser.error("--ir-streams expects distinct indices, e.g. 1 2")
    return tuple(sorted(args.ir_streams))


def label(streams):
    return "双目 IR" if len(streams) == 2 else (f"IR{streams[0]}" if streams else "")


def enable(cfg, streams, size, fps):
    import pyrealsense2 as rs
    for idx in streams:
        cfg.enable_stream(rs.stream.infrared, idx, *size, rs.format.y8, fps)


def _transform(src, dst):
    extr = src.get_extrinsics_to(dst)
    return dict(rotation_column_major=list(extr.rotation), translation_m=list(extr.translation))


def calibrate(cal, active, streams, intrinsics):
    """Require the negotiated profiles to match. Store native IR geometry, never aligned images."""
    if not streams:
        return
    import pyrealsense2 as rs
    depth = active.get_stream(rs.stream.depth).as_video_stream_profile()
    profiles = {}
    for idx in streams:
        p = active.get_stream(rs.stream.infrared, idx).as_video_stream_profile()
        if ((p.stream_index(), p.format(), p.width(), p.height(), p.fps()) !=
                (idx, rs.format.y8, depth.width(), depth.height(), cal["color_fps"])):
            raise RuntimeError(f"IR{idx} 实际格式、尺寸或帧率与请求不一致，已取消采集。")
        profiles[idx] = p
    cal.update(ir_streams=list(streams), ir_format="Y8", ir_fps=cal["color_fps"],
               ir_intrinsics={str(i): intrinsics(p) for i, p in profiles.items()},
               ir_to_depth={str(i): _transform(p, depth) for i, p in profiles.items()},
               ir_to_color={str(i): _transform(p, active.get_stream(rs.stream.color))
                            for i, p in profiles.items()})
    if len(streams) == 2:
        cal["ir1_to_ir2"] = _transform(profiles[1], profiles[2])


def fields(streams):
    return tuple(f"ir{i}_{name}" for i in streams
                 for name in ("path", "timestamp_ms", "timestamp_domain", "frame_number"))


def folders(streams):
    return tuple(f"ir/ir{i}" for i in streams)


def prepare(session, streams):
    for name in folders(streams):
        (session / name).mkdir(parents=True)


class Matcher:
    """Take IR only from this unaligned frameset, never reuse a stale eye."""
    def __init__(self, streams, max_skew_ms):
        self.streams = tuple(streams)
        self.limit = max_skew_ms
        self.last = {}
        self.reason = ""

    def match(self, frames, depth):
        found = {}
        for idx in self.streams:
            frame = frames.get_infrared_frame(idx)
            if not frame:
                self.reason = f"缺 IR{idx}"
                return None
            if frame.get_profile().stream_index() != idx:
                raise RuntimeError(f"IR{idx} 红外流索引不符。")
            if frame.get_frame_timestamp_domain() != depth.get_frame_timestamp_domain():
                self.reason = f"IR{idx} 与深度时间域不同"
                return None
            stamp = frame.get_timestamp()
            skew = abs(stamp - depth.get_timestamp())
            if not math.isfinite(skew) or skew > self.limit:
                self.reason = f"IR{idx} 与深度相差 {skew:.2f} ms"
                return None
            if idx in self.last:
                number, last_stamp = self.last[idx]
                if frame.get_frame_number() <= number or stamp <= last_stamp:
                    self.reason = f"IR{idx} 帧号或时间戳没有递增"
                    return None
            found[idx] = frame
        if len(found)==2 and abs(found[1].get_timestamp()-found[2].get_timestamp()) > self.limit:
            self.reason = "左右目时间差超过半帧"
            return None
        self.last = {i: (f.get_frame_number(), f.get_timestamp()) for i, f in found.items()}
        self.reason = ""
        return found


class Saved:
    """Statistics only for frames whose images and CSV row were committed together."""
    def __init__(self, streams, base_columns):
        self.streams = tuple(streams)
        self.start = base_columns
        self.gaps = {str(i): 0 for i in streams}
        self.skews = {str(i): 0.0 for i in streams}
        self.skipped = 0

    def update(self, row, previous):
        for j, idx in enumerate(self.streams):
            pos = self.start + 4*j
            key = str(idx)
            self.skews[key] = max(self.skews[key], abs(row[pos+1] - row[5]))
            if previous is not None:
                self.gaps[key] += max(0, row[pos+3] - previous[pos+3] - 1)

    def summary(self, count, fps):
        if not self.streams:
            return {}
        return dict(ir_streams=list(self.streams), ir_frames={str(i): count for i in self.streams},
                    ir_counter_gaps=self.gaps, ir_max_skew_ms=self.skews,
                    ir_fps={str(i): fps(self.start + 4*j + 1) for j,i in enumerate(self.streams)},
                    ir_rejected_candidates=self.skipped)
