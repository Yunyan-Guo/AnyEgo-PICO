"""Pure-PyAV low-latency H.264 encoder & mailbox for Linux PICO 4 Ultra preview (no aiortc required)."""
import asyncio
from fractions import Fraction
import threading
import time

import av


CLOCK = Fraction(1, 90000)


class LatestRGB:
    """One-slot mailbox. Even a stalled event loop cannot queue camera images."""

    def __init__(self, loop):
        self.loop = loop
        self.lock = threading.Lock()
        self.event = asyncio.Event()
        self.slot = None
        self.pending = False
        self.count = 0

    def publish(self, bgr):
        with self.lock:
            self.count += 1
            self.slot = (time.monotonic_ns(), bgr)
            if self.pending:
                return
            self.pending = True
        self.loop.call_soon_threadsafe(self.event.set)

    async def take(self):
        await self.event.wait()
        self.event.clear()
        with self.lock:
            self.pending = False
            return self.slot


def _split_annexb(buf: bytes):
    """Split Annex-B byte stream into raw NAL units without start codes (matching aiortc H264Encoder)."""
    n = len(buf)
    i = 0
    starts = []
    while i < n - 3:
        if buf[i] == 0 and buf[i + 1] == 0:
            if buf[i + 2] == 1:
                starts.append((i, i + 3))
                i += 3
                continue
            if i < n - 4 and buf[i + 2] == 0 and buf[i + 3] == 1:
                starts.append((i, i + 4))
                i += 4
                continue
        i += 1
    for idx, (_, payload_start) in enumerate(starts):
        end = starts[idx + 1][0] if idx + 1 < len(starts) else n
        if end > payload_start:
            yield buf[payload_start:end]


class LowDelayH264:
    """Low-latency H.264 encoder using NVIDIA NVENC with automatic libx264 fallback."""

    def __init__(self, prefer_gpu, log):
        self.name = "h264_nvenc" if prefer_gpu else "libx264"
        self.log = log
        self.rate = 6_000_000
        self.codec = None
        self.configured = 0
        self.last_open = 0.0

    def _open(self, frame):
        ctx = av.CodecContext.create(self.name, "w")
        ctx.width, ctx.height = frame.width, frame.height
        ctx.bit_rate, ctx.time_base = self.rate, CLOCK
        ctx.pix_fmt = "yuv420p"
        ctx.framerate = Fraction(30, 1)
        ctx.gop_size, ctx.max_b_frames = 30, 0
        if self.name == "h264_nvenc":
            ctx.options = {
                "preset": "p2",
                "tune": "ull",
                "profile": "baseline",
                "rc": "cbr",
                "zerolatency": "1",
                "delay": "0",
                "rc-lookahead": "0",
                "forced-idr": "1",
            }
        else:
            ctx.options = {"tune": "zerolatency", "preset": "veryfast", "profile": "baseline"}
        ctx.open()
        if not self.configured:
            self.log(f"视频编码  {self.name}  ·  {frame.width}×{frame.height}")
        self.codec = ctx
        self.configured = ctx.bit_rate
        self.last_open = time.monotonic()

    def _encode_frame(self, frame, force_keyframe):
        reset_rate = (
            self.configured > 0
            and abs(self.rate - self.configured) > self.configured * 0.35
            and time.monotonic() - self.last_open > 3
        )
        packets = []
        for _ in range(2):
            try:
                if self.codec is None or reset_rate:
                    self._open(frame)
                    force_keyframe = True
                frame.pict_type = (
                    av.video.frame.PictureType.I if force_keyframe else av.video.frame.PictureType.NONE
                )
                packets = self.codec.encode(frame)
                break
            except (av.FFmpegError, ValueError, RuntimeError) as exc:
                if self.name == "libx264":
                    self.log(f"视频编码器出错  {exc}")
                    raise
                self.log(f"硬件编码不可用 ({exc})，切换到软件 H.264。")
                self.name, self.codec, self.configured = "libx264", None, 0
        for packet in packets:
            yield from _split_annexb(bytes(packet))
