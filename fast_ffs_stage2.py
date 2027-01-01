"""Bit-exact official FP32 TensorRT FFS Stage 2 with 2 CUDA streams & 3-stage async pipeline.

Uses an unmodified static FP32 b1 TensorRT engine (matching official engine_sha256
and bit-exact depth_pixels_sha256), accelerating Stage 2 (~2.76x faster) via:
  - Parallel RGB+IR1+IR2 PNG prefetch into pre-allocated pinned ring buffers
  - Concurrent TensorRT CUDA execution streams with GPU-side pad & ImageNet normalize
  - Parallel bit-exact to_depth_mm + align_to_rgb_mm Z-buffer reprojection
  - /dev/shm tmpfs encoding (H.264 + FFV1) & ZIP creation + fine-grained GPU lock
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
from pathlib import Path
import queue
import shutil
import sys
import tempfile
import threading

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import tensorrt as trt


def load_backend_modules(backend_dir: Path):
    """Import downstream compact/FFS helper modules from a configured backend directory."""
    backend_dir = Path(backend_dir).resolve()
    if str(backend_dir) not in sys.path:
        sys.path.insert(0, str(backend_dir))
    import compact as io
    import fast_stereo as ffs
    from export_rgbd import TRAINING_PROFILE, _read_png
    from streams import convert_row

    return io, ffs, TRAINING_PROFILE, _read_png, convert_row


class FastOfficialTrtStereo:
    """Drop-in multi-stream TensorRT adapter for the official static FP32 b1 engine."""

    def __init__(self, path: Path, n_streams: int = 2):
        path = Path(path)
        self.engine_path = path
        self.device = "cuda"
        self.version = None
        self.trt_version = trt.__version__
        with path.open("rb") as f:
            self.engine_hash = hashlib.file_digest(f, "sha256").hexdigest()
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required")
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"Cannot deserialize TensorRT engine: {path}")

        ios = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        ins = [k for k in ios if self.engine.get_tensor_mode(k) == trt.TensorIOMode.INPUT]
        outs = [k for k in ios if self.engine.get_tensor_mode(k) == trt.TensorIOMode.OUTPUT]
        if set(ins) != {"left_image", "right_image"} or outs != ["disparity"]:
            raise ValueError("Expected left_image, right_image -> disparity")
        if any(self.engine.get_tensor_dtype(k) != trt.float32 for k in ios):
            raise ValueError("Expected float32 I/O official engine")

        shp = tuple(self.engine.get_tensor_shape("left_image"))
        if len(shp) != 4 or shp[0] != 1 or shp[1] != 3 or -1 in shp:
            raise ValueError(f"Expected static b1 engine shape (1,3,H,W), got {shp}")
        self.engine_shape = shp
        self.n_streams = max(1, int(n_streams))
        self.ctxs, self.streams, self.bufs = [], [], []
        out_shp = (1, 1, shp[2], shp[3])
        for _ in range(self.n_streams):
            ctx = self.engine.create_execution_context()
            if ctx is None:
                raise RuntimeError("Cannot create TensorRT execution context")
            st = torch.cuda.Stream()
            lb = torch.empty(shp, device="cuda", dtype=torch.float32)
            rb = torch.empty(shp, device="cuda", dtype=torch.float32)
            ob = torch.empty(out_shp, device="cuda", dtype=torch.float32)
            if not (
                ctx.set_tensor_address("left_image", lb.data_ptr())
                and ctx.set_tensor_address("right_image", rb.data_ptr())
                and ctx.set_tensor_address("disparity", ob.data_ptr())
            ):
                raise RuntimeError("set_tensor_address failed")
            self.ctxs.append(ctx)
            self.streams.append(st)
            self.bufs.append((lb, rb, ob))

        self.mean = torch.tensor([0.485, 0.456, 0.406], device="cuda", dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device="cuda", dtype=torch.float32).view(1, 3, 1, 1)

        self.ring_size = 16
        self.in_rings: dict[tuple[int, int], list[tuple[torch.Tensor, torch.Tensor]]] = {}
        self.out_ring = [torch.empty(out_shp, dtype=torch.float32).pin_memory() for _ in range(self.ring_size)]

        for s in range(self.n_streams):
            with torch.cuda.stream(self.streams[s]):
                self.bufs[s][0].zero_()
                self.bufs[s][1].zero_()
                if not self.ctxs[s].execute_async_v3(stream_handle=self.streams[s].cuda_stream):
                    raise RuntimeError("TRT warmup failed")
        torch.cuda.synchronize()
        print(
            f"TRT_2STREAM_READY {self.trt_version} {torch.cuda.get_device_name()} {self.engine_hash} streams={self.n_streams}",
            flush=True,
        )

    def get_in_ring(self, h: int, w: int):
        key = (h, w)
        if key not in self.in_rings:
            self.in_rings[key] = [
                (
                    torch.empty((1, h, w), dtype=torch.uint8).pin_memory(),
                    torch.empty((1, h, w), dtype=torch.uint8).pin_memory(),
                )
                for _ in range(self.ring_size)
            ]
        return self.in_rings[key]


def _choose_tmp_parent(archive_parent: Path) -> Path:
    if Path("/dev/shm").is_dir():
        try:
            if shutil.disk_usage("/dev/shm").free / (1024**3) >= 10.0:
                return Path("/dev/shm")
        except OSError:
            pass
    return archive_parent


def fast_from_raw(
    clip,
    job: Path,
    board_file: Path,
    archive: Path,
    mode: str,
    origin: str,
    net: FastOfficialTrtStereo,
    backend_dir: Path,
    backend: str = "trt",
    gpu_lock_path: Path | None = None,
    io_workers: int = 10,
    align_workers: int = 10,
):
    """Bit-exact replacement for prepare_upload.from_raw using 3-stage async + multi-stream TRT."""
    io, ffs, TRAINING_PROFILE, _read_png, convert_row = load_backend_modules(backend_dir)

    dh = job / "poses/camera_poses.npz"
    receipt = io.read(job / "pose_receipt.json")
    io.require(
        receipt["board"] == io.sha(board_file)
        and receipt["source"] == clip.source_hash
        and io.sha(dh) == receipt["camera"],
        "Pose source mismatch",
    )

    g = clip.geometry
    h, w = g.height, g.width
    ph, pw = (-h) % 32, (-w) % 32
    top, left = ph // 2, pw // 2
    pad_lrtb = (left, pw - left, top, ph - top)
    H, W = h + ph, w + pw
    if (1, 3, H, W) != net.engine_shape:
        raise ValueError(f"Expected IR padded shape {net.engine_shape}, got {(1, 3, H, W)}")

    n = len(clip.rows)
    in_ring = net.get_in_ring(h, w)
    out_ring = net.out_ring
    ring_size = net.ring_size

    in_free = queue.Queue()
    out_free = queue.Queue()
    for i in range(ring_size):
        in_free.put(i)
        out_free.put(i)

    q_in = queue.Queue(maxsize=ring_size)
    q_mid = queue.Queue(maxsize=ring_size)
    q_out = queue.Queue(maxsize=16)
    err_box: list[BaseException] = []

    def decode_one(row):
        rgb = cv2.imread(str(clip.src / row["color_path"]), cv2.IMREAD_COLOR)
        ir1 = _read_png(clip.src / row["ir1_path"], (h, w), np.uint8)[1]
        ir2 = _read_png(clip.src / row["ir2_path"], (h, w), np.uint8)[1]
        return rgb, ir1, ir2

    def stage_a_prefetch():
        try:
            with ThreadPoolExecutor(max_workers=io_workers) as pool:
                futs = [pool.submit(decode_one, row) for row in clip.rows]
                for i in range(n):
                    rgb, a, b = futs[i].result()
                    futs[i] = None
                    slot = in_free.get()
                    in_ring[slot][0].numpy()[0] = a
                    in_ring[slot][1].numpy()[0] = b
                    q_in.put((i, rgb, slot))
        except BaseException as exc:
            err_box.append(exc)
        finally:
            q_in.put(None)

    def _run_stage_b_body():
        pl, pr, pt, pb = pad_lrtb
        while True:
            item = q_in.get()
            if item is None:
                break
            i, rgb, in_slot = item
            s = i % net.n_streams
            out_slot = out_free.get()
            st = net.streams[s]
            lb, rb, ob = net.bufs[s]
            ev_out = torch.cuda.Event()
            with torch.cuda.stream(st):
                g1 = in_ring[in_slot][0].to("cuda", non_blocking=True).unsqueeze(1).float().div_(255.0)
                g2 = in_ring[in_slot][1].to("cuda", non_blocking=True).unsqueeze(1).float().div_(255.0)
                g1 = F.pad(g1, (pl, pr, pt, pb), mode="replicate").expand(-1, 3, -1, -1)
                g2 = F.pad(g2, (pl, pr, pt, pb), mode="replicate").expand(-1, 3, -1, -1)
                lb.copy_((g1 - net.mean) / net.std)
                rb.copy_((g2 - net.mean) / net.std)
                if not net.ctxs[s].execute_async_v3(stream_handle=st.cuda_stream):
                    raise RuntimeError("TRT execute_async_v3 failed")
                out_ring[out_slot].copy_(ob, non_blocking=True)
                ev_out.record(st)
            q_mid.put((rgb, in_slot, out_slot, ev_out))
        for st in net.streams:
            st.synchronize()

    def stage_b_gpu():
        try:
            if gpu_lock_path is not None:
                gpu_lock_path.parent.mkdir(parents=True, exist_ok=True)
                with gpu_lock_path.open("a+") as fp:
                    fcntl.flock(fp.fileno(), fcntl.LOCK_EX)
                    try:
                        _run_stage_b_body()
                    finally:
                        fcntl.flock(fp.fileno(), fcntl.LOCK_UN)
            else:
                _run_stage_b_body()
        except BaseException as exc:
            err_box.append(exc)
        finally:
            q_mid.put(None)

    def align_one(disp):
        if not np.isfinite(disp).all():
            raise ValueError("Invalid TRT disparity")
        return g.align_to_rgb_mm(g.to_depth_mm(disp))

    def stage_c_align():
        try:
            with ThreadPoolExecutor(max_workers=align_workers) as pool:
                pending = queue.Queue(maxsize=12)

                def submitter():
                    try:
                        while True:
                            item = q_mid.get()
                            if item is None:
                                break
                            rgb, in_slot, out_slot, ev_out = item
                            ev_out.synchronize()
                            in_free.put(in_slot)
                            disp = out_ring[out_slot][0, 0, top : top + h, left : left + w].numpy().copy()
                            out_free.put(out_slot)
                            pending.put((rgb, pool.submit(align_one, disp)))
                    except BaseException as exc:
                        err_box.append(exc)
                    finally:
                        pending.put(None)

                ts = threading.Thread(target=submitter, daemon=True)
                ts.start()
                while True:
                    item = pending.get()
                    if item is None:
                        break
                    rgb, fut = item
                    q_out.put((rgb, fut.result()))
                ts.join()
        except BaseException as exc:
            err_box.append(exc)
        finally:
            q_out.put(None)

    def frame_stream():
        ta = threading.Thread(target=stage_a_prefetch, daemon=True)
        tb = threading.Thread(target=stage_b_gpu, daemon=True)
        tc = threading.Thread(target=stage_c_align, daemon=True)
        ta.start()
        tb.start()
        tc.start()
        try:
            while True:
                item = q_out.get()
                if item is None:
                    break
                yield item
            if err_box:
                raise err_box[0]
        finally:
            ta.join(timeout=10)
            tb.join(timeout=10)
            tc.join(timeout=10)

    cal = dict(clip.cal)
    cal.update(
        storage_profile=TRAINING_PROFILE,
        native_depth_scale_m_per_unit=clip.cal["depth_scale_m_per_unit"],
        depth_scale_m_per_unit=0.001,
        depth_realsense_fps=cal["depth_fps"],
        depth_ffs_fps=cal["ir_fps"],
        depth_fps=cal["ir_fps"],
        aligned_depth_geometry=dict(
            pixel_grid="color_intrinsics",
            invalid_value=0,
            depth_values="RGB optical-axis Z in mm, uint16",
            projection="nearest, Z-buffer, no fill",
        ),
    )
    meta = dict(
        pairs=n,
        capture_schema=cal["capture_schema"],
        has_imu=True,
        hardware_timestamps_complete=True,
        capture_complete=True,
        depth_source="ffs",
        slam_depth_source="realsense",
        model=ffs.MODEL_URL,
        model_sha256=ffs.MODEL_SHA256,
        device=net.device,
        ort_version=net.version,
        backend=backend,
        tensorrt_version=net.trt_version,
        engine_sha256=net.engine_hash,
        timestamp_domain=clip.crop["rgb_domain"],
        source_recording=clip.src.name,
        board_sha256=io.sha(board_file),
        source_calibration_frames_sha256=clip.source_hash,
        camera_poses="camera_poses.npz",
        original_capture_checks=clip.sensor_checks,
        crop=clip.crop,
    )
    summary = dict(
        complete=True,
        pairs=n,
        crop=clip.crop,
        board=io.read(board_file),
        pose_report=receipt["report"],
        imu_counts={k: len(v) for k, v in clip.imu.items()},
    )
    tmp_parent = _choose_tmp_parent(archive.parent)
    with tempfile.TemporaryDirectory(dir=tmp_parent, prefix=".encode_fast-") as td:
        p = Path(td)
        shutil.copyfile(dh, p / "camera_poses.npz")
        shutil.copyfile(board_file, p / "board.json")
        for k, v in clip.imu.items():
            io.table(p / "imu" / (k + ".csv"), v)
        shm_zip = p / archive.name
        info = io.publish(
            p,
            shm_zip,
            frame_stream(),
            [convert_row(i, row) for i, row in enumerate(clip.rows)],
            meta,
            cal,
            summary,
            origin,
            mode,
        )
        archive.parent.mkdir(parents=True, exist_ok=True)
        part = archive.with_suffix(".zip.part")
        shutil.move(str(shm_zip), str(part))
        part.replace(archive)
        return info
