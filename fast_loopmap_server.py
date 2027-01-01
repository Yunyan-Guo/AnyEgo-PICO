#!/usr/bin/env python3
"""Persistent GPU LoopMap K4 server over a Unix domain socket.

Loads the checkpoint and warms up Triton kernels ONCE at startup, then serves
inference requests sequentially with optional cross-process GPU file locking.
Supports strided native sliding windows (default stride=2 -> 30Hz k=4 + exact
timestamp SE(3) SLERP for >40fps captures) while automatically using stride=1
for <=40fps captures so 30fps clips are never downsampled.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import sys
import time
import traceback

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def _load_lm_worker(handoff_dir: Path):
    handoff_dir = handoff_dir.resolve()
    if str(handoff_dir) not in sys.path:
        sys.path.insert(0, str(handoff_dir))
    from stage1 import lm_worker
    return lm_worker


def slerp_fill(base, ns: np.ndarray, sub_idx: np.ndarray, sub_poses: np.ndarray) -> np.ndarray:
    """Exact timestamp-weighted SE(3) SLERP + linear translation fill to native timestamps."""
    n = len(ns)
    out = np.zeros((n, 4, 4), dtype=np.float64)
    out[:, 3, 3] = 1.0
    t_all = (ns - ns[0]).astype(np.float64) * 1e-9
    t_sub = t_all[sub_idx]
    rots = Rotation.from_matrix(sub_poses[:, :3, :3])
    slerp = Slerp(t_sub, rots)
    out[:, :3, :3] = slerp(t_all).as_matrix()
    for axis in range(3):
        out[:, axis, 3] = np.interp(t_all, t_sub, sub_poses[:, axis, 3])
    out[sub_idx] = sub_poses
    return base.validate(out)


def fuse_windows_strided(base, images, idx, prior, infer, ns, stride: int = 2):
    """Run LoopMap native sliding windows at stride (e.g. 2 for 60fps->30Hz) and SE(3) fill."""
    n = len(images)
    if stride <= 1:
        return base.fuse_windows(images, idx, prior, infer)
    sub = np.arange(0, n, stride, dtype=np.int64)
    if sub[-1] != n - 1:
        sub = np.append(sub, n - 1)
    m = len(sub)
    length, overlap = 160, 32
    context = idx[::4]
    count = max(1, int(np.ceil((m - overlap) / (length - overlap))))
    starts = np.rint(np.linspace(0, max(m - length, 0), count)).astype(int)
    conf = np.zeros(m, float)
    sums = np.zeros((m, 4, 4))
    logs = []
    for i, lo in enumerate(starts):
        hi = min(lo + length, m)
        core_sub = np.arange(lo, hi)
        core_orig = sub[core_sub]
        take = np.union1d(core_orig, context)
        _, ti, ki = np.intersect1d(take, idx, return_indices=True)
        if len(ki) < 8:
            raise ValueError(f"Window {i} has only {len(ki)} common views")
        local, log = infer(images[take])
        if len(local) != len(take):
            raise ValueError("Missing local frame prediction")
        s, T = base.fit_sim3(local[ti], prior[ki])
        y = T @ base.scaled(local, s)
        err = np.linalg.norm(y[ti, :3, 3] - prior[ki, :3, 3], axis=1)
        w = np.minimum(1.0, np.minimum(core_sub - lo + 1, hi - core_sub) / overlap)
        if lo == 0:
            w[core_sub < overlap] = 1.0
        if hi == m:
            w[core_sub >= m - overlap] = 1.0
        sums[core_sub] += y[np.searchsorted(take, core_orig)] * w[:, None, None]
        conf[core_sub] += w
        log.update(
            lo=int(core_orig[0]),
            hi=int(core_orig[-1]) + 1,
            scale=s,
            shared=len(ki),
            rgb_registration_median=float(np.median(err)),
            stride=stride,
        )
        logs.append(log)
    observed = conf > 0
    if not np.all(observed):
        raise ValueError("Unobserved native frame")
    sub_res = sums / conf[:, None, None]
    u, _, vt = np.linalg.svd(sub_res[:, :3, :3])
    sub_res[:, :3, :3] = u @ vt
    full_res = slerp_fill(base, ns, sub, base.validate(sub_res))
    return full_res, np.ones(n, bool), logs


def make_persistent_model(base, repo: Path, weights: Path, device: str):
    class PersistentLoopMapK4(base.LoopMapK4):
        def __init__(self, r, w, d):
            super().__init__(r, w, d)
            self._warmed = False

        def predict(self, rgb, *, anchor=False):
            torch = self.torch
            images = torch.from_numpy(rgb).permute(0, 3, 1, 2).contiguous().float() / 255.0
            if anchor and not self._warmed:
                warm = min(12, len(images))
                for option in (
                    replace(self.opts, dense_token_threshold=10**9),
                    replace(self.opts, dense_token_threshold=0, min_sampled_keys=2),
                ):
                    torch.manual_seed(base.SEED)
                    with torch.inference_mode():
                        self.net.loop(images[:warm], max_steps=1, adaptive_stopping=False, accelerate=option)
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                self.meta["warm_frames"] = warm
                self._warmed = True
            torch.manual_seed(base.SEED)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            with torch.inference_mode():
                rec = self.net.loop(
                    images, max_steps=base.STEPS, adaptive_stopping=False, accelerate=self.opts
                ).primary
            torch.cuda.synchronize()
            log = dict(
                seconds=time.perf_counter() - start,
                GiB=torch.cuda.max_memory_allocated() / 2**30,
                views=len(images),
                steps=int(rec.refinement_steps),
            )
            poses = base.validate(rec.camera_to_world.float().cpu().numpy())
            if len(poses) != len(images) or log["steps"] != base.STEPS:
                raise ValueError(f"Incomplete LoopMap K4 prediction: {log}")
            if anchor:
                intr = rec.intrinsics.float().cpu().numpy()
                if (
                    intr.shape != (len(images), 3, 3)
                    or not np.isfinite(intr).all()
                    or not (intr[:, [0, 1], [0, 1]] > 0).all()
                ):
                    raise ValueError("Invalid LoopMap intrinsics")
                log["fx_med"] = float(np.median(intr[:, 0, 0]))
                return poses, log, rec.depth.float().cpu().numpy()
            poses[:, :3, :3] = Rotation.from_matrix(poses[:, :3, :3]).as_matrix()
            return poses, log

    return PersistentLoopMapK4(repo, weights, device)


def effective_stride(ns: np.ndarray, requested_stride: int) -> int:
    if requested_stride <= 1 or len(ns) < 10:
        return 1
    dur = float(ns[-1] - ns[0]) * 1e-9
    fps = (len(ns) - 1) / max(dur, 1e-6)
    return requested_stride if fps > 40.0 else 1


def handle_infer(base, model, req: dict, gpu_lock_path: Path | None) -> dict:
    data = base.read_inputs(req["input"])
    idx, ns = data["idx"], data["ns"]
    stride = effective_stride(ns, int(req.get("stride", 2)))

    def _run_gpu():
        start = time.perf_counter()
        prior, global_log, predicted_z = model.predict(data["high"], anchor=True)
        stats, ratios, fit, check = base.metric(data["z"], predicted_z)
        if not stats["scale_ok"]:
            raise ValueError("Depth scale QC failed: " + json.dumps(stats, allow_nan=False))
        del predicted_z
        model.clear_cache()
        native, observed, logs = fuse_windows_strided(base, data["low"], idx, prior, model.predict, ns, stride=stride)
        model.clear_cache()
        return start, stats, ratios, fit, check, global_log, native, observed, logs

    if gpu_lock_path is not None:
        gpu_lock_path.parent.mkdir(parents=True, exist_ok=True)
        with gpu_lock_path.open("a+") as fp:
            fcntl.flock(fp.fileno(), fcntl.LOCK_EX)
            try:
                start, stats, ratios, fit, check, global_log, native, observed, logs = _run_gpu()
            finally:
                fcntl.flock(fp.fileno(), fcntl.LOCK_UN)
    else:
        start, stats, ratios, fit, check, global_log, native, observed, logs = _run_gpu()

    c2w = base.validate(base.scaled(native, stats["scale"]))
    arrays = dict(
        c2w=c2w,
        ns=ns,
        idx=np.arange(len(ns), dtype=np.int64),
        observed=observed,
        interpolated=np.zeros(len(ns), dtype=bool),
        scale=stats["scale"],
        scale_ok=stats["scale_ok"],
        source_hash=data["source_hash"],
        kf=idx,
        depth_ratio=ratios,
        depth_fit=fit,
        depth_check=check,
    )
    native_s = sum(log["seconds"] for log in logs)
    meta = dict(
        **model.meta,
        **stats,
        source_hash=data["source_hash"],
        frames=len(ns),
        anchors=len(idx),
        translation_unit="m",
        scale_applied=True,
        observed=int(observed.sum()),
        interpolated=0,
        mask_mode=data["mask_mode"],
        context=idx[::4].tolist(),
        logs=logs,
        global_stats=global_log,
        fx_calibrated=float((data["H"] @ data["K"])[0, 0]),
        image_sha=hashlib.sha256(data["high"]).hexdigest(),
        native_image_sha=hashlib.sha256(data["low"]).hexdigest(),
        depth_sha=hashlib.sha256(np.ascontiguousarray(data["z"])).hexdigest(),
        global_infer_s=global_log["seconds"],
        native_infer_s=native_s,
        infer_s=global_log["seconds"] + native_s,
        total_s=time.perf_counter() - start,
        peak_GiB=max([global_log["GiB"]] + [log["GiB"] for log in logs]),
        native_stride=stride,
        persistent_worker=True,
    )
    base.save(req["output"], arrays, meta)
    return dict(
        status="ok",
        total_s=meta["total_s"],
        global_s=meta["global_infer_s"],
        native_s=meta["native_infer_s"],
        stride=stride,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--handoff-dir", type=Path, required=True, help="Path to LoopMap-Graph handoff package")
    p.add_argument("--socket", type=Path, required=True)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--gpu-lock", type=Path, default=None)
    p.add_argument("--ready-file", type=Path, default=None)
    args = p.parse_args()

    base = _load_lm_worker(args.handoff_dir)
    t0 = time.perf_counter()
    model = make_persistent_model(base, args.repo, args.weights, args.device)
    init_s = round(time.perf_counter() - t0, 2)

    sock_path = args.socket
    if sock_path.exists():
        sock_path.unlink()
    sock_path.parent.mkdir(parents=True, exist_ok=True)

    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sock_path))
    srv.listen(8)
    srv.settimeout(1.0)

    stopping = False

    def _stop(signum, frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    if args.ready_file is not None:
        args.ready_file.write_text(
            json.dumps({"ready": True, "init_s": init_s, "pid": os.getpid()}), encoding="utf-8"
        )
    print(f"[LOOPMAP-SRV] Ready on {sock_path} (init={init_s}s, pid={os.getpid()})", flush=True)

    try:
        while not stopping:
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            with conn:
                data_buf = b""
                while not data_buf.endswith(b"\n"):
                    chunk = conn.recv(65536)
                    if not chunk:
                        break
                    data_buf += chunk
                if not data_buf:
                    continue
                req = json.loads(data_buf.decode("utf-8"))
                cmd = req.get("cmd", "infer")
                if cmd == "ping":
                    resp = {"status": "ok", "pong": True}
                elif cmd == "quit":
                    resp = {"status": "ok", "stopping": True}
                    conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
                    stopping = True
                    continue
                else:
                    try:
                        resp = handle_infer(base, model, req, args.gpu_lock)
                    except Exception as exc:
                        model.clear_cache()
                        resp = {
                            "status": "error",
                            "error": f"{type(exc).__name__}: {exc}",
                            "tb": traceback.format_exc()[-1000:],
                        }
                conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
    finally:
        srv.close()
        try:
            if sock_path.exists():
                sock_path.unlink()
        except OSError:
            pass
        print("[LOOPMAP-SRV] Stopped cleanly.", flush=True)


if __name__ == "__main__":
    main()
