#!/usr/bin/env python3
"""Fast Stage 1 LoopMap-Graph/Metric runner for AnyEgo-PICO live_daemon.

Zero-loss engineering speedups applied in memory without modifying the handoff package:
  - /dev/shm tmpfs scratch workspace (auto-falls back to --out if /dev/shm has <10 GB free)
  - Lossless PNG compression=0 for scratch frames (bit-exact pixels)
  - Multi-threaded localize.observe & bit-exact parallel visual.measure
  - Persistent GPU LoopMap Unix-socket client (default 30Hz k=4 + exact SE(3) SLERP to 60fps)
Outputs run_aplus.py-compatible board.json, batch.json, and clips/<rec>/{camera_poses.npz,report.json,audit.json}.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import socket
import sys
import tempfile
import time
import traceback

import cv2 as cv
import numpy as np


def choose_scratch_parent(out_dir: Path, prefer_shm: bool = True) -> Path:
    if prefer_shm and Path("/dev/shm").is_dir():
        try:
            free_gb = shutil.disk_usage("/dev/shm").free / (1024**3)
            if free_gb >= 10.0:
                p = Path("/dev/shm/anyego_live_pose")
                p.mkdir(parents=True, exist_ok=True)
                return p
        except OSError:
            pass
    return out_dir


def call_loopmap_socket(sock_path: Path, input_dir: Path, output_npz: Path, stride: int) -> dict:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.connect(str(sock_path))
        req = {"cmd": "infer", "input": str(input_dir), "output": str(output_npz), "stride": int(stride)}
        s.sendall((json.dumps(req) + "\n").encode("utf-8"))
        buf = b""
        while not buf.endswith(b"\n"):
            chunk = s.recv(65536)
            if not chunk:
                break
            buf += chunk
    if not buf:
        raise RuntimeError("Empty response from persistent LoopMap server")
    resp = json.loads(buf.decode("utf-8"))
    if resp.get("status") != "ok":
        raise RuntimeError(f"Persistent LoopMap server error: {resp.get('error')}")
    return resp


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", type=Path)
    ap.add_argument("--handoff-dir", type=Path, required=True, help="Path to LoopMap-Graph handoff package")
    ap.add_argument("--board", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pipeline", choices=("loopmap-graph", "loopmap-metric"), default="loopmap-graph")
    ap.add_argument("--loop-mask", choices=("tag", "geo"), default="tag")
    ap.add_argument("--graph", choices=("gtsam", "scipy", "auto"), default="gtsam")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--loop-socket", type=Path, default=None)
    ap.add_argument("--loop-stride", type=int, default=2)
    ap.add_argument("--loop-repo", type=Path, required=True)
    ap.add_argument("--loop-weights", type=Path, required=True)
    ap.add_argument("--loop-python", type=Path, required=True)
    ap.add_argument("--loop-cache", type=Path, default=None)
    ap.add_argument("--motion-repo", type=Path, default=None)
    ap.add_argument("--motion-python", type=Path, default=None)
    ap.add_argument("--motion-weights", type=Path, default=None)
    ap.add_argument("--motion-cache", type=Path, default=None)
    ap.add_argument("--acceptance", type=Path, default=None)
    ap.add_argument("--no-shm", action="store_true")
    args = ap.parse_args()

    handoff = args.handoff_dir.resolve()
    sys.path[:0] = [str(handoff), *(str(handoff / sub) for sub in ("core", "orb", "D455_FFS"))]

    import run as run_mod
    import localize, visual, process_ffs
    from streams import Clip
    from tracks import read_json, require, save_json, sha
    from plan_a import motion_masks
    from plan_a.comparison import read_policy, verdict
    from stage1 import inference, lm_worker, prepare_rgb, loop_pipeline

    cv.setNumThreads(1)

    def fast_png(img):
        ok, buf = cv.imencode(".png", img, [cv.IMWRITE_PNG_COMPRESSION, 0])
        require(ok, "PNG encode failed")
        return buf.tobytes()

    def fast_visual_measure(stage, K, n):
        inv = np.linalg.inv(K)

        def read_gray(j):
            full = cv.imdecode(np.fromfile(stage / "rgb" / f"{j:06d}.png", np.uint8), 0)
            return full[::2, ::2].copy()

        def one_pair(j):
            prev = read_gray(j - 1)
            gray = read_gray(j)
            name_p = f"{j-1:06d}.png"
            depth = cv.imdecode(np.fromfile(stage / "depth" / name_p, np.uint8), cv.IMREAD_UNCHANGED)[::2, ::2]
            mask = cv.imdecode(np.fromfile(stage / "masks" / name_p, np.uint8), 0)[::2, ::2]
            pts = visual.matched(prev, gray, depth, mask)
            if pts and len(pts[0]) >= 12:
                uv, q, z = pts
                xyz = (np.c_[uv, np.ones(len(z))] @ inv.T) * z[:, None]
                return (xyz, q)
            return None

        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            rest = list(pool.map(one_pair, range(1, n)))
        return [None, *rest]

    localize.png = fast_png
    process_ffs.png = fast_png
    motion_masks.png = fast_png
    visual.measure = fast_visual_measure

    if args.loop_socket is not None:
        sock_path = args.loop_socket.resolve()

        def socket_predict(clip, work, stage, color, K, pargs, audit):
            t0 = time.monotonic()
            with tempfile.TemporaryDirectory(dir=work) as tmp:
                tmp = Path(tmp)
                t_p0 = time.monotonic()
                prep = prepare_rgb.prepare(clip, stage, color, K, tmp, pargs)
                prep_s = time.monotonic() - t_p0
                dest = tmp / "publish"
                dest.mkdir()
                t_g0 = time.monotonic()
                call_loopmap_socket(sock_path, tmp, dest / "poses.npz", stride=args.loop_stride)
                gpu_s = time.monotonic() - t_g0
                meta = read_json(dest / "poses.json")
                with np.load(dest / "poses.npz", allow_pickle=False) as p:
                    x = np.asarray(p["c2w"], np.float64)
                meta.update(
                    cache_hit=False,
                    preprocessing=prep,
                    prep_rgb_s=round(prep_s, 3),
                    gpu_wall_s=round(gpu_s, 3),
                    predict_elapsed_s=round(time.monotonic() - t0, 3),
                )
                return lm_worker.validate(x), meta

        inference.predict = socket_predict

    argv = [
        str(args.input.resolve()),
        "--board", str(args.board.resolve()),
        "--poses-only",
        "--workers", str(args.workers),
        "--pipeline", args.pipeline,
        "--out", str(args.out.resolve()),
        "--loop-repo", str(args.loop_repo.resolve()),
        "--loop-weights", str(args.loop_weights.resolve()),
        "--loop-python", str(args.loop_python.resolve()),
        "--loop-mask", args.loop_mask,
        "--graph", args.graph,
    ]
    if args.loop_cache is not None:
        argv += ["--loop-cache", str(args.loop_cache.resolve())]
    if args.loop_mask == "geo":
        argv += [
            "--motion-repo", str(args.motion_repo.resolve()),
            "--motion-python", str(args.motion_python.resolve()),
            "--motion-weights", str(args.motion_weights.resolve()),
        ]
        if args.motion_cache is not None:
            argv += ["--motion-cache", str(args.motion_cache.resolve())]
    if args.acceptance is not None:
        argv += ["--acceptance", str(args.acceptance.resolve())]

    pargs = run_mod.make_parser(primary=True).parse_args(argv)
    if pargs.loop_cache is not None:
        pargs.loop_cache = pargs.loop_cache.resolve()
    if pargs.motion_cache is not None:
        pargs.motion_cache = pargs.motion_cache.resolve()

    out = args.out.resolve()
    require(not out.exists(), "Output directory already exists")
    src = args.input.resolve(strict=True)
    board = read_json(args.board.resolve())
    localize.board_geometry(board, legacy=False)
    policy = read_policy(pargs.acceptance)

    out.mkdir(parents=True)
    save_json(out / "board.json", board)
    board_hash = sha(out / "board.json")
    (out / "clips").mkdir()

    batch = dict(
        schema="d455.poses.slam_tag.v1",
        board_sha256=board_hash,
        complete=False,
        trim_each_side_s=2,
        recordings=[src.name],
        results=[],
        pipeline=args.pipeline,
        acceptance=policy,
    )
    save_json(out / "batch.json", batch)

    scratch_parent = choose_scratch_parent(out, prefer_shm=not args.no_shm)
    logdir = out / "errors" / src.name
    result = dict(recording=src.name, status="failed")
    audit = dict(stage="input")
    try:
        clip = Clip.open(src)
        audit["source_sha256"] = clip.source_hash
        final = out / "clips" / src.name
        with tempfile.TemporaryDirectory(prefix=".prepare-", dir=scratch_parent) as folder:
            work = Path(folder)
            dest = work / "publish"
            dest.mkdir()
            report = loop_pipeline.localize_loop(clip, work, dest, board, board_hash, pargs, logdir, audit)
            status = verdict(report["held_out"], policy)
            result["tag_verdict"] = report["tag_verdict"] = status
            report["acceptance"] = policy
            print(f"Held-out Tag consistency: {status}", flush=True)
            if policy is not None and status != "PASS":
                audit.update(stage="tag_acceptance", held_out=report["held_out"])
                raise ValueError("Held-out Tag consistency did not pass the batch policy: " + status)
            audit["stage"] = "delivery"
            final.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(dest / "camera_poses.npz", final / "camera_poses.npz")
            save_json(final / "report.json", report)
            save_json(final / "audit.json", audit)
            result.update(
                status="ok",
                pairs=len(clip.ns),
                path=final.relative_to(out).as_posix(),
                fit=report["fit"]["count"],
                held_out=report["held_out"]["count"],
            )
    except Exception as exc:
        logdir.mkdir(parents=True, exist_ok=True)
        save_json(logdir / "audit.json", audit)
        (logdir / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        result.update(error=f"{type(exc).__name__}: {exc}")
        batch["results"].append(result)
        batch["succeeded"] = 0
        batch["complete"] = False
        save_json(out / "batch.json", batch)
        print(f"FAILED {src.name}: {result['error']}", flush=True)
        return 1

    batch["results"].append(result)
    batch["succeeded"] = 1
    batch["complete"] = True
    save_json(out / "batch.json", batch)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
