#!/usr/bin/env python3
"""Live two-stage parallel processing daemon for RGB-D / Stereo-IR + ORB-SLAM3:
  Stage 1 (CPU workers): ORB-SLAM3 + AprilTag board calibration + table leveling
  Stage 2 (GPU worker):  Persistent TensorRT Fast-FoundationStereo + FFV1/H.264 encode + compact ZIP + verify

Watches --raw continuously (or runs once with --once).
Never modifies the downstream backend package (--backend-dir).
Outputs compact verified upload/ (index.json, SHA256SUMS, <task>/<clip>.zip).
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import queue
import shutil
import signal
import sys
import threading
import time
import traceback
import zipfile

import cv2

io = official = front = prepare_upload = TrtStereo = None


def load_backend(backend_dir: Path):
    global io, official, front, prepare_upload, TrtStereo
    backend_dir = backend_dir.resolve()
    if not (backend_dir / "d455.py").is_file():
        raise FileNotFoundError(
            f"Missing downstream stereo+SLAM backend at {backend_dir}. "
            "Set --backend-dir or BACKEND_DIR in .env."
        )
    if str(backend_dir) not in sys.path:
        sys.path.insert(0, str(backend_dir))
    import compact as _io
    import d455 as _official
    import front as _front
    import prepare_upload as _prepare_upload
    from trt_ffs import TrtStereo as _TrtStereo

    io = _io
    official = _official
    front = _front
    prepare_upload = _prepare_upload
    TrtStereo = _TrtStereo


def now_iso():
    return datetime.datetime.now().isoformat(timespec="seconds")


def log(msg: str):
    print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def is_clip_ready(clip_dir: Path) -> tuple[bool, str]:
    """Return True only when a stereo/RGB-D recording is complete and ready for depth+SLAM."""
    if not clip_dir.is_dir() or clip_dir.name.startswith("."):
        return False, "not_clip"
    if (clip_dir / ".uploading").exists() or (clip_dir.parent / (clip_dir.name + ".uploading")).exists():
        return False, "uploading"
    summary_path = clip_dir / "summary.json"
    if not summary_path.is_file():
        return False, "recording"
    if (clip_dir / "summary.json.part").exists():
        return False, "writing_summary"
    try:
        summary = json.loads(summary_path.read_text("utf-8-sig"))
    except Exception:
        return False, "summary_unreadable"
    if summary.get("capture_complete") is not True or summary.get("complete") is not True:
        return False, "capture_incomplete"
    if not (clip_dir / "frames.csv").is_file() or not (clip_dir / "calibration.json").is_file():
        return False, "missing_metadata"
    return True, "ready"


def discover_ready_clips(raw_root: Path) -> list[tuple[Path, Path]]:
    found = []
    if not raw_root.is_dir():
        return found
    for summary_file in sorted(raw_root.rglob("summary.json")):
        clip_dir = summary_file.parent
        if clip_dir == raw_root:
            continue
        if any(part.startswith(".") for part in clip_dir.relative_to(raw_root).parts):
            continue
        ready, _ = is_clip_ready(clip_dir)
        if not ready:
            continue
        if clip_dir.is_symlink() or not clip_dir.resolve().is_relative_to(raw_root.resolve()):
            continue
        task = Path(".") if clip_dir == raw_root else clip_dir.relative_to(raw_root).parent
        found.append((task, clip_dir))
    return found


class LivePipeline:
    def __init__(self, args):
        self.args = args
        self.raw = args.raw.resolve()
        self.out = args.out.resolve()
        self.engine_path = args.engine.resolve()
        io.require(not self.out.is_relative_to(self.raw), "Choose --out outside --raw")
        io.require("," not in str(self.out), "A comma breaks Docker bind mounts")
        io.require(self.engine_path.is_file(), f"Missing TensorRT engine: {self.engine_path}")

        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "upload").mkdir(parents=True, exist_ok=True)

        # Verify Docker ORB image up front
        orb_ns = argparse.Namespace(native_orb=None, image=args.image)
        front.init_orb(orb_ns)

        # Pre-compute engine fingerprint key matching d455.py exactly
        self.engine_key = (
            "trt:"
            + io.sha(self.engine_path)
            + ":"
            + io.sha(front.VENDOR / "D455_FFS/models/ffs_dynamic.onnx")
        )

        self.net_ready = threading.Event()
        self.net_error: Exception | None = None

        self.lock = threading.Lock()
        self.board_locks: dict[str, threading.Lock] = {}
        self.seen: set[str] = set()
        self.records: dict[str, dict] = {}
        self.stop_event = threading.Event()

        self.slam_q: queue.Queue = queue.Queue()
        self.ffs_q: queue.Queue = queue.Queue()

        # Load any previous completed records from progress if present
        self._sync_existing_uploads()

    def _board_lock(self, task_key: str) -> threading.Lock:
        with self.lock:
            if task_key not in self.board_locks:
                self.board_locks[task_key] = threading.Lock()
            return self.board_locks[task_key]

    def _sync_existing_uploads(self):
        idx_path = self.out / "upload" / "index.json"
        if idx_path.is_file():
            try:
                data = json.loads(idx_path.read_text("utf-8"))
                for item in data.get("files", []):
                    clip_key = item.get("clip")
                    if clip_key:
                        self.records[clip_key] = dict(item, status="ok", stage="verified")
            except Exception:
                pass

    def _write_state(self):
        with self.lock:
            rows = [self.records[k] for k in sorted(self.records) if self.records[k].get("status") != "failed"]
            succeeded = [r for r in rows if r.get("status") == "ok"]
            running = [r for r in rows if r.get("status") != "ok"]

            io.write(
                self.out / "progress.json",
                dict(
                    phase="live_pipeline",
                    updated=now_iso(),
                    total=len(rows),
                    succeeded=len(succeeded),
                    running=len(running),
                    clips=rows,
                ),
            )
            uploads = self.out / "upload"
            uploads.mkdir(parents=True, exist_ok=True)
            good = [
                {
                    k: v
                    for k, v in r.items()
                    if k in ("clip", "file", "bytes", "frames", "sha256", "ffs_valid_fraction", "held_out")
                }
                for r in succeeded
                if (uploads / r.get("file", "")).is_file()
            ]
            io.write(
                uploads / "index.json",
                dict(
                    schema=io.VERSION,
                    requested=len(rows),
                    succeeded=len(good),
                    complete=(len(good) == len(rows) and len(rows) > 0),
                    files=good,
                ),
            )
            (uploads / "SHA256SUMS").write_text(
                "".join(r["sha256"] + "  " + r["file"] + "\n" for r in good),
                encoding="utf-8",
            )

    def _mark_failed(self, clip_key: str, src: Path, job_dir: Path, archive: Path, exc: Exception):
        # Treat failed clips as if they never happened: purge all artifacts and records
        with self.lock:
            self.records.pop(clip_key, None)
        for target in (job_dir,):
            if target.is_dir():
                shutil.rmtree(target, ignore_errors=True)
        for fpath in (archive, archive.with_suffix(".zip.part")):
            try:
                if fpath.is_file():
                    fpath.unlink()
            except OSError:
                pass
        if not self.args.keep_raw and src.is_dir():
            shutil.rmtree(src, ignore_errors=True)
        log(f"[DISCARD] {clip_key} 未通过校验，已彻底清理（当作未发生）: {type(exc).__name__}: {exc}")
        self._write_state()

    def _slam_worker(self, worker_id: int):
        while True:
            item = self.slam_q.get()
            if item is None:
                self.slam_q.task_done()
                return
            task, src, clip_key = item
            t0 = time.time()
            name = io.safe(src.name)
            rootout = self.out / "work" / task
            job = rootout / name
            archive = self.out / "upload" / task / (name + ".zip")
            try:
                job.mkdir(parents=True, exist_ok=True)
                # Serialize board estimation per task so clip #1 writes board.json cleanly
                with self._board_lock(task.as_posix()):
                    with self.lock:
                        self.records[clip_key].update(status="running", stage="board_check", updated=now_iso())
                    self._write_state()
                    board, bh = front.board_for([src], rootout, self.args.board)

                origin = official.fingerprint(src, self.engine_key, bh, self.args.rgb, False)
                if archive.is_file():
                    try:
                        info = io.verify(archive)
                        if info["source_fingerprint"] == origin:
                            with zipfile.ZipFile(archive) as zf:
                                held_out = json.loads(zf.read("summary.json"))["pose_report"]["held_out"]
                            with self.lock:
                                self.records[clip_key].update(
                                    status="ok",
                                    stage="verified",
                                    frames=info["frames"],
                                    bytes=archive.stat().st_size,
                                    file=archive.relative_to(self.out / "upload").as_posix(),
                                    sha256=io.sha(archive),
                                    ffs_valid_fraction=info["coverage_mean"],
                                    held_out=held_out,
                                    seconds=round(time.time() - t0, 1),
                                    updated=now_iso(),
                                )
                            log(f"[SLAM-{worker_id}] REUSE_VERIFIED {clip_key}")
                            self._write_state()
                            continue
                    except Exception:
                        pass

                clip = front.check_raw(src)
                with self.lock:
                    self.records[clip_key].update(
                        status="running", stage="slam", frames=len(clip.ns), updated=now_iso()
                    )
                self._write_state()
                log(f"[SLAM-{worker_id}] Start ORB-SLAM3 + AprilTag: {clip_key} ({len(clip.ns)} frames)")

                pose_source = hashlib.sha256((io.sha(src / "calibration.json") + io.sha(src / "frames.csv") + bh).encode())
                for sub in ("rgb", "depth_raw"):
                    for p in sorted((src / sub).glob("*.png")):
                        pose_source.update(bytes.fromhex(io.sha(p)))
                posejob = job / "pose_cache" / pose_source.hexdigest()

                result, report = front.locate(clip, posejob, board, bh, self.args.image, self.args.orb_retries)
                slam_sec = round(time.time() - t0, 1)
                with self.lock:
                    self.records[clip_key].update(
                        stage="queued_ffs",
                        held_out=report["held_out"],
                        fit=report["fit"],
                        poses=str(result),
                        slam_seconds=slam_sec,
                        updated=now_iso(),
                    )
                self._write_state()
                log(
                    f"[SLAM-{worker_id}] POSE_OK {clip_key} in {slam_sec}s "
                    f"(held_out median={report['held_out']['translation_mm_median_p95'][0]:.1f}mm) -> queued for GPU FFS"
                )
                self.ffs_q.put((task, src, clip_key, clip, posejob, rootout / "board.json", archive, origin, t0))
            except Exception as exc:
                self._mark_failed(clip_key, src, job, archive, exc)
            finally:
                self.slam_q.task_done()

    def _ffs_worker(self):
        try:
            log(f"[GPU-FFS] Loading TensorRT engine on GPU worker thread: {self.engine_path}")
            net = TrtStereo(self.engine_path)
            log("[GPU-FFS] TensorRT engine ready on GPU.")
        except Exception as exc:
            self.net_error = exc
            self.net_ready.set()
            return
        self.net_ready.set()

        while True:
            item = self.ffs_q.get()
            if item is None:
                self.ffs_q.task_done()
                return
            task, src, clip_key, clip, posejob, board_file, archive, origin, t_all_start = item
            job = self.out / "work" / task / io.safe(src.name)
            t_ffs = time.time()
            try:
                with self.lock:
                    self.records[clip_key].update(status="running", stage="ffs_and_encode", updated=now_iso())
                self._write_state()
                log(f"[GPU-FFS] Start TensorRT FFS + encode: {clip_key} ({len(clip.rows)} frames)")

                archive.parent.mkdir(parents=True, exist_ok=True)
                info = prepare_upload.from_raw(
                    clip, posejob, board_file, archive, self.args.rgb, origin, net, "trt"
                )
                # Explicit verify + zip integrity check before publishing & freeing raw data
                vinfo = io.verify(archive)
                actual_sha = io.sha(archive)
                with zipfile.ZipFile(archive) as zf:
                    io.require(zf.testzip() is None, "Corrupt ZIP entry detected")
                    held_out = json.loads(zf.read("summary.json"))["pose_report"]["held_out"]
                ffs_sec = round(time.time() - t_ffs, 1)
                total_sec = round(time.time() - t_all_start, 1)
                with self.lock:
                    self.records[clip_key].update(
                        status="ok",
                        stage="verified",
                        frames=vinfo["frames"],
                        bytes=archive.stat().st_size,
                        file=archive.relative_to(self.out / "upload").as_posix(),
                        sha256=actual_sha,
                        ffs_valid_fraction=info["coverage_mean"],
                        held_out=held_out,
                        ffs_seconds=ffs_sec,
                        seconds=total_sec,
                        updated=now_iso(),
                    )
                self._write_state()
                log(
                    f"[GPU-FFS] VERIFIED {clip_key} | {archive.stat().st_size/1024/1024:.1f} MiB | "
                    f"FFS={ffs_sec}s | total={total_sec}s | valid={info['coverage_mean']*100:.1f}%"
                )
                if not self.args.keep_raw:
                    freed_bytes = 0
                    for target in (src, job):
                        if target.is_dir():
                            freed_bytes += sum(f.stat().st_size for f in target.rglob("*") if f.is_file())
                            shutil.rmtree(target)
                    log(
                        f"[CLEANUP] 已自动清理 {clip_key} 的原始帧与中间缓存，"
                        f"释放 {freed_bytes/1024/1024:.1f} MiB，仅保留下游交付小包 {archive.name}"
                    )
            except Exception as exc:
                self._mark_failed(clip_key, src, job, archive, exc)
            finally:
                self.ffs_q.task_done()

    def scan_once(self) -> int:
        clips = discover_ready_clips(self.raw)
        added = 0
        for task, src in clips:
            clip_key = (task / io.safe(src.name)).as_posix()
            if clip_key in self.seen:
                continue
            self.seen.add(clip_key)
            with self.lock:
                self.records.setdefault(
                    clip_key,
                    dict(clip=clip_key, status="queued", stage="queued_slam", updated=now_iso()),
                )
            self._write_state()
            self.slam_q.put((task, src, clip_key))
            added += 1
            log(f"[WATCH] Enqueued new clip: {clip_key}")
        return added

    def run(self):
        slam_threads = [
            threading.Thread(target=self._slam_worker, args=(i + 1,), name=f"slam-{i+1}", daemon=True)
            for i in range(self.args.slam_workers)
        ]
        ffs_thread = threading.Thread(target=self._ffs_worker, name="gpu-ffs", daemon=True)
        ffs_thread.start()
        self.net_ready.wait()
        if self.net_error is not None:
            raise self.net_error
        for t in slam_threads:
            t.start()

        log(
            f"Live FFS+SLAM pipeline started | raw={self.raw} | out={self.out} | "
            f"slam_workers={self.args.slam_workers} | rgb={self.args.rgb} | "
            f"auto_cleanup={not self.args.keep_raw} | once={self.args.once}"
        )

        def handle_sig(signum, frame):
            log("Shutdown signal received; draining active jobs...")
            self.stop_event.set()

        signal.signal(signal.SIGINT, handle_sig)
        signal.signal(signal.SIGTERM, handle_sig)

        try:
            if self.args.once:
                self.scan_once()
                self.slam_q.join()
                self.ffs_q.join()
            else:
                last_hb = time.time()
                while not self.stop_event.is_set():
                    self.scan_once()
                    if time.time() - last_hb >= 30:
                        with self.lock:
                            ok = sum(1 for r in self.records.values() if r.get("status") == "ok")
                            tot = len(self.records)
                        log(
                            f"[STATUS] total={tot} ok={ok} queued={tot - ok} "
                            f"slam_q={self.slam_q.qsize()} ffs_q={self.ffs_q.qsize()}"
                        )
                        last_hb = time.time()
                    self.stop_event.wait(self.args.poll_sec)
        finally:
            for _ in slam_threads:
                self.slam_q.put(None)
            for t in slam_threads:
                t.join()
            self.ffs_q.put(None)
            ffs_thread.join()
            self._write_state()
            with self.lock:
                ok = sum(1 for r in self.records.values() if r.get("status") == "ok")
                tot = len(self.records)
            log(f"Pipeline stopped cleanly. Summary: total={tot}, ok={ok}, queued={tot - ok}")


def main():
    cv2.setNumThreads(1)
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--backend-dir",
        dest="backend_dir",
        type=Path,
        default=Path(
            os.environ.get("BACKEND_DIR", str(here.parent / "stereo_slam_backend"))
        ),
        help="Path to downstream stereo depth + SLAM backend package",
    )
    p.add_argument("--raw", type=Path, default=here / "batches" / "default" / "raw")
    p.add_argument("--out", type=Path, default=here / "batches" / "default" / "out")
    p.add_argument(
        "--engine",
        type=Path,
        default=Path(
            os.environ.get(
                "STEREO_ENGINE",
                os.environ.get("FFS_ENGINE", str(here / "weights" / "ffs_480x864_b1.engine")),
            )
        ),
        help="Path to TensorRT Fast-FoundationStereo .engine file",
    )
    p.add_argument("--board", type=Path, default=None, help="Optional shared board.json for identical table setup")
    p.add_argument("--image", default="orbslam3-offline:fixed-v1")
    p.add_argument("--rgb", choices=("h264", "lossless"), default="h264")
    p.add_argument("--orb-retries", type=int, default=1)
    p.add_argument("--slam-workers", type=int, default=2, help="Parallel CPU ORB-SLAM3 workers (default: 2)")
    p.add_argument("--poll-sec", type=float, default=3.0)
    p.add_argument("--keep-raw", action="store_true", help="Keep raw capture frames & SLAM work cache after verify (default: auto-delete)")
    p.add_argument("--once", action="store_true", help="Process all currently ready clips and exit")
    args = p.parse_args()
    load_backend(args.backend_dir)
    LivePipeline(args).run()


if __name__ == "__main__":
    main()
