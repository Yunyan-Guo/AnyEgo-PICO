#!/usr/bin/env python3
"""Live two-stage parallel processing daemon for AnyEgo-PICO:
  Stage 1: LoopMap-Graph / LoopMap-Metric (default, persistent GPU Unix-socket server +
           /dev/shm lossless scratch + multi-threaded observe/flow + GTSAM multi-tag board,
           no Docker required) OR legacy Docker ORB-SLAM3 (--pose-backend orb-slam3).
  Stage 2: Official static FP32 TensorRT Fast-FoundationStereo (default 2-stream 3-stage
           async pipeline with /dev/shm FFV1/H.264 encode, bit-exact depth_pixels_sha256)
           OR legacy synchronous single-stream FFS (--legacy-ffs).

Watches --raw continuously (or runs once with --once).
Never modifies --backend-dir or --handoff-dir.
Outputs compact verified upload/ (index.json, SHA256SUMS, <task>/<clip>.zip).
"""
from __future__ import annotations

import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import queue
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import zipfile

import cv2
import numpy as np

LIVE_DIR = Path(__file__).resolve().parent
if str(LIVE_DIR) not in sys.path:
    sys.path.insert(0, str(LIVE_DIR))

io = official = front = prepare_upload = TrtStereo = None
FastOfficialTrtStereo = fast_from_raw = None

FAST_LOOPMAP_SERVER = LIVE_DIR / "fast_loopmap_server.py"
FAST_POSE_RUNNER = LIVE_DIR / "fast_pose_runner.py"
RAFT_FILE = "raft_large_C_T_SKHT_V2-ff5fadd5.pth"


def load_backend(backend_dir: Path, *, use_fast_ffs: bool = True) -> None:
    global io, official, front, prepare_upload, TrtStereo, FastOfficialTrtStereo, fast_from_raw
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
    if use_fast_ffs:
        from fast_ffs_stage2 import FastOfficialTrtStereo as _FastStereo, fast_from_raw as _fast_from_raw
        FastOfficialTrtStereo = _FastStereo
        fast_from_raw = _fast_from_raw


def now_iso() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def log(msg: str) -> None:
    print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def save_json_tracks(path: Path, obj) -> None:
    """Write JSON matching compact/tracks formatting (no trailing newline)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(
            obj,
            indent=2,
            allow_nan=False,
            ensure_ascii=False,
            default=lambda a: a.tolist() if isinstance(a, np.ndarray) else a.item(),
        ),
        encoding="utf-8",
    )
    tmp.replace(path)


def _is_executable(path_or_cmd: Path | str | None) -> Path | None:
    if path_or_cmd is None or not str(path_or_cmd).strip():
        return None
    resolved = shutil.which(str(path_or_cmd))
    if resolved:
        p = Path(resolved).absolute()
        if p.is_file() and os.access(p, os.X_OK):
            return p
    p = Path(path_or_cmd)
    if p.is_file() and os.access(p, os.X_OK):
        return p.resolve()
    return None


def _pick_cache_dir(preferred: Path, fallback: Path) -> Path:
    try:
        preferred.mkdir(parents=True, exist_ok=True)
        if os.access(preferred, os.W_OK):
            return preferred
    except OSError:
        pass
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


def is_clip_ready(clip_dir: Path) -> tuple[bool, str]:
    """Return True only when a stereo/RGB-D recording is complete and ready for depth+pose."""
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


def format_held_out(held_out: dict | None) -> str:
    ho = held_out or {}
    cnt = ho.get("count", 0)
    t_mp = ho.get("translation_mm_median_p95")
    if isinstance(t_mp, (list, tuple)) and len(t_mp) >= 2:
        return f"held_out median={t_mp[0]:.1f}mm p95={t_mp[1]:.1f}mm (n={cnt})"
    return f"held_out n={cnt}"


def extract_run_failure(run_out: Path, recording: str, exit_code: int, log_path: Path) -> str:
    parts: list[str] = []
    audit_p = run_out / "errors" / recording / "audit.json"
    if audit_p.is_file():
        try:
            a = json.loads(audit_p.read_text(encoding="utf-8-sig"))
            stage = str(a.get("stage") or "").strip()
            if stage:
                parts.append(f"stage={stage}")
        except Exception:
            pass
    batch_p = run_out / "batch.json"
    if batch_p.is_file():
        try:
            b = json.loads(batch_p.read_text(encoding="utf-8-sig"))
            for r in b.get("results") or []:
                if r.get("recording") == recording and r.get("error"):
                    parts.append(str(r["error"])[:500])
                    break
        except Exception:
            pass
    if not parts:
        err_p = run_out / "errors" / recording / "error.txt"
        if err_p.is_file():
            lines = err_p.read_text(encoding="utf-8", errors="replace").strip().splitlines()
            if lines:
                parts.append(lines[-1][:500])
    if not parts and log_path.is_file():
        lines = log_path.read_text(encoding="utf-8", errors="replace").strip().splitlines()
        if lines:
            parts.append(lines[-1][:500])
    if not parts:
        parts.append(f"exit={exit_code}")
    return " | ".join(parts)


class LivePipeline:
    def __init__(self, args):
        self.args = args
        self.raw = args.raw.resolve()
        self.out = args.out.resolve()
        self.backend_dir = args.backend_dir.resolve()
        self.engine_path = args.engine.resolve()
        self.board_template = args.board.resolve() if args.board else None
        self.gpu_lock_path = args.gpu_lock.resolve()
        self.is_loopmap = args.pose_backend in ("loopmap-graph", "loopmap-metric")

        io.require(not self.out.is_relative_to(self.raw), "Choose --out outside --raw")
        io.require("," not in str(self.out), "A comma breaks path mounts")
        io.require(self.engine_path.is_file(), f"Missing TensorRT engine: {self.engine_path}")

        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "upload").mkdir(parents=True, exist_ok=True)
        self.gpu_lock_path.parent.mkdir(parents=True, exist_ok=True)

        fallback_cache = LIVE_DIR / ".cache"
        self.tmpdir = _pick_cache_dir(
            Path(os.environ.get("TMPDIR", str(fallback_cache / "tmp"))),
            fallback_cache / "tmp",
        )
        self.xdg_cache = _pick_cache_dir(
            Path(os.environ.get("XDG_CACHE_HOME", str(fallback_cache / "xdg"))),
            fallback_cache / "xdg",
        )
        self.triton_cache = _pick_cache_dir(
            Path(os.environ.get("TRITON_CACHE_DIR", str(fallback_cache / "triton"))),
            fallback_cache / "triton",
        )

        self.use_persistent_loopmap = False
        self.handoff_dir: Path | None = None
        self.graph_python: Path | None = None
        self.loop_python: Path | None = None
        self.raw_loop_python: Path | None = None
        self.loop_repo: Path | None = None
        self.loop_weights: Path | None = None
        self.motion_python: Path | None = None
        self.motion_repo: Path | None = None
        self.motion_weights: Path | None = None

        if self.is_loopmap:
            io.require(
                args.handoff_dir is not None and args.handoff_dir.resolve().is_dir(),
                "LoopMap backends require --handoff-dir (or POSE_HANDOFF_DIR in .env).",
            )
            self.handoff_dir = args.handoff_dir.resolve()
            io.require(
                (self.handoff_dir / "run_aplus.py").is_file(),
                f"Missing run_aplus.py under {self.handoff_dir}",
            )
            self.graph_python = _is_executable(args.graph_python)
            io.require(self.graph_python is not None, f"Missing executable --graph-python: {args.graph_python}")

            self.loop_repo = (args.loop_repo or (self.handoff_dir / "vendor")).resolve()
            loop_pkg_ok = (self.loop_repo / "loopmap" / "__init__.py").is_file() or (
                self.loop_repo / "src" / "loopmap" / "__init__.py"
            ).is_file()
            io.require(loop_pkg_ok, f"Missing loopmap package under --loop-repo: {self.loop_repo}")

            self.loop_weights = (args.loop_weights or (self.handoff_dir / "weights" / "model.safetensors")).resolve()
            io.require(self.loop_weights.is_file(), f"Missing --loop-weights: {self.loop_weights}")

            self.loop_python = _is_executable(args.loop_python)
            io.require(self.loop_python is not None, f"Missing executable --loop-python: {args.loop_python}")

            self.use_persistent_loopmap = (not args.no_persistent_loopmap) and FAST_LOOPMAP_SERVER.is_file()
            if self.use_persistent_loopmap:
                self.raw_loop_python = _is_executable(args.raw_loop_python or args.loop_python)
                io.require(
                    self.raw_loop_python is not None,
                    f"Missing executable --raw-loop-python: {args.raw_loop_python}",
                )

            if args.loop_mask == "geo":
                self.motion_python = _is_executable(args.motion_python)
                io.require(self.motion_python is not None, f"Missing executable --motion-python: {args.motion_python}")
                io.require(args.motion_repo is not None and args.motion_weights is not None, "GeoMotion requires --motion-repo and --motion-weights")
                self.motion_repo = args.motion_repo.resolve()
                self.motion_weights = args.motion_weights.resolve()
                io.require(
                    (self.motion_repo / "pi3/models/pi3_conf_flow_cam_lowfeature_wo_mean.py").is_file(),
                    f"Missing GeoMotion model code under {self.motion_repo}",
                )
                io.require(self.motion_weights.is_file(), f"Missing GeoMotion weights: {self.motion_weights}")
                io.require(
                    self.motion_weights.with_name(RAFT_FILE).is_file(),
                    f"Missing RAFT weights beside GeoMotion checkpoint: {self.motion_weights.with_name(RAFT_FILE)}",
                )

            if not args.auto_board:
                io.require(
                    self.board_template is not None and self.board_template.is_file(),
                    f"Missing --board template: {self.board_template} (or pass --auto-board)",
                )
        else:
            orb_ns = argparse.Namespace(native_orb=None, image=args.image)
            front.init_orb(orb_ns)

        if args.acceptance is not None:
            io.require(args.acceptance.resolve().is_file(), f"Missing --acceptance file: {args.acceptance}")
        if args.motion_cache is not None:
            mc = args.motion_cache.resolve()
            io.require(not mc.is_relative_to(self.raw) and not mc.is_relative_to(self.out), "--motion-cache must be outside --raw and --out")
            mc.mkdir(parents=True, exist_ok=True)
        if args.loop_cache is not None:
            lc = args.loop_cache.resolve()
            io.require(not lc.is_relative_to(self.raw) and not lc.is_relative_to(self.out), "--loop-cache must be outside --raw and --out")
            lc.mkdir(parents=True, exist_ok=True)

        self.engine_key = (
            "trt:"
            + io.sha(self.engine_path)
            + ":"
            + io.sha(front.VENDOR / "D455_FFS/models/ffs_dynamic.onnx")
        )

        self.net_ready = threading.Event()
        self.net_error: Exception | None = None

        sock_dir = Path("/dev/shm") if Path("/dev/shm").is_dir() else self.tmpdir
        self.loop_socket_path = sock_dir / f"anyego_loopmap_srv_{os.getpid()}.sock"
        self.loop_ready_path = sock_dir / f"anyego_loopmap_srv_{os.getpid()}.ready.json"
        self.loop_srv_proc: subprocess.Popen | None = None
        self.loop_srv_log_fp = None
        self.loop_srv_lock = threading.Lock()
        self.loop_ready = threading.Event()
        self.loop_error: Exception | None = None

        self.lock = threading.Lock()
        self.state_lock_path = self.out / ".state.lock"
        self.board_locks: dict[str, threading.Lock] = {}
        self.seen: set[str] = set()
        self.records: dict[str, dict] = {}
        self.stop_event = threading.Event()

        self.pose_q: queue.Queue = queue.Queue()
        self.ffs_q: queue.Queue = queue.Queue()
        self._sync_existing_uploads()

    def _board_lock(self, task_key: str) -> threading.Lock:
        with self.lock:
            if task_key not in self.board_locks:
                self.board_locks[task_key] = threading.Lock()
            return self.board_locks[task_key]

    def _sync_existing_uploads(self) -> None:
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

    def _write_state(self) -> None:
        with self.lock:
            self.state_lock_path.parent.mkdir(parents=True, exist_ok=True)
            with self.state_lock_path.open("a+") as state_lock_fp:
                fcntl.flock(state_lock_fp.fileno(), fcntl.LOCK_EX)
                try:
                    uploads = self.out / "upload"
                    uploads.mkdir(parents=True, exist_ok=True)
                    stale_keys = [
                        k
                        for k, r in self.records.items()
                        if r.get("status") == "ok" and r.get("file") and not (uploads / r["file"]).is_file()
                    ]
                    for k in stale_keys:
                        self.records.pop(k, None)
                        self.seen.discard(k)

                    rows = [self.records[k] for k in sorted(self.records) if self.records[k].get("status") != "failed"]
                    succeeded = [r for r in rows if r.get("status") == "ok"]
                    running = [r for r in rows if r.get("status") != "ok"]

                    io.write(
                        self.out / "progress.json",
                        dict(
                            phase="live_pipeline",
                            pose_backend=self.args.pose_backend,
                            board_mode="auto" if self.args.auto_board else ("fixed" if self.is_loopmap else "orb_auto"),
                            updated=now_iso(),
                            total=len(rows),
                            succeeded=len(succeeded),
                            running=len(running),
                            clips=rows,
                        ),
                    )
                    good = [
                        {
                            k: v
                            for k, v in r.items()
                            if k in ("clip", "file", "bytes", "frames", "sha256", "ffs_valid_fraction", "held_out")
                        }
                        for r in succeeded
                        if r.get("file") and (uploads / r["file"]).is_file()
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
                    sha_tmp = uploads / "SHA256SUMS.tmp"
                    sha_tmp.write_text(
                        "".join(r["sha256"] + "  " + r["file"] + "\n" for r in good),
                        encoding="utf-8",
                    )
                    sha_tmp.replace(uploads / "SHA256SUMS")
                finally:
                    fcntl.flock(state_lock_fp.fileno(), fcntl.LOCK_UN)

    def _reconcile_deleted_uploads(self) -> int:
        uploads = self.out / "upload"
        with self.lock:
            stale = [
                k
                for k, r in self.records.items()
                if r.get("status") == "ok" and r.get("file") and not (uploads / r["file"]).is_file()
            ]
        if not stale:
            return 0
        self._write_state()
        log(f"[SYNC] Pruned {len(stale)} externally deleted clip(s) from daemon state: {', '.join(sorted(stale))}")
        return len(stale)

    def _preserve_preview_mp4(self, src: Path, archive: Path) -> Path | None:
        preview_mp4 = src.with_name(src.name + ".mp4")
        raw_mp4 = src / "color.mp4"
        if raw_mp4.is_file() and raw_mp4.stat().st_size > 0:
            raw_mp4.replace(preview_mp4)
            return preview_mp4
        if archive.is_file():
            with zipfile.ZipFile(archive) as zf:
                if "color.mp4" in zf.namelist():
                    tmp = preview_mp4.with_name(preview_mp4.name + ".tmp")
                    with zf.open("color.mp4") as zsrc, tmp.open("wb") as dst:
                        shutil.copyfileobj(zsrc, dst)
                    if tmp.stat().st_size > 0:
                        tmp.replace(preview_mp4)
                        return preview_mp4
                    tmp.unlink(missing_ok=True)
        return None

    def _mark_failed(self, clip_key: str, src: Path, job_dir: Path, archive: Path, exc: Exception) -> None:
        with self.lock:
            self.records.pop(clip_key, None)
        if job_dir.is_dir():
            shutil.rmtree(job_dir, ignore_errors=True)
        for fpath in (archive, archive.with_suffix(".zip.part")):
            try:
                if fpath.is_file():
                    fpath.unlink()
            except OSError:
                pass
        if not self.args.keep_raw:
            if src.is_dir():
                shutil.rmtree(src, ignore_errors=True)
            for pmp4 in (src.with_name(src.name + ".mp4"), src.with_name(src.name + ".mp4.tmp")):
                try:
                    if pmp4.is_file():
                        pmp4.unlink()
                except OSError:
                    pass
        log(f"[DISCARD] {clip_key} failed validation and was purged: {type(exc).__name__}: {exc}")
        self._write_state()

    def _subprocess_env(self) -> dict[str, str]:
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
        env["LIVE_GPU_LOCK"] = str(self.gpu_lock_path)
        env["TMPDIR"] = str(self.tmpdir)
        env["XDG_CACHE_HOME"] = str(self.xdg_cache)
        env["TRITON_CACHE_DIR"] = str(self.triton_cache)
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["OMP_NUM_THREADS"] = "3"
        env["MKL_NUM_THREADS"] = "2"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        return env

    def _start_loopmap_server(self) -> None:
        if not self.use_persistent_loopmap:
            self.loop_ready.set()
            return
        with self.loop_srv_lock:
            if self.loop_srv_proc is not None and self.loop_srv_proc.poll() is None and self.loop_socket_path.exists():
                return
            self._stop_loopmap_server_unlocked()
            for p in (self.loop_socket_path, self.loop_ready_path):
                try:
                    if p.exists():
                        p.unlink()
                except OSError:
                    pass
            env = self._subprocess_env()
            env.pop("PYTHONPATH", None)
            env.pop("PYTHONHOME", None)
            env["PYTHONNOUSERSITE"] = "1"
            cmd = [
                str(self.raw_loop_python),
                "-Bu",
                str(FAST_LOOPMAP_SERVER),
                "--handoff-dir",
                str(self.handoff_dir),
                "--socket",
                str(self.loop_socket_path),
                "--repo",
                str(self.loop_repo),
                "--weights",
                str(self.loop_weights),
                "--device",
                "cuda",
                "--gpu-lock",
                str(self.gpu_lock_path),
                "--ready-file",
                str(self.loop_ready_path),
            ]
            log_path = self.out / "loopmap_server.log"
            self.loop_srv_log_fp = log_path.open("a", encoding="utf-8")
            log(f"[LOOPMAP-SRV] Starting persistent GPU LoopMap server (stride={self.args.loop_stride})...")
            self.loop_srv_proc = subprocess.Popen(
                cmd, stdout=self.loop_srv_log_fp, stderr=subprocess.STDOUT, env=env
            )
            deadline = time.time() + 120.0
            while time.time() < deadline:
                if self.loop_srv_proc.poll() is not None:
                    tail = log_path.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-8:]
                    raise RuntimeError("Persistent LoopMap server exited early: " + " | ".join(tail))
                if self.loop_ready_path.is_file() and self.loop_socket_path.exists():
                    info = json.loads(self.loop_ready_path.read_text(encoding="utf-8"))
                    log(
                        f"[LOOPMAP-SRV] Persistent GPU LoopMap server READY "
                        f"(init={info.get('init_s')}s, pid={info.get('pid')})."
                    )
                    self.loop_ready.set()
                    return
                time.sleep(0.25)
            raise RuntimeError("Timed out waiting for persistent LoopMap GPU server startup")

    def _stop_loopmap_server_unlocked(self) -> None:
        if self.loop_srv_proc is not None:
            if self.loop_srv_proc.poll() is None and self.loop_socket_path.exists():
                try:
                    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                        s.settimeout(3.0)
                        s.connect(str(self.loop_socket_path))
                        s.sendall(b'{"cmd": "quit"}\n')
                        s.recv(4096)
                except Exception:
                    pass
            try:
                self.loop_srv_proc.wait(timeout=10)
            except Exception:
                try:
                    self.loop_srv_proc.terminate()
                    self.loop_srv_proc.wait(timeout=5)
                except Exception:
                    self.loop_srv_proc.kill()
            self.loop_srv_proc = None
        if self.loop_srv_log_fp is not None:
            try:
                self.loop_srv_log_fp.close()
            except Exception:
                pass
            self.loop_srv_log_fp = None
        for p in (self.loop_socket_path, self.loop_ready_path):
            try:
                if p.exists():
                    p.unlink()
            except OSError:
                pass

    def _stop_loopmap_server(self) -> None:
        with self.loop_srv_lock:
            self._stop_loopmap_server_unlocked()

    def _ensure_task_board_loopmap(self, task_key: str, rootout: Path, src: Path) -> tuple[Path, str]:
        board_file = rootout / "board.json"
        rootout.mkdir(parents=True, exist_ok=True)
        with self._board_lock(task_key):
            if board_file.is_file():
                existing = io.read(board_file)
                if not self.args.auto_board:
                    template_obj = io.read(self.board_template)
                    io.require(
                        existing == template_obj,
                        f"Existing board.json in {rootout} differs from --board {self.board_template}.",
                    )
                return board_file, io.sha(board_file)

            if not self.args.auto_board:
                save_json_tracks(board_file, io.read(self.board_template))
                return board_file, io.sha(board_file)

            helper = r"""
import sys
from pathlib import Path
handoff = Path(sys.argv[1])
src = Path(sys.argv[2])
dst = Path(sys.argv[3])
sys.path[:0] = [str(handoff), *(str(handoff / s) for s in ("core", "orb", "D455_FFS"))]
from localize import board_geometry, estimate_board
from streams import Clip
from tracks import save_json
clip = Clip.open(src)
board = estimate_board(clip)
board_geometry(board)
board["layout_search_exclusions"] = {
    clip.source_hash: (["first"] if board["reference_block"] == "first" else ["full"])
}
dst.parent.mkdir(parents=True, exist_ok=True)
tmp = dst.with_name(dst.name + ".tmp")
save_json(tmp, board)
tmp.replace(dst)
"""
            proc = subprocess.run(
                [str(self.graph_python), "-B", "-c", helper, str(self.handoff_dir), str(src), str(board_file)],
                capture_output=True,
                text=True,
                env=self._subprocess_env(),
            )
            if proc.returncode != 0 or not board_file.is_file():
                detail = (proc.stderr or proc.stdout or "").strip().splitlines()
                tail = detail[-1][:500] if detail else f"exit={proc.returncode}"
                raise RuntimeError(f"Auto board estimation failed for {src.name}: {tail}")
            return board_file, io.sha(board_file)

    def _build_pose_cmd(self, src: Path, board_file: Path, run_out: Path) -> list[str]:
        if FAST_POSE_RUNNER.is_file():
            cmd = [
                str(self.graph_python),
                "-Bu",
                str(FAST_POSE_RUNNER),
                str(src),
                "--handoff-dir",
                str(self.handoff_dir),
                "--board",
                str(board_file),
                "--workers",
                str(self.args.prep_workers),
                "--pipeline",
                self.args.pose_backend,
                "--out",
                str(run_out),
                "--loop-repo",
                str(self.loop_repo),
                "--loop-weights",
                str(self.loop_weights),
                "--loop-python",
                str(self.loop_python),
                "--loop-mask",
                self.args.loop_mask,
                "--loop-stride",
                str(self.args.loop_stride),
                "--graph",
                self.args.graph,
            ]
            if self.use_persistent_loopmap:
                self._start_loopmap_server()
                cmd += ["--loop-socket", str(self.loop_socket_path)]
        else:
            cmd = [
                str(self.graph_python),
                "-Bu",
                str(self.handoff_dir / "run_aplus.py"),
                str(src),
                "--board",
                str(board_file),
                "--poses-only",
                "--workers",
                str(self.args.prep_workers),
                "--pipeline",
                self.args.pose_backend,
                "--out",
                str(run_out),
                "--loop-repo",
                str(self.loop_repo),
                "--loop-weights",
                str(self.loop_weights),
                "--loop-python",
                str(self.loop_python),
                "--loop-mask",
                self.args.loop_mask,
            ]
            if self.args.pose_backend == "loopmap-graph":
                cmd += ["--graph", self.args.graph]

        if self.args.loop_mask == "geo":
            cmd += [
                "--motion-repo",
                str(self.motion_repo),
                "--motion-python",
                str(self.motion_python),
                "--motion-weights",
                str(self.motion_weights),
            ]
        if self.args.acceptance is not None:
            cmd += ["--acceptance", str(self.args.acceptance.resolve())]
        if self.args.motion_cache is not None and self.args.loop_mask == "geo":
            cmd += ["--motion-cache", str(self.args.motion_cache.resolve())]
        if self.args.loop_cache is not None:
            cmd += ["--loop-cache", str(self.args.loop_cache.resolve())]
        return cmd

    def _pose_worker(self, worker_id: int) -> None:
        while True:
            item = self.pose_q.get()
            if item is None:
                self.pose_q.task_done()
                return
            task, src, clip_key = item
            t0 = time.time()
            name = io.safe(src.name)
            rootout = self.out / "work" / task
            job = rootout / name
            archive = self.out / "upload" / task / (name + ".zip")
            try:
                job.mkdir(parents=True, exist_ok=True)
                with self.lock:
                    self.records[clip_key].update(status="running", stage="board_check", updated=now_iso())
                self._write_state()

                if self.is_loopmap:
                    board_file, bh = self._ensure_task_board_loopmap(task.as_posix(), rootout, src)
                    origin = official.fingerprint(
                        src, f"{self.engine_key}:pose={self.args.pose_backend}", bh, self.args.rgb, False
                    )
                else:
                    with self._board_lock(task.as_posix()):
                        board, bh = front.board_for([src], rootout, self.args.board)
                    board_file = rootout / "board.json"
                    origin = official.fingerprint(src, self.engine_key, bh, self.args.rgb, False)

                if archive.is_file():
                    try:
                        info = io.verify(archive)
                        if info["source_fingerprint"] == origin:
                            with zipfile.ZipFile(archive) as zf:
                                held_out = json.loads(zf.read("summary.json")).get("pose_report", {}).get("held_out")
                            with self.lock:
                                self.records[clip_key].update(
                                    status="ok",
                                    stage="verified",
                                    pose_backend=self.args.pose_backend,
                                    frames=info["frames"],
                                    bytes=archive.stat().st_size,
                                    file=archive.relative_to(self.out / "upload").as_posix(),
                                    sha256=io.sha(archive),
                                    ffs_valid_fraction=info["coverage_mean"],
                                    held_out=held_out,
                                    seconds=round(time.time() - t0, 1),
                                    updated=now_iso(),
                                )
                            log(f"[POSE-{worker_id}] REUSE_VERIFIED {clip_key}")
                            self._write_state()
                            continue
                    except Exception:
                        pass

                clip = front.check_raw(src)
                with self.lock:
                    self.records[clip_key].update(
                        status="running",
                        stage=self.args.pose_backend,
                        pose_backend=self.args.pose_backend,
                        frames=len(clip.ns),
                        updated=now_iso(),
                    )
                self._write_state()

                if self.is_loopmap:
                    pose_key = hashlib.sha256(
                        f"{clip.source_hash}:{bh}:{self.args.pose_backend}:{self.args.loop_mask}:{self.args.graph}:s{self.args.loop_stride}".encode()
                    ).hexdigest()
                    posejob = job / "pose_cache" / pose_key
                    result = posejob / "poses"
                    receipt_path = posejob / "pose_receipt.json"
                    reused = False
                    report = None

                    if receipt_path.is_file() and (result / "camera_poses.npz").is_file():
                        try:
                            prev = io.read(receipt_path)
                            if (
                                prev.get("source") == clip.source_hash
                                and prev.get("board") == bh
                                and prev.get("name") == clip.src.name
                                and prev.get("camera") == io.sha(result / "camera_poses.npz")
                            ):
                                report = prev["report"]
                                reused = True
                                log(f"[POSE-{worker_id}] POSE_CACHE_OK {clip_key}")
                        except Exception:
                            reused = False

                    if not reused:
                        if posejob.exists():
                            shutil.rmtree(posejob, ignore_errors=True)
                        log(
                            f"[POSE-{worker_id}] Start {self.args.pose_backend} (mask={self.args.loop_mask}): "
                            f"{clip_key} ({len(clip.ns)} frames)"
                        )
                        run_out = job / f"loopmap_run_{time.time_ns()}"
                        log_path = job / "loopmap_graph.log"
                        cmd = self._build_pose_cmd(src, board_file, run_out)
                        with log_path.open("wb") as log_fp:
                            proc = subprocess.run(
                                cmd, stdout=log_fp, stderr=subprocess.STDOUT, env=self._subprocess_env()
                            )
                        if proc.returncode != 0:
                            reason = extract_run_failure(run_out, src.name, proc.returncode, log_path)
                            shutil.rmtree(run_out, ignore_errors=True)
                            raise RuntimeError(f"{self.args.pose_backend} failed: {reason}")

                        run_board = run_out / "board.json"
                        io.require(run_board.is_file(), f"Missing board.json in {run_out}")
                        io.require(io.sha(run_board) == bh, "board.json SHA256 mismatch after pose runner")

                        clip_out = run_out / "clips" / src.name
                        npz_src = clip_out / "camera_poses.npz"
                        rep_src = clip_out / "report.json"
                        io.require(npz_src.is_file() and rep_src.is_file(), f"Missing outputs in {clip_out}")

                        with np.load(npz_src, allow_pickle=False) as z:
                            front.check_poses(z, len(clip.ns))
                            np.testing.assert_array_equal(clip.ns, z["source_timestamp_ns"])
                            io.require(str(z["board_sha256"]) == bh, "camera_poses.npz board_sha256 mismatch")
                        report = io.read(rep_src)

                        result.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(npz_src, result / "camera_poses.npz")
                        io.write(
                            receipt_path,
                            dict(
                                name=clip.src.name,
                                board=bh,
                                source=clip.source_hash,
                                camera=io.sha(result / "camera_poses.npz"),
                                report=report,
                            ),
                        )
                        shutil.rmtree(run_out, ignore_errors=True)
                else:
                    log(f"[POSE-{worker_id}] Start ORB-SLAM3 + AprilTag: {clip_key} ({len(clip.ns)} frames)")
                    pose_source = hashlib.sha256((io.sha(src / "calibration.json") + io.sha(src / "frames.csv") + bh).encode())
                    for sub in ("rgb", "depth_raw"):
                        for p in sorted((src / sub).glob("*.png")):
                            pose_source.update(bytes.fromhex(io.sha(p)))
                    posejob = job / "pose_cache" / pose_source.hexdigest()
                    result, report = front.locate(clip, posejob, board, bh, self.args.image, self.args.orb_retries)

                pose_sec = round(time.time() - t0, 1)
                with self.lock:
                    self.records[clip_key].update(
                        stage="queued_ffs",
                        pose_backend=self.args.pose_backend,
                        held_out=report.get("held_out"),
                        fit=report.get("fit"),
                        poses=str(result),
                        slam_seconds=pose_sec,
                        pose_seconds=pose_sec,
                        updated=now_iso(),
                    )
                self._write_state()
                log(
                    f"[POSE-{worker_id}] POSE_OK {clip_key} in {pose_sec}s "
                    f"({format_held_out(report.get('held_out'))}) -> queued for GPU FFS"
                )
                self.ffs_q.put((task, src, clip_key, clip, posejob, board_file, archive, origin, t0))
            except Exception as exc:
                self._mark_failed(clip_key, src, job, archive, exc)
            finally:
                self.pose_q.task_done()

    def _ffs_worker(self) -> None:
        try:
            if self.args.legacy_ffs:
                log(f"[GPU-FFS] Loading legacy single-stream TensorRT engine: {self.engine_path}")
                net = TrtStereo(self.engine_path)
            else:
                log(
                    f"[GPU-FFS] Loading official FP32 TensorRT engine ({self.args.ffs_streams}-stream async): "
                    f"{self.engine_path}"
                )
                net = FastOfficialTrtStereo(self.engine_path, n_streams=self.args.ffs_streams)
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
                if self.args.legacy_ffs:
                    with self.gpu_lock_path.open("a+") as lock_fp:
                        fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX)
                        try:
                            info = prepare_upload.from_raw(
                                clip, posejob, board_file, archive, self.args.rgb, origin, net, "trt"
                            )
                        finally:
                            fcntl.flock(lock_fp.fileno(), fcntl.LOCK_UN)
                else:
                    info = fast_from_raw(
                        clip,
                        posejob,
                        board_file,
                        archive,
                        self.args.rgb,
                        origin,
                        net,
                        backend_dir=self.backend_dir,
                        backend="trt",
                        gpu_lock_path=self.gpu_lock_path,
                    )

                if self.args.double_verify:
                    vinfo = io.verify(archive)
                    frames_verified = vinfo["frames"]
                else:
                    frames_verified = len(clip.rows)
                actual_sha = io.sha(archive)
                with zipfile.ZipFile(archive) as zf:
                    io.require(zf.testzip() is None, "Corrupt ZIP entry detected")
                    summary_obj = json.loads(zf.read("summary.json"))
                    held_out = summary_obj.get("pose_report", {}).get("held_out")
                    frames_verified = int(summary_obj.get("pairs", frames_verified))
                ffs_sec = round(time.time() - t_ffs, 1)
                total_sec = round(time.time() - t_all_start, 1)
                with self.lock:
                    self.records[clip_key].update(
                        status="ok",
                        stage="verified",
                        frames=frames_verified,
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
                    kept_preview: Path | None = None
                    if not self.args.no_keep_preview:
                        try:
                            kept_preview = self._preserve_preview_mp4(src, archive)
                        except Exception as pexc:
                            log(f"[CLEANUP] Warning: failed to keep preview MP4 for {clip_key}: {pexc}")
                    freed_bytes = 0
                    for target in (src, job):
                        if target.is_dir():
                            freed_bytes += sum(f.stat().st_size for f in target.rglob("*") if f.is_file())
                            shutil.rmtree(target)
                    if kept_preview is not None and kept_preview.is_file():
                        preview_mb = kept_preview.stat().st_size / 1024 / 1024
                        log(
                            f"[CLEANUP] Cleaned raw frames & cache for {clip_key}, "
                            f"freed {freed_bytes/1024/1024:.1f} MiB, "
                            f"kept preview {kept_preview.name} ({preview_mb:.1f} MiB) and {archive.name}"
                        )
                    else:
                        log(
                            f"[CLEANUP] Cleaned raw frames & cache for {clip_key}, "
                            f"freed {freed_bytes/1024/1024:.1f} MiB, kept {archive.name}"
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
                    dict(
                        clip=clip_key,
                        status="queued",
                        stage="queued_pose",
                        pose_backend=self.args.pose_backend,
                        updated=now_iso(),
                    ),
                )
            self._write_state()
            self.pose_q.put((task, src, clip_key))
            added += 1
            log(f"[WATCH] Enqueued new clip: {clip_key}")
        return added

    def run(self) -> None:
        pose_threads = [
            threading.Thread(target=self._pose_worker, args=(i + 1,), name=f"pose-{i+1}", daemon=True)
            for i in range(self.args.pose_workers)
        ]

        def _boot_loopmap():
            if not self.is_loopmap:
                self.loop_ready.set()
                return
            try:
                self._start_loopmap_server()
            except Exception as exc:
                self.loop_error = exc
                self.loop_ready.set()

        loop_boot_thread = threading.Thread(target=_boot_loopmap, name="loopmap-boot", daemon=True)
        ffs_thread = threading.Thread(target=self._ffs_worker, name="gpu-ffs", daemon=True)
        ffs_thread.start()
        loop_boot_thread.start()
        self.net_ready.wait()
        self.loop_ready.wait()
        if self.net_error is not None:
            self._stop_loopmap_server()
            raise self.net_error
        if self.loop_error is not None:
            self._stop_loopmap_server()
            raise self.loop_error
        for t in pose_threads:
            t.start()

        log(
            f"Live pipeline started | backend={self.args.pose_backend} (mask={self.args.loop_mask}, "
            f"stride={self.args.loop_stride}, persistent_lm={self.use_persistent_loopmap}, graph={self.args.graph}) | "
            f"ffs={'legacy-b1' if self.args.legacy_ffs else f'2stream-async-fp32({self.args.ffs_streams}s)'} | "
            f"raw={self.raw} | out={self.out} | pose_workers={self.args.pose_workers} | "
            f"prep_workers={self.args.prep_workers} | rgb={self.args.rgb} | "
            f"auto_cleanup={not self.args.keep_raw} | keep_preview={not self.args.keep_raw and not self.args.no_keep_preview} | once={self.args.once}"
        )

        def handle_sig(signum, frame):
            log("Shutdown signal received; draining active jobs...")
            self.stop_event.set()

        signal.signal(signal.SIGINT, handle_sig)
        signal.signal(signal.SIGTERM, handle_sig)

        try:
            if self.args.once:
                self.scan_once()
                self.pose_q.join()
                self.ffs_q.join()
            else:
                last_hb = time.time()
                while not self.stop_event.is_set():
                    self.scan_once()
                    self._reconcile_deleted_uploads()
                    if time.time() - last_hb >= 30:
                        with self.lock:
                            ok = sum(1 for r in self.records.values() if r.get("status") == "ok")
                            tot = len(self.records)
                        log(
                            f"[STATUS] total={tot} ok={ok} queued={tot - ok} "
                            f"pose_q={self.pose_q.qsize()} ffs_q={self.ffs_q.qsize()}"
                        )
                        last_hb = time.time()
                    self.stop_event.wait(self.args.poll_sec)
        finally:
            for _ in pose_threads:
                self.pose_q.put(None)
            for t in pose_threads:
                t.join()
            self.ffs_q.put(None)
            ffs_thread.join()
            self._stop_loopmap_server()
            self._write_state()
            with self.lock:
                ok = sum(1 for r in self.records.values() if r.get("status") == "ok")
                tot = len(self.records)
            log(f"Pipeline stopped cleanly. Summary: total={tot}, ok={ok}, queued={tot - ok}")


def main() -> None:
    cv2.setNumThreads(1)
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--backend-dir",
        dest="backend_dir",
        type=Path,
        default=Path(os.environ.get("BACKEND_DIR", str(here.parent / "stereo_slam_backend"))),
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
        help="Path to official static FP32 TensorRT Fast-FoundationStereo .engine file",
    )
    p.add_argument(
        "--pose-backend",
        choices=("loopmap-graph", "loopmap-metric", "orb-slam3"),
        default=os.environ.get("POSE_BACKEND", "loopmap-graph"),
        help="Pose localization backend (default: loopmap-graph)",
    )
    p.add_argument("--board", type=Path, default=Path(os.environ["BOARD_FILE"]) if os.environ.get("BOARD_FILE") else None)
    p.add_argument("--auto-board", action="store_true", help="Estimate a per-task 2-tag board instead of fixed --board")
    p.add_argument("--handoff-dir", type=Path, default=Path(os.environ["POSE_HANDOFF_DIR"]) if os.environ.get("POSE_HANDOFF_DIR") else None)
    p.add_argument("--graph-python", type=Path, default=Path(os.environ.get("GRAPH_PYTHON", "python3")))
    p.add_argument("--loop-repo", type=Path, default=Path(os.environ["LOOP_REPO"]) if os.environ.get("LOOP_REPO") else None)
    p.add_argument("--loop-python", type=Path, default=Path(os.environ.get("LOOP_PYTHON", "python3")))
    p.add_argument("--raw-loop-python", type=Path, default=Path(os.environ["RAW_LOOP_PYTHON"]) if os.environ.get("RAW_LOOP_PYTHON") else None)
    p.add_argument("--loop-weights", type=Path, default=Path(os.environ["LOOP_WEIGHTS"]) if os.environ.get("LOOP_WEIGHTS") else None)
    p.add_argument("--motion-repo", type=Path, default=Path(os.environ["MOTION_REPO"]) if os.environ.get("MOTION_REPO") else None)
    p.add_argument("--motion-python", type=Path, default=Path(os.environ["MOTION_PYTHON"]) if os.environ.get("MOTION_PYTHON") else None)
    p.add_argument("--motion-weights", type=Path, default=Path(os.environ["MOTION_WEIGHTS"]) if os.environ.get("MOTION_WEIGHTS") else None)
    p.add_argument("--loop-mask", choices=("tag", "geo"), default=os.environ.get("LOOP_MASK", "tag"))
    p.add_argument("--loop-stride", type=int, default=int(os.environ.get("LOOP_STRIDE", "2")))
    p.add_argument("--graph", choices=("gtsam", "scipy", "auto"), default="gtsam")
    p.add_argument("--no-persistent-loopmap", action="store_true")
    p.add_argument("--ffs-streams", type=int, default=int(os.environ.get("FFS_STREAMS", "2")))
    p.add_argument("--legacy-ffs", action="store_true")
    p.add_argument("--double-verify", action="store_true")
    p.add_argument("--gpu-lock", type=Path, default=Path(os.environ.get("GPU_LOCK_FILE", str(here / ".gpu.lock"))))
    p.add_argument("--acceptance", type=Path, default=None)
    p.add_argument("--motion-cache", type=Path, default=None)
    p.add_argument("--loop-cache", type=Path, default=None)
    p.add_argument("--image", default="orbslam3-offline:fixed-v1")
    p.add_argument("--rgb", choices=("h264", "lossless"), default="h264")
    p.add_argument("--orb-retries", type=int, default=1)
    p.add_argument("--pose-workers", "--slam-workers", dest="pose_workers", type=int, default=2)
    p.add_argument("--prep-workers", type=int, default=int(os.environ.get("PREP_WORKERS", "12")))
    p.add_argument("--poll-sec", type=float, default=3.0)
    p.add_argument("--keep-raw", action="store_true", help="Keep raw capture frames & work cache after verify (default: auto-delete heavy frames, keep preview .mp4)")
    p.add_argument("--no-keep-preview", action="store_true", help="Also delete preview color.mp4 from raw/ on auto-cleanup")
    p.add_argument("--once", action="store_true", help="Process all currently ready clips and exit")
    args = p.parse_args()
    io_use_fast = not args.legacy_ffs
    load_backend(args.backend_dir, use_fast_ffs=io_use_fast)
    io.require(args.pose_workers >= 1, "--pose-workers must be >= 1")
    io.require(args.prep_workers >= 1, "--prep-workers must be >= 1")
    LivePipeline(args).run()


if __name__ == "__main__":
    main()
