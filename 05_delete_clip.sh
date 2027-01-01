#!/usr/bin/env bash
# Purge one or more clips from a batch with zero remaining trace (as if never collected).
# Supports both daemon upload/ batches (zip + index.json + SHA256SUMS + progress.json + preview .mp4)
# and pure-UVC raw/ batches (clip dirs + raw/SHA256SUMS).
# Usage:
#   bash ./05_delete_clip.sh --batch batch_01 --list
#   bash ./05_delete_clip.sh --batch batch_01 --dry-run <uid_or_clip_or_task/clip>
#   bash ./05_delete_clip.sh --batch batch_01 <uid_or_clip_or_task/clip> [...]
# Options:
#   --batch <name>   Batch name (defaults to $BATCH_BASE/.current_batch)
#   --list           List all clips discovered in the batch
#   --dry-run        Preview matched clips and paths without modifying disk
#   --force          Allow deletion even if a live daemon marks the clip queued/running
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "$SCRIPT_DIR/.env" ]; then
  set -a; source "$SCRIPT_DIR/.env"; set +a
fi

BATCH_BASE="${BATCH_BASE:-$SCRIPT_DIR/batches}"
CAPTURE_PYTHON="${CAPTURE_PYTHON:-$SCRIPT_DIR/.venv-capture/bin/python}"
if [ ! -x "$CAPTURE_PYTHON" ]; then
  CAPTURE_PYTHON="$(command -v python3)"
fi

"$CAPTURE_PYTHON" - "$BATCH_BASE" "$@" <<'PY'
from __future__ import annotations

import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def now_iso() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def write_json_atomic(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False),
        encoding="utf-8",
    )
    tmp.replace(path)


def dir_size(p: Path) -> int:
    if p.is_file():
        return p.stat().st_size
    if not p.is_dir():
        return 0
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_clip_key(task: str, name: str) -> str:
    task = task.strip("/")
    if task in ("", "."):
        return name
    return f"{task}/{name}"


def split_clip_key(key: str) -> tuple[str, str]:
    key = key.strip("/")
    if "/" in key:
        t, n = key.rsplit("/", 1)
        return t, n
    return ".", key


def strip_known_ext(name: str) -> str:
    for ext in (".zip.part", ".mp4.tmp", ".zip", ".mp4"):
        if name.endswith(ext):
            return name[: -len(ext)]
    return name


def discover_clips(raw_root: Path, out_root: Path) -> dict[str, dict]:
    found: dict[str, dict] = {}

    def touch(clip_key: str, source: str, status: str | None = None) -> None:
        t, n = split_clip_key(clip_key)
        k = normalize_clip_key(t, n)
        rec = found.setdefault(k, dict(key=k, task=t, name=n, sources=set(), status=None))
        rec["sources"].add(source)
        if status:
            rec["status"] = status

    uploads = out_root / "upload"
    idx_path = uploads / "index.json"
    if idx_path.is_file():
        try:
            idx = json.loads(idx_path.read_text(encoding="utf-8-sig"))
            for item in idx.get("files", []):
                ck = item.get("clip")
                if not ck and item.get("file"):
                    ck = strip_known_ext(str(item["file"]))
                if ck:
                    touch(str(ck), "index", "ok")
        except Exception:
            pass

    if uploads.is_dir():
        for zp in sorted(uploads.rglob("*.zip")):
            rel = zp.relative_to(uploads).as_posix()
            touch(strip_known_ext(rel), "zip")

    prog_path = out_root / "progress.json"
    if prog_path.is_file():
        try:
            prog = json.loads(prog_path.read_text(encoding="utf-8-sig"))
            for item in prog.get("clips", []):
                ck = item.get("clip")
                if ck:
                    touch(str(ck), "progress", str(item.get("status") or ""))
        except Exception:
            pass

    if raw_root.is_dir():
        for mp4 in sorted(raw_root.glob("*/*.mp4")):
            touch(f"{mp4.parent.name}/{mp4.stem}", "preview_mp4")
        for mp4 in sorted(raw_root.glob("*.mp4")):
            touch(mp4.stem, "preview_mp4")
        for sf in sorted(raw_root.rglob("summary.json")):
            clip_dir = sf.parent
            if clip_dir == raw_root:
                continue
            rel = clip_dir.relative_to(raw_root).as_posix()
            touch(rel, "raw_dir")
        for pat in ("*/clip_*", "*/*_rgbd_*", "clip_*", "*_rgbd_*"):
            for d in sorted(raw_root.glob(pat)):
                if d.is_dir():
                    rel = d.relative_to(raw_root).as_posix()
                    touch(rel, "raw_dir")

    return found


def resolve_selector(sel: str, catalog: dict[str, dict]) -> dict:
    raw_sel = sel.strip().replace("\\", "/").rstrip("/")
    if not raw_sel:
        raise ValueError("Empty selector")

    parts = [p for p in raw_sel.split("/") if p and p != "."]
    name_only = strip_known_ext(parts[-1])
    key_cand = normalize_clip_key(parts[-2], name_only) if len(parts) >= 2 else None
    raw_key = strip_known_ext(raw_sel)

    for cand in (raw_key, key_cand):
        if cand and cand in catalog:
            return catalog[cand]

    exact_name = [rec for rec in catalog.values() if rec["name"] == name_only]
    if len(exact_name) == 1:
        return exact_name[0]
    if len(exact_name) > 1:
        cands = ", ".join(sorted(r["key"] for r in exact_name))
        raise ValueError(f"Selector '{sel}' matches multiple tasks; include task name: {cands}")

    if "/" in raw_key:
        sub = [rec for rec in catalog.values() if raw_key in rec["key"]]
    else:
        sub = [rec for rec in catalog.values() if name_only in rec["name"]]
    if len(sub) == 1:
        return sub[0]
    if len(sub) == 0:
        raise ValueError(f"No clip matched '{sel}' (run with --list to inspect available clips)")
    cands = "\n  - ".join(sorted(r["key"] for r in sub))
    raise ValueError(f"Selector '{sel}' is ambiguous ({len(sub)} matches):\n  - {cands}")


def find_active_daemon_pids(raw_root: Path, out_root: Path) -> list[int]:
    pids: list[int] = []
    raw_s = str(raw_root.resolve())
    out_s = str(out_root.resolve())
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return pids
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == os.getpid():
            continue
        try:
            cmd = (entry / "cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="ignore")
        except OSError:
            continue
        if "live_daemon.py" in cmd and (f"--raw {raw_s}" in cmd or f"--out {out_s}" in cmd):
            pids.append(pid)
    return pids


def main() -> int:
    batch_base = Path(sys.argv[1])
    parser = argparse.ArgumentParser(
        prog="05_delete_clip.sh",
        description="Completely purge one or more clips from a batch with zero remaining trace.",
    )
    parser.add_argument("--batch", default="", help="Batch name (defaults to .current_batch)")
    parser.add_argument("--list", action="store_true", help="List all clips in the batch")
    parser.add_argument("--dry-run", action="store_true", help="Preview deletions without modifying disk")
    parser.add_argument("--force", action="store_true", help="Allow deleting clips marked queued/running")
    parser.add_argument("clips", nargs="*", help="UID, clip name, task/clip, or file path to purge")
    args = parser.parse_args(sys.argv[2:])

    batch = args.batch.strip()
    if not batch and (batch_base / ".current_batch").is_file():
        batch = (batch_base / ".current_batch").read_text(encoding="utf-8").strip()
    if not batch:
        print("Error: specify --batch <name>.", file=sys.stderr)
        return 2

    batch_dir = batch_base / batch
    raw_root = batch_dir / "raw"
    out_root = batch_dir / "out"
    uploads = out_root / "upload"
    if not batch_dir.is_dir():
        print(f"Error: batch directory not found: {batch_dir}", file=sys.stderr)
        return 2

    catalog = discover_clips(raw_root, out_root)
    if args.list:
        if not catalog:
            print(f"No clips found in batch {batch}.")
            return 0
        print(f"=== Clips in batch {batch} ({len(catalog)}) ===")
        for key in sorted(catalog):
            rec = catalog[key]
            st = rec["status"] or "-"
            srcs = ",".join(sorted(rec["sources"]))
            print(f"  {key}  [status={st} | {srcs}]")
        return 0

    if not args.clips:
        parser.print_help()
        return 2

    targets: list[dict] = []
    seen_keys: set[str] = set()
    try:
        for sel in args.clips:
            rec = resolve_selector(sel, catalog)
            if rec["key"] not in seen_keys:
                seen_keys.add(rec["key"])
                targets.append(rec)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    active_pids = find_active_daemon_pids(raw_root, out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    state_lock_path = out_root / ".state.lock"

    with state_lock_path.open("a+") as lock_fp:
        fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX)
        try:
            prog_path = out_root / "progress.json"
            prog_data = None
            if prog_path.is_file():
                prog_data = json.loads(prog_path.read_text(encoding="utf-8-sig"))
                status_map = {
                    str(c.get("clip")): str(c.get("status") or "")
                    for c in prog_data.get("clips", [])
                    if isinstance(c, dict) and c.get("clip")
                }
                if active_pids and not args.force:
                    busy = [
                        (t["key"], status_map.get(t["key"], ""))
                        for t in targets
                        if status_map.get(t["key"]) in ("queued", "running")
                    ]
                    if busy:
                        msg = ", ".join(f"{k}({st})" for k, st in busy)
                        print(
                            f"Refusing to delete while live_daemon.py (PID {active_pids}) is handling: {msg}. "
                            "Wait until finished or pass --force.",
                            file=sys.stderr,
                        )
                        return 1

            target_keys = {t["key"] for t in targets}
            plan_paths: list[Path] = []
            task_upload_dirs: set[Path] = set()
            for t in targets:
                task, name = t["task"], t["name"]
                if task in ("", "."):
                    up_dir = uploads
                    raw_dir = raw_root
                    work_dir = out_root / "work"
                else:
                    up_dir = uploads / task
                    raw_dir = raw_root / task
                    work_dir = out_root / "work" / task
                    task_upload_dirs.add(up_dir)
                candidates = [
                    up_dir / f"{name}.zip",
                    up_dir / f"{name}.zip.part",
                    raw_dir / f"{name}.mp4",
                    raw_dir / f"{name}.mp4.tmp",
                    raw_dir / name,
                    work_dir / name,
                ]
                for p in candidates:
                    if p.exists() or p.is_symlink():
                        plan_paths.append(p)

            total_bytes = sum(dir_size(p) for p in plan_paths)
            print(f"=== Batch {batch} | {'DRY-RUN' if args.dry_run else 'PURGE'} ({len(targets)} clip(s)) ===")
            for t in targets:
                print(f"  Clip: {t['key']}")
            for p in plan_paths:
                print(f"  Remove: {p} ({dir_size(p)/1024/1024:.1f} MiB)")
            if active_pids:
                print(f"  Note: active daemon PID {active_pids} will reconcile state on its next poll.")
            if args.dry_run:
                print(f"Dry-run complete: would free {total_bytes/1024/1024:.1f} MiB.")
                return 0

            for p in plan_paths:
                if p.is_dir() and not p.is_symlink():
                    shutil.rmtree(p)
                else:
                    p.unlink(missing_ok=True)
            for up_dir in sorted(task_upload_dirs):
                if up_dir.is_dir():
                    try:
                        next(up_dir.iterdir())
                    except StopIteration:
                        up_dir.rmdir()

            # Update progress.json (Mode A daemon batches)
            remaining_rows = None
            if prog_data is not None:
                remaining_rows = [
                    c
                    for c in prog_data.get("clips", [])
                    if isinstance(c, dict)
                    and str(c.get("clip") or "") not in target_keys
                    and c.get("status") != "failed"
                ]
                succ = [r for r in remaining_rows if r.get("status") == "ok"]
                running = [r for r in remaining_rows if r.get("status") != "ok"]
                prog_data.update(
                    updated=now_iso(),
                    total=len(remaining_rows),
                    succeeded=len(succ),
                    running=len(running),
                    clips=remaining_rows,
                )
                write_json_atomic(prog_path, prog_data)

            # Update upload/index.json and upload/SHA256SUMS (Mode A daemon batches)
            idx_path = uploads / "index.json"
            remaining_files: list[dict] = []
            if uploads.is_dir() and (idx_path.is_file() or (uploads / "SHA256SUMS").is_file()):
                idx_obj = json.loads(idx_path.read_text(encoding="utf-8-sig")) if idx_path.is_file() else {}
                for item in idx_obj.get("files", []):
                    ck = str(item.get("clip") or "")
                    rel = str(item.get("file") or "")
                    if not ck and rel:
                        ck = strip_known_ext(rel)
                    if ck in target_keys:
                        continue
                    if not rel or not (uploads / rel).is_file():
                        continue
                    remaining_files.append(item)
                req_cnt = len(remaining_rows) if remaining_rows is not None else len(remaining_files)
                idx_obj.update(
                    schema=idx_obj.get("schema", "d455.ffs_slam.compact.v1"),
                    requested=req_cnt,
                    succeeded=len(remaining_files),
                    complete=(len(remaining_files) == req_cnt and len(remaining_files) > 0),
                    files=remaining_files,
                )
                write_json_atomic(idx_path, idx_obj)

                sha_tmp = uploads / "SHA256SUMS.tmp"
                sha_tmp.write_text(
                    "".join(f"{r['sha256']}  {r['file']}\n" for r in remaining_files),
                    encoding="utf-8",
                )
                sha_tmp.replace(uploads / "SHA256SUMS")

            # Update raw/SHA256SUMS if present (Mode B pure-UVC batches)
            raw_sha = raw_root / "SHA256SUMS"
            if raw_sha.is_file():
                lines = []
                for f in sorted(p for p in raw_root.rglob("*") if p.is_file() and p.name != "SHA256SUMS"):
                    rel = f.relative_to(raw_root).as_posix()
                    lines.append(f"{sha256_file(f)}  {rel}\n")
                tmp_sha = raw_root / "SHA256SUMS.tmp"
                tmp_sha.write_text("".join(lines), encoding="utf-8")
                tmp_sha.replace(raw_sha)
        finally:
            fcntl.flock(lock_fp.fileno(), fcntl.LOCK_UN)

    print(
        f"Purged {len(targets)} clip(s) (freed {total_bytes/1024/1024:.1f} MiB). "
        f"Remaining verified upload packages: {len(remaining_files)}."
    )
    if remaining_files and (uploads / "SHA256SUMS").is_file():
        chk = subprocess.run(
            ["sha256sum", "-c", "SHA256SUMS"],
            cwd=str(uploads),
            capture_output=True,
            text=True,
        )
        if chk.returncode != 0:
            print("Warning: SHA256SUMS check failed!", file=sys.stderr)
            print(chk.stdout + chk.stderr, file=sys.stderr)
            return 1
        print("SHA256SUMS verified OK.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
PY
