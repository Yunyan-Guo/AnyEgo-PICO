#!/usr/bin/env python3
"""Universal Linux camera capture server with PICO 4 Ultra wireless preview and control.

Works with any USB/UVC webcam, industrial camera, capture card, or RTSP source via
``camera_backends.py`` (``--backend uvc``), as well as optional synchronized stereo
RGB-D + IR + IMU plugins (``--backend realsense``) with background depth/SLAM processing.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import datetime as dt
import hmac
import ipaddress
import json
import os
from pathlib import Path
import re
import secrets
import select
import shutil
import socket
import ssl
import struct
import subprocess
import sys
import tempfile
import termios
import threading
import time
import tty

HERE = Path(__file__).resolve().parent
APP_DIR = HERE / "recorder_app"
sys.path.insert(0, str(APP_DIR))
sys.path.insert(0, str(HERE))

import av
import cv2
import ifaddr
import numpy as np
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

from pico_media_linux import LatestRGB, LowDelayH264, CLOCK
from camera_backends import create_camera_backend, list_available_cameras
import record_ir

BASE = HERE / "pico_config"
# Wire-protocol / Android package constants required by the prebuilt PICO client binary
PKG = "local.d455.pc"
ACT = PKG + "/local.d455.pc.MainActivity"
WIRE = struct.Struct("!BIQ")
PRIVATE_LANS = tuple(map(ipaddress.ip_network, ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")))


def _ignored_cidrs():
    raw = os.environ.get("IGNORE_CIDRS", "").strip()
    nets = []
    for item in raw.split(","):
        item = item.strip()
        if item:
            try:
                nets.append(ipaddress.ip_network(item, strict=False))
            except ValueError:
                pass
    return tuple(nets)


def _ignored_iface_pattern():
    base = r"docker|br-|veth|virbr|meta|tun|tap|lo\b|vmnet"
    extra = [re.escape(x.strip()) for x in os.environ.get("IGNORE_IFACES", "").split(",") if x.strip()]
    return re.compile(base + ("|" + "|".join(extra) if extra else ""), re.IGNORECASE)


def log(s):
    print(time.strftime("%H:%M:%S"), s, flush=True)


def network(requested=None, peer=None, previous=None, preferred=None):
    ignore_re = _ignored_iface_pattern()
    ignore_nets = _ignored_cidrs()
    candidates = []
    for adapter in ifaddr.get_adapters():
        aname = (adapter.nice_name or adapter.name or "").lower()
        if not requested and ignore_re.search(aname):
            continue
        for ent in adapter.ips:
            if not ent.is_IPv4:
                continue
            a = ipaddress.ip_interface(f"{ent.ip}/{ent.network_prefix}")
            if not any(a.ip in block for block in PRIVATE_LANS):
                continue
            if not requested and any(a.ip in block for block in ignore_nets):
                continue
            if requested and requested != str(a.ip):
                continue
            same_net = bool(peer and ipaddress.ip_address(peer) in a.network)
            same_prev_net = bool(previous and ipaddress.ip_address(previous) in a.network)
            known = bool(preferred and preferred == adapter.name)
            wireless = bool(re.search(r"wl|wi-fi|wlan|wireless", aname))
            score = (same_net, known, str(a.ip) == previous, same_prev_net, wireless)
            candidates.append((score, a))
    if not candidates:
        raise RuntimeError("未找到可用的局域网 IPv4 网卡，请检查网线或用 --bind 指定采集主机 IP。")
    return max(candidates, key=lambda x: x[0])[1]


def adapter_name(addr):
    return next(
        (a.name for a in ifaddr.get_adapters() for e in a.ips if e.is_IPv4 and e.ip == str(addr.ip)),
        None,
    )


def beacon(ip, port, token):
    nonce = secrets.token_bytes(16)
    data = b"D455PC-LAN-v1\0" + ip.packed + struct.pack("!H", port) + nonce
    return nonce + hmac.digest(token.encode("ascii"), data, "sha256")


def announce(addr, cfg):
    if addr.network.prefixlen >= 31:
        return
    port = cfg["port"]
    data = beacon(addr.ip, port, cfg["token"])
    targets = [str(addr.network.broadcast_address)]
    peer = cfg.get("peer")
    if peer and peer != str(addr.ip):
        try:
            p_ip = ipaddress.ip_address(peer)
            if any(p_ip in block for block in PRIVATE_LANS):
                targets.insert(0, peer)
        except ValueError:
            pass
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as out:
        out.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        out.setsockopt(socket.IPPROTO_IP, socket.IP_TTL, 4)
        out.bind((str(addr.ip), 0))
        out.setblocking(False)
        sent = False
        for target in targets:
            try:
                out.sendto(data, (target, port))
                sent = True
            except OSError:
                if target == targets[-1] and not sent:
                    raise


def load_profile():
    p = BASE / "pair.json"
    if not p.exists():
        return None
    return json.loads(p.read_text("utf-8"))


def remember_route(cfg, addr, peer):
    path = BASE / "pair.json"
    saved = load_profile()
    if not saved or saved.get("token") != cfg["token"] or saved.get("port") != cfg["port"]:
        return
    update = dict(host=str(addr.ip), peer=peer, adapter=adapter_name(addr))
    if all(saved.get(k) == v for k, v in update.items()):
        return
    saved.update(update)
    with tempfile.TemporaryDirectory(dir=BASE) as td:
        tmp = Path(td) / "pair.json"
        tmp.write_text(json.dumps(saved), "utf-8")
        tmp.replace(path)
    cfg.update(update)


def adb(*args, quiet=False):
    binary = shutil.which("adb")
    if not binary:
        raise RuntimeError("未找到 adb，请先安装 android-tools-adb。")
    cmd = [binary, "-d", *args]
    p = subprocess.run(cmd, capture_output=True, timeout=40, encoding="utf-8", errors="replace")
    if p.returncode or "Error:" in p.stderr or "Failure [" in p.stdout:
        raise RuntimeError(
            "PICO 未通过 USB 连接或未授权 USB 调试，请插好头显并在头显中允许调试后重试。"
            if quiet
            else (p.stderr or p.stdout).strip()
        )
    return p.stdout.strip()


def provision(addr, port, renew=False, peer=None):
    BASE.mkdir(parents=True, exist_ok=True)
    pem = BASE / "host.pem"
    if renew or not pem.exists():
        key = ec.generate_private_key(ec.SECP256R1())
        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "PICO Camera Host")])
        now = dt.datetime.now(dt.timezone.utc)
        cert = (
            x509.CertificateBuilder()
            .subject_name(name)
            .issuer_name(name)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - dt.timedelta(days=1))
            .not_valid_after(now + dt.timedelta(days=1825))
            .sign(key, hashes.SHA256())
        )
        tmp = BASE / "host.new"
        tmp.write_bytes(
            cert.public_bytes(serialization.Encoding.PEM)
            + key.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.PKCS8,
                serialization.NoEncryption(),
            )
        )
        tmp.replace(pem)
    cert = x509.load_pem_x509_certificate(pem.read_bytes())
    pin = cert.fingerprint(hashes.SHA256()).hex()
    old = load_profile()
    token = old["token"] if old and not renew and pin == old.get("pin") else secrets.token_hex(32)
    cfg = dict(host=str(addr.ip), port=port, token=token, pin=pin)
    appdir = "/sdcard/Android/data/" + PKG + "/files"
    adb("shell", "mkdir", "-p", appdir)
    with tempfile.TemporaryDirectory(dir=BASE) as td:
        profile = Path(td) / "pair.json"
        profile.write_text(json.dumps(cfg), "utf-8")
        adb("push", str(profile), appdir + "/pair.tmp")
        adb("shell", "mv", appdir + "/pair.tmp", appdir + "/pair.json")
        cfg.update(peer=peer, adapter=adapter_name(addr))
        profile.write_text(json.dumps(cfg), "utf-8")
        profile.replace(BASE / "pair.json")
    log(f"配对资料已通过 USB 写入 PICO（主机地址 {addr.ip}:{port}）。拔下 USB 后日常使用 Wi-Fi 无线预览和操控。")


def launch():
    adb("shell", "input", "keyevent", "KEYCODE_WAKEUP")
    result = adb("shell", "am", "start", "-W", "-n", ACT, "--ez", "refresh", "true")
    if "being kept" in result:
        log("头显仍在运行其他应用。请退出原应用后，从应用库打开 PICO 采集客户端。")


def pair(args):
    model = adb("shell", "getprop", "ro.product.model", quiet=True)
    if model != "A9210":
        log(f"检测到头显型号 {model}（非标准 A9210 标识，继续尝试配对）")
    info = adb("shell", "ip", "-4", "addr", "show", "wlan0")
    match = re.search(r"\binet (\d+\.\d+\.\d+\.\d+)/", info)
    if not match:
        raise RuntimeError("请先将 PICO 连接到局域网 Wi-Fi。")
    pico_ip = match[1]
    addr = network(args.bind, pico_ip)
    apk = APP_DIR / "pico_client.apk"
    if not apk.is_file() and (APP_DIR / "D455PC.apk").is_file():
        apk = APP_DIR / "D455PC.apk"
    if args.install:
        if not apk.is_file():
            raise RuntimeError(f"缺少客户端安装包 {apk}")
        try:
            adb("install", "-r", str(apk))
        except RuntimeError as exc:
            if "INSTALL_FAILED_UPDATE_INCOMPATIBLE" in str(exc) or "signatures do not match" in str(exc):
                log("检测到 PICO 上已安装旧签名版本的采集客户端，正在自动卸载旧版并安装新版…")
                adb("uninstall", PKG)
                adb("install", str(apk))
            else:
                raise
    previous = load_profile()
    provision(addr, args.port or (previous or {}).get("port", 8765), args.renew, pico_ip)
    launch()
    log(f"已完成配对：Host={addr.ip} <-> PICO={pico_ip}。若两者不在同一子网，只要 PICO 能访问 {addr.ip} 即可直连。")


def preview_canvas(img, sd):
    """Reserve a dedicated top bar for the PICO HUD so the overlay never blocks the camera view."""
    w, h = (640, 400) if sd else (1280, 800)
    top_bar = 62 if sd else 124  # uv.y = 0.00..0.155 (HUD occupies uv.y = 0.01..0.15)
    avail_h = h - top_bar
    ih, iw = img.shape[:2]
    scale = min(w / iw, avail_h / ih)
    cw, ch = round(iw * scale), round(ih * scale)
    resized = cv2.resize(img, (cw, ch), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    x = (w - cw) // 2
    y_top = top_bar + (avail_h - ch) // 2
    y_bot = h - ch - y_top
    return cv2.copyMakeBorder(resized, y_top, y_bot, x, w - cw - x, cv2.BORDER_CONSTANT, value=0)


class PreviewEncoder:
    def __init__(self, sd, cpu):
        self.enc = LowDelayH264(not cpu, log)
        self.sd = sd
        self.enc.rate = 1_500_000 if sd else 8_000_000
        self.initial = True

    def frame(self, pts, img):
        frame = av.VideoFrame.from_ndarray(preview_canvas(img, self.sd), format="bgr24")
        frame.pts = pts * 9 // 100
        frame.time_base = CLOCK
        nalus = list(self.enc._encode_frame(frame, self.initial))
        self.initial = False
        return b"".join(b"\x00\x00\x00\x01" + n for n in nalus)


def _parse_tag_ids(spec: str | None) -> tuple[int, ...]:
    if not spec:
        return ()
    out = []
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        try:
            val = int(part)
            if val not in out:
                out.append(val)
        except ValueError:
            pass
    return tuple(out)


class AprilTagPrecheck:
    """Lightweight background AprilTag (tag36h11) visibility checker for PICO HUD."""

    def __init__(self, required_ids: tuple[int, ...] = (), mode: str = "all"):
        self.required_ids = tuple(required_ids)
        self.mode = mode if mode in ("all", "any") else "all"
        self.enabled = bool(self.required_ids)
        self._det = None
        if self.enabled:
            try:
                opt = cv2.aruco.DetectorParameters()
                opt.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
                opt.adaptiveThreshWinSizeMax = 47
                opt.adaptiveThreshWinSizeStep = 8
                opt.minMarkerPerimeterRate = 0.012
                self._det = cv2.aruco.ArucoDetector(
                    cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11),
                    opt,
                )
            except Exception:
                self.enabled = False
                self._det = None
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._stop = threading.Event()
        self._pending_gray = None
        self._last_submit = 0.0
        self._seen_ids: tuple[int, ...] = ()
        self._has_result = False
        self._thread = None
        if self.enabled:
            self._thread = threading.Thread(target=self._worker, name="apriltag-precheck", daemon=True)
            self._thread.start()

    def submit(self, bgr: np.ndarray, interval: float = 0.5) -> None:
        if not self.enabled or bgr is None:
            return
        now = time.monotonic()
        if now - self._last_submit < interval:
            return
        self._last_submit = now
        try:
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        except Exception:
            return
        with self._lock:
            self._pending_gray = gray
        self._event.set()

    def _worker(self) -> None:
        while not self._stop.is_set():
            self._event.wait(0.5)
            self._event.clear()
            if self._stop.is_set():
                return
            with self._lock:
                gray = self._pending_gray
                self._pending_gray = None
            if gray is None or self._det is None:
                continue
            try:
                _, ids, _ = self._det.detectMarkers(gray)
                seen = tuple(sorted({int(x) for x in ids.ravel()})) if ids is not None else ()
            except Exception:
                seen = ()
            with self._lock:
                self._seen_ids = seen
                self._has_result = True

    def status(self) -> tuple[bool, bool, str]:
        """Return (has_result, all_required_visible, short_hud_text)."""
        if not self.enabled:
            return False, True, ""
        with self._lock:
            has_res = self._has_result
            seen = self._seen_ids
        if not has_res:
            return False, True, "标定板检测中…"
        seen_set = set(seen)
        seen_str = ",".join(str(i) for i in seen)
        if self.mode == "any":
            matched = [i for i in self.required_ids if i in seen_set]
            if matched:
                return True, True, f"标定板✓(Tag {seen_str})"
            req_str = "/".join(str(i) for i in self.required_ids)
            if seen:
                return True, False, f"⚠需Tag{req_str}(仅见{seen_str})"
            return True, False, f"⚠未见Tag{req_str}"
        missing = [i for i in self.required_ids if i not in seen_set]
        if not missing:
            return True, True, f"标定板✓(Tag {seen_str})"
        miss_str = ",".join(str(i) for i in missing)
        if seen:
            return True, False, f"⚠缺Tag{miss_str}(仅见{seen_str})"
        return True, False, f"⚠未见Tag{miss_str}"

    def close(self) -> None:
        self._stop.set()
        self._event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.5)


def _env_serial_set(name: str) -> frozenset[str]:
    return frozenset(x.strip() for x in os.environ.get(name, "").split(",") if x.strip())


class Server:
    def __init__(self, args, addr, config):
        self.args = args
        self.addr = addr
        self.cfg = config
        self.client = None
        self.box = LatestRGB(asyncio.get_running_loop())
        self.fps = 0.0
        self.state = None
        self.rec_start = None
        self.last_save = 0.0
        self.notice = ""
        self.notice_detail = ""
        self.notice_flag = 1
        self.demo = args.demo
        self.local = getattr(args, "local", False)
        self.daemon_enabled = getattr(args, "daemon_enabled", False)
        self.batch_name = getattr(args, "batch", None) or ""
        self.task_name = getattr(args, "task", None) or args.output.name
        self.upload_dir = getattr(args, "upload_dir", None)
        self.progress_file = getattr(args, "progress_file", None)
        if self.progress_file is None and self.upload_dir is not None and self.upload_dir.parent.name == "upload":
            self.progress_file = self.upload_dir.parent.parent / "progress.json"
        self._clip_count = 0
        self._clip_stats = dict(total=0, valid=0, queued=0)
        self._clip_count_at = 0.0
        self.tag_checker = AprilTagPrecheck(
            _parse_tag_ids(getattr(args, "board_tags", "")),
            mode=getattr(args, "board_tags_mode", "all"),
        )
        self.preview_index = 0
        if not self.demo:
            excluded = (
                _env_serial_set("CAMERA_EXCLUDE_SERIALS")
                | frozenset(getattr(args, "exclude_serial", None) or ())
            )
            target_sn = args.serial or os.environ.get("CAMERA_SERIAL") or None
            self.cam = create_camera_backend(
                args,
                None if self.local else self.publish_preview,
                log,
                excluded_serials=excluded,
                target_serial=target_sn,
            )
        else:
            self.cam = None

    def publish_preview(self, bgr):
        self.preview_index += 1
        interval = 1.0 if (self.cam and self.cam.state == "recording") else 0.5
        self.tag_checker.submit(bgr, interval=interval)
        if self.cam.fps <= 35 or self.preview_index % 2 == 1:
            self.box.publish(bgr)

    def task_clip_stats(self, force=False) -> dict:
        now = time.monotonic()
        if not force and now - self._clip_count_at < 1.5:
            return self._clip_stats
        verified = set()
        if self.upload_dir and self.upload_dir.is_dir():
            for zp in self.upload_dir.glob("*.zip"):
                verified.add(zp.stem)
        task_keys = {self.args.output.name, self.task_name}
        failed_names = set()
        has_progress = bool(self.progress_file and self.progress_file.is_file())
        if has_progress:
            try:
                pdata = json.loads(self.progress_file.read_text("utf-8-sig"))
                for rec in pdata.get("clips", []):
                    if not isinstance(rec, dict) or rec.get("status") != "failed":
                        continue
                    clip_key = str(rec.get("clip") or "").strip("/")
                    if "/" in clip_key:
                        rec_task, rec_name = clip_key.rsplit("/", 1)
                    else:
                        rec_task, rec_name = "", clip_key
                    if not rec_name or rec_name in verified:
                        continue
                    if rec_task and rec_task != "." and rec_task not in task_keys:
                        continue
                    failed_names.add(rec_name)
            except Exception:
                pass
        raw_ready = set()
        if self.args.output.is_dir():
            for sf in self.args.output.glob("*/summary.json"):
                try:
                    info = json.loads(sf.read_text("utf-8-sig"))
                    if info.get("complete") is True and info.get("capture_complete", True) is True:
                        name = sf.parent.name
                        if name not in verified and name not in failed_names:
                            raw_ready.add(name)
                except Exception:
                    pass
        if self.daemon_enabled or verified or has_progress:
            valid_cnt = len(verified)
            queued_cnt = len(raw_ready)
        else:
            valid_cnt = len(raw_ready)
            queued_cnt = 0
        total_cnt = valid_cnt + queued_cnt
        self._clip_count = total_cnt
        self._clip_stats = dict(total=total_cnt, valid=valid_cnt, queued=queued_cnt)
        self._clip_count_at = now
        return self._clip_stats

    def task_clip_count(self, force=False) -> int:
        return self.task_clip_stats(force=force)["total"]

    def change(self, start):
        if not self.cam:
            return
        if self.cam.set_recording(start) and start:
            self.rec_start = time.monotonic()
            self.notice = ""
            self.notice_detail = ""

    def discard(self):
        if not self.cam:
            return
        if self.cam.discard_recording():
            self.notice = ""
            self.notice_detail = ""

    def status(self, sd):
        now = time.monotonic()
        cam = self.cam
        state = cam.state if cam else "demo"
        count = cam.count if cam else 0
        infrared = record_ir.label(getattr(cam, "ir_streams", ()))
        if getattr(cam, "with_imu", False):
            infrared += " + IMU"
        unit = getattr(cam, "frame_unit", "组" if infrared else "帧")
        task = self.task_name
        batch_prefix = f"批次 {self.batch_name} · " if self.batch_name else ""
        if self.state != state:
            if state == "recording" and self.rec_start is None:
                self.rec_start = now
            if state == "preview" and self.state in ("recording", "saving", "discarding"):
                self.last_save = now
                self.rec_start = None
                st = self.task_clip_stats(force=True)
                cnt_summary = f"共 {st['total']} 有效 {st['valid']} 排队 {st['queued']}"
                if getattr(cam, "last_discarded", False):
                    self.notice_flag = 3
                    self.notice = f"已放弃本次录制 · {task} {cnt_summary} · 按音量＋开录"
                    self.notice_detail = "临时文件已彻底删除（不保存，当作未发生过）"
                else:
                    err = cam.record_error
                    info = cam.last_summary or {}
                    gaps = (
                        info.get("color_counter_gaps", 0)
                        or info.get("depth_counter_gaps", 0)
                        or any(info.get("ir_counter_gaps", {}).values())
                    )
                    mp4 = bool(info.get("mp4"))
                    self.notice_flag = 3 if err or not count or gaps or not mp4 else 1
                    issue = "提前停录 · " if err else ("发现缺帧 · " if gaps else "")
                    self.notice = (
                        f"{issue}已保存 {count} {unit} · {task} {cnt_summary} · 按音量＋开录"
                        if count
                        else f"未保存画面，请检查采集主机 · {task} ({cnt_summary})"
                    )
                    save_msg = (
                        f"{batch_prefix}已入队后台处理"
                        if self.daemon_enabled
                        else f"{batch_prefix}已保存到本地批次目录"
                    )
                    self.notice_detail = (
                        save_msg
                        if mp4
                        else f"{batch_prefix}MP4 异常，请检查采集主机"
                    )
                    if count and not err and info.get("capture_complete") is False:
                        self.notice_flag = 3
                        self.notice = f"已保存 {count} 组 · IMU 或硬件时间戳异常，未计入"
                        self.notice_detail = f"任务 {task} · {cnt_summary}"
            self.state = state
        stats = self.task_clip_stats()
        total, valid, queued = stats["total"], stats["valid"], stats["queued"]
        cnt_text = f"共 {total} 有效 {valid} 排队 {queued}"
        tag_has, tag_ok, tag_text = self.tag_checker.status()
        flag = 0
        mode = "流畅" if sd else "高清"
        rate = f"{self.fps:.1f} {unit}/秒" if self.fps else "测帧中"
        detail = ""
        if cam:
            base_detail = f"{batch_prefix}{cam.fps} fps · {rate} · {mode}预览"
            detail = f"{tag_text} · {base_detail}" if tag_text else base_detail
        wire_state = "saving" if state == "discarding" else state
        if state == "demo":
            title = f"串流自检 · 任务 {task} · 未录制"
            flag = 1
            detail = "Host → PICO · 顶部独立状态栏预览"
        elif state == "starting":
            title = f"正在连接相机 · {task} ({cnt_text})"
            detail = "请保持相机正常连接主机"
            flag = 3
        elif state == "recording":
            sec = int(now - (self.rec_start or now))
            title = (
                f"● {sec//60:02}:{sec%60:02} · {task} ({cnt_text}) · {count} {unit}"
                if count
                else f"● 录制准备中 · {task} ({cnt_text})"
            )
            detail = "按音量＋保存 · 按音量－放弃不保存"
            if tag_text:
                detail += f" · {tag_text}"
            if cam and cam.depth_warning:
                detail += " · ⚠有效深度<10%"
            flag = 2 if count else 3
        elif state == "saving":
            title = f"正在保存 · 任务 {task} · {count} {unit}"
            detail = (
                f"{batch_prefix}保存完成后自动入队后台处理"
                if self.daemon_enabled
                else f"{batch_prefix}正在写入视频与时间戳文件"
            )
            flag = 3
        elif state == "discarding":
            title = f"正在放弃本段录制（不保存）· 任务 {task}"
            detail = f"正在清理临时文件 · {cnt_text}"
            flag = 3
        elif state != "preview":
            title = "相机中断，请查看主机终端"
            flag = 3
        elif self.notice and now - self.last_save < 4.5:
            title = self.notice
            if self.notice_detail:
                detail = f"{tag_text} · {self.notice_detail}" if tag_text else self.notice_detail
            flag = self.notice_flag
        else:
            title = f"任务 {task} · {cnt_text} · 未录制 · 按音量＋开录"
            flag = 3 if (tag_has and not tag_ok) else 0
        if cam and cam.depth_warning and state == "preview":
            detail = "⚠ 有效深度低于 10% · 请检查镜头遮挡和拍摄距离"
            if not flag:
                flag = 3
        return dict(state=wire_state, count=count, text=title, detail=detail, flag=flag, sd=sd)

    async def connection(self, reader, writer):
        remote = writer.get_extra_info("peername")[0]
        tasks = []
        try:
            # Allow any private LAN client (authenticated by TLS cert pinning + 256-bit token)
            if not any(ipaddress.ip_address(remote) in block for block in PRIVATE_LANS):
                return
            h = await asyncio.wait_for(reader.readline(), 4)
            if len(h) > 120 or not h.startswith(b"D455PC1 "):
                return
            parts = h.split()
            if len(parts) != 3 or not secrets.compare_digest(parts[1], self.cfg["token"].encode("ascii")):
                return
            if parts[2] not in (b"SD", b"HD"):
                return
            sd = parts[2] == b"SD"
            prior, self.client = self.client, writer
            if prior:
                prior.close()
            log(f"PICO 已通过加密连接   {remote}   {'流畅 640×400' if sd else '高清 1280×800'}，仅发送彩色预览。")
            try:
                await asyncio.to_thread(remember_route, self.cfg, self.addr, remote)
            except (OSError, ValueError):
                pass
            encoder = PreviewEncoder(sd, self.args.cpu)
            writer.get_extra_info("socket").setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            ack = asyncio.Semaphore(3)
            outstanding = 0

            async def send(kind, data, pts=0):
                writer.write(WIRE.pack(kind, len(data), pts) + data)
                await asyncio.wait_for(writer.drain(), 3)

            async def stream():
                nonlocal outstanding
                zero = None
                tick = None
                size = frames = 0
                while True:
                    await asyncio.wait_for(ack.acquire(), 5)
                    t, img = await self.box.take()
                    if zero is None:
                        zero = t
                    pts = (t - zero) // 1000
                    data = await asyncio.to_thread(encoder.frame, pts, img)
                    if not data:
                        ack.release()
                        continue
                    outstanding += 1
                    await send(1, data, pts)
                    if tick is None:
                        tick = time.monotonic()
                        continue
                    size += len(data)
                    frames += 1
                    elapsed = time.monotonic() - tick
                    if elapsed >= 8:
                        log(f"彩色预览发送 {frames/elapsed:.1f} fps   H.264 {size*8/elapsed/1e6:.2f} Mbps")
                        tick = time.monotonic()
                        frames = size = 0

            async def updates():
                while True:
                    state = self.status(sd)
                    await send(0, json.dumps(state, ensure_ascii=False).encode("utf-8"))
                    await asyncio.sleep(0.2)

            async def read():
                nonlocal outstanding
                while self.client is writer:
                    c = await asyncio.wait_for(reader.readexactly(1), 6)
                    if self.client is not writer:
                        return
                    if c == b".":
                        if outstanding:
                            outstanding -= 1
                            ack.release()
                    elif c == b"+":
                        if self.cam:
                            if self.cam.state == "preview":
                                self.change(True)
                            elif self.cam.state == "recording":
                                elapsed = time.monotonic() - (self.rec_start or 0.0)
                                if elapsed >= 1.0:
                                    self.change(False)
                                else:
                                    log("忽略 1 秒内的重复音量＋（防误触停止）")
                    elif c == b"-":
                        if self.cam and self.cam.state == "recording":
                            self.discard()
                    elif c not in (b"?",):
                        return

            tasks = [asyncio.create_task(fn()) for fn in (stream, updates, read)]
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        except (asyncio.IncompleteReadError, ConnectionError, ssl.SSLError, asyncio.TimeoutError):
            pass
        except Exception as exc:
            log(f"串流错误 {type(exc).__name__} {str(exc)[:130]}")
        finally:
            for t in tasks:
                t.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            if writer is self.client:
                self.client = None
                log("PICO 已断开，主机上的录制不受影响。")
            writer.close()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(writer.wait_closed(), 2)

    async def listen(self, ctx, addr):
        try:
            return await asyncio.start_server(
                self.connection,
                str(addr.ip),
                self.cfg["port"],
                ssl=ctx,
                ssl_handshake_timeout=4,
                limit=2048,
                reuse_address=True,
            )
        except OSError as e:
            if e.errno == 98:
                raise RuntimeError(f"端口 {self.cfg['port']} 已被占用，请先退出旧的采集窗口。") from e
            raise

    async def follow_network(self, ctx):
        warned = False
        check_at = 0.0
        while True:
            if time.monotonic() >= check_at:
                check_at = time.monotonic() + 3
                try:
                    addr = await asyncio.to_thread(
                        network, self.args.bind, None, str(self.addr.ip), self.cfg.get("adapter")
                    )
                except (RuntimeError, OSError):
                    addr = None
                if addr != self.addr or not self.srv.is_serving():
                    if self.srv.is_serving():
                        self.srv.close()
                        if self.client:
                            self.client.close()
                        log("局域网已变化，等待恢复。已开始的录制会继续。")
                    if addr is not None:
                        try:
                            self.srv = await self.listen(ctx, addr)
                            self.addr = addr
                            log(f"已切换到 {addr.ip}，等待 PICO 重连。")
                            warned = False
                        except (RuntimeError, OSError) as exc:
                            if not warned:
                                log(f"重试局域网监听  {exc}")
                            warned = True
            if self.client is None and self.srv.is_serving():
                try:
                    announce(self.addr, self.cfg)
                except OSError:
                    if not warned:
                        log("无法发送自动发现广播，PICO 仍可直接连接已配对地址。")
                    warned = True
            await asyncio.sleep(1)

    async def run(self):
        monitor = None
        if self.local:
            log("纯本机采集 · 无需头显。就绪后按 R 开录，录制中按 R 保存 / 按 X 放弃不保存，Q 退出。")
        else:
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.minimum_version = ssl.TLSVersion.TLSv1_2
            ctx.load_cert_chain(BASE / "host.pem")
            port = self.cfg["port"]
            self.srv = await self.listen(ctx, self.addr)
            monitor = asyncio.create_task(self.follow_network(ctx))
            st = self.task_clip_stats(force=True)
            log(
                f"Camera Capture Server · {self.addr.ip}:{port} · 任务 {self.task_name} "
                f"(共 {st['total']} 条 · 有效 {st['valid']} · 排队 {st['queued']})"
            )
            log("PICO 按键：音量＋ 开录 / 结束按音量＋保存 / 按音量－放弃不保存。终端键盘：R 开始或保存，X 放弃，Q 退出。")
        if self.cam:
            self.cam.start()
        if self.demo:
            image = np.zeros((800, 1280, 3), np.uint8)
            for i, v in enumerate(
                [(255, 255, 255), (0, 255, 255), (255, 255, 0), (0, 255, 0), (0, 0, 255), (255, 0, 0), (0, 0, 0)]
            ):
                image[:, i * 1280 // 7 : (i + 1) * 1280 // 7] = v

        fd = sys.stdin.fileno() if sys.stdin and sys.stdin.isatty() else None
        old_tty = termios.tcgetattr(fd) if fd is not None else None
        if fd is not None:
            tty.setcbreak(fd)

        start = tick = msg = time.monotonic()
        last = 0
        keys = 0.0
        next_frame = start
        try:
            if self.args.open:
                await asyncio.to_thread(launch)
            while not self.args.seconds or time.monotonic() - start < self.args.seconds:
                now = time.monotonic()
                if self.cam and self.cam.error:
                    raise RuntimeError(str(self.cam.error))
                if self.demo and now >= next_frame:
                    frame = image.copy()
                    cv2.putText(frame, f"CAMERA TEST {self.box.count}", (80, 640), 0, 2, (30, 60, 150), 4)
                    self.box.publish(frame)
                    next_frame = max(next_frame + 1 / 30, now)
                if fd is not None:
                    while select.select([sys.stdin], [], [], 0)[0]:
                        key = sys.stdin.read(1).lower()
                        if key == "q":
                            return
                        if key == "r" and self.cam and now - keys > 0.6:
                            keys = now
                            if self.cam.state == "preview":
                                self.change(True)
                            elif self.cam.state == "recording":
                                self.change(False)
                        if key == "x" and self.cam and self.cam.state == "recording" and now - keys > 0.6:
                            keys = now
                            self.discard()
                n = self.cam.pair_count if self.cam else self.box.count
                if n == 0:
                    tick = now
                elif now - tick >= 1:
                    self.fps = (n - last) / (now - tick)
                    tick = now
                    last = n
                self.status(False)
                if now - msg > 8:
                    link = "本机模式" if self.local else ("PICO 已连接" if self.client else "等待 PICO")
                    log(
                        f"{self.cam.mode if self.cam else '测试图'} {self.fps:.1f} fps   "
                        f"{link}   {self.state}   {self.cam.count if self.cam else 0} 组"
                    )
                    msg = now
                await asyncio.sleep(0.01)
        finally:
            if fd is not None and old_tty is not None:
                termios.tcsetattr(fd, termios.TCSADRAIN, old_tty)
            if monitor:
                monitor.cancel()
                await asyncio.gather(monitor, return_exceptions=True)
                self.srv.close()
            if self.client:
                self.client.close()
            if self.cam:
                await asyncio.to_thread(self.cam.close)
            self.tag_checker.close()


async def main():
    p = argparse.ArgumentParser(description=__doc__)
    record_ir.add_arguments(p)
    p.add_argument("--backend", choices=("auto", "uvc", "realsense"), default=os.environ.get("CAMERA_BACKEND", "auto"), help="Camera backend")
    p.add_argument("--device", default=None, help="UVC camera index, /dev/videoN path, or stream/video URL")
    p.add_argument("--width", type=int, default=None, help="UVC capture width (default 1280)")
    p.add_argument("--height", type=int, default=None, help="UVC capture height (default 720)")
    p.add_argument("--output", type=Path, default=HERE / "batches" / "default" / "raw" / "task_01")
    p.add_argument("--batch", default="", help="Current batch name for HUD display")
    p.add_argument("--task", default="", help="Current task name for HUD display")
    p.add_argument("--upload-dir", type=Path, default=None, help="Verified upload dir for this task (for accurate clip count)")
    p.add_argument("--progress-file", type=Path, default=None, help="Daemon progress.json path")
    p.add_argument("--board-tags", default="", help="Comma-separated AprilTag 36h11 IDs required in preview HUD (empty to disable)")
    p.add_argument("--board-tags-mode", choices=("all", "any"), default="all", help="Require 'all' or 'any' of --board-tags to be visible in HUD")
    p.add_argument("--daemon-enabled", action="store_true", help="Indicate background processing daemon is active for HUD status")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--serial", default=None, help="Target camera serial number")
    p.add_argument("--exclude-serial", action="append", default=[], help="Ignore specific camera serial(s) when auto-selecting")
    p.add_argument("--manual-color", type=float, nargs=3, metavar=("EXPOSURE", "GAIN", "WB"))
    p.add_argument("--local", action="store_true", help="Local keyboard recording without PICO")
    p.add_argument("--video-only", action="store_true")
    p.add_argument("--install", action="store_true")
    p.add_argument("--pair", action="store_true")
    p.add_argument("--renew", action="store_true")
    p.add_argument("--open", action="store_true")
    p.add_argument("--demo", action="store_true")
    p.add_argument("--seconds", type=float, default=0)
    p.add_argument("--bind", default=None)
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--list-cameras", action="store_true")
    args = p.parse_args()

    if args.list_cameras:
        excluded = (
            _env_serial_set("CAMERA_EXCLUDE_SERIALS")
            | frozenset(args.exclude_serial or ())
        )
        list_available_cameras(excluded)
        return

    args.ir_streams = record_ir.selected(p, args)
    if args.local:
        args.output.mkdir(parents=True, exist_ok=True)
        await Server(args, None, None).run()
        return
    if args.install or args.pair or args.renew:
        await asyncio.to_thread(pair, args)
        return
    config = load_profile()
    if not config:
        raise RuntimeError("请先通过 USB 将 PICO 接到主机，运行: bash ./01_pair_pico.sh")
    address = network(args.bind, previous=config["host"], preferred=config.get("adapter"))
    if str(address.ip) != config["host"]:
        log(f"主机地址从 {config['host']} 变为 {address.ip}。PICO 会尝试自动发现，若连不上请重跑 01_pair_pico.sh。")
    args.output.mkdir(parents=True, exist_ok=True)
    await Server(args, address, config).run()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
    except Exception as e:
        log("启动或运行失败  " + str(e))
        sys.exit(1)
