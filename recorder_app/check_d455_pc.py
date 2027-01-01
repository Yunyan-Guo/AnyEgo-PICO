"""Offline quality and integrity checks for finalized D455 PC-assisted clips.

Read the newest d455_rgbd_*_pc_848x480 in E:/camera_slam, or pass a root
or a specific session folder. The nominal profile comes from calibration.json,
independently of the measured frame cadence. No device, camera SDK, or network needed.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from check_capture_metadata import SCHEMA as CAPTURE_SCHEMA, inspect_metadata

HERE=Path(__file__).resolve().parent
cv2.setNumThreads(1)
PROFILES = {
    # Target Hz -> (colour width/height, raw depth width/height)
    30: ((848,480),(848,480)),
    60: ((848,480),(848,480)),
}
LEGACY_PROFILES = {
    30: {((1280,800),(848,480))},
}
COLOR_FIELDS = ("exposure","gain","white_balance")
COMPACT_IR = "compact_ir_v1"

def quant(hist, p):
    return int(np.searchsorted(hist.cumsum(), np.ceil(hist.sum()*p/100.0)))

def percentile(a, p):
    return float(np.percentile(a,p))

def measure(task):
    folder,row,(w,h),(dw,dh),compact=task
    i=int(row["index"])
    results={}
    images=[]
    specs = [("color_path",(h,w,3),np.uint8), ("depth_raw_path",(dh,dw),np.uint16)]
    if not compact:
        specs.append(("depth_aligned_path",(h,w),np.uint16))
    specs.extend((k,(dh,dw),np.uint8) for k in ("ir1_path","ir2_path") if k in row)
    for k,dims,dt in specs:
        try:
            a=np.fromfile(str(folder/row[k]),dtype=np.uint8)
        except OSError as exc:
            raise ValueError(f"Cannot read {k} frame {i}: {row[k]}") from exc
        results[k+"_bytes"]=a.size
        if a[:8].tobytes() != b"\x89PNG\r\n\x1a\n":
            raise ValueError(f"Not a PNG at {k} frame {i}")
        img=cv2.imdecode(a,cv2.IMREAD_UNCHANGED)
        if img is None or img.shape!=dims or img.dtype!=dt:
            raise ValueError(f"Unreadable PNG or wrong dimensions/bit depth at {k} frame {i}")
        if k.startswith("ir"):
            results[k.removesuffix("_path")+"_luma"]=float(img.mean())
        else:
            images.append(img)
    bgr,raw=images[:2]
    gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
    lum=cv2.calcHist([gray],[0],None,[256],[0,256]).reshape(-1)
    depth=np.bincount(raw.ravel(),minlength=65536)
    depth[0]=depth[-1]=0
    results.update(luma=float(gray.mean()),dark_pct=float(lum[:11].sum()/gray.size*100),bright_pct=float(lum[245:].sum()/gray.size*100),
                   laplacian_var=cv2.meanStdDev(cv2.Laplacian(gray,cv2.CV_16S))[1][0,0]**2,
                   raw_valid_pct=100*depth.sum()/raw.size,
                   raw_near500_pct=100*depth[:500].sum()/raw.size)
    if not compact:
        aligned=images[2]
        center=aligned[h//4:3*h//4,w//4:3*w//4]
        results.update(aligned_valid_pct=100*np.count_nonzero((aligned!=0)&(aligned!=65535))/aligned.size,
                       aligned_center_valid_pct=100*np.count_nonzero((center>0)&(center!=65535))/center.size)
    thumb=cv2.resize(gray,(480,round(480*h/w)),interpolation=cv2.INTER_AREA)
    return results,lum.astype(np.int64),depth,thumb

def motion(prev,img,rgb_size):
    if prev is None: return 0,0,0
    pts=cv2.goodFeaturesToTrack(prev,maxCorners=150,qualityLevel=.015,minDistance=8)
    if pts is None:return 0,0,0
    pts2,st,err=cv2.calcOpticalFlowPyrLK(prev,img,pts,None,winSize=(17,17),maxLevel=2,criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,15,.03))
    keep=(st.ravel()==1)&(err.ravel()<25)
    scale=np.asarray(rgb_size)/img.shape[::-1]
    mov=np.linalg.norm((pts[keep]-pts2[keep])*scale,axis=2).ravel()
    return int(keep.sum()), (percentile(mov,50) if len(mov) else 0),float(cv2.absdiff(prev,img).mean())



PATTERN = "d455_rgbd_*_pc_848x480"
STREAMS = (("color_path", "rgb"), ("depth_raw_path", "depth_raw"),
           ("depth_aligned_path", "depth_aligned"))
FIELDS = ("index", "color_path", "depth_raw_path", "depth_aligned_path",
          "color_timestamp_ms", "depth_timestamp_ms", "color_timestamp_domain",
          "depth_timestamp_domain", "color_frame_number", "depth_frame_number")
IR_FIELDS = ("path", "timestamp_ms", "timestamp_domain", "frame_number")


def _compact_ir(cal, summary):
    """Only a confirmed compact stereo capture may omit the native aligned PNGs."""
    if "storage_profile" not in cal and "storage_profile" not in summary:
        return False
    if cal.get("storage_profile") != COMPACT_IR or summary.get("storage_profile") != COMPACT_IR:
        raise ValueError("Unknown or mismatched storage_profile in calibration.json and summary.json")
    if cal.get("ir_streams") != [1,2] or summary.get("ir_streams") != [1,2]:
        raise ValueError("Compact recording requires both IR streams")
    if "aligned_depth_geometry" in cal:
        raise ValueError("Compact recording unexpectedly declares native aligned depth")
    return True


def _valid_extrinsics(extr):
    r=extr.get("rotation_column_major", [])
    t=extr.get("translation_m", [])
    return len(r)==9 and len(t)==3 and np.isfinite(r+t).all()


def _ir_layout(folder,cal,summary,columns,depth_size,check):
    """Validate all declared IR streams before interpreting image and timestamp columns."""
    streams=cal.get("ir_streams", [])
    if (not isinstance(streams,list) or any(type(i) is not int or i not in (1,2) for i in streams)
            or streams!=sorted(set(streams))):
        raise ValueError("Invalid IR stream indices in calibration.json")
    names=tuple(f"ir{i}" for i in streams)
    expected={f"{name}_{key}" for name in names for key in IR_FIELDS}
    if cal.get("capture_schema") == CAPTURE_SCHEMA:
        from d455_frame_details import FIELDS as metadata_fields
        expected.update(k for k in metadata_fields if k.startswith(("ir1_", "ir2_")))
        if len(set(columns)) != len(columns):
            raise ValueError("Duplicate columns in frames.csv")
    found={k for k in columns if k.startswith(("ir1_", "ir2_"))}
    if found!=expected or any(columns.count(key)!=1 for key in expected):
        raise ValueError("IR columns in frames.csv differ from calibration.json")
    check(summary.get("ir_streams", []) == streams,"IR streams differ from summary")
    folders={d.name for d in (folder/"ir").glob("ir*") if d.is_dir()}
    check(folders==set(names),"IR directories differ from calibration")
    if not streams:
        return names
    check(cal.get("ir_format")=="Y8" and cal.get("ir_fps")==cal["depth_fps"],
          "unexpected IR format or target FPS")
    keys=set(map(str,streams))
    for data,fields in ((cal,("ir_intrinsics","ir_to_depth")),
                        (summary,("ir_frames","ir_fps","ir_counter_gaps","ir_max_skew_ms"))):
        for field in fields:
            if not isinstance(data.get(field),dict) or set(data[field])!=keys:
                raise ValueError(f"Missing or inconsistent {field}")
    for key in keys:
        intr=cal["ir_intrinsics"][key]
        check((intr.get("width"),intr.get("height"))==depth_size and
              all(math.isfinite(intr.get(k,0)) and intr.get(k,0)>0 for k in ("fx","fy","cx","cy")),
              f"bad ir{key} intrinsics")
        check(_valid_extrinsics(cal["ir_to_depth"][key]),f"bad ir{key} to depth extrinsics")
    if len(keys)==2:
        check(_valid_extrinsics(cal.get("ir1_to_ir2",{})),"bad IR stereo extrinsics")
    return names


def select(path):
    if path.match(PATTERN) or (path / "frames.csv").is_file():
        return path
    folders = [d for d in path.glob(PATTERN) if d.is_dir()]
    if not folders:
        raise ValueError(f"No {PATTERN} directory in {path}")
    return max(folders, key=lambda d: d.name)


def _check_device(cal, summary):
    """Legacy clips store just name and serial in the calibration."""
    device = cal.get("device")
    if not isinstance(device, dict):
        raise ValueError("Missing camera identity in calibration.json")
    name = device.get("name")
    serial = device.get("serial_number")
    if not isinstance(name, str) or not re.search(r"\bD455\b", name, re.IGNORECASE):
        raise ValueError("Expected D455 model in calibration.json")
    if not isinstance(serial, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", serial):
        raise ValueError("Missing or invalid D455 serial number in calibration.json")
    if "product_id" in device or "device" in summary:
        if device.get("product_id") != "0B5C":
            raise ValueError("Unexpected D455 product ID in calibration.json")
        if summary.get("device") != device:
            raise ValueError("D455 identity mismatch between summary.json and calibration.json")
    return name, serial


def inspect(folder, *, minimum_duration=0, minimum_fps=None, fixture=False):
    if not (folder / "summary.json").is_file():
        raise ValueError(f"Latest clip has no summary.json, possibly still recording: {folder}")
    summary = json.loads((folder / "summary.json").read_text("utf-8-sig"))
    cal = json.loads((folder / "calibration.json").read_text("utf-8-sig"))
    if summary.get("synthetic") != fixture or (not fixture and cal.get("synthetic")):
        raise ValueError("Only real PC recordings are accepted")
    if cal.get("recording_device") != "D455 PC":
        raise ValueError("Expected a D455 PC clip")
    compact=_compact_ir(cal,summary)
    name, serial = _check_device(cal, summary)
    fps=cal["color_fps"]
    if fps not in PROFILES or cal["depth_fps"]!=fps:
        raise ValueError("Expected matching RGB and depth targets at 30 or 60 Hz")
    if minimum_fps is None:
        minimum_fps=fps*59/60
    if not math.isfinite(minimum_fps) or minimum_fps<0:
        raise ValueError("Invalid minimum FPS")
    rgb_size,depth_size=[(cal[k]["width"],cal[k]["height"])
                         for k in ("color_intrinsics","depth_intrinsics")]
    allowed={PROFILES[fps]}|LEGACY_PROFILES.get(fps,set())
    if (rgb_size,depth_size) not in allowed:
        raise ValueError(f"Unexpected RGB/depth dimensions at {fps} Hz: {rgb_size}/{depth_size}")
    skew_limit=cal["pairing"]["max_skew_ms"]
    with (folder / "frames.csv").open("r", newline="", encoding="utf-8-sig") as f:
        reader=csv.DictReader(f)
        columns=reader.fieldnames or []
        rows=list(reader)
    n = len(rows)
    if n < 2:
        raise ValueError(f"Too few pairs to calculate FPS: {n}")
    errors = []
    result = dict(session=folder.name, complete=summary["complete"], pairs=n,
                  camera_name=name, camera_serial=serial,
                  target_fps=fps,minimum_fps=minimum_fps,max_skew_limit_ms=skew_limit,
                  color_width=rgb_size[0],color_height=rgb_size[1],
                  depth_width=depth_size[0],depth_height=depth_size[1],
                  stop_reason=summary["problem"], peak_queue_pairs=summary["peak_queue_pairs"],
                  queue_limit_pairs=summary["queue_limit_pairs"])
    for key in ("accepted_pairs", "unmatched_color", "unmatched_depth", "png_workers", "mp4_issue"):
        result[key] = summary.get(key)

    def check(condition, problem):
        if not condition:
            errors.append(problem)

    check(summary["complete"] and not summary["problem"], "recording interrupted")
    check(summary.get("target_fps",fps)==fps,"target rate differs from calibration")
    check(n == summary["pairs"], "manifest count differs from summary")
    check(summary.get("accepted_pairs", n) == n, "some accepted frames did not reach disk")
    check(0 <= result["peak_queue_pairs"] <= result["queue_limit_pairs"], "queue counter invalid")
    for k in ("color_intrinsics","depth_intrinsics"):
        intr = cal[k]
        check(all(math.isfinite(intr[x]) and intr[x] > 0 for x in ("fx","fy","cx","cy")), f"bad {k}")
    check(_valid_extrinsics(cal["depth_to_color"]), "bad extrinsics")
    ir_names=_ir_layout(folder,cal,summary,columns,depth_size,check)
    try:
        result.update(inspect_metadata(folder, cal, summary, rows))
    except ValueError as exc:
        # Keep the video metrics available even when a motion stream is incomplete.
        result["capture_metadata_error"] = str(exc)
        check(False, str(exc))
    if columns.count("depth_aligned_path") != 1:
        raise ValueError("Expected one depth_aligned_path column in frames.csv")
    if compact:
        result["storage_profile"]=COMPACT_IR
        check(not (folder/"depth_aligned").exists(), "unexpected depth_aligned in compact recording")
        if any(row["depth_aligned_path"] != "" for row in rows):
            raise ValueError("Compact recording must have empty depth_aligned_path values")
    streams=(STREAMS[:2] if compact else STREAMS) + tuple((name+"_path","ir/"+name) for name in ir_names)
    check(math.isclose(cal["depth_scale_m_per_unit"], .001, rel_tol=1e-5), "unexpected depth unit")
    lock = cal["color_settings"]
    check(lock.get("mode")=="locked", "RGB settings are not locked")
    for key in COLOR_FIELDS:
        value=lock[key]
        check(math.isfinite(value) and (value>=0 if key=="gain" else value>0),f"invalid RGB {key}")
        result["color_"+key]=value
        if "requested_color" in cal:
            check(value==cal["requested_color"].get(key),f"RGB {key} differs from requested value")
    check(lock["exposure"]<=10000//fps,"RGB exposure exceeds the frame period")
    for i, row in enumerate(rows):
        if int(row["index"]) != i or any(row[k] != f"{sub}/{i:06d}.png" for k,sub in streams):
            raise ValueError(f"Noncanonical filename or row index at {i}")
    for _, sub in streams:
        check(sum(1 for _ in (folder / sub).glob("*.png")) == n, f"{sub} PNG count mismatch")

    def col(key, dtype=np.float64):
        return np.array([row[key] for row in rows], dtype=dtype)

    sensors=("color","depth")+ir_names
    domains = {r[k + "_timestamp_domain"] or "" for r in rows for k in sensors}
    check(len(domains) == 1 and "" not in domains, "timestamps use different clocks")
    result["clock"] = " / ".join(sorted(domains))
    ir_skew={}
    depth_ts=col("depth_timestamp_ms")
    for k in sensors:
        ts = col(k + "_timestamp_ms")
        if not np.isfinite(ts).all() or np.any(np.diff(ts) <= 0):
            raise ValueError(f"Non-increasing or invalid {k} timestamps")
        numbers = col(k + "_frame_number", np.int64)
        dt = np.diff(ts)
        ids = np.diff(numbers)
        duration = (ts[-1] - ts[0]) / 1000
        rate = (n-1) / duration
        gaps = int(np.maximum(ids-1, 0).sum())
        result[k + "_seconds"] = duration
        result[k + "_fps"] = rate
        result[k + "_gaps"] = gaps
        result[k + "_nonincreasing_ids"] = int((ids <= 0).sum())
        result[k + "_dt_p95_ms"] = np.percentile(dt, 95)
        result[k + "_dt_max_ms"] = dt.max()
        check(not gaps and (ids > 0).all(), f"{k} frame number gap, duplicate or reset")
        if k in ir_names:
            key=k[2:]
            result[k+"_frames"]=n
            check(n==summary["ir_frames"][key],f"{k} frame count differs from summary")
            check(gaps==summary["ir_counter_gaps"][key] and abs(rate-summary["ir_fps"][key])<.001,
                  f"{k} summary mismatch")
            delta=ir_skew[k]=abs(ts-depth_ts)
            result[k+"_skew_p95_ms"]=np.percentile(delta,95)
            result[k+"_skew_max_ms"]=delta.max()
            check(delta.max() <= min(skew_limit,500/fps)+1e-6, f"{k} skew exceeds pairing tolerance")
            check(abs(summary["ir_max_skew_ms"][key]-delta.max())<.001,f"{k} max skew summary mismatch")
        else:
            check(gaps == summary[k + "_counter_gaps"] and abs(rate-summary[k + "_fps"]) < .001,
                  f"{k} summary mismatch")
        check(duration >= minimum_duration, f"{k} duration below {minimum_duration} s")
        check(rate >= minimum_fps, f"{k} below {minimum_fps} Hz")
    if len(ir_names)==2:
        lr=abs(col("ir1_timestamp_ms")-col("ir2_timestamp_ms"))
        result["ir_stereo_skew_max_ms"]=lr.max()
        check(lr.max() <= min(skew_limit,500/fps)+1e-6, "left/right IR skew exceeds pairing tolerance")
    skew = abs(col("color_timestamp_ms")-depth_ts)
    result.update(skew_p50_ms=np.median(skew), skew_p95_ms=np.percentile(skew,95),
                  skew_max_ms=skew.max(), write_elapsed_sec=summary["elapsed_sec"])
    check(skew.max() <= min(skew_limit,500/fps)+1e-6, "skew exceeds pairing tolerance")
    check(abs(summary["max_skew_ms"] - skew.max()) < .001, "max skew summary mismatch")
    check(math.isclose(skew_limit, 500/fps, abs_tol=.001),
          "unexpected pairing tolerance")

    records, prev = [], None
    lum = np.zeros(256, np.int64)
    depth = np.zeros(65536, np.int64)
    with ThreadPoolExecutor(max_workers=5) as pool:
        # Bound the number of queued histograms and thumbnails for long recordings.
        for offset in range(0,n,24):
            batch = ((folder,r,rgb_size,depth_size,compact) for r in rows[offset:offset+24])
            for metrics,yhist,dhist,img in pool.map(measure,batch):
                i = len(records)
                lum += yhist
                depth += dhist
                tracks, movement, _ = motion(prev,img,rgb_size)
                delta = 0 if prev is None else cv2.absdiff(prev,img).mean()
                metrics.update(index=i,skew_ms=skew[i],track_count=tracks,motion_px=movement,absdiff=delta)
                for k in ir_names:
                    metrics[k+"_skew_ms"]=ir_skew[k][i]
                records.append(metrics)
                prev = img
    def series(k):
        return np.asarray([r[k] for r in records], dtype=np.float64)
    metrics=("laplacian_var","motion_px","raw_valid_pct")
    if not compact:
        metrics+=("aligned_valid_pct","aligned_center_valid_pct")
    for k in metrics:
        a = series(k)
        for p in (5,50,95):
            result[f"{k}_p{p:02d}"] = np.percentile(a,p)
        result[k+"_mean"] = a.mean()
    for p in (5,50,95):
        result[f"valid_depth_p{p:02d}_m"] = quant(depth,p)*cal["depth_scale_m_per_unit"] if depth.sum() else 0
    check(depth.sum()>0 and (compact or result["aligned_valid_pct_mean"]>0), "no valid depth")
    result["zero_raw_depth_frames"] = int((series("raw_valid_pct") == 0).sum())
    if not compact:
        result["zero_aligned_depth_frames"] = int((series("aligned_valid_pct") == 0).sum())
    check(not (result["zero_raw_depth_frames"] or result.get("zero_aligned_depth_frames",0)),
          "at least one depth frame has no valid pixels")
    lap = series("laplacian_var")
    speed = series("motion_px")
    result["lap_median_fastest10pct"] = np.median(lap[speed>=np.percentile(speed,90)])
    result["lap_median_slowest10pct"] = np.median(lap[speed<=np.percentile(speed,10)])
    result.update(luma_p05=quant(lum,5),luma_p95=quant(lum,95),
                  dark_pct_Y_0_10=series("dark_pct").mean(),bright_pct_Y_245_255=series("bright_pct").mean(),
                  frame_luma_mean=series("luma").mean(),
                  frame_luma_change_p95=np.percentile(abs(np.diff(series("luma"))),95),
                  duplicate_adjacent_thumbnail=int((series("absdiff")[1:]==0).sum()))
    for k in ir_names:
        result[k+"_luma_mean"]=series(k+"_luma").mean()
    for name, _ in streams:
        result[name.removesuffix("_path")+"_png_MB"] = series(name+"_bytes").sum()/1e6
    video=folder/"color.mp4"
    result.update(mp4_frames=0, mp4_fps=0, mp4_MB=0, mp4_codec=summary.get("mp4_codec",""))
    if video.is_file():
        cap = cv2.VideoCapture(str(video))
        try:
            result["mp4_MB"]=video.stat().st_size/1e6
            result["mp4_fps"]=cap.get(cv2.CAP_PROP_FPS)
            while True:
                ok,img = cap.read()
                if not ok:
                    break
                if img.shape != (rgb_size[1],rgb_size[0],3):
                    raise ValueError("Unexpected MP4 dimensions")
                result["mp4_frames"]+=1
        finally:
            cap.release()
    check(summary["mp4"] and result["mp4_frames"] == n and abs(result["mp4_fps"]-fps)<.01,
          "replay MP4 missing, corrupt, or wrong count/rate")
    total=sum(result[k.removesuffix("_path")+"_png_MB"] for k,_ in streams)+result["mp4_MB"]
    total += result.get("gyro_csv_MB", 0) + result.get("accel_csv_MB", 0)
    result.update(total_media_MB=total,media_MB_per_sec=total/(n/fps),
                  committed_per_write_sec=n/summary["elapsed_sec"])
    result["errors"]=" | ".join(errors)
    result["passed"]=not errors
    for k,v in result.items():
        if k!="stereo_baseline_m" and isinstance(v, (float,np.floating)):
            result[k]=round(float(v),5)
    return result,records


def save(target,records):
    with target.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def profile_test(fps,ir_streams=(),*,compact=False):
    (w,h),(dw,dh)=PROFILES[fps]
    streams=STREAMS[:2] if compact else STREAMS
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/"d455_rgbd_20000101_000000_000001_pc_848x480"
        p.mkdir()
        for _,sub in streams:
            (p/sub).mkdir()
        c=dict(device=dict(name="Mock D455",serial_number="MOCK-0001"),recording_device="D455 PC",synthetic=True,
               color_fps=fps,depth_fps=fps,depth_scale_m_per_unit=.001,
               color_settings=dict(mode="locked",exposure=312 if fps==30 else 156,gain=64 if fps==30 else 96,white_balance=5600),
               depth_to_color=dict(rotation_column_major=[1,0,0,0,1,0,0,0,1],translation_m=[0,0,0]),
               pairing=dict(max_skew_ms=500/fps))
        if fps==60:
            c["device"]["product_id"]="0B5C"
            c["requested_color"]={key:c["color_settings"][key] for key in COLOR_FIELDS}
        for kind,a,b in (("color",w,h),("depth",dw,dh)):
            c[kind+"_intrinsics"]=dict(width=a,height=b,fx=640,fy=640,cx=a/2,cy=b/2)
        keys=list(map(str,ir_streams))
        if keys:
            c.update(ir_streams=list(ir_streams),ir_format="Y8",ir_fps=fps,
                     ir_intrinsics=dict.fromkeys(keys,c["depth_intrinsics"]),
                     ir_to_depth=dict.fromkeys(keys,c["depth_to_color"]))
            if len(keys)==2:
                c["ir1_to_ir2"]=dict(c["depth_to_color"],translation_m=[-.095,0,0])
            for key in keys:
                (p/"ir"/f"ir{key}").mkdir(parents=True)
        if compact:
            c["storage_profile"]=COMPACT_IR
        (p/"calibration.json").write_text(json.dumps(c),encoding="utf-8")
        s=dict(synthetic=True,complete=True,problem="",pairs=5,color_fps=fps,depth_fps=fps,
               color_counter_gaps=0,depth_counter_gaps=0,elapsed_sec=.2,max_skew_ms=1.,
               peak_queue_pairs=1,queue_limit_pairs=60,mp4=True)
        if fps==60:s.update(target_fps=fps,device=c["device"].copy())
        if compact:
            s["storage_profile"]=COMPACT_IR
        if keys:
            s.update(ir_streams=list(ir_streams),ir_frames=dict.fromkeys(keys,5),
                     ir_fps=dict.fromkeys(keys,fps),ir_counter_gaps=dict.fromkeys(keys,0),
                     ir_max_skew_ms=dict.fromkeys(keys,.5))
        (p/"summary.json").write_text(json.dumps(s),encoding="utf-8")
        v=cv2.VideoWriter(str(p/"color.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),fps,(w,h))
        with (p/"frames.csv").open("w",encoding="utf-8",newline="") as f:
            writer=csv.writer(f)
            writer.writerow(FIELDS+tuple(f"ir{key}_{field}" for key in keys for field in IR_FIELDS))
            for i in range(5):
                bgr=np.full((h,w,3),60+5*i,dtype=np.uint8)
                v.write(bgr)
                for (_,sub),im in zip(streams,[bgr,np.full((dh,dw),500,np.uint16),
                                               np.full((h,w),500,np.uint16)]):
                    cv2.imencode(".png",im)[1].tofile(str(p/sub/f"{i:06d}.png"))
                row=[i,*(f"{sub}/{i:06d}.png" for _,sub in STREAMS),
                     i*1000/fps,i*1000/fps+1,"test","test",i+1,i+5]
                if compact:
                    row[FIELDS.index("depth_aligned_path")]=""
                for key in keys:
                    path=f"ir/ir{key}/{i:06d}.png"
                    ir=np.full((dh,dw),20*int(key)+i,np.uint8)
                    cv2.imencode(".png",ir)[1].tofile(str(p/path))
                    row.extend([path,i*1000/fps+1.5,"test",i+100*int(key)])
                writer.writerow(row)
        v.release()
        assert select(p.parent)==p
        try:
            inspect(p)
        except ValueError as exc:
            assert "Only real" in str(exc)
        else:
            raise AssertionError("test data accepted as a real session")
        result,rows=inspect(p,fixture=True)
        assert result["camera_serial"]=="MOCK-0001"
        assert result["passed"] and result["mp4_frames"]==5 and result["raw_valid_pct_mean"]==100
        assert result["valid_depth_p50_m"]==.5 and result["skew_p95_ms"]==1
        assert result["target_fps"]==fps and result["minimum_fps"]==fps*59/60
        assert result["mp4_fps"]==fps
        if compact:
            assert result["storage_profile"]==COMPACT_IR
            assert not any("aligned" in key for row in (result,*rows) for key in row)
            assert not (p/"depth_aligned").exists()
            for bad_cal,bad_summary in ((c,{}),({},s),(dict(c,ir_streams=[1]),s),
                                        (dict(c,storage_profile="other"),dict(s,storage_profile="other"))):
                try:
                    _compact_ir(bad_cal,bad_summary)
                except ValueError:
                    pass
                else:
                    raise AssertionError("Unconfirmed compact profile accepted")
        else:
            assert result["aligned_center_valid_pct_mean"]==100
            aligned=p/"depth_aligned"/"000000.png"
            hidden=p/"hidden.png"
            aligned.rename(hidden)
            try:
                inspect(p,fixture=True)
            except ValueError as exc:
                assert "depth_aligned_path" in str(exc)
            else:
                raise AssertionError("Missing legacy aligned PNG accepted")
            finally:
                hidden.rename(aligned)
        save(p/"qa.csv",[result])
        save(p/"quality_frames.csv",rows)
        if keys:
            for key in keys:
                name="ir"+key
                assert result[name+"_frames"]==5 and result[name+"_fps"]==fps
                assert result[name+"_gaps"]==0 and result[name+"_skew_max_ms"]==.5
                assert result[name+"_luma_mean"]==20*int(key)+2
                assert np.isclose(rows[0][name+"_skew_ms"],.5)
            if len(keys)==2:
                with (p/"frames.csv").open("r",encoding="utf-8",newline="") as f:
                    broken=list(csv.DictReader(f))
                broken[-1].update(ir1_frame_number=106,ir2_frame_number=203,
                                  ir1_timestamp_domain="other",ir2_timestamp_ms=4600/fps+1)
                save(p/"frames.csv",broken)
                bad=inspect(p,fixture=True)[0]
                assert not bad["passed"] and all(text in bad["errors"] for text in
                    ("ir1 frame number", "ir2 frame number", "different clocks", "ir2 skew exceeds", "ir2 below"))
                path=p/broken[0]["ir2_path"]
                cv2.imencode(".png",np.ones((dh,dw),np.uint16))[1].tofile(str(path))
                try:
                    inspect(p,fixture=True)
                except ValueError as e:
                    assert "ir2_path" in str(e)
                else:
                    raise AssertionError("Bad IR bit depth accepted")
            return
        if fps==60:
            for changed in (dict(name="Mock D435i"), dict(serial_number=""),
                            dict(serial_number="MOCK-0002"), dict(product_id="0B3A")):
                try:
                    _check_device(dict(device={**c["device"], **changed}), s)
                except ValueError:
                    pass
                else:
                    raise AssertionError("Invalid camera identity accepted")
            c["color_settings"]["exposure"]=c["requested_color"]["exposure"]=78
            c["color_settings"]["gain"]=c["requested_color"]["gain"]=112
            (p/"calibration.json").write_text(json.dumps(c),encoding="utf-8")
            assert inspect(p,fixture=True)[0]["passed"]
            c["color_settings"]["exposure"]=312
            c["pairing"]["max_skew_ms"]=500/30
            (p/"calibration.json").write_text(json.dumps(c),encoding="utf-8")
            rejected=inspect(p,fixture=True)[0]
            assert not rejected["passed"] and all(reason in rejected["errors"]
                for reason in ("requested value","frame period","pairing tolerance"))
            c["color_settings"]["exposure"]=78
            c["pairing"]["max_skew_ms"]=500/fps
            (p/"calibration.json").write_text(json.dumps(c),encoding="utf-8")
            with (p/"frames.csv").open("r",encoding="utf-8",newline="") as f:
                altered=list(csv.DictReader(f))
            for i,row in enumerate(altered):
                row.update(color_timestamp_ms=i*1000/30,depth_timestamp_ms=i*1000/30+9)
            save(p/"frames.csv",altered)
            s.update(color_fps=30,depth_fps=30,max_skew_ms=9)
            (p/"summary.json").write_text(json.dumps(s),encoding="utf-8")
            rejected=inspect(p,fixture=True)[0]
            assert not rejected["passed"] and all(reason in rejected["errors"]
                for reason in ("color below 59","depth below 59","skew exceeds"))
        s.update(complete=False,problem="queue full",pairs=4)
        (p/"summary.json").write_text(json.dumps(s),encoding="utf-8")
        failed,_=inspect(p,fixture=True)
        assert not failed["passed"] and "interrupted" in failed["errors"] and "manifest" in failed["errors"]

def self_test():
    for fps in PROFILES:
        profile_test(fps)
        profile_test(fps,(1,2),compact=True)
    profile_test(30,(1,))
    profile_test(30,(2,))
    profile_test(60,(1,2))
    print("PASS compact stereo at 30/60 fps, profile consistency and missing legacy aligned PNG rejection")
    print("PASS single/stereo IR Y8, frame counters, depth pairing, wrong clock and bit depth rejection")
    print("PASS synthetic 30/60 fps fixtures, D455 identity, replay decode, exposure checks, clock checks and incomplete recording rejection")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path",nargs="?",type=Path,default=Path.home()/"Videos"/"camera_slam")
    parser.add_argument("--min-seconds",type=float,default=0,help="Optional lower bound for first-to-last timestamp span")
    parser.add_argument("--min-fps",type=float,help="Default is 29.5 fps for 30 Hz or 59 fps for 60 Hz")
    parser.add_argument("--csv",type=Path,help="Default is outputs/<session>_quality.csv. The per-frame CSV is saved beside this file.")
    parser.add_argument("--self-test",action="store_true",help="Use an isolated synthetic fixture only")
    args=parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if not __debug__:
        raise RuntimeError("Run without -O to retain image shape checks")
    folder=select(args.path)
    print("Inspecting",folder,flush=True)
    r,rows=inspect(folder,minimum_duration=args.min_seconds,minimum_fps=args.min_fps)
    target=args.csv or HERE/(folder.name+"_quality.csv")
    save(target,[r])
    save(target.parent/(folder.name+"_metrics.csv"),rows)
    print(f"相机 {r['camera_name']}，序列号 {r['camera_serial']}")
    print(f"目标 {r['target_fps']:g} fps，验收下限 {r['minimum_fps']:g} fps，彩色 {r['color_width']}×{r['color_height']}，深度 {r['depth_width']}×{r['depth_height']}")
    print(f"RGB 曝光 {r['color_exposure']:g}，增益 {r['color_gain']:g}，白平衡 {r['color_white_balance']:g}")
    print(f"录制 {r['color_seconds']:.2f} 秒，保存 {r['pairs']} 对，MP4 回读 {r['mp4_frames']} 帧")
    print(f"彩色 {r['color_fps']:.2f} fps，缺 {r['color_gaps']} 帧，深度 {r['depth_fps']:.2f} fps，缺 {r['depth_gaps']} 帧")
    for k,label in (("ir1","左目 IR1"),("ir2","右目 IR2")):
        if k+"_frames" in r:
            print(f"{label} 共 {r[k+'_frames']} 帧，{r[k+'_fps']:.2f} fps，缺 {r[k+'_gaps']} 帧，"
                  f"与深度最大时差 {r[k+'_skew_max_ms']:.3f} ms")
    if "ir1_frames" not in r and "ir2_frames" not in r:
        print("此段未录制 IR。")
    if r.get("capture_schema") == CAPTURE_SCHEMA:
        print(f"双目基线 {1000*r['stereo_baseline_m']:.3f} mm，四路视频及两路 IMU 的硬件时间戳均已检查。")
        for k, label in (("gyro", "陀螺仪"), ("accel", "加速度计")):
            print(f"{label} {r[k+'_frames']} 条，实测 {r[k+'_fps']:.2f} Hz，标称 {r[k+'_target_fps']:g} Hz。")
        src = {"frame": "逐帧元数据", "option": "选项回读", "frame+option": "逐帧与选项回读"}
        for k,label in (("color","RGB"),("depth","深度与双目 IR")):
            print(f"{label} 曝光来自{src[r[k+'_exposure_source']]}，增益来自{src[r[k+'_gain_source']]}。")
        print(f"投射器状态来自{src[r['depth_emitter_source']]}。")
    elif r.get("storage_profile")==COMPACT_IR and "capture_metadata_error" not in r:
        print("此段为旧版或仅视频录制，未包含 IMU 和独立的逐帧硬件时钟列。")
    print(f"配对时差 P95 为 {r['skew_p95_ms']:.2f} ms，写入队列峰值 {r['peak_queue_pairs']}/{r['queue_limit_pairs']} 对")
    if r.get("storage_profile")==COMPACT_IR:
        print(f"原始深度有效像素 {r['raw_valid_pct_mean']:.1f}%。精简双目采集未保存原生对齐图，对齐深度可在采集后另行计算。")
    else:
        print(f"原始深度有效像素 {r['raw_valid_pct_mean']:.1f}%，对齐深度中心区域 {r['aligned_center_valid_pct_mean']:.1f}%")
    print("文件与帧率检查通过" if r["passed"] else "检查失败  "+r["errors"])
    if r["raw_valid_pct_mean"]<10 or r["dark_pct_Y_0_10"]>80:
        print("画面质量警告  有效深度过低或画面过暗，请检查距离、遮挡和光照。")
    print("详细报告",target)
    return 0 if r["passed"] else 1


if __name__=="__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"FAILED: {type(exc).__name__}: {exc}",file=sys.stderr)
        sys.exit(2)
