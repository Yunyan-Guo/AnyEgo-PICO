"""Convert native-resolution, left-minus-right disparity to metric camera Z.

The recorded Y8 images must already be rectified. Depth in the RGB image
is *RGB-camera* Z, not the left-camera Z copied to a different pixel.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class _Camera:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    model: str
    coeffs: np.ndarray


def _camera(d, name):
    w, h = d["width"], d["height"]
    fx, fy, cx, cy = (float(d[k]) for k in ("fx", "fy", "cx", "cy"))
    coeffs = np.asarray(d["distortion_coefficients"], dtype=np.float64)
    if (type(w) is not int or type(h) is not int or w <= 0 or h <= 0
            or not np.isfinite([fx, fy, cx, cy]).all() or min(fx, fy) <= 0
            or not (0 <= cx < w and 0 <= cy < h)
            or coeffs.shape != (5,) or not np.isfinite(coeffs).all()):
        raise ValueError(f"{name} 内参无效，请使用该段录制的原始标定。")
    model = str(d["distortion_model"]).removeprefix("distortion.")
    if model not in ("none", "brown_conrady", "modified_brown_conrady", "inverse_brown_conrady"):
        raise ValueError(f"{name} 的畸变类型 {model} 不受支持。")
    if (name != "RGB" or model == "none") and np.any(np.abs(coeffs) > 1e-8):
        raise ValueError(f"{name} 的畸变系数不为零，不能视为已去畸变的图像。")
    return _Camera(w, h, fx, fy, cx, cy, model, coeffs)


def _pose(d):
    # pyrealsense2 stores its flat rotation in column-major order.
    r = np.asarray(d["rotation_column_major"], dtype=np.float64)
    t = np.asarray(d["translation_m"], dtype=np.float64)
    if r.shape != (9,) or t.shape != (3,) or not np.isfinite(r).all() or not np.isfinite(t).all():
        raise ValueError("外参必须包含 9 个旋转元素和 3 个以米为单位的平移元素。")
    r = r.reshape((3, 3), order="F")
    if not np.allclose(r.T @ r, np.eye(3), atol=1e-5) or np.linalg.det(r) <= 0:
        raise ValueError("相机旋转矩阵无效。")
    return r, t


def _ir_to_color(cal):
    if "ir_to_color" in cal:
        return _pose(cal["ir_to_color"]["1"])
    # Older calibrations may only provide IR1 -> depth -> color.
    r1, t1 = _pose(cal["ir_to_depth"]["1"])
    r2, t2 = _pose(cal["depth_to_color"])
    return r2 @ r1, r2 @ t1 + t2


def _project(x, y, camera):
    """Follow librealsense rs2_project_point_to_pixel, including its inverse Brown branch."""
    if camera.model != "none" and np.any(camera.coeffs):
        k1, k2, p1, p2, k3 = camera.coeffs.astype(np.float32)
        radius2 = x*x + y*y
        radial = 1 + radius2 * (k1 + radius2 * (k2 + radius2 * k3))
        u, v = x * radial, y * radial
        if camera.model in ("modified_brown_conrady", "inverse_brown_conrady"):
            x, y = u, v
        xy2 = 2*x*y
        x, y = (u + p1*xy2 + p2*(radius2 + 2*x*x),
                v + p2*xy2 + p1*(radius2 + 2*y*y))
    return camera.fx*x + camera.cx, camera.fy*y + camera.cy


class Geometry:
    """Immutable camera setup shared by all frames of a D455 recording."""
    def __init__(self, cal: dict):
        if not isinstance(cal, dict) or cal.get("ir_streams") != [1, 2] or cal.get("ir_format") != "Y8":
            raise ValueError("需要同步录制的左右目 Y8 图像和双目标定，无法使用仅有 RGB-D 的录像。")
        try:
            left = _camera(cal["ir_intrinsics"]["1"], "IR1")
            right = _camera(cal["ir_intrinsics"]["2"], "IR2")
            self._rgb = _camera(cal["color_intrinsics"], "RGB")
            stereo_r, stereo_t = _pose(cal["ir1_to_ir2"])
            r, t = _ir_to_color(cal)
        except (KeyError, TypeError, IndexError) as exc:
            raise ValueError(f"缺少或无法读取相机标定字段 {exc}，请保留本段原始 calibration.json。") from exc
        if ((left.width, left.height) != (right.width, right.height)
                or not np.allclose([left.fx, left.fy, left.cy], [right.fx, right.fy, right.cy],
                                   rtol=1e-6, atol=1e-4)
                or not np.allclose(stereo_r, np.eye(3), atol=1e-5, rtol=0)
                or not np.allclose(stereo_t[1:], 0, atol=1e-5, rtol=0)):
            raise ValueError("左右目内外参不符合水平极线校正条件，必须先做双目校正。")
        if stereo_t[0] >= 0:
            raise ValueError("IR1 到 IR2 的水平平移必须为负，请检查基线与左右目顺序。")
        self.width, self.height = left.width, left.height
        self.fx, self.fy, self.cx, self.cy = left.fx, left.fy, left.cx, left.cy
        self.baseline_m = -float(stereo_t[0])
        self.cx_offset = left.cx - right.cx
        self.color_width, self.color_height = self._rgb.width, self._rgb.height
        self._columns = np.arange(self.width, dtype=np.float32)[None, :]
        # Transform a ray at unit Z once. Each frame only scales rays and adds t.
        x = (self._columns - self.cx) / self.fx
        y = (np.arange(self.height, dtype=np.float32)[:, None] - self.cy) / self.fy
        self._rays = tuple((a*x + b*y + c).ravel() for a, b, c in r.astype(np.float32))
        self._offset_mm = (1000 * t).astype(np.float32)

    def to_depth_mm(self, disp_float32):
        """Input is x_left - x_right in pixels on the original, unpadded IR grid."""
        d = np.asarray(disp_float32)
        if d.shape != (self.height, self.width) or not np.issubdtype(d.dtype, np.floating):
            raise ValueError(f"视差必须是 {self.width}×{self.height} 的单通道浮点像素值。")
        # x_right = x_left - d. Exclude invisible pixels and do not clip them to the border.
        corrected = d - self.cx_offset
        valid = np.isfinite(d) & (d > 0) & (d <= self._columns) & (corrected > 0)
        mm = np.zeros_like(d, dtype=np.float32)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            np.divide(1000 * self.fx * self.baseline_m, corrected, where=valid, out=mm)
        mm[~np.isfinite(mm) | (mm > 65535)] = 0
        return np.rint(mm).astype(np.uint16)

    def align_to_rgb_mm(self, depth_mm):
        """Scatter nearest-pixel samples and retain the closest positive RGB Z per pixel."""
        depth = np.asarray(depth_mm)
        if depth.shape != (self.height, self.width) or depth.dtype != np.uint16:
            raise ValueError(f"左目深度必须是 {self.width}×{self.height} 的 uint16 毫米图。")
        src = np.flatnonzero(depth)
        values = depth.ravel()[src].astype(np.float32)
        x, y, z = (r[src]*values + t for r, t in zip(self._rays, self._offset_mm))
        ok = (z > .5) & (z <= 65535)
        z = z[ok]
        with np.errstate(over="ignore", invalid="ignore"):
            u, v = _project(x[ok]/z, y[ok]/z, self._rgb)
        w, h = self.color_width, self.color_height
        mask = (u >= -.5) & (v >= -.5) & (u < w-.5) & (v < h-.5)
        col = np.floor(u[mask]+.5).astype(np.intp)
        row = np.floor(v[mask]+.5).astype(np.intp)
        buffer = np.full((h, w), np.inf, dtype=np.float32)
        np.minimum.at(buffer, (row, col), z[mask])
        buffer[~np.isfinite(buffer)] = 0
        return np.rint(buffer).astype(np.uint16)
