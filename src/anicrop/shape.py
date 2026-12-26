from __future__ import annotations

import copy
import math
import threading
from collections.abc import Sequence
from typing import Any

import cv2
import numpy as np

from anicrop.color import (
    ColorLike,
    ColorRGBA,
    cast_to_dtype,
    convert_image_format,
    normalize_color_rgba,
)
from anicrop.enums import ImageFormat, ShapeKind
from anicrop.gradient import Gradient
from anicrop.image import Image
from anicrop.interfaces.buffer import AbstractImageBuffer
from anicrop.spatial import Point, Region

FillLike = ColorLike | Gradient | None
Point2D = tuple[float, float]
_FULL_RASTER_CACHE_MAX_PIXELS: int = 512 * 512


def _normalize_fill(value: FillLike) -> ColorRGBA | Gradient | None:
    if value is None:
        return None
    if isinstance(value, Gradient):
        return value
    return normalize_color_rgba(value)


def _normalize_optional_color(value: ColorLike | None) -> ColorRGBA | None:
    if value is None:
        return None
    return normalize_color_rgba(value)


def _normalize_points(points: Sequence[Point2D]) -> tuple[Point2D, ...]:
    if len(points) < 3:
        raise ValueError(f"Polygon requires at least 3 points, got {len(points)}.")
    return tuple((float(p[0]), float(p[1])) for p in points)


def _normalize_point2d(point: Point2D, label: str) -> Point2D:
    if len(point) != 2:
        raise ValueError(f"{label} must be a 2-tuple (x, y), got length {len(point)}.")
    return (float(point[0]), float(point[1]))


def _quantize_shape_scale(scale: float) -> float:
    """Quantiza a escala de rasterização vetorial para maximizar reuso de cache."""
    if not math.isfinite(scale) or scale <= 0.0:
        return 1.0
    clamped = max(0.1, min(scale, 8.0))
    return round(round(clamped * 4.0) / 4.0, 2) or 0.25


def _sdf_rect(
    xs: np.ndarray, ys: np.ndarray, w_px: int, h_px: int
) -> np.ndarray:
    hx = w_px * 0.5
    hy = h_px * 0.5
    dx = np.abs(xs - hx) - hx
    dy = np.abs(ys - hy) - hy
    out_d = np.hypot(np.maximum(dx, 0.0), np.maximum(dy, 0.0))
    in_d = np.minimum(np.maximum(dx, dy), 0.0)
    return out_d + in_d


def _sdf_rounded_rect(
    xs: np.ndarray, ys: np.ndarray, w_px: int, h_px: int, radius: float
) -> np.ndarray:
    hx = w_px * 0.5
    hy = h_px * 0.5
    r = max(0.0, min(radius, min(hx, hy)))
    qx = np.abs(xs - hx) - (hx - r)
    qy = np.abs(ys - hy) - (hy - r)
    out_d = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
    in_d = np.minimum(np.maximum(qx, qy), 0.0)
    return out_d + in_d - r


def _sdf_ellipse(
    xs: np.ndarray, ys: np.ndarray, w_px: int, h_px: int
) -> np.ndarray:
    a = max(w_px * 0.5, 1e-6)
    b = max(h_px * 0.5, 1e-6)
    if abs(a - b) < 1e-4:
        return np.hypot(xs - a, ys - b) - a

    px = (xs - a) / a
    py = (ys - b) / b
    k0 = np.hypot(px, py)
    k1 = np.hypot(px / a, py / b)
    return np.where(k1 > 1e-6, k0 * (k0 - 1.0) / np.maximum(k1, 1e-6), -min(a, b))


def _sdf_segment(
    xs: np.ndarray,
    ys: np.ndarray,
    start: Point2D,
    end: Point2D,
) -> np.ndarray:
    x0, y0 = start
    x1, y1 = end
    vx = x1 - x0
    vy = y1 - y0
    denom = vx * vx + vy * vy
    if denom <= 1e-12:
        return np.hypot(xs - x0, ys - y0)
    t = np.clip(((xs - x0) * vx + (ys - y0) * vy) / denom, 0.0, 1.0)
    return np.hypot(xs - (x0 + t * vx), ys - (y0 + t * vy))


def _rasterize_polygon_coverage(
    points: tuple[Point2D, ...],
    w_px: int,
    h_px: int,
    scale: float,
    stroke_width: float,
    need_fill: bool,
    need_stroke: bool,
    roi: tuple[int, int, int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Rasteriza preenchimento (2x AA) e traço (SDF analítico) de polígono/estrela, com suporte a ROI."""
    ss = 2
    rx, ry, rw, rh = (0, 0, w_px, h_px) if roi is None else roi

    if need_fill:
        sw = max(2, rw * ss)
        sh = max(2, rh * ss)
        pts_i = np.array(
            [
                [round(px * scale * ss) - rx * ss, round(py * scale * ss) - ry * ss]
                for px, py in points
            ],
            dtype=np.int32,
        )
        fill_hi = np.zeros((sh, sw), dtype=np.uint8)
        cv2.fillPoly(fill_hi, [pts_i], 255, lineType=cv2.LINE_AA)
        fill_cov = (
            cv2.resize(fill_hi, (rw, rh), interpolation=cv2.INTER_AREA).astype(
                np.float32
            )
            / 255.0
        )
    else:
        fill_cov = np.zeros((rh, rw), dtype=np.float32)

    if need_stroke and stroke_width > 0.0 and len(points) >= 2:
        xs = (np.arange(rx, rx + rw, dtype=np.float32) + 0.5)[None, :]
        ys = (np.arange(ry, ry + rh, dtype=np.float32) + 0.5)[:, None]
        scaled_pts = [(px * scale, py * scale) for px, py in points]
        n_pts = len(scaled_pts)
        min_dist = _sdf_segment(xs, ys, scaled_pts[0], scaled_pts[1])
        for i in range(1, n_pts):
            seg_dist = _sdf_segment(xs, ys, scaled_pts[i], scaled_pts[(i + 1) % n_pts])
            np.minimum(min_dist, seg_dist, out=min_dist)
        eff_sw = stroke_width * scale
        stroke_cov = np.clip(eff_sw * 0.5 + 0.5 - min_dist, 0.0, 1.0)
    else:
        stroke_cov = np.zeros((rh, rw), dtype=np.float32)

    return fill_cov, stroke_cov


def _compose_fill_and_stroke(
    w_px: int,
    h_px: int,
    fill: ColorRGBA | Gradient | None,
    fill_cov: np.ndarray,
    stroke_color: ColorRGBA | None,
    stroke_cov: np.ndarray,
    roi: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """Compõe preenchimento (sólido ou Gradient) e traço em RGBA straight alpha float32 [0, 1]."""
    _, _, rw, rh = (0, 0, w_px, h_px) if roi is None else roi
    if fill is not None:
        if isinstance(fill, Gradient):
            fill_rgb, grad_a = fill.sample_rgba_float(w_px, h_px, roi=roi)
            fill_a = np.clip(fill_cov * grad_a, 0.0, 1.0)
        else:
            fill_rgb = np.array(
                [fill[0] / 255.0, fill[1] / 255.0, fill[2] / 255.0],
                dtype=np.float32,
            ).reshape(1, 1, 3)
            fill_a = np.clip(fill_cov * (fill[3] / 255.0), 0.0, 1.0)
    else:
        fill_rgb = np.zeros((1, 1, 3), dtype=np.float32)
        fill_a = np.zeros((rh, rw), dtype=np.float32)

    if stroke_color is not None:
        st_rgb = np.array(
            [
                stroke_color[0] / 255.0,
                stroke_color[1] / 255.0,
                stroke_color[2] / 255.0,
            ],
            dtype=np.float32,
        ).reshape(1, 1, 3)
        st_a = np.clip(stroke_cov * (stroke_color[3] / 255.0), 0.0, 1.0)
    else:
        st_rgb = np.zeros((1, 1, 3), dtype=np.float32)
        st_a = np.zeros((rh, rw), dtype=np.float32)

    inv_sa = 1.0 - st_a
    out_a = st_a + fill_a * inv_sa
    premul = st_rgb * st_a[..., None] + fill_rgb * (fill_a * inv_sa)[..., None]
    safe_a = np.where(out_a[..., None] > 1e-7, out_a[..., None], 1.0)
    out_rgb = np.where(out_a[..., None] > 1e-7, premul / safe_a, 0.0)
    return np.concatenate([np.clip(out_rgb, 0.0, 1.0), np.clip(out_a, 0.0, 1.0)[..., None]], axis=2)


class EditShape:
    """Modelo vetorial editável de forma geométrica injetável em uma ShapeLayer ou renderizável diretamente."""

    def __init__(
        self,
        kind: ShapeKind,
        width: float,
        height: float,
        *,
        fill: FillLike = (255, 255, 255, 255),
        stroke_color: ColorLike | None = None,
        stroke_width: float = 0.0,
        corner_radius: float = 0.0,
        points: Sequence[Point2D] | None = None,
        star_points: int = 5,
        inner_ratio: float = 0.5,
        line_start: Point2D = (0.0, 0.0),
        line_end: Point2D = (0.0, 0.0),
    ) -> None:
        self._kind: ShapeKind = ShapeKind(kind)
        self.width = width
        self.height = height
        self.fill = fill  # type: ignore[assignment]
        self.stroke_color = stroke_color  # type: ignore[assignment]
        self.stroke_width = stroke_width
        self.corner_radius = corner_radius
        self._points: tuple[Point2D, ...] = (
            _normalize_points(points) if points is not None else ()
        )
        if self._kind in (ShapeKind.POLYGON, ShapeKind.STAR) and len(self._points) < 3:
            raise ValueError(
                f"{self._kind.value} requires at least 3 points, got {len(self._points)}."
            )
        self._star_points = max(3, int(star_points))
        self._inner_ratio = float(np.clip(inner_ratio, 0.05, 0.99))
        self._line_start = _normalize_point2d(line_start, "line_start")
        self._line_end = _normalize_point2d(line_end, "line_end")

    @classmethod
    def rect(
        cls,
        width: float,
        height: float,
        *,
        fill: FillLike = (255, 255, 255, 255),
        stroke_color: ColorLike | None = None,
        stroke_width: float = 0.0,
    ) -> EditShape:
        """Cria um retângulo vetorial com preenchimento sólido, gradiente ou vazado."""
        return cls(
            ShapeKind.RECT,
            width,
            height,
            fill=fill,
            stroke_color=stroke_color,
            stroke_width=stroke_width,
        )

    @classmethod
    def rounded_rect(
        cls,
        width: float,
        height: float,
        corner_radius: float = 12.0,
        *,
        fill: FillLike = (255, 255, 255, 255),
        stroke_color: ColorLike | None = None,
        stroke_width: float = 0.0,
    ) -> EditShape:
        """Cria um retângulo vetorial com cantos arredondados por SDF analítico."""
        return cls(
            ShapeKind.ROUNDED_RECT,
            width,
            height,
            fill=fill,
            stroke_color=stroke_color,
            stroke_width=stroke_width,
            corner_radius=corner_radius,
        )

    @classmethod
    def circle(
        cls,
        radius: float,
        *,
        fill: FillLike = (255, 255, 255, 255),
        stroke_color: ColorLike | None = None,
        stroke_width: float = 0.0,
    ) -> EditShape:
        """Cria um círculo vetorial perfeitamente anti-aliased por SDF analítico."""
        diameter = max(1.0, float(radius) * 2.0)
        return cls(
            ShapeKind.ELLIPSE,
            diameter,
            diameter,
            fill=fill,
            stroke_color=stroke_color,
            stroke_width=stroke_width,
        )

    @classmethod
    def ellipse(
        cls,
        width: float,
        height: float,
        *,
        fill: FillLike = (255, 255, 255, 255),
        stroke_color: ColorLike | None = None,
        stroke_width: float = 0.0,
    ) -> EditShape:
        """Cria uma elipse vetorial anti-aliased por SDF analítico."""
        return cls(
            ShapeKind.ELLIPSE,
            width,
            height,
            fill=fill,
            stroke_color=stroke_color,
            stroke_width=stroke_width,
        )

    @classmethod
    def polygon(
        cls,
        points: Sequence[Point2D],
        *,
        width: float | None = None,
        height: float | None = None,
        fill: FillLike = (255, 255, 255, 255),
        stroke_color: ColorLike | None = None,
        stroke_width: float = 0.0,
    ) -> EditShape:
        """Cria um polígono vetorial fechando a sequência de vértices fornecida."""
        norm_pts = _normalize_points(points)
        sw = max(0.0, float(stroke_width))
        if width is None or height is None:
            pad = math.ceil(sw * 0.5) + 1.0 if sw > 0.0 else 0.0
            min_x = min(p[0] for p in norm_pts)
            min_y = min(p[1] for p in norm_pts)
            max_x = max(p[0] for p in norm_pts)
            max_y = max(p[1] for p in norm_pts)
            shift_x = -min_x + pad if min_x < pad else 0.0
            shift_y = -min_y + pad if min_y < pad else 0.0
            norm_pts = tuple((px + shift_x, py + shift_y) for px, py in norm_pts)
            calc_w = max(1.0, (max_x - min_x) + 2.0 * pad) if min_x < pad else max(1.0, max_x + pad)
            calc_h = max(1.0, (max_y - min_y) + 2.0 * pad) if min_y < pad else max(1.0, max_y + pad)
            resolved_w = calc_w if width is None else width
            resolved_h = calc_h if height is None else height
        else:
            resolved_w = width
            resolved_h = height

        return cls(
            ShapeKind.POLYGON,
            resolved_w,
            resolved_h,
            fill=fill,
            stroke_color=stroke_color,
            stroke_width=sw,
            points=norm_pts,
        )

    @classmethod
    def star(
        cls,
        outer_radius: float,
        inner_radius: float | None = None,
        points: int = 5,
        *,
        fill: FillLike = (255, 255, 255, 255),
        stroke_color: ColorLike | None = None,
        stroke_width: float = 0.0,
    ) -> EditShape:
        """Cria uma estrela vetorial de N pontas centrada em sua bounding box."""
        n = max(3, int(points))
        r_out = max(1.0, float(outer_radius))
        r_in = (
            r_out * 0.48
            if inner_radius is None
            else min(max(0.5, float(inner_radius)), r_out * 0.99)
        )
        sw = max(0.0, float(stroke_width))
        pad = math.ceil(sw * 0.5) + 1.0 if sw > 0.0 else 0.0
        cx = r_out + pad
        cy = r_out + pad
        verts: list[Point2D] = []
        for i in range(n * 2):
            ang = math.radians(-90.0 + i * (180.0 / n))
            r = r_out if (i % 2 == 0) else r_in
            verts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
        size = 2.0 * (r_out + pad)
        return cls(
            ShapeKind.STAR,
            size,
            size,
            fill=fill,
            stroke_color=stroke_color,
            stroke_width=sw,
            points=verts,
            star_points=n,
            inner_ratio=min(0.99, r_in / r_out),
        )

    @classmethod
    def line(
        cls,
        start: Point2D,
        end: Point2D,
        *,
        stroke_color: ColorLike = (255, 255, 255, 255),
        stroke_width: float = 4.0,
        width: float | None = None,
        height: float | None = None,
    ) -> EditShape:
        """Cria um segmento de reta vetorial anti-aliased por SDF."""
        s = _normalize_point2d(start, "start")
        e = _normalize_point2d(end, "end")
        sw = max(0.0, float(stroke_width))
        if width is None or height is None:
            pad = math.ceil(sw * 0.5) + 1.0
            min_x = min(s[0], e[0])
            min_y = min(s[1], e[1])
            max_x = max(s[0], e[0])
            max_y = max(s[1], e[1])
            shift_x = -min_x + pad if min_x < pad else 0.0
            shift_y = -min_y + pad if min_y < pad else 0.0
            s = (s[0] + shift_x, s[1] + shift_y)
            e = (e[0] + shift_x, e[1] + shift_y)
            calc_w = max(1.0, (max_x - min_x) + 2.0 * pad) if min_x < pad else max(1.0, max_x + pad)
            calc_h = max(1.0, (max_y - min_y) + 2.0 * pad) if min_y < pad else max(1.0, max_y + pad)
            resolved_w = calc_w if width is None else width
            resolved_h = calc_h if height is None else height
        else:
            resolved_w = width
            resolved_h = height

        return cls(
            ShapeKind.LINE,
            resolved_w,
            resolved_h,
            fill=None,
            stroke_color=stroke_color,
            stroke_width=sw,
            line_start=s,
            line_end=e,
        )

    @property
    def kind(self) -> ShapeKind:
        return self._kind

    @property
    def width(self) -> float:
        return self._width

    @width.setter
    def width(self, value: float) -> None:
        w = float(value)
        if w <= 0.0:
            raise ValueError(f"Shape width must be positive, got {w}.")
        self._width = w

    @property
    def height(self) -> float:
        return self._height

    @height.setter
    def height(self, value: float) -> None:
        h = float(value)
        if h <= 0.0:
            raise ValueError(f"Shape height must be positive, got {h}.")
        self._height = h

    @property
    def size(self) -> Point:
        return Point(self._width, self._height)

    @property
    def fill(self) -> ColorRGBA | Gradient | None:
        return self._fill

    @fill.setter
    def fill(self, value: FillLike) -> None:
        self._fill = _normalize_fill(value)

    @property
    def stroke_color(self) -> ColorRGBA | None:
        return self._stroke_color

    @stroke_color.setter
    def stroke_color(self, value: ColorLike | None) -> None:
        self._stroke_color = _normalize_optional_color(value)

    @property
    def stroke_width(self) -> float:
        return self._stroke_width

    @stroke_width.setter
    def stroke_width(self, value: float) -> None:
        self._stroke_width = max(0.0, float(value))

    @property
    def corner_radius(self) -> float:
        return self._corner_radius

    @corner_radius.setter
    def corner_radius(self, value: float) -> None:
        self._corner_radius = max(0.0, float(value))

    @property
    def points(self) -> tuple[Point2D, ...]:
        return self._points

    @points.setter
    def points(self, value: Sequence[Point2D]) -> None:
        self._points = _normalize_points(value)

    @property
    def line_start(self) -> Point2D:
        return self._line_start

    @line_start.setter
    def line_start(self, value: Point2D) -> None:
        self._line_start = _normalize_point2d(value, "line_start")

    @property
    def line_end(self) -> Point2D:
        return self._line_end

    @line_end.setter
    def line_end(self, value: Point2D) -> None:
        self._line_end = _normalize_point2d(value, "line_end")

    def cache_state(self) -> dict[str, Any]:
        """Retorna estado observável completo para invalidação automática no LayerCache."""
        fill_state: Any = (
            self._fill.cache_state()
            if isinstance(self._fill, Gradient)
            else self._fill
        )
        return {
            "kind": self._kind,
            "width": self._width,
            "height": self._height,
            "fill": fill_state,
            "stroke_color": self._stroke_color,
            "stroke_width": self._stroke_width,
            "corner_radius": self._corner_radius,
            "points": self._points,
            "line_start": self._line_start,
            "line_end": self._line_end,
        }

    def __copy__(self) -> EditShape:
        copied_fill: FillLike = (
            copy.copy(self._fill)
            if isinstance(self._fill, Gradient)
            else self._fill
        )
        return EditShape(
            kind=self._kind,
            width=self._width,
            height=self._height,
            fill=copied_fill,
            stroke_color=self._stroke_color,
            stroke_width=self._stroke_width,
            corner_radius=self._corner_radius,
            points=self._points if self._points else None,
            star_points=self._star_points,
            inner_ratio=self._inner_ratio,
            line_start=self._line_start,
            line_end=self._line_end,
        )

    def __repr__(self) -> str:
        return (
            f"EditShape(kind={self._kind.value!r}, size=({self._width}, {self._height}), "
            f"fill={self._fill!r}, stroke_width={self._stroke_width})"
        )

    def _render_roi_array(
        self,
        scale: float,
        format: ImageFormat,
        dtype: np.dtype,
        rx: int,
        ry: int,
        rw: int,
        rh: int,
    ) -> np.ndarray:
        """Rasteriza apenas o recorte inteiro (rx, ry, rw, rh) da forma escalada como ndarray."""
        s = float(scale) if (math.isfinite(scale) and scale > 0.0) else 1.0
        w_px = max(1, int(round(self._width * s)))
        h_px = max(1, int(round(self._height * s)))
        roi_tuple = (rx, ry, rw, rh)

        need_fill = self._fill is not None
        need_stroke = self._stroke_color is not None and self._stroke_width > 0.0

        if self._kind in (ShapeKind.POLYGON, ShapeKind.STAR):
            fill_cov, stroke_cov = _rasterize_polygon_coverage(
                self._points,
                w_px,
                h_px,
                s,
                self._stroke_width,
                need_fill=need_fill,
                need_stroke=need_stroke,
                roi=roi_tuple,
            )
        else:
            xs = (np.arange(rx, rx + rw, dtype=np.float32) + 0.5)[None, :]
            ys = (np.arange(ry, ry + rh, dtype=np.float32) + 0.5)[:, None]
            eff_sw = self._stroke_width * s

            if self._kind == ShapeKind.LINE:
                fill_cov = np.zeros((rh, rw), dtype=np.float32)
                if need_stroke:
                    start_s = (self._line_start[0] * s, self._line_start[1] * s)
                    end_s = (self._line_end[0] * s, self._line_end[1] * s)
                    dist = _sdf_segment(xs, ys, start_s, end_s)
                    stroke_cov = np.clip(eff_sw * 0.5 + 0.5 - dist, 0.0, 1.0)
                else:
                    stroke_cov = np.zeros((rh, rw), dtype=np.float32)
            else:
                if self._kind == ShapeKind.RECT:
                    sdf = _sdf_rect(xs, ys, w_px, h_px)
                elif self._kind == ShapeKind.ROUNDED_RECT:
                    sdf = _sdf_rounded_rect(xs, ys, w_px, h_px, self._corner_radius * s)
                else:
                    sdf = _sdf_ellipse(xs, ys, w_px, h_px)

                fill_cov = (
                    np.clip(0.5 - sdf, 0.0, 1.0)
                    if need_fill
                    else np.zeros((rh, rw), dtype=np.float32)
                )
                if need_stroke:
                    stroke_cov = (
                        np.clip(0.5 - sdf, 0.0, 1.0)
                        * np.clip(eff_sw + 0.5 + sdf, 0.0, 1.0)
                    )
                else:
                    stroke_cov = np.zeros((rh, rw), dtype=np.float32)

        rgba_f = _compose_fill_and_stroke(
            w_px,
            h_px,
            self._fill,
            fill_cov,
            self._stroke_color,
            stroke_cov,
            roi=roi_tuple,
        )

        if np.issubdtype(dtype, np.floating):
            arr = cast_to_dtype(rgba_f, dtype)
        elif dtype == np.uint16:
            arr = cast_to_dtype(rgba_f * 65535.0, dtype)
        else:
            arr = cast_to_dtype(rgba_f * 255.0, dtype)

        if format != ImageFormat.RGBA:
            return convert_image_format(arr, ImageFormat.RGBA, format)
        return arr

    def render(
        self,
        scale: float = 1.0,
        format: ImageFormat = ImageFormat.RGBA,
        dtype: Any = np.uint8,
        roi: Region | None = None,
    ) -> Image:
        """Rasteriza a forma vetorial na escala solicitada (ou apenas o ROI informado) com anti-aliasing."""
        s = float(scale) if (math.isfinite(scale) and scale > 0.0) else 1.0
        w_px = max(1, int(round(self._width * s)))
        h_px = max(1, int(round(self._height * s)))
        dt = np.dtype(dtype)

        if roi is None:
            rx, ry, rw, rh = 0, 0, w_px, h_px
        else:
            full_bounds = Region.from_size(w_px, h_px)
            clamped = (full_bounds & roi.round_out()).to_int()
            rx, ry = clamped.top_left
            rw, rh = clamped.size

        arr = self._render_roi_array(s, format, dt, rx, ry, rw, rh)
        return Image(arr, format)


def _resolve_axis_slice(
    idx: int | np.integer | slice, dim: int
) -> tuple[int, int, int, bool]:
    """Resolve um índice ou slice 1D retornando (low, high, step, is_scalar)."""
    if isinstance(idx, (int, np.integer)):
        pos = int(idx)
        if pos < 0:
            pos += dim
        if pos < 0 or pos >= dim:
            raise IndexError(f"index {idx} is out of bounds for axis with size {dim}")
        return pos, pos + 1, 1, True

    start, stop, step = idx.indices(dim)
    if step > 0:
        if start >= stop:
            return 0, 0, step, False
        count = (stop - start - 1) // step + 1
        high = start + (count - 1) * step + 1
        return start, high, step, False

    if start <= stop:
        return 0, 0, step, False
    count = (start - stop - 1) // (-step) + 1
    low = start + (count - 1) * step
    return low, start + 1, step, False


class ShapeBuffer(AbstractImageBuffer):
    """Lazy procedural image buffer that rasterizes only the requested ROI of an EditShape."""

    def __init__(
        self,
        edit_shape: EditShape,
        scale: float = 1.0,
        image_format: ImageFormat = ImageFormat.RGBA,
        dtype: Any = np.uint8,
        full_cache_max_pixels: int = _FULL_RASTER_CACHE_MAX_PIXELS,
    ) -> None:
        self._edit_shape = copy.copy(edit_shape)
        self._scale = float(scale) if (math.isfinite(scale) and scale > 0.0) else 1.0
        self._format = image_format
        self._dtype = np.dtype(dtype)
        self._width = max(1, int(round(self._edit_shape.width * self._scale)))
        self._height = max(1, int(round(self._edit_shape.height * self._scale)))
        self._channels = image_format.channels
        self._full_cache_max_pixels = int(full_cache_max_pixels)
        self._full_cache: np.ndarray | None = None
        self._lock = threading.Lock()

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self._height, self._width, self._channels)

    @property
    def dtype(self) -> np.dtype:
        return self._dtype

    @property
    def ndim(self) -> int:
        return 3

    def __array__(self, dtype: Any = None) -> np.ndarray:
        return np.asarray(self[...], dtype=dtype)

    def _get_or_build_full(self) -> np.ndarray:
        with self._lock:
            cached = self._full_cache
        if cached is not None:
            return cached

        arr = self._edit_shape._render_roi_array(
            self._scale, self._format, self._dtype, 0, 0, self._width, self._height
        )
        with self._lock:
            self._full_cache = arr
        return arr

    def _normalize_indices(self, key: Any) -> tuple[Any, Any, Any]:
        if key is Ellipsis:
            return slice(None), slice(None), slice(None)

        if not isinstance(key, tuple):
            return key, slice(None), slice(None)

        parts = list(key)
        if Ellipsis in parts:
            ell_idx = parts.index(Ellipsis)
            missing = max(0, 3 - (len(parts) - 1))
            parts[ell_idx:ell_idx + 1] = [slice(None)] * missing

        while len(parts) < 3:
            parts.append(slice(None))

        if len(parts) > 3:
            raise IndexError(f"too many indices for array: array is 3-dimensional, but {len(parts)} were indexed")

        return parts[0], parts[1], parts[2]

    def __getitem__(self, key: Any) -> np.ndarray:
        if self._width * self._height <= self._full_cache_max_pixels:
            return self._get_or_build_full()[key]

        key_y, key_x, key_c = self._normalize_indices(key)
        if not isinstance(key_y, (int, np.integer, slice)) or not isinstance(
            key_x, (int, np.integer, slice)
        ):
            return self._edit_shape._render_roi_array(
                self._scale, self._format, self._dtype, 0, 0, self._width, self._height
            )[key]

        y0, y1, sy, y_scalar = _resolve_axis_slice(key_y, self._height)
        x0, x1, sx, x_scalar = _resolve_axis_slice(key_x, self._width)

        if y0 >= y1 or x0 >= x1:
            empty_h = 0 if y0 >= y1 else (
                (y1 - y0 - 1) // abs(sy) + 1 if not y_scalar else 1
            )
            empty_w = 0 if x0 >= x1 else (
                (x1 - x0 - 1) // abs(sx) + 1 if not x_scalar else 1
            )
            empty = np.empty((empty_h, empty_w, self._channels), dtype=self._dtype)
            res = empty[0 if y_scalar else slice(None), 0 if x_scalar else slice(None), key_c]
            return res

        arr = self._edit_shape._render_roi_array(
            self._scale, self._format, self._dtype, x0, y0, x1 - x0, y1 - y0
        )
        y_sel: Any = 0 if y_scalar else (slice(None, None, sy) if sy != 1 else slice(None))
        x_sel: Any = 0 if x_scalar else (slice(None, None, sx) if sx != 1 else slice(None))
        return arr[y_sel, x_sel, key_c]

    def get_lod(
        self, level: int, threshold_pixels: int | None = None
    ) -> ShapeBuffer:
        """Returns a new lazy ShapeBuffer scaled down by 1 / 2^level without allocating pixels."""
        if level <= 0:
            return self
        return ShapeBuffer(
            self._edit_shape,
            scale=self._scale / (2.0**level),
            image_format=self._format,
            dtype=self._dtype,
            full_cache_max_pixels=self._full_cache_max_pixels,
        )

    def close(self) -> None:
        with self._lock:
            self._full_cache = None
