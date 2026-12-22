from __future__ import annotations

import math
import struct
from collections import OrderedDict
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NamedTuple

import cv2
import numpy as np

from anicrop.blend import BLEND_MODE, harmonize_rendered_image
from anicrop.color import cast_to_dtype, dtype_max_value, normalize_color_rgba
from anicrop.enums import BlendMode, ImageFormat
from anicrop.image import Image
from anicrop.selection import Selection
from anicrop.spatial import Point, Region
from anicrop.transform import calculate_new_rect, mat_rotation, mat_translation


class StrokePoint(NamedTuple):
    """Ponto de trajetória de pincel com posição (x, y) e pressão normalizada [0..1]."""

    x: float
    y: float
    pressure: float = 1.0


PointLike = StrokePoint | Point | tuple[float, float] | tuple[float, float, float]


def _coerce_stroke_point(pt: PointLike) -> StrokePoint:
    """Normaliza StrokePoint, Point, (x, y) ou (x, y, pressure) em StrokePoint."""
    if isinstance(pt, StrokePoint):
        return StrokePoint(
            float(pt.x), float(pt.y), max(0.0, min(1.0, float(pt.pressure)))
        )
    if len(pt) == 2:
        return StrokePoint(float(pt[0]), float(pt[1]), 1.0)
    if len(pt) == 3:
        return StrokePoint(
            float(pt[0]), float(pt[1]), max(0.0, min(1.0, float(pt[2])))
        )
    raise ValueError(f"Expected 2D or 3D stroke point, got length {len(pt)}.")


def _extract_tip_alpha(tip: Image) -> np.ndarray:
    """Extrai o perfil alfa 2D em float32 [0..1] de uma imagem usada como ponta de pincel."""
    arr = tip[...]
    max_val = dtype_max_value(arr.dtype)
    if tip.format == ImageFormat.GRAY:
        raw = arr[..., 0] if arr.ndim == 3 else arr
    elif tip.has_alpha:
        raw = arr[..., -1]
    else:
        raise ValueError(
            f"Custom brush tip must be GRAY or have an alpha channel, got {tip.format}."
        )
    return np.clip(raw.astype(np.float32) / max_val, 0.0, 1.0)


def _rotate_stamp_f32(stamp: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotaciona um carimbo float32 [0..1] preservando o bounding box completo."""
    h, w = stamp.shape[:2]
    m_rot = (
        mat_translation(w * 0.5, h * 0.5)
        @ mat_rotation(angle_deg)
        @ mat_translation(-w * 0.5, -h * 0.5)
    )
    min_x, min_y, bw, bh = calculate_new_rect(m_rot, (float(w), float(h)))
    out_w = max(1, int(math.ceil(bw)))
    out_h = max(1, int(math.ceil(bh)))
    m_affine = m_rot[:2, :].copy()
    m_affine[0, 2] -= min_x
    m_affine[1, 2] -= min_y
    warped = cv2.warpAffine(
        stamp,
        m_affine,
        (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0.0,),
    )
    return np.clip(warped, 0.0, 1.0).astype(np.float32)


def _intersect_int_rects(
    a: tuple[int, int, int, int], b: tuple[int, int, int, int]
) -> tuple[int, int, int, int] | None:
    """Interseção de dois retângulos inteiros (x0, y0, x1, y1), ou None se vazios."""
    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])
    x1 = min(a[2], b[2])
    y1 = min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


class Brush:
    """Configuração pura de pincel com dinâmicas (roundness, angle, scatter, jitter) e ponta customizada."""

    _MAX_STAMP_CACHE = 64

    def __init__(
        self,
        *,
        radius: float = 10.0,
        color: tuple[int, int, int] | tuple[int, int, int, int] = (255, 255, 255, 255),
        hardness: float = 1.0,
        opacity: float = 1.0,
        flow: float = 1.0,
        spacing: float = 0.25,
        roundness: float = 1.0,
        angle: float = 0.0,
        follow_direction: bool = False,
        scatter: float = 0.0,
        size_jitter: float = 0.0,
        angle_jitter: float = 0.0,
        opacity_jitter: float = 0.0,
        pressure_size: bool = True,
        pressure_opacity: bool = False,
        seed: int | None = None,
        tip: Image | None = None,
        name: str = "Brush",
    ) -> None:
        if radius <= 0.0:
            raise ValueError(f"Brush radius must be positive, got {radius}.")
        if not (0.0 <= hardness <= 1.0):
            raise ValueError(f"Brush hardness must be in [0.0, 1.0], got {hardness}.")
        if not (0.0 <= opacity <= 1.0):
            raise ValueError(f"Brush opacity must be in [0.0, 1.0], got {opacity}.")
        if not (0.0 < flow <= 1.0):
            raise ValueError(f"Brush flow must be in (0.0, 1.0], got {flow}.")
        if spacing <= 0.0:
            raise ValueError(f"Brush spacing must be positive, got {spacing}.")
        if not (0.0 < roundness <= 1.0):
            raise ValueError(f"Brush roundness must be in (0.0, 1.0], got {roundness}.")
        if scatter < 0.0:
            raise ValueError(f"Brush scatter must be non-negative, got {scatter}.")
        if not (0.0 <= size_jitter <= 1.0):
            raise ValueError(
                f"Brush size_jitter must be in [0.0, 1.0], got {size_jitter}."
            )
        if not (0.0 <= angle_jitter <= 180.0):
            raise ValueError(
                f"Brush angle_jitter must be in [0.0, 180.0], got {angle_jitter}."
            )
        if not (0.0 <= opacity_jitter <= 1.0):
            raise ValueError(
                f"Brush opacity_jitter must be in [0.0, 1.0], got {opacity_jitter}."
            )

        self._radius: float = float(radius)
        self._color: tuple[int, int, int, int] = normalize_color_rgba(color)
        self._hardness: float = float(hardness)
        self._opacity: float = float(opacity)
        self._flow: float = float(flow)
        self._spacing: float = float(spacing)
        self._roundness: float = float(roundness)
        self._angle: float = float(angle)
        self._follow_direction: bool = bool(follow_direction)
        self._scatter: float = float(scatter)
        self._size_jitter: float = float(size_jitter)
        self._angle_jitter: float = float(angle_jitter)
        self._opacity_jitter: float = float(opacity_jitter)
        self._pressure_size: bool = bool(pressure_size)
        self._pressure_opacity: bool = bool(pressure_opacity)
        self._seed: int | None = seed
        self._name: str = str(name)
        self._tip_alpha: np.ndarray | None = (
            _extract_tip_alpha(tip) if tip is not None else None
        )
        self._tip_bytes: bytes | None = (
            self._tip_alpha.tobytes() if self._tip_alpha is not None else None
        )
        self._stamp_cache: OrderedDict[tuple[float, float, float, float], np.ndarray] = (
            OrderedDict()
        )

    @property
    def name(self) -> str:
        return self._name

    @property
    def radius(self) -> float:
        return self._radius

    @property
    def color(self) -> tuple[int, int, int, int]:
        return self._color

    @property
    def hardness(self) -> float:
        return self._hardness

    @property
    def opacity(self) -> float:
        return self._opacity

    @property
    def flow(self) -> float:
        return self._flow

    @property
    def spacing(self) -> float:
        return self._spacing

    @property
    def roundness(self) -> float:
        return self._roundness

    @property
    def angle(self) -> float:
        return self._angle

    @property
    def follow_direction(self) -> bool:
        return self._follow_direction

    @property
    def scatter(self) -> float:
        return self._scatter

    @property
    def size_jitter(self) -> float:
        return self._size_jitter

    @property
    def angle_jitter(self) -> float:
        return self._angle_jitter

    @property
    def opacity_jitter(self) -> float:
        return self._opacity_jitter

    @property
    def pressure_size(self) -> bool:
        return self._pressure_size

    @property
    def pressure_opacity(self) -> bool:
        return self._pressure_opacity

    @property
    def seed(self) -> int | None:
        return self._seed

    @property
    def has_custom_tip(self) -> bool:
        return self._tip_alpha is not None

    # ------------------------------------------------------------------
    # Importação / Serialização (GIMP .gbr e dict/JSON)
    # ------------------------------------------------------------------

    @classmethod
    def from_gbr(
        cls,
        path: str | Path,
        *,
        color: tuple[int, int, int] | tuple[int, int, int, int] = (255, 255, 255, 255),
        opacity: float = 1.0,
        flow: float = 1.0,
        radius: float | None = None,
        spacing: float | None = None,
        **kwargs: Any,
    ) -> Brush:
        """Importa um pincel no formato GIMP Brush v2 (.gbr) sem dependências externas."""
        raw = Path(path).read_bytes()
        if len(raw) < 28:
            raise ValueError("Invalid .gbr file: truncated header.")

        header_size, version, width, height, bpp, magic, spacing_pct = struct.unpack(
            ">5I4sI", raw[:28]
        )
        if version != 2 or magic != b"GIMP":
            raise ValueError(
                f"Unsupported .gbr brush format (version={version}, magic={magic!r})."
            )
        if bpp not in (1, 4):
            raise ValueError(f"Unsupported .gbr bytes_per_pixel={bpp} (expected 1 or 4).")
        if width == 0 or height == 0 or header_size < 28 or header_size > len(raw):
            raise ValueError("Invalid .gbr dimensions or header_size.")

        name_bytes = raw[28:header_size].split(b"\x00", 1)[0]
        brush_name = name_bytes.decode("utf-8", errors="replace") or Path(path).stem

        pixel_bytes = raw[header_size:]
        expected_len = width * height * bpp
        if len(pixel_bytes) < expected_len:
            raise ValueError(
                f"Invalid .gbr pixel payload: expected {expected_len} bytes, got {len(pixel_bytes)}."
            )

        buf = np.frombuffer(pixel_bytes[:expected_len], dtype=np.uint8)
        if bpp == 1:
            tip_img = Image(buf.reshape((height, width)).copy(), ImageFormat.GRAY)
        else:
            tip_img = Image(buf.reshape((height, width, 4)).copy(), ImageFormat.RGBA)

        resolved_radius = (
            max(0.5, max(width, height) * 0.5) if radius is None else float(radius)
        )
        resolved_spacing = (
            max(0.01, float(spacing_pct) / 100.0) if spacing is None else float(spacing)
        )
        return cls(
            radius=resolved_radius,
            color=color,
            opacity=opacity,
            flow=flow,
            spacing=resolved_spacing,
            tip=tip_img,
            name=brush_name,
            **kwargs,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serializa os parâmetros do pincel em dicionário compatível com JSON."""
        return {
            "name": self._name,
            "radius": self._radius,
            "color": list(self._color),
            "hardness": self._hardness,
            "opacity": self._opacity,
            "flow": self._flow,
            "spacing": self._spacing,
            "roundness": self._roundness,
            "angle": self._angle,
            "follow_direction": self._follow_direction,
            "scatter": self._scatter,
            "size_jitter": self._size_jitter,
            "angle_jitter": self._angle_jitter,
            "opacity_jitter": self._opacity_jitter,
            "pressure_size": self._pressure_size,
            "pressure_opacity": self._pressure_opacity,
            "seed": self._seed,
            "has_tip": self._tip_alpha is not None,
        }

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        *,
        tip: Image | None = None,
    ) -> Brush:
        """Reconstrói um Brush a partir de um dicionário/JSON de preset."""
        if bool(data.get("has_tip", False)) and tip is None:
            raise ValueError(
                "Brush preset requires a custom 'tip' image (has_tip=True)."
            )
        color_raw = data.get("color", (255, 255, 255, 255))
        color_tuple = tuple(int(c) for c in color_raw)
        return cls(
            name=str(data.get("name", "Brush")),
            radius=float(data.get("radius", 10.0)),
            color=color_tuple,  # type: ignore[arg-type]
            hardness=float(data.get("hardness", 1.0)),
            opacity=float(data.get("opacity", 1.0)),
            flow=float(data.get("flow", 1.0)),
            spacing=float(data.get("spacing", 0.25)),
            roundness=float(data.get("roundness", 1.0)),
            angle=float(data.get("angle", 0.0)),
            follow_direction=bool(data.get("follow_direction", False)),
            scatter=float(data.get("scatter", 0.0)),
            size_jitter=float(data.get("size_jitter", 0.0)),
            angle_jitter=float(data.get("angle_jitter", 0.0)),
            opacity_jitter=float(data.get("opacity_jitter", 0.0)),
            pressure_size=bool(data.get("pressure_size", True)),
            pressure_opacity=bool(data.get("pressure_opacity", False)),
            seed=data.get("seed"),
            tip=tip,
        )

    # ------------------------------------------------------------------
    # Geração de Carimbos e Operações de Pintura
    # ------------------------------------------------------------------

    def make_stamp(
        self,
        radius: float | None = None,
        angle: float | None = None,
    ) -> np.ndarray:
        """Gera ou recupera do cache o carimbo float32 [0..1] para o raio e ângulo informados."""
        r = self._radius if radius is None else max(0.5, float(radius))
        r_key = round(r * 4.0) / 4.0
        eff_angle = self._angle if angle is None else float(angle)
        is_symmetric_circle = (
            self._tip_alpha is None and self._roundness >= 1.0 - 1e-6
        )
        angle_key = 0.0 if is_symmetric_circle else round(eff_angle % 360.0)
        key = (r_key, angle_key, self._roundness, self._hardness)

        cached = self._stamp_cache.get(key)
        if cached is not None:
            self._stamp_cache.move_to_end(key)
            return cached

        if self._tip_alpha is not None:
            th, tw = self._tip_alpha.shape
            max_dim = max(tw, th)
            target_scale = (2.0 * r_key) / max(1, max_dim)
            out_w = max(1, int(round(tw * target_scale)))
            out_h = max(1, int(round(th * target_scale * self._roundness)))
            interp = cv2.INTER_AREA if target_scale < 1.0 else cv2.INTER_LINEAR
            stamp = cv2.resize(
                self._tip_alpha, (out_w, out_h), interpolation=interp
            ).astype(np.float32)
            stamp = np.clip(stamp, 0.0, 1.0)
            if angle_key != 0.0:
                stamp = _rotate_stamp_f32(stamp, angle_key)
        else:
            d = 2 * max(1, math.ceil(r_key)) + 3
            c = d * 0.5
            yy, xx = np.mgrid[0:d, 0:d].astype(np.float32)
            dx = xx + 0.5 - c
            dy = yy + 0.5 - c

            if angle_key != 0.0:
                rad = math.radians(angle_key)
                ca = float(math.cos(rad))
                sa = float(math.sin(rad))
                u = dx * ca + dy * sa
                v = (-dx * sa + dy * ca) / self._roundness
            else:
                u = dx
                v = dy / self._roundness

            dist = np.sqrt(u * u + v * v) / r_key

            if self._hardness >= 1.0 - 1e-6:
                edge = 1.0 / max(1.0, r_key * self._roundness)
                stamp = np.clip((1.0 + edge * 0.5 - dist) / edge, 0.0, 1.0)
            else:
                h = self._hardness
                t = np.clip((dist - h) / max(1e-6, 1.0 - h), 0.0, 1.0)
                stamp = 1.0 - (3.0 * t * t - 2.0 * t * t * t)
                stamp = np.where(dist <= h, 1.0, stamp).astype(np.float32)

        stamp.setflags(write=False)
        self._stamp_cache[key] = stamp
        if len(self._stamp_cache) > self._MAX_STAMP_CACHE:
            self._stamp_cache.popitem(last=False)
        return stamp

    def begin_stroke(
        self,
        point: PointLike,
        *,
        clip_region: Region | None = None,
        selection: Selection | None = None,
    ) -> BrushStroke:
        """Cria e inicia uma sessão incremental BrushStroke já posicionada em point."""
        stroke = BrushStroke(self, clip_region=clip_region, selection=selection)
        stroke.begin(point)
        return stroke

    def render_stroke(
        self,
        points: Sequence[PointLike],
        *,
        clip_region: Region | None = None,
        selection: Selection | None = None,
        format: ImageFormat = ImageFormat.RGBA,
        dtype: Any = np.uint8,
    ) -> tuple[Image, Region] | None:
        """Rasteriza um traço completo em lote retornando (Image, Region) compacto ou None."""
        if not points:
            return None
        stroke = BrushStroke(self, clip_region=clip_region, selection=selection)
        stroke.begin(points[0])
        for pt in points[1:]:
            stroke.move(pt)
        return stroke.end(format=format, dtype=dtype)

    def stamp(
        self,
        center: PointLike,
        *,
        clip_region: Region | None = None,
        selection: Selection | None = None,
        format: ImageFormat = ImageFormat.RGBA,
        dtype: Any = np.uint8,
    ) -> tuple[Image, Region] | None:
        """Aplica um único carimbo do pincel na coordenada informada."""
        return self.render_stroke(
            [center],
            clip_region=clip_region,
            selection=selection,
            format=format,
            dtype=dtype,
        )

    def paint_into(
        self,
        image: Image,
        points: Sequence[PointLike],
        *,
        image_region: Region | None = None,
        selection: Selection | None = None,
        blend_mode: BlendMode = BlendMode.NORMAL,
        in_place: bool = False,
    ) -> Image:
        """Pinta um traço diretamente sobre uma Image (RGBA/RGB/GRAY/Mask), com clipping automático."""
        target = image if in_place else image.crop()
        if not points:
            return target

        img_reg = (
            Region.from_size(target.width, target.height)
            if image_region is None
            else Region.from_rect(
                image_region.x.start,
                image_region.y.start,
                target.width,
                target.height,
            )
        )

        if target.format == ImageFormat.GRAY and blend_mode == BlendMode.NORMAL:
            stroke = BrushStroke(self, clip_region=img_reg, selection=selection)
            stroke.begin(points[0])
            for pt in points[1:]:
                stroke.move(pt)
            built = stroke._extract_alpha_patch()
            if built is None:
                return target
            alpha_f, stroke_reg = built
            local_reg = img_reg.overlap_with(stroke_reg)
            dst_view = target[local_reg]
            max_val = dtype_max_value(dst_view.dtype)
            r, g, b, _ = self._color
            luma_norm = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
            src_val = luma_norm * max_val
            a = alpha_f[..., None] if dst_view.ndim == 3 else alpha_f
            blended = dst_view.astype(np.float32) * (1.0 - a) + src_val * a
            dst_view[...] = cast_to_dtype(blended, dst_view.dtype)
            return target

        stroke_fmt = (
            ImageFormat.GRAY_ALPHA
            if target.format == ImageFormat.GRAY
            else ImageFormat.RGBA
        )
        rendered = self.render_stroke(
            points,
            clip_region=img_reg,
            selection=selection,
            format=stroke_fmt,
            dtype=target.dtype,
        )
        if rendered is None:
            return target

        stroke_img, stroke_reg = rendered
        local_reg = img_reg.overlap_with(stroke_reg)
        blend = BLEND_MODE[blend_mode]
        stroke_img = harmonize_rendered_image(stroke_img, target)
        blend(target.view(local_reg), stroke_img)
        return target

    def cache_state(self) -> dict[str, Any]:
        """Retorna estado observável para protocolo Cacheable."""
        return {
            "name": self._name,
            "radius": self._radius,
            "color": self._color,
            "hardness": self._hardness,
            "opacity": self._opacity,
            "flow": self._flow,
            "spacing": self._spacing,
            "roundness": self._roundness,
            "angle": self._angle,
            "follow_direction": self._follow_direction,
            "scatter": self._scatter,
            "size_jitter": self._size_jitter,
            "angle_jitter": self._angle_jitter,
            "opacity_jitter": self._opacity_jitter,
            "pressure_size": self._pressure_size,
            "pressure_opacity": self._pressure_opacity,
            "seed": self._seed,
            "tip_shape": (
                self._tip_alpha.shape if self._tip_alpha is not None else None
            ),
            "tip_bytes": self._tip_bytes,
        }

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Brush):
            return NotImplemented
        return self.cache_state() == other.cache_state()

    def __hash__(self) -> int:
        return hash(tuple(self.cache_state().items()))

    def __repr__(self) -> str:
        return (
            f"Brush(name={self._name!r}, radius={self._radius}, color={self._color}, "
            f"hardness={self._hardness}, opacity={self._opacity}, flow={self._flow})"
        )


class BrushStroke:
    """Sessão incremental de pincelada com clipping espacial (clip_region ∩ selection) e dirty rects."""

    _GROW_MARGIN = 64

    def __init__(
        self,
        brush: Brush,
        *,
        clip_region: Region | None = None,
        selection: Selection | None = None,
        seed: int | None = None,
    ) -> None:
        self._brush = brush
        self._selection = selection
        resolved_seed = brush.seed if seed is None else seed
        self._rng = np.random.default_rng(resolved_seed)
        self._allowed_rect: tuple[int, int, int, int] | None = None
        self._disabled: bool = False

        if selection is not None and selection.is_empty:
            self._disabled = True
        else:
            rect: tuple[int, int, int, int] | None = None
            if clip_region is not None:
                rect = (
                    math.floor(clip_region.x.start),
                    math.floor(clip_region.y.start),
                    math.ceil(clip_region.x.end),
                    math.ceil(clip_region.y.end),
                )
            if selection is not None:
                sel_reg = selection.region
                sel_ox = math.floor(sel_reg.x.start)
                sel_oy = math.floor(sel_reg.y.start)
                sel_w, sel_h = selection.mask.size
                sel_rect = (sel_ox, sel_oy, sel_ox + sel_w, sel_oy + sel_h)
                rect = (
                    sel_rect
                    if rect is None
                    else _intersect_int_rects(rect, sel_rect)
                )
                if rect is None:
                    self._disabled = True
            self._allowed_rect = rect

        self._alpha_buf: np.ndarray | None = None
        self._buf_rect: tuple[int, int, int, int] | None = None
        self._painted_rect: tuple[int, int, int, int] | None = None
        self._last_point: StrokePoint | None = None
        self._residual_dist: float = 0.0
        self._finished: bool = False

    @property
    def brush(self) -> Brush:
        return self._brush

    @property
    def is_empty(self) -> bool:
        """Retorna True se nenhum pixel válido foi pintado dentro dos limites permitidos."""
        return self._painted_rect is None

    @property
    def bounds(self) -> Region | None:
        """Retorna o bounding box acumulado dos pixels efetivamente pintados."""
        if self._painted_rect is None:
            return None
        x0, y0, x1, y1 = self._painted_rect
        return Region.from_rect(x0, y0, x1 - x0, y1 - y0)

    def _ensure_buffer(self, needed: tuple[int, int, int, int]) -> None:
        """Expande dinamicamente o buffer de alfa mantendo-o estritamente dentro de _allowed_rect."""
        nx0, ny0, nx1, ny1 = needed
        if self._buf_rect is not None and self._alpha_buf is not None:
            bx0, by0, bx1, by1 = self._buf_rect
            if nx0 >= bx0 and ny0 >= by0 and nx1 <= bx1 and ny1 <= by1:
                return
            ux0 = min(bx0, nx0 - self._GROW_MARGIN)
            uy0 = min(by0, ny0 - self._GROW_MARGIN)
            ux1 = max(bx1, nx1 + self._GROW_MARGIN)
            uy1 = max(by1, ny1 + self._GROW_MARGIN)
        else:
            ux0 = nx0 - self._GROW_MARGIN
            uy0 = ny0 - self._GROW_MARGIN
            ux1 = nx1 + self._GROW_MARGIN
            uy1 = ny1 + self._GROW_MARGIN

        if self._allowed_rect is not None:
            ax0, ay0, ax1, ay1 = self._allowed_rect
            ux0 = max(ax0, ux0)
            uy0 = max(ay0, uy0)
            ux1 = min(ax1, ux1)
            uy1 = min(ay1, uy1)

        new_w = max(1, ux1 - ux0)
        new_h = max(1, uy1 - uy0)
        new_buf = np.zeros((new_h, new_w), dtype=np.float32)

        if self._alpha_buf is not None and self._buf_rect is not None:
            bx0, by0, bx1, by1 = self._buf_rect
            ox = bx0 - ux0
            oy = by0 - uy0
            bh, bw = self._alpha_buf.shape
            new_buf[oy:oy + bh, ox:ox + bw] = self._alpha_buf

        self._alpha_buf = new_buf
        self._buf_rect = (ux0, uy0, ux0 + new_w, uy0 + new_h)

    def _deposit_dab(
        self,
        x: float,
        y: float,
        pressure: float,
        direction_deg: float = 0.0,
    ) -> tuple[int, int, int, int] | None:
        """Carimba 1 dab aplicando dinâmicas (scatter, jitter, ângulo), culling e clipping."""
        if self._disabled or self._brush.opacity <= 0.0:
            return None

        eff_radius = (
            max(0.5, self._brush.radius * pressure)
            if self._brush.pressure_size
            else self._brush.radius
        )
        if self._brush.size_jitter > 0.0:
            scale_j = 1.0 - float(self._rng.uniform(0.0, self._brush.size_jitter))
            eff_radius = max(0.5, eff_radius * scale_j)

        eff_flow = (
            self._brush.flow * pressure
            if self._brush.pressure_opacity
            else self._brush.flow
        )
        if self._brush.opacity_jitter > 0.0:
            op_j = 1.0 - float(self._rng.uniform(0.0, self._brush.opacity_jitter))
            eff_flow *= op_j
        if eff_flow <= 0.0:
            return None

        dab_x = x
        dab_y = y
        if self._brush.scatter > 0.0:
            spread = self._brush.scatter * eff_radius
            dab_x += float(self._rng.uniform(-spread, spread))
            dab_y += float(self._rng.uniform(-spread, spread))

        dab_angle = self._brush.angle
        if self._brush.follow_direction:
            dab_angle += direction_deg
        if self._brush.angle_jitter > 0.0:
            dab_angle += float(
                self._rng.uniform(-self._brush.angle_jitter, self._brush.angle_jitter)
            )

        stamp = self._brush.make_stamp(eff_radius, dab_angle)
        sh, sw = stamp.shape
        sx0 = int(round(dab_x - sw * 0.5))
        sy0 = int(round(dab_y - sh * 0.5))
        stamp_rect = (sx0, sy0, sx0 + sw, sy0 + sh)

        if self._allowed_rect is not None:
            dst_rect = _intersect_int_rects(stamp_rect, self._allowed_rect)
            if dst_rect is None:
                return None
        else:
            dst_rect = stamp_rect

        dx0, dy0, dx1, dy1 = dst_rect
        src_slice = stamp[dy0 - sy0:dy1 - sy0, dx0 - sx0:dx1 - sx0]
        dab = src_slice if eff_flow >= 1.0 - 1e-6 else src_slice * eff_flow

        if self._selection is not None:
            sel_reg = self._selection.region
            sel_ox = math.floor(sel_reg.x.start)
            sel_oy = math.floor(sel_reg.y.start)
            sel_mask = self._selection.mask[...]
            if sel_mask.ndim == 3:
                sel_mask = sel_mask[..., 0]
            sel_patch = sel_mask[dy0 - sel_oy:dy1 - sel_oy, dx0 - sel_ox:dx1 - sel_ox]
            if not np.any(sel_patch):
                return None
            dab = dab * (sel_patch.astype(np.float32) / 255.0)

        if not np.any(dab):
            return None

        self._ensure_buffer(dst_rect)
        assert self._alpha_buf is not None and self._buf_rect is not None
        bx0, by0, _, _ = self._buf_rect
        dst_view = self._alpha_buf[dy0 - by0:dy1 - by0, dx0 - bx0:dx1 - bx0]

        use_max = (
            self._brush.flow >= 1.0 - 1e-6
            and not self._brush.pressure_opacity
            and self._brush.opacity_jitter <= 0.0
        )
        if use_max:
            np.maximum(dst_view, dab, out=dst_view)
        else:
            dst_view[...] = dst_view + dab * (1.0 - dst_view)

        if self._painted_rect is None:
            self._painted_rect = dst_rect
        else:
            px0, py0, px1, py1 = self._painted_rect
            self._painted_rect = (
                min(px0, dx0),
                min(py0, dy0),
                max(px1, dx1),
                max(py1, dy1),
            )
        return dst_rect

    def begin(self, point: PointLike) -> Region | None:
        """Inicia o traço em point, aplica o primeiro carimbo e retorna o dirty_rect."""
        if self._finished:
            raise RuntimeError("BrushStroke has already been finished.")
        pt = _coerce_stroke_point(point)
        self._last_point = pt
        self._residual_dist = 0.0
        dirty = self._deposit_dab(pt.x, pt.y, pt.pressure, direction_deg=0.0)
        if dirty is None:
            return None
        return Region.from_rect(
            dirty[0], dirty[1], dirty[2] - dirty[0], dirty[3] - dirty[1]
        )

    def move(self, point: PointLike) -> Region | None:
        """Avança o traço até point interpolando carimbos pelo spacing e retorna o dirty_rect."""
        if self._finished:
            raise RuntimeError("BrushStroke has already been finished.")
        if self._last_point is None:
            return self.begin(point)

        p0 = self._last_point
        p1 = _coerce_stroke_point(point)
        dx = p1.x - p0.x
        dy = p1.y - p0.y
        seg_len = math.hypot(dx, dy)
        if seg_len <= 1e-6:
            return None

        direction_deg = math.degrees(math.atan2(dy, dx))
        avg_pressure = 0.5 * (p0.pressure + p1.pressure)
        eff_r = (
            max(0.5, self._brush.radius * avg_pressure)
            if self._brush.pressure_size
            else self._brush.radius
        )
        step = max(0.5, 2.0 * eff_r * self._brush.spacing)

        dist_cursor = step - self._residual_dist
        dirty_union: tuple[int, int, int, int] | None = None

        while dist_cursor <= seg_len + 1e-9:
            t = dist_cursor / seg_len
            cx = p0.x + dx * t
            cy = p0.y + dy * t
            cp = p0.pressure + (p1.pressure - p0.pressure) * t
            d = self._deposit_dab(cx, cy, cp, direction_deg=direction_deg)
            if d is not None:
                if dirty_union is None:
                    dirty_union = d
                else:
                    dirty_union = (
                        min(dirty_union[0], d[0]),
                        min(dirty_union[1], d[1]),
                        max(dirty_union[2], d[2]),
                        max(dirty_union[3], d[3]),
                    )
            dist_cursor += step

        self._residual_dist = seg_len - (dist_cursor - step)
        self._last_point = p1

        if dirty_union is None:
            return None
        return Region.from_rect(
            dirty_union[0],
            dirty_union[1],
            dirty_union[2] - dirty_union[0],
            dirty_union[3] - dirty_union[1],
        )

    def _extract_alpha_patch(self) -> tuple[np.ndarray, Region] | None:
        """Extrai o recorte mínimo não-zero de alfa final (escalado por opacity * color_alpha)."""
        if self._alpha_buf is None or self._buf_rect is None or self._painted_rect is None:
            return None

        bx0, by0, _, _ = self._buf_rect
        px0, py0, px1, py1 = self._painted_rect
        sub = self._alpha_buf[py0 - by0:py1 - by0, px0 - bx0:px1 - bx0]

        ys, xs = np.nonzero(sub > 1e-6)
        if xs.size == 0:
            return None

        tx0 = int(xs.min())
        tx1 = int(xs.max()) + 1
        ty0 = int(ys.min())
        ty1 = int(ys.max()) + 1

        alpha_scale = self._brush.opacity * (float(self._brush.color[3]) / 255.0)
        trimmed = np.clip(sub[ty0:ty1, tx0:tx1] * alpha_scale, 0.0, 1.0)
        reg = Region.from_rect(px0 + tx0, py0 + ty0, tx1 - tx0, ty1 - ty0)
        return trimmed, reg

    def _build_image(
        self,
        *,
        format: ImageFormat = ImageFormat.RGBA,
        dtype: Any = np.uint8,
    ) -> tuple[Image, Region] | None:
        built = self._extract_alpha_patch()
        if built is None:
            return None
        alpha_f, reg = built
        h, w = alpha_f.shape
        r, g, b, _ = self._brush.color

        resolved_dtype = np.dtype(dtype)
        max_val = dtype_max_value(resolved_dtype)

        if format == ImageFormat.GRAY:
            gray = cast_to_dtype(alpha_f * max_val, resolved_dtype)
            return Image(gray, ImageFormat.GRAY), reg

        rgba = np.empty((h, w, 4), dtype=resolved_dtype)
        scale_rgb = max_val / 255.0
        rgba[..., 0] = cast_to_dtype(
            np.full((h, w), r * scale_rgb, dtype=np.float32), resolved_dtype
        )
        rgba[..., 1] = cast_to_dtype(
            np.full((h, w), g * scale_rgb, dtype=np.float32), resolved_dtype
        )
        rgba[..., 2] = cast_to_dtype(
            np.full((h, w), b * scale_rgb, dtype=np.float32), resolved_dtype
        )
        rgba[..., 3] = cast_to_dtype(alpha_f * max_val, resolved_dtype)

        img = Image(rgba, ImageFormat.RGBA)
        if format != ImageFormat.RGBA:
            img = img.to_format(format)
        return img, reg

    def preview_image(
        self,
        *,
        format: ImageFormat = ImageFormat.RGBA,
        dtype: Any = np.uint8,
    ) -> tuple[Image, Region] | None:
        """Retorna um snapshot (Image, Region) do traço em andamento sem encerrar a sessão."""
        return self._build_image(format=format, dtype=dtype)

    def end(
        self,
        point: PointLike | None = None,
        *,
        format: ImageFormat = ImageFormat.RGBA,
        dtype: Any = np.uint8,
    ) -> tuple[Image, Region] | None:
        """Encerra o traço e retorna o (Image, Region) compactado (ou None se nada foi pintado)."""
        if self._finished:
            raise RuntimeError("BrushStroke has already been finished.")
        if point is not None:
            self.move(point)
        result = self._build_image(format=format, dtype=dtype)
        self._finished = True
        self._alpha_buf = None
        return result


__all__ = [
    "Brush",
    "BrushStroke",
    "StrokePoint",
]
