from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

from anicrop.color import ColorLike, ColorRGBA, cast_to_dtype, normalize_color_rgba
from anicrop.enums import GradientKind, ImageFormat
from anicrop.image import Image
from anicrop.spatial import Point

GradientStop = tuple[float, ColorRGBA]
GradientStopInput = tuple[float, ColorLike]


def _normalize_stops(stops: Iterable[GradientStopInput]) -> tuple[GradientStop, ...]:
    """Normaliza, clampa posições em [0, 1] e ordena os stops de um gradiente."""
    items = list(stops)
    if len(items) < 2:
        raise ValueError(
            f"Gradient requires at least 2 color stops, got {len(items)}."
        )
    normalized: list[GradientStop] = []
    for pos, color in items:
        raw_t = float(pos)
        if not math.isfinite(raw_t):
            raise ValueError(f"Gradient stop position must be finite, got {pos}.")
        t = max(0.0, min(1.0, raw_t))
        normalized.append((t, normalize_color_rgba(color)))
    normalized.sort(key=lambda item: item[0])
    return tuple(normalized)


class Gradient:
    """Gradiente puro linear ou radial reutilizável em Image, EditShape e GradientOverlayEffect."""

    def __init__(
        self,
        stops: Sequence[GradientStopInput],
        *,
        kind: GradientKind = GradientKind.LINEAR,
        angle: float = 0.0,
        center: tuple[float, float] = (0.5, 0.5),
        radius: float = 0.5,
    ) -> None:
        self.kind = kind
        self.stops = stops  # type: ignore[assignment]
        self.angle = angle
        self.center = center
        self.radius = radius

    @classmethod
    def linear(
        cls,
        stops: Sequence[GradientStopInput],
        angle: float = 0.0,
    ) -> Gradient:
        """Cria um gradiente linear direcionado pelo ângulo em graus (0° = esquerda → direita)."""
        return cls(stops, kind=GradientKind.LINEAR, angle=angle)

    @classmethod
    def radial(
        cls,
        stops: Sequence[GradientStopInput],
        center: tuple[float, float] = (0.5, 0.5),
        radius: float = 0.5,
    ) -> Gradient:
        """Cria um gradiente radial centrado em coordenadas normalizadas [0..1]."""
        return cls(stops, kind=GradientKind.RADIAL, center=center, radius=radius)

    @property
    def kind(self) -> GradientKind:
        return self._kind

    @kind.setter
    def kind(self, value: GradientKind) -> None:
        self._kind = GradientKind(value)

    @property
    def stops(self) -> tuple[GradientStop, ...]:
        return self._stops

    @stops.setter
    def stops(self, value: Iterable[GradientStopInput]) -> None:
        self._stops = _normalize_stops(value)

    @property
    def angle(self) -> float:
        return self._angle

    @angle.setter
    def angle(self, value: float) -> None:
        ang = float(value)
        if not math.isfinite(ang):
            raise ValueError(f"Gradient angle must be finite, got {value}.")
        self._angle = ang

    @property
    def center(self) -> tuple[float, float]:
        return self._center

    @center.setter
    def center(self, value: tuple[float, float]) -> None:
        if len(value) != 2:
            raise ValueError(
                f"Gradient center must be a 2-tuple (cx, cy), got length {len(value)}."
            )
        cx, cy = float(value[0]), float(value[1])
        if not (math.isfinite(cx) and math.isfinite(cy)):
            raise ValueError(f"Gradient center coordinates must be finite, got {value}.")
        self._center = (cx, cy)

    @property
    def radius(self) -> float:
        return self._radius

    @radius.setter
    def radius(self, value: float) -> None:
        r = float(value)
        if not math.isfinite(r) or r <= 0.0:
            raise ValueError(f"Gradient radius must be finite and positive, got {r}.")
        self._radius = r

    def cache_state(self) -> dict[str, Any]:
        """Retorna estado observável para invalidação automática no LayerCache."""
        return {
            "kind": self._kind,
            "stops": self._stops,
            "angle": self._angle,
            "center": self._center,
            "radius": self._radius,
        }

    def __copy__(self) -> Gradient:
        return Gradient(
            self._stops,
            kind=self._kind,
            angle=self._angle,
            center=self._center,
            radius=self._radius,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Gradient):
            return NotImplemented
        return self.cache_state() == other.cache_state()

    def __hash__(self) -> int:
        return hash(tuple(self.cache_state().items()))

    def __repr__(self) -> str:
        return (
            f"Gradient(kind={self._kind.value!r}, stops={len(self._stops)}, "
            f"angle={self._angle}, center={self._center}, radius={self._radius})"
        )

    def sample_rgba_float(
        self,
        width: int,
        height: int,
        roi: tuple[int, int, int, int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Amostra o gradiente retornando (rgb_float32 (H, W, 3), alpha_float32 (H, W)) em [0, 1]."""
        w = max(1, int(width))
        h = max(1, int(height))

        if roi is None:
            rx, ry, rw, rh = 0, 0, w, h
        else:
            rx, ry, rw, rh = int(roi[0]), int(roi[1]), max(1, int(roi[2])), max(1, int(roi[3]))

        xs = (np.arange(rx, rx + rw, dtype=np.float32) + 0.5) / float(w)
        ys = (np.arange(ry, ry + rh, dtype=np.float32) + 0.5) / float(h)

        if self._kind == GradientKind.LINEAR:
            u = xs[None, :] - 0.5
            v = ys[:, None] - 0.5
            rad = math.radians(self._angle)
            c = math.cos(rad)
            s = math.sin(rad)
            span = max(abs(c) + abs(s), 1e-6)
            t = np.clip((u * c + v * s) / span + 0.5, 0.0, 1.0)
        else:
            cx, cy = self._center
            dx = xs[None, :] - cx
            dy = ys[:, None] - cy
            t = np.clip(np.hypot(dx, dy) / self._radius, 0.0, 1.0)

        t_stops = np.array([st[0] for st in self._stops], dtype=np.float32)
        rgba_stops = np.array([st[1] for st in self._stops], dtype=np.float32) / 255.0

        t_flat = t.ravel()
        rgb = np.empty((rh * rw, 3), dtype=np.float32)
        rgb[:, 0] = np.interp(t_flat, t_stops, rgba_stops[:, 0])
        rgb[:, 1] = np.interp(t_flat, t_stops, rgba_stops[:, 1])
        rgb[:, 2] = np.interp(t_flat, t_stops, rgba_stops[:, 2])
        alpha = np.interp(t_flat, t_stops, rgba_stops[:, 3]).astype(np.float32)
        return rgb.reshape(rh, rw, 3), alpha.reshape(rh, rw)

    def render(
        self,
        size: tuple[int | float, int | float] | Point,
        format: ImageFormat = ImageFormat.RGBA,
        dtype: Any = np.uint8,
    ) -> Image:
        """Renderiza o gradiente em uma Image no formato e dtype solicitados."""
        w = max(1, int(round(float(size[0]))))
        h = max(1, int(round(float(size[1]))))
        dt = np.dtype(dtype)

        rgb_f, alpha_f = self.sample_rgba_float(w, h)
        rgba_f = np.concatenate([rgb_f, alpha_f[..., None]], axis=2)

        if np.issubdtype(dt, np.floating):
            arr = cast_to_dtype(rgba_f, dt)
        elif dt == np.uint16:
            arr = cast_to_dtype(rgba_f * 65535.0, dt)
        else:
            arr = cast_to_dtype(rgba_f * 255.0, dt)

        img = Image(arr, ImageFormat.RGBA)
        if format != ImageFormat.RGBA:
            return img.to_format(format)
        return img
