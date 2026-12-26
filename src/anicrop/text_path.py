from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

import numpy as np

Point2D = tuple[float, float]


class TextPath(ABC):
    """Contrato base para curvas paramétricas de Texto em Caminho (Text on a Path)."""

    @abstractmethod
    def sample(self, distance: float) -> tuple[float, float, float]:
        """Retorna (x, y, angle_deg) no comprimento de arco informado (em pixels lógicos)."""
        pass

    @abstractmethod
    def cache_state(self) -> dict[str, Any]:
        """Retorna estado observável da curva para invalidação de cache (Cacheable)."""
        pass

    def cache_key(self) -> tuple[Any, ...]:
        """Retorna chave imutável e hashable para caches internos de rasterização."""
        state = self.cache_state()
        return (type(self).__name__, *sorted(state.items()))

    @abstractmethod
    def __copy__(self) -> TextPath:
        pass

    def __eq__(self, other: object) -> bool:
        if type(self) is not type(other):
            return NotImplemented
        assert isinstance(other, TextPath)
        return self.cache_state() == other.cache_state()

    def __hash__(self) -> int:
        return hash(self.cache_key())


class ArcPath(TextPath):
    """Caminho em arco circular (topo de brasão, selo circular ou arco inferior/sorriso)."""

    def __init__(
        self,
        radius: float,
        start_angle: float = -90.0,
        clockwise: bool = True,
        offset: float = 0.0,
    ) -> None:
        if radius <= 0.0:
            raise ValueError(f"ArcPath radius must be positive, got {radius}.")
        self._radius = float(radius)
        self._start_angle = float(start_angle)
        self._clockwise = bool(clockwise)
        self._offset = float(offset)

    @property
    def radius(self) -> float:
        return self._radius

    @property
    def start_angle(self) -> float:
        return self._start_angle

    @property
    def clockwise(self) -> bool:
        return self._clockwise

    @property
    def offset(self) -> float:
        return self._offset

    def sample(self, distance: float) -> tuple[float, float, float]:
        s = float(distance) + self._offset
        direction = 1.0 if self._clockwise else -1.0
        theta = math.radians(self._start_angle) + direction * (s / self._radius)
        x = self._radius * math.cos(theta)
        y = self._radius * math.sin(theta)
        dx = -direction * math.sin(theta)
        dy = direction * math.cos(theta)
        angle_deg = math.degrees(math.atan2(dy, dx))
        return (x, y, angle_deg)

    def cache_state(self) -> dict[str, Any]:
        return {
            "radius": self._radius,
            "start_angle": self._start_angle,
            "clockwise": self._clockwise,
            "offset": self._offset,
        }

    def __copy__(self) -> ArcPath:
        return ArcPath(
            radius=self._radius,
            start_angle=self._start_angle,
            clockwise=self._clockwise,
            offset=self._offset,
        )

    def __repr__(self) -> str:
        return (
            f"ArcPath(radius={self._radius}, start_angle={self._start_angle}, "
            f"clockwise={self._clockwise}, offset={self._offset})"
        )


class WavePath(TextPath):
    """Caminho senoidal ('cobrinha') parametrizado por comprimento de arco uniforme."""

    _SAMPLES_PER_PERIOD = 256

    def __init__(
        self,
        amplitude: float = 20.0,
        wavelength: float = 160.0,
        phase: float = 0.0,
        offset: float = 0.0,
    ) -> None:
        if wavelength <= 0.0:
            raise ValueError(f"WavePath wavelength must be positive, got {wavelength}.")
        self._amplitude = float(amplitude)
        self._wavelength = float(wavelength)
        self._phase = float(phase)
        self._offset = float(offset)
        self._k = (2.0 * math.pi) / self._wavelength
        self._phase_rad = math.radians(self._phase)

        ts = np.linspace(0.0, self._wavelength, self._SAMPLES_PER_PERIOD + 1, dtype=np.float64)
        ys = self._amplitude * np.sin(self._k * ts + self._phase_rad)
        dx = np.diff(ts)
        dy = np.diff(ys)
        seg_lens = np.hypot(dx, dy)
        self._t_table = ts
        self._s_table = np.concatenate(([0.0], np.cumsum(seg_lens)))
        self._period_len = float(self._s_table[-1])

    @property
    def amplitude(self) -> float:
        return self._amplitude

    @property
    def wavelength(self) -> float:
        return self._wavelength

    @property
    def phase(self) -> float:
        return self._phase

    @property
    def offset(self) -> float:
        return self._offset

    def sample(self, distance: float) -> tuple[float, float, float]:
        s = float(distance) + self._offset
        periods = math.floor(s / self._period_len)
        rem = s - periods * self._period_len
        t_local = float(np.interp(rem, self._s_table, self._t_table))
        x = periods * self._wavelength + t_local
        arg = self._k * x + self._phase_rad
        y = self._amplitude * math.sin(arg)
        dy_dx = self._amplitude * self._k * math.cos(arg)
        angle_deg = math.degrees(math.atan2(dy_dx, 1.0))
        return (x, y, angle_deg)

    def cache_state(self) -> dict[str, Any]:
        return {
            "amplitude": self._amplitude,
            "wavelength": self._wavelength,
            "phase": self._phase,
            "offset": self._offset,
        }

    def __copy__(self) -> WavePath:
        return WavePath(
            amplitude=self._amplitude,
            wavelength=self._wavelength,
            phase=self._phase,
            offset=self._offset,
        )

    def __repr__(self) -> str:
        return (
            f"WavePath(amplitude={self._amplitude}, wavelength={self._wavelength}, "
            f"phase={self._phase}, offset={self._offset})"
        )


class BezierPath(TextPath):
    """Caminho de curva de Bézier quadrática (3 pontos) ou cúbica (4 pontos)."""

    _SAMPLES = 256

    def __init__(
        self,
        points: Sequence[Point2D],
        offset: float = 0.0,
    ) -> None:
        if len(points) not in (3, 4):
            raise ValueError(
                f"BezierPath requires 3 (quadratic) or 4 (cubic) control points, got {len(points)}."
            )
        self._points: tuple[Point2D, ...] = tuple(
            (float(px), float(py)) for px, py in points
        )
        self._offset = float(offset)
        self._pts_arr = np.array(self._points, dtype=np.float64)

        ts = np.linspace(0.0, 1.0, self._SAMPLES + 1, dtype=np.float64)
        curve = np.array([self._eval_point(float(t)) for t in ts], dtype=np.float64)
        deltas = np.diff(curve, axis=0)
        seg_lens = np.hypot(deltas[:, 0], deltas[:, 1])
        self._t_table = ts
        self._s_table = np.concatenate(([0.0], np.cumsum(seg_lens)))
        self._total_len = float(self._s_table[-1])
        if self._total_len <= 1e-9:
            raise ValueError("BezierPath control points collapse to zero length.")

    @property
    def points(self) -> tuple[Point2D, ...]:
        return self._points

    @property
    def offset(self) -> float:
        return self._offset

    @property
    def length(self) -> float:
        """Comprimento total aproximado da curva de Bézier em pixels."""
        return self._total_len

    def _eval_point(self, t: float) -> tuple[float, float]:
        u = 1.0 - t
        pts = self._pts_arr
        if len(pts) == 3:
            p = (u * u) * pts[0] + (2.0 * u * t) * pts[1] + (t * t) * pts[2]
        else:
            p = (
                (u * u * u) * pts[0]
                + (3.0 * u * u * t) * pts[1]
                + (3.0 * u * t * t) * pts[2]
                + (t * t * t) * pts[3]
            )
        return float(p[0]), float(p[1])

    def _eval_tangent(self, t: float) -> tuple[float, float]:
        u = 1.0 - t
        pts = self._pts_arr
        if len(pts) == 3:
            d = 2.0 * u * (pts[1] - pts[0]) + 2.0 * t * (pts[2] - pts[1])
        else:
            d = (
                3.0 * u * u * (pts[1] - pts[0])
                + 6.0 * u * t * (pts[2] - pts[1])
                + 3.0 * t * t * (pts[3] - pts[2])
            )
        return float(d[0]), float(d[1])

    def sample(self, distance: float) -> tuple[float, float, float]:
        s = float(distance) + self._offset
        if s < 0.0:
            x0, y0 = self._eval_point(0.0)
            dx, dy = self._eval_tangent(0.0)
            norm = math.hypot(dx, dy) or 1.0
            ux, uy = dx / norm, dy / norm
            return (x0 + ux * s, y0 + uy * s, math.degrees(math.atan2(uy, ux)))
        if s > self._total_len:
            x1, y1 = self._eval_point(1.0)
            dx, dy = self._eval_tangent(1.0)
            norm = math.hypot(dx, dy) or 1.0
            ux, uy = dx / norm, dy / norm
            extra = s - self._total_len
            return (x1 + ux * extra, y1 + uy * extra, math.degrees(math.atan2(uy, ux)))

        t = float(np.interp(s, self._s_table, self._t_table))
        x, y = self._eval_point(t)
        dx, dy = self._eval_tangent(t)
        angle_deg = math.degrees(math.atan2(dy, dx))
        return (x, y, angle_deg)

    def cache_state(self) -> dict[str, Any]:
        return {
            "points": self._points,
            "offset": self._offset,
        }

    def __copy__(self) -> BezierPath:
        return BezierPath(points=self._points, offset=self._offset)

    def __repr__(self) -> str:
        return f"BezierPath(points={self._points!r}, offset={self._offset})"


__all__ = [
    "ArcPath",
    "BezierPath",
    "TextPath",
    "WavePath",
]
