from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import cv2
import numpy as np

from anicrop.color import pack_channels_float, unpack_channels_float
from anicrop.effect import Effect
from anicrop.enums import ImageFormat
from anicrop.image import Image

CurvePoint = tuple[float, float]
BalanceTriplet = tuple[float, float, float]


def _is_bgr(fmt: ImageFormat) -> bool:
    return fmt in (ImageFormat.BGR, ImageFormat.BGRA)


def _is_gray(fmt: ImageFormat) -> bool:
    return fmt in (ImageFormat.GRAY, ImageFormat.GRAY_ALPHA)


def _to_rgb_order(color: np.ndarray, fmt: ImageFormat) -> np.ndarray:
    if _is_bgr(fmt):
        return color[..., ::-1]
    return color


def _from_rgb_order(color: np.ndarray, fmt: ImageFormat) -> np.ndarray:
    if _is_bgr(fmt):
        return color[..., ::-1]
    return color


def _luminance(color: np.ndarray, fmt: ImageFormat) -> np.ndarray:
    """Calcula luminância Rec.601 em [0, 1] como array 2D (H, W)."""
    if _is_gray(fmt):
        return color[..., 0]
    rgb = _to_rgb_order(color, fmt)
    return (
        0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    ).astype(np.float32)


def _rgb_to_hsl(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Converte RGB float32 [0, 1] para (H em [0, 1), S em [0, 1], L em [0, 1])."""
    r = rgb[..., 0]
    g = rgb[..., 1]
    b = rgb[..., 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    l = (cmax + cmin) * 0.5

    denom_s = np.where(l <= 0.5, cmax + cmin, 2.0 - cmax - cmin)
    s = np.where(delta > 1e-7, delta / np.maximum(denom_s, 1e-7), 0.0)

    safe_d = np.where(delta > 1e-7, delta, 1.0)
    h_r = ((g - b) / safe_d) % 6.0
    h_g = (b - r) / safe_d + 2.0
    h_b = (r - g) / safe_d + 4.0

    h = np.zeros_like(l)
    h = np.where((delta > 1e-7) & (cmax == r), h_r, h)
    h = np.where((delta > 1e-7) & (cmax == g), h_g, h)
    h = np.where((delta > 1e-7) & (cmax == b), h_b, h)
    h = (h / 6.0) % 1.0
    return h, np.clip(s, 0.0, 1.0), np.clip(l, 0.0, 1.0)


def _hsl_to_rgb(h: np.ndarray, s: np.ndarray, l: np.ndarray) -> np.ndarray:
    """Converte (H em [0, 1), S em [0, 1], L em [0, 1]) para RGB float32 [0, 1]."""
    c = (1.0 - np.abs(2.0 * l - 1.0)) * s
    h6 = (h % 1.0) * 6.0
    x = c * (1.0 - np.abs((h6 % 2.0) - 1.0))
    m = l - c * 0.5

    sector = np.floor(h6).astype(np.int32) % 6
    r = np.zeros_like(l)
    g = np.zeros_like(l)
    b = np.zeros_like(l)

    m0 = sector == 0
    m1 = sector == 1
    m2 = sector == 2
    m3 = sector == 3
    m4 = sector == 4
    m5 = sector == 5

    r = np.where(m0 | m5, c, np.where(m1 | m4, x, 0.0))
    g = np.where(m1 | m2, c, np.where(m0 | m3, x, 0.0))
    b = np.where(m3 | m4, c, np.where(m2 | m5, x, 0.0))

    return np.clip(np.stack([r + m, g + m, b + m], axis=2), 0.0, 1.0).astype(np.float32)


def _normalize_curve_points(
    points: Sequence[CurvePoint] | None,
) -> tuple[CurvePoint, ...] | None:
    if points is None:
        return None
    if len(points) < 2:
        raise ValueError(
            f"Curve requires at least 2 control points, got {len(points)}."
        )
    norm = [(max(0.0, min(1.0, float(p[0]))), max(0.0, min(1.0, float(p[1])))) for p in points]
    norm.sort(key=lambda item: item[0])
    # Remove duplicatas exatas em X mantendo o último valor informado
    dedup: list[CurvePoint] = []
    for x, y in norm:
        if dedup and abs(x - dedup[-1][0]) < 1e-6:
            dedup[-1] = (x, y)
        else:
            dedup.append((x, y))
    if len(dedup) < 2:
        raise ValueError("Curve control points must have at least 2 distinct X values.")
    return tuple(dedup)


def _build_pchip_lut(points: tuple[CurvePoint, ...], lut_size: int = 4096) -> np.ndarray:
    """Constrói LUT 1D monotônica via interpolação Hermite cúbica de Fritsch-Carlson (PCHIP)."""
    xs = np.array([p[0] for p in points], dtype=np.float64)
    ys = np.array([p[1] for p in points], dtype=np.float64)
    n = len(xs)

    grid = np.linspace(0.0, 1.0, lut_size, dtype=np.float64)
    if n == 2:
        return np.clip(np.interp(grid, xs, ys), 0.0, 1.0).astype(np.float32)

    h = np.diff(xs)
    delta = np.diff(ys) / np.maximum(h, 1e-9)

    slopes = np.zeros(n, dtype=np.float64)
    for k in range(1, n - 1):
        if delta[k - 1] * delta[k] <= 0.0:
            slopes[k] = 0.0
        else:
            w1 = 2.0 * h[k] + h[k - 1]
            w2 = h[k] + 2.0 * h[k - 1]
            slopes[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k])

    d0 = ((2.0 * h[0] + h[1]) * delta[0] - h[0] * delta[1]) / (h[0] + h[1])
    if d0 * delta[0] <= 0.0:
        d0 = 0.0
    elif delta[0] * delta[1] < 0.0 and abs(d0) > abs(3.0 * delta[0]):
        d0 = 3.0 * delta[0]
    slopes[0] = d0

    dn = (
        (2.0 * h[-1] + h[-2]) * delta[-1] - h[-1] * delta[-2]
    ) / (h[-1] + h[-2])
    if dn * delta[-1] <= 0.0:
        dn = 0.0
    elif delta[-1] * delta[-2] < 0.0 and abs(dn) > abs(3.0 * delta[-1]):
        dn = 3.0 * delta[-1]
    slopes[-1] = dn

    out = np.empty_like(grid)
    out[grid <= xs[0]] = ys[0]
    out[grid >= xs[-1]] = ys[-1]

    inside = (grid > xs[0]) & (grid < xs[-1])
    gx = grid[inside]
    idx = np.clip(np.searchsorted(xs, gx, side="right") - 1, 0, n - 2)
    hk = h[idx]
    t = (gx - xs[idx]) / np.maximum(hk, 1e-9)
    t2 = t * t
    t3 = t2 * t
    h00 = 2.0 * t3 - 3.0 * t2 + 1.0
    h10 = t3 - 2.0 * t2 + t
    h01 = -2.0 * t3 + 3.0 * t2
    h11 = t3 - t2
    out[inside] = (
        h00 * ys[idx] + h10 * hk * slopes[idx] + h01 * ys[idx + 1] + h11 * hk * slopes[idx + 1]
    )
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _apply_lut(arr: np.ndarray, lut: np.ndarray) -> np.ndarray:
    max_idx = len(lut) - 1
    idx = np.clip(np.round(arr * max_idx).astype(np.int32), 0, max_idx)
    return lut[idx]


def _normalize_balance(value: BalanceTriplet) -> BalanceTriplet:
    if len(value) != 3:
        raise ValueError(
            f"Balance triplet must have 3 components (r, g, b), got {len(value)}."
        )
    return (
        float(np.clip(value[0], -1.0, 1.0)),
        float(np.clip(value[1], -1.0, 1.0)),
        float(np.clip(value[2], -1.0, 1.0)),
    )


def _matrix_uniform_scale(matrix: np.ndarray) -> float:
    sx = math.hypot(float(matrix[0, 0]), float(matrix[1, 0]))
    sy = math.hypot(float(matrix[0, 1]), float(matrix[1, 1]))
    return math.sqrt(sx * sy)


class BrightnessContrastEffect(Effect):
    """Ajuste não-destrutivo de brilho e contraste preservando canal alfa."""

    def __init__(
        self,
        brightness: float = 0.0,
        contrast: float = 1.0,
        visible: bool = True,
        name: str = "BrightnessContrastEffect",
    ) -> None:
        super().__init__(visible=visible, name=name)
        self.brightness = brightness
        self.contrast = contrast

    @property
    def brightness(self) -> float:
        return self._brightness

    @brightness.setter
    def brightness(self, value: float) -> None:
        self._brightness = float(np.clip(value, -1.0, 1.0))

    @property
    def contrast(self) -> float:
        return self._contrast

    @contrast.setter
    def contrast(self, value: float) -> None:
        self._contrast = max(0.0, float(value))

    def cache_state(self) -> dict[str, Any]:
        return {
            "visible": self.visible,
            "brightness": self._brightness,
            "contrast": self._contrast,
        }

    def get_padding(
        self, matrix: np.ndarray | None = None
    ) -> tuple[int, int, int, int]:
        return (0, 0, 0, 0)

    def apply(self, image: Image, matrix: np.ndarray) -> Image:
        if not self.visible or (self._brightness == 0.0 and self._contrast == 1.0):
            return image
        color, alpha = unpack_channels_float(image[...], image.format)
        out = (color - 0.5) * self._contrast + 0.5 + self._brightness
        return Image(
            pack_channels_float(out, alpha, image.format, image.dtype),
            image.format,
        )

    def merge(self, other: Effect, matrix: np.ndarray) -> Effect | None:
        return None


class ExposureEffect(Effect):
    """Ajuste de exposição em EV stops, offset e correção gamma."""

    def __init__(
        self,
        exposure: float = 0.0,
        offset: float = 0.0,
        gamma: float = 1.0,
        visible: bool = True,
        name: str = "ExposureEffect",
    ) -> None:
        super().__init__(visible=visible, name=name)
        self.exposure = exposure
        self.offset = offset
        self.gamma = gamma

    @property
    def exposure(self) -> float:
        return self._exposure

    @exposure.setter
    def exposure(self, value: float) -> None:
        self._exposure = float(np.clip(value, -16.0, 16.0))

    @property
    def offset(self) -> float:
        return self._offset

    @offset.setter
    def offset(self, value: float) -> None:
        self._offset = float(value)

    @property
    def gamma(self) -> float:
        return self._gamma

    @gamma.setter
    def gamma(self, value: float) -> None:
        g = float(value)
        if g <= 0.0:
            raise ValueError(f"gamma must be positive, got {g}.")
        self._gamma = g

    def cache_state(self) -> dict[str, Any]:
        return {
            "visible": self.visible,
            "exposure": self._exposure,
            "offset": self._offset,
            "gamma": self._gamma,
        }

    def get_padding(
        self, matrix: np.ndarray | None = None
    ) -> tuple[int, int, int, int]:
        return (0, 0, 0, 0)

    def apply(self, image: Image, matrix: np.ndarray) -> Image:
        if not self.visible or (
            self._exposure == 0.0 and self._offset == 0.0 and self._gamma == 1.0
        ):
            return image
        is_float = np.issubdtype(image.dtype, np.floating)
        color, alpha = unpack_channels_float(
            image[...], image.format, clip=not is_float
        )
        gain = float(2.0**self._exposure)
        out = color * gain + self._offset
        out = np.maximum(out, 0.0) if is_float else np.clip(out, 0.0, 1.0)
        if self._gamma != 1.0:
            out = np.power(out, 1.0 / self._gamma)
        return Image(
            pack_channels_float(
                out, alpha, image.format, image.dtype, clip=not is_float
            ),
            image.format,
        )

    def merge(self, other: Effect, matrix: np.ndarray) -> Effect | None:
        return None


class HueSaturationEffect(Effect):
    """Ajuste de matiz (graus), saturação [-1, 1] e luminosidade [-1, 1] em HSL."""

    def __init__(
        self,
        hue: float = 0.0,
        saturation: float = 0.0,
        lightness: float = 0.0,
        visible: bool = True,
        name: str = "HueSaturationEffect",
    ) -> None:
        super().__init__(visible=visible, name=name)
        self.hue = hue
        self.saturation = saturation
        self.lightness = lightness

    @property
    def hue(self) -> float:
        return self._hue

    @hue.setter
    def hue(self, value: float) -> None:
        self._hue = float(value)

    @property
    def saturation(self) -> float:
        return self._saturation

    @saturation.setter
    def saturation(self, value: float) -> None:
        self._saturation = float(np.clip(value, -1.0, 1.0))

    @property
    def lightness(self) -> float:
        return self._lightness

    @lightness.setter
    def lightness(self, value: float) -> None:
        self._lightness = float(np.clip(value, -1.0, 1.0))

    def cache_state(self) -> dict[str, Any]:
        return {
            "visible": self.visible,
            "hue": self._hue,
            "saturation": self._saturation,
            "lightness": self._lightness,
        }

    def get_padding(
        self, matrix: np.ndarray | None = None
    ) -> tuple[int, int, int, int]:
        return (0, 0, 0, 0)

    def apply(self, image: Image, matrix: np.ndarray) -> Image:
        if not self.visible or (
            self._hue % 360.0 == 0.0
            and self._saturation == 0.0
            and self._lightness == 0.0
        ):
            return image
        color, alpha = unpack_channels_float(image[...], image.format)

        if _is_gray(image.format):
            out = (
                color + (1.0 - color) * self._lightness
                if self._lightness >= 0.0
                else color * (1.0 + self._lightness)
            )
            return Image(
                pack_channels_float(out, alpha, image.format, image.dtype),
                image.format,
            )

        rgb = _to_rgb_order(color, image.format)
        h, s, lum = _rgb_to_hsl(rgb)
        h = (h + self._hue / 360.0) % 1.0
        s = np.clip(s * (1.0 + self._saturation), 0.0, 1.0)

        out_rgb = _hsl_to_rgb(h, s, lum)
        if self._lightness > 0.0:
            out_rgb = out_rgb + (1.0 - out_rgb) * self._lightness
        elif self._lightness < 0.0:
            out_rgb = out_rgb * (1.0 + self._lightness)

        out_color = _from_rgb_order(out_rgb, image.format)
        return Image(
            pack_channels_float(out_color, alpha, image.format, image.dtype),
            image.format,
        )

    def merge(self, other: Effect, matrix: np.ndarray) -> Effect | None:
        return None


class LevelsEffect(Effect):
    """Ajuste tonal de níveis (pontos preto/branco de entrada, gamma e saída)."""

    def __init__(
        self,
        in_black: float = 0.0,
        in_white: float = 1.0,
        gamma: float = 1.0,
        out_black: float = 0.0,
        out_white: float = 1.0,
        visible: bool = True,
        name: str = "LevelsEffect",
    ) -> None:
        super().__init__(visible=visible, name=name)
        self._in_black = float(np.clip(in_black, 0.0, 1.0))
        self._in_white = float(np.clip(in_white, 0.0, 1.0))
        if self._in_white <= self._in_black:
            raise ValueError("in_white must be greater than in_black.")
        self.gamma = gamma
        self.out_black = out_black
        self.out_white = out_white

    @property
    def in_black(self) -> float:
        return self._in_black

    @in_black.setter
    def in_black(self, value: float) -> None:
        v = float(np.clip(value, 0.0, 1.0))
        if v >= self._in_white:
            raise ValueError("in_black must be smaller than in_white.")
        self._in_black = v

    @property
    def in_white(self) -> float:
        return self._in_white

    @in_white.setter
    def in_white(self, value: float) -> None:
        v = float(np.clip(value, 0.0, 1.0))
        if v <= self._in_black:
            raise ValueError("in_white must be greater than in_black.")
        self._in_white = v

    @property
    def gamma(self) -> float:
        return self._gamma

    @gamma.setter
    def gamma(self, value: float) -> None:
        g = float(value)
        if g <= 0.0:
            raise ValueError(f"gamma must be positive, got {g}.")
        self._gamma = g

    @property
    def out_black(self) -> float:
        return self._out_black

    @out_black.setter
    def out_black(self, value: float) -> None:
        self._out_black = float(np.clip(value, 0.0, 1.0))

    @property
    def out_white(self) -> float:
        return self._out_white

    @out_white.setter
    def out_white(self, value: float) -> None:
        self._out_white = float(np.clip(value, 0.0, 1.0))

    def cache_state(self) -> dict[str, Any]:
        return {
            "visible": self.visible,
            "in_black": self._in_black,
            "in_white": self._in_white,
            "gamma": self._gamma,
            "out_black": self._out_black,
            "out_white": self._out_white,
        }

    def get_padding(
        self, matrix: np.ndarray | None = None
    ) -> tuple[int, int, int, int]:
        return (0, 0, 0, 0)

    def apply(self, image: Image, matrix: np.ndarray) -> Image:
        is_identity = (
            self._in_black == 0.0
            and self._in_white == 1.0
            and self._gamma == 1.0
            and self._out_black == 0.0
            and self._out_white == 1.0
        )
        if not self.visible or is_identity:
            return image
        color, alpha = unpack_channels_float(image[...], image.format)
        span = max(self._in_white - self._in_black, 1e-6)
        norm = np.clip((color - self._in_black) / span, 0.0, 1.0)
        if self._gamma != 1.0:
            norm = np.power(norm, 1.0 / self._gamma)
        out = norm * (self._out_white - self._out_black) + self._out_black
        return Image(
            pack_channels_float(out, alpha, image.format, image.dtype),
            image.format,
        )

    def merge(self, other: Effect, matrix: np.ndarray) -> Effect | None:
        return None


class CurvesEffect(Effect):
    """Ajuste tonal via curvas cúbicas monotônicas (PCHIP) para canal master e R/G/B."""

    def __init__(
        self,
        rgb: Sequence[CurvePoint] | None = None,
        *,
        red: Sequence[CurvePoint] | None = None,
        green: Sequence[CurvePoint] | None = None,
        blue: Sequence[CurvePoint] | None = None,
        visible: bool = True,
        name: str = "CurvesEffect",
    ) -> None:
        super().__init__(visible=visible, name=name)
        self.rgb = rgb  # type: ignore[assignment]
        self.red = red  # type: ignore[assignment]
        self.green = green  # type: ignore[assignment]
        self.blue = blue  # type: ignore[assignment]

    @property
    def rgb(self) -> tuple[CurvePoint, ...] | None:
        return self._rgb

    @rgb.setter
    def rgb(self, value: Sequence[CurvePoint] | None) -> None:
        self._rgb = _normalize_curve_points(value)

    @property
    def red(self) -> tuple[CurvePoint, ...] | None:
        return self._red

    @red.setter
    def red(self, value: Sequence[CurvePoint] | None) -> None:
        self._red = _normalize_curve_points(value)

    @property
    def green(self) -> tuple[CurvePoint, ...] | None:
        return self._green

    @green.setter
    def green(self, value: Sequence[CurvePoint] | None) -> None:
        self._green = _normalize_curve_points(value)

    @property
    def blue(self) -> tuple[CurvePoint, ...] | None:
        return self._blue

    @blue.setter
    def blue(self, value: Sequence[CurvePoint] | None) -> None:
        self._blue = _normalize_curve_points(value)

    def cache_state(self) -> dict[str, Any]:
        return {
            "visible": self.visible,
            "rgb": self._rgb,
            "red": self._red,
            "green": self._green,
            "blue": self._blue,
        }

    def get_padding(
        self, matrix: np.ndarray | None = None
    ) -> tuple[int, int, int, int]:
        return (0, 0, 0, 0)

    def apply(self, image: Image, matrix: np.ndarray) -> Image:
        if not self.visible or (
            self._rgb is None
            and self._red is None
            and self._green is None
            and self._blue is None
        ):
            return image

        color, alpha = unpack_channels_float(image[...], image.format)
        if _is_gray(image.format):
            out = _apply_lut(color, _build_pchip_lut(self._rgb)) if self._rgb else color
            return Image(
                pack_channels_float(out, alpha, image.format, image.dtype),
                image.format,
            )

        rgb_arr = _to_rgb_order(color, image.format).copy()
        if self._red is not None:
            rgb_arr[..., 0] = _apply_lut(rgb_arr[..., 0], _build_pchip_lut(self._red))
        if self._green is not None:
            rgb_arr[..., 1] = _apply_lut(rgb_arr[..., 1], _build_pchip_lut(self._green))
        if self._blue is not None:
            rgb_arr[..., 2] = _apply_lut(rgb_arr[..., 2], _build_pchip_lut(self._blue))
        if self._rgb is not None:
            rgb_arr = _apply_lut(rgb_arr, _build_pchip_lut(self._rgb))

        out_color = _from_rgb_order(rgb_arr, image.format)
        return Image(
            pack_channels_float(out_color, alpha, image.format, image.dtype),
            image.format,
        )

    def merge(self, other: Effect, matrix: np.ndarray) -> Effect | None:
        return None


class ColorBalanceEffect(Effect):
    """Ajuste de balanço de cores em sombras, meios-tons e realces."""

    def __init__(
        self,
        shadows: BalanceTriplet = (0.0, 0.0, 0.0),
        midtones: BalanceTriplet = (0.0, 0.0, 0.0),
        highlights: BalanceTriplet = (0.0, 0.0, 0.0),
        preserve_luminosity: bool = True,
        visible: bool = True,
        name: str = "ColorBalanceEffect",
    ) -> None:
        super().__init__(visible=visible, name=name)
        self.shadows = shadows
        self.midtones = midtones
        self.highlights = highlights
        self.preserve_luminosity = preserve_luminosity

    @property
    def shadows(self) -> BalanceTriplet:
        return self._shadows

    @shadows.setter
    def shadows(self, value: BalanceTriplet) -> None:
        self._shadows = _normalize_balance(value)

    @property
    def midtones(self) -> BalanceTriplet:
        return self._midtones

    @midtones.setter
    def midtones(self, value: BalanceTriplet) -> None:
        self._midtones = _normalize_balance(value)

    @property
    def highlights(self) -> BalanceTriplet:
        return self._highlights

    @highlights.setter
    def highlights(self, value: BalanceTriplet) -> None:
        self._highlights = _normalize_balance(value)

    @property
    def preserve_luminosity(self) -> bool:
        return self._preserve_luminosity

    @preserve_luminosity.setter
    def preserve_luminosity(self, value: bool) -> None:
        self._preserve_luminosity = bool(value)

    def cache_state(self) -> dict[str, Any]:
        return {
            "visible": self.visible,
            "shadows": self._shadows,
            "midtones": self._midtones,
            "highlights": self._highlights,
            "preserve_luminosity": self._preserve_luminosity,
        }

    def get_padding(
        self, matrix: np.ndarray | None = None
    ) -> tuple[int, int, int, int]:
        return (0, 0, 0, 0)

    def apply(self, image: Image, matrix: np.ndarray) -> Image:
        neutral = (0.0, 0.0, 0.0)
        if not self.visible or (
            self._shadows == neutral
            and self._midtones == neutral
            and self._highlights == neutral
        ):
            return image
        if _is_gray(image.format):
            return image

        color, alpha = unpack_channels_float(image[...], image.format)
        rgb = _to_rgb_order(color, image.format)
        lum = (
            0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
        )[..., None]

        # Pesos suaves sobre luminância inspirados no GIMP/Photoshop Color Balance
        w_sh = np.clip(1.0 - lum * 2.0, 0.0, 1.0)
        w_hi = np.clip((lum - 0.5) * 2.0, 0.0, 1.0)
        w_mid = np.clip(1.0 - np.abs(lum - 0.5) * 2.0, 0.0, 1.0)

        sh = np.array(self._shadows, dtype=np.float32).reshape(1, 1, 3)
        mid = np.array(self._midtones, dtype=np.float32).reshape(1, 1, 3)
        hi = np.array(self._highlights, dtype=np.float32).reshape(1, 1, 3)

        delta = (w_sh * sh + w_mid * mid + w_hi * hi) * 0.5
        out_rgb = np.clip(rgb + delta, 0.0, 1.0)

        if self._preserve_luminosity:
            new_lum = (
                0.299 * out_rgb[..., 0]
                + 0.587 * out_rgb[..., 1]
                + 0.114 * out_rgb[..., 2]
            )[..., None]
            out_rgb = np.clip(out_rgb + (lum - new_lum), 0.0, 1.0)

        out_color = _from_rgb_order(out_rgb, image.format)
        return Image(
            pack_channels_float(out_color, alpha, image.format, image.dtype),
            image.format,
        )

    def merge(self, other: Effect, matrix: np.ndarray) -> Effect | None:
        return None


class SharpenEffect(Effect):
    """Nitidez via Unsharp Mask com raio adaptável à escala da matriz de renderização."""

    def __init__(
        self,
        amount: float = 1.0,
        radius: float = 1.5,
        threshold: float = 0.0,
        visible: bool = True,
        name: str = "SharpenEffect",
    ) -> None:
        super().__init__(visible=visible, name=name)
        self.amount = amount
        self.radius = radius
        self.threshold = threshold

    @property
    def amount(self) -> float:
        return self._amount

    @amount.setter
    def amount(self, value: float) -> None:
        self._amount = max(0.0, float(value))

    @property
    def radius(self) -> float:
        return self._radius

    @radius.setter
    def radius(self, value: float) -> None:
        r = float(value)
        if r <= 0.0:
            raise ValueError(f"radius must be positive, got {r}.")
        self._radius = r

    @property
    def threshold(self) -> float:
        return self._threshold

    @threshold.setter
    def threshold(self, value: float) -> None:
        self._threshold = float(np.clip(value, 0.0, 1.0))

    def cache_state(self) -> dict[str, Any]:
        return {
            "visible": self.visible,
            "amount": self._amount,
            "radius": self._radius,
            "threshold": self._threshold,
        }

    def get_padding(
        self, matrix: np.ndarray | None = None
    ) -> tuple[int, int, int, int]:
        return (0, 0, 0, 0)

    def apply(self, image: Image, matrix: np.ndarray) -> Image:
        if not self.visible or self._amount <= 0.0:
            return image

        color, alpha = unpack_channels_float(image[...], image.format)
        eff_sigma = min(64.0, max(0.1, self._radius * _matrix_uniform_scale(matrix)))
        if image.format.has_alpha:
            premul = color * alpha[..., None]
            blurred_premul = cv2.GaussianBlur(
                premul,
                (0, 0),
                sigmaX=eff_sigma,
                sigmaY=eff_sigma,
                borderType=cv2.BORDER_REFLECT_101,
            )
            if blurred_premul.ndim == 2 and color.ndim == 3:
                blurred_premul = blurred_premul[..., None]
            blurred_alpha = cv2.GaussianBlur(
                alpha,
                (0, 0),
                sigmaX=eff_sigma,
                sigmaY=eff_sigma,
                borderType=cv2.BORDER_REFLECT_101,
            )[..., None]
            safe_a = np.where(blurred_alpha > 1e-6, blurred_alpha, 1.0)
            blurred = np.where(blurred_alpha > 1e-6, blurred_premul / safe_a, color)
        else:
            blurred = cv2.GaussianBlur(
                color,
                (0, 0),
                sigmaX=eff_sigma,
                sigmaY=eff_sigma,
                borderType=cv2.BORDER_REFLECT_101,
            )
            if blurred.ndim == 2 and color.ndim == 3:
                blurred = blurred[..., None]

        diff = color - blurred
        if self._threshold > 0.0:
            diff = np.where(np.abs(diff) >= self._threshold, diff, 0.0)
        out = np.clip(color + diff * self._amount, 0.0, 1.0)
        return Image(
            pack_channels_float(out, alpha, image.format, image.dtype),
            image.format,
        )

    def merge(self, other: Effect, matrix: np.ndarray) -> Effect | None:
        return None


class InvertEffect(Effect):
    """Inverte os canais de cor preservando o canal alfa."""

    def __init__(
        self,
        strength: float = 1.0,
        visible: bool = True,
        name: str = "InvertEffect",
    ) -> None:
        super().__init__(visible=visible, name=name)
        self.strength = strength

    @property
    def strength(self) -> float:
        return self._strength

    @strength.setter
    def strength(self, value: float) -> None:
        self._strength = float(np.clip(value, 0.0, 1.0))

    def cache_state(self) -> dict[str, Any]:
        return {
            "visible": self.visible,
            "strength": self._strength,
        }

    def get_padding(
        self, matrix: np.ndarray | None = None
    ) -> tuple[int, int, int, int]:
        return (0, 0, 0, 0)

    def apply(self, image: Image, matrix: np.ndarray) -> Image:
        if not self.visible or self._strength <= 0.0:
            return image
        color, alpha = unpack_channels_float(image[...], image.format)
        inverted = 1.0 - color
        out = color * (1.0 - self._strength) + inverted * self._strength
        return Image(
            pack_channels_float(out, alpha, image.format, image.dtype),
            image.format,
        )

    def merge(self, other: Effect, matrix: np.ndarray) -> Effect | None:
        return None


class ThresholdEffect(Effect):
    """Binariza a imagem por luminância Rec.601 em relação a um limiar [0, 1]."""

    def __init__(
        self,
        level: float = 0.5,
        visible: bool = True,
        name: str = "ThresholdEffect",
    ) -> None:
        super().__init__(visible=visible, name=name)
        self.level = level

    @property
    def level(self) -> float:
        return self._level

    @level.setter
    def level(self, value: float) -> None:
        self._level = float(np.clip(value, 0.0, 1.0))

    def cache_state(self) -> dict[str, Any]:
        return {
            "visible": self.visible,
            "level": self._level,
        }

    def get_padding(
        self, matrix: np.ndarray | None = None
    ) -> tuple[int, int, int, int]:
        return (0, 0, 0, 0)

    def apply(self, image: Image, matrix: np.ndarray) -> Image:
        if not self.visible:
            return image
        color, alpha = unpack_channels_float(image[...], image.format)
        lum = _luminance(color, image.format)
        binary = (lum >= self._level).astype(np.float32)
        out = np.repeat(binary[..., None], color.shape[2], axis=2)
        return Image(
            pack_channels_float(out, alpha, image.format, image.dtype),
            image.format,
        )

    def merge(self, other: Effect, matrix: np.ndarray) -> Effect | None:
        return None
