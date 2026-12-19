from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from anicrop.color import (
    ColorLike,
    ColorRGBA,
    cast_to_dtype,
    color_rgba_to_format_float,
    dtype_max_value,
    normalize_color_rgba,
)
from anicrop.effect import Effect
from anicrop.enums import ImageFormat, StrokePosition
from anicrop.gradient import Gradient
from anicrop.image import Image

OffsetLike = tuple[float, float]


def _normalize_offset(offset: OffsetLike) -> tuple[float, float]:
    """Normaliza deslocamento 2D para tupla de floats (dx, dy)."""
    if len(offset) != 2:
        raise ValueError(
            f"Offset deve ter 2 componentes (dx, dy), recebido {len(offset)}."
        )
    return (float(offset[0]), float(offset[1]))


def _matrix_axes_scale(matrix: np.ndarray | None) -> tuple[float, float]:
    """Extrai as escalas nos eixos locais X e Y da matriz 3x3 (1.0, 1.0 se None)."""
    if matrix is None:
        return (1.0, 1.0)
    sx = math.hypot(float(matrix[0, 0]), float(matrix[1, 0]))
    sy = math.hypot(float(matrix[0, 1]), float(matrix[1, 1]))
    return (sx, sy)


def _matrix_uniform_scale(matrix: np.ndarray | None) -> float:
    """Retorna a média geométrica das escalas X e Y da matriz."""
    sx, sy = _matrix_axes_scale(matrix)
    return math.sqrt(sx * sy)


def _matrix_max_scale(matrix: np.ndarray | None) -> float:
    """Retorna a maior escala entre os eixos X e Y da matriz."""
    sx, sy = _matrix_axes_scale(matrix)
    return max(sx, sy)


def _resolve_shadow_offset(
    offset: tuple[float, float],
    matrix: np.ndarray | None,
    global_light: bool,
) -> tuple[float, float]:
    """Resolve deslocamento da sombra conforme luz global (fixa na tela) ou local (gira com camada)."""
    dx, dy = offset
    if matrix is None:
        return (dx, dy)
    if global_light:
        scale = _matrix_uniform_scale(matrix)
        return (dx * scale, dy * scale)
    return (
        float(matrix[0, 0]) * dx + float(matrix[0, 1]) * dy,
        float(matrix[1, 0]) * dx + float(matrix[1, 1]) * dy,
    )


def _unpack_image(image: Image) -> tuple[np.ndarray, np.ndarray]:
    """Extrai cor em straight alpha float32 [0, 1] e canal alfa 2D float32 [0, 1]."""
    data = image[...]
    max_val = dtype_max_value(data.dtype)
    data_f = data.astype(np.float32) / max_val
    h, w = data_f.shape[:2]

    if image.format.has_alpha:
        color = data_f[..., :-1]
        alpha = np.clip(data_f[..., -1], 0.0, 1.0)
        if image.format.is_premultiplied:
            safe_a = np.where(alpha[..., None] > 1e-7, alpha[..., None], 1.0)
            color = np.where(alpha[..., None] > 1e-7, color / safe_a, 0.0)
        return np.clip(color, 0.0, 1.0), alpha

    if image.format == ImageFormat.RGBX:
        color = data_f[..., :3]
    else:
        color = data_f
    alpha = np.ones((h, w), dtype=np.float32)
    return np.clip(color, 0.0, 1.0), alpha


def _pack_image(
    color_straight_f32: np.ndarray,
    alpha_f32: np.ndarray,
    fmt: ImageFormat,
    dtype: np.dtype,
) -> Image:
    """Empacota cor straight alpha [0, 1] e alfa [0, 1] no formato e dtype desejados."""
    max_val = dtype_max_value(dtype)
    alpha_c = np.clip(alpha_f32, 0.0, 1.0)
    color_c = np.clip(color_straight_f32, 0.0, 1.0)

    if fmt.has_alpha:
        if fmt.is_premultiplied:
            color_c = color_c * alpha_c[..., None]
        combined = np.concatenate([color_c, alpha_c[..., None]], axis=2)
    elif fmt == ImageFormat.RGBX:
        ones = np.ones((*alpha_c.shape, 1), dtype=np.float32)
        combined = np.concatenate([color_c, ones], axis=2)
    else:
        combined = color_c

    if np.issubdtype(dtype, np.floating):
        arr = cast_to_dtype(combined, dtype)
    else:
        arr = cast_to_dtype(combined * max_val, dtype)
    return Image(arr, fmt)


def _porter_duff_over(
    top_c: np.ndarray,
    top_a: np.ndarray,
    bot_c: np.ndarray,
    bot_a: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compõe top sobre bot usando Porter-Duff source-over em straight alpha float32."""
    ta = top_a[..., None]
    ba = bot_a[..., None]
    inv_ta = 1.0 - top_a
    out_a = top_a + bot_a * inv_ta
    out_premul = top_c * ta + bot_c * (ba * (1.0 - ta))
    safe_a = np.where(out_a[..., None] > 1e-7, out_a[..., None], 1.0)
    out_c = np.where(out_a[..., None] > 1e-7, out_premul / safe_a, 0.0)
    return out_c, out_a


def _compute_alpha_sdf(alpha_f32: np.ndarray, pad_border: bool = False) -> np.ndarray:
    """Calcula campo de distância assinado (SDF) com refinamento subpixel na fronteira do alfa."""
    a_work = (
        np.pad(alpha_f32, 1, mode="constant", constant_values=0.0)
        if pad_border
        else alpha_f32
    )
    inside = (a_work >= 0.5).astype(np.uint8)
    has_inside = bool(np.any(inside))
    has_outside = bool(np.any(inside == 0))

    if not has_inside:
        result = np.full(alpha_f32.shape, 1e6, dtype=np.float32)
        return result
    if not has_outside:
        result = np.full(alpha_f32.shape, -1e6, dtype=np.float32)
        return result

    dist_out = cv2.distanceTransform(1 - inside, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    dist_in = cv2.distanceTransform(inside, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    sdf = np.where(inside > 0, -(dist_in - 0.5), dist_out - 0.5)

    boundary = ((inside > 0) & (dist_in <= 1.5)) | ((inside == 0) & (dist_out <= 1.5))
    aa = boundary & (a_work > 0.0) & (a_work < 1.0)
    sdf = np.where(aa, 0.5 - a_work, sdf).astype(np.float32)

    if pad_border:
        return sdf[1:-1, 1:-1]
    return sdf


def _shift_alpha(alpha_f32: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Desloca mapa de alfa 2D com fast-path exato para deslocamentos inteiros e bilinear para subpixel."""
    if abs(dx) <= 1e-6 and abs(dy) <= 1e-6:
        return alpha_f32

    h, w = alpha_f32.shape
    if abs(dx - round(dx)) <= 1e-5 and abs(dy - round(dy)) <= 1e-5:
        ix = int(round(dx))
        iy = int(round(dy))
        out = np.zeros((h, w), dtype=np.float32)
        if abs(ix) >= w or abs(iy) >= h:
            return out
        src_x0 = max(0, -ix)
        src_x1 = min(w, w - ix)
        src_y0 = max(0, -iy)
        src_y1 = min(h, h - iy)
        dst_x0 = max(0, ix)
        dst_x1 = dst_x0 + (src_x1 - src_x0)
        dst_y0 = max(0, iy)
        dst_y1 = dst_y0 + (src_y1 - src_y0)
        out[dst_y0:dst_y1, dst_x0:dst_x1] = alpha_f32[src_y0:src_y1, src_x0:src_x1]
        return out

    mat = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
    return cv2.warpAffine(
        alpha_f32,
        mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )


def _blur_alpha(alpha_f32: np.ndarray, sigma_x: float, sigma_y: float) -> np.ndarray:
    """Aplica desfoque Gaussiano 2D ao mapa de alfa com borda transparente."""
    if sigma_x <= 1e-6 and sigma_y <= 1e-6:
        return alpha_f32

    if abs(sigma_x - sigma_y) < 1e-4 and sigma_x > 0.0:
        return cv2.GaussianBlur(
            alpha_f32,
            (0, 0),
            sigmaX=sigma_x,
            sigmaY=sigma_y,
            borderType=cv2.BORDER_CONSTANT,
        )

    out = alpha_f32
    if sigma_x > 1e-6:
        kx = max(3, int(math.ceil(sigma_x * 6.0)) + 1) | 1
        out = cv2.GaussianBlur(
            out,
            (kx, 1),
            sigmaX=sigma_x,
            sigmaY=0.0,
            borderType=cv2.BORDER_CONSTANT,
        )
    if sigma_y > 1e-6:
        ky = max(3, int(math.ceil(sigma_y * 6.0)) + 1) | 1
        out = cv2.GaussianBlur(
            out,
            (1, ky),
            sigmaX=0.0,
            sigmaY=sigma_y,
            borderType=cv2.BORDER_CONSTANT,
        )
    return out


def _apply_shadow_or_glow(
    image: Image,
    offset: tuple[float, float],
    sigma_x: float,
    sigma_y: float,
    spread: float,
    color_rgba: ColorRGBA,
    opacity: float,
    knockout: bool,
) -> Image:
    """Executa o pipeline compartilhado de sombra projetada e brilho externo."""
    src_c, src_a = _unpack_image(image)
    color_vec, color_alpha = color_rgba_to_format_float(color_rgba, image.format)

    shadow_a = src_a
    if spread > 1e-6:
        sdf = _compute_alpha_sdf(src_a, pad_border=False)
        expanded = np.clip(spread + 0.5 - sdf, 0.0, 1.0)
        shadow_a = np.maximum(shadow_a, expanded)

    shadow_a = _shift_alpha(shadow_a, offset[0], offset[1])
    shadow_a = _blur_alpha(shadow_a, sigma_x, sigma_y)
    shadow_a = np.clip(shadow_a * (color_alpha * opacity), 0.0, 1.0)

    if knockout:
        shadow_a = shadow_a * (1.0 - src_a)

    out_c, out_a = _porter_duff_over(src_c, src_a, color_vec, shadow_a)
    return _pack_image(out_c, out_a, image.format.with_alpha, image.dtype)


class StrokeEffect(Effect):
    """Contorno vetorial anti-aliased por SDF em relação à silhueta alfa da camada."""

    def __init__(
        self,
        width: float = 3.0,
        color: ColorLike = (0, 0, 0, 255),
        position: StrokePosition = StrokePosition.OUTSIDE,
        opacity: float = 1.0,
        visible: bool = True,
        name: str = "StrokeEffect",
    ) -> None:
        super().__init__(visible=visible, name=name)
        self.width = width
        self.color = color
        self.position = position
        self.opacity = opacity

    @property
    def width(self) -> float:
        return self._width

    @width.setter
    def width(self, value: float) -> None:
        self._width = max(0.0, float(value))

    @property
    def color(self) -> ColorRGBA:
        return self._color

    @color.setter
    def color(self, value: ColorLike) -> None:
        self._color = normalize_color_rgba(value)

    @property
    def position(self) -> StrokePosition:
        return self._position

    @position.setter
    def position(self, value: StrokePosition) -> None:
        self._position = StrokePosition(value)

    @property
    def opacity(self) -> float:
        return self._opacity

    @opacity.setter
    def opacity(self, value: float) -> None:
        self._opacity = float(np.clip(value, 0.0, 1.0))

    def cache_state(self) -> dict[str, Any]:
        """Retorna estado observável para cache incremental."""
        return {
            "visible": self.visible,
            "width": self._width,
            "color": self._color,
            "position": self._position,
            "opacity": self._opacity,
        }

    def get_padding(
        self, matrix: np.ndarray | None = None
    ) -> tuple[int, int, int, int]:
        """Calcula margem extra necessária para o contorno fora da silhueta."""
        if not self.visible or self._width <= 0.0 or self._opacity <= 0.0:
            return (0, 0, 0, 0)
        if self._position == StrokePosition.INSIDE:
            return (0, 0, 0, 0)

        scale = _matrix_max_scale(matrix)
        half_factor = 0.5 if self._position == StrokePosition.CENTER else 1.0
        pad = int(math.ceil(self._width * half_factor * scale)) + 2
        return (pad, pad, pad, pad)

    def apply(self, image: Image, matrix: np.ndarray) -> Image:
        """Aplica o contorno SDF preservando anti-aliasing subpixel."""
        if not self.visible or self._width <= 0.0 or self._opacity <= 0.0:
            return image

        eff_w = self._width * _matrix_uniform_scale(matrix)
        if eff_w <= 1e-6:
            return image

        src_c, src_a = _unpack_image(image)
        color_vec, color_alpha = color_rgba_to_format_float(self._color, image.format)
        eff_opacity = color_alpha * self._opacity

        if self._position == StrokePosition.OUTSIDE:
            sdf = _compute_alpha_sdf(src_a, pad_border=False)
            stroke_cov = np.clip(eff_w + 0.5 - sdf, 0.0, 1.0)
            stroke_a = stroke_cov * eff_opacity
            out_c, out_a = _porter_duff_over(src_c, src_a, color_vec, stroke_a)
            return _pack_image(out_c, out_a, image.format.with_alpha, image.dtype)

        if self._position == StrokePosition.INSIDE:
            sdf = _compute_alpha_sdf(src_a, pad_border=True)
            stroke_cov = np.clip(eff_w + 0.5 + sdf, 0.0, 1.0)
            ec = (stroke_cov * eff_opacity)[..., None]
            out_c = src_c * (1.0 - ec) + color_vec * ec
            return _pack_image(out_c, src_a, image.format, image.dtype)

        sdf = _compute_alpha_sdf(src_a, pad_border=True)
        stroke_cov = np.clip(eff_w * 0.5 + 0.5 - np.abs(sdf), 0.0, 1.0)
        stroke_a = stroke_cov * eff_opacity
        out_c, out_a = _porter_duff_over(color_vec, stroke_a, src_c, src_a)
        return _pack_image(out_c, out_a, image.format.with_alpha, image.dtype)

    def merge(self, other: Effect, matrix: np.ndarray) -> Effect | None:
        return None


class DropShadowEffect(Effect):
    """Sombra projetada com deslocamento, spread via SDF, blur Gaussiano e opção de luz global."""

    def __init__(
        self,
        offset: OffsetLike = (8.0, 8.0),
        blur: float = 6.0,
        spread: float = 0.0,
        color: ColorLike = (0, 0, 0, 255),
        opacity: float = 0.6,
        knockout: bool = False,
        global_light: bool = True,
        visible: bool = True,
        name: str = "DropShadowEffect",
    ) -> None:
        super().__init__(visible=visible, name=name)
        self.offset = offset
        self.blur = blur
        self.spread = spread
        self.color = color
        self.opacity = opacity
        self.knockout = knockout
        self.global_light = global_light

    @property
    def offset(self) -> tuple[float, float]:
        return self._offset

    @offset.setter
    def offset(self, value: OffsetLike) -> None:
        self._offset = _normalize_offset(value)

    @property
    def blur(self) -> float:
        return self._blur

    @blur.setter
    def blur(self, value: float) -> None:
        self._blur = max(0.0, float(value))

    @property
    def spread(self) -> float:
        return self._spread

    @spread.setter
    def spread(self, value: float) -> None:
        self._spread = max(0.0, float(value))

    @property
    def color(self) -> ColorRGBA:
        return self._color

    @color.setter
    def color(self, value: ColorLike) -> None:
        self._color = normalize_color_rgba(value)

    @property
    def opacity(self) -> float:
        return self._opacity

    @opacity.setter
    def opacity(self, value: float) -> None:
        self._opacity = float(np.clip(value, 0.0, 1.0))

    @property
    def knockout(self) -> bool:
        return self._knockout

    @knockout.setter
    def knockout(self, value: bool) -> None:
        self._knockout = bool(value)

    @property
    def global_light(self) -> bool:
        return self._global_light

    @global_light.setter
    def global_light(self, value: bool) -> None:
        self._global_light = bool(value)

    def cache_state(self) -> dict[str, Any]:
        """Retorna estado observável para cache incremental."""
        return {
            "visible": self.visible,
            "offset": self._offset,
            "blur": self._blur,
            "spread": self._spread,
            "color": self._color,
            "opacity": self._opacity,
            "knockout": self._knockout,
            "global_light": self._global_light,
        }

    def get_padding(
        self, matrix: np.ndarray | None = None
    ) -> tuple[int, int, int, int]:
        """Calcula margem assimétrica (top, right, bottom, left) acomodando offset, spread e blur."""
        if not self.visible or self._opacity <= 0.0:
            return (0, 0, 0, 0)

        eff_dx, eff_dy = _resolve_shadow_offset(
            self._offset, matrix, self._global_light
        )
        if self._global_light:
            sx = sy = _matrix_uniform_scale(matrix)
        else:
            sx, sy = _matrix_axes_scale(matrix)

        spread_pad = (
            int(math.ceil(self._spread * max(sx, sy))) + 2
            if self._spread > 0.0
            else 0
        )
        blur_x = int(math.ceil(self._blur * sx * 3.0)) if self._blur > 0.0 else 0
        blur_y = int(math.ceil(self._blur * sy * 3.0)) if self._blur > 0.0 else 0

        pad_t = max(0, int(math.ceil(round(-eff_dy, 6))) + spread_pad + blur_y)
        pad_r = max(0, int(math.ceil(round(eff_dx, 6))) + spread_pad + blur_x)
        pad_b = max(0, int(math.ceil(round(eff_dy, 6))) + spread_pad + blur_y)
        pad_l = max(0, int(math.ceil(round(-eff_dx, 6))) + spread_pad + blur_x)
        return (pad_t, pad_r, pad_b, pad_l)

    def apply(self, image: Image, matrix: np.ndarray) -> Image:
        """Renderiza a sombra projetada atrás da camada original."""
        if not self.visible or self._opacity <= 0.0:
            return image

        eff_offset = _resolve_shadow_offset(self._offset, matrix, self._global_light)
        if self._global_light:
            sx = sy = _matrix_uniform_scale(matrix)
        else:
            sx, sy = _matrix_axes_scale(matrix)

        eff_spread = self._spread * max(sx, sy)
        return _apply_shadow_or_glow(
            image=image,
            offset=eff_offset,
            sigma_x=self._blur * sx,
            sigma_y=self._blur * sy,
            spread=eff_spread,
            color_rgba=self._color,
            opacity=self._opacity,
            knockout=self._knockout,
        )

    def merge(self, other: Effect, matrix: np.ndarray) -> Effect | None:
        return None


class OuterGlowEffect(Effect):
    """Brilho externo simétrico em volta da silhueta alfa com spread via SDF e blur Gaussiano."""

    def __init__(
        self,
        blur: float = 8.0,
        spread: float = 0.0,
        color: ColorLike = (255, 255, 180, 255),
        opacity: float = 0.75,
        knockout: bool = False,
        visible: bool = True,
        name: str = "OuterGlowEffect",
    ) -> None:
        super().__init__(visible=visible, name=name)
        self.blur = blur
        self.spread = spread
        self.color = color
        self.opacity = opacity
        self.knockout = knockout

    @property
    def blur(self) -> float:
        return self._blur

    @blur.setter
    def blur(self, value: float) -> None:
        self._blur = max(0.0, float(value))

    @property
    def spread(self) -> float:
        return self._spread

    @spread.setter
    def spread(self, value: float) -> None:
        self._spread = max(0.0, float(value))

    @property
    def color(self) -> ColorRGBA:
        return self._color

    @color.setter
    def color(self, value: ColorLike) -> None:
        self._color = normalize_color_rgba(value)

    @property
    def opacity(self) -> float:
        return self._opacity

    @opacity.setter
    def opacity(self, value: float) -> None:
        self._opacity = float(np.clip(value, 0.0, 1.0))

    @property
    def knockout(self) -> bool:
        return self._knockout

    @knockout.setter
    def knockout(self, value: bool) -> None:
        self._knockout = bool(value)

    def cache_state(self) -> dict[str, Any]:
        """Retorna estado observável para cache incremental."""
        return {
            "visible": self.visible,
            "blur": self._blur,
            "spread": self._spread,
            "color": self._color,
            "opacity": self._opacity,
            "knockout": self._knockout,
        }

    def get_padding(
        self, matrix: np.ndarray | None = None
    ) -> tuple[int, int, int, int]:
        """Calcula margem simétrica nos 4 lados para o brilho externo."""
        if not self.visible or self._opacity <= 0.0:
            return (0, 0, 0, 0)

        sx, sy = _matrix_axes_scale(matrix)
        spread_pad = (
            int(math.ceil(self._spread * max(sx, sy))) + 2
            if self._spread > 0.0
            else 0
        )
        blur_x = int(math.ceil(self._blur * sx * 3.0)) if self._blur > 0.0 else 0
        blur_y = int(math.ceil(self._blur * sy * 3.0)) if self._blur > 0.0 else 0
        pad_x = spread_pad + blur_x
        pad_y = spread_pad + blur_y
        return (pad_y, pad_x, pad_y, pad_x)

    def apply(self, image: Image, matrix: np.ndarray) -> Image:
        """Renderiza o brilho externo atrás da camada original."""
        if not self.visible or self._opacity <= 0.0:
            return image

        sx, sy = _matrix_axes_scale(matrix)
        eff_spread = self._spread * max(sx, sy)
        return _apply_shadow_or_glow(
            image=image,
            offset=(0.0, 0.0),
            sigma_x=self._blur * sx,
            sigma_y=self._blur * sy,
            spread=eff_spread,
            color_rgba=self._color,
            opacity=self._opacity,
            knockout=self._knockout,
        )

    def merge(self, other: Effect, matrix: np.ndarray) -> Effect | None:
        return None


def _rgb_float_to_format(rgb_f32: np.ndarray, fmt: ImageFormat) -> np.ndarray:
    """Converte um buffer RGB float32 [0, 1] (H, W, 3) para o espaço de canais de fmt."""
    if fmt in (ImageFormat.BGRA, ImageFormat.BGR):
        return rgb_f32[..., ::-1]
    if fmt in (ImageFormat.GRAY, ImageFormat.GRAY_ALPHA):
        luma = (
            0.299 * rgb_f32[..., 0]
            + 0.587 * rgb_f32[..., 1]
            + 0.114 * rgb_f32[..., 2]
        )
        return luma[..., None]
    if fmt in (ImageFormat.CMYK, ImageFormat.CMYK_ALPHA):
        max_c = np.max(rgb_f32, axis=2)
        k = 1.0 - max_c
        denom = np.where(max_c > 1e-7, max_c, 1.0)
        c = np.where(max_c > 1e-7, (1.0 - rgb_f32[..., 0] - k) / denom, 0.0)
        m = np.where(max_c > 1e-7, (1.0 - rgb_f32[..., 1] - k) / denom, 0.0)
        y = np.where(max_c > 1e-7, (1.0 - rgb_f32[..., 2] - k) / denom, 0.0)
        return np.stack([c, m, y, k], axis=2).astype(np.float32)
    return rgb_f32


class GradientOverlayEffect(Effect):
    """Sobrepõe um Gradient sobre a silhueta alfa da camada preservando formato e dtype."""

    def __init__(
        self,
        gradient: Gradient,
        opacity: float = 1.0,
        visible: bool = True,
        name: str = "GradientOverlayEffect",
    ) -> None:
        super().__init__(visible=visible, name=name)
        self.gradient = gradient
        self.opacity = opacity

    @property
    def gradient(self) -> Gradient:
        return self._gradient

    @gradient.setter
    def gradient(self, value: Gradient) -> None:
        if not isinstance(value, Gradient):
            raise TypeError(f"Expected Gradient, got {type(value).__name__}")
        self._gradient = value

    @property
    def opacity(self) -> float:
        return self._opacity

    @opacity.setter
    def opacity(self, value: float) -> None:
        self._opacity = float(np.clip(value, 0.0, 1.0))

    def cache_state(self) -> dict[str, Any]:
        """Retorna estado observável para invalidação automática no LayerCache."""
        return {
            "visible": self.visible,
            "gradient": self._gradient.cache_state(),
            "opacity": self._opacity,
        }

    def get_padding(
        self, matrix: np.ndarray | None = None
    ) -> tuple[int, int, int, int]:
        return (0, 0, 0, 0)

    def apply(self, image: Image, matrix: np.ndarray) -> Image:
        """Aplica o gradiente em source-atop preservando o canal alfa original."""
        if not self.visible or self._opacity <= 0.0:
            return image

        src_c, src_a = _unpack_image(image)
        grad_rgb, grad_a = self._gradient.sample_rgba_float(image.width, image.height)
        grad_c = _rgb_float_to_format(grad_rgb, image.format)
        mix = np.clip(grad_a * self._opacity, 0.0, 1.0)[..., None]
        out_c = src_c * (1.0 - mix) + grad_c * mix
        return _pack_image(out_c, src_a, image.format, image.dtype)

    def merge(self, other: Effect, matrix: np.ndarray) -> Effect | None:
        return None
