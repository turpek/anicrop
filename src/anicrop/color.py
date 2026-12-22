from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np

from anicrop.enums import ImageFormat

try:
    from anicrop.native.color import (  # type: ignore[import-untyped,import-not-found]
        prgba_to_rgb as _cy_prgba_to_rgb,
    )
    from anicrop.native.color import (
        prgba_to_rgba as _cy_prgba_to_rgba,
    )
    from anicrop.native.color import (
        prgba_to_rgbx as _cy_prgba_to_rgbx,
    )
    from anicrop.native.color import (
        rgb_to_rgbx as _cy_rgb_to_rgbx,
    )
    from anicrop.native.color import (
        rgba_to_prgba as _cy_rgba_to_prgba,
    )
    from anicrop.native.color import (
        rgbx_to_rgb as _cy_rgbx_to_rgb,
    )

    _HAS_CY_COLOR = True
except ImportError:
    _cy_rgba_to_prgba = None
    _cy_prgba_to_rgba = None
    _cy_rgb_to_rgbx = None
    _cy_rgbx_to_rgb = None
    _cy_prgba_to_rgb = None
    _cy_prgba_to_rgbx = None
    _HAS_CY_COLOR = False

# =========================================================================
# Estratégias Atômicas de Conversão de Formatos
# =========================================================================


def _is_row_contiguous(arr: np.ndarray) -> bool:
    """Retorna True se cada linha de um array 3D for contígua em memória."""
    if arr.ndim != 3:
        return False
    itemsize = arr.itemsize
    w, ch = arr.shape[1], arr.shape[2]
    return (ch <= 1 or arr.strides[2] == itemsize) and (
        w <= 1 or arr.strides[1] == ch * itemsize
    )


def _ensure_row_contiguous_readonly(arr: np.ndarray) -> np.ndarray:
    """Retorna a própria view se for contígua por linha, ou uma cópia C-contígua caso contrário."""
    return arr if _is_row_contiguous(arr) else np.ascontiguousarray(arr)


def dtype_max_value(dtype: np.dtype) -> float:
    """Retorna o valor máximo nominal do espaço de cor para o dtype informado."""
    if np.issubdtype(dtype, np.floating):
        return 1.0
    if dtype == np.uint16:
        return 65535.0
    return 255.0


def opaque_alpha_for_dtype(dtype: np.dtype) -> int | float:
    """Retorna o valor de alfa totalmente opaco compatível com o dtype."""
    if np.issubdtype(dtype, np.floating):
        return 1.0
    if dtype == np.uint16:
        return 65535
    return 255


def cast_to_dtype(arr: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """Normaliza com clip (e arredondamento para inteiros) convertendo para o dtype alvo."""
    if np.issubdtype(dtype, np.floating):
        return np.clip(arr, 0.0, 1.0).astype(dtype)
    max_val = dtype_max_value(dtype)
    return np.clip(np.round(arr), 0.0, max_val).astype(dtype)


ColorRGBA = tuple[int, int, int, int]
ColorLike = tuple[int, int, int] | ColorRGBA


def normalize_color_rgba(color: ColorLike) -> ColorRGBA:
    """Normaliza tupla RGB ou RGBA para RGBA 8-bit com valores clampados em [0, 255]."""
    if len(color) == 3:
        r, g, b = color
        a = 255
    elif len(color) == 4:
        r, g, b, a = color
    else:
        raise ValueError(
            f"Cor deve ter 3 (RGB) ou 4 (RGBA) componentes, recebido {len(color)}."
        )
    return (
        max(0, min(255, int(r))),
        max(0, min(255, int(g))),
        max(0, min(255, int(b))),
        max(0, min(255, int(a))),
    )


def color_rgba_to_format_float(
    color_rgba: ColorRGBA, fmt: ImageFormat
) -> tuple[np.ndarray, float]:
    """Converte cor RGBA uint8 para vetor float32 [0, 1] compatível com fmt e alfa normalizado."""
    r = color_rgba[0] / 255.0
    g = color_rgba[1] / 255.0
    b = color_rgba[2] / 255.0
    a = color_rgba[3] / 255.0

    if fmt in (ImageFormat.BGRA, ImageFormat.BGR):
        vec = np.array([b, g, r], dtype=np.float32)
    elif fmt in (ImageFormat.GRAY, ImageFormat.GRAY_ALPHA):
        luma = 0.299 * r + 0.587 * g + 0.114 * b
        vec = np.array([luma], dtype=np.float32)
    elif fmt in (ImageFormat.CMYK, ImageFormat.CMYK_ALPHA):
        k = 1.0 - max(r, g, b)
        if k >= 1.0 - 1e-7:
            vec = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        else:
            inv = 1.0 / (1.0 - k)
            vec = np.array(
                [(1.0 - r - k) * inv, (1.0 - g - k) * inv, (1.0 - b - k) * inv, k],
                dtype=np.float32,
            )
    else:
        vec = np.array([r, g, b], dtype=np.float32)

    return vec.reshape(1, 1, -1), float(a)


def unpack_channels_float(
    data: np.ndarray, fmt: ImageFormat, *, clip: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Extrai cor em straight alpha float32 e canal alfa 2D float32 [0, 1]."""
    max_val = dtype_max_value(data.dtype)
    data_f = data.astype(np.float32) / max_val
    h, w = data_f.shape[:2]

    if fmt.has_alpha:
        color = data_f[..., :-1]
        alpha = np.clip(data_f[..., -1], 0.0, 1.0)
        if fmt.is_premultiplied:
            safe_a = np.where(alpha[..., None] > 1e-7, alpha[..., None], 1.0)
            color = np.where(alpha[..., None] > 1e-7, color / safe_a, 0.0)
        return (np.clip(color, 0.0, 1.0) if clip else color), alpha

    if fmt == ImageFormat.RGBX:
        color = data_f[..., :3]
    else:
        color = data_f
    alpha = np.ones((h, w), dtype=np.float32)
    return (np.clip(color, 0.0, 1.0) if clip else color), alpha


def pack_channels_float(
    color_straight_f32: np.ndarray,
    alpha_f32: np.ndarray,
    fmt: ImageFormat,
    dtype: np.dtype,
    *,
    clip: bool = True,
) -> np.ndarray:
    """Empacota cor straight alpha e alfa [0, 1] no formato e dtype desejados."""
    max_val = dtype_max_value(dtype)
    alpha_c = np.clip(alpha_f32, 0.0, 1.0)
    color_c = (
        np.clip(color_straight_f32, 0.0, 1.0)
        if clip or not np.issubdtype(dtype, np.floating)
        else np.maximum(color_straight_f32, 0.0)
    )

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
        if not clip:
            return combined.astype(dtype)
        return cast_to_dtype(combined, dtype)
    return cast_to_dtype(combined * max_val, dtype)


def _rgba_to_prgba(data: np.ndarray) -> np.ndarray:
    """Pré-multiplica os canais RGB pelo canal alfa (RGBA -> PRGBA)."""
    h, w = data.shape[:2]
    dt = data.dtype
    out = np.empty((h, w, 4), dtype=dt)
    if _HAS_CY_COLOR and _cy_rgba_to_prgba is not None and dt == np.uint8:
        _cy_rgba_to_prgba(_ensure_row_contiguous_readonly(data), out)
        return out

    max_val = dtype_max_value(dt)
    alpha = data[..., 3:4].astype(np.float32) / max_val
    rgb_f = data[..., :3].astype(np.float32)
    out[..., :3] = cast_to_dtype(rgb_f * alpha, dt)
    out[..., 3] = data[..., 3]
    return out


def _prgba_to_rgba(data: np.ndarray) -> np.ndarray:
    """Desmultiplica os canais RGB pelo canal alfa (PRGBA -> RGBA)."""
    h, w = data.shape[:2]
    dt = data.dtype
    out = np.empty((h, w, 4), dtype=dt)
    if _HAS_CY_COLOR and _cy_prgba_to_rgba is not None and dt == np.uint8:
        _cy_prgba_to_rgba(_ensure_row_contiguous_readonly(data), out)
        return out

    max_val = dtype_max_value(dt)
    alpha = data[..., 3:4].astype(np.float32)
    safe_alpha = np.where(alpha == 0, 1.0, alpha)
    rgb_f = data[..., :3].astype(np.float32)
    out[..., :3] = cast_to_dtype((rgb_f * max_val) / safe_alpha, dt)
    out[..., 3] = data[..., 3]
    return out


def _rgb_to_rgbx(data: np.ndarray) -> np.ndarray:
    """Adiciona um canal de padding de 32 bits (RGB -> RGBX)."""
    h, w = data.shape[:2]
    dt = data.dtype
    out = np.empty((h, w, 4), dtype=dt)
    if _HAS_CY_COLOR and _cy_rgb_to_rgbx is not None and dt == np.uint8:
        _cy_rgb_to_rgbx(_ensure_row_contiguous_readonly(data), out)
        return out

    out[..., :3] = data[..., :3]
    out[..., 3] = opaque_alpha_for_dtype(dt)
    return out


def _rgbx_to_rgb(data: np.ndarray) -> np.ndarray:
    """Descarta o canal de padding de 32 bits (RGBX -> RGB)."""
    if _HAS_CY_COLOR and _cy_rgbx_to_rgb is not None and data.dtype == np.uint8:
        h, w = data.shape[:2]
        out = np.empty((h, w, 3), dtype=np.uint8)
        _cy_rgbx_to_rgb(_ensure_row_contiguous_readonly(data), out)
        return out

    return np.ascontiguousarray(data[..., :3])


def _rgb_to_rgba(data: np.ndarray) -> np.ndarray:
    """Adiciona um canal alfa totalmente opaco (RGB -> RGBA)."""
    return _rgb_to_rgbx(data)


def _rgba_to_rgb(data: np.ndarray) -> np.ndarray:
    """Descarta o canal alfa (RGBA -> RGB)."""
    return _rgbx_to_rgb(data)


def _rgb_to_prgba(data: np.ndarray) -> np.ndarray:
    """Converte RGB opaco para PRGBA com alfa opaco (RGB -> PRGBA)."""
    return _rgb_to_rgbx(data)


def _prgba_to_rgb(data: np.ndarray) -> np.ndarray:
    """Desmultiplica e descarta o canal alfa (PRGBA -> RGB)."""
    dt = data.dtype
    if _HAS_CY_COLOR and _cy_prgba_to_rgb is not None and dt == np.uint8:
        h, w = data.shape[:2]
        out = np.empty((h, w, 3), dtype=np.uint8)
        _cy_prgba_to_rgb(_ensure_row_contiguous_readonly(data), out)
        return out

    max_val = dtype_max_value(dt)
    alpha = data[..., 3:4].astype(np.float32)
    safe_alpha = np.where(alpha == 0, 1.0, alpha)
    rgb_f = data[..., :3].astype(np.float32)
    return cast_to_dtype((rgb_f * max_val) / safe_alpha, dt)


def _rgbx_to_rgba(data: np.ndarray) -> np.ndarray:
    """Converte RGBX opaco para RGBA definindo o alfa opaco compatível com o dtype (RGBX -> RGBA)."""
    out = data.copy()
    out[..., 3] = opaque_alpha_for_dtype(data.dtype)
    return out


def _rgba_to_rgbx(data: np.ndarray) -> np.ndarray:
    """Converte RGBA para RGBX definindo o 4º canal como padding (RGBA -> RGBX)."""
    out = data.copy()
    out[..., 3] = opaque_alpha_for_dtype(data.dtype)
    return out


def _rgbx_to_prgba(data: np.ndarray) -> np.ndarray:
    """Converte RGBX opaco para PRGBA com alfa opaco (RGBX -> PRGBA)."""
    out = data.copy()
    out[..., 3] = opaque_alpha_for_dtype(data.dtype)
    return out


def _prgba_to_rgbx(data: np.ndarray) -> np.ndarray:
    """Desmultiplica PRGBA e converte para RGBX (PRGBA -> RGBX)."""
    h, w = data.shape[:2]
    dt = data.dtype
    out = np.empty((h, w, 4), dtype=dt)
    if _HAS_CY_COLOR and _cy_prgba_to_rgbx is not None and dt == np.uint8:
        _cy_prgba_to_rgbx(_ensure_row_contiguous_readonly(data), out)
        return out

    max_val = dtype_max_value(dt)
    alpha = data[..., 3:4].astype(np.float32)
    safe_alpha = np.where(alpha == 0, 1.0, alpha)
    rgb_f = data[..., :3].astype(np.float32)
    out[..., :3] = cast_to_dtype((rgb_f * max_val) / safe_alpha, dt)
    out[..., 3] = opaque_alpha_for_dtype(dt)
    return out


def _gray_to_rgb(data: np.ndarray) -> np.ndarray:
    """Expande escala de cinza para 3 canais RGB (GRAY -> RGB)."""
    src = data if data.ndim == 2 else data[..., 0]
    return cv2.cvtColor(src, cv2.COLOR_GRAY2RGB)


def _rgb_to_gray(data: np.ndarray) -> np.ndarray:
    """Converte RGB para escala de cinza com peso perceptivo (RGB -> GRAY)."""
    gray = cv2.cvtColor(data[..., :3], cv2.COLOR_RGB2GRAY)
    return gray[..., np.newaxis]


def _gray_to_rgba(data: np.ndarray) -> np.ndarray:
    """Converte escala de cinza para RGBA com alfa opaco (GRAY -> RGBA)."""
    src = data if data.ndim == 2 else data[..., 0]
    return cv2.cvtColor(src, cv2.COLOR_GRAY2RGBA)


def _rgba_to_gray(data: np.ndarray) -> np.ndarray:
    """Converte RGBA para escala de cinza descartando o alfa (RGBA -> GRAY)."""
    return _rgb_to_gray(data[..., :3])


def _gray_to_prgba(data: np.ndarray) -> np.ndarray:
    """Converte escala de cinza para PRGBA com alfa opaco (GRAY -> PRGBA)."""
    src = data if data.ndim == 2 else data[..., 0]
    return cv2.cvtColor(src, cv2.COLOR_GRAY2RGBA)


def _prgba_to_gray(data: np.ndarray) -> np.ndarray:
    """Desmultiplica PRGBA e converte para escala de cinza (PRGBA -> GRAY)."""
    rgb = _prgba_to_rgb(data)
    return _rgb_to_gray(rgb)


def _gray_to_rgbx(data: np.ndarray) -> np.ndarray:
    """Converte escala de cinza para RGBX (GRAY -> RGBX)."""
    src = data if data.ndim == 2 else data[..., 0]
    return cv2.cvtColor(src, cv2.COLOR_GRAY2RGBA)


def _rgbx_to_gray(data: np.ndarray) -> np.ndarray:
    """Converte RGBX para escala de cinza (RGBX -> GRAY)."""
    return _rgb_to_gray(data[..., :3])


def _gray_to_gray_alpha(data: np.ndarray) -> np.ndarray:
    """Adiciona canal alfa opaco a escala de cinza (GRAY -> GRAY_ALPHA)."""
    h, w = data.shape[:2]
    dt = data.dtype
    out = np.empty((h, w, 2), dtype=dt)
    out[..., 0] = data if data.ndim == 2 else data[..., 0]
    out[..., 1] = opaque_alpha_for_dtype(dt)
    return out


def _gray_alpha_to_gray(data: np.ndarray) -> np.ndarray:
    """Descarta o canal alfa da escala de cinza (GRAY_ALPHA -> GRAY)."""
    return np.ascontiguousarray(data[..., 0:1])


def _gray_alpha_to_rgba(data: np.ndarray) -> np.ndarray:
    """Converte GRAY_ALPHA para RGBA preservando o alfa (GRAY_ALPHA -> RGBA)."""
    h, w = data.shape[:2]
    out = np.empty((h, w, 4), dtype=data.dtype)
    out[..., :3] = cv2.cvtColor(data[..., 0], cv2.COLOR_GRAY2RGB)
    out[..., 3] = data[..., 1]
    return out


def _rgba_to_gray_alpha(data: np.ndarray) -> np.ndarray:
    """Converte RGBA para GRAY_ALPHA preservando o alfa (RGBA -> GRAY_ALPHA)."""
    h, w = data.shape[:2]
    out = np.empty((h, w, 2), dtype=data.dtype)
    out[..., 0] = cv2.cvtColor(data[..., :3], cv2.COLOR_RGB2GRAY)
    out[..., 1] = data[..., 3]
    return out


def _gray_alpha_to_prgba(data: np.ndarray) -> np.ndarray:
    """Converte GRAY_ALPHA para PRGBA (GRAY_ALPHA -> PRGBA)."""
    h, w = data.shape[:2]
    dt = data.dtype
    max_val = dtype_max_value(dt)
    out = np.empty((h, w, 4), dtype=dt)
    alpha = data[..., 1:2].astype(np.float32) / max_val
    gray_f = data[..., 0:1].astype(np.float32)
    premul_gray = cast_to_dtype(gray_f * alpha, dt)
    out[..., :3] = cv2.cvtColor(premul_gray[..., 0], cv2.COLOR_GRAY2RGB)
    out[..., 3] = data[..., 1]
    return out


def _prgba_to_gray_alpha(data: np.ndarray) -> np.ndarray:
    """Converte PRGBA para GRAY_ALPHA (PRGBA -> GRAY_ALPHA)."""
    rgba = _prgba_to_rgba(data)
    return _rgba_to_gray_alpha(rgba)


def _gray_alpha_to_rgb(data: np.ndarray) -> np.ndarray:
    """Descarta o alfa e expande para RGB (GRAY_ALPHA -> RGB)."""
    return cv2.cvtColor(data[..., 0], cv2.COLOR_GRAY2RGB)


def _rgb_to_gray_alpha(data: np.ndarray) -> np.ndarray:
    """Converte RGB para GRAY_ALPHA com alfa opaco (RGB -> GRAY_ALPHA)."""
    h, w = data.shape[:2]
    dt = data.dtype
    out = np.empty((h, w, 2), dtype=dt)
    out[..., 0] = cv2.cvtColor(data[..., :3], cv2.COLOR_RGB2GRAY)
    out[..., 1] = opaque_alpha_for_dtype(dt)
    return out


def _gray_alpha_to_rgbx(data: np.ndarray) -> np.ndarray:
    """Descarta o alfa e converte para RGBX (GRAY_ALPHA -> RGBX)."""
    src = data[..., 0]
    return cv2.cvtColor(src, cv2.COLOR_GRAY2RGBA)


def _rgbx_to_gray_alpha(data: np.ndarray) -> np.ndarray:
    """Converte RGBX para GRAY_ALPHA com alfa opaco (RGBX -> GRAY_ALPHA)."""
    return _rgb_to_gray_alpha(data[..., :3])


def _bgr_to_rgb(data: np.ndarray) -> np.ndarray:
    """Converte BGR para RGB invertendo a ordem dos canais (BGR -> RGB)."""
    return cv2.cvtColor(data, cv2.COLOR_BGR2RGB)


def _rgb_to_bgr(data: np.ndarray) -> np.ndarray:
    """Converte RGB para BGR invertendo a ordem dos canais (RGB -> BGR)."""
    return cv2.cvtColor(data, cv2.COLOR_RGB2BGR)


def _bgra_to_rgba(data: np.ndarray) -> np.ndarray:
    """Converte BGRA para RGBA invertendo os canais de cor e mantendo o alfa (BGRA -> RGBA)."""
    return cv2.cvtColor(data, cv2.COLOR_BGRA2RGBA)


def _rgba_to_bgra(data: np.ndarray) -> np.ndarray:
    """Converte RGBA para BGRA invertendo os canais de cor e mantendo o alfa (RGBA -> BGRA)."""
    return cv2.cvtColor(data, cv2.COLOR_RGBA2BGRA)


def _bgr_to_bgra(data: np.ndarray) -> np.ndarray:
    """Adiciona um canal alfa totalmente opaco (BGR -> BGRA)."""
    return cv2.cvtColor(data, cv2.COLOR_BGR2BGRA)


def _bgra_to_bgr(data: np.ndarray) -> np.ndarray:
    """Descarta o canal alfa (BGRA -> BGR)."""
    return cv2.cvtColor(data, cv2.COLOR_BGRA2BGR)


def _bgr_to_rgba(data: np.ndarray) -> np.ndarray:
    """Converte BGR para RGBA com canal alfa opaco (BGR -> RGBA)."""
    return cv2.cvtColor(data, cv2.COLOR_BGR2RGBA)


def _rgba_to_bgr(data: np.ndarray) -> np.ndarray:
    """Descarta o canal alfa e converte RGBA para BGR (RGBA -> BGR)."""
    return cv2.cvtColor(data, cv2.COLOR_RGBA2BGR)


def _bgr_to_rgbx(data: np.ndarray) -> np.ndarray:
    """Converte BGR para RGBX com padding de 32 bits (BGR -> RGBX)."""
    return cv2.cvtColor(data, cv2.COLOR_BGR2RGBA)


def _rgbx_to_bgr(data: np.ndarray) -> np.ndarray:
    """Descarta o canal de padding e converte RGBX para BGR (RGBX -> BGR)."""
    return cv2.cvtColor(data, cv2.COLOR_RGBA2BGR)


def _bgr_to_prgba(data: np.ndarray) -> np.ndarray:
    """Converte BGR opaco para PRGBA com alfa opaco (BGR -> PRGBA)."""
    return cv2.cvtColor(data, cv2.COLOR_BGR2RGBA)


def _prgba_to_bgr(data: np.ndarray) -> np.ndarray:
    """Desmultiplica PRGBA e converte para BGR (PRGBA -> BGR)."""
    rgb = _prgba_to_rgb(data)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _bgra_to_rgb(data: np.ndarray) -> np.ndarray:
    """Descarta o canal alfa e converte BGRA para RGB (BGRA -> RGB)."""
    return cv2.cvtColor(data, cv2.COLOR_BGRA2RGB)


def _rgb_to_bgra(data: np.ndarray) -> np.ndarray:
    """Converte RGB para BGRA com canal alfa opaco (RGB -> BGRA)."""
    return cv2.cvtColor(data, cv2.COLOR_RGB2BGRA)


def _bgra_to_rgbx(data: np.ndarray) -> np.ndarray:
    """Converte BGRA para RGBX descartando a opacidade (BGRA -> RGBX)."""
    out = cv2.cvtColor(data, cv2.COLOR_BGRA2RGBA)
    out[..., 3] = opaque_alpha_for_dtype(data.dtype)
    return out


def _rgbx_to_bgra(data: np.ndarray) -> np.ndarray:
    """Converte RGBX para BGRA com alfa opaco (RGBX -> BGRA)."""
    return cv2.cvtColor(data, cv2.COLOR_RGBA2BGRA)


def _bgra_to_prgba(data: np.ndarray) -> np.ndarray:
    """Converte BGRA para PRGBA pre-multiplicando os canais de cor (BGRA -> PRGBA)."""
    rgba = cv2.cvtColor(data, cv2.COLOR_BGRA2RGBA)
    return _rgba_to_prgba(rgba)


def _prgba_to_bgra(data: np.ndarray) -> np.ndarray:
    """Desmultiplica PRGBA e converte para BGRA (PRGBA -> BGRA)."""
    rgba = _prgba_to_rgba(data)
    return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)


def _gray_to_bgr(data: np.ndarray) -> np.ndarray:
    """Expande escala de cinza para 3 canais BGR (GRAY -> BGR)."""
    src = data if data.ndim == 2 else data[..., 0]
    return cv2.cvtColor(src, cv2.COLOR_GRAY2BGR)


def _bgr_to_gray(data: np.ndarray) -> np.ndarray:
    """Converte BGR para escala de cinza com peso perceptivo (BGR -> GRAY)."""
    gray = cv2.cvtColor(data[..., :3], cv2.COLOR_BGR2GRAY)
    return gray[..., np.newaxis]


def _gray_to_bgra(data: np.ndarray) -> np.ndarray:
    """Converte escala de cinza para BGRA com alfa opaco (GRAY -> BGRA)."""
    src = data if data.ndim == 2 else data[..., 0]
    return cv2.cvtColor(src, cv2.COLOR_GRAY2BGRA)


def _bgra_to_gray(data: np.ndarray) -> np.ndarray:
    """Converte BGRA para escala de cinza descartando o alfa (BGRA -> GRAY)."""
    gray = cv2.cvtColor(data, cv2.COLOR_BGRA2GRAY)
    return gray[..., np.newaxis]


def _gray_alpha_to_bgr(data: np.ndarray) -> np.ndarray:
    """Descarta o alfa e expande para BGR (GRAY_ALPHA -> BGR)."""
    return cv2.cvtColor(data[..., 0], cv2.COLOR_GRAY2BGR)


def _bgr_to_gray_alpha(data: np.ndarray) -> np.ndarray:
    """Converte BGR para GRAY_ALPHA com alfa opaco (BGR -> GRAY_ALPHA)."""
    h, w = data.shape[:2]
    dt = data.dtype
    out = np.empty((h, w, 2), dtype=dt)
    out[..., 0] = cv2.cvtColor(data[..., :3], cv2.COLOR_BGR2GRAY)
    out[..., 1] = opaque_alpha_for_dtype(dt)
    return out


def _gray_alpha_to_bgra(data: np.ndarray) -> np.ndarray:
    """Converte GRAY_ALPHA para BGRA preservando o alfa (GRAY_ALPHA -> BGRA)."""
    h, w = data.shape[:2]
    out = np.empty((h, w, 4), dtype=data.dtype)
    out[..., :3] = cv2.cvtColor(data[..., 0], cv2.COLOR_GRAY2BGR)
    out[..., 3] = data[..., 1]
    return out


def _bgra_to_gray_alpha(data: np.ndarray) -> np.ndarray:
    """Converte BGRA para GRAY_ALPHA preservando o alfa (BGRA -> GRAY_ALPHA)."""
    h, w = data.shape[:2]
    out = np.empty((h, w, 2), dtype=data.dtype)
    out[..., 0] = cv2.cvtColor(data[..., :3], cv2.COLOR_BGR2GRAY)
    out[..., 1] = data[..., 3]
    return out


# =========================================================================
# Tabela de Despacho de Conversão de Formatos (Strategy Dispatch Table)
# =========================================================================

FormatConverter = Callable[[np.ndarray], np.ndarray]

FORMAT_CONVERTERS: dict[tuple[ImageFormat, ImageFormat], FormatConverter] = {
    # RGBA <-> PRGBA
    (ImageFormat.RGBA, ImageFormat.PRGBA): _rgba_to_prgba,
    (ImageFormat.PRGBA, ImageFormat.RGBA): _prgba_to_rgba,
    # RGB <-> RGBX
    (ImageFormat.RGB, ImageFormat.RGBX): _rgb_to_rgbx,
    (ImageFormat.RGBX, ImageFormat.RGB): _rgbx_to_rgb,
    # RGB <-> RGBA
    (ImageFormat.RGB, ImageFormat.RGBA): _rgb_to_rgba,
    (ImageFormat.RGBA, ImageFormat.RGB): _rgba_to_rgb,
    # RGB <-> PRGBA
    (ImageFormat.RGB, ImageFormat.PRGBA): _rgb_to_prgba,
    (ImageFormat.PRGBA, ImageFormat.RGB): _prgba_to_rgb,
    # RGBX <-> RGBA
    (ImageFormat.RGBX, ImageFormat.RGBA): _rgbx_to_rgba,
    (ImageFormat.RGBA, ImageFormat.RGBX): _rgba_to_rgbx,
    # RGBX <-> PRGBA
    (ImageFormat.RGBX, ImageFormat.PRGBA): _rgbx_to_prgba,
    (ImageFormat.PRGBA, ImageFormat.RGBX): _prgba_to_rgbx,
    # GRAY <-> RGB
    (ImageFormat.GRAY, ImageFormat.RGB): _gray_to_rgb,
    (ImageFormat.RGB, ImageFormat.GRAY): _rgb_to_gray,
    # GRAY <-> RGBA
    (ImageFormat.GRAY, ImageFormat.RGBA): _gray_to_rgba,
    (ImageFormat.RGBA, ImageFormat.GRAY): _rgba_to_gray,
    # GRAY <-> PRGBA
    (ImageFormat.GRAY, ImageFormat.PRGBA): _gray_to_prgba,
    (ImageFormat.PRGBA, ImageFormat.GRAY): _prgba_to_gray,
    # GRAY <-> RGBX
    (ImageFormat.GRAY, ImageFormat.RGBX): _gray_to_rgbx,
    (ImageFormat.RGBX, ImageFormat.GRAY): _rgbx_to_gray,
    # GRAY <-> GRAY_ALPHA
    (ImageFormat.GRAY, ImageFormat.GRAY_ALPHA): _gray_to_gray_alpha,
    (ImageFormat.GRAY_ALPHA, ImageFormat.GRAY): _gray_alpha_to_gray,
    # GRAY_ALPHA <-> RGBA
    (ImageFormat.GRAY_ALPHA, ImageFormat.RGBA): _gray_alpha_to_rgba,
    (ImageFormat.RGBA, ImageFormat.GRAY_ALPHA): _rgba_to_gray_alpha,
    # GRAY_ALPHA <-> PRGBA
    (ImageFormat.GRAY_ALPHA, ImageFormat.PRGBA): _gray_alpha_to_prgba,
    (ImageFormat.PRGBA, ImageFormat.GRAY_ALPHA): _prgba_to_gray_alpha,
    # GRAY_ALPHA <-> RGB
    (ImageFormat.GRAY_ALPHA, ImageFormat.RGB): _gray_alpha_to_rgb,
    (ImageFormat.RGB, ImageFormat.GRAY_ALPHA): _rgb_to_gray_alpha,
    # GRAY_ALPHA <-> RGBX
    (ImageFormat.GRAY_ALPHA, ImageFormat.RGBX): _gray_alpha_to_rgbx,
    (ImageFormat.RGBX, ImageFormat.GRAY_ALPHA): _rgbx_to_gray_alpha,
    # BGR <-> BGRA
    (ImageFormat.BGR, ImageFormat.BGRA): _bgr_to_bgra,
    (ImageFormat.BGRA, ImageFormat.BGR): _bgra_to_bgr,
    # BGR <-> RGB
    (ImageFormat.BGR, ImageFormat.RGB): _bgr_to_rgb,
    (ImageFormat.RGB, ImageFormat.BGR): _rgb_to_bgr,
    # BGR <-> RGBA
    (ImageFormat.BGR, ImageFormat.RGBA): _bgr_to_rgba,
    (ImageFormat.RGBA, ImageFormat.BGR): _rgba_to_bgr,
    # BGR <-> PRGBA
    (ImageFormat.BGR, ImageFormat.PRGBA): _bgr_to_prgba,
    (ImageFormat.PRGBA, ImageFormat.BGR): _prgba_to_bgr,
    # BGR <-> RGBX
    (ImageFormat.BGR, ImageFormat.RGBX): _bgr_to_rgbx,
    (ImageFormat.RGBX, ImageFormat.BGR): _rgbx_to_bgr,
    # BGR <-> GRAY
    (ImageFormat.BGR, ImageFormat.GRAY): _bgr_to_gray,
    (ImageFormat.GRAY, ImageFormat.BGR): _gray_to_bgr,
    # BGR <-> GRAY_ALPHA
    (ImageFormat.BGR, ImageFormat.GRAY_ALPHA): _bgr_to_gray_alpha,
    (ImageFormat.GRAY_ALPHA, ImageFormat.BGR): _gray_alpha_to_bgr,
    # BGRA <-> RGB
    (ImageFormat.BGRA, ImageFormat.RGB): _bgra_to_rgb,
    (ImageFormat.RGB, ImageFormat.BGRA): _rgb_to_bgra,
    # BGRA <-> RGBA
    (ImageFormat.BGRA, ImageFormat.RGBA): _bgra_to_rgba,
    (ImageFormat.RGBA, ImageFormat.BGRA): _rgba_to_bgra,
    # BGRA <-> PRGBA
    (ImageFormat.BGRA, ImageFormat.PRGBA): _bgra_to_prgba,
    (ImageFormat.PRGBA, ImageFormat.BGRA): _prgba_to_bgra,
    # BGRA <-> RGBX
    (ImageFormat.BGRA, ImageFormat.RGBX): _bgra_to_rgbx,
    (ImageFormat.RGBX, ImageFormat.BGRA): _rgbx_to_bgra,
    # BGRA <-> GRAY
    (ImageFormat.BGRA, ImageFormat.GRAY): _bgra_to_gray,
    (ImageFormat.GRAY, ImageFormat.BGRA): _gray_to_bgra,
    # BGRA <-> GRAY_ALPHA
    (ImageFormat.BGRA, ImageFormat.GRAY_ALPHA): _bgra_to_gray_alpha,
    (ImageFormat.GRAY_ALPHA, ImageFormat.BGRA): _gray_alpha_to_bgra,
}


def convert_image_format(
    data: np.ndarray,
    src_fmt: ImageFormat,
    dst_fmt: ImageFormat,
) -> np.ndarray:
    """Converte a matriz NumPy de pixels entre dois formatos de imagem em tempo O(1)."""
    if src_fmt == dst_fmt:
        return data.copy()

    converter = FORMAT_CONVERTERS.get((src_fmt, dst_fmt))
    if converter is not None:
        return converter(data)

    raise ValueError(
        f"Conversão de formato não suportada de '{src_fmt}' para '{dst_fmt}'."
    )


# =========================================================================
# Conversão Declarativa a partir do padrão OpenCV (BGR / Escala de Cinza)
# =========================================================================

_CV2_BGR_CONVERSIONS: dict[tuple[int, ImageFormat], int] = {
    (1, ImageFormat.BGR): cv2.COLOR_GRAY2BGR,
    (1, ImageFormat.BGRA): cv2.COLOR_GRAY2BGRA,
    (1, ImageFormat.RGB): cv2.COLOR_GRAY2RGB,
    (1, ImageFormat.RGBA): cv2.COLOR_GRAY2RGBA,
    (3, ImageFormat.RGB): cv2.COLOR_BGR2RGB,
    (3, ImageFormat.RGBA): cv2.COLOR_BGR2RGBA,
    (3, ImageFormat.BGRA): cv2.COLOR_BGR2BGRA,
    (3, ImageFormat.GRAY): cv2.COLOR_BGR2GRAY,
    (4, ImageFormat.BGR): cv2.COLOR_BGRA2BGR,
    (4, ImageFormat.RGB): cv2.COLOR_BGRA2RGB,
    (4, ImageFormat.RGBA): cv2.COLOR_BGRA2RGBA,
    (4, ImageFormat.GRAY): cv2.COLOR_BGRA2GRAY,
}

_PASSTHROUGH_BGR_FORMATS: dict[int, ImageFormat] = {
    1: ImageFormat.GRAY,
    2: ImageFormat.GRAY_ALPHA,
    3: ImageFormat.BGR,
    4: ImageFormat.BGRA,
}


_opaque_alpha_for_dtype = opaque_alpha_for_dtype


def _convert_2ch_bgr(data: np.ndarray, target_format: ImageFormat) -> np.ndarray:
    """Converte array de 2 canais (Gray, Alpha) para o formato desejado."""
    if target_format == ImageFormat.GRAY:
        return data[..., 0:1]
    if target_format == ImageFormat.GRAY_ALPHA:
        return data
    gray = data[..., 0]
    alpha = data[..., 1]
    if target_format in (ImageFormat.BGR, ImageFormat.BGRA):
        bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        return np.dstack([bgr, alpha]) if target_format == ImageFormat.BGRA else bgr
    if target_format in (ImageFormat.RGB, ImageFormat.RGBA):
        rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        return np.dstack([rgb, alpha]) if target_format == ImageFormat.RGBA else rgb
    raise ValueError(
        f"Conversão de formato não suportada de 2 canais para '{target_format}'."
    )


def _convert_bgr_to_gray_alpha(data: np.ndarray, channels: int) -> np.ndarray:
    """Converte array BGR/Gray com qualquer número de canais para GRAY_ALPHA."""
    if channels == 2:
        return data
    if channels == 4:
        gray = cv2.cvtColor(data, cv2.COLOR_BGRA2GRAY)
        return np.dstack([gray, data[..., 3]])

    if channels == 1:
        gray = data if data.ndim == 2 else data[..., 0]
    else:
        gray = cv2.cvtColor(data, cv2.COLOR_BGR2GRAY)

    alpha_val = _opaque_alpha_for_dtype(data.dtype)
    alpha = np.full(gray.shape, alpha_val, dtype=data.dtype)
    return np.dstack([gray, alpha])


def convert_bgr_to_format(
    data: np.ndarray,
    target_format: ImageFormat,
) -> np.ndarray:
    """Converte uma matriz OpenCV (BGR, BGRA ou cinza) para o formato alvo do anicrop."""
    if target_format == ImageFormat.PRGBA:
        rgba = convert_bgr_to_format(data, ImageFormat.RGBA)
        return convert_image_format(rgba, ImageFormat.RGBA, ImageFormat.PRGBA)

    if target_format == ImageFormat.RGBX:
        rgb = convert_bgr_to_format(data, ImageFormat.RGB)
        return convert_image_format(rgb, ImageFormat.RGB, ImageFormat.RGBX)

    channels = 1 if data.ndim == 2 else data.shape[2]
    if channels > 4:
        if target_format in (ImageFormat.BGRA, ImageFormat.RGBA):
            data = data[..., :4]
            channels = 4
        else:
            data = data[..., :3]
            channels = 3

    if target_format == ImageFormat.GRAY:
        if channels == 1:
            return data if data.ndim == 3 else data[..., np.newaxis]
        elif channels == 2:
            return data[..., 0:1]

    if _PASSTHROUGH_BGR_FORMATS.get(channels) == target_format:
        return data

    if channels == 2:
        return _convert_2ch_bgr(data, target_format)

    if target_format == ImageFormat.GRAY_ALPHA:
        return _convert_bgr_to_gray_alpha(data, channels)

    cv2_code = _CV2_BGR_CONVERSIONS.get((channels, target_format))
    if cv2_code is not None:
        converted = cv2.cvtColor(data, cv2_code)
        if target_format == ImageFormat.GRAY and converted.ndim == 2:
            return converted[..., np.newaxis]
        return converted

    auto_fmt = _PASSTHROUGH_BGR_FORMATS.get(channels, ImageFormat.BGR)
    return convert_image_format(data, auto_fmt, target_format)
