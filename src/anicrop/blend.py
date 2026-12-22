from __future__ import annotations

import logging
import os
from collections.abc import Callable
from typing import TYPE_CHECKING, Iterable

import numpy as np

from anicrop.color import cast_to_dtype, dtype_max_value, opaque_alpha_for_dtype
from anicrop.config import config
from anicrop.enums import BlendMode, ImageFormat
from anicrop.image import Image
from anicrop.spatial import Region

if TYPE_CHECKING:
    from anicrop.container import BaseLayer

logger = logging.getLogger(__name__)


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


def harmonize_rendered_image(image: Image, target: Image) -> Image:
    """Harmoniza o espaco de cores e o dtype da imagem renderizada com o buffer de destino."""
    if not image.format.same_spaces(target.format):
        image = image.to_format(target.format)
    if image.dtype != target.dtype:
        image = image.to_dtype(target.dtype)
    return image


def blend_rendered_images(
    images: Iterable[tuple[BaseLayer, Image, Region]],
    buffer: Image,
) -> Image:
    """Realiza a composição das imagens renderizadas em ordem reversa diretamente no buffer de destino."""
    for base_layer, image, region in images:
        blend = BLEND_MODE[base_layer.blend_mode]
        image = harmonize_rendered_image(image, buffer)
        blend(buffer.view(region), image, base_layer.opacity)
    return buffer


try:
    from anicrop.native.blend import (  # type: ignore[import-not-found,import-untyped]
        blend_multiply as _cy_blend_multiply,
    )
    from anicrop.native.blend import (
        blend_normal as _cy_blend_normal,
    )
    from anicrop.native.blend import (
        blend_normal_linear as _cy_blend_normal_linear,
    )
    from anicrop.native.blend import (
        blend_normal_prgba as _cy_blend_normal_prgba,
    )
    from anicrop.native.blend import (
        blend_prgba_over_opaque as _cy_blend_prgba_over_opaque,
    )
    from anicrop.native.blend import (
        blend_separable as _cy_blend_separable,
    )
    from anicrop.native.blend import (
        hard_masking as _cy_hard_masking,
    )
    from anicrop.native.blend import (
        solid_fill as _cy_solid_fill,
    )

    _HAS_CY_BLEND = True
except ImportError:
    _cy_blend_normal = None
    _cy_blend_normal_linear = None
    _cy_blend_normal_prgba = None
    _cy_blend_prgba_over_opaque = None
    _cy_blend_multiply = None
    _cy_blend_separable = None
    _cy_hard_masking = None
    _cy_solid_fill = None
    _HAS_CY_BLEND = False


def _blend_normal_linear_numpy(
    b_view: np.ndarray, e_view: np.ndarray, opacity: float
) -> None:
    b_has_alpha = b_view.shape[-1] in (2, 4)
    e_has_alpha = e_view.shape[-1] in (2, 4)

    # 1. Criar a máscara (Otimização)
    if e_has_alpha:
        mask = e_view[..., -1] > 0
    else:
        h, w = b_view.shape[:2]
        mask = np.ones((h, w), dtype=bool)

    if not np.any(mask):
        return

    b_channels = 1 if b_view.shape[-1] in (1, 2) else 3
    e_channels = 1 if e_view.shape[-1] in (1, 2) else 3
    b_max = dtype_max_value(b_view.dtype)
    e_max = dtype_max_value(e_view.dtype)

    # 2. EXTRAÇÃO E LINEARIZAÇÃO DO OVERLAY (EDIT)
    rgb_e_srgb = np.clip(
        e_view[mask, :e_channels].astype(np.float32) / e_max, 0.0, 1.0
    )

    if b_channels == 3 and e_channels == 1:
        rgb_e_srgb = np.repeat(rgb_e_srgb, 3, axis=-1)
    elif b_channels == 1 and e_channels == 3:
        rgb_e_srgb = (
            0.299 * rgb_e_srgb[..., 0:1]
            + 0.587 * rgb_e_srgb[..., 1:2]
            + 0.114 * rgb_e_srgb[..., 2:3]
        )

    # LINEARIZA: Eleva a 2.2 para remover a curva da tela
    rgb_e_lin = rgb_e_srgb**2.2

    if e_has_alpha:
        alpha_e = (e_view[mask, -1:].astype(np.float32) / e_max) * opacity
    else:
        alpha_e = np.full((np.count_nonzero(mask), 1), opacity, dtype=np.float32)

    # 3. MATEMÁTICA E DESLINEARIZAÇÃO (BASE)
    rgb_b_srgb = np.clip(
        b_view[mask, :b_channels].astype(np.float32) / b_max, 0.0, 1.0
    )
    rgb_b_lin = rgb_b_srgb**2.2  # Lineariza o fundo

    if b_has_alpha:
        # Fundo COM transparência
        alpha_b = b_view[mask, -1:].astype(np.float32) / b_max

        # Calcula o Alpha resultante da mesclagem (mesma fórmula Porter-Duff)
        out_a = alpha_e + alpha_b * (1.0 - alpha_e)
        out_a_safe = np.where(out_a == 0, 1.0, out_a)

        # A Mágica: Mistura as luzes LINEARES usando os Alphas
        out_rgb_lin = (
            rgb_e_lin * alpha_e + rgb_b_lin * alpha_b * (1.0 - alpha_e)
        ) / out_a_safe

        # DESLINEARIZA: Eleva a (1 / 2.2) para devolver a curva sRGB que o monitor espera ver
        out_rgb_srgb = np.clip(out_rgb_lin, 0.0, 1.0) ** (1.0 / 2.2)

        # Injeta de volta (Cor sRGB e Alpha original)
        b_view[mask, :b_channels] = cast_to_dtype(out_rgb_srgb * b_max, b_view.dtype)
        b_view[mask, -1:] = cast_to_dtype(out_a * b_max, b_view.dtype)

    else:
        # Fundo SÓLIDO (Ex: RGB puro ou Grayscale)
        out_rgb_lin = (rgb_e_lin * alpha_e) + (rgb_b_lin * (1.0 - alpha_e))

        # Deslineariza o resultado final
        out_rgb_srgb = np.clip(out_rgb_lin, 0.0, 1.0) ** (1.0 / 2.2)

        b_view[mask, :b_channels] = cast_to_dtype(out_rgb_srgb * b_max, b_view.dtype)


def blend_normal_linear(base: Image, edit: Image, opacity: float = 1.0) -> None:
    """Realiza o blend de forma fisicamente correta (Linear Blending).

    Converte as cores sRGB para espaço linear antes da mistura (evitando o escurecimento
    dos tons médios) e converte de volta para sRGB ao final.
    """
    if opacity <= 0.0:
        return

    base_arr = base[...]
    edit_arr = edit[...]
    h, w = (
        min(base_arr.shape[0], edit_arr.shape[0]),
        min(base_arr.shape[1], edit_arr.shape[1]),
    )

    b_view = base_arr[:h, :w]
    e_view = edit_arr[:h, :w]

    if (
        _HAS_CY_BLEND
        and _cy_blend_normal_linear is not None
        and b_view.dtype == np.uint8
        and e_view.dtype == np.uint8
        and _is_row_contiguous(b_view)
    ):
        _cy_blend_normal_linear(
            b_view, _ensure_row_contiguous_readonly(e_view), opacity
        )
        return

    _blend_normal_linear_numpy(b_view, e_view, opacity)


def _blend_normal_prgba_numpy(
    b_view: np.ndarray, e_view: np.ndarray, opacity: float
) -> None:
    """Mesclagem Porter-Duff Over otimizada para canais pré-multiplicados (PRGBA)."""
    mask = e_view[..., 3] > 0
    if not np.any(mask):
        return

    b_max = dtype_max_value(b_view.dtype)
    e_max = dtype_max_value(e_view.dtype)

    alpha_e = (e_view[mask, 3:4].astype(np.float32) / e_max) * opacity
    alpha_b = b_view[mask, 3:4].astype(np.float32) / b_max

    rgb_e = (e_view[mask, :3].astype(np.float32) / e_max) * opacity
    rgb_b = b_view[mask, :3].astype(np.float32) / b_max

    inv_alpha_e = 1.0 - alpha_e
    out_rgb = rgb_e + rgb_b * inv_alpha_e
    out_a = alpha_e + alpha_b * inv_alpha_e

    b_view[mask, :3] = cast_to_dtype(out_rgb * b_max, b_view.dtype)
    b_view[mask, 3:4] = cast_to_dtype(out_a * b_max, b_view.dtype)


def _blend_prgba_over_opaque_numpy(
    b_view: np.ndarray, e_view: np.ndarray, opacity: float
) -> None:
    """Mesclagem de PRGBA sobre fundo opaco (RGB / RGBX)."""
    mask = e_view[..., 3] > 0
    if not np.any(mask):
        return

    b_max = dtype_max_value(b_view.dtype)
    e_max = dtype_max_value(e_view.dtype)

    alpha_e = (e_view[mask, 3:4].astype(np.float32) / e_max) * opacity
    rgb_e = (e_view[mask, :3].astype(np.float32) / e_max) * opacity
    rgb_b = b_view[mask, :3].astype(np.float32) / b_max

    out_rgb = rgb_e + rgb_b * (1.0 - alpha_e)
    b_view[mask, :3] = cast_to_dtype(out_rgb * b_max, b_view.dtype)
    if b_view.shape[-1] == 4:
        b_view[mask, 3] = opaque_alpha_for_dtype(b_view.dtype)


_get_max_val = dtype_max_value


def _blend_normal_numpy(b_view: np.ndarray, e_view: np.ndarray, opacity: float) -> None:
    b_has_alpha = b_view.shape[-1] in (2, 4)
    e_has_alpha = e_view.shape[-1] in (2, 4)

    b_channels = 1 if b_view.shape[-1] in (1, 2) else 3
    e_channels = 1 if e_view.shape[-1] in (1, 2) else 3

    max_val = _get_max_val(b_view.dtype)
    max_val_target = b_view.dtype.type(max_val)

    # Fast-Path: Cópia direta para imagens 100% sólidas com opacidade total (1.0)
    if opacity >= 1.0:
        if e_view.shape[-1] == b_view.shape[-1] and (
            not e_has_alpha or np.all(e_view[..., -1] == max_val_target)
        ):
            np.copyto(b_view, e_view)
            return
        if e_view.shape[-1] == 3 and b_view.shape[-1] == 4:
            np.copyto(b_view[..., :3], e_view)
            b_view[..., 3] = max_val_target
            return
        if e_view.shape[-1] == 1 and b_view.shape[-1] == 4:
            np.copyto(b_view[..., :3], np.repeat(e_view, 3, axis=-1))
            b_view[..., 3] = max_val_target
            return
        if e_view.shape[-1] == 1 and b_view.shape[-1] == 3:
            np.copyto(b_view, np.repeat(e_view, 3, axis=-1))
            return
        if e_view.shape[-1] == 1 and b_view.shape[-1] == 2:
            np.copyto(b_view[..., :1], e_view)
            b_view[..., 1] = max_val_target
            return

    # 1. Criar a máscara (Otimização)
    if e_has_alpha:
        mask = e_view[..., -1] > 0
    else:
        h, w = b_view.shape[:2]
        mask = np.ones((h, w), dtype=bool)

    if not np.any(mask):
        return

    # 2. Extrair dados da imagem Edit (Cima)
    rgb_e = e_view[mask, :e_channels].astype(np.float32)
    if b_channels == 3 and e_channels == 1:
        rgb_e = np.repeat(rgb_e, 3, axis=-1)
    elif b_channels == 1 and e_channels == 3:
        rgb_e = (
            0.299 * rgb_e[..., 0:1] + 0.587 * rgb_e[..., 1:2] + 0.114 * rgb_e[..., 2:3]
        )

    if e_has_alpha:
        alpha_e = (e_view[mask, -1:].astype(np.float32) / max_val) * opacity
    else:
        alpha_e = np.full((np.count_nonzero(mask), 1), opacity, dtype=np.float32)

    # 3. Matemática baseada no formato do Fundo (Base)
    rgb_b = b_view[mask, :b_channels].astype(np.float32)

    if b_has_alpha:
        # Fundo COM transparência (Usa Porter-Duff Over)
        alpha_b = b_view[mask, -1:].astype(np.float32) / max_val

        # Calcula o Alpha resultante da mesclagem das duas camadas
        out_a = alpha_e + alpha_b * (1.0 - alpha_e)
        out_a_safe = np.where(out_a == 0, 1.0, out_a)

        out_rgb = (rgb_e * alpha_e + rgb_b * alpha_b * (1.0 - alpha_e)) / out_a_safe

        # Injeta de volta (Cor e Alpha novo) com arredondamento e clip correto para o dtype
        if np.issubdtype(b_view.dtype, np.floating):
            b_view[mask, :b_channels] = np.clip(out_rgb, 0.0, 1.0).astype(b_view.dtype)
            b_view[mask, -1:] = np.clip(out_a, 0.0, 1.0).astype(b_view.dtype)
        else:
            b_view[mask, :b_channels] = np.clip(np.round(out_rgb), 0, max_val).astype(b_view.dtype)
            b_view[mask, -1:] = np.clip(np.round(out_a * max_val), 0, max_val).astype(b_view.dtype)

    else:
        # Fundo SÓLIDO (Ex: RGB puro ou Grayscale)
        out_rgb = (rgb_e * alpha_e) + (rgb_b * (1.0 - alpha_e))
        if np.issubdtype(b_view.dtype, np.floating):
            b_view[mask, :b_channels] = np.clip(out_rgb, 0.0, 1.0).astype(b_view.dtype)
        else:
            b_view[mask, :b_channels] = np.clip(np.round(out_rgb), 0, max_val).astype(b_view.dtype)


def blend_normal(base: Image, edit: Image, opacity: float = 1.0) -> None:
    """Realiza o blend de forma segura usando a fórmula Porter-Duff 'Over',

    preservando as bordas suaves (anti-aliasing) em fundos transparentes.
    """
    if opacity <= 0.0:
        return

    base_arr = base[...]
    edit_arr = edit[...]

    h, w = (
        min(base_arr.shape[0], edit_arr.shape[0]),
        min(base_arr.shape[1], edit_arr.shape[1]),
    )
    b_view = base_arr[:h, :w]
    e_view = edit_arr[:h, :w]

    # Fast-paths especializados para PRGBA e RGBX
    if base.format == ImageFormat.PRGBA and edit.format == ImageFormat.PRGBA:
        if (
            _HAS_CY_BLEND
            and _cy_blend_normal_prgba is not None
            and b_view.dtype == np.uint8
            and e_view.dtype == np.uint8
            and _is_row_contiguous(b_view)
        ):
            _cy_blend_normal_prgba(
                b_view, _ensure_row_contiguous_readonly(e_view), opacity
            )
            return
        _blend_normal_prgba_numpy(b_view, e_view, opacity)
        return
    elif (
        base.format in (ImageFormat.RGB, ImageFormat.RGBX)
        and edit.format == ImageFormat.PRGBA
    ):
        if (
            _HAS_CY_BLEND
            and _cy_blend_prgba_over_opaque is not None
            and b_view.dtype == np.uint8
            and e_view.dtype == np.uint8
            and _is_row_contiguous(b_view)
        ):
            _cy_blend_prgba_over_opaque(
                b_view, _ensure_row_contiguous_readonly(e_view), opacity
            )
            return
        _blend_prgba_over_opaque_numpy(b_view, e_view, opacity)
        return

    if _HAS_CY_BLEND and _cy_blend_normal is not None and _is_row_contiguous(b_view):
        try:
            _cy_blend_normal(b_view, _ensure_row_contiguous_readonly(e_view), opacity)
            return
        except (TypeError, ValueError) as e:
            if os.environ.get("ANICROP_REQUIRE_NATIVE") == "1":
                raise
            logger.debug("Fallback para NumPy em blend_normal: %s", e)

    _blend_normal_numpy(b_view, e_view, opacity)


def hard_masking_overlay_with_alpha(
    base: Image,
    overlay: Image,
    color_channels: int,
    opacity: float,
    threshold: int | float | None = None,
) -> None:
    if opacity == 0:
        return

    b_arr = base[...]
    o_arr = overlay[...]
    h = min(b_arr.shape[0], o_arr.shape[0])
    w = min(b_arr.shape[1], o_arr.shape[1])
    b_view = b_arr[:h, :w]
    o_view = o_arr[:h, :w]

    if threshold is None:
        threshold = config.hard_mask_threshold

    th_val: float
    max_alpha: float
    if base.dtype == np.uint8:
        th_val = float(threshold)
        max_alpha = 255.0
    elif base.dtype == np.uint16:
        th_val = float(threshold * 257)
        max_alpha = 65535.0
    else:  # float32
        th_val = float(threshold / 255.0)
        max_alpha = 1.0

    mask = o_view[..., -1] >= th_val
    if not np.any(mask):
        return

    np.copyto(
        b_view[..., :color_channels],
        o_view[..., :color_channels],
        where=mask[..., np.newaxis],
    )

    if base.has_alpha:
        if opacity < 1.0:
            alpha_modificado = max_alpha * opacity
            if base.dtype != np.float32:
                alpha_modificado = int(round(alpha_modificado))
            b_view[mask, -1] = alpha_modificado
        else:
            b_view[mask, -1] = max_alpha


def hard_masking_overlay_without_alpha(
    base: Image,
    overlay: Image,
    color_channels: int,
    opacity: float,
) -> None:
    if opacity == 0:
        return

    b_arr = base[...]
    o_arr = overlay[...]
    h = min(b_arr.shape[0], o_arr.shape[0])
    w = min(b_arr.shape[1], o_arr.shape[1])
    b_view = b_arr[:h, :w]
    o_view = o_arr[:h, :w]

    b_view[..., :color_channels] = o_view[..., :color_channels]
    if base.has_alpha:
        max_alpha: float
        if base.dtype == np.uint8:
            max_alpha = 255.0
        elif base.dtype == np.uint16:
            max_alpha = 65535.0
        else:
            max_alpha = 1.0
        alpha_value = max_alpha * opacity if opacity < 1.0 else max_alpha
        if base.dtype != np.float32:
            alpha_value = int(round(alpha_value))
        b_view[..., -1] = alpha_value


def _hard_masking_numpy(
    base: Image,
    overlay: Image,
    opacity: float = 1.0,
    threshold: int | float | None = None,
) -> Image:
    color_channels = (
        1 if overlay.format in (ImageFormat.GRAY, ImageFormat.GRAY_ALPHA) else 3
    )
    if overlay.has_alpha:
        hard_masking_overlay_with_alpha(
            base, overlay, color_channels, opacity, threshold
        )
    else:
        hard_masking_overlay_without_alpha(base, overlay, color_channels, opacity)
    return base


def hard_masking(base: Image, overlay: Image, opacity: float = 1.0) -> Image:
    if abs(base.width - overlay.width) > 2 or abs(base.height - overlay.height) > 2:
        raise ValueError(f"Size mismatch: base {base.size} != overlay {overlay.size}.")

    elif not overlay.format.same_spaces(base.format):
        raise NotImplementedError(
            f"Format mismatch: cannot blend '{overlay.format}' into '{base.format}'."
        )

    th = config.hard_mask_threshold
    b_arr = base[...]
    o_arr = overlay[...]
    h = min(b_arr.shape[0], o_arr.shape[0])
    w = min(b_arr.shape[1], o_arr.shape[1])
    b_view = b_arr[:h, :w]
    o_view = o_arr[:h, :w]

    if (
        _HAS_CY_BLEND
        and _cy_hard_masking is not None
        and base.dtype == np.uint8
        and overlay.dtype == np.uint8
        and _is_row_contiguous(b_view)
    ):
        _cy_hard_masking(b_view, _ensure_row_contiguous_readonly(o_view), opacity, th)
        return base

    return _hard_masking_numpy(base, overlay, opacity, th)


def _solid_fill_numpy(
    base: Image,
    overlay: Image,
    opacity: float = 1.0,
    threshold: int | None = None,
) -> Image:
    """Preenche áreas transparentes/vazias da base utilizando pixels sólidos do overlay.

    1. Preserva 100% dos pixels sólidos já consolidados na base (base.alpha >= 250).
    2. Apenas aceita pixels substancialmente sólidos do overlay (overlay.alpha >= threshold).
    3. Binariza o canal alpha resultante em 255 puro, eliminando franjas de antialiasing.
    """
    if opacity <= 0.0:
        return base

    b_arr = base[...]
    o_arr = overlay[...]
    h = min(b_arr.shape[0], o_arr.shape[0])
    w = min(b_arr.shape[1], o_arr.shape[1])
    b_view = b_arr[:h, :w]
    o_view = o_arr[:h, :w]

    if threshold is None:
        threshold = config.solid_fill_threshold

    base_solid_th: float
    th_val: float
    max_alpha: float
    if base.dtype == np.uint8:
        base_solid_th = 250.0
        th_val = float(threshold)
        max_alpha = 255.0
    elif base.dtype == np.uint16:
        base_solid_th = 64250.0
        th_val = float(threshold * 257)
        max_alpha = 65535.0
    else:  # float32
        base_solid_th = 0.98
        th_val = float(threshold / 255.0)
        max_alpha = 1.0

    color_channels = (
        1 if overlay.format in (ImageFormat.GRAY, ImageFormat.GRAY_ALPHA) else 3
    )

    if overlay.has_alpha:
        solid_overlay = o_view[..., -1] >= th_val
    else:
        solid_overlay = np.ones((h, w), dtype=bool)

    if base.has_alpha:
        need_fill = b_view[..., -1] < base_solid_th
        mask = need_fill & solid_overlay
        if np.any(mask):
            np.copyto(
                b_view[..., :color_channels],
                o_view[..., :color_channels],
                where=mask[..., np.newaxis],
            )
            b_view[mask, -1] = max_alpha
    else:
        if np.any(solid_overlay):
            np.copyto(
                b_view[..., :color_channels],
                o_view[..., :color_channels],
                where=solid_overlay[..., np.newaxis],
            )

    return base


def solid_fill(base: Image, overlay: Image, opacity: float = 1.0) -> Image:
    """Aplica o modo de mesclagem solid_fill com delegação em Cython ou NumPy."""
    if abs(base.width - overlay.width) > 2 or abs(base.height - overlay.height) > 2:
        raise ValueError(f"Size mismatch: base {base.size} != overlay {overlay.size}.")

    elif not overlay.format.same_spaces(base.format):
        raise NotImplementedError(
            f"Format mismatch: cannot blend '{overlay.format}' into '{base.format}'."
        )

    th = config.solid_fill_threshold
    b_arr = base[...]
    o_arr = overlay[...]
    h = min(b_arr.shape[0], o_arr.shape[0])
    w = min(b_arr.shape[1], o_arr.shape[1])
    b_view = b_arr[:h, :w]
    o_view = o_arr[:h, :w]

    if _HAS_CY_BLEND and _cy_solid_fill is not None and _is_row_contiguous(b_view):
        try:
            _cy_solid_fill(b_view, _ensure_row_contiguous_readonly(o_view), opacity, th)
            return base
        except (TypeError, ValueError) as e:
            if os.environ.get("ANICROP_REQUIRE_NATIVE") == "1":
                raise
            logger.debug("Fallback para NumPy em solid_fill: %s", e)

    return _solid_fill_numpy(base, overlay, opacity, th)


def _blend_clip_numpy(base: Image, overlay: Image, opacity: float = 1.0) -> Image:
    """Aplica o recorte de pixels (clip): modula o canal alpha da base onde houver transparência

    e preenche com fundo branco (255) as áreas cortadas de camadas sem canal alpha.
    """
    b_arr = base[...]
    o_arr = overlay[...]
    h = min(b_arr.shape[0], o_arr.shape[0])
    w = min(b_arr.shape[1], o_arr.shape[1])
    b_view = b_arr[:h, :w]
    o_view = o_arr[:h, :w]

    b_max = dtype_max_value(b_view.dtype)
    o_max = dtype_max_value(o_view.dtype)

    if overlay.has_alpha:
        factor = (o_view[..., -1:].astype(np.float32) / o_max) * opacity
    else:
        if overlay.format in (ImageFormat.GRAY, ImageFormat.GRAY_ALPHA):
            luma = o_view[..., 0:1].astype(np.float32) / o_max
        else:
            luma = (
                0.299 * o_view[..., 0:1].astype(np.float32)
                + 0.587 * o_view[..., 1:2].astype(np.float32)
                + 0.114 * o_view[..., 2:3].astype(np.float32)
            ) / o_max
        factor = luma * opacity

    if base.has_alpha:
        b_view[..., -1:] = cast_to_dtype(
            b_view[..., -1:].astype(np.float32) * factor, b_view.dtype
        )
        mask_zero = b_view[..., -1] == 0
        b_view[mask_zero, :-1] = opaque_alpha_for_dtype(b_view.dtype)
    else:
        color_channels = 1 if base.format == ImageFormat.GRAY else 3
        blended = (
            b_view[..., :color_channels].astype(np.float32) * factor
            + b_max * (1.0 - factor)
        )
        b_view[..., :color_channels] = cast_to_dtype(blended, b_view.dtype)

    return base


def blend_clip(base: Image, overlay: Image, opacity: float = 1.0) -> Image:
    if abs(base.width - overlay.width) > 2 or abs(base.height - overlay.height) > 2:
        raise ValueError(f"Size mismatch: base {base.size} != overlay {overlay.size}.")

    return _blend_clip_numpy(base, overlay, opacity)


def _blend_multiply_numpy(
    b_view: np.ndarray, e_view: np.ndarray, opacity: float
) -> None:
    b_has_alpha = b_view.shape[-1] in (2, 4)
    e_has_alpha = e_view.shape[-1] in (2, 4)

    b_channels = 1 if b_view.shape[-1] in (1, 2) else 3
    e_channels = 1 if e_view.shape[-1] in (1, 2) else 3

    if e_has_alpha:
        mask = e_view[..., -1] > 0
    else:
        h, w = b_view.shape[:2]
        mask = np.ones((h, w), dtype=bool)

    if not np.any(mask):
        return

    b_max = dtype_max_value(b_view.dtype)
    e_max = dtype_max_value(e_view.dtype)

    rgb_e = e_view[mask, :e_channels].astype(np.float32) / e_max
    if b_channels == 3 and e_channels == 1:
        rgb_e = np.repeat(rgb_e, 3, axis=-1)
    elif b_channels == 1 and e_channels == 3:
        rgb_e = (
            0.299 * rgb_e[..., 0:1] + 0.587 * rgb_e[..., 1:2] + 0.114 * rgb_e[..., 2:3]
        )

    if e_has_alpha:
        alpha_e = (e_view[mask, -1:].astype(np.float32) / e_max) * opacity
    else:
        alpha_e = np.full((np.count_nonzero(mask), 1), opacity, dtype=np.float32)

    rgb_b = b_view[mask, :b_channels].astype(np.float32) / b_max
    rgb_mult = rgb_b * rgb_e

    if b_has_alpha:
        alpha_b = b_view[mask, -1:].astype(np.float32) / b_max
        out_a = alpha_e + alpha_b * (1.0 - alpha_e)
        out_a_safe = np.where(out_a == 0, 1.0, out_a)

        out_rgb = (
            (1.0 - alpha_e) * alpha_b * rgb_b
            + (1.0 - alpha_b) * alpha_e * rgb_e
            + alpha_e * alpha_b * rgb_mult
        ) / out_a_safe

        b_view[mask, :b_channels] = cast_to_dtype(out_rgb * b_max, b_view.dtype)
        b_view[mask, -1:] = cast_to_dtype(out_a * b_max, b_view.dtype)
    else:
        out_rgb = (1.0 - alpha_e) * rgb_b + alpha_e * rgb_mult
        b_view[mask, :b_channels] = cast_to_dtype(out_rgb * b_max, b_view.dtype)


def blend_multiply(base: Image, overlay: Image, opacity: float = 1.0) -> Image:
    """Aplica o modo de mesclagem Multiply (multiplicação de cores com canal alfa)."""
    if opacity <= 0.0:
        return base

    base_arr = base[...]
    overlay_arr = overlay[...]

    h, w = (
        min(base_arr.shape[0], overlay_arr.shape[0]),
        min(base_arr.shape[1], overlay_arr.shape[1]),
    )
    b_view = base_arr[:h, :w]
    o_view = overlay_arr[:h, :w]

    if _HAS_CY_BLEND and _cy_blend_multiply is not None and _is_row_contiguous(b_view):
        try:
            _cy_blend_multiply(
                b_view, _ensure_row_contiguous_readonly(o_view), opacity
            )
            return base
        except (TypeError, ValueError) as e:
            if os.environ.get("ANICROP_REQUIRE_NATIVE") == "1":
                raise
            logger.debug("Fallback para NumPy em blend_multiply: %s", e)

    _blend_multiply_numpy(b_view, o_view, opacity)
    return base


_SEP_SCREEN = 0
_SEP_OVERLAY = 1
_SEP_SOFT_LIGHT = 2
_SEP_HARD_LIGHT = 3
_SEP_DARKEN = 4
_SEP_LIGHTEN = 5
_SEP_COLOR_DODGE = 6
_SEP_COLOR_BURN = 7
_SEP_DIFFERENCE = 8
_SEP_ADD = 9


def _blend_separable_numpy(
    base: Image,
    overlay: Image,
    opacity: float,
    formula: Callable[[np.ndarray, np.ndarray], np.ndarray],
) -> Image:
    """Compõe dois buffers usando fórmula separável W3C Porter-Duff (multi-formato e multi-dtype)."""
    if opacity <= 0.0:
        return base

    base_arr = base[...]
    overlay_arr = overlay[...]
    h = min(base_arr.shape[0], overlay_arr.shape[0])
    w = min(base_arr.shape[1], overlay_arr.shape[1])
    b_view = base_arr[:h, :w]
    e_view = overlay_arr[:h, :w]

    b_has_alpha = base.format.has_alpha
    e_has_alpha = overlay.format.has_alpha
    b_is_premul = base.format.is_premultiplied
    e_is_premul = overlay.format.is_premultiplied
    b_channels = 1 if base.format in (ImageFormat.GRAY, ImageFormat.GRAY_ALPHA) else 3
    e_channels = 1 if overlay.format in (ImageFormat.GRAY, ImageFormat.GRAY_ALPHA) else 3

    if e_has_alpha:
        mask = e_view[..., -1] > 0
    else:
        mask = np.ones((h, w), dtype=bool)

    if not np.any(mask):
        return base

    b_max = dtype_max_value(b_view.dtype)
    e_max = dtype_max_value(e_view.dtype)

    rgb_e = np.clip(e_view[mask, :e_channels].astype(np.float32) / e_max, 0.0, 1.0)
    if e_has_alpha:
        raw_ae = np.clip(e_view[mask, -1:].astype(np.float32) / e_max, 0.0, 1.0)
        if e_is_premul:
            safe_ae = np.where(raw_ae > 1e-7, raw_ae, 1.0)
            rgb_e = np.where(raw_ae > 1e-7, np.clip(rgb_e / safe_ae, 0.0, 1.0), 0.0)
        alpha_e = raw_ae * float(opacity)
    else:
        alpha_e = np.full((np.count_nonzero(mask), 1), float(opacity), dtype=np.float32)

    if b_channels == 3 and e_channels == 1:
        rgb_e = np.repeat(rgb_e, 3, axis=-1)
    elif b_channels == 1 and e_channels == 3:
        rgb_e = (
            0.299 * rgb_e[..., 0:1] + 0.587 * rgb_e[..., 1:2] + 0.114 * rgb_e[..., 2:3]
        )

    rgb_b = np.clip(b_view[mask, :b_channels].astype(np.float32) / b_max, 0.0, 1.0)
    if b_has_alpha:
        alpha_b = np.clip(b_view[mask, -1:].astype(np.float32) / b_max, 0.0, 1.0)
        if b_is_premul:
            safe_ab = np.where(alpha_b > 1e-7, alpha_b, 1.0)
            rgb_b = np.where(alpha_b > 1e-7, np.clip(rgb_b / safe_ab, 0.0, 1.0), 0.0)

        blended = np.clip(formula(rgb_b, rgb_e), 0.0, 1.0)
        out_a = np.clip(alpha_e + alpha_b * (1.0 - alpha_e), 0.0, 1.0)
        out_premul = (
            (1.0 - alpha_e) * alpha_b * rgb_b
            + (1.0 - alpha_b) * alpha_e * rgb_e
            + alpha_e * alpha_b * blended
        )
        if b_is_premul:
            out_rgb = np.clip(out_premul, 0.0, 1.0)
        else:
            out_a_safe = np.where(out_a > 1e-7, out_a, 1.0)
            out_rgb = np.where(out_a > 1e-7, np.clip(out_premul / out_a_safe, 0.0, 1.0), 0.0)

        if np.issubdtype(b_view.dtype, np.floating):
            b_view[mask, :b_channels] = cast_to_dtype(out_rgb, b_view.dtype)
            b_view[mask, -1:] = cast_to_dtype(out_a, b_view.dtype)
        else:
            b_view[mask, :b_channels] = cast_to_dtype(out_rgb * b_max, b_view.dtype)
            b_view[mask, -1:] = cast_to_dtype(out_a * b_max, b_view.dtype)
    else:
        blended = np.clip(formula(rgb_b, rgb_e), 0.0, 1.0)
        out_rgb = np.clip((1.0 - alpha_e) * rgb_b + alpha_e * blended, 0.0, 1.0)
        if np.issubdtype(b_view.dtype, np.floating):
            b_view[mask, :b_channels] = cast_to_dtype(out_rgb, b_view.dtype)
        else:
            b_view[mask, :b_channels] = cast_to_dtype(out_rgb * b_max, b_view.dtype)
        if base.format == ImageFormat.RGBX:
            b_view[mask, 3] = opaque_alpha_for_dtype(b_view.dtype)

    return base


def _screen_fn(b: np.ndarray, s: np.ndarray) -> np.ndarray:
    return 1.0 - (1.0 - b) * (1.0 - s)


def _overlay_fn(b: np.ndarray, s: np.ndarray) -> np.ndarray:
    return np.where(b <= 0.5, 2.0 * b * s, 1.0 - 2.0 * (1.0 - b) * (1.0 - s))


def _hard_light_fn(b: np.ndarray, s: np.ndarray) -> np.ndarray:
    return np.where(s <= 0.5, 2.0 * b * s, 1.0 - 2.0 * (1.0 - b) * (1.0 - s))


def _soft_light_fn(b: np.ndarray, s: np.ndarray) -> np.ndarray:
    d = np.where(b <= 0.25, ((16.0 * b - 12.0) * b + 4.0) * b, np.sqrt(b))
    return np.where(
        s <= 0.5,
        b - (1.0 - 2.0 * s) * b * (1.0 - b),
        b + (2.0 * s - 1.0) * (d - b),
    )


def _darken_fn(b: np.ndarray, s: np.ndarray) -> np.ndarray:
    return np.minimum(b, s)


def _lighten_fn(b: np.ndarray, s: np.ndarray) -> np.ndarray:
    return np.maximum(b, s)


def _color_dodge_fn(b: np.ndarray, s: np.ndarray) -> np.ndarray:
    return np.where(
        b == 0.0,
        0.0,
        np.where(s >= 1.0, 1.0, np.minimum(1.0, b / np.maximum(1.0 - s, 1e-7))),
    )


def _color_burn_fn(b: np.ndarray, s: np.ndarray) -> np.ndarray:
    return np.where(
        b >= 1.0,
        1.0,
        np.where(s == 0.0, 0.0, 1.0 - np.minimum(1.0, (1.0 - b) / np.maximum(s, 1e-7))),
    )


def _difference_fn(b: np.ndarray, s: np.ndarray) -> np.ndarray:
    return np.abs(b - s)


def _add_fn(b: np.ndarray, s: np.ndarray) -> np.ndarray:
    return np.minimum(1.0, b + s)


_BGR_FORMATS = frozenset({ImageFormat.BGR, ImageFormat.BGRA})
_RGB_FORMATS = frozenset({ImageFormat.RGB, ImageFormat.RGBA, ImageFormat.PRGBA, ImageFormat.RGBX})


def _blend_separable(
    base: Image,
    overlay: Image,
    opacity: float,
    mode_id: int,
    formula: Callable[[np.ndarray, np.ndarray], np.ndarray],
) -> Image:
    """Despacha blend separável W3C para Cython (quando compatível) ou fallback NumPy."""
    opacity = min(1.0, max(0.0, float(opacity)))
    if opacity <= 0.0:
        return base

    if (
        (base.format in _BGR_FORMATS and overlay.format in _RGB_FORMATS)
        or (base.format in _RGB_FORMATS and overlay.format in _BGR_FORMATS)
    ):
        target_fmt = base.format.with_alpha if overlay.has_alpha else base.format.without_alpha
        overlay = overlay.to_format(target_fmt)

    base_arr = base[...]
    overlay_arr = overlay[...]
    h = min(base_arr.shape[0], overlay_arr.shape[0])
    w = min(base_arr.shape[1], overlay_arr.shape[1])
    b_view = base_arr[:h, :w]
    e_view = overlay_arr[:h, :w]

    if (
        _HAS_CY_BLEND
        and _cy_blend_separable is not None
        and not base.format.is_premultiplied
        and not overlay.format.is_premultiplied
        and base.format != ImageFormat.RGBX
        and overlay.format != ImageFormat.RGBX
        and b_view.dtype == e_view.dtype
        and _is_row_contiguous(b_view)
    ):
        try:
            _cy_blend_separable(
                b_view, _ensure_row_contiguous_readonly(e_view), mode_id, opacity
            )
            return base
        except (TypeError, ValueError) as e:
            if os.environ.get("ANICROP_REQUIRE_NATIVE") == "1":
                raise
            logger.debug("Fallback para NumPy em blend_separable: %s", e)

    return _blend_separable_numpy(base, overlay, opacity, formula)


def blend_screen(base: Image, overlay: Image, opacity: float = 1.0) -> Image:
    """Aplica o modo de mesclagem Screen (clareia multiplicando os inversos)."""
    return _blend_separable(base, overlay, opacity, _SEP_SCREEN, _screen_fn)


def blend_overlay(base: Image, overlay: Image, opacity: float = 1.0) -> Image:
    """Aplica o modo de mesclagem Overlay (Multiply nos escuros e Screen nos claros da base)."""
    return _blend_separable(base, overlay, opacity, _SEP_OVERLAY, _overlay_fn)


def blend_soft_light(base: Image, overlay: Image, opacity: float = 1.0) -> Image:
    """Aplica o modo de mesclagem Soft Light segundo a especificação W3C Compositing."""
    return _blend_separable(base, overlay, opacity, _SEP_SOFT_LIGHT, _soft_light_fn)


def blend_hard_light(base: Image, overlay: Image, opacity: float = 1.0) -> Image:
    """Aplica o modo de mesclagem Hard Light (Multiply/Screen guiado pelo overlay)."""
    return _blend_separable(base, overlay, opacity, _SEP_HARD_LIGHT, _hard_light_fn)


def blend_darken(base: Image, overlay: Image, opacity: float = 1.0) -> Image:
    """Aplica o modo de mesclagem Darken (mínimo por canal)."""
    return _blend_separable(base, overlay, opacity, _SEP_DARKEN, _darken_fn)


def blend_lighten(base: Image, overlay: Image, opacity: float = 1.0) -> Image:
    """Aplica o modo de mesclagem Lighten (máximo por canal)."""
    return _blend_separable(base, overlay, opacity, _SEP_LIGHTEN, _lighten_fn)


def blend_color_dodge(base: Image, overlay: Image, opacity: float = 1.0) -> Image:
    """Aplica o modo de mesclagem Color Dodge (subexposição/clareamento intenso)."""
    return _blend_separable(base, overlay, opacity, _SEP_COLOR_DODGE, _color_dodge_fn)


def blend_color_burn(base: Image, overlay: Image, opacity: float = 1.0) -> Image:
    """Aplica o modo de mesclagem Color Burn (escurecimento intenso de contraste)."""
    return _blend_separable(base, overlay, opacity, _SEP_COLOR_BURN, _color_burn_fn)


def blend_difference(base: Image, overlay: Image, opacity: float = 1.0) -> Image:
    """Aplica o modo de mesclagem Difference (diferença absoluta por canal)."""
    return _blend_separable(base, overlay, opacity, _SEP_DIFFERENCE, _difference_fn)


def blend_add(base: Image, overlay: Image, opacity: float = 1.0) -> Image:
    """Aplica o modo de mesclagem Add / Linear Dodge (soma aditiva com clip)."""
    return _blend_separable(base, overlay, opacity, _SEP_ADD, _add_fn)


BLEND_MODE = {
    BlendMode.NORMAL: blend_normal,
    BlendMode.NORMAL_LINEAR: blend_normal_linear,
    BlendMode.MULTIPLY: blend_multiply,
    BlendMode.SCREEN: blend_screen,
    BlendMode.OVERLAY: blend_overlay,
    BlendMode.SOFT_LIGHT: blend_soft_light,
    BlendMode.HARD_LIGHT: blend_hard_light,
    BlendMode.DARKEN: blend_darken,
    BlendMode.LIGHTEN: blend_lighten,
    BlendMode.COLOR_DODGE: blend_color_dodge,
    BlendMode.COLOR_BURN: blend_color_burn,
    BlendMode.DIFFERENCE: blend_difference,
    BlendMode.ADD: blend_add,
    BlendMode.HARD_MASKING: hard_masking,
    BlendMode.SOLID_FILL: solid_fill,
    BlendMode.CLIP: blend_clip,
}
