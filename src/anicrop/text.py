from __future__ import annotations

import copy
import html
import math
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from anicrop.blend import blend_normal
from anicrop.command import FieldSnapshotCommand
from anicrop.enums import ImageFormat, TextAlign
from anicrop.history import Track
from anicrop.image import Image
from anicrop.interfaces.text import AbstractTextRenderer
from anicrop.io.vips import _vips_to_numpy, is_vips_available, pyvips
from anicrop.spatial import Region
from anicrop.text_path import TextPath
from anicrop.transform import calculate_new_corners, mat_rotation, mat_translation

_PANGO_ALIGN_MAP: dict[TextAlign, str] = {
    TextAlign.LEFT: "low",
    TextAlign.CENTER: "centre",
    TextAlign.RIGHT: "high",
}


def _normalize_color(
    color: tuple[int, int, int] | tuple[int, int, int, int],
) -> tuple[int, int, int, int]:
    """Normaliza tupla RGB ou RGBA para RGBA 8-bit com valores clampados em [0, 255]."""
    if len(color) == 3:
        r, g, b = color
        a = 255
    elif len(color) == 4:
        r, g, b, a = color
    else:
        raise ValueError(
            f"Cor de texto deve ter 3 (RGB) ou 4 (RGBA) componentes, recebido {len(color)}."
        )
    return (
        max(0, min(255, int(r))),
        max(0, min(255, int(g))),
        max(0, min(255, int(b))),
        max(0, min(255, int(a))),
    )


class EditText:
    """Modelo editável de texto e tipografia injetável em uma TextLayer."""

    @classmethod
    def history_spec(cls) -> dict[str, Track]:
        text_snap = FieldSnapshotCommand.for_fields("_text")
        return {
            "insert": Track(text_snap),
            "delete": Track(text_snap),
            "append": Track(text_snap),
            "replace": Track(text_snap),
            "clear": Track(text_snap),
        }

    def __init__(
        self,
        text: str = "",
        *,
        font: str = "sans",
        font_file: str | Path | None = None,
        font_size: float = 24.0,
        color: tuple[int, int, int] | tuple[int, int, int, int] = (255, 255, 255, 255),
        bold: bool = False,
        italic: bool = False,
        underline: bool = False,
        strikethrough: bool = False,
        align: TextAlign = TextAlign.LEFT,
        line_spacing: float = 0.0,
        letter_spacing: float = 0.0,
        path: TextPath | None = None,
    ) -> None:
        if not isinstance(text, str):
            raise TypeError(f"Expected str for text, got {type(text).__name__}")
        if font_size <= 0:
            raise ValueError(f"font_size deve ser positivo, recebido {font_size}")
        if path is not None and not isinstance(path, TextPath):
            raise TypeError(f"Expected TextPath or None, got {type(path).__name__}")

        self._text: str = text
        self._font: str = font
        self._font_file: Path | None = Path(font_file) if font_file is not None else None
        self._font_size: float = float(font_size)
        self._color: tuple[int, int, int, int] = _normalize_color(color)
        self._bold: bool = bool(bold)
        self._italic: bool = bool(italic)
        self._underline: bool = bool(underline)
        self._strikethrough: bool = bool(strikethrough)
        self._align: TextAlign = align
        self._line_spacing: float = float(line_spacing)
        self._letter_spacing: float = float(letter_spacing)
        self._path: TextPath | None = path

    @property
    def text(self) -> str:
        return self._text

    @text.setter
    def text(self, value: str) -> None:
        if not isinstance(value, str):
            raise TypeError(f"Expected str for text, got {type(value).__name__}")
        self._text = value

    @property
    def font(self) -> str:
        return self._font

    @font.setter
    def font(self, value: str) -> None:
        self._font = str(value)

    @property
    def font_file(self) -> Path | None:
        return self._font_file

    @font_file.setter
    def font_file(self, value: str | Path | None) -> None:
        self._font_file = Path(value) if value is not None else None

    @property
    def font_size(self) -> float:
        return self._font_size

    @font_size.setter
    def font_size(self, value: float) -> None:
        val = float(value)
        if val <= 0:
            raise ValueError(f"font_size deve ser positivo, recebido {value}")
        self._font_size = val

    @property
    def color(self) -> tuple[int, int, int, int]:
        return self._color

    @color.setter
    def color(self, value: tuple[int, int, int] | tuple[int, int, int, int]) -> None:
        self._color = _normalize_color(value)

    @property
    def bold(self) -> bool:
        return self._bold

    @bold.setter
    def bold(self, value: bool) -> None:
        self._bold = bool(value)

    @property
    def italic(self) -> bool:
        return self._italic

    @italic.setter
    def italic(self, value: bool) -> None:
        self._italic = bool(value)

    @property
    def underline(self) -> bool:
        return self._underline

    @underline.setter
    def underline(self, value: bool) -> None:
        self._underline = bool(value)

    @property
    def strikethrough(self) -> bool:
        return self._strikethrough

    @strikethrough.setter
    def strikethrough(self, value: bool) -> None:
        self._strikethrough = bool(value)

    @property
    def align(self) -> TextAlign:
        return self._align

    @align.setter
    def align(self, value: TextAlign) -> None:
        if not isinstance(value, TextAlign):
            raise TypeError(f"Expected TextAlign, got {type(value).__name__}")
        self._align = value

    @property
    def line_spacing(self) -> float:
        return self._line_spacing

    @line_spacing.setter
    def line_spacing(self, value: float) -> None:
        self._line_spacing = float(value)

    @property
    def letter_spacing(self) -> float:
        return self._letter_spacing

    @letter_spacing.setter
    def letter_spacing(self, value: float) -> None:
        self._letter_spacing = float(value)

    @property
    def path(self) -> TextPath | None:
        """Curva paramétrica opcional para posicionar o texto glifo por glifo (Text on a Path)."""
        return self._path

    @path.setter
    def path(self, value: TextPath | None) -> None:
        if value is not None and not isinstance(value, TextPath):
            raise TypeError(f"Expected TextPath or None, got {type(value).__name__}")
        self._path = value

    def insert(self, index: int, value: str) -> None:
        """Insere caracteres na posição informada (suporta índices negativos como listas)."""
        if not isinstance(value, str):
            raise TypeError(f"Expected str, got {type(value).__name__}")
        if index < 0:
            index = max(0, len(self._text) + index)
        self._text = self._text[:index] + value + self._text[index:]

    def delete(self, start: int, end: int | None = None) -> None:
        """Remove o caractere em start ou a fatia [start:end] do texto."""
        length = len(self._text)
        if start < 0:
            start = max(0, length + start)
        if end is None:
            end = start + 1
        elif end < 0:
            end = max(0, length + end)
        if end < start:
            end = start
        self._text = self._text[:start] + self._text[end:]

    def append(self, value: str) -> None:
        """Anexa texto ao final do conteúdo atual."""
        if not isinstance(value, str):
            raise TypeError(f"Expected str, got {type(value).__name__}")
        self._text += value

    def replace(self, old: str, new: str, count: int = -1) -> None:
        """Substitui ocorrências de old por new no conteúdo atual."""
        self._text = self._text.replace(old, new, count)

    def clear(self) -> None:
        """Limpa completamente o conteúdo textual."""
        self._text = ""

    def cache_state(self) -> dict[str, Any]:
        """Retorna estado observável completo para invalidação de cache (protocolo Cacheable)."""
        return {
            "text": self._text,
            "font": self._font,
            "font_file": str(self._font_file) if self._font_file is not None else None,
            "font_size": self._font_size,
            "color": self._color,
            "bold": self._bold,
            "italic": self._italic,
            "underline": self._underline,
            "strikethrough": self._strikethrough,
            "align": self._align,
            "line_spacing": self._line_spacing,
            "letter_spacing": self._letter_spacing,
            "path": self._path.cache_state() if self._path is not None else None,
        }

    def __len__(self) -> int:
        return len(self._text)

    def __str__(self) -> str:
        return self._text

    def __repr__(self) -> str:
        return (
            f"EditText(text={self._text!r}, font={self._font!r}, "
            f"font_size={self._font_size}, color={self._color})"
        )

    def __copy__(self) -> EditText:
        return EditText(
            self._text,
            font=self._font,
            font_file=self._font_file,
            font_size=self._font_size,
            color=self._color,
            bold=self._bold,
            italic=self._italic,
            underline=self._underline,
            strikethrough=self._strikethrough,
            align=self._align,
            line_spacing=self._line_spacing,
            letter_spacing=self._letter_spacing,
            path=copy.copy(self._path) if self._path is not None else None,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, EditText):
            return NotImplemented
        return self.cache_state() == other.cache_state()

    def __hash__(self) -> int:
        return hash(
            (
                self._text,
                self._font,
                str(self._font_file) if self._font_file is not None else None,
                self._font_size,
                self._color,
                self._bold,
                self._italic,
                self._underline,
                self._strikethrough,
                self._align,
                self._line_spacing,
                self._letter_spacing,
                self._path,
            )
        )


def _build_pango_markup(
    edit_text: EditText,
    text_override: str | None = None,
    scale: float = 1.0,
) -> str:
    """Gera Pango Markup seguro com escape HTML e atributos de estilo do EditText."""
    r, g, b, _ = edit_text.color
    attrs = [f'foreground="#{r:02x}{g:02x}{b:02x}"']
    if edit_text.bold:
        attrs.append('weight="bold"')
    if edit_text.italic:
        attrs.append('style="italic"')
    if edit_text.underline:
        attrs.append('underline="single"')
    if edit_text.strikethrough:
        attrs.append('strikethrough="true"')
    if text_override is None and edit_text.letter_spacing != 0.0:
        pango_ls = int(round(edit_text.letter_spacing * scale * 1024.0))
        attrs.append(f'letter_spacing="{pango_ls}"')

    raw = edit_text.text if text_override is None else text_override
    escaped = html.escape(raw)
    return f"<span {' '.join(attrs)}>{escaped}</span>"


def _empty_text_size(edit_text: EditText) -> tuple[float, float]:
    """Dimensão mínima segura para texto vazio ou apenas espaços em branco."""
    return (1.0, max(1.0, float(edit_text.font_size)))


def _pad_glyph_straight_alpha(src: np.ndarray, pad: int = 2) -> np.ndarray:
    """Adiciona borda transparente replicando RGB para evitar halo escuro no warp cúbico."""
    sh, sw = src.shape[:2]
    buf = np.zeros((sh + 2 * pad, sw + 2 * pad, 4), dtype=np.uint8)
    if sh == 0 or sw == 0:
        return buf
    buf[pad:pad + sh, pad:pad + sw] = src
    buf[:pad, pad:pad + sw, :3] = src[0:1, :, :3]
    buf[pad + sh:, pad:pad + sw, :3] = src[-1:, :, :3]
    buf[:, :pad, :3] = buf[:, pad:pad + 1, :3]
    buf[:, pad + sw:, :3] = buf[:, pad + sw - 1:pad + sw, :3]
    return buf


def _layout_glyphs_on_path(
    glyph_specs: list[tuple[np.ndarray | None, float, float, float]],
    edit_text: EditText,
    path: TextPath,
    scale: float,
) -> tuple[list[tuple[np.ndarray, np.ndarray, tuple[float, float, float, float]]], int, int, int, int]:
    """Calcula transformações individuais e bounding box global para glifos sobre um TextPath."""
    extra_ls = edit_text.letter_spacing * scale
    total_adv = sum(adv for _, _, _, adv in glyph_specs)
    if len(glyph_specs) > 1:
        total_adv += extra_ls * (len(glyph_specs) - 1)

    if edit_text.align == TextAlign.CENTER:
        cursor = -total_adv * 0.5
    elif edit_text.align == TextAlign.RIGHT:
        cursor = -total_adv
    else:
        cursor = 0.0

    placed: list[tuple[np.ndarray, np.ndarray, tuple[float, float, float, float]]] = []
    g_min_x = float("inf")
    g_min_y = float("inf")
    g_max_x = float("-inf")
    g_max_y = float("-inf")

    for glyph_arr, anchor_x, anchor_y, adv in glyph_specs:
        center_s = cursor + adv * 0.5
        cursor += adv + extra_ls
        if glyph_arr is None:
            continue

        px, py, angle_deg = path.sample(center_s / scale)
        world_m = (
            mat_translation(px * scale, py * scale)
            @ mat_rotation(angle_deg)
            @ mat_translation(-anchor_x, -anchor_y)
        )
        gh, gw = glyph_arr.shape[:2]
        x0, y0, x1, y1 = calculate_new_corners(world_m, (float(gw), float(gh)))
        placed.append((glyph_arr, world_m, (x0, y0, x1, y1)))
        g_min_x = min(g_min_x, x0)
        g_min_y = min(g_min_y, y0)
        g_max_x = max(g_max_x, x1)
        g_max_y = max(g_max_y, y1)

    if not placed:
        w, h = _empty_text_size(edit_text)
        return [], 0, 0, max(1, int(round(w * scale))), max(1, int(round(h * scale)))

    min_xi = math.floor(g_min_x) - 1
    min_yi = math.floor(g_min_y) - 1
    max_xi = math.ceil(g_max_x) + 1
    max_yi = math.ceil(g_max_y) + 1
    out_w = max(1, max_xi - min_xi)
    out_h = max(1, max_yi - min_yi)
    return placed, min_xi, min_yi, out_w, out_h


def _render_glyphs_on_path(
    glyph_specs: list[tuple[np.ndarray | None, float, float, float]],
    edit_text: EditText,
    path: TextPath,
    scale: float,
    dtype: np.dtype,
) -> Image:
    """Compoe glifos rotacionados individualmente ao longo de um TextPath com antialiasing limpo."""
    placed, min_xi, min_yi, out_w, out_h = _layout_glyphs_on_path(
        glyph_specs, edit_text, path, scale
    )
    canvas = Image.new((out_w, out_h), ImageFormat.RGBA, dtype=np.uint8)
    pad = 2
    t_pad = mat_translation(-float(pad), -float(pad))

    for glyph_arr, world_m, (bx0, by0, bx1, by1) in placed:
        dx0 = max(0, math.floor(bx0) - 1 - min_xi)
        dy0 = max(0, math.floor(by0) - 1 - min_yi)
        dx1 = min(out_w, math.ceil(bx1) + 1 - min_xi)
        dy1 = min(out_h, math.ceil(by1) + 1 - min_yi)
        pw = dx1 - dx0
        ph = dy1 - dy0
        if pw <= 0 or ph <= 0:
            continue

        padded = _pad_glyph_straight_alpha(glyph_arr, pad=pad)
        m_patch = (
            mat_translation(-float(min_xi + dx0), -float(min_yi + dy0))
            @ world_m
            @ t_pad
        )
        warped = cv2.warpAffine(
            padded,
            m_patch[:2, :],
            (pw, ph),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        )
        blend_normal(
            canvas.view(Region.from_rect(dx0, dy0, pw, ph)),
            Image(warped, ImageFormat.RGBA),
        )

    alpha_color = edit_text.color[3]
    if alpha_color < 255:
        arr = canvas[...].copy()
        factor = float(alpha_color) / 255.0
        arr[..., 3] = np.clip(
            np.round(arr[..., 3].astype(np.float32) * factor), 0, 255
        ).astype(np.uint8)
        canvas = Image(arr, ImageFormat.RGBA)

    if dtype != np.uint8:
        canvas = canvas.to_dtype(dtype)
    return canvas


def _state_cache_key(
    edit_text: EditText,
    max_width: float | None,
) -> tuple[Any, ...]:
    width_key = None if max_width is None else round(float(max_width), 2)
    path_key = edit_text.path.cache_key() if edit_text.path is not None else None
    return (
        edit_text.text,
        edit_text.font,
        str(edit_text.font_file) if edit_text.font_file is not None else None,
        edit_text.font_size,
        edit_text.bold,
        edit_text.italic,
        edit_text.underline,
        edit_text.strikethrough,
        edit_text.align,
        edit_text.line_spacing,
        edit_text.letter_spacing,
        width_key,
        path_key,
    )


class PyvipsTextRenderer(AbstractTextRenderer):
    """Motor de texto nativo em C baseado em Pango + Cairo via libvips/pyvips."""

    def __init__(self, measure_cache_size: int = 256) -> None:
        if pyvips is None:
            raise ImportError(
                "pyvips não está instalado. Instale pyvips ou use OpenCVTextRenderer."
            )
        self._measure_cache: OrderedDict[tuple[Any, ...], tuple[float, float]] = (
            OrderedDict()
        )
        self._measure_cache_size = measure_cache_size
        self._lock = threading.Lock()

    def _build_vips_text(
        self,
        edit_text: EditText,
        max_width: float | None,
        scale: float,
        text_override: str | None = None,
    ) -> Any:
        markup = _build_pango_markup(
            edit_text, text_override=text_override, scale=scale
        )
        dpi = max(1, int(round(72.0 * scale)))
        kwargs: dict[str, Any] = {
            "font": f"{edit_text.font} {edit_text.font_size:g}",
            "dpi": dpi,
            "align": _PANGO_ALIGN_MAP[edit_text.align],
            "rgba": True,
        }
        if text_override is None and max_width is not None and max_width > 0:
            kwargs["width"] = max(1, int(round(max_width * scale)))
        if text_override is None and edit_text.line_spacing != 0.0:
            kwargs["spacing"] = int(round(edit_text.line_spacing * scale))
        if edit_text.font_file is not None:
            kwargs["fontfile"] = str(edit_text.font_file)

        return pyvips.Image.text(markup, **kwargs)

    def _collect_path_glyphs(
        self,
        edit_text: EditText,
        scale: float,
    ) -> list[tuple[np.ndarray | None, float, float, float]]:
        ref = self._build_vips_text(edit_text, max_width=None, scale=scale, text_override="H")
        baseline_y = float(ref.yoffset + ref.height)
        space_adv = max(2.0, float(ref.width) * 0.48)
        glyph_gap = max(1.0, float(edit_text.font_size) * 0.06 * scale)

        flat_text = edit_text.text.replace("\n", " ")
        glyph_cache: dict[str, tuple[np.ndarray, float, float, float]] = {}
        specs: list[tuple[np.ndarray | None, float, float, float]] = []

        for ch in flat_text:
            if ch.isspace():
                specs.append((None, 0.0, 0.0, space_adv))
                continue
            cached = glyph_cache.get(ch)
            if cached is None:
                vips_g = self._build_vips_text(
                    edit_text, max_width=None, scale=scale, text_override=ch
                )
                arr = _vips_to_numpy(vips_g)
                anchor_x = float(vips_g.width) * 0.5
                anchor_y = baseline_y - float(vips_g.yoffset)
                adv = float(vips_g.width) + max(0.0, float(vips_g.xoffset)) + glyph_gap
                cached = (arr, anchor_x, anchor_y, adv)
                glyph_cache[ch] = cached
            specs.append(cached)
        return specs

    def measure(
        self,
        edit_text: EditText,
        max_width: float | None = None,
    ) -> tuple[float, float]:
        if not edit_text.text.strip():
            return _empty_text_size(edit_text)

        key = _state_cache_key(edit_text, max_width)
        with self._lock:
            cached = self._measure_cache.get(key)
            if cached is not None:
                self._measure_cache.move_to_end(key)
                return cached

        if edit_text.path is not None:
            glyph_specs = self._collect_path_glyphs(edit_text, scale=1.0)
            _, _, _, out_w, out_h = _layout_glyphs_on_path(
                glyph_specs, edit_text, edit_text.path, scale=1.0
            )
            size = (float(out_w), float(out_h))
        else:
            vips_img = self._build_vips_text(edit_text, max_width=max_width, scale=1.0)
            text_w = (
                float(max(1, int(round(max_width))))
                if max_width is not None and max_width > 0
                else float(max(1, vips_img.width))
            )
            size = (text_w, float(max(1, vips_img.height)))

        with self._lock:
            self._measure_cache[key] = size
            if len(self._measure_cache) > self._measure_cache_size:
                self._measure_cache.popitem(last=False)
        return size

    def render(
        self,
        edit_text: EditText,
        *,
        max_width: float | None = None,
        scale: float = 1.0,
        dtype: Any = np.uint8,
    ) -> Image:
        resolved_dtype = np.dtype(dtype)
        safe_scale = max(0.1, float(scale))

        if not edit_text.text.strip():
            w, h = _empty_text_size(edit_text)
            return Image.new(
                (max(1, int(round(w * safe_scale))), max(1, int(round(h * safe_scale)))),
                ImageFormat.RGBA,
                dtype=resolved_dtype,
            )

        if edit_text.path is not None:
            glyph_specs = self._collect_path_glyphs(edit_text, scale=safe_scale)
            return _render_glyphs_on_path(
                glyph_specs, edit_text, edit_text.path, safe_scale, resolved_dtype
            )

        vips_img = self._build_vips_text(
            edit_text, max_width=max_width, scale=safe_scale
        )
        arr = _vips_to_numpy(vips_img)

        alpha_color = edit_text.color[3]
        if alpha_color < 255:
            arr = arr.copy()
            factor = float(alpha_color) / 255.0
            arr[..., 3] = np.clip(
                np.round(arr[..., 3].astype(np.float32) * factor), 0, 255
            ).astype(np.uint8)

        if max_width is not None and max_width > 0:
            target_w = max(1, int(round(max_width * safe_scale)))
            cur_h, cur_w = arr.shape[:2]
            if cur_w < target_w:
                padded = np.zeros((cur_h, target_w, 4), dtype=np.uint8)
                if edit_text.align == TextAlign.CENTER:
                    offset_x = (target_w - cur_w) // 2
                elif edit_text.align == TextAlign.RIGHT:
                    offset_x = target_w - cur_w
                else:
                    offset_x = 0
                padded[:, offset_x:offset_x + cur_w, :] = arr
                arr = padded
            elif cur_w > target_w:
                arr = arr[:, :target_w, :]

        img = Image(arr, ImageFormat.RGBA)
        if resolved_dtype != np.uint8:
            img = img.to_dtype(resolved_dtype)
        return img


class OpenCVTextRenderer(AbstractTextRenderer):
    """Fallback portátil de renderização de texto baseado em OpenCV (sem libvips)."""

    _FONT_FACE = cv2.FONT_HERSHEY_SIMPLEX
    _FONT_ITALIC_FACE = cv2.FONT_HERSHEY_SIMPLEX | cv2.FONT_ITALIC

    def _font_params(self, edit_text: EditText, scale: float) -> tuple[int, float, int]:
        face = self._FONT_ITALIC_FACE if edit_text.italic else self._FONT_FACE
        font_scale = max(0.1, (edit_text.font_size / 22.0) * scale)
        thickness = max(
            1,
            int(round((2.0 if edit_text.bold else 1.0) * max(1.0, font_scale))),
        )
        return face, font_scale, thickness

    def _layout_lines(
        self,
        edit_text: EditText,
        max_width: float | None,
        scale: float,
    ) -> tuple[list[tuple[str, int, int, int]], int, int, int]:
        face, font_scale, thickness = self._font_params(edit_text, scale)
        limit_px = (
            max(1, int(round(max_width * scale)))
            if max_width is not None and max_width > 0
            else None
        )
        raw_lines = edit_text.text.split("\n")
        wrapped: list[str] = []

        for para in raw_lines:
            if limit_px is None or not para:
                wrapped.append(para)
                continue
            words = para.split(" ")
            current = ""
            for word in words:
                candidate = word if not current else f"{current} {word}"
                (cw, _), _ = cv2.getTextSize(candidate, face, font_scale, thickness)
                if current and cw > limit_px:
                    wrapped.append(current)
                    current = word
                else:
                    current = candidate
            wrapped.append(current)

        (_, sample_h), sample_base = cv2.getTextSize("Ag", face, font_scale, thickness)
        default_line_h = max(1, sample_h + sample_base)
        extra_spacing = int(round(edit_text.line_spacing * scale))

        measured: list[tuple[str, int, int, int]] = []
        max_w = 1
        total_h = 0
        for idx, line in enumerate(wrapped):
            if line:
                (lw, lh), base = cv2.getTextSize(line, face, font_scale, thickness)
                line_h = max(default_line_h, lh + base)
            else:
                lw, base = 0, sample_base
                line_h = default_line_h
            measured.append((line, lw, line_h, base))
            max_w = max(max_w, lw)
            total_h += line_h + (extra_spacing if idx > 0 else 0)

        out_w = limit_px if limit_px is not None else max_w
        out_h = max(1, total_h)
        return measured, out_w, out_h, extra_spacing

    def _collect_path_glyphs(
        self,
        edit_text: EditText,
        scale: float,
    ) -> list[tuple[np.ndarray | None, float, float, float]]:
        face, font_scale, thickness = self._font_params(edit_text, scale)
        (space_w, _), _ = cv2.getTextSize(" ", face, font_scale, thickness)
        space_adv = max(2.0, float(space_w))
        r, g, b, _ = edit_text.color
        flat_text = edit_text.text.replace("\n", " ")

        glyph_cache: dict[str, tuple[np.ndarray, float, float, float]] = {}
        specs: list[tuple[np.ndarray | None, float, float, float]] = []

        for ch in flat_text:
            if ch.isspace():
                specs.append((None, 0.0, 0.0, space_adv))
                continue
            cached = glyph_cache.get(ch)
            if cached is None:
                (gw, gh), base = cv2.getTextSize(ch, face, font_scale, thickness)
                pad_x = max(1, thickness)
                buf_w = max(1, gw + 2 * pad_x)
                buf_h = max(1, gh + base + 2)
                alpha_mask = np.zeros((buf_h, buf_w), dtype=np.uint8)
                baseline_y = gh + 1
                cv2.putText(
                    alpha_mask,
                    ch,
                    (pad_x, baseline_y),
                    face,
                    font_scale,
                    255,
                    thickness,
                    cv2.LINE_AA,
                )
                rgba = np.zeros((buf_h, buf_w, 4), dtype=np.uint8)
                rgba[..., 0] = r
                rgba[..., 1] = g
                rgba[..., 2] = b
                rgba[..., 3] = alpha_mask
                anchor_x = float(buf_w) * 0.5
                anchor_y = float(baseline_y)
                adv = float(max(1, gw)) + max(1.0, float(thickness) * 0.5)
                cached = (rgba, anchor_x, anchor_y, adv)
                glyph_cache[ch] = cached
            specs.append(cached)
        return specs

    def measure(
        self,
        edit_text: EditText,
        max_width: float | None = None,
    ) -> tuple[float, float]:
        if not edit_text.text.strip():
            return _empty_text_size(edit_text)
        if edit_text.path is not None:
            glyph_specs = self._collect_path_glyphs(edit_text, scale=1.0)
            _, _, _, out_w, out_h = _layout_glyphs_on_path(
                glyph_specs, edit_text, edit_text.path, scale=1.0
            )
            return (float(out_w), float(out_h))
        _, out_w, out_h, _ = self._layout_lines(edit_text, max_width, scale=1.0)
        return (float(out_w), float(out_h))

    def render(
        self,
        edit_text: EditText,
        *,
        max_width: float | None = None,
        scale: float = 1.0,
        dtype: Any = np.uint8,
    ) -> Image:
        resolved_dtype = np.dtype(dtype)
        safe_scale = max(0.1, float(scale))

        if not edit_text.text.strip():
            w, h = _empty_text_size(edit_text)
            return Image.new(
                (max(1, int(round(w * safe_scale))), max(1, int(round(h * safe_scale)))),
                ImageFormat.RGBA,
                dtype=resolved_dtype,
            )

        if edit_text.path is not None:
            glyph_specs = self._collect_path_glyphs(edit_text, scale=safe_scale)
            return _render_glyphs_on_path(
                glyph_specs, edit_text, edit_text.path, safe_scale, resolved_dtype
            )

        face, font_scale, thickness = self._font_params(edit_text, safe_scale)
        lines, out_w, out_h, extra_spacing = self._layout_lines(
            edit_text, max_width, scale=safe_scale
        )

        alpha_mask = np.zeros((out_h, out_w), dtype=np.uint8)
        cursor_y = 0
        for idx, (line, lw, line_h, base) in enumerate(lines):
            if idx > 0:
                cursor_y += extra_spacing
            baseline_y = cursor_y + line_h - base
            if edit_text.align == TextAlign.CENTER:
                start_x = max(0, (out_w - lw) // 2)
            elif edit_text.align == TextAlign.RIGHT:
                start_x = max(0, out_w - lw)
            else:
                start_x = 0

            if line:
                cv2.putText(
                    alpha_mask,
                    line,
                    (start_x, baseline_y),
                    face,
                    font_scale,
                    255,
                    thickness,
                    cv2.LINE_AA,
                )
                line_thick = max(1, thickness // 2)
                if edit_text.underline:
                    uy = min(out_h - 1, baseline_y + max(1, base // 2))
                    cv2.line(
                        alpha_mask,
                        (start_x, uy),
                        (min(out_w - 1, start_x + lw), uy),
                        255,
                        line_thick,
                        cv2.LINE_AA,
                    )
                if edit_text.strikethrough:
                    sy = max(0, cursor_y + (line_h - base) // 2)
                    cv2.line(
                        alpha_mask,
                        (start_x, sy),
                        (min(out_w - 1, start_x + lw), sy),
                        255,
                        line_thick,
                        cv2.LINE_AA,
                    )
            cursor_y += line_h

        r, g, b, a = edit_text.color
        rgba = np.zeros((out_h, out_w, 4), dtype=np.uint8)
        rgba[..., 0] = r
        rgba[..., 1] = g
        rgba[..., 2] = b
        if a < 255:
            rgba[..., 3] = np.clip(
                np.round(alpha_mask.astype(np.float32) * (float(a) / 255.0)), 0, 255
            ).astype(np.uint8)
        else:
            rgba[..., 3] = alpha_mask

        img = Image(rgba, ImageFormat.RGBA)
        if resolved_dtype != np.uint8:
            img = img.to_dtype(resolved_dtype)
        return img


_TEXT_RENDERERS: dict[str, AbstractTextRenderer] = {}
_DEFAULT_TEXT_RENDERER_NAME: str | None = None


def register_text_renderer(name: str, renderer: AbstractTextRenderer) -> None:
    """Registra um motor de renderização de texto pelo nome."""
    global _DEFAULT_TEXT_RENDERER_NAME
    key = name.lower()
    _TEXT_RENDERERS[key] = renderer
    if _DEFAULT_TEXT_RENDERER_NAME is None:
        _DEFAULT_TEXT_RENDERER_NAME = key


def set_default_text_renderer(renderer: str | AbstractTextRenderer) -> None:
    """Define o motor padrão de renderização de texto."""
    global _DEFAULT_TEXT_RENDERER_NAME
    if isinstance(renderer, str):
        key = renderer.lower()
        if key == "pyvips":
            key = "vips"
        if key not in _TEXT_RENDERERS:
            raise KeyError(
                f"Text renderer '{renderer}' não registrado. Disponíveis: {list(_TEXT_RENDERERS.keys())}"
            )
        _DEFAULT_TEXT_RENDERER_NAME = key
    else:
        name = renderer.__class__.__name__.lower().replace("textrenderer", "")
        if name == "pyvips":
            name = "vips"
        _TEXT_RENDERERS[name] = renderer
        _DEFAULT_TEXT_RENDERER_NAME = name


def get_text_renderer(
    name_or_instance: str | AbstractTextRenderer | None = None,
) -> AbstractTextRenderer:
    """Retorna o motor de texto solicitado ou o padrão ativo."""
    if name_or_instance is None:
        if (
            _DEFAULT_TEXT_RENDERER_NAME is None
            or _DEFAULT_TEXT_RENDERER_NAME not in _TEXT_RENDERERS
        ):
            raise RuntimeError("Nenhum motor de texto registrado no sistema.")
        return _TEXT_RENDERERS[_DEFAULT_TEXT_RENDERER_NAME]

    if isinstance(name_or_instance, str):
        key = name_or_instance.lower()
        if key == "pyvips":
            key = "vips"
        if key not in _TEXT_RENDERERS:
            raise KeyError(
                f"Text renderer '{name_or_instance}' não encontrado. Disponíveis: {list(_TEXT_RENDERERS.keys())}"
            )
        return _TEXT_RENDERERS[key]

    return name_or_instance


def get_default_text_renderer() -> AbstractTextRenderer:
    """Retorna o motor de texto padrão ativo."""
    return get_text_renderer(None)


def _quantize_text_scale(scale: float) -> float:
    """Quantiza escala para evitar explosão de re-rasterizações em animações contínuas."""
    clamped = max(0.25, min(16.0, float(scale)))
    return round(clamped * 8.0) / 8.0


def _init_default_text_renderers() -> None:
    register_text_renderer("opencv", OpenCVTextRenderer())
    if is_vips_available():
        register_text_renderer("vips", PyvipsTextRenderer())
        set_default_text_renderer("vips")


_init_default_text_renderers()

__all__ = [
    "AbstractTextRenderer",
    "EditText",
    "OpenCVTextRenderer",
    "PyvipsTextRenderer",
    "TextAlign",
    "get_default_text_renderer",
    "get_text_renderer",
    "register_text_renderer",
    "set_default_text_renderer",
    "_quantize_text_scale",
]
