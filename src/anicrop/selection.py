from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import cv2
import numpy as np

from anicrop.color import cast_to_dtype
from anicrop.enums import ImageFormat
from anicrop.image import Image
from anicrop.spatial import Point, Region

RegionLike = Region | tuple[float, float, float, float]


def _coerce_region(ref: RegionLike) -> Region:
    """Converte Region ou tupla (x, y, w, h) em Region."""
    if isinstance(ref, Region):
        return ref
    if isinstance(ref, tuple) and len(ref) == 4:
        return Region.from_rect(*ref)
    raise TypeError(f"Expected Region or 4-tuple (x, y, w, h), got {type(ref).__name__}")


def _align_two_masks(
    a: Selection, b: Selection
) -> tuple[Region, np.ndarray, np.ndarray]:
    """Alinha duas seleções sobre a união inteira de suas regiões."""
    if a.is_empty and b.is_empty:
        return Region.from_size(1, 1), np.zeros((1, 1), dtype=np.uint8), np.zeros((1, 1), dtype=np.uint8)
    if a.is_empty:
        arr_b = b._mask_u8()
        return b._region, np.zeros_like(arr_b), arr_b.copy()
    if b.is_empty:
        arr_a = a._mask_u8()
        return a._region, arr_a.copy(), np.zeros_like(arr_a)

    x0 = math.floor(min(a._region.x.start, b._region.x.start))
    y0 = math.floor(min(a._region.y.start, b._region.y.start))
    x1 = math.ceil(max(a._region.x.end, b._region.x.end))
    y1 = math.ceil(max(a._region.y.end, b._region.y.end))
    w = max(1, x1 - x0)
    h = max(1, y1 - y0)
    union_reg = Region.from_rect(x0, y0, w, h)

    buf_a = np.zeros((h, w), dtype=np.uint8)
    buf_b = np.zeros((h, w), dtype=np.uint8)

    ax = int(round(a._region.x.start)) - x0
    ay = int(round(a._region.y.start)) - y0
    arr_a = a._mask_u8()
    ah, aw = arr_a.shape[:2]
    buf_a[ay:ay + ah, ax:ax + aw] = arr_a

    bx = int(round(b._region.x.start)) - x0
    by = int(round(b._region.y.start)) - y0
    arr_b = b._mask_u8()
    bh, bw = arr_b.shape[:2]
    buf_b[by:by + bh, bx:bx + bw] = arr_b

    return union_reg, buf_a, buf_b


def _normalize_fill_color(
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
            f"Cor deve ter 3 (RGB) ou 4 (RGBA) componentes, recebido {len(color)}."
        )
    return (
        max(0, min(255, int(r))),
        max(0, min(255, int(g))),
        max(0, min(255, int(b))),
        max(0, min(255, int(a))),
    )


def _trim_mask(arr: np.ndarray, origin_x: float, origin_y: float) -> Selection:
    """Recorta um array 2D uint8 para o menor retângulo não-zero (ou Selection.empty())."""
    ys, xs = np.nonzero(arr)
    if xs.size == 0:
        return Selection.empty()
    x0 = int(xs.min())
    x1 = int(xs.max()) + 1
    y0 = int(ys.min())
    y1 = int(ys.max()) + 1
    cropped = arr[y0:y1, x0:x1].copy()
    reg = Region.from_rect(origin_x + x0, origin_y + y0, x1 - x0, y1 - y0)
    return Selection(Image(cropped, ImageFormat.GRAY), reg)


class Selection:
    """Região de seleção pura com máscara suave (GRAY uint8) operando sobre Image e Region."""

    def __init__(self, mask: Image, region: Region | None = None) -> None:
        if mask.format != ImageFormat.GRAY:
            raise ValueError(
                f"Selection mask must use ImageFormat.GRAY, got {mask.format}."
            )
        if mask.dtype != np.uint8:
            mask = mask.to_uint8()

        self._mask: Image = mask
        if region is None:
            self._region: Region = Region.from_size(mask.width, mask.height)
        else:
            self._region = Region.from_rect(
                region.x.start, region.y.start, mask.width, mask.height
            )

    def _mask_u8(self) -> np.ndarray:
        arr = self._mask[...]
        if arr.ndim == 3:
            return arr[..., 0]
        return arr

    # ------------------------------------------------------------------
    # Propriedades básicas
    # ------------------------------------------------------------------

    @property
    def mask(self) -> Image:
        """Máscara em escala de cinza (uint8, 0..255) da seleção."""
        return self._mask

    @property
    def region(self) -> Region:
        """Região espacial coberta pelo buffer da máscara."""
        return self._region

    @property
    def is_empty(self) -> bool:
        """Retorna True se nenhum pixel estiver selecionado (máscara toda zerada)."""
        return not bool(np.any(self._mask_u8()))

    @property
    def bounds(self) -> Region | None:
        """Retorna a bounding box mínima dos pixels selecionados, ou None se vazia."""
        ys, xs = np.nonzero(self._mask_u8())
        if xs.size == 0:
            return None
        x0 = int(xs.min())
        x1 = int(xs.max()) + 1
        y0 = int(ys.min())
        y1 = int(ys.max()) + 1
        return Region.from_rect(
            self._region.x.start + x0,
            self._region.y.start + y0,
            x1 - x0,
            y1 - y0,
        )

    # ------------------------------------------------------------------
    # Construtores geométricos e baseados em Image
    # ------------------------------------------------------------------

    @classmethod
    def empty(cls) -> Selection:
        """Cria uma seleção vazia."""
        return cls(Image(np.zeros((1, 1), dtype=np.uint8), ImageFormat.GRAY), Region.from_size(1, 1))

    @classmethod
    def rect(cls, region: RegionLike) -> Selection:
        """Cria uma seleção retangular sólida (valor 255)."""
        reg = _coerce_region(region)
        w = max(1, int(round(reg.width)))
        h = max(1, int(round(reg.height)))
        arr = np.full((h, w), 255, dtype=np.uint8)
        return cls(
            Image(arr, ImageFormat.GRAY),
            Region.from_rect(reg.x.start, reg.y.start, w, h),
        )

    @classmethod
    def ellipse(cls, region: RegionLike, *, antialiased: bool = True) -> Selection:
        """Cria uma seleção elíptica inscrita em region (com antialiasing opcional)."""
        reg = _coerce_region(region)
        w = max(1, int(round(reg.width)))
        h = max(1, int(round(reg.height)))
        rx = w * 0.5
        ry = h * 0.5
        cx = rx
        cy = ry

        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        dx = (xx + 0.5 - cx) / rx
        dy = (yy + 0.5 - cy) / ry
        dist = np.sqrt(dx * dx + dy * dy)

        if antialiased:
            # Transição suave de ~1 pixel na borda usando o raio mínimo
            edge = 1.0 / max(1.0, min(rx, ry))
            alpha = np.clip((1.0 + edge * 0.5 - dist) / edge, 0.0, 1.0)
            arr = np.round(alpha * 255.0).astype(np.uint8)
        else:
            arr = np.where(dist <= 1.0, 255, 0).astype(np.uint8)

        return cls(
            Image(arr, ImageFormat.GRAY),
            Region.from_rect(reg.x.start, reg.y.start, w, h),
        )

    @classmethod
    def lasso(
        cls,
        points: Sequence[tuple[float, float] | Point],
        *,
        antialiased: bool = True,
    ) -> Selection:
        """Cria uma seleção poligonal livre (laço) a partir de 3 ou mais pontos."""
        if len(points) < 3:
            raise ValueError(
                f"Selection.lasso requires at least 3 points, got {len(points)}."
            )
        pts = np.array([(float(p[0]), float(p[1])) for p in points], dtype=np.float64)
        min_x = math.floor(float(pts[:, 0].min()))
        min_y = math.floor(float(pts[:, 1].min()))
        max_x = math.ceil(float(pts[:, 0].max())) + 1
        max_y = math.ceil(float(pts[:, 1].max())) + 1
        w = max(1, max_x - min_x)
        h = max(1, max_y - min_y)

        local_pts = np.round(pts - np.array([min_x, min_y])).astype(np.int32)
        arr = np.zeros((h, w), dtype=np.uint8)
        line_type = cv2.LINE_AA if antialiased else cv2.LINE_8
        cv2.fillPoly(arr, [local_pts.reshape((-1, 1, 2))], color=255, lineType=line_type)
        return _trim_mask(arr, float(min_x), float(min_y))

    @classmethod
    def from_alpha(
        cls,
        image: Image,
        region: Region | None = None,
        *,
        threshold: int = 0,
    ) -> Selection:
        """Cria uma seleção a partir do canal alfa de uma Image (preserva suavidade se threshold=0)."""
        base_reg = (
            Region.from_size(image.width, image.height) if region is None else region
        )
        if not image.has_alpha:
            return cls.rect(
                Region.from_rect(
                    base_reg.x.start, base_reg.y.start, image.width, image.height
                )
            )

        u8_img = image if image.dtype == np.uint8 else image.to_uint8()
        alpha = u8_img[..., -1].copy()
        if threshold > 0:
            alpha = np.where(alpha >= threshold, 255, 0).astype(np.uint8)
        return _trim_mask(alpha, base_reg.x.start, base_reg.y.start)

    @classmethod
    def from_magic_wand(
        cls,
        image: Image,
        seed: tuple[float, float] | Point,
        *,
        region: Region | None = None,
        tolerance: int = 32,
        connectivity: int = 4,
        contiguous: bool = True,
    ) -> Selection:
        """Cria seleção por similaridade de cor a partir do ponto semente (Varinha Mágica)."""
        if tolerance < 0:
            raise ValueError(f"tolerance must be non-negative, got {tolerance}.")
        if connectivity not in (4, 8):
            raise ValueError(f"connectivity must be 4 or 8, got {connectivity}.")

        base_reg = (
            Region.from_size(image.width, image.height) if region is None else region
        )
        sx = int(math.floor(float(seed[0]) - base_reg.x.start))
        sy = int(math.floor(float(seed[1]) - base_reg.y.start))
        if sx < 0 or sy < 0 or sx >= image.width or sy >= image.height:
            return cls.empty()

        u8_arr = (image if image.dtype == np.uint8 else image.to_uint8())[...]
        if u8_arr.ndim == 2:
            seed_val = int(u8_arr[sy, sx])
            diff = np.abs(u8_arr.astype(np.int16) - seed_val)
        else:
            seed_val_arr = u8_arr[sy, sx].astype(np.int16)
            diff = np.max(np.abs(u8_arr.astype(np.int16) - seed_val_arr), axis=-1)

        within = (diff <= tolerance).astype(np.uint8)
        if contiguous:
            _, labels = cv2.connectedComponents(within, connectivity=connectivity)
            target_label = int(labels[sy, sx])
            mask = np.where(labels == target_label, 255, 0).astype(np.uint8)
        else:
            mask = (within * 255).astype(np.uint8)

        return _trim_mask(mask, base_reg.x.start, base_reg.y.start)

    @classmethod
    def from_color_range(
        cls,
        image: Image,
        color: int | Sequence[int],
        *,
        region: Region | None = None,
        tolerance: int = 32,
        fuzziness: float = 0.0,
    ) -> Selection:
        """Seleciona todos os pixels da imagem próximos à cor alvo, com transição suave opcional."""
        if tolerance < 0:
            raise ValueError(f"tolerance must be non-negative, got {tolerance}.")
        if fuzziness < 0.0:
            raise ValueError(f"fuzziness must be non-negative, got {fuzziness}.")

        base_reg = (
            Region.from_size(image.width, image.height) if region is None else region
        )
        u8_arr = (image if image.dtype == np.uint8 else image.to_uint8())[...]

        if u8_arr.ndim == 2:
            target_val = int(color) if isinstance(color, (int, float)) else int(color[0])
            dist = np.abs(u8_arr.astype(np.float32) - float(target_val))
        else:
            ch = u8_arr.shape[2]
            if isinstance(color, (int, float)):
                target_vec = np.full((ch,), float(color), dtype=np.float32)
            else:
                seq = [float(c) for c in color]
                if len(seq) == 3 and ch == 4:
                    seq.append(255.0)
                elif len(seq) != ch:
                    raise ValueError(
                        f"Color has {len(seq)} channels, expected {ch} for {image.format}."
                    )
                target_vec = np.array(seq, dtype=np.float32)
            dist = np.max(np.abs(u8_arr.astype(np.float32) - target_vec), axis=-1)

        if fuzziness <= 0.0:
            mask = np.where(dist <= float(tolerance), 255, 0).astype(np.uint8)
        else:
            t_low = float(tolerance)
            alpha = np.clip(1.0 - (dist - t_low) / float(fuzziness), 0.0, 1.0)
            mask = np.round(alpha * 255.0).astype(np.uint8)

        return _trim_mask(mask, base_reg.x.start, base_reg.y.start)

    # ------------------------------------------------------------------
    # Álgebra booleana e refinamento (operações puras)
    # ------------------------------------------------------------------

    def union(self, other: Selection) -> Selection:
        """Retorna a união (OR) entre esta seleção e outra."""
        reg, buf_a, buf_b = _align_two_masks(self, other)
        return _trim_mask(np.maximum(buf_a, buf_b), reg.x.start, reg.y.start)

    def intersect(self, other: Selection) -> Selection:
        """Retorna a interseção (AND) entre esta seleção e outra."""
        if self.is_empty or other.is_empty or not self._region.overlaps(other._region):
            return Selection.empty()
        reg, buf_a, buf_b = _align_two_masks(self, other)
        return _trim_mask(np.minimum(buf_a, buf_b), reg.x.start, reg.y.start)

    def subtract(self, other: Selection) -> Selection:
        """Subtrai a seleção other desta seleção."""
        if self.is_empty:
            return Selection.empty()
        if other.is_empty or not self._region.overlaps(other._region):
            return self.copy()
        reg, buf_a, buf_b = _align_two_masks(self, other)
        res = np.clip(buf_a.astype(np.int16) - buf_b.astype(np.int16), 0, 255).astype(
            np.uint8
        )
        return _trim_mask(res, reg.x.start, reg.y.start)

    def xor(self, other: Selection) -> Selection:
        """Retorna a diferença simétrica (XOR) entre esta seleção e outra."""
        reg, buf_a, buf_b = _align_two_masks(self, other)
        res = np.abs(buf_a.astype(np.int16) - buf_b.astype(np.int16)).astype(np.uint8)
        return _trim_mask(res, reg.x.start, reg.y.start)

    def __or__(self, other: Selection) -> Selection:
        return self.union(other)

    def __and__(self, other: Selection) -> Selection:
        return self.intersect(other)

    def __sub__(self, other: Selection | tuple[float, float] | Point) -> Selection:
        if isinstance(other, Selection):
            return self.subtract(other)
        return self.translate(-float(other[0]), -float(other[1]))

    def __xor__(self, other: Selection) -> Selection:
        return self.xor(other)

    def __add__(self, offset: tuple[float, float] | Point) -> Selection:
        return self.translate(float(offset[0]), float(offset[1]))

    def translate(self, dx: float, dy: float) -> Selection:
        """Retorna uma cópia da seleção deslocada em (dx, dy)."""
        new_reg = self._region + (float(dx), float(dy))
        return Selection(Image(self._mask_u8().copy(), ImageFormat.GRAY), new_reg)

    def trim(self) -> Selection:
        """Retorna uma versão compactada à menor bounding box não-zero."""
        return _trim_mask(self._mask_u8(), self._region.x.start, self._region.y.start)

    def invert(self, bounds: RegionLike) -> Selection:
        """Inverte a seleção dentro dos limites informados (255 - mask)."""
        b_reg = _coerce_region(bounds)
        full = Selection.rect(b_reg)
        return full.subtract(self)

    def feather(self, radius: float) -> Selection:
        """Suaviza as bordas da seleção aplicando desfoque Gaussiano com expansão segura."""
        if radius < 0.0:
            raise ValueError(f"feather radius must be non-negative, got {radius}.")
        if radius == 0.0 or self.is_empty:
            return self.copy()

        pad = max(1, math.ceil(3.0 * float(radius)))
        src = self._mask_u8()
        sh, sw = src.shape[:2]
        padded = np.zeros((sh + 2 * pad, sw + 2 * pad), dtype=np.uint8)
        padded[pad:pad + sh, pad:pad + sw] = src
        blurred = cv2.GaussianBlur(padded, (0, 0), sigmaX=float(radius), sigmaY=float(radius))
        return _trim_mask(
            blurred, self._region.x.start - pad, self._region.y.start - pad
        )

    def expand(self, pixels: int) -> Selection:
        """Expande a área selecionada em pixels usando elemento estruturante elíptico."""
        if pixels < 0:
            raise ValueError(f"expand pixels must be non-negative, got {pixels}.")
        if pixels == 0 or self.is_empty:
            return self.copy()

        src = self._mask_u8()
        sh, sw = src.shape[:2]
        pad = int(pixels)
        padded = np.zeros((sh + 2 * pad, sw + 2 * pad), dtype=np.uint8)
        padded[pad:pad + sh, pad:pad + sw] = src
        ksize = 2 * pad + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        dilated = cv2.dilate(padded, kernel)
        return _trim_mask(
            dilated, self._region.x.start - pad, self._region.y.start - pad
        )

    def contract(self, pixels: int) -> Selection:
        """Contrai a área selecionada em pixels usando erosão com elemento elíptico."""
        if pixels < 0:
            raise ValueError(f"contract pixels must be non-negative, got {pixels}.")
        if pixels == 0 or self.is_empty:
            return self.copy()

        src = self._mask_u8()
        sh, sw = src.shape[:2]
        pad = int(pixels)
        padded = np.zeros((sh + 2 * pad, sw + 2 * pad), dtype=np.uint8)
        padded[pad:pad + sh, pad:pad + sw] = src
        ksize = 2 * pad + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        eroded = cv2.erode(padded, kernel)
        inner = eroded[pad:pad + sh, pad:pad + sw]
        return _trim_mask(inner, self._region.x.start, self._region.y.start)

    def contours(self, threshold: int = 128) -> list[np.ndarray]:
        """Retorna lista de contornos (arrays Nx2 em coordenadas globais) para renderização em UI."""
        if self.is_empty:
            return []
        binary = np.where(self._mask_u8() >= threshold, 255, 0).astype(np.uint8)
        raw_contours, _ = cv2.findContours(
            binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
        )
        ox = float(self._region.x.start)
        oy = float(self._region.y.start)
        result: list[np.ndarray] = []
        for cnt in raw_contours:
            pts = cnt.reshape(-1, 2).astype(np.float64)
            pts[:, 0] += ox
            pts[:, 1] += oy
            result.append(pts)
        return result

    # ------------------------------------------------------------------
    # Operações puras sobre Image (extract, erase, fill)
    # ------------------------------------------------------------------

    def _compute_overlap(
        self, image: Image, image_region: Region | None
    ) -> tuple[Region, Region, Region] | None:
        """Calcula (overlap_global, img_local_region, sel_local_region) ou None."""
        if self.is_empty:
            return None
        img_reg = (
            Region.from_size(image.width, image.height)
            if image_region is None
            else Region.from_rect(
                image_region.x.start,
                image_region.y.start,
                image.width,
                image.height,
            )
        )
        if not self._region.overlaps(img_reg):
            return None

        overlap = self._region & img_reg
        img_local = img_reg.overlap_with(overlap)
        sel_local = self._region.overlap_with(overlap)
        if int(round(overlap.width)) <= 0 or int(round(overlap.height)) <= 0:
            return None
        return overlap, img_local, sel_local

    def extract(
        self,
        image: Image,
        image_region: Region | None = None,
    ) -> tuple[Image, Region] | None:
        """Extrai/recorta os pixels da imagem modulados pela seleção (útil para cópia e clipping de patches)."""
        ov = self._compute_overlap(image, image_region)
        if ov is None:
            return None
        overlap, img_local, sel_local = ov

        sel_slice = self._mask[sel_local]
        if sel_slice.ndim == 3:
            sel_slice = sel_slice[..., 0]
        if not np.any(sel_slice):
            return None

        cropped = image.crop(img_local)
        if not cropped.has_alpha:
            cropped = cropped.to_format(cropped.format.with_alpha)

        arr = cropped[...].copy()
        dt = arr.dtype
        factor = sel_slice.astype(np.float32) / 255.0
        new_alpha = arr[..., -1].astype(np.float32) * factor
        arr[..., -1] = cast_to_dtype(new_alpha, dt)
        return Image(arr, cropped.format), overlap

    def erase(
        self,
        image: Image,
        image_region: Region | None = None,
        *,
        in_place: bool = False,
    ) -> Image:
        """Apaga (atenua o canal alfa) da imagem nos pixels cobertos pela seleção."""
        ov = self._compute_overlap(image, image_region)
        if ov is None:
            return image if in_place else image.crop()
        _, img_local, sel_local = ov

        sel_slice = self._mask[sel_local]
        if sel_slice.ndim == 3:
            sel_slice = sel_slice[..., 0]

        if in_place:
            target = image
            arr = target[img_local]
        else:
            target = image.crop()
            if not target.has_alpha:
                target = target.to_format(target.format.with_alpha)
            arr = target[img_local]

        keep = 1.0 - (sel_slice.astype(np.float32) / 255.0)
        if target.has_alpha:
            new_alpha = arr[..., -1].astype(np.float32) * keep
            arr[..., -1] = cast_to_dtype(new_alpha, arr.dtype)
        else:
            if arr.ndim == 2:
                arr[...] = cast_to_dtype(arr.astype(np.float32) * keep, arr.dtype)
            else:
                arr[...] = cast_to_dtype(
                    arr.astype(np.float32) * keep[..., None], arr.dtype
                )
        return target

    def fill(
        self,
        color: tuple[int, int, int] | tuple[int, int, int, int],
        *,
        format: ImageFormat = ImageFormat.RGBA,
        dtype: Any = np.uint8,
    ) -> tuple[Image, Region]:
        """Gera uma Image preenchida com color modulada pela máscara da seleção."""
        r, g, b, a = _normalize_fill_color(color)
        mask_u8 = self._mask_u8()
        h, w = mask_u8.shape[:2]

        rgba = np.empty((h, w, 4), dtype=np.uint8)
        rgba[..., 0] = r
        rgba[..., 1] = g
        rgba[..., 2] = b
        if a < 255:
            rgba[..., 3] = np.clip(
                np.round(mask_u8.astype(np.float32) * (float(a) / 255.0)), 0, 255
            ).astype(np.uint8)
        else:
            rgba[..., 3] = mask_u8

        img = Image(rgba, ImageFormat.RGBA)
        if format != ImageFormat.RGBA:
            img = img.to_format(format)
        resolved_dtype = np.dtype(dtype)
        if resolved_dtype != np.uint8:
            img = img.to_dtype(resolved_dtype)
        return img, self._region

    # ------------------------------------------------------------------
    # Ciclo de vida, cópia, igualdade e Cacheable
    # ------------------------------------------------------------------

    def copy(self) -> Selection:
        """Retorna uma cópia isolada desta seleção."""
        return Selection(Image(self._mask_u8().copy(), ImageFormat.GRAY), self._region)

    def __copy__(self) -> Selection:
        return self.copy()

    def close(self) -> None:
        """Libera o buffer de máscara associado a esta seleção."""
        self._mask.close()

    def cache_state(self) -> dict[str, Any]:
        """Retorna estado observável para protocolo Cacheable."""
        return {
            "region": self._region,
            "mask_bytes": self._mask_u8().tobytes(),
        }

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Selection):
            return False
        if self.is_empty and other.is_empty:
            return True
        return self._region == other._region and np.array_equal(
            self._mask_u8(), other._mask_u8()
        )

    def __repr__(self) -> str:
        return f"Selection(region={self._region}, empty={self.is_empty})"


__all__ = ["Selection"]
