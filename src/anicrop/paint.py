from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from anicrop.brush import (
    Brush,
    BrushStroke,
    PointLike,
    StrokePoint,
    _coerce_stroke_point,
)
from anicrop.color import cast_to_dtype, dtype_max_value
from anicrop.edit_layer import EditLayer
from anicrop.enums import BlendMode, ImageFormat, PaintTarget
from anicrop.image import Image
from anicrop.interfaces.container import AbstractGroupLayer
from anicrop.layer import Layer
from anicrop.reactive import unwrap_target
from anicrop.selection import Selection, _trim_mask
from anicrop.spatial import Region, rect_to_region
from anicrop.transform import (
    calculate_region_rect,
    has_distortion,
    is_perspective,
    mat_global,
    mat_inverse,
    mat_position,
)

if TYPE_CHECKING:
    from anicrop.canvas import Canvas
    from anicrop.container import BaseLayer
    from anicrop.viewport import Viewport


def _transform_point(matrix: np.ndarray, x: float, y: float) -> tuple[float, float]:
    """Aplica uma matriz homogênea 3x3 a um ponto 2D."""
    w = float(matrix[2, 0] * x + matrix[2, 1] * y + matrix[2, 2])
    if abs(w) <= 1e-9:
        raise ValueError(
            "Degenerate projective transformation: homogeneous coordinate w is zero."
        )
    tx = float(matrix[0, 0] * x + matrix[0, 1] * y + matrix[0, 2]) / w
    ty = float(matrix[1, 0] * x + matrix[1, 1] * y + matrix[1, 2]) / w
    return tx, ty


def _quad_selection_from_region(
    matrix: np.ndarray,
    region: Region,
) -> Selection:
    """Create an antialiased lasso Selection from a Region transformed by matrix."""
    x0, y0 = float(region.x.start), float(region.y.start)
    x1, y1 = float(region.x.end), float(region.y.end)
    corners = [
        _transform_point(matrix, x0, y0),
        _transform_point(matrix, x1, y0),
        _transform_point(matrix, x1, y1),
        _transform_point(matrix, x0, y1),
    ]
    return Selection.lasso(corners, antialiased=True)


def _resolve_stroke_format(layer_format: ImageFormat) -> ImageFormat:
    """Resolve o formato RGBA/BGRA/GRAY_ALPHA/PRGBA compatível com o espaço de cor da camada."""
    if layer_format in (ImageFormat.BGR, ImageFormat.BGRA):
        return ImageFormat.BGRA
    if layer_format in (ImageFormat.GRAY, ImageFormat.GRAY_ALPHA):
        return ImageFormat.GRAY_ALPHA
    if layer_format == ImageFormat.PRGBA:
        return ImageFormat.PRGBA
    return ImageFormat.RGBA


def _resolve_layer_dtype(layer: Layer) -> np.dtype:
    """Determina o dtype ativo da camada a partir do primeiro edit visível."""
    for edit in layer.edits:
        if edit.visible:
            return edit.image.dtype
    return np.dtype(np.uint8)


def _clone_brush_scaled(brush: Brush, scale: float) -> Brush:
    """Cria uma cópia do Brush com raio escalado mantendo dinâmicas e ponta customizada."""
    data = brush.to_dict()
    data["radius"] = max(0.5, brush.radius * scale)
    tip_img: Image | None = None
    if brush._tip_alpha is not None:
        tip_u8 = np.clip(np.round(brush._tip_alpha * 255.0), 0, 255).astype(np.uint8)
        tip_img = Image(tip_u8, ImageFormat.GRAY)
    return Brush.from_dict(data, tip=tip_img)


def _project_selection_to_space(
    selection: Selection,
    matrix: np.ndarray,
    dst_size: tuple[int, int],
) -> Selection:
    """Projeta uma Selection do espaço Canvas para outro espaço 2D via matriz 3x3."""
    if selection.is_empty:
        return Selection.empty()

    dst_w, dst_h = int(dst_size[0]), int(dst_size[1])
    if dst_w <= 0 or dst_h <= 0:
        return Selection.empty()

    tx = float(matrix[0, 2])
    ty = float(matrix[1, 2])
    if (
        not has_distortion(matrix)
        and math.isclose(tx, round(tx), abs_tol=1e-4)
        and math.isclose(ty, round(ty), abs_tol=1e-4)
    ):
        reg = selection.region
        shifted = Region.from_rect(
            round(reg.x.start + tx),
            round(reg.y.start + ty),
            reg.width,
            reg.height,
        )
        return Selection(selection.mask, shifted)

    m_sel = matrix @ mat_position(selection.region)
    mask_u8 = selection.mask[...]
    if mask_u8.ndim == 3:
        mask_u8 = mask_u8[..., 0]

    if is_perspective(m_sel):
        warped = cv2.warpPerspective(
            mask_u8,
            m_sel.astype(np.float64),
            (dst_w, dst_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0,),
        )
    else:
        warped = cv2.warpAffine(
            mask_u8,
            m_sel[:2, :].astype(np.float64),
            (dst_w, dst_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0,),
        )
    return _trim_mask(warped, 0.0, 0.0)


def _blend_stroke_onto_mask_patch(
    orig_patch: np.ndarray,
    alpha_f: np.ndarray,
    color: tuple[int, int, int, int],
    fmt: ImageFormat,
) -> np.ndarray:
    """Mistura um alfa de pincel sobre o snapshot original de uma máscara."""
    max_val = dtype_max_value(orig_patch.dtype)
    r, g, b, _ = color
    luma_norm = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
    target_val = luma_norm * max_val

    out = orig_patch.copy()
    a = alpha_f[..., None] if out.ndim == 3 else alpha_f
    color_channels = 1 if fmt in (ImageFormat.GRAY, ImageFormat.GRAY_ALPHA) else 3

    if out.ndim == 2:
        blended = out.astype(np.float32) * (1.0 - a) + target_val * a
        return cast_to_dtype(blended, out.dtype)

    blended_rgb = out[..., :color_channels].astype(np.float32) * (1.0 - a) + target_val * a
    out[..., :color_channels] = cast_to_dtype(blended_rgb, out.dtype)
    return out


class ClipContext:
    """Contexto espacial (Peça 1) que restringe a pincelada à Layer, Selection e Canvas."""

    def __init__(
        self,
        *,
        target: PaintTarget,
        clip_region: Region | None,
        selection: Selection | None,
        to_stroke_matrix: np.ndarray,
        to_canvas_matrix: np.ndarray,
        brush_scale: float = 1.0,
        is_empty: bool = False,
    ) -> None:
        self._target = target
        self._clip_region = clip_region
        self._selection = selection
        self._to_stroke_matrix = to_stroke_matrix
        self._to_canvas_matrix = to_canvas_matrix
        self._brush_scale = float(brush_scale)
        self._is_empty = bool(is_empty)

    @property
    def target(self) -> PaintTarget:
        return self._target

    @property
    def clip_region(self) -> Region | None:
        return self._clip_region

    @property
    def selection(self) -> Selection | None:
        return self._selection

    @property
    def to_stroke_matrix(self) -> np.ndarray:
        return self._to_stroke_matrix

    @property
    def to_canvas_matrix(self) -> np.ndarray:
        return self._to_canvas_matrix

    @property
    def brush_scale(self) -> float:
        return self._brush_scale

    @property
    def is_empty(self) -> bool:
        """Indica se não existe área válida de pintura após todas as interseções."""
        return self._is_empty

    @classmethod
    def _empty(cls, target: PaintTarget) -> ClipContext:
        ident = np.identity(3, dtype=np.float64)
        return cls(
            target=target,
            clip_region=None,
            selection=None,
            to_stroke_matrix=ident,
            to_canvas_matrix=ident,
            brush_scale=1.0,
            is_empty=True,
        )

    @classmethod
    def from_layer(
        cls,
        layer: BaseLayer,
        *,
        target: PaintTarget = PaintTarget.LAYER,
        canvas: Canvas | None = None,
        selection: Selection | None = None,
        clip_to_layer: bool = True,
    ) -> ClipContext:
        """Calcula o contexto de recorte e as matrizes de projeção para a camada alvo."""
        raw_layer = unwrap_target(layer)

        if selection is not None and selection.is_empty:
            return cls._empty(target)

        if target == PaintTarget.MASK:
            if raw_layer.mask is None:
                raise ValueError(
                    "Target layer has no mask. Call layer.set_mask(...) first."
                )
            raw_mask = unwrap_target(raw_layer.mask)
            to_canvas = mat_global(raw_layer) @ raw_mask.local_matrix
            to_stroke = mat_inverse(to_canvas)
            sx = math.hypot(float(to_stroke[0, 0]), float(to_stroke[1, 0]))
            sy = math.hypot(float(to_stroke[0, 1]), float(to_stroke[1, 1]))
            brush_scale = 0.5 * (sx + sy)

            mask_bounds = Region.from_size(*raw_mask.image.size)
            clip_reg = mask_bounds
            if canvas is not None:
                canvas_in_mask = rect_to_region(
                    calculate_region_rect(to_stroke, canvas.region)
                )
                if not clip_reg.overlaps(canvas_in_mask):
                    return cls._empty(target)
                clip_reg = clip_reg & canvas_in_mask

            effective_sel: Selection | None = None
            if selection is not None:
                effective_sel = _project_selection_to_space(
                    selection, to_stroke, raw_mask.image.size
                )
                if effective_sel.is_empty:
                    return cls._empty(target)

            return cls(
                target=target,
                clip_region=clip_reg,
                selection=effective_sel,
                to_stroke_matrix=to_stroke,
                to_canvas_matrix=to_canvas,
                brush_scale=brush_scale,
                is_empty=False,
            )

        ident = np.identity(3, dtype=np.float64)
        clip_reg_opt: Region | None = raw_layer.global_region if clip_to_layer else None

        effective_layer_sel = selection
        parent = raw_layer.parent
        while isinstance(parent, AbstractGroupLayer):
            if parent.frame.clips_children:
                p_reg = parent.global_region
                if clip_reg_opt is None:
                    clip_reg_opt = p_reg
                elif not clip_reg_opt.overlaps(p_reg):
                    return cls._empty(target)
                else:
                    clip_reg_opt = clip_reg_opt & p_reg
                if has_distortion(parent.frame_matrix):
                    p_quad = _quad_selection_from_region(
                        parent.frame_matrix, parent.region
                    )
                    effective_layer_sel = (
                        p_quad
                        if effective_layer_sel is None
                        else p_quad & effective_layer_sel
                    )
            parent = parent.parent

        if canvas is not None:
            c_reg = canvas.region
            if clip_reg_opt is None:
                clip_reg_opt = c_reg
            elif not clip_reg_opt.overlaps(c_reg):
                return cls._empty(target)
            else:
                clip_reg_opt = clip_reg_opt & c_reg

        if clip_to_layer and has_distortion(raw_layer.frame_matrix):
            quad_sel = _quad_selection_from_region(
                raw_layer.frame_matrix, Region.from_size(*raw_layer.region.size)
            )
            if effective_layer_sel is None:
                effective_layer_sel = quad_sel
            else:
                effective_layer_sel = quad_sel & effective_layer_sel

        if effective_layer_sel is not None and effective_layer_sel.is_empty:
            return cls._empty(target)

        return cls(
            target=target,
            clip_region=clip_reg_opt,
            selection=effective_layer_sel,
            to_stroke_matrix=ident,
            to_canvas_matrix=ident,
            brush_scale=1.0,
            is_empty=False,
        )


class _LiveStrokeEdit(EditLayer):
    """EditLayer efêmero para preview ao vivo no pipeline sem alterar render.py/cache.py."""

    def __init__(
        self,
        stroke: BrushStroke,
        matrix: np.ndarray,
        stroke_format: ImageFormat,
        stroke_dtype: np.dtype,
        blend_mode: BlendMode,
        name: str,
    ) -> None:
        placeholder = Image.new((1, 1), stroke_format, dtype=stroke_dtype)
        super().__init__(
            placeholder,
            Region.from_size(1, 1),
            matrix,
            blend_mode=blend_mode,
            name=name,
            visible=False,
        )
        self._stroke = stroke
        self._stroke_format = stroke_format
        self._stroke_dtype = stroke_dtype
        self._version = 0
        self._dirty = False

    def mark_updated(self) -> None:
        """Incrementa a versão de cache e agenda ressincronização sob demanda."""
        self._version += 1
        self._dirty = True
        self.visible = not self._stroke.is_empty

    def _sync(self) -> None:
        if not self._dirty:
            return
        preview = self._stroke.preview_image(
            format=self._stroke_format, dtype=self._stroke_dtype
        )
        if preview is None:
            self.visible = False
        else:
            img, reg = preview
            self._image = img
            self._region = reg
            self.visible = True
        self._lod_cache.clear()
        self._dirty = False

    @property
    def image(self) -> Image:
        self._sync()
        return self._image

    @property
    def region(self) -> Region:
        self._sync()
        return self._region

    def get_lod(self, scale_factor: float) -> tuple[Image, np.ndarray]:
        self._sync()
        return super().get_lod(scale_factor)

    def cache_state(self) -> dict[str, Any]:
        """Inclui a versão incremental do traço para invalidação isolada no LayerCache."""
        return {
            "visible": self.visible,
            "blend_mode": self.blend_mode,
            "version": self._version,
        }


class PaintSession:
    """Sessão interativa de pintura (Peça 3) com preview ao vivo, dirty_rect e Undo atômico."""

    def __init__(
        self,
        layer: BaseLayer,
        brush: Brush,
        *,
        canvas: Canvas | None = None,
        viewport: Viewport | None = None,
        selection: Selection | None = None,
        target: PaintTarget = PaintTarget.LAYER,
        blend_mode: BlendMode = BlendMode.NORMAL,
        clip_to_layer: bool = True,
        name: str = "Brush Stroke",
        seed: int | None = None,
    ) -> None:
        raw_layer = unwrap_target(layer)
        if target == PaintTarget.LAYER and not isinstance(raw_layer, Layer):
            raise TypeError(
                f"Cannot paint pixels directly on {type(raw_layer).__name__}. "
                "Rasterize it first or use target=PaintTarget.MASK."
            )
        if target == PaintTarget.MASK and raw_layer.mask is None:
            raise ValueError(
                "Target layer has no mask. Call layer.set_mask(...) first."
            )
        if viewport is not None and getattr(viewport, "_canvas", None) is None:
            raise ValueError(
                "Viewport has no canvas attached. Call viewport.set_canvas(canvas) first."
            )

        self._layer = layer
        self._raw_layer = raw_layer
        self._canvas = canvas
        self._viewport = viewport
        self._target = target
        self._blend_mode = blend_mode
        self._name = name
        self._active = True

        self._clip_context = ClipContext.from_layer(
            raw_layer,
            target=target,
            canvas=canvas,
            selection=selection,
            clip_to_layer=clip_to_layer,
        )

        if target == PaintTarget.MASK and not math.isclose(
            self._clip_context.brush_scale, 1.0, rel_tol=1e-4
        ):
            self._stroke_brush = _clone_brush_scaled(
                brush, self._clip_context.brush_scale
            )
        else:
            self._stroke_brush = brush

        if self._clip_context.is_empty:
            self._stroke = BrushStroke(
                self._stroke_brush, selection=Selection.empty(), seed=seed
            )
        else:
            self._stroke = BrushStroke(
                self._stroke_brush,
                clip_region=self._clip_context.clip_region,
                selection=self._clip_context.selection,
                seed=seed,
            )

        self._stroke_format = (
            _resolve_stroke_format(raw_layer.format)
            if target == PaintTarget.LAYER
            else ImageFormat.GRAY
        )
        self._stroke_dtype = (
            _resolve_layer_dtype(raw_layer)
            if target == PaintTarget.LAYER
            else np.dtype(np.uint8)
        )

        self._preview_edit: _LiveStrokeEdit | None = None
        self._mask_original: np.ndarray | None = None
        self._painted_mask_rect: tuple[int, int, int, int] | None = None

        if target == PaintTarget.LAYER:
            self._preview_edit = _LiveStrokeEdit(
                self._stroke,
                mat_inverse(raw_layer.matrix),
                self._stroke_format,
                self._stroke_dtype,
                blend_mode,
                name,
            )
            raw_layer._edits.add(self._preview_edit)

    @property
    def active(self) -> bool:
        """Retorna True enquanto a sessão aguarda commit() ou cancel()."""
        return self._active

    @property
    def clip_context(self) -> ClipContext:
        """Contexto espacial de recorte e matrizes usado nesta sessão."""
        return self._clip_context

    @property
    def target(self) -> PaintTarget:
        return self._target

    def _ensure_active(self) -> None:
        if not self._active:
            raise RuntimeError("PaintSession has already been finished.")

    def _to_stroke_point(self, point: PointLike) -> StrokePoint:
        pt = _coerce_stroke_point(point)
        x, y = pt.x, pt.y
        if self._viewport is not None:
            cx, cy = self._viewport.screen_to_canvas((x, y))
            x, y = float(cx), float(cy)
        sx, sy = _transform_point(self._clip_context.to_stroke_matrix, x, y)
        return StrokePoint(sx, sy, pt.pressure)

    def _to_output_dirty_rect(self, stroke_dirty: Region | None) -> Region | None:
        if stroke_dirty is None:
            return None

        if self._target == PaintTarget.MASK:
            dirty = rect_to_region(
                calculate_region_rect(
                    self._clip_context.to_canvas_matrix, stroke_dirty
                )
            ).round_out()
        else:
            dirty = stroke_dirty

        pad_t = pad_r = pad_b = pad_l = 0
        if self._raw_layer.effects:
            t, r, b, l = self._raw_layer.effects.get_padding(
                mat_global(self._raw_layer)
            )
            pad_t += max(0, t)
            pad_r += max(0, r)
            pad_b += max(0, b)
            pad_l += max(0, l)

        parent = self._raw_layer.parent
        while isinstance(parent, AbstractGroupLayer):
            if parent.effects:
                t, r, b, l = parent.effects.get_padding(parent.matrix)
                pad_t += max(0, t)
                pad_r += max(0, r)
                pad_b += max(0, b)
                pad_l += max(0, l)
            parent = parent.parent

        if (pad_t | pad_r | pad_b | pad_l) > 0:
            dirty = dirty.expand(
                top=pad_t, right=pad_r, bottom=pad_b, left=pad_l
            )

        if self._canvas is not None:
            if not dirty.overlaps(self._canvas.region):
                return None
            dirty = dirty & self._canvas.region

        if self._viewport is not None:
            vp_rect = calculate_region_rect(
                self._viewport.view_matrix,
                dirty,
            )
            dirty = rect_to_region(vp_rect).round_out()
            vp_bounds = Region.from_size(*self._viewport.size)
            if not dirty.overlaps(vp_bounds):
                return None
            dirty = dirty & vp_bounds

        return dirty

    def _apply_mask_preview(self) -> None:
        raw_mask = unwrap_target(self._raw_layer.mask)
        if self._stroke.is_empty:
            return
        alpha_patch = self._stroke._extract_alpha_patch()
        if alpha_patch is None:
            return
        alpha_f, stroke_reg = alpha_patch
        if self._mask_original is None:
            self._mask_original = raw_mask.image[...].copy()

        sx0 = int(round(stroke_reg.x.start))
        sy0 = int(round(stroke_reg.y.start))
        sx1 = int(round(stroke_reg.x.end))
        sy1 = int(round(stroke_reg.y.end))

        orig_patch = self._mask_original[sy0:sy1, sx0:sx1]
        blended = _blend_stroke_onto_mask_patch(
            orig_patch, alpha_f, self._stroke_brush.color, raw_mask.image.format
        )
        raw_mask.image[stroke_reg] = blended

        if self._painted_mask_rect is None:
            self._painted_mask_rect = (sx0, sy0, sx1, sy1)
        else:
            px0, py0, px1, py1 = self._painted_mask_rect
            self._painted_mask_rect = (
                min(px0, sx0),
                min(py0, sy0),
                max(px1, sx1),
                max(py1, sy1),
            )

    def _remove_preview_edit(self) -> None:
        if self._preview_edit is None:
            return
        edits = self._raw_layer._edits
        if self._preview_edit in edits:
            edits.remove(self._preview_edit)
        self._preview_edit = None

    def _restore_mask_original(self) -> None:
        if self._mask_original is None or self._painted_mask_rect is None:
            return
        raw_mask = unwrap_target(self._raw_layer.mask)
        px0, py0, px1, py1 = self._painted_mask_rect
        painted_reg = Region.from_rect(px0, py0, px1 - px0, py1 - py0)
        raw_mask.image[painted_reg] = self._mask_original[py0:py1, px0:px1]

    def begin(self, point: PointLike) -> Region | None:
        """Inicia o traço em point, atualiza o preview ao vivo e retorna o dirty_rect."""
        self._ensure_active()
        dirty = self._stroke.begin(self._to_stroke_point(point))
        if self._target == PaintTarget.LAYER and self._preview_edit is not None:
            self._preview_edit.mark_updated()
        elif self._target == PaintTarget.MASK:
            self._apply_mask_preview()
        return self._to_output_dirty_rect(dirty)

    def move(self, point: PointLike) -> Region | None:
        """Avança o traço até point, atualiza o preview ao vivo e retorna o dirty_rect."""
        self._ensure_active()
        dirty = self._stroke.move(self._to_stroke_point(point))
        if self._target == PaintTarget.LAYER and self._preview_edit is not None:
            self._preview_edit.mark_updated()
        elif self._target == PaintTarget.MASK:
            self._apply_mask_preview()
        return self._to_output_dirty_rect(dirty)

    def commit(self, point: PointLike | None = None) -> EditLayer | Region | None:
        """Consolida o traço de forma atômica (1 EditLayer ou 1 escrita na Mask = 1 Undo)."""
        self._ensure_active()
        if point is not None:
            self.move(point)
        self._active = False

        if self._target == PaintTarget.LAYER:
            self._remove_preview_edit()
            result = self._stroke.end(
                format=self._stroke_format, dtype=self._stroke_dtype
            )
            if result is None:
                return None
            img, reg = result
            return self._layer.add_edit(  # type: ignore[attr-defined]
                img, reg, blend_mode=self._blend_mode, name=self._name
            )

        alpha_patch = self._stroke._extract_alpha_patch()
        self._stroke._finished = True
        self._stroke._alpha_buf = None
        if alpha_patch is None or self._mask_original is None:
            self._restore_mask_original()
            self._mask_original = None
            return None

        alpha_f, stroke_reg = alpha_patch
        sx0 = int(round(stroke_reg.x.start))
        sy0 = int(round(stroke_reg.y.start))
        sx1 = int(round(stroke_reg.x.end))
        sy1 = int(round(stroke_reg.y.end))

        raw_mask = unwrap_target(self._raw_layer.mask)
        orig_patch = self._mask_original[sy0:sy1, sx0:sx1]
        final_patch = _blend_stroke_onto_mask_patch(
            orig_patch, alpha_f, self._stroke_brush.color, raw_mask.image.format
        )

        # Restaura o estado pré-traço antes de gravar via proxy para o SliceCommand
        # capturar exatamente o snapshot anterior no Undo.
        self._restore_mask_original()
        self._mask_original = None
        self._painted_mask_rect = None

        self._layer.mask[stroke_reg] = final_patch  # type: ignore[index]
        return self._to_output_dirty_rect(stroke_reg)

    def cancel(self) -> None:
        """Cancela a sessão de pintura descartando todo preview sem gravar histórico."""
        if not self._active:
            return
        self._active = False
        if self._target == PaintTarget.LAYER:
            self._remove_preview_edit()
        else:
            self._restore_mask_original()
            self._mask_original = None
            self._painted_mask_rect = None

    def stroke(self, points: Sequence[PointLike]) -> EditLayer | Region | None:
        """Executa um traço completo (begin + move... + commit) em uma única chamada."""
        if not points:
            self.cancel()
            return None
        self.begin(points[0])
        for pt in points[1:]:
            self.move(pt)
        return self.commit()

    def __enter__(self) -> PaintSession:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._active:
            self.cancel()


__all__ = [
    "ClipContext",
    "PaintSession",
    "PaintTarget",
]
