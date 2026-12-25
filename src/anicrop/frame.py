from __future__ import annotations

import math
from abc import ABC
from functools import reduce
from operator import or_
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import numpy as np

from anicrop.canvas import Canvas
from anicrop.interfaces.container import AbstractGroupLayer
from anicrop.spatial import Point, Region, rect_to_region
from anicrop.transform import (
    calculate_new_rect,
    calculate_region_rect,
    mat_global,
    mat_inverse,
)

if TYPE_CHECKING:
    from anicrop.container import BaseLayer
    from anicrop.interfaces.layer import AbstractBaseLayer
    from anicrop.layer import EditLayer
    from anicrop.mask import Mask
    from anicrop.viewport import Viewport


@runtime_checkable
class SurfaceProtocol(Protocol):
    bg_color: tuple[int, ...]

    @property
    def dtype(self) -> np.dtype:
        pass

    @property
    def region(self) -> Region:
        pass

    @property
    def size(self) -> Point:
        pass


def calculate_mask_rect(mask: Mask | None, matrix: np.ndarray) -> Region | None:
    """Calcula a Bounding Box projetada (rect) da máscara combinando sua matriz local com a matriz global fornecida."""
    if mask is not None:
        return mask.projected_region(matrix)
    return None


def clip_to_discrete_grid(region: Region, container: Region) -> Region | None:
    """Ensure region occupies at least one discrete pixel inside container.to_int()."""
    region_grid = region.to_int()
    container_grid = container.to_int()
    if not container_grid.overlaps(region_grid):
        return None
    clipped_grid = container_grid & region_grid
    if clipped_grid == region_grid:
        return region
    return clipped_grid


def clip_region(region: Region, bounds: Region) -> Region | None:
    """Clip region to bounds on the discrete pixel grid, returning None if empty."""
    if not bounds.overlaps(region):
        return None
    return clip_to_discrete_grid(bounds & region, bounds)


def expand_bounds(
    bounds: Region, base: AbstractBaseLayer, matrix: np.ndarray | None = None
) -> Region:
    """Expande os limites geométricos de um nó de acordo com o padding dos efeitos ativos."""
    if not base.effects:
        return bounds
    pad_t, pad_r, pad_b, pad_l = base.effects.get_padding(matrix)
    if (pad_t | pad_r | pad_b | pad_l) == 0:
        return bounds
    return bounds.expand(
        top=max(0, pad_t),
        right=max(0, pad_r),
        bottom=max(0, pad_b),
        left=max(0, pad_l),
    )


def _resolve_render_bounds_pair(
    node: BaseLayer,
    m_view: np.ndarray | None = None,
    local: bool = False,
) -> tuple[Region, Region]:
    """Resolve (unpadded_bounds, expanded_bounds) de renderização para um nó."""
    if local:
        matrix = m_view if m_view is not None else np.identity(3, dtype=np.float64)
    else:
        m_node = mat_global(node)
        matrix = (m_view @ m_node) if m_view is not None else m_node

    if isinstance(node, AbstractGroupLayer) and not node.frame.clips_children:
        child_regions = [
            _resolve_render_bounds(child, m_view=m_view, local=local)
            for child in node
            if child.is_renderable
        ]
        if child_regions:
            bounds = reduce(or_, child_regions)
        else:
            ref = node.region if local else node.global_region
            bounds = (
                rect_to_region(calculate_region_rect(m_view, ref))
                if m_view is not None
                else ref
            )
        return bounds, expand_bounds(bounds, node, matrix)

    if isinstance(node, AbstractGroupLayer):
        ref = node.region if local else node.global_region
        bounds = (
            rect_to_region(calculate_region_rect(m_view, ref))
            if m_view is not None
            else ref
        )
    elif m_view is not None:
        bounds = rect_to_region(calculate_new_rect(matrix, node.region.size))
    else:
        bounds = node.region if local else node.global_region

    return bounds, expand_bounds(bounds, node, matrix)


def _resolve_render_bounds(
    node: BaseLayer,
    m_view: np.ndarray | None = None,
    local: bool = False,
) -> Region:
    """Resolve bounds de renderização: união exata dos filhos em grupos automáticos ou moldura em grupos com clipping."""
    _, expanded = _resolve_render_bounds_pair(node, m_view=m_view, local=local)
    return expanded


def calculate_effective_region(base: BaseLayer) -> Region | None:
    """Calcula a região efetiva de renderização de um BaseLayer (global_region + padding + máscara)."""
    m_global = mat_global(base)
    roi = _resolve_render_bounds(base, m_view=None, local=False)
    if roi.width <= 0 or roi.height <= 0:
        return None

    if base.mask is not None and base.mask.visible and not base.mask.invert:
        projected = expand_bounds(base.mask.projected_region(m_global), base, m_global)
        if not roi.overlaps(projected):
            return None
        roi = roi & projected

    return roi


class BaseFrame(ABC):
    def __init__(
        self,
        base: BaseLayer,
        bounds: Region,
        view_region: None | Region,
        effective_view: None | Region,
        matrix: np.ndarray,
        surface: SurfaceProtocol,
        unpadded_bounds: Region | None = None,
    ):
        self.base = base
        self._bounds = bounds
        self._unpadded_bounds = unpadded_bounds if unpadded_bounds is not None else bounds
        self._matrix = matrix
        self._view_region = view_region
        self.surface = surface
        self._dst_region = self._render_region(self.bounds, effective_view)
        self._src_region = self._source_region(self.bounds, self.dst_region)

    @property
    def dtype(self) -> np.dtype:
        """Tipo de dado (dtype) da superfície associada ao frame."""
        return self.surface.dtype

    def _render_region(
        self,
        final_region: Region,
        view_region: Region | None,
    ) -> Region | None:
        if view_region is None:
            return None
        return clip_region(final_region, view_region)

    def _source_region(self, bounds: Region, dst_region: None | Region) -> None | Region:
        if dst_region and bounds.overlaps(dst_region):
            return bounds.overlap_with(dst_region)
        return None

    def screen_scale(self, edit_layer: EditLayer) -> float:
        m_edit_local = edit_layer.local_matrix
        m_total = self.matrix @ m_edit_local

        m20, m21, m22 = (
            float(m_total[2, 0]),
            float(m_total[2, 1]),
            float(m_total[2, 2]),
        )
        if m20 == 0.0 and m21 == 0.0 and m22 == 1.0:
            a, b = float(m_total[0, 0]), float(m_total[0, 1])
            c, d = float(m_total[1, 0]), float(m_total[1, 1])
        else:
            cx = float(edit_layer.region.width) * 0.5
            cy = float(edit_layer.region.height) * 0.5
            w = m20 * cx + m21 * cy + m22
            if abs(w) <= 1e-9:
                raise ValueError(
                    "Projective transform produces singular homogeneous weight at edit center."
                )
            nx = float(m_total[0, 0]) * cx + float(m_total[0, 1]) * cy + float(m_total[0, 2])
            ny = float(m_total[1, 0]) * cx + float(m_total[1, 1]) * cy + float(m_total[1, 2])
            inv_w2 = 1.0 / (w * w)
            a = (float(m_total[0, 0]) * w - nx * m20) * inv_w2
            b = (float(m_total[0, 1]) * w - nx * m21) * inv_w2
            c = (float(m_total[1, 0]) * w - ny * m20) * inv_w2
            d = (float(m_total[1, 1]) * w - ny * m21) * inv_w2

        p = a * a + b * b
        q = c * c + d * d
        r = a * c + b * d

        return math.sqrt(0.5 * (p + q + math.sqrt((p - q) ** 2 + 4.0 * r * r)))

    def _effective_view(
        self,
        surface_region: Region,
        view_region: Region | None,
        base: BaseLayer,
        matrix: np.ndarray,
    ) -> Region | None:
        """Calcula a janela efetiva de visualização respeitando a prioridade de view_region, máscara+padding e superfície."""
        if view_region is not None:
            if surface_region.overlaps(view_region):
                return view_region & surface_region
            return None

        mask = base.mask
        if mask is not None and mask.visible and not mask.invert:
            projected_box = expand_bounds(mask.projected_region(matrix), base, matrix)
            if surface_region.overlaps(projected_box):
                return projected_box & surface_region
            return None

        return surface_region

    def _expand_bounds(
        self, bounds: Region, base: BaseLayer, matrix: np.ndarray | None = None
    ) -> Region:
        """Expande os limites geométricos da camada de acordo com o padding dos efeitos ativos."""
        return expand_bounds(bounds, base, matrix)

    @property
    def bounds(self) -> Region:
        return self._bounds

    @property
    def dst_region(self) -> None | Region:
        return self._dst_region

    @property
    def surface_size(self) -> Point:
        return self.surface.size

    @property
    def surface_region(self) -> Region:
        return self.surface.region

    @property
    def targ_region(self) -> None | Region:
        if self._dst_region is None:
            return None

        buffer_region = (
            self._view_region if self._view_region is not None else self.surface_region
        )

        if not buffer_region.overlaps(self._dst_region):
            return None

        local = buffer_region.overlap_with(self._dst_region)
        local_grid = local.to_int()
        buffer_grid = buffer_region.to_int()
        buffer_bounds = Region.from_size(*buffer_grid.size)
        if buffer_bounds.overlaps(local_grid) and (buffer_bounds & local_grid) == local_grid:
            return local

        dst_grid = self._dst_region.to_int()
        if not buffer_grid.overlaps(dst_grid):
            return None
        return buffer_grid.overlap_with(dst_grid)

    @property
    def src_region(self) -> None | Region:
        return self._src_region

    @property
    def matrix(self) -> np.ndarray:
        return self._matrix


class ViewportFrame(BaseFrame):
    def __init__(
        self,
        base: BaseLayer,
        viewport: Viewport,
        view_region: Region | None = None,
        local: bool = False,
    ):
        self.viewport = viewport
        self.local = local

        m_view = viewport.roi_matrix @ viewport.fit_matrix()
        matrix = m_view if local else m_view @ mat_global(base)

        screen_region = Region.from_size(*viewport.size)
        effective_view = self._effective_view(
            screen_region, view_region, base, matrix
        )
        unpadded_bounds, bounds = _resolve_render_bounds_pair(
            base, m_view=m_view, local=local
        )

        super().__init__(
            base,
            bounds,
            view_region,
            effective_view,
            matrix=matrix,
            surface=viewport,
            unpadded_bounds=unpadded_bounds,
        )

    @property
    def surface_region(self) -> Region:
        return Region.from_size(*self.viewport.size)


class ViewportCanvasFrame(ViewportFrame):
    """ViewportFrame that clips layer rendering to the projected Canvas bounds."""

    def _effective_view(
        self,
        surface_region: Region,
        view_region: Region | None,
        base: BaseLayer,
        matrix: np.ndarray,
    ) -> Region | None:
        canvas_region = self.viewport.canvas_screen_region
        clipped_surface = clip_region(canvas_region, surface_region)
        if clipped_surface is None:
            return None
        return super()._effective_view(clipped_surface, view_region, base, matrix)


class CanvasFrame(BaseFrame):
    def __init__(
        self,
        base: BaseLayer,
        canvas: Canvas,
        view_region: Region | None = None,
        local: bool = False,
    ):
        self.local = local

        m_global = mat_global(base)
        if local:
            matrix = np.identity(3, dtype=np.float64)
            effective_view = self._effective_view(
                canvas.region, view_region, base, m_global
            )
            if effective_view is not None:
                inv_matrix = mat_inverse(m_global)
                rect = calculate_region_rect(inv_matrix, effective_view)
                view_target = rect_to_region(rect)
            else:
                view_target = None
        else:
            matrix = m_global
            view_target = self._effective_view(
                canvas.region, view_region, base, matrix
            )

        unpadded_bounds, bounds = _resolve_render_bounds_pair(
            base, m_view=None, local=local
        )

        super().__init__(
            base,
            bounds,
            view_region,
            view_target,
            matrix=matrix,
            surface=canvas,
            unpadded_bounds=unpadded_bounds,
        )
