from __future__ import annotations

import math
import threading
from typing import TYPE_CHECKING, Any, Callable, Iterator, Sequence
from weakref import WeakKeyDictionary, ref

import numpy as np

from anicrop.container import BaseLayer, Container, GroupLayer
from anicrop.edit_layer import EditStack
from anicrop.effect import BoundEffect, Effect, EffectStack
from anicrop.frame import BaseFrame, clip_to_discrete_grid, expand_bounds
from anicrop.interfaces.cache import AbstractLayerCache, Cacheable, FullBakeCachedLayer
from anicrop.interfaces.container import AbstractGroupLayer
from anicrop.interfaces.layer import AbstractLeafLayer
from anicrop.layer import Layer
from anicrop.spatial import IntSpan, Point, Region, rect_to_region
from anicrop.transform import calculate_new_rect

if TYPE_CHECKING:
    from anicrop.edit_layer import EditLayer
    from anicrop.enums import ImageFormat, InterpMode
    from anicrop.frame import SurfaceProtocol
    from anicrop.image import Image

RenderKey = tuple[Any, ...]
DEFAULT_MAX_BAKE_BYTES = 64 * 1024 * 1024


def is_cacheable_effect(effect: Effect) -> bool:
    """Verifica se o efeito é estático e elegível para cache."""
    target = effect
    while isinstance(target, BoundEffect):
        target = target.effect
    return isinstance(target, Cacheable)


def snapshot_effect(effect: Effect) -> tuple[ref[Effect], dict[str, Any]]:
    """Gera uma tupla imutável com weakref e dicionário de estado observável do efeito."""
    state = effect.cache_state() if isinstance(effect, Cacheable) else {}
    return (ref(effect), state)


def snapshot_edit(edit: EditLayer) -> tuple[ref[EditLayer], dict[str, Any]]:
    """Retorna tupla com weakref e dicionário de estado observável da edição."""
    state = (
        edit.cache_state()
        if isinstance(edit, Cacheable)
        else {"visible": edit.visible, "blend_mode": edit.blend_mode}
    )
    return (ref(edit), state)


def _matrix_distortion_bytes(matrix: np.ndarray) -> bytes:
    """Assinatura dos coeficientes de distorção 2x2 e projeção (exclui translação pura)."""
    m = np.asarray(matrix, dtype=np.float64)
    linear = np.ascontiguousarray(m[:2, :2] + 0.0, dtype=np.float64)
    proj = np.ascontiguousarray(m[2, :] + 0.0, dtype=np.float64)
    return linear.tobytes() + proj.tobytes()


def _resolve_layer_dtype(layer: AbstractLeafLayer) -> np.dtype:
    dtypes = [edit.image.dtype for edit in layer.edits if edit.visible]
    if any(np.issubdtype(np.dtype(d), np.floating) for d in dtypes):
        return np.dtype(np.float32)
    if any(np.dtype(d) == np.dtype(np.uint16) for d in dtypes):
        return np.dtype(np.uint16)
    return np.dtype(np.uint8)


def _resolve_padding_matrix(
    layer: AbstractLeafLayer, surface: SurfaceProtocol | None
) -> np.ndarray:
    """Resolve a matriz ativa usada no cálculo de padding para a superfície."""
    if surface is not None and hasattr(surface, "roi_matrix") and hasattr(surface, "fit_matrix"):
        vp: Any = surface
        return vp.roi_matrix @ vp.fit_matrix() @ layer.matrix
    return layer.matrix


def _snapshot_mask(
    layer: AbstractLeafLayer,
) -> tuple[ref[Any], dict[str, Any]] | None:
    """Capture weak reference and cache_state of the layer's active mask."""
    mask = layer.mask
    if mask is None or not mask.visible:
        return None
    return (ref(mask), mask.cache_state())


def _resolve_layer_bounds_on_surface(
    layer: AbstractLeafLayer, surface: SurfaceProtocol | None
) -> tuple[Region, np.ndarray]:
    """Resolve expanded layer bounds and active matrix in surface coordinates."""
    if (
        surface is not None
        and hasattr(surface, "roi_matrix")
        and hasattr(surface, "fit_matrix")
    ):
        vp: Any = surface
        m_total = vp.roi_matrix @ vp.fit_matrix() @ layer.matrix
        bounds = expand_bounds(
            rect_to_region(calculate_new_rect(m_total, layer.region.size)),
            layer,
            m_total,
        )
        return bounds, m_total
    bounds = expand_bounds(layer.global_region, layer, layer.matrix)
    return bounds, layer.matrix


def _compute_surface_key(
    layer: AbstractLeafLayer,
    surface: SurfaceProtocol | None,
    *,
    clip_canvas: bool = False,
) -> tuple[tuple[float, float, float, float], Region | None]:
    """Extrai escala da câmera (Viewport) e região relativa de recorte (offset + tamanho) na superfície."""
    if surface is None:
        bounds, _ = _resolve_layer_bounds_on_surface(layer, None)
        return (1.0, 1.0, 1.0, 1.0), Region.from_size(*bounds.size)

    mask = layer.mask
    has_clip_mask = mask is not None and mask.visible and not mask.invert

    if hasattr(surface, "roi_matrix") and hasattr(surface, "fit_matrix"):
        vp: Any = surface
        view_scale = (
            float(vp.scale.sx),
            float(vp.scale.sy),
            float(vp._fit.sx),
            float(vp._fit.sy),
        )
        bounds, m_total = _resolve_layer_bounds_on_surface(layer, surface)
        effective_view: Region | None = Region.from_size(*vp.size)
        if clip_canvas and effective_view is not None:
            canvas_rect = vp.canvas_screen_region
            effective_view = (
                clip_to_discrete_grid(effective_view & canvas_rect, effective_view)
                if effective_view.overlaps(canvas_rect)
                else None
            )
        if has_clip_mask and mask is not None and effective_view is not None:
            proj = expand_bounds(mask.projected_region(m_total), layer, m_total)
            effective_view = (
                effective_view & proj if effective_view.overlaps(proj) else None
            )
        clip_rel = (
            bounds.overlap_with(effective_view)
            if effective_view is not None and bounds.overlaps(effective_view)
            else None
        )
        return view_scale, clip_rel

    effective_view = surface.region
    if has_clip_mask and mask is not None:
        proj = expand_bounds(
            mask.projected_region(layer.matrix), layer, layer.matrix
        )
        effective_view = (
            effective_view & proj if effective_view.overlaps(proj) else None
        )
    layer_region, _ = _resolve_layer_bounds_on_surface(layer, surface)
    clip_rel = (
        layer_region.overlap_with(effective_view)
        if effective_view is not None and layer_region.overlaps(effective_view)
        else None
    )
    return (1.0, 1.0, 1.0, 1.0), clip_rel


def _full_bake_grid(bounds: Region) -> Region[IntSpan]:
    """Return the integer pixel grid enclosing bounds."""
    x0 = math.floor(float(bounds.x.start))
    y0 = math.floor(float(bounds.y.start))
    x1 = math.ceil(float(bounds.x.end))
    y1 = math.ceil(float(bounds.y.end))
    return Region.from_rect(x0, y0, max(1, x1 - x0), max(1, y1 - y0))


def _estimate_bake_bytes(
    region: Region,
    image_format: ImageFormat,
    dtype: np.dtype,
) -> int:
    """Estimate pixel buffer footprint in bytes for baking region."""
    grid = region.to_int()
    return (
        int(grid.width)
        * int(grid.height)
        * image_format.channels
        * np.dtype(dtype).itemsize
    )


def _full_bake_fits(
    layer: AbstractLeafLayer,
    bounds: Region,
    max_bake_bytes: int,
) -> bool:
    """Return True when baking the full unclipped layer bounds fits within max_bake_bytes."""
    dtype = _resolve_layer_dtype(layer)
    bake_grid = _full_bake_grid(bounds)
    return _estimate_bake_bytes(bake_grid, layer.format, dtype) <= max_bake_bytes


def _grid_contains(outer: Region, inner: Region) -> bool:
    """Return True when integer grid outer fully contains inner."""
    return (
        outer.x.start <= inner.x.start
        and outer.x.end >= inner.x.end
        and outer.y.start <= inner.y.start
        and outer.y.end >= inner.y.end
    )


def _compute_render_key(
    layer: AbstractLeafLayer,
    surface: SurfaceProtocol | None,
    interp: InterpMode | None = None,
    *,
    clip_canvas: bool = False,
    full_bake: bool = False,
) -> RenderKey:
    """Calcula a assinatura completa de saída/geometria que governa o baked_warp."""
    if full_bake:
        if (
            surface is not None
            and hasattr(surface, "roi_matrix")
            and hasattr(surface, "fit_matrix")
        ):
            vp: Any = surface
            view_scale = (
                float(vp.scale.sx),
                float(vp.scale.sy),
                float(vp._fit.sx),
                float(vp._fit.sy),
            )
        else:
            view_scale = (1.0, 1.0, 1.0, 1.0)
        clip_size: Region | None = None
    else:
        view_scale, clip_size = _compute_surface_key(
            layer, surface, clip_canvas=clip_canvas
        )
    padding_matrix = _resolve_padding_matrix(layer, surface)
    return (
        layer.global_region.size,
        layer.control._offset,
        layer.format,
        _resolve_layer_dtype(layer),
        layer.effects.get_padding(padding_matrix),
        view_scale,
        clip_size,
        interp,
    )


class _FullBakeFrame(BaseFrame):
    """Unclipped frame used to bake a layer's full surface bounds into cache."""

    def __init__(
        self,
        base: BaseLayer,
        surface: SurfaceProtocol,
        matrix: np.ndarray,
        bake_grid: Region,
        unpadded_bounds: Region | None = None,
    ) -> None:
        self.base = base
        self.local = False
        self._bounds = bake_grid
        self._unpadded_bounds = (
            unpadded_bounds if unpadded_bounds is not None else bake_grid
        )
        self._matrix = matrix
        self._view_region = None
        self.surface = surface
        self._dst_region = bake_grid
        self._src_region = Region.from_size(*bake_grid.size)


class LayerFrameState:
    """Estado e metadados de cache de uma camada registrada."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.matrix: np.ndarray | None = None
        self.matrix_2x2_bytes: bytes | None = None
        self.baked_warp: Image | None = None
        self.baked_effects: Image | None = None
        self.owns_baked_warp: bool = True
        self.background_calls: int = 0

        self.baked_format: ImageFormat | None = None
        self.baked_dtype: np.dtype | None = None
        self.baked_frame_size: Point | None = None
        self.baked_frame_offset: Region | None = None
        self.baked_interp: InterpMode | None = None
        self.baked_render_key: RenderKey | None = None
        self.baked_bounds: Region | None = None
        self.baked_origin_bias: tuple[int, int] = (0, 0)
        self.baked_is_full: bool = False

        self.baked_edits_snapshot: tuple[tuple[ref[EditLayer], dict[str, Any]], ...] = ()
        self.baked_effects_snapshot: tuple[tuple[ref[Effect], dict[str, Any]], ...] = ()
        self.baked_mask_snapshot: tuple[ref[Any], dict[str, Any]] | None = None

    def release_effects(self) -> None:
        """Libera o buffer de efeitos pré-assados (fechando se for independente do warp)."""
        with self._lock:
            if (
                self.baked_effects is not None
                and self.baked_effects is not self.baked_warp
            ):
                self.baked_effects.close()
            self.baked_effects = None
            self.baked_effects_snapshot = ()

    def release_all(self) -> None:
        """Libera buffers de warp e efeitos pré-assados de forma segura."""
        with self._lock:
            self.release_effects()
            if self.baked_warp is not None and self.owns_baked_warp:
                self.baked_warp.close()
            self.baked_warp = None
            self.owns_baked_warp = True
            self.baked_edits_snapshot = ()
            self.baked_mask_snapshot = None
            self.baked_interp = None
            self.baked_render_key = None
            self.baked_bounds = None
            self.baked_origin_bias = (0, 0)
            self.baked_is_full = False


def wrap_background(
    status: LayerFrameState,
    original_func: Callable[..., Any],
    bg_calls: list[int] | None = None,
    store_on_miss: bool = True,
) -> Callable[..., Any]:
    """Empacota background para retornar o buffer pré-assado quando compatível."""

    def wrapper(size: Any, format: ImageFormat, dtype: Any = np.uint8) -> Image:
        with status._lock:
            req_dtype = np.dtype(dtype)
            expected_size = (int(round(size[0])), int(round(size[1])))
            if status.baked_warp is not None and (
                status.baked_warp.size != expected_size
                or status.baked_warp.format != format
                or status.baked_warp.dtype != req_dtype
            ):
                status.release_all()
            status.background_calls += 1
            if bg_calls is not None:
                bg_calls[0] += 1
            if status.baked_warp is None:
                img = original_func(size, format, dtype=dtype)
                if store_on_miss:
                    status.baked_warp = img
                    status.owns_baked_warp = True
                return img
            return status.baked_warp

    return wrapper


class _PassThroughMask:
    """View leve de máscara usada em hits quentes do cache para preservar bounds sem reaplicar modulação."""

    __slots__ = ("_mask",)

    def __init__(self, mask: Any) -> None:
        self._mask = mask

    @property
    def visible(self) -> bool:
        return self._mask.visible

    @property
    def invert(self) -> bool:
        return self._mask.invert

    def projected_region(self, matrix: np.ndarray) -> Region:
        return self._mask.projected_region(matrix)

    def apply_to_frame(
        self,
        image: Image,
        frame: Any,
        render_fn: Any,
        interp: Any = None,
    ) -> Image:
        return image


class CachedLayerView:
    """View efêmera e isolada de uma Layer para 1 render sem mutar a Layer original."""

    __slots__ = (
        "_layer",
        "edits",
        "effects",
        "background",
        "mask",
        "_full_bake_status",
        "_full_bake_fast_hit",
    )

    def __init__(
        self,
        layer: AbstractLeafLayer,
        edits: EditStack,
        effects: EffectStack,
        background: Callable[..., Any],
        mask: Any = None,
        full_bake_status: LayerFrameState | None = None,
        full_bake_fast_hit: Image | None = None,
    ) -> None:
        object.__setattr__(self, "_layer", layer)
        object.__setattr__(self, "edits", edits)
        object.__setattr__(self, "effects", effects)
        object.__setattr__(self, "background", background)
        object.__setattr__(self, "mask", mask)
        object.__setattr__(self, "_full_bake_status", full_bake_status)
        object.__setattr__(self, "_full_bake_fast_hit", full_bake_fast_hit)

    def render_full_bake(
        self,
        render_fn: Callable[..., Image | None],
        frame: BaseFrame,
        interp: InterpMode,
    ) -> Image | None:
        """Render the layer using a full-bounds bake and return the slice for frame.dst_region."""
        status: LayerFrameState | None = self._full_bake_status
        dst_region = frame.dst_region
        if status is None or dst_region is None or getattr(frame, "local", False):
            return render_fn(self, frame, interp)

        dst_grid = dst_region.to_int()
        curr_bounds = frame.bounds

        with status._lock:
            if status.baked_is_full and status.baked_warp is not None:
                px = int(round(float(curr_bounds.x.start))) - status.baked_origin_bias[0]
                py = int(round(float(curr_bounds.y.start))) - status.baked_origin_bias[1]
                placed_grid = Region.from_rect(
                    px, py, status.baked_warp.width, status.baked_warp.height
                )
                if _grid_contains(placed_grid, dst_grid):
                    src_slice = placed_grid.overlap_with(dst_grid)
                    fast_hit: Image | None = self._full_bake_fast_hit
                    if fast_hit is not None:
                        return fast_hit.view(src_slice)
                    bake_frame = _FullBakeFrame(
                        self._layer,
                        frame.surface,
                        frame.matrix,
                        placed_grid,
                        frame._unpadded_bounds,
                    )
                    full_img = render_fn(self, bake_frame, interp)
                    if full_img is None:
                        return None
                    return full_img.view(src_slice)

                status.release_all()
                fresh_view = _build_cached_view(
                    self._layer,
                    status,
                    surface=frame.surface,
                    interp=interp,
                    full_bake=True,
                )
                target_view: CachedLayerView = fresh_view
            else:
                target_view = self

            bake_grid = _full_bake_grid(curr_bounds)
            bias = (
                int(round(float(curr_bounds.x.start))) - int(bake_grid.x.start),
                int(round(float(curr_bounds.y.start))) - int(bake_grid.y.start),
            )
            bake_frame = _FullBakeFrame(
                self._layer,
                frame.surface,
                frame.matrix,
                bake_grid,
                frame._unpadded_bounds,
            )
            full_img = render_fn(target_view, bake_frame, interp)
            if full_img is None:
                return None

            status.baked_bounds = bake_grid
            status.baked_origin_bias = bias
            status.baked_is_full = True
            if _grid_contains(bake_grid, dst_grid):
                return full_img.view(bake_grid.overlap_with(dst_grid))
            return full_img

    def __getattr__(self, name: str) -> Any:
        return getattr(self._layer, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in CachedLayerView.__slots__:
            object.__setattr__(self, name, value)
        else:
            setattr(self._layer, name, value)


class CachedGroupView:
    """View efêmera de um GroupLayer expondo filhos envolvidos em CachedLayerView."""

    __slots__ = ("_group", "_children")

    def __init__(self, group: GroupLayer, children: list[Any]) -> None:
        object.__setattr__(self, "_group", group)
        object.__setattr__(self, "_children", children)

    def __len__(self) -> int:
        return len(self._children)

    def __iter__(self) -> Iterator[Any]:
        return iter(self._children)

    def __reversed__(self) -> Iterator[Any]:
        return reversed(self._children)

    def __getitem__(self, index: Any) -> Any:
        return self._children[index]

    def __getattr__(self, name: str) -> Any:
        return getattr(self._group, name)


BaseLayer.register(CachedLayerView)
AbstractLeafLayer.register(CachedLayerView)
Layer.register(CachedLayerView)
FullBakeCachedLayer.register(CachedLayerView)
BaseLayer.register(CachedGroupView)
Container.register(CachedGroupView)
AbstractGroupLayer.register(CachedGroupView)
GroupLayer.register(CachedGroupView)


class CacheEffect(Effect):
    """Efeito guardião de cache posicionado no início da cadeia de efeitos da view."""

    def __init__(
        self,
        status: LayerFrameState,
        layer: AbstractLeafLayer,
        delta_edits: EditStack,
        bg_fn: Callable[..., Any],
        render_key: RenderKey,
        has_user_effects: bool = False,
        has_dynamic_following: bool = False,
        padding_effects: tuple[Effect, ...] = (),
        use_baked_effects: bool = False,
        is_delta_mode: bool = False,
        bg_calls: list[int] | None = None,
    ) -> None:
        super().__init__(visible=True, name="CacheEffect")
        self.status = status
        self.layer = layer
        self.delta_edits = delta_edits
        self.bg_fn = bg_fn
        self.render_key = render_key
        self.has_user_effects = has_user_effects
        self.has_dynamic_following = has_dynamic_following
        self.padding_effects = padding_effects
        self.use_baked_effects = use_baked_effects
        self.is_delta_mode = is_delta_mode
        self.bg_calls = bg_calls if bg_calls is not None else [0]

    def get_padding(
        self, matrix: np.ndarray | None = None
    ) -> tuple[int, int, int, int]:
        if not self.padding_effects:
            return (0, 0, 0, 0)
        return EffectStack(self.padding_effects).get_padding(matrix)

    def merge(self, other: Effect, matrix: np.ndarray) -> Effect | None:
        return None

    def apply(self, image: Image, matrix: np.ndarray) -> Image:
        with self.status._lock:
            # 1. Se esta view está em modo delta e o renderizador usou Fast-Path (bg_calls == 0):
            if (
                self.is_delta_mode
                and self.status.baked_warp is not None
                and self.bg_calls[0] == 0
            ):
                bg = self.bg_fn(image.size, self.layer.format, dtype=image.dtype)
                active_edit = next((e for e in self.delta_edits if e.visible), None)
                if active_edit is not None:
                    active_edit.blend_into(bg, image, Region.from_size(*image.size))
                image = bg
            elif self.status.baked_warp is None:
                self.status.baked_warp = image.crop()
                self.status.owns_baked_warp = True
                image = self.status.baked_warp

            # Atualiza metadados de estado após a captura do baked_warp
            self.status.matrix = self.layer.matrix.copy()
            self.status.matrix_2x2_bytes = _matrix_distortion_bytes(self.layer.matrix)
            self.status.baked_format = self.layer.format
            self.status.baked_dtype = image.dtype
            self.status.baked_frame_size = self.layer.global_region.size
            self.status.baked_frame_offset = self.layer.control._offset
            self.status.baked_interp = self.render_key[-1]
            self.status.baked_render_key = self.render_key
            if self.status.baked_warp is not None:
                self.status.baked_edits_snapshot = tuple(
                    snapshot_edit(e) for e in self.layer.edits
                )
                self.status.baked_mask_snapshot = _snapshot_mask(self.layer)

            # 2. Se esta view foi montada para reutilizar o bake de efeitos estáticos:
            if self.use_baked_effects and self.status.baked_effects is not None:
                return (
                    self.status.baked_effects.crop()
                    if self.has_dynamic_following
                    else self.status.baked_effects
                )

            # 3. Isola o buffer antes de efeitos do usuário:
            if self.has_user_effects:
                return image.crop()

            return image


class CaptureBakedEffectsEffect(Effect):
    """Efeito de captura que armazena a imagem resultante após os efeitos estáticos."""

    def __init__(
        self,
        status: LayerFrameState,
        layer: AbstractLeafLayer,
        static_effects: list[Effect] | None = None,
        has_dynamic_following: bool = False,
    ) -> None:
        super().__init__(visible=True, name="CaptureBakedEffectsEffect")
        self.status = status
        self.layer = layer
        self.static_effects = static_effects or []
        self.has_dynamic_following = has_dynamic_following

    def get_padding(
        self, matrix: np.ndarray | None = None
    ) -> tuple[int, int, int, int]:
        return (0, 0, 0, 0)

    def merge(self, other: Effect, matrix: np.ndarray) -> Effect | None:
        return None

    def apply(self, image: Image, matrix: np.ndarray) -> Image:
        with self.status._lock:
            if self.status.baked_effects is None:
                self.status.baked_effects = image
                self.status.baked_effects_snapshot = tuple(
                    snapshot_effect(e) for e in self.static_effects
                )
            return image.crop() if self.has_dynamic_following else image


def _build_cached_view(
    layer: AbstractLeafLayer,
    status: LayerFrameState,
    surface: SurfaceProtocol | None = None,
    interp: InterpMode | None = None,
    *,
    clip_canvas: bool = False,
    full_bake: bool = False,
) -> CachedLayerView:
    """Constrói uma CachedLayerView isolada para a camada sem mutar a Layer real."""
    view_bg_calls = [0]
    curr_2x2_bytes = _matrix_distortion_bytes(layer.matrix)

    with status._lock:
        effective_interp = interp if interp is not None else status.baked_interp
        render_key = _compute_render_key(
            layer,
            surface,
            interp=effective_interp,
            clip_canvas=clip_canvas,
            full_bake=full_bake,
        )
        status.background_calls = 0

        # 1. Distorção 2x2 e assinatura de saída (size, offset, format, dtype, viewport zoom, clip)
        matrix_changed = (
            status.matrix_2x2_bytes is None
            or curr_2x2_bytes != status.matrix_2x2_bytes
        )
        render_key_changed = (
            status.baked_render_key is not None
            and render_key != status.baked_render_key
        )

        # 2. Verificar integridade dos edits que compõem o baked_warp
        edits_changed = False
        if status.baked_warp is not None:
            if len(layer.edits) < len(status.baked_edits_snapshot):
                edits_changed = True
            else:
                for (saved_ref, saved_state), current in zip(
                    status.baked_edits_snapshot, layer.edits
                ):
                    curr_state = (
                        current.cache_state()
                        if isinstance(current, Cacheable)
                        else {"visible": current.visible, "blend_mode": current.blend_mode}
                    )
                    if saved_ref() is not current or saved_state != curr_state:
                        edits_changed = True
                        break

        # 3. Particionar efeitos entre estáticos e dinâmicos e verificar snapshot
        visible_user_effects = [e for e in layer.effects if e.visible]

        first_dynamic_idx = -1
        for i, eff in enumerate(visible_user_effects):
            if not is_cacheable_effect(eff):
                first_dynamic_idx = i
                break

        if first_dynamic_idx == -1:
            static_effects = visible_user_effects
            dynamic_effects: list[Effect] = []
        elif first_dynamic_idx == 0:
            static_effects = []
            dynamic_effects = visible_user_effects
        else:
            static_effects = visible_user_effects[:first_dynamic_idx]
            dynamic_effects = visible_user_effects[first_dynamic_idx:]

        has_dynamic = bool(dynamic_effects)
        has_user_effects = bool(visible_user_effects)

        current_static_snapshot = tuple(snapshot_effect(e) for e in static_effects)
        current_mask_snapshot = _snapshot_mask(layer)
        mask_changed = (
            status.baked_warp is not None
            and current_mask_snapshot != status.baked_mask_snapshot
        )
        effects_changed = (
            status.baked_effects is not None
            and current_static_snapshot != status.baked_effects_snapshot
        )

        # 4. Invalidação de bakes (liberando buffers substituídos deterministicamente)
        has_new_edits = (
            status.baked_warp is not None
            and len(layer.edits) > len(status.baked_edits_snapshot)
        )
        has_active_mask = current_mask_snapshot is not None

        if (
            matrix_changed
            or render_key_changed
            or edits_changed
            or mask_changed
            or (has_new_edits and has_active_mask)
        ):
            status.release_all()
        elif effects_changed or has_new_edits:
            status.release_effects()

        # 5. Preparar os edits e máscara na view (sem mutar layer)
        is_delta_mode = status.baked_warp is not None
        if not is_delta_mode:
            view_edits = EditStack(layer.edits)
            view_mask: Any = layer.mask
        else:
            view_edits = EditStack(layer.edits[len(status.baked_edits_snapshot):])
            view_mask = (
                _PassThroughMask(layer.mask)
                if (layer.mask is not None and layer.mask.visible)
                else layer.mask
            )

        bg_fn = wrap_background(
            status,
            layer.background,
            bg_calls=view_bg_calls,
            store_on_miss=is_delta_mode,
        )

        # 6. Preparar os efeitos na view (sem mutar layer._effects)
        if status.baked_effects is not None:
            view_effects = EffectStack([
                CacheEffect(
                    status,
                    layer,
                    view_edits,
                    bg_fn,
                    render_key,
                    has_user_effects=has_user_effects,
                    has_dynamic_following=has_dynamic,
                    padding_effects=tuple(static_effects),
                    use_baked_effects=True,
                    is_delta_mode=is_delta_mode,
                    bg_calls=view_bg_calls,
                ),
                *dynamic_effects,
            ])
        elif static_effects:
            view_effects = EffectStack([
                CacheEffect(
                    status,
                    layer,
                    view_edits,
                    bg_fn,
                    render_key,
                    has_user_effects=has_user_effects,
                    has_dynamic_following=True,
                    use_baked_effects=False,
                    is_delta_mode=is_delta_mode,
                    bg_calls=view_bg_calls,
                ),
                *static_effects,
                CaptureBakedEffectsEffect(
                    status,
                    layer,
                    static_effects=static_effects,
                    has_dynamic_following=has_dynamic,
                ),
                *dynamic_effects,
            ])
        elif dynamic_effects:
            view_effects = EffectStack([
                CacheEffect(
                    status,
                    layer,
                    view_edits,
                    bg_fn,
                    render_key,
                    has_user_effects=has_user_effects,
                    has_dynamic_following=True,
                    use_baked_effects=False,
                    is_delta_mode=is_delta_mode,
                    bg_calls=view_bg_calls,
                ),
                *dynamic_effects,
            ])
        else:
            view_effects = EffectStack([
                CacheEffect(
                    status,
                    layer,
                    view_edits,
                    bg_fn,
                    render_key,
                    has_user_effects=has_user_effects,
                    has_dynamic_following=False,
                    use_baked_effects=False,
                    is_delta_mode=is_delta_mode,
                    bg_calls=view_bg_calls,
                )
            ])

        fast_hit_img: Image | None = None
        if (
            full_bake
            and status.baked_is_full
            and is_delta_mode
            and not has_new_edits
            and not has_dynamic
        ):
            if not static_effects:
                fast_hit_img = status.baked_warp
            elif status.baked_effects is not None:
                fast_hit_img = status.baked_effects

    return CachedLayerView(
        layer,
        view_edits,
        view_effects,
        bg_fn,
        mask=view_mask,
        full_bake_status=status if full_bake else None,
        full_bake_fast_hit=fast_hit_img,
    )


def _unwrap_cache_target(obj: Any) -> Any:
    """Desempacota proxies reativos e views efêmeras de cache até o nó real."""
    curr = obj
    while True:
        if isinstance(curr, CachedLayerView):
            curr = curr._layer
        elif isinstance(curr, CachedGroupView):
            curr = curr._group
        elif getattr(type(curr), "_IS_HISTORY_PROXY", False):
            curr = object.__getattribute__(curr, "_target")
        else:
            return curr


class LayerCache(AbstractLayerCache):
    """Gerenciador central de cache incremental baseado em CachedLayerView."""

    def __init__(self, max_bake_bytes: int = DEFAULT_MAX_BAKE_BYTES) -> None:
        if max_bake_bytes <= 0:
            raise ValueError(
                f"max_bake_bytes must be positive, got {max_bake_bytes}."
            )
        self._max_bake_bytes = int(max_bake_bytes)
        self._lock = threading.RLock()
        self._states: WeakKeyDictionary[AbstractLeafLayer, LayerFrameState] = (
            WeakKeyDictionary()
        )

    @property
    def max_bake_bytes(self) -> int:
        """Maximum byte budget for pan-invariant full-layer bakes."""
        return self._max_bake_bytes

    def register(self, item: AbstractLeafLayer | Container) -> None:
        """Registra a camada ou contêiner (recursivo) para gerenciamento de cache."""
        with self._lock:
            target = _unwrap_cache_target(item)
            if isinstance(target, Container):
                for child in target:
                    if isinstance(child, (AbstractLeafLayer, Container)):
                        self.register(child)
                return

            if not isinstance(target, AbstractLeafLayer):
                return

            if target not in self._states:
                self._states[target] = LayerFrameState()

    def unregister(self, item: AbstractLeafLayer | Container) -> None:
        """Remove a camada ou contêiner do gerenciamento de cache e libera buffers."""
        with self._lock:
            target = _unwrap_cache_target(item)
            if isinstance(target, Container):
                for child in target:
                    if isinstance(child, (AbstractLeafLayer, Container)):
                        self.unregister(child)
                return

            if not isinstance(target, AbstractLeafLayer):
                return

            state = self._states.pop(target, None)
            if state is not None:
                state.release_all()

    def clear(self) -> None:
        """Invalida e fecha todos os buffers pré-assados mantendo as camadas registradas."""
        with self._lock:
            for state in self._states.values():
                state.release_all()

    def close(self) -> None:
        """Libera todos os buffers pré-assados e limpa todos os registros do cache."""
        with self._lock:
            for state in list(self._states.values()):
                state.release_all()
            self._states.clear()

    def wrap(
        self,
        target: BaseLayer | Container | Sequence[BaseLayer],
        effective_region: Region | None = None,
        surface: SurfaceProtocol | None = None,
        interp: InterpMode | None = None,
        *,
        clip_canvas: bool = False,
    ) -> Any:
        """Retorna view/sequência cacheada para Layer, GroupLayer, Container ou Sequence."""
        with self._lock:
            raw = _unwrap_cache_target(target)

            if isinstance(raw, AbstractLeafLayer):
                if raw not in self._states:
                    return target
                layer_bounds, _ = _resolve_layer_bounds_on_surface(raw, surface)
                full_bake = _full_bake_fits(raw, layer_bounds, self._max_bake_bytes)
                if effective_region is not None:
                    if not effective_region.overlaps(layer_bounds):
                        return target
                    if (
                        not full_bake
                        and (layer_bounds & effective_region).size != layer_bounds.size
                    ):
                        return target
                status = self._states[raw]
                with status._lock:
                    return _build_cached_view(
                        raw,
                        status,
                        surface=surface,
                        interp=interp,
                        clip_canvas=clip_canvas,
                        full_bake=full_bake,
                    )

            if isinstance(raw, GroupLayer):
                children = list(raw)
                wrapped = [
                    self.wrap(
                        child,
                        effective_region,
                        surface=surface,
                        interp=interp,
                        clip_canvas=clip_canvas,
                    )
                    for child in children
                ]
                if all(w is c for w, c in zip(wrapped, children)):
                    return target
                return CachedGroupView(raw, wrapped)

            if isinstance(raw, (Container, Sequence)) and not isinstance(
                raw, (str, bytes)
            ):
                items = list(raw)
                wrapped = [
                    self.wrap(
                        item,
                        effective_region,
                        surface=surface,
                        interp=interp,
                        clip_canvas=clip_canvas,
                    )
                    for item in items
                ]
                if all(w is c for w, c in zip(wrapped, items)):
                    return target
                return wrapped

            return target

    def is_dirty(
        self,
        layer: AbstractLeafLayer,
        surface: SurfaceProtocol | None = None,
        interp: InterpMode | None = None,
        *,
        clip_canvas: bool = False,
    ) -> bool:
        """Verifica se a camada precisa ser renderizada do zero."""
        with self._lock:
            target = _unwrap_cache_target(layer)
            if target not in self._states:
                return True
            status = self._states[target]
            with status._lock:
                if status.baked_warp is None or status.matrix_2x2_bytes is None:
                    return True
                if _matrix_distortion_bytes(target.matrix) != status.matrix_2x2_bytes:
                    return True
                if status.baked_format is not None and target.format != status.baked_format:
                    return True
                if (
                    status.baked_frame_size is not None
                    and target.global_region.size != status.baked_frame_size
                ):
                    return True
                if (
                    status.baked_frame_offset is not None
                    and target.control._offset != status.baked_frame_offset
                ):
                    return True
                if (
                    status.baked_dtype is not None
                    and _resolve_layer_dtype(target) != status.baked_dtype
                ):
                    return True
                if (
                    interp is not None
                    and status.baked_interp is not None
                    and interp != status.baked_interp
                ):
                    return True
                if surface is not None and status.baked_render_key is not None:
                    effective_interp = (
                        interp if interp is not None else status.baked_interp
                    )
                    layer_bounds, _ = _resolve_layer_bounds_on_surface(
                        target, surface
                    )
                    full_bake = _full_bake_fits(
                        target, layer_bounds, self._max_bake_bytes
                    )
                    if (
                        _compute_render_key(
                            target,
                            surface,
                            interp=effective_interp,
                            clip_canvas=clip_canvas,
                            full_bake=full_bake,
                        )
                        != status.baked_render_key
                    ):
                        return True
                if len(target.edits) != len(status.baked_edits_snapshot):
                    return True
                for (saved_ref, saved_state), current in zip(
                    status.baked_edits_snapshot, target.edits
                ):
                    curr_state = (
                        current.cache_state()
                        if isinstance(current, Cacheable)
                        else {"visible": current.visible, "blend_mode": current.blend_mode}
                    )
                    if saved_ref() is not current or saved_state != curr_state:
                        return True
                visible_user_effects = [e for e in target.effects if e.visible]
                static_effects = []
                for eff in visible_user_effects:
                    if not is_cacheable_effect(eff):
                        break
                    static_effects.append(eff)
                if _snapshot_mask(target) != status.baked_mask_snapshot:
                    return True
                if status.baked_effects is not None:
                    current_static_snapshot = tuple(
                        snapshot_effect(e) for e in static_effects
                    )
                    if current_static_snapshot != status.baked_effects_snapshot:
                        return True
                elif static_effects:
                    return True
                return False

    def set_baked(
        self,
        layer: AbstractLeafLayer,
        image: Image,
        matrix: np.ndarray | None = None,
    ) -> None:
        """Injeta externamente um buffer pré-assado na camada (ex: Anifuse 2-pass)."""
        with self._lock:
            target = _unwrap_cache_target(layer)
            if target not in self._states:
                self.register(target)
            status = self._states[target]
            with status._lock:
                status.release_all()
                status.baked_warp = image
                status.owns_baked_warp = False
                status.matrix = target.matrix.copy() if matrix is None else matrix.copy()
                status.matrix_2x2_bytes = _matrix_distortion_bytes(status.matrix)
                status.baked_format = image.format
                status.baked_dtype = image.dtype
                status.baked_frame_size = target.global_region.size
                status.baked_frame_offset = target.control._offset
                status.baked_render_key = None
                status.baked_edits_snapshot = tuple(
                    snapshot_edit(e) for e in target.edits
                )
                status.baked_effects_snapshot = ()
                status.baked_mask_snapshot = _snapshot_mask(target)

    def get_state(self, layer: AbstractLeafLayer) -> LayerFrameState | None:
        """Retorna o estado de cache da camada, se registrada."""
        with self._lock:
            target = _unwrap_cache_target(layer)
            return self._states.get(target)
