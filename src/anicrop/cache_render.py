"""Composed scene cache (ContainerCache) and wrapper renderer (CacheRender)."""

from __future__ import annotations

import math
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from functools import reduce
from operator import or_
from typing import Any
from weakref import ref

import numpy as np

from anicrop.blend import blend_normal, harmonize_rendered_image
from anicrop.cache import LayerCache, is_cacheable_effect, snapshot_effect
from anicrop.color import opaque_alpha_for_dtype
from anicrop.container import BaseLayer, Container, GroupLayer, freeze_geometry
from anicrop.enums import ImageFormat, InterpMode
from anicrop.frame import (
    BaseFrame,
    SurfaceProtocol,
    calculate_effective_region,
    clip_region,
)
from anicrop.image import Image
from anicrop.interfaces.cache import AbstractLayerCache
from anicrop.interfaces.layer import AbstractLeafLayer
from anicrop.render import (
    BaseRenderer,
    ViewportRender,
    warp_affine,
    warp_perspective,
)
from anicrop.scratch import ScratchBuffer
from anicrop.spatial import Region
from anicrop.transform import is_perspective, mat_global, mat_inverse, mat_translation
from anicrop.viewport import Viewport

DEFAULT_MAX_CONTAINER_BYTES = 64 * 1024 * 1024
_SCALE_PRECISION = 6


@dataclass(slots=True)
class _CacheEntry:
    """Cached composed buffer with opacity flags and byte footprint."""

    image: Image
    empty: bool
    opaque: bool
    nbytes: int
    key: tuple[Any, ...]
    scene_key: tuple[Any, ...] = ()
    view_matrix: np.ndarray | None = None
    origin: tuple[int, int] = (0, 0)
    surface: SurfaceProtocol | None = None


def _is_axis_aligned_scale_translation(matrix: np.ndarray) -> bool:
    """Check whether a 3x3 homogeneous matrix is pure positive scale + translation."""
    return (
        float(matrix[0, 0]) > 0.0
        and float(matrix[1, 1]) > 0.0
        and abs(float(matrix[0, 1])) <= 1e-9
        and abs(float(matrix[1, 0])) <= 1e-9
        and abs(float(matrix[2, 0])) <= 1e-9
        and abs(float(matrix[2, 1])) <= 1e-9
        and abs(float(matrix[2, 2]) - 1.0) <= 1e-9
    )


def _make_projected_viewport(
    viewport: Viewport,
    u0: float,
    v0: float,
    width: int,
    height: int,
    s_x: float,
    s_y: float,
) -> Viewport:
    """Build a virtual Viewport covering (u0, v0, width, height) at scale (s_x, s_y)."""
    cw, ch = viewport.canvas_size
    vp = Viewport(
        (width, height),
        fit_scale=1.0,
        canvas=viewport._canvas,
        bg_color=(0, 0, 0, 0),
    )
    vp.scale = (s_x, s_y)
    rx = (u0 + width * 0.5) / s_x - cw * 0.5
    ry = (v0 + height * 0.5) / s_y - ch * 0.5
    vp.region = Region.from_rect(rx, ry, width, height)
    return vp


def _scene_world_bounds(
    nodes: Sequence[BaseLayer] | Container,
) -> Region | None:
    """Return the union of effective Canvas-space regions for all renderable nodes."""
    regions = [
        roi
        for node in nodes
        if node.is_renderable
        and (roi := calculate_effective_region(node)) is not None
    ]
    if not regions:
        return None
    return reduce(or_, regions)


def _estimate_bytes(
    width: int,
    height: int,
    image_format: ImageFormat,
    dtype: np.dtype,
) -> int:
    """Estimate buffer byte footprint using actual channel count and dtype itemsize."""
    return int(width) * int(height) * image_format.channels * np.dtype(dtype).itemsize


def _make_entry(
    image: Image,
    key: tuple[Any, ...],
    surface: SurfaceProtocol | None = None,
    *,
    scene_key: tuple[Any, ...] = (),
    view_matrix: np.ndarray | None = None,
    origin: tuple[int, int] = (0, 0),
) -> _CacheEntry:
    """Wrap a rendered image with precomputed empty/opaque flags."""
    arr = image[...]
    if image.has_alpha:
        alpha = arr[..., -1]
        is_empty = not bool(np.any(alpha))
        if is_empty:
            is_opaque = False
        else:
            opaque_val = opaque_alpha_for_dtype(image.dtype)
            is_opaque = bool(np.all(alpha >= opaque_val))
    else:
        is_empty = False
        is_opaque = True
    return _CacheEntry(
        image=image,
        empty=is_empty,
        opaque=is_opaque,
        nbytes=int(arr.nbytes),
        key=key,
        scene_key=scene_key,
        view_matrix=view_matrix.copy() if view_matrix is not None else None,
        origin=origin,
        surface=surface,
    )


def _normalize_nodes(
    container: Sequence[BaseLayer] | Container,
) -> Sequence[BaseLayer] | Container:
    """Normalize a root GroupLayer into a single-item sequence."""
    return (container,) if isinstance(container, GroupLayer) else container


def _unwrap_proxy(node: Any) -> Any:
    """Unwrap history proxies down to the underlying layer or group node."""
    curr = node
    while getattr(type(curr), "_IS_HISTORY_PROXY", False):
        curr = object.__getattribute__(curr, "_target")
    return curr


def _snapshot_mask_state(node: BaseLayer) -> tuple[Any, ...] | None:
    """Capture weak reference and cache state of a node's active mask."""
    mask = node.mask
    if mask is None or not mask.visible:
        return None
    return (ref(mask), mask.cache_state())


def _snapshot_effects_state(node: BaseLayer) -> tuple[Any, ...] | None:
    """Capture static effects snapshot, or None if any visible effect is dynamic."""
    items: list[tuple[ref[Any], dict[str, Any]]] = []
    for effect in node.effects:
        if not effect.visible:
            continue
        if not is_cacheable_effect(effect):
            return None
        items.append(snapshot_effect(effect))
    return tuple(items)


def _build_scene_signature(
    nodes: Sequence[BaseLayer] | Container,
) -> tuple[tuple[Any, ...] | None, list[AbstractLeafLayer]]:
    """Build a structural scene signature and collect renderable leaf layers."""
    sig_items: list[Any] = []
    leaves: list[AbstractLeafLayer] = []

    for node in nodes:
        raw = _unwrap_proxy(node)
        if not raw.is_renderable:
            continue
        effects_sig = _snapshot_effects_state(raw)
        if effects_sig is None:
            return None, []
        mask_sig = _snapshot_mask_state(raw)
        mat_bytes = np.ascontiguousarray(mat_global(raw), dtype=np.float64).tobytes()
        common = (
            ref(raw),
            float(raw.opacity),
            raw.blend_mode,
            mat_bytes,
            mask_sig,
            effects_sig,
        )
        if isinstance(raw, GroupLayer):
            child_sig, child_leaves = _build_scene_signature(raw)
            if child_sig is None:
                return None, []
            sig_items.append((*common, raw.frame.clips_children, raw.region, child_sig))
            leaves.extend(child_leaves)
        else:
            sig_items.append(common)
            if isinstance(raw, AbstractLeafLayer):
                leaves.append(raw)

    return tuple(sig_items), leaves


def _copy_or_blend_region(
    output: Image,
    dst_local: Region,
    src_image: Image,
    src_local: Region,
    *,
    is_empty: bool,
    is_opaque: bool,
) -> None:
    """Blit src_local into dst_local using np.copyto when opaque and compatible."""
    if is_empty:
        return
    if (
        is_opaque
        and src_image.format == output.format
        and src_image.dtype == output.dtype
    ):
        np.copyto(output[dst_local], src_image[src_local])
        return
    src_view = harmonize_rendered_image(src_image.view(src_local), output)
    blend_normal(output.view(dst_local), src_view)


class ContainerCache:
    """Thread-safe cache holding a composed scene buffer backed by a LayerCache."""

    def __init__(
        self,
        layer_cache: AbstractLayerCache | None = None,
        max_bytes: int = DEFAULT_MAX_CONTAINER_BYTES,
    ) -> None:
        if max_bytes <= 0:
            raise ValueError(f"max_bytes must be positive, got {max_bytes}.")
        self._max_bytes = int(max_bytes)
        if layer_cache is None:
            self._layer_cache: AbstractLayerCache = LayerCache()
            self._owns_layer_cache = True
        else:
            self._layer_cache = layer_cache
            self._owns_layer_cache = False
        self._lock = threading.RLock()
        self._entry: _CacheEntry | None = None
        self._dirty: bool = False
        self._hits: int = 0
        self._misses: int = 0

    @property
    def max_bytes(self) -> int:
        """Maximum byte footprint allowed for the composed snapshot buffer."""
        return self._max_bytes

    @property
    def layer_cache(self) -> AbstractLayerCache:
        """LayerCache backing per-layer dirty checks and partial recomposition."""
        return self._layer_cache

    @property
    def bytes_used(self) -> int:
        """Pixel bytes currently retained by the cached composed buffer."""
        with self._lock:
            return self._entry.nbytes if self._entry is not None else 0

    @property
    def hits(self) -> int:
        """Cumulative count of composed cache hits."""
        with self._lock:
            return self._hits

    @property
    def misses(self) -> int:
        """Cumulative count of composed cache misses."""
        with self._lock:
            return self._misses

    def get(
        self,
        key: tuple[Any, ...],
        leaves: Sequence[AbstractLeafLayer],
        *,
        interp: InterpMode,
        layer_cache: AbstractLayerCache | None = None,
    ) -> _CacheEntry | None:
        """Return the cached entry if key matches and all leaf layers remain clean."""
        active_lc = self._layer_cache if layer_cache is None else layer_cache
        with self._lock:
            entry = self._entry
            if entry is None or self._dirty or entry.key != key:
                return None
            for leaf in leaves:
                if active_lc.is_dirty(leaf, interp=interp):
                    return None
            self._hits += 1
            return entry

    def get_reprojectable(
        self,
        scene_key: tuple[Any, ...],
        leaves: Sequence[AbstractLeafLayer],
        *,
        layer_cache: AbstractLayerCache | None = None,
    ) -> _CacheEntry | None:
        """Return cached entry compatible for delta-matrix reprojection if clean."""
        active_lc = self._layer_cache if layer_cache is None else layer_cache
        with self._lock:
            entry = self._entry
            if (
                entry is None
                or self._dirty
                or entry.view_matrix is None
                or entry.scene_key != scene_key
            ):
                return None
            for leaf in leaves:
                if active_lc.is_dirty(leaf):
                    return None
            self._hits += 1
            return entry

    def store(
        self,
        key: tuple[Any, ...],
        image: Image,
        surface: SurfaceProtocol | None = None,
        *,
        scene_key: tuple[Any, ...] = (),
        view_matrix: np.ndarray | None = None,
        origin: tuple[int, int] = (0, 0),
    ) -> _CacheEntry:
        """Store a newly composed image, closing any previously held buffer."""
        entry = _make_entry(
            image,
            key,
            surface=surface,
            scene_key=scene_key,
            view_matrix=view_matrix,
            origin=origin,
        )
        with self._lock:
            if self._entry is not None and self._entry.image is not image:
                self._entry.image.close()
            self._entry = entry
            self._dirty = False
            self._misses += 1
            return entry

    def invalidate(self) -> None:
        """Lazily mark the composed snapshot as dirty without discarding LayerCache."""
        with self._lock:
            self._dirty = True

    def clear(self) -> None:
        """Release the composed snapshot buffer while keeping the cache reusable."""
        with self._lock:
            if self._entry is not None:
                self._entry.image.close()
            self._entry = None
            self._dirty = False

    def close(self) -> None:
        """Release the composed snapshot and close the owned LayerCache if any."""
        self.clear()
        if self._owns_layer_cache and hasattr(self._layer_cache, "close"):
            self._layer_cache.close()

    def __enter__(self) -> ContainerCache:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


class CacheRender[FrameT: BaseFrame](BaseRenderer[FrameT]):
    """BaseRenderer wrapper that caches composed scene output in a ContainerCache."""

    def __init__(
        self,
        renderer: BaseRenderer[FrameT],
        cache: ContainerCache | None = None,
    ) -> None:
        super().__init__(renderer.frame_cls, target_size=renderer._target_size)
        self._renderer = renderer
        self._reproject_scratch = ScratchBuffer()
        if cache is None:
            self._cache = ContainerCache()
            self._owns_cache = True
        else:
            self._cache = cache
            self._owns_cache = False

    @property
    def cache(self) -> ContainerCache:
        """ContainerCache storing the composed buffer and backing LayerCache."""
        return self._cache

    @property
    def renderer(self) -> BaseRenderer[FrameT]:
        """Wrapped inner renderer invoked on cache misses."""
        return self._renderer

    def _surface_region(self, surface: SurfaceProtocol) -> Region:
        return self._renderer._surface_region(surface)

    def _active_layer_cache(
        self, cache: AbstractLayerCache | None
    ) -> AbstractLayerCache:
        return self._cache.layer_cache if cache is None else cache

    def _register_leaves(
        self,
        leaves: Sequence[AbstractLeafLayer],
        layer_cache: AbstractLayerCache,
    ) -> None:
        for leaf in leaves:
            layer_cache.register(leaf)

    def _prepare_output(
        self,
        surface: SurfaceProtocol,
        view_region: Region | None,
        format: ImageFormat,
        dst: Image | None,
    ) -> tuple[Image, Region] | None:
        surf_region = self._surface_region(surface)
        if view_region is None:
            output_region = surf_region
            if dst is not None:
                expected_size = surf_region.to_int().size
                if dst.size != expected_size:
                    raise ValueError(
                        f"Expected dst size {expected_size}, got {dst.size}."
                    )
                output = dst
            else:
                output = Image.new(
                    surf_region.to_int().size,
                    format,
                    color=surface.bg_color,
                    dtype=surface.dtype,
                )
            return output, output_region

        output_region = clip_region(view_region, surf_region)
        if output_region is None:
            return None
        if dst is not None:
            output = self._renderer._resolve_patch_target(
                dst, surf_region, output_region
            )
        else:
            output = Image.new(
                output_region.to_int().size,
                format,
                color=surface.bg_color,
                dtype=surface.dtype,
            )
        return output, output_region

    def _blit_projected_entry(
        self,
        entry: _CacheEntry,
        viewport: Viewport,
        output: Image,
        output_region: Region,
        *,
        clip_canvas: bool,
        clear: bool,
    ) -> Image:
        m_view = viewport.view_matrix
        origin_x = int(round(float(m_view[0, 2]) + entry.origin[0]))
        origin_y = int(round(float(m_view[1, 2]) + entry.origin[1]))

        output_grid = output_region.to_int()
        if clip_canvas:
            target_clip = clip_region(viewport.canvas_screen_region, output_region)
            if target_clip is None:
                if clear:
                    output.fill(viewport.bg_color)
                return output
            target_grid = target_clip.to_int()
        else:
            target_grid = output_grid

        cached_screen = Region.from_rect(
            origin_x, origin_y, entry.image.width, entry.image.height
        )
        if not cached_screen.overlaps(target_grid):
            if clear:
                output.fill(viewport.bg_color)
            return output

        vis = cached_screen & target_grid
        src_local = cached_screen.overlap_with(vis)
        dst_local = output_grid.overlap_with(vis)
        covers_output = (
            not entry.empty
            and entry.opaque
            and entry.image.format == output.format
            and entry.image.dtype == output.dtype
            and dst_local.size == output_grid.size
        )
        if clear and not covers_output:
            output.fill(viewport.bg_color)

        _copy_or_blend_region(
            output,
            dst_local,
            entry.image,
            src_local,
            is_empty=entry.empty,
            is_opaque=entry.opaque,
        )
        return output

    def _reproject_projected_entry(
        self,
        entry: _CacheEntry,
        viewport: Viewport,
        output: Image,
        output_region: Region,
        interp: InterpMode,
        *,
        clear: bool,
    ) -> Image:
        """Reproject cached projected buffer into output using M_delta and interp."""
        if clear:
            output.fill(viewport.bg_color)
        if entry.empty or entry.view_matrix is None:
            return output

        output_grid = output_region.to_int()
        out_w, out_h = int(output_grid.width), int(output_grid.height)
        m_out_inv = mat_translation(
            -float(output_grid.x.start), -float(output_grid.y.start)
        )
        m_delta = m_out_inv @ viewport.view_matrix @ mat_inverse(entry.view_matrix)

        scratch = self._reproject_scratch.configure(
            (out_w, out_h), entry.image.format, dtype=entry.image.dtype
        )
        dst_arr = scratch[Region.from_size(out_w, out_h)]
        warp_fn = warp_perspective if is_perspective(m_delta) else warp_affine
        warp_fn(
            entry.image[...],
            m_delta,
            (out_w, out_h),
            interp=interp,
            dst=dst_arr,
            format=entry.image.format,
            auto_pad=True,
        )
        warped = Image(dst_arr, entry.image.format)
        blend_normal(output, harmonize_rendered_image(warped, output))
        return output

    def _render_projected_viewport(
        self,
        container: Sequence[BaseLayer] | Container,
        viewport: Viewport,
        view_region: Region | None,
        format: ImageFormat,
        interp: InterpMode,
        cache: AbstractLayerCache | None,
        *,
        clip_canvas: bool,
        dst: Image | None,
        clear: bool,
        reproject: bool,
    ) -> Image | None:
        assert isinstance(self._renderer, ViewportRender)
        mode_tag = "canvas" if clip_canvas else "scene"
        active_lc = self._active_layer_cache(cache)
        m_view = viewport.view_matrix
        cache_format = format.with_alpha
        dtype = np.dtype(viewport.dtype)
        nodes = _normalize_nodes(container)

        def _fallback() -> Image | None:
            if clip_canvas:
                return self._renderer.render_canvas(
                    container,
                    viewport,
                    view_region=view_region,
                    format=format,
                    interp=interp,
                    cache=active_lc,
                    dst=dst,
                    clear=clear,
                )
            if view_region is not None:
                return self._renderer.render_patch(
                    container,
                    viewport,
                    view_region,
                    format=format,
                    interp=interp,
                    cache=active_lc,
                    dst=dst,
                    clear=clear,
                )
            return self._renderer.render_scene(
                container,
                viewport,
                format=format,
                interp=interp,
                cache=active_lc,
                dst=dst,
                clear=clear,
            )

        with freeze_geometry(nodes):
            if reproject:
                scene_sig, leaves = _build_scene_signature(nodes)
                if scene_sig is not None:
                    scene_key = (mode_tag, cache_format, dtype.name, scene_sig)
                    cached_entry = self._cache.get_reprojectable(
                        scene_key, leaves, layer_cache=active_lc
                    )
                    if cached_entry is not None:
                        prepared = self._prepare_output(
                            viewport, view_region, format, dst
                        )
                        if prepared is None:
                            return None
                        output, output_region = prepared
                        same_scale = (
                            _is_axis_aligned_scale_translation(m_view)
                            and cached_entry.key[1]
                            == round(float(m_view[0, 0]), _SCALE_PRECISION)
                            and cached_entry.key[2]
                            == round(float(m_view[1, 1]), _SCALE_PRECISION)
                            and cached_entry.key[5] == interp
                        )
                        if same_scale:
                            return self._blit_projected_entry(
                                cached_entry,
                                viewport,
                                output,
                                output_region,
                                clip_canvas=clip_canvas,
                                clear=clear,
                            )
                        return self._reproject_projected_entry(
                            cached_entry,
                            viewport,
                            output,
                            output_region,
                            interp=interp,
                            clear=clear,
                        )

            if not _is_axis_aligned_scale_translation(m_view):
                return _fallback()

            s_x = float(m_view[0, 0])
            s_y = float(m_view[1, 1])

            if clip_canvas:
                cw, ch = viewport.canvas_size
                u0, v0 = 0, 0
                proj_w = max(1, int(round(cw * s_x)))
                proj_h = max(1, int(round(ch * s_y)))
            else:
                world_bounds = _scene_world_bounds(nodes)
                if world_bounds is None:
                    prepared = self._prepare_output(
                        viewport, view_region, format, dst
                    )
                    if prepared is None:
                        return None
                    output, _ = prepared
                    if clear:
                        output.fill(viewport.bg_color)
                    return output
                u0 = math.floor(float(world_bounds.x.start) * s_x)
                v0 = math.floor(float(world_bounds.y.start) * s_y)
                u1 = math.ceil(float(world_bounds.x.end) * s_x)
                v1 = math.ceil(float(world_bounds.y.end) * s_y)
                proj_w = max(1, u1 - u0)
                proj_h = max(1, v1 - v0)

            if (
                _estimate_bytes(proj_w, proj_h, cache_format, dtype)
                > self._cache.max_bytes
            ):
                return _fallback()

            scene_sig, leaves = _build_scene_signature(nodes)
            if scene_sig is None:
                return _fallback()

            scene_key = (mode_tag, cache_format, dtype.name, scene_sig)
            key = (
                mode_tag,
                round(s_x, _SCALE_PRECISION),
                round(s_y, _SCALE_PRECISION),
                proj_w,
                proj_h,
                interp,
                cache_format,
                dtype.name,
                scene_sig,
                u0,
                v0,
            )
            entry = self._cache.get(
                key,
                leaves,
                interp=interp,
                layer_cache=active_lc,
            )
            if entry is None:
                self._register_leaves(leaves, active_lc)
                virtual_vp = _make_projected_viewport(
                    viewport, u0, v0, proj_w, proj_h, s_x, s_y
                )
                if clip_canvas:
                    composed = self._renderer.render_canvas(
                        nodes,
                        virtual_vp,
                        format=cache_format,
                        interp=interp,
                        cache=active_lc,
                        clear=True,
                    )
                    assert composed is not None
                else:
                    composed = self._renderer.render_scene(
                        nodes,
                        virtual_vp,
                        format=cache_format,
                        interp=interp,
                        cache=active_lc,
                        clear=True,
                    )
                entry = self._cache.store(
                    key,
                    composed,
                    surface=virtual_vp,
                    scene_key=scene_key,
                    view_matrix=virtual_vp.view_matrix,
                    origin=(u0, v0),
                )

            prepared = self._prepare_output(viewport, view_region, format, dst)
            if prepared is None:
                return None
            output, output_region = prepared
            return self._blit_projected_entry(
                entry,
                viewport,
                output,
                output_region,
                clip_canvas=clip_canvas,
                clear=clear,
            )

    def render_canvas(
        self,
        container: Sequence[BaseLayer] | Container,
        viewport: Viewport,
        view_region: Region | None = None,
        format: ImageFormat = ImageFormat.RGBA,
        interp: InterpMode = InterpMode.LANCZOS,
        cache: AbstractLayerCache | None = None,
        *,
        dst: Image | None = None,
        clear: bool = True,
        reproject: bool = False,
    ) -> Image | None:
        """Render the scene clipped to Canvas bounds using ContainerCache (optional delta reprojection)."""
        if not isinstance(self._renderer, ViewportRender):
            raise TypeError(
                "render_canvas requires CacheRender wrapping a ViewportRender."
            )
        return self._render_projected_viewport(
            container,
            viewport,
            view_region,
            format,
            interp,
            cache,
            clip_canvas=True,
            dst=dst,
            clear=clear,
            reproject=reproject,
        )

    def _resolve_scene_entry(
        self,
        container: Sequence[BaseLayer] | Container,
        surface: SurfaceProtocol,
        format: ImageFormat,
        interp: InterpMode,
        active_lc: AbstractLayerCache,
    ) -> _CacheEntry | None:
        surf_region = self._surface_region(surface)
        surf_grid = surf_region.to_int()
        dtype = np.dtype(surface.dtype)
        if (
            _estimate_bytes(surf_grid.width, surf_grid.height, format, dtype)
            > self._cache.max_bytes
        ):
            return None

        nodes = _normalize_nodes(container)
        scene_sig, leaves = _build_scene_signature(nodes)
        if scene_sig is None:
            return None

        view_key: tuple[Any, ...]
        if isinstance(self._renderer, ViewportRender) and hasattr(surface, "view_matrix"):
            vp: Any = surface
            m = np.ascontiguousarray(vp.view_matrix, dtype=np.float64)
            view_key = (m.tobytes(),)
        else:
            view_key = ()

        key = (
            "scene",
            surf_grid.x.start,
            surf_grid.y.start,
            surf_grid.width,
            surf_grid.height,
            surface.bg_color,
            interp,
            format,
            dtype.name,
            view_key,
            scene_sig,
        )
        entry = self._cache.get(
            key,
            leaves,
            interp=interp,
            layer_cache=active_lc,
        )
        if entry is None:
            self._register_leaves(leaves, active_lc)
            composed = self._renderer.render_scene(
                nodes,
                surface,
                format=format,
                interp=interp,
                cache=active_lc,
                clear=True,
            )
            entry = self._cache.store(key, composed, surface=surface)
        return entry

    def render_scene(
        self,
        container: Sequence[BaseLayer] | Container,
        surface: SurfaceProtocol,
        format: ImageFormat = ImageFormat.RGBA,
        interp: InterpMode = InterpMode.LANCZOS,
        cache: AbstractLayerCache | None = None,
        *,
        dst: Image | None = None,
        clear: bool = True,
        reproject: bool = False,
    ) -> Image:
        if isinstance(self._renderer, ViewportRender) and isinstance(surface, Viewport):
            result = self._render_projected_viewport(
                container,
                surface,
                None,
                format,
                interp,
                cache,
                clip_canvas=False,
                dst=dst,
                clear=clear,
                reproject=reproject,
            )
            assert result is not None
            return result
        active_lc = self._active_layer_cache(cache)
        nodes = _normalize_nodes(container)
        with freeze_geometry(nodes):
            entry = self._resolve_scene_entry(
                nodes, surface, format, interp, active_lc
            )
            if entry is None:
                return self._renderer.render_scene(
                    container,
                    surface,
                    format=format,
                    interp=interp,
                    cache=active_lc,
                    dst=dst,
                    clear=clear,
                )
            if dst is not None:
                expected_size = self._surface_region(surface).to_int().size
                if dst.size != expected_size:
                    raise ValueError(
                        f"Expected dst size {expected_size}, got {dst.size}."
                    )
                if clear:
                    np.copyto(dst[...], entry.image[...])
                else:
                    blend_normal(dst, harmonize_rendered_image(entry.image, dst))
                return dst
            return entry.image.crop()

    def render_roi(
        self,
        container: Sequence[BaseLayer] | Container,
        surface: SurfaceProtocol,
        roi: Region,
        format: ImageFormat = ImageFormat.RGBA,
        interp: InterpMode = InterpMode.LANCZOS,
        cache: AbstractLayerCache | None = None,
        *,
        dst: Image | None = None,
        clear: bool = True,
        reproject: bool = False,
    ) -> Image:
        if isinstance(self._renderer, ViewportRender) and isinstance(surface, Viewport):
            result = self._render_projected_viewport(
                container,
                surface,
                roi,
                format,
                interp,
                cache,
                clip_canvas=False,
                dst=dst,
                clear=clear,
                reproject=reproject,
            )
            assert result is not None
            return result
        active_lc = self._active_layer_cache(cache)
        nodes = _normalize_nodes(container)
        with freeze_geometry(nodes):
            entry = self._resolve_scene_entry(
                nodes, surface, format, interp, active_lc
            )
            if entry is None:
                return self._renderer.render_roi(
                    container,
                    surface,
                    roi,
                    format=format,
                    interp=interp,
                    cache=active_lc,
                    dst=dst,
                    clear=clear,
                )
            surf_region = self._surface_region(surface)
            surf_grid = surf_region.to_int()
            roi_grid = roi.to_int()
            src_local = surf_grid.overlap_with(roi_grid)
            if dst is not None:
                target_dst = self._renderer._resolve_patch_target(
                    dst, surf_region, roi
                )
                if clear:
                    np.copyto(target_dst[...], entry.image[src_local])
                else:
                    src_view = harmonize_rendered_image(
                        entry.image.view(src_local), target_dst
                    )
                    blend_normal(target_dst, src_view)
                return target_dst
            return entry.image.crop(src_local)

    def render_patch(
        self,
        container: Sequence[BaseLayer] | Container,
        surface: SurfaceProtocol,
        view_region: Region,
        format: ImageFormat = ImageFormat.RGBA,
        interp: InterpMode = InterpMode.LANCZOS,
        cache: AbstractLayerCache | None = None,
        *,
        dst: Image | None = None,
        clear: bool = True,
        reproject: bool = False,
    ) -> Image | None:
        roi = clip_region(view_region, self._surface_region(surface))
        if roi is None:
            return None
        return self.render_roi(
            container,
            surface,
            roi,
            format=format,
            interp=interp,
            cache=cache,
            dst=dst,
            clear=clear,
            reproject=reproject,
        )

    def close(self) -> None:
        """Release internal renderer scratch buffers and owned ContainerCache."""
        self._reproject_scratch.close()
        if self._owns_cache:
            self._cache.close()
        self._renderer.close()
        super().close()

    def __enter__(self) -> CacheRender[FrameT]:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
