"""Tiled viewport renderer with LRU cache for high-FPS zoomed panning."""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from anicrop.blend import blend_normal, harmonize_rendered_image
from anicrop.color import opaque_alpha_for_dtype
from anicrop.container import BaseLayer, Container, GroupLayer, freeze_geometry
from anicrop.enums import ImageFormat, InterpMode
from anicrop.frame import clip_to_discrete_grid
from anicrop.image import Image
from anicrop.render import ViewportRender
from anicrop.spatial import Region, rect_to_region
from anicrop.transform import calculate_region_rect, mat_global, mat_inverse
from anicrop.viewport import Viewport

_SCALE_PRECISION = 6
_TileKey = tuple[int, int, float, float, InterpMode, ImageFormat, str]


@dataclass(slots=True)
class _TileEntry:
    """Cached tile image with precomputed opacity flags and byte footprint."""

    image: Image
    empty: bool
    opaque: bool
    nbytes: int


def _max_scene_padding(
    nodes: Sequence[BaseLayer] | Container,
    m_view: np.ndarray,
) -> int:
    """Return the maximum spatial effect padding (screen px) across visible nodes."""
    max_pad = 0
    for node in nodes:
        if not node.is_renderable:
            continue
        if node.effects:
            m_total = m_view @ mat_global(node)
            pad_t, pad_r, pad_b, pad_l = node.effects.get_padding(m_total)
            node_pad = max(pad_t, pad_r, pad_b, pad_l, 0)
            if node_pad > max_pad:
                max_pad = node_pad
        if isinstance(node, GroupLayer):
            child_pad = _max_scene_padding(node, m_view)
            if child_pad > max_pad:
                max_pad = child_pad
    return max_pad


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


def _make_tile_viewport(
    viewport: Viewport,
    u0: float,
    v0: float,
    tile_w: int,
    tile_h: int,
    s_x: float,
    s_y: float,
) -> Viewport:
    """Build a virtual Viewport mapping Canvas (cx, cy) to (s_x*cx - u0, s_y*cy - v0)."""
    cw, ch = viewport.canvas_size
    tile_vp = Viewport(
        (tile_w, tile_h),
        fit_scale=1.0,
        canvas=viewport._canvas,
        bg_color=(0, 0, 0, 0),
    )
    tile_vp.scale = (s_x, s_y)
    rx = (u0 + tile_w * 0.5) / s_x - cw * 0.5
    ry = (v0 + tile_h * 0.5) / s_y - ch * 0.5
    tile_vp.region = Region.from_rect(rx, ry, tile_w, tile_h)
    return tile_vp


class TiledViewportRender:
    """Scene-level tiled viewport renderer with LRU cache for pan-invariant caching."""

    def __init__(
        self,
        tile_size: int = 256,
        max_bytes: int = 64 * 1024 * 1024,
    ) -> None:
        if tile_size <= 0:
            raise ValueError(f"tile_size must be positive, got {tile_size}.")
        if max_bytes <= 0:
            raise ValueError(f"max_bytes must be positive, got {max_bytes}.")

        self._tile_size = int(tile_size)
        self._max_bytes = int(max_bytes)
        self._renderer = ViewportRender()
        self._lock = threading.RLock()
        self._tiles: OrderedDict[_TileKey, _TileEntry] = OrderedDict()
        self._current_bytes: int = 0
        self._dirty_all: bool = False
        self._dirty_regions: list[Region] = []
        self._hits: int = 0
        self._misses: int = 0

    @property
    def tile_size(self) -> int:
        """Tile edge length in screen pixels."""
        return self._tile_size

    @property
    def max_bytes(self) -> int:
        """Maximum byte budget retained by the LRU tile cache."""
        return self._max_bytes

    @property
    def tile_count(self) -> int:
        """Current number of cached tiles."""
        with self._lock:
            self._flush_invalidations()
            return len(self._tiles)

    @property
    def bytes_used(self) -> int:
        """Total pixel bytes currently held by cached tiles."""
        with self._lock:
            self._flush_invalidations()
            return self._current_bytes

    @property
    def hits(self) -> int:
        """Cumulative count of tile cache hits."""
        with self._lock:
            return self._hits

    @property
    def misses(self) -> int:
        """Cumulative count of tile cache misses."""
        with self._lock:
            return self._misses

    def _flush_invalidations(self) -> None:
        """Apply deferred invalidations before reading tiles (caller must hold _lock)."""
        if self._dirty_all:
            for entry in self._tiles.values():
                entry.image.close()
            self._tiles.clear()
            self._current_bytes = 0
            self._dirty_all = False
            self._dirty_regions.clear()
            return

        if not self._dirty_regions:
            return

        t = self._tile_size
        bounds = [
            (
                float(r.x.start),
                float(r.x.end),
                float(r.y.start),
                float(r.y.end),
            )
            for r in self._dirty_regions
        ]
        to_evict: list[_TileKey] = []
        for key in self._tiles:
            tx, ty, s_x, s_y, _, _, _ = key
            tile_x0 = tx * t
            tile_x1 = tile_x0 + t
            tile_y0 = ty * t
            tile_y1 = tile_y0 + t
            for cx0, cx1, cy0, cy1 in bounds:
                if (
                    tile_x1 > cx0 * s_x
                    and tile_x0 < cx1 * s_x
                    and tile_y1 > cy0 * s_y
                    and tile_y0 < cy1 * s_y
                ):
                    to_evict.append(key)
                    break

        for key in to_evict:
            self._evict_key(key)
        self._dirty_regions.clear()

    def _evict_key(self, key: _TileKey) -> None:
        entry = self._tiles.pop(key, None)
        if entry is not None:
            self._current_bytes -= entry.nbytes
            entry.image.close()

    def _store_tile(self, key: _TileKey, entry: _TileEntry) -> None:
        if key in self._tiles:
            self._evict_key(key)
        self._tiles[key] = entry
        self._current_bytes += entry.nbytes
        while self._current_bytes > self._max_bytes and len(self._tiles) > 1:
            oldest_key = next(iter(self._tiles))
            self._evict_key(oldest_key)

    @staticmethod
    def _make_tile_entry(tile_img: Image) -> _TileEntry:
        arr = tile_img[...]
        alpha = arr[..., -1]
        is_empty = not bool(np.any(alpha))
        if is_empty:
            is_opaque = False
        else:
            opaque_val = opaque_alpha_for_dtype(tile_img.dtype)
            is_opaque = bool(np.all(alpha >= opaque_val))
        return _TileEntry(
            image=tile_img,
            empty=is_empty,
            opaque=is_opaque,
            nbytes=int(arr.nbytes),
        )

    def _render_tile(
        self,
        nodes: Sequence[BaseLayer] | Container,
        viewport: Viewport,
        tx: int,
        ty: int,
        s_x: float,
        s_y: float,
        tile_format: ImageFormat,
        interp: InterpMode,
        pad: int,
    ) -> _TileEntry:
        t = self._tile_size
        u0 = tx * t
        v0 = ty * t

        if pad > 0:
            full_size = t + 2 * pad
            tile_vp = _make_tile_viewport(
                viewport, u0 - pad, v0 - pad, full_size, full_size, s_x, s_y
            )
            expanded = self._renderer.render_canvas(
                nodes, tile_vp, format=tile_format, interp=interp, clear=True
            )
            assert expanded is not None
            tile_img = expanded.crop(Region.from_rect(pad, pad, t, t))
            expanded.close()
        else:
            tile_vp = _make_tile_viewport(viewport, u0, v0, t, t, s_x, s_y)
            rendered = self._renderer.render_canvas(
                nodes, tile_vp, format=tile_format, interp=interp, clear=True
            )
            assert rendered is not None
            tile_img = rendered

        return self._make_tile_entry(tile_img)

    def _render_tile_batch(
        self,
        nodes: Sequence[BaseLayer] | Container,
        viewport: Viewport,
        missing: list[tuple[int, int, _TileKey]],
        s_x: float,
        s_y: float,
        tile_format: ImageFormat,
        interp: InterpMode,
        pad: int,
    ) -> dict[_TileKey, _TileEntry]:
        """Render contiguous missing tiles in a single pass and slice them into T×T tiles."""
        t = self._tile_size
        min_tx = min(tx for tx, _, _ in missing)
        max_tx = max(tx for tx, _, _ in missing)
        min_ty = min(ty for _, ty, _ in missing)
        max_ty = max(ty for _, ty, _ in missing)
        span_tiles = (max_tx - min_tx + 1) * (max_ty - min_ty + 1)

        if len(missing) < 2 or span_tiles > len(missing) * 2:
            return {
                key: self._render_tile(
                    nodes, viewport, tx, ty, s_x, s_y, tile_format, interp, pad
                )
                for tx, ty, key in missing
            }

        batch_w = (max_tx - min_tx + 1) * t + 2 * pad
        batch_h = (max_ty - min_ty + 1) * t + 2 * pad
        u0 = min_tx * t - pad
        v0 = min_ty * t - pad
        batch_vp = _make_tile_viewport(
            viewport, u0, v0, batch_w, batch_h, s_x, s_y
        )
        batch_img = self._renderer.render_canvas(
            nodes, batch_vp, format=tile_format, interp=interp, clear=True
        )
        assert batch_img is not None

        entries: dict[_TileKey, _TileEntry] = {}
        try:
            for tx, ty, key in missing:
                rx = (tx - min_tx) * t + pad
                ry = (ty - min_ty) * t + pad
                tile_img = batch_img.crop(Region.from_rect(rx, ry, t, t))
                entries[key] = self._make_tile_entry(tile_img)
        finally:
            batch_img.close()
        return entries

    def _prepare_output(
        self,
        viewport: Viewport,
        view_region: Region | None,
        format: ImageFormat,
        dst: Image | None,
        clear: bool,
    ) -> tuple[Image, Region] | None:
        surf_region = Region.from_size(*viewport.size)

        if view_region is None:
            output_region = surf_region
            if dst is not None:
                expected_size = surf_region.to_int().size.to_int()
                if dst.size != expected_size:
                    raise ValueError(
                        f"Expected dst size {expected_size}, got {dst.size}."
                    )
                output = dst
                if clear:
                    output.fill(viewport.bg_color)
            else:
                output = Image.new(
                    surf_region.to_int().size,
                    format,
                    color=viewport.bg_color,
                    dtype=viewport.dtype,
                )
            return output, output_region

        if not surf_region.overlaps(view_region):
            return None
        output_region = clip_to_discrete_grid(
            surf_region & view_region, surf_region
        )
        if output_region is None:
            return None

        if dst is not None:
            output = self._renderer._resolve_patch_target(
                dst, surf_region, output_region
            )
            if clear:
                output.fill(viewport.bg_color)
        else:
            output = Image.new(
                output_region.to_int().size,
                format,
                color=viewport.bg_color,
                dtype=viewport.dtype,
            )
        return output, output_region

    def render_canvas(
        self,
        container: Sequence[BaseLayer] | Container,
        viewport: Viewport,
        view_region: Region | None = None,
        format: ImageFormat = ImageFormat.RGBA,
        interp: InterpMode = InterpMode.LANCZOS,
        *,
        dst: Image | None = None,
        clear: bool = True,
    ) -> Image | None:
        """Render the scene clipped to the Canvas bounds using cached screen-scale tiles."""
        m_view = viewport.view_matrix
        if not _is_axis_aligned_scale_translation(m_view):
            return self._renderer.render_canvas(
                container,
                viewport,
                view_region=view_region,
                format=format,
                interp=interp,
                dst=dst,
                clear=clear,
            )

        prepared = self._prepare_output(viewport, view_region, format, dst, clear)
        if prepared is None:
            return None
        output, output_region = prepared

        canvas_rect = viewport.canvas_screen_region
        if not output_region.overlaps(canvas_rect):
            return output
        canvas_clip = clip_to_discrete_grid(
            output_region & canvas_rect, output_region
        )
        if canvas_clip is None:
            return output

        s_x = float(m_view[0, 0])
        s_y = float(m_view[1, 1])
        ox_int = int(round(float(m_view[0, 2])))
        oy_int = int(round(float(m_view[1, 2])))
        s_x_key = round(s_x, _SCALE_PRECISION)
        s_y_key = round(s_y, _SCALE_PRECISION)

        t = self._tile_size
        canvas_clip_grid = canvas_clip.to_int()
        output_grid = output_region.to_int()

        u_min = int(canvas_clip_grid.x.start) - ox_int
        u_max = int(canvas_clip_grid.x.end) - ox_int
        v_min = int(canvas_clip_grid.y.start) - oy_int
        v_max = int(canvas_clip_grid.y.end) - oy_int

        tx_min = math.floor(u_min / t)
        tx_max = math.floor((u_max - 1) / t)
        ty_min = math.floor(v_min / t)
        ty_max = math.floor((v_max - 1) / t)

        tile_format = format.with_alpha
        dtype_name = np.dtype(viewport.dtype).name
        nodes: Sequence[BaseLayer] | Container = (
            (container,) if isinstance(container, GroupLayer) else container
        )

        with freeze_geometry(nodes):
            visible_tiles: list[tuple[Region, Region, _TileKey]] = []
            resolved: dict[_TileKey, _TileEntry] = {}
            missing: list[tuple[int, int, _TileKey]] = []

            with self._lock:
                self._flush_invalidations()
                for ty in range(ty_min, ty_max + 1):
                    for tx in range(tx_min, tx_max + 1):
                        tile_screen = Region.from_rect(
                            ox_int + tx * t, oy_int + ty * t, t, t
                        )
                        if not tile_screen.overlaps(canvas_clip_grid):
                            continue
                        vis = tile_screen & canvas_clip_grid
                        tile_local = tile_screen.overlap_with(vis)
                        out_local = output_grid.overlap_with(vis)

                        key: _TileKey = (
                            tx,
                            ty,
                            s_x_key,
                            s_y_key,
                            interp,
                            tile_format,
                            dtype_name,
                        )
                        visible_tiles.append((tile_local, out_local, key))
                        entry = self._tiles.get(key)
                        if entry is not None:
                            self._tiles.move_to_end(key)
                            self._hits += 1
                            resolved[key] = entry
                        else:
                            missing.append((tx, ty, key))

            new_entries: dict[_TileKey, _TileEntry] = {}
            if missing:
                pad = _max_scene_padding(nodes, m_view)
                new_entries = self._render_tile_batch(
                    nodes,
                    viewport,
                    missing,
                    s_x,
                    s_y,
                    tile_format,
                    interp,
                    pad,
                )
                resolved.update(new_entries)

            for tile_local, out_local, key in visible_tiles:
                entry = resolved[key]
                if entry.empty:
                    continue
                if (
                    entry.opaque
                    and entry.image.format == output.format
                    and entry.image.dtype == output.dtype
                ):
                    np.copyto(output[out_local], entry.image[tile_local])
                else:
                    tile_view = harmonize_rendered_image(
                        entry.image.view(tile_local), output
                    )
                    blend_normal(output.view(out_local), tile_view)

            if new_entries:
                with self._lock:
                    for key, entry in new_entries.items():
                        self._store_tile(key, entry)
                        self._misses += 1

        return output

    def invalidate(self, canvas_region: Region | None = None) -> None:
        """Lazily mark all tiles or tiles overlapping canvas_region as dirty."""
        with self._lock:
            if not self._tiles or self._dirty_all:
                return
            if canvas_region is None:
                self._dirty_all = True
                self._dirty_regions.clear()
                return
            self._dirty_regions.append(canvas_region)

    def invalidate_screen(
        self, screen_region: Region, viewport: Viewport
    ) -> None:
        """Lazily mark tiles overlapping screen_region in Viewport coordinates as dirty."""
        with self._lock:
            if not self._tiles or self._dirty_all:
                return
            inv_view = mat_inverse(viewport.view_matrix)
            canvas_region = rect_to_region(
                calculate_region_rect(inv_view, screen_region)
            )
            self._dirty_regions.append(canvas_region)

    def clear(self) -> None:
        """Immediately release all cached tiles while keeping the renderer reusable."""
        with self._lock:
            for entry in self._tiles.values():
                entry.image.close()
            self._tiles.clear()
            self._current_bytes = 0
            self._dirty_all = False
            self._dirty_regions.clear()

    def close(self) -> None:
        """Release all cached tile buffers and internal renderer scratch memory."""
        self.clear()
        self._renderer.close()

    def __enter__(self) -> TiledViewportRender:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
