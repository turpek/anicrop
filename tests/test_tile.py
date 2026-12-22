from __future__ import annotations

import numpy as np
import pytest

from anicrop import (
    Canvas,
    GroupLayer,
    Image,
    ImageFormat,
    Layer,
    Region,
    TiledViewportRender,
    Viewport,
    ViewportRender,
)
from anicrop.enums import InterpMode
from anicrop.filter import BlurFilter


def make_checker(w: int, h: int, cell: int = 16) -> Image:
    """Create a deterministic RGBA checkerboard image."""
    ys, xs = np.indices((h, w))
    parity = ((ys // cell) + (xs // cell)) & 1
    data = np.empty((h, w, 4), dtype=np.uint8)
    data[parity == 0] = (200, 60, 40, 255)
    data[parity == 1] = (40, 120, 210, 255)
    return Image(data, ImageFormat.RGBA)


def make_solid_layer(
    w: int,
    h: int,
    color: tuple[int, int, int, int],
    x: float = 0.0,
    y: float = 0.0,
) -> Layer:
    """Create a solid RGBA Layer positioned at (x, y)."""
    layer = Layer(Image.new((w, h), ImageFormat.RGBA, color=color))
    layer.region = Region.from_rect(x, y, w, h)
    return layer


@pytest.mark.parametrize(
    ("tile_size", "max_bytes"),
    [
        pytest.param(0, 1024, id="zero_tile_size"),
        pytest.param(-64, 1024, id="negative_tile_size"),
        pytest.param(64, 0, id="zero_max_bytes"),
        pytest.param(64, -1, id="negative_max_bytes"),
    ],
)
def test_tiled_viewport_render_rejects_invalid_constructor_args(
    tile_size: int, max_bytes: int
):
    """Ensure TiledViewportRender validates positive tile_size and max_bytes."""
    with pytest.raises(ValueError):
        TiledViewportRender(tile_size=tile_size, max_bytes=max_bytes)


@pytest.mark.parametrize(
    ("zoom", "interp"),
    [
        pytest.param(0.5, InterpMode.NEAREST, id="zoom_out_nearest"),
        pytest.param(1.0, InterpMode.NEAREST, id="zoom_1x_nearest"),
        pytest.param(2.0, InterpMode.LINEAR, id="zoom_in_linear"),
    ],
)
def test_tiled_render_canvas_matches_viewport_render_canvas(
    zoom: float, interp: InterpMode
):
    """Ensure tiled output matches ViewportRender.render_canvas including canvas clipping and transparency."""
    canvas = Canvas.from_size(300, 200)
    vp = Viewport((240, 180), canvas=canvas, bg_color=(42, 42, 42, 255))
    vp.zoom = zoom
    vp.layout.pin((150, 100))

    bg = Layer(make_checker(300, 200, cell=20))
    bg.transform.translate(80, 0)
    overlay = make_solid_layer(100, 100, (0, 220, 80, 140), x=100, y=50)
    group = GroupLayer()
    group.append(make_solid_layer(40, 40, (255, 255, 0, 255), x=120, y=70))
    scene = [bg, overlay, group]

    direct = ViewportRender().render_canvas(scene, vp, interp=interp)
    with TiledViewportRender(tile_size=64) as tiled:
        out = tiled.render_canvas(scene, vp, interp=interp)

    assert direct is not None
    assert out is not None
    assert out.size == direct.size
    np.testing.assert_array_equal(out[...], direct[...])


def test_tiled_render_pan_hits_cache_and_zero_misses_on_return():
    """Ensure panning across a zoomed canvas reuses cached tiles and produces zero misses when panning back."""
    canvas = Canvas.from_size(600, 400)
    vp = Viewport((200, 150), canvas=canvas, bg_color=(30, 30, 30, 255))
    vp.zoom = 2.0
    vp.layout.pin((200, 150))

    scene = [Layer(make_checker(600, 400, cell=32))]

    with TiledViewportRender(tile_size=64, max_bytes=32 * 1024 * 1024) as tiled:
        # Cold render at initial pan
        _ = tiled.render_canvas(scene, vp, interp=InterpMode.LINEAR)
        misses_after_cold = tiled.misses
        assert misses_after_cold > 0

        # Small pan inside the same tile ring: majority hits
        vp.layout.pin((205, 150))
        _ = tiled.render_canvas(scene, vp, interp=InterpMode.LINEAR)
        hits_after_pan1 = tiled.hits
        assert hits_after_pan1 > 0

        # Pan right to load new tiles, then pan back to initial position
        vp.layout.pin((260, 150))
        _ = tiled.render_canvas(scene, vp, interp=InterpMode.LINEAR)
        misses_before_return = tiled.misses

        vp.layout.pin((200, 150))
        _ = tiled.render_canvas(scene, vp, interp=InterpMode.LINEAR)
        assert tiled.misses == misses_before_return
        assert tiled.hits > hits_after_pan1


def test_tiled_render_preserves_stage1_backdrop_with_dst_clear_false_and_dirty_rect():
    """Ensure clear=False composites semi-transparent and opaque tiles over a pre-filled dst without leaking outside Canvas."""
    canvas = Canvas.from_size(120, 100)
    vp = Viewport((200, 160), canvas=canvas, bg_color=(40, 40, 40, 255))
    vp.layout.pin((60, 50))

    # Shifted layer leaves left half of Canvas uncovered and overflows right edge
    layer = make_solid_layer(120, 100, (255, 0, 0, 128), x=60, y=0)
    opaque_box = make_solid_layer(30, 30, (0, 255, 0, 255), x=70, y=35)

    scene_buf = Image.new((200, 160), ImageFormat.RGBA, color=(40, 40, 40, 255))
    scene_buf.view(vp.canvas_screen_region).fill((200, 200, 200, 255))

    with TiledViewportRender(tile_size=64) as tiled:
        out = tiled.render_canvas(
            [layer, opaque_box],
            vp,
            interp=InterpMode.NEAREST,
            dst=scene_buf,
            clear=False,
        )

    assert out is scene_buf
    # Canvas sits at x=40..160, y=30..130 on screen
    # Left half of Canvas (x=60, y=80) keeps Stage 1 backdrop (200)
    np.testing.assert_array_equal(scene_buf[80, 60], [200, 200, 200, 255])
    # Semi-transparent red over 200 gray (x=145, y=80) -> blended red+gray
    assert int(scene_buf[80, 145, 0]) > 220
    assert int(scene_buf[80, 145, 1]) < 120
    # Opaque green box (x=120, y=80) -> pure green
    np.testing.assert_array_equal(scene_buf[80, 120], [0, 255, 0, 255])
    # Pasteboard outside Canvas (x=180, y=80) -> stays gray (40)
    np.testing.assert_array_equal(scene_buf[80, 180], [40, 40, 40, 255])


def test_tiled_render_spatial_blur_effect_has_no_seam_across_tile_boundary():
    """Ensure BlurFilter crossing a tile boundary matches uncached ViewportRender.render_canvas without seams."""
    canvas = Canvas.from_size(200, 120)
    vp = Viewport((200, 120), canvas=canvas, bg_color=(20, 20, 20, 255))
    vp.layout.pin((100, 60))

    # Red square straddling x=64 tile boundary with BlurFilter(radius=6)
    layer = make_solid_layer(40, 40, (255, 0, 0, 255), x=44, y=40)
    layer.effects.add(BlurFilter(radius=6.0))

    direct = ViewportRender().render_canvas([layer], vp, interp=InterpMode.NEAREST)
    with TiledViewportRender(tile_size=64) as tiled:
        out = tiled.render_canvas([layer], vp, interp=InterpMode.NEAREST)

    assert direct is not None
    assert out is not None
    np.testing.assert_allclose(out[...], direct[...], atol=1)


def test_tiled_render_surgical_invalidate_evicts_only_affected_tiles():
    """Ensure invalidate(canvas_region) evicts only overlapping tiles and preserves unrelated cached tiles."""
    canvas = Canvas.from_size(256, 256)
    vp = Viewport((256, 256), canvas=canvas, bg_color=(0, 0, 0, 255))
    vp.layout.pin((128, 128))

    layer = make_solid_layer(256, 256, (100, 100, 100, 255))

    with TiledViewportRender(tile_size=128) as tiled:
        _ = tiled.render_canvas([layer], vp, interp=InterpMode.NEAREST)
        assert tiled.tile_count == 4

        # Invalidate only top-left quadrant (0..50, 0..50) -> evicts 1 of 4 tiles
        tiled.invalidate(Region.from_rect(10, 10, 40, 40))
        assert tiled.tile_count == 3

        # Re-render hits 3 cached tiles and misses only 1
        hits_before = tiled.hits
        misses_before = tiled.misses
        _ = tiled.render_canvas([layer], vp, interp=InterpMode.NEAREST)
        assert tiled.hits - hits_before == 3
        assert tiled.misses - misses_before == 1

        # invalidate_screen works symmetrically
        tiled.invalidate_screen(Region.from_rect(200, 200, 20, 20), vp)
        assert tiled.tile_count == 3


def test_tiled_render_lru_evicts_when_exceeding_max_bytes():
    """Ensure LRU cache enforces max_bytes budget by evicting oldest tiles."""
    canvas = Canvas.from_size(256, 256)
    vp = Viewport((256, 256), canvas=canvas)
    vp.layout.pin((128, 128))
    scene = [make_solid_layer(256, 256, (10, 20, 30, 255))]

    # Each 64x64 RGBA uint8 tile is 16_384 bytes; allow at most 3 tiles
    tile_bytes = 64 * 64 * 4
    with TiledViewportRender(tile_size=64, max_bytes=tile_bytes * 3) as tiled:
        _ = tiled.render_canvas(scene, vp, interp=InterpMode.NEAREST)
        assert tiled.tile_count <= 3
        assert tiled.bytes_used <= tile_bytes * 3


def test_tiled_render_separates_interp_modes_and_supports_dirty_rect_patch():
    """Ensure different InterpModes use distinct cache keys and view_region renders a clipped patch."""
    canvas = Canvas.from_size(128, 128)
    vp = Viewport((128, 128), canvas=canvas, bg_color=(15, 15, 15, 255))
    vp.layout.pin((64, 64))
    scene = [Layer(make_checker(128, 128, cell=8))]

    with TiledViewportRender(tile_size=64) as tiled:
        patch_lin = tiled.render_canvas(
            scene,
            vp,
            view_region=Region.from_rect(10, 10, 50, 40),
            interp=InterpMode.LINEAR,
        )
        misses_after_lin = tiled.misses
        patch_lan = tiled.render_canvas(
            scene,
            vp,
            view_region=Region.from_rect(10, 10, 50, 40),
            interp=InterpMode.LANCZOS,
        )
        offscreen = tiled.render_canvas(
            scene, vp, view_region=Region.from_rect(500, 500, 20, 20)
        )

    assert patch_lin is not None
    assert patch_lan is not None
    assert patch_lin.size == (50, 40)
    assert patch_lan.size == (50, 40)
    assert tiled.misses > misses_after_lin
    assert offscreen is None


def test_tiled_render_lazy_invalidation_defers_eviction_and_noop_when_empty():
    """Ensure invalidate is a no-op when no tiles exist and defers eviction until tiles are actually used."""
    canvas = Canvas.from_size(256, 256)
    vp = Viewport((256, 256), canvas=canvas, bg_color=(0, 0, 0, 255))
    vp.layout.pin((128, 128))
    layer = make_solid_layer(256, 256, (100, 100, 100, 255))

    with TiledViewportRender(tile_size=128) as tiled:
        # No-op when empty (no dirty state accumulated)
        tiled.invalidate(Region.from_rect(10, 10, 20, 20))
        tiled.invalidate_screen(Region.from_rect(10, 10, 20, 20), vp)
        assert tiled._dirty_all is False
        assert tiled._dirty_regions == []

        # Populate 4 tiles, then mark 1 region dirty without evicting eagerly
        _ = tiled.render_canvas([layer], vp, interp=InterpMode.NEAREST)
        assert len(tiled._tiles) == 4
        tiled.invalidate(Region.from_rect(10, 10, 20, 20))
        assert len(tiled._tiles) == 4
        assert len(tiled._dirty_regions) == 1

        # Next render_canvas flushes once: 3 hits + 1 miss
        hits_before = tiled.hits
        misses_before = tiled.misses
        _ = tiled.render_canvas([layer], vp, interp=InterpMode.NEAREST)
        assert tiled.hits - hits_before == 3
        assert tiled.misses - misses_before == 1
        assert tiled._dirty_regions == []

        # Full invalidate sets _dirty_all lazily without iterating tiles until render
        tiled.invalidate()
        assert tiled._dirty_all is True
        assert len(tiled._tiles) == 4
        _ = tiled.render_canvas([layer], vp, interp=InterpMode.NEAREST)
        assert tiled._dirty_all is False
        assert tiled.tile_count == 4
