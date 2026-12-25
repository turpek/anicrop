from __future__ import annotations

import numpy as np
import pytest

from anicrop import (
    CacheRender,
    Canvas,
    CanvasRender,
    ContainerCache,
    GroupLayer,
    Image,
    ImageFormat,
    Layer,
    LayerCache,
    Region,
    Viewport,
    ViewportRender,
)
from anicrop.effect import Effect
from anicrop.enums import InterpMode
from anicrop.filter import BlurFilter


def make_img(
    width: int,
    height: int,
    color: tuple[int, int, int, int] = (255, 0, 0, 255),
    dtype: np.dtype = np.uint8,
    image_format: ImageFormat = ImageFormat.RGBA,
) -> Image:
    """Create a solid-color image helper for cache render tests."""
    channels = image_format.channels
    shape = (height, width) if channels == 1 else (height, width, channels)
    arr = np.empty(shape, dtype=dtype)
    arr[...] = color[0] if channels == 1 else color[:channels]
    return Image(arr, image_format)


def make_split_layer(width: int = 120, height: int = 90) -> Layer:
    """Create a layer split horizontally into red (left) and blue (right)."""
    data = np.zeros((height, width, 4), dtype=np.uint8)
    data[:, : width // 2] = [255, 0, 0, 255]
    data[:, width // 2:] = [0, 0, 255, 255]
    return Layer(Image(data, ImageFormat.RGBA))


class DynamicNoopEffect(Effect):
    """Dynamic (non-Cacheable) effect used to verify cache bypass."""

    def __init__(self) -> None:
        super().__init__(name="DynamicNoop")

    def get_padding(self, matrix: np.ndarray | None = None) -> tuple[int, int, int, int]:
        return (0, 0, 0, 0)

    def merge(self, other: Effect, matrix: np.ndarray) -> Effect | None:
        return None

    def apply(self, image: Image, matrix: np.ndarray) -> Image:
        return image


@pytest.mark.parametrize(
    ("zoom", "pan_offsets"),
    [
        pytest.param(1.0, [(0, 0), (-30, 0), (30, -20), (0, 25)], id="fit_pan"),
        pytest.param(2.0, [(0, 0), (-20, -15), (40, 10), (-45, 25)], id="zoom2x_pan"),
    ],
)
def test_cache_render_canvas_hits_across_pan_offsets(
    zoom: float,
    pan_offsets: list[tuple[float, float]],
):
    """Reuse composed Canvas buffer across pan offsets and match ViewportRender output."""
    canvas = Canvas.from_size(120, 90)
    vp = Viewport((120, 90), canvas=canvas, bg_color=(30, 30, 30, 255))
    vp.zoom = zoom
    bg = make_split_layer(120, 90)
    fg = Layer(make_img(40, 40, (0, 255, 0, 180)))
    fg.region = Region.from_rect(40, 25, 40, 40)
    nodes = [bg, fg]

    raw = ViewportRender()
    cached = CacheRender(raw)
    dst = Image.new((120, 90), ImageFormat.RGBA, dtype=np.uint8)

    vp.region = Region.from_rect(pan_offsets[0][0], pan_offsets[0][1], 120, 90)
    cached.render_canvas(nodes, vp, interp=InterpMode.NEAREST, dst=dst)
    assert cached.cache.misses == 1
    assert cached.cache.hits == 0

    for dx, dy in pan_offsets[1:]:
        vp.region = Region.from_rect(dx, dy, 120, 90)
        out = cached.render_canvas(nodes, vp, interp=InterpMode.NEAREST, dst=dst)
        ref = raw.render_canvas(nodes, vp, interp=InterpMode.NEAREST)
        assert out is not None
        assert ref is not None
        np.testing.assert_array_equal(out[...], ref[...])

    assert cached.cache.misses == 1
    assert cached.cache.hits == len(pan_offsets) - 1
    cached.close()


def test_cache_render_canvas_reuses_layer_cache_when_single_layer_moves():
    """Keep unchanged layers warm in LayerCache when another layer moves."""
    canvas = Canvas.from_size(120, 90)
    vp = Viewport((120, 90), canvas=canvas)
    bg = make_split_layer(120, 90)
    fg = Layer(make_img(40, 40, (0, 255, 0, 255)))
    fg.region = Region.from_rect(10, 10, 40, 40)

    lc = LayerCache()
    cc = ContainerCache(layer_cache=lc)
    cached = CacheRender(ViewportRender(), cache=cc)

    cached.render_canvas([bg, fg], vp, interp=InterpMode.NEAREST)
    bg_warp = lc.get_state(bg).baked_warp  # type: ignore[union-attr]
    assert bg_warp is not None
    assert cc.misses == 1

    fg.transform.translate(30, 0)
    out = cached.render_canvas([bg, fg], vp, interp=InterpMode.NEAREST)
    ref = ViewportRender().render_canvas([bg, fg], vp, interp=InterpMode.NEAREST)
    assert out is not None
    assert ref is not None
    assert cc.misses == 2
    assert lc.get_state(bg).baked_warp is bg_warp  # type: ignore[union-attr]
    np.testing.assert_array_equal(out[...], ref[...])
    cc.close()
    lc.close()


def test_cache_render_canvas_invalidates_on_effect_mutation():
    """Invalidate composed snapshot when a Cacheable effect parameter changes."""
    canvas = Canvas.from_size(100, 100)
    vp = Viewport((100, 100), canvas=canvas)
    layer = Layer(make_img(60, 60, (255, 120, 0, 255)))
    layer.region = Region.from_rect(20, 20, 60, 60)
    blur = BlurFilter(radius=1.0)
    layer.effects.add(blur)

    cached = CacheRender(ViewportRender())
    cached.render_canvas([layer], vp, interp=InterpMode.LINEAR)
    assert cached.cache.misses == 1

    cached.render_canvas([layer], vp, interp=InterpMode.LINEAR)
    assert cached.cache.hits == 1

    blur.radius_x = 5.0
    blur.radius_y = 5.0
    out = cached.render_canvas([layer], vp, interp=InterpMode.LINEAR)
    ref = ViewportRender().render_canvas([layer], vp, interp=InterpMode.LINEAR)
    assert out is not None
    assert ref is not None
    assert cached.cache.misses == 2
    np.testing.assert_array_equal(out[...], ref[...])
    cached.close()


def test_cache_render_canvas_bypasses_dynamic_effects():
    """Bypass ContainerCache cleanly when any visible effect is non-Cacheable."""
    canvas = Canvas.from_size(80, 80)
    vp = Viewport((80, 80), canvas=canvas)
    layer = Layer(make_img(40, 40, (0, 200, 255, 255)))
    layer.effects.add(DynamicNoopEffect())

    cached = CacheRender(ViewportRender())
    out = cached.render_canvas([layer], vp, interp=InterpMode.NEAREST)
    assert out is not None
    assert cached.cache.misses == 0
    assert cached.cache.hits == 0
    assert cached.cache.bytes_used == 0
    cached.close()


def test_cache_render_canvas_bypasses_when_exceeding_max_bytes():
    """Fall back to inner renderer when projected Canvas exceeds max_bytes."""
    canvas = Canvas.from_size(100, 100)
    vp = Viewport((100, 100), canvas=canvas)
    layer = Layer(make_img(100, 100, (10, 20, 30, 255)))

    cc = ContainerCache(max_bytes=100 * 100 * 4 - 1)
    cached = CacheRender(ViewportRender(), cache=cc)
    out = cached.render_canvas([layer], vp, interp=InterpMode.NEAREST)
    assert out is not None
    assert cc.misses == 0
    assert cc.bytes_used == 0
    cc.close()


def test_cache_render_scene_and_patch_share_composed_canvas_cache():
    """Serve render_patch and render_roi slices directly from cached CanvasRender scene."""
    canvas = Canvas.from_size(100, 100)
    layer = make_split_layer(100, 100)
    cached = CacheRender(CanvasRender())

    scene = cached.render_scene([layer], canvas, interp=InterpMode.NEAREST)
    patch = cached.render_patch(
        [layer], canvas, Region.from_rect(40, 10, 30, 20), interp=InterpMode.NEAREST
    )
    assert patch is not None
    assert cached.cache.misses == 1
    assert cached.cache.hits == 1
    np.testing.assert_array_equal(patch[...], scene[10:30, 40:70])
    cached.close()


def test_cache_render_canvas_tracks_group_opacity_changes():
    """Invalidate composed snapshot when a GroupLayer property changes."""
    canvas = Canvas.from_size(80, 80)
    vp = Viewport((80, 80), canvas=canvas, bg_color=(0, 0, 0, 255))
    group = GroupLayer()
    group.append(Layer(make_img(80, 80, (255, 0, 0, 255))))

    cached = CacheRender(ViewportRender())
    first = cached.render_canvas([group], vp, interp=InterpMode.NEAREST)
    assert first is not None
    assert cached.cache.misses == 1

    group.opacity = 0.5
    second = cached.render_canvas([group], vp, interp=InterpMode.NEAREST)
    assert second is not None
    assert cached.cache.misses == 2
    assert second[40, 40, 0] < first[40, 40, 0]
    cached.close()


def test_cache_render_rejects_render_canvas_on_canvas_render():
    """Raise TypeError when calling render_canvas on CacheRender wrapping CanvasRender."""
    vp = Viewport((64, 64))
    cached = CacheRender(CanvasRender())
    with pytest.raises(TypeError, match="ViewportRender"):
        cached.render_canvas([], vp)
    cached.close()


def test_container_cache_external_layer_cache_not_closed():
    """Keep externally supplied LayerCache usable after closing ContainerCache."""
    layer = Layer(make_img(32, 32))
    lc = LayerCache()
    lc.register(layer)
    cc = ContainerCache(layer_cache=lc)
    cc.close()
    assert lc.get_state(layer) is not None
    lc.close()


@pytest.mark.parametrize(
    "bad_bytes",
    [pytest.param(0, id="zero"), pytest.param(-64, id="negative")],
)
def test_container_cache_rejects_non_positive_max_bytes(bad_bytes: int):
    """Raise ValueError when ContainerCache max_bytes is not positive."""
    with pytest.raises(ValueError, match="max_bytes"):
        ContainerCache(max_bytes=bad_bytes)


@pytest.mark.parametrize(
    ("zoom", "interp"),
    [
        pytest.param(0.5, InterpMode.AREA, id="zoom_out_area"),
        pytest.param(2.0, InterpMode.LINEAR, id="zoom_in_linear"),
        pytest.param(1.5, InterpMode.NEAREST, id="zoom_in_nearest"),
    ],
)
def test_cache_render_canvas_reprojects_without_rebake_using_given_interp(
    zoom: float,
    interp: InterpMode,
):
    """Reproject cached Canvas buffer using the caller's interp without overwriting the cache."""
    canvas = Canvas.from_size(120, 90)
    vp = Viewport((120, 90), canvas=canvas, bg_color=(30, 30, 30, 255))
    bg = make_split_layer(120, 90)
    cached = CacheRender(ViewportRender())

    cached.render_canvas([bg], vp, interp=InterpMode.LANCZOS)
    orig_entry = cached.cache._entry
    assert cached.cache.misses == 1

    vp.zoom = zoom
    out = cached.render_canvas([bg], vp, interp=interp, reproject=True)
    assert out is not None
    assert cached.cache.misses == 1
    assert cached.cache.hits == 1
    assert cached.cache._entry is orig_entry
    np.testing.assert_array_equal(out[45, 45], [255, 0, 0, 255])
    np.testing.assert_array_equal(out[45, 75], [0, 0, 255, 255])
    cached.close()


def test_cache_render_reproject_respects_interp_parameter():
    """Produce different outputs when reprojecting with NEAREST versus LINEAR."""
    canvas = Canvas.from_size(40, 40)
    vp = Viewport((80, 80), canvas=canvas, bg_color=(0, 0, 0, 255))
    checker = np.zeros((40, 40, 4), dtype=np.uint8)
    checker[::2, ::2] = [255, 0, 0, 255]
    checker[1::2, 1::2] = [0, 0, 255, 255]
    checker[..., 3] = 255
    layer = Layer(Image(checker, ImageFormat.RGBA))

    cached = CacheRender(ViewportRender())
    cached.render_canvas([layer], vp, interp=InterpMode.NEAREST)

    vp.zoom = 1.7
    out_nearest = cached.render_canvas(
        [layer], vp, interp=InterpMode.NEAREST, reproject=True
    )
    out_linear = cached.render_canvas(
        [layer], vp, interp=InterpMode.LINEAR, reproject=True
    )
    assert out_nearest is not None
    assert out_linear is not None
    assert cached.cache.misses == 1
    assert cached.cache.hits == 2
    assert not np.array_equal(out_nearest[...], out_linear[...])
    cached.close()


def test_cache_render_reproject_settles_with_fresh_render():
    """Rebuild ContainerCache cleanly when reproject=False is called after zooming."""
    canvas = Canvas.from_size(100, 80)
    vp = Viewport((100, 80), canvas=canvas)
    layer = make_split_layer(100, 80)

    cached = CacheRender(ViewportRender())
    cached.render_canvas([layer], vp, interp=InterpMode.LANCZOS)
    orig_entry = cached.cache._entry

    vp.zoom = 2.0
    cached.render_canvas([layer], vp, interp=InterpMode.LINEAR, reproject=True)
    assert cached.cache._entry is orig_entry

    cached.render_canvas([layer], vp, interp=InterpMode.LANCZOS, reproject=False)
    assert cached.cache.misses == 2
    assert cached.cache._entry is not orig_entry
    cached.close()


def test_cache_render_reproject_invalidates_when_layer_changes():
    """Re-render instead of reprojecting when a layer changed since cache creation."""
    canvas = Canvas.from_size(100, 80)
    vp = Viewport((100, 80), canvas=canvas)
    layer = Layer(make_img(40, 40, (255, 0, 0, 255)))
    layer.region = Region.from_rect(10, 10, 40, 40)

    cached = CacheRender(ViewportRender())
    cached.render_canvas([layer], vp, interp=InterpMode.NEAREST)
    assert cached.cache.misses == 1

    layer.transform.translate(40, 0)
    vp.zoom = 1.5
    out = cached.render_canvas([layer], vp, interp=InterpMode.LINEAR, reproject=True)
    assert out is not None
    assert cached.cache.misses == 2
    cached.close()


def test_cache_render_scene_viewport_pans_and_preserves_overflow():
    """Keep overflowing pixels and hit cache during Viewport render_scene panning."""
    canvas = Canvas.from_size(100, 100)
    vp = Viewport((200, 200), canvas=canvas, bg_color=(40, 40, 40, 255))
    vp.layout.pin((50, 50))
    layer = Layer(make_img(100, 100, (255, 0, 0, 255)))
    layer.transform.translate(50, 0)

    raw = ViewportRender()
    cached = CacheRender(raw)

    first = cached.render_scene([layer], vp, interp=InterpMode.NEAREST)
    assert cached.cache.misses == 1
    np.testing.assert_array_equal(first[100, 165], [255, 0, 0, 255])

    vp.region = Region.from_rect(-20, 10, 200, 200)
    panned = cached.render_scene([layer], vp, interp=InterpMode.NEAREST)
    ref = raw.render_scene([layer], vp, interp=InterpMode.NEAREST)
    assert cached.cache.misses == 1
    assert cached.cache.hits == 1
    np.testing.assert_array_equal(panned[...], ref[...])
    cached.close()


def test_cache_render_scene_viewport_reprojects_and_isolates_from_canvas():
    """Reproject unclipped render_scene output without reusing Canvas-clipped cache."""
    canvas = Canvas.from_size(100, 100)
    vp = Viewport((200, 200), canvas=canvas, bg_color=(40, 40, 40, 255))
    vp.layout.pin((50, 50))
    layer = Layer(make_img(100, 100, (255, 0, 0, 255)))
    layer.transform.translate(50, 0)

    cached = CacheRender(ViewportRender())
    canvas_out = cached.render_canvas([layer], vp, interp=InterpMode.NEAREST)
    assert canvas_out is not None
    np.testing.assert_array_equal(canvas_out[100, 165], [40, 40, 40, 255])

    scene_out = cached.render_scene(
        [layer], vp, interp=InterpMode.NEAREST, reproject=True
    )
    assert cached.cache.misses == 2
    np.testing.assert_array_equal(scene_out[100, 165], [255, 0, 0, 255])

    vp.zoom = 1.5
    reprojected = cached.render_scene(
        [layer], vp, interp=InterpMode.LINEAR, reproject=True
    )
    assert cached.cache.misses == 2
    assert cached.cache.hits == 1
    assert reprojected.size == (200, 200)
    cached.close()


def test_cache_render_viewport_patch_and_roi_reuse_scene_cache():
    """Reuse pan-invariant Viewport scene cache across render_patch and render_roi calls."""
    canvas = Canvas.from_size(120, 90)
    vp = Viewport((120, 90), canvas=canvas, bg_color=(20, 20, 20, 255))
    layer = make_split_layer(120, 90)

    raw = ViewportRender()
    cached = CacheRender(raw)

    cached.render_scene([layer], vp, interp=InterpMode.NEAREST)
    vp.region = Region.from_rect(-15, 0, 120, 90)
    patch = cached.render_patch(
        [layer], vp, Region.from_rect(20, 10, 80, 50), interp=InterpMode.NEAREST
    )
    ref = raw.render_patch(
        [layer], vp, Region.from_rect(20, 10, 80, 50), interp=InterpMode.NEAREST
    )
    assert patch is not None
    assert ref is not None
    assert cached.cache.misses == 1
    assert cached.cache.hits == 1
    np.testing.assert_array_equal(patch[...], ref[...])
    cached.close()
