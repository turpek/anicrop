from __future__ import annotations

import tracemalloc

import numpy as np
import pytest

from anicrop import (
    Canvas,
    CanvasRender,
    Document,
    DropShadowEffect,
    EditShape,
    Gradient,
    GradientOverlayEffect,
    GroupLayer,
    Image,
    ImageFormat,
    Layer,
    LayerCache,
    OuterGlowEffect,
    Region,
    ShapeKind,
    ShapeLayer,
    Span,
    StrokeEffect,
    StrokePosition,
    TextLayer,
    Viewport,
    ViewportRender,
)
from anicrop.color import dtype_max_value
from anicrop.composition import clone_node, clone_shape_layer, clone_text_layer
from anicrop.geometry import FitGeometry
from anicrop.interfaces.cache import Cacheable
from anicrop.layout import global_content_region
from anicrop.mask import Mask
from anicrop.shape import ShapeBuffer


def test_edit_shape_satisfies_cacheable():
    """Valida que EditShape atende ao protocolo Cacheable."""
    shape = EditShape.rounded_rect(80, 60, 12)
    assert isinstance(shape, Cacheable)


@pytest.mark.parametrize(
    "shape, expected_kind",
    [
        pytest.param(EditShape.rect(40, 30), ShapeKind.RECT, id="rect"),
        pytest.param(EditShape.rounded_rect(40, 30, 8), ShapeKind.ROUNDED_RECT, id="rounded-rect"),
        pytest.param(EditShape.circle(20), ShapeKind.ELLIPSE, id="circle"),
        pytest.param(EditShape.ellipse(50, 30), ShapeKind.ELLIPSE, id="ellipse"),
        pytest.param(
            EditShape.polygon([(0, 0), (40, 0), (20, 40)]),
            ShapeKind.POLYGON,
            id="polygon",
        ),
        pytest.param(EditShape.star(25), ShapeKind.STAR, id="star"),
        pytest.param(EditShape.line((0, 0), (30, 30), stroke_width=4), ShapeKind.LINE, id="line"),
    ],
)
def test_edit_shape_render_all_primitives(shape, expected_kind):
    """Valida que todas as primitivas vetoriais renderizam pixels visiveis."""
    img = shape.render()
    assert shape.kind == expected_kind
    assert np.count_nonzero(img[..., 3] > 0) > 20


def test_edit_shape_hollow_rect_and_circle_aa():
    """Valida moldura vazada (fill=None) e anti-aliasing suave no circulo SDF."""
    hollow = EditShape.rect(
        40, 40, fill=None, stroke_color=(255, 0, 0, 255), stroke_width=4.0
    ).render()
    assert hollow[20, 20, 3] == 0
    assert tuple(hollow[1, 20]) == (255, 0, 0, 255)

    circle = EditShape.circle(20, fill=(0, 200, 255, 255)).render()
    alpha = circle[..., 3]
    assert np.count_nonzero((alpha > 0) & (alpha < 255)) > 16
    assert circle[0, 0, 3] == 0
    assert circle[20, 20, 3] == 255


def test_edit_shape_with_gradient_fill_and_stroke():
    """Valida preenchimento com Gradient e contorno interno em Shape."""
    grad = Gradient.linear([(0.0, (255, 0, 0)), (1.0, (0, 0, 255))], angle=0.0)
    shape = EditShape.rounded_rect(
        80,
        50,
        10.0,
        fill=grad,
        stroke_color=(0, 255, 0, 255),
        stroke_width=3.0,
    )
    img = shape.render()

    assert img[25, 1, 1] > 200
    assert img[25, 15, 0] > img[25, 15, 2]
    assert img[25, 65, 2] > img[25, 65, 0]


@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param(np.dtype(np.uint8), id="uint8"),
        pytest.param(np.dtype(np.uint16), id="uint16"),
        pytest.param(np.dtype(np.float32), id="float32"),
    ],
)
def test_edit_shape_render_multi_dtype(dtype):
    """Valida renderizacao de EditShape em uint8, uint16 e float32."""
    img = EditShape.rect(20, 20, fill=(255, 0, 0, 255)).render(dtype=dtype)
    assert img.dtype == dtype
    assert img[10, 10, 0] == pytest.approx(dtype_max_value(dtype), rel=1e-3, abs=1e-3)


def test_shape_layer_vector_sharpness_at_3x_zoom():
    """Valida que ShapeLayer redesenha nítida em ViewportRender zoom 3x sem pixelizacao."""
    canvas = Canvas.from_size(120, 120)
    shape_layer = ShapeLayer(
        EditShape.circle(16, fill=(255, 200, 50, 255)), name="Sun"
    )
    shape_layer.transform.translate(44, 44)

    vp = Viewport((360, 360), fit_scale=3.0, canvas=canvas, bg_color=(0, 0, 0, 0))
    rendered = ViewportRender().render_scene([shape_layer], vp)

    assert rendered[180, 180, 0] == 255
    assert rendered[132, 132, 3] == 0
    intermediate = np.count_nonzero((rendered[..., 3] > 0) & (rendered[..., 3] < 255))
    assert intermediate > 40


def test_shape_layer_layout_content_and_auto_size():
    """Valida integracao de ShapeLayer com Layout, Content e modo Auto-Size."""
    canvas = Canvas.from_size(200, 200)
    layer = ShapeLayer(EditShape.rect(40, 20, fill=(100, 150, 255)))
    assert layer.is_auto_size is True

    layer.edit_shape.width = 60.0
    assert layer.region.width == 60.0

    layer.layout.align(canvas, anchor_x=0.5, anchor_y=0.5)
    assert layer.global_region.x.start == 70.0
    assert layer.global_region.y.start == 90.0

    layer.layout.resize_bounds(30, 30)
    assert layer.is_auto_size is False
    assert layer.region.size == (30.0, 30.0)

    layer.layout.fit_content(auto_size=True)
    assert layer.is_auto_size is True
    assert layer.region.width == 60.0

    layer.content.crop(Region.from_rect(80, 80, 20, 20))
    assert layer.mask is not None


def test_shape_layer_with_styles_in_group_and_cache():
    """Valida ShapeLayer com StrokeEffect, DropShadowEffect e OuterGlowEffect no GroupLayer e LayerCache."""
    canvas = Canvas.from_size(160, 160)
    shape = EditShape.rounded_rect(50, 40, 10, fill=(60, 140, 240))
    layer = ShapeLayer(shape, name="Card")
    layer.transform.translate(50, 50)
    layer.effects.add(StrokeEffect(width=4.0, color=(255, 255, 0), position=StrokePosition.OUTSIDE))
    layer.effects.add(DropShadowEffect(offset=(10, 10), blur=2.0, opacity=0.9))

    group = GroupLayer(name="CardGroup")
    group.append(layer)
    group.effects.add(OuterGlowEffect(blur=3.0, color=(0, 255, 255), opacity=0.8))

    cache = LayerCache()
    cache.register(group)
    renderer = CanvasRender()

    first = renderer.render_scene([group], canvas, cache=cache)
    assert first[70, 75, 2] == 240
    assert first[70, 48, 1] == 255

    shape.fill = (255, 0, 0, 255)
    second = renderer.render_scene([group], canvas, cache=cache)
    assert second[70, 75, 0] == 255


def test_document_add_shape_undo_redo_and_clone_rasterize():
    """Valida Document.add_shape com Undo/Redo, clonagem profunda e rasterize()."""
    doc = Document("ShapeDoc", 120, 120, history=True)
    shape = EditShape.rounded_rect(40, 30, 8, fill=(255, 120, 40))
    layer = doc.add_shape(shape, name="Badge")

    layer.edit_shape.corner_radius = 14.0
    assert layer.edit_shape.corner_radius == 14.0

    assert doc.history is not None
    doc.history.undo()
    assert layer.edit_shape.corner_radius == 8.0
    doc.history.redo()
    assert layer.edit_shape.corner_radius == 14.0

    raw_layer = ShapeLayer(EditShape.circle(15, fill=(0, 255, 0)), name="Dot")
    cloned = clone_shape_layer(raw_layer)
    cloned.edit_shape.fill = (255, 0, 255)
    assert raw_layer.edit_shape.fill == (0, 255, 0, 255)
    assert isinstance(clone_node(raw_layer), ShapeLayer)

    raster = raw_layer.rasterize()
    assert isinstance(raster, Layer)
    assert raster.format == ImageFormat.RGBA
    assert raster.edits[0].image[15, 15, 1] == 255


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param(
            EditShape.rect(80, 60, fill=(220, 80, 60, 255), stroke_color=(255, 255, 255), stroke_width=4),
            id="rect_with_stroke",
        ),
        pytest.param(
            EditShape.rounded_rect(80, 60, 12, fill=(40, 180, 220, 255), stroke_color=(10, 20, 30), stroke_width=3),
            id="rounded_rect",
        ),
        pytest.param(
            EditShape.circle(32, fill=(100, 220, 80, 255), stroke_color=(255, 200, 0), stroke_width=3),
            id="circle",
        ),
        pytest.param(
            EditShape.ellipse(80, 50, fill=(180, 60, 200, 255), stroke_color=(255, 255, 255), stroke_width=2),
            id="ellipse",
        ),
        pytest.param(
            EditShape.polygon([(5, 55), (40, 5), (75, 55)], fill=(255, 120, 40, 255), stroke_color=(20, 20, 20), stroke_width=3),
            id="polygon",
        ),
        pytest.param(
            EditShape.star(5, 36, 16, fill=(255, 220, 40, 255), stroke_color=(80, 40, 0), stroke_width=2),
            id="star",
        ),
        pytest.param(
            EditShape.line((4, 8), (76, 52), stroke_color=(255, 0, 128, 255), stroke_width=5),
            id="line",
        ),
        pytest.param(
            EditShape.rect(
                80,
                60,
                fill=Gradient.linear([(0.0, (255, 0, 0)), (1.0, (0, 0, 255))], angle=45.0),
                stroke_color=(255, 255, 255),
                stroke_width=3,
            ),
            id="rect_gradient_linear",
        ),
    ],
)
def test_edit_shape_render_roi_matches_full_render(shape: EditShape):
    """Valida que EditShape.render com roi e scale=2.0 coincide pixel a pixel com o recorte do render completo."""
    full = shape.render(scale=2.0)
    roi = Region.from_rect(15, 10, 45, 35)
    patch = shape.render(scale=2.0, roi=roi)

    np.testing.assert_array_equal(patch[...], full[roi])


def test_shape_buffer_slicing_matches_full_array():
    """Valida fatiamento de ShapeBuffer com Region, step, indices negativos, canal escalar e slice vazio."""
    shape = EditShape.rounded_rect(
        60,
        40,
        8,
        fill=Gradient.linear([(0.0, (255, 0, 0)), (1.0, (0, 255, 0))]),
        stroke_color=(0, 0, 255),
        stroke_width=3,
    )
    full = shape.render(scale=1.5)[...]
    buf = ShapeBuffer(
        shape,
        scale=1.5,
        image_format=ImageFormat.RGBA,
        dtype=np.uint8,
        full_cache_max_pixels=0,
    )

    np.testing.assert_array_equal(buf[...], full)
    np.testing.assert_array_equal(buf[10:35, 15:50], full[10:35, 15:50])
    np.testing.assert_array_equal(buf[::2, ::3], full[::2, ::3])
    np.testing.assert_array_equal(buf[::-2, ::-3], full[::-2, ::-3])
    np.testing.assert_array_equal(buf[-10:, -15:], full[-10:, -15:])
    np.testing.assert_array_equal(buf[5:15, 5:20, 0], full[5:15, 5:20, 0])
    np.testing.assert_array_equal(buf[12, 18], full[12, 18])
    assert buf[10:10, 0:5].shape == (0, 5, 4)
    assert buf[10:10, 0:5, 0].shape == (0, 5)
    assert buf.get_lod(1).shape == (30, 45, 4)


def test_large_shape_layer_viewport_preview_rasterizes_only_visible_roi():
    """Valida que ShapeLayer 1920x1080 em zoom 2x na Viewport 960x640 usa ShapeBuffer lazy e mantem memoria baixa."""
    doc = Document("s", 1920, 1080)
    shape = EditShape.rect(
        1920,
        1080,
        fill=(220, 80, 60, 255),
        stroke_color=(255, 255, 255, 255),
        stroke_width=8,
    )
    layer = doc.add_shape(shape)
    vp = Viewport((960, 640), canvas=doc.canvas)
    vp.zoom = 2.0
    vp.layout.pin((960, 540))

    lod_img, _ = layer.edits[0].get_lod(2.0)
    assert isinstance(lod_img._data, ShapeBuffer)
    assert lod_img.size == (3840, 2160)

    tracemalloc.start()
    preview = doc.preview(vp)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    doc.close()

    assert preview.size == (960, 640)
    np.testing.assert_array_equal(preview[320, 480], [220, 80, 60, 255])
    assert peak_bytes < 100 * 1024 * 1024


@pytest.mark.parametrize(
    "width, height",
    [
        pytest.param(11, 7, id="odd_11x7"),
        pytest.param(21, 9, id="odd_21x9"),
    ],
)
def test_odd_ellipse_center_pixel_is_fully_opaque(width: int, height: int):
    """Valida que elipses com dimensoes impares nao geram buraco semitransparente no centro."""
    img = EditShape.ellipse(width, height, fill=(255, 255, 255, 255)).render()
    cy, cx = height // 2, width // 2

    np.testing.assert_array_equal(img[cy, cx], [255, 255, 255, 255])


@pytest.mark.parametrize(
    "kind, points",
    [
        pytest.param(ShapeKind.POLYGON, None, id="polygon_none"),
        pytest.param(ShapeKind.POLYGON, [(0.0, 0.0), (10.0, 10.0)], id="polygon_2pts"),
        pytest.param(ShapeKind.STAR, None, id="star_none"),
    ],
)
def test_polygon_and_star_require_at_least_three_points(
    kind: ShapeKind, points: list[tuple[float, float]] | None
):
    """Valida que EditShape para POLYGON e STAR exige pelo menos 3 pontos."""
    with pytest.raises(ValueError, match="at least 3 points"):
        EditShape(kind, 50, 50, points=points)


def test_star_clamps_inner_radius_within_outer_radius():
    """Valida que EditShape.star limita inner_radius para nao transbordar a bounding box."""
    star = EditShape.star(outer_radius=20.0, inner_radius=50.0, points=5)

    assert all(0.0 <= x <= star.width and 0.0 <= y <= star.height for x, y in star.points)
    assert star.render().size == (40, 40)


def test_shape_render_edit_initializes_base_edit_layer_and_readonly_identity():
    """Valida que _ShapeRenderEdit inicializa EditLayer via super() e protege matriz identidade."""
    layer = ShapeLayer(EditShape.rect(40, 30))
    edit = layer.edits[0]

    assert hasattr(edit, "_matrix")
    assert hasattr(edit, "_region")
    assert hasattr(edit, "_lod_cache")
    assert edit.local_matrix.flags.writeable is False


def test_clone_shape_and_text_layers_preserve_fit_geometry_and_isolate_gradient_overlay():
    """Valida que clone_shape_layer e clone_text_layer preservam FitGeometry e isolam GradientOverlayEffect."""
    grad = Gradient.linear([(0.0, (255, 0, 0)), (1.0, (0, 0, 255))], angle=30.0)
    shape_layer = ShapeLayer(EditShape.rect(100, 100))
    shape_layer.layout.fit(Region.from_rect(20, 30, 60, 50))
    shape_layer.effects.add(GradientOverlayEffect(grad))

    cloned_shape = clone_shape_layer(shape_layer)
    assert isinstance(cloned_shape.control.frame, FitGeometry)
    assert cloned_shape.global_region == shape_layer.global_region
    cloned_shape.effects[0].gradient.angle = 120.0
    assert shape_layer.effects[0].gradient.angle == 30.0

    text_layer = TextLayer("FitMe", font_size=24)
    text_layer.layout.fit(Region.from_rect(10, 15, 80, 40))
    cloned_text = clone_text_layer(text_layer)
    assert isinstance(cloned_text.control.frame, FitGeometry)
    assert cloned_text.global_region == text_layer.global_region


def test_shape_layer_x_y_span_is_renderable_rasterize_and_global_content_region():
    """Valida Span em x/y, is_renderable em forma vazia, rasterize (visible/Mask) e global_content_region recortado."""
    empty_shape = ShapeLayer(EditShape.rect(40, 40, fill=None, stroke_width=0.0))
    assert empty_shape.is_renderable is False

    layer = ShapeLayer(EditShape.rect(100, 100, fill=(255, 0, 0, 255)))
    assert isinstance(layer.x, Span)
    assert isinstance(layer.y, Span)
    layer.x = 25
    layer.y = 35
    assert layer.region.top_left == (25.0, 35.0)

    # Caixa fixa menor que o tamanho natural recorta global_content_region
    fixed_layer = ShapeLayer(
        EditShape.rect(100, 100, fill=(255, 0, 0, 255)),
        region=Region.from_rect(10, 20, 40, 50),
    )
    assert global_content_region(fixed_layer) == Region.from_rect(10, 20, 40, 50)

    # rasterize preserva visible=False e isola Mask na pilha de efeitos
    layer.visible = False
    eff_mask = Mask(
        Image(np.full((20, 20, 1), 255, dtype=np.uint8), ImageFormat.GRAY),
        Region.from_size(20, 20),
        np.identity(3, dtype=np.float64),
    )
    layer.effects.add(eff_mask)
    raster = layer.rasterize()

    assert raster.visible is False
    assert raster.effects[0] is not eff_mask
    assert raster.effects[0].image is not eff_mask.image
    layer.close()


def test_shape_layer_rasterize_respects_dtype_and_empty_shape_content_is_noop():
    """Valida dtype em ShapeLayer.rasterize e no-op em content.resize/fit para forma vazia."""
    layer = ShapeLayer(EditShape.rect(30, 20, fill=(200, 100, 50, 255)))
    raster_f32 = layer.rasterize(dtype=np.float32)
    assert raster_f32.edits[0].image.dtype == np.float32

    empty = ShapeLayer(EditShape.rect(30, 20, fill=None, stroke_width=0.0))
    assert empty.content.resize(60, 40) is False
    assert empty.content.fit(Region.from_rect(0, 0, 60, 40)) is False


def test_shape_layer_content_crop_keeps_content_anchored_and_preserves_existing_mask():
    """Ensure ShapeLayer.content.crop slices in-place without shifting origin and intersects existing masks."""
    doc = Document("ShapeCrop", 100, 100)
    grad = Gradient.linear([(0.0, (255, 0, 0)), (1.0, (0, 0, 255))], angle=0.0)
    shape = doc.add_shape(EditShape.rect(100, 100, fill=grad), name="Grad")

    # Apply an existing mask hiding the bottom half (y >= 50)
    mask_arr = np.full((100, 100), 255, dtype=np.uint8)
    mask_arr[50:, :] = 0
    shape.set_mask(Image(mask_arr, ImageFormat.GRAY), Region.from_size(100, 100))

    before = doc.render()[...].copy()
    assert doc.content.crop(shape, Region.from_rect(50, 0, 50, 100)) is True
    after = doc.render()[...].copy()

    # Right half top quadrant keeps exact blue-side pixels (anchored, not shifted from left red side)
    np.testing.assert_array_equal(after[25, 80], before[25, 80])
    assert int(after[25, 80, 2]) > int(after[25, 80, 0])
    # Left half is cropped out; bottom half stays masked out by the preserved original mask
    assert int(after[25, 20, 3]) == 0
    assert int(after[75, 80, 3]) == 0


def test_shape_layer_rasterize_supersamples_without_clipping_or_resizing_canvas():
    """Ensure ShapeLayer.rasterize(scale=2.0) keeps physical Canvas bounds while storing 2x pixels."""
    doc = Document("ShapeRaster2x", 120, 120)
    shape = doc.add_shape(EditShape.rect(60, 60, fill=(255, 40, 20, 255)), name="Box")
    shape.region += (20, 30)

    raster = shape.rasterize(scale=2.0)
    doc_raster = Document("RasterDoc", 120, 120)
    doc_raster.add(raster)

    assert raster.region == shape.region
    assert raster.edits[0].image.size == (120, 120)
    assert raster.edits[0].local_matrix[0, 0] == pytest.approx(0.5)
    out = doc_raster.render()
    assert int(out[35, 25, 0]) == 255
    assert int(out[85, 75, 0]) == 255
    assert int(out[95, 85, 3]) == 0
