from __future__ import annotations

import numpy as np
import pytest

from anicrop import (
    Canvas,
    CanvasRender,
    Document,
    DropShadowEffect,
    EditShape,
    Gradient,
    GroupLayer,
    ImageFormat,
    Layer,
    LayerCache,
    OuterGlowEffect,
    Region,
    ShapeKind,
    ShapeLayer,
    StrokeEffect,
    StrokePosition,
    Viewport,
    ViewportRender,
)
from anicrop.color import dtype_max_value
from anicrop.composition import clone_node, clone_shape_layer
from anicrop.interfaces.cache import Cacheable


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
