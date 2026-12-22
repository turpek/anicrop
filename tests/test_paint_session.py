from __future__ import annotations

import numpy as np
import pytest

from anicrop import (
    Brush,
    CanvasRender,
    Document,
    DropShadowEffect,
    EditShape,
    GroupLayer,
    Image,
    ImageFormat,
    Layer,
    LayerCache,
    PaintSession,
    PaintTarget,
    Region,
    Selection,
    Viewport,
    ViewportRender,
)
from anicrop.enums import InterpMode
from anicrop.paint import _transform_point


def make_solid(
    size: tuple[int, int],
    color: tuple[int, ...],
    fmt: ImageFormat = ImageFormat.RGBA,
    dtype: np.dtype = np.dtype(np.uint8),
) -> Image:
    """Cria uma imagem sólida com dimensões, cor, formato e dtype especificados."""
    return Image.new(size, fmt, color=color, dtype=dtype)


def make_doc_with_layer(
    canvas_size: tuple[int, int] = (200, 120),
    layer_size: tuple[int, int] = (80, 60),
    layer_pos: tuple[float, float] = (20.0, 20.0),
    layer_color: tuple[int, ...] = (40, 40, 60, 255),
    history: bool = False,
    fmt: ImageFormat = ImageFormat.RGBA,
    dtype: np.dtype = np.dtype(np.uint8),
) -> tuple[Document, Layer]:
    """Cria um documento com uma camada retangular posicionada para testes de pintura."""
    doc = Document("PaintTest", canvas_size[0], canvas_size[1], history=history)
    layer = Layer(make_solid(layer_size, layer_color, fmt=fmt, dtype=dtype), name="Target")
    layer.x = layer_pos[0]
    layer.y = layer_pos[1]
    added = doc.add(layer)
    return doc, added


def test_abc_stroke_clips_at_layer_border():
    """Valida que um traço A->B->C é recortado exatamente na borda B da camada."""
    doc, layer = make_doc_with_layer(layer_size=(60, 60), layer_pos=(20.0, 20.0))
    brush = Brush(radius=6.0, color=(255, 0, 0, 255), hardness=1.0, spacing=0.2)

    edit = doc.paint(layer, brush).stroke([(30.0, 50.0), (140.0, 50.0)])
    rendered = doc.render()

    assert edit is not None
    assert edit.region.x.end <= 80.0
    assert int(rendered[50, 50, 0]) == 255
    assert int(rendered[50, 79, 0]) == 255
    assert int(rendered[50, 81, 3]) == 0


def test_stroke_completely_outside_layer_returns_none():
    """Valida que um traço 100% fora da camada sofre culling e retorna None."""
    doc, layer = make_doc_with_layer(layer_size=(40, 40), layer_pos=(10.0, 10.0))
    brush = Brush(radius=5.0, color=(255, 0, 0, 255))

    result = doc.paint(layer, brush).stroke([(120.0, 60.0), (180.0, 60.0)])

    assert result is None
    assert len(layer.edits) == 1


def test_rotated_layer_clips_to_rotated_quad_and_tracks_transform():
    """Valida recorte pelo polígono rotacionado e acompanhamento ao mover a camada."""
    doc, layer = make_doc_with_layer(
        canvas_size=(220, 220),
        layer_size=(100, 100),
        layer_pos=(60.0, 60.0),
        layer_color=(30, 30, 30, 255),
    )
    layer.transform.rotate(45.0)
    brush = Brush(radius=8.0, color=(0, 255, 0, 255), hardness=1.0, spacing=0.2)

    # Canto superior esquerdo do AABB está fora do losango rotacionado
    aabb = layer.global_region
    corner_x = aabb.x.start + 5.0
    corner_y = aabb.y.start + 5.0
    center_x = (aabb.x.start + aabb.x.end) * 0.5
    center_y = (aabb.y.start + aabb.y.end) * 0.5

    edit = doc.paint(layer, brush).stroke([(corner_x, corner_y), (center_x, center_y)])
    before_move = doc.render()

    assert edit is not None
    assert int(before_move[int(center_y), int(center_x), 1]) == 255
    assert int(before_move[int(corner_y), int(corner_x), 1]) == 0

    layer.transform.translate(20.0, 0.0)
    after_move = doc.render()
    assert int(after_move[int(center_y), int(center_x + 20.0), 1]) == 255


def test_nested_group_layer_paint_tracks_group_transform():
    """Valida pintura em camada aninhada em GroupLayer rotacionado e transladado."""
    doc = Document("GroupPaint", 240, 240)
    group = GroupLayer(name="G")
    layer = Layer(make_solid((80, 80), (40, 40, 40, 255)), name="Inner")
    layer.x = 80.0
    layer.y = 80.0
    group.append(layer)
    group.transform.rotate(30.0).translate(10.0, 5.0)
    doc.add(group)

    brush = Brush(radius=7.0, color=(255, 200, 0, 255), hardness=1.0)
    g_reg = layer.global_region
    cx = (g_reg.x.start + g_reg.x.end) * 0.5
    cy = (g_reg.y.start + g_reg.y.end) * 0.5

    edit = doc.paint(layer, brush).stroke([(cx, cy)])
    rendered = doc.render()
    assert edit is not None
    assert int(rendered[int(cy), int(cx), 0]) == 255

    group.transform.translate(15.0, 0.0)
    moved = doc.render()
    assert int(moved[int(cy), int(cx + 15.0), 0]) == 255


def test_selection_rect_ellipse_and_empty_clipping():
    """Valida recorte em tempo real contra Selection.rect, ellipse e empty."""
    doc, layer = make_doc_with_layer(layer_size=(120, 80), layer_pos=(20.0, 20.0))
    brush = Brush(radius=8.0, color=(0, 128, 255, 255), hardness=1.0, spacing=0.2)

    sel_rect = Selection.rect(Region.from_rect(50, 40, 40, 40))
    edit_rect = doc.paint(layer, brush, selection=sel_rect).stroke([(30.0, 60.0), (130.0, 60.0)])
    rendered = doc.render()
    assert edit_rect is not None
    assert int(rendered[60, 70, 2]) == 255
    assert int(rendered[60, 35, 2]) == 60
    assert int(rendered[60, 110, 2]) == 60

    sel_ellipse = Selection.ellipse(Region.from_rect(40, 30, 80, 60))
    edit_ell = doc.paint(layer, brush, selection=sel_ellipse).stroke([(80.0, 60.0)])
    assert edit_ell is not None

    empty_res = doc.paint(layer, brush, selection=Selection.empty()).stroke([(80.0, 60.0)])
    assert empty_res is None


def test_live_preview_render_patch_and_cache_isolation():
    """Valida preview ao vivo com LayerCache, DropShadowEffect e expansão do dirty_rect."""
    doc = Document("LivePreview", 200, 140)
    bg = doc.add(Layer(make_solid((200, 140), (20, 20, 30, 255)), name="BG"))
    target = doc.add(Layer(make_solid((100, 80), (60, 60, 80, 255)), name="FG"))
    target.x = 50.0
    target.y = 30.0
    target.effects.add(DropShadowEffect(offset=(8, 8), blur=6.0, opacity=0.7))

    cache = LayerCache()
    cache.register(doc.stack)
    _ = doc.render(cache=cache)
    bg_warp_before = cache.get_state(bg).baked_warp  # type: ignore[union-attr]

    brush = Brush(radius=6.0, color=(255, 50, 50, 255), hardness=1.0)
    session = doc.paint(target, brush)
    dirty_begin = session.begin((90.0, 70.0))
    dirty_move = session.move((120.0, 70.0))

    assert dirty_begin is not None
    assert dirty_move is not None
    assert dirty_begin.width > 12.0

    patch = doc.canvas_render.render_patch(
        doc.stack, doc.canvas, dirty_begin, cache=cache
    )
    assert patch is not None
    assert cache.get_state(bg).baked_warp is bg_warp_before  # type: ignore[union-attr]

    live_full = doc.render(cache=cache)
    assert int(live_full[70, 95, 0]) == 255

    session.cancel()
    after_cancel = doc.render(cache=cache)
    assert int(after_cancel[70, 95, 0]) == 60


def test_cancel_and_context_manager_leave_history_and_layer_clean():
    """Valida que cancel() e __exit__ sem commit não alteram camada nem histórico."""
    doc, layer = make_doc_with_layer(history=True)
    brush = Brush(radius=6.0, color=(255, 0, 0, 255))
    undo_before = len(doc.history._undo_stack)

    with doc.paint(layer, brush) as session:
        session.begin((50.0, 50.0))
        session.move((70.0, 50.0))

    assert len(layer.edits) == 1
    assert len(doc.history._undo_stack) == undo_before


def test_commit_records_single_atomic_undo_for_layer():
    """Valida que commit() em Layer grava exatamente 1 comando Undo/Redo no histórico."""
    doc, layer = make_doc_with_layer(history=True)
    brush = Brush(radius=6.0, color=(255, 0, 0, 255), hardness=1.0, spacing=0.2)
    undo_before = len(doc.history._undo_stack)

    session = doc.paint(layer, brush)
    session.begin((35.0, 50.0))
    session.move((60.0, 50.0))
    session.move((80.0, 50.0))
    edit = session.commit()

    assert edit is not None
    assert len(layer.edits) == 2
    assert len(doc.history._undo_stack) == undo_before + 1
    assert int(doc.render()[50, 55, 0]) == 255

    doc.history.undo()
    assert len(layer.edits) == 1
    assert int(doc.render()[50, 55, 0]) == 40
    assert len(doc.history._undo_stack) == undo_before

    doc.history.redo()
    assert len(layer.edits) == 2
    assert int(doc.render()[50, 55, 0]) == 255


def test_paint_target_mask_hide_reveal_cancel_and_atomic_undo():
    """Valida pintura em máscara (esconder, opacidade uniforme, cancel e 1 Undo)."""
    doc, layer = make_doc_with_layer(
        layer_size=(80, 80),
        layer_pos=(20.0, 20.0),
        layer_color=(200, 100, 50, 255),
        history=True,
    )
    mask_img = Image.new((80, 80), ImageFormat.GRAY, color=255)
    layer.set_mask(mask_img, Region.from_rect(20, 20, 80, 80))
    undo_before = len(doc.history._undo_stack)

    # 1. Cancel restaura máscara intacta sem gravar histórico
    hide_brush = Brush(radius=6.0, color=(0, 0, 0), hardness=1.0)
    with doc.paint(layer, hide_brush, target=PaintTarget.MASK) as s_cancel:
        s_cancel.begin((60.0, 60.0))
        assert int(doc.render()[60, 60, 3]) == 0
    assert int(doc.render()[60, 60, 3]) == 255
    assert len(doc.history._undo_stack) == undo_before

    # 2. Opacidade parcial não acumula no mesmo traço (passando ida e volta)
    half_black = Brush(radius=6.0, color=(0, 0, 0), opacity=0.5, hardness=1.0)
    reg = doc.paint(layer, half_black, target=PaintTarget.MASK).stroke(
        [(40.0, 60.0), (80.0, 60.0), (40.0, 60.0)]
    )
    assert reg is not None
    assert int(layer.mask[40, 40, 0]) == pytest.approx(128, abs=2)
    assert len(doc.history._undo_stack) == undo_before + 1

    # 3. 1 único Undo restaura a máscara completa pré-traço
    doc.history.undo()
    assert int(layer.mask[40, 40, 0]) == 255
    assert len(doc.history._undo_stack) == undo_before

    doc.history.redo()
    assert int(layer.mask[40, 40, 0]) == pytest.approx(128, abs=2)


def test_paint_target_mask_on_shape_layer_with_rotation():
    """Valida pintura em máscara de ShapeLayer rotacionada."""
    doc = Document("ShapeMask", 200, 200)
    shape = doc.add_shape(EditShape.rect(80, 80, fill=(50, 200, 120, 255)), name="Box")
    shape.x = 60.0
    shape.y = 60.0
    shape.transform.rotate(30.0)
    mask_img = Image.new((80, 80), ImageFormat.GRAY, color=255)
    shape.set_mask(mask_img, Region.from_rect(60, 60, 80, 80))

    hide_brush = Brush(radius=8.0, color=(0, 0, 0), hardness=1.0)
    reg = doc.paint(shape, hide_brush, target=PaintTarget.MASK).stroke([(100.0, 100.0)])
    rendered = doc.render()

    assert reg is not None
    assert int(rendered[100, 100, 3]) == 0


def test_viewport_zoom_and_pan_mapping_and_dirty_rect():
    """Valida conversão tela->canvas e dirty_rect em Viewport com zoom 2x e pan."""
    doc, layer = make_doc_with_layer(
        canvas_size=(200, 200),
        layer_size=(100, 100),
        layer_pos=(50.0, 50.0),
    )
    vp = Viewport((200, 200), canvas=doc.canvas)
    vp.zoom = 2.0
    vp.region = Region.from_rect(25.0, 25.0, 200.0, 200.0)

    screen_pt = vp.canvas_to_screen((100.0, 100.0))
    brush = Brush(radius=6.0, color=(255, 0, 255, 255), hardness=1.0)
    session = doc.paint(layer, brush, viewport=vp)
    dirty_vp = session.begin(screen_pt)

    assert dirty_vp is not None
    vp_patch = ViewportRender().render_patch(doc.stack, vp, dirty_vp)
    assert vp_patch is not None
    edit = session.commit()
    assert edit is not None

    canvas_out = doc.render()
    assert int(canvas_out[100, 100, 0]) == 255
    assert int(canvas_out[100, 100, 2]) == 255


@pytest.mark.parametrize(
    ("fmt", "color", "dtype"),
    [
        pytest.param(ImageFormat.BGRA, (50, 50, 50, 255), np.dtype(np.uint8), id="bgra-u8"),
        pytest.param(ImageFormat.GRAY, (40,), np.dtype(np.uint8), id="gray-u8"),
        pytest.param(ImageFormat.RGBA, (50, 50, 50, 65535), np.dtype(np.uint16), id="rgba-u16"),
        pytest.param(ImageFormat.RGBA, (0.2, 0.2, 0.2, 1.0), np.dtype(np.float32), id="rgba-f32"),
    ],
)
def test_paint_session_supports_formats_and_dtypes(fmt, color, dtype):
    """Valida consistência de formato e dtype em BGRA, GRAY, uint16 e float32."""
    doc, layer = make_doc_with_layer(layer_color=color, fmt=fmt, dtype=dtype)
    brush = Brush(radius=6.0, color=(255, 255, 255, 255), hardness=1.0)

    edit = doc.paint(layer, brush).stroke([(50.0, 50.0)])

    assert edit is not None
    assert edit.image.dtype == dtype
    rendered = CanvasRender().render_scene(doc.stack, doc.canvas, format=fmt)
    assert rendered.format == fmt


def test_paint_session_validation_errors():
    """Valida erros explícitos para alvo inválido, máscara ausente e sessão encerrada."""
    doc, layer = make_doc_with_layer()
    shape = doc.add_shape(EditShape.rect(40, 40, fill=(255, 0, 0, 255)), name="S")
    brush = Brush(radius=5.0)

    with pytest.raises(TypeError, match="ShapeLayer"):
        doc.paint(shape, brush)

    with pytest.raises(ValueError, match="no mask"):
        doc.paint(layer, brush, target=PaintTarget.MASK)

    session = PaintSession(layer, brush, canvas=doc.canvas)
    session.cancel()
    with pytest.raises(RuntimeError, match="already been finished"):
        session.begin((40.0, 40.0))


@pytest.mark.parametrize(
    "zoom",
    [
        pytest.param(0.25, id="zoom-0.25"),
        pytest.param(0.5, id="zoom-0.5"),
        pytest.param(0.7, id="zoom-0.7"),
        pytest.param(1.0, id="zoom-1.0"),
        pytest.param(1.128, id="zoom-1.128"),
        pytest.param(1.5, id="zoom-1.5"),
        pytest.param(2.0, id="zoom-2.0"),
    ],
)
def test_paint_session_render_patch_matches_full_scene_across_zooms(zoom: float):
    """Valida que render_patch em multiplos zooms nao falha por broadcast e bate pixel a pixel com render_scene."""
    doc = Document("t", 800, 600, history=True)
    lay = doc.add(
        Layer(
            Image.new((800, 600), ImageFormat.RGBA, color=(255, 255, 255, 255)),
            name="L",
        )
    )
    vp = Viewport((960, 818), canvas=doc.canvas)
    vp.zoom = zoom
    vp.layout.pin((400, 300))
    cache = LayerCache()
    cache.register(doc.stack)
    sess = doc.paint(lay, Brush(radius=14, color=(233, 84, 62)), viewport=vp)
    sess.begin(vp.canvas_to_screen((200, 180)))

    for i in range(1, 20):
        dirty = sess.move(vp.canvas_to_screen((200 + i * 12, 180 + i * 5)))
        assert dirty is not None
        assert dirty.x.start.is_integer()
        assert dirty.y.start.is_integer()
        assert dirty.width.is_integer()
        assert dirty.height.is_integer()

        patch = doc.viewport_render.render_patch(
            doc.stack, vp, dirty, interp=InterpMode.NEAREST, cache=cache
        )
        full = doc.viewport_render.render_scene(
            doc.stack, vp, interp=InterpMode.NEAREST
        )
        assert patch is not None
        np.testing.assert_array_equal(patch[...], full[dirty])

    sess.cancel()
    cache.close()
    doc.viewport_render.close()
    doc.close()


def test_render_patch_handles_fractional_view_region_at_half_zoom():
    """Valida que render_patch aceita view_region fracionaria em zoom 0.5 sem erro de broadcast."""
    doc = Document("t", 800, 600, history=False)
    lay = doc.add(
        Layer(
            Image.new((800, 600), ImageFormat.RGBA, color=(255, 255, 255, 255)),
            name="L",
        )
    )
    edit_img = Image.new((158, 82), ImageFormat.RGBA, color=(233, 84, 62, 255))
    lay.add_edit(edit_img, Region.from_rect(85.0, 85.0, 158.0, 82.0))

    vp = Viewport((960, 818), canvas=doc.canvas)
    vp.zoom = 0.5
    vp.layout.pin((400, 300))

    fractional_patch = Region.from_rect(383.5, 327.0, 19.0, 16.5)
    patch = doc.viewport_render.render_patch(
        doc.stack, vp, fractional_patch, interp=InterpMode.NEAREST
    )

    doc.viewport_render.close()
    doc.close()

    assert patch is not None
    assert patch.size == (19, 16)


def test_transform_point_rejects_zero_homogeneous_w():
    """Ensure _transform_point raises ValueError when homogeneous coordinate w is zero."""
    degenerate = np.array(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]],
        dtype=np.float64,
    )
    with pytest.raises(ValueError, match="homogeneous coordinate w"):
        _transform_point(degenerate, 10.0, 20.0)


def test_paint_session_rejects_viewport_without_canvas():
    """Ensure PaintSession validates that an attached Viewport has a canvas."""
    doc, layer = make_doc_with_layer()
    vp = Viewport((100, 100), canvas=doc.canvas)
    vp._canvas = None  # type: ignore[assignment]
    brush = Brush(radius=5.0)

    with pytest.raises(ValueError, match="no canvas"):
        PaintSession(layer, brush, canvas=doc.canvas, viewport=vp)


def test_paint_session_mask_commit_returns_canvas_output_dirty_rect():
    """Ensure PaintSession.commit on PaintTarget.MASK returns output-space dirty_rect."""
    doc, layer = make_doc_with_layer(
        canvas_size=(200, 200),
        layer_size=(60, 60),
        layer_pos=(100.0, 80.0),
    )
    mask_img = Image.new((60, 60), ImageFormat.GRAY, color=255)
    layer.set_mask(mask_img, Region.from_rect(100, 80, 60, 60))
    brush = Brush(radius=5.0, color=(0, 0, 0), hardness=1.0)

    dirty = doc.paint(layer, brush, target=PaintTarget.MASK).stroke([(130.0, 110.0)])

    assert dirty is not None
    assert dirty.x.start >= 120.0
    assert dirty.x.end <= 140.0
    assert dirty.y.start >= 100.0
    assert dirty.y.end <= 120.0


def test_paint_session_clips_by_rotated_parent_group_quad():
    """Ensure rotated clipping GroupLayer clips child strokes to its rotated polygon."""
    doc = Document("RotatedGroupClip", 240, 240)
    group = GroupLayer(name="ClipGroup")
    layer = Layer(make_solid((160, 160), (40, 40, 40, 255)), name="Child")
    layer.x = 40.0
    layer.y = 40.0
    group.append(layer)
    doc.add(group)
    doc.layout.fit(group, Region.from_rect(70.0, 70.0, 100.0, 100.0))
    group.transform.rotate(45.0)

    aabb = group.global_region
    corner_x = aabb.x.start + 5.0
    corner_y = aabb.y.start + 5.0
    center_x = (aabb.x.start + aabb.x.end) * 0.5
    center_y = (aabb.y.start + aabb.y.end) * 0.5

    brush = Brush(radius=6.0, color=(0, 255, 0, 255), hardness=1.0, spacing=0.2)
    edit = doc.paint(layer, brush).stroke([(corner_x, corner_y), (center_x, center_y)])
    rendered = doc.render()

    assert edit is not None
    assert int(rendered[int(center_y), int(center_x), 1]) == 255
    assert int(rendered[int(corner_y), int(corner_x), 1]) == 0
