from __future__ import annotations

import math

import numpy as np
import pytest

from anicrop import (
    Canvas,
    CanvasRender,
    Document,
    Image,
    ImageFormat,
    Layer,
    LayerCache,
)
from anicrop.transform import (
    ComposerAbs,
    ComposerRel,
    Transform,
    is_perspective,
    mat_perspective,
    mat_skew,
)


def make_solid_layer(w: int = 100, h: int = 100) -> Layer:
    """Cria uma camada RGBA sólida vermelha para testes de warp geométrico."""
    arr = np.zeros((h, w, 4), dtype=np.uint8)
    arr[:] = (255, 0, 0, 255)
    return Layer(Image(arr, ImageFormat.RGBA), name="solid")


def test_mat_skew_values_and_identity():
    """Valida matriz 3x3 de cisalhamento para ângulos válidos e identidade."""
    ident = mat_skew(0.0, 0.0)
    np.testing.assert_allclose(ident, np.identity(3, dtype=np.float64))
    assert ident.dtype == np.float64

    m = mat_skew(45.0, 0.0)
    assert m[0, 1] == pytest.approx(1.0)
    assert m[1, 0] == pytest.approx(0.0)
    assert is_perspective(m) is False


@pytest.mark.parametrize(
    ("ax", "ay"),
    [
        pytest.param(90.0, 0.0, id="x_90_deg"),
        pytest.param(-90.0, 0.0, id="x_neg_90_deg"),
        pytest.param(0.0, 95.0, id="y_over_90_deg"),
        pytest.param(45.0, 45.0, id="singular_45_45"),
    ],
)
def test_mat_skew_invalid_angles_raise(ax, ay):
    """Garante erro para ângulos inválidos ou matriz singular de cisalhamento."""
    with pytest.raises(ValueError):
        mat_skew(ax, ay)


def test_mat_perspective_maps_four_corners_accurately():
    """Verifica que mat_perspective mapeia exatamente os 4 cantos em float64."""
    src = [(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)]
    dst = [(20.0, 0.0), (80.0, 0.0), (100.0, 100.0), (0.0, 100.0)]
    H = mat_perspective(src, dst)

    assert H.dtype == np.float64
    assert is_perspective(H) is True

    for (x, y), (u_exp, v_exp) in zip(src, dst):
        vec = H @ np.array([x, y, 1.0], dtype=np.float64)
        assert vec[0] / vec[2] == pytest.approx(u_exp, abs=1e-9)
        assert vec[1] / vec[2] == pytest.approx(v_exp, abs=1e-9)


def test_mat_perspective_validation_errors():
    """Garante erro para quantidade incorreta de pontos ou pontos colineares."""
    with pytest.raises(ValueError):
        mat_perspective([(0, 0), (1, 0), (1, 1)], [(0, 0), (1, 0), (1, 1)])

    collinear = [(0, 0), (10, 0), (20, 0), (30, 0)]
    quad = [(0, 0), (10, 0), (10, 10), (0, 10)]
    with pytest.raises(ValueError):
        mat_perspective(collinear, quad)


def test_composer_and_transform_skew_rel_and_abs():
    """Valida encadeamento de skew em ComposerRel, ComposerAbs, TransformRel e TransformAbs."""
    c_rel = ComposerRel((100.0, 50.0)).skew(30.0, 0.0, 0.5, 0.5)
    t_rel = Transform.relative().skew(30.0, 0.0, 0.5, 0.5)
    assert t_rel.has_distortion is True
    np.testing.assert_allclose(c_rel.matrix, t_rel.get_matrix((100.0, 50.0)))

    c_abs = ComposerAbs((100.0, 50.0)).skew(0.0, 15.0, 10.0, 20.0)
    t_abs = Transform.absolute().skew(0.0, 15.0, 10.0, 20.0)
    assert t_abs.has_distortion is True
    np.testing.assert_allclose(c_abs.matrix, t_abs.get_matrix((100.0, 50.0)))


def test_composer_and_transform_perspective_rel_and_abs():
    """Valida perspectiva em ComposerRel/TransformRel (relativa) e ComposerAbs/TransformAbs (absoluta)."""
    rel_corners = [(0.2, 0.0), (0.8, 0.0), (1.0, 1.0), (0.0, 1.0)]
    c_rel = ComposerRel((100.0, 100.0)).perspective(rel_corners)
    t_rel = Transform.relative().perspective(rel_corners)
    assert t_rel.has_distortion is True
    assert is_perspective(c_rel.matrix) is True
    np.testing.assert_allclose(c_rel.matrix, t_rel.get_matrix((100.0, 100.0)))

    abs_corners = [(20.0, 0.0), (80.0, 0.0), (100.0, 100.0), (0.0, 100.0)]
    c_abs = ComposerAbs((100.0, 100.0)).perspective(abs_corners)
    t_abs = Transform.absolute().perspective(abs_corners)
    np.testing.assert_allclose(c_abs.matrix, t_abs.get_matrix((100.0, 100.0)))
    np.testing.assert_allclose(c_rel.matrix, c_abs.matrix)


def test_render_layer_with_perspective_trapezoid():
    """Comprova renderização projetiva automática formando trapézio (topo estreito, base larga)."""
    canvas = Canvas.from_size(140, 140, bg_color=(0, 0, 0, 255))
    layer = make_solid_layer(100, 100)
    layer.region += (20, 20)
    layer.transform.perspective([(0.25, 0.0), (0.75, 0.0), (1.0, 1.0), (0.0, 1.0)])

    out = CanvasRender().render_scene([layer], canvas)
    arr = out[...]

    # Topo: centro preenchido, cantos externos vazios (trapézio)
    assert arr[30, 70, 0] > 200
    assert arr[30, 25, 0] == 0
    assert arr[30, 115, 0] == 0

    # Base: largura total preenchida
    assert arr[115, 25, 0] > 200
    assert arr[115, 115, 0] > 200


def test_render_text_layer_with_skew_and_perspective():
    """Renderiza TextLayer com cisalhamento e perspectiva no pipeline padrão."""
    doc = Document("text_persp", 300, 160, bg_color=(0, 0, 0, 255))
    text = doc.add_text("STAR", name="star", font_size=48, color=(255, 220, 0, 255), bold=True)
    doc.layout.align(text, doc.canvas, 0.5, 0.5)
    text.transform.skew(-15.0, 0.0).perspective([(0.15, 0.0), (0.85, 0.0), (1.0, 1.0), (0.0, 1.0)])

    out = doc.render()
    assert np.any(out[..., 0] > 200)


def test_layer_cache_invalidates_on_skew_and_perspective():
    """Garante invalidação do LayerCache quando skew ou perspective alteram a matriz."""
    canvas = Canvas.from_size(200, 200)
    layer = make_solid_layer(80, 80)
    layer.region += (40, 40)

    cache = LayerCache()
    cache.register(layer)
    renderer = CanvasRender()

    renderer.render_scene([layer], canvas, cache=cache)
    assert cache.is_dirty(layer) is False

    layer.transform.skew(10.0, 0.0)
    assert cache.is_dirty(layer) is True

    renderer.render_scene([layer], canvas, cache=cache)
    assert cache.is_dirty(layer) is False

    layer.transform.perspective([(0.1, 0.0), (0.9, 0.0), (1.0, 1.0), (0.0, 1.0)])
    assert cache.is_dirty(layer) is True
    cache.close()


def test_reactive_history_skew_and_perspective_undo_redo():
    """Valida Undo/Redo atômico via ChainPolicy para skew e perspective em Document(history=True)."""
    doc = Document("hist_persp", 200, 200, history=True)
    assert doc.history is not None

    layer = doc.add(make_solid_layer(100, 100))
    orig_matrix = layer.matrix.copy()

    layer.transform.skew(15.0, 0.0).perspective([(0.2, 0.0), (0.8, 0.0), (1.0, 1.0), (0.0, 1.0)])
    warped_matrix = layer.matrix.copy()
    assert is_perspective(warped_matrix) is True

    doc.history.undo()
    np.testing.assert_allclose(layer.matrix, orig_matrix)

    doc.history.redo()
    np.testing.assert_allclose(layer.matrix, warped_matrix)
    assert math.isfinite(float(layer.matrix[2, 0]))
