from __future__ import annotations

import copy
import math

import numpy as np
import pytest

from anicrop import (
    ArcPath,
    BezierPath,
    Canvas,
    CanvasRender,
    Document,
    EditText,
    ImageFormat,
    LayerCache,
    TextAlign,
    TextLayer,
    WavePath,
)
from anicrop.text import get_text_renderer

RENDERER_NAMES = ["vips", "opencv"]


# ============================================================================
# 1. Primitivas de Caminho (ArcPath, WavePath, BezierPath)
# ============================================================================


def test_arc_path_top_and_bottom_sampling():
    """Valida amostragem de arco superior (sentido horário) e arco inferior (sorriso)."""
    top_arc = ArcPath(radius=100.0, start_angle=-90.0, clockwise=True)
    x0, y0, a0 = top_arc.sample(0.0)
    assert x0 == pytest.approx(0.0, abs=1e-9)
    assert y0 == pytest.approx(-100.0, abs=1e-9)
    assert a0 == pytest.approx(0.0, abs=1e-9)

    x_r, y_r, a_r = top_arc.sample(math.pi * 50.0)
    assert x_r == pytest.approx(100.0, abs=1e-6)
    assert y_r == pytest.approx(0.0, abs=1e-6)
    assert a_r == pytest.approx(90.0, abs=1e-6)

    smile_arc = ArcPath(radius=100.0, start_angle=90.0, clockwise=False)
    xs, ys, as_ = smile_arc.sample(0.0)
    assert xs == pytest.approx(0.0, abs=1e-9)
    assert ys == pytest.approx(100.0, abs=1e-9)
    assert as_ == pytest.approx(0.0, abs=1e-9)

    xs_r, ys_r, as_r = smile_arc.sample(50.0)
    assert xs_r > 0.0 and ys_r < 100.0
    assert as_r < 0.0


def test_wave_path_uniform_arc_length_and_periodicity():
    """Valida periodicidade e continuidade de WavePath para distâncias positivas e negativas."""
    wave = WavePath(amplitude=25.0, wavelength=160.0, phase=0.0)
    x0, y0, a0 = wave.sample(0.0)
    assert x0 == pytest.approx(0.0, abs=1e-6)
    assert y0 == pytest.approx(0.0, abs=1e-6)
    assert a0 > 0.0

    x_neg, _, _ = wave.sample(-40.0)
    x_pos, _, _ = wave.sample(40.0)
    assert x_neg < 0.0 < x_pos


def test_bezier_path_quadratic_cubic_and_extrapolation():
    """Valida amostragem de curvas de Bézier quadrática, cúbica e extrapolação nas extremidades."""
    quad = BezierPath([(0.0, 0.0), (100.0, -80.0), (200.0, 0.0)])
    assert quad.length > 200.0
    x0, y0, a0 = quad.sample(0.0)
    assert (x0, y0) == pytest.approx((0.0, 0.0), abs=1e-6)
    assert a0 < 0.0

    xm, ym, am = quad.sample(quad.length * 0.5)
    assert xm == pytest.approx(100.0, abs=2.0)
    assert ym < -30.0
    assert abs(am) < 5.0

    # Extrapolação antes de 0 e após total_len
    x_pre, _, _ = quad.sample(-20.0)
    x_post, _, _ = quad.sample(quad.length + 20.0)
    assert x_pre < 0.0
    assert x_post > 200.0

    cubic = BezierPath([(0.0, 0.0), (80.0, -60.0), (160.0, 60.0), (240.0, 0.0)])
    xc_end, yc_end, _ = cubic.sample(cubic.length)
    assert (xc_end, yc_end) == pytest.approx((240.0, 0.0), abs=1e-4)


@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(lambda: ArcPath(radius=0.0), id="arc_zero_radius"),
        pytest.param(lambda: ArcPath(radius=-10.0), id="arc_neg_radius"),
        pytest.param(lambda: WavePath(wavelength=0.0), id="wave_zero_wavelength"),
        pytest.param(lambda: BezierPath([(0, 0), (10, 10)]), id="bezier_2_points"),
        pytest.param(
            lambda: BezierPath([(5, 5), (5, 5), (5, 5)]),
            id="bezier_zero_length",
        ),
    ],
)
def test_text_path_validation_errors(factory):
    """Garante validação de parâmetros inválidos nas classes de TextPath."""
    with pytest.raises(ValueError):
        factory()


def test_text_path_copy_equality_and_edit_text_validation():
    """Valida copy(), igualdade, cache_state e validação de tipo em EditText.path."""
    arc = ArcPath(radius=120.0, start_angle=-90.0)
    assert copy.copy(arc) == arc
    assert arc != ArcPath(radius=140.0)

    et = EditText("Curvo", path=arc)
    assert et.path == arc
    assert copy.copy(et).path == arc
    assert et.cache_state()["path"] == arc.cache_state()

    with pytest.raises(TypeError):
        et.path = "not_a_path"  # type: ignore[assignment]


# ============================================================================
# 2. Renderização de Texto em Caminho (Pyvips e OpenCV)
# ============================================================================


@pytest.mark.parametrize("renderer_name", RENDERER_NAMES, ids=RENDERER_NAMES)
@pytest.mark.parametrize(
    "path",
    [
        pytest.param(ArcPath(radius=140.0, start_angle=-90.0), id="arc"),
        pytest.param(WavePath(amplitude=20.0, wavelength=140.0), id="wave"),
        pytest.param(
            BezierPath([(0.0, 0.0), (120.0, -70.0), (240.0, 0.0)]),
            id="bezier",
        ),
    ],
)
def test_renderers_measure_and_render_on_path(renderer_name, path):
    """Valida medição e renderização RGBA em arco, onda e Bézier nos dois motores de texto."""
    renderer = get_text_renderer(renderer_name)
    et = EditText(
        "ANICROP CURVO",
        font_size=26,
        color=(255, 180, 40, 255),
        align=TextAlign.CENTER,
        path=path,
    )

    w_flat, h_flat = renderer.measure(EditText("ANICROP CURVO", font_size=26))
    w_path, h_path = renderer.measure(et)
    assert w_path > 0 and h_path > h_flat

    img = renderer.render(et)
    assert img.format == ImageFormat.RGBA
    assert img.size == (int(round(w_path)), int(round(h_path)))
    assert np.any(img[..., 3] > 180)


def test_text_on_path_scale_2x_and_multi_dtype():
    """Garante nitidez 2x e suporte multi-dtype (float32) ao renderizar texto em caminho."""
    renderer = get_text_renderer("vips")
    et = EditText(
        "WAVE",
        font_size=24,
        color=(100, 220, 255, 200),
        path=WavePath(amplitude=18.0, wavelength=120.0),
    )

    img_1x = renderer.render(et, scale=1.0)
    img_2x = renderer.render(et, scale=2.0)
    assert img_2x.width >= img_1x.width * 1.8
    assert img_2x.height >= img_1x.height * 1.8

    img_f32 = renderer.render(et, dtype=np.float32)
    assert img_f32.dtype == np.float32
    assert float(img_f32[..., 3].max()) > 0.5


# ============================================================================
# 3. Integração com TextLayer, Auto-Size, LayerCache e Histórico Reativo
# ============================================================================


def test_text_layer_live_path_mutation_updates_auto_size_and_invalidates_cache():
    """Valida troca dinâmica de EditText.path atualizando Auto-Size e invalidando LayerCache."""
    canvas = Canvas.from_size(400, 260, bg_color=(0, 0, 0, 255))
    text = TextLayer("SELO ANICROP", font_size=28, color=(255, 220, 80, 255), align=TextAlign.CENTER)
    h_straight = text.region.height

    cache = LayerCache()
    cache.register(text)
    renderer = CanvasRender()

    renderer.render_scene([text], canvas, cache=cache)
    assert cache.is_dirty(text) is False

    # Atribui ArcPath dinamicamente depois da criação!
    text.edit_text.path = ArcPath(radius=120.0, start_angle=-90.0)
    assert text.is_auto_size is True
    assert text.region.height > h_straight
    assert cache.is_dirty(text) is True

    out = renderer.render_scene([text], canvas, cache=cache)
    assert cache.is_dirty(text) is False
    assert np.any(out[..., 0] > 200)

    # Troca para WavePath também invalida o cache
    text.edit_text.path = WavePath(amplitude=22.0, wavelength=150.0)
    assert cache.is_dirty(text) is True
    cache.close()


def test_reactive_history_text_path_undo_redo():
    """Valida Undo/Redo ao aplicar e remover TextPath em Document(history=True)."""
    doc = Document("hist_path", 400, 240, history=True)
    assert doc.history is not None

    text = doc.add_text("ARCO", name="arco", font_size=28, align=TextAlign.CENTER)
    h_orig = text.region.height
    assert text.edit_text.path is None

    arc = ArcPath(radius=100.0)
    text.edit_text.path = arc
    assert text.edit_text.path == arc
    assert text.region.height > h_orig

    doc.history.undo()
    assert text.edit_text.path is None
    assert text.region.height == pytest.approx(h_orig)

    doc.history.redo()
    assert text.edit_text.path == arc


@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(lambda: ArcPath(radius=100.0, start_angle=-90.0), id="arc"),
        pytest.param(lambda: WavePath(amplitude=15.0, wavelength=80.0), id="wave"),
        pytest.param(
            lambda: BezierPath([(0.0, 0.0), (50.0, -40.0), (100.0, 0.0)]),
            id="bezier",
        ),
    ],
)
def test_text_path_is_hashable_and_rejects_unrelated_type(factory):
    """Valida que subclasses de TextPath sao hashable e comparam False com tipos nao relacionados."""
    p1 = factory()
    p2 = factory()

    assert p1 == p2
    assert hash(p1) == hash(p2)
    assert len({p1, p2}) == 1
    assert (p1 == object()) is False
