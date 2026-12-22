from __future__ import annotations

import numpy as np
import pytest

from anicrop import (
    Canvas,
    CanvasRender,
    Document,
    Gradient,
    GradientKind,
    GradientOverlayEffect,
    Image,
    ImageFormat,
    Layer,
    LayerCache,
    TextLayer,
)
from anicrop.color import dtype_max_value
from anicrop.interfaces.cache import Cacheable

IDENTITY = np.identity(3, dtype=np.float64)


def make_alpha_square(size: int = 40, rect: tuple[int, int, int, int] = (10, 10, 20, 20)) -> Image:
    """Cria imagem branca com quadrado opaco em fundo transparente."""
    arr = np.zeros((size, size, 4), dtype=np.uint8)
    x, y, w, h = rect
    arr[y:y + h, x:x + w] = (255, 255, 255, 255)
    return Image(arr, ImageFormat.RGBA)


def test_gradient_and_overlay_satisfy_cacheable():
    """Valida que Gradient e GradientOverlayEffect atendem ao protocolo Cacheable."""
    grad = Gradient.linear([(0.0, (255, 0, 0)), (1.0, (0, 0, 255))])
    overlay = GradientOverlayEffect(grad)

    assert isinstance(grad, Cacheable)
    assert isinstance(overlay, Cacheable)


@pytest.mark.parametrize(
    "stops, match",
    [
        pytest.param([(0.0, (255, 0, 0))], "at least 2", id="single-stop"),
        pytest.param([], "at least 2", id="empty-stops"),
    ],
)
def test_gradient_requires_at_least_two_stops(stops, match):
    """Valida que Gradient exige pelo menos dois stops de cor."""
    with pytest.raises(ValueError, match=match):
        Gradient.linear(stops)


def test_gradient_rejects_non_positive_radius():
    """Valida que Gradient.radial rejeita raio zero ou negativo."""
    with pytest.raises(ValueError, match="positive"):
        Gradient.radial([(0.0, (0, 0, 0)), (1.0, (255, 255, 255))], radius=0.0)


def test_gradient_linear_horizontal_direction_and_stop_sorting():
    """Valida direcao horizontal (0 graus) e ordenacao automatica dos stops."""
    grad = Gradient.linear(
        [(1.0, (0, 0, 255, 255)), (0.0, (255, 0, 0, 255)), (0.5, (0, 255, 0, 255))],
        angle=0.0,
    )
    img = grad.render((100, 20))

    assert grad.kind == GradientKind.LINEAR
    assert img[10, 0, 0] > 240
    assert img[10, 50, 1] > 240
    assert img[10, 99, 2] > 240


def test_gradient_linear_vertical_and_diagonal():
    """Valida gradientes lineares vertical (90 graus) e diagonal (45 graus)."""
    grad_v = Gradient.linear([(0.0, (255, 0, 0)), (1.0, (0, 0, 255))], angle=90.0)
    img_v = grad_v.render((20, 100))
    assert img_v[0, 10, 0] > 240
    assert img_v[99, 10, 2] > 240

    grad_d = Gradient.linear([(0.0, (255, 0, 0)), (1.0, (0, 0, 255))], angle=45.0)
    img_d = grad_d.render((100, 100))
    assert img_d[0, 0, 0] > 240
    assert img_d[99, 99, 2] > 240


def test_gradient_radial_center_and_edge():
    """Valida que Gradient.radial interpola do centro ate a borda."""
    grad = Gradient.radial(
        [(0.0, (255, 255, 0, 255)), (1.0, (0, 0, 0, 255))],
        center=(0.5, 0.5),
        radius=0.5,
    )
    img = grad.render((81, 81))

    assert grad.kind == GradientKind.RADIAL
    assert img[40, 40, 0] > 240
    assert img[40, 40, 1] > 240
    assert img[0, 40, 0] < 15


@pytest.mark.parametrize(
    "fmt",
    [
        pytest.param(ImageFormat.RGBA, id="rgba"),
        pytest.param(ImageFormat.BGRA, id="bgra"),
        pytest.param(ImageFormat.PRGBA, id="prgba"),
        pytest.param(ImageFormat.GRAY_ALPHA, id="gray-alpha"),
    ],
)
def test_gradient_render_formats(fmt):
    """Valida renderizacao de Gradient em RGBA, BGRA, PRGBA e GRAY_ALPHA."""
    grad = Gradient.linear([(0.0, (255, 0, 0, 255)), (1.0, (0, 255, 0, 255))])
    img = grad.render((40, 20), format=fmt)

    assert img.format == fmt
    assert img.size == (40, 20)


@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param(np.dtype(np.uint8), id="uint8"),
        pytest.param(np.dtype(np.uint16), id="uint16"),
        pytest.param(np.dtype(np.float32), id="float32"),
    ],
)
def test_gradient_render_multi_dtype(dtype):
    """Valida renderizacao de Gradient preservando uint8, uint16 e float32."""
    grad = Gradient.linear([(0.0, (255, 0, 0, 255)), (1.0, (0, 0, 255, 255))])
    img = grad.render((40, 10), dtype=dtype)
    max_val = dtype_max_value(dtype)

    assert img.dtype == dtype
    assert img[5, 0, 0] == pytest.approx(max_val, rel=0.05)


def test_gradient_overlay_effect_preserves_alpha_and_handles_noop():
    """Valida GradientOverlayEffect em source-atop preservando canal alfa e no-op quando invisivel."""
    src = make_alpha_square(size=40, rect=(10, 10, 20, 20))
    grad = Gradient.linear([(0.0, (255, 0, 0, 255)), (1.0, (0, 0, 255, 255))])
    effect = GradientOverlayEffect(grad, opacity=1.0)

    out = effect.apply(src, IDENTITY)
    assert out[0, 0, 3] == 0
    assert out[20, 10, 0] > out[20, 10, 2]
    assert out[20, 29, 2] > out[20, 29, 0]

    hidden = GradientOverlayEffect(grad, visible=False)
    assert hidden.get_padding() == (0, 0, 0, 0)
    assert hidden.apply(src, IDENTITY) is src


def test_gradient_overlay_on_text_layer_and_cache_invalidation():
    """Valida GradientOverlayEffect em TextLayer com invalidacao no LayerCache ao alterar gradiente."""
    canvas = Canvas.from_size(180, 90)
    text = TextLayer("AB", font_size=48, color=(255, 255, 255, 255))
    text.transform.translate(20, 20)
    grad = Gradient.linear([(0.0, (255, 0, 0)), (1.0, (255, 255, 0))])
    overlay = GradientOverlayEffect(grad)
    text.effects.add(overlay)

    cache = LayerCache()
    cache.register(text)
    renderer = CanvasRender()

    first = renderer.render_scene([text], canvas, cache=cache)
    red_count = np.count_nonzero((first[..., 0] > 180) & (first[..., 2] < 60))
    assert red_count > 20

    overlay.gradient = Gradient.linear([(0.0, (0, 0, 255)), (1.0, (0, 255, 255))])
    second = renderer.render_scene([text], canvas, cache=cache)
    blue_count = np.count_nonzero((second[..., 2] > 180) & (second[..., 0] < 60))
    assert blue_count > 20


def test_reactive_document_undo_redo_gradient_overlay():
    """Valida Undo e Redo ao mutar propriedades de GradientOverlayEffect e Gradient."""
    doc = Document("GradDoc", 100, 100, history=True)
    layer = doc.add(Layer(make_alpha_square(size=20, rect=(0, 0, 20, 20)), name="Sq"))
    grad = Gradient.linear([(0.0, (255, 0, 0)), (1.0, (0, 0, 255))], angle=0.0)
    layer.effects.add(GradientOverlayEffect(grad, opacity=1.0))

    proxy_eff = layer.effects[0]
    proxy_eff.opacity = 0.25  # type: ignore[attr-defined]
    assert proxy_eff.opacity == 0.25  # type: ignore[attr-defined]

    assert doc.history is not None
    doc.history.undo()
    assert proxy_eff.opacity == 1.0  # type: ignore[attr-defined]
    doc.history.redo()
    assert proxy_eff.opacity == 0.25  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    "grad",
    [
        pytest.param(
            Gradient.linear([(0.0, (255, 0, 0, 255)), (1.0, (0, 0, 255, 128))], angle=35.0),
            id="linear_35deg",
        ),
        pytest.param(
            Gradient.radial(
                [(0.0, (255, 255, 0, 255)), (1.0, (0, 128, 255, 0))],
                center=(0.3, 0.7),
                radius=0.6,
            ),
            id="radial_offset",
        ),
    ],
)
def test_gradient_sample_rgba_float_roi_matches_full_slice(grad: Gradient):
    """Valida que sample_rgba_float com roi produz resultado bit-a-bit identico ao recorte completo."""
    full_rgb, full_a = grad.sample_rgba_float(120, 80)
    roi_rgb, roi_a = grad.sample_rgba_float(120, 80, roi=(25, 15, 40, 30))

    np.testing.assert_array_equal(roi_rgb, full_rgb[15:45, 25:65])
    np.testing.assert_array_equal(roi_a, full_a[15:45, 25:65])


def test_gradient_is_hashable():
    """Valida que Gradient implementa __hash__ consistente com __eq__."""
    g1 = Gradient.linear([(0.0, (255, 0, 0)), (1.0, (0, 0, 255))], angle=45.0)
    g2 = Gradient.linear([(0.0, (255, 0, 0)), (1.0, (0, 0, 255))], angle=45.0)

    assert g1 == g2
    assert hash(g1) == hash(g2)
    assert len({g1, g2}) == 1


def test_gradient_accepts_iterator_stops_and_rejects_non_finite_params():
    """Valida que Gradient aceita iteradores de stops e rejeita NaN/Inf nos parametros."""
    gen = ((t, (255, 0, 0)) for t in (0.0, 1.0))
    grad = Gradient.linear(gen, angle=15.0)
    assert len(grad.stops) == 2

    with pytest.raises(ValueError, match="finite"):
        Gradient.linear([(float("nan"), (255, 0, 0)), (1.0, (0, 0, 255))])
    with pytest.raises(ValueError, match="finite"):
        Gradient.linear([(0.0, (255, 0, 0)), (1.0, (0, 0, 255))], angle=float("inf"))
    with pytest.raises(ValueError, match="finite"):
        Gradient.radial([(0.0, (0, 0, 0)), (1.0, (255, 255, 255))], center=(float("nan"), 0.5))
    with pytest.raises(ValueError, match="finite"):
        Gradient.radial([(0.0, (0, 0, 0)), (1.0, (255, 255, 255))], radius=float("inf"))
