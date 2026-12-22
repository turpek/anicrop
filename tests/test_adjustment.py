from __future__ import annotations

import numpy as np
import pytest

from anicrop import (
    BoundEffect,
    BrightnessContrastEffect,
    CanvasRender,
    ColorBalanceEffect,
    CurvesEffect,
    Document,
    ExposureEffect,
    HueSaturationEffect,
    Image,
    ImageFormat,
    InvertEffect,
    Layer,
    LayerCache,
    LevelsEffect,
    Region,
    SharpenEffect,
    ThresholdEffect,
)
from anicrop.color import dtype_max_value
from anicrop.interfaces.cache import Cacheable

IDENTITY = np.identity(3, dtype=np.float64)


def make_rgb_patch(
    color: tuple[int, int, int, int] = (128, 128, 128, 255),
    size: int = 16,
    fmt: ImageFormat = ImageFormat.RGBA,
    dtype: np.dtype = np.dtype(np.uint8),
) -> Image:
    """Cria imagem sólida com cor, formato e dtype especificados."""
    base = Image.new((size, size), ImageFormat.RGBA, color=color, dtype=np.uint8)
    return base.to_format(fmt).to_dtype(dtype)


def make_step_edge_image(size: int = 32, fmt: ImageFormat = ImageFormat.RGBA) -> Image:
    """Cria imagem com borda vertical abrupta (escuro à esquerda, claro à direita)."""
    arr = np.zeros((size, size, 4), dtype=np.uint8)
    arr[:, : size // 2] = (60, 60, 60, 255)
    arr[:, size // 2:] = (200, 200, 200, 255)
    return Image(arr, ImageFormat.RGBA).to_format(fmt)


@pytest.mark.parametrize(
    "effect",
    [
        pytest.param(BrightnessContrastEffect(), id="brightness-contrast"),
        pytest.param(ExposureEffect(), id="exposure"),
        pytest.param(HueSaturationEffect(), id="hue-saturation"),
        pytest.param(LevelsEffect(), id="levels"),
        pytest.param(CurvesEffect(), id="curves"),
        pytest.param(ColorBalanceEffect(), id="color-balance"),
        pytest.param(SharpenEffect(amount=0.0), id="sharpen-zero"),
        pytest.param(InvertEffect(strength=0.0), id="invert-zero"),
        pytest.param(BrightnessContrastEffect(brightness=0.3, visible=False), id="invisible"),
    ],
)
def test_adjustments_cacheable_zero_padding_and_noop(effect):
    """Valida protocolo Cacheable, padding zero e no-op em parametros neutros ou invisivel."""
    src = make_rgb_patch()
    assert isinstance(effect, Cacheable)
    assert effect.get_padding() == (0, 0, 0, 0)
    assert effect.apply(src, IDENTITY) is src


def test_brightness_contrast_shifts_and_expands_tones():
    """Valida que brilho positivo clareia e contraste maior afasta valores do meio-tom."""
    src = make_rgb_patch(color=(100, 100, 100, 180))
    bright = BrightnessContrastEffect(brightness=0.2, contrast=1.0).apply(src, IDENTITY)
    contrasted = BrightnessContrastEffect(brightness=0.0, contrast=2.0).apply(src, IDENTITY)

    assert bright[8, 8, 0] > 140
    assert bright[8, 8, 3] == 180
    assert contrasted[8, 8, 0] < 100


def test_exposure_doubles_intensity_per_stop():
    """Valida que +1 EV dobra a intensidade linear e -1 EV reduz pela metade."""
    src = make_rgb_patch(color=(64, 64, 64, 255))
    plus = ExposureEffect(exposure=1.0).apply(src, IDENTITY)
    minus = ExposureEffect(exposure=-1.0).apply(src, IDENTITY)

    assert plus[8, 8, 0] == pytest.approx(128, abs=2)
    assert minus[8, 8, 0] == pytest.approx(32, abs=2)


def test_hue_saturation_rotates_hue_and_desaturates():
    """Valida rotacao de matiz (+120 graus: vermelho -> verde) e dessaturacao total."""
    red = make_rgb_patch(color=(255, 0, 0, 255))
    green = HueSaturationEffect(hue=120.0).apply(red, IDENTITY)
    gray = HueSaturationEffect(saturation=-1.0).apply(red, IDENTITY)

    assert green[8, 8, 1] > 240
    assert green[8, 8, 0] < 15
    assert gray[8, 8, 0] == gray[8, 8, 1] == gray[8, 8, 2]


def test_hue_saturation_respects_bgra_channel_order():
    """Valida que HueSaturationEffect gira matiz corretamente em formato BGRA."""
    red_bgra = make_rgb_patch(color=(255, 0, 0, 255), fmt=ImageFormat.BGRA)
    green_bgra = HueSaturationEffect(hue=120.0).apply(red_bgra, IDENTITY)

    assert green_bgra.format == ImageFormat.BGRA
    assert green_bgra[8, 8, 1] > 240
    assert green_bgra[8, 8, 2] < 15


def test_levels_remaps_input_and_output_range():
    """Valida remapeamento de niveis preto/branco e rejeicao de intervalo invalido."""
    src = make_rgb_patch(color=(128, 128, 128, 255))
    out = LevelsEffect(in_black=0.25, in_white=0.75).apply(src, IDENTITY)
    assert int(out[8, 8, 0]) == pytest.approx(128, abs=3)

    dark = make_rgb_patch(color=(40, 40, 40, 255))
    clamped = LevelsEffect(in_black=0.25, in_white=0.75).apply(dark, IDENTITY)
    assert clamped[8, 8, 0] == 0

    with pytest.raises(ValueError, match="in_white"):
        LevelsEffect(in_black=0.7, in_white=0.3)


def test_curves_identity_and_s_curve_contrast():
    """Valida curva identidade preservando pixels e curva em S aumentando contraste."""
    src = make_rgb_patch(color=(180, 75, 128, 255))
    ident = CurvesEffect(rgb=[(0.0, 0.0), (0.5, 0.5), (1.0, 1.0)]).apply(src, IDENTITY)
    assert np.allclose(ident[8, 8], src[8, 8], atol=1)

    s_curve = CurvesEffect(
        rgb=[(0.0, 0.0), (0.25, 0.12), (0.5, 0.5), (0.75, 0.88), (1.0, 1.0)]
    ).apply(src, IDENTITY)
    assert s_curve[8, 8, 0] > src[8, 8, 0]
    assert s_curve[8, 8, 1] < src[8, 8, 1]


def test_color_balance_warms_midtones_and_respects_bgra():
    """Valida que ColorBalanceEffect aquece meios-tons e preserva ordem BGRA."""
    src_rgba = make_rgb_patch(color=(128, 128, 128, 255), fmt=ImageFormat.RGBA)
    warm_rgba = ColorBalanceEffect(midtones=(0.6, 0.0, -0.6)).apply(src_rgba, IDENTITY)
    assert warm_rgba[8, 8, 0] > warm_rgba[8, 8, 2]

    src_bgra = make_rgb_patch(color=(128, 128, 128, 255), fmt=ImageFormat.BGRA)
    warm_bgra = ColorBalanceEffect(midtones=(0.6, 0.0, -0.6)).apply(src_bgra, IDENTITY)
    assert warm_bgra[8, 8, 2] > warm_bgra[8, 8, 0]


def test_sharpen_enhances_step_edge_including_gray():
    """Valida que SharpenEffect realca borda abrupta em RGBA e GRAY."""
    edge_rgba = make_step_edge_image(size=32, fmt=ImageFormat.RGBA)
    sharp_rgba = SharpenEffect(amount=1.5, radius=1.5).apply(edge_rgba, IDENTITY)
    assert sharp_rgba[16, 16, 0] > edge_rgba[16, 16, 0]
    assert sharp_rgba[16, 15, 0] < edge_rgba[16, 15, 0]

    edge_gray = make_step_edge_image(size=32, fmt=ImageFormat.GRAY)
    sharp_gray = SharpenEffect(amount=1.5, radius=1.5).apply(edge_gray, IDENTITY)
    assert sharp_gray.format == ImageFormat.GRAY
    assert sharp_gray[16, 16, 0] > edge_gray[16, 16, 0]


def test_invert_and_threshold_preserve_alpha():
    """Valida inversao e binarizacao preservando o canal alfa original."""
    src = make_rgb_patch(color=(200, 50, 100, 140))
    inv = InvertEffect(strength=1.0).apply(src, IDENTITY)
    assert tuple(inv[8, 8]) == (55, 205, 155, 140)

    thr_high = ThresholdEffect(level=0.3).apply(src, IDENTITY)
    thr_low = ThresholdEffect(level=0.8).apply(src, IDENTITY)
    assert tuple(thr_high[8, 8]) == (255, 255, 255, 140)
    assert tuple(thr_low[8, 8]) == (0, 0, 0, 140)


@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param(np.dtype(np.uint8), id="uint8"),
        pytest.param(np.dtype(np.uint16), id="uint16"),
        pytest.param(np.dtype(np.float32), id="float32"),
    ],
)
def test_adjustments_preserve_multi_dtype(dtype):
    """Valida consistencia multi-dtype em uint8, uint16 e float32."""
    src = make_rgb_patch(color=(200, 100, 50, 255), dtype=dtype)
    max_val = dtype_max_value(dtype)

    inv = InvertEffect().apply(src, IDENTITY)
    bc = BrightnessContrastEffect(brightness=0.1).apply(src, IDENTITY)
    sharp = SharpenEffect(amount=0.8, radius=1.0).apply(src, IDENTITY)

    assert inv.dtype == dtype
    assert bc.dtype == dtype
    assert sharp.dtype == dtype
    assert inv[8, 8, 0] == pytest.approx((55 / 255.0) * max_val, rel=0.02, abs=1.0)


def test_adjustment_layer_cache_bound_mask_and_undo_redo():
    """Valida integracao com LayerCache, BoundEffect com mascara e Undo/Redo no Document."""
    doc = Document("AdjDoc", 64, 64, history=True)
    layer = doc.add(Layer(make_rgb_patch(color=(100, 100, 100, 255), size=40), name="Base"))
    layer.transform.translate(12, 12)
    mask_img = Image.new((20, 40), ImageFormat.GRAY, color=255)
    mask = layer.set_mask(mask_img, Region.from_rect(12, 12, 20, 40))

    bc = BrightnessContrastEffect(brightness=0.3)
    layer.effects.add(BoundEffect.from_layer(layer, bc, mask=mask))

    cache = LayerCache()
    cache.register(layer)
    renderer = CanvasRender()

    first = renderer.render_scene([layer], doc.canvas, cache=cache)
    assert first[32, 20, 0] > 150

    proxy_bound = layer.effects[0]
    proxy_bound.effect.brightness = -0.3  # type: ignore[attr-defined]
    second = renderer.render_scene([layer], doc.canvas, cache=cache)
    assert second[32, 20, 0] < 80

    assert doc.history is not None
    doc.history.undo()
    assert proxy_bound.effect.brightness == pytest.approx(0.3)  # type: ignore[attr-defined]
    doc.history.redo()
    assert proxy_bound.effect.brightness == pytest.approx(-0.3)  # type: ignore[attr-defined]


def test_exposure_effect_recovers_hdr_float32_and_clamps_extreme_values():
    """Valida que ExposureEffect preserva/recupera valores HDR > 1 em float32 e clampa exposure extremo."""
    hdr = Image(
        np.full((8, 8, 4), [2.0, 4.0, 0.5, 1.0], dtype=np.float32), ImageFormat.RGBA
    )
    out = ExposureEffect(exposure=-1.0).apply(hdr, IDENTITY)

    assert out.dtype == np.float32
    assert float(out[4, 4, 0]) == pytest.approx(1.0, abs=1e-5)
    assert float(out[4, 4, 1]) == pytest.approx(2.0, abs=1e-5)

    extreme = ExposureEffect(exposure=2000.0)
    assert extreme.exposure == 16.0
    safe_out = extreme.apply(hdr, IDENTITY)
    assert np.all(np.isfinite(safe_out[...]))


def test_sharpen_effect_avoids_transparent_border_halo_and_caps_sigma():
    """Valida que SharpenEffect nao cria halo escuro em borda transparente e limita sigma em zoom alto."""
    arr = np.zeros((20, 20, 4), dtype=np.uint8)
    arr[5:15, 5:15] = [200, 200, 200, 255]
    img = Image(arr, ImageFormat.RGBA)

    out = SharpenEffect(amount=1.0, radius=2.0).apply(img, IDENTITY)

    # Interior uniforme cercado por pixels transparentes (RGB=0, A=0) nao deve gerar halo claro/escuro
    np.testing.assert_array_equal(out[5, 5, :3], [200, 200, 200])

    huge_scale = np.diag([500.0, 500.0, 1.0])
    out_scaled = SharpenEffect(amount=0.5, radius=10.0).apply(img, huge_scale)
    assert out_scaled.size == (20, 20)
