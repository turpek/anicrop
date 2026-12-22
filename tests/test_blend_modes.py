from __future__ import annotations

import numpy as np
import pytest

from anicrop import (
    BlendMode,
    Canvas,
    CanvasRender,
    GroupLayer,
    Image,
    ImageFormat,
    Layer,
    Region,
)
from anicrop.blend import (
    _HAS_CY_BLEND,
    BLEND_MODE,
    _add_fn,
    _blend_separable_numpy,
    _color_burn_fn,
    _color_dodge_fn,
    _cy_blend_separable,
    _darken_fn,
    _difference_fn,
    _hard_light_fn,
    _lighten_fn,
    _overlay_fn,
    _screen_fn,
    _soft_light_fn,
)
from anicrop.color import dtype_max_value

MODE_FORMULAS = [
    (BlendMode.SCREEN, _screen_fn),
    (BlendMode.OVERLAY, _overlay_fn),
    (BlendMode.SOFT_LIGHT, _soft_light_fn),
    (BlendMode.HARD_LIGHT, _hard_light_fn),
    (BlendMode.DARKEN, _darken_fn),
    (BlendMode.LIGHTEN, _lighten_fn),
    (BlendMode.COLOR_DODGE, _color_dodge_fn),
    (BlendMode.COLOR_BURN, _color_burn_fn),
    (BlendMode.DIFFERENCE, _difference_fn),
    (BlendMode.ADD, _add_fn),
]

NEW_MODES = [
    BlendMode.SCREEN,
    BlendMode.OVERLAY,
    BlendMode.SOFT_LIGHT,
    BlendMode.HARD_LIGHT,
    BlendMode.DARKEN,
    BlendMode.LIGHTEN,
    BlendMode.COLOR_DODGE,
    BlendMode.COLOR_BURN,
    BlendMode.DIFFERENCE,
    BlendMode.ADD,
]


def make_solid(
    color: tuple[int, int, int, int],
    fmt: ImageFormat = ImageFormat.RGBA,
    dtype: np.dtype = np.dtype(np.uint8),
    size: int = 8,
) -> Image:
    """Cria uma imagem sólida com cor, formato e dtype especificados."""
    return Image.new((size, size), ImageFormat.RGBA, color=color, dtype=np.uint8).to_format(
        fmt
    ).to_dtype(dtype)


@pytest.mark.parametrize(
    "mode, base_rgb, over_rgb, expected_rgb",
    [
        pytest.param(BlendMode.SCREEN, (128, 64, 0), (128, 128, 255), (192, 160, 255), id="screen"),
        pytest.param(BlendMode.OVERLAY, (64, 192, 128), (128, 128, 128), (64, 192, 128), id="overlay-mid"),
        pytest.param(BlendMode.HARD_LIGHT, (128, 128, 128), (64, 192, 128), (64, 192, 128), id="hard-light-mid"),
        pytest.param(BlendMode.SOFT_LIGHT, (128, 128, 128), (128, 128, 128), (128, 128, 128), id="soft-light-mid"),
        pytest.param(BlendMode.DARKEN, (200, 50, 120), (100, 180, 120), (100, 50, 120), id="darken"),
        pytest.param(BlendMode.LIGHTEN, (200, 50, 120), (100, 180, 120), (200, 180, 120), id="lighten"),
        pytest.param(BlendMode.COLOR_DODGE, (0, 128, 200), (255, 128, 255), (0, 255, 255), id="color-dodge"),
        pytest.param(BlendMode.COLOR_BURN, (255, 128, 50), (0, 128, 0), (255, 1, 0), id="color-burn"),
        pytest.param(BlendMode.DIFFERENCE, (200, 50, 120), (100, 180, 120), (100, 130, 0), id="difference"),
        pytest.param(BlendMode.ADD, (200, 50, 120), (100, 180, 50), (255, 230, 170), id="add"),
    ],
)
def test_classic_blend_modes_exact_math_rgba(mode, base_rgb, over_rgb, expected_rgb):
    """Valida a matematica W3C exata de cada novo BlendMode em RGBA opaco."""
    base = make_solid((*base_rgb, 255))
    overlay = make_solid((*over_rgb, 255))

    BLEND_MODE[mode](base, overlay, 1.0)
    actual = tuple(int(v) for v in base[4, 4, :3])

    assert actual == pytest.approx(expected_rgb, abs=2)
    assert int(base[4, 4, 3]) == 255


@pytest.mark.parametrize("mode", NEW_MODES, ids=lambda m: m.value)
def test_blend_modes_noop_when_zero_opacity_or_transparent_overlay(mode):
    """Valida que opacidade zero ou overlay transparente preservam a base intacta."""
    base = make_solid((120, 80, 40, 255))
    overlay_opaque = make_solid((255, 255, 255, 255))
    overlay_trans = make_solid((255, 255, 255, 0))

    BLEND_MODE[mode](base, overlay_opaque, 0.0)
    assert tuple(base[2, 2]) == (120, 80, 40, 255)

    BLEND_MODE[mode](base, overlay_trans, 1.0)
    assert tuple(base[2, 2]) == (120, 80, 40, 255)


@pytest.mark.parametrize("mode", NEW_MODES, ids=lambda m: m.value)
def test_blend_modes_partial_opacity_and_opaque_rgb_base(mode):
    """Valida composicao com opacidade 0.5 sobre fundo opaco RGB sem gerar NaN."""
    base = make_solid((100, 150, 200, 255), fmt=ImageFormat.RGB)
    overlay = make_solid((200, 100, 50, 255), fmt=ImageFormat.RGBA)

    BLEND_MODE[mode](base, overlay, 0.5)
    assert base.format == ImageFormat.RGB
    assert np.all(np.isfinite(base[...]))


@pytest.mark.parametrize(
    "fmt",
    [
        pytest.param(ImageFormat.BGRA, id="bgra"),
        pytest.param(ImageFormat.PRGBA, id="prgba"),
        pytest.param(ImageFormat.GRAY_ALPHA, id="gray-alpha"),
    ],
)
def test_blend_modes_support_bgra_prgba_and_gray_alpha(fmt):
    """Valida suporte a BGRA, PRGBA e GRAY_ALPHA nos novos modos separaveis."""
    base = make_solid((100, 120, 140, 255), fmt=fmt)
    overlay = make_solid((180, 80, 60, 200), fmt=fmt)

    BLEND_MODE[BlendMode.SCREEN](base, overlay, 1.0)
    assert base.format == fmt
    assert np.all(np.isfinite(base[...]))


@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param(np.dtype(np.uint8), id="uint8"),
        pytest.param(np.dtype(np.uint16), id="uint16"),
        pytest.param(np.dtype(np.float32), id="float32"),
    ],
)
def test_blend_modes_preserve_multi_dtype(dtype):
    """Valida consistencia multi-dtype em uint8, uint16 e float32."""
    base = make_solid((128, 64, 0, 255), dtype=dtype)
    overlay = make_solid((128, 128, 255, 255), dtype=dtype)
    max_val = dtype_max_value(dtype)

    BLEND_MODE[BlendMode.SCREEN](base, overlay, 1.0)
    assert base.dtype == dtype
    assert float(base[4, 4, 2]) == pytest.approx(max_val, rel=0.01, abs=1.0)


def test_blend_modes_in_render_scene_layer_edit_and_group():
    """Valida integracao de BlendMode em Layer, EditLayer e GroupLayer no CanvasRender."""
    canvas = Canvas.from_size(32, 32, bg_color=(100, 100, 100, 255))
    layer = Layer(make_solid((80, 80, 80, 255), size=32), blend_mode=BlendMode.ADD)
    layer.add_edit(
        make_solid((40, 40, 40, 255), size=32),
        Region.from_size(32, 32),
        blend_mode=BlendMode.ADD,
    )

    group = GroupLayer(name="BlendGroup", blend_mode=BlendMode.DIFFERENCE)
    group.append(layer)

    rendered = CanvasRender().render_scene([group], canvas)
    assert tuple(rendered[16, 16, :3]) == pytest.approx((20, 20, 20), abs=2)


def make_random_pair(
    base_fmt: ImageFormat,
    over_fmt: ImageFormat,
    dtype: np.dtype,
    scale: float,
    seed: int = 42,
    size: int = 16,
) -> tuple[Image, Image]:
    """Gera par deterministico de imagens aleatorias com extremos 0 e maximo incluidos."""
    rng = np.random.default_rng(seed)
    b_ch = base_fmt.channels
    o_ch = over_fmt.channels
    b_arr = (rng.random((size, size, b_ch)) * scale).astype(dtype)
    o_arr = (rng.random((size, size, o_ch)) * scale).astype(dtype)
    b_arr[0, 0, :] = 0
    b_arr[0, 1, :] = scale
    o_arr[0, 0, :] = scale
    o_arr[0, 1, :] = 0
    return Image(b_arr, base_fmt), Image(o_arr, over_fmt)


@pytest.mark.skipif(not _HAS_CY_BLEND, reason="Extensao nativa Cython nao compilada")
def test_native_blend_separable_is_loaded():
    """Valida que o kernel nativo Cython blend_separable esta carregado."""
    assert _cy_blend_separable is not None


@pytest.mark.skipif(not _HAS_CY_BLEND, reason="Extensao nativa Cython nao compilada")
@pytest.mark.parametrize("opacity", [0.5, 1.0], ids=["op-0.5", "op-1.0"])
@pytest.mark.parametrize(
    ("mode", "formula"),
    MODE_FORMULAS,
    ids=[m.value for m, _ in MODE_FORMULAS],
)
def test_cython_vs_numpy_parity_u8_all_modes(mode, formula, opacity):
    """Valida paridade entre Cython e NumPy em uint8 RGBA para todos os 10 novos modos."""
    base_cy, over = make_random_pair(
        ImageFormat.RGBA, ImageFormat.RGBA, np.dtype(np.uint8), 255.0
    )
    base_np = Image(base_cy[...].copy(), ImageFormat.RGBA)

    BLEND_MODE[mode](base_cy, over, opacity)
    _blend_separable_numpy(base_np, over, opacity, formula)

    max_diff = int(
        np.max(np.abs(base_cy[...].astype(np.int16) - base_np[...].astype(np.int16)))
    )
    assert max_diff <= 1


@pytest.mark.skipif(not _HAS_CY_BLEND, reason="Extensao nativa Cython nao compilada")
@pytest.mark.parametrize(
    ("mode", "formula"),
    [
        pytest.param(BlendMode.OVERLAY, _overlay_fn, id="overlay"),
        pytest.param(BlendMode.SOFT_LIGHT, _soft_light_fn, id="soft-light"),
    ],
)
@pytest.mark.parametrize(
    ("base_fmt", "over_fmt"),
    [
        pytest.param(ImageFormat.RGB, ImageFormat.RGBA, id="rgb-rgba"),
        pytest.param(ImageFormat.GRAY, ImageFormat.GRAY, id="gray-gray"),
        pytest.param(ImageFormat.GRAY_ALPHA, ImageFormat.GRAY_ALPHA, id="graya-graya"),
        pytest.param(ImageFormat.GRAY, ImageFormat.RGBA, id="gray-rgba"),
        pytest.param(ImageFormat.RGBA, ImageFormat.GRAY, id="rgba-gray"),
        pytest.param(ImageFormat.BGRA, ImageFormat.BGRA, id="bgra-bgra"),
    ],
)
def test_cython_vs_numpy_parity_formats(base_fmt, over_fmt, mode, formula):
    """Valida paridade entre Cython e NumPy em combinacoes de formatos uint8."""
    base_cy, over = make_random_pair(base_fmt, over_fmt, np.dtype(np.uint8), 255.0)
    base_np = Image(base_cy[...].copy(), base_fmt)

    BLEND_MODE[mode](base_cy, over, 0.75)
    _blend_separable_numpy(base_np, over, 0.75, formula)

    max_diff = int(
        np.max(np.abs(base_cy[...].astype(np.int16) - base_np[...].astype(np.int16)))
    )
    assert max_diff <= 1


@pytest.mark.skipif(not _HAS_CY_BLEND, reason="Extensao nativa Cython nao compilada")
@pytest.mark.parametrize(
    ("dtype", "scale", "atol"),
    [
        pytest.param(np.dtype(np.uint16), 65535.0, 2.0, id="uint16"),
        pytest.param(np.dtype(np.float32), 1.0, 1e-4, id="float32"),
    ],
)
@pytest.mark.parametrize(
    ("mode", "formula"),
    MODE_FORMULAS,
    ids=[m.value for m, _ in MODE_FORMULAS],
)
def test_cython_vs_numpy_parity_u16_and_f32(mode, formula, dtype, scale, atol):
    """Valida paridade entre Cython e NumPy em uint16 e float32 para todos os 10 modos."""
    base_cy, over = make_random_pair(
        ImageFormat.RGBA, ImageFormat.RGBA, dtype, scale, seed=77
    )
    base_np = Image(base_cy[...].copy(), ImageFormat.RGBA)

    BLEND_MODE[mode](base_cy, over, 0.7)
    _blend_separable_numpy(base_np, over, 0.7, formula)

    np.testing.assert_allclose(base_cy[...], base_np[...], atol=atol)


@pytest.mark.skipif(not _HAS_CY_BLEND, reason="Extensao nativa Cython nao compilada")
def test_native_blend_separable_rejects_invalid_mode_and_non_contiguous():
    """Valida que blend_separable rejeita mode_id invalido e buffers nao contiguos."""
    arr = np.zeros((4, 8, 4), dtype=np.uint8)
    with pytest.raises(ValueError, match="mode_id"):
        _cy_blend_separable(arr, arr, -1, 1.0)
    with pytest.raises(ValueError, match="mode_id"):
        _cy_blend_separable(arr, arr, 10, 1.0)
    with pytest.raises(ValueError, match="contíguo por linha"):
        _cy_blend_separable(arr[:, ::2, :], arr[:, ::2, :], 0, 1.0)


def test_blend_separable_harmonizes_rgba_with_bgra_channel_order():
    """Valida que blend separavel converte BGRA sobre RGBA sem trocar canais R e B."""
    base = Image(np.full((4, 4, 4), [0, 0, 0, 255], dtype=np.uint8), ImageFormat.RGBA)
    # Vermelho puro em BGRA: B=0, G=0, R=255, A=255
    overlay_bgra = Image(
        np.full((4, 4, 4), [0, 0, 255, 255], dtype=np.uint8), ImageFormat.BGRA
    )

    BLEND_MODE[BlendMode.SCREEN](base, overlay_bgra, 1.0)

    np.testing.assert_array_equal(base[0, 0], [255, 0, 0, 255])


def test_blend_separable_clamps_opacity_above_one():
    """Valida que opacity > 1.0 em blend separavel e clampada a 1.0."""
    base_1 = Image(np.full((4, 4, 4), [100, 100, 100, 255], dtype=np.uint8), ImageFormat.RGBA)
    base_2 = Image(base_1[...].copy(), ImageFormat.RGBA)
    over = Image(np.full((4, 4, 4), [200, 50, 20, 128], dtype=np.uint8), ImageFormat.RGBA)

    BLEND_MODE[BlendMode.SCREEN](base_1, over, 1.0)
    BLEND_MODE[BlendMode.SCREEN](base_2, over, 3.5)

    np.testing.assert_array_equal(base_1[...], base_2[...])
