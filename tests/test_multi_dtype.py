from __future__ import annotations

import cv2
import numpy as np
import pytest

from anicrop.blend import (
    _blend_multiply_numpy,
    blend_clip,
    blend_normal,
    blend_normal_linear,
    solid_fill,
)
from anicrop.canvas import Canvas
from anicrop.color import convert_image_format
from anicrop.config import config
from anicrop.enums import ImageFormat
from anicrop.filter import BlurFilter
from anicrop.image import Image
from anicrop.interfaces.io import SaveOptions
from anicrop.io.opencv import OpenCVBackend
from anicrop.layer import Layer
from anicrop.render import CanvasRender


@pytest.fixture(autouse=True)
def reset_config():
    """Garante a restauração do config antes e depois de cada teste."""
    config.reset()
    yield
    config.reset()


def test_config_dtype_default_is_uint8():
    """Valida que o dtype padrão do config é uint8."""
    assert config.dtype == np.uint8


@pytest.mark.parametrize(
    "input_val,expected",
    [
        (np.uint8, np.uint8),
        ("uint8", np.uint8),
        (np.uint16, np.uint16),
        ("uint16", np.uint16),
        (np.float32, np.float32),
        ("float32", np.float32),
    ],
    ids=["u8_type", "u8_str", "u16_type", "u16_str", "f32_type", "f32_str"],
)
def test_config_dtype_setter_valid(input_val, expected):
    """Valida a atribuição de dtypes suportados no config."""
    config.dtype = input_val
    assert config.dtype == expected


def test_config_dtype_setter_invalid_raises():
    """Valida que dtypes não suportados levantam ValueError."""
    with pytest.raises(ValueError, match="dtype não suportado"):
        config.dtype = np.int64


def test_config_dtype_scoped_context():
    """Valida o override temporário do dtype via context manager."""
    with config(dtype=np.uint16):
        assert config.dtype == np.uint16
    assert config.dtype == np.uint8


def test_image_to_dtype_u8_to_u16():
    """Valida a conversão e escala correta de uint8 para uint16."""
    img_u8 = Image(np.array([[[0, 128, 255, 255]]], dtype=np.uint8), ImageFormat.RGBA)
    img_u16 = img_u8.to_dtype(np.uint16)

    assert img_u16.dtype == np.uint16
    assert img_u16[0, 0, 0] == 0
    assert img_u16[0, 0, 3] == 65535


def test_image_to_dtype_u16_to_u8():
    """Valida a conversão e escala correta de uint16 para uint8."""
    img_u16 = Image(np.array([[[0, 32768, 65535, 65535]]], dtype=np.uint16), ImageFormat.RGBA)
    img_u8 = img_u16.to_dtype(np.uint8)

    assert img_u8.dtype == np.uint8
    assert img_u8[0, 0, 0] == 0
    assert img_u8[0, 0, 3] == 255


def test_image_to_uint8_shortcut():
    """Valida o método de conveniência to_uint8 em imagem uint16."""
    img_u16 = Image(np.full((4, 4, 3), 65535, dtype=np.uint16), ImageFormat.RGB)
    img_u8 = img_u16.to_uint8()

    assert img_u8.dtype == np.uint8
    assert np.all(img_u8[...] == 255)


def test_canvas_inherits_config_dtype_by_default():
    """Valida que o Canvas herda o dtype do config na sua instanciação."""
    canvas_default = Canvas.from_size(100, 100)
    assert canvas_default.dtype == np.uint8

    with config(dtype=np.uint16):
        canvas_u16 = Canvas.from_size(100, 100)
        assert canvas_u16.dtype == np.uint16


def test_canvas_explicit_dtype_overrides_config():
    """Valida que a passagem explícita de dtype no Canvas tem precedência sobre o config."""
    canvas = Canvas.from_size(100, 100, dtype=np.uint16)
    assert canvas.dtype == np.uint16


def test_solid_fill_u16():
    """Valida o modo solid_fill operando nativamente em uint16."""
    base_data = np.zeros((10, 10, 4), dtype=np.uint16)
    base_data[:, :5] = [0, 0, 65535, 65535]  # Esquerda: Azul sólido 16-bit
    base = Image(base_data, ImageFormat.RGBA)

    over_data = np.full((10, 10, 4), [65535, 0, 0, 65535], dtype=np.uint16)  # Vermelho sólido
    overlay = Image(over_data, ImageFormat.RGBA)

    solid_fill(base, overlay)

    np.testing.assert_array_equal(base[5, 2], [0, 0, 65535, 65535])
    np.testing.assert_array_equal(base[5, 8], [65535, 0, 0, 65535])


def test_render_scene_u16_canvas_produces_u16_image():
    """Valida que renderizar uma cena sobre um Canvas uint16 produz uma imagem uint16."""
    canvas = Canvas.from_size(20, 20, dtype=np.uint16)
    img_data = np.full((10, 10, 4), 65535, dtype=np.uint16)
    layer = Layer(Image(img_data, ImageFormat.RGBA))

    rendered = CanvasRender().render_scene([layer], canvas)

    assert rendered.dtype == np.uint16
    assert np.all(rendered[:10, :10] == 65535)


def test_render_scene_harmonizes_u8_layer_into_u16_canvas():
    """Valida que uma camada uint8 é harmonizada sem erros ao ser desenhada em Canvas uint16."""
    canvas = Canvas.from_size(20, 20, dtype=np.uint16)
    img_u8 = np.full((10, 10, 4), 255, dtype=np.uint8)
    layer = Layer(Image(img_u8, ImageFormat.RGBA))

    rendered = CanvasRender().render_scene([layer], canvas)

    assert rendered.dtype == np.uint16
    assert np.all(rendered[:10, :10] == 65535)


def test_image_open_16bit_converts_to_default_u8(tmp_path):
    """Valida que Image.open converte PNG 16-bit para uint8 por padrão."""
    img_u16 = np.full((10, 10, 3), 65535, dtype=np.uint16)
    file_path = tmp_path / "test16.png"
    cv2.imwrite(str(file_path), img_u16)

    img = Image.open(file_path)

    assert img.dtype == np.uint8
    assert np.all(img[...] == 255)


def test_image_open_16bit_preserves_u16_when_configured(tmp_path):
    """Valida que Image.open preserva uint16 quando config.dtype == np.uint16."""
    img_u16 = np.full((10, 10, 3), 65535, dtype=np.uint16)
    file_path = tmp_path / "test16.png"
    cv2.imwrite(str(file_path), img_u16)

    with config(dtype=np.uint16):
        img = Image.open(file_path)

    assert img.dtype == np.uint16
    assert np.all(img[...] == 65535)


def test_image_open_dtype_none_preserves_native_dtype(tmp_path):
    """Valida que Image.open com dtype=None preserva o dtype nativo do arquivo."""
    img_u16 = np.full((10, 10, 3), 65535, dtype=np.uint16)
    file_path = tmp_path / "test16.png"
    cv2.imwrite(str(file_path), img_u16)

    img = Image.open(file_path, dtype=None)

    assert img.dtype == np.uint16
    assert np.all(img[...] == 65535)


@pytest.mark.parametrize(
    "dtype, max_val, half_val, atol",
    [
        pytest.param(np.uint8, 255, 128, 2, id="uint8"),
        pytest.param(np.uint16, 65535, 32768, 4, id="uint16"),
        pytest.param(np.float32, 1.0, 0.5, 1e-4, id="float32"),
    ],
)
def test_color_rgba_prgba_roundtrip_multi_dtype(dtype, max_val, half_val, atol):
    """Valida ida e volta RGBA <-> PRGBA preservando dtype e escala de pre-multiplicacao."""
    rgba = np.full((4, 4, 4), [max_val, half_val, 0, half_val], dtype=dtype)

    prgba = convert_image_format(rgba, ImageFormat.RGBA, ImageFormat.PRGBA)
    back = convert_image_format(prgba, ImageFormat.PRGBA, ImageFormat.RGBA)
    rgb = convert_image_format(prgba, ImageFormat.PRGBA, ImageFormat.RGB)
    rgbx = convert_image_format(prgba, ImageFormat.PRGBA, ImageFormat.RGBX)

    assert prgba.dtype == dtype
    assert back.dtype == dtype
    assert rgb.dtype == dtype
    assert rgbx.dtype == dtype
    np.testing.assert_allclose(prgba[0, 0, 0], half_val, atol=atol)
    np.testing.assert_allclose(back[0, 0], [max_val, half_val, 0, half_val], atol=atol)
    np.testing.assert_allclose(rgb[0, 0], [max_val, half_val, 0], atol=atol)
    np.testing.assert_allclose(rgbx[0, 0, 3], max_val, atol=atol)


@pytest.mark.parametrize(
    "src_fmt, dst_fmt",
    [
        pytest.param(ImageFormat.RGB, ImageFormat.RGBX, id="rgb_to_rgbx"),
        pytest.param(ImageFormat.RGB, ImageFormat.RGBA, id="rgb_to_rgba"),
        pytest.param(ImageFormat.RGB, ImageFormat.PRGBA, id="rgb_to_prgba"),
        pytest.param(ImageFormat.RGBX, ImageFormat.RGBA, id="rgbx_to_rgba"),
        pytest.param(ImageFormat.RGBA, ImageFormat.RGBX, id="rgba_to_rgbx"),
        pytest.param(ImageFormat.RGBX, ImageFormat.PRGBA, id="rgbx_to_prgba"),
        pytest.param(ImageFormat.BGRA, ImageFormat.RGBX, id="bgra_to_rgbx"),
        pytest.param(ImageFormat.GRAY, ImageFormat.GRAY_ALPHA, id="gray_to_gray_alpha"),
        pytest.param(ImageFormat.RGB, ImageFormat.GRAY_ALPHA, id="rgb_to_gray_alpha"),
        pytest.param(ImageFormat.BGR, ImageFormat.GRAY_ALPHA, id="bgr_to_gray_alpha"),
    ],
)
@pytest.mark.parametrize(
    "dtype, max_val",
    [
        pytest.param(np.uint16, 65535, id="uint16"),
        pytest.param(np.float32, 1.0, id="float32"),
    ],
)
def test_color_opaque_alpha_conversions_preserve_dtype(src_fmt, dst_fmt, dtype, max_val):
    """Valida que conversoes que inserem alfa opaco preservam dtype e teto correto em uint16 e float32."""
    src = np.full((4, 4, src_fmt.channels), max_val, dtype=dtype)

    out = convert_image_format(src, src_fmt, dst_fmt)

    assert out.dtype == dtype
    assert out.shape == (4, 4, dst_fmt.channels)
    np.testing.assert_allclose(out[..., -1], max_val)


@pytest.mark.parametrize(
    "src_fmt, dst_fmt",
    [
        pytest.param(ImageFormat.RGBX, ImageFormat.RGB, id="rgbx_to_rgb"),
        pytest.param(ImageFormat.GRAY_ALPHA, ImageFormat.RGBA, id="gray_alpha_to_rgba"),
        pytest.param(ImageFormat.RGBA, ImageFormat.GRAY_ALPHA, id="rgba_to_gray_alpha"),
        pytest.param(ImageFormat.GRAY_ALPHA, ImageFormat.PRGBA, id="gray_alpha_to_prgba"),
    ],
)
@pytest.mark.parametrize(
    "dtype, half_val",
    [
        pytest.param(np.uint16, 32768, id="uint16"),
        pytest.param(np.float32, 0.5, id="float32"),
    ],
)
def test_color_channel_conversions_preserve_dtype(src_fmt, dst_fmt, dtype, half_val):
    """Valida preservacao de dtype em conversoes entre GRAY_ALPHA, RGBX, RGBA e PRGBA."""
    src = np.full((4, 4, src_fmt.channels), half_val, dtype=dtype)

    out = convert_image_format(src, src_fmt, dst_fmt)

    assert out.dtype == dtype
    assert out.shape == (4, 4, dst_fmt.channels)


@pytest.mark.parametrize(
    "dtype, val, atol",
    [
        pytest.param(np.uint8, 200, 1, id="uint8"),
        pytest.param(np.uint16, 50000, 2, id="uint16"),
        pytest.param(np.float32, 0.75, 1e-4, id="float32"),
    ],
)
def test_blur_filter_partial_strength_preserves_dtype(dtype, val, atol):
    """Valida que BlurFilter com strength < 1.0 preserva dtype e escala em uint8, uint16 e float32."""
    img = Image(np.full((12, 12, 4), val, dtype=dtype), ImageFormat.RGBA)
    blur = BlurFilter(radius=2.0, strength=0.5)

    out = blur.apply(img, np.identity(3, dtype=np.float32))

    assert out.dtype == dtype
    np.testing.assert_allclose(out[6, 6], val, atol=atol)


@pytest.mark.parametrize(
    "dtype, max_val, half_val",
    [
        pytest.param(np.uint8, 255, 128, id="uint8"),
        pytest.param(np.uint16, 65535, 32768, id="uint16"),
        pytest.param(np.float32, 1.0, 0.5, id="float32"),
    ],
)
@pytest.mark.parametrize(
    "fmt",
    [
        pytest.param(ImageFormat.RGBA, id="rgba"),
        pytest.param(ImageFormat.BGRA, id="bgra"),
        pytest.param(ImageFormat.GRAY_ALPHA, id="gray_alpha"),
    ],
)
def test_opencv_jpeg_export_flattens_alpha_multi_dtype(tmp_path, dtype, max_val, half_val, fmt):
    """Valida que OpenCVBackend achata alfa sobre bg_color corretamente ao salvar JPEG em uint8, uint16 e float32."""
    data = np.zeros((16, 16, fmt.channels), dtype=dtype)
    data[..., -1] = half_val
    out_path = tmp_path / f"flat_{fmt.value}_{np.dtype(dtype).name}.jpg"
    opts = SaveOptions(quality=100, bg_color=(255, 255, 255))

    OpenCVBackend().write(out_path, data, fmt, opts)
    decoded = cv2.imread(str(out_path), cv2.IMREAD_UNCHANGED)

    assert decoded is not None
    assert decoded.dtype == np.uint8
    np.testing.assert_allclose(decoded[8, 8], 128, atol=4)


@pytest.mark.parametrize(
    "dtype, half_val",
    [
        pytest.param(np.uint16, 32768, id="uint16"),
        pytest.param(np.float32, 0.5, id="float32"),
    ],
)
def test_opencv_jpeg_export_opaque_rgb_multi_dtype(tmp_path, dtype, half_val):
    """Valida que OpenCVBackend exporta RGB uint16 e float32 para JPEG escalando corretamente para 8-bit."""
    data = np.full((16, 16, 3), half_val, dtype=dtype)
    out_path = tmp_path / f"opaque_{np.dtype(dtype).name}.jpg"

    OpenCVBackend().write(out_path, data, ImageFormat.RGB, SaveOptions(quality=100))
    decoded = cv2.imread(str(out_path), cv2.IMREAD_UNCHANGED)

    assert decoded is not None
    assert decoded.dtype == np.uint8
    np.testing.assert_allclose(decoded[8, 8], 128, atol=4)


@pytest.mark.parametrize(
    "dtype, max_val, atol",
    [
        pytest.param(np.uint16, 65535, 200, id="uint16"),
        pytest.param(np.float32, 1.0, 5e-3, id="float32"),
    ],
)
def test_blend_normal_linear_multi_dtype(dtype, max_val, atol):
    """Valida blend_normal_linear em uint16 e float32 sem truncar para uint8."""
    base = Image(np.full((4, 4, 4), [0, 0, 0, max_val], dtype=dtype), ImageFormat.RGBA)
    edit = Image(np.full((4, 4, 4), [max_val, max_val, max_val, max_val], dtype=dtype), ImageFormat.RGBA)

    blend_normal_linear(base, edit, opacity=0.5)

    expected_mid = (0.5 ** (1.0 / 2.2)) * max_val
    assert base.dtype == dtype
    np.testing.assert_allclose(base[0, 0, :3], expected_mid, atol=atol)
    np.testing.assert_allclose(base[0, 0, 3], max_val, atol=atol)


@pytest.mark.parametrize(
    "dtype, max_val, half_val, atol",
    [
        pytest.param(np.uint16, 65535, 32768, 4, id="uint16"),
        pytest.param(np.float32, 1.0, 0.5, 1e-4, id="float32"),
    ],
)
def test_blend_normal_prgba_multi_dtype(dtype, max_val, half_val, atol):
    """Valida blend_normal com PRGBA sobre PRGBA e RGBX preservando escala em uint16 e float32."""
    base_prgba = Image(np.full((4, 4, 4), [0, 0, max_val, max_val], dtype=dtype), ImageFormat.PRGBA)
    edit_prgba = Image(np.full((4, 4, 4), [half_val, 0, 0, half_val], dtype=dtype), ImageFormat.PRGBA)
    base_rgbx = Image(np.full((4, 4, 4), [0, 0, max_val, max_val], dtype=dtype), ImageFormat.RGBX)

    blend_normal(base_prgba, edit_prgba, opacity=1.0)
    blend_normal(base_rgbx, edit_prgba, opacity=1.0)

    np.testing.assert_allclose(base_prgba[0, 0], [half_val, 0, half_val, max_val], atol=atol)
    np.testing.assert_allclose(base_rgbx[0, 0], [half_val, 0, half_val, max_val], atol=atol)


@pytest.mark.parametrize(
    "dtype, max_val, half_val, atol",
    [
        pytest.param(np.uint8, 255, 128, 1, id="uint8"),
        pytest.param(np.uint16, 65535, 32768, 2, id="uint16"),
        pytest.param(np.float32, 1.0, 0.5, 1e-4, id="float32"),
    ],
)
def test_blend_clip_multi_dtype(dtype, max_val, half_val, atol):
    """Valida blend_clip com e sem canal alfa preservando escala em uint8, uint16 e float32."""
    base_rgba = Image(np.full((4, 4, 4), [half_val, 0, 0, max_val], dtype=dtype), ImageFormat.RGBA)
    mask_rgba = Image(np.full((4, 4, 4), [max_val, max_val, max_val, 0], dtype=dtype), ImageFormat.RGBA)
    base_rgb = Image(np.zeros((4, 4, 3), dtype=dtype), ImageFormat.RGB)
    mask_gray = Image(np.full((4, 4, 1), half_val, dtype=dtype), ImageFormat.GRAY)

    blend_clip(base_rgba, mask_rgba, opacity=1.0)
    blend_clip(base_rgb, mask_gray, opacity=1.0)

    np.testing.assert_allclose(base_rgba[0, 0], [max_val, max_val, max_val, 0], atol=atol)
    np.testing.assert_allclose(base_rgb[0, 0], [half_val, half_val, half_val], atol=atol)


@pytest.mark.parametrize(
    "dtype, max_val, half_val, atol",
    [
        pytest.param(np.uint16, 65535, 32768, 4, id="uint16"),
        pytest.param(np.float32, 1.0, 0.5, 1e-4, id="float32"),
    ],
)
def test_blend_multiply_numpy_multi_dtype(dtype, max_val, half_val, atol):
    """Valida _blend_multiply_numpy em uint16 e float32 sem truncar para uint8."""
    base_rgba = np.full((4, 4, 4), [half_val, max_val, 0, max_val], dtype=dtype)
    edit_rgba = np.full((4, 4, 4), [half_val, half_val, max_val, max_val], dtype=dtype)

    _blend_multiply_numpy(base_rgba, edit_rgba, opacity=1.0)

    quarter = max_val * 0.25
    np.testing.assert_allclose(base_rgba[0, 0], [quarter, half_val, 0, max_val], atol=atol)
