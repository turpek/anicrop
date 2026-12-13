from __future__ import annotations

import numpy as np
import pytest

from anicrop.color import (
    _HAS_CY_COLOR,
    _cy_prgba_to_rgb,
    _cy_prgba_to_rgba,
    _cy_prgba_to_rgbx,
    _cy_rgb_to_rgbx,
    _cy_rgba_to_prgba,
    _cy_rgbx_to_rgb,
    convert_bgr_to_format,
    convert_image_format,
)
from anicrop.enums import ImageFormat
from anicrop.image import Image


def test_image_format_enums_properties() -> None:
    """Valida as propriedades de canais e alfa dos formatos PRGBA e RGBX."""
    assert ImageFormat.PRGBA.has_alpha is True
    assert ImageFormat.PRGBA.is_premultiplied is True
    assert ImageFormat.PRGBA.channels == 4

    assert ImageFormat.RGBX.has_alpha is False
    assert ImageFormat.RGBX.is_premultiplied is False
    assert ImageFormat.RGBX.channels == 4


def test_rgba_to_prgba_and_back_opaque() -> None:
    """Valida que pixels 100% opacos preservam as cores exatas no roundtrip RGBA <-> PRGBA."""
    raw = np.array([[[200, 100, 50, 255]]], dtype=np.uint8)
    prgba = convert_image_format(raw, ImageFormat.RGBA, ImageFormat.PRGBA)
    rgba = convert_image_format(prgba, ImageFormat.PRGBA, ImageFormat.RGBA)

    np.testing.assert_array_equal(prgba, raw)
    np.testing.assert_array_equal(rgba, raw)


def test_rgba_to_prgba_and_back_translucent() -> None:
    """Valida a multiplicação e desmultiplicação de cores com 50% de transparência."""
    raw = np.array([[[200, 100, 50, 128]]], dtype=np.uint8)
    prgba = convert_image_format(raw, ImageFormat.RGBA, ImageFormat.PRGBA)

    # 200 * 128 / 255 = 100.39 -> 100
    # 100 * 128 / 255 = 50.19 -> 50
    # 50 * 128 / 255 = 25.09 -> 25
    expected_prgba = np.array([[[100, 50, 25, 128]]], dtype=np.uint8)
    np.testing.assert_array_equal(prgba, expected_prgba)

    rgba = convert_image_format(prgba, ImageFormat.PRGBA, ImageFormat.RGBA)
    # 100 * 255 / 128 = 199.2 -> 199
    # 50 * 255 / 128 = 99.6 -> 100
    # 25 * 255 / 128 = 49.8 -> 50
    expected_rgba = np.array([[[199, 100, 50, 128]]], dtype=np.uint8)
    np.testing.assert_array_equal(rgba, expected_rgba)


def test_rgba_to_prgba_fully_transparent() -> None:
    """Valida que pixels totalmente transparentes não geram divisão por zero ao desmultiplicar."""
    raw = np.array([[[255, 128, 64, 0]]], dtype=np.uint8)
    prgba = convert_image_format(raw, ImageFormat.RGBA, ImageFormat.PRGBA)
    rgba = convert_image_format(prgba, ImageFormat.PRGBA, ImageFormat.RGBA)

    np.testing.assert_array_equal(prgba, np.array([[[0, 0, 0, 0]]], dtype=np.uint8))
    np.testing.assert_array_equal(rgba, np.array([[[0, 0, 0, 0]]], dtype=np.uint8))


def test_rgb_to_rgbx_and_back() -> None:
    """Valida o roundtrip entre RGB e RGBX adicionando e removendo o canal de padding."""
    raw = np.array([[[10, 20, 30]]], dtype=np.uint8)
    rgbx = convert_image_format(raw, ImageFormat.RGB, ImageFormat.RGBX)
    rgb = convert_image_format(rgbx, ImageFormat.RGBX, ImageFormat.RGB)

    np.testing.assert_array_equal(rgbx, np.array([[[10, 20, 30, 255]]], dtype=np.uint8))
    np.testing.assert_array_equal(rgb, raw)


def test_bgr_to_rgb_and_back() -> None:
    """Valida o roundtrip entre BGR e RGB com troca de canais correta."""
    raw = np.array([[[10, 20, 30]]], dtype=np.uint8)
    rgb = convert_image_format(raw, ImageFormat.BGR, ImageFormat.RGB)
    bgr = convert_image_format(rgb, ImageFormat.RGB, ImageFormat.BGR)

    np.testing.assert_array_equal(rgb, np.array([[[30, 20, 10]]], dtype=np.uint8))
    np.testing.assert_array_equal(bgr, raw)


def test_bgra_to_rgba_and_back() -> None:
    """Valida o roundtrip entre BGRA e RGBA preservando o canal alfa."""
    raw = np.array([[[10, 20, 30, 200]]], dtype=np.uint8)
    rgba = convert_image_format(raw, ImageFormat.BGRA, ImageFormat.RGBA)
    bgra = convert_image_format(rgba, ImageFormat.RGBA, ImageFormat.BGRA)

    np.testing.assert_array_equal(rgba, np.array([[[30, 20, 10, 200]]], dtype=np.uint8))
    np.testing.assert_array_equal(bgra, raw)


def test_bgr_to_bgra_and_back() -> None:
    """Valida a adicao e descarte de canal alfa em BGR <-> BGRA."""
    raw = np.array([[[10, 20, 30]]], dtype=np.uint8)
    bgra = convert_image_format(raw, ImageFormat.BGR, ImageFormat.BGRA)
    bgr = convert_image_format(bgra, ImageFormat.BGRA, ImageFormat.BGR)

    np.testing.assert_array_equal(bgra, np.array([[[10, 20, 30, 255]]], dtype=np.uint8))
    np.testing.assert_array_equal(bgr, raw)


@pytest.mark.parametrize(
    "src_fmt,dst_fmt,in_shape,out_shape",
    [
        (ImageFormat.RGB, ImageFormat.PRGBA, (10, 10, 3), (10, 10, 4)),
        (ImageFormat.PRGBA, ImageFormat.RGB, (10, 10, 4), (10, 10, 3)),
        (ImageFormat.RGBX, ImageFormat.PRGBA, (10, 10, 4), (10, 10, 4)),
        (ImageFormat.PRGBA, ImageFormat.RGBX, (10, 10, 4), (10, 10, 4)),
        (ImageFormat.GRAY, ImageFormat.PRGBA, (10, 10, 1), (10, 10, 4)),
        (ImageFormat.PRGBA, ImageFormat.GRAY, (10, 10, 4), (10, 10, 1)),
        (ImageFormat.GRAY, ImageFormat.RGBX, (10, 10, 1), (10, 10, 4)),
        (ImageFormat.RGBX, ImageFormat.GRAY, (10, 10, 4), (10, 10, 1)),
        (ImageFormat.GRAY_ALPHA, ImageFormat.PRGBA, (10, 10, 2), (10, 10, 4)),
        (ImageFormat.PRGBA, ImageFormat.GRAY_ALPHA, (10, 10, 4), (10, 10, 2)),
        (ImageFormat.BGR, ImageFormat.RGB, (10, 10, 3), (10, 10, 3)),
        (ImageFormat.RGB, ImageFormat.BGR, (10, 10, 3), (10, 10, 3)),
        (ImageFormat.BGRA, ImageFormat.RGBA, (10, 10, 4), (10, 10, 4)),
        (ImageFormat.RGBA, ImageFormat.BGRA, (10, 10, 4), (10, 10, 4)),
        (ImageFormat.BGR, ImageFormat.BGRA, (10, 10, 3), (10, 10, 4)),
        (ImageFormat.BGRA, ImageFormat.BGR, (10, 10, 4), (10, 10, 3)),
        (ImageFormat.BGR, ImageFormat.RGBA, (10, 10, 3), (10, 10, 4)),
        (ImageFormat.RGBA, ImageFormat.BGR, (10, 10, 4), (10, 10, 3)),
        (ImageFormat.BGR, ImageFormat.PRGBA, (10, 10, 3), (10, 10, 4)),
        (ImageFormat.PRGBA, ImageFormat.BGR, (10, 10, 4), (10, 10, 3)),
        (ImageFormat.BGR, ImageFormat.RGBX, (10, 10, 3), (10, 10, 4)),
        (ImageFormat.RGBX, ImageFormat.BGR, (10, 10, 4), (10, 10, 3)),
        (ImageFormat.BGR, ImageFormat.GRAY, (10, 10, 3), (10, 10, 1)),
        (ImageFormat.GRAY, ImageFormat.BGR, (10, 10, 1), (10, 10, 3)),
        (ImageFormat.BGR, ImageFormat.GRAY_ALPHA, (10, 10, 3), (10, 10, 2)),
        (ImageFormat.GRAY_ALPHA, ImageFormat.BGR, (10, 10, 2), (10, 10, 3)),
        (ImageFormat.BGRA, ImageFormat.RGB, (10, 10, 4), (10, 10, 3)),
        (ImageFormat.RGB, ImageFormat.BGRA, (10, 10, 3), (10, 10, 4)),
        (ImageFormat.BGRA, ImageFormat.PRGBA, (10, 10, 4), (10, 10, 4)),
        (ImageFormat.PRGBA, ImageFormat.BGRA, (10, 10, 4), (10, 10, 4)),
        (ImageFormat.BGRA, ImageFormat.RGBX, (10, 10, 4), (10, 10, 4)),
        (ImageFormat.RGBX, ImageFormat.BGRA, (10, 10, 4), (10, 10, 4)),
        (ImageFormat.BGRA, ImageFormat.GRAY, (10, 10, 4), (10, 10, 1)),
        (ImageFormat.GRAY, ImageFormat.BGRA, (10, 10, 1), (10, 10, 4)),
        (ImageFormat.BGRA, ImageFormat.GRAY_ALPHA, (10, 10, 4), (10, 10, 2)),
        (ImageFormat.GRAY_ALPHA, ImageFormat.BGRA, (10, 10, 2), (10, 10, 4)),
    ],
    ids=[
        "rgb_to_prgba",
        "prgba_to_rgb",
        "rgbx_to_prgba",
        "prgba_to_rgbx",
        "gray_to_prgba",
        "prgba_to_gray",
        "gray_to_rgbx",
        "rgbx_to_gray",
        "gray_alpha_to_prgba",
        "prgba_to_gray_alpha",
        "bgr_to_rgb",
        "rgb_to_bgr",
        "bgra_to_rgba",
        "rgba_to_bgra",
        "bgr_to_bgra",
        "bgra_to_bgr",
        "bgr_to_rgba",
        "rgba_to_bgr",
        "bgr_to_prgba",
        "prgba_to_bgr",
        "bgr_to_rgbx",
        "rgbx_to_bgr",
        "bgr_to_gray",
        "gray_to_bgr",
        "bgr_to_gray_alpha",
        "gray_alpha_to_bgr",
        "bgra_to_rgb",
        "rgb_to_bgra",
        "bgra_to_prgba",
        "prgba_to_bgra",
        "bgra_to_rgbx",
        "rgbx_to_bgra",
        "bgra_to_gray",
        "gray_to_bgra",
        "bgra_to_gray_alpha",
        "gray_alpha_to_bgra",
    ],
)
def test_all_format_conversion_shapes(
    src_fmt: ImageFormat,
    dst_fmt: ImageFormat,
    in_shape: tuple[int, ...],
    out_shape: tuple[int, ...],
) -> None:
    """Valida que a conversão entre todos os pares de formatos produz a dimensão correta de canais."""
    data = np.full(in_shape, 128, dtype=np.uint8)
    converted = convert_image_format(data, src_fmt, dst_fmt)
    assert converted.shape == out_shape


def test_image_to_format_method() -> None:
    """Valida o método público Image.to_format convertendo uma instância para PRGBA, RGBX, BGR e BGRA."""
    raw = np.full((20, 20, 4), 200, dtype=np.uint8)
    img_rgba = Image(raw, ImageFormat.RGBA)

    img_prgba = img_rgba.to_format(ImageFormat.PRGBA)
    assert img_prgba.format == ImageFormat.PRGBA
    assert img_prgba.shape == (20, 20, 4)

    img_rgbx = img_prgba.to_format(ImageFormat.RGBX)
    assert img_rgbx.format == ImageFormat.RGBX
    assert img_rgbx.shape == (20, 20, 4)

    img_bgr = img_rgba.to_format(ImageFormat.BGR)
    assert img_bgr.format == ImageFormat.BGR
    assert img_bgr.shape == (20, 20, 3)

    img_bgra = img_bgr.to_format(ImageFormat.BGRA)
    assert img_bgra.format == ImageFormat.BGRA
    assert img_bgra.shape == (20, 20, 4)


@pytest.mark.parametrize(
    "in_shape,target_format,expected_shape",
    [
        pytest.param((10, 10), ImageFormat.GRAY, (10, 10, 1), id="2d_gray_to_gray"),
        pytest.param((10, 10), ImageFormat.GRAY_ALPHA, (10, 10, 2), id="2d_gray_to_gray_alpha"),
        pytest.param((10, 10), ImageFormat.BGR, (10, 10, 3), id="2d_gray_to_bgr"),
        pytest.param((10, 10), ImageFormat.BGRA, (10, 10, 4), id="2d_gray_to_bgra"),
        pytest.param((10, 10), ImageFormat.RGB, (10, 10, 3), id="2d_gray_to_rgb"),
        pytest.param((10, 10), ImageFormat.RGBA, (10, 10, 4), id="2d_gray_to_rgba"),
        pytest.param((10, 10, 1), ImageFormat.GRAY, (10, 10, 1), id="3d_gray_to_gray"),
        pytest.param((10, 10, 1), ImageFormat.GRAY_ALPHA, (10, 10, 2), id="3d_gray_to_gray_alpha"),
        pytest.param((10, 10, 2), ImageFormat.GRAY, (10, 10, 1), id="2ch_to_gray"),
        pytest.param((10, 10, 2), ImageFormat.GRAY_ALPHA, (10, 10, 2), id="2ch_to_gray_alpha"),
        pytest.param((10, 10, 2), ImageFormat.BGR, (10, 10, 3), id="2ch_to_bgr"),
        pytest.param((10, 10, 2), ImageFormat.BGRA, (10, 10, 4), id="2ch_to_bgra"),
        pytest.param((10, 10, 2), ImageFormat.RGB, (10, 10, 3), id="2ch_to_rgb"),
        pytest.param((10, 10, 2), ImageFormat.RGBA, (10, 10, 4), id="2ch_to_rgba"),
        pytest.param((10, 10, 3), ImageFormat.BGR, (10, 10, 3), id="bgr_to_bgr"),
        pytest.param((10, 10, 3), ImageFormat.BGRA, (10, 10, 4), id="bgr_to_bgra"),
        pytest.param((10, 10, 3), ImageFormat.RGB, (10, 10, 3), id="bgr_to_rgb"),
        pytest.param((10, 10, 3), ImageFormat.RGBA, (10, 10, 4), id="bgr_to_rgba"),
        pytest.param((10, 10, 3), ImageFormat.GRAY, (10, 10, 1), id="bgr_to_gray"),
        pytest.param((10, 10, 3), ImageFormat.GRAY_ALPHA, (10, 10, 2), id="bgr_to_gray_alpha"),
        pytest.param((10, 10, 3), ImageFormat.PRGBA, (10, 10, 4), id="bgr_to_prgba"),
        pytest.param((10, 10, 3), ImageFormat.RGBX, (10, 10, 4), id="bgr_to_rgbx"),
        pytest.param((10, 10, 4), ImageFormat.BGR, (10, 10, 3), id="bgra_to_bgr"),
        pytest.param((10, 10, 4), ImageFormat.BGRA, (10, 10, 4), id="bgra_to_bgra"),
        pytest.param((10, 10, 4), ImageFormat.RGB, (10, 10, 3), id="bgra_to_rgb"),
        pytest.param((10, 10, 4), ImageFormat.RGBA, (10, 10, 4), id="bgra_to_rgba"),
        pytest.param((10, 10, 4), ImageFormat.GRAY, (10, 10, 1), id="bgra_to_gray"),
        pytest.param((10, 10, 4), ImageFormat.GRAY_ALPHA, (10, 10, 2), id="bgra_to_gray_alpha"),
        pytest.param((10, 10, 4), ImageFormat.PRGBA, (10, 10, 4), id="bgra_to_prgba"),
        pytest.param((10, 10, 4), ImageFormat.RGBX, (10, 10, 4), id="bgra_to_rgbx"),
        pytest.param((10, 10, 5), ImageFormat.BGR, (10, 10, 3), id="5ch_to_bgr"),
        pytest.param((10, 10, 5), ImageFormat.BGRA, (10, 10, 4), id="5ch_to_bgra"),
        pytest.param((10, 10, 5), ImageFormat.RGB, (10, 10, 3), id="5ch_to_rgb"),
        pytest.param((10, 10, 5), ImageFormat.RGBA, (10, 10, 4), id="5ch_to_rgba"),
    ],
)
def test_convert_bgr_to_format_shapes(
    in_shape: tuple[int, ...],
    target_format: ImageFormat,
    expected_shape: tuple[int, ...],
) -> None:
    """Valida formato de saída e número de canais para todas as combinações de convert_bgr_to_format."""
    data = np.full(in_shape, 128, dtype=np.uint8)
    converted = convert_bgr_to_format(data, target_format)
    assert converted.shape == expected_shape


@pytest.mark.parametrize(
    "in_shape,target_format",
    [
        pytest.param((10, 10, 3), ImageFormat.BGR, id="bgr_passthrough"),
        pytest.param((10, 10, 4), ImageFormat.BGRA, id="bgra_passthrough"),
        pytest.param((10, 10, 2), ImageFormat.GRAY_ALPHA, id="gray_alpha_passthrough"),
        pytest.param((10, 10, 1), ImageFormat.GRAY, id="gray_3d_passthrough"),
    ],
)
def test_convert_bgr_to_format_zero_copy(
    in_shape: tuple[int, ...],
    target_format: ImageFormat,
) -> None:
    """Valida compartilhamento de memória (zero-copy) nos formatos coincidentes de entrada e saída."""
    data = np.full(in_shape, 128, dtype=np.uint8)
    converted = convert_bgr_to_format(data, target_format)
    assert np.shares_memory(converted, data)


@pytest.mark.parametrize(
    "dtype,expected_alpha",
    [
        pytest.param(np.uint8, 255, id="uint8"),
        pytest.param(np.uint16, 65535, id="uint16"),
        pytest.param(np.float32, 1.0, id="float32"),
    ],
)
def test_convert_bgr_to_format_gray_alpha_scaling(
    dtype: type,
    expected_alpha: int | float,
) -> None:
    """Valida preenchimento de alfa opaco com escala exata do dtype ao converter para GRAY_ALPHA."""
    bgr = np.zeros((4, 4, 3), dtype=dtype)
    converted = convert_bgr_to_format(bgr, ImageFormat.GRAY_ALPHA)
    assert converted.dtype == dtype
    assert converted[0, 0, 1] == expected_alpha


# ==============================================================================
# Regressão: Strides/Contiguidade e Paridade Cython x NumPy em color.py
# ==============================================================================


def _make_strided_color_view(arr: np.ndarray, mode: str) -> np.ndarray:
    """Cria uma view nao contigua por linha para testar conversoes de cor."""
    if mode == "channel_slice":
        h, w, ch = arr.shape
        backing = np.full((h, w, ch + 1), 255, dtype=arr.dtype)
        backing[..., :ch] = arr
        return backing[..., :ch]
    if mode == "flip_x":
        return arr[:, ::-1, :].copy()[:, ::-1, :]
    if mode == "step_x":
        h, w, ch = arr.shape
        backing = np.zeros((h, w * 2, ch), dtype=arr.dtype)
        backing[:, ::2, :] = arr
        return backing[:, ::2, :]
    if mode == "flip_ch":
        return arr[:, :, ::-1].copy()[:, :, ::-1]
    if mode == "fortran":
        return np.asfortranarray(arr)
    raise ValueError(f"Modo desconhecido: {mode}")


def _make_valid_color_sample(src_fmt: ImageFormat, seed: int = 42) -> np.ndarray:
    """Gera amostra uint8 valida para o formato (incluindo invariante premultiplicada para PRGBA)."""
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 256, size=(10, 10, src_fmt.channels), dtype=np.uint8)
    if src_fmt == ImageFormat.PRGBA:
        alpha = raw[..., 3:4].astype(np.uint16)
        raw[..., :3] = ((raw[..., :3].astype(np.uint16) * alpha) // 255).astype(np.uint8)
        raw[0, 0] = [0, 0, 0, 0]
        raw[0, 1] = [255, 128, 64, 255]
    return raw


@pytest.mark.parametrize(
    ("src_fmt", "dst_fmt"),
    [
        pytest.param(ImageFormat.RGBA, ImageFormat.PRGBA, id="rgba_to_prgba"),
        pytest.param(ImageFormat.PRGBA, ImageFormat.RGBA, id="prgba_to_rgba"),
        pytest.param(ImageFormat.RGB, ImageFormat.RGBX, id="rgb_to_rgbx"),
        pytest.param(ImageFormat.RGBX, ImageFormat.RGB, id="rgbx_to_rgb"),
        pytest.param(ImageFormat.PRGBA, ImageFormat.RGB, id="prgba_to_rgb"),
        pytest.param(ImageFormat.PRGBA, ImageFormat.RGBX, id="prgba_to_rgbx"),
    ],
)
@pytest.mark.parametrize(
    "stride_mode",
    [
        pytest.param("channel_slice", id="channel_slice"),
        pytest.param("flip_x", id="flip_x"),
        pytest.param("step_x", id="step_x"),
        pytest.param("flip_ch", id="flip_ch"),
        pytest.param("fortran", id="fortran"),
    ],
)
def test_color_convert_strided_input_matches_contiguous(
    src_fmt: ImageFormat,
    dst_fmt: ImageFormat,
    stride_mode: str,
) -> None:
    """Valida que entradas com strides nao contiguos por linha produzem saida identica a contigua."""
    sample = _make_valid_color_sample(src_fmt, seed=71)
    expected = convert_image_format(sample, src_fmt, dst_fmt)

    strided = _make_strided_color_view(sample, stride_mode)
    actual = convert_image_format(strided, src_fmt, dst_fmt)

    np.testing.assert_array_equal(actual, expected)


@pytest.mark.skipif(not _HAS_CY_COLOR, reason="Extensão nativa Cython não compilada")
@pytest.mark.parametrize(
    ("kernel", "src_ch", "dst_ch"),
    [
        pytest.param(_cy_rgba_to_prgba, 4, 4, id="rgba_to_prgba"),
        pytest.param(_cy_prgba_to_rgba, 4, 4, id="prgba_to_rgba"),
        pytest.param(_cy_rgb_to_rgbx, 3, 4, id="rgb_to_rgbx"),
        pytest.param(_cy_rgbx_to_rgb, 4, 3, id="rgbx_to_rgb"),
        pytest.param(_cy_prgba_to_rgb, 4, 3, id="prgba_to_rgb"),
        pytest.param(_cy_prgba_to_rgbx, 4, 4, id="prgba_to_rgbx"),
    ],
)
def test_native_color_rejects_non_row_contiguous_directly(
    kernel: object,
    src_ch: int,
    dst_ch: int,
) -> None:
    """Valida que kernels nativos de cor rejeitam diretamente views nao contiguas por linha."""
    src_flipped = np.full((4, 4, src_ch), 120, dtype=np.uint8)[:, ::-1, :]
    dst_ok = np.empty((4, 4, dst_ch), dtype=np.uint8)
    src_ok = np.full((4, 4, src_ch), 120, dtype=np.uint8)
    dst_flipped = np.empty((4, 4, dst_ch), dtype=np.uint8)[:, ::-1, :]

    with pytest.raises(ValueError, match="contígu"):
        kernel(src_flipped, dst_ok)  # type: ignore[operator]
    with pytest.raises(ValueError, match="contígu"):
        kernel(src_ok, dst_flipped)  # type: ignore[operator]


@pytest.mark.skipif(not _HAS_CY_COLOR, reason="Extensão nativa Cython não compilada")
@pytest.mark.parametrize(
    ("src_fmt", "dst_fmt", "atol"),
    [
        pytest.param(ImageFormat.RGBA, ImageFormat.PRGBA, 1, id="rgba_to_prgba"),
        pytest.param(ImageFormat.PRGBA, ImageFormat.RGBA, 1, id="prgba_to_rgba"),
        pytest.param(ImageFormat.RGB, ImageFormat.RGBX, 0, id="rgb_to_rgbx"),
        pytest.param(ImageFormat.RGBX, ImageFormat.RGB, 0, id="rgbx_to_rgb"),
        pytest.param(ImageFormat.PRGBA, ImageFormat.RGB, 1, id="prgba_to_rgb"),
        pytest.param(ImageFormat.PRGBA, ImageFormat.RGBX, 1, id="prgba_to_rgbx"),
    ],
)
def test_color_cython_numpy_parity(
    monkeypatch: pytest.MonkeyPatch,
    src_fmt: ImageFormat,
    dst_fmt: ImageFormat,
    atol: int,
) -> None:
    """Valida paridade numerica entre Cython e NumPy para todas as conversoes aceleradas de cor."""
    sample = _make_valid_color_sample(src_fmt, seed=91)
    cy_out = convert_image_format(sample, src_fmt, dst_fmt)

    monkeypatch.setattr("anicrop.color._HAS_CY_COLOR", False)
    np_out = convert_image_format(sample, src_fmt, dst_fmt)

    max_diff = int(np.max(np.abs(cy_out.astype(np.int16) - np_out.astype(np.int16))))
    assert max_diff <= atol
