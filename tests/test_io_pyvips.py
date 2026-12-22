from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image as PILImage

from anicrop.enums import ImageFormat
from anicrop.image import Image
from anicrop.interfaces.io import SaveOptions
from anicrop.io import PyvipsBackend, get_backend, is_vips_available
from anicrop.io.vips import (
    VipsStreamingBuffer,
    _numpy_to_vips,
    _vips_convert_to_requested_format,
    _vips_to_numpy,
    pyvips,
)
from anicrop.spatial import Region

pytestmark = pytest.mark.skipif(not is_vips_available(), reason="pyvips não instalado")


@pytest.fixture
def temp_dir(tmp_path: Path) -> Path:
    return tmp_path


def test_vips_backend_registration():
    """Valida se PyvipsBackend está registrado no sistema quando pyvips está disponível."""
    vips_backend = get_backend("vips")
    assert isinstance(vips_backend, PyvipsBackend)


def test_vips_get_size(temp_dir: Path):
    """Valida se get_size extrai as dimensoes corretas lendo o cabecalho com pyvips."""
    img_path = temp_dir / "test_vips_size.png"
    backend = PyvipsBackend()
    data = np.zeros((150, 200, 3), dtype=np.uint8)
    backend.write(img_path, data, format=ImageFormat.RGB)

    size = backend.get_size(img_path)
    assert size == (200, 150)


@pytest.mark.parametrize(
    "shape, expected_fmt",
    [
        pytest.param((40, 50, 4), ImageFormat.RGBA, id="vips_auto_rgba"),
        pytest.param((40, 50, 3), ImageFormat.RGB, id="vips_auto_rgb"),
        pytest.param((40, 50, 1), ImageFormat.GRAY, id="vips_auto_gray"),
    ],
)
def test_vips_read_auto_detect(temp_dir: Path, shape, expected_fmt):
    """Valida auto-deteccao de formatos na leitura com format=None usando pyvips."""
    img_path = temp_dir / f"test_vips_{expected_fmt.name}.png"
    data = np.full(shape, 128, dtype=np.uint8)

    backend = PyvipsBackend()
    backend.write(img_path, data, format=expected_fmt)

    loaded_data, resolved_fmt, orig_size = backend.read(img_path, format=None)

    assert resolved_fmt == expected_fmt
    assert orig_size == (50, 40)
    assert loaded_data.shape[:2] == (40, 50)


def test_vips_read_explicit_conversion_rgb_to_rgba(temp_dir: Path):
    """Valida conversao explicita de RGB para RGBA adicionando canal alfa opaco com pyvips."""
    img_path = temp_dir / "test_vips_rgb.png"
    rgb_data = np.full((30, 40, 3), 200, dtype=np.uint8)

    backend = PyvipsBackend()
    backend.write(img_path, rgb_data, format=ImageFormat.RGB)

    loaded_data, resolved_fmt, _ = backend.read(img_path, format=ImageFormat.RGBA)

    assert resolved_fmt == ImageFormat.RGBA
    assert loaded_data.shape == (30, 40, 4)
    assert np.all(loaded_data[:, :, 3] == 255)


def test_vips_read_with_shrink(temp_dir: Path):
    """Valida se o parametro shrink reduz proporcionalmente as dimensoes no pyvips."""
    img_path = temp_dir / "test_vips_shrink.png"
    data = np.zeros((100, 200, 3), dtype=np.uint8)

    backend = PyvipsBackend()
    backend.write(img_path, data, format=ImageFormat.RGB)

    loaded_data, _, orig_size = backend.read(img_path, format=ImageFormat.RGB, shrink=2)

    assert orig_size == (200, 100)
    assert loaded_data.shape == (50, 100, 3)


def test_vips_read_with_roi(temp_dir: Path):
    """Valida se o parametro roi recorta a regiao espacial especificada no pyvips."""
    img_path = temp_dir / "test_vips_roi.png"
    data = np.zeros((100, 100, 3), dtype=np.uint8)
    data[10:30, 20:50] = (255, 0, 0)

    backend = PyvipsBackend()
    backend.write(img_path, data, format=ImageFormat.RGB)

    roi = Region.from_rect(20, 10, 30, 20)
    loaded_data, _, orig_size = backend.read(img_path, format=ImageFormat.RGB, roi=roi)

    assert orig_size == (100, 100)
    assert loaded_data.shape == (20, 30, 3)
    assert np.all(loaded_data == (255, 0, 0))


def test_vips_write_jpeg_flattens_alpha(temp_dir: Path):
    """Valida se salvar imagem RGBA transparente em JPEG mescla o alfa na cor de fundo com pyvips."""
    img_path = temp_dir / "test_vips_flatten.jpg"
    rgba_data = np.zeros((20, 20, 4), dtype=np.uint8)
    rgba_data[:, :] = (0, 255, 0, 0)  # Totalmente transparente

    backend = PyvipsBackend()
    options = SaveOptions(bg_color=(255, 0, 0))  # Fundo vermelho
    backend.write(img_path, rgba_data, format=ImageFormat.RGBA, options=options)

    # Reabre e verifica que o fundo transparente virou vermelho
    reloaded, _, _ = backend.read(img_path, format=ImageFormat.RGB)
    assert np.allclose(reloaded[0, 0], [255, 0, 0], atol=10)


def test_vips_read_non_existent_file_raises_error(temp_dir: Path):
    """Valida se tentar ler arquivo inexistente no pyvips lanca FileNotFoundError."""
    backend = PyvipsBackend()
    with pytest.raises(FileNotFoundError):
        backend.read(temp_dir / "nao_existe.png")


def test_vips_streaming_buffer_slice(temp_dir: Path):
    """Valida fatiamento do VipsStreamingBuffer via slices e adaptado por Image com Region."""
    img_path = temp_dir / "test_stream.png"
    data = np.full((100, 100, 4), (10, 20, 30, 255), dtype=np.uint8)
    backend = PyvipsBackend()
    backend.write(img_path, data, format=ImageFormat.RGBA)

    stream = VipsStreamingBuffer(img_path, target_format=ImageFormat.RGBA)
    sliced = stream[20:60, 10:40]

    assert sliced.shape == (40, 30, 4)
    assert np.all(sliced == (10, 20, 30, 255))

    img = Image(stream, ImageFormat.RGBA)
    img_sliced = img[Region.from_rect(10, 20, 30, 40)]
    assert img_sliced.shape == (40, 30, 4)
    assert np.all(img_sliced == (10, 20, 30, 255))


def test_vips_streaming_buffer_out_of_bounds_returns_empty(temp_dir: Path):
    """Valida se slice completamente fora dos limites retorna array vazio sem erro."""
    img_path = temp_dir / "test_stream_bounds.png"
    data = np.full((50, 50, 4), 255, dtype=np.uint8)
    backend = PyvipsBackend()
    backend.write(img_path, data, format=ImageFormat.RGBA)

    stream = VipsStreamingBuffer(img_path, target_format=ImageFormat.RGBA)
    empty_slice = stream[100:200, 100:200]

    assert empty_slice.shape == (0, 0, 4)


def test_vips_write_and_read_bgr(temp_dir: Path):
    """Valida gravação e leitura de imagens no formato BGR com PyvipsBackend."""
    img_path = temp_dir / "test_vips_bgr.png"
    data = np.zeros((30, 40, 3), dtype=np.uint8)
    data[:, :] = (200, 100, 50)

    backend = PyvipsBackend()
    backend.write(img_path, data, format=ImageFormat.BGR)

    loaded, fmt, _ = backend.read(img_path, format=ImageFormat.BGR)
    assert fmt == ImageFormat.BGR
    assert loaded.shape == (30, 40, 3)
    assert np.all(loaded[0, 0] == (200, 100, 50))


def test_vips_write_and_read_bgra(temp_dir: Path):
    """Valida gravação e leitura de imagens no formato BGRA com PyvipsBackend."""
    img_path = temp_dir / "test_vips_bgra.png"
    data = np.zeros((30, 40, 4), dtype=np.uint8)
    data[:, :] = (200, 100, 50, 180)

    backend = PyvipsBackend()
    backend.write(img_path, data, format=ImageFormat.BGRA)

    loaded, fmt, _ = backend.read(img_path, format=ImageFormat.BGRA)
    assert fmt == ImageFormat.BGRA
    assert loaded.shape == (30, 40, 4)
    assert np.all(loaded[0, 0] == (200, 100, 50, 180))


def test_vips_write_and_read_16bit_png(temp_dir: Path):
    """Valida gravação e leitura de imagens uint16 garantindo canal alfa opaco em 65535."""
    img_path = temp_dir / "test_16bit_vips.png"
    data = np.full((30, 40, 3), 50000, dtype=np.uint16)

    backend = PyvipsBackend()
    backend.write(img_path, data, format=ImageFormat.RGB)

    loaded, fmt, size = backend.read(img_path, format=ImageFormat.RGBA)
    assert fmt == ImageFormat.RGBA
    assert size == (40, 30)
    assert loaded.dtype == np.uint16
    assert loaded.shape == (30, 40, 4)
    assert np.all(loaded[:, :, 3] == 65535)
    assert np.all(loaded[:, :, :3] == 50000)


def test_vips_streaming_buffer_16bit(temp_dir: Path):
    """Valida VipsStreamingBuffer lendo imagem de 16 bits com dtype preservado."""
    img_path = temp_dir / "test_stream_16bit.png"
    data = np.full((30, 40, 4), 60000, dtype=np.uint16)
    backend = PyvipsBackend()
    backend.write(img_path, data, format=ImageFormat.RGBA)

    stream = VipsStreamingBuffer(img_path, target_format=ImageFormat.RGBA)
    assert stream.dtype == np.dtype(np.uint16)

    arr = np.asarray(stream)
    assert arr.dtype == np.uint16
    assert np.all(arr == 60000)


def test_vips_convert_to_requested_format_float32():
    """Valida conversão de imagem float32 para RGBA garantindo canal alfa opaco em 1.0."""
    raw_float = np.full((10, 10, 3), 0.75, dtype=np.float32)
    vimg = _numpy_to_vips(raw_float, ImageFormat.RGB)
    vimg_rgba = _vips_convert_to_requested_format(vimg, ImageFormat.RGBA)
    arr = _vips_to_numpy(vimg_rgba)

    assert arr.dtype == np.float32
    assert arr.shape == (10, 10, 4)
    assert np.all(arr[:, :, 3] == 1.0)
    assert np.all(arr[:, :, :3] == 0.75)


def test_vips_streaming_buffer_16bit_slicing(temp_dir: Path):
    """Valida fatiamento e ellipsis em VipsStreamingBuffer com imagem de 16 bits."""
    img_path = temp_dir / "test_stream_16bit_slice.png"
    data = np.full((30, 40, 4), 60000, dtype=np.uint16)
    backend = PyvipsBackend()
    backend.write(img_path, data, format=ImageFormat.RGBA)

    stream = VipsStreamingBuffer(img_path, target_format=ImageFormat.RGBA)
    all_data = stream[...]
    assert all_data.dtype == np.uint16
    assert all_data.shape == (30, 40, 4)
    assert np.all(all_data == 60000)

    sliced = stream[10:20, 15:25]
    assert sliced.dtype == np.uint16
    assert sliced.shape == (10, 10, 4)
    assert np.all(sliced == 60000)


# ==============================================================================
# Regressão Item (7): CMYK JPEG no PyvipsBackend e 1-2 bandas no VipsStreamingBuffer
# ==============================================================================


def _save_cmyk_red_jpeg(path: Path) -> Path:
    """Cria um JPEG CMYK (4 bandas) vermelho solido (C=0, M=255, Y=255, K=0)."""
    pil_img = PILImage.new("CMYK", (24, 24), (0, 255, 255, 0))
    pil_img.save(path, format="JPEG", quality=95)
    return path


def _save_gray_png(path: Path, src_fmt: ImageFormat) -> Path:
    """Grava um PNG de 1 ou 2 bandas (GRAY ou GRAY_ALPHA) com valores determinísticos."""
    backend = PyvipsBackend()
    data = np.full((20, 30, src_fmt.channels), 120, dtype=np.uint8)
    if src_fmt == ImageFormat.GRAY_ALPHA:
        data[..., 1] = 200
    backend.write(path, data, format=src_fmt)
    return path


def test_vips_read_cmyk_jpeg_auto_detect_converts_to_rgb(temp_dir: Path):
    """Valida que JPEG CMYK (4 bandas) em auto-detect converte para RGB em vez de RGBA transparente."""
    cmyk_path = _save_cmyk_red_jpeg(temp_dir / "red_cmyk.jpg")
    backend = PyvipsBackend()

    data, resolved_fmt, orig_size = backend.read(cmyk_path, format=None)

    assert resolved_fmt == ImageFormat.RGB
    assert orig_size == (24, 24)
    assert data.shape == (24, 24, 3)
    assert int(data[12, 12, 0]) > 200
    assert int(data[12, 12, 1]) < 50
    assert int(data[12, 12, 2]) < 50


def test_vips_read_cmyk_jpeg_as_rgba_has_opaque_red_pixels(temp_dir: Path):
    """Valida que ler JPEG CMYK como RGBA converte cores para sRGB e preenche alfa opaco em 255."""
    cmyk_path = _save_cmyk_red_jpeg(temp_dir / "red_cmyk_rgba.jpg")
    backend = PyvipsBackend()

    data, resolved_fmt, _ = backend.read(cmyk_path, format=ImageFormat.RGBA)

    assert resolved_fmt == ImageFormat.RGBA
    assert data.shape == (24, 24, 4)
    assert int(data[12, 12, 0]) > 200
    assert int(data[12, 12, 1]) < 50
    assert int(data[12, 12, 2]) < 50
    assert int(data[12, 12, 3]) == 255


@pytest.mark.parametrize(
    "target_fmt",
    [
        pytest.param(ImageFormat.RGB, id="cmyk_to_rgb"),
        pytest.param(ImageFormat.RGBA, id="cmyk_to_rgba"),
        pytest.param(ImageFormat.GRAY, id="cmyk_to_gray"),
        pytest.param(ImageFormat.GRAY_ALPHA, id="cmyk_to_gray_alpha"),
    ],
)
def test_vips_read_cmyk_jpeg_explicit_formats(temp_dir: Path, target_fmt: ImageFormat):
    """Valida que ler JPEG CMYK com formato explicito retorna exatamente o numero de canais pedido."""
    cmyk_path = _save_cmyk_red_jpeg(temp_dir / f"cmyk_{target_fmt.name}.jpg")
    backend = PyvipsBackend()

    data, resolved_fmt, _ = backend.read(cmyk_path, format=target_fmt)

    assert resolved_fmt == target_fmt
    assert data.shape == (24, 24, target_fmt.channels)


@pytest.mark.parametrize(
    ("src_fmt", "target_fmt", "expected_pixel"),
    [
        pytest.param(ImageFormat.GRAY, ImageFormat.RGBA, [120, 120, 120, 255], id="gray_to_rgba"),
        pytest.param(ImageFormat.GRAY, ImageFormat.RGB, [120, 120, 120], id="gray_to_rgb"),
        pytest.param(ImageFormat.GRAY, ImageFormat.GRAY_ALPHA, [120, 255], id="gray_to_gray_alpha"),
        pytest.param(ImageFormat.GRAY, ImageFormat.GRAY, [120], id="gray_to_gray"),
        pytest.param(ImageFormat.GRAY_ALPHA, ImageFormat.RGBA, [120, 120, 120, 200], id="ga_to_rgba"),
        pytest.param(ImageFormat.GRAY_ALPHA, ImageFormat.RGB, [120, 120, 120], id="ga_to_rgb"),
        pytest.param(ImageFormat.GRAY_ALPHA, ImageFormat.GRAY_ALPHA, [120, 200], id="ga_to_gray_alpha"),
        pytest.param(ImageFormat.GRAY_ALPHA, ImageFormat.GRAY, [120], id="ga_to_gray"),
    ],
)
def test_vips_streaming_buffer_handles_gray_and_gray_alpha(
    temp_dir: Path,
    src_fmt: ImageFormat,
    target_fmt: ImageFormat,
    expected_pixel: list[int],
):
    """Valida que VipsStreamingBuffer converte corretamente imagens de 1 e 2 bandas para qualquer formato alvo."""
    img_path = _save_gray_png(temp_dir / f"{src_fmt.name}_{target_fmt.name}.png", src_fmt)

    stream = VipsStreamingBuffer(img_path, target_format=target_fmt)
    sliced = stream[5:15, 5:15]

    assert stream.shape == (20, 30, target_fmt.channels)
    assert sliced.shape == (10, 10, target_fmt.channels)
    np.testing.assert_array_equal(sliced[0, 0], expected_pixel)


def test_vips_streaming_buffer_cmyk_jpeg_as_rgba(temp_dir: Path):
    """Valida que VipsStreamingBuffer converte JPEG CMYK para RGBA opaco com cores corretas."""
    cmyk_path = _save_cmyk_red_jpeg(temp_dir / "stream_cmyk.jpg")

    stream = VipsStreamingBuffer(cmyk_path, target_format=ImageFormat.RGBA)
    arr = stream[...]

    assert stream.shape == (24, 24, 4)
    assert arr.shape == (24, 24, 4)
    assert int(arr[12, 12, 0]) > 200
    assert int(arr[12, 12, 1]) < 50
    assert int(arr[12, 12, 2]) < 50
    assert int(arr[12, 12, 3]) == 255


def test_get_backend_accepts_pyvips_alias():
    """Valida que get_backend aceita o alias 'pyvips' resolvendo para o backend vips."""
    backend = get_backend("pyvips")

    assert isinstance(backend, PyvipsBackend)


def test_pyvips_write_applies_save_options_dpi(temp_dir: Path):
    """Valida que SaveOptions.dpi grava xres/yres nos metadados do arquivo via PyvipsBackend."""
    out_path = temp_dir / "dpi_300.png"
    data = np.full((16, 16, 3), 120, dtype=np.uint8)

    PyvipsBackend().write(out_path, data, ImageFormat.RGB, SaveOptions(dpi=(300, 300)))
    reloaded = pyvips.Image.new_from_file(str(out_path))

    assert round(reloaded.xres * 25.4) == 300
    assert round(reloaded.yres * 25.4) == 300


def test_vips_streaming_buffer_handles_step_negative_slices_and_empty_scalar_channel(
    temp_dir: Path,
):
    """Valida que VipsStreamingBuffer respeita step, indices negativos e canal escalar em slice vazio."""
    img_path = temp_dir / "grid.png"
    arr = np.arange(10 * 10 * 4, dtype=np.uint8).reshape((10, 10, 4))
    PyvipsBackend().write(img_path, arr, ImageFormat.RGBA)

    sb = VipsStreamingBuffer(img_path, target_format=ImageFormat.RGBA)

    np.testing.assert_array_equal(sb[::2, ::2], arr[::2, ::2])
    np.testing.assert_array_equal(sb[::-2, ::-3], arr[::-2, ::-3])
    np.testing.assert_array_equal(sb[-2:, -3:], arr[-2:, -3:])
    np.testing.assert_array_equal(sb[1:6:2, 2:9:3, 0], arr[1:6:2, 2:9:3, 0])
    assert sb[2:2, 0:5, 0].shape == (0, 5)
    assert sb[2:2, 0:5].shape == (0, 5, 4)


def test_vips_write_gray_alpha_to_jpeg_flattens_with_single_band_background(temp_dir: Path):
    """Ensure saving GRAY_ALPHA to JPEG flattens using a 1-band background without error."""
    out_path = temp_dir / "ga_flat.jpg"
    ga = np.zeros((16, 16, 2), dtype=np.uint8)
    ga[..., 0] = 50
    ga[..., 1] = 0

    backend = PyvipsBackend()
    backend.write(out_path, ga, ImageFormat.GRAY_ALPHA, SaveOptions(bg_color=(200, 10, 10)))
    reloaded, resolved_fmt, _ = backend.read(out_path, format=None)

    assert resolved_fmt == ImageFormat.GRAY
    assert int(reloaded[8, 8, 0]) == pytest.approx(200, abs=5)


def test_vips_convert_to_requested_format_cmyk_produces_four_bands():
    """Ensure requesting ImageFormat.CMYK converts sRGB input to 4-band CMYK."""
    rgb = np.full((8, 8, 3), [255, 0, 0], dtype=np.uint8)
    vimg = _numpy_to_vips(rgb, ImageFormat.RGB)
    cmyk_vimg = _vips_convert_to_requested_format(vimg, ImageFormat.CMYK)
    arr = _vips_to_numpy(cmyk_vimg)

    assert cmyk_vimg.interpretation == "cmyk"
    assert arr.shape == (8, 8, 4)


def test_vips_streaming_buffer_missing_file_raises_file_not_found(temp_dir: Path):
    """Ensure VipsStreamingBuffer raises FileNotFoundError when the source file does not exist."""
    with pytest.raises(FileNotFoundError):
        VipsStreamingBuffer(temp_dir / "missing_image.png")


@pytest.mark.parametrize(
    ("src_fmt", "shape"),
    [
        pytest.param(ImageFormat.GRAY, (16, 20, 1), id="gray"),
        pytest.param(ImageFormat.RGB, (16, 20, 3), id="rgb"),
        pytest.param(ImageFormat.RGBA, (16, 20, 4), id="rgba"),
    ],
)
def test_vips_read_large_auto_detects_format_when_none(
    temp_dir: Path, src_fmt: ImageFormat, shape: tuple[int, int, int]
):
    """Ensure PyvipsBackend.read_large(format=None) auto-detects GRAY, RGB, and RGBA."""
    img_path = temp_dir / f"large_{src_fmt.name}.png"
    backend = PyvipsBackend()
    backend.write(img_path, np.full(shape, 100, dtype=np.uint8), format=src_fmt)

    buf, resolved_fmt = backend.read_large(img_path, format=None)

    assert resolved_fmt == src_fmt
    assert buf.shape == shape
