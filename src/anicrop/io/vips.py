from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from anicrop.color import convert_image_format
from anicrop.enums import ImageFormat
from anicrop.interfaces.buffer import AbstractImageBuffer
from anicrop.interfaces.io import AbstractImageIO, SaveOptions

if TYPE_CHECKING:
    from anicrop.spatial import Region

logger = logging.getLogger(__name__)

os.environ.setdefault("VIPS_WARNING", "0")

try:
    import pyvips  # type: ignore[import-untyped]
except (ImportError, OSError) as exc:
    logger.debug("pyvips unavailable: %s", exc)
    pyvips = None


def is_vips_available() -> bool:
    """Retorna True se pyvips estiver instalado e pronto para uso."""
    return pyvips is not None


_VIPS_FORMAT_TO_DTYPE: dict[str, np.dtype] = {
    "uchar": np.dtype(np.uint8),
    "char": np.dtype(np.int8),
    "ushort": np.dtype(np.uint16),
    "short": np.dtype(np.int16),
    "uint": np.dtype(np.uint32),
    "int": np.dtype(np.int32),
    "float": np.dtype(np.float32),
    "double": np.dtype(np.float64),
}

_DTYPE_TO_VIPS_FORMAT: dict[np.dtype, str] = {
    np.dtype(np.uint8): "uchar",
    np.dtype(np.int8): "char",
    np.dtype(np.uint16): "ushort",
    np.dtype(np.int16): "short",
    np.dtype(np.uint32): "uint",
    np.dtype(np.int32): "int",
    np.dtype(np.float32): "float",
    np.dtype(np.float64): "double",
}


def _vips_opaque_alpha(vips_img: pyvips.Image) -> float | int:
    """Retorna o valor alfa opaco compatível com a profundidade de bits da imagem."""
    if vips_img.format == "ushort":
        return 65535
    elif vips_img.format in ("float", "double"):
        return 1.0
    return 255


def _vips_decode(file_path: str | Path, shrink: int) -> pyvips.Image:
    """Decodifica a imagem usando libvips com suporte a shrink nativo."""
    path_str = str(file_path)
    if shrink > 1:
        try:
            return pyvips.Image.new_from_file(path_str, shrink=shrink)
        except Exception as exc:
            logger.debug(
                f"Shrink nativo no Pyvips falhou para {file_path}, usando fallback: {exc}"
            )
            img = pyvips.Image.new_from_file(path_str, access="sequential")
            return img.shrink(shrink, shrink)
    return pyvips.Image.new_from_file(path_str, access="sequential")


def _vips_auto_detect_format(vips_img: pyvips.Image) -> tuple[pyvips.Image, ImageFormat]:
    """Detecta o formato nativo e ajusta o espaço de cor para sRGB se necessário."""
    target_cs = "rgb16" if vips_img.format == "ushort" else "srgb"

    if vips_img.interpretation == "cmyk":
        vips_img = vips_img.colourspace(target_cs)
        return vips_img, (ImageFormat.RGBA if vips_img.bands == 4 else ImageFormat.RGB)

    bands = vips_img.bands

    if bands == 1:
        return vips_img, ImageFormat.GRAY
    elif bands == 2:
        return vips_img, ImageFormat.GRAY_ALPHA
    elif bands == 3:
        if vips_img.interpretation not in ("srgb", "rgb16"):
            vips_img = vips_img.colourspace(target_cs)
        return vips_img, ImageFormat.RGB
    elif bands == 4:
        if vips_img.interpretation not in ("srgb", "rgb16"):
            vips_img = vips_img.colourspace(target_cs)
        return vips_img, ImageFormat.RGBA
    else:
        # Imagens multiespectrais
        vips_img = vips_img.colourspace(target_cs)
        return vips_img, ImageFormat.RGB


def _vips_convert_to_requested_format(
    vips_img: pyvips.Image,
    target_format: ImageFormat,
) -> pyvips.Image:
    """Converte o pipeline da libvips para o formato explicitamente solicitado."""
    opaque_val = _vips_opaque_alpha(vips_img)
    target_cs = "rgb16" if vips_img.format == "ushort" else "srgb"

    if (
        target_format != ImageFormat.CMYK
        and vips_img.bands >= 3
        and vips_img.interpretation not in ("srgb", "rgb16")
    ):
        vips_img = vips_img.colourspace(target_cs)

    bands = vips_img.bands

    if target_format == ImageFormat.RGBA:
        if bands == 1:
            return vips_img.colourspace(target_cs).bandjoin(opaque_val)
        elif bands == 2:
            gray = vips_img[0].colourspace(target_cs)
            return gray.bandjoin(vips_img[1])
        elif bands == 3:
            return vips_img.bandjoin(opaque_val)
        elif bands > 4:
            return vips_img.extract_band(0, n=4)
        return vips_img

    elif target_format == ImageFormat.RGB:
        if bands == 1:
            return vips_img.colourspace(target_cs)
        elif bands == 2:
            return vips_img[0].colourspace(target_cs)
        elif bands == 3:
            return vips_img
        return vips_img.extract_band(0, n=3)

    elif target_format == ImageFormat.GRAY:
        if bands == 1:
            return vips_img
        elif bands == 2:
            return vips_img.extract_band(0)
        return vips_img.colourspace("b-w").extract_band(0)

    elif target_format == ImageFormat.GRAY_ALPHA:
        if bands == 1:
            return vips_img.bandjoin(opaque_val)
        elif bands == 2:
            return vips_img
        gray = vips_img.colourspace("b-w").extract_band(0)
        alpha = (
            vips_img[3]
            if bands == 4
            else (pyvips.Image.black(vips_img.width, vips_img.height) + opaque_val).cast(
                vips_img.format
            )
        )
        return gray.bandjoin(alpha)

    elif target_format == ImageFormat.CMYK:
        if vips_img.interpretation != "cmyk":
            vips_img = vips_img.colourspace("cmyk")
        if vips_img.bands > 4:
            return vips_img.extract_band(0, n=4)
        return vips_img

    return vips_img


def _vips_to_numpy(vips_img: pyvips.Image) -> np.ndarray:
    """Converte a imagem libvips para ndarray NumPy sem cópias redundantes."""
    mem = vips_img.write_to_memory()
    target_dtype = _VIPS_FORMAT_TO_DTYPE.get(vips_img.format, np.dtype(np.uint8))
    arr = np.frombuffer(mem, dtype=target_dtype).reshape(
        (vips_img.height, vips_img.width, vips_img.bands)
    )
    if arr.ndim == 2:
        return arr[..., np.newaxis]
    return arr


def _numpy_to_vips(data: np.ndarray, format: ImageFormat) -> pyvips.Image:
    """Cria uma imagem libvips a partir de uma matriz NumPy em memória."""
    h, w = data.shape[:2]
    bands = format.channels
    vips_format = _DTYPE_TO_VIPS_FORMAT.get(np.dtype(data.dtype), "uchar")
    contiguous = np.ascontiguousarray(data)
    return pyvips.Image.new_from_memory(contiguous.data, w, h, bands, vips_format)


def _vips_save_file(
    vips_img: pyvips.Image,
    file_path: Path,
    format: ImageFormat,
    options: SaveOptions,
) -> None:
    """Grava o arquivo no disco com as opções de qualidade e compressão configuradas."""
    ext = file_path.suffix.lower()
    path_str = str(file_path)

    if options.dpi is not None:
        vips_img = vips_img.copy(
            xres=float(options.dpi[0]) / 25.4,
            yres=float(options.dpi[1]) / 25.4,
        )

    if ext in (".jpg", ".jpeg"):
        if format in (ImageFormat.RGBA, ImageFormat.GRAY_ALPHA) or vips_img.hasalpha():
            bg = (
                [options.bg_color[0]]
                if vips_img.bands <= 2 or format == ImageFormat.GRAY_ALPHA
                else list(options.bg_color[:3])
            )
            vips_img = vips_img.flatten(background=bg)
        vips_img.jpegsave(path_str, Q=options.quality, strip=options.strip_metadata)
    elif ext == ".png":
        png_kwargs: dict[str, Any] = {
            "compression": options.compression_level,
            "strip": options.strip_metadata,
        }
        if vips_img.format == "ushort":
            png_kwargs["bitdepth"] = 16
        vips_img.pngsave(path_str, **png_kwargs)
    elif ext == ".webp":
        vips_img.webpsave(
            path_str,
            Q=options.quality,
            lossless=options.lossless,
            strip=options.strip_metadata,
        )
    else:
        vips_img.write_to_file(path_str)


class PyvipsBackend(AbstractImageIO):
    """Backend de leitura e escrita de imagens de alta performance baseado na libvips."""

    def __init__(self) -> None:
        if pyvips is None:
            raise ImportError(
                "pyvips não está instalado. Instale com 'uv add pyvips' para utilizar este backend."
            )

    def get_size(self, file_path: str | Path) -> tuple[int, int]:
        """Extrai as dimensões da imagem lendo apenas o cabeçalho (sem decodificar pixels)."""
        vips_img = pyvips.Image.new_from_file(str(file_path), access="sequential")
        return (vips_img.width, vips_img.height)

    def read(
        self,
        file_path: str | Path,
        format: ImageFormat | None = None,
        shrink: int = 1,
        roi: Region | None = None,
    ) -> tuple[np.ndarray, ImageFormat, tuple[int, int]]:
        """Lê e decodifica a imagem com suporte a streaming e shrink nativo."""
        path_str = str(file_path)
        if not Path(file_path).exists():
            raise FileNotFoundError(
                f"Não foi possível carregar a imagem em: {file_path}"
            )

        # Obtém tamanho original
        orig_img = pyvips.Image.new_from_file(path_str, access="sequential")
        orig_size = (orig_img.width, orig_img.height)

        vips_img = _vips_decode(path_str, shrink)

        if format is None:
            vips_img, resolved_format = _vips_auto_detect_format(vips_img)
        elif format in (ImageFormat.PRGBA, ImageFormat.RGBX):
            base_req = (
                ImageFormat.RGBA if format == ImageFormat.PRGBA else ImageFormat.RGB
            )
            vips_img = _vips_convert_to_requested_format(vips_img, base_req)
            resolved_format = base_req
        elif format in (ImageFormat.BGR, ImageFormat.BGRA):
            base_req = (
                ImageFormat.RGBA if format == ImageFormat.BGRA else ImageFormat.RGB
            )
            vips_img = _vips_convert_to_requested_format(vips_img, base_req)
            resolved_format = base_req
        else:
            vips_img = _vips_convert_to_requested_format(vips_img, format)
            resolved_format = format

        if roi is not None:
            roi_int = roi.to_int()
            x, y = roi_int.top_left
            w, h = roi_int.size
            vips_img = vips_img.crop(x, y, w, h)

        data = _vips_to_numpy(vips_img)

        if format == ImageFormat.PRGBA:
            data = convert_image_format(data, ImageFormat.RGBA, ImageFormat.PRGBA)
            resolved_format = ImageFormat.PRGBA
        elif format == ImageFormat.RGBX:
            data = convert_image_format(data, ImageFormat.RGB, ImageFormat.RGBX)
            resolved_format = ImageFormat.RGBX
        elif format == ImageFormat.BGR:
            data = convert_image_format(data, ImageFormat.RGB, ImageFormat.BGR)
            resolved_format = ImageFormat.BGR
        elif format == ImageFormat.BGRA:
            data = convert_image_format(data, ImageFormat.RGBA, ImageFormat.BGRA)
            resolved_format = ImageFormat.BGRA

        return data, resolved_format, orig_size

    def write(
        self,
        file_path: str | Path,
        data: AbstractImageBuffer | np.ndarray,
        format: ImageFormat,
        options: SaveOptions | None = None,
    ) -> None:
        """Codifica e grava a imagem no disco usando libvips multithread."""
        options = options or SaveOptions()
        path = Path(file_path)

        img_arr = np.asarray(data)

        if format == ImageFormat.PRGBA:
            img_arr = convert_image_format(img_arr, ImageFormat.PRGBA, ImageFormat.RGBA)
            format = ImageFormat.RGBA
        elif format == ImageFormat.RGBX:
            img_arr = img_arr[..., :3]
            format = ImageFormat.RGB
        elif format == ImageFormat.BGR:
            img_arr = convert_image_format(img_arr, ImageFormat.BGR, ImageFormat.RGB)
            format = ImageFormat.RGB
        elif format == ImageFormat.BGRA:
            img_arr = convert_image_format(img_arr, ImageFormat.BGRA, ImageFormat.RGBA)
            format = ImageFormat.RGBA

        vips_img = _numpy_to_vips(img_arr, format)
        _vips_save_file(vips_img, path, format, options)

    def read_large(
        self,
        file_path: str | Path,
        format: ImageFormat | None = None,
        shrink: int = 1,
        roi: Region | None = None,
    ) -> tuple[Any, ImageFormat]:
        """Abre imagens de altíssima resolução (>=8192px) via streaming sob demanda em C."""
        stream_buf = VipsStreamingBuffer(
            file_path, target_format=format, shrink=shrink, roi=roi
        )
        return stream_buf, stream_buf._target_format


class VipsStreamingBuffer(AbstractImageBuffer):
    """Buffer de streaming sob demanda baseado em libvips para imagens gigantes."""

    def __init__(
        self,
        file_path: str | Path,
        target_format: ImageFormat | None = ImageFormat.RGBA,
        shrink: int = 1,
        roi: Region | None = None,
    ) -> None:
        if pyvips is None:
            raise RuntimeError("pyvips não está disponível no sistema.")

        if not Path(file_path).exists():
            raise FileNotFoundError(
                f"Não foi possível carregar a imagem em: {file_path}"
            )

        self._path: str | None = str(file_path)
        if shrink > 1:
            try:
                self._vimg = pyvips.Image.new_from_file(
                    self._path, access="random", shrink=shrink
                )
            except Exception:
                self._vimg = pyvips.Image.new_from_file(
                    self._path, access="random"
                ).shrink(shrink, shrink)
        else:
            self._vimg = pyvips.Image.new_from_file(self._path, access="random")

        # Converte espaço de cor e bandas (incluindo CMYK, GRAY e GRAY_ALPHA) de forma lazy em C
        if target_format is None:
            self._vimg, self._target_format = _vips_auto_detect_format(self._vimg)
        else:
            self._vimg = _vips_convert_to_requested_format(self._vimg, target_format)
            self._target_format = target_format

        if roi is not None:
            roi_int = roi.to_int()
            x1, y1 = roi_int.top_left
            w, h = roi_int.size
            self._vimg = self._vimg.crop(x1, y1, w, h)

    @property
    def shape(self) -> tuple[int, ...]:
        return (self._vimg.height, self._vimg.width, self._vimg.bands)

    @property
    def dtype(self) -> np.dtype:
        return _VIPS_FORMAT_TO_DTYPE.get(self._vimg.format, np.dtype(np.uint8))

    @property
    def ndim(self) -> int:
        return 3

    def __array__(self, dtype: Any = None) -> np.ndarray:
        mem = self._vimg.write_to_memory()
        arr = np.frombuffer(mem, dtype=self.dtype).reshape(self.shape)
        return np.asarray(arr, dtype=dtype)

    @classmethod
    def from_vips_image(
        cls, vimg: pyvips.Image, target_format: ImageFormat = ImageFormat.RGBA
    ) -> VipsStreamingBuffer:
        """Instancia um VipsStreamingBuffer diretamente a partir de um objeto pyvips.Image já processado."""
        inst = cls.__new__(cls)
        inst._path = None
        inst._target_format = target_format
        inst._vimg = vimg
        return inst

    def get_lod(
        self, level: int, threshold_pixels: int | None = None
    ) -> VipsStreamingBuffer:
        """Gera um buffer de streaming reduzido em tempo real usando shrink nativo em C."""
        if level <= 0:
            return self
        shrink_factor = 2**level
        shrunk_vimg = self._vimg.shrink(shrink_factor, shrink_factor)
        return self.from_vips_image(shrunk_vimg, self._target_format)

    @property
    def size(self) -> tuple[int, int]:
        return (self._vimg.width, self._vimg.height)

    def __getitem__(self, key: Any) -> np.ndarray:
        if key is Ellipsis:
            mem = self._vimg.write_to_memory()
            return np.frombuffer(mem, dtype=self.dtype).reshape(self.shape)

        if isinstance(key, tuple) and len(key) >= 2:
            slice_y, slice_x = key[0], key[1]
            if not isinstance(slice_y, slice) or not isinstance(slice_x, slice):
                raise TypeError(
                    f"Índices de VipsStreamingBuffer devem ser slices, recebeu: {type(slice_y)}, {type(slice_x)}"
                )

            y_start, y_stop, y_step = slice_y.indices(self._vimg.height)
            x_start, x_stop, x_step = slice_x.indices(self._vimg.width)

            y_range = range(y_start, y_stop, y_step)
            x_range = range(x_start, x_stop, x_step)

            if len(y_range) == 0 or len(x_range) == 0:
                empty = np.zeros(
                    (len(y_range), len(x_range), self._vimg.bands), dtype=self.dtype
                )
                return empty[:, :, key[2]] if len(key) >= 3 else empty

            valid_y0 = min(y_range[0], y_range[-1])
            valid_y1 = max(y_range[0], y_range[-1]) + 1
            valid_x0 = min(x_range[0], x_range[-1])
            valid_x1 = max(x_range[0], x_range[-1]) + 1

            w = valid_x1 - valid_x0
            h = valid_y1 - valid_y0

            cropped = self._vimg.crop(valid_x0, valid_y0, w, h)
            mem = cropped.write_to_memory()
            arr = np.frombuffer(mem, dtype=self.dtype).reshape((h, w, self._vimg.bands))

            rel_y = slice(
                None if y_step > 0 else h - 1,
                None,
                y_step,
            )
            rel_x = slice(
                None if x_step > 0 else w - 1,
                None,
                x_step,
            )
            arr = arr[rel_y, rel_x]

            if len(key) >= 3:
                return arr[:, :, key[2]]
            return arr

        raise TypeError(
            f"Tipo de índice não suportado no VipsStreamingBuffer: {type(key)}"
        )
