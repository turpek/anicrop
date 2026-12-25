from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import imagesize  # type: ignore[import-untyped]
import numpy as np

from anicrop.buffer import MMapBuffer
from anicrop.color import convert_bgr_to_format, convert_image_format, dtype_max_value
from anicrop.enums import ImageFormat
from anicrop.interfaces.io import AbstractImageIO, SaveOptions

if TYPE_CHECKING:
    from anicrop.interfaces.buffer import AbstractImageBuffer
    from anicrop.spatial import Region


def _cv2_imread_windows(
    file_path: str | Path,
    flags: int = cv2.IMREAD_UNCHANGED,
) -> np.ndarray | None:
    """Lê imagens no Windows tratando caminhos com caracteres especiais via np.fromfile."""
    path = Path(file_path)
    path_str = str(path)
    if not path_str.isascii():
        if not path.exists():
            return None
        try:
            buf = np.fromfile(path_str, dtype=np.uint8)
            if buf.size == 0:
                return None
            return cv2.imdecode(buf, flags)
        except Exception as exc:
            raise OSError(f"Falha ao ler dados da imagem no Windows em: {file_path}") from exc
    return cv2.imread(path_str, flags)


def _cv2_imwrite_windows(
    file_path: str | Path,
    img: np.ndarray,
    params: list[int] | None = None,
) -> bool:
    """Grava imagens no Windows tratando caminhos com caracteres especiais via cv2.imencode."""
    path = Path(file_path)
    path_str = str(path)
    if not path_str.isascii():
        try:
            ext = path.suffix.lower()
            success, buf = cv2.imencode(ext, img, params or [])
            if not success:
                return False
            buf.tofile(path_str)
            return True
        except Exception as exc:
            raise OSError(f"Falha ao gravar arquivo de imagem no Windows em: {file_path}") from exc
    return bool(cv2.imwrite(path_str, img, params or []))


def _cv2_imread_posix(
    file_path: str | Path,
    flags: int = cv2.IMREAD_UNCHANGED,
) -> np.ndarray | None:
    """Lê imagens em sistemas POSIX com chamada direta ao OpenCV C runtime."""
    return cv2.imread(str(file_path), flags)


def _cv2_imwrite_posix(
    file_path: str | Path,
    img: np.ndarray,
    params: list[int] | None = None,
) -> bool:
    """Grava imagens em sistemas POSIX com chamada direta ao OpenCV C runtime."""
    return bool(cv2.imwrite(str(file_path), img, params or []))


if sys.platform == "win32":
    _cv2_imread = _cv2_imread_windows
    _cv2_imwrite = _cv2_imwrite_windows
else:
    _cv2_imread = _cv2_imread_posix
    _cv2_imwrite = _cv2_imwrite_posix


def _decode_raw(file_path: str | Path) -> tuple[np.ndarray, int]:
    """Decodifica o array cru do arquivo e identifica o número de canais nativos."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Não foi possível carregar a imagem em: {file_path}")

    raw_data = _cv2_imread(path, cv2.IMREAD_UNCHANGED)
    if raw_data is None:
        raise OSError(f"Falha ao decodificar a imagem em: {file_path}")

    native_channels = 1 if raw_data.ndim == 2 else raw_data.shape[2]
    return raw_data, native_channels


_NATIVE_AUTO_FORMATS: dict[int, ImageFormat] = {
    1: ImageFormat.GRAY,
    2: ImageFormat.GRAY_ALPHA,
    3: ImageFormat.RGB,
    4: ImageFormat.RGBA,
}


def _auto_detect_format(
    data: np.ndarray, channels: int
) -> tuple[np.ndarray, ImageFormat]:
    """Detecta o formato nativo da imagem crua e converte BGR para o padrão RGB do anicrop."""
    target_format = _NATIVE_AUTO_FORMATS.get(channels, ImageFormat.RGB)
    return convert_bgr_to_format(data, target_format), target_format


def _convert_to_requested_format(
    data: np.ndarray,
    channels: int,
    target_format: ImageFormat,
) -> np.ndarray:
    """Converte os dados lidos do OpenCV para o formato explicitamente solicitado."""
    return convert_bgr_to_format(data, target_format)


def _apply_shrink_and_roi(
    data: np.ndarray,
    orig_size: tuple[int, int],
    shrink: int,
    roi: Region | None,
) -> np.ndarray:
    """Aplica subamostragem (shrink) e recorte de região (ROI) aos pixels decodificados."""
    orig_w, orig_h = orig_size

    if shrink > 1:
        target_w = max(1, orig_w // shrink)
        target_h = max(1, orig_h // shrink)
        data = cv2.resize(data, (target_w, target_h), interpolation=cv2.INTER_AREA)
        if data.ndim == 2:
            data = data[..., np.newaxis]

    if roi is not None:
        roi_int = roi.to_int()
        x1, y1 = roi_int.top_left
        x2, y2 = roi_int.bottom_right
        data = data[y1:y2, x1:x2]

    return data


def _to_uint8_for_jpeg(img_arr: np.ndarray) -> np.ndarray:
    """Normaliza arrays uint16/float32 para uint8 antes da codificação JPEG."""
    if img_arr.dtype == np.uint8:
        return img_arr
    max_val = dtype_max_value(img_arr.dtype)
    return np.clip(
        np.round((img_arr.astype(np.float32) / max_val) * 255.0), 0, 255
    ).astype(np.uint8)


def _flatten_alpha_to_background(
    img_arr: np.ndarray,
    format: ImageFormat,
    bg_color: tuple[int, ...],
) -> np.ndarray:
    """Mescla o canal alfa contra a cor sólida de fundo para formatos sem suporte a transparência."""
    max_val = dtype_max_value(img_arr.dtype)
    scale_to_u8 = 255.0 / max_val

    if format == ImageFormat.RGBA:
        alpha = img_arr[..., 3:4].astype(np.float32) / max_val
        bg = np.array(bg_color[:3], dtype=np.float32)
        rgb = img_arr[..., :3].astype(np.float32) * scale_to_u8
        flattened = np.clip(
            np.round(rgb * alpha + bg * (1.0 - alpha)), 0, 255
        ).astype(np.uint8)
        return cv2.cvtColor(flattened, cv2.COLOR_RGB2BGR)

    elif format == ImageFormat.BGRA:
        alpha = img_arr[..., 3:4].astype(np.float32) / max_val
        bg = np.array(bg_color[:3][::-1], dtype=np.float32)
        bgr = img_arr[..., :3].astype(np.float32) * scale_to_u8
        return np.clip(
            np.round(bgr * alpha + bg * (1.0 - alpha)), 0, 255
        ).astype(np.uint8)

    elif format == ImageFormat.GRAY_ALPHA:
        alpha = img_arr[..., 1:2].astype(np.float32) / max_val
        bg_gray = float(bg_color[0])
        gray = img_arr[..., 0:1].astype(np.float32) * scale_to_u8
        flattened = np.clip(
            np.round(gray * alpha + bg_gray * (1.0 - alpha)), 0, 255
        ).astype(np.uint8)
        return flattened[:, :, 0]

    return _to_uint8_for_jpeg(img_arr)


def _prepare_bgr_for_export(
    data: np.ndarray,
    format: ImageFormat,
    ext: str,
    options: SaveOptions,
) -> np.ndarray:
    """Converte a matriz do anicrop para o layout de canais esperado pelo OpenCV."""
    is_jpeg = ext in (".jpg", ".jpeg")

    if format == ImageFormat.PRGBA:
        rgba = convert_image_format(data, ImageFormat.PRGBA, ImageFormat.RGBA)
        return _prepare_bgr_for_export(rgba, ImageFormat.RGBA, ext, options)

    if format == ImageFormat.RGBX:
        out = cv2.cvtColor(data[..., :3], cv2.COLOR_RGB2BGR)
        return _to_uint8_for_jpeg(out) if is_jpeg else out

    if is_jpeg and format in (ImageFormat.RGBA, ImageFormat.GRAY_ALPHA, ImageFormat.BGRA):
        return _flatten_alpha_to_background(data, format, options.bg_color)

    if format in (ImageFormat.BGR, ImageFormat.BGRA):
        return _to_uint8_for_jpeg(data) if is_jpeg else data

    if format == ImageFormat.RGBA:
        return cv2.cvtColor(data, cv2.COLOR_RGBA2BGRA)
    elif format == ImageFormat.RGB:
        out = cv2.cvtColor(data, cv2.COLOR_RGB2BGR)
        return _to_uint8_for_jpeg(out) if is_jpeg else out
    elif format == ImageFormat.GRAY_ALPHA:
        gray_bgr = cv2.cvtColor(data[..., 0], cv2.COLOR_GRAY2BGR)
        return np.dstack([gray_bgr, data[..., 1]])
    elif format == ImageFormat.GRAY:
        out = data[..., 0] if data.ndim == 3 else data
        return _to_uint8_for_jpeg(out) if is_jpeg else out

    return _to_uint8_for_jpeg(data) if is_jpeg else data


def _build_opencv_params(ext: str, options: SaveOptions) -> list[int]:
    """Mapeia as SaveOptions para a lista de parâmetros de gravação do OpenCV."""
    params: list[int] = []
    if ext in (".jpg", ".jpeg"):
        params.extend([cv2.IMWRITE_JPEG_QUALITY, options.quality])
    elif ext == ".png":
        params.extend([cv2.IMWRITE_PNG_COMPRESSION, options.compression_level])
    elif ext == ".webp":
        quality_val = 101 if options.lossless else options.quality
        params.extend([cv2.IMWRITE_WEBP_QUALITY, quality_val])
    return params


class OpenCVBackend(AbstractImageIO):
    """Backend modular de leitura e escrita de imagens baseado no OpenCV."""

    def get_size(self, file_path: str | Path) -> tuple[int, int]:
        """Extrai as dimensões lendo apenas o cabeçalho do arquivo."""
        width, height = imagesize.get(str(file_path))
        if width > 0 and height > 0:
            return (width, height)

        # Fallback: decodifica via OpenCV caso seja formato não suportado pelo imagesize
        raw_data, _ = _decode_raw(file_path)
        return (raw_data.shape[1], raw_data.shape[0])

    def read(
        self,
        file_path: str | Path,
        format: ImageFormat | None = None,
        shrink: int = 1,
        roi: Region | None = None,
    ) -> tuple[np.ndarray, ImageFormat, tuple[int, int]]:
        """Lê e decodifica a imagem a partir do disco."""
        raw_data, native_channels = _decode_raw(file_path)
        orig_size = (raw_data.shape[1], raw_data.shape[0])

        if format is None:
            data, resolved_format = _auto_detect_format(raw_data, native_channels)
        else:
            data = _convert_to_requested_format(raw_data, native_channels, format)
            resolved_format = format

        data = _apply_shrink_and_roi(data, orig_size, shrink, roi)
        return data, resolved_format, orig_size

    def write(
        self,
        file_path: str | Path,
        data: AbstractImageBuffer | np.ndarray,
        format: ImageFormat,
        options: SaveOptions | None = None,
    ) -> None:
        """Codifica e grava a matriz de pixels no disco."""
        options = options or SaveOptions()
        path = Path(file_path)
        ext = path.suffix.lower()

        img_arr = np.asarray(data)
        bgr_data = _prepare_bgr_for_export(img_arr, format, ext, options)
        params = _build_opencv_params(ext, options)

        success = _cv2_imwrite(path, bgr_data, params)
        if not success:
            raise IOError(f"Falha ao salvar imagem em: {file_path}")

    def read_large(
        self,
        file_path: str | Path,
        format: ImageFormat | None = None,
        shrink: int = 1,
        roi: Region | None = None,
    ) -> tuple[MMapBuffer, ImageFormat]:
        """Abre imagens de altíssima resolução (>=8192px) convertendo para MMapBuffer em disco."""
        image_format = format or ImageFormat.RGBA

        raw_data, native_channels = _decode_raw(file_path)
        orig_size = (raw_data.shape[1], raw_data.shape[0])
        data = _convert_to_requested_format(raw_data, native_channels, image_format)
        data = _apply_shrink_and_roi(data, orig_size, shrink, roi)
        mmap_buffer = MMapBuffer.from_array(data)
        return mmap_buffer, image_format
