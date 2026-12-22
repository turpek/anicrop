from __future__ import annotations

import threading
from typing import Any

import numpy as np

from anicrop.enums import ImageFormat
from anicrop.image import Image
from anicrop.interfaces.buffer import AbstractScratchBuffer
from anicrop.spatial import Region


class ScratchBuffer(threading.local, AbstractScratchBuffer):
    """Buffer temporário reutilizável e thread-local com alocação preguiçosa sob demanda."""

    def __init__(self) -> None:
        self._image: Image | None = None
        self._size: tuple[int, int] = (0, 0)
        self._format: ImageFormat = ImageFormat.RGBA
        self._dtype: np.dtype = np.dtype(np.uint8)
        self._used: bool = False

    @property
    def was_used(self) -> bool:
        """Indica se o buffer foi acessado desde a última chamada a configure."""
        return self._used

    def configure(
        self,
        size: tuple[float, float],
        fmt: ImageFormat = ImageFormat.RGBA,
        dtype: Any = np.uint8,
    ) -> ScratchBuffer:
        """Configura as dimensões mínimas e o formato desejado para o próximo acesso."""
        w_raw, h_raw = float(size[0]), float(size[1])
        if w_raw <= 0.0 or h_raw <= 0.0:
            raise ValueError(
                f"ScratchBuffer dimensions must be greater than zero, got {size}."
            )
        self._size = (max(1, int(round(w_raw))), max(1, int(round(h_raw))))
        self._format = fmt
        self._dtype = np.dtype(dtype)
        self._used = False
        return self

    def _ensure_allocated(self) -> Image:
        """Aloca ou reaproveita o array de imagem subjacente, expandindo por fator 1.5x."""
        w, h = self._size
        if self._image is None:
            self._image = Image.new((w, h), self._format, dtype=self._dtype)
        elif self._image.format != self._format or self._image.dtype != self._dtype:
            self._image.close()
            self._image = None
            self._image = Image.new((w, h), self._format, dtype=self._dtype)
        elif self._image.width < w or self._image.height < h:
            current_w = self._image.width
            current_h = self._image.height
            new_w = max(w, int(current_w * 1.5)) if w > current_w else current_w
            new_h = max(h, int(current_h * 1.5)) if h > current_h else current_h
            self._image.close()
            self._image = None
            self._image = Image.new((new_w, new_h), self._format, dtype=self._dtype)

        return self._image.view(Region.from_size(w, h))

    def __getitem__(self, region: Region) -> np.ndarray:
        """Retorna o slice NumPy da região requisitada após garantir a alocação."""
        self._used = True
        view = self._ensure_allocated()
        return view[region]

    def close(self) -> None:
        """Fecha e descarta a imagem alocada liberando arquivos de disco ou memória."""
        if self._image is not None:
            self._image.close()
            self._image = None
        self._used = False
