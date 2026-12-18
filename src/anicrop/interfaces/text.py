from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from anicrop.image import Image
    from anicrop.text import EditText


class AbstractTextRenderer(ABC):
    """Contrato formal para motores de medição e rasterização de texto."""

    @abstractmethod
    def measure(
        self,
        edit_text: EditText,
        max_width: float | None = None,
    ) -> tuple[float, float]:
        """Mede as dimensões lógicas (largura, altura) do texto em escala 1.0."""
        pass

    @abstractmethod
    def render(
        self,
        edit_text: EditText,
        *,
        max_width: float | None = None,
        scale: float = 1.0,
        dtype: Any = np.uint8,
    ) -> Image:
        """Rasteriza o texto em uma Image RGBA na escala efetiva solicitada."""
        pass
