from __future__ import annotations

import math
from abc import ABC
from typing import Any

import numpy as np

from anicrop.blend import BLEND_MODE, blend_clip
from anicrop.enums import BlendMode
from anicrop.image import Image
from anicrop.spatial import Region
from anicrop.stack import NamedStack
from anicrop.transform import (
    mat_position,
    mat_scale,
)


class EditLayer(ABC):
    """Represents a destructive edit applied to a base layer.

    Attributes:
        image: The pixel data of the edit (the 'patch').
        position: The region where this edit is applied relative to the parent layer.
        name: An optional name for the edit (useful for history/undo stacks).
        opacity: The opacity of this specific edit (0.0 to 1.0).
        blend_mode: How this edit blends with the base layer.
    """

    def __init__(
        self,
        image: Image,
        region: Region,
        matrix: np.ndarray,
        blend_mode: BlendMode = BlendMode.NORMAL,
        name: str = "Edit",
        visible: bool = True,
    ):
        self._image = image
        self._region = region
        self.blend_mode = blend_mode
        self.name = name
        self.visible = visible
        self._matrix = matrix
        self._lod_cache: dict[int, tuple[Image, np.ndarray]] = {}

    @property
    def region(self) -> Region:
        return self._region

    @property
    def image(self) -> Image:
        return self._image

    @property
    def matrix(self) -> np.ndarray:
        return self._matrix

    @property
    def local_matrix(self) -> np.ndarray:
        return self.matrix @ mat_position(self.region)

    def clear_lod_cache(self) -> None:
        """Limpa o cache de LOD de imagens grandes."""
        self._lod_cache.clear()

    def get_lod(self, scale_factor: float) -> tuple[Image, np.ndarray]:
        """Returns (lod_image, m_local) based on the target scale factor."""
        n = math.floor(-math.log2(scale_factor))

        if scale_factor >= 1.0 or n <= 0:
            return self._image, self.local_matrix

        if n in self._lod_cache:
            return self._lod_cache[n]

        lod_factor = 2.0 ** (-n)
        m_adjust = mat_scale(1.0 / lod_factor, 1.0 / lod_factor)
        m_local = self.local_matrix @ m_adjust

        lod_image = self._image.get_lod(n)
        self._lod_cache[n] = (lod_image, m_local)
        return lod_image, m_local

    def blend_into(
        self, layer_image: Image, edit_image: Image, dst_region: Region
    ) -> None:
        """Aplica a mesclagem padrão dos pixels da edição dentro do retângulo de destino."""
        blend = BLEND_MODE[self.blend_mode]
        blend(layer_image.view(dst_region), edit_image)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r}, visible={self.visible}, blend_mode={self.blend_mode})"

    def cache_state(self) -> dict[str, Any]:
        """Retorna estado observável para cache incremental."""
        mat = np.ascontiguousarray(self.local_matrix + 0.0, dtype=np.float64)
        return {
            "visible": self.visible,
            "blend_mode": self.blend_mode,
            "region": self._region,
            "local_matrix": mat.tobytes(),
        }

    def close(self) -> None:
        """Fecha e libera os recursos do buffer de imagem associado a este EditLayer."""
        self._image.close()
        for lod_img, _ in self._lod_cache.values():
            lod_img.close()
        self._lod_cache.clear()


class CropEditLayer(EditLayer):
    """Edição de recorte que aplica BlendMode.CLIP e zera toda a área externa da camada."""

    def __init__(
        self,
        image: Image,
        region: Region,
        matrix: np.ndarray,
        blend_mode: BlendMode = BlendMode.CLIP,
        name: str = "Crop",
        visible: bool = True,
    ):
        super().__init__(
            image,
            region,
            matrix,
            blend_mode=BlendMode.CLIP,
            name=name,
            visible=visible,
        )

    def __repr__(self) -> str:
        return f"CropEditLayer(name={self.name!r}, visible={self.visible})"

    def blend_into(
        self, layer_image: Image, edit_image: Image, dst_region: Region
    ) -> None:
        """Aplica o recorte e zera qualquer pixel fora do retângulo de destino."""
        blend_clip(layer_image.view(dst_region), edit_image)
        layer_image.clear_rect(dst_region, invert=True)


EDIT_LAYER_MAP: dict[BlendMode, type[EditLayer]] = {
    BlendMode.CLIP: CropEditLayer,
}


class EditStack(NamedStack[EditLayer]):
    """Contêiner especializado para a fila sequencial de edições e patches de uma camada."""

    _item_type_name: str = "Edit"

    def _validate_item(self, item: EditLayer) -> None:
        if not isinstance(item, EditLayer):
            raise TypeError(f"Expected EditLayer, got {type(item).__name__}")

    def close(self) -> None:
        """Fecha e libera os buffers de imagem de todas as edições desta pilha."""
        for edit in self._items:
            edit.close()
