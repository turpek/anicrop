from __future__ import annotations

from collections.abc import Callable
from typing import Any

import cv2
import numpy as np

from anicrop.color import cast_to_dtype, convert_image_format, dtype_max_value
from anicrop.command import SliceCommand
from anicrop.edit_layer import EditLayer
from anicrop.effect import Effect
from anicrop.enums import BlendMode, ImageFormat, InterpMode
from anicrop.history import Track
from anicrop.image import Image
from anicrop.spatial import Region, rect_to_region
from anicrop.transform import calculate_new_rect


def _zero_outside_region(image: Image, region: Region) -> None:
    """Zero out all channels outside region so non-inverted masks clear surrounding padding."""
    region_int = region.to_int()
    x0, y0 = region_int.top_left
    dw, dh = region_int.size
    x1 = min(image.width, x0 + dw)
    y1 = min(image.height, y0 + dh)
    x0 = max(0, x0)
    y0 = max(0, y0)
    arr = image[...]
    if y0 > 0:
        arr[:y0, :] = 0
    if y1 < image.height:
        arr[y1:, :] = 0
    if x0 > 0:
        arr[y0:y1, :x0] = 0
    if x1 < image.width:
        arr[y0:y1, x1:] = 0


class Mask(EditLayer, Effect):
    """Retalho de edição que modula a opacidade / canal Alfa de uma camada ou grupo."""

    @classmethod
    def history_spec(cls) -> dict[str, Track]:
        return {
            "__setitem__": Track(SliceCommand),
        }

    def __init__(
        self,
        image: Image,
        region: Region,
        matrix: np.ndarray,
        invert: bool = False,
        visible: bool = True,
        name: str = "Mask",
    ):
        super().__init__(
            image, region, matrix, BlendMode.NORMAL, name, visible=visible
        )
        self.invert = invert
        self._revision: int = 0

    def __copy__(self) -> Mask:
        return self.__class__(
            self._image,
            self.region,
            self._matrix.copy(),
            invert=self.invert,
            visible=self.visible,
            name=self.name,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Mask):
            return False
        return (
            self.visible == other.visible
            and self.invert == other.invert
            and self.name == other.name
            and self.region == other.region
            and np.array_equal(self.local_matrix, other.local_matrix)
            and self._image is other._image
        )

    def cache_state(self) -> dict[str, Any]:
        """Retorna estado observável para cache incremental."""
        state = super().cache_state()
        state["invert"] = self.invert
        state["revision"] = self._revision
        return state

    def __getitem__(self, item: Any) -> np.ndarray:
        """Acesso direto à fatia do buffer de imagem da máscara."""
        return self._image[item]

    def __setitem__(self, item: Any, value: Any) -> None:
        """Escrita direta na fatia do buffer de imagem da máscara."""
        self._image[item] = value
        self._revision += 1

    def projected_region(self, matrix: np.ndarray) -> Region:
        """Calcula a Region projetada da máscara combinando a matriz externa com a sua matriz local."""
        mask_matrix = matrix @ self.local_matrix
        rect = calculate_new_rect(mask_matrix, self.region.size)
        return rect_to_region(rect)

    def get_padding(
        self, matrix: np.ndarray | None = None
    ) -> tuple[int, int, int, int]:
        """Retorna a margem necessária. Máscaras apenas restringem área, portanto padding é zero."""
        return (0, 0, 0, 0)

    def _extract_luma(self, mask_img: Image) -> np.ndarray:
        """Extrai matriz 2D de luminância normalizada [0.0, 1.0] a partir de qualquer formato e dtype."""
        data = mask_img[...]
        max_val = dtype_max_value(data.dtype)
        if mask_img.format in (ImageFormat.GRAY, ImageFormat.GRAY_ALPHA):
            luma = data[..., 0].astype(np.float32)
        elif mask_img.format in (ImageFormat.RGB, ImageFormat.RGBA, ImageFormat.RGBX):
            luma = cv2.cvtColor(data[..., :3], cv2.COLOR_RGB2GRAY).astype(np.float32)
        elif mask_img.format in (ImageFormat.BGR, ImageFormat.BGRA):
            luma = cv2.cvtColor(data[..., :3], cv2.COLOR_BGR2GRAY).astype(np.float32)
        elif mask_img.format == ImageFormat.PRGBA:
            rgb = convert_image_format(data, ImageFormat.PRGBA, ImageFormat.RGB)
            luma = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        else:
            luma = data[..., 0].astype(np.float32)

        luma_norm = np.clip(luma / max_val, 0.0, 1.0)
        if self.invert:
            return 1.0 - luma_norm
        return luma_norm

    def apply_modulation(self, target_image: Image, mask_image: Image) -> Image:
        """Modula o canal Alfa da imagem de destino utilizando a imagem de máscara fornecida."""
        if not target_image.has_alpha:
            return target_image

        luma_factor = self._extract_luma(mask_image)
        if target_image.format == ImageFormat.PRGBA:
            data = target_image[...].astype(np.float32) * luma_factor[..., np.newaxis]
            target_image[...] = cast_to_dtype(data, target_image.dtype)
            return target_image

        alpha = target_image[..., -1].astype(np.float32)
        target_image[..., -1] = cast_to_dtype(alpha * luma_factor, target_image.dtype)
        return target_image

    def apply_to_frame(
        self,
        image: Image,
        frame: Any,
        render_fn: Callable[..., tuple[Image, Region] | None],
        interp: InterpMode = InterpMode.LANCZOS,
    ) -> Image:
        """Render and apply this mask to image for the given frame."""
        mask_result = render_fn(self, frame, interp=interp)
        if mask_result is not None:
            mask_image, dst_local = mask_result
            if not image.has_alpha:
                image = image.to_format(image.format.with_alpha)
            self.apply_modulation(image.view(dst_local), mask_image)
            if not self.invert:
                _zero_outside_region(image, dst_local)
        elif not self.invert:
            if not image.has_alpha:
                image = image.to_format(image.format.with_alpha)
            image[...][...] = 0
        return image

    def modulate_blend(self, original: Image, filtered: Image) -> Image:
        """Interpola linearmente entre a imagem original e a filtrada usando o mapa de luminância da máscara."""
        mask_data = self._extract_luma(self.image)
        orig_data = original[...].astype(np.float32)
        filt_data = filtered[...].astype(np.float32)

        if mask_data.shape[:2] != orig_data.shape[:2]:
            mask_data = cv2.resize(
                mask_data,
                (orig_data.shape[1], orig_data.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )

        luma = mask_data[..., np.newaxis]
        blended = orig_data * (1.0 - luma) + filt_data * luma
        return Image(cast_to_dtype(blended, original.dtype), original.format)

    def apply(self, image: Image, matrix: np.ndarray) -> Image:
        """Aplica a modulação de máscara sobre a imagem recebendo a matriz de transformação."""
        if not self.visible:
            return image
        return self.apply_modulation(image, self.image)

    def merge(self, other: Effect, matrix: np.ndarray) -> Mask | None:
        """Combina duas máscaras na região de união utilizando a matriz fornecida."""
        if not isinstance(other, Mask):
            return None

        if self.visible != other.visible:
            return None

        union_region = self.region | other.region
        combined_img = Image.new(
            union_region.size, self.image.format, dtype=self.image.dtype
        )

        if union_region.overlaps(self.region):
            self_target = union_region.overlap_with(self.region)
            combined_img[self_target] = self.image[...]

        if union_region.overlaps(other.region):
            other_target = union_region.overlap_with(other.region)
            combined_img[other_target] = other.image[...]

        return Mask(
            combined_img,
            union_region,
            matrix,
            invert=self.invert,
            visible=self.visible,
            name=self.name,
        )
