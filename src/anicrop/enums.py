from __future__ import annotations

from enum import Enum, IntFlag, StrEnum, auto

import cv2


class BlendMode(Enum):
    """Defines how an edit layer blends with the underlying content."""

    NORMAL = "normal"
    NORMAL_LINEAR = "normal_linear"
    MULTIPLY = "multiply"
    SCREEN = "screen"
    OVERLAY = "overlay"
    SOFT_LIGHT = "soft_light"
    HARD_LIGHT = "hard_light"
    DARKEN = "darken"
    LIGHTEN = "lighten"
    COLOR_DODGE = "color_dodge"
    COLOR_BURN = "color_burn"
    DIFFERENCE = "difference"
    ADD = "add"
    HARD_MASKING = "hard_masking"
    SOLID_FILL = "solid_fill"
    CLIP = "clip"

    @property
    def default_name(self) -> str:
        """Retorna o nome padrao de edicao associado ao modo de mesclagem."""
        return {BlendMode.CLIP: "Crop"}.get(self, "EditLayer")


class BlurMode(StrEnum):
    """Algoritmo de desfoque utilizado por filtros de desfoque."""

    GAUSSIAN = "gaussian"
    BOX = "box"
    MEDIAN = "median"


class TextAlign(StrEnum):
    """Alinhamento horizontal de texto em camadas textuais."""

    LEFT = "left"
    CENTER = "center"
    RIGHT = "right"


class StrokePosition(StrEnum):
    """Posicionamento do contorno em relação à silhueta da camada."""

    OUTSIDE = "outside"
    INSIDE = "inside"
    CENTER = "center"


class GradientKind(StrEnum):
    """Tipo geométrico de gradiente."""

    LINEAR = "linear"
    RADIAL = "radial"


class ShapeKind(StrEnum):
    """Primitiva geométrica vetorial suportada por EditShape."""

    RECT = "rect"
    ROUNDED_RECT = "rounded_rect"
    ELLIPSE = "ellipse"
    POLYGON = "polygon"
    STAR = "star"
    LINE = "line"


class PaintTarget(StrEnum):
    """Destino de pintura de uma PaintSession (pixels da camada ou máscara)."""

    LAYER = "layer"
    MASK = "mask"


class InterpMode(Enum):
    """Opções de interpolação do OpenCV para o motor de renderização."""

    NEAREST = cv2.INTER_NEAREST
    LINEAR = cv2.INTER_LINEAR
    CUBIC = cv2.INTER_CUBIC
    AREA = cv2.INTER_AREA
    LANCZOS = cv2.INTER_LANCZOS4

    @property
    def padding(self) -> int:
        """
        Retorna a quantidade de pixels extras (margem) necessária
        para evitar artefatos de borda durante a transformação.
        """

        # Mapeamento baseado no tamanho do Kernel de cada algoritmo
        return {
            InterpMode.NEAREST: 0,
            InterpMode.LINEAR: 1,  # Kernel 2x2 (precisa de 1 de margem)
            InterpMode.CUBIC: 2,  # Kernel 4x4 (precisa de 2 de margem)
            InterpMode.AREA: 1,
            InterpMode.LANCZOS: 4,  # Kernel 8x8 (precisa de 4 de margem)
        }.get(self, 2)  # Padrão seguro de 2 pixels


InterpolationOption = InterpMode


class ImageFormat(StrEnum):
    GRAY = "gray"
    GRAY_ALPHA = "gray_alpha"
    RGB = "rgb"
    RGBA = "rgba"
    PRGBA = "prgba"
    RGBX = "rgbx"
    BGR = "bgr"
    BGRA = "bgra"
    CMYK = "cmyk"
    CMYK_ALPHA = "cmyk_alpha"

    @property
    def has_alpha(self) -> bool:
        return self in {
            ImageFormat.GRAY_ALPHA,
            ImageFormat.RGBA,
            ImageFormat.PRGBA,
            ImageFormat.BGRA,
            ImageFormat.CMYK_ALPHA,
        }

    @property
    def is_premultiplied(self) -> bool:
        return self == ImageFormat.PRGBA

    @property
    def is_straight_alpha(self) -> bool:
        """Indica se o formato possui canal alfa desacoplado (requer preservacao de cor)."""
        return self.has_alpha and not self.is_premultiplied

    @property
    def channels(self) -> int:
        return {
            ImageFormat.GRAY: 1,
            ImageFormat.GRAY_ALPHA: 2,
            ImageFormat.RGB: 3,
            ImageFormat.RGBA: 4,
            ImageFormat.PRGBA: 4,
            ImageFormat.RGBX: 4,
            ImageFormat.BGR: 3,
            ImageFormat.BGRA: 4,
            ImageFormat.CMYK: 4,
            ImageFormat.CMYK_ALPHA: 5,
        }[self]

    @property
    def with_alpha(self) -> ImageFormat:
        """Retorna o formato correspondente com canal alfa."""
        return {
            ImageFormat.GRAY: ImageFormat.GRAY_ALPHA,
            ImageFormat.GRAY_ALPHA: ImageFormat.GRAY_ALPHA,
            ImageFormat.RGB: ImageFormat.RGBA,
            ImageFormat.RGBA: ImageFormat.RGBA,
            ImageFormat.PRGBA: ImageFormat.PRGBA,
            ImageFormat.RGBX: ImageFormat.RGBA,
            ImageFormat.BGR: ImageFormat.BGRA,
            ImageFormat.BGRA: ImageFormat.BGRA,
            ImageFormat.CMYK: ImageFormat.CMYK_ALPHA,
            ImageFormat.CMYK_ALPHA: ImageFormat.CMYK_ALPHA,
        }[self]

    @property
    def without_alpha(self) -> ImageFormat:
        """Retorna o formato correspondente sem canal alfa."""
        return {
            ImageFormat.GRAY: ImageFormat.GRAY,
            ImageFormat.GRAY_ALPHA: ImageFormat.GRAY,
            ImageFormat.RGB: ImageFormat.RGB,
            ImageFormat.RGBA: ImageFormat.RGB,
            ImageFormat.PRGBA: ImageFormat.RGB,
            ImageFormat.RGBX: ImageFormat.RGB,
            ImageFormat.BGR: ImageFormat.BGR,
            ImageFormat.BGRA: ImageFormat.BGR,
            ImageFormat.CMYK: ImageFormat.CMYK,
            ImageFormat.CMYK_ALPHA: ImageFormat.CMYK,
        }[self]

    def same_spaces(self, other: ImageFormat) -> bool:
        color_spaces = {
            "gray": "gray",
            "gray_alpha": "gray",
            "rgb": "rgb",
            "rgba": "rgb",
            "prgba": "rgb",
            "rgbx": "rgb",
            "bgr": "bgr",
            "bgra": "bgr",
            "cmyk": "cmyk",
            "cmyk_alpha": "cmyk",
        }
        return color_spaces[other] == color_spaces[self]


class RenderFlags(IntFlag):
    NONE = 0
    POSITION = auto()  # Invalida a localização global no canvas
    PIXELS = auto()  # Invalida o buffer de pixels (exige re-renderizar o layer)
    ALL_DIRTY = POSITION | PIXELS


class WarpMode(Enum):
    AFFINE = "affine"
    PERSPECTIVE = "perspective"
