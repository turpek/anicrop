from importlib.metadata import PackageNotFoundError, version

from .adjustment import (
    BrightnessContrastEffect,
    ColorBalanceEffect,
    CurvesEffect,
    ExposureEffect,
    HueSaturationEffect,
    InvertEffect,
    LevelsEffect,
    SharpenEffect,
    ThresholdEffect,
)
from .blend import _HAS_CY_BLEND
from .brush import Brush, BrushStroke, StrokePoint
from .cache import LayerCache
from .cache_render import CacheRender, ContainerCache
from .canvas import Canvas
from .color import _HAS_CY_COLOR
from .config import config
from .container import GroupLayer
from .document import Document
from .edit_layer import CropEditLayer, EditLayer, EditStack
from .effect import BoundEffect, Effect, EffectStack
from .enums import (
    BlendMode,
    GradientKind,
    ImageFormat,
    PaintTarget,
    ShapeKind,
    StrokePosition,
    TextAlign,
)
from .frame import (
    BaseFrame,
    CanvasFrame,
    ViewportCanvasFrame,
    ViewportFrame,
    clip_region,
)
from .gradient import Gradient
from .image import Image, get_memory_threshold, set_memory_threshold
from .interfaces.cache import Cacheable
from .layer import Layer
from .paint import ClipContext, PaintSession
from .render import CanvasRender, ViewportRender, transform_image
from .scratch import ScratchBuffer
from .selection import Selection
from .shape import EditShape
from .shape_layer import ShapeLayer
from .spatial import IntSpan, Point, Region, Span
from .stack import NamedStack
from .style import (
    DropShadowEffect,
    GradientOverlayEffect,
    OuterGlowEffect,
    StrokeEffect,
)
from .text import EditText
from .text_layer import TextLayer
from .text_path import ArcPath, BezierPath, TextPath, WavePath
from .tile import TiledViewportRender
from .viewer import Viewer
from .viewport import Viewport

native_available: bool = _HAS_CY_BLEND and _HAS_CY_COLOR

try:
    __version__ = version("anicrop")
except PackageNotFoundError:
    __version__ = "0.10.0"

__all__ = [
    "__version__",
    "native_available",
    "transform_image",
    "config",
    "Document",
    "Viewport",
    "ViewportRender",
    "TiledViewportRender",
    "Canvas",
    "CanvasRender",
    "BlendMode",
    "ImageFormat",
    "TextAlign",
    "GradientKind",
    "ShapeKind",
    "Gradient",
    "EditShape",
    "ShapeLayer",
    "StrokePosition",
    "StrokeEffect",
    "DropShadowEffect",
    "OuterGlowEffect",
    "GradientOverlayEffect",
    "BrightnessContrastEffect",
    "ExposureEffect",
    "HueSaturationEffect",
    "LevelsEffect",
    "CurvesEffect",
    "ColorBalanceEffect",
    "SharpenEffect",
    "InvertEffect",
    "ThresholdEffect",
    "EditText",
    "TextPath",
    "ArcPath",
    "WavePath",
    "BezierPath",
    "IntSpan",
    "Point",
    "Region",
    "Span",
    "Layer",
    "TextLayer",
    "LayerCache",
    "ContainerCache",
    "CacheRender",
    "Cacheable",
    "Effect",
    "BoundEffect",
    "EffectStack",
    "EditLayer",
    "EditStack",
    "CropEditLayer",
    "NamedStack",
    "GroupLayer",
    "ScratchBuffer",
    "Selection",
    "Brush",
    "BrushStroke",
    "StrokePoint",
    "ClipContext",
    "PaintSession",
    "PaintTarget",
    "Image",
    "Viewer",
    "BaseFrame",
    "CanvasFrame",
    "ViewportFrame",
    "ViewportCanvasFrame",
    "clip_region",
    "set_memory_threshold",
    "get_memory_threshold",
]
