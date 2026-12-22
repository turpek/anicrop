from __future__ import annotations

import copy
import math
import threading
from collections import OrderedDict
from pathlib import Path
from typing import TYPE_CHECKING, Any, overload

import numpy as np
from ovld import ovld

from anicrop.command import FieldSnapshotCommand, GeometryCommand
from anicrop.container import _NULL_CONTAINER, BaseLayer
from anicrop.content import TextContentStrategy
from anicrop.edit_layer import EditLayer, EditStack
from anicrop.effect import BoundEffect
from anicrop.enums import BlendMode, ImageFormat, TextAlign
from anicrop.geometry import LayerGeometry, TextGeometry
from anicrop.history import Track
from anicrop.image import Image
from anicrop.interfaces.layer import AbstractTextLayer
from anicrop.interfaces.text import AbstractTextRenderer
from anicrop.layer import Layer
from anicrop.layout import TextLayoutStrategy
from anicrop.mask import Mask
from anicrop.spatial import Point, Region, Span
from anicrop.text import EditText, _quantize_text_scale, get_text_renderer
from anicrop.text_path import TextPath
from anicrop.transform import mat_scale, mat_translation
from anicrop.type import Id

_IDENTITY_3X3 = np.identity(3, dtype=np.float64)
_IDENTITY_3X3.setflags(write=False)


def _clone_mask_for_raster(mask: Mask) -> Mask:
    """Clona uma máscara com buffer isolado para a camada rasterizada."""
    mask_img = Image(mask.image[...].copy(), mask.image.format)
    return Mask(
        image=mask_img,
        region=mask.region,
        matrix=mask.matrix.copy(),
        invert=mask.invert,
        visible=mask.visible,
        name=mask.name,
    )


class _TextRenderEdit(EditLayer):
    """Adaptador interno que pluga a rasterização sob demanda de TextLayer no pipeline padrão de EditLayer."""

    def __init__(self, layer: TextLayer, max_cache_entries: int = 8) -> None:
        self._layer = layer
        super().__init__(
            image=None,  # type: ignore[arg-type]
            region=Region.from_size(1, 1),
            matrix=_IDENTITY_3X3,
            blend_mode=BlendMode.NORMAL,
            name="Text",
            visible=True,
        )
        self._raster_cache: OrderedDict[tuple[Any, ...], Image] = OrderedDict()
        self._raster_lock = threading.Lock()
        self._max_cache_entries = max_cache_entries

    @property
    def visible(self) -> bool:
        return self._visible and bool(self._layer._edit_text.text.strip())

    @visible.setter
    def visible(self, value: bool) -> None:
        self._visible = bool(value)

    @property
    def region(self) -> Region:
        return Region.from_size(*self._layer._measure_active())

    @property
    def matrix(self) -> np.ndarray:
        return self.local_matrix

    @property
    def local_matrix(self) -> np.ndarray:
        if self._layer._crop_anchored:
            return _IDENTITY_3X3
        ox, oy = self._layer.control._offset.top_left
        if ox == 0.0 and oy == 0.0:
            return _IDENTITY_3X3
        return mat_translation(-ox, -oy)

    def _rasterize_cached(self, scale: float) -> Image:
        s = _quantize_text_scale(scale)
        wrap_width = self._layer._active_wrap_width()
        renderer = self._layer._resolve_renderer()
        target_format = self._layer.format
        key = (
            self._layer._edit_text_cache_key(),
            wrap_width,
            s,
            target_format,
            id(renderer),
        )

        with self._raster_lock:
            cached = self._raster_cache.get(key)
            if cached is not None:
                self._raster_cache.move_to_end(key)
                return cached

        img = renderer.render(
            self._layer._edit_text,
            max_width=wrap_width,
            scale=s,
            dtype=np.uint8,
        )
        if img.format != target_format:
            img = img.to_format(target_format)

        with self._raster_lock:
            self._raster_cache[key] = img
            if len(self._raster_cache) > self._max_cache_entries:
                self._raster_cache.popitem(last=False)

        return img

    @property
    def image(self) -> Image:
        return self._rasterize_cached(1.0)

    def get_lod(self, scale_factor: float) -> tuple[Image, np.ndarray]:
        """Rasteriza o texto na escala efetiva da tela/viewport para nitidez vetorial."""
        s = _quantize_text_scale(scale_factor)
        img = self._rasterize_cached(s)
        base_local = self.local_matrix
        if s == 1.0:
            return img, base_local
        return img, base_local @ mat_scale(1.0 / s, 1.0 / s)

    def clear_lod_cache(self) -> None:
        with self._raster_lock:
            self._raster_cache.clear()

    def cache_state(self) -> dict[str, Any]:
        """Retorna estado observável completo para invalidação automática no LayerCache."""
        return {
            "visible": self.visible,
            "blend_mode": self.blend_mode,
            "edit_text": self._layer._edit_text.cache_state(),
            "wrap_width": self._layer._active_wrap_width(),
            "crop_anchored": self._layer._crop_anchored,
            "format": self._layer.format,
            "renderer": id(self._layer._resolve_renderer()),
        }

    def close(self) -> None:
        with self._raster_lock:
            self._raster_cache.clear()


class TextLayer(BaseLayer, AbstractTextLayer):
    """Camada de texto vetorial/paramétrico integrada ao pipeline padrão de renderização, Layout e Content."""

    @classmethod
    def history_spec(cls) -> dict[str, Track]:
        return {
            "region": Track(GeometryCommand),
            "x": Track(GeometryCommand),
            "y": Track(GeometryCommand),
            "set_crop_anchor": Track(
                FieldSnapshotCommand.for_fields("_crop_anchored", "_crop_wrap_width")
            ),
        }

    def _init_text_layer(
        self,
        edit_text: EditText,
        *,
        region: Region | None,
        size: tuple[float, float] | None,
        opacity: float,
        blend_mode: BlendMode,
        name: str,
        format: ImageFormat,
        renderer: str | AbstractTextRenderer | None,
    ) -> None:
        if region is not None and size is not None:
            raise ValueError("Cannot specify both 'region' and 'size'.")

        self.parent = _NULL_CONTAINER
        self._edit_text: EditText = edit_text
        self._renderer_spec: str | AbstractTextRenderer | None = renderer
        self._crop_anchored: bool = False
        self._crop_wrap_width: float | None = None

        nat_w, nat_h = self._measure_natural()
        if region is not None:
            base_region = Region.from_rect(region.x.start, region.y.start, nat_w, nat_h)
            fixed_box: Region | None = region
        elif size is not None:
            base_region = Region.from_size(nat_w, nat_h)
            fixed_box = Region.from_size(*size)
        else:
            base_region = Region.from_size(nat_w, nat_h)
            fixed_box = None

        super().__init__(
            self.parent,
            TextGeometry,
            base_region,
            opacity,
            blend_mode,
            name,
            format=format,
        )
        self._id = Id()
        self._parent_inverse = np.identity(3, dtype=np.float64)
        self._render_edit = _TextRenderEdit(self)
        self._edits: EditStack = EditStack([self._render_edit])
        self._layout = TextLayoutStrategy(self)
        self._content = TextContentStrategy(self)

        if fixed_box is not None:
            self.control.set_strategy(LayerGeometry(self, fixed_box))

    if TYPE_CHECKING:

        @overload
        def __init__(
            self,
            edit_text: EditText,
            *,
            region: Region | None = None,
            size: tuple[float, float] | None = None,
            opacity: float = 1.0,
            blend_mode: BlendMode = BlendMode.NORMAL,
            name: str = "TextLayer",
            format: ImageFormat = ImageFormat.RGBA,
            renderer: str | AbstractTextRenderer | None = None,
        ) -> None:
            pass

        @overload
        def __init__(
            self,
            text: str,
            *,
            font: str = "sans",
            font_file: str | Path | None = None,
            font_size: float = 24.0,
            color: tuple[int, int, int] | tuple[int, int, int, int] = (
                255,
                255,
                255,
                255,
            ),
            bold: bool = False,
            italic: bool = False,
            underline: bool = False,
            strikethrough: bool = False,
            align: TextAlign = TextAlign.LEFT,
            line_spacing: float = 0.0,
            letter_spacing: float = 0.0,
            path: TextPath | None = None,
            region: Region | None = None,
            size: tuple[float, float] | None = None,
            opacity: float = 1.0,
            blend_mode: BlendMode = BlendMode.NORMAL,
            name: str = "TextLayer",
            format: ImageFormat = ImageFormat.RGBA,
            renderer: str | AbstractTextRenderer | None = None,
        ) -> None:
            pass

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

    else:

        @ovld
        def __init__(
            self,
            edit_text: EditText,
            *,
            region: Any = None,
            size: Any = None,
            opacity: Any = 1.0,
            blend_mode: Any = BlendMode.NORMAL,
            name: Any = "TextLayer",
            format: Any = ImageFormat.RGBA,
            renderer: Any = None,
        ) -> None:
            self._init_text_layer(
                edit_text,
                region=region,
                size=size,
                opacity=float(opacity),
                blend_mode=blend_mode,
                name=name,
                format=format,
                renderer=renderer,
            )

        @ovld
        def __init__(  # noqa: F811
            self,
            text: str,
            *,
            font: Any = "sans",
            font_file: Any = None,
            font_size: Any = 24.0,
            color: Any = (255, 255, 255, 255),
            bold: Any = False,
            italic: Any = False,
            underline: Any = False,
            strikethrough: Any = False,
            align: Any = TextAlign.LEFT,
            line_spacing: Any = 0.0,
            letter_spacing: Any = 0.0,
            path: Any = None,
            region: Any = None,
            size: Any = None,
            opacity: Any = 1.0,
            blend_mode: Any = BlendMode.NORMAL,
            name: Any = "TextLayer",
            format: Any = ImageFormat.RGBA,
            renderer: Any = None,
        ) -> None:
            edit_text = EditText(
                text,
                font=font,
                font_file=font_file,
                font_size=float(font_size),
                color=color,
                bold=bold,
                italic=italic,
                underline=underline,
                strikethrough=strikethrough,
                align=align,
                line_spacing=float(line_spacing),
                letter_spacing=float(letter_spacing),
                path=path,
            )
            self._init_text_layer(
                edit_text,
                region=region,
                size=size,
                opacity=float(opacity),
                blend_mode=blend_mode,
                name=name,
                format=format,
                renderer=renderer,
            )

    def __repr__(self) -> str:
        return (
            f"TextLayer(name={self.name!r}, text={self._edit_text.text!r}, "
            f"size={self.region.size})"
        )

    def __eq__(self, other: object) -> bool:
        return isinstance(other, TextLayer) and self._id == other._id

    def __hash__(self) -> int:
        return hash(self._id)

    def _resolve_renderer(self) -> AbstractTextRenderer:
        return get_text_renderer(self._renderer_spec)

    def set_crop_anchor(
        self, anchored: bool, wrap_width: float | None = None
    ) -> None:
        """Configure anchored crop mode so cropping slices text in-place without shifting or reflowing."""
        self._crop_anchored = bool(anchored)
        self._crop_wrap_width = wrap_width

    def _active_wrap_width(self) -> float | None:
        if self._crop_anchored:
            return self._crop_wrap_width
        if self.is_auto_size:
            return None
        return round(float(self.control.frame.region.width), 2)

    def _measure_natural(self) -> tuple[float, float]:
        return self._resolve_renderer().measure(self._edit_text, max_width=None)

    def _measure_active(self) -> tuple[float, float]:
        return self._resolve_renderer().measure(
            self._edit_text, max_width=self._active_wrap_width()
        )

    def _edit_text_cache_key(self) -> tuple[Any, ...]:
        et = self._edit_text
        return (
            et.text,
            et.font,
            str(et.font_file) if et.font_file is not None else None,
            et.font_size,
            et.color,
            et.bold,
            et.italic,
            et.underline,
            et.strikethrough,
            et.align,
            et.line_spacing,
            et.letter_spacing,
            et.path.cache_key() if et.path is not None else None,
        )

    @property
    def edit_text(self) -> EditText:
        """Modelo editável de texto e tipografia vinculado a esta camada."""
        return self._edit_text

    @property
    def is_auto_size(self) -> bool:
        """Retorna True se a moldura acompanha automaticamente o tamanho natural do texto."""
        return isinstance(self.control.frame, TextGeometry)

    @property
    def is_renderable(self) -> bool:
        if not self._edit_text.text.strip():
            return False
        return super().is_renderable

    @property
    def content(self) -> TextContentStrategy:
        """Gerenciador de manipulação, transformação e ajuste de conteúdo."""
        return self._content

    @property
    def layout(self) -> TextLayoutStrategy:
        """Estratégia de layout para a moldura/caixa de texto desta camada."""
        return self._layout

    @property
    def edits(self) -> EditStack:
        """Pilha interna com o adaptador de renderização de texto (1 elemento)."""
        return self._edits

    @property
    def region(self) -> Region:
        return self.control.frame.region

    @region.setter
    def region(self, other: Region) -> None:
        if not isinstance(other, Region):
            raise TypeError(f"Expected Region, got {type(other).__name__}")
        cur = self.region
        if self.is_auto_size and not (
            math.isclose(other.width, cur.width)
            and math.isclose(other.height, cur.height)
        ):
            self.control.set_strategy(LayerGeometry(self, other))
            return
        self.control.sync(other)

    @property
    def x(self) -> Span:
        return self.region.x

    @x.setter
    def x(self, value: float | Span) -> None:
        self.region = self.region.replace(x=value)

    @property
    def y(self) -> Span:
        return self.region.y

    @y.setter
    def y(self, value: float | Span) -> None:
        self.region = self.region.replace(y=value)

    def local_content_region(self) -> Region | None:
        """Retorna a região local ocupada pelo texto medido (respeitando wrap se caixa fixa)."""
        if not self._edit_text.text.strip():
            return None
        w, h = self._measure_active()
        return Region.from_size(w, h)

    def rasterize(self, scale: float = 1.0, dtype: Any = None) -> Layer:
        """Converte a camada de texto em uma Layer raster independente preservando transform, máscara e efeitos."""
        safe_scale = max(0.1, float(scale))
        target_dtype = np.dtype(np.uint8 if dtype is None else dtype)
        wrap_width = self._active_wrap_width()
        renderer = self._resolve_renderer()

        rendered = renderer.render(
            self._edit_text,
            max_width=wrap_width,
            scale=safe_scale,
            dtype=target_dtype,
        )
        if rendered.format != self.format:
            rendered = rendered.to_format(self.format)

        if not self.is_auto_size:
            box_w = max(1, int(round(self.region.width * safe_scale)))
            box_h = max(1, int(round(self.region.height * safe_scale)))
            if rendered.width != box_w or rendered.height != box_h:
                clipped = Image.new(
                    (box_w, box_h),
                    rendered.format,
                    dtype=target_dtype,
                )
                copy_w = min(box_w, rendered.width)
                copy_h = min(box_h, rendered.height)
                clipped[0:copy_h, 0:copy_w] = rendered[0:copy_h, 0:copy_w]
                rendered = clipped

        target_region = (
            self.region
            if not self.is_auto_size
            else Region.from_rect(
                self.region.x.start,
                self.region.y.start,
                max(self.region.width, rendered.width / safe_scale),
                max(self.region.height, rendered.height / safe_scale),
            )
        )
        layer = Layer(
            target_region,
            opacity=self.opacity,
            blend_mode=self.blend_mode,
            name=self.name,
            format=rendered.format,
        )
        inv_scale = 1.0 / safe_scale
        scale_mat = (
            np.identity(3, dtype=np.float64)
            if math.isclose(safe_scale, 1.0, rel_tol=1e-9)
            else mat_scale(inv_scale, inv_scale)
        )
        ox, oy = self.control._offset.top_left
        edit_matrix = (
            mat_translation(ox, oy) @ scale_mat
            if (self._crop_anchored and (ox != 0.0 or oy != 0.0))
            else scale_mat
        )
        layer.edits.add(
            EditLayer(
                rendered,
                Region.from_size(*rendered.size),
                matrix=edit_matrix,
                blend_mode=BlendMode.NORMAL,
                name=self.name,
            )
        )
        layer.visible = self.visible
        layer.transform.copy_from(self.transform)

        if self._mask is not None:
            layer._mask = _clone_mask_for_raster(self._mask)

        for effect in self.effects:
            if isinstance(effect, BoundEffect):
                cloned_mask = (
                    _clone_mask_for_raster(effect.mask)
                    if effect.mask is not None
                    else None
                )
                layer.effects.add(
                    BoundEffect(
                        copy.copy(effect.effect),
                        matrix=effect.matrix.copy(),
                        mask=cloned_mask,
                        visible=effect.visible,
                        name=effect.name,
                    )
                )
            elif isinstance(effect, Mask):
                layer.effects.add(_clone_mask_for_raster(effect))
            else:
                layer.effects.add(copy.copy(effect))

        return layer

    def close(self) -> None:
        """Libera caches internos de rasterização e a máscara associada."""
        self._edits.close()
        if self._mask is not None:
            self._mask.image.close()

    def background(
        self,
        size: tuple[int, int] | tuple[float, float] | Point,
        format: ImageFormat,
        dtype: Any = np.uint8,
    ) -> Image:
        """Retorna o buffer base para a composição no pipeline de renderização."""
        return Image.new(size, format, dtype=dtype)


__all__ = ["TextLayer"]
