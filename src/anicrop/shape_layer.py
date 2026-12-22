from __future__ import annotations

import copy
import math
import threading
from collections import OrderedDict
from typing import Any

import numpy as np

from anicrop.command import GeometryCommand
from anicrop.container import _NULL_CONTAINER, BaseLayer
from anicrop.content import ShapeContentStrategy
from anicrop.edit_layer import EditLayer, EditStack
from anicrop.effect import BoundEffect
from anicrop.enums import BlendMode, ImageFormat
from anicrop.geometry import LayerGeometry, ShapeGeometry
from anicrop.history import Track
from anicrop.image import Image
from anicrop.interfaces.layer import AbstractShapeLayer
from anicrop.layer import Layer
from anicrop.layout import ShapeLayoutStrategy
from anicrop.mask import Mask
from anicrop.shape import EditShape, ShapeBuffer, _quantize_shape_scale
from anicrop.spatial import Point, Region, Span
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


def _freeze_state(value: Any) -> Any:
    """Converte estruturas aninhadas (dict/list) em tuplas hasháveis para chave de cache."""
    if isinstance(value, dict):
        return tuple(sorted((k, _freeze_state(v)) for k, v in value.items()))
    if isinstance(value, list):
        return tuple(_freeze_state(v) for v in value)
    return value


class _ShapeRenderEdit(EditLayer):
    """Adaptador interno que pluga a rasterização vetorial sob demanda de ShapeLayer no pipeline padrão."""

    def __init__(self, layer: ShapeLayer, max_cache_entries: int = 8) -> None:
        self._layer = layer
        super().__init__(
            image=None,  # type: ignore[arg-type]
            region=Region.from_size(1, 1),
            matrix=_IDENTITY_3X3,
            blend_mode=BlendMode.NORMAL,
            name="Shape",
            visible=True,
        )
        self._raster_cache: OrderedDict[tuple[Any, ...], Image] = OrderedDict()
        self._raster_lock = threading.Lock()
        self._max_cache_entries = max_cache_entries

    @property
    def visible(self) -> bool:
        shape = self._layer._edit_shape
        has_fill = shape.fill is not None
        has_stroke = shape.stroke_color is not None and shape.stroke_width > 0.0
        return self._visible and (has_fill or has_stroke)

    @visible.setter
    def visible(self, value: bool) -> None:
        self._visible = bool(value)

    @property
    def region(self) -> Region:
        return Region.from_size(*self._layer._edit_shape.size)

    @property
    def matrix(self) -> np.ndarray:
        return self.local_matrix

    @property
    def local_matrix(self) -> np.ndarray:
        return _IDENTITY_3X3

    def _rasterize_cached(self, scale: float) -> Image:
        s = _quantize_shape_scale(scale)
        target_format = self._layer.format
        key = (
            _freeze_state(self._layer._edit_shape.cache_state()),
            s,
            target_format,
        )

        with self._raster_lock:
            cached = self._raster_cache.get(key)
            if cached is not None:
                self._raster_cache.move_to_end(key)
                return cached

        buf = ShapeBuffer(
            self._layer._edit_shape,
            scale=s,
            image_format=target_format,
            dtype=np.uint8,
        )
        img = Image(buf, target_format)

        with self._raster_lock:
            self._raster_cache[key] = img
            if len(self._raster_cache) > self._max_cache_entries:
                _, evicted = self._raster_cache.popitem(last=False)
                evicted.close()

        return img

    @property
    def image(self) -> Image:
        return self._rasterize_cached(1.0)

    def get_lod(self, scale_factor: float) -> tuple[Image, np.ndarray]:
        """Rasteriza a forma na escala efetiva da tela/viewport para nitidez vetorial."""
        s = _quantize_shape_scale(scale_factor)
        img = self._rasterize_cached(s)
        base_local = self.local_matrix
        if s == 1.0:
            return img, base_local
        return img, base_local @ mat_scale(1.0 / s, 1.0 / s)

    def clear_lod_cache(self) -> None:
        with self._raster_lock:
            for cached in self._raster_cache.values():
                cached.close()
            self._raster_cache.clear()

    def cache_state(self) -> dict[str, Any]:
        """Retorna estado observável completo para invalidação automática no LayerCache."""
        return {
            "visible": self.visible,
            "blend_mode": self.blend_mode,
            "edit_shape": self._layer._edit_shape.cache_state(),
            "format": self._layer.format,
        }

    def close(self) -> None:
        self.clear_lod_cache()


class ShapeLayer(BaseLayer, AbstractShapeLayer):
    """Camada de forma vetorial integrada ao pipeline padrão de renderização, Layout e Content."""

    @classmethod
    def history_spec(cls) -> dict[str, Track]:
        return {
            "region": Track(GeometryCommand),
            "x": Track(GeometryCommand),
            "y": Track(GeometryCommand),
        }

    def __init__(
        self,
        edit_shape: EditShape,
        *,
        region: Region | None = None,
        opacity: float = 1.0,
        blend_mode: BlendMode = BlendMode.NORMAL,
        name: str = "ShapeLayer",
        format: ImageFormat = ImageFormat.RGBA,
    ) -> None:
        if not isinstance(edit_shape, EditShape):
            raise TypeError(
                f"Expected EditShape, got {type(edit_shape).__name__}."
            )

        self.parent = _NULL_CONTAINER
        self._edit_shape: EditShape = edit_shape

        nat_w, nat_h = edit_shape.size
        if region is not None:
            base_region = Region.from_rect(region.x.start, region.y.start, nat_w, nat_h)
            fixed_box: Region | None = region
        else:
            base_region = Region.from_size(nat_w, nat_h)
            fixed_box = None

        super().__init__(
            self.parent,
            ShapeGeometry,
            base_region,
            float(opacity),
            blend_mode,
            name,
            format=format,
        )
        self._id = Id()
        self._parent_inverse = np.identity(3, dtype=np.float64)
        self._render_edit = _ShapeRenderEdit(self)
        self._edits: EditStack = EditStack([self._render_edit])
        self._layout = ShapeLayoutStrategy(self)
        self._content = ShapeContentStrategy(self)

        if fixed_box is not None:
            self.control.set_strategy(LayerGeometry(self, fixed_box))

    def __repr__(self) -> str:
        return (
            f"ShapeLayer(name={self.name!r}, kind={self._edit_shape.kind.value!r}, "
            f"size={self.region.size})"
        )

    def __eq__(self, other: object) -> bool:
        return isinstance(other, ShapeLayer) and self._id == other._id

    def __hash__(self) -> int:
        return hash(self._id)

    @property
    def edit_shape(self) -> EditShape:
        """Retorna o modelo geométrico vetorial editável vinculado à camada."""
        return self._edit_shape

    @property
    def is_auto_size(self) -> bool:
        """Indica se a moldura acompanha automaticamente as dimensões de EditShape."""
        return isinstance(self.control.frame, ShapeGeometry)

    @property
    def edits(self) -> EditStack:
        """Pilha interna de 1 elemento com o adaptador vetorial _ShapeRenderEdit."""
        return self._edits

    @property
    def format(self) -> ImageFormat:
        return self._format

    @format.setter
    def format(self, value: ImageFormat) -> None:
        self._format = value
        self._render_edit.clear_lod_cache()

    @property
    def layout(self) -> ShapeLayoutStrategy:
        return self._layout

    @property
    def content(self) -> ShapeContentStrategy:
        return self._content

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
    def size(self) -> Point:
        return self.region.size

    @property
    def is_renderable(self) -> bool:
        """Indica se a ShapeLayer possui preenchimento ou contorno visível para renderização."""
        if self.local_content_region() is None:
            return False
        return super().is_renderable

    @property
    def x(self) -> Span:
        return self.region.x

    @x.setter
    def x(self, value: int | float | Span) -> None:
        self.control.set_x(value)

    @property
    def y(self) -> Span:
        return self.region.y

    @y.setter
    def y(self, value: int | float | Span) -> None:
        self.control.set_y(value)

    def local_content_region(self) -> Region | None:
        """Retorna os limites locais do conteúdo vetorial da forma."""
        shape = self._edit_shape
        has_fill = shape.fill is not None
        has_stroke = shape.stroke_color is not None and shape.stroke_width > 0.0
        if not (has_fill or has_stroke):
            return None
        return Region.from_size(*shape.size)

    def background(
        self,
        size: tuple[int, int] | tuple[float, float] | Point,
        format: ImageFormat,
        dtype: Any = np.uint8,
    ) -> Image:
        """Cria um buffer base transparente compatível com o formato e dtype da camada."""
        return Image.new(size, format, color=(0, 0, 0, 0), dtype=dtype)

    def rasterize(self, scale: float = 1.0, dtype: Any = None) -> Layer:
        """Converte a ShapeLayer em uma Layer raster independente com supersampling preservando tamanho físico, transform, máscara e efeitos."""
        safe_scale = max(0.1, float(scale))
        target_dtype = np.dtype(np.uint8 if dtype is None else dtype)
        rendered = self._edit_shape.render(
            scale=safe_scale,
            format=self._format,
            dtype=target_dtype,
        )
        raster = Layer(
            self.region,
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
            scale_mat
            if (ox == 0.0 and oy == 0.0)
            else (mat_translation(ox, oy) @ scale_mat)
        )
        raster.edits.add(
            EditLayer(
                rendered,
                Region.from_size(*rendered.size),
                matrix=edit_matrix,
                blend_mode=BlendMode.NORMAL,
                name=self.name,
            )
        )
        raster.visible = self.visible
        raster.transform.copy_from(self.transform)
        if self.mask is not None:
            raster._mask = _clone_mask_for_raster(self.mask)
        for effect in self.effects:
            if isinstance(effect, BoundEffect):
                cloned_mask = (
                    _clone_mask_for_raster(effect.mask)
                    if effect.mask is not None
                    else None
                )
                raster.effects.add(
                    BoundEffect(
                        copy.copy(effect.effect),
                        matrix=effect.matrix.copy(),
                        mask=cloned_mask,
                        visible=effect.visible,
                        name=effect.name,
                    )
                )
            elif isinstance(effect, Mask):
                raster.effects.add(_clone_mask_for_raster(effect))
            else:
                raster.effects.add(copy.copy(effect))
        return raster

    def close(self) -> None:
        """Libera buffers em cache da rasterização vetorial e da máscara."""
        self._render_edit.close()
        if self._mask is not None:
            self._mask.image.close()


__all__ = ["ShapeLayer"]
