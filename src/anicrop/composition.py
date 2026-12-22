from __future__ import annotations

import copy
from functools import reduce
from operator import or_
from typing import TYPE_CHECKING, Sequence

from anicrop.blend import blend_normal, harmonize_rendered_image
from anicrop.container import (
    _NULL_CONTAINER,
    BaseLayer,
    Container,
    GroupLayer,
)
from anicrop.edit_layer import EDIT_LAYER_MAP, EditLayer
from anicrop.effect import BoundEffect
from anicrop.enums import BlendMode, ImageFormat, InterpMode
from anicrop.frame import calculate_effective_region
from anicrop.geometry import FitGeometry
from anicrop.history import AtomicPolicy, Track
from anicrop.image import Image
from anicrop.layer import Layer
from anicrop.mask import Mask
from anicrop.render import CanvasRender
from anicrop.shape_layer import ShapeLayer
from anicrop.text_layer import TextLayer

if TYPE_CHECKING:
    from anicrop.document import Document
    from anicrop.interfaces.cache import AbstractLayerCache


def _clone_mask(mask: Mask) -> Mask:
    """Cria uma cópia isolada de Mask preservando região, matriz original e buffer de pixels."""
    mask_img = Image(mask.image[...].copy(), mask.image.format)
    return Mask(
        image=mask_img,
        region=mask.region,
        matrix=mask.matrix.copy(),
        invert=mask.invert,
        visible=mask.visible,
        name=mask.name,
    )


def _clone_effects(source: BaseLayer, target: BaseLayer) -> None:
    """Clona toda a pilha de efeitos de source para target com isolamento completo."""
    for effect in source.effects:
        if isinstance(effect, BoundEffect):
            cloned_mask = _clone_mask(effect.mask) if effect.mask is not None else None
            bound = BoundEffect(
                copy.copy(effect.effect),
                matrix=effect.matrix.copy(),
                mask=cloned_mask,
                visible=effect.visible,
                name=effect.name,
            )
            target.effects.add(bound)
        elif isinstance(effect, Mask):
            target.effects.add(_clone_mask(effect))
        else:
            target.effects.add(copy.copy(effect))


def clone_layer(layer: Layer) -> Layer:
    """Creates a fully isolated and decoupled copy of a layer (zero-copy of heavy pixel buffers)."""
    cloned = Layer(
        layer.base.region,
        opacity=layer.opacity,
        blend_mode=layer.blend_mode,
        name=layer.name,
        format=layer.format,
    )
    cloned.visible = layer.visible
    cloned.transform.copy_from(layer.transform)

    # 1. Clone each EditLayer with new affine 3x3 matrix
    for edit in layer.edits:
        edit_cls = EDIT_LAYER_MAP.get(edit.blend_mode, EditLayer)
        cloned._edits.append(
            edit_cls(
                image=edit.image,
                region=edit.region,
                matrix=edit.matrix.copy(),
                blend_mode=edit.blend_mode,
                name=edit.name,
                visible=edit.visible,
            )
        )

    # 2. Clone mask preserving its original anchor matrix and isolated buffer
    if layer.mask is not None:
        cloned._mask = _clone_mask(layer.mask)

    # 3. Clone effects with isolated inner Effect, matrix and Mask
    _clone_effects(layer, cloned)

    # 4. Preserve active Layout frame if fitted
    if layer.control.frame.region != layer.base.region:
        cloned.layout.fit(layer.control.frame.region)

    return cloned


def clone_text_layer(layer: TextLayer) -> TextLayer:
    """Creates a deep, decoupled copy of a TextLayer preserving EditText, box mode, mask and effects."""
    cloned_edit_text = copy.copy(layer.edit_text)
    if layer.is_auto_size or isinstance(layer.control.frame, FitGeometry):
        cloned = TextLayer(
            cloned_edit_text,
            opacity=layer.opacity,
            blend_mode=layer.blend_mode,
            name=layer.name,
            format=layer.format,
            renderer=layer._renderer_spec,
        )
        cloned.control.base._region = layer.base.region
        cloned.control.frame._region = layer.base.region
        if isinstance(layer.control.frame, FitGeometry):
            cloned.control.set_strategy(FitGeometry(cloned, layer.control.frame.region))
    else:
        cloned = TextLayer(
            cloned_edit_text,
            region=layer.region,
            opacity=layer.opacity,
            blend_mode=layer.blend_mode,
            name=layer.name,
            format=layer.format,
            renderer=layer._renderer_spec,
        )

    cloned.visible = layer.visible
    cloned._crop_anchored = layer._crop_anchored
    cloned._crop_wrap_width = layer._crop_wrap_width
    cloned.transform.copy_from(layer.transform)

    if layer.mask is not None:
        cloned._mask = _clone_mask(layer.mask)

    _clone_effects(layer, cloned)
    return cloned


def clone_shape_layer(layer: ShapeLayer) -> ShapeLayer:
    """Creates a deep, decoupled copy of a ShapeLayer preserving EditShape, box mode, mask and effects."""
    cloned_shape = copy.copy(layer.edit_shape)
    if layer.is_auto_size or isinstance(layer.control.frame, FitGeometry):
        cloned = ShapeLayer(
            cloned_shape,
            opacity=layer.opacity,
            blend_mode=layer.blend_mode,
            name=layer.name,
            format=layer.format,
        )
        cloned.control.base._region = layer.base.region
        cloned.control.frame._region = layer.base.region
        if isinstance(layer.control.frame, FitGeometry):
            cloned.control.set_strategy(FitGeometry(cloned, layer.control.frame.region))
    else:
        cloned = ShapeLayer(
            cloned_shape,
            region=layer.region,
            opacity=layer.opacity,
            blend_mode=layer.blend_mode,
            name=layer.name,
            format=layer.format,
        )

    cloned.visible = layer.visible
    cloned.transform.copy_from(layer.transform)

    if layer.mask is not None:
        cloned._mask = _clone_mask(layer.mask)

    _clone_effects(layer, cloned)
    return cloned


def clone_group(group: GroupLayer) -> GroupLayer:
    """Creates a deep, decoupled copy of a GroupLayer and its children."""
    cloned = GroupLayer(
        opacity=group.opacity,
        blend_mode=group.blend_mode,
        name=group.name,
        format=group.format,
    )
    cloned.visible = group.visible
    cloned.transform.copy_from(group.transform)

    for child in group:
        cloned_child = clone_node(child)
        cloned.append(cloned_child, keep_global=False)
        cloned_child._parent_inverse = child._parent_inverse.copy()

    if group.mask is not None:
        cloned._mask = _clone_mask(group.mask)

    _clone_effects(group, cloned)

    if group.control.frame.region != group.base.region:
        cloned.layout.fit(group.control.frame.region)

    return cloned


def clone_node(node: BaseLayer) -> BaseLayer:
    """Polymorphically clones any graphical node (Layer, TextLayer, ShapeLayer or GroupLayer)."""
    if isinstance(node, Layer):
        return clone_layer(node)
    elif isinstance(node, TextLayer):
        return clone_text_layer(node)
    elif isinstance(node, ShapeLayer):
        return clone_shape_layer(node)
    elif isinstance(node, GroupLayer):
        return clone_group(node)
    raise TypeError(f"Unsupported node type for cloning: {type(node).__name__}")


def merge(
    layers: Sequence[BaseLayer] | Container,
    name: str = "Group",
) -> GroupLayer:
    """Creates a non-destructive grouped composition (GroupLayer) containing decoupled
    copies of the given layers.
    """
    if not layers:
        raise ValueError("No layers provided for merge.")

    group = GroupLayer(name=name)

    for item in layers:
        cloned = clone_node(item)
        cloned._absorb_parent_delta(item.parent.matrix @ item._parent_inverse)
        group.append(cloned)

    return group


def flatten(
    layers: Sequence[BaseLayer] | Container,
    name: str = "Layer",
    format: ImageFormat | None = None,
    interp: InterpMode = InterpMode.LANCZOS,
    bg_color: tuple[int, ...] | None = None,
    cache: AbstractLayerCache | None = None,
) -> Layer:
    """Faithfully renders the layer composition and returns a single rasterized flat Layer."""
    if not layers:
        raise ValueError("No layers provided for flatten.")

    renderable_nodes = [item for item in layers if item.is_renderable]
    if not renderable_nodes:
        raise ValueError("No renderable layers found for flatten.")

    resolved_format = format if format is not None else renderable_nodes[-1].format
    renderer = CanvasRender()

    if isinstance(layers, GroupLayer):
        roi = calculate_effective_region(layers)
        if roi is None:
            raise ValueError("No renderable layers found for flatten.")
        rendered_image = renderer.render_layer(layers, interp=interp, cache=cache)
        if rendered_image is None:
            raise ValueError("Failed to render layers for flatten.")
        if bg_color is not None:
            bg = Image.new(
                rendered_image.size,
                resolved_format,
                color=bg_color,
                dtype=rendered_image.dtype,
            )
            blend_normal(bg, harmonize_rendered_image(rendered_image, bg))
            rendered_image = bg
        elif format is not None and rendered_image.format != resolved_format:
            rendered_image = rendered_image.to_format(resolved_format)
    else:
        regions = [
            r
            for item in renderable_nodes
            if (r := calculate_effective_region(item)) is not None
        ]
        if not regions:
            raise ValueError("No renderable layers found for flatten.")
        roi = reduce(or_, regions)
        rendered_image = renderer.render_container(
            layers,
            format=resolved_format,
            interp=interp,
            bg_color=bg_color,
            cache=cache,
        )
        if rendered_image is None:
            raise ValueError("Failed to render layers for flatten.")

    flat_layer = Layer(rendered_image, name=name)
    flat_layer.region = roi

    if isinstance(layers, GroupLayer):
        flat_layer.blend_mode = layers.blend_mode
        flat_layer.opacity = layers.opacity
        flat_layer.visible = layers.visible
    else:
        flat_layer.blend_mode = renderable_nodes[0].blend_mode
        flat_layer.visible = renderable_nodes[-1].visible

    return flat_layer


class LayerComposition:
    """Pure operations for layer blending, grouping, and composition."""

    @staticmethod
    def merge(
        layers: Sequence[BaseLayer] | Container,
        name: str = "Group",
    ) -> GroupLayer:
        return merge(layers, name=name)

    @staticmethod
    def flatten(
        layers: Sequence[BaseLayer] | Container,
        name: str = "Layer",
        format: ImageFormat | None = None,
        interp: InterpMode = InterpMode.LANCZOS,
        bg_color: tuple[int, ...] | None = None,
        cache: AbstractLayerCache | None = None,
    ) -> Layer:
        return flatten(
            layers,
            name=name,
            format=format,
            interp=interp,
            bg_color=bg_color,
            cache=cache,
        )

    @staticmethod
    def clone(node: BaseLayer) -> BaseLayer:
        return clone_node(node)


class Combine:
    """Stateful service attached to a Document for merging/flattening layers in the document tree."""

    @classmethod
    def history_spec(cls) -> dict[str, Track]:
        return {"*": Track(policy=AtomicPolicy())}

    def __init__(self, doc: Document) -> None:
        self._doc = doc

    def _resolve_target_and_sequence(
        self,
        target: BaseLayer | str,
        count: int,
    ) -> tuple[Container, list[BaseLayer], int]:
        if count < 1:
            raise ValueError("count must be at least 1.")

        if isinstance(target, str):
            resolved_target = self._doc[target]
        elif isinstance(target, BaseLayer):
            resolved_target = target
        else:
            raise TypeError(
                f"Invalid target type {type(target).__name__}. Expected BaseLayer or str."
            )

        parent = resolved_target.parent
        if parent is _NULL_CONTAINER or not isinstance(parent, Container):
            raise ValueError(
                f"Layer '{resolved_target.name}' does not belong to a valid container in the document."
            )

        if resolved_target not in parent._children:
            raise ValueError(
                f"Layer '{resolved_target.name}' is not in its parent container."
            )

        target_idx = parent._children.index(resolved_target)

        # Collect up to `count` visible sibling layers downwards
        collected: list[BaseLayer] = []
        for i in range(target_idx - 1, -1, -1):
            sibling = parent._children[i]
            if sibling.visible:
                collected.append(sibling)
                if len(collected) == count:
                    break

        if not collected:
            raise ValueError(
                f"No visible layers found below '{resolved_target.name}' in the same container to merge."
            )

        # Order from bottom to top for composition
        sequence: list[BaseLayer] = list(reversed(collected)) + [resolved_target]
        lowest_index = parent._children.index(sequence[0])

        return parent, sequence, lowest_index

    def _validate_name(self, name: str, sequence: list[BaseLayer]) -> None:
        if not name or not isinstance(name, str):
            raise ValueError("A valid non-empty string name is required.")
        found = self._doc.find(name, recursive=True)
        if found is not None and found not in sequence:
            raise ValueError(f"A layer named '{name}' already exists in the document.")

    def merge(
        self,
        target: BaseLayer | str,
        name: str,
        count: int = 1,
        remove_source: bool = True,
    ) -> GroupLayer:
        """Merges the target layer with up to 'count' visible layers below it into a GroupLayer."""
        parent, sequence, lowest_index = self._resolve_target_and_sequence(target, count)
        self._validate_name(name, sequence if remove_source else [])

        merged_group = merge(sequence, name=name)

        if remove_source:
            for layer in sequence:
                parent.remove(layer, keep_global=False)
            parent.insert(lowest_index, merged_group)

        return merged_group

    def flatten(
        self,
        target: BaseLayer | str,
        name: str,
        count: int = 1,
        format: ImageFormat | None = None,
        interp: InterpMode = InterpMode.LANCZOS,
        bg_color: tuple[int, ...] | None = None,
        remove_source: bool = True,
        cache: AbstractLayerCache | None = None,
    ) -> Layer:
        """Flattens the target layer with up to 'count' visible layers below it into a single rasterized Layer."""
        parent, sequence, lowest_index = self._resolve_target_and_sequence(target, count)
        self._validate_name(name, sequence if remove_source else [])

        resolved_format = format if format is not None else sequence[-1].format

        flat_layer = flatten(
            sequence,
            name=name,
            format=resolved_format,
            interp=interp,
            bg_color=bg_color,
            cache=cache,
        )
        flat_layer.blend_mode = sequence[0].blend_mode
        flat_layer.visible = sequence[-1].visible

        if remove_source:
            for layer in sequence:
                parent.remove(layer)
            parent.insert(lowest_index, flat_layer)

        return flat_layer

    def bake(
        self,
        target: GroupLayer | str,
        name: str | None = None,
        format: ImageFormat | None = None,
        interp: InterpMode = InterpMode.LANCZOS,
        bg_color: tuple[int, ...] | None = None,
        cache: AbstractLayerCache | None = None,
    ) -> Layer:
        """Bakes a GroupLayer and replaces it with a flat Layer in its parent container."""
        group = self._doc[target] if isinstance(target, str) else target
        if not isinstance(group, GroupLayer):
            raise TypeError(f"Expected GroupLayer, got {type(group).__name__}.")

        parent = group.parent
        if parent is _NULL_CONTAINER or not isinstance(parent, Container):
            raise ValueError(
                f"Group '{group.name}' is not attached to a valid container."
            )

        resolved_name = name or group.name
        resolved_format = format or group.format

        self._validate_name(resolved_name, [group])

        flat_layer = flatten(
            group,
            name=resolved_name,
            format=resolved_format,
            interp=interp,
            bg_color=bg_color,
            cache=cache,
        )
        flat_layer.blend_mode = group.blend_mode
        flat_layer.opacity = group.opacity
        flat_layer.visible = group.visible

        idx = parent._children.index(group)
        parent.remove(group)
        parent.insert(idx, flat_layer)

        return flat_layer

    def bake_stack(
        self,
        name: str = "Layer",
        format: ImageFormat | None = None,
        interp: InterpMode = InterpMode.LANCZOS,
        bg_color: tuple[int, ...] | None = None,
        cache: AbstractLayerCache | None = None,
    ) -> Layer:
        """Bakes the entire document's LayerStack into a single flat Layer."""
        self._validate_name(name, list(self._doc.stack))

        resolved_format = (
            format
            if format is not None
            else (
                self._doc.stack[-1].format
                if len(self._doc.stack) > 0
                else ImageFormat.RGBA
            )
        )

        flat_layer = flatten(
            self._doc.stack,
            name=name,
            format=resolved_format,
            interp=interp,
            bg_color=bg_color,
            cache=cache,
        )
        flat_layer.blend_mode = BlendMode.NORMAL
        flat_layer.opacity = 1.0
        flat_layer.visible = True

        self._doc.stack.clear()
        self._doc.stack.append(flat_layer)

        return flat_layer
