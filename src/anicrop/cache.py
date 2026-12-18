from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Iterator, Sequence
from weakref import WeakKeyDictionary, ref

import numpy as np

from anicrop.container import BaseLayer, Container, GroupLayer
from anicrop.edit_layer import EditStack
from anicrop.effect import BoundEffect, Effect, EffectStack
from anicrop.interfaces.cache import AbstractLayerCache, Cacheable
from anicrop.layer import Layer
from anicrop.spatial import Region

if TYPE_CHECKING:
    from anicrop.edit_layer import EditLayer
    from anicrop.enums import ImageFormat
    from anicrop.image import Image


def is_cacheable_effect(effect: Effect) -> bool:
    """Verifica se o efeito é estático e elegível para cache."""
    target = effect
    while isinstance(target, BoundEffect):
        target = target.effect
    return isinstance(target, Cacheable)


def snapshot_effect(effect: Effect) -> tuple[ref[Effect], dict[str, Any]]:
    """Gera uma tupla imutável com weakref e dicionário de estado observável do efeito."""
    state = effect.cache_state() if isinstance(effect, Cacheable) else {}
    return (ref(effect), state)


def snapshot_edit(edit: EditLayer) -> tuple[ref[EditLayer], dict[str, Any]]:
    """Retorna tupla com weakref e dicionário de estado observável da edição."""
    state = (
        edit.cache_state()
        if isinstance(edit, Cacheable)
        else {"visible": edit.visible, "blend_mode": edit.blend_mode}
    )
    return (ref(edit), state)


class LayerFrameState:
    """Estado e metadados de cache de uma camada registrada."""

    def __init__(self) -> None:
        self.matrix: np.ndarray | None = None
        self.matrix_2x2_bytes: bytes | None = None
        self.baked_warp: Image | None = None
        self.baked_effects: Image | None = None
        self.background_calls: int = 0

        self.baked_edits_snapshot: tuple[tuple[ref[EditLayer], dict[str, Any]], ...] = ()
        self.baked_effects_snapshot: tuple[tuple[ref[Effect], dict[str, Any]], ...] = ()


def wrap_background(
    status: LayerFrameState, original_func: Callable[..., Any]
) -> Callable[..., Any]:
    """Empacota background para retornar o buffer pré-assado quando disponível."""

    def wrapper(size: Any, format: ImageFormat, dtype: Any = np.uint8) -> Image:
        if status.baked_warp is None:
            status.baked_warp = original_func(size, format, dtype=dtype)
        status.background_calls += 1
        return status.baked_warp

    return wrapper


class CachedLayerView:
    """View efêmera e isolada de uma Layer para 1 render sem mutar a Layer original."""

    __slots__ = ("_layer", "edits", "effects", "background")

    def __init__(
        self,
        layer: Layer,
        edits: EditStack,
        effects: EffectStack,
        background: Callable[..., Any],
    ) -> None:
        object.__setattr__(self, "_layer", layer)
        object.__setattr__(self, "edits", edits)
        object.__setattr__(self, "effects", effects)
        object.__setattr__(self, "background", background)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._layer, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in CachedLayerView.__slots__:
            object.__setattr__(self, name, value)
        else:
            setattr(self._layer, name, value)


class CachedGroupView:
    """View efêmera de um GroupLayer expondo filhos envolvidos em CachedLayerView."""

    __slots__ = ("_group", "_children")

    def __init__(self, group: GroupLayer, children: list[Any]) -> None:
        object.__setattr__(self, "_group", group)
        object.__setattr__(self, "_children", children)

    def __len__(self) -> int:
        return len(self._children)

    def __iter__(self) -> Iterator[Any]:
        return iter(self._children)

    def __reversed__(self) -> Iterator[Any]:
        return reversed(self._children)

    def __getitem__(self, index: Any) -> Any:
        return self._children[index]

    def __getattr__(self, name: str) -> Any:
        return getattr(self._group, name)


BaseLayer.register(CachedLayerView)
Layer.register(CachedLayerView)
BaseLayer.register(CachedGroupView)
Container.register(CachedGroupView)
GroupLayer.register(CachedGroupView)


class CacheEffect(Effect):
    """Efeito guardião de cache posicionado no início da cadeia de efeitos da view."""

    def __init__(
        self,
        status: LayerFrameState,
        layer: Layer,
        delta_edits: EditStack,
        bg_fn: Callable[..., Any],
        has_user_effects: bool = False,
        has_dynamic_following: bool = False,
    ) -> None:
        super().__init__(visible=True, name="CacheEffect")
        self.status = status
        self.layer = layer
        self.delta_edits = delta_edits
        self.bg_fn = bg_fn
        self.has_user_effects = has_user_effects
        self.has_dynamic_following = has_dynamic_following

    def get_padding(self) -> tuple[int, int, int, int]:
        return (0, 0, 0, 0)

    def merge(self, other: Effect, matrix: np.ndarray) -> Effect | None:
        return None

    def apply(self, image: Image, matrix: np.ndarray) -> Image:
        has_mask = self.layer.mask is not None and self.layer.mask.visible

        # 1. Se já temos baked_warp e o renderizador usou Fast-Path (background_calls == 0):
        if self.status.baked_warp is not None and self.status.background_calls == 0:
            bg = self.bg_fn(image.size, self.layer.format, dtype=image.dtype)
            active_edit = next((e for e in self.delta_edits if e.visible), None)
            if active_edit is not None:
                active_edit.blend_into(bg, image, Region.from_size(*image.size))
            image = bg
        elif self.status.baked_warp is None:
            self.status.baked_warp = image.crop()
            image = self.status.baked_warp

        # Atualiza metadados de estado após a captura do baked_warp
        self.status.matrix = self.layer.matrix.copy()
        self.status.matrix_2x2_bytes = self.layer.matrix[:2, :2].tobytes()
        if self.status.baked_warp is not None:
            self.status.baked_edits_snapshot = tuple(
                snapshot_edit(e) for e in self.layer._edits
            )

        # 2. Se já temos o bake dos efeitos prontos:
        if self.status.baked_effects is not None:
            return (
                self.status.baked_effects.crop()
                if (has_mask or self.has_dynamic_following)
                else self.status.baked_effects
            )

        # 3. Se não temos o bake dos efeitos:
        if has_mask or self.has_user_effects:
            return image.crop()

        return image


class CaptureBakedEffectsEffect(Effect):
    """Efeito de captura que armazena a imagem resultante após os efeitos estáticos."""

    def __init__(
        self,
        status: LayerFrameState,
        layer: Layer,
        static_effects: list[Effect] | None = None,
        has_dynamic_following: bool = False,
    ) -> None:
        super().__init__(visible=True, name="CaptureBakedEffectsEffect")
        self.status = status
        self.layer = layer
        self.static_effects = static_effects or []
        self.has_dynamic_following = has_dynamic_following

    def get_padding(self) -> tuple[int, int, int, int]:
        return (0, 0, 0, 0)

    def merge(self, other: Effect, matrix: np.ndarray) -> Effect | None:
        return None

    def apply(self, image: Image, matrix: np.ndarray) -> Image:
        has_mask = self.layer.mask is not None and self.layer.mask.visible
        self.status.baked_effects = image
        self.status.baked_effects_snapshot = tuple(
            snapshot_effect(e) for e in self.static_effects
        )
        return (
            image.crop()
            if (has_mask or self.has_dynamic_following)
            else image
        )


def _build_cached_view(layer: Layer, status: LayerFrameState) -> CachedLayerView:
    """Constrói uma CachedLayerView isolada para a camada sem mutar a Layer real."""
    status.background_calls = 0
    bg_fn = wrap_background(status, layer.background)

    # 1. Distorção da matriz (rotação e escala 2x2): se mudou, o warp é inválido
    curr_2x2_bytes = layer.matrix[:2, :2].tobytes()
    matrix_changed = (
        status.matrix_2x2_bytes is None
        or curr_2x2_bytes != status.matrix_2x2_bytes
    )

    # 2. Verificar integridade dos edits que compõem o baked_warp
    edits_changed = False
    if status.baked_warp is not None:
        if len(layer._edits) < len(status.baked_edits_snapshot):
            edits_changed = True
        else:
            for (saved_ref, saved_state), current in zip(
                status.baked_edits_snapshot, layer._edits
            ):
                curr_state = (
                    current.cache_state()
                    if isinstance(current, Cacheable)
                    else {"visible": current.visible, "blend_mode": current.blend_mode}
                )
                if saved_ref() is not current or saved_state != curr_state:
                    edits_changed = True
                    break

    # 3. Particionar efeitos entre estáticos e dinâmicos e verificar snapshot
    visible_user_effects = [e for e in layer._effects if e.visible]

    first_dynamic_idx = -1
    for i, eff in enumerate(visible_user_effects):
        if not is_cacheable_effect(eff):
            first_dynamic_idx = i
            break

    if first_dynamic_idx == -1:
        static_effects = visible_user_effects
        dynamic_effects: list[Effect] = []
    elif first_dynamic_idx == 0:
        static_effects = []
        dynamic_effects = visible_user_effects
    else:
        static_effects = visible_user_effects[:first_dynamic_idx]
        dynamic_effects = visible_user_effects[first_dynamic_idx:]

    has_dynamic = bool(dynamic_effects)
    has_user_effects = bool(visible_user_effects)

    current_static_snapshot = tuple(snapshot_effect(e) for e in static_effects)
    effects_changed = (
        status.baked_effects is not None
        and current_static_snapshot != status.baked_effects_snapshot
    )

    # 4. Invalidação de bakes
    has_new_edits = (
        status.baked_warp is not None
        and len(layer._edits) > len(status.baked_edits_snapshot)
    )

    if matrix_changed or edits_changed:
        status.baked_warp = None
        status.baked_effects = None
        status.baked_edits_snapshot = ()
        status.baked_effects_snapshot = ()
    elif effects_changed or has_new_edits:
        status.baked_effects = None
        status.baked_effects_snapshot = ()

    # 5. Preparar os edits na view (sem mutar layer._edits)
    if status.baked_warp is None:
        status.baked_edits_snapshot = tuple(snapshot_edit(e) for e in layer._edits)
        view_edits = EditStack(layer._edits)
    else:
        view_edits = EditStack(layer._edits[len(status.baked_edits_snapshot):])

    # 6. Preparar os efeitos na view (sem mutar layer._effects)
    if status.baked_effects is not None:
        view_effects = EffectStack([
            CacheEffect(
                status,
                layer,
                view_edits,
                bg_fn,
                has_user_effects=has_user_effects,
                has_dynamic_following=has_dynamic,
            ),
            *dynamic_effects,
        ])
    elif static_effects:
        view_effects = EffectStack([
            CacheEffect(
                status,
                layer,
                view_edits,
                bg_fn,
                has_user_effects=has_user_effects,
                has_dynamic_following=True,
            ),
            *static_effects,
            CaptureBakedEffectsEffect(
                status,
                layer,
                static_effects=static_effects,
                has_dynamic_following=has_dynamic,
            ),
            *dynamic_effects,
        ])
    elif dynamic_effects:
        view_effects = EffectStack([
            CacheEffect(
                status,
                layer,
                view_edits,
                bg_fn,
                has_user_effects=has_user_effects,
                has_dynamic_following=True,
            ),
            *dynamic_effects,
        ])
    else:
        view_effects = EffectStack([
            CacheEffect(
                status,
                layer,
                view_edits,
                bg_fn,
                has_user_effects=has_user_effects,
            )
        ])

    return CachedLayerView(layer, view_edits, view_effects, bg_fn)


class LayerCache(AbstractLayerCache):
    """Gerenciador central de cache incremental baseado em CachedLayerView."""

    def __init__(self) -> None:
        self._states: WeakKeyDictionary[Layer, LayerFrameState] = WeakKeyDictionary()

    def register(self, item: Layer | Container) -> None:
        """Registra a camada ou contêiner (recursivo) para gerenciamento de cache."""
        target = getattr(item, "_target", item)
        if isinstance(target, Container):
            for child in target:
                if isinstance(child, (Layer, Container)):
                    self.register(child)
            return

        if not isinstance(target, Layer):
            return

        if target not in self._states:
            self._states[target] = LayerFrameState()

    def unregister(self, item: Layer | Container) -> None:
        """Remove a camada ou contêiner do gerenciamento de cache."""
        target = getattr(item, "_target", item)
        if isinstance(target, Container):
            for child in target:
                if isinstance(child, (Layer, Container)):
                    self.unregister(child)
            return

        if not isinstance(target, Layer):
            return

        self._states.pop(target, None)

    def wrap(
        self,
        target: BaseLayer | Container | Sequence[BaseLayer],
        effective_region: Region | None = None,
    ) -> Any:
        """Retorna view/sequência cacheada para Layer, GroupLayer, Container ou Sequence."""
        raw = getattr(target, "_target", target)

        if isinstance(raw, Layer):
            if raw not in self._states:
                return target
            if effective_region is not None:
                if not effective_region.overlaps(raw.global_region):
                    return target
                if (raw.global_region & effective_region).size != raw.global_region.size:
                    return target
            return _build_cached_view(raw, self._states[raw])

        if isinstance(raw, GroupLayer):
            children = list(raw)
            wrapped = [self.wrap(child, effective_region) for child in children]
            if all(w is c for w, c in zip(wrapped, children)):
                return target
            return CachedGroupView(raw, wrapped)

        if isinstance(raw, (Container, Sequence)) and not isinstance(raw, (str, bytes)):
            items = list(raw)
            wrapped = [self.wrap(item, effective_region) for item in items]
            if all(w is c for w, c in zip(wrapped, items)):
                return target
            return wrapped

        return target

    def is_dirty(self, layer: Layer) -> bool:
        """Verifica se a camada precisa ser renderizada do zero."""
        target = getattr(layer, "_target", layer)
        if target not in self._states:
            return True
        status = self._states[target]
        if status.baked_warp is None or status.matrix_2x2_bytes is None:
            return True
        if target.matrix[:2, :2].tobytes() != status.matrix_2x2_bytes:
            return True
        if len(target._edits) != len(status.baked_edits_snapshot):
            return True
        for (saved_ref, saved_state), current in zip(
            status.baked_edits_snapshot, target._edits
        ):
            curr_state = (
                current.cache_state()
                if isinstance(current, Cacheable)
                else {"visible": current.visible, "blend_mode": current.blend_mode}
            )
            if saved_ref() is not current or saved_state != curr_state:
                return True
        if status.baked_effects is not None:
            visible_user_effects = [e for e in target._effects if e.visible]
            static_effects = []
            for eff in visible_user_effects:
                if not is_cacheable_effect(eff):
                    break
                static_effects.append(eff)
            current_static_snapshot = tuple(snapshot_effect(e) for e in static_effects)
            if current_static_snapshot != status.baked_effects_snapshot:
                return True
        return False

    def set_baked(
        self,
        layer: Layer,
        image: Image,
        matrix: np.ndarray | None = None,
    ) -> None:
        """Injeta externamente um buffer pré-assado na camada (ex: Anifuse 2-pass)."""
        target = getattr(layer, "_target", layer)
        if target not in self._states:
            self.register(target)
        status = self._states[target]
        status.baked_warp = image
        status.baked_effects = None
        status.matrix = target.matrix.copy() if matrix is None else matrix.copy()
        status.matrix_2x2_bytes = status.matrix[:2, :2].tobytes()
        status.baked_edits_snapshot = tuple(snapshot_edit(e) for e in target._edits)
        status.baked_effects_snapshot = ()

    def get_state(self, layer: Layer) -> LayerFrameState | None:
        """Retorna o estado de cache da camada, se registrada."""
        target = getattr(layer, "_target", layer)
        return self._states.get(target)
