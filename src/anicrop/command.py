from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from anicrop.geometry import GeometryController

_UNSET: Any = object()


def unwrap(obj: Any) -> Any:
    """Extrai o objeto de domínio real caso obj seja um HistoryProxy."""
    if getattr(type(obj), "_IS_HISTORY_PROXY", False):
        return object.__getattribute__(obj, "_target")
    return obj


def _clone_value(val: Any) -> Any:
    """Cria uma cópia isolada de um valor mutável (ndarray, copy(), __copy__)."""
    if val is None or isinstance(val, (int, float, str, bool, bytes, tuple, frozenset)):
        return val
    if isinstance(val, np.ndarray):
        return np.copy(val)
    copy_method = getattr(val, "copy", None)
    if callable(copy_method):
        return copy_method()
    if hasattr(type(val), "__copy__"):
        return copy.copy(val)
    return val


def _values_equal(a: Any, b: Any) -> bool:
    """Compara dois valores de forma segura para arrays NumPy e objetos gerais."""
    if a is b:
        return True
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        return bool(np.array_equal(a, b, equal_nan=True))
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return False
    return bool(a == b)


def _is_root_container(obj: Any) -> bool:
    raw = unwrap(obj)
    return bool(
        getattr(raw, "_IS_ROOT_CONTAINER", False) or type(raw).__name__ == "LayerStack"
    )


def _is_null_container(obj: Any) -> bool:
    raw = unwrap(obj)
    return not hasattr(raw, "parent") and hasattr(raw, "_children")


class Command(ABC):
    """Interface abstrata base para comandos reversíveis de histórico."""

    def __init__(self, name: str, target: Any, value: Any = _UNSET):
        self._sealed = False
        self._target = unwrap(target)
        self._value = value
        self._name = name
        self._merge_key: Any = None

    @classmethod
    def from_call(
        cls,
        target: Any,
        name: str,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Command:
        """Fábrica padronizada de comando a partir dos argumentos reais da chamada."""
        return cls(name, target)

    @property
    def target(self) -> Any:
        return self._target

    @property
    def name(self) -> str:
        return self._name

    @property
    def is_sealed(self) -> bool:
        return self._sealed

    @property
    def merge_key(self) -> Any:
        return self._merge_key

    @merge_key.setter
    def merge_key(self, key: Any) -> None:
        self._merge_key = key

    @abstractmethod
    def execute(self) -> None:
        pass

    @abstractmethod
    def undo(self) -> None:
        pass

    @abstractmethod
    def has_changes(self) -> bool:
        pass

    def seal(self) -> None:
        self._sealed = True

    def capture_after(self) -> None:
        """Recaptura o estado final após uma mutação adicional mesclada neste comando."""
        self._sealed = False
        self.seal()


# ============================================================================
# Comandos Genéricos Reutilizáveis
# ============================================================================


class AttrCommand(Command):
    """Comando O(1) que rastreia deltas de um ou mais atributos (suporta None e ndarray)."""

    def __init__(self, name: str, target: Any, value: Any = _UNSET):
        super().__init__(name, target, value)
        self._deltas: dict[str, tuple[Any, Any]] = {}
        self._pending: dict[str, Any] = {}

        if name and hasattr(self._target, name):
            old_val = getattr(self._target, name)
            if value is not _UNSET:
                self.record_change(name, old_val, value)
            else:
                self._pending[name] = _clone_value(old_val)

    def begin_attr(self, prop_name: str) -> None:
        """Captura o valor inicial de um atributo adicional antes da mutação (GroupPolicy)."""
        if (
            prop_name not in self._deltas
            and prop_name not in self._pending
            and hasattr(self._target, prop_name)
        ):
            self._pending[prop_name] = _clone_value(getattr(self._target, prop_name))

    def record_change(self, prop_name: str, old_val: Any, new_val: Any) -> None:
        """Registra a transição de valor de um atributo, preservando o estado inicial."""
        old_stored = _clone_value(old_val)
        new_stored = _clone_value(new_val)
        if prop_name in self._deltas:
            initial_old, _ = self._deltas[prop_name]
            self._deltas[prop_name] = (initial_old, new_stored)
        else:
            self._deltas[prop_name] = (old_stored, new_stored)
        self._pending.pop(prop_name, None)

    def _flush_pending(self) -> None:
        for prop_name, initial_old in list(self._pending.items()):
            if hasattr(self._target, prop_name):
                new_val = getattr(self._target, prop_name)
                self._deltas[prop_name] = (initial_old, _clone_value(new_val))
            self._pending.pop(prop_name, None)

    def seal(self) -> None:
        if not self._sealed:
            self._flush_pending()
            self._sealed = True

    def capture_after(self) -> None:
        self._flush_pending()
        for prop_name in list(self._deltas.keys()):
            if hasattr(self._target, prop_name):
                initial_old, _ = self._deltas[prop_name]
                self._deltas[prop_name] = (
                    initial_old,
                    _clone_value(getattr(self._target, prop_name)),
                )
        self._sealed = True

    def undo(self) -> None:
        if not self._sealed:
            self.seal()
        for prop_name, (old_val, _) in reversed(list(self._deltas.items())):
            setattr(self._target, prop_name, _clone_value(old_val))

    def execute(self) -> None:
        if not self._sealed:
            return
        for prop_name, (_, new_val) in self._deltas.items():
            setattr(self._target, prop_name, _clone_value(new_val))

    def has_changes(self) -> bool:
        return any(
            not _values_equal(old_val, new_val)
            for old_val, new_val in self._deltas.values()
        )


_FIELD_SNAPSHOT_CACHE: dict[tuple[str, ...], type[FieldSnapshotCommand]] = {}


class FieldSnapshotCommand(Command):
    """Comando genérico que captura e restaura um conjunto fixo de atributos internos."""

    FIELDS: tuple[str, ...] = ()

    @classmethod
    def for_fields(cls, *fields: str) -> type[FieldSnapshotCommand]:
        """Retorna (com cache) uma subclasse especializada para os atributos informados."""
        key = tuple(fields)
        cached = _FIELD_SNAPSHOT_CACHE.get(key)
        if cached is not None:
            return cached
        sub_name = "FieldSnapshotCommand_" + "_".join(f.lstrip("_") for f in key)
        sub_cls: type[FieldSnapshotCommand] = type(sub_name, (cls,), {"FIELDS": key})
        _FIELD_SNAPSHOT_CACHE[key] = sub_cls
        return sub_cls

    def __init__(self, name: str, target: Any, value: Any = _UNSET):
        super().__init__(name, target, value)
        self._before = self._capture()
        self._after = self._before

    def _capture(self) -> tuple[Any, ...]:
        return tuple(_clone_value(getattr(self._target, attr)) for attr in self.FIELDS)

    def seal(self) -> None:
        if not self._sealed:
            self._after = self._capture()
            self._sealed = True

    def capture_after(self) -> None:
        self._after = self._capture()
        self._sealed = True

    def undo(self) -> None:
        if not self._sealed:
            self.seal()
        for attr, val in zip(self.FIELDS, self._before):
            setattr(self._target, attr, _clone_value(val))

    def execute(self) -> None:
        if not self._sealed:
            return
        for attr, val in zip(self.FIELDS, self._after):
            setattr(self._target, attr, _clone_value(val))

    def has_changes(self) -> bool:
        if not self._sealed:
            return True
        return any(
            not _values_equal(before, after)
            for before, after in zip(self._before, self._after)
        )


_COLLECTION_ATTR_CACHE: dict[str, type[CollectionCommand]] = {}


class CollectionCommand(Command):
    """Comando genérico para coleções mutáveis (snapshot via list() e restore via clear+extend)."""

    ATTR: str | None = None

    @classmethod
    def on_attr(cls, attr: str) -> type[CollectionCommand]:
        """Retorna subclasse que opera sobre uma coleção em um atributo interno (ex: '_edits')."""
        cached = _COLLECTION_ATTR_CACHE.get(attr)
        if cached is not None:
            return cached
        sub_cls: type[CollectionCommand] = type(
            f"CollectionCommand_{attr.lstrip('_')}", (cls,), {"ATTR": attr}
        )
        _COLLECTION_ATTR_CACHE[attr] = sub_cls
        return sub_cls

    def __init__(self, name: str, target: Any, value: Any = _UNSET):
        super().__init__(name, target, value)
        self._before = list(self._get_collection())
        self._after = self._before

    def _get_collection(self) -> Any:
        return getattr(self._target, self.ATTR) if self.ATTR is not None else self._target

    def seal(self) -> None:
        if not self._sealed:
            self._after = list(self._get_collection())
            self._sealed = True

    def capture_after(self) -> None:
        self._after = list(self._get_collection())
        self._sealed = True

    def undo(self) -> None:
        if not self._sealed:
            self.seal()
        col = self._get_collection()
        col.clear()
        col.extend(self._before)

    def execute(self) -> None:
        if not self._sealed:
            return
        col = self._get_collection()
        col.clear()
        col.extend(self._after)

    def has_changes(self) -> bool:
        if not self._sealed:
            return True
        return self._before != self._after


class SliceCommand(Command):
    """Comando genérico de micro-snapshot para mutações por indexação (__setitem__)."""

    def __init__(self, name: str, target: Any, value: Any = _UNSET):
        super().__init__(name, target, value)
        self._key = value
        self._before = np.copy(self._target[self._key])
        self._after = self._before

    @classmethod
    def from_call(
        cls,
        target: Any,
        name: str,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> SliceCommand:
        key = args[0] if args else (kwargs or {}).get("item")
        return cls(name, target, key)

    def seal(self) -> None:
        if not self._sealed:
            self._after = np.copy(self._target[self._key])
            self._sealed = True

    def capture_after(self) -> None:
        self._after = np.copy(self._target[self._key])
        self._sealed = True

    def undo(self) -> None:
        if not self._sealed:
            self.seal()
        self._target[self._key] = np.copy(self._before)

    def execute(self) -> None:
        if not self._sealed:
            return
        self._target[self._key] = np.copy(self._after)

    def has_changes(self) -> bool:
        if not self._sealed:
            return True
        return not bool(np.array_equal(self._before, self._after))


class MacroCommand(Command):
    """Comando composto que encapsula múltiplos sub-comandos como uma única unidade atômica."""

    def __init__(self, name: str = "Macro", target: Any = None, value: Any = _UNSET):
        super().__init__(name, target, value)
        self._commands: list[Command] = []

    def seal(self) -> None:
        for cmd in self._commands:
            if not cmd._sealed:
                cmd.seal()
        self._commands = [c for c in self._commands if c.has_changes()]
        self._sealed = True

    def execute(self) -> None:
        for cmd in self._commands:
            cmd.execute()

    def undo(self) -> None:
        for cmd in reversed(self._commands):
            cmd.undo()

    def has_changes(self) -> bool:
        return len(self._commands) > 0


# ============================================================================
# Comandos Especializados de Domínio
# ============================================================================


def _restore_transform(item: Any, saved: Any) -> None:
    """Restores a saved Composer snapshot in-place when compatible."""
    if saved is None:
        return
    current = getattr(item, "_transform", None)
    if current is not None and type(current) is type(saved):
        current.copy_from(saved)
    else:
        item._transform = saved.copy()


class ContainerSnapshot:
    """Snapshot relacional de um contêiner (preserva _children, parent, _parent_inverse e _transform)."""

    def __init__(self, item: Any):
        self._parent_inverse = np.copy(item._parent_inverse)
        self._children = list(item._children)
        self._parent_children = list(item.parent._children)
        self._parent = item.parent
        self._transform = (
            item._transform.copy() if hasattr(item, "_transform") else None
        )
        self._item = item

    def restore(self) -> None:
        self._item._parent_inverse = np.copy(self._parent_inverse)
        self._item._children = list(self._children)
        self._item.parent = self._parent
        self._parent._children = list(self._parent_children)
        _restore_transform(self._item, self._transform)

    def has_change(self, other: ContainerSnapshot) -> bool:
        return (
            self._children != other._children
            or self._parent_children != other._parent_children
            or not _values_equal(self._parent_inverse, other._parent_inverse)
            or (
                self._transform is not None
                and other._transform is not None
                and self._transform != other._transform
            )
        )


class NodeContainerSnapshot:
    """Snapshot relacional de um nó folha (preserva parent, _parent_inverse e _transform)."""

    def __init__(self, item: Any):
        self._parent_inverse = np.copy(item._parent_inverse)
        self._parent = item.parent
        self._transform = (
            item._transform.copy() if hasattr(item, "_transform") else None
        )
        self._item = item

    def restore(self) -> None:
        self._item._parent_inverse = np.copy(self._parent_inverse)
        self._item.parent = self._parent
        _restore_transform(self._item, self._transform)

    def has_change(self, other: NodeContainerSnapshot) -> bool:
        return (
            self._parent is not other._parent
            or not _values_equal(self._parent_inverse, other._parent_inverse)
            or (
                self._transform is not None
                and other._transform is not None
                and self._transform != other._transform
            )
        )


class NullContainerSnapshot:
    """Snapshot neutro para o NullContainer."""

    def __init__(self, item: Any):
        self._item = item

    def restore(self) -> None:
        pass

    def has_change(self, other: Any) -> bool:
        return False


def _is_container(obj: Any) -> bool:
    raw = unwrap(obj)
    return hasattr(raw, "_children") and hasattr(raw, "parent")


def _reparent_snapshot(obj: Any) -> Any:
    raw = unwrap(obj)
    if _is_null_container(raw):
        return NullContainerSnapshot(raw)
    if _is_container(raw):
        return ContainerSnapshot(raw)
    if hasattr(raw, "parent") and hasattr(raw, "_parent_inverse"):
        return NodeContainerSnapshot(raw)
    return NullContainerSnapshot(raw)


def _extract_reparent_node(
    target: Any, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> Any:
    if name in (
        "append",
        "remove",
        "move",
        "move_relative",
        "move_to_front",
        "move_to_back",
    ):
        return args[0] if args else kwargs["item"]
    if name == "swap":
        return args[0] if args else kwargs["item_a"]
    if name == "insert":
        return args[1] if len(args) > 1 else kwargs["item"]
    if name == "pop":
        idx = args[0] if args else kwargs.get("index", -1)
        return target[idx]
    if name == "__delitem__":
        idx = args[0] if args else kwargs["index"]
        if isinstance(idx, slice):
            return None
        return target[idx]
    raise ValueError(f"Unsupported ReparentCommand method: {name}")


class ReparentCommand(Command):
    """Comando relacional O(1) para mutações de hierarquia em Containers."""

    def __init__(self, name: str, target: Any, value: Any):
        if _is_root_container(value):
            raise ValueError(
                "A LayerStack is a Root object and cannot be added as a child."
            )
        raw_value = unwrap(value)
        super().__init__(name, target, raw_value)
        self._old_item = _reparent_snapshot(self._target)
        self._old_value = _reparent_snapshot(raw_value)
        self._pvalue = getattr(raw_value, "parent", None)
        self._old_pvalue = (
            _reparent_snapshot(self._pvalue)
            if self._pvalue is not None
            else NullContainerSnapshot(None)
        )

    @classmethod
    def from_call(
        cls,
        target: Any,
        name: str,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> ReparentCommand:
        raw_target = unwrap(target)
        node = _extract_reparent_node(raw_target, name, args, kwargs or {})
        return cls(name, raw_target, node)

    def seal(self) -> None:
        if not self._sealed:
            self._new_item = _reparent_snapshot(self._target)
            self._new_value = _reparent_snapshot(self._value)
            self._new_pvalue = (
                _reparent_snapshot(self._pvalue)
                if self._pvalue is not None
                else NullContainerSnapshot(None)
            )
            self._sealed = True

    def capture_after(self) -> None:
        self._new_item = _reparent_snapshot(self._target)
        self._new_value = _reparent_snapshot(self._value)
        self._new_pvalue = (
            _reparent_snapshot(self._pvalue)
            if self._pvalue is not None
            else NullContainerSnapshot(None)
        )
        self._sealed = True

    def execute(self) -> None:
        if not self._sealed:
            return
        self._new_item.restore()
        self._new_value.restore()
        self._new_pvalue.restore()

    def undo(self) -> None:
        if not self._sealed:
            self.seal()
        self._old_item.restore()
        self._old_value.restore()
        self._old_pvalue.restore()

    def has_changes(self) -> bool:
        if not self._sealed:
            return True
        return self._old_item.has_change(self._new_item) or self._old_value.has_change(
            self._new_value
        )


def _collect_containers(container: Any, recursive: bool) -> list[Any]:
    result = [container]
    if recursive:
        for child in container._children:
            if _is_container(child):
                result.extend(_collect_containers(child, recursive=True))
    return result


class ContainerOrderCommand(Command):
    """Comando para reordenação in-place de filhos em containers (ex: reverse recursivo)."""

    def __init__(self, name: str, target: Any, recursive: bool = False):
        super().__init__(name, target, recursive)
        self._containers = _collect_containers(self._target, recursive)
        self._before = [list(c._children) for c in self._containers]
        self._after = self._before

    @classmethod
    def from_call(
        cls,
        target: Any,
        name: str,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> ContainerOrderCommand:
        recursive = bool(args[0]) if args else bool((kwargs or {}).get("recursive", False))
        return cls(name, target, recursive=recursive)

    def seal(self) -> None:
        if not self._sealed:
            self._after = [list(c._children) for c in self._containers]
            self._sealed = True

    def capture_after(self) -> None:
        self._after = [list(c._children) for c in self._containers]
        self._sealed = True

    def undo(self) -> None:
        if not self._sealed:
            self.seal()
        for container, children in zip(self._containers, self._before):
            container._children = list(children)

    def execute(self) -> None:
        if not self._sealed:
            return
        for container, children in zip(self._containers, self._after):
            container._children = list(children)

    def has_changes(self) -> bool:
        if not self._sealed:
            return True
        return self._before != self._after


class GeometryControllerSnapshot:
    """Snapshot do estado de geometria (base/frame/offset) de um GeometryController."""

    def __init__(self, controller: GeometryController):
        self._frame_region = controller.frame.region
        self._frame_strategy = controller.frame
        self._offset = controller._offset
        self._controller = controller

    def restore(self) -> None:
        self._controller._frame = self._frame_strategy
        self._controller._offset = self._offset
        self._controller.sync(self._frame_region)

    def has_change(self, other: GeometryControllerSnapshot) -> bool:
        return (
            self._frame_region != other._frame_region
            or self._frame_strategy is not other._frame_strategy
            or type(self._frame_strategy) is not type(other._frame_strategy)
        )


class GeometryCommand(Command):
    """Comando especializado para propriedades que mutam GeometryController (region, frame, x, y)."""

    def __init__(self, name: str, target: Any, value: Any = _UNSET):
        super().__init__(name, target, value)
        self._old = GeometryControllerSnapshot(self._target.control)
        self._new = self._old

    def seal(self) -> None:
        if not self._sealed:
            self._new = GeometryControllerSnapshot(self._target.control)
            self._sealed = True

    def capture_after(self) -> None:
        self._new = GeometryControllerSnapshot(self._target.control)
        self._sealed = True

    def undo(self) -> None:
        if not self._sealed:
            self.seal()
        self._old.restore()

    def execute(self) -> None:
        if not self._sealed:
            return
        self._new.restore()

    def has_changes(self) -> bool:
        if not self._sealed:
            return True
        return self._old.has_change(self._new)
