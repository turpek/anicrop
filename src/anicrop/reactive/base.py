from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Generic, Iterator, TypeVar

from anicrop.command import AttrCommand, Command
from anicrop.history import Track
from anicrop.reactive.registry import (
    ProxyRegistry,
    get_registry_for_history,
    is_fluent_type,
    is_property_with_setter,
    is_readonly_property,
    resolve_history_spec,
    unwrap_call_args,
    unwrap_target,
    wrap_domain_result,
)

if TYPE_CHECKING:
    from anicrop.history import GlobalHistory

TargetT = TypeVar("TargetT")

_INTERNAL_PROXY_ATTRS = frozenset({
    "_target",
    "_history",
    "_registry",
    "_chain_token",
    "__dict__",
    "__class__",
})


def _wrap_return(
    res: Any,
    proxy: Any,
    target: Any,
    history: GlobalHistory,
    registry: ProxyRegistry,
) -> Any:
    return proxy if res is target else wrap_domain_result(res, history, registry)


def _invoke_method(
    proxy: Any,
    target: Any,
    registry: ProxyRegistry,
    name: str,
    bound_func: Callable,
    track: Track,
    clean_args: tuple[Any, ...],
    clean_kwargs: dict[str, Any],
) -> Any:
    """Invoca método do alvo: se orquestrador (command=None), mantém mutações internas sob proxy."""
    if track.command is not None:
        return bound_func(*clean_args, **clean_kwargs)
    if hasattr(target, "target"):
        orig_owner = target.target
        target.target = registry.get_or_create(orig_owner)
        try:
            return bound_func(*clean_args, **clean_kwargs)
        finally:
            target.target = orig_owner
    unbound = getattr(type(target), name, None)
    if unbound is not None and callable(unbound):
        return unbound(proxy, *clean_args, **clean_kwargs)
    return bound_func(*clean_args, **clean_kwargs)


class HistoryProxy(Generic[TargetT]):
    """Proxy reativo único guiado por history_spec() e GlobalHistory.run()."""

    _IS_HISTORY_PROXY: bool = True

    def __new__(
        cls, target: Any, history: GlobalHistory, registry: ProxyRegistry | None = None
    ):
        if isinstance(target, HistoryProxy):
            return target
        if not is_fluent_type(type(target)):
            reg = registry or get_registry_for_history(history)
            cached = reg._cache.get(id(target))
            if cached is not None:
                return cached
        return super().__new__(cls)

    def __init__(
        self,
        target: TargetT,
        history: GlobalHistory,
        registry: ProxyRegistry | None = None,
    ):
        if hasattr(self, "_target"):
            return
        reg = registry or get_registry_for_history(history)
        super().__setattr__("_target", target)
        super().__setattr__("_history", history)
        super().__setattr__("_registry", reg)
        super().__setattr__("_chain_token", object())
        if not is_fluent_type(type(target)):
            reg._cache[id(target)] = self

    def __eq__(self, other: Any) -> bool:
        target = object.__getattribute__(self, "_target")
        other_target = unwrap_target(other)
        return target is other_target or target == other_target

    def __hash__(self) -> int:
        return hash(object.__getattribute__(self, "_target"))

    def __dir__(self) -> list[str]:
        return dir(object.__getattribute__(self, "_target"))

    def __repr__(self) -> str:
        target = object.__getattribute__(self, "_target")
        name = getattr(target, "name", None)
        if isinstance(name, str):
            return f'{type(self).__name__}(name="{name}")'
        return f"{type(self).__name__}({target!r})"

    def __getattribute__(self, name: str) -> Any:
        if name in _INTERNAL_PROXY_ATTRS or (
            name.startswith("_") and hasattr(type(self), name)
        ):
            return object.__getattribute__(self, name)

        target = object.__getattribute__(self, "_target")
        history = object.__getattribute__(self, "_history")
        registry = object.__getattribute__(self, "_registry")
        attr = getattr(target, name)

        spec = resolve_history_spec(type(target))
        track = spec.get(name)
        if track is None and callable(attr) and not name.startswith("_"):
            track = spec.get("*")

        if not (callable(attr) and track is not None):
            return wrap_domain_result(attr, history, registry)

        chain_token = object.__getattribute__(self, "_chain_token")

        def tracked_call(*args: Any, **kwargs: Any) -> Any:
            call_args, call_kwargs = (
                unwrap_call_args(args, kwargs)
                if track.command is not None
                else (args, kwargs)
            )
            res = history.run(
                lambda: _invoke_method(
                    self, target, registry, name, attr, track, call_args, call_kwargs
                ),
                cmd_cls=track.command,
                spec_policy=track.policy,
                name=name,
                target=target,
                args=call_args,
                kwargs=call_kwargs,
                chain_token=chain_token,
            )
            return _wrap_return(res, self, target, history, registry)

        return tracked_call

    def __setattr__(self, name: str, value: Any) -> None:
        if name in _INTERNAL_PROXY_ATTRS:
            super().__setattr__(name, value)
            return

        target = object.__getattribute__(self, "_target")
        history = object.__getattribute__(self, "_history")
        clean_val = unwrap_target(value)

        if name.startswith("_"):
            setattr(target, name, clean_val)
            return

        track = resolve_history_spec(type(target)).get(name)
        if track is None:
            if is_readonly_property(type(target), name) or not (
                is_property_with_setter(type(target), name) or hasattr(target, name)
            ):
                setattr(target, name, clean_val)
                return
            cmd_cls: type[Command] = AttrCommand
            spec_policy = None
        else:
            cmd_cls = track.command or AttrCommand
            spec_policy = track.policy

        history.run(
            lambda: setattr(target, name, clean_val),
            cmd_cls=cmd_cls,
            spec_policy=spec_policy,
            name=name,
            target=target,
            args=(clean_val,),
        )

    def __getitem__(self, item: Any) -> Any:
        target = object.__getattribute__(self, "_target")
        history = object.__getattribute__(self, "_history")
        registry = object.__getattribute__(self, "_registry")
        return wrap_domain_result(target[unwrap_target(item)], history, registry)

    def __setitem__(self, item: Any, value: Any) -> None:
        target = object.__getattribute__(self, "_target")
        history = object.__getattribute__(self, "_history")
        clean_key = unwrap_target(item)
        clean_val = unwrap_target(value)
        track = resolve_history_spec(type(target)).get("__setitem__")
        if track is None:
            target[clean_key] = clean_val
            return
        history.run(
            lambda: target.__setitem__(clean_key, clean_val),
            cmd_cls=track.command,
            spec_policy=track.policy,
            name="__setitem__",
            target=target,
            args=(clean_key, clean_val),
        )

    def __delitem__(self, item: Any) -> None:
        target = object.__getattribute__(self, "_target")
        history = object.__getattribute__(self, "_history")
        track = resolve_history_spec(type(target)).get("__delitem__")
        if track is None:
            del target[item]
            return
        history.run(
            lambda: target.__delitem__(item),
            cmd_cls=track.command,
            spec_policy=track.policy,
            name="__delitem__",
            target=target,
            args=(item,),
        )


class CollectionProxy(HistoryProxy[TargetT]):
    """Proxy concreto para coleções ordenadas (Container, LayerStack, GroupLayer, NamedStack)."""

    def __len__(self) -> int:
        return len(object.__getattribute__(self, "_target"))

    def __iter__(self) -> Iterator[Any]:
        history = object.__getattribute__(self, "_history")
        registry = object.__getattribute__(self, "_registry")
        for item in object.__getattribute__(self, "_target"):
            yield wrap_domain_result(item, history, registry)

    def __reversed__(self) -> Iterator[Any]:
        history = object.__getattribute__(self, "_history")
        registry = object.__getattribute__(self, "_registry")
        for item in reversed(object.__getattribute__(self, "_target")):
            yield wrap_domain_result(item, history, registry)

    def __contains__(self, item: Any) -> bool:
        return unwrap_target(item) in object.__getattribute__(self, "_target")

    def __getitem__(self, item: Any) -> Any:
        history = object.__getattribute__(self, "_history")
        registry = object.__getattribute__(self, "_registry")
        raw_item = object.__getattribute__(self, "_target")[item]
        if isinstance(raw_item, list):
            return [wrap_domain_result(e, history, registry) for e in raw_item]
        return wrap_domain_result(raw_item, history, registry)
