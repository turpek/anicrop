from __future__ import annotations

import logging
import weakref
from abc import ABC, ABCMeta
from typing import Any, Generic

import numpy as np

from anicrop.container import _NULL_CONTAINER
from anicrop.history import Track

logger = logging.getLogger(__name__)

_HISTORY_SPEC_CACHE: dict[type, dict[str, Track]] = {}
_IS_FLUENT_CACHE: dict[type, bool] = {}


def is_proxy(obj: Any) -> bool:
    """Retorna True somente se obj for uma instância real de HistoryProxy."""
    base = ProxyRegistry._BASE_PROXY_CLS
    return base is not None and isinstance(obj, base)


def unwrap_target(obj: Any) -> Any:
    """Extrai o objeto real de domínio se obj for um HistoryProxy."""
    if is_proxy(obj):
        return object.__getattribute__(obj, "_target")
    return obj


def _unwrap_arg(obj: Any) -> Any:
    raw = unwrap_target(obj)
    if isinstance(raw, list):
        return [unwrap_target(x) for x in raw]
    if isinstance(raw, tuple):
        return tuple(unwrap_target(x) for x in raw)
    return raw


def unwrap_call_args(args: tuple, kwargs: dict) -> tuple[tuple, dict]:
    """Desempacota proxies de argumentos posicionais, nomeados e coleções rasas."""
    return (
        tuple(_unwrap_arg(a) for a in args),
        {k: _unwrap_arg(v) for k, v in kwargs.items()},
    )


def is_property_with_setter(cls: type, name: str) -> bool:
    class_attr = getattr(cls, name, None)
    return isinstance(class_attr, property) and class_attr.fset is not None


def is_readonly_property(cls: type, name: str) -> bool:
    class_attr = getattr(cls, name, None)
    return isinstance(class_attr, property) and class_attr.fset is None


def resolve_history_spec(cls: type) -> dict[str, Track]:
    """Combina e cacheia o history_spec() percorrendo o MRO da classe."""
    cached = _HISTORY_SPEC_CACHE.get(cls)
    if cached is not None:
        return cached
    merged: dict[str, Track] = {}
    for base in reversed(cls.__mro__):
        if "history_spec" in base.__dict__:
            spec_fn = getattr(base, "history_spec", None)
            if callable(spec_fn):
                merged.update(spec_fn())
    _HISTORY_SPEC_CACHE[cls] = merged
    return merged


def is_fluent_type(cls: type) -> bool:
    """Retorna True se a classe declara algum membro com política fluente (ex: ChainPolicy)."""
    cached = _IS_FLUENT_CACHE.get(cls)
    if cached is not None:
        return cached
    spec = resolve_history_spec(cls)
    result = any(
        track.policy is not None and track.policy.is_fluent
        for track in spec.values()
    )
    _IS_FLUENT_CACHE[cls] = result
    return result


def _is_collection_type(cls: type) -> bool:
    return (
        hasattr(cls, "__iter__")
        and hasattr(cls, "__len__")
        and hasattr(cls, "__getitem__")
    )


def _register_virtual_abcs(domain_cls: type, proxy_cls: type) -> None:
    for base in domain_cls.__mro__:
        if isinstance(base, ABCMeta) and base is not ABC and base is not Generic:
            base.register(proxy_cls)


class ProxyRegistry:
    """Identity Map com geração dinâmica de proxies por MRO e registro ABC automático."""

    _DYNAMIC_PROXY_CACHE: dict[type, type] = {}
    _TRACKED_ROOT_TYPES: set[type] = set()
    _BASE_PROXY_CLS: type | None = None
    _COLLECTION_PROXY_CLS: type | None = None

    def __init__(self, history: Any):
        self._history = history
        self._cache: weakref.WeakValueDictionary[int, Any] = (
            weakref.WeakValueDictionary()
        )

    @classmethod
    def configure_bases(cls, base_proxy_cls: type, collection_proxy_cls: type) -> None:
        cls._BASE_PROXY_CLS = base_proxy_cls
        cls._COLLECTION_PROXY_CLS = collection_proxy_cls

    @classmethod
    def register_root_type(cls, domain_cls: type) -> None:
        """Marca uma classe raiz puramente escalar (sem history_spec) como rastreável."""
        cls._TRACKED_ROOT_TYPES.add(domain_cls)

    @classmethod
    def is_trackable_type(cls, domain_cls: type) -> bool:
        if domain_cls in cls._DYNAMIC_PROXY_CACHE:
            return True
        if resolve_history_spec(domain_cls):
            return True
        return any(issubclass(domain_cls, root) for root in cls._TRACKED_ROOT_TYPES)

    @classmethod
    def proxy_class_for(cls, domain_cls: type) -> type:
        """Gera e cacheia `Proxy{DomainCls}` herdando de CollectionProxy ou HistoryProxy."""
        cached = cls._DYNAMIC_PROXY_CACHE.get(domain_cls)
        if cached is not None:
            return cached

        assert cls._BASE_PROXY_CLS is not None and cls._COLLECTION_PROXY_CLS is not None
        base = (
            cls._COLLECTION_PROXY_CLS
            if _is_collection_type(domain_cls)
            else cls._BASE_PROXY_CLS
        )
        proxy_cls = type(f"Proxy{domain_cls.__name__}", (base,), {})
        _register_virtual_abcs(domain_cls, proxy_cls)
        cls._DYNAMIC_PROXY_CACHE[domain_cls] = proxy_cls
        return proxy_cls

    def get_or_create(self, target: Any) -> Any:
        """Retorna o proxy para `target` via Identity Map (ou o próprio `target` se não rastreável)."""
        if target is None or is_proxy(target) or target is _NULL_CONTAINER:
            return target

        target_cls = type(target)
        if not is_fluent_type(target_cls):
            cached = self._cache.get(id(target))
            if cached is not None:
                return cached

        if self.is_trackable_type(target_cls):
            proxy_cls = self.proxy_class_for(target_cls)
            return proxy_cls(target, self._history, registry=self)

        return target


def wrap_domain_result(result: Any, history: Any, registry: ProxyRegistry) -> Any:
    if result is None or isinstance(
        result, (int, float, str, bool, bytes, np.ndarray, tuple, list, set, dict)
    ):
        return result
    return registry.get_or_create(result)


def get_registry_for_history(history: Any) -> ProxyRegistry:
    reg = getattr(history, "_proxy_registry", None)
    if isinstance(reg, ProxyRegistry):
        return reg
    reg = ProxyRegistry(history)
    try:
        history._proxy_registry = reg
    except Exception as exc:
        logger.debug("Falha ao registrar _proxy_registry no history %s: %s", history, exc)
    return reg
