from __future__ import annotations

from anicrop.canvas import Canvas
from anicrop.edit_layer import EditLayer
from anicrop.effect import Effect
from anicrop.gradient import Gradient
from anicrop.reactive.base import CollectionProxy, HistoryProxy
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
from anicrop.shape import EditShape

# Configura as 2 bases concretas e as classes raiz puramente escalares (sem history_spec)
ProxyRegistry.configure_bases(HistoryProxy, CollectionProxy)
ProxyRegistry.register_root_type(Canvas)
ProxyRegistry.register_root_type(Effect)
ProxyRegistry.register_root_type(EditLayer)
ProxyRegistry.register_root_type(EditShape)
ProxyRegistry.register_root_type(Gradient)

__all__ = [
    "CollectionProxy",
    "HistoryProxy",
    "ProxyRegistry",
    "get_registry_for_history",
    "is_fluent_type",
    "is_property_with_setter",
    "is_readonly_property",
    "resolve_history_spec",
    "unwrap_call_args",
    "unwrap_target",
    "wrap_domain_result",
]
