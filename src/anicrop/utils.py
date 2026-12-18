from __future__ import annotations

import threading
from collections.abc import Generator, Iterable
from contextlib import contextmanager

from anicrop.interfaces.container import AbstractContainer
from anicrop.interfaces.layer import AbstractBaseLayer

_FREEZE_LOCK = threading.Lock()


def walk_nodes(
    root: AbstractBaseLayer | AbstractContainer | Iterable[AbstractBaseLayer],
) -> Generator[AbstractBaseLayer, None, None]:
    """Gera uma travessia preguiçosa de todos os nós a partir de uma raiz ou coleção (DFS)."""
    if isinstance(root, AbstractBaseLayer):
        yield root

    if isinstance(root, (AbstractContainer, Iterable)) and not isinstance(
        root, (str, bytes)
    ):
        for child in root:
            yield from walk_nodes(child)


@contextmanager
def freeze_geometry(
    container: AbstractContainer | Iterable[AbstractBaseLayer],
) -> Generator[None, None, None]:
    """Congela temporariamente o cálculo de matrizes e regiões de forma reentrante e thread-safe."""
    strategies = [
        strategy
        for node in walk_nodes(container)
        for strategy in (node.base, node.frame)
    ]

    with _FREEZE_LOCK:
        for strategy in strategies:
            if strategy._freeze_depth == 0:
                strategy._cached_matrix = None
                strategy._cached_region = None
                strategy._cached_global_region = None
                strategy._resolve_matrix = strategy._lazy_matrix
                strategy._resolve_region = strategy._lazy_region
                strategy._resolve_global_region = strategy._lazy_global_region
            strategy._freeze_depth += 1

    try:
        yield
    finally:
        with _FREEZE_LOCK:
            for strategy in strategies:
                strategy._freeze_depth = max(0, strategy._freeze_depth - 1)
                if strategy._freeze_depth == 0:
                    strategy._cached_matrix = None
                    strategy._cached_region = None
                    strategy._cached_global_region = None
                    strategy._resolve_matrix = strategy._direct_matrix
                    strategy._resolve_region = strategy._direct_region
                    strategy._resolve_global_region = strategy._direct_global_region
