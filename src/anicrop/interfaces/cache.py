from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Protocol, Sequence, runtime_checkable

if TYPE_CHECKING:
    from anicrop.container import BaseLayer, Container
    from anicrop.enums import InterpMode
    from anicrop.frame import BaseFrame, SurfaceProtocol
    from anicrop.image import Image
    from anicrop.interfaces.layer import AbstractLeafLayer
    from anicrop.spatial import Region


@runtime_checkable
class FullBakeCachedLayer(Protocol):
    """Protocol for cached layer views supporting unclipped full-layer baking and slicing."""

    def render_full_bake(
        self,
        render_fn: Any,
        frame: BaseFrame,
        interp: InterpMode,
    ) -> Image | None:
        """Render the layer using a full-bounds bake and return the slice for frame.dst_region."""
        ...


@runtime_checkable
class Cacheable(Protocol):
    """Protocolo estrutural para elementos ou efeitos que expõem estado observável para cache."""

    def cache_state(self) -> dict[str, Any]:
        """Retorna um dicionário contendo os atributos que afetam o resultado visual.

        Valores compostos como matrizes devem ser convertidos para bytes ou tuplas
        para suportar comparação direta por igualdade.
        """
        ...


class AbstractLayerCache(ABC):
    """Classe base abstrata para gerenciadores de cache de renderização de camadas."""

    @abstractmethod
    def wrap(
        self,
        target: BaseLayer | Container | Sequence[BaseLayer],
        effective_region: Region | None = None,
        surface: SurfaceProtocol | None = None,
        interp: InterpMode | None = None,
        *,
        clip_canvas: bool = False,
    ) -> Any:
        """Retorna view/sequência cacheada na entrada da renderização sem mutar os nós originais."""
        pass

    @abstractmethod
    def is_dirty(
        self,
        layer: AbstractLeafLayer,
        surface: SurfaceProtocol | None = None,
        interp: InterpMode | None = None,
        *,
        clip_canvas: bool = False,
    ) -> bool:
        """Verifica se a camada precisa ser renderizada do zero."""
        pass

    @abstractmethod
    def register(self, item: AbstractLeafLayer | Container) -> None:
        """Registra a camada ou contêiner (recursivo) para gerenciamento de cache."""
        pass

    @abstractmethod
    def unregister(self, item: AbstractLeafLayer | Container) -> None:
        """Remove a camada ou contêiner do gerenciamento de cache."""
        pass
