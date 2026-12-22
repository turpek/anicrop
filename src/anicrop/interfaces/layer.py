from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import numpy as np

from anicrop.interfaces.layout import LayoutStrategy
from anicrop.spatial import Point, Region

if TYPE_CHECKING:
    from anicrop.container import NullContainer
    from anicrop.edit_layer import EditStack
    from anicrop.effect import EffectStack
    from anicrop.interfaces.container import AbstractContainer
    from anicrop.interfaces.content import ContentStrategy


class AbstractBaseLayer(ABC):
    """Classe base abstrata para todos os elementos gráficos da hierarquia."""

    parent: AbstractContainer | NullContainer
    _parent_inverse: np.ndarray
    control: Any
    opacity: float
    visible: bool
    blend_mode: Any
    name: str

    @property
    @abstractmethod
    def matrix(self) -> np.ndarray:
        """Matriz de transformação ativa do nó."""
        pass

    @property
    @abstractmethod
    def region(self) -> Region:
        """Região delimitadora local."""
        pass

    @property
    @abstractmethod
    def global_region(self) -> Region:
        """Região delimitadora projetada no espaço global."""
        pass

    @property
    @abstractmethod
    def transform(self) -> Any:
        """Compositor de transformações geométricas da camada."""
        pass

    @property
    @abstractmethod
    def layout(self) -> LayoutStrategy:
        """Estratégia de layout vinculada à moldura da camada."""
        pass

    @property
    @abstractmethod
    def content(self) -> ContentStrategy:
        """Gerenciador de manipulação, transformação e ajuste de pixels/conteúdo."""
        pass

    @property
    @abstractmethod
    def base(self) -> Any:
        """Estratégia geométrica estrutural da base."""
        pass

    @property
    @abstractmethod
    def frame(self) -> Any:
        """Estratégia geométrica ativa da moldura."""
        pass

    @property
    @abstractmethod
    def mask(self) -> Any:
        """Máscara ativa da camada."""
        pass

    @property
    @abstractmethod
    def is_renderable(self) -> bool:
        """Indica se o nó (camada ou grupo) deve ser processado no pipeline de renderização."""
        pass

    @property
    @abstractmethod
    def effects(self) -> EffectStack:
        """Fila de efeitos de pós-processamento da camada."""
        pass

    @abstractmethod
    def set_mask(self, *args: Any, **kwargs: Any) -> Any:
        """Cria e vincula uma máscara à camada."""
        pass

    @abstractmethod
    def remove_mask(self) -> None:
        """Remove a máscara ativa da camada."""
        pass


class AbstractLeafLayer(AbstractBaseLayer):
    """Classe base abstrata para camadas folha renderizáveis via pilha de edições."""

    @property
    @abstractmethod
    def edits(self) -> EditStack:
        """Coleção de edições e patches locais da camada."""
        pass

    @property
    @abstractmethod
    def format(self) -> Any:
        """Formato de cor da camada."""
        pass

    @format.setter
    @abstractmethod
    def format(self, value: Any) -> None:
        """Define o formato de cor da camada."""
        pass

    @abstractmethod
    def background(
        self,
        size: tuple[int, int] | tuple[float, float] | Point,
        format: Any,
        dtype: Any = np.uint8,
    ) -> Any:
        """Retorna o buffer base para a composição dos edits da camada."""
        pass


class AbstractLayer(AbstractLeafLayer):
    """Classe base abstrata para camadas raster com pixels e múltiplas edições locais."""

    @abstractmethod
    def add_edit(self, *args: Any, **kwargs: Any) -> Any:
        """Adiciona um patch/edição à camada."""
        pass


class AbstractTextLayer(AbstractLeafLayer):
    """Classe base abstrata para camadas de texto vetorial/paramétrico."""

    @property
    @abstractmethod
    def edit_text(self) -> Any:
        """Objeto editável de conteúdo e estilo tipográfico."""
        pass

    @property
    @abstractmethod
    def is_auto_size(self) -> bool:
        """Indica se a moldura acompanha automaticamente as dimensões naturais do texto."""
        pass

    @abstractmethod
    def local_content_region(self) -> Region | None:
        """Retorna a região local ocupada pelo texto medido."""
        pass

    @abstractmethod
    def rasterize(self, scale: float = 1.0, dtype: Any = None) -> Any:
        """Converte a camada de texto em uma Layer raster independente."""
        pass


class AbstractShapeLayer(AbstractLeafLayer):
    """Classe base abstrata para camadas de forma vetorial."""

    @property
    @abstractmethod
    def edit_shape(self) -> Any:
        """Objeto vetorial editável de forma geométrica."""
        pass

    @property
    @abstractmethod
    def is_auto_size(self) -> bool:
        """Indica se a moldura acompanha automaticamente as dimensões naturais da forma."""
        pass

    @abstractmethod
    def local_content_region(self) -> Region | None:
        """Retorna os limites locais do conteúdo vetorial da forma."""
        pass

    @abstractmethod
    def rasterize(self, scale: float = 1.0, dtype: Any = None) -> Any:
        """Converte a camada de forma em uma Layer raster independente."""
        pass
