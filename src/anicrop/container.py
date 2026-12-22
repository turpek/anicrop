from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Optional, Protocol, runtime_checkable

import numpy as np

from anicrop.command import (
    ContainerOrderCommand,
    FieldSnapshotCommand,
    GeometryCommand,
    ReparentCommand,
)
from anicrop.content import GroupContentStrategy
from anicrop.effect import EffectStack
from anicrop.enums import BlendMode, ImageFormat
from anicrop.geometry import GeometryController, GeometryStrategy, GroupGeometry
from anicrop.history import AtomicPolicy, ForbiddenPolicy, Track
from anicrop.interfaces.container import AbstractContainer, AbstractGroupLayer
from anicrop.interfaces.layer import AbstractBaseLayer
from anicrop.layout import GroupLayoutStrategy
from anicrop.mask import Mask
from anicrop.spatial import Region
from anicrop.transform import (
    Composer,
    ComposerRel,
    Transform,
    mat_global,
    mat_inverse,
    mat_position,
)
from anicrop.utils import freeze_geometry, walk_nodes

if TYPE_CHECKING:
    from anicrop.canvas import Canvas
    from anicrop.image import Image
    from anicrop.layer import Layer


_IDENTITY_3X3 = np.identity(3, dtype=np.float64)


def _is_identity_matrix(matrix: np.ndarray) -> bool:
    """Returns True when a 3x3 matrix is numerically equal to the identity."""
    return bool(np.allclose(matrix, _IDENTITY_3X3, atol=1e-12))


@runtime_checkable
class NodeContainerProtocol(Protocol):
    """Protocolo formal para qualquer elemento da árvore espacial/hierárquica."""

    parent: Container
    _parent_inverse: np.ndarray


class NullContainer:
    def __init__(self) -> None:
        self.parent: AbstractContainer | NullContainer = self
        self._parent_inverse: np.ndarray = np.identity(3, dtype=np.float64)
        self.__matrix = np.identity(3, dtype=np.float64)
        self._inner_children: list[BaseLayer] = []

    @property
    def _children(self) -> list:
        return []

    @_children.setter
    def _children(self, value: list) -> None:
        pass

    @property
    def matrix(self) -> np.ndarray:
        return self.__matrix

    def remove(self, item: BaseLayer, keep_global: bool = True) -> None:
        pass


_NULL_CONTAINER = NullContainer()


class Container(NullContainer, AbstractContainer):
    @classmethod
    def history_spec(cls) -> dict[str, Track]:
        spec: dict[str, Track] = {
            name: Track(ReparentCommand)
            for name in (
                "append",
                "insert",
                "remove",
                "move",
                "pop",
                "move_relative",
                "move_to_front",
                "move_to_back",
                "swap",
                "__delitem__",
            )
        }
        spec["reverse"] = Track(ContainerOrderCommand)
        spec["clear"] = Track(policy=AtomicPolicy())
        spec["parent"] = Track(
            policy=ForbiddenPolicy(
                "Direct assignment to 'parent' is not supported. "
                "Use container methods like 'parent.append(child)' or 'parent.remove(child)' instead."
            ),
        )
        return spec

    def __init__(self):
        super().__init__()
        self.parent = _NULL_CONTAINER
        self._parent_inverse = np.identity(3, dtype=np.float64)

    @property
    def _children(self) -> list:
        return self._inner_children

    @_children.setter
    def _children(self, value: list) -> None:
        self._inner_children = value

    def __len__(self) -> int:
        return len(self._children)

    def __iter__(self):
        return iter(self._children)

    def __reversed__(self):
        return reversed(self._children)

    def __getitem__(self, index: int) -> BaseLayer:
        return self._children[index]

    def __delitem__(self, index: int) -> None:
        self.pop(index)

    def clear(self, keep_global: bool = True) -> None:
        while self._children:
            self.remove(self._children[-1], keep_global=keep_global)

    def pop(self, index: int = -1, keep_global: bool = True) -> BaseLayer:
        item = self._children[index]
        self.remove(item, keep_global=keep_global)
        return item

    def close(self) -> None:
        """Fecha e libera os buffers de imagem de todos os elementos filhos."""
        for item in self._children:
            if hasattr(item, "close"):
                item.close()

    def _check_and_remove_item(
        self, item: BaseLayer, keep_global: bool = True
    ) -> None:
        if isinstance(item, LayerStack):
            raise TypeError(
                "A LayerStack is a Root object and cannot be added as a child."
            )
        if self is item:
            raise ValueError(f"Cannot add a {self.__class__.__name__} to itself")
        elif item in self._children:
            raise ValueError(f"Item {item} is already in this {self.__class__.__name__}")
        elif self.parent is item:
            raise ValueError("Cannot add an ancestor container to a child container")

        if keep_global:
            item.parent.remove(item)
            item._parent_inverse = mat_inverse(self.matrix)
        else:
            item.parent.remove(item, keep_global=False)
            item._parent_inverse = np.identity(3, dtype=np.float64)

    def append(self, item: BaseLayer, keep_global: bool = True) -> None:
        self._check_and_remove_item(item, keep_global=keep_global)
        self._children.append(item)
        item.parent = self

    def insert(
        self, index: int, item: BaseLayer, keep_global: bool = True
    ) -> None:
        self._check_and_remove_item(item, keep_global=keep_global)
        self._children.insert(index, item)
        item.parent = self

    def remove(self, item: BaseLayer, keep_global: bool = True) -> None:
        if item not in self._children:
            raise ValueError(f"Item {item} is not in this {self.__class__.__name__}")
        old_parent_mat = self.matrix
        old_parent_inv = item._parent_inverse
        self._children.remove(item)
        item.parent = _NULL_CONTAINER
        item._parent_inverse = mat_inverse(item.parent.matrix)
        if (
            keep_global
            and isinstance(item, BaseLayer)
            and isinstance(old_parent_inv, np.ndarray)
        ):
            delta = old_parent_mat @ old_parent_inv
            if not _is_identity_matrix(delta):
                item._absorb_parent_delta(delta)

    def move(self, item: BaseLayer, new_index: int) -> None:
        if item not in self._children:
            raise ValueError(f"Item {item} is not in this {self.__class__.__name__}")
        old_index = self._children.index(item)
        if old_index == new_index:
            return
        self._children.pop(old_index)
        self._children.insert(new_index, item)

    def move_relative(self, item: BaseLayer, steps: int) -> None:
        """Move an item by a relative number of steps towards top (positive) or bottom (negative)."""
        if item not in self._children:
            raise ValueError(f"Item {item} is not in this {self.__class__.__name__}")
        if steps == 0:
            return
        old_index = self._children.index(item)
        new_index = max(0, min(len(self._children) - 1, old_index + steps))
        self.move(item, new_index)

    def move_to_front(self, item: BaseLayer) -> None:
        """Move an item to the very top (highest index) of the container."""
        if item not in self._children:
            raise ValueError(f"Item {item} is not in this {self.__class__.__name__}")
        self.move(item, len(self._children) - 1)

    def move_to_back(self, item: BaseLayer) -> None:
        """Move an item to the very bottom (index 0) of the container."""
        if item not in self._children:
            raise ValueError(f"Item {item} is not in this {self.__class__.__name__}")
        self.move(item, 0)

    def swap(self, item_a: BaseLayer, item_b: BaseLayer) -> None:
        """Swap the positions of two items in the container."""
        if item_a not in self._children:
            raise ValueError(f"Item {item_a} is not in this {self.__class__.__name__}")
        if item_b not in self._children:
            raise ValueError(f"Item {item_b} is not in this {self.__class__.__name__}")
        idx_a = self._children.index(item_a)
        idx_b = self._children.index(item_b)
        if idx_a != idx_b:
            self._children[idx_a], self._children[idx_b] = (
                self._children[idx_b],
                self._children[idx_a],
            )

    def reverse(self, recursive: bool = False) -> None:
        """Reverse the order of children in this container in place."""
        self._children.reverse()
        if recursive:
            for child in self._children:
                if isinstance(child, Container):
                    child.reverse(recursive=True)

    @property
    def matrix(self) -> np.ndarray:
        return np.identity(3, dtype=np.float64)


class BaseLayer(AbstractBaseLayer):
    visible: bool = True

    @classmethod
    def history_spec(cls) -> dict[str, Track]:
        mask_cmd = FieldSnapshotCommand.for_fields("_mask")
        transform_cmd = FieldSnapshotCommand.for_fields("_transform")
        return {
            "frame": Track(GeometryCommand),
            "set_mask": Track(mask_cmd),
            "remove_mask": Track(mask_cmd),
            "clear_mask": Track(mask_cmd),
            "transform_clear": Track(transform_cmd),
            "set_transform": Track(transform_cmd),
            "parent": Track(
                policy=ForbiddenPolicy(
                    "Direct assignment to 'parent' is not supported. "
                    "Use container methods like 'parent.append(child)' or 'parent.remove(child)' instead."
                ),
            ),
        }

    def __init__(
        self,
        parent: NullContainer | Container | AbstractContainer | Any,
        geometry_cls: Callable[[Any, Region], GeometryStrategy],
        region: Region,
        opacity: float = 1.0,
        blend_mode: BlendMode = BlendMode.NORMAL,
        name: str = "BaseLayer",
        format: ImageFormat = ImageFormat.RGBA,
    ):
        self.parent = parent
        self._transform: Composer = ComposerRel(region.size)
        self._parent_inverse = mat_inverse(parent.matrix)

        self.opacity = opacity
        self.visible = True
        self.blend_mode = blend_mode
        self.name = name
        self._format = format
        self._effects: EffectStack = EffectStack()
        self._mask: Mask | None = None

        base = geometry_cls(self, region)
        frame = geometry_cls(self, region)
        self.control = GeometryController(base, frame)

    @property
    def format(self) -> ImageFormat:
        """Formato de cor da camada."""
        return self._format

    @format.setter
    def format(self, value: ImageFormat) -> None:
        if not isinstance(value, ImageFormat):
            raise TypeError(f"Expected ImageFormat, got {type(value).__name__}")
        self._format = value

    @property
    def effects(self) -> EffectStack:
        """Pilha de efeitos de pós-processamento aplicados sobre a camada."""
        return self._effects

    @property
    def mask(self) -> Mask | None:
        """Retorna a máscara da camada ou None se não houver."""
        return self._mask

    def set_mask(
        self,
        image: Image,
        region: Region,
        invert: bool = False,
        visible: bool = True,
        name: str = "Mask",
    ) -> Mask:
        """Cria e atribui a máscara da camada, vinculando a matriz inversa."""
        matrix = mat_inverse(mat_global(self))
        self._mask = Mask(
            image, region, matrix, invert=invert, visible=visible, name=name
        )
        return self._mask

    def remove_mask(self) -> None:
        """Remove a máscara da camada."""
        self._mask = None

    def clear_mask(self) -> None:
        """Alias para remove_mask."""
        self.remove_mask()

    @property
    def is_renderable(self) -> bool:
        """Indica se a camada deve ser processada no pipeline de renderização."""
        if not (self.visible and self.opacity > 0.0):
            return False
        if self._mask is not None and self._mask.visible and not self._mask.invert:
            m_global = mat_global(self)
            if not self.global_region.overlaps(self._mask.projected_region(m_global)):
                return False
        return True

    @property
    def region(self) -> Region:
        return self.control.frame.region

    @property
    def global_region(self) -> Region:
        return self.control.frame.global_region

    @property
    def matrix(self) -> np.ndarray:
        return self.control.content_matrix

    @property
    def content_matrix(self) -> np.ndarray:
        return self.control.content_matrix

    @property
    def frame_matrix(self) -> np.ndarray:
        return self.control.frame_matrix

    @property
    def base(self) -> GeometryStrategy:
        return self.control.base

    @property
    def frame(self) -> GeometryStrategy:
        return self.control.frame

    @frame.setter
    def frame(self, strategy: GeometryStrategy) -> None:
        self.control.set_strategy(strategy)

    @property
    def transform(self) -> Composer:
        self._transform.sync_region(self.region)
        return self._transform

    def transform_clear(self) -> None:
        self._transform = ComposerRel(self.region.size)

    def set_transform(
        self,
        transform: Transform,
        reference: Optional[Canvas | Layer] = None,
    ) -> None:
        self._transform = transform.create_composer(self.region.size)
        ref_size = reference.region.size if reference is not None else self.region.size
        self._transform.add_transform(transform, reference_size=ref_size)

    def _absorb_parent_delta(self, delta: np.ndarray) -> None:
        """Absorbs a parent-space matrix delta into local transform to preserve global matrix."""
        if _is_identity_matrix(delta):
            return
        pos = mat_position(self.region)
        local_delta = mat_inverse(pos) @ delta @ pos
        self._transform.sync_region(self.region)
        self._transform.pre_multiply(local_delta)


class LayerStack(Container):
    _IS_ROOT_CONTAINER = True


class GroupLayer(Container, BaseLayer, AbstractGroupLayer):
    def __init__(
        self,
        opacity: float = 1.0,
        blend_mode: BlendMode = BlendMode.NORMAL,
        name: str = "GroupLayer",
        format: ImageFormat = ImageFormat.RGBA,
    ):
        region = Region.from_size(1, 1)
        Container.__init__(self)
        BaseLayer.__init__(
            self,
            self.parent,
            GroupGeometry,
            region,
            opacity,
            blend_mode,
            name,
            format=format,
        )
        self._layout = GroupLayoutStrategy(self)
        self._content = GroupContentStrategy(self)

    def __repr__(self):
        return f'GroupLayer(name="{self.name}")'

    def _check_ancestor(self, item: BaseLayer):
        # Verifica ciclos (evita adicionar um pai/avô como filho)
        curr = self.parent
        while curr is not _NULL_CONTAINER:
            if curr == item:
                raise ValueError("Cannot add an ancestor container to a child container")
            curr = curr.parent

    def append(self, item: BaseLayer, keep_global: bool = True) -> None:
        self._check_ancestor(item)
        super().append(item, keep_global=keep_global)

    def insert(
        self, index: int, item: BaseLayer, keep_global: bool = True
    ) -> None:
        self._check_ancestor(item)
        super().insert(index, item, keep_global=keep_global)

    def _absorb_parent_delta(self, delta: np.ndarray) -> None:
        """Absorbs a parent-space matrix delta directly into the group's transform."""
        if _is_identity_matrix(delta):
            return
        self._transform.sync_region(self.region)
        self._transform.pre_multiply(delta)

    @property
    def matrix(self) -> np.ndarray:
        return self.control.base.matrix

    @property
    def layout(self) -> GroupLayoutStrategy:
        """Estratégia de layout da moldura do grupo."""
        return self._layout

    @property
    def content(self) -> GroupContentStrategy:
        """Estratégia de manipulação de conteúdo do grupo."""
        return self._content

    def close(self) -> None:
        """Fecha e libera os buffers de imagem de todos os filhos e máscara do grupo."""
        super().close()
        if self._mask is not None:
            self._mask.image.close()


__all__ = [
    "AbstractContainer",
    "AbstractGroupLayer",
    "BaseLayer",
    "Container",
    "GroupLayer",
    "LayerStack",
    "NodeContainerProtocol",
    "NullContainer",
    "freeze_geometry",
    "walk_nodes",
]
