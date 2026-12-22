from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator, TypeVar, overload

from anicrop.canvas import Canvas
from anicrop.composition import Combine
from anicrop.container import (
    _NULL_CONTAINER,
    BaseLayer,
    Container,
    GroupLayer,
    LayerStack,
)
from anicrop.content import Content
from anicrop.enums import BlendMode, ImageFormat, InterpMode, PaintTarget, TextAlign
from anicrop.history import GlobalHistory
from anicrop.image import Image
from anicrop.interfaces.io import AbstractImageIO, SaveOptions
from anicrop.interfaces.text import AbstractTextRenderer
from anicrop.layer import Layer
from anicrop.layout import Layout
from anicrop.paint import PaintSession
from anicrop.reactive import HistoryProxy, get_registry_for_history
from anicrop.render import CanvasRender, ViewportRender
from anicrop.shape import EditShape
from anicrop.shape_layer import ShapeLayer
from anicrop.spatial import Region
from anicrop.text import EditText
from anicrop.text_layer import TextLayer
from anicrop.text_path import TextPath
from anicrop.viewport import Viewport

if TYPE_CHECKING:
    from anicrop.brush import Brush
    from anicrop.interfaces.cache import AbstractLayerCache
    from anicrop.selection import Selection

LayerT = TypeVar("LayerT", bound=BaseLayer)


class DocumentPolicy(ABC):
    @abstractmethod
    def setup(self) -> tuple[GlobalHistory | None, LayerStack]:
        pass

    @abstractmethod
    def process_layer(self, layer: LayerT, history: GlobalHistory | None) -> LayerT:
        pass

    @abstractmethod
    def process_canvas(self, canvas: Canvas, history: GlobalHistory | None) -> Canvas:
        pass

    @abstractmethod
    def process_combine(self, combine: Combine, history: GlobalHistory | None) -> Combine:
        pass


class ReactiveDocumentPolicy(DocumentPolicy):
    """Política com Histórico e Proxies ativados."""

    def setup(self) -> tuple[GlobalHistory, LayerStack]:
        history = GlobalHistory()
        stack = get_registry_for_history(history).get_or_create(LayerStack())
        return history, stack  # type: ignore[return-value]

    def process_layer(self, layer: LayerT, history: GlobalHistory | None) -> LayerT:
        if isinstance(layer, HistoryProxy):
            return layer
        registry = get_registry_for_history(history)
        return registry.get_or_create(layer)  # type: ignore[return-value]

    def process_canvas(self, canvas: Canvas, history: GlobalHistory | None) -> Canvas:
        if isinstance(canvas, HistoryProxy):
            return canvas
        registry = get_registry_for_history(history)
        return registry.get_or_create(canvas)  # type: ignore[return-value]

    def process_combine(self, combine: Combine, history: GlobalHistory | None) -> Combine:
        if isinstance(combine, HistoryProxy):
            return combine
        registry = get_registry_for_history(history)
        return registry.get_or_create(combine)  # type: ignore[return-value]


class DirectDocumentPolicy(DocumentPolicy):
    """Política de alta performance sem Histórico e sem Proxies (modo direto)."""

    def setup(self) -> tuple[None, LayerStack]:
        return None, LayerStack()

    def process_layer(self, layer: LayerT, history: GlobalHistory | None) -> LayerT:
        return getattr(layer, "_target", layer)

    def process_canvas(self, canvas: Canvas, history: GlobalHistory | None) -> Canvas:
        return getattr(canvas, "_target", canvas)

    def process_combine(self, combine: Combine, history: GlobalHistory | None) -> Combine:
        return getattr(combine, "_target", combine)


class Document:
    """
    Facade principal da biblioteca anicrop.
    Gerencia o Canvas, a Pilha de Camadas (LayerStack), o Histórico Global e Pipelines de Renderização.
    """

    _POLICIES: dict[bool, DocumentPolicy] = {
        True: ReactiveDocumentPolicy(),
        False: DirectDocumentPolicy(),
    }

    def __init__(
        self,
        name: str,
        width: float,
        height: float,
        history: bool = False,
        bg_color: tuple[int, ...] | None = None,
    ):
        """
        Inicializa um novo Documento 2D.

        Args:
            name: Nome identificador do documento.
            width: Largura do canvas em pixels.
            height: Altura do canvas em pixels.
            history: Habilita o rastreamento de histórico (Undo/Redo) via proxies reativos.
                Padrão: False.
            bg_color: Cor de fundo opcional do canvas.
        """
        self.name = name
        self.history_enabled = history

        self._policy = self._POLICIES[history]
        self.history, self.stack = self._policy.setup()
        self.canvas = Canvas.from_size(width, height, bg_color=bg_color)

        self._viewport_render = ViewportRender()
        self._canvas_render = CanvasRender()
        self._layout = Layout()
        self._content = Content()
        self._combine = Combine(self)

    @classmethod
    def open(
        cls,
        path: str | Path,
        name: str,
        opacity: float = 1.0,
        blend_mode: BlendMode = BlendMode.NORMAL,
        history: bool = False,
        format: ImageFormat = ImageFormat.RGBA,
        bg_color: tuple[int, ...] | None = None,
        backend: AbstractImageIO | str | None = None,
    ) -> Document:
        """
        Abre uma imagem do disco e cria um Documento baseado no seu tamanho,
        inserindo a imagem como primeira camada.

        Args:
            path: Caminho do arquivo de imagem.
            name: Nome da camada e do documento.
            opacity: Opacidade inicial da camada (0.0 a 1.0).
            blend_mode: Modo de mesclagem da camada.
            history: Habilita o histórico experimental (padrão: False).
            format: Formato de cor da imagem.
            bg_color: Cor de fundo opcional do canvas.
            backend: Backend de I/O a ser utilizado.
        """
        img = Image.open(str(path), format, backend=backend)
        layer = Layer(img, opacity=opacity, blend_mode=blend_mode, name=name)
        w, h = layer.region.size

        doc = cls(name=name, width=w, height=h, history=history, bg_color=bg_color)
        doc.add(layer)
        return doc

    @property
    def canvas(self) -> Canvas:
        """Instância do Canvas (moldura de composição) configurado no documento."""
        return self._canvas

    @canvas.setter
    def canvas(self, value: Canvas) -> None:
        self._canvas = self._policy.process_canvas(value, self.history)

    @property
    def layout(self) -> Layout:
        """Instância do motor de Layout para operações espaciais no documento."""
        return self._layout

    @property
    def content(self) -> Content:
        """Instância do motor de manipulação de conteúdo/pixels do documento."""
        return self._content

    @property
    def combine(self) -> Combine:
        """Instância do serviço de combinação/fusão de camadas no documento."""
        return self._policy.process_combine(self._combine, self.history)

    @property
    def canvas_render(self) -> CanvasRender:
        """Instância do renderizador de cena CanvasRender configurado no documento."""
        return self._canvas_render

    @property
    def viewport_render(self) -> ViewportRender:
        """Instância do renderizador de viewport ViewportRender configurado no documento."""
        return self._viewport_render

    def _validate_unique_name(self, name: str) -> None:
        """Verifica se já existe alguma camada ou grupo com este nome no documento."""
        if self._find_in_container(self.stack, name, recursive=True) is not None:
            raise ValueError(f"A layer named '{name}' already exists in the document.")

    def _find_in_container(
        self, container: Container, name: str, recursive: bool = True
    ) -> BaseLayer | None:
        """Busca interna auxiliar por nome na hierarquia de um container."""
        for child in container:
            if child.name == name:
                return child
            if recursive and isinstance(child, (GroupLayer, Container)):
                found = self._find_in_container(child, name, recursive=True)
                if found is not None:
                    return found
        return None

    def add(self, layer: LayerT) -> LayerT:
        """
        Adiciona um Layer ou GroupLayer na pilha do documento.
        Garante a unicidade do nome da camada no documento.
        """
        self._validate_unique_name(layer.name)
        processed_layer = self._policy.process_layer(layer, self.history)
        self.stack.append(processed_layer)
        return processed_layer

    def add_group(self, name: str) -> GroupLayer:
        """
        Cria e adiciona um novo Grupo (GroupLayer) na pilha do Documento com nome obrigatório.
        """
        self._validate_unique_name(name)
        group = GroupLayer(name=name)
        return self.add(group)  # type: ignore[return-value]

    def add_shape(
        self,
        shape: EditShape,
        *,
        name: str = "ShapeLayer",
        region: Region | None = None,
        opacity: float = 1.0,
        blend_mode: BlendMode = BlendMode.NORMAL,
        format: ImageFormat = ImageFormat.RGBA,
    ) -> ShapeLayer:
        """Cria e adiciona uma nova camada vetorial (ShapeLayer) na pilha do Documento."""
        self._validate_unique_name(name)
        layer = ShapeLayer(
            shape,
            region=region,
            opacity=opacity,
            blend_mode=blend_mode,
            name=name,
            format=format,
        )
        return self.add(layer)

    def add_text(
        self,
        text: str | EditText,
        *,
        name: str = "TextLayer",
        font: str = "sans",
        font_file: str | Path | None = None,
        font_size: float = 24.0,
        color: tuple[int, int, int] | tuple[int, int, int, int] = (255, 255, 255, 255),
        bold: bool = False,
        italic: bool = False,
        underline: bool = False,
        strikethrough: bool = False,
        align: TextAlign = TextAlign.LEFT,
        line_spacing: float = 0.0,
        letter_spacing: float = 0.0,
        path: TextPath | None = None,
        region: Region | None = None,
        size: tuple[float, float] | None = None,
        opacity: float = 1.0,
        blend_mode: BlendMode = BlendMode.NORMAL,
        format: ImageFormat = ImageFormat.RGBA,
        renderer: str | AbstractTextRenderer | None = None,
    ) -> TextLayer:
        """Cria e adiciona uma nova camada de texto (TextLayer) na pilha do Documento."""
        self._validate_unique_name(name)
        if isinstance(text, EditText):
            layer = TextLayer(
                text,
                region=region,
                size=size,
                opacity=opacity,
                blend_mode=blend_mode,
                name=name,
                format=format,
                renderer=renderer,
            )
        else:
            layer = TextLayer(
                text,
                font=font,
                font_file=font_file,
                font_size=font_size,
                color=color,
                bold=bold,
                italic=italic,
                underline=underline,
                strikethrough=strikethrough,
                align=align,
                line_spacing=line_spacing,
                letter_spacing=letter_spacing,
                path=path,
                region=region,
                size=size,
                opacity=opacity,
                blend_mode=blend_mode,
                name=name,
                format=format,
                renderer=renderer,
            )
        return self.add(layer)  # type: ignore[return-value]

    def load_layer(
        self,
        path: str | Path,
        name: str,
        opacity: float = 1.0,
        blend_mode: BlendMode = BlendMode.NORMAL,
        format: ImageFormat = ImageFormat.RGBA,
        backend: AbstractImageIO | str | None = None,
    ) -> Layer:
        """
        Carrega uma imagem do disco e adiciona como camada na pilha do documento com nome obrigatório.
        """
        img = Image.open(str(path), format, backend=backend)
        layer = Layer(img, opacity=opacity, blend_mode=blend_mode, name=name)
        return self.add(layer)  # type: ignore[return-value]

    def find(self, name: str, recursive: bool = True) -> BaseLayer | None:
        """
        Busca uma camada pelo nome no documento. Retorna None se não encontrar.
        """
        return self._find_in_container(self.stack, name, recursive=recursive)

    def __len__(self) -> int:
        """Retorna a quantidade de camadas na raiz da pilha."""
        return len(self.stack)

    def __iter__(self) -> Iterator[BaseLayer]:
        """Itera pelas camadas raiz da pilha."""
        return iter(self.stack)

    @overload
    def __getitem__(self, key: int | str) -> BaseLayer:
        pass

    @overload
    def __getitem__(self, key: slice) -> list[BaseLayer]:
        pass

    def __getitem__(self, key: int | slice | str) -> BaseLayer | list[BaseLayer]:
        """
        Acesso polimórfico a camadas por índice inteiro, slice ou nome (string).
        """
        if isinstance(key, int):
            return self.stack[key]
        if isinstance(key, slice):
            return list(self.stack)[key]
        if isinstance(key, str):
            layer = self.find(key, recursive=True)
            if layer is None:
                raise KeyError(f"Layer named '{key}' not found in document.")
            return layer
        raise TypeError(
            f"Invalid key type {type(key).__name__}. Expected int, slice, or str."
        )

    def __contains__(self, item: BaseLayer | str) -> bool:
        """
        Verifica se uma camada (objeto ou nome) está presente no documento.
        """
        if isinstance(item, str):
            return self.find(item, recursive=True) is not None
        return item in self.stack or getattr(item, "_target", item) in self.stack

    def __delitem__(self, key: int | str) -> None:
        """
        Remove uma camada por índice ou nome.
        """
        if isinstance(key, int):
            self.stack.pop(key)
        elif isinstance(key, str):
            self.remove(key)
        else:
            raise TypeError(
                f"Invalid key type {type(key).__name__}. Expected int or str."
            )

    def remove(
        self, layer_or_name: BaseLayer | str, keep_global: bool = True
    ) -> None:
        """
        Remove uma camada da pilha (aceita a instância da camada ou seu nome).
        """
        if isinstance(layer_or_name, str):
            found = self.find(layer_or_name, recursive=True)
            if found is None:
                raise KeyError(f"Layer named '{layer_or_name}' not found in document.")
            layer = found
        else:
            layer = layer_or_name

        if layer in self.stack:
            self.stack.remove(layer, keep_global=keep_global)
            return

        if layer.parent is not _NULL_CONTAINER:
            layer.parent.remove(layer, keep_global=keep_global)
        else:
            raise ValueError(f"Layer {layer} not found in document hierarchy.")

    def render(
        self,
        format: ImageFormat = ImageFormat.RGBA,
        interp: InterpMode = InterpMode.LANCZOS,
        cache: AbstractLayerCache | None = None,
        *,
        dst: Image | None = None,
        clear: bool = True,
    ) -> Image:
        """
        Renderiza a composição final no formato especificado e retorna o objeto Image.
        """
        return self._canvas_render.render_scene(
            self.stack,
            self.canvas,
            format=format,
            interp=interp,
            cache=cache,
            dst=dst,
            clear=clear,
        )

    def preview(
        self,
        viewport: Viewport,
        format: ImageFormat = ImageFormat.RGBA,
        interp: InterpMode = InterpMode.LANCZOS,
        cache: AbstractLayerCache | None = None,
        *,
        dst: Image | None = None,
        clear: bool = True,
    ) -> Image:
        """
        Gera o Preview para renderizar na interface de usuário via Viewport e retorna um objeto Image.
        """
        viewport.set_canvas(self.canvas)
        return self._viewport_render.render_scene(
            self.stack,
            viewport,
            format=format,
            interp=interp,
            cache=cache,
            dst=dst,
            clear=clear,
        )

    def paint(
        self,
        layer_or_name: BaseLayer | str,
        brush: Brush,
        *,
        selection: Selection | None = None,
        viewport: Viewport | None = None,
        target: PaintTarget = PaintTarget.LAYER,
        blend_mode: BlendMode = BlendMode.NORMAL,
        clip_to_layer: bool = True,
        name: str = "Brush Stroke",
        seed: int | None = None,
    ) -> PaintSession:
        """Inicia uma sessão interativa PaintSession vinculada ao Canvas e histórico do documento."""
        layer = (
            self[layer_or_name]
            if isinstance(layer_or_name, str)
            else layer_or_name
        )
        if viewport is not None:
            viewport.set_canvas(self.canvas)
        return PaintSession(
            layer,
            brush,
            canvas=self.canvas,
            viewport=viewport,
            selection=selection,
            target=target,
            blend_mode=blend_mode,
            clip_to_layer=clip_to_layer,
            name=name,
            seed=seed,
        )

    def export(
        self,
        path: str | Path,
        format: ImageFormat = ImageFormat.RGBA,
        interp: InterpMode = InterpMode.LANCZOS,
        options: SaveOptions | None = None,
        backend: AbstractImageIO | str | None = None,
        cache: AbstractLayerCache | None = None,
    ) -> None:
        """
        Renderiza a composição final no formato especificado e salva no disco.
        """
        self.render(format=format, interp=interp, cache=cache).save(
            path, options=options, backend=backend
        )

    def close(self) -> None:
        """Fecha e libera os buffers de imagem de todas as camadas do documento."""
        self.stack.close()

    def __enter__(self) -> Document:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
