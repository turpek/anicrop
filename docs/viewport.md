# Guia da Janela de Visualização — Classe `Viewport` (`viewport.py`)

O módulo `anicrop.viewport` define a abstração da câmera/janela de visualização (`Viewport`), responsável por gerenciar a escala de zoom, o deslocamento da câmera (*pan*) e o enquadramento do Canvas na área de exibição da tela.

---

## 1. `Viewport` (`anicrop.viewport.Viewport`)

A classe `Viewport` representa o retângulo da janela de exibição (ex: um painel de UI de $800 \times 600$ pixels) e calcula as matrizes de projeção para mapear as coordenadas do `Canvas` para a tela.

---

### Principais Métodos e Propriedades de `Viewport`

#### `__init__(size: tuple[float, float], fit_scale: float = 1.0, canvas: AbstractCanvas | None = None, bg_color: tuple[int, ...] = (204, 204, 204))`
- **Descrição**: Inicializa a Viewport com a dimensão em pixels da janela de visualização, o fator inicial de ajuste, o Canvas observado e a cor de fundo padrão. Se nenhum canvas for fornecido, cria um Canvas padrão com a dimensão da Viewport.
- **Parâmetros**:
  - `size` (`tuple[float, float]`): Dimensão da janela de exibição `(width, height)`.
  - `fit_scale` (`float`): Escala inicial de enquadramento (padrão `1.0`).
  - `canvas` (`AbstractCanvas | None`): Instância do Canvas/Superfície observado. Padrão: `None`.
  - `bg_color` (`tuple[int, ...]`): Cor de fundo em formato RGB/RGBA (padrão `(204, 204, 204)`).
- **Retorno**: Instância de `Viewport`.

#### `set_canvas(canvas: AbstractCanvas) -> None`
- **Descrição**: Define ou troca o Canvas observado pela Viewport. Exige obrigatoriamente uma instância de `AbstractCanvas` (ou `Canvas`).
- **Parâmetros**:
  - `canvas` (`AbstractCanvas`): O Canvas a ser vinculado.

#### `@property canvas_size -> Point`
- **Descrição**: Retorna a dimensão `(width, height)` do Canvas atualmente vinculado à Viewport em tempo real como um `Point`.
- **Retorno**: `Point`.

#### `@property canvas_screen_region -> Region`
- **Descrição**: Retorna a `Region` do Canvas vinculado projetada em coordenadas de tela da Viewport (`calculate_region_rect(self.view_matrix, self._canvas.region)`). Útil tanto para compor o fundo do Canvas em espaço de tela quanto para alinhar o recorte de cena com `ViewportRender.render_canvas`.
- **Retorno**: `Region`.

#### `@property size -> Point`
- **Descrição**: Retorna a dimensão `(width, height)` da janela de exibição da Viewport como um `Point`.
- **Retorno**: `Point` (subtipo de `tuple[float, float]`).

#### `@property top_left -> Point`
- **Descrição**: Retorna as coordenadas `(x, y)` do canto superior esquerdo da região da Viewport como um `Point`.
- **Retorno**: `Point` (subtipo de `tuple[float, float]`).

#### `@property scale_factor -> float`
- **Descrição**: Retorna o fator de escala combinado resultante do zoom do usuário multiplicado pela escala de ajuste (`scale.sx * _fit.sx`).
- **Retorno**: `float`.

#### `@property region -> Region` / `@region.setter`
- **Descrição**: Acessa ou altera a `Region` retangular da Viewport.
- **Retorno**: `Region`.

#### `@property zoom -> float` / `@zoom.setter`
- **Descrição**: Acessa ou altera o fator de zoom uniforme da câmera ($S_x = S_y$). O valor `1.0` representa 100%, `2.0` representa 200%, etc.
- **Suporte In-Place**: Permite operações relativas diretas: `viewport.zoom *= 1.2` (+20% de zoom).
- **Retorno**: `float`.

#### `@property scale -> Scale` / `@scale.setter`
- **Descrição**: Acessa ou altera o objeto `Scale` representando o zoom atual da câmera.
- **Coerção Flexível**: O setter aceita diretamente escalares numéricos (`float | int`), tuplas `(sx, sy)` ou instâncias explícitas de `Scale`.
  ```python
  viewport.scale = 2.0        # Zoom uniforme 2x
  viewport.scale = (2.0, 1.5)  # Escala anisotrópica
  viewport.scale *= 1.5        # Multiplicação in-place
  ```
- **Retorno**: `Scale`.

#### `@property layout -> ViewportLayoutStrategy`
- **Descrição**: Retorna o controlador de estratégias espaciais e enquadramento de câmera da Viewport (`ViewportLayoutStrategy`).
- **Operações Principais**:
  - `fit(ref: LayoutRef) -> bool`: Enquadra a câmera para abranger a região de referência preservando proporções.
  - `fit_content(container: Container | Sequence[BaseLayer] | None = None) -> bool`: Enquadra o Canvas associado quando `container=None`, ou a ROI de conteúdo visível do contêiner restrita à área do Canvas.
  - `align(ref: LayoutRef, anchor_x: float = 0.5, anchor_y: float = 0.5) -> bool`: Desloca a câmera para alinhar a janela visível sobre a referência sem alterar o zoom atual.
  - `pin(point: Point | tuple[float, float], anchor_x: float = 0.5, anchor_y: float = 0.5) -> bool`: Centraliza ou ancora uma coordenada global do Canvas na posição normalizada da Viewport.
  - `resize_bounds(new_width: float, new_height: float, anchor_x: float = 0.5, anchor_y: float = 0.5) -> bool`: Redimensiona a janela de exibição da Viewport preservando o ponto focal ancorado.

#### `@property roi_matrix -> ndarray` / `@property view_matrix -> ndarray`
- **Descrição**: `roi_matrix` retorna a matriz 3×3 (`float64`) de zoom e pan (`mat_pivot(scale, size) @ mat_translation(-x, -y)`). `view_matrix` combina `roi_matrix @ fit_matrix()` projetando coordenadas do Canvas diretamente para coordenadas de tela da Viewport.
- **Retorno**: `np.ndarray` (matriz 3×3 `float64`).

#### `canvas_to_screen(point: Point | tuple[float, float]) -> Point` / `screen_to_canvas(point: Point | tuple[float, float]) -> Point`
- **Descrição**: Converte pontos 2D entre o espaço do `Canvas` e o espaço de tela da `Viewport` utilizando `view_matrix` e sua inversa.
- **Retorno**: `Point`.

#### `fit_matrix() -> ndarray`
- **Descrição**: Calcula a matriz de transformação necessária para encolher/expandir e centralizar perfeitamente o Canvas vinculado dentro do espaço da Viewport.
- **Retorno**: `np.ndarray` — Matriz 3x3 combinando a escala de ajuste (`_fit`) com a translação de centralização `(offset_x, offset_y)`.

#### `roi(region: Region) -> Region`
- **Descrição**: Mapeia e projeta uma `Region` do espaço do Canvas de volta para as coordenadas de exibição da Viewport aplicando a matriz inversa de ROI.
- **Parâmetros**:
  - `region` (`Region`): Região no espaço do Canvas.
- **Retorno**: `Region` — A região correspondente no espaço da Viewport.

---

## 2. Exemplo Prático de Navegação e Câmera

```python
from anicrop import Document, Viewport

# 1. Carrega o documento e as camadas
doc = Document.open("cena.png", name="Cena")
doc.load_layer("personagem.png", name="personagem")

# 2. Inicializa a Viewport vinculada ao Canvas do Documento
viewport = Viewport(size=(800, 600), canvas=doc.canvas)

# 3. Enquadra o Canvas inteiro na Viewport (zoom ajustado automaticamente):
viewport.layout.fit_content()

# 4. Ajusta o Zoom para 250% (2.5x):
viewport.zoom = 2.5

# 5. Centraliza a visualização em uma camada de detalhe preservando o zoom:
viewport.layout.align(doc["personagem"], anchor_x=0.5, anchor_y=0.5)

# 6. Aplica zoom in de 20% in-place:
viewport.zoom *= 1.2

# 7. Renderiza o preview final da janela:
preview = doc.preview(viewport)
preview.save("preview_camera.png")
```

---

## 3. Comportamento de `preview()`, `ViewportRender.render_canvas()` e *Pasteboard*

- **Fundo da Viewport vs `Canvas.bg_color`:** `doc.preview(viewport)` preenche a saída com `viewport.bg_color` (não aplica `doc.canvas.bg_color`, que é usado em `doc.render()` e `doc.export()`). Em editores com pipeline em 3 estágios (1. fundo/xadrez em espaço de tela no recorte `viewport.canvas_screen_region`; 2. camadas do documento via `ViewportRender.render_canvas(..., dst=scene_buf, clear=False)`; 3. guias/seleção/alças via `render_scene`/`render_patch` na Viewport inteira), a representação visual do Canvas fica isolada no Estágio 1 sem sofrer zoom/warp.
- **Conteúdo fora do Canvas (*Pasteboard*) vs Recorte no Canvas:**
  - `ViewportRender.render_scene(...)` / `doc.preview(viewport)` usam `ViewportFrame` e renderizam camadas posicionadas fora do Canvas enquanto estiverem dentro da janela da `Viewport` (ideal para overlays e guias).
  - `ViewportRender.render_canvas(container, viewport, view_region=None, ..., dst=None, clear=True)` usa `ViewportCanvasFrame(ViewportFrame)` para recortar a cena exatamente em `viewport.canvas_screen_region`, retornando uma `Image` no tamanho inteiro da `Viewport` (ou do patch `view_region`, quando fornecido). Suporta composição in-place em buffer pré-alocado (`dst` + `clear=False`) e integração completa com `LayerCache`.
- **Recorte Discreto & Primitiva de Patch (`clip_region` + `render_roi`):**
  - `clip_region(region, bounds) -> Region | None` (em `anicrop.frame` e reexportada em `anicrop`) recorta uma região contra os limites discretos de `bounds`, retornando `None` se não houver interseção válida de ao menos 1 px.
  - `BaseRenderer.render_roi(container, surface, roi, ..., dst=None, clear=True) -> Image` é a primitiva pública de `render_patch`: recebe o `roi` já validado via `clip_region` (evitando recálculo/duplicação quando o chamador precisa reutilizar exatamente a mesma região em outra etapa, como invalidação de tiles ou cópia de buffers). `render_patch` simplesmente executa `clip_region` e delega para `render_roi`.

---

## 4. Renderização por Tiles com Cache LRU (`TiledViewportRender` — `anicrop.tile`)

Para navegação interativa com zoom (*pan* de documentos maiores que a `Viewport`), o módulo `anicrop.tile` oferece `TiledViewportRender`, totalmente desacoplado do pipeline de `render.py`:

### Principais Características
- **Grade fixa ancorada no Canvas escalado (`tile_size=256`):** cada tile `(tx, ty)` cobre `[tx·T, (tx+1)·T] × [ty·T, (ty+1)·T]` no espaço do Canvas multiplicado pela escala da `Viewport`, permanecendo **100% invariante ao pan**. Na montagem, um único offset inteiro `(round(ox), round(oy))` garante zero costuras entre tiles vizinhos.
- **Cache LRU Thread-Safe (`max_bytes=64 MB`):** chaveado por `(tx, ty, s_x, s_y, interp, format, dtype)`, com evicção determinística chamando `.close()` nos buffers descartados.
- ***Batch Render* de tiles faltantes (`_render_tile_batch`):** quando múltiplos tiles contíguos dão miss no mesmo frame (ex.: *settle* após zoom ou nova coluna no pan), todos são renderizados em **1 único pass** e fatiados em `T×T`, reduzindo drasticamente a latência de cold miss.
- **Fast-Paths por Tile:** tiles vazios (`empty`) são pulados; tiles 100% opacos (`opaque`) usam `np.copyto` direto; tiles semitransparentes usam `blend_normal` Cython sobre o fundo da `Viewport` (preservando o Estágio 1 com `clear=False`).
- **Continuidade de Efeitos Espaciais:** detecta automaticamente o maior padding de efeitos ativos (`BlurFilter`, `DropShadowEffect`, `StrokeEffect`, `OuterGlowEffect`) e expande a área de renderização do tile/batch antes do recorte, evitando costuras nas bordas.
- **Invalidação Preguiçosa (*Lazy*):** `invalidate(canvas_region=None)` e `invalidate_screen(screen_region, viewport)` são *no-op* em $O(1)$ quando não há tiles em cache e adiam a evicção para uma única varredura (`_flush_invalidations`) somente quando `render_canvas(...)` (ou `tile_count` / `bytes_used`) for acessado.

### API Principal

```python
from anicrop import Image, ImageFormat, TiledViewportRender, Viewport
from anicrop.enums import InterpMode

with TiledViewportRender(tile_size=256, max_bytes=64 * 1024 * 1024) as tiled:
    buf = Image.new((800, 600), ImageFormat.RGBA, color=(42, 42, 42, 255))

    # Renderiza cena recortada no Canvas sobre buf (pan reutiliza tiles do LRU)
    tiled.render_canvas(
        doc.stack,
        viewport,
        interp=InterpMode.LANCZOS,
        dst=buf,
        clear=False,
    )

    # Invalidação cirúrgica após editar/pintar uma região
    tiled.invalidate(dirty_canvas_region)
    # ou em coordenadas de tela:
    tiled.invalidate_screen(dirty_screen_region, viewport)

    # Observabilidade: tiled.tile_count, tiled.bytes_used, tiled.hits, tiled.misses
```

> [!TIP]
> **Quando usar `TiledViewportRender` vs `ViewportRender.render_canvas`:**
> - **Pan e estado final (*settle*):** use `TiledViewportRender` (reaproveita tiles a 350–1300+ FPS em `LANCZOS`).
> - **Zoom interativo contínuo (scroll):** use `ViewportRender.render_canvas` direto com interpolação rápida (`LINEAR`/`AREA`) para não poluir o LRU com escalas intermediárias descartáveis.
