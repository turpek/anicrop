# GEMINI — anicrop

> **Projeto:** `anicrop` — Motor central (Core / Engine) para edição, manipulação e composição de imagens 2D não-destrutiva.

---

## 1. Visão Geral

- **Descrição curta:** Biblioteca/engine em Python para composição não-destrutiva de imagens 2D baseada em camadas (`Layer`, `TextLayer`, `GroupLayer`), suporte a transformações espaciais afins e projetivas (matrizes homogêneas 3x3 em `float64`), mesclagem (*blend modes*), backend híbrido de memória (NumPy / `np.memmap` para imagens gigantes) e renderização por patch.
- **Motivação:** Fornecer um *backend* de edição gráfica robusto, matematicamente preciso e de alta performance que possa alimentar scripts de automação complexos ou servir de motor gráfico para interfaces de usuário (GUIs).
- **Status Atual:** Desenvolvimento ativo (v0.10.0). Estrutura de transformações afins homogêneas em `float64`, contêineres compostos (`LayerStack`, `GroupLayer`), pilhas canônicas (`NamedStack`, `EffectStack`, `EditStack`), motor espacial `Layout` baseado em `GeometryStrategy`, manipulação de pixels com `Content`, orquestrador de composição `Combine`, histórico declarativo (`history_spec`, `HistoryPolicy`) com proxies dinâmicos (`HistoryProxy`, `CollectionProxy`), sistema de aceleração por cache incremental via views efêmeras (`LayerCache`, `CachedLayerView`, `RenderKey`, protocolo `Cacheable`), backend híbrido de memória (`MMapBuffer`/LOD) com `ScratchDiskManager` lazy/lock, consistência multi-dtype (`uint8`/`uint16`/`float32`), mesclagem nativa acelerada (`BlendMode` em Cython/OpenMP) e pipeline de renderização thread-safe (`CanvasRender`, `ViewportRender`, `ScratchBuffer(threading.local)`).

---

## 2. Público e Uso Pretendido

- **Público-alvo:** Desenvolvedores, criadores de ferramentas gráficas, automação de processamento de imagens e o próprio autor.
- **Tipo de projeto:** Estritamente um Pacote / Biblioteca (*Core Library*).
- **Uso:** Importação direta em scripts Python ou integração como motor de processamento em aplicações GUI / Web. Não há escopo para CLI ou GUI nativa neste repositório.

---

## 3. Escopo e Recursos Principais

### O que o projeto FAZ (Core Features):
- **Gerenciamento Hierárquico de Camadas:** Árvore espacial utilizando o padrão *Composite* (`LayerStack`, `GroupLayer`, `Layer`, `TextLayer`, `EditLayer`).
- **Texto Vetorial & Texto em Caminho (`TextLayer` / `EditText` / `TextPath`):** Camadas de texto paramétricas integradas ao mesmo pipeline de renderização via `AbstractLeafLayer` e `_TextRenderEdit` (sem ramificações em `render.py`), modo dual Auto-Size (`TextGeometry`) e Caixa Fixa (word-wrap/clipping), motores `PyvipsTextRenderer` (Pango/Cairo) e `OpenCVTextRenderer`, além de curvas `ArcPath`, `WavePath` e `BezierPath`.
- **Formas Vetoriais & Gradientes (`ShapeLayer` / `EditShape` / `ShapeBuffer` / `Gradient`):** 7 primitivas vetoriais anti-aliased (`rect`, `rounded_rect`, `circle`, `ellipse`, `polygon`, `star`, `line`) integradas ao mesmo pipeline via `AbstractLeafLayer`, `_ShapeRenderEdit` e `ShapeBuffer(AbstractImageBuffer)` (rasterização procedural sob demanda por ROI com memória $O(\text{viewport})$ e nitidez sob zoom via `get_lod(scale)`), `Gradient` (`linear`/`radial`, `Cacheable`, ROI, multi-formato/multi-dtype), `ShapeGeometry`, `Layout`/`Content`/`LayerCache` e Undo/Redo automático.
- **Navegação e Matrizes Relativas:** Protocolo de nós (`NodeContainerProtocol`) permitindo recomposição de coordenadas pai-filho (`parent`, `_parent_inverse`).
- **Transformações Espaciais de Alta Precisão:** Matrizes 3x3 homogêneas em `float64` para Rotação, Escala, Cisalhamento (`skew`), Perspectiva 4-cantos (`perspective`), Translação e "Sanduíches de Pivô" sem acúmulo de erro de arredondamento (*Size Drift*).
- **Motores Especializados no Documento:**
  - **`Layout`**: Enquadramento e alinhamento puramente espacial via `GeometryStrategy` (`fit`, `align`, `resize_bounds`, `pin`, `fit_content`), imune ao Efeito Pêndulo e operando em Espaço Global.
  - **`Content`**: Manipulação não-destrutiva de pixels, corte afim (`crop` via máscara `EditLayer` com `BlendMode.CLIP`), resize e transformações de conteúdo.
  - **`Combine`**: Orquestração de composição, agrupamento (`merge`), rasterização plana (`flatten`) e cozimento (`bake`, `bake_stack`).
- **Edição Não-Destrutiva e Patches:** Fila de edições locais (`EditLayer`) preservando os pixels originais da imagem.
- **Filtros e Efeitos Anisotrópicos:** Envelope `BoundEffect` ancorado à matriz inversa da camada, filtros Gaussianos com fusão de tensores de covariância 2D (`BlurFilter`) e máscaras atômicas.
- **Estilos de Camada (`anicrop.style`):** `StrokeEffect` (SDF subpixel com `StrokePosition.OUTSIDE`/`INSIDE`/`CENTER`), `DropShadowEffect` (`offset`, `blur`, `spread`, `knockout`, `global_light`), `OuterGlowEffect` e `GradientOverlayEffect`, todos implementando `Cacheable`, com `Effect.get_padding(matrix=None)` e soma acumulada de paddings em `EffectStack`/`CacheEffect`.
- **Ajustes de Cor e Tom (`anicrop.adjustment`):** 9 efeitos puros `Cacheable` e multi-dtype (`BrightnessContrastEffect`, `ExposureEffect`, `HueSaturationEffect`, `LevelsEffect`, `CurvesEffect` com LUT PCHIP cúbica monotônica, `ColorBalanceEffect`, `SharpenEffect`, `InvertEffect`, `ThresholdEffect`), reusando `unpack_channels_float`/`pack_channels_float` de `anicrop.color`.
- **Modos de Mesclagem (`BlendMode`):** 16 modos suportados — `NORMAL`, `NORMAL_LINEAR`, `MULTIPLY`, os 10 modos clássicos separáveis W3C (`SCREEN`, `OVERLAY`, `SOFT_LIGHT`, `HARD_LIGHT`, `DARKEN`, `LIGHTEN`, `COLOR_DODGE`, `COLOR_BURN`, `DIFFERENCE`, `ADD`) e os modos de stitching/recorte (`HARD_MASKING`, `SOLID_FILL`, `CLIP`), com kernel nativo unificado `blend_separable` em Cython/OpenMP (`uint8`/`uint16`/`float32`) e fallback seguro para NumPy em `PRGBA`/`RGBX`/dtypes mistos.
- **Seleções Puras (`Selection`):** Objeto de valor puro sobre `Image` e `Region` (`rect`, `ellipse`, `lasso`, `from_alpha`, `from_magic_wand`, `from_color_range`), álgebra booleana (`|`, `&`, `-`, `^`), `invert`, `feather`, `expand`/`contract`, `contours()`, protocolo `Cacheable` e operações multi-dtype (`extract`, `erase`, `fill`).
- **Motor Puro de Pincel (`Brush` / `BrushStroke` / `StrokePoint`):** Pontas paramétricas analíticas (`hardness`, `roundness`, `angle`, `follow_direction`) e customizadas (`tip: Image`, importador GIMP `.gbr` v2, `to_dict`/`from_dict`), dinâmicas determinísticas (`scatter`, `size_jitter`, `angle_jitter`, `opacity_jitter`, pressão), opacidade uniforme por traço, `flow`, sessão incremental com `dirty_rect` e clipping em tempo real contra `clip_region` e `Selection` (multi-dtype `RGBA`/`BGRA`/`GRAY`).
- **Sessão Interativa de Pintura (`PaintSession` / `ClipContext` / `PaintTarget`):** Conecta coordenadas Canvas/`Viewport` (`canvas_to_screen`/`screen_to_canvas`) ao motor puro de pincel via `doc.paint(...)`, com recorte exato em camadas rotacionadas/grupos (`Selection.lasso`), preview ao vivo via `_LiveStrokeEdit` + `LayerCache`/`render_patch` (sem alterações em `render.py`/`cache.py`), expansão de `dirty_rect` pelo padding de efeitos e entrega atômica de 1 Undo no `commit()` (ou `cancel()` limpo) tanto em `PaintTarget.LAYER` quanto em `PaintTarget.MASK`.
- **Cache Incremental & Protocolo Cacheable (`LayerCache`):** Reutilização afim de buffers pré-assados (`baked_warp`) em translações puras ($O(1)$), particionamento declarativo de efeitos estáticos vs dinâmicos via protocolo `Cacheable` (com eliminação de `DynamicEffect` e de inspeção por bytecode `dis`) e isolamento contextual seguro por `effective_region` em patches.
- **Backend Híbrido de Imagem & LOD:** Chaveamento transparente de dados de imagem (`Image`) entre `numpy.ndarray` (memória) e `MMapBuffer` (`np.memmap` no disco) para imagens gigantes ($\ge 8192\text{px}$), com pirâmide de nível de detalhe (*Level of Detail* - LOD) em `EditLayer`.
- **I/O Modular de Alta Performance (`anicrop.io`):** Decodificação C/SIMD com subamostragem direta (*shrink-on-load*) via `PyvipsBackend` e fallback modular via `OpenCVBackend`.
- **Fachada & Histórico Reativo:** Classe Facade `Document` oferecendo políticas reativas com histórico (`GlobalHistory` via proxies reativos: `ProxyLayer`, `GroupProxy`, `BaseContainerProxy`, `CombineProxy`, `ProxyMask`, `ProxyComposer`) e suporte a Undo/Redo atômico em todas as operações de contêiner e composição (`doc.combine`), ou modo direto de alta performance (`DirectDocumentPolicy`).
- **Motor de Renderização:** Renderização por patch e in-place (`dst`/`clear`), `ViewportRender` (incluindo `render_canvas` com `ViewportCanvasFrame`), `TiledViewportRender` (`anicrop.tile`, cache LRU de tiles com *batch render* e invalidação preguiçosa para pan em zoom), `CanvasRender` para exportações em alta resolução e visualizador OpenCV (`Viewer`).

### Escopo Futuro (Roadmap):
- **Tiles Internos por Camada (Tarefas 4, 6 — Opcional):** Fragmentação interna de `Layer` em tiles para edição gigapixel multi-camada sem invalidar tiles compostos (a Tarefa 10 de *Tiled Pass* de cena/viewport já foi concluída em `TiledViewportRender`).
- **Primitivas de Reprojeção e Navegação de Buffer (Tarefa 40):** `border_value` em `warp_affine`/`warp_perspective` e reprojeção de buffer de Viewport via matriz delta ($M_{\Delta}$).
- **Multi-Band Blending (Tarefa 25):** Fusão piramidal multi-frequência (Laplacian/Gaussian pyramid) para stitching contínuo sem costuras perceptíveis de transição ou iluminação.

### O que o projeto NÃO faz:
- Não provê Interface Gráfica (GUI) nativa ou Linha de Comando (CLI).
- Não faz preenchimento generativo (*inpainting*) de áreas vazias.

---

## 4. Stack Tecnológica e Decisões Arquiteturais

- **Linguagem:** Python 3.12+ (gerenciado via `uv`).
- **Dependências Principais:** `numpy`, `opencv-python`, `pyvips`, `imagesize`, `ovld`, `pytest`.
- **Padrões de Projeto Aplicados:** Facade (`Document`), Composite (`GroupLayer` / `Container`), Proxy (`HistoryProxy`, `CollectionProxy`), Command/Memento (`GlobalHistory`).

### Estrutura das Abstrações Principais:
1. **`BaseLayer`**: Classe abstrata herdada por `Layer` e `GroupLayer`. Provê opacidade, blend mode, visibilidade, `_parent_inverse` e a propriedade `.transform` (instância de `ComposerRel` pronta no `__init__`).
2. **`Composer` (`ComposerRel` / `ComposerAbs`)**: Estado mutável acumulado de transformações na camada. Permite encadeamento direto: `layer.transform.rotate(45).scale(2, 2).translate(10, 0)`.
3. **`Transform` (`TransformRel` / `TransformAbs`)**: Descreve uma cadeia imutável de intenções puras de transformação.
4. **`Region` & `Span`**: Primitivas espaciais 2D imutáveis. Oferecem interseção global (`&`) e interseção local (`overlap_with` para fatiamento de matrizes NumPy).
5. **`Document` & `Viewer`**: Fachada principal e visualizador gráfico OpenCV para inspecionar `Viewport`s interativamente.

---

## 5. Índice da Documentação em `docs/`

Para detalhes de métodos, tipos de retorno e exemplos de uso de cada classe, consulte os guias em `docs/`:

- **[docs/anicrop_guide.md](docs/anicrop_guide.md)** — Guia de `Document` e `Viewer`.
- **[docs/layout.md](docs/layout.md)** — Operações espaciais do motor de `Layout` (`fit`, `align`, `resize_bounds`, `fit_content`).
- [docs/content.md](docs/content.md) — Operações de manipulação e transformação de pixels/conteúdo (`crop`, `resize`, `fit`, `flip_x`, `flip_y`, `FitContext`).
- [docs/blend.md](docs/blend.md) — Modos de mesclagem (`BlendMode`), `SOLID_FILL` vs `HARD_MASKING` e aceleração Cython/OpenMP.
- [docs/composition.md](docs/composition.md) — Composição de camadas, agrupamento (`merge`), rasterização (`flatten`) e clonagem profunda (`clone_node`, `LayerComposition`).

- [docs/layer.md](docs/layer.md) — Detalhes de `BaseLayer`, `AbstractLeafLayer`, `Layer` e `EditLayer`.
- **[docs/text.md](docs/text.md)** — Guia completo de `TextLayer`, `EditText`, `TextPath` (`ArcPath`, `WavePath`, `BezierPath`) e motores de renderização de texto.
- **[docs/shape.md](docs/shape.md)** — Guia de formas vetoriais (`ShapeLayer`, `EditShape`) e gradientes (`Gradient`).
- **[docs/selection.md](docs/selection.md)** — Guia do módulo puro `Selection` (formas geométricas, varinha mágica, intervalo de cor, álgebra booleana e operações sobre `Image`).
- **[docs/brush.md](docs/brush.md)** — Guia do motor puro de pincel (`Brush`, `BrushStroke`, `StrokePoint`, dinâmicas, `.gbr` e pintura em `Image`/`Mask`).
- **[docs/effect.md](docs/effect.md)** — Sistema de efeitos e filtros (`Effect`, `BoundEffect`, `BlurFilter` e pós-processamento).
- **[docs/style.md](docs/style.md)** — Guia de estilos de camada (`StrokeEffect`, `DropShadowEffect`, `OuterGlowEffect`, `GradientOverlayEffect` e `StrokePosition`).
- **[docs/adjustment.md](docs/adjustment.md)** — Guia dos 9 efeitos de ajuste de cor e tom (`anicrop.adjustment`).
- **[docs/spatial.md](docs/spatial.md)** — Operações de geometria 2D e uso da classe `Region`.
- **[docs/container.md](docs/container.md)** — Estrutura de `LayerStack`, `GroupLayer` e `NodeContainerProtocol`.
- [docs/transform.md](docs/transform.md) — Matrizes 3x3, `Composer` mutável e intenções `Transform`.
- [docs/image.md](docs/image.md) — Manipulação de pixels com `Image`, `transform_image`, gerenciamento de buffers temporários `ScratchBuffer`, subsistema `anicrop.io` e backend MMap/LOD.
- [docs/viewport.md](docs/viewport.md) — Projeções de câmera e janela de exibição `Viewport`.
- **[docs/cache.md](docs/cache.md)** — Guia do sistema de cache incremental de camadas (`LayerCache`, protocolo `Cacheable`, invalidação afim 2x2 e isolamento em patches).
- **[docs/history.md](docs/history.md)** — Guia do sistema de histórico (`GlobalHistory`, políticas `HistoryPolicy` e Undo/Redo atômico).
- **[docs/proxy.md](docs/proxy.md)** — Guia da infraestrutura reativa (`anicrop.reactive`, `ProxyRegistry` e criação de proxies/comandos customizados).
- **[docs/benchmark.md](docs/benchmark.md)** — Métricas oficiais de estresse de renderização, I/O e freeze de matrizes.

---

## 6. Testes, Qualidade e Regras de Interação com a IA (GEMINI)

- **Desenvolvimento Orientado a Testes (TDD):** A suíte de testes (`pytest`) é a fonte de verdade absoluta para validação de geometria, renderização e estado. A IA deve propor e executar cenários de teste antes/durante refatorações.
- **Qualidade e Formatação Automática (ruff check & autopep8):** Sempre que a IA for autorizada a alterar, criar ou refatorar qualquer arquivo Python (`.py`), DEVE obrigatoriamente executar lint com auto-fix e formatação via autopep8 no diretório afetado:
  ```bash
  uv run ruff check <diretório> --fix && uv run autopep8 --in-place --recursive --max-line-length 89 --ignore E501,E402,W503,W504 <diretório>
  ```

- **Arquivos Temporários e Scratch:** Scripts de teste temporários ou de debug DEVEM ser gerados em `scratch/` ou `scripts/`, nunca na raiz do projeto.
- **Imports Estritamente no Top-Level:** Todo e qualquer `import` ou `from ... import ...` DEVE residir obrigatoriamente no topo do arquivo (`top-level`).
  - É **estritamente proibido** colocar declarações de `import` dentro de funções, métodos ou blocos de controle de fluxo (prevenindo violações da regra `PLC0415` do Ruff).
  - Para anotações de tipo que poderiam introduzir dependências circulares em tempo de execução, utilize obrigatoriamente o bloco `if TYPE_CHECKING:` no topo do arquivo acompanhado de `from __future__ import annotations`.

### 6.1. Diretrizes Estritas para Criação de Testes (Pytest):
1. **Docstring Concisa:** Exatamente 1 linha limpa na primeira linha de cada função de teste.
2. **Zero Lógica Condicional (`if/else`):** Proibido `if/else` ou ternários no corpo do teste. O fluxo deve ser estritamente linear: *Arrange -> Act -> Assert*.
3. **Parametrização Declarativa (`@pytest.mark.parametrize`):** Variações de entrada e expectativa devem ser expressas como dados na tabela de parâmetros com IDs descritivos (`id="..."`).
4. **Helpers de Dados Dedicados:** Usar helpers reutilizáveis (`make_img`, `make_layer`, `make_solid_image`, `make_checkerboard_image`) para evitar código verboso de matrizes NumPy nos testes.
5. **Asserts Coesos:** Múltiplos asserts são permitidos somente quando pertencerem ao mesmo objeto sob teste e validarem facetas complementares do mesmo resultado.
6. **Casos de Borda Isolados:** Casos específicos (ex: pixel com transparência mínima ou fallbacks) devem ser testes dedicados, nunca misturados com `if` dentro de tabelas genéricas.

### 6.2. Padrão de Commits (Conventional Commits em Português):
- **Estrutura básica:**
  ```text
  tipo: descrição curta no imperativo

  [corpo opcional explicando o porquê]
  ```
- **Tipos mais comuns:**
  - `feat`: nova funcionalidade
  - `fix`: correção de bug
  - `docs`: documentação
  - `style`: formatação (sem mudar comportamento)
  - `refactor`: refatoração sem alterar funcionalidade
  - `test`: testes
  - `chore`: tarefas de manutenção/configuração
- **Corpo do commit (quando usar):**
  - Explique o porquê, não apenas o que foi feito.
  - Responder, se possível:
    - Qual era o problema?
    - Por que essa solução foi escolhida?
    - Existe impacto ou efeito colateral?

### 6.2.1. Separação Estrita de Commits (Produção vs. Dev-Only):
- **Regra Fundamental:** É estritamente proibido misturar arquivos de produção com arquivos exclusivos de desenvolvimento em um mesmo commit.
- **Commits de Produção (Core / Release):**
  - **Arquivos:** `src/`, `tests/`, `README.md`, `pyproject.toml`, `uv.lock`, `setup.py`, `Makefile`, `assets/`.
  - **Prefixos:** `feat:`, `fix:`, `refactor:`, `perf:`, `test:`, `style:`.
  - **Objetivo:** Manter a branch `main` e o changelog automático do `make sync-main` limpos, rastreáveis e focados no motor.
- **Commits de Desenvolvimento (Ambiente / Metadados / Benchmarks):**
  - **Arquivos:** `GEMINI.md`, `docs/` (guias técnicos e documentação interna), `benchmarks/`, `planos/`, `scratch/`.
  - **Prefixos:** `docs(dev):`, `bench:`, `chore(dev):`, `docs(plano):`.
  - **Objetivo:** Preservar a rastreabilidade de instruções da IA, planos de refatoração e métricas de estresse na `dev` sem contaminar os commits de produto.



### 6.3. Fluxo de Git e Sincronização Multi-PC (`dev` <-> `main`):
- **Branch `dev` (Ambiente de Trabalho Ativo):** Contém todo o repositório rastreado (`GEMINI.md`, `docs/`, `planos/`, código e testes) para sincronização perfeita entre múltiplos computadores.
  - Enviar alterações de dev: `make push-dev` (ou `git push origin dev`).
  - Puxar no outro computador: `make pull-dev` (ou `git pull origin dev`).
- **Branch `main` (Produção e Distribuição Limpa):** Mantém estritamente os arquivos essenciais de código, testes, `README.md`, assets e build, sem poluição de rascunhos ou instruções de contexto.
  - Sincronizar código limpo para a main: `make sync-main` (identifica commits de produção desde o último ponto de sincronização e aplica individualmente via `cherry-pick`, preservando mensagens e metadados semânticos).
  - Publicar a main no GitHub: `make push-main`.

---

## 7. Status Atual e Decisões Consolidadas (Handoff)

- **Arquitetura do Módulo `Layout`:**
  - **Escopo Puramente Espacial ("Retrato" / Moldura):** O módulo `Layout` opera exclusivamente sobre a geometria espacial e o enquadramento lógico das camadas. **Não lida com manipulação de pixels, imagens ou máscaras.**
  - **Operações via `GeometryController` e `GeometryStrategy`:** Estratégias como `fit` e `resize_bounds` atuam gerenciando a `GeometryStrategy` no `GeometryController` (ex: `FitGeometry`). A `base.region` original permanece **intacta**, preservando a geometria estrutural e o pivô de rotação (imunidade contra o "Efeito Pêndulo").
  - **Projeção Global Unificada (`global_region`):** As referências e alinhamentos (`_resolve_region`, `align`, `fit_content`) utilizam a projeção em **Espaço Global** (`global_region` / `mat_global`), imunizando o sistema contra distorções por rotação, escala e *skew*.
  - **Posicionamento por Ponto (`pin` & `anchor_point`):** O método `pin(point, anchor_x, anchor_y)` ancora diretamente uma âncora interna do elemento em uma coordenada global $(X, Y)$ no Canvas (ou centraliza a câmera na `Viewport`). A função utilitária `anchor_point(ref, anchor_x, anchor_y)` traduz âncoras normalizadas de qualquer referência para coordenadas globais.
  - **Protocolo Estrutural `LayoutStrategy(Protocol)`:** Tipagem estática elegante via *duck typing* estrutural no `_resolve_strategy`.

- **Arquitetura de Máscaras (`Mask` & `ProxyMask`):**
  - **1 Máscara Única por Camada:** `BaseLayer.set_mask(...)`, `BaseLayer.remove_mask()` e `@property mask -> Mask | None`.
  - **Indexação Direta e Micro-Snapshots:** `Mask` suporta mutação atômica via slices e `Region` (`mask[key] = data`), roteadas através do `ProxyMask` para `MaskCommand` com `MaskImageSnapshot` e `MaskStateSnapshot` gerenciando Undo/Redo com pegada mínima de memória.

- **Arquitetura de Pilhas Nomeadas, Efeitos e Edições (`NamedStack`, `EffectStack`, `EditStack`):**
  - **Protocolo Estrutural `NamedItem(Protocol)`:** Exige tipagem estrita de `.name: str` para todos os nós de pilhas, sem reflexão ou `getattr`/`setattr`.
  - **Abstração Genérica `NamedStack[T]`:** Classe base pura em `anicrop.stack` que implementa operações ricas de coleção ordenada com indexação por `int`, `slice` e `str` (`add`, `append`, `extend`, `insert`, `remove`, `pop`, `clear`, `move`, `swap`, `index`, `__getitem__`, `__setitem__`, `__delitem__`, `__repr__`).
  - **Container `EffectStack`:** Herda de `NamedStack[Effect]`, especializa matching com `BoundEffect` e provê cálculo de margem agregada `get_padding()`.
  - **Container `EditStack`:** Herda de `NamedStack[EditLayer]`, gerencia a fila sequencial de patches e provê liberação de buffers `close()`.
  - **Envelope `BoundEffect` e Fábrica Canônica:** Ancora o efeito puro à matriz inversa da camada via `BoundEffect.from_layer(layer, effect, mask=None, visible=True)`.
  - **Limpeza de Camadas:** `BaseLayer.effects` expõe canonicamente `EffectStack` e `Layer.edits` expõe canonicamente `EditStack`, eliminando o antigo `ListView` e centralizando operações nas pilhas.
  - **Reatividade Declarativa e Simétrica (`CollectionProxy`, `HistoryProxy`, `CollectionCommand`):** Mutações de coleção disparam `CollectionCommand` (com snapshot isolado usando `clear()` e `extend()`). Mutações escalares em efeitos ou patches disparam `AttrCommand` via `HistoryProxy`, garantindo Undo/Redo atômico de 1 clique.
  - **Isolamento de Buffer no Render (`has_active_post_processing`):** A função `has_active_post_processing(layer: BaseLayer) -> bool` avalia se há efeitos visíveis ou máscara visível ativa. No renderizador (`_render_single_edit`), o Fast-Path 1 isola o buffer com `edit_image.crop()` quando ativo, prevenindo que mutações in-place em efeitos ou pós-processamento corrompam permanentemente a imagem original em memória.
  - **`BlurFilter` Anisotrópico:** Implementa desfoque Gaussiano/Box com fusão matemática exata de tensores de covariância 2D ($\Sigma_{\text{total}} = \Sigma_1 + \Sigma_2$).

- **Arquitetura de Manipulação de Conteúdo (`Content`, `HistoryProxy`, `BlendMode.CLIP`):**
  - **Módulo Puro `Content`:** Fornece operações de corte e transformação de pixels/conteúdo (`crop`, `resize`, `fit`). `crop` atua via `LayerLayoutStrategy.fit` + máscara `EditLayer` com `BlendMode.CLIP` (preservando o formato original e cor branca sólida/transparente). `resize` e `fit` operam diretamente sobre matrizes afins (`target.transform`).
  - **Transações Atômicas (`MacroCommand` e `AtomicPolicy`):** `history_spec()` em `BaseContentStrategy` intercepta chamadas públicas sob `AtomicPolicy` (`with history.atomic(name):`), que injeta um `MacroCommand` no topo do histórico. Subcomandos disparados internamente durante a operação são absorvidos no mesmo macro-comando e selados no encerramento do bloco, garantindo **1 único Undo** para reverter a operação completa.

- **Arquitetura Modular de I/O de Imagens (`anicrop.io`):**
  - **Contratos Puros e Tipados:** [`AbstractImageIO`](src/anicrop/interfaces/io.py) (`read`, `write`, `get_size`) e [`SaveOptions`](src/anicrop/interfaces/io.py) para controle estrito de qualidade, compressão, DPI e transparência.
  - **Multi-Backend de Alta Performance:**
    - [`PyvipsBackend`](src/anicrop/io/vips.py): Backend padrão nativo em C/SIMD com streaming e subamostragem `shrink` direta no decoder (speedup de **$58\times$ em WebP 1080p** e **$2.6\times$ em PNG 4K**).
    - [`OpenCVBackend`](src/anicrop/io/opencv.py): Backend modular com funções puras especializadas e fallback automático caso a `libvips` não esteja instalada no sistema.
  - **Gerenciamento e Roteamento:** [`set_default_backend`](src/anicrop/io/registry.py), [`get_default_backend`](src/anicrop/io/registry.py) e seleção pontual por chamada (`Image.open(..., backend="opencv")`).

- **Arquitetura de Composição de Camadas (`anicrop.composition`):**
  - **Clonagem Profunda Isolada com Zero-Copy:** `clone_layer`, `clone_group` e `clone_node` duplicam inteiramente matrizes afins 3x3, compositores (`Composer`), buffers de máscara e instâncias de `BoundEffect`, compartilhando com segurança os buffers pesados de pixels (`EditLayer.image`) por referência.
  - **Agrupamento Não-Destrutivo (`merge`):** Encapsula cópias desacopladas de camadas em um `GroupLayer`, preservando filtros individuais, matrizes locais e cálculo dinâmico de limites via `GroupGeometry`.
  - **Rasterização Plana (`flatten`):** Utiliza `CanvasRender.render_container` para assar a cena completa em uma única imagem rasterizada dentro de um único `Layer` folha.
  - **Fachada Estática `LayerComposition`:** Expõe `.merge()`, `.flatten()` e `.clone()` como métodos puros e desacoplados.
  - **Serviço Acoplado `Combine` (`doc.combine`):**
    - `doc.combine.merge(target, name, count=1, remove_source=True)`: Mescla descendente com até `count` camadas visíveis abaixo.
    - `doc.combine.flatten(target, name, count=1, format=None, ...)`: Achata descendente herdando o `ImageFormat` da camada topo.
    - `doc.combine.bake(target: GroupLayer | str, name=None, ...)`: Assa os filhos internos de um `GroupLayer` e substitui o grupo por um `Layer` plano em seu container pai.
    - `doc.combine.bake_stack(name="Layer", ...)`: Método especialista para assar toda a pilha (`doc.stack`) em uma única camada plana.

- **Renderização Pura de Sequências e Properties do Document:**
  - **`CanvasRender.render_container`:** Renderiza sequências avulsas (`Sequence[BaseLayer]` ou `Container`) calculando o Canvas automaticamente pela união das `global_region` dos elementos renderizáveis (`layer.is_renderable`), ideal para pipelines de streaming/batch como o Stitcher.
  - **Properties de Render:** `doc.canvas_render` e `doc.viewport_render` expostas na fachada do `Document`.

- **Arquitetura Espacial e Geometria Contínua em `float` (`Point`, `Span`, `Region`):**
  - **Primitiva `Point(NamedTuple)`:** Subclasse direta e eficiente de `tuple[float, float]` com suporte a desempacotamento, igualdade com tolerância analítica (`math.isclose`) e conversão discreta `.to_int(mode="round"|"floor"|"ceil")`.
  - **Pipeline Contínuo e Imunidade a Size Drift:** Toda a álgebra de `Span`, `Region`, `Composer`, `Layout` e `Content` opera estritamente em ponto flutuante analítico (`float`). A quantização para inteiros ocorre exclusivamente na fronteira física de buffers de imagem (`Image`, `ScratchBuffer`).
  - **Padronização Estrita de Tipagem e Sobrecargas:** Sobrecargas polimórficas padronizadas com `@overload` sob `if TYPE_CHECKING:` (com `pass` em linha dedicada) e `@ovld` em `else:` para despacho dinâmico em tempo de execução (`Span.__init__`, `Content.fit`, `Layer.__init__`).

- **Arquitetura de Buffers Out-of-Core (`MMapBuffer` & `VipsStreamingBuffer`):**
  - **Zero Dependência de Zarr:** O motor foi completamente desacoplado de `zarr` e `numcodecs`. A paginação out-of-core é tratada nativamente pelo SO via memória virtual (`np.memmap`) e pelo decoder C de Pyvips (`pyvips.Image`).
  - **Encapsulamento Unificado (`AbstractImageBuffer`):** `ArrayBuffer` (RAM), `MMapBuffer` (disco virtual) e `VipsStreamingBuffer` (streaming com subamostragem `shrink` sob demanda) implementam `AbstractImageBuffer`.
  - **Auto-Offload Transparente:** `Image.__init__` e `Image.new` redirecionam matrizes para `MMapBuffer.from_array` ou `MMapBuffer.create_empty` quando as dimensões excedem `config.memory_threshold` (padrão 64 MP / 8K x 8K). Instâncias de `np.memmap` recebidas diretamente são encapsuladas sem cópia (*zero-copy*).
  - **Gerenciamento Seguro de Ciclo de Vida:** O descritor e mapeamento do mmap são gerenciados pela contagem de referências do NumPy (`.base`), evitando destruidores manuais que causariam falhas de segmentação em views efêmeras.
  - **LOD com Injeção de Dependência:** O método `get_lod(level, threshold_pixels=...)` recebe o limiar injetado por `Image`, prevenindo dependências circulares entre `buffer.py` e `config.py`.

- **Fachada `Document` e Tipagem Estrita:**
  - **Parâmetro Semântico `history: bool = False`:** Configura `DirectDocumentPolicy` (padrão de alta performance) vs `ReactiveDocumentPolicy` (histórico reativo completo via proxies).
  - **Tipagem Pura de Domínio:** Referências diretas a `LayerStack`, `BaseLayer`, `Layer`, `GroupLayer` e remoção limpa via protocolo de contêineres e `NullContainer`. Sobrecargas `@overload` em `Document.__getitem__` para inferência precisa.
  - **Qualidade de Código:** 100% de conformidade estrita no `mypy` (0 erros com `--check-untyped-defs`) e suíte completa passando no `pytest`.

- **Consolidação Abrangente do Sistema de Histórico (Tarefas 30 e 37):**
  - **Reatividade e Transações Atômicas em `doc.combine`:** O serviço `Combine` é roteado via `CombineProxy(StrategyProxy)` governado por `DocumentPolicy.process_combine`. Operações de composição (`merge`, `flatten`, `bake`, `bake_stack`) agrupam remoções de fontes e inserção do novo nó consolidado em **1 único MacroCommand**, garantindo 1 passo de Undo/Redo enquanto o domínio `composition.py` permanece 100% puro e cego ao histórico.
  - **Mutadores de Contêiner e `_CONTEXT_ROUTER`:** Mapeamento no `_ACTION_ROUTER` de `BaseContainerProxy` (`move_relative`, `move_to_front`, `move_to_back`, `swap`, `reverse`, `__delitem__`), e `_CONTEXT_ROUTER = {"clear": "atomic"}` em `BaseHistoryProxy` permitindo esvaziamento e restauração atômica de contêineres sem duplicação de métodos concretos.
  - **Roteamento de Remoções Aninhadas:** `Document.remove` valida o sentinela `_NULL_CONTAINER` e delega para `layer.parent` (que em camadas aninhadas devolve o `GroupProxy`), registrando `ReparentCommand` com integridade relacional.
  - **Postura Afim Fluente:** `ProxyComposer._MUTATING_METHODS` estendido com `"copy_from"`.
  - **Blindagem e Isolamento com o Cache de Renderização (`LayerCache`):** `BaseHistoryProxy.__setattr__` ignora automaticamente qualquer atributo privado iniciado por `_` (como `_opacity_mask` e `_render_flags`), atribuindo diretamente ao target sem criar comandos de histórico. O `LayerCache` desempacota proxies reativos via `getattr(item, "_target", item)` durante registro e coleta de camadas, garantindo que o monkey-patching efêmero de `layer.background` atue apenas sobre instâncias de domínio puras, eliminando comandos fantasmas na pilha de Undo.

- **Arquitetura Multi-Dtype e Profundidade de Cor (`uint8`, `uint16`, `float32`):**
  - **Configuração Centralizada (`config.dtype`):** O `config.dtype` define o tipo de dado padrão da engine (padrão: `np.uint8`), aceitando `uint8`, `uint16` e `float32` com validação estrita e context manager com restauração garantida (`with config(dtype=np.uint16):`).
  - **Imunidade a Mudanças Globais no Canvas:** O `Canvas(..., dtype=config.dtype)` e `BaseFrame` congelam o seu `dtype` na instanciação. Documentos e canveses existentes não sofrem efeitos colaterais caso `config.dtype` mude posteriormente em tempo de execução.
  - **Conversão Não-Destrutiva e Escala Precisa:** `Image.to_dtype(target_dtype)` e `Image.to_uint8()` tratam reescalonamento de valores de forma precisa (`uint8 * 257 -> uint16`, `uint16 >> 8 -> uint8`, float em `[0.0, 1.0]`).
  - **Harmonização Transparente no Renderizador:** O `blend_rendered_images` e o pipeline de renderização harmonizam camadas de diferentes dtypes para o `surface.dtype` do Canvas via `image.to_dtype(buffer.dtype)`.
  - **Cython Fused Types (`pixel_t`):** O operador nativo `solid_fill` em `blend.pyx` utiliza tipos fundidos do Cython (`uint8_t`, `uint16_t`, `float`), despachando rotinas C de alto desempenho sem conversões intermediárias de memória.

- **Arquitetura de Mesclagem e Limiares para Stitching (`BlendMode.HARD_MASKING` & `BlendMode.SOLID_FILL`):**
  - **Prioridade e Proteção de Base em `HARD_MASKING`:** O modo opera com prioridade **Top-First com Threshold**. Onde `overlay.alpha >= config.hard_mask_threshold` (padrão: 128), o overlay sobrescreve a base e fixa $\alpha = 255$ (ou modulado pela opacidade da camada). Onde o overlay for transparente ou penumbra de rotação ($\alpha < \text{threshold}$), **não toca na base**, preservando integralmente o conteúdo existente e eliminando buracos no stitching.
  - **Proteção Consolidada em `SOLID_FILL`:** O modo opera com prioridade **Base-First**. A base sólida ($\alpha \ge 250$) é intocável; o overlay apenas preenche lacunas transparentes onde `overlay.alpha >= config.solid_fill_threshold` (padrão: 200).
  - **Injeção Transparente via `config`:** A assinatura canônica de blend na engine (`blend(buffer.view(region), image, base_layer.opacity)`) permanece rigorosamente inalterada. Os limiares são obtidos de forma desacoplada via `config.hard_mask_threshold` e `config.solid_fill_threshold`, com suporte a context manager (`with config(hard_mask_threshold=160):`).
  - **Multi-Dtype e Cython SIMD:** Suporte completo em Cython OpenMP e fallback NumPy com escala analítica para `uint8`, `uint16` e `float32`.

- **Exportação de Metadados e Versão (`anicrop.__version__`):**
  - **Inspeção Canônica:** `src/anicrop/__init__.py` exporta canonicamente `__version__` resolvido via `importlib.metadata.version("anicrop")` com fallback automático em caso de execução desempacotada (`PackageNotFoundError`).
  - **Compatibilidade com Pacotes Consumidores:** Ferramentas e pipelines downstream (como `anifuse`) podem validar a versão ativa via `anicrop.__version__` ou `getattr(anicrop, '__version__')`.

- **Transformações Diretas de Imagem e Alocação Preguiçosa (`transform_image` & `ScratchBuffer`):**
  - **`transform_image`:** Função pura exportada no top-level para rotação e escala diretamente sobre instâncias de `Image`. Suporta pivôs relativos/absolutos, composição analítica de matrizes afins, cálculo automático e exato do *bounding box* resultante e proteção anti-franja escura em formatos com Straight Alpha (`auto_pad=True`).
  - **Reutilização de Memória Segura (`dst: AbstractScratchBuffer`):** Para eliminar riscos de estouro de shape ou descasamento de dimensões em rotações (onde o *bounding box* varia a cada ângulo), `transform_image` opera `dst` estritamente via `AbstractScratchBuffer` (`ScratchBuffer`), reconfigurando dinamicamente as dimensões mínimas e formato com zero alocações adicionais em loops contínuos.

- **Limpeza Espacial com Preservação de Cor (`Image.clear_rect` & `alpha_only`):**
  - **Preservação de Straight Alpha:** O método `Image.clear_rect` aceita o parâmetro `alpha_only: bool = False`. Quando `True` e a imagem possui canal alfa (`self.has_alpha is True`), preenche exclusivamente o canal alfa (`channel = -1`), mantendo as cores RGB intactas e imunes à formação de franjas pretas (*dark halo*) em transformações afins subsequentes. Em imagens sem alfa (`RGB`, `GRAY`), aplica fallback natural preenchendo todos os canais com `fill_value`.

- **Ciclo de Vida e Desalocação Automática de Disco (`MMapBuffer`, `ScratchBuffer`, `Image` e `Document`):**
  - **Finalização Automática via `weakref.finalize`:** `MMapBuffer` registra um finalizador desacoplado que executa `file_path.unlink(missing_ok=True)` no exato instante em que o objeto é coletado pelo Garbage Collector do Python, eliminando vazamentos de arquivos temporários (`mmap_<uuid>.raw`) em `/dev/shm` ou tmpfs durante execuções de longa duração.
  - **Proteção de Arquivos de Usuários (`auto_remove`):** A flag `auto_remove` é ativada (`True`) exclusivamente para arquivos temporários gerenciados pelo `anicrop` (`manager_global.workspace_path`). Arquivos abertos via `MMapBuffer.open_existing` ou com caminhos explícitos de persistência fornecidos pelo usuário mantêm `auto_remove=False`, impedindo deleções indesejadas de arquivos externos.
  - **Desalocação Imediata em `ScratchBuffer`:** Ao expandir dimensões ou alternar formato/dtype em `ScratchBuffer._ensure_allocated`, a instância anterior de `self._image` é explicitamente fechada via `close()`, liberando o arquivo em disco imediatamente sem aguardar a passagem do coletor de lixo.
  - **Método `close()` e Gerenciadores de Contexto:** Classes de topo e contêineres (`Image`, `Document`, `Layer`, `GroupLayer`, `EditLayer`, `ScratchBuffer`) expõem o método determinístico `close()` e suporte a context manager (`with Document(...) as doc:`, `with Image(...) as img:`).

- **Checagem Preventiva de Disco e Armazenamento Escalonado (Tiered Storage & Fallback):**
  - **Checagem Preventiva de Espaço (`check_disk_space`):** Antes de alocar qualquer buffer mapeado em disco (`MMapBuffer.from_array`, `MMapBuffer.create_empty`), o motor calcula os bytes necessários mais a margem de segurança configurável (`config.min_disk_headroom`, padrão 128 MB) e valida via `shutil.disk_usage`. Se o espaço for insuficiente, levanta preventivamente um `OSError` claro e detalhado antes que o sistema operacional encerre o processo ou ocorra saturação de disco.
  - **Fallback Escalonado (`/dev/shm` -> disco `/tmp`):** Em `manager_global.get_temp_file_path`, se a memória compartilhada de alta performance (`/dev/shm`) não puder acomodar o tamanho requisitado, o motor transita automaticamente para o armazenamento temporário do sistema de arquivos (`tempfile.gettempdir()`), retornando ao caller um caminho válido sem falhas desnecessárias se o disco possuir espaço livre.
  - **Autolimpeza de Workspaces Órfãos (`_cleanup_stale_workspaces`):** Na inicialização do `ScratchDiskManager`, o diretório base é varrido procurando por pastas temporárias `anicrop_scratch_<pid>_*`. Para cada pasta de um PID inativo (processos finalizados ou mortos via `SIGKILL` / OOM Killer), a árvore é expurgada automaticamente sem deixar arquivos residuais no sistema operacional.
  - **Rollback Imediato em Exceção:** Caso `np.memmap` falhe durante a inicialização (ex: cota excedida), blocos `try ... except BaseException` em `from_array` e `create_empty` removem imediatamente o arquivo parcial criado antes de repassar a exceção.

- **Suporte Nativo a BGR e BGRA e Pipeline Zero-Copy com OpenCV / Aniseek:**
  - **Formatos Nativos de Primeira Classe (`ImageFormat.BGR` e `ImageFormat.BGRA`):** Integrados ao enum com properties `channels`, `has_alpha`, `is_straight_alpha`, `with_alpha`, `without_alpha` e `same_spaces`.
  - **Fábrica `Image.from_bgr` Zero-Copy:** Quando `target_format=None`, auto-detecta matrizes de 3 canais diretamente como `ImageFormat.BGR` e de 4 canais como `ImageFormat.BGRA` sem nenhuma chamada intermediária a `cv2.cvtColor`, compartilhando memória de forma direta (`np.shares_memory is True`).
  - **Extração `img.bgr()` Zero-Copy:** Retorna diretamente o slice de memória fatiado sem conversão nem cópia para formatos `BGR` e `BGRA`.
  - **Invariância Matemática de Blending em Cython:** Como o canal alfa reside no índice 3 (`channel = 3`) tanto em `RGBA` quanto em `BGRA`, o blend normal e substituições (`solid_fill`, `hard_masking`) operam de forma idêntica em buffers BGRA sem necessidade de compilar novos kernels C.
  - **Harmonização Transparente (`harmonize_rendered_image`):** No `blend_rendered_images`, camadas com espaços de cores distintos do destino são harmonizadas antes da fusão. No `GroupLayer`, o buffer intermediário herda dinamicamente a variante com alfa do topo da lista do blend (`fmt.with_alpha`), prevenindo contaminações cromáticas e mantendo o pipeline BGRA 100% nativo.
  - **Backends de I/O Adaptados:** `OpenCVBackend.write` grava buffers BGR e BGRA diretamente sem conversão; `PyvipsBackend.write` converte para RGB/RGBA apenas no instante final da exportação para o pipeline C da `libvips`.

- **Arquitetura de Cache Incremental de Camadas (`LayerCache` & Protocolo `Cacheable`):**
  - **Aceleração Sequencial Extrema:** Atinge de **$9.6\times$ a $10.5\times$ de speedup** em animações e loops de re-renderização (elevando o throughput de ~12 FPS para 94 a 133 FPS no benchmark oficial).
  - **Invalidação Inteligente na Submatriz $2 \times 2$ Afim:** A invalidação de `status.baked_warp` avalia estritamente a submatriz linear `[:2, :2]` da matriz afim (`layer.matrix[:2, :2]`). Translações puras (`[:2, 2]`) preservam o warp inalterado e reaproveitam o buffer pré-assado diretamente em $O(1)$ sem re-executar interpolação OpenCV. Rotações e escalas afins acionam novo resampling.
  - **Particionamento Declarativo (`Cacheable`):** Efeitos estáticos que implementam `cache_state()` (ex: `BlurFilter`, `BoundEffect`) têm seus parâmetros monitorados e são pré-assados uma única vez em `status.baked_effects`. Efeitos que não implementam o protocolo continuam executando dinamicamente sobre a cópia do buffer a cada frame, eliminando a classe artificial `DynamicEffect` e inspeções frágeis de bytecode via `dis`.
  - **Invalidação Reativa por Visibilidade:** Alterações em `.visible` de edits invalidam `baked_warp` e `baked_effects`; alterações em `.visible` de efeitos estáticos invalidam cirurgicamente apenas `baked_effects`.
  - **Isolamento Contextual em Patches (`render_patch` & `effective_region`):** Ao renderizar com `view_region`, `effective_region` é injetada no escopo. Camadas cuja interseção com `effective_region` altera o tamanho da camada (`layer.global_region`) não têm seu contexto de cache ativado e renderizam sob demanda, impedindo que recortes parciais contaminem ou invalidem o cache global.
  - **Ciclo de Vida do Background:** O empacotamento de `layer.background` ocorre dinamicamente dentro de `_activate_layer` e é restaurado em `_deactivate_layer`, eliminando flags de estado e mantendo a camada com métodos nativos fora do renderizador.

- **Normalização do Parâmetro `cache: AbstractLayerCache | None = None` em Render e Combine:**
  - **Padronização da API de Renderização:** Métodos de renderização e composição (`render_layer`, `export`, `flatten`, `bake`, `bake_stack`) aceitam explicitamente o parâmetro opcional `cache: AbstractLayerCache | None = None`.
  - **Reaproveitamento de Warp em Fusões:** Permite que operações de renderização pontual ou fusão de camadas utilizem uma instância de cache já aquecida para reutilizar `baked_warp` e evitar recalcular transformações afins idênticas durante composições descendentes.

- **Diagnóstico e Arquitetura de Histórico Completo (Tarefa 30):**
  - **Mapeamento de Lacunas:** Identificação das operações não interceptadas pelo histórico no motor `Combine` (`merge`, `flatten`, `bake`, `bake_stack`), mutações diretas em `GroupLayer` (`remove`, `insert`, `clear`, deleções aninhadas) e perda de proxies de filhos ao restaurar grupos.
  - **Roteamento Declarativo de Contexto (`_CONTEXT_ROUTER`):** Suporte nativo em `BaseHistoryProxy` via `build_context_wrapper` e `resolve_history_context`, permitindo que mutações compostas como `clear()` executem sob transações atômicas (`history.atomic`) sem duplicar métodos concretos de domínio no proxy nem vazar APIs de histórico para o código cliente.
  - **Mutadores de Contêiner e Reordenação (`BaseContainerProxy`):** Suporte declarativo em `_ACTION_ROUTER` para `move_relative`, `move_to_front`, `move_to_back`, `swap`, `reverse`, `__delitem__` e `clear` via `_CONTEXT_ROUTER`, mantendo o proxy 100% puro e sem duplicação de métodos concretos.
  - **Cópia Afim Fluente (`ProxyComposer`):** Método `copy_from` incluído no conjunto `_MUTATING_METHODS` de `ProxyComposer`, permitindo clonar ou copiar postura de transformações matriciais sob histórico.
  - **Remoção Segura de Camadas Aninhadas (`Document.remove`):** Checagem sentinela idiomática `layer.parent is not _NULL_CONTAINER` e preservação estrita de domínio físico vs. histórico reativo.

- **Sistema de Histórico Declarativo, Políticas Unificadas por Escopo e Proxies Dinâmicos (Tarefa 38):**
  - **Política Unificada (`anicrop.history`):** Um único conceito `HistoryPolicy` (`NormalPolicy`, `AtomicPolicy`, `ChainPolicy`, `MergeContinuousPolicy`, `GroupActionPolicy`, `DisabledPolicy`, `ForbiddenPolicy`) com `execute(...)`, usado igualmente no contrato `history_spec()` (`Track(command, policy)`) e nos blocos `with` (`use_policy`, `normal`, `merge_continuous`, `group_action`, `chain`, `disabled`, `atomic`, `transaction`) em qualquer granularidade (global, classe/MRO, instância/objeto ou atributo/método). Zero persistência de overrides, selamento imediato via `GlobalHistory.run()`, `ChainPolicy` sem `__del__`, rollback atômico sob `disabled()` e `undo_empty()`/`redo_empty()` puros.
  - **Núcleo de Comandos Enxuto (`anicrop.command`):** Zero imports do domínio e zero código legado. 5 comandos genéricos (`AttrCommand` com `_UNSET` suportando `None`, `FieldSnapshotCommand.for_fields`, `CollectionCommand`/`.on_attr`, `SliceCommand`, `MacroCommand`) + 3 especialistas (`ReparentCommand` com suporte a `kwargs`, `ContainerOrderCommand` para `reverse(recursive=True)`/vazio, `GeometryCommand`).
  - **Proxies Dinâmicos Unificados (`anicrop.reactive`):** Reduzido de 12 arquivos (`reactive/*` + `proxy.py`) para apenas 3 arquivos (`base.py`, `registry.py`, `__init__.py`) com 2 bases concretas (`HistoryProxy` e `CollectionProxy`) e geração dinâmica `ProxyRegistry.proxy_class_for(cls)` com registro automático em `ABCMeta` ancestrais e zero `if/elif` sobre tipos de política. Classes escalares (`Canvas`, `Effect`, `BlurFilter`, `EditLayer`) mantêm 0 linhas de código de histórico.

- **Hardening de Cache, Renderização Thread-Safe, Multi-Dtype, Precisão e Persistência:**
  - **`LayerCache` via Views Efêmeras (`CachedLayerView` / `CachedGroupView`):** Zero monkeypatch na `Layer` original; `cache.wrap(..., surface=surface)` roda apenas na entrada do render após `freeze_geometry`, mantendo `SceneTraverser` e `render_area` 100% agnósticos ao cache. Invalidação completa por `RenderKey` (zoom da Viewport, moldura/offset do `Layout`, formato, dtype, padding de efeitos e recorte de borda/máscara) e liberação determinística `.close()` de buffers próprios. Contrato documentado de imutabilidade de `EditLayer.image`.
  - **Pipeline de Renderização Thread-Safe:** `ScratchBuffer` herda de `threading.local` (isolamento nativo em C por thread sem boilerplate no `render.py`), `render_area` não muta `layer._opacity_mask` (máscara de oclusão calculada localmente em `SceneTraverser._traverse` usando `frame.targ_region`), e `freeze_geometry` é reentrante/thread-safe via `_freeze_depth` com lock apenas na entrada/saída.
  - **Consistência Multi-Dtype (`uint8`/`uint16`/`float32`) & Precisão:** Helpers centrais (`dtype_max_value`, `opaque_alpha_for_dtype`, `cast_to_dtype`) em `color.py` aplicados em `color.py`, `mask.py` (incluindo `BGR`/`BGRA`/`RGBX`/`PRGBA` e guarda `has_alpha`), `filter.py` (`strength < 1.0`), `io/opencv.py` (JPEG) e todos os fallbacks NumPy de `blend.py`. Kernel Cython `_blend_normal_u8` corrigido para erro `<= 1` em toda a grade 256×256 de alfas e opacidades fracionárias. Álgebra de matrizes 3×3 migrada para `float64` (drift `360x1° < 1e-10`).
  - **Persistência Preguiçosa e Segura (`ScratchDiskManager`):** Inicialização 100% lazy (zero efeito colateral no `import anicrop`), limpeza de workspaces órfãos protegida por lock exclusivo de arquivo (`.anicrop.lock` via `fcntl.flock` / `msvcrt.locking`) e checagem de espaço em `save_array()`.

- **Subsistema de Texto Vetorial (`TextLayer`, `EditText`, `TextPath`) e Transformações `skew`/`perspective`:**
  - **Pipeline Unificado via `AbstractLeafLayer`:** `Layer` e `TextLayer` implementam `AbstractLeafLayer` (`edits`, `format`, `background`). `TextLayer` acopla um adaptador `_TextRenderEdit(EditLayer)` de 1 elemento cujo `get_lod(scale)` rasteriza na escala efetiva da câmera/transformação (nitidez vetorial sem ramificações para `TextLayer` em `render.py` ou `cache.py`).
  - **Modo Dual Auto-Size vs Caixa Fixa:** `TextGeometry` acompanha dinamicamente o tamanho medido de `EditText` (preservado em translações puras); alterações de dimensões (`region`/`size`, `layout.resize_bounds`, `layout.fit`, `content.crop`) passam a aplicar word-wrap e recorte; `layout.fit_content(auto_size=True)` restaura `TextGeometry`.
  - **Texto em Caminho (`anicrop.text_path`):** `ArcPath`, `WavePath` e `BezierPath` com amostragem uniforme por comprimento de arco e alinhamento exato de linha de base (`yoffset` em `PyvipsTextRenderer` e métricas OpenCV em `OpenCVTextRenderer`), integrados a `EditText.path`, `LayerCache` e Undo/Redo.
  - **Cisalhamento e Perspectiva 4-cantos (`anicrop.transform`):** `mat_skew`, `mat_perspective` (`float64`), `is_perspective`, `TSkew` e `TPerspective` em `Composer`/`Transform` com detecção automática de `WarpMode.PERSPECTIVE` em `render_image`, Jacobiano projetivo em `BaseFrame.screen_scale`, assinatura projetiva no `LayerCache` e correção de bounds de `GroupLayer` em `ViewportFrame`.

- **Módulo Puro de Seleção (`anicrop.selection.Selection`):**
  - **Desacoplamento Total:** Opera estritamente sobre `Image` e `Region` (sem dependência de `Layer`, `Document`, `Container` ou `render.py`), expondo `mask` (`GRAY` `uint8`), `region`, `bounds`, `is_empty` e protocolo `Cacheable`.
  - **Criação, Álgebra e Operações Multi-Dtype:** Construtores geométricos (`rect`, `ellipse` com AA analítico, `lasso`) e por imagem (`from_alpha`, `from_magic_wand` via `connectedComponents` em range fixo para 1/3/4 canais, `from_color_range` com `fuzziness`), álgebra (`|`, `&`, `-`, `^`, `invert`, `feather`, `expand`, `contract`, `contours`) e operações sobre `Image` (`extract`, `erase`, `fill`) compatíveis com `uint8`, `uint16` e `float32`.

- **Motor Puro de Pincel (`anicrop.brush`: `Brush`, `BrushStroke`, `StrokePoint`):**
  - **Desacoplamento Total:** Opera estritamente sobre `Image`, `Region` e `Selection` (sem dependência de `Layer`, `Document`, `Container` ou `render.py`), implementando `Cacheable`.
  - **Ponta, Dinâmicas e Importação:** Elipse analítica rotacionável (`hardness`, `roundness`, `angle`, `follow_direction`) com cache LRU, ponta customizada via `tip: Image`, dinâmicas determinísticas via `seed` (`scatter`, `size_jitter`, `angle_jitter`, `opacity_jitter`, pressão), importador puro GIMP Brush v2 (`Brush.from_gbr`) e serialização JSON (`to_dict`/`from_dict`).
  - **Sessão Incremental & Clipping A → B → C:** `BrushStroke` (`begin`/`move`/`preview_image`/`end`) com `dirty_rect`, *residual spacing*, opacidade uniforme por traço (`max` quando `flow=1.0`, acúmulo *airbrush* quando `flow<1.0`), culling/clipping em tempo real contra `clip_region ∩ selection.region` e `paint_into` compatível com `RGBA`/`BGRA` e máscaras `GRAY` multi-dtype.

- **Estilos de Camada (`anicrop.style`) & Padding Escalável por Matriz:**
  - **Efeitos `Cacheable` Puros:** `StrokeEffect` (SDF subpixel via `cv2.distanceTransform` `DIST_L2`/`DIST_MASK_PRECISE` em `StrokePosition.OUTSIDE`/`INSIDE`/`CENTER`, inclusive em `RGB` opaco), `DropShadowEffect` (`offset`, `blur`, `spread` SDF, `knockout`, `global_light=True/False` e arredondamento de 6 casas decimais antes de `ceil` para evitar 1px fantasma em rotações de 90°), `OuterGlowEffect` (halo simétrico no mesmo pipeline) e `GradientOverlayEffect` (`source-atop` preservando alfa/formato/dtype). Zero ramificação em `render.py` (`Layer`, `TextLayer`, `GroupLayer`, `LayerCache` e Undo/Redo reativo nativos).
  - **Padding com `matrix` e Soma Acumulada:** `Effect.get_padding(matrix=None)` com fallback `_call_effect_padding` para efeitos legados; `BoundEffect` repassa `matrix @ self.matrix` (ou `self.matrix` quando `matrix=None`); `EffectStack.get_padding` soma paddings acumulados dos efeitos visíveis; `frame.py` e `cache.py` propagam a matriz ativa; `CacheEffect(padding_effects=...)` evita contagem em dobro quando `baked_effects` substitui efeitos estáticos.
  - **Clipping Explícito em `GroupLayer` (`clips_children`):** `GeometryStrategy.clips_children` separa grupos automáticos (`GroupGeometry`, `False` — união exata das regiões renderizáveis dos filhos sem *over-padding*) de grupos com moldura explícita (`FitGroupGeometry`, `True` — recorta efeitos dos filhos na moldura do grupo).
  - **Cores Centralizadas em `anicrop.color`:** `ColorRGBA`, `ColorLike`, `normalize_color_rgba` e `color_rgba_to_format_float` centralizados e reutilizados por `style.py`, `brush.py` e `selection.py`.

- **Formas Vetoriais e Gradientes (`anicrop.gradient`, `anicrop.shape`, `anicrop.shape_layer`):**
  - **`Gradient` (`Cacheable`):** Fábricas `linear`/`radial`, interpolação `float32`, `render(size, format, dtype)` (`RGBA`/`BGRA`/`PRGBA`/`GRAY_ALPHA`/`RGB`/`BGR`/`GRAY`) e reuso direto em `EditShape.fill` e em `GradientOverlayEffect` (`source-atop` preservando alfa/formato/dtype).
  - **`EditShape` (`Cacheable`) & `ShapeLayer(AbstractLeafLayer)`:** 7 primitivas (`rect`, `rounded_rect`, `circle`, `ellipse`, `polygon`, `star`, `line`) com SDF analítico (`rect`/`rounded_rect`/`circle`/`line`), SDF elíptico normalizado por gradiente (`ellipse`) e superamostragem 2× AA (`polygon`/`star`), plugadas no pipeline via `_ShapeRenderEdit` (cache LRU + `ShapeBuffer` + `get_lod(scale)` quantizado em `[0.1, 8.0]` sem alterações em `render.py` ou `cache.py`), `ShapeGeometry`, `ShapeLayoutStrategy`, `ShapeContentStrategy`, `Document.add_shape`, `clone_shape_layer`/`clone_node`, `rasterize(scale=1.0, dtype=None)` e Undo/Redo (`EditShape` e `Gradient` registrados em `ProxyRegistry`).

- **Ajustes de Cor e Tom (`anicrop.adjustment`):**
  - 9 efeitos puros `Cacheable` com `padding = (0, 0, 0, 0)`, multi-formato (`RGBA`/`BGRA`/`PRGBA`/`RGB`/`BGR`/`GRAY*`) e multi-dtype (`uint8`/`uint16`/`float32`): `BrightnessContrastEffect`, `ExposureEffect`, `HueSaturationEffect`, `LevelsEffect`, `CurvesEffect` (LUT PCHIP cúbica monotônica em NumPy puro), `ColorBalanceEffect`, `SharpenEffect` (Unsharp Mask escalável pela `matrix`), `InvertEffect` e `ThresholdEffect`.
  - **`unpack_channels_float` / `pack_channels_float`** centralizados em `anicrop.color` e compartilhados entre `style.py` e `adjustment.py`.









