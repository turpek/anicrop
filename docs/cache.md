# Guia do Sistema de Cache Incremental de Camadas (`anicrop.cache`)

O módulo `anicrop.cache` implementa o motor de cache e aceleração gráfica do `anicrop`, projetado para otimizar renderizações sequenciais contínuas (ex: reprodução de animações, streaming de frames, renderização interativa na Viewport ou nós compostos no motor de animação Anifuse).

O sistema atinge até **$10.5\times$ de aceleração** (elevando taxas de ~12 FPS para 94 a 133 FPS) através de:
- Reuso cirúrgico de buffers pré-assados (*baked warps*) em transformações afins;
- Particionamento declarativo de efeitos estáticos vs. dinâmicos via protocolo `Cacheable`;
- Detecção de mutações através do método estrutural `cache_state()` com rastreamento por referências fracas (`weakref`);
- Snapshots leves de edições locais (`snapshot_edit`), imunes a vazamento de memória e colisões de `id()`;
- Gerenciamento fraco de ciclo de vida (`weakref.WeakKeyDictionary`), liberando buffers automaticamente no Garbage Collector;

---

## 1. Arquitetura Geral do Sistema

```
                  ┌────────────────────────────────────────────────────────┐
                  │                       LayerCache                       │
                  │   - _states: WeakKeyDictionary[Layer, LayerFrameState] │
                  │   - register(layer) / unregister(layer) / clear/close  │
                  │   - wrap(target, effective_region, surface)            │
                  │   - is_dirty(layer, surface) / set_baked(layer, image) │
                  └───────────────────────────┬────────────────────────────┘
                                              │
                         Cria views efêmeras na entrada do render
                                              │
                                              ▼
                  ┌────────────────────────────────────────────────────────┐
                  │          CachedLayerView / CachedGroupView             │
                  │   - Zero monkeypatch na Layer original (thread-safe!)  │
                  │   - Filtra camadas 100% contidas na effective_region   │
                  │   - Valida RenderKey (zoom, moldura, fmt, dtype, pad)  │
                  │   - Expõe apenas edits pendentes sobre o baked_warp    │
                  └───────────────────────────┬────────────────────────────┘
                                              │
                               Durante o pipeline de render
                                              │
                                              ▼
                  ┌────────────────────────────────────────────────────────┐
                  │                    LayerFrameState                     │
                  │   - baked_warp: Image | None (warp afim 2x2)           │
                  │   - baked_effects: Image | None (filtros estáticos)    │
                  │   - matrix_2x2_bytes: bytes | None (memcmp O(1))       │
                  │   - baked_render_key: RenderKey | None                 │
                  │   - baked_effects_snapshot / baked_edits_snapshot      │
                  └────────────────────────────────────────────────────────┘
```

1. **`LayerCache`**: Fachada central e repositório de estados registrados. Utiliza `WeakKeyDictionary` para indexar camadas e libera deterministicamente buffers próprios via `.close()` em invalidações, `unregister()`, `clear()` e `close()`.
2. **`LayerFrameState`**: Contêiner de estado de alta densidade que armazena referências a buffers rasterizados, `RenderKey` e snapshots de primitivos/weakrefs.
3. **`CachedLayerView` / `CachedGroupView`**: Views efêmeras criadas exclusivamente nos pontos de entrada de renderização (`render_scene`, `render_patch`, `render_roi`, `render_layer`) logo após `freeze_geometry`, mantendo `SceneTraverser` e `render_area` 100% agnósticos ao cache e sem jamais mutar `Layer._edits`, `Layer._effects` ou `Layer.background`. Isso permite renderizar a mesma cena concorrentemente em múltiplas threads (ex: `CanvasRender` + `ViewportRender`) cada uma com seu próprio `LayerCache`.

---

## 2. Invalidação de Baixa Latência na Submatriz $2 \times 2$ (Zero-Alloc & Memcmp)

Em gráficos 2D por matrizes homogêneas $3 \times 3$, a transformação espacial é decomposta em duas partes:

$$\mathbf{M} = \begin{bmatrix} a & b & t_x \\ c & d & t_y \\ 0 & 0 & 1 \end{bmatrix}$$

* A **submatriz afim $2 \times 2$** ($\begin{bmatrix} a & b \\ c & d \end{bmatrix}$) define **escala, rotação e cisalhamento (*skew*)**. Qualquer modificação nesses coeficientes altera a geometria do raster e exige reamostragem física dos pixels via OpenCV (`warpAffine`).
* O **vetor de translação** ($\begin{bmatrix} t_x \\ t_y \end{bmatrix}$) apenas desloca a origem geométrica da camada no Canvas.

### Otimização por Comparação Direta de Bytes:

Em loops interativos a 60–120 FPS, utilizar verificações tradicionais do NumPy (`np.allclose` ou `np.array_equal`) introduzia sobrecarga de ~6.500 ns por camada, gerando alocações temporárias no heap.

O `LayerCache` serializa a submatriz $2 \times 2$ para bytes contíguos (`matrix[:2, :2].tobytes()`) e compara diretamente em nível de memória C (`memcmp`):

### Invalidação por `RenderKey` e Submatriz $2 \times 2$:

Além da comparação `memcmp` de `matrix[:2, :2].tobytes()` (~15–105 ns), o cache monitora uma `RenderKey` completa na entrada de `cache.wrap(..., surface=surface)`:
- Dimensões da moldura lógica (`layer.global_region.size`, `layer.control._offset` — cobrindo `layer.layout.resize_bounds` / `fit`);
- Formato e profundidade de bits (`layer.format`, `dtype` do primeiro edit visível);
- Padding agregado de efeitos (`layer._effects.get_padding()`);
- Escala de câmera da `Viewport` (`zoom` / `fit_scale`), tamanho de recorte contra a borda da superfície (ou `viewport.canvas_screen_region` quando `clip_canvas=True`) e máscara ativa;
- Modo de interpolação (`InterpMode`): trocar entre modos (ex.: `LINEAR`/`NEAREST` em interação → `LANCZOS` no frame final) invalida automaticamente `baked_warp` / `baked_effects`.

Assim, translações puras da camada ou *pan* na `Viewport` (mantendo a camada sem recorte variável) reaproveitam o `baked_warp` em $O(1)$, enquanto mudanças de zoom, formato, dtype, interpolação, moldura, `clip_canvas` ou bordas da superfície invalidam e fecham o buffer anterior deterministicamente.

---

## 3. Protocolo Estrutural `Cacheable` e Particionamento de Efeitos

O motor particiona efeitos entre componentes estáticos (que podem ser pré-assados em `baked_effects`) e componentes dinâmicos a cada frame através do protocolo estrutural `Cacheable`:

```python
from typing import Any, Protocol, runtime_checkable

@runtime_checkable
class Cacheable(Protocol):
    """Protocolo estrutural para elementos ou efeitos que expõem estado observável para cache."""

    def cache_state(self) -> dict[str, Any]:
        """Retorna um dicionário contendo os atributos que afetam o resultado visual."""
        ...
```

### Regras de Elegibilidade e Particionamento:
1. **Efeitos Estáticos (`isinstance(effect, Cacheable)`):**
   Classes como `BlurFilter` e `BoundEffect` implementam `cache_state()`, retornando seus atributos visuais puros (`radius_x`, `angle`, `mode`, etc.). Eles são pré-assados uma única vez em `status.baked_effects`.
2. **Efeitos Dinâmicos (Sem `Cacheable`):**
   Qualquer classe herdada de `Effect` que **não** implemente `cache_state()` é tratada como dinâmica por padrão. Não há necessidade de herdar de classes artificiais como `DynamicEffect`:
   ```python
   from anicrop.effect import Effect

   class CorteDeCostura(Effect):
       def apply(self, image: Image, matrix: np.ndarray) -> Image:
           # Executado a cada frame sobre a cópia do buffer em cache
           return processar_pixels_dinamicos(image)
   ```
3. **Cadeia Mista:** Efeitos estáticos posicionados antes do primeiro efeito dinâmico são assados em `status.baked_effects`. Do primeiro efeito dinâmico em diante, a execução ocorre dinamicamente a cada frame.

### Snapshot Seguro e Imunidade a Colisões de Memória:
O `LayerCache` associa internamente uma referência fraca da instância ao snapshot de estado:
```python
snapshot = (weakref.ref(effect), effect.cache_state())
```
Isso garante simultaneamente:
- **Identidade física:** `saved_ref() is current` garante que a troca de instâncias com mesmos atributos invalida o cache, sem risco de reutilização de endereço de memória do CPython (`id()`).
- **Detecção de mutação:** Comparação direta de dicionários `saved_state != effect.cache_state()` detecta qualquer ajuste fino de parâmetros (ex: `blur.radius_x = 10.0`) em nanosegundos.
- **Zero bytecode / `dis`:** Elimina qualquer dependência frágil de opcodes do compilador Python (`LOAD_FAST`, `LOAD_FAST_LOAD_FAST`, etc.).

---

## 4. Snapshots Leves de Edições Locais (`snapshot_edit`) e Contrato de Imutabilidade

Na arquitetura do `anicrop`, um `EditLayer` representa um patch de edição com **imagem (`EditLayer.image`), região e matriz imutáveis por contrato**. Os únicos atributos mutáveis rastreados de um `EditLayer` após sua criação são `visible` e `blend_mode` (expostos via `EditLayer.cache_state()`).

> [!IMPORTANT]
> **Contrato de Imutabilidade de `EditLayer.image`:** Os pixels internos de um `EditLayer` não devem ser mutados *in-place* (ex: `edit.image[...] = ...`) após registrados na camada. Mutações diretas no `ndarray` subjacente não são rastreadas pelo `LayerCache`; para alterar pixels de uma camada em cache, adicione um novo `EditLayer`, substitua o item em `layer.edits` ou chame `cache.clear()`.

```python
def snapshot_edit(edit: EditLayer) -> tuple[ref[EditLayer], dict[str, Any]]:
    return (ref(edit), edit.cache_state())
```

### Mecânica de Operação:
1. **Zero Retenção de Imagens & Imunidade a Colisão:** O snapshot armazena uma referência fraca e o dicionário de estado `(ref(edit), cache_state)`. A referência fraca garante que o descarte de um edit e alocação de outro no mesmo endereço de memória CPython (`id()`) nunca gere falsos positivos.
2. **Renderização Incremental de Edits & Fast-Path:**
   Quando `baked_warp` está assado com $N$ edits, a `CachedLayerView` expõe apenas a fatia excedente (`EditStack(layer._edits[N:])`) durante o render sem alterar `layer._edits`. Em casos de Fast-Path (onde o renderizador não chama `background`), o `CacheEffect` invoca `bg_fn(...)` para mesclar o edit transformado sobre a base pré-assada.
3. **Atualização Atômica no `CacheEffect.apply`:**
   Assim que o `baked_warp` é capturado, `CacheEffect.apply` atualiza `status.baked_edits_snapshot` e `status.baked_render_key`, impedindo mesclagens repetidas em frames subsequentes.
4. **Detecção Instantânea de Undo/Redo:**
   Se a contagem de edits diminuir (`len(layer._edits) < N`), ou se qualquer um dos edits pré-assados tiver sua instância, modo de mesclagem ou visibilidade alterados (`saved_ref() is not current`), o cache detecta a divergência, libera os buffers antigos via `release_all()` e recompõe a base do zero.
5. **Preservação de Padding em Hits Quentes:**
   `CacheEffect.get_padding()` delega para `layer._effects.get_padding()`, garantindo que hits quentes de `baked_effects` preservem a expansão geométrica de filtros como `BlurFilter`.

---

## 5. Gerenciamento Seguro de Ciclo de Vida (`weakref.WeakKeyDictionary`)

Para garantir que o motor possa ser utilizado em processos de longa duração sem vazamentos graduais de memória:

- **Tabela de Estados com Referência Fraca:**
  `LayerCache._states` é implementado como `weakref.WeakKeyDictionary[Layer, LayerFrameState]`.
  Quando uma camada é removida de um contêiner e de todas as referências do aplicativo, sua entrada na tabela e todos os seus buffers assados (`baked_warp`, `baked_effects`) são expurgados automaticamente pelo Garbage Collector.
- **Liberação Determinística (`clear()` / `close()` / `unregister()`):**
  Buffers próprios (`owns_baked_warp=True` e `baked_effects` distintos do warp) têm `.close()` invocado imediatamente ao serem substituídos ou descartados, liberando arquivos `MMapBuffer` sem aguardar o GC. Buffers externos injetados via `set_baked()` mantêm `owns_baked_warp=False` e nunca são fechados pelo cache.

---

## 6. Acesso Seguro e Reativo com Pilhas Especializadas (`NamedStack[T]`)

Para garantir gerenciamento atômico e rastreabilidade total de modificações:

- As coleções internas de edições (`Layer._edits`) e de efeitos (`BaseLayer._effects`) são encapsuladas respectivamente por `EditStack` e `EffectStack` (subclasses de `NamedStack[T]`).
- A propriedade pública `layer.edits` expõe canonicamente `EditStack`, e `layer.effects` expõe canonicamente `EffectStack`.
- O contêiner provê acesso de alta performance sem alocações supérfluas a cada frame, com suporte nativo a indexação por índice (`int`), nome (`str`) e fatiamento (`slice`), além de integração total com o sistema de proxies reativos (`CollectionProxy`).

---

## 7. Isolamento Contextual em Patches (`render_patch` / `render_roi` & `clip_region`)

Ao renderizar recortes parciais através de `render_patch(..., view_region=...)`, o renderizador calcula `roi = clip_region(view_region, self._surface_region(surface))`, delega para a primitiva `render_roi(..., roi)` e repassa `roi` como `effective_region` para `cache.wrap(container, roi, surface=surface, interp=interp, clip_canvas=clip_canvas)`.

### Regra de Preservação de Integridade:
Uma camada só é envolvida em `CachedLayerView` se a interseção com a região efetiva **não alterar o seu tamanho geométrico expandido** no espaço de coordenadas da superfície ativa (espaço de tela para `Viewport`, espaço de Canvas para `Canvas`):

```python
if effective_region is not None:
    layer_bounds, _ = _resolve_layer_bounds_on_surface(raw, surface)
    if not effective_region.overlaps(layer_bounds):
        return target
    if (layer_bounds & effective_region).size != layer_bounds.size:
        # A camada está parcialmente cortada pela borda do patch.
        # Retorna a camada original sem cache!
        return target
```

### Garantias do Mecanismo:
1. **Camadas 100% Contidas no Patch:** Têm o cache ativado normalmente e reaproveitam o `baked_warp`.
2. **Camadas Parcialmente Cortadas:** Renderizam sob demanda através do pipeline nativo sem cache.
3. **Imunidade contra Corrupção:** Uma renderização parcial em patch nunca sobrescreve nem contamina o `baked_warp` de alta resolução gerado para a cena completa.

---

## 8. Injeção Externa de Bakes (`set_baked`)

Para pipelines especialistas (como pré-renderizadores de fundo ou geradores de miniaturas no Anifuse), é possível injetar buffers pré-renderizados diretamente na camada:

```python
cache = LayerCache()
cache.set_baked(layer, imagem_pre_renderizada, matrix=layer.matrix)

# A partir deste ponto, o cache considera a camada pronta e limpa
assert not cache.is_dirty(layer)
```

---

## 9. Pontos de Integração Normalizados

O parâmetro `cache: AbstractLayerCache | None = None` é aceito de maneira uniforme em todos os pontos de renderização e composição do motor:

- **Renderizadores (`BaseRenderer`, `CanvasRender`, `ViewportRender`):**
  - `render_scene(container, surface, ..., cache=cache, dst=None, clear=True)`
  - `render_patch(container, surface, view_region, ..., cache=cache, dst=None, clear=True)`
  - `render_roi(container, surface, roi, ..., cache=cache, dst=None, clear=True)` *(primitiva com `roi` já validado via `clip_region`)*
  - `render_canvas(container, viewport, view_region=None, ..., cache=cache, dst=None, clear=True)` *(em `ViewportRender`, ativa `clip_canvas=True`)*
  - `render_container(container, ..., cache=cache)`
  - `render_layer(layer, ..., cache=cache)`
- **Fachada `Document`:**
  - `doc.render(..., cache=cache)`
  - `doc.preview(viewport, ..., cache=cache)`
  - `doc.export(path, ..., cache=cache)`
- **Composição (`anicrop.composition`):**
  - `flatten(layers, ..., cache=cache)`
  - `LayerComposition.flatten(layers, ..., cache=cache)`
  - `doc.combine.flatten(target, name, ..., cache=cache)`
  - `doc.combine.bake(group, ..., cache=cache)`
  - `doc.combine.bake_stack(..., cache=cache)`

---

## 10. Exemplo Completo de Uso

```python
from anicrop import Canvas, CanvasRender, Image, Layer
from anicrop.cache import LayerCache
from anicrop.filter import BlurFilter

# 1. Cria a camada e o cache
layer = Layer(Image.open("personagem.png"))
blur = BlurFilter(radius=3.0)
layer.effects.add(blur)

cache = LayerCache()
cache.register(layer)

renderer = CanvasRender()
canvas = Canvas(layer.global_region)

# Frame 1: Bake inicial completo (calcula warp afim e efeitos estáticos)
renderer.render_scene([layer], canvas, cache=cache)
assert not cache.is_dirty(layer)

# Frame 2: Apenas translação (Move 50px para a direita)
layer.transform.translate(50, 0)
assert not cache.is_dirty(layer)  # Submatriz 2x2 idêntica (memcmp O(1))

# Frame 2 renderiza instantaneamente reutilizando baked_warp sem reamostragem
renderer.render_scene([layer], canvas, cache=cache)

# Frame 3: Mutação de parâmetro de efeito (detectada via protocolo Cacheable)
blur.radius_x = 8.0
blur.radius_y = 8.0
# Como o padding do blur mudou, baked_warp e baked_effects são recompostos com segurança
renderer.render_scene([layer], canvas, cache=cache)

# Frame 4: Rotação geométrica (Invalida a submatriz 2x2)
layer.transform.rotate(15)
assert cache.is_dirty(layer)  # Bytes divergentes: novo warp afim disparado

renderer.render_scene([layer], canvas, cache=cache)
```

---

## 11. Compatibilidade com Proxies e Sistema de Histórico

Quando a cena é orquestrada através do `Document(history=True)` ou instâncias de proxies dinâmicos (`HistoryProxy`, `CollectionProxy`):
- O `LayerCache` desempacota automaticamente as camadas e contêineres recebidos via `getattr(item, "_target", item)`.
- Como o cache opera apenas criando `CachedLayerView` / `CachedGroupView` efêmeras na entrada do render (sem mutar a camada original), nenhum interceptor de histórico é acionado e nenhum comando fantasma entra no `GlobalHistory`.

---

## 12. `LayerCache` vs `CacheRender` (`ContainerCache`) vs `TiledViewportRender`

Os três mecanismos de cache do `anicrop` têm papéis complementares:
- **`LayerCache` (`anicrop.cache`):** cache **por camada** ideal para **edição com câmera parada** (arrastar/transformar 1 camada, pintar incrementalmente via *delta mode*, ajustar opacidade/efeitos mantendo as demais camadas em cache hit).
- **`CacheRender` + `ContainerCache` (`anicrop.cache_render`):** wrapper de `BaseRenderer` (`ViewportRender` ou `CanvasRender`) que guarda o **buffer composto da cena/Canvas**, apoiado em um `LayerCache` interno ou externo:
  - Na `Viewport`, os 4 métodos (`render_canvas`, `render_scene`, `render_roi` e `render_patch`) compartilham o fluxo projetado invariante a *pan* com tags isoladas (`"canvas"` recortado no Canvas vs. `"scene"` cobrindo a união real das camadas, preservando pixels no pasteboard). Hits usam `np.copyto` / `blend_normal` (~`0,45 ms`).
  - No `CanvasRender`, `render_scene`, `render_roi` e `render_patch` reutilizam o buffer composto do `Canvas` fatiando direto a região pedida.
  - Suporta `reproject=True` em `render_canvas`, `render_scene`, `render_roi` e `render_patch` na `Viewport`: aplica 1 único `warp_affine`/`warp_perspective` por matriz delta ($M_\Delta = T_{-\text{out}} \cdot M_{\text{view}} \cdot M_{\text{cache}}^{-1}$) usando **exatamente o `InterpMode` informado** sem sobrescrever o buffer original do cache (ideal para zoom fluido seguido de `settle()` com `reproject=False`).
  - Respeita `max_bytes` (padrão `64 MB`, calculado por `format.channels * dtype.itemsize`) e faz fallback automático em efeitos dinâmicos (não-`Cacheable`), rotações/skews sem `reproject` ou cenas acima do limite.
- **`TiledViewportRender` (`anicrop.tile`):** cache **de cena por tiles** (`256×256` em LRU) ideal para **pan em zoom alto / imagens gigantes (ex.: 4K)** onde o Canvas projetado inteiro ultrapassaria `max_bytes`. Consulte [docs/viewport.md](viewport.md) para detalhes da API.

```python
from anicrop import CacheRender, ContainerCache, LayerCache, ViewportRender
from anicrop.enums import InterpMode

cache_render = CacheRender(ViewportRender(), cache=ContainerCache())

# Pan exato (~0,45 ms warm)
cache_render.render_canvas(nodes, vp, interp=InterpMode.AREA)

# Zoom interativo usando o interpolador informado sem re-renderizar camadas
cache_render.render_canvas(nodes, vp, interp=InterpMode.LINEAR, reproject=True)

# Settle final nítido (atualiza o ContainerCache)
cache_render.render_canvas(nodes, vp, interp=InterpMode.LANCZOS, reproject=False)
```
