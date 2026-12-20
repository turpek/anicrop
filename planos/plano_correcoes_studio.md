# Plano de Correções — Achados via `anicrop-studio`

> **Origem:** Investigação em `anicrop` puro dos achados relatados em `scripts/anicrop-studio/README.md`.
> **Status:** Pendente (nenhum código de produção alterado ainda).

---

## Resumo por Prioridade

| # | Bug / Item | Severidade | Status da Verificação |
|---|---|---|---|
| 1 | `ScratchBuffer` cresce 1,5× em toda troca de `format`/`dtype` (`render_patch` com `GRAY` + `RGBA`) | **Crítica** | Reproduzido + causa raiz confirmada |
| 2 | `render_patch` em zoom `< 1` lança `ValueError` de broadcast (`(15,18,4)` em `(16,18,4)`) | **Alta** | Reproduzido |
| 3 | `ShapeLayer` (e possivelmente `TextLayer`) rasteriza a forma inteira sem recorte pela `Viewport` | **Média / Perf** | Reproduzido (1× e 2×) |
| 4 | `Document.bg_color` não é exibido em `doc.preview(viewport)` | **Baixa / Design** | Confirmado |
| 5 | `doc.preview(viewport)` renderiza conteúdo fora dos limites de `doc.canvas` | **Baixa / Design** | Confirmado |

> **Nota (não é bug):** O pivô relativo `(0.5, 0.5)` do `GroupLayer` segue o contrato coberto por `test_group_layer_integration.py` (centro da região local dos filhos, sem `translate`). O comportamento de `_parent_inverse` ao trocar de grupo também é documentado.

---

## 1. Explosão exponencial de memória no `ScratchBuffer` ao alternar `format` / `dtype`

- **Severidade:** Crítica
- **Arquivo:** `src/anicrop/scratch.py` (`ScratchBuffer._ensure_allocated`, linhas 42–58)
- **Sintoma medido:** Em `render_patch` com uma camada `GRAY` abaixo de uma camada `RGBA` (`zoom = 1.128`), falhou no movimento `i = 11` com:
  `OSError: Espaço insuficiente em disco: a operação requer 4.29 GB (com margem de segurança de 128.0 MB), mas restam apenas 2.83 GB disponíveis em '/dev/shm/anicrop_scratch_...'`
  Após a falha, chamadas subsequentes a `render()` herdam o tamanho gigante enquanto o buffer `threading.local` não for fechado.
- **Causa raiz confirmada:**
  Quando `self._image.format != self._format` ou `self._image.dtype != self._dtype`, `_ensure_allocated` **sempre** recalcula:
  ```python
  new_h = max(h, int(current_h * 1.5))
  new_w = max(w, int(current_w * 1.5))
  ```
  Mesmo que `(w, h)` não tenha aumentado, cada alternância `GRAY ↔ RGBA` multiplica a área por `2,25×`. Em ~11 movimentos (`~22` realocações), o buffer explode para gigabytes.
- **Repro mínimo:**
  ```python
  import numpy as np
  from anicrop import Brush, Document, Image, ImageFormat, Layer, LayerCache, Viewport
  from anicrop.enums import InterpMode

  doc = Document("t", 800, 600, history=True)
  lay = doc.add(Layer(Image.new((800, 600), ImageFormat.RGBA, color=(255, 255, 255, 255)), name="L"))
  vp = Viewport((960, 818), canvas=doc.canvas)
  vp.zoom = 1.128
  vp.layout.pin((400, 300))
  px = ((np.arange(600) // 8) & 1)[:, None] ^ ((np.arange(800) // 8) & 1)[None, :]
  bd = Layer(Image(np.where(px == 0, 255, 214).astype(np.uint8), ImageFormat.GRAY), name="bd")
  cache = LayerCache()
  cache.register(doc.stack)
  cache.register(bd)
  sess = doc.paint(lay, Brush(radius=14, color=(233, 84, 62)), viewport=vp)
  sess.begin(vp.canvas_to_screen((100, 100)))
  for i in range(1, 40):
      d = sess.move(vp.canvas_to_screen((100 + i * 12, 100 + i * 5)))
      if d is not None:
          doc.viewport_render.render_patch([bd, *doc.stack], vp, d, interp=InterpMode.NEAREST, cache=cache)
  ```
- **Direção de correção:**
  - Aplicar o fator de crescimento `1.5×` **apenas** na dimensão que realmente precisou crescer (`new_w = max(w, int(current_w * 1.5)) if w > current_w else current_w`, e o mesmo para `h`), ou resetar `new_w, new_h = w, h` quando houver troca de `format`/`dtype`.
  - Adicionar teste unitário alternando `GRAY ↔ RGBA` (e `uint8 ↔ float32`) 50+ vezes garantindo que o buffer alocado permaneça limitado ao tamanho requisitado.

---

## 2. `ValueError` de broadcast em `render_patch` com zoom `< 1`

- **Severidade:** Alta
- **Área provável:** Cálculo/arredondamento da região suja (`dirty_rect` / `effective_region`) em `src/anicrop/render.py` (`render_patch`) ou `src/anicrop/paint.py`.
- **Sintoma medido:** Com `zoom = 0.5` e apenas uma camada `RGBA`, falhou no movimento `i = 11` com:
  `ValueError: could not broadcast input array from shape (15,18,4) into shape (16,18,4)`
- **Repro mínimo:**
  ```python
  from anicrop import Brush, Document, Image, ImageFormat, Layer, LayerCache, Viewport
  from anicrop.enums import InterpMode

  doc = Document("t", 800, 600, history=True)
  lay = doc.add(Layer(Image.new((800, 600), ImageFormat.RGBA, color=(255, 255, 255, 255)), name="L"))
  vp = Viewport((960, 818), canvas=doc.canvas)
  vp.zoom = 0.5
  vp.layout.pin((400, 300))
  cache = LayerCache()
  cache.register(doc.stack)
  sess = doc.paint(lay, Brush(radius=14, color=(233, 84, 62)), viewport=vp)
  sess.begin(vp.canvas_to_screen((100, 100)))
  for i in range(1, 40):
      d = sess.move(vp.canvas_to_screen((100 + i * 12, 100 + i * 5)))
      if d is not None:
          doc.viewport_render.render_patch(doc.stack, vp, d, interp=InterpMode.NEAREST, cache=cache)
  ```
- **Observação:** Investigar também o relato de diferença de 1 px em zoom fracionário `> 1` com `InterpMode.NEAREST` depois que o item 1 estiver corrigido.
- **Direção de correção:**
  - Garantir arredondamento consistente (mesma origem/comprimento inteiro via `floor`/`ceil` ou alinhamento explícito) entre o patch renderizado e o slice de destino em `render_patch`.
  - Adicionar teste parametrizado em múltiplos zooms (`0.25`, `0.5`, `0.7`, `1.128`, `1.5`, `2.0`) e trajetos.

---

## 3. `ShapeLayer` rasteriza a forma inteira sem recorte pela `Viewport`

- **Severidade:** Média (Performance / Memória)
- **Área:** `src/anicrop/shape_layer.py` (`get_lod` / `_quantize_shape_scale`) e `src/anicrop/text_layer.py` (verificar por analogia).
- **Medição (retângulo `1920×1080` em `Viewport(960, 640)`):**
  - `zoom = 1.0×`: `295.1 ms`, pico `174.1 MB`
  - `zoom = 2.0×`: `1460.0 ms`, pico `704.0 MB`
- **Causa:** `get_lod(scale)` rasteriza toda a extensão da forma na escala efetiva (quantizada até `8×`), independentemente da região visível na `Viewport`.
- **Direção de correção:**
  - Avaliar rasterização por ROI (recorte pela interseção com a região visível da `Viewport`) ou teto adaptativo de orçamento de memória para o LOD vetorial.
  - Medir também `TextLayer` antes de alterar.

---

## 4. `Document.bg_color` não é exibido em `doc.preview(viewport)`

- **Severidade:** Baixa (Decisão de design)
- **Confirmado:** Em `Document("t", 400, 300, bg_color=(255, 0, 0, 255))`:
  - `doc.preview(vp)` no centro do Canvas: `[204, 204, 204, 255]` (`Viewport.bg_color`)
  - `doc.render()` no centro do Canvas: `[255, 0, 0, 255]` (`Document.bg_color`)
- **Direção:** Decidir se `preview()` deve compor o retângulo do `Canvas` com `doc.bg_color` acima de `viewport.bg_color`, ou documentar explicitamente que `bg_color` do `Document` só se aplica ao `render()`/`export()`.

---

## 5. `doc.preview(viewport)` renderiza conteúdo fora de `doc.canvas`

- **Severidade:** Baixa (Decisão de design)
- **Confirmado:** Retângulo transladado para `(-50, 50)`:
  - `doc.preview(vp)` em `(-25, 100)`: `[255, 0, 0, 255]` (visível fora do Canvas)
  - `doc.render().size`: `(400, 300)` (recortado ao tamanho do Canvas)
- **Direção:** Útil como *pasteboard* em editores se combinado com moldura/representação do Canvas na `Viewport` (ver contexto de `Viewport`: `underlays` com xadrez/borda do Canvas + `overlays` no espaço da Viewport). Documentar claramente o comportamento ou oferecer flag opcional de recorte ao Canvas na `Viewport`.
