# Release Notes — anicrop v0.9.0

> **Versão:** `0.9.0`  
> **Data de Lançamento:** 18 de Dezembro de 2026  
> **Tag Git:** `v0.9.0`

---

## Destaques da Versão (Highlights)

A versão **v0.9.0** consolida uma rodada profunda de simplificação arquitetural, segurança concorrente, consistência multi-dtype e precisão matemática em todo o motor gráfico:

* **Sistema de Histórico Declarativo & Proxies Dinâmicos (`anicrop.history`, `anicrop.reactive`):** Nova arquitetura declarativa baseada em `history_spec()`, políticas unificadas (`HistoryPolicy`) configuráveis por escopo `with` em qualquer granularidade e proxies dinâmicos unificados (`HistoryProxy` / `CollectionProxy`).
* **Cache de Camadas sem Monkeypatch (`CachedLayerView` / `CachedGroupView`):** `LayerCache` agora atua exclusivamente via views efêmeras na entrada da renderização, com invalidação completa por `RenderKey` e liberação determinística `.close()` de buffers próprios.
* **Pipeline de Renderização Thread-Safe:** `ScratchBuffer` thread-local nativo em C (`threading.local`), remoção de mutação de `layer._opacity_mask` no render e `freeze_geometry` reentrante/thread-safe sem lock no hot path.
* **Consistência Multi-Dtype (`uint8`, `uint16`, `float32`) & Precisão:** Remoção de hardcodes `uint8`/`255` em cor, máscaras, filtros, blend e exportação JPEG; precisão `<= 1` no `blend_normal` Cython para alfas baixos e opacidades fracionárias + otimização inline de arredondamento (~1,8× mais rápido); álgebra matricial 3×3 migrada para `float64`.
* **Persistência Lazy & Lock de Arquivo (`ScratchDiskManager`):** Zero efeito colateral no `import anicrop` e proteção de workspaces concorrentes via `.anicrop.lock`.

---

## 1. Histórico Declarativo, Políticas Unificadas e Proxies Dinâmicos

* **`history_spec()` & `Track(command, policy)`:** Cada classe de domínio declara suas exceções de rastreamento de forma enxuta; classes escalares (`Canvas`, `Effect`, `BlurFilter`, `EditLayer`) mantêm zero código de histórico.
* **Política Unificada (`HistoryPolicy`):** `NormalPolicy`, `AtomicPolicy`, `ChainPolicy`, `MergeContinuousPolicy`, `GroupActionPolicy`, `DisabledPolicy` e `ForbiddenPolicy` funcionam de forma simétrica em `history_spec()` e em blocos `with` (`use_policy`, `atomic`, `chain`, `disabled`, etc.) nos escopos global, de classe/MRO, de instância/objeto ou de membro, sem persistência implícita.
* **Proxies Dinâmicos & Comandos Genéricos:** Redução de 12 arquivos legados em `reactive/` + `proxy.py` para 3 arquivos (`base.py`, `registry.py`, `__init__.py`), selamento imediato via `GlobalHistory.run()`, eliminação da dependência de `__del__`, rollback atômico sob `disabled()` e consultas `undo_empty()`/`redo_empty()` sem efeitos colaterais.

---

## 2. `LayerCache` por Views Efêmeras e Invalidação Completa

* **`CachedLayerView` e `CachedGroupView`:** Eliminam o monkeypatch de `Layer._edits`, `Layer._effects` e `Layer.background`; `cache.wrap(..., surface=surface)` roda apenas na entrada de `render_scene`, `render_patch` e `render_layer`, mantendo `SceneTraverser` e `render_area` 100% agnósticos ao cache.
* **Invalidação por `RenderKey`:** Invalida `baked_warp` automaticamente quando mudam `Viewport.zoom`, moldura/offset de `Layout` (`resize_bounds`, `fit`), `layer.format`, `dtype`, padding agregado de efeitos ou recorte contra a borda da superfície/máscara, preservando reuso $O(1)$ em translações puras e *pan* da câmera (166 FPS no benchmark oficial, speedup de **11,7×** a **14,1×**).
* **Padding em Hits Quentes & Liberação Determinística:** `CacheEffect.get_padding()` preserva a expansão de filtros como `BlurFilter` em hits de `baked_effects`, e buffers próprios são fechados deterministicamente via `.close()` em invalidações, `unregister()`, `clear()` e `close()`.

---

## 3. Renderização Thread-Safe e `freeze_geometry` Reentrante

* **`ScratchBuffer(threading.local, AbstractScratchBuffer)`:** Isolamento por thread nativo em C dentro do próprio buffer, com `BaseRenderer.close()` e `clear_render_scratch()`.
* **Culling sem Mutar o Modelo:** `render_area` não grava mais `layer._opacity_mask`; `SceneTraverser._traverse` calcula a máscara de oclusão localmente usando `frame.targ_region` (corrigindo também culling em canvas com origem deslocada) e isola `miniview` por `GroupLayer`.
* **`freeze_geometry` Reentrante e Thread-Safe:** Contador `_freeze_depth` por `GeometryStrategy` com lock apenas na entrada/saída do bloco (`0 -> 1` ativa cache lazy, `1 -> 0` restaura e limpa), sem lock durante o render.

---

## 4. Multi-Dtype, Precisão Cython e Álgebra Matricial `float64`

* **Consistência Multi-Dtype (`uint8`, `uint16`, `float32`):** Helpers centrais (`dtype_max_value`, `opaque_alpha_for_dtype`, `cast_to_dtype`) em `color.py` aplicados em `color.py`, `mask.py` (incluindo suporte a `BGR`/`BGRA`/`RGBX`/`PRGBA` e guarda `has_alpha`), `filter.py` (`strength < 1.0`), `io/opencv.py` (flatten/exportação JPEG) e todos os fallbacks NumPy de `blend.py`.
* **Precisão e Performance em `native/blend.pyx`:**
  * Correção de overflow `uint8` e guarda de contiguidade de strides nos kernels Cython de blend e cor.
  * Pesos inteiros exatos `(w_e, w_b)` e `ae_f` em `float32` no `_blend_normal_u8`, reduzindo o erro máximo Cython vs NumPy na grade exaustiva 256×256 de alfas de até 222 níveis (`op=0.1`) e 43 níveis (`op=0.5`) para **`<= 1`**.
  * Arredondamento inline em `clamp_f_u8` e `clamp_f_u16` eliminando chamadas externas `roundf@PLT`, acelerando `blend_normal RGBA->RGBA (op=0.9)` em **~1,8×** (`1080p`: 30,28 ms → 17,08 ms; `4K`: 123,17 ms → 69,29 ms).
* **Matrizes 3×3 em `float64`:** Primitivas matriciais (`transform.py`, `type.py`, `frame.py`, `layer.py`, `container.py`) promovidas para `float64` (360 rotações acumuladas de 1° com drift `< 1e-10`).

---

## 5. Persistência, I/O, Composição e Correções Gerais

* **`ScratchDiskManager` Lazy & Seguro (`persistence/manager.py`):** Zero I/O no `import anicrop`, limpeza de workspaces órfãos protegida por lock exclusivo de arquivo (`.anicrop.lock` via `fcntl.flock` / `msvcrt.locking`) e validação de espaço em `save_array()`.
* **Segurança de Memória em `MMapBuffer.close()`:** Prevenção de *segfault* em views compartilhadas e ordenação segura de fechamento/remoção compatível com Windows.
* **Composição, Máscaras e Filtros:** Preservação de efeitos, máscara e ROI efetiva ao renderizar/achatar `GroupLayer`; correção de clonagem profunda em `BoundEffect.mask`/`Mask`; correção de dupla translação em `Mask.__copy__` e recorte de máscaras invertidas; preservação do caminho isotrópico 2D em `BlurFilter.apply` sob rotação.
* **I/O, Viewer & Higiene:** Tratamento de JPEG CMYK e bandas 1–2 no `PyvipsBackend`/`VipsStreamingBuffer`; alias `get_backend("pyvips")`; aplicação de `SaveOptions.dpi` no `PyvipsBackend`; correção de `Viewer.show()` com `viewport.size.to_int()`; `Rotation.__add__`/`__sub__` retornando `NotImplemented`; `Makefile clean-ext` limpando `color.c`; `Image.new` evitando zero-fill redundante em `MMapBuffer`.

---

## 6. Qualidade e Cobertura de Testes

* **+340 Novos Testes:** Suíte expandida de 1.462 para **1.802 testes passando** em ~10s (incluindo concorrência multi-thread, paridade exaustiva 256×256 Cython vs NumPy, multi-dtype ponta a ponta, `Viewer` e lock de persistência).
* **Lint & Tipagem:** `ruff check` com 0 erros e `mypy src` com 0 erros em 51 arquivos.
