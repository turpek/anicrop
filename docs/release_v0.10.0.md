# Release Notes — anicrop v0.10.0

> **Versão:** `0.10.0`  
> **Data de Lançamento:** 19 de Dezembro de 2026  
> **Tag Git:** `v0.10.0`

---

## Destaques da Versão (Highlights)

A versão **v0.10.0** entrega os pilares clássicos de um editor gráfico 2D não-destrutivo sobre o motor do `anicrop`, mantendo o pipeline de renderização enxuto e sem acoplamentos desnecessários:

* **Texto Vetorial & Texto em Caminho (`TextLayer`, `EditText`, `TextPath`):** Camadas de texto paramétricas integradas ao mesmo pipeline de renderização via `AbstractLeafLayer` e `_TextRenderEdit`, modo dual Auto-Size (`TextGeometry`) / Caixa Fixa (word-wrap e recorte), renderização Pango/Cairo (`PyvipsTextRenderer`) com fallback `OpenCVTextRenderer` e curvas `ArcPath`, `WavePath` e `BezierPath`.
* **Transformações `skew` e `perspective` (`anicrop.transform`):** Cisalhamento e homografia 4-cantos exata em `float64` (`TSkew`, `TPerspective`), com detecção automática de `WarpMode.PERSPECTIVE` no renderizador, Jacobiano projetivo em `BaseFrame.screen_scale` e invalidação projetiva no `LayerCache`.
* **Módulo Puro de Seleção (`anicrop.selection.Selection`):** Objeto de valor puro sobre `Image` e `Region` com formas geométricas, varinha mágica, intervalo de cor, álgebra booleana (`|`, `&`, `-`, `^`), `feather`, expansão/contração, `contours()` e operações multi-dtype (`extract`, `erase`, `fill`).
* **Motor Puro de Pincel (`anicrop.brush`):** `Brush`, `BrushStroke` e `StrokePoint` com pontas paramétricas analíticas rotacionáveis (cache LRU), pontas customizadas e importação GIMP `.gbr` v2, dinâmicas determinísticas, opacidade uniforme vs `flow`, sessão incremental com `dirty_rect` e clipping em tempo real contra `clip_region ∩ selection`.
* **Estilos de Camada (`anicrop.style`) & Modelo Limpo de Padding/GroupLayer:** `StrokeEffect` (SDF subpixel `OUTSIDE`/`INSIDE`/`CENTER`), `DropShadowEffect` (`offset`, `blur`, `spread`, `knockout`, `global_light`), `OuterGlowEffect`, `Effect.get_padding(matrix=None)` com soma acumulada em `EffectStack`/`CacheEffect`, `GeometryStrategy.clips_children` separando grupos automáticos de grupos com moldura (`FitGroupGeometry`) e utilitários escalares de cor centralizados em `anicrop.color`.

---

## 1. Texto Vetorial & Curvas (`anicrop.text`, `anicrop.text_layer`, `anicrop.text_path`)

* **Pipeline Unificado via `AbstractLeafLayer`:** `Layer` e `TextLayer` compartilham o contrato `edits`/`format`/`background`, sem nenhuma ramificação `isinstance(..., TextLayer)` em `render.py` ou `cache.py`.
* **Modo Dual Auto-Size vs Caixa Fixa:** `TextGeometry` acompanha dinamicamente o tamanho medido de `EditText`; edições explícitas de tamanho ativam word-wrap e recorte; `layout.fit_content(auto_size=True)` restaura o modo automático.
* **Texto em Caminho (`TextPath`):** `ArcPath`, `WavePath` e `BezierPath` com amostragem uniforme por comprimento de arco e alinhamento exato de linha de base (`yoffset` no `PyvipsTextRenderer` e métricas no `OpenCVTextRenderer`).
* **Reatividade & Cache:** Integração nativa com `LayerCache`, clonagem (`clone_text_layer`) e Undo/Redo sob `Document(..., history=True)`.

---

## 2. Transformações `skew` e `perspective` (`anicrop.transform`)

* **`mat_skew` e `mat_perspective` (`float64`):** Solução linear 8×8 exata para homografia de 4 cantos e helper `is_perspective`.
* **API Fluente e Histórico:** Métodos `.skew(...)` e `.perspective(...)` em `ComposerRel`, `ComposerAbs`, `TransformRel` e `TransformAbs` (rastreados em `ChainPolicy`).
* **Integração no Render & Cache:** Despacho automático para `WarpMode.PERSPECTIVE` em `render_image`, Jacobiano projetivo em `BaseFrame.screen_scale` e linha projetiva incluída em `_matrix_distortion_bytes` do `LayerCache`.
* **Correção em `ViewportFrame`:** Bounds de `AbstractGroupLayer` agora projetam `global_region` em vez de `(0, 0, w, h)` e `AbstractGroupLayer` é registrado em `CachedGroupView`.

---

## 3. Seleção Pura (`anicrop.selection.Selection`)

* **Zero Acoplamento:** Opera estritamente sobre `Image` e `Region`, implementando `Cacheable`.
* **Construtores:** `empty`, `rect`, `ellipse` (AA analítico), `lasso`, `from_alpha`, `from_magic_wand` (via `cv2.connectedComponents` em 1/3/4 canais) e `from_color_range` com `fuzziness`.
* **Álgebra e Operações Multi-Dtype:** `|`, `&`, `-`, `^`, `invert`, `feather`, `expand`, `contract`, `translate`, `trim`, `contours()`, e aplicação em `Image` via `extract`, `erase` e `fill` (`uint8`, `uint16`, `float32`).

---

## 4. Motor Puro de Pincel (`anicrop.brush`)

* **Zero Acoplamento:** Opera estritamente sobre `Image`, `Region` e `Selection`, implementando `Cacheable`.
* **Pontas e Dinâmicas:** Ponta analítica elíptica rotacionável (`hardness`, `roundness`, `angle`, `follow_direction`) com cache LRU, ponta customizada (`tip: Image`), importador GIMP Brush v2 (`Brush.from_gbr`), serialização JSON (`to_dict`/`from_dict`) e dinâmicas determinísticas (`seed`, `scatter`, `size_jitter`, `angle_jitter`, `opacity_jitter`, pressão).
* **Sessão Incremental e Pintura:** `BrushStroke` (`begin`/`move`/`preview_image`/`end`) com `dirty_rect`, *residual spacing*, opacidade uniforme vs `flow` (*airbrush*), clipping em tempo real contra `clip_region ∩ selection` e `paint_into` compatível com `RGBA`/`BGRA` e máscaras `GRAY`.

---

## 5. Estilos de Camada (`anicrop.style`) & Padding/GroupLayer

* **`StrokeEffect`:** Contorno anti-aliased por SDF subpixel (`cv2.distanceTransform` `DIST_L2`/`DIST_MASK_PRECISE`) nos modos `StrokePosition.OUTSIDE`, `INSIDE` (inclusive em imagens `RGB` opacas) e `CENTER`.
* **`DropShadowEffect` e `OuterGlowEffect`:** Deslocamento subpixel/exato, `spread` via SDF, desfoque Gaussiano apenas no canal alfa, `knockout`, `global_light=True/False` sob rotação (com arredondamento de 6 casas decimais antes de `ceil` para evitar 1px residual em 90°) e composição *source-over* em `straight alpha`.
* **Padding Escalável e Soma em Pilha:** `Effect.get_padding(matrix=None)` com fallback `_call_effect_padding` para efeitos legados; `BoundEffect` repassa `matrix @ self.matrix`; `EffectStack.get_padding` soma margens dos efeitos visíveis; `CacheEffect(padding_effects=...)` evita contagem em dobro após `baked_effects`.
* **Separação de Clipping em `GroupLayer`:** Propriedade `GeometryStrategy.clips_children` (`False` por padrão em `GroupGeometry` para união exata das regiões renderizáveis dos filhos sem *over-padding*; `True` em `FitGroupGeometry` para moldura explícita que recorta filhos).
* **Cores Centralizadas (`anicrop.color`):** `ColorRGBA`, `ColorLike`, `normalize_color_rgba` e `color_rgba_to_format_float` unificados entre `style.py`, `brush.py` e `selection.py`.

---

## 6. Qualidade e Cobertura de Testes

* **+182 Novos Testes:** Suíte expandida de 1.802 para **1.984 testes passando** em ~14s (cobrindo `TextLayer`, `TextPath`, `skew`/`perspective`, `Selection`, `Brush`/`BrushStroke`, `StrokeEffect`, `DropShadowEffect`, `OuterGlowEffect`, soma de paddings, `clips_children` e regressões visuais).
* **Lint & Tipagem:** `ruff check` com 0 erros e `mypy src` com 0 erros em **58 arquivos**.
