# Guia de Estilos de Camada (`anicrop.style`)

O módulo `anicrop.style` implementa efeitos de estilo não-destrutivos baseados em campos de distância assinalados (SDF) e convolução Gaussiana do canal alfa, todos compatíveis com o contrato `Effect` e o protocolo `Cacheable`:

- **`StrokeEffect`** (`StrokePosition.OUTSIDE`, `INSIDE`, `CENTER`)
- **`DropShadowEffect`** (`offset`, `blur`, `spread`, `knockout`, `global_light`)
- **`OuterGlowEffect`** (`blur`, `spread`, `knockout`)
- **`GradientOverlayEffect`** (`gradient`, `opacity`)

Por serem `Effect`s puros, funcionam de forma idêntica em **`Layer`**, **`TextLayer`**, **`ShapeLayer`** e **`GroupLayer`** — sem nenhuma ramificação em `render.py`.

---

## 1. Integração com o Pipeline

- **Cache Incremental (`LayerCache`):** os 4 estilos implementam `cache_state()`. Quando estáticos, o resultado pós-estilo é assado em `baked_effects` e só é recalculado se algum parâmetro, geometria ou escala mudar.
- **Histórico & Undo/Redo (`Document(..., history=True)`):** mutar propriedades (`stroke.width = 8`, `shadow.offset = (12, 10)`, `glow.color = (...)`) gera deltas reversíveis automaticamente via `HistoryProxy` (`ProxyRegistry`).
- **Padding Sensível à Matriz e Soma em Pilha:**
  - `Effect.get_padding(matrix=None)` escala/rotaciona a margem conforme a matriz ativa (`CanvasFrame`, `ViewportFrame` ou `BoundEffect` com `matrix @ self.matrix`, usando `self.matrix` quando `matrix=None`).
  - `EffectStack.get_padding(matrix=None)` **soma** os paddings dos efeitos visíveis (evitando corte quando um `DropShadowEffect` envolve um `StrokeEffect`).
  - `CacheEffect` rastreia apenas os efeitos já substituídos por `baked_effects` (`padding_effects`), evitando contagem em dobro.
- **Multi-Formato e Multi-Dtype:** cálculos executados internamente em `float32` normalizado `[0, 1]` (*straight alpha*), preservando dtype (`uint8`, `uint16`, `float32`) e formato de entrada (`RGBA`, `BGRA`, `PRGBA`, `GRAY_ALPHA`). `StrokePosition.INSIDE` e `GradientOverlayEffect` preservam formatos opacos (`RGB`/`BGR`/`GRAY`); `StrokePosition.OUTSIDE`/`CENTER`, `DropShadowEffect` e `OuterGlowEffect` promovem formatos sem alfa via `.with_alpha`.
- **Normalização e Conversão Escalar de Cores:** reutilizam `normalize_color_rgba` e `color_rgba_to_format_float` centralizados em `anicrop.color` (sem alocar buffers completos para converter apenas a cor do estilo).

---

## 2. `StrokeEffect` — Contorno Anti-Aliased por SDF

Gera um contorno suave a partir da silhueta do canal alfa usando `cv2.distanceTransform` (`DIST_L2` + `DIST_MASK_PRECISE`) com refinamento subpixel na fronteira `0 < A < 1`:

```python
from anicrop import StrokeEffect, StrokePosition

stroke = StrokeEffect(
    width=4.0,                        # Espessura em pixels (>= 0.0)
    color=(255, 255, 255, 255),       # RGB ou RGBA uint8
    position=StrokePosition.OUTSIDE,  # OUTSIDE | INSIDE | CENTER
    opacity=1.0,                      # Multiplicador [0.0, 1.0]
    visible=True,
    name="StrokeEffect",
)
layer.effects.add(stroke)
```

### Modos de Posição (`StrokePosition`)

| Modo | Comportamento | Composição | Padding (`matrix=None`) |
|---|---|---|---|
| `OUTSIDE` | Expande para fora da silhueta | Camada original sobre contorno (*source-over*) | `ceil(width) + 2` |
| `INSIDE` | Pinta para dentro da silhueta (funciona até em `RGB` opaco) | Contorno restrito ao alfa original (*source-atop*) | `(0, 0, 0, 0)` |
| `CENTER` | Divide metade para fora e metade para dentro (`width / 2`) | Contorno sobre camada original | `ceil(width * 0.5) + 2` |

Com `matrix` informada, o padding e a largura efetiva acompanham a escala da transformação / zoom da `Viewport`.

---

## 3. `DropShadowEffect` — Sombra Projetada

Desloca o canal alfa da camada, expande opcionalmente via SDF (`spread`), aplica desfoque Gaussiano 2D (ou separável 1D em escalas anisotrópicas) apenas no canal alfa e compõe a camada original sobre a sombra:

```python
from anicrop import DropShadowEffect

shadow = DropShadowEffect(
    offset=(8.0, 8.0),          # Deslocamento (dx, dy)
    blur=6.0,                   # Sigma do desfoque Gaussiano (>= 0.0)
    spread=0.0,                 # Expansão suave via SDF antes do blur (>= 0.0)
    color=(0, 0, 0, 255),       # RGB ou RGBA uint8
    opacity=0.6,                # Opacidade [0.0, 1.0]
    knockout=False,             # Se True, recorta a sombra atrás de preenchimentos semitransparentes
    global_light=True,          # True: direção fixa na tela | False: gira com a camada
    visible=True,
    name="DropShadowEffect",
)
layer.effects.add(shadow)
```

### `global_light=True` vs `global_light=False`

- **`global_light=True` (padrão):** a fonte de luz permanece fixa no espaço da cena/tela. Ao rotacionar a camada 90°, a sombra continua caindo na mesma direção `(dx, dy)` (apenas acompanhando a escala uniforme / zoom da `Viewport`).
- **`global_light=False`:** o vetor `offset` é transformado pela submatriz linear 2×2 da camada, girando e escalando junto com o objeto.

O padding é **assimétrico** (`top`, `right`, `bottom`, `left`), acomodando apenas o lado deslocado + `spread` + `3 * blur`, com arredondamento para 6 casas decimais antes de `ceil` para evitar 1px residual em rotações de 90°/180°/270°.

Deslocamentos inteiros usam *fast-path* por fatiamento NumPy (sem borramento bilinear); deslocamentos subpixel usam `cv2.warpAffine(..., flags=cv2.INTER_LINEAR)`.

---

## 4. `OuterGlowEffect` — Brilho Externo

Reaproveita o mesmo pipeline interno de `DropShadowEffect` com `offset=(0.0, 0.0)`, gerando um halo luminoso simétrico ao redor da silhueta:

```python
from anicrop import OuterGlowEffect

glow = OuterGlowEffect(
    blur=8.0,
    spread=1.5,
    color=(0, 220, 255, 255),
    opacity=0.85,
    knockout=False,
    visible=True,
    name="OuterGlowEffect",
)
group.effects.add(glow)
```

O padding é simétrico nos eixos X/Y (`spread_pad + 3 * blur`), escalando automaticamente conforme a matriz ativa.

---

## 5. `GradientOverlayEffect` — Sobreposição de Gradiente

Aplica um `Gradient` (`linear` ou `radial`) em *source-atop* preservando o canal alfa, o formato e o dtype da camada (`padding = (0, 0, 0, 0)`):

```python
from anicrop import Gradient, GradientOverlayEffect

grad = Gradient.linear([(0.0, (0, 220, 255)), (1.0, (140, 80, 255))], angle=45.0)
layer.effects.add(GradientOverlayEffect(grad, opacity=1.0))
```

---

## 6. Empilhamento de Estilos e `BoundEffect`

```python
from anicrop import BoundEffect, DropShadowEffect, StrokeEffect, StrokePosition

# Empilhamento direto: EffectStack soma o padding do contorno + sombra
layer.effects.add(StrokeEffect(width=6.0, color=(255, 255, 255), position=StrokePosition.OUTSIDE))
layer.effects.add(DropShadowEffect(offset=(12.0, 12.0), blur=4.0, opacity=0.7))

# Ancorado via BoundEffect (cancela a escala/rotação original da camada no delta)
layer.effects.add(BoundEffect.from_layer(layer, StrokeEffect(width=4.0, color=(0, 255, 180))))
```

---

## 7. Referências Relacionadas

- [Guia de Formas Vetoriais e Gradientes](shape.md)
- [Guia do Sistema de Efeitos e Filtros](effect.md)
- [Guia de Texto Vetorial (`TextLayer` / `EditText` / `TextPath`)](text.md)
- [Guia de Cache Incremental (`LayerCache`)](cache.md)
