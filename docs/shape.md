# Guia de Formas Vetoriais e Gradientes (`anicrop.shape` / `anicrop.shape_layer` / `anicrop.gradient`)

O `anicrop` oferece camadas vetoriais editáveis (`ShapeLayer` + `EditShape`) e gradientes reutilizáveis (`Gradient`) seguindo exatamente o mesmo padrão arquitetural de `TextLayer` + `EditText`: **zero ramificação em `render.py` ou `cache.py`**, nitidez vetorial infinita sob zoom de câmera e suporte nativo a `Layout`, `Content`, `EffectStack`, `LayerCache` e Undo/Redo.

---

## 1. Gradientes (`anicrop.gradient.Gradient`)

`Gradient` é um objeto de dados puro e `Cacheable` reutilizável em **3 contextos**: renderização direta para `Image`, `fill` de `EditShape` e efeito `GradientOverlayEffect`.

```python
from anicrop import Gradient, GradientOverlayEffect, ImageFormat

# Gradiente linear (ângulo em graus: 0° = esquerda -> direita)
bg_grad = Gradient.linear(
    [(0.0, (22, 24, 58)), (0.5, (58, 38, 112)), (1.0, (24, 96, 138))],
    angle=35.0,
)

# Gradiente radial (centro e raio normalizados em [0..1])
orb_grad = Gradient.radial(
    [(0.0, (255, 245, 180, 255)), (1.0, (180, 30, 120, 0))],
    center=(0.5, 0.5),
    radius=0.5,
)

# 1. Renderizar diretamente em Image (multi-formato / multi-dtype)
img = bg_grad.render((800, 600), format=ImageFormat.RGBA)

# 2. Usar como efeito em Layer, TextLayer, ShapeLayer ou GroupLayer
text.effects.add(GradientOverlayEffect(bg_grad, opacity=1.0))
```

Regras:
- Exige ao menos 2 stops `(pos, color)` (posições clampadas em `[0.0, 1.0]` e ordenadas automaticamente).
- `radius` deve ser estritamente positivo (`> 0`).
- Suporta `RGBA`, `BGRA`, `PRGBA`, `GRAY_ALPHA`, `RGB`, `BGR`, `GRAY`, `CMYK*` e dtypes `uint8`, `uint16` e `float32`.

---

## 2. Formas Vetoriais (`anicrop.shape.EditShape`)

`EditShape` armazena a definição paramétrica e `Cacheable` da forma geométrica.

### Fábricas Disponíveis

| Fábrica | Rasterização | Uso típico |
|---|---|---|
| `EditShape.rect(w, h, *, fill=..., stroke_color=..., stroke_width=0)` | SDF analítico | Fundos sólidos/gradientes, molduras |
| `EditShape.rounded_rect(w, h, corner_radius=12, ...)` | SDF analítico (Inigo Quilez) | Cards, botões, badges |
| `EditShape.circle(radius, ...)` | SDF euclidiano exato | Emblemas, avatares, ícones |
| `EditShape.ellipse(w, h, ...)` | SDF elíptico normalizado por gradiente | Óvalos, sombras, badges |
| `EditShape.polygon(points, *, width=None, height=None, ...)` | Superamostragem 2× AA (`cv2.fillPoly`) | Setas, pentágonos, formas livres |
| `EditShape.star(outer_radius, inner_radius=None, points=5, ...)` | Superamostragem 2× AA | Estrelas, selos, destaques |
| `EditShape.line(start, end, *, stroke_color=..., stroke_width=4)` | SDF exato de segmento | Linhas guia, divisórias |

- `fill` aceita **cor RGB/RGBA**, **`Gradient`** ou **`None`** (moldura vazada apenas com contorno).
- Contornos em formas fechadas (`rect`, `rounded_rect`, `ellipse`) são aplicados para dentro da silhueta, preservando exatamente a bounding box `(width, height)`.
- Pode ser renderizado diretamente sem camada: `EditShape.circle(32, fill=(255, 80, 80)).render(scale=2.0)`.

---

## 3. Camada Vetorial (`anicrop.shape_layer.ShapeLayer`)

`ShapeLayer(BaseLayer, AbstractShapeLayer)` integra `EditShape` ao pipeline padrão via adaptador `_ShapeRenderEdit(EditLayer)`:

- **Nitidez vetorial sob zoom:** `get_lod(scale)` rasteriza na escala efetiva da câmera/transformação (quantizada em múltiplos de `0.25` com cache LRU thread-safe).
- **Auto-Size vs Caixa Fixa:** `ShapeGeometry` acompanha automaticamente `edit_shape.size` (`is_auto_size=True`); redimensionamentos explícitos (`region`, `layout.resize_bounds`, `layout.fit`, `content.crop`) fixam a moldura (`LayerGeometry`) e `layout.fit_content(auto_size=True)` restaura o modo automático.
- **Integração completa:**
  - `Document.add_shape(shape, name="...", region=..., opacity=..., blend_mode=..., format=...)`
  - `Layout` (`ShapeLayoutStrategy`: `fit`, `align`, `pin`, `resize_bounds`, `fit_content`)
  - `Content` (`ShapeContentStrategy`: `resize`, `fit`, `flip_x`, `flip_y`, `crop`)
  - `EffectStack` (`StrokeEffect`, `DropShadowEffect`, `OuterGlowEffect`, `GradientOverlayEffect`, `BlurFilter`)
  - `LayerCache` (invalidação automática ao mutar `edit_shape` ou `Gradient`)
  - `Undo/Redo` automático (`EditShape` e `Gradient` registrados em `ProxyRegistry`)
  - Clonagem isolada (`clone_shape_layer` / `clone_node`) e rasterização (`layer.rasterize(scale=1.0) -> Layer`).

```python
import anicrop as ac

doc = ac.Document("demo", 800, 400, bg_color=(24, 28, 36))

# Cor sólida vetorial editável (sem precisar de add_solid separado)
doc.add_shape(ac.EditShape.rect(800, 400, fill=(32, 36, 48)), name="fundo")

# Card com gradiente + contorno + sombra projetada
grad = ac.Gradient.linear([(0.0, (48, 125, 245)), (1.0, (125, 65, 235))], angle=25.0)
card = doc.add_shape(
    ac.EditShape.rounded_rect(260, 140, 22, fill=grad, stroke_color=(255, 255, 255), stroke_width=3),
    name="card",
)
card.layout.align(doc.canvas, anchor_x=0.5, anchor_y=0.5)
card.effects.add(ac.DropShadowEffect(offset=(0, 10), blur=8.0, opacity=0.45))

# Edição não-destrutiva (invalida cache e registra Undo/Redo em Document(history=True))
card.edit_shape.corner_radius = 30.0
```

### Cores Sólidas no `anicrop`

- **Editável/vetorial:** `doc.add_shape(ac.EditShape.rect(w, h, fill=cor))`
- **Raster puro:** `doc.add(ac.Layer(ac.Image.new((w, h), ac.ImageFormat.RGB, color=cor)))`

---

## 4. Referências Relacionadas

- [Guia de Estilos de Camada](style.md)
- [Guia de Texto Vetorial (`TextLayer` / `EditText` / `TextPath`)](text.md)
- [Guia de Cache Incremental (`LayerCache`)](cache.md)
