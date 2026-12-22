# Guia de Pincel e Traços (`brush.py`)

O módulo `anicrop.brush` implementa um motor puro de pincel (`Brush`, `BrushStroke`, `StrokePoint`) operando estritamente sobre [`Image`](image.md), [`Region`](spatial.md) e [`Selection`](selection.md) — sem acoplamento a `Layer`, `Document`, `Container` ou `render.py`.

---

## 1. Pontos de Trajetória: `StrokePoint`

`StrokePoint(x: float, y: float, pressure: float = 1.0)` representa um ponto da trajetória do pincel com pressão normalizada em `[0.0, 1.0]`. Todos os métodos de `Brush` e `BrushStroke` aceitam `StrokePoint`, `Point`, `(x, y)` ou `(x, y, pressure)`.

---

## 2. Configuração e Ponta do Pincel: `Brush`

`Brush` define a ponta, a cor e as dinâmicas por carimbo (implementa `Cacheable`):

### Parâmetros
- `radius` (`float`, padrão `10.0`): raio da ponta em pixels (`> 0`).
- `color` (`tuple[int, int, int] | tuple[int, int, int, int]`): cor RGB ou RGBA 8-bit.
- `hardness` (`float`, `[0.0, 1.0]`, padrão `1.0`): `1.0` = borda nítida com antialiasing; `0.0` = queda suave via smoothstep cúbico.
- `opacity` (`float`, `[0.0, 1.0]`, padrão `1.0`): teto de opacidade uniforme do traço (evita escurecimento nas sobreposições internas do mesmo traço).
- `flow` (`float`, `(0.0, 1.0]`, padrão `1.0`): taxa de deposição por carimbo (`flow < 1.0` gera acúmulo progressivo estilo *airbrush*).
- `spacing` (`float`, `> 0`, padrão `0.25`): espaçamento entre carimbos como fração do diâmetro (`2 * radius`).
- `roundness` (`float`, `(0.0, 1.0]`, padrão `1.0`): achatamento vertical da ponta (ex.: `0.25` para caligrafia).
- `angle` (`float`, padrão `0.0`): rotação fixa da ponta em graus.
- `follow_direction` (`bool`, padrão `False`): soma o ângulo tangente do movimento (`atan2(dy, dx)`) à rotação de cada carimbo.
- `scatter` (`float`, `>= 0.0`, padrão `0.0`): dispersão aleatória dos carimbos (em múltiplos do raio).
- `size_jitter` (`float`, `[0.0, 1.0]`), `angle_jitter` (`float`, `[0.0, 180.0]`), `opacity_jitter` (`float`, `[0.0, 1.0]`): variações aleatórias por carimbo.
- `pressure_size` (`bool`, padrão `True`) / `pressure_opacity` (`bool`, padrão `False`): modulação pela pressão de `StrokePoint`.
- `seed` (`int | None`): semente determinística para reprodutibilidade de `scatter`/`jitter`.
- `tip` (`Image | None`): imagem customizada de ponta (`ImageFormat.GRAY` ou formato com canal alfa).
- `name` (`str`): nome do preset.

### Importação e Serialização
- `Brush.from_gbr(path, *, color=..., opacity=..., flow=..., radius=None, spacing=None, **kwargs) -> Brush`: parser puro de arquivos **GIMP Brush v2 (`.gbr`)** em `GRAY` (1 bpp) e `RGBA` (4 bpp), sem dependências externas.
- `brush.to_dict() -> dict[str, Any]` e `Brush.from_dict(data, *, tip=None) -> Brush`: serialização compatível com JSON; `to_dict()` inclui `"has_tip"` e `from_dict()` levanta `ValueError` caso `has_tip=True` seja desserializado sem fornecer `tip`.

```python
import anicrop as ac

# Pincel caligráfico analítico
caligrafia = ac.Brush(
    name="Caligrafia",
    radius=14.0,
    color=(255, 200, 60),
    roundness=0.28,
    angle=45.0,
    spacing=0.15,
)

# Pincel com ponta importada do GIMP (.gbr) + scatter determinístico
giz = ac.Brush.from_gbr("brushes/chalk.gbr", color=(255, 255, 255), scatter=0.8, seed=42)
```

---

## 3. Sessão Incremental e Recorte Espacial: `BrushStroke`

`BrushStroke` gerencia uma pincelada ponto a ponto (útil para GUIs interativas de 60–240 Hz) ou em lote via `brush.render_stroke(...)`:

- **Recorte espacial em tempo real (`clip_region ∩ selection.region`):** carimbos fora dos limites são descartados antes de alocar buffer, e carimbos na borda são recortados e modulados pela `Selection` (incluindo *feather*).
- **Espaçamento residual (*residual spacing*):** mantém consistência entre movimentos finos (1 px por evento) e saltos longos.
- **Ciclo de vida:**
  - `stroke.begin(point) -> Region | None` — aplica o 1º carimbo e retorna o `dirty_rect`.
  - `stroke.move(point) -> Region | None` — interpola carimbos no segmento e retorna o `dirty_rect`.
  - `stroke.preview_image(format=RGBA, dtype=uint8) -> tuple[Image, Region] | None` — snapshot ao vivo sem encerrar o traço.
  - `stroke.end(point=None, format=RGBA, dtype=uint8) -> tuple[Image, Region] | None` — compacta para o menor retângulo não-zero (ou retorna `None` se nada caiu dentro da área permitida).

```python
sel = ac.Selection.ellipse((40, 40, 160, 120)).feather(3.0)
stroke = caligrafia.begin_stroke((10, 100), clip_region=layer.global_region, selection=sel)
dirty = stroke.move((120, 95))
result = stroke.end((220, 100))

if result is not None:
    stroke_img, stroke_reg = result
    layer.add_edit(stroke_img, stroke_reg, global_matrix=np.identity(3, dtype=np.float64))
```

---

## 4. Pintura Direta em `Image` e Máscaras: `Brush.paint_into`

`brush.paint_into(image, points, *, image_region=None, selection=None, blend_mode=BlendMode.NORMAL, in_place=False) -> Image` aplica o traço diretamente sobre qualquer `Image` (`RGBA`/`BGRA`/`RGB` ou `GRAY`).

Em imagens `ImageFormat.GRAY` (como buffers de `Mask`), a luminância da cor do pincel controla o valor pintado (`(255, 255, 255)` revela a máscara, `(0, 0, 0)` apaga com suavidade controlada por `hardness` e `opacity`):

```python
revelar = ac.Brush(radius=16, color=(255, 255, 255), hardness=0.3)
apagar = ac.Brush(radius=10, color=(0, 0, 0), hardness=0.5)

revelar.paint_into(mask_img, [(20, 40), (140, 40)], in_place=True)
apagar.paint_into(mask_img, [(80, 40)], in_place=True)
```

---

## 5. Sessão Interativa no Documento: `PaintSession` e `ClipContext` (`paint.py`)

O módulo `anicrop.paint` fornece as Peças 1 (`ClipContext`) e 3 (`PaintSession`) que conectam coordenadas de mouse (Canvas ou `Viewport`) ao motor puro `Brush`/`BrushStroke`, sem nenhuma ramificação em `render.py` ou `cache.py`:

- **`PaintTarget`** (`LAYER` | `MASK`): define se a sessão cria um `EditLayer` nos pixels da camada ou pinta diretamente no buffer da `Mask` (disponível também em `ShapeLayer`, `TextLayer` e `GroupLayer` que possuam máscara).
- **`ClipContext.from_layer(layer, *, target, canvas, selection, clip_to_layer)`**:
  - Em `PaintTarget.LAYER`: intersecta `layer.global_region` (e ancestrais `GroupLayer` com `clips_children=True`), `canvas.region` e `selection`; quando a camada ou um grupo ancestral com `clips_children=True` possui rotação/escala/cisalhamento (`has_distortion`), recorta exatamente pelo polígono projetado (`Selection.lasso`).
  - Em `PaintTarget.MASK`: calcula `to_canvas` / `to_stroke` e `brush_scale`, intersecta com os limites da máscara e reprojeta `selection`/`canvas` para o espaço local da máscara.
- **Mapeamento `Viewport`**: `Viewport.view_matrix`, `canvas_to_screen(pt)` e `screen_to_canvas(pt)` traduzem automaticamente eventos de tela em coordenadas de Canvas e projetam o `dirty_rect` retornado para `ViewportRender.render_patch`.
- **Preview ao vivo (`_LiveStrokeEdit`)**: durante `begin`/`move`, um `EditLayer` efêmero com `cache_state()` versionado é anexado diretamente ao alvo bruto (fora do `HistoryProxy`), atualizando o `LayerCache` somente daquela camada e expandindo o `dirty_rect` pelo padding dos efeitos ativos (e grupos ancestrais).
- **Entrega atômica (`commit` / `cancel`)**:
  - `commit()`: remove o preview efêmero e grava **1 único comando** no `GlobalHistory` (`add_edit` em `LAYER` retornando `EditLayer`, ou restauração pré-traço + escrita via `HistoryProxy` da máscara gerando 1 `SliceCommand` em `MASK` e retornando o `dirty_rect` no mesmo espaço de saída — Canvas ou Viewport — de `begin()`/`move()`).
  - `cancel()` / saída de `with doc.paint(...)`: descarta o preview (ou restaura os pixels originais da máscara) com **zero efeitos colaterais** e **0** entradas no histórico.
  - Em `PaintTarget.MASK`, a mistura é sempre calculada sobre o snapshot original do traço, garantindo opacidade uniforme mesmo ao passar ida e volta sobre o mesmo ponto.

```python
import anicrop as ac

doc = ac.Document("Pintura", 400, 300, history=True)
layer = doc.add(ac.Layer(ac.Image.new((200, 150), ac.ImageFormat.RGBA, color=(40, 50, 70, 255)), name="Tela"))
layer.x, layer.y = 100, 75
layer.transform.rotate(-15.0)

brush = ac.Brush(radius=12.0, color=(255, 110, 70), hardness=0.6)
sel = ac.Selection.ellipse(ac.Region.from_rect(120, 90, 160, 120))

# Modo interativo (GUI): preview ao vivo + dirty_rect + 1 Undo no commit()
with doc.paint(layer, brush, selection=sel, blend_mode=ac.BlendMode.OVERLAY) as session:
    dirty = session.begin((140, 150))
    dirty = session.move((240, 140))
    session.commit()

# Atalho one-shot na máscara (descarta se não chamar commit)
layer.set_mask(ac.Image.new((200, 150), ac.ImageFormat.GRAY, color=255), layer.region)
erase = ac.Brush(radius=16.0, color=(0, 0, 0), hardness=0.4)
doc.paint(layer, erase, target=ac.PaintTarget.MASK).stroke([(150, 130), (250, 170)])
```
