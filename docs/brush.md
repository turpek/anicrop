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
- `brush.to_dict() -> dict[str, Any]` e `Brush.from_dict(data, *, tip=None) -> Brush`: serialização compatível com JSON.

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
