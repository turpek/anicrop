# Guia de Seleção (`selection.py`)

O módulo `anicrop.selection` implementa a classe `Selection` como um **objeto de valor puro** operando estritamente sobre [`Image`](image.md) e [`Region`](spatial.md) — sem acoplamento a `Layer`, `Document`, `Container` ou `render.py`.

Conceitualmente, uma `Selection` é uma `Region` de formato arbitrário e bordas suaves representada por uma máscara em escala de cinza (`ImageFormat.GRAY`, `uint8`, `0` = fora, `255` = selecionado, `1..254` = transição/*feather*).

---

## 1. Construtores

### Geométricos
- `Selection.empty() -> Selection`: cria uma seleção vazia (`is_empty is True`).
- `Selection.rect(region: Region | tuple[float, float, float, float]) -> Selection`: retângulo sólido (`255`).
- `Selection.ellipse(region, *, antialiased: bool = True) -> Selection`: elipse inscrita com antialiasing analítico opcional.
- `Selection.lasso(points: Sequence[tuple[float, float] | Point], *, antialiased: bool = True) -> Selection`: polígono livre a partir de 3 ou mais vértices.

### Baseados em `Image`
- `Selection.from_alpha(image: Image, region: Region | None = None, *, threshold: int = 0) -> Selection`:
  - Extrai a seleção do canal alfa da imagem (preserva valores suaves `0..255` quando `threshold == 0`, ou binariza com `alpha >= threshold`). Para imagens sem alfa, retorna `Selection.rect(...)`.
- `Selection.from_magic_wand(image: Image, seed: tuple[float, float] | Point, *, region: Region | None = None, tolerance: int = 32, connectivity: int = 4, contiguous: bool = True) -> Selection`:
  - Seleciona pixels por similaridade de cor (distância $L_\infty$ fixa em relação ao pixel semente) em imagens `GRAY`, `RGB`/`BGR` e `RGBA`/`BGRA`. Com `contiguous=True`, restringe ao componente conectado da semente (`4` ou `8` vizinhos).
- `Selection.from_color_range(image: Image, color: int | Sequence[int], *, region: Region | None = None, tolerance: int = 32, fuzziness: float = 0.0) -> Selection`:
  - Seleciona todos os pixels dentro da tolerância da cor alvo, com rampa suave opcional controlada por `fuzziness`.

```python
import anicrop as ac

# Geométricas
sel_ret = ac.Selection.rect((20, 20, 120, 80))
sel_elipse = ac.Selection.ellipse((60, 40, 100, 100))
sel_laco = ac.Selection.lasso([(10, 10), (90, 20), (50, 100)])

# Baseadas em Image (pode ser uma imagem avulsa, render_layer ou doc.render())
sel_wand = ac.Selection.from_magic_wand(doc.render(), seed=(150, 120), tolerance=24)
sel_cor = ac.Selection.from_color_range(img, (255, 0, 0), tolerance=15, fuzziness=25.0)
```

---

## 2. Álgebra Booleana, Refinamento e Contornos

Todas as operações abaixo são puras e retornam uma nova instância de `Selection`:

- **Operações booleanas:**
  - `sel_a | sel_b` (`union`)
  - `sel_a & sel_b` (`intersect`)
  - `sel_a - sel_b` (`subtract`)
  - `sel_a ^ sel_b` (`xor`)
- **Deslocamento e compactação:**
  - `sel + (dx, dy)` / `sel - (dx, dy)` / `sel.translate(dx, dy)`
  - `sel.trim()` — compacta máscara e região à menor `bounds` não-zero
- **Refinamento:**
  - `sel.invert(bounds)` — inverte a seleção dentro dos limites informados (`255 - mask`)
  - `sel.feather(radius)` — suaviza bordas via Gaussian blur expandindo o buffer de forma segura
  - `sel.expand(pixels)` / `sel.contract(pixels)` — dilatação/erosão morfológica elíptica
- **Contornos para UI:**
  - `sel.contours(threshold: int = 128) -> list[np.ndarray]` — retorna contornos `(N, 2)` em coordenadas globais para desenho de *"marching ants"* em interfaces gráficas.

---

## 3. Operações sobre `Image` (Multi-Dtype)

Suportam `uint8`, `uint16` e `float32` preservando Straight Alpha:

### `extract(image: Image, image_region: Region | None = None) -> tuple[Image, Region] | None`
Recorta a interseção entre `image` e a seleção, modulando o canal alfa pela máscara (promove formatos sem alfa para `with_alpha`). Retorna `None` se não houver sobreposição ativa. Ideal tanto para copiar áreas selecionadas quanto para recortar patches/pinceladas.

### `erase(image: Image, image_region: Region | None = None, *, in_place: bool = False) -> Image`
Atenua/zera o canal alfa da imagem nos pixels selecionados (preservando pixels fora da seleção).

### `fill(color: tuple[int, int, int] | tuple[int, int, int, int], *, format: ImageFormat = ImageFormat.RGBA, dtype: Any = np.uint8) -> tuple[Image, Region]`
Gera uma `Image` preenchida com `color` modulada pela máscara da seleção, pronta para uso em `layer.add_edit(...)`.

---

## 4. Integração com `Layer`, `Mask` e `Document`

Por ser pura, a `Selection` compõe diretamente com os demais recursos do motor sem exigir acoplamento no `render.py`:

```python
# 1. Preencher dentro de uma seleção suavizada como EditLayer não-destrutivo
sel = ac.Selection.ellipse((40, 40, 160, 120)).feather(4.0)
fill_img, fill_reg = sel.fill((255, 80, 80, 220))
layer.add_edit(fill_img, fill_reg)

# 2. Converter a seleção na máscara da camada
layer.set_mask(sel.mask, sel.region)

# 3. Amostrar toda a cena composta com Varinha Mágica
selecionado = ac.Selection.from_magic_wand(doc.render(), seed=(120, 100), tolerance=20)
```
