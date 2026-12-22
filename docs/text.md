# Guia de Texto Vetorial e Texto em Caminho (`text.py`, `text_layer.py`, `text_path.py`)

O subsistema de texto do `anicrop` oferece camadas de texto editáveis e paramétricas (`TextLayer`) alimentadas por um modelo de conteúdo desacoplado (`EditText`), curvas paramétricas de texto em caminho (`TextPath`) e renderização vetorial sob demanda integrada **ao mesmo pipeline de `Layer`** (sem ramificações específicas em `render.py`).

---

## 1. Modelo Editável: `EditText` (`anicrop.text.EditText`)

`EditText` concentra o conteúdo textual, a tipografia e o caminho opcional. Ele pode ser manipulado diretamente por uma referência externa ou via `text_layer.edit_text`.

### Parâmetros de Inicialização
- `text` (`str`): Conteúdo textual inicial (padrão `""`).
- `font` (`str`): Família da fonte (padrão `"sans"`).
- `font_file` (`str | Path | None`): Caminho opcional para arquivo `.ttf`/`.otf`.
- `font_size` (`float`): Tamanho da fonte em pontos (deve ser `> 0`, padrão `24.0`).
- `color` (`tuple[int, int, int] | tuple[int, int, int, int]`): Cor RGB ou RGBA 8-bit (normalizada e clampada em `[0, 255]`, padrão `(255, 255, 255, 255)`).
- `bold`, `italic`, `underline`, `strikethrough` (`bool`): Estilos tipográficos.
- `align` (`TextAlign`): Alinhamento horizontal (`TextAlign.LEFT`, `TextAlign.CENTER`, `TextAlign.RIGHT`).
- `line_spacing` (`float`): Espaçamento extra entre linhas em pixels.
- `letter_spacing` (`float`): Espaçamento extra entre caracteres em pixels.
- `path` (`TextPath | None`): Curva paramétrica opcional para posicionar o texto glifo por glifo.

### Métodos de Edição
Todos os métodos abaixo (e todos os setters de propriedades) são rastreados automaticamente sob `Document(history=True)` para Undo/Redo atômico:
- `insert(index: int, value: str) -> None` (suporta índices negativos)
- `delete(start: int, end: int | None = None) -> None`
- `append(value: str) -> None`
- `replace(old: str, new: str, count: int = -1) -> None`
- `clear() -> None`
- `cache_state() -> dict[str, Any]` (implementa o protocolo `Cacheable`)

```python
import anicrop as ac

edit = ac.EditText("Olá", font_size=32, color=(255, 220, 60), bold=True)
edit.append(" mundo!")
edit.insert(0, "★ ")
edit.replace("mundo", "anicrop")
```

---

## 2. Camada de Texto: `TextLayer` (`anicrop.text_layer.TextLayer`)

`TextLayer` herda de `BaseLayer` e `AbstractTextLayer` (via `AbstractLeafLayer`), mantendo a mesma API pública de `Layer` (`region`, `x`, `y`, `layout`, `content`, `transform`, `opacity`, `blend_mode`, `visible`, `name`, `format`, `effects`, `mask`, `set_mask`, `remove_mask`, `close`, `is_renderable`), vinculada a exatamente **1 `EditText`** (sem `add_edit`).

### Criação
```python
# Via EditText externo (mutável a qualquer momento):
edit = ac.EditText("Título", font_size=42, color=(255, 255, 255))
layer = ac.TextLayer(edit, name="titulo")

# Via atalho direto em Document:
doc = ac.Document("Cena", 800, 400, history=True)
titulo = doc.add_text("Anicrop", name="titulo", font_size=48, bold=True)
```

### Modo Dual: Auto-Size (`TextGeometry`) vs Caixa Fixa
1. **Auto-Size (padrão):** `layer.is_auto_size == True`. A `region` acompanha automaticamente o tamanho medido de `EditText`. Translações puras (`layer.region += (dx, dy)`, `layer.x = ...`, `layout.align`, `layout.pin`) preservam o Auto-Size e mantêm a origem movida ao editar o texto.
2. **Caixa Fixa (`LayerGeometry` / `FitGeometry`):** Passar `region`/`size` no construtor, atribuir `layer.region` com novo tamanho, chamar `layout.resize_bounds(...)`, `layout.fit(...)` ou `content.crop(...)` quebra o Auto-Size (`layer.is_auto_size == False`). A largura da moldura passa a guiar o *word-wrap* automático (com largura de saída padronizada igual a `max_width` tanto no `PyvipsTextRenderer` quanto no `OpenCVTextRenderer` para todos os alinhamentos) e o texto excedente é recortado nos limites da caixa.
3. **Ajuste e Restauração:**
   - `layer.layout.fit_content()`: ajusta a caixa fixa à altura/largura efetiva do texto quebrado.
   - `layer.layout.fit_content(auto_size=True)`: restaura `TextGeometry` (volta ao modo Auto-Size).

### Rasterização para `Layer`
```python
# Converte em uma Layer raster independente preservando transform, máscara e efeitos:
raster_layer = titulo.rasterize(scale=2.0, dtype=np.float32)
```

---

## 3. Pipeline Unificado, Zoom Vetorial e `LayerCache`

`TextLayer` expõe um `EditStack` interno de 1 elemento (`_TextRenderEdit(EditLayer)`) cujo método `get_lod(scale)` rasteriza o texto na escala efetiva da câmera/transformação (quantizada para evitar explosão de re-rasterizações) e devolve `(img, local_matrix @ mat_scale(1/s, 1/s))`:

- Sob zoom puro na `Viewport` (ex.: `zoom = 2.0`), `plan.matrix @ m_local` cancela a distorção e aciona o fast-path sem warp, mantendo nitidez vetorial.
- `render.py` processa `Layer` e `TextLayer` de forma idêntica via `AbstractLeafLayer`.
- No `LayerCache`, translações puras reaproveitam `baked_warp` em $O(1)$; qualquer alteração em `EditText` (texto, cor, fonte, tamanho, caminho) ou na largura da caixa fixa invalida o cache automaticamente via `cache_state()`.

---

## 4. Texto em Caminho (`TextPath` — `anicrop.text_path`)

Para posicionar letras ao longo de uma curva mantendo cada glifo sem distorção interna e com alinhamento exato da linha de base:

- **`ArcPath(radius, start_angle=-90.0, clockwise=True, offset=0.0)`**: Arco circular (ex.: topo de brasão com `start_angle=-90, clockwise=True`, ou arco inferior/sorriso com `start_angle=90, clockwise=False`).
- **`WavePath(amplitude=20.0, wavelength=160.0, phase=0.0, offset=0.0)`**: Onda senoidal ("cobrinha") parametrizada por comprimento de arco uniforme.
- **`BezierPath(points, offset=0.0)`**: Curva de Bézier quadrática (3 pontos) ou cúbica (4 pontos) com amostragem uniforme por comprimento de arco e extrapolação suave nas extremidades.

```python
selo = doc.add_text(
    "★ ANICROP ENGINE ★",
    name="selo",
    font_size=26,
    align=ac.TextAlign.CENTER,
    path=ac.ArcPath(radius=120.0, start_angle=-90.0, clockwise=True),
)

# Também pode ser trocado dinamicamente após a criação (com suporte a Undo/Redo):
selo.edit_text.path = ac.WavePath(amplitude=18.0, wavelength=160.0)
```

---

## 5. Motores de Texto (`AbstractTextRenderer`)

- **`PyvipsTextRenderer`** (`"vips"` / `"pyvips"`, padrão quando `libvips` está disponível): renderização nativa em C via Pango + Cairo com Straight Alpha RGBA, escape HTML seguro, `letter_spacing` escalável com o zoom, alinhamento de linha de base via `yoffset` e cache LRU de medições.
- **`OpenCVTextRenderer`** (`"opencv"`, fallback portátil): renderização via OpenCV (fontes vetoriais Hershey — conjunto ASCII; ignora `font`, `font_file` e `letter_spacing` no modo plano) com word-wrap, alinhamento, sublinhado, tachado, multi-dtype e `TextPath`.
- **Observação sobre `TextPath`:** no modo caminho, quebras de linha (`\n`) são convertidas em espaço e `max_width`, `line_spacing`, `underline` e `strikethrough` não se aplicam.

Seleção global ou pontual:
```python
from anicrop.text import set_default_text_renderer

set_default_text_renderer("vips")
layer_cv = ac.TextLayer("Fallback", renderer="opencv")
```
