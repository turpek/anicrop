# Guia Espacial — Primitivas `Point`, `Span` e `Region` (`spatial.py`)

O módulo `anicrop.spatial` fornece as primitivas de geometria bidimensional contínua e cálculos espaciais da biblioteca. Todas as operações espaciais operam internamente em números de ponto flutuante contínuos (`float`), permitindo transformações analíticas exatas e eliminando o erro de quantização (*size drift*). A conversão para o espaço discreto de pixels (`int`) ocorre apenas na fronteira com os buffers de renderização.

---

## 1. `Point` (`anicrop.spatial.Point`)

`Point` é uma `NamedTuple` contínua `(x: float, y: float)` que herda diretamente de `tuple[float, float]`. É utilizada para representar posições, dimensões e vetores espaciais 2D.

### Atributos e Métodos de `Point`
- **Atributos**:
  - `point.x` (`float`): Coordenada X / largura.
  - `point.y` (`float`): Coordenada Y / altura.
- **Acesso por Índice / Desempacotamento**:
  - Totalmente compatível com tuplas: `x, y = point` ou `w, h = region.size`.
- **Igualdade com Tolerância Analítica (`__eq__`)**:
  - Comparações com tuplas/outros pontos utilizam `math.isclose` com tolerância de `1e-4`, evitando discrepâncias por resíduos de ponto flutuante.
- **`to_int(mode: str = 'round') -> tuple[int, int]`**:
  - Converte as coordenadas contínuas para inteiros discretos.
  - Modos suportados: `'round'` (arredondamento padrão), `'floor'` (piso) e `'ceil'` (teto), com tolerância de `1e-9` contra ruído de ponto flutuante em `'floor'`/`'ceil'`.

```python
from anicrop.spatial import Point

p = Point(10.4, 20.8)
print(p.x, p.y)  # 10.4 20.8
print(p.to_int("round"))  # (10, 21)
print(p.to_int("floor"))  # (10, 20)
```

---

## 2. `Span` (`anicrop.spatial.Span`)

`Span` representa um intervalo contínuo unidimensional imutável, definido por uma coordenada inicial `start: float` e um comprimento positivo `length: float`.

### Sobrecargas do Construtor (`__init__`)
- `Span(length: float, /)`: Cria um intervalo com `start=0.0` e o comprimento especificado.
- `Span(start: float, length: float, /)`: Cria um intervalo especificando início e comprimento.

### Propriedades e Métodos de `Span`
- **`@property start -> float`**: Posição inicial do intervalo (suporta coordenadas negativas).
- **`@property length -> float`**: Comprimento do intervalo (deve ser $> 0$).
- **`@property end -> float`**: Posição final (`start + length`).
- **`to_int(mode: str = 'round') -> IntSpan`**: Retorna um `IntSpan` com `start` e `length` inteiros reais (`length >= 1`), discretizados de forma independente (`'round'`, `'floor'`, `'ceil'`). Ideal para posicionar objetos/camadas preservando o tamanho sem *size drift*.
- **`round_out() -> IntSpan`**: Arredonda ambas as bordas para fora (`floor(start)` → `ceil(end)`, com tolerância `1e-9` contra ruído de ponto flutuante), retornando o menor `IntSpan` que engloba 100% do intervalo contínuo. Ideal para *dirty rects*, ROIs de leitura (`warp_patch`) e recortes onde perder 1 px na borda causaria artefato.
- **`to_slice(mode: str = 'round') -> slice`**: Converte o intervalo contínuo em um `slice(start_idx, start_idx + len_idx)` nativo do Python, garantindo que o tamanho fatiado seja exatamente `max(1, round(length))` sem desvios de subpixel.
- **Operadores**:
  - `span + offset` / `span - offset`: Deslocamento puro preservando rigorosamente o `length` original.
  - `span & other`: Interseção global entre intervalos.
  - `span | other`: União mínima envolvente entre intervalos.

---

### `IntSpan` (`anicrop.spatial.IntSpan`)

Subclasse discreta de `Span` que armazena **`start: int`** e **`length: int` (`>= 1`)** reais (rejeita `float`, `bool` e `length <= 0`). É retornada automaticamente por `Span.to_int()`, `Span.round_out()`, `Region.to_int()` e `Region.round_out()` (também exportada em `anicrop`).

- **Fechamento no inteiro:** operações entre `IntSpan` e `int` / `IntSpan` (`+`, `-`, `&`, `|`, `expand`, `shrink`, `replace`, `align` com fator inteiro) permanecem `IntSpan`.
- **Promoção automática:** qualquer operação mista com `float` ou `Span` (`IntSpan + 0.5`, `IntSpan + Span`, `Span + IntSpan`, `IntSpan & Span`, etc.) promove simetricamente para `Span`.
- **Igualdade:** exata entre `IntSpan`s (`int == int`); numérica com tolerância (`math.isclose`) quando comparada a `Span`.
- **`to_int()` / `round_out()`:** retornam `self` (no-op em $O(1)$).
- **`to_slice()`:** retorna `slice(start, start + length)` direto, sem re-arredondar.

```python
from anicrop import IntSpan, Span

s = IntSpan(2, 10)          # start=2 (int), length=10 (int)
assert type(s + 3) is IntSpan
assert type(s + 0.5) is Span
assert type(s + Span(1.0, 4.0)) is Span
assert type(Span(1.0, 4.0) + s) is Span
```


---

## 3. `Region` (`anicrop.spatial.Region[SpanT]`)

`Region` é uma classe imutável (`@dataclass(frozen=True)`) genérica sobre o tipo de intervalo (`Span` ou `IntSpan`) que define uma área retangular 2D por meio dos seus intervalos horizontais (`x: SpanT`) e verticais (`y: SpanT`).

- **Invariante de simetria (`__post_init__`):** ambos os eixos têm sempre o mesmo tipo — ou `Region[IntSpan]` (ambos `IntSpan`), ou `Region[Span]` (ambos `Span`). Se uma operação ou construtor misturar um eixo `IntSpan` com um eixo `Span` (ex.: `discrete + (0.5, 0)` ou `discrete.expand(left=1.5)`), o outro eixo é promovido automaticamente para `Span`.
- **Acesso discreto sem `.to_int()` duplo:** em um `Region[IntSpan]` (obtido via `region.to_int()` ou `region.round_out()`), `size`, `top_left` e `bottom_right` já carregam `int` reais com `max(1, ...)` garantido em `size` — prefira `r = region.to_int(); w, h = r.size` em vez de `region.size.to_int()`.

---

### Mapeamento de Métodos e Propriedades de `Region`

#### `from_size(width: float, height: float) -> Region` *(Class Method)*
- **Descrição**: Cria uma nova `Region` posicionada na origem `(0.0, 0.0)` com as dimensões especificadas.
- **Parâmetros**:
  - `width` (`float`): Largura da região (deve ser $> 0$).
  - `height` (`float`): Altura da região (deve ser $> 0$).
- **Retorno**: `Region` — Região `(0.0, 0.0, width, height)`.

#### `from_rect(x: float, y: float, width: float, height: float) -> Region` *(Class Method)*
- **Descrição**: Cria uma `Region` especificando as coordenadas iniciais `(x, y)` do canto superior esquerdo e o tamanho `(width, height)`.
- **Parâmetros**:
  - `x` (`float`): Posição X inicial.
  - `y` (`float`): Posição Y inicial.
  - `width` (`float`): Largura.
  - `height` (`float`): Altura.
- **Retorno**: `Region` — A instância delimitadora correspondente.

#### `@property size -> Point`
- **Descrição**: Retorna uma instância de `Point(width, height)` contendo a largura e altura da região.
- **Retorno**: `Point` (subtipo de `tuple[float, float]`).

#### `@property top_left -> Point`
- **Descrição**: Retorna uma instância de `Point(x, y)` correspondente às coordenadas do canto superior esquerdo (`x.start`, `y.start`).
- **Retorno**: `Point` (subtipo de `tuple[float, float]`).

#### `@property bottom_right -> Point`
- **Descrição**: Retorna uma instância de `Point(x, y)` correspondente ao canto inferior direito (`x.end`, `y.end`).
- **Retorno**: `Point` (subtipo de `tuple[float, float]`).

#### `@property width -> float` / `@property height -> float`
- **Descrição**: Retorna a largura (`x.length`) ou altura (`y.length`) contínua.
- **Retorno**: `float`.

#### `@property area -> float`
- **Descrição**: Retorna a área total da região (`width * height`).
- **Retorno**: `float`.

---

### Operadores Matemáticos de `Region`

#### Deslocamento / Translação Pura (`+`, `-`, `+=`, `-=`)
- **`region + (dx, dy)` / `region += (dx, dy)`**: Desloca a posição `(x, y)` da região preservando rigorosamente as suas dimensões originais (`width` e `height`).
- **Uso Idiomático**: Ideal para transladar camadas sem acúmulo de erro de arredondamento (*anti-drift*):
  ```python
  layer.region += (150.0, 200.0)  # Desloca a região local em X e Y
  ```
- **Tipos de `offset` aceitos**:
  - `float` / `int`: Desloca X e Y pelo mesmo valor.
  - `tuple[float, float]` / `Point`: Desloca `(dx, dy)`.
  - `Region`: Utiliza as coordenadas `top_left` da outra região como offset.
- **Retorno**: Nova `Region` deslocada preservando as dimensões originais (`size`).

#### União de Regiões (`|`)
- **`region_a | region_b`**: Calcula o menor retângulo delimitador (AABB) que engloba totalmente ambas as regiões.
- **Retorno**: Nova `Region` representando a união global.

#### Interseção Global (`&`)
- **`region_a & region_b`**: Calcula a área comum de sobreposição entre duas regiões nas **coordenadas globais do Canvas**.
- **Retorno**: Nova `Region` com a interseção em coordenadas globais.

---

### Métodos Avançados de Interseção e Geometria

#### `overlaps(other: Region) -> bool`
- **Descrição**: Verifica se a região atual se sobrepõe/interseca com outra região `other`.
- **Retorno**: `bool` — `True` se houver sobreposição em ambos os eixos X e Y.

#### `overlap_with(other: Region) -> Region` *(Interseção Local / Source Slicing)*
- **Descrição**: Calcula a área de interseção **relativa às coordenadas locais da região atual** (`self`). Transforma o topo-esquerdo da região atual em `(0.0, 0.0)`.
- **Uso Principal**: Essencial para fatiamento de matrizes NumPy (`ndarray`), permitindo extrair a sub-região de amostragem original sem desalinhamento de índices: `slice = img_region.overlap_with(canvas_region)`.
- **Retorno**: `Region` — Região relativa ao espaço local de `self`.

#### `align(ref: Region, x_factor: float = 0.5, y_factor: float = 0.5) -> Region`
- **Descrição**: Alinha a região atual em relação a uma região de referência (`ref`), distribuindo o espaço livre (*slack*) com base em âncoras normalizadas de `0.0` a `1.0`.
- **Parâmetros**:
  - `ref` (`Region`): Região de referência para alinhamento.
  - `x_factor` (`float`): `0.0` (esquerda), `0.5` (centro horizontal), `1.0` (direita).
  - `y_factor` (`float`): `0.0` (topo), `0.5` (centro vertical), `1.0` (base).
- **Fórmula Matemática**:
  $$\text{pos}_x = \text{ref.x.start} + \text{x\_factor} \times (\text{ref.width} - \text{self.width})$$
  $$\text{pos}_y = \text{ref.y.start} + \text{y\_factor} \times (\text{ref.height} - \text{self.height})$$
- **Retorno**: Nova `Region` alinhada preservando o tamanho original.

#### `expand(all: float | tuple[float, float] | None = None, *, left: float = 0, right: float = 0, top: float = 0, bottom: float = 0) -> Region`
- **Descrição**: Expande as margens da região para fora pelo deslocamento especificado.
- **Retorno**: Nova `Region` expandida.

#### `shrink(all: float | tuple[float, float] | None = None, *, left: float = 0, right: float = 0, top: float = 0, bottom: float = 0) -> Region`
- **Descrição**: Contrai as margens da região para dentro (garantindo dimensão mínima de 1e-4 e impedindo *drift* de coordenadas).
- **Retorno**: Nova `Region` contraída.

#### `to_int(mode: str = 'round') -> Region[IntSpan]`
- **Descrição**: Converte ambos os Spans X e Y em `IntSpan` (`start` e `length` inteiros reais, com `max(1, ...)`), retornando uma `Region[IntSpan]`. Ideal para ancorar camadas/buffers e obter `size`/`top_left`/`bottom_right` já discretizados.

#### `round_out() -> Region[IntSpan]`
- **Descrição**: Arredonda ambos os eixos X e Y para fora (`floor(start)` → `ceil(end)` com tolerância `1e-9`), retornando a menor `Region[IntSpan]` que engloba totalmente a região contínua. Ideal para *dirty rects*, ROIs de warp e janelas de cobertura de pixels.

#### `to_slice(mode: str = 'round') -> tuple[slice, slice]`
- **Descrição**: Converte a região 2D em uma tupla `(slice_y, slice_x)` para fatiamento matricial direto no NumPy (`array[region.to_slice()]`).
- **Garantia Dimensional**: A altura do slice (`slice_y.stop - slice_y.start`) e a largura (`slice_x.stop - slice_x.start`) casam **exatamente** com `round(region.height)` e `round(region.width)`, eliminando inconsistências subpixel.

---

### Funções Utilitárias

#### `rect_to_region(rect: tuple[float, float, float, float]) -> Region`
- **Descrição**: Converte uma tupla no formato OpenCV/PIL `(x, y, width, height)` em um objeto `Region`.
- **Retorno**: `Region`.

