# Guia de Modos de Mesclagem (`blend.py` & `BlendMode`)

O subsistema de mesclagem (`anicrop.blend` e `anicrop.enums.BlendMode`) é o motor responsável pela composição matemática e fusão de pixels entre camadas (`Layer`, `GroupLayer`), patches de edição (`EditLayer`) e buffers de renderização (`CanvasRender`, `ViewportRender`).

---

## 1. Modos de Mesclagem Disponíveis (`BlendMode`)

O enum [`BlendMode`](../src/anicrop/enums.py) define as operações de mistura suportadas pelo motor:

| Modo de Mesclagem | Nome String | Prioridade | Comportamento Principal | Casos de Uso Recomendados |
| :--- | :--- | :--- | :--- | :--- |
| **`BlendMode.NORMAL`** | `"normal"` | Camada Superior | Composição padrão Porter-Duff ($A \text{ over } B$) com interpolação de canal alfa. | Camadas gerais, ilustrações, gráficos com transparência gradual. |
| **`BlendMode.NORMAL_LINEAR`** | `"normal_linear"` | Camada Superior | Composição Porter-Duff calculada no espaço linear de luminosidade (gama corrigido). | Composição de alta fidelidade física que evita escurecimento em bordas translúcidas. |
| **`BlendMode.MULTIPLY`** | `"multiply"` | Múltipla | Multiplica os valores normalizados de cor da base e do overlay ($C = C_{\text{base}} \times C_{\text{overlay}}$). | Sombras, texturização, sobreposição de rascunhos. |
| **`BlendMode.SCREEN`** | `"screen"` | Separável W3C | Multiplica os inversos das cores ($1 - (1 - B)(1 - S)$), clareando sem estourar o preto. | Brilhos suaves, efeitos de luz, feixes e *highlights*. |
| **`BlendMode.OVERLAY`** | `"overlay"` | Separável W3C | Aplica *Multiply* se $B \le 0.5$ e *Screen* se $B > 0.5$ (guiado pela base). | Realce de contraste preservando luzes e sombras da base. |
| **`BlendMode.SOFT_LIGHT`** | `"soft_light"` | Separável W3C | Variante suave de contraste segundo a especificação W3C Compositing (curva cúbica/raiz quadrada). | Gradação sutil de cor, iluminação difusa e acabamento fotográfico. |
| **`BlendMode.HARD_LIGHT`** | `"hard_light"` | Separável W3C | Aplica *Multiply* se $S \le 0.5$ e *Screen* se $S > 0.5$ (guiado pelo overlay). | Contraste intenso, reflexos fortes e texturas dramáticas. |
| **`BlendMode.DARKEN`** | `"darken"` | Separável W3C | Seleciona o menor valor por canal ($\min(B, S)$). | Sombras compostas, limpeza de fundos claros. |
| **`BlendMode.LIGHTEN`** | `"lighten"` | Separável W3C | Seleciona o maior valor por canal ($\max(B, S)$). | Luzes compostas, remoção de fundos pretos. |
| **`BlendMode.COLOR_DODGE`** | `"color_dodge"` | Separável W3C | Clareia intensamente a base dividindo por $(1 - S)$ (com proteção contra divisão por zero). | Efeitos luminosos intensos, *glows* e realces dramáticos. |
| **`BlendMode.COLOR_BURN`** | `"color_burn"` | Separável W3C | Escurece intensamente a base via $1 - (1 - B) / S$ (com proteção contra divisão por zero). | Sombras profundas, alto contraste e saturação nas áreas escuras. |
| **`BlendMode.DIFFERENCE`** | `"difference"` | Separável W3C | Diferença absoluta por canal ($\|B - S\|$). | Comparação de frames, inversão cromática e efeitos psicodélicos. |
| **`BlendMode.ADD`** | `"add"` | Separável W3C | Soma aditiva com saturação em $1.0$ ($\min(1, B + S)$, *Linear Dodge*). | Partículas luminosas, faíscas, exposição aditiva. |
| **`BlendMode.HARD_MASKING`** | `"hard_masking"` | **Top-First** *(Overlay)* | Substituição com limiar: onde o overlay possui $\alpha \ge \text{hard\_mask\_threshold}$ (padrão 128), ele **sobrescreve** a base e fixa $\alpha = 255$. Onde o overlay for transparente ou penumbra fraca ($\alpha < 128$), a base permanece **100% intacta**. | **Stitching de Panoramas com prioridade no topo**, adesivos (*stickers*), marcas d'água, recortes duros (*1-bit alpha*). |
| **`BlendMode.SOLID_FILL`** | `"solid_fill"` | **Base-First** *(Canvas)* | Preenchimento protegido: o canvas consolidado ($\alpha \ge 250$) é **intocável**; o overlay só preenche vazios onde $\alpha \ge \text{solid\_fill\_threshold}$ (padrão 200) e fixa $\alpha = 255$. | **Costura de Panoramas (*Stitching* / Mosaicos com prioridade na base)**, preenchimento de lacunas sem alterar o conteúdo consolidado. |
| **`BlendMode.CLIP`** | `"clip"` | Modulação | Modula o canal alfa da base onde houver transparência e preenche com branco sólido as áreas cortadas de camadas RGB. | Recorte de pixels não-destrutivo (`Content.crop`). |

---

## 2. Comparativo: `HARD_MASKING` vs `SOLID_FILL`

Ambos os modos operam com binarização rápida de pixels (sem o custo de blend alfa fracionário e imunes a franjas de penumbra), porém atendem a direções de prioridade **diferentes**:

```text
HARD_MASKING (Top-First com Proteção de Base):
   [ Novo Overlay (alpha >= hard_mask_threshold) ]  ---> Sobrescreve a base e fixa alpha=255
   [ Novo Overlay (alpha < hard_mask_threshold) ]   ---> Não toca na base! (Base 100% preservada)
   (Ideal quando o frame mais recente tem prioridade sobre o anterior no stitching)

SOLID_FILL (Base-First):
   [ Base Sólida (alpha >= 250) ]  <--- Intocável!
   [ Buracos Transparentes ]        <--- Preenchidos por [ Overlay (alpha >= solid_fill_threshold) ]
   (O que já foi desenhado na base é protegido; o novo frame só preenche lacunas)
```

### Configuração Centralizada de Limiares (`config`)
Tanto `HARD_MASKING` quanto `SOLID_FILL` obtêm seus limiares diretamente do singleton central [`config`](../src/anicrop/config.py), sem alterar a assinatura canônica de blend:

```python
from anicrop import config

# Ajustar limiares globalmente ou dentro de contextos temporários:
config.hard_mask_threshold = 128  # Padrão: 128 [0, 255]
config.solid_fill_threshold = 200  # Padrão: 200 [0, 255]

with config(hard_mask_threshold=160):
    # Renderização utilizando limiar mais restritivo para corte do overlay
    doc.render()
```

### Por que o `HARD_MASKING` e o `SOLID_FILL` eliminam 100% das franjas em panoramas?
Ao rotacionar frames com interpolação contínua (`LANCZOS`, `CUBIC`), as bordas extremas ganham pixels semitransparentes de *antialiasing* ($\alpha \approx 1 \dots 100$).
* No `HARD_MASKING`: a condição $\alpha \ge \text{hard\_mask\_threshold}$ descarta essa penumbra fraca, evitando que ruídos ou bordas transparentes apaguem o frame sólido que já existia na base. Onde o novo frame é sólido, ele substitui a base perfeitamente e fixa $\alpha = 255$.
* No `SOLID_FILL`: o canvas opaco consolidado é bloqueado contra alterações ($\alpha \ge 250$), a penumbra fraca ($\alpha < \text{solid\_fill\_threshold}$) é descartada e os novos pixels válidos recebem $\alpha = 255$ puro, gerando costuras contínuas.

### Tolerância Subpixel e Alinhamento Automático de Bordas
Em transformações contínuas e translações subpixel (ex: $x=10.4, y=20.6$), a projeção de regiões pode gerar variações dimensionais mínimas de $\pm 1\text{px}$ entre o fatiamento fonte e o destino no canvas (ex: $1921 \times 1082$ vs $1921 \times 1083$).
Tanto o kernel Cython nativo quanto as rotinas NumPy do `anicrop.blend` implementam alinhamento pela área de interseção comum (`min(w), min(h)`) com tolerância de até $2\text{px}$, garantindo que loops de renderização em lote rodem com estabilidade contínua sem abortar.


---

## 3. Arquitetura e Aceleração de Performance

O módulo `anicrop.blend` implementa arquitetura híbrida de execução:

```mermaid
flowchart TD
    Call["blend_mode(base, overlay, opacity)"] --> CheckCython{"Extensão Cython Compilada?"}
    CheckCython -- "Sim (_HAS_CY_BLEND)" --> Native["C / Cython SIMD (blend.pyx)<br>• nogil (Zero Python Overhead)<br>• OpenMP Multi-core (prange)<br>• 32-bit Integer Word Loads/Stores"]
    CheckCython -- "Não (Fallback)" --> PureNumPy["NumPy Vectorized (blend.py)<br>• Operações vetorizadas em C puro"]
```

### Características Técnicas do Kernel Cython:
1. **Zero GIL Overhead (`nogil`):** Toda a mesclagem é executada em código de máquina C nativo compilado com `-O3 -fopenmp` (e opcionalmente `-march=native` quando compilado com `ANICROP_NATIVE=1`).
2. **Paralelismo Multi-Core (`OpenMP prange`):** O processamento de linhas da imagem é distribuído entre todos os núcleos da CPU.
3. **Carga e Descarga Vetorial de 32-bit:** Em modos de substituição como `SOLID_FILL` e `HARD_MASKING`, as operações em buffers RGBA lêem e gravam palavras de 32 bits (`uint32_t`) em uma única instrução Assembly (`MOV`), habilitando auto-vetorização AVX2/SSE4 pelo compilador.
4. **Invariância Matemática BGR/BGRA:** Em `RGBA` e `BGRA`, o canal alfa reside identicamente no índice 3 (`channel = 3`). Como as operações de cor são simétricas por canal, a mesclagem `BGRA-over-BGRA` executa o mesmo kernel ultra-otimizado com **zero conversões intermediárias**.
5. **Aritmética Inteira de Ponto Fixo em `MULTIPLY`:** Implementa a equação W3C/Porter-Duff com números inteiros de 32 bits e arredondamento exato via `div255_round` ($out = \frac{term_e \cdot E + term_b \cdot B + term_m \cdot mr}{denom}$), alcançando até **$30.9\times$ de aceleração** sobre o NumPy (~8.6 ms em 1080p) com zero conversões para `float` e paridade numérica exata.
6. **Kernel Unificado `blend_separable` (10 modos W3C):** Todos os 10 modos clássicos separáveis (`SCREEN`, `OVERLAY`, `SOFT_LIGHT`, `HARD_LIGHT`, `DARKEN`, `LIGHTEN`, `COLOR_DODGE`, `COLOR_BURN`, `DIFFERENCE`, `ADD`) compartilham um único kernel paralelo Cython/OpenMP (`nogil`, `prange`) com *fused types* (`uint8`, `uint16`, `float32`), composição Porter-Duff W3C e suporte a 1/2/3/4 canais (inclui conversão RGB→Luma e replicação Gray→RGB). Formatos pré-multiplicados (`PRGBA`), `RGBX` e `dtype`s mistos caem de forma transparente para `_blend_separable_numpy` (respeitando `ANICROP_REQUIRE_NATIVE=1`).

### 3.4. Harmonização Automática de Espaço de Cor (`harmonize_rendered_image`)
A função [`harmonize_rendered_image`](../src/anicrop/blend.py) avalia se a camada ou grupo possui o mesmo espaço de cores do buffer de destino via `image.format.same_spaces(target.format)`:
- **Mesmo espaço (ex: BGR sobre BGRA, ou RGBA sobre RGBA):** Nenhuma conversão é realizada. O blend opera em velocidade nativa direta.
- **Espaços divergentes (ex: camada RGB sobre Canvas BGRA):** A imagem da camada é harmonizada automaticamente para o formato do buffer antes da mistura, prevenindo distorções cromáticas.

---

## 4. Exemplos Práticos de Uso

### 4.1. Definindo o Modo de Mesclagem em uma Camada
```python
from anicrop import Document, Image, ImageFormat, Layer
from anicrop.enums import BlendMode

# Criar camada com modo SOLID_FILL para stitching
layer = Layer(
    Image.open("frame_02.png", format=ImageFormat.RGBA),
    blend_mode=BlendMode.SOLID_FILL,
    name="Frame02",
)

# Ou alterar diretamente na propriedade:
layer.blend_mode = BlendMode.MULTIPLY
```

### 4.2. Usando em Patches Não-Destrutivos (`add_edit`)
```python
# Adiciona um patch que substitui os pixels locais com corte duro (HARD_MASKING)
layer.add_edit(patch_img, patch_region, blend_mode=BlendMode.HARD_MASKING)
```

### 4.3. Usando na Composição e Flatten
```python
from anicrop.composition import flatten
from anicrop.enums import BlendMode, ImageFormat

# Flatten preserva automaticamente o blend_mode da base e o ImageFormat do topo
cena_plana = flatten([fundo, camada_detalhe], name="CenaConsolidada")
```
