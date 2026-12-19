# anicrop

**anicrop** é um motor gráfico (*engine/core*) em Python para manipulação, composição e edição não-destrutiva de imagens 2D.

Projetado com rigor matemático e precisão geométrica, o motor utiliza uma árvore de camadas baseada no padrão *Composite*, transformações afins 3x3 sem acúmulo de erro (*Size Drift*), sistema modular de I/O acelerado por SIMD via `libvips`, backend híbrido de memória (NumPy / `np.memmap` para imagens gigantes) e pipeline de renderização flexível.

---

## ✨ Principais Recursos

- 🌳 **Gerenciamento Hierárquico de Camadas:** Árvore espacial completa (`LayerStack`, `GroupLayer`, `Layer`, `TextLayer`, `EditLayer`) com cálculo dinâmico de limites e matrizes relativas pai-filho.
- ✍️ **Texto Vetorial & Texto em Caminho (`TextLayer` / `EditText` / `TextPath`):** Camadas de texto paramétricas integradas ao mesmo pipeline de renderização, com modo dual Auto-Size / Caixa Fixa (word-wrap e recorte), renderização nativa via Pango/Cairo (`PyvipsTextRenderer`) com fallback OpenCV, nitidez sob zoom de câmera e curvas `ArcPath`, `WavePath` e `BezierPath`.
- 🔷 **Formas Vetoriais & Gradientes (`ShapeLayer`, `EditShape`, `Gradient`):** 7 primitivas vetoriais anti-aliased (`rect`, `rounded_rect`, `circle`, `ellipse`, `polygon`, `star`, `line`) com SDF analítico / superamostragem 2× AA, preenchimento sólido, `Gradient` (`linear`/`radial`) ou moldura vazada, nitidez sob zoom via `_ShapeRenderEdit`, `ShapeGeometry`, `Layout`/`Content`/`LayerCache` e Undo/Redo automático.
- 📐 **Transformações Espaciais de Alta Precisão (`float64`):** Matrizes 3x3 homogêneas para Rotação, Escala, Cisalhamento (*skew*), Perspectiva 4-cantos e Translação com pivôs arbitrários sem degradação cumulativa.
- 🎨 **Motores Especializados no Documento:**
  - **`doc.layout`**: Enquadramento e alinhamento espacial puro (`fit`, `align`, `resize_bounds`, `fit_content`).
  - **`doc.content`**: Manipulação e corte não-destrutivo de pixels (`crop` via `BlendMode.CLIP`, `resize`, `fit`, `flip_x`, `flip_y`).
  - **`doc.combine`**: Orquestrador de composição e fusão na árvore de camadas (`merge`, `flatten`, `bake`, `bake_stack`).
- ⚡ **I/O Modular:** Decodificação e subamostragem direta (*shrink-on-load*) nativa em C/SIMD via `PyvipsBackend` com fallback transparente para `OpenCVBackend`.
- 💾 **Backend Híbrido & LOD:** Chaveamento transparente de buffers para memória virtual em disco (`np.memmap` / `MMapBuffer`) em imagens de altíssima resolução com pirâmide de nível de detalhe (*Level of Detail*).
- 🎭 **Máscaras e Filtros Anisotrópicos:** Efeitos ancorados à matriz da camada (`BoundEffect`), filtros Gaussianos com fusão de tensores de covariância 2D (`BlurFilter`) e máscaras atômicas.
- ✨ **Estilos de Camada (`StrokeEffect`, `DropShadowEffect`, `OuterGlowEffect`, `GradientOverlayEffect`):** Contorno vetorial anti-aliased por SDF (`OUTSIDE`, `INSIDE`, `CENTER`), sombra projetada com `offset`, `blur`, `spread`, `knockout` e opção `global_light`, brilho externo simétrico e sobreposição de gradiente — integrados ao `EffectStack` com soma de padding escalável por `matrix`, `LayerCache` e Undo/Redo automático.
- 🎚️ **Ajustes de Cor e Tom (`anicrop.adjustment`):** 9 efeitos puros `Cacheable` e multi-dtype (`BrightnessContrastEffect`, `ExposureEffect`, `HueSaturationEffect`, `LevelsEffect`, `CurvesEffect` com LUT PCHIP cúbica monotônica, `ColorBalanceEffect`, `SharpenEffect`, `InvertEffect`, `ThresholdEffect`), com suporte a `BoundEffect` com máscara e Undo/Redo automático.
- 🔀 **Modos de Mesclagem (`BlendMode`):** 16 modos suportados — clássicos W3C (`NORMAL`, `NORMAL_LINEAR`, `MULTIPLY`, `SCREEN`, `OVERLAY`, `SOFT_LIGHT`, `HARD_LIGHT`, `DARKEN`, `LIGHTEN`, `COLOR_DODGE`, `COLOR_BURN`, `DIFFERENCE`, `ADD`) e modos de stitching/recorte (`HARD_MASKING`, `SOLID_FILL`, `CLIP`), com aceleração nativa em Cython/OpenMP multi-dtype (`uint8`/`uint16`/`float32`) e fallback NumPy.
- ✂️ **Seleções Puras (`Selection`):** Máscaras de seleção geométricas (`rect`, `ellipse`, `lasso`) e por pixels (`from_alpha`, `from_magic_wand`, `from_color_range`) com álgebra booleana (`|`, `&`, `-`, `^`), *feather*, expansão/contração, contornos para UI e operações multi-dtype sobre `Image` (`extract`, `erase`, `fill`).
- 🖌️ **Motor de Pincel (`Brush` / `BrushStroke` / `PaintSession`):** Pontas paramétricas analíticas (`hardness`, `roundness`, `angle`, `follow_direction`) e customizadas (`tip: Image`, importador GIMP `.gbr` v2, presets `to_dict`/`from_dict`), dinâmicas determinísticas (`scatter`, `size_jitter`, `angle_jitter`, `opacity_jitter`, pressão), opacidade uniforme por traço, *airbrush* (`flow`), sessão incremental com `dirty_rect`, clipping em tempo real contra `Region`/`Selection`, pintura direta em `RGBA`/`GRAY` (`paint_into`) e sessão interativa no documento (`doc.paint(...)`, `ClipContext`, `PaintTarget.LAYER`/`MASK`) com recorte exato em camadas rotacionadas/grupos, preview ao vivo e Undo atômico.
- ⚡ **Cache Incremental & Protocolo Cacheable:** Otimização para renderização contínua e interativa via `LayerCache`. Reutilização afim de buffers pré-assados (`baked_warp`) em translações puras, particionamento declarativo via protocolo `Cacheable` (com execução incremental de efeitos dinâmicos a cada frame) e ativação contextual segura por `effective_region` em patches.
- 🔄 **Organização Fluida da Pilha:** Métodos declarativos no contêiner (`move_relative`, `move_to_front`, `move_to_back`, `swap`, `reverse`).
- 👁️ **Pipeline de Renderização & Visualizador:** `CanvasRender` para exportações em alta resolução, `ViewportRender` para previews interativos e visualizador OpenCV `Viewer`.

---

## 📦 Instalação

### 1. Dependências do Sistema (Opcional, para aceleração `libvips`)
O backend `PyvipsBackend` utiliza aceleração SIMD nativa em C. O motor faz fallback automático para `OpenCV` se a biblioteca não estiver presente, mas para máxima velocidade de decodificação:

```bash
# Ubuntu / Debian
sudo apt install libvips-dev

# macOS (Homebrew)
brew install vips

# Fedora / Arch Linux
sudo dnf install vips-devel   # Fedora
sudo pacman -S libvips        # Arch
```

### 2. Instalação do Pacote e Extensões Nativas (Cython / OpenMP)
O projeto inclui extensões em Cython (`anicrop.native.blend`) para mesclagem de canais compilada nativamente. Instale o ambiente utilizando [`uv`](https://github.com/astral-sh/uv):

```bash
# Sincroniza o ambiente virtual
uv sync

# Compila as extensões nativas em modo editável
uv pip install -e .
```

Ou utilizando `pip` padrão:
```bash
pip install -e .
```

---

## 🚀 Exemplo Completo de Composição (End-to-End)

O fluxo abaixo demonstra a composição não-destrutiva de uma cena: criando o canvas a partir do background, redimensionando e ancorando elementos via `.content` e `.layout`, achatando camadas (`flatten`), aplicando enquadramento proporcional (`fit_contain`), filtros de profundidade e exportando a imagem final:

```python
from anicrop import Document, ImageFormat, Viewer, Viewport
from anicrop.content import FitContext
from anicrop.filter import BlurFilter

# 1. Abre o Documento herdando as dimensões exatas do background (1376x768)
doc = Document.open("assets/background.jpg", name="Fundo")

# 2. Carrega as camadas: Personagem e Chapéu (no topo)
personagem = doc.load_layer("assets/character.png", name="Personagem")
chapeu = doc.load_layer("assets/hat.png", name="Chapeu")

# 3. Redimensiona o chapéu diretamente via .content da camada
chapeu.content.resize(250, 250)

# 4. Alinha o chapéu no topo da cabeça da personagem diretamente via .layout
chapeu.layout.align(personagem, anchor_x=0.51, anchor_y=-0.07)

# 5. Agrupa o chapéu com a personagem em um grupo não-destrutivo (Merge Down: Chapéu + 1 camada abaixo)
heroina = doc.combine.merge("Chapeu", name="Heroina", count=1)

# 6. Enquadra a heroína proporcionalmente para caber na altura do Canvas (fit_contain)
fit_payload = FitContext(heroina, doc.canvas).fit_contain()
heroina.content.fit(fit_payload)

# 7. Posiciona a heroína no lado direito do cenário diretamente via .layout
heroina.layout.align(doc.canvas, anchor_x=0.85, anchor_y=1.0)

# 8. Profundidade de campo: aplica desfoque suave no fundo
fundo = doc["Fundo"]
fundo.effects.add(BlurFilter(radius=3.0))

# 9. Renderiza a cena e salva no disco
resultado = doc.render(format=ImageFormat.RGBA)
resultado.save("assets/cena_final.png")

# 10. (Opcional) Visualiza interativamente na janela OpenCV
Viewer(doc, Viewport((800, 600), doc.canvas)).show()
```

---

## 🛠️ Motores e Operações Principais

### Hierarquia de Contêineres (`LayerStack` & `GroupLayer`)
A estrutura de cena adota o padrão *Composite*, tratando nós individuais e contêineres uniformemente:
- **`LayerStack`**: Contêiner raiz da árvore de camadas do documento (`doc.stack`). Gerencia a ordem visual de sobreposição (*Z-Order*) e o cálculo do canvas global.
- **`GroupLayer`**: Nó composto que encapsula múltiplas camadas e subgrupos. Permite aplicar transformações espaciais afins, opacidade e modos de mesclagem ao grupo como uma unidade lógica.
- **`Layer`**: Nó folha raster contendo os buffers de imagem, patches de edição (`EditLayer`), máscaras e filtros.
- **`TextLayer`**: Nó folha de texto vetorial/paramétrico vinculado a um `EditText` editável, com modo Auto-Size (`TextGeometry`) ou Caixa Fixa (word-wrap/clipping), suporte a `TextPath` e conversão para raster via `.rasterize()`.

### Texto Vetorial e Curvas (`TextLayer`, `EditText`, `TextPath`)
- `doc.add_text("Olá", font_size=36, color=(255, 220, 60), bold=True)`: Cria uma `TextLayer` em modo Auto-Size (cresce/encolhe automaticamente ao editar `layer.edit_text`).
- `layer.edit_text.append(...)` / `.insert(...)` / `.replace(...)` / `.font_size = ...`: Edição não-destrutiva a qualquer momento, com invalidação automática de `LayerCache` e Undo/Redo sob `Document(history=True)`.
- `layer.edit_text.path = ArcPath(radius=120)` / `WavePath(...)` / `BezierPath(...)`: Posiciona e rotaciona cada glifo ao longo de uma curva mantendo a linha de base e a nitidez vetorial.

### Transformações Matriciais (`layer.transform`)
- `layer.transform.rotate(angle).scale(sx, sy).skew(ax, ay).perspective(corners).translate(dx, dy)`: Encadeamento fluente sobre matrizes 3x3 em `float64`, com detecção automática de `WarpMode.PERSPECTIVE` no renderizador.

### Seleções Puras (`Selection`)
- `Selection.rect(...)` / `.ellipse(...)` / `.lasso(...)` / `.from_alpha(...)` / `.from_magic_wand(...)` / `.from_color_range(...)`: Construção geométrica ou por cor/alfa diretamente sobre `Image` e `Region`.
- `(sel_a | sel_b).feather(4.0).extract(img)` / `.erase(img)` / `.fill(color)`: Álgebra booleana, suavização/morfologia, `contours()` para UI e aplicação multi-dtype sem acoplamento ao pipeline de renderização.

### Pincel e Traços (`Brush` & `BrushStroke`)
- `Brush(radius=12, hardness=0.4, roundness=0.3, angle=45, scatter=0.5, tip=...)` / `Brush.from_gbr("chalk.gbr")`: Configuração de ponta, dinâmicas, importação GIMP `.gbr` v2 e serialização JSON (`to_dict`/`from_dict`).
- `brush.render_stroke(points, clip_region=..., selection=...)` / `BrushStroke.begin/move/end` / `brush.paint_into(img, points)`: Traços em lote ou incrementais (com `dirty_rect`) recortados em tempo real por `Region`/`Selection`, compatíveis com `RGBA`/`BGRA` e máscaras `GRAY`.
- `doc.paint(layer, brush, selection=..., viewport=..., target=PaintTarget.LAYER | PaintTarget.MASK)`: Inicia uma `PaintSession` com `ClipContext` (recorte exato em camadas rotacionadas/grupos/`Selection`/`Canvas`), preview ao vivo via `LayerCache`/`render_patch` (`begin`/`move`), entrega atômica de 1 Undo no `commit()` (ou descarte limpo via `cancel()`/`with`), e atalho one-shot `.stroke(points)`.

### Estilos de Camada (`StrokeEffect`, `DropShadowEffect`, `OuterGlowEffect`, `GradientOverlayEffect`)
- `layer.effects.add(StrokeEffect(width=4.0, color=(255, 255, 255), position=StrokePosition.OUTSIDE))`: Contorno anti-aliased via SDF subpixel compatível com `OUTSIDE`, `INSIDE` (inclusive em imagens `RGB` opacas) e `CENTER`.
- `layer.effects.add(DropShadowEffect(offset=(8, 8), blur=6.0, spread=2.0, opacity=0.65, knockout=False, global_light=True))`: Sombra projetada com direção fixa na tela (`global_light=True`) ou acompanhando a rotação da camada (`global_light=False`).
- `layer.effects.add(OuterGlowEffect(blur=10.0, spread=2.0, color=(0, 220, 255), opacity=0.8))`: Brilho externo simétrico reaproveitável em `Layer`, `TextLayer`, `ShapeLayer` e `GroupLayer`, com soma automática de padding em pilhas de efeitos e cache incremental (`Cacheable`).
- `layer.effects.add(GradientOverlayEffect(Gradient.linear([(0, (0, 220, 255)), (1, (140, 80, 255))])))`: Sobreposição de gradiente em *source-atop* preservando alfa, formato e dtype.

### Formas Vetoriais e Gradientes (`ShapeLayer`, `EditShape`, `Gradient`)
- `doc.add_shape(EditShape.rounded_rect(180, 100, 20, fill=Gradient.linear([(0, (48, 125, 245)), (1, (125, 65, 235))]), stroke_color=(255, 255, 255), stroke_width=3))`: Cria uma camada vetorial editável que se redesenha nítida em qualquer zoom de câmera ou escala.
- `EditShape.rect(...)` / `.rounded_rect(...)` / `.circle(...)` / `.ellipse(...)` / `.polygon(...)` / `.star(...)` / `.line(...)`: Primitivas puras reutilizáveis em `ShapeLayer` ou via `.render(scale=..., format=..., dtype=...)` (com `fill=None` para molduras vazadas).
- `Gradient.linear(stops, angle=0.0)` / `Gradient.radial(stops, center=(0.5, 0.5), radius=0.5)`: Reutilizável como imagem (`grad.render((w, h))`), preenchimento vetorial de `EditShape` ou em `GradientOverlayEffect`.

### Ajustes de Cor e Tom (`anicrop.adjustment`)
- `layer.effects.add(BrightnessContrastEffect(brightness=0.1, contrast=1.25))` / `ExposureEffect(exposure=0.5, gamma=1.1)` / `HueSaturationEffect(hue=30, saturation=0.25)`: Ajustes fotográficos não-destrutivos preservando alfa, formato e dtype (`uint8`/`uint16`/`float32`).
- `layer.effects.add(LevelsEffect(in_black=0.1, in_white=0.9))` / `CurvesEffect(rgb=[(0, 0), (0.25, 0.15), (0.75, 0.85), (1, 1)])` / `ColorBalanceEffect(shadows=..., midtones=..., highlights=...)`: Controle tonal fino com interpolação cúbica monotônica (PCHIP) e balanço de cores por região de luminância.
- `layer.effects.add(SharpenEffect(amount=1.5, radius=1.5))` / `InvertEffect()` / `ThresholdEffect(level=0.5)`: Nitidez (*Unsharp Mask* escalável pela matriz), inversão e binarização.

### Modos de Mesclagem (`BlendMode`)
- Suporta modos clássicos W3C (`SCREEN`, `OVERLAY`, `SOFT_LIGHT`, `HARD_LIGHT`, `DARKEN`, `LIGHTEN`, `COLOR_DODGE`, `COLOR_BURN`, `DIFFERENCE`, `ADD`, `MULTIPLY`, `NORMAL`, `NORMAL_LINEAR`) além de `HARD_MASKING`, `SOLID_FILL` e `CLIP`, com kernel unificado Cython/OpenMP (`blend_separable`) multi-dtype.
- ```python
  layer = Layer(img, blend_mode=BlendMode.OVERLAY)
  layer.add_edit(patch, region, blend_mode=BlendMode.SCREEN)
  group = GroupLayer(name="Efeitos", blend_mode=BlendMode.SOFT_LIGHT)
  ```

### Disposição Espacial e Moldura (`layer.layout` / `doc.layout`)
Opera exclusivamente sobre a moldura lógica e o alinhamento de nós no Espaço Global sem alterar pixels:
- `layer.layout.fit(ref)`: Enquadra a moldura da camada dentro da região de referência mantendo a proporção de aspecto.
- `layer.layout.align(ref, anchor_x=0.5, anchor_y=0.5)`: Alinha a posição global da camada utilizando fatores de ancoragem (suporta interpolação e valores fora de `[0, 1]`).
- `layer.layout.resize_bounds(width, height)`: Redimensiona a moldura lógica mantendo o alinhamento ancorado.

### Manipulação de Pixels e Conteúdo (`layer.content` / `doc.content`)
Operações sobre o conteúdo visual, transformações afins e recortes não-destrutivos:
- `layer.content.crop(regiao)`: Corte não-destrutivo aplicando máscara `EditLayer` com `BlendMode.CLIP`.
- `layer.content.resize(width, height)`: Redimensiona a escala global da imagem mantendo os pixels intactos.
- `layer.content.fit(ref)`: Ajusta a escala e translada a camada para preencher a região de referência.
- `layer.content.flip_x()` / `layer.content.flip_y()`: Espelhamento horizontal e vertical imediato.

### Composição e Fusão (`doc.combine`)
Orquestra a fusão, agrupamento e rasterização na árvore de camadas:
- `doc.combine.merge(alvo, name, count=1)`: Mescla não-destrutivamente a camada `alvo` com até `count` camadas visíveis diretamente abaixo em um novo `GroupLayer`.
- `doc.combine.flatten(alvo, name, count=1)`: Rasteriza e achata a camada `alvo` com até `count` camadas visíveis abaixo em um único `Layer` plano.
- `doc.combine.bake(grupo, name=None)`: Assa todos os nós internos de um `GroupLayer` em uma única camada rasterizada, substituindo o grupo na árvore.
- `doc.combine.bake_stack(name="Final")`: Achata toda a pilha raiz (`doc.stack`) em uma única camada rasterizada no documento.

### Manipulação da Pilha de Camadas (`doc.stack`)
- `doc.stack.move_relative(camada, steps=1)`: Desloca a camada relativamente na pilha (`steps > 0` sobe em direção ao topo; `steps < 0` desce em direção à base).
- `doc.stack.move_to_front(camada)` / `doc.stack.move_to_back(camada)`: Envia diretamente para o topo ou base da pilha.
- `doc.stack.swap(camada_a, camada_b)`: Troca a posição de duas camadas na hierarquia.
- `doc.stack.reverse(recursive=True)`: Inverte a ordem das camadas com suporte opcional a recursão profunda em subgrupos.

### Aceleração e Cache de Camadas (`LayerCache`)
Otimiza renderizações sequenciais contínuas (ex: animações, streaming ou nós reativos do Anifuse):
- **Registro Não-Invasivo:** `cache = LayerCache(); cache.register(layer)` conecta a camada ao sistema reativo de deltas.
- **Invalidação $2\times2$ Inteligente:** Modificações de rotação, escala e cisalhamento na submatriz linear afim (`matrix[:2, :2]`) invalidam o warp; translações puras (`matrix[:2, 2]`) preservam o `baked_warp` intacto e reutilizam o buffer diretamente ($O(1)$).
- **Particionamento Declarativo (`Cacheable`):** Efeitos que implementam o protocolo `Cacheable` (`cache_state()`) têm seus parâmetros monitorados e são pré-assados em `baked_effects`; efeitos dinâmicos sem o protocolo continuam sendo computados a cada frame sobre o buffer em cache.
- **Isolamento em `render_patch`:** Camadas cujo enquadramento é parcialmente cortado pela `effective_region` têm a ativação de cache ignorada e renderizam sob demanda, impedindo contaminação ou descarte do cache global.

---

## 🏛️ Arquitetura do Sistema

```
                    ┌─────────────────────────┐
                    │        Document         │
                    │ (Fachada Principal/API) │
                    └────────────┬────────────┘
         ┌───────────────┬───────┴───────┬───────────────┐
         ▼               ▼               ▼               ▼
   ┌───────────┐   ┌───────────┐   ┌───────────┐   ┌───────────┐
   │  Layout   │   │  Content  │   │  Combine  │   │  Render   │
   │ (Espacial)│   │ (Pixels)  │   │ (Fusão)   │   │ (Câmera)  │
   └───────────┘   └───────────┘   └───────────┘   └───────────┘
                         │
                         ▼
             ┌───────────────────────┐
             │      LayerStack       │
             │   (Container Raiz)    │
             └───────────┬───────────┘
         ┌───────────────┼───────────────┐
         ▼               ▼               ▼
   ┌───────────┐   ┌───────────┐   ┌───────────┐
   │   Layer   │   │ TextLayer │   │GroupLayer │
   │  (Folha)  │   │  (Folha)  │   │(Composto) │
   └───────────┘   └───────────┘   └───────────┘
```


---

## ⚙️ Compilação Nativa & Flags de Build

O `anicrop` inclui kernels de alta performance em Cython/C com paralelismo OpenMP para acelerar rotas de mesclagem (`BlendMode.MULTIPLY`, `NORMAL`, etc.) e conversões de cores:

* **Build Padrão (Portátil & Seguro):**
  ```bash
  uv run python setup.py build_ext --inplace
  # ou via Makefile:
  make build
  ```
  Compila com `-O3 -fopenmp`, gerando binários seguros e portáteis para qualquer CPU de 64 bits.

* **Build Local com Otimização Máxima da CPU (`ANICROP_NATIVE=1`):**
  ```bash
  ANICROP_NATIVE=1 uv run python setup.py build_ext --inplace
  ```
  Adiciona `-march=native`, ativando instruções vetoriais específicas da sua CPU (AVX2, FMA, etc.) para benchmarks ou uso local.

* **Modo Estrito / Fail-Fast (`ANICROP_REQUIRE_NATIVE=1`):**
  ```bash
  ANICROP_REQUIRE_NATIVE=1 uv run python setup.py build_ext --inplace
  ```
  Falha o build imediatamente se as extensões C não puderem ser compiladas (utilizado no CI e em releases para evitar geração de pacotes em fallback silencioso).

* **Checagem em Tempo de Execução:**
  ```python
  import anicrop

  if anicrop.native_available:
      print("🚀 Kernels em Cython/C acelerados estão ativos!")
  else:
      print("⚠️ Executando no fallback em NumPy puro.")
  ```
