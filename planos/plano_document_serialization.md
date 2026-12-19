# Plano — Serialização de Projeto (`Document.save` / `Document.load`, arquivo `.anicrop`)

> **Status:** Planejado (Frente 4/4 do fechamento do core).  
> **Branch sugerida:** `feat/document-serialization` (criada a partir de `dev`).

---

## 1. Objetivo & Escopo

Permitir salvar e reabrir projetos completos do `anicrop` em um arquivo único `.anicrop` (contêiner ZIP com manifesto JSON versionado + buffers binários sem perda), preservando 100% da editabilidade não-destrutiva da árvore de cena:

- Hierarquia de camadas (`Layer`, `TextLayer`, `ShapeLayer`, `GroupLayer`).
- Transformações espaciais afins e projetivas em `float64` sem perda de precisão nem *drift*.
- Estratégias geométricas (`LayerGeometry`, `FitGeometry`, `TextGeometry`, `ShapeGeometry`, `GroupGeometry`, `FitGroupGeometry`).
- Edições locais (`EditLayer`, `CropEditLayer`), máscaras (`Mask`), estilos, ajustes, filtros e envelopes `BoundEffect`.
- Todos os 16 modos de mesclagem (`BlendMode`), formatos (`ImageFormat`) e profundidades (`uint8`, `uint16`, `float32`).
- Zero alterações em `render.py` ou `cache.py`.

---

## 2. Estrutura do Contêiner `.anicrop` (ZIP)

```text
projeto.anicrop (ZIP)
├── manifest.json         # Metadados da cena, árvore de camadas, efeitos e referências
└── assets/
    ├── <sha256>.npy      # Buffers brutos preservando dtype e formato exatos (deduplicados)
    └── ...
```

### `manifest.json`
- `schema_version`: inteiro (`1`).
- `anicrop_version`: versão da biblioteca que gravou o arquivo.
- `document`:
  - `name`: nome do documento.
  - `canvas`: `region`, `bg_color`, `dtype`.
- `assets`: dicionário `asset_id -> {"path": "assets/<sha256>.npy", "format": ImageFormat.value, "dtype": str, "shape": [...]}`.
- `nodes`: lista ordenada (bottom -> top) dos nós raiz serializados recursivamente.

### Política de Buffers (`assets/`)
- **Deduplicação por SHA-256:** se múltiplas camadas/edits/máscaras compartilharem exatamente os mesmos bytes (shape + dtype + conteúdo), o buffer é gravado apenas uma vez.
- **Preservação sem perda:** uso de `.npy` garante fidelidade exata para `uint8`, `uint16`, `float32` e formatos como `RGBA`, `BGRA`, `PRGBA`, `RGBX`, `GRAY` e `GRAY_ALPHA` sem conversão intermediária.
- **Compressão configurável:** `compress=True` usa `ZIP_DEFLATED`; `compress=False` usa `ZIP_STORED` (útil para gravação/leitura rápida de projetos muito grandes ou com `MMapBuffer`).
- **Segurança na leitura:** nunca usar `pickle` nem `allow_pickle=True` em `np.load`.

---

## 3. Mapeamento de Tipos Serializáveis (Round-Trip Completo)

### 3.1. Nós da Árvore
- **`Layer`:**
  - Propriedades base (`name`, `opacity`, `visible`, `blend_mode`, `format`).
  - `edits`: lista ordenada de `EditLayer` / `CropEditLayer` (`name`, `visible`, `blend_mode`, `region`, `matrix`, `asset_id`).
- **`TextLayer`:**
  - `edit_text`: texto, `font`, `font_file`, `font_size`, `color`, `bold`, `italic`, `underline`, `strikethrough`, `align` (`TextAlign`), `line_spacing`, `letter_spacing`.
  - `path` (`TextPath` opcional): `ArcPath`, `WavePath` e `BezierPath` com todos os parâmetros numéricos.
  - Modo dual: Auto-Size (`TextGeometry`) vs Caixa Fixa (`FitGeometry` com dimensões explícitas e word-wrap/clipping).
  - Preferência de `renderer` (quando serializável por nome, ex.: `"pyvips"` / `"opencv"`).
- **`ShapeLayer`:**
  - `edit_shape`: todas as 7 primitivas (`rect`, `rounded_rect`, `circle`, `ellipse`, `polygon`, `star`, `line`), `fill` (cor `RGBA` ou `Gradient` ou `None`), `stroke_color`, `stroke_width` e parâmetros específicos de cada forma (`corner_radius`, `sides`, `points`, `inner_ratio`, etc.).
- **`GroupLayer`:**
  - Propriedades base + lista recursiva `children`.
  - Preserva `GroupGeometry` vs `FitGroupGeometry` (`clips_children`).

### 3.2. Geometria e Transformações
- `base.region` (`x`, `y`, `w`, `h` em `float64`).
- `frame` (tipo da `GeometryStrategy`, sua `region` e estado específico como `_ref_region`/`_initial_matrix` em `FitGroupGeometry`).
- `_offset` do `GeometryController` e `_parent_inverse` do nó.
- `transform` (`ComposerRel` / `ComposerAbs`): matriz acumulada e/ou cadeia de estado necessária para manter `float64` exato sem *drift* ao reabrir e continuar transformando.

### 3.3. Máscaras (`Mask`)
- `asset_id` (buffer da imagem da máscara), `region`, `matrix`, `invert`, `visible`, `name`.
- Aplicável em qualquer `BaseLayer` (`Layer`, `TextLayer`, `ShapeLayer`, `GroupLayer`).

### 3.4. Pilha de Efeitos (`EffectStack`) & Registro Extensível
- **`BoundEffect`:** serializa o efeito interno, `matrix` inversa e `mask` opcional.
- **Filtros (`anicrop.filter`):** `BlurFilter` (`BlurMode`, `radius`, etc.).
- **Estilos (`anicrop.style`):** `StrokeEffect` (`StrokePosition`), `DropShadowEffect`, `OuterGlowEffect`, `GradientOverlayEffect` (`Gradient` linear/radial).
- **Ajustes (`anicrop.adjustment`):** todos os 9 efeitos:
  - `BrightnessContrastEffect`
  - `ExposureEffect`
  - `HueSaturationEffect`
  - `LevelsEffect`
  - `CurvesEffect`
  - `ColorBalanceEffect`
  - `SharpenEffect`
  - `InvertEffect`
  - `ThresholdEffect`
- **Registry Extensível (`SerializerRegistry` / protocolo `SerializableEffect`):**
  - Permite registrar efeitos/filtros customizados externos sem alterar `serialization.py`.
  - Em tipos desconhecidos: levanta erro explícito por padrão (`strict=True`), ou registra warning e ignora o efeito quando `strict=False`.

### 3.5. Modos de Mesclagem (`BlendMode`)
- Todos os 16 valores serializados pelo `.value` canônico (`"normal"`, `"normal_linear"`, `"multiply"`, `"screen"`, `"overlay"`, `"soft_light"`, `"hard_light"`, `"darken"`, `"lighten"`, `"color_dodge"`, `"color_burn"`, `"difference"`, `"add"`, `"hard_masking"`, `"solid_fill"`, `"clip"`).

---

## 4. API Pública Proposta

- **Novo módulo:** `src/anicrop/serialization.py`
  - `SCHEMA_VERSION = 1`
  - `save_document(doc: Document, path: str | Path, *, compress: bool = True) -> Path`
  - `load_document(path: str | Path, *, history: bool = False, strict: bool = True) -> Document`
  - `SerializerRegistry` (para efeitos e tipos extensíveis).
- **Métodos de fachada em `src/anicrop/document.py`:**
  - `doc.save(path: str | Path, *, compress: bool = True) -> Path`
  - `Document.load(path: str | Path, *, history: bool = False, strict: bool = True) -> Document`
- **Observação:** `Document.open(...)` continua existindo para abrir imagens raster comuns (PNG/JPEG/TIFF); `Document.load(...)` abre projetos `.anicrop`.

---

## 5. Estratégia de Validação & Testes (`tests/test_serialization.py`)

Seguindo as diretrizes de testes do projeto (docstring de 1 linha, zero `if/else` nos corpos dos testes, `@pytest.mark.parametrize` com `id=`):

1. **Round-trip visual pixel a pixel (`doc.render()` antes vs. depois de `save`/`load`):**
   - Cena mista contendo `Layer` (múltiplos `EditLayer` + `CropEditLayer`), `TextLayer` (com `ArcPath`, `WavePath`, `BezierPath`, Auto-Size e Caixa Fixa), `ShapeLayer` (com `Gradient` linear/radial e stroke interno) e `GroupLayer` aninhado (com `FitGroupGeometry` e transformações rotacionadas/escaladas/perspectiva).
   - Todos os estilos (`StrokeEffect`, `DropShadowEffect`, `OuterGlowEffect`, `GradientOverlayEffect`), todos os 9 ajustes de cor, `BlurFilter`, `BoundEffect` com máscara e `Mask` com `invert=True`.
   - Todos os 16 `BlendMode`s.
2. **Multi-formato e multi-dtype:** `RGBA`, `BGRA`, `GRAY`, `PRGBA` em `uint8`, `uint16` e `float32`.
3. **Deduplicação de assets:** validar que duas camadas compartilhando a mesma imagem geram apenas 1 arquivo em `assets/` dentro do ZIP.
4. **Reabertura com `history=True`:** garantir que proxies reativos estão ativos e que edições subsequentes suportam Undo/Redo normalmente.
5. **Extensibilidade:** registrar efeito customizado no `SerializerRegistry` e confirmar round-trip.
6. **Erros explícitos:** arquivo ZIP corrompido, `manifest.json` ausente, `schema_version` incompatível, tipo de efeito desconhecido (`strict=True` vs `strict=False`).
7. **Segurança:** confirmar que nenhum payload é carregado com `allow_pickle=True`.

---

## 6. Etapas de Execução Sugeridas

1. Criar branch `feat/document-serialization` a partir de `dev`.
2. Implementar `src/anicrop/serialization.py` com `SerializerRegistry`, deduplicação SHA-256 e codecs para nós, geometria, transformações, máscaras, `EditText`/`TextPath`, `EditShape`/`Gradient`, filtros, estilos e ajustes.
3. Adicionar `doc.save(...)` e `Document.load(...)` em `src/anicrop/document.py` (e exportar `SerializerRegistry` se aplicável em `src/anicrop/__init__.py`).
4. Criar `tests/test_serialization.py` cobrindo todos os cenários da seção 5.
5. Rodar `ruff check`, `autopep8`, `mypy src` e `pytest -q`.
6. Atualizar `README.md`, criar `docs/serialization.md`, atualizar `GEMINI.md` e fazer merge fast-forward em `dev` (mantendo separação estrita entre commits de produção e dev-only).
7. Ao finalizar esta frente, executar `make sync-main`, criar nova tag de versão e publicar (`git push`) quando o usuário autorizar.
