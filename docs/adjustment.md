# Guia de Ajustes de Cor e Tom (`anicrop.adjustment`)

O módulo `anicrop.adjustment` fornece 9 efeitos não-destrutivos de ajuste fotográfico e tonal. Todos herdam de `Effect`, implementam `Cacheable`, retornam `padding = (0, 0, 0, 0)`, preservam o canal alfa, o formato (`RGBA`, `BGRA`, `PRGBA`, `RGB`, `BGR`, `GRAY`, `GRAY_ALPHA`) e o dtype (`uint8`, `uint16`, `float32`).

Todos operam sobre `unpack_channels_float` / `pack_channels_float` centralizados em `anicrop.color`, compartilhados com `anicrop.style`.

---

## 1. Catálogo de Efeitos

| Efeito | Parâmetros principais | Observações |
|---|---|---|
| `BrightnessContrastEffect` | `brightness=0.0`, `contrast=1.0` | `(c - 0.5) * contrast + 0.5 + brightness` |
| `ExposureEffect` | `exposure=0.0`, `offset=0.0`, `gamma=1.0` | Ganho em EV (`2 ** exposure`), `offset` e correção gamma |
| `HueSaturationEffect` | `hue=0.0`, `saturation=0.0`, `lightness=0.0` | Espaço HSL vetorizado; em `GRAY*` aplica apenas `lightness` |
| `LevelsEffect` | `in_black=0.0`, `in_white=1.0`, `gamma=1.0`, `out_black=0.0`, `out_white=1.0` | Valida `in_white > in_black` e `gamma > 0` |
| `CurvesEffect` | `rgb`, `red`, `green`, `blue` | LUT 1D de 4096 níveis com interpolação Hermite cúbica monotônica (PCHIP) em NumPy puro |
| `ColorBalanceEffect` | `shadows`, `midtones`, `highlights`, `preserve_luminosity=True` | Pesos suaves sobre luminância Rec.601 |
| `SharpenEffect` | `amount=1.0`, `radius=1.5`, `threshold=0.0` | Unsharp Mask (`cv2.GaussianBlur`) escalando `radius` pela `matrix`; trata `GRAY` 1 canal |
| `InvertEffect` | `strength=1.0` | Inversão proporcional `[0, 1]` preservando alfa |
| `ThresholdEffect` | `level=0.5` | Binarização por luminância Rec.601 preservando alfa |

---

## 2. Exemplo de Uso

```python
import anicrop as ac

doc = ac.Document("ajuste", 800, 600, history=True)
layer = doc.load_layer("assets/background.jpg", name="Foto")

layer.effects.add(ac.LevelsEffect(in_black=0.08, in_white=0.92, gamma=1.1))
layer.effects.add(
    ac.CurvesEffect(rgb=[(0.0, 0.0), (0.25, 0.14), (0.5, 0.52), (0.75, 0.88), (1.0, 1.0)])
)
layer.effects.add(ac.ColorBalanceEffect(shadows=(-0.1, 0.0, 0.2), highlights=(0.3, 0.1, -0.25)))
layer.effects.add(ac.SharpenEffect(amount=1.2, radius=1.2))

result = doc.render()
```

---

## 3. Máscara Local, Cache e Undo/Redo

- **Máscara local (`BoundEffect`):** use `BoundEffect.from_layer(layer, effect, mask=mask)` para restringir qualquer ajuste a uma região específica da camada.
- **Cache incremental (`LayerCache`):** todos os 9 efeitos implementam `cache_state()`, sendo assados em `baked_effects` e recalculados apenas quando algum parâmetro muda.
- **Histórico (`Document(..., history=True)`):** mutações em propriedades (`bc.brightness = 0.2`, `curves.rgb = ...`, etc.) são rastreadas automaticamente via `ProxyEffect`.

---

## 4. Referências Relacionadas

- [Guia do Sistema de Efeitos e Filtros](effect.md)
- [Guia de Estilos de Camada](style.md)
- [Guia de Cache Incremental (`LayerCache`)](cache.md)
