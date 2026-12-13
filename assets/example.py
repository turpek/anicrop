from __future__ import annotations

from pathlib import Path

import numpy as np

from anicrop import BlendMode, Document, Image, ImageFormat, Region
from anicrop.content import FitContext
from anicrop.effect import BoundEffect
from anicrop.filter import BlurFilter
from anicrop.mask import Mask

ASSETS_DIR = Path(__file__).parent

# 1. Abre o Documento herdando as dimensões exatas do background (1376x768)
doc = Document.open(ASSETS_DIR / "background.jpg", name="Fundo")

# 2. Profundidade de campo no fundo usando BoundEffect + máscara de desfoque
fundo = doc["Fundo"]
dof_mask = Mask(
    Image.open(ASSETS_DIR / "dof_mask.png"),
    doc.canvas.region,
    np.identity(3, dtype=np.float32),
    name="DoFMask",
)
fundo.effects.add(BoundEffect.from_layer(fundo, BlurFilter(radius=4.5), mask=dof_mask))

# 3. Carrega as camadas: Personagem e Boné (no topo)
personagem = doc.load_layer(ASSETS_DIR / "character.png", name="Personagem")
chapeu = doc.load_layer(ASSETS_DIR / "hat.png", name="Chapeu")

# 4. Redimensiona, inclina e encaixa o boné no topo da cabeça via .content e .layout.pin
chapeu.content.resize(205, 146)
chapeu.transform.rotate(8)
chapeu.layout.pin((496, 134), anchor_x=0.49, anchor_y=0.92)

# 5. Agrupa personagem + boné em um GroupLayer não-destrutivo
heroina = doc.combine.merge("Chapeu", name="Heroina", count=1)

# 6. Enquadra a heroína proporcionalmente e posiciona no terraço à direita
fit_target = Region.from_size(doc.canvas.width, doc.canvas.height * 0.86)
heroina.content.fit(FitContext(heroina, fit_target).fit_contain())
heroina.layout.align(doc.canvas, anchor_x=0.80, anchor_y=0.95)

# 7. Sombra de contato no chão (BlendMode.MULTIPLY + BlurFilter anisotrópico)
sombra = doc.load_layer(ASSETS_DIR / "shadow.png", name="Sombra")
sombra.blend_mode = BlendMode.MULTIPLY
sombra.opacity = 0.58
sombra.effects.add(BlurFilter(radius=(14.0, 5.5), affect_alpha=True))
reg_h = heroina.global_region
sombra.layout.pin(
    (reg_h.top_left[0] + reg_h.width * 0.54, reg_h.bottom_right[1] - 8),
    anchor_x=0.47,
    anchor_y=0.52,
)
doc.stack.move(sombra, 1)

# 8. Brilho atmosférico suave do pôr do sol
luz_solar = doc.load_layer(ASSETS_DIR / "sun_glow.png", name="LuzSolar")
luz_solar.opacity = 0.20

# 9. Renderiza a cena e salva no disco
resultado = doc.render(format=ImageFormat.RGBA)
resultado.save(ASSETS_DIR / "cena_final.png")

print(f"Cena final renderizada e salva em: {ASSETS_DIR / 'cena_final.png'}")
