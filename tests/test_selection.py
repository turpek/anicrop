from __future__ import annotations

import copy

import numpy as np
import pytest

from anicrop import (
    BoundEffect,
    Cacheable,
    Document,
    Image,
    ImageFormat,
    Layer,
    Region,
    Selection,
)
from anicrop.filter import BlurFilter


def px(sel: Selection, y: int, x: int) -> int:
    """Lê o valor escalar 0..255 de um pixel da máscara da seleção."""
    return int(sel.mask[y, x].item())


def make_solid_rgba(
    w: int = 80,
    h: int = 80,
    color: tuple[int, int, int, int] = (200, 100, 50, 255),
) -> Image:
    """Cria uma imagem RGBA sólida para testes de seleção."""
    arr = np.empty((h, w, 4), dtype=np.uint8)
    arr[:] = color
    return Image(arr, ImageFormat.RGBA)


def make_two_island_rgba() -> Image:
    """Cria imagem 80x40 com duas ilhas vermelhas separadas por faixa azul."""
    arr = np.zeros((40, 80, 4), dtype=np.uint8)
    arr[:, :] = (0, 0, 255, 255)
    arr[5:35, 5:30] = (255, 0, 0, 255)
    arr[5:35, 50:75] = (255, 0, 0, 255)
    return Image(arr, ImageFormat.RGBA)


# ============================================================================
# 1. Construtores Geométricos e Validações
# ============================================================================


def test_selection_empty_and_rect():
    """Valida seleção vazia e seleção retangular por Region e tupla."""
    empty = Selection.empty()
    assert empty.is_empty is True
    assert empty.bounds is None
    assert empty == Selection.empty()

    sel_r = Selection.rect(Region.from_rect(10, 20, 40, 30))
    sel_t = Selection.rect((10, 20, 40, 30))
    assert sel_r == sel_t
    assert sel_r.is_empty is False
    assert sel_r.bounds == Region.from_rect(10, 20, 40, 30)
    assert int(sel_r.mask[...].min()) == 255


def test_selection_ellipse_antialiased_and_hard():
    """Valida seleção elíptica com centro selecionado, cantos vazios e borda suave."""
    sel_aa = Selection.ellipse((10, 20, 60, 40), antialiased=True)
    assert sel_aa.region == Region.from_rect(10, 20, 60, 40)
    arr = sel_aa.mask[...]
    assert px(sel_aa, 20, 30) == 255
    assert px(sel_aa, 0, 0) == 0
    assert np.any((arr > 0) & (arr < 255))

    sel_hard = Selection.ellipse((0, 0, 40, 40), antialiased=False)
    unique_vals = set(np.unique(sel_hard.mask[...]).tolist())
    assert unique_vals == {0, 255}


def test_selection_lasso_polygon_and_validation():
    """Valida seleção poligonal livre (laço) e erro para menos de 3 pontos."""
    tri = Selection.lasso([(10, 10), (50, 10), (30, 50)], antialiased=False)
    assert tri.is_empty is False
    assert tri.region.x.start >= 10
    assert tri.region.y.start >= 10
    assert px(tri, 10, 20) == 255

    with pytest.raises(ValueError):
        Selection.lasso([(0, 0), (10, 10)])


def test_selection_init_validates_gray_format_and_converts_dtype():
    """Garante erro para máscara não-GRAY e conversão automática de uint16 para uint8."""
    with pytest.raises(ValueError):
        Selection(make_solid_rgba(10, 10))

    u16_mask = Image(np.full((10, 10), 65535, dtype=np.uint16), ImageFormat.GRAY)
    sel = Selection(u16_mask, Region.from_rect(5, 6, 10, 10))
    assert sel.mask.dtype == np.uint8
    assert px(sel, 0, 0) == 255
    assert sel.region == Region.from_rect(5, 6, 10, 10)


# ============================================================================
# 2. Construtores Baseados em Image (from_alpha, magic_wand, color_range)
# ============================================================================


def test_selection_from_alpha_soft_threshold_and_rgb():
    """Valida extração de seleção pelo canal alfa (suave, limiar e imagem opaca RGB)."""
    arr = np.zeros((30, 30, 4), dtype=np.uint8)
    arr[5:15, 5:15] = (255, 255, 255, 100)
    arr[15:25, 15:25] = (255, 255, 255, 220)
    img = Image(arr, ImageFormat.RGBA)

    sel_soft = Selection.from_alpha(img, region=Region.from_rect(100, 50, 30, 30))
    assert sel_soft.bounds == Region.from_rect(105, 55, 20, 20)
    assert px(sel_soft, 0, 0) == 100
    assert px(sel_soft, 15, 15) == 220

    sel_bin = Selection.from_alpha(img, threshold=150)
    assert sel_bin.bounds == Region.from_rect(15, 15, 10, 10)
    assert px(sel_bin, 0, 0) == 255

    rgb_img = Image(np.full((12, 16, 3), 120, dtype=np.uint8), ImageFormat.RGB)
    sel_rgb = Selection.from_alpha(rgb_img)
    assert sel_rgb.bounds == Region.from_size(16, 12)


def test_selection_from_magic_wand_contiguous_vs_global():
    """Valida varinha mágica contígua (1 ilha) vs global (2 ilhas) e semente fora da imagem."""
    img = make_two_island_rgba()

    sel_one = Selection.from_magic_wand(img, seed=(15, 20), tolerance=10, contiguous=True)
    assert sel_one.bounds == Region.from_rect(5, 5, 25, 30)

    sel_both = Selection.from_magic_wand(img, seed=(15, 20), tolerance=10, contiguous=False)
    assert sel_both.bounds == Region.from_rect(5, 5, 70, 30)
    assert px(sel_both, 15, 35) == 0
    assert px(sel_both, 15, 60) == 255

    sel_oob = Selection.from_magic_wand(img, seed=(999, 999), tolerance=10)
    assert sel_oob.is_empty is True


def test_selection_from_magic_wand_with_offset_region_and_gray():
    """Valida deslocamento de coordenadas globais e imagem GRAY na varinha mágica."""
    gray = np.zeros((20, 20), dtype=np.uint8)
    gray[4:14, 6:16] = 180
    img = Image(gray, ImageFormat.GRAY)
    reg = Region.from_rect(100, 200, 20, 20)

    sel = Selection.from_magic_wand(img, seed=(110, 208), region=reg, tolerance=5)
    assert sel.bounds == Region.from_rect(106, 204, 10, 10)


def test_selection_from_color_range_with_fuzziness():
    """Valida seleção por intervalo de cor com tolerância exata e transição suave (fuzziness)."""
    arr = np.zeros((10, 30, 4), dtype=np.uint8)
    arr[:, 0:10] = (200, 0, 0, 255)
    arr[:, 10:20] = (170, 0, 0, 255)
    arr[:, 20:30] = (50, 0, 0, 255)
    img = Image(arr, ImageFormat.RGBA)

    sel_hard = Selection.from_color_range(img, (200, 0, 0), tolerance=10)
    assert sel_hard.bounds == Region.from_rect(0, 0, 10, 10)

    sel_fuzzy = Selection.from_color_range(img, (200, 0, 0), tolerance=10, fuzziness=40.0)
    assert sel_fuzzy.bounds == Region.from_rect(0, 0, 20, 10)
    assert px(sel_fuzzy, 5, 5) == 255
    assert 100 <= px(sel_fuzzy, 5, 15) <= 150


# ============================================================================
# 3. Álgebra Booleana, Refinamento e Contornos
# ============================================================================


def test_selection_boolean_operations():
    """Valida união (|), interseção (&), subtração (-), XOR (^) e regiões disjuntas."""
    a = Selection.rect((0, 0, 20, 20))
    b = Selection.rect((10, 0, 20, 20))

    u = a | b
    assert u.bounds == Region.from_rect(0, 0, 30, 20)
    assert int(u.mask[...].min()) == 255

    inter = a & b
    assert inter.bounds == Region.from_rect(10, 0, 10, 20)

    sub = a - b
    assert sub.bounds == Region.from_rect(0, 0, 10, 20)

    xor_sel = a ^ b
    assert xor_sel.bounds == Region.from_rect(0, 0, 30, 20)
    assert px(xor_sel, 10, 5) == 255
    assert px(xor_sel, 10, 15) == 0
    assert px(xor_sel, 10, 25) == 255

    disjoint = a & Selection.rect((100, 100, 10, 10))
    assert disjoint.is_empty is True


def test_selection_invert_feather_expand_contract_translate_contours():
    """Valida invert, feather, expand, contract, translate e extração de contours globais."""
    base = Selection.rect((20, 20, 20, 20))

    inv = base.invert((0, 0, 60, 60))
    assert inv.bounds == Region.from_rect(0, 0, 60, 60)
    assert px(inv, 0, 0) == 255
    assert px(inv, 30, 30) == 0

    feathered = base.feather(3.0)
    assert feathered.region.width > 20
    assert np.any((feathered.mask[...] > 0) & (feathered.mask[...] < 255))

    expanded = base.expand(4)
    assert expanded.bounds == Region.from_rect(16, 16, 28, 28)

    contracted = base.contract(3)
    assert contracted.bounds == Region.from_rect(23, 23, 14, 14)

    moved = base + (15, -5)
    assert moved.bounds == Region.from_rect(35, 15, 20, 20)
    assert (moved - (15, -5)) == base

    cnts = base.contours()
    assert len(cnts) == 1
    assert float(cnts[0][:, 0].min()) == pytest.approx(20.0)
    assert float(cnts[0][:, 1].min()) == pytest.approx(20.0)


# ============================================================================
# 4. Operações sobre Image (extract, erase, fill) e Multi-Dtype
# ============================================================================


@pytest.mark.parametrize(
    "dtype",
    [np.uint8, np.uint16, np.float32],
    ids=["uint8", "uint16", "float32"],
)
def test_selection_extract_erase_fill_multi_dtype(dtype):
    """Valida extract, erase e fill preservando multi-dtype (uint8, uint16, float32)."""
    base_img = make_solid_rgba(60, 60, (255, 128, 0, 255)).to_dtype(dtype)
    sel = Selection.rect((10, 15, 20, 25))

    extracted = sel.extract(base_img)
    assert extracted is not None
    ext_img, ext_reg = extracted
    assert ext_reg == Region.from_rect(10, 15, 20, 25)
    assert ext_img.dtype == np.dtype(dtype)
    assert float(ext_img[5, 5, 3]) > 0.0

    erased = sel.erase(base_img)
    assert erased.dtype == np.dtype(dtype)
    assert float(erased[20, 15, 3]) == 0.0
    assert float(erased[0, 0, 3]) > 0.0
    assert float(base_img[20, 15, 3]) > 0.0

    filled_img, filled_reg = sel.fill((0, 255, 100, 200), dtype=dtype)
    assert filled_reg == sel.region
    assert filled_img.dtype == np.dtype(dtype)
    assert float(filled_img[5, 5, 1]) > 0.0
    assert float(filled_img[5, 5, 3]) > 0.0


def test_selection_extract_rgb_and_disjoint_returns_none():
    """Garante promoção de RGB para RGBA em extract e retorno None quando não há interseção."""
    rgb = Image(np.full((40, 40, 3), 200, dtype=np.uint8), ImageFormat.RGB)
    sel = Selection.ellipse((5, 5, 20, 20))

    res = sel.extract(rgb)
    assert res is not None
    out_img, out_reg = res
    assert out_img.format == ImageFormat.RGBA
    assert out_reg == Region.from_rect(5, 5, 20, 20)
    assert int(out_img[0, 0, 3]) == 0
    assert int(out_img[10, 10, 3]) == 255

    far = Selection.rect((200, 200, 20, 20))
    assert far.extract(rgb) is None


def test_selection_erase_in_place_and_feathered():
    """Valida erase in-place e atenuação parcial em seleções suavizadas (feather)."""
    img = make_solid_rgba(40, 40, (100, 200, 50, 255))
    sel = Selection.rect((15, 15, 10, 10)).feather(2.0)

    out = sel.erase(img, in_place=True)
    assert out is img
    assert int(img[20, 20, 3]) < 15
    assert int(img[0, 0, 3]) == 255


# ============================================================================
# 5. Integração Limpa com Document, Layer, Mask, BoundEffect e Cacheable
# ============================================================================


def test_selection_integration_with_document_layer_mask_and_effect():
    """Demonstra uso natural da Selection pura com doc.render, add_edit, Mask e BoundEffect."""
    doc = Document("sel_demo", 100, 100, bg_color=(0, 0, 0, 255))
    bg = Layer(make_solid_rgba(100, 100, (0, 0, 255, 255)), name="bg")
    doc.add(bg)

    sel = Selection.ellipse((25, 25, 50, 50))
    assert isinstance(sel, Cacheable)
    assert copy.copy(sel) == sel

    # Preenchimento dentro da seleção aplicado como EditLayer
    fill_img, fill_reg = sel.fill((255, 0, 0, 255))
    bg.add_edit(fill_img, fill_reg)
    rendered = doc.render()
    assert int(rendered[50, 50, 0]) == 255
    assert int(rendered[5, 5, 2]) == 255

    # Varinha mágica direto sobre o resultado renderizado
    picked = Selection.from_magic_wand(rendered, seed=(50, 50), tolerance=15)
    assert picked.bounds is not None
    assert picked.bounds.width >= 45

    # Aplicar efeito restrito à seleção via máscara no BoundEffect (mantendo layer.mask livre)
    bg.effects.add(BoundEffect.from_layer(bg, BlurFilter(radius=2.0)))
    bg.set_mask(sel.mask, sel.region)
    masked_render = doc.render()
    assert int(masked_render[50, 50, 0]) > 200
    assert int(masked_render[2, 2, 2]) == 0
    sel.close()
