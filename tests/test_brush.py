from __future__ import annotations

import json
import struct

import numpy as np
import pytest

from anicrop import (
    BlendMode,
    Brush,
    BrushStroke,
    Cacheable,
    Document,
    Image,
    ImageFormat,
    Layer,
    Region,
    Selection,
    StrokePoint,
)


def make_square_tip(size: int = 16) -> Image:
    """Cria uma ponta customizada quadrada (GRAY) totalmente opaca."""
    return Image(np.full((size, size), 255, dtype=np.uint8), ImageFormat.GRAY)


def make_rgba_image(
    w: int = 120,
    h: int = 120,
    color: tuple[int, int, int, int] = (20, 30, 40, 255),
) -> Image:
    """Cria uma imagem RGBA sólida para testes de pintura."""
    arr = np.empty((h, w, 4), dtype=np.uint8)
    arr[:] = color
    return Image(arr, ImageFormat.RGBA)


# ============================================================================
# 1. Configuração, Validações e Geração de Ponta (Brush)
# ============================================================================


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"radius": 0.0}, id="zero_radius"),
        pytest.param({"radius": -5.0}, id="neg_radius"),
        pytest.param({"hardness": -0.1}, id="neg_hardness"),
        pytest.param({"hardness": 1.2}, id="over_hardness"),
        pytest.param({"opacity": -0.1}, id="neg_opacity"),
        pytest.param({"opacity": 1.5}, id="over_opacity"),
        pytest.param({"flow": 0.0}, id="zero_flow"),
        pytest.param({"flow": 1.5}, id="over_flow"),
        pytest.param({"spacing": 0.0}, id="zero_spacing"),
        pytest.param({"roundness": 0.0}, id="zero_roundness"),
        pytest.param({"roundness": 1.2}, id="over_roundness"),
        pytest.param({"scatter": -0.5}, id="neg_scatter"),
        pytest.param({"size_jitter": 1.5}, id="over_size_jitter"),
        pytest.param({"angle_jitter": 200.0}, id="over_angle_jitter"),
        pytest.param({"opacity_jitter": -0.1}, id="neg_opacity_jitter"),
        pytest.param({"color": (255, 0)}, id="invalid_color_len"),
    ],
)
def test_brush_validation_errors(kwargs):
    """Garante validação estrita dos parâmetros numéricos e de cor em Brush."""
    with pytest.raises(ValueError):
        Brush(**kwargs)


def test_brush_properties_cacheable_and_custom_tip():
    """Valida propriedades, igualdade, Cacheable e pontas customizadas (GRAY/RGBA)."""
    b1 = Brush(radius=12, color=(255, 100, 50), hardness=0.5, opacity=0.8, flow=0.6)
    b2 = Brush(radius=12, color=(255, 100, 50, 255), hardness=0.5, opacity=0.8, flow=0.6)
    assert b1 == b2
    assert isinstance(b1, Cacheable)
    assert b1.has_custom_tip is False

    sq_brush = Brush(radius=10, tip=make_square_tip(16))
    assert sq_brush.has_custom_tip is True
    stamp = sq_brush.make_stamp()
    assert stamp.shape == (20, 20)
    assert float(stamp.min()) == pytest.approx(1.0)

    rgb_invalid = Image(np.full((8, 8, 3), 255, dtype=np.uint8), ImageFormat.RGB)
    with pytest.raises(ValueError):
        Brush(tip=rgb_invalid)


def test_brush_hard_vs_soft_stamp_falloff():
    """Comprova que pincel duro mantém centro sólido e pincel macio suaviza a borda."""
    hard = Brush(radius=15, hardness=1.0).make_stamp()
    soft = Brush(radius=15, hardness=0.0).make_stamp()

    c = hard.shape[0] // 2
    assert float(hard[c, c]) == pytest.approx(1.0)
    assert float(soft[c, c]) == pytest.approx(1.0)
    # A 70% do raio: duro ainda é 1.0, macio já decaiu bastante
    offset = int(round(15 * 0.7))
    assert float(hard[c, c + offset]) == pytest.approx(1.0)
    assert 0.05 < float(soft[c, c + offset]) < 0.6


# ============================================================================
# 2. Opacidade Uniforme, Flow (Airbrush) e Pressão
# ============================================================================


def test_brush_stroke_uniform_opacity_no_overlap_darkening():
    """Garante que carimbos sobrepostos no mesmo traço nunca excedem brush.opacity."""
    brush = Brush(radius=12, color=(255, 0, 0), opacity=0.5, flow=1.0, spacing=0.2)
    res = brush.render_stroke([(20, 40), (100, 40)])
    assert res is not None
    img, _ = res

    max_alpha = int(img[..., 3].max())
    assert 125 <= max_alpha <= 130


def test_brush_airbrush_flow_accumulates_smoothly():
    """Valida que flow < 1.0 acumula tinta progressivamente quando o pincel passa várias vezes."""
    brush = Brush(radius=10, color=(0, 255, 0), opacity=1.0, flow=0.25, spacing=0.25)

    single = brush.stamp((50, 50))
    multi = brush.render_stroke([(50, 50), (52, 50), (50, 50), (52, 50), (50, 50)])
    assert single is not None and multi is not None
    assert int(multi[0][..., 3].max()) > int(single[0][..., 3].max())


def test_brush_pressure_modulates_size_and_opacity():
    """Valida modulação de tamanho e opacidade pela pressão de StrokePoint."""
    brush_size = Brush(radius=20, pressure_size=True, pressure_opacity=False)
    low_p = brush_size.stamp(StrokePoint(50, 50, pressure=0.25))
    high_p = brush_size.stamp(StrokePoint(50, 50, pressure=1.0))
    assert low_p is not None and high_p is not None
    assert high_p[1].width > low_p[1].width * 2.5

    brush_op = Brush(radius=10, pressure_size=False, pressure_opacity=True)
    dim = brush_op.stamp((50, 50, 0.3))
    bright = brush_op.stamp((50, 50, 1.0))
    assert dim is not None and bright is not None
    assert int(bright[0][..., 3].max()) > int(dim[0][..., 3].max()) * 2


# ============================================================================
# 3. Clipping Espacial (Cenário A -> B -> C) e Selection
# ============================================================================


def test_brush_stroke_clips_at_layer_boundary_a_to_b_to_c():
    """Valida recorte espacial A->C quando a região permitida termina em B (nada além de B)."""
    brush = Brush(radius=8, color=(255, 200, 0), spacing=0.25)
    clip_box = Region.from_rect(0, 0, 100, 100)

    res = brush.render_stroke([(20, 50), (200, 50)], clip_region=clip_box)
    assert res is not None
    img, reg = res
    assert reg.x.start >= 0
    assert reg.x.end <= 100
    assert reg.x.end == pytest.approx(100.0)
    assert img.width == int(round(reg.width))

    # Traço 100% fora da região (B..C) retorna None sem alocar pixels
    outside = brush.render_stroke([(140, 50), (220, 50)], clip_region=clip_box)
    assert outside is None


def test_brush_stroke_clips_to_selection_and_empty_selection():
    """Valida recorte em tempo real contra Selection (elipse + feather) e Selection.empty()."""
    brush = Brush(radius=12, color=(0, 180, 255), spacing=0.2)
    sel = Selection.rect((40, 30, 50, 40))

    res = brush.render_stroke([(10, 50), (140, 50)], selection=sel)
    assert res is not None
    _, reg = res
    assert reg.x.start >= 40
    assert reg.x.end <= 90

    # Traço 100% fora da seleção retorna None
    miss = brush.render_stroke([(5, 5), (20, 5)], selection=sel)
    assert miss is None

    # Seleção vazia descarta imediatamente
    empty_res = brush.render_stroke([(50, 50), (70, 50)], selection=Selection.empty())
    assert empty_res is None


# ============================================================================
# 4. Sessão Incremental (BrushStroke), Dirty Rects e Residual Spacing
# ============================================================================


def test_brush_stroke_incremental_dirty_rects_preview_and_finish_guard():
    """Valida ciclo begin -> move (dirty_rect) -> preview_image -> end e erro após encerramento."""
    brush = Brush(radius=6, color=(255, 50, 150), spacing=0.25)
    stroke = BrushStroke(brush, clip_region=Region.from_rect(0, 0, 200, 100))

    d0 = stroke.begin((20, 50))
    assert d0 is not None
    assert stroke.is_empty is False

    d1 = stroke.move((60, 50))
    assert d1 is not None
    assert d1.x.end > d0.x.end

    preview = stroke.preview_image()
    assert preview is not None
    assert preview[0].width > 0

    final = stroke.end((90, 50))
    assert final is not None
    assert final[1].x.end >= 90

    with pytest.raises(RuntimeError):
        stroke.move((100, 50))

    with pytest.raises(RuntimeError):
        stroke.end()


def test_brush_stroke_residual_spacing_matches_fine_and_coarse_moves():
    """Garante que múltiplos passos curtos (1px) produzem traço consistente com salto único."""
    brush = Brush(radius=8, color=(255, 255, 255), spacing=0.25)

    coarse = brush.render_stroke([(20, 30), (80, 30)])
    fine_pts = [(float(x), 30.0) for x in range(20, 81)]
    fine = brush.render_stroke(fine_pts)

    assert coarse is not None and fine is not None
    assert coarse[1] == fine[1]
    assert np.allclose(coarse[0][..., 3], fine[0][..., 3], atol=5)


# ============================================================================
# 5. Multi-Dtype, paint_into (RGBA e Mask GRAY) e Integração com Document/Layer
# ============================================================================


@pytest.mark.parametrize(
    "dtype",
    [np.uint8, np.uint16, np.float32],
    ids=["uint8", "uint16", "float32"],
)
def test_brush_render_stroke_multi_dtype_and_formats(dtype):
    """Valida saída multi-dtype (uint8, uint16, float32) e formatos RGBA, BGRA e GRAY."""
    brush = Brush(radius=8, color=(200, 100, 50, 255))
    res = brush.render_stroke([(20, 20), (40, 20)], format=ImageFormat.RGBA, dtype=dtype)
    assert res is not None
    img, _ = res
    assert img.dtype == np.dtype(dtype)
    assert float(img[..., 3].max()) > 0.0

    bgra = brush.stamp((20, 20), format=ImageFormat.BGRA, dtype=dtype)
    assert bgra is not None
    assert bgra[0].format == ImageFormat.BGRA

    gray = brush.stamp((20, 20), format=ImageFormat.GRAY, dtype=dtype)
    assert gray is not None
    assert gray[0].format == ImageFormat.GRAY


def test_brush_paint_into_rgba_and_gray_mask():
    """Valida paint_into em RGBA (com Selection) e pintura/apagamento suave em máscara GRAY."""
    canvas_img = make_rgba_image(100, 100, (0, 0, 255, 255))
    sel = Selection.rect((30, 30, 40, 40))
    red_brush = Brush(radius=10, color=(255, 0, 0, 255))

    painted = red_brush.paint_into(canvas_img, [(10, 50), (90, 50)], selection=sel)
    assert int(painted[50, 50, 0]) == 255
    assert int(painted[50, 15, 0]) == 0
    assert int(canvas_img[50, 50, 0]) == 0

    # Pintura e apagamento direto sobre máscara GRAY
    mask_img = Image(np.zeros((60, 60), dtype=np.uint8), ImageFormat.GRAY)
    white_brush = Brush(radius=8, color=(255, 255, 255))
    black_brush = Brush(radius=4, color=(0, 0, 0))

    white_brush.paint_into(mask_img, [(15, 30), (45, 30)], in_place=True)
    assert int(mask_img[30, 30].item()) == 255
    black_brush.paint_into(mask_img, [(30, 30)], in_place=True)
    assert int(mask_img[30, 30].item()) == 0


def test_brush_integration_with_document_layer_selection_and_undo():
    """Valida pincelada recortada por Selection entregue a Layer rotacionada com 1 Undo atômico."""
    doc = Document("brush_doc", 200, 200, history=True, bg_color=(0, 0, 0, 255))
    assert doc.history is not None
    layer = doc.add(Layer(make_rgba_image(120, 120, (0, 0, 200, 255)), name="pintura"))
    layer.region += (40, 40)
    layer.transform.rotate(20)

    sel = Selection.ellipse((60, 60, 80, 80))
    brush = Brush(radius=10, color=(255, 255, 0, 255))
    stroke_res = brush.render_stroke(
        [(20, 100), (180, 100)],
        clip_region=layer.global_region,
        selection=sel,
    )
    assert stroke_res is not None
    stroke_img, stroke_reg = stroke_res

    layer.add_edit(stroke_img, stroke_reg, global_matrix=np.identity(3, dtype=np.float64))
    rendered = doc.render()
    assert int(rendered[100, 100, 0]) > 200
    assert int(rendered[100, 100, 1]) > 200
    assert int(rendered[100, 25, 0]) == 0

    # 1 único Undo remove a pincelada inteira!
    doc.history.undo()
    reverted = doc.render()
    assert int(reverted[100, 100, 0]) == 0
    assert int(reverted[100, 100, 2]) > 180


# ============================================================================
# 6. Dinâmicas (roundness, angle, follow_direction, scatter, jitter) e Loaders
# ============================================================================


def make_gbr_bytes(
    width: int,
    height: int,
    bpp: int = 1,
    name: str = "TestGbr",
    spacing_pct: int = 25,
) -> bytes:
    """Gera bytes válidos de um arquivo GIMP Brush v2 (.gbr)."""
    name_raw = name.encode("utf-8") + b"\x00"
    header_size = 28 + len(name_raw)
    header = struct.pack(
        ">5I4sI", header_size, 2, width, height, bpp, b"GIMP", spacing_pct
    )
    payload = bytes([255] * (width * height * bpp))
    return header + name_raw + payload


def test_brush_roundness_and_angle_calligraphy_tip():
    """Valida achatamento (roundness) e rotação fixa (angle) gerando ponta oval orientada."""
    flat_h = Brush(radius=20, roundness=0.25, angle=0.0).make_stamp()
    flat_v = Brush(radius=20, roundness=0.25, angle=90.0).make_stamp()

    ys_h, xs_h = np.nonzero(flat_h > 0.5)
    ys_v, xs_v = np.nonzero(flat_v > 0.5)
    w_h = int(xs_h.max() - xs_h.min())
    h_h = int(ys_h.max() - ys_h.min())
    w_v = int(xs_v.max() - xs_v.min())
    h_v = int(ys_v.max() - ys_v.min())

    assert w_h > h_h * 2.5
    assert h_v > w_v * 2.5


def test_brush_follow_direction_rotates_flat_tip_along_stroke():
    """Garante que follow_direction gira a ponta achatada acompanhando a direção do traço."""
    brush = Brush(
        radius=16,
        roundness=0.25,
        angle=90.0,
        follow_direction=True,
        spacing=0.3,
    )
    horiz = brush.render_stroke([(20, 50), (100, 50)])
    vert = brush.render_stroke([(50, 20), (50, 100)])
    assert horiz is not None and vert is not None
    # Ponta perpendicular ao traço: traço horizontal fica alto; traço vertical fica largo
    assert horiz[1].height > 20
    assert vert[1].width > 20


def test_brush_scatter_and_jitter_are_deterministic_with_seed():
    """Valida dispersão (scatter), jitter de tamanho/ângulo/opacidade e reprodutibilidade por seed."""
    b1 = Brush(
        radius=8,
        roundness=0.5,
        spacing=0.3,
        scatter=2.0,
        size_jitter=0.4,
        angle_jitter=90.0,
        opacity_jitter=0.3,
        seed=42,
    )
    b2 = Brush(
        radius=8,
        roundness=0.5,
        spacing=0.3,
        scatter=2.0,
        size_jitter=0.4,
        angle_jitter=90.0,
        opacity_jitter=0.3,
        seed=42,
    )
    b_plain = Brush(radius=8, spacing=0.3)

    r1 = b1.render_stroke([(30, 50), (130, 50)])
    r2 = b2.render_stroke([(30, 50), (130, 50)])
    r_plain = b_plain.render_stroke([(30, 50), (130, 50)])

    assert r1 is not None and r2 is not None and r_plain is not None
    assert r1[1] == r2[1]
    np.testing.assert_array_equal(r1[0][...], r2[0][...])
    # Scatter alarga verticalmente o traço horizontal em relação ao pincel sem scatter
    assert r1[1].height > r_plain[1].height


def test_brush_from_gbr_gray_rgba_and_errors(tmp_path):
    """Valida importação de arquivos GIMP Brush v2 (.gbr) em GRAY, RGBA e erros de formato."""
    gray_file = tmp_path / "chalk.gbr"
    gray_file.write_bytes(make_gbr_bytes(18, 12, bpp=1, name="Chalk Tip", spacing_pct=35))

    b_gray = Brush.from_gbr(gray_file, color=(255, 100, 0))
    assert b_gray.name == "Chalk Tip"
    assert b_gray.has_custom_tip is True
    assert b_gray.radius == pytest.approx(9.0)
    assert b_gray.spacing == pytest.approx(0.35)
    assert b_gray.stamp((30, 30)) is not None

    rgba_file = tmp_path / "leaf.gbr"
    rgba_file.write_bytes(make_gbr_bytes(16, 16, bpp=4, name="Leaf", spacing_pct=50))
    b_rgba = Brush.from_gbr(rgba_file, angle=30.0, roundness=0.6)
    assert b_rgba.name == "Leaf"
    assert b_rgba.make_stamp().shape[0] > 0

    bad_file = tmp_path / "bad.gbr"
    bad_file.write_bytes(b"NOT_A_GBR_FILE_AT_ALL_00000000")
    with pytest.raises(ValueError):
        Brush.from_gbr(bad_file)


def test_brush_to_dict_and_from_dict_json_round_trip():
    """Valida serialização e reconstrução fiel de Brush via to_dict/from_dict e JSON."""
    orig = Brush(
        name="Calligraphy",
        radius=15.0,
        color=(220, 40, 80, 200),
        hardness=0.7,
        opacity=0.85,
        flow=0.6,
        spacing=0.18,
        roundness=0.3,
        angle=45.0,
        follow_direction=True,
        scatter=0.4,
        size_jitter=0.2,
        angle_jitter=15.0,
        opacity_jitter=0.1,
        pressure_size=True,
        pressure_opacity=True,
        seed=7,
    )
    payload = json.loads(json.dumps(orig.to_dict()))
    restored = Brush.from_dict(payload)
    assert restored == orig


def test_brush_is_hashable_and_distinguishes_tip_shape():
    """Valida que Brush e hashable e diferencia tips com mesmos bytes e shapes distintos."""
    b1 = Brush(radius=10, color=(255, 0, 0, 255))
    b2 = Brush(radius=10, color=(255, 0, 0, 255))
    assert hash(b1) == hash(b2)
    assert len({b1, b2}) == 1

    tip_2x8 = Image(np.full((2, 8), 255, dtype=np.uint8), ImageFormat.GRAY)
    tip_4x4 = Image(np.full((4, 4), 255, dtype=np.uint8), ImageFormat.GRAY)
    b_2x8 = Brush(radius=10, tip=tip_2x8)
    b_4x4 = Brush(radius=10, tip=tip_4x4)

    assert b_2x8 != b_4x4
    assert len({b_2x8, b_4x4}) == 2


def test_brush_to_dict_tracks_has_tip_and_from_dict_validates_missing_tip():
    """Validate that to_dict marks custom tips and from_dict rejects missing tip images."""
    tip = make_square_tip(12)
    brush = Brush(radius=8.0, tip=tip)
    payload = brush.to_dict()

    assert payload["has_tip"] is True
    with pytest.raises(ValueError, match="tip"):
        Brush.from_dict(payload)

    restored = Brush.from_dict(payload, tip=tip)
    assert restored == brush


def test_brush_make_stamp_returns_readonly_cached_array():
    """Ensure cached stamps returned by make_stamp are read-only."""
    brush = Brush(radius=8.0)
    stamp = brush.make_stamp()

    assert stamp.flags.writeable is False
    with pytest.raises(ValueError):
        stamp[0, 0] = 0.0


def test_brush_stroke_handles_fractional_selection_origin():
    """Ensure fractional Selection origins align floor slicing without shape mismatch."""
    mask = Image(np.full((12, 12), 255, dtype=np.uint8), ImageFormat.GRAY)
    sel = Selection(mask, Region.from_rect(10.6, 10.6, 12.0, 12.0))
    brush = Brush(radius=6.0, color=(255, 0, 0, 255), hardness=1.0)

    res = brush.render_stroke([(12.0, 12.0), (20.0, 20.0)], selection=sel)

    assert res is not None
    _, reg = res
    assert reg.x.start >= 10.0
    assert reg.x.end <= 22.0


def test_brush_paint_into_gray_respects_blend_mode():
    """Verify paint_into on GRAY images applies non-NORMAL blend modes instead of ignoring them."""
    base = Image(np.full((40, 40), 100, dtype=np.uint8), ImageFormat.GRAY)
    brush = Brush(radius=8.0, color=(100, 100, 100, 255), hardness=1.0)

    added = brush.paint_into(base, [(20.0, 20.0)], blend_mode=BlendMode.ADD)
    multiplied = brush.paint_into(base, [(20.0, 20.0)], blend_mode=BlendMode.MULTIPLY)

    assert int(added[20, 20].item()) == pytest.approx(200, abs=2)
    assert int(multiplied[20, 20].item()) == pytest.approx(39, abs=2)
