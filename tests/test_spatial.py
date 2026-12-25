import re

import numpy as np
import pytest
from pytest import raises

from anicrop.spatial import IntSpan, Point, Region, Span, SpanError


def test_Span_com_start_padrao():
    assert Span(5) == Span(0, 5)


@pytest.mark.parametrize("value", [-5, 0, 5], ids=["-5", "0", "5"])
def test_Span_com_start_variado(value):
    span = Span(value, 5)
    assert span.start == value
    assert span.length == 5

    end_expect = value + 5
    assert span.end == end_expect


@pytest.mark.parametrize("value", [-1, 0], ids=["-1", "0"])
def test_Span_com_valores_de_length_invalidos(value):
    with raises(
        ValueError, match=re.escape(f"length must be greater than 0 (length={value})")
    ):
        Span(value)


def test_Span_expand_com_valor_negativo():
    expect = (
        "Margin for expand() must be non-negative. To contract "
        "the span, use the shrink() method with a positive value."
    )
    with raises(ValueError) as excinfo:
        Span(0, 10).expand(-1)
    result = str(excinfo.value)
    assert result == expect


@pytest.mark.parametrize("expand", [0, 1, 5], ids=["expand=0", "expand=1", "expand=5"])
@pytest.mark.parametrize("start", [-1, 0, 1], ids=["start=-1", "start=0", "start=1"])
def test_Span_expand_com_varios_valores_de_expand_e_start(start, expand):
    span = Span(start, 10).expand(expand)
    assert span == Span(start - expand, 10 + 2 * expand)


def test_Span_expand_com_after():
    span = Span(1, 10).expand(after=1)
    assert span == Span(1, 11)


def test_Span_expand_com_before():
    span = Span(1, 10).expand(before=1)
    assert span == Span(0, 11)


def test_Span_expand_com_both():
    span = Span(1, 10).expand(both=1)
    assert span == Span(0, 12)


def test_Span_expand_com_both_e_after():
    span = Span(1, 10).expand(both=1, after=3)
    assert span == Span(0, 12)


def test_Span_shrink_com_valor_negativo():
    expect = (
        "Margin for shrink() must be non-negative. To contract "
        "To expand the span, use the expand() method with a positive margin."
    )
    with raises(ValueError) as excinfo:
        Span(0, 2).shrink(-1)
    result = str(excinfo.value)
    assert result == expect


@pytest.mark.parametrize("shrink", [0, 1, 4], ids=["shrink=0", "shrink=1", "shrink=4"])
@pytest.mark.parametrize("start", [-1, 0, 1], ids=["start=-1", "start=0", "start=1"])
def test_Span_shrink_com_varios_valores_de_both_e_start(shrink, start):
    span = Span(start, 10).shrink(shrink)
    assert span == Span(start + shrink, 10 - shrink * 2)


@pytest.mark.parametrize(
    "before, after, expect",
    [
        (2, 3, (2, 5)),
        (100, 0, (9, 1)),
        (0, 100, (0, 1)),
    ],
    ids=["(2,3)", "(100,0)", "(0,100)"],
)
def test_Span_shrink_com_varios_valores_after_e_before(before, after, expect):
    span = Span(0, 10).shrink(before=before, after=after)
    assert span == Span(*expect)


@pytest.mark.parametrize(
    "before, after, expect",
    [
        (5, 5, (-45, 10)),
        (100, 100, (-31, 1)),
    ],
    ids=["(5,5)", "(100,100)"],
)
def test_Span_shrink_com_varios_valores_after_e_before_e_start_negativo(
    before, after, expect
):
    span = Span(-50, 20).shrink(before=before, after=after)
    assert span == Span(*expect)


def test_Span_deslocamento_para_direita():
    span = Span(3, 10) + 5
    assert span == Span(8, 10)


def test_Span_deslocamento_para_esquerda():
    span = Span(3, 10) - 2
    assert span == Span(1, 10)


def test_Span_deslocamento_para_esquerda_com_offset_maior_que_start():
    span = Span(3, 10) - 5
    assert span == Span(-2, 10)


def test_Span_deslocamento_para_direita_com_span():
    span = Span(3, 10) + Span(5, 8)
    assert span == Span(8, 10)


def test_Span_deslocamento_para_esquerda_com_span():
    span = Span(3, 10) - Span(2, 8)
    assert span == Span(1, 10)


def test_Span_deslocamento_para_esquerda_com_offset_maior_que_start_com_span():
    span = Span(3, 10) - Span(5, 15)
    assert span == Span(-2, 10)


def test_Span_uniao_de_dois_span():
    span = Span(6, 15) | Span(2, 10)
    assert span == Span(2, 19)


def test_Span_sobreposicao_de_dois_span():
    span = Span(6, 15) & Span(2, 10)
    assert span == Span(6, 6)


def test_Span_sobreposicao_de_dois_span_sem_sobreposicao():
    expect = "no overlap between spans."
    with raises(SpanError) as excinfo:
        Span(6, 9) & Span(15, 15)
    result = str(excinfo.value)
    assert result == expect


def test_Span_overlaps_de_dois_span():
    span = Span(6, 9)
    assert span.overlaps(Span(2, 8))


def test_Span_overlaps_de_dois_span_sem_sobreposicao():
    span = Span(6, 9)
    assert not span.overlaps(Span(15, 15))


def test_Span_offset_to_com_distancia_poisitiva():
    result = Span(2, 8).offset_to(Span(6, 9))
    assert result == 4


def test_Span_offset_to_com_distancia_negativa():
    result = Span(6, 9).offset_to(Span(2, 9))
    assert result == -4


@pytest.mark.parametrize(
    "value, expect",
    [
        ([None], (0, 10)),
        ([5], (5, 10)),
        ([Span(5, 20)], (5, 20)),
    ],
    ids=["none", "start", "span"],
)
def test_Span_replace(value, expect):
    span = Span(0, 10)
    assert span.replace(*value) == Span(*expect)


def test_duas_Region_iguais():
    assert Region(Span(0, 10), Span(0, 5)) == Region(Span(0, 10), Span(0, 5))


def test_Region_deslocamento_para_direita_no_eixo_xy():
    region = Region.from_size(10, 5) + (2, 3)
    assert region == Region(Span(2, 10), Span(3, 5))


def test_Region_deslocamento_para_direita_no_eixo_x():
    region = Region.from_size(10, 5) + (2, 0)
    assert region == Region(Span(2, 10), Span(5))


def test_Region_deslocamento_para_direita_no_eixo_y():
    region = Region(Span(10), Span(5)) + (0, 3)
    assert region == Region(Span(10), Span(3, 5))


def test_Region_deslocamento_para_esquerda_no_eixo_xy():
    region = Region(Span(5, 5), Span(10, 5)) - (2, 3)
    assert region == Region(Span(3, 5), Span(7, 5))


def test_Region_deslocamento_para_esquerda_no_eixo_x():
    region = Region(Span(5, 5), Span(10, 5)) - (2, 0)
    assert region == Region(Span(3, 5), Span(10, 5))


def test_Region_deslocamento_para_esquerda_no_eixo_y():
    region = Region(Span(5, 5), Span(10, 5)) - (0, 3)
    assert region == Region(Span(5, 5), Span(7, 5))


def test_Region_deslocamento_para_direita_com_Region():
    region = Region(Span(10), Span(5)) + Region(Span(2, 8), Span(3, 12))
    assert region == Region(Span(2, 10), Span(3, 5))


def test_Region_deslocamento_positivo_nos_eixos_xy_com_int():
    region = Region.from_size(10, 5) + 2
    assert region == Region(Span(2, 10), Span(2, 5))


def test_Region_deslocamento_negativo_nos_eixos_xy_com_int():
    region = Region(Span(5, 5), Span(10, 5)) - 2
    assert region == Region(Span(3, 5), Span(8, 5))


def test_Region_deslocamento_positivo_nos_eixos_xy_com_tupla():
    region = Region.from_size(10, 5) + (2, 3)
    assert region == Region(Span(2, 10), Span(3, 5))


def test_Region_deslocamento_negativo_nos_eixos_xy_com_tupla():
    region = Region(Span(5, 5), Span(10, 5)) - (2, 3)
    assert region == Region(Span(3, 5), Span(7, 5))


def test_Region_deslocamento_positivo_com_tipo_errado():
    expect = r"offset must be a number, a \(x, y\) tuple, a Point, or a Region instance \(got list\)"
    with raises(TypeError, match=expect):
        Region.from_size(10, 5) + [2, 3]


def test_Region_deslocamento_negativo_com_tipo_errado():
    expect = r"offset must be a number, a \(x, y\) tuple, a Point, or a Region instance \(got list\)"
    with raises(TypeError, match=expect):
        Region(Span(2, 10), Span(5, 12)) - [2, 3]


def test_Region_uniao_de_duas_regioes():
    region = Region(Span(5, 5), Span(10, 5)) | Region(Span(7, 13), Span(12, 13))
    assert region == Region(Span(5, 15), Span(10, 15))


def test_Region_sobreposicao_de_duas_regioes():
    region = Region(Span(5, 5), Span(10, 5)) & Region(Span(7, 13), Span(12, 13))
    assert region == Region(Span(7, 3), Span(12, 3))


def test_Region_overlaps_no_eixo_xy():
    region = Region(Span(5, 5), Span(10, 5))
    assert region.overlaps(Region(Span(7, 13), Span(12, 13)))


def test_Region_overlaps_no_eixo_x():
    region = Region(Span(5, 5), Span(10, 5))
    assert not region.overlaps(Region(Span(15, 5), Span(12, 13)))


def test_Region_overlaps_no_eixo_y():
    region = Region(Span(5, 5), Span(10, 5))
    assert not region.overlaps(Region(Span(15, 5), Span(22, 3)))


def test_Region_area():
    region = Region(Span(5, 5), Span(10, 5))
    assert region.area == 25


def test_Region_width():
    region = Region(Span(5, 5), Span(10, 5))
    assert region.width == 5


def test_Region_height():
    region = Region(Span(5, 5), Span(10, 5))
    assert region.height == 5


def test_Region_expand_em_no_eixo_xy():
    region = Region(Span(5, 5), Span(10, 5)).expand((5, 5))
    assert region == Region(Span(0, 15), Span(5, 15))


def test_Region_expand_em_no_eixo_x():
    region = Region(Span(5, 5), Span(10, 5)).expand((5, 0))
    assert region == Region(Span(0, 15), Span(10, 5))


def test_Region_expand_em_no_eixo_y():
    region = Region(Span(5, 5), Span(10, 5)).expand((0, 5))
    assert region == Region(Span(5, 5), Span(5, 15))


def test_Region_expand_left_e_top():
    region = Region(Span(5, 5), Span(10, 5)).expand(left=5, top=5)
    assert region == Region(Span(0, 10), Span(5, 10))


def test_Region_expand_right_e_bottom():
    region = Region(Span(5, 5), Span(10, 5)).expand(right=5, bottom=5)
    assert region == Region(Span(5, 10), Span(10, 10))


def test_Region_shrink_em_no_eixo_xy():
    region = Region(Span(0, 15), Span(10, 15)).shrink((5, 5))
    assert region == Region(Span(5, 5), Span(15, 5))


def test_Region_shrink_em_no_eixo_x():
    region = Region(Span(0, 15), Span(10, 15)).shrink((5, 0))
    assert region == Region(Span(5, 5), Span(10, 15))


def test_Region_shrink_em_no_eixo_y():
    region = Region(Span(0, 15), Span(10, 15)).shrink((0, 5))
    assert region == Region(Span(0, 15), Span(15, 5))


def test_Region_shrink_left_e_top():
    region = Region(Span(0, 15), Span(10, 15)).shrink(left=5, top=5)
    assert region == Region(Span(5, 10), Span(15, 10))


def test_Region_shrink_right_e_bottom():
    region = Region(Span(0, 15), Span(10, 15)).shrink(right=5, bottom=5)
    assert region == Region(Span(0, 10), Span(10, 10))


def test_Region_offset_positivo():
    region = Region(Span(50, 110), Span(55, 135))
    result = Region(Span(0, 15), Span(10, 15)).offset_to(region)
    assert result == (50, 45)


def test_Region_offset_negativo():
    region = Region(Span(0, 15), Span(10, 15))
    result = Region(Span(50, 110), Span(55, 135)).offset_to(region)
    assert result == (-50, -45)


def test_Region_overlap_with_regionB_em_regionA():
    regionA = Region(Span(0, 1920), Span(437, 1080))
    regionB = Region(Span(236, 1970), Span(0, 1080))
    result = regionA.overlap_with(regionB)
    assert result == Region(Span(236, 1684), Span(0, 643))


def test_Region_overlap_with_regionA_em_regionB():
    regionA = Region(Span(0, 1920), Span(437, 1080))
    regionB = Region(Span(236, 1970), Span(0, 1080))
    result = regionB.overlap_with(regionA)
    assert result == Region(Span(0, 1684), Span(437, 643))


def test_Region_overlap_with_regionB_nao_sobreposto_regionA():
    with raises(ValueError, match="no overlap: 'other' out of bounds"):
        regionA = Region(Span(0, 1920), Span(437, 1080))
        regionB = Region(Span(2206, 1639), Span(1880, 1220))
        regionB.overlap_with(regionA)


def test_Span_offset_to_anchor_end():
    span1 = Span(-4, 58)  # end = 54
    span2 = Span(0, 54)  # end = 54
    assert span1.offset_to(span2, anchor_end=True) == 0

    span3 = Span(0, 50)  # end = 50
    assert span1.offset_to(span3, anchor_end=True) == -4


def test_Region_offset_to_anchor_end():
    region1 = Region(Span(-4, 58), Span(-4, 58))  # end = (54, 54)
    region2 = Region(Span(0, 50), Span(0, 50))  # end = (50, 50)
    result = region1.offset_to(region2, anchor_end=True)
    assert result == (-4, -4)


def test_Span_slack():
    target = Span(10, 40)
    reference = Span(100, 200)

    # slack é o espaço extra que a referência tem em relação ao target
    assert target.slack(reference) == 160

    # se invertermos, o slack é negativo (a referência é menor)
    assert reference.slack(target) == -160


@pytest.mark.parametrize(
    "factor, expect_start",
    [
        (0.0, 100),  # align left: ref.start + 160 * 0.0
        (0.5, 180),  # align center: ref.start + 160 * 0.5
        (1.0, 260),  # align right: ref.start + 160 * 1.0
    ],
)
def test_Span_align(factor, expect_start):
    target = Span(10, 40)
    reference = Span(100, 200)

    novo_span = target.align(reference, factor)

    # O método deve retornar um NOVO Span com o mesmo tamanho da origem,
    # mas com o start deslocado para o alinhamento.
    assert novo_span == Span(expect_start, target.length)


def test_Region_align():
    target = Region(Span(10, 40), Span(10, 30))
    reference = Region(Span(100, 200), Span(200, 300))

    # Alinhando no centro (0.5) em ambos os eixos
    aligned_region = target.align(reference, 0.5, 0.5)

    # Verifica se os tamanhos se mantiveram
    assert aligned_region.x.length == 40
    assert aligned_region.y.length == 30

    # Verifica a nova posição (os mesmos 180 e 335 do nosso exemplo!)
    assert aligned_region.x.start == 180
    assert aligned_region.y.start == 335


@pytest.mark.parametrize(
    "value, expect",
    [
        ({}, (0, 0, 10, 10)),
        ({"x": 5}, (5, 0, 10, 10)),
        ({"x": Span(5, 20)}, (5, 0, 20, 10)),
        ({"y": 5}, (0, 5, 10, 10)),
        ({"y": Span(5, 20)}, (0, 5, 10, 20)),
    ],
    ids=["none", "start_x", "span_x", "start_y", "span_y"],
)
def test_Region_replace(value, expect):
    region = Region.from_size(10, 10)
    assert region.replace(**value) == Region.from_rect(*expect)


@pytest.mark.parametrize(
    "source, bounds, x_factor, y_factor, expected",
    [
        pytest.param(
            (0, 0, 200, 100),
            (0, 0, 100, 100),
            0.5,
            0.5,
            (0, 25, 100, 50),
            id="contain_wider_center",
        ),
        pytest.param(
            (0, 0, 100, 200),
            (0, 0, 100, 100),
            0.5,
            0.5,
            (25, 0, 50, 100),
            id="contain_taller_center",
        ),
        pytest.param(
            (0, 0, 200, 100),
            (10, 20, 100, 100),
            0.0,
            0.0,
            (10, 20, 100, 50),
            id="contain_top_left",
        ),
        pytest.param(
            (0, 0, 200, 100),
            (10, 20, 100, 100),
            1.0,
            1.0,
            (10, 70, 100, 50),
            id="contain_bottom_right",
        ),
    ],
)
def test_region_fit_contain(source, bounds, x_factor, y_factor, expected):
    """Valida que fit_contain escala proporcionalmente para caber nos limites e alinha com os fatores."""
    src_region = Region.from_rect(*source)
    ref_region = Region.from_rect(*bounds)
    result = src_region.fit_contain(ref_region, x_factor, y_factor)
    assert result == Region.from_rect(*expected)


@pytest.mark.parametrize(
    "source, bounds, x_factor, y_factor, expected",
    [
        pytest.param(
            (0, 0, 200, 100),
            (0, 0, 100, 100),
            0.5,
            0.5,
            (-50, 0, 200, 100),
            id="cover_wider_center",
        ),
        pytest.param(
            (0, 0, 100, 200),
            (0, 0, 100, 100),
            0.5,
            0.5,
            (0, -50, 100, 200),
            id="cover_taller_center",
        ),
        pytest.param(
            (0, 0, 200, 100),
            (10, 20, 100, 100),
            0.0,
            0.0,
            (10, 20, 200, 100),
            id="cover_top_left",
        ),
    ],
)
def test_region_fit_cover(source, bounds, x_factor, y_factor, expected):
    """Valida que fit_cover escala proporcionalmente para cobrir os limites e alinha com os fatores."""
    src_region = Region.from_rect(*source)
    ref_region = Region.from_rect(*bounds)
    result = src_region.fit_cover(ref_region, x_factor, y_factor)
    assert result == Region.from_rect(*expected)


@pytest.mark.parametrize(
    "source, target_width, expected",
    [
        pytest.param((10, 20, 200, 100), 400, (10, 20, 400, 200), id="expand_width"),
        pytest.param((10, 20, 200, 100), 100, (10, 20, 100, 50), id="shrink_width"),
    ],
)
def test_region_scale_width(source, target_width, expected):
    """Valida que scale_width ajusta a largura e calcula a altura proporcional mantendo a posicao."""
    src_region = Region.from_rect(*source)
    result = src_region.scale_width(target_width)
    assert result == Region.from_rect(*expected)


@pytest.mark.parametrize(
    "source, target_height, expected",
    [
        pytest.param((10, 20, 100, 200), 400, (10, 20, 200, 400), id="expand_height"),
        pytest.param((10, 20, 100, 200), 100, (10, 20, 50, 100), id="shrink_height"),
    ],
)
def test_region_scale_height(source, target_height, expected):
    """Valida que scale_height ajusta a altura e calcula a largura proporcional mantendo a posicao."""
    src_region = Region.from_rect(*source)
    result = src_region.scale_height(target_height)
    assert result == Region.from_rect(*expected)


def test_region_scale_width_invalid_raises_value_error():
    """Valida que scale_width lanca ValueError para largura nao positiva."""
    region = Region.from_size(100, 100)
    with pytest.raises(ValueError, match="Width must be positive"):
        region.scale_width(0)


def test_region_scale_height_invalid_raises_value_error():
    """Valida que scale_height lanca ValueError para altura nao positiva."""
    region = Region.from_size(100, 100)
    with pytest.raises(ValueError, match="Height must be positive"):
        region.scale_height(-10)


@pytest.mark.parametrize(
    "start, length, expected_start, expected_stop",
    [
        pytest.param(10, 50, 10, 60, id="pure_integers"),
        pytest.param(10.4, 20.3, 10, 30, id="subpixel_round_down"),
        pytest.param(10.6, 20.7, 11, 32, id="subpixel_round_up"),
        pytest.param(5.0, 0.2, 5, 6, id="subpixel_minimum_length_one"),
        pytest.param(-5.2, 10.0, -5, 5, id="negative_start_coordinate"),
    ],
)
def test_span_to_slice(start, length, expected_start, expected_stop):
    """Valida que Span.to_slice gera slices discretos garantindo length exato."""
    span = Span(start, length)
    sl = span.to_slice()
    assert sl == slice(expected_start, expected_stop)
    assert (sl.stop - sl.start) == (expected_stop - expected_start)


@pytest.mark.parametrize(
    "mode, expected_start, expected_stop",
    [
        pytest.param("round", 10, 30, id="mode_round"),
        pytest.param("floor", 10, 30, id="mode_floor"),
        pytest.param("ceil", 11, 32, id="mode_ceil"),
    ],
)
def test_span_to_slice_modes(mode, expected_start, expected_stop):
    """Valida que Span.to_slice respeita o modo de quantizacao solicitado."""
    span = Span(10.4, 20.3)
    sl = span.to_slice(mode=mode)
    assert sl == slice(expected_start, expected_stop)


def test_region_to_slice_tuple_order():
    """Valida que Region.to_slice retorna a tupla (slice_y, slice_x) no padrao matricial."""
    region = Region(Span(10.4, 30.2), Span(20.6, 40.8))
    slice_y, slice_x = region.to_slice()
    assert slice_y == slice(21, 62)
    assert slice_x == slice(10, 40)


def test_region_to_slice_numpy_direct_indexing():
    """Valida a indexacao direta de array NumPy utilizando region.to_slice()."""
    arr = np.zeros((100, 100), dtype=np.uint8)
    region = Region.from_rect(10.4, 20.2, 30.3, 40.4)

    sliced = arr[region.to_slice()]
    assert sliced.shape == (40, 30)


def test_span_to_int_method():
    """Valida o metodo to_int em Span retornando instancia com inteiros discretos."""
    span = Span(10.4, 20.7)
    int_span = span.to_int()
    assert int_span == Span(10, 21)


def test_region_to_int_method():
    """Valida o metodo to_int em Region retornando instancia com Spans inteiros discretos."""
    region = Region(Span(10.4, 20.7), Span(30.2, 40.9))
    int_region = region.to_int()
    assert int_region == Region(Span(10, 21), Span(30, 41))


@pytest.mark.parametrize(
    ("p1", "p2", "expected"),
    [
        (Point(10.0, 20.0), Point(10.0, 20.0), True),
        (Point(10.0, 20.0), (10.0, 20.0), True),
        (Point(10.0, 20.0), [10.0, 20.0], True),
        (Point(10.0, 20.0), Point(10.00005, 20.00005), True),
        (Point(10.0, 20.0), Point(10.001, 20.0), False),
        (Point(10.0, 20.0), "invalid", False),
    ],
    ids=["exact_point", "tuple", "list", "within_epsilon", "beyond_epsilon", "non_point"],
)
def test_point_equality(p1, p2, expected):
    """Valida comparacoes de igualdade da classe Point respeitando tolerancia analitica."""
    assert (p1 == p2) is expected


def test_point_is_unhashable():
    """Valida que Point é não-hashável para prevenir inconsistências com igualdade aproximada."""
    p = Point(10.00001, 20.00001)
    with pytest.raises(TypeError, match="unhashable"):
        hash(p)


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("round", (10, 21)),
        ("floor", (10, 20)),
        ("ceil", (11, 21)),
    ],
    ids=["round", "floor", "ceil"],
)
def test_point_to_int_modes(mode, expected):
    """Valida conversao discreta do Point para inteiros sob diferentes modos de arredondamento."""
    p = Point(10.4, 20.7)
    assert p.to_int(mode=mode) == expected


@pytest.mark.parametrize(
    ("start", "length", "expected_start", "expected_length"),
    [
        pytest.param(10.4, 20.3, 10, 21, id="fractional_both_edges"),
        pytest.param(10.0, 20.0, 10, 20, id="exact_integers"),
        pytest.param(39.99999999999999, 20.00000000000002, 40, 20, id="float_noise_near_int"),
        pytest.param(-2.3, 5.1, -3, 6, id="negative_start"),
        pytest.param(5.2, 0.1, 5, 1, id="subpixel_length"),
    ],
)
def test_span_round_out_encloses_interval(
    start: float, length: float, expected_start: int, expected_length: int
):
    """Valida que Span.round_out engloba todo o intervalo continuo sem drift de ponto flutuante."""
    span = Span(start, length).round_out()
    assert span == Span(expected_start, expected_length)
    assert span.to_slice() == slice(expected_start, expected_start + expected_length)


def test_region_round_out_and_to_slice():
    """Valida que Region.round_out alinha ambos os eixos para fora mantendo compatibilidade com to_slice."""
    region = Region.from_rect(10.4, 39.99999999999999, 20.3, 20.00000000000002)
    rounded = region.round_out()
    assert rounded == Region.from_rect(10, 40, 21, 20)
    assert rounded.to_slice() == (slice(40, 60), slice(10, 31))


def test_point_to_int_ignores_floating_point_noise():
    """Valida que Point.to_int em floor/ceil ignora ruido de ponto flutuante na casa de 1e-14."""
    p = Point(39.99999999999999, 60.00000000000001)
    assert p.to_int(mode="floor") == (40, 60)
    assert p.to_int(mode="ceil") == (40, 60)


def test_int_span_stores_strict_ints_and_supports_default_start():
    """Ensure IntSpan keeps exact int start and length with default start=0."""
    span = IntSpan(10)
    shifted = IntSpan(-3, 5)

    assert type(span.start) is int
    assert type(span.length) is int
    assert span == IntSpan(0, 10)
    assert shifted.end == 2
    assert type(shifted.end) is int
    assert span.to_int() is span
    assert span.round_out() is span
    assert shifted.to_slice() == slice(-3, 2)


@pytest.mark.parametrize(
    ("args", "exc_type"),
    [
        pytest.param((1.5,), TypeError, id="float_length"),
        pytest.param((0.5, 10), TypeError, id="float_start"),
        pytest.param((True,), TypeError, id="bool_length"),
        pytest.param((False, 10), TypeError, id="bool_start"),
        pytest.param((0,), ValueError, id="zero_length"),
        pytest.param((-2,), ValueError, id="negative_length"),
    ],
)
def test_int_span_rejects_invalid_arguments(args, exc_type):
    """Reject non-int, bool, or non-positive IntSpan arguments."""
    with raises(exc_type):
        IntSpan(*args)


@pytest.mark.parametrize(
    ("result", "expected_type", "expected"),
    [
        pytest.param(IntSpan(2, 10) + 3, IntSpan, IntSpan(5, 10), id="add_int"),
        pytest.param(IntSpan(2, 10) - 3, IntSpan, IntSpan(-1, 10), id="sub_int"),
        pytest.param(
            IntSpan(2, 10) + IntSpan(4, 3), IntSpan, IntSpan(6, 10), id="add_int_span"
        ),
        pytest.param(
            IntSpan(0, 10) & IntSpan(4, 10), IntSpan, IntSpan(4, 6), id="and_int_span"
        ),
        pytest.param(
            IntSpan(0, 10) | IntSpan(4, 10), IntSpan, IntSpan(0, 14), id="or_int_span"
        ),
        pytest.param(
            IntSpan(2, 10).expand(3), IntSpan, IntSpan(-1, 16), id="expand_int"
        ),
        pytest.param(
            IntSpan(0, 10).shrink(before=2, after=3),
            IntSpan,
            IntSpan(2, 5),
            id="shrink_int",
        ),
        pytest.param(
            IntSpan(0, 10).align(IntSpan(0, 20), 1),
            IntSpan,
            IntSpan(10, 10),
            id="align_int_factor",
        ),
        pytest.param(
            IntSpan(0, 10).replace(4), IntSpan, IntSpan(4, 10), id="replace_int"
        ),
        pytest.param(IntSpan(2, 10) + 0.5, Span, Span(2.5, 10.0), id="promote_add_float"),
        pytest.param(IntSpan(2, 10) - 0.5, Span, Span(1.5, 10.0), id="promote_sub_float"),
        pytest.param(
            IntSpan(0, 10) & Span(4.5, 10.0),
            Span,
            Span(4.5, 5.5),
            id="promote_and_span",
        ),
        pytest.param(
            IntSpan(0, 10) | Span(4.5, 10.0),
            Span,
            Span(0.0, 14.5),
            id="promote_or_span",
        ),
        pytest.param(
            IntSpan(2, 10).expand(after=1.5),
            Span,
            Span(2.0, 11.5),
            id="promote_expand_float",
        ),
        pytest.param(
            IntSpan(0, 10).shrink(before=1.5),
            Span,
            Span(1.5, 8.5),
            id="promote_shrink_float",
        ),
        pytest.param(
            IntSpan(0, 10).align(IntSpan(0, 20), 0.5),
            Span,
            Span(5.0, 10.0),
            id="promote_align_float_factor",
        ),
        pytest.param(
            IntSpan(0, 10).replace(4.5), Span, Span(4.5, 10.0), id="promote_replace_float"
        ),
    ],
)
def test_int_span_closure_and_promotion(result, expected_type, expected):
    """Preserve IntSpan for integer operations and promote to Span for floats."""
    assert type(result) is expected_type
    assert result == expected


def test_int_span_equality_with_span_is_symmetric():
    """Compare IntSpan strictly with IntSpan and numerically with Span."""
    assert IntSpan(0, 10) == Span(0.0, 10.0)
    assert Span(0.0, 10.0) == IntSpan(0, 10)
    assert IntSpan(0, 10) != IntSpan(0, 11)
    assert Span(0.0, 10.0).to_int() == IntSpan(0, 10)
    assert type(Span(0.0, 10.0).to_int()) is IntSpan


def test_region_to_int_returns_int_span_region_with_int_properties_and_promotion():
    """Keep Region[IntSpan] closed under integer ops and promote when mixed with floats."""
    subpixel = Region.from_rect(0.0, 0.0, 0.3, 10.0)
    discrete = subpixel.to_int()

    assert type(discrete.x) is IntSpan
    assert type(discrete.y) is IntSpan
    assert discrete.size == (1, 10)
    assert type(discrete.size[0]) is int
    assert type(discrete.size[1]) is int
    assert type(discrete.top_left[0]) is int
    assert type(discrete.bottom_right[0]) is int

    shifted = discrete + (5, 2)
    assert type(shifted.x) is IntSpan
    assert shifted == Region(IntSpan(5, 1), IntSpan(2, 10))

    expanded = discrete.expand(left=2)
    assert type(expanded.x) is IntSpan
    assert expanded.x == IntSpan(-2, 3)

    overlap = Region(IntSpan(0, 20), IntSpan(0, 20)).overlap_with(
        Region(IntSpan(5, 10), IntSpan(4, 8))
    )
    assert type(overlap.x) is IntSpan
    assert overlap == Region(IntSpan(5, 10), IntSpan(4, 8))

    promoted_shift = discrete + (0.5, 0)
    assert type(promoted_shift.x) is Span
    assert type(promoted_shift.y) is Span

    promoted_expand = discrete.expand(left=1.5)
    assert type(promoted_expand.x) is Span
    assert type(promoted_expand.y) is Span

    mixed_ctor = Region(IntSpan(0, 5), Span(0.0, 5.0))
    assert type(mixed_ctor.x) is Span
    assert type(mixed_ctor.y) is Span

    promoted_replace = discrete.replace(x=2.5)
    assert type(promoted_replace.x) is Span
    assert type(promoted_replace.y) is Span
