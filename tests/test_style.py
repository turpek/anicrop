from __future__ import annotations

import numpy as np
import pytest

from anicrop import (
    BoundEffect,
    Canvas,
    CanvasFrame,
    CanvasRender,
    Document,
    DropShadowEffect,
    Gradient,
    GradientOverlayEffect,
    GroupLayer,
    Image,
    ImageFormat,
    Layer,
    LayerCache,
    OuterGlowEffect,
    Region,
    StrokeEffect,
    StrokePosition,
    TextLayer,
    Viewport,
    ViewportRender,
)
from anicrop.color import dtype_max_value
from anicrop.composition import clone_layer, clone_text_layer
from anicrop.geometry import FitGroupGeometry
from anicrop.interfaces.cache import Cacheable
from anicrop.transform import mat_rotation, mat_scale

IDENTITY = np.identity(3, dtype=np.float64)


def make_square_image(
    size: int = 40,
    rect: tuple[int, int, int, int] = (12, 12, 16, 16),
    color: tuple[int, int, int, int] = (255, 0, 0, 255),
    fmt: ImageFormat = ImageFormat.RGBA,
    dtype: np.dtype = np.dtype(np.uint8),
) -> Image:
    """Cria uma imagem com quadrado sólido em fundo transparente."""
    base = Image.new((size, size), ImageFormat.RGBA, color=(0, 0, 0, 0), dtype=np.uint8)
    x, y, w, h = rect
    arr = base[...]
    arr[y:y + h, x:x + w] = color
    converted = base.to_format(fmt)
    return converted.to_dtype(dtype)


def make_solid_rgb_image(
    width: int = 30,
    height: int = 30,
    color: tuple[int, int, int] = (200, 100, 50),
) -> Image:
    """Cria uma imagem RGB opaca de cor sólida."""
    return Image.new((width, height), ImageFormat.RGB, color=color, dtype=np.uint8)


def make_aa_circle_image(size: int = 41, radius: float = 10.0) -> Image:
    """Cria um círculo branco com borda anti-aliased suave."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    center = (size - 1) / 2.0
    dist = np.hypot(xx - center, yy - center)
    alpha = np.clip(radius + 0.5 - dist, 0.0, 1.0)
    data = np.zeros((size, size, 4), dtype=np.uint8)
    data[..., :3] = 255
    data[..., 3] = np.round(alpha * 255.0).astype(np.uint8)
    return Image(data, ImageFormat.RGBA)


def test_style_effects_satisfy_cacheable_protocol():
    """Valida que os tres efeitos de estilo satisfazem o protocolo Cacheable."""
    assert isinstance(StrokeEffect(), Cacheable)
    assert isinstance(DropShadowEffect(), Cacheable)
    assert isinstance(OuterGlowEffect(), Cacheable)


def test_stroke_outside_draws_ring_around_square():
    """Valida que StrokeEffect OUTSIDE expande contorno para fora sem sobrescrever o interior."""
    img = make_square_image(size=40, rect=(12, 12, 16, 16), color=(255, 0, 0, 255))
    stroke = StrokeEffect(width=4.0, color=(0, 255, 0, 255), position=StrokePosition.OUTSIDE)

    out = stroke.apply(img, IDENTITY)
    data = out[...]

    assert tuple(data[20, 20]) == (255, 0, 0, 255)
    assert tuple(data[10, 20]) == (0, 255, 0, 255)
    assert tuple(data[20, 10]) == (0, 255, 0, 255)
    assert data[4, 20, 3] == 0


def test_stroke_inside_draws_inner_border_preserving_alpha():
    """Valida que StrokeEffect INSIDE pinta apenas dentro da silhueta preservando alfa zero fora."""
    img = make_square_image(size=40, rect=(12, 12, 16, 16), color=(255, 0, 0, 255))
    stroke = StrokeEffect(width=3.0, color=(0, 0, 255, 255), position=StrokePosition.INSIDE)

    out = stroke.apply(img, IDENTITY)
    data = out[...]

    assert tuple(data[12, 20]) == (0, 0, 255, 255)
    assert tuple(data[20, 20]) == (255, 0, 0, 255)
    assert data[10, 20, 3] == 0


def test_stroke_inside_on_opaque_rgb_preserves_format():
    """Valida que StrokeEffect INSIDE funciona em imagem RGB sem alfa mantendo formato RGB."""
    img = make_solid_rgb_image(width=30, height=30, color=(200, 100, 50))
    stroke = StrokeEffect(width=3.0, color=(0, 255, 0, 255), position=StrokePosition.INSIDE)

    out = stroke.apply(img, IDENTITY)
    data = out[...]

    assert out.format == ImageFormat.RGB
    assert tuple(data[0, 15]) == (0, 255, 0)
    assert tuple(data[15, 15]) == (200, 100, 50)


def test_stroke_center_straddles_silhouette_boundary():
    """Valida que StrokeEffect CENTER pinta metade para dentro e metade para fora da borda."""
    img = make_square_image(size=40, rect=(12, 12, 16, 16), color=(255, 0, 0, 255))
    stroke = StrokeEffect(width=6.0, color=(0, 255, 255, 255), position=StrokePosition.CENTER)

    out = stroke.apply(img, IDENTITY)
    data = out[...]

    assert tuple(data[10, 20]) == (0, 255, 255, 255)
    assert tuple(data[13, 20]) == (0, 255, 255, 255)
    assert tuple(data[20, 20]) == (255, 0, 0, 255)
    assert data[5, 20, 3] == 0


def test_stroke_anti_aliasing_produces_intermediate_alpha_on_circle():
    """Valida que contorno SDF sobre circulo gera transicao suave com alfa intermediario."""
    img = make_aa_circle_image(size=41, radius=10.0)
    stroke = StrokeEffect(width=3.5, color=(0, 0, 255, 255), position=StrokePosition.OUTSIDE)

    out = stroke.apply(img, IDENTITY)
    alpha = out[..., 3]
    intermediate = np.count_nonzero((alpha > 0) & (alpha < 255))

    assert intermediate > 20


@pytest.mark.parametrize(
    "effect",
    [
        pytest.param(StrokeEffect(width=0.0), id="stroke-zero-width"),
        pytest.param(StrokeEffect(width=4.0, opacity=0.0), id="stroke-zero-opacity"),
        pytest.param(StrokeEffect(width=4.0, visible=False), id="stroke-invisible"),
        pytest.param(DropShadowEffect(opacity=0.0), id="shadow-zero-opacity"),
        pytest.param(DropShadowEffect(visible=False), id="shadow-invisible"),
        pytest.param(OuterGlowEffect(opacity=0.0), id="glow-zero-opacity"),
        pytest.param(OuterGlowEffect(visible=False), id="glow-invisible"),
    ],
)
def test_style_effect_noop_and_zero_padding(effect):
    """Valida que efeitos invisiveis ou sem intensidade retornam imagem original e padding zero."""
    img = make_square_image()
    assert effect.get_padding() == (0, 0, 0, 0)
    assert effect.apply(img, IDENTITY) is img


@pytest.mark.parametrize(
    "position, expected",
    [
        pytest.param(StrokePosition.OUTSIDE, (6, 6, 6, 6), id="outside"),
        pytest.param(StrokePosition.CENTER, (4, 4, 4, 4), id="center"),
        pytest.param(StrokePosition.INSIDE, (0, 0, 0, 0), id="inside"),
    ],
)
def test_stroke_get_padding_by_position(position, expected):
    """Valida calculo de padding do StrokeEffect para cada posicao relativa."""
    stroke = StrokeEffect(width=4.0, position=position)
    assert stroke.get_padding() == expected


def test_stroke_get_padding_scales_with_matrix():
    """Valida que get_padding do StrokeEffect acompanha a escala da matriz."""
    stroke = StrokeEffect(width=4.0, position=StrokePosition.OUTSIDE)
    assert stroke.get_padding(mat_scale(2.0, 2.0)) == (10, 10, 10, 10)


@pytest.mark.parametrize(
    "fmt, expected_stroke_pixel",
    [
        pytest.param(ImageFormat.RGBA, (0, 128, 255, 255), id="rgba"),
        pytest.param(ImageFormat.BGRA, (255, 128, 0, 255), id="bgra"),
        pytest.param(ImageFormat.PRGBA, (0, 128, 255, 255), id="prgba"),
        pytest.param(ImageFormat.GRAY_ALPHA, (104, 255), id="gray-alpha"),
    ],
)
def test_stroke_respects_channel_order_across_formats(fmt, expected_stroke_pixel):
    """Valida que StrokeEffect respeita ordem de canais em RGBA, BGRA, PRGBA e GRAY_ALPHA."""
    img = make_square_image(size=40, rect=(12, 12, 16, 16), color=(255, 0, 0, 255), fmt=fmt)
    stroke = StrokeEffect(width=4.0, color=(0, 128, 255, 255), position=StrokePosition.OUTSIDE)

    out = stroke.apply(img, IDENTITY)

    assert out.format == fmt
    assert tuple(out[10, 20]) == expected_stroke_pixel


@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param(np.dtype(np.uint8), id="uint8"),
        pytest.param(np.dtype(np.uint16), id="uint16"),
        pytest.param(np.dtype(np.float32), id="float32"),
    ],
)
def test_stroke_and_shadow_preserve_dtype(dtype):
    """Valida consistencia multi-dtype em uint8, uint16 e float32 para contorno e sombra."""
    img = make_square_image(size=40, rect=(14, 14, 12, 12), color=(255, 0, 0, 255), dtype=dtype)
    stroke = StrokeEffect(width=3.0, color=(0, 255, 0, 255), position=StrokePosition.OUTSIDE)
    shadow = DropShadowEffect(offset=(4.0, 4.0), blur=0.0, opacity=1.0, color=(0, 0, 255, 255))

    out_stroke = stroke.apply(img, IDENTITY)
    out_shadow = shadow.apply(img, IDENTITY)
    max_val = dtype_max_value(dtype)

    assert out_stroke.dtype == dtype
    assert out_shadow.dtype == dtype
    assert out_stroke[12, 20, 1] == pytest.approx(max_val, rel=1e-3, abs=1e-3)
    assert out_shadow[27, 27, 2] == pytest.approx(max_val, rel=1e-3, abs=1e-3)


def test_drop_shadow_global_light_vs_local_space_rotation():
    """Valida que global_light mantem direcao fixa sob rotacao e local gira junto com a matriz."""
    img = make_square_image(size=40, rect=(15, 15, 10, 10), color=(255, 255, 255, 255))
    rot_90 = mat_rotation(90.0)

    shadow_global = DropShadowEffect(
        offset=(8.0, 0.0), blur=0.0, opacity=1.0, color=(0, 0, 0, 255), global_light=True
    )
    shadow_local = DropShadowEffect(
        offset=(8.0, 0.0), blur=0.0, opacity=1.0, color=(0, 0, 0, 255), global_light=False
    )

    out_global = shadow_global.apply(img, rot_90)
    out_local = shadow_local.apply(img, rot_90)

    # global_light: sombra permanece deslocada em +X (direita)
    assert out_global[20, 29, 3] == 255
    assert out_global[29, 20, 3] == 0
    # local: +90 graus gira (8, 0) para (0, 8) (baixo)
    assert out_local[29, 20, 3] == 255
    assert out_local[20, 29, 3] == 0


def test_drop_shadow_spread_and_blur_expand_silhouette():
    """Valida que spread e blur expandem suavemente a sombra ao redor da forma."""
    img = make_square_image(size=50, rect=(20, 20, 10, 10), color=(255, 255, 255, 255))
    shadow = DropShadowEffect(
        offset=(0.0, 0.0), blur=3.0, spread=4.0, opacity=1.0, color=(0, 0, 0, 255)
    )

    out = shadow.apply(img, IDENTITY)
    data = out[...]

    assert tuple(data[25, 25]) == (255, 255, 255, 255)
    assert data[18, 25, 3] > 200
    assert 0 < data[14, 25, 3] < 255


def test_drop_shadow_knockout_hides_shadow_under_semitransparent_fill():
    """Valida que knockout remove a sombra atras do preenchimento semitransparente."""
    img = make_square_image(size=40, rect=(12, 12, 16, 16), color=(255, 0, 0, 128))
    shadow_normal = DropShadowEffect(
        offset=(0.0, 0.0), blur=0.0, opacity=1.0, color=(0, 0, 255, 255), knockout=False
    )
    shadow_knockout = DropShadowEffect(
        offset=(0.0, 0.0), blur=0.0, opacity=1.0, color=(0, 0, 255, 255), knockout=True
    )

    out_normal = shadow_normal.apply(img, IDENTITY)
    out_knockout = shadow_knockout.apply(img, IDENTITY)

    assert out_normal[20, 20, 2] > 60
    assert out_knockout[20, 20, 2] < out_normal[20, 20, 2]


def test_drop_shadow_get_padding_asymmetric_with_and_without_matrix():
    """Valida padding assimetrico da DropShadowEffect em 1x e com rotacao/escala."""
    shadow = DropShadowEffect(offset=(10.0, -4.0), blur=2.0, spread=0.0, global_light=True)
    assert shadow.get_padding() == (10, 16, 2, 0)
    assert shadow.get_padding(mat_scale(2.0, 2.0)) == (20, 32, 4, 0)

    shadow_local = DropShadowEffect(offset=(10.0, 0.0), blur=0.0, global_light=False)
    assert shadow_local.get_padding(mat_rotation(90.0)) == (0, 0, 10, 0)


@pytest.mark.parametrize(
    "fmt, expected_shadow_pixel",
    [
        pytest.param(ImageFormat.BGRA, (255, 0, 0, 255), id="bgra"),
        pytest.param(ImageFormat.PRGBA, (0, 0, 255, 255), id="prgba"),
    ],
)
def test_drop_shadow_respects_bgra_and_prgba(fmt, expected_shadow_pixel):
    """Valida que DropShadowEffect respeita ordem de canais em BGRA e pre-multiplicacao em PRGBA."""
    img = make_square_image(size=40, rect=(10, 10, 10, 10), color=(255, 0, 0, 255), fmt=fmt)
    shadow = DropShadowEffect(offset=(10.0, 10.0), blur=0.0, opacity=1.0, color=(0, 0, 255, 255))

    out = shadow.apply(img, IDENTITY)

    assert out.format == fmt
    assert tuple(out[25, 25]) == expected_shadow_pixel


def test_outer_glow_produces_symmetric_halo_and_padding():
    """Valida simetria espacial e de padding no OuterGlowEffect."""
    img = make_square_image(size=41, rect=(16, 16, 9, 9), color=(255, 255, 255, 255))
    glow = OuterGlowEffect(blur=3.0, spread=2.0, color=(255, 220, 0, 255), opacity=0.9)

    assert glow.get_padding() == (13, 13, 13, 13)

    out = glow.apply(img, IDENTITY)
    top_a = int(out[12, 20, 3])
    bot_a = int(out[28, 20, 3])
    left_a = int(out[20, 12, 3])
    right_a = int(out[20, 28, 3])

    assert top_a > 0
    assert top_a == bot_a == left_a == right_a


def test_stacked_stroke_and_drop_shadow_do_not_clip_padding():
    """Valida soma de paddings ao empilhar StrokeEffect e DropShadowEffect no CanvasRender."""
    canvas = Canvas.from_size(120, 120)
    layer = Layer(make_square_image(size=30, rect=(0, 0, 30, 30), color=(255, 0, 0, 255)))
    layer.transform.translate(35, 35)
    layer.effects.add(StrokeEffect(width=6.0, color=(0, 255, 0, 255), position=StrokePosition.OUTSIDE))
    layer.effects.add(DropShadowEffect(offset=(14.0, 14.0), blur=2.0, opacity=1.0, color=(0, 0, 255, 255)))

    rendered = CanvasRender().render_scene([layer], canvas)

    # Borda direita do layer em x=65; stroke +6 -> x=71; shadow offset +14 -> x=85
    assert rendered[50, 70, 1] == 255
    assert rendered[64, 83, 2] == 255


def test_text_layer_and_group_layer_with_stroke_and_shadow():
    """Valida renderizacao de TextLayer e GroupLayer com contorno SDF e sombra projetada."""
    canvas = Canvas.from_size(260, 140)
    text = TextLayer("AB", font_size=48, color=(255, 255, 255, 255))
    text.transform.translate(50, 35)
    text.effects.add(StrokeEffect(width=3.0, color=(255, 0, 0, 255), position=StrokePosition.OUTSIDE))
    text.effects.add(DropShadowEffect(offset=(6.0, 6.0), blur=2.0, opacity=0.8))

    group = GroupLayer(name="StyledText")
    group.append(text)
    group.effects.add(OuterGlowEffect(blur=3.0, color=(0, 255, 255, 255), opacity=0.7))

    rendered = CanvasRender().render_scene([group], canvas)
    red_pixels = np.count_nonzero((rendered[..., 0] > 180) & (rendered[..., 1] < 80) & (rendered[..., 3] > 100))
    cyan_pixels = np.count_nonzero((rendered[..., 1] > 100) & (rendered[..., 2] > 100) & (rendered[..., 0] < 80))

    assert red_pixels > 20
    assert cyan_pixels > 20


def test_viewport_render_zoom_2x_scales_stroke_without_clipping():
    """Valida que ViewportRender em zoom 2x expande padding corretamente sem cortar o contorno."""
    canvas = Canvas.from_size(100, 100)
    layer = Layer(make_square_image(size=20, rect=(0, 0, 20, 20), color=(255, 0, 0, 255)))
    layer.transform.translate(40, 40)
    layer.effects.add(StrokeEffect(width=5.0, color=(0, 255, 0, 255), position=StrokePosition.OUTSIDE))

    vp = Viewport((200, 200), fit_scale=2.0, canvas=canvas)
    rendered = ViewportRender().render_scene([layer], vp)

    # Em 2x, layer ocupa [80..120], stroke de 5px vira 10px -> [70..130]
    assert rendered[100, 72, 1] == 255
    assert rendered[100, 127, 1] == 255


def test_layer_cache_hits_and_invalidates_on_style_mutation():
    """Valida reutilizacao de cache e invalidacao ao alterar parametros de StrokeEffect e DropShadowEffect."""
    canvas = Canvas.from_size(100, 100)
    layer = Layer(make_square_image(size=20, rect=(0, 0, 20, 20), color=(255, 0, 0, 255)))
    layer.transform.translate(40, 40)
    stroke = StrokeEffect(width=3.0, color=(0, 255, 0, 255), position=StrokePosition.OUTSIDE)
    layer.effects.add(stroke)

    cache = LayerCache()
    cache.register(layer)
    renderer = CanvasRender()

    first = renderer.render_scene([layer], canvas, cache=cache)
    second = renderer.render_scene([layer], canvas, cache=cache)
    assert np.array_equal(first[...], second[...])
    assert first[50, 38, 1] == 255
    assert first[50, 34, 1] == 0

    stroke.width = 7.0
    third = renderer.render_scene([layer], canvas, cache=cache)
    assert third[50, 34, 1] == 255


def test_reactive_document_undo_redo_style_mutations():
    """Valida Undo e Redo automatico ao mutar propriedades de StrokeEffect e DropShadowEffect."""
    doc = Document("StyleDoc", 100, 100, history=True)
    layer = doc.add(Layer(make_square_image(size=20, rect=(0, 0, 20, 20), color=(255, 0, 0, 255)), name="Sq"))
    layer.effects.add(StrokeEffect(width=2.0, color=(0, 255, 0, 255)))
    layer.effects.add(DropShadowEffect(offset=(4.0, 4.0), blur=2.0))

    proxy_stroke = layer.effects[0]
    proxy_shadow = layer.effects[1]

    proxy_stroke.width = 8.0  # type: ignore[attr-defined]
    proxy_shadow.offset = (12.0, 10.0)  # type: ignore[attr-defined]
    assert proxy_stroke.width == 8.0  # type: ignore[attr-defined]
    assert proxy_shadow.offset == (12.0, 10.0)  # type: ignore[attr-defined]

    assert doc.history is not None
    doc.history.undo()
    assert proxy_shadow.offset == (4.0, 4.0)  # type: ignore[attr-defined]
    doc.history.undo()
    assert proxy_stroke.width == 2.0  # type: ignore[attr-defined]

    doc.history.redo()
    assert proxy_stroke.width == 8.0  # type: ignore[attr-defined]
    doc.history.redo()
    assert proxy_shadow.offset == (12.0, 10.0)  # type: ignore[attr-defined]


def test_clone_layer_and_text_layer_isolate_style_effects():
    """Valida que clone_layer e clone_text_layer criam copias independentes dos efeitos de estilo."""
    layer = Layer(make_square_image(size=20, rect=(0, 0, 20, 20)))
    layer.effects.add(BoundEffect.from_layer(layer, StrokeEffect(width=4.0)))
    cloned = clone_layer(layer)

    cloned.effects[0].effect.width = 9.0  # type: ignore[attr-defined]
    assert layer.effects[0].effect.width == 4.0  # type: ignore[attr-defined]

    text = TextLayer("Hi", font_size=24)
    text.effects.add(DropShadowEffect(offset=(5.0, 5.0)))
    cloned_text = clone_text_layer(text)

    cloned_text.effects[0].offset = (15.0, 15.0)  # type: ignore[attr-defined]
    assert text.effects[0].offset == (5.0, 5.0)  # type: ignore[attr-defined]


def test_group_layer_expands_bounds_for_child_and_group_style_padding():
    """Valida que GroupLayer expande bounds com padding dos efeitos dos filhos sem clipping."""
    canvas = Canvas.from_size(140, 140)
    layer = Layer(make_square_image(size=30, rect=(0, 0, 30, 30), color=(255, 0, 0, 255)))
    layer.transform.translate(40, 40)
    layer.effects.add(StrokeEffect(width=6.0, color=(0, 255, 0, 255), position=StrokePosition.OUTSIDE))
    layer.effects.add(DropShadowEffect(offset=(14.0, 14.0), blur=2.0, opacity=1.0, color=(0, 0, 255, 255)))

    group = GroupLayer(name="StyledGroup")
    group.append(layer)
    group.effects.add(OuterGlowEffect(blur=4.0, color=(0, 255, 255, 255), opacity=0.9))

    rendered = CanvasRender().render_scene([group], canvas)
    # Borda do layer em (70, 70); sombra deslocada +14 alcança (84, 84) e glow do grupo vai além
    assert rendered[83, 83, 2] > 100
    assert rendered[88, 88, 1] > 0

    vp = Viewport((210, 210), fit_scale=1.5, canvas=canvas)
    zoomed = ViewportRender().render_scene([group], vp)
    assert zoomed[124, 124, 2] > 100
    assert zoomed[132, 132, 1] > 0


def test_group_layer_auto_bounds_no_overpadding_across_siblings():
    """Valida que grupo automatico une regioes exatas dos filhos sem over-padding entre irmaos."""
    canvas = Canvas.from_size(200, 100)
    child_a = Layer(make_square_image(size=20, rect=(0, 0, 20, 20)))
    child_a.transform.translate(20, 20)
    child_a.effects.add(DropShadowEffect(offset=(20.0, 0.0), blur=0.0, opacity=1.0))

    child_b = Layer(make_square_image(size=20, rect=(0, 0, 20, 20)))
    child_b.transform.translate(120, 20)

    group = GroupLayer(name="AutoGroup")
    group.append(child_a)
    group.append(child_b)

    frame = CanvasFrame(group, canvas)
    assert group.frame.clips_children is False
    assert frame.bounds.x.end == 140.0


def test_group_layer_fit_geometry_clips_child_effects():
    """Valida que FitGroupGeometry recorta efeitos expansivos do filho na moldura do grupo."""
    canvas = Canvas.from_size(120, 120)
    child = Layer(make_square_image(size=30, rect=(0, 0, 30, 30), color=(255, 0, 0, 255)))
    child.transform.translate(40, 40)
    child.effects.add(
        DropShadowEffect(offset=(20.0, 0.0), blur=0.0, opacity=1.0, color=(0, 0, 255, 255))
    )

    group = GroupLayer(name="ClippedGroup")
    group.append(child)
    group.frame = FitGroupGeometry(group, Region.from_rect(40, 40, 35, 35))

    rendered = CanvasRender().render_scene([group], canvas)
    assert group.frame.clips_children is True
    assert rendered[55, 72, 2] == 255
    assert rendered[55, 80, 3] == 0


def test_stroke_outside_does_not_bleed_through_semitransparent_interior():
    """Valida que StrokePosition.OUTSIDE nao vaza cor do contorno sob preenchimento semitransparente."""
    img = make_square_image(size=40, rect=(10, 10, 20, 20), color=(255, 0, 0, 128))
    stroke = StrokeEffect(
        width=3.0, color=(0, 0, 255, 255), position=StrokePosition.OUTSIDE
    )

    out = stroke.apply(img, np.identity(3, dtype=np.float64))

    # Centro do interior semitransparente deve continuar vermelho puro sem azul do stroke
    np.testing.assert_array_equal(out[20, 20], [255, 0, 0, 128])
    # Borda externa do contorno deve ter azul
    assert int(out[20, 8, 2]) > 200


def test_stroke_padding_uses_same_uniform_scale_as_apply():
    """Valida que StrokeEffect.get_padding usa a mesma escala uniforme do apply sob escala anisotropica."""
    stroke = StrokeEffect(width=4.0, position=StrokePosition.OUTSIDE)
    aniso = np.diag([4.0, 1.0, 1.0])

    # Escala uniforme = sqrt(4 * 1) = 2.0 -> pad = ceil(4 * 2) + 2 = 10
    assert stroke.get_padding(aniso) == (10, 10, 10, 10)


def test_gradient_overlay_anchors_to_visible_content_bbox_despite_prior_padding():
    """Ensure GradientOverlayEffect maps [0..1] across the visible silhouette bbox, ignoring transparent padding."""
    padded = Image.new((80, 40), ImageFormat.RGBA, color=(0, 0, 0, 0))
    padded[10:30, 20:60] = [255, 255, 255, 255]
    grad = Gradient.linear([(0.0, (255, 0, 0)), (1.0, (0, 0, 255))], angle=0.0)
    effect = GradientOverlayEffect(grad, opacity=1.0)

    out = effect.apply(padded, IDENTITY)

    # Pixel centers at x=0 and x=39 of a 40px bbox map to ~0.0125 and ~0.9875 (vs 0.256 / 0.744 without bbox anchoring)
    assert int(out[20, 20, 0]) >= 250
    assert int(out[20, 20, 2]) <= 5
    assert int(out[20, 59, 2]) >= 250
    assert int(out[20, 59, 0]) <= 5
    assert int(out[0, 0, 3]) == 0


def test_group_content_crop_allows_drop_shadow_to_project_outside_mask():
    """Ensure industry-standard mask -> effects ordering lets DropShadow project outside a cropped GroupLayer."""
    doc = Document("GroupCropShadow", 140, 140)
    group = GroupLayer(name="CroppedGroup")
    child = Layer(Image.new((100, 100), ImageFormat.RGBA, color=(255, 0, 0, 255)), name="Big")
    child.x = 20.0
    child.y = 20.0
    group.append(child)
    doc.add(group)

    assert doc.content.crop(group, Region.from_rect(40, 40, 40, 40)) is True
    group.effects.add(
        DropShadowEffect(offset=(12, 12), blur=2.0, color=(0, 0, 255, 255), opacity=1.0)
    )

    out = doc.render()

    # Interior of crop is red
    assert int(out[60, 60, 0]) == 255
    # Area outside crop in shadow direction has blue shadow (not clipped away by crop mask)
    assert int(out[86, 86, 2]) > 200
    assert int(out[86, 86, 3]) > 200
    # Area outside crop away from shadow stays transparent
    assert int(out[25, 25, 3]) == 0
