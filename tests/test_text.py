from __future__ import annotations

import copy

import numpy as np
import pytest

from anicrop import (
    BoundEffect,
    Canvas,
    CanvasRender,
    Document,
    EditText,
    GroupLayer,
    Image,
    ImageFormat,
    Layer,
    LayerCache,
    Region,
    Span,
    TextAlign,
    TextLayer,
    Viewport,
)
from anicrop.composition import clone_node
from anicrop.filter import BlurFilter
from anicrop.layout import anchor_point
from anicrop.text import (
    OpenCVTextRenderer,
    PyvipsTextRenderer,
    _pad_glyph_straight_alpha,
    get_default_text_renderer,
    get_text_renderer,
    set_default_text_renderer,
)

RENDERER_NAMES = ["vips", "opencv"]


def make_solid_image(
    w: int = 100,
    h: int = 100,
    color: tuple[int, int, int, int] = (0, 0, 255, 255),
) -> Image:
    """Cria uma imagem RGBA sólida para testes de composição."""
    arr = np.empty((h, w, 4), dtype=np.uint8)
    arr[..., 0] = color[0]
    arr[..., 1] = color[1]
    arr[..., 2] = color[2]
    arr[..., 3] = color[3]
    return Image(arr, ImageFormat.RGBA)


def make_rect_mask(w: int, h: int, fill: int = 255) -> Image:
    """Cria uma máscara em escala de cinza sólida."""
    arr = np.full((h, w), fill, dtype=np.uint8)
    return Image(arr, ImageFormat.GRAY)


# ============================================================================
# 1. EditText — Modelo e Edição
# ============================================================================


def test_edit_text_defaults_and_color_normalization():
    """Valida valores padrão de EditText e normalização de cor RGB para RGBA."""
    et = EditText("Olá", color=(10, 20, 30))
    assert et.text == "Olá"
    assert str(et) == "Olá"
    assert len(et) == 3
    assert et.color == (10, 20, 30, 255)
    assert et.font == "sans"
    assert et.font_size == 24.0
    assert et.align == TextAlign.LEFT
    assert et.bold is False
    assert et.italic is False
    assert et.underline is False
    assert et.strikethrough is False


def test_edit_text_color_clamping():
    """Garante que componentes fora de [0, 255] são clampados corretamente."""
    et = EditText("A", color=(-10, 300, 128, 999))
    assert et.color == (0, 255, 128, 255)


@pytest.mark.parametrize(
    ("kwargs", "exc_type"),
    [
        pytest.param({"text": 123}, TypeError, id="non_str_text"),
        pytest.param({"text": "ok", "font_size": 0}, ValueError, id="zero_font_size"),
        pytest.param({"text": "ok", "font_size": -5}, ValueError, id="neg_font_size"),
        pytest.param({"text": "ok", "color": (255, 0)}, ValueError, id="invalid_color_len"),
    ],
)
def test_edit_text_validation_errors(kwargs, exc_type):
    """Garante que entradas inválidas em EditText levantam exceções apropriadas."""
    with pytest.raises(exc_type):
        EditText(**kwargs)


@pytest.mark.parametrize(
    ("initial", "index", "value", "expected"),
    [
        pytest.param("World", 0, "Hello ", "Hello World", id="insert_start"),
        pytest.param("Hllo", 1, "e", "Hello", id="insert_middle"),
        pytest.param("Hi", 99, "!", "Hi!", id="insert_past_end"),
        pytest.param("Hello!", -1, " World", "Hello World!", id="insert_negative"),
    ],
)
def test_edit_text_insert(initial, index, value, expected):
    """Testa inserção de texto em posições positivas, negativas e além do fim."""
    et = EditText(initial)
    et.insert(index, value)
    assert et.text == expected


@pytest.mark.parametrize(
    ("initial", "start", "end", "expected"),
    [
        pytest.param("Hello", 0, None, "ello", id="delete_single_first"),
        pytest.param("Hello", -1, None, "Hell", id="delete_single_last"),
        pytest.param("Hello World", 5, 11, "Hello", id="delete_slice"),
        pytest.param("Hello", 3, 1, "Hello", id="delete_inverted_noop"),
    ],
)
def test_edit_text_delete(initial, start, end, expected):
    """Testa remoção de caractere único e fatias em EditText."""
    et = EditText(initial)
    et.delete(start, end)
    assert et.text == expected


def test_edit_text_append_replace_clear():
    """Valida append, replace (total e parcial) e clear no EditText."""
    et = EditText("foo bar foo")
    et.append(" baz")
    assert et.text == "foo bar foo baz"
    et.replace("foo", "qux", 1)
    assert et.text == "qux bar foo baz"
    et.clear()
    assert et.text == ""
    assert len(et) == 0


def test_edit_text_copy_equality_and_cache_state():
    """Verifica isolamento de copy(), igualdade estrutural e alteração de cache_state()."""
    et = EditText("Anicrop", font_size=32, color=(255, 10, 20, 200), bold=True)
    cloned = copy.copy(et)
    assert cloned == et
    assert cloned is not et

    before_state = et.cache_state()
    cloned.append("!")
    assert cloned != et
    assert et.cache_state() == before_state

    et.italic = True
    assert et.cache_state() != before_state


# ============================================================================
# 2. Motores de Texto (PyvipsTextRenderer e OpenCVTextRenderer)
# ============================================================================


@pytest.mark.parametrize("renderer_name", RENDERER_NAMES, ids=RENDERER_NAMES)
def test_renderer_measure_and_render_basic(renderer_name):
    """Valida medição e rasterização RGBA básica nos backends Pyvips e OpenCV."""
    renderer = get_text_renderer(renderer_name)
    et = EditText("Hello", font_size=32, color=(255, 40, 20, 255))

    w, h = renderer.measure(et)
    assert w > 0 and h > 0

    img = renderer.render(et)
    assert img.format == ImageFormat.RGBA
    assert img.width > 0 and img.height > 0
    arr = img[...]
    opaque = arr[..., 3] > 200
    assert np.any(opaque)
    assert int(arr[opaque, 0].mean()) > 200
    assert int(arr[opaque, 2].mean()) < 60


@pytest.mark.parametrize("renderer_name", RENDERER_NAMES, ids=RENDERER_NAMES)
@pytest.mark.parametrize("empty_str", ["", "   ", "\n\t"], ids=["empty", "spaces", "newlines"])
def test_renderer_empty_or_whitespace_safe(renderer_name, empty_str):
    """Garante que strings vazias ou em branco não falham na medição nem no render."""
    renderer = get_text_renderer(renderer_name)
    et = EditText(empty_str, font_size=24)

    w, h = renderer.measure(et)
    assert w >= 1.0 and h >= 1.0

    img = renderer.render(et)
    assert img.format == ImageFormat.RGBA
    assert np.all(img[..., 3] == 0)


@pytest.mark.parametrize("renderer_name", RENDERER_NAMES, ids=RENDERER_NAMES)
def test_renderer_word_wrap_increases_height(renderer_name):
    """Valida que limitar max_width quebra o texto em múltiplas linhas e aumenta a altura."""
    renderer = get_text_renderer(renderer_name)
    et = EditText("The quick brown fox jumps over the lazy dog", font_size=24)

    w_nat, h_nat = renderer.measure(et)
    w_wrap, h_wrap = renderer.measure(et, max_width=w_nat * 0.35)
    assert w_wrap <= w_nat * 0.5
    assert h_wrap > h_nat * 1.5


@pytest.mark.parametrize("renderer_name", RENDERER_NAMES, ids=RENDERER_NAMES)
def test_renderer_scale_and_partial_alpha(renderer_name):
    """Verifica rasterização vetorial em 2x e modulação do canal alfa da cor."""
    renderer = get_text_renderer(renderer_name)
    et = EditText("Zoom", font_size=24, color=(200, 100, 50, 128))

    img_1x = renderer.render(et, scale=1.0)
    img_2x = renderer.render(et, scale=2.0)

    assert img_2x.width >= img_1x.width * 1.8
    assert img_2x.height >= img_1x.height * 1.8
    assert int(img_1x[..., 3].max()) <= 128
    assert int(img_1x[..., 3].max()) > 80


@pytest.mark.parametrize("renderer_name", RENDERER_NAMES, ids=RENDERER_NAMES)
def test_renderer_alignment_left_vs_right(renderer_name):
    """Comprova que alinhamento RIGHT desloca os pixels do texto para a direita da caixa."""
    renderer = get_text_renderer(renderer_name)
    et_left = EditText("Hi", font_size=24, align=TextAlign.LEFT)
    et_right = EditText("Hi", font_size=24, align=TextAlign.RIGHT)

    img_left = renderer.render(et_left, max_width=300)
    img_right = renderer.render(et_right, max_width=300)

    xs_left = np.where(img_left[..., 3] > 100)[1]
    xs_right = np.where(img_right[..., 3] > 100)[1]
    assert xs_right.mean() > xs_left.mean()


@pytest.mark.parametrize("renderer_name", RENDERER_NAMES, ids=RENDERER_NAMES)
def test_renderer_styles_and_xml_escaping(renderer_name):
    """Testa estilos tipográficos e escape seguro de caracteres HTML/XML (<>&\")."""
    renderer = get_text_renderer(renderer_name)
    et = EditText(
        "<b>A & B</b>",
        font_size=24,
        bold=True,
        italic=True,
        underline=True,
        strikethrough=True,
    )
    img = renderer.render(et)
    assert img.width > 0 and img.height > 0
    assert np.any(img[..., 3] > 100)


@pytest.mark.parametrize("renderer_name", RENDERER_NAMES, ids=RENDERER_NAMES)
@pytest.mark.parametrize(
    "dtype",
    [np.uint8, np.uint16, np.float32],
    ids=["uint8", "uint16", "float32"],
)
def test_renderer_multi_dtype(renderer_name, dtype):
    """Garante compatibilidade multi-dtype (uint8, uint16, float32) nos renderizadores de texto."""
    renderer = get_text_renderer(renderer_name)
    et = EditText("DType", font_size=20)
    img = renderer.render(et, dtype=dtype)
    assert img.dtype == np.dtype(dtype)
    assert np.any(img[..., 3] > 0)


def test_text_renderer_registry_lookup_and_switch():
    """Valida lookup por nome/alias, troca do padrão e erro para motor desconhecido."""
    original = get_default_text_renderer()
    try:
        assert isinstance(get_text_renderer("vips"), PyvipsTextRenderer)
        assert isinstance(get_text_renderer("pyvips"), PyvipsTextRenderer)
        assert isinstance(get_text_renderer("opencv"), OpenCVTextRenderer)

        set_default_text_renderer("opencv")
        assert isinstance(get_default_text_renderer(), OpenCVTextRenderer)

        with pytest.raises(KeyError):
            get_text_renderer("nonexistent_engine")
    finally:
        set_default_text_renderer(original)


# ============================================================================
# 3. TextLayer — Auto-Size, Caixa Fixa, Layout e Content
# ============================================================================


def test_text_layer_auto_size_tracks_external_edit_text():
    """Valida que mutar EditText externamente atualiza TextLayer.region em modo Auto-Size."""
    et = EditText("Hi", font_size=28)
    layer = TextLayer(et, name="titulo")

    assert layer.is_auto_size is True
    assert not hasattr(layer, "add_edit")
    assert len(layer.edits) == 1
    w1, h1 = layer.region.size

    et.append(" there, world!")
    w2, h2 = layer.region.size
    assert w2 > w1

    et.font_size = 56
    w3, h3 = layer.region.size
    assert w3 > w2 and h3 > h2


def test_text_layer_pure_translation_preserves_auto_size():
    """Garante que transladar TextLayer preserva modo Auto-Size e origem movida ao editar texto."""
    layer = TextLayer("Oi", font_size=24)
    layer.region += (40, 25)
    assert layer.is_auto_size is True
    assert layer.region.top_left == (40.0, 25.0)

    layer.x = 100
    layer.y = 60
    assert layer.is_auto_size is True
    assert layer.region.top_left == (100.0, 60.0)

    layer.edit_text.append(" mundo grande")
    assert layer.is_auto_size is True
    assert layer.region.top_left == (100.0, 60.0)


def test_text_layer_fixed_box_from_constructor_and_region_setter():
    """Valida criação em modo caixa fixa (region/size) e quebra de Auto-Size via region/x."""
    fixed_r = TextLayer("Texto longo", region=Region.from_rect(10, 20, 150, 80))
    assert fixed_r.is_auto_size is False
    assert fixed_r.region == Region.from_rect(10, 20, 150, 80)

    fixed_s = TextLayer("Texto longo", size=(120, 60))
    assert fixed_s.is_auto_size is False
    assert fixed_s.region.size == (120.0, 60.0)

    with pytest.raises(ValueError):
        TextLayer("Erro", region=Region.from_size(100, 50), size=(100, 50))

    auto = TextLayer("Curto", font_size=24)
    auto.region = Region.from_rect(5, 10, 200, 90)
    assert auto.is_auto_size is False
    assert auto.region == Region.from_rect(5, 10, 200, 90)

    auto2 = TextLayer("Curto", font_size=24)
    auto2.x = Span(10, 200)
    assert auto2.is_auto_size is False
    assert auto2.region.width == pytest.approx(200.0)


def test_text_layer_layout_operations_and_fit_content():
    """Valida alinhamento, pin, resize_bounds, fit e restauração de Auto-Size via fit_content."""
    doc = Document("layout", 400, 300)
    text = doc.add_text(
        "One two three four five six seven eight",
        name="paragraph",
        font_size=24,
    )

    assert doc.layout.align(text, doc.canvas, 0.5, 0.5) is True
    assert text.is_auto_size is True
    assert anchor_point(text, 0.5, 0.5) == anchor_point(doc.canvas, 0.5, 0.5)

    assert doc.layout.pin(text, (100, 80), 0.0, 0.0) is True
    assert text.is_auto_size is True
    assert text.global_region.top_left == (100.0, 80.0)

    assert doc.layout.resize_bounds(text, 120, 250) is True
    assert text.is_auto_size is False
    assert text.region.size == (120.0, 250.0)

    assert doc.layout.fit_content(text) is True
    assert text.is_auto_size is False
    assert text.region.height < 250.0

    assert doc.layout.fit_content(text, auto_size=True) is True
    assert text.is_auto_size is True
    assert text.region.width > 120.0


def test_text_layer_content_operations():
    """Valida operações de Content (resize, fit, flip_x, flip_y, crop) em TextLayer."""
    doc = Document("content", 400, 300)
    text = doc.add_text("Anicrop", name="logo", font_size=24)

    assert doc.content.resize(text, 200, 80) is True
    assert text.global_region.width == pytest.approx(200.0, abs=1.0)
    assert text.global_region.height == pytest.approx(80.0, abs=1.0)

    assert doc.content.flip_x(text) is True
    assert doc.content.flip_y(text) is True

    text_crop = doc.add_text("Recortar Texto", name="crop_target", font_size=24)
    crop_box = Region.from_rect(10, 10, 80, 40)
    assert doc.content.crop(text_crop, crop_box) is True
    assert text_crop.is_auto_size is False
    assert text_crop.mask is not None
    assert text_crop.global_region == crop_box


def test_text_layer_empty_not_renderable():
    """Garante que TextLayer vazia ou só com espaços retorna is_renderable False."""
    layer = TextLayer("   ", font_size=24)
    assert layer.is_renderable is False
    layer.edit_text.text = "Visível"
    assert layer.is_renderable is True


# ============================================================================
# 4. Renderização Unificada (CanvasRender, ViewportRender, Efeitos, Máscara, Grupo)
# ============================================================================


@pytest.mark.parametrize("renderer_name", RENDERER_NAMES, ids=RENDERER_NAMES)
def test_render_text_layer_in_document_canvas(renderer_name):
    """Renderiza TextLayer via pipeline padrão de Document/CanvasRender sem desvios."""
    doc = Document("render_text", 300, 150, bg_color=(0, 0, 0, 255))
    text = doc.add_text(
        "ANICROP",
        name="headline",
        font_size=36,
        color=(0, 255, 0, 255),
        renderer=renderer_name,
    )
    doc.layout.align(text, doc.canvas, 0.5, 0.5)

    out = doc.render()
    arr = out[...]
    reg = text.global_region
    x0, y0 = int(reg.x.start), int(reg.y.start)
    x1, y1 = int(reg.x.end), int(reg.y.end)

    inside = arr[y0:y1, x0:x1]
    assert np.any(inside[..., 1] > 200)
    assert np.all(arr[0:5, 0:5, 1] == 0)


def test_render_fixed_box_clips_overflow_to_box_bounds():
    """Garante que caixa fixa recorta texto excedente estritamente nos limites da região."""
    doc = Document("clip_box", 300, 200, bg_color=(0, 0, 0, 255))
    box = Region.from_rect(50, 40, 100, 30)
    doc.add_text(
        "Linha um\nLinha dois\nLinha três\nLinha quatro\nLinha cinco",
        name="clipped",
        font_size=24,
        color=(255, 255, 255, 255),
        region=box,
    )

    out = doc.render()
    arr = out[...]
    assert np.any(arr[40:70, 50:150, 0] > 180)
    assert np.all(arr[72:, :, 0] == 0)
    assert np.all(arr[:, 152:, 0] == 0)


def test_render_text_layer_viewport_zoom_uses_scaled_lod():
    """Valida renderização em Viewport com zoom 2x usando rasterização vetorial nítida."""
    doc = Document("zoom_test", 400, 300, bg_color=(0, 0, 0, 255))
    text = doc.add_text("Crisp", name="title", font_size=24, color=(255, 200, 0, 255))
    doc.layout.align(text, doc.canvas, 0.5, 0.5)

    vp = Viewport((400, 300))
    vp.zoom = 2.0

    preview = doc.preview(vp)
    assert preview.size == (400, 300)
    assert np.any(preview[..., 0] > 200)

    img_2x, m_local_2x = text.edits[0].get_lod(2.0)
    img_1x, _ = text.edits[0].get_lod(1.0)
    assert img_2x.width >= img_1x.width * 1.8
    assert m_local_2x[0, 0] == pytest.approx(0.5)
    assert m_local_2x[1, 1] == pytest.approx(0.5)


def test_render_text_layer_in_transformed_group_under_viewport_zoom():
    """Garante que GroupLayer com TextLayer rotacionado renderiza corretamente em Viewport com zoom."""
    doc = Document("group_zoom", 400, 300, bg_color=(0, 0, 0, 255))
    group = doc.add_group("banner")
    text = TextLayer("ZOOM", font_size=40, color=(255, 180, 0, 255), bold=True, name="lbl")
    group.append(text)
    doc.layout.align(text, doc.canvas, 0.5, 0.5)
    group.transform.rotate(-12)

    vp = Viewport((400, 300), canvas=doc.canvas, bg_color=(0, 0, 0, 255))
    vp.zoom = 2.0
    doc.layout.align(vp, group, 0.5, 0.5)

    preview = doc.preview(vp)
    assert preview.size == (400, 300)
    assert np.any(preview[..., 0] > 200)


def test_render_text_layer_rotated_with_blur_mask_and_group():
    """Renderiza TextLayer rotacionada com BlurFilter, Mask e dentro de GroupLayer."""
    doc = Document("fx_group", 320, 240, bg_color=(0, 0, 0, 255))
    group = doc.add_group("text_group")
    text = TextLayer("FX", font_size=40, color=(255, 50, 50, 255), name="fx_text")
    group.append(text)

    doc.layout.align(text, doc.canvas, 0.5, 0.5)
    text.transform.rotate(25)
    text.effects.add(BoundEffect.from_layer(text, BlurFilter(radius=2.0)))

    mask_reg = text.global_region
    mask_img = make_rect_mask(int(round(mask_reg.width)), int(round(mask_reg.height)), 255)
    text.set_mask(mask_img, mask_reg)

    out = doc.render()
    assert np.any(out[..., 0] > 120)

    isolated = CanvasRender().render_layer(text)
    assert isolated is not None
    assert np.any(isolated[..., 0] > 120)

    cont_img = CanvasRender().render_container([text])
    assert cont_img is not None
    assert np.any(cont_img[..., 0] > 120)


@pytest.mark.parametrize("dtype", [np.uint16, np.float32], ids=["uint16", "float32"])
def test_render_text_layer_on_high_bitdepth_canvas(dtype):
    """Garante renderização correta de TextLayer em Canvas uint16 e float32."""
    canvas = Canvas.from_size(200, 100, dtype=dtype)
    text = TextLayer("HDR", font_size=32, color=(255, 255, 255, 255))
    text.region += (20, 20)

    out = CanvasRender().render_scene([text], canvas)
    assert out.dtype == np.dtype(dtype)
    assert float(out[..., 0].max()) > 0.0


# ============================================================================
# 5. LayerCache com TextLayer
# ============================================================================


def test_layer_cache_hit_and_invalidation_for_text_layer():
    """Valida cache hit em translação pura e invalidação automática ao editar texto ou caixa."""
    canvas = Canvas.from_size(300, 150, bg_color=(0, 0, 0, 255))
    text = TextLayer("Cache", font_size=28, color=(0, 200, 255, 255))
    text.region += (20, 20)

    cache = LayerCache()
    cache.register(text)
    renderer = CanvasRender()

    assert cache.is_dirty(text) is True
    img1 = renderer.render_scene([text], canvas, cache=cache)
    assert cache.is_dirty(text) is False

    # Translação pura: cache continua limpo!
    text.region += (40, 10)
    assert cache.is_dirty(text) is False
    img2 = renderer.render_scene([text], canvas, cache=cache)
    assert not np.array_equal(img1[...], img2[...])

    # Mutar o conteúdo do EditText invalida o cache automaticamente!
    text.edit_text.append(" Updated")
    assert cache.is_dirty(text) is True
    img3 = renderer.render_scene([text], canvas, cache=cache)
    assert cache.is_dirty(text) is False
    assert not np.array_equal(img2[...], img3[...])

    # Trocar cor também invalida o cache!
    text.edit_text.color = (255, 0, 0, 255)
    assert cache.is_dirty(text) is True
    img4 = renderer.render_scene([text], canvas, cache=cache)
    assert np.any(img4[..., 0] > 200)

    # Mudar para caixa fixa invalida o cache!
    text.layout.resize_bounds(80, 100)
    assert cache.is_dirty(text) is True

    cache.close()


# ============================================================================
# 6. Rasterização, Clonagem e Composição (Combine)
# ============================================================================


def test_text_layer_rasterize_preserves_attributes_and_scale():
    """Valida conversão de TextLayer em Layer raster com escala, dtype, máscara e efeitos."""
    text = TextLayer("Raster", font_size=28, color=(255, 128, 0, 255), opacity=0.75, name="lbl")
    text.region += (15, 25)
    text.transform.rotate(10)
    text.effects.add(BlurFilter(radius=1.5))

    raster = text.rasterize()
    assert isinstance(raster, Layer)
    assert raster.name == "lbl"
    assert raster.opacity == pytest.approx(0.75)
    assert raster.region.top_left == (15.0, 25.0)
    assert len(raster.effects) == 1
    assert np.any(raster.edits[0].image[..., 3] > 100)

    raster_2x = text.rasterize(scale=2.0, dtype=np.float32)
    assert raster_2x.edits[0].image.dtype == np.float32
    assert raster_2x.edits[0].image.width >= raster.edits[0].image.width * 1.8


def test_clone_node_text_layer_isolation():
    """Garante que clone_node isola EditText, modo de caixa, transformações e efeitos."""
    orig = TextLayer("Original", font_size=24, region=Region.from_rect(10, 20, 160, 70))
    orig.transform.rotate(15)
    orig.effects.add(BlurFilter(radius=2.0))

    cloned = clone_node(orig)
    assert isinstance(cloned, TextLayer)
    assert cloned is not orig
    assert cloned.is_auto_size is False
    assert cloned.region == orig.region
    assert len(cloned.effects) == 1

    orig.edit_text.append(" Modificado")
    assert cloned.edit_text.text == "Original"


def test_combine_merge_flatten_bake_with_text_layer():
    """Valida doc.combine.merge, flatten e bake envolvendo TextLayer e Layer."""
    doc = Document("combine_text", 200, 120)
    bg = Layer(make_solid_image(200, 120, (20, 20, 40, 255)), name="bg")
    doc.add(bg)
    txt = doc.add_text("Overlay", name="txt", font_size=28, color=(255, 255, 0, 255))
    doc.layout.align(txt, doc.canvas, 0.5, 0.5)

    merged = doc.combine.merge("txt", "merged_group")
    assert isinstance(merged, GroupLayer)
    assert len(merged) == 2

    baked = doc.combine.bake("merged_group", "baked_layer")
    assert isinstance(baked, Layer)
    assert np.any(baked.edits[0].image[..., 0] > 200)


# ============================================================================
# 7. Histórico Reativo (Undo/Redo em Document(history=True))
# ============================================================================


def test_reactive_history_edit_text_methods_and_properties():
    """Valida Undo/Redo atômico em métodos e propriedades de EditText via Document(history=True)."""
    doc = Document("hist_text", 300, 150, history=True)
    assert doc.history is not None

    text = doc.add_text("Hello", name="title", font_size=24, color=(255, 255, 255, 255))
    w_initial = text.region.width

    text.edit_text.append(" World")
    assert text.edit_text.text == "Hello World"
    assert text.region.width > w_initial

    text.edit_text.insert(0, "Say: ")
    assert text.edit_text.text == "Say: Hello World"

    text.edit_text.delete(0, 5)
    assert text.edit_text.text == "Hello World"

    text.edit_text.font_size = 48
    assert text.edit_text.font_size == 48.0

    text.edit_text.color = (255, 0, 0, 255)
    assert text.edit_text.color == (255, 0, 0, 255)

    doc.history.undo()
    assert text.edit_text.color == (255, 255, 255, 255)

    doc.history.undo()
    assert text.edit_text.font_size == 24.0

    doc.history.undo()
    assert text.edit_text.text == "Say: Hello World"

    doc.history.undo()
    assert text.edit_text.text == "Hello World"

    doc.history.undo()
    assert text.edit_text.text == "Hello"
    assert text.region.width == pytest.approx(w_initial)

    doc.history.redo()
    assert text.edit_text.text == "Hello World"


def test_reactive_history_text_layer_layout_and_content_undo_redo():
    """Valida Undo/Redo de resize_bounds, region e content.resize/crop em TextLayer."""
    doc = Document("hist_layout", 400, 300, history=True)
    assert doc.history is not None

    text = doc.add_text("Dynamic Box", name="box", font_size=24)
    assert text.is_auto_size is True

    text.layout.resize_bounds(150, 90)
    assert text.is_auto_size is False
    assert text.region.size == (150.0, 90.0)

    doc.history.undo()
    assert text.is_auto_size is True

    doc.history.redo()
    assert text.is_auto_size is False
    assert text.region.size == (150.0, 90.0)

    text.content.crop(Region.from_rect(20, 20, 80, 40))
    assert text.mask is not None

    doc.history.undo()
    assert text.mask is None
    assert text.region.size == (150.0, 90.0)


def test_edit_text_is_hashable():
    """Valida que EditText implementa __hash__ consistente com __eq__."""
    e1 = EditText("Hello", font_size=24.0, letter_spacing=3.0)
    e2 = EditText("Hello", font_size=24.0, letter_spacing=3.0)

    assert e1 == e2
    assert hash(e1) == hash(e2)
    assert len({e1, e2}) == 1
    assert (e1 == object()) is False


def test_pyvips_letter_spacing_scales_proportionally_with_scale():
    """Valida que letter_spacing no PyvipsTextRenderer acompanha o fator de escala."""
    renderer = get_text_renderer("vips")
    et = EditText("ABCD", font_size=24.0, letter_spacing=20.0)

    img_1x = renderer.render(et, scale=1.0)
    img_2x = renderer.render(et, scale=2.0)

    assert img_2x.width / img_1x.width == pytest.approx(2.0, abs=0.15)


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((0, 0, 4), id="empty_0x0"),
        pytest.param((0, 5, 4), id="empty_0x5"),
        pytest.param((5, 0, 4), id="empty_5x0"),
    ],
)
def test_pad_glyph_straight_alpha_handles_zero_dimension(shape: tuple[int, int, int]):
    """Valida que _pad_glyph_straight_alpha trata glifos de dimensao zero sem erro de broadcast."""
    src = np.zeros(shape, dtype=np.uint8)
    out = _pad_glyph_straight_alpha(src, pad=2)

    assert out.shape == (shape[0] + 4, shape[1] + 4, 4)
    assert np.all(out == 0)


def test_text_render_edit_initializes_base_edit_layer_and_readonly_identity():
    """Valida que _TextRenderEdit inicializa EditLayer via super() e protege matriz identidade."""
    layer = TextLayer("Hello", font_size=24)
    edit = layer.edits[0]

    assert hasattr(edit, "_matrix")
    assert hasattr(edit, "_region")
    assert hasattr(edit, "_lod_cache")
    assert edit.local_matrix.flags.writeable is False


@pytest.mark.parametrize("renderer_name", RENDERER_NAMES, ids=RENDERER_NAMES)
@pytest.mark.parametrize(
    "align",
    [
        pytest.param(TextAlign.LEFT, id="left"),
        pytest.param(TextAlign.CENTER, id="center"),
        pytest.param(TextAlign.RIGHT, id="right"),
    ],
)
def test_renderer_fixed_box_max_width_parity_across_alignments(
    renderer_name: str, align: TextAlign
):
    """Ensure Pyvips and OpenCV return identical fixed-box width for measure and render across alignments."""
    renderer = get_text_renderer(renderer_name)
    et = EditText("Hi", font_size=24, align=align)

    measured_w, _ = renderer.measure(et, max_width=240.0)
    rendered = renderer.render(et, max_width=240.0, scale=1.0)
    rendered_2x = renderer.render(et, max_width=240.0, scale=2.0)

    assert measured_w == pytest.approx(240.0)
    assert rendered.width == 240
    assert rendered_2x.width == 480


def test_text_layer_content_crop_anchors_text_combines_mask_and_undoes_atomically():
    """Ensure TextLayer.content.crop slices in-place, preserves existing mask, and undoes cleanly."""
    doc = Document("TextCrop", 240, 100, history=True)
    text = doc.add_text("ABCDEF", name="lbl", font_size=36, color=(255, 255, 255, 255))
    full_w = text.region.width
    half_x = round(full_w * 0.5)

    mask_arr = np.full((100, 240), 255, dtype=np.uint8)
    mask_arr[:12, :] = 0
    text.set_mask(Image(mask_arr, ImageFormat.GRAY), Region.from_size(240, 100))

    before = doc.render()[...].copy()
    crop_box = Region.from_rect(half_x, 0.0, full_w - half_x, text.region.height)
    assert doc.content.crop(text, crop_box) is True
    after = doc.render()[...].copy()

    assert np.all(after[:, :half_x, 3] == 0)
    assert np.all(after[:12, :, 3] == 0)
    np.testing.assert_array_equal(
        after[12:int(text.region.height), half_x:int(full_w)],
        before[12:int(text.region.height), half_x:int(full_w)],
    )

    doc.history.undo()
    reverted = doc.render()[...].copy()
    np.testing.assert_array_equal(reverted, before)


def test_text_layer_rasterize_supersamples_preserving_canvas_size():
    """Ensure TextLayer.rasterize(scale=2.0) keeps physical Canvas region while storing 2x pixels."""
    text = TextLayer("Hi", font_size=28, color=(255, 200, 0, 255))
    text.region += (10, 20)

    raster_2x = text.rasterize(scale=2.0)

    assert raster_2x.region.top_left == text.region.top_left
    assert raster_2x.region.width == pytest.approx(text.region.width, abs=1.0)
    assert raster_2x.region.height == pytest.approx(text.region.height, abs=1.0)
    assert raster_2x.edits[0].image.width >= int(text.region.width * 1.8)
    assert raster_2x.edits[0].local_matrix[0, 0] == pytest.approx(0.5)
