from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import anicrop
import anicrop.render
from anicrop import clip_region
from anicrop.cache import LayerCache
from anicrop.canvas import Canvas
from anicrop.container import GroupLayer, LayerStack
from anicrop.enums import BlendMode, ImageFormat, InterpMode, WarpMode
from anicrop.filter import BlurFilter
from anicrop.frame import CanvasFrame, ViewportFrame
from anicrop.image import Image
from anicrop.layer import EditLayer, Layer
from anicrop.render import (
    CanvasRender,
    SceneTraverser,
    ViewportRender,
    calculate_patch_warp_matrix,
    clear_render_scratch,
    generate_opacity_mask,
    render_edit,
    render_image,
    transform_image,
    warp_affine,
    warp_patch,
)
from anicrop.scratch import ScratchBuffer
from anicrop.spatial import Region
from anicrop.style import DropShadowEffect
from anicrop.transform import TransformRel, mat_translation
from anicrop.viewport import Viewport

try:
    from anicrop.native.blend import (
        min_pool_alpha as _cy_min_pool_alpha,  # type: ignore[import-not-found]
    )
except ImportError:
    _cy_min_pool_alpha = None


def make_img(
    w: int = 100,
    h: int = 100,
    color: tuple[int, int, int, int] = (255, 0, 0, 255),
    form: ImageFormat = ImageFormat.RGBA,
) -> Image:
    img_data = np.zeros((h, w, form.channels), dtype=np.uint8)
    img_data[:] = color
    return Image(img_data, form)


def make_solid_image(
    size: tuple[int, int], fmt: ImageFormat, fill_value: int = 255
) -> Image:
    data = np.full((size[1], size[0], fmt.channels), fill_value, dtype=np.uint8)
    return Image(data, fmt)


def make_layer(
    w: int = 100,
    h: int = 100,
    x: int = 0,
    y: int = 0,
    color: tuple[int, int, int, int] = (255, 0, 0, 255),
) -> Layer:
    img = make_img(w, h, color)
    layer = Layer(img)
    if x != 0:
        layer.x = x
    if y != 0:
        layer.y = y
    return layer


def make_checkerboard_image(
    w: int = 20, h: int = 20
) -> tuple[Image, dict[str, list[int]]]:
    colors = {
        "red": [255, 0, 0, 255],
        "blue": [0, 0, 255, 255],
        "yellow": [255, 255, 0, 255],
        "green": [0, 255, 0, 255],
    }
    data = np.zeros((h, w, 4), dtype=np.uint8)
    hw, hh = w // 2, h // 2
    data[0:hh, 0:hw] = colors["red"]
    data[0:hh, hw:w] = colors["blue"]
    data[hh:h, 0:hw] = colors["yellow"]
    data[hh:h, hw:w] = colors["green"]
    return Image(data, ImageFormat.RGBA), colors


# ==============================================================================
# Motor de Projeção (Warp Dispatch e Fallback)
# ==============================================================================


@pytest.mark.parametrize(
    "warp_mode, expected_target",
    [
        pytest.param(WarpMode.AFFINE, "affine", id="dispatch_affine"),
        pytest.param(WarpMode.PERSPECTIVE, "perspective", id="dispatch_perspective"),
        pytest.param(
            "modo_inexistente", "affine", id="fallback_affine_quando_modo_inexistente"
        ),
    ],
)
def test_warp_patch_dispatch_and_fallback(mocker, warp_mode, expected_target):
    """Valida o despacho correto do WarpMode com fallback para warp_affine em modos não mapeados."""
    mocks = {
        "affine": mocker.patch("anicrop.render.warp_affine"),
        "perspective": mocker.MagicMock(),
    }
    mocker.patch.dict(
        "anicrop.render.WARP_MODE",
        {WarpMode.AFFINE: mocks["affine"], WarpMode.PERSPECTIVE: mocks["perspective"]},
        clear=True,
    )

    img = make_img(10, 10)
    warp_patch(img, np.eye(3), Region.from_size(10, 10), warp_mode=warp_mode)

    assert mocks[expected_target].called


# ==============================================================================
# Geração da Máscara de Oclusão (generate_opacity_mask)
# ==============================================================================


@pytest.mark.parametrize(
    "img_format, fill_value, is_expected_opaque",
    [
        pytest.param(ImageFormat.RGBA, 255, True, id="rgba_totalmente_opaco"),
        pytest.param(ImageFormat.RGBA, 0, False, id="rgba_totalmente_transparente"),
        pytest.param(ImageFormat.RGB, 255, True, id="rgb_sem_alpha_sempre_opaco"),
    ],
)
def test_generate_opacity_mask_formatos_e_preenchimento(
    img_format, fill_value, is_expected_opaque
):
    """Valida se a máscara de oclusão 32x32 identifica corretamente imagens sólidas e transparentes."""
    img = make_solid_image((100, 100), img_format, fill_value=fill_value)
    mask = generate_opacity_mask(
        img, Region.from_size(100, 100), (100, 100), target_size=(32, 32)
    )

    assert mask.shape == (32, 32)
    assert bool(np.all(mask == 255)) is is_expected_opaque


def test_generate_opacity_mask_pixel_com_transparencia_minima():
    """Valida se um único pixel com alpha 254 invalida a oclusão total da máscara 32x32."""
    data = np.full((100, 100, 4), 255, dtype=np.uint8)
    data[50, 50, 3] = 254
    img = Image(data, ImageFormat.RGBA)

    mask = generate_opacity_mask(
        img, Region.from_size(100, 100), (100, 100), target_size=(32, 32)
    )

    assert mask.shape == (32, 32)
    assert not np.all(mask == 255)


def test_generate_opacity_mask_spatial_mapping():
    """Valida se a miniatura de oclusão é mapeada proporcionalmente nas coordenadas da matriz 32x32."""
    img = make_solid_image((200, 200), ImageFormat.RGBA, fill_value=255)
    region = Region.from_rect(200, 400, 200, 200)
    viewport_size = (800, 800)

    mask = generate_opacity_mask(
        img, render_region=region, viewport_size=viewport_size, target_size=(32, 32)
    )

    expected_mask = np.zeros((32, 32), dtype=np.uint8)
    expected_mask[16:24, 8:16] = 255

    assert mask.shape == (32, 32)
    np.testing.assert_array_equal(mask, expected_mask)


@pytest.mark.skipif(_cy_min_pool_alpha is None, reason="Cython blend não disponível")
def test_min_pool_alpha_large_size_dynamic_allocation():
    """Valida se min_pool_alpha aloca dinamicamente e calcula corretamente quando dst_w ou dst_h > 1024."""
    src = np.full((1200, 1200, 4), 255, dtype=np.uint8)
    src[500:600, 500:600, 3] = 0

    dst = np.empty((1050, 1050), dtype=np.uint8)
    _cy_min_pool_alpha(src, dst)

    assert dst.shape == (1050, 1050)
    assert np.min(dst) == 0
    assert dst[0, 0] == 255


@pytest.mark.skipif(_cy_min_pool_alpha is None, reason="Cython blend não disponível")
def test_min_pool_alpha_strided_array():
    """Valida se min_pool_alpha respeita strides não contíguos de colunas."""
    full = np.full((100, 200, 4), 255, dtype=np.uint8)
    full[:, :, 3] = 200
    sliced = full[:, ::2, :]

    dst = np.empty((50, 50), dtype=np.uint8)
    _cy_min_pool_alpha(sliced, dst)

    assert np.all(dst == 200)


@pytest.mark.skipif(_cy_min_pool_alpha is None, reason="Cython blend não disponível")
def test_min_pool_alpha_negative_stride_and_strided_dst():
    """Valida se min_pool_alpha funciona com src invertido horizontalmente e dst nao contiguo."""
    src = np.full((16, 16, 4), 255, dtype=np.uint8)
    src[:, :8, 3] = 40
    flipped = src[:, ::-1, :]

    dst_backing = np.zeros((8, 16), dtype=np.uint8)
    dst_strided = dst_backing[:, ::2]
    _cy_min_pool_alpha(flipped, dst_strided)

    assert np.all(dst_strided[:, :4] == 255)
    assert np.all(dst_strided[:, 4:] == 40)

    rgb = np.full((16, 16, 3), 120, dtype=np.uint8)[:, ::-1, :]
    dst_rgb_backing = np.zeros((8, 16), dtype=np.uint8)
    dst_rgb = dst_rgb_backing[:, ::2]
    _cy_min_pool_alpha(rgb, dst_rgb)

    assert np.all(dst_rgb == 255)
    assert np.all(dst_rgb_backing[:, 1::2] == 0)


# ==============================================================================
# Oclusão e Early-Exit na Cena (SceneTraverser / render_scene)
# ==============================================================================


@pytest.mark.parametrize(
    "layer_configs, expected_rendered_count",
    [
        pytest.param(
            [(1.0, 0), (1.0, 0)], 2, id="sem_oclusao_todas_camadas_renderizadas"
        ),
        pytest.param(
            [(1.0, 0), (1.0, 255)], 1, id="oclusao_total_pelo_topo_interrompe_abaixo"
        ),
        pytest.param(
            [(1.0, 0), (1.0, 255), (1.0, 0)],
            2,
            id="oclusao_pelo_meio_renderiza_topo_e_meio",
        ),
        pytest.param(
            [(1.0, 0), (0.9, 229)], 2, id="topo_semi_transparente_nao_interrompe"
        ),
    ],
)
def test_render_scene_culling_por_oclusao(
    mocker, layer_configs, expected_rendered_count
):
    """Valida se o SceneTraverser realiza early-exit conservador ao atingir 100% de oclusão."""
    viewport = Viewport((800, 600), 1.0)
    vr = ViewportRender()

    layers = [make_layer(w=800, h=600) for _ in layer_configs]
    for layer, (opacity, _) in zip(layers, layer_configs):
        layer.opacity = opacity
        layer.blend_mode = BlendMode.NORMAL

    rendered = []

    def mock_render(layer, *args, **kwargs):
        rendered.append(layer)
        idx = layers.index(layer)
        alpha_val = layer_configs[idx][1]
        return make_img(w=800, h=600, color=(255, 0, 0, alpha_val))

    mocker.patch.object(vr, "render_area", side_effect=mock_render)
    vr.render_scene(layers, viewport)

    assert len(rendered) == expected_rendered_count


# ==============================================================================
# Projeções e Recortes de Edits (render_edit e render_image)
# ==============================================================================


@pytest.mark.parametrize(
    "canvas_rect, is_local, expected_dest_rect, sample_point, expected_color_name",
    [
        pytest.param(
            (0, 0, 100, 100),
            True,
            (80, 40, 20, 20),
            (5, 5),
            "yellow",
            id="local_sem_recorte",
        ),
        pytest.param(
            (40, 0, 20, 10), True, (0, 0, 10, 20), (5, 5), "red", id="local_com_recorte"
        ),
        pytest.param(
            (0, 0, 100, 100),
            False,
            (40, 0, 20, 20),
            (5, 5),
            "red",
            id="global_sem_recorte",
        ),
        pytest.param(
            (40, 0, 20, 10),
            False,
            (0, 0, 20, 10),
            (5, 5),
            "red",
            id="global_com_recorte",
        ),
    ],
)
def test_render_edit_canvas_frame_projecoes_e_recortes(
    canvas_rect, is_local, expected_dest_rect, sample_point, expected_color_name
):
    """Valida a projeção e o recorte espacial de um EditLayer sob coordenadas locais e globais do CanvasFrame."""
    layer = Layer(Image.new((100, 100), ImageFormat.RGBA))
    layer.set_transform(TransformRel().rotate(-90))

    img_hat, colors = make_checkerboard_image(20, 20)
    layer.add_edit(img_hat, Region.from_rect(40, 0, 20, 20))

    canvas = Canvas.from_rect(*canvas_rect)
    frame = CanvasFrame(layer, canvas, local=is_local)

    result = render_edit(layer._edits[1], plan=frame, interp=InterpMode.NEAREST)
    assert result is not None

    warped_image, dest_region = result
    assert dest_region == Region.from_rect(*expected_dest_rect)
    np.testing.assert_array_equal(
        warped_image[sample_point[1], sample_point[0]], colors[expected_color_name]
    )


def test_render_edit_com_viewport_frame():
    """Valida se o render_edit projeta o EditLayer corretamente dentro do ViewportFrame."""
    layer = Layer(Image.new((100, 100), ImageFormat.RGBA))
    layer.set_transform(TransformRel().rotate(-90))

    img_hat, _ = make_checkerboard_image(20, 20)
    layer.add_edit(img_hat, Region.from_rect(40, 0, 20, 20))

    viewport = Viewport((800, 600), 1.0)
    frame = ViewportFrame(layer, viewport)

    result = render_edit(layer._edits[1], plan=frame, interp=InterpMode.NEAREST)
    assert result is not None

    warped_image, dest_region = result
    assert dest_region == Region.from_rect(40, 0, 20, 20)


def test_render_image_direto():
    """Valida a projeção atômica de uma Image arbitrária através de render_image com CanvasFrame."""
    img = make_img(w=50, h=50, color=(0, 255, 0, 255))
    layer = make_layer(w=50, h=50, color=(0, 255, 0, 255))
    canvas = Canvas.from_size(50, 50)
    frame = CanvasFrame(layer, canvas)
    m_local = np.identity(3, dtype=np.float32)

    result = render_image(img, frame, m_local, interp=InterpMode.NEAREST)
    assert result is not None

    warped_image, dest_region = result
    assert warped_image.size == (50, 50)
    assert dest_region == Region.from_size(50, 50)


# ==============================================================================
# Travessia e Culling de Hierarquia (SceneTraverser)
# ==============================================================================


def test_scene_traverser_recursivo_com_culling(mocker):
    """Valida a travessia recursiva de SceneTraverser em grupos e a interrupção por oclusão."""
    group_raiz = GroupLayer()
    sub_grupo = GroupLayer()

    layer1 = make_layer(100, 100)
    layer2 = make_layer(100, 100)

    sub_grupo.append(layer1)
    group_raiz.append(sub_grupo)
    group_raiz.append(layer2)

    mock_renderer = mocker.MagicMock()
    mock_renderer.render_area.return_value = Image.new(
        (100, 100), ImageFormat.RGBA, color=(255, 255, 255, 255)
    )

    mock_frame = mocker.MagicMock()
    mock_frame.dst_region = Region.from_size(100, 100)
    mock_frame.targ_region = Region.from_size(100, 100)
    mock_frame_cls = mocker.MagicMock(return_value=mock_frame)

    mock_surface = Canvas.from_size(100, 100)

    traverser = SceneTraverser(mock_renderer, mock_surface, mock_frame_cls)
    images_gp = traverser.traverse([group_raiz])

    assert len(images_gp) == 1
    assert images_gp[0][0] == group_raiz
    assert mock_renderer.render_area.call_count == 1
    assert np.all(traverser.miniview == 255)


@pytest.mark.parametrize("item_cls", [Layer, GroupLayer])
def test_scene_traverser_ignora_itens_invisiveis(mocker, item_cls):
    """Valida se o SceneTraverser ignora camadas ou grupos que possuem visible=False."""
    item = make_layer(10, 10) if item_cls is Layer else GroupLayer()
    item.visible = False

    group = GroupLayer()
    group.append(item)

    renderer = CanvasRender()
    canvas = Canvas.from_size(10, 10)
    traverser = SceneTraverser(renderer, canvas, CanvasFrame)
    result = traverser.traverse([group])

    assert result == []


def test_scene_traverser_ignora_tudo_se_raiz_for_invisivel():
    """Valida se uma árvore inteira é sumariamente descartada quando o grupo raiz for invisível."""
    root = GroupLayer()
    root.visible = False

    child = GroupLayer()
    child.visible = True
    child_layer = make_layer(10, 10)
    child.append(child_layer)
    root.append(child)

    renderer = CanvasRender()
    canvas = Canvas.from_size(10, 10)
    traverser = SceneTraverser(renderer, canvas, CanvasFrame)
    result = traverser.traverse([root])

    assert result == []


def test_group_layer_fractional_opacity_preserves_background_under_opaque_child():
    """Valida que um GroupLayer com opacidade < 1 e filho opaco nao oculta o fundo abaixo dele."""
    bg = make_layer(100, 100, color=(255, 0, 0, 255))
    child = make_layer(100, 100, color=(0, 0, 255, 255))
    group = GroupLayer()
    group.append(child)
    group.opacity = 0.5

    renderer = CanvasRender()
    result = renderer.render_scene([bg, group], Canvas.from_size(100, 100))

    np.testing.assert_allclose(result[50, 50], [128, 0, 128, 255], atol=1)


def test_group_layer_multiply_preserves_and_multiplies_background():
    """Valida que um GroupLayer em modo MULTIPLY com filho opaco nao descarta o fundo."""
    bg = make_layer(100, 100, color=(200, 100, 50, 255))
    child = make_layer(100, 100, color=(128, 255, 128, 255))
    group = GroupLayer()
    group.append(child)
    group.blend_mode = BlendMode.MULTIPLY

    renderer = CanvasRender()
    result = renderer.render_scene([bg, group], Canvas.from_size(100, 100))

    np.testing.assert_allclose(result[50, 50], [100, 100, 25, 255], atol=1)


def test_group_layer_with_partial_mask_preserves_background_in_masked_area():
    """Valida que um GroupLayer mascarado preserva o fundo nas areas vazadas pela mascara."""
    bg = make_layer(100, 100, color=(255, 0, 0, 255))
    child = make_layer(100, 100, color=(0, 0, 255, 255))
    group = GroupLayer()
    group.append(child)
    mask_arr = np.zeros((100, 100, 1), dtype=np.uint8)
    mask_arr[:, :50] = 255
    group.set_mask(Image(mask_arr, ImageFormat.GRAY), Region.from_size(100, 100))

    renderer = CanvasRender()
    result = renderer.render_scene([bg, group], Canvas.from_size(100, 100))

    np.testing.assert_array_equal(result[50, 20], [0, 0, 255, 255])
    np.testing.assert_array_equal(result[50, 80], [255, 0, 0, 255])


def test_nested_group_layers_isolate_miniview_across_levels():
    """Valida que grupos aninhados isolam o mapa de oclusao sem apagar o fundo do grupo externo."""
    bg = make_layer(100, 100, color=(0, 255, 0, 255))
    inner_child = make_layer(100, 100, color=(255, 0, 0, 255))
    inner_group = GroupLayer()
    inner_group.append(inner_child)
    outer_group = GroupLayer()
    outer_group.append(inner_group)
    outer_group.opacity = 0.5

    renderer = CanvasRender()
    result = renderer.render_scene([bg, outer_group], Canvas.from_size(100, 100))

    np.testing.assert_allclose(result[50, 50], [128, 128, 0, 255], atol=1)


def test_opaque_group_layer_still_culls_layers_beneath_it(mocker):
    """Valida que um GroupLayer 100% opaco continua aplicando early-exit sobre camadas abaixo."""
    bg = make_layer(100, 100, color=(255, 0, 0, 255))
    child = make_layer(100, 100, color=(0, 0, 255, 255))
    group = GroupLayer()
    group.append(child)

    renderer = CanvasRender()
    spy = mocker.spy(renderer, "render_area")
    result = renderer.render_scene([bg, group], Canvas.from_size(100, 100))

    assert spy.call_count == 1
    np.testing.assert_array_equal(result[50, 50], [0, 0, 255, 255])


def test_scene_traverser_and_render_scene_normalize_group_layer_input():
    """Valida que passar GroupLayer direto para traverse e render_scene equivale a [group]."""
    child = make_layer(100, 100, color=(0, 120, 255, 255))
    group = GroupLayer(name="RootGroup")
    group.append(child)
    mask_arr = np.zeros((100, 100, 1), dtype=np.uint8)
    mask_arr[:, :50] = 255
    group.set_mask(Image(mask_arr, ImageFormat.GRAY), Region.from_size(100, 100))

    canvas = Canvas.from_size(100, 100)
    renderer = CanvasRender()

    direct_items = SceneTraverser(renderer, canvas, CanvasFrame).traverse(group)
    list_items = SceneTraverser(renderer, canvas, CanvasFrame).traverse([group])

    assert len(direct_items) == 1
    assert direct_items[0][0] is group
    assert direct_items[0][0] is list_items[0][0]
    np.testing.assert_array_equal(direct_items[0][1][...], list_items[0][1][...])

    direct_scene = renderer.render_scene(group, canvas)
    list_scene = renderer.render_scene([group], canvas)
    np.testing.assert_array_equal(direct_scene[...], list_scene[...])
    np.testing.assert_array_equal(direct_scene[50, 20], [0, 120, 255, 255])
    np.testing.assert_array_equal(direct_scene[50, 80], [0, 0, 0, 0])


def test_scene_traverser_direct_invisible_group_returns_empty(mocker):
    """Valida que traverse(group) com group.visible=False descarta o grupo sem renderizar filhos."""
    child = make_layer(50, 50, color=(255, 0, 0, 255))
    group = GroupLayer(name="HiddenGroup")
    group.append(child)
    group.visible = False

    renderer = CanvasRender()
    spy = mocker.spy(renderer, "render_area")
    result = SceneTraverser(renderer, Canvas.from_size(50, 50), CanvasFrame).traverse(
        group
    )

    assert result == []
    assert spy.call_count == 0


# ==============================================================================
# Casos de Borda: Culling Total e Recortes de Borda no Renderizador
# ==============================================================================


def test_canvas_render_area_culling_total_retorna_none(mocker):
    """Valida se CanvasRender.render_area descarta camadas fora do Canvas retornando None sem invocar warp_patch."""
    spy_patch = mocker.spy(anicrop.render, "warp_patch")
    canvas = Canvas.from_size(500, 500)
    layer = make_layer(w=100, h=100, x=1000, y=1000)
    frame = CanvasFrame(layer, canvas)

    renderer = CanvasRender()
    result = renderer.render_area(layer, frame)

    assert result is None
    assert not spy_patch.called


@pytest.mark.parametrize(
    "layer_rect, canvas_size, expected_size",
    [
        pytest.param(
            (-40, -30, 100, 100),
            (500, 500),
            (60, 70),
            id="recorte_topo_esquerdo_coords_negativas",
        ),
        pytest.param(
            (450, 470, 100, 100),
            (500, 500),
            (50, 30),
            id="recorte_base_direita_limite_canvas",
        ),
    ],
)
def test_canvas_render_area_recorte_parcial_retorna_dimensao_exata(
    layer_rect, canvas_size, expected_size
):
    """Valida se CanvasRender.render_area recorta e retorna o retalho com a dimensão visível exata."""
    canvas = Canvas.from_size(*canvas_size)
    layer = make_layer(
        w=layer_rect[2], h=layer_rect[3], x=layer_rect[0], y=layer_rect[1]
    )
    frame = CanvasFrame(layer, canvas)

    renderer = CanvasRender()
    result = renderer.render_area(layer, frame)

    assert result is not None
    assert result.size == expected_size


# ==============================================================================
# Casos de Borda: GroupLayer Vazio e Filhos Fora da Tela (SceneTraverser)
# ==============================================================================


def test_scene_traverser_grupo_vazio_retorna_lista_vazia():
    """Valida se o SceneTraverser descarta imediatamente um GroupLayer sem camadas filhas."""
    group = GroupLayer()
    traverser = SceneTraverser(CanvasRender(), Canvas.from_size(500, 500), CanvasFrame)

    result = traverser.traverse([group])

    assert result == []


def test_scene_traverser_grupo_com_todos_filhos_fora_da_tela_retorna_lista_vazia():
    """Valida se o SceneTraverser descarta o GroupLayer quando todos os seus filhos sofrem culling total."""
    group = GroupLayer()
    group.append(make_layer(100, 100, x=1000, y=1000))
    group.append(make_layer(100, 100, x=-500, y=-500))

    traverser = SceneTraverser(CanvasRender(), Canvas.from_size(500, 500), CanvasFrame)

    result = traverser.traverse([group])

    assert result == []


# ==============================================================================
# Otimização: Fast-Path para Translação Pura (Bypass de warp_patch)
# ==============================================================================


@pytest.mark.parametrize(
    "tx, ty",
    [
        pytest.param(10, 20, id="transladado_inteiro_ativa_fast_path"),
        pytest.param(0, 0, id="identidade_ativa_fast_path"),
    ],
)
def test_render_image_fast_path_translacao_pura(mocker, tx, ty):
    """Valida se render_image realiza bypass completo de warp_patch em matrizes de translação pura."""
    spy_patch = mocker.spy(anicrop.render, "warp_patch")
    img = make_img(w=100, h=100, color=(255, 0, 0, 255))
    layer = make_layer(w=100, h=100, x=tx, y=ty, color=(255, 0, 0, 255))
    canvas = Canvas.from_size(200, 200)
    frame = CanvasFrame(layer, canvas)
    m_local = np.identity(3, dtype=np.float32)

    result = render_image(img, frame, m_local)

    assert result is not None
    warped_image, dest_region = result
    assert dest_region == Region.from_size(100, 100)
    assert not spy_patch.called
    np.testing.assert_array_equal(warped_image[0, 0], [255, 0, 0, 255])


def test_render_image_rotacao_nao_ativa_fast_path(mocker):
    """Valida se render_image continua delegando para warp_patch quando houver rotação ou escala."""
    spy_patch = mocker.spy(anicrop.render, "warp_patch")
    img = make_img(w=100, h=100, color=(255, 0, 0, 255))
    layer = make_layer(w=100, h=100, color=(255, 0, 0, 255))
    layer.transform.rotate(45)
    canvas = Canvas.from_size(200, 200)
    frame = CanvasFrame(layer, canvas)
    m_local = np.identity(3, dtype=np.float32)

    result = render_image(img, frame, m_local)

    assert result is not None
    assert spy_patch.called


def test_canvas_render_area_translacao_pura_com_mock_blend(mocker):
    """Valida se CanvasRender.render_area executa o fast-path sem invocar warp_patch nem onerar blend."""
    spy_patch = mocker.spy(anicrop.render, "warp_patch")

    layer = make_layer(w=100, h=100, x=10, y=10)
    canvas = Canvas.from_size(200, 200)
    frame = CanvasFrame(layer, canvas)

    renderer = CanvasRender()
    result = renderer.render_area(layer, frame)

    assert result is not None
    assert not spy_patch.called


def test_render_image_fast_path_recorte_negativo_preserva_pixels_corretos():
    """Valida se o fast-path com coordenadas negativas fatia a sub-região correta da imagem fonte."""
    data = np.zeros((100, 100, 4), dtype=np.uint8)
    data[:50, :] = [255, 0, 0, 255]
    data[50:, :] = [0, 0, 255, 255]
    img = Image(data, ImageFormat.RGBA)

    layer = Layer(img)
    layer.region += (0, -50)
    canvas = Canvas.from_size(100, 100)
    frame = CanvasFrame(layer, canvas)
    m_local = np.identity(3, dtype=np.float32)

    result = render_image(img, frame, m_local)

    assert result is not None
    warped_image, dest_region = result
    assert dest_region == Region.from_size(100, 50)
    assert warped_image.size == (100, 50)
    np.testing.assert_array_equal(warped_image[0, 0], [0, 0, 255, 255])


def test_scene_traverser_pre_culling_ignora_camadas_e_grupos_fora_da_superficie(mocker):
    """Valida se o SceneTraverser descarta camadas e grupos fora da superfície sem instanciar frames."""
    stack = LayerStack()
    layer_in = make_layer(w=50, h=50, x=10, y=10)
    layer_out = make_layer(w=50, h=50, x=500, y=500)
    group_out = GroupLayer()
    group_child = make_layer(w=50, h=50, x=1000, y=1000)
    group_out.append(group_child)
    stack.append(layer_in)
    stack.append(layer_out)
    stack.append(group_out)
    canvas = Canvas.from_size(100, 100)
    renderer = CanvasRender()
    spy_render = mocker.spy(renderer, "render_area")
    _ = renderer.render_scene(stack, canvas)

    assert spy_render.call_count == 1
    assert spy_render.call_args[0][0] == layer_in


def test_scene_traverser_pre_culling_respeita_view_region_em_render_patch(mocker):
    """Valida se o SceneTraverser filtra por view_region durante render_patch."""
    stack = LayerStack()
    layer_in_canvas_but_out_of_patch = make_layer(w=20, h=20, x=10, y=10)
    layer_in_patch = make_layer(w=20, h=20, x=80, y=80)
    stack.append(layer_in_canvas_but_out_of_patch)
    stack.append(layer_in_patch)
    canvas = Canvas.from_size(200, 200)
    patch_region = Region.from_rect(70, 70, 50, 50)

    renderer = CanvasRender()
    spy_render = mocker.spy(renderer, "render_area")
    _ = renderer.render_patch(stack, canvas, patch_region)

    assert spy_render.call_count == 1
    assert spy_render.call_args[0][0] == layer_in_patch


def test_scene_traverser_culling_camada_com_opacidade_zero(mocker):
    """Valida se o SceneTraverser descarta camadas com opacidade zero sem chamar render_area."""
    stack = LayerStack()
    layer_visible = make_layer(w=20, h=20, x=10, y=10)
    layer_invisible = make_layer(w=20, h=20, x=40, y=40)
    layer_invisible.opacity = 0.0
    stack.append(layer_visible)
    stack.append(layer_invisible)
    canvas = Canvas.from_size(100, 100)

    renderer = CanvasRender()
    spy_render = mocker.spy(renderer, "render_area")
    _ = renderer.render_scene(stack, canvas)

    assert spy_render.call_count == 1
    assert spy_render.call_args[0][0] == layer_visible


def test_warp_affine_com_parametro_dst_reutiliza_buffer_prealocado():
    """Valida se warp_affine escreve diretamente no buffer pré-alocado passado em dst."""
    src_data = np.full((50, 50, 4), 255, dtype=np.uint8)
    m_cv2 = np.identity(3, dtype=np.float64)
    dst_buffer = np.zeros((50, 50, 4), dtype=np.uint8)

    result = warp_affine(src_data, m_cv2, (50, 50), dst=dst_buffer)

    assert result is dst_buffer
    np.testing.assert_array_equal(result[0, 0], [255, 255, 255, 255])


def test_warp_patch_com_parametro_dst_escreve_diretamente_no_buffer():
    """Valida se warp_patch reaproveita o array de destino passado em dst."""
    src_img = make_img(w=50, h=50, color=(255, 0, 0, 255))
    m_global = np.identity(3, dtype=np.float32)
    dst_region = Region.from_size(50, 50)
    dst_buffer = np.zeros((50, 50, 4), dtype=np.uint8)

    result = warp_patch(src_img, m_global, dst_region, dst=dst_buffer)

    assert result is dst_buffer
    np.testing.assert_array_equal(result[0, 0], [255, 0, 0, 255])


def test_renderer_scratch_buffer_reutiliza_memoria_e_expande_conforme_necessidade():
    """Valida se o scratch buffer reaproveita fatias do mesmo array e expande sob demanda."""
    renderer = CanvasRender()

    # 1. Primeira alocação (100x100)
    renderer._scratch_buffer.configure((100, 100), ImageFormat.RGBA)
    _ = renderer._scratch_buffer[Region.from_size(100, 100)]
    buf1 = renderer._scratch_buffer._image
    assert buf1 is not None
    assert buf1.width >= 100
    assert buf1.height >= 100

    # 2. Segunda requisição menor (50x50) deve reutilizar o mesmo array base
    renderer._scratch_buffer.configure((50, 50), ImageFormat.RGBA)
    _ = renderer._scratch_buffer[Region.from_size(50, 50)]
    buf2 = renderer._scratch_buffer._image
    assert buf2 is buf1

    # 3. Terceira requisição maior (300x300) deve expandir o buffer
    renderer._scratch_buffer.configure((300, 300), ImageFormat.RGBA)
    _ = renderer._scratch_buffer[Region.from_size(300, 300)]
    buf3 = renderer._scratch_buffer._image
    assert buf3 is not buf1


def test_render_single_edit_full_frame_returns_direct_image():
    """Valida se _render_single_edit retorna a imagem diretamente quando cobre 100% da área do frame."""
    layer = make_layer(w=100, h=80, color=(255, 0, 0, 255))
    renderer = CanvasRender()
    frame = CanvasFrame(layer, Canvas.from_size(100, 80))

    result = renderer._render_single_edit(
        layer.edits[0], layer, frame, InterpMode.LANCZOS
    )

    assert result is not None
    assert result.size == (100, 80)
    assert np.all(result[...][:, :, 0] == 255)


def test_render_single_edit_partial_patch_blends_into_layer_image():
    """Valida se _render_single_edit compõe no layer_image quando o patch do edit é menor que a camada."""
    layer = make_layer(w=100, h=100, color=(0, 0, 0, 0))
    patch_img = Image(
        np.full((40, 40, 4), (0, 255, 0, 255), dtype=np.uint8), ImageFormat.RGBA
    )
    patch_edit = EditLayer(
        patch_img, Region.from_rect(30, 30, 40, 40), np.identity(3, dtype=np.float32)
    )

    renderer = CanvasRender()
    frame = CanvasFrame(layer, Canvas.from_size(100, 100))

    result = renderer._render_single_edit(
        patch_edit, layer, frame, InterpMode.LANCZOS
    )

    assert result is not None
    assert result.size == (100, 100)
    assert np.all(result[30:70, 30:70, 1] == 255)
    assert np.all(result[0:30, 0:30, 3] == 0)


def test_render_area_out_of_bounds_returns_none():
    """Valida se render_area retorna None quando o layer está fora da área visível do frame."""
    layer = make_layer(w=100, h=100, color=(255, 0, 0, 255))
    layer.transform.translate(500, 500)

    renderer = CanvasRender()
    canvas = Canvas.from_size(100, 100)
    frame = CanvasFrame(layer, canvas)

    result = renderer.render_area(layer, frame, InterpMode.LANCZOS)

    assert result is None


@pytest.mark.parametrize(
    "fmt, color",
    [
        pytest.param(ImageFormat.RGB, (200, 100, 50), id="format_rgb"),
        pytest.param(ImageFormat.RGBA, (10, 20, 30, 255), id="format_rgba"),
        pytest.param(ImageFormat.GRAY, (128,), id="format_gray"),
    ],
)
def test_render_single_edit_preserves_image_format(fmt, color):
    """Valida se _render_single_edit preserva o formato de cor correto da camada."""
    data = np.zeros((40, 60, len(color)), dtype=np.uint8)
    data[:] = color
    layer = Layer(Image(data, fmt))
    renderer = CanvasRender()
    frame = CanvasFrame(layer, Canvas.from_size(60, 40))

    result = renderer._render_single_edit(
        layer.edits[0], layer, frame, InterpMode.LANCZOS
    )

    assert result is not None
    assert result.format == fmt
    assert result.size == (60, 40)


def test_render_container_combina_camadas_lado_a_lado():
    """Valida se render_container calcula o Canvas automaticamente pela uniao das global_regions."""
    l1 = make_layer(w=50, h=50, color=(255, 0, 0, 255))
    l2 = make_layer(w=50, h=50, color=(0, 0, 255, 255))
    l2.transform.translate(50, 0)

    renderer = CanvasRender()
    result = renderer.render_container([l1, l2], format=ImageFormat.RGBA)

    assert result is not None
    assert result.size == (100, 50)
    assert np.array_equal(result[0, 0], [255, 0, 0, 255])
    assert np.array_equal(result[0, 50], [0, 0, 255, 255])


def test_render_container_respeita_ordem_de_sobreposicao():
    """Valida se a ordem da lista determina qual camada fica no topo na composicao."""
    l1 = make_layer(w=50, h=50, color=(255, 0, 0, 255))
    l2 = make_layer(w=50, h=50, color=(0, 255, 0, 255))

    renderer = CanvasRender()
    result_over = renderer.render_container([l1, l2], format=ImageFormat.RGBA)
    result_under = renderer.render_container([l2, l1], format=ImageFormat.RGBA)

    assert result_over is not None and result_under is not None
    assert np.array_equal(result_over[0, 0], [0, 255, 0, 255])
    assert np.array_equal(result_under[0, 0], [255, 0, 0, 255])


def test_render_container_com_sequencia_vazia_retorna_none():
    """Valida se render_container retorna None quando recebe uma sequencia sem camadas."""
    renderer = CanvasRender()
    result = renderer.render_container([])

    assert result is None


def test_render_container_com_camada_invisivel_retorna_none():
    """Valida se render_container retorna None quando todas as camadas sao invisiveis."""
    l1 = make_layer(w=50, h=50)
    l1.visible = False

    renderer = CanvasRender()
    result = renderer.render_container([l1])

    assert result is None


def test_render_container_com_bg_color():
    """Valida se render_container aplica o bg_color no canvas gerado automaticamente."""
    l1 = make_layer(w=50, h=50, color=(255, 0, 0, 255))
    l1.transform.translate(50, 50)

    renderer = CanvasRender()
    result = renderer.render_container(
        [l1], format=ImageFormat.RGBA, bg_color=(0, 255, 0, 255)
    )

    assert result is not None
    assert result.size == (50, 50)
    assert np.array_equal(result[0, 0], [255, 0, 0, 255])


def test_render_single_edit_com_distorcao_nao_retorna_referencia_ao_scratch_buffer():
    """Valida se _render_single_edit com distorcao retorna uma imagem isolada e nao o scratch buffer compartilhado."""
    layer = make_layer(w=60, h=60, color=(255, 0, 0, 255))
    layer.transform.rotate(45)

    renderer = CanvasRender()
    frame = CanvasFrame(layer, Canvas(layer.global_region))

    rendered = renderer.render_area(layer, frame)

    assert rendered is not None
    scratch_allocated = renderer._scratch_buffer._ensure_allocated()
    assert not np.shares_memory(rendered[...], scratch_allocated[...])


def test_warp_patch_com_padding_nas_quatro_bordas_preenche_transparencia():
    """Valida se warp_patch com Lanczos sob rotacao preenche bordas externas com transparencia via ScratchBuffer."""
    img = make_img(w=40, h=40, color=(255, 0, 0, 255))
    layer = Layer(img)
    layer.transform.rotate(45)
    dst_region = layer.global_region

    result = warp_patch(
        img,
        layer.transform.matrix,
        dst_region,
        interp=InterpMode.LANCZOS,
    )

    assert result is not None
    assert result.shape[0] == int(round(dst_region.height))
    assert result.shape[1] == int(round(dst_region.width))
    assert result[0, 0, 3] == 0


def test_warp_patch_recorte_parcial_posiciona_pixels_corretamente_no_scratch():
    """Valida se warp_patch posiciona pixels reais no offset correto quando a regiao alvo extrapola a imagem."""
    img = make_img(w=50, h=50, color=(0, 255, 0, 255))
    m_global = mat_translation(10, 10)
    dst_region = Region.from_size(20, 20)

    result = warp_patch(
        img,
        m_global,
        dst_region,
        interp=InterpMode.LANCZOS,
    )

    assert result is not None
    assert result.shape == (20, 20, 4)
    np.testing.assert_array_equal(result[10, 10], [0, 255, 0, 255])


def test_render_scene_rotacao_fracionaria_hard_masking_sem_size_mismatch():
    """Valida se transformações fracionárias contínuas não causam divergência de 1px em hard_masking."""
    l1 = make_layer(w=200, h=200, color=(255, 0, 0, 255))
    l2 = make_layer(w=200, h=200, color=(0, 255, 0, 255))
    l2.blend_mode = BlendMode.HARD_MASKING
    l2.transform.rotate(15.5).scale(1.033, 1.033).translate(50.3, 20.7)

    renderer = CanvasRender()
    rendered = renderer.render_container([l1, l2])

    assert rendered is not None
    assert rendered.width > 200
    assert rendered.height > 200


def test_render_scene_rotacao_fracionaria_solid_fill_sem_size_mismatch():
    """Valida se transformações fracionárias contínuas funcionam perfeitamente com BlendMode.SOLID_FILL."""
    l1 = make_layer(w=200, h=200, color=(255, 0, 0, 255))
    l2 = make_layer(w=200, h=200, color=(0, 255, 0, 255))
    l2.blend_mode = BlendMode.SOLID_FILL
    l2.transform.rotate(15.5).scale(1.033, 1.033).translate(50.3, 20.7)

    renderer = CanvasRender()
    rendered = renderer.render_container([l1, l2])

    assert rendered is not None
    assert rendered.width > 200
    assert rendered.height > 200


@pytest.mark.parametrize(
    ("fmt", "expected"),
    [
        (ImageFormat.GRAY, False),
        (ImageFormat.GRAY_ALPHA, True),
        (ImageFormat.RGB, False),
        (ImageFormat.RGBA, True),
        (ImageFormat.PRGBA, False),
        (ImageFormat.RGBX, False),
        (ImageFormat.CMYK, False),
        (ImageFormat.CMYK_ALPHA, True),
    ],
    ids=[
        "gray_has_no_alpha",
        "gray_alpha_is_straight",
        "rgb_has_no_alpha",
        "rgba_is_straight",
        "prgba_is_premultiplied",
        "rgbx_has_no_alpha",
        "cmyk_has_no_alpha",
        "cmyk_alpha_is_straight",
    ],
)
def test_image_format_is_straight_alpha(fmt: ImageFormat, expected: bool):
    """Valida se a property is_straight_alpha identifica corretamente formatos com alfa desvinculado."""
    assert fmt.is_straight_alpha == expected


def test_warp_affine_straight_alpha_preserva_cores_na_borda():
    """Valida se warp_affine isolado preserva o canal de cor pleno nas bordas sem franja escura."""
    src = np.full((100, 100, 4), [255, 0, 0, 255], dtype=np.uint8)
    rot = np.array([
        [0.9961947, -0.08715574, 6.548052],
        [0.08715574, 0.9961947, -2.167522],
    ], dtype=np.float64)

    out = warp_affine(src, rot, (105, 105), interp=InterpMode.LANCZOS, format=ImageFormat.RGBA)
    edge_mask = (out[:, :, 3] >= 150) & (out[:, :, 3] < 255)
    red_values = out[:, :, 0][edge_mask]

    assert red_values.min() == 255
    assert red_values.mean() == 255.0


def test_warp_patch_straight_alpha_preserva_cores_na_borda():
    """Valida se warp_patch preserva as cores plenas da imagem nas margens de subpixel sob rotacao."""
    img = make_img(w=100, h=100, color=(255, 0, 0, 255), form=ImageFormat.RGBA)
    m_global = np.array([
        [0.9961947, -0.08715574, 6.548052],
        [0.08715574, 0.9961947, -2.167522],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    dst_region = Region.from_size(105, 105)

    result = warp_patch(img, m_global, dst_region, interp=InterpMode.LANCZOS)
    assert result is not None

    edge_mask = (result[:, :, 3] >= 150) & (result[:, :, 3] < 255)
    red_values = result[:, :, 0][edge_mask]

    assert red_values.min() == 255
    assert red_values.mean() == 255.0


@pytest.mark.parametrize(
    ("dtype", "max_val", "atol"),
    [
        (np.uint8, 255, 0),
        (np.uint16, 65535, 0),
        (np.float32, 1.0, 1e-4),
    ],
    ids=["uint8", "uint16", "float32"],
)
def test_warp_affine_multi_dtype_preserva_cores_na_borda(dtype: type, max_val: float, atol: float):
    """Valida se a preservacao de cor na borda opera com paridade numerica entre dtypes suportados."""
    src: np.ndarray = np.full((100, 100, 4), max_val, dtype=dtype)
    rot = np.array([
        [0.9961947, -0.08715574, 6.548052],
        [0.08715574, 0.9961947, -2.167522],
    ], dtype=np.float64)

    out = warp_affine(src, rot, (105, 105), interp=InterpMode.LANCZOS)
    edge_mask = (out[:, :, 3] >= (0.5 * max_val)) & (out[:, :, 3] < max_val)
    red_values = out[:, :, 0][edge_mask]

    assert np.isclose(red_values.min(), max_val, atol=atol)
    assert np.isclose(red_values.mean(), max_val, atol=atol)


def test_transform_image_com_pivo_padrao_centro():
    """Valida se transform_image rotaciona Image no centro preservando cores na borda."""
    img = make_img(w=100, h=100, color=(255, 0, 0, 255), form=ImageFormat.RGBA)

    out = transform_image(img, angle=5.0, scale=1.0, interp=InterpMode.LANCZOS)

    assert isinstance(out, Image)
    assert out.format == ImageFormat.RGBA
    assert out.width > 100
    assert out.height > 100

    edge_mask = (out[..., 3] >= 150) & (out[..., 3] < 255)
    red_values = out[..., 0][edge_mask]
    assert red_values.min() == 255
    assert red_values.mean() == 255.0


def test_transform_image_com_pivo_descentralizado():
    """Valida se transform_image acomoda o bounding box com pivos arbitrarios sem cortes."""
    img = make_img(w=100, h=100, color=(0, 255, 0, 255), form=ImageFormat.RGBA)

    out = transform_image(
        img,
        angle=15.0,
        scale=(1.1, 1.1),
        pivot_angle=(0.0, 0.0),
        pivot_scale=(0.0, 0.0),
        interp=InterpMode.LANCZOS,
    )

    assert isinstance(out, Image)
    assert out.width > 100
    assert out.height > 100
    assert (out[..., 1] > 0).any()


def test_transform_image_com_scratch_buffer():
    """Valida se transform_image aceita ScratchBuffer em dst e reutiliza memoria sob demanda."""
    scratch = ScratchBuffer()
    img = make_img(w=50, h=50, color=(255, 0, 0, 255), form=ImageFormat.RGBA)

    out = transform_image(img, angle=5.0, dst=scratch)

    assert scratch.was_used is True
    assert isinstance(out, Image)
    assert out.format == ImageFormat.RGBA
    assert out.width > 50
    assert out.height > 50
    assert (out[..., 3] > 0).any()


def test_transform_image_exportada_no_top_level_anicrop():
    """Valida se transform_image e exportada e acessivel diretamente via namespace anicrop."""
    assert hasattr(anicrop, "transform_image")
    assert callable(anicrop.transform_image)


def test_calculate_patch_warp_matrix_afim_equivalencia():
    """Valida se a composicao afim direta e identica ao produto das matrizes de translacao."""
    M_global = np.array(
        [[1.5, -0.4, 120.0], [0.3, 1.2, -80.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    src_tl = (45.0, 60.0)
    dst_tl = (100.0, 150.0)

    fast_m = calculate_patch_warp_matrix(M_global, src_tl, dst_tl, WarpMode.AFFINE)

    M_src = mat_translation(*src_tl)
    M_dst_inv = mat_translation(-dst_tl[0], -dst_tl[1])
    expected = (M_dst_inv @ M_global @ M_src)[:2, :].astype(np.float64)

    assert fast_m.shape == (2, 3)
    assert fast_m.dtype == np.float64
    np.testing.assert_allclose(fast_m, expected, atol=1e-5)


def test_calculate_patch_warp_matrix_perspectiva():
    """Valida calculo da matriz completa 3x3 quando o modo for perspectiva."""
    M_global = np.array(
        [[1.5, -0.4, 120.0], [0.3, 1.2, -80.0], [0.001, -0.002, 1.0]],
        dtype=np.float32,
    )
    src_tl = (10.0, 20.0)
    dst_tl = (30.0, 40.0)

    persp_m = calculate_patch_warp_matrix(M_global, src_tl, dst_tl, WarpMode.PERSPECTIVE)

    assert persp_m.shape == (3, 3)
    assert persp_m.dtype == np.float64


def test_render_scene_bgra_canvas_and_layers():
    """Valida renderização completa de cena em BGRA com camadas e grupos."""
    stack = LayerStack()
    # BGR cor: B=200, G=100, R=50, A=255
    bgra_img = make_img(w=50, h=50, color=(200, 100, 50, 255), form=ImageFormat.BGRA)
    layer = Layer(bgra_img)

    group = GroupLayer()
    group_child = Layer(make_img(w=30, h=30, color=(10, 20, 30, 255), form=ImageFormat.BGRA))
    group.append(group_child)

    stack.append(layer)
    stack.append(group)

    canvas = Canvas.from_size(100, 100)
    renderer = CanvasRender()
    result = renderer.render_scene(stack, canvas, format=ImageFormat.BGRA)

    assert result.format == ImageFormat.BGRA
    assert result.shape == (100, 100, 4)
    # Na área do filho do grupo (top-left 30x30): cor do filho (10, 20, 30, 255)
    np.testing.assert_array_equal(result[0, 0], [10, 20, 30, 255])
    # Na área da camada base (40, 40): cor da camada (200, 100, 50, 255)
    np.testing.assert_array_equal(result[40, 40], [200, 100, 50, 255])


def test_render_scene_bgr_canvas_output():
    """Valida que renderizar com format=BGR entrega uma imagem de 3 canais sem alfa."""
    stack = LayerStack()
    bgra_img = make_img(w=50, h=50, color=(200, 100, 50, 255), form=ImageFormat.BGRA)
    stack.append(Layer(bgra_img))

    canvas = Canvas.from_size(60, 60)
    renderer = CanvasRender()
    result = renderer.render_scene(stack, canvas, format=ImageFormat.BGR)

    assert result.format == ImageFormat.BGR
    assert result.shape == (60, 60, 3)
    np.testing.assert_array_equal(result[10, 10], [200, 100, 50])


def test_render_scene_harmonizes_rgb_layer_on_bgra_canvas():
    """Valida que camadas em RGB/RGBA são harmonizadas automaticamente sobre Canvas BGRA."""
    stack = LayerStack()
    # Camada em RGB (R=255, G=0, B=0, A=255) -> em BGR é (0, 0, 255, 255)
    rgb_img = make_img(w=40, h=40, color=(255, 0, 0, 255), form=ImageFormat.RGBA)
    stack.append(Layer(rgb_img))

    canvas = Canvas.from_size(50, 50)
    renderer = CanvasRender()
    result = renderer.render_scene(stack, canvas, format=ImageFormat.BGRA)

    assert result.format == ImageFormat.BGRA
    # Vermelho RGB (255, 0, 0) harmonizado para BGRA deve ter B=0, G=0, R=255, A=255
    np.testing.assert_array_equal(result[5, 5], [0, 0, 255, 255])


def test_render_scene_invoca_wrap_do_cache(mocker):
    """Valida se render_scene invoca cache.wrap na entrada com container e surface."""
    stack = LayerStack()
    stack.append(make_layer(w=40, h=40))
    canvas = Canvas.from_size(50, 50)
    renderer = CanvasRender()

    mock_cache = mocker.MagicMock()
    mock_cache.wrap.return_value = stack
    _ = renderer.render_scene(stack, canvas, cache=mock_cache)

    mock_cache.wrap.assert_called_once_with(
        stack, None, surface=canvas, interp=InterpMode.LANCZOS, clip_canvas=False
    )


def test_render_patch_invoca_wrap_do_cache(mocker):
    """Valida se render_patch invoca cache.wrap repassando effective_region e surface."""
    stack = LayerStack()
    stack.append(make_layer(w=40, h=40))
    canvas = Canvas.from_size(50, 50)
    renderer = CanvasRender()

    mock_cache = mocker.MagicMock()
    mock_cache.wrap.return_value = stack
    _ = renderer.render_patch(
        stack, canvas, Region.from_size(30, 30), cache=mock_cache
    )

    mock_cache.wrap.assert_called_once_with(
        stack,
        Region.from_size(30, 30),
        surface=canvas,
        interp=InterpMode.LANCZOS,
        clip_canvas=False,
    )


def test_render_container_repassa_parametro_cache(mocker):
    """Valida se CanvasRender.render_container repassa o parametro cache para render_scene."""
    layer = make_layer(w=40, h=40)
    renderer = CanvasRender()

    mock_cache = mocker.MagicMock()
    mock_cache.wrap.return_value = [layer]
    _ = renderer.render_container([layer], cache=mock_cache)

    mock_cache.wrap.assert_called_once()
    args, kwargs = mock_cache.wrap.call_args
    assert args == ([layer], None)
    assert isinstance(kwargs["surface"], Canvas)
    assert kwargs["clip_canvas"] is False


def test_render_layer_repassa_parametro_cache(mocker):
    """Valida se CanvasRender.render_layer invoca cache.wrap na entrada com a camada."""
    layer = make_layer(w=40, h=40)
    renderer = CanvasRender()

    mock_cache = mocker.MagicMock()
    mock_cache.wrap.return_value = layer
    _ = renderer.render_layer(layer, cache=mock_cache)

    mock_cache.wrap.assert_called_once_with(layer, interp=InterpMode.LANCZOS)


def test_culling_por_oclusao_em_canvas_com_origem_deslocada(mocker):
    """Valida que culling por oclusao usa targ_region e funciona quando surface.top_left != (0, 0)."""
    canvas = Canvas.from_rect(500, 500, 100, 100)
    bottom = make_layer(w=100, h=100, color=(255, 0, 0, 255))
    bottom.region = Region.from_rect(500, 500, 100, 100)
    top = make_layer(w=100, h=100, color=(0, 255, 0, 255))
    top.region = Region.from_rect(500, 500, 100, 100)

    renderer = CanvasRender()
    spy_render_area = mocker.spy(renderer, "render_area")

    result = renderer.render_scene([bottom, top], canvas)

    assert spy_render_area.call_count == 1
    assert np.array_equal(result[50, 50], [0, 255, 0, 255])


def test_render_area_nao_muta_layer_opacity_mask():
    """Valida que render_scene nao escreve estado mutavel em layer._opacity_mask."""
    canvas = Canvas.from_size(60, 60)
    layer = make_layer(w=60, h=60, color=(100, 150, 200, 255))
    renderer = CanvasRender()

    renderer.render_scene([layer], canvas)

    assert layer._opacity_mask is None


def test_concurrent_multi_thread_render_with_separate_caches_matches_reference():
    """Valida renderizacao concorrente em multiplas threads sobre a mesma cena com caches proprios."""
    canvas = Canvas.from_size(120, 120)
    bg = make_layer(w=120, h=120, color=(20, 40, 80, 255))
    fg = make_layer(w=60, h=60, color=(220, 80, 30, 255))
    fg.region = Region.from_rect(30, 30, 60, 60)
    fg.transform.rotate(25)
    fg.effects.add(BlurFilter(radius=2.0))
    stack = LayerStack()
    stack.append(bg)
    stack.append(fg)

    shared_canvas_renderer = CanvasRender()
    shared_viewport_renderer = ViewportRender()
    ref_canvas = shared_canvas_renderer.render_scene(stack, canvas)

    vp_gt = Viewport((240, 240), canvas=canvas)
    vp_gt.zoom = 1.5
    vp_gt.layout.pin((60, 60))
    ref_viewport = shared_viewport_renderer.render_scene(stack, vp_gt)[60:180, 60:180]

    def render_canvas_worker() -> np.ndarray:
        cache = LayerCache()
        cache.register(stack)
        out = shared_canvas_renderer.render_scene(stack, canvas, cache=cache)
        out2 = shared_canvas_renderer.render_scene(stack, canvas, cache=cache)
        cache.close()
        shared_canvas_renderer.close()
        clear_render_scratch()
        assert np.array_equal(out[...], out2[...])
        return out[...].copy()

    def render_viewport_worker() -> np.ndarray:
        vp = Viewport((120, 120), canvas=canvas)
        vp.zoom = 1.5
        cache = LayerCache()
        cache.register(stack)
        out = shared_viewport_renderer.render_scene(stack, vp, cache=cache)
        out2 = shared_viewport_renderer.render_scene(stack, vp, cache=cache)
        cache.close()
        shared_viewport_renderer.close()
        clear_render_scratch()
        assert np.array_equal(out[...], out2[...])
        return out[...].copy()

    with ThreadPoolExecutor(max_workers=4) as pool:
        f_c1 = pool.submit(render_canvas_worker)
        f_v1 = pool.submit(render_viewport_worker)
        f_c2 = pool.submit(render_canvas_worker)
        f_v2 = pool.submit(render_viewport_worker)
        results_c = [f_c1.result(), f_c2.result()]
        results_v = [f_v1.result(), f_v2.result()]

    assert np.array_equal(results_c[0], ref_canvas[...])
    assert np.array_equal(results_c[1], ref_canvas[...])
    assert np.array_equal(results_v[0], ref_viewport[...])
    assert np.array_equal(results_v[1], ref_viewport[...])


def test_generate_opacity_mask_non_square_target_size_and_zero_viewport():
    """Valida que generate_opacity_mask aloca (h, w) em target_size nao quadrado e guarda viewport nula."""
    img = make_img(100, 50, (255, 0, 0, 255))
    mask = generate_opacity_mask(
        img,
        Region.from_size(100, 50),
        viewport_size=(100.0, 50.0),
        target_size=(64.0, 32.0),
    )

    assert mask.shape == (32, 64)
    assert np.all(mask == 255)

    zero_mask = generate_opacity_mask(
        img,
        Region.from_size(100, 50),
        viewport_size=(0.0, 50.0),
        target_size=(64.0, 32.0),
    )
    assert zero_mask.shape == (32, 64)
    assert np.all(zero_mask == 0)


def test_group_layer_promotes_format_and_dtype_across_mixed_children():
    """Valida que GroupLayer preserva canais de cor (GRAY sobre RGBA) e promocao de dtype entre filhos."""
    rgba_child = make_layer(100, 100, color=(255, 40, 20, 255))
    gray_patch = Layer(
        Image(np.full((40, 40, 1), 200, dtype=np.uint8), ImageFormat.GRAY),
        name="GrayTop",
    )
    group = GroupLayer()
    group.append(rgba_child)
    group.append(gray_patch)

    renderer = CanvasRender()
    result = renderer.render_layer(group)

    assert result is not None
    assert result.format == ImageFormat.RGBA
    np.testing.assert_array_equal(result[80, 80], [255, 40, 20, 255])

    f32_child = Layer(
        Image(np.full((40, 40, 4), [0.5, 0.25, 0.75, 1.0], dtype=np.float32), ImageFormat.RGBA),
        name="F32",
    )
    mixed_group = GroupLayer()
    mixed_group.append(rgba_child)
    mixed_group.append(f32_child)

    mixed_out = renderer.render_layer(mixed_group)
    assert mixed_out is not None
    assert mixed_out.dtype == np.float32


def test_flatten_edits_and_cache_promote_dtype_across_edits():
    """Valida que _flatten_edits e LayerCache promovem dtype de uint8 para float32 quando ha edit float32."""
    layer = Layer(make_img(40, 40, (100, 0, 0, 255)))
    f32_patch = Image(
        np.full((20, 20, 4), [0.0, 0.5, 0.25, 1.0], dtype=np.float32),
        ImageFormat.RGBA,
    )
    layer.add_edit(f32_patch, Region.from_rect(10, 10, 20, 20))

    renderer = CanvasRender()
    direct = renderer.render_layer(layer)
    assert direct is not None
    assert direct.dtype == np.float32

    cache = LayerCache()
    cache.register(layer)
    cached = renderer.render_layer(layer, cache=cache)
    cache.close()
    assert cached is not None
    assert cached.dtype == np.float32


def test_viewport_render_patch_uses_screen_space_when_panned_and_zoomed():
    """Valida que ViewportRender.render_patch recorta no espaco de tela mesmo com pan e zoom ativos."""
    canvas = Canvas.from_size(200, 200)
    layer = make_layer(200, 200, color=(20, 180, 90, 255))
    vp = Viewport((100, 100), canvas=canvas)
    vp.zoom = 2.0
    vp.region = Region.from_rect(50, 50, 50, 50)

    renderer = ViewportRender()
    full = renderer.render_scene([layer], vp)
    patch_region = Region.from_rect(0, 0, 50, 50)
    patch = renderer.render_patch([layer], vp, patch_region)

    assert patch is not None
    assert patch.size == (50, 50)
    np.testing.assert_array_equal(patch[...], full[patch_region])


def test_fit_group_with_expansive_effect_clips_children_to_frame_without_leaking():
    """Valida que grupo com FitGroupGeometry e DropShadowEffect recorta filhos na moldura sem vazar no padding."""
    canvas = Canvas.from_size(220, 220, bg_color=(0, 0, 0, 0))
    child = make_layer(200, 200, color=(255, 0, 0, 255))
    group = GroupLayer()
    group.append(child)
    group.layout.fit(Region.from_rect(60, 60, 80, 80))
    group.effects.add(
        DropShadowEffect(offset=(12.0, 12.0), blur=2.0, color=(0, 0, 255, 255))
    )

    renderer = CanvasRender()
    out = renderer.render_scene([group], canvas)

    # Interior da moldura tem o filho vermelho
    np.testing.assert_array_equal(out[100, 100], [255, 0, 0, 255])
    # Margem superior-esquerda fora da moldura nao vaza vermelho do filho
    assert int(out[55, 55, 0]) == 0
    # Margem inferior-direita fora da moldura tem sombra azul, sem vazamento vermelho do filho
    assert int(out[146, 146, 0]) == 0
    assert int(out[146, 146, 2]) > 150


@pytest.mark.parametrize(
    ("fmt", "dtype", "color", "expected"),
    [
        pytest.param(ImageFormat.RGBA, np.uint8, (10, 20, 30), [10, 20, 30, 255], id="rgba_u8_rgb"),
        pytest.param(ImageFormat.BGRA, np.uint8, (42, 42, 42, 255), [42, 42, 42, 255], id="bgra_u8_packed"),
        pytest.param(ImageFormat.RGB, np.uint8, (11, 22, 33), [11, 22, 33], id="rgb_u8"),
        pytest.param(ImageFormat.GRAY_ALPHA, np.uint8, (77, 200), [77, 200], id="gray_alpha_u8"),
        pytest.param(ImageFormat.GRAY, np.uint8, (123,), [123], id="gray_u8"),
        pytest.param(ImageFormat.RGBA, np.uint16, (100, 200, 300), [100, 200, 300, 65535], id="rgba_u16"),
        pytest.param(ImageFormat.GRAY_ALPHA, np.float32, (0.25, 0.75), [0.25, 0.75], id="gray_alpha_f32"),
        pytest.param(ImageFormat.RGBA, np.float32, (0.2, 0.4, 0.6), [0.2, 0.4, 0.6, 1.0], id="rgba_f32"),
        pytest.param(ImageFormat.RGBA, np.uint8, 0, [0, 0, 0, 0], id="rgba_u8_scalar_zero"),
    ],
)
def test_image_fill_normalizes_channels_and_alpha_in_place(fmt, dtype, color, expected):
    """Ensure Image.fill normalizes colors across formats/dtypes and fills all pixels in-place."""
    img = Image.new((10, 8), fmt, color=1, dtype=dtype)

    returned = img.fill(color)

    assert returned is img
    expected_arr = np.broadcast_to(
        np.asarray(expected, dtype=dtype), img.shape
    )
    np.testing.assert_allclose(img[...], expected_arr)


def test_image_fill_on_patch_view_and_non_contiguous_array():
    """Ensure Image.fill updates only the target view region and handles negative-stride views safely."""
    base = Image.new((12, 10), ImageFormat.RGBA, color=(1, 2, 3, 255))
    sub = base.view(Region.from_rect(3, 2, 5, 4))
    sub.fill((42, 43, 44, 255))

    np.testing.assert_array_equal(base[0, 0], [1, 2, 3, 255])
    np.testing.assert_array_equal(base[2, 3], [42, 43, 44, 255])
    np.testing.assert_array_equal(base[5, 7], [42, 43, 44, 255])
    np.testing.assert_array_equal(base[6, 8], [1, 2, 3, 255])

    flipped = Image(np.zeros((6, 8, 4), dtype=np.uint8)[:, ::-1, :], ImageFormat.RGBA)
    flipped.fill((7, 8, 9, 255))
    np.testing.assert_array_equal(flipped[0, 0], [7, 8, 9, 255])
    np.testing.assert_array_equal(flipped[-1, -1], [7, 8, 9, 255])


def test_image_new_and_fill_mmap_buffer_packed_path():
    """Ensure packed fill works identically on MMapBuffer-backed Images."""
    img = Image.new((20, 16), ImageFormat.RGBA, color=(42, 43, 44, 255), threshold_pixels=10)
    np.testing.assert_array_equal(img[0, 0], [42, 43, 44, 255])
    np.testing.assert_array_equal(img[-1, -1], [42, 43, 44, 255])

    img.fill((10, 20, 30, 255))
    np.testing.assert_array_equal(img[0, 0], [10, 20, 30, 255])
    np.testing.assert_array_equal(img[-1, -1], [10, 20, 30, 255])
    img.close()


def test_render_scene_into_dst_with_clear_true_and_false():
    """Ensure render_scene composes into dst in-place, respecting clear=True and clear=False."""
    canvas = Canvas.from_size(80, 60, bg_color=(10, 20, 30, 255))
    base_layer = make_layer(40, 40, color=(200, 0, 0, 255))
    overlay = make_layer(20, 20, color=(0, 255, 0, 128))
    overlay.x = 10.0
    overlay.y = 10.0

    renderer = CanvasRender()
    dst = Image.new((80, 60), ImageFormat.RGBA, color=(255, 255, 255, 255))

    # Stage 1+2 with clear=True overwrites old dst with bg_color before compositing base_layer
    out1 = renderer.render_scene([base_layer], canvas, dst=dst, clear=True)
    assert out1 is dst
    np.testing.assert_array_equal(dst[55, 75], [10, 20, 30, 255])
    np.testing.assert_array_equal(dst[5, 5], [200, 0, 0, 255])

    # Stage 3 with clear=False composites overlay directly on top without clearing dst
    out2 = renderer.render_scene([overlay], canvas, dst=dst, clear=False)
    assert out2 is dst
    np.testing.assert_array_equal(dst[55, 75], [10, 20, 30, 255])
    np.testing.assert_array_equal(dst[5, 5], [200, 0, 0, 255])
    assert int(dst[15, 15, 0]) > 80
    assert int(dst[15, 15, 1]) > 100


def test_viewport_render_patch_into_full_dst_updates_only_dirty_region():
    """Ensure ViewportRender.render_patch with full-surface dst updates only the dirty region in-place."""
    canvas = Canvas.from_size(100, 100, bg_color=(0, 0, 0, 255))
    layer = make_layer(100, 100, color=(30, 60, 90, 255))
    vp = Viewport((100, 100), canvas=canvas, bg_color=(204, 204, 204))
    renderer = ViewportRender()

    scene_buf = renderer.render_scene([layer], vp)
    # Paint a green edit inside (20, 20, 30, 30)
    green = Image.new((30, 30), ImageFormat.RGBA, color=(0, 255, 0, 255))
    layer.add_edit(green, Region.from_rect(20, 20, 30, 30))

    # Sentinel pixel outside dirty region must stay untouched
    scene_buf[5, 5] = [1, 2, 3, 255]
    dirty = Region.from_rect(20, 20, 30, 30)
    patch_view = renderer.render_patch([layer], vp, dirty, dst=scene_buf)

    assert patch_view is not None
    assert patch_view.size == (30, 30)
    np.testing.assert_array_equal(scene_buf[5, 5], [1, 2, 3, 255])
    np.testing.assert_array_equal(scene_buf[30, 30], [0, 255, 0, 255])
    np.testing.assert_array_equal(patch_view[10, 10], [0, 255, 0, 255])


def test_render_patch_accepts_patch_sized_dst_and_clear_false():
    """Ensure render_patch accepts a patch-sized dst and preserves pixels when clear=False."""
    canvas = Canvas.from_size(100, 100, bg_color=(0, 0, 0, 255))
    overlay = make_layer(20, 20, color=(0, 0, 255, 255))
    overlay.x = 30.0
    overlay.y = 30.0
    renderer = CanvasRender()

    dirty = Region.from_rect(20, 20, 40, 40)
    patch_dst = Image.new((40, 40), ImageFormat.RGBA, color=(200, 100, 50, 255))
    out = renderer.render_patch([overlay], canvas, dirty, dst=patch_dst, clear=False)

    assert out is patch_dst
    np.testing.assert_array_equal(patch_dst[0, 0], [200, 100, 50, 255])
    np.testing.assert_array_equal(patch_dst[15, 15], [0, 0, 255, 255])


def test_render_scene_and_patch_reject_mismatched_dst_size():
    """Ensure render_scene and render_patch raise ValueError when dst dimensions do not match."""
    canvas = Canvas.from_size(80, 60)
    layer = make_layer(40, 40, color=(255, 0, 0, 255))
    renderer = CanvasRender()
    wrong_dst = Image.new((50, 50), ImageFormat.RGBA)

    with pytest.raises(ValueError, match="Expected dst size"):
        renderer.render_scene([layer], canvas, dst=wrong_dst)

    with pytest.raises(ValueError, match="Expected dst size"):
        renderer.render_patch([layer], canvas, Region.from_rect(0, 0, 30, 30), dst=wrong_dst)


def test_document_render_and_preview_forward_dst_and_clear():
    """Ensure Document.render and Document.preview forward dst and clear to renderers."""
    doc = anicrop.Document("DstDoc", 60, 40, bg_color=(0, 0, 0, 0))
    layer = make_layer(20, 20, color=(255, 0, 0, 255))
    layer.name = "Red"
    doc.add(layer)

    canvas_dst = Image.new((60, 40), ImageFormat.RGBA, color=(10, 20, 30, 255))
    out_canvas = doc.render(dst=canvas_dst, clear=False)
    assert out_canvas is canvas_dst
    np.testing.assert_array_equal(canvas_dst[5, 5], [255, 0, 0, 255])
    np.testing.assert_array_equal(canvas_dst[35, 55], [10, 20, 30, 255])

    vp = Viewport((60, 40), canvas=doc.canvas)
    vp_dst = Image.new((60, 40), ImageFormat.RGBA, color=(40, 50, 60, 255))
    out_vp = doc.preview(vp, dst=vp_dst, clear=False)
    assert out_vp is vp_dst
    np.testing.assert_array_equal(vp_dst[5, 5], [255, 0, 0, 255])
    np.testing.assert_array_equal(vp_dst[35, 55], [40, 50, 60, 255])


@pytest.mark.parametrize(
    "canvas_size, pos, scale, angle",
    [
        pytest.param((800, 600), (799.7, 100.0), (1.0, 1.0), 15.0, id="right_edge_subpixel"),
        pytest.param((800, 600), (100.0, 599.7), (1.0, 1.0), 15.0, id="bottom_edge_subpixel"),
        pytest.param((800, 600), (799.5, 100.0), (1.0, 1.0), 0.0, id="half_pixel_edge_even"),
        pytest.param((801, 600), (799.5, 100.0), (1.0, 1.0), 0.0, id="half_pixel_edge_odd"),
        pytest.param((200, 200), (100.2, 100.2), (0.01, 0.01), 15.0, id="interior_subpixel_scaled"),
    ],
)
def test_render_scene_handles_subpixel_layer_at_edge_and_interior(
    canvas_size: tuple[int, int],
    pos: tuple[float, float],
    scale: tuple[float, float],
    angle: float,
):
    """Ensure subpixel edge slivers and subpixel interior layers render without allocation errors."""
    canvas = Canvas.from_size(*canvas_size, bg_color=(10, 20, 30, 255))
    layer = make_layer(30, 30, color=(255, 0, 0, 255))
    layer.transform.scale(*scale).rotate(angle).translate(*pos)

    out = CanvasRender().render_scene([layer], canvas, interp=InterpMode.LINEAR)

    assert out.size == canvas_size


def test_viewport_render_handles_zoom_edge_subpixel_sliver():
    """Ensure ViewportRender culls and renders cleanly when a scaled layer leaves a 0.3px sliver at the viewport border."""
    canvas = Canvas.from_size(800, 600, bg_color=(0, 0, 0, 255))
    layer = make_layer(60, 60, color=(255, 128, 0, 255))
    layer.transform.scale(1.2, 1.2)
    layer.region = Region.from_rect(799.7, 100.0, 60.0, 60.0)
    layer.transform.translate(799.7 - layer.global_region.x.start, 0.0)

    vp = Viewport((800, 600), canvas=canvas)
    frame = ViewportFrame(layer, vp)
    out = ViewportRender().render_scene([layer], vp, interp=InterpMode.LINEAR)

    assert frame.dst_region is None
    assert out.size == (800, 600)


def test_render_patch_subpixel_edge_culling_and_interior_allocation():
    """Ensure render_patch culls subpixel slivers outside the discrete edge and allocates 1px patches in the interior."""
    canvas = Canvas.from_size(100, 100, bg_color=(0, 0, 0, 255))
    layer = make_layer(100, 100, color=(200, 50, 50, 255))
    renderer = CanvasRender()
    full_dst = Image.new((100, 100), ImageFormat.RGBA, color=(0, 0, 0, 255))

    culled = renderer.render_patch(
        [layer], canvas, Region.from_rect(99.7, 10.0, 5.0, 20.0), dst=full_dst
    )
    interior = renderer.render_patch(
        [layer], canvas, Region.from_rect(20.2, 20.0, 0.3, 10.0)
    )

    assert culled is None
    assert interior is not None
    assert interior.size == (1, 10)


def test_viewport_canvas_screen_region_matches_projected_corners():
    """Ensure Viewport.canvas_screen_region matches canvas_to_screen of the canvas corners."""
    canvas = Canvas.from_size(400, 200)
    vp = Viewport((800, 600), canvas=canvas)
    vp.zoom = 0.5
    vp.layout.pin((200, 100))

    screen_reg = vp.canvas_screen_region
    tl = vp.canvas_to_screen(canvas.region.top_left)
    br = vp.canvas_to_screen(canvas.region.bottom_right)

    assert screen_reg == Region.from_rect(tl.x, tl.y, br.x - tl.x, br.y - tl.y)


def test_viewport_render_canvas_clips_scene_to_canvas_and_returns_viewport_size():
    """Ensure render_canvas clips overflowing layers to canvas bounds and returns a Viewport-sized Image."""
    canvas = Canvas.from_size(100, 100)
    vp = Viewport((200, 200), canvas=canvas, bg_color=(40, 40, 40, 255))
    vp.layout.pin((50, 50))

    # Layer shifted +50px right overflows Canvas right edge (canvas sits at x=50..150 on screen)
    layer = make_layer(100, 100, color=(255, 0, 0, 255))
    layer.transform.translate(50, 0)

    out = ViewportRender().render_canvas([layer], vp, interp=InterpMode.NEAREST)

    assert out is not None
    assert out.size == (200, 200)
    # Left half of Canvas uncovered -> viewport bg_color
    np.testing.assert_array_equal(out[100, 60], [40, 40, 40, 255])
    # Right half of Canvas covered by layer -> red
    np.testing.assert_array_equal(out[100, 125], [255, 0, 0, 255])
    # Outside right edge of Canvas (x=165) -> clipped cleanly to viewport bg_color
    np.testing.assert_array_equal(out[100, 165], [40, 40, 40, 255])


def test_viewport_render_canvas_preserves_backdrop_with_dst_clear_false_and_dirty_rect():
    """Ensure render_canvas respects clear=False on a pre-filled dst buffer and clips dirty_rect updates."""
    canvas = Canvas.from_size(100, 100)
    vp = Viewport((200, 200), canvas=canvas, bg_color=(40, 40, 40, 255))
    vp.layout.pin((50, 50))

    layer = make_layer(100, 100, color=(0, 200, 0, 255))
    layer.transform.translate(50, 0)

    # Pre-filled Stage 1 buffer: gray outside canvas, checkerboard stand-in (220) inside canvas (50..150)
    scene_buf = Image.new((200, 200), ImageFormat.RGBA, color=(40, 40, 40, 255))
    scene_buf.view(vp.canvas_screen_region).fill((220, 220, 220, 255))

    renderer = ViewportRender()
    out = renderer.render_canvas(
        [layer], vp, interp=InterpMode.NEAREST, dst=scene_buf, clear=False
    )

    assert out is scene_buf
    # Left half of Canvas keeps Stage 1 backdrop (220)
    np.testing.assert_array_equal(scene_buf[100, 70], [220, 220, 220, 255])
    # Right half of Canvas has green layer
    np.testing.assert_array_equal(scene_buf[100, 125], [0, 200, 0, 255])
    # Pasteboard outside Canvas stays gray (40)
    np.testing.assert_array_equal(scene_buf[100, 170], [40, 40, 40, 255])

    # Dirty rect straddling the right Canvas border (130..180)
    dirty_buf = Image.new((200, 200), ImageFormat.RGBA, color=(40, 40, 40, 255))
    dirty_buf.view(vp.canvas_screen_region).fill((220, 220, 220, 255))
    patch_out = renderer.render_canvas(
        [layer],
        vp,
        view_region=Region.from_rect(130, 80, 50, 40),
        interp=InterpMode.NEAREST,
        dst=dirty_buf,
        clear=False,
    )

    assert patch_out is not None
    assert patch_out.size == (50, 40)
    # Inside canvas within dirty_rect -> green
    np.testing.assert_array_equal(dirty_buf[100, 140], [0, 200, 0, 255])
    # Outside canvas within dirty_rect -> stays gray (not overwritten by overflowing layer)
    np.testing.assert_array_equal(dirty_buf[100, 165], [40, 40, 40, 255])
    # Inside canvas outside dirty_rect -> untouched backdrop
    np.testing.assert_array_equal(dirty_buf[60, 125], [220, 220, 220, 255])


def test_viewport_render_canvas_handles_dirty_rect_outside_canvas_and_offscreen():
    """Ensure render_canvas clears outside-canvas dirty_rects without error and returns None when offscreen."""
    canvas = Canvas.from_size(100, 100)
    vp = Viewport((200, 200), canvas=canvas, bg_color=(30, 30, 30, 255))
    vp.layout.pin((50, 50))
    layer = make_layer(100, 100, color=(255, 0, 0, 255))

    renderer = ViewportRender()
    # Dirty rect completely inside gray pasteboard (x=0..30, canvas is at 50..150)
    pasteboard_patch = renderer.render_canvas(
        [layer], vp, view_region=Region.from_rect(0, 0, 30, 30), interp=InterpMode.NEAREST
    )
    offscreen_patch = renderer.render_canvas(
        [layer], vp, view_region=Region.from_rect(250, 250, 20, 20)
    )

    assert pasteboard_patch is not None
    assert pasteboard_patch.size == (30, 30)
    np.testing.assert_array_equal(pasteboard_patch[10, 10], [30, 30, 30, 255])
    assert offscreen_patch is None


@pytest.mark.parametrize(
    ("view_region", "bounds", "expected"),
    [
        pytest.param(
            Region.from_rect(10, 20, 30, 40),
            Region.from_rect(0, 0, 100, 100),
            Region.from_rect(10, 20, 30, 40),
            id="inside",
        ),
        pytest.param(
            Region.from_rect(80, 70, 50, 50),
            Region.from_rect(0, 0, 100, 100),
            Region.from_rect(80, 70, 20, 30),
            id="partial_overlap",
        ),
        pytest.param(
            Region.from_rect(120, 120, 20, 20),
            Region.from_rect(0, 0, 100, 100),
            None,
            id="disjoint",
        ),
        pytest.param(
            Region.from_rect(99.7, 10.0, 0.3, 20.0),
            Region.from_rect(0, 0, 100, 100),
            None,
            id="subpixel_beyond_edge",
        ),
    ],
)
def test_clip_region_clips_to_discrete_bounds_grid(
    view_region: Region, bounds: Region, expected: Region | None
):
    """Clip candidate regions against the discrete bounds grid or return None."""
    result = clip_region(view_region, bounds)
    assert result == expected


def test_render_roi_matches_render_patch_and_accepts_both_dst_sizes():
    """Render a prevalidated roi into full-surface, patch-sized, or new buffers."""
    canvas = Canvas.from_size(100, 80, bg_color=(10, 10, 10, 255))
    layer = make_layer(50, 40, color=(200, 50, 20, 255))
    layer.region = Region.from_rect(25, 20, 50, 40)
    renderer = CanvasRender()

    roi = clip_region(Region.from_rect(40, 30, 90, 80), canvas.region)
    assert roi == Region.from_rect(40, 30, 60, 50)

    expected = renderer.render_patch(
        [layer], canvas, Region.from_rect(40, 30, 90, 80), interp=InterpMode.NEAREST
    )
    standalone = renderer.render_roi(
        [layer], canvas, roi, interp=InterpMode.NEAREST
    )
    patch_dst = Image.new((60, 50), ImageFormat.RGBA, color=(0, 0, 0, 0))
    renderer.render_roi(
        [layer],
        canvas,
        roi,
        interp=InterpMode.NEAREST,
        dst=patch_dst,
    )
    surface_dst = Image.new((100, 80), ImageFormat.RGBA, color=(0, 0, 0, 255))
    view_out = renderer.render_roi(
        [layer],
        canvas,
        roi,
        interp=InterpMode.NEAREST,
        dst=surface_dst,
    )

    assert expected is not None
    np.testing.assert_array_equal(standalone[...], expected[...])
    np.testing.assert_array_equal(patch_dst[...], expected[...])
    assert view_out.size == (60, 50)
    np.testing.assert_array_equal(surface_dst[roi], expected[...])


def test_render_roi_passes_region_to_cache_wrap(mocker):
    """Forward the prevalidated roi directly to cache.wrap."""
    stack = LayerStack()
    stack.append(make_layer(w=40, h=40))
    canvas = Canvas.from_size(50, 50)
    renderer = CanvasRender()
    roi = Region.from_rect(10, 10, 20, 20)

    mock_cache = mocker.MagicMock()
    mock_cache.wrap.return_value = stack
    renderer.render_roi(stack, canvas, roi, cache=mock_cache)

    mock_cache.wrap.assert_called_once_with(
        stack,
        roi,
        surface=canvas,
        interp=InterpMode.LANCZOS,
        clip_canvas=False,
    )
