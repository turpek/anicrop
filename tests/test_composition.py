from __future__ import annotations

from functools import reduce
from operator import or_

import numpy as np
import pytest

from anicrop.canvas import Canvas
from anicrop.composition import (
    LayerComposition,
    clone_group,
    clone_layer,
    clone_node,
    flatten,
    merge,
)
from anicrop.container import GroupLayer
from anicrop.document import Document
from anicrop.effect import BoundEffect
from anicrop.enums import BlendMode, ImageFormat
from anicrop.filter import BlurFilter
from anicrop.image import Image
from anicrop.layer import Layer
from anicrop.mask import Mask
from anicrop.render import CanvasRender
from anicrop.spatial import Region


def make_layer(
    color: tuple[int, ...], size: tuple[int, int] = (100, 100), name: str = "Layer"
) -> Layer:
    """Cria uma camada de teste com cor solida e tamanho especificado."""
    img = Image.new(size, ImageFormat.RGBA, color=color)
    return Layer(img, name=name)


def test_clone_layer_basic_properties_and_id_uniqueness():
    """Valida clonagem de atributos basicos e unicidade do Id da camada."""
    layer = make_layer((255, 0, 0, 255), (80, 60), name="Original")
    layer.opacity = 0.65
    layer.blend_mode = BlendMode.MULTIPLY
    layer.visible = False

    cloned = clone_layer(layer)

    assert cloned is not layer
    assert cloned.name == "Original"
    assert cloned.opacity == 0.65
    assert cloned.blend_mode == BlendMode.MULTIPLY
    assert cloned.visible is False
    assert cloned.region == layer.region
    assert cloned.format == layer.format
    assert cloned._id != layer._id
    assert len(cloned.edits) == len(layer.edits)
    assert cloned.edits[0].image is layer.edits[0].image


def test_clone_layer_transform_mutation_isolation():
    """Valida que mutacoes nas transformacoes do clone nao afetam a camada original."""
    layer = make_layer((0, 255, 0, 255), (100, 100), name="TransformLayer")
    layer.transform.rotate(30).translate(25, 40)
    orig_matrix = layer.matrix.copy()

    cloned = clone_layer(layer)
    assert np.allclose(cloned.matrix, orig_matrix)

    cloned.transform.rotate(45).translate(100, 200)

    assert np.allclose(layer.matrix, orig_matrix)
    assert not np.allclose(cloned.matrix, orig_matrix)


def test_clone_layer_mask_mutation_isolation():
    """Valida que mutacoes in-place no buffer da mascara do clone nao afetam a mascara original."""
    layer = make_layer((0, 0, 255, 255), (50, 50), name="MaskLayer")
    mask_data = np.full((50, 50), 255, dtype=np.uint8)
    mask_img = Image(mask_data, ImageFormat.GRAY)
    layer.set_mask(mask_img, Region.from_size(50, 50), invert=True, name="OriginalMask")

    cloned = clone_layer(layer)

    assert cloned.mask is not None
    assert cloned.mask.invert is True
    assert cloned.mask.name == "OriginalMask"
    assert cloned.mask.image is not layer.mask.image

    cloned.mask[0:10, 0:10] = 0

    assert np.all(layer.mask[0:10, 0:10] == 255)
    assert np.all(cloned.mask[0:10, 0:10] == 0)


def test_clone_layer_edits_collection_isolation():
    """Valida que adicionar ou remover edits no clone nao afeta a camada original."""
    layer = make_layer((255, 255, 0, 255), (100, 100), name="EditsLayer")
    cloned = clone_layer(layer)

    patch_img = Image.new((30, 30), ImageFormat.RGBA, color=(255, 0, 255, 255))
    cloned.add_edit(patch_img, Region.from_rect(10, 10, 30, 30))

    assert len(layer.edits) == 1
    assert len(cloned.edits) == 2


def test_clone_layer_effects_preservation():
    """Valida que BoundEffect e filtros sao clonados com novas matrizes e mascaras."""
    layer = make_layer((200, 100, 50, 255), (80, 80), name="EffectLayer")
    flt = BlurFilter(5.0)
    layer.effects.add(BoundEffect.from_layer(layer, flt))

    cloned = clone_layer(layer)

    assert len(cloned.effects) == 1
    assert isinstance(cloned.effects[0], BoundEffect)
    assert cloned.effects[0] is not layer.effects[0]
    assert np.allclose(cloned.effects[0].matrix, layer.effects[0].matrix)


def test_clone_layer_layout_frame_preservation():
    """Valida que enquadramentos de layout ativos (FitGeometry) sao preservados no clone."""
    layer = make_layer((100, 100, 100, 255), (50, 50), name="LayoutLayer")
    layer.layout.fit(Region.from_rect(0, 0, 150, 150))

    cloned = clone_layer(layer)

    assert cloned.global_region == Region.from_rect(0, 0, 150, 150)
    assert cloned.base.region == Region.from_size(50, 50)


def test_clone_layer_rendering_equivalence():
    """Valida que a renderizacao da camada clonada produz resultado identico a original."""
    layer = make_layer((128, 64, 32, 255), (60, 60), name="RenderLayer")
    layer.transform.rotate(15).translate(10, 10)

    cloned = clone_layer(layer)

    render = CanvasRender()
    rendered_orig = render.render_layer(layer)
    rendered_clone = render.render_layer(cloned)

    assert rendered_orig is not None
    assert rendered_clone is not None
    assert np.array_equal(rendered_orig[...], rendered_clone[...])


def test_clone_group_with_nested_hierarchy():
    """Valida clonagem profunda de GroupLayer com sub-grupos e camadas filhas."""
    group = GroupLayer(name="RootGroup")
    group.transform.translate(50, 50)

    l1 = make_layer((255, 0, 0, 255), (40, 40), name="Child1")
    l1.transform.rotate(45)
    group.append(l1)

    sub_group = GroupLayer(name="SubGroup")
    l2 = make_layer((0, 255, 0, 255), (30, 30), name="Child2")
    sub_group.append(l2)
    group.append(sub_group)

    cloned_group = clone_group(group)

    assert cloned_group is not group
    assert cloned_group.name == "RootGroup"
    assert len(cloned_group) == 2
    assert cloned_group[0] is not l1
    assert cloned_group[0].name == "Child1"
    assert np.allclose(cloned_group[0].matrix, l1.matrix)

    assert cloned_group[1] is not sub_group
    assert cloned_group[1][0] is not l2
    assert cloned_group[1][0].name == "Child2"


def test_clone_node_polymorphic_dispatch():
    """Valida clonagem polimorfica via clone_node."""
    layer = make_layer((255, 0, 0, 255), (20, 20))
    group = GroupLayer()

    assert isinstance(clone_node(layer), Layer)
    assert isinstance(clone_node(group), GroupLayer)

    with pytest.raises(TypeError):
        clone_node(object())  # type: ignore[arg-type]


def test_merge_layers_creates_isolated_group():
    """Valida que merge cria um GroupLayer independente com cópias das camadas."""
    l1 = make_layer((255, 0, 0, 255), (50, 50), name="L1")
    l1.transform.translate(10, 10)

    l2 = make_layer((0, 255, 0, 255), (60, 60), name="L2")
    l2.transform.translate(100, 80)

    group = merge([l1, l2], name="MergedComposition")

    assert isinstance(group, GroupLayer)
    assert group.name == "MergedComposition"
    assert len(group) == 2
    assert group[0] is not l1
    assert group[1] is not l2

    expected_union = reduce(or_, (l1.global_region, l2.global_region))
    assert group.global_region == expected_union

    group[0].transform.translate(500, 500)
    assert not np.allclose(group[0].matrix, l1.matrix)


def test_merge_facade_layer_composition_and_empty_validation():
    """Valida chamada atraves da classe LayerComposition e validacao de lista vazia."""
    l1 = make_layer((255, 0, 0, 255), (50, 50), name="L1")

    res = LayerComposition.merge([l1], name="FacadeGroup")
    assert isinstance(res, GroupLayer)
    assert res.name == "FacadeGroup"

    cloned_node = LayerComposition.clone(l1)
    assert isinstance(cloned_node, Layer)
    assert cloned_node is not l1

    with pytest.raises(ValueError):
        merge([], name="Empty")


def test_flatten_layers_renders_single_rasterized_layer():
    """Valida que flatten renderiza as camadas e retorna um unico Layer com a imagem final e regiao delimitadora."""
    l1 = make_layer((255, 0, 0, 255), (60, 60), name="BottomRed")
    l1.transform.translate(10, 10)

    l2 = make_layer((0, 255, 0, 128), (40, 40), name="TopGreenAlpha")
    l2.transform.rotate(45).translate(30, 30)

    flat = LayerComposition.flatten([l1, l2], name="RasterizedResult")

    assert isinstance(flat, Layer)
    assert flat.name == "RasterizedResult"
    assert len(flat.edits) == 1

    expected_roi = reduce(or_, (l1.global_region, l2.global_region))
    assert flat.global_region == expected_roi

    # Compara a renderizacao direta do container com a renderizacao do layer achatado
    renderer = CanvasRender()
    expected_image = renderer.render_container([l1, l2])
    rendered_flat = renderer.render_layer(flat)

    assert expected_image is not None
    assert rendered_flat is not None
    assert np.array_equal(rendered_flat[...], expected_image[...])


def test_flatten_with_filters_and_masks_bakes_effects():
    """Valida que flatten processa e incorpora filtros e mascaras diretamente no buffer do Layer final."""
    l1 = make_layer((200, 50, 50, 255), (50, 50), name="Blurred")
    l1.effects.add(BoundEffect.from_layer(l1, BlurFilter(2.0)))

    l2 = make_layer((0, 0, 255, 255), (50, 50), name="Masked")
    mask_data = np.full((50, 50), 128, dtype=np.uint8)
    l2.set_mask(Image(mask_data, ImageFormat.GRAY), Region.from_size(50, 50))

    flat = LayerComposition.flatten([l1, l2], name="BakedEffects")

    assert isinstance(flat, Layer)
    assert len(flat.effects) == 0  # Os efeitos ja foram assados no buffer
    assert flat.mask is None  # A mascara ja foi assada no buffer


def test_flatten_empty_and_non_renderable_validations():
    """Valida lancamento de excecoes ao tentar executar flatten em listas vazias ou sem nos renderizaveis."""
    with pytest.raises(ValueError):
        LayerComposition.flatten([], name="Empty")

    l_invisible = make_layer((255, 0, 0, 255), (10, 10))
    l_invisible.visible = False
    with pytest.raises(ValueError):
        LayerComposition.flatten([l_invisible], name="Invisible")


def test_merge_default_name():
    """Valida se merge utiliza 'Group' como nome padrao quando nao especificado."""
    l1 = make_layer((255, 0, 0, 255), (50, 50))
    group = merge([l1])
    assert group.name == "Group"


def test_flatten_default_name():
    """Valida se flatten utiliza 'Layer' como nome padrao quando nao especificado."""
    l1 = make_layer((255, 0, 0, 255), (50, 50))
    flat = flatten([l1])
    assert flat.name == "Layer"


def test_doc_combine_merge_basic_and_order():
    """Valida merge descendente basico no Document e substituicao na posicao correta da stack."""
    doc = Document("TestDoc", 200, 200, history=False)
    l0 = make_layer((255, 0, 0, 255), name="L0")
    l1 = make_layer((0, 255, 0, 255), name="L1")
    l2 = make_layer((0, 0, 255, 255), name="L2")
    l3 = make_layer((255, 255, 0, 255), name="L3")
    for l in (l0, l1, l2, l3):
        doc.add(l)

    group = doc.combine.merge("L3", name="MergedGroup", count=1)

    assert isinstance(group, GroupLayer)
    assert group.name == "MergedGroup"
    assert len(doc.stack) == 3
    assert [child.name for child in doc.stack] == ["L0", "L1", "MergedGroup"]
    assert len(group) == 2
    assert [child.name for child in group] == ["L2", "L3"]


def test_doc_combine_merge_skips_invisible_layers():
    """Valida que o merge descendente pula camadas com visible=False."""
    doc = Document("TestDoc", 200, 200, history=False)
    l0 = make_layer((255, 0, 0, 255), name="L0")
    l1 = make_layer((0, 255, 0, 255), name="L1")
    l2 = make_layer((0, 0, 255, 255), name="L2")
    l3 = make_layer((255, 255, 0, 255), name="L3")
    l2.visible = False
    for l in (l0, l1, l2, l3):
        doc.add(l)

    group = doc.combine.merge(l3, name="MergedGroup", count=1)

    assert [child.name for child in group] == ["L1", "L3"]
    assert [child.name for child in doc.stack] == ["L0", "MergedGroup", "L2"]


def test_doc_combine_merge_count_exceeds_available_consumes_all():
    """Valida que count maior que o disponivel consome todas as camadas visiveis abaixo."""
    doc = Document("TestDoc", 200, 200, history=False)
    l0 = make_layer((255, 0, 0, 255), name="L0")
    l1 = make_layer((0, 255, 0, 255), name="L1")
    l2 = make_layer((0, 0, 255, 255), name="L2")
    for l in (l0, l1, l2):
        doc.add(l)

    group = doc.combine.merge("L2", name="MergedAll", count=10)

    assert len(doc.stack) == 1
    assert doc.stack[0] is group
    assert [child.name for child in group] == ["L0", "L1", "L2"]


def test_doc_combine_merge_nested_inside_group():
    """Valida merge descendente aplicado sobre camadas filhas dentro de um GroupLayer."""
    doc = Document("TestDoc", 200, 200, history=False)
    parent_group = doc.add_group(name="ParentGroup")

    sub0 = make_layer((255, 0, 0, 255), name="Sub0")
    sub1 = make_layer((0, 255, 0, 255), name="Sub1")
    sub2 = make_layer((0, 0, 255, 255), name="Sub2")
    for sub in (sub0, sub1, sub2):
        parent_group.append(sub)

    res = doc.combine.merge("Sub2", name="InnerGroup", count=1)

    assert len(parent_group) == 2
    assert [child.name for child in parent_group] == ["Sub0", "InnerGroup"]
    assert [child.name for child in res] == ["Sub1", "Sub2"]


def test_doc_combine_merge_remove_source_false():
    """Valida que remove_source=False gera o grupo sem alterar a pilha original."""
    doc = Document("TestDoc", 200, 200, history=False)
    l0 = make_layer((255, 0, 0, 255), name="L0")
    l1 = make_layer((0, 255, 0, 255), name="L1")
    l2 = make_layer((0, 0, 255, 255), name="L2")
    for l in (l0, l1, l2):
        doc.add(l)

    group = doc.combine.merge("L2", name="UnattachedGroup", count=1, remove_source=False)

    assert len(doc.stack) == 3
    assert [child.name for child in doc.stack] == ["L0", "L1", "L2"]
    assert len(group) == 2
    assert [child.name for child in group] == ["L1", "L2"]


def test_doc_combine_name_validation_and_reuse():
    """Valida que e permitido reutilizar nomes das camadas sendo removidas e bloqueia colisoes externas."""
    doc = Document("TestDoc", 200, 200, history=False)
    l0 = make_layer((255, 0, 0, 255), name="L0")
    l1 = make_layer((0, 255, 0, 255), name="L1")
    l2 = make_layer((0, 0, 255, 255), name="L2")
    l3 = make_layer((255, 255, 0, 255), name="L3")
    for l in (l0, l1, l2, l3):
        doc.add(l)

    # Reutilizar nome de camada que sera removida (L3) deve funcionar
    group = doc.combine.merge("L3", name="L3", count=1, remove_source=True)
    assert group.name == "L3"

    # Colidir com camada existente nao envolvida (L0) deve lancar ValueError
    with pytest.raises(ValueError):
        doc.combine.merge("L3", name="L0", count=1, remove_source=True)


def test_doc_combine_flatten_inherits_target_format():
    """Valida que flatten herda o ImageFormat da camada alvo do topo."""
    doc = Document("TestDoc", 200, 200, history=False)
    l0 = Layer(Image.new((100, 100), ImageFormat.RGBA), name="L0")
    l1 = Layer(Image.new((100, 100), ImageFormat.RGB), name="L1")
    doc.add(l0)
    doc.add(l1)

    flat = doc.combine.flatten("L1", name="FlatRGB", count=1)

    assert isinstance(flat, Layer)
    assert flat.format == ImageFormat.RGB
    assert len(doc.stack) == 1
    assert doc.stack[0].name == "FlatRGB"


def test_doc_combine_errors_on_invalid_count_and_bottom_layer():
    """Valida lancamento de excecoes em contagem invalida ou sem camadas abaixo."""
    doc = Document("TestDoc", 200, 200, history=False)
    l0 = make_layer((255, 0, 0, 255), name="L0")
    doc.add(l0)

    with pytest.raises(ValueError):
        doc.combine.merge("L0", name="G", count=0)

    with pytest.raises(ValueError):
        doc.combine.merge("L0", name="G", count=1)


def test_doc_combine_bake_group_in_place():
    """Valida bake de GroupLayer substituindo o grupo por um Layer no mesmo indice."""
    doc = Document("TestDoc", 200, 200, history=False)
    l0 = make_layer((255, 0, 0, 255), name="L0")
    l3 = make_layer((0, 255, 0, 255), name="L3")
    doc.add(l0)

    group = doc.add_group(name="CharGroup")
    sub1 = make_layer((0, 0, 255, 255), name="Sub1")
    sub2 = make_layer((255, 255, 0, 255), name="Sub2")
    group.append(sub1)
    group.append(sub2)

    doc.add(l3)

    baked = doc.combine.bake("CharGroup")

    assert isinstance(baked, Layer)
    assert baked.name == "CharGroup"
    assert len(doc.stack) == 3
    assert [child.name for child in doc.stack] == ["L0", "CharGroup", "L3"]
    assert doc.stack[1] is baked


def test_doc_combine_bake_stack():
    """Valida bake da stack completa do documento em uma unica camada plana."""
    doc = Document("TestDoc", 200, 200, history=False)
    l0 = make_layer((255, 0, 0, 255), name="L0")
    l1 = make_layer((0, 255, 0, 255), name="L1")
    doc.add(l0)
    doc.add(l1)

    baked = doc.combine.bake_stack(name="FullScene")

    assert isinstance(baked, Layer)
    assert len(doc.stack) == 1
    assert doc.stack[0] is baked
    assert doc.stack[0].name == "FullScene"


def test_doc_combine_bake_invalid_target_errors():
    """Valida que bake lanca erro quando target nao e GroupLayer ou nao pertence a um container."""
    doc = Document("TestDoc", 200, 200, history=False)
    l0 = make_layer((255, 0, 0, 255), name="L0")
    doc.add(l0)

    with pytest.raises(TypeError):
        doc.combine.bake("L0")

    unattached_group = GroupLayer(name="Unattached")
    with pytest.raises(ValueError):
        doc.combine.bake(unattached_group)


def test_flatten_infers_format_from_top_layer_and_inherits_base_blend():
    """Valida inferencia automatica de formato do topo e heranca de blend_mode da base no flatten."""
    l0 = Layer(Image.new((100, 100), ImageFormat.RGBA), name="L0")
    l0.blend_mode = BlendMode.MULTIPLY
    l1 = Layer(Image.new((100, 100), ImageFormat.RGB), name="L1")
    l1.visible = True

    flat = flatten([l0, l1], name="Flat")

    assert flat.format == ImageFormat.RGB
    assert flat.blend_mode == BlendMode.MULTIPLY
    assert flat.visible is True


def test_doc_combine_flatten_inherits_base_blend_and_target_visibility():
    """Valida que Combine.flatten herda blend_mode da camada base e visibilidade do target."""
    doc = Document("TestDoc", 200, 200, history=False)
    l0 = make_layer((255, 0, 0, 255), name="L0")
    l0.blend_mode = BlendMode.SOLID_FILL
    l1 = make_layer((0, 255, 0, 255), name="L1")
    l1.visible = True
    doc.add(l0)
    doc.add(l1)

    flat = doc.combine.flatten("L1", name="FlatResult", count=1)

    assert flat.blend_mode == BlendMode.SOLID_FILL
    assert flat.visible is True


def test_doc_combine_bake_inherits_group_blend_opacity_and_visibility():
    """Valida que Combine.bake herda blend_mode, opacity e visibility do GroupLayer original."""
    doc = Document("TestDoc", 200, 200, history=False)
    group = doc.add_group(name="EffectGroup")
    group.blend_mode = BlendMode.MULTIPLY
    group.opacity = 0.75
    group.visible = True

    sub1 = make_layer((0, 0, 255, 255), name="Sub1")
    group.append(sub1)

    baked = doc.combine.bake("EffectGroup")

    assert baked.blend_mode == BlendMode.MULTIPLY
    assert baked.opacity == 0.75
    assert baked.visible is True


def test_flatten_repassa_cache_para_render_container(mocker):
    """Valida se flatten repassa o parametro cache para CanvasRender.render_container."""
    layer = make_layer((255, 0, 0, 255), (30, 30))
    mock_render_container = mocker.patch.object(
        CanvasRender, "render_container", return_value=Image.new((30, 30), ImageFormat.RGBA)
    )
    mock_cache = mocker.MagicMock()

    _ = flatten([layer], name="Flat", cache=mock_cache)

    mock_render_container.assert_called_once()
    assert mock_render_container.call_args.kwargs["cache"] is mock_cache


def test_layer_composition_flatten_repassa_cache(mocker):
    """Valida se LayerComposition.flatten repassa o parametro cache para flatten."""
    layer = make_layer((255, 0, 0, 255), (30, 30))
    mock_render_container = mocker.patch.object(
        CanvasRender, "render_container", return_value=Image.new((30, 30), ImageFormat.RGBA)
    )
    mock_cache = mocker.MagicMock()

    _ = LayerComposition.flatten([layer], name="Flat", cache=mock_cache)

    mock_render_container.assert_called_once()
    assert mock_render_container.call_args.kwargs["cache"] is mock_cache


def test_doc_combine_flatten_repassa_cache(mocker):
    """Valida se Combine.flatten repassa o parametro cache para flatten."""
    doc = Document("TestDoc", 100, 100, history=False)
    doc.add(make_layer((255, 0, 0, 255), (30, 30), name="L0"))
    doc.add(make_layer((0, 255, 0, 255), (30, 30), name="L1"))
    mock_render_container = mocker.patch.object(
        CanvasRender, "render_container", return_value=Image.new((30, 30), ImageFormat.RGBA)
    )
    mock_cache = mocker.MagicMock()

    _ = doc.combine.flatten("L1", name="FlatResult", count=1, cache=mock_cache)

    mock_render_container.assert_called_once()
    assert mock_render_container.call_args.kwargs["cache"] is mock_cache


def test_doc_combine_bake_repassa_cache(mocker):
    """Valida se Combine.bake repassa o parametro cache para CanvasRender.render_layer."""
    doc = Document("TestDoc", 100, 100, history=False)
    group = doc.add_group(name="Group")
    group.append(make_layer((255, 0, 0, 255), (30, 30), name="L0"))
    mock_render_layer = mocker.patch.object(
        CanvasRender, "render_layer", return_value=Image.new((30, 30), ImageFormat.RGBA)
    )
    mock_cache = mocker.MagicMock()

    _ = doc.combine.bake("Group", cache=mock_cache)

    mock_render_layer.assert_called_once()
    assert mock_render_layer.call_args.kwargs["cache"] is mock_cache


def test_doc_combine_bake_stack_repassa_cache(mocker):
    """Valida se Combine.bake_stack repassa o parametro cache para flatten."""
    doc = Document("TestDoc", 100, 100, history=False)
    doc.add(make_layer((255, 0, 0, 255), (30, 30), name="L0"))
    mock_render_container = mocker.patch.object(
        CanvasRender, "render_container", return_value=Image.new((30, 30), ImageFormat.RGBA)
    )
    mock_cache = mocker.MagicMock()

    _ = doc.combine.bake_stack(name="BakedStack", cache=mock_cache)

    mock_render_container.assert_called_once()
    assert mock_render_container.call_args.kwargs["cache"] is mock_cache


# ==============================================================================
# Regressão Item (5): clone_layer/clone_group e flatten(group)/bake(group)
# ==============================================================================


def test_clone_layer_bound_effect_mask_is_mask_and_renders():
    """Valida que BoundEffect.mask em clone_layer e uma Mask isolada e renderiza sem AttributeError."""
    layer = make_layer((200, 40, 40, 255), (60, 60), name="Source")
    mask_data = np.zeros((60, 60, 1), dtype=np.uint8)
    mask_data[:30, :] = 255
    mask = Mask(
        Image(mask_data, ImageFormat.GRAY),
        Region.from_size(60, 60),
        np.identity(3, dtype=np.float32),
        invert=False,
        name="BlurMask",
    )
    blur = BlurFilter(4.0)
    layer.effects.add(BoundEffect.from_layer(layer, blur, mask=mask))

    cloned = clone_layer(layer)
    cloned_effect = cloned.effects[0]

    assert isinstance(cloned_effect, BoundEffect)
    assert isinstance(cloned_effect.mask, Mask)
    assert cloned_effect.mask is not mask
    assert cloned_effect.mask.image is not mask.image
    assert cloned_effect.effect is not blur

    # Mutar o efeito interno no clone nao afeta o original
    assert isinstance(cloned_effect.effect, BlurFilter)
    cloned_effect.effect.radius_x = 12.0
    assert blur.radius_x == 4.0

    # Renderiza sem AttributeError
    cloned_effect.effect.radius_x = 4.0
    renderer = CanvasRender()
    orig_img = renderer.render_layer(layer)
    clone_img = renderer.render_layer(cloned)
    assert orig_img is not None
    assert clone_img is not None
    np.testing.assert_array_equal(clone_img[...], orig_img[...])


def test_clone_group_bound_effect_mask_and_inner_effect_isolation():
    """Valida que clone_group clona BoundEffect.mask como Mask e isola o Effect interno."""
    group = GroupLayer(name="EffectGroup")
    group.append(make_layer((40, 180, 80, 255), (60, 60), name="Child"))
    mask_data = np.full((60, 60, 1), 255, dtype=np.uint8)
    mask = Mask(
        Image(mask_data, ImageFormat.GRAY),
        Region.from_size(60, 60),
        np.identity(3, dtype=np.float32),
        name="GroupEffectMask",
    )
    blur = BlurFilter(3.0)
    group.effects.add(BoundEffect.from_layer(group, blur, mask=mask))

    cloned = clone_group(group)
    cloned_effect = cloned.effects[0]

    assert isinstance(cloned_effect, BoundEffect)
    assert isinstance(cloned_effect.mask, Mask)
    assert cloned_effect.mask is not mask
    assert cloned_effect.effect is not blur

    renderer = CanvasRender()
    rendered = renderer.render_scene([cloned], Canvas.from_size(60, 60))
    assert rendered is not None


def test_clone_layer_preserves_mask_matrix_after_transform():
    """Valida que clone_layer preserva a matrix original da mascara sem recalcular via set_mask."""
    layer = make_layer((255, 0, 0, 255), (50, 50), name="Shifted")
    mask_data = np.full((50, 50, 1), 255, dtype=np.uint8)
    layer.set_mask(Image(mask_data, ImageFormat.GRAY), Region.from_size(50, 50))
    # Transformacao posterior altera mat_global(layer), mas mask.matrix original deve permanecer ancorada
    layer.transform.translate(30, 20)

    cloned = clone_layer(layer)

    assert layer.mask is not None
    assert cloned.mask is not None
    np.testing.assert_array_equal(cloned.mask.matrix, layer.mask.matrix)
    np.testing.assert_array_equal(cloned.mask.local_matrix, layer.mask.local_matrix)


def test_flatten_group_preserves_effects_padding_and_matches_live_scene():
    """Valida que flatten(group) aplica group.effects expandindo ROI pelo padding sem cortar o halo."""
    group = GroupLayer(name="BlurredGroup")
    child = make_layer((220, 45, 45, 255), (60, 60), name="Red")
    group.append(child)
    group.transform.translate(50, 50)
    group.effects.add(BlurFilter(radius=6.0, affect_alpha=True))

    flat = flatten(group, name="FlatBlurred")

    assert flat.region.width > 60
    assert flat.region.height > 60
    assert len(flat.effects) == 0

    renderer = CanvasRender()
    canvas = Canvas.from_size(180, 180)
    live = renderer.render_scene([group], canvas)
    baked = renderer.render_scene([flat], canvas)
    np.testing.assert_array_equal(baked[...], live[...])


def test_flatten_group_preserves_mask_normal_and_inverted():
    """Valida que flatten(group) aplica group.mask tanto com invert=False quanto invert=True."""
    group_normal = GroupLayer(name="MaskedGroup")
    group_normal.append(make_layer((0, 120, 255, 255), (100, 100), name="Blue"))
    mask_data = np.full((40, 40, 1), 255, dtype=np.uint8)
    group_normal.set_mask(
        Image(mask_data, ImageFormat.GRAY),
        Region.from_rect(30, 30, 40, 40),
        invert=False,
    )

    flat_normal = flatten(group_normal, name="FlatMasked")
    assert flat_normal.region == Region.from_rect(30, 30, 40, 40)
    assert flat_normal.mask is None

    group_inv = GroupLayer(name="InvertedMaskedGroup")
    group_inv.append(make_layer((0, 120, 255, 255), (100, 100), name="BlueInv"))
    group_inv.set_mask(
        Image(mask_data.copy(), ImageFormat.GRAY),
        Region.from_rect(30, 30, 40, 40),
        invert=True,
    )

    flat_inv = flatten(group_inv, name="FlatInverted")
    assert flat_inv.region == Region.from_rect(0, 0, 100, 100)
    assert flat_inv.edits[0].image[50, 50, 3] == 0
    assert flat_inv.edits[0].image[10, 10, 3] == 255


def test_doc_combine_bake_group_preserves_effects_mask_and_no_double_opacity():
    """Valida que doc.combine.bake(group) preserva efeitos/mascara sem dobrar opacity."""
    doc = Document("BakeDoc", 180, 180, history=False)
    bg = make_layer((50, 170, 70, 255), (180, 180), name="Bg")
    doc.add(bg)

    group = doc.add_group(name="StyledGroup")
    child = make_layer((220, 45, 45, 255), (60, 60), name="Red")
    group.append(child)
    group.transform.translate(50, 50)
    group.opacity = 0.5
    group.effects.add(BlurFilter(radius=5.0, affect_alpha=True))

    live_before = doc.render()
    baked = doc.combine.bake("StyledGroup")
    baked_after = doc.render()

    assert baked.opacity == 0.5
    np.testing.assert_array_equal(baked_after[...], live_before[...])
