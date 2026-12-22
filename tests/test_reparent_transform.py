from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from anicrop.composition import clone_group
from anicrop.container import GroupLayer, LayerStack
from anicrop.document import Document
from anicrop.effect import BoundEffect
from anicrop.enums import ImageFormat
from anicrop.filter import BlurFilter
from anicrop.image import Image
from anicrop.layer import Layer
from anicrop.render import CanvasRender
from anicrop.shape import EditShape
from anicrop.shape_layer import ShapeLayer
from anicrop.spatial import Point, Region
from anicrop.text import EditText
from anicrop.text_layer import TextLayer
from anicrop.transform import ComposerRel, mat_rotation, mat_scale, mat_translation


def make_solid_image(
    size: tuple[int, int] = (40, 30),
    color: tuple[int, int, int, int] = (200, 80, 40, 255),
) -> Image:
    w, h = size
    return Image(np.full((h, w, 4), color, dtype=np.uint8), ImageFormat.RGBA)


def make_layer_node(name: str = "L") -> Layer:
    layer = Layer(make_solid_image((40, 30)), name=name)
    layer.region = Region.from_rect(15, 25, 40, 30)
    layer.transform.rotate(15)
    return layer


def make_text_node(name: str = "T") -> TextLayer:
    layer = TextLayer(
        EditText("Hi", font_size=20.0),
        region=Region.from_rect(15, 25, 60, 30),
        name=name,
    )
    layer.transform.rotate(15)
    return layer


def make_shape_node(name: str = "S") -> ShapeLayer:
    layer = ShapeLayer(
        EditShape.rect(40, 30, fill=(255, 0, 0, 255)),
        region=Region.from_rect(15, 25, 40, 30),
        name=name,
    )
    layer.transform.rotate(15)
    return layer


def make_group_node(name: str = "G") -> GroupLayer:
    sub = GroupLayer(name=name)
    child = Layer(make_solid_image((40, 30)), name=f"{name}_child")
    child.region = Region.from_rect(15, 25, 40, 30)
    sub.append(child)
    sub.transform.rotate(15)
    return sub


def region_center(region: Region) -> tuple[float, float]:
    return (
        float(region.x.start + region.x.length * 0.5),
        float(region.y.start + region.y.length * 0.5),
    )


NODE_FACTORIES = [
    pytest.param(make_layer_node, id="Layer"),
    pytest.param(make_text_node, id="TextLayer"),
    pytest.param(make_shape_node, id="ShapeLayer"),
    pytest.param(make_group_node, id="GroupLayer"),
]


def apply_group_translate(group: GroupLayer) -> None:
    group.transform.translate(120, -45)


def apply_group_rotate_scale_translate(group: GroupLayer) -> None:
    group.transform.scale(1.5, 0.75).rotate(35).translate(80, 60)


def apply_group_skew(group: GroupLayer) -> None:
    group.transform.skew(15.0, -10.0).translate(40, 30)


GROUP_TRANSFORMS = [
    pytest.param(apply_group_translate, id="translate"),
    pytest.param(apply_group_rotate_scale_translate, id="scale_rotate_translate"),
    pytest.param(apply_group_skew, id="skew_translate"),
]


@pytest.mark.parametrize("node_factory", NODE_FACTORIES)
@pytest.mark.parametrize("group_transform", GROUP_TRANSFORMS)
def test_remove_from_transformed_group_preserves_global_matrix(
    node_factory: Callable[[], Layer],
    group_transform: Callable[[GroupLayer], None],
):
    """Valida que remover qualquer BaseLayer de um grupo transformado preserva matriz e global_region."""
    group = GroupLayer(name="Parent")
    node = node_factory()
    group.append(node)
    group_transform(group)

    expected_matrix = node.matrix.copy()
    expected_region = node.global_region

    group.remove(node)

    np.testing.assert_allclose(node.matrix, expected_matrix, atol=1e-9)
    assert node.global_region == expected_region


@pytest.mark.parametrize("node_factory", NODE_FACTORIES)
@pytest.mark.parametrize("group_transform", GROUP_TRANSFORMS)
def test_remove_with_keep_global_false_restores_local_matrix(
    node_factory: Callable[[], Layer],
    group_transform: Callable[[GroupLayer], None],
):
    """Valida que keep_global=False em remove descarta a transformacao acumulada do grupo."""
    group = GroupLayer(name="Parent")
    node = node_factory()
    original_matrix = node.matrix.copy()
    group.append(node)
    group_transform(group)

    group.remove(node, keep_global=False)

    np.testing.assert_allclose(node.matrix, original_matrix, atol=1e-9)


@pytest.mark.parametrize("node_factory", NODE_FACTORIES)
@pytest.mark.parametrize("group_transform", GROUP_TRANSFORMS)
def test_append_into_transformed_group_preserves_global_matrix_and_clean_local_transform(
    node_factory: Callable[[], Layer],
    group_transform: Callable[[GroupLayer], None],
):
    """Valida que entrar em grupo ja transformado preserva posicao global sem sujar node.transform."""
    group = GroupLayer(name="AlreadyTransformed")
    anchor = Layer(make_solid_image((100, 100)), name="Anchor")
    group.append(anchor)
    group_transform(group)

    node = node_factory()
    expected_matrix = node.matrix.copy()
    expected_local_transform = node.transform.matrix.copy()
    expected_region = node.global_region

    group.append(node)

    np.testing.assert_allclose(node.matrix, expected_matrix, atol=1e-9)
    np.testing.assert_allclose(
        node.transform.matrix, expected_local_transform, atol=1e-12
    )
    assert node.global_region == expected_region


@pytest.mark.parametrize("node_factory", NODE_FACTORIES)
def test_append_and_immediate_remove_leaves_local_transform_untouched(
    node_factory: Callable[[], Layer],
):
    """Valida que entrar e sair de um grupo ja transformado sem move-lo mantem node.transform intacto."""
    group = GroupLayer(name="AlreadyTransformed")
    group.transform.rotate(45).translate(80, 50)

    node = node_factory()
    expected_local = node.transform.matrix.copy()
    expected_global = node.matrix.copy()

    group.append(node)
    group.remove(node)

    np.testing.assert_allclose(node.transform.matrix, expected_local, atol=1e-12)
    np.testing.assert_allclose(node.matrix, expected_global, atol=1e-9)


@pytest.mark.parametrize("node_factory", NODE_FACTORIES)
def test_append_with_keep_global_false_inherits_group_matrix(
    node_factory: Callable[[], Layer],
):
    """Valida que append com keep_global=False aplica diretamente a matriz do grupo ao filho."""
    group = GroupLayer(name="AlreadyTransformed")
    group.transform.translate(100, 50)
    node = node_factory()
    local_matrix = node.matrix.copy()

    group.append(node, keep_global=False)

    expected = group.matrix @ local_matrix
    np.testing.assert_allclose(node.matrix, expected, atol=1e-9)


@pytest.mark.parametrize("node_factory", NODE_FACTORIES)
def test_move_between_differently_transformed_groups_preserves_global_matrix(
    node_factory: Callable[[], Layer],
):
    """Valida que mover qualquer BaseLayer entre dois grupos transformados preserva a matriz global."""
    group_a = GroupLayer(name="GroupA")
    group_b = GroupLayer(name="GroupB")
    node = node_factory()
    group_a.append(node)
    group_a.transform.rotate(30).translate(100, 50)
    group_b.transform.scale(2.0, 1.5).rotate(-20).translate(-40, 90)

    expected_matrix = node.matrix.copy()
    expected_region = node.global_region

    group_b.insert(0, node)

    np.testing.assert_allclose(node.matrix, expected_matrix, atol=1e-9)
    assert node.global_region == expected_region


@pytest.mark.parametrize("node_factory", NODE_FACTORIES)
def test_move_from_group_to_layer_stack_preserves_global_matrix(
    node_factory: Callable[[], Layer],
):
    """Valida que mover um BaseLayer de um GroupLayer transformado para a LayerStack preserva posicao."""
    stack = LayerStack()
    group = GroupLayer(name="Group")
    node = node_factory()
    group.append(node)
    stack.append(group)
    group.transform.rotate(45).translate(90, 40)

    expected_matrix = node.matrix.copy()
    expected_region = node.global_region

    stack.append(node)

    assert node.parent is stack
    np.testing.assert_allclose(node.matrix, expected_matrix, atol=1e-9)
    assert node.global_region == expected_region


@pytest.mark.parametrize("node_factory", NODE_FACTORIES)
def test_layout_pin_and_align_inside_group_with_parent_inverse(
    node_factory: Callable[[], Layer],
):
    """Valida que layout.pin e layout.align funcionam corretamente com _parent_inverse nao identidade."""
    group = GroupLayer(name="RotatedGroup")
    group.transform.rotate(45).scale(1.5, 1.5).translate(60, 40)

    node = node_factory()
    group.append(node)

    node.layout.pin((200, 180), anchor_x=0.0, anchor_y=0.0)
    assert node.global_region.top_left == Point(200.0, 180.0)

    ref = Region.from_rect(0, 0, 500, 500)
    node.layout.align(ref, anchor_x=1.0, anchor_y=1.0)
    assert np.allclose(node.global_region.bottom_right, (500.0, 500.0), atol=1e-5)


def test_content_fit_inside_group_with_parent_inverse():
    """Valida que content.fit posiciona corretamente camada anexada a grupo ja rotacionado."""
    group = GroupLayer(name="RotatedGroup")
    group.transform.rotate(45).scale(2.0, 2.0).translate(50, 30)

    layer = Layer(make_solid_image((40, 40)), name="L")
    group.append(layer)

    target_box = Region.from_rect(120, 80, 100, 60)
    layer.content.fit(target_box)

    assert layer.global_region == target_box


def test_clone_group_preserves_parent_inverse_for_late_children():
    """Valida que clone_group preserva matriz global de filhos adicionados apos transformacao do grupo."""
    group = GroupLayer(name="Root")
    early = make_layer_node("Early")
    group.append(early)
    group.transform.rotate(35).translate(80, 40)

    late = make_layer_node("Late")
    group.append(late)

    cloned = clone_group(group)

    np.testing.assert_allclose(cloned[0].matrix, early.matrix, atol=1e-9)
    np.testing.assert_allclose(cloned[1].matrix, late.matrix, atol=1e-9)


def test_pop_and_clear_respect_keep_global_flag():
    """Valida que pop e clear propagam corretamente a flag keep_global."""
    group = GroupLayer(name="Group")
    l1 = make_layer_node("L1")
    l2 = make_layer_node("L2")
    l3 = make_layer_node("L3")
    orig_l3 = l3.matrix.copy()
    group.append(l1)
    group.append(l2)
    group.append(l3)
    group.transform.translate(70, 30)

    expected_l1 = l1.matrix.copy()
    expected_l2 = l2.matrix.copy()

    popped_raw = group.pop(2, keep_global=False)
    popped_keep = group.pop(1, keep_global=True)
    group.clear(keep_global=True)

    np.testing.assert_allclose(popped_raw.matrix, orig_l3, atol=1e-9)
    np.testing.assert_allclose(popped_keep.matrix, expected_l2, atol=1e-9)
    np.testing.assert_allclose(l1.matrix, expected_l1, atol=1e-9)


def test_fit_geometry_layer_and_fit_group_preserve_bounds_on_exit():
    """Valida que FitGeometry em Layer e FitGroupGeometry em subgrupo preservam moldura ao sair."""
    outer = GroupLayer(name="Outer")
    inner = GroupLayer(name="Inner")
    layer = make_layer_node("FittedLayer")
    inner.append(layer)
    outer.append(inner)
    outer.transform.rotate(25).translate(60, 40)

    layer.layout.fit(Region.from_rect(50, 50, 80, 60))
    inner.layout.fit(Region.from_rect(30, 30, 120, 100))

    expected_layer_frame = layer.frame_matrix.copy()
    expected_layer_content = layer.content_matrix.copy()
    expected_layer_region = layer.global_region
    expected_inner_region = inner.global_region

    outer.remove(inner)

    assert inner.global_region == expected_inner_region
    assert layer.global_region == expected_layer_region
    np.testing.assert_allclose(layer.frame_matrix, expected_layer_frame, atol=1e-9)
    np.testing.assert_allclose(layer.content_matrix, expected_layer_content, atol=1e-9)


def test_mask_and_bound_effect_render_identically_after_exiting_group():
    """Valida que mascara, BoundEffect e pixels renderizados permanecem identicos ao sair do grupo."""
    group = GroupLayer(name="Group")
    layer = Layer(make_solid_image((60, 40), (220, 40, 90, 255)), name="Painted")
    layer.region = Region.from_rect(20, 30, 60, 40)
    group.append(layer)
    group.transform.rotate(30).translate(50, 40)

    mask_data = np.zeros((40, 60), dtype=np.uint8)
    mask_data[5:35, 10:50] = 255
    layer.set_mask(Image(mask_data, ImageFormat.GRAY), Region.from_rect(20, 30, 60, 40))
    layer.effects.add(BoundEffect.from_layer(layer, BlurFilter(2.0)))

    renderer = CanvasRender()
    before = renderer.render_layer(layer)

    group.remove(layer)
    after = renderer.render_layer(layer)

    assert before is not None
    assert after is not None
    assert np.array_equal(before[...], after[...])


def test_subsequent_transforms_after_collapse_operate_around_visual_center():
    """Valida que rotacao e translacao apos colapso da matriz do grupo operam corretamente."""
    group = GroupLayer(name="Group")
    layer = Layer(make_solid_image((100, 100)), name="L")
    group.append(layer)
    group.transform.translate(200, 100).rotate(45)

    center_before = region_center(layer.global_region)
    group.remove(layer)

    layer.transform.rotate(90)
    assert np.allclose(region_center(layer.global_region), center_before, atol=1e-6)

    layer.transform.translate(30, -20)
    expected_center = (center_before[0] + 30.0, center_before[1] - 20.0)
    assert np.allclose(region_center(layer.global_region), expected_center, atol=1e-6)


def test_document_history_undo_redo_reparent_between_transformed_groups():
    """Valida Undo e Redo de reparent entre grupos transformados preservando matriz global."""
    doc = Document("ReparentHistory", 400, 400, history=True)
    group_a = doc.add_group("GroupA")
    group_b = doc.add_group("GroupB")
    group_a.append(make_layer_node("Hero"))
    layer = doc["Hero"]

    group_a.transform.rotate(30).translate(100, 50)
    group_b.transform.scale(1.5, 1.5).translate(200, 120)

    expected_global = layer.matrix.copy()
    local_in_a = layer.transform.matrix.copy()

    group_b.append(layer)
    np.testing.assert_allclose(layer.matrix, expected_global, atol=1e-9)
    assert layer.parent == group_b

    doc.history.undo()
    assert layer.parent == group_a
    np.testing.assert_allclose(layer.transform.matrix, local_in_a, atol=1e-9)
    np.testing.assert_allclose(layer.matrix, expected_global, atol=1e-9)

    doc.history.redo()
    assert layer.parent == group_b
    np.testing.assert_allclose(layer.matrix, expected_global, atol=1e-9)


def test_document_remove_forwards_keep_global():
    """Valida que Document.remove preserva transformacao por padrao e aceita keep_global=False."""
    doc = Document("DocRemove", 300, 300, history=True)
    group = doc.add_group("G")
    l_keep = make_layer_node("Keep")
    l_raw = make_layer_node("Raw")
    orig_raw = l_raw.matrix.copy()
    group.append(l_keep)
    group.append(l_raw)
    group.transform.translate(80, 60)

    expected_keep = l_keep.matrix.copy()

    doc.remove("Keep")
    doc.remove("Raw", keep_global=False)

    np.testing.assert_allclose(l_keep.matrix, expected_keep, atol=1e-9)
    np.testing.assert_allclose(l_raw.matrix, orig_raw, atol=1e-9)


def test_combine_merge_and_flatten_inside_transformed_group_preserve_world_position():
    """Valida que Combine.merge e Combine.flatten dentro de um grupo transformado mantem a posicao global."""
    doc = Document("DocCombine", 400, 400, history=True)
    group = doc.add_group("Parent")
    l1 = Layer(make_solid_image((40, 40), (255, 0, 0, 255)), name="L1")
    l2 = Layer(make_solid_image((40, 40), (0, 255, 0, 255)), name="L2")
    l2.region = Region.from_rect(20, 10, 40, 40)
    group.append(l1)
    group.append(l2)
    group.transform.translate(100, 80)

    expected_union = l1.global_region | l2.global_region

    merged = doc.combine.merge("L2", name="SubMerged")
    assert merged.global_region == expected_union

    doc.history.undo()
    flattened = doc.combine.flatten("L2", name="Flat")
    assert flattened.global_region == expected_union


def test_composer_pre_multiply_pure_translation_and_affine():
    """Valida que Composer.pre_multiply preserva _distortion em translacao pura e compoe afim exata."""
    comp = ComposerRel((100, 100))
    comp.rotate(30)
    dist_before = comp._distortion.copy()

    comp.pre_multiply(mat_translation(40, -20))
    np.testing.assert_allclose(comp._distortion, dist_before, atol=1e-12)
    np.testing.assert_allclose(
        comp.matrix, mat_translation(40, -20) @ dist_before, atol=1e-12
    )

    affine = mat_translation(10, 5) @ mat_rotation(15) @ mat_scale(2.0, 0.5)
    expected = affine @ comp.matrix
    comp.pre_multiply(affine)
    np.testing.assert_allclose(comp.matrix, expected, atol=1e-12)
