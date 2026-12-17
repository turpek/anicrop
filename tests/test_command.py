from __future__ import annotations

import numpy as np
import pytest

from anicrop.command import (
    AttrCommand,
    CollectionCommand,
    ContainerOrderCommand,
    FieldSnapshotCommand,
    GeometryCommand,
    GeometryControllerSnapshot,
    ReparentCommand,
    SliceCommand,
)
from anicrop.container import _NULL_CONTAINER, GroupLayer, LayerStack
from anicrop.enums import ImageFormat
from anicrop.geometry import GeometryController, LayerGeometry
from anicrop.history import GlobalHistory
from anicrop.image import Image
from anicrop.layer import Layer
from anicrop.mask import Mask
from anicrop.reactive import get_registry_for_history
from anicrop.spatial import Region
from anicrop.transform import Transform


def make_img(w: int = 10, h: int = 10) -> Image:
    return Image(np.zeros((h, w, 4), dtype=np.uint8), ImageFormat.RGBA)


def make_mask(w: int = 20, h: int = 20) -> Mask:
    img = Image(np.full((h, w, 1), 255, dtype=np.uint8), ImageFormat.GRAY)
    return Mask(img, Region.from_size(w, h), np.identity(3, dtype=np.float32))


# ============================================================================
# ReparentCommand
# ============================================================================


@pytest.mark.parametrize("cls", [GroupLayer, LayerStack])
def test_reparent_between_different_groups(cls):
    """Valida movimentacao de camada entre containers distintos com Undo e Redo."""
    history = GlobalHistory()
    reg = get_registry_for_history(history)
    group_a = reg.get_or_create(cls())
    group_b = reg.get_or_create(cls())
    layer = reg.get_or_create(Layer(make_img(), name="Layer 1"))

    group_a.append(layer)
    cmd = ReparentCommand("append", group_b, layer)
    group_b.append(layer)
    cmd.seal()

    assert layer in group_b
    assert layer not in group_a
    assert layer.parent is group_b

    cmd.undo()
    assert layer in group_a
    assert layer not in group_b
    assert layer.parent is group_a
    assert group_a[0] == layer

    cmd.execute()
    assert layer in group_b
    assert layer not in group_a
    assert layer.parent is group_b
    assert group_b[0] == layer


@pytest.mark.parametrize("cls", [GroupLayer, LayerStack])
def test_reparent_reorder_same_container(cls):
    """Valida reordenacao de filhos no mesmo container com Undo e Redo."""
    history = GlobalHistory()
    reg = get_registry_for_history(history)
    group = reg.get_or_create(cls())
    l1 = reg.get_or_create(Layer(make_img(), name="L1"))
    l2 = reg.get_or_create(Layer(make_img(), name="L2"))
    l3 = reg.get_or_create(Layer(make_img(), name="L3"))

    group.append(l1)
    group.append(l2)
    group.append(l3)

    cmd = ReparentCommand("move", group, l1)
    group.move(l1, 2)
    cmd.seal()

    assert list(group._target) == [l2, l3, l1]

    cmd.undo()
    assert list(group._target) == [l1, l2, l3]

    cmd.execute()
    assert list(group._target) == [l2, l3, l1]


@pytest.mark.parametrize("cls", [GroupLayer, LayerStack])
def test_reparent_remove_and_restore(cls):
    """Valida remocao e restauracao de filho em container com Undo e Redo."""
    history = GlobalHistory()
    reg = get_registry_for_history(history)
    group = reg.get_or_create(cls())
    layer = reg.get_or_create(Layer(make_img(), name="Layer 1"))
    group.append(layer)

    cmd = ReparentCommand("remove", group, layer)
    group.remove(layer)
    cmd.seal()

    assert layer not in group
    assert layer.parent is _NULL_CONTAINER

    cmd.undo()
    assert layer in group
    assert layer.parent is group

    cmd.execute()
    assert layer not in group
    assert layer.parent is _NULL_CONTAINER


def test_reparent_nested_group_in_group():
    """Valida movimentacao aninhada de GroupLayer entre grupos com Undo e Redo."""
    history = GlobalHistory()
    reg = get_registry_for_history(history)
    root_group = reg.get_or_create(GroupLayer(name="Root Group"))
    sub_group = reg.get_or_create(GroupLayer(name="Sub Group"))
    target_group = reg.get_or_create(GroupLayer(name="Target Group"))
    root_group.append(sub_group)

    cmd = ReparentCommand("append", target_group, sub_group)
    target_group.append(sub_group)
    cmd.seal()

    assert sub_group in target_group
    assert sub_group.parent is target_group

    cmd.undo()
    assert sub_group in root_group
    assert sub_group.parent is root_group

    cmd.execute()
    assert sub_group in target_group


def test_reparent_restores_parent_inverse_matrix():
    """Valida restauracao exata da matriz _parent_inverse ao desfazer e refazer reparent."""
    history = GlobalHistory()
    reg = get_registry_for_history(history)
    group_a = reg.get_or_create(GroupLayer(name="Grupo A"))
    group_b = reg.get_or_create(GroupLayer(name="Grupo B"))
    layer = reg.get_or_create(Layer(make_img(), name="Layer 1"))

    group_a.set_transform(Transform.relative().translate(100, 100))
    group_b.set_transform(Transform.relative().translate(500, 500))

    group_a.append(layer)
    inverse_a_initial = np.copy(layer._parent_inverse)

    cmd = ReparentCommand("append", group_b, layer)
    group_b.append(layer)
    cmd.seal()

    inverse_b_after = np.copy(layer._parent_inverse)
    assert not np.array_equal(inverse_a_initial, inverse_b_after)

    cmd.undo()
    assert np.array_equal(layer._parent_inverse, inverse_a_initial)

    cmd.execute()
    assert np.array_equal(layer._parent_inverse, inverse_b_after)


@pytest.mark.parametrize("cls", [GroupLayer, LayerStack])
def test_reparent_has_changes_false_on_noop(cls):
    """Valida que ReparentCommand sem mutacao retorna has_changes False."""
    group = cls()
    layer = Layer(make_img(), name="Layer")
    group.append(layer)

    cmd = ReparentCommand("move", group, layer)
    cmd.seal()

    assert cmd.has_changes() is False


def test_reparent_layerstack_as_child_raises_error():
    """Valida que ReparentCommand rejeita LayerStack como filho."""
    root = LayerStack()
    grupo = GroupLayer(name="Grupo Destino")
    expected_msg = "A LayerStack is a Root object and cannot be added as a child."

    with pytest.raises(ValueError, match=expected_msg):
        ReparentCommand("append", grupo, root)


# ============================================================================
# AttrCommand
# ============================================================================


def test_attr_command_single_property_undo_redo():
    """Valida gravacao, undo e redo de uma unica propriedade escalar via AttrCommand."""
    layer = Layer(make_img(), name="L1", opacity=1.0)
    cmd = AttrCommand("opacity", layer)
    layer.opacity = 0.5
    cmd.seal()

    assert cmd.has_changes() is True

    cmd.undo()
    assert layer.opacity == 1.0

    cmd.execute()
    assert layer.opacity == 0.5


def test_attr_command_multiple_properties_accumulated():
    """Valida acumulacao de multiplas propriedades distintas no mesmo AttrCommand."""
    layer = Layer(make_img(), name="Initial", opacity=1.0)
    cmd = AttrCommand("opacity", layer)
    cmd.record_change("opacity", 1.0, 0.3)
    layer.opacity = 0.3
    cmd.record_change("name", "Initial", "Modified")
    layer.name = "Modified"
    cmd.seal()

    assert cmd.has_changes() is True

    cmd.undo()
    assert layer.opacity == 1.0
    assert layer.name == "Initial"

    cmd.execute()
    assert layer.opacity == 0.3
    assert layer.name == "Modified"


def test_attr_command_merge_consecutive_updates_preserves_initial_value():
    """Valida preservacao do valor inicial em atualizacoes consecutivas no AttrCommand."""
    layer = Layer(make_img(), opacity=1.0)
    cmd = AttrCommand("opacity", layer)
    cmd.record_change("opacity", 1.0, 0.7)
    cmd.record_change("opacity", 0.7, 0.4)
    cmd.record_change("opacity", 0.4, 0.2)
    layer.opacity = 0.2
    cmd.seal()

    cmd.undo()
    assert layer.opacity == 1.0

    cmd.execute()
    assert layer.opacity == 0.2


def test_attr_command_no_change_returns_false():
    """Valida que AttrCommand com mesmo valor inicial e final retorna has_changes False."""
    layer = Layer(make_img(), opacity=1.0)
    cmd = AttrCommand("opacity", layer)
    layer.opacity = 1.0
    cmd.seal()

    assert cmd.has_changes() is False


def test_attr_command_numpy_array_delta():
    """Valida gravacao, comparacao e restauracao de array NumPy via AttrCommand."""
    layer = Layer(make_img())
    initial_mask = np.zeros((10, 10), dtype=np.uint8)
    new_mask = np.ones((10, 10), dtype=np.uint8) * 255
    layer._opacity_mask = initial_mask

    cmd = AttrCommand("_opacity_mask", layer)
    layer._opacity_mask = new_mask
    cmd.seal()

    assert cmd.has_changes() is True

    cmd.undo()
    assert np.array_equal(layer._opacity_mask, initial_mask)

    cmd.execute()
    assert np.array_equal(layer._opacity_mask, new_mask)


# ============================================================================
# FieldSnapshotCommand, CollectionCommand, SliceCommand, GeometryCommand, Order
# ============================================================================


def test_field_snapshot_command_composer_fields_undo_redo():
    """Valida captura e restauracao dos campos internos do Composer via FieldSnapshotCommand."""
    layer = Layer(make_img(), name="L1")
    composer = layer.transform
    before_matrix = np.copy(composer.matrix)
    cmd_cls = FieldSnapshotCommand.for_fields("_distortion", "_translation", "_region")

    cmd = cmd_cls("translate", composer)
    composer.translate(50, 50)
    after_matrix = np.copy(composer.matrix)
    cmd.seal()

    assert cmd.has_changes() is True
    assert not np.array_equal(before_matrix, after_matrix)

    cmd.undo()
    assert np.array_equal(composer.matrix, before_matrix)

    cmd.execute()
    assert np.array_equal(composer.matrix, after_matrix)


def test_collection_command_on_attr_preserves_edit_stack_instance():
    """Valida que CollectionCommand.on_attr('_edits') restaura edits preservando a instancia."""
    layer = Layer(make_img(), name="L1")
    edits_ref = layer.edits
    cmd_cls = CollectionCommand.on_attr("_edits")

    cmd = cmd_cls("add_edit", layer)
    layer.add_edit(make_img(), layer.region)
    cmd.seal()

    assert len(layer.edits) == 2
    assert cmd.has_changes() is True

    cmd.undo()
    assert len(layer.edits) == 1
    assert layer.edits is edits_ref

    cmd.execute()
    assert len(layer.edits) == 2


def test_slice_command_mask_micro_snapshot_undo_redo():
    """Valida micro-snapshot de slice de pixels via SliceCommand com Undo e Redo."""
    mask = make_mask()
    key = (slice(2, 8), slice(2, 8))
    cmd = SliceCommand.from_call(mask, "__setitem__", (key, 0))
    mask[key] = 0
    cmd.seal()

    assert cmd.has_changes() is True
    assert mask[5, 5, 0] == 0

    cmd.undo()
    assert mask[5, 5, 0] == 255

    cmd.execute()
    assert mask[5, 5, 0] == 0


def test_geometry_controller_snapshot_restore_and_command():
    """Valida salvamento e restauracao do GeometryController via GeometryCommand."""
    layer = Layer(make_img())
    orig_region = layer.region

    cmd = GeometryCommand("region", layer)
    layer.region = Region.from_rect(20, 30, 10, 10)
    cmd.seal()

    assert cmd.has_changes() is True
    assert layer.region == Region.from_rect(20, 30, 10, 10)

    cmd.undo()
    assert layer.region == orig_region

    cmd.execute()
    assert layer.region == Region.from_rect(20, 30, 10, 10)


def test_geometry_controller_snapshot_has_change():
    """Valida deteccao de alteracoes de regiao e estrategia em GeometryControllerSnapshot."""
    layer_mock = Layer(make_img())
    base_geom = LayerGeometry(layer_mock, Region.from_rect(0, 0, 10, 10))
    frame_geom1 = LayerGeometry(layer_mock, Region.from_rect(0, 0, 10, 10))
    frame_geom2 = LayerGeometry(layer_mock, Region.from_rect(5, 5, 10, 10))

    controller = GeometryController(base_geom, frame_geom1)
    snap1 = GeometryControllerSnapshot(controller)
    snap1_clone = GeometryControllerSnapshot(controller)
    assert snap1.has_change(snap1_clone) is False

    controller.sync(Region.from_rect(10, 10, 10, 10))
    snap2 = GeometryControllerSnapshot(controller)
    assert snap1.has_change(snap2) is True

    controller._frame = frame_geom2
    snap3 = GeometryControllerSnapshot(controller)
    assert snap1.has_change(snap3) is True


def test_container_order_command_recursive_undo_redo():
    """Valida reordenacao recursiva via ContainerOrderCommand com Undo e Redo."""
    root = GroupLayer(name="Root")
    sub = GroupLayer(name="Sub")
    l1 = Layer(make_img(), name="L1")
    l2 = Layer(make_img(), name="L2")
    l3 = Layer(make_img(), name="L3")
    sub.append(l1)
    sub.append(l2)
    root.append(sub)
    root.append(l3)

    cmd = ContainerOrderCommand.from_call(root, "reverse", (), {"recursive": True})
    root.reverse(recursive=True)
    cmd.seal()

    assert [c.name for c in root] == ["L3", "Sub"]
    assert [c.name for c in sub] == ["L2", "L1"]

    cmd.undo()
    assert [c.name for c in root] == ["Sub", "L3"]
    assert [c.name for c in sub] == ["L1", "L2"]

    cmd.execute()
    assert [c.name for c in root] == ["L3", "Sub"]
    assert [c.name for c in sub] == ["L2", "L1"]
