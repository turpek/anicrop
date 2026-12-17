from __future__ import annotations

import numpy as np
import pytest

from anicrop.container import GroupLayer
from anicrop.history import GlobalHistory
from anicrop.image import Image, ImageFormat
from anicrop.layer import Layer
from anicrop.mask import Mask
from anicrop.reactive import (
    CollectionProxy,
    HistoryProxy,
    get_registry_for_history,
    is_property_with_setter,
)
from anicrop.spatial import Region
from anicrop.transform import Composer


def make_img(w: int = 10, h: int = 10) -> Image:
    return Image(np.zeros((h, w, 4), dtype=np.uint8), ImageFormat.RGBA)


@pytest.fixture
def history() -> GlobalHistory:
    return GlobalHistory()


@pytest.fixture
def layer() -> Layer:
    return Layer(make_img())


@pytest.fixture
def proxy(layer: Layer, history: GlobalHistory) -> Layer:
    return get_registry_for_history(history).get_or_create(layer)


def test_proxy_layer_delegacao_de_leitura(proxy, layer):
    """Valida que o proxy delega leituras de atributos do layer original."""
    layer.name = "Original Name"
    assert proxy.name == "Original Name"
    assert proxy.opacity == 1.0


def test_proxy_layer_integration_with_real_history(proxy, layer, history):
    """Valida ciclo completo de escrita, Undo e Redo de propriedade escalar no proxy."""
    proxy.name = "Modified Name"
    assert layer.name == "Modified Name"

    history.undo()
    assert layer.name == "Layer"

    history.redo()
    assert layer.name == "Modified Name"


def test_proxy_layer_encadeamento_retorna_composer(proxy, layer):
    """Valida que chamadas encadeadas em transform devolvem Composer e aplicam a matriz."""
    ret = proxy.transform.translate(10, 20)

    assert ret == layer.transform
    assert isinstance(ret, Composer)
    assert layer.transform.matrix[0, 2] == 10
    assert layer.transform.matrix[1, 2] == 20


def test_proxy_layer_dir_contem_atributos_do_layer(proxy, layer):
    """Valida que dir(proxy) devolve exatamente os atributos do target real."""
    attrs = dir(proxy)
    assert "name" in attrs
    assert "opacity" in attrs
    assert "transform" in attrs
    assert attrs == dir(layer)


def test_proxy_layer_atribuicao_composta_grava_um_unico_comando(proxy, history):
    """Valida que atribuicao composta (+=) registra exatamente 1 comando no historico."""
    proxy.opacity = 0.5
    history._undo_stack.clear()

    proxy.opacity += 0.2
    assert len(history._undo_stack) == 1
    assert proxy.opacity == 0.7


def test_is_property_with_setter():
    """Valida deteccao de properties com setter, read-only e atributos comuns."""

    class Dummy:
        @property
        def prop_ok(self):
            return 1

        @prop_ok.setter
        def prop_ok(self, v):
            pass

        @property
        def prop_readonly(self):
            return 1

        normal_attr = 10

    assert is_property_with_setter(Dummy, "prop_ok") is True
    assert is_property_with_setter(Dummy, "prop_readonly") is False
    assert is_property_with_setter(Dummy, "normal_attr") is False
    assert is_property_with_setter(Dummy, "inexistent") is False


def test_proxy_layer_passa_atributos_dinamicos_livremente(proxy, layer):
    """Valida que atributos dinamicos novos sao escritos no target sem erro."""
    proxy.foo = "bar"
    assert layer.foo == "bar"
    assert proxy.foo == "bar"


def test_proxy_layer_transparencia_de_tipo(proxy):
    """Valida que o proxy conforma tanto a Layer quanto a HistoryProxy via isinstance."""
    assert isinstance(proxy, Layer)
    assert isinstance(proxy, HistoryProxy)


def test_proxy_layer_bypass_quando_history_desativado(proxy, layer, history):
    """Valida que mutacoes sob history.disabled() alteram o alvo sem gravar historico."""
    with history.disabled():
        ret = proxy.transform.translate(50, 50)
        proxy.name = "Teste Bypass"

    assert ret == layer.transform
    assert isinstance(ret, Composer)
    assert layer.transform.matrix[0, 2] == 50
    assert layer.name == "Teste Bypass"
    assert history.undo_empty()


def test_proxy_parent_property_returns_parent_proxy(history):
    """Valida que .parent de um filho retorna a instancia de proxy do pai."""
    reg = get_registry_for_history(history)
    parent_group = reg.get_or_create(GroupLayer(name="Parent"))
    child_group = reg.get_or_create(GroupLayer(name="Child"))

    parent_group.append(child_group)

    assert child_group.parent is parent_group


def test_prevenir_ciclo_ao_adicionar_pai_como_filho_no_proxy(history):
    """Valida que adicionar um container ancestral como filho lanca ValueError."""
    reg = get_registry_for_history(history)
    g1 = reg.get_or_create(GroupLayer(name="g1"))
    g2 = reg.get_or_create(GroupLayer(name="g2"))
    g1.append(g2)

    with pytest.raises(
        ValueError, match="Cannot add an ancestor container to a child container"
    ):
        g2.append(g1)


def test_proxy_registry_single_instance_and_clean_target(history):
    """Valida Identity Map de instancia unica sem poluir o target com _proxy."""
    reg = get_registry_for_history(history)
    raw_layer = Layer(make_img(), name="RawL")

    p1 = reg.get_or_create(raw_layer)
    p2 = reg.get_or_create(raw_layer)

    assert p1 is p2
    assert not hasattr(raw_layer, "_proxy")


def test_proxy_parent_direct_assignment_forbidden(proxy):
    """Valida que atribuicao direta a .parent no proxy lanca AttributeError."""
    with pytest.raises(
        AttributeError, match="Direct assignment to 'parent' is not supported"
    ):
        proxy.parent = "Novo Pai"


def test_container_proxy_append_raw_layer_wraps_in_proxy(history):
    """Valida que adicionar camada crua em GroupLayer reativo devolve proxy na leitura."""
    reg = get_registry_for_history(history)
    group_proxy = reg.get_or_create(GroupLayer(name="Group"))
    raw_layer = Layer(make_img(), name="RawLayer")

    group_proxy.append(raw_layer)

    assert len(group_proxy) == 1
    assert isinstance(group_proxy, CollectionProxy)
    assert isinstance(group_proxy[0], HistoryProxy)
    assert isinstance(group_proxy[0], Layer)
    assert group_proxy[0]._target is raw_layer


def test_container_proxy_pop_returns_proxy_and_records_history(history):
    """Valida que pop de container reativo devolve proxy capaz de gravar historico."""
    reg = get_registry_for_history(history)
    group_proxy = reg.get_or_create(GroupLayer(name="Group"))
    raw_layer = Layer(make_img(), name="L1")
    group_proxy.append(raw_layer)

    popped = group_proxy.pop(0)

    assert isinstance(popped, HistoryProxy)
    assert isinstance(popped, Layer)
    assert len(group_proxy) == 0

    popped.name = "Mutated After Pop"
    assert raw_layer.name == "Mutated After Pop"
    assert not history.undo_empty()


def test_proxy_layer_mask_property_returns_mask_proxy(history):
    """Valida que acessar proxy.mask retorna proxy reativo de Mask."""
    reg = get_registry_for_history(history)
    raw_layer = Layer(make_img(50, 50), name="L1")
    proxy = reg.get_or_create(raw_layer)
    mask_img = Image(np.full((50, 50, 1), 255, dtype=np.uint8), ImageFormat.GRAY)

    proxy.set_mask(mask_img, Region.from_size(50, 50))

    assert isinstance(proxy.mask, HistoryProxy)
    assert isinstance(proxy.mask, Mask)
    assert proxy.mask._target is raw_layer.mask


def test_proxy_mask_indexing_setitem_records_history_and_undo(history):
    """Valida que slicing em proxy.mask registra micro-snapshot com Undo e Redo."""
    reg = get_registry_for_history(history)
    raw_layer = Layer(make_img(50, 50), name="L1")
    proxy = reg.get_or_create(raw_layer)
    mask_img = Image(np.full((50, 50, 1), 255, dtype=np.uint8), ImageFormat.GRAY)
    proxy.set_mask(mask_img, Region.from_size(50, 50))

    proxy.mask[10:20, 10:20] = 0
    assert proxy.mask[15, 15, 0] == 0
    assert raw_layer.mask[15, 15, 0] == 0

    history.undo()
    assert proxy.mask[15, 15, 0] == 255
    assert raw_layer.mask[15, 15, 0] == 255

    history.redo()
    assert proxy.mask[15, 15, 0] == 0


def test_proxy_mask_visible_and_invert_undo_redo(history):
    """Valida que mutacoes em visible e invert da mascara suportam Undo e Redo."""
    reg = get_registry_for_history(history)
    raw_layer = Layer(make_img(50, 50), name="L1")
    proxy = reg.get_or_create(raw_layer)
    mask_img = Image(np.full((50, 50, 1), 255, dtype=np.uint8), ImageFormat.GRAY)
    proxy.set_mask(mask_img, Region.from_size(50, 50))

    proxy.mask.visible = False
    assert raw_layer.mask.visible is False
    history.undo()
    assert raw_layer.mask.visible is True
    history.redo()
    assert raw_layer.mask.visible is False

    proxy.mask.invert = True
    assert raw_layer.mask.invert is True
    history.undo()
    assert raw_layer.mask.invert is False
