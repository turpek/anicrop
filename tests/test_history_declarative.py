from __future__ import annotations

import numpy as np
import pytest

from anicrop.command import FieldSnapshotCommand
from anicrop.composition import Combine
from anicrop.container import BaseLayer, Container, GroupLayer, LayerStack
from anicrop.content import LayerContentStrategy
from anicrop.document import Document
from anicrop.effect import Effect
from anicrop.enums import ImageFormat
from anicrop.filter import BlurFilter
from anicrop.history import GlobalHistory, HistoryPolicy, NormalPolicy, Track
from anicrop.image import Image
from anicrop.interfaces.content import ContentStrategy
from anicrop.interfaces.layout import LayoutStrategy
from anicrop.layer import Layer
from anicrop.mask import Mask
from anicrop.reactive import (
    HistoryProxy,
    ProxyRegistry,
    get_registry_for_history,
    resolve_history_spec,
)
from anicrop.spatial import Region
from anicrop.stack import NamedStack
from anicrop.transform import Composer, Transform


def make_img(w: int = 20, h: int = 20, color: int = 255) -> Image:
    return Image(np.full((h, w, 4), color, dtype=np.uint8), ImageFormat.RGBA)


def make_mask_img(w: int = 20, h: int = 20, value: int = 255) -> Image:
    return Image(np.full((h, w, 1), value, dtype=np.uint8), ImageFormat.GRAY)


def make_layer(name: str = "Layer", w: int = 20, h: int = 20) -> Layer:
    return Layer(make_img(w, h), name=name)


def make_doc_with_layers(*names: str) -> tuple[Document, list[Layer]]:
    doc = Document("TestDoc", 200, 200, history=True)
    layers = [doc.add(make_layer(name)) for name in names]
    assert doc.history is not None
    doc.history._undo_stack.clear()
    doc.history._redo_stack.clear()
    return doc, layers


# ============================================================================
# 1. Integridade do Contrato Declarativo history_spec()
# ============================================================================


_INSTANCE_ATTR_SPECS: dict[type, set[str]] = {
    Container: {"parent"},
    BaseLayer: {"parent"},
    GroupLayer: {"parent"},
    LayerStack: {"parent"},
    Layer: {"parent"},
}


@pytest.mark.parametrize(
    "domain_cls",
    [
        pytest.param(Mask, id="Mask"),
        pytest.param(NamedStack, id="NamedStack"),
        pytest.param(Composer, id="Composer"),
        pytest.param(Container, id="Container"),
        pytest.param(BaseLayer, id="BaseLayer"),
        pytest.param(Layer, id="Layer"),
        pytest.param(GroupLayer, id="GroupLayer"),
        pytest.param(LayerStack, id="LayerStack"),
        pytest.param(LayoutStrategy, id="LayoutStrategy"),
        pytest.param(ContentStrategy, id="ContentStrategy"),
        pytest.param(Combine, id="Combine"),
    ],
)
def test_history_spec_declares_only_existing_members(domain_cls):
    """Valida que todas as chaves declaradas em history_spec existem na classe de dominio."""
    spec = resolve_history_spec(domain_cls)
    allowed_instance_attrs = _INSTANCE_ATTR_SPECS.get(domain_cls, set())
    missing = [
        key
        for key in spec
        if key != "*" and key not in allowed_instance_attrs and not hasattr(domain_cls, key)
    ]

    assert missing == []


# ============================================================================
# 2. Regressoes e Lacunas Corrigidas
# ============================================================================


def test_layer_transform_clear_undo_redo():
    """Valida que transform_clear grava historico e suporta Undo e Redo completos."""
    doc, [layer] = make_doc_with_layers("L1")
    layer.transform.rotate(45).translate(30, 40)
    transformed_matrix = np.copy(layer.transform.matrix)

    layer.transform_clear()
    assert np.allclose(layer.transform.matrix, np.identity(3, dtype=np.float32))

    assert doc.history is not None
    doc.history.undo()
    assert np.allclose(layer.transform.matrix, transformed_matrix)

    doc.history.redo()
    assert np.allclose(layer.transform.matrix, np.identity(3, dtype=np.float32))


def test_layer_set_transform_undo_redo():
    """Valida que set_transform grava historico e restaura o estado anterior no Undo."""
    doc, [layer] = make_doc_with_layers("L1")
    initial_matrix = np.copy(layer.transform.matrix)

    layer.set_transform(Transform.relative().rotate(90).translate(50, 25))
    applied_matrix = np.copy(layer.transform.matrix)
    assert not np.allclose(applied_matrix, initial_matrix)

    assert doc.history is not None
    doc.history.undo()
    assert np.allclose(layer.transform.matrix, initial_matrix)

    doc.history.redo()
    assert np.allclose(layer.transform.matrix, applied_matrix)


def test_container_reverse_empty_does_not_fail_or_pollute_history():
    """Valida que reverse em container vazio nao lanca erro nem registra comando no historico."""
    doc = Document("EmptyReverse", 100, 100, history=True)
    group = doc.add_group("G1")
    assert doc.history is not None
    doc.history._undo_stack.clear()

    group.reverse()

    assert doc.history.undo_empty()


def test_container_reverse_recursive_undo_redo():
    """Valida que reverse(recursive=True) inverte grupo pai e subgrupo em um unico Undo/Redo."""
    doc = Document("RecReverse", 100, 100, history=True)
    root = doc.add_group("Root")
    sub = doc.add_group("Sub")
    l1 = make_layer("L1")
    l2 = make_layer("L2")
    l3 = make_layer("L3")
    sub.append(l1)
    sub.append(l2)
    root.append(sub)
    root.append(l3)
    assert doc.history is not None
    doc.history._undo_stack.clear()

    root.reverse(recursive=True)
    assert [c.name for c in root] == ["L3", "Sub"]
    assert [c.name for c in sub] == ["L2", "L1"]
    assert len(doc.history._undo_stack) == 1

    doc.history.undo()
    assert [c.name for c in root] == ["Sub", "L3"]
    assert [c.name for c in sub] == ["L1", "L2"]

    doc.history.redo()
    assert [c.name for c in root] == ["L3", "Sub"]
    assert [c.name for c in sub] == ["L2", "L1"]


def test_mask_name_assignment_undo_redo():
    """Valida que alterar mask.name registra no historico e suporta Undo e Redo."""
    doc, [layer] = make_doc_with_layers("L1")
    layer.set_mask(make_mask_img(), Region.from_size(20, 20), name="InitialMask")
    assert doc.history is not None
    doc.history._undo_stack.clear()

    assert layer.mask is not None
    layer.mask.name = "RenamedMask"
    assert layer.mask.name == "RenamedMask"

    doc.history.undo()
    assert layer.mask.name == "InitialMask"

    doc.history.redo()
    assert layer.mask.name == "RenamedMask"


def test_attr_command_supports_assignment_to_none():
    """Valida que atribuir None a um atributo rastreado registra delta e suporta Undo/Redo."""
    doc = Document("BgNone", 100, 100, history=True, bg_color=(10, 20, 30, 255))
    assert doc.history is not None

    doc.canvas.bg_color = None
    assert doc.canvas.bg_color is None
    assert len(doc.history._undo_stack) == 1

    doc.history.undo()
    assert doc.canvas.bg_color == (10, 20, 30, 255)

    doc.history.redo()
    assert doc.canvas.bg_color is None


def test_container_methods_with_keyword_arguments_undo_redo():
    """Valida que append e insert com argumentos nomeados (kwargs) registram Undo/Redo."""
    doc = Document("KwargsContainer", 100, 100, history=True)
    group = doc.add_group("G1")
    l1 = make_layer("L1")
    l2 = make_layer("L2")
    assert doc.history is not None
    doc.history._undo_stack.clear()

    group.append(item=l1)
    group.insert(index=0, item=l2)
    assert [c.name for c in group] == ["L2", "L1"]

    doc.history.undo()
    assert [c.name for c in group] == ["L1"]

    doc.history.undo()
    assert len(group) == 0


# ============================================================================
# 3. ChainPolicy sem __del__ e Snapshot Leve do Composer
# ============================================================================


def test_composer_chain_seals_immediately_without_del():
    """Valida que encadeamento no Composer sela imediatamente mesmo com referencia viva."""
    doc, [layer] = make_doc_with_layers("L1")
    assert doc.history is not None

    kept_ref = layer.transform
    kept_ref.rotate(90).scale(2.0, 2.0).translate(10.0, 20.0)

    assert len(doc.history._undo_stack) == 1
    assert doc.history._undo_stack[0].is_sealed is True

    doc.history.undo()
    assert np.allclose(layer.transform.matrix, np.identity(3, dtype=np.float32))
    assert kept_ref is not None


def test_composer_separate_statements_create_separate_commands():
    """Valida que acessos distintos a layer.transform geram comandos separados no historico."""
    doc, [layer] = make_doc_with_layers("L1")
    assert doc.history is not None

    layer.transform.rotate(90)
    matrix_after_rotate = np.copy(layer.transform.matrix)
    layer.transform.translate(10.0, 20.0)

    assert len(doc.history._undo_stack) == 2

    doc.history.undo()
    assert np.allclose(layer.transform.matrix, matrix_after_rotate)

    doc.history.undo()
    assert np.allclose(layer.transform.matrix, np.identity(3, dtype=np.float32))


def test_composer_interleaved_saved_reference_splits_commands():
    """Valida que uma mutacao intercalada quebra o encadeamento de uma referencia salva."""
    doc, [layer] = make_doc_with_layers("L1")
    assert doc.history is not None

    t = layer.transform
    t.rotate(90)
    layer.opacity = 0.5
    t.translate(10.0, 20.0)

    assert len(doc.history._undo_stack) == 3


def test_composer_self_canceling_chain_discards_command():
    """Valida que cadeia que retorna ao estado inicial remove o comando da pilha de undo."""
    doc, [layer] = make_doc_with_layers("L1")
    assert doc.history is not None

    layer.transform.translate(50.0, 0.0).translate(-50.0, 0.0)

    assert doc.history.undo_empty()


def test_composer_noop_preserves_redo_stack():
    """Valida que transformacao no-op nao polui undo nem apaga o redo stack."""
    doc, [layer] = make_doc_with_layers("L1")
    assert doc.history is not None

    layer.opacity = 0.5
    doc.history.undo()
    assert not doc.history.redo_empty()

    layer.transform.translate(0.0, 0.0)

    assert doc.history.undo_empty()
    assert not doc.history.redo_empty()


def test_composer_passive_read_does_not_touch_history_or_redo():
    """Valida que ler layer.transform.matrix nao grava acao nem apaga redo."""
    doc, [layer] = make_doc_with_layers("L1")
    assert doc.history is not None

    layer.opacity = 0.5
    doc.history.undo()

    _ = layer.transform.matrix

    assert doc.history.undo_empty()
    assert not doc.history.redo_empty()


# ============================================================================
# 4. Politicas Configuraveis por Escopo via Bloco `with`
# ============================================================================


def test_scoped_merge_continuous_for_single_attribute():
    """Valida merge_continuous restrito a (Layer, 'opacity') sem afetar outros atributos."""
    doc, [layer] = make_doc_with_layers("L1")
    assert doc.history is not None

    with doc.history.merge_continuous(Layer, "opacity"):
        layer.opacity = 0.8
        layer.opacity = 0.5
        layer.opacity = 0.2
        layer.name = "A"
        layer.name = "B"

    assert len(doc.history._undo_stack) == 3

    doc.history.undo()
    assert layer.name == "A"
    doc.history.undo()
    assert layer.name == "L1"
    doc.history.undo()
    assert layer.opacity == 1.0


def test_scoped_merge_continuous_for_base_class_applies_via_mro():
    """Valida que politica configurada em BaseLayer se aplica a Layer e GroupLayer via MRO."""
    doc = Document("MroPolicy", 100, 100, history=True)
    layer = doc.add(make_layer("L1"))
    group = doc.add_group("G1")
    assert doc.history is not None
    doc.history._undo_stack.clear()

    with doc.history.merge_continuous(BaseLayer):
        layer.opacity = 0.7
        layer.opacity = 0.3
        group.opacity = 0.6
        group.opacity = 0.2

    assert len(doc.history._undo_stack) == 2

    doc.history.undo()
    assert group.opacity == 1.0
    doc.history.undo()
    assert layer.opacity == 1.0


def test_scoped_merge_expires_after_with_block():
    """Valida que apos sair do bloco with merge_continuous novas mutacoes nao mesclam na anterior."""
    doc, [layer] = make_doc_with_layers("L1")
    assert doc.history is not None

    with doc.history.merge_continuous(Layer, "opacity"):
        layer.opacity = 0.7
        layer.opacity = 0.4

    layer.opacity = 0.2

    assert len(doc.history._undo_stack) == 2
    doc.history.undo()
    assert layer.opacity == 0.4
    doc.history.undo()
    assert layer.opacity == 1.0


def test_scoped_disabled_for_specific_class_leaves_other_classes_active():
    """Valida que disabled(Mask) ignora mutacoes de Mask mantendo Layer rastreada."""
    doc, [layer] = make_doc_with_layers("L1")
    layer.set_mask(make_mask_img(), Region.from_size(20, 20))
    assert doc.history is not None
    doc.history._undo_stack.clear()

    with doc.history.disabled(Mask):
        assert layer.mask is not None
        layer.mask.visible = False
        layer.mask[0:5, 0:5] = 0
        layer.opacity = 0.5

    assert len(doc.history._undo_stack) == 1
    doc.history.undo()
    assert layer.opacity == 1.0
    assert layer.mask.visible is False


def test_scoped_disabled_for_specific_method_only():
    """Valida que disabled(Mask, '__setitem__') ignora pixels mantendo mask.visible rastreado."""
    doc, [layer] = make_doc_with_layers("L1")
    layer.set_mask(make_mask_img(), Region.from_size(20, 20))
    assert doc.history is not None
    doc.history._undo_stack.clear()

    with doc.history.disabled(Mask, "__setitem__"):
        assert layer.mask is not None
        layer.mask[0:5, 0:5] = 0
        layer.mask.visible = False

    assert len(doc.history._undo_stack) == 1
    doc.history.undo()
    assert layer.mask.visible is True
    assert layer.mask[2, 2, 0] == 0


def test_scoped_disabled_for_specific_instance():
    """Valida que disabled(layer_1) desativa historico apenas para aquela instancia especifica."""
    doc, [l1, l2] = make_doc_with_layers("L1", "L2")
    assert doc.history is not None

    with doc.history.disabled(l1):
        l1.opacity = 0.1
        l2.opacity = 0.2

    assert len(doc.history._undo_stack) == 1
    doc.history.undo()
    assert l2.opacity == 1.0
    assert l1.opacity == 0.1


def test_scoped_normal_overrides_composer_chain_policy():
    """Valida que normal(Composer) sobrescreve o ChainPolicy padrao gravando cada passo separado."""
    doc, [layer] = make_doc_with_layers("L1")
    assert doc.history is not None

    with doc.history.normal(Composer):
        layer.transform.translate(10.0, 0.0).translate(0.0, 20.0)

    assert len(doc.history._undo_stack) == 2
    doc.history.undo()
    assert np.allclose(layer.transform.matrix[:2, 2], [10.0, 0.0], atol=1e-4)
    doc.history.undo()
    assert np.allclose(layer.transform.matrix, np.identity(3, dtype=np.float32))


def test_scoped_disabled_overrides_layout_strategy_atomic():
    """Valida que disabled(LayoutStrategy) executa layout.align sem gravar no historico."""
    doc, [layer] = make_doc_with_layers("L1")
    assert doc.history is not None

    with doc.history.disabled(LayoutStrategy):
        layer.layout.align(doc.canvas.region, anchor_x=1.0, anchor_y=1.0)

    assert layer.region == Region.from_rect(180, 180, 20, 20)
    assert doc.history.undo_empty()


def test_scoped_normal_overrides_content_crop_atomic():
    """Valida que normal(LayerContentStrategy, 'crop') desativa o agrupamento atomico do crop."""
    doc, [layer] = make_doc_with_layers("L1")
    assert doc.history is not None

    with doc.history.normal(LayerContentStrategy, "crop"):
        layer.content.crop((5, 5, 10, 10))

    assert len(doc.history._undo_stack) == 2


def test_nested_scoped_with_blocks_inner_wins():
    """Valida que blocos with aninhados dao precedencia a regra mais interna."""
    doc, [layer] = make_doc_with_layers("L1")
    layer.set_mask(make_mask_img(), Region.from_size(20, 20))
    assert doc.history is not None
    doc.history._undo_stack.clear()

    with doc.history.merge_continuous(Layer):
        with doc.history.disabled(Layer, "visible"):
            layer.opacity = 0.8
            layer.opacity = 0.4
            layer.visible = False
            assert layer.mask is not None
            layer.mask.invert = True

    assert len(doc.history._undo_stack) == 2
    doc.history.undo()
    assert layer.mask.invert is False
    doc.history.undo()
    assert layer.opacity == 1.0
    assert layer.visible is False


def test_nested_merge_inside_atomic_merges_inside_macro():
    """Valida que merge_continuous interno a atomic mescla sub-comandos dentro do mesmo macro."""
    doc, [layer] = make_doc_with_layers("L1")
    assert doc.history is not None

    with doc.history.atomic("Batch"):
        layer.name = "Step1"
        with doc.history.merge_continuous(Layer, "opacity"):
            layer.opacity = 0.8
            layer.opacity = 0.5
            layer.opacity = 0.2

    assert len(doc.history._undo_stack) == 1
    assert len(doc.history._undo_stack[0]._commands) == 2

    doc.history.undo()
    assert layer.name == "L1"
    assert layer.opacity == 1.0


# ============================================================================
# 5. Resiliencia Transacional e Geracao Dinamica de Proxies
# ============================================================================


def test_exception_during_mutation_leaves_no_dangling_command():
    """Valida que uma excecao durante atribuicao invalida nao deixa comando sujo na pilha."""
    doc, [layer] = make_doc_with_layers("L1")
    assert doc.history is not None

    with pytest.raises(TypeError):
        layer.format = "INVALID_FORMAT"  # type: ignore[assignment]

    assert doc.history.undo_empty()


def test_custom_history_policy_via_with_scope():
    """Valida que uma HistoryPolicy customizada funciona diretamente em with history.use_policy."""
    calls: list[str] = []

    class AuditPolicy(HistoryPolicy):
        def execute(self, history, fn, *, cmd_cls, name, target, args, kwargs, token):
            calls.append(name)
            return NormalPolicy().execute(
                history,
                fn,
                cmd_cls=cmd_cls,
                name=name,
                target=target,
                args=args,
                kwargs=kwargs,
                token=token,
            )

    doc, [layer] = make_doc_with_layers("L1")
    assert doc.history is not None

    with doc.history.use_policy(AuditPolicy(), Layer, "opacity"):
        layer.opacity = 0.4
        layer.name = "IgnoredByAudit"

    assert calls == ["opacity"]
    assert len(doc.history._undo_stack) == 2
    doc.history.undo()
    doc.history.undo()
    assert layer.opacity == 1.0


def test_dynamic_proxy_for_new_effect_subclass_zero_boilerplate():
    """Valida que uma nova subclasse de Effect ganha proxy dinamico e Undo/Redo sem registro manual."""

    class CustomBorderEffect(Effect):
        def __init__(self, width: int = 2):
            super().__init__(name="CustomBorder")
            self.width = width

        def get_padding(self) -> tuple[int, int, int, int]:
            return (self.width, self.width, self.width, self.width)

        def apply(self, image: Image, matrix: np.ndarray) -> Image:
            return image

        def merge(self, other: Effect, matrix: np.ndarray) -> Effect | None:
            return None

    doc, [layer] = make_doc_with_layers("L1")
    assert doc.history is not None
    effect = CustomBorderEffect(width=4)
    layer.effects.add(effect)
    doc.history._undo_stack.clear()

    proxy_effect = layer.effects[0]
    assert isinstance(proxy_effect, CustomBorderEffect)
    assert isinstance(proxy_effect, Effect)
    assert type(proxy_effect) is ProxyRegistry.proxy_class_for(CustomBorderEffect)
    assert get_registry_for_history(doc.history).get_or_create(effect) is proxy_effect

    proxy_effect.width = 12
    assert effect.width == 12

    doc.history.undo()
    assert effect.width == 4

    doc.history.redo()
    assert effect.width == 12


def test_atomic_inside_disabled_stays_disabled():
    """Valida que history.atomic() dentro de history.disabled() nao reativa gravacao."""
    doc, [layer] = make_doc_with_layers("L1")
    assert doc.history is not None

    with doc.history.disabled():
        with doc.history.atomic("inner"):
            assert doc.history.is_active is False
            layer.opacity = 0.25

    assert layer.opacity == 0.25
    assert doc.history.undo_empty() is True


def test_atomic_rolls_back_on_base_exception():
    """Valida que history.atomic() faz rollback mesmo em BaseException (KeyboardInterrupt)."""
    doc, [layer] = make_doc_with_layers("L1")
    assert doc.history is not None

    with pytest.raises(KeyboardInterrupt):
        with doc.history.atomic("interrupted"):
            layer.opacity = 0.4
            raise KeyboardInterrupt()

    assert layer.opacity == 1.0
    assert doc.history.undo_empty() is True


def test_normal_policy_rolls_back_partial_mutation_on_failure():
    """Valida que NormalPolicy desfaz mutacao parcial quando o metodo rastreado lanca excecao."""

    class FailingDomain:
        @classmethod
        def history_spec(cls) -> dict[str, Track]:
            return {"mutate_and_fail": Track(FieldSnapshotCommand.for_fields("val"))}

        def __init__(self) -> None:
            self.val = 10

        def mutate_and_fail(self) -> None:
            self.val = 999
            raise RuntimeError("boom")

    history = GlobalHistory()
    reg = get_registry_for_history(history)
    obj = FailingDomain()
    proxy = reg.get_or_create(obj)

    with pytest.raises(RuntimeError, match="boom"):
        proxy.mutate_and_fail()

    assert obj.val == 10
    assert history.undo_empty() is True


def test_extend_unwraps_proxied_elements_before_storing_in_domain_stack():
    """Valida que extend([proxied_effect]) desempacota proxies antes de inserir na pilha real."""
    doc, [l1, l2] = make_doc_with_layers("L1", "L2")
    l1.effects.add(BlurFilter(2.0))
    proxied_blur = l1.effects[0]
    assert isinstance(proxied_blur, HistoryProxy)

    l2.effects.extend([proxied_blur])

    raw_l2 = l2._target
    assert not isinstance(raw_l2.effects._items[0], HistoryProxy)
    assert isinstance(raw_l2.effects._items[0], BlurFilter)


def test_domain_object_with_target_attr_is_not_misidentified_as_proxy():
    """Valida que objeto comum com atributo _target nao e confundido com HistoryProxy."""

    class FakeWithTarget:
        def __init__(self, inner: object) -> None:
            self._target = inner

    doc, [layer] = make_doc_with_layers("L1")
    fake = FakeWithTarget(layer._target)

    assert (layer == fake) is False
    assert isinstance(fake, HistoryProxy) is False


def test_proxied_group_reparent_invalid_args_raise_container_value_error():
    """Valida que remove(str) e swap(int, int) em GroupLayer proxied propagam ValueError do Container."""
    doc = Document("ReparentInvalid", 100, 100, history=True)
    group = doc.add_group("G")

    with pytest.raises(ValueError, match="not in this GroupLayer"):
        group.remove("inexistente")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="not in this GroupLayer"):
        group.swap(0, 1)  # type: ignore[arg-type]


def test_global_history_max_history_caps_undo_stack():
    """Valida que GlobalHistory(max_history=2) limita o tamanho da pilha de Undo."""
    history = GlobalHistory(max_history=2)
    reg = get_registry_for_history(history)
    layer = reg.get_or_create(make_layer("L1"))

    layer.opacity = 0.8
    layer.opacity = 0.6
    layer.opacity = 0.4

    assert len(history._undo_stack) == 2
    history.undo()
    assert layer.opacity == 0.6
    history.undo()
    assert layer.opacity == 0.8
    assert history.undo_empty() is True


def test_history_proxy_getitem_wraps_domain_result_and_unwraps_proxy_key():
    """Ensure HistoryProxy.__getitem__ wraps returned domain objects and unwraps proxy keys."""

    class IndexedContainer:
        @classmethod
        def history_spec(cls) -> dict[str, Track]:
            return {"label": Track()}

        def __init__(self, items: dict[object, object]) -> None:
            self.label = "box"
            self._items = items

        def __getitem__(self, key: object) -> object:
            return self._items[key]

    history = GlobalHistory()
    reg = get_registry_for_history(history)
    raw_layer = make_layer("Indexed")
    raw_key = make_layer("Key")
    proxied_key = reg.get_or_create(raw_key)
    proxied_box = reg.get_or_create(IndexedContainer({raw_key: raw_layer}))

    assert isinstance(proxied_box, HistoryProxy)
    result = proxied_box[proxied_key]

    assert isinstance(result, HistoryProxy)
    assert result._target is raw_layer
