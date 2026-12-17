from __future__ import annotations

import pytest

from anicrop.command import FieldSnapshotCommand
from anicrop.history import (
    AtomicPolicy,
    ChainPolicy,
    DisabledPolicy,
    GlobalHistory,
    Track,
)
from anicrop.reactive import HistoryProxy, ProxyRegistry


class DummyEntity:
    def __init__(self, name: str = "Init", value: int = 10):
        self._name = name
        self.value = value
        self.untracked = "raw"

    @classmethod
    def history_spec(cls) -> dict[str, Track]:
        return {"untracked": Track(policy=DisabledPolicy())}

    @property
    def name(self) -> str:
        return self._name

    @name.setter
    def name(self, val: str) -> None:
        self._name = val


class DummyChain:
    def __init__(self, val: int = 0):
        self.val = val

    @classmethod
    def history_spec(cls) -> dict[str, Track]:
        snap = FieldSnapshotCommand.for_fields("val")
        return {
            "add": Track(snap, ChainPolicy()),
            "multiply": Track(snap, ChainPolicy()),
        }

    def add(self, amount: int) -> DummyChain:
        self.val += amount
        return self

    def multiply(self, factor: int) -> DummyChain:
        self.val *= factor
        return self


class DummyService:
    def __init__(self, target: DummyEntity):
        self.target = target

    @classmethod
    def history_spec(cls) -> dict[str, Track]:
        return {"*": Track(policy=AtomicPolicy())}

    def double_value(self) -> None:
        self.target.value = self.target.value * 2

    def complex_operation(self, sub_service: DummyService) -> None:
        self.double_value()
        sub_service.double_value()
        self.target.name = "Processed"

    def failing_operation(self) -> None:
        self.target.value = 999
        raise RuntimeError("Operation aborted")


@pytest.fixture
def history() -> GlobalHistory:
    return GlobalHistory()


def test_history_proxy_tracks_property_setter(history):
    """Valida que HistoryProxy intercepta property com setter e suporta Undo e Redo."""
    entity = DummyEntity(name="Initial")
    proxy = ProxyRegistry(history).get_or_create(entity)

    proxy.name = "Updated"

    assert entity.name == "Updated"
    assert len(history._undo_stack) == 1

    history.undo()
    assert entity.name == "Initial"

    history.redo()
    assert entity.name == "Updated"


def test_history_proxy_disabled_spec_attribute_bypasses_history(history):
    """Valida que atributo marcado com DisabledPolicy em history_spec nao gera historico."""
    entity = DummyEntity()
    proxy = ProxyRegistry(history).get_or_create(entity)

    proxy.untracked = "modified"

    assert entity.untracked == "modified"
    assert history.undo_empty()


def test_history_proxy_noop_does_not_pollute_history(history):
    """Valida que atribuir o mesmo valor nao gera comando na pilha de undo."""
    entity = DummyEntity(name="Same")
    proxy = ProxyRegistry(history).get_or_create(entity)

    proxy.name = "Same"

    assert history.undo_empty()


def test_chain_policy_single_line_chaining_creates_single_sealed_command(history):
    """Valida que chamadas fluentes encadeadas geram exatamente 1 comando ja selado."""
    chain = DummyChain(val=10)
    proxy = ProxyRegistry(history).get_or_create(chain)

    proxy.add(5).multiply(2)

    assert chain.val == 30
    assert len(history._undo_stack) == 1
    assert history._undo_stack[0].is_sealed is True

    history.undo()
    assert chain.val == 10

    history.redo()
    assert chain.val == 30


def test_chain_policy_passive_read_does_not_touch_history(history):
    """Valida que leitura passiva em objeto fluente nao dispara acoes no historico."""
    chain = DummyChain(val=42)
    proxy = ProxyRegistry(history).get_or_create(chain)

    _ = proxy.val

    assert history.undo_empty()


def test_atomic_service_wraps_public_methods_in_single_macro(history):
    """Valida que servico com wildcard AtomicPolicy agrupa mutacoes em 1 comando."""
    reg = ProxyRegistry(history)
    entity = DummyEntity(value=5)
    proxy_service = reg.get_or_create(DummyService(entity))

    proxy_service.double_value()

    assert entity.value == 10
    assert len(history._undo_stack) == 1

    history.undo()
    assert entity.value == 5


def test_atomic_service_nested_calls_accumulate_into_single_macro(history):
    """Valida que servicos aninhados acumulam mutacoes no mesmo macro raiz."""
    reg = ProxyRegistry(history)
    e1 = DummyEntity(name="E1", value=10)
    e2 = DummyEntity(name="E2", value=20)
    p_s1 = reg.get_or_create(DummyService(e1))
    p_s2 = reg.get_or_create(DummyService(e2))

    p_s1.complex_operation(p_s2)

    assert e1.value == 20
    assert e2.value == 40
    assert e1.name == "Processed"
    assert len(history._undo_stack) == 1

    history.undo()
    assert e1.value == 10
    assert e2.value == 20
    assert e1.name == "E1"


def test_atomic_service_rollback_on_failure(history):
    """Valida que falha em metodo atomico desfaz mutacoes parciais e descarta o macro."""
    reg = ProxyRegistry(history)
    entity = DummyEntity(value=100)
    proxy_service = reg.get_or_create(DummyService(entity))

    with pytest.raises(RuntimeError, match="Operation aborted"):
        proxy_service.failing_operation()

    assert entity.value == 100
    assert history.undo_empty()


def test_proxy_registry_identity_map_reuses_instances(history):
    """Valida que ProxyRegistry retorna a mesma instancia de proxy para o mesmo target."""
    reg = ProxyRegistry(history)
    entity = DummyEntity()

    p1 = reg.get_or_create(entity)
    p2 = reg.get_or_create(entity)

    assert p1 is p2
    assert isinstance(p1, HistoryProxy)
    assert not hasattr(entity, "_proxy")


def test_atomic_service_can_be_overridden_with_disabled_scope(history):
    """Valida que bloco with history.disabled(DummyService) sobrescreve AtomicPolicy."""
    reg = ProxyRegistry(history)
    entity = DummyEntity(value=42)
    proxy_service = reg.get_or_create(DummyService(entity))

    with history.disabled(DummyService):
        proxy_service.double_value()

    assert entity.value == 84
    assert history.undo_empty()
