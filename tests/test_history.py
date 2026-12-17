from __future__ import annotations

import pytest

from anicrop.command import AttrCommand, FieldSnapshotCommand
from anicrop.history import GlobalHistory


class DummyTarget:
    def __init__(self, state: int = 0, label: str = "init"):
        self.state = state
        self.label = label


@pytest.fixture
def history() -> GlobalHistory:
    return GlobalHistory()


def run_attr(history: GlobalHistory, target: DummyTarget, name: str, value: object) -> None:
    history.run(
        lambda: setattr(target, name, value),
        cmd_cls=AttrCommand,
        spec_policy=None,
        name=name,
        target=target,
        args=(value,),
    )


def test_global_history_starts_empty(history):
    """Valida que um GlobalHistory recem-criado inicia com pilhas de undo e redo vazias."""
    assert history.undo_empty()
    assert history.redo_empty()
    assert history.is_active is True


def test_global_history_undo_and_redo_empty_raises(history):
    """Valida que undo e redo em pilhas vazias lancam IndexError."""
    with pytest.raises(IndexError, match="Undo stack is empty"):
        history.undo()
    with pytest.raises(IndexError, match="Redo stack is empty"):
        history.redo()


def test_global_history_run_undo_redo_cycle(history):
    """Valida ciclo completo de gravacao via run, undo e redo em GlobalHistory."""
    target = DummyTarget(state=0)

    run_attr(history, target, "state", 42)
    assert target.state == 42
    assert not history.undo_empty()
    assert history.redo_empty()

    history.undo()
    assert target.state == 0
    assert history.undo_empty()
    assert not history.redo_empty()

    history.redo()
    assert target.state == 42
    assert not history.undo_empty()
    assert history.redo_empty()


def test_global_history_new_action_clears_redo_stack(history):
    """Valida que uma nova mutacao apos undo limpa a pilha de redo."""
    target = DummyTarget(state=0)

    run_attr(history, target, "state", 10)
    history.undo()
    assert not history.redo_empty()

    run_attr(history, target, "state", 20)
    assert history.redo_empty()


def test_global_history_noop_preserves_redo_stack(history):
    """Valida que uma operacao sem mudanca real nao limpa a pilha de redo."""
    target = DummyTarget(state=0)

    run_attr(history, target, "state", 10)
    history.undo()
    assert not history.redo_empty()

    run_attr(history, target, "state", 0)
    assert history.undo_empty()
    assert not history.redo_empty()

    history.redo()
    assert target.state == 10


@pytest.mark.parametrize(
    "context_name, expected_size",
    [
        pytest.param("transaction", 5, id="transaction"),
        pytest.param("normal", 5, id="normal"),
        pytest.param("atomic", 1, id="atomic"),
        pytest.param("merge_continuous", 4, id="merge_continuous"),
        pytest.param("group_action", 3, id="group_action"),
        pytest.param("disabled", 0, id="disabled"),
    ],
)
def test_global_history_context_modes(history, context_name, expected_size):
    """Valida o numero de comandos gravados em cada politica de contexto do GlobalHistory."""
    t1 = DummyTarget(state=0, label="a")
    t2 = DummyTarget(state=0, label="b")
    ctx_factory = getattr(history, context_name)
    state_cmd = FieldSnapshotCommand.for_fields("state", "label")

    with ctx_factory():
        history.run(
            lambda: setattr(t1, "state", 1),
            cmd_cls=AttrCommand,
            spec_policy=None,
            name="state",
            target=t1,
        )
        history.run(
            lambda: setattr(t1, "state", 2),
            cmd_cls=AttrCommand,
            spec_policy=None,
            name="state",
            target=t1,
        )
        history.run(
            lambda: setattr(t1, "label", "x"),
            cmd_cls=AttrCommand,
            spec_policy=None,
            name="label",
            target=t1,
        )
        history.run(
            lambda: setattr(t2, "state", 1),
            cmd_cls=state_cmd,
            spec_policy=None,
            name="state",
            target=t2,
        )
        history.run(
            lambda: setattr(t1, "state", 4),
            cmd_cls=AttrCommand,
            spec_policy=None,
            name="state",
            target=t1,
        )

    assert len(history._undo_stack) == expected_size
    assert history.is_active is True


def test_history_atomic_nested_accumulates_into_single_macro(history):
    """Valida que chamadas aninhadas a atomic acumulam comandos no macro raiz."""
    target = DummyTarget(state=0)

    with history.atomic("parent_op"):
        run_attr(history, target, "state", 1)
        with history.atomic("child_op"):
            run_attr(history, target, "state", 2)
        run_attr(history, target, "state", 3)

    assert len(history._undo_stack) == 1
    history.undo()
    assert target.state == 0


def test_history_atomic_rollback_on_exception(history):
    """Valida que uma excecao em atomic desfaz acoes registradas e descarta o macro."""
    target = DummyTarget(state=0)
    run_attr(history, target, "state", 100)

    with pytest.raises(RuntimeError, match="Failure in atomic operation"):
        with history.atomic("failing_op"):
            run_attr(history, target, "state", 200)
            raise RuntimeError("Failure in atomic operation")

    assert target.state == 100
    assert len(history._undo_stack) == 1


def test_history_disabled_within_atomic_ignores_inner_actions(history):
    """Valida que history.disabled interno a atomic ignora mutacoes sem fechar o macro."""
    target = DummyTarget(state=0)

    with history.atomic("macro_op"):
        run_attr(history, target, "state", 1)
        with history.disabled():
            run_attr(history, target, "state", 999)
        run_attr(history, target, "state", 2)

    assert len(history._undo_stack) == 1
    assert len(history._undo_stack[0]._commands) == 2
    history.undo()
    assert target.state == 0
