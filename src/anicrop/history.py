from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Protocol, TypeVar, runtime_checkable

from anicrop.command import AttrCommand, Command, MacroCommand, unwrap

T = TypeVar("T")


class HistoryPolicy(ABC):
    """Contrato único de política usado tanto em history_spec() quanto em blocos `with`."""

    overridable: bool = True
    is_fluent: bool = False

    @abstractmethod
    def execute(
        self,
        history: GlobalHistory,
        fn: Callable[[], T],
        *,
        cmd_cls: type[Command] | None,
        name: str,
        target: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        token: Any,
    ) -> T:
        pass


class NormalPolicy(HistoryPolicy):
    """Política padrão: cada mutação gera 1 comando independente selado imediatamente."""

    def execute(
        self,
        history: GlobalHistory,
        fn: Callable[[], T],
        *,
        cmd_cls: type[Command] | None,
        name: str,
        target: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        token: Any,
    ) -> T:
        if cmd_cls is None:
            return fn()
        cmd = cmd_cls.from_call(target, name, args, kwargs)
        try:
            with history.disabled():
                res = fn()
        except BaseException:
            with history.disabled():
                cmd.seal()
                cmd.undo()
            raise
        cmd.seal()
        if cmd.has_changes():
            history._push(cmd, target, name)
        return res


class DisabledPolicy(HistoryPolicy):
    """Política silenciosa: executa a operação sem gravar nada no histórico."""

    def execute(
        self,
        history: GlobalHistory,
        fn: Callable[[], T],
        *,
        cmd_cls: type[Command] | None,
        name: str,
        target: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        token: Any,
    ) -> T:
        with history.disabled():
            return fn()


class AtomicPolicy(HistoryPolicy):
    """Política atômica: agrupa sub-mutações em um único MacroCommand (1 Undo com rollback)."""

    def execute(
        self,
        history: GlobalHistory,
        fn: Callable[[], T],
        *,
        cmd_cls: type[Command] | None,
        name: str,
        target: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        token: Any,
    ) -> T:
        if cmd_cls is not None:
            return _NORMAL_POLICY.execute(
                history,
                fn,
                cmd_cls=cmd_cls,
                name=name,
                target=target,
                args=args,
                kwargs=kwargs,
                token=token,
            )
        with history.atomic(name):
            return fn()


class ForbiddenPolicy(HistoryPolicy):
    """Bloqueia mutação direta no proxy lançando AttributeError (não sobrescrevível)."""

    overridable: bool = False

    def __init__(self, message: str | None = None) -> None:
        self.message = message

    def execute(
        self,
        history: GlobalHistory,
        fn: Callable[[], T],
        *,
        cmd_cls: type[Command] | None,
        name: str,
        target: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        token: Any,
    ) -> T:
        raise AttributeError(
            self.message or f"Direct assignment to '{name}' is not supported."
        )


class _MergingPolicy(HistoryPolicy):
    """Base comum para políticas que mesclam mutações consecutivas sob um mesmo token."""

    @abstractmethod
    def should_merge(
        self, top: Command, cmd_cls: type[Command], name: str, target: Any
    ) -> bool:
        pass

    def _prepare_merge(self, top: Command, name: str) -> None:
        pass

    def execute(
        self,
        history: GlobalHistory,
        fn: Callable[[], T],
        *,
        cmd_cls: type[Command] | None,
        name: str,
        target: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        token: Any,
    ) -> T:
        if cmd_cls is None:
            return fn()

        stack, in_macro = history._target_stack(target, name)
        if (
            token is not None
            and len(stack) > 0
            and stack[-1].merge_key is token
            and self.should_merge(stack[-1], cmd_cls, name, target)
        ):
            top = stack[-1]
            rollback_cmd = cmd_cls.from_call(target, name, args, kwargs)
            self._prepare_merge(top, name)
            try:
                with history.disabled():
                    res = fn()
            except BaseException:
                with history.disabled():
                    rollback_cmd.seal()
                    rollback_cmd.undo()
                raise
            top.capture_after()
            if not top.has_changes():
                stack.pop()
            elif not in_macro:
                history._clear_redo()
            return res

        cmd = cmd_cls.from_call(target, name, args, kwargs)
        cmd.merge_key = token
        try:
            with history.disabled():
                res = fn()
        except BaseException:
            with history.disabled():
                cmd.seal()
                cmd.undo()
            raise
        cmd.seal()
        if cmd.has_changes():
            stack.append(cmd)
            if not in_macro:
                history._clear_redo()
        return res


class MergeContinuousPolicy(_MergingPolicy):
    """Mescla mutações consecutivas de mesmo nome e mesmo alvo dentro do bloco `with`."""

    def should_merge(
        self, top: Command, cmd_cls: type[Command], name: str, target: Any
    ) -> bool:
        return (
            type(top) is cmd_cls
            and top.name == name
            and top.target is unwrap(target)
        )


class GroupActionPolicy(_MergingPolicy):
    """Agrupa mutações consecutivas da mesma classe de comando no mesmo alvo."""

    def should_merge(
        self, top: Command, cmd_cls: type[Command], name: str, target: Any
    ) -> bool:
        return type(top) is cmd_cls and top.target is unwrap(target)

    def _prepare_merge(self, top: Command, name: str) -> None:
        if isinstance(top, AttrCommand):
            top.begin_attr(name)


class ChainPolicy(_MergingPolicy):
    """Mescla chamadas encadeadas da mesma expressão fluente via chain_token (sem __del__)."""

    is_fluent: bool = True

    def should_merge(
        self, top: Command, cmd_cls: type[Command], name: str, target: Any
    ) -> bool:
        return type(top) is cmd_cls


_NORMAL_POLICY = NormalPolicy()


@dataclass(frozen=True, slots=True)
class Track:
    """Descritor declarativo usado em history_spec() para membros fora do padrão."""

    command: type[Command] | None = None
    policy: HistoryPolicy | None = None


@runtime_checkable
class Trackable(Protocol):
    """Protocolo estrutural para classes que declaram regras não-padrão de histórico."""

    @classmethod
    def history_spec(cls) -> dict[str, Track]:
        ...


@dataclass(slots=True)
class PolicyScope:
    """Regra temporária de política ativa durante um bloco `with`."""

    policy: HistoryPolicy
    target: Any = None
    member: str | None = None
    token: Any = None
    macro: MacroCommand | None = None
    macro_attached: bool = False

    def is_global(self) -> bool:
        return self.target is None and self.member is None

    def matches(self, target: Any, member: str | None) -> bool:
        if self.target is not None:
            raw = unwrap(target)
            if isinstance(self.target, type):
                if not isinstance(raw, self.target):
                    return False
            elif raw is not unwrap(self.target):
                return False
        if self.member is not None and self.member != member:
            return False
        return True


class GlobalHistory:
    """Motor central de Undo/Redo com políticas configuráveis por escopo via blocos `with`."""

    def __init__(self, max_history: int | None = None) -> None:
        self._undo_stack: deque[Command] = deque(maxlen=max_history)
        self._redo_stack: deque[Command] = deque(maxlen=max_history)
        self._default_policy: HistoryPolicy = _NORMAL_POLICY
        self._scopes: list[PolicyScope] = []

    @property
    def is_active(self) -> bool:
        for scope in reversed(self._scopes):
            if scope.is_global():
                return not isinstance(scope.policy, DisabledPolicy)
        return not isinstance(self._default_policy, DisabledPolicy)

    def _clear_redo(self) -> None:
        self._redo_stack.clear()

    def _target_stack(self, target: Any, name: str) -> tuple[Any, bool]:
        for scope in reversed(self._scopes):
            if scope.macro is not None and scope.matches(target, name):
                if not scope.macro_attached:
                    self._undo_stack.append(scope.macro)
                    scope.macro_attached = True
                return scope.macro._commands, True
        return self._undo_stack, False

    def _push(self, cmd: Command, target: Any, name: str) -> None:
        stack, in_macro = self._target_stack(target, name)
        stack.append(cmd)
        if not in_macro:
            self._clear_redo()

    def _resolve(
        self,
        target: Any,
        name: str,
        spec_policy: HistoryPolicy | None,
        chain_token: Any,
    ) -> tuple[HistoryPolicy, Any]:
        if spec_policy is not None and not spec_policy.overridable:
            return spec_policy, None
        for scope in reversed(self._scopes):
            if scope.matches(target, name):
                return scope.policy, scope.token
        if spec_policy is not None:
            return spec_policy, chain_token
        return self._default_policy, chain_token

    def run(
        self,
        fn: Callable[[], T],
        *,
        cmd_cls: type[Command] | None,
        spec_policy: HistoryPolicy | None,
        name: str,
        target: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
        chain_token: Any = None,
    ) -> T:
        """Executa uma operação aplicando a política efetiva (with > history_spec > padrão)."""
        policy, token = self._resolve(target, name, spec_policy, chain_token)
        return policy.execute(
            self,
            fn,
            cmd_cls=cmd_cls,
            name=name,
            target=target,
            args=args,
            kwargs=kwargs or {},
            token=token,
        )

    def undo(self) -> None:
        if not self._undo_stack:
            raise IndexError("Undo stack is empty")
        cmd = self._undo_stack.pop()
        with self.disabled():
            cmd.undo()
        self._redo_stack.append(cmd)

    def redo(self) -> None:
        if not self._redo_stack:
            raise IndexError("Redo stack is empty")
        cmd = self._redo_stack.pop()
        with self.disabled():
            cmd.execute()
        self._undo_stack.append(cmd)

    def undo_empty(self) -> bool:
        return len(self._undo_stack) == 0

    def redo_empty(self) -> bool:
        return len(self._redo_stack) == 0

    @contextmanager
    def use_policy(
        self,
        policy: HistoryPolicy,
        target: Any = None,
        member: str | None = None,
    ):
        """Aplica `policy` no escopo informado (global, classe/MRO, instância ou membro)."""
        self._scopes.append(
            PolicyScope(policy=policy, target=target, member=member, token=object())
        )
        try:
            yield
        finally:
            self._scopes.pop()

    def _is_disabled_for(self, target: Any, member: str | None) -> bool:
        for scope in reversed(self._scopes):
            if scope.is_global() or (scope.target == target and scope.member == member):
                return isinstance(scope.policy, DisabledPolicy)
        return isinstance(self._default_policy, DisabledPolicy)

    def _has_active_atomic(self, target: Any, member: str | None) -> bool:
        for scope in reversed(self._scopes):
            if scope.macro is not None:
                if scope.is_global():
                    return True
                if scope.target == target and scope.member == member:
                    return True
        return False

    @contextmanager
    def atomic(
        self,
        name: str = "Atomic",
        target: Any = None,
        member: str | None = None,
    ):
        """Contexto atômico reentrante que agrupa mutações em um MacroCommand com rollback."""
        if self._is_disabled_for(target, member) or self._has_active_atomic(
            target, member
        ):
            yield None
            return

        macro = MacroCommand(name)
        attach_now = target is None and member is None
        if attach_now:
            self._undo_stack.append(macro)

        scope = PolicyScope(
            policy=AtomicPolicy(),
            target=target,
            member=member,
            token=object(),
            macro=macro,
            macro_attached=attach_now,
        )
        self._scopes.append(scope)
        try:
            yield macro
        except BaseException:
            with self.disabled():
                while macro._commands:
                    macro._commands.pop().undo()
            if scope.macro_attached:
                try:
                    self._undo_stack.remove(macro)
                except ValueError:
                    pass
            raise
        finally:
            self._scopes.pop()
            if scope.macro_attached:
                macro.seal()
                if not macro.has_changes():
                    try:
                        self._undo_stack.remove(macro)
                    except ValueError:
                        pass
                elif not any(s.macro is not None for s in self._scopes):
                    self._clear_redo()

    @contextmanager
    def transaction(
        self,
        name: str | None = None,
        target: Any = None,
        member: str | None = None,
    ):
        """Se `name` for informado, executa atomicamente; caso contrário usa NormalPolicy."""
        if name is not None:
            with self.atomic(name, target=target, member=member) as macro:
                yield macro
        else:
            with self.use_policy(_NORMAL_POLICY, target=target, member=member):
                yield

    @contextmanager
    def normal(self, target: Any = None, member: str | None = None):
        with self.use_policy(_NORMAL_POLICY, target=target, member=member):
            yield

    @contextmanager
    def merge_continuous(self, target: Any = None, member: str | None = None):
        with self.use_policy(MergeContinuousPolicy(), target=target, member=member):
            yield

    @contextmanager
    def group_action(self, target: Any = None, member: str | None = None):
        with self.use_policy(GroupActionPolicy(), target=target, member=member):
            yield

    @contextmanager
    def chain(self, target: Any = None, member: str | None = None):
        with self.use_policy(ChainPolicy(), target=target, member=member):
            yield

    @contextmanager
    def disabled(self, target: Any = None, member: str | None = None):
        with self.use_policy(DisabledPolicy(), target=target, member=member):
            yield
