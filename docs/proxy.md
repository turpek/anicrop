# Guia da Infraestrutura Reativa e Proxies (`anicrop.reactive`)

O sub-pacote `anicrop.reactive` reduz toda a camada de proxies a **apenas 2 classes base concretas** (`HistoryProxy` e `CollectionProxy`) mais um `ProxyRegistry` dinâmico guiado pelo contrato declarativo `history_spec()`.

---

## 1. Como o Proxy Funciona

1. O usuário acessa ou muta `name` no proxy.
2. O proxy consulta `resolve_history_spec(type(target))` (cacheado percorrendo `reversed(cls.__mro__)`).
3. **Não está na spec?**
   - Leitura/chamada: retorna o atributo/método original da classe real (embrulhando o retorno via `ProxyRegistry` se for outra entidade rastreável).
   - Escrita (`__setattr__`): usa o padrão `Track(AttrCommand, NormalPolicy)`.
4. **Está na spec?** Delega diretamente para `history.run(fn, cmd_cls=track.command, spec_policy=track.policy, ...)`.

O proxy não possui nenhum `if/elif` sobre tipos de política (`Atomic`, `Disabled`, `Chain`, `Forbidden`): toda a lógica de execução vive na própria `HistoryPolicy`.

---

## 2. As 2 Bases Concretas e o `ProxyRegistry`

- **`HistoryProxy[TargetT]`** (`anicrop.reactive.base`): intercepta `__getattribute__`, `__setattr__`, `__getitem__`, `__setitem__`, `__delitem__`.
- **`CollectionProxy[TargetT](HistoryProxy)`** (`anicrop.reactive.base`): adiciona `__len__`, `__iter__`, `__reversed__`, `__contains__` e `__getitem__` embrulhando os itens retornados.
- **`ProxyRegistry`** (`anicrop.reactive.registry`):
  - **Geração Dinâmica:** `ProxyRegistry.proxy_class_for(cls)` cria e cacheia `type(f"Proxy{cls.__name__}", (base,), {})` escolhendo `CollectionProxy` para coleções ou `HistoryProxy` para os demais tipos.
  - **Registro ABC Automático:** registra a classe dinâmica em todas as `ABCMeta` ancestrais da MRO, preservando `isinstance(proxy, Layer)`, `isinstance(proxy, GroupLayer)`, `isinstance(proxy, Effect)`, etc.
  - **Identity Map (`WeakValueDictionary`):** garante instância única por objeto de domínio (`layer.layout is layer.layout`), exceto em tipos fluentes (`policy.is_fluent is True`, como `Composer`), que geram um proxy com `_chain_token` novo por expressão.

---

## 3. Contrato Declarativo `history_spec()`

Classes puramente escalares (`Canvas`, `Effect`, `BlurFilter`, `EditLayer`) não precisam declarar nada. Classes com operações especiais implementam **1 método** `@classmethod def history_spec(cls) -> dict[str, Track]`:

```python
from anicrop.command import FieldSnapshotCommand, SliceCommand
from anicrop.history import AtomicPolicy, ChainPolicy, Track

class Mask(EditLayer, Effect):
    @classmethod
    def history_spec(cls) -> dict[str, Track]:
        return {"__setitem__": Track(SliceCommand)}

class Composer(ABC):
    @classmethod
    def history_spec(cls) -> dict[str, Track]:
        snap = FieldSnapshotCommand.for_fields("_distortion", "_translation", "_region")
        return {
            name: Track(snap, ChainPolicy())
            for name in (
                "rotate",
                "scale",
                "skew",
                "perspective",
                "translate",
                "add_transform",
                "copy_from",
                "pre_multiply",
            )
        }

class LayoutStrategy(ABC):
    @classmethod
    def history_spec(cls) -> dict[str, Track]:
        return {"*": Track(policy=AtomicPolicy())}
```

---

## 4. Comandos Disponíveis (`anicrop.command`)

### Genéricos Reutilizáveis
- **`AttrCommand`**: delta $O(1)$ de um ou mais atributos (com sentinela `_UNSET`, suporta `None` e `np.ndarray`).
- **`FieldSnapshotCommand.for_fields(*attrs)`**: snapshot/restore de atributos internos com cópia automática.
- **`CollectionCommand`** (e `.on_attr("_edits")`): snapshot `list(col)` e restauração in-place via `clear()` + `extend()`.
- **`SliceCommand`**: micro-snapshot de `target[key]` para `__setitem__`.
- **`MacroCommand`**: agrupa múltiplos sub-comandos em 1 unidade atômica.

### Especializados de Domínio
- **`ReparentCommand`**: comando relacional $O(1)$ de árvore para `Container` (suporta argumentos posicionais e `kwargs`, preserva `_parent_inverse` e `_transform` no Undo/Redo).
- **`ContainerOrderCommand`**: reordenação in-place (`reverse(recursive=...)`), seguro para contêineres vazios e aninhados.
- **`GeometryCommand`**: captura e restaura o `GeometryController` (`region`, `frame`, `x`, `y`).
