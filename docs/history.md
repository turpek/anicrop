# Guia do Sistema de Histórico (`anicrop.history`)

O módulo `anicrop.history` implementa o motor central de histórico (Undo/Redo) da biblioteca `anicrop`, unificando políticas de execução (`HistoryPolicy`), contrato declarativo (`Track` / `history_spec`) e overrides temporários por escopo via blocos `with`.

---

## 1. Arquitetura Unificada (Zero Ciclos)

```text
command.py  (Command + 5 genéricos + 3 especialistas; zero imports de domínio)
      ▲
history.py  (HistoryPolicy + políticas + Track + PolicyScope + GlobalHistory.run)
      ▲
Domínio     (no máximo 1 método history_spec() para o que foge do padrão)
      ▲
reactive/   (HistoryProxy + CollectionProxy + ProxyRegistry dinâmico via MRO)
```

### Princípios de Design:
- **Um único conceito de política (`HistoryPolicy`):** a mesma política usada declarativamente em `history_spec()` é a mesma passada em blocos `with history.use_policy(...)` — sem enums duplicados nem cadeias de `if/elif`.
- **Selamento Imediato (`GlobalHistory.run`):** todo comando é selado imediatamente após a mutação, descartado em caso de no-op ou exceção, e não depende de `__del__`.
- **`undo_empty()` e `redo_empty()` 100% puros:** apenas inspecionam as pilhas, sem efeito colateral.
- **Classes escalares = 0 código de histórico:** `Canvas`, `Effect`, `BlurFilter`, `EditLayer` (e novos efeitos) são rastreados automaticamente em `__setattr__` via `AttrCommand` + `NormalPolicy`.

---

## 2. Políticas (`HistoryPolicy`)

Todas herdam de `HistoryPolicy` e implementam `execute(history, fn, *, cmd_cls, name, target, args, kwargs, token)`:

| Política | Comportamento | Cenário Típico |
| :--- | :--- | :--- |
| `NormalPolicy` | Cada mutação gera 1 comando independente selado imediatamente. | Padrão global (`layer.opacity = 0.5`, `layer.name = "A"`). |
| `AtomicPolicy` | Agrupa sub-mutações em um único `MacroCommand` (1 Undo, reentrante, rollback em exceção). | `Layout`, `Content`, `Combine`, `Container.clear()`, lotes via `with history.atomic(...)`. |
| `ChainPolicy` | Mescla chamadas da mesma expressão fluente via `_chain_token` (selamento imediato, sem `__del__`). | `layer.transform.rotate(45).scale(2, 2).translate(10, 0)`. |
| `MergeContinuousPolicy` | Mescla mutações consecutivas de mesmo nome e mesmo alvo dentro do bloco `with`. | Sliders interativos, ajustes contínuos. |
| `GroupActionPolicy` | Agrupa mutações consecutivas da mesma classe de comando no mesmo alvo dentro do bloco `with`. | Alterações em lote no mesmo objeto. |
| `DisabledPolicy` | Executa a operação sem gravar no histórico. | Mutações voláteis, pré-visualizações, execução de `undo()` / `redo()`. |
| `ForbiddenPolicy` | Lança `AttributeError` ao tentar mutar diretamente no proxy (`overridable = False`). | Bloqueio de atribuição direta em `layer.parent = ...`. |

---

## 3. Configuração de Políticas via Bloco `with` (Global, Classe, Objeto ou Membro)

Todos os context managers de `GlobalHistory` aceitam `(target=None, member=None)`:
- `with history.use_policy(policy, target=None, member=None):`
- `with history.normal(target=None, member=None):`
- `with history.merge_continuous(target=None, member=None):`
- `with history.group_action(target=None, member=None):`
- `with history.chain(target=None, member=None):`
- `with history.disabled(target=None, member=None):`
- `with history.atomic(name="Atomic", target=None, member=None):`
- `with history.transaction(name=None, target=None, member=None):`

### Precedência
1. **Blocos `with` ativos** (do mais interno para o mais externo): o primeiro cujo `(target, member)` casar vence (`target=None` casa tudo; classe casa via `isinstance`/MRO; instância casa por identidade `is` desempacotando proxies).
2. **Política do `history_spec()`** da classe (resolvida via MRO).
3. **Política padrão global** (`NormalPolicy`).

### Exemplos

```python
from anicrop.container import BaseLayer
from anicrop.content import LayerContentStrategy
from anicrop.interfaces.layout import LayoutStrategy
from anicrop.layer import Layer
from anicrop.mask import Mask
from anicrop.transform import Composer

# Global (todos)
with doc.history.merge_continuous():
    layer.opacity = 0.8
    layer.opacity = 0.5

# Por classe (vale para Layer e GroupLayer via MRO)
with doc.history.merge_continuous(BaseLayer):
    layer.opacity = 0.7
    layer.opacity = 0.3

# Por atributo ou método específico
with doc.history.merge_continuous(Layer, "opacity"):
    layer.opacity = 0.8
    layer.opacity = 0.4  # mescla no mesmo passo
    layer.name = "Novo"  # grava separado

with doc.history.disabled(Mask, "__setitem__"):
    layer.mask[0:10, 0:10] = 0  # ignorado
    layer.mask.visible = False  # gravado normalmente

# Por objeto específico (instância)
with doc.history.disabled(layer_1):
    layer_1.opacity = 0.2  # ignorado só para layer_1
    layer_2.opacity = 0.2  # gravado normalmente

# Sobrescrever políticas padrão de history_spec()
with doc.history.normal(Composer):
    layer.transform.translate(10, 0).translate(0, 20)  # 2 passos separados

with doc.history.disabled(LayoutStrategy):
    layer.layout.align(doc.canvas.region, 1.0, 1.0)    # sem gravar

with doc.history.normal(LayerContentStrategy, "crop"):
    layer.content.crop((5, 5, 10, 10))                 # passos separados

# Política customizada
with doc.history.use_policy(MinhaHistoryPolicy(), Layer, "opacity"):
    layer.opacity = 0.5
```
