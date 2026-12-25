from __future__ import annotations

import gc
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from anicrop.cache import (
    CachedGroupView,
    CachedLayerView,
    LayerCache,
    LayerFrameState,
    is_cacheable_effect,
    snapshot_edit,
    snapshot_effect,
    wrap_background,
)
from anicrop.canvas import Canvas
from anicrop.container import GroupLayer
from anicrop.edit_layer import EditLayer
from anicrop.effect import BoundEffect, Effect
from anicrop.enums import BlendMode, ImageFormat, InterpMode
from anicrop.filter import BlurFilter
from anicrop.image import Image
from anicrop.layer import Layer
from anicrop.mask import Mask
from anicrop.render import CanvasRender, ViewportRender
from anicrop.spatial import Region
from anicrop.transform import (
    create_pivot_transform_rel,
    mat_rotation,
    mat_translation,
)
from anicrop.viewport import Viewport


def make_img(
    w: int = 40,
    h: int = 40,
    color: tuple[int, int, int, int] = (255, 0, 0, 255),
    fmt: ImageFormat = ImageFormat.RGBA,
) -> Image:
    img_data = np.zeros((h, w, fmt.channels), dtype=np.uint8)
    img_data[:] = color
    return Image(img_data, fmt)


def test_snapshot_edit_extrai_primitivos_do_edit():
    """Valida se snapshot_edit extrai weakref e dicionario com visibilidade e modo de mesclagem do edit."""
    layer = Layer(make_img(10, 10))
    edit = layer.edits[0]
    snap = snapshot_edit(edit)

    assert snap[0]() is edit
    assert snap[1]["visible"] is True
    assert snap[1]["blend_mode"] == edit.blend_mode


def test_layer_cache_wrap_does_not_mutate_original_layer():
    """Valida que cache.wrap retorna CachedLayerView sem alterar atributos da Layer real."""
    layer = Layer(make_img(20, 20))
    cache = LayerCache()
    cache.register(layer)

    orig_bg = layer.background
    orig_edits = layer._edits
    orig_effects = layer._effects

    view = cache.wrap(layer)

    assert isinstance(view, CachedLayerView)
    assert view.background != orig_bg
    assert layer.background == orig_bg
    assert layer._edits is orig_edits
    assert layer._effects is orig_effects
    assert "background" not in layer.__dict__


def test_two_layer_caches_isolate_views_on_same_layer():
    """Valida que dois LayerCache distintos criam views independentes para a mesma Layer."""
    layer = Layer(make_img(40, 40, (255, 0, 0, 255)))
    cache_a = LayerCache()
    cache_b = LayerCache()
    cache_a.register(layer)
    cache_b.register(layer)

    renderer = CanvasRender()
    canvas = Canvas(layer.global_region)

    out_a = renderer.render_scene([layer], canvas, cache=cache_a)
    out_b = renderer.render_scene([layer], canvas, cache=cache_b)

    state_a = cache_a.get_state(layer)
    state_b = cache_b.get_state(layer)
    assert state_a is not None and state_b is not None
    assert state_a.baked_warp is not None
    assert state_b.baked_warp is not None
    assert state_a.baked_warp is not state_b.baked_warp
    assert np.array_equal(out_a[...], out_b[...])
    assert "background" not in layer.__dict__


def test_wrap_background_retorna_baked_warp_e_incrementa_contador():
    """Valida se wrap_background entrega baked_warp e incrementa background_calls quando o bake existe."""
    status = LayerFrameState()
    baked = Image.new((20, 20), ImageFormat.RGBA)
    status.baked_warp = baked

    mock_orig = MagicMock()
    wrapped = wrap_background(status, mock_orig)
    result = wrapped((20, 20), ImageFormat.RGBA)

    assert result is baked
    assert status.background_calls == 1
    mock_orig.assert_not_called()


def test_wrap_background_delega_para_original_quando_sem_bake():
    """Valida se wrap_background cria e armazena baked_warp via funcao original quando for None."""
    status = LayerFrameState()
    fallback_img = Image.new((30, 30), ImageFormat.RGBA)
    mock_orig = MagicMock(return_value=fallback_img)

    wrapped = wrap_background(status, mock_orig)
    result = wrapped((30, 30), ImageFormat.RGBA, dtype=np.uint8)

    assert result is fallback_img
    assert status.baked_warp is fallback_img
    assert status.background_calls == 1
    mock_orig.assert_called_once_with((30, 30), ImageFormat.RGBA, dtype=np.uint8)


def test_layer_cache_register_and_unregister():
    """Valida se register armazena estado no cache e unregister limpa o registro."""
    layer = Layer(make_img(30, 30))
    cache = LayerCache()

    cache.register(layer)
    assert cache.get_state(layer) is not None
    assert isinstance(cache.wrap(layer), CachedLayerView)

    cache.unregister(layer)
    assert cache.get_state(layer) is None
    assert cache.wrap(layer) is layer


def test_layer_cache_register_container_recursively():
    """Valida se register em um GroupLayer registra recursivamente todas as camadas filhas."""
    layer1 = Layer(make_img(20, 20))
    layer2 = Layer(make_img(20, 20))
    group = GroupLayer()
    group.append(layer1)
    group.append(layer2)
    cache = LayerCache()

    cache.register(group)
    assert cache.get_state(layer1) is not None
    assert cache.get_state(layer2) is not None

    cache.unregister(group)
    assert cache.get_state(layer1) is None
    assert cache.get_state(layer2) is None


def test_layer_cache_is_dirty_states():
    """Valida o ciclo de dirty quando a camada nao esta assada ou quando a matriz e alterada."""
    layer = Layer(make_img(30, 30))
    cache = LayerCache()

    assert cache.is_dirty(layer) is True

    cache.register(layer)
    assert cache.is_dirty(layer) is True

    cache.set_baked(layer, make_img(30, 30))
    assert cache.is_dirty(layer) is False

    layer.transform.translate(10, 5)
    assert cache.is_dirty(layer) is False

    layer.transform.rotate(15)
    assert cache.is_dirty(layer) is True

    cache.set_baked(layer, make_img(30, 30))
    assert cache.is_dirty(layer) is False

    layer.add_edit(make_img(10, 10), Region.from_size(10, 10))
    assert cache.is_dirty(layer) is True


def test_layer_cache_set_baked_injection():
    """Valida a injecao direta de buffer pré-assado com sincronizacao de matriz."""
    layer = Layer(make_img(30, 30))
    cache = LayerCache()
    baked = make_img(30, 30, (0, 255, 0, 255))

    cache.set_baked(layer, baked)
    status = cache.get_state(layer)

    assert status is not None
    assert status.baked_warp is baked
    assert status.baked_effects is None
    assert status.matrix is not None
    assert np.allclose(status.matrix, layer.matrix)


def test_layer_cache_scope_swaps_and_restores_deltas():
    """Valida se o escopo troca os edits da camada por deltas durante o render e restaura ao sair."""
    layer = Layer(make_img(40, 40))
    cache = LayerCache()
    cache.register(layer)

    renderer = CanvasRender()
    canvas = Canvas(layer.global_region)

    # 1. Render inicial: estabelece baked_warp
    renderer.render_scene([layer], canvas, cache=cache)
    status = cache.get_state(layer)
    assert status is not None
    assert status.baked_warp is not None
    assert len(layer.edits) == 1

    # 2. Adiciona um novo retalho (delta)
    patch_img = make_img(20, 20, (0, 0, 255, 255))
    layer.add_edit(patch_img, Region.from_size(20, 20))
    assert len(layer.edits) == 2

    # 3. A view expoe apenas o delta enquanto a Layer original preserva todos os edits
    view = cache.wrap(layer)
    assert isinstance(view, CachedLayerView)
    assert len(view.edits) == 1
    assert len(layer.edits) == 2


def test_layer_cache_render_incremental_matches_clean_render():
    """Valida se a renderizacao incremental com cache produz o mesmo resultado de uma renderizacao direta."""
    layer_cached = Layer(make_img(40, 40, (10, 10, 10, 255)))
    layer_clean = Layer(make_img(40, 40, (10, 10, 10, 255)))
    cache = LayerCache()
    cache.register(layer_cached)

    renderer = CanvasRender()
    canvas_cached = Canvas(layer_cached.global_region)
    canvas_clean = Canvas(layer_clean.global_region)

    # Frame 1: Base renderizada
    renderer.render_scene([layer_cached], canvas_cached, cache=cache)
    renderer.render_scene([layer_clean], canvas_clean)

    # Frame 2: Adiciona edit incremental
    patch = make_img(15, 15, (200, 50, 50, 255))
    layer_cached.add_edit(patch, Region.from_size(15, 15))
    layer_clean.add_edit(patch, Region.from_size(15, 15))

    out_cached = renderer.render_scene([layer_cached], canvas_cached, cache=cache)
    out_clean = renderer.render_scene([layer_clean], canvas_clean)

    status = cache.get_state(layer_cached)
    assert status is not None
    assert status.background_calls >= 1
    assert np.array_equal(out_cached[...], out_clean[...])


def test_layer_cache_with_effects_and_mask_preserves_baked_warp():
    """Valida se o baked_warp permanece intacto quando ha efeitos e modulacao por mascara."""
    layer = Layer(make_img(40, 40, (255, 255, 255, 255)))
    blur = BlurFilter(radius=2.0)
    layer.effects.add(blur)

    mask_img = make_img(40, 40, (128, 128, 128, 255))
    layer.set_mask(mask_img, Region.from_size(40, 40))

    cache = LayerCache()
    cache.register(layer)

    renderer = CanvasRender()
    canvas = Canvas(layer.global_region)

    # Renderiza com cache (frio e quente) e compara com render limpo
    out_cold = renderer.render_scene([layer], canvas, cache=cache)
    out_warm = renderer.render_scene([layer], canvas, cache=cache)
    out_clean = renderer.render_scene([layer], canvas)
    status = cache.get_state(layer)

    # Full-bake includes the 6px blur padding around the 40x40 layer (52x52 total)
    assert status is not None
    assert status.baked_warp is not None
    assert status.baked_effects is not None
    assert status.baked_warp.size == (52, 52)
    assert np.all(status.baked_warp[...][6:46, 6:46, 3] == 128)
    np.testing.assert_array_equal(out_cold[...], out_warm[...])

    # Unclipped ground truth matches the cached render bit-for-bit
    unclipped_canvas = Canvas(Region.from_rect(-6, -6, 52, 52))
    out_gt = renderer.render_scene([layer], unclipped_canvas)[6:46, 6:46]
    np.testing.assert_array_equal(out_cold[...], out_gt)
    assert not np.array_equal(out_clean[...], out_gt)

    # Mutar a mascara invalida o cache e re-renderiza batendo com o ground truth
    layer.mask[...] = 255
    assert cache.is_dirty(layer) is True
    out_after = renderer.render_scene([layer], canvas, cache=cache)
    out_after_gt = renderer.render_scene([layer], unclipped_canvas)[6:46, 6:46]
    np.testing.assert_array_equal(out_after[...], out_after_gt)


class CountingDynamicEffect(Effect):
    def __init__(self) -> None:
        super().__init__(name="CountingDynamicEffect")
        self.apply_count = 0

    def get_padding(self) -> tuple[int, int, int, int]:
        return (0, 0, 0, 0)

    def merge(self, other: Effect, matrix: np.ndarray) -> Effect | None:
        return None

    def apply(self, image: Image, matrix: np.ndarray) -> Image:
        self.apply_count += 1
        return image


class CountingStaticEffect(Effect):
    def __init__(self) -> None:
        super().__init__(name="CountingStaticEffect")
        self.apply_count = 0

    def cache_state(self) -> dict[str, Any]:
        return {"visible": self.visible}

    def get_padding(self) -> tuple[int, int, int, int]:
        return (0, 0, 0, 0)

    def merge(self, other: Effect, matrix: np.ndarray) -> Effect | None:
        return None

    def apply(self, image: Image, matrix: np.ndarray) -> Image:
        self.apply_count += 1
        return image


def test_layer_cache_runs_dynamic_effect_every_frame():
    """Valida se efeito dinamico nao-cacheavel eh reexecutado a cada frame enquanto baked_warp permanece em cache."""
    layer = Layer(make_img(40, 40))
    dyn_effect = CountingDynamicEffect()
    layer.effects.add(dyn_effect)

    cache = LayerCache()
    cache.register(layer)

    renderer = CanvasRender()
    canvas = Canvas(layer.global_region)

    renderer.render_scene([layer], canvas, cache=cache)
    assert dyn_effect.apply_count == 1
    status = cache.get_state(layer)
    assert status is not None
    assert status.baked_warp is not None
    assert status.baked_effects is None

    renderer.render_scene([layer], canvas, cache=cache)
    assert dyn_effect.apply_count == 2
    assert status.baked_warp is not None
    assert status.baked_effects is None


def test_layer_cache_bakes_static_effects_and_executes_dynamic_effects_incrementally():
    """Valida se efeitos estaticos sao assados e apenas os dinamicos rodam nos frames subsequentes."""
    layer = Layer(make_img(40, 40))
    static_effect = CountingStaticEffect()
    dyn_effect = CountingDynamicEffect()
    layer.effects.add(static_effect)
    layer.effects.add(dyn_effect)

    cache = LayerCache()
    cache.register(layer)

    renderer = CanvasRender()
    canvas = Canvas(layer.global_region)

    renderer.render_scene([layer], canvas, cache=cache)
    assert static_effect.apply_count == 1
    assert dyn_effect.apply_count == 1
    status = cache.get_state(layer)
    assert status is not None
    assert status.baked_effects is not None

    renderer.render_scene([layer], canvas, cache=cache)
    assert static_effect.apply_count == 1
    assert dyn_effect.apply_count == 2


def test_layer_cache_recognizes_bound_dynamic_effect():
    """Valida se efeito dinamico sem Cacheable envelopado por BoundEffect eh reconhecido como dinamico."""
    layer = Layer(make_img(40, 40))
    dyn_effect = CountingDynamicEffect()
    layer.effects.add(BoundEffect.from_layer(layer, dyn_effect))

    cache = LayerCache()
    cache.register(layer)

    renderer = CanvasRender()
    canvas = Canvas(layer.global_region)

    renderer.render_scene([layer], canvas, cache=cache)
    assert dyn_effect.apply_count == 1

    renderer.render_scene([layer], canvas, cache=cache)
    assert dyn_effect.apply_count == 2


def test_layer_cache_invalidates_baked_effects_when_static_effect_visibility_changes():
    """Valida se alteracao na visibilidade de um efeito estatico invalida o baked_effects."""
    layer = Layer(make_img(40, 40))
    static_effect = CountingStaticEffect()
    layer.effects.add(static_effect)

    cache = LayerCache()
    cache.register(layer)

    renderer = CanvasRender()
    canvas = Canvas(layer.global_region)

    renderer.render_scene([layer], canvas, cache=cache)
    assert static_effect.apply_count == 1
    status = cache.get_state(layer)
    assert status is not None
    assert status.baked_effects is not None

    static_effect.visible = False
    renderer.render_scene([layer], canvas, cache=cache)
    assert static_effect.apply_count == 1
    assert status.baked_effects is None


def test_layer_cache_invalidates_baked_warp_when_base_edit_visibility_changes():
    """Valida se alteracao na visibilidade de um edit base invalida o baked_warp."""
    layer = Layer(make_img(40, 40))
    cache = LayerCache()
    cache.register(layer)

    renderer = CanvasRender()
    canvas = Canvas(layer.global_region)

    renderer.render_scene([layer], canvas, cache=cache)
    status = cache.get_state(layer)
    assert status is not None
    assert status.baked_warp is not None

    orig_warp = status.baked_warp
    layer.edits[0].visible = False
    renderer.render_scene([layer], canvas, cache=cache)
    assert status.baked_warp is not orig_warp


def test_layer_cache_activates_layer_fully_inside_effective_region():
    """Valida se camada completamente contida na effective_region recebe CachedLayerView."""
    layer = Layer(make_img(40, 40))
    cache = LayerCache()
    cache.register(layer)

    effective_region = Region.from_rect(0, 0, 100, 100)
    view = cache.wrap(layer, effective_region=effective_region)
    assert isinstance(view, CachedLayerView)


def test_layer_cache_wraps_layer_when_effective_region_alters_size():
    """Wrap layers that fit max_bake_bytes even when effective_region clips them."""
    layer = Layer(make_img(40, 40))
    cache = LayerCache()
    cache.register(layer)

    effective_region = Region.from_rect(0, 0, 20, 20)
    result = cache.wrap(layer, effective_region=effective_region)
    assert isinstance(result, CachedLayerView)


def test_layer_cache_render_patch_preserves_full_baked_warp():
    """Valida se render_patch parcial nao sobrescreve nem corrompe baked_warp gerado em render de cena inteira."""
    layer = Layer(make_img(100, 100))
    cache = LayerCache()
    cache.register(layer)
    renderer = CanvasRender()
    canvas = Canvas(layer.global_region)

    renderer.render_scene([layer], canvas, cache=cache)
    status = cache.get_state(layer)
    assert status is not None
    assert status.baked_warp is not None
    original_warp = status.baked_warp

    patch_region = Region.from_rect(0, 0, 30, 30)
    patch_result = renderer.render_patch([layer], canvas, patch_region, cache=cache)
    assert patch_result is not None
    assert patch_result.size == (30, 30)
    assert status.baked_warp is original_warp


class CustomPrivateEffect(Effect):
    def __init__(self, radius: float = 3.0, name: str = "CustomPrivate") -> None:
        super().__init__(name=name)
        self._radius = radius
        self._algo = "fast"
        self.public_val = 42

    def cache_state(self) -> dict[str, Any]:
        return {
            "visible": self.visible,
            "_radius": self._radius,
            "_algo": self._algo,
            "public_val": self.public_val,
        }

    def get_padding(self) -> tuple[int, int, int, int]:
        return (0, 0, 0, 0)

    def merge(self, other: Effect, matrix: np.ndarray) -> Effect | None:
        return None

    def _helper_method(self) -> None:
        pass

    def apply(self, image: Image, matrix: np.ndarray) -> Image:
        self._helper_method()
        _ = self._radius + self.public_val
        _ = self._algo
        return image


def test_is_cacheable_effect_identifies_cacheable_and_dynamic():
    """Valida se is_cacheable_effect reconhece corretamente classes Cacheable e efeitos dinamicos."""
    assert is_cacheable_effect(BlurFilter(5.0)) is True
    assert is_cacheable_effect(CountingStaticEffect()) is True
    assert is_cacheable_effect(CountingDynamicEffect()) is False
    assert is_cacheable_effect(BoundEffect.from_layer(Layer(make_img(10, 10)), BlurFilter(5.0))) is True
    assert is_cacheable_effect(BoundEffect.from_layer(Layer(make_img(10, 10)), CountingDynamicEffect())) is False


def test_cache_state_on_blur_filter():
    """Valida se cache_state retorna os atributos observaveis corretos do BlurFilter."""
    blur = BlurFilter(radius=(3.0, 4.0), angle=45.0, strength=0.8)
    state = blur.cache_state()
    assert state["visible"] is True
    assert state["radius_x"] == 3.0
    assert state["radius_y"] == 4.0
    assert state["angle"] == 45.0
    assert state["strength"] == 0.8


def test_cache_state_on_bound_effect_includes_inner_effect_and_matrix():
    """Valida se cache_state do BoundEffect extrai matrix como bytes e estado do efeito interno."""
    mat = np.eye(3, dtype=np.float32)
    blur = BlurFilter(5.0)
    bound = BoundEffect(blur, mat)
    state = bound.cache_state()
    assert state["matrix"] == mat.tobytes()
    assert state["effect"]["radius_x"] == 5.0


def test_snapshot_effect_converts_numpy_array_to_bytes():
    """Valida se snapshot_effect serializa matrizes numpy para bytes para comparacao rapida."""
    mat = np.eye(3, dtype=np.float32)
    blur = BlurFilter(5.0)
    bound = BoundEffect(blur, mat)
    snapshot = snapshot_effect(bound)
    assert snapshot[1]["matrix"] == mat.tobytes()


def test_layer_cache_invalidates_baked_effects_when_filter_parameter_mutated():
    """Valida se alteracao direta em parametro de BlurFilter invalida baked_effects no proximo frame."""
    layer = Layer(make_img(40, 40))
    blur = BlurFilter(5.0)
    layer.effects.add(blur)
    cache = LayerCache()
    cache.register(layer)
    renderer = CanvasRender()
    canvas = Canvas(layer.global_region)

    renderer.render_scene([layer], canvas, cache=cache)
    status = cache.get_state(layer)
    assert status is not None
    assert status.baked_effects is not None
    first_baked = status.baked_effects

    blur.radius_x = 12.0
    renderer.render_scene([layer], canvas, cache=cache)
    assert status.baked_effects is not first_baked


def test_layer_cache_invalidates_baked_effects_when_bound_effect_inner_effect_mutated():
    """Valida se mutacao no efeito interno de um BoundEffect invalida baked_effects no cache."""
    layer = Layer(make_img(40, 40))
    blur = BlurFilter(5.0)
    layer.effects.add(BoundEffect.from_layer(layer, blur))
    cache = LayerCache()
    cache.register(layer)
    renderer = CanvasRender()
    canvas = Canvas(layer.global_region)

    renderer.render_scene([layer], canvas, cache=cache)
    status = cache.get_state(layer)
    assert status is not None
    assert status.baked_effects is not None
    first_baked = status.baked_effects

    blur.radius_x = 15.0
    renderer.render_scene([layer], canvas, cache=cache)
    assert status.baked_effects is not first_baked


def test_layer_cache_invalidates_baked_effects_when_custom_effect_private_attr_mutated():
    """Valida se mutacao em atributo privado de efeito customizado invalida baked_effects no cache."""
    layer = Layer(make_img(40, 40))
    eff = CustomPrivateEffect(radius=2.0)
    layer.effects.add(eff)
    cache = LayerCache()
    cache.register(layer)
    renderer = CanvasRender()
    canvas = Canvas(layer.global_region)

    renderer.render_scene([layer], canvas, cache=cache)
    status = cache.get_state(layer)
    assert status is not None
    assert status.baked_effects is not None
    first_baked = status.baked_effects

    eff._radius = 9.0
    renderer.render_scene([layer], canvas, cache=cache)
    assert status.baked_effects is not first_baked


def test_layer_cache_preserves_baked_effects_when_no_parameters_mutated():
    """Valida se baked_effects e preservado intacto entre frames quando nenhum parametro e alterado."""
    layer = Layer(make_img(40, 40))
    blur = BlurFilter(5.0)
    layer.effects.add(blur)
    cache = LayerCache()
    cache.register(layer)
    renderer = CanvasRender()
    canvas = Canvas(layer.global_region)

    renderer.render_scene([layer], canvas, cache=cache)
    status = cache.get_state(layer)
    assert status is not None
    assert status.baked_effects is not None
    first_baked = status.baked_effects

    renderer.render_scene([layer], canvas, cache=cache)
    assert status.baked_effects is first_baked


def test_layer_cache_clears_discarded_layers_via_weakref():
    """Valida se camadas descartadas sao expurgadas automaticamente do cache sem unregister manual."""
    layer = Layer(make_img(30, 30))
    cache = LayerCache()
    cache.register(layer)

    renderer = CanvasRender()
    canvas = Canvas(layer.global_region)
    renderer.render_scene([layer], canvas, cache=cache)

    assert cache.get_state(layer) is not None
    assert len(cache._states) == 1

    del layer
    gc.collect()

    assert len(cache._states) == 0


def test_layer_cache_invalidates_baked_warp_when_edit_blend_mode_changes():
    """Valida se alteracao no blend_mode de um edit pre-assado invalida o baked_warp."""
    layer = Layer(make_img(40, 40))
    cache = LayerCache()
    cache.register(layer)

    renderer = CanvasRender()
    canvas = Canvas(layer.global_region)

    renderer.render_scene([layer], canvas, cache=cache)
    status = cache.get_state(layer)
    assert status is not None
    assert status.baked_warp is not None

    orig_warp = status.baked_warp
    layer.edits[0].blend_mode = BlendMode.MULTIPLY
    renderer.render_scene([layer], canvas, cache=cache)
    assert status.baked_warp is not orig_warp


def test_layer_cache_invalidates_baked_warp_when_edits_count_decreases():
    """Valida se reducao na quantidade de edits assados invalida o baked_warp."""
    layer = Layer(make_img(40, 40))
    patch = make_img(10, 10)
    layer.add_edit(patch, Region.from_size(10, 10))
    cache = LayerCache()
    cache.register(layer)

    renderer = CanvasRender()
    canvas = Canvas(layer.global_region)

    renderer.render_scene([layer], canvas, cache=cache)
    status = cache.get_state(layer)
    assert status is not None
    assert status.baked_warp is not None

    orig_warp = status.baked_warp
    layer._edits.pop()
    renderer.render_scene([layer], canvas, cache=cache)
    assert status.baked_warp is not orig_warp


def test_layer_cache_preserves_incremental_edits_across_multiple_frames():
    """Valida se edits incrementais continuam sendo renderizados corretamente ao longo de multiplos frames."""
    layer = Layer(make_img(40, 40, (10, 10, 10, 255)))
    cache = LayerCache()
    cache.register(layer)

    renderer = CanvasRender()
    canvas = Canvas(layer.global_region)

    renderer.render_scene([layer], canvas, cache=cache)

    patch = make_img(15, 15, (200, 50, 50, 255))
    layer.add_edit(patch, Region.from_size(15, 15))

    frame2 = renderer.render_scene([layer], canvas, cache=cache)
    frame3 = renderer.render_scene([layer], canvas, cache=cache)

    assert np.array_equal(frame2[...], frame3[...])
    assert frame3[5, 5, 0] == 200


def test_layer_cache_invalidates_baked_warp_when_edit_instance_replaced():
    """Valida se substituicao da instancia de um edit assado invalida o baked_warp."""
    layer = Layer(make_img(40, 40))
    cache = LayerCache()
    cache.register(layer)

    renderer = CanvasRender()
    canvas = Canvas(layer.global_region)

    renderer.render_scene([layer], canvas, cache=cache)
    status = cache.get_state(layer)
    assert status is not None
    assert status.baked_warp is not None

    orig_warp = status.baked_warp
    replacement_layer = Layer(make_img(40, 40))
    layer._edits[0] = replacement_layer.edits[0]
    renderer.render_scene([layer], canvas, cache=cache)
    assert status.baked_warp is not orig_warp


def test_layer_cache_incremental_edit_fast_path_1_sem_buffer():
    """Valida renderizacao incremental de edit que cobre 100% da area sem buffer via fast-path 1."""
    layer_cached = Layer(make_img(40, 40, (10, 10, 10, 255)))
    layer_clean = Layer(make_img(40, 40, (10, 10, 10, 255)))
    cache = LayerCache()
    cache.register(layer_cached)

    renderer = CanvasRender()
    canvas_cached = Canvas(layer_cached.global_region)
    canvas_clean = Canvas(layer_clean.global_region)

    renderer.render_scene([layer_cached], canvas_cached, cache=cache)
    renderer.render_scene([layer_clean], canvas_clean)

    patch = make_img(40, 40, (200, 50, 50, 128))
    layer_cached.add_edit(patch, Region.from_size(40, 40), blend_mode=BlendMode.NORMAL)
    layer_clean.add_edit(patch, Region.from_size(40, 40), blend_mode=BlendMode.NORMAL)

    out_cached_f2 = renderer.render_scene([layer_cached], canvas_cached, cache=cache)
    out_clean_f2 = renderer.render_scene([layer_clean], canvas_clean)

    status = cache.get_state(layer_cached)
    assert status is not None
    assert status.background_calls == 1
    assert np.array_equal(out_cached_f2[...], out_clean_f2[...])

    out_cached_f3 = renderer.render_scene([layer_cached], canvas_cached, cache=cache)
    out_clean_f3 = renderer.render_scene([layer_clean], canvas_clean)
    assert np.array_equal(out_cached_f3[...], out_clean_f3[...])


def test_layer_cache_incremental_edit_fast_path_2_com_distorcao():
    """Valida renderizacao incremental de edit cobrindo 100% da area com distorcao via fast-path 2."""
    layer_cached = Layer(make_img(40, 40, (10, 10, 10, 255)))
    layer_clean = Layer(make_img(40, 40, (10, 10, 10, 255)))
    cache = LayerCache()
    cache.register(layer_cached)

    renderer = CanvasRender()
    canvas_cached = Canvas(layer_cached.global_region)
    canvas_clean = Canvas(layer_clean.global_region)

    renderer.render_scene([layer_cached], canvas_cached, cache=cache)
    renderer.render_scene([layer_clean], canvas_clean)

    m_rot = create_pivot_transform_rel(mat_rotation(180), 40, 40, 0.5, 0.5)
    patch = make_img(40, 40, (200, 50, 50, 128))
    edit_cached = EditLayer(patch, Region.from_size(40, 40), m_rot, blend_mode=BlendMode.NORMAL)
    edit_clean = EditLayer(patch, Region.from_size(40, 40), m_rot, blend_mode=BlendMode.NORMAL)
    layer_cached.edits.append(edit_cached)
    layer_clean.edits.append(edit_clean)

    out_cached_f2 = renderer.render_scene([layer_cached], canvas_cached, cache=cache)
    out_clean_f2 = renderer.render_scene([layer_clean], canvas_clean)

    status = cache.get_state(layer_cached)
    assert status is not None
    assert status.background_calls == 1
    assert np.array_equal(out_cached_f2[...], out_clean_f2[...])

    out_cached_f3 = renderer.render_scene([layer_cached], canvas_cached, cache=cache)
    out_clean_f3 = renderer.render_scene([layer_clean], canvas_clean)
    assert np.array_equal(out_cached_f3[...], out_clean_f3[...])


def test_layer_cache_invalidates_when_edit_replaced_with_same_metadata():
    """Valida se substituicao de edit por outro novo com mesmos metadados invalida o baked_warp via weakref."""
    layer = Layer(make_img(40, 40, (10, 10, 10, 255)))
    cache = LayerCache()
    cache.register(layer)

    renderer = CanvasRender()
    canvas = Canvas(layer.global_region)

    renderer.render_scene([layer], canvas, cache=cache)
    status = cache.get_state(layer)
    assert status is not None
    orig_warp = status.baked_warp
    assert orig_warp is not None

    novo_edit = EditLayer(make_img(40, 40, (50, 50, 50, 255)), Region.from_size(40, 40), np.eye(3))
    layer._edits[0] = novo_edit

    out = renderer.render_scene([layer], canvas, cache=cache)
    assert status.baked_warp is not orig_warp
    assert np.all(out[...] == [50, 50, 50, 255])


def test_layer_cache_fast_path_blends_with_first_visible_edit_in_tail():
    """Valida se Fast-Path mescla com o primeiro edit visivel da cauda quando precedido por edit oculto."""
    layer_cached = Layer(make_img(40, 40, (200, 200, 200, 255)))
    layer_clean = Layer(make_img(40, 40, (200, 200, 200, 255)))

    cache = LayerCache()
    cache.register(layer_cached)

    renderer = CanvasRender()
    canvas_cached = Canvas(layer_cached.global_region)
    canvas_clean = Canvas(layer_clean.global_region)

    renderer.render_scene([layer_cached], canvas_cached, cache=cache)
    renderer.render_scene([layer_clean], canvas_clean)

    hidden_edit_c = EditLayer(
        make_img(40, 40, (10, 10, 10, 255)),
        Region.from_size(40, 40),
        np.eye(3),
        blend_mode=BlendMode.SOLID_FILL,
        visible=False,
    )
    visible_edit_c = EditLayer(
        make_img(40, 40, (100, 100, 100, 255)),
        Region.from_size(40, 40),
        np.eye(3),
        blend_mode=BlendMode.NORMAL,
        visible=True,
    )
    layer_cached.edits.add(hidden_edit_c)
    layer_cached.edits.add(visible_edit_c)

    hidden_edit_cl = EditLayer(
        make_img(40, 40, (10, 10, 10, 255)),
        Region.from_size(40, 40),
        np.eye(3),
        blend_mode=BlendMode.SOLID_FILL,
        visible=False,
    )
    visible_edit_cl = EditLayer(
        make_img(40, 40, (100, 100, 100, 255)),
        Region.from_size(40, 40),
        np.eye(3),
        blend_mode=BlendMode.NORMAL,
        visible=True,
    )
    layer_clean.edits.add(hidden_edit_cl)
    layer_clean.edits.add(visible_edit_cl)

    out_cached = renderer.render_scene([layer_cached], canvas_cached, cache=cache)
    out_clean = renderer.render_scene([layer_clean], canvas_clean)

    status = cache.get_state(layer_cached)
    assert status is not None
    assert status.background_calls == 1
    assert np.array_equal(out_cached[...], out_clean[...])
    assert np.all(out_cached[..., :3] == 100)


def test_layer_cache_unregistered_layer_returns_original():
    """Valida que cache.wrap retorna a propria camada quando nao registrada."""
    layer = Layer(make_img(20, 20))
    cache = LayerCache()

    assert cache.wrap(layer) is layer


def test_layer_cache_wrap_group_and_sequence_preserves_types():
    """Valida que cache.wrap envolve GroupLayer em CachedGroupView preservando isinstance."""
    layer1 = Layer(make_img(20, 20))
    layer2 = Layer(make_img(20, 20))
    group = GroupLayer(name="G1")
    group.append(layer1)
    group.append(layer2)
    cache = LayerCache()
    cache.register(layer1)

    wrapped_group = cache.wrap(group)

    assert isinstance(wrapped_group, CachedGroupView)
    assert isinstance(wrapped_group, GroupLayer)
    assert isinstance(wrapped_group[0], CachedLayerView)
    assert isinstance(wrapped_group[0], Layer)
    assert wrapped_group[1] is layer2
    assert group[0] is layer1


def test_cache_with_new_edit_outside_canvas_preserves_previous_render():
    """Valida se adicionar um novo edit fora da visibilidade do canvas preserva o render cacheado."""
    canvas = Canvas.from_size(50, 50)
    layer = Layer((100, 100))

    img1 = make_img(50, 50, color=(255, 0, 0, 255))
    layer.add_edit(img1, Region.from_rect(0, 0, 50, 50))

    cache = LayerCache()
    cache.register(layer)
    renderer = CanvasRender()

    res1 = renderer.render_scene([layer], canvas, cache=cache)

    img2 = make_img(50, 50, color=(0, 255, 0, 255))
    layer.add_edit(img2, Region.from_rect(50, 50, 50, 50))

    res2 = renderer.render_scene([layer], canvas, cache=cache)

    assert np.array_equal(res2[...], res1[...])


def test_layer_cache_invalidates_on_viewport_zoom_change():
    """Valida que mudar viewport.zoom invalida baked_warp e iguala render sem cache."""
    canvas = Canvas.from_size(100, 100)
    viewport = Viewport((100, 100), canvas=canvas)
    layer = Layer(make_img(40, 40, color=(200, 50, 30, 255)))
    layer.region = Region.from_rect(30, 30, 40, 40)

    cache = LayerCache()
    cache.register(layer)
    renderer = ViewportRender()

    renderer.render_scene([layer], viewport, cache=cache)
    status = cache.get_state(layer)
    assert status is not None
    warp_zoom_1 = status.baked_warp
    assert warp_zoom_1 is not None

    viewport.zoom = 2.0
    out_cached = renderer.render_scene([layer], viewport, cache=cache)
    out_clean = renderer.render_scene([layer], viewport)

    assert status.baked_warp is not warp_zoom_1
    assert np.array_equal(out_cached[...], out_clean[...])


def test_layer_cache_reuses_baked_warp_during_viewport_pan():
    """Valida que pan na viewport mantendo camada visivel reaproveita baked_warp."""
    canvas = Canvas.from_size(200, 200)
    viewport = Viewport((200, 200), canvas=canvas)
    layer = Layer(make_img(40, 40, color=(0, 180, 90, 255)))
    layer.region = Region.from_rect(80, 80, 40, 40)

    cache = LayerCache()
    cache.register(layer)
    renderer = ViewportRender()

    renderer.render_scene([layer], viewport, cache=cache)
    status = cache.get_state(layer)
    assert status is not None
    first_warp = status.baked_warp
    assert first_warp is not None

    viewport.region += (10, 10)
    out_cached = renderer.render_scene([layer], viewport, cache=cache)
    out_clean = renderer.render_scene([layer], viewport)

    assert status.baked_warp is first_warp
    assert np.array_equal(out_cached[...], out_clean[...])


def test_layer_cache_invalidates_on_layout_resize_bounds():
    """Valida que layer.layout.resize_bounds invalida baked_warp e iguala render limpo."""
    canvas = Canvas.from_size(120, 120)
    layer = Layer(make_img(40, 40, color=(50, 100, 220, 255)))
    layer.region = Region.from_rect(40, 40, 40, 40)

    cache = LayerCache()
    cache.register(layer)
    renderer = CanvasRender()

    renderer.render_scene([layer], canvas, cache=cache)
    status = cache.get_state(layer)
    assert status is not None
    orig_warp = status.baked_warp

    layer.layout.resize_bounds(80, 80)
    assert cache.is_dirty(layer) is True
    out_cached = renderer.render_scene([layer], canvas, cache=cache)
    out_clean = renderer.render_scene([layer], canvas)

    assert status.baked_warp is not orig_warp
    assert np.array_equal(out_cached[...], out_clean[...])


def test_layer_cache_invalidates_on_layer_format_change():
    """Valida que alterar layer.format invalida baked_warp e re-renderiza no novo formato."""
    canvas = Canvas.from_size(60, 60)
    layer = Layer(make_img(40, 40, color=(255, 0, 0, 255)))

    cache = LayerCache()
    cache.register(layer)
    renderer = CanvasRender()

    renderer.render_scene([layer], canvas, cache=cache)
    status = cache.get_state(layer)
    assert status is not None
    orig_warp = status.baked_warp

    layer.format = ImageFormat.BGRA
    assert cache.is_dirty(layer) is True
    out_cached = renderer.render_scene([layer], canvas, cache=cache)
    out_clean = renderer.render_scene([layer], canvas)

    assert status.baked_warp is not orig_warp
    assert status.baked_format == ImageFormat.BGRA
    assert np.array_equal(out_cached[...], out_clean[...])


def test_layer_cache_reuses_full_bake_when_layer_clips_canvas_edge():
    """Reuse full baked_warp and produce exact output when dragging a layer past the canvas edge."""
    canvas = Canvas.from_size(100, 100)
    layer = Layer(make_img(40, 40, color=(10, 200, 100, 255)))
    layer.region = Region.from_rect(20, 20, 40, 40)

    cache = LayerCache()
    cache.register(layer)
    renderer = CanvasRender()

    renderer.render_scene([layer], canvas, cache=cache)
    status = cache.get_state(layer)
    assert status is not None
    orig_warp = status.baked_warp

    layer.transform.translate(-40, 0)
    out_cached = renderer.render_scene([layer], canvas, cache=cache)
    out_clean = renderer.render_scene([layer], canvas)

    assert status.baked_warp is orig_warp
    assert np.array_equal(out_cached[...], out_clean[...])


def test_layer_cache_closes_owned_buffers_on_invalidation_and_close(mocker):
    """Valida que buffers owned sao fechados em invalidacao, unregister e cache.close."""
    canvas = Canvas.from_size(60, 60)
    layer = Layer(make_img(40, 40, color=(255, 255, 0, 255)))
    layer.effects.add(BlurFilter(radius=2.0))

    cache = LayerCache()
    cache.register(layer)
    renderer = CanvasRender()

    renderer.render_scene([layer], canvas, cache=cache)
    status = cache.get_state(layer)
    assert status is not None
    assert status.baked_warp is not None
    assert status.baked_effects is not None

    spy_warp_close = mocker.spy(status.baked_warp, "close")
    spy_effects_close = mocker.spy(status.baked_effects, "close")

    cache.close()

    assert spy_warp_close.call_count == 1
    assert spy_effects_close.call_count == 1
    assert cache.get_state(layer) is None


def test_layer_cache_does_not_close_external_set_baked_buffer(mocker):
    """Valida que buffer externo injetado via set_baked nao e fechado ao limpar cache."""
    layer = Layer(make_img(30, 30))
    external_baked = make_img(30, 30, (0, 255, 0, 255))
    spy_close = mocker.spy(external_baked, "close")

    cache = LayerCache()
    cache.set_baked(layer, external_baked)
    cache.clear()

    assert spy_close.call_count == 0
    assert cache.is_dirty(layer) is True


def test_layer_cache_warm_hit_preserves_effect_padding():
    """Valida que hit no cache de efeitos preserva o padding do BlurFilter sem perder a camada."""
    canvas = Canvas.from_size(100, 100)
    layer = Layer(make_img(40, 40, color=(220, 80, 30, 255)))
    layer.region = Region.from_rect(30, 30, 40, 40)
    layer.effects.add(BlurFilter(radius=3.0))

    cache = LayerCache()
    cache.register(layer)
    renderer = CanvasRender()

    ref = renderer.render_scene([layer], canvas)
    out1 = renderer.render_scene([layer], canvas, cache=cache)
    status = cache.get_state(layer)
    assert status is not None
    baked_effects_1 = status.baked_effects
    assert baked_effects_1 is not None

    out2 = renderer.render_scene([layer], canvas, cache=cache)

    assert status.baked_effects is baked_effects_1
    assert np.array_equal(out1[...], ref[...])
    assert np.array_equal(out2[...], ref[...])


def test_layer_cache_invalidates_warp_when_effect_padding_changes():
    """Valida que alterar o raio do BlurFilter invalida o baked_warp quando o padding muda."""
    canvas = Canvas.from_size(100, 100)
    layer = Layer(make_img(40, 40, color=(220, 80, 30, 255)))
    layer.region = Region.from_rect(30, 30, 40, 40)
    blur = BlurFilter(radius=2.0)
    layer.effects.add(blur)

    cache = LayerCache()
    cache.register(layer)
    renderer = CanvasRender()

    renderer.render_scene([layer], canvas, cache=cache)
    status = cache.get_state(layer)
    assert status is not None
    orig_warp = status.baked_warp

    blur.radius_x = 5.0
    blur.radius_y = 5.0
    out_cached = renderer.render_scene([layer], canvas, cache=cache)
    out_clean = renderer.render_scene([layer], canvas)

    assert status.baked_warp is not orig_warp
    assert np.array_equal(out_cached[...], out_clean[...])


def test_layer_cache_reuses_full_bake_when_clip_offset_changes_with_same_clip_size():
    """Reuse full baked_warp and slice the correct half when moving from the left to right edge."""
    data = np.zeros((100, 100, 4), dtype=np.uint8)
    data[:, :50] = [255, 0, 0, 255]
    data[:, 50:] = [0, 0, 255, 255]
    layer = Layer(Image(data, ImageFormat.RGBA))
    canvas = Canvas.from_size(100, 100)

    cache = LayerCache()
    cache.register(layer)
    renderer = CanvasRender()

    # Borda esquerda: mostra 40x100 azul
    layer.region = Region.from_rect(-60, 0, 100, 100)
    out_left = renderer.render_scene([layer], canvas, cache=cache)
    status = cache.get_state(layer)
    assert status is not None
    orig_warp = status.baked_warp
    np.testing.assert_array_equal(out_left[50, 20], [0, 0, 255, 255])

    # Borda direita: mesmo clip_size (40x100), reutiliza bake completo e mostra vermelho
    layer.region = Region.from_rect(60, 0, 100, 100)
    assert cache.is_dirty(layer, surface=canvas) is False
    out_right = renderer.render_scene([layer], canvas, cache=cache)
    assert status.baked_warp is orig_warp
    np.testing.assert_array_equal(out_right[50, 80], [255, 0, 0, 255])
    cache.close()


def test_layer_cache_invalidates_on_edit_geometry_and_mask_pixel_mutation():
    """Valida que mutar region/matrix de EditLayer ou pixels de Mask em BoundEffect invalida LayerCache."""
    canvas = Canvas.from_size(100, 100)
    layer = Layer(make_img(60, 60, (255, 0, 0, 255)))
    mask_img = Image(np.zeros((60, 60, 1), dtype=np.uint8), ImageFormat.GRAY)
    eff_mask = Mask(mask_img, Region.from_size(60, 60), np.identity(3, dtype=np.float64))
    layer.effects.add(BoundEffect.from_layer(layer, BlurFilter(2.0), mask=eff_mask))

    cache = LayerCache()
    cache.register(layer)
    renderer = CanvasRender()

    renderer.render_scene([layer], canvas, cache=cache)
    assert cache.is_dirty(layer, surface=canvas) is False

    # Mutacao de pixels na Mask do BoundEffect
    eff_mask[10:50, 10:50] = 255
    assert cache.is_dirty(layer, surface=canvas) is True
    renderer.render_scene([layer], canvas, cache=cache)
    assert cache.is_dirty(layer, surface=canvas) is False

    # Mutacao de geometria no EditLayer
    layer.edits[0]._matrix = mat_translation(5.0, 0.0)
    assert cache.is_dirty(layer, surface=canvas) is True
    cache.close()


def test_layer_cache_unwraps_cached_views_and_checks_unbaked_static_effects():
    """Valida unwrap de CachedLayerView/CachedGroupView e deteccao de efeitos estaticos nao assados apos set_baked."""
    layer = Layer(make_img(30, 30))
    layer.effects.add(BlurFilter(2.0))
    group = GroupLayer()
    group.append(layer)

    cache = LayerCache()
    cache.register(group)
    cache.set_baked(layer, make_img(30, 30))

    assert cache.is_dirty(layer) is True

    wrapped_group = cache.wrap(group)
    assert isinstance(wrapped_group, CachedGroupView)
    wrapped_layer = wrapped_group[0]
    assert isinstance(wrapped_layer, CachedLayerView)
    assert cache.get_state(wrapped_layer) is cache.get_state(layer)
    assert cache.is_dirty(wrapped_layer) is True

    cache.unregister(wrapped_group)
    assert cache.get_state(layer) is None


def test_layer_cache_shared_concurrent_renders_are_thread_safe():
    """Valida acesso concorrente a uma mesma instancia de LayerCache sem corrupcao ou excecoes."""
    canvas = Canvas.from_size(100, 100)
    layer = Layer(make_img(60, 60, (120, 200, 50, 255)))
    layer.region = Region.from_rect(20, 20, 60, 60)
    layer.effects.add(BlurFilter(2.0))

    cache = LayerCache()
    cache.register(layer)
    ref = CanvasRender().render_scene([layer], canvas)[...].copy()

    def worker() -> np.ndarray:
        renderer = CanvasRender()
        out = renderer.render_scene([layer], canvas, cache=cache)[...].copy()
        renderer.close()
        return out

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = [f.result() for f in [pool.submit(worker) for _ in range(8)]]

    cache.close()
    for arr in results:
        np.testing.assert_array_equal(arr, ref)


def test_layer_cache_invalidates_when_interp_mode_changes():
    """Ensure changing InterpMode invalidates baked_warp and matches clean uncached output."""
    checker = np.zeros((32, 32, 4), dtype=np.uint8)
    checker[::2, ::2] = [255, 0, 0, 255]
    checker[1::2, 1::2] = [0, 0, 255, 255]
    checker[..., 3] = 255

    layer = Layer(Image(checker, ImageFormat.RGBA))
    layer.region = Region.from_rect(20, 20, 32, 32)
    layer.transform.rotate(23.0).scale(2.0, 2.0)

    canvas = Canvas.from_size(120, 120)
    cache = LayerCache()
    cache.register(layer)
    renderer = CanvasRender()

    out_nearest = renderer.render_scene(
        [layer], canvas, interp=InterpMode.NEAREST, cache=cache
    )
    status = cache.get_state(layer)
    assert status is not None
    warp_nearest = status.baked_warp
    assert warp_nearest is not None
    assert cache.is_dirty(layer, surface=canvas, interp=InterpMode.NEAREST) is False
    assert cache.is_dirty(layer, surface=canvas, interp=InterpMode.LANCZOS) is True
    assert cache.is_dirty(layer, interp=InterpMode.LANCZOS) is True

    # Same interp preserves baked_warp
    _ = renderer.render_scene(
        [layer], canvas, interp=InterpMode.NEAREST, cache=cache
    )
    assert status.baked_warp is warp_nearest

    # Switching to LANCZOS invalidates baked_warp and matches clean LANCZOS output
    out_lanczos = renderer.render_scene(
        [layer], canvas, interp=InterpMode.LANCZOS, cache=cache
    )
    # Compare against unclipped ground truth matching the full-layer bake origin
    gt_canvas = Canvas(layer.global_region.round_out())
    ref_lanczos = renderer.render_scene(
        [layer], gt_canvas, interp=InterpMode.LANCZOS
    )[6:84, 6:84]
    ref_nearest = renderer.render_scene(
        [layer], gt_canvas, interp=InterpMode.NEAREST
    )[6:84, 6:84]

    assert status.baked_warp is not warp_nearest
    np.testing.assert_array_equal(out_nearest[0:78, 0:78], ref_nearest)
    np.testing.assert_array_equal(out_lanczos[0:78, 0:78], ref_lanczos)
    assert not np.array_equal(out_nearest[...], out_lanczos[...])
    cache.close()


def test_layer_cache_wrap_uses_screen_space_bounds_for_viewport_patch():
    """Cache both enclosed and clipped layers within max_bake_bytes and match clean patch output."""
    canvas = Canvas.from_size(1000, 800)
    vp = Viewport((400, 300), canvas=canvas)
    vp.layout.fit(canvas)

    inside = Layer(make_img(200, 200, (255, 0, 0, 255)))
    inside.region = Region.from_rect(200, 200, 200, 200)

    clipped = Layer(make_img(200, 200, (0, 255, 0, 255)))
    clipped.region = Region.from_rect(900, 200, 200, 200)

    tl = vp.canvas_to_screen(canvas.region.top_left)
    br = vp.canvas_to_screen(canvas.region.bottom_right)
    canvas_screen_rect = Region.from_rect(tl.x, tl.y, br.x - tl.x, br.y - tl.y)

    cache = LayerCache()
    cache.register(inside)
    cache.register(clipped)

    wrapped_inside = cache.wrap(inside, canvas_screen_rect, surface=vp)
    wrapped_clipped = cache.wrap(clipped, canvas_screen_rect, surface=vp)

    assert isinstance(wrapped_inside, CachedLayerView)
    assert isinstance(wrapped_clipped, CachedLayerView)

    renderer = ViewportRender()
    patch_cached = renderer.render_patch(
        [inside, clipped], vp, canvas_screen_rect, interp=InterpMode.LINEAR, cache=cache
    )
    patch_clean = renderer.render_patch(
        [inside, clipped], vp, canvas_screen_rect, interp=InterpMode.LINEAR
    )

    assert patch_cached is not None
    assert patch_clean is not None
    np.testing.assert_array_equal(patch_cached[...], patch_clean[...])
    assert cache.get_state(inside).baked_warp is not None  # type: ignore[union-attr]
    assert cache.get_state(clipped).baked_warp is not None  # type: ignore[union-attr]
    cache.close()


def test_layer_cache_supports_render_canvas_and_shares_bake_with_render_scene():
    """Share one unclipped full-layer bake between render_canvas and unclipped render_scene."""
    canvas = Canvas.from_size(100, 100)
    vp = Viewport((200, 200), canvas=canvas, bg_color=(40, 40, 40, 255))
    vp.layout.pin((50, 50))

    layer = Layer(make_img(100, 100, (255, 0, 0, 255)))
    layer.transform.translate(50, 0)

    cache = LayerCache()
    cache.register(layer)
    renderer = ViewportRender()

    first_canvas = renderer.render_canvas(
        [layer], vp, interp=InterpMode.NEAREST, cache=cache
    )
    status = cache.get_state(layer)
    assert status is not None
    baked_canvas = status.baked_warp
    assert baked_canvas is not None
    assert cache.is_dirty(layer, surface=vp, interp=InterpMode.NEAREST, clip_canvas=True) is False
    assert cache.is_dirty(layer, surface=vp, interp=InterpMode.NEAREST, clip_canvas=False) is False

    # Second render_canvas reuses baked_warp
    _ = renderer.render_canvas([layer], vp, interp=InterpMode.NEAREST, cache=cache)
    assert status.baked_warp is baked_canvas

    # Switching to unclipped render_scene reuses the same full bake and reveals overflowing pixels
    unclipped = renderer.render_scene(
        [layer], vp, interp=InterpMode.NEAREST, cache=cache
    )
    assert first_canvas is not None
    assert status.baked_warp is baked_canvas
    np.testing.assert_array_equal(first_canvas[100, 165], [40, 40, 40, 255])
    np.testing.assert_array_equal(unclipped[100, 165], [255, 0, 0, 255])
    cache.close()


@pytest.mark.parametrize(
    ("zoom", "pan_offsets"),
    [
        pytest.param(1.0, [(0, 0), (-40, 0), (40, -30), (0, 25)], id="fit_crossing_edges"),
        pytest.param(2.0, [(0, 0), (-20, -15), (30, 10), (-50, 20)], id="zoom2x_crossing_edges"),
    ],
)
def test_layer_cache_full_bake_pan_hits_across_viewport_edges(
    zoom: float,
    pan_offsets: list[tuple[float, float]],
):
    """Keep a single full-layer baked_warp warm across pan offsets crossing viewport edges."""
    canvas = Canvas.from_size(120, 90)
    vp = Viewport((120, 90), canvas=canvas)
    vp.zoom = zoom

    data = np.zeros((90, 120, 4), dtype=np.uint8)
    data[:, :60] = [255, 0, 0, 255]
    data[:, 60:] = [0, 0, 255, 255]
    layer = Layer(Image(data, ImageFormat.RGBA))

    cache = LayerCache()
    cache.register(layer)
    renderer = ViewportRender()

    vp.region = Region.from_rect(pan_offsets[0][0], pan_offsets[0][1], 120, 90)
    first_out = renderer.render_scene([layer], vp, interp=InterpMode.NEAREST, cache=cache)
    first_ref = renderer.render_scene([layer], vp, interp=InterpMode.NEAREST)
    status = cache.get_state(layer)
    assert status is not None
    orig_warp = status.baked_warp
    assert orig_warp is not None
    np.testing.assert_array_equal(first_out[...], first_ref[...])

    for dx, dy in pan_offsets[1:]:
        vp.region = Region.from_rect(dx, dy, 120, 90)
        out = renderer.render_scene([layer], vp, interp=InterpMode.NEAREST, cache=cache)
        ref = renderer.render_scene([layer], vp, interp=InterpMode.NEAREST)
        assert status.baked_warp is orig_warp
        np.testing.assert_array_equal(out[...], ref[...])
    cache.close()


def test_layer_cache_full_bake_fractional_pan_stays_warm():
    """Reuse full-layer baked_warp without size errors during fractional panning."""
    canvas = Canvas.from_size(200, 200)
    vp = Viewport((100, 100), canvas=canvas)
    layer = Layer(make_img(100, 100, (10, 120, 240, 255)))
    layer.region = Region.from_rect(0, 0, 100, 100)

    cache = LayerCache()
    cache.register(layer)
    renderer = ViewportRender()

    renderer.render_scene([layer], vp, interp=InterpMode.NEAREST, cache=cache)
    status = cache.get_state(layer)
    assert status is not None
    orig_warp = status.baked_warp

    for tx in (0.2, 0.6, -10.2, -10.6):
        vp.region = Region.from_rect(tx, 0.0, 100, 100)
        out = renderer.render_scene([layer], vp, interp=InterpMode.NEAREST, cache=cache)
        assert out.size == (100, 100)
        assert status.baked_warp is orig_warp
    cache.close()


@pytest.mark.parametrize(
    ("image_format", "dtype", "max_bake_bytes", "expect_wrapped"),
    [
        pytest.param(ImageFormat.GRAY, np.uint8, 40 * 40 * 1, True, id="gray_u8_fits"),
        pytest.param(ImageFormat.GRAY, np.uint8, 40 * 40 * 1 - 1, False, id="gray_u8_exceeds"),
        pytest.param(ImageFormat.RGBA, np.uint8, 40 * 40 * 4, True, id="rgba_u8_fits"),
        pytest.param(ImageFormat.RGBA, np.uint8, 40 * 40 * 4 - 1, False, id="rgba_u8_exceeds"),
        pytest.param(ImageFormat.RGBA, np.uint16, 40 * 40 * 8, True, id="rgba_u16_fits"),
        pytest.param(ImageFormat.RGBA, np.uint16, 40 * 40 * 4, False, id="rgba_u16_exceeds_u8_budget"),
        pytest.param(ImageFormat.RGBA, np.float32, 40 * 40 * 16, True, id="rgba_f32_fits"),
        pytest.param(ImageFormat.RGBA, np.float32, 40 * 40 * 8, False, id="rgba_f32_exceeds_u16_budget"),
    ],
)
def test_layer_cache_respects_max_bake_bytes_across_dtypes(
    image_format: ImageFormat,
    dtype: np.dtype,
    max_bake_bytes: int,
    expect_wrapped: bool,
):
    """Compute full-bake budget from actual channel count and dtype itemsize."""
    channels = image_format.channels
    shape = (40, 40) if channels == 1 else (40, 40, channels)
    layer = Layer(Image(np.zeros(shape, dtype=dtype), image_format))
    cache = LayerCache(max_bake_bytes=max_bake_bytes)
    cache.register(layer)

    result = cache.wrap(layer, effective_region=Region.from_rect(0, 0, 20, 20))
    assert isinstance(result, CachedLayerView) is expect_wrapped


@pytest.mark.parametrize("bad_budget", [pytest.param(0, id="zero"), pytest.param(-10, id="negative")])
def test_layer_cache_rejects_non_positive_max_bake_bytes(bad_budget: int):
    """Raise ValueError when max_bake_bytes is not strictly positive."""
    with pytest.raises(ValueError, match="max_bake_bytes"):
        LayerCache(max_bake_bytes=bad_budget)
