from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from anicrop import Brush, Document, Image, Layer, LayerCache, Viewport
from anicrop.config import config
from anicrop.enums import ImageFormat, InterpMode
from anicrop.scratch import ScratchBuffer
from anicrop.spatial import Region


def test_scratch_buffer_lazy_initialization():
    """Valida que a configuracao do buffer nao aloca memoria imediatamente."""
    buf = ScratchBuffer()
    buf.configure((200, 100), ImageFormat.RGBA)

    assert buf._image is None


def test_scratch_buffer_getitem_allocates_and_slices():
    """Valida que o acesso por slice aloca sob demanda e retorna array NumPy com dimensoes corretas."""
    buf = ScratchBuffer()
    buf.configure((200, 100), ImageFormat.RGBA)

    slice_arr = buf[Region.from_rect(10, 20, 50, 40)]

    assert isinstance(slice_arr, np.ndarray)
    assert slice_arr.shape == (40, 50, 4)
    assert buf._image is not None
    assert buf._image.width >= 200
    assert buf._image.height >= 100


def test_scratch_buffer_reuses_existing_allocation():
    """Valida que requisicoes menores reutilizam o mesmo buffer de memoria sem realocacao."""
    buf = ScratchBuffer()
    buf.configure((200, 100), ImageFormat.RGBA)
    _ = buf[Region.from_rect(0, 0, 50, 50)]
    original_ptr = buf._image._data.__array_interface__["data"][0]

    buf.configure((100, 50), ImageFormat.RGBA)
    _ = buf[Region.from_rect(0, 0, 30, 30)]
    reused_ptr = buf._image._data.__array_interface__["data"][0]

    assert original_ptr == reused_ptr


def test_scratch_buffer_grows_with_growth_factor():
    """Valida que requisicoes maiores expandem as dimensoes do buffer com fator multiplicador."""
    buf = ScratchBuffer()
    buf.configure((100, 100), ImageFormat.RGBA)
    _ = buf[Region.from_rect(0, 0, 50, 50)]
    initial_w = buf._image.width
    initial_h = buf._image.height

    buf.configure((300, 300), ImageFormat.RGBA)
    _ = buf[Region.from_rect(0, 0, 50, 50)]

    assert buf._image.width >= int(initial_w * 1.5)
    assert buf._image.height >= int(initial_h * 1.5)


def test_scratch_buffer_reallocates_on_format_change():
    """Valida que alterar o formato de cor forca a recriacao do buffer com o novo numero de canais."""
    buf = ScratchBuffer()
    buf.configure((100, 100), ImageFormat.RGBA)
    _ = buf[Region.from_rect(0, 0, 50, 50)]

    buf.configure((100, 100), ImageFormat.RGB)
    slice_rgb = buf[Region.from_rect(0, 0, 50, 50)]

    assert buf._image.format == ImageFormat.RGB
    assert slice_rgb.shape == (50, 50, 3)


def test_scratch_buffer_was_used_flag_lifecycle():
    """Valida se a flag was_used inicia como False, vira True apos __getitem__ e reseta no configure."""
    buf = ScratchBuffer()
    assert buf.was_used is False

    buf.configure((100, 100), ImageFormat.RGBA)
    assert buf.was_used is False

    _ = buf[Region.from_size(50, 50)]
    assert buf.was_used is True

    buf.configure((100, 100), ImageFormat.RGBA)
    assert buf.was_used is False


def test_scratch_buffer_growth_frees_previous_mmap_buffer():
    """Valida se a expansao do ScratchBuffer desaloca imediatamente o arquivo temporario anterior no disco."""
    with config(memory_threshold=1000):
        buf = ScratchBuffer()
        buf.configure((40, 40), ImageFormat.RGBA)
        buf[Region.from_size(40, 40)]
        path_first = buf._image._data.file_path

        assert path_first is not None
        assert path_first.exists()

        buf.configure((80, 80), ImageFormat.RGBA)
        buf[Region.from_size(80, 80)]
        path_second = buf._image._data.file_path

        assert not path_first.exists()
        assert path_second is not None
        assert path_second.exists()

        buf.close()
        assert not path_second.exists()


def test_scratch_buffer_isolates_state_per_thread():
    """Valida que cada thread recebe alocacao e estado independentes na mesma instancia de ScratchBuffer."""
    buf = ScratchBuffer()
    buf.configure((32, 32), ImageFormat.RGBA)
    main_slice = buf[Region.from_size(32, 32)]
    main_slice.fill(10)
    main_ptr = buf._image._data.__array_interface__["data"][0]

    def worker(fill_val: int) -> tuple[int, bool, int]:
        assert buf._image is None
        assert buf.was_used is False
        buf.configure((32, 32), ImageFormat.RGBA)
        arr = buf[Region.from_size(32, 32)]
        arr.fill(fill_val)
        ptr = buf._image._data.__array_interface__["data"][0]
        used = buf.was_used
        val = int(arr[0, 0, 0])
        buf.close()
        return ptr, used, val

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(worker, 100)
        f2 = pool.submit(worker, 200)
        ptr1, used1, val1 = f1.result()
        ptr2, used2, val2 = f2.result()

    assert used1 is True
    assert used2 is True
    assert val1 == 100
    assert val2 == 200
    assert ptr1 != main_ptr
    assert ptr2 != main_ptr
    assert int(main_slice[0, 0, 0]) == 10
    buf.close()


@pytest.mark.parametrize(
    "pair_a, pair_b",
    [
        pytest.param(
            (ImageFormat.GRAY, np.uint8),
            (ImageFormat.RGBA, np.uint8),
            id="format_gray_rgba",
        ),
        pytest.param(
            (ImageFormat.RGBA, np.uint8),
            (ImageFormat.RGBA, np.float32),
            id="dtype_uint8_float32",
        ),
    ],
)
def test_scratch_buffer_does_not_grow_when_alternating_format_or_dtype(
    pair_a: tuple[ImageFormat, type],
    pair_b: tuple[ImageFormat, type],
):
    """Valida que alternar format ou dtype repetidamente nao causa crescimento exponencial do buffer."""
    buf = ScratchBuffer()
    fmt_a, dt_a = pair_a
    fmt_b, dt_b = pair_b

    for _ in range(30):
        buf.configure((64, 48), fmt_a, dtype=dt_a)
        _ = buf[Region.from_size(64, 48)]
        buf.configure((64, 48), fmt_b, dtype=dt_b)
        _ = buf[Region.from_size(64, 48)]

    assert buf._image is not None
    assert buf._image.width == 64
    assert buf._image.height == 48
    buf.close()


@pytest.mark.parametrize(
    "next_size, expected_w, expected_h",
    [
        pytest.param((110, 100), 150, 100, id="grow_width_only"),
        pytest.param((100, 110), 100, 150, id="grow_height_only"),
    ],
)
def test_scratch_buffer_grows_only_exceeded_axis(
    next_size: tuple[int, int],
    expected_w: int,
    expected_h: int,
):
    """Valida que o fator 1.5x eh aplicado apenas no eixo que excedeu a capacidade atual."""
    buf = ScratchBuffer()
    buf.configure((100, 100), ImageFormat.RGBA)
    _ = buf[Region.from_size(100, 100)]

    buf.configure(next_size, ImageFormat.RGBA)
    _ = buf[Region.from_size(*next_size)]

    assert buf._image is not None
    assert buf._image.width == expected_w
    assert buf._image.height == expected_h
    buf.close()


def test_scratch_buffer_resets_size_on_format_change():
    """Valida que trocar o formato para uma requisicao menor nao herda dimensoes gigantes anteriores."""
    buf = ScratchBuffer()
    buf.configure((400, 300), ImageFormat.RGBA)
    _ = buf[Region.from_size(400, 300)]

    buf.configure((32, 24), ImageFormat.GRAY)
    arr = buf[Region.from_size(32, 24)]

    assert arr.shape == (24, 32, 1)
    assert buf._image is not None
    assert buf._image.width == 32
    assert buf._image.height == 24
    buf.close()


def test_render_patch_alternating_gray_and_rgba_does_not_explode_scratch():
    """Valida que render_patch com camada GRAY sob RGBA em dezenas de movimentos mantem memoria controlada."""
    doc = Document("t", 800, 600, history=True)
    lay = doc.add(
        Layer(
            Image.new((800, 600), ImageFormat.RGBA, color=(255, 255, 255, 255)),
            name="L",
        )
    )
    vp = Viewport((960, 818), canvas=doc.canvas)
    vp.zoom = 1.128
    vp.layout.pin((400, 300))
    px = ((np.arange(600) // 8) & 1)[:, None] ^ ((np.arange(800) // 8) & 1)[None, :]
    bd = Layer(
        Image(np.where(px == 0, 255, 214).astype(np.uint8), ImageFormat.GRAY),
        name="bd",
    )
    cache = LayerCache()
    cache.register(doc.stack)
    cache.register(bd)
    sess = doc.paint(lay, Brush(radius=14, color=(233, 84, 62)), viewport=vp)
    sess.begin(vp.canvas_to_screen((100, 100)))

    dirty_rects = [
        sess.move(vp.canvas_to_screen((100 + i * 12, 100 + i * 5)))
        for i in range(1, 30)
    ]
    assert all(d is not None for d in dirty_rects)
    patches = [
        doc.viewport_render.render_patch(
            [bd, *doc.stack], vp, d, interp=InterpMode.NEAREST, cache=cache  # type: ignore[arg-type]
        )
        for d in dirty_rects
    ]

    sess.cancel()
    cache.close()
    doc.viewport_render.close()
    doc.close()

    assert len(patches) > 20
    assert all(p is not None for p in patches)


@pytest.mark.parametrize(
    "req_size, expected_shape",
    [
        pytest.param((0.3, 12.0), (12, 1, 4), id="subpixel_width"),
        pytest.param((12.0, 0.2), (1, 12, 4), id="subpixel_height"),
        pytest.param((0.25, 0.4), (1, 1, 4), id="subpixel_both"),
    ],
)
def test_scratch_buffer_configure_clamps_subpixel_positive_size(
    req_size: tuple[float, float],
    expected_shape: tuple[int, int, int],
):
    """Ensure positive subpixel sizes allocate at least 1x1 pixel matching Region.to_int()."""
    buf = ScratchBuffer()
    buf.configure(req_size, ImageFormat.RGBA)
    arr = buf[Region.from_size(*req_size)]

    assert arr.shape == expected_shape
    buf.close()


@pytest.mark.parametrize(
    "bad_size",
    [
        pytest.param((0, 10), id="zero_width"),
        pytest.param((10, 0), id="zero_height"),
        pytest.param((-2.0, 10.0), id="negative_width"),
    ],
)
def test_scratch_buffer_configure_rejects_non_positive_size(
    bad_size: tuple[float, float],
):
    """Ensure configure rejects zero or negative dimensions explicitly."""
    buf = ScratchBuffer()
    with pytest.raises(ValueError, match="greater than zero"):
        buf.configure(bad_size, ImageFormat.RGBA)
