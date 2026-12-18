import numpy as np
import pytest

from anicrop.blend import (
    _HAS_CY_BLEND,
    BLEND_MODE,
    _blend_multiply_numpy,
    _blend_normal_linear_numpy,
    _blend_normal_numpy,
    _blend_normal_prgba_numpy,
    _blend_prgba_over_opaque_numpy,
    _cy_blend_multiply,
    _cy_blend_normal,
    _cy_blend_normal_linear,
    _cy_blend_normal_prgba,
    _cy_blend_prgba_over_opaque,
    _cy_hard_masking,
    _cy_solid_fill,
    _hard_masking_numpy,
    _is_row_contiguous,
    _solid_fill_numpy,
    blend_clip,
    blend_multiply,
    blend_normal,
    blend_normal_linear,
    hard_masking,
    solid_fill,
)
from anicrop.config import config
from anicrop.enums import BlendMode
from anicrop.image import Image, ImageFormat
from anicrop.spatial import Region


def test_hard_masking_size_mismatch():
    """Garante que a função rejeite matrizes de tamanhos físicos diferentes."""
    base = Image(np.zeros((10, 10, 3), dtype=np.uint8), ImageFormat.RGB)
    overlay = Image(np.zeros((5, 5, 3), dtype=np.uint8), ImageFormat.RGB)

    with pytest.raises(ValueError, match="Size mismatch"):
        hard_masking(base, overlay)


def test_hard_masking_color_space_mismatch():
    """Garante que a função rejeite misturas de espaços de cor não suportados (ex: RGB com CMYK)."""
    base = Image(np.zeros((10, 10, 3), dtype=np.uint8), ImageFormat.RGB)
    overlay = Image(np.zeros((10, 10, 4), dtype=np.uint8), ImageFormat.CMYK)

    with pytest.raises(NotImplementedError, match="Format mismatch"):
        hard_masking(base, overlay)


def test_hard_masking_opaque_to_opaque():
    """Testa a cópia direta entre duas imagens opacas do mesmo shape (RGB -> RGB)."""
    base_arr = np.zeros((10, 10, 3), dtype=np.uint8)
    over_arr = np.ones((10, 10, 3), dtype=np.uint8) * 255  # Overlay todo branco

    base = Image(base_arr, ImageFormat.RGB)
    overlay = Image(over_arr, ImageFormat.RGB)

    result = hard_masking(base, overlay)

    # A base inteira deve ter sido substituída pelo overlay
    assert np.array_equal(result._data, over_arr)


def test_hard_masking_alpha_to_alpha():
    """Testa o uso da máscara booleana entre imagens do mesmo shape (RGBA -> RGBA)."""
    base_arr = np.zeros((10, 10, 4), dtype=np.uint8)

    # Overlay: Metade esquerda 100% transparente, metade direita vermelho sólido
    over_arr = np.zeros((10, 10, 4), dtype=np.uint8)
    over_arr[:, 5:, 0] = 255  # Canal R (Red) na direita
    over_arr[:, 5:, 3] = 255  # Canal Alpha na direita

    base = Image(base_arr, ImageFormat.RGBA)
    overlay = Image(over_arr, ImageFormat.RGBA)

    result = hard_masking(base, overlay)

    # Metade esquerda deve continuar preta/zerada (não foi copiada)
    assert np.all(result._data[:, :5] == 0)
    # Metade direita deve ser igual ao overlay (vermelha)
    assert np.all(result._data[:, 5:, 0] == 255)
    assert np.all(result._data[:, 5:, 3] == 255)


def test_hard_masking_transparent_overlay_on_opaque_base():
    """Testa colar uma imagem com Alpha em um Canvas sem Alpha (RGBA -> RGB)."""
    # Base: 10x10 verde sólido RGB
    base_arr = np.zeros((10, 10, 3), dtype=np.uint8)
    base_arr[..., 1] = 255

    # Overlay: 10x10 RGBA (Apenas um pixel no canto superior esquerdo é Vermelho, o resto é transparente)
    over_arr = np.zeros((10, 10, 4), dtype=np.uint8)
    over_arr[0, 0] = [255, 0, 0, 255]  # Pixel [0,0] = Vermelho Sólido

    base = Image(base_arr, ImageFormat.RGB)
    overlay = Image(over_arr, ImageFormat.RGBA)

    result = hard_masking(base, overlay)

    # O pixel [0,0] da base deve ter virado vermelho
    assert np.array_equal(result._data[0, 0], [255, 0, 0])
    # Um pixel qualquer fora da máscara (ex: [1,1]) deve continuar verde
    assert np.array_equal(result._data[1, 1], [0, 255, 0])
    # O shape da base deve continuar 3D com 3 canais
    assert result.shape == (10, 10, 3)


def test_hard_masking_opaque_overlay_on_transparent_base():
    """Testa colar uma imagem sem Alpha em um Canvas com Alpha (RGB -> RGBA)."""
    # Base: 10x10 transparente
    base_arr = np.zeros((10, 10, 4), dtype=np.uint8)

    # Overlay: 10x10 azul sólido RGB
    over_arr = np.zeros((10, 10, 3), dtype=np.uint8)
    over_arr[..., 2] = 255

    base = Image(base_arr, ImageFormat.RGBA)
    overlay = Image(over_arr, ImageFormat.RGB)

    result = hard_masking(base, overlay)

    # Os canais RGB da base devem ter recebido o azul
    assert np.all(result._data[..., 2] == 255)
    # O canal Alpha da base deve ficar totalmente opaco (255),
    # pois a sobreposição opaca substitui a transparência.
    assert np.all(result._data[..., 3] == 255)


def test_hard_masking_grayscale():
    """Testa a integração com tons de cinza forçados para 3D (GRAY -> GRAY_ALPHA)."""
    # Base: 10x10 GRAY_ALPHA (2 canais)
    base_arr = np.zeros((10, 10, 2), dtype=np.uint8)

    # Overlay: 10x10 GRAY (inicializado nativamente como 2D pelo usuário/OpenCV)
    over_arr = np.ones((10, 10), dtype=np.uint8) * 128

    base = Image(base_arr, ImageFormat.GRAY_ALPHA)
    # A inicialização da Image deve converter o over_arr para (10, 10, 1) automaticamente
    overlay = Image(over_arr, ImageFormat.GRAY)

    result = hard_masking(base, overlay)

    # O canal de cor (índice 0) deve ser 128
    assert np.all(result._data[..., 0] == 128)
    # O canal alpha (índice 1) deve ficar opaco (255)
    assert np.all(result._data[..., 1] == 255)


# --- Testes para blend_normal ---


def test_blend_normal_size_mismatch_clipping():
    """
    Testa se blend_normal recorta (clip) corretamente quando as imagens
    têm tamanhos diferentes, operando na interseção (min_w, min_h).
    """
    # Base: 10x10 Azul
    base_arr = np.zeros((10, 10, 3), dtype=np.uint8)
    base_arr[..., 2] = 255
    base = Image(base_arr, ImageFormat.RGB)

    # Edit: 20x20 Vermelho (Sò vai usar os primeiros 10x10)
    edit_arr = np.zeros((20, 20, 3), dtype=np.uint8)
    edit_arr[..., 0] = 255
    edit = Image(edit_arr, ImageFormat.RGB)

    blend_normal(base, edit)

    # Base inteira (10x10) deve virar vermelha
    assert np.all(base._data[..., 0] == 255)
    assert np.all(base._data[..., 2] == 0)


def test_blend_normal_alpha_blending_50_percent():
    """
    Testa a matemática do blend: 50% Vermelho sobre Azul = Roxo Escuro/Misturado.
    Formula: Out = Src * alpha + Dst * (1 - alpha)
    """
    # Base: Azul sólido (0, 0, 255)
    base_arr = np.zeros((10, 10, 3), dtype=np.uint8)
    base_arr[..., 2] = 255
    base = Image(base_arr, ImageFormat.RGB)

    # Edit: Vermelho com 50% de Alpha (255, 0, 0, 128)
    # Alpha ~0.502 (128/255)
    edit_arr = np.zeros((10, 10, 4), dtype=np.uint8)
    edit_arr[..., 0] = 255
    edit_arr[..., 3] = 128
    edit = Image(edit_arr, ImageFormat.RGBA)

    blend_normal(base, edit)

    # Calculo esperado:
    # R: 255 * 0.502 + 0 * 0.498 = ~128
    # G: 0
    # B: 0 * 0.502 + 255 * 0.498 = ~127
    px = base._data[0, 0]
    assert 126 <= px[0] <= 129  # Margem de erro de arredondamento
    assert px[1] == 0
    assert 126 <= px[2] <= 129


def test_blend_normal_full_transparency_skipped():
    """Garante que áreas com Alpha 0 no edit não alteram a base."""
    # Base: Branco
    base_arr = np.ones((10, 10, 3), dtype=np.uint8) * 255
    base = Image(base_arr, ImageFormat.RGB)

    # Edit: Preto totalmente transparente
    edit_arr = np.zeros((10, 10, 4), dtype=np.uint8)
    # Alpha já é 0
    edit = Image(edit_arr, ImageFormat.RGBA)

    blend_normal(base, edit)

    # Base continua branca
    assert np.all(base._data == 255)


def test_blend_normal_sets_base_alpha_to_opaque():
    """
    Se a base tem canal Alpha, blend_normal deve forçar o Alpha da base
    para 255 nas áreas afetadas, garantindo opacidade do resultado.
    """
    # Base: Transparente (0,0,0,0)
    base_arr = np.zeros((10, 10, 4), dtype=np.uint8)
    base = Image(base_arr, ImageFormat.RGBA)

    # Edit: Vermelho Opaco
    edit_arr = np.zeros((10, 10, 3), dtype=np.uint8)
    edit_arr[..., 0] = 255
    edit = Image(edit_arr, ImageFormat.RGB)

    blend_normal(base, edit)

    # Base deve ser Vermelha e Opaca
    assert np.all(base._data[..., 0] == 255)
    assert np.all(base._data[..., 3] == 255)


@pytest.mark.parametrize(
    "base_fmt, edit_fmt, edit_alpha, opacity, expected_copyto",
    [
        pytest.param(
            ImageFormat.RGBA,
            ImageFormat.RGBA,
            255,
            1.0,
            True,
            id="rgba_solido_com_opacidade_total_usa_copyto",
        ),
        pytest.param(
            ImageFormat.RGB,
            ImageFormat.RGB,
            None,
            1.0,
            True,
            id="rgb_solido_com_opacidade_total_usa_copyto",
        ),
        pytest.param(
            ImageFormat.RGBA,
            ImageFormat.RGBA,
            128,
            1.0,
            False,
            id="rgba_semi_transparente_nao_usa_copyto",
        ),
        pytest.param(
            ImageFormat.RGBA,
            ImageFormat.RGBA,
            255,
            0.5,
            False,
            id="rgba_solido_com_opacidade_reduzida_nao_usa_copyto",
        ),
    ],
)
def test_blend_normal_fast_path_copyto(
    mocker, base_fmt, edit_fmt, edit_alpha, opacity, expected_copyto
):
    """Valida se o fast-path de np.copyto é ativado exclusivamente para camadas sólidas com opacidade 1.0 no fallback NumPy."""
    mocker.patch("anicrop.blend._HAS_CY_BLEND", False)
    spy_copyto = mocker.spy(np, "copyto")
    base_channels = 4 if base_fmt == ImageFormat.RGBA else 3
    edit_channels = 4 if edit_fmt == ImageFormat.RGBA else 3

    base = Image(np.zeros((10, 10, base_channels), dtype=np.uint8), base_fmt)
    edit_arr = np.full((10, 10, edit_channels), 200, dtype=np.uint8)
    if edit_alpha is not None and edit_channels == 4:
        edit_arr[..., 3] = edit_alpha
    edit = Image(edit_arr, edit_fmt)

    blend_normal(base, edit, opacity=opacity)

    assert spy_copyto.called is expected_copyto


@pytest.mark.parametrize(
    "base_fmt, edit_fmt, edit_color, expected_pixel",
    [
        pytest.param(
            ImageFormat.RGBA,
            ImageFormat.RGB,
            [255, 0, 0],
            [255, 0, 0, 255],
            id="base_rgba_edit_rgb",
        ),
        pytest.param(
            ImageFormat.RGB,
            ImageFormat.RGBA,
            [0, 255, 0, 255],
            [0, 255, 0],
            id="base_rgb_edit_rgba",
        ),
        pytest.param(
            ImageFormat.GRAY, ImageFormat.RGB, [255, 0, 0], [76], id="base_gray_edit_red"
        ),
        pytest.param(
            ImageFormat.RGB,
            ImageFormat.GRAY,
            [128],
            [128, 128, 128],
            id="base_rgb_edit_gray",
        ),
        pytest.param(
            ImageFormat.GRAY, ImageFormat.GRAY, [200], [200], id="base_gray_edit_gray"
        ),
        pytest.param(
            ImageFormat.GRAY_ALPHA,
            ImageFormat.GRAY_ALPHA,
            [200, 255],
            [200, 255],
            id="base_gray_alpha_edit_gray_alpha",
        ),
        pytest.param(
            ImageFormat.RGBA,
            ImageFormat.GRAY_ALPHA,
            [100, 255],
            [100, 100, 100, 255],
            id="base_rgba_edit_gray_alpha",
        ),
        pytest.param(
            ImageFormat.GRAY_ALPHA,
            ImageFormat.RGB,
            [255, 0, 0],
            [76, 255],
            id="base_gray_alpha_edit_rgb",
        ),
    ],
)
def test_blend_normal_formatos_mistos(base_fmt, edit_fmt, edit_color, expected_pixel):
    """Valida se blend_normal harmoniza e converte formatos mistos corretamente."""
    base = Image(np.zeros((10, 10, base_fmt.channels), dtype=np.uint8), base_fmt)
    edit_arr = np.zeros((10, 10, edit_fmt.channels), dtype=np.uint8)
    edit_arr[:] = edit_color
    edit = Image(edit_arr, edit_fmt)

    blend_normal(base, edit, opacity=1.0)

    np.testing.assert_array_equal(base[0, 0], expected_pixel)


def test_blend_clip_rgba_modulates_alpha_and_sets_transparent_white():
    """Valida se blend_clip em RGBA zera o alpha fora da mascara e preenche com branco transparente."""
    base_data = np.full((10, 10, 4), [255, 0, 0, 255], dtype=np.uint8)
    base = Image(base_data, ImageFormat.RGBA)

    # Máscara: metade esquerda ativa (255), metade direita nula (0)
    clip_data = np.zeros((10, 10, 1), dtype=np.uint8)
    clip_data[:, :5] = 255
    clip_mask = Image(clip_data, ImageFormat.GRAY)

    blend_clip(base, clip_mask)

    # Metade esquerda preservada (vermelho opaco)
    np.testing.assert_array_equal(base[5, 2], [255, 0, 0, 255])
    # Metade direita cortada (alpha = 0, cores = branco 255)
    np.testing.assert_array_equal(base[5, 8], [255, 255, 255, 0])


def test_blend_clip_rgb_sets_solid_white_outside_crop():
    """Valida se blend_clip em RGB preenche com branco solido 255 fora da regiao de corte."""
    base_data = np.full((10, 10, 3), [255, 0, 0], dtype=np.uint8)
    base = Image(base_data, ImageFormat.RGB)

    clip_data = np.zeros((10, 10, 1), dtype=np.uint8)
    clip_data[:, :5] = 255
    clip_mask = Image(clip_data, ImageFormat.GRAY)

    blend_clip(base, clip_mask)

    # Metade esquerda preservada (vermelho)
    np.testing.assert_array_equal(base[5, 2], [255, 0, 0])
    # Metade direita cortada (branco solido)
    np.testing.assert_array_equal(base[5, 8], [255, 255, 255])


def test_blend_clip_gray_sets_solid_white_outside_crop():
    """Valida se blend_clip em GRAY preenche com branco 255 fora do corte."""
    base_data = np.zeros((10, 10, 1), dtype=np.uint8)
    base = Image(base_data, ImageFormat.GRAY)

    clip_data = np.zeros((10, 10, 1), dtype=np.uint8)
    clip_data[:, :5] = 255
    clip_mask = Image(clip_data, ImageFormat.GRAY)

    blend_clip(base, clip_mask)

    # Metade esquerda preservada (preto)
    assert base[5, 2, 0] == 0
    # Metade direita cortada (branco 255)
    assert base[5, 8, 0] == 255


def test_solid_fill_preserves_solid_base_and_fills_transparent():
    """Valida se solid_fill preserva a base solida intacta e preenche apenas as areas vazias."""
    base_data = np.zeros((10, 10, 4), dtype=np.uint8)
    base_data[:, :5] = [0, 0, 255, 255]  # Esquerda: Azul sólido
    base = Image(base_data, ImageFormat.RGBA)

    over_data = np.full(
        (10, 10, 4), [255, 0, 0, 255], dtype=np.uint8
    )  # Overlay: Vermelho sólido
    overlay = Image(over_data, ImageFormat.RGBA)

    solid_fill(base, overlay)

    # Esquerda: Permanece Azul sólido da base (intocado)
    np.testing.assert_array_equal(base[5, 2], [0, 0, 255, 255])
    # Direita: Preenchido com Vermelho sólido do overlay
    np.testing.assert_array_equal(base[5, 8], [255, 0, 0, 255])


def test_solid_fill_rejects_antialiasing_fringe():
    """Valida se solid_fill rejeita pixels de penumbra (alpha < 200) do overlay para evitar franjas."""
    base_data = np.zeros((10, 10, 4), dtype=np.uint8)
    base = Image(base_data, ImageFormat.RGBA)

    # Overlay com pixel de antialiasing semitransparente (alpha = 100)
    over_data = np.full((10, 10, 4), [255, 0, 0, 100], dtype=np.uint8)
    overlay = Image(over_data, ImageFormat.RGBA)

    solid_fill(base, overlay)

    # Não deve ter sido copiado (permanece transparente 0)
    np.testing.assert_array_equal(base[5, 5], [0, 0, 0, 0])


def test_hard_masking_subpixel_tolerance():
    """Valida se hard_masking absorve variacao subpixel de ate 2px na intersecao."""
    base = Image(np.zeros((10, 10, 3), dtype=np.uint8), ImageFormat.RGB)
    overlay = Image(np.ones((10, 11, 3), dtype=np.uint8) * 255, ImageFormat.RGB)

    # Nao deve levantar ValueError por diferenca de 1px
    hard_masking(base, overlay)
    assert np.all(base[...] == 255)


def test_solid_fill_subpixel_tolerance():
    """Valida se solid_fill absorve variacao subpixel de ate 2px na costura de panoramas."""
    base = Image(np.zeros((1083, 1921, 4), dtype=np.uint8), ImageFormat.RGBA)
    overlay = Image(
        np.full((1082, 1921, 4), [200, 100, 50, 255], dtype=np.uint8),
        ImageFormat.RGBA,
    )

    # Nao deve levantar ValueError por diferenca de 1px
    solid_fill(base, overlay)
    assert np.all(base[:1082, :1921] == [200, 100, 50, 255])


def test_blend_clip_subpixel_tolerance():
    """Valida se blend_clip absorve variacao subpixel de ate 2px no recorte de camadas."""
    base = Image(np.full((10, 10, 4), 255, dtype=np.uint8), ImageFormat.RGBA)
    overlay = Image(np.full((10, 11, 4), 128, dtype=np.uint8), ImageFormat.RGBA)

    # Nao deve levantar ValueError por diferenca de 1px
    blend_clip(base, overlay)
    assert np.all(base[:10, :10, -1] == 128)


def test_hard_masking_preserves_solid_base_under_transparent_overlay():
    """Valida se hard_masking preserva a base intacta quando o overlay e transparente ou tem penumbra."""
    base_data = np.full((10, 10, 4), [0, 255, 0, 255], dtype=np.uint8)
    base = Image(base_data, ImageFormat.RGBA)

    over_data = np.zeros((10, 10, 4), dtype=np.uint8)
    over_data[0, 0] = [255, 0, 0, 0]
    over_data[0, 1] = [255, 0, 0, 50]
    over_data[0, 2] = [255, 0, 0, 200]
    overlay = Image(over_data, ImageFormat.RGBA)

    hard_masking(base, overlay)

    np.testing.assert_array_equal(base[0, 0], [0, 255, 0, 255])
    np.testing.assert_array_equal(base[0, 1], [0, 255, 0, 255])
    np.testing.assert_array_equal(base[0, 2], [255, 0, 0, 255])


def test_hard_masking_custom_threshold_via_config():
    """Valida se hard_masking obedece ao limiar temporario injetado atraves de config."""
    base_data = np.full((5, 5, 4), [0, 255, 0, 255], dtype=np.uint8)
    base = Image(base_data, ImageFormat.RGBA)

    over_data = np.zeros((5, 5, 4), dtype=np.uint8)
    over_data[0, 0] = [255, 0, 0, 210]
    over_data[0, 1] = [255, 0, 0, 230]
    overlay = Image(over_data, ImageFormat.RGBA)

    with config(hard_mask_threshold=220):
        hard_masking(base, overlay)

    np.testing.assert_array_equal(base[0, 0], [0, 255, 0, 255])
    np.testing.assert_array_equal(base[0, 1], [255, 0, 0, 255])


def test_solid_fill_custom_threshold_via_config():
    """Valida se solid_fill obedece ao limiar de overlay configurado em config."""
    base_data = np.zeros((5, 5, 4), dtype=np.uint8)
    base = Image(base_data, ImageFormat.RGBA)

    over_data = np.zeros((5, 5, 4), dtype=np.uint8)
    over_data[0, 0] = [255, 0, 0, 80]
    over_data[0, 1] = [255, 0, 0, 120]
    overlay = Image(over_data, ImageFormat.RGBA)

    with config(solid_fill_threshold=100):
        solid_fill(base, overlay)

    np.testing.assert_array_equal(base[0, 0], [0, 0, 0, 0])
    np.testing.assert_array_equal(base[0, 1], [255, 0, 0, 255])


@pytest.mark.parametrize(
    ("dtype", "base_val", "over_val", "expected_val"),
    [
        pytest.param(np.uint8, 255, 255, 255, id="uint8"),
        pytest.param(np.uint16, 65535, 65535, 65535, id="uint16"),
        pytest.param(np.float32, 1.0, 1.0, 1.0, id="float32"),
    ],
)
def test_hard_masking_numpy_multi_dtype_parity(dtype, base_val, over_val, expected_val):
    """Valida se hard_masking_numpy processa uint8, uint16 e float32 mantendo a base sob alpha fraco."""
    base_arr = np.zeros((4, 4, 4), dtype=dtype)
    base_arr[..., 1] = base_val
    base_arr[..., 3] = base_val
    base = Image(base_arr, ImageFormat.RGBA)

    over_arr = np.zeros((4, 4, 4), dtype=dtype)
    alpha_fraco = dtype(50 if dtype == np.uint8 else (50 * 257 if dtype == np.uint16 else 50.0 / 255.0))
    alpha_forte = dtype(200 if dtype == np.uint8 else (200 * 257 if dtype == np.uint16 else 200.0 / 255.0))

    over_arr[:, :2, 0] = over_val
    over_arr[:, :2, 3] = alpha_fraco
    over_arr[:, 2:, 0] = over_val
    over_arr[:, 2:, 3] = alpha_forte
    overlay = Image(over_arr, ImageFormat.RGBA)

    _hard_masking_numpy(base, overlay)

    np.testing.assert_array_equal(base[0, 0], [0, base_val, 0, base_val])
    np.testing.assert_array_equal(base[0, 2], [over_val, 0, 0, expected_val])


def test_blend_mode_contains_multiply():
    """Valida se o modo MULTIPLY está devidamente registrado no dicionário BLEND_MODE."""
    assert BlendMode.MULTIPLY in BLEND_MODE
    assert BLEND_MODE[BlendMode.MULTIPLY] is blend_multiply


def test_blend_multiply_white_and_black():
    """Valida se multiplicação de branco por preto resulta em preto."""
    base = Image(np.full((4, 4, 4), 255, dtype=np.uint8), ImageFormat.RGBA)
    overlay = Image(
        np.array([[[0, 0, 0, 255]] * 4] * 4, dtype=np.uint8), ImageFormat.RGBA
    )

    blend_multiply(base, overlay)

    np.testing.assert_array_equal(base[0, 0], [0, 0, 0, 255])


def test_blend_multiply_mid_tones():
    """Valida multiplicação matemática de tons médios com base sólida."""
    base = Image(np.full((2, 2, 3), 128, dtype=np.uint8), ImageFormat.RGB)
    overlay = Image(np.full((2, 2, 3), 128, dtype=np.uint8), ImageFormat.RGB)

    blend_multiply(base, overlay)

    # 128 * 128 / 255 = 64.25 -> 64
    np.testing.assert_array_equal(base[0, 0], [64, 64, 64])


def test_blend_multiply_with_opacity():
    """Valida mesclagem multiply ponderada pela opacidade."""
    base = Image(np.full((2, 2, 3), 200, dtype=np.uint8), ImageFormat.RGB)
    overlay = Image(np.full((2, 2, 3), 100, dtype=np.uint8), ImageFormat.RGB)

    blend_multiply(base, overlay, opacity=0.5)

    # mult = 200 * 100 / 255 = 78.43; out = 0.5 * 200 + 0.5 * 78.43 = 139.2 -> 139
    assert abs(int(base[0, 0, 0]) - 139) <= 1


@pytest.mark.skipif(not _HAS_CY_BLEND, reason="Extensão nativa Cython não compilada")
def test_blend_multiply_cython_parity_rgba():
    """Valida paridade numerica entre implementacoes Cython e NumPy para formato RGBA."""
    rng = np.random.default_rng(123)
    base_raw = rng.integers(20, 240, size=(16, 16, 4), dtype=np.uint8)
    over_raw = rng.integers(20, 240, size=(16, 16, 4), dtype=np.uint8)

    base_np = base_raw.copy()
    base_cy = base_raw.copy()

    _blend_multiply_numpy(base_np, over_raw, 0.8)
    _cy_blend_multiply(base_cy, over_raw, 0.8)

    max_diff = np.max(np.abs(base_np.astype(np.int16) - base_cy.astype(np.int16)))
    assert max_diff <= 1


@pytest.mark.skipif(not _HAS_CY_BLEND, reason="Extensão nativa Cython não compilada")
def test_blend_multiply_cython_parity_rgb():
    """Valida paridade numerica entre implementacoes Cython e NumPy para formato RGB solido."""
    rng = np.random.default_rng(456)
    base_raw = rng.integers(10, 250, size=(16, 16, 3), dtype=np.uint8)
    over_raw = rng.integers(10, 250, size=(16, 16, 3), dtype=np.uint8)

    base_np = base_raw.copy()
    base_cy = base_raw.copy()

    _blend_multiply_numpy(base_np, over_raw, 1.0)
    _cy_blend_multiply(base_cy, over_raw, 1.0)

    max_diff = np.max(np.abs(base_np.astype(np.int16) - base_cy.astype(np.int16)))
    assert max_diff <= 1


@pytest.mark.skipif(not _HAS_CY_BLEND, reason="Extensão nativa Cython não compilada")
def test_blend_multiply_uint16():
    """Valida mesclagem multiply acelerada para profundidade de 16 bits."""
    base_arr = np.full((4, 4, 3), 32768, dtype=np.uint16)
    over_arr = np.full((4, 4, 3), 32768, dtype=np.uint16)

    _cy_blend_multiply(base_arr, over_arr, 1.0)

    # 32768 * 32768 / 65535 = 16384.25 -> ~16384
    assert abs(int(base_arr[0, 0, 0]) - 16384) <= 1


@pytest.mark.skipif(not _HAS_CY_BLEND, reason="Extensão nativa Cython não compilada")
def test_blend_multiply_float32():
    """Valida mesclagem multiply acelerada para profundidade de ponto flutuante float32."""
    base_arr = np.full((4, 4, 3), 0.5, dtype=np.float32)
    over_arr = np.full((4, 4, 3), 0.5, dtype=np.float32)

    _cy_blend_multiply(base_arr, over_arr, 1.0)

    # 0.5 * 0.5 = 0.25
    assert abs(float(base_arr[0, 0, 0]) - 0.25) < 1e-5


@pytest.mark.skipif(not _HAS_CY_BLEND, reason="Extensão nativa Cython não compilada")
def test_blend_multiply_grayscale():
    """Valida mesclagem multiply para imagens em escala de cinza."""
    base_arr = np.full((4, 4, 1), 200, dtype=np.uint8)
    over_arr = np.full((4, 4, 1), 100, dtype=np.uint8)

    _cy_blend_multiply(base_arr, over_arr, 1.0)

    # 200 * 100 / 255 = 78.43 -> 78
    assert abs(int(base_arr[0, 0, 0]) - 78) <= 1


@pytest.mark.skipif(not _HAS_CY_BLEND, reason="Extensão nativa Cython não compilada")
def test_blend_multiply_white_low_alpha_no_overflow():
    """Valida que pixels brancos com alfa baixo nao estouram para preto em RGBA."""
    base = np.array([[[255, 255, 255, 128]]], dtype=np.uint8)
    over = np.array([[[255, 255, 255, 1]]], dtype=np.uint8)

    _cy_blend_multiply(base, over, 1.0)

    assert tuple(base[0, 0]) == (255, 255, 255, 128)


@pytest.mark.skipif(not _HAS_CY_BLEND, reason="Extensão nativa Cython não compilada")
def test_blend_multiply_white_low_alpha_stress_parity():
    """Valida paridade entre NumPy e Cython para cores claras com alfas parciais baixos."""
    rng = np.random.default_rng(999)
    base_raw = np.empty((16, 16, 4), dtype=np.uint8)
    base_raw[..., :3] = rng.integers(250, 256, size=(16, 16, 3), dtype=np.uint8)
    base_raw[..., 3] = rng.integers(1, 33, size=(16, 16), dtype=np.uint8)

    over_raw = np.empty((16, 16, 4), dtype=np.uint8)
    over_raw[..., :3] = rng.integers(250, 256, size=(16, 16, 3), dtype=np.uint8)
    over_raw[..., 3] = rng.integers(1, 33, size=(16, 16), dtype=np.uint8)

    base_np = base_raw.copy()
    base_cy = base_raw.copy()

    _blend_multiply_numpy(base_np, over_raw, 1.0)
    _cy_blend_multiply(base_cy, over_raw, 1.0)

    max_diff = np.max(np.abs(base_np.astype(np.int16) - base_cy.astype(np.int16)))
    assert max_diff <= 6


def test_blend_fallback_raises_when_require_native_enabled(monkeypatch):
    """Valida que falhas no kernel levantam excecao quando ANICROP_REQUIRE_NATIVE esta ativo."""
    monkeypatch.setenv("ANICROP_REQUIRE_NATIVE", "1")
    monkeypatch.setattr("anicrop.blend._HAS_CY_BLEND", True)
    monkeypatch.setattr(
        "anicrop.blend._cy_blend_normal",
        lambda *args: (_ for _ in ()).throw(ValueError("kernel error")),
    )

    base = Image(np.zeros((4, 4, 4), dtype=np.uint8), ImageFormat.RGBA)
    overlay = Image(np.zeros((4, 4, 4), dtype=np.uint8), ImageFormat.RGBA)

    with pytest.raises(ValueError, match="kernel error"):
        blend_normal(base, overlay)


# ==============================================================================
# Regressão: Overflow uint8 (256->0), Strides/Contiguidade e Paridade Cython x NumPy
# ==============================================================================


def _make_strided_view(arr: np.ndarray, mode: str) -> tuple[np.ndarray, np.ndarray]:
    """Cria uma view não contígua por linha e retorna (parent_backing, view)."""
    if mode == "channel_slice":
        h, w, ch = arr.shape
        backing = np.zeros((h, w, ch + 1), dtype=arr.dtype)
        backing[..., :ch] = arr
        backing[..., ch] = 255
        return backing, backing[..., :ch]
    if mode == "flip_x":
        backing = arr[:, ::-1, :].copy()
        return backing, backing[:, ::-1, :]
    if mode == "step_x":
        h, w, ch = arr.shape
        backing = np.zeros((h, w * 2, ch), dtype=arr.dtype)
        backing[:, ::2, :] = arr
        return backing, backing[:, ::2, :]
    if mode == "flip_ch":
        backing = arr[:, :, ::-1].copy()
        return backing, backing[:, :, ::-1]
    if mode == "fortran":
        backing = np.asfortranarray(arr)
        return backing, backing
    raise ValueError(f"Modo desconhecido: {mode}")


def _make_random_u8_pair(
    base_ch: int, edit_ch: int, seed: int = 42, size: tuple[int, int] = (16, 16)
) -> tuple[np.ndarray, np.ndarray]:
    """Gera um par determinístico de arrays uint8 cobrindo bordas 0, 255 e tons médios."""
    rng = np.random.default_rng(seed)
    h, w = size
    base = rng.integers(0, 256, size=(h, w, base_ch), dtype=np.uint8)
    edit = rng.integers(0, 256, size=(h, w, edit_ch), dtype=np.uint8)
    base[0, 0] = 255
    edit[0, 0] = 255
    base[0, 1] = 0
    edit[0, 1] = 0
    return base, edit


@pytest.mark.parametrize(
    ("base_fmt", "edit_fmt", "opacity"),
    [
        pytest.param(ImageFormat.RGB, ImageFormat.RGB, 0.1, id="rgb_rgb_op01"),
        pytest.param(ImageFormat.RGB, ImageFormat.RGB, 0.5, id="rgb_rgb_op05"),
        pytest.param(ImageFormat.RGB, ImageFormat.RGB, 0.99, id="rgb_rgb_op099"),
        pytest.param(ImageFormat.RGB, ImageFormat.RGB, 1.0, id="rgb_rgb_op10"),
        pytest.param(ImageFormat.RGBA, ImageFormat.RGB, 0.5, id="rgba_rgb_op05"),
        pytest.param(ImageFormat.RGBA, ImageFormat.RGB, 0.99, id="rgba_rgb_op099"),
        pytest.param(ImageFormat.RGB, ImageFormat.RGBA, 0.5, id="rgb_rgba_op05"),
        pytest.param(ImageFormat.RGBA, ImageFormat.RGBA, 0.5, id="rgba_rgba_op05"),
        pytest.param(ImageFormat.GRAY, ImageFormat.GRAY, 0.5, id="gray_gray_op05"),
        pytest.param(
            ImageFormat.GRAY_ALPHA, ImageFormat.GRAY_ALPHA, 0.5, id="ga_ga_op05"
        ),
        pytest.param(ImageFormat.PRGBA, ImageFormat.PRGBA, 0.5, id="prgba_prgba_op05"),
        pytest.param(ImageFormat.RGB, ImageFormat.PRGBA, 0.5, id="rgb_prgba_op05"),
        pytest.param(ImageFormat.RGBX, ImageFormat.PRGBA, 0.5, id="rgbx_prgba_op05"),
    ],
)
def test_blend_normal_white_over_white_no_overflow(base_fmt, edit_fmt, opacity):
    """Valida que branco sobre branco com opacidade fracionaria nunca estoura uint8 para zero."""
    base = Image(np.full((4, 4, base_fmt.channels), 255, dtype=np.uint8), base_fmt)
    edit = Image(np.full((4, 4, edit_fmt.channels), 255, dtype=np.uint8), edit_fmt)

    blend_normal(base, edit, opacity=opacity)

    np.testing.assert_array_equal(base[...], 255)


@pytest.mark.parametrize(
    ("base_fmt", "over_fmt", "expected_pixel"),
    [
        pytest.param(ImageFormat.RGB, ImageFormat.RGB, [255, 255, 255], id="rgb_rgb"),
        pytest.param(ImageFormat.RGB, ImageFormat.RGBA, [255, 255, 255], id="rgb_rgba"),
        pytest.param(
            ImageFormat.RGBA, ImageFormat.RGB, [255, 255, 255, 128], id="rgba_rgb"
        ),
        pytest.param(
            ImageFormat.RGBA, ImageFormat.RGBA, [255, 255, 255, 128], id="rgba_rgba"
        ),
        pytest.param(ImageFormat.GRAY, ImageFormat.GRAY, [255], id="gray_gray"),
        pytest.param(
            ImageFormat.GRAY, ImageFormat.GRAY_ALPHA, [255], id="gray_gray_alpha"
        ),
        pytest.param(
            ImageFormat.GRAY_ALPHA, ImageFormat.GRAY, [255, 128], id="gray_alpha_gray"
        ),
        pytest.param(
            ImageFormat.GRAY_ALPHA,
            ImageFormat.GRAY_ALPHA,
            [255, 128],
            id="gray_alpha_gray_alpha",
        ),
    ],
)
def test_hard_masking_fractional_opacity_direct_copy_no_overflow(
    base_fmt, over_fmt, expected_pixel
):
    """Valida que hard_masking copia cor diretamente e ajusta apenas alfa da base com opacity < 1."""
    base = Image(np.full((4, 4, base_fmt.channels), 10, dtype=np.uint8), base_fmt)
    overlay = Image(np.full((4, 4, over_fmt.channels), 255, dtype=np.uint8), over_fmt)

    hard_masking(base, overlay, opacity=0.5)

    np.testing.assert_array_equal(base[0, 0], expected_pixel)


@pytest.mark.parametrize(
    "blend_fn",
    [
        pytest.param(blend_normal, id="blend_normal"),
        pytest.param(blend_normal_linear, id="blend_normal_linear"),
        pytest.param(blend_multiply, id="blend_multiply"),
        pytest.param(hard_masking, id="hard_masking"),
        pytest.param(solid_fill, id="solid_fill"),
    ],
)
@pytest.mark.parametrize(
    "stride_mode",
    [
        pytest.param("channel_slice", id="channel_slice"),
        pytest.param("flip_x", id="flip_x"),
        pytest.param("step_x", id="step_x"),
        pytest.param("flip_ch", id="flip_ch"),
        pytest.param("fortran", id="fortran"),
    ],
)
def test_blend_wrappers_strided_overlay_matches_contiguous(blend_fn, stride_mode):
    """Valida que overlays com strides nao contiguos por linha nao corrompem o resultado."""
    base_raw, over_raw = _make_random_u8_pair(3, 3, seed=77, size=(8, 8))

    ref_base = Image(base_raw.copy(), ImageFormat.RGB)
    blend_fn(ref_base, Image(over_raw.copy(), ImageFormat.RGB), opacity=0.6)

    _, over_strided = _make_strided_view(over_raw, stride_mode)
    test_base = Image(base_raw.copy(), ImageFormat.RGB)
    blend_fn(test_base, Image(over_strided, ImageFormat.RGB), opacity=0.6)

    np.testing.assert_array_equal(test_base[...], ref_base[...])


@pytest.mark.parametrize(
    "blend_fn",
    [
        pytest.param(blend_normal, id="blend_normal"),
        pytest.param(blend_normal_linear, id="blend_normal_linear"),
        pytest.param(blend_multiply, id="blend_multiply"),
        pytest.param(hard_masking, id="hard_masking"),
        pytest.param(solid_fill, id="solid_fill"),
    ],
)
@pytest.mark.parametrize(
    "stride_mode",
    [
        pytest.param("channel_slice", id="channel_slice"),
        pytest.param("flip_x", id="flip_x"),
        pytest.param("step_x", id="step_x"),
        pytest.param("flip_ch", id="flip_ch"),
        pytest.param("fortran", id="fortran"),
    ],
)
def test_blend_wrappers_strided_base_mutates_in_place(blend_fn, stride_mode):
    """Valida que base nao contigua por linha muta in-place e coincide com a referencia contigua."""
    base_raw, over_raw = _make_random_u8_pair(3, 3, seed=88, size=(8, 8))

    ref_base = Image(base_raw.copy(), ImageFormat.RGB)
    blend_fn(ref_base, Image(over_raw.copy(), ImageFormat.RGB), opacity=0.6)

    backing, base_strided = _make_strided_view(base_raw, stride_mode)
    test_base = Image(base_strided, ImageFormat.RGB)
    blend_fn(test_base, Image(over_raw.copy(), ImageFormat.RGB), opacity=0.6)

    assert np.shares_memory(test_base[...], backing)
    np.testing.assert_allclose(test_base[...], ref_base[...], atol=1)


def test_blend_normal_2d_subregion_view_preserves_surrounding_pixels():
    """Valida que blend em sub-regiao 2D (buffer.view) mantem contiguidade por linha e preserva vizinhos."""
    canvas = Image(np.full((12, 12, 3), [10, 20, 30], dtype=np.uint8), ImageFormat.RGB)
    patch = Image(np.full((4, 4, 3), [210, 220, 230], dtype=np.uint8), ImageFormat.RGB)

    sub_view = canvas.view(Region.from_rect(4, 4, 4, 4))
    assert _is_row_contiguous(sub_view[...]) is True
    assert sub_view[...].flags.c_contiguous is False

    blend_normal(sub_view, patch, opacity=0.5)

    np.testing.assert_array_equal(canvas[0, 0], [10, 20, 30])
    np.testing.assert_array_equal(canvas[5, 5], [110, 120, 130])


@pytest.mark.skipif(not _HAS_CY_BLEND, reason="Extensão nativa Cython não compilada")
@pytest.mark.parametrize(
    ("kernel", "args_extra"),
    [
        pytest.param(_cy_blend_normal, (0.5,), id="blend_normal"),
        pytest.param(_cy_blend_multiply, (0.5,), id="blend_multiply"),
        pytest.param(_cy_blend_normal_linear, (0.5,), id="blend_normal_linear"),
        pytest.param(_cy_blend_normal_prgba, (0.5,), id="blend_normal_prgba"),
        pytest.param(_cy_blend_prgba_over_opaque, (0.5,), id="blend_prgba_over_opaque"),
        pytest.param(_cy_hard_masking, (0.5, 128), id="hard_masking"),
        pytest.param(_cy_solid_fill, (1.0, 200), id="solid_fill"),
    ],
)
def test_native_blend_rejects_non_row_contiguous_directly(kernel, args_extra):
    """Valida que chamadas diretas aos kernels Cython rejeitam views nao contiguas por linha."""
    base = np.zeros((4, 4, 4), dtype=np.uint8)
    over_flipped = np.full((4, 4, 4), 200, dtype=np.uint8)[:, ::-1, :]

    with pytest.raises(ValueError, match="contígu"):
        kernel(base, over_flipped, *args_extra)


@pytest.mark.skipif(not _HAS_CY_BLEND, reason="Extensão nativa Cython não compilada")
@pytest.mark.parametrize(
    ("base_ch", "edit_ch", "opacity", "atol"),
    [
        pytest.param(3, 3, 0.25, 1, id="rgb_rgb_op025"),
        pytest.param(3, 3, 0.5, 1, id="rgb_rgb_op05"),
        pytest.param(3, 3, 0.8, 1, id="rgb_rgb_op08"),
        pytest.param(3, 3, 1.0, 0, id="rgb_rgb_op10"),
        pytest.param(4, 3, 0.5, 1, id="rgba_rgb_op05"),
        pytest.param(4, 3, 1.0, 0, id="rgba_rgb_op10"),
        pytest.param(3, 4, 0.5, 1, id="rgb_rgba_op05"),
        pytest.param(3, 4, 1.0, 1, id="rgb_rgba_op10"),
        pytest.param(4, 4, 0.5, 2, id="rgba_rgba_op05"),
        pytest.param(4, 4, 1.0, 2, id="rgba_rgba_op10"),
        pytest.param(1, 1, 0.5, 1, id="gray_gray_op05"),
        pytest.param(2, 2, 0.5, 2, id="ga_ga_op05"),
        pytest.param(1, 3, 0.5, 1, id="gray_rgb_op05"),
        pytest.param(3, 1, 0.5, 1, id="rgb_gray_op05"),
    ],
)
def test_blend_normal_cython_numpy_parity_u8(base_ch, edit_ch, opacity, atol):
    """Valida paridade numerica entre Cython e NumPy para blend_normal em uint8."""
    base_raw, edit_raw = _make_random_u8_pair(base_ch, edit_ch, seed=101, size=(16, 16))
    base_np = base_raw.copy()
    base_cy = base_raw.copy()

    _blend_normal_numpy(base_np, edit_raw, opacity)
    _cy_blend_normal(base_cy, edit_raw, opacity)

    max_diff = int(np.max(np.abs(base_np.astype(np.int16) - base_cy.astype(np.int16))))
    assert max_diff <= atol


@pytest.mark.skipif(not _HAS_CY_BLEND, reason="Extensão nativa Cython não compilada")
@pytest.mark.parametrize(
    ("dtype", "scale", "atol"),
    [
        pytest.param(np.uint16, 65535.0, 1.0, id="uint16"),
        pytest.param(np.float32, 1.0, 1e-5, id="float32"),
    ],
)
def test_blend_normal_cython_numpy_parity_high_bitdepth(dtype, scale, atol):
    """Valida paridade numerica entre Cython e NumPy para blend_normal em uint16 e float32."""
    rng = np.random.default_rng(202)
    base_raw = (rng.random((12, 12, 4)) * scale).astype(dtype)
    edit_raw = (rng.random((12, 12, 4)) * scale).astype(dtype)
    base_np = base_raw.copy()
    base_cy = base_raw.copy()

    _blend_normal_numpy(base_np, edit_raw, 0.6)
    _cy_blend_normal(base_cy, edit_raw, 0.6)

    np.testing.assert_allclose(base_cy, base_np, atol=atol)


@pytest.mark.skipif(not _HAS_CY_BLEND, reason="Extensão nativa Cython não compilada")
@pytest.mark.parametrize("opacity", [pytest.param(0.5, id="op05"), pytest.param(1.0, id="op10")])
def test_blend_prgba_cython_numpy_parity(opacity):
    """Valida paridade numerica entre Cython e NumPy para blend PRGBA e PRGBA sobre RGB/RGBX."""
    rng = np.random.default_rng(303)
    base_alpha = rng.integers(0, 256, size=(12, 12, 1), dtype=np.uint8)
    edit_alpha = rng.integers(0, 256, size=(12, 12, 1), dtype=np.uint8)
    base_rgb = (rng.integers(0, 256, size=(12, 12, 3)) * base_alpha // 255).astype(np.uint8)
    edit_rgb = (rng.integers(0, 256, size=(12, 12, 3)) * edit_alpha // 255).astype(np.uint8)
    base_prgba = np.concatenate([base_rgb, base_alpha], axis=-1)
    edit_prgba = np.concatenate([edit_rgb, edit_alpha], axis=-1)

    np_out = base_prgba.copy()
    cy_out = base_prgba.copy()
    _blend_normal_prgba_numpy(np_out, edit_prgba, opacity)
    _cy_blend_normal_prgba(cy_out, edit_prgba, opacity)
    assert int(np.max(np.abs(np_out.astype(np.int16) - cy_out.astype(np.int16)))) <= 1

    opaque_base = rng.integers(0, 256, size=(12, 12, 3), dtype=np.uint8)
    np_opq = opaque_base.copy()
    cy_opq = opaque_base.copy()
    _blend_prgba_over_opaque_numpy(np_opq, edit_prgba, opacity)
    _cy_blend_prgba_over_opaque(cy_opq, edit_prgba, opacity)
    assert int(np.max(np.abs(np_opq.astype(np.int16) - cy_opq.astype(np.int16)))) <= 1


@pytest.mark.skipif(not _HAS_CY_BLEND, reason="Extensão nativa Cython não compilada")
@pytest.mark.parametrize(
    ("base_ch", "edit_ch"),
    [
        pytest.param(3, 3, id="rgb_rgb"),
        pytest.param(4, 4, id="rgba_rgba"),
    ],
)
def test_blend_normal_linear_cython_numpy_parity(base_ch, edit_ch):
    """Valida paridade numerica entre Cython e NumPy para blend_normal_linear."""
    base_raw, edit_raw = _make_random_u8_pair(base_ch, edit_ch, seed=404, size=(12, 12))
    base_np = base_raw.copy()
    base_cy = base_raw.copy()

    _blend_normal_linear_numpy(base_np, edit_raw, 0.6)
    _cy_blend_normal_linear(base_cy, edit_raw, 0.6)

    # A tabela LIN_TO_SRGB tem 4096 entradas (quantizacao de ate ~4 niveis sRGB em tons muito escuros)
    max_diff = int(np.max(np.abs(base_np.astype(np.int16) - base_cy.astype(np.int16))))
    assert max_diff <= 4


@pytest.mark.skipif(not _HAS_CY_BLEND, reason="Extensão nativa Cython não compilada")
@pytest.mark.parametrize(
    ("base_fmt", "over_fmt", "opacity"),
    [
        pytest.param(ImageFormat.RGB, ImageFormat.RGB, 0.5, id="rgb_rgb_op05"),
        pytest.param(ImageFormat.RGB, ImageFormat.RGB, 1.0, id="rgb_rgb_op10"),
        pytest.param(ImageFormat.RGBA, ImageFormat.RGB, 0.5, id="rgba_rgb_op05"),
        pytest.param(ImageFormat.RGB, ImageFormat.RGBA, 0.5, id="rgb_rgba_op05"),
        pytest.param(ImageFormat.RGBA, ImageFormat.RGBA, 0.5, id="rgba_rgba_op05"),
        pytest.param(ImageFormat.RGBA, ImageFormat.RGBA, 1.0, id="rgba_rgba_op10"),
        pytest.param(ImageFormat.GRAY, ImageFormat.GRAY, 0.5, id="gray_gray_op05"),
        pytest.param(
            ImageFormat.GRAY_ALPHA, ImageFormat.GRAY_ALPHA, 0.5, id="ga_ga_op05"
        ),
    ],
)
def test_hard_masking_cython_numpy_parity(base_fmt, over_fmt, opacity):
    """Valida paridade exata entre Cython e NumPy para hard_masking em todos os formatos."""
    base_raw, over_raw = _make_random_u8_pair(
        base_fmt.channels, over_fmt.channels, seed=505, size=(12, 12)
    )
    img_np = Image(base_raw.copy(), base_fmt)
    img_cy = Image(base_raw.copy(), base_fmt)
    overlay = Image(over_raw, over_fmt)

    _hard_masking_numpy(img_np, overlay, opacity=opacity, threshold=128)
    _cy_hard_masking(img_cy[...], overlay[...], opacity, 128)

    np.testing.assert_array_equal(img_cy[...], img_np[...])


@pytest.mark.skipif(not _HAS_CY_BLEND, reason="Extensão nativa Cython não compilada")
@pytest.mark.parametrize(
    ("base_fmt", "over_fmt"),
    [
        pytest.param(ImageFormat.RGBA, ImageFormat.RGBA, id="rgba_rgba"),
        pytest.param(ImageFormat.RGBA, ImageFormat.RGB, id="rgba_rgb"),
        pytest.param(ImageFormat.RGB, ImageFormat.RGBA, id="rgb_rgba"),
        pytest.param(ImageFormat.RGB, ImageFormat.RGB, id="rgb_rgb"),
        pytest.param(ImageFormat.GRAY_ALPHA, ImageFormat.GRAY_ALPHA, id="ga_ga"),
    ],
)
def test_solid_fill_cython_numpy_parity(base_fmt, over_fmt):
    """Valida paridade exata entre Cython e NumPy para solid_fill em todos os formatos."""
    base_raw, over_raw = _make_random_u8_pair(
        base_fmt.channels, over_fmt.channels, seed=606, size=(12, 12)
    )
    img_np = Image(base_raw.copy(), base_fmt)
    img_cy = Image(base_raw.copy(), base_fmt)
    overlay = Image(over_raw, over_fmt)

    _solid_fill_numpy(img_np, overlay, opacity=1.0, threshold=200)
    _cy_solid_fill(img_cy[...], overlay[...], 1.0, 200)

    np.testing.assert_array_equal(img_cy[...], img_np[...])


@pytest.mark.skipif(not _HAS_CY_BLEND, reason="Extensão nativa Cython não compilada")
@pytest.mark.parametrize(
    "opacity",
    [
        pytest.param(1.0, id="op10"),
        pytest.param(0.5, id="op05"),
        pytest.param(0.1, id="op01"),
    ],
)
def test_blend_normal_rgba_exhaustive_alpha_grid_cython_numpy_parity(opacity):
    """Valida paridade <= 1 entre Cython e NumPy em toda a grade 256x256 de alfas RGBA->RGBA."""
    vals = np.arange(256, dtype=np.uint8)
    ae, ab = np.meshgrid(vals, vals)

    base_cy = np.zeros((256, 256, 4), dtype=np.uint8)
    base_cy[..., 1] = 255
    base_cy[..., 3] = ab
    edit = np.zeros((256, 256, 4), dtype=np.uint8)
    edit[..., 0] = 255
    edit[..., 3] = ae

    base_np = base_cy.copy()
    _cy_blend_normal(base_cy, edit, opacity)
    _blend_normal_numpy(base_np, edit, opacity)

    max_diff = int(np.max(np.abs(base_cy.astype(np.int16) - base_np.astype(np.int16))))
    assert max_diff <= 1


@pytest.mark.skipif(not _HAS_CY_BLEND, reason="Extensão nativa Cython não compilada")
@pytest.mark.parametrize(
    ("base_ch", "edit_ch"),
    [
        pytest.param(4, 4, id="rgba_rgba"),
        pytest.param(4, 3, id="rgba_rgb"),
        pytest.param(3, 4, id="rgb_rgba"),
        pytest.param(2, 2, id="ga_ga"),
        pytest.param(4, 2, id="rgba_ga"),
        pytest.param(2, 4, id="ga_rgba"),
    ],
)
@pytest.mark.parametrize(
    "opacity",
    [
        pytest.param(1.0, id="op10"),
        pytest.param(0.5, id="op05"),
        pytest.param(0.1, id="op01"),
    ],
)
def test_blend_normal_low_alpha_cython_numpy_parity(base_ch, edit_ch, opacity):
    """Valida paridade <= 1 entre Cython e NumPy sob alfas baixos (0..24) em varios formatos."""
    rng = np.random.default_rng(707)
    base_raw = rng.integers(0, 256, (16, 16, base_ch), dtype=np.uint8)
    edit_raw = rng.integers(0, 256, (16, 16, edit_ch), dtype=np.uint8)
    base_raw[..., -1] = rng.integers(0, 25, (16, 16), dtype=np.uint8)
    edit_raw[..., -1] = rng.integers(0, 25, (16, 16), dtype=np.uint8)

    base_cy = base_raw.copy()
    base_np = base_raw.copy()
    _cy_blend_normal(base_cy, edit_raw, opacity)
    _blend_normal_numpy(base_np, edit_raw, opacity)

    max_diff = int(np.max(np.abs(base_cy.astype(np.int16) - base_np.astype(np.int16))))
    assert max_diff <= 1
