import copy

import numpy as np
import pytest

from anicrop.canvas import Canvas
from anicrop.command import FieldSnapshotCommand
from anicrop.effect import Effect
from anicrop.enums import ImageFormat
from anicrop.image import Image
from anicrop.layer import EditLayer, Layer
from anicrop.mask import Mask
from anicrop.render import CanvasRender
from anicrop.spatial import Region
from anicrop.transform import mat_translation


def make_target_image(
    w: int = 20, h: int = 20, alpha: int = 255, fmt: ImageFormat = ImageFormat.RGBA
) -> Image:
    channels = 4 if fmt == ImageFormat.RGBA else 2
    data = np.full((h, w, channels), 200, dtype=np.uint8)
    data[..., -1] = alpha
    return Image(data, fmt)


def make_mask_image(
    w: int = 20, h: int = 20, value: int = 255, fmt: ImageFormat = ImageFormat.GRAY
) -> Image:
    channels = fmt.channels
    data = np.full((h, w, channels), value, dtype=np.uint8)
    return Image(data, fmt)


def test_mask_inherits_from_edit_layer():
    """Valida se a classe Mask herda corretamente de EditLayer e preserva atributos espaciais."""
    mask_img = make_mask_image(30, 40)
    region = Region.from_rect(5, 5, 30, 40)
    matrix = np.identity(3, dtype=np.float32)
    mask = Mask(mask_img, region=region, matrix=matrix, name="CustomMask")

    assert isinstance(mask, EditLayer)
    assert mask.image.size == (30, 40)
    assert mask.region == Region.from_rect(5, 5, 30, 40)
    assert mask.name == "CustomMask"
    assert mask.get_padding() == (0, 0, 0, 0)
    assert mask.invert is False


@pytest.mark.parametrize(
    "mask_value, initial_alpha, invert, expected_alpha",
    [
        pytest.param(255, 255, False, 255, id="mascara_branca_mantem_opacidade_total"),
        pytest.param(0, 255, False, 0, id="mascara_preta_torna_totalmente_transparente"),
        pytest.param(
            128, 255, False, 128, id="mascara_cinza_reduz_opacidade_pela_metade"
        ),
        pytest.param(128, 100, False, 50, id="mascara_cinza_modula_alfa_preexistente"),
        pytest.param(0, 255, True, 255, id="mascara_preta_invertida_mantem_opacidade"),
        pytest.param(
            255, 255, True, 0, id="mascara_branca_invertida_torna_transparente"
        ),
    ],
)
def test_mask_apply_rgba_modulation(mask_value, initial_alpha, invert, expected_alpha):
    """Valida modulação do canal alfa em imagens RGBA de acordo com o valor da máscara e flag invert."""
    target = make_target_image(10, 10, alpha=initial_alpha, fmt=ImageFormat.RGBA)
    mask_img = make_mask_image(10, 10, value=mask_value, fmt=ImageFormat.GRAY)
    region = Region.from_size(10, 10)
    matrix = np.identity(3, dtype=np.float32)
    mask = Mask(mask_img, region, matrix, invert=invert)

    result = mask.apply_modulation(target, mask_img)

    assert result is target
    np.testing.assert_array_equal(result[..., -1], expected_alpha)


@pytest.mark.parametrize(
    "mask_format",
    [
        pytest.param(ImageFormat.GRAY, id="mascara_gray_1_canal"),
        pytest.param(ImageFormat.GRAY_ALPHA, id="mascara_gray_alpha_2_canais"),
        pytest.param(ImageFormat.RGB, id="mascara_rgb_3_canais"),
        pytest.param(ImageFormat.RGBA, id="mascara_rgba_4_canais"),
    ],
)
def test_mask_apply_supports_all_mask_formats(mask_format):
    """Valida se Mask extrai corretamente a luminância de qualquer formato de imagem suportado."""
    target = make_target_image(10, 10, alpha=255, fmt=ImageFormat.RGBA)
    mask_img = make_mask_image(10, 10, value=0, fmt=mask_format)
    region = Region.from_size(10, 10)
    matrix = np.identity(3, dtype=np.float32)
    mask = Mask(mask_img, region, matrix)

    result = mask.apply_modulation(target, mask_img)

    np.testing.assert_array_equal(result[..., -1], 0)


def test_mask_merge_with_another_mask_unifies_regions():
    """Valida se merge de duas instâncias de Mask unifica suas regiões e combina suas imagens."""
    mask_img1 = make_mask_image(10, 10, value=255)
    mask1 = Mask(mask_img1, Region.from_rect(0, 0, 10, 10), np.identity(3))

    mask_img2 = make_mask_image(10, 10, value=128)
    mask2 = Mask(mask_img2, Region.from_rect(10, 0, 10, 10), np.identity(3))

    matrix = np.identity(3, dtype=np.float32)
    merged = mask1.merge(mask2, matrix)

    assert merged is not None
    assert merged.region == Region.from_rect(0, 0, 20, 10)
    assert merged.image.size == (20, 10)
    assert merged.matrix is matrix
    np.testing.assert_array_equal(merged.image[:10, :10, 0], 255)
    np.testing.assert_array_equal(merged.image[:10, 10:20, 0], 128)


def test_mask_merge_with_incompatible_effect_returns_none():
    """Valida se merge retorna None quando o efeito fornecido não for uma Mask."""

    class FakeEffect(Effect):
        def __init__(self):
            super().__init__(visible=True, name="FakeEffect")
            self.matrix = np.identity(3, dtype=np.float32)

        def get_padding(self):
            return (0, 0, 0, 0)

        def apply(self, img, mat=None):
            return img

        def merge(self, other, mat):
            return None

    mask_img = make_mask_image(10, 10)
    mask = Mask(mask_img, Region.from_size(10, 10), np.identity(3))

    result = mask.merge(FakeEffect(), np.identity(3))

    assert result is None


def test_mask_indexing_supports_slice_ellipsis_and_region():
    """Valida se Mask.__getitem__ e __setitem__ operam com slices, Ellipsis e Region."""
    mask_img = make_mask_image(20, 20, value=255)
    mask = Mask(mask_img, Region.from_size(20, 20), np.identity(3))

    # 1. Slicing convencional
    mask[0:10, 0:10] = 0
    assert mask[5, 5, 0] == 0
    assert mask[15, 15, 0] == 255

    # 2. Indexação com Region
    sub_region = Region.from_rect(10, 10, 5, 5)
    mask[sub_region] = 50
    assert mask[12, 12, 0] == 50

    # 3. Ellipsis
    mask[...] = 100
    np.testing.assert_array_equal(mask[...], 100)


def test_mask_apply_when_invisible_returns_original_image():
    """Valida se Mask.apply com visible=False retorna a imagem intacta sem modular."""
    target = make_target_image(10, 10, alpha=255, fmt=ImageFormat.RGBA)
    mask_img = make_mask_image(10, 10, value=0, fmt=ImageFormat.GRAY)
    mask = Mask(mask_img, Region.from_size(10, 10), np.identity(3), visible=False)

    result = mask.apply(target, np.identity(3))

    assert result is target
    np.testing.assert_array_equal(result[..., -1], 255)


def test_mask_copy_and_equality():
    """Valida se copy.copy em Mask preserva igualdade estrutural com desacoplamento de matriz."""
    mask_img = make_mask_image(10, 10, value=255)
    m1 = Mask(mask_img, Region.from_size(10, 10), np.identity(3))
    m2 = copy.copy(m1)

    assert m1 == m2
    assert m1 is not m2
    assert m1.local_matrix is not m2.local_matrix
    np.testing.assert_array_equal(m1.local_matrix, m2.local_matrix)


def test_mask_inequality_on_attributes():
    """Valida se mutações de atributos em Mask quebram a igualdade de snapshot."""
    mask_img = make_mask_image(10, 10, value=255)
    m1 = Mask(mask_img, Region.from_size(10, 10), np.identity(3))
    m2 = copy.copy(m1)
    m2.invert = True

    assert m1 != m2


def test_mask_field_snapshot_no_false_positive_with_mask():
    """Valida que FieldSnapshotCommand('_mask') nao acusa falsa alteracao em camadas com mascara."""
    layer = Layer(make_target_image())
    layer.set_mask(make_mask_image(), Region.from_size(20, 20))

    cmd = FieldSnapshotCommand.for_fields("_mask")("set_mask", layer)
    cmd.seal()

    assert not cmd.has_changes()


def test_mask_copy_with_offset_region_does_not_double_translation():
    """Valida que copy.copy em Mask com region deslocada preserva matrix, local_matrix e igualdade."""
    mask_img = make_mask_image(10, 10, value=255)
    region = Region.from_rect(50, 30, 10, 10)
    m1 = Mask(mask_img, region, mat_translation(5, 7))
    m2 = copy.copy(m1)
    m3 = copy.copy(m2)

    assert m1 == m2
    assert m2 == m3
    assert m2.matrix is not m1.matrix
    np.testing.assert_array_equal(m2.matrix, m1.matrix)
    np.testing.assert_array_equal(m2.local_matrix, m1.local_matrix)
    np.testing.assert_array_equal(m3.local_matrix, m1.local_matrix)
    assert m2.projected_region(np.identity(3)) == m1.projected_region(np.identity(3))


def test_mask_field_snapshot_preserves_offset_mask_matrix():
    """Valida que FieldSnapshotCommand('_mask') nao desloca a matriz de mascaras no undo."""
    layer = Layer(make_target_image(40, 40))
    layer.set_mask(make_mask_image(10, 10), Region.from_rect(15, 10, 10, 10))
    assert layer.mask is not None
    expected_local = layer.mask.local_matrix.copy()

    cmd = FieldSnapshotCommand.for_fields("_mask")("set_mask", layer)
    cmd.seal()
    cmd.undo()

    assert not cmd.has_changes()
    assert layer.mask is not None
    np.testing.assert_array_equal(layer.mask.local_matrix, expected_local)


@pytest.mark.parametrize(
    "dtype, max_val, half_val, expected_alpha, atol",
    [
        pytest.param(np.uint8, 255, 128, 128, 1, id="uint8"),
        pytest.param(np.uint16, 65535, 32768, 32768, 1, id="uint16"),
        pytest.param(np.float32, 1.0, 0.5, 0.5, 1e-4, id="float32"),
    ],
)
def test_mask_apply_modulation_multi_dtype(dtype, max_val, half_val, expected_alpha, atol):
    """Valida modulacao de alfa por Mask preservando escala e dtype em uint8, uint16 e float32."""
    target = Image(np.full((8, 8, 4), max_val, dtype=dtype), ImageFormat.RGBA)
    mask_img = Image(np.full((8, 8, 1), half_val, dtype=dtype), ImageFormat.GRAY)
    mask = Mask(mask_img, Region.from_size(8, 8), np.identity(3, dtype=np.float32))

    result = mask.apply_modulation(target, mask_img)

    assert result.dtype == dtype
    np.testing.assert_allclose(result[..., -1], expected_alpha, atol=atol)


def test_mask_apply_modulation_does_not_corrupt_rgb_without_alpha():
    """Valida que apply_modulation nao corrompe o canal azul de uma imagem RGB sem alfa."""
    rgb_data = np.full((6, 6, 3), [10, 20, 200], dtype=np.uint8)
    target = Image(rgb_data, ImageFormat.RGB)
    mask_img = make_mask_image(6, 6, value=0, fmt=ImageFormat.GRAY)
    mask = Mask(mask_img, Region.from_size(6, 6), np.identity(3, dtype=np.float32))

    result = mask.apply_modulation(target, mask_img)

    assert result is target
    np.testing.assert_array_equal(result[...], np.full((6, 6, 3), [10, 20, 200], dtype=np.uint8))


def test_mask_apply_modulation_prgba_modulates_all_channels():
    """Valida que apply_modulation em PRGBA escala RGB e alfa preservando pre-multiplicacao."""
    target = Image(np.full((6, 6, 4), [200, 100, 50, 255], dtype=np.uint8), ImageFormat.PRGBA)
    mask_img = make_mask_image(6, 6, value=128, fmt=ImageFormat.GRAY)
    mask = Mask(mask_img, Region.from_size(6, 6), np.identity(3, dtype=np.float32))

    result = mask.apply_modulation(target, mask_img)

    np.testing.assert_allclose(result[0, 0], [100, 50, 25, 128], atol=1)


@pytest.mark.parametrize(
    "fmt, pixel, expected_alpha",
    [
        pytest.param(ImageFormat.BGR, [0, 0, 255], 76, id="bgr_vermelho_puro"),
        pytest.param(ImageFormat.BGRA, [0, 0, 255, 255], 76, id="bgra_vermelho_puro"),
        pytest.param(ImageFormat.RGBX, [255, 0, 0, 255], 76, id="rgbx_vermelho_puro"),
        pytest.param(ImageFormat.PRGBA, [128, 0, 0, 128], 76, id="prgba_vermelho_meio_alfa"),
    ],
)
def test_mask_extract_luma_handles_bgr_rgbx_and_prgba_formats(fmt, pixel, expected_alpha):
    """Valida extracao correta de luminancia para mascaras em BGR, BGRA, RGBX e PRGBA."""
    target = make_target_image(6, 6, alpha=255, fmt=ImageFormat.RGBA)
    mask_data = np.full((6, 6, fmt.channels), pixel, dtype=np.uint8)
    mask_img = Image(mask_data, fmt)
    mask = Mask(mask_img, Region.from_size(6, 6), np.identity(3, dtype=np.float32))

    result = mask.apply_modulation(target, mask_img)

    np.testing.assert_allclose(result[..., -1], expected_alpha, atol=2)


@pytest.mark.parametrize(
    "dtype, orig_val, filt_val, mask_val, expected, atol",
    [
        pytest.param(np.uint8, 0, 200, 128, 100, 1, id="uint8"),
        pytest.param(np.uint16, 0, 40000, 32768, 20000, 2, id="uint16"),
        pytest.param(np.float32, 0.0, 0.8, 0.5, 0.4, 1e-4, id="float32"),
    ],
)
def test_mask_modulate_blend_multi_dtype(dtype, orig_val, filt_val, mask_val, expected, atol):
    """Valida modulate_blend preservando dtype e interpolacao em uint8, uint16 e float32."""
    orig = Image(np.full((6, 6, 4), orig_val, dtype=dtype), ImageFormat.RGBA)
    filt = Image(np.full((6, 6, 4), filt_val, dtype=dtype), ImageFormat.RGBA)
    mask_img = Image(np.full((6, 6, 1), mask_val, dtype=dtype), ImageFormat.GRAY)
    mask = Mask(mask_img, Region.from_size(6, 6), np.identity(3, dtype=np.float32))

    blended = mask.modulate_blend(orig, filt)

    assert blended.dtype == dtype
    np.testing.assert_allclose(blended[...], expected, atol=atol)


@pytest.mark.parametrize(
    "dtype, val",
    [
        pytest.param(np.uint16, 50000, id="uint16"),
        pytest.param(np.float32, 0.75, id="float32"),
    ],
)
def test_mask_merge_preserves_dtype(dtype, val):
    """Valida que Mask.merge preserva o dtype original ao combinar duas mascaras."""
    m1 = Mask(
        Image(np.full((4, 4, 1), val, dtype=dtype), ImageFormat.GRAY),
        Region.from_rect(0, 0, 4, 4),
        np.identity(3, dtype=np.float32),
    )
    m2 = Mask(
        Image(np.full((4, 4, 1), val, dtype=dtype), ImageFormat.GRAY),
        Region.from_rect(4, 0, 4, 4),
        np.identity(3, dtype=np.float32),
    )

    merged = m1.merge(m2, np.identity(3, dtype=np.float32))

    assert merged is not None
    assert merged.image.dtype == dtype
    np.testing.assert_allclose(merged.image[...], val)


def test_render_rgb_layer_with_mask_promotes_alpha_without_corrupting_blue():
    """Valida que renderizar camada RGB com Mask promove alfa e preserva cor sem corromper o canal azul."""
    canvas = Canvas.from_size(10, 10, bg_color=(0, 255, 0, 255))
    layer = Layer(Image(np.full((10, 10, 3), [10, 20, 200], dtype=np.uint8), ImageFormat.RGB))
    layer.set_mask(make_mask_image(10, 10, value=0, fmt=ImageFormat.GRAY), Region.from_size(10, 10))

    rendered = CanvasRender().render_scene([layer], canvas)

    np.testing.assert_array_equal(rendered[5, 5], [0, 255, 0, 255])
