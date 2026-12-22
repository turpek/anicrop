from __future__ import annotations

import cv2
import numpy as np
import pytest

from anicrop import Document, Image, ImageFormat, Viewer, Viewport


def test_viewer_init_sets_canvas_and_creates_window(mocker):
    """Valida que Viewer vincula o canvas na viewport e cria a janela OpenCV com o nome do documento."""
    named_window = mocker.patch("anicrop.viewer.cv2.namedWindow")
    mocker.patch("anicrop.viewer.cv2.destroyWindow")
    doc = Document("TesteViewer", 100, 80)
    vp = Viewport((200, 150))

    viewer = Viewer(doc, vp)

    assert viewer.window_name == "Anicrop: TesteViewer"
    assert vp._canvas is doc.canvas
    named_window.assert_called_once()


def test_viewer_show_renders_bgr_image(mocker):
    """Valida que Viewer.show exibe o array BGR retornado por doc.preview na janela."""
    mocker.patch("anicrop.viewer.cv2.namedWindow")
    mocker.patch("anicrop.viewer.cv2.destroyWindow")
    imshow = mocker.patch("anicrop.viewer.cv2.imshow")
    doc = Document("PreviewDoc", 40, 30)
    vp = Viewport((40, 30), canvas=doc.canvas)
    preview_img = Image(np.full((30, 40, 4), [10, 20, 30, 255], dtype=np.uint8), ImageFormat.RGBA)
    mocker.patch.object(doc, "preview", return_value=preview_img)

    viewer = Viewer(doc, vp)
    viewer.show()

    imshow.assert_called_once()
    win_name, frame = imshow.call_args.args
    assert win_name == "Anicrop: PreviewDoc"
    assert frame.shape == (30, 40, 4)
    np.testing.assert_array_equal(frame[0, 0], [30, 20, 10, 255])


def test_viewer_show_when_preview_is_none_displays_black_frame_with_int_size(mocker):
    """Valida que Viewer.show converte viewport.size para inteiros ao exibir tela vazia quando img is None."""
    mocker.patch("anicrop.viewer.cv2.namedWindow")
    mocker.patch("anicrop.viewer.cv2.destroyWindow")
    imshow = mocker.patch("anicrop.viewer.cv2.imshow")
    doc = Document("EmptyDoc", 60, 40)
    vp = Viewport((64, 48), canvas=doc.canvas)
    mocker.patch.object(doc, "preview", return_value=None)

    viewer = Viewer(doc, vp)
    viewer.show()

    imshow.assert_called_once()
    win_name, frame = imshow.call_args.args
    assert win_name == "Anicrop: EmptyDoc"
    assert frame.shape == (48, 64, 3)
    assert frame.dtype == np.uint8
    assert np.all(frame == 0)


def test_viewer_fit_canvas_wait_and_close(mocker):
    """Valida fit_canvas, wait e close do Viewer delegando para viewport e OpenCV."""
    mocker.patch("anicrop.viewer.cv2.namedWindow")
    destroy_window = mocker.patch("anicrop.viewer.cv2.destroyWindow")
    wait_key = mocker.patch("anicrop.viewer.cv2.waitKey", return_value=ord("q"))
    doc = Document("ControlsDoc", 200, 100)
    vp = Viewport((100, 100), canvas=doc.canvas)
    viewer = Viewer(doc, vp)

    viewer.fit_canvas()
    key = viewer.wait(10)
    viewer.close()

    assert key == ord("q")
    wait_key.assert_called_once_with(10)
    destroy_window.assert_called_with("Anicrop: ControlsDoc")


def test_viewer_assigns_unique_window_names_and_closes_idempotently(mocker):
    """Ensure concurrent Viewers get unique names and close() is idempotent across cv2.error."""
    mocker.patch("anicrop.viewer.cv2.namedWindow")
    destroy_window = mocker.patch(
        "anicrop.viewer.cv2.destroyWindow",
        side_effect=[None, cv2.error("already closed")],
    )
    doc = Document("SameName", 40, 30)
    v1 = Viewer(doc, Viewport((40, 30), canvas=doc.canvas))
    v2 = Viewer(doc, Viewport((40, 30), canvas=doc.canvas))

    assert v1.window_name == "Anicrop: SameName"
    assert v2.window_name == "Anicrop: SameName (2)"

    v1.close()
    v1.close()
    v2.close()

    assert destroy_window.call_count == 2


@pytest.mark.parametrize(
    ("fmt", "dtype", "fill"),
    [
        pytest.param(ImageFormat.RGBA, np.uint16, [65535, 0, 0, 65535], id="rgba_u16"),
        pytest.param(ImageFormat.RGBA, np.float32, [1.0, 0.0, 0.0, 1.0], id="rgba_f32"),
        pytest.param(ImageFormat.GRAY_ALPHA, np.uint8, [120, 255], id="gray_alpha_u8"),
    ],
)
def test_viewer_show_normalizes_high_bitdepth_and_gray_alpha(
    mocker, fmt: ImageFormat, dtype: type, fill: list[int | float]
):
    """Ensure Viewer.show normalizes uint16, float32, and GRAY_ALPHA previews to uint8 BGRA."""
    mocker.patch("anicrop.viewer.cv2.namedWindow")
    mocker.patch("anicrop.viewer.cv2.destroyWindow")
    imshow = mocker.patch("anicrop.viewer.cv2.imshow")
    doc = Document("NormDoc", 20, 16)
    vp = Viewport((20, 16), canvas=doc.canvas)
    arr = np.full((16, 20, fmt.channels), fill, dtype=dtype)
    mocker.patch.object(doc, "preview", return_value=Image(arr, fmt))

    viewer = Viewer(doc, vp)
    viewer.show()
    viewer.close()

    _, frame = imshow.call_args.args
    assert frame.dtype == np.uint8
    assert frame.shape == (16, 20, 4)
