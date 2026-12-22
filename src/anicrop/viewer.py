from __future__ import annotations

import cv2
import numpy as np

from anicrop.document import Document
from anicrop.enums import ImageFormat
from anicrop.viewport import Viewport


class Viewer:
    """
    Uma janela de visualização embutida usando OpenCV para renderizar de forma interativa
    o conteúdo de um Documento através de uma Viewport.
    """

    _active_windows: set[str] = set()

    def __init__(self, doc: Document, viewport: Viewport):
        self.doc = doc
        self.viewport = viewport
        self.viewport.set_canvas(self.doc.canvas)
        self._closed = False

        base_name = f"Anicrop: {self.doc.name}"
        window_name = base_name
        suffix = 2
        while window_name in Viewer._active_windows:
            window_name = f"{base_name} ({suffix})"
            suffix += 1
        self.window_name = window_name
        Viewer._active_windows.add(self.window_name)

        # Trava a janela para não ser redimensionada pelo usuário
        cv2.namedWindow(self.window_name, cv2.WINDOW_AUTOSIZE)

    def fit_canvas(self) -> None:
        """
        Calcula a escala exata para que o Canvas do Documento caiba inteiramente
        dentro da Viewport e ajusta o zoom da câmera.
        """
        self.viewport.set_canvas(self.doc.canvas)
        self.viewport.layout.fit_content()

    def show(self) -> None:
        """
        Gera a renderização da cena e exibe (ou atualiza) na janela.
        A janela terá a dimensão exata definida na Viewport.
        """
        img = self.doc.preview(self.viewport)

        if img is None:
            # Mostra uma tela vazia se nada renderizou
            vw, vh = self.viewport.size.to_int()
            frame_display = np.zeros((vh, vw, 3), dtype=np.uint8)
            cv2.imshow(self.window_name, frame_display)
            return

        if img.format == ImageFormat.GRAY_ALPHA:
            img = img.to_format(ImageFormat.BGRA)
        if img.dtype != np.uint8:
            img = img.to_dtype(np.uint8)

        cv2.imshow(self.window_name, img.bgr())

    def wait(self, delay: int = 0) -> int:
        """
        Aguarda uma tecla ser pressionada.
        Retorna o código ASCII da tecla pressionada.
        """
        return cv2.waitKey(delay) & 0xFF

    def close(self) -> None:
        """Destrói a janela de visualização de forma idempotente."""
        if self._closed:
            return
        self._closed = True
        Viewer._active_windows.discard(self.window_name)
        try:
            cv2.destroyWindow(self.window_name)
        except cv2.error:
            pass

    def __del__(self) -> None:
        """Garante que a janela seja destruída quando o objeto for coletado pelo Garbage Collector."""
        try:
            self.close()
        except Exception:
            pass
