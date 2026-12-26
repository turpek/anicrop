from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Self

import numpy as np

from anicrop.command import FieldSnapshotCommand
from anicrop.history import ChainPolicy, Track
from anicrop.spatial import Point, Region

if TYPE_CHECKING:
    from anicrop.interfaces.layer import AbstractBaseLayer
    from anicrop.layer import EditLayer, Layer
    from anicrop.type import TransformState

Size2D = tuple[float, float]
Point2D = tuple[float, float]


def corners_to_rect(
    min_x: float, min_y: float, max_x: float, max_y: float
) -> tuple[float, float, float, float]:
    new_w = max(1e-6, max_x - min_x)
    new_h = max(1e-6, max_y - min_y)
    return min_x, min_y, new_w, new_h


def has_distortion(matrix: np.ndarray) -> bool:
    """Retorna True se a matriz contiver distorção afim (rotação, escala != 1, cisalhamento) ou projetiva."""
    if is_perspective(matrix):
        return True
    return not (
        math.isclose(float(matrix[0, 0]), 1.0, abs_tol=1e-5)
        and math.isclose(float(matrix[1, 1]), 1.0, abs_tol=1e-5)
        and math.isclose(float(matrix[0, 1]), 0.0, abs_tol=1e-5)
        and math.isclose(float(matrix[1, 0]), 0.0, abs_tol=1e-5)
    )


def calculate_new_corners(
    matrix: np.ndarray,
    size: tuple[float, float],
    top_left: tuple[float, float] = (0.0, 0.0),
) -> tuple[float, float, float, float]:
    """retorna min_x, min_y, max_x, max_y com calculo escalar rapido."""
    x, y = float(top_left[0]), float(top_left[1])
    w, h = float(size[0]), float(size[1])
    x_w = x + w
    y_h = y + h

    m00 = float(matrix[0, 0])
    m01 = float(matrix[0, 1])
    m02 = float(matrix[0, 2])
    m10 = float(matrix[1, 0])
    m11 = float(matrix[1, 1])
    m12 = float(matrix[1, 2])
    m20 = float(matrix[2, 0])
    m21 = float(matrix[2, 1])
    m22 = float(matrix[2, 2])

    if m20 == 0.0 and m21 == 0.0 and m22 == 1.0:
        x0 = m00 * x + m01 * y + m02
        y0 = m10 * x + m11 * y + m12

        x1 = m00 * x_w + m01 * y + m02
        y1 = m10 * x_w + m11 * y + m12

        x2 = m00 * x_w + m01 * y_h + m02
        y2 = m10 * x_w + m11 * y_h + m12

        x3 = m00 * x + m01 * y_h + m02
        y3 = m10 * x + m11 * y_h + m12
    else:
        w0 = m20 * x + m21 * y + m22
        w1 = m20 * x_w + m21 * y + m22
        w2 = m20 * x_w + m21 * y_h + m22
        w3 = m20 * x + m21 * y_h + m22
        if (
            abs(w0) <= 1e-9
            or abs(w1) <= 1e-9
            or abs(w2) <= 1e-9
            or abs(w3) <= 1e-9
        ):
            raise ValueError(
                "Projective transform maps a corner onto the horizon (w == 0)."
            )

        x0 = (m00 * x + m01 * y + m02) / w0
        y0 = (m10 * x + m11 * y + m12) / w0

        x1 = (m00 * x_w + m01 * y + m02) / w1
        y1 = (m10 * x_w + m11 * y + m12) / w1

        x2 = (m00 * x_w + m01 * y_h + m02) / w2
        y2 = (m10 * x_w + m11 * y_h + m12) / w2

        x3 = (m00 * x + m01 * y_h + m02) / w3
        y3 = (m10 * x + m11 * y_h + m12) / w3

    return (
        min(x0, x1, x2, x3),
        min(y0, y1, y2, y3),
        max(x0, x1, x2, x3),
        max(y0, y1, y2, y3),
    )


def calculate_new_rect_smart(
    matrix: np.ndarray,
    size: tuple[float, float],
    top_left: tuple[float, float] = (0.0, 0.0),
    eps: float = 1e-5,
) -> tuple[float, float, float, float]:
    min_x, min_y, max_x, max_y = calculate_new_corners(
        matrix,
        size,
        top_left,
    )
    new_w = max(1e-6, max_x - min_x)
    new_h = max(1e-6, max_y - min_y)
    return min_x, min_y, new_w, new_h


def calculate_new_rect(
    matrix: np.ndarray,
    size: tuple[float, float],
    eps: float = 1e-5,
) -> tuple[float, float, float, float]:
    return calculate_new_rect_smart(matrix, size, (0.0, 0.0), eps)


def calculate_region_rect(
    matrix: np.ndarray, region: Region, eps: float = 1e-5
) -> tuple[float, float, float, float]:
    return calculate_new_rect_smart(matrix, region.size, region.top_left, eps)


def calculate_new_rect_from_layer(layer) -> tuple[float, float, float, float]:
    return calculate_new_rect(mat_global(layer), layer.base.region.size)


def create_pivot_transform_abs(
    matrix_pure: np.ndarray,
    w: float,
    h: float,
    px: float = 0,
    py: float = 0,
    *args,
) -> np.ndarray:
    """Gera o Sanduíche: Ida ao Pivô -> Transformação -> Volta do Pivô"""

    # 2. Matrizes de Ida e Volta
    T_neg = mat_translation(-px, -py)
    T_pos = mat_translation(px, py)

    # 3. O Sanduíche
    return T_pos @ matrix_pure @ T_neg


def create_pivot_transform_rel(
    matrix_pure: np.ndarray,
    w: float,
    h: float,
    px_rel: float,
    py_rel: float,
    x: float = 0,
    y: float = 0,
) -> np.ndarray:
    """Gera o Sanduíche: Ida ao Pivô -> Transformação -> Volta do Pivô"""

    px, py = x + w * px_rel, y + h * py_rel
    return create_pivot_transform_abs(matrix_pure, w, h, px, py)


def mat_translation(x: float, y: float) -> np.ndarray:
    return np.array([[1, 0, x], [0, 1, y], [0, 0, 1]], dtype=np.float64)


def mat_position(region: Region) -> np.ndarray:
    return mat_translation(region.x.start, region.y.start)


def mat_rotation(angle: float) -> np.ndarray:
    theta = np.radians(angle)
    c, s = np.cos(theta), np.sin(theta)

    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def mat_scale(sx: float, sy: float) -> np.ndarray:
    return np.array([[sx, 0, 0], [0, sy, 0], [0, 0, 1]], dtype=np.float64)


def mat_skew(angle_x: float = 0.0, angle_y: float = 0.0) -> np.ndarray:
    """Cria matriz afim 3x3 de cisalhamento (shear) a partir de ângulos em graus."""
    if not (math.isfinite(angle_x) and math.isfinite(angle_y)):
        raise ValueError(
            f"Skew angles must be finite, got ({angle_x}, {angle_y})."
        )
    if abs(angle_x) >= 90.0 or abs(angle_y) >= 90.0:
        raise ValueError(
            f"Skew angles must be strictly between -90 and 90 degrees, got ({angle_x}, {angle_y})."
        )
    shx = math.tan(math.radians(angle_x))
    shy = math.tan(math.radians(angle_y))
    if abs(1.0 - shx * shy) <= 1e-12:
        raise ValueError(
            f"Skew combination ({angle_x}, {angle_y}) produces a singular matrix."
        )
    return np.array(
        [[1.0, shx, 0.0], [shy, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )


def _validate_convex_quad(points: Sequence[Point2D], label: str) -> list[tuple[float, float]]:
    """Valida que os 4 pontos são finitos, não-colineares e formam um quadrilátero convexo simples."""
    pts: list[tuple[float, float]] = []
    for x, y in points:
        xf, yf = float(x), float(y)
        if not (math.isfinite(xf) and math.isfinite(yf)):
            raise ValueError(f"Non-finite point ({x}, {y}) in {label} quad.")
        pts.append((xf, yf))

    signs: list[int] = []
    for i in range(4):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % 4]
        x2, y2 = pts[(i + 2) % 4]
        cross = (x1 - x0) * (y2 - y1) - (y1 - y0) * (x2 - x1)
        if abs(cross) <= 1e-9:
            raise ValueError(
                f"Degenerate or collinear points in {label} quad for perspective transform."
            )
        signs.append(1 if cross > 0.0 else -1)

    if len(set(signs)) != 1:
        raise ValueError(
            f"Self-intersecting or concave {label} quad is not valid for perspective transform."
        )
    return pts


def mat_perspective(
    src_points: Sequence[Point2D],
    dst_points: Sequence[Point2D],
) -> np.ndarray:
    """Calcula a homografia 3x3 em float64 que mapeia 4 pontos de origem nos 4 pontos de destino."""
    if len(src_points) != 4 or len(dst_points) != 4:
        raise ValueError("Perspective transform requires exactly 4 source and 4 destination points.")

    src = _validate_convex_quad(src_points, "source")
    dst = _validate_convex_quad(dst_points, "destination")

    A = np.zeros((8, 8), dtype=np.float64)
    b = np.zeros(8, dtype=np.float64)
    for i, ((xf, yf), (uf, vf)) in enumerate(zip(src, dst)):
        r0 = 2 * i
        r1 = r0 + 1
        A[r0] = [xf, yf, 1.0, 0.0, 0.0, 0.0, -uf * xf, -uf * yf]
        b[r0] = uf
        A[r1] = [0.0, 0.0, 0.0, xf, yf, 1.0, -vf * xf, -vf * yf]
        b[r1] = vf

    try:
        h = np.linalg.solve(A, b)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Degenerate or collinear points in perspective transform.") from exc

    H = np.array(
        [
            [h[0], h[1], h[2]],
            [h[3], h[4], h[5]],
            [h[6], h[7], 1.0],
        ],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(H)) or abs(float(np.linalg.det(H))) <= 1e-12:
        raise ValueError("Degenerate homography matrix in perspective transform.")
    return H


def is_perspective(matrix: np.ndarray, atol: float = 1e-9) -> bool:
    """Retorna True se a matriz 3x3 possuir componentes projetivos (perspectiva)."""
    return not (
        math.isclose(float(matrix[2, 0]), 0.0, abs_tol=atol)
        and math.isclose(float(matrix[2, 1]), 0.0, abs_tol=atol)
        and math.isclose(float(matrix[2, 2]), 1.0, abs_tol=atol)
    )


def mat_pivot(transform: TransformState, size: Size2D) -> np.ndarray:
    return create_pivot_transform_rel(
        transform.matrix, size[0], size[1], *transform.pivot
    )


def mat_global(layer: AbstractBaseLayer) -> np.ndarray:
    return layer.matrix


def mat_final(layer: Layer, x: float, y: float) -> np.ndarray:
    """
    Gera a matriz de renderização final e o tamanho do buffer de destino.
    Utiliza calculate_new_rect para obter a compensação necessária.
    """
    # 2. Obtemos a matriz global
    m_glob = mat_global(layer)

    # 3. Criamos a matriz de compensação para evitar o clipping (corte)
    # Movemos o mundo de volta para a origem (0,0) do novo Rect
    m_compensation = mat_translation(-x, -y)

    # 4. A matriz final é a global 'puxada' para o topo-esquerdo do buffer
    m_render = m_compensation @ m_glob

    # Retornamos a matriz e o tamanho (arredondado para cima para evitar bordas cortadas)
    return m_render


def mat_edit_global(edit_layer: EditLayer, matrix_global: np.ndarray):
    return matrix_global @ edit_layer.local_matrix


def mat_edit_local(edit_layer: EditLayer, matrix_final: np.ndarray) -> np.ndarray:
    return matrix_final @ edit_layer.local_matrix


def mat_edit_final(edit_layer: EditLayer, matrix_final: np.ndarray):
    """matrix_final é a matriz gerada pela função `mat_final."""
    local_matrix = mat_edit_local(edit_layer, matrix_final)
    x, y, *_ = calculate_new_rect(local_matrix, edit_layer.image.size)
    m_compensation = mat_translation(-x, -y)
    return m_compensation @ local_matrix


def mat_inverse(matrix: np.ndarray) -> np.ndarray:
    """Inverte uma matriz 3x3 em float64 com fast-path analítico fechado para matrizes afins."""
    if matrix[2, 0] == 0.0 and matrix[2, 1] == 0.0 and matrix[2, 2] == 1.0:
        a = float(matrix[0, 0])
        b = float(matrix[0, 1])
        tx = float(matrix[0, 2])
        c = float(matrix[1, 0])
        d = float(matrix[1, 1])
        ty = float(matrix[1, 2])

        det = a * d - b * c
        if abs(det) <= 1e-12:
            raise np.linalg.LinAlgError("Singular affine matrix.")
        inv_det = 1.0 / det
        inv = np.empty((3, 3), dtype=np.float64)
        inv[0, 0] = d * inv_det
        inv[0, 1] = -b * inv_det
        inv[0, 2] = (b * ty - d * tx) * inv_det
        inv[1, 0] = -c * inv_det
        inv[1, 1] = a * inv_det
        inv[1, 2] = (c * tx - a * ty) * inv_det
        inv[2, 0] = 0.0
        inv[2, 1] = 0.0
        inv[2, 2] = 1.0
        return inv

    return np.linalg.inv(np.asarray(matrix, dtype=np.float64))


def transform_vector(
    matrix: np.ndarray,
    start_region: Region,
    target_region: Region,
) -> tuple[float, float]:
    """Calcula o vetor offset entre duas regiões e o projeta através de uma matriz 3x3 (sem translação)."""
    dx, dy = (target_region - start_region).top_left

    m_rot_scale = np.asarray(matrix, dtype=np.float64).copy()
    m_rot_scale[:2, 2] = 0.0

    vec = m_rot_scale @ np.array([dx, dy, 1.0], dtype=np.float64)
    w = float(vec[2])
    if abs(w) <= 1e-9:
        raise ValueError(
            "Projective transform produces singular homogeneous weight w == 0."
        )
    return float(vec[0] / w), float(vec[1] / w)


class TransformBase(ABC):
    @abstractmethod
    def matrix(
        self, size: Size2D = (0.0, 0.0), top_left: Point2D = (0.0, 0.0)
    ) -> np.ndarray:
        pass


class TRotate(TransformBase):
    def __init__(
        self,
        angle: float,
        pivot_x: float = 0.5,
        pivot_y: float = 0.5,
        pivot_fn: Callable = create_pivot_transform_rel,
    ):
        self._angle = angle
        self._pivots = pivot_x, pivot_y
        self._pivot_fn = pivot_fn

    def matrix(
        self, size: Size2D = (0.0, 0.0), top_left: Point2D = (0.0, 0.0)
    ) -> np.ndarray:
        w, h = size
        x, y = top_left
        return self._pivot_fn(mat_rotation(self._angle), w, h, *self._pivots, x, y)


class TScale(TransformBase):
    def __init__(
        self,
        sx: float,
        sy: float,
        pivot_x: float = 0.5,
        pivot_y: float = 0.5,
        pivot_fn: Callable = create_pivot_transform_rel,
    ):
        if sx == 0 or sy == 0:
            raise ValueError("Scale factors cannot be zero.")
        self._sx = sx
        self._sy = sy
        self._pivots = pivot_x, pivot_y
        self._pivot_fn = pivot_fn

    def matrix(
        self, size: Size2D = (0.0, 0.0), top_left: Point2D = (0.0, 0.0)
    ) -> np.ndarray:
        w, h = size
        x, y = top_left
        return self._pivot_fn(mat_scale(self._sx, self._sy), w, h, *self._pivots, x, y)


class TSkew(TransformBase):
    """Operação de cisalhamento (shear) 2D com pivô."""

    def __init__(
        self,
        angle_x: float = 0.0,
        angle_y: float = 0.0,
        pivot_x: float = 0.5,
        pivot_y: float = 0.5,
        pivot_fn: Callable = create_pivot_transform_rel,
    ):
        self._angle_x = float(angle_x)
        self._angle_y = float(angle_y)
        self._mat = mat_skew(self._angle_x, self._angle_y)
        self._pivots = pivot_x, pivot_y
        self._pivot_fn = pivot_fn

    def matrix(
        self, size: Size2D = (0.0, 0.0), top_left: Point2D = (0.0, 0.0)
    ) -> np.ndarray:
        w, h = size
        x, y = top_left
        return self._pivot_fn(self._mat, w, h, *self._pivots, x, y)


class TPerspective(TransformBase):
    """Operação de transformação projetiva (perspectiva) por 4 cantos (tl, tr, br, bl)."""

    def __init__(
        self,
        dst_corners: Sequence[Point2D],
        relative: bool = True,
    ):
        if len(dst_corners) != 4:
            raise ValueError("Perspective transform requires exactly 4 destination corners.")
        self._dst_corners: tuple[Point2D, ...] = tuple(
            (float(px), float(py)) for px, py in dst_corners
        )
        self._relative = relative

    def matrix(
        self, size: Size2D = (0.0, 0.0), top_left: Point2D = (0.0, 0.0)
    ) -> np.ndarray:
        w, h = float(size[0]), float(size[1])
        x, y = float(top_left[0]), float(top_left[1])
        if w <= 0.0 or h <= 0.0:
            raise ValueError(
                f"Perspective transform requires positive size, got ({w}, {h})."
            )
        src = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
        if self._relative:
            dst = [(x + rx * w, y + ry * h) for rx, ry in self._dst_corners]
        else:
            dst = list(self._dst_corners)
        return mat_perspective(src, dst)


class TTranslate(TransformBase):
    def __init__(
        self,
        x: float,
        y: float,
    ):
        self._x = x
        self._y = y

    def matrix(
        self, size: Size2D = (0.0, 0.0), top_left: Point2D = (0.0, 0.0)
    ) -> np.ndarray:
        return mat_translation(self._x, self._y)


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

    def __init__(self, size: Size2D):
        self._distortion = np.identity(3, dtype=np.float64)
        self._region = Region.from_size(size[0], size[1])
        self._translation = np.identity(3, dtype=np.float64)

    @property
    def matrix(self) -> np.ndarray:
        return self._translation @ self._distortion

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Composer):
            return False
        return (
            np.allclose(self._distortion, other._distortion, atol=1e-5)
            and np.allclose(self._translation, other._translation, atol=1e-5)
            and self._region == other._region
        )

    def copy(self) -> Self:
        """Cria uma cópia independente e profunda deste Composer."""
        new_composer = self.__class__(self.size)
        new_composer._distortion = np.copy(self._distortion)
        new_composer._translation = np.copy(self._translation)
        new_composer._region = self._region
        return new_composer

    def copy_from(self, other: Self) -> None:
        """Copia o estado de outro Composer para este objeto in-place."""
        self._distortion = np.copy(other._distortion)
        self._translation = np.copy(other._translation)
        self._region = other._region

    @property
    def size(self) -> Point:
        return self.region.size

    @property
    def region(self) -> Region:
        return self._region

    def sync_region(self, region: Region) -> None:
        """Sincroniza a região de referência deste Composer com a região ativa da camada."""
        self._region = region

    @abstractmethod
    def rotate(self, angle: float, px: float = 0.5, py: float = 0.5) -> Self:
        pass

    @abstractmethod
    def scale(self, sx: float, sy: float, px: float = 0.5, py: float = 0.5) -> Self:
        pass

    @abstractmethod
    def skew(
        self,
        angle_x: float = 0.0,
        angle_y: float = 0.0,
        px: float = 0.5,
        py: float = 0.5,
    ) -> Self:
        pass

    @abstractmethod
    def perspective(self, dst_corners: Sequence[Point2D]) -> Self:
        pass

    def translate(self, x: float = 0.0, y: float = 0.0) -> Self:
        M_trans = TTranslate(x, y).matrix(self.size)
        self._translation = M_trans @ self._translation
        return self

    def add_transform(
        self, transf: Transform, reference_size: Size2D | None = None
    ) -> Self:

        ref_size = reference_size or self.size
        self._distortion = transf._get_distortion(ref_size) @ self._distortion
        self._translation = transf._get_translate(ref_size) @ self._translation
        return self

    def pre_multiply(self, matrix: np.ndarray) -> Self:
        """Left-multiplies the current transformation by a 3x3 matrix."""
        mat = np.asarray(matrix, dtype=np.float64)
        eye = np.identity(3, dtype=np.float64)
        if np.allclose(mat, eye, atol=1e-12):
            return self
        if not has_distortion(mat):
            self._translation = mat @ self._translation
            if np.allclose(self._translation, eye, atol=1e-12):
                self._translation = eye
        else:
            self._distortion = mat @ self._translation @ self._distortion
            if np.allclose(self._distortion, eye, atol=1e-12):
                self._distortion = eye
            self._translation = eye
        return self


class ComposerRel(Composer):
    def __init__(self, size: Size2D):
        super().__init__(size)

    def __get_rect(self) -> tuple[tuple[float, float], tuple[float, float]]:
        x, y, w, h = corners_to_rect(*calculate_new_corners(self._distortion, self.size))
        return (x, y), (w, h)

    def rotate(
        self, angle: float = 0, pivot_x: float = 0.5, pivot_y: float = 0.5
    ) -> ComposerRel:

        top_left, size = self.__get_rect()
        M_rot = TRotate(angle, pivot_x, pivot_y).matrix(size, top_left)
        self._distortion = M_rot @ self._distortion
        return self

    def scale(
        self,
        sx: float = 1,
        sy: float = 1,
        pivot_x: float = 0.5,
        pivot_y: float = 0.5,
    ) -> ComposerRel:

        top_left, size = self.__get_rect()
        M_scale = TScale(sx, sy, pivot_x, pivot_y).matrix(size, top_left)
        self._distortion = M_scale @ self._distortion
        return self

    def skew(
        self,
        angle_x: float = 0.0,
        angle_y: float = 0.0,
        pivot_x: float = 0.5,
        pivot_y: float = 0.5,
    ) -> ComposerRel:
        """Aplica cisalhamento (shear) em graus com pivô relativo ao bounding box atual."""
        top_left, size = self.__get_rect()
        M_skew = TSkew(angle_x, angle_y, pivot_x, pivot_y).matrix(size, top_left)
        self._distortion = M_skew @ self._distortion
        return self

    def perspective(self, dst_corners: Sequence[Point2D]) -> ComposerRel:
        """Aplica perspectiva 4-cantos usando coordenadas relativas [0..1] (tl, tr, br, bl)."""
        top_left, size = self.__get_rect()
        M_persp = TPerspective(dst_corners, relative=True).matrix(size, top_left)
        self._distortion = M_persp @ self._distortion
        return self


class ComposerAbs(Composer):
    def __init__(self, size: Size2D):
        super().__init__(size)

    def rotate(
        self,
        angle: float = 0,
        px: float = 0.0,
        py: float = 0.0,
    ) -> ComposerAbs:

        M_rot = TRotate(angle, px, py, pivot_fn=create_pivot_transform_abs).matrix()
        self._distortion = M_rot @ self._distortion
        return self

    def scale(
        self,
        sx: float = 1,
        sy: float = 1,
        px: float = 0.0,
        py: float = 0.0,
    ) -> ComposerAbs:

        M_scale = TScale(sx, sy, px, py, pivot_fn=create_pivot_transform_abs).matrix()
        self._distortion = M_scale @ self._distortion
        return self

    def skew(
        self,
        angle_x: float = 0.0,
        angle_y: float = 0.0,
        px: float = 0.0,
        py: float = 0.0,
    ) -> ComposerAbs:
        """Aplica cisalhamento (shear) em graus com pivô absoluto em pixels."""
        M_skew = TSkew(
            angle_x, angle_y, px, py, pivot_fn=create_pivot_transform_abs
        ).matrix()
        self._distortion = M_skew @ self._distortion
        return self

    def perspective(self, dst_corners: Sequence[Point2D]) -> ComposerAbs:
        """Aplica perspectiva 4-cantos usando coordenadas absolutas em pixels (tl, tr, br, bl)."""
        M_persp = TPerspective(dst_corners, relative=False).matrix(self.size)
        self._distortion = M_persp @ self._distortion
        return self


class Transform(ABC):
    COMPOSER_CLS: type[Composer]

    @classmethod
    def relative(cls) -> TransformRel:
        """Fábrica para criar uma cadeia de transformações de pivô relativo."""
        return TransformRel()

    @classmethod
    def absolute(cls) -> TransformAbs:
        """Fábrica para criar uma cadeia de transformações de pivô absoluto."""
        return TransformAbs()

    def create_composer(self, size: Size2D) -> Composer:
        return self.COMPOSER_CLS(size)

    def __init__(
        self,
        intentions: Sequence[TRotate | TScale | TSkew | TPerspective] | None = None,
        translate: Sequence[TTranslate] | None = None,
    ):
        intentions_seq = tuple(intentions) if intentions is not None else ()
        translate_seq = tuple(translate) if translate is not None else ()
        if self._validate_list(intentions_seq, TTranslate):
            raise TypeError(
                "intentions list can only contain TRotate, TScale, TSkew or TPerspective"
            )
        elif self._validate_list(translate_seq, (TRotate, TScale, TSkew, TPerspective)):
            raise TypeError("translate list can only contain TTranslate")

        self._intentions = intentions_seq
        self._translate = translate_seq

    def _validate_list(
        self, transf: Sequence[Any], cls_types: type | tuple[type, ...]
    ) -> bool:
        for op in transf:
            if isinstance(op, cls_types):
                return True
        return False

    def _check_transform_list(self, transf: Sequence[TransformBase]) -> bool:
        return len(transf) == 0 or len(transf) == 1

    def translate(self, x: float = 0.0, y: float = 0.0) -> Self:
        new_translate = self._translate + (TTranslate(x, y),)
        return self.__class__(self._intentions, new_translate)

    @property
    def has_distortion(self) -> bool:
        return self._validate_list(
            self._intentions, (TRotate, TScale, TSkew, TPerspective)
        )

    @abstractmethod
    def _list_to_matrix(
        self,
        size: Size2D,
        matrix_list: Sequence[TransformBase],
    ) -> np.ndarray:
        pass

    def _get_first_transform(
        self,
        size: Size2D,
        transf: Sequence[TransformBase],
    ) -> np.ndarray:
        if len(transf) == 0:
            return np.identity(3, dtype=np.float64)
        return transf[0].matrix(size)

    def _get_translate(self, size: Size2D = (0, 0)) -> np.ndarray:
        if self._check_transform_list(self._translate):
            return self._get_first_transform(size, self._translate)
        return self._list_to_matrix(size, self._translate)

    def _get_distortion(self, size: Size2D = (0, 0)) -> np.ndarray:
        if self._check_transform_list(self._intentions):
            return self._get_first_transform(size, self._intentions)
        return self._list_to_matrix(size, self._intentions)

    def get_matrix(self, size: Size2D = (0, 0)) -> np.ndarray:
        M_trans = self._get_translate(size)
        M_intent = self._get_distortion(size)
        return M_trans @ M_intent

    @abstractmethod
    def rotate(self, *args, **kwargs) -> Self:
        pass

    @abstractmethod
    def scale(self, *args, **kwargs) -> Self:
        pass

    @abstractmethod
    def skew(self, *args, **kwargs) -> Self:
        pass

    @abstractmethod
    def perspective(self, *args, **kwargs) -> Self:
        pass


class TransformRel(Transform):
    COMPOSER_CLS = ComposerRel

    def __init__(
        self,
        intentions: Sequence[TRotate | TScale | TSkew | TPerspective] | None = None,
        translate: Sequence[TTranslate] | None = None,
    ):
        super().__init__(intentions, translate)

    def __get_rect(self, matrix: np.ndarray, size: Size2D):
        x, y, w, h = corners_to_rect(*calculate_new_corners(matrix, size))
        return (x, y), (w, h)

    def _list_to_matrix(
        self,
        size: Size2D,
        matrix_list: Sequence[TransformBase],
    ) -> np.ndarray:

        top_left: Point2D = (0.0, 0.0)
        m_total = np.identity(3, dtype=np.float64)
        current_size: Size2D = size
        for op in matrix_list:
            m_total = op.matrix(current_size, top_left) @ m_total
            top_left, current_size = self.__get_rect(m_total, size)
        return m_total

    def rotate(
        self,
        angle: float = 0,
        pivot_x: float = 0.5,
        pivot_y: float = 0.5,
    ) -> TransformRel:

        new_intentions = self._intentions + (TRotate(angle, pivot_x, pivot_y),)
        return TransformRel(new_intentions, self._translate)

    def scale(
        self, sx: float = 1, sy: float = 1, pivot_x: float = 0.5, pivot_y: float = 0.5
    ) -> TransformRel:

        new_intentions = self._intentions + (TScale(sx, sy, pivot_x, pivot_y),)
        return TransformRel(new_intentions, self._translate)

    def skew(
        self,
        angle_x: float = 0.0,
        angle_y: float = 0.0,
        pivot_x: float = 0.5,
        pivot_y: float = 0.5,
    ) -> TransformRel:
        """Adiciona intenção imutável de cisalhamento (shear) com pivô relativo."""
        new_intentions = self._intentions + (TSkew(angle_x, angle_y, pivot_x, pivot_y),)
        return TransformRel(new_intentions, self._translate)

    def perspective(self, dst_corners: Sequence[Point2D]) -> TransformRel:
        """Adiciona intenção imutável de perspectiva com 4 cantos relativos [0..1]."""
        new_intentions = self._intentions + (TPerspective(dst_corners, relative=True),)
        return TransformRel(new_intentions, self._translate)


class TransformAbs(Transform):
    COMPOSER_CLS = ComposerAbs

    def __init__(
        self,
        intentions: Sequence[TRotate | TScale | TSkew | TPerspective] | None = None,
        translate: Sequence[TTranslate] | None = None,
    ):
        super().__init__(intentions, translate)

    def _list_to_matrix(
        self,
        size: Size2D,
        matrix_list: Sequence[TransformBase],
    ) -> np.ndarray:
        m_total = np.identity(3, dtype=np.float64)
        for op in matrix_list:
            m_total = op.matrix(size) @ m_total
        return m_total

    def rotate(
        self,
        angle: float = 0,
        px: float = 0.0,
        py: float = 0.0,
    ) -> TransformAbs:

        new_intentions = self._intentions + (
            TRotate(angle, px, py, pivot_fn=create_pivot_transform_abs),
        )
        return TransformAbs(new_intentions, self._translate)

    def scale(
        self,
        sx: float = 1,
        sy: float = 1,
        px: float = 0.0,
        py: float = 0.0,
    ) -> TransformAbs:

        new_intentions = self._intentions + (
            TScale(sx, sy, px, py, pivot_fn=create_pivot_transform_abs),
        )
        return TransformAbs(new_intentions, self._translate)

    def skew(
        self,
        angle_x: float = 0.0,
        angle_y: float = 0.0,
        px: float = 0.0,
        py: float = 0.0,
    ) -> TransformAbs:
        """Adiciona intenção imutável de cisalhamento (shear) com pivô absoluto em pixels."""
        new_intentions = self._intentions + (
            TSkew(angle_x, angle_y, px, py, pivot_fn=create_pivot_transform_abs),
        )
        return TransformAbs(new_intentions, self._translate)

    def perspective(self, dst_corners: Sequence[Point2D]) -> TransformAbs:
        """Adiciona intenção imutável de perspectiva com 4 cantos absolutos em pixels."""
        new_intentions = self._intentions + (TPerspective(dst_corners, relative=False),)
        return TransformAbs(new_intentions, self._translate)
