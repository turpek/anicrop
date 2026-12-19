from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from anicrop.color import cast_to_dtype
from anicrop.effect import Effect
from anicrop.enums import BlurMode
from anicrop.image import Image


class BlurFilter(Effect):
    """Filtro de desfoque versátil com suporte a raio 1D/2D, ângulo direcional e múltiplos modos."""

    def __init__(
        self,
        radius: float | tuple[float, float] = 5.0,
        angle: float = 0.0,
        mode: BlurMode = BlurMode.GAUSSIAN,
        affect_alpha: bool = True,
        strength: float = 1.0,
        visible: bool = True,
        name: str = "BlurFilter",
    ):
        super().__init__(visible=visible, name=name)
        if isinstance(radius, (tuple, list)):
            self.radius_x = float(radius[0])
            self.radius_y = float(radius[1])
        else:
            self.radius_x = float(radius)
            self.radius_y = float(radius)

        self.angle = float(angle)
        self.mode = mode
        self.affect_alpha = affect_alpha
        self.strength = float(np.clip(strength, 0.0, 1.0))

    def cache_state(self) -> dict[str, Any]:
        """Retorna estado observável para cache incremental."""
        return {
            "visible": self.visible,
            "radius_x": self.radius_x,
            "radius_y": self.radius_y,
            "angle": self.angle,
            "mode": self.mode,
            "affect_alpha": self.affect_alpha,
            "strength": self.strength,
        }

    def get_padding(
        self, matrix: np.ndarray | None = None
    ) -> tuple[int, int, int, int]:
        """Calcula a margem de expansão (top, right, bottom, left) necessária para o desfoque."""
        if not self.affect_alpha or self.strength <= 0.0:
            return (0, 0, 0, 0)

        multiplier = 3.0 if self.mode == BlurMode.GAUSSIAN else 1.0

        if matrix is not None:
            scale_x = math.hypot(float(matrix[0, 0]), float(matrix[1, 0]))
            scale_y = math.hypot(float(matrix[0, 1]), float(matrix[1, 1]))
            mat_angle = math.degrees(
                math.atan2(float(matrix[1, 0]), float(matrix[0, 0]))
            )
            rx = self.radius_x * scale_x
            ry = self.radius_y * scale_y
            eff_angle = self.angle + mat_angle
        else:
            rx = self.radius_x
            ry = self.radius_y
            eff_angle = self.angle

        if eff_angle != 0.0:
            rad = math.radians(eff_angle)
            len_x = rx * multiplier
            len_y = ry * multiplier if ry > 0 else len_x
            pad_x = int(
                math.ceil(abs(math.cos(rad)) * len_x + abs(math.sin(rad)) * len_y)
            )
            pad_y = int(
                math.ceil(abs(math.sin(rad)) * len_x + abs(math.cos(rad)) * len_y)
            )
        else:
            pad_x = int(math.ceil(rx * multiplier)) if rx > 0 else 0
            pad_y = int(math.ceil(ry * multiplier)) if ry > 0 else 0

        return (pad_y, pad_x, pad_y, pad_x)

    def _apply_directional(
        self, src_data: np.ndarray, length: float, angle_deg: float
    ) -> np.ndarray:
        """Aplica desfoque direcional linear no ângulo especificado usando kernel 2D rotacionado."""
        multiplier = 3.0 if self.mode == BlurMode.GAUSSIAN else 2.0
        ksize = max(3, int(math.ceil(length * multiplier))) | 1

        kernel = np.zeros((ksize, ksize), dtype=np.float32)

        if self.mode == BlurMode.GAUSSIAN:
            x = np.linspace(-3.0, 3.0, ksize)
            line = np.exp(-0.5 * x**2)
            kernel[ksize // 2, :] = line / np.sum(line)
        else:
            kernel[ksize // 2, :] = 1.0 / ksize

        # Rotaciona a linha do kernel para a inclinação desejada
        center = (ksize / 2.0 - 0.5, ksize / 2.0 - 0.5)
        rot_mat = cv2.getRotationMatrix2D(center, -angle_deg, 1.0)
        rotated_kernel = cv2.warpAffine(kernel, rot_mat, (ksize, ksize))

        k_sum = float(np.sum(rotated_kernel))
        k_norm = np.asarray(
            rotated_kernel / k_sum if k_sum > 0 else rotated_kernel, dtype=np.float32
        )
        return cv2.filter2D(src_data, -1, k_norm, borderType=cv2.BORDER_REFLECT_101)

    def apply(self, image: Image, matrix: np.ndarray) -> Image:
        """Processa e desfoca o buffer de imagem adaptando ângulo e escala a partir da matriz afim."""
        if self.strength <= 0.0 or (self.radius_x <= 0.0 and self.radius_y <= 0.0):
            return image

        src_data = image[...]

        # Resolve ângulo e escalas efetivas no espaço de renderização a partir da matriz afim
        mat_angle_deg = math.degrees(
            math.atan2(float(matrix[1, 0]), float(matrix[0, 0]))
        )
        effective_angle = self.angle + mat_angle_deg

        scale_x = math.hypot(float(matrix[0, 0]), float(matrix[1, 0]))
        scale_y = math.hypot(float(matrix[0, 1]), float(matrix[1, 1]))
        effective_rx = self.radius_x * scale_x
        effective_ry = self.radius_y * scale_y

        effective_angle = (effective_angle + 180.0) % 360.0 - 180.0
        angle_mod_180 = effective_angle % 180.0
        is_axis_aligned = angle_mod_180 < 1e-4 or abs(angle_mod_180 - 180.0) < 1e-4
        same_radii = abs(effective_rx - effective_ry) < 1e-4
        is_isotropic = same_radii and self.angle == 0.0
        is_explicit_directional = same_radii and self.angle != 0.0

        if is_isotropic and effective_rx > 0 and self.mode == BlurMode.GAUSSIAN:
            sigma = effective_rx
            processed = cv2.GaussianBlur(src_data, (0, 0), sigmaX=sigma, sigmaY=sigma)
        elif is_isotropic and effective_rx > 0 and self.mode == BlurMode.BOX:
            k = max(1, int(round(effective_rx * 2.0 + 1.0))) | 1
            processed = cv2.blur(src_data, (k, k))
        elif self.mode in (BlurMode.GAUSSIAN, BlurMode.BOX):
            if is_explicit_directional or not is_axis_aligned:
                length = max(effective_rx, effective_ry)
                processed = self._apply_directional(src_data, length, effective_angle)
            elif self.mode == BlurMode.GAUSSIAN:
                # Anisotrópico puro alinhado aos eixos cartesianos X e Y
                processed = src_data
                if effective_rx > 0:
                    kx = max(3, int(math.ceil(effective_rx * 3.0))) | 1
                    processed = cv2.GaussianBlur(
                        processed, (kx, 1), sigmaX=effective_rx, sigmaY=0
                    )
                if effective_ry > 0:
                    ky = max(3, int(math.ceil(effective_ry * 3.0))) | 1
                    processed = cv2.GaussianBlur(
                        processed, (1, ky), sigmaX=0, sigmaY=effective_ry
                    )
            else:
                kx = max(1, int(round(effective_rx * 2.0 + 1.0))) | 1
                ky = max(1, int(round(effective_ry * 2.0 + 1.0))) | 1
                processed = cv2.blur(src_data, (kx, ky))
        elif self.mode == BlurMode.MEDIAN:
            k = max(1, int(round(effective_rx * 2.0 + 1.0))) | 1
            processed = cv2.medianBlur(src_data, k)
        else:
            processed = src_data

        if not self.affect_alpha and image.format.has_alpha:
            processed = np.copy(processed)
            processed[..., -1] = src_data[..., -1]

        if self.strength < 1.0:
            blended = (
                src_data.astype(np.float32) * (1.0 - self.strength)
                + processed.astype(np.float32) * self.strength
            )
            processed = cast_to_dtype(blended, image.dtype)

        return Image(processed, image.format)

    def merge(self, other: Effect, matrix: np.ndarray) -> BlurFilter | None:
        """Combina dois BlurFilters gaussianos somando seus tensores de covariância no espaço matricial."""
        if not isinstance(other, BlurFilter):
            return None

        if self.mode != BlurMode.GAUSSIAN or other.mode != BlurMode.GAUSSIAN:
            return None

        if self.affect_alpha != other.affect_alpha:
            return None

        # 1. Parâmetros de self no espaço local
        ang1_rad = math.radians(self.angle)
        r_x1 = self.radius_x
        r_y1 = self.radius_y

        # Matriz de covariância Sigma 1
        c1, s1 = math.cos(ang1_rad), math.sin(ang1_rad)
        sig1_11 = (r_x1**2) * (c1**2) + (r_y1**2) * (s1**2)
        sig1_22 = (r_x1**2) * (s1**2) + (r_y1**2) * (c1**2)
        sig1_12 = (r_x1**2 - r_y1**2) * c1 * s1

        # 2. Transforma other pela matriz relativa
        mat_angle_deg = math.degrees(
            math.atan2(float(matrix[1, 0]), float(matrix[0, 0]))
        )
        ang2_rad = math.radians(other.angle + mat_angle_deg)
        s_x2 = math.hypot(float(matrix[0, 0]), float(matrix[1, 0]))
        s_y2 = math.hypot(float(matrix[0, 1]), float(matrix[1, 1]))
        r_x2 = other.radius_x * s_x2
        r_y2 = other.radius_y * s_y2

        # Matriz de covariância Sigma 2
        c2, s2 = math.cos(ang2_rad), math.sin(ang2_rad)
        sig2_11 = (r_x2**2) * (c2**2) + (r_y2**2) * (s2**2)
        sig2_22 = (r_x2**2) * (s2**2) + (r_y2**2) * (c2**2)
        sig2_12 = (r_x2**2 - r_y2**2) * c2 * s2

        # 3. Soma das matrizes de covariância (Teorema da Convolução de Gaussianas)
        sig_11 = sig1_11 + sig2_11
        sig_22 = sig1_22 + sig2_22
        sig_12 = sig1_12 + sig2_12

        # 4. Decomposição espectral da matriz simétrica 2x2 resultante
        trace = sig_11 + sig_22
        diff = sig_11 - sig_22
        discriminant = math.sqrt(max(0.0, diff**2 + 4.0 * (sig_12**2)))

        lambda_1 = max(0.0, (trace + discriminant) / 2.0)
        lambda_2 = max(0.0, (trace - discriminant) / 2.0)

        rx_merged = math.sqrt(lambda_1)
        ry_merged = math.sqrt(lambda_2)
        angle_merged_deg = 0.5 * math.degrees(math.atan2(2.0 * sig_12, diff))
        angle_merged_deg = (angle_merged_deg + 180.0) % 360.0 - 180.0

        combined_strength = min(1.0, self.strength * other.strength)

        return BlurFilter(
            radius=(rx_merged, ry_merged),
            angle=angle_merged_deg,
            mode=self.mode,
            affect_alpha=self.affect_alpha,
            strength=combined_strength,
            name=self.name,
        )
