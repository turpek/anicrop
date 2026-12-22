from __future__ import annotations

from abc import ABC
from functools import reduce
from operator import or_
from typing import TYPE_CHECKING, Callable, Sequence

if TYPE_CHECKING:
    from anicrop.interfaces.cache import AbstractLayerCache
    from anicrop.viewport import Viewport

import cv2
import numpy as np

from anicrop.blend import blend_rendered_images
from anicrop.canvas import Canvas
from anicrop.container import BaseLayer, Container, GroupLayer, freeze_geometry
from anicrop.enums import BlendMode, InterpMode, WarpMode
from anicrop.frame import (
    BaseFrame,
    CanvasFrame,
    SurfaceProtocol,
    ViewportCanvasFrame,
    ViewportFrame,
    calculate_effective_region,
    clip_to_discrete_grid,
)
from anicrop.image import Image, ImageFormat
from anicrop.interfaces.buffer import AbstractScratchBuffer
from anicrop.interfaces.layer import AbstractBaseLayer, AbstractLeafLayer
from anicrop.layer import EditLayer
from anicrop.scratch import ScratchBuffer
from anicrop.spatial import Point, Region, rect_to_region
from anicrop.transform import (
    calculate_new_rect,
    calculate_region_rect,
    create_pivot_transform_rel,
    has_distortion,
    is_perspective,
    mat_inverse,
    mat_rotation,
    mat_scale,
    mat_translation,
)

try:
    from anicrop.native.blend import (  # type: ignore[import-untyped,import-not-found]
        min_pool_alpha as _cy_min_pool_alpha,
    )
except ImportError:
    _cy_min_pool_alpha = None


def pad_straight_alpha_into(
    buf: np.ndarray,
    src_data: np.ndarray,
    pad_y_start: int,
    pad_y_end: int,
    pad_x_start: int,
    pad_x_end: int,
) -> None:
    """Preenche as margens de buf replicando cores da borda de src_data com alfa zero."""
    sh, sw = src_data.shape[:2]
    buf[pad_y_start:pad_y_start + sh, pad_x_start:pad_x_start + sw] = src_data
    if pad_y_start > 0:
        buf[:pad_y_start, pad_x_start:pad_x_start + sw, :-1] = src_data[0:1, :, :-1]
        buf[:pad_y_start, :, -1] = 0
    if pad_y_end > 0:
        buf[pad_y_start + sh:, pad_x_start:pad_x_start + sw, :-1] = src_data[-1:, :, :-1]
        buf[pad_y_start + sh:, :, -1] = 0
    if pad_x_start > 0:
        buf[:, :pad_x_start, :-1] = buf[:, pad_x_start:pad_x_start + 1, :-1]
        buf[:, :pad_x_start, -1] = 0
    if pad_x_end > 0:
        buf[:, pad_x_start + sw:, :-1] = buf[:, pad_x_start + sw - 1:pad_x_start + sw, :-1]
        buf[:, pad_x_start + sw:, -1] = 0


def pad_straight_alpha_symmetric(
    src_data: np.ndarray,
    pad: int,
) -> np.ndarray:
    """Cria um array com margem simetrica replicando cores e zerando o canal alfa."""
    sh, sw = src_data.shape[:2]
    buf = np.empty((sh + 2 * pad, sw + 2 * pad, src_data.shape[2]), dtype=src_data.dtype)
    pad_straight_alpha_into(buf, src_data, pad, pad, pad, pad)
    return buf


def warp_affine(
    src_data: np.ndarray,
    m_cv2: np.ndarray,
    dest_size: tuple[int | float, int | float] | Sequence[int | float],
    interp: InterpMode = InterpMode.LINEAR,
    dst: np.ndarray | None = None,
    format: ImageFormat | None = None,
    auto_pad: bool = True,
) -> np.ndarray:
    M_affine = m_cv2[:2, :].astype(np.float64)
    dsize = (int(round(dest_size[0])), int(round(dest_size[1])))

    is_straight = False
    if format is not None:
        is_straight = format.is_straight_alpha
    elif src_data.ndim == 3 and src_data.shape[2] in (2, 4):
        is_straight = True

    if auto_pad and is_straight and interp.padding > 0:
        pad = interp.padding
        src_data = pad_straight_alpha_symmetric(src_data, pad)
        M_affine = M_affine.copy()
        M_affine[0, 2] -= (M_affine[0, 0] + M_affine[0, 1]) * pad
        M_affine[1, 2] -= (M_affine[1, 0] + M_affine[1, 1]) * pad

    border_val = (0,) * src_data.shape[2] if src_data.ndim == 3 else (0,)
    return cv2.warpAffine(
        src_data,
        M_affine,
        dsize,
        dst=dst,
        flags=interp.value,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_val,
    )


def warp_perspective(
    src_data: np.ndarray,
    m_cv2: np.ndarray,
    dest_size: tuple[int | float, int | float] | Sequence[int | float],
    interp: InterpMode = InterpMode.LINEAR,
    dst: np.ndarray | None = None,
    format: ImageFormat | None = None,
    auto_pad: bool = True,
) -> np.ndarray:
    dsize = (int(round(dest_size[0])), int(round(dest_size[1])))
    M_persp = m_cv2.astype(np.float64)

    is_straight = False
    if format is not None:
        is_straight = format.is_straight_alpha
    elif src_data.ndim == 3 and src_data.shape[2] in (2, 4):
        is_straight = True

    if auto_pad and is_straight and interp.padding > 0:
        pad = interp.padding
        src_data = pad_straight_alpha_symmetric(src_data, pad)
        M_persp = M_persp.copy()
        M_persp[:, 2] -= (M_persp[:, 0] + M_persp[:, 1]) * pad

    border_val = (0,) * src_data.shape[2] if src_data.ndim == 3 else (0,)
    return cv2.warpPerspective(
        src_data,
        M_persp,
        dsize,
        dst=dst,
        flags=interp.value,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_val,
    )


WARP_MODE = {
    WarpMode.AFFINE: warp_affine,
    WarpMode.PERSPECTIVE: warp_perspective,
}


_WARP_SRC_SCRATCH = ScratchBuffer()


def clear_render_scratch() -> None:
    """Libera o ScratchBuffer temporário de warp da thread atual."""
    _WARP_SRC_SCRATCH.close()


def calculate_patch_warp_matrix(
    matrix_global: np.ndarray,
    src_top_left: tuple[float, float] | Point,
    dst_top_left: tuple[float, float] | Point,
    warp_mode: WarpMode = WarpMode.AFFINE,
) -> np.ndarray:
    """Calcula a matriz de warp afim (2x3) ou perspectiva (3x3) mapeando o patch de origem para o destino."""
    sx, sy = float(src_top_left[0]), float(src_top_left[1])
    dst_x, dst_y = float(dst_top_left[0]), float(dst_top_left[1])

    if warp_mode == WarpMode.PERSPECTIVE:
        M_src_offset = mat_translation(sx, sy)
        M_dst_offset_inv = mat_translation(-dst_x, -dst_y)
        return (M_dst_offset_inv @ matrix_global @ M_src_offset).astype(np.float64)

    M_cv2 = np.empty((2, 3), dtype=np.float64)
    M_cv2[0, 0] = matrix_global[0, 0]
    M_cv2[0, 1] = matrix_global[0, 1]
    M_cv2[0, 2] = matrix_global[0, 0] * sx + matrix_global[0, 1] * sy + matrix_global[0, 2] - dst_x
    M_cv2[1, 0] = matrix_global[1, 0]
    M_cv2[1, 1] = matrix_global[1, 1]
    M_cv2[1, 2] = matrix_global[1, 0] * sx + matrix_global[1, 1] * sy + matrix_global[1, 2] - dst_y
    return M_cv2


def warp_patch(
    src_image: Image,
    matrix_global: np.ndarray,
    dest_region: Region,
    warp_mode: WarpMode = WarpMode.AFFINE,
    interp: InterpMode = InterpMode.LANCZOS,
    dst: np.ndarray | None = None,
) -> np.ndarray | None:

    # 1. Região projetada na imagem de origem alinhada ao grid inteiro de pixels
    raw_src = rect_to_region(
        calculate_region_rect(mat_inverse(matrix_global), dest_region)
    )
    kernel_pad = interp.padding
    target_region = raw_src.expand(all=kernel_pad).round_out()
    image_region = Region.from_size(*src_image.size)

    if image_region.overlaps(target_region):
        # 2. Margem >= 1px na leitura de pixels reais evita corte por arredondamento (ex: INTER_NEAREST em .5),
        #    mantendo o padding artificial estritamente proporcional ao kernel (0 para NEAREST)
        fetch_region = raw_src.expand(all=max(1, kernel_pad)).round_out()
        valid_region = image_region & fetch_region
        padded_region = (target_region | valid_region) if kernel_pad > 0 else valid_region
        src_data = src_image[valid_region]

        # 3. Calcula o padding (início e fim) no grid inteiro já normalizado
        pad_x_start, pad_y_start = padded_region.offset_to(valid_region).to_int()
        pad_x_end, pad_y_end = valid_region.offset_to(
            padded_region, anchor_end=True
        ).to_int()

        if pad_x_start > 0 or pad_y_start > 0 or pad_x_end > 0 or pad_y_end > 0:
            sh, sw = src_data.shape[:2]
            out_h = pad_y_start + sh + pad_y_end
            out_w = pad_x_start + sw + pad_x_end
            buf = _WARP_SRC_SCRATCH.configure(
                (out_w, out_h), src_image.format, dtype=src_image.dtype
            )[Region.from_size(out_w, out_h)]
            if src_image.format.is_straight_alpha:
                pad_straight_alpha_into(
                    buf, src_data, pad_y_start, pad_y_end, pad_x_start, pad_x_end
                )
            else:
                buf.fill(0)
                buf[pad_y_start:pad_y_start + sh, pad_x_start:pad_x_start + sw] = src_data
            src_data = buf

        # 4. A origem exata de src_data[0, 0] no espaço da imagem de origem é padded_region.top_left
        M_cv2 = calculate_patch_warp_matrix(
            matrix_global,
            padded_region.top_left,
            dest_region.top_left,
            warp_mode=warp_mode,
        )

        warp = WARP_MODE.get(warp_mode, warp_affine)
        dest_size = dest_region.size.to_int()
        return warp(src_data, M_cv2, dest_size, interp, dst=dst, format=src_image.format, auto_pad=False)

    return None


def transform_image(
    image: Image,
    angle: float = 0.0,
    scale: float | tuple[float, float] = 1.0,
    pivot_angle: tuple[float, float] | Point = (0.5, 0.5),
    pivot_scale: tuple[float, float] | Point = (0.5, 0.5),
    interp: InterpMode = InterpMode.LINEAR,
    dst: AbstractScratchBuffer | None = None,
    auto_pad: bool = True,
) -> Image:
    """Aplica rotacao e escala com pivos independentes, bounding box exata e protecao de borda."""
    width, height = float(image.width), float(image.height)
    sx, sy = (float(scale), float(scale)) if isinstance(scale, (int, float)) else (float(scale[0]), float(scale[1]))

    M_scale = create_pivot_transform_rel(mat_scale(sx, sy), width, height, *pivot_scale)
    M_rot = create_pivot_transform_rel(mat_rotation(angle), width, height, *pivot_angle)
    M_combined = M_rot @ M_scale

    min_x, min_y, bound_w, bound_h = calculate_new_rect(M_combined, (width, height))
    dsize = (max(1, int(round(bound_w))), max(1, int(round(bound_h))))

    M_affine = M_combined[:2, :].copy()
    M_affine[0, 2] -= min_x
    M_affine[1, 2] -= min_y

    if dst is not None:
        dst.configure(dsize, image.format, dtype=image.dtype)
        dst_data = dst[Region.from_size(dsize[0], dsize[1])]
    else:
        dst_data = None

    res_data = warp_affine(
        image[...],
        M_affine,
        dsize,
        interp=interp,
        dst=dst_data,
        format=image.format,
        auto_pad=auto_pad,
    )
    return Image(res_data, image.format)


def _promote_dtypes(dtypes: Sequence[np.dtype]) -> np.dtype:
    """Promotes image dtypes following uint8 < uint16 < float32."""
    resolved = [np.dtype(d) for d in dtypes]
    if any(np.issubdtype(d, np.floating) for d in resolved):
        return np.dtype(np.float32)
    if any(d == np.dtype(np.uint16) for d in resolved):
        return np.dtype(np.uint16)
    return np.dtype(np.uint8)


def _promote_group_format(images: Sequence[Image]) -> ImageFormat:
    """Resolves group composition format without discarding color channels."""
    for img in images:
        if img.format not in (ImageFormat.GRAY, ImageFormat.GRAY_ALPHA):
            return img.format.with_alpha
    return images[0].format.with_alpha


def generate_opacity_mask(
    image: Image,
    render_region: Region,
    viewport_size: tuple[float, float],
    target_size: tuple[float, float] = (32.0, 32.0),
    opacity: float = 1.0,
    blend_mode: BlendMode = BlendMode.NORMAL,
) -> np.ndarray:
    """Função usada para gerar miniaturas do layer mapeadas proporcionalmente na tela"""

    target_w = max(1, int(round(target_size[0])))
    target_h = max(1, int(round(target_size[1])))
    eroded_alpha = np.zeros((target_h, target_w), dtype=np.uint8)

    if (
        blend_mode != BlendMode.NORMAL
        or opacity <= 0.0
        or viewport_size[0] <= 0.0
        or viewport_size[1] <= 0.0
    ):
        return eroded_alpha

    scale_x = target_size[0] / viewport_size[0]
    scale_y = target_size[1] / viewport_size[1]

    tw_img = max(1, int(image.width * scale_x))
    th_img = max(1, int(image.height * scale_y))

    if image.has_alpha:
        mini_mask = np.zeros((th_img, tw_img), dtype=np.uint8)
        if _cy_min_pool_alpha is not None and image.dtype == np.uint8:
            _cy_min_pool_alpha(image[...], mini_mask)
        else:
            alpha_origin = image[..., -1]
            if alpha_origin.dtype == np.uint16:
                alpha_origin = (alpha_origin >> 8).astype(np.uint8)
            elif np.issubdtype(alpha_origin.dtype, np.floating):
                alpha_origin = np.clip(np.round(alpha_origin * 255.0), 0, 255).astype(np.uint8)
            kernel_h = max(1, image.height // th_img)
            kernel_w = max(1, image.width // tw_img)
            kernel = np.ones((kernel_h, kernel_w), dtype=np.uint8)
            eroded = cv2.erode(alpha_origin, kernel)
            mini_mask = cv2.resize(
                eroded, (tw_img, th_img), interpolation=cv2.INTER_NEAREST
            ).astype(np.uint8)
    else:
        mini_mask = np.full((th_img, tw_img), 255, dtype=np.uint8)

    if opacity < 1.0:
        mini_mask = (mini_mask.astype(np.float32) * opacity).astype(np.uint8)

    # Descobre as coordenadas proporcionais na grade target_size
    start_x = int(render_region.top_left[0] * scale_x)
    start_y = int(render_region.top_left[1] * scale_y)

    # Limites seguros na matriz target_size (caso o layer saia da tela)
    max_target_h = int(round(target_size[1]))
    max_target_w = int(round(target_size[0]))
    sy = max(0, start_y)
    ey = min(max_target_h, start_y + th_img)
    sx = max(0, start_x)
    ex = min(max_target_w, start_x + tw_img)

    # Pedaço da mini_mask que será efetivamente copiado
    my1 = sy - start_y
    my2 = my1 + (ey - sy)
    mx1 = sx - start_x
    mx2 = mx1 + (ex - sx)

    if ey > sy and ex > sx:
        eroded_alpha[sy:ey, sx:ex] = mini_mask[my1:my2, mx1:mx2]

    return eroded_alpha


def without_distortion(
    image: Image,
    edit_bbox: Region,
    dst_frame: Region,
    dst: AbstractScratchBuffer | Image | None,
) -> tuple[Image, Region] | None:
    """Copia ou cria view sem distorção usando interseção discreta em Region.to_int()."""
    edit_grid = edit_bbox.to_int()
    dst_grid = dst_frame.to_int()
    if not edit_grid.overlaps(dst_grid):
        return None

    src_view = edit_grid.overlap_with(dst_grid)
    dst_local = dst_grid.overlap_with(edit_grid)

    if dst is not None and dst_local.size != dst_grid.size:
        target_dst = dst[dst_local]
        np.copyto(target_dst, image[src_view])
        return Image(target_dst, image.format), dst_local
    return image.view(src_view), dst_local


def render_image(
    image: Image,
    plan: BaseFrame,
    m_local: np.ndarray,
    warp_mode: WarpMode = WarpMode.AFFINE,
    interp: InterpMode = InterpMode.LANCZOS,
    dst: AbstractScratchBuffer | Image | None = None,
) -> tuple[Image, Region] | None:
    """Núcleo atômico: renderiza cirurgicamente qualquer Image usando o plano/frame e a matriz local m_local."""
    dst_frame = plan.dst_region
    m_render = plan.matrix @ m_local

    # Bounding box projetado no espaço de destino do plano/frame
    edit_bbox = rect_to_region(calculate_new_rect(m_render, image.size))

    # Culling: Descarta se a edição não colide com a região visível no destino
    if dst_frame is None or not edit_bbox.overlaps(dst_frame):
        return None

    if not has_distortion(m_render):
        return without_distortion(image, edit_bbox, dst_frame, dst)

    dst_grid = dst_frame.to_int()
    patch_grid = (edit_bbox & dst_frame).round_out()
    if not dst_grid.overlaps(patch_grid):
        return None

    aligned_dst_patch = dst_grid & patch_grid
    aligned_dst_local = dst_grid.overlap_with(aligned_dst_patch)
    target_dst = dst[aligned_dst_local] if dst is not None else None

    # Executa o warp da imagem para a dest_region no espaço de destino
    resolved_warp = (
        WarpMode.PERSPECTIVE
        if warp_mode == WarpMode.PERSPECTIVE or is_perspective(m_render)
        else warp_mode
    )
    pixel_data = warp_patch(
        image, m_render, aligned_dst_patch, resolved_warp, interp, dst=target_dst
    )

    if pixel_data is None:
        return None

    warped_image = Image(pixel_data, image.format)
    return warped_image, aligned_dst_local


def render_edit(
    edit_layer: EditLayer,
    plan: BaseFrame,
    warp_mode: WarpMode = WarpMode.AFFINE,
    interp: InterpMode = InterpMode.LANCZOS,
    dst: AbstractScratchBuffer | Image | None = None,
) -> tuple[Image, Region] | None:
    """Renderiza cirurgicamente um EditLayer ajustando o LOD automaticamente através do frame."""
    scale = plan.screen_scale(edit_layer)
    lod_image, m_local = edit_layer.get_lod(scale)

    return render_image(
        lod_image,
        plan,
        m_local,
        warp_mode=warp_mode,
        interp=interp,
        dst=dst,
    )


def render_viewport_edit(
    edit_layer: EditLayer,
    plan: BaseFrame,
    scale_factor: float = 1.0,
    warp_mode: WarpMode = WarpMode.AFFINE,
    interp: InterpMode = InterpMode.LANCZOS,
    dst: AbstractScratchBuffer | Image | None = None,
) -> tuple[Image, Region] | None:
    """Auxiliar da Viewport: repassa para render_edit (o frame calcula a escala)."""
    return render_edit(edit_layer, plan, warp_mode=warp_mode, interp=interp, dst=dst)


def has_active_post_processing(layer: AbstractBaseLayer) -> bool:
    """Verifica se a camada possui efeitos ou máscaras ativas que exigem isolamento de buffer."""
    if layer.mask is not None and layer.mask.visible:
        return True
    for effect in layer.effects:
        if effect.visible:
            return True
    return False


def apply_post_processing(
    target_image: Image,
    base: AbstractBaseLayer,
    frame: BaseFrame,
    interp: InterpMode = InterpMode.LANCZOS,
) -> Image:
    """Apply mask modulation before effects (mask -> effects)."""
    image = target_image

    if base.mask is not None and base.mask.visible:
        image = base.mask.apply_to_frame(image, frame, render_edit, interp=interp)

    for effect in base.effects:
        if effect.visible:
            image = effect.apply(image, frame.matrix)

    return image


class SceneTraverser:
    """
    Encapsulates state and recursive traversal logic for rendering a 2D scene,
    executing opacity culling and composition of nested GroupLayers.
    """

    def __init__(
        self,
        renderer: BaseRenderer,
        surface: SurfaceProtocol,
        frame_cls: Callable[..., BaseFrame],
        interp: InterpMode = InterpMode.LANCZOS,
        target_size: tuple[int, int] = (32, 32),
    ):
        self.renderer = renderer
        self.surface = surface
        self.frame_cls = frame_cls
        self.interp = interp
        self.target_size = target_size
        self._miniview_shape = (
            max(1, int(round(target_size[1]))),
            max(1, int(round(target_size[0]))),
        )
        self.miniview = np.zeros(self._miniview_shape, dtype=np.uint8)

    def traverse(
        self,
        container: Sequence[BaseLayer] | Container,
        view_region: Region | None = None,
        local: bool = False,
    ) -> list[tuple[BaseLayer, Image, Region]]:
        """Percorre uma coleção ou nó raiz normalizando GroupLayer como elemento de topo."""
        nodes: Sequence[BaseLayer] | Container = (
            (container,) if isinstance(container, GroupLayer) else container
        )
        return self._traverse(nodes, view_region=view_region, local=local)

    def _traverse(
        self,
        container: Sequence[BaseLayer] | Container,
        view_region: Region | None = None,
        local: bool = False,
        miniview: np.ndarray | None = None,
    ) -> list[tuple[BaseLayer, Image, Region]]:
        active_miniview = self.miniview if miniview is None else miniview
        rendered_items: list[tuple[BaseLayer, Image, Region]] = []

        culling_size = (
            view_region.size if view_region is not None else self.surface.size
        )

        for item in reversed(container):
            frame = self.frame_cls(item, self.surface, view_region, local=local)
            if not item.is_renderable or frame.dst_region is None or frame.targ_region is None:
                continue

            if isinstance(item, GroupLayer):
                child_miniview = np.zeros(self._miniview_shape, dtype=np.uint8)
                child_view: Region | None = frame.dst_region
                if item.frame.clips_children and frame._unpadded_bounds != frame.bounds:
                    child_view = (
                        clip_to_discrete_grid(
                            frame._unpadded_bounds & frame.dst_region,
                            frame.dst_region,
                        )
                        if frame._unpadded_bounds.overlaps(frame.dst_region)
                        else None
                    )
                children_items = (
                    self._traverse(item, child_view, miniview=child_miniview)
                    if child_view is not None
                    else []
                )

                if children_items:
                    child_imgs = [img for _, img, _ in children_items]
                    group_format = _promote_group_format(child_imgs)
                    group_dtype = _promote_dtypes(
                        [self.surface.dtype, *(img.dtype for img in child_imgs)]
                    )
                    buffer = Image.new(
                        frame.dst_region.to_int().size,
                        group_format,
                        dtype=group_dtype,
                    )
                    if child_view is not None and child_view != frame.dst_region:
                        local_child = frame.dst_region.to_int().overlap_with(
                            child_view.to_int()
                        )
                        blend_target = buffer.view(local_child)
                    else:
                        blend_target = buffer
                    blend_rendered_images(reversed(children_items), blend_target)
                    group_image = apply_post_processing(
                        buffer, item, frame, self.interp
                    )
                    rendered_items.append((item, group_image, frame.targ_region))

                    group_opacity_mask = generate_opacity_mask(
                        group_image,
                        frame.targ_region,
                        culling_size,
                        self.target_size,
                        opacity=item.opacity,
                        blend_mode=item.blend_mode,
                    )
                    np.maximum(active_miniview, group_opacity_mask, out=active_miniview)
                    if np.all(active_miniview == 255):
                        break
            else:
                image = self.renderer.render_area(item, frame, self.interp)

                if image:
                    rendered_items.append((item, image, frame.targ_region))

                    layer_opacity_mask = generate_opacity_mask(
                        image,
                        frame.targ_region,
                        culling_size,
                        self.target_size,
                        opacity=item.opacity,
                        blend_mode=item.blend_mode,
                    )
                    np.maximum(active_miniview, layer_opacity_mask, out=active_miniview)
                    if np.all(active_miniview == 255):
                        break

        return rendered_items


class BaseRenderer[FrameT: BaseFrame](ABC):
    frame_cls: type[FrameT]

    def __init__(
        self,
        frame_cls: type[FrameT],
        target_size: tuple[int, int] = (32, 32),
    ):

        self.frame_cls = frame_cls
        self._target_size = target_size
        self._scratch_buffer = ScratchBuffer()

    def close(self) -> None:
        """Libera o ScratchBuffer temporário da thread atual neste renderizador."""
        self._scratch_buffer.close()

    def _render_single_edit(
        self,
        edit_layer: EditLayer,
        layer: AbstractLeafLayer,
        plan: BaseFrame,
        interp: InterpMode,
    ) -> Image | None:
        """Renderiza um único edit exatamente 1 vez com reciclagem de buffer e fast-path zero-copy."""
        dst_size = plan.dst_region.to_int().size  # type: ignore[union-attr]
        dst = self._scratch_buffer.configure(
            dst_size,
            edit_layer.image.format,
            dtype=edit_layer.image.dtype,
        )
        result = render_edit(edit_layer, plan, interp=interp, dst=dst)
        if result is None:
            return None

        edit_image, dst_region = result

        # 1. Fast-Path: Cobre 100% da área da camada sem uso de buffer (Zero-Copy direto de edit.image!)
        if not dst.was_used:
            return edit_image.crop() if has_active_post_processing(layer) else edit_image

        # 2. Fast-Path: Se o resultado cobre 100% da área de destino, desvincula do scratch buffer via crop
        if dst_region.to_int().size == dst_size:
            return edit_image.crop()

        # 3. Patch com distorção ou parcial: Mescla o resultado já obtido dentro de layer_image
        layer_image = layer.background(
            dst_size,
            layer.format,
            dtype=edit_layer.image.dtype,
        )
        edit_layer.blend_into(layer_image, edit_image, dst_region)
        return layer_image

    def _flatten_edits(
        self,
        visible_edits: list[EditLayer],
        layer: AbstractLeafLayer,
        plan: BaseFrame,
        interp: InterpMode,
    ) -> Image:
        """Renderiza múltiplos edits compondo sequencialmente no buffer da camada com scratch buffer."""
        target_dtype = (
            _promote_dtypes([e.image.dtype for e in visible_edits])
            if visible_edits
            else np.dtype(np.uint8)
        )
        layer_image = layer.background(
            plan.dst_region.to_int().size,  # type: ignore[union-attr]
            layer.format,
            dtype=target_dtype,
        )
        for edit_layer in visible_edits:
            scratch = self._scratch_buffer.configure(
                layer_image.size, edit_layer.image.format, dtype=edit_layer.image.dtype
            )
            result = render_edit(edit_layer, plan, interp=interp, dst=scratch)
            if result is None:
                continue
            edit_image, dst_region = result
            edit_layer.blend_into(layer_image, edit_image, dst_region)

        return layer_image

    def render_area(
        self,
        layer: AbstractLeafLayer,
        frame: FrameT,
        interp: InterpMode = InterpMode.LANCZOS,
    ) -> Image | None:

        dst_region = frame.dst_region
        if dst_region is None:
            return None

        visible_edits = [edit for edit in layer.edits if edit.visible]

        # Roteamento limpo: 1 edit vs múltiplos edits
        if len(visible_edits) == 1:
            image = self._render_single_edit(
                visible_edits[0],
                layer,
                frame,
                interp,
            )
            if image is None:
                image = layer.background(
                    dst_region.to_int().size,
                    layer.format,
                    dtype=visible_edits[0].image.dtype,
                )
        else:
            image = self._flatten_edits(visible_edits, layer, frame, interp)

        image = apply_post_processing(image, layer, frame, interp)
        return image

    def _compose(
        self,
        container: Sequence[BaseLayer] | Container,
        surface: SurfaceProtocol,
        target_size: Point | tuple[float, float],
        format: ImageFormat,
        interp: InterpMode,
        cache: AbstractLayerCache | None,
        *,
        effective_region: Region | None = None,
        dst: Image | None = None,
        clear: bool = True,
        frame_cls: type[BaseFrame] | None = None,
        clip_canvas: bool = False,
    ) -> Image:
        """Prepare target buffer, traverse scene (full or patch), and blend into destination."""
        if dst is not None:
            composition = dst
            if clear:
                composition.fill(surface.bg_color)
        else:
            composition = Image.new(
                target_size,
                format,
                color=surface.bg_color,
                dtype=surface.dtype,
            )

        resolved_frame_cls = self.frame_cls if frame_cls is None else frame_cls
        with freeze_geometry(container):
            if cache is None:
                render_nodes = container
            elif effective_region is not None:
                if clip_canvas:
                    render_nodes = cache.wrap(
                        container,
                        effective_region,
                        surface=surface,
                        interp=interp,
                        clip_canvas=True,
                    )
                else:
                    render_nodes = cache.wrap(
                        container,
                        effective_region,
                        surface=surface,
                        interp=interp,
                    )
            elif clip_canvas:
                render_nodes = cache.wrap(
                    container,
                    surface=surface,
                    interp=interp,
                    clip_canvas=True,
                )
            else:
                render_nodes = cache.wrap(
                    container, surface=surface, interp=interp
                )
            traverser = SceneTraverser(
                self,
                surface,
                resolved_frame_cls,
                interp=interp,
                target_size=self._target_size,
            )
            images = traverser.traverse(render_nodes, effective_region)
            return blend_rendered_images(reversed(images), composition)

    def _render_scene(
        self,
        container: Sequence[BaseLayer] | Container,
        surface: SurfaceProtocol,
        format: ImageFormat,
        interp: InterpMode,
        cache: AbstractLayerCache | None,
        *,
        dst: Image | None = None,
        clear: bool = True,
        frame_cls: type[BaseFrame] | None = None,
        clip_canvas: bool = False,
    ) -> Image:
        if dst is not None:
            expected_size = self._surface_region(surface).to_int().size.to_int()
            if dst.size != expected_size:
                raise ValueError(
                    f"Expected dst size {expected_size}, got {dst.size}."
                )
        return self._compose(
            container,
            surface,
            surface.size,
            format,
            interp,
            cache,
            dst=dst,
            clear=clear,
            frame_cls=frame_cls,
            clip_canvas=clip_canvas,
        )

    def render_scene(
        self,
        container: Sequence[BaseLayer] | Container,
        surface: SurfaceProtocol,
        format: ImageFormat = ImageFormat.RGBA,
        interp: InterpMode = InterpMode.LANCZOS,
        cache: AbstractLayerCache | None = None,
        *,
        dst: Image | None = None,
        clear: bool = True,
    ) -> Image:
        return self._render_scene(
            container,
            surface,
            format,
            interp,
            cache,
            dst=dst,
            clear=clear,
        )

    def _surface_region(self, surface: SurfaceProtocol) -> Region:
        """Retorna a região de superfície no espaço de coordenadas de saída do renderizador."""
        return surface.region

    @staticmethod
    def _resolve_patch_target(
        dst: Image,
        surf_region: Region,
        effective_region: Region,
    ) -> Image:
        """Resolve a patch destination view from either a full-surface or patch-sized Image."""
        surf_size = surf_region.to_int().size.to_int()
        patch_size = effective_region.to_int().size.to_int()
        if dst.size == surf_size:
            local_region = surf_region.to_int().overlap_with(
                effective_region.to_int()
            )
            return dst.view(local_region)
        if dst.size == patch_size:
            return dst
        raise ValueError(
            f"Expected dst size {surf_size} (surface) or {patch_size} (patch), "
            f"got {dst.size}."
        )

    def _render_patch(
        self,
        container: Sequence[BaseLayer] | Container,
        surface: SurfaceProtocol,
        view_region: Region,
        format: ImageFormat,
        interp: InterpMode,
        cache: AbstractLayerCache | None,
        *,
        dst: Image | None = None,
        clear: bool = True,
        frame_cls: type[BaseFrame] | None = None,
        clip_canvas: bool = False,
    ) -> Image | None:
        surf_region = self._surface_region(surface)
        if not surf_region.overlaps(view_region):
            return None

        effective_region = clip_to_discrete_grid(
            surf_region & view_region, surf_region
        )
        if effective_region is None:
            return None

        target_dst = (
            self._resolve_patch_target(dst, surf_region, effective_region)
            if dst is not None
            else None
        )
        return self._compose(
            container,
            surface,
            effective_region.to_int().size,
            format,
            interp,
            cache,
            effective_region=effective_region,
            dst=target_dst,
            clear=clear,
            frame_cls=frame_cls,
            clip_canvas=clip_canvas,
        )

    def render_patch(
        self,
        container: Sequence[BaseLayer] | Container,
        surface: SurfaceProtocol,
        view_region: Region,
        format: ImageFormat = ImageFormat.RGBA,
        interp: InterpMode = InterpMode.LANCZOS,
        cache: AbstractLayerCache | None = None,
        *,
        dst: Image | None = None,
        clear: bool = True,
    ) -> Image | None:
        return self._render_patch(
            container,
            surface,
            view_region,
            format,
            interp,
            cache,
            dst=dst,
            clear=clear,
        )


class CanvasRender(BaseRenderer[CanvasFrame]):
    def __init__(self):
        super().__init__(frame_cls=CanvasFrame)

    def render_layer(
        self,
        layer: BaseLayer,
        interp: InterpMode = InterpMode.LANCZOS,
        local: bool = False,
        cache: AbstractLayerCache | None = None,
    ) -> Image | None:
        roi = calculate_effective_region(layer)
        if roi is None:
            return None

        if isinstance(layer, GroupLayer):
            with freeze_geometry([layer]):
                render_node = (
                    cache.wrap(layer, interp=interp) if cache is not None else layer
                )
                traverser = SceneTraverser(
                    self,
                    Canvas(roi),
                    self.frame_cls,
                    interp=interp,
                    target_size=self._target_size,
                )
                items = traverser.traverse(render_node, local=local)
                return items[0][1] if items else None

        if not isinstance(layer, AbstractLeafLayer):
            raise TypeError(
                f"Expected Layer, TextLayer or GroupLayer, got {type(layer).__name__}."
            )

        with freeze_geometry([layer]):
            frame = CanvasFrame(layer, Canvas(roi), local=local)
            render_target = (
                cache.wrap(layer, interp=interp) if cache is not None else layer
            )
            return self.render_area(render_target, frame, interp=interp)

    def render_container(
        self,
        container: Sequence[BaseLayer] | Container,
        format: ImageFormat = ImageFormat.RGBA,
        interp: InterpMode = InterpMode.LANCZOS,
        bg_color: tuple[int, ...] | None = None,
        cache: AbstractLayerCache | None = None,
    ) -> Image | None:
        """Renderiza um contêiner ou sequência de nós (camadas ou grupos) instanciando automaticamente um Canvas
        ajustado à união das regiões efetivas de todos os nós renderizáveis.
        """
        nodes: Sequence[BaseLayer] | Container = (
            (container,) if isinstance(container, GroupLayer) else container
        )
        regions = [
            roi
            for node in nodes
            if node.is_renderable
            and (roi := calculate_effective_region(node)) is not None
        ]
        if not regions:
            return None

        roi = reduce(or_, regions)
        canvas = Canvas(roi, bg_color=bg_color)
        return self.render_scene(
            container, canvas, format=format, interp=interp, cache=cache
        )


class ViewportRender(BaseRenderer[ViewportFrame]):
    def __init__(self):
        super().__init__(frame_cls=ViewportFrame)

    def _surface_region(self, surface: SurfaceProtocol) -> Region:
        """Retorna a região de tela da Viewport em coordenadas de saída (0, 0, w, h)."""
        return Region.from_size(*surface.size)

    def render_canvas(
        self,
        container: Sequence[BaseLayer] | Container,
        viewport: Viewport,
        view_region: Region | None = None,
        format: ImageFormat = ImageFormat.RGBA,
        interp: InterpMode = InterpMode.LANCZOS,
        cache: AbstractLayerCache | None = None,
        *,
        dst: Image | None = None,
        clear: bool = True,
    ) -> Image | None:
        """Render the scene clipped to the Canvas bounds using ViewportCanvasFrame."""
        if view_region is not None:
            return self._render_patch(
                container,
                viewport,
                view_region,
                format,
                interp,
                cache,
                dst=dst,
                clear=clear,
                frame_cls=ViewportCanvasFrame,
                clip_canvas=True,
            )
        return self._render_scene(
            container,
            viewport,
            format,
            interp,
            cache,
            dst=dst,
            clear=clear,
            frame_cls=ViewportCanvasFrame,
            clip_canvas=True,
        )
