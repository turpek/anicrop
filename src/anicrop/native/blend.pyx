# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True
# cython: initializedcheck=False

from libc.stdint cimport uint8_t, uint16_t, uint32_t, uint64_t
from libc.stdlib cimport free, malloc
from libc.math cimport fabsf, powf, roundf, sqrtf
from libc.string cimport memcpy, memset
from cython.parallel cimport prange


# =========================================================================
# Fused Type para Suporte Multi-Profundidade (uint8, uint16, float32)
# =========================================================================

ctypedef fused pixel_t:
    uint8_t
    uint16_t
    float


# =========================================================================
# Funções Auxiliares e Tabelas Pré-Calculadas (LUT)
# =========================================================================

cdef inline uint8_t clamp_u8(uint32_t v) noexcept nogil:
    return 255 if v > 255 else <uint8_t>v

cdef inline uint8_t clamp_f_u8(float v) noexcept nogil:
    """Arredondamento inline para [0, 255] sem chamada externa a roundf."""
    if v <= <float>0.0:
        return 0
    if v >= <float>254.5:
        return 255
    return <uint8_t>(v + <float>0.5)

cdef inline uint16_t clamp_f_u16(float v) noexcept nogil:
    """Arredondamento inline para [0, 65535] sem chamada externa a roundf."""
    if v <= <float>0.0:
        return 0
    if v >= <float>65534.5:
        return 65535
    return <uint16_t>(v + <float>0.5)

cdef inline uint32_t div255(uint32_t v) noexcept nogil:
    """Divisão inteira exata por 255 usando bitshift (1 ciclo de CPU)."""
    return (v + 1 + (v >> 8)) >> 8

cdef inline uint32_t div255_round(uint32_t v) noexcept nogil:
    """Divisão inteira por 255 com arredondamento para o mais próximo sem divisão de hardware."""
    cdef uint32_t t = v + 128
    return (t + (t >> 8)) >> 8


cdef inline void _validate_row_contiguous_3d(
    Py_ssize_t w,
    Py_ssize_t ch,
    Py_ssize_t stride_x,
    Py_ssize_t stride_c,
    Py_ssize_t itemsize,
) except *:
    """Garante que o buffer 3D seja contíguo por linha antes de aritmética direta de ponteiros."""
    if (ch > 1 and stride_c != itemsize) or (w > 1 and stride_x != ch * itemsize):
        raise ValueError(
            "Buffer 3D deve ser contíguo por linha (strides[1] == ch * itemsize e strides[2] == itemsize)."
        )

cdef inline uint8_t rgb_to_gray_u8(uint8_t r, uint8_t g, uint8_t b) noexcept nogil:
    # ITU-R BT.601: 0.299 * R + 0.587 * G + 0.114 * B
    return <uint8_t>((19595 * <uint32_t>r + 38470 * <uint32_t>g + 7471 * <uint32_t>b + 32768) >> 16)

# Tabela estática pré-calculada sRGB -> Linear (256 valores)
cdef float SRGB_TO_LIN[256]

# Tabela estática pré-calculada Linear -> sRGB (4096 valores para lookup O(1) sem powf)
cdef uint8_t LIN_TO_SRGB[4096]

# Tabela estática de recíproco em ponto fixo Q48 para divisão por (out_a * 255):
# RCP_DENOM_Q48[a] = (1 << 48) // (a * 255) para a in 1..255
cdef uint64_t RCP_DENOM_Q48[256]

cdef void _init_lut() noexcept nogil:
    cdef int i
    cdef float lin_val, inv_gamma = 1.0 / 2.2
    for i in range(256):
        SRGB_TO_LIN[i] = powf(<float>i / 255.0, 2.2)
        if i == 0:
            RCP_DENOM_Q48[0] = 0
        else:
            RCP_DENOM_Q48[i] = (<uint64_t>1 << 48) // (<uint64_t>i * 255)

    for i in range(4096):
        lin_val = <float>i / 4095.0
        LIN_TO_SRGB[i] = clamp_f_u8(powf(lin_val, inv_gamma) * 255.0)

cdef inline uint8_t lin_to_srgb_u8(float lin) noexcept nogil:
    if lin <= 0.0:
        return 0
    if lin >= 1.0:
        return 255
    cdef int idx = <int>(lin * 4095.0 + 0.5)
    if idx > 4095:
        idx = 4095
    return LIN_TO_SRGB[idx]

_init_lut()


# =========================================================================
# 1. BLEND NORMAL (Porter-Duff Over)
# =========================================================================

cdef void _blend_normal_u8(
    uint8_t[:, :, :] base,
    uint8_t[:, :, :] edit,
    float opacity,
) noexcept nogil:
    cdef int h = min(base.shape[0], edit.shape[0])
    cdef int w = min(base.shape[1], edit.shape[1])
    if h <= 0 or w <= 0:
        return
    cdef int b_ch = base.shape[2]
    cdef int e_ch = edit.shape[2]

    cdef bint b_has_alpha = (b_ch == 2 or b_ch == 4)
    cdef bint e_has_alpha = (e_ch == 2 or e_ch == 4)
    cdef int b_colors = 1 if (b_ch == 1 or b_ch == 2) else 3
    cdef int e_colors = 1 if (e_ch == 1 or e_ch == 2) else 3

    if opacity <= <float>0.0:
        return
    cdef float op = <float>1.0 if opacity >= <float>1.0 else opacity
    cdef float inv_op = <float>1.0 - op
    cdef float inv255 = <float>(1.0 / 255.0)
    cdef float op_scale = op * inv255

    cdef int y, x, b_idx, e_idx
    cdef uint8_t* b_row
    cdef const uint8_t* e_row
    cdef uint32_t ae_raw, ae, inv_ae, ab, w_e, w_b, denom
    cdef uint32_t er, eg, eb
    cdef float ae_f, inv_ae_f, ab_f, term_b_f, out_a_f, inv_out_a, w_e_f, w_b_f, inv_denom

    # Fast-Path 1: RGB -> RGB (Sem Alfa)
    if b_ch == 3 and e_ch == 3:
        if op >= <float>1.0:
            for y in prange(h, schedule='static'):
                memcpy(&base[y, 0, 0], &edit[y, 0, 0], w * 3)
        else:
            for y in prange(h, schedule='static'):
                b_row = &base[y, 0, 0]
                e_row = &edit[y, 0, 0]
                for x in range(w * 3):
                    b_row[x] = clamp_f_u8(<float>e_row[x] * op + <float>b_row[x] * inv_op)

    # Fast-Path 2: RGB -> RGBA (Opaco sobre buffer RGBA)
    elif b_ch == 4 and e_ch == 3:
        if op >= <float>1.0:
            for y in prange(h, schedule='static'):
                b_row = &base[y, 0, 0]
                e_row = &edit[y, 0, 0]
                for x in range(w):
                    b_idx = x << 2
                    e_idx = x * 3
                    b_row[b_idx + 0] = e_row[e_idx + 0]
                    b_row[b_idx + 1] = e_row[e_idx + 1]
                    b_row[b_idx + 2] = e_row[e_idx + 2]
                    b_row[b_idx + 3] = 255
        else:
            for y in prange(h, schedule='static'):
                b_row = &base[y, 0, 0]
                e_row = &edit[y, 0, 0]
                for x in range(w):
                    b_idx = x << 2
                    e_idx = x * 3
                    ab = b_row[b_idx + 3]
                    if ab == 0:
                        b_row[b_idx + 0] = e_row[e_idx + 0]
                        b_row[b_idx + 1] = e_row[e_idx + 1]
                        b_row[b_idx + 2] = e_row[e_idx + 2]
                        b_row[b_idx + 3] = clamp_f_u8(op * <float>255.0)
                        continue
                    if ab == 255:
                        b_row[b_idx + 0] = clamp_f_u8(<float>e_row[e_idx + 0] * op + <float>b_row[b_idx + 0] * inv_op)
                        b_row[b_idx + 1] = clamp_f_u8(<float>e_row[e_idx + 1] * op + <float>b_row[b_idx + 1] * inv_op)
                        b_row[b_idx + 2] = clamp_f_u8(<float>e_row[e_idx + 2] * op + <float>b_row[b_idx + 2] * inv_op)
                        continue
                    ab_f = <float>ab * inv255
                    term_b_f = ab_f * inv_op
                    out_a_f = op + term_b_f
                    inv_out_a = <float>1.0 / out_a_f
                    w_e_f = op * inv_out_a
                    w_b_f = term_b_f * inv_out_a
                    b_row[b_idx + 0] = clamp_f_u8(<float>e_row[e_idx + 0] * w_e_f + <float>b_row[b_idx + 0] * w_b_f)
                    b_row[b_idx + 1] = clamp_f_u8(<float>e_row[e_idx + 1] * w_e_f + <float>b_row[b_idx + 1] * w_b_f)
                    b_row[b_idx + 2] = clamp_f_u8(<float>e_row[e_idx + 2] * w_e_f + <float>b_row[b_idx + 2] * w_b_f)
                    b_row[b_idx + 3] = clamp_f_u8(out_a_f * <float>255.0)

    # Fast-Path 3: RGBA -> RGB (Com Alfa sobre Fundo Opaco)
    elif b_ch == 3 and e_ch == 4:
        if op >= <float>1.0:
            for y in prange(h, schedule='static'):
                b_row = &base[y, 0, 0]
                e_row = &edit[y, 0, 0]
                for x in range(w):
                    b_idx = x * 3
                    e_idx = x << 2
                    ae = e_row[e_idx + 3]
                    if ae == 0:
                        continue
                    if ae == 255:
                        b_row[b_idx + 0] = e_row[e_idx + 0]
                        b_row[b_idx + 1] = e_row[e_idx + 1]
                        b_row[b_idx + 2] = e_row[e_idx + 2]
                    else:
                        inv_ae = 255 - ae
                        b_row[b_idx + 0] = <uint8_t>div255_round(e_row[e_idx + 0] * ae + b_row[b_idx + 0] * inv_ae)
                        b_row[b_idx + 1] = <uint8_t>div255_round(e_row[e_idx + 1] * ae + b_row[b_idx + 1] * inv_ae)
                        b_row[b_idx + 2] = <uint8_t>div255_round(e_row[e_idx + 2] * ae + b_row[b_idx + 2] * inv_ae)
        else:
            for y in prange(h, schedule='static'):
                b_row = &base[y, 0, 0]
                e_row = &edit[y, 0, 0]
                for x in range(w):
                    b_idx = x * 3
                    e_idx = x << 2
                    ae_raw = e_row[e_idx + 3]
                    if ae_raw == 0:
                        continue
                    ae_f = <float>ae_raw * op_scale
                    inv_ae_f = <float>1.0 - ae_f
                    b_row[b_idx + 0] = clamp_f_u8(<float>e_row[e_idx + 0] * ae_f + <float>b_row[b_idx + 0] * inv_ae_f)
                    b_row[b_idx + 1] = clamp_f_u8(<float>e_row[e_idx + 1] * ae_f + <float>b_row[b_idx + 1] * inv_ae_f)
                    b_row[b_idx + 2] = clamp_f_u8(<float>e_row[e_idx + 2] * ae_f + <float>b_row[b_idx + 2] * inv_ae_f)

    # Fast-Path 4: RGBA -> RGBA
    elif b_ch == 4 and e_ch == 4:
        if op >= <float>1.0:
            for y in prange(h, schedule='static'):
                b_row = &base[y, 0, 0]
                e_row = &edit[y, 0, 0]
                for x in range(w):
                    e_idx = x << 2
                    b_idx = x << 2

                    ae = e_row[e_idx + 3]
                    if ae == 0:
                        continue

                    ab = b_row[b_idx + 3]
                    if ae == 255 or ab == 0:
                        (<uint32_t*>&b_row[b_idx])[0] = (<const uint32_t*>&e_row[e_idx])[0]
                        continue

                    if ab == 255:
                        inv_ae = 255 - ae
                        b_row[b_idx + 0] = <uint8_t>div255_round(e_row[e_idx + 0] * ae + b_row[b_idx + 0] * inv_ae)
                        b_row[b_idx + 1] = <uint8_t>div255_round(e_row[e_idx + 1] * ae + b_row[b_idx + 1] * inv_ae)
                        b_row[b_idx + 2] = <uint8_t>div255_round(e_row[e_idx + 2] * ae + b_row[b_idx + 2] * inv_ae)
                        continue

                    w_e = ae * 255
                    w_b = ab * (255 - ae)
                    denom = w_e + w_b
                    inv_denom = <float>1.0 / <float>denom

                    b_row[b_idx + 0] = clamp_f_u8(<float>(e_row[e_idx + 0] * w_e + b_row[b_idx + 0] * w_b) * inv_denom)
                    b_row[b_idx + 1] = clamp_f_u8(<float>(e_row[e_idx + 1] * w_e + b_row[b_idx + 1] * w_b) * inv_denom)
                    b_row[b_idx + 2] = clamp_f_u8(<float>(e_row[e_idx + 2] * w_e + b_row[b_idx + 2] * w_b) * inv_denom)
                    b_row[b_idx + 3] = <uint8_t>div255_round(denom)
        else:
            for y in prange(h, schedule='static'):
                b_row = &base[y, 0, 0]
                e_row = &edit[y, 0, 0]
                for x in range(w):
                    e_idx = x << 2
                    b_idx = x << 2

                    ae_raw = e_row[e_idx + 3]
                    if ae_raw == 0:
                        continue

                    ae_f = <float>ae_raw * op_scale
                    ab = b_row[b_idx + 3]
                    if ab == 0:
                        b_row[b_idx + 0] = e_row[e_idx + 0]
                        b_row[b_idx + 1] = e_row[e_idx + 1]
                        b_row[b_idx + 2] = e_row[e_idx + 2]
                        b_row[b_idx + 3] = clamp_f_u8(ae_f * <float>255.0)
                        continue

                    if ab == 255:
                        inv_ae_f = <float>1.0 - ae_f
                        b_row[b_idx + 0] = clamp_f_u8(<float>e_row[e_idx + 0] * ae_f + <float>b_row[b_idx + 0] * inv_ae_f)
                        b_row[b_idx + 1] = clamp_f_u8(<float>e_row[e_idx + 1] * ae_f + <float>b_row[b_idx + 1] * inv_ae_f)
                        b_row[b_idx + 2] = clamp_f_u8(<float>e_row[e_idx + 2] * ae_f + <float>b_row[b_idx + 2] * inv_ae_f)
                        continue

                    ab_f = <float>ab * inv255
                    term_b_f = ab_f * (<float>1.0 - ae_f)
                    out_a_f = ae_f + term_b_f
                    inv_out_a = <float>1.0 / out_a_f
                    w_e_f = ae_f * inv_out_a
                    w_b_f = term_b_f * inv_out_a

                    b_row[b_idx + 0] = clamp_f_u8(<float>e_row[e_idx + 0] * w_e_f + <float>b_row[b_idx + 0] * w_b_f)
                    b_row[b_idx + 1] = clamp_f_u8(<float>e_row[e_idx + 1] * w_e_f + <float>b_row[b_idx + 1] * w_b_f)
                    b_row[b_idx + 2] = clamp_f_u8(<float>e_row[e_idx + 2] * w_e_f + <float>b_row[b_idx + 2] * w_b_f)
                    b_row[b_idx + 3] = clamp_f_u8(out_a_f * <float>255.0)

    else:
        # Caminho geral cobrindo Grayscale e Gray-Alpha
        for y in prange(h, schedule='static'):
            b_row = &base[y, 0, 0]
            e_row = &edit[y, 0, 0]
            for x in range(w):
                b_idx = x * b_ch
                e_idx = x * e_ch

                ae_raw = e_row[e_idx + e_ch - 1] if e_has_alpha else 255
                if ae_raw == 0:
                    continue

                if e_colors == 3:
                    er = e_row[e_idx + 0]
                    eg = e_row[e_idx + 1]
                    eb = e_row[e_idx + 2]
                    if b_colors == 1:
                        er = rgb_to_gray_u8(<uint8_t>er, <uint8_t>eg, <uint8_t>eb)
                        eg = er
                        eb = er
                else:
                    er = e_row[e_idx + 0]
                    eg = er
                    eb = er

                ae_f = <float>ae_raw * op_scale
                if b_has_alpha:
                    ab = b_row[b_idx + b_ch - 1]
                    if ab == 0:
                        if b_colors == 3:
                            b_row[b_idx + 0] = <uint8_t>er
                            b_row[b_idx + 1] = <uint8_t>eg
                            b_row[b_idx + 2] = <uint8_t>eb
                        else:
                            b_row[b_idx + 0] = <uint8_t>er
                        b_row[b_idx + b_ch - 1] = clamp_f_u8(ae_f * <float>255.0)
                        continue

                    ab_f = <float>ab * inv255
                    term_b_f = ab_f * (<float>1.0 - ae_f)
                    out_a_f = ae_f + term_b_f
                    inv_out_a = <float>1.0 / out_a_f
                    w_e_f = ae_f * inv_out_a
                    w_b_f = term_b_f * inv_out_a
                    if b_colors == 3:
                        b_row[b_idx + 0] = clamp_f_u8(<float>er * w_e_f + <float>b_row[b_idx + 0] * w_b_f)
                        b_row[b_idx + 1] = clamp_f_u8(<float>eg * w_e_f + <float>b_row[b_idx + 1] * w_b_f)
                        b_row[b_idx + 2] = clamp_f_u8(<float>eb * w_e_f + <float>b_row[b_idx + 2] * w_b_f)
                    else:
                        b_row[b_idx + 0] = clamp_f_u8(<float>er * w_e_f + <float>b_row[b_idx + 0] * w_b_f)

                    b_row[b_idx + b_ch - 1] = clamp_f_u8(out_a_f * <float>255.0)
                else:
                    inv_ae_f = <float>1.0 - ae_f
                    if b_colors == 3:
                        b_row[b_idx + 0] = clamp_f_u8(<float>er * ae_f + <float>b_row[b_idx + 0] * inv_ae_f)
                        b_row[b_idx + 1] = clamp_f_u8(<float>eg * ae_f + <float>b_row[b_idx + 1] * inv_ae_f)
                        b_row[b_idx + 2] = clamp_f_u8(<float>eb * ae_f + <float>b_row[b_idx + 2] * inv_ae_f)
                    else:
                        b_row[b_idx + 0] = clamp_f_u8(<float>er * ae_f + <float>b_row[b_idx + 0] * inv_ae_f)


cdef void _blend_normal_u16(
    uint16_t[:, :, :] base,
    uint16_t[:, :, :] edit,
    float opacity,
) noexcept nogil:
    cdef int h = min(base.shape[0], edit.shape[0])
    cdef int w = min(base.shape[1], edit.shape[1])
    cdef int b_ch = base.shape[2]
    cdef int e_ch = edit.shape[2]

    cdef bint b_has_alpha = (b_ch == 2 or b_ch == 4)
    cdef bint e_has_alpha = (e_ch == 2 or e_ch == 4)
    cdef int b_colors = 1 if (b_ch == 1 or b_ch == 2) else 3
    cdef int e_colors = 1 if (e_ch == 1 or e_ch == 2) else 3

    cdef int y, x, b_idx, e_idx
    cdef uint16_t* b_row
    cdef const uint16_t* e_row
    cdef float ae_raw, ae, inv_ae, ab, out_a, out_a_safe
    cdef float er, eg, eb, br, bg, bb

    for y in prange(h, schedule='static'):
        b_row = &base[y, 0, 0]
        e_row = &edit[y, 0, 0]
        for x in range(w):
            b_idx = x * b_ch
            e_idx = x * e_ch

            ae_raw = <float>(e_row[e_idx + e_ch - 1]) / 65535.0 if e_has_alpha else 1.0
            ae = ae_raw * opacity
            if ae <= 0.0:
                continue

            inv_ae = 1.0 - ae
            if e_colors == 3:
                er = <float>(e_row[e_idx + 0])
                eg = <float>(e_row[e_idx + 1])
                eb = <float>(e_row[e_idx + 2])
                if b_colors == 1:
                    er = 0.299 * er + 0.587 * eg + 0.114 * eb
                    eg = er
                    eb = er
            else:
                er = <float>(e_row[e_idx + 0])
                eg = er
                eb = er

            if b_has_alpha:
                ab = <float>(b_row[b_idx + b_ch - 1]) / 65535.0
                out_a = ae + ab * inv_ae
                out_a_safe = out_a if out_a > 0.0 else 1.0

                if b_colors == 3:
                    br = <float>(b_row[b_idx + 0])
                    bg = <float>(b_row[b_idx + 1])
                    bb = <float>(b_row[b_idx + 2])
                    b_row[b_idx + 0] = clamp_f_u16((er * ae + br * ab * inv_ae) / out_a_safe)
                    b_row[b_idx + 1] = clamp_f_u16((eg * ae + bg * ab * inv_ae) / out_a_safe)
                    b_row[b_idx + 2] = clamp_f_u16((eb * ae + bb * ab * inv_ae) / out_a_safe)
                else:
                    br = <float>(b_row[b_idx + 0])
                    b_row[b_idx + 0] = clamp_f_u16((er * ae + br * ab * inv_ae) / out_a_safe)

                b_row[b_idx + b_ch - 1] = clamp_f_u16(out_a * <float>65535.0)
            else:
                if b_colors == 3:
                    br = <float>(b_row[b_idx + 0])
                    bg = <float>(b_row[b_idx + 1])
                    bb = <float>(b_row[b_idx + 2])
                    b_row[b_idx + 0] = clamp_f_u16(er * ae + br * inv_ae)
                    b_row[b_idx + 1] = clamp_f_u16(eg * ae + bg * inv_ae)
                    b_row[b_idx + 2] = clamp_f_u16(eb * ae + bb * inv_ae)
                else:
                    br = <float>(b_row[b_idx + 0])
                    b_row[b_idx + 0] = clamp_f_u16(er * ae + br * inv_ae)


cdef void _blend_normal_f32(
    float[:, :, :] base,
    float[:, :, :] edit,
    float opacity,
) noexcept nogil:
    cdef int h = min(base.shape[0], edit.shape[0])
    cdef int w = min(base.shape[1], edit.shape[1])
    cdef int b_ch = base.shape[2]
    cdef int e_ch = edit.shape[2]

    cdef bint b_has_alpha = (b_ch == 2 or b_ch == 4)
    cdef bint e_has_alpha = (e_ch == 2 or e_ch == 4)
    cdef int b_colors = 1 if (b_ch == 1 or b_ch == 2) else 3
    cdef int e_colors = 1 if (e_ch == 1 or e_ch == 2) else 3

    cdef int y, x, b_idx, e_idx
    cdef float* b_row
    cdef const float* e_row
    cdef float ae_raw, ae, inv_ae, ab, out_a, out_a_safe
    cdef float er, eg, eb, br, bg, bb

    for y in prange(h, schedule='static'):
        b_row = &base[y, 0, 0]
        e_row = &edit[y, 0, 0]
        for x in range(w):
            b_idx = x * b_ch
            e_idx = x * e_ch

            ae_raw = e_row[e_idx + e_ch - 1] if e_has_alpha else 1.0
            ae = ae_raw * opacity
            if ae <= 0.0:
                continue

            inv_ae = 1.0 - ae
            if e_colors == 3:
                er = e_row[e_idx + 0]
                eg = e_row[e_idx + 1]
                eb = e_row[e_idx + 2]
                if b_colors == 1:
                    er = 0.299 * er + 0.587 * eg + 0.114 * eb
                    eg = er
                    eb = er
            else:
                er = e_row[e_idx + 0]
                eg = er
                eb = er

            if b_has_alpha:
                ab = b_row[b_idx + b_ch - 1]
                out_a = ae + ab * inv_ae
                out_a_safe = out_a if out_a > 0.0 else 1.0

                if b_colors == 3:
                    br = b_row[b_idx + 0]
                    bg = b_row[b_idx + 1]
                    bb = b_row[b_idx + 2]
                    b_row[b_idx + 0] = (er * ae + br * ab * inv_ae) / out_a_safe
                    b_row[b_idx + 1] = (eg * ae + bg * ab * inv_ae) / out_a_safe
                    b_row[b_idx + 2] = (eb * ae + bb * ab * inv_ae) / out_a_safe
                else:
                    br = b_row[b_idx + 0]
                    b_row[b_idx + 0] = (er * ae + br * ab * inv_ae) / out_a_safe

                b_row[b_idx + b_ch - 1] = out_a
            else:
                if b_colors == 3:
                    br = b_row[b_idx + 0]
                    bg = b_row[b_idx + 1]
                    bb = b_row[b_idx + 2]
                    b_row[b_idx + 0] = er * ae + br * inv_ae
                    b_row[b_idx + 1] = eg * ae + bg * inv_ae
                    b_row[b_idx + 2] = eb * ae + bb * inv_ae
                else:
                    br = b_row[b_idx + 0]
                    b_row[b_idx + 0] = er * ae + br * inv_ae


def blend_normal(
    pixel_t[:, :, :] base,
    pixel_t[:, :, :] edit,
    float opacity = 1.0,
):
    """Implementação unificada em Cython com Fused Types, Q16, ponteiros C e OpenMP."""
    if opacity <= 0.0:
        return
    if base.shape[0] <= 0 or base.shape[1] <= 0 or edit.shape[0] <= 0 or edit.shape[1] <= 0:
        return

    _validate_row_contiguous_3d(
        base.shape[1], base.shape[2], base.strides[1], base.strides[2], sizeof(pixel_t)
    )
    _validate_row_contiguous_3d(
        edit.shape[1], edit.shape[2], edit.strides[1], edit.strides[2], sizeof(pixel_t)
    )

    with nogil:
        if pixel_t is uint8_t:
            _blend_normal_u8(base, edit, opacity)
        elif pixel_t is uint16_t:
            _blend_normal_u16(base, edit, opacity)
        elif pixel_t is float:
            _blend_normal_f32(base, edit, opacity)


# =========================================================================
# 1.1 BLEND MULTIPLY (Multiplicação W3C com Suporte a Alpha e Porter-Duff)
# =========================================================================

cdef void _blend_multiply_u8(
    uint8_t[:, :, :] base,
    uint8_t[:, :, :] edit,
    float opacity,
) noexcept nogil:
    cdef int h = min(base.shape[0], edit.shape[0])
    cdef int w = min(base.shape[1], edit.shape[1])
    cdef int b_ch = base.shape[2]
    cdef int e_ch = edit.shape[2]

    cdef bint b_has_alpha = (b_ch == 2 or b_ch == 4)
    cdef bint e_has_alpha = (e_ch == 2 or e_ch == 4)
    cdef int b_colors = 1 if (b_ch == 1 or b_ch == 2) else 3
    cdef int e_colors = 1 if (e_ch == 1 or e_ch == 2) else 3

    cdef uint32_t op_u8 = <uint32_t>roundf(opacity * 255.0) if opacity < 1.0 else 255

    cdef int y, x, b_idx, e_idx
    cdef uint8_t* b_row
    cdef const uint8_t* e_row
    cdef uint32_t ae_raw, ae, inv_ae, ab, inv_ab, out_a, half_denom
    cdef uint64_t rcp_mult
    cdef uint32_t term_e, term_b, term_m, num, mr, mg, mb
    cdef uint32_t er, eg, eb

    # Fast-Path 1: RGB -> RGB (Sem Alfa)
    if b_ch == 3 and e_ch == 3:
        if op_u8 >= 255:
            for y in prange(h, schedule='static'):
                b_row = &base[y, 0, 0]
                e_row = &edit[y, 0, 0]
                for x in range(w * 3):
                    b_row[x] = <uint8_t>div255_round(b_row[x] * e_row[x])
        else:
            for y in prange(h, schedule='static'):
                b_row = &base[y, 0, 0]
                e_row = &edit[y, 0, 0]
                for x in range(w * 3):
                    mr = div255_round(b_row[x] * e_row[x])
                    b_row[x] = <uint8_t>div255_round(mr * op_u8 + b_row[x] * (255 - op_u8))

    # Fast-Path 2: RGBA -> RGB (Overlay com Alfa sobre Fundo Opaco)
    elif b_ch == 3 and e_ch == 4:
        for y in prange(h, schedule='static'):
            b_row = &base[y, 0, 0]
            e_row = &edit[y, 0, 0]
            for x in range(w):
                e_idx = x << 2
                ae_raw = e_row[e_idx + 3]
                if ae_raw == 0:
                    continue
                ae = div255_round(ae_raw * op_u8) if op_u8 < 255 else ae_raw
                if ae == 0:
                    continue

                b_idx = x * 3
                inv_ae = 255 - ae

                mr = div255_round(b_row[b_idx + 0] * e_row[e_idx + 0])
                b_row[b_idx + 0] = <uint8_t>div255_round(mr * ae + b_row[b_idx + 0] * inv_ae)

                mg = div255_round(b_row[b_idx + 1] * e_row[e_idx + 1])
                b_row[b_idx + 1] = <uint8_t>div255_round(mg * ae + b_row[b_idx + 1] * inv_ae)

                mb = div255_round(b_row[b_idx + 2] * e_row[e_idx + 2])
                b_row[b_idx + 2] = <uint8_t>div255_round(mb * ae + b_row[b_idx + 2] * inv_ae)

    # Fast-Path 3: RGB -> RGBA (Overlay Opaco sobre Fundo com Alfa)
    elif b_ch == 4 and e_ch == 3:
        for y in prange(h, schedule='static'):
            b_row = &base[y, 0, 0]
            e_row = &edit[y, 0, 0]
            for x in range(w):
                b_idx = x << 2
                e_idx = x * 3
                ae = op_u8 if op_u8 < 255 else 255
                ab = b_row[b_idx + 3]

                inv_ae = 255 - ae
                inv_ab = 255 - ab

                out_a = div255_round(ae * 255 + ab * inv_ae)
                if out_a == 0:
                    b_row[b_idx + 3] = 0
                    continue

                half_denom = (out_a * 255) >> 1
                rcp_mult = RCP_DENOM_Q48[out_a]

                term_e = inv_ab * ae
                term_b = inv_ae * ab
                term_m = ae * ab

                mr = div255_round(b_row[b_idx + 0] * e_row[e_idx + 0])
                num = term_e * e_row[e_idx + 0] + term_b * b_row[b_idx + 0] + term_m * mr
                b_row[b_idx + 0] = clamp_u8(<uint32_t>(((<uint64_t>(num + half_denom) * rcp_mult) >> 48)))

                mg = div255_round(b_row[b_idx + 1] * e_row[e_idx + 1])
                num = term_e * e_row[e_idx + 1] + term_b * b_row[b_idx + 1] + term_m * mg
                b_row[b_idx + 1] = clamp_u8(<uint32_t>(((<uint64_t>(num + half_denom) * rcp_mult) >> 48)))

                mb = div255_round(b_row[b_idx + 2] * e_row[e_idx + 2])
                num = term_e * e_row[e_idx + 2] + term_b * b_row[b_idx + 2] + term_m * mb
                b_row[b_idx + 2] = clamp_u8(<uint32_t>(((<uint64_t>(num + half_denom) * rcp_mult) >> 48)))

                b_row[b_idx + 3] = <uint8_t>out_a

    # Fast-Path 4: RGBA -> RGBA (Ambos com canal Alfa)
    elif b_ch == 4 and e_ch == 4:
        for y in prange(h, schedule='static'):
            b_row = &base[y, 0, 0]
            e_row = &edit[y, 0, 0]
            for x in range(w):
                e_idx = x << 2
                ae_raw = e_row[e_idx + 3]
                if ae_raw == 0:
                    continue
                ae = div255_round(ae_raw * op_u8) if op_u8 < 255 else ae_raw
                if ae == 0:
                    continue

                b_idx = x << 2
                ab = b_row[b_idx + 3]
                if ab == 0:
                    b_row[b_idx + 0] = e_row[e_idx + 0]
                    b_row[b_idx + 1] = e_row[e_idx + 1]
                    b_row[b_idx + 2] = e_row[e_idx + 2]
                    b_row[b_idx + 3] = <uint8_t>ae
                    continue

                if ab == 255:
                    if ae == 255:
                        b_row[b_idx + 0] = <uint8_t>div255_round(b_row[b_idx + 0] * e_row[e_idx + 0])
                        b_row[b_idx + 1] = <uint8_t>div255_round(b_row[b_idx + 1] * e_row[e_idx + 1])
                        b_row[b_idx + 2] = <uint8_t>div255_round(b_row[b_idx + 2] * e_row[e_idx + 2])
                        continue
                    inv_ae = 255 - ae
                    mr = div255_round(b_row[b_idx + 0] * e_row[e_idx + 0])
                    b_row[b_idx + 0] = <uint8_t>div255_round(mr * ae + b_row[b_idx + 0] * inv_ae)
                    mg = div255_round(b_row[b_idx + 1] * e_row[e_idx + 1])
                    b_row[b_idx + 1] = <uint8_t>div255_round(mg * ae + b_row[b_idx + 1] * inv_ae)
                    mb = div255_round(b_row[b_idx + 2] * e_row[e_idx + 2])
                    b_row[b_idx + 2] = <uint8_t>div255_round(mb * ae + b_row[b_idx + 2] * inv_ae)
                    continue

                inv_ae = 255 - ae
                inv_ab = 255 - ab

                out_a = div255_round(ae * 255 + ab * inv_ae)
                if out_a == 0:
                    b_row[b_idx + 3] = 0
                    continue

                half_denom = (out_a * 255) >> 1
                rcp_mult = RCP_DENOM_Q48[out_a]

                term_e = inv_ab * ae
                term_b = inv_ae * ab
                term_m = ae * ab

                mr = div255_round(b_row[b_idx + 0] * e_row[e_idx + 0])
                num = term_e * e_row[e_idx + 0] + term_b * b_row[b_idx + 0] + term_m * mr
                b_row[b_idx + 0] = clamp_u8(<uint32_t>(((<uint64_t>(num + half_denom) * rcp_mult) >> 48)))

                mg = div255_round(b_row[b_idx + 1] * e_row[e_idx + 1])
                num = term_e * e_row[e_idx + 1] + term_b * b_row[b_idx + 1] + term_m * mg
                b_row[b_idx + 1] = clamp_u8(<uint32_t>(((<uint64_t>(num + half_denom) * rcp_mult) >> 48)))

                mb = div255_round(b_row[b_idx + 2] * e_row[e_idx + 2])
                num = term_e * e_row[e_idx + 2] + term_b * b_row[b_idx + 2] + term_m * mb
                b_row[b_idx + 2] = clamp_u8(<uint32_t>(((<uint64_t>(num + half_denom) * rcp_mult) >> 48)))

                b_row[b_idx + 3] = <uint8_t>out_a

    else:
        # Caminho geral cobrindo Grayscale / Gray-Alpha / misturas heterogêneas
        for y in prange(h, schedule='static'):
            b_row = &base[y, 0, 0]
            e_row = &edit[y, 0, 0]
            for x in range(w):
                b_idx = x * b_ch
                e_idx = x * e_ch

                ae_raw = e_row[e_idx + e_ch - 1] if e_has_alpha else 255
                if ae_raw == 0:
                    continue
                ae = div255_round(ae_raw * op_u8) if op_u8 < 255 else ae_raw
                if ae == 0:
                    continue

                if e_colors == 3:
                    er = e_row[e_idx + 0]
                    eg = e_row[e_idx + 1]
                    eb = e_row[e_idx + 2]
                    if b_colors == 1:
                        er = rgb_to_gray_u8(<uint8_t>er, <uint8_t>eg, <uint8_t>eb)
                        eg = er
                        eb = er
                else:
                    er = e_row[e_idx + 0]
                    eg = er
                    eb = er

                inv_ae = 255 - ae
                if b_has_alpha:
                    ab = b_row[b_idx + b_ch - 1]
                    inv_ab = 255 - ab
                    out_a = div255_round(ae * 255 + ab * inv_ae)
                    if out_a == 0:
                        b_row[b_idx + b_ch - 1] = 0
                        continue

                    half_denom = (out_a * 255) >> 1
                    rcp_mult = RCP_DENOM_Q48[out_a]
                    term_e = inv_ab * ae
                    term_b = inv_ae * ab
                    term_m = ae * ab

                    if b_colors == 3:
                        mr = div255_round(b_row[b_idx + 0] * er)
                        num = term_e * er + term_b * b_row[b_idx + 0] + term_m * mr
                        b_row[b_idx + 0] = clamp_u8(<uint32_t>(((<uint64_t>(num + half_denom) * rcp_mult) >> 48)))

                        mg = div255_round(b_row[b_idx + 1] * eg)
                        num = term_e * eg + term_b * b_row[b_idx + 1] + term_m * mg
                        b_row[b_idx + 1] = clamp_u8(<uint32_t>(((<uint64_t>(num + half_denom) * rcp_mult) >> 48)))

                        mb = div255_round(b_row[b_idx + 2] * eb)
                        num = term_e * eb + term_b * b_row[b_idx + 2] + term_m * mb
                        b_row[b_idx + 2] = clamp_u8(<uint32_t>(((<uint64_t>(num + half_denom) * rcp_mult) >> 48)))
                    else:
                        mr = div255_round(b_row[b_idx + 0] * er)
                        num = term_e * er + term_b * b_row[b_idx + 0] + term_m * mr
                        b_row[b_idx + 0] = clamp_u8(<uint32_t>(((<uint64_t>(num + half_denom) * rcp_mult) >> 48)))

                    b_row[b_idx + b_ch - 1] = <uint8_t>out_a
                else:
                    if b_colors == 3:
                        mr = div255_round(b_row[b_idx + 0] * er)
                        b_row[b_idx + 0] = <uint8_t>div255_round(mr * ae + b_row[b_idx + 0] * inv_ae)

                        mg = div255_round(b_row[b_idx + 1] * eg)
                        b_row[b_idx + 1] = <uint8_t>div255_round(mg * ae + b_row[b_idx + 1] * inv_ae)

                        mb = div255_round(b_row[b_idx + 2] * eb)
                        b_row[b_idx + 2] = <uint8_t>div255_round(mb * ae + b_row[b_idx + 2] * inv_ae)
                    else:
                        mr = div255_round(b_row[b_idx + 0] * er)
                        b_row[b_idx + 0] = <uint8_t>div255_round(mr * ae + b_row[b_idx + 0] * inv_ae)


cdef void _blend_multiply_u16(
    uint16_t[:, :, :] base,
    uint16_t[:, :, :] edit,
    float opacity,
) noexcept nogil:
    cdef int h = min(base.shape[0], edit.shape[0])
    cdef int w = min(base.shape[1], edit.shape[1])
    cdef int b_ch = base.shape[2]
    cdef int e_ch = edit.shape[2]

    cdef bint b_has_alpha = (b_ch == 2 or b_ch == 4)
    cdef bint e_has_alpha = (e_ch == 2 or e_ch == 4)
    cdef int b_colors = 1 if (b_ch == 1 or b_ch == 2) else 3
    cdef int e_colors = 1 if (e_ch == 1 or e_ch == 2) else 3

    cdef int y, x, b_idx, e_idx
    cdef uint16_t* b_row
    cdef const uint16_t* e_row
    cdef float ae_raw, ae, inv_ae, ab, inv_ab, out_a, out_a_safe
    cdef float er, eg, eb, br, bg, bb, mr, mg, mb

    for y in prange(h, schedule='static'):
        b_row = &base[y, 0, 0]
        e_row = &edit[y, 0, 0]
        for x in range(w):
            b_idx = x * b_ch
            e_idx = x * e_ch

            ae_raw = <float>e_row[e_idx + e_ch - 1] if e_has_alpha else 65535.0
            if ae_raw <= 0.0:
                continue
            ae = (ae_raw / 65535.0) * opacity
            if ae <= 0.0:
                continue

            if e_colors == 3:
                er = <float>e_row[e_idx + 0]
                eg = <float>e_row[e_idx + 1]
                eb = <float>e_row[e_idx + 2]
                if b_colors == 1:
                    er = 0.299 * er + 0.587 * eg + 0.114 * eb
                    eg = er
                    eb = er
            else:
                er = <float>e_row[e_idx + 0]
                eg = er
                eb = er

            inv_ae = 1.0 - ae
            if b_has_alpha:
                ab = <float>b_row[b_idx + b_ch - 1] / 65535.0
                inv_ab = 1.0 - ab
                out_a = ae + ab * inv_ae
                if out_a <= 0.0:
                    b_row[b_idx + b_ch - 1] = 0
                    continue
                out_a_safe = out_a

                if b_colors == 3:
                    br = <float>b_row[b_idx + 0]
                    bg = <float>b_row[b_idx + 1]
                    bb = <float>b_row[b_idx + 2]
                    mr = (br * er) / 65535.0
                    mg = (bg * eg) / 65535.0
                    mb = (bb * eb) / 65535.0
                    b_row[b_idx + 0] = clamp_f_u16((inv_ae * ab * br + inv_ab * ae * er + ae * ab * mr) / out_a_safe)
                    b_row[b_idx + 1] = clamp_f_u16((inv_ae * ab * bg + inv_ab * ae * eg + ae * ab * mg) / out_a_safe)
                    b_row[b_idx + 2] = clamp_f_u16((inv_ae * ab * bb + inv_ab * ae * eb + ae * ab * mb) / out_a_safe)
                else:
                    br = <float>b_row[b_idx + 0]
                    mr = (br * er) / 65535.0
                    b_row[b_idx + 0] = clamp_f_u16((inv_ae * ab * br + inv_ab * ae * er + ae * ab * mr) / out_a_safe)

                b_row[b_idx + b_ch - 1] = clamp_f_u16(out_a * 65535.0)
            else:
                if b_colors == 3:
                    br = <float>b_row[b_idx + 0]
                    bg = <float>b_row[b_idx + 1]
                    bb = <float>b_row[b_idx + 2]
                    mr = (br * er) / 65535.0
                    mg = (bg * eg) / 65535.0
                    mb = (bb * eb) / 65535.0
                    b_row[b_idx + 0] = clamp_f_u16(inv_ae * br + ae * mr)
                    b_row[b_idx + 1] = clamp_f_u16(inv_ae * bg + ae * mg)
                    b_row[b_idx + 2] = clamp_f_u16(inv_ae * bb + ae * mb)
                else:
                    br = <float>b_row[b_idx + 0]
                    mr = (br * er) / 65535.0
                    b_row[b_idx + 0] = clamp_f_u16(inv_ae * br + ae * mr)


cdef void _blend_multiply_f32(
    float[:, :, :] base,
    float[:, :, :] edit,
    float opacity,
) noexcept nogil:
    cdef int h = min(base.shape[0], edit.shape[0])
    cdef int w = min(base.shape[1], edit.shape[1])
    cdef int b_ch = base.shape[2]
    cdef int e_ch = edit.shape[2]

    cdef bint b_has_alpha = (b_ch == 2 or b_ch == 4)
    cdef bint e_has_alpha = (e_ch == 2 or e_ch == 4)
    cdef int b_colors = 1 if (b_ch == 1 or b_ch == 2) else 3
    cdef int e_colors = 1 if (e_ch == 1 or e_ch == 2) else 3

    cdef int y, x, b_idx, e_idx
    cdef float* b_row
    cdef const float* e_row
    cdef float ae_raw, ae, inv_ae, ab, inv_ab, out_a, out_a_safe
    cdef float er, eg, eb, br, bg, bb, mr, mg, mb

    for y in prange(h, schedule='static'):
        b_row = &base[y, 0, 0]
        e_row = &edit[y, 0, 0]
        for x in range(w):
            b_idx = x * b_ch
            e_idx = x * e_ch

            ae_raw = e_row[e_idx + e_ch - 1] if e_has_alpha else 1.0
            ae = ae_raw * opacity
            if ae <= 0.0:
                continue

            if e_colors == 3:
                er = e_row[e_idx + 0]
                eg = e_row[e_idx + 1]
                eb = e_row[e_idx + 2]
                if b_colors == 1:
                    er = 0.299 * er + 0.587 * eg + 0.114 * eb
                    eg = er
                    eb = er
            else:
                er = e_row[e_idx + 0]
                eg = er
                eb = er

            inv_ae = 1.0 - ae
            if b_has_alpha:
                ab = b_row[b_idx + b_ch - 1]
                inv_ab = 1.0 - ab
                out_a = ae + ab * inv_ae
                if out_a <= 0.0:
                    b_row[b_idx + b_ch - 1] = 0.0
                    continue
                out_a_safe = out_a

                if b_colors == 3:
                    br = b_row[b_idx + 0]
                    bg = b_row[b_idx + 1]
                    bb = b_row[b_idx + 2]
                    mr = br * er
                    mg = bg * eg
                    mb = bb * eb
                    b_row[b_idx + 0] = (inv_ae * ab * br + inv_ab * ae * er + ae * ab * mr) / out_a_safe
                    b_row[b_idx + 1] = (inv_ae * ab * bg + inv_ab * ae * eg + ae * ab * mg) / out_a_safe
                    b_row[b_idx + 2] = (inv_ae * ab * bb + inv_ab * ae * eb + ae * ab * mb) / out_a_safe
                else:
                    br = b_row[b_idx + 0]
                    mr = br * er
                    b_row[b_idx + 0] = (inv_ae * ab * br + inv_ab * ae * er + ae * ab * mr) / out_a_safe

                b_row[b_idx + b_ch - 1] = out_a
            else:
                if b_colors == 3:
                    br = b_row[b_idx + 0]
                    bg = b_row[b_idx + 1]
                    bb = b_row[b_idx + 2]
                    mr = br * er
                    mg = bg * eg
                    mb = bb * eb
                    b_row[b_idx + 0] = inv_ae * br + ae * mr
                    b_row[b_idx + 1] = inv_ae * bg + ae * mg
                    b_row[b_idx + 2] = inv_ae * bb + ae * mb
                else:
                    br = b_row[b_idx + 0]
                    mr = br * er
                    b_row[b_idx + 0] = inv_ae * br + ae * mr


def blend_multiply(
    pixel_t[:, :, :] base,
    pixel_t[:, :, :] edit,
    float opacity = 1.0,
):
    """Implementação unificada em Cython para BlendMode.MULTIPLY com Fused Types e OpenMP."""
    if opacity <= 0.0:
        return
    if base.shape[0] <= 0 or base.shape[1] <= 0 or edit.shape[0] <= 0 or edit.shape[1] <= 0:
        return

    _validate_row_contiguous_3d(
        base.shape[1], base.shape[2], base.strides[1], base.strides[2], sizeof(pixel_t)
    )
    _validate_row_contiguous_3d(
        edit.shape[1], edit.shape[2], edit.strides[1], edit.strides[2], sizeof(pixel_t)
    )

    with nogil:
        if pixel_t is uint8_t:
            _blend_multiply_u8(base, edit, opacity)
        elif pixel_t is uint16_t:
            _blend_multiply_u16(base, edit, opacity)
        elif pixel_t is float:
            _blend_multiply_f32(base, edit, opacity)


# =========================================================================
# Modos de Mesclagem Separáveis W3C (Cython + OpenMP + Fused Types)
# =========================================================================

cdef enum:
    _SEP_SCREEN = 0
    _SEP_OVERLAY = 1
    _SEP_SOFT_LIGHT = 2
    _SEP_HARD_LIGHT = 3
    _SEP_DARKEN = 4
    _SEP_LIGHTEN = 5
    _SEP_COLOR_DODGE = 6
    _SEP_COLOR_BURN = 7
    _SEP_DIFFERENCE = 8
    _SEP_ADD = 9


cdef inline float _clamp01(float v) noexcept nogil:
    if v < <float>0.0:
        return <float>0.0
    if v > <float>1.0:
        return <float>1.0
    return v


cdef inline float _apply_sep_mode(int mode_id, float b, float s) noexcept nogil:
    cdef float d, denom, res
    if mode_id == _SEP_SCREEN:
        return <float>1.0 - (<float>1.0 - b) * (<float>1.0 - s)
    elif mode_id == _SEP_OVERLAY:
        if b <= <float>0.5:
            return <float>2.0 * b * s
        return <float>1.0 - <float>2.0 * (<float>1.0 - b) * (<float>1.0 - s)
    elif mode_id == _SEP_SOFT_LIGHT:
        if s <= <float>0.5:
            return b - (<float>1.0 - <float>2.0 * s) * b * (<float>1.0 - b)
        if b <= <float>0.25:
            d = ((<float>16.0 * b - <float>12.0) * b + <float>4.0) * b
        else:
            d = sqrtf(b)
        return b + (<float>2.0 * s - <float>1.0) * (d - b)
    elif mode_id == _SEP_HARD_LIGHT:
        if s <= <float>0.5:
            return <float>2.0 * b * s
        return <float>1.0 - <float>2.0 * (<float>1.0 - b) * (<float>1.0 - s)
    elif mode_id == _SEP_DARKEN:
        return b if b < s else s
    elif mode_id == _SEP_LIGHTEN:
        return b if b > s else s
    elif mode_id == _SEP_COLOR_DODGE:
        if b <= <float>0.0:
            return <float>0.0
        if s >= <float>1.0:
            return <float>1.0
        denom = <float>1.0 - s
        if denom < <float>1e-7:
            denom = <float>1e-7
        res = b / denom
        return <float>1.0 if res > <float>1.0 else res
    elif mode_id == _SEP_COLOR_BURN:
        if b >= <float>1.0:
            return <float>1.0
        if s <= <float>0.0:
            return <float>0.0
        denom = s if s > <float>1e-7 else <float>1e-7
        res = (<float>1.0 - b) / denom
        return <float>0.0 if res >= <float>1.0 else <float>1.0 - res
    elif mode_id == _SEP_DIFFERENCE:
        return fabsf(b - s)
    elif mode_id == _SEP_ADD:
        res = b + s
        return <float>1.0 if res > <float>1.0 else res
    return s


cdef void _blend_separable_u8(
    uint8_t[:, :, :] base,
    uint8_t[:, :, :] edit,
    int mode_id,
    float opacity,
) noexcept nogil:
    cdef int h = min(base.shape[0], edit.shape[0])
    cdef int w = min(base.shape[1], edit.shape[1])
    cdef int b_ch = base.shape[2]
    cdef int e_ch = edit.shape[2]

    cdef bint b_has_alpha = (b_ch == 2 or b_ch == 4)
    cdef bint e_has_alpha = (e_ch == 2 or e_ch == 4)
    cdef int b_colors = 1 if (b_ch == 1 or b_ch == 2) else 3
    cdef int e_colors = 1 if (e_ch == 1 or e_ch == 2) else 3

    cdef float inv_255 = <float>1.0 / <float>255.0
    cdef int y, x, b_idx, e_idx
    cdef uint8_t* b_row
    cdef const uint8_t* e_row
    cdef float ae_raw, ae, inv_ae, ab, inv_ab, out_a, inv_out_a
    cdef float w_b, w_e, w_m
    cdef float er, eg, eb, br, bg, bb, mr, mg, mb

    for y in prange(h, schedule='static'):
        b_row = &base[y, 0, 0]
        e_row = &edit[y, 0, 0]
        for x in range(w):
            b_idx = x * b_ch
            e_idx = x * e_ch

            if e_has_alpha:
                ae_raw = <float>e_row[e_idx + e_ch - 1]
                if ae_raw <= <float>0.0:
                    continue
                ae = (ae_raw * inv_255) * opacity
            else:
                ae = opacity
            if ae <= <float>0.0:
                continue

            if e_colors == 3:
                er = <float>e_row[e_idx + 0] * inv_255
                eg = <float>e_row[e_idx + 1] * inv_255
                eb = <float>e_row[e_idx + 2] * inv_255
                if b_colors == 1:
                    er = <float>0.299 * er + <float>0.587 * eg + <float>0.114 * eb
                    eg = er
                    eb = er
            else:
                er = <float>e_row[e_idx + 0] * inv_255
                eg = er
                eb = er

            inv_ae = <float>1.0 - ae
            if b_has_alpha:
                ab = <float>b_row[b_idx + b_ch - 1] * inv_255
                inv_ab = <float>1.0 - ab
                out_a = _clamp01(ae + ab * inv_ae)
                if out_a <= <float>1e-7:
                    b_row[b_idx + 0] = 0
                    if b_colors == 3:
                        b_row[b_idx + 1] = 0
                        b_row[b_idx + 2] = 0
                    b_row[b_idx + b_ch - 1] = 0
                    continue
                inv_out_a = <float>1.0 / out_a
                w_b = inv_ae * ab * inv_out_a
                w_e = inv_ab * ae * inv_out_a
                w_m = ae * ab * inv_out_a

                if b_colors == 3:
                    br = <float>b_row[b_idx + 0] * inv_255
                    bg = <float>b_row[b_idx + 1] * inv_255
                    bb = <float>b_row[b_idx + 2] * inv_255
                    mr = _clamp01(_apply_sep_mode(mode_id, br, er))
                    mg = _clamp01(_apply_sep_mode(mode_id, bg, eg))
                    mb = _clamp01(_apply_sep_mode(mode_id, bb, eb))
                    b_row[b_idx + 0] = clamp_f_u8((w_b * br + w_e * er + w_m * mr) * <float>255.0)
                    b_row[b_idx + 1] = clamp_f_u8((w_b * bg + w_e * eg + w_m * mg) * <float>255.0)
                    b_row[b_idx + 2] = clamp_f_u8((w_b * bb + w_e * eb + w_m * mb) * <float>255.0)
                else:
                    br = <float>b_row[b_idx + 0] * inv_255
                    mr = _clamp01(_apply_sep_mode(mode_id, br, er))
                    b_row[b_idx + 0] = clamp_f_u8((w_b * br + w_e * er + w_m * mr) * <float>255.0)

                b_row[b_idx + b_ch - 1] = clamp_f_u8(out_a * <float>255.0)
            else:
                if b_colors == 3:
                    br = <float>b_row[b_idx + 0] * inv_255
                    bg = <float>b_row[b_idx + 1] * inv_255
                    bb = <float>b_row[b_idx + 2] * inv_255
                    mr = _clamp01(_apply_sep_mode(mode_id, br, er))
                    mg = _clamp01(_apply_sep_mode(mode_id, bg, eg))
                    mb = _clamp01(_apply_sep_mode(mode_id, bb, eb))
                    b_row[b_idx + 0] = clamp_f_u8((inv_ae * br + ae * mr) * <float>255.0)
                    b_row[b_idx + 1] = clamp_f_u8((inv_ae * bg + ae * mg) * <float>255.0)
                    b_row[b_idx + 2] = clamp_f_u8((inv_ae * bb + ae * mb) * <float>255.0)
                else:
                    br = <float>b_row[b_idx + 0] * inv_255
                    mr = _clamp01(_apply_sep_mode(mode_id, br, er))
                    b_row[b_idx + 0] = clamp_f_u8((inv_ae * br + ae * mr) * <float>255.0)


cdef void _blend_separable_u16(
    uint16_t[:, :, :] base,
    uint16_t[:, :, :] edit,
    int mode_id,
    float opacity,
) noexcept nogil:
    cdef int h = min(base.shape[0], edit.shape[0])
    cdef int w = min(base.shape[1], edit.shape[1])
    cdef int b_ch = base.shape[2]
    cdef int e_ch = edit.shape[2]

    cdef bint b_has_alpha = (b_ch == 2 or b_ch == 4)
    cdef bint e_has_alpha = (e_ch == 2 or e_ch == 4)
    cdef int b_colors = 1 if (b_ch == 1 or b_ch == 2) else 3
    cdef int e_colors = 1 if (e_ch == 1 or e_ch == 2) else 3

    cdef float inv_65535 = <float>1.0 / <float>65535.0
    cdef int y, x, b_idx, e_idx
    cdef uint16_t* b_row
    cdef const uint16_t* e_row
    cdef float ae_raw, ae, inv_ae, ab, inv_ab, out_a, inv_out_a
    cdef float w_b, w_e, w_m
    cdef float er, eg, eb, br, bg, bb, mr, mg, mb

    for y in prange(h, schedule='static'):
        b_row = &base[y, 0, 0]
        e_row = &edit[y, 0, 0]
        for x in range(w):
            b_idx = x * b_ch
            e_idx = x * e_ch

            if e_has_alpha:
                ae_raw = <float>e_row[e_idx + e_ch - 1]
                if ae_raw <= <float>0.0:
                    continue
                ae = (ae_raw * inv_65535) * opacity
            else:
                ae = opacity
            if ae <= <float>0.0:
                continue

            if e_colors == 3:
                er = <float>e_row[e_idx + 0] * inv_65535
                eg = <float>e_row[e_idx + 1] * inv_65535
                eb = <float>e_row[e_idx + 2] * inv_65535
                if b_colors == 1:
                    er = <float>0.299 * er + <float>0.587 * eg + <float>0.114 * eb
                    eg = er
                    eb = er
            else:
                er = <float>e_row[e_idx + 0] * inv_65535
                eg = er
                eb = er

            inv_ae = <float>1.0 - ae
            if b_has_alpha:
                ab = <float>b_row[b_idx + b_ch - 1] * inv_65535
                inv_ab = <float>1.0 - ab
                out_a = _clamp01(ae + ab * inv_ae)
                if out_a <= <float>1e-7:
                    b_row[b_idx + 0] = 0
                    if b_colors == 3:
                        b_row[b_idx + 1] = 0
                        b_row[b_idx + 2] = 0
                    b_row[b_idx + b_ch - 1] = 0
                    continue
                inv_out_a = <float>1.0 / out_a
                w_b = inv_ae * ab * inv_out_a
                w_e = inv_ab * ae * inv_out_a
                w_m = ae * ab * inv_out_a

                if b_colors == 3:
                    br = <float>b_row[b_idx + 0] * inv_65535
                    bg = <float>b_row[b_idx + 1] * inv_65535
                    bb = <float>b_row[b_idx + 2] * inv_65535
                    mr = _clamp01(_apply_sep_mode(mode_id, br, er))
                    mg = _clamp01(_apply_sep_mode(mode_id, bg, eg))
                    mb = _clamp01(_apply_sep_mode(mode_id, bb, eb))
                    b_row[b_idx + 0] = clamp_f_u16((w_b * br + w_e * er + w_m * mr) * <float>65535.0)
                    b_row[b_idx + 1] = clamp_f_u16((w_b * bg + w_e * eg + w_m * mg) * <float>65535.0)
                    b_row[b_idx + 2] = clamp_f_u16((w_b * bb + w_e * eb + w_m * mb) * <float>65535.0)
                else:
                    br = <float>b_row[b_idx + 0] * inv_65535
                    mr = _clamp01(_apply_sep_mode(mode_id, br, er))
                    b_row[b_idx + 0] = clamp_f_u16((w_b * br + w_e * er + w_m * mr) * <float>65535.0)

                b_row[b_idx + b_ch - 1] = clamp_f_u16(out_a * <float>65535.0)
            else:
                if b_colors == 3:
                    br = <float>b_row[b_idx + 0] * inv_65535
                    bg = <float>b_row[b_idx + 1] * inv_65535
                    bb = <float>b_row[b_idx + 2] * inv_65535
                    mr = _clamp01(_apply_sep_mode(mode_id, br, er))
                    mg = _clamp01(_apply_sep_mode(mode_id, bg, eg))
                    mb = _clamp01(_apply_sep_mode(mode_id, bb, eb))
                    b_row[b_idx + 0] = clamp_f_u16((inv_ae * br + ae * mr) * <float>65535.0)
                    b_row[b_idx + 1] = clamp_f_u16((inv_ae * bg + ae * mg) * <float>65535.0)
                    b_row[b_idx + 2] = clamp_f_u16((inv_ae * bb + ae * mb) * <float>65535.0)
                else:
                    br = <float>b_row[b_idx + 0] * inv_65535
                    mr = _clamp01(_apply_sep_mode(mode_id, br, er))
                    b_row[b_idx + 0] = clamp_f_u16((inv_ae * br + ae * mr) * <float>65535.0)


cdef void _blend_separable_f32(
    float[:, :, :] base,
    float[:, :, :] edit,
    int mode_id,
    float opacity,
) noexcept nogil:
    cdef int h = min(base.shape[0], edit.shape[0])
    cdef int w = min(base.shape[1], edit.shape[1])
    cdef int b_ch = base.shape[2]
    cdef int e_ch = edit.shape[2]

    cdef bint b_has_alpha = (b_ch == 2 or b_ch == 4)
    cdef bint e_has_alpha = (e_ch == 2 or e_ch == 4)
    cdef int b_colors = 1 if (b_ch == 1 or b_ch == 2) else 3
    cdef int e_colors = 1 if (e_ch == 1 or e_ch == 2) else 3

    cdef int y, x, b_idx, e_idx
    cdef float* b_row
    cdef const float* e_row
    cdef float ae_raw, ae, inv_ae, ab, inv_ab, out_a, inv_out_a
    cdef float w_b, w_e, w_m
    cdef float er, eg, eb, br, bg, bb, mr, mg, mb

    for y in prange(h, schedule='static'):
        b_row = &base[y, 0, 0]
        e_row = &edit[y, 0, 0]
        for x in range(w):
            b_idx = x * b_ch
            e_idx = x * e_ch

            if e_has_alpha:
                ae_raw = e_row[e_idx + e_ch - 1]
                if ae_raw <= <float>0.0:
                    continue
                ae = _clamp01(ae_raw) * opacity
            else:
                ae = opacity
            if ae <= <float>0.0:
                continue

            if e_colors == 3:
                er = _clamp01(e_row[e_idx + 0])
                eg = _clamp01(e_row[e_idx + 1])
                eb = _clamp01(e_row[e_idx + 2])
                if b_colors == 1:
                    er = <float>0.299 * er + <float>0.587 * eg + <float>0.114 * eb
                    eg = er
                    eb = er
            else:
                er = _clamp01(e_row[e_idx + 0])
                eg = er
                eb = er

            inv_ae = <float>1.0 - ae
            if b_has_alpha:
                ab = _clamp01(b_row[b_idx + b_ch - 1])
                inv_ab = <float>1.0 - ab
                out_a = _clamp01(ae + ab * inv_ae)
                if out_a <= <float>1e-7:
                    b_row[b_idx + 0] = <float>0.0
                    if b_colors == 3:
                        b_row[b_idx + 1] = <float>0.0
                        b_row[b_idx + 2] = <float>0.0
                    b_row[b_idx + b_ch - 1] = <float>0.0
                    continue
                inv_out_a = <float>1.0 / out_a
                w_b = inv_ae * ab * inv_out_a
                w_e = inv_ab * ae * inv_out_a
                w_m = ae * ab * inv_out_a

                if b_colors == 3:
                    br = _clamp01(b_row[b_idx + 0])
                    bg = _clamp01(b_row[b_idx + 1])
                    bb = _clamp01(b_row[b_idx + 2])
                    mr = _clamp01(_apply_sep_mode(mode_id, br, er))
                    mg = _clamp01(_apply_sep_mode(mode_id, bg, eg))
                    mb = _clamp01(_apply_sep_mode(mode_id, bb, eb))
                    b_row[b_idx + 0] = _clamp01(w_b * br + w_e * er + w_m * mr)
                    b_row[b_idx + 1] = _clamp01(w_b * bg + w_e * eg + w_m * mg)
                    b_row[b_idx + 2] = _clamp01(w_b * bb + w_e * eb + w_m * mb)
                else:
                    br = _clamp01(b_row[b_idx + 0])
                    mr = _clamp01(_apply_sep_mode(mode_id, br, er))
                    b_row[b_idx + 0] = _clamp01(w_b * br + w_e * er + w_m * mr)

                b_row[b_idx + b_ch - 1] = out_a
            else:
                if b_colors == 3:
                    br = _clamp01(b_row[b_idx + 0])
                    bg = _clamp01(b_row[b_idx + 1])
                    bb = _clamp01(b_row[b_idx + 2])
                    mr = _clamp01(_apply_sep_mode(mode_id, br, er))
                    mg = _clamp01(_apply_sep_mode(mode_id, bg, eg))
                    mb = _clamp01(_apply_sep_mode(mode_id, bb, eb))
                    b_row[b_idx + 0] = _clamp01(inv_ae * br + ae * mr)
                    b_row[b_idx + 1] = _clamp01(inv_ae * bg + ae * mg)
                    b_row[b_idx + 2] = _clamp01(inv_ae * bb + ae * mb)
                else:
                    br = _clamp01(b_row[b_idx + 0])
                    mr = _clamp01(_apply_sep_mode(mode_id, br, er))
                    b_row[b_idx + 0] = _clamp01(inv_ae * br + ae * mr)


def blend_separable(
    pixel_t[:, :, :] base,
    pixel_t[:, :, :] edit,
    int mode_id,
    float opacity = 1.0,
):
    """Implementação unificada em Cython para modos separáveis W3C com Fused Types e OpenMP."""
    if mode_id < 0 or mode_id > 9:
        raise ValueError(f"mode_id inválido para blend_separable: {mode_id} (esperado 0..9).")
    if opacity <= 0.0:
        return
    if base.shape[0] <= 0 or base.shape[1] <= 0 or edit.shape[0] <= 0 or edit.shape[1] <= 0:
        return

    _validate_row_contiguous_3d(
        base.shape[1], base.shape[2], base.strides[1], base.strides[2], sizeof(pixel_t)
    )
    _validate_row_contiguous_3d(
        edit.shape[1], edit.shape[2], edit.strides[1], edit.strides[2], sizeof(pixel_t)
    )

    with nogil:
        if pixel_t is uint8_t:
            _blend_separable_u8(base, edit, mode_id, opacity)
        elif pixel_t is uint16_t:
            _blend_separable_u16(base, edit, mode_id, opacity)
        elif pixel_t is float:
            _blend_separable_f32(base, edit, mode_id, opacity)


cdef void _blend_normal_prgba_u8(
    uint8_t[:, :, :] base,
    uint8_t[:, :, :] edit,
    float opacity,
) noexcept nogil:
    cdef int h = min(base.shape[0], edit.shape[0])
    cdef int w = min(base.shape[1], edit.shape[1])
    if h <= 0 or w <= 0:
        return
    cdef uint32_t op_u8 = <uint32_t>roundf(opacity * 255.0) if opacity < 1.0 else 255
    if op_u8 > 255:
        op_u8 = 255
    if op_u8 == 0:
        return

    cdef int y, x, idx
    cdef uint8_t* b_row
    cdef const uint8_t* e_row
    cdef uint32_t ae_raw, ae, inv_ae

    if op_u8 >= 255:
        # Fast-Path: Opacidade total (1.0) - Apenas 1 multiplicação/shift por canal
        for y in prange(h, schedule='static'):
            b_row = &base[y, 0, 0]
            e_row = &edit[y, 0, 0]
            for x in range(w):
                idx = x << 2
                ae = e_row[idx + 3]
                if ae == 0:
                    continue

                if ae == 255:
                    (<uint32_t*>&b_row[idx])[0] = (<const uint32_t*>&e_row[idx])[0]
                    continue

                inv_ae = 255 - ae
                b_row[idx + 0] = clamp_u8(e_row[idx + 0] + div255_round(b_row[idx + 0] * inv_ae))
                b_row[idx + 1] = clamp_u8(e_row[idx + 1] + div255_round(b_row[idx + 1] * inv_ae))
                b_row[idx + 2] = clamp_u8(e_row[idx + 2] + div255_round(b_row[idx + 2] * inv_ae))
                b_row[idx + 3] = clamp_u8(ae + div255_round(b_row[idx + 3] * inv_ae))
    else:
        # Opacidade fracionária (< 1.0)
        for y in prange(h, schedule='static'):
            b_row = &base[y, 0, 0]
            e_row = &edit[y, 0, 0]
            for x in range(w):
                idx = x << 2
                ae_raw = e_row[idx + 3]
                if ae_raw == 0:
                    continue

                ae = div255_round(ae_raw * op_u8)
                if ae == 0:
                    continue

                inv_ae = 255 - ae
                b_row[idx + 0] = clamp_u8(div255_round(e_row[idx + 0] * op_u8) + div255_round(b_row[idx + 0] * inv_ae))
                b_row[idx + 1] = clamp_u8(div255_round(e_row[idx + 1] * op_u8) + div255_round(b_row[idx + 1] * inv_ae))
                b_row[idx + 2] = clamp_u8(div255_round(e_row[idx + 2] * op_u8) + div255_round(b_row[idx + 2] * inv_ae))
                b_row[idx + 3] = clamp_u8(ae + div255_round(b_row[idx + 3] * inv_ae))


cdef void _blend_prgba_over_opaque_u8(
    uint8_t[:, :, :] base,
    uint8_t[:, :, :] edit,
    float opacity,
) noexcept nogil:
    cdef int h = min(base.shape[0], edit.shape[0])
    cdef int w = min(base.shape[1], edit.shape[1])
    if h <= 0 or w <= 0:
        return
    cdef int b_ch = base.shape[2]
    cdef uint32_t op_u8 = <uint32_t>roundf(opacity * 255.0) if opacity < 1.0 else 255
    if op_u8 > 255:
        op_u8 = 255
    if op_u8 == 0:
        return

    cdef int y, x, idx, b_idx, e_idx
    cdef uint8_t* b_row
    cdef const uint8_t* e_row
    cdef uint32_t ae_raw, ae, inv_ae

    if b_ch == 4:
        if op_u8 >= 255:
            for y in prange(h, schedule='static'):
                b_row = &base[y, 0, 0]
                e_row = &edit[y, 0, 0]
                for x in range(w):
                    idx = x << 2
                    ae = e_row[idx + 3]
                    if ae == 0:
                        continue

                    if ae == 255:
                        b_row[idx + 0] = e_row[idx + 0]
                        b_row[idx + 1] = e_row[idx + 1]
                        b_row[idx + 2] = e_row[idx + 2]
                        b_row[idx + 3] = 255
                        continue

                    inv_ae = 255 - ae
                    b_row[idx + 0] = clamp_u8(e_row[idx + 0] + div255_round(b_row[idx + 0] * inv_ae))
                    b_row[idx + 1] = clamp_u8(e_row[idx + 1] + div255_round(b_row[idx + 1] * inv_ae))
                    b_row[idx + 2] = clamp_u8(e_row[idx + 2] + div255_round(b_row[idx + 2] * inv_ae))
                    b_row[idx + 3] = 255
        else:
            for y in prange(h, schedule='static'):
                b_row = &base[y, 0, 0]
                e_row = &edit[y, 0, 0]
                for x in range(w):
                    idx = x << 2
                    ae_raw = e_row[idx + 3]
                    if ae_raw == 0:
                        continue

                    ae = div255_round(ae_raw * op_u8)
                    if ae == 0:
                        continue

                    inv_ae = 255 - ae
                    b_row[idx + 0] = clamp_u8(div255_round(e_row[idx + 0] * op_u8) + div255_round(b_row[idx + 0] * inv_ae))
                    b_row[idx + 1] = clamp_u8(div255_round(e_row[idx + 1] * op_u8) + div255_round(b_row[idx + 1] * inv_ae))
                    b_row[idx + 2] = clamp_u8(div255_round(e_row[idx + 2] * op_u8) + div255_round(b_row[idx + 2] * inv_ae))
                    b_row[idx + 3] = 255
    elif b_ch == 3:
        if op_u8 >= 255:
            for y in prange(h, schedule='static'):
                b_row = &base[y, 0, 0]
                e_row = &edit[y, 0, 0]
                for x in range(w):
                    b_idx = x * 3
                    e_idx = x << 2
                    ae = e_row[e_idx + 3]
                    if ae == 0:
                        continue

                    if ae == 255:
                        b_row[b_idx + 0] = e_row[e_idx + 0]
                        b_row[b_idx + 1] = e_row[e_idx + 1]
                        b_row[b_idx + 2] = e_row[e_idx + 2]
                        continue

                    inv_ae = 255 - ae
                    b_row[b_idx + 0] = clamp_u8(e_row[e_idx + 0] + div255_round(b_row[b_idx + 0] * inv_ae))
                    b_row[b_idx + 1] = clamp_u8(e_row[e_idx + 1] + div255_round(b_row[b_idx + 1] * inv_ae))
                    b_row[b_idx + 2] = clamp_u8(e_row[e_idx + 2] + div255_round(b_row[b_idx + 2] * inv_ae))
        else:
            for y in prange(h, schedule='static'):
                b_row = &base[y, 0, 0]
                e_row = &edit[y, 0, 0]
                for x in range(w):
                    b_idx = x * 3
                    e_idx = x << 2
                    ae_raw = e_row[e_idx + 3]
                    if ae_raw == 0:
                        continue

                    ae = div255_round(ae_raw * op_u8)
                    if ae == 0:
                        continue

                    inv_ae = 255 - ae
                    b_row[b_idx + 0] = clamp_u8(div255_round(e_row[e_idx + 0] * op_u8) + div255_round(b_row[b_idx + 0] * inv_ae))
                    b_row[b_idx + 1] = clamp_u8(div255_round(e_row[e_idx + 1] * op_u8) + div255_round(b_row[b_idx + 1] * inv_ae))
                    b_row[b_idx + 2] = clamp_u8(div255_round(e_row[e_idx + 2] * op_u8) + div255_round(b_row[b_idx + 2] * inv_ae))


def blend_normal_prgba(
    uint8_t[:, :, :] base,
    uint8_t[:, :, :] edit,
    float opacity = 1.0,
):
    """Kernel Cython ultra-rápido para mesclagem de PRGBA sobre PRGBA."""
    if opacity <= 0.0:
        return
    if base.shape[0] <= 0 or base.shape[1] <= 0 or edit.shape[0] <= 0 or edit.shape[1] <= 0:
        return
    if base.shape[2] != 4 or edit.shape[2] != 4:
        raise ValueError("blend_normal_prgba requer buffers de 4 canais (PRGBA).")
    _validate_row_contiguous_3d(
        base.shape[1], base.shape[2], base.strides[1], base.strides[2], 1
    )
    _validate_row_contiguous_3d(
        edit.shape[1], edit.shape[2], edit.strides[1], edit.strides[2], 1
    )
    with nogil:
        _blend_normal_prgba_u8(base, edit, opacity)


def blend_prgba_over_opaque(
    uint8_t[:, :, :] base,
    uint8_t[:, :, :] edit,
    float opacity = 1.0,
):
    """Kernel Cython ultra-rápido para mesclagem de PRGBA sobre fundos opacos (RGB/RGBX)."""
    if opacity <= 0.0:
        return
    if base.shape[0] <= 0 or base.shape[1] <= 0 or edit.shape[0] <= 0 or edit.shape[1] <= 0:
        return
    if base.shape[2] not in (3, 4) or edit.shape[2] != 4:
        raise ValueError("blend_prgba_over_opaque requer base RGB/RGBX e edit PRGBA.")
    _validate_row_contiguous_3d(
        base.shape[1], base.shape[2], base.strides[1], base.strides[2], 1
    )
    _validate_row_contiguous_3d(
        edit.shape[1], edit.shape[2], edit.strides[1], edit.strides[2], 1
    )
    with nogil:
        _blend_prgba_over_opaque_u8(base, edit, opacity)


# =========================================================================
# 2. BLEND NORMAL LINEAR (Fisicamente Correto em Luz Linear)
# =========================================================================

cdef void _blend_normal_linear_u8(
    uint8_t[:, :, :] base,
    uint8_t[:, :, :] edit,
    float opacity,
) noexcept nogil:
    cdef int h = min(base.shape[0], edit.shape[0])
    cdef int w = min(base.shape[1], edit.shape[1])
    cdef int b_ch = base.shape[2]
    cdef int e_ch = edit.shape[2]

    cdef bint b_has_alpha = (b_ch == 2 or b_ch == 4)
    cdef bint e_has_alpha = (e_ch == 2 or e_ch == 4)
    cdef int b_colors = 1 if (b_ch == 1 or b_ch == 2) else 3
    cdef int e_colors = 1 if (e_ch == 1 or e_ch == 2) else 3

    cdef float inv_gamma = 1.0 / 2.2
    cdef int y, x, b_idx, e_idx
    cdef uint8_t* b_row
    cdef const uint8_t* e_row
    cdef uint8_t ae_raw, ab_raw
    cdef float ae, ab, inv_ae, out_a, out_a_safe
    cdef float er_lin, eg_lin, eb_lin, br_lin, bg_lin, bb_lin
    cdef float out_r_lin, out_g_lin, out_b_lin

    for y in prange(h, schedule='static'):
        b_row = &base[y, 0, 0]
        e_row = &edit[y, 0, 0]
        for x in range(w):
            b_idx = x * b_ch
            e_idx = x * e_ch

            ae_raw = e_row[e_idx + e_ch - 1] if e_has_alpha else 255
            if ae_raw == 0:
                continue

            ae = (<float>ae_raw / 255.0) * opacity
            if ae <= 0.0:
                continue

            if e_colors == 3:
                if b_colors == 1:
                    er_lin = SRGB_TO_LIN[rgb_to_gray_u8(e_row[e_idx + 0], e_row[e_idx + 1], e_row[e_idx + 2])]
                    eg_lin = er_lin
                    eb_lin = er_lin
                else:
                    er_lin = SRGB_TO_LIN[e_row[e_idx + 0]]
                    eg_lin = SRGB_TO_LIN[e_row[e_idx + 1]]
                    eb_lin = SRGB_TO_LIN[e_row[e_idx + 2]]
            else:
                er_lin = SRGB_TO_LIN[e_row[e_idx + 0]]
                eg_lin = er_lin
                eb_lin = er_lin

            inv_ae = 1.0 - ae

            if b_has_alpha:
                ab_raw = b_row[b_idx + b_ch - 1]
                ab = <float>ab_raw / 255.0
                out_a = ae + ab * inv_ae
                out_a_safe = out_a if out_a > 0.0 else 1.0

                if b_colors == 3:
                    br_lin = SRGB_TO_LIN[b_row[b_idx + 0]]
                    bg_lin = SRGB_TO_LIN[b_row[b_idx + 1]]
                    bb_lin = SRGB_TO_LIN[b_row[b_idx + 2]]

                    out_r_lin = (er_lin * ae + br_lin * ab * inv_ae) / out_a_safe
                    out_g_lin = (eg_lin * ae + bg_lin * ab * inv_ae) / out_a_safe
                    out_b_lin = (eb_lin * ae + bb_lin * ab * inv_ae) / out_a_safe

                    b_row[b_idx + 0] = lin_to_srgb_u8(out_r_lin)
                    b_row[b_idx + 1] = lin_to_srgb_u8(out_g_lin)
                    b_row[b_idx + 2] = lin_to_srgb_u8(out_b_lin)
                else:
                    br_lin = SRGB_TO_LIN[b_row[b_idx + 0]]
                    out_r_lin = (er_lin * ae + br_lin * ab * inv_ae) / out_a_safe
                    b_row[b_idx + 0] = lin_to_srgb_u8(out_r_lin)

                b_row[b_idx + b_ch - 1] = clamp_f_u8(out_a * 255.0)

            else:
                if b_colors == 3:
                    br_lin = SRGB_TO_LIN[b_row[b_idx + 0]]
                    bg_lin = SRGB_TO_LIN[b_row[b_idx + 1]]
                    bb_lin = SRGB_TO_LIN[b_row[b_idx + 2]]

                    out_r_lin = er_lin * ae + br_lin * inv_ae
                    out_g_lin = eg_lin * ae + bg_lin * inv_ae
                    out_b_lin = eb_lin * ae + bb_lin * inv_ae

                    b_row[b_idx + 0] = lin_to_srgb_u8(out_r_lin)
                    b_row[b_idx + 1] = lin_to_srgb_u8(out_g_lin)
                    b_row[b_idx + 2] = lin_to_srgb_u8(out_b_lin)
                else:
                    br_lin = SRGB_TO_LIN[b_row[b_idx + 0]]
                    out_r_lin = er_lin * ae + br_lin * inv_ae
                    b_row[b_idx + 0] = lin_to_srgb_u8(out_r_lin)


def blend_normal_linear(
    uint8_t[:, :, :] base,
    uint8_t[:, :, :] edit,
    float opacity = 1.0,
):
    """Implementação em Cython de blend normal linear com LUT sRGB -> Linear e OpenMP."""
    if opacity <= 0.0:
        return
    if base.shape[0] <= 0 or base.shape[1] <= 0 or edit.shape[0] <= 0 or edit.shape[1] <= 0:
        return
    _validate_row_contiguous_3d(
        base.shape[1], base.shape[2], base.strides[1], base.strides[2], 1
    )
    _validate_row_contiguous_3d(
        edit.shape[1], edit.shape[2], edit.strides[1], edit.strides[2], 1
    )
    with nogil:
        _blend_normal_linear_u8(base, edit, opacity)


# =========================================================================
# 3. HARD MASKING (Máscara Binária / Fast-Path)
# =========================================================================

def hard_masking(
    uint8_t[:, :, :] base,
    uint8_t[:, :, :] overlay,
    float opacity = 1.0,
    uint8_t threshold = 128,
):
    """Implementação em Cython de hard masking com corte binário, cópia direta e OpenMP."""
    if opacity <= 0.0:
        return

    cdef int h = min(base.shape[0], overlay.shape[0])
    cdef int w = min(base.shape[1], overlay.shape[1])
    if h <= 0 or w <= 0:
        return

    _validate_row_contiguous_3d(
        base.shape[1], base.shape[2], base.strides[1], base.strides[2], 1
    )
    _validate_row_contiguous_3d(
        overlay.shape[1], overlay.shape[2], overlay.strides[1], overlay.strides[2], 1
    )

    cdef int b_ch = base.shape[2]
    cdef int o_ch = overlay.shape[2]

    cdef bint b_has_alpha = (b_ch == 2 or b_ch == 4)
    cdef bint o_has_alpha = (o_ch == 2 or o_ch == 4)
    cdef int color_channels = 1 if (o_ch == 1 or o_ch == 2) else 3

    cdef uint32_t op_u8_raw = <uint32_t>roundf(opacity * 255.0) if opacity < 1.0 else 255
    if op_u8_raw > 255:
        op_u8_raw = 255
    cdef uint8_t alpha_out = <uint8_t>op_u8_raw

    cdef int y, x, c, b_idx, o_idx
    cdef uint8_t* b_row
    cdef const uint8_t* o_row
    cdef uint8_t o_alpha

    with nogil:
        # Fast-Path 1: RGBA -> RGBA
        if b_ch == 4 and o_ch == 4:
            if alpha_out == 255:
                for y in prange(h, schedule='static'):
                    b_row = &base[y, 0, 0]
                    o_row = &overlay[y, 0, 0]
                    for x in range(w):
                        b_idx = x << 2
                        o_idx = x << 2
                        if o_row[o_idx + 3] >= threshold:
                            (<uint32_t*>&b_row[b_idx])[0] = ((<const uint32_t*>&o_row[o_idx])[0] & <uint32_t>0x00FFFFFF) | <uint32_t>0xFF000000
            else:
                for y in prange(h, schedule='static'):
                    b_row = &base[y, 0, 0]
                    o_row = &overlay[y, 0, 0]
                    for x in range(w):
                        b_idx = x << 2
                        o_idx = x << 2
                        if o_row[o_idx + 3] >= threshold:
                            b_row[b_idx + 0] = o_row[o_idx + 0]
                            b_row[b_idx + 1] = o_row[o_idx + 1]
                            b_row[b_idx + 2] = o_row[o_idx + 2]
                            b_row[b_idx + 3] = alpha_out

        # Fast-Path 2: RGB -> RGB (cópia direta sem mistura)
        elif b_ch == 3 and o_ch == 3:
            for y in prange(h, schedule='static'):
                memcpy(&base[y, 0, 0], &overlay[y, 0, 0], w * 3)

        # Fast-Path 3: RGB -> RGBA
        elif b_ch == 4 and o_ch == 3:
            for y in prange(h, schedule='static'):
                b_row = &base[y, 0, 0]
                o_row = &overlay[y, 0, 0]
                for x in range(w):
                    b_idx = x << 2
                    o_idx = x * 3
                    b_row[b_idx + 0] = o_row[o_idx + 0]
                    b_row[b_idx + 1] = o_row[o_idx + 1]
                    b_row[b_idx + 2] = o_row[o_idx + 2]
                    b_row[b_idx + 3] = alpha_out

        # Fast-Path 4: RGBA -> RGB (cópia direta onde alpha >= threshold)
        elif b_ch == 3 and o_ch == 4:
            for y in prange(h, schedule='static'):
                b_row = &base[y, 0, 0]
                o_row = &overlay[y, 0, 0]
                for x in range(w):
                    b_idx = x * 3
                    o_idx = x << 2
                    if o_row[o_idx + 3] >= threshold:
                        b_row[b_idx + 0] = o_row[o_idx + 0]
                        b_row[b_idx + 1] = o_row[o_idx + 1]
                        b_row[b_idx + 2] = o_row[o_idx + 2]

        else:
            # Caminho geral cobrindo Grayscale e Gray-Alpha
            for y in prange(h, schedule='static'):
                b_row = &base[y, 0, 0]
                o_row = &overlay[y, 0, 0]

                if not o_has_alpha and not b_has_alpha and b_ch == o_ch:
                    memcpy(b_row, o_row, w * b_ch)
                elif o_has_alpha:
                    for x in range(w):
                        b_idx = x * b_ch
                        o_idx = x * o_ch
                        o_alpha = o_row[o_idx + o_ch - 1]
                        if o_alpha >= threshold:
                            for c in range(color_channels):
                                b_row[b_idx + c] = o_row[o_idx + c]
                            if b_has_alpha:
                                b_row[b_idx + b_ch - 1] = alpha_out
                else:
                    for x in range(w):
                        b_idx = x * b_ch
                        o_idx = x * o_ch
                        for c in range(color_channels):
                            b_row[b_idx + c] = o_row[o_idx + c]
                        if b_has_alpha:
                            b_row[b_idx + b_ch - 1] = alpha_out


# =========================================================================
# 3.1 SOLID FILL (Preenchimento de Costuras / Stitching Sem Franjas)
# =========================================================================

cdef void _solid_fill_u8(
    uint8_t[:, :, :] base,
    uint8_t[:, :, :] overlay,
    float opacity,
    uint8_t threshold,
) noexcept nogil:
    cdef int h = min(base.shape[0], overlay.shape[0])
    cdef int w = min(base.shape[1], overlay.shape[1])
    cdef int b_ch = base.shape[2]
    cdef int o_ch = overlay.shape[2]

    cdef bint b_has_alpha = (b_ch == 2 or b_ch == 4)
    cdef bint o_has_alpha = (o_ch == 2 or o_ch == 4)
    cdef int color_channels = 1 if (o_ch == 1 or o_ch == 2) else 3

    cdef int y, x, c, b_idx, o_idx
    cdef uint8_t* b_row
    cdef const uint8_t* o_row
    cdef uint8_t o_alpha, b_alpha
    cdef uint32_t o_pix, b_pix

    # Fast-Path 1: RGBA -> RGBA (Otimizado com Carga/Descarga de Palavra de 32-bit e OpenMP)
    if b_ch == 4 and o_ch == 4:
        for y in prange(h, schedule='static'):
            b_row = &base[y, 0, 0]
            o_row = &overlay[y, 0, 0]
            for x in range(w):
                b_idx = x << 2
                o_idx = x << 2
                b_pix = (<const uint32_t*>&b_row[b_idx])[0]
                o_pix = (<const uint32_t*>&o_row[o_idx])[0]
                if (b_pix >> 24) < 250 and (o_pix >> 24) >= threshold:
                    (<uint32_t*>&b_row[b_idx])[0] = (o_pix & <uint32_t>0x00FFFFFF) | <uint32_t>0xFF000000

    # Fast-Path 2: RGB -> RGBA (Overlay RGB opaco sobre Base RGBA)
    elif b_ch == 4 and o_ch == 3:
        for y in prange(h, schedule='static'):
            b_row = &base[y, 0, 0]
            o_row = &overlay[y, 0, 0]
            for x in range(w):
                b_idx = x << 2
                o_idx = x * 3
                b_pix = (<const uint32_t*>&b_row[b_idx])[0]
                if (b_pix >> 24) < 250:
                    b_row[b_idx + 0] = o_row[o_idx + 0]
                    b_row[b_idx + 1] = o_row[o_idx + 1]
                    b_row[b_idx + 2] = o_row[o_idx + 2]
                    b_row[b_idx + 3] = 255

    # Fast-Path 3: RGBA -> RGB (Base RGB opaca, apenas copia onde overlay for sólido)
    elif b_ch == 3 and o_ch == 4:
        for y in prange(h, schedule='static'):
            b_row = &base[y, 0, 0]
            o_row = &overlay[y, 0, 0]
            for x in range(w):
                b_idx = x * 3
                o_idx = x << 2
                o_alpha = o_row[o_idx + 3]
                if o_alpha >= threshold:
                    b_row[b_idx + 0] = o_row[o_idx + 0]
                    b_row[b_idx + 1] = o_row[o_idx + 1]
                    b_row[b_idx + 2] = o_row[o_idx + 2]

    # Fast-Path 4: RGB -> RGB
    elif b_ch == 3 and o_ch == 3:
        for y in prange(h, schedule='static'):
            memcpy(&base[y, 0, 0], &overlay[y, 0, 0], w * 3)

    else:
        # Caminho geral cobrindo Grayscale e Gray-Alpha
        for y in prange(h, schedule='static'):
            b_row = &base[y, 0, 0]
            o_row = &overlay[y, 0, 0]
            for x in range(w):
                b_idx = x * b_ch
                o_idx = x * o_ch
                b_alpha = b_row[b_idx + b_ch - 1] if b_has_alpha else 255
                o_alpha = o_row[o_idx + o_ch - 1] if o_has_alpha else 255

                if (not b_has_alpha or b_alpha < 250) and (not o_has_alpha or o_alpha >= threshold):
                    for c in range(color_channels):
                        b_row[b_idx + c] = o_row[o_idx + c]
                    if b_has_alpha:
                        b_row[b_idx + b_ch - 1] = 255


cdef void _solid_fill_u16(
    uint16_t[:, :, :] base,
    uint16_t[:, :, :] overlay,
    float opacity,
    uint16_t threshold,
) noexcept nogil:
    cdef int h = min(base.shape[0], overlay.shape[0])
    cdef int w = min(base.shape[1], overlay.shape[1])
    cdef int b_ch = base.shape[2]
    cdef int o_ch = overlay.shape[2]

    cdef bint b_has_alpha = (b_ch == 2 or b_ch == 4)
    cdef bint o_has_alpha = (o_ch == 2 or o_ch == 4)
    cdef int color_channels = 1 if (o_ch == 1 or o_ch == 2) else 3

    cdef int y, x, c, b_idx, o_idx
    cdef uint16_t* b_row
    cdef const uint16_t* o_row
    cdef uint16_t o_alpha, b_alpha

    if b_ch == 4 and o_ch == 4:
        for y in prange(h, schedule='static'):
            b_row = &base[y, 0, 0]
            o_row = &overlay[y, 0, 0]
            for x in range(w):
                b_idx = x << 2
                o_idx = x << 2
                b_alpha = b_row[b_idx + 3]
                o_alpha = o_row[o_idx + 3]
                if b_alpha < 64250 and o_alpha >= threshold:
                    b_row[b_idx + 0] = o_row[o_idx + 0]
                    b_row[b_idx + 1] = o_row[o_idx + 1]
                    b_row[b_idx + 2] = o_row[o_idx + 2]
                    b_row[b_idx + 3] = 65535

    elif b_ch == 4 and o_ch == 3:
        for y in prange(h, schedule='static'):
            b_row = &base[y, 0, 0]
            o_row = &overlay[y, 0, 0]
            for x in range(w):
                b_idx = x << 2
                o_idx = x * 3
                if b_row[b_idx + 3] < 64250:
                    b_row[b_idx + 0] = o_row[o_idx + 0]
                    b_row[b_idx + 1] = o_row[o_idx + 1]
                    b_row[b_idx + 2] = o_row[o_idx + 2]
                    b_row[b_idx + 3] = 65535

    elif b_ch == 3 and o_ch == 4:
        for y in prange(h, schedule='static'):
            b_row = &base[y, 0, 0]
            o_row = &overlay[y, 0, 0]
            for x in range(w):
                b_idx = x * 3
                o_idx = x << 2
                if o_row[o_idx + 3] >= threshold:
                    b_row[b_idx + 0] = o_row[o_idx + 0]
                    b_row[b_idx + 1] = o_row[o_idx + 1]
                    b_row[b_idx + 2] = o_row[o_idx + 2]

    elif b_ch == 3 and o_ch == 3:
        for y in prange(h, schedule='static'):
            memcpy(&base[y, 0, 0], &overlay[y, 0, 0], w * 3 * sizeof(uint16_t))

    else:
        for y in prange(h, schedule='static'):
            b_row = &base[y, 0, 0]
            o_row = &overlay[y, 0, 0]
            for x in range(w):
                b_idx = x * b_ch
                o_idx = x * o_ch
                b_alpha = b_row[b_idx + b_ch - 1] if b_has_alpha else 65535
                o_alpha = o_row[o_idx + o_ch - 1] if o_has_alpha else 65535

                if (not b_has_alpha or b_alpha < 64250) and (not o_has_alpha or o_alpha >= threshold):
                    for c in range(color_channels):
                        b_row[b_idx + c] = o_row[o_idx + c]
                    if b_has_alpha:
                        b_row[b_idx + b_ch - 1] = 65535


cdef void _solid_fill_f32(
    float[:, :, :] base,
    float[:, :, :] overlay,
    float opacity,
    float threshold,
) noexcept nogil:
    cdef int h = min(base.shape[0], overlay.shape[0])
    cdef int w = min(base.shape[1], overlay.shape[1])
    cdef int b_ch = base.shape[2]
    cdef int o_ch = overlay.shape[2]

    cdef bint b_has_alpha = (b_ch == 2 or b_ch == 4)
    cdef bint o_has_alpha = (o_ch == 2 or o_ch == 4)
    cdef int color_channels = 1 if (o_ch == 1 or o_ch == 2) else 3

    cdef int y, x, c, b_idx, o_idx
    cdef float* b_row
    cdef const float* o_row
    cdef float o_alpha, b_alpha

    if b_ch == 4 and o_ch == 4:
        for y in prange(h, schedule='static'):
            b_row = &base[y, 0, 0]
            o_row = &overlay[y, 0, 0]
            for x in range(w):
                b_idx = x << 2
                o_idx = x << 2
                b_alpha = b_row[b_idx + 3]
                o_alpha = o_row[o_idx + 3]
                if b_alpha < 0.98 and o_alpha >= threshold:
                    b_row[b_idx + 0] = o_row[o_idx + 0]
                    b_row[b_idx + 1] = o_row[o_idx + 1]
                    b_row[b_idx + 2] = o_row[o_idx + 2]
                    b_row[b_idx + 3] = 1.0

    elif b_ch == 4 and o_ch == 3:
        for y in prange(h, schedule='static'):
            b_row = &base[y, 0, 0]
            o_row = &overlay[y, 0, 0]
            for x in range(w):
                b_idx = x << 2
                o_idx = x * 3
                if b_row[b_idx + 3] < 0.98:
                    b_row[b_idx + 0] = o_row[o_idx + 0]
                    b_row[b_idx + 1] = o_row[o_idx + 1]
                    b_row[b_idx + 2] = o_row[o_idx + 2]
                    b_row[b_idx + 3] = 1.0

    elif b_ch == 3 and o_ch == 4:
        for y in prange(h, schedule='static'):
            b_row = &base[y, 0, 0]
            o_row = &overlay[y, 0, 0]
            for x in range(w):
                b_idx = x * 3
                o_idx = x << 2
                if o_row[o_idx + 3] >= threshold:
                    b_row[b_idx + 0] = o_row[o_idx + 0]
                    b_row[b_idx + 1] = o_row[o_idx + 1]
                    b_row[b_idx + 2] = o_row[o_idx + 2]

    elif b_ch == 3 and o_ch == 3:
        for y in prange(h, schedule='static'):
            memcpy(&base[y, 0, 0], &overlay[y, 0, 0], w * 3 * sizeof(float))

    else:
        for y in prange(h, schedule='static'):
            b_row = &base[y, 0, 0]
            o_row = &overlay[y, 0, 0]
            for x in range(w):
                b_idx = x * b_ch
                o_idx = x * o_ch
                b_alpha = b_row[b_idx + b_ch - 1] if b_has_alpha else 1.0
                o_alpha = o_row[o_idx + o_ch - 1] if o_has_alpha else 1.0

                if (not b_has_alpha or b_alpha < 0.98) and (not o_has_alpha or o_alpha >= threshold):
                    for c in range(color_channels):
                        b_row[b_idx + c] = o_row[o_idx + c]
                    if b_has_alpha:
                        b_row[b_idx + b_ch - 1] = 1.0


def solid_fill(
    pixel_t[:, :, :] base,
    pixel_t[:, :, :] overlay,
    float opacity = 1.0,
    uint8_t threshold = 200,
):
    """Implementação em Cython de solid_fill com Fused Types (u8, u16, f32) e OpenMP."""
    if opacity <= 0.0:
        return
    if base.shape[0] <= 0 or base.shape[1] <= 0 or overlay.shape[0] <= 0 or overlay.shape[1] <= 0:
        return

    _validate_row_contiguous_3d(
        base.shape[1], base.shape[2], base.strides[1], base.strides[2], sizeof(pixel_t)
    )
    _validate_row_contiguous_3d(
        overlay.shape[1], overlay.shape[2], overlay.strides[1], overlay.strides[2], sizeof(pixel_t)
    )

    cdef uint16_t th_u16 = <uint16_t>(<uint32_t>threshold * 257)
    cdef float th_f32 = <float>threshold / 255.0

    with nogil:
        if pixel_t is uint8_t:
            _solid_fill_u8(base, overlay, opacity, threshold)
        elif pixel_t is uint16_t:
            _solid_fill_u16(base, overlay, opacity, th_u16)
        elif pixel_t is float:
            _solid_fill_f32(base, overlay, opacity, th_f32)


# =========================================================================
# 4. MIN-POOLING CONSERVADOR (Máscara de Oclusão / Early-Exit)
# =========================================================================

def min_pool_alpha(
    uint8_t[:, :, :] src,
    uint8_t[:, :] dst,
):
    """Calcula o min-pooling conservador do canal Alfa lendo diretamente a imagem 3D sem alocação."""
    cdef int src_h = src.shape[0]
    cdef int src_w = src.shape[1]
    cdef int ch = src.shape[2]
    cdef int dst_h = dst.shape[0]
    cdef int dst_w = dst.shape[1]
    cdef int alpha_idx = ch - 1

    if src_h <= 0 or src_w <= 0 or dst_h <= 0 or dst_w <= 0:
        return

    cdef int dy, dx, sy, sx
    cdef int y_start, y_end, x_start, x_end
    cdef uint8_t min_v, val
    cdef const uint8_t* src_alpha_base = &src[0, 0, alpha_idx]
    cdef const uint8_t* row_ptr
    cdef int stride_y = src.strides[0]
    cdef int stride_x = src.strides[1]

    # Tabelas pré-computadas de limites (Zero divisões no loop 2D)
    cdef int stack_x_start[1024]
    cdef int stack_x_end[1024]
    cdef int stack_y_start[1024]
    cdef int stack_y_end[1024]

    cdef int* x_start_lut = stack_x_start
    cdef int* x_end_lut = stack_x_end
    cdef int* y_start_lut = stack_y_start
    cdef int* y_end_lut = stack_y_end

    cdef bint alloc_x = False
    cdef bint alloc_y = False

    if dst_w > 1024:
        x_start_lut = <int*>malloc(dst_w * sizeof(int))
        x_end_lut = <int*>malloc(dst_w * sizeof(int))
        if x_start_lut == NULL or x_end_lut == NULL:
            if x_start_lut != NULL:
                free(x_start_lut)
            if x_end_lut != NULL:
                free(x_end_lut)
            raise MemoryError("Falha ao alocar memória para LUT X de min_pool_alpha")
        alloc_x = True

    if dst_h > 1024:
        y_start_lut = <int*>malloc(dst_h * sizeof(int))
        y_end_lut = <int*>malloc(dst_h * sizeof(int))
        if y_start_lut == NULL or y_end_lut == NULL:
            if alloc_x:
                free(x_start_lut)
                free(x_end_lut)
            if y_start_lut != NULL:
                free(y_start_lut)
            if y_end_lut != NULL:
                free(y_end_lut)
            raise MemoryError("Falha ao alocar memória para LUT Y de min_pool_alpha")
        alloc_y = True

    cdef const uint8_t* p
    cdef bint dst_row_contiguous = (dst_w <= 1 or dst.strides[1] == 1)

    try:
        with nogil:
            # Fast-Path: Formatos sem canal Alfa (RGB / Grayscale) são 100% opacos por definição
            if ch == 1 or ch == 3:
                if dst_row_contiguous:
                    for dy in range(dst_h):
                        memset(&dst[dy, 0], 255, dst_w)
                else:
                    for dy in range(dst_h):
                        for dx in range(dst_w):
                            dst[dy, dx] = 255
            else:
                # Precomputa limites verticais (Y)
                for dy in range(dst_h):
                    y_start = (dy * src_h) // dst_h
                    y_end = ((dy + 1) * src_h) // dst_h
                    if y_end <= y_start:
                        y_end = y_start + 1
                    if y_end > src_h:
                        y_end = src_h
                    y_start_lut[dy] = y_start
                    y_end_lut[dy] = y_end

                # Precomputa limites horizontais (X)
                for dx in range(dst_w):
                    x_start = (dx * src_w) // dst_w
                    x_end = ((dx + 1) * src_w) // dst_w
                    if x_end <= x_start:
                        x_end = x_start + 1
                    if x_end > src_w:
                        x_end = src_w
                    x_start_lut[dx] = x_start
                    x_end_lut[dx] = x_end

                # Varredura 2D com ponteiros diretos (seguro para strides positivos, negativos ou zero)
                for dy in range(dst_h):
                    y_start = y_start_lut[dy]
                    y_end = y_end_lut[dy]

                    for dx in range(dst_w):
                        x_start = x_start_lut[dx]
                        x_end = x_end_lut[dx]

                        min_v = 255
                        for sy in range(y_start, y_end):
                            row_ptr = src_alpha_base + sy * stride_y
                            p = row_ptr + x_start * stride_x
                            for sx in range(x_start, x_end):
                                val = p[0]
                                if val < min_v:
                                    min_v = val
                                    if min_v == 0:
                                        break
                                p += stride_x
                            if min_v == 0:
                                break

                        dst[dy, dx] = min_v
    finally:
        if alloc_x:
            free(x_start_lut)
            free(x_end_lut)
        if alloc_y:
            free(y_start_lut)
            free(y_end_lut)
