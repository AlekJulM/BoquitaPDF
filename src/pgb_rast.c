#include "pgb_internal.h"
#include "pgb_modes.h"
#if defined(__linux__)
#include <sys/mman.h>
#endif
#if defined(__SSE2__)
#include <emmintrin.h>
#endif

/* ============================================================================
 * PDF Blend Modes & Premultiplied RGBA8 Surface Compositing (ISO 32000-1 §11.3)
 * ============================================================================ */
pgb_blend_mode pgb_parse_blend_mode(const char *name) {
    if (!name) return PGB_BM_NORMAL;
    if (strcmp(name, "Normal") == 0 || strcmp(name, "Compatible") == 0) return PGB_BM_NORMAL;
    if (strcmp(name, "Multiply") == 0) return PGB_BM_MULTIPLY;
    if (strcmp(name, "Screen") == 0) return PGB_BM_SCREEN;
    if (strcmp(name, "Difference") == 0) return PGB_BM_DIFFERENCE;
    if (strcmp(name, "Luminosity") == 0) return PGB_BM_LUMINOSITY;
    if (strcmp(name, "Hue") == 0) return PGB_BM_HUE;
    if (strcmp(name, "Darken") == 0) return PGB_BM_DARKEN;
    if (strcmp(name, "Lighten") == 0) return PGB_BM_LIGHTEN;
    if (strcmp(name, "Overlay") == 0) return PGB_BM_OVERLAY;
    if (strcmp(name, "HardLight") == 0) return PGB_BM_HARD_LIGHT;
    if (strcmp(name, "SoftLight") == 0) return PGB_BM_SOFT_LIGHT;
    if (strcmp(name, "ColorDodge") == 0) return PGB_BM_COLOR_DODGE;
    if (strcmp(name, "ColorBurn") == 0) return PGB_BM_COLOR_BURN;
    if (strcmp(name, "Exclusion") == 0) return PGB_BM_EXCLUSION;
    if (strcmp(name, "Saturation") == 0) return PGB_BM_SATURATION;
    if (strcmp(name, "Color") == 0) return PGB_BM_COLOR;
    return PGB_BM_NORMAL;
}

enum { SMALL_SURFACE = 1024 * 1024 }; /* pixels */

/* Where the system can, large blocks come in large pages of memory: with small ones it stops thousands of times to give them, one
 * by one. It is only an advice, before the first use */
void *pgb_large_pages(void *p, size_t bytes) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    const uintptr_t page = (uintptr_t)1 << 21;
    if (p && bytes >= 2 * page) {
        const uintptr_t from = ((uintptr_t)p + page - 1u) & ~(page - 1u), to = ((uintptr_t)p + bytes) & ~(page - 1u);
        if (to > from) (void)madvise((void *)from, to - from, MADV_HUGEPAGE);
    }
#else
    (void)bytes;
#endif
    return p;
}

pgb_surface pgb_surface_create(int w, int h, uint32_t bg_rgba) {
    pgb_surface s = { 0 };
    if (w <= 0 || h <= 0 || (uint64_t)w * (uint64_t)h > 67108864ULL) return s;
    s.w = w;
    s.h = h;
    size_t n = (size_t)w * (size_t)h;
    /* calloc knows when the memory is new and already clear, and then what is never drawn is never touched. But what is read there
     * before it is written makes the system stop twice, and all the cores with it: a small one is better cleared at once */
    const bool untouched = bg_rgba == 0 && n > SMALL_SURFACE;
    s.rgba = untouched ? (uint8_t *)calloc(n, 4u) : (uint8_t *)malloc(n * 4u);
    if (!s.rgba) return s;
    pgb_large_pages(s.rgba, n * 4u);
    if (bg_rgba == 0 && !untouched) memset(s.rgba, 0, n * 4u);
    if (bg_rgba == 0xFFFFFFFFu) {
        memset(s.rgba, 255, n * 4u);
    } else if (bg_rgba != 0) {
        uint8_t a = (uint8_t)(bg_rgba & 0xFFu);
        uint8_t r = (uint8_t)((((bg_rgba >> 24) & 0xFFu) * a + 127u) / 255u);
        uint8_t g = (uint8_t)((((bg_rgba >> 16) & 0xFFu) * a + 127u) / 255u);
        uint8_t b = (uint8_t)((((bg_rgba >>  8) & 0xFFu) * a + 127u) / 255u);
        uint32_t px = (uint32_t)r | ((uint32_t)g << 8) | ((uint32_t)b << 16) | ((uint32_t)a << 24);
        uint32_t *p = (uint32_t *)s.rgba;
        for (size_t i = 0; i < n; i++) p[i] = px;
    }
    return s;
}

void pgb_surface_free(pgb_surface *s) {
    free(s->rgba);
    free(s->rgba16);
    free(s->clip);
    s->rgba = NULL;
    s->rgba16 = NULL;
    s->clip = NULL;
    s->clip_of = NULL;
    s->hi_state = 0;
    s->clip_bounded = s->clip_flat = false;
    s->clip_x0 = s->clip_y0 = s->clip_w = s->clip_h = 0;
    pgb_inside_end(s);
}

#include "pgb_inside.inc"

static inline uint8_t u16_to_u8_exact(uint32_t v) {
    if (v > 65535u) v = 65535u;
    uint32_t t = v + 128u;
    return (uint8_t)((t - (t >> 8)) >> 8);
}

typedef struct surf_conv_ctx {
    const uint16_t *s16;
    const uint8_t *s8;
    uint16_t *d16;
    uint8_t *d8;
    int w, h;
} surf_conv_ctx;

static void surf_16_to_8_band(int band, int wid, void *v) {
    (void)wid;
    const surf_conv_ctx *c = (const surf_conv_ctx *)v;
    int y0 = band * 64;
    int y1 = PGB_MIN(y0 + 64, c->h);
    size_t off = (size_t)y0 * (size_t)c->w * 4u;
    size_t n = (size_t)(y1 - y0) * (size_t)c->w * 4u;
    const uint16_t *src = c->s16 + off;
    uint8_t *dst = c->d8 + off;
    size_t i = 0;
#if defined(__SSE2__)
    const __m128i zero = _mm_setzero_si128();
    const __m128i c128 = _mm_set1_epi32(128);
    for (; i + 8u <= n; i += 8u) {
        __m128i v0 = _mm_loadu_si128((const __m128i *)(src + i));
        __m128i lo = _mm_add_epi32(_mm_unpacklo_epi16(v0, zero), c128);
        __m128i hi = _mm_add_epi32(_mm_unpackhi_epi16(v0, zero), c128);
        lo = _mm_srli_epi32(_mm_sub_epi32(lo, _mm_srli_epi32(lo, 8)), 8);
        hi = _mm_srli_epi32(_mm_sub_epi32(hi, _mm_srli_epi32(hi, 8)), 8);
        __m128i p16 = _mm_packs_epi32(lo, hi);
        __m128i p8 = _mm_packus_epi16(p16, zero);
        _mm_storel_epi64((__m128i *)(dst + i), p8);
    }
#elif PGB_ARM64
    const uint32x4_t c128 = vdupq_n_u32(128u);
    for (; i + 8u <= n; i += 8u) {
        uint16x8_t v0 = vld1q_u16(src + i);
        uint32x4_t lo = vaddw_u16(c128, vget_low_u16(v0));
        uint32x4_t hi = vaddw_u16(c128, vget_high_u16(v0));
        lo = vsubq_u32(lo, vshrq_n_u32(lo, 8));
        hi = vsubq_u32(hi, vshrq_n_u32(hi, 8));
        uint16x8_t p16 = vcombine_u16(vshrn_n_u32(lo, 8), vshrn_n_u32(hi, 8));
        vst1_u8(dst + i, vmovn_u16(p16));
    }
#endif
    for (; i < n; i++) {
        uint32_t t = (uint32_t)src[i] + 128u;
        dst[i] = (uint8_t)((t - (t >> 8)) >> 8);
    }
}

void pgb_surface_16_to_8(pgb_surface *s) {
    if (!s || !s->rgba || !s->rgba16 || s->w <= 0 || s->h <= 0) return;
    surf_conv_ctx ctx = { .s16 = s->rgba16, .d8 = s->rgba, .w = s->w, .h = s->h };
    int nb = (s->h + 63) / 64;
    int nt = pgb_num_all_cpus();
    if (nt > 4) nt = 4;
    pgb_parallel_for_work(nb, nt, (uint64_t)s->w * (uint64_t)s->h, surf_16_to_8_band, &ctx);
}

static void surf_8_to_16_band(int band, int wid, void *v) {
    (void)wid;
    const surf_conv_ctx *c = (const surf_conv_ctx *)v;
    int y0 = band * 64;
    int y1 = PGB_MIN(y0 + 64, c->h);
    size_t off = (size_t)y0 * (size_t)c->w * 4u;
    size_t n = (size_t)(y1 - y0) * (size_t)c->w * 4u;
    const uint8_t *src = c->s8 + off;
    uint16_t *dst = c->d16 + off;
    size_t i = 0;
#if defined(__SSE2__)
    for (; i + 16u <= n; i += 16u) {
        __m128i v0 = _mm_loadu_si128((const __m128i *)(src + i));
        _mm_storeu_si128((__m128i *)(dst + i),      _mm_unpacklo_epi8(v0, v0));
        _mm_storeu_si128((__m128i *)(dst + i + 8u), _mm_unpackhi_epi8(v0, v0));
    }
#elif PGB_ARM64
    for (; i + 16u <= n; i += 16u) {
        uint8x16_t v0 = vld1q_u8(src + i);
        vst1q_u16(dst + i,      vreinterpretq_u16_u8(vzip1q_u8(v0, v0)));
        vst1q_u16(dst + i + 8u, vreinterpretq_u16_u8(vzip2q_u8(v0, v0)));
    }
#endif
    for (; i < n; i++) {
        dst[i] = (uint16_t)((uint32_t)src[i] * 257u);
    }
}

void pgb_surface_8_to_16(pgb_surface *s) {
    if (!s || !s->rgba || !s->rgba16 || s->w <= 0 || s->h <= 0) return;
    surf_conv_ctx ctx = { .s8 = s->rgba, .d16 = s->rgba16, .w = s->w, .h = s->h };
    int nb = (s->h + 63) / 64;
    int nt = pgb_num_all_cpus();
    if (nt > 4) nt = 4;
    pgb_parallel_for_work(nb, nt, (uint64_t)s->w * (uint64_t)s->h, surf_8_to_16_band, &ctx);
}

/* A premultiplied pixel over another, neither of them empty, in a mode that is not Normal */
static PGB_ALWAYS_INLINE void blend_px8(uint8_t *dst, const uint8_t *src, pgb_blend_mode bm) {
    const float inv255 = 1.0f / 255.0f, as = src[3] * inv255, ab = dst[3] * inv255, both = ab * as;
    const pgb_f4 one = f4_all(1.0f);
    /* Divided, and not multiplied by an inverse: a colour that is all of its alpha has to be one, where some modes jump */
    const pgb_f4 s = f4_min(f4_div(f4_bytes(src), f4_all(src[3])), one), b = f4_min(f4_div(f4_bytes(dst), f4_all(dst[3])), one);
    pgb_f4 out = f4_add(f4_mul(f4_all((1.0f - as) * ab), b), f4_mul(f4_all((1.0f - ab) * as), s));
    out = f4_add(out, f4_mul(f4_all(both), blend_px(bm, b, s)));
    i4_to_bytes(dst, f4_level(f4_unit(f4_pick(i4_of(-1, -1, -1, 0), out, f4_all(ab + as - both)))));
}

/* Composite premultiplied source (sr, sg, sb, sa) onto premultiplied dst[4] (division-free!) */
void pgb_composite_pixel_premul(uint8_t *dst, uint8_t sr, uint8_t sg, uint8_t sb, uint8_t sa,
                                pgb_blend_mode bm) {
    if (sa == 0) return;
    if (bm == PGB_BM_NORMAL) {
        if (sa == 255) { dst[0] = sr; dst[1] = sg; dst[2] = sb; dst[3] = 255; return; }
        uint32_t inv = 255u - sa;
        dst[0] = (uint8_t)(sr + ((dst[0] * inv + 127u) / 255u));
        dst[1] = (uint8_t)(sg + ((dst[1] * inv + 127u) / 255u));
        dst[2] = (uint8_t)(sb + ((dst[2] * inv + 127u) / 255u));
        dst[3] = (uint8_t)(sa + ((dst[3] * inv + 127u) / 255u));
        return;
    }
    uint8_t da = dst[3];
    if (da == 0) { dst[0] = sr; dst[1] = sg; dst[2] = sb; dst[3] = sa; return; }

    /* Fast exact integer path for Multiply and Screen (hot in fractal!) */
    if (bm == PGB_BM_MULTIPLY) {
        uint32_t inv_s = 255u - sa, inv_d = 255u - da;
        dst[0] = (uint8_t)((dst[0] * inv_s + sr * inv_d + sr * dst[0] + 127u) / 255u);
        dst[1] = (uint8_t)((dst[1] * inv_s + sg * inv_d + sg * dst[1] + 127u) / 255u);
        dst[2] = (uint8_t)((dst[2] * inv_s + sb * inv_d + sb * dst[2] + 127u) / 255u);
        dst[3] = (uint8_t)(da + sa - ((da * sa + 127u) / 255u));
        return;
    }
    if (bm == PGB_BM_SCREEN) {
        dst[0] = (uint8_t)(dst[0] + sr - ((dst[0] * sr + 127u) / 255u));
        dst[1] = (uint8_t)(dst[1] + sg - ((dst[1] * sg + 127u) / 255u));
        dst[2] = (uint8_t)(dst[2] + sb - ((dst[2] * sb + 127u) / 255u));
        dst[3] = (uint8_t)(da + sa - ((da * sa + 127u) / 255u));
        return;
    }

    const uint8_t src[4] = { sr, sg, sb, sa };
    blend_px8(dst, src, bm);
}

/* pgb_composite_pixel_premul in Normal mode, two channels at a time */
static inline void over_premul(uint8_t *dst, uint8_t sr, uint8_t sg, uint8_t sb, uint8_t sa) {
    const uint32_t even = 0x00ff00ffu, half = 0x00800080u, inv = 255u - sa;
    const uint8_t src[4] = { sr, sg, sb, sa };
    uint32_t d, q;
    memcpy(&d, dst, 4);
    memcpy(&q, src, 4);
    uint32_t a = (d & even) * inv + half, b = ((d >> 8) & even) * inv + half;
    a = ((a + ((a >> 8) & even)) >> 8) & even;
    b = ((b + ((b >> 8) & even)) >> 8) & even;
    d = ((a + (q & even)) & even) | (((b + ((q >> 8) & even)) & even) << 8);
    memcpy(dst, &d, 4);
}

static inline void blend_unpremul_cov(uint8_t *dst, float r, float g, float b, float alpha,
                                      pgb_blend_mode bm) {
    if (!(alpha > 1e-6f)) return;
    if (alpha > 1.0f) alpha = 1.0f;
    uint8_t sa = (uint8_t)(alpha * 255.0f + 0.5f);
    if (sa == 0) return;
    uint8_t sr = (uint8_t)(r * alpha * 255.0f + 0.5f);
    uint8_t sg = (uint8_t)(g * alpha * 255.0f + 0.5f);
    uint8_t sb = (uint8_t)(b * alpha * 255.0f + 0.5f);
    if (bm == PGB_BM_NORMAL) over_premul(dst, sr, sg, sb, sa);
    else pgb_composite_pixel_premul(dst, sr, sg, sb, sa, bm);
}

/* The premultiplied pixel px, of opacity sa, over n pixels */
static void over_span(uint8_t *dst, int n, uint32_t px, uint32_t sa) {
    if (sa == 0u) return;
    uint8_t s16[16];
    for (int i = 0; i < 16; i += 4) memcpy(s16 + i, &px, 4);
    int k = 0;
    if (sa == 255u) {
        for (; k + 4 <= n; k += 4) memcpy(dst + k * 4, s16, 16);
        for (; k < n; k++) memcpy(dst + k * 4, s16, 4);
        return;
    }
    const uint16_t inv = (uint16_t)(255u - sa);
    for (; k + 4 <= n; k += 4, dst += 16) {
#if defined(__SSE2__)
        const __m128i zero = _mm_setzero_si128(), vi = _mm_set1_epi16((short)inv), half = _mm_set1_epi16(128);
        __m128i d = _mm_loadu_si128((const __m128i *)dst);
        __m128i lo = _mm_add_epi16(_mm_mullo_epi16(_mm_unpacklo_epi8(d, zero), vi), half);
        __m128i hi = _mm_add_epi16(_mm_mullo_epi16(_mm_unpackhi_epi8(d, zero), vi), half);
        lo = _mm_srli_epi16(_mm_add_epi16(lo, _mm_srli_epi16(lo, 8)), 8);
        hi = _mm_srli_epi16(_mm_add_epi16(hi, _mm_srli_epi16(hi, 8)), 8);
        _mm_storeu_si128((__m128i *)dst,
                         _mm_add_epi8(_mm_packus_epi16(lo, hi), _mm_loadu_si128((const __m128i *)s16)));
#elif PGB_ARM64
        const uint8x8_t vi = vdup_n_u8((uint8_t)inv);
        uint8x16_t d = vld1q_u8(dst);
        uint16x8_t lo = vaddq_u16(vmull_u8(vget_low_u8(d), vi), vdupq_n_u16(128));
        uint16x8_t hi = vaddq_u16(vmull_u8(vget_high_u8(d), vi), vdupq_n_u16(128));
        uint8x16_t q = vcombine_u8(vshrn_n_u16(vsraq_n_u16(lo, lo, 8), 8), vshrn_n_u16(vsraq_n_u16(hi, hi, 8), 8));
        vst1q_u8(dst, vaddq_u8(q, vld1q_u8(s16)));
#else
        for (int i = 0; i < 16; i++) {
            uint16_t t = (uint16_t)(dst[i] * inv + 128u);
            dst[i] = (uint8_t)(s16[i] + (uint8_t)((uint16_t)(t + (t >> 8)) >> 8));
        }
#endif
    }
    for (; k < n; k++, dst += 4) over_premul(dst, s16[0], s16[1], s16[2], s16[3]);
}

/* blend_unpremul_cov in Normal mode over `n` pixels with one and the same coverage */
static void blend_span_unpremul(uint8_t *dst, int n, float r, float g, float b, float alpha) {
    if (alpha <= 1e-6f) return;
    if (alpha > 1.0f) alpha = 1.0f;
    const uint8_t sa = (uint8_t)(alpha * 255.0f + 0.5f);
    const uint8_t src[4] = { (uint8_t)(r * alpha * 255.0f + 0.5f), (uint8_t)(g * alpha * 255.0f + 0.5f),
                             (uint8_t)(b * alpha * 255.0f + 0.5f), sa };
    uint32_t px;
    memcpy(&px, src, 4);
    over_span(dst, n, px, sa);
}

/* What a pixel of the page takes along one axis of a surface: samples from..to, the ones at both ends in part */
typedef struct box_span { int32_t from, to; float first, last, inv; } box_span;

/* Parallel affine surface compositing (bilinear sampling + blend mode + optional smask) */
typedef struct comp_surf_ctx {
    pgb_surface *dst;
    const pgb_surface *src;
    pgb_mat dst_to_src;
    float alpha;
    pgb_blend_mode bm;
    const uint8_t *smask;
    int x0, x1, y0, y1;
    const box_span *x_spans;
    int x_spans_dx0, x_spans_dx1;
    int x_spans_su0, x_spans_su1;
    bool upright, turned, boxes, is_ident;
} comp_surf_ctx;

/* Bilinear sample in 16.16 source coordinates, scaled by 65536; beyond the surface there is nothing, or its nearest
 * sample with `clamp` */
static inline bool sample_bilinear(const uint8_t *src, int sw, int sh, bool clamp, int64_t fx, int64_t fy, uint32_t out[4]) {
    static const uint8_t none[4] = { 0, 0, 0, 0 };
    if (clamp) {
        int64_t mx = (int64_t)(sw - 1) << 16, my = (int64_t)(sh - 1) << 16;
        fx = fx < 0 ? 0 : fx > mx ? mx : fx;
        fy = fy < 0 ? 0 : fy > my ? my : fy;
    }
    int x = (int)(fx >> 16), y = (int)(fy >> 16);
    if (x < -1 || y < -1 || x >= sw || y >= sh) return false;
    const uint8_t *r0 = y >= 0 ? src + (size_t)y * (size_t)sw * 4u : NULL;
    const uint8_t *r1 = y + 1 < sh ? src + (size_t)(y + 1) * (size_t)sw * 4u : NULL;
    const uint8_t *p00 = r0 && x >= 0 ? r0 + (size_t)x * 4u : none;
    const uint8_t *p10 = r0 && x + 1 < sw ? r0 + (size_t)(x + 1) * 4u : none;
    const uint8_t *p01 = r1 && x >= 0 ? r1 + (size_t)x * 4u : none;
    const uint8_t *p11 = r1 && x + 1 < sw ? r1 + (size_t)(x + 1) * 4u : none;
    if ((p00[3] | p10[3] | p01[3] | p11[3]) == 0) return false;
    uint32_t tx = (uint32_t)((fx >> 8) & 255), ty = (uint32_t)((fy >> 8) & 255);
    uint32_t itx = 256u - tx, ity = 256u - ty;
#if defined(__SSE2__)
    const __m128i zero = _mm_setzero_si128();
    uint32_t u00, u10, u01, u11;
    memcpy(&u00, p00, 4); memcpy(&u10, p10, 4);
    memcpy(&u01, p01, 4); memcpy(&u11, p11, 4);
    __m128i t0 = _mm_unpacklo_epi8(_mm_set_epi32(0, 0, (int)u10, (int)u00), zero);
    __m128i b0 = _mm_unpacklo_epi8(_mm_set_epi32(0, 0, (int)u11, (int)u01), zero);
    __m128i vt = _mm_add_epi16(_mm_mullo_epi16(t0, _mm_set1_epi16((short)ity)),
                               _mm_mullo_epi16(b0, _mm_set1_epi16((short)ty)));
    __m128i res32;
    if (tx == 0u) {
        res32 = _mm_slli_epi32(_mm_unpacklo_epi16(vt, zero), 8);
    } else {
        __m128i v1 = _mm_srli_si128(vt, 8);
        __m128i vitx = _mm_set1_epi16((short)itx), vtx = _mm_set1_epi16((short)tx);
        __m128i p0_32 = _mm_unpacklo_epi16(_mm_mullo_epi16(vt, vitx), _mm_mulhi_epu16(vt, vitx));
        __m128i p1_32 = _mm_unpacklo_epi16(_mm_mullo_epi16(v1, vtx),  _mm_mulhi_epu16(v1, vtx));
        res32 = _mm_add_epi32(p0_32, p1_32);
    }
    _mm_storeu_si128((__m128i *)out, res32);
#elif PGB_ARM64
    uint32_t u00, u10, u01, u11;
    memcpy(&u00, p00, 4); memcpy(&u10, p10, 4);
    memcpy(&u01, p01, 4); memcpy(&u11, p11, 4);
    uint64_t top64 = (uint64_t)u00 | ((uint64_t)u10 << 32);
    uint64_t bot64 = (uint64_t)u01 | ((uint64_t)u11 << 32);
    uint16x8_t top16 = vmovl_u8(vreinterpret_u8_u64(vdup_n_u64(top64)));
    uint16x8_t bot16 = vmovl_u8(vreinterpret_u8_u64(vdup_n_u64(bot64)));
    uint16x8_t vt = vmlaq_n_u16(vmulq_n_u16(top16, (uint16_t)ity), bot16, (uint16_t)ty);
    uint32x4_t res32 = vmlal_n_u16(vmull_n_u16(vget_low_u16(vt), (uint16_t)itx), vget_high_u16(vt), (uint16_t)tx);
    vst1q_u32(out, res32);
#else
    uint32_t w00 = itx * ity, w10 = tx * ity, w01 = itx * ty, w11 = tx * ty;
    for (int k = 0; k < 4; k++) out[k] = p00[k] * w00 + p10[k] * w10 + p01[k] * w01 + p11[k] * w11;
#endif
    return true;
}

uint8_t *pgb_surface_drawn_map(const uint8_t *rgba, int w, int h) {
    const size_t nb = ((size_t)w + PGB_DRAWN_PX - 1u) / PGB_DRAWN_PX;
    uint8_t *map = (uint8_t *)malloc(nb * (size_t)h);
    for (int y = 0; map && y < h; y++) {
        const uint8_t *row = rgba + (size_t)y * (size_t)w * 4u;
        for (size_t b = 0; b < nb; b++) {
            const size_t to = PGB_MIN((b + 1u) * PGB_DRAWN_PX, (size_t)w);
            uint8_t any = 0;
            for (size_t x = b * PGB_DRAWN_PX; x < to; x++) any |= row[x * 4u + 3u];
            map[(size_t)y * nb + b] = any != 0;
        }
    }
    return map;
}

/* The first and the last pixel with anything in a row of them, of 4 or 8 bytes: false if there is none */
static bool row_ink(const uint8_t *row, int px, int w, int *from, int *to) {
    uint64_t v;
    const size_t n = (size_t)w * (size_t)px;
    size_t a = 0, b = n;
    while (a + 8u <= n && (memcpy(&v, row + a, 8), v == 0)) a += 8u;
    while (a < n && !row[a]) a++;
    if (a == n) return false;
    while (b >= 8u && (memcpy(&v, row + b - 8u, 8), v == 0)) b -= 8u;
    while (!row[b - 1u]) b--;
    *from = (int)(a / (size_t)px);
    *to = (int)((b - 1u) / (size_t)px) + 1;
    return true;
}
void pgb_surface_ink(const uint8_t *rgba, const uint16_t *rgba16, int w, int h, int box[4]) {
    const uint8_t *const p = rgba16 ? (const uint8_t *)rgba16 : rgba;
    const int px = rgba16 ? 8 : 4;
    int from = 0, to = 0;
    box[0] = w; box[1] = h; box[2] = box[3] = 0;
    for (int y = 0; y < h; y++) {
        if (!row_ink(p + (size_t)y * (size_t)w * (size_t)px, px, w, &from, &to)) continue;
        if (y < box[1]) box[1] = y;
        box[3] = y + 1;
        box[0] = PGB_MIN(box[0], from);
        box[2] = PGB_MAX(box[2], to);
    }
}

uint8_t *pgb_surface_drawn_map16(const uint16_t *rgba16, int w, int h) {
    const size_t nb = ((size_t)w + PGB_DRAWN_PX - 1u) / PGB_DRAWN_PX;
    uint8_t *map = (uint8_t *)malloc(nb * (size_t)h);
    for (int y = 0; map && y < h; y++) {
        const uint16_t *row = rgba16 + (size_t)y * (size_t)w * 4u;
        for (size_t b = 0; b < nb; b++) {
            const size_t to = PGB_MIN((b + 1u) * PGB_DRAWN_PX, (size_t)w);
            size_t x = b * PGB_DRAWN_PX;
            uint16_t any = 0;
#if PGB_ARM64
            uint16x8_t acc = vdupq_n_u16(0u);
            for (; x + 2u <= to; x += 2u) acc = vorrq_u16(acc, vld1q_u16(row + x * 4u));
            any |= (uint16_t)(vgetq_lane_u16(acc, 3) | vgetq_lane_u16(acc, 7));
#elif defined(__SSE2__)
            __m128i acc = _mm_setzero_si128();
            for (; x + 2u <= to; x += 2u) acc = _mm_or_si128(acc, _mm_loadu_si128((const __m128i *)(row + x * 4u)));
            uint16_t tmp[8];
            _mm_storeu_si128((__m128i *)tmp, acc);
            any |= (uint16_t)(tmp[3] | tmp[7]);
#endif
            for (; x < to; x++) any |= row[x * 4u + 3u];
            map[(size_t)y * nb + b] = any != 0;
        }
    }
    return map;
}

/* The first pixel from x on, before n, that is not empty, or n */
static inline int next_drawn(const uint8_t *row, int x, int n) {
    for (; x + 16 <= n; x += 16) {
        uint64_t v[8];
        memcpy(v, row + (size_t)x * 4u, sizeof(v));
        if (v[0] | v[1] | v[2] | v[3] | v[4] | v[5] | v[6] | v[7]) break;
    }
    while (x < n && row[(size_t)x * 4u + 3u] == 0) x++;
    return x;
}

/* over_premul for each of n pixels */
static void over_row(uint8_t *dst, const uint8_t *src, int n) {
    int i = 0;
#if defined(__SSE2__)
    const __m128i zero = _mm_setzero_si128(), half = _mm_set1_epi16(128), all = _mm_set1_epi16(255);
    for (; i + 4 <= n; i += 4) {
        const __m128i s = _mm_loadu_si128((const __m128i *)(src + (size_t)i * 4u)), d = _mm_loadu_si128((const __m128i *)(dst + (size_t)i * 4u));
        const __m128i s0 = _mm_unpacklo_epi8(s, zero), s1 = _mm_unpackhi_epi8(s, zero);
        const __m128i i0 = _mm_sub_epi16(all, _mm_shufflehi_epi16(_mm_shufflelo_epi16(s0, 0xff), 0xff));
        const __m128i i1 = _mm_sub_epi16(all, _mm_shufflehi_epi16(_mm_shufflelo_epi16(s1, 0xff), 0xff));
        __m128i lo = _mm_add_epi16(_mm_mullo_epi16(_mm_unpacklo_epi8(d, zero), i0), half);
        __m128i hi = _mm_add_epi16(_mm_mullo_epi16(_mm_unpackhi_epi8(d, zero), i1), half);
        lo = _mm_srli_epi16(_mm_add_epi16(lo, _mm_srli_epi16(lo, 8)), 8);
        hi = _mm_srli_epi16(_mm_add_epi16(hi, _mm_srli_epi16(hi, 8)), 8);
        _mm_storeu_si128((__m128i *)(dst + (size_t)i * 4u), _mm_add_epi8(_mm_packus_epi16(lo, hi), s));
    }
#elif PGB_ARM64
    for (; i + 8 <= n; i += 8) {
        const uint8x8x4_t s = vld4_u8(src + (size_t)i * 4u);
        uint8x8x4_t d = vld4_u8(dst + (size_t)i * 4u);
        const uint8x8_t inv = vmvn_u8(s.val[3]);
        for (int k = 0; k < 4; k++) {
            const uint16x8_t t = vaddq_u16(vmull_u8(d.val[k], inv), vdupq_n_u16(128));
            d.val[k] = vadd_u8(vshrn_n_u16(vsraq_n_u16(t, t, 8), 8), s.val[k]);
        }
        vst4_u8(dst + (size_t)i * 4u, d);
    }
#endif
    for (; i < n; i++) {
        const uint8_t *q = src + (size_t)i * 4u;
        if (q[3]) over_premul(dst + (size_t)i * 4u, q[0], q[1], q[2], q[3]);
    }
}

/* out = src * m0 * m1 * alpha / 255^3 for each of n pixels, rounded after each product. Either mask may be NULL */
static void scale_row(uint8_t *out, const uint8_t *src, const uint8_t *m0, const uint8_t *m1, uint32_t alpha, int n) {
    if (!m0) { m0 = m1; m1 = NULL; }
    int i = 0;
#if defined(__SSE2__)
    const __m128i zero = _mm_setzero_si128(), half = _mm_set1_epi16(128), va = _mm_set1_epi16((short)alpha);
#define DIV255(v) ({ const __m128i t_ = _mm_add_epi16(v, half); _mm_srli_epi16(_mm_add_epi16(t_, _mm_srli_epi16(t_, 8)), 8); })
    for (; i + 8 <= n; i += 8) {
        __m128i f = va;
        if (m0) f = DIV255(_mm_mullo_epi16(f, _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i *)(m0 + i)), zero)));
        if (m1) f = DIV255(_mm_mullo_epi16(f, _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i *)(m1 + i)), zero)));
        const __m128i f2[2] = { _mm_unpacklo_epi16(f, f), _mm_unpackhi_epi16(f, f) };
        for (int k = 0; k < 2; k++) {
            const __m128i s = _mm_loadu_si128((const __m128i *)(src + (size_t)(i + k * 4) * 4u));
            const __m128i lo = DIV255(_mm_mullo_epi16(_mm_unpacklo_epi8(s, zero), _mm_unpacklo_epi32(f2[k], f2[k])));
            const __m128i hi = DIV255(_mm_mullo_epi16(_mm_unpackhi_epi8(s, zero), _mm_unpackhi_epi32(f2[k], f2[k])));
            _mm_storeu_si128((__m128i *)(out + (size_t)(i + k * 4) * 4u), _mm_packus_epi16(lo, hi));
        }
    }
#undef DIV255
#elif PGB_ARM64
    for (; i + 8 <= n; i += 8) {
        uint8x8_t f = vdup_n_u8((uint8_t)alpha);
#define MUL255(a, b) ({ const uint16x8_t t_ = vaddq_u16(vmull_u8(a, b), vdupq_n_u16(128)); vshrn_n_u16(vsraq_n_u16(t_, t_, 8), 8); })
        if (m0) f = MUL255(f, vld1_u8(m0 + i));
        if (m1) f = MUL255(f, vld1_u8(m1 + i));
        uint8x8x4_t s = vld4_u8(src + (size_t)i * 4u);
        for (int k = 0; k < 4; k++) s.val[k] = MUL255(s.val[k], f);
        vst4_u8(out + (size_t)i * 4u, s);
#undef MUL255
    }
#endif
    for (; i < n; i++) {
        uint32_t f = alpha, t;
        if (m0) { t = f * m0[i] + 128u; f = (t + (t >> 8)) >> 8; }
        if (m1) { t = f * m1[i] + 128u; f = (t + (t >> 8)) >> 8; }
        for (int k = 0; k < 4; k++) {
            t = src[(size_t)i * 4u + (size_t)k] * f + 128u;
            out[(size_t)i * 4u + (size_t)k] = (uint8_t)((t + (t >> 8)) >> 8);
        }
    }
}

/* pgb_composite_pixel_premul in Multiply mode for each of n pixels */
static void multiply_row(uint8_t *dst, const uint8_t *src, int n) {
    int i = 0;
#if defined(__SSE2__)
    const __m128i zero = _mm_setzero_si128(), half = _mm_set1_epi16(128), all = _mm_set1_epi16(255);
    for (; i + 2 <= n; i += 2) {
        const __m128i s = _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i *)(src + (size_t)i * 4u)), zero);
        const __m128i d = _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i *)(dst + (size_t)i * 4u)), zero);
        const __m128i is = _mm_sub_epi16(all, _mm_shufflehi_epi16(_mm_shufflelo_epi16(s, 0xff), 0xff));
        const __m128i id = _mm_sub_epi16(all, _mm_shufflehi_epi16(_mm_shufflelo_epi16(d, 0xff), 0xff));
        __m128i t = _mm_add_epi16(_mm_add_epi16(_mm_mullo_epi16(d, is), _mm_mullo_epi16(s, id)), _mm_add_epi16(_mm_mullo_epi16(s, d), half));
        t = _mm_srli_epi16(_mm_add_epi16(t, _mm_srli_epi16(t, 8)), 8);
        _mm_storel_epi64((__m128i *)(dst + (size_t)i * 4u), _mm_packus_epi16(t, t));
    }
#elif PGB_ARM64
    for (; i + 8 <= n; i += 8) {
        const uint8x8x4_t s = vld4_u8(src + (size_t)i * 4u);
        uint8x8x4_t d = vld4_u8(dst + (size_t)i * 4u);
        const uint8x8_t is = vmvn_u8(s.val[3]), id = vmvn_u8(d.val[3]);
        for (int k = 0; k < 4; k++) {
            uint16x8_t t = vmlal_u8(vmlal_u8(vmull_u8(d.val[k], is), s.val[k], id), s.val[k], d.val[k]);
            t = vaddq_u16(t, vdupq_n_u16(128));
            d.val[k] = vshrn_n_u16(vsraq_n_u16(t, t, 8), 8);
        }
        vst4_u8(dst + (size_t)i * 4u, d);
    }
#endif
    for (; i < n; i++) {
        const uint8_t *q = src + (size_t)i * 4u;
        pgb_composite_pixel_premul(dst + (size_t)i * 4u, q[0], q[1], q[2], q[3], PGB_BM_MULTIPLY);
    }
}

/* The same in Screen mode */
static void screen_row(uint8_t *dst, const uint8_t *src, int n) {
    int i = 0;
#if defined(__SSE2__)
    const __m128i zero = _mm_setzero_si128(), half = _mm_set1_epi16(128);
    for (; i + 4 <= n; i += 4) {
        const __m128i s = _mm_loadu_si128((const __m128i *)(const void *)(src + (size_t)i * 4u)), d = _mm_loadu_si128((const __m128i *)(void *)(dst + (size_t)i * 4u));
        __m128i lo = _mm_add_epi16(_mm_mullo_epi16(_mm_unpacklo_epi8(s, zero), _mm_unpacklo_epi8(d, zero)), half);
        __m128i hi = _mm_add_epi16(_mm_mullo_epi16(_mm_unpackhi_epi8(s, zero), _mm_unpackhi_epi8(d, zero)), half);
        lo = _mm_srli_epi16(_mm_add_epi16(lo, _mm_srli_epi16(lo, 8)), 8);
        hi = _mm_srli_epi16(_mm_add_epi16(hi, _mm_srli_epi16(hi, 8)), 8);
        _mm_storeu_si128((__m128i *)(void *)(dst + (size_t)i * 4u), _mm_add_epi8(d, _mm_sub_epi8(s, _mm_packus_epi16(lo, hi))));
    }
#elif PGB_ARM64
    for (; i + 2 <= n; i += 2) {
        const uint8x8_t s = vld1_u8(src + (size_t)i * 4u), d = vld1_u8(dst + (size_t)i * 4u);
        const uint16x8_t t = vaddq_u16(vmull_u8(s, d), vdupq_n_u16(128));
        vst1_u8(dst + (size_t)i * 4u, vadd_u8(d, vsub_u8(s, vshrn_n_u16(vsraq_n_u16(t, t, 8), 8))));
    }
#endif
    for (; i < n; i++) {
        const uint8_t *q = src + (size_t)i * 4u;
        pgb_composite_pixel_premul(dst + (size_t)i * 4u, q[0], q[1], q[2], q[3], PGB_BM_SCREEN);
    }
}

/* And in any of the others. Neighbours are often the same colour over the same: what came out for one is of use for the next */
static PGB_ALWAYS_INLINE void mode_row(uint8_t *dst, const uint8_t *src, int n, pgb_blend_mode bm) {
    uint32_t last_s = 0, last_d = 0, last = 0;
    for (int i = 0; i < n; i++, dst += 4, src += 4) {
        uint32_t s, d;
        memcpy(&s, src, 4);
        memcpy(&d, dst, 4);
        if (src[3] == 0) continue;
        if (s != last_s || d != last_d) {
            last_s = s;
            last_d = d;
            if (dst[3] == 0) memcpy(dst, src, 4);
            else blend_px8(dst, src, bm);
            memcpy(&last, dst, 4);
        } else {
            memcpy(dst, &last, 4);
        }
    }
}

static void modes_row(uint8_t *dst, const uint8_t *src, int n, pgb_blend_mode bm) {
    switch (bm) {
#define MODE(m) case m: mode_row(dst, src, n, m); break
    MODE(PGB_BM_OVERLAY); MODE(PGB_BM_DARKEN); MODE(PGB_BM_LIGHTEN); MODE(PGB_BM_COLOR_DODGE); MODE(PGB_BM_COLOR_BURN);
    MODE(PGB_BM_HARD_LIGHT); MODE(PGB_BM_SOFT_LIGHT); MODE(PGB_BM_DIFFERENCE); MODE(PGB_BM_EXCLUSION);
    MODE(PGB_BM_HUE); MODE(PGB_BM_SATURATION); MODE(PGB_BM_COLOR); MODE(PGB_BM_LUMINOSITY);
#undef MODE
    default: mode_row(dst, src, n, bm);
    }
}

/* n pixels of src over dst, through up to two masks */
static void blend_row(uint8_t *dst, const uint8_t *src, const uint8_t *m0, const uint8_t *m1, uint32_t alpha, int n, pgb_blend_mode bm) {
    uint8_t part[256 * 4];
    for (int i = 0; i < n;) {
        if (src[(size_t)i * 4u + 3u] == 0) {
            i = next_drawn(src, i, n);
            if (i >= n) break;
        }
        const int m = PGB_MIN(n - i, m0 || m1 || alpha != 255u ? 256 : PGB_DRAWN_PX);
        const uint8_t *s = src + (size_t)i * 4u;
        uint8_t *d = dst + (size_t)i * 4u;
        if (m0 || m1 || alpha != 255u) {
            scale_row(part, s, m0 ? m0 + i : NULL, m1 ? m1 + i : NULL, alpha, m);
            s = part;
        }
        if (bm == PGB_BM_NORMAL) over_row(d, s, m);
        else if (bm == PGB_BM_MULTIPLY) multiply_row(d, s, m);
        else if (bm == PGB_BM_SCREEN) screen_row(d, s, m);
        else modes_row(d, s, m, bm);
        i += m;
    }
}

void pgb_blend_row(uint8_t *dst, const uint8_t *src, int n, pgb_blend_mode bm) { blend_row(dst, src, NULL, NULL, 255u, n, bm); }

static inline box_span box_span_at_mode(double mid, double half, int n, bool clamp) {
    box_span s = { 0, -1, 0.0f, 0.0f, 0.0f };
    if (clamp && !(mid > 0.0 && mid < (double)n)) return s;
    const double a = fmax(mid - half, 0.0), b = fmin(mid + half, (double)n);
    if (!(b > a)) return s;
    s.from = (int32_t)a;
    s.to = PGB_MAX((int32_t)ceil(b) - 1, s.from);
    s.first = s.from == s.to ? (float)(b - a) : (float)((double)s.from + 1.0 - a);
    s.last = (float)(b - (double)s.to);
    s.inv = clamp ? (float)(1.0 / (b - a)) : (float)(0.5 / half);
    return s;
}

/* The same on a surface, along its rows or down its columns. A stencil takes of a pixel what it covers, or what is left of it
 * where the stencil goes on in another one */
static inline box_span box_span_on(const pgb_surface *src, bool down, double mid, double half) {
    const int n = down ? src->h : src->w;
    box_span s = box_span_at_mode(mid, half, n, src->is_image && !src->by_area);
    if (src->joins && src->by_area && s.from <= s.to && ((mid - half < 0.0 && (src->joins & (down ? 1u : 8u))) ||
                                                        (mid + half > n && (src->joins & (down ? 4u : 2u))))) {
        s.inv = (float)(1.0 / (fmin(mid + half, n) - fmax(mid - half, 0.0)));
    }
    return s;
}

/* How much of the pixel the span takes */
static inline double box_span_part(const box_span *s) {
    return (double)s->inv * (s->from == s->to ? (double)s->first : (double)s->first + s->last + (s->to - s->from - 1));
}

/* What multiplies the samples of a stencil in a pixel of which it takes a part and the clip leaves another. It is clipped
 * later, as if both were unrelated, but its border usually goes along that of the clip: the lesser of the two is in both */
static inline double stencil_in_clip(const box_span *u, const box_span *v, uint8_t clip) {
    if (clip == 0u || clip == 255u) return 1.0;
    const double part = box_span_part(u) * box_span_part(v), left = clip / 255.0;
    return part < 0.999 ? 1.0 / PGB_MAX(part, left) : 1.0;
}

#if defined(__SSE2__)
static inline __m128 load_u8x4_f32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    const __m128i z = _mm_setzero_si128();
    __m128i x = _mm_cvtsi32_si128((int)v);
    x = _mm_unpacklo_epi8(x, z);
    x = _mm_unpacklo_epi16(x, z);
    return _mm_cvtepi32_ps(x);
}
static inline __m128 load_u16x4_f32(const uint16_t *p) {
    __m128i x = _mm_loadl_epi64((const __m128i *)p);
    x = _mm_unpacklo_epi16(x, _mm_setzero_si128());
    return _mm_cvtepi32_ps(x);
}
#elif PGB_ARM64
static inline float32x4_t load_u8x4_f32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    uint8x8_t b = vreinterpret_u8_u32(vdup_n_u32(v));
    uint16x4_t w = vget_low_u16(vmovl_u8(b));
    return vcvtq_f32_u32(vmovl_u16(w));
}
static inline float32x4_t load_u16x4_f32(const uint16_t *p) {
    return vcvtq_f32_u32(vmovl_u16(vld1_u16(p)));
}
#endif

/* The mean of an upright surface over a pixel, exactly (SIMD 4-channel float) */
static inline void sample_box(const uint8_t *rgba, int w, const box_span *u, const box_span *v, uint32_t out[4]) {
    if (u->from == u->to && v->from == v->to && fabsf(u->first * v->first * u->inv * v->inv - 1.0f) < 1e-5f) {
        const uint8_t *p = rgba + ((size_t)v->from * (size_t)w + (size_t)u->from) * 4u;
        out[0] = p[0]; out[1] = p[1]; out[2] = p[2]; out[3] = p[3];
        return;
    }
#if defined(__SSE2__)
    const __m128i zero = _mm_setzero_si128();
    const __m128 vfirst = _mm_set1_ps(u->first);
    const __m128 vlast = _mm_set1_ps(u->last);
    __m128 all = _mm_setzero_ps();
    for (int32_t y = v->from; y <= v->to; y++) {
        const uint8_t *p = rgba + ((size_t)y * (size_t)w + (size_t)u->from) * 4u;
        __m128 row = _mm_mul_ps(load_u8x4_f32(p), vfirst);
        if (u->to > u->from) {
            const uint8_t *const end = p + (size_t)(u->to - u->from) * 4u;
            if (p + 4 < end) {
                __m128i mid = zero;
                for (p += 4; p < end; p += 4) {
                    uint32_t pv;
                    memcpy(&pv, p, 4);
                    __m128i x = _mm_cvtsi32_si128((int)pv);
                    x = _mm_unpacklo_epi8(x, zero);
                    mid = _mm_add_epi32(mid, _mm_unpacklo_epi16(x, zero));
                }
                row = _mm_add_ps(row, _mm_cvtepi32_ps(mid));
            } else {
                p = end;
            }
            row = _mm_add_ps(row, _mm_mul_ps(load_u8x4_f32(p), vlast));
        }
        const float f = y == v->from ? v->first : y == v->to ? v->last : 1.0f;
        all = _mm_add_ps(all, _mm_mul_ps(row, _mm_set1_ps(f)));
    }
    __m128 res = _mm_add_ps(_mm_mul_ps(all, _mm_set1_ps(u->inv * v->inv)), _mm_set1_ps(0.5f));
    _mm_storeu_si128((__m128i *)out, _mm_cvttps_epi32(res));
#elif PGB_ARM64
    float32x4_t all = vdupq_n_f32(0.0f);
    for (int32_t y = v->from; y <= v->to; y++) {
        const uint8_t *p = rgba + ((size_t)y * (size_t)w + (size_t)u->from) * 4u;
        float32x4_t row = vmulq_n_f32(load_u8x4_f32(p), u->first);
        if (u->to > u->from) {
            const uint8_t *const end = p + (size_t)(u->to - u->from) * 4u;
            if (p + 4 < end) {
                uint32x4_t mid = vdupq_n_u32(0u);
                for (p += 4; p < end; p += 4) {
                    uint32_t pv;
                    memcpy(&pv, p, 4);
                    uint16x4_t w4 = vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(pv))));
                    mid = vaddw_u16(mid, w4);
                }
                row = vaddq_f32(row, vcvtq_f32_u32(mid));
            } else {
                p = end;
            }
            row = vaddq_f32(row, vmulq_n_f32(load_u8x4_f32(p), u->last));
        }
        const float f = y == v->from ? v->first : y == v->to ? v->last : 1.0f;
        all = vaddq_f32(all, vmulq_n_f32(row, f));
    }
    float32x4_t res = vaddq_f32(vmulq_n_f32(all, u->inv * v->inv), vdupq_n_f32(0.5f));
    vst1q_u32(out, vcvtq_u32_f32(res));
#else
    float all[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (int32_t y = v->from; y <= v->to; y++) {
        const uint8_t *p = rgba + ((size_t)y * (size_t)w + (size_t)u->from) * 4u;
        float row[4];
        for (int k = 0; k < 4; k++) row[k] = (float)p[k] * u->first;
        if (u->to > u->from) {
            uint32_t mid[4] = { 0, 0, 0, 0 };
            const uint8_t *const end = p + (size_t)(u->to - u->from) * 4u;
            for (p += 4; p < end; p += 4) for (int k = 0; k < 4; k++) mid[k] += p[k];
            for (int k = 0; k < 4; k++) row[k] += (float)mid[k] + (float)p[k] * u->last;
        }
        const float f = y == v->from ? v->first : y == v->to ? v->last : 1.0f;
        for (int k = 0; k < 4; k++) all[k] += row[k] * f;
    }
    const float inv = u->inv * v->inv;
    for (int k = 0; k < 4; k++) out[k] = (uint32_t)(all[k] * inv + 0.5f);
#endif
}

static inline void sample_box_u16(const uint16_t *s16, const uint8_t *s8, int w, const box_span *u, const box_span *v, uint32_t out[4]) {
    if (!s16) {
        if (u->from == u->to && v->from == v->to && fabsf(u->first * v->first * u->inv * v->inv - 1.0f) < 1e-5f) {
            const uint8_t *p = s8 + ((size_t)v->from * (size_t)w + (size_t)u->from) * 4u;
            out[0] = p[0] * 257u; out[1] = p[1] * 257u; out[2] = p[2] * 257u; out[3] = p[3] * 257u;
            return;
        }
#if defined(__SSE2__)
        const __m128i zero = _mm_setzero_si128();
        const __m128 vfirst = _mm_set1_ps(u->first);
        const __m128 vlast = _mm_set1_ps(u->last);
        __m128 all = _mm_setzero_ps();
        for (int32_t y = v->from; y <= v->to; y++) {
            const uint8_t *p = s8 + ((size_t)y * (size_t)w + (size_t)u->from) * 4u;
            __m128 row = _mm_mul_ps(load_u8x4_f32(p), vfirst);
            if (u->to > u->from) {
                const uint8_t *const end = p + (size_t)(u->to - u->from) * 4u;
                if (p + 4 < end) {
                    __m128i mid = zero;
                    for (p += 4; p < end; p += 4) {
                        uint32_t pv;
                        memcpy(&pv, p, 4);
                        __m128i x = _mm_cvtsi32_si128((int)pv);
                        x = _mm_unpacklo_epi8(x, zero);
                        mid = _mm_add_epi32(mid, _mm_unpacklo_epi16(x, zero));
                    }
                    row = _mm_add_ps(row, _mm_cvtepi32_ps(mid));
                } else {
                    p = end;
                }
                row = _mm_add_ps(row, _mm_mul_ps(load_u8x4_f32(p), vlast));
            }
            const float f = y == v->from ? v->first : y == v->to ? v->last : 1.0f;
            all = _mm_add_ps(all, _mm_mul_ps(row, _mm_set1_ps(f)));
        }
        __m128 res = _mm_add_ps(_mm_mul_ps(all, _mm_set1_ps(u->inv * v->inv * 257.0f)), _mm_set1_ps(0.5f));
        _mm_storeu_si128((__m128i *)out, _mm_cvttps_epi32(res));
#elif PGB_ARM64
        float32x4_t all = vdupq_n_f32(0.0f);
        for (int32_t y = v->from; y <= v->to; y++) {
            const uint8_t *p = s8 + ((size_t)y * (size_t)w + (size_t)u->from) * 4u;
            float32x4_t row = vmulq_n_f32(load_u8x4_f32(p), u->first);
            if (u->to > u->from) {
                const uint8_t *const end = p + (size_t)(u->to - u->from) * 4u;
                if (p + 4 < end) {
                    uint32x4_t mid = vdupq_n_u32(0u);
                    for (p += 4; p < end; p += 4) {
                        uint32_t pv;
                        memcpy(&pv, p, 4);
                        uint16x4_t w4 = vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(pv))));
                        mid = vaddw_u16(mid, w4);
                    }
                    row = vaddq_f32(row, vcvtq_f32_u32(mid));
                } else {
                    p = end;
                }
                row = vaddq_f32(row, vmulq_n_f32(load_u8x4_f32(p), u->last));
            }
            const float f = y == v->from ? v->first : y == v->to ? v->last : 1.0f;
            all = vaddq_f32(all, vmulq_n_f32(row, f));
        }
        float32x4_t res = vaddq_f32(vmulq_n_f32(all, u->inv * v->inv * 257.0f), vdupq_n_f32(0.5f));
        vst1q_u32(out, vcvtq_u32_f32(res));
#else
        float all[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (int32_t y = v->from; y <= v->to; y++) {
            const uint8_t *p = s8 + ((size_t)y * (size_t)w + (size_t)u->from) * 4u;
            float row[4];
            for (int k = 0; k < 4; k++) row[k] = (float)p[k] * u->first;
            if (u->to > u->from) {
                uint32_t mid[4] = { 0, 0, 0, 0 };
                const uint8_t *const end = p + (size_t)(u->to - u->from) * 4u;
                for (p += 4; p < end; p += 4) for (int k = 0; k < 4; k++) mid[k] += p[k];
                for (int k = 0; k < 4; k++) row[k] += (float)mid[k] + (float)p[k] * u->last;
            }
            const float f = y == v->from ? v->first : y == v->to ? v->last : 1.0f;
            for (int k = 0; k < 4; k++) all[k] += row[k] * f;
        }
        const float inv = u->inv * v->inv * 257.0f;
        for (int k = 0; k < 4; k++) out[k] = (uint32_t)(all[k] * inv + 0.5f);
#endif
        return;
    }
    if (u->to == u->from + 1 && v->to == v->from + 1 &&
        u->first == 1.0f && u->last == 1.0f && v->first == 1.0f && v->last == 1.0f &&
        fabsf(u->inv * v->inv - 0.25f) < 1e-6f) {
        const uint16_t *p00 = s16 + ((size_t)v->from * (size_t)w + (size_t)u->from) * 4u;
        const uint16_t *p01 = p00 + (size_t)w * 4u;
        if ((p00[3] | p00[7] | p01[3] | p01[7]) == 0u) {
            out[0] = out[1] = out[2] = out[3] = 0u;
            return;
        }
#if defined(__SSE2__)
        const __m128i z = _mm_setzero_si128();
        __m128i top = _mm_loadu_si128((const __m128i *)p00);
        __m128i bot = _mm_loadu_si128((const __m128i *)p01);
        __m128i sum = _mm_add_epi32(_mm_add_epi32(_mm_unpacklo_epi16(top, z), _mm_unpackhi_epi16(top, z)),
                                    _mm_add_epi32(_mm_unpacklo_epi16(bot, z), _mm_unpackhi_epi16(bot, z)));
        _mm_storeu_si128((__m128i *)out, _mm_srli_epi32(_mm_add_epi32(sum, _mm_set1_epi32(2)), 2));
#elif PGB_ARM64
        uint16x8_t top = vld1q_u16(p00);
        uint16x8_t bot = vld1q_u16(p01);
        uint32x4_t sum = vaddq_u32(vaddl_u16(vget_low_u16(top), vget_high_u16(top)),
                                   vaddl_u16(vget_low_u16(bot), vget_high_u16(bot)));
        vst1q_u32(out, vrshrq_n_u32(sum, 2));
#else
        for (int k = 0; k < 4; k++) {
            out[k] = ((uint32_t)p00[k] + p00[k + 4] + p01[k] + p01[k + 4] + 2u) >> 2;
        }
#endif
        return;
    }
#if defined(__SSE2__)
    const __m128i zero = _mm_setzero_si128();
    const __m128 vfirst = _mm_set1_ps(u->first);
    const __m128 vlast = _mm_set1_ps(u->last);
    __m128 all = _mm_setzero_ps();
    for (int32_t y = v->from; y <= v->to; y++) {
        const uint16_t *p = s16 + ((size_t)y * (size_t)w + (size_t)u->from) * 4u;
        __m128 row = _mm_mul_ps(load_u16x4_f32(p), vfirst);
        if (u->to > u->from) {
            const uint16_t *const end = p + (size_t)(u->to - u->from) * 4u;
            if (p + 4 < end) {
                __m128i mid = zero;
                for (p += 4; p < end; p += 4) {
                    mid = _mm_add_epi32(mid, _mm_unpacklo_epi16(_mm_loadl_epi64((const __m128i *)p), zero));
                }
                row = _mm_add_ps(row, _mm_cvtepi32_ps(mid));
            } else {
                p = end;
            }
            row = _mm_add_ps(row, _mm_mul_ps(load_u16x4_f32(p), vlast));
        }
        const float f = y == v->from ? v->first : y == v->to ? v->last : 1.0f;
        all = _mm_add_ps(all, _mm_mul_ps(row, _mm_set1_ps(f)));
    }
    __m128 res = _mm_add_ps(_mm_mul_ps(all, _mm_set1_ps(u->inv * v->inv)), _mm_set1_ps(0.5f));
    _mm_storeu_si128((__m128i *)out, _mm_cvttps_epi32(res));
#elif PGB_ARM64
    float32x4_t all = vdupq_n_f32(0.0f);
    for (int32_t y = v->from; y <= v->to; y++) {
        const uint16_t *p = s16 + ((size_t)y * (size_t)w + (size_t)u->from) * 4u;
        float32x4_t row = vmulq_n_f32(load_u16x4_f32(p), u->first);
        if (u->to > u->from) {
            const uint16_t *const end = p + (size_t)(u->to - u->from) * 4u;
            if (p + 4 < end) {
                uint32x4_t mid = vdupq_n_u32(0u);
                for (p += 4; p < end; p += 4) mid = vaddw_u16(mid, vld1_u16(p));
                row = vaddq_f32(row, vcvtq_f32_u32(mid));
            } else {
                p = end;
            }
            row = vaddq_f32(row, vmulq_n_f32(load_u16x4_f32(p), u->last));
        }
        const float f = y == v->from ? v->first : y == v->to ? v->last : 1.0f;
        all = vaddq_f32(all, vmulq_n_f32(row, f));
    }
    float32x4_t res = vaddq_f32(vmulq_n_f32(all, u->inv * v->inv), vdupq_n_f32(0.5f));
    vst1q_u32(out, vcvtq_u32_f32(res));
#else
    float all[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (int32_t y = v->from; y <= v->to; y++) {
        const uint16_t *p = s16 + ((size_t)y * (size_t)w + (size_t)u->from) * 4u;
        float row[4];
        for (int k = 0; k < 4; k++) row[k] = (float)p[k] * u->first;
        if (u->to > u->from) {
            uint32_t mid[4] = { 0, 0, 0, 0 };
            const uint16_t *const end = p + (size_t)(u->to - u->from) * 4u;
            for (p += 4; p < end; p += 4) for (int k = 0; k < 4; k++) mid[k] += p[k];
            for (int k = 0; k < 4; k++) row[k] += (float)mid[k] + (float)p[k] * u->last;
        }
        const float f = y == v->from ? v->first : y == v->to ? v->last : 1.0f;
        for (int k = 0; k < 4; k++) all[k] += row[k] * f;
    }
    const float inv = u->inv * v->inv;
    for (int k = 0; k < 4; k++) out[k] = (uint32_t)(all[k] * inv + 0.5f);
#endif
}

/* 16.16 fixed point, held within +-`most`: a start and as many steps as a page has pixels add up without overflow */
static inline int64_t fixed16(double v, double most) {
    return (int64_t)llround((v > -most ? (v < most ? v : most) : -most) * 65536.0);
}

static inline void clip_linear_range(int64_t f0, int64_t df, int x0, int64_t lo, int64_t hi, int *xa, int *xb) {
    if (*xa >= *xb) return;
    if (df == 0) {
        if (f0 < lo || f0 > hi) *xa = *xb;
        return;
    }
    int64_t fa = f0 + (int64_t)(*xa - x0) * df;
    int64_t fb = f0 + (int64_t)(*xb - 1 - x0) * df;
    if (df > 0) {
        if (fb < lo || fa > hi) { *xa = *xb; return; }
        if (fa < lo) *xa += (int)((lo - fa + df - 1) / df);
        if (fb > hi) *xb -= (int)((fb - hi + df - 1) / df);
    } else {
        int64_t adf = -df;
        if (fa < lo || fb > hi) { *xa = *xb; return; }
        if (fa > hi) *xa += (int)((fa - hi + adf - 1) / adf);
        if (fb < lo) *xb -= (int)((lo - fb + adf - 1) / adf);
    }
    if (*xa > *xb) *xa = *xb;
}

/* Vertically reduce rows [v->from..v->to] over source X [su0..su0+sw_act) into vbuf[sw_act*4] (float RGBA). */
static void box_vert_reduce_f32(const uint8_t *srgba, int sw, int su0, int sw_act,
                                const box_span *v, float *vbuf,
                                uint8_t *out_or_a, uint8_t *out_and_a) {
    uint8_t or_a = 0u, and_a = 255u;
    const float inv_v = v->inv;
    if (v->from == v->to) {
        const float sf = v->first * inv_v;
        const uint8_t *r0 = srgba + ((size_t)v->from * (size_t)sw + (size_t)su0) * 4u;
        int i = 0;
#if PGB_ARM64
        uint8x16_t vor = vdupq_n_u8(0u), vand = vdupq_n_u8(255u);
        for (; i + 4 <= sw_act; i += 4) {
            uint8x16_t a0 = vld1q_u8(r0 + (size_t)i * 4u);
            vor = vorrq_u8(vor, a0);
            vand = vandq_u8(vand, a0);
            uint16x8_t lo = vmovl_u8(vget_low_u8(a0)), hi = vmovl_u8(vget_high_u8(a0));
            float *dst = vbuf + (size_t)i * 4u;
            vst1q_f32(dst + 0,  vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo))), sf));
            vst1q_f32(dst + 4,  vmulq_n_f32(vcvtq_f32_u32(vmovl_high_u16(lo)), sf));
            vst1q_f32(dst + 8,  vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi))), sf));
            vst1q_f32(dst + 12, vmulq_n_f32(vcvtq_f32_u32(vmovl_high_u16(hi)), sf));
        }
        uint8_t orb[16], andb[16];
        vst1q_u8(orb, vor); vst1q_u8(andb, vand);
        or_a = (uint8_t)(orb[3] | orb[7] | orb[11] | orb[15]);
        and_a = (uint8_t)(andb[3] & andb[7] & andb[11] & andb[15]);
#elif defined(__SSE2__)
        const __m128i zero = _mm_setzero_si128();
        const __m128 vsf = _mm_set1_ps(sf);
        __m128i vor = zero, vand = _mm_set1_epi8(-1);
        for (; i + 4 <= sw_act; i += 4) {
            __m128i a0 = _mm_loadu_si128((const __m128i *)(r0 + (size_t)i * 4u));
            vor = _mm_or_si128(vor, a0);
            vand = _mm_and_si128(vand, a0);
            __m128i lo = _mm_unpacklo_epi8(a0, zero), hi = _mm_unpackhi_epi8(a0, zero);
            float *dst = vbuf + (size_t)i * 4u;
            _mm_storeu_ps(dst + 0,  _mm_mul_ps(_mm_cvtepi32_ps(_mm_unpacklo_epi16(lo, zero)), vsf));
            _mm_storeu_ps(dst + 4,  _mm_mul_ps(_mm_cvtepi32_ps(_mm_unpackhi_epi16(lo, zero)), vsf));
            _mm_storeu_ps(dst + 8,  _mm_mul_ps(_mm_cvtepi32_ps(_mm_unpacklo_epi16(hi, zero)), vsf));
            _mm_storeu_ps(dst + 12, _mm_mul_ps(_mm_cvtepi32_ps(_mm_unpackhi_epi16(hi, zero)), vsf));
        }
        uint8_t orb[16], andb[16];
        _mm_storeu_si128((__m128i *)orb, vor); _mm_storeu_si128((__m128i *)andb, vand);
        or_a = (uint8_t)(orb[3] | orb[7] | orb[11] | orb[15]);
        and_a = (uint8_t)(andb[3] & andb[7] & andb[11] & andb[15]);
#endif
        for (; i < sw_act; i++) {
            const uint8_t *p0 = r0 + (size_t)i * 4u;
            or_a |= p0[3]; and_a &= p0[3];
            float *dst = vbuf + (size_t)i * 4u;
            for (int k = 0; k < 4; k++) dst[k] = (float)p0[k] * sf;
        }
        *out_or_a = or_a;
        *out_and_a = and_a;
        return;
    }
    if (v->to == v->from + 1) {
        const float sf = v->first * inv_v, sl = v->last * inv_v;
        const uint8_t *r0 = srgba + ((size_t)v->from * (size_t)sw + (size_t)su0) * 4u;
        const uint8_t *r1 = r0 + (size_t)sw * 4u;
        int i = 0;
#if PGB_ARM64
        uint8x16_t vor = vdupq_n_u8(0u), vand = vdupq_n_u8(255u);
        for (; i + 4 <= sw_act; i += 4) {
            uint8x16_t a0 = vld1q_u8(r0 + (size_t)i * 4u);
            uint8x16_t a1 = vld1q_u8(r1 + (size_t)i * 4u);
            vor = vorrq_u8(vor, vorrq_u8(a0, a1));
            vand = vandq_u8(vand, vandq_u8(a0, a1));
            uint16x8_t a0_lo = vmovl_u8(vget_low_u8(a0)), a0_hi = vmovl_u8(vget_high_u8(a0));
            uint16x8_t a1_lo = vmovl_u8(vget_low_u8(a1)), a1_hi = vmovl_u8(vget_high_u8(a1));
            float *dst = vbuf + (size_t)i * 4u;
            vst1q_f32(dst + 0,  vmlaq_n_f32(vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(a0_lo))), sf),
                                            vcvtq_f32_u32(vmovl_u16(vget_low_u16(a1_lo))), sl));
            vst1q_f32(dst + 4,  vmlaq_n_f32(vmulq_n_f32(vcvtq_f32_u32(vmovl_high_u16(a0_lo)), sf),
                                            vcvtq_f32_u32(vmovl_high_u16(a1_lo)), sl));
            vst1q_f32(dst + 8,  vmlaq_n_f32(vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(a0_hi))), sf),
                                            vcvtq_f32_u32(vmovl_u16(vget_low_u16(a1_hi))), sl));
            vst1q_f32(dst + 12, vmlaq_n_f32(vmulq_n_f32(vcvtq_f32_u32(vmovl_high_u16(a0_hi)), sf),
                                            vcvtq_f32_u32(vmovl_high_u16(a1_hi)), sl));
        }
        uint8_t orb[16], andb[16];
        vst1q_u8(orb, vor);
        vst1q_u8(andb, vand);
        or_a = (uint8_t)(orb[3] | orb[7] | orb[11] | orb[15]);
        and_a = (uint8_t)(andb[3] & andb[7] & andb[11] & andb[15]);
#elif defined(__SSE2__)
        const __m128i zero = _mm_setzero_si128();
        const __m128 vsf = _mm_set1_ps(sf), vsl = _mm_set1_ps(sl);
        __m128i vor = zero, vand = _mm_set1_epi8(-1);
        for (; i + 4 <= sw_act; i += 4) {
            __m128i a0 = _mm_loadu_si128((const __m128i *)(r0 + (size_t)i * 4u));
            __m128i a1 = _mm_loadu_si128((const __m128i *)(r1 + (size_t)i * 4u));
            vor = _mm_or_si128(vor, _mm_or_si128(a0, a1));
            vand = _mm_and_si128(vand, _mm_and_si128(a0, a1));
            __m128i a0_lo = _mm_unpacklo_epi8(a0, zero), a0_hi = _mm_unpackhi_epi8(a0, zero);
            __m128i a1_lo = _mm_unpacklo_epi8(a1, zero), a1_hi = _mm_unpackhi_epi8(a1, zero);
            float *dst = vbuf + (size_t)i * 4u;
            _mm_storeu_ps(dst + 0,  _mm_add_ps(_mm_mul_ps(_mm_cvtepi32_ps(_mm_unpacklo_epi16(a0_lo, zero)), vsf),
                                               _mm_mul_ps(_mm_cvtepi32_ps(_mm_unpacklo_epi16(a1_lo, zero)), vsl)));
            _mm_storeu_ps(dst + 4,  _mm_add_ps(_mm_mul_ps(_mm_cvtepi32_ps(_mm_unpackhi_epi16(a0_lo, zero)), vsf),
                                               _mm_mul_ps(_mm_cvtepi32_ps(_mm_unpackhi_epi16(a1_lo, zero)), vsl)));
            _mm_storeu_ps(dst + 8,  _mm_add_ps(_mm_mul_ps(_mm_cvtepi32_ps(_mm_unpacklo_epi16(a0_hi, zero)), vsf),
                                               _mm_mul_ps(_mm_cvtepi32_ps(_mm_unpacklo_epi16(a1_hi, zero)), vsl)));
            _mm_storeu_ps(dst + 12, _mm_add_ps(_mm_mul_ps(_mm_cvtepi32_ps(_mm_unpackhi_epi16(a0_hi, zero)), vsf),
                                               _mm_mul_ps(_mm_cvtepi32_ps(_mm_unpackhi_epi16(a1_hi, zero)), vsl)));
        }
        uint8_t orb[16], andb[16];
        _mm_storeu_si128((__m128i *)orb, vor);
        _mm_storeu_si128((__m128i *)andb, vand);
        or_a = (uint8_t)(orb[3] | orb[7] | orb[11] | orb[15]);
        and_a = (uint8_t)(andb[3] & andb[7] & andb[11] & andb[15]);
#endif
        for (; i < sw_act; i++) {
            const uint8_t *p0 = r0 + (size_t)i * 4u, *p1 = r1 + (size_t)i * 4u;
            or_a |= (uint8_t)(p0[3] | p1[3]);
            and_a &= (uint8_t)(p0[3] & p1[3]);
            float *dst = vbuf + (size_t)i * 4u;
            for (int k = 0; k < 4; k++) dst[k] = (float)p0[k] * sf + (float)p1[k] * sl;
        }
        *out_or_a = or_a;
        *out_and_a = and_a;
        return;
    }

    const float wf = v->first, wl = v->last;
    const uint8_t *r0 = srgba + ((size_t)v->from * (size_t)sw + (size_t)su0) * 4u;
    const uint8_t *rl = srgba + ((size_t)v->to * (size_t)sw + (size_t)su0) * 4u;
    const int32_t n_mid = v->to - v->from - 1;
#if PGB_ARM64
    if (n_mid <= 16) {
        const size_t stride_b = (size_t)sw * 4u;
        uint8x16_t vor = vdupq_n_u8(0u), vand = vdupq_n_u8(255u);
        int i = 0;
        for (; i + 4 <= sw_act; i += 4) {
            const uint8_t *p = r0 + (size_t)i * 4u;
            uint8x16_t a0 = vld1q_u8(p);
            vor = vorrq_u8(vor, a0); vand = vandq_u8(vand, a0);
            uint16x8_t mlo = vdupq_n_u16(0u), mhi = vdupq_n_u16(0u);
            const uint8_t *pm = p + stride_b;
            for (int32_t k = 0; k < n_mid; k++, pm += stride_b) {
                uint8x16_t am = vld1q_u8(pm);
                vor = vorrq_u8(vor, am); vand = vandq_u8(vand, am);
                mlo = vaddw_u8(mlo, vget_low_u8(am));
                mhi = vaddw_high_u8(mhi, am);
            }
            uint8x16_t al = vld1q_u8(rl + (size_t)i * 4u);
            vor = vorrq_u8(vor, al); vand = vandq_u8(vand, al);
            uint16x8_t a0_lo = vmovl_u8(vget_low_u8(a0)), a0_hi = vmovl_u8(vget_high_u8(a0));
            uint16x8_t al_lo = vmovl_u8(vget_low_u8(al)), al_hi = vmovl_u8(vget_high_u8(al));
            float *dst = vbuf + (size_t)i * 4u;
            float32x4_t f0 = vmlaq_n_f32(vmlaq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(mlo))), vcvtq_f32_u32(vmovl_u16(vget_low_u16(a0_lo))), wf), vcvtq_f32_u32(vmovl_u16(vget_low_u16(al_lo))), wl);
            float32x4_t f1 = vmlaq_n_f32(vmlaq_n_f32(vcvtq_f32_u32(vmovl_high_u16(mlo)),            vcvtq_f32_u32(vmovl_high_u16(a0_lo)),            wf), vcvtq_f32_u32(vmovl_high_u16(al_lo)),            wl);
            float32x4_t f2 = vmlaq_n_f32(vmlaq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(mhi))), vcvtq_f32_u32(vmovl_u16(vget_low_u16(a0_hi))), wf), vcvtq_f32_u32(vmovl_u16(vget_low_u16(al_hi))), wl);
            float32x4_t f3 = vmlaq_n_f32(vmlaq_n_f32(vcvtq_f32_u32(vmovl_high_u16(mhi)),            vcvtq_f32_u32(vmovl_high_u16(a0_hi)),            wf), vcvtq_f32_u32(vmovl_high_u16(al_hi)),            wl);
            vst1q_f32(dst + 0,  vmulq_n_f32(f0, inv_v));
            vst1q_f32(dst + 4,  vmulq_n_f32(f1, inv_v));
            vst1q_f32(dst + 8,  vmulq_n_f32(f2, inv_v));
            vst1q_f32(dst + 12, vmulq_n_f32(f3, inv_v));
        }
        uint8_t orb[16], andb[16];
        vst1q_u8(orb, vor); vst1q_u8(andb, vand);
        or_a = (uint8_t)(orb[3] | orb[7] | orb[11] | orb[15]);
        and_a = (uint8_t)(andb[3] & andb[7] & andb[11] & andb[15]);
        for (; i < sw_act; i++) {
            const uint8_t *p0 = r0 + (size_t)i * 4u, *pl = rl + (size_t)i * 4u;
            or_a |= (uint8_t)(p0[3] | pl[3]); and_a &= (uint8_t)(p0[3] & pl[3]);
            uint32_t mid[4] = { 0, 0, 0, 0 };
            const uint8_t *pm = p0 + stride_b;
            for (int32_t k = 0; k < n_mid; k++, pm += stride_b) {
                or_a |= pm[3]; and_a &= pm[3];
                for (int c = 0; c < 4; c++) mid[c] += pm[c];
            }
            float *dst = vbuf + (size_t)i * 4u;
            for (int c = 0; c < 4; c++) dst[c] = ((float)p0[c] * wf + (float)mid[c] + (float)pl[c] * wl) * inv_v;
        }
        *out_or_a = or_a;
        *out_and_a = and_a;
        return;
    }
    uint8x16_t vor = vdupq_n_u8(0u), vand = vdupq_n_u8(255u);
    int i = 0;
    for (; i + 4 <= sw_act; i += 4) {
        uint8x16_t a = vld1q_u8(r0 + (size_t)i * 4u);
        vor = vorrq_u8(vor, a);
        vand = vandq_u8(vand, a);
        uint16x8_t lo = vmovl_u8(vget_low_u8(a)), hi = vmovl_u8(vget_high_u8(a));
        float *dst = vbuf + (size_t)i * 4u;
        vst1q_f32(dst + 0,  vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo))), wf));
        vst1q_f32(dst + 4,  vmulq_n_f32(vcvtq_f32_u32(vmovl_high_u16(lo)), wf));
        vst1q_f32(dst + 8,  vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi))), wf));
        vst1q_f32(dst + 12, vmulq_n_f32(vcvtq_f32_u32(vmovl_high_u16(hi)), wf));
    }
    for (; i < sw_act; i++) {
        const uint8_t *p = r0 + (size_t)i * 4u;
        or_a |= p[3]; and_a &= p[3];
        float *dst = vbuf + (size_t)i * 4u;
        for (int k = 0; k < 4; k++) dst[k] = (float)p[k] * wf;
    }
    for (int32_t ry = v->from + 1; ry < v->to; ry++) {
        const uint8_t *rm = srgba + ((size_t)ry * (size_t)sw + (size_t)su0) * 4u;
        int j = 0;
        for (; j + 4 <= sw_act; j += 4) {
            uint8x16_t a = vld1q_u8(rm + (size_t)j * 4u);
            vor = vorrq_u8(vor, a);
            vand = vandq_u8(vand, a);
            uint16x8_t lo = vmovl_u8(vget_low_u8(a)), hi = vmovl_u8(vget_high_u8(a));
            float *dst = vbuf + (size_t)j * 4u;
            vst1q_f32(dst + 0,  vaddq_f32(vld1q_f32(dst + 0),  vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo)))));
            vst1q_f32(dst + 4,  vaddq_f32(vld1q_f32(dst + 4),  vcvtq_f32_u32(vmovl_high_u16(lo))));
            vst1q_f32(dst + 8,  vaddq_f32(vld1q_f32(dst + 8),  vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi)))));
            vst1q_f32(dst + 12, vaddq_f32(vld1q_f32(dst + 12), vcvtq_f32_u32(vmovl_high_u16(hi))));
        }
        for (; j < sw_act; j++) {
            const uint8_t *p = rm + (size_t)j * 4u;
            or_a |= p[3]; and_a &= p[3];
            float *dst = vbuf + (size_t)j * 4u;
            for (int k = 0; k < 4; k++) dst[k] += (float)p[k];
        }
    }
    i = 0;
    for (; i + 4 <= sw_act; i += 4) {
        uint8x16_t a = vld1q_u8(rl + (size_t)i * 4u);
        vor = vorrq_u8(vor, a);
        vand = vandq_u8(vand, a);
        uint16x8_t lo = vmovl_u8(vget_low_u8(a)), hi = vmovl_u8(vget_high_u8(a));
        float *dst = vbuf + (size_t)i * 4u;
        vst1q_f32(dst + 0,  vmulq_n_f32(vmlaq_n_f32(vld1q_f32(dst + 0),  vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo))), wl), inv_v));
        vst1q_f32(dst + 4,  vmulq_n_f32(vmlaq_n_f32(vld1q_f32(dst + 4),  vcvtq_f32_u32(vmovl_high_u16(lo)), wl), inv_v));
        vst1q_f32(dst + 8,  vmulq_n_f32(vmlaq_n_f32(vld1q_f32(dst + 8),  vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi))), wl), inv_v));
        vst1q_f32(dst + 12, vmulq_n_f32(vmlaq_n_f32(vld1q_f32(dst + 12), vcvtq_f32_u32(vmovl_high_u16(hi)), wl), inv_v));
    }
    for (; i < sw_act; i++) {
        const uint8_t *p = rl + (size_t)i * 4u;
        or_a |= p[3]; and_a &= p[3];
        float *dst = vbuf + (size_t)i * 4u;
        for (int k = 0; k < 4; k++) dst[k] = (dst[k] + (float)p[k] * wl) * inv_v;
    }
    uint8_t orb[16], andb[16];
    vst1q_u8(orb, vor);
    vst1q_u8(andb, vand);
    or_a |= (uint8_t)(orb[3] | orb[7] | orb[11] | orb[15]);
    and_a &= (uint8_t)(andb[3] & andb[7] & andb[11] & andb[15]);
#elif defined(__SSE2__)
    const __m128i zero = _mm_setzero_si128();
    const __m128 vwf = _mm_set1_ps(wf), vwl = _mm_set1_ps(wl), vinv = _mm_set1_ps(inv_v);
    if (n_mid <= 16) {
        const size_t stride_b = (size_t)sw * 4u;
        __m128i vor = zero, vand = _mm_set1_epi8(-1);
        int i = 0;
        for (; i + 4 <= sw_act; i += 4) {
            const uint8_t *p = r0 + (size_t)i * 4u;
            __m128i a0 = _mm_loadu_si128((const __m128i *)p);
            vor = _mm_or_si128(vor, a0); vand = _mm_and_si128(vand, a0);
            __m128i mlo = zero, mhi = zero;
            const uint8_t *pm = p + stride_b;
            for (int32_t k = 0; k < n_mid; k++, pm += stride_b) {
                __m128i am = _mm_loadu_si128((const __m128i *)pm);
                vor = _mm_or_si128(vor, am); vand = _mm_and_si128(vand, am);
                mlo = _mm_add_epi16(mlo, _mm_unpacklo_epi8(am, zero));
                mhi = _mm_add_epi16(mhi, _mm_unpackhi_epi8(am, zero));
            }
            __m128i al = _mm_loadu_si128((const __m128i *)(rl + (size_t)i * 4u));
            vor = _mm_or_si128(vor, al); vand = _mm_and_si128(vand, al);
            __m128i a0_lo = _mm_unpacklo_epi8(a0, zero), a0_hi = _mm_unpackhi_epi8(a0, zero);
            __m128i al_lo = _mm_unpacklo_epi8(al, zero), al_hi = _mm_unpackhi_epi8(al, zero);
            float *dst = vbuf + (size_t)i * 4u;
            __m128 f0 = _mm_add_ps(_mm_add_ps(_mm_cvtepi32_ps(_mm_unpacklo_epi16(mlo, zero)), _mm_mul_ps(_mm_cvtepi32_ps(_mm_unpacklo_epi16(a0_lo, zero)), vwf)), _mm_mul_ps(_mm_cvtepi32_ps(_mm_unpacklo_epi16(al_lo, zero)), vwl));
            __m128 f1 = _mm_add_ps(_mm_add_ps(_mm_cvtepi32_ps(_mm_unpackhi_epi16(mlo, zero)), _mm_mul_ps(_mm_cvtepi32_ps(_mm_unpackhi_epi16(a0_lo, zero)), vwf)), _mm_mul_ps(_mm_cvtepi32_ps(_mm_unpackhi_epi16(al_lo, zero)), vwl));
            __m128 f2 = _mm_add_ps(_mm_add_ps(_mm_cvtepi32_ps(_mm_unpacklo_epi16(mhi, zero)), _mm_mul_ps(_mm_cvtepi32_ps(_mm_unpacklo_epi16(a0_hi, zero)), vwf)), _mm_mul_ps(_mm_cvtepi32_ps(_mm_unpacklo_epi16(al_hi, zero)), vwl));
            __m128 f3 = _mm_add_ps(_mm_add_ps(_mm_cvtepi32_ps(_mm_unpackhi_epi16(mhi, zero)), _mm_mul_ps(_mm_cvtepi32_ps(_mm_unpackhi_epi16(a0_hi, zero)), vwf)), _mm_mul_ps(_mm_cvtepi32_ps(_mm_unpackhi_epi16(al_hi, zero)), vwl));
            _mm_storeu_ps(dst + 0,  _mm_mul_ps(f0, vinv));
            _mm_storeu_ps(dst + 4,  _mm_mul_ps(f1, vinv));
            _mm_storeu_ps(dst + 8,  _mm_mul_ps(f2, vinv));
            _mm_storeu_ps(dst + 12, _mm_mul_ps(f3, vinv));
        }
        uint8_t orb[16], andb[16];
        _mm_storeu_si128((__m128i *)orb, vor); _mm_storeu_si128((__m128i *)andb, vand);
        or_a = (uint8_t)(orb[3] | orb[7] | orb[11] | orb[15]);
        and_a = (uint8_t)(andb[3] & andb[7] & andb[11] & andb[15]);
        for (; i < sw_act; i++) {
            const uint8_t *p0 = r0 + (size_t)i * 4u, *pl = rl + (size_t)i * 4u;
            or_a |= (uint8_t)(p0[3] | pl[3]); and_a &= (uint8_t)(p0[3] & pl[3]);
            uint32_t mid[4] = { 0, 0, 0, 0 };
            const uint8_t *pm = p0 + stride_b;
            for (int32_t k = 0; k < n_mid; k++, pm += stride_b) {
                or_a |= pm[3]; and_a &= pm[3];
                for (int c = 0; c < 4; c++) mid[c] += pm[c];
            }
            float *dst = vbuf + (size_t)i * 4u;
            for (int c = 0; c < 4; c++) dst[c] = ((float)p0[c] * wf + (float)mid[c] + (float)pl[c] * wl) * inv_v;
        }
        *out_or_a = or_a;
        *out_and_a = and_a;
        return;
    }
    __m128i vor = zero, vand = _mm_set1_epi8(-1);
    int i = 0;
    for (; i + 4 <= sw_act; i += 4) {
        __m128i a = _mm_loadu_si128((const __m128i *)(r0 + (size_t)i * 4u));
        vor = _mm_or_si128(vor, a);
        vand = _mm_and_si128(vand, a);
        __m128i lo = _mm_unpacklo_epi8(a, zero), hi = _mm_unpackhi_epi8(a, zero);
        float *dst = vbuf + (size_t)i * 4u;
        _mm_storeu_ps(dst + 0,  _mm_mul_ps(_mm_cvtepi32_ps(_mm_unpacklo_epi16(lo, zero)), vwf));
        _mm_storeu_ps(dst + 4,  _mm_mul_ps(_mm_cvtepi32_ps(_mm_unpackhi_epi16(lo, zero)), vwf));
        _mm_storeu_ps(dst + 8,  _mm_mul_ps(_mm_cvtepi32_ps(_mm_unpacklo_epi16(hi, zero)), vwf));
        _mm_storeu_ps(dst + 12, _mm_mul_ps(_mm_cvtepi32_ps(_mm_unpackhi_epi16(hi, zero)), vwf));
    }
    for (; i < sw_act; i++) {
        const uint8_t *p = r0 + (size_t)i * 4u;
        or_a |= p[3]; and_a &= p[3];
        float *dst = vbuf + (size_t)i * 4u;
        for (int k = 0; k < 4; k++) dst[k] = (float)p[k] * wf;
    }
    for (int32_t ry = v->from + 1; ry < v->to; ry++) {
        const uint8_t *rm = srgba + ((size_t)ry * (size_t)sw + (size_t)su0) * 4u;
        int j = 0;
        for (; j + 4 <= sw_act; j += 4) {
            __m128i a = _mm_loadu_si128((const __m128i *)(rm + (size_t)j * 4u));
            vor = _mm_or_si128(vor, a);
            vand = _mm_and_si128(vand, a);
            __m128i lo = _mm_unpacklo_epi8(a, zero), hi = _mm_unpackhi_epi8(a, zero);
            float *dst = vbuf + (size_t)j * 4u;
            _mm_storeu_ps(dst + 0,  _mm_add_ps(_mm_loadu_ps(dst + 0),  _mm_cvtepi32_ps(_mm_unpacklo_epi16(lo, zero))));
            _mm_storeu_ps(dst + 4,  _mm_add_ps(_mm_loadu_ps(dst + 4),  _mm_cvtepi32_ps(_mm_unpackhi_epi16(lo, zero))));
            _mm_storeu_ps(dst + 8,  _mm_add_ps(_mm_loadu_ps(dst + 8),  _mm_cvtepi32_ps(_mm_unpacklo_epi16(hi, zero))));
            _mm_storeu_ps(dst + 12, _mm_add_ps(_mm_loadu_ps(dst + 12), _mm_cvtepi32_ps(_mm_unpackhi_epi16(hi, zero))));
        }
        for (; j < sw_act; j++) {
            const uint8_t *p = rm + (size_t)j * 4u;
            or_a |= p[3]; and_a &= p[3];
            float *dst = vbuf + (size_t)j * 4u;
            for (int k = 0; k < 4; k++) dst[k] += (float)p[k];
        }
    }
    i = 0;
    for (; i + 4 <= sw_act; i += 4) {
        __m128i a = _mm_loadu_si128((const __m128i *)(rl + (size_t)i * 4u));
        vor = _mm_or_si128(vor, a);
        vand = _mm_and_si128(vand, a);
        __m128i lo = _mm_unpacklo_epi8(a, zero), hi = _mm_unpackhi_epi8(a, zero);
        float *dst = vbuf + (size_t)i * 4u;
        _mm_storeu_ps(dst + 0,  _mm_mul_ps(_mm_add_ps(_mm_loadu_ps(dst + 0),  _mm_mul_ps(_mm_cvtepi32_ps(_mm_unpacklo_epi16(lo, zero)), vwl)), vinv));
        _mm_storeu_ps(dst + 4,  _mm_mul_ps(_mm_add_ps(_mm_loadu_ps(dst + 4),  _mm_mul_ps(_mm_cvtepi32_ps(_mm_unpackhi_epi16(lo, zero)), vwl)), vinv));
        _mm_storeu_ps(dst + 8,  _mm_mul_ps(_mm_add_ps(_mm_loadu_ps(dst + 8),  _mm_mul_ps(_mm_cvtepi32_ps(_mm_unpacklo_epi16(hi, zero)), vwl)), vinv));
        _mm_storeu_ps(dst + 12, _mm_mul_ps(_mm_add_ps(_mm_loadu_ps(dst + 12), _mm_mul_ps(_mm_cvtepi32_ps(_mm_unpackhi_epi16(hi, zero)), vwl)), vinv));
    }
    for (; i < sw_act; i++) {
        const uint8_t *p = rl + (size_t)i * 4u;
        or_a |= p[3]; and_a &= p[3];
        float *dst = vbuf + (size_t)i * 4u;
        for (int k = 0; k < 4; k++) dst[k] = (dst[k] + (float)p[k] * wl) * inv_v;
    }
    uint8_t orb[16], andb[16];
    _mm_storeu_si128((__m128i *)orb, vor);
    _mm_storeu_si128((__m128i *)andb, vand);
    or_a |= (uint8_t)(orb[3] | orb[7] | orb[11] | orb[15]);
    and_a &= (uint8_t)(andb[3] & andb[7] & andb[11] & andb[15]);
#else
    (void)n_mid;
    for (int i = 0; i < sw_act; i++) {
        const uint8_t *p = r0 + (size_t)i * 4u;
        or_a |= p[3]; and_a &= p[3];
        float *dst = vbuf + (size_t)i * 4u;
        for (int k = 0; k < 4; k++) dst[k] = (float)p[k] * wf;
    }
    for (int32_t ry = v->from + 1; ry < v->to; ry++) {
        const uint8_t *rm = srgba + ((size_t)ry * (size_t)sw + (size_t)su0) * 4u;
        for (int i = 0; i < sw_act; i++) {
            const uint8_t *p = rm + (size_t)i * 4u;
            or_a |= p[3]; and_a &= p[3];
            float *dst = vbuf + (size_t)i * 4u;
            for (int k = 0; k < 4; k++) dst[k] += (float)p[k];
        }
    }
    for (int i = 0; i < sw_act; i++) {
        const uint8_t *p = rl + (size_t)i * 4u;
        or_a |= p[3]; and_a &= p[3];
        float *dst = vbuf + (size_t)i * 4u;
        for (int k = 0; k < 4; k++) dst[k] = (dst[k] + (float)p[k] * wl) * inv_v;
    }
#endif
    *out_or_a = or_a;
    *out_and_a = and_a;
}

/* Reduce horizontally from 1D float buffer vbuf[0..sw_act) across [at->from..at->to] to packed RGBA8. */
static inline uint32_t box_horiz_f32_to_u32(const float *vbuf, int su0, const box_span *at) {
    const float *vp = vbuf + (size_t)(at->from - su0) * 4u;
#if defined(__SSE2__)
    const __m128i zero = _mm_setzero_si128();
    __m128 acc;
    if (at->from == at->to) {
        acc = _mm_mul_ps(_mm_loadu_ps(vp), _mm_set1_ps(at->first * at->inv));
    } else {
        acc = _mm_mul_ps(_mm_loadu_ps(vp), _mm_set1_ps(at->first));
        const float *end = vp + (size_t)(at->to - at->from) * 4u;
        for (const float *q = vp + 4; q < end; q += 4) acc = _mm_add_ps(acc, _mm_loadu_ps(q));
        acc = _mm_add_ps(acc, _mm_mul_ps(_mm_loadu_ps(end), _mm_set1_ps(at->last)));
        acc = _mm_mul_ps(acc, _mm_set1_ps(at->inv));
    }
    __m128i i32 = _mm_cvttps_epi32(_mm_add_ps(acc, _mm_set1_ps(0.5f)));
    return (uint32_t)_mm_cvtsi128_si32(_mm_packus_epi16(_mm_packs_epi32(i32, zero), zero));
#elif PGB_ARM64
    float32x4_t acc;
    if (at->from == at->to) {
        acc = vmulq_n_f32(vld1q_f32(vp), at->first * at->inv);
    } else {
        acc = vmulq_n_f32(vld1q_f32(vp), at->first);
        const float *end = vp + (size_t)(at->to - at->from) * 4u;
        for (const float *q = vp + 4; q < end; q += 4) acc = vaddq_f32(acc, vld1q_f32(q));
        acc = vmlaq_n_f32(acc, vld1q_f32(end), at->last);
        acc = vmulq_n_f32(acc, at->inv);
    }
    uint32x4_t u32 = vcvtq_u32_f32(vaddq_f32(acc, vdupq_n_f32(0.5f)));
    uint16x4_t u16 = vqmovn_u32(u32);
    uint8x8_t u8 = vqmovn_u16(vcombine_u16(u16, u16));
    return vget_lane_u32(vreinterpret_u32_u8(u8), 0);
#else
    float acc[4];
    if (at->from == at->to) {
        const float sc = at->first * at->inv;
        for (int k = 0; k < 4; k++) acc[k] = vp[k] * sc;
    } else {
        for (int k = 0; k < 4; k++) acc[k] = vp[k] * at->first;
        const float *end = vp + (size_t)(at->to - at->from) * 4u;
        for (const float *q = vp + 4; q < end; q += 4) for (int k = 0; k < 4; k++) acc[k] += q[k];
        for (int k = 0; k < 4; k++) acc[k] = (acc[k] + end[k] * at->last) * at->inv;
    }
    uint32_t out = 0u;
    for (int k = 0; k < 4; k++) {
        int v = (int)(acc[k] + 0.5f);
        if (v < 0) v = 0; else if (v > 255) v = 255;
        out |= (uint32_t)v << (k * 8);
    }
    return out;
#endif
}

static inline uint32_t scaled_u32(uint32_t px, double by) {
    if (by == 1.0) return px;
    uint32_t out = 0u;
    for (int k = 0; k < 32; k += 8) out |= (uint32_t)PGB_MIN(((px >> k) & 255u) * by + 0.5, 255.0) << k;
    return out;
}

/* Blend a single 8-bit premultiplied RGBA sample with optional masks/alpha and blend mode onto dst[4]. */
static inline void comp_surf_put_u32(uint8_t *dst_px, uint32_t rgba_u32, bool no_masks, uint32_t alpha_u8,
                                     const uint8_t *crow, int cx, const uint8_t *mrow, int x, pgb_blend_mode bm) {
    uint32_t sa = rgba_u32 >> 24;
    if (sa == 0u) return;
    if (PGB_LIKELY(no_masks && bm == PGB_BM_NORMAL)) {
        if (sa == 255u) {
            memcpy(dst_px, &rgba_u32, 4);
        } else {
            over_premul(dst_px, (uint8_t)(rgba_u32 & 255u), (uint8_t)((rgba_u32 >> 8) & 255u),
                        (uint8_t)((rgba_u32 >> 16) & 255u), (uint8_t)sa);
        }
        return;
    }
    uint32_t sr = rgba_u32 & 255u;
    uint32_t sg = (rgba_u32 >> 8) & 255u;
    uint32_t sb = (rgba_u32 >> 16) & 255u;
    if (!no_masks) {
        uint32_t scale = alpha_u8;
        if (crow) { uint32_t t = scale * crow[cx] + 128u; scale = (t + (t >> 8)) >> 8; }
        if (mrow) { uint32_t t = scale * mrow[x] + 128u; scale = (t + (t >> 8)) >> 8; }
        if (scale == 0u) return;
        if (scale < 255u) {
            uint32_t tr = sr * scale + 128u; sr = (tr + (tr >> 8)) >> 8;
            uint32_t tg = sg * scale + 128u; sg = (tg + (tg >> 8)) >> 8;
            uint32_t tb = sb * scale + 128u; sb = (tb + (tb >> 8)) >> 8;
            uint32_t ta = sa * scale + 128u; sa = (ta + (ta >> 8)) >> 8;
            if (sa == 0u) return;
        }
    }
    if (bm == PGB_BM_NORMAL) over_premul(dst_px, (uint8_t)sr, (uint8_t)sg, (uint8_t)sb, (uint8_t)sa);
    else pgb_composite_pixel_premul(dst_px, (uint8_t)sr, (uint8_t)sg, (uint8_t)sb, (uint8_t)sa, bm);
}

#if defined(__SSE2__) || PGB_ARM64
/* `n` pixels of a texture, from fx, fy on, each the mean of n2 points of it (1, 4, 9 or 16) that lie wholly within: the same as
 * sample_bilinear gives, one after the other */
static void sample_row(const uint8_t *src, int sw, bool near, int64_t fx, int64_t fy, int64_t fdx, int64_t fdy,
                       const int64_t *ss_x, const int64_t *ss_y, int n2, int n, uint32_t *out) {
#if defined(__SSE2__)
    /* With 32768 less, what goes in 16 bits is signed: 256 times that, for each point, is given back at the end */
    const __m128i zero = _mm_setzero_si128(), top = _mm_set1_epi16((short)0x8000), back = _mm_set1_epi32(n2 * (32768 * 256 + 32768));
#endif
    const size_t line = (size_t)sw * 4u;
    int i = 0;
    (void)near;
#if PGB_AVX2
    /* Four points at a time, all of one pixel or each of its own. `near`: the numbers fit in 32 bits */
    if (near && n2 != 9) {
        const long long *const above = (const long long *)(const void *)src, *const under = (const long long *)(const void *)(src + line);
        const __m128i width = _mm_set1_epi32(sw), low = _mm_set1_epi32(255);
        const __m256i back4 = _mm256_set1_epi32(n2 == 1 ? PGB_QUAD_LESS + 32768 : 2 * (PGB_QUAD_LESS + 32768)); /* half of the four of each vector */
#define QUAD(x, y, s02, s13) do { \
            const __m128i at_ = _mm_add_epi32(_mm_mullo_epi32(_mm_srli_epi32(y, 16), width), _mm_srli_epi32(x, 16)); \
            pgb_quad_mix(_mm256_i32gather_epi64(above, at_, 4), _mm256_i32gather_epi64(under, at_, 4), \
                         _mm_and_si128(_mm_srli_epi32(x, 8), low), _mm_and_si128(_mm_srli_epi32(y, 8), low), &s02, &s13); \
        } while (0)
        if (n2 == 1) {
            const __m128i by_x = _mm_set1_epi32((int)(uint32_t)(4 * fdx)), by_y = _mm_set1_epi32((int)(uint32_t)(4 * fdy));
            __m128i x = _mm_setr_epi32((int)fx, (int)(fx + fdx), (int)(uint32_t)(fx + 2 * fdx), (int)(uint32_t)(fx + 3 * fdx));
            __m128i y = _mm_setr_epi32((int)fy, (int)(fy + fdy), (int)(uint32_t)(fy + 2 * fdy), (int)(uint32_t)(fy + 3 * fdy));
            for (; i + 4 <= n; i += 4, x = _mm_add_epi32(x, by_x), y = _mm_add_epi32(y, by_y)) {
                __m256i a, b;
                QUAD(x, y, a, b);
                a = _mm256_packs_epi32(_mm256_srli_epi32(_mm256_add_epi32(a, back4), 16), _mm256_srli_epi32(_mm256_add_epi32(b, back4), 16));
                a = _mm256_permute4x64_epi64(_mm256_packus_epi16(a, a), 0x08);
                _mm_storeu_si128((__m128i *)(void *)(out + i), _mm256_castsi256_si128(a));
            }
        } else {
            const int quads = n2 / 4;
            __m128i x[4], y[4];
            for (int q = 0; q < quads; q++) {
                x[q] = _mm_setr_epi32((int)(fx + ss_x[q * 4]), (int)(fx + ss_x[q * 4 + 1]), (int)(fx + ss_x[q * 4 + 2]), (int)(fx + ss_x[q * 4 + 3]));
                y[q] = _mm_setr_epi32((int)(fy + ss_y[q * 4]), (int)(fy + ss_y[q * 4 + 1]), (int)(fy + ss_y[q * 4 + 2]), (int)(fy + ss_y[q * 4 + 3]));
            }
            const __m128i by_x = _mm_set1_epi32((int)fdx), by_y = _mm_set1_epi32((int)fdy);
            for (; i < n; i++) {
                __m256i sum = _mm256_setzero_si256();
                for (int q = 0; q < quads; q++) {
                    __m256i a, b;
                    QUAD(x[q], y[q], a, b);
                    sum = _mm256_add_epi32(sum, _mm256_add_epi32(_mm256_add_epi32(a, b), back4));
                    x[q] = _mm_add_epi32(x[q], by_x);
                    y[q] = _mm_add_epi32(y[q], by_y);
                }
                const __m128i s = _mm_srli_epi32(_mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1)), n2 == 4 ? 18 : 20);
                const __m128i t = _mm_packs_epi32(s, s);
                out[i] = (uint32_t)_mm_cvtsi128_si32(_mm_packus_epi16(t, t));
            }
        }
#undef QUAD
        fx += i * fdx;
        fy += i * fdy;
    }
#endif
    for (; i < n; i++, fx += fdx, fy += fdy) {
#if defined(__SSE2__)
        __m128i sum = back;
        for (int k = 0; k < n2; k++) {
            const int64_t x = fx + ss_x[k], y = fy + ss_y[k];
            const uint8_t *const p = src + (size_t)(y >> 16) * line + (size_t)(x >> 16) * 4u;
            const int tx = (int)((x >> 8) & 255), ty = (int)((y >> 8) & 255);
            const __m128i a = _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i *)p), zero);
            const __m128i b = _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i *)(p + line)), zero);
            const __m128i v = _mm_xor_si128(_mm_add_epi16(_mm_mullo_epi16(a, _mm_set1_epi16((short)(256 - ty))),
                                                          _mm_mullo_epi16(b, _mm_set1_epi16((short)ty))), top);
            sum = _mm_add_epi32(sum, _mm_madd_epi16(_mm_unpacklo_epi16(v, _mm_srli_si128(v, 8)), _mm_set1_epi32((tx << 16) | (256 - tx))));
        }
        __m128i t = _mm_packs_epi32(_mm_srli_epi32(sum, 16), zero);
        t = n2 == 4 ? _mm_srli_epi16(t, 2) : n2 == 9 ? _mm_mulhi_epu16(t, _mm_set1_epi16(7282)) : n2 == 16 ? _mm_srli_epi16(t, 4) : t;
        out[i] = (uint32_t)_mm_cvtsi128_si32(_mm_packus_epi16(t, zero));
#else
        uint32x4_t sum = vdupq_n_u32((uint32_t)n2 * 32768u);
        for (int k = 0; k < n2; k++) {
            const int64_t x = fx + ss_x[k], y = fy + ss_y[k];
            const uint8_t *const p = src + (size_t)(y >> 16) * line + (size_t)(x >> 16) * 4u;
            const uint32_t tx = (uint32_t)((x >> 8) & 255), ty = (uint32_t)((y >> 8) & 255);
            const uint16x8_t v = vmlaq_n_u16(vmulq_n_u16(vmovl_u8(vld1_u8(p)), (uint16_t)(256u - ty)), vmovl_u8(vld1_u8(p + line)), (uint16_t)ty);
            sum = vmlal_n_u16(vmlal_n_u16(sum, vget_low_u16(v), (uint16_t)(256u - tx)), vget_high_u16(v), (uint16_t)tx);
        }
        uint16x4_t t = vshrn_n_u32(sum, 16);
        t = n2 == 4 ? vshr_n_u16(t, 2) : n2 == 9 ? vshrn_n_u32(vmull_n_u16(t, 7282), 16) : n2 == 16 ? vshr_n_u16(t, 4) : t;
        out[i] = vget_lane_u32(vreinterpret_u32_u8(vmovn_u16(vcombine_u16(t, t))), 0);
#endif
    }
}
#endif

/* Bilinear edge fallback for boundary columns [xa..xb) outside strict interior [0..sw-2]. */
static void comp_surf_bilerp_edge_span(uint8_t *drow, const uint8_t *srgba, int sw, int sh, bool image,
                                       int xa, int xb, int64_t fx_cur, int64_t fdx, int64_t fy_cur,
                                       bool no_masks, uint32_t alpha_u8, const uint8_t *crow, int rcx0,
                                       const uint8_t *mrow, pgb_blend_mode bm) {
    for (int x = xa; x < xb; x++, fx_cur += fdx) {
        if (crow && crow[x - rcx0] == 0u) continue;
        if (mrow && mrow[x] == 0u) continue;
        uint32_t px[4];
        if (!sample_bilinear(srgba, sw, sh, image, fx_cur, fy_cur, px)) continue;
        uint32_t sr = (px[0] + 32768u) >> 16;
        uint32_t sg = (px[1] + 32768u) >> 16;
        uint32_t sb = (px[2] + 32768u) >> 16;
        uint32_t sa = (px[3] + 32768u) >> 16;
        if (sa == 0u) continue;
        uint32_t u = sr | (sg << 8) | (sb << 16) | (sa << 24);
        comp_surf_put_u32(drow + (size_t)x * 4u, u, no_masks, alpha_u8, crow, x - rcx0, mrow, x, bm);
    }
}

/* The first stretch of a row of clip that lets everything through, from the first pixel that does: [*from, *to) */
static void clip_whole_run(const uint8_t *row, int x0, int x1, int *from, int *to) {
    int a = x0;
    while (a < x1 && row[a] != 255u) a++;
    int b = a;
    for (; b + 8 <= x1; b += 8) {
        uint64_t q;
        memcpy(&q, row + b, 8);
        if (q != UINT64_MAX) break;
    }
    while (b < x1 && row[b] == 255u) b++;
    *from = a;
    *to = b;
}

/* How much of a pixel lies where some s is positive: s is what it is at its middle, and grows by a and c along its sides */
static double half_plane(double s, double a, double c) {
    a = fabs(a); c = fabs(c);
    const double far = 0.5 * (a + c), near = 0.5 * fabs(a - c), at = fabs(s);
    if (at >= far) return s > 0.0 ? 1.0 : 0.0;
    const double less = at <= near ? 0.5 - at / PGB_MAX(a, c) : (far - at) * (far - at) / (2.0 * a * c);
    return s > 0.0 ? 1.0 - less : less;
}

/* An image that is neither upright nor turned: how much of a pixel it takes, whose middle is at 16.16 (fx, fy) from that of
 * its first sample. `clip` is what the clip leaves of the pixel, which is applied later: it usually goes along the border of
 * the image, and then what is in both is the lesser of the two and not their product */
static double slant_cover(const comp_surf_ctx *c, int64_t fx, int64_t fy, uint8_t clip) {
    const pgb_mat *const m = &c->dst_to_src;
    const double u = (double)(fx + 32768) / 65536.0, v = (double)(fy + 32768) / 65536.0;
    double at[4] = { half_plane(v, m->b, m->d), half_plane(u - c->src->w, m->a, m->c),
                     half_plane(v - c->src->h, m->b, m->d), half_plane(u, m->a, m->c) };
    const uint8_t joins = c->src->joins;
    if (joins) {
        if ((joins & 1u) && at[0] > 0.0) at[0] = 1.0;
        if ((joins & 2u) && at[1] < 1.0) at[1] = 0.0;
        if ((joins & 4u) && at[2] < 1.0) at[2] = 0.0;
        if ((joins & 8u) && at[3] > 0.0) at[3] = 1.0;
    }
    const double part = PGB_MAX(at[3] - at[1], 0.0) * PGB_MAX(at[0] - at[2], 0.0);
    return clip == 0u || clip == 255u ? part : PGB_MIN(part * 255.0 / clip, 1.0);
}

/* Half of a pixel, in the samples of the surface, 16.16 */
static inline int64_t slant_reach(double a, double c) { return (int64_t)ceil((fabs(a) + fabs(c)) * 32768.0); }

static void comp_surf_task(int tile_idx, int wid, void *v) {
    (void)wid;
    comp_surf_ctx *c = (comp_surf_ctx *)v;
    int rows = 16;
    int ty0 = c->y0 + tile_idx * rows;
    int ty1 = ty0 + rows;
    if (ty1 > c->y1) ty1 = c->y1;

    int sw = c->src->w, sh = c->src->h;
    int dw = c->dst->w;
    const uint8_t *srgba = c->src->rgba;
    uint8_t *drgba = c->dst->rgba;
    const uint8_t *dclip = c->dst->clip;
    const uint8_t *smask = c->smask;
    pgb_mat m = c->dst_to_src;
    float alpha = c->alpha;
    pgb_blend_mode bm = c->bm;

    const bool image = c->src->is_image && !(c->src->by_area && c->boxes);
    const bool upright = c->upright;
    const bool turned = c->turned;
    const bool boxes = c->boxes;
    const bool is_ident = c->is_ident;
    const box_span *x_spans = c->x_spans;
    const double shrink = sqrt(fabs(m.a * m.d - m.b * m.c));
    const int nss = shrink <= 1.05 ? 1 : shrink >= 3.0 ? 4 : pgb_iceil(shrink);
    const int n2 = nss * nss;
    const uint32_t alpha_u8 = (uint32_t)(alpha * 255.0f + 0.5f);

    const int64_t fdx = fixed16(m.a, 0x1p28);
    const int64_t fdy = fixed16(m.b, 0x1p28);
    const int64_t x_end = ((int64_t)sw << 16) - 32768;
    const int64_t y_end = ((int64_t)sh << 16) - 32768;
    int64_t ss_x[16], ss_y[16];
    int64_t min_sx = 0, max_sx = 0, min_sy = 0, max_sy = 0;
    for (int k = 0; k < n2; k++) {
        double ox = ((double)(k % nss) + 0.5) / nss - 0.5, oy = ((double)(k / nss) + 0.5) / nss - 0.5;
        ss_x[k] = fixed16(m.a * ox + m.c * oy, 0x1p28);
        ss_y[k] = fixed16(m.b * ox + m.d * oy, 0x1p28);
        if (k == 0 || ss_x[k] < min_sx) min_sx = ss_x[k];
        if (k == 0 || ss_x[k] > max_sx) max_sx = ss_x[k];
        if (k == 0 || ss_y[k] < min_sy) min_sy = ss_y[k];
        if (k == 0 || ss_y[k] > max_sy) max_sy = ss_y[k];
    }
    const bool slant = c->src->is_image && !upright && !turned;
    const int64_t reach_x = slant ? slant_reach(m.a, m.c) : 0, reach_y = slant ? slant_reach(m.b, m.d) : 0;
    const int64_t outer_lo_x = image ? -32768 - reach_x : (-65536 - max_sx);
    const int64_t outer_hi_x = image ? (x_end - 1 + reach_x) : (((int64_t)sw << 16) - 1 - min_sx);
    const int64_t outer_lo_y = image ? -32768 - reach_y : (-65536 - max_sy);
    const int64_t outer_hi_y = image ? (y_end - 1 + reach_y) : (((int64_t)sh << 16) - 1 - min_sy);

    /* Reusable per-tile 1D intermediate buffers (zero per-row heap allocations) */
    float vbuf_stk[1024 * 4];
    float *vbuf_heap = NULL;
    int vbuf_cap = 0;
    uint16_t vrow_stk[1024 * 4];
    uint16_t *vrow_heap = NULL;
    int vrow_cap = 0;

    /* Reusable previous destination row for opaque 1-row sharp upscaling inside this tile */
    int prev_ry = -1, prev_xa = 0, prev_xb = 0;
    const uint8_t *prev_drow = NULL;

    for (int y = ty0; y < ty1; y++) {
        uint8_t *drow = drgba + (size_t)y * (size_t)dw * 4u;
        int rcx0 = 0, rcx1 = dw;
        const uint8_t *const clip_row = pgb_surf_clip_row(c->dst, y, &rcx0, &rcx1);
        if (dclip && !clip_row) continue;
        int cut[4] = { clip_row ? PGB_MAX(c->x0, rcx0) : c->x0, 0, 0, clip_row ? PGB_MIN(c->x1, rcx1) : c->x1 };
        if (cut[0] >= cut[3]) continue;
        /* What the clip leaves whole is drawn as if there were none, between its two edges */
        if (clip_row) {
            clip_whole_run(clip_row, cut[0] - rcx0, cut[3] - rcx0, &cut[1], &cut[2]);
            cut[1] += rcx0;
            cut[2] += rcx0;
        }
        else cut[1] = cut[0], cut[2] = cut[3];
        if (clip_row && cut[2] - cut[1] < 32) cut[1] = cut[2] = cut[3];
        for (int part_of_row = 0; part_of_row < 3; part_of_row++) {
        const int row_x0 = cut[part_of_row], row_x1 = cut[part_of_row + 1];
        const uint8_t *const crow = part_of_row == 1 ? NULL : clip_row;
        if (row_x0 >= row_x1) continue;
        const uint8_t *mrow = smask ? (smask + (size_t)y * (size_t)dw) : NULL;
        const bool no_masks = (!crow && !mrow && alpha_u8 == 255u);
        const bool fast_norm_nomask = (no_masks && bm == PGB_BM_NORMAL);

        if (is_ident) {
            const uint8_t *srow = srgba + (size_t)y * (size_t)sw * 4u;
            const uint8_t *map = c->src->drawn ? c->src->drawn + (size_t)y * (((size_t)sw + PGB_DRAWN_PX - 1u) / PGB_DRAWN_PX) : NULL;
            if (PGB_LIKELY(bm == PGB_BM_NORMAL && alpha >= 0.999f && !crow && !mrow)) {
                for (int x = row_x0; x < row_x1;) {
                    /* A stretch of blocks with something drawn */
                    if (map) while (x < row_x1 && !map[x / PGB_DRAWN_PX]) x = (x / PGB_DRAWN_PX + 1) * PGB_DRAWN_PX;
                    else x = next_drawn(srow, x, row_x1);
                    if (x >= row_x1) break;
                    int to = map ? (x / PGB_DRAWN_PX + 1) * PGB_DRAWN_PX : x + PGB_DRAWN_PX;
                    while (map && to < row_x1 && map[to / PGB_DRAWN_PX]) to += PGB_DRAWN_PX;
                    to = PGB_MIN(to, row_x1);
                    over_row(drow + x * 4, srow + x * 4, to - x);
                    x = to;
                }
                continue;
            }
            blend_row(drow + (size_t)row_x0 * 4u, srow + (size_t)row_x0 * 4u, crow ? crow + (row_x0 - rcx0) : NULL,
                      mrow ? mrow + row_x0 : NULL, alpha_u8, row_x1 - row_x0, bm);
            continue;
        }

        double py = (double)y + 0.5;
        double bx = m.c * py + m.e + m.a * ((double)c->x0 + 0.5) - 0.5;
        double by = m.d * py + m.f + m.b * ((double)c->x0 + 0.5) - 0.5;
        int64_t fx_base = fixed16(bx, 0x1p44);
        int64_t fy_base = fixed16(by, 0x1p44);

        /* One sample per pixel, and right on it: nothing to interpolate */
        if (!boxes && nss == 1 && fdx == 65536 && fdy == 0 && (((fx_base + 128) | (fy_base + 128)) & 0xff00) == 0) {
            const int64_t sx0 = (fx_base + 128) >> 16, sy = (fy_base + 128) >> 16;
            if (sy < 0 || sy >= sh) continue;
            const int64_t shift = sx0 - c->x0;
            const int xa = shift < 0 && row_x0 < -shift ? (int)PGB_MIN(-shift, (int64_t)row_x1) : row_x0;
            const int xb = (int)PGB_MIN((int64_t)row_x1, (int64_t)sw - shift);
            const uint8_t *srow = srgba + (size_t)sy * (size_t)sw * 4u + shift * 4;
            if (PGB_LIKELY(fast_norm_nomask)) {
                for (int x = xa; x < xb;) {
                    x = next_drawn(srow, x, xb);
                    if (x >= xb) break;
                    int to = PGB_MIN(x + PGB_DRAWN_PX, xb);
                    over_row(drow + (size_t)x * 4u, srow + (size_t)x * 4u, to - x);
                    x = to;
                }
                continue;
            }
            if (xa < xb) blend_row(drow + (size_t)xa * 4u, srow + (ptrdiff_t)xa * 4, crow ? crow + (xa - rcx0) : NULL,
                                   mrow ? mrow + xa : NULL, alpha_u8, xb - xa, bm);
            continue;
        }

        if (boxes) {
            const box_span row_span = turned ? box_span_on(c->src, false, m.c * py + m.e, fabs(m.c) * 0.5)
                                             : box_span_on(c->src, true, m.d * py + m.f, fabs(m.d) * 0.5);
            if (row_span.to < row_span.from) continue;

            if (upright && x_spans) {
                const int xa = PGB_MAX(row_x0, c->x_spans_dx0);
                const int xb = PGB_MIN(row_x1, c->x_spans_dx1);
                if (xa >= xb) continue;

                /* Fast single-row upright box (sharp enlargement and 1-row horizontal scaling) */
                if (row_span.from == row_span.to && fast_norm_nomask && image) {
                    if (row_span.from == prev_ry && prev_drow && xa == prev_xa && xb == prev_xb) {
                        memcpy(drow + (size_t)xa * 4u, prev_drow + (size_t)xa * 4u, (size_t)(xb - xa) * 4u);
                        continue;
                    }
                    const uint8_t *srow = srgba + (size_t)row_span.from * (size_t)sw * 4u;
                    bool row_opaque = true;
                    for (int x = xa; x < xb;) {
                        const box_span *at = &x_spans[x - c->x0];
                        if (at->to < at->from) { row_opaque = false; x++; continue; }
                        if (at->from == at->to) {
                            const int32_t sx = at->from;
                            int xe = x + 1;
                            while (xe < xb && x_spans[xe - c->x0].from == sx && x_spans[xe - c->x0].to == sx) xe++;
                            const uint8_t *p = srow + (size_t)sx * 4u;
                            if (p[3] == 255u) {
                                uint32_t px32;
                                memcpy(&px32, p, 4);
                                for (int k = x; k < xe; k++) memcpy(drow + (size_t)k * 4u, &px32, 4);
                            } else if (p[3] == 0u) {
                                row_opaque = false;
                            } else {
                                row_opaque = false;
                                for (int k = x; k < xe; k++) over_premul(drow + (size_t)k * 4u, p[0], p[1], p[2], p[3]);
                            }
                            x = xe;
                        } else if (at->to == at->from + 1) {
                            const uint8_t *p0 = srow + (size_t)at->from * 4u;
                            const uint8_t *p1 = p0 + 4;
                            const float sc = at->inv * row_span.inv * row_span.first;
                            const float w0 = at->first * sc, w1 = at->last * sc;
                            uint32_t r = (uint32_t)((float)p0[0] * w0 + (float)p1[0] * w1 + 0.5f);
                            uint32_t g = (uint32_t)((float)p0[1] * w0 + (float)p1[1] * w1 + 0.5f);
                            uint32_t b = (uint32_t)((float)p0[2] * w0 + (float)p1[2] * w1 + 0.5f);
                            uint32_t a = (uint32_t)((float)p0[3] * w0 + (float)p1[3] * w1 + 0.5f);
                            if (a >= 255u) {
                                uint32_t u = PGB_MIN(r, 255u) | (PGB_MIN(g, 255u) << 8) | (PGB_MIN(b, 255u) << 16) | (255u << 24);
                                memcpy(drow + (size_t)x * 4u, &u, 4);
                            } else {
                                row_opaque = false;
                                if (a != 0u) over_premul(drow + (size_t)x * 4u, (uint8_t)PGB_MIN(r, 255u),
                                                         (uint8_t)PGB_MIN(g, 255u), (uint8_t)PGB_MIN(b, 255u), (uint8_t)a);
                            }
                            x++;
                        } else {
                            uint32_t px[4];
                            sample_box(srgba, sw, at, &row_span, px);
                            if (px[3] == 255u) {
                                uint32_t u = px[0] | (px[1] << 8) | (px[2] << 16) | (255u << 24);
                                memcpy(drow + (size_t)x * 4u, &u, 4);
                            } else {
                                row_opaque = false;
                                if (px[3] != 0u) over_premul(drow + (size_t)x * 4u, (uint8_t)px[0], (uint8_t)px[1], (uint8_t)px[2], (uint8_t)px[3]);
                            }
                            x++;
                        }
                    }
                    if (row_opaque) {
                        prev_ry = row_span.from;
                        prev_drow = drow;
                        prev_xa = xa;
                        prev_xb = xb;
                    }
                    continue;
                }

                /* Separable 1D vertical pre-blend for multi-row upright box scaling */
                const int su0 = c->x_spans_su0, su1 = c->x_spans_su1;
                const int sw_act = su1 - su0 + 1;
                if (row_span.to > row_span.from && sw_act > 0 && sw_act <= 8192) {
                    float *vbuf = sw_act <= 1024 ? vbuf_stk : vbuf_heap;
                    if (sw_act > 1024 && sw_act > vbuf_cap) {
                        float *nb = (float *)realloc(vbuf_heap, (size_t)sw_act * 4u * sizeof(float));
                        if (nb) { vbuf_heap = nb; vbuf_cap = sw_act; vbuf = nb; }
                        else vbuf = NULL;
                    }
                    if (vbuf) {
                        uint8_t or_a = 0u, and_a = 255u;
                        box_vert_reduce_f32(srgba, sw, su0, sw_act, &row_span, vbuf, &or_a, &and_a);
                        if (or_a == 0u) continue;
                        if (fast_norm_nomask && image && and_a == 255u) {
                            for (int x = xa; x < xb;) {
                                const box_span *at = &x_spans[x - c->x0];
                                if (at->to < at->from) { x++; continue; }
                                uint32_t u = box_horiz_f32_to_u32(vbuf, su0, at);
                                if (at->from == at->to) {
                                    const int32_t sx = at->from;
                                    int xe = x + 1;
                                    while (xe < xb && x_spans[xe - c->x0].from == sx && x_spans[xe - c->x0].to == sx) xe++;
                                    for (int k = x; k < xe; k++) memcpy(drow + (size_t)k * 4u, &u, 4);
                                    x = xe;
                                } else {
                                    memcpy(drow + (size_t)x * 4u, &u, 4);
                                    x++;
                                }
                            }
                        } else {
                            for (int x0 = xa; x0 < xb; x0 += 256) {
                                uint32_t part[256];
                                const int n = PGB_MIN(256, xb - x0);
                                for (int i = 0; i < n; i++) {
                                    const box_span *at = &x_spans[x0 + i - c->x0];
                                    const bool hidden = (crow && crow[x0 + i - rcx0] == 0u) || (mrow && mrow[x0 + i] == 0u) || at->to < at->from;
                                    part[i] = hidden ? 0u : box_horiz_f32_to_u32(vbuf, su0, at);
                                    if (crow && c->src->by_area && part[i] != 0u) {
                                        part[i] = scaled_u32(part[i], stencil_in_clip(at, &row_span, crow[x0 + i - rcx0]));
                                    }
                                }
                                blend_row(drow + (size_t)x0 * 4u, (const uint8_t *)part, crow ? crow + (x0 - rcx0) : NULL,
                                          mrow ? mrow + x0 : NULL, alpha_u8, n, bm);
                            }
                        }
                        continue;
                    }
                }
            }

            /* General box fallback (turned, very wide sw_act, or single-row non-fast-path) */
            const int xa = x_spans ? PGB_MAX(row_x0, c->x_spans_dx0) : row_x0;
            const int xb = x_spans ? PGB_MIN(row_x1, c->x_spans_dx1) : row_x1;
            for (int x = xa; x < xb; x++) {
                if (crow && crow[x - rcx0] == 0u) continue;
                if (mrow && mrow[x] == 0u) continue;
                box_span at_loc;
                const box_span *at = x_spans ? &x_spans[x - c->x0] : NULL;
                if (!at) {
                    const double px_mid = (double)x + 0.5;
                    at_loc = turned ? box_span_on(c->src, true, m.b * px_mid + m.f, fabs(m.b) * 0.5)
                                    : box_span_on(c->src, false, m.a * px_mid + m.e, fabs(m.a) * 0.5);
                    at = &at_loc;
                }
                if (at->to < at->from) continue;
                uint32_t px[4];
                sample_box(srgba, sw, turned ? &row_span : at, turned ? at : &row_span, px);
                if (px[3] == 0u) continue;
                uint32_t u = px[0] | (px[1] << 8) | (px[2] << 16) | (px[3] << 24);
                if (crow && c->src->by_area) u = scaled_u32(u, stencil_in_clip(at, &row_span, crow[x - rcx0]));
                comp_surf_put_u32(drow + (size_t)x * 4u, u, no_masks, alpha_u8, crow, x - rcx0, mrow, x, bm);
            }
            continue;
        }

        /* Fast horizontal bilinear scanline (fdy == 0, nss == 1): separable 1D vertical pre-blend into L1 */
        if (nss == 1 && fdy == 0) {
            int64_t fy_c = fy_base;
            if (image) {
                if (fy_base < -32768 || fy_base >= y_end) continue;
                int64_t my = (int64_t)(sh - 1) << 16;
                fy_c = fy_c < 0 ? 0 : fy_c > my ? my : fy_c;
            }
            int sy = (int)(fy_c >> 16);
            if (sy >= 0 && sy + 1 < sh) {
                int xa = row_x0, xb = row_x1;
                clip_linear_range(fx_base, fdx, c->x0, outer_lo_x, outer_hi_x, &xa, &xb);
                if (xa >= xb) continue;

                int xi0 = xa, xi1 = xb;
                if (sw >= 2) {
                    clip_linear_range(fx_base, fdx, c->x0, 0, ((int64_t)(sw - 1) << 16) - 1, &xi0, &xi1);
                } else {
                    xi0 = xi1 = xa;
                }

                if (xi0 > xa) {
                    comp_surf_bilerp_edge_span(drow, srgba, sw, sh, image, xa, xi0,
                                               fx_base + (int64_t)(xa - c->x0) * fdx, fdx, fy_base,
                                               no_masks, alpha_u8, crow, rcx0, mrow, bm);
                }
                if (xi1 > xi0) {
                    const uint8_t *r0 = srgba + (size_t)sy * (size_t)sw * 4u;
                    const uint8_t *r1 = r0 + (size_t)sw * 4u;
                    const uint32_t ty = (uint32_t)((fy_c >> 8) & 255u);
                    const uint32_t ity = 256u - ty;
                    int64_t fx = fx_base + (int64_t)(xi0 - c->x0) * fdx;

                    if (ty == 0u) {
#if defined(__SSE2__)
                        const __m128i zero = _mm_setzero_si128(), c128 = _mm_set1_epi16(128);
#endif
                        for (int x = xi0; x < xi1; x++, fx += fdx) {
                            if (crow && crow[x - rcx0] == 0u) continue;
                            if (mrow && mrow[x] == 0u) continue;
                            const uint8_t *p00 = r0 + (size_t)(fx >> 16) * 4u;
                            if ((p00[3] | p00[7]) == 0u) continue;
                            const uint32_t tx = (uint32_t)((fx >> 8) & 255u);
                            const uint32_t itx = 256u - tx;
                            uint32_t rgba_u32;
#if defined(__SSE2__)
                            __m128i p = _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i *)p00), zero);
                            __m128i s = _mm_add_epi16(_mm_mullo_epi16(p, _mm_set1_epi16((short)itx)),
                                                      _mm_mullo_epi16(_mm_srli_si128(p, 8), _mm_set1_epi16((short)tx)));
                            rgba_u32 = (uint32_t)_mm_cvtsi128_si32(_mm_packus_epi16(_mm_srli_epi16(_mm_add_epi16(s, c128), 8), zero));
#elif PGB_ARM64
                            uint16x8_t p = vmovl_u8(vld1_u8(p00));
                            uint16x4_t s = vmla_n_u16(vmul_n_u16(vget_low_u16(p), (uint16_t)itx), vget_high_u16(p), (uint16_t)tx);
                            uint8x8_t r8 = vrshrn_n_u16(vcombine_u16(s, s), 8);
                            rgba_u32 = vget_lane_u32(vreinterpret_u32_u8(r8), 0);
#else
                            uint32_t r = (p00[0] * itx + p00[4] * tx + 128u) >> 8;
                            uint32_t g = (p00[1] * itx + p00[5] * tx + 128u) >> 8;
                            uint32_t b = (p00[2] * itx + p00[6] * tx + 128u) >> 8;
                            uint32_t a = (p00[3] * itx + p00[7] * tx + 128u) >> 8;
                            rgba_u32 = r | (g << 8) | (b << 16) | (a << 24);
#endif
                            comp_surf_put_u32(drow + (size_t)x * 4u, rgba_u32, no_masks, alpha_u8, crow, x - rcx0, mrow, x, bm);
                        }
                    } else {
                        const int64_t fx_b = fx_base + (int64_t)(xi1 - 1 - c->x0) * fdx;
                        const int sx_min = (int)((fx < fx_b ? fx : fx_b) >> 16);
                        const int sx_max = (int)((fx > fx_b ? fx : fx_b) >> 16) + 1;
                        const int nsw = sx_max - sx_min + 1;
                        uint16_t *vrow = NULL;
                        if (nsw > 0 && nsw <= 8192) {
                            vrow = nsw <= 1024 ? vrow_stk : vrow_heap;
                            if (nsw > 1024 && nsw > vrow_cap) {
                                uint16_t *nb = (uint16_t *)realloc(vrow_heap, (size_t)nsw * 4u * sizeof(uint16_t));
                                if (nb) { vrow_heap = nb; vrow_cap = nsw; vrow = nb; }
                                else vrow = NULL;
                            }
                        }
                        if (vrow) {
                            /* 1D vertical pre-blend into L1 vrow (SSE2 stores XOR-0x8000 signed bias for 1-pmaddwd horiz) */
                            const uint8_t *s0 = r0 + (size_t)sx_min * 4u;
                            const uint8_t *s1 = r1 + (size_t)sx_min * 4u;
                            uint8_t or_a = 0u, and_a = 255u;
                            int i = 0;
#if defined(__SSE2__)
                            const __m128i zero = _mm_setzero_si128();
                            const __m128i v_ity = _mm_set1_epi16((short)ity), v_ty = _mm_set1_epi16((short)ty);
                            const __m128i v_bias = _mm_set1_epi16((short)0x8000);
                            __m128i vor = zero, vand = _mm_set1_epi8(-1);
                            for (; i + 4 <= nsw; i += 4) {
                                __m128i a0 = _mm_loadu_si128((const __m128i *)(s0 + (size_t)i * 4u));
                                __m128i a1 = _mm_loadu_si128((const __m128i *)(s1 + (size_t)i * 4u));
                                vor = _mm_or_si128(vor, _mm_or_si128(a0, a1));
                                vand = _mm_and_si128(vand, _mm_and_si128(a0, a1));
                                __m128i lo = _mm_add_epi16(_mm_mullo_epi16(_mm_unpacklo_epi8(a0, zero), v_ity),
                                                           _mm_mullo_epi16(_mm_unpacklo_epi8(a1, zero), v_ty));
                                __m128i hi = _mm_add_epi16(_mm_mullo_epi16(_mm_unpackhi_epi8(a0, zero), v_ity),
                                                           _mm_mullo_epi16(_mm_unpackhi_epi8(a1, zero), v_ty));
                                _mm_storeu_si128((__m128i *)(vrow + (size_t)i * 4u),     _mm_xor_si128(lo, v_bias));
                                _mm_storeu_si128((__m128i *)(vrow + (size_t)i * 4u + 8), _mm_xor_si128(hi, v_bias));
                            }
                            uint8_t orb[16], andb[16];
                            _mm_storeu_si128((__m128i *)orb, vor);
                            _mm_storeu_si128((__m128i *)andb, vand);
                            or_a = (uint8_t)(orb[3] | orb[7] | orb[11] | orb[15]);
                            and_a = (uint8_t)(andb[3] & andb[7] & andb[11] & andb[15]);
                            for (; i < nsw; i++) {
                                const uint8_t *p0 = s0 + (size_t)i * 4u, *p1 = s1 + (size_t)i * 4u;
                                or_a |= (uint8_t)(p0[3] | p1[3]);
                                and_a &= (uint8_t)(p0[3] & p1[3]);
                                uint16_t *vd = vrow + (size_t)i * 4u;
                                for (int k = 0; k < 4; k++) vd[k] = (uint16_t)((p0[k] * ity + p1[k] * ty) ^ 0x8000u);
                            }
#elif PGB_ARM64
                            uint8x16_t vor = vdupq_n_u8(0u), vand = vdupq_n_u8(255u);
                            for (; i + 4 <= nsw; i += 4) {
                                uint8x16_t a0 = vld1q_u8(s0 + (size_t)i * 4u);
                                uint8x16_t a1 = vld1q_u8(s1 + (size_t)i * 4u);
                                vor = vorrq_u8(vor, vorrq_u8(a0, a1));
                                vand = vandq_u8(vand, vandq_u8(a0, a1));
                                uint16x8_t lo = vmlaq_n_u16(vmulq_n_u16(vmovl_u8(vget_low_u8(a0)), (uint16_t)ity),
                                                            vmovl_u8(vget_low_u8(a1)), (uint16_t)ty);
                                uint16x8_t hi = vmlaq_n_u16(vmulq_n_u16(vmovl_u8(vget_high_u8(a0)), (uint16_t)ity),
                                                            vmovl_u8(vget_high_u8(a1)), (uint16_t)ty);
                                vst1q_u16(vrow + (size_t)i * 4u, lo);
                                vst1q_u16(vrow + (size_t)i * 4u + 8, hi);
                            }
                            uint8_t orb[16], andb[16];
                            vst1q_u8(orb, vor);
                            vst1q_u8(andb, vand);
                            or_a = (uint8_t)(orb[3] | orb[7] | orb[11] | orb[15]);
                            and_a = (uint8_t)(andb[3] & andb[7] & andb[11] & andb[15]);
                            for (; i < nsw; i++) {
                                const uint8_t *p0 = s0 + (size_t)i * 4u, *p1 = s1 + (size_t)i * 4u;
                                or_a |= (uint8_t)(p0[3] | p1[3]);
                                and_a &= (uint8_t)(p0[3] & p1[3]);
                                uint16_t *vd = vrow + (size_t)i * 4u;
                                for (int k = 0; k < 4; k++) vd[k] = (uint16_t)(p0[k] * ity + p1[k] * ty);
                            }
#else
                            for (; i < nsw; i++) {
                                const uint8_t *p0 = s0 + (size_t)i * 4u, *p1 = s1 + (size_t)i * 4u;
                                or_a |= (uint8_t)(p0[3] | p1[3]);
                                and_a &= (uint8_t)(p0[3] & p1[3]);
                                uint16_t *vd = vrow + (size_t)i * 4u;
                                for (int k = 0; k < 4; k++) vd[k] = (uint16_t)(p0[k] * ity + p1[k] * ty);
                            }
#endif
                            if (or_a != 0u) {
                                if (fast_norm_nomask && and_a == 255u) {
                                    int x = xi0;
#if defined(__SSE2__)
                                    const __m128i c_off = _mm_set1_epi32(8421376); /* 32768*256 + 32768 */
                                    for (; x + 2 <= xi1; x += 2) {
                                        int idx0 = (int)(fx >> 16) - sx_min;
                                        uint32_t tx0 = (uint32_t)((fx >> 8) & 255u);
                                        fx += fdx;
                                        int idx1 = (int)(fx >> 16) - sx_min;
                                        uint32_t tx1 = (uint32_t)((fx >> 8) & 255u);
                                        fx += fdx;
                                        __m128i vp0 = _mm_loadu_si128((const __m128i *)(vrow + (size_t)idx0 * 4u));
                                        __m128i vp1 = _mm_loadu_si128((const __m128i *)(vrow + (size_t)idx1 * 4u));
                                        __m128i lr0 = _mm_unpacklo_epi16(vp0, _mm_srli_si128(vp0, 8));
                                        __m128i lr1 = _mm_unpacklo_epi16(vp1, _mm_srli_si128(vp1, 8));
                                        __m128i w0 = _mm_set1_epi32((int)((tx0 << 16) | (256u - tx0)));
                                        __m128i w1 = _mm_set1_epi32((int)((tx1 << 16) | (256u - tx1)));
                                        __m128i r0_32 = _mm_srli_epi32(_mm_add_epi32(_mm_madd_epi16(lr0, w0), c_off), 16);
                                        __m128i r1_32 = _mm_srli_epi32(_mm_add_epi32(_mm_madd_epi16(lr1, w1), c_off), 16);
                                        __m128i p8 = _mm_packus_epi16(_mm_packs_epi32(r0_32, r1_32), zero);
                                        _mm_storel_epi64((__m128i *)(drow + (size_t)x * 4u), p8);
                                    }
                                    for (; x < xi1; x++, fx += fdx) {
                                        int idx = (int)(fx >> 16) - sx_min;
                                        uint32_t tx = (uint32_t)((fx >> 8) & 255u);
                                        __m128i vp = _mm_loadu_si128((const __m128i *)(vrow + (size_t)idx * 4u));
                                        __m128i lr = _mm_unpacklo_epi16(vp, _mm_srli_si128(vp, 8));
                                        __m128i w = _mm_set1_epi32((int)((tx << 16) | (256u - tx)));
                                        __m128i r32 = _mm_srli_epi32(_mm_add_epi32(_mm_madd_epi16(lr, w), c_off), 16);
                                        uint32_t u = (uint32_t)_mm_cvtsi128_si32(_mm_packus_epi16(_mm_packs_epi32(r32, zero), zero));
                                        memcpy(drow + (size_t)x * 4u, &u, 4);
                                    }
#elif PGB_ARM64
                                    for (; x + 2 <= xi1; x += 2) {
                                        int idx0 = (int)(fx >> 16) - sx_min;
                                        uint32_t tx0 = (uint32_t)((fx >> 8) & 255u);
                                        fx += fdx;
                                        int idx1 = (int)(fx >> 16) - sx_min;
                                        uint32_t tx1 = (uint32_t)((fx >> 8) & 255u);
                                        fx += fdx;
                                        uint16x8_t vp0 = vld1q_u16(vrow + (size_t)idx0 * 4u);
                                        uint16x8_t vp1 = vld1q_u16(vrow + (size_t)idx1 * 4u);
                                        uint32x4_t acc0 = vmlal_n_u16(vmull_n_u16(vget_low_u16(vp0), (uint16_t)(256u - tx0)), vget_high_u16(vp0), (uint16_t)tx0);
                                        uint32x4_t acc1 = vmlal_n_u16(vmull_n_u16(vget_low_u16(vp1), (uint16_t)(256u - tx1)), vget_high_u16(vp1), (uint16_t)tx1);
                                        uint8x8_t p8 = vmovn_u16(vcombine_u16(vrshrn_n_u32(acc0, 16), vrshrn_n_u32(acc1, 16)));
                                        vst1_u8(drow + (size_t)x * 4u, p8);
                                    }
                                    for (; x < xi1; x++, fx += fdx) {
                                        int idx = (int)(fx >> 16) - sx_min;
                                        uint32_t tx = (uint32_t)((fx >> 8) & 255u);
                                        uint16x8_t vp = vld1q_u16(vrow + (size_t)idx * 4u);
                                        uint32x4_t acc = vmlal_n_u16(vmull_n_u16(vget_low_u16(vp), (uint16_t)(256u - tx)), vget_high_u16(vp), (uint16_t)tx);
                                        uint16x4_t r16 = vrshrn_n_u32(acc, 16);
                                        uint8x8_t r8 = vmovn_u16(vcombine_u16(r16, r16));
                                        uint32_t u = vget_lane_u32(vreinterpret_u32_u8(r8), 0);
                                        memcpy(drow + (size_t)x * 4u, &u, 4);
                                    }
#else
                                    for (; x < xi1; x++, fx += fdx) {
                                        int idx = (int)(fx >> 16) - sx_min;
                                        uint32_t tx = (uint32_t)((fx >> 8) & 255u), itx = 256u - tx;
                                        const uint16_t *vp = vrow + (size_t)idx * 4u;
                                        uint32_t r = (vp[0] * itx + vp[4] * tx + 32768u) >> 16;
                                        uint32_t g = (vp[1] * itx + vp[5] * tx + 32768u) >> 16;
                                        uint32_t b = (vp[2] * itx + vp[6] * tx + 32768u) >> 16;
                                        uint32_t a = (vp[3] * itx + vp[7] * tx + 32768u) >> 16;
                                        uint32_t u = r | (g << 8) | (b << 16) | (a << 24);
                                        memcpy(drow + (size_t)x * 4u, &u, 4);
                                    }
#endif
                                } else {
#if defined(__SSE2__)
                                    const __m128i c_off = _mm_set1_epi32(8421376);
#endif
                                    for (int x = xi0; x < xi1; x++, fx += fdx) {
                                        if (crow && crow[x - rcx0] == 0u) continue;
                                        if (mrow && mrow[x] == 0u) continue;
                                        int idx = (int)(fx >> 16) - sx_min;
                                        uint32_t tx = (uint32_t)((fx >> 8) & 255u);
                                        uint32_t rgba_u32;
#if defined(__SSE2__)
                                        __m128i vp = _mm_loadu_si128((const __m128i *)(vrow + (size_t)idx * 4u));
                                        __m128i lr = _mm_unpacklo_epi16(vp, _mm_srli_si128(vp, 8));
                                        __m128i w = _mm_set1_epi32((int)((tx << 16) | (256u - tx)));
                                        __m128i r32 = _mm_srli_epi32(_mm_add_epi32(_mm_madd_epi16(lr, w), c_off), 16);
                                        rgba_u32 = (uint32_t)_mm_cvtsi128_si32(_mm_packus_epi16(_mm_packs_epi32(r32, zero), zero));
#elif PGB_ARM64
                                        uint16x8_t vp = vld1q_u16(vrow + (size_t)idx * 4u);
                                        uint32x4_t acc = vmlal_n_u16(vmull_n_u16(vget_low_u16(vp), (uint16_t)(256u - tx)), vget_high_u16(vp), (uint16_t)tx);
                                        uint16x4_t r16 = vrshrn_n_u32(acc, 16);
                                        uint8x8_t r8 = vmovn_u16(vcombine_u16(r16, r16));
                                        rgba_u32 = vget_lane_u32(vreinterpret_u32_u8(r8), 0);
#else
                                        uint32_t itx = 256u - tx;
                                        const uint16_t *vp = vrow + (size_t)idx * 4u;
                                        uint32_t r = (vp[0] * itx + vp[4] * tx + 32768u) >> 16;
                                        uint32_t g = (vp[1] * itx + vp[5] * tx + 32768u) >> 16;
                                        uint32_t b = (vp[2] * itx + vp[6] * tx + 32768u) >> 16;
                                        uint32_t a = (vp[3] * itx + vp[7] * tx + 32768u) >> 16;
                                        rgba_u32 = r | (g << 8) | (b << 16) | (a << 24);
#endif
                                        comp_surf_put_u32(drow + (size_t)x * 4u, rgba_u32, no_masks, alpha_u8, crow, x - rcx0, mrow, x, bm);
                                    }
                                }
                            }
                        } else {
                            comp_surf_bilerp_edge_span(drow, srgba, sw, sh, image, xi0, xi1,
                                                       fx, fdx, fy_base,
                                                       no_masks, alpha_u8, crow, rcx0, mrow, bm);
                        }
                    }
                }
                if (xb > xi1) {
                    comp_surf_bilerp_edge_span(drow, srgba, sw, sh, image, xi1, xb,
                                               fx_base + (int64_t)(xi1 - c->x0) * fdx, fdx, fy_base,
                                               no_masks, alpha_u8, crow, rcx0, mrow, bm);
                }
                continue;
            }
        }

        /* General rotated/scaled path with O(1) parallelogram scanline clipping */
        int xa = row_x0, xb = row_x1;
        clip_linear_range(fx_base, fdx, c->x0, outer_lo_x, outer_hi_x, &xa, &xb);
        clip_linear_range(fy_base, fdy, c->x0, outer_lo_y, outer_hi_y, &xa, &xb);
        if (xa >= xb) continue;
        int xi0 = xa, xi1 = xb; /* the pixels that are wholly in it */
        if (slant) {
            clip_linear_range(fx_base, fdx, c->x0, reach_x - 32768, x_end - 1 - reach_x, &xi0, &xi1);
            clip_linear_range(fy_base, fdy, c->x0, reach_y - 32768, y_end - 1 - reach_y, &xi0, &xi1);
        }

        int64_t fx_cur = fx_base + (int64_t)(xa - c->x0) * fdx;
        int64_t fy_cur = fy_base + (int64_t)(xa - c->x0) * fdy;
        int in0 = xi0, in1 = xi1; /* those whose points are all between four samples */
        clip_linear_range(fx_base, fdx, c->x0, -min_sx, ((int64_t)(sw - 1) << 16) - 1 - max_sx, &in0, &in1);
        clip_linear_range(fy_base, fdy, c->x0, -min_sy, ((int64_t)(sh - 1) << 16) - 1 - max_sy, &in0, &in1);
        for (int x = xa; x < xb; x++, fx_cur += fdx, fy_cur += fdy) {
#if defined(__SSE2__) || PGB_ARM64
            if (x == in0 && in1 - in0 >= 4) {
                for (int n; x < in1; x += n, fx_cur += n * fdx, fy_cur += n * fdy) {
                    uint32_t part[256];
                    n = PGB_MIN(in1 - x, 256);
                    sample_row(srgba, sw, sw < 32768 && sh < 32768, fx_cur, fy_cur, fdx, fdy, ss_x, ss_y, n2, n, part);
                    blend_row(drow + (size_t)x * 4u, (const uint8_t *)part, crow ? crow + (x - rcx0) : NULL, mrow ? mrow + x : NULL, alpha_u8, n, bm);
                }
                if (x >= xb) break;
            }
#endif
            if (crow && crow[x - rcx0] == 0u) continue;
            if (mrow && mrow[x] == 0u) continue;
            uint32_t px[4];
            if (nss == 1) {
                if (!sample_bilinear(srgba, sw, sh, image, fx_cur, fy_cur, px)) continue;
                for (int k = 0; k < 4; k++) px[k] = (px[k] + 32768u) >> 16;
            } else {
                uint64_t acc[4] = { 0, 0, 0, 0 };
                bool any = false;
                for (int k = 0; k < n2; k++) {
                    if (!sample_bilinear(srgba, sw, sh, image, fx_cur + ss_x[k], fy_cur + ss_y[k], px)) continue;
                    any = true;
                    for (int j = 0; j < 4; j++) acc[j] += px[j];
                }
                if (!any) continue;
                for (int j = 0; j < 4; j++) px[j] = (uint32_t)((acc[j] + (uint64_t)n2 * 32768u) / ((uint64_t)n2 << 16));
            }
            if (x < xi0 || x >= xi1) {
                const double part = slant_cover(c, fx_cur, fy_cur, crow ? crow[x - rcx0] : 255u);
                for (int k = 0; k < 4; k++) px[k] = (uint32_t)(px[k] * part + 0.5);
            }
            if (px[3] == 0u) continue;
            uint32_t u = px[0] | (px[1] << 8) | (px[2] << 16) | (px[3] << 24);
            comp_surf_put_u32(drow + (size_t)x * 4u, u, no_masks, alpha_u8, crow, x - rcx0, mrow, x, bm);
        }
        }
    }
    free(vbuf_heap);
    free(vrow_heap);
}

static inline uint16_t pgb_f2u16(float v) {
    if (v <= 0.0f) return 0u;
    if (v >= 1.0f) return 65535u;
    return (uint16_t)(v * 65535.0f + 0.5f);
}

/* Exact ISO 32000-1 §11.3.3 premultiplied float compositing */
static inline void blend_premul_f(float d[4], const float s[4], pgb_blend_mode bm) {
    float sa = s[3];
    if (sa <= 1e-7f) return;
    if (bm == PGB_BM_NORMAL) {
        if (sa >= 1.0f - 1e-7f) { d[0] = s[0]; d[1] = s[1]; d[2] = s[2]; d[3] = 1.0f; return; }
        float inv = 1.0f - sa;
        d[0] = s[0] + d[0] * inv;
        d[1] = s[1] + d[1] * inv;
        d[2] = s[2] + d[2] * inv;
        d[3] = sa + d[3] * inv;
        return;
    }
    float da = d[3];
    if (da <= 1e-7f) { d[0] = s[0]; d[1] = s[1]; d[2] = s[2]; d[3] = sa; return; }
    if (bm == PGB_BM_MULTIPLY) {
        float inv_s = 1.0f - sa, inv_d = 1.0f - da;
        d[0] = d[0] * inv_s + s[0] * inv_d + s[0] * d[0];
        d[1] = d[1] * inv_s + s[1] * inv_d + s[1] * d[1];
        d[2] = d[2] * inv_s + s[2] * inv_d + s[2] * d[2];
        d[3] = da + sa - da * sa;
        return;
    }
    if (bm == PGB_BM_SCREEN) {
        d[0] = d[0] + s[0] - d[0] * s[0];
        d[1] = d[1] + s[1] - d[1] * s[1];
        d[2] = d[2] + s[2] - d[2] * s[2];
        d[3] = da + sa - da * sa;
        return;
    }
    const pgb_f4 cs = f4_unit(f4_div(f4_load(s), f4_all(sa))), cb = f4_unit(f4_div(f4_load(d), f4_all(da)));
    const float ab_as = da * sa;
    f4_store(d, f4_add(f4_add(f4_mul(f4_all((1.0f - sa) * da), cb), f4_mul(f4_all((1.0f - da) * sa), cs)), f4_mul(f4_all(ab_as), blend_px(bm, cb, cs))));
    d[3] = da + sa - ab_as;
}

static inline uint32_t mul16_div65535(uint32_t a, uint32_t b) {
    uint32_t t = a * b + 32768u;
    return (t + (t >> 16)) >> 16;
}

#if PGB_ARM64
static PGB_ALWAYS_INLINE uint16x4_t neon_pack_u16x4(uint32_t r, uint32_t g, uint32_t b, uint32_t a) {
    uint64_t u = (uint64_t)(uint16_t)r
               | ((uint64_t)(uint16_t)g << 16)
               | ((uint64_t)(uint16_t)b << 32)
               | ((uint64_t)(uint16_t)a << 48);
    return vcreate_u16(u);
}

static PGB_ALWAYS_INLINE uint32x4_t neon_mul16_div65535_4(uint16x4_t a, uint16x4_t b) {
    uint32x4_t t = vaddq_u32(vmull_u16(a, b), vdupq_n_u32(32768u));
    t = vsraq_n_u32(t, t, 16);
    return vshrq_n_u32(t, 16);
}

static PGB_ALWAYS_INLINE uint16x8_t neon_mul16_div65535_8(uint16x8_t a, uint16x8_t b) {
    const uint32x4_t c = vdupq_n_u32(32768u);
    uint32x4_t lo = vaddq_u32(vmull_u16(vget_low_u16(a), vget_low_u16(b)), c);
    uint32x4_t hi = vaddq_u32(vmull_high_u16(a, b), c);
    lo = vsraq_n_u32(lo, lo, 16);
    hi = vsraq_n_u32(hi, hi, 16);
    return vshrn_high_n_u32(vshrn_n_u32(lo, 16), hi, 16);
}

static PGB_ALWAYS_INLINE uint16x8_t neon_splat_alpha_2px(uint16x8_t p) {
    static const uint8_t k_idx[16] = { 6, 7, 6, 7, 6, 7, 6, 7, 14, 15, 14, 15, 14, 15, 14, 15 };
    return vreinterpretq_u16_u8(vqtbl1q_u8(vreinterpretq_u8_u16(p), vld1q_u8(k_idx)));
}

static PGB_ALWAYS_INLINE uint16x8_t neon_u8_to_u16_2px(const uint8_t *p) {
    uint8x8_t b = vld1_u8(p);
    uint8x16_t b16 = vcombine_u8(b, b);
    return vreinterpretq_u16_u8(vzip1q_u8(b16, b16));
}

static PGB_ALWAYS_INLINE uint32_t neon_u16_to_u8_4(uint16x4_t v) {
    uint32x4_t t = vaddw_u16(vdupq_n_u32(128u), v);
    uint16x4_t r16 = vshrn_n_u32(vsubq_u32(t, vshrq_n_u32(t, 8)), 8);
    uint8x8_t r8 = vmovn_u16(vcombine_u16(r16, r16));
    return vget_lane_u32(vreinterpret_u32_u8(r8), 0);
}

static PGB_ALWAYS_INLINE uint8x8_t neon_u16_to_u8_8(uint16x8_t v) {
    const uint32x4_t c128 = vdupq_n_u32(128u);
    uint32x4_t lo = vaddw_u16(c128, vget_low_u16(v));
    uint32x4_t hi = vaddw_high_u16(c128, v);
    lo = vsubq_u32(lo, vshrq_n_u32(lo, 8));
    hi = vsubq_u32(hi, vshrq_n_u32(hi, 8));
    return vmovn_u16(vshrn_high_n_u32(vshrn_n_u32(lo, 8), hi, 8));
}

static PGB_ALWAYS_INLINE uint16x8_t neon_blend_premul16_2px(uint16x8_t d, uint16x8_t s, pgb_blend_mode bm) {
    const uint16x8_t zero = vdupq_n_u16(0u);
    const uint16x8_t v65535 = vdupq_n_u16(65535u);
    const uint16x8_t sa = neon_splat_alpha_2px(s);
    const uint16x8_t da = neon_splat_alpha_2px(d);
    const uint16x8_t sa_z = vceqq_u16(sa, zero);
    const uint16x8_t da_z = vceqq_u16(da, zero);
    uint16x8_t res;
    if (bm == PGB_BM_NORMAL) {
        res = vqaddq_u16(s, neon_mul16_div65535_8(d, vsubq_u16(v65535, sa)));
    } else if (bm == PGB_BM_SCREEN) {
        res = vqaddq_u16(vsubq_u16(d, neon_mul16_div65535_8(d, s)), s);
    } else if (bm == PGB_BM_MULTIPLY) {
        uint16x8_t t1 = neon_mul16_div65535_8(d, vsubq_u16(v65535, sa));
        uint16x8_t t2 = neon_mul16_div65535_8(s, vsubq_u16(v65535, da));
        uint16x8_t t3 = neon_mul16_div65535_8(d, s);
        res = vqaddq_u16(vqaddq_u16(t1, t2), t3);
    } else if (bm == PGB_BM_EXCLUSION) {
        static const uint16_t k_rgb[8] = { 0xFFFFu, 0xFFFFu, 0xFFFFu, 0u, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0u };
        uint16x8_t p = neon_mul16_div65535_8(d, s);
        uint16x8_t rgb = vqaddq_u16(vsubq_u16(d, p), vsubq_u16(s, p));
        uint16x8_t a_sc = vqaddq_u16(vsubq_u16(d, p), s);
        res = vbslq_u16(vld1q_u16(k_rgb), rgb, a_sc);
    } else if (bm == PGB_BM_DIFFERENCE) {
        static const uint16_t k_rgb[8] = { 0xFFFFu, 0xFFFFu, 0xFFFFu, 0u, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0u };
        uint16x8_t p1 = neon_mul16_div65535_8(s, da);
        uint16x8_t p2 = neon_mul16_div65535_8(d, sa);
        uint16x8_t m = vminq_u16(p1, p2);
        uint16x8_t rgb = vqaddq_u16(vsubq_u16(d, m), vsubq_u16(s, m));
        uint16x8_t a_sc = vqaddq_u16(vsubq_u16(d, p1), s);
        res = vbslq_u16(vld1q_u16(k_rgb), rgb, a_sc);
    } else {
        static const uint16_t k_rgb[8] = { 0xFFFFu, 0xFFFFu, 0xFFFFu, 0u, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0u };
        uint16x8_t p1 = neon_mul16_div65535_8(s, da);
        uint16x8_t p2 = neon_mul16_div65535_8(d, sa);
        uint16x8_t m = (bm == PGB_BM_DARKEN) ? vminq_u16(p1, p2) : vmaxq_u16(p1, p2);
        uint16x8_t t1 = neon_mul16_div65535_8(d, vsubq_u16(v65535, sa));
        uint16x8_t t2 = neon_mul16_div65535_8(s, vsubq_u16(v65535, da));
        uint16x8_t rgb = vqaddq_u16(vqaddq_u16(t1, t2), m);
        uint16x8_t a_sc = vqaddq_u16(vsubq_u16(d, p1), s);
        res = vbslq_u16(vld1q_u16(k_rgb), rgb, a_sc);
    }
    res = vbslq_u16(da_z, s, res);
    return vbslq_u16(sa_z, d, res);
}

static inline uint16x4_t neon_bilerp_u16_pair(uint16x8_t top, uint16x8_t bot, int64_t fx, int64_t fy) {
    uint32_t ty = (uint32_t)(fy & 0xFFFF);
    uint16x4_t v0, v1;
    if (ty == 0u) {
        v0 = vget_low_u16(top);
        v1 = vget_high_u16(top);
    } else {
        uint16_t ty16 = (uint16_t)ty, ity16 = (uint16_t)(65536u - ty);
        v0 = vrshrn_n_u32(vmlal_n_u16(vmull_n_u16(vget_low_u16(top), ity16), vget_low_u16(bot), ty16), 16);
        v1 = vrshrn_n_u32(vmlal_n_u16(vmull_n_u16(vget_high_u16(top), ity16), vget_high_u16(bot), ty16), 16);
    }
    uint32_t tx = (uint32_t)(fx & 0xFFFF);
    if (tx == 0u) return v0;
    uint16_t tx16 = (uint16_t)tx, itx16 = (uint16_t)(65536u - tx);
    return vrshrn_n_u32(vmlal_n_u16(vmull_n_u16(v0, itx16), v1, tx16), 16);
}

static PGB_ALWAYS_INLINE uint16x4_t neon_hlerp_u16_1px(const uint16_t *vp, uint32_t tx) {
    uint16x8_t pair = vld1q_u16(vp);
    if (tx == 0u) return vget_low_u16(pair);
    uint16_t tx16 = (uint16_t)tx, itx16 = (uint16_t)(65536u - tx);
    return vrshrn_n_u32(vmlal_n_u16(vmull_n_u16(vget_low_u16(pair), itx16), vget_high_u16(pair), tx16), 16);
}
#elif defined(__SSE2__)
static PGB_ALWAYS_INLINE __m128i sse2_mul16_div65535_4(__m128i a16, __m128i b16) {
    __m128i lo = _mm_mullo_epi16(a16, b16);
    __m128i hi = _mm_mulhi_epu16(a16, b16);
    __m128i t = _mm_add_epi32(_mm_unpacklo_epi16(lo, hi), _mm_set1_epi32(32768));
    return _mm_srli_epi32(_mm_add_epi32(t, _mm_srli_epi32(t, 16)), 16);
}

static PGB_ALWAYS_INLINE __m128i sse2_pack_u32_to_u16_sat(__m128i v32) {
    __m128i s = _mm_sub_epi32(v32, _mm_set1_epi32(32768));
    return _mm_xor_si128(_mm_packs_epi32(s, s), _mm_set1_epi16((short)0x8000));
}

static PGB_ALWAYS_INLINE __m128i sse2_pack_u32_to_u16_8_sat(__m128i lo32, __m128i hi32) {
    const __m128i c32 = _mm_set1_epi32(32768);
    const __m128i bias = _mm_set1_epi16((short)0x8000);
    return _mm_xor_si128(_mm_packs_epi32(_mm_sub_epi32(lo32, c32), _mm_sub_epi32(hi32, c32)), bias);
}

static PGB_ALWAYS_INLINE __m128i sse2_mul16_div65535_8(__m128i a, __m128i b) {
    const __m128i c32 = _mm_set1_epi32(32768);
    const __m128i bias = _mm_set1_epi16((short)0x8000);
    __m128i p_lo = _mm_mullo_epi16(a, b);
    __m128i p_hi = _mm_mulhi_epu16(a, b);
    __m128i t0 = _mm_add_epi32(_mm_unpacklo_epi16(p_lo, p_hi), c32);
    __m128i t1 = _mm_add_epi32(_mm_unpackhi_epi16(p_lo, p_hi), c32);
    t0 = _mm_srli_epi32(_mm_add_epi32(t0, _mm_srli_epi32(t0, 16)), 16);
    t1 = _mm_srli_epi32(_mm_add_epi32(t1, _mm_srli_epi32(t1, 16)), 16);
    return _mm_xor_si128(_mm_packs_epi32(_mm_sub_epi32(t0, c32), _mm_sub_epi32(t1, c32)), bias);
}

static PGB_ALWAYS_INLINE __m128i sse2_splat_alpha_2px(__m128i p) {
    return _mm_shufflehi_epi16(_mm_shufflelo_epi16(p, 0xff), 0xff);
}

static PGB_ALWAYS_INLINE __m128i sse2_u8_to_u16_2px(const uint8_t *p) {
    __m128i b = _mm_loadl_epi64((const __m128i *)p);
    return _mm_unpacklo_epi8(b, b);
}

static PGB_ALWAYS_INLINE uint32_t sse2_u16_to_u8_4(__m128i v16) {
    __m128i z = _mm_setzero_si128();
    __m128i t = _mm_add_epi32(_mm_unpacklo_epi16(v16, z), _mm_set1_epi32(128));
    __m128i r = _mm_srli_epi32(_mm_sub_epi32(t, _mm_srli_epi32(t, 8)), 8);
    return (uint32_t)_mm_cvtsi128_si32(_mm_packus_epi16(_mm_packs_epi32(r, z), z));
}

static PGB_ALWAYS_INLINE __m128i sse2_u16_to_u8_8(__m128i v) {
    const __m128i z = _mm_setzero_si128();
    const __m128i c128 = _mm_set1_epi32(128);
    __m128i lo = _mm_add_epi32(_mm_unpacklo_epi16(v, z), c128);
    __m128i hi = _mm_add_epi32(_mm_unpackhi_epi16(v, z), c128);
    lo = _mm_srli_epi32(_mm_sub_epi32(lo, _mm_srli_epi32(lo, 8)), 8);
    hi = _mm_srli_epi32(_mm_sub_epi32(hi, _mm_srli_epi32(hi, 8)), 8);
    return _mm_packus_epi16(_mm_packs_epi32(lo, hi), z);
}

static PGB_ALWAYS_INLINE __m128i sse2_select(__m128i mask, __m128i a, __m128i b) {
    return _mm_or_si128(_mm_and_si128(mask, a), _mm_andnot_si128(mask, b));
}

static PGB_ALWAYS_INLINE __m128i sse2_min_epu16(__m128i a, __m128i b) {
    const __m128i bias = _mm_set1_epi16((short)0x8000);
    return _mm_xor_si128(_mm_min_epi16(_mm_xor_si128(a, bias), _mm_xor_si128(b, bias)), bias);
}

static PGB_ALWAYS_INLINE __m128i sse2_max_epu16(__m128i a, __m128i b) {
    const __m128i bias = _mm_set1_epi16((short)0x8000);
    return _mm_xor_si128(_mm_max_epi16(_mm_xor_si128(a, bias), _mm_xor_si128(b, bias)), bias);
}

static PGB_ALWAYS_INLINE __m128i sse2_blend_premul16_2px(__m128i d, __m128i s, pgb_blend_mode bm) {
    const __m128i zero = _mm_setzero_si128();
    const __m128i v65535 = _mm_set1_epi16(-1);
    const __m128i sa = sse2_splat_alpha_2px(s);
    const __m128i da = sse2_splat_alpha_2px(d);
    const __m128i sa_z = _mm_cmpeq_epi16(sa, zero);
    const __m128i da_z = _mm_cmpeq_epi16(da, zero);
    __m128i res;
    if (bm == PGB_BM_NORMAL) {
        res = _mm_adds_epu16(s, sse2_mul16_div65535_8(d, _mm_sub_epi16(v65535, sa)));
    } else if (bm == PGB_BM_SCREEN) {
        res = _mm_adds_epu16(_mm_sub_epi16(d, sse2_mul16_div65535_8(d, s)), s);
    } else if (bm == PGB_BM_MULTIPLY) {
        __m128i t1 = sse2_mul16_div65535_8(d, _mm_sub_epi16(v65535, sa));
        __m128i t2 = sse2_mul16_div65535_8(s, _mm_sub_epi16(v65535, da));
        __m128i t3 = sse2_mul16_div65535_8(d, s);
        res = _mm_adds_epu16(_mm_adds_epu16(t1, t2), t3);
    } else if (bm == PGB_BM_EXCLUSION) {
        const __m128i k_rgb = _mm_set_epi16(0, -1, -1, -1, 0, -1, -1, -1);
        __m128i p = sse2_mul16_div65535_8(d, s);
        __m128i rgb = _mm_adds_epu16(_mm_sub_epi16(d, p), _mm_sub_epi16(s, p));
        __m128i a_sc = _mm_adds_epu16(_mm_sub_epi16(d, p), s);
        res = sse2_select(k_rgb, rgb, a_sc);
    } else if (bm == PGB_BM_DIFFERENCE) {
        const __m128i k_rgb = _mm_set_epi16(0, -1, -1, -1, 0, -1, -1, -1);
        __m128i p1 = sse2_mul16_div65535_8(s, da);
        __m128i p2 = sse2_mul16_div65535_8(d, sa);
        __m128i m = sse2_min_epu16(p1, p2);
        __m128i rgb = _mm_adds_epu16(_mm_sub_epi16(d, m), _mm_sub_epi16(s, m));
        __m128i a_sc = _mm_adds_epu16(_mm_sub_epi16(d, p1), s);
        res = sse2_select(k_rgb, rgb, a_sc);
    } else {
        const __m128i k_rgb = _mm_set_epi16(0, -1, -1, -1, 0, -1, -1, -1);
        __m128i p1 = sse2_mul16_div65535_8(s, da);
        __m128i p2 = sse2_mul16_div65535_8(d, sa);
        __m128i m = (bm == PGB_BM_DARKEN) ? sse2_min_epu16(p1, p2) : sse2_max_epu16(p1, p2);
        __m128i t1 = sse2_mul16_div65535_8(d, _mm_sub_epi16(v65535, sa));
        __m128i t2 = sse2_mul16_div65535_8(s, _mm_sub_epi16(v65535, da));
        __m128i rgb = _mm_adds_epu16(_mm_adds_epu16(t1, t2), m);
        __m128i a_sc = _mm_adds_epu16(_mm_sub_epi16(d, p1), s);
        res = sse2_select(k_rgb, rgb, a_sc);
    }
    res = sse2_select(da_z, s, res);
    return sse2_select(sa_z, d, res);
}

/* Exact 14-bit-weight signed-bias bilinear on contiguous [p00, p10] and [p01, p11] -> int32x4 in [0..65535]. */
static inline __m128i sse2_bilerp_u16_pair(__m128i top_u16, __m128i bot_u16, int64_t fx, int64_t fy) {
    const __m128i v_sign = _mm_set1_epi16((short)0x8000);
    __m128i top = _mm_xor_si128(top_u16, v_sign);
    __m128i bot = _mm_xor_si128(bot_u16, v_sign);
    uint32_t ty = (uint32_t)(((fy & 0xFFFF) + 2) >> 2);
    uint32_t ity = 16384u - ty;
    uint32_t tx = (uint32_t)(((fx & 0xFFFF) + 2) >> 2);
    uint32_t itx = 16384u - tx;
    __m128i wy_pair = _mm_set1_epi32((int)((ty << 16) | ity));
    __m128i v_r8192 = _mm_set1_epi32(8192);
    __m128i v0_32 = _mm_srai_epi32(_mm_add_epi32(_mm_madd_epi16(_mm_unpacklo_epi16(top, bot), wy_pair), v_r8192), 14);
    __m128i v1_32 = _mm_srai_epi32(_mm_add_epi32(_mm_madd_epi16(_mm_unpackhi_epi16(top, bot), wy_pair), v_r8192), 14);
    __m128i v01 = _mm_packs_epi32(v0_32, v1_32);
    __m128i vh_lr = _mm_unpacklo_epi16(v01, _mm_srli_si128(v01, 8));
    __m128i wx_pair = _mm_set1_epi32((int)((tx << 16) | itx));
    return _mm_srai_epi32(_mm_add_epi32(_mm_madd_epi16(vh_lr, wx_pair), _mm_set1_epi32(536879104)), 14);
}
#endif

static inline bool sample_bilinear_u16_fast_in(const uint16_t *s16, const uint8_t *s8, int sw,
                                               int64_t fx, int64_t fy, uint32_t out[4]) {
    int x = (int)(fx >> 16), y = (int)(fy >> 16);
    size_t off = ((size_t)y * (size_t)sw + (size_t)x) * 4u;
    if (s16) {
        const uint16_t *p00 = s16 + off;
        const uint16_t *p01 = p00 + (size_t)sw * 4u;
        if ((p00[3] | p00[7] | p01[3] | p01[7]) == 0u) return false;
#if defined(__SSE2__)
        __m128i res = sse2_bilerp_u16_pair(_mm_loadu_si128((const __m128i *)p00),
                                           _mm_loadu_si128((const __m128i *)p01), fx, fy);
        _mm_storeu_si128((__m128i *)out, res);
#elif PGB_ARM64
        uint16x4_t res = neon_bilerp_u16_pair(vld1q_u16(p00), vld1q_u16(p01), fx, fy);
        vst1q_u32(out, vmovl_u16(res));
#else
        uint32_t tx = (uint32_t)(((fx & 0xFFFF) + 8) >> 4), itx = 4096u - tx;
        uint32_t ty = (uint32_t)(((fy & 0xFFFF) + 8) >> 4), ity = 4096u - ty;
        uint64_t w00 = (uint64_t)itx * ity, w10 = (uint64_t)tx * ity;
        uint64_t w01 = (uint64_t)itx * ty,  w11 = (uint64_t)tx * ty;
        for (int k = 0; k < 4; k++) {
            out[k] = (uint32_t)((p00[k] * w00 + p00[k + 4] * w10 + p01[k] * w01 + p01[k + 4] * w11 + (1ULL << 23)) >> 24);
        }
#endif
        return true;
    } else {
        const uint8_t *p00 = s8 + off;
        const uint8_t *p01 = p00 + (size_t)sw * 4u;
        if ((p00[3] | p00[7] | p01[3] | p01[7]) == 0u) return false;
#if defined(__SSE2__)
        __m128i t8 = _mm_loadl_epi64((const __m128i *)p00);
        __m128i b8 = _mm_loadl_epi64((const __m128i *)p01);
        __m128i res = sse2_bilerp_u16_pair(_mm_unpacklo_epi8(t8, t8), _mm_unpacklo_epi8(b8, b8), fx, fy);
        _mm_storeu_si128((__m128i *)out, res);
#elif PGB_ARM64
        uint8x8_t t8 = vld1_u8(p00), b8 = vld1_u8(p01);
        uint16x8_t t16 = vreinterpretq_u16_u8(vzip1q_u8(vcombine_u8(t8, t8), vcombine_u8(t8, t8)));
        uint16x8_t b16 = vreinterpretq_u16_u8(vzip1q_u8(vcombine_u8(b8, b8), vcombine_u8(b8, b8)));
        vst1q_u32(out, vmovl_u16(neon_bilerp_u16_pair(t16, b16, fx, fy)));
#else
        uint32_t tx = (uint32_t)(((fx & 0xFFFF) + 8) >> 4), itx = 4096u - tx;
        uint32_t ty = (uint32_t)(((fy & 0xFFFF) + 8) >> 4), ity = 4096u - ty;
        uint64_t w00 = (uint64_t)itx * ity, w10 = (uint64_t)tx * ity;
        uint64_t w01 = (uint64_t)itx * ty,  w11 = (uint64_t)tx * ty;
        for (int k = 0; k < 4; k++) {
            out[k] = (uint32_t)(((p00[k] * w00 + p00[k + 4] * w10 + p01[k] * w01 + p01[k + 4] * w11) * 257ULL + (1ULL << 23)) >> 24);
        }
#endif
        return true;
    }
}

static inline bool sample_bilinear_u16_safe(const uint16_t *s16, const uint8_t *s8, int sw, int sh,
                                            bool clamp, int64_t fx, int64_t fy, uint32_t out[4]) {
    if (clamp) {
        int64_t mx = (int64_t)(sw - 1) << 16, my = (int64_t)(sh - 1) << 16;
        fx = fx < 0 ? 0 : fx > mx ? mx : fx;
        fy = fy < 0 ? 0 : fy > my ? my : fy;
    }
    int x = (int)(fx >> 16), y = (int)(fy >> 16);
    if (PGB_LIKELY(x >= 0 && x + 1 < sw && y >= 0 && y + 1 < sh)) {
        return sample_bilinear_u16_fast_in(s16, s8, sw, fx, fy, out);
    }
    if (x < -1 || y < -1 || x >= sw || y >= sh) return false;
    uint16_t top_b[8] = { 0 }, bot_b[8] = { 0 };
    if (s16) {
        const uint16_t *r0 = y >= 0 ? s16 + (size_t)y * (size_t)sw * 4u : NULL;
        const uint16_t *r1 = y + 1 < sh ? s16 + (size_t)(y + 1) * (size_t)sw * 4u : NULL;
        if (r0 && x >= 0) memcpy(top_b,     r0 + (size_t)x * 4u, 8);
        if (r0 && x + 1 < sw) memcpy(top_b + 4, r0 + (size_t)(x + 1) * 4u, 8);
        if (r1 && x >= 0) memcpy(bot_b,     r1 + (size_t)x * 4u, 8);
        if (r1 && x + 1 < sw) memcpy(bot_b + 4, r1 + (size_t)(x + 1) * 4u, 8);
    } else {
        const uint8_t *r0 = y >= 0 ? s8 + (size_t)y * (size_t)sw * 4u : NULL;
        const uint8_t *r1 = y + 1 < sh ? s8 + (size_t)(y + 1) * (size_t)sw * 4u : NULL;
        if (r0 && x >= 0) { const uint8_t *p = r0 + (size_t)x * 4u; for (int k = 0; k < 4; k++) top_b[k] = (uint16_t)(p[k] * 257u); }
        if (r0 && x + 1 < sw) { const uint8_t *p = r0 + (size_t)(x + 1) * 4u; for (int k = 0; k < 4; k++) top_b[k + 4] = (uint16_t)(p[k] * 257u); }
        if (r1 && x >= 0) { const uint8_t *p = r1 + (size_t)x * 4u; for (int k = 0; k < 4; k++) bot_b[k] = (uint16_t)(p[k] * 257u); }
        if (r1 && x + 1 < sw) { const uint8_t *p = r1 + (size_t)(x + 1) * 4u; for (int k = 0; k < 4; k++) bot_b[k + 4] = (uint16_t)(p[k] * 257u); }
    }
    if ((top_b[3] | top_b[7] | bot_b[3] | bot_b[7]) == 0u) return false;
#if defined(__SSE2__)
    _mm_storeu_si128((__m128i *)out, sse2_bilerp_u16_pair(_mm_loadu_si128((const __m128i *)top_b),
                                                          _mm_loadu_si128((const __m128i *)bot_b), fx, fy));
#elif PGB_ARM64
    vst1q_u32(out, vmovl_u16(neon_bilerp_u16_pair(vld1q_u16(top_b), vld1q_u16(bot_b), fx, fy)));
#else
    uint32_t tx = (uint32_t)(((fx & 0xFFFF) + 8) >> 4), itx = 4096u - tx;
    uint32_t ty = (uint32_t)(((fy & 0xFFFF) + 8) >> 4), ity = 4096u - ty;
    uint64_t w00 = (uint64_t)itx * ity, w10 = (uint64_t)tx * ity;
    uint64_t w01 = (uint64_t)itx * ty,  w11 = (uint64_t)tx * ty;
    for (int k = 0; k < 4; k++) {
        out[k] = (uint32_t)((top_b[k] * w00 + top_b[k + 4] * w10 + bot_b[k] * w01 + bot_b[k + 4] * w11 + (1ULL << 23)) >> 24);
    }
#endif
    return true;
}

static inline void over_premul16(uint16_t *d, uint32_t sr, uint32_t sg, uint32_t sb, uint32_t sa) {
    if (sa == 0u) return;
    if (sa >= 65535u || d[3] == 0u) {
        d[0] = (uint16_t)sr; d[1] = (uint16_t)sg; d[2] = (uint16_t)sb; d[3] = (uint16_t)sa;
        return;
    }
#if PGB_ARM64
    uint16x4_t dv = vld1_u16(d);
    uint32x4_t prod = neon_mul16_div65535_4(dv, vdup_n_u16((uint16_t)(65535u - sa)));
    vst1_u16(d, vqadd_u16(neon_pack_u16x4(sr, sg, sb, sa), vmovn_u32(prod)));
#elif defined(__SSE2__)
    __m128i dv = _mm_loadl_epi64((const __m128i *)d);
    __m128i inv = _mm_set1_epi16((short)(65535u - sa));
    __m128i prod = sse2_mul16_div65535_4(dv, inv);
    __m128i sv = _mm_set_epi32((int)sa, (int)sb, (int)sg, (int)sr);
    _mm_storel_epi64((__m128i *)d, sse2_pack_u32_to_u16_sat(_mm_add_epi32(sv, prod)));
#else
    uint32_t inv = 65535u - sa;
    uint32_t r = sr + mul16_div65535(d[0], inv);
    uint32_t g = sg + mul16_div65535(d[1], inv);
    uint32_t b = sb + mul16_div65535(d[2], inv);
    uint32_t a = sa + mul16_div65535(d[3], inv);
    d[0] = (uint16_t)(r > 65535u ? 65535u : r);
    d[1] = (uint16_t)(g > 65535u ? 65535u : g);
    d[2] = (uint16_t)(b > 65535u ? 65535u : b);
    d[3] = (uint16_t)(a > 65535u ? 65535u : a);
#endif
}

/* Vectorized 16-bit integer premultiplied compositing for all PDF blend modes. */
static inline void blend_premul16_px(uint16_t *d, uint32_t sr, uint32_t sg, uint32_t sb, uint32_t sa, pgb_blend_mode bm) {
    if (sa == 0u) return;
    if (d[3] == 0u) {
        d[0] = (uint16_t)sr; d[1] = (uint16_t)sg; d[2] = (uint16_t)sb; d[3] = (uint16_t)sa;
        return;
    }
    if (bm == PGB_BM_NORMAL) {
        over_premul16(d, sr, sg, sb, sa);
        return;
    }
    if (bm == PGB_BM_SCREEN) {
#if PGB_ARM64
        uint16x4_t dv = vld1_u16(d), sv = neon_pack_u16x4(sr, sg, sb, sa);
        uint16x4_t p = vmovn_u32(neon_mul16_div65535_4(dv, sv));
        vst1_u16(d, vqadd_u16(vsub_u16(dv, p), sv));
#elif defined(__SSE2__)
        __m128i dv = _mm_loadl_epi64((const __m128i *)d);
        __m128i sv16 = _mm_set_epi16(0, 0, 0, 0, (short)sa, (short)sb, (short)sg, (short)sr);
        __m128i z = _mm_setzero_si128();
        __m128i sum = _mm_add_epi32(_mm_unpacklo_epi16(dv, z), _mm_unpacklo_epi16(sv16, z));
        __m128i res = _mm_sub_epi32(sum, sse2_mul16_div65535_4(dv, sv16));
        _mm_storel_epi64((__m128i *)d, sse2_pack_u32_to_u16_sat(res));
#else
        uint32_t s[4] = { sr, sg, sb, sa };
        for (int k = 0; k < 4; k++) {
            uint32_t v = (uint32_t)d[k] + s[k] - mul16_div65535(d[k], s[k]);
            d[k] = (uint16_t)(v > 65535u ? 65535u : v);
        }
#endif
        return;
    }
    if (bm == PGB_BM_MULTIPLY) {
        uint32_t da = d[3];
#if PGB_ARM64
        uint16x4_t dv = vld1_u16(d), sv = neon_pack_u16x4(sr, sg, sb, sa);
        uint16x4_t t1 = vmovn_u32(neon_mul16_div65535_4(dv, vdup_n_u16((uint16_t)(65535u - sa))));
        uint16x4_t t2 = vmovn_u32(neon_mul16_div65535_4(sv, vdup_n_u16((uint16_t)(65535u - da))));
        uint16x4_t t3 = vmovn_u32(neon_mul16_div65535_4(dv, sv));
        vst1_u16(d, vqadd_u16(vqadd_u16(t1, t2), t3));
#elif defined(__SSE2__)
        __m128i dv = _mm_loadl_epi64((const __m128i *)d);
        __m128i sv = _mm_set_epi16(0, 0, 0, 0, (short)sa, (short)sb, (short)sg, (short)sr);
        __m128i t1 = sse2_mul16_div65535_4(dv, _mm_set1_epi16((short)(65535u - sa)));
        __m128i t2 = sse2_mul16_div65535_4(sv, _mm_set1_epi16((short)(65535u - da)));
        __m128i t3 = sse2_mul16_div65535_4(dv, sv);
        _mm_storel_epi64((__m128i *)d, sse2_pack_u32_to_u16_sat(_mm_add_epi32(_mm_add_epi32(t1, t2), t3)));
#else
        uint32_t s[4] = { sr, sg, sb, sa }, inv_s = 65535u - sa, inv_d = 65535u - da;
        for (int k = 0; k < 4; k++) {
            uint32_t v = mul16_div65535(d[k], inv_s) + mul16_div65535(s[k], inv_d) + mul16_div65535(d[k], s[k]);
            d[k] = (uint16_t)(v > 65535u ? 65535u : v);
        }
#endif
        return;
    }
    if (bm == PGB_BM_EXCLUSION) {
#if PGB_ARM64
        static const uint16_t k_rgb4[4] = { 0xFFFFu, 0xFFFFu, 0xFFFFu, 0u };
        uint16x4_t dv = vld1_u16(d), sv = neon_pack_u16x4(sr, sg, sb, sa);
        uint16x4_t p = vmovn_u32(neon_mul16_div65535_4(dv, sv));
        uint16x4_t rgb = vqadd_u16(vsub_u16(dv, p), vsub_u16(sv, p));
        uint16x4_t a_sc = vqadd_u16(vsub_u16(dv, p), sv);
        vst1_u16(d, vbsl_u16(vld1_u16(k_rgb4), rgb, a_sc));
#elif defined(__SSE2__)
        const __m128i k_rgb4 = _mm_set_epi16(0, 0, 0, 0, 0, -1, -1, -1);
        __m128i dv = _mm_loadl_epi64((const __m128i *)d);
        __m128i sv = _mm_set_epi16(0, 0, 0, 0, (short)sa, (short)sb, (short)sg, (short)sr);
        __m128i p = sse2_pack_u32_to_u16_sat(sse2_mul16_div65535_4(dv, sv));
        __m128i rgb = _mm_adds_epu16(_mm_sub_epi16(dv, p), _mm_sub_epi16(sv, p));
        __m128i a_sc = _mm_adds_epu16(_mm_sub_epi16(dv, p), sv);
        _mm_storel_epi64((__m128i *)d, sse2_select(k_rgb4, rgb, a_sc));
#else
        uint32_t s[4] = { sr, sg, sb, sa };
        for (int k = 0; k < 3; k++) {
            int32_t v = (int32_t)d[k] + (int32_t)s[k] - 2 * (int32_t)mul16_div65535(d[k], s[k]);
            d[k] = (uint16_t)(v < 0 ? 0 : v > 65535 ? 65535 : v);
        }
        uint32_t a = (uint32_t)d[3] + sa - mul16_div65535(d[3], sa);
        d[3] = (uint16_t)(a > 65535u ? 65535u : a);
#endif
        return;
    }
    if (bm == PGB_BM_DIFFERENCE) {
        uint32_t da = d[3];
#if PGB_ARM64
        static const uint16_t k_rgb4[4] = { 0xFFFFu, 0xFFFFu, 0xFFFFu, 0u };
        uint16x4_t dv = vld1_u16(d), sv = neon_pack_u16x4(sr, sg, sb, sa);
        uint16x4_t p1 = vmovn_u32(neon_mul16_div65535_4(sv, vdup_n_u16((uint16_t)da)));
        uint16x4_t p2 = vmovn_u32(neon_mul16_div65535_4(dv, vdup_n_u16((uint16_t)sa)));
        uint16x4_t m = vmin_u16(p1, p2);
        uint16x4_t rgb = vqadd_u16(vsub_u16(dv, m), vsub_u16(sv, m));
        uint16x4_t a_sc = vqadd_u16(vsub_u16(dv, p1), sv);
        vst1_u16(d, vbsl_u16(vld1_u16(k_rgb4), rgb, a_sc));
#elif defined(__SSE2__)
        const __m128i k_rgb4 = _mm_set_epi16(0, 0, 0, 0, 0, -1, -1, -1);
        __m128i dv = _mm_loadl_epi64((const __m128i *)d);
        __m128i sv = _mm_set_epi16(0, 0, 0, 0, (short)sa, (short)sb, (short)sg, (short)sr);
        __m128i p1 = sse2_pack_u32_to_u16_sat(sse2_mul16_div65535_4(sv, _mm_set1_epi16((short)da)));
        __m128i p2 = sse2_pack_u32_to_u16_sat(sse2_mul16_div65535_4(dv, _mm_set1_epi16((short)sa)));
        __m128i m = sse2_min_epu16(p1, p2);
        __m128i rgb = _mm_adds_epu16(_mm_sub_epi16(dv, m), _mm_sub_epi16(sv, m));
        __m128i a_sc = _mm_adds_epu16(_mm_sub_epi16(dv, p1), sv);
        _mm_storel_epi64((__m128i *)d, sse2_select(k_rgb4, rgb, a_sc));
#else
        uint32_t s[4] = { sr, sg, sb, sa };
        for (int k = 0; k < 3; k++) {
            uint32_t p1 = mul16_div65535(s[k], da), p2 = mul16_div65535(d[k], sa);
            int32_t v = (int32_t)d[k] + (int32_t)s[k] - 2 * (int32_t)(p1 < p2 ? p1 : p2);
            d[k] = (uint16_t)(v < 0 ? 0 : v > 65535 ? 65535 : v);
        }
        uint32_t a = da + sa - mul16_div65535(da, sa);
        d[3] = (uint16_t)(a > 65535u ? 65535u : a);
#endif
        return;
    }
    if (bm == PGB_BM_DARKEN || bm == PGB_BM_LIGHTEN) {
        uint32_t da = d[3];
#if PGB_ARM64
        static const uint16_t k_rgb4[4] = { 0xFFFFu, 0xFFFFu, 0xFFFFu, 0u };
        uint16x4_t dv = vld1_u16(d), sv = neon_pack_u16x4(sr, sg, sb, sa);
        uint16x4_t p1 = vmovn_u32(neon_mul16_div65535_4(sv, vdup_n_u16((uint16_t)da)));
        uint16x4_t p2 = vmovn_u32(neon_mul16_div65535_4(dv, vdup_n_u16((uint16_t)sa)));
        uint16x4_t m = (bm == PGB_BM_DARKEN) ? vmin_u16(p1, p2) : vmax_u16(p1, p2);
        uint16x4_t t1 = vmovn_u32(neon_mul16_div65535_4(dv, vdup_n_u16((uint16_t)(65535u - sa))));
        uint16x4_t t2 = vmovn_u32(neon_mul16_div65535_4(sv, vdup_n_u16((uint16_t)(65535u - da))));
        uint16x4_t rgb = vqadd_u16(vqadd_u16(t1, t2), m);
        uint16x4_t a_sc = vqadd_u16(vsub_u16(dv, p1), sv);
        vst1_u16(d, vbsl_u16(vld1_u16(k_rgb4), rgb, a_sc));
#elif defined(__SSE2__)
        const __m128i k_rgb4 = _mm_set_epi16(0, 0, 0, 0, 0, -1, -1, -1);
        __m128i dv = _mm_loadl_epi64((const __m128i *)d);
        __m128i sv = _mm_set_epi16(0, 0, 0, 0, (short)sa, (short)sb, (short)sg, (short)sr);
        __m128i p1 = sse2_pack_u32_to_u16_sat(sse2_mul16_div65535_4(sv, _mm_set1_epi16((short)da)));
        __m128i p2 = sse2_pack_u32_to_u16_sat(sse2_mul16_div65535_4(dv, _mm_set1_epi16((short)sa)));
        __m128i m = (bm == PGB_BM_DARKEN) ? sse2_min_epu16(p1, p2) : sse2_max_epu16(p1, p2);
        __m128i t1 = sse2_pack_u32_to_u16_sat(sse2_mul16_div65535_4(dv, _mm_set1_epi16((short)(65535u - sa))));
        __m128i t2 = sse2_pack_u32_to_u16_sat(sse2_mul16_div65535_4(sv, _mm_set1_epi16((short)(65535u - da))));
        __m128i rgb = _mm_adds_epu16(_mm_adds_epu16(t1, t2), m);
        __m128i a_sc = _mm_adds_epu16(_mm_sub_epi16(dv, p1), sv);
        _mm_storel_epi64((__m128i *)d, sse2_select(k_rgb4, rgb, a_sc));
#else
        uint32_t s[4] = { sr, sg, sb, sa }, inv_s = 65535u - sa, inv_d = 65535u - da;
        bool is_dark = (bm == PGB_BM_DARKEN);
        for (int k = 0; k < 3; k++) {
            uint32_t p1 = mul16_div65535(s[k], da), p2 = mul16_div65535(d[k], sa);
            uint32_t m = is_dark ? (p1 < p2 ? p1 : p2) : (p1 > p2 ? p1 : p2);
            uint32_t v = mul16_div65535(d[k], inv_s) + mul16_div65535(s[k], inv_d) + m;
            d[k] = (uint16_t)(v > 65535u ? 65535u : v);
        }
        uint32_t a = da + sa - mul16_div65535(da, sa);
        d[3] = (uint16_t)(a > 65535u ? 65535u : a);
#endif
        return;
    }
    const float inv = 1.0f / 65535.0f;
    float dp[4] = { d[0] * inv, d[1] * inv, d[2] * inv, d[3] * inv };
    float sp[4] = { sr * inv, sg * inv, sb * inv, sa * inv };
    blend_premul_f(dp, sp, bm);
    d[0] = pgb_f2u16(dp[0]); d[1] = pgb_f2u16(dp[1]); d[2] = pgb_f2u16(dp[2]); d[3] = pgb_f2u16(dp[3]);
}

static inline void blend_premul16_to_u8(uint8_t *q, uint32_t sr, uint32_t sg, uint32_t sb, uint32_t sa, pgb_blend_mode bm) {
    if (sa == 0u) return;
    if (q[3] == 0u || (bm == PGB_BM_NORMAL && sa >= 65535u)) {
        q[0] = u16_to_u8_exact(sr); q[1] = u16_to_u8_exact(sg);
        q[2] = u16_to_u8_exact(sb); q[3] = u16_to_u8_exact(sa);
        return;
    }
    uint16_t tmp[4] = { (uint16_t)(q[0] * 257u), (uint16_t)(q[1] * 257u),
                        (uint16_t)(q[2] * 257u), (uint16_t)(q[3] * 257u) };
    blend_premul16_px(tmp, sr, sg, sb, sa, bm);
#if PGB_ARM64
    uint32_t u = neon_u16_to_u8_4(vld1_u16(tmp));
    memcpy(q, &u, 4);
#elif defined(__SSE2__)
    uint32_t u = sse2_u16_to_u8_4(_mm_loadl_epi64((const __m128i *)tmp));
    memcpy(q, &u, 4);
#else
    q[0] = u16_to_u8_exact(tmp[0]); q[1] = u16_to_u8_exact(tmp[1]);
    q[2] = u16_to_u8_exact(tmp[2]); q[3] = u16_to_u8_exact(tmp[3]);
#endif
}

#if PGB_ARM64 || defined(__SSE2__)
static inline bool is_fast_int_bm16(pgb_blend_mode bm) {
    return bm == PGB_BM_NORMAL || bm == PGB_BM_SCREEN || bm == PGB_BM_MULTIPLY
        || bm == PGB_BM_EXCLUSION || bm == PGB_BM_DIFFERENCE
        || bm == PGB_BM_DARKEN || bm == PGB_BM_LIGHTEN;
}

static PGB_ALWAYS_INLINE void comp_surf_hi_row_1to1_int(uint16_t *d16row, uint8_t *d8row,
                                                        const uint16_t *s16row, const uint8_t *s8row,
                                                        int xa, int xb, const uint8_t *crow, int rcx0,
                                                        const uint8_t *mrow, uint32_t alpha_u16,
                                                        bool no_masks, pgb_blend_mode bm) {
    int x = xa;
    if (bm == PGB_BM_NORMAL && no_masks && d16row && s16row) {
        while (x + 2 <= xb) {
            while (x + 4 <= xb && (s16row[(size_t)x * 4u + 3u] | s16row[(size_t)x * 4u + 7u] |
                                   s16row[(size_t)x * 4u + 11u] | s16row[(size_t)x * 4u + 15u]) == 0u) x += 4;
            if (x + 2 > xb) break;
            const uint16_t *q = s16row + (size_t)x * 4u;
            uint16_t a0 = q[3], a1 = q[7];
            if ((a0 | a1) == 0u) { x += 2; continue; }
            uint16_t *dst = d16row + (size_t)x * 4u;
            if ((a0 & a1) == 65535u) {
#if PGB_ARM64
                vst1q_u16(dst, vld1q_u16(q));
#else
                _mm_storeu_si128((__m128i *)dst, _mm_loadu_si128((const __m128i *)q));
#endif
            } else {
#if PGB_ARM64
                uint16x8_t sv = vld1q_u16(q);
                uint16x8_t dv = vld1q_u16(dst);
                vst1q_u16(dst, neon_blend_premul16_2px(dv, sv, PGB_BM_NORMAL));
#else
                __m128i sv = _mm_loadu_si128((const __m128i *)q);
                __m128i dv = _mm_loadu_si128((const __m128i *)dst);
                _mm_storeu_si128((__m128i *)dst, sse2_blend_premul16_2px(dv, sv, PGB_BM_NORMAL));
#endif
            }
            x += 2;
        }
        if (x < xb) {
            const uint16_t *q = s16row + (size_t)x * 4u;
            if (q[3] != 0u) over_premul16(d16row + (size_t)x * 4u, q[0], q[1], q[2], q[3]);
        }
        return;
    }

    for (; x + 2 <= xb; x += 2) {
        if (crow && (crow[x - rcx0] | crow[x + 1 - rcx0]) == 0u) continue;
        if (mrow && (mrow[x] | mrow[x + 1]) == 0u) continue;
#if PGB_ARM64
        uint16x8_t sv;
        if (s16row) {
            const uint16_t *q = s16row + (size_t)x * 4u;
            if ((q[3] | q[7]) == 0u) continue;
            sv = vld1q_u16(q);
        } else {
            const uint8_t *q = s8row + (size_t)x * 4u;
            if ((q[3] | q[7]) == 0u) continue;
            sv = neon_u8_to_u16_2px(q);
        }
        if (!no_masks) {
            uint32_t sc0 = alpha_u16, sc1 = alpha_u16;
            if (crow) {
                sc0 = mul16_div65535(sc0, (uint32_t)crow[x - rcx0] * 257u);
                sc1 = mul16_div65535(sc1, (uint32_t)crow[x + 1 - rcx0] * 257u);
            }
            if (mrow) {
                sc0 = mul16_div65535(sc0, (uint32_t)mrow[x] * 257u);
                sc1 = mul16_div65535(sc1, (uint32_t)mrow[x + 1] * 257u);
            }
            if ((sc0 | sc1) == 0u) continue;
            if ((sc0 & sc1) < 65535u) {
                uint16x8_t scv = vcombine_u16(vdup_n_u16((uint16_t)sc0), vdup_n_u16((uint16_t)sc1));
                sv = neon_mul16_div65535_8(sv, scv);
            }
        }
        if (d16row) {
            uint16_t *dst = d16row + (size_t)x * 4u;
            vst1q_u16(dst, neon_blend_premul16_2px(vld1q_u16(dst), sv, bm));
        } else {
            uint8_t *dst = d8row + (size_t)x * 4u;
            uint16x8_t dv = neon_u8_to_u16_2px(dst);
            vst1_u8(dst, neon_u16_to_u8_8(neon_blend_premul16_2px(dv, sv, bm)));
        }
#else
        __m128i sv;
        if (s16row) {
            const uint16_t *q = s16row + (size_t)x * 4u;
            if ((q[3] | q[7]) == 0u) continue;
            sv = _mm_loadu_si128((const __m128i *)q);
        } else {
            const uint8_t *q = s8row + (size_t)x * 4u;
            if ((q[3] | q[7]) == 0u) continue;
            sv = sse2_u8_to_u16_2px(q);
        }
        if (!no_masks) {
            uint32_t sc0 = alpha_u16, sc1 = alpha_u16;
            if (crow) {
                sc0 = mul16_div65535(sc0, (uint32_t)crow[x - rcx0] * 257u);
                sc1 = mul16_div65535(sc1, (uint32_t)crow[x + 1 - rcx0] * 257u);
            }
            if (mrow) {
                sc0 = mul16_div65535(sc0, (uint32_t)mrow[x] * 257u);
                sc1 = mul16_div65535(sc1, (uint32_t)mrow[x + 1] * 257u);
            }
            if ((sc0 | sc1) == 0u) continue;
            if ((sc0 & sc1) < 65535u) {
                __m128i scv = _mm_unpacklo_epi64(_mm_set1_epi16((short)sc0), _mm_set1_epi16((short)sc1));
                sv = sse2_mul16_div65535_8(sv, scv);
            }
        }
        if (d16row) {
            uint16_t *dst = d16row + (size_t)x * 4u;
            _mm_storeu_si128((__m128i *)dst, sse2_blend_premul16_2px(_mm_loadu_si128((const __m128i *)dst), sv, bm));
        } else {
            uint8_t *dst = d8row + (size_t)x * 4u;
            __m128i dv = sse2_u8_to_u16_2px(dst);
            _mm_storel_epi64((__m128i *)dst, sse2_u16_to_u8_8(sse2_blend_premul16_2px(dv, sv, bm)));
        }
#endif
    }
    if (x < xb) {
        if (crow && crow[x - rcx0] == 0u) return;
        if (mrow && mrow[x] == 0u) return;
        uint32_t sr, sg, sb, sa;
        if (s16row) {
            const uint16_t *q = s16row + (size_t)x * 4u;
            sa = q[3];
            if (sa == 0u) return;
            sr = q[0]; sg = q[1]; sb = q[2];
        } else {
            const uint8_t *q = s8row + (size_t)x * 4u;
            sa = q[3];
            if (sa == 0u) return;
            sr = q[0] * 257u; sg = q[1] * 257u; sb = q[2] * 257u; sa *= 257u;
        }
        if (!no_masks) {
            uint32_t sc = alpha_u16;
            if (crow) sc = mul16_div65535(sc, (uint32_t)crow[x - rcx0] * 257u);
            if (mrow) sc = mul16_div65535(sc, (uint32_t)mrow[x] * 257u);
            if (sc == 0u) return;
            if (sc < 65535u) {
                sr = mul16_div65535(sr, sc); sg = mul16_div65535(sg, sc);
                sb = mul16_div65535(sb, sc); sa = mul16_div65535(sa, sc);
                if (sa == 0u) return;
            }
        }
        if (d16row) blend_premul16_px(d16row + (size_t)x * 4u, sr, sg, sb, sa, bm);
        else blend_premul16_to_u8(d8row + (size_t)x * 4u, sr, sg, sb, sa, bm);
    }
}
#endif

static void comp_surf_hi_row_1to1(uint16_t *d16row, uint8_t *d8row,
                                  const uint16_t *s16row, const uint8_t *s8row,
                                  int xa, int xb, const uint8_t *crow, int rcx0,
                                  const uint8_t *mrow, uint32_t alpha_u16,
                                  bool no_masks, pgb_blend_mode bm) {
    if (d16row) pgb_own_pages(d16row + (size_t)xa * 4u, (size_t)(xb - xa) * 4u * sizeof(uint16_t));
#if PGB_ARM64 || defined(__SSE2__)
    switch (bm) {
    case PGB_BM_NORMAL:
        comp_surf_hi_row_1to1_int(d16row, d8row, s16row, s8row, xa, xb, crow, rcx0, mrow, alpha_u16, no_masks, PGB_BM_NORMAL);
        return;
    case PGB_BM_SCREEN:
        comp_surf_hi_row_1to1_int(d16row, d8row, s16row, s8row, xa, xb, crow, rcx0, mrow, alpha_u16, no_masks, PGB_BM_SCREEN);
        return;
    case PGB_BM_MULTIPLY:
        comp_surf_hi_row_1to1_int(d16row, d8row, s16row, s8row, xa, xb, crow, rcx0, mrow, alpha_u16, no_masks, PGB_BM_MULTIPLY);
        return;
    case PGB_BM_EXCLUSION:
        comp_surf_hi_row_1to1_int(d16row, d8row, s16row, s8row, xa, xb, crow, rcx0, mrow, alpha_u16, no_masks, PGB_BM_EXCLUSION);
        return;
    case PGB_BM_DIFFERENCE:
        comp_surf_hi_row_1to1_int(d16row, d8row, s16row, s8row, xa, xb, crow, rcx0, mrow, alpha_u16, no_masks, PGB_BM_DIFFERENCE);
        return;
    case PGB_BM_DARKEN:
        comp_surf_hi_row_1to1_int(d16row, d8row, s16row, s8row, xa, xb, crow, rcx0, mrow, alpha_u16, no_masks, PGB_BM_DARKEN);
        return;
    case PGB_BM_LIGHTEN:
        comp_surf_hi_row_1to1_int(d16row, d8row, s16row, s8row, xa, xb, crow, rcx0, mrow, alpha_u16, no_masks, PGB_BM_LIGHTEN);
        return;
    default:
        break;
    }
#endif
    for (int x = xa; x < xb; x++) {
        if (crow && crow[x - rcx0] == 0u) continue;
        if (mrow && mrow[x] == 0u) continue;
        uint32_t sr, sg, sb, sa;
        if (s16row) {
            const uint16_t *q = s16row + (size_t)x * 4u;
            sa = q[3];
            if (sa == 0u) continue;
            sr = q[0]; sg = q[1]; sb = q[2];
        } else {
            const uint8_t *q = s8row + (size_t)x * 4u;
            sa = q[3];
            if (sa == 0u) continue;
            sr = q[0] * 257u; sg = q[1] * 257u; sb = q[2] * 257u; sa *= 257u;
        }
        if (!no_masks) {
            uint32_t sc = alpha_u16;
            if (crow) sc = mul16_div65535(sc, (uint32_t)crow[x - rcx0] * 257u);
            if (mrow) sc = mul16_div65535(sc, (uint32_t)mrow[x] * 257u);
            if (sc == 0u) continue;
            if (sc < 65535u) {
                sr = mul16_div65535(sr, sc); sg = mul16_div65535(sg, sc);
                sb = mul16_div65535(sb, sc); sa = mul16_div65535(sa, sc);
                if (sa == 0u) continue;
            }
        }
        if (d16row) blend_premul16_px(d16row + (size_t)x * 4u, sr, sg, sb, sa, bm);
        else blend_premul16_to_u8(d8row + (size_t)x * 4u, sr, sg, sb, sa, bm);
    }
}

/* Vertically reduce 16-bit rows [v->from..v->to] without v->inv (applied in horizontal pass). */
static void box_vert_reduce_u16_f32(const uint16_t *s16, int sw, int su0, int sw_act,
                                    const box_span *v, float *vbuf, uint16_t *out_or_a, uint16_t *out_and_a) {
    uint16_t or_a = 0u, and_a = 65535u;
    const float wf = v->first, wl = v->last;
    const uint16_t *r0 = s16 + ((size_t)v->from * (size_t)sw + (size_t)su0) * 4u;
    if (v->from == v->to) {
        int i = 0;
#if PGB_ARM64
        uint16x8_t vor = vdupq_n_u16(0u), vand = vdupq_n_u16(65535u);
        for (; i + 2 <= sw_act; i += 2) {
            uint16x8_t a = vld1q_u16(r0 + (size_t)i * 4u);
            vor = vorrq_u16(vor, a); vand = vandq_u16(vand, a);
            float *dst = vbuf + (size_t)i * 4u;
            vst1q_f32(dst + 0, vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(a))), wf));
            vst1q_f32(dst + 4, vmulq_n_f32(vcvtq_f32_u32(vmovl_high_u16(a)), wf));
        }
        or_a = (uint16_t)(vgetq_lane_u16(vor, 3) | vgetq_lane_u16(vor, 7));
        and_a = (uint16_t)(vgetq_lane_u16(vand, 3) & vgetq_lane_u16(vand, 7));
#elif defined(__SSE2__)
        const __m128i zero = _mm_setzero_si128();
        const __m128 vwf = _mm_set1_ps(wf);
        __m128i vor = zero, vand = _mm_set1_epi16(-1);
        for (; i + 2 <= sw_act; i += 2) {
            __m128i a = _mm_loadu_si128((const __m128i *)(r0 + (size_t)i * 4u));
            vor = _mm_or_si128(vor, a); vand = _mm_and_si128(vand, a);
            float *dst = vbuf + (size_t)i * 4u;
            _mm_storeu_ps(dst + 0, _mm_mul_ps(_mm_cvtepi32_ps(_mm_unpacklo_epi16(a, zero)), vwf));
            _mm_storeu_ps(dst + 4, _mm_mul_ps(_mm_cvtepi32_ps(_mm_unpackhi_epi16(a, zero)), vwf));
        }
        uint16_t orb[8], andb[8];
        _mm_storeu_si128((__m128i *)orb, vor); _mm_storeu_si128((__m128i *)andb, vand);
        or_a = (uint16_t)(orb[3] | orb[7]); and_a = (uint16_t)(andb[3] & andb[7]);
#endif
        for (; i < sw_act; i++) {
            const uint16_t *p = r0 + (size_t)i * 4u;
            or_a |= p[3]; and_a &= p[3];
            float *dst = vbuf + (size_t)i * 4u;
            for (int k = 0; k < 4; k++) dst[k] = (float)p[k] * wf;
        }
        *out_or_a = or_a; *out_and_a = and_a;
        return;
    }
    const uint16_t *rl = s16 + ((size_t)v->to * (size_t)sw + (size_t)su0) * 4u;
    const int32_t n_mid = v->to - v->from - 1;
#if PGB_ARM64
    if (n_mid <= 16) {
        const size_t stride_u16 = (size_t)sw * 4u;
        uint16x8_t vor = vdupq_n_u16(0u), vand = vdupq_n_u16(65535u);
        int i = 0;
        for (; i + 2 <= sw_act; i += 2) {
            const uint16_t *p = r0 + (size_t)i * 4u;
            uint16x8_t a0 = vld1q_u16(p);
            vor = vorrq_u16(vor, a0); vand = vandq_u16(vand, a0);
            uint32x4_t m0 = vdupq_n_u32(0u), m1 = vdupq_n_u32(0u);
            const uint16_t *pm = p + stride_u16;
            for (int32_t k = 0; k < n_mid; k++, pm += stride_u16) {
                uint16x8_t am = vld1q_u16(pm);
                vor = vorrq_u16(vor, am); vand = vandq_u16(vand, am);
                m0 = vaddw_u16(m0, vget_low_u16(am));
                m1 = vaddw_high_u16(m1, am);
            }
            uint16x8_t al = vld1q_u16(rl + (size_t)i * 4u);
            vor = vorrq_u16(vor, al); vand = vandq_u16(vand, al);
            float *dst = vbuf + (size_t)i * 4u;
            vst1q_f32(dst + 0, vmlaq_n_f32(vmlaq_n_f32(vcvtq_f32_u32(m0), vcvtq_f32_u32(vmovl_u16(vget_low_u16(a0))), wf), vcvtq_f32_u32(vmovl_u16(vget_low_u16(al))), wl));
            vst1q_f32(dst + 4, vmlaq_n_f32(vmlaq_n_f32(vcvtq_f32_u32(m1), vcvtq_f32_u32(vmovl_high_u16(a0)),            wf), vcvtq_f32_u32(vmovl_high_u16(al)),            wl));
        }
        or_a = (uint16_t)(vgetq_lane_u16(vor, 3) | vgetq_lane_u16(vor, 7));
        and_a = (uint16_t)(vgetq_lane_u16(vand, 3) & vgetq_lane_u16(vand, 7));
        for (; i < sw_act; i++) {
            const uint16_t *p0 = r0 + (size_t)i * 4u, *pl = rl + (size_t)i * 4u;
            or_a |= (uint16_t)(p0[3] | pl[3]); and_a &= (uint16_t)(p0[3] & pl[3]);
            uint32_t mid[4] = { 0, 0, 0, 0 };
            const uint16_t *pm = p0 + stride_u16;
            for (int32_t k = 0; k < n_mid; k++, pm += stride_u16) {
                or_a |= pm[3]; and_a &= pm[3];
                for (int c = 0; c < 4; c++) mid[c] += pm[c];
            }
            float *dst = vbuf + (size_t)i * 4u;
            for (int c = 0; c < 4; c++) dst[c] = (float)p0[c] * wf + (float)mid[c] + (float)pl[c] * wl;
        }
        *out_or_a = or_a; *out_and_a = and_a;
        return;
    }
    uint16x8_t vor = vdupq_n_u16(0u), vand = vdupq_n_u16(65535u);
    int i = 0;
    for (; i + 2 <= sw_act; i += 2) {
        uint16x8_t a = vld1q_u16(r0 + (size_t)i * 4u);
        vor = vorrq_u16(vor, a); vand = vandq_u16(vand, a);
        float *dst = vbuf + (size_t)i * 4u;
        vst1q_f32(dst + 0, vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(a))), wf));
        vst1q_f32(dst + 4, vmulq_n_f32(vcvtq_f32_u32(vmovl_high_u16(a)), wf));
    }
    for (; i < sw_act; i++) {
        const uint16_t *p = r0 + (size_t)i * 4u;
        or_a |= p[3]; and_a &= p[3];
        float *dst = vbuf + (size_t)i * 4u;
        for (int k = 0; k < 4; k++) dst[k] = (float)p[k] * wf;
    }
    for (int32_t ry = v->from + 1; ry < v->to; ry++) {
        const uint16_t *rm = s16 + ((size_t)ry * (size_t)sw + (size_t)su0) * 4u;
        int j = 0;
        for (; j + 2 <= sw_act; j += 2) {
            uint16x8_t a = vld1q_u16(rm + (size_t)j * 4u);
            vor = vorrq_u16(vor, a); vand = vandq_u16(vand, a);
            float *dst = vbuf + (size_t)j * 4u;
            vst1q_f32(dst + 0, vaddq_f32(vld1q_f32(dst + 0), vcvtq_f32_u32(vmovl_u16(vget_low_u16(a)))));
            vst1q_f32(dst + 4, vaddq_f32(vld1q_f32(dst + 4), vcvtq_f32_u32(vmovl_high_u16(a))));
        }
        for (; j < sw_act; j++) {
            const uint16_t *p = rm + (size_t)j * 4u;
            or_a |= p[3]; and_a &= p[3];
            float *dst = vbuf + (size_t)j * 4u;
            for (int k = 0; k < 4; k++) dst[k] += (float)p[k];
        }
    }
    i = 0;
    for (; i + 2 <= sw_act; i += 2) {
        uint16x8_t a = vld1q_u16(rl + (size_t)i * 4u);
        vor = vorrq_u16(vor, a); vand = vandq_u16(vand, a);
        float *dst = vbuf + (size_t)i * 4u;
        vst1q_f32(dst + 0, vmlaq_n_f32(vld1q_f32(dst + 0), vcvtq_f32_u32(vmovl_u16(vget_low_u16(a))), wl));
        vst1q_f32(dst + 4, vmlaq_n_f32(vld1q_f32(dst + 4), vcvtq_f32_u32(vmovl_high_u16(a)), wl));
    }
    for (; i < sw_act; i++) {
        const uint16_t *p = rl + (size_t)i * 4u;
        or_a |= p[3]; and_a &= p[3];
        float *dst = vbuf + (size_t)i * 4u;
        for (int k = 0; k < 4; k++) dst[k] += (float)p[k] * wl;
    }
    or_a |= (uint16_t)(vgetq_lane_u16(vor, 3) | vgetq_lane_u16(vor, 7));
    and_a &= (uint16_t)(vgetq_lane_u16(vand, 3) & vgetq_lane_u16(vand, 7));
#elif defined(__SSE2__)
    const __m128i zero = _mm_setzero_si128();
    const __m128 vwf = _mm_set1_ps(wf), vwl = _mm_set1_ps(wl);
    if (n_mid <= 16) {
        const size_t stride_u16 = (size_t)sw * 4u;
        __m128i vor = zero, vand = _mm_set1_epi16(-1);
        int i = 0;
        for (; i + 2 <= sw_act; i += 2) {
            const uint16_t *p = r0 + (size_t)i * 4u;
            __m128i a0 = _mm_loadu_si128((const __m128i *)p);
            vor = _mm_or_si128(vor, a0); vand = _mm_and_si128(vand, a0);
            __m128i m0 = zero, m1 = zero;
            const uint16_t *pm = p + stride_u16;
            for (int32_t k = 0; k < n_mid; k++, pm += stride_u16) {
                __m128i am = _mm_loadu_si128((const __m128i *)pm);
                vor = _mm_or_si128(vor, am); vand = _mm_and_si128(vand, am);
                m0 = _mm_add_epi32(m0, _mm_unpacklo_epi16(am, zero));
                m1 = _mm_add_epi32(m1, _mm_unpackhi_epi16(am, zero));
            }
            __m128i al = _mm_loadu_si128((const __m128i *)(rl + (size_t)i * 4u));
            vor = _mm_or_si128(vor, al); vand = _mm_and_si128(vand, al);
            float *dst = vbuf + (size_t)i * 4u;
            _mm_storeu_ps(dst + 0, _mm_add_ps(_mm_add_ps(_mm_cvtepi32_ps(m0), _mm_mul_ps(_mm_cvtepi32_ps(_mm_unpacklo_epi16(a0, zero)), vwf)), _mm_mul_ps(_mm_cvtepi32_ps(_mm_unpacklo_epi16(al, zero)), vwl)));
            _mm_storeu_ps(dst + 4, _mm_add_ps(_mm_add_ps(_mm_cvtepi32_ps(m1), _mm_mul_ps(_mm_cvtepi32_ps(_mm_unpackhi_epi16(a0, zero)), vwf)), _mm_mul_ps(_mm_cvtepi32_ps(_mm_unpackhi_epi16(al, zero)), vwl)));
        }
        uint16_t orb[8], andb[8];
        _mm_storeu_si128((__m128i *)orb, vor); _mm_storeu_si128((__m128i *)andb, vand);
        or_a = (uint16_t)(orb[3] | orb[7]); and_a = (uint16_t)(andb[3] & andb[7]);
        for (; i < sw_act; i++) {
            const uint16_t *p0 = r0 + (size_t)i * 4u, *pl = rl + (size_t)i * 4u;
            or_a |= (uint16_t)(p0[3] | pl[3]); and_a &= (uint16_t)(p0[3] & pl[3]);
            uint32_t mid[4] = { 0, 0, 0, 0 };
            const uint16_t *pm = p0 + stride_u16;
            for (int32_t k = 0; k < n_mid; k++, pm += stride_u16) {
                or_a |= pm[3]; and_a &= pm[3];
                for (int c = 0; c < 4; c++) mid[c] += pm[c];
            }
            float *dst = vbuf + (size_t)i * 4u;
            for (int c = 0; c < 4; c++) dst[c] = (float)p0[c] * wf + (float)mid[c] + (float)pl[c] * wl;
        }
        *out_or_a = or_a; *out_and_a = and_a;
        return;
    }
    __m128i vor = zero, vand = _mm_set1_epi16(-1);
    int i = 0;
    for (; i + 2 <= sw_act; i += 2) {
        __m128i a = _mm_loadu_si128((const __m128i *)(r0 + (size_t)i * 4u));
        vor = _mm_or_si128(vor, a); vand = _mm_and_si128(vand, a);
        float *dst = vbuf + (size_t)i * 4u;
        _mm_storeu_ps(dst + 0, _mm_mul_ps(_mm_cvtepi32_ps(_mm_unpacklo_epi16(a, zero)), vwf));
        _mm_storeu_ps(dst + 4, _mm_mul_ps(_mm_cvtepi32_ps(_mm_unpackhi_epi16(a, zero)), vwf));
    }
    for (; i < sw_act; i++) {
        const uint16_t *p = r0 + (size_t)i * 4u;
        or_a |= p[3]; and_a &= p[3];
        float *dst = vbuf + (size_t)i * 4u;
        for (int k = 0; k < 4; k++) dst[k] = (float)p[k] * wf;
    }
    for (int32_t ry = v->from + 1; ry < v->to; ry++) {
        const uint16_t *rm = s16 + ((size_t)ry * (size_t)sw + (size_t)su0) * 4u;
        int j = 0;
        for (; j + 2 <= sw_act; j += 2) {
            __m128i a = _mm_loadu_si128((const __m128i *)(rm + (size_t)j * 4u));
            vor = _mm_or_si128(vor, a); vand = _mm_and_si128(vand, a);
            float *dst = vbuf + (size_t)j * 4u;
            _mm_storeu_ps(dst + 0, _mm_add_ps(_mm_loadu_ps(dst + 0), _mm_cvtepi32_ps(_mm_unpacklo_epi16(a, zero))));
            _mm_storeu_ps(dst + 4, _mm_add_ps(_mm_loadu_ps(dst + 4), _mm_cvtepi32_ps(_mm_unpackhi_epi16(a, zero))));
        }
        for (; j < sw_act; j++) {
            const uint16_t *p = rm + (size_t)j * 4u;
            or_a |= p[3]; and_a &= p[3];
            float *dst = vbuf + (size_t)j * 4u;
            for (int k = 0; k < 4; k++) dst[k] += (float)p[k];
        }
    }
    i = 0;
    for (; i + 2 <= sw_act; i += 2) {
        __m128i a = _mm_loadu_si128((const __m128i *)(rl + (size_t)i * 4u));
        vor = _mm_or_si128(vor, a); vand = _mm_and_si128(vand, a);
        float *dst = vbuf + (size_t)i * 4u;
        _mm_storeu_ps(dst + 0, _mm_add_ps(_mm_loadu_ps(dst + 0), _mm_mul_ps(_mm_cvtepi32_ps(_mm_unpacklo_epi16(a, zero)), vwl)));
        _mm_storeu_ps(dst + 4, _mm_add_ps(_mm_loadu_ps(dst + 4), _mm_mul_ps(_mm_cvtepi32_ps(_mm_unpackhi_epi16(a, zero)), vwl)));
    }
    for (; i < sw_act; i++) {
        const uint16_t *p = rl + (size_t)i * 4u;
        or_a |= p[3]; and_a &= p[3];
        float *dst = vbuf + (size_t)i * 4u;
        for (int k = 0; k < 4; k++) dst[k] += (float)p[k] * wl;
    }
    uint16_t orb[8], andb[8];
    _mm_storeu_si128((__m128i *)orb, vor); _mm_storeu_si128((__m128i *)andb, vand);
    or_a |= (uint16_t)(orb[3] | orb[7]); and_a &= (uint16_t)(andb[3] & andb[7]);
#else
    (void)n_mid;
    for (int i = 0; i < sw_act; i++) {
        const uint16_t *p = r0 + (size_t)i * 4u;
        or_a |= p[3]; and_a &= p[3];
        float *dst = vbuf + (size_t)i * 4u;
        for (int k = 0; k < 4; k++) dst[k] = (float)p[k] * wf;
    }
    for (int32_t ry = v->from + 1; ry < v->to; ry++) {
        const uint16_t *rm = s16 + ((size_t)ry * (size_t)sw + (size_t)su0) * 4u;
        for (int i = 0; i < sw_act; i++) {
            const uint16_t *p = rm + (size_t)i * 4u;
            or_a |= p[3]; and_a &= p[3];
            float *dst = vbuf + (size_t)i * 4u;
            for (int k = 0; k < 4; k++) dst[k] += (float)p[k];
        }
    }
    for (int i = 0; i < sw_act; i++) {
        const uint16_t *p = rl + (size_t)i * 4u;
        or_a |= p[3]; and_a &= p[3];
        float *dst = vbuf + (size_t)i * 4u;
        for (int k = 0; k < 4; k++) dst[k] += (float)p[k] * wl;
    }
#endif
    *out_or_a = or_a;
    *out_and_a = and_a;
}

#if PGB_ARM64
static PGB_ALWAYS_INLINE uint16x4_t neon_box_horiz_u16_1px(const float *vbuf, int su0, const box_span *at, float scale_mul) {
    const float *vp = vbuf + (size_t)(at->from - su0) * 4u;
    const float sc_inv = at->inv * scale_mul;
    float32x4_t acc;
    if (at->from == at->to) {
        acc = vmulq_n_f32(vld1q_f32(vp), at->first * sc_inv);
    } else {
        acc = vmulq_n_f32(vld1q_f32(vp), at->first);
        const float *end = vp + (size_t)(at->to - at->from) * 4u;
        for (const float *q = vp + 4; q < end; q += 4) acc = vaddq_f32(acc, vld1q_f32(q));
        acc = vmlaq_n_f32(acc, vld1q_f32(end), at->last);
        acc = vmulq_n_f32(acc, sc_inv);
    }
    return vqmovn_u32(vcvtq_u32_f32(vaddq_f32(acc, vdupq_n_f32(0.5f))));
}
#elif defined(__SSE2__)
static PGB_ALWAYS_INLINE __m128i sse2_box_horiz_u32_1px(const float *vbuf, int su0, const box_span *at, float scale_mul) {
    const float *vp = vbuf + (size_t)(at->from - su0) * 4u;
    const float sc_inv = at->inv * scale_mul;
    __m128 acc;
    if (at->from == at->to) {
        acc = _mm_mul_ps(_mm_loadu_ps(vp), _mm_set1_ps(at->first * sc_inv));
    } else {
        acc = _mm_mul_ps(_mm_loadu_ps(vp), _mm_set1_ps(at->first));
        const float *end = vp + (size_t)(at->to - at->from) * 4u;
        for (const float *q = vp + 4; q < end; q += 4) acc = _mm_add_ps(acc, _mm_loadu_ps(q));
        acc = _mm_add_ps(acc, _mm_mul_ps(_mm_loadu_ps(end), _mm_set1_ps(at->last)));
        acc = _mm_mul_ps(acc, _mm_set1_ps(sc_inv));
    }
    acc = _mm_min_ps(_mm_max_ps(_mm_add_ps(acc, _mm_set1_ps(0.5f)), _mm_setzero_ps()), _mm_set1_ps(65535.0f));
    return _mm_cvttps_epi32(acc);
}
#endif

static inline void box_horiz_f32_to_u16(const float *vbuf, int su0, const box_span *at, float scale_mul, uint32_t out[4]) {
#if PGB_ARM64
    vst1q_u32(out, vmovl_u16(neon_box_horiz_u16_1px(vbuf, su0, at, scale_mul)));
#elif defined(__SSE2__)
    _mm_storeu_si128((__m128i *)out, sse2_box_horiz_u32_1px(vbuf, su0, at, scale_mul));
#else
    const float *vp = vbuf + (size_t)(at->from - su0) * 4u;
    const float sc_inv = at->inv * scale_mul;
    float acc[4];
    if (at->from == at->to) {
        const float sc = at->first * sc_inv;
        for (int k = 0; k < 4; k++) acc[k] = vp[k] * sc;
    } else {
        for (int k = 0; k < 4; k++) acc[k] = vp[k] * at->first;
        const float *end = vp + (size_t)(at->to - at->from) * 4u;
        for (const float *q = vp + 4; q < end; q += 4) for (int k = 0; k < 4; k++) acc[k] += q[k];
        for (int k = 0; k < 4; k++) acc[k] = (acc[k] + end[k] * at->last) * sc_inv;
    }
    for (int k = 0; k < 4; k++) {
        int32_t v = (int32_t)(acc[k] + 0.5f);
        out[k] = (uint32_t)(v < 0 ? 0 : v > 65535 ? 65535 : v);
    }
#endif
}

#if PGB_ARM64 || defined(__SSE2__)
static PGB_ALWAYS_INLINE void comp_surf_hi_box_row_int(uint16_t *d16row, uint8_t *d8row,
                                                       const float *vbuf, int su0, float hscale,
                                                       const box_span *x_spans, int c_x0, int xa, int xb,
                                                       bool opaque_row, const uint8_t *crow, int rcx0,
                                                       const uint8_t *mrow, uint32_t alpha_u16,
                                                       bool no_masks, pgb_blend_mode bm) {
    int x = xa;
    if (bm == PGB_BM_NORMAL && no_masks && d16row && opaque_row) {
        while (x < xb) {
            const box_span *at0 = &x_spans[x - c_x0];
            if (at0->to < at0->from) { x++; continue; }
            if (at0->from == at0->to) {
                const int32_t sx = at0->from;
                int xe = x + 1;
                while (xe < xb && x_spans[xe - c_x0].from == sx && x_spans[xe - c_x0].to == sx) xe++;
#if PGB_ARM64
                uint16x4_t p0 = neon_box_horiz_u16_1px(vbuf, su0, at0, hscale);
                uint16x8_t p2 = vcombine_u16(p0, p0);
                int k = x;
                for (; k + 2 <= xe; k += 2) vst1q_u16(d16row + (size_t)k * 4u, p2);
                if (k < xe) vst1_u16(d16row + (size_t)k * 4u, p0);
#else
                __m128i r0 = sse2_box_horiz_u32_1px(vbuf, su0, at0, hscale);
                __m128i p2 = sse2_pack_u32_to_u16_8_sat(r0, r0);
                int k = x;
                for (; k + 2 <= xe; k += 2) _mm_storeu_si128((__m128i *)(d16row + (size_t)k * 4u), p2);
                if (k < xe) _mm_storel_epi64((__m128i *)(d16row + (size_t)k * 4u), p2);
#endif
                x = xe;
                continue;
            }
            if (x + 2 <= xb && x_spans[x + 1 - c_x0].to >= x_spans[x + 1 - c_x0].from) {
                const box_span *at1 = &x_spans[x + 1 - c_x0];
#if PGB_ARM64
                uint16x4_t p0 = neon_box_horiz_u16_1px(vbuf, su0, at0, hscale);
                uint16x4_t p1 = neon_box_horiz_u16_1px(vbuf, su0, at1, hscale);
                vst1q_u16(d16row + (size_t)x * 4u, vcombine_u16(p0, p1));
#else
                __m128i r0 = sse2_box_horiz_u32_1px(vbuf, su0, at0, hscale);
                __m128i r1 = sse2_box_horiz_u32_1px(vbuf, su0, at1, hscale);
                _mm_storeu_si128((__m128i *)(d16row + (size_t)x * 4u), sse2_pack_u32_to_u16_8_sat(r0, r1));
#endif
                x += 2;
                continue;
            }
#if PGB_ARM64
            vst1_u16(d16row + (size_t)x * 4u, neon_box_horiz_u16_1px(vbuf, su0, at0, hscale));
#else
            _mm_storel_epi64((__m128i *)(d16row + (size_t)x * 4u), sse2_pack_u32_to_u16_sat(sse2_box_horiz_u32_1px(vbuf, su0, at0, hscale)));
#endif
            x++;
        }
        return;
    }

    for (; x + 2 <= xb; x += 2) {
        if (crow && (crow[x - rcx0] | crow[x + 1 - rcx0]) == 0u) continue;
        if (mrow && (mrow[x] | mrow[x + 1]) == 0u) continue;
        const box_span *at0 = &x_spans[x - c_x0];
        const box_span *at1 = &x_spans[x + 1 - c_x0];
        const bool ok0 = (at0->to >= at0->from);
        const bool ok1 = (at1->to >= at1->from);
        if (!ok0 && !ok1) continue;
#if PGB_ARM64
        uint16x4_t p0 = ok0 ? neon_box_horiz_u16_1px(vbuf, su0, at0, hscale) : vdup_n_u16(0u);
        uint16x4_t p1 = ok1 ? neon_box_horiz_u16_1px(vbuf, su0, at1, hscale) : vdup_n_u16(0u);
        uint16x8_t sv = vcombine_u16(p0, p1);
        if (!no_masks) {
            uint32_t sc0 = alpha_u16, sc1 = alpha_u16;
            if (crow) {
                sc0 = mul16_div65535(sc0, (uint32_t)crow[x - rcx0] * 257u);
                sc1 = mul16_div65535(sc1, (uint32_t)crow[x + 1 - rcx0] * 257u);
            }
            if (mrow) {
                sc0 = mul16_div65535(sc0, (uint32_t)mrow[x] * 257u);
                sc1 = mul16_div65535(sc1, (uint32_t)mrow[x + 1] * 257u);
            }
            if ((sc0 | sc1) == 0u) continue;
            if ((sc0 & sc1) < 65535u) {
                uint16x8_t scv = vcombine_u16(vdup_n_u16((uint16_t)sc0), vdup_n_u16((uint16_t)sc1));
                sv = neon_mul16_div65535_8(sv, scv);
            }
        }
        if (d16row) {
            uint16_t *dst = d16row + (size_t)x * 4u;
            vst1q_u16(dst, neon_blend_premul16_2px(vld1q_u16(dst), sv, bm));
        } else {
            uint8_t *dst = d8row + (size_t)x * 4u;
            uint16x8_t dv = neon_u8_to_u16_2px(dst);
            vst1_u8(dst, neon_u16_to_u8_8(neon_blend_premul16_2px(dv, sv, bm)));
        }
#else
        __m128i r0 = ok0 ? sse2_box_horiz_u32_1px(vbuf, su0, at0, hscale) : _mm_setzero_si128();
        __m128i r1 = ok1 ? sse2_box_horiz_u32_1px(vbuf, su0, at1, hscale) : _mm_setzero_si128();
        __m128i sv = sse2_pack_u32_to_u16_8_sat(r0, r1);
        if (!no_masks) {
            uint32_t sc0 = alpha_u16, sc1 = alpha_u16;
            if (crow) {
                sc0 = mul16_div65535(sc0, (uint32_t)crow[x - rcx0] * 257u);
                sc1 = mul16_div65535(sc1, (uint32_t)crow[x + 1 - rcx0] * 257u);
            }
            if (mrow) {
                sc0 = mul16_div65535(sc0, (uint32_t)mrow[x] * 257u);
                sc1 = mul16_div65535(sc1, (uint32_t)mrow[x + 1] * 257u);
            }
            if ((sc0 | sc1) == 0u) continue;
            if ((sc0 & sc1) < 65535u) {
                __m128i scv = _mm_unpacklo_epi64(_mm_set1_epi16((short)sc0), _mm_set1_epi16((short)sc1));
                sv = sse2_mul16_div65535_8(sv, scv);
            }
        }
        if (d16row) {
            uint16_t *dst = d16row + (size_t)x * 4u;
            _mm_storeu_si128((__m128i *)dst, sse2_blend_premul16_2px(_mm_loadu_si128((const __m128i *)dst), sv, bm));
        } else {
            uint8_t *dst = d8row + (size_t)x * 4u;
            __m128i dv = sse2_u8_to_u16_2px(dst);
            _mm_storel_epi64((__m128i *)dst, sse2_u16_to_u8_8(sse2_blend_premul16_2px(dv, sv, bm)));
        }
#endif
    }
    if (x < xb) {
        if (crow && crow[x - rcx0] == 0u) return;
        if (mrow && mrow[x] == 0u) return;
        const box_span *at = &x_spans[x - c_x0];
        if (at->to < at->from) return;
        uint32_t px[4];
        box_horiz_f32_to_u16(vbuf, su0, at, hscale, px);
        if (px[3] == 0u) return;
        if (!no_masks) {
            uint32_t sc = alpha_u16;
            if (crow) sc = mul16_div65535(sc, (uint32_t)crow[x - rcx0] * 257u);
            if (mrow) sc = mul16_div65535(sc, (uint32_t)mrow[x] * 257u);
            if (sc == 0u) return;
            if (sc < 65535u) {
                px[0] = mul16_div65535(px[0], sc); px[1] = mul16_div65535(px[1], sc);
                px[2] = mul16_div65535(px[2], sc); px[3] = mul16_div65535(px[3], sc);
                if (px[3] == 0u) return;
            }
        }
        if (d16row) blend_premul16_px(d16row + (size_t)x * 4u, px[0], px[1], px[2], px[3], bm);
        else blend_premul16_to_u8(d8row + (size_t)x * 4u, px[0], px[1], px[2], px[3], bm);
    }
}

#if PGB_ARM64
static PGB_ALWAYS_INLINE uint16x4_t neon_sample_in_u16_1px(const uint16_t *s16, const uint8_t *s8, int sw,
                                                           int64_t fx, int64_t fy, int nss, int n2,
                                                           const int64_t *ss_x, const int64_t *ss_y) {
    if (nss == 1) {
        size_t off = ((size_t)(fy >> 16) * (size_t)sw + (size_t)(fx >> 16)) * 4u;
        if (s16) {
            const uint16_t *p00 = s16 + off, *p01 = p00 + (size_t)sw * 4u;
            if ((p00[3] | p00[7] | p01[3] | p01[7]) == 0u) return vdup_n_u16(0u);
            return neon_bilerp_u16_pair(vld1q_u16(p00), vld1q_u16(p01), fx, fy);
        }
        const uint8_t *p00 = s8 + off, *p01 = p00 + (size_t)sw * 4u;
        if ((p00[3] | p00[7] | p01[3] | p01[7]) == 0u) return vdup_n_u16(0u);
        return neon_bilerp_u16_pair(neon_u8_to_u16_2px(p00), neon_u8_to_u16_2px(p01), fx, fy);
    }
    uint32x4_t vacc = vdupq_n_u32(0u);
    bool any = false;
    if (s16) {
        for (int k = 0; k < n2; k++) {
            int64_t sfx = fx + ss_x[k], sfy = fy + ss_y[k];
            const uint16_t *p00 = s16 + ((size_t)(sfy >> 16) * (size_t)sw + (size_t)(sfx >> 16)) * 4u;
            const uint16_t *p01 = p00 + (size_t)sw * 4u;
            if ((p00[3] | p00[7] | p01[3] | p01[7]) == 0u) continue;
            any = true;
            vacc = vaddw_u16(vacc, neon_bilerp_u16_pair(vld1q_u16(p00), vld1q_u16(p01), sfx, sfy));
        }
    } else {
        for (int k = 0; k < n2; k++) {
            int64_t sfx = fx + ss_x[k], sfy = fy + ss_y[k];
            const uint8_t *p00 = s8 + ((size_t)(sfy >> 16) * (size_t)sw + (size_t)(sfx >> 16)) * 4u;
            const uint8_t *p01 = p00 + (size_t)sw * 4u;
            if ((p00[3] | p00[7] | p01[3] | p01[7]) == 0u) continue;
            any = true;
            vacc = vaddw_u16(vacc, neon_bilerp_u16_pair(neon_u8_to_u16_2px(p00), neon_u8_to_u16_2px(p01), sfx, sfy));
        }
    }
    if (!any) return vdup_n_u16(0u);
    if (n2 == 4)  return vrshrn_n_u32(vacc, 2);
    if (n2 == 16) return vrshrn_n_u32(vacc, 4);
    uint32_t acc[4];
    vst1q_u32(acc, vacc);
    if (n2 == 9) {
        return neon_pack_u16x4((acc[0] + 4u) / 9u, (acc[1] + 4u) / 9u, (acc[2] + 4u) / 9u, (acc[3] + 4u) / 9u);
    }
    uint32_t half = (uint32_t)n2 >> 1;
    return neon_pack_u16x4((acc[0] + half) / (uint32_t)n2, (acc[1] + half) / (uint32_t)n2,
                           (acc[2] + half) / (uint32_t)n2, (acc[3] + half) / (uint32_t)n2);
}
#else
static PGB_ALWAYS_INLINE __m128i sse2_sample_in_u32_1px(const uint16_t *s16, const uint8_t *s8, int sw,
                                                        int64_t fx, int64_t fy, int nss, int n2,
                                                        const int64_t *ss_x, const int64_t *ss_y) {
    if (nss == 1) {
        size_t off = ((size_t)(fy >> 16) * (size_t)sw + (size_t)(fx >> 16)) * 4u;
        if (s16) {
            const uint16_t *p00 = s16 + off, *p01 = p00 + (size_t)sw * 4u;
            if ((p00[3] | p00[7] | p01[3] | p01[7]) == 0u) return _mm_setzero_si128();
            return sse2_bilerp_u16_pair(_mm_loadu_si128((const __m128i *)p00), _mm_loadu_si128((const __m128i *)p01), fx, fy);
        }
        const uint8_t *p00 = s8 + off, *p01 = p00 + (size_t)sw * 4u;
        if ((p00[3] | p00[7] | p01[3] | p01[7]) == 0u) return _mm_setzero_si128();
        return sse2_bilerp_u16_pair(sse2_u8_to_u16_2px(p00), sse2_u8_to_u16_2px(p01), fx, fy);
    }
    __m128i vacc = _mm_setzero_si128();
    bool any = false;
    if (s16) {
        for (int k = 0; k < n2; k++) {
            int64_t sfx = fx + ss_x[k], sfy = fy + ss_y[k];
            const uint16_t *p00 = s16 + ((size_t)(sfy >> 16) * (size_t)sw + (size_t)(sfx >> 16)) * 4u;
            const uint16_t *p01 = p00 + (size_t)sw * 4u;
            if ((p00[3] | p00[7] | p01[3] | p01[7]) == 0u) continue;
            any = true;
            vacc = _mm_add_epi32(vacc, sse2_bilerp_u16_pair(_mm_loadu_si128((const __m128i *)p00), _mm_loadu_si128((const __m128i *)p01), sfx, sfy));
        }
    } else {
        for (int k = 0; k < n2; k++) {
            int64_t sfx = fx + ss_x[k], sfy = fy + ss_y[k];
            const uint8_t *p00 = s8 + ((size_t)(sfy >> 16) * (size_t)sw + (size_t)(sfx >> 16)) * 4u;
            const uint8_t *p01 = p00 + (size_t)sw * 4u;
            if ((p00[3] | p00[7] | p01[3] | p01[7]) == 0u) continue;
            any = true;
            vacc = _mm_add_epi32(vacc, sse2_bilerp_u16_pair(sse2_u8_to_u16_2px(p00), sse2_u8_to_u16_2px(p01), sfx, sfy));
        }
    }
    if (!any) return _mm_setzero_si128();
    if (n2 == 4)  return _mm_srli_epi32(_mm_add_epi32(vacc, _mm_set1_epi32(2)), 2);
    if (n2 == 16) return _mm_srli_epi32(_mm_add_epi32(vacc, _mm_set1_epi32(8)), 4);
    uint32_t acc[4];
    _mm_storeu_si128((__m128i *)acc, vacc);
    if (n2 == 9) {
        return _mm_set_epi32((int)((acc[3] + 4u) / 9u), (int)((acc[2] + 4u) / 9u), (int)((acc[1] + 4u) / 9u), (int)((acc[0] + 4u) / 9u));
    }
    uint32_t half = (uint32_t)n2 >> 1;
    return _mm_set_epi32((int)((acc[3] + half) / (uint32_t)n2), (int)((acc[2] + half) / (uint32_t)n2),
                         (int)((acc[1] + half) / (uint32_t)n2), (int)((acc[0] + half) / (uint32_t)n2));
}
#endif

#if PGB_AVX2
/* The same for n2 points (4, 9 or 16) of a surface of 16 bits, two in each vector. Nothing if none of them has any colour */
static PGB_ALWAYS_INLINE __m128i avx2_sample_in_u32_1px(const uint16_t *s16, int sw, int32_t fx, int32_t fy, int n2,
                                                        const int32_t *ss_x, const int32_t *ss_y) {
    const __m256i sign = _mm256_set1_epi16((short)0x8000), round_y = _mm256_set1_epi32(8192), round_x = _mm256_set1_epi32(536879104);
    const __m128i width = _mm_set1_epi32(sw), low = _mm_set1_epi32(0xFFFF), two = _mm_set1_epi32(2), whole = _mm_set1_epi32(16384);
    const __m256i weights = _mm256_setr_epi8(0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7);
    const size_t line = (size_t)sw * 4u;
    __m256i sum = _mm256_setzero_si256(), some = sum;
    for (int k = 0; k + 4 <= n2; k += 4) {
        const __m128i x = _mm_add_epi32(_mm_set1_epi32(fx), _mm_loadu_si128((const __m128i *)(ss_x + k)));
        const __m128i y = _mm_add_epi32(_mm_set1_epi32(fy), _mm_loadu_si128((const __m128i *)(ss_y + k)));
        const __m128i tx = _mm_srli_epi32(_mm_add_epi32(_mm_and_si128(x, low), two), 2), ty = _mm_srli_epi32(_mm_add_epi32(_mm_and_si128(y, low), two), 2);
        const __m128i wx = _mm_or_si128(_mm_slli_epi32(tx, 16), _mm_sub_epi32(whole, tx)), wy = _mm_or_si128(_mm_slli_epi32(ty, 16), _mm_sub_epi32(whole, ty));
        uint32_t at[4];
        _mm_storeu_si128((__m128i *)at, _mm_add_epi32(_mm_mullo_epi32(_mm_srli_epi32(y, 16), width), _mm_srli_epi32(x, 16)));
        for (int j = 0; j < 4; j += 2) {
            const uint16_t *const a = s16 + (size_t)at[j] * 4u, *const b = s16 + (size_t)at[j + 1] * 4u;
            const __m256i t = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)a)), _mm_loadu_si128((const __m128i *)b), 1);
            const __m256i u = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)(a + line))), _mm_loadu_si128((const __m128i *)(b + line)), 1);
            some = _mm256_or_si256(some, _mm256_or_si256(t, u));
            const __m256i ts = _mm256_xor_si256(t, sign), us = _mm256_xor_si256(u, sign);
            const __m256i py = _mm256_shuffle_epi8(_mm256_broadcastq_epi64(j ? _mm_srli_si128(wy, 8) : wy), weights);
            const __m256i px = _mm256_shuffle_epi8(_mm256_broadcastq_epi64(j ? _mm_srli_si128(wx, 8) : wx), weights);
            const __m256i v0 = _mm256_srai_epi32(_mm256_add_epi32(_mm256_madd_epi16(_mm256_unpacklo_epi16(ts, us), py), round_y), 14);
            const __m256i v1 = _mm256_srai_epi32(_mm256_add_epi32(_mm256_madd_epi16(_mm256_unpackhi_epi16(ts, us), py), round_y), 14);
            const __m256i v = _mm256_packs_epi32(v0, v1);
            sum = _mm256_add_epi32(sum, _mm256_srai_epi32(_mm256_add_epi32(_mm256_madd_epi16(_mm256_unpacklo_epi16(v, _mm256_srli_si256(v, 8)), px), round_x), 14));
        }
    }
    __m128i all = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
    if (n2 == 9) {
        const int32_t x = fx + ss_x[8], y = fy + ss_y[8];
        const uint16_t *const a = s16 + ((size_t)(y >> 16) * (size_t)sw + (size_t)(x >> 16)) * 4u;
        all = _mm_add_epi32(all, sse2_bilerp_u16_pair(_mm_loadu_si128((const __m128i *)a), _mm_loadu_si128((const __m128i *)(a + line)), x, y));
        uint32_t c[4];
        _mm_storeu_si128((__m128i *)c, all);
        return _mm_set_epi32((int)((c[3] + 4u) / 9u), (int)((c[2] + 4u) / 9u), (int)((c[1] + 4u) / 9u), (int)((c[0] + 4u) / 9u));
    }
    if (_mm256_testz_si256(some, some)) return _mm_setzero_si128();
    return n2 == 4 ? _mm_srli_epi32(_mm_add_epi32(all, two), 2) : _mm_srli_epi32(_mm_add_epi32(all, _mm_set1_epi32(8)), 4);
}
#endif

static PGB_ALWAYS_INLINE void comp_surf_hi_ss_row_int(uint16_t *d16row, uint8_t *d8row,
                                                      const uint16_t *s16, const uint8_t *s8, int sw,
                                                      int xi0, int xi1, int64_t fx, int64_t fy, int64_t fdx, int64_t fdy,
                                                      int nss, int n2, const int64_t *ss_x, const int64_t *ss_y,
                                                      const uint8_t *crow, int rcx0, const uint8_t *mrow,
                                                      uint32_t alpha_u16, bool no_masks, pgb_blend_mode bm) {
    int x = xi0;
#if PGB_AVX2
    int32_t near_x[16], near_y[16];
    const bool fours = s16 && n2 > 1 && !((fx | fy | (fx + (xi1 - xi0 - 1) * fdx) | (fy + (xi1 - xi0 - 1) * fdy)) >> 30); /* so they all fit in 32 bits */
    for (int k = 0; fours && k < n2; k++) { near_x[k] = (int32_t)ss_x[k]; near_y[k] = (int32_t)ss_y[k]; }
#define SAMPLE_IN(x, y) (fours ? avx2_sample_in_u32_1px(s16, sw, (int32_t)(x), (int32_t)(y), n2, near_x, near_y) \
                               : sse2_sample_in_u32_1px(s16, s8, sw, x, y, nss, n2, ss_x, ss_y))
#else
#define SAMPLE_IN(x, y) sse2_sample_in_u32_1px(s16, s8, sw, x, y, nss, n2, ss_x, ss_y)
#endif
    for (; x + 2 <= xi1; x += 2) {
        int64_t fx0 = fx, fy0 = fy; fx += fdx; fy += fdy;
        int64_t fx1 = fx, fy1 = fy; fx += fdx; fy += fdy;
        if (crow && (crow[x - rcx0] | crow[x + 1 - rcx0]) == 0u) continue;
        if (mrow && (mrow[x] | mrow[x + 1]) == 0u) continue;
#if PGB_AVX2
        if (fours && n2 == 16) { /* at a slant, each pixel is in other lines of the memory: those of some pixels later */
            const intptr_t at = (intptr_t)s16 + (intptr_t)((((fy1 + 6 * fdy) >> 16) * sw + ((fx1 + 6 * fdx) >> 16)) * 8);
            for (int r = -2; r <= 3; r++) _mm_prefetch((const char *)(at + (intptr_t)r * sw * 8), _MM_HINT_T0);
        }
#endif
#if PGB_ARM64
        uint16x4_t p0 = neon_sample_in_u16_1px(s16, s8, sw, fx0, fy0, nss, n2, ss_x, ss_y);
        uint16x4_t p1 = neon_sample_in_u16_1px(s16, s8, sw, fx1, fy1, nss, n2, ss_x, ss_y);
        uint16x8_t sv = vcombine_u16(p0, p1);
        uint16_t a0 = vgetq_lane_u16(sv, 3), a1 = vgetq_lane_u16(sv, 7);
        if ((a0 | a1) == 0u) continue;
        if (bm == PGB_BM_NORMAL && no_masks && d16row && (a0 & a1) == 65535u) {
            vst1q_u16(d16row + (size_t)x * 4u, sv);
            continue;
        }
        if (!no_masks) {
            uint32_t sc0 = alpha_u16, sc1 = alpha_u16;
            if (crow) {
                sc0 = mul16_div65535(sc0, (uint32_t)crow[x - rcx0] * 257u);
                sc1 = mul16_div65535(sc1, (uint32_t)crow[x + 1 - rcx0] * 257u);
            }
            if (mrow) {
                sc0 = mul16_div65535(sc0, (uint32_t)mrow[x] * 257u);
                sc1 = mul16_div65535(sc1, (uint32_t)mrow[x + 1] * 257u);
            }
            if ((sc0 | sc1) == 0u) continue;
            if ((sc0 & sc1) < 65535u) {
                uint16x8_t scv = vcombine_u16(vdup_n_u16((uint16_t)sc0), vdup_n_u16((uint16_t)sc1));
                sv = neon_mul16_div65535_8(sv, scv);
            }
        }
        if (d16row) {
            uint16_t *dst = d16row + (size_t)x * 4u;
            vst1q_u16(dst, neon_blend_premul16_2px(vld1q_u16(dst), sv, bm));
        } else {
            uint8_t *dst = d8row + (size_t)x * 4u;
            uint16x8_t dv = neon_u8_to_u16_2px(dst);
            vst1_u8(dst, neon_u16_to_u8_8(neon_blend_premul16_2px(dv, sv, bm)));
        }
#else
        __m128i r0 = SAMPLE_IN(fx0, fy0);
        __m128i r1 = SAMPLE_IN(fx1, fy1);
        __m128i sv = sse2_pack_u32_to_u16_8_sat(r0, r1);
        uint16_t a0 = (uint16_t)_mm_extract_epi16(sv, 3), a1 = (uint16_t)_mm_extract_epi16(sv, 7);
        if ((a0 | a1) == 0u) continue;
        if (bm == PGB_BM_NORMAL && no_masks && d16row && (a0 & a1) == 65535u) {
            _mm_storeu_si128((__m128i *)(d16row + (size_t)x * 4u), sv);
            continue;
        }
        if (!no_masks) {
            uint32_t sc0 = alpha_u16, sc1 = alpha_u16;
            if (crow) {
                sc0 = mul16_div65535(sc0, (uint32_t)crow[x - rcx0] * 257u);
                sc1 = mul16_div65535(sc1, (uint32_t)crow[x + 1 - rcx0] * 257u);
            }
            if (mrow) {
                sc0 = mul16_div65535(sc0, (uint32_t)mrow[x] * 257u);
                sc1 = mul16_div65535(sc1, (uint32_t)mrow[x + 1] * 257u);
            }
            if ((sc0 | sc1) == 0u) continue;
            if ((sc0 & sc1) < 65535u) {
                __m128i scv = _mm_unpacklo_epi64(_mm_set1_epi16((short)sc0), _mm_set1_epi16((short)sc1));
                sv = sse2_mul16_div65535_8(sv, scv);
            }
        }
        if (d16row) {
            uint16_t *dst = d16row + (size_t)x * 4u;
            _mm_storeu_si128((__m128i *)dst, sse2_blend_premul16_2px(_mm_loadu_si128((const __m128i *)dst), sv, bm));
        } else {
            uint8_t *dst = d8row + (size_t)x * 4u;
            __m128i dv = sse2_u8_to_u16_2px(dst);
            _mm_storel_epi64((__m128i *)dst, sse2_u16_to_u8_8(sse2_blend_premul16_2px(dv, sv, bm)));
        }
#endif
    }
    if (x < xi1) {
        if (crow && crow[x - rcx0] == 0u) return;
        if (mrow && mrow[x] == 0u) return;
        uint32_t px[4];
#if PGB_ARM64
        vst1q_u32(px, vmovl_u16(neon_sample_in_u16_1px(s16, s8, sw, fx, fy, nss, n2, ss_x, ss_y)));
#else
        _mm_storeu_si128((__m128i *)px, SAMPLE_IN(fx, fy));
#endif
        if (px[3] == 0u) return;
        if (!no_masks) {
            uint32_t sc = alpha_u16;
            if (crow) sc = mul16_div65535(sc, (uint32_t)crow[x - rcx0] * 257u);
            if (mrow) sc = mul16_div65535(sc, (uint32_t)mrow[x] * 257u);
            if (sc == 0u) return;
            if (sc < 65535u) {
                px[0] = mul16_div65535(px[0], sc); px[1] = mul16_div65535(px[1], sc);
                px[2] = mul16_div65535(px[2], sc); px[3] = mul16_div65535(px[3], sc);
                if (px[3] == 0u) return;
            }
        }
        if (d16row) blend_premul16_px(d16row + (size_t)x * 4u, px[0], px[1], px[2], px[3], bm);
        else blend_premul16_to_u8(d8row + (size_t)x * 4u, px[0], px[1], px[2], px[3], bm);
    }
#undef SAMPLE_IN
}
#endif

static inline void comp_surf_hi_put_px(uint16_t *d16row, uint8_t *d8row, int x,
                                       uint32_t sr, uint32_t sg, uint32_t sb, uint32_t sa,
                                       bool no_masks, uint32_t alpha_u16, const uint8_t *crow, int rcx0,
                                       const uint8_t *mrow, pgb_blend_mode bm) {
    if (sa == 0u) return;
    if (!no_masks) {
        uint32_t sc = alpha_u16;
        if (crow) sc = mul16_div65535(sc, (uint32_t)crow[x - rcx0] * 257u);
        if (mrow) sc = mul16_div65535(sc, (uint32_t)mrow[x] * 257u);
        if (sc == 0u) return;
        if (sc < 65535u) {
            sr = mul16_div65535(sr, sc); sg = mul16_div65535(sg, sc);
            sb = mul16_div65535(sb, sc); sa = mul16_div65535(sa, sc);
            if (sa == 0u) return;
        }
    }
    if (d16row) blend_premul16_px(d16row + (size_t)x * 4u, sr, sg, sb, sa, bm);
    else blend_premul16_to_u8(d8row + (size_t)x * 4u, sr, sg, sb, sa, bm);
}

#if PGB_ARM64 || defined(__SSE2__)
static PGB_ALWAYS_INLINE void comp_surf_hi_bilerp_row_int(uint16_t *d16row, uint8_t *d8row,
                                                          const uint16_t *vsrc, int sx_min,
                                                          int xi0, int xi1, int64_t fx, int64_t fdx,
                                                          const uint8_t *crow, int rcx0,
                                                          const uint8_t *mrow, uint32_t alpha_u16,
                                                          bool no_masks, pgb_blend_mode bm) {
    int x = xi0;
#if defined(__SSE2__)
    const __m128i c_off = _mm_set1_epi32(536879104);
#endif
    for (; x + 2 <= xi1; x += 2) {
        int idx0 = (int)(fx >> 16) - sx_min;
        int64_t fx0 = fx;
        fx += fdx;
        int idx1 = (int)(fx >> 16) - sx_min;
        int64_t fx1 = fx;
        fx += fdx;
        if (crow && (crow[x - rcx0] | crow[x + 1 - rcx0]) == 0u) continue;
        if (mrow && (mrow[x] | mrow[x + 1]) == 0u) continue;
        const uint16_t *vp0 = vsrc + (size_t)idx0 * 4u;
        const uint16_t *vp1 = vsrc + (size_t)idx1 * 4u;
#if PGB_ARM64
        if ((vp0[3] | vp0[7] | vp1[3] | vp1[7]) == 0u) continue;
        uint16x4_t p0 = neon_hlerp_u16_1px(vp0, (uint32_t)(fx0 & 0xFFFF));
        uint16x4_t p1 = neon_hlerp_u16_1px(vp1, (uint32_t)(fx1 & 0xFFFF));
        uint16x8_t sv = vcombine_u16(p0, p1);
        if (!no_masks) {
            uint32_t sc0 = alpha_u16, sc1 = alpha_u16;
            if (crow) {
                sc0 = mul16_div65535(sc0, (uint32_t)crow[x - rcx0] * 257u);
                sc1 = mul16_div65535(sc1, (uint32_t)crow[x + 1 - rcx0] * 257u);
            }
            if (mrow) {
                sc0 = mul16_div65535(sc0, (uint32_t)mrow[x] * 257u);
                sc1 = mul16_div65535(sc1, (uint32_t)mrow[x + 1] * 257u);
            }
            if ((sc0 | sc1) == 0u) continue;
            if ((sc0 & sc1) < 65535u) {
                uint16x8_t scv = vcombine_u16(vdup_n_u16((uint16_t)sc0), vdup_n_u16((uint16_t)sc1));
                sv = neon_mul16_div65535_8(sv, scv);
            }
        }
        if (d16row) {
            uint16_t *dst = d16row + (size_t)x * 4u;
            vst1q_u16(dst, neon_blend_premul16_2px(vld1q_u16(dst), sv, bm));
        } else {
            uint8_t *dst = d8row + (size_t)x * 4u;
            uint16x8_t dv = neon_u8_to_u16_2px(dst);
            vst1_u8(dst, neon_u16_to_u8_8(neon_blend_premul16_2px(dv, sv, bm)));
        }
#else
        uint32_t tx0 = (uint32_t)(((fx0 & 0xFFFF) + 2) >> 2), itx0 = 16384u - tx0;
        uint32_t tx1 = (uint32_t)(((fx1 & 0xFFFF) + 2) >> 2), itx1 = 16384u - tx1;
        __m128i p0 = _mm_loadu_si128((const __m128i *)vp0);
        __m128i p1 = _mm_loadu_si128((const __m128i *)vp1);
        __m128i lr0 = _mm_unpacklo_epi16(p0, _mm_srli_si128(p0, 8));
        __m128i lr1 = _mm_unpacklo_epi16(p1, _mm_srli_si128(p1, 8));
        __m128i w0 = _mm_set1_epi32((int)((tx0 << 16) | itx0));
        __m128i w1 = _mm_set1_epi32((int)((tx1 << 16) | itx1));
        __m128i r0 = _mm_srai_epi32(_mm_add_epi32(_mm_madd_epi16(lr0, w0), c_off), 14);
        __m128i r1 = _mm_srai_epi32(_mm_add_epi32(_mm_madd_epi16(lr1, w1), c_off), 14);
        __m128i sv = sse2_pack_u32_to_u16_8_sat(r0, r1);
        if (!no_masks) {
            uint32_t sc0 = alpha_u16, sc1 = alpha_u16;
            if (crow) {
                sc0 = mul16_div65535(sc0, (uint32_t)crow[x - rcx0] * 257u);
                sc1 = mul16_div65535(sc1, (uint32_t)crow[x + 1 - rcx0] * 257u);
            }
            if (mrow) {
                sc0 = mul16_div65535(sc0, (uint32_t)mrow[x] * 257u);
                sc1 = mul16_div65535(sc1, (uint32_t)mrow[x + 1] * 257u);
            }
            if ((sc0 | sc1) == 0u) continue;
            if ((sc0 & sc1) < 65535u) {
                __m128i scv = _mm_unpacklo_epi64(_mm_set1_epi16((short)sc0), _mm_set1_epi16((short)sc1));
                sv = sse2_mul16_div65535_8(sv, scv);
            }
        }
        if (d16row) {
            uint16_t *dst = d16row + (size_t)x * 4u;
            _mm_storeu_si128((__m128i *)dst, sse2_blend_premul16_2px(_mm_loadu_si128((const __m128i *)dst), sv, bm));
        } else {
            uint8_t *dst = d8row + (size_t)x * 4u;
            __m128i dv = sse2_u8_to_u16_2px(dst);
            _mm_storel_epi64((__m128i *)dst, sse2_u16_to_u8_8(sse2_blend_premul16_2px(dv, sv, bm)));
        }
#endif
    }
    if (x < xi1) {
        if (crow && crow[x - rcx0] == 0u) return;
        if (mrow && mrow[x] == 0u) return;
        int idx = (int)(fx >> 16) - sx_min;
        const uint16_t *vp = vsrc + (size_t)idx * 4u;
        uint32_t px[4];
#if PGB_ARM64
        if ((vp[3] | vp[7]) == 0u) return;
        vst1q_u32(px, vmovl_u16(neon_hlerp_u16_1px(vp, (uint32_t)(fx & 0xFFFF))));
#else
        uint32_t tx = (uint32_t)(((fx & 0xFFFF) + 2) >> 2), itx = 16384u - tx;
        __m128i p = _mm_loadu_si128((const __m128i *)vp);
        __m128i lr = _mm_unpacklo_epi16(p, _mm_srli_si128(p, 8));
        __m128i w = _mm_set1_epi32((int)((tx << 16) | itx));
        _mm_storeu_si128((__m128i *)px, _mm_srai_epi32(_mm_add_epi32(_mm_madd_epi16(lr, w), c_off), 14));
#endif
        comp_surf_hi_put_px(d16row, d8row, x, px[0], px[1], px[2], px[3],
                            no_masks, alpha_u16, crow, rcx0, mrow, bm);
    }
}
#endif

static void slant_part(const comp_surf_ctx *c, int64_t fx, int64_t fy, uint8_t clip, uint32_t *r, uint32_t *g, uint32_t *b, uint32_t *a) {
    const double part = slant_cover(c, fx, fy, clip);
    *r = (uint32_t)(*r * part + 0.5); *g = (uint32_t)(*g * part + 0.5);
    *b = (uint32_t)(*b * part + 0.5); *a = (uint32_t)(*a * part + 0.5);
}

static void comp_surf_hi_task(int tile_idx, int wid, void *v) {
    (void)wid;
    comp_surf_ctx *c = (comp_surf_ctx *)v;
    int rows = 16;
    int ty0 = c->y0 + tile_idx * rows;
    int ty1 = ty0 + rows;
    if (ty1 > c->y1) ty1 = c->y1;

    int sw = c->src->w, sh = c->src->h;
    int dw = c->dst->w;
    const bool src_hi = (c->src->rgba16 != NULL && c->src->hi_state == 1);
    const bool dst_hi = (c->dst->rgba16 != NULL);
    const uint16_t *s16 = src_hi ? c->src->rgba16 : NULL;
    const uint8_t *s8 = c->src->rgba;
    uint16_t *d16_base = dst_hi ? c->dst->rgba16 : NULL;
    uint8_t *d8_base = c->dst->rgba;
    const uint8_t *dclip = c->dst->clip;
    const uint8_t *smask = c->smask;
    pgb_mat m = c->dst_to_src;
    float alpha = c->alpha;
    pgb_blend_mode bm = c->bm;

    const bool image = c->src->is_image && !(c->src->by_area && c->boxes);
    const bool turned = c->turned;
    const bool boxes = c->boxes;
    const bool is_ident = c->is_ident;
    const box_span *x_spans = c->x_spans;
    const double shrink = sqrt(fabs(m.a * m.d - m.b * m.c));
    int nss = shrink <= 1.05 ? 1 : shrink >= 3.0 ? 4 : pgb_iceil(shrink);
    const int n2 = nss * nss;
    const uint32_t alpha_u16 = (uint32_t)(alpha * 65535.0f + 0.5f);

    int64_t fdx = fixed16(m.a, 0x1p28);
    int64_t fdy = fixed16(m.b, 0x1p28);
    int64_t x_end = ((int64_t)sw << 16) - 32768, y_end = ((int64_t)sh << 16) - 32768;
    int64_t ss_x[16], ss_y[16];
    int64_t min_sx = 0, max_sx = 0, min_sy = 0, max_sy = 0;
    for (int k = 0; k < n2; k++) {
        double ox = ((double)(k % nss) + 0.5) / nss - 0.5, oy = ((double)(k / nss) + 0.5) / nss - 0.5;
        ss_x[k] = fixed16(m.a * ox + m.c * oy, 0x1p28);
        ss_y[k] = fixed16(m.b * ox + m.d * oy, 0x1p28);
        if (k == 0 || ss_x[k] < min_sx) min_sx = ss_x[k];
        if (k == 0 || ss_x[k] > max_sx) max_sx = ss_x[k];
        if (k == 0 || ss_y[k] < min_sy) min_sy = ss_y[k];
        if (k == 0 || ss_y[k] > max_sy) max_sy = ss_y[k];
    }
    const bool slant = c->src->is_image && !c->upright && !c->turned;
    const int64_t reach_x = slant ? slant_reach(m.a, m.c) : 0, reach_y = slant ? slant_reach(m.b, m.d) : 0;
    const int64_t outer_lo_x = image ? -32768 - reach_x : (-65536 - max_sx);
    const int64_t outer_hi_x = image ? (x_end - 1 + reach_x) : (((int64_t)sw << 16) - 1 - min_sx);
    const int64_t outer_lo_y = image ? -32768 - reach_y : (-65536 - max_sy);
    const int64_t outer_hi_y = image ? (y_end - 1 + reach_y) : (((int64_t)sh << 16) - 1 - min_sy);
    const int64_t inner_lo_x = PGB_MAX(-min_sx, reach_x - 32768);
    const int64_t inner_hi_x = PGB_MIN(((int64_t)(sw - 1) << 16) - 1 - max_sx, x_end - 1 - reach_x);
    const int64_t inner_lo_y = PGB_MAX(-min_sy, reach_y - 32768);
    const int64_t inner_hi_y = PGB_MIN(((int64_t)(sh - 1) << 16) - 1 - max_sy, y_end - 1 - reach_y);

    float vbuf_stk[1024 * 4];
    float *vbuf_heap = NULL;
    int vbuf_cap = 0;
#if PGB_ARM64 || defined(__SSE2__)
    uint16_t vrow_stk[1024 * 4];
    uint16_t *vrow_heap = NULL;
    int vrow_cap = 0;
#endif
    int prev_ry = -1, prev_xa = 0, prev_xb = 0;
    const uint16_t *prev_d16row = NULL;

    for (int y = ty0; y < ty1; y++) {
        uint16_t *d16row = dst_hi ? (d16_base + (size_t)y * (size_t)dw * 4u) : NULL;
        uint8_t *d8row = d8_base ? (d8_base + (size_t)y * (size_t)dw * 4u) : NULL;
        int rcx0 = 0, rcx1 = dw;
        const uint8_t *crow = pgb_surf_clip_row(c->dst, y, &rcx0, &rcx1);
        if (dclip && !crow) continue;
        int row_x0 = crow ? PGB_MAX(c->x0, rcx0) : c->x0;
        int row_x1 = crow ? PGB_MIN(c->x1, rcx1) : c->x1;
        if (row_x0 >= row_x1) continue;
        const uint8_t *mrow = smask ? (smask + (size_t)y * (size_t)dw) : NULL;
        const bool no_masks = (!crow && !mrow && alpha_u16 == 65535u);

        if (is_ident) {
            const uint16_t *s16row = s16 ? (s16 + (size_t)y * (size_t)sw * 4u) : NULL;
            const uint8_t *s8row = s8 ? (s8 + (size_t)y * (size_t)sw * 4u) : NULL;
            const uint8_t *map = c->src->drawn ? c->src->drawn + (size_t)y * (((size_t)sw + PGB_DRAWN_PX - 1u) / PGB_DRAWN_PX) : NULL;
            for (int x = row_x0; x < row_x1;) {
                if (map) while (x < row_x1 && !map[x / PGB_DRAWN_PX]) x = (x / PGB_DRAWN_PX + 1) * PGB_DRAWN_PX;
                if (x >= row_x1) break;
                int to = map ? (x / PGB_DRAWN_PX + 1) * PGB_DRAWN_PX : row_x1;
                while (map && to < row_x1 && map[to / PGB_DRAWN_PX]) to += PGB_DRAWN_PX;
                to = PGB_MIN(to, row_x1);
                comp_surf_hi_row_1to1(d16row, d8row, s16row, s8row, x, to, crow, rcx0, mrow, alpha_u16, no_masks, bm);
                x = to;
            }
            continue;
        }

        double py = (double)y + 0.5;
        double bx = m.c * py + m.e + m.a * ((double)c->x0 + 0.5) - 0.5;
        double by = m.d * py + m.f + m.b * ((double)c->x0 + 0.5) - 0.5;
        int64_t fx_base = fixed16(bx, 0x1p44);
        int64_t fy_base = fixed16(by, 0x1p44);

        /* 1:1 integer-shifted fast path (tight-BBox forms and groups!): zero bilinear work */
        if (!boxes && nss == 1 && fdx == 65536 && fdy == 0 && (((fx_base + 128) | (fy_base + 128)) & 0xff00) == 0) {
            const int64_t sx0 = (fx_base + 128) >> 16, sy = (fy_base + 128) >> 16;
            if (sy < 0 || sy >= sh) continue;
            const int64_t shift = sx0 - c->x0;
            const int xa = shift < 0 && row_x0 < -shift ? (int)PGB_MIN(-shift, (int64_t)row_x1) : row_x0;
            const int xb = (int)PGB_MIN((int64_t)row_x1, (int64_t)sw - shift);
            if (xa < xb) {
                const uint16_t *s16row = s16 ? (s16 + (size_t)sy * (size_t)sw * 4u + shift * 4) : NULL;
                const uint8_t  *s8row  = s8  ? (s8  + (size_t)sy * (size_t)sw * 4u + shift * 4) : NULL;
                comp_surf_hi_row_1to1(d16row, d8row, s16row, s8row, xa, xb, crow, rcx0, mrow, alpha_u16, no_masks, bm);
            }
            continue;
        }

        if (d16row) pgb_own_pages(d16row + (size_t)row_x0 * 4u, (size_t)(row_x1 - row_x0) * 4u * sizeof(uint16_t));
        /* Upright/turned exact box reduction path */
        if (boxes) {
            const box_span row_span = turned ? box_span_on(c->src, false, m.c * py + m.e, fabs(m.c) * 0.5)
                                             : box_span_on(c->src, true, m.d * py + m.f, fabs(m.d) * 0.5);
            if (row_span.to < row_span.from) continue;

            if (c->upright && !turned && x_spans) {
                const int xa = PGB_MAX(row_x0, c->x_spans_dx0);
                const int xb = PGB_MIN(row_x1, c->x_spans_dx1);
                const int su0 = c->x_spans_su0, su1 = c->x_spans_su1;
                const int sw_act = su1 - su0 + 1;
                if (xa >= xb) continue;
                if (row_span.from == row_span.to && row_span.from == prev_ry && prev_d16row &&
                    d16row && no_masks && bm == PGB_BM_NORMAL && xa == prev_xa && xb == prev_xb) {
                    memcpy(d16row + (size_t)xa * 4u, prev_d16row + (size_t)xa * 4u, (size_t)(xb - xa) * 8u);
                    continue;
                }
                if (sw_act > 0 && sw_act <= 32768) {
                    float *vbuf = sw_act <= 1024 ? vbuf_stk : vbuf_heap;
                    if (sw_act > 1024 && sw_act > vbuf_cap) {
                        float *nb = (float *)realloc(vbuf_heap, (size_t)sw_act * 4u * sizeof(float));
                        if (nb) { vbuf_heap = nb; vbuf_cap = sw_act; vbuf = nb; }
                        else vbuf = NULL;
                    }
                    if (vbuf) {
                        bool row_empty = false, opaque_row = false;
                        float hscale;
                        if (s16) {
                            uint16_t or_a = 0u, and_a = 65535u;
                            box_vert_reduce_u16_f32(s16, sw, su0, sw_act, &row_span, vbuf, &or_a, &and_a);
                            row_empty = (or_a == 0u);
                            opaque_row = (and_a == 65535u && image);
                            hscale = row_span.inv;
                        } else {
                            uint8_t or_a = 0u, and_a = 255u;
                            box_vert_reduce_f32(s8, sw, su0, sw_act, &row_span, vbuf, &or_a, &and_a);
                            row_empty = (or_a == 0u);
                            opaque_row = (and_a == 255u && image);
                            hscale = 257.0f;
                        }
                        if (row_empty) continue;
#if PGB_ARM64 || defined(__SSE2__)
                        if (is_fast_int_bm16(bm) && !(crow && c->src->by_area)) {
                            switch (bm) {
                            case PGB_BM_NORMAL:
                                comp_surf_hi_box_row_int(d16row, d8row, vbuf, su0, hscale, x_spans, c->x0, xa, xb, opaque_row, crow, rcx0, mrow, alpha_u16, no_masks, PGB_BM_NORMAL);
                                break;
                            case PGB_BM_SCREEN:
                                comp_surf_hi_box_row_int(d16row, d8row, vbuf, su0, hscale, x_spans, c->x0, xa, xb, opaque_row, crow, rcx0, mrow, alpha_u16, no_masks, PGB_BM_SCREEN);
                                break;
                            case PGB_BM_MULTIPLY:
                                comp_surf_hi_box_row_int(d16row, d8row, vbuf, su0, hscale, x_spans, c->x0, xa, xb, opaque_row, crow, rcx0, mrow, alpha_u16, no_masks, PGB_BM_MULTIPLY);
                                break;
                            case PGB_BM_EXCLUSION:
                                comp_surf_hi_box_row_int(d16row, d8row, vbuf, su0, hscale, x_spans, c->x0, xa, xb, opaque_row, crow, rcx0, mrow, alpha_u16, no_masks, PGB_BM_EXCLUSION);
                                break;
                            case PGB_BM_DIFFERENCE:
                                comp_surf_hi_box_row_int(d16row, d8row, vbuf, su0, hscale, x_spans, c->x0, xa, xb, opaque_row, crow, rcx0, mrow, alpha_u16, no_masks, PGB_BM_DIFFERENCE);
                                break;
                            case PGB_BM_DARKEN:
                                comp_surf_hi_box_row_int(d16row, d8row, vbuf, su0, hscale, x_spans, c->x0, xa, xb, opaque_row, crow, rcx0, mrow, alpha_u16, no_masks, PGB_BM_DARKEN);
                                break;
                            case PGB_BM_LIGHTEN:
                                comp_surf_hi_box_row_int(d16row, d8row, vbuf, su0, hscale, x_spans, c->x0, xa, xb, opaque_row, crow, rcx0, mrow, alpha_u16, no_masks, PGB_BM_LIGHTEN);
                                break;
                            default:
                                break;
                            }
                            if (row_span.from == row_span.to && opaque_row && d16row && no_masks && bm == PGB_BM_NORMAL) {
                                prev_ry = row_span.from; prev_d16row = d16row; prev_xa = xa; prev_xb = xb;
                            }
                            continue;
                        }
#endif
                        for (int x = xa; x < xb; x++) {
                            if (crow && crow[x - rcx0] == 0u) continue;
                            if (mrow && mrow[x] == 0u) continue;
                            const box_span *at = &x_spans[x - c->x0];
                            if (at->to < at->from) continue;
                            uint32_t px[4];
                            box_horiz_f32_to_u16(vbuf, su0, at, hscale, px);
                            if (crow && c->src->by_area) {
                                const double by = stencil_in_clip(at, &row_span, crow[x - rcx0]);
                                for (int k = 0; k < 4; k++) px[k] = (uint32_t)PGB_MIN(px[k] * by + 0.5, 65535.0);
                            }
                            comp_surf_hi_put_px(d16row, d8row, x, px[0], px[1], px[2], px[3],
                                                no_masks, alpha_u16, crow, rcx0, mrow, bm);
                        }
                        continue;
                    }
                }
            }

            for (int x = row_x0; x < row_x1; x++) {
                if (crow && crow[x - rcx0] == 0u) continue;
                if (mrow && mrow[x] == 0u) continue;
                box_span at_loc;
                const box_span *at = x_spans ? &x_spans[x - c->x0] : NULL;
                if (!at) {
                    const double px_mid = (double)x + 0.5;
                    at_loc = turned ? box_span_on(c->src, true, m.b * px_mid + m.f, fabs(m.b) * 0.5)
                                    : box_span_on(c->src, false, m.a * px_mid + m.e, fabs(m.a) * 0.5);
                    at = &at_loc;
                }
                if (at->to < at->from) continue;
                uint32_t px[4];
                sample_box_u16(s16, s8, sw, turned ? &row_span : at, turned ? at : &row_span, px);
                if (crow && c->src->by_area) {
                    const double by = stencil_in_clip(at, &row_span, crow[x - rcx0]);
                    for (int k = 0; k < 4; k++) px[k] = (uint32_t)PGB_MIN(px[k] * by + 0.5, 65535.0);
                }
                comp_surf_hi_put_px(d16row, d8row, x, px[0], px[1], px[2], px[3],
                                    no_masks, alpha_u16, crow, rcx0, mrow, bm);
            }
            continue;
        }

#if PGB_ARM64 || defined(__SSE2__)
        /* Fast horizontal 16-bit bilinear (fdy == 0, nss == 1): 1D vertical pre-blend into L1 + 2px SIMD blend */
        if (nss == 1 && fdy == 0 && is_fast_int_bm16(bm)) {
            int64_t fy_c = fy_base;
            if (image) {
                if (fy_base < -32768 || fy_base >= y_end) continue;
                int64_t my = (int64_t)(sh - 1) << 16;
                fy_c = fy_c < 0 ? 0 : fy_c > my ? my : fy_c;
            }
            int sy = (int)(fy_c >> 16);
            if (sy >= 0 && sy + 1 < sh) {
                int xa = row_x0, xb = row_x1;
                clip_linear_range(fx_base, fdx, c->x0, outer_lo_x, outer_hi_x, &xa, &xb);
                if (xa >= xb) continue;

                int xi0 = xa, xi1 = xb;
                if (sw >= 2) {
                    clip_linear_range(fx_base, fdx, c->x0, 0, ((int64_t)(sw - 1) << 16) - 1, &xi0, &xi1);
                } else {
                    xi0 = xi1 = xa;
                }

                if (xi1 - xi0 >= 4) {
                    int64_t fx_a = fx_base + (int64_t)(xi0 - c->x0) * fdx;
                    int64_t fx_b = fx_base + (int64_t)(xi1 - 1 - c->x0) * fdx;
                    int sx_min = (int)((fx_a < fx_b ? fx_a : fx_b) >> 16);
                    int sx_max = (int)((fx_a > fx_b ? fx_a : fx_b) >> 16) + 1;
                    int nsw = sx_max - sx_min + 1;
                    const uint16_t *vsrc = NULL;
                    bool vempty = false;
#if PGB_ARM64
                    const uint32_t ty = (uint32_t)(fy_c & 0xFFFF);
                    if (ty == 0u && s16) {
                        vsrc = s16 + ((size_t)sy * (size_t)sw + (size_t)sx_min) * 4u;
                    } else if (nsw > 0 && nsw <= 8192) {
                        uint16_t *vrow = nsw <= 1024 ? vrow_stk : vrow_heap;
                        if (nsw > 1024 && nsw > vrow_cap) {
                            uint16_t *nb = (uint16_t *)realloc(vrow_heap, (size_t)nsw * 4u * sizeof(uint16_t));
                            if (nb) { vrow_heap = nb; vrow_cap = nsw; vrow = nb; }
                            else vrow = NULL;
                        }
                        if (vrow) {
                            uint16x8_t vor = vdupq_n_u16(0u);
                            uint16_t or_a = 0u;
                            int i = 0;
                            if (s16) {
                                const uint16_t *s0 = s16 + ((size_t)sy * (size_t)sw + (size_t)sx_min) * 4u;
                                const uint16_t *s1 = s0 + (size_t)sw * 4u;
                                uint16_t ty16 = (uint16_t)ty, ity16 = (uint16_t)(65536u - ty);
                                for (; i + 2 <= nsw; i += 2) {
                                    uint16x8_t a0 = vld1q_u16(s0 + (size_t)i * 4u);
                                    uint16x8_t a1 = vld1q_u16(s1 + (size_t)i * 4u);
                                    vor = vorrq_u16(vor, vorrq_u16(a0, a1));
                                    uint16x4_t v0 = vrshrn_n_u32(vmlal_n_u16(vmull_n_u16(vget_low_u16(a0), ity16), vget_low_u16(a1), ty16), 16);
                                    uint16x4_t v1 = vrshrn_n_u32(vmlal_n_u16(vmull_n_u16(vget_high_u16(a0), ity16), vget_high_u16(a1), ty16), 16);
                                    vst1q_u16(vrow + (size_t)i * 4u, vcombine_u16(v0, v1));
                                }
                                for (; i < nsw; i++) {
                                    const uint16_t *p0 = s0 + (size_t)i * 4u, *p1 = s1 + (size_t)i * 4u;
                                    or_a |= (uint16_t)(p0[3] | p1[3]);
                                    uint16x4_t r = vrshrn_n_u32(vmlal_n_u16(vmull_n_u16(vld1_u16(p0), ity16), vld1_u16(p1), ty16), 16);
                                    vst1_u16(vrow + (size_t)i * 4u, r);
                                }
                            } else {
                                const uint8_t *s0 = s8 + ((size_t)sy * (size_t)sw + (size_t)sx_min) * 4u;
                                const uint8_t *s1 = s0 + (size_t)sw * 4u;
                                if (ty == 0u) {
                                    for (; i + 2 <= nsw; i += 2) {
                                        uint16x8_t a0 = neon_u8_to_u16_2px(s0 + (size_t)i * 4u);
                                        vor = vorrq_u16(vor, a0);
                                        vst1q_u16(vrow + (size_t)i * 4u, a0);
                                    }
                                    for (; i < nsw; i++) {
                                        const uint8_t *p0 = s0 + (size_t)i * 4u;
                                        or_a |= p0[3];
                                        uint16_t *vd = vrow + (size_t)i * 4u;
                                        for (int k = 0; k < 4; k++) vd[k] = (uint16_t)(p0[k] * 257u);
                                    }
                                } else {
                                    uint16_t ty16 = (uint16_t)ty, ity16 = (uint16_t)(65536u - ty);
                                    for (; i + 2 <= nsw; i += 2) {
                                        uint16x8_t a0 = neon_u8_to_u16_2px(s0 + (size_t)i * 4u);
                                        uint16x8_t a1 = neon_u8_to_u16_2px(s1 + (size_t)i * 4u);
                                        vor = vorrq_u16(vor, vorrq_u16(a0, a1));
                                        uint16x4_t v0 = vrshrn_n_u32(vmlal_n_u16(vmull_n_u16(vget_low_u16(a0), ity16), vget_low_u16(a1), ty16), 16);
                                        uint16x4_t v1 = vrshrn_n_u32(vmlal_n_u16(vmull_n_u16(vget_high_u16(a0), ity16), vget_high_u16(a1), ty16), 16);
                                        vst1q_u16(vrow + (size_t)i * 4u, vcombine_u16(v0, v1));
                                    }
                                    for (; i < nsw; i++) {
                                        const uint8_t *p0 = s0 + (size_t)i * 4u, *p1 = s1 + (size_t)i * 4u;
                                        or_a |= (uint16_t)(p0[3] | p1[3]);
                                        uint16x4_t a0 = neon_pack_u16x4(p0[0] * 257u, p0[1] * 257u, p0[2] * 257u, p0[3] * 257u);
                                        uint16x4_t a1 = neon_pack_u16x4(p1[0] * 257u, p1[1] * 257u, p1[2] * 257u, p1[3] * 257u);
                                        vst1_u16(vrow + (size_t)i * 4u, vrshrn_n_u32(vmlal_n_u16(vmull_n_u16(a0, ity16), a1, ty16), 16));
                                    }
                                }
                            }
                            or_a |= (uint16_t)(vgetq_lane_u16(vor, 3) | vgetq_lane_u16(vor, 7));
                            vempty = (or_a == 0u);
                            vsrc = vrow;
                        }
                    }
#else
                    if (nsw > 0 && nsw <= 8192) {
                        uint16_t *vrow = nsw <= 1024 ? vrow_stk : vrow_heap;
                        if (nsw > 1024 && nsw > vrow_cap) {
                            uint16_t *nb = (uint16_t *)realloc(vrow_heap, (size_t)nsw * 4u * sizeof(uint16_t));
                            if (nb) { vrow_heap = nb; vrow_cap = nsw; vrow = nb; }
                            else vrow = NULL;
                        }
                        if (vrow) {
                            const __m128i v_sign = _mm_set1_epi16((short)0x8000);
                            const uint32_t ty = (uint32_t)(((fy_c & 0xFFFF) + 2) >> 2), ity = 16384u - ty;
                            const __m128i wy_pair = _mm_set1_epi32((int)((ty << 16) | ity));
                            const __m128i v_r8192 = _mm_set1_epi32(8192);
                            __m128i vor = _mm_setzero_si128();
                            uint16_t or_a = 0u;
                            int i = 0;
                            if (s16) {
                                const uint16_t *s0 = s16 + ((size_t)sy * (size_t)sw + (size_t)sx_min) * 4u;
                                const uint16_t *s1 = s0 + (size_t)sw * 4u;
                                for (; i + 2 <= nsw; i += 2) {
                                    __m128i a0 = _mm_loadu_si128((const __m128i *)(s0 + (size_t)i * 4u));
                                    __m128i a1 = _mm_loadu_si128((const __m128i *)(s1 + (size_t)i * 4u));
                                    vor = _mm_or_si128(vor, _mm_or_si128(a0, a1));
                                    __m128i t0 = _mm_xor_si128(a0, v_sign), t1 = _mm_xor_si128(a1, v_sign);
                                    __m128i v0 = _mm_srai_epi32(_mm_add_epi32(_mm_madd_epi16(_mm_unpacklo_epi16(t0, t1), wy_pair), v_r8192), 14);
                                    __m128i v1 = _mm_srai_epi32(_mm_add_epi32(_mm_madd_epi16(_mm_unpackhi_epi16(t0, t1), wy_pair), v_r8192), 14);
                                    _mm_storeu_si128((__m128i *)(vrow + (size_t)i * 4u), _mm_packs_epi32(v0, v1));
                                }
                                for (; i < nsw; i++) {
                                    const uint16_t *p0 = s0 + (size_t)i * 4u, *p1 = s1 + (size_t)i * 4u;
                                    or_a |= (uint16_t)(p0[3] | p1[3]);
                                    __m128i t0 = _mm_xor_si128(_mm_loadl_epi64((const __m128i *)p0), v_sign);
                                    __m128i t1 = _mm_xor_si128(_mm_loadl_epi64((const __m128i *)p1), v_sign);
                                    __m128i v0 = _mm_srai_epi32(_mm_add_epi32(_mm_madd_epi16(_mm_unpacklo_epi16(t0, t1), wy_pair), v_r8192), 14);
                                    _mm_storel_epi64((__m128i *)(vrow + (size_t)i * 4u), _mm_packs_epi32(v0, v0));
                                }
                            } else {
                                const uint8_t *s0 = s8 + ((size_t)sy * (size_t)sw + (size_t)sx_min) * 4u;
                                const uint8_t *s1 = s0 + (size_t)sw * 4u;
                                for (; i + 2 <= nsw; i += 2) {
                                    __m128i a0 = sse2_u8_to_u16_2px(s0 + (size_t)i * 4u);
                                    __m128i a1 = sse2_u8_to_u16_2px(s1 + (size_t)i * 4u);
                                    vor = _mm_or_si128(vor, _mm_or_si128(a0, a1));
                                    __m128i t0 = _mm_xor_si128(a0, v_sign), t1 = _mm_xor_si128(a1, v_sign);
                                    __m128i v0 = _mm_srai_epi32(_mm_add_epi32(_mm_madd_epi16(_mm_unpacklo_epi16(t0, t1), wy_pair), v_r8192), 14);
                                    __m128i v1 = _mm_srai_epi32(_mm_add_epi32(_mm_madd_epi16(_mm_unpackhi_epi16(t0, t1), wy_pair), v_r8192), 14);
                                    _mm_storeu_si128((__m128i *)(vrow + (size_t)i * 4u), _mm_packs_epi32(v0, v1));
                                }
                                for (; i < nsw; i++) {
                                    const uint8_t *p0 = s0 + (size_t)i * 4u, *p1 = s1 + (size_t)i * 4u;
                                    or_a |= (uint16_t)(p0[3] | p1[3]);
                                    uint32_t u0, u1;
                                    memcpy(&u0, p0, 4); memcpy(&u1, p1, 4);
                                    __m128i b0 = _mm_cvtsi32_si128((int)u0);
                                    __m128i b1 = _mm_cvtsi32_si128((int)u1);
                                    __m128i t0 = _mm_xor_si128(_mm_unpacklo_epi8(b0, b0), v_sign);
                                    __m128i t1 = _mm_xor_si128(_mm_unpacklo_epi8(b1, b1), v_sign);
                                    __m128i v0 = _mm_srai_epi32(_mm_add_epi32(_mm_madd_epi16(_mm_unpacklo_epi16(t0, t1), wy_pair), v_r8192), 14);
                                    _mm_storel_epi64((__m128i *)(vrow + (size_t)i * 4u), _mm_packs_epi32(v0, v0));
                                }
                            }
                            uint16_t orb[8];
                            _mm_storeu_si128((__m128i *)orb, vor);
                            or_a |= (uint16_t)(orb[3] | orb[7]);
                            vempty = (or_a == 0u);
                            vsrc = vrow;
                        }
                    }
#endif
                    if (vsrc) {
                        int64_t fx_cur = fx_base + (int64_t)(xa - c->x0) * fdx;
                        for (int x = xa; x < xi0; x++, fx_cur += fdx) {
                            if (crow && crow[x - rcx0] == 0u) continue;
                            if (mrow && mrow[x] == 0u) continue;
                            uint32_t px[4];
                            if (!sample_bilinear_u16_safe(s16, s8, sw, sh, image, fx_cur, fy_base, px)) continue;
                            comp_surf_hi_put_px(d16row, d8row, x, px[0], px[1], px[2], px[3],
                                                no_masks, alpha_u16, crow, rcx0, mrow, bm);
                        }
                        if (!vempty) {
                            switch (bm) {
                            case PGB_BM_NORMAL:
                                comp_surf_hi_bilerp_row_int(d16row, d8row, vsrc, sx_min, xi0, xi1, fx_a, fdx, crow, rcx0, mrow, alpha_u16, no_masks, PGB_BM_NORMAL);
                                break;
                            case PGB_BM_SCREEN:
                                comp_surf_hi_bilerp_row_int(d16row, d8row, vsrc, sx_min, xi0, xi1, fx_a, fdx, crow, rcx0, mrow, alpha_u16, no_masks, PGB_BM_SCREEN);
                                break;
                            case PGB_BM_MULTIPLY:
                                comp_surf_hi_bilerp_row_int(d16row, d8row, vsrc, sx_min, xi0, xi1, fx_a, fdx, crow, rcx0, mrow, alpha_u16, no_masks, PGB_BM_MULTIPLY);
                                break;
                            case PGB_BM_EXCLUSION:
                                comp_surf_hi_bilerp_row_int(d16row, d8row, vsrc, sx_min, xi0, xi1, fx_a, fdx, crow, rcx0, mrow, alpha_u16, no_masks, PGB_BM_EXCLUSION);
                                break;
                            case PGB_BM_DIFFERENCE:
                                comp_surf_hi_bilerp_row_int(d16row, d8row, vsrc, sx_min, xi0, xi1, fx_a, fdx, crow, rcx0, mrow, alpha_u16, no_masks, PGB_BM_DIFFERENCE);
                                break;
                            case PGB_BM_DARKEN:
                                comp_surf_hi_bilerp_row_int(d16row, d8row, vsrc, sx_min, xi0, xi1, fx_a, fdx, crow, rcx0, mrow, alpha_u16, no_masks, PGB_BM_DARKEN);
                                break;
                            case PGB_BM_LIGHTEN:
                                comp_surf_hi_bilerp_row_int(d16row, d8row, vsrc, sx_min, xi0, xi1, fx_a, fdx, crow, rcx0, mrow, alpha_u16, no_masks, PGB_BM_LIGHTEN);
                                break;
                            default:
                                break;
                            }
                        }
                        fx_cur = fx_base + (int64_t)(xi1 - c->x0) * fdx;
                        for (int x = xi1; x < xb; x++, fx_cur += fdx) {
                            if (crow && crow[x - rcx0] == 0u) continue;
                            if (mrow && mrow[x] == 0u) continue;
                            uint32_t px[4];
                            if (!sample_bilinear_u16_safe(s16, s8, sw, sh, image, fx_cur, fy_base, px)) continue;
                            comp_surf_hi_put_px(d16row, d8row, x, px[0], px[1], px[2], px[3],
                                                no_masks, alpha_u16, crow, rcx0, mrow, bm);
                        }
                        continue;
                    }
                }
            }
        }
#endif

        /* Clip scanline to the exact source parallelogram (O(1), eliminates all empty rotated AABB corners!) */
        int xa = row_x0, xb = row_x1;
        clip_linear_range(fx_base, fdx, c->x0, outer_lo_x, outer_hi_x, &xa, &xb);
        clip_linear_range(fy_base, fdy, c->x0, outer_lo_y, outer_hi_y, &xa, &xb);
        if (xa >= xb) continue;

        /* Strict interior [xi0, xi1) where all nss*nss subsamples lie strictly inside [0..sw-2] x [0..sh-2] */
        int xi0 = xa, xi1 = xb;
        if (sw >= 2 && sh >= 2 && inner_lo_x <= inner_hi_x && inner_lo_y <= inner_hi_y) {
            clip_linear_range(fx_base, fdx, c->x0, inner_lo_x, inner_hi_x, &xi0, &xi1);
            clip_linear_range(fy_base, fdy, c->x0, inner_lo_y, inner_hi_y, &xi0, &xi1);
        } else {
            xi0 = xi1 = xa;
        }

#if PGB_ARM64 || defined(__SSE2__)
        if (xi1 - xi0 >= 2 && is_fast_int_bm16(bm)) {
            int64_t fx_cur = fx_base + (int64_t)(xa - c->x0) * fdx;
            int64_t fy_cur = fy_base + (int64_t)(xa - c->x0) * fdy;
            for (int x = xa; x < xi0; x++, fx_cur += fdx, fy_cur += fdy) {
                if (crow && crow[x - rcx0] == 0u) continue;
                if (mrow && mrow[x] == 0u) continue;
                uint32_t sr, sg, sb, sa;
                if (nss == 1) {
                    uint32_t px[4];
                    if (!sample_bilinear_u16_safe(s16, s8, sw, sh, image, fx_cur, fy_cur, px)) continue;
                    sr = px[0]; sg = px[1]; sb = px[2]; sa = px[3];
                } else {
                    uint32_t acc[4] = { 0, 0, 0, 0 };
                    bool any = false;
                    for (int k = 0; k < n2; k++) {
                        uint32_t px[4];
                        if (!sample_bilinear_u16_safe(s16, s8, sw, sh, image, fx_cur + ss_x[k], fy_cur + ss_y[k], px)) continue;
                        any = true;
                        acc[0] += px[0]; acc[1] += px[1]; acc[2] += px[2]; acc[3] += px[3];
                    }
                    if (!any) continue;
                    uint32_t half = (uint32_t)n2 >> 1;
                    sr = (acc[0] + half) / (uint32_t)n2; sg = (acc[1] + half) / (uint32_t)n2;
                    sb = (acc[2] + half) / (uint32_t)n2; sa = (acc[3] + half) / (uint32_t)n2;
                }
                if (slant) slant_part(c, fx_cur, fy_cur, crow ? crow[x - rcx0] : 255u, &sr, &sg, &sb, &sa);
                comp_surf_hi_put_px(d16row, d8row, x, sr, sg, sb, sa, no_masks, alpha_u16, crow, rcx0, mrow, bm);
            }
            int64_t fx_in = fx_base + (int64_t)(xi0 - c->x0) * fdx;
            int64_t fy_in = fy_base + (int64_t)(xi0 - c->x0) * fdy;
            switch (bm) {
            case PGB_BM_NORMAL:
                comp_surf_hi_ss_row_int(d16row, d8row, s16, s8, sw, xi0, xi1, fx_in, fy_in, fdx, fdy, nss, n2, ss_x, ss_y, crow, rcx0, mrow, alpha_u16, no_masks, PGB_BM_NORMAL);
                break;
            case PGB_BM_SCREEN:
                comp_surf_hi_ss_row_int(d16row, d8row, s16, s8, sw, xi0, xi1, fx_in, fy_in, fdx, fdy, nss, n2, ss_x, ss_y, crow, rcx0, mrow, alpha_u16, no_masks, PGB_BM_SCREEN);
                break;
            case PGB_BM_MULTIPLY:
                comp_surf_hi_ss_row_int(d16row, d8row, s16, s8, sw, xi0, xi1, fx_in, fy_in, fdx, fdy, nss, n2, ss_x, ss_y, crow, rcx0, mrow, alpha_u16, no_masks, PGB_BM_MULTIPLY);
                break;
            case PGB_BM_EXCLUSION:
                comp_surf_hi_ss_row_int(d16row, d8row, s16, s8, sw, xi0, xi1, fx_in, fy_in, fdx, fdy, nss, n2, ss_x, ss_y, crow, rcx0, mrow, alpha_u16, no_masks, PGB_BM_EXCLUSION);
                break;
            case PGB_BM_DIFFERENCE:
                comp_surf_hi_ss_row_int(d16row, d8row, s16, s8, sw, xi0, xi1, fx_in, fy_in, fdx, fdy, nss, n2, ss_x, ss_y, crow, rcx0, mrow, alpha_u16, no_masks, PGB_BM_DIFFERENCE);
                break;
            case PGB_BM_DARKEN:
                comp_surf_hi_ss_row_int(d16row, d8row, s16, s8, sw, xi0, xi1, fx_in, fy_in, fdx, fdy, nss, n2, ss_x, ss_y, crow, rcx0, mrow, alpha_u16, no_masks, PGB_BM_DARKEN);
                break;
            case PGB_BM_LIGHTEN:
                comp_surf_hi_ss_row_int(d16row, d8row, s16, s8, sw, xi0, xi1, fx_in, fy_in, fdx, fdy, nss, n2, ss_x, ss_y, crow, rcx0, mrow, alpha_u16, no_masks, PGB_BM_LIGHTEN);
                break;
            default:
                break;
            }
            fx_cur = fx_base + (int64_t)(xi1 - c->x0) * fdx;
            fy_cur = fy_base + (int64_t)(xi1 - c->x0) * fdy;
            for (int x = xi1; x < xb; x++, fx_cur += fdx, fy_cur += fdy) {
                if (crow && crow[x - rcx0] == 0u) continue;
                if (mrow && mrow[x] == 0u) continue;
                uint32_t sr, sg, sb, sa;
                if (nss == 1) {
                    uint32_t px[4];
                    if (!sample_bilinear_u16_safe(s16, s8, sw, sh, image, fx_cur, fy_cur, px)) continue;
                    sr = px[0]; sg = px[1]; sb = px[2]; sa = px[3];
                } else {
                    uint32_t acc[4] = { 0, 0, 0, 0 };
                    bool any = false;
                    for (int k = 0; k < n2; k++) {
                        uint32_t px[4];
                        if (!sample_bilinear_u16_safe(s16, s8, sw, sh, image, fx_cur + ss_x[k], fy_cur + ss_y[k], px)) continue;
                        any = true;
                        acc[0] += px[0]; acc[1] += px[1]; acc[2] += px[2]; acc[3] += px[3];
                    }
                    if (!any) continue;
                    uint32_t half = (uint32_t)n2 >> 1;
                    sr = (acc[0] + half) / (uint32_t)n2; sg = (acc[1] + half) / (uint32_t)n2;
                    sb = (acc[2] + half) / (uint32_t)n2; sa = (acc[3] + half) / (uint32_t)n2;
                }
                if (slant) slant_part(c, fx_cur, fy_cur, crow ? crow[x - rcx0] : 255u, &sr, &sg, &sb, &sa);
                comp_surf_hi_put_px(d16row, d8row, x, sr, sg, sb, sa, no_masks, alpha_u16, crow, rcx0, mrow, bm);
            }
            continue;
        }
#endif

        /* Unified 16-bit integer SIMD bilinear + supersample + blend for ALL blend modes! */
        int64_t fx_cur = fx_base + (int64_t)(xa - c->x0) * fdx;
        int64_t fy_cur = fy_base + (int64_t)(xa - c->x0) * fdy;
        for (int x = xa; x < xb; x++, fx_cur += fdx, fy_cur += fdy) {
            if (crow && crow[x - rcx0] == 0u) continue;
            if (mrow && mrow[x] == 0u) continue;
            const bool inside = (x >= xi0 && x < xi1);
            uint32_t sr, sg, sb, sa;
            if (nss == 1) {
                uint32_t px[4];
                if (inside) {
                    if (!sample_bilinear_u16_fast_in(s16, s8, sw, fx_cur, fy_cur, px)) continue;
                } else {
                    if (!sample_bilinear_u16_safe(s16, s8, sw, sh, image, fx_cur, fy_cur, px)) continue;
                }
                sr = px[0]; sg = px[1]; sb = px[2]; sa = px[3];
            } else {
                uint32_t acc[4] = { 0, 0, 0, 0 };
                bool any = false;
                if (inside && s16) {
#if defined(__SSE2__)
                    __m128i vacc = _mm_setzero_si128();
                    for (int k = 0; k < n2; k++) {
                        int64_t sfx = fx_cur + ss_x[k], sfy = fy_cur + ss_y[k];
                        const uint16_t *p00 = s16 + ((size_t)(sfy >> 16) * (size_t)sw + (size_t)(sfx >> 16)) * 4u;
                        const uint16_t *p01 = p00 + (size_t)sw * 4u;
                        if ((p00[3] | p00[7] | p01[3] | p01[7]) == 0u) continue;
                        any = true;
                        vacc = _mm_add_epi32(vacc, sse2_bilerp_u16_pair(_mm_loadu_si128((const __m128i *)p00),
                                                                        _mm_loadu_si128((const __m128i *)p01), sfx, sfy));
                    }
                    if (!any) continue;
                    _mm_storeu_si128((__m128i *)acc, vacc);
#elif PGB_ARM64
                    uint32x4_t vacc = vdupq_n_u32(0u);
                    for (int k = 0; k < n2; k++) {
                        int64_t sfx = fx_cur + ss_x[k], sfy = fy_cur + ss_y[k];
                        const uint16_t *p00 = s16 + ((size_t)(sfy >> 16) * (size_t)sw + (size_t)(sfx >> 16)) * 4u;
                        const uint16_t *p01 = p00 + (size_t)sw * 4u;
                        if ((p00[3] | p00[7] | p01[3] | p01[7]) == 0u) continue;
                        any = true;
                        vacc = vaddw_u16(vacc, neon_bilerp_u16_pair(vld1q_u16(p00), vld1q_u16(p01), sfx, sfy));
                    }
                    if (!any) continue;
                    vst1q_u32(acc, vacc);
#else
                    for (int k = 0; k < n2; k++) {
                        uint32_t px[4];
                        if (!sample_bilinear_u16_fast_in(s16, NULL, sw, fx_cur + ss_x[k], fy_cur + ss_y[k], px)) continue;
                        any = true;
                        acc[0] += px[0]; acc[1] += px[1]; acc[2] += px[2]; acc[3] += px[3];
                    }
                    if (!any) continue;
#endif
                } else if (inside) {
                    for (int k = 0; k < n2; k++) {
                        uint32_t px[4];
                        if (!sample_bilinear_u16_fast_in(s16, s8, sw, fx_cur + ss_x[k], fy_cur + ss_y[k], px)) continue;
                        any = true;
                        acc[0] += px[0]; acc[1] += px[1]; acc[2] += px[2]; acc[3] += px[3];
                    }
                    if (!any) continue;
                } else {
                    for (int k = 0; k < n2; k++) {
                        uint32_t px[4];
                        if (!sample_bilinear_u16_safe(s16, s8, sw, sh, image, fx_cur + ss_x[k], fy_cur + ss_y[k], px)) continue;
                        any = true;
                        acc[0] += px[0]; acc[1] += px[1]; acc[2] += px[2]; acc[3] += px[3];
                    }
                    if (!any) continue;
                }
                if (n2 == 4) {
                    sr = (acc[0] + 2u) >> 2; sg = (acc[1] + 2u) >> 2;
                    sb = (acc[2] + 2u) >> 2; sa = (acc[3] + 2u) >> 2;
                } else if (n2 == 9) {
                    sr = (acc[0] + 4u) / 9u; sg = (acc[1] + 4u) / 9u;
                    sb = (acc[2] + 4u) / 9u; sa = (acc[3] + 4u) / 9u;
                } else if (n2 == 16) {
                    sr = (acc[0] + 8u) >> 4; sg = (acc[1] + 8u) >> 4;
                    sb = (acc[2] + 8u) >> 4; sa = (acc[3] + 8u) >> 4;
                } else {
                    uint32_t half = (uint32_t)n2 >> 1;
                    sr = (acc[0] + half) / (uint32_t)n2; sg = (acc[1] + half) / (uint32_t)n2;
                    sb = (acc[2] + half) / (uint32_t)n2; sa = (acc[3] + half) / (uint32_t)n2;
                }
            }
            if (slant && !inside) slant_part(c, fx_cur, fy_cur, crow ? crow[x - rcx0] : 255u, &sr, &sg, &sb, &sa);
            comp_surf_hi_put_px(d16row, d8row, x, sr, sg, sb, sa,
                                no_masks, alpha_u16, crow, rcx0, mrow, bm);
        }
    }
    free(vbuf_heap);
#if PGB_ARM64 || defined(__SSE2__)
    free(vrow_heap);
#endif
}

/* An upright image takes the pixels whose middle is in it. If there is none, because it is so thin, it takes the one where its own
 * middle is: whatever measures something leaves a mark (ISO 32000-1 10.6.5) */
static void image_seen_along(double *a, double *e, int n) {
    const double u = -*e / *a, v = (n - *e) / *a, lo = PGB_MIN(u, v), hi = PGB_MAX(u, v);
    if (!(hi - lo < 1.0) || !(fabs(lo) < 1e6) || ceil(lo - 0.5) + 0.5 < hi) return;
    const double at = floor(0.5 * (lo + hi));
    const double by = *a > 0.0 ? n : -(double)n;
    *a = by;
    *e = by > 0.0 ? -at * by : -(at + 1.0) * by;
}
static void image_seen(const pgb_surface *src, pgb_mat *m) {
    if (fabs(m->b) < 1e-6 * fabs(m->a) && fabs(m->c) < 1e-6 * fabs(m->d)) {
        image_seen_along(&m->a, &m->e, src->w);
        image_seen_along(&m->d, &m->f, src->h);
    } else if (fabs(m->a) < 1e-6 * fabs(m->b) && fabs(m->d) < 1e-6 * fabs(m->c)) {
        image_seen_along(&m->c, &m->e, src->w);
        image_seen_along(&m->b, &m->f, src->h);
    }
}

/* What it takes to lay `src` on `dst`, and where: false if nowhere. x_spans may be in `room`, for ROOM of them, or for free() */
enum { SPANS_ROOM = 1024 };
static bool comp_surf_ready(pgb_surface *dst, const pgb_surface *src, pgb_mat src_to_dst, double alpha, pgb_blend_mode bm,
                            const uint8_t *smask, comp_surf_ctx *out, box_span *room) {
    pgb_mat dst_to_src;
    if (!pgb_mat_invert(src_to_dst, &dst_to_src)) return false;

    /* Compute tight destination bounding box of src corners */
    double cx[4] = { 0, (double)src->w, (double)src->w, 0 };
    double cy[4] = { 0, 0, (double)src->h, (double)src->h };
    if (src->ink) { /* and as far as a pixel looks */
        const int *const ink = src->ink;
        if (ink[0] >= ink[2]) return false;
        const double u = 2.0 + fabs(dst_to_src.a) + fabs(dst_to_src.c), v = 2.0 + fabs(dst_to_src.b) + fabs(dst_to_src.d);
        cx[0] = cx[3] = fmax(0.0, ink[0] - u);
        cx[1] = cx[2] = fmin(src->w, ink[2] + u);
        cy[0] = cy[1] = fmax(0.0, ink[1] - v);
        cy[2] = cy[3] = fmin(src->h, ink[3] + v);
    }
    double minx = 1e30, miny = 1e30, maxx = -1e30, maxy = -1e30;
    for (int i = 0; i < 4; i++) {
        double dx, dy;
        pgb_mat_apply(src_to_dst, cx[i], cy[i], &dx, &dy);
        if (dx < minx) minx = dx;
        if (dx > maxx) maxx = dx;
        if (dy < miny) miny = dy;
        if (dy > maxy) maxy = dy;
    }
    if (!(minx < dst->w && miny < dst->h && maxx > 0.0 && maxy > 0.0)) return false;
    int x0 = minx > 1.0 ? pgb_ifloor(minx) - 1 : 0, x1 = maxx < dst->w - 1 ? pgb_iceil(maxx) + 1 : dst->w;
    int y0 = miny > 1.0 ? pgb_ifloor(miny) - 1 : 0, y1 = maxy < dst->h - 1 ? pgb_iceil(maxy) + 1 : dst->h;
    if (dst->clip) {
        int cx0_b, cy0_b, cx1_b, cy1_b;
        pgb_surf_clip_bounds(dst, &cx0_b, &cy0_b, &cx1_b, &cy1_b);
        if (cx0_b > x0) x0 = cx0_b;
        if (cy0_b > y0) y0 = cy0_b;
        if (cx1_b < x1) x1 = cx1_b;
        if (cy1_b < y1) y1 = cy1_b;
    }
    if (x0 >= x1 || y0 >= y1) return false;

    bool src_hi = (src->rgba16 != NULL && src->hi_state == 1);
    bool dst_hi = (dst->rgba16 != NULL);
    if ((!src_hi && !src->rgba) || (!dst_hi && !dst->rgba)) return false;
    if (dst_hi && dst->hi_state == 2) {
        pgb_surface_8_to_16(dst);
        dst->hi_state = 1;
    }

    const bool image = src->is_image;
    if (image && !src->by_area) image_seen(src, &dst_to_src);
    const pgb_mat m = dst_to_src;
    const bool sharp = src->sharp_enlarge;
    const bool upright = fabs(m.b) < 1e-6 * fabs(m.a) && fabs(m.c) < 1e-6 * fabs(m.d);
    const bool turned = !upright && fabs(m.a) < 1e-6 * fabs(m.b) && fabs(m.d) < 1e-6 * fabs(m.c);
    /* A stencil that is laid right on the pixels is only copied */
    const bool laid = fabs(m.a - 1.0) < 1e-6 && fabs(m.d - 1.0) < 1e-6 && fabs(m.b) < 1e-6 && fabs(m.c) < 1e-6 &&
                      fabs(m.e - round(m.e)) < 1.0 / 512.0 && fabs(m.f - round(m.f)) < 1.0 / 512.0;
    const bool boxes = (src->by_area && (upright || turned) && !laid) || (image && !src_hi && (upright ? (fmax(fabs(m.a), fabs(m.d)) > 1.05 || (sharp && fmin(fabs(m.a), fabs(m.d)) < 0.67))
                                                     : turned && (fmax(fabs(m.b), fabs(m.c)) > 1.05 || (sharp && fmin(fabs(m.b), fabs(m.c)) < 0.67))))
                    || (!image && (upright ? (fabs(m.a) > 1.05 && fabs(m.d) > 1.05)
                                           : turned && (fabs(m.b) > 1.05 && fabs(m.c) > 1.05)));
    const bool is_ident = (fabs(m.a - 1.0) < 1e-6 && fabs(m.d - 1.0) < 1e-6 &&
                           fabs(m.b) < 1e-6 && fabs(m.c) < 1e-6 &&
                           fabs(m.e) < 1e-6 && fabs(m.f) < 1e-6 && src->w == dst->w && src->h == dst->h);

    /* Precompute per-column box_spans once for all tiles (avoids O(tiles) malloc + recompute) */
    const int span_w = x1 - x0;
    box_span *x_spans = NULL;
    int dx0 = x0, dx1 = x1, su0 = 0, su1 = -1;
    if (boxes && !is_ident && span_w > 0) {
        x_spans = span_w <= SPANS_ROOM ? room : (box_span *)malloc((size_t)span_w * sizeof(box_span));
        if (x_spans) {
            const double step_m = turned ? m.b : m.a;
            const double off_m  = turned ? m.f : m.e;
            const double half_m = fabs(step_m) * 0.5;
            const int lim = turned ? src->h : src->w;
            dx0 = x1; dx1 = x0;
            su0 = lim; su1 = -1;
            for (int i = 0; i < span_w; i++) {
                box_span sp = box_span_on(src, turned, step_m * ((double)(x0 + i) + 0.5) + off_m, half_m);
                x_spans[i] = sp;
                if (sp.from <= sp.to) {
                    int x = x0 + i;
                    if (x < dx0) dx0 = x;
                    if (x + 1 > dx1) dx1 = x + 1;
                    if (sp.from < su0) su0 = sp.from;
                    if (sp.to > su1) su1 = sp.to;
                }
            }
            if (dx0 >= dx1) {
                if (x_spans != room) free(x_spans);
                return false;
            }
        }
    }
    *out = (comp_surf_ctx){ dst, src, dst_to_src, (float)alpha, bm, smask, x0, x1, y0, y1,
                            x_spans, dx0, dx1, su0, su1, upright, turned, boxes, is_ident };
    return true;
}

static uint64_t comp_surf_work(const comp_surf_ctx *c) {
    const bool src_hi = c->src->rgba16 != NULL && c->src->hi_state == 1, dst_hi = c->dst->rgba16 != NULL;
    const uint64_t px_cost = (src_hi || dst_hi) ? (c->boxes ? 20u : (c->bm != PGB_BM_NORMAL ? 16u : 8u))
                                                : (c->is_ident ? 2u : (c->boxes ? 6u : 5u));
    return (uint64_t)(c->x1 - c->x0) * (uint64_t)(c->y1 - c->y0) * px_cost;
}

static void composite_surface(pgb_surface *dst, const pgb_surface *src,
                              pgb_mat src_to_dst, double alpha,
                              pgb_blend_mode bm, const uint8_t *smask, int nthreads) {
    box_span room[SPANS_ROOM];
    comp_surf_ctx ctx;
    if (!comp_surf_ready(dst, src, src_to_dst, alpha, bm, smask, &ctx, room)) return;
    const bool src_hi = src->rgba16 != NULL && src->hi_state == 1, dst_hi = dst->rgba16 != NULL;
    pgb_parallel_fn task_fn = (src_hi || dst_hi) ? comp_surf_hi_task : comp_surf_task;
    pgb_surface_mark_dirty(dst, ctx.x0, ctx.y0, ctx.x1, ctx.y1);
    int ntasks = (ctx.y1 - ctx.y0 + 15) / 16;
    const uint64_t comp_work = comp_surf_work(&ctx);
#ifdef PGB_DISPATCH_PROF
    const pgb_mat m = ctx.dst_to_src;
    const bool boxes = ctx.boxes, turned = ctx.turned, is_ident = ctx.is_ident;
    static const char *const k_hi_tags[6][3] = {
        { "comp_hi:ident:norm",    "comp_hi:ident:int",    "comp_hi:ident:flt"    },
        { "comp_hi:shift:norm",    "comp_hi:shift:int",    "comp_hi:shift:flt"    },
        { "comp_hi:box_up:norm",   "comp_hi:box_up:int",   "comp_hi:box_up:flt"   },
        { "comp_hi:box_turn:norm", "comp_hi:box_turn:int", "comp_hi:box_turn:flt" },
        { "comp_hi:bilerp:norm",   "comp_hi:bilerp:int",   "comp_hi:bilerp:flt"   },
        { "comp_hi:ss_rot:norm",   "comp_hi:ss_rot:int",   "comp_hi:ss_rot:flt"   },
    };
    const int bm_cat = (bm == PGB_BM_NORMAL) ? 0
                     : (bm == PGB_BM_SCREEN || bm == PGB_BM_MULTIPLY || bm == PGB_BM_EXCLUSION ||
                        bm == PGB_BM_DIFFERENCE || bm == PGB_BM_DARKEN || bm == PGB_BM_LIGHTEN) ? 1 : 2;
    const double shrink_p = sqrt(fabs(m.a * m.d - m.b * m.c));
    const int nss_p = shrink_p <= 1.05 ? 1 : shrink_p >= 3.0 ? 4 : pgb_iceil(shrink_p);
    const bool is_shift_p = (!boxes && nss_p == 1 && fabs(m.a - 1.0) < 1e-4 && fabs(m.d - 1.0) < 1e-4 &&
                             fabs(m.b) < 1e-6 && fabs(m.c) < 1e-6);
    const int p_cat = is_ident ? 0 : is_shift_p ? 1 : boxes ? (turned ? 3 : 2) : (nss_p == 1 && fabs(m.b) < 1e-6) ? 4 : 5;
    pgb_parallel_for_work_prof(ntasks, nthreads, comp_work, task_fn, &ctx,
                               (src_hi || dst_hi) ? k_hi_tags[p_cat][bm_cat] : "comp_8");
#else
    pgb_parallel_for_work(ntasks, nthreads, comp_work, task_fn, &ctx);
#endif
    if (ctx.x_spans && ctx.x_spans != room) free((void *)ctx.x_spans);
}

struct pgb_laid {
    pgb_surface dst, src;
    comp_surf_ctx ctx;
    bool owned;
};

pgb_laid *pgb_laid_new(const pgb_surface *dst, const pgb_surface *src, bool owned, pgb_mat m, double alpha, pgb_blend_mode bm,
                       const uint8_t *smask, int rows[2], double *ns, size_t *bytes) {
    if (dst->rgba16 || (dst->inside && dst->clip_of) || !dst->rgba) return NULL;
    pgb_laid *const l = (pgb_laid *)malloc(sizeof(*l));
    if (!l) return NULL;
    l->dst = *dst;
    l->dst.track_dirty = false;
    l->src = *src;
    l->src.clip = NULL;
    l->owned = false;
    box_span room[SPANS_ROOM];
    size_t n = 0;
    rows[0] = rows[1] = 0;
    *ns = 0.0;
    if (!comp_surf_ready(&l->dst, &l->src, m, alpha, bm, smask, &l->ctx, room)) {
        l->ctx = (comp_surf_ctx){ .dst = &l->dst, .src = &l->src };
    } else {
        n = l->ctx.x_spans ? (size_t)(l->ctx.x1 - l->ctx.x0) * sizeof(box_span) : 0;
        if (l->ctx.x_spans == room) {
            box_span *const own = (box_span *)malloc(n);
            if (!own) { free(l); return NULL; }
            memcpy(own, room, n);
            l->ctx.x_spans = own;
        }
        rows[0] = l->ctx.y0;
        rows[1] = l->ctx.y1;
        *ns = (double)comp_surf_work(&l->ctx);
    }
    l->owned = owned;
    *bytes = sizeof(*l) + n + (owned ? (size_t)src->w * (size_t)src->h * ((src->rgba ? 4u : 0u) + (src->rgba16 ? 8u : 0u)) : 0u);
    return l;
}

void pgb_laid_rows(const pgb_laid *l, int y0, int y1) {
    comp_surf_ctx c = l->ctx;
    c.y0 = PGB_MAX(c.y0, y0);
    c.y1 = PGB_MIN(c.y1, y1);
    const bool hi = l->src.rgba16 != NULL && l->src.hi_state == 1;
    for (int i = 0; c.y0 + i * 16 < c.y1; i++) {
        if (hi) comp_surf_hi_task(i, 0, &c);
        else    comp_surf_task(i, 0, &c);
    }
}

void pgb_laid_free(pgb_laid *l) {
    if (!l) return;
    free((void *)l->ctx.x_spans);
    if (l->owned) pgb_surface_free(&l->src);
    free(l);
}

void pgb_composite_surface(pgb_surface *dst, const pgb_surface *src, pgb_mat m, double alpha, pgb_blend_mode bm, const uint8_t *smask, int nthreads) {
    inside_all in;
    bool rim = false;
    if (dst->inside && dst->clip_of) {
        const double x0 = m.e + PGB_MIN(0.0, m.a * src->w) + PGB_MIN(0.0, m.c * src->h), x1 = m.e + PGB_MAX(0.0, m.a * src->w) + PGB_MAX(0.0, m.c * src->h);
        const double y0 = m.f + PGB_MIN(0.0, m.b * src->w) + PGB_MIN(0.0, m.d * src->h), y1 = m.f + PGB_MAX(0.0, m.b * src->w) + PGB_MAX(0.0, m.d * src->h);
        const int box[4] = { (int)pgb_clampd(x0 - 2.0, 0.0, dst->w), (int)pgb_clampd(y0 - 2.0, 0.0, dst->h),
                             (int)pgb_clampd(x1 + 3.0, 0.0, dst->w), (int)pgb_clampd(y1 + 3.0, 0.0, dst->h) };
        rim = inside_take_all(dst, box, nthreads, &in);
    }
    composite_surface(dst, src, m, alpha, bm, smask, nthreads);
    if (rim) inside_give_all(&in, nthreads);
}

/* ============================================================================
 * Path Building (hot ops inlined in pgb_internal.h; cold growth & cubic here)
 * ============================================================================ */
void pgb_path_init(pgb_path *p) { memset(p, 0, sizeof(*p)); }
void pgb_path_free(pgb_path *p) { free(p->pts); free(p->subs); free(p->ctl); free(p->bends); pgb_shape_free(p->shape); memset(p, 0, sizeof(*p)); }

void pgb_path_grow_pts(pgb_path *p, size_t need) {
    size_t nc = p->pts_cap ? (p->pts_cap + (p->pts_cap >> 1) + 64) : 256;
    while (nc < need) nc = nc + (nc >> 1) + 64;
    pgb_pt *np = (pgb_pt *)realloc(p->pts, nc * sizeof(pgb_pt));
    if (np) { p->pts = np; p->pts_cap = nc; }
}

void pgb_path_grow_subs(pgb_path *p) {
    size_t nc = p->subs_cap ? (p->subs_cap + (p->subs_cap >> 1) + 32) : 32;
    pgb_subpath *ns = (pgb_subpath *)realloc(p->subs, nc * sizeof(pgb_subpath));
    if (ns) { p->subs = ns; p->subs_cap = nc; }
}

void pgb_path_room_subs(pgb_path *p, size_t need) {
    if (need <= p->subs_cap) return;
    const size_t nc = PGB_MAX(need, p->subs_cap + (p->subs_cap >> 1));
    pgb_subpath *ns = (pgb_subpath *)realloc(p->subs, nc * sizeof(pgb_subpath));
    if (ns) { p->subs = ns; p->subs_cap = nc; }
}

/* How far the control points may be from the chord, both together: the curve is within 3/8 of it. In proportion to the
 * curve, which is crisp at any scale, and no more than a small part of a pixel where the size of a pixel is known */
static inline double curve_tol(const pgb_path *p, double span) {
    double tol = span * 0.002;
    if (p->straight_tol > 0.0) tol = fmin(tol, p->straight_tol * (0.05 / PGB_STRAIGHT_PX));
    else if (p->px_tol > 0.0) tol = fmin(tol, 0.01);
    if (tol < 1e-4 && !(p->straight_tol > 0.0 && p->straight_tol < 1e-5)) tol = 1e-4;
    return tol < p->px_tol ? p->px_tol : tol;
}

/* All to one side of any page: whatever goes between its ends covers the same of it */
static inline bool cubic_is_far(double a, double b, double c, double d) {
    return (a > PGB_FAR && b > PGB_FAR && c > PGB_FAR && d > PGB_FAR) ||
           (a < -PGB_FAR && b < -PGB_FAR && c < -PGB_FAR && d < -PGB_FAR);
}

/* From a control point to the chord, times its length: to the nearest end if it lies past it, as when the curve comes back */
static inline double chord_far(double x, double y, double dx, double dy, double len2) {
    const double t = x * dx + y * dy; /* from the start */
    if (t < 0.0) return sqrt((x * x + y * y) * (len2 + 1e-6));
    if (t > len2) return sqrt(((x - dx) * (x - dx) + (y - dy) * (y - dy)) * (len2 + 1e-6));
    return len2 > 0.0 ? fabs(x * dy - y * dx) : sqrt((x * x + y * y) * 1e-6);
}

static void flatten_cubic(pgb_path *p,
                          double x0, double y0, double x1, double y1,
                          double x2, double y2, double x3, double y3,
                          double tol2, int depth) {
    double dx = x3 - x0, dy = y3 - y0;
    double len2 = dx * dx + dy * dy;
    double d1 = chord_far(x1 - x0, y1 - y0, dx, dy, len2);
    double d2 = chord_far(x2 - x0, y2 - y0, dx, dy, len2);
    if (depth >= 9 || (d1 + d2) * (d1 + d2) <= tol2 * (len2 + 1e-6) ||
        (p->px_tol != 0.0 && (cubic_is_far(x0, x1, x2, x3) || cubic_is_far(y0, y1, y2, y3)))) { /* px_tol: it is in pixels */
        pgb_path_lineto(p, x3, y3);
        return;
    }
    double x01 = 0.5 * (x0 + x1), y01 = 0.5 * (y0 + y1);
    double x12 = 0.5 * (x1 + x2), y12 = 0.5 * (y1 + y2);
    double x23 = 0.5 * (x2 + x3), y23 = 0.5 * (y2 + y3);
    double x012 = 0.5 * (x01 + x12), y012 = 0.5 * (y01 + y12);
    double x123 = 0.5 * (x12 + x23), y123 = 0.5 * (y12 + y23);
    double xm = 0.5 * (x012 + x123), ym = 0.5 * (y012 + y123);
    flatten_cubic(p, x0, y0, x01, y01, x012, y012, xm, ym, tol2, depth + 1);
    flatten_cubic(p, xm, ym, x123, y123, x23, y23, x3, y3, tol2, depth + 1);
}

bool pgb_path_add_bends(pgb_path *p, const pgb_bend *b, size_t n, uint32_t from) {
    if (p->n_bends + n > p->cap_bends) {
        const size_t cap = (p->n_bends + n) * 2u + 16u;
        pgb_bend *const v = (pgb_bend *)realloc(p->bends, cap * sizeof(*v));
        if (!v) return false;
        p->bends = v;
        p->cap_bends = cap;
    }
    for (size_t i = 0; i < n; i++) {
        p->bends[p->n_bends] = b[i];
        p->bends[p->n_bends++].at += from;
    }
    return true;
}

static inline void path_bend(pgb_path *p, size_t at, uint32_t kind, double x, double y) {
    const pgb_bend b = { (uint32_t)at, kind, (float)x, (float)y };
    pgb_path_add_bends(p, &b, 1, 0);
}

/* Adds to `out` what `path` is after `m` */
void pgb_path_through(const pgb_path *path, pgb_mat m, pgb_path *out) {
    size_t b = 0;
    for (size_t i = 0; i < path->subs_len; i++) {
        const pgb_subpath *const sp = &path->subs[i];
        for (uint32_t k = 0; k < sp->count; k++) {
            const uint32_t at = sp->start + k;
            double x, y;
            pgb_mat_apply(m, path->pts[at].x, path->pts[at].y, &x, &y);
            if (k == 0) pgb_path_moveto(out, x, y);
            else        pgb_path_lineto(out, x, y);
            while (b < path->n_bends && path->bends[b].at < at) b++;
            for (; b < path->n_bends && path->bends[b].at == at && out->pts_len > 0; b++) {
                const pgb_bend v = path->bends[b];
                path_bend(out, out->pts_len - 1, v.kind, m.a * v.x + m.c * v.y, m.b * v.x + m.d * v.y);
            }
        }
        if (sp->closed) pgb_path_close(out);
    }
    pgb_path_ensure_flat(out);
}

/* Whether the tangent of the angle from u to v is more than 1 / cot, or it is no acute angle */
static inline bool turns(double cot, double ux, double uy, double vx, double vy) {
    return !(ux * vx + uy * vy >= cot * fabs(ux * vy - uy * vx));
}

/* A curve, in chords, and its bends. A pen that goes past its ends the way of a chord instead of its own would leave a wedge there */
static void flatten_curve(pgb_path *p, double x1, double y1, double x2, double y2, double x3, double y3, double tol) {
    const double CORNER = 5.0, END = 50.0;
    const double x0 = p->cur_x, y0 = p->cur_y;
    const double ax = x1 - x0, ay = y1 - y0, bx = x2 - x1, by = y2 - y1, cx = x3 - x2, cy = y3 - y2;
    const size_t from = p->pts_len;
    flatten_cubic(p, x0, y0, x1, y1, x2, y2, x3, y3, tol * tol, 0);
    if (p->px_tol != 0.0 || from == 0 || p->pts_len <= from) return;
    double sx = ax, sy = ay, ex = cx, ey = cy;
    if (sx == 0.0 && sy == 0.0) { sx = x2 - x0; sy = y2 - y0; }
    if (sx == 0.0 && sy == 0.0) { sx = x3 - x0; sy = y3 - y0; }
    if (ex == 0.0 && ey == 0.0) { ex = x3 - x1; ey = y3 - y1; }
    if (ex == 0.0 && ey == 0.0) { ex = x3 - x0; ey = y3 - y0; }
    const pgb_pt *const q = p->pts;
    const size_t e = p->pts_len - 1;
#define WAY(a, b) (double)(a).x - (b).x, (double)(a).y - (b).y /* from b to a */
    if (turns(END, sx, sy, WAY(q[from], q[from - 1]))) path_bend(p, from - 1, BEND_START, sx, sy);
    if (turns(CORNER, ax, ay, bx, by) || turns(CORNER, bx, by, cx, cy) || turns(CORNER, ax, ay, cx, cy)) {
        for (size_t i = from; i < e; i++) if (turns(CORNER, WAY(q[i], q[i - 1]), WAY(q[i + 1], q[i]))) path_bend(p, i, BEND_TURN, 0.0, 0.0);
    }
    if (turns(END, WAY(q[e], q[e - 1]), ex, ey)) path_bend(p, e, BEND_END, ex, ey);
#undef WAY
}

void pgb_path_curveto(pgb_path *p, double x1, double y1, double x2, double y2, double x3, double y3) {
    if (!p->has_cur) pgb_path_moveto(p, x1, y1);
    else if (p->ended) pgb_path_moveto(p, p->cur_x, p->cur_y);
    if (p->keep_curves) {
        pgb_path_mark_curve(p, p->pts_len, false);
        pgb_path_lineto(p, x1, y1);
        pgb_path_lineto(p, x2, y2);
        pgb_path_lineto(p, x3, y3);
        return;
    }
    if (PGB_UNLIKELY(!p->raw_overflow)) {
        if (p->raw_len < 64) {
            p->raw[p->raw_len++] = (pgb_raw_seg){ 2, p->cur_x, p->cur_y, x1, y1, x2, y2, x3, y3 };
        } else {
            if (p->defer_flatten && p->has_deferred_cubics) {
                pgb_path_ensure_flat(p);
            }
            p->raw_overflow = true;
            p->defer_flatten = false;
        }
    }
    if (p->defer_flatten) {
        p->has_deferred_cubics = true;
        p->cur_x = x3;
        p->cur_y = y3;
        return;
    }
    if (p->straight_tol > 0.0 && pgb_cubic_is_straight(p->cur_x, p->cur_y, x1, y1, x2, y2, x3, y3, p->straight_tol)) {
        const bool ovf = p->raw_overflow;
        p->raw_overflow = true;
        pgb_path_lineto(p, x3, y3);
        p->raw_overflow = ovf;
        return;
    }
    double span = fabs(x3 - p->cur_x) + fabs(y3 - p->cur_y) + fabs(x1 - p->cur_x) + fabs(y1 - p->cur_y);
    double tol = curve_tol(p, span);
    bool prev_ovf = p->raw_overflow;
    p->raw_overflow = true; /* do not pollute raw[] with flattened polyline segments */
    flatten_curve(p, x1, y1, x2, y2, x3, y3, tol);
    p->raw_overflow = prev_ovf;
}

void pgb_path_ensure_flat(pgb_path *p) {
    if (!p->has_deferred_cubics) return;
    bool prev_defer = p->defer_flatten;
    bool prev_ovf = p->raw_overflow;
    int rlen = p->raw_len;
    p->defer_flatten = false;
    p->raw_overflow = true; /* don't re-append into raw[] while flattening! */
    p->pts_len = 0;
    p->subs_len = 0;
    p->n_bends = 0;
    p->has_cur = p->ended = false;
    for (int i = 0; i < rlen; i++) {
        const pgb_raw_seg *rs = &p->raw[i];
        if (rs->kind == 0) pgb_path_moveto(p, rs->x0, rs->y0);
        else if (rs->kind == 1) pgb_path_lineto(p, rs->x0, rs->y0);
        else if (rs->kind == 2 && p->straight_tol > 0.0 &&
                 pgb_cubic_is_straight(p->cur_x, p->cur_y, rs->x1, rs->y1, rs->x2, rs->y2, rs->x3, rs->y3, p->straight_tol)) {
            pgb_path_lineto(p, rs->x3, rs->y3);
        } else if (rs->kind == 2) {
            double span = fabs(rs->x3 - p->cur_x) + fabs(rs->y3 - p->cur_y) +
                          fabs(rs->x1 - p->cur_x) + fabs(rs->y1 - p->cur_y);
            double tol = curve_tol(p, span);
            flatten_curve(p, rs->x1, rs->y1, rs->x2, rs->y2, rs->x3, rs->y3, tol);
        } else if (rs->kind == 3) {
            pgb_path_close(p);
        }
    }
    p->defer_flatten = prev_defer;
    p->raw_overflow = prev_ovf;
    p->has_deferred_cubics = false;
}

/* ============================================================================
 * Analytical Exact Scanline Coverage Rasterizer (non-zero or even-odd)
 * Lock-free parallel horizontal bands with compact 20-byte edges for <=80 MB RSS.
 * ============================================================================ */

typedef struct rast_edge {
    float x0, y0, x1, y1; /* always y0 < y1 */
    int32_t dir;          /* +1 or -1 (0 = cancelled) */
} rast_edge;

typedef struct edge_key { uint64_t p, q; } edge_key;

static PGB_ALWAYS_INLINE edge_key key_of(const rast_edge *e) {
    float v[4];
    edge_key k;
    f4_store(v, f4_add(f4_load(&e->x0), f4_all(0.0f))); /* one and the same zero */
    memcpy(&k, v, sizeof(k));
    return k;
}

static PGB_ALWAYS_INLINE uint32_t key_hash(edge_key k) {
    const uint64_t h = (k.p ^ (k.q << 32 | k.q >> 32)) * 0x9E3779B185EBCA87ULL + k.q;
    return (uint32_t)(((h ^ (h >> 32)) * 0xC2B2AE3D27D4EB4FULL) >> 32);
}

/* Takes out each two edges that are the same but for going opposite ways: together they add nothing. Large paths that
 * go in and out of their holes by bridges are full of them, and most others have none.
 * ends[0..n_ends), if given: where the edges of each outline end, before and after */
static size_t cancel_opposite_edges(rast_edge *edges, size_t ne, uint32_t *ends, size_t n_ends) {
    if (ne < 2 || ne > 4000000) return ne;
    /* First, the edges that may have another going the opposite way: all that do, and one in some fifty of the others */
    size_t words = 64;
    while (words * 8u < ne) words <<= 1; /* 2^19 at most */
    uint32_t *const at = (uint32_t *)malloc(ne * sizeof(uint32_t));
    uint64_t *const seen = (uint64_t *)calloc(words * 2u, sizeof(uint64_t)); /* by turns, those going down and those going up */
    if (!at || !seen) { free(at); free(seen); return ne; }
    const uint32_t mask = (uint32_t)(words * 2u - 1u);
#define SEEN_BITS(h) (1ULL << ((h) >> 26) | 1ULL << ((h) >> 20 & 63u))
#define SEEN_WORD(h, up) ((((h) << 1) & mask) | (up))
    for (size_t i = 0; i < ne; i++) {
        const uint32_t h = at[i] = key_hash(key_of(&edges[i]));
        seen[SEEN_WORD(h, edges[i].dir < 0)] |= SEEN_BITS(h);
    }
    size_t n = 0;
    for (size_t i = 0; i < ne; i++) {
        const uint32_t h = at[i];
        const uint64_t bits = SEEN_BITS(h);
        at[n] = (uint32_t)i;
        n += (seen[SEEN_WORD(h, edges[i].dir > 0)] & bits) == bits;
    }
#undef SEEN_BITS
#undef SEEN_WORD
    free(seen);

    /* Then those, by a table of edges without a match so far */
    size_t size = 64, cancelled = 0;
    while (size < n * 2u) size <<= 1;
    uint32_t *const table = n > 1 ? (uint32_t *)calloc(size, sizeof(uint32_t)) : NULL; /* index + 1, 0: free, or GONE */
    enum { PROBES = 32 };
    const uint32_t GONE = UINT32_MAX;
    for (size_t k = 0; k < n && table; k++) {
        rast_edge *const e = &edges[at[k]];
        const edge_key key = key_of(e);
        size_t slot = key_hash(key) & (size - 1u), into = size;
        for (int probe = 0; probe < PROBES; probe++, slot = (slot + 1u) & (size - 1u)) {
            const uint32_t v = table[slot];
            if (v == 0u || v == GONE) {
                if (into == size) into = slot;
                if (v == 0u) break;
                continue;
            }
            rast_edge *const other = &edges[v - 1u];
            const edge_key o = key_of(other);
            if (other->dir != -e->dir || o.p != key.p || o.q != key.q) continue;
            other->dir = e->dir = 0;
            table[slot] = GONE;
            cancelled += 2;
            into = size;
            break;
        }
        if (e->dir != 0 && into != size) table[into] = at[k] + 1u;
    }
    free(table);
    free(at);
    if (cancelled == 0) return ne;

    size_t out = 0, end = 0;
    for (size_t i = 0; i < ne; i++) {
        while (ends && end < n_ends && ends[end] <= i) ends[end++] = (uint32_t)out;
        if (edges[i].dir != 0) {
            if (out != i) edges[out] = edges[i];
            out++;
        }
    }
    while (ends && end < n_ends) ends[end++] = (uint32_t)out;
    return out;
}

/* A path that goes over the same lines again and again: those that are the same become one, whose `dir` counts them. Gives
 * how many are left, or 0 if there are not that many, and then nothing has changed */
static size_t join_equal_edges(rast_edge *edges, size_t ne) {
    enum { LOOK = 4096, MOST = 32768, SLOTS = 4 * MOST };
    if (ne < 2u * MOST) return 0;
    uint32_t *const table = (uint32_t *)calloc(SLOTS, sizeof(uint32_t)); /* index + 1 */
    rast_edge *const one = (rast_edge *)malloc((size_t)MOST * sizeof(rast_edge));
    size_t n = 0;
    for (size_t i = 0; table && one && i < ne; i++) {
        if (i == LOOK && n > LOOK / 2) n = MOST + 1u; /* the first ones tell */
        if (n > MOST) break;
        const edge_key key = key_of(&edges[i]);
        size_t slot = key_hash(key) & (SLOTS - 1u);
        for (;; slot = (slot + 1u) & (SLOTS - 1u)) {
            if (!table[slot]) {
                if (n == MOST) n++;
                else {
                    one[n] = edges[i];
                    table[slot] = (uint32_t)++n;
                }
                break;
            }
            rast_edge *const e = &one[table[slot] - 1u];
            const edge_key k = key_of(e);
            if (k.p != key.p || k.q != key.q) continue;
            e->dir += edges[i].dir;
            break;
        }
    }
    const bool good = table && one && n <= MOST;
    size_t left = 0;
    for (size_t i = 0; good && i < n; i++) if (one[i].dir != 0) edges[left++] = one[i];
    if (good && left == 0) edges[left++] = one[0]; /* they are all cancelled: with a `dir` of 0 it does nothing */
    free(table);
    free(one);
    return left;
}

/* Points of the paths whose strokes are resolved in one outline; the others, by bands of the page */
#define MAX_STROKE_PTS 65536u


/* Where outlines of a path may overlap; elsewhere the winding is 0 or that of the inside */
typedef struct overlap_box { float x0, x1, y0, y1; } overlap_box;

/* A pixel as two scanlines see it: how much is covered, how much more in one than in the other, and how squarely they
 * cross the outline there */
typedef struct line_pair { float cover, apart, seen; } line_pair; /* apart: between the odd lines and the even ones */

typedef struct band_scan_ctx {
    const rast_edge *edges;
    size_t ne;
    const uint32_t *g_row_off;
    const uint32_t *g_row_idx;
    const int32_t *g_row_max_y1;
    int W, H;
    int x_min, x_max;
    int y_min, y_max;
    int band_h;
    int sub_y_cnt;
    bool even_odd;
    pgb_surface *surf;
    uint8_t *out_mask;
    bool mask_intersect;
    float r, g, b, alpha;
    pgb_blend_mode bm;
    const uint8_t *smask;
    size_t n_doubt; /* these many edges, the first ones, are of outlines that may overlap */
    int32_t sign;   /* direction of the edges that go in */
    const overlap_box *box; /* where they may */
    size_t n_box;
    /* Or NULL. The edges of band b, copied: those in doubt from band_off[2 * b] on, the others from band_off[2 * b + 1] on */
    const rast_edge *band_edges;
    const uint32_t *band_off;
    line_pair *pairs; /* or NULL. The exact scan leaves here what it sees, W by H, and paints nothing */
    bool piled; /* the outlines that may overlap only pile up */
    bool ring;  /* the last of them are of a stroke, and their edges count RING */
} band_scan_ctx;

static const overlap_box k_everywhere = { -1e30f, 1e30f, -1e30f, 1e30f };

/* The bands an edge reaches; they are 1 << sh rows high */
static inline bool edge_bands(const band_scan_ctx *c, int sh, const rast_edge *e, int *b0, int *b1) {
    const int r0 = e->y0 > 0.0f ? (int)e->y0 : 0, r1 = e->y1 < (float)c->H ? pgb_iceilf(e->y1) : c->H;
    *b0 = (PGB_MAX(r0, c->y_min) - c->y_min) >> sh;
    *b1 = (PGB_MIN(r1, c->y_max) - 1 - c->y_min) >> sh;
    return r0 < c->y_max && r1 > c->y_min;
}

typedef struct plan_block {
    struct plan_block *next;
    size_t used, cap;
    _Alignas(16) uint8_t at[];
} plan_block;

/* 16-byte aligned, not cleared */
static uint8_t *plan_room_take(pgb_plan_room *room, size_t size) {
    enum { BLOCK = 256 * 1024 };
    size = (size + 15u) & ~(size_t)15u;
    plan_block *b = room->last;
    while (b && b->cap - b->used < size && b->next) b = b->next; /* those after the last one are empty */
    if (!b || b->cap - b->used < size) {
        const size_t cap = PGB_MAX(size, (size_t)BLOCK);
        plan_block *const n = (plan_block *)malloc(sizeof(plan_block) + cap);
        if (!n) return NULL;
        n->next = NULL;
        n->used = 0;
        n->cap = cap;
        if (b) b->next = n; else room->first = n;
        b = n;
    }
    room->last = b;
    uint8_t *const p = b->at + b->used;
    b->used += size;
    return p;
}

/* Room for `n` edges until it is asked for again */
static rast_edge *plan_room_edges(pgb_plan_room *room, size_t n) {
    if (n > room->cap_edges) {
        const size_t cap = PGB_MAX(n, room->cap_edges * 2u);
        free(room->edges);
        room->edges = malloc(cap * sizeof(rast_edge));
        room->cap_edges = room->edges ? cap : 0;
    }
    return (rast_edge *)room->edges;
}

void pgb_plan_room_empty(pgb_plan_room *room) {
    const size_t KEPT = 4u << 20;
    size_t have = 0;
    for (plan_block **q = &room->first; *q;) {
        plan_block *const b = *q;
        if ((have += b->cap) > KEPT) { *q = b->next; free(b); continue; }
        b->used = 0;
        q = &b->next;
    }
    room->last = room->first;
    if (room->cap_edges * sizeof(rast_edge) > KEPT) { free(room->edges); room->edges = NULL; room->cap_edges = 0; }
}

void pgb_plan_room_free(pgb_plan_room *room) {
    for (plan_block *b = room->first, *next; b; b = next) { next = b->next; free(b); }
    free(room->edges);
    *room = (pgb_plan_room){0};
}

/* Deals the edges out to the bands, so that each one does not have to go through them all. In `room`, if there is one */
static void deal_edges(band_scan_ctx *c, int n_bands, pgb_plan_room *room) {
    if (c->ne < 1024 || n_bands < 8 || (c->band_h & (c->band_h - 1)) != 0) return;
    int sh = 0;
    while ((1 << sh) < c->band_h) sh++;
    const size_t size_off = (2u * (size_t)n_bands + 2u) * sizeof(uint32_t);
    uint32_t *off = (uint32_t *)(room ? plan_room_take(room, size_off) : malloc(size_off));
    uint16_t (*at)[2] = n_bands < 65535 ? (uint16_t (*)[2])malloc(c->ne * sizeof(*at)) : NULL; /* bands of each, [first, end) */
    if (!off || !at) { if (!room) free(off); free(at); return; }
    memset(off, 0, size_off);
    size_t total = 0;
    for (size_t i = 0; i < c->ne; i++) {
        int b0, b1;
        if (!edge_bands(c, sh, &c->edges[i], &b0, &b1)) { at[i][0] = at[i][1] = 0; continue; }
        at[i][0] = (uint16_t)b0;
        at[i][1] = (uint16_t)(b1 + 1);
        total += (size_t)(b1 - b0 + 1);
        for (int b = b0; b <= b1; b++) off[2 * b + (i >= c->n_doubt) + 2]++;
    }
    const size_t size_to = total * 2u < c->ne * (size_t)n_bands && total < (1u << 24) ? (total + 1u) * sizeof(rast_edge) : 0;
    rast_edge *to = !size_to ? NULL : (rast_edge *)(room ? plan_room_take(room, size_to) : malloc(size_to));
    if (!to) { if (!room) free(off); free(at); return; }
    for (int b = 0; b < 2 * n_bands; b++) off[b + 1] += off[b]; /* off[k + 1] is now where list k starts, and ends up where it ends */
    for (size_t i = 0; i < c->ne; i++) {
        for (int b = at[i][0]; b < at[i][1]; b++) to[off[2 * b + (i >= c->n_doubt) + 1]++] = c->edges[i];
    }
    free(at);
    c->band_edges = to;
    c->band_off = off;
}

/* A row takes in what each edge adds from one pixel to the next: going through it adding up gives how much of each
 * pixel is covered, in parts of WHOLE. In whole numbers, what goes in comes out exactly, and in any order */
#define WHOLE 65536

static inline int32_t in_parts(float v) { return (int32_t)lrintf(v * (float)WHOLE); }

/* The same as row_add_edge, wherever it is */
static void row_add_any(int32_t *row, int x0, int x1, float xl, float xr, int32_t dy) {
    if (xr <= (float)x0) { row[0] += dy; return; }
    if (xl >= (float)x1) return;
    int ix = xl > (float)x0 ? (int)xl : x0;
    const int end = xr < (float)x1 ? (int)xr : x1 - 1;
    int32_t *q = row + (ix - x0);
    const float per = (float)dy / (xr - xl);
    int32_t before = 0; /* what the pixel on the left has */
    if (xl > (float)ix && ix < end) {
        const float w = (float)(ix + 1) - xl;
        before = (int32_t)lrintf(per * w * (0.5f * w));
        *q++ += before;
        ix++;
    }
    for (; ix < end; ix++, q++) {
        const int32_t v = (int32_t)lrintf(per * ((float)ix + 0.5f - xl));
        *q += v - before;
        before = v;
    }
    const float from = PGB_MAX(xl, (float)ix) - (float)ix, to = PGB_MIN(xr - (float)ix, 1.0f); /* of the last one */
    const int32_t v = (int32_t)lrintf(per * (PGB_MAX((float)ix - xl, 0.0f) + (to - from) * (1.0f - 0.5f * (from + to))));
    q[0] += v - before;
    if (xr < (float)x1) q[1] += dy - v;
}

/* An edge between xl and xr that goes down by dy */
static PGB_ALWAYS_INLINE void row_add_edge(int32_t *row, int x0, int x1, float xl, float xr, int32_t dy) {
    if (dy == 0) return;
    if (PGB_LIKELY(xl >= (float)x0 && xr < (float)x1)) {
        const int ix = (int)xl;
        if (PGB_LIKELY(ix == (int)xr)) { /* all in this pixel */
            const int32_t after = (int32_t)lrintf((float)dy * (0.5f * (xl + xr) - (float)ix));
            row[ix - x0] += dy - after;
            row[ix - x0 + 1] += after;
            return;
        }
    }
    row_add_any(row, x0, x1, xl, xr, dy);
}

/* The rows of a band, from the pixel (x0, y0) on */
typedef struct band_rows {
    int32_t *at;
    size_t stride;
    int x0, x1, y0, y1;
    const uint8_t *skip; /* or NULL. Rows that take nothing */
} band_rows;

static PGB_ALWAYS_INLINE int32_t *band_row(const band_rows *b, int y) { return b->at + (size_t)(y - b->y0) * b->stride; }

/* Four pieces of edge, each within a row: from xa to xb, in row y, going down by dy; those not in `on` do not count */
static PGB_ALWAYS_INLINE void band_add_pieces(const band_rows *b, pgb_f4 xa, pgb_f4 xb, pgb_i4 y, pgb_i4 dy, pgb_i4 on) {
    on = i4_and(on, i4_and(i4_gt(y, i4_all(b->y0 - 1)), i4_gt(i4_all(b->y1), y)));
    if (b->skip) {
        int32_t row[4], out[4];
        i4_store(row, i4_pick(on, i4_sub(y, i4_all(b->y0)), i4_all(0)));
        for (int k = 0; k < 4; k++) out[k] = b->skip[row[k]] ? 0 : -1;
        on = i4_and(on, i4_load(out));
    }
    /* Where it takes two pixels at most, c0 goes to the first, c1 to the next and c2 to the one after: as much as dy in
     * all, and as far from the left as the middle of the piece */
    const pgb_f4 xl = f4_min(xa, xb), xr = f4_max(xa, xb), half = f4_all(0.5f);
    const pgb_i4 ix = f4_trunc(xl);
    const pgb_f4 fx = i4_float(ix), h = i4_float(dy);
    const pgb_i4 two = i4_and(i4_and(f4_le(f4_all((float)b->x0), xl), f4_lt(xr, f4_all((float)b->x1))), f4_le(xr, f4_add(fx, f4_all(2.0f))));
    const pgb_i4 ok = i4_and(on, two);
    const pgb_f4 past = f4_max(f4_sub(xr, f4_add(fx, f4_all(1.0f))), f4_all(0.0f));
    const pgb_f4 part = f4_div(f4_mul(f4_mul(half, past), past), f4_max(f4_sub(xr, xl), f4_all(1e-9f)));
    pgb_i4 c2 = f4_round(f4_mul(h, part));
    pgb_i4 c1 = i4_sub(f4_round(f4_mul(h, f4_sub(f4_mul(half, f4_add(xl, xr)), fx))), i4_add(c2, c2));
    pgb_i4 c0 = i4_and(ok, i4_sub(dy, i4_add(c1, c2))), none = i4_all(0);
    c1 = i4_and(ok, c1);
    c2 = i4_and(ok, c2);
    i4_turn(&c0, &c1, &c2, &none);
    int32_t c[4][4], row[4], col[4];
    i4_store(c[0], c0);
    i4_store(c[1], c1);
    i4_store(c[2], c2);
    i4_store(c[3], none);
    i4_store(row, i4_pick(ok, i4_sub(y, i4_all(b->y0)), i4_all(0)));
    i4_store(col, i4_pick(ok, i4_sub(ix, i4_all(b->x0)), i4_all(0)));
    for (int k = 0; k < 4; k++) {
        int32_t *const q = b->at + (size_t)row[k] * b->stride + (size_t)col[k];
        q[0] += c[k][0];
        q[1] += c[k][1];
        q[2] += c[k][2];
    }
    const unsigned wide = i4_bits(i4_and(on, i4_xor(two, i4_all(-1))));
    if (PGB_UNLIKELY(wide)) {
        float l[4], r[4];
        int32_t v[4], at[4];
        f4_store(l, xl);
        f4_store(r, xr);
        i4_store(v, dy);
        i4_store(at, y);
        for (int k = 0; k < 4; k++) if (wide >> k & 1u) row_add_edge(band_row(b, at[k]), b->x0, b->x1, l[k], r[k], v[k]);
    }
}

/* What an edge adds to the rows from y on, where it has already begun */
static void band_add_long(const band_rows *b, const rast_edge *e, int y) {
    const int end = e->y1 < (float)b->y1 ? pgb_iceilf(e->y1) : b->y1;
    const pgb_f4 ex = f4_all(e->x0), ey = f4_all(e->y0), ex1 = f4_all(e->x1), ey1 = f4_all(e->y1);
    const pgb_f4 slope = f4_all((e->x1 - e->x0) / (e->y1 - e->y0));
    const pgb_i4 sign = i4_all(e->dir >> 31);
    for (y = PGB_MAX(y, b->y0); y < end; y += 4) {
        const pgb_i4 row = i4_add(i4_all(y), i4_of(0, 1, 2, 3));
        const pgb_f4 top = i4_float(row), bottom = f4_add(top, f4_all(1.0f));
        const pgb_i4 through = f4_lt(bottom, ey1);
        const pgb_f4 xa = f4_add(ex, f4_mul(f4_sub(top, ey), slope));
        const pgb_f4 xb = f4_pick(through, f4_add(ex, f4_mul(f4_sub(bottom, ey), slope)), ex1);
        const pgb_i4 dy = f4_round(f4_mul(f4_sub(f4_min(bottom, ey1), top), f4_all((float)WHOLE)));
        band_add_pieces(b, xa, xb, row, i4_sub(i4_xor(dy, sign), sign), f4_lt(top, ey1));
    }
}

/* The four edges from i on, one coordinate in each; past the last one, some that touch no row */
static PGB_ALWAYS_INLINE const rast_edge *four_edges(const rast_edge *edges, size_t n, size_t i, rast_edge last[4], pgb_f4 v[4]) {
    const rast_edge *e = edges + i;
    if (n - i < 4) {
        for (size_t k = 0; k < 4; k++) last[k] = i + k < n ? e[k] : (rast_edge){ 0.0f, -2.0f, 0.0f, -1.0f, 1 };
        e = last;
    }
    for (int k = 0; k < 4; k++) v[k] = f4_load(&e[k].x0);
    f4_turn(&v[0], &v[1], &v[2], &v[3]);
    return e;
}

/* From where to where the edges go between two rows; *lo > *hi if none is there */
static void edges_reach(const rast_edge *edges, size_t n, float y0, float y1, float *lo, float *hi) {
    const pgb_f4 top = f4_all(y0), bottom = f4_all(y1), far = f4_all(1e30f), near = f4_all(-1e30f);
    pgb_f4 l = far, h = near;
    for (size_t i = 0; i < n; i += 4) {
        rast_edge last[4];
        pgb_f4 v[4];
        four_edges(edges, n, i, last, v);
        const pgb_i4 out = i4_or(f4_le(v[3], top), f4_le(bottom, v[1]));
        if (i4_bits(out) == 15u) continue;
        const pgb_f4 slope = f4_div(f4_sub(v[2], v[0]), f4_sub(v[3], v[1]));
        const pgb_f4 xa = f4_pick(f4_lt(v[1], top), f4_add(v[0], f4_mul(f4_sub(top, v[1]), slope)), v[0]);
        const pgb_f4 xb = f4_pick(f4_lt(bottom, v[3]), f4_add(v[0], f4_mul(f4_sub(bottom, v[1]), slope)), v[2]);
        l = f4_min(l, f4_pick(out, far, f4_min(xa, xb)));
        h = f4_max(h, f4_pick(out, near, f4_max(xa, xb)));
    }
    float a[4], b[4];
    f4_store(a, l);
    f4_store(b, h);
    *lo = PGB_MIN(PGB_MIN(a[0], a[1]), PGB_MIN(a[2], a[3]));
    *hi = PGB_MAX(PGB_MAX(b[0], b[1]), PGB_MAX(b[2], b[3]));
}

static void band_add_edges(const band_rows *b, const rast_edge *edges, size_t n) {
    const pgb_f4 top = f4_all((float)b->y0), bottom = f4_all((float)b->y1), one = f4_all(1.0f), whole = f4_all((float)WHOLE);
    for (size_t i = 0; i < n; i += 4) {
        rast_edge last[4];
        pgb_f4 v[4];
        const rast_edge *const e = four_edges(edges, n, i, last, v);
        const pgb_f4 x0 = v[0], y0 = v[1], x1 = v[2], y1 = v[3];
        if (i4_bits(i4_or(f4_le(y1, top), f4_le(bottom, y0))) == 15u) continue;
        const pgb_i4 sign = i4_sign(i4_of(e[0].dir, e[1].dir, e[2].dir, e[3].dir));
        const pgb_i4 in = f4_le(f4_all(0.0f), y0); /* starts within the page */
        const pgb_i4 row = f4_trunc(y0);
        const pgb_f4 r0 = i4_float(row), r1 = f4_add(r0, one), r2 = f4_add(r1, one);
        const pgb_f4 slope = f4_div(f4_sub(x1, x0), f4_sub(y1, y0));
        const pgb_i4 past1 = f4_lt(r1, y1), past2 = f4_lt(r2, y1);
        const pgb_f4 xa = f4_pick(past1, f4_add(x0, f4_mul(f4_sub(r1, y0), slope)), x1);
        pgb_i4 dy = i4_sub(f4_round(f4_mul(f4_sub(f4_min(r1, y1), r0), whole)), f4_round(f4_mul(f4_sub(y0, r0), whole)));
        band_add_pieces(b, x0, xa, row, i4_sub(i4_xor(dy, sign), sign), in);
        const pgb_i4 second = i4_and(in, past1);
        if (i4_bits(second)) {
            const pgb_f4 xb = f4_pick(past2, f4_add(x0, f4_mul(f4_sub(r2, y0), slope)), x1);
            dy = f4_round(f4_mul(f4_sub(f4_min(r2, y1), r1), whole));
            band_add_pieces(b, xa, xb, i4_add(row, i4_all(1)), i4_sub(i4_xor(dy, sign), sign), second);
        }
        const unsigned more = i4_bits(i4_or(past2, i4_xor(in, i4_all(-1))));
        if (more) {
            int32_t from[4];
            i4_store(from, i4_pick(in, i4_add(row, i4_all(2)), i4_all(0)));
            for (int k = 0; k < 4; k++) if (more >> k & 1u) band_add_long(b, &e[k], from[k]);
        }
    }
}

/* Adding up signed areas gives the coverage only where the winding stays between 0 and one same sign. Where shapes
 * of a path overlap or cross inside a pixel it does not: two copies of half a pixel would add up to a whole one.
 * Such a row is cut at every vertex and crossing. Within a strip the edges keep their order, so walking them tells
 * which ones really separate inside from outside, and only those are added */

typedef struct strip_edge { float xa, xb, x0, y0, x1, y1, slope; int32_t dir; uint32_t last; } strip_edge;

/* An edge within one row: the span of x it covers there, endpoints at [ytop, ybot], and strips it crosses */
typedef struct row_edge { float xl, xr, xa, xb; const rast_edge *e; uint32_t k0, k1; } row_edge;

typedef struct row_scratch {
    strip_edge *se;   /* 2 * cap: the edges of a strip, from left to right, and room to put others among them */
    row_edge *re;     /* cap: those of the row */
    float *ys;        /* 2 * cap + 2: where each strip starts */
    uint32_t *first;  /* 2 * cap + 3: per strip, where the edges that start there are in `order` */
    uint32_t *order;  /* cap */
    int32_t *turn;    /* 2 * cap + 3 */
    size_t cap;
} row_scratch;

/* The winding that a turn around a stroke adds, when that goes with an outline that is filled. The turns of the latter are less than
 * half of it */
enum { RING = 1 << 14 };

/* What the resolved edges are added to. `sign`: that of the signed areas already there; `most`: turns that the outline may have, and
 * those beyond are of a stroke */
typedef struct row_out { int32_t *row; int x0, x1; int32_t sign; bool even_odd; int32_t most; } row_out;

static PGB_ALWAYS_INLINE bool winds_in(const row_out *o, int32_t w) {
    return o->even_odd ? (w & 1) || w > o->most || w < -o->most : w != 0;
}

static int cmp_float(const void *a, const void *b) {
    float x = *(const float *)a, y = *(const float *)b;
    return (x > y) - (x < y);
}
static inline int strip_edge_gt(const strip_edge *p, const strip_edge *q) {
    float x = p->xa + p->xb, y = q->xa + q->xb;
    return x != y ? (x > y) : (p->dir > q->dir);
}
static int cmp_strip_edge(const void *a, const void *b) {
    const strip_edge *p = (const strip_edge *)a, *q = (const strip_edge *)b;
    float x = p->xa + p->xb, y = q->xa + q->xb;
    if (x != y) return x < y ? -1 : 1;
    return p->dir - q->dir;
}
static void sort_strip(strip_edge *a, size_t n, bool nearly) {
    if (n <= 1) return;
    if (n == 2) {
        if (strip_edge_gt(&a[0], &a[1])) { strip_edge t = a[0]; a[0] = a[1]; a[1] = t; }
        return;
    }
    if (n > 24 && !nearly) { qsort(a, n, sizeof(*a), cmp_strip_edge); return; }
    size_t moves = 0;
    const size_t limit = n > 24 ? n * 8u : SIZE_MAX;
    for (size_t i = 1; i < n; i++) {
        if (!strip_edge_gt(&a[i - 1], &a[i])) continue;
        strip_edge v = a[i];
        size_t j = i;
        do { a[j] = a[j - 1]; j--; moves++; } while (j > 0 && strip_edge_gt(&a[j - 1], &v));
        a[j] = v;
        if (PGB_UNLIKELY(moves > limit)) { qsort(a, n, sizeof(*a), cmp_strip_edge); return; }
    }
}

static inline float strip_x_at(const strip_edge *e, float y) {
    return y <= e->y0 ? e->x0 : y >= e->y1 ? e->x1 : e->x0 + (y - e->y0) * e->slope;
}

static inline float edge_x_at(const rast_edge *e, float y) {
    if (y <= e->y0) return e->x0;
    if (y >= e->y1) return e->x1;
    return e->x0 + (y - e->y0) * ((e->x1 - e->x0) / (e->y1 - e->y0));
}

/* Inline iterative quicksort + insertion sort for row_edge by xl (avoids qsort callback overhead). */
static void sort_row_edges(row_edge *a, size_t n) {
    if (n <= 1) return;
    size_t stk_lo[64], stk_hi[64];
    int sp = 0;
    size_t lo = 0, hi = n;
    for (;;) {
        while (hi - lo > 24) {
            size_t mid = lo + ((hi - lo) >> 1);
            if (a[mid].xl < a[lo].xl) { row_edge t = a[mid]; a[mid] = a[lo]; a[lo] = t; }
            if (a[hi - 1].xl < a[lo].xl) { row_edge t = a[hi - 1]; a[hi - 1] = a[lo]; a[lo] = t; }
            if (a[hi - 1].xl < a[mid].xl) { row_edge t = a[hi - 1]; a[hi - 1] = a[mid]; a[mid] = t; }
            float piv = a[mid].xl;
            size_t i = lo, j = hi;
            for (;;) {
                do { i++; } while (a[i].xl < piv);
                do { j--; } while (a[j].xl > piv);
                if (i >= j) break;
                row_edge t = a[i]; a[i] = a[j]; a[j] = t;
            }
            size_t split = j + 1;
            if (split - lo < hi - split) {
                if (sp < 64) { stk_lo[sp] = split; stk_hi[sp++] = hi; }
                hi = split;
            } else {
                if (sp < 64) { stk_lo[sp] = lo; stk_hi[sp++] = split; }
                lo = split;
            }
        }
        for (size_t i = lo + 1; i < hi; i++) {
            if (a[i - 1].xl <= a[i].xl) continue;
            row_edge v = a[i];
            size_t j = i;
            do { a[j] = a[j - 1]; j--; } while (j > lo && a[j - 1].xl > v.xl);
            a[j] = v;
        }
        if (sp == 0) break;
        lo = stk_lo[--sp];
        hi = stk_hi[sp];
    }
}

static void sort_floats(float *a, size_t n) {
    if (n > 24) { qsort(a, n, sizeof(*a), cmp_float); return; }
    for (size_t i = 1; i < n; i++) {
        float v = a[i];
        size_t j = i;
        while (j > 0 && a[j - 1] > v) { a[j] = a[j - 1]; j--; }
        a[j] = v;
    }
}

/* One side of an outline: consecutive edges, one after the other from the top of the row to the bottom */
static bool is_chain(const row_edge *re, size_t n, float ytop, float ybot) {
    const int32_t dir = re[0].e->dir;
    float lo = re[0].e->y0, hi = re[0].e->y1, sum = 0.0f;
    if (n > 16) return false;
    for (size_t i = 0; i < n; i++) {
        const rast_edge *e = re[i].e;
        if (e->dir != dir) return false;
        sum += PGB_MIN(e->y1, ybot) - PGB_MAX(e->y0, ytop);
        lo = PGB_MIN(lo, e->y0);
        hi = PGB_MAX(hi, e->y1);
    }
    if (lo > ytop || hi < ybot) return false;
    if (n == 1) return true;
    if (fabsf(sum - 1.0f) > 1e-4f) return false;
    /* As high as the row between them all, and each one starts where another ends: none overlaps another */
    for (size_t i = 0; i < n; i++) {
        if (re[i].e->y0 <= ytop) continue;
        bool found = false;
        for (size_t k = 0; k < n && !found; k++) found = re[k].e->y1 == re[i].e->y0 && re[k].e->x1 == re[i].e->x0;
        if (!found) return false;
    }
    return true;
}

/* Cuts the row at the vertices of these edges; returns how many strips. *net: how much the winding changes from one
 * side of them to the other, *same: whether that is the same all down the row */
static size_t row_strips(row_edge *re, size_t n, float ytop, float ybot, row_scratch *rs, int32_t *net, bool *same) {
    float *ys = rs->ys;
    size_t nv = 0;
    ys[nv++] = ytop;
    for (size_t i = 0; i < n; i++) {
        const rast_edge *e = re[i].e;
        if (e->y0 > ytop && e->y0 < ybot) ys[nv++] = e->y0;
        if (e->y1 > ytop && e->y1 < ybot) ys[nv++] = e->y1;
    }
    if (nv == 1u) {
        int32_t sum_dir = 0;
        rs->first[0] = 0;
        rs->first[1] = (uint32_t)n;
        rs->first[2] = 0;
        for (size_t i = 0; i < n; i++) {
            re[i].k0 = 0;
            re[i].k1 = 1;
            sum_dir += re[i].e->dir;
        }
        *net = sum_dir;
        *same = true;
        return 1u;
    }
    sort_floats(ys, nv);
    size_t nu = 1;
    for (size_t i = 1; i < nv; i++) if (ys[i] - ys[nu - 1] > 1e-5f) ys[nu++] = ys[i];
    /* Too many vertices for the edges there are: strips of the same height instead */
    if (nu * n > 1048576u) {
        size_t k = 1048576u / n;
        if (k < 16u) k = 16u;
        if (k > 64u) k = 64u;
        if (k < nu) {
            nu = k;
            for (size_t i = 0; i < nu; i++) ys[i] = ytop + (float)i / (float)nu;
        }
    }

    /* An edge goes through the strips whose middle it crosses */
    memset(rs->turn, 0, (nu + 1u) * sizeof(int32_t));
    memset(rs->first, 0, (nu + 2u) * sizeof(uint32_t));
    float ymid_stk[16];
    if (nu <= 16u) {
        for (size_t m = 0; m < nu; m++) {
            ymid_stk[m] = 0.5f * (ys[m] + (m + 1u < nu ? ys[m + 1u] : ybot));
        }
    }
    for (size_t i = 0; i < n; i++) {
        const float ey0 = re[i].e->y0, ey1 = re[i].e->y1;
        size_t k0, k1;
        if (ey0 <= ytop) {
            k0 = 0;
        } else if (ey0 >= ybot) {
            k0 = nu;
        } else if (nu <= 8u) {
            k0 = 0;
            while (k0 < nu && ymid_stk[k0] < ey0) k0++;
        } else {
            size_t lo = 0, hi = nu;
            while (lo < hi) {
                size_t m = (lo + hi) >> 1;
                float mid = (nu <= 16u) ? ymid_stk[m] : 0.5f * (ys[m] + (m + 1u < nu ? ys[m + 1u] : ybot));
                if (mid >= ey0) hi = m; else lo = m + 1u;
            }
            k0 = lo;
        }
        if (ey1 >= ybot) {
            k1 = nu;
        } else if (ey1 <= ytop) {
            k1 = 0;
        } else if (nu <= 8u) {
            k1 = k0;
            while (k1 < nu && ymid_stk[k1] < ey1) k1++;
        } else {
            size_t lo = k0, hi = nu;
            while (lo < hi) {
                size_t m = (lo + hi) >> 1;
                float mid = (nu <= 16u) ? ymid_stk[m] : 0.5f * (ys[m] + (m + 1u < nu ? ys[m + 1u] : ybot));
                if (mid >= ey1) hi = m; else lo = m + 1u;
            }
            k1 = lo;
        }
        if (k0 >= k1) k0 = k1 = nu;
        re[i].k0 = (uint32_t)k0;
        re[i].k1 = (uint32_t)k1;
        rs->first[k0 + 1u]++;
        rs->turn[k0] += re[i].e->dir;
        rs->turn[k1] -= re[i].e->dir;
    }
    *net = rs->turn[0];
    *same = true;
    for (size_t k = 1; k < nu; k++) if (rs->turn[k] != 0) *same = false;
    return nu;
}

/* Direct analytic 2-edge resolver when both edges span [ytop, ybot] completely (no internal vertices). */
static inline void row_resolve_pair_span(const row_edge *r0, const row_edge *r1, float ytop,
                                         int32_t w0, const row_out *o) {
    float xa0 = r0->xa, xb0 = r0->xb, xa1 = r1->xa, xb1 = r1->xb;
    int32_t d0 = r0->e->dir, d1 = r1->e->dir;
    float s0 = xa0 + xb0, s1 = xa1 + xb1;
    if (s0 > s1 || (s0 == s1 && d0 > d1)) {
        float t;
        t = xa0; xa0 = xa1; xa1 = t;
        t = xb0; xb0 = xb1; xb1 = t;
        int32_t td = d0; d0 = d1; d1 = td;
    }
    float da = xa1 - xa0, db = xb1 - xb0;
    if ((da < -1e-3f && db > 1e-3f) || (da > 1e-3f && db < -1e-3f)) {
        float t = da / (da - db);
        if (t > 1e-3f && 1.0f - t > 1e-3f) {
            float xc0 = xa0 + (xb0 - xa0) * t;
            float xc1 = xa1 + (xb1 - xa1) * t;
            /* Top strip [ytop, ytop + t] and bottom strip [ytop + t, ytop + 1] */
            for (int part = 0; part < 2; part++) {
                float a0 = part ? xc0 : xa0, b0 = part ? xb0 : xc0;
                float a1 = part ? xc1 : xa1, b1 = part ? xb1 : xc1;
                const int32_t dy = part ? WHOLE - in_parts(t) : in_parts(t);
                int32_t da_p = d0, db_p = d1;
                float sa = a0 + b0, sb = a1 + b1;
                if (sa > sb || (sa == sb && da_p > db_p)) {
                    float f;
                    f = a0; a0 = a1; a1 = f;
                    f = b0; b0 = b1; b1 = f;
                    int32_t td = da_p; da_p = db_p; db_p = td;
                }
                int32_t w = w0;
                bool in0 = winds_in(o, w);
                w += da_p;
                bool in1 = winds_in(o, w);
                if (in0 != in1) row_add_edge(o->row, o->x0, o->x1, PGB_MIN(a0, b0), PGB_MAX(a0, b0), in1 == (o->sign > 0) ? dy : -dy);
                in0 = in1;
                w += db_p;
                in1 = winds_in(o, w);
                if (in0 != in1) row_add_edge(o->row, o->x0, o->x1, PGB_MIN(a1, b1), PGB_MAX(a1, b1), in1 == (o->sign > 0) ? dy : -dy);
            }
            (void)ytop;
            return;
        }
    }
    int32_t w = w0;
    bool in0 = winds_in(o, w);
    w += d0;
    bool in1 = winds_in(o, w);
    if (in0 != in1) row_add_edge(o->row, o->x0, o->x1, PGB_MIN(xa0, xb0), PGB_MAX(xa0, xb0), in1 == (o->sign > 0) ? WHOLE : -WHOLE);
    in0 = in1;
    w += d1;
    in1 = winds_in(o, w);
    if (in0 != in1) row_add_edge(o->row, o->x0, o->x1, PGB_MIN(xa1, xb1), PGB_MAX(xa1, xb1), in1 == (o->sign > 0) ? WHOLE : -WHOLE);
}

#include "pgb_crossed.inc"

/* Adds the true outline of these edges, with winding w0 before them */
static void row_walk(const row_edge *re, size_t n, size_t nu, float ybot, int32_t w0, row_scratch *rs, const row_out *o) {
    enum { MAX_SPLITS = 1024 };
    int splits = 0;
    const float *ys = rs->ys;
    strip_edge *se = rs->se;
    for (size_t k = 0; k < nu; k++) rs->first[k + 1u] += rs->first[k];
    for (size_t i = 0; i < n; i++) if (re[i].k0 < nu) rs->order[rs->first[re[i].k0]++] = (uint32_t)i;
    size_t m = 0, next = 0;
    const float ytop = ybot - 1.0f;
    float ya = ys[0]; /* the edges kept from one strip to the next have their xb there */
    for (size_t k = 0; k < nu; k++) {
        const float yend = (k + 1 < nu) ? ys[k + 1] : ybot;
        float yb = yend;
        size_t keep = 0;
        for (size_t i = 0; i < m; i++) {
            if (se[i].last <= k) continue;
            se[keep] = se[i];
            se[keep].xa = se[i].xb;
            se[keep++].xb = strip_x_at(&se[i], yb);
        }
        m = keep;
        if (next < rs->first[k]) {
            strip_edge *in = se + rs->cap;
            size_t ni = 0;
            for (; next < rs->first[k]; next++, ni++) {
                const row_edge *q = &re[rs->order[next]];
                const rast_edge *e = q->e;
                float slope = (e->x1 - e->x0) / (e->y1 - e->y0);
                strip_edge v = { 0.0f, 0.0f, e->x0, e->y0, e->x1, e->y1, slope, e->dir, q->k1 };
                if (nu == 1u) {
                    v.xa = q->xa;
                    v.xb = q->xb;
                } else {
                    v.xa = strip_x_at(&v, ya);
                    v.xb = strip_x_at(&v, yb);
                }
                in[ni] = v;
            }
            sort_strip(in, ni, k > 0);
            sort_strip(se, m, true);
            for (size_t i = m, u = ni, at = m + ni; u > 0;) {
                if (i > 0 && strip_edge_gt(&se[i - 1], &in[u - 1])) se[--at] = se[--i];
                else                                                se[--at] = in[--u];
            }
            m += ni;
        } else {
            sort_strip(se, m, true);
        }
        for (bool whole = true;; whole = false) {
            /* Two that change places: up to where the first of them do */
            float cut = yb;
            for (size_t i = 1; i < m; i++) {
                float da = se[i].xa - se[i - 1].xa, db = se[i].xb - se[i - 1].xb;
                if ((da < -1e-3f && db > 1e-3f) || (da > 1e-3f && db < -1e-3f)) {
                    float yc = ya + (yb - ya) * (da / (da - db));
                    if (yc < cut && yc - ya > 1e-3f) cut = yc;
                }
            }
            if (cut < yb && splits < MAX_SPLITS && yb - cut > 1e-3f) {
                if (whole && m >= CROSSED_FEW && strip_crossed(se, m, ya, yb, ytop, w0, o)) { ya = yend; break; }
                splits++;
                yb = cut;
                for (size_t i = 0; i < m; i++) se[i].xb = strip_x_at(&se[i], yb);
                sort_strip(se, m, true);
                continue;
            }

            const int32_t dy = in_parts(yb - ytop) - in_parts(ya - ytop);
            int32_t w = w0;
            for (size_t i = 0; i < m; i++) {
                bool in0 = winds_in(o, w);
                w += se[i].dir;
                bool in1 = winds_in(o, w);
                if (in0 == in1) continue;
                float xl = PGB_MIN(se[i].xa, se[i].xb), xr = PGB_MAX(se[i].xa, se[i].xb);
                row_add_edge(o->row, o->x0, o->x1, xl, xr, in1 == (o->sign > 0) ? dy : -dy);
            }
            ya = yb;
            if (yb >= yend) break;
            yb = yend;
            for (size_t i = 0; i < m; i++) { se[i].xa = se[i].xb; se[i].xb = strip_x_at(&se[i], yb); }
            sort_strip(se, m, true);
        }
    }
}

/* How much of the row an edge goes down */
static inline int32_t row_edge_dy(const rast_edge *e, float ytop) {
    return in_parts(PGB_MIN(e->y1, ytop + 1.0f) - ytop) - in_parts(PGB_MAX(e->y0, ytop) - ytop);
}

/* A whole row, by groups of edges with a gap of x between them */
static void row_resolve(row_edge *re, size_t n, float ytop, row_scratch *rs, const row_out *o,
                        const overlap_box *box, size_t n_box) {
    const float ybot = ytop + 1.0f;
    /* Filter & sort boxes intersecting this row by x0 so box checks are O(1) amortized across groups */
    overlap_box rbox_stk[64];
    overlap_box *rbox = rbox_stk;
    size_t n_rbox = 0;
    bool use_rbox = true;
    float last = -1e30f;
    for (size_t k = 0; k < n_box; k++) {
        if (box[k].y1 < ytop || box[k].y0 > ybot) continue;
        if (box[k].x1 > last) last = box[k].x1;
        if (!use_rbox) continue;
        if (n_rbox == 64 && rbox == rbox_stk) {
            overlap_box *nb = (overlap_box *)malloc(n_box * sizeof(overlap_box));
            if (!nb) { use_rbox = false; continue; }
            memcpy(nb, rbox_stk, 64 * sizeof(overlap_box));
            rbox = nb;
        }
        overlap_box v = box[k];
        size_t j = n_rbox++;
        while (j > 0 && rbox[j - 1].x0 > v.x0) { rbox[j] = rbox[j - 1]; j--; }
        rbox[j] = v;
    }
    int32_t w = 0;
    size_t b_start = 0;
    for (size_t a = 0; a < n;) {
        if (re[a].xl > last) {
            /* All remaining edges lie strictly past every overlap box on this row */
            for (size_t i = a; i < n; i++) {
                const int32_t dy = row_edge_dy(re[i].e, ytop);
                if (dy > 0) row_add_edge(o->row, o->x0, o->x1, re[i].xl, re[i].xr, re[i].e->dir * dy);
            }
            break;
        }
        size_t b = a;
        int32_t net = 0;
        for (int tries = 0;; tries++) {
            float right = re[b].xr;
            for (b++; b < n && (tries >= 3 || re[b].xl <= right); b++) if (re[b].xr > right) right = re[b].xr;
            bool hit_box = false;
            if (use_rbox) {
                while (b_start < n_rbox && rbox[b_start].x1 < re[a].xl) b_start++;
                for (size_t k = b_start; k < n_rbox && rbox[k].x0 <= right; k++) {
                    if (rbox[k].x1 >= re[a].xl) { hit_box = true; break; }
                }
            } else {
                for (size_t k = 0; k < n_box; k++) {
                    if (box[k].x1 >= re[a].xl && box[k].x0 <= right && box[k].y1 >= ytop && box[k].y0 <= ybot) {
                        hit_box = true; break;
                    }
                }
            }
            const size_t cnt = b - a;
            bool all_span = true;
            int32_t sum_dir = 0;
            for (size_t i = a; i < b; i++) {
                const rast_edge *e = re[i].e;
                sum_dir += e->dir;
                if (e->y0 > ytop || e->y1 < ybot) all_span = false;
            }
            if (!hit_box) {
                if (all_span) {
                    net = sum_dir;
                    for (size_t i = a; i < b; i++) {
                        row_add_edge(o->row, o->x0, o->x1, re[i].xl, re[i].xr, re[i].e->dir * WHOLE);
                    }
                    break;
                }
                bool same = is_chain(re + a, cnt, ytop, ybot);
                net = same ? re[a].e->dir : 0;
                if (!same) row_strips(re + a, cnt, ytop, ybot, rs, &net, &same);
                if (b < n && !same) continue;
                for (size_t i = a; i < b; i++) {
                    const int32_t dy = row_edge_dy(re[i].e, ytop);
                    if (dy > 0) row_add_edge(o->row, o->x0, o->x1, re[i].xl, re[i].xr, re[i].e->dir * dy);
                }
                break;
            }
            if (all_span) {
                net = sum_dir;
                if (cnt == 1u) {
                    bool in0 = winds_in(o, w), in1 = winds_in(o, w + net);
                    if (in0 != in1) row_add_edge(o->row, o->x0, o->x1, re[a].xl, re[a].xr, in1 == (o->sign > 0) ? WHOLE : -WHOLE);
                } else if (cnt == 2u) {
                    row_resolve_pair_span(&re[a], &re[a + 1u], ytop, w, o);
                } else {
                    rs->ys[0] = ytop;
                    rs->first[0] = 0;
                    rs->first[1] = (uint32_t)cnt;
                    rs->first[2] = 0;
                    for (size_t i = a; i < b; i++) { re[i].k0 = 0; re[i].k1 = 1; }
                    row_walk(re + a, cnt, 1u, ybot, w, rs, o);
                }
                break;
            }
            if (is_chain(re + a, cnt, ytop, ybot)) {
                net = re[a].e->dir;
                bool in0 = winds_in(o, w), in1 = winds_in(o, w + net);
                for (size_t i = a; i < b && in0 != in1; i++) {
                    const int32_t dy = row_edge_dy(re[i].e, ytop);
                    row_add_edge(o->row, o->x0, o->x1, re[i].xl, re[i].xr, in1 == (o->sign > 0) ? dy : -dy);
                }
                break;
            }
            bool same;
            size_t nu = row_strips(re + a, cnt, ytop, ybot, rs, &net, &same);
            if (b < n && !same) continue; /* with the next group too */
            row_walk(re + a, cnt, nu, ybot, w, rs, o);
            break;
        }
        w += net;
        a = b;
    }
    if (rbox != rbox_stk) free(rbox);
}

/* The rows of a band marked in doubt: where one of the boxes given reaches, by their true outline */
static void band_resolve_overlaps(const rast_edge *edges, size_t ne, int by0, int by1, int H, int32_t sign, bool even_odd, int32_t turns,
                                  int32_t *add, size_t stride, int x0_b, int x1_b, const uint8_t *doubt,
                                  const overlap_box *box, size_t n_box) {
    enum { SMALL = 64 };
    const int bh = by1 - by0;
    const float fH = (float)H;
    uint32_t off[34] = {0}, idx_stk[512], first_stk[2 * SMALL + 3], order_stk[SMALL];
    uint32_t *idx = idx_stk;
    strip_edge se_stk[2 * SMALL];
    row_edge re_stk[SMALL];
    float ys_stk[2 * SMALL + 2];
    int32_t turn_stk[2 * SMALL + 3];
    row_scratch rs = { se_stk, re_stk, ys_stk, first_stk, order_stk, turn_stk, SMALL };
    void *mem = NULL;
#define EDGE_ROWS(e, r0, r1) \
    if ((e)->y1 <= (float)by0 || (e)->y0 >= (float)by1 || ((e)->x0 >= (float)x1_b && (e)->x1 >= (float)x1_b)) continue; \
    int r0 = ((e)->y0 > 0.0f) ? pgb_ifloorf((e)->y0) : 0, r1 = ((e)->y1 < fH) ? pgb_iceilf((e)->y1) : H; \
    if (r0 < by0) r0 = by0; \
    if (r1 > by1) r1 = by1
    for (size_t i = 0; i < ne; i++) {
        EDGE_ROWS(&edges[i], r0, r1);
        for (int y = r0; y < r1; y++) off[y - by0 + 2] += doubt[y - by0];
    }
    size_t most = 0;
    for (int r = 0; r < bh; r++) {
        if (off[r + 2] > most) most = off[r + 2];
        off[r + 2] += off[r + 1];
    }
    if (off[bh + 1] > 512u) idx = (uint32_t *)malloc((size_t)off[bh + 1] * sizeof(uint32_t));
    if (most > SMALL) {
        size_t each = 2u * sizeof(strip_edge) + sizeof(row_edge) + 2u * sizeof(float) + 3u * sizeof(uint32_t) + 2u * sizeof(int32_t);
        mem = malloc(most * each + 64u);
        rs.se = (strip_edge *)mem;
        if (mem) {
            rs.re = (row_edge *)rs.se;
            rs.se = (strip_edge *)(rs.re + most);
            rs.ys = (float *)(rs.se + 2u * most);
            rs.first = (uint32_t *)(rs.ys + 2u * most + 2u);
            rs.turn = (int32_t *)(rs.first + 2u * most + 3u);
            rs.order = (uint32_t *)(rs.turn + 2u * most + 3u);
            rs.cap = most;
        }
    }
    if (idx && rs.se) {
        for (size_t i = 0; i < ne; i++) {
            EDGE_ROWS(&edges[i], r0, r1);
            for (int y = r0; y < r1; y++) if (doubt[y - by0]) idx[off[y - by0 + 1]++] = (uint32_t)i;
        }
        for (int r = 0; r < bh; r++) {
            if (!doubt[r]) continue;
            const uint32_t *ri = idx + off[r];
            size_t n = off[r + 1] - off[r];
            if (n == 0) continue;
            const float ytop = (float)(by0 + r), ybot = ytop + 1.0f;
            for (size_t i = 0; i < n; i++) {
                const rast_edge *e = &edges[ri[i]];
                float xa, xb;
                if (e->y0 >= ytop && e->y1 <= ybot) {
                    xa = e->x0; xb = e->x1;
                } else {
                    float slope = (e->x1 - e->x0) / (e->y1 - e->y0);
                    xa = e->y0 >= ytop ? e->x0 : e->x0 + (ytop - e->y0) * slope;
                    xb = e->y1 <= ybot ? e->x1 : e->x0 + (ybot - e->y0) * slope;
                }
                row_edge v = { PGB_MIN(xa, xb), PGB_MAX(xa, xb), xa, xb, e, 0, 0 };
                rs.re[i] = v;
            }
            sort_row_edges(rs.re, n);
            const row_out o = { add + (size_t)r * stride, x0_b, x1_b, sign, even_odd, turns };
            row_resolve(rs.re, n, ytop, &rs, &o, box, n_box);
        }
    }
#undef EDGE_ROWS
    if (idx != idx_stk) free(idx);
    free(mem);
}

/* The first column from lx on where an edge adds something, or n */
static inline int next_edge(const int32_t *a, int lx, int n) {
#if defined(__SSE2__)
    for (; lx + 8 <= n; lx += 8) {
        const __m128i zero = _mm_setzero_si128();
        const __m128i lo = _mm_cmpeq_epi32(_mm_loadu_si128((const __m128i *)(a + lx)), zero);
        const __m128i hi = _mm_cmpeq_epi32(_mm_loadu_si128((const __m128i *)(a + lx + 4)), zero);
        const unsigned none = (unsigned)_mm_movemask_epi8(_mm_packs_epi32(lo, hi));
        if (none != 0xffffu) return lx + (__builtin_ctz(~none) >> 1);
    }
#elif PGB_ARM64
    for (; lx + 8 <= n; lx += 8) {
        const uint32x4_t lo = vreinterpretq_u32_s32(vld1q_s32(a + lx)), hi = vreinterpretq_u32_s32(vld1q_s32(a + lx + 4));
        const uint16x8_t some = vcombine_u16(vmovn_u32(vtstq_u32(lo, lo)), vmovn_u32(vtstq_u32(hi, hi)));
        const uint64_t m = vget_lane_u64(vreinterpret_u64_u8(vmovn_u16(some)), 0);
        if (m) return lx + (__builtin_ctzll(m) >> 3);
    }
#endif
    while (lx < n && a[lx] == 0) lx++;
    return lx;
}

/* How much of a pixel is covered, out of WHOLE, from what the edges up to it add */
static inline int32_t cover_of(int32_t v, bool even_odd) {
    if (even_odd) {
        v &= 2 * WHOLE - 1;
        return v <= WHOLE ? v : 2 * WHOLE - v;
    }
    v = v < 0 ? (int32_t)(0u - (uint32_t)v) : v;
    return v < 0 || v > WHOLE ? WHOLE : v;
}

#include "pgb_piled.inc"

/* Reusable per-thread scratch for wide band_scan_rows (avoids per-band calloc/mmap/page-faults at high DPI). */
typedef struct band_tls_scratch {
    int32_t *mem;
    size_t cap;
} band_tls_scratch;

enum { BAND_TLS_MOST = 131072 };
static pthread_key_t g_band_tls_key;
static pthread_once_t g_band_tls_once = PTHREAD_ONCE_INIT;

static void band_tls_dtor(void *ptr) {
    band_tls_scratch *s = (band_tls_scratch *)ptr;
    if (s) { free(s->mem); free(s); }
}
static void band_tls_init_key(void) { pthread_key_create(&g_band_tls_key, band_tls_dtor); }

static int32_t *band_tls_acquire(size_t n) {
    pthread_once(&g_band_tls_once, band_tls_init_key);
    band_tls_scratch *s = (band_tls_scratch *)pthread_getspecific(g_band_tls_key);
    if (!s) {
        s = (band_tls_scratch *)calloc(1, sizeof(*s));
        if (!s) return NULL;
        pthread_setspecific(g_band_tls_key, s);
    }
    if (n > s->cap) {
        const size_t cap = PGB_MIN(PGB_MAX(n, 32768u), (size_t)BAND_TLS_MOST);
        int32_t *const mem = (int32_t *)realloc(s->mem, cap * sizeof(int32_t));
        if (!mem) return NULL;
        s->mem = mem;
        s->cap = cap;
    }
    return s->mem;
}

static void __attribute__((destructor)) band_tls_main_cleanup(void) {
    pthread_once(&g_band_tls_once, band_tls_init_key);
    band_tls_scratch *s = (band_tls_scratch *)pthread_getspecific(g_band_tls_key);
    if (s) {
        pthread_setspecific(g_band_tls_key, NULL);
        band_tls_dtor(s);
    }
}

/* Row y of a clip mask, from what its edges add from x0 on in n pixels */
static void mask_cover_row(const band_scan_ctx *c, int y, const int32_t *row, int x0, int n) {
    uint8_t *const all = c->out_mask + (size_t)y * (size_t)c->W, *const m = all + x0;
    memset(all, 0, (size_t)x0);
    memset(m + n, 0, (size_t)(c->W - x0 - n));
    uint32_t sum = 0;
    for (int x = 0; x < n;) {
        const int to = row[x] == 0 ? next_edge(row, x, n) : x + 1;
        sum += (uint32_t)row[x];
        const uint32_t v = ((uint32_t)cover_of((int32_t)sum, c->even_odd) * 255u + WHOLE / 2u) / WHOLE;
        if (!c->mask_intersect || v == 0u) memset(m + x, (int)v, (size_t)(to - x));
        else if (v < 255u) for (int i = x; i < to; i++) m[i] = (uint8_t)((m[i] * v + 127u) / 255u);
        x = to;
    }
}

/* The colour of a fill for each part of WHOLE, 0 to 255 */
typedef struct cover_color { pgb_f4 r, g, b, a; } cover_color;

/* What four pixels covered this much take, and their opacity */
static PGB_ALWAYS_INLINE pgb_i4 cover_pixels(const cover_color *k, pgb_f4 cover, pgb_i4 *a) {
    const pgb_f4 half = f4_all(0.5f);
    *a = f4_trunc(f4_add(f4_mul(cover, k->a), half));
    const pgb_i4 r = f4_trunc(f4_add(f4_mul(cover, k->r), half)), g = f4_trunc(f4_add(f4_mul(cover, k->g), half));
    const pgb_i4 b = f4_trunc(f4_add(f4_mul(cover, k->b), half));
    return i4_or(i4_or(r, i4_shl(g, 8)), i4_or(i4_shl(b, 16), i4_shl(*a, 24)));
}

/* Paints the next four pixels, or what is left of the row. clip and mask, or NULL: how much of each shows */
static PGB_ALWAYS_INLINE void paint_four(const cover_color *k, uint8_t *dst, int left, pgb_f4 cover, const uint8_t *clip, const uint8_t *mask) {
    pgb_i4 a;
    if (left >= 4) {
        if (clip) cover = f4_mul(cover, f4_mul(f4_bytes(clip), f4_all(1.0f / 255.0f)));
        if (mask) cover = f4_mul(cover, f4_mul(f4_bytes(mask), f4_all(1.0f / 255.0f)));
        const pgb_i4 px = cover_pixels(k, cover, &a);
        i4_over(dst, px, a);
        return;
    }
    uint8_t to[16] = {0}, clip4[4] = {0}, mask4[4] = {0};
    memcpy(to, dst, (size_t)left * 4u);
    if (clip) cover = f4_mul(cover, f4_mul(f4_bytes(memcpy(clip4, clip, (size_t)left)), f4_all(1.0f / 255.0f)));
    if (mask) cover = f4_mul(cover, f4_mul(f4_bytes(memcpy(mask4, mask, (size_t)left)), f4_all(1.0f / 255.0f)));
    const pgb_i4 px = cover_pixels(k, cover, &a);
    i4_over(to, px, a);
    memcpy(dst, to, (size_t)left * 4u);
}

/* Row y of a fill, from what its edges add from x0 on in n pixels. `row` has up to 3 more, whatever they are */
static void paint_cover_row(const band_scan_ctx *c, int y, const int32_t *row, int x0, int n) {
    int rcx0 = 0, rcx1 = c->W;
    const uint8_t *const clip = pgb_surf_clip_row(c->surf, y, &rcx0, &rcx1);
    if (c->surf->clip && !clip) return;
    const uint8_t *const smask = c->smask ? c->smask + (size_t)y * (size_t)c->W + (size_t)x0 : NULL;
    uint8_t *const dst = c->surf->rgba + ((size_t)y * (size_t)c->W + (size_t)x0) * 4u;
    const bool even_odd = c->even_odd;

    if (c->bm != PGB_BM_NORMAL || rcx0 > x0 || rcx1 < x0 + n) {
        const int from = PGB_MAX(rcx0 - x0, 0), end = PGB_MIN(rcx1 - x0, n);
        uint32_t sum = 0;
        for (int x = 0; x < end;) {
            const int to = row[x] == 0 ? next_edge(row, x, end) : x + 1;
            sum += (uint32_t)row[x];
            const float cover = (float)cover_of((int32_t)sum, even_odd) * (1.0f / WHOLE) * c->alpha;
            for (int i = PGB_MAX(x, from); i < to && cover > 0.0f; i++) {
                float eff = cover;
                if (clip) eff *= clip[x0 + i - rcx0] * (1.0f / 255.0f);
                if (smask) eff *= smask[i] * (1.0f / 255.0f);
                blend_unpremul_cov(dst + i * 4, c->r, c->g, c->b, eff, c->bm);
            }
            x = to;
        }
        return;
    }

    const float full = c->alpha * (255.0f / WHOLE);
    const cover_color k = { f4_all(c->r * full), f4_all(c->g * full), f4_all(c->b * full), f4_all(full) };
    const bool shaded = clip || smask;
    const pgb_i4 whole = i4_all(WHOLE), twice = i4_all(2 * WHOLE), low = i4_all(2 * WHOLE - 1);
    pgb_i4 sum = i4_all(0);
    for (int x = 0; x < n;) {
        const pgb_i4 add = i4_load(row + x);
        if (i4_bits(i4_or(i4_gt(add, i4_all(0)), i4_sign(add))) == 0u) { /* up to the next edge, all the same */
            const int to = next_edge(row, x, n);
            const int32_t v = cover_of(i4_last(sum), even_odd);
            if (v > 0 && shaded) {
                for (; x < to; x += 4) paint_four(&k, dst + x * 4, to - x, f4_all((float)v), clip ? clip + (x0 - rcx0) + x : NULL, smask ? smask + x : NULL);
            } else if (v > 0) {
                pgb_i4 a;
                int32_t px[4], pa[4];
                i4_store(px, cover_pixels(&k, f4_all((float)v), &a));
                i4_store(pa, a);
                over_span(dst + x * 4, to - x, (uint32_t)px[0], (uint32_t)pa[0]);
            }
            x = to;
            continue;
        }
        sum = i4_add(i4_all(i4_last(sum)), i4_sums(add));
        pgb_i4 v;
        if (even_odd) {
            v = i4_and(sum, low);
            v = i4_pick(i4_gt(v, whole), i4_sub(twice, v), v);
        } else {
            const pgb_i4 sign = i4_sign(sum);
            v = i4_sub(i4_xor(sum, sign), sign);
            v = i4_pick(i4_or(i4_gt(v, whole), i4_sign(v)), whole, v);
        }
        if (shaded) paint_four(&k, dst + x * 4, n - x, i4_float(v), clip ? clip + (x0 - rcx0) + x : NULL, smask ? smask + x : NULL);
        else        paint_four(&k, dst + x * 4, n - x, i4_float(v), NULL, NULL);
        x += 4;
    }
}

/* The rows [r0, r1) of a band. Each comes out the same whatever others go with it */
static void band_scan_rows(const band_scan_ctx *c, int band_idx, int r_first, int r_end) {
    const int by0 = PGB_MAX(c->y_min + band_idx * c->band_h, r_first);
    const int by1 = PGB_MIN(PGB_MIN(c->y_min + (band_idx + 1) * c->band_h, c->y_max), r_end);
    int bh = by1 - by0;
    if (bh <= 0) return;

    const rast_edge *edges = c->edges;
    size_t ne = c->ne, n_doubt = c->n_doubt;
    if (c->band_off) {
        const uint32_t *off = c->band_off + 2 * band_idx;
        edges = c->band_edges + off[0];
        n_doubt = off[1] - off[0];
        ne = off[2] - off[0];
    }

    int W = c->W;
    if (ne == 0) {
        if (c->out_mask) memset(c->out_mask + (size_t)by0 * (size_t)W, 0, (size_t)bh * (size_t)W);
        return;
    }

    int x0_b = c->x_min;
    int x1_b = c->x_max;
    if ((c->band_off && x1_b - x0_b > 64) || (!c->band_off && ne <= 4096 && x1_b - x0_b > 128)) {
        float lx, hx;
        edges_reach(edges, ne, (float)by0, (float)by1, &lx, &hx);
        if (lx <= hx) {
            int bx0 = lx <= (float)x0_b ? x0_b : (lx >= (float)x1_b ? x1_b : pgb_ifloorf(lx) - 1);
            int bx1 = hx >= (float)x1_b ? x1_b : (hx <= (float)x0_b ? x0_b : pgb_iceilf(hx) + 1);
            if (bx0 > x0_b) x0_b = bx0;
            if (bx1 < x1_b) x1_b = bx1;
        } else {
            x1_b = x0_b;
        }
    }
    if (!c->out_mask && c->surf && c->surf->clip) {
        int cx0_b, cy0_b, cx1_b, cy1_b;
        pgb_surf_clip_bounds(c->surf, &cx0_b, &cy0_b, &cx1_b, &cy1_b);
        if (cx0_b > x0_b) x0_b = cx0_b;
        if (cx1_b < x1_b) x1_b = cx1_b;
    }
    int bw = x1_b - x0_b;
    if (bw <= 0) {
        if (c->out_mask) memset(c->out_mask + (size_t)by0 * (size_t)W, 0, (size_t)bh * (size_t)W);
        return;
    }

    bool on_heap = false;
    const size_t stride = ((size_t)bw + 6u) & ~(size_t)3u, n_add = (size_t)bh * stride; /* edges reach two more, and rows are read by fours */
    int32_t add_stk[16800], *add = add_stk;
    if (n_add > sizeof(add_stk) / sizeof(*add_stk)) {
        add = n_add <= BAND_TLS_MOST ? band_tls_acquire(n_add) : NULL;
        if (!add) {
            add = (int32_t *)malloc(n_add * sizeof(int32_t));
            if (!add) return;
            on_heap = true;
        }
    }
    memset(add, 0, n_add * sizeof(int32_t));
    /* Rows where outlines may overlap, and the boxes that reach this band */
    uint8_t doubt[32] = {0};
    overlap_box near_stk[32], *near = near_stk;
    size_t n_near = 0;
    if (n_doubt > 0 && bh <= 32) { /* band_h is more only when short of memory */
        if (c->n_box > 32) near = (overlap_box *)malloc(c->n_box * sizeof(overlap_box));
        for (size_t i = 0; i < c->n_box && near; i++) {
            const overlap_box *q = &c->box[i];
            if (q->y1 < (float)by0 || q->y0 > (float)by1) continue;
            near[n_near++] = *q;
            int r0 = q->y0 > (float)by0 ? (int)q->y0 - by0 : 0, r1 = q->y1 < (float)(by1 - 1) ? (int)q->y1 - by0 : bh - 1;
            for (int y = r0; y <= r1; y++) doubt[y] = 1;
        }
    }
    if (n_near > 0) {
        band_resolve_overlaps(edges, n_doubt, by0, by1, c->H, c->sign < 0 ? -1 : 1, c->even_odd, c->ring ? RING / 2 : INT32_MAX, add, stride,
                              x0_b, x1_b, doubt, near, n_near);
    }
    if (near != near_stk) free(near);

    band_rows rows = { add, stride, x0_b, x1_b, by0, by1, n_near > 0 ? doubt : NULL };
    band_add_edges(&rows, edges, n_doubt);
    rows.skip = NULL;
    if (c->piled && n_doubt > 0) piled_rows(edges, n_doubt, c->H, c->sign, &rows);
    band_add_edges(&rows, edges + n_doubt, ne - n_doubt);

    for (int y = by0; y < by1; y++) {
        const int32_t *const row = band_row(&rows, y);
        if (c->out_mask) mask_cover_row(c, y, row, x0_b, bw);
        else             paint_cover_row(c, y, row, x0_b, bw);
    }
    if (on_heap) free(add);
}

static void band_scan_task(int band_idx, int wid, void *v) {
    (void)wid;
    const band_scan_ctx *c = (const band_scan_ctx *)v;
    band_scan_rows(c, band_idx, 0, c->H);
}

/* A fill made ready: all but going through its rows */
struct pgb_fill_plan {
    band_scan_ctx c; /* no rows if there is nothing to draw */
    pgb_clip_state clip;
    overlap_box *boxes; /* only while it is made */
    pgb_plan_room *room;
    bool need_exact; /* dense self-overlapping path: caller must use direct exact rasterizer */
    /* A small polygon, which is quicker to draw than to make ready: only what it is */
    bool quick;
    /* Only present on quick plans. Reuse the rasterizer's actual device coordinates. */
    bool over_box;
    float left, top, right, bottom;
    pgb_mat ctm;
    pgb_pt pts[32];
    pgb_subpath sub;
    bool simple, piled;
};

/* Exact continuous-X per-pixel winding scanline rasterizer (SUB_Y = 2) for dense self-overlapping
 * paths (ne >= 50000, e.g. ovillo's 333k needles!). Evaluates exact ISO 32000-1 non-zero / even-odd
 * 1D continuous union inside every pixel without x-quantization error or signed-winding overcounting. */
/* Crossings of one pixel, packed as (q16 << 16 | tag of its edge), and sorted by the first. By digits: no branch depends on the data, and they stay in L1 */
static void sort_crossings(uint32_t *a, uint32_t *tmp, size_t n) {
    if (n <= 40) {
        for (size_t i = 1; i < n; i++) {
            uint32_t v = a[i];
            size_t j = i;
            while (j > 0 && a[j - 1] > v) { a[j] = a[j - 1]; j--; }
            a[j] = v;
        }
        return;
    }
    uint32_t lo[256] = {0}, hi[256] = {0};
    for (size_t i = 0; i < n; i++) { lo[(a[i] >> 16) & 255u]++; hi[a[i] >> 24]++; }
    uint32_t al = 0, ah = 0;
    for (int b = 0; b < 256; b++) {
        uint32_t l = lo[b], h = hi[b];
        lo[b] = al; hi[b] = ah;
        al += l; ah += h;
    }
    for (size_t i = 0; i < n; i++) tmp[lo[(a[i] >> 16) & 255u]++] = a[i];
    for (size_t i = 0; i < n; i++) a[hi[tmp[i] >> 24]++] = tmp[i];
}

/* Active edges, by columns so that a whole row of crossings is computed with SIMD */
typedef struct aet_soa {
    float *x; /* at y0: every row starts from the vertex, so no error builds up on the way down */
    float *dxdy, *y0, *y1;
    int32_t *tag; /* bit 15: it goes up; below, how squarely the scanlines cross it: 32767 if at right angles */
    size_t len, cap;
} aet_soa;

static void aet_free(aet_soa *a) {
    free(a->x); free(a->dxdy); free(a->y0); free(a->y1); free(a->tag);
    memset(a, 0, sizeof(*a));
}

static bool aet_reserve(aet_soa *a, size_t need) {
    if (need <= a->cap) return true;
    size_t cap = need + need / 2u + 1024u;
    float **f[4] = { &a->x, &a->dxdy, &a->y0, &a->y1 };
    for (int i = 0; i < 4; i++) {
        float *n = (float *)realloc(*f[i], cap * sizeof(float));
        if (!n) return false;
        *f[i] = n;
    }
    int32_t *u = (int32_t *)realloc(a->tag, cap * sizeof(int32_t));
    if (!u) return false;
    a->tag = u;
    a->cap = cap;
    return true;
}

static inline void aet_push(aet_soa *a, const rast_edge *e, float fx0) {
    size_t n = a->len++;
    a->x[n] = e->x0 - fx0;
    a->dxdy[n] = (e->x1 - e->x0) / (e->y1 - e->y0);
    a->y0[n] = e->y0;
    a->y1[n] = e->y1;
    a->tag[n] = (e->dir > 0 ? 32768 : 0) | (int32_t)(32767.0f / (1.0f + a->dxdy[n] * a->dxdy[n]));
}

/* Where each edge crosses fy, in 1/2^fr pixels, with one spare pixel before the first column and one after the last:
 * what crosses further left counts in the winding, and what does not cross at all goes with the right */
static void aet_cross(const float *restrict x, const float *restrict dxdy, const float *restrict y0,
                      const float *restrict y1, int32_t *restrict out, size_t n, float fy, float one, float bw) {
    const int32_t ione = (int32_t)one;
    for (size_t i = 0; i < n; i++) {
        float rx = x[i] + (fy - y0[i]) * dxdy[i];
        rx = rx > -1.0f ? rx : -1.0f;
        rx = rx < bw ? rx : bw;
        rx = y0[i] <= fy ? rx : bw;
        rx = y1[i] > fy ? rx : bw;
        out[i] = (int32_t)(rx * one) + ione;
    }
}

/* Paints row y, that is covered cov / full from x_min on */
static void emit_cover_row(const band_scan_ctx *c, int y, const uint32_t *cov, uint32_t full_cq) {
    const int W = c->W, x0_b = c->x_min, x1_b = c->x_max, bw = x1_b - x0_b;
    const float inv_full = 1.0f / (float)full_cq;
    if (c->out_mask) {
        uint8_t *mrow = c->out_mask + (size_t)y * (size_t)W;
        if (x0_b > 0) memset(mrow, 0, (size_t)x0_b);
        if (x1_b < W) memset(mrow + x1_b, 0, (size_t)(W - x1_b));
        for (int lx = 0; lx < bw; lx++) {
            uint32_t m = (cov[lx] * 255u + (full_cq / 2u)) / full_cq;
            if (m > 255u) m = 255u;
            int x = x0_b + lx;
            if (c->mask_intersect) mrow[x] = (uint8_t)(((uint32_t)mrow[x] * m + 127u) / 255u);
            else mrow[x] = (uint8_t)m;
        }
    } else {
        uint8_t *drow = c->surf->rgba + (size_t)y * (size_t)W * 4u;
        int rcx0 = 0, rcx1 = W;
        const uint8_t *crow = pgb_surf_clip_row(c->surf, y, &rcx0, &rcx1);
        if (c->surf->clip && !crow) return;
        const uint8_t *srow = c->smask ? (c->smask + (size_t)y * (size_t)W) : NULL;
        bool fast_solid = (c->bm == PGB_BM_NORMAL && c->alpha >= 0.999f && !crow && !srow);
        uint32_t solid_u32 = 0;
        if (fast_solid) {
            uint8_t spx[4] = { pgb_f2u8(c->r), pgb_f2u8(c->g), pgb_f2u8(c->b), 255 };
            memcpy(&solid_u32, spx, 4);
        }
        int lx0 = crow ? PGB_MAX(0, rcx0 - x0_b) : 0;
        int lx1 = crow ? PGB_MIN(bw, rcx1 - x0_b) : bw;
        for (int lx = lx0; lx < lx1; lx++) {
            uint32_t cq = cov[lx];
            if (cq == 0) continue;
            int x = x0_b + lx;
            if (fast_solid && cq >= full_cq) {
                memcpy(drow + x * 4, &solid_u32, 4);
                continue;
            }
            float ac = (float)cq * inv_full;
            float eff = ac * c->alpha;
            if (crow) eff *= crow[x - rcx0] * (1.0f / 255.0f);
            if (srow) eff *= srow[x] * (1.0f / 255.0f);
            blend_unpremul_cov(drow + x * 4, c->r, c->g, c->b, eff, c->bm);
        }
    }
}

typedef struct open_px { uint32_t px, start, n; int32_t w; } open_px;

static void exact_scan_band_task(int band_idx, int wid, void *v) {
    (void)wid;
    const band_scan_ctx *c = (const band_scan_ctx *)v;
    int by0 = c->y_min + band_idx * c->band_h;
    int by1 = by0 + c->band_h;
    if (by1 > c->y_max) by1 = c->y_max;
    int bh = by1 - by0;
    if (bh <= 0) return;

    int W = c->W;
    int x0_b = c->x_min;
    int x1_b = c->x_max;
    int bw = x1_b - x0_b;
    if (bw <= 0) return;

    const rast_edge *edges = c->edges;
    const uint32_t *g_row_off = c->g_row_off;
    const uint32_t *g_row_idx = c->g_row_idx;
    const int32_t *g_row_max_y1 = c->g_row_max_y1;

    /* A pixel where the winding cannot come back to zero is covered whatever the order of its crossings:
     * only the others are sorted */
    const int fr = (bw < 32000) ? 16 : 15;
    const uint32_t unit = 65536u >> fr, qm = (1u << fr) - 1u;
    aet_soa aet = {0};
    uint32_t *cov_row = (uint32_t *)malloc((size_t)(bw + 2) * sizeof(uint32_t));
    /* Neighbouring edges often share the pixel: with even and odd ones counted apart, neither waits for the other */
    uint64_t (*cnt)[2] = (uint64_t (*)[2])malloc((size_t)(bw + 2) * sizeof(*cnt));
    open_px *op = (open_px *)malloc((size_t)(bw + 2) * sizeof(open_px));
    int32_t *cx = NULL;
    uint32_t *ev = NULL, *tmp = NULL;
    size_t cx_cap = 0;
    if (!cov_row || !cnt || !op) goto done;

    /* Seed with edges starting strictly above by0 that still reach into [by0, by1) */
    int pre_rows = by0 - c->y_min;
    float fH = (float)c->H;
    float fx0 = (float)x0_b;
    float fbw = (float)bw;
    for (int pr = 0; pr < pre_rows; pr++) {
        if (g_row_max_y1[pr] <= by0) continue;
        uint32_t ps = g_row_off[pr], pe = g_row_off[pr + 1];
        for (uint32_t k = ps; k < pe; k++) {
            const rast_edge *e = &edges[g_row_idx[k]];
            int e_iy1 = (e->y1 < fH) ? pgb_iceilf(e->y1) : c->H;
            if (e_iy1 <= by0) continue;
            if (PGB_UNLIKELY(!aet_reserve(&aet, aet.len + 1u))) goto done;
            aet_push(&aet, e, fx0);
        }
    }

    int sub_y_cnt = c->sub_y_cnt;
    uint32_t full_cq = 65536u * (uint32_t)sub_y_cnt;

    size_t fresh = 0;
    for (int r = 0; r < bh; r++) {
        int y = by0 + r;
        int gr = y - c->y_min;
        uint32_t bs = g_row_off[gr], be = g_row_off[gr + 1];
        if (!aet_reserve(&aet, aet.len + (size_t)(be - bs))) goto done;
        for (uint32_t k = bs; k < be; k++) aet_push(&aet, &edges[g_row_idx[k]], fx0);
        if (aet.len == 0) continue;

        const size_t na = aet.len;
        if (na > cx_cap) {
            free(cx); free(ev); free(tmp);
            cx_cap = aet.cap;
            cx = (int32_t *)malloc(cx_cap * sizeof(int32_t));
            ev = (uint32_t *)malloc((cx_cap + 1u) * sizeof(uint32_t));
            tmp = (uint32_t *)malloc(cx_cap * sizeof(uint32_t));
            if (!cx || !ev || !tmp) goto done;
        }

        line_pair *const seen_row = c->pairs ? c->pairs + (size_t)y * (size_t)W + (size_t)x0_b : NULL;
        memset(cov_row, 0, (size_t)(bw + 2) * sizeof(uint32_t));
        for (int s = 0; s < sub_y_cnt; s++) {
            float fy = (float)y + ((float)s + 0.5f) / (float)sub_y_cnt;
            aet_cross(aet.x, aet.dxdy, aet.y0, aet.y1, cx, na, fy, (float)(1 << fr), fbw);
            memset(cnt, 0, (size_t)(bw + 2) * sizeof(*cnt));
            const int32_t *tag = aet.tag;
            for (size_t i = 0; i < na; i++) cnt[(uint32_t)cx[i] >> fr][i & 1u] += 1u + ((uint64_t)((uint32_t)tag[i] >> 15) << 32);

            /* Each count becomes where its crossings go: (position << 32 | step); step 0 throws them away */
            uint64_t left = cnt[0][0] + cnt[0][1];
            int32_t w = 2 * (int32_t)(left >> 32) - (int32_t)(uint32_t)left;
            uint32_t pos = 1;
            size_t no = 0;
            cnt[0][0] = cnt[0][1] = 0;
            for (int px = 1; px <= bw; px++) {
                uint64_t v = cnt[px][0] + cnt[px][1];
                uint32_t n = (uint32_t)v;
                int32_t u = (int32_t)(v >> 32), d = (int32_t)n - u;
                if (n == 0 || (!c->even_odd && (w > d || w + u < 0))) {
                    if (c->even_odd ? (w & 1) : (w != 0)) cov_row[px] += 65536u;
                    cnt[px][0] = cnt[px][1] = 0;
                } else {
                    op[no++] = (open_px){ (uint32_t)px, pos, n, w };
                    uint32_t even = (uint32_t)cnt[px][0];
                    cnt[px][0] = ((uint64_t)pos << 32) | 1u;
                    cnt[px][1] = ((uint64_t)(pos + even) << 32) | 1u;
                    pos += n;
                }
                w += u - d;
            }
            cnt[bw + 1][0] = cnt[bw + 1][1] = 0;
            if (no == 0 && !seen_row) continue;

            for (size_t i = 0; i < na; i++) {
                uint32_t x = (uint32_t)cx[i];
                uint64_t *slot = &cnt[x >> fr][i & 1u], v = *slot;
                ev[v >> 32] = ((x & qm) << 16) | (uint32_t)tag[i];
                *slot = v + (v << 32);
            }
            const int32_t inside = c->even_odd ? 1 : -1; /* bits of the winding that say so */
            for (size_t o = 0; o < no; o++) {
                uint32_t *a = ev + op[o].start, n = op[o].n, prev = 0, cq = 0, seen = 0;
                int32_t wb = op[o].w;
                sort_crossings(a, tmp, n);
                if (!seen_row || n > 40) {
                    /* With so many, how squarely they come says nothing: how the two scanlines differ tells it all */
                    for (uint32_t k = 0; k < n; k++) {
                        uint32_t q = a[k] >> 16;
                        cq += (q - prev) & (0u - (uint32_t)((wb & inside) != 0));
                        wb += (int32_t)((a[k] >> 14) & 2u) - 1;
                        prev = q;
                    }
                    seen = 32767u;
                } else {
                    for (uint32_t k = 0; k < n; k++) {
                        uint32_t q = a[k] >> 16;
                        const bool was = (wb & inside) != 0;
                        cq += (q - prev) & (0u - (uint32_t)was);
                        wb += (int32_t)((a[k] >> 14) & 2u) - 1;
                        prev = q;
                        if (was != ((wb & inside) != 0)) seen += a[k] & 32767u;
                    }
                }
                if (wb & inside) cq += (1u << fr) - prev;
                cov_row[op[o].px] += cq * unit;
                if (seen_row) seen_row[op[o].px - 1].seen += (float)seen * (1.0f / 32767.0f);
            }
            if (seen_row) {
                const float part = 1.0f / (float)full_cq, turn = s & 1 ? 2.0f : -2.0f;
                for (int px = 0; px < bw; px++) {
                    const float so_far = (float)cov_row[px + 1] * part;
                    seen_row[px].apart += turn * (so_far - seen_row[px].cover);
                    seen_row[px].cover = so_far;
                }
            }
        }

        /* Edges that have ended cross nothing: they go when enough others have come in to have to look again */
        if ((fresh += (size_t)(be - bs)) * 16u < na && y + 1 < by1) goto emit;
        fresh = 0;
        size_t keep = 0;
        const float y_next = (float)(y + 1);
        for (size_t i = 0; i < na; i++) {
            aet.x[keep] = aet.x[i]; aet.dxdy[keep] = aet.dxdy[i];
            aet.y0[keep] = aet.y0[i]; aet.y1[keep] = aet.y1[i]; aet.tag[keep] = aet.tag[i];
            keep += aet.y1[i] > y_next;
        }
        aet.len = keep;
    emit:

        if (!seen_row) emit_cover_row(c, y, cov_row + 1, full_cq);
    }

done:
    aet_free(&aet);
    free(cov_row); free(cnt); free(op); free(cx); free(ev); free(tmp);
}

/* The same for edges that count for many, see join_equal_edges */
typedef struct cross_many { uint32_t at; int32_t dir; } cross_many; /* 16 bits of pixel, 16 of fraction */
static int cross_many_cmp(const void *a, const void *b) {
    const uint32_t x = ((const cross_many *)a)->at, y = ((const cross_many *)b)->at;
    return x < y ? -1 : x > y;
}
static void joined_scan_band_task(int band_idx, int wid, void *v) {
    (void)wid;
    enum { LINES = 16 };
    const band_scan_ctx *const c = (const band_scan_ctx *)v;
    const int by0 = c->y_min + band_idx * c->band_h, by1 = PGB_MIN(by0 + c->band_h, c->y_max), bw = c->x_max - c->x_min;
    uint32_t *const cov = (uint32_t *)malloc((size_t)(bw + 1) * sizeof(uint32_t));
    uint32_t *const here = (uint32_t *)malloc(c->ne * sizeof(uint32_t));
    cross_many *const at = (cross_many *)malloc(c->ne * sizeof(cross_many));
    for (int y = by0; cov && here && at && y < by1; y++) {
        size_t n_here = 0;
        for (size_t i = 0; i < c->ne; i++) if (c->edges[i].y0 < (float)(y + 1) && c->edges[i].y1 > (float)y) here[n_here++] = (uint32_t)i;
        if (n_here == 0 && !c->out_mask) continue;
        memset(cov, 0, (size_t)(bw + 1) * sizeof(uint32_t));
        for (int s = 0; s < LINES; s++) {
            const double fy = y + (s + 0.5) / LINES;
            size_t n = 0;
            for (size_t k = 0; k < n_here; k++) {
                const rast_edge *const e = &c->edges[here[k]];
                if ((double)e->y0 > fy || (double)e->y1 <= fy) continue;
                const double x = e->x0 + (fy - e->y0) * ((double)e->x1 - e->x0) / ((double)e->y1 - e->y0) - c->x_min;
                at[n++] = (cross_many){ (uint32_t)(pgb_clampd(x, 0.0, bw) * 65536.0), e->dir };
            }
            qsort(at, n, sizeof(*at), cross_many_cmp);
            int64_t w = 0;
            for (size_t k = 0; k + 1 < n; k++) {
                w += at[k].dir;
                if (!(c->even_odd ? (w & 1) : w)) continue;
                const uint32_t a = at[k].at, b = at[k + 1].at, pa = a >> 16, pb = b >> 16;
                if (pa == pb) {
                    cov[pa] += b - a;
                    continue;
                }
                cov[pa] += 65536u - (a & 65535u);
                for (uint32_t px = pa + 1u; px < pb; px++) cov[px] += 65536u;
                cov[pb] += b & 65535u;
            }
        }
        emit_cover_row(c, y, cov, 65536u * LINES);
    }
    free(cov); free(here); free(at);
}

/* Parallel solid opaque/alpha rect fill band task for huge fills (e.g. 4000px zoom background!) */
typedef struct rect_fill_band_ctx {
    pgb_surface *surf;
    int ix0, ix1, iy0, iy1;
    int in_x0, in_x1;
    float rx0, rx1, ry0, ry1;
    float r, g, b, alpha;
    uint32_t px_u32;
    uint32_t base_a, base_sr, base_sg, base_sb, base_inv;
    int band_h;
} rect_fill_band_ctx;

static void rect_fill_band_task(int bidx, int wid, void *v) {
    (void)wid;
    const rect_fill_band_ctx *c = (const rect_fill_band_ctx *)v;
    int y0 = c->iy0 + bidx * c->band_h;
    int y1 = y0 + c->band_h;
    if (y1 > c->iy1) y1 = c->iy1;
    int W = c->surf->w;
    for (int y = y0; y < y1; y++) {
        float cy0 = (float)y > c->ry0 ? (float)y : c->ry0;
        float cy1 = (float)(y + 1) < c->ry1 ? (float)(y + 1) : c->ry1;
        float cov_y = cy1 - cy0;
        if (cov_y <= 1e-6f) continue;
        uint8_t *drow = c->surf->rgba + (size_t)y * (size_t)W * 4u;
        if (cov_y >= 0.9999f) {
            for (int x = c->ix0; x < c->in_x0; x++) {
                float cx0 = (float)x > c->rx0 ? (float)x : c->rx0;
                float cx1 = (float)(x + 1) < c->rx1 ? (float)(x + 1) : c->rx1;
                float cov = (cx1 - cx0) * cov_y;
                if (cov > 1e-6f) blend_unpremul_cov(drow + x * 4, c->r, c->g, c->b, cov * c->alpha, PGB_BM_NORMAL);
            }
            if (c->base_a == 255u) {
                uint32_t *dp32 = (uint32_t *)(drow + c->in_x0 * 4);
                int cnt = c->in_x1 - c->in_x0;
                uint32_t col = c->px_u32;
                int i = 0;
#if defined(__SSE2__)
                __m128i vc = _mm_set1_epi32((int)col);
                for (; i + 8 <= cnt; i += 8) {
                    _mm_storeu_si128((__m128i *)(dp32 + i), vc);
                    _mm_storeu_si128((__m128i *)(dp32 + i + 4), vc);
                }
#elif PGB_ARM64
                uint32x4_t vc = vdupq_n_u32(col);
                for (; i + 8 <= cnt; i += 8) {
                    vst1q_u32(dp32 + i, vc);
                    vst1q_u32(dp32 + i + 4, vc);
                }
#endif
                for (; i < cnt; i++) dp32[i] = col;
            } else if (c->base_a > 0u) {
                for (int x = c->in_x0; x < c->in_x1; x++) {
                    uint8_t *dp = drow + x * 4;
                    uint32_t t0 = dp[0] * c->base_inv + 128u; dp[0] = (uint8_t)(c->base_sr + ((t0 + (t0 >> 8)) >> 8));
                    uint32_t t1 = dp[1] * c->base_inv + 128u; dp[1] = (uint8_t)(c->base_sg + ((t1 + (t1 >> 8)) >> 8));
                    uint32_t t2 = dp[2] * c->base_inv + 128u; dp[2] = (uint8_t)(c->base_sb + ((t2 + (t2 >> 8)) >> 8));
                    uint32_t t3 = dp[3] * c->base_inv + 128u; dp[3] = (uint8_t)(c->base_a  + ((t3 + (t3 >> 8)) >> 8));
                }
            }
            for (int x = c->in_x1; x < c->ix1; x++) {
                float cx0 = (float)x > c->rx0 ? (float)x : c->rx0;
                float cx1 = (float)(x + 1) < c->rx1 ? (float)(x + 1) : c->rx1;
                float cov = (cx1 - cx0) * cov_y;
                if (cov > 1e-6f) blend_unpremul_cov(drow + x * 4, c->r, c->g, c->b, cov * c->alpha, PGB_BM_NORMAL);
            }
        } else {
            for (int x = c->ix0; x < c->ix1; x++) {
                if (x == c->in_x0 && c->in_x1 > x) { /* whole columns: the same coverage all along */
                    blend_span_unpremul(drow + x * 4, c->in_x1 - x, c->r, c->g, c->b, cov_y * c->alpha);
                    x = c->in_x1 - 1;
                    continue;
                }
                float cx0 = (float)x > c->rx0 ? (float)x : c->rx0;
                float cx1 = (float)(x + 1) < c->rx1 ? (float)(x + 1) : c->rx1;
                float cov = (cx1 - cx0) * cov_y;
                if (cov > 1e-6f) blend_unpremul_cov(drow + x * 4, c->r, c->g, c->b, cov * c->alpha, PGB_BM_NORMAL);
            }
        }
    }
}

/* A closed polygon that touches or crosses itself: adding its signed areas would not give its coverage */
static bool poly_meets_itself(const float *x, const float *y, size_t n) {
    if (n < 4) return false;
    /* Always turning the same way, and going right and back left only once: convex */
    int turns = 0, flips = 0;
    float last = 0.0f;
    for (size_t i = 0; i < n; i++) {
        size_t j = (i + 1 == n) ? 0 : i + 1, k = (j + 1 == n) ? 0 : j + 1;
        float dx = x[j] - x[i], cr = dx * (y[k] - y[j]) - (y[j] - y[i]) * (x[k] - x[j]);
        if (cr > 0.0f) turns |= 1; else if (cr < 0.0f) turns |= 2;
        if (dx != 0.0f) { if (dx * last < 0.0f) flips++; last = dx; }
    }
    if (turns != 3 && flips <= 2) return false;
    for (size_t i = 0; i + 2 < n; i++) {
        size_t i2 = i + 1;
        float ax0 = x[i] < x[i2] ? x[i] : x[i2], ax1 = x[i] < x[i2] ? x[i2] : x[i];
        float ay0 = y[i] < y[i2] ? y[i] : y[i2], ay1 = y[i] < y[i2] ? y[i2] : y[i];
        float dx = x[i2] - x[i], dy = y[i2] - y[i];
        for (size_t j = i + 2; j < n; j++) {
            size_t j2 = (j + 1 == n) ? 0 : j + 1;
            if (j2 == i) continue;
            if ((x[j] < ax0 && x[j2] < ax0) || (x[j] > ax1 && x[j2] > ax1) ||
                (y[j] < ay0 && y[j2] < ay0) || (y[j] > ay1 && y[j2] > ay1)) continue;
            float s0 = dx * (y[j] - y[i]) - dy * (x[j] - x[i]), s1 = dx * (y[j2] - y[i]) - dy * (x[j2] - x[i]);
            if ((s0 > 0.0f && s1 > 0.0f) || (s0 < 0.0f && s1 < 0.0f)) continue;
            float ex = x[j2] - x[j], ey = y[j2] - y[j];
            float t0 = ex * (y[i] - y[j]) - ey * (x[i] - x[j]), t1 = ex * (y[i2] - y[j]) - ey * (x[i2] - x[j]);
            if ((t0 > 0.0f && t1 > 0.0f) || (t0 < 0.0f && t1 < 0.0f)) continue;
            return true;
        }
    }
    return false;
}

static bool segs_meet(pgb_pt a, pgb_pt b, pgb_pt c, pgb_pt d) {
    if ((a.x < c.x && a.x < d.x && b.x < c.x && b.x < d.x) || (a.x > c.x && a.x > d.x && b.x > c.x && b.x > d.x) ||
        (a.y < c.y && a.y < d.y && b.y < c.y && b.y < d.y) || (a.y > c.y && a.y > d.y && b.y > c.y && b.y > d.y)) return false;
    float dx = b.x - a.x, dy = b.y - a.y, ex = d.x - c.x, ey = d.y - c.y;
    float s0 = dx * (c.y - a.y) - dy * (c.x - a.x), s1 = dx * (d.y - a.y) - dy * (d.x - a.x);
    if ((s0 > 0.0f && s1 > 0.0f) || (s0 < 0.0f && s1 < 0.0f)) return false;
    float t0 = ex * (a.y - c.y) - ey * (a.x - c.x), t1 = ex * (b.y - c.y) - ey * (b.x - c.x);
    return !((t0 > 0.0f && t1 > 0.0f) || (t0 < 0.0f && t1 < 0.0f));
}

/* Stretch of an outline, from point a to point b, that never turns back in x nor in y: it cannot meet itself, and its
 * ends are its box. The outline runs from `first` to `last`, the same point again */
typedef struct mono_run { const pgb_pt *a, *b, *first, *last; } mono_run;

/* From b on to c, back over the segment that came from a */
static inline bool folds_back(pgb_pt a, pgb_pt b, pgb_pt c) {
    float ax = b.x - a.x, ay = b.y - a.y, bx = c.x - b.x, by = c.y - b.y;
    return ax * by - ay * bx == 0.0f && ax * bx + ay * by < 0.0f;
}

static bool runs_apart(const mono_run *m, const mono_run *q, const pgb_pt *a, const pgb_pt *b,
                       const pgb_pt *c, const pgb_pt *d, int *budget) {
    for (;;) {
        if (--*budget < 0) return false;
#if defined(__SSE2__)
        const __m128 p0 = _mm_loadl_pi(_mm_setzero_ps(), (const __m64 *)(const void *)a), p1 = _mm_loadl_pi(_mm_setzero_ps(), (const __m64 *)(const void *)b);
        const __m128 q0 = _mm_loadl_pi(_mm_setzero_ps(), (const __m64 *)(const void *)c), q1 = _mm_loadl_pi(_mm_setzero_ps(), (const __m64 *)(const void *)d);
        const __m128 past = _mm_or_ps(_mm_cmplt_ps(_mm_max_ps(p0, p1), _mm_min_ps(q0, q1)), _mm_cmplt_ps(_mm_max_ps(q0, q1), _mm_min_ps(p0, p1)));
        if (_mm_movemask_ps(past)) return true;
#elif PGB_ARM64
        const float32x2_t p0 = vld1_f32((const float *)a), p1 = vld1_f32((const float *)b);
        const float32x2_t q0 = vld1_f32((const float *)c), q1 = vld1_f32((const float *)d);
        const uint32x2_t past = vorr_u32(vclt_f32(vmax_f32(p0, p1), vmin_f32(q0, q1)),
                                         vclt_f32(vmax_f32(q0, q1), vmin_f32(p0, p1)));
        if (vget_lane_u64(vreinterpret_u64_u32(past), 0)) return true;
#else
        if (PGB_MAX(a->x, b->x) < PGB_MIN(c->x, d->x) || PGB_MAX(c->x, d->x) < PGB_MIN(a->x, b->x) ||
            PGB_MAX(a->y, b->y) < PGB_MIN(c->y, d->y) || PGB_MAX(c->y, d->y) < PGB_MIN(a->y, b->y)) return true;
#endif
        const ptrdiff_t lm = b - a, lq = d - c;
        if (lm == 1 && lq == 1) {
            /* One after the other: they only meet at their vertex, unless the second goes back over the first */
            const bool mq = b == c || (b == m->last && c == q->first && m->first == q->first);
            const bool qm = d == a || (d == q->last && a == m->first && m->first == q->first);
            if (mq && qm) return false;
            if (mq) return !folds_back(*a, *b, *d);
            if (qm) return !folds_back(*c, *d, *b);
            return !segs_meet(*a, *b, *c, *d);
        }
        if (lm >= lq) {
            const pgb_pt *h = a + lm / 2;
            if (!runs_apart(m, q, a, h, c, d, budget)) return false;
            a = h;
        } else {
            const pgb_pt *h = c + lq / 2;
            if (!runs_apart(m, q, a, b, c, h, budget)) return false;
            c = h;
        }
    }
}

/* Most that is looked at of outlines that touch each other */
enum { NO_AREA = 2, MIXED = 3, KNOTTED = 9 /* MIXED, and it meets itself */, MAX_RUNS = 4096, MAX_OUTLINE_PTS = 65536, MAX_OUTLINE_TESTS = 1 << 20 };

typedef struct outline_work {
    void *mem;
    pgb_pt *buf;
    mono_run *run;
    const pgb_pt **op; /* each outline without repeated points */
    float *x0, *x1, *y0, *y1, *ox0, *ox1, *oy0, *oy1;
    uint32_t *on, *up, *sub_of, *who;
    uint16_t *order, *piece_of;
    bool *turn, *bad, *convex, *own, *whole;
    float *cx0; /* 4 per outline */
    size_t max_runs;
} outline_work;

static bool outline_work_init(outline_work *w, size_t pts, size_t subs) {
    size_t nr = PGB_MIN(pts + subs, (size_t)MAX_RUNS), np = PGB_MIN(pts, (size_t)MAX_OUTLINE_PTS) + subs;
    w->max_runs = nr;
    w->mem = malloc(np * sizeof(pgb_pt) + nr * (sizeof(mono_run) + 8u * sizeof(float) + sizeof(uint32_t) + sizeof(uint16_t) + sizeof(bool)) +
                    subs * (sizeof(pgb_pt *) + 3u * sizeof(uint32_t) + sizeof(uint16_t) + 4u * sizeof(float) + 4u * sizeof(bool)) + 64u);
    if (!w->mem) return false;
    w->run = (mono_run *)w->mem;
    w->op = (const pgb_pt **)(w->run + nr);
    w->buf = (pgb_pt *)(w->op + subs);
    float *f = (float *)(w->buf + np);
    float **dst[8] = { &w->x0, &w->x1, &w->y0, &w->y1, &w->ox0, &w->ox1, &w->oy0, &w->oy1 };
    for (int i = 0; i < 8; i++) *dst[i] = f + (size_t)i * nr;
    w->cx0 = f + 8u * nr;
    w->on = (uint32_t *)(w->cx0 + 4u * subs);
    w->up = w->on + subs;
    w->sub_of = w->up + subs;
    w->who = w->sub_of + subs;
    w->order = (uint16_t *)(w->who + nr);
    w->piece_of = w->order + nr;
    w->turn = (bool *)(w->piece_of + subs);
    w->bad = w->turn + nr;
    w->convex = w->bad + subs;
    w->own = w->convex + subs;
    w->whole = w->own + subs;
    return true;
}

enum { CONVEX_PTS = 32 };

/* An outline of few points that always turns to the same side, once around; q[n] is q[0] */
static bool is_convex(const pgb_pt *q, uint32_t n) {
    if (n > CONVEX_PTS) return false;
    int turn = 0, flips = 0, up = 0;
    for (uint32_t i = 0; i < n; i++) {
        const pgb_pt a = q[i], b = q[i + 1u], c = q[i + 2u <= n ? i + 2u : 1u];
        const float t = (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x);
        const int d = (t > 0.0f) - (t < 0.0f), v = (b.y > a.y) - (b.y < a.y);
        if (d == 0 && (b.x - a.x) * (c.x - b.x) + (b.y - a.y) * (c.y - b.y) < 0.0f) return false;
        if (d * turn < 0) return false;
        if (d) turn = d;
        if (v && up && v != up) flips++;
        if (v) up = v;
    }
    return turn != 0 && flips <= 2;
}

/* 1 or -1, the side it turns to, if all of an outline is seen from the mean of its points and goes around it once, always
 * the same way: then it cannot meet itself. 0 if not, or not known. q[n] is q[0] */
static int star_turn(const pgb_pt *q, uint32_t n) {
    double cx = 0.0, cy = 0.0;
    for (uint32_t i = 0; i < n; i++) { cx += q[i].x; cy += q[i].y; }
    cx /= n;
    cy /= n;
    /* The first few settle most of those that are not. Counted as wide as the coordinates, for SIMD */
    int64_t left = 0, right = 0, flips = 0;
    for (uint32_t i = 0; i < n;) {
        const uint32_t to = PGB_MIN(n, i + 64u);
        for (; i < to; i++) {
            const double ax = q[i].x - cx, ay = q[i].y - cy, bx = q[i + 1u].x - cx, by = q[i + 1u].y - cy;
            const double t = ax * by - bx * ay;
            left += t > 0.0;
            right += t < 0.0;
            flips += (ay < 0.0) != (by < 0.0);
        }
        if ((left && right) || left + right != (int64_t)to || flips > 2) return 0;
    }
    return flips != 2 ? 0 : left ? 1 : -1;
}

/* Whether two convex outlines have at most their border in common: a side of one has all the other beyond it */
static bool convex_apart(const pgb_pt *p, uint32_t np, const pgb_pt *q, uint32_t nq) {
    for (int swap = 0; swap < 2; swap++) {
        const pgb_pt *a = swap ? q : p, *b = swap ? p : q;
        const uint32_t na = swap ? nq : np, nb = swap ? np : nq;
        double area = 0.0;
        for (uint32_t i = 1; i + 1u < na; i++) {
            area += ((double)a[i].x - a[0].x) * ((double)a[i + 1u].y - a[0].y) - ((double)a[i].y - a[0].y) * ((double)a[i + 1u].x - a[0].x);
        }
        for (uint32_t i = 0; i < na; i++) {
            const double nx = (double)a[i + 1u].y - a[i].y, ny = (double)a[i].x - a[i + 1u].x; /* outwards, if anticlockwise */
            const double sg = area > 0.0 ? 1.0 : -1.0;
            /* As much as the last digits of the coordinates */
            const double tol = 4e-7 * (fabs(nx) + fabs(ny)) * (fabs((double)a[i].x) + fabs((double)a[i].y));
            uint32_t k = 0;
            while (k < nb && sg * (nx * ((double)b[k].x - a[i].x) + ny * ((double)b[k].y - a[i].y)) >= -tol) k++;
            if (k == nb) return true;
        }
    }
    return false;
}

/* Boxes gathered while looking at a path; `all`: too many, or not known */
typedef struct overlap_list { overlap_box *v; size_t n, cap; bool all; } overlap_list;

static void overlap_add(overlap_list *l, overlap_box b) {
    enum { MOST = 1024 };
    if (!l || l->all) return;
    if (l->n == l->cap) {
        size_t cap = l->cap ? l->cap * 2u : 16u;
        overlap_box *v = cap <= MOST ? (overlap_box *)realloc(l->v, cap * sizeof(overlap_box)) : NULL;
        if (!v) { l->all = true; return; }
        l->v = v;
        l->cap = cap;
    }
    l->v[l->n++] = b;
}

static uint32_t find_root(uint32_t *up, uint32_t i) {
    while (up[i] != i) { up[i] = up[up[i]]; i = up[i]; }
    return i;
}
static void join_roots(uint32_t *up, uint32_t i, uint32_t j) {
    uint32_t a = find_root(up, i), b = find_root(up, j);
    if (a != b) up[PGB_MAX(a, b)] = PGB_MIN(a, b);
}

static inline int place_among(float p, float base, float k, int places) {
    const float at = (p - base) * k;
    return at > 0.0f ? (at < (float)places ? (int)at : places - 1) : 0;
}

/* For each outline of subs[0..n_subs), into signs[]: 1 or -1, the winding inside, if neither it nor any it touches,
 * holds or is held by meets itself or another, and each turns against the one around it. If not, or if there is too
 * much to look at, MIXED times that; `over` gets where the winding may be another then: if two outlines meet, only
 * where the boxes of both are */
static void outlines_sign(const pgb_path *p, const uint32_t *subs, size_t n_subs, const outline_work *work, int8_t *signs,
                          overlap_list *over) {
    pgb_pt *buf = work->buf;
    mono_run *run = work->run;
    const pgb_pt **op = work->op;
    uint32_t *on = work->on;
    uint16_t *order = work->order;
    bool *turn = work->turn;
    float *x0 = work->x0, *x1 = work->x1, *y0 = work->y0, *y1 = work->y1;
    float *ox0 = work->ox0, *ox1 = work->ox1, *oy0 = work->oy0, *oy1 = work->oy1;
    uint32_t *up = work->up, *who = work->who, *sub_of = work->sub_of;
    uint16_t *piece_of = work->piece_of;
    bool *bad = work->bad, *convex = work->convex, *own = work->own; /* own: meets itself */
    bool *whole = work->whole; /* it is known not to */
    size_t pts_len = 0;
    memset(signs, MIXED, n_subs);
    for (size_t i = 0; i < n_subs; i++) pts_len += p->subs[subs[i]].count;
    if (pts_len > MAX_OUTLINE_PTS || (n_subs > 1 && pts_len * n_subs > MAX_OUTLINE_TESTS)) { if (over) over->all = true; return; }
    size_t nr = 0, ns = 0;
    for (size_t s = 0; s < n_subs; s++) {
        const pgb_subpath *sp = &p->subs[subs[s]];
        pgb_pt *q = buf;
        uint32_t cnt = 0;
        for (uint32_t i = 0; i < sp->count; i++) {
            pgb_pt u = p->pts[sp->start + i];
            if (!isfinite(u.x) || !isfinite(u.y)) { if (over) over->all = true; return; }
            if (cnt == 0 || u.x != q[cnt - 1].x || u.y != q[cnt - 1].y) q[cnt++] = u;
        }
        while (cnt > 1 && q[cnt - 1].x == q[0].x && q[cnt - 1].y == q[0].y) cnt--;
        if (cnt < 3) continue; /* no area */
        q[cnt] = q[0];
        buf += cnt + 1u;
        const bool cert = (sp->piece != 0 && sp->sign != 0);
        const int star = cert ? 1 : star_turn(q, cnt);
        if (star && n_subs == 1) { signs[0] = cert ? sp->sign : (int8_t)star; return; }
        whole[ns] = star != 0;
        piece_of[ns] = cert ? sp->piece : 0u;
        op[ns] = q; on[ns] = cnt; up[ns] = (uint32_t)ns; bad[ns] = false; own[ns] = false; convex[ns] = is_convex(q, cnt); sub_of[ns++] = (uint32_t)s;
        int sx = 0, sy = 0;
        uint32_t a = 0;
        for (uint32_t i = 0; i < cnt; i++) {
            pgb_pt u = q[i], v = q[i + 1];
            int dx = (v.x > u.x) - (v.x < u.x), dy = (v.y > u.y) - (v.y < u.y);
            if (dx * sx < 0 || dy * sy < 0) {
                if (nr == work->max_runs) { if (over) over->all = true; return; }
                who[nr] = (uint32_t)(ns - 1u);
                run[nr++] = (mono_run){ q + a, q + i, q, q + cnt };
                a = i; sx = dx; sy = dy;
            } else {
                if (dx) sx = dx;
                if (dy) sy = dy;
            }
        }
        if (nr == work->max_runs) { if (over) over->all = true; return; }
        who[nr] = (uint32_t)(ns - 1u);
        run[nr++] = (mono_run){ q + a, q + cnt, q, q + cnt };
    }
    for (size_t i = 0; i < nr; i++) {
        const pgb_pt a = *run[i].a, b = *run[i].b;
        x0[i] = PGB_MIN(a.x, b.x); x1[i] = PGB_MAX(a.x, b.x);
        y0[i] = PGB_MIN(a.y, b.y); y1[i] = PGB_MAX(a.y, b.y);
    }
    float *cx0 = work->cx0, *cx1 = cx0 + ns, *cy0 = cx1 + ns, *cy1 = cy0 + ns; /* box of each outline */
    for (size_t c = 0; c < ns; c++) { cx0[c] = cy0[c] = 1e30f; cx1[c] = cy1[c] = -1e30f; }
    for (size_t i = 0; i < nr; i++) {
        const uint32_t c = who[i];
        cx0[c] = PGB_MIN(cx0[c], x0[i]); cx1[c] = PGB_MAX(cx1[c], x1[i]);
        cy0[c] = PGB_MIN(cy0[c], y0[i]); cy1[c] = PGB_MAX(cy1[c], y1[i]);
    }
#define COMMON_BOX(i, j) (overlap_box){ PGB_MAX(cx0[i], cx0[j]), PGB_MIN(cx1[i], cx1[j]), PGB_MAX(cy0[i], cy0[j]), PGB_MIN(cy1[i], cy1[j]) }
    /* One after the other: a turn in one axis alone leaves only their vertex in common, unless they fold back there */
    for (size_t i = 0; i + 1 < nr; i++) {
        const mono_run *m = &run[i], *q = &run[i + 1];
        turn[i] = m->first == q->first && (x1[i + 1] == x0[i] || x0[i + 1] == x1[i] || y1[i + 1] == y0[i] || y0[i + 1] == y1[i]);
        if (turn[i] && folds_back(m->b[-1], *m->b, q->a[1]) && !own[who[i]]) {
            own[who[i]] = bad[who[i]] = true;
            overlap_add(over, COMMON_BOX(who[i], who[i]));
        }
    }
    /* In order along the axis that tells them apart best, so that only those at the same place are looked at */
    enum { PLACES = 256 };
    float lx = 1e30f, hx = -1e30f, ly = 1e30f, hy = -1e30f, wx = 0.0f, wy = 0.0f;
    for (size_t i = 0; i < nr; i++) {
        lx = PGB_MIN(lx, x0[i]); hx = PGB_MAX(hx, x1[i]); wx += x1[i] - x0[i];
        ly = PGB_MIN(ly, y0[i]); hy = PGB_MAX(hy, y1[i]); wy += y1[i] - y0[i];
    }
    const bool by_x = wx * (hy - ly) < wy * (hx - lx);
    const float *p0 = by_x ? x0 : y0, *p1 = by_x ? x1 : y1;
    const float base = by_x ? lx : ly, len = by_x ? hx - lx : hy - ly, k = len > 0.0f ? (float)(PLACES - 1) / len : 0.0f;
    /* Coordinates past what a float holds, or a box of no size to speak of, have no place of their own */
#define PLACE_OF(p) place_among((p), base, k, PLACES)
    uint16_t at[PLACES + 1] = {0}, end[PLACES];
    for (size_t i = 0; i < nr; i++) at[PLACE_OF(p0[i]) + 1]++;
    for (int l = 0; l < PLACES; l++) { at[l + 1] = (uint16_t)(at[l + 1] + at[l]); end[l] = at[l + 1]; }
    for (size_t i = 0; i < nr; i++) order[at[PLACE_OF(p0[i])]++] = (uint16_t)i;
    for (size_t o = 0; o < nr; o++) {
        const size_t i = order[o];
        ox0[o] = x0[i]; ox1[o] = x1[i]; oy0[o] = y0[i]; oy1[o] = y1[i];
    }
    enum { KNOWN = 1024 };
    uint32_t known[KNOWN][2]; /* pairs already looked at; {0, 0} is none */
    memset(known, 0, sizeof(known));
    int budget = 4096 + 16 * (int)pts_len;
    for (size_t o = 0; o < nr; o++) {
        const size_t i = order[o], last = end[PLACE_OF(p1[i])];
        const float bx0 = x0[i], bx1 = x1[i], by0 = y0[i], by1 = y1[i];
        for (size_t u = o + 1; u < last; u += 32) {
            const size_t n = PGB_MIN(last - u, (size_t)32);
            int32_t hit[32], any = 0;
            for (size_t v = 0; v < n; v++) {
                hit[v] = (ox0[u + v] <= bx1) & (ox1[u + v] >= bx0) & (oy0[u + v] <= by1) & (oy1[u + v] >= by0);
                any |= hit[v];
            }
            if (!any) continue;
            for (size_t v = 0; v < n; v++) {
                if (!hit[v]) continue;
                const size_t j = order[u + v];
                if ((j == i + 1 && turn[i]) || (i == j + 1 && turn[j])) continue;
                const uint32_t ci = who[i], cj = who[j];
                uint32_t *pair = NULL;
                if (ci == cj) {
                    if (own[ci] || whole[ci]) continue;
                } else {
                    if (piece_of[ci] != 0u && piece_of[ci] == piece_of[cj]) continue;
                    const uint32_t lo = PGB_MIN(ci, cj), hi = PGB_MAX(ci, cj);
                    pair = known[((lo * 2654435761u) ^ hi) & (KNOWN - 1u)];
                    if (pair[0] == lo && pair[1] == hi) continue;
                }
                /* Two convex ones are told apart as a whole: a side that lies along another is no crossing to go by */
                const bool both_convex = pair && convex[ci] && convex[cj];
                if (!both_convex && runs_apart(&run[i], &run[j], run[i].a, run[i].b, run[j].a, run[j].b, &budget)) continue;
                if (budget < 0) { if (over) over->all = true; return; }
                if (pair) {
                    pair[0] = PGB_MIN(ci, cj); pair[1] = PGB_MAX(ci, cj);
                    if (both_convex && convex_apart(op[ci], on[ci], op[cj], on[cj])) continue;
                } else {
                    own[ci] = true;
                }
                bad[ci] = bad[cj] = true;
                overlap_add(over, COMMON_BOX(ci, cj));
                join_roots(up, ci, cj);
            }
        }
    }
    for (size_t si = 0; si < ns; si++) {
        const pgb_pt c = op[si][0];
        double a2 = 0.0;
        int w = 0, held = 0;
        for (size_t sj = 0; sj < ns; sj++) {
            if (sj != si) {
                if (!(c.x >= cx0[sj] && c.x <= cx1[sj] && c.y >= cy0[sj] && c.y <= cy1[sj])) continue;
                if (convex[si] && convex[sj] && convex_apart(op[si], on[si], op[sj], on[sj])) continue;
            }
            const pgb_pt *q = op[sj];
            int wj = 0;
            for (uint32_t i = 0; i < on[sj]; i++) {
                const pgb_pt a = q[i], b = q[i + 1u];
                if (sj == si) {
                    a2 += ((double)a.x - c.x) * ((double)b.y - c.y) - ((double)b.x - c.x) * ((double)a.y - c.y);
                } else if ((a.y <= c.y) != (b.y <= c.y)) {
                    double x = a.x + ((double)c.y - a.y) * ((double)b.x - a.x) / ((double)b.y - a.y);
                    if (x > c.x) wj += b.y > a.y ? 1 : -1;
                }
            }
            if (wj != 0) join_roots(up, (uint32_t)si, (uint32_t)sj);
            w += wj;
            held += wj < 0 ? -wj : wj;
        }
        int d = a2 > 0.0 ? 1 : -1;
        /* One that meets another is partly out of it, and has its own sign there */
        const bool out = w == 0 || bad[si];
        /* and what is around this point may not be around the rest: two that make up for each other here hide it */
        if ((w != 0 && (w * w != 1 || d != -w)) || (bad[si] && held > 1)) {
            bad[si] = true;
            overlap_add(over, COMMON_BOX(si, si));
        }
        signs[sub_of[si]] = (int8_t)(out ? d : w > 0 ? 1 : -1);
    }
    for (size_t c = 0; c < ns; c++) if (bad[c]) bad[find_root(up, (uint32_t)c)] = true;
    for (size_t c = 0; c < ns; c++) if (bad[find_root(up, (uint32_t)c)]) signs[sub_of[c]] = (int8_t)(signs[sub_of[c]] * (own[c] ? KNOTTED : MIXED));
#undef COMMON_BOX
    /* Without area: whatever it is added with */
    for (size_t i = 0, c = 0; i < n_subs; i++) {
        if (c < ns && sub_of[c] == i) c++;
        else signs[i] = NO_AREA;
    }
}

/* 1 or -1, the winding inside, if adding signed areas gives the coverage of the whole path; 0 if not, or not known */
int pgb_path_simple_sign(const pgb_path *p) {
    enum { MOST = 64 };
    uint32_t subs[MOST];
    outline_work work;
    if (p->has_deferred_cubics || p->subs_len == 0 || p->subs_len > MOST) return 0;
    for (size_t i = 0; i < p->subs_len; i++) subs[i] = (uint32_t)i;
    if (!outline_work_init(&work, p->pts_len, p->subs_len)) return 0;
    int8_t signs[MOST];
    outlines_sign(p, subs, p->subs_len, &work, signs, NULL);
    free(work.mem);
    int sign = 0;
    for (size_t i = 0; i < p->subs_len; i++) {
        if (signs[i] == NO_AREA) continue;
        if (signs[i] * signs[i] != 1 || (sign != 0 && signs[i] != sign)) return 0;
        sign = signs[i];
    }
    return sign;
}

typedef struct sub_box { float x0, x1, y0, y1; uint32_t sub; } sub_box;

/* Returns whether all are numbers, and none infinite */
static bool points_box(const pgb_pt *p, size_t n, sub_box *box) {
    pgb_f4 lo = f4_all(1e30f), hi = f4_all(-1e30f), off = f4_all(0.0f);
    for (size_t i = 0; i < n; i += 2) {
        const pgb_pt last[2] = { p[i], p[i] };
        const pgb_f4 v = f4_load(i + 1 < n ? &p[i].x : &last[0].x);
        lo = f4_min(lo, v);
        hi = f4_max(hi, v);
        off = f4_add(off, f4_sub(v, v));
    }
    float l[4], h[4];
    f4_store(l, lo);
    f4_store(h, hi);
    box->x0 = PGB_MIN(l[0], l[2]); box->x1 = PGB_MAX(h[0], h[2]);
    box->y0 = PGB_MIN(l[1], l[3]); box->y1 = PGB_MAX(h[1], h[3]);
    return i4_bits(f4_le(off, f4_all(0.0f))) == 15u;
}

static inline bool sub_box_lt(const sub_box *p, const sub_box *q) {
    return p->x0 != q->x0 ? (p->x0 < q->x0) : (p->sub < q->sub);
}

static void sort_sub_boxes(sub_box *a, size_t n) {
    if (n <= 1) return;
    size_t stk_lo[64], stk_hi[64];
    int sp = 0;
    size_t lo = 0, hi = n;
    for (;;) {
        while (hi - lo > 24) {
            size_t mid = lo + ((hi - lo) >> 1);
            if (sub_box_lt(&a[mid], &a[lo])) { sub_box t = a[mid]; a[mid] = a[lo]; a[lo] = t; }
            if (sub_box_lt(&a[hi - 1], &a[lo])) { sub_box t = a[hi - 1]; a[hi - 1] = a[lo]; a[lo] = t; }
            if (sub_box_lt(&a[hi - 1], &a[mid])) { sub_box t = a[hi - 1]; a[hi - 1] = a[mid]; a[mid] = t; }
            sub_box piv = a[mid];
            size_t i = lo, j = hi;
            for (;;) {
                do { i++; } while (sub_box_lt(&a[i], &piv));
                do { j--; } while (sub_box_lt(&piv, &a[j]));
                if (i >= j) break;
                sub_box t = a[i]; a[i] = a[j]; a[j] = t;
            }
            size_t split = j + 1;
            if (split - lo < hi - split) {
                if (sp < 64) { stk_lo[sp] = split; stk_hi[sp++] = hi; }
                hi = split;
            } else {
                if (sp < 64) { stk_lo[sp] = lo; stk_hi[sp++] = split; }
                lo = split;
            }
        }
        for (size_t i = lo + 1; i < hi; i++) {
            if (!sub_box_lt(&a[i], &a[i - 1])) continue;
            sub_box v = a[i];
            size_t j = i;
            do { a[j] = a[j - 1]; j--; } while (j > lo && sub_box_lt(&v, &a[j - 1]));
            a[j] = v;
        }
        if (sp == 0) break;
        lo = stk_lo[--sp];
        hi = stk_hi[sp];
    }
}
#define SUB_MAY_OVERLAP 0x80000000u

/* The convex outlines of a path without repeated points, each one copied when it is first asked for */
typedef struct convex_set { const pgb_path *p; pgb_pt *q; uint32_t *n; } convex_set; /* n: points, 1 if it is not convex, 0 if not looked at */

/* Whether two outlines whose boxes touch are convex and yet apart. Those of a tilted grid all have boxes that touch */
static bool subs_apart(convex_set *c, uint32_t i, uint32_t j) {
    const uint32_t id[2] = { i, j };
    if (!c->q) {
        const size_t n = c->p->subs_len;
        c->q = (pgb_pt *)malloc((c->p->pts_len + n) * sizeof(pgb_pt) + n * sizeof(uint32_t));
        if (!c->q) return false;
        c->n = (uint32_t *)(c->q + c->p->pts_len + n);
        memset(c->n, 0, n * sizeof(uint32_t));
    }
    for (int k = 0; k < 2; k++) {
        const pgb_subpath *sp = &c->p->subs[id[k]];
        uint32_t *n = &c->n[id[k]];
        if (*n == 0) {
            pgb_pt *q = c->q + sp->start + id[k];
            uint32_t cnt = 0;
            if (sp->count <= 2 * CONVEX_PTS) {
                for (uint32_t t = 0; t < sp->count; t++) {
                    const pgb_pt u = c->p->pts[sp->start + t];
                    if (cnt == 0 || u.x != q[cnt - 1u].x || u.y != q[cnt - 1u].y) q[cnt++] = u;
                }
                while (cnt > 1 && q[cnt - 1u].x == q[0].x && q[cnt - 1u].y == q[0].y) cnt--;
                q[cnt] = q[0];
            }
            *n = cnt >= 3 && is_convex(q, cnt) ? cnt : 1u;
        }
        if (*n == 1u) return false;
    }
    return convex_apart(c->q + c->p->subs[i].start + i, c->n[i], c->q + c->p->subs[j].start + j, c->n[j]);
}

/* Groups of outlines to look at, in pieces that go one to each core */
typedef struct groups_look {
    const pgb_path *p;
    const uint32_t *list, *end; /* group g ends at end[g] in `list` */
    int8_t *signs;
    size_t most_pts, most_subs;
    struct { size_t from, to; overlap_list over; bool failed; } piece[32];
} groups_look;

static void groups_look_task(int idx, int wid, void *v) {
    (void)wid;
    groups_look *c = (groups_look *)v;
    const size_t from_g = c->piece[idx].from, to_g = c->piece[idx].to;
    outline_work work;
    memset(&work, 0, sizeof(work));
    bool work_ready = false;
    for (size_t g = from_g, from = g ? c->end[g - 1u] : 0u; g < to_g; from = c->end[g++]) {
        const size_t cnt = c->end[g] - from;
        if (cnt == 0) continue;
        const pgb_subpath *s0 = &c->p->subs[c->list[from]];
        if (s0->piece != 0 && s0->sign != 0) {
            bool same = true;
            for (size_t k = 1; k < cnt; k++) {
                const pgb_subpath *sk = &c->p->subs[c->list[from + k]];
                if (sk->piece != s0->piece || sk->sign != s0->sign) { same = false; break; }
            }
            if (same) {
                for (size_t k = 0; k < cnt; k++) c->signs[from + k] = s0->sign;
                continue;
            }
        }
        if (!work_ready) {
            if (!outline_work_init(&work, c->most_pts, c->most_subs)) { c->piece[idx].failed = true; return; }
            work_ready = true;
        }
        outlines_sign(c->p, c->list + from, cnt, &work, c->signs + from, &c->piece[idx].over);
    }
    if (work_ready) free(work.mem);
}

/* Tells apart the outlines that may overlap: those are marked in `mark`, one value each, with SUB_MAY_OVERLAP. For the
 * others adding signed areas is right, all with the sign of *sign, and for those marked too, out of the boxes in
 * `over`. False if it was not looked at.
 * *piles: whether no point has a winding against *sign. So it is if no outline meets itself, and those that turn the other
 * way are, all along, where the others go around once, and meet none: inside of one there is no other without its own around */
static bool path_find_overlaps(const pgb_path *p, uint32_t *mark, int32_t *sign, overlap_list *over, bool *piles, int nthreads) {
    const size_t n = p->subs_len;
    if (n > 1000000u || p->pts_len >= SUB_MAY_OVERLAP) return false;
    enum { SUB_STK = 64 };
    uint64_t box_stk[(SUB_STK * (sizeof(sub_box) + 3u * sizeof(uint32_t) + 1u) + sizeof(uint32_t) + 7u) / 8u];
    const size_t box_bytes = n * (sizeof(sub_box) + 3u * sizeof(uint32_t) + 1u) + sizeof(uint32_t);
    sub_box *box = (n <= SUB_STK) ? (sub_box *)box_stk : (sub_box *)malloc(box_bytes);
    if (!box) return false;
    uint32_t *up = (uint32_t *)(box + n), *start = up + n, *list = start + n + 1u;
    int8_t *signs = (int8_t *)(list + n); /* by place in `list` */
    for (size_t i = 0; i < n; i++) {
        const pgb_subpath *sp = &p->subs[i];
        const pgb_pt *q = p->pts + sp->start;
        box[i].sub = (uint32_t)i;
        if (!points_box(q, sp->count, &box[i])) { if (box != (sub_box *)box_stk) free(box); return false; }
        up[i] = (uint32_t)i;
    }
    if (n > 1) sort_sub_boxes(box, n);

    /* Those whose boxes touch go together. `up` is by place in `box` */
    size_t budget = 64u * n;
    convex_set cvx = { p, NULL, NULL };
    for (size_t i = 0; i < n; i++) {
        const uint16_t pi = p->subs[box[i].sub].sign != 0 ? p->subs[box[i].sub].piece : 0u;
        for (size_t j = i + 1; j < n && box[j].x0 <= box[i].x1; j++) {
            if (budget-- == 0) { free(cvx.q); if (box != (sub_box *)box_stk) free(box); return false; }
            if (box[j].y0 > box[i].y1 || box[j].y1 < box[i].y0) continue;
            if (find_root(up, (uint32_t)i) == find_root(up, (uint32_t)j)) continue;
            const uint16_t pj = p->subs[box[j].sub].sign != 0 ? p->subs[box[j].sub].piece : 0u;
            if ((pi == 0u || pi != pj) && subs_apart(&cvx, box[i].sub, box[j].sub)) continue;
            join_roots(up, (uint32_t)i, (uint32_t)j);
        }
    }
    free(cvx.q);
    memset(start, 0, (n + 1u) * sizeof(uint32_t));
    size_t most_pts = 0, most_subs = 0;
    for (size_t i = 0; i < n; i++) start[find_root(up, (uint32_t)i) + 1u]++;
    for (size_t i = 0; i < n; i++) { most_subs = PGB_MAX(most_subs, (size_t)start[i + 1u]); start[i + 1u] += start[i]; }
    for (size_t i = 0; i < n; i++) list[start[find_root(up, (uint32_t)i)]++] = box[i].sub;
    size_t over_pts = 0;
    for (size_t i = 0, from = 0; i < n; from = start[i++]) {
        size_t pts = 0;
        for (size_t k = from; k < start[i]; k++) pts += p->subs[list[k]].count;
        most_pts = PGB_MAX(most_pts, pts);
        if (start[i] - from > 1u) over_pts += pts;
    }

    groups_look look = { p, list, start, signs, most_pts, most_subs, {{0}} };
    const uint64_t look_work = (uint64_t)(p->pts_len - over_pts) * 3u + (uint64_t)over_pts * 15u;
    const int pieces = pgb_parallel_worth(look_work, nthreads)
                     ? PGB_MIN(PGB_MIN(nthreads * 2, 32), (int)(p->pts_len / 2048u))
                     : 1;
    for (int k = 0; k < pieces; k++) {
        look.piece[k].from = n * (size_t)k / (size_t)pieces;
        look.piece[k].to = n * ((size_t)k + 1u) / (size_t)pieces;
    }
    pgb_parallel_for_work(pieces, nthreads, look_work, groups_look_task, &look);
    bool failed = false;
    for (int k = 0; k < pieces; k++) {
        failed |= look.piece[k].failed;
        over->all |= look.piece[k].over.all;
        for (size_t i = 0; i < look.piece[k].over.n; i++) overlap_add(over, look.piece[k].over.v[i]);
        free(look.piece[k].over.v);
    }
    if (failed) { if (box != (sub_box *)box_stk) free(box); return false; }
    int first = 0;
    for (int pass = 0; pass < 2 && first == 0; pass++) {
        for (size_t k = 0; k < n && first == 0; k++) {
            if (signs[k] != NO_AREA && (pass || signs[k] * signs[k] == 1)) first = signs[k] > 0 ? 1 : -1;
        }
    }
    *piles = !over->all;
    for (size_t k = 0; k < n; k++) {
        if (signs[k] == NO_AREA || signs[k] == first) continue;
        mark[list[k]] |= SUB_MAY_OVERLAP;
        *piles = *piles && signs[k] == first * MIXED;
        if (signs[k] * first > 0) continue;
        const pgb_subpath *sp = &p->subs[list[k]]; /* the other way round: all of it */
        overlap_box v = { 1e30f, -1e30f, 1e30f, -1e30f };
        for (uint32_t i = 0; i < sp->count; i++) {
            const pgb_pt u = p->pts[sp->start + i];
            v.x0 = PGB_MIN(v.x0, u.x); v.x1 = PGB_MAX(v.x1, u.x);
            v.y0 = PGB_MIN(v.y0, u.y); v.y1 = PGB_MAX(v.y1, u.y);
        }
        overlap_add(over, v);
    }
    if (box != (sub_box *)box_stk) free(box);
    *sign = first;
    return true;
}

/* Joins edges that follow one another on the same side of an outline and are all but straight, within 0.005 pixels:
 * every vertex less is one cut less in its row. Returns how many are left */
static size_t edges_straighten(rast_edge *edges, size_t n) {
    enum { MOST = 24 };
    float vx[MOST], vy[MOST]; /* vertices between the ends of the edge being made */
    size_t out = 0, nv = 0;
    for (size_t i = 0; i < n; i++) {
        const rast_edge e = edges[i];
        rast_edge *q = out ? &edges[out - 1] : NULL;
        const bool down = q && q->dir == e.dir && q->y1 == e.y0 && q->x1 == e.x0;
        const bool up = q && q->dir == e.dir && q->y0 == e.y1 && q->x0 == e.x1;
        if ((down || up) && nv < MOST) {
            rast_edge j = down ? (rast_edge){ q->x0, q->y0, e.x1, e.y1, e.dir } : (rast_edge){ e.x0, e.y0, q->x1, q->y1, e.dir };
            vx[nv] = down ? e.x0 : e.x1;
            vy[nv] = down ? e.y0 : e.y1;
            const float dx = j.x1 - j.x0, dy = j.y1 - j.y0, tol = 0.005f * (PGB_MAX(fabsf(dx), dy));
            size_t k = 0;
            while (k <= nv && fabsf((vx[k] - j.x0) * dy - (vy[k] - j.y0) * dx) <= tol) k++;
            if (k > nv) { *q = j; nv++; continue; }
        }
        nv = 0;
        edges[out++] = e;
    }
    return out;
}

/* Puts first the edges of the outlines marked. ends: where those of each one end, with the mark; returns how many */
static size_t edges_split(rast_edge *edges, size_t ne, size_t subs, const uint32_t *ends) {
    size_t nd = 0;
    for (size_t i = 0, from = 0; i < subs; i++) {
        size_t to = ends[i] & ~SUB_MAY_OVERLAP;
        if (ends[i] & SUB_MAY_OVERLAP) nd += to - from;
        from = to;
    }
    if (nd == 0 || nd == ne) return nd;
    rast_edge *rest = (rast_edge *)malloc((ne - nd) * sizeof(rast_edge));
    if (!rest) return ne;
    size_t a = 0, b = 0;
    for (size_t i = 0, from = 0; i < subs; i++) {
        size_t to = ends[i] & ~SUB_MAY_OVERLAP;
        for (size_t k = from; k < to; k++) {
            if (ends[i] & SUB_MAY_OVERLAP) edges[a++] = edges[k];
            else                           rest[b++] = edges[k];
        }
        from = to;
    }
    memcpy(edges + nd, rest, b * sizeof(rast_edge));
    free(rest);
    return nd;
}

/* Whether the outlines from `mid` on stay clear of those before it. (ux, uy): the way they go one after the other;
 * *hi: how far along it the earlier ones reach, and *hi_prev all but the last piece, which starts at `prev` */
bool pgb_path_piece_apart(const pgb_path *p, size_t prev, size_t mid, float ux, float uy, float *hi_prev, float *hi) {
    if (p->has_deferred_cubics) return false;
    if (mid >= p->subs_len) return true;
    float lo = 1e30f, top = -1e30f;
    for (size_t si = mid; si < p->subs_len; si++) {
        const pgb_subpath *sp = &p->subs[si];
        for (uint32_t i = 0; i < sp->count; i++) {
            float v = p->pts[sp->start + i].x * ux + p->pts[sp->start + i].y * uy;
            if (v < lo) lo = v;
            if (v > top) top = v;
        }
    }
    const float reach = *hi, before = *hi_prev;
    *hi_prev = reach;
    *hi = top > reach ? top : reach;
    if (lo > reach) return true;
    if (lo <= before || top <= reach) return false;

    /* Only the last piece reaches past `lo`: no segment there may meet, and no outline may fall whole inside */
    enum { CAP = 48 };
    pgb_pt sa[CAP][2], sb[CAP][2];
    size_t na = 0, nb = 0;
    for (int part = 0; part < 2; part++) {
        for (size_t si = part ? mid : prev; si < (part ? p->subs_len : mid); si++) {
            const pgb_subpath *sp = &p->subs[si];
            uint32_t in = 0;
            for (uint32_t i = 0; i < sp->count; i++) {
                pgb_pt a = p->pts[sp->start + i], b = p->pts[sp->start + (i + 1 == sp->count ? 0 : i + 1)];
                float va = a.x * ux + a.y * uy, vb = b.x * ux + b.y * uy;
                bool ia = part ? va <= reach : va >= lo, ib = part ? vb <= reach : vb >= lo;
                in += ia;
                if (!ia && !ib) continue;
                if ((part ? nb : na) == CAP) return false;
                if (part) { sb[nb][0] = a; sb[nb++][1] = b; }
                else      { sa[na][0] = a; sa[na++][1] = b; }
            }
            if (in == sp->count) return false;
        }
    }
    for (size_t i = 0; i < na; i++)
        for (size_t j = 0; j < nb; j++) if (segs_meet(sa[i][0], sa[i][1], sb[j][0], sb[j][1])) return false;
    return true;
}

/* A scanline tells little about an edge that runs along it. So where many do, half of the scanlines go down the page
 * instead of across, and each pixel believes more those that cross its outline squarely */
typedef struct two_ways {
    const band_scan_ctx *c;
    const line_pair *across, *down; /* `down` by columns: H by W; without `across`, it alone */
} two_ways;

static void two_ways_row(int idx, int wid, void *v) {
    (void)wid;
    enum { NEAR = 2 }; /* two scanlines are few to know how far off they are: what is around counts too */
    const two_ways *t = (const two_ways *)v;
    const band_scan_ctx *c = t->c;
    const int y = c->y_min + idx, W = c->W, H = c->H, x0 = c->x_min, bw = c->x_max - x0;
    const int r0 = PGB_MAX(y - NEAR, 0), r1 = PGB_MIN(y + NEAR, H - 1);
    typedef struct view { float off, seen; } view;
    typedef struct column { view a, d; } column; /* added up over the rows around */
    column *const col = (column *)calloc((size_t)bw + 2 * NEAR, sizeof(*col));
    uint32_t *const cov = (uint32_t *)malloc((size_t)bw * sizeof(*cov));
    if (!cov || !col) goto done;
    if (!t->across) {
        for (int i = 0; i < bw; i++) cov[i] = (uint32_t)(t->down[(size_t)(x0 + i) * (size_t)H + (size_t)y].cover * 65536.0f + 0.5f);
        emit_cover_row(c, y, cov, 65536u);
        goto done;
    }
    for (int i = 0; i < bw + 2 * NEAR; i++) {
        const int x = x0 + i - NEAR;
        if (x < 0 || x >= W) continue;
        const line_pair *const down = t->down + (size_t)x * (size_t)H;
        for (int k = r0; k <= r1; k++) {
            const line_pair *const a = &t->across[(size_t)k * (size_t)W + (size_t)x], *const d = &down[k];
            col[i].a.off += a->apart * a->apart; col[i].a.seen += a->seen;
            col[i].d.off += d->apart * d->apart; col[i].d.seen += d->seen;
        }
    }
    for (int i = 0; i < bw; i++) {
        const size_t x = (size_t)(x0 + i);
        column n = { { 1e-3f, 1e-3f }, { 1e-3f, 1e-3f } };
        for (int k = 0; k <= 2 * NEAR; k++) {
            n.a.off += col[i + k].a.off; n.a.seen += col[i + k].a.seen;
            n.d.off += col[i + k].d.off; n.d.seen += col[i + k].d.seen;
        }
        const float wa = n.a.seen * n.d.off, wd = n.d.seen * n.a.off;
        const float ca = t->across[(size_t)y * (size_t)W + x].cover, cd = t->down[x * (size_t)H + (size_t)y].cover;
        cov[i] = (uint32_t)((cd + (ca - cd) * (wa / (wa + wd))) * 65536.0f + 0.5f);
    }
    emit_cover_row(c, y, cov, 65536u);
done:
    free(col);
    free(cov);
}

/* Whether the shapes of a path seem to cross each other all over a box of bw x bh. If they are much thinner than a pixel, few are enough */
enum { CROSSING_EDGES = 256 };
static bool shapes_cross(const pgb_path *path, pgb_mat m, int bw, int bh) {
    double twice = 0.0, length = 0.0; /* the area inside, and that around */
    for (size_t s = 0; s < path->subs_len; s++) {
        const pgb_pt *const p = path->pts + path->subs[s].start;
        const uint32_t n = path->subs[s].count;
        for (uint32_t i = 0; i < n; i++) {
            const pgb_pt *const q = &p[i + 1 < n ? i + 1 : 0];
            const double x = p[i].x - p[0].x, y = p[i].y - p[0].y, dx = q->x - p[i].x, dy = q->y - p[i].y;
            twice += x * dy - y * dx;
            length += fabs(m.a * dx + m.c * dy) + fabs(m.b * dx + m.d * dy);
        }
    }
    const bool thin = fabs(twice * (m.a * m.d - m.b * m.c)) * 0.5 * 4.0 <= length * (1.0 / 12.0);
    return length >= (thin ? 0.5 : 4.0) * bw * bh;
}

/* What is covered of each pixel is known. It is used up: each row is turned into whole numbers where it is */
typedef struct known_cover {
    const band_scan_ctx *c;
    float *cover;
    size_t stride;
} known_cover;

static void known_cover_row(int idx, int wid, void *v) {
    (void)wid;
    const known_cover *k = (const known_cover *)v;
    const band_scan_ctx *c = k->c;
    const int y = c->y_min + idx, bw = c->x_max - c->x_min;
    float *const from = k->cover + (size_t)idx * k->stride;
    for (int i = 0; i < bw; i++) {
        const uint32_t whole = (uint32_t)(from[i] * 65536.0f + 0.5f);
        memcpy(&from[i], &whole, sizeof(whole));
    }
    emit_cover_row(c, y, (uint32_t *)(void *)from, 65536u);
}

/* A large rectangle that has to be blended pixel by pixel, a few rows at a time */
enum { FILL_ROWS = 24 };
typedef struct fill_rows_ctx {
    pgb_surface *surf;
    const pgb_path *path;
    pgb_mat ctm;
    float r, g, b, alpha;
    pgb_blend_mode bm;
    const uint8_t *smask;
    int y0, y1;
} fill_rows_ctx;
static void fill_rows_task(int idx, int wid, void *v);

/* How far edges get, by fours: each lane, that of some of them */
typedef struct edge_reach {
    pgb_f4 x0, y0, x1, y1;
    pgb_f4 rows; /* their heights, all together */
} edge_reach;

/* The edges of a closed outline of n points, put at `to`, where there is room for n + 1; those that lie flat and those
 * above the page or below row h are left out. Returns how many, or -1 if a point is infinitely far or not a number */
static ptrdiff_t outline_edges(rast_edge *to, const pgb_pt *p, size_t n, pgb_mat m, float h, edge_reach *reach) {
    enum { CHUNK = 256 };
    float x[CHUNK + 4], y[CHUNK + 4], x_first = 0.0f, y_first = 0.0f;
    const pgb_f4 a = f4_all((float)m.a), b = f4_all((float)m.b), c = f4_all((float)m.c), d = f4_all((float)m.d);
    const pgb_f4 e = f4_all((float)m.e), f = f4_all((float)m.f), zero = f4_all(0.0f), bottom = f4_all(h);
    const pgb_f4 far = f4_all(1e30f), near = f4_all(-1e30f);
    edge_reach r = *reach;
    size_t out = 0;
    for (size_t at = 0; at < n; at += CHUNK) {
        const size_t edges = PGB_MIN(n - at, (size_t)CHUNK), points = PGB_MIN(n - at, (size_t)CHUNK + 1u);
        pgb_f4 off = zero;
        for (size_t i = 0; i < points; i += 4) {
            pgb_pt last[4] = { { 0.0f, 0.0f } };
            const pgb_pt *const q = points - i >= 4 ? p + at + i : memcpy(last, p + at + i, (points - i) * sizeof(*q));
            pgb_f4 u = f4_load(&q[0].x), v = f4_load(&q[2].x);
            f4_part(&u, &v);
            const pgb_f4 px = f4_add(f4_add(f4_mul(a, u), f4_mul(c, v)), e), py = f4_add(f4_add(f4_mul(b, u), f4_mul(d, v)), f);
            off = f4_add(off, f4_add(f4_sub(px, px), f4_sub(py, py)));
            f4_store(x + i, px);
            f4_store(y + i, py);
        }
        if (i4_bits(f4_le(off, zero)) != 15u) return -1;
        if (at == 0) { x_first = x[0]; y_first = y[0]; }
        if (points == edges) { x[edges] = x_first; y[edges] = y_first; }
        for (size_t i = 0; i < edges; i += 4) {
            const pgb_f4 px = f4_load(x + i), py = f4_load(y + i), nx = f4_load(x + i + 1), ny = f4_load(y + i + 1);
            const pgb_i4 down = f4_lt(py, ny);
            pgb_f4 x0 = f4_pick(down, px, nx), y0 = f4_min(py, ny), x1 = f4_pick(down, nx, px), y1 = f4_max(py, ny);
            const pgb_i4 on_page = i4_and(f4_lt(zero, y1), f4_lt(y0, bottom)), there = i4_gt(i4_all((int32_t)(edges - i)), i4_of(0, 1, 2, 3));
            const pgb_i4 kept = i4_and(i4_and(on_page, there), f4_lt(f4_all(1e-7f), f4_sub(y1, y0)));
            r.x0 = f4_min(r.x0, f4_pick(kept, f4_min(px, nx), far));
            r.y0 = f4_min(r.y0, f4_pick(kept, y0, far));
            r.x1 = f4_max(r.x1, f4_pick(kept, f4_max(px, nx), near));
            r.y1 = f4_max(r.y1, f4_pick(kept, y1, near));
            r.rows = f4_add(r.rows, f4_pick(kept, f4_sub(f4_min(y1, bottom), f4_max(y0, zero)), zero));
            int32_t dir[4];
            i4_store(dir, i4_sub(i4_all(-1), i4_add(down, down)));
            f4_turn(&x0, &y0, &x1, &y1);
            const pgb_f4 edge[4] = { x0, y0, x1, y1 };
            const unsigned keep = i4_bits(kept);
            for (unsigned k = 0; k < 4; k++) {
                f4_store(&to[out].x0, edge[k]);
                to[out].dir = dir[k];
                out += keep >> k & 1u;
            }
        }
    }
    *reach = r;
    return (ptrdiff_t)out;
}

/* An upright rectangle, on w x h pixels */
typedef struct mask_rect {
    double x0, y0, x1, y1;
    int ix0, iy0, ix1, iy1; /* the pixels it reaches: ix0 >= ix1 if none */
    int in_x0, in_x1;       /* those that it covers from side to side */
} mask_rect;

static bool mask_rect_of(const pgb_path *path, pgb_mat ctm, int w, int h, mask_rect *q) {
    if (path->subs_len != 1 || path->subs[0].count != 4) return false;
    const pgb_pt *pts = path->pts + path->subs[0].start;
    double tx[4], ty[4];
    double minx = 1e30, miny = 1e30, maxx = -1e30, maxy = -1e30;
    for (int i = 0; i < 4; i++) {
        pgb_mat_apply(ctm, pts[i].x, pts[i].y, &tx[i], &ty[i]);
        if (!isfinite(tx[i]) || !isfinite(ty[i])) return false;
        if (tx[i] < minx) minx = tx[i];
        if (tx[i] > maxx) maxx = tx[i];
        if (ty[i] < miny) miny = ty[i];
        if (ty[i] > maxy) maxy = ty[i];
    }
    if (!((fabs(tx[0] - tx[1]) < 1e-4 && fabs(ty[1] - ty[2]) < 1e-4 && fabs(tx[2] - tx[3]) < 1e-4 && fabs(ty[3] - ty[0]) < 1e-4) ||
          (fabs(ty[0] - ty[1]) < 1e-4 && fabs(tx[1] - tx[2]) < 1e-4 && fabs(ty[2] - ty[3]) < 1e-4 && fabs(tx[3] - tx[0]) < 1e-4))) return false;
    memset(q, 0, sizeof(*q));
    if (maxx <= 0.0 || minx >= (double)w || maxy <= 0.0 || miny >= (double)h || maxx - minx <= 1e-6 || maxy - miny <= 1e-6) return true;
    q->x0 = minx < 0.0 ? 0.0 : minx; q->x1 = maxx > (double)w ? (double)w : maxx;
    q->y0 = miny < 0.0 ? 0.0 : miny; q->y1 = maxy > (double)h ? (double)h : maxy;
    q->iy0 = PGB_MAX(pgb_ifloor(q->y0), 0); q->iy1 = PGB_MIN(pgb_iceil(q->y1), h);
    q->ix0 = PGB_MAX(pgb_ifloor(q->x0), 0); q->ix1 = PGB_MIN(pgb_iceil(q->x1), w);
    if (q->iy0 >= q->iy1) q->ix1 = q->ix0;
    q->in_x0 = PGB_MAX(pgb_iceil(q->x0), q->ix0);
    q->in_x1 = PGB_MIN(pgb_ifloor(q->x1), q->ix1);
    if (q->in_x0 > q->in_x1) q->in_x0 = q->in_x1 = q->ix0;
    return true;
}

/* Row y of the mask, that is w long */
static void mask_rect_row(const mask_rect *q, int y, int w, uint8_t *mrow, bool intersect) {
    const double cov_y = PGB_MIN((double)y + 1.0, q->y1) - PGB_MAX((double)y, q->y0);
    if (q->ix0 >= q->ix1 || y < q->iy0 || y >= q->iy1 || cov_y <= 0.0) { memset(mrow, 0, (size_t)w); return; }
    if (q->ix0 > 0) memset(mrow, 0, (size_t)q->ix0);
    if (q->ix1 < w) memset(mrow + q->ix1, 0, (size_t)(w - q->ix1));
    const uint8_t all = (uint8_t)(cov_y * 255.0 + 0.5);
    if (!intersect || all == 0u) memset(mrow + q->in_x0, all, (size_t)(q->in_x1 - q->in_x0));
    else if (all < 255u) for (int x = q->in_x0; x < q->in_x1; x++) mrow[x] = (uint8_t)(((uint32_t)mrow[x] * all + 127u) / 255u);
    for (int x = q->ix0; x < q->ix1; x++) {
        if (x == q->in_x0 && q->in_x1 > x) { x = q->in_x1 - 1; continue; }
        const double cx0 = PGB_MAX((double)x, q->x0), cx1 = PGB_MIN((double)x + 1.0, q->x1);
        const uint8_t m = (uint8_t)((cx1 - cx0) * cov_y * 255.0 + 0.5);
        mrow[x] = intersect ? (uint8_t)(((uint32_t)mrow[x] * m + 127u) / 255u) : m;
    }
}

bool pgb_raster_clip_mask_flat(const pgb_path *path, pgb_mat ctm, int w, int h, uint8_t *mask, bool intersect) {
    mask_rect q;
    if (h < 3 || w < 1 || !mask_rect_of(path, ctm, w, h, &q)) return false;
    if (q.ix0 < q.ix1 && !(q.y0 <= 1.0 && q.y1 >= (double)h - 1.0)) return false;
    static const int8_t at[3] = { 0, 1, -1 };
    for (int i = 0; i < 3; i++) mask_rect_row(&q, at[i] < 0 ? h - 1 : at[i], w, mask + (size_t)i * (size_t)w, intersect);
    return true;
}

/* Whether an edge shares its rows with very many others, as a mean. `rows`: those that they all go through, added up */
static bool crowded_rows(const rast_edge *edges, size_t ne, int y_min, int y_max, uint64_t rows) {
    enum { CROWD = 1024 };
    const size_t n = (size_t)(y_max - y_min);
    int32_t *const come = (int32_t *)calloc(n + 1u, sizeof(int32_t));
    if (!come) return rows / n >= CROWD;
    for (size_t i = 0; i < ne; i++) {
        come[PGB_MIN(PGB_MAX((int)PGB_MAX(edges[i].y0, 0.0f), y_min), y_max - 1) - y_min]++;
        come[PGB_MIN(PGB_MAX((int)PGB_MIN(edges[i].y1, (float)y_max), y_min), y_max - 1) - y_min + 1]--;
    }
    uint64_t all = 0, squares = 0;
    int64_t here = 0;
    for (size_t r = 0; r < n; r++) {
        here += come[r];
        all += (uint64_t)here;
        squares += (uint64_t)here * (uint64_t)here;
    }
    free(come);
    return squares >= all * CROWD;
}

static void raster_fill_impl(pgb_surface *surf, uint8_t *out_mask, bool mask_intersect,
                             int W, int H, const pgb_path *path, pgb_mat ctm,
                             bool even_odd, float r, float g, float b, float alpha,
                             pgb_blend_mode bm, const uint8_t *smask, int nthreads, int row0, int row1, pgb_fill_plan *plan, line_pair *pairs) {
    if (path->subs_len == 0) {
        if (out_mask) memset(out_mask, 0, (size_t)W * (size_t)H); /* an empty clip lets nothing through */
        return;
    }

    /* Fast-path M0: axis-aligned rectangle into 8-bit mask (clip masks & 16-bit hi-res rect fills) */
    mask_rect mr;
    if (out_mask && !plan && mask_rect_of(path, ctm, W, H, &mr)) {
        for (int y = 0; y < H; y++) mask_rect_row(&mr, y, W, out_mask + (size_t)y * (size_t)W, mask_intersect);
        return;
    }

    /* Fast-path A: single small polygon (e.g. abismo's 1M buildings, bbox <= 48x48 px!)
     * ZERO malloc, ZERO free, stack-local tight scanline over ONLY covered [ix0..ix1] x [iy0..iy1]! */
    if (!out_mask && path->subs_len == 1 && path->subs[0].count >= 3 && path->subs[0].count <= 32) {
        size_t n = path->subs[0].count;
        const pgb_pt *pts = path->pts + path->subs[0].start;
        float tx[32], ty[32];
        float ma = (float)ctm.a, mb = (float)ctm.b, mc = (float)ctm.c, md = (float)ctm.d;
        float me = (float)ctm.e, mf = (float)ctm.f;
        float minx = 1e30f, miny = 1e30f, maxx = -1e30f, maxy = -1e30f;
        for (size_t i = 0; i < n; i++) {
            float px = pts[i].x, py = pts[i].y;
            float dx = ma * px + mc * py + me;
            float dy = mb * px + md * py + mf;
            tx[i] = dx; ty[i] = dy;
            if (dx < minx) minx = dx;
            if (dx > maxx) maxx = dx;
            if (dy < miny) miny = dy;
            if (dy > maxy) maxy = dy;
        }
        if (!isfinite(minx) || !isfinite(miny) || !isfinite(maxx) || !isfinite(maxy)) return;
        if (maxx <= 0.0f || minx >= (float)W || maxy <= 0.0f || miny >= (float)H) return;

        const int in0 = PGB_MAX(miny > 0.0f ? pgb_ifloorf(miny) : 0, row0), in1 = PGB_MIN(maxy < (float)H ? pgb_iceilf(maxy) : H, row1);
        if (in0 >= in1) return;
        const bool rect = n == 4 &&
            ((fabsf(tx[0] - tx[1]) < 1e-4f && fabsf(ty[1] - ty[2]) < 1e-4f &&
              fabsf(tx[2] - tx[3]) < 1e-4f && fabsf(ty[3] - ty[0]) < 1e-4f) ||
             (fabsf(ty[0] - ty[1]) < 1e-4f && fabsf(tx[1] - tx[2]) < 1e-4f &&
              fabsf(ty[2] - ty[3]) < 1e-4f && fabsf(tx[3] - tx[0]) < 1e-4f));

        /* Fast-path A0: exact axis-aligned solid rectangle (e.g. page background `0 0 W H re f`!) */
        if (rect && !plan) {
            float rx0 = minx < 0.0f ? 0.0f : minx;
            float rx1 = maxx > (float)W ? (float)W : maxx;
            float ry0 = miny < 0.0f ? 0.0f : miny;
            float ry1 = maxy > (float)H ? (float)H : maxy;
            int iy0 = pgb_ifloorf(ry0), iy1 = pgb_iceilf(ry1);
            int ix0 = pgb_ifloorf(rx0), ix1 = pgb_iceilf(rx1);
            if (iy0 < 0) iy0 = 0;
            if (iy1 > H) iy1 = H;
            if (ix0 < 0) ix0 = 0;
            if (ix1 > W) ix1 = W;
            if (surf->clip) {
                int cx0_b, cy0_b, cx1_b, cy1_b;
                pgb_surf_clip_bounds(surf, &cx0_b, &cy0_b, &cx1_b, &cy1_b);
                if (cx0_b > ix0) ix0 = cx0_b;
                if (cy0_b > iy0) iy0 = cy0_b;
                if (cx1_b < ix1) ix1 = cx1_b;
                if (cy1_b < iy1) iy1 = cy1_b;
            }
            if (ix0 < ix1 && iy0 < iy1) {
                bool fast_norm = (bm == PGB_BM_NORMAL && !surf->clip && !smask);
                uint32_t base_a = (uint32_t)(alpha * 255.0f + 0.5f);
                uint32_t base_sr = (uint32_t)(r * (float)base_a + 0.5f);
                uint32_t base_sg = (uint32_t)(g * (float)base_a + 0.5f);
                uint32_t base_sb = (uint32_t)(b * (float)base_a + 0.5f);
                uint32_t base_inv = 255u - base_a;
                uint8_t px_opaque[4] = { (uint8_t)base_sr, (uint8_t)base_sg, (uint8_t)base_sb, 255 };
                uint32_t px_u32;
                memcpy(&px_u32, px_opaque, 4);
                int in_x0 = pgb_iceilf(rx0); if (in_x0 < ix0) in_x0 = ix0;
                int in_x1 = pgb_ifloorf(rx1); if (in_x1 > ix1) in_x1 = ix1;
                if (in_x0 > in_x1) in_x0 = in_x1 = ix0;
                size_t area_px = (size_t)(ix1 - ix0) * (size_t)(iy1 - iy0);
                if (!out_mask && !plan && row0 == 0 && row1 == H) pgb_surface_mark_dirty(surf, ix0, iy0, ix1, iy1);
                const uint64_t rect_work = fast_norm ? (base_a == 255u ? (uint64_t)area_px / 3u : (uint64_t)area_px)
                                                     : (uint64_t)area_px * 3u;
                if (fast_norm && pgb_parallel_worth(rect_work, nthreads)) {
                    int bh = 128;
                    int nb = ((iy1 - iy0) + bh - 1) / bh;
                    if (nb > 1) {
                        rect_fill_band_ctx rctx = {
                            surf, ix0, ix1, iy0, iy1, in_x0, in_x1, rx0, rx1, ry0, ry1,
                            r, g, b, alpha, px_u32, base_a, base_sr, base_sg, base_sb, base_inv, bh
                        };
                        pgb_parallel_for_all_cpus_work(nb, rect_work, rect_fill_band_task, &rctx);
                        return;
                    }
                }
                if (!fast_norm && pgb_parallel_worth(rect_work, nthreads) && row0 == 0 && row1 == H) {
                    int nrf = (iy1 - iy0 + FILL_ROWS - 1) / FILL_ROWS;
                    if (nrf > 1) {
                        fill_rows_ctx all = { surf, path, ctm, r, g, b, alpha, bm, smask, iy0, iy1 };
                        pgb_parallel_for_work(nrf, nthreads, rect_work, fill_rows_task, &all);
                        return;
                    }
                }
                for (int y = PGB_MAX(iy0, row0); y < PGB_MIN(iy1, row1); y++) {
                    float cy0 = (float)y > ry0 ? (float)y : ry0;
                    float cy1 = (float)(y + 1) < ry1 ? (float)(y + 1) : ry1;
                    float cov_y = cy1 - cy0;
                    if (cov_y <= 1e-6f) continue;
                    uint8_t *drow = surf->rgba + (size_t)y * (size_t)W * 4u;
                    int rcx0 = 0, rcx1 = W;
                    const uint8_t *crow = pgb_surf_clip_row(surf, y, &rcx0, &rcx1);
                    if (surf->clip && !crow) continue;
                    const uint8_t *srow = smask ? (smask + (size_t)y * (size_t)W) : NULL;
                    if (fast_norm && cov_y >= 0.9999f) {
                        for (int x = ix0; x < in_x0; x++) {
                            float cx0 = (float)x > rx0 ? (float)x : rx0;
                            float cx1 = (float)(x + 1) < rx1 ? (float)(x + 1) : rx1;
                            float cov = (cx1 - cx0) * cov_y;
                            if (cov > 1e-6f) blend_unpremul_cov(drow + x * 4, r, g, b, cov * alpha, bm);
                        }
                        if (base_a == 255u) {
                            uint32_t *dp32 = (uint32_t *)(drow + in_x0 * 4);
                            int cnt = in_x1 - in_x0;
                            int i = 0;
#if defined(__SSE2__)
                            __m128i vc = _mm_set1_epi32((int)px_u32);
                            for (; i + 8 <= cnt; i += 8) {
                                _mm_storeu_si128((__m128i *)(dp32 + i), vc);
                                _mm_storeu_si128((__m128i *)(dp32 + i + 4), vc);
                            }
#elif PGB_ARM64
                            uint32x4_t vc = vdupq_n_u32(px_u32);
                            for (; i + 8 <= cnt; i += 8) {
                                vst1q_u32(dp32 + i, vc);
                                vst1q_u32(dp32 + i + 4, vc);
                            }
#endif
                            for (; i < cnt; i++) dp32[i] = px_u32;
                        } else if (base_a > 0u) {
                            for (int x = in_x0; x < in_x1; x++) {
                                uint8_t *dp = drow + x * 4;
                                uint32_t t0 = dp[0] * base_inv + 128u; dp[0] = (uint8_t)(base_sr + ((t0 + (t0 >> 8)) >> 8));
                                uint32_t t1 = dp[1] * base_inv + 128u; dp[1] = (uint8_t)(base_sg + ((t1 + (t1 >> 8)) >> 8));
                                uint32_t t2 = dp[2] * base_inv + 128u; dp[2] = (uint8_t)(base_sb + ((t2 + (t2 >> 8)) >> 8));
                                uint32_t t3 = dp[3] * base_inv + 128u; dp[3] = (uint8_t)(base_a  + ((t3 + (t3 >> 8)) >> 8));
                            }
                        }
                        for (int x = in_x1; x < ix1; x++) {
                            float cx0 = (float)x > rx0 ? (float)x : rx0;
                            float cx1 = (float)(x + 1) < rx1 ? (float)(x + 1) : rx1;
                            float cov = (cx1 - cx0) * cov_y;
                            if (cov > 1e-6f) blend_unpremul_cov(drow + x * 4, r, g, b, cov * alpha, bm);
                        }
                    } else if (bm == PGB_BM_NORMAL && !smask && crow && cov_y >= 0.9999f) {
                        int rx_a = PGB_MAX(ix0, rcx0), rx_b = PGB_MIN(ix1, rcx1);
                        if (rx_a >= rx_b) continue;
                        int mid0 = PGB_MIN(PGB_MAX(in_x0, rx_a), rx_b);
                        int mid1 = PGB_MIN(PGB_MAX(in_x1, rx_a), rx_b);
                        if (mid0 > mid1) mid0 = mid1 = rx_a;
                        for (int x = rx_a; x < mid0; x++) {
                            uint8_t c8 = crow[x - rcx0];
                            if (!c8) continue;
                            float cx0 = (float)x > rx0 ? (float)x : rx0;
                            float cx1 = (float)(x + 1) < rx1 ? (float)(x + 1) : rx1;
                            float cov = (cx1 - cx0) * cov_y;
                            if (cov > 1e-6f) blend_unpremul_cov(drow + x * 4, r, g, b, cov * alpha * ((float)c8 * (1.0f / 255.0f)), PGB_BM_NORMAL);
                        }
                        for (int x = mid0; x < mid1;) {
                            const uint8_t *cp = crow + (x - rcx0);
                            uint8_t c8 = *cp;
                            if (c8 == 0u) {
                                while (x + 8 <= mid1) {
                                    uint64_t z;
                                    memcpy(&z, crow + (x - rcx0), 8);
                                    if (z != 0ULL) break;
                                    x += 8;
                                }
                                while (x < mid1 && crow[x - rcx0] == 0u) x++;
                                continue;
                            }
                            if (c8 == 255u) {
                                if (base_a == 255u) {
                                    while (x + 8 <= mid1) {
                                        uint64_t z;
                                        memcpy(&z, crow + (x - rcx0), 8);
                                        if (z != ~0ULL) break;
                                        uint32_t *dp32 = (uint32_t *)(drow + (size_t)x * 4u);
#if defined(__SSE2__)
                                        __m128i vc = _mm_set1_epi32((int)px_u32);
                                        _mm_storeu_si128((__m128i *)dp32, vc);
                                        _mm_storeu_si128((__m128i *)(dp32 + 4), vc);
#elif PGB_ARM64
                                        uint32x4_t vc = vdupq_n_u32(px_u32);
                                        vst1q_u32(dp32, vc);
                                        vst1q_u32(dp32 + 4, vc);
#else
                                        for (int k = 0; k < 8; k++) dp32[k] = px_u32;
#endif
                                        x += 8;
                                    }
                                    while (x < mid1 && crow[x - rcx0] == 255u) {
                                        memcpy(drow + (size_t)x * 4u, &px_u32, 4);
                                        x++;
                                    }
                                } else if (base_a > 0u) {
                                    while (x < mid1 && crow[x - rcx0] == 255u) {
                                        uint8_t *dp = drow + (size_t)x * 4u;
                                        uint32_t t0 = dp[0] * base_inv + 128u; dp[0] = (uint8_t)(base_sr + ((t0 + (t0 >> 8)) >> 8));
                                        uint32_t t1 = dp[1] * base_inv + 128u; dp[1] = (uint8_t)(base_sg + ((t1 + (t1 >> 8)) >> 8));
                                        uint32_t t2 = dp[2] * base_inv + 128u; dp[2] = (uint8_t)(base_sb + ((t2 + (t2 >> 8)) >> 8));
                                        uint32_t t3 = dp[3] * base_inv + 128u; dp[3] = (uint8_t)(base_a  + ((t3 + (t3 >> 8)) >> 8));
                                        x++;
                                    }
                                } else {
                                    x++;
                                }
                                continue;
                            }
                            blend_unpremul_cov(drow + (size_t)x * 4u, r, g, b, (float)c8 * (1.0f / 255.0f) * alpha, PGB_BM_NORMAL);
                            x++;
                        }
                        for (int x = mid1; x < rx_b; x++) {
                            uint8_t c8 = crow[x - rcx0];
                            if (!c8) continue;
                            float cx0 = (float)x > rx0 ? (float)x : rx0;
                            float cx1 = (float)(x + 1) < rx1 ? (float)(x + 1) : rx1;
                            float cov = (cx1 - cx0) * cov_y;
                            if (cov > 1e-6f) blend_unpremul_cov(drow + x * 4, r, g, b, cov * alpha * ((float)c8 * (1.0f / 255.0f)), PGB_BM_NORMAL);
                        }
                    } else {
                        int rx_a = crow ? PGB_MAX(ix0, rcx0) : ix0;
                        int rx_b = crow ? PGB_MIN(ix1, rcx1) : ix1;
                        for (int x = rx_a; x < rx_b; x++) {
                            if (fast_norm && x == in_x0 && in_x1 > x) {
                                blend_span_unpremul(drow + x * 4, in_x1 - x, r, g, b, cov_y * alpha);
                                x = in_x1 - 1;
                                continue;
                            }
                            float cx0 = (float)x > rx0 ? (float)x : rx0;
                            float cx1 = (float)(x + 1) < rx1 ? (float)(x + 1) : rx1;
                            float cov = (cx1 - cx0) * cov_y;
                            if (cov <= 1e-6f) continue;
                            float eff = cov * alpha;
                            if (crow) eff *= crow[x - rcx0] * (1.0f / 255.0f);
                            if (srow) eff *= srow[x] * (1.0f / 255.0f);
                            blend_unpremul_cov(drow + x * 4, r, g, b, eff, bm);
                        }
                    }
                }
            }
            return;
        }

        const bool simple = path->simple || !poly_meets_itself(tx, ty, n);

        const bool in_pixel = simple && (maxx - minx) <= 1.0f && (maxy - miny) <= 1.0f &&
                              floorf(minx) == floorf(maxx - 1e-6f) && floorf(miny) == floorf(maxy - 1e-6f);
        const int bx0 = (minx > 0.0f) ? pgb_ifloorf(minx) : 0;
        const int bx1 = (maxx < (float)W) ? pgb_iceilf(maxx) : W;
        const int bw = bx1 - bx0;
        const bool narrow = simple && bw > 0 && bw <= 48;
        if (plan && (rect || in_pixel || narrow)) {
            int qy0 = in0, qy1 = in1;
            if (surf->clip) {
                int cx0_b, cy0_b, cx1_b, cy1_b;
                pgb_surf_clip_bounds(surf, &cx0_b, &cy0_b, &cx1_b, &cy1_b);
                if (cy0_b > qy0) qy0 = cy0_b;
                if (cy1_b < qy1) qy1 = cy1_b;
            }
            if (qy0 >= qy1) return;
            plan->quick = true;
            if (rect && surf->rgba && !surf->rgba16 && !surf->clip && !smask && bm == PGB_BM_NORMAL &&
                r >= 0 && r <= 1 && g >= 0 && g <= 1 && b >= 0 && b <= 1 && alpha >= 0 && alpha <= 1 &&
                maxx > minx && maxy > miny) {
                plan->over_box = true;
                plan->left = PGB_MAX(0.f, minx); plan->top = PGB_MAX(0.f, miny);
                plan->right = PGB_MIN((float)W, maxx); plan->bottom = PGB_MIN((float)H, maxy);
            }
            plan->c = (band_scan_ctx){ .surf = surf, .W = W, .H = H, .x_min = bx0, .x_max = bx1, .y_min = qy0, .y_max = qy1, .even_odd = even_odd,
                                       .r = r, .g = g, .b = b, .alpha = alpha, .bm = bm, .smask = smask };
            plan->ctm = ctm;
            memcpy(plan->pts, pts, n * sizeof(*pts));
            plan->sub = path->subs[0];
            plan->sub.start = 0;
            plan->simple = simple;
            plan->piled = path->piled;
            return;
        }

        /* Sub-pixel polygon strictly inside a single integer pixel: exact Shoelace area in ~5 ns! */
        if (in_pixel) {
            float area2 = 0.0f;
            for (size_t i = 0; i < n; i++) {
                size_t j = (i + 1 == n) ? 0 : i + 1;
                area2 += tx[i] * ty[j] - tx[j] * ty[i];
            }
            float poly_area = 0.5f * fabsf(area2);
            if (poly_area <= 1e-7f) return;
            float cx = 0.5f * (minx + maxx), cy = 0.5f * (miny + maxy);
            int ix = pgb_ifloorf(cx), iy = pgb_ifloorf(cy);
            if ((unsigned)ix < (unsigned)W && iy >= row0 && iy < row1) {
                if (row0 == 0 && row1 == H) pgb_surface_mark_dirty(surf, ix, iy, ix + 1, iy + 1);
                float cov = poly_area > 1.0f ? 1.0f : poly_area;
                float eff = cov * alpha;
                uint8_t *dp = surf->rgba + ((size_t)iy * (size_t)W + (size_t)ix) * 4u;
                if (PGB_LIKELY(bm == PGB_BM_NORMAL && !surf->clip && !smask)) {
                    uint32_t sa = (uint32_t)(eff * 255.0f + 0.5f);
                    if (sa > 0) {
                        uint32_t inv = 255u - sa;
                        uint32_t sr = (uint32_t)(r * (float)sa + 0.5f);
                        uint32_t sg = (uint32_t)(g * (float)sa + 0.5f);
                        uint32_t sb = (uint32_t)(b * (float)sa + 0.5f);
                        dp[0] = (uint8_t)(sr + ((dp[0] * inv + 127u) / 255u));
                        dp[1] = (uint8_t)(sg + ((dp[1] * inv + 127u) / 255u));
                        dp[2] = (uint8_t)(sb + ((dp[2] * inv + 127u) / 255u));
                        dp[3] = (uint8_t)(sa + ((dp[3] * inv + 127u) / 255u));
                    }
                } else {
                    if (surf->clip) eff *= pgb_surf_clip_px(surf, ix, iy) * (1.0f / 255.0f);
                    if (smask) eff *= smask[(size_t)iy * (size_t)W + (size_t)ix] * (1.0f / 255.0f);
                    blend_unpremul_cov(dp, r, g, b, eff, bm);
                }
            }
            return;
        }

        /* Stack-local exact analytical scanline for small polygons up to 48 px wide! */
        if (narrow) {
            if (row0 == 0 && row1 == H) pgb_surface_mark_dirty(surf, bx0, in0, bx1, in1);
            float cov_loc[52], area_loc[52];
            for (int y = in0; y < in1; y++) {
                memset(cov_loc, 0, (size_t)(bw + 2) * sizeof(float));
                memset(area_loc, 0, (size_t)(bw + 2) * sizeof(float));
                float fy0 = (float)y, fy1 = (float)(y + 1);
                for (size_t i = 0; i < n; i++) {
                    size_t j = (i + 1 == n) ? 0 : i + 1;
                    float py = ty[i], ny = ty[j];
                    if (fabsf(ny - py) <= 1e-7f) continue;
                    float ex0, ey0, ex1, ey1;
                    float sdir;
                    if (py < ny) { ex0 = tx[i]; ey0 = py; ex1 = tx[j]; ey1 = ny; sdir = 1.0f; }
                    else         { ex0 = tx[j]; ey0 = ny; ex1 = tx[i]; ey1 = py; sdir = -1.0f; }
                    if (ey1 <= fy0 || ey0 >= fy1) continue;
                    float sy0 = ey0 > fy0 ? ey0 : fy0;
                    float sy1 = ey1 < fy1 ? ey1 : fy1;
                    float dy = sy1 - sy0;
                    float dxdy = (ex1 - ex0) / (ey1 - ey0);
                    float sx0 = ex0 + (sy0 - ey0) * dxdy;
                    float sx1 = ex0 + (sy1 - ey0) * dxdy;
                    float xl = sx0 < sx1 ? sx0 : sx1;
                    float xr = sx0 < sx1 ? sx1 : sx0;
                    if (xr <= (float)bx0) { cov_loc[0] += dy * sdir; continue; }
                    if (xl >= (float)bx1) continue;
                    int ix0 = pgb_ifloorf(xl), ix1 = pgb_ifloorf(xr);
                    if (ix0 == ix1) {
                        int lx = ix0 - bx0;
                        if (lx >= 0 && lx < bw) {
                            float mid = 0.5f * (xl + xr) - (float)ix0;
                            area_loc[lx] += dy * sdir * (1.0f - mid);
                            cov_loc[lx + 1] += dy * sdir;
                        } else if (lx < 0) {
                            cov_loc[0] += dy * sdir;
                        }
                    } else {
                        float inv_dx = 1.0f / (xr - xl);
                        float cur_x = xl;
                        int start_i = ix0;
                        if (start_i < bx0) {
                            cov_loc[0] += (dy * (((float)bx0 - xl) * inv_dx)) * sdir;
                            cur_x = (float)bx0; start_i = bx0;
                        }
                        int end_i = ix1 < bx1 ? ix1 : bx1 - 1;
                        for (int ix = start_i; ix <= end_i; ix++) {
                            float nx2 = (float)(ix + 1);
                            if (nx2 > xr) nx2 = xr;
                            float seg_dy = dy * (nx2 - cur_x) * inv_dx;
                            float mid = 0.5f * (cur_x + nx2) - (float)ix;
                            int lx = ix - bx0;
                            area_loc[lx] += seg_dy * sdir * (1.0f - mid);
                            cov_loc[lx + 1] += seg_dy * sdir;
                            cur_x = nx2;
                        }
                    }
                }
                float wacc = 0.0f;
                uint8_t *drow = surf->rgba + (size_t)y * (size_t)W * 4u;
                int rcx0 = 0, rcx1 = W;
                const uint8_t *crow = pgb_surf_clip_row(surf, y, &rcx0, &rcx1);
                if (surf->clip && !crow) continue;
                const uint8_t *srow = smask ? (smask + (size_t)y * (size_t)W) : NULL;
                for (int lx = 0; lx < bw; lx++) {
                    wacc += cov_loc[lx];
                    float v = wacc + area_loc[lx];
                    float ac = even_odd ? (fmodf(fabsf(v), 2.0f) <= 1.0f ? fmodf(fabsf(v), 2.0f) : 2.0f - fmodf(fabsf(v), 2.0f))
                                        : (fabsf(v) > 1.0f ? 1.0f : fabsf(v));
                    if (ac <= 1e-5f) continue;
                    int x = bx0 + lx;
                    if (crow && (x < rcx0 || x >= rcx1)) continue;
                    float eff = ac * alpha;
                    if (crow) eff *= crow[x - rcx0] * (1.0f / 255.0f);
                    if (srow) eff *= srow[x] * (1.0f / 255.0f);
                    blend_unpremul_cov(drow + x * 4, r, g, b, eff, bm);
                }
            }
            return;
        }
    }

    /* General exact analytical scanline rasterizer (zero brittle thin-needle shortcuts)! */
    /* Build edge list + per-row bucket list (clipped to [0, H)) */
    enum { EDGE_STK = 256, SUB_NE_STK = 64 };
    rast_edge edges_stk[EDGE_STK];
    uint32_t sub_ne_stk[SUB_NE_STK];
    size_t max_edges = path->pts_len + path->subs_len;
    rast_edge *heap = plan || max_edges <= EDGE_STK ? NULL : (rast_edge *)malloc(max_edges * sizeof(rast_edge));
    rast_edge *edges = plan ? plan_room_edges(plan->room, max_edges) : max_edges <= EDGE_STK ? edges_stk : heap;
    if (!edges) {
        if (out_mask) memset(out_mask, 0, (size_t)W * (size_t)H);
        return;
    }
    size_t ne = 0;
    double dy_sum = 0.0;
    uint32_t *sub_ne = path->simple ? NULL : (path->subs_len <= SUB_NE_STK ? sub_ne_stk : (uint32_t *)malloc(path->subs_len * sizeof(uint32_t))); /* edges up to each one */
    const bool near = fabs(ctm.e) < 1e6 && fabs(ctm.f) < 1e6 && fabs(ctm.a) < 1e5 && fabs(ctm.d) < 1e5;
    const float fH = (float)H, fW = (float)W;
    edge_reach reach = { f4_all(1e30f), f4_all(1e30f), f4_all(-1e30f), f4_all(-1e30f), f4_all(0.0f) };
    float xlo = 1e30f, ylo = 1e30f, xhi = -1e30f, yhi = -1e30f;
    for (size_t si = 0; si < path->subs_len; si++) {
        const pgb_subpath *sp = &path->subs[si];
        if (sub_ne && si > 0) sub_ne[si - 1] = (uint32_t)ne;
        if (sp->count < 2) continue;
        const pgb_pt *p = path->pts + sp->start;
        if (PGB_LIKELY(near)) {
            const ptrdiff_t n = outline_edges(edges + ne, p, sp->count, ctm, fH, &reach);
            if (n >= 0) { ne += (size_t)n; continue; }
        }
        double px, py, fx, fy;
        pgb_mat_apply(ctm, p[0].x, p[0].y, &px, &py);
        fx = px; fy = py;
        for (size_t i = 1; i <= sp->count; i++) {
            double nx = fx, ny = fy;
            if (i < sp->count) pgb_mat_apply(ctm, p[i].x, p[i].y, &nx, &ny);
            if (isfinite(px) && isfinite(py) && isfinite(nx) && isfinite(ny) && fabs(ny - py) > 1e-7) {
                const bool down = py < ny;
                const rast_edge e = { (float)(down ? px : nx), (float)(down ? py : ny), (float)(down ? nx : px), (float)(down ? ny : py), down ? 1 : -1 };
                if (isfinite(e.x0) && isfinite(e.y0) && isfinite(e.x1) && isfinite(e.y1) && e.y1 > 0.0f && e.y0 < fH) {
                    xlo = PGB_MIN(xlo, PGB_MIN(e.x0, e.x1));
                    xhi = PGB_MAX(xhi, PGB_MAX(e.x0, e.x1));
                    ylo = PGB_MIN(ylo, e.y0);
                    yhi = PGB_MAX(yhi, e.y1);
                    dy_sum += (double)(PGB_MIN(e.y1, fH) - PGB_MAX(e.y0, 0.0f));
                    edges[ne++] = e;
                }
            }
            px = nx; py = ny;
        }
    }
    float lane[5][4];
    f4_store(lane[0], reach.x0);
    f4_store(lane[1], reach.y0);
    f4_store(lane[2], reach.x1);
    f4_store(lane[3], reach.y1);
    f4_store(lane[4], reach.rows);
    for (int k = 0; k < 4; k++) {
        xlo = PGB_MIN(xlo, lane[0][k]);
        ylo = PGB_MIN(ylo, lane[1][k]);
        xhi = PGB_MAX(xhi, lane[2][k]);
        yhi = PGB_MAX(yhi, lane[3][k]);
        dy_sum += (double)lane[4][k];
    }
    int y_min = H, y_max = 0, x_min = W, x_max = 0;
    if (ne > 0) {
        y_min = ylo > 0.0f ? (int)ylo : 0;
        y_max = yhi < fH ? pgb_iceilf(yhi) : H;
        x_min = xlo <= 0.0f ? 0 : xlo >= fW ? W : (int)xlo;
        x_max = xhi <= 0.0f ? 0 : xhi >= fW ? W : (int)xhi + 1;
    }
    if (!out_mask && surf && surf->clip) {
        int cx0_b, cy0_b, cx1_b, cy1_b;
        pgb_surf_clip_bounds(surf, &cx0_b, &cy0_b, &cx1_b, &cy1_b);
        if (cy0_b > y_min) y_min = cy0_b;
        if (cy1_b < y_max) y_max = cy1_b;
    }
    if (sub_ne) sub_ne[path->subs_len - 1] = (uint32_t)ne;
    const bool ring = path->ring_from > 0 && sub_ne;
    if (ne >= CROSSING_EDGES && !path->simple && !ring && !even_odd && !pairs && row0 == 0 && row1 == H && y_min < y_max && x_min < x_max &&
        shapes_cross(path, ctm, x_max - x_min, y_max - y_min)) {
        const pgb_mat from_box = { ctm.a, ctm.b, ctm.c, ctm.d, ctm.e - x_min, ctm.f - y_min };
        known_cover k = { NULL, NULL, 0 };
        float *const cover = plan ? NULL : pgb_union_cover(path, from_box, x_max - x_min, y_max - y_min, &k.stride);
        if (plan) plan->need_exact = true;
        if (cover) {
            band_scan_ctx c = { .W = W, .H = H, .x_min = x_min, .x_max = x_max, .y_min = y_min, .y_max = y_max, .surf = surf, .out_mask = out_mask,
                                .mask_intersect = mask_intersect, .r = r, .g = g, .b = b, .alpha = alpha, .bm = bm, .smask = smask };
            k.c = &c;
            k.cover = cover;
            if (out_mask) {
                memset(out_mask, 0, (size_t)y_min * (size_t)W);
                memset(out_mask + (size_t)y_max * (size_t)W, 0, (size_t)(H - y_max) * (size_t)W);
            } else {
                pgb_surface_mark_dirty(surf, x_min, y_min, x_max, y_max);
            }
            pgb_parallel_for_work(y_max - y_min, nthreads > 0 ? nthreads : 1, (uint64_t)(y_max - y_min) * (uint64_t)(x_max - x_min) * 4u, known_cover_row, &k);
            free(cover);
        }
        if (cover || plan) {
            if (sub_ne != sub_ne_stk) free(sub_ne);
            free(heap);
            return;
        }
    }
    for (size_t i = ring ? sub_ne[path->ring_from - 1] : ne; i < ne; i++) edges[i].dir *= RING;
    enum { FEW_EDGES = 4096, MANY_EDGES = 32768, LONG_EDGE = 2 };
    const bool many = ne >= MANY_EDGES;
    const size_t joined = many && !pairs && !ring && x_max - x_min < 65535 ? join_equal_edges(edges, ne) : 0;
    if (joined) ne = joined;
    else if (many) ne = cancel_opposite_edges(edges, ne, sub_ne, path->subs_len);

    if (y_min < row0) y_min = row0;
    if (y_max > row1) y_max = row1;
    if (ne == 0 || y_min >= y_max || x_min >= x_max) {
        if (out_mask) memset(out_mask, 0, (size_t)W * (size_t)H);
        if (sub_ne != sub_ne_stk) free(sub_ne);
        free(heap);
        return;
    }
    if (!out_mask && !plan && row0 == 0 && row1 == H) pgb_surface_mark_dirty(surf, x_min, y_min, x_max, y_max);

    if (heap && ne * 4u < max_edges * 3u) {
        rast_edge *shrunk = (rast_edge *)realloc(heap, ne * sizeof(rast_edge));
        if (shrunk) edges = heap = shrunk;
    }

    /* If creating a clip mask and y_min > 0 or y_max < H, zero out-of-range rows */
    if (out_mask) {
        if (y_min > 0) memset(out_mask, 0, (size_t)y_min * (size_t)W);
        if (y_max < H) memset(out_mask + (size_t)y_max * (size_t)W, 0, (size_t)(H - y_max) * (size_t)W);
    }

    if (joined) {
        if (sub_ne != sub_ne_stk) free(sub_ne);
        if (plan) plan->need_exact = true;
        else {
            band_scan_ctx jc = { .edges = edges, .ne = ne, .W = W, .H = H, .x_min = x_min, .x_max = x_max, .y_min = y_min, .y_max = y_max,
                                 .band_h = 8, .even_odd = even_odd, .surf = surf, .out_mask = out_mask, .mask_intersect = mask_intersect,
                                 .r = r, .g = g, .b = b, .alpha = alpha, .bm = bm, .smask = smask };
            const uint64_t work = (uint64_t)(y_max - y_min) * (ne * 64u + (uint64_t)(x_max - x_min) * 4u);
            pgb_parallel_for_all_cpus_work((y_max - y_min + jc.band_h - 1) / jc.band_h, work, joined_scan_band_task, &jc);
        }
        free(heap);
        return;
    }

    /* Adaptive sub-pixel Y sampling (SUB_Y=4 ONLY when sub-pixel-height horizontal features exist,
     * else SUB_Y=2) and tight band partitioning to minimize AET seeding overhead! */
    int bw = x_max - x_min;
    bool use_exact = ((ne >= MANY_EDGES || pairs) && bw <= 65535 && !ring);
    uint64_t rows = 0, cols = 0; /* that the edges go through, all together */
    if (use_exact) { /* sampled scanlines, only where so many edges share each row that walking them would not pay */
        for (size_t ei = 0; ei < ne; ei++) {
            float a = edges[ei].y0 > 0.0f ? edges[ei].y0 : 0.0f, b2 = edges[ei].y1 < (float)H ? edges[ei].y1 : (float)H;
            rows += (uint64_t)(b2 - a) + 1u;
        }
        /* Those of a stroke are resolved one by one, see piled_sweep, unless there are far too many */
        const bool swept = path->piled && !even_odd && rows <= (4u << 20) && rows / (uint64_t)(y_max - y_min) <= 4096u;
        use_exact = pairs || (!swept && crowded_rows(edges, ne, y_min, y_max, rows));
    }
    if (plan && use_exact) {
        plan->need_exact = true;
        if (sub_ne != sub_ne_stk) free(sub_ne);
        free(heap);
        return;
    }
    int nt = nthreads > 0 ? nthreads : 1;
    int sub_y_cnt = 2;
    bool both_ways = false, only_down = false;
    int band_h;
    if (use_exact) {
        size_t short_y = 0, lying = 0;
        double level = 0.0, upright = 0.0; /* how long the edges that lie are, and those that stand */
        for (size_t ei = 0; ei < ne; ei++) {
            const float dy = edges[ei].y1 - edges[ei].y0, dx = fabsf(edges[ei].x1 - edges[ei].x0);
            lying += dx > dy;
            if (dx > dy) level += PGB_MIN(dx, (float)W); else upright += dy;
            cols += (uint64_t)PGB_MIN(dx, (float)W) + 1u;
            if (dy < 0.75f && dx > 2.0f * dy) short_y++;
        }
        if (short_y * 100u > ne || lying * 20u > ne) sub_y_cnt = 4; /* that is two each way, see two_ways */
        /* Whole shapes flatter than a pixel can hide between scanlines */
        size_t flat = 0;
        for (size_t si = 0; si < path->subs_len; si++) {
            const pgb_subpath *sp = &path->subs[si];
            float lo = 1e30f, hi = -1e30f;
            for (uint32_t i = 0; i < sp->count; i++) {
                const pgb_pt *q = &path->pts[sp->start + i];
                float dy = (float)ctm.b * q->x + (float)ctm.d * q->y;
                if (dy < lo) lo = dy;
                if (dy > hi) hi = dy;
            }
            if (hi - lo < 0.75f) flat++;
        }
        if (flat * 20u > path->subs_len) sub_y_cnt = 16;
        /* Lines enough to see what is much thinner than a pixel, if that does not take too long: across what they have to see */
        enum { LINES = 32, MOST = 32 << 20 };
        const bool can_turn = !pairs && (uint64_t)W * (uint64_t)H <= (1u << 24) && H <= 65535;
        if (can_turn && level > 19.0 * upright && cols <= MOST) {
            sub_y_cnt = LINES;
            only_down = true;
        } else if (can_turn && 19.0 * level > upright && rows + cols <= MOST) {
            sub_y_cnt = LINES / 2;
            both_ways = true;
        } else if (rows <= MOST) {
            sub_y_cnt = LINES;
        } else if (can_turn && sub_y_cnt == 4 && cols <= 4u * rows + 48000000u) { /* more would cost too much */
            sub_y_cnt = 2;
            both_ways = true;
        }
        if (pairs) { sub_y_cnt = (int)pairs[0].seen; pairs[0].seen = 0.0f; }
        int target_bands = pgb_num_all_cpus() * 3;
        if (target_bands < 8) target_bands = 8;
        if (target_bands > 32) target_bands = 32;
        band_h = ((y_max - y_min) + target_bands - 1) / target_bands;
        if (band_h < 16) band_h = 16;
    } else {
        band_h = (bw <= 512) ? 32 : ((bw <= 8000) ? 16 : 8);
    }
    int n_bands = ((y_max - y_min) + band_h - 1) / band_h;

    uint32_t *g_row_off = NULL;
    uint32_t *g_row_idx = NULL;
    int32_t *g_row_max_y1 = NULL;
    if (use_exact) {
        int y_span = y_max - y_min;
        g_row_off = (uint32_t *)calloc((size_t)(y_span + 1), sizeof(uint32_t));
        g_row_max_y1 = (int32_t *)calloc((size_t)y_span, sizeof(int32_t));
        g_row_idx = (uint32_t *)malloc(ne * sizeof(uint32_t));
        if (g_row_off && g_row_max_y1 && g_row_idx) {
            float fH = (float)H;
            for (size_t ei = 0; ei < ne; ei++) {
                int e_iy0 = (edges[ei].y0 > 0.0f) ? pgb_ifloorf(edges[ei].y0) : 0;
                int e_iy1 = (edges[ei].y1 < fH) ? pgb_iceilf(edges[ei].y1) : H;
                int r = e_iy0 - y_min;
                if (r < 0) r = 0;
                else if (r >= y_span) r = y_span - 1;
                g_row_off[r + 1]++;
                if (e_iy1 > g_row_max_y1[r]) g_row_max_y1[r] = e_iy1;
            }
            for (int r = 1; r <= y_span; r++) g_row_off[r] += g_row_off[r - 1];
            uint32_t *cur = (uint32_t *)malloc((size_t)y_span * sizeof(uint32_t));
            if (cur) {
                memcpy(cur, g_row_off, (size_t)y_span * sizeof(uint32_t));
                for (size_t ei = 0; ei < ne; ei++) {
                    int e_iy0 = (edges[ei].y0 > 0.0f) ? pgb_ifloorf(edges[ei].y0) : 0;
                    int r = e_iy0 - y_min;
                    if (r < 0) r = 0;
                    else if (r >= y_span) r = y_span - 1;
                    g_row_idx[cur[r]++] = (uint32_t)ei;
                }
                free(cur);
            } else {
                use_exact = false;
            }
        } else {
            use_exact = false;
        }
    }

    band_scan_ctx bctx = {
        edges, ne, g_row_off, g_row_idx, g_row_max_y1,
        W, H, x_min, x_max, y_min, y_max, band_h, sub_y_cnt, even_odd,
        surf, out_mask, mask_intersect, r, g, b, alpha, bm, smask, path->simple ? 0 : ne, 0, NULL, 0, NULL, NULL, pairs, false, false
    };
    if (pairs && !use_exact) { /* out of memory */
        pairs[0].seen = -1.0f;
        if (sub_ne != sub_ne_stk) free(sub_ne);
        free(g_row_off);
        free(g_row_idx);
        free(g_row_max_y1);
        free(heap);
        return;
    }
    line_pair *across = NULL, *down = NULL;
    bool drawn_down = false;
    if (use_exact && (both_ways || only_down)) {
        across = both_ways ? (line_pair *)calloc((size_t)W * (size_t)H, sizeof(*across)) : NULL;
        down = (line_pair *)calloc((size_t)W * (size_t)H, sizeof(*down));
        if (down && (across || only_down)) {
            down[0].seen = (float)sub_y_cnt; /* to say how many lines */
            const pgb_mat turned = { ctm.b, ctm.a, ctm.d, ctm.c, ctm.f, ctm.e };
            raster_fill_impl(NULL, NULL, false, H, W, path, turned, even_odd, 0, 0, 0, 1.0f, PGB_BM_NORMAL, NULL, nthreads, 0, W, NULL, down);
            drawn_down = down[0].seen >= 0.0f;
            if (drawn_down) bctx.pairs = across;
        }
    }
    overlap_list over = { NULL, 0, 0, false };
    const bool known = path->piled && !even_odd;
    if (!use_exact && !path->simple && known && dy_sum < LONG_EDGE * (double)ne) { /* to look for overlaps would not pay */
        bctx.piled = true;
        bctx.sign = ctm.a * ctm.d - ctm.b * ctm.c > 0.0 ? -1 : 1;
    } else if (!use_exact && !path->simple) {
        bctx.box = &k_everywhere;
        bctx.n_box = 1;
        bctx.ring = ring;
        bool piles = false;
        if (sub_ne && !ring && path_find_overlaps(path, sub_ne, &bctx.sign, &over, &piles, nt)) {
            double det = ctm.a * ctm.d - ctm.b * ctm.c;
            if (det > 0.0) bctx.sign = -bctx.sign; /* the side on the left of an anticlockwise outline goes down */
            bctx.n_doubt = edges_split(edges, ne, path->subs_len, sub_ne);
            for (size_t i = 0; i < over.n; i++) {
                overlap_box *q = &over.v[i], d = { 1e30f, -1e30f, 1e30f, -1e30f };
                for (int k = 0; k < 4; k++) {
                    double x, y;
                    pgb_mat_apply(ctm, (k & 1) ? q->x1 : q->x0, (k & 2) ? q->y1 : q->y0, &x, &y);
                    d.x0 = PGB_MIN(d.x0, (float)x - 0.01f); d.x1 = PGB_MAX(d.x1, (float)x + 0.01f);
                    d.y0 = PGB_MIN(d.y0, (float)y - 0.01f); d.y1 = PGB_MAX(d.y1, (float)y + 0.01f);
                }
                *q = d;
            }
            if (!over.all) { bctx.box = over.v; bctx.n_box = over.n; }
            piles = piles || known;
        } else {
            piles = known;
        }
        if (known) bctx.sign = ctm.a * ctm.d - ctm.b * ctm.c > 0.0 ? -1 : 1;
        if (piles && !even_odd) { bctx.piled = true; bctx.n_box = 0; }
        /* Only outlines that overlap have edges to cancel: the signed areas of the others do it by themselves */
        const bool few = ne < FEW_EDGES || many;
        size_t left = few ? bctx.n_doubt : cancel_opposite_edges(edges, bctx.n_doubt, NULL, 0);
        left = edges_straighten(edges, left);
        if (left < bctx.n_doubt) {
            memmove(edges + left, edges + bctx.n_doubt, (ne - bctx.n_doubt) * sizeof(rast_edge));
            bctx.ne = ne -= bctx.n_doubt - left;
            bctx.n_doubt = left;
        }
    }
    if (sub_ne != sub_ne_stk) free(sub_ne);
    if (!use_exact) deal_edges(&bctx, n_bands, plan ? plan->room : NULL);
    pgb_parallel_fn task_fn = use_exact ? exact_scan_band_task : band_scan_task;
    if (plan) { /* never exact: see pgb_raster_fill_plan */
        plan->c = bctx;
        plan->boxes = over.v;
        return;
    }
    if (use_exact) {
        const uint64_t exact_work = (uint64_t)ne * 256u + (uint64_t)(y_max - y_min) * (uint64_t)bw * 4u;
        if (!(only_down && drawn_down)) pgb_parallel_for_all_cpus_work(n_bands, exact_work, task_fn, &bctx);
    } else {
        const uint64_t px_wt = ((surf && surf->rgba16 && surf->hi_state == 1) || bm != PGB_BM_NORMAL) ? 4u : 2u;
        const uint64_t scan_work = (uint64_t)(dy_sum + (double)ne) * 20u
                                 + (uint64_t)bctx.n_doubt * 60u
                                 + (uint64_t)(y_max - y_min) * (uint64_t)bw * px_wt;
        pgb_parallel_for_work(n_bands, nt, scan_work, task_fn, &bctx);
    }
    if (drawn_down) {
        two_ways t = { &bctx, across, down };
        pgb_parallel_for_work(y_max - y_min, nt, (uint64_t)(y_max - y_min) * (uint64_t)bw * 4u, two_ways_row, &t);
    }
    free(across);
    free(down);
    free(g_row_off);
    free(g_row_idx);
    free(g_row_max_y1);
    free((void *)bctx.band_edges);
    free((void *)bctx.band_off);
    free(heap);
    free(over.v);
}

static void fill_rows_task(int idx, int wid, void *v) {
    (void)wid;
    const fill_rows_ctx *c = (const fill_rows_ctx *)v;
    const int y0 = c->y0 + idx * FILL_ROWS;
    raster_fill_impl(c->surf, NULL, false, c->surf->w, c->surf->h, c->path, c->ctm, false, c->r, c->g, c->b, c->alpha, c->bm,
                     c->smask, 1, y0, PGB_MIN(y0 + FILL_ROWS, c->y1), NULL, NULL);
}

/* The clip multiplies what a shape covers of a pixel, which is right if the edges of both have nothing to do with each other. But
 * those of a rule go along those of the rectangle it was clipped to, and it would come out twice as thin. Stretching the axis so
 * that what the clip leaves of each pixel fills it makes the product exact, for all that has only upright and level sides */
static double axis_in_clip(double v, double lo, double hi) {
    const double p = floor(v), a = fmax(p, lo), b = fmin(p + 1.0, hi);
    if (!(b > a) || b - a >= 1.0) return v;
    return p + pgb_clampd((v - a) / (b - a), 0.0, 1.0);
}

/* A shape with only upright and level sides within the clip: see axis_in_clip. False if it stays as it is */
static bool path_in_clip(const float *edge, const pgb_path *path, pgb_mat ctm, pgb_path *out) {
    enum { MOST = 1024 };
    if (path->pts_len < 4 || path->pts_len > MOST || path->has_deferred_cubics || path->n_bends || path->keep_curves || path->n_ctl) return false;
    if (!(ctm.b == 0.0 && ctm.c == 0.0) && !(ctm.a == 0.0 && ctm.d == 0.0)) return false;
    bool changed = false;
    for (size_t si = 0; si < path->subs_len; si++) {
        const pgb_pt *const p = path->pts + path->subs[si].start;
        const uint32_t n = path->subs[si].count;
        for (uint32_t i = 0; i < n; i++) {
            const pgb_pt *const q = &p[i + 1 < n ? i + 1 : 0];
            if (p[i].x != q->x && p[i].y != q->y) return false;
            double x, y;
            pgb_mat_apply(ctm, p[i].x, p[i].y, &x, &y);
            if (!isfinite(x) || !isfinite(y)) return false;
            changed |= fabs(axis_in_clip(x, edge[0], edge[2]) - x) > 1e-5 || fabs(axis_in_clip(y, edge[1], edge[3]) - y) > 1e-5;
        }
    }
    if (!changed) return false;
    pgb_path_init(out);
    for (size_t si = 0; si < path->subs_len; si++) {
        for (uint32_t i = 0; i < path->subs[si].count; i++) {
            const pgb_pt *const p = &path->pts[path->subs[si].start + i];
            double x, y;
            pgb_mat_apply(ctm, p->x, p->y, &x, &y);
            x = axis_in_clip(x, edge[0], edge[2]);
            y = axis_in_clip(y, edge[1], edge[3]);
            if (i == 0) pgb_path_moveto(out, x, y); else pgb_path_lineto(out, x, y);
        }
        if (path->subs[si].count) pgb_path_close(out);
    }
    pgb_path_ensure_flat(out);
    out->piled = path->piled && ctm.a * ctm.d - ctm.b * ctm.c > 0.0;
    return true;
}

/* The same for a level or upright line that does not end round. It ends plain, longer or shorter */
static void line_in_clip(const struct pgb_mask_ref *of, double *x0, double *y0, double *x1, double *y1, double *w, int *cap) {
    const float *const edge = of && *cap != 1 && (*x0 == *x1) != (*y0 == *y1) ? pgb_mask_ref_edges(of) : NULL;
    if (!edge) return;
    const bool level = *y0 == *y1;
    double *const at = level ? x0 : y0, *const to = level ? x1 : y1;
    const double mid = level ? *y0 : *x0, more = *cap == 2 ? 0.5 * *w : 0.0;
    const double a = fmin(*at, *to) - more, b = fmax(*at, *to) + more, c = mid - 0.5 * *w, d = mid + 0.5 * *w;
    const int i = level ? 0 : 1, j = 1 - i;
    const double a2 = axis_in_clip(a, edge[i], edge[i + 2]), b2 = axis_in_clip(b, edge[i], edge[i + 2]);
    const double c2 = axis_in_clip(c, edge[j], edge[j + 2]), d2 = axis_in_clip(d, edge[j], edge[j + 2]);
    if (!(b2 > a2) || !(d2 > c2) || fabs(a2 - a) + fabs(b2 - b) + fabs(c2 - c) + fabs(d2 - d) < 1e-5) return;
    *at = a2; *to = b2;
    *w = d2 - c2;
    if (level) *y0 = *y1 = 0.5 * (c2 + d2); else *x0 = *x1 = 0.5 * (c2 + d2);
    *cap = 0;
}

void pgb_raster_fill(pgb_surface *surf, const pgb_path *path, pgb_mat ctm,
                     bool even_odd, float r, float g, float b, float alpha,
                     pgb_blend_mode bm, const uint8_t *smask, int nthreads) {
    const float *const edge = surf->clip_of ? pgb_mask_ref_edges(surf->clip_of) : NULL;
    pgb_path mapped;
    const bool maps = edge && path_in_clip(edge, path, ctm, &mapped);
    if (maps) { path = &mapped; ctm = pgb_mat_ident(); }
    inside_all in;
    int box[4];
    bool rim = false;
    if (surf->inside && surf->clip_of) {
        inside_path_box(surf, path, ctm, 0.0, box);
        rim = inside_take_all(surf, box, nthreads, &in);
    }
    raster_fill_impl(surf, NULL, false, surf->w, surf->h, path, ctm, even_odd,
                     r, g, b, alpha, bm, smask, nthreads, 0, surf->h, NULL, NULL);
    if (rim) inside_give_all(&in, nthreads);
    if (maps) pgb_path_free(&mapped);
}

pgb_fill_plan *pgb_raster_fill_plan(pgb_surface *surf, pgb_clip_state clip, const pgb_path *path, pgb_mat ctm, bool even_odd,
                                    float r, float g, float b, float alpha, pgb_blend_mode bm, const uint8_t *smask, pgb_plan_room *room) {
    pgb_surface s_local = *surf;
    pgb_surf_restore_clip(&s_local, clip);
    s_local.track_dirty = false;
    pgb_fill_plan made = {0};
    made.room = room;
    const float *const edge = clip.of ? pgb_mask_ref_edges(clip.of) : NULL;
    pgb_path mapped;
    const bool maps = edge && path_in_clip(edge, path, ctm, &mapped);
    raster_fill_impl(&s_local, NULL, false, s_local.w, s_local.h, maps ? &mapped : path, maps ? pgb_mat_ident() : ctm, even_odd,
                     r, g, b, alpha, bm, smask, 1, 0, s_local.h, &made, NULL);
    if (maps) pgb_path_free(&mapped);
    if (made.need_exact) return NULL;
    made.c.surf = surf;
    made.clip = clip;
    /* There may be thousands, drawn by other threads: together in few blocks, which serve again */
    const size_t own = made.quick ? sizeof(made) : offsetof(pgb_fill_plan, quick) + sizeof(made.quick);
    const size_t n_boxes = made.boxes && made.c.box == made.boxes ? made.c.n_box : 0, ne = made.quick || made.c.band_off ? 0 : made.c.ne;
    const size_t at_edges = (own + 15u) & ~(size_t)15u, at_boxes = at_edges + ne * sizeof(rast_edge);
    uint8_t *const at = plan_room_take(room, at_boxes + n_boxes * sizeof(overlap_box));
    if (at) {
        if (ne) memcpy(at + at_edges, made.c.edges, ne * sizeof(rast_edge));
        if (n_boxes) made.c.box = memcpy(at + at_boxes, made.boxes, n_boxes * sizeof(overlap_box));
        made.c.edges = (const rast_edge *)(at + at_edges);
    }
    free(made.boxes);
    if (at) memcpy(at, &made, own);
    return (pgb_fill_plan *)at;
}

#include "pgb_over.inc"
#include "pgb_points.inc"

void pgb_raster_fill_rows(const pgb_fill_plan *f, int y0, int y1) {
    const band_scan_ctx *const c = &f->c;
    y0 = PGB_MAX(y0, c->y_min);
    y1 = PGB_MIN(y1, c->y_max);
    if (y0 >= y1) return;
    if (pgb_over_candidate(f)) {
        const over_cut q = over_geometry(f);
        if (q.x0 == q.ix0 && q.x1 == q.ix1 && q.y0 == q.iy0 && q.y1 == q.iy1) {
            for (int y = y0; y < y1; ++y) {
                uint8_t *d = c->surf->rgba + ((size_t)y * c->W + q.x0) * 4u;
                over_span(d, q.x1 - q.x0, over_word(q.solid), q.solid.c[3]);
            }
            return;
        }
    }
    pgb_surface s_local = *c->surf;
    pgb_surf_restore_clip(&s_local, f->clip);
    s_local.track_dirty = false;
    inside_set in;
    const bool rim = inside_take(&s_local, c->x_min, y0, c->x_max, y1, &in);
    if (f->quick) {
        pgb_path path;
        pgb_path_init(&path);
        path.pts = (pgb_pt *)f->pts;
        path.subs = (pgb_subpath *)&f->sub;
        path.pts_len = path.pts_cap = f->sub.count;
        path.subs_len = path.subs_cap = 1;
        path.simple = f->simple;
        path.piled = f->piled;
        raster_fill_impl(&s_local, NULL, false, c->W, c->H, &path, f->ctm, c->even_odd, c->r, c->g, c->b, c->alpha, c->bm, c->smask, 1, y0, y1, NULL, NULL);
    } else {
        band_scan_ctx c_local = *c;
        c_local.surf = &s_local;
        for (int b = (y0 - c_local.y_min) / c_local.band_h; c_local.y_min + b * c_local.band_h < y1; b++) band_scan_rows(&c_local, b, y0, y1);
    }
    if (rim) inside_give(&s_local, &in);
}

void pgb_raster_fill_span(const pgb_fill_plan *f, int *y0, int *y1) {
    *y0 = f->c.y_min;
    *y1 = f->c.y_max;
}

void pgb_raster_clip_mask_mt(const pgb_path *path, pgb_mat ctm, bool even_odd,
                             int w, int h, uint8_t *mask, bool intersect, int nthreads) {
    raster_fill_impl(NULL, mask, intersect, w, h, path, ctm, even_odd,
                     0, 0, 0, 1.0f, PGB_BM_NORMAL, NULL, nthreads > 0 ? nthreads : 1, 0, h, NULL, NULL);
}

void pgb_raster_clip_mask(const pgb_path *path, pgb_mat ctm, bool even_odd,
                          int w, int h, uint8_t *mask, bool intersect) {
    pgb_raster_clip_mask_mt(path, ctm, even_odd, w, h, mask, intersect, 1);
}

/* ============================================================================
 * Analytical Stroke Rasterizer (with Sub-Pixel Dash Duty-Cycle & Fast Lines!)
 * ============================================================================ */

/* Draw a single thick or thin line segment (x0,y0)-(x1,y1) of device width `wpx`
 * using exact analytical distance/coverage (ultra-fast for guiones & abismo!). */
/* Up to this width all the ink of a line goes to one pixel at each step: it is wrong by under 8 levels of 255 */
#define THIN_LINE 0.02

/* How much of a pixel is in a box: its axis goes along (ux, uy) from -ext to len + ext, `along` and `perp` from the pixel's
 * centre to its start. Away from the ends sq_proj_cdf is the same and faster */
static double box_end_area(double along, double perp, double ux, double uy, double half_w, double len, double ext) {
    double px[2][12], py[2][12];
    int n = 4, k = 0;
    for (int i = 0; i < 4; i++) {
        double x = (i == 0 || i == 3) ? -0.5 : 0.5, y = i < 2 ? -0.5 : 0.5;
        px[0][i] = along + x * ux + y * uy;
        py[0][i] = perp - x * uy + y * ux;
    }
    for (int side = 0; side < 4 && n > 0; side++) {
        const double *x = px[k], *y = py[k];
        double *ox = px[k ^ 1], *oy = py[k ^ 1], d[12];
        for (int i = 0; i < n; i++) d[i] = side == 0 ? x[i] + ext : side == 1 ? len + ext - x[i] : side == 2 ? y[i] + half_w : half_w - y[i];
        int m = 0;
        for (int i = 0; i < n; i++) {
            int j = i + 1 == n ? 0 : i + 1;
            if (d[i] >= 0.0) { ox[m] = x[i]; oy[m++] = y[i]; }
            if ((d[i] >= 0.0) != (d[j] >= 0.0)) {
                double t = d[i] / (d[i] - d[j]);
                ox[m] = x[i] + t * (x[j] - x[i]);
                oy[m++] = y[i] + t * (y[j] - y[i]);
            }
        }
        n = m;
        k ^= 1;
    }
    double a = 0.0;
    for (int i = 0; i < n; i++) {
        int j = i + 1 == n ? 0 : i + 1;
        a += px[k][i] * py[k][j] - px[k][j] * py[k][i];
    }
    return 0.5 * fabs(a);
}

/* A line with round ends, rows [by0, by1). Each row of pixels is cut in thin ones, all of the same height and between the
 * top and the bottom of the shape; in each, the shape is a span, whose ends are exact. */
static void draw_capsule_rows(pgb_surface *surf, int by0, int by1, double x0, double y0, double x1, double y1, double r,
                              const float *rgb, float alpha, pgb_blend_mode bm, const uint8_t *smask) {
    const int W = surf->w;
    const double len = hypot(x1 - x0, y1 - y0), ux = (x1 - x0) / len, uy = (y1 - y0) / len;
    enum { CUTS = 16 }; /* the flatter it is, the more a row of pixels has in it */
    const int cuts = len < 1.0 && r < 0.4 ? 4 : fabs(uy) > 0.15 ? 8 : CUTS;
    const double lo = fmin(y0, y1) - r, hi = fmax(y0, y1) + r;
    const uint32_t ink[3] = { pgb_f2u8(rgb[0]), pgb_f2u8(rgb[1]), pgb_f2u8(rgb[2]) };
    const uint32_t ia = pgb_f2u8(alpha);
    const double inv_x = fabs(ux) > 1e-9 ? 1.0 / ux : 0.0, inv_y = fabs(uy) > 1e-9 ? 1.0 / uy : 0.0;
    const double half_x = 0.5 * len * fabs(inv_x), half_y = r * fabs(inv_y);
    const int bx0 = PGB_MAX(pgb_ifloor(fmin(x0, x1) - r), 0), bx1 = PGB_MIN(pgb_iceil(fmax(x0, x1) + r), W);
    if (bx0 >= bx1) return;
    const int iy0 = lo > (double)by0 ? pgb_ifloor(lo) : by0, iy1 = hi < (double)by1 ? pgb_iceil(hi) : by1;
    float cov_stk[256], *cov = cov_stk;
    const double most = fmin(len + 2.0 * r, (double)W) + 4.0;
    if (most > 256.0 && !(cov = (float *)malloc((size_t)most * sizeof(float)))) return;
    for (int y = iy0; y < iy1; y++) {
        const double ya = fmax(lo, (double)y), yb = fmin(hi, (double)y + 1.0), h = (yb - ya) / cuts;
        double a[CUTS], b[CUTS], xa = 1e30, xb = -1e30;
        if (!(h > 0.0)) continue;
        int rcx0 = 0, rcx1 = W;
        const uint8_t *crow_full = pgb_surf_clip_row(surf, y, &rcx0, &rcx1);
        if (surf->clip && !crow_full) continue;
        if (crow_full && bx1 - bx0 <= 8) { /* nothing gets through here? */
            int x = PGB_MAX(bx0, rcx0), xend = PGB_MIN(bx1, rcx1);
            while (x < xend && crow_full[x - rcx0] == 0) x++;
            if (x >= xend) continue;
        }
        for (int k = 0; k < cuts; k++) {
            const double dy = ya + (k + 0.5) * h - y0, dy1 = dy - len * uy;
            double p = 1e30, q = -1e30, t = r * r - dy * dy;
            if (t > 0.0) { t = sqrt(t); p = -t; q = t; }
            t = r * r - dy1 * dy1;
            if (t > 0.0) { t = sqrt(t); p = fmin(p, len * ux - t); q = fmax(q, len * ux + t); }
            /* Between the ends: |x uy - dy ux| <= r and 0 <= x ux + dy uy <= len */
            double e = -1e30, f = 1e30;
            if (inv_y != 0.0) {
                const double m = dy * ux * inv_y;
                e = m - half_y;
                f = m + half_y;
            } else if (fabs(dy) > r) e = 1e30;
            if (inv_x != 0.0) {
                const double m = (0.5 * len - dy * uy) * inv_x;
                e = fmax(e, m - half_x);
                f = fmin(f, m + half_x);
            } else if (dy * uy < 0.0 || dy * uy > len) e = 1e30;
            if (e < f) { p = fmin(p, e); q = fmax(q, f); }
            a[k] = fmax(p + x0, 0.0);
            b[k] = fmin(q + x0, (double)W);
            if (a[k] < b[k]) { xa = fmin(xa, a[k]); xb = fmax(xb, b[k]); }
        }
        if (!(xa < xb)) continue;
        const int ix0 = (int)xa, n = PGB_MIN(pgb_iceil(xb), W) - ix0;
        if (n <= 0 || (double)n > most) continue;
        memset(cov, 0, (size_t)n * sizeof(float));
        for (int k = 0; k < cuts; k++) {
            if (!(a[k] < b[k])) continue;
            const double p = a[k] - ix0, q = b[k] - ix0;
            const int i0 = (int)p, i1 = PGB_MIN((int)q, n - 1);
            if (i0 >= i1) { cov[i0] += (float)(h * (q - p)); continue; }
            cov[i0] += (float)(h * (i0 + 1 - p));
            for (int i = i0 + 1; i < i1; i++) cov[i] += (float)h;
            cov[i1] += (float)(h * (q - i1));
        }
        int i_from = crow_full ? PGB_MAX(0, rcx0 - ix0) : 0;
        int i_to = crow_full ? PGB_MIN(n, rcx1 - ix0) : n;
        uint8_t *dp = surf->rgba + ((size_t)y * (size_t)W + (size_t)(ix0 + i_from)) * 4u;
        const uint8_t *mrow = smask ? smask + (size_t)y * (size_t)W + ix0 : NULL;
        const bool plain = bm == PGB_BM_NORMAL && !mrow;
        for (int i = i_from; i < i_to; i++, dp += 4) {
            float c = fminf(cov[i], 1.0f);
            if (crow_full) c *= (float)crow_full[ix0 + i - rcx0] * (1.0f / 255.0f);
            if (!plain) {
                float eff = c * alpha * (mrow ? (float)mrow[i] * (1.0f / 255.0f) : 1.0f);
                pgb_composite_pixel_premul(dp, pgb_f2u8(rgb[0] * eff), pgb_f2u8(rgb[1] * eff), pgb_f2u8(rgb[2] * eff), pgb_f2u8(eff), bm);
                continue;
            }
            const uint32_t sa = (uint32_t)(c * (float)ia + 0.5f), inv = 255u - sa;
            if (sa == 0) continue;
            for (int k = 0; k < 3; k++) dp[k] = (uint8_t)((ink[k] * sa + dp[k] * inv + 127u) / 255u);
            dp[3] = (uint8_t)(sa + (dp[3] * inv + 127u) / 255u);
        }
    }
    if (cov != cov_stk) free(cov);
}

static inline double sq_proj_cdf(double t, double a, double b, double h);

static void draw_segment_analytic_rows(pgb_surface *surf,
                                       double x0, double y0, double x1, double y1,
                                       double wpx, int line_cap,
                                       float r, float g, float b, float alpha,
                                       pgb_blend_mode bm, const uint8_t *smask,
                                       int clip_y0, int clip_y1) {
    if (!isfinite(x0) || !isfinite(y0) || !isfinite(x1) || !isfinite(y1) || !isfinite(wpx)) return;
    int W = surf->w, H = surf->h;
    if (clip_y0 < 0) clip_y0 = 0;
    if (clip_y1 > H) clip_y1 = H;
    if (clip_y0 >= clip_y1) return;
    if (wpx > (double)(W + H) * 2.0) wpx = (double)(W + H) * 2.0;
    double dx = x1 - x0, dy = y1 - y0;
    double len = hypot(dx, dy);
    if (!isfinite(len)) return;
    if (len < 1e-9) {
        /* ISO 32000-1 §8.4.3.3: zero-length subpath paints a filled circle of diameter wpx ONLY for round cap (1 J) */
        if (line_cap != 1) return;
        double rad = 0.5 * wpx;
        double rad2 = rad * rad;
        int ix0 = pgb_ifloor(x0 - rad); if (ix0 < 0) ix0 = 0;
        int ix1 = pgb_iceil(x0 + rad);  if (ix1 > W) ix1 = W;
        int iy0 = pgb_ifloor(y0 - rad); if (iy0 < clip_y0) iy0 = clip_y0;
        int iy1 = pgb_iceil(y0 + rad);  if (iy1 > clip_y1) iy1 = clip_y1;
        if (surf->clip) {
            int cx0_b, cy0_b, cx1_b, cy1_b;
            pgb_surf_clip_bounds(surf, &cx0_b, &cy0_b, &cx1_b, &cy1_b);
            if (cx0_b > ix0) ix0 = cx0_b;
            if (cy0_b > iy0) iy0 = cy0_b;
            if (cx1_b < ix1) ix1 = cx1_b;
            if (cy1_b < iy1) iy1 = cy1_b;
        }
        if (ix0 >= ix1 || iy0 >= iy1) return;
        for (int py = iy0; py < iy1; py++) {
            uint8_t *drow = surf->rgba + (size_t)py * (size_t)W * 4u;
            int rcx0 = 0, rcx1 = W;
            const uint8_t *crow = pgb_surf_clip_row(surf, py, &rcx0, &rcx1);
            if (surf->clip && !crow) continue;
            const uint8_t *srow = smask ? (smask + (size_t)py * (size_t)W) : NULL;
            for (int px = ix0; px < ix1; px++) {
                int hits = 0;
                for (int sy = 0; sy < 4; sy++) {
                    double qy = (double)py + ((double)sy + 0.5) * 0.25 - y0;
                    double qy2 = qy * qy;
                    for (int sx = 0; sx < 4; sx++) {
                        double qx = (double)px + ((double)sx + 0.5) * 0.25 - x0;
                        if (qx * qx + qy2 <= rad2) hits++;
                    }
                }
                if (hits == 0) continue;
                float eff = alpha * ((float)hits * (1.0f / 16.0f));
                if (crow) eff *= crow[px - rcx0] * (1.0f / 255.0f);
                if (srow) eff *= srow[px] * (1.0f / 255.0f);
                uint8_t sa = pgb_f2u8(eff);
                if (sa > 0) {
                    pgb_composite_pixel_premul(drow + px * 4, pgb_f2u8(r * eff), pgb_f2u8(g * eff),
                                               pgb_f2u8(b * eff), sa, bm);
                }
            }
        }
        return;
    }

    double half_w = 0.5 * wpx;
    double pad = (line_cap == 2 ? half_w * M_SQRT2 : half_w) + 1.5; /* a square end reaches further at its corners */
    double fx0 = fmin(x0, x1) - pad, fx1 = fmax(x0, x1) + pad;
    double fy0 = fmin(y0, y1) - pad, fy1 = fmax(y0, y1) + pad;
    if (fx1 <= 0.0 || fx0 >= (double)W || fy1 <= (double)clip_y0 || fy0 >= (double)clip_y1) return;
    int ix0 = (fx0 > 0.0) ? pgb_ifloor(fx0) : 0;
    int ix1 = (fx1 < (double)W) ? pgb_iceil(fx1) : W;
    int iy0 = (fy0 > (double)clip_y0) ? pgb_ifloor(fy0) : clip_y0;
    int iy1 = (fy1 < (double)clip_y1) ? pgb_iceil(fy1) : clip_y1;
    if (iy0 < clip_y0) iy0 = clip_y0;
    if (iy1 > clip_y1) iy1 = clip_y1;
    if (ix0 >= ix1 || iy0 >= iy1) return;

    /* Fast path for thin sub-pixel segments (wpx < 1.0, e.g., abismo grids & small borders!) */
    if (wpx < THIN_LINE) {
        /* Clip segment parametrically to [-1, W+1] x [-1, H+1] so huge coordinates never hang DDA */
        double t0 = 0.0, t1 = 1.0;
        if (fabs(dx) > 1e-12) {
            double tx0 = (-1.0 - x0) / dx, tx1 = ((double)W + 1.0 - x0) / dx;
            if (tx0 > tx1) { double tmp = tx0; tx0 = tx1; tx1 = tmp; }
            if (tx0 > t0) t0 = tx0;
            if (tx1 < t1) t1 = tx1;
        } else if (x0 < -1.0 || x0 > (double)W + 1.0) return;
        if (fabs(dy) > 1e-12) {
            double ty0 = (-1.0 - y0) / dy, ty1 = ((double)H + 1.0 - y0) / dy;
            if (ty0 > ty1) { double tmp = ty0; ty0 = ty1; ty1 = tmp; }
            if (ty0 > t0) t0 = ty0;
            if (ty1 < t1) t1 = ty1;
        } else if (y0 < -1.0 || y0 > (double)H + 1.0) return;
        if (t0 >= t1) return;
        double cx0 = x0 + t0 * dx, cy0 = y0 + t0 * dy;
        double cdx = (t1 - t0) * dx, cdy = (t1 - t0) * dy;
        double clen = hypot(cdx, cdy);
        double steps = ceil(fmax(fabs(cdx), fabs(cdy)));
        if (steps < 1.0) steps = 1.0;
        if (steps > (double)(W + H) * 4.0) steps = (double)(W + H) * 4.0;
        double step_len = clen / steps;
        double seg_cov = step_len * wpx;
        if (seg_cov > 1.0) seg_cov = 1.0;
        double sx = cdx / steps, sy = cdy / steps;
        double cx = cx0 + 0.5 * sx, cy = cy0 + 0.5 * sy;
        int nsteps = (int)steps;
        for (int i = 0; i < nsteps; i++, cx += sx, cy += sy) {
            int ix = pgb_ifloor(cx), iy = pgb_ifloor(cy);
            if ((unsigned)ix < (unsigned)W && iy >= clip_y0 && iy < clip_y1) {
                float eff = (float)(seg_cov * alpha);
                if (surf->clip) eff *= pgb_surf_clip_px(surf, ix, iy) * (1.0f / 255.0f);
                if (smask) eff *= smask[(size_t)iy * (size_t)W + (size_t)ix] * (1.0f / 255.0f);
                blend_unpremul_cov(surf->rgba + ((size_t)iy * (size_t)W + (size_t)ix) * 4u,
                                   r, g, b, eff, bm);
            }
        }
        return;
    }

    /* Exact analytical rotated-box coverage for thick segments (crushes guiones!) */
    if (line_cap == 1) {
        const float rgb[3] = { r, g, b };
        draw_capsule_rows(surf, iy0, iy1, x0, y0, x1, y1, half_w, rgb, alpha, bm, smask);
        return;
    }
    double ux = dx / len, uy = dy / len;
    double nx = -uy, ny = ux;
    double cap_ext = (line_cap == 2) ? half_w : 0.0;
    const double a_n = fmax(fabs(ux), fabs(uy)), b_n = fmin(fabs(ux), fabs(uy)), r_half = 0.5 * (a_n + b_n);
    bool fast_norm = (bm == PGB_BM_NORMAL && !surf->clip && !smask);
    uint32_t cr_u8 = (uint32_t)(r * 255.0f + 0.5f);
    uint32_t cg_u8 = (uint32_t)(g * 255.0f + 0.5f);
    uint32_t cb_u8 = (uint32_t)(b * 255.0f + 0.5f);
    uint32_t base_a = (uint32_t)(alpha * 255.0f + 0.5f);
    uint32_t base_inv = 255u - base_a;
    uint32_t base_sr = (cr_u8 * base_a + 127u) / 255u;
    uint32_t base_sg = (cg_u8 * base_a + 127u) / 255u;
    uint32_t base_sb = (cb_u8 * base_a + 127u) / 255u;

    /* Tight y-range for nearly horizontal lines or clipped segments! */
    double inv_nx = fabs(nx) > 0.05 ? (1.0 / nx) : 0.0;

    for (int y = iy0; y < iy1; y++) {
        double py = (double)y + 0.5 - y0;
        int rx0 = ix0, rx1 = ix1;
        if (inv_nx != 0.0) {
            double c_val = -ny * py;
            double bound = half_w + 0.85;
            double xa = (c_val - bound) * inv_nx + x0;
            double xb = (c_val + bound) * inv_nx + x0;
            if (xa > xb) { double t = xa; xa = xb; xb = t; }
            int nxa = pgb_ifloor(xa); if (nxa > rx0) rx0 = nxa;
            int nxb = pgb_iceil(xb);  if (nxb < rx1) rx1 = nxb;
        }
        if (rx0 >= rx1) continue;

        uint8_t *drow = surf->rgba + (size_t)y * (size_t)W * 4u;

        if (fast_norm) {
            double px0 = (double)rx0 + 0.5 - x0;
            double along = px0 * ux + py * uy;
            double perp_s = px0 * nx + py * ny;
            const double hw_in = half_w - r_half, hw_out = half_w + r_half;
            for (int x = rx0; x < rx1; x++, along += ux, perp_s += nx) {
                double ap = fabs(perp_s);
                if (ap >= hw_out) continue;
                if (along <= -cap_ext - r_half || along >= len + cap_ext + r_half) continue;
                uint8_t *dp = drow + x * 4;
                if (ap <= hw_in && along >= -cap_ext + r_half && along <= len + cap_ext - r_half) {
                    /* Interior pixel: 100% coverage -> zero float math, pure integer blend! */
                    dp[0] = (uint8_t)(base_sr + ((dp[0] * base_inv + 127u) / 255u));
                    dp[1] = (uint8_t)(base_sg + ((dp[1] * base_inv + 127u) / 255u));
                    dp[2] = (uint8_t)(base_sb + ((dp[2] * base_inv + 127u) / 255u));
                    dp[3] = (uint8_t)(base_a  + ((dp[3] * base_inv + 127u) / 255u));
                } else {
                    double cov = fmin(along + cap_ext, len + cap_ext - along) < r_half
                                     ? box_end_area(along, perp_s, ux, uy, half_w, len, cap_ext)
                                     : sq_proj_cdf(half_w - perp_s, a_n, b_n, r_half) - sq_proj_cdf(-half_w - perp_s, a_n, b_n, r_half);
                    uint32_t sa = (uint32_t)(cov * alpha * 255.0 + 0.5);
                    if (sa == 0) continue;
                    uint32_t inv = 255u - sa;
                    dp[0] = (uint8_t)(((cr_u8 * sa + 127u) / 255u) + ((dp[0] * inv + 127u) / 255u));
                    dp[1] = (uint8_t)(((cg_u8 * sa + 127u) / 255u) + ((dp[1] * inv + 127u) / 255u));
                    dp[2] = (uint8_t)(((cb_u8 * sa + 127u) / 255u) + ((dp[2] * inv + 127u) / 255u));
                    dp[3] = (uint8_t)(sa + ((dp[3] * inv + 127u) / 255u));
                }
            }
            continue;
        }

        int rcx0 = 0, rcx1 = W;
        const uint8_t *crow = pgb_surf_clip_row(surf, y, &rcx0, &rcx1);
        if (surf->clip && !crow) continue;
        const uint8_t *mrow = smask ? (smask + (size_t)y * (size_t)W) : NULL;
        int sx0 = crow ? PGB_MAX(rx0, rcx0) : rx0;
        int sx1 = crow ? PGB_MIN(rx1, rcx1) : rx1;

        for (int x = sx0; x < sx1; x++) {
            double px = (double)x + 0.5 - x0;
            double along = px * ux + py * uy;
            double perp  = px * nx + py * ny;

            if (fabs(perp) >= half_w + 0.71 || along <= -cap_ext - 0.71 || along >= len + cap_ext + 0.71) continue;
            float cov = (float)(fmin(along + cap_ext, len + cap_ext - along) < r_half
                                    ? box_end_area(along, perp, ux, uy, half_w, len, cap_ext)
                                    : sq_proj_cdf(half_w - perp, a_n, b_n, r_half) - sq_proj_cdf(-half_w - perp, a_n, b_n, r_half));
            if (cov <= 1e-5f) continue;
            float eff = cov * alpha;
            if (crow) eff *= crow[x - rcx0] * (1.0f / 255.0f);
            if (mrow) eff *= mrow[x] * (1.0f / 255.0f);
            blend_unpremul_cov(drow + x * 4, r, g, b, eff, bm);
        }
    }
}

static void draw_segment_analytic(pgb_surface *surf,
                                  double x0, double y0, double x1, double y1,
                                  double wpx, int line_cap,
                                  float r, float g, float b, float alpha,
                                  pgb_blend_mode bm, const uint8_t *smask) {
    line_in_clip(surf->clip_of, &x0, &y0, &x1, &y1, &wpx, &line_cap);
    draw_segment_analytic_rows(surf, x0, y0, x1, y1, wpx, line_cap, r, g, b, alpha, bm, smask, 0, surf->h);
}

/* Parallel horizontal-band batch stroke rasterizer (crushes guiones AND abismo block grids!) */
typedef struct stroke_batch_ctx {
    pgb_surface *surf;
    const pgb_stroke_seg *segs;
    size_t n_segs;
    int x_min, x_max;
    int y_min, y_max;
    int n_bands;
    const uint8_t *flushed;
    uint16_t *fine;
} stroke_batch_ctx;

/* Exact projected unit-square CDF for R = a*U + b*V (U,V ~ Uniform[-0.5,0.5], a >= b >= 0).
 * Gives exact clipped square area inside [-hw, +hw] in 8 FLOPs! */
static inline double sq_proj_cdf(double t, double a, double b, double h) {
    if (t <= -h) return 0.0;
    if (t >= h) return 1.0;
    double z = h - fabs(t);
    double p;
    if (b <= 1e-9 * a) {
        p = z / a;
    } else if (z <= b) {
        p = (z * z) / (2.0 * a * b);
    } else {
        p = (z - 0.5 * b) / a;
    }
    return (t < 0.0) ? p : (1.0 - p);
}

/* A hairline is sampled n times, at c0 + i * step in y: the samples that can fall in rows [b0, b1). The samples are the
 * ones of the whole line, so the picture does not depend on how many bands, that is cores, share it */
static inline void band_samples(double c0, double step, int n, double b0, double b1, int *i0, int *i1) {
    *i0 = 0;
    *i1 = n;
    if (fabs(step) < 1e-9) return;
    double a = (b0 - c0) / step, b = (b1 - c0) / step;
    if (a > b) { double t = a; a = b; b = t; }
    if (a > 1.0) *i0 = a - 1.0 < (double)n ? (int)(a - 1.0) : n;
    if (b + 2.0 < (double)n) *i1 = b + 2.0 > 0.0 ? (int)(b + 2.0) : 0;
}

static void stroke_batch_band_task(int bidx, int wid, void *v) {
    (void)wid;
    stroke_batch_ctx *c = (stroke_batch_ctx *)v;
    int W = c->surf->w, H = c->surf->h;
    int span = c->y_max - c->y_min;
    int by0 = c->y_min + (bidx * span) / c->n_bands;
    int by1 = c->y_min + ((bidx + 1) * span) / c->n_bands;
    if (by0 >= by1) return;

    const pgb_stroke_seg *segs = c->segs;
    size_t ns = c->n_segs;
    uint8_t *rgba = c->surf->rgba;

    for (size_t k = 0; k < ns; k++) {
        const pgb_stroke_seg *s = &segs[k];
        if (s->maxy < (float)by0 || s->miny >= (float)by1) continue;
        double x0 = s->x0, y0 = s->y0, x1 = s->x1, y1 = s->y1;
        if (!isfinite(x0) || !isfinite(y0) || !isfinite(x1) || !isfinite(y1) || !isfinite(s->wpx)) continue;
        double dx = x1 - x0, dy = y1 - y0;
        double len = hypot(dx, dy);
        if (!isfinite(len) || len < 1e-9) continue;

        double wpx = s->wpx;
        if (wpx > (double)(W + H) * 2.0) wpx = (double)(W + H) * 2.0;
        if (wpx < THIN_LINE) {
            /* Fast sub-pixel segment clipped to the surface */
            double tmin = 0.0, tmax = 1.0;
            if (fabs(dy) > 1e-7) {
                double ta = -y0 / dy, tb = ((double)H - y0) / dy;
                if (ta > tb) { double tmp = ta; ta = tb; tb = tmp; }
                if (ta > tmin) tmin = ta;
                if (tb < tmax) tmax = tb;
                if (tmin >= tmax) continue;
            }
            if (fabs(dx) > 1e-7) {
                double ta = (-1.0 - x0) / dx, tb = ((double)W + 1.0 - x0) / dx;
                if (ta > tb) { double tmp = ta; ta = tb; tb = tmp; }
                if (ta > tmin) tmin = ta;
                if (tb < tmax) tmax = tb;
                if (tmin >= tmax) continue;
            } else if (x0 < -1.0 || x0 > (double)W + 1.0) continue;
            double cx0 = x0 + dx * tmin, cy0 = y0 + dy * tmin;
            double cx1 = x0 + dx * tmax, cy1 = y0 + dy * tmax;
            double cdx = cx1 - cx0, cdy = cy1 - cy0;
            double clen = hypot(cdx, cdy);
            double steps = ceil(fmax(fabs(cdx), fabs(cdy)));
            if (steps < 1.0) steps = 1.0;
            double seg_cov = (clen / steps) * wpx;
            if (seg_cov > 1.0) seg_cov = 1.0;
            uint32_t sa = (uint32_t)(seg_cov * (double)s->a + 0.5);
            if (sa == 0) continue;
            uint32_t inv = 255u - sa;
            uint32_t sr = ((uint32_t)s->r * sa + 127u) / 255u;
            uint32_t sg = ((uint32_t)s->g * sa + 127u) / 255u;
            uint32_t sb = ((uint32_t)s->b * sa + 127u) / 255u;
            double sx = cdx / steps, sy = cdy / steps;
            double cx = cx0 + 0.5 * sx, cy = cy0 + 0.5 * sy;
            int i0, i1;
            band_samples(cy, sy, (int)steps, by0, by1, &i0, &i1);
            for (int i = i0; i < i1; i++) {
                int ix = pgb_ifloor(cx + i * sx), iy = pgb_ifloor(cy + i * sy);
                if ((unsigned)ix < (unsigned)W && iy >= by0 && iy < by1) {
                    uint8_t *dp = rgba + ((size_t)iy * (size_t)W + (size_t)ix) * 4u;
                    dp[0] = (uint8_t)(sr + ((dp[0] * inv + 127u) / 255u));
                    dp[1] = (uint8_t)(sg + ((dp[1] * inv + 127u) / 255u));
                    dp[2] = (uint8_t)(sb + ((dp[2] * inv + 127u) / 255u));
                    dp[3] = (uint8_t)(sa + ((dp[3] * inv + 127u) / 255u));
                }
            }
            continue;
        }

        /* Thick analytical rotated-box stroke clipped to [by0, by1) */
        double half_w = 0.5 * wpx;
        if (s->cap == 1) {
            const float rgb[3] = { (float)s->r * (1.0f / 255.0f), (float)s->g * (1.0f / 255.0f), (float)s->b * (1.0f / 255.0f) };
            draw_capsule_rows(c->surf, by0, by1, x0, y0, x1, y1, half_w, rgb, (float)s->a * (1.0f / 255.0f), PGB_BM_NORMAL, NULL);
            continue;
        }
        double pad = (s->cap == 2 ? half_w * M_SQRT2 : half_w) + 1.5; /* a square end reaches further at its corners */
        double bx0_f = fmin(x0, x1) - pad, bx1_f = fmax(x0, x1) + pad;
        double by0_f = fmin(y0, y1) - pad, by1_f = fmax(y0, y1) + pad;
        if (bx1_f <= 0.0 || bx0_f >= (double)W || by1_f <= (double)by0 || by0_f >= (double)by1) continue;
        int ix0 = (bx0_f > 0.0) ? pgb_ifloor(bx0_f) : 0;
        int ix1 = (bx1_f < (double)W) ? pgb_iceil(bx1_f) : W;
        int iy0 = (by0_f > (double)by0) ? pgb_ifloor(by0_f) : by0;
        int iy1 = (by1_f < (double)by1) ? pgb_iceil(by1_f) : by1;
        if (ix0 >= ix1 || iy0 >= iy1) continue;

        double ux = dx / len, uy = dy / len;
        double nx = -uy, ny = ux;
        double cap_ext = (s->cap == 2) ? half_w : 0.0;
        double inv_nx = fabs(nx) > 0.05 ? (1.0 / nx) : 0.0;
        double a_n = fabs(nx), b_n = fabs(ny);
        if (a_n < b_n) { double tmp = a_n; a_n = b_n; b_n = tmp; }
        double r_half = 0.5 * (a_n + b_n);
        double hw_in = half_w - r_half, hw_out = half_w + r_half;
        uint32_t base_a = s->a, base_inv = 255u - base_a;
        uint32_t base_sr = ((uint32_t)s->r * base_a + 127u) / 255u;
        uint32_t base_sg = ((uint32_t)s->g * base_a + 127u) / 255u;
        uint32_t base_sb = ((uint32_t)s->b * base_a + 127u) / 255u;

        for (int y = iy0; y < iy1; y++) {
            double py = (double)y + 0.5 - y0;
            int rx0 = ix0, rx1 = ix1;
            if (inv_nx != 0.0) {
                double c_val = -ny * py;
                double bound = half_w + 0.85;
                double xa = (c_val - bound) * inv_nx + x0;
                double xb = (c_val + bound) * inv_nx + x0;
                if (xa > xb) { double t = xa; xa = xb; xb = t; }
                int nxa = pgb_ifloor(xa); if (nxa > rx0) rx0 = nxa;
                int nxb = pgb_iceil(xb);  if (nxb < rx1) rx1 = nxb;
            }
            if (rx0 >= rx1) continue;
            uint8_t *drow = rgba + (size_t)y * (size_t)W * 4u;
            int rcx0 = 0, rcx1 = W;
            const uint8_t *crow = pgb_surf_clip_row(c->surf, y, &rcx0, &rcx1);
            if (c->surf->clip && !crow) continue;
            if (crow) {
                if (rcx0 > rx0) rx0 = rcx0;
                if (rcx1 < rx1) rx1 = rcx1;
                if (rx0 >= rx1) continue;
            }
            double px0 = (double)rx0 + 0.5 - x0;
            double along = px0 * ux + py * uy;
            double perp_s = px0 * nx + py * ny;
            /* Fast exact interior span [in_l, in_r) where ALL pixels have 100% coverage! */
            int in_l = rx0, in_r = rx1;
            if (!crow && rx1 - rx0 >= 6 && hw_in > 0.0 && len + 2.0 * cap_ext > 1.0) {
                double lo_x = (double)rx0, hi_x = (double)rx1;
                if (fabs(nx) > 1e-9) {
                    double t0 = (-hw_in - ny * py) / nx + x0 - 0.5;
                    double t1 = ( hw_in - ny * py) / nx + x0 - 0.5;
                    if (t0 > t1) { double tmp = t0; t0 = t1; t1 = tmp; }
                    if (t0 > lo_x) lo_x = t0;
                    if (t1 < hi_x) hi_x = t1;
                } else if (fabs(ny * py) > hw_in) {
                    lo_x = hi_x;
                }
                if (fabs(ux) > 1e-9) {
                    double a0 = (-cap_ext + r_half - uy * py) / ux + x0 - 0.5;
                    double a1 = (len + cap_ext - r_half - uy * py) / ux + x0 - 0.5;
                    if (a0 > a1) { double tmp = a0; a0 = a1; a1 = tmp; }
                    if (a0 > lo_x) lo_x = a0;
                    if (a1 < hi_x) hi_x = a1;
                } else {
                    double av = uy * py;
                    if (av < -cap_ext + r_half || av > len + cap_ext - r_half) lo_x = hi_x;
                }
                in_l = pgb_iceil(lo_x);
                in_r = pgb_ifloor(hi_x) + 1;
                if (in_l < rx0) in_l = rx0;
                if (in_r > rx1) in_r = rx1;
                if (in_l > in_r) in_l = in_r = rx0;
            } else {
                in_l = in_r = rx0;
            }

            /* Left boundary pixels [rx0, in_l) */
            for (int x = rx0; x < in_l; x++, along += ux, perp_s += nx) {
                double ap = fabs(perp_s);
                if (ap >= hw_out) continue;
                if (along <= -cap_ext - r_half || along >= len + cap_ext + r_half) continue;
                uint8_t *dp = drow + x * 4;
                if (ap <= hw_in && along >= -cap_ext + r_half && along <= len + cap_ext - r_half) {
                    uint32_t t0 = dp[0] * base_inv + 128u; dp[0] = (uint8_t)(base_sr + ((t0 + (t0 >> 8)) >> 8));
                    uint32_t t1 = dp[1] * base_inv + 128u; dp[1] = (uint8_t)(base_sg + ((t1 + (t1 >> 8)) >> 8));
                    uint32_t t2 = dp[2] * base_inv + 128u; dp[2] = (uint8_t)(base_sb + ((t2 + (t2 >> 8)) >> 8));
                    uint32_t t3 = dp[3] * base_inv + 128u; dp[3] = (uint8_t)(base_a  + ((t3 + (t3 >> 8)) >> 8));
                } else {
                    double cp = sq_proj_cdf(half_w - perp_s, a_n, b_n, r_half) -
                                sq_proj_cdf(-half_w - perp_s, a_n, b_n, r_half);
                    double cov = fmin(along + cap_ext, len + cap_ext - along) < r_half ? box_end_area(along, perp_s, ux, uy, half_w, len, cap_ext) : cp;
                    uint32_t sa = (uint32_t)(cov * (double)base_a + 0.5);
                    if (sa == 0) continue;
                    uint32_t inv = 255u - sa;
                    uint32_t r0 = (uint32_t)s->r * sa + 128u, d0 = dp[0] * inv + 128u;
                    uint32_t r1 = (uint32_t)s->g * sa + 128u, d1 = dp[1] * inv + 128u;
                    uint32_t r2 = (uint32_t)s->b * sa + 128u, d2 = dp[2] * inv + 128u;
                    uint32_t d3 = dp[3] * inv + 128u;
                    dp[0] = (uint8_t)(((r0 + (r0 >> 8)) >> 8) + ((d0 + (d0 >> 8)) >> 8));
                    dp[1] = (uint8_t)(((r1 + (r1 >> 8)) >> 8) + ((d1 + (d1 >> 8)) >> 8));
                    dp[2] = (uint8_t)(((r2 + (r2 >> 8)) >> 8) + ((d2 + (d2 >> 8)) >> 8));
                    dp[3] = (uint8_t)(sa + ((d3 + (d3 >> 8)) >> 8));
                }
            }

            /* 100% coverage interior span [in_l, in_r): NEON 16-px & 8-px exact div255 blend! */
            int x = in_l;
#if PGB_ARM64
            if (in_r - x >= 8) {
                uint8x8_t vinv = vdup_n_u8((uint8_t)base_inv);
                uint8x16_t vsr = vdupq_n_u8((uint8_t)base_sr);
                uint8x16_t vsg = vdupq_n_u8((uint8_t)base_sg);
                uint8x16_t vsb = vdupq_n_u8((uint8_t)base_sb);
                uint8x16_t vsa = vdupq_n_u8((uint8_t)base_a);
                uint16x8_t v128 = vdupq_n_u16(128u);
                #define NEON_DIV255_BLEND16(chan, vs) do { \
                    uint16x8_t lo_ = vaddq_u16(vmull_u8(vget_low_u8(chan), vinv), v128); \
                    uint16x8_t hi_ = vaddq_u16(vmull_u8(vget_high_u8(chan), vinv), v128); \
                    lo_ = vshrq_n_u16(vaddq_u16(lo_, vshrq_n_u16(lo_, 8)), 8); \
                    hi_ = vshrq_n_u16(vaddq_u16(hi_, vshrq_n_u16(hi_, 8)), 8); \
                    (chan) = vaddq_u8((vs), vcombine_u8(vmovn_u16(lo_), vmovn_u16(hi_))); \
                } while (0)
                #define NEON_DIV255_BLEND8(chan, vs) do { \
                    uint16x8_t t_ = vaddq_u16(vmull_u8((chan), vinv), v128); \
                    t_ = vshrq_n_u16(vaddq_u16(t_, vshrq_n_u16(t_, 8)), 8); \
                    (chan) = vadd_u8(vget_low_u8(vs), vmovn_u16(t_)); \
                } while (0)
                for (; x + 16 <= in_r; x += 16) {
                    uint8x16x4_t px = vld4q_u8(drow + x * 4);
                    NEON_DIV255_BLEND16(px.val[0], vsr);
                    NEON_DIV255_BLEND16(px.val[1], vsg);
                    NEON_DIV255_BLEND16(px.val[2], vsb);
                    NEON_DIV255_BLEND16(px.val[3], vsa);
                    vst4q_u8(drow + x * 4, px);
                }
                if (x + 8 <= in_r) {
                    uint8x8x4_t px = vld4_u8(drow + x * 4);
                    NEON_DIV255_BLEND8(px.val[0], vsr);
                    NEON_DIV255_BLEND8(px.val[1], vsg);
                    NEON_DIV255_BLEND8(px.val[2], vsb);
                    NEON_DIV255_BLEND8(px.val[3], vsa);
                    vst4_u8(drow + x * 4, px);
                    x += 8;
                }
                #undef NEON_DIV255_BLEND16
                #undef NEON_DIV255_BLEND8
            }
#endif
            for (; x < in_r; x++) {
                uint8_t *dp = drow + x * 4;
                uint32_t t0 = dp[0] * base_inv + 128u; dp[0] = (uint8_t)(base_sr + ((t0 + (t0 >> 8)) >> 8));
                uint32_t t1 = dp[1] * base_inv + 128u; dp[1] = (uint8_t)(base_sg + ((t1 + (t1 >> 8)) >> 8));
                uint32_t t2 = dp[2] * base_inv + 128u; dp[2] = (uint8_t)(base_sb + ((t2 + (t2 >> 8)) >> 8));
                uint32_t t3 = dp[3] * base_inv + 128u; dp[3] = (uint8_t)(base_a  + ((t3 + (t3 >> 8)) >> 8));
            }
            if (in_r > in_l) {
                along  += ux * (double)(in_r - in_l);
                perp_s += nx * (double)(in_r - in_l);
            }

            /* Right boundary pixels [in_r, rx1) (or full row when clipped) */
            for (x = in_r; x < rx1; x++, along += ux, perp_s += nx) {
                uint8_t cv = crow ? crow[x - rcx0] : 255u;
                if (cv == 0u) continue;
                double ap = fabs(perp_s);
                if (ap >= hw_out) continue;
                if (along <= -cap_ext - r_half || along >= len + cap_ext + r_half) continue;
                uint8_t *dp = drow + x * 4;
                if (cv == 255u && ap <= hw_in && along >= -cap_ext + r_half && along <= len + cap_ext - r_half) {
                    uint32_t t0 = dp[0] * base_inv + 128u; dp[0] = (uint8_t)(base_sr + ((t0 + (t0 >> 8)) >> 8));
                    uint32_t t1 = dp[1] * base_inv + 128u; dp[1] = (uint8_t)(base_sg + ((t1 + (t1 >> 8)) >> 8));
                    uint32_t t2 = dp[2] * base_inv + 128u; dp[2] = (uint8_t)(base_sb + ((t2 + (t2 >> 8)) >> 8));
                    uint32_t t3 = dp[3] * base_inv + 128u; dp[3] = (uint8_t)(base_a  + ((t3 + (t3 >> 8)) >> 8));
                } else {
                    double cov;
                    if (ap <= hw_in && along >= -cap_ext + r_half && along <= len + cap_ext - r_half) {
                        cov = 1.0;
                    } else {
                        double cp = sq_proj_cdf(half_w - perp_s, a_n, b_n, r_half) -
                                    sq_proj_cdf(-half_w - perp_s, a_n, b_n, r_half);
                        cov = fmin(along + cap_ext, len + cap_ext - along) < r_half ? box_end_area(along, perp_s, ux, uy, half_w, len, cap_ext) : cp;
                    }
                    if (cv != 255u) cov *= (double)cv * (1.0 / 255.0);
                    uint32_t sa = (uint32_t)(cov * (double)base_a + 0.5);
                    if (sa == 0) continue;
                    uint32_t inv = 255u - sa;
                    uint32_t r0 = (uint32_t)s->r * sa + 128u, d0 = dp[0] * inv + 128u;
                    uint32_t r1 = (uint32_t)s->g * sa + 128u, d1 = dp[1] * inv + 128u;
                    uint32_t r2 = (uint32_t)s->b * sa + 128u, d2 = dp[2] * inv + 128u;
                    uint32_t d3 = dp[3] * inv + 128u;
                    dp[0] = (uint8_t)(((r0 + (r0 >> 8)) >> 8) + ((d0 + (d0 >> 8)) >> 8));
                    dp[1] = (uint8_t)(((r1 + (r1 >> 8)) >> 8) + ((d1 + (d1 >> 8)) >> 8));
                    dp[2] = (uint8_t)(((r2 + (r2 >> 8)) >> 8) + ((d2 + (d2 >> 8)) >> 8));
                    dp[3] = (uint8_t)(sa + ((d3 + (d3 >> 8)) >> 8));
                }
            }
        }
    }
}

/* `a` of the color src, in 1/256, over a pixel. `f`: the pixel in 1/256, if it still rounds to what the page has */
static PGB_ALWAYS_INLINE void ink_over_px(uint8_t *px, uint16_t *f, const float src[4], float a) {
#if defined(__SSE2__)
    const __m128i zero = _mm_setzero_si128(), half = _mm_set1_epi32(128);
    int32_t u;
    memcpy(&u, px, 4);
    const __m128i d = _mm_unpacklo_epi16(_mm_unpacklo_epi8(_mm_cvtsi32_si128(u), zero), zero);
    const __m128i q = _mm_unpacklo_epi16(_mm_loadl_epi64((const __m128i *)f), zero);
    const __m128i same = _mm_cmpeq_epi32(_mm_srli_epi32(_mm_add_epi32(q, half), 8), d);
    const __m128i was = _mm_or_si128(_mm_and_si128(same, q), _mm_andnot_si128(same, _mm_slli_epi32(d, 8)));
    const __m128 sum = _mm_add_ps(_mm_mul_ps(_mm_loadu_ps(src), _mm_set1_ps(a)), _mm_mul_ps(_mm_cvtepi32_ps(was), _mm_set1_ps(1.0f - a)));
    const __m128i r = _mm_cvttps_epi32(_mm_add_ps(sum, _mm_set1_ps(0.5f)));
    /* The low halves: they go past what a signed pack takes */
    _mm_storel_epi64((__m128i *)f, _mm_shuffle_epi32(_mm_shufflehi_epi16(_mm_shufflelo_epi16(r, 0x08), 0x08), 0x08));
    const __m128i p = _mm_packs_epi32(_mm_srli_epi32(_mm_add_epi32(r, half), 8), zero);
    u = _mm_cvtsi128_si32(_mm_packus_epi16(p, zero));
    memcpy(px, &u, 4);
#elif PGB_ARM64
    uint32_t u;
    memcpy(&u, px, 4);
    const uint32x4_t d = vmovl_u16(vget_low_u16(vmovl_u8(vcreate_u8(u))));
    const uint32x4_t q = vmovl_u16(vld1_u16(f));
    const uint32x4_t was = vbslq_u32(vceqq_u32(vrshrq_n_u32(q, 8), d), q, vshlq_n_u32(d, 8));
    const float32x4_t sum = vaddq_f32(vmulq_n_f32(vld1q_f32(src), a), vmulq_n_f32(vcvtq_f32_u32(was), 1.0f - a));
    const uint32x4_t r = vcvtq_u32_f32(vaddq_f32(sum, vdupq_n_f32(0.5f)));
    vst1_u16(f, vmovn_u32(r));
    const uint16x4_t p = vmovn_u32(vrshrq_n_u32(r, 8));
    u = vget_lane_u32(vreinterpret_u32_u8(vmovn_u16(vcombine_u16(p, p))), 0);
    memcpy(px, &u, 4);
#else
    for (int k = 0; k < 4; k++) {
        const uint32_t was = (f[k] + 128u) >> 8 == px[k] ? f[k] : (uint32_t)px[k] << 8;
        const uint32_t r = (uint32_t)(src[k] * a + (float)was * (1.0f - a) + 0.5f);
        f[k] = (uint16_t)r;
        px[k] = (uint8_t)((r + 128u) >> 8);
    }
#endif
}

/* Conflation-free band accumulator for same-color abutting/overlapping micro-dashed thick strokes
 * (eliminates seam alpha-holes between adjacent strips while preserving exact src_over on overlaps!). */
static void stroke_batch_microdash_band_task(int bidx, int wid, void *v) {
    (void)wid;
    stroke_batch_ctx *c = (stroke_batch_ctx *)v;
    int W = c->surf->w, H = c->surf->h;
    int rx_min = c->x_min, rx_max = c->x_max, rw = rx_max - rx_min;
    int span = c->y_max - c->y_min;
    int by0 = c->y_min + (bidx * span) / c->n_bands;
    int by1 = c->y_min + ((bidx + 1) * span) / c->n_bands;
    int bh = by1 - by0;
    if (bh <= 0 || rw <= 0) return;

    size_t npx = (size_t)bh * (size_t)rw;
    float *geo = (float *)malloc(npx * sizeof(float));
    float *ink = (float *)malloc(npx * sizeof(float));
    if (!geo || !ink) { free(geo); free(ink); stroke_batch_band_task(bidx, wid, v); return; }
    memset(geo, 0, npx * sizeof(float)); /* not calloc: its pages would be read before they are written, and then moved */
    memset(ink, 0, npx * sizeof(float));

    const pgb_stroke_seg *segs = c->segs;
    const uint8_t *flushed = c->flushed;
    size_t ns = c->n_segs;
    for (size_t k = 0; k < ns; k++) {
        const pgb_stroke_seg *s = &segs[k];
        if (s->maxy < (float)by0 || s->miny >= (float)by1) continue;
        double x0 = s->x0, y0 = s->y0, x1 = s->x1, y1 = s->y1;
        if (!isfinite(x0) || !isfinite(y0) || !isfinite(x1) || !isfinite(y1) || !isfinite(s->wpx)) continue;
        double dx = x1 - x0, dy = y1 - y0;
        double len = hypot(dx, dy);
        if (!isfinite(len) || len < 1e-9) continue;

        double wpx = s->wpx;
        if (wpx > (double)(W + H) * 2.0) wpx = (double)(W + H) * 2.0;
        double half_w = 0.5 * wpx;
        double pad = (s->cap == 2 ? half_w * M_SQRT2 : half_w) + 1.5; /* a square end reaches further at its corners */
        double bx0_f = fmin(x0, x1) - pad, bx1_f = fmax(x0, x1) + pad;
        double by0_f = fmin(y0, y1) - pad, by1_f = fmax(y0, y1) + pad;
        if (bx1_f <= (double)rx_min || bx0_f >= (double)rx_max || by1_f <= (double)by0 || by0_f >= (double)by1) continue;
        int ix0 = (bx0_f > (double)rx_min) ? pgb_ifloor(bx0_f) : rx_min;
        int ix1 = (bx1_f < (double)rx_max) ? pgb_iceil(bx1_f) : rx_max;
        int iy0 = (by0_f > (double)by0) ? pgb_ifloor(by0_f) : by0;
        int iy1 = (by1_f < (double)by1) ? pgb_iceil(by1_f) : by1;
        if (ix0 >= ix1 || iy0 >= iy1) continue;

        double ux = dx / len, uy = dy / len;
        double nx = -uy, ny = ux;
        double cap_ext = (s->cap == 2) ? half_w : 0.0;
        double inv_nx = fabs(nx) > 0.05 ? (1.0 / nx) : 0.0;
        double a_n = fabs(nx), b_n = fabs(ny);
        if (a_n < b_n) { double tmp = a_n; a_n = b_n; b_n = tmp; }
        double r_half = 0.5 * (a_n + b_n);
        double hw_in = half_w - r_half, hw_out = half_w + r_half;
        float duty = s->alpha_f;
        uint8_t sseq = s->batch_seq;

        for (int y = iy0; y < iy1; y++) {
            double py = (double)y + 0.5 - y0;
            int rx0 = ix0, rx1 = ix1;
            if (inv_nx != 0.0) {
                double c_val = -ny * py;
                double bound = half_w + 0.85;
                double xa = (c_val - bound) * inv_nx + x0;
                double xb = (c_val + bound) * inv_nx + x0;
                if (xa > xb) { double t = xa; xa = xb; xb = t; }
                int nxa = pgb_ifloor(xa); if (nxa > rx0) rx0 = nxa;
                int nxb = pgb_iceil(xb);  if (nxb < rx1) rx1 = nxb;
            }
            if (rx0 >= rx1) continue;

            float *grow = geo + (size_t)(y - by0) * (size_t)rw - rx_min;
            float *irow = ink + (size_t)(y - by0) * (size_t)rw - rx_min;
            const uint8_t *frow = flushed ? (flushed + (size_t)y * (size_t)W) : NULL;
            double px0 = (double)rx0 + 0.5 - x0;
            double along = px0 * ux + py * uy;
            double perp_s = px0 * nx + py * ny;

            /* Fast exact interior span [in_l, in_r) where ALL pixels have 100% geometric coverage (q = 1.0)! */
            int in_l = rx0, in_r = rx1;
            if (rx1 - rx0 >= 6 && hw_in > 0.0 && len + 2.0 * cap_ext > 1.0) {
                double lo_x = (double)rx0, hi_x = (double)rx1;
                if (fabs(nx) > 1e-9) {
                    double t0 = (-hw_in - ny * py) / nx + x0 - 0.5;
                    double t1 = ( hw_in - ny * py) / nx + x0 - 0.5;
                    if (t0 > t1) { double tmp = t0; t0 = t1; t1 = tmp; }
                    if (t0 > lo_x) lo_x = t0;
                    if (t1 < hi_x) hi_x = t1;
                } else if (fabs(ny * py) > hw_in) {
                    lo_x = hi_x;
                }
                if (fabs(ux) > 1e-9) {
                    double a0 = (-cap_ext + r_half - uy * py) / ux + x0 - 0.5;
                    double a1 = (len + cap_ext - r_half - uy * py) / ux + x0 - 0.5;
                    if (a0 > a1) { double tmp = a0; a0 = a1; a1 = tmp; }
                    if (a0 > lo_x) lo_x = a0;
                    if (a1 < hi_x) hi_x = a1;
                } else {
                    double av = uy * py;
                    if (av < -cap_ext + r_half || av > len + cap_ext - r_half) lo_x = hi_x;
                }
                in_l = pgb_iceil(lo_x);
                in_r = pgb_ifloor(hi_x) + 1;
                if (in_l < rx0) in_l = rx0;
                if (in_r > rx1) in_r = rx1;
                if (in_l > in_r) in_l = in_r = rx0;
            } else {
                in_l = in_r = rx0;
            }

            for (int x = rx0; x < in_l; x++, along += ux, perp_s += nx) {
                if (frow && frow[x] > sseq) continue;
                double ap = fabs(perp_s);
                if (ap >= hw_out) continue;
                if (along <= -cap_ext - r_half || along >= len + cap_ext + r_half) continue;
                float q;
                if (ap <= hw_in && along >= -cap_ext + r_half && along <= len + cap_ext - r_half) {
                    q = 1.0f;
                } else {
                    double cp = sq_proj_cdf(half_w - perp_s, a_n, b_n, r_half) -
                                sq_proj_cdf(-half_w - perp_s, a_n, b_n, r_half);
                    q = (float)(fmin(along + cap_ext, len + cap_ext - along) < r_half ? box_end_area(along, perp_s, ux, uy, half_w, len, cap_ext) : cp);
                    if (q <= 1e-6f) continue;
                    if (q > 1.0f) q = 1.0f;
                }
                float g_cur = grow[x];
                if (PGB_LIKELY(g_cur == 0.0f)) {
                    grow[x] = q;
                    irow[x] = q * duty;
                } else {
                    float a_cur = irow[x];
                    float g_rem = 1.0f - g_cur;
                    float q_free = (g_rem > 0.0f) ? (q < g_rem ? q : g_rem) : 0.0f;
                    float q_ov = q - q_free;
                    a_cur += q_free * duty;
                    if (q_ov > 1e-6f) a_cur += q_ov * duty * (1.0f - a_cur);
                    grow[x] = (g_cur + q > 1.0f) ? 1.0f : (g_cur + q);
                    irow[x] = a_cur;
                }
            }
            for (int x = in_l; x < in_r; x++) {
                if (frow && frow[x] > sseq) continue;
                float g_cur = grow[x];
                if (PGB_LIKELY(g_cur == 0.0f)) {
                    grow[x] = 1.0f;
                    irow[x] = duty;
                } else {
                    float a_cur = irow[x];
                    float q_free = 1.0f - g_cur;
                    float q_ov = g_cur;
                    a_cur += q_free * duty;
                    if (q_ov > 1e-6f) a_cur += q_ov * duty * (1.0f - a_cur);
                    grow[x] = 1.0f;
                    irow[x] = a_cur;
                }
            }
            if (in_r > in_l) {
                along  += ux * (double)(in_r - in_l);
                perp_s += nx * (double)(in_r - in_l);
            }
            for (int x = in_r; x < rx1; x++, along += ux, perp_s += nx) {
                if (frow && frow[x] > sseq) continue;
                double ap = fabs(perp_s);
                if (ap >= hw_out) continue;
                if (along <= -cap_ext - r_half || along >= len + cap_ext + r_half) continue;
                float q;
                if (ap <= hw_in && along >= -cap_ext + r_half && along <= len + cap_ext - r_half) {
                    q = 1.0f;
                } else {
                    double cp = sq_proj_cdf(half_w - perp_s, a_n, b_n, r_half) -
                                sq_proj_cdf(-half_w - perp_s, a_n, b_n, r_half);
                    q = (float)(fmin(along + cap_ext, len + cap_ext - along) < r_half ? box_end_area(along, perp_s, ux, uy, half_w, len, cap_ext) : cp);
                    if (q <= 1e-6f) continue;
                    if (q > 1.0f) q = 1.0f;
                }
                float g_cur = grow[x];
                if (PGB_LIKELY(g_cur == 0.0f)) {
                    grow[x] = q;
                    irow[x] = q * duty;
                } else {
                    float a_cur = irow[x];
                    float g_rem = 1.0f - g_cur;
                    float q_free = (g_rem > 0.0f) ? (q < g_rem ? q : g_rem) : 0.0f;
                    float q_ov = q - q_free;
                    a_cur += q_free * duty;
                    if (q_ov > 1e-6f) a_cur += q_ov * duty * (1.0f - a_cur);
                    grow[x] = (g_cur + q > 1.0f) ? 1.0f : (g_cur + q);
                    irow[x] = a_cur;
                }
            }
        }
    }

    const float src[4] = { segs[0].fr * 256.0f, segs[0].fg * 256.0f, segs[0].fb * 256.0f, 255.0f * 256.0f };
    uint16_t *fine = c->fine, none[4] = { 0 };
    uint8_t *rgba = c->surf->rgba;
    const uint8_t *clip = c->surf->clip;
    for (int y = by0; y < by1; y++) {
        const float *irow = ink + (size_t)(y - by0) * (size_t)rw - rx_min;
        uint8_t *drow = rgba + (size_t)y * (size_t)W * 4u;
        int rcx0 = 0, rcx1 = W;
        const uint8_t *crow = pgb_surf_clip_row(c->surf, y, &rcx0, &rcx1);
        if (clip && !crow) continue;
        int sx0 = crow ? PGB_MAX(rx_min, rcx0) : rx_min;
        int sx1 = crow ? PGB_MIN(rx_max, rcx1) : rx_max;
        if (fine && sx0 < sx1) pgb_own_pages(fine + ((size_t)y * (size_t)W + (size_t)sx0) * 4u, (size_t)(sx1 - sx0) * 4u * sizeof(uint16_t));
        for (int x = sx0; x < sx1; x++) {
            float a = irow[x];
            if (a <= 1e-6f) continue;
            if (a > 1.0f) a = 1.0f;
            if (crow) {
                uint8_t cv = crow[x - rcx0];
                if (cv == 0u) continue;
                if (cv != 255u) a *= (float)cv * (1.0f / 255.0f);
            }
            ink_over_px(drow + x * 4, fine ? fine + ((size_t)y * (size_t)W + (size_t)x) * 4u : none, src, a);
        }
    }
    free(geo);
    free(ink);
}

static bool segs_take(const pgb_surface *surf, const pgb_stroke_seg *segs, size_t n, int y0, int y1, inside_set *in) {
    float x0 = (float)surf->w, x1 = 0.0f;
    for (size_t i = 0; i < n; i++) {
        const pgb_stroke_seg *const s = &segs[i];
        x0 = PGB_MIN(x0, (float)PGB_MIN(s->x0, s->x1) - s->wpx);
        x1 = PGB_MAX(x1, (float)PGB_MAX(s->x0, s->x1) + s->wpx);
    }
    return inside_take(surf, (int)PGB_MAX(x0 - 2.0f, 0.0f), y0, (int)PGB_MIN(x1 + 3.0f, (float)surf->w), y1, in);
}

void pgb_raster_stroke_batch_ex(pgb_surface *surf, const pgb_stroke_seg *segs, size_t n_segs,
                                int bx0, int by0, int bx1, int by1, const uint8_t *flushed,
                                uint16_t **fine, int nthreads) {
    if (n_segs == 0) return;
    int W = surf->w, H = surf->h;
    if (bx0 < 0) bx0 = 0;
    if (by0 < 0) by0 = 0;
    if (bx1 > W) bx1 = W;
    if (by1 > H) by1 = H;
    if (bx0 >= bx1 || by0 >= by1) return;
    float fmin_y = (float)by1, fmax_y = (float)by0;
    bool all_same_microdash = ((n_segs >= 2 || flushed != NULL || bx0 > 0 || bx1 < W || by0 > 0 || by1 < H) &&
                               segs[0].is_micro_dash && segs[0].wpx >= 1.0f);
    float r0 = segs[0].fr, g0 = segs[0].fg, b0 = segs[0].fb;
    for (size_t i = 0; i < n_segs; i++) {
        if (segs[i].miny < fmin_y) fmin_y = segs[i].miny;
        if (segs[i].maxy > fmax_y) fmax_y = segs[i].maxy;
        if (all_same_microdash && i > 0) {
            if (!segs[i].is_micro_dash || segs[i].wpx < 1.0f ||
                segs[i].fr != r0 || segs[i].fg != g0 || segs[i].fb != b0) {
                all_same_microdash = false;
            }
        }
    }
    int y_min = (fmin_y > (float)by0) ? pgb_ifloorf(fmin_y) : by0;
    int y_max = (fmax_y < (float)by1) ? pgb_iceilf(fmax_y) : by1;
    if (y_min >= y_max) return;
    pgb_surface_mark_dirty(surf, bx0, y_min, bx1, y_max);
    int span = y_max - y_min;
    int nbands = nthreads > 1 ? nthreads : 1;
    if (nbands > 16) nbands = 16;
    if (nbands > span) nbands = span;
    if (all_same_microdash && fine && !*fine) *fine = (uint16_t *)calloc((size_t)W * (size_t)H, 4u * sizeof(uint16_t));
    inside_set in;
    const bool rim = !flushed && surf->inside && surf->clip_of && segs_take(surf, segs, n_segs, y_min, y_max, &in);
    stroke_batch_ctx ctx = { surf, segs, n_segs, bx0, bx1, y_min, y_max, nbands, flushed, all_same_microdash && fine ? *fine : NULL };
    pgb_parallel_fn fn = all_same_microdash ? stroke_batch_microdash_band_task : stroke_batch_band_task;
    const uint64_t sb_work = (uint64_t)n_segs * 200u + (uint64_t)span * (uint64_t)(bx1 - bx0);
    if (nbands <= 1 || n_segs < 8 || !pgb_parallel_worth(sb_work, nthreads)) {
        ctx.n_bands = 1;
        fn(0, 0, &ctx);
    } else {
        pgb_parallel_for_work(nbands, nthreads, sb_work, fn, &ctx);
    }
    if (rim) inside_give(surf, &in);
}

bool pgb_stroke_segs_apart(const pgb_stroke_seg *segs, size_t n) {
    for (size_t i = 0; i < n; i++) if (segs[i].is_micro_dash) return false; /* they are added up */
    return true;
}

void pgb_raster_stroke_segs_rows(const pgb_surface *surf, pgb_clip_state clip, const pgb_stroke_seg *segs, size_t n, int y0, int y1) {
    pgb_surface s_local = *surf;
    s_local.track_dirty = false;
    pgb_surf_restore_clip(&s_local, clip);
    inside_set in;
    const bool rim = surf->inside && clip.of && segs_take(&s_local, segs, n, y0, y1, &in);
    stroke_batch_ctx ctx = { &s_local, segs, n, 0, surf->w, y0, y1, 1, NULL, NULL };
    stroke_batch_band_task(0, 0, &ctx);
    if (rim) inside_give(&s_local, &in);
}

void pgb_raster_stroke_batch(pgb_surface *surf, const pgb_stroke_seg *segs, size_t n_segs, int nthreads) {
    pgb_raster_stroke_batch_ex(surf, segs, n_segs, 0, 0, surf->w, surf->h, NULL, NULL, nthreads);
}

/* Hairlines by the thousand (the outlines of a whole map in one path). A stroke that thin covers, in each pixel, its length
 * there times its width, so the lengths are added up, in fixed point so the threads do not matter, and painted once. Where
 * strokes lie on one another the sum counts them twice, so it only stands if no pixel gathers more than HAIR_MOST: then
 * whatever it gets wrong is under seven levels of 255. With more than that, up to HAIR_FULL, what lines cover together is
 * worked out, see hair_once. Otherwise the caller resolves the outlines. */
#define HAIR_MOST 0.025
#define HAIR_FULL 0.125 /* the lines that cross there share S * S / 2 at most, which is two levels */
#define HAIR_WIDEST 0.0625
#define HAIR_ONE 1048576.0f

typedef struct hair_ctx {
    pgb_surface *surf;
    const pgb_path *path;
    float ma, mb, mc, md, me, mf;
    uint32_t *len; /* one plane of W * rows for each task */
    int rows, n_tasks;
    uint32_t most;
    int over;
    float width, r, g, b, alpha;
    pgb_blend_mode bm;
    const uint8_t *smask;
    atomic_size_t taken; /* subpaths */
    bool measured, butt;
} hair_ctx;

static inline void hair_add(uint32_t *at, float len) {
    uint32_t v = *at + (uint32_t)(len * HAIR_ONE + 0.5f);
    *at = v < *at ? UINT32_MAX : v;
}

/* Lengths of the segment in the pixels it crosses; both ends are within the plane */
static void hair_walk(uint32_t *plane, int W, int H, float x0, float y0, float x1, float y1) {
    const float dx = x1 - x0, dy = y1 - y0, len = sqrtf(dx * dx + dy * dy);
    int ix = (int)x0, iy = (int)y0, ex = (int)x1, ey = (int)y1;
    if (ix == ex && iy == ey) {
        if (ix < W && iy < H) hair_add(plane + (size_t)iy * (size_t)W + (size_t)ix, len);
        return;
    }
    const int sx = dx > 0.0f ? 1 : -1, sy = dy > 0.0f ? 1 : -1;
    const float ax = dx != 0.0f ? 1.0f / fabsf(dx) : 0.0f, ay = dy != 0.0f ? 1.0f / fabsf(dy) : 0.0f;
    const float fx = sx > 0 ? (float)(ix + 1) - x0 : x0 - (float)ix, fy = sy > 0 ? (float)(iy + 1) - y0 : y0 - (float)iy;
    int nx = abs(ex - ix), ny = abs(ey - iy), kx = 0, ky = 0;
    float t = 0.0f;
    for (;;) {
        float tx = kx < nx ? (fx + (float)kx) * ax : 2.0f, ty = ky < ny ? (fy + (float)ky) * ay : 2.0f;
        float u = tx < ty ? tx : ty;
        if (u > 1.0f) u = 1.0f;
        if (u > t && ix < W && iy < H) hair_add(plane + (size_t)iy * (size_t)W + (size_t)ix, (u - t) * len);
        if (u > t) t = u;
        if (kx == nx && ky == ny) return;
        if (tx < ty) { ix += sx; kx++; } else { iy += sy; ky++; }
    }
}

static bool hair_clip(float *x0, float *y0, float *x1, float *y1, float W, float H) {
    if (!isfinite(*x0) || !isfinite(*y0) || !isfinite(*x1) || !isfinite(*y1)) return false;
    const float dx = *x1 - *x0, dy = *y1 - *y0;
    const float p[4] = { -dx, dx, -dy, dy }, q[4] = { *x0, W - *x0, *y0, H - *y0 };
    float a = 0.0f, b = 1.0f;
    for (int i = 0; i < 4; i++) {
        if (p[i] == 0.0f) {
            if (q[i] < 0.0f) return false;
        } else {
            float t = q[i] / p[i];
            if (p[i] < 0.0f) { if (t > a) a = t; } else if (t < b) b = t;
        }
    }
    if (!(a < b)) return false;
    const float ox = *x0, oy = *y0;
    if (b < 1.0f) { *x1 = pgb_clampf(ox + dx * b, 0.0f, W); *y1 = pgb_clampf(oy + dy * b, 0.0f, H); }
    if (a > 0.0f) { *x0 = pgb_clampf(ox + dx * a, 0.0f, W); *y0 = pgb_clampf(oy + dy * a, 0.0f, H); }
    return true;
}

static void hair_length_task(int idx, int wid, void *v) {
    (void)wid;
    hair_ctx *c = (hair_ctx *)v;
    const pgb_path *path = c->path;
    const int W = c->surf->w, H = c->rows;
    const float fw = (float)W, fh = (float)H;
    uint32_t *plane = c->len + (size_t)idx * (size_t)W * (size_t)H;
    memset(plane, 0, (size_t)W * (size_t)H * sizeof(*plane));
    /* In small pieces, each to whoever is free: some parts of a path have many more segments, or longer, than others */
    enum { PIECE = 1024 };
    size_t si = 0, s1 = 0;
    for (;; si++) {
        if (si == s1) {
            si = atomic_fetch_add_explicit(&c->taken, PIECE, memory_order_relaxed);
            if (si >= path->subs_len) break;
            s1 = PGB_MIN(si + PIECE, path->subs_len);
        }
        const pgb_subpath *sp = &path->subs[si];
        if (sp->count < 2) continue;
        const pgb_pt *p = path->pts + sp->start;
        const uint32_t n = sp->count;
        uint32_t k = sp->closed ? 0 : 1, prev = sp->closed ? n - 1 : 0;
        float x0 = c->ma * p[prev].x + c->mc * p[prev].y + c->me, y0 = c->mb * p[prev].x + c->md * p[prev].y + c->mf;
        for (; k < n; k++) {
            const float x1 = c->ma * p[k].x + c->mc * p[k].y + c->me, y1 = c->mb * p[k].x + c->md * p[k].y + c->mf;
            float ax = x0, ay = y0, bx = x1, by = y1;
            x0 = x1;
            y0 = y1;
            if (PGB_UNLIKELY(!(ax >= 0.0f && ay >= 0.0f && bx >= 0.0f && by >= 0.0f && ax <= fw && bx <= fw && ay <= fh && by <= fh)) &&
                !hair_clip(&ax, &ay, &bx, &by, fw, fh)) continue;
            hair_walk(plane, W, H, ax, ay, bx, by);
        }
    }
}

static void hair_paint_task(int idx, int wid, void *v) {
    (void)wid;
    hair_ctx *c = (hair_ctx *)v;
    pgb_surface *surf = c->surf;
    const size_t W = (size_t)surf->w, plane = W * (size_t)c->rows;
    const int a = idx * 64, b = a + 64 < c->rows ? a + 64 : c->rows;
    /* Where no pixel can have too much, each band is painted as soon as it is added up: there is nothing to go back on */
    const bool measure = !c->measured, paint = c->measured || c->most == UINT32_MAX;
    if (measure) { /* all the planes into the first one */
        uint32_t *sum = c->len, most = 0;
        for (size_t i = (size_t)a * W; i < (size_t)b * W; i++) {
            uint32_t t = sum[i];
            for (int k = 1; k < c->n_tasks; k++) {
                uint32_t u = t + sum[plane * (size_t)k + i];
                t = u < t ? UINT32_MAX : u;
            }
            sum[i] = t;
            if (t > most) most = t;
        }
        if (most > c->most) __atomic_store_n(&c->over, 1, __ATOMIC_RELAXED);
    }
    if (!paint) return;
    for (int y = a; y < b; y++) {
        const size_t row = (size_t)y * W;
        const uint32_t *len = c->len + (size_t)y * W;
        int rcx0 = 0, rcx1 = (int)W;
        const uint8_t *crow = pgb_surf_clip_row(surf, y, &rcx0, &rcx1);
        if (surf->clip && !crow) continue;
        for (size_t x = (size_t)rcx0; x < (size_t)rcx1; x++) {
            if (!len[x]) continue;
            float eff = PGB_MIN((float)len[x] * (c->width / HAIR_ONE), 1.0f) * c->alpha;
            if (crow) eff *= crow[x - (size_t)rcx0] * (1.0f / 255.0f);
            if (c->smask) eff *= c->smask[row + x] * (1.0f / 255.0f);
            uint8_t sa = pgb_f2u8(eff);
            if (sa) pgb_composite_pixel_premul(surf->rgba + (row + x) * 4u, pgb_f2u8(c->r * eff), pgb_f2u8(c->g * eff), pgb_f2u8(c->b * eff), sa, c->bm);
        }
    }
}

#include "pgb_hairs.inc"

static bool raster_hairlines(pgb_surface *surf, const pgb_path *path, pgb_mat ctm, double width, bool butt,
                             float r, float g, float b, float alpha, pgb_blend_mode bm, const uint8_t *smask, int nthreads, pgb_room *room) {
    if (!(width > 0.0) || width > HAIR_WIDEST || path->subs_len < 4096) return false;
    const size_t area = (size_t)surf->w * (size_t)surf->h;
    int n = nthreads < 1 ? 1 : nthreads > 16 ? 16 : nthreads;
    while (n > 0 && area * (size_t)n > ((size_t)1 << 26)) n--;
    if (n == 0) return false;
    const size_t bytes = area * (size_t)n * sizeof(uint32_t);
    if (room->cap < bytes) {
        free(room->p); /* nothing in it is needed any more */
        room->p = malloc(bytes);
        room->cap = room->p ? bytes : 0;
        if (!room->p) return false;
    }
    hair_ctx c = { surf, path, (float)ctm.a, (float)ctm.b, (float)ctm.c, (float)ctm.d, (float)ctm.e, (float)ctm.f,
                   (uint32_t *)room->p, surf->h, n, 0, 0, (float)width, r, g, b, alpha, bm, smask, 0, false, butt };
    c.most = (uint32_t)fmin(HAIR_MOST / width * (double)HAIR_ONE, 4294967294.0);
    const int bands = (surf->h + 63) / 64;
    if (width <= HAIR_MOST) {
        pgb_parallel_for(n, nthreads, hair_length_task, &c);
        pgb_parallel_for(bands, nthreads, hair_paint_task, &c);
    } else {
        c.over = 1;
    }
    if (c.over && hair_once(&c, nthreads)) {
        c.over = 0;
        c.n_tasks = 1;
        c.most = (uint32_t)fmin(HAIR_FULL / width * (double)HAIR_ONE, 4294967294.0);
        pgb_parallel_for(bands, nthreads, hair_paint_task, &c);
    }
    if (!c.over) {
        c.measured = true;
        pgb_parallel_for(bands, nthreads, hair_paint_task, &c);
    }
    return !c.over;
}

bool pgb_raster_hairlines(pgb_surface *surf, const pgb_path *path, pgb_mat ctm, double width, bool butt,
                          float r, float g, float b, float alpha, pgb_blend_mode bm, const uint8_t *smask, int nthreads, pgb_room *room) {
    if (path->subs_len < 4096) return false;
    inside_set in;
    const bool rim = inside_take(surf, 0, 0, surf->w, surf->h, &in);
    const bool done = raster_hairlines(surf, path, ctm, width, butt, r, g, b, alpha, bm, smask, nthreads, room);
    if (rim) inside_give(surf, &in);
    return done;
}

/* Exact 2-moment analytical coverage for straight butt-capped dashed strokes (ISO 32000 §8.4.3.6).
 * Integrates (a*s + b) * d(s + phi) over convex clipped pixel cross-sections in O(1) per interval
 * regardless of dash period count, using origin-shifted floor division for zero float cancellation! */
typedef struct pgb_dash_moments {
    double T;
    double I0, I1;
    double *on_u, *on_v; /* where each dash starts and ends */
    double *s0, *s1;     /* ink and its moment before it */
    int n_on;
} pgb_dash_moments;

/* `room` holds 2 * d_cnt numbers */
static void dash_moments_init(pgb_dash_moments *dm, const double *d_arr, int d_cnt, double *room) {
    const int most = d_cnt / 2;
    dm->on_u = room;
    dm->on_v = room + most;
    dm->s0 = room + 2 * most;
    dm->s1 = room + 3 * most;
    dm->T = 0.0;
    dm->I0 = 0.0;
    dm->I1 = 0.0;
    dm->n_on = 0;
    double pos = 0.0;
    for (int i = 0; i < d_cnt; i++) {
        double len = d_arr[i] > 0.0 ? PGB_MIN(d_arr[i], 1e100) : 0.0; /* longer than all drawings, and its square is a number too */
        if ((i & 1) == 0 && len > 0.0) {
            double u = pos, v = pos + len;
            dm->on_u[dm->n_on] = u;
            dm->on_v[dm->n_on] = v;
            dm->s0[dm->n_on] = dm->I0;
            dm->s1[dm->n_on] = dm->I1;
            dm->n_on++;
            dm->I0 += len;
            dm->I1 += 0.5 * (v * v - u * u);
        }
        pos += len;
    }
    dm->T = pos;
}

static inline void dash_eval_moments(const pgb_dash_moments *dm, double s,
                                     double *out_d0, double *out_d1) {
    double T = dm->T;
    double q = floor(s / T);
    double r = s - q * T;
    if (r < 0.0) { r += T; q -= 1.0; }
    double d0r = 0.0, d1r = 0.0;
    int k = 0;
    if (dm->n_on > 8) { /* the last dash that starts before r */
        int a = 0, b = dm->n_on;
        while (a < b) {
            int m = (a + b) / 2;
            if (dm->on_u[m] < r) a = m + 1; else b = m;
        }
        k = a > 0 ? a - 1 : 0;
        d0r = dm->s0[k];
        d1r = dm->s1[k];
    }
    for (; k < dm->n_on; k++) {
        double u = dm->on_u[k], v = dm->on_v[k];
        if (r <= u) break;
        double e = r < v ? r : v;
        d0r += (e - u);
        d1r += 0.5 * (e * e - u * u);
    }
    *out_d0 = q * dm->I0 + d0r;
    *out_d1 = q * dm->I1 + 0.5 * T * q * (q - 1.0) * dm->I0 + q * T * d0r + d1r;
}

static int clip_poly_halfplane(const double *in_x, const double *in_y, int n,
                               double *out_x, double *out_y,
                               int axis, double limit, int keep_ge) {
    if (n <= 0) return 0;
    int m = 0;
    for (int i = 0; i < n; i++) {
        int j = (i + 1 == n) ? 0 : (i + 1);
        double x0 = in_x[i], y0 = in_y[i];
        double x1 = in_x[j], y1 = in_y[j];
        double v0 = axis == 0 ? (keep_ge ? x0 - limit : limit - x0) : (keep_ge ? y0 - limit : limit - y0);
        double v1 = axis == 0 ? (keep_ge ? x1 - limit : limit - x1) : (keep_ge ? y1 - limit : limit - y1);
        if (v0 >= 0.0) {
            if (m < 12) { out_x[m] = x0; out_y[m] = y0; m++; }
            if (v1 < 0.0) {
                double t = v0 / (v0 - v1);
                if (m < 12) { out_x[m] = x0 + (x1 - x0) * t; out_y[m] = y0 + (y1 - y0) * t; m++; }
            }
        } else if (v1 >= 0.0) {
            double t = v0 / (v0 - v1);
            if (m < 12) { out_x[m] = x0 + (x1 - x0) * t; out_y[m] = y0 + (y1 - y0) * t; m++; }
        }
    }
    return m;
}

static void draw_dashed_segment_moments(pgb_surface *surf,
                                        double ux0, double uy0, double ux1, double uy1,
                                        double lw, pgb_mat ctm, pgb_mat inv_ctm, double det_abs,
                                        const pgb_dash_moments *dm, double phase,
                                        float r, float g, float b, float alpha,
                                        pgb_blend_mode bm, const uint8_t *smask) {
    double udx = ux1 - ux0, udy = uy1 - uy0;
    double L = hypot(udx, udy);
    if (L < 1e-12 || dm->T <= 0.0) return;
    double ex = udx / L, ey = udy / L;
    double nx = -ey, ny = ex;
    double hw = 0.5 * lw;

    /* Device-space bounding box of the 4 stroke rectangle corners */
    double minx = 1e30, maxx = -1e30, miny = 1e30, maxy = -1e30;
    for (int k = 0; k < 4; k++) {
        double s = (k & 1) ? L : 0.0;
        double rv = (k & 2) ? hw : -hw;
        double dx, dy;
        pgb_mat_apply(ctm, ux0 + s * ex + rv * nx, uy0 + s * ey + rv * ny, &dx, &dy);
        if (dx < minx) minx = dx;
        if (dx > maxx) maxx = dx;
        if (dy < miny) miny = dy;
        if (dy > maxy) maxy = dy;
    }
    if (!(minx < surf->w && miny < surf->h && maxx > 0.0 && maxy > 0.0)) return;
    int ix0 = minx > 0.0 ? pgb_ifloor(minx) : 0, ix1 = maxx < surf->w ? pgb_iceil(maxx) : surf->w;
    int iy0 = miny > 0.0 ? pgb_ifloor(miny) : 0, iy1 = maxy < surf->h ? pgb_iceil(maxy) : surf->h;
    if (ix0 >= ix1 || iy0 >= iy1) return;

    /* Map device unit pixel (x, y) linearly to stroke (s, r) coordinates */
    double ds_dx = inv_ctm.a * ex + inv_ctm.b * ey;
    double ds_dy = inv_ctm.c * ex + inv_ctm.d * ey;
    double dr_dx = inv_ctm.a * nx + inv_ctm.b * ny;
    double dr_dy = inv_ctm.c * nx + inv_ctm.d * ny;
    double s_org = (inv_ctm.e - ux0) * ex + (inv_ctm.f - uy0) * ey;
    double r_org = (inv_ctm.e - ux0) * nx + (inv_ctm.f - uy0) * ny;
    double duty = dm->I0 / dm->T;

    double a_n = fabs(dr_dx), b_n = fabs(dr_dy);
    if (a_n < b_n) { double tmp = a_n; a_n = b_n; b_n = tmp; }
    double r_half = 0.5 * (a_n + b_n);
    double s_half = 0.5 * (fabs(ds_dx) + fabs(ds_dy));
    double inv_dr_dx = (fabs(dr_dx) > 1e-12) ? (1.0 / dr_dx) : 0.0;
    double inv_ds_dx = (fabs(ds_dx) > 1e-12) ? (1.0 / ds_dx) : 0.0;

    /* 2nd-order divergence bound < 1e-8 byte when >10^4 periods span every pixel */
    double dev_period_x = dm->T * hypot(ctm.a, ctm.b);
    double dev_period_y = dm->T * hypot(ctm.c, ctm.d);
    bool duty_exact_ok = (dev_period_x < 1e-4 && dev_period_y < 1e-4 && a_n > 1e-15);
    bool fast_norm = (bm == PGB_BM_NORMAL && !surf->clip && !smask);
    uint32_t cr_u = pgb_f2u8(r), cg_u = pgb_f2u8(g), cb_u = pgb_f2u8(b);
    uint32_t full_sa = (uint32_t)(duty * (double)alpha * 255.0 + 0.5);
    uint32_t full_inv = 255u - full_sa;
    uint32_t full_sr = (cr_u * full_sa + 127u) / 255u;
    uint32_t full_sg = (cg_u * full_sa + 127u) / 255u;
    uint32_t full_sb = (cb_u * full_sa + 127u) / 255u;

    /* Fast-path for exact axis-aligned dashed bands (hoists 1D dash moments out of the 2D pixel loop!) */
    if (fabs(ds_dy) < 1e-12 && fabs(dr_dx) < 1e-12 && !duty_exact_ok &&
        fabs(ds_dx) > 1e-18 && fabs(dr_dy) > 1e-18) {
        double abs_ds = fabs(ds_dx), abs_dr = fabs(dr_dy);
        double inv_abs_ds = 1.0 / abs_ds, inv_abs_dr = 1.0 / abs_dr;
        int rx0 = ix0, rx1 = ix1;
        double s_lo_lim = -s_half - 1e-9, s_hi_lim = L + s_half + 1e-9;
        if (inv_ds_dx != 0.0) {
            double x_a = (s_lo_lim - s_org) * inv_ds_dx - 0.5;
            double x_b = (s_hi_lim - s_org) * inv_ds_dx - 0.5;
            if (x_a > x_b) { double t = x_a; x_a = x_b; x_b = t; }
            int c0 = pgb_ifloor(x_a);
            int c1 = pgb_iceil(x_b) + 1;
            if (c0 > rx0) rx0 = c0;
            if (c1 < rx1) rx1 = c1;
        }
        if (rx0 >= rx1) return;
        int span_x = rx1 - rx0;
        double sc_stk[2048];
        double *sc_arr = (span_x <= 2048) ? sc_stk : (double *)malloc((size_t)span_x * sizeof(double));
        if (sc_arr) {
            double d0_dummy = 0.0, d1_dummy = 0.0;
            for (int x = rx0; x < rx1; x++) {
                double s0 = s_org + (double)x * ds_dx;
                double s1 = s0 + ds_dx;
                if (s0 > s1) { double t = s0; s0 = s1; s1 = t; }
                double u = s0 > 0.0 ? s0 : 0.0;
                double v = s1 < L ? s1 : L;
                double du = v - u;
                if (du <= 1e-12) {
                    sc_arr[x - rx0] = 0.0;
                } else if (du > 1e6 * dm->T) {
                    sc_arr[x - rx0] = du * duty * inv_abs_ds;
                } else {
                    double q0 = floor((u + phase) / dm->T);
                    double shift = q0 * dm->T - phase;
                    double d0u = 0.0, d0v = 0.0;
                    dash_eval_moments(dm, u - shift, &d0u, &d0_dummy);
                    dash_eval_moments(dm, v - shift, &d0v, &d1_dummy);
                    sc_arr[x - rx0] = (d0v - d0u) * inv_abs_ds;
                }
            }
            /* What each channel of a row gets and what it keeps: the same in all the rows that are covered as much */
            uint8_t *const ink = fast_norm ? (uint8_t *)malloc((size_t)span_x * 8u) : NULL;
            uint8_t *const keep = ink ? ink + (size_t)span_x * 4u : NULL;
            const uint32_t solid_sa = (uint32_t)(alpha * 255.0f + 0.5f);
            double ink_cov = -1.0;
            for (int y = iy0; y < iy1; y++) {
                double r0 = r_org + (double)y * dr_dy;
                double r1 = r0 + dr_dy;
                if (r0 > r1) { double t = r0; r0 = r1; r1 = t; }
                double r_ov = (r1 < hw ? r1 : hw) - (r0 > -hw ? r0 : -hw);
                if (r_ov <= 0.0) continue;
                double h_cov = r_ov * inv_abs_dr;
                if (h_cov > 1.0) h_cov = 1.0;
                uint8_t *drow = surf->rgba + (size_t)y * (size_t)surf->w * 4u;
                int rcx0 = 0, rcx1 = surf->w;
                const uint8_t *crow = pgb_surf_clip_row(surf, y, &rcx0, &rcx1);
                if (surf->clip && !crow) continue;
                const uint8_t *mrow = smask ? (smask + (size_t)y * (size_t)surf->w) : NULL;
                bool full_h = (h_cov >= 0.9999);
                int sx0 = crow ? PGB_MAX(rx0, rcx0) : rx0;
                int sx1 = crow ? PGB_MIN(rx1, rcx1) : rx1;
                if (ink) {
                    if (h_cov != ink_cov) {
                        ink_cov = h_cov;
                        for (int k = 0; k < span_x; k++) {
                            const double cov = fmin(h_cov * sc_arr[k], 1.0);
                            const uint32_t sa = sc_arr[k] <= 1e-5 || cov <= 1e-5 ? 0u
                                              : full_h && cov >= 0.9999         ? solid_sa
                                                                                : (uint32_t)(cov * (double)alpha * 255.0 + 0.5);
                            ink[k * 4 + 0] = (uint8_t)((cr_u * sa + 127u) / 255u);
                            ink[k * 4 + 1] = (uint8_t)((cg_u * sa + 127u) / 255u);
                            ink[k * 4 + 2] = (uint8_t)((cb_u * sa + 127u) / 255u);
                            ink[k * 4 + 3] = (uint8_t)sa;
                            memset(keep + k * 4, (int)(255u - sa), 4);
                        }
                    }
                    uint8_t *restrict dp = drow + (size_t)rx0 * 4u;
                    const uint8_t *restrict add = ink, *restrict inv = keep;
                    for (size_t k = 0; k < (size_t)span_x * 4u; k++) {
                        const uint16_t v = (uint16_t)(dp[k] * inv[k] + 128u);
                        dp[k] = (uint8_t)(add[k] + ((uint16_t)(v + (v >> 8)) >> 8));
                    }
                    continue;
                }
                for (int x = sx0; x < sx1; x++) {
                    double s_cov = sc_arr[x - rx0];
                    if (s_cov <= 1e-5) continue;
                    double cov = h_cov * s_cov;
                    if (cov <= 1e-5) continue;
                    if (cov > 1.0) cov = 1.0;
                    float eff = (float)cov * alpha;
                    if (crow) eff *= crow[x - rcx0] * (1.0f / 255.0f);
                    if (mrow) eff *= mrow[x] * (1.0f / 255.0f);
                    blend_unpremul_cov(drow + x * 4, r, g, b, eff, bm);
                }
            }
            free(ink);
            if (sc_arr != sc_stk) free(sc_arr);
            return;
        }
    }

    for (int y = iy0; y < iy1; y++) {
        /* Exact tight per-row [rx0, rx1) from normal interval [-hw-r_half, +hw+r_half] (174x culling!) */
        int rx0 = ix0, rx1 = ix1;
        double yc = (double)y + 0.5;
        double r_row = r_org + yc * dr_dy;
        double r_lim = hw + r_half + 1e-9;
        if (inv_dr_dx != 0.0) {
            double x_a = (-r_lim - r_row) * inv_dr_dx - 0.5;
            double x_b = ( r_lim - r_row) * inv_dr_dx - 0.5;
            if (x_a > x_b) { double t = x_a; x_a = x_b; x_b = t; }
            int c0 = pgb_ifloor(x_a);
            int c1 = pgb_iceil(x_b) + 1;
            if (c0 > rx0) rx0 = c0;
            if (c1 < rx1) rx1 = c1;
        } else {
            if (fabs(r_row) > r_lim) continue;
        }
        double s_row = s_org + yc * ds_dy;
        double s_lo_lim = -s_half - 1e-9, s_hi_lim = L + s_half + 1e-9;
        if (inv_ds_dx != 0.0) {
            double x_a = (s_lo_lim - s_row) * inv_ds_dx - 0.5;
            double x_b = (s_hi_lim - s_row) * inv_ds_dx - 0.5;
            if (x_a > x_b) { double t = x_a; x_a = x_b; x_b = t; }
            int c0 = pgb_ifloor(x_a);
            int c1 = pgb_iceil(x_b) + 1;
            if (c0 > rx0) rx0 = c0;
            if (c1 < rx1) rx1 = c1;
        } else {
            if (s_row < s_lo_lim || s_row > s_hi_lim) continue;
        }
        if (rx0 >= rx1) continue;

        uint8_t *drow = surf->rgba + (size_t)y * (size_t)surf->w * 4u;
        int rcx0 = 0, rcx1 = surf->w;
        const uint8_t *crow = pgb_surf_clip_row(surf, y, &rcx0, &rcx1);
        if (surf->clip && !crow) continue;
        const uint8_t *mrow = smask ? (smask + (size_t)y * (size_t)surf->w) : NULL;
        int sx0 = crow ? PGB_MAX(rx0, rcx0) : rx0;
        int sx1 = crow ? PGB_MIN(rx1, rcx1) : rx1;

        for (int x = sx0; x < sx1; x++) {
            double xc = (double)x + 0.5;
            double rc_val = r_row + xc * dr_dx;
            double sc_val = s_row + xc * ds_dx;
            if (duty_exact_ok && sc_val - s_half >= 0.0 && sc_val + s_half <= L) {
                if (fabs(rc_val) + r_half <= hw) {
                    if (fast_norm) {
                        /* Those like it follow one another: the last is found by halves */
                        int last = x, beyond = sx1;
                        while (beyond - last > 1) {
                            const int mid = last + (beyond - last) / 2;
                            const double mx = (double)mid + 0.5, mr = r_row + mx * dr_dx, ms = s_row + mx * ds_dx;
                            if (ms - s_half >= 0.0 && ms + s_half <= L && fabs(mr) + r_half <= hw) last = mid;
                            else beyond = mid;
                        }
                        if (full_sa > 0) {
                            const uint16_t add[4] = { (uint16_t)full_sr, (uint16_t)full_sg, (uint16_t)full_sb, (uint16_t)full_sa };
                            const uint16_t inv16 = (uint16_t)full_inv;
                            uint8_t *restrict dp = drow + (size_t)x * 4u;
                            const size_t bytes = (size_t)(beyond - x) * 4u;
                            for (size_t i = 0; i < bytes; i++) {
                                const uint16_t v = (uint16_t)(dp[i] * inv16 + 128u);
                                dp[i] = (uint8_t)(add[i & 3u] + ((uint16_t)(v + (v >> 8)) >> 8));
                            }
                        }
                        x = beyond - 1;
                    } else {
                        float eff = (float)duty * alpha;
                        if (crow) eff *= crow[x - rcx0] * (1.0f / 255.0f);
                        if (mrow) eff *= mrow[x] * (1.0f / 255.0f);
                        blend_unpremul_cov(drow + x * 4, r, g, b, eff, bm);
                    }
                    continue;
                }
                double q = sq_proj_cdf(hw - rc_val, a_n, b_n, r_half) -
                           sq_proj_cdf(-hw - rc_val, a_n, b_n, r_half);
                double cov = q * duty;
                if (cov <= 1e-6) continue;
                if (cov > 1.0) cov = 1.0;
                if (fast_norm) {
                    uint32_t sa = (uint32_t)(cov * (double)alpha * 255.0 + 0.5);
                    if (sa > 0) {
                        uint32_t inv = 255u - sa;
                        uint32_t sr = (cr_u * sa + 127u) / 255u;
                        uint32_t sg = (cg_u * sa + 127u) / 255u;
                        uint32_t sb = (cb_u * sa + 127u) / 255u;
                        uint8_t *dp = drow + x * 4;
                        uint32_t t0 = dp[0] * inv + 128u; dp[0] = (uint8_t)(sr + ((t0 + (t0 >> 8)) >> 8));
                        uint32_t t1 = dp[1] * inv + 128u; dp[1] = (uint8_t)(sg + ((t1 + (t1 >> 8)) >> 8));
                        uint32_t t2 = dp[2] * inv + 128u; dp[2] = (uint8_t)(sb + ((t2 + (t2 >> 8)) >> 8));
                        uint32_t t3 = dp[3] * inv + 128u; dp[3] = (uint8_t)(sa + ((t3 + (t3 >> 8)) >> 8));
                    }
                } else {
                    float eff = (float)cov * alpha;
                    if (crow) eff *= crow[x - rcx0] * (1.0f / 255.0f);
                    if (mrow) eff *= mrow[x] * (1.0f / 255.0f);
                    blend_unpremul_cov(drow + x * 4, r, g, b, eff, bm);
                }
                continue;
            }

            double px[12], py[12], tx[12], ty[12];
            double s00 = s_org + x * ds_dx + y * ds_dy;
            double r00 = r_org + x * dr_dx + y * dr_dy;
            px[0] = s00;                 py[0] = r00;
            px[1] = s00 + ds_dx;         py[1] = r00 + dr_dx;
            px[2] = s00 + ds_dx + ds_dy; py[2] = r00 + dr_dx + dr_dy;
            px[3] = s00 + ds_dy;         py[3] = r00 + dr_dy;

            int n = clip_poly_halfplane(px, py, 4, tx, ty, 0, 0.0, 1);
            n = clip_poly_halfplane(tx, ty, n, px, py, 0, L, 0);
            n = clip_poly_halfplane(px, py, n, tx, ty, 1, -hw, 1);
            n = clip_poly_halfplane(tx, ty, n, px, py, 1, hw, 0);
            if (n < 3) continue;

            /* Collect and sort unique s-breakpoints of clipped convex polygon */
            double sb[12];
            int ns = 0;
            for (int i = 0; i < n; i++) sb[ns++] = px[i];
            for (int i = 1; i < ns; i++) {
                double key = sb[i];
                int j = i - 1;
                while (j >= 0 && sb[j] > key) { sb[j + 1] = sb[j]; j--; }
                sb[j + 1] = key;
            }

            double area_on = 0.0;
            for (int m = 0; m + 1 < ns; m++) {
                double u = sb[m], v = sb[m + 1];
                double du = v - u;
                if (du <= 1e-12) continue;
                /* Evaluate exact cross-sectional height h(s) at u and v */
                double h_u = 0.0, h_v = 0.0;
                double lo_u = 1e30, hi_u = -1e30, lo_v = 1e30, hi_v = -1e30;
                double smid = 0.5 * (u + v);
                double lo_m = 1e30, hi_m = -1e30;
                for (int i = 0; i < n; i++) {
                    int j = (i + 1 == n) ? 0 : (i + 1);
                    double x0 = px[i], y0 = py[i], x1 = px[j], y1 = py[j];
                    if (fabs(x1 - x0) <= 1e-12) continue;
                    double xmin = x0 < x1 ? x0 : x1, xmax = x0 > x1 ? x0 : x1;
                    if (smid >= xmin && smid <= xmax) {
                        double inv_dx = 1.0 / (x1 - x0);
                        double ym = y0 + (y1 - y0) * ((smid - x0) * inv_dx);
                        double yu = y0 + (y1 - y0) * ((u - x0) * inv_dx);
                        double yv = y0 + (y1 - y0) * ((v - x0) * inv_dx);
                        if (ym < lo_m) { lo_m = ym; lo_u = yu; lo_v = yv; }
                        if (ym > hi_m) { hi_m = ym; hi_u = yu; hi_v = yv; }
                    }
                }
                if (hi_m <= lo_m) continue;
                h_u = hi_u - lo_u; if (h_u < 0.0) h_u = 0.0;
                h_v = hi_v - lo_v; if (h_v < 0.0) h_v = 0.0;

                if (du > 1e6 * dm->T) {
                    /* >10^6 periods in one pixel: duty-cycle limit is exact to <1e-6! */
                    area_on += 0.5 * (h_u + h_v) * du * duty;
                } else {
                    double a_slope = (h_v - h_u) / du;
                    double b_int = h_u - a_slope * u;
                    double q0 = floor((u + phase) / dm->T);
                    double shift = q0 * dm->T - phase;
                    double up = u - shift, vp = v - shift;
                    double d0u, d1u, d0v, d1v;
                    dash_eval_moments(dm, up, &d0u, &d1u);
                    dash_eval_moments(dm, vp, &d0v, &d1v);
                    area_on += a_slope * (d1v - d1u) + (b_int + a_slope * shift) * (d0v - d0u);
                }
            }

            double cov = det_abs * area_on;
            if (cov <= 1e-5) continue;
            if (cov > 1.0) cov = 1.0;
            float eff = (float)cov * alpha;
            if (crow) eff *= crow[x - rcx0] * (1.0f / 255.0f);
            if (mrow) eff *= mrow[x] * (1.0f / 255.0f);
            blend_unpremul_cov(drow + x * 4, r, g, b, eff, bm);
        }
    }
}

/* Single-object union reduction and parallel band rasterizer for multi-segment moment-dashed strokes.
 * Deduplicates identical subpaths, merges overlapping parallel same-phase strips (exact set union),
 * and evaluates remaining segments in parallel bands with per-row saturation early-out. */
typedef struct mom_seg {
    double ux0, uy0, ux1, uy1;
    double lw, phase;
    double ex, ey, L, s0, rc;
    int64_t qk[5];
    int ix0, iy0, ix1, iy1;
} mom_seg;

static inline double norm_zero_d(double v) { return v == 0.0 ? 0.0 : v; }

static inline uint64_t mom_seg_hash(double ux0, double uy0, double ux1, double uy1, double phase) {
    double a[5] = { norm_zero_d(ux0), norm_zero_d(uy0), norm_zero_d(ux1), norm_zero_d(uy1), norm_zero_d(phase) };
    uint64_t h = 1469598103934665603ULL;
    for (int i = 0; i < 5; i++) {
        uint64_t bits;
        memcpy(&bits, &a[i], sizeof(bits));
        h ^= bits;
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

static int mom_seg_cmp(const void *pa, const void *pb) {
    const mom_seg *a = (const mom_seg *)pa, *b = (const mom_seg *)pb;
    for (int i = 0; i < 5; i++) {
        if (a->qk[i] < b->qk[i]) return -1;
        if (a->qk[i] > b->qk[i]) return 1;
    }
    if (a->rc < b->rc) return -1;
    if (a->rc > b->rc) return 1;
    return 0;
}

static size_t mom_seg_reduce(mom_seg *segs, size_t n) {
    if (n <= 1) return n;
    for (size_t i = 0; i < n; i++) {
        double dx = segs[i].ux1 - segs[i].ux0, dy = segs[i].uy1 - segs[i].uy0;
        double L = hypot(dx, dy);
        double ex = dx / L, ey = dy / L;
        double nx = -ey, ny = ex;
        double s0 = segs[i].ux0 * ex + segs[i].uy0 * ey;
        double rc = segs[i].ux0 * nx + segs[i].uy0 * ny;
        segs[i].ex = ex; segs[i].ey = ey; segs[i].L = L; segs[i].s0 = s0; segs[i].rc = rc;
        double vals[5] = { ex, ey, s0, L, segs[i].phase };
        for (int k = 0; k < 5; k++) {
            double sc = vals[k] * 1e5;
            segs[i].qk[k] = (isfinite(sc) && fabs(sc) < 4e18) ? (int64_t)llround(sc) : 0;
        }
    }
    qsort(segs, n, sizeof(mom_seg), mom_seg_cmp);
    size_t out = 0;
    for (size_t i = 0; i < n; ) {
        mom_seg cur = segs[i++];
        double r_lo = cur.rc - 0.5 * cur.lw;
        double r_hi = cur.rc + 0.5 * cur.lw;
        while (i < n) {
            const mom_seg *nx_s = &segs[i];
            if (fabs(nx_s->ex - cur.ex) > 1e-8 || fabs(nx_s->ey - cur.ey) > 1e-8 ||
                fabs(nx_s->s0 - cur.s0) > 1e-7 * (1.0 + fabs(cur.s0)) ||
                fabs(nx_s->L - cur.L) > 1e-7 * (1.0 + cur.L) ||
                fabs(nx_s->phase - cur.phase) > 1e-8 * (1.0 + fabs(cur.phase))) {
                break;
            }
            double nlo = nx_s->rc - 0.5 * nx_s->lw;
            double nhi = nx_s->rc + 0.5 * nx_s->lw;
            if (nlo > r_hi + 1e-7) break;
            if (nlo < r_lo) r_lo = nlo;
            if (nhi > r_hi) r_hi = nhi;
            i++;
        }
        double new_lw = r_hi - r_lo;
        double r_mid = 0.5 * (r_lo + r_hi);
        cur.lw = new_lw;
        cur.rc = r_mid;
        cur.ux0 = cur.s0 * cur.ex + r_mid * (-cur.ey);
        cur.uy0 = cur.s0 * cur.ey + r_mid * cur.ex;
        cur.ux1 = cur.ux0 + cur.L * cur.ex;
        cur.uy1 = cur.uy0 + cur.L * cur.ey;
        segs[out++] = cur;
    }
    return out;
}

typedef struct mom_band_ctx {
    pgb_surface *surf;
    const mom_seg *segs;
    size_t n_segs;
    pgb_mat ctm, inv_ctm;
    double det_abs;
    const pgb_dash_moments *dm;
    float r, g, b, alpha;
    pgb_blend_mode bm;
    const uint8_t *smask;
    int y_min, y_max, n_bands;
} mom_band_ctx;

static void mom_band_task(int bidx, int wid, void *vp) {
    (void)wid;
    const mom_band_ctx *c = (const mom_band_ctx *)vp;
    int W = c->surf->w;
    int span = c->y_max - c->y_min;
    int by0 = c->y_min + (int)((int64_t)bidx * span / c->n_bands);
    int by1 = c->y_min + (int)((int64_t)(bidx + 1) * span / c->n_bands);
    int bh = by1 - by0;
    if (bh <= 0) return;

    size_t npx = (size_t)bh * (size_t)W;
    float *cov = (float *)calloc(npx, sizeof(float));
    int *row_open = (int *)malloc((size_t)bh * sizeof(int));
    if (!cov || !row_open) { free(cov); free(row_open); return; }
    int band_open = bh;
    for (int ly = 0; ly < bh; ly++) {
        if (c->surf->clip) {
            int rcx0 = 0, rcx1 = W;
            const uint8_t *crow = pgb_surf_clip_row(c->surf, by0 + ly, &rcx0, &rcx1);
            int cnt = 0;
            if (crow) for (int x = rcx0; x < rcx1; x++) cnt += (crow[x - rcx0] != 0);
            row_open[ly] = cnt;
            if (cnt == 0) band_open--;
        } else {
            row_open[ly] = W;
        }
    }

    const pgb_dash_moments *dm = c->dm;
    const double duty = dm->I0 / dm->T;
    const pgb_mat ctm = c->ctm, inv_ctm = c->inv_ctm;
    const double dev_period_x = dm->T * hypot(ctm.a, ctm.b);
    const double dev_period_y = dm->T * hypot(ctm.c, ctm.d);
    uint64_t work = 0;
    const uint64_t WORK_CAP = (8000000ULL + (uint64_t)c->n_bands - 1ULL) / (uint64_t)c->n_bands;

    for (size_t si = 0; si < c->n_segs && band_open > 0 && work < WORK_CAP; si++) {
        const mom_seg *ms = &c->segs[si];
        int iy0 = ms->iy0 > by0 ? ms->iy0 : by0;
        int iy1 = ms->iy1 < by1 ? ms->iy1 : by1;
        if (iy0 >= iy1) continue;
        int ix0 = ms->ix0, ix1 = ms->ix1;
        if (ix0 >= ix1) continue;

        double ux0 = ms->ux0, uy0 = ms->uy0, L = ms->L, hw = 0.5 * ms->lw, phase = ms->phase;
        double ex = ms->ex, ey = ms->ey, nx = -ey, ny = ex;
        double ds_dx = inv_ctm.a * ex + inv_ctm.b * ey;
        double ds_dy = inv_ctm.c * ex + inv_ctm.d * ey;
        double dr_dx = inv_ctm.a * nx + inv_ctm.b * ny;
        double dr_dy = inv_ctm.c * nx + inv_ctm.d * ny;
        double s_org = (inv_ctm.e - ux0) * ex + (inv_ctm.f - uy0) * ey;
        double r_org = (inv_ctm.e - ux0) * nx + (inv_ctm.f - uy0) * ny;
        double a_n = fabs(dr_dx), b_n = fabs(dr_dy);
        if (a_n < b_n) { double tmp = a_n; a_n = b_n; b_n = tmp; }
        double r_half = 0.5 * (a_n + b_n);
        double s_half = 0.5 * (fabs(ds_dx) + fabs(ds_dy));
        double inv_dr_dx = (fabs(dr_dx) > 1e-12) ? (1.0 / dr_dx) : 0.0;
        double inv_ds_dx = (fabs(ds_dx) > 1e-12) ? (1.0 / ds_dx) : 0.0;
        bool duty_exact_ok = (dev_period_x < 1e-4 && dev_period_y < 1e-4 && a_n > 1e-15);

        if (fabs(ds_dy) < 1e-12 && fabs(dr_dx) < 1e-12 && !duty_exact_ok &&
            fabs(ds_dx) > 1e-18 && fabs(dr_dy) > 1e-18) {
            double abs_ds = fabs(ds_dx), abs_dr = fabs(dr_dy);
            double inv_abs_ds = 1.0 / abs_ds, inv_abs_dr = 1.0 / abs_dr;
            int rx0 = ix0, rx1 = ix1;
            double s_lo_lim = -s_half - 1e-9, s_hi_lim = L + s_half + 1e-9;
            if (inv_ds_dx != 0.0) {
                double xa = (s_lo_lim - s_org) * inv_ds_dx - 0.5, xb = (s_hi_lim - s_org) * inv_ds_dx - 0.5;
                if (xa > xb) { double t = xa; xa = xb; xb = t; }
                int c0 = pgb_ifloor(xa), c1 = pgb_iceil(xb) + 1;
                if (c0 > rx0) rx0 = c0;
                if (c1 < rx1) rx1 = c1;
            }
            if (rx0 >= rx1) continue;
            int span_x = rx1 - rx0;
            double sc_stk[2048];
            double *sc_arr = (span_x <= 2048) ? sc_stk : (double *)malloc((size_t)span_x * sizeof(double));
            if (sc_arr) {
                double d0_d = 0.0, d1_d = 0.0;
                for (int x = rx0; x < rx1; x++) {
                    double s0 = s_org + (double)x * ds_dx, s1 = s0 + ds_dx;
                    if (s0 > s1) { double t = s0; s0 = s1; s1 = t; }
                    double u = s0 > 0.0 ? s0 : 0.0, v = s1 < L ? s1 : L, du = v - u;
                    if (du <= 1e-12) sc_arr[x - rx0] = 0.0;
                    else if (du > 1e6 * dm->T) sc_arr[x - rx0] = du * duty * inv_abs_ds;
                    else {
                        double q0 = floor((u + phase) / dm->T), shift = q0 * dm->T - phase, d0u = 0.0, d0v = 0.0;
                        dash_eval_moments(dm, u - shift, &d0u, &d0_d);
                        dash_eval_moments(dm, v - shift, &d0v, &d1_d);
                        sc_arr[x - rx0] = (d0v - d0u) * inv_abs_ds;
                    }
                }
                for (int y = iy0; y < iy1 && work < WORK_CAP; y++) {
                    int ly = y - by0;
                    if (row_open[ly] <= 0) continue;
                    double r0 = r_org + (double)y * dr_dy, r1 = r0 + dr_dy;
                    if (r0 > r1) { double t = r0; r0 = r1; r1 = t; }
                    double r_ov = (r1 < hw ? r1 : hw) - (r0 > -hw ? r0 : -hw);
                    if (r_ov <= 0.0) continue;
                    double h_cov = r_ov * inv_abs_dr;
                    if (h_cov > 1.0) h_cov = 1.0;
                    float *crow_f = cov + (size_t)ly * (size_t)W;
                    int rcx0 = 0, rcx1 = W;
                    const uint8_t *cmask = pgb_surf_clip_row(c->surf, y, &rcx0, &rcx1);
                    if (c->surf->clip && !cmask) continue;
                    int sx0 = cmask ? PGB_MAX(rx0, rcx0) : rx0;
                    int sx1 = cmask ? PGB_MIN(rx1, rcx1) : rx1;
                    work += (uint64_t)(sx1 > sx0 ? (sx1 - sx0) : 0);
                    for (int x = sx0; x < sx1; x++) {
                        if (cmask && cmask[x - rcx0] == 0) continue;
                        float old_c = crow_f[x];
                        if (old_c >= 0.9999f) continue;
                        double scv = h_cov * sc_arr[x - rx0];
                        if (scv <= 1e-5) continue;
                        if (scv > 1.0) scv = 1.0;
                        float nc = old_c + (1.0f - old_c) * (float)scv;
                        if (nc >= 0.9999f) {
                            crow_f[x] = 1.0f;
                            if (--row_open[ly] == 0) { band_open--; break; }
                        } else {
                            crow_f[x] = nc;
                        }
                    }
                }
                if (sc_arr != sc_stk) free(sc_arr);
                continue;
            }
        }

        for (int y = iy0; y < iy1 && work < WORK_CAP; y++) {
            int ly = y - by0;
            if (row_open[ly] <= 0) continue;
            int rx0 = ix0, rx1 = ix1;
            double yc = (double)y + 0.5;
            double r_row = r_org + yc * dr_dy;
            double r_lim = hw + r_half + 1e-9;
            if (inv_dr_dx != 0.0) {
                double xa = (-r_lim - r_row) * inv_dr_dx - 0.5, xb = (r_lim - r_row) * inv_dr_dx - 0.5;
                if (xa > xb) { double t = xa; xa = xb; xb = t; }
                int c0 = pgb_ifloor(xa), c1 = pgb_iceil(xb) + 1;
                if (c0 > rx0) rx0 = c0;
                if (c1 < rx1) rx1 = c1;
            } else if (fabs(r_row) > r_lim) continue;
            double s_row = s_org + yc * ds_dy;
            double s_lo_lim = -s_half - 1e-9, s_hi_lim = L + s_half + 1e-9;
            if (inv_ds_dx != 0.0) {
                double xa = (s_lo_lim - s_row) * inv_ds_dx - 0.5, xb = (s_hi_lim - s_row) * inv_ds_dx - 0.5;
                if (xa > xb) { double t = xa; xa = xb; xb = t; }
                int c0 = pgb_ifloor(xa), c1 = pgb_iceil(xb) + 1;
                if (c0 > rx0) rx0 = c0;
                if (c1 < rx1) rx1 = c1;
            } else if (s_row < s_lo_lim || s_row > s_hi_lim) continue;
            if (rx0 >= rx1) continue;

            float *crow_f = cov + (size_t)ly * (size_t)W;
            int rcx0 = 0, rcx1 = W;
            const uint8_t *cmask = pgb_surf_clip_row(c->surf, y, &rcx0, &rcx1);
            if (c->surf->clip && !cmask) continue;
            int sx0 = cmask ? PGB_MAX(rx0, rcx0) : rx0;
            int sx1 = cmask ? PGB_MIN(rx1, rcx1) : rx1;
            work += (uint64_t)(sx1 > sx0 ? (sx1 - sx0) : 0);
            for (int x = sx0; x < sx1; x++) {
                if (cmask && cmask[x - rcx0] == 0) continue;
                float old_c = crow_f[x];
                if (old_c >= 0.9999f) continue;
                double scv = 0.0;
                double xc = (double)x + 0.5;
                double rc_val = r_row + xc * dr_dx;
                double sc_val = s_row + xc * ds_dx;
                if (duty_exact_ok && sc_val - s_half >= 0.0 && sc_val + s_half <= L) {
                    if (fabs(rc_val) + r_half <= hw) {
                        scv = duty;
                    } else {
                        double q = sq_proj_cdf(hw - rc_val, a_n, b_n, r_half) -
                                   sq_proj_cdf(-hw - rc_val, a_n, b_n, r_half);
                        scv = q * duty;
                    }
                } else {
                    double px[12], py[12], tx[12], ty[12];
                    double s00 = s_org + x * ds_dx + y * ds_dy;
                    double r00 = r_org + x * dr_dx + y * dr_dy;
                    px[0] = s00;                 py[0] = r00;
                    px[1] = s00 + ds_dx;         py[1] = r00 + dr_dx;
                    px[2] = s00 + ds_dx + ds_dy; py[2] = r00 + dr_dx + dr_dy;
                    px[3] = s00 + ds_dy;         py[3] = r00 + dr_dy;
                    int n = clip_poly_halfplane(px, py, 4, tx, ty, 0, 0.0, 1);
                    n = clip_poly_halfplane(tx, ty, n, px, py, 0, L, 0);
                    n = clip_poly_halfplane(px, py, n, tx, ty, 1, -hw, 1);
                    n = clip_poly_halfplane(tx, ty, n, px, py, 1, hw, 0);
                    if (n < 3) continue;
                    double sb[12];
                    int ns = 0;
                    for (int i = 0; i < n; i++) sb[ns++] = px[i];
                    for (int i = 1; i < ns; i++) {
                        double key = sb[i]; int j = i - 1;
                        while (j >= 0 && sb[j] > key) { sb[j + 1] = sb[j]; j--; }
                        sb[j + 1] = key;
                    }
                    double area_on = 0.0;
                    for (int m = 0; m + 1 < ns; m++) {
                        double u = sb[m], v = sb[m + 1], du = v - u;
                        if (du <= 1e-12) continue;
                        double lo_u = 1e30, hi_u = -1e30, lo_v = 1e30, hi_v = -1e30;
                        double smid = 0.5 * (u + v), lo_m = 1e30, hi_m = -1e30;
                        for (int i = 0; i < n; i++) {
                            int j = (i + 1 == n) ? 0 : (i + 1);
                            double x0 = px[i], y0 = py[i], x1 = px[j], y1 = py[j];
                            if (fabs(x1 - x0) <= 1e-12) continue;
                            double xmin = x0 < x1 ? x0 : x1, xmax = x0 > x1 ? x0 : x1;
                            if (smid >= xmin && smid <= xmax) {
                                double inv_dx = 1.0 / (x1 - x0);
                                double ym = y0 + (y1 - y0) * ((smid - x0) * inv_dx);
                                double yu = y0 + (y1 - y0) * ((u - x0) * inv_dx);
                                double yv = y0 + (y1 - y0) * ((v - x0) * inv_dx);
                                if (ym < lo_m) { lo_m = ym; lo_u = yu; lo_v = yv; }
                                if (ym > hi_m) { hi_m = ym; hi_u = yu; hi_v = yv; }
                            }
                        }
                        if (hi_m <= lo_m) continue;
                        double h_u = hi_u - lo_u; if (h_u < 0.0) h_u = 0.0;
                        double h_v = hi_v - lo_v; if (h_v < 0.0) h_v = 0.0;
                        if (du > 1e6 * dm->T) {
                            area_on += 0.5 * (h_u + h_v) * du * duty;
                        } else {
                            double a_sl = (h_v - h_u) / du, b_in = h_u - a_sl * u;
                            double q0 = floor((u + phase) / dm->T), shift = q0 * dm->T - phase;
                            double d0u, d1u, d0v, d1v;
                            dash_eval_moments(dm, u - shift, &d0u, &d1u);
                            dash_eval_moments(dm, v - shift, &d0v, &d1v);
                            area_on += a_sl * (d1v - d1u) + (b_in + a_sl * shift) * (d0v - d0u);
                        }
                    }
                    scv = c->det_abs * area_on;
                }
                if (scv <= 1e-5) continue;
                if (scv > 1.0) scv = 1.0;
                float nc = old_c + (1.0f - old_c) * (float)scv;
                if (nc >= 0.9999f) {
                    crow_f[x] = 1.0f;
                    if (--row_open[ly] == 0) { band_open--; break; }
                } else {
                    crow_f[x] = nc;
                }
            }
        }
    }

    for (int y = by0; y < by1; y++) {
        const float *crow_f = cov + (size_t)(y - by0) * (size_t)W;
        uint8_t *drow = c->surf->rgba + (size_t)y * (size_t)W * 4u;
        int rcx0 = 0, rcx1 = W;
        const uint8_t *cmask = pgb_surf_clip_row(c->surf, y, &rcx0, &rcx1);
        if (c->surf->clip && !cmask) continue;
        const uint8_t *mrow = c->smask ? (c->smask + (size_t)y * (size_t)W) : NULL;
        for (int x = rcx0; x < rcx1; x++) {
            float scv = crow_f[x];
            if (scv <= 1e-5f) continue;
            if (scv > 1.0f) scv = 1.0f;
            float eff = scv * c->alpha;
            if (cmask) eff *= cmask[x - rcx0] * (1.0f / 255.0f);
            if (mrow) eff *= mrow[x] * (1.0f / 255.0f);
            blend_unpremul_cov(drow + x * 4, c->r, c->g, c->b, eff, c->bm);
        }
    }
    free(row_open);
    free(cov);
}

static void draw_dashed_moments_batch(pgb_surface *surf, mom_seg *segs, size_t n,
                                      pgb_mat ctm, pgb_mat inv_ctm, double det_abs,
                                      const pgb_dash_moments *dm,
                                      float r, float g, float b, float alpha,
                                      pgb_blend_mode bm, const uint8_t *smask, int nthreads) {
    n = mom_seg_reduce(segs, n);
    if (n == 0) return;
    if (n == 1) {
        draw_dashed_segment_moments(surf, segs[0].ux0, segs[0].uy0, segs[0].ux1, segs[0].uy1,
                                    segs[0].lw, ctm, inv_ctm, det_abs, dm, segs[0].phase,
                                    r, g, b, alpha, bm, smask);
        return;
    }
    size_t kept = 0;
    int y_min = surf->h, y_max = 0;
    for (size_t i = 0; i < n; i++) {
        mom_seg s = segs[i];
        double hw = 0.5 * s.lw, nx = -s.ey, ny = s.ex;
        double minx = 1e30, maxx = -1e30, miny = 1e30, maxy = -1e30;
        for (int k = 0; k < 4; k++) {
            double sv = (k & 1) ? s.L : 0.0, rv = (k & 2) ? hw : -hw;
            double dx, dy;
            pgb_mat_apply(ctm, s.ux0 + sv * s.ex + rv * nx, s.uy0 + sv * s.ey + rv * ny, &dx, &dy);
            if (dx < minx) minx = dx;
            if (dx > maxx) maxx = dx;
            if (dy < miny) miny = dy;
            if (dy > maxy) maxy = dy;
        }
        if (!(minx < surf->w && miny < surf->h && maxx > 0.0 && maxy > 0.0)) continue;
        s.ix0 = minx > 0.0 ? pgb_ifloor(minx) : 0;
        s.ix1 = maxx < surf->w ? pgb_iceil(maxx) : surf->w;
        s.iy0 = miny > 0.0 ? pgb_ifloor(miny) : 0;
        s.iy1 = maxy < surf->h ? pgb_iceil(maxy) : surf->h;
        if (s.ix0 >= s.ix1 || s.iy0 >= s.iy1) continue;
        if (s.iy0 < y_min) y_min = s.iy0;
        if (s.iy1 > y_max) y_max = s.iy1;
        segs[kept++] = s;
    }
    if (kept == 0 || y_min >= y_max) return;
    if (kept == 1) {
        draw_dashed_segment_moments(surf, segs[0].ux0, segs[0].uy0, segs[0].ux1, segs[0].uy1,
                                    segs[0].lw, ctm, inv_ctm, det_abs, dm, segs[0].phase,
                                    r, g, b, alpha, bm, smask);
        return;
    }
    int span = y_max - y_min;
    int nbands = nthreads > 1 ? nthreads : 1;
    if (nbands > 16) nbands = 16;
    int min_bands = (span + 255) / 256;
    if (nbands < min_bands) nbands = min_bands;
    if (nbands > span) nbands = span;
    mom_band_ctx ctx = { surf, segs, kept, ctm, inv_ctm, det_abs, dm, r, g, b, alpha, bm, smask, y_min, y_max, nbands };
    const uint64_t mom_work = (uint64_t)kept * 2000u + (uint64_t)span * 400u;
    pgb_parallel_for_work(nbands, nthreads, mom_work, mom_band_task, &ctx);
}

/* Emit intermediate vertices of a circular arc around (cx, cy) of radius rad sweeping da radians. */
static int stroke_arc_steps(double rad, double angle, double tol_u, int fallback) {
    int steps = fallback;
    if (tol_u > 0.0 && tol_u < rad) {
        double cval = 1.0 - tol_u / rad;
        if (cval < -1.0) cval = -1.0;
        double max_step = 2.0 * acos(cval);
        if (max_step > 1e-4) steps = pgb_iceil(angle / max_step);
    }
    return steps > 256 ? 256 : steps;
}

static void stroke_emit_arc_sweep(pgb_path *out, double cx, double cy, double rad,
                                  double a0, double da, double tol_u) {
    double ada = fabs(da);
    if (ada < 1e-7 || rad <= 1e-12) return;
    int steps = stroke_arc_steps(rad, ada, tol_u, 8);
    if (steps < 2) steps = 2;
    for (int k = 1; k < steps; k++) {
        double ang = a0 + da * ((double)k / (double)steps);
        pgb_path_lineto(out, cx + rad * cos(ang), cy + rad * sin(ang));
    }
}

/* Emit CCW filled circle for zero-length round dot into unified outline path. */
static void stroke_emit_round_dot_path(pgb_path *out, double cx, double cy, double rad, double tol_u) {
    int steps = stroke_arc_steps(rad, 2.0 * M_PI, tol_u, 16);
    if (steps < 12) steps = 12;
    for (int k = 0; k < steps; k++) {
        double ang = (2.0 * M_PI * (double)k) / (double)steps;
        double px = cx + rad * cos(ang);
        double py = cy + rad * sin(ang);
        if (k == 0) pgb_path_moveto(out, px, py);
        else        pgb_path_lineto(out, px, py);
    }
    pgb_path_close(out);
}

/* A dot by itself: a circle in user space, whatever the CTM makes of it */
static void draw_round_dot(pgb_surface *surf, double ux, double uy, double radius_u, double tol_u,
                           pgb_mat ctm, float r, float g, float b, float alpha,
                           pgb_blend_mode bm, const uint8_t *smask, int nthreads) {
    double cx, cy;
    pgb_mat_apply(ctm, ux, uy, &cx, &cy);
    const double rx = radius_u * hypot(ctm.a, ctm.c), ry = radius_u * hypot(ctm.b, ctm.d);
    if (!isfinite(cx) || !isfinite(cy) || !(rx > 0.0) || !(ry > 0.0) || !isfinite(rx) || !isfinite(ry)) return;
    if (cx + rx < 0.0 || cx - rx > surf->w || cy + ry < 0.0 || cy - ry > surf->h) return;
    pgb_path dot;
    pgb_path_init(&dot);
    stroke_emit_round_dot_path(&dot, ux, uy, radius_u, tol_u);
    pgb_raster_fill(surf, &dot, ctm, false, r, g, b, alpha, bm, smask, nthreads);
    pgb_path_free(&dot);
}

/* The end of a stroke at P, going outwards along (dx, dy): from its right side to its left one, both left out */
static void stroke_emit_cap(pgb_path *out, double px, double py, double dx, double dy,
                            double half_w, int line_cap, double tol_u) {
    if (line_cap == 2) { /* projecting square */
        pgb_path_lineto(out, px + half_w * (dx + dy), py + half_w * (dy - dx));
        pgb_path_lineto(out, px + half_w * (dx - dy), py + half_w * (dy + dx));
    } else if (line_cap == 1) { /* round */
        stroke_emit_arc_sweep(out, px, py, half_w, atan2(-dx, dy), M_PI, tol_u);
    }
}

/* The vertices a stroke gets come from floats, so the last bits of x are free. VERTEX_SOFT: the line has no corner there;
 * VERTEX_STAYS: without it the line would go another way */
enum { VERTEX_SOFT = 1, VERTEX_STAYS = 2 };
static inline double vertex_mark(double x, uint64_t marks) {
    uint64_t b;
    memcpy(&b, &x, 8);
    b |= marks;
    memcpy(&x, &b, 8);
    return x;
}
static inline bool vertex_is(double x, uint64_t mark) {
    uint64_t b;
    memcpy(&b, &x, 8);
    return (b & mark) != 0;
}

typedef struct stroke_pen { pgb_path *out; bool started; } stroke_pen;

static void pen_to(stroke_pen *pen, double x, double y) {
    if (pen->started) pgb_path_lineto(pen->out, x, y);
    else              pgb_path_moveto(pen->out, x, y);
    pen->started = true;
}

/* The polyline being stroked: its n vertices, the direction and length of the segment that leaves each, its joins, and
 * for each vertex what becomes of the inside of its turn */
typedef struct stroke_line {
    const double *x, *y, *ux, *uy, *len;
    uint8_t *turn;
    size_t n, open_at; /* open_at: where a closed one is taken to start and end, or n */
    bool closed;
    double half_w, miter_limit;
    int join;
} stroke_line;

enum { TURN_NONE, TURN_CUT, TURN_WHOLE, TURN_CUT_LONG }; /* cut: at the corner where both sides meet; long: past the end of a segment */

/* Whether the stroke of the vertices from k on, forwards or backwards, covers the corner q of the turn at k, convex, by
 * itself. Its first segment covers what is not past its end. The rest is covered where it is within reach of the pen
 * at one of the next vertices, and not past the end of the segment that follows it: the point of the line nearest to
 * any point of it is then within reach too, and it is neither end */
static bool corner_covered(const stroke_line *l, size_t k, bool forward, const double q[4][2]) {
    enum { NEAR = 4 };
    size_t seg = forward ? k : k ? k - 1 : l->n - 1;
    double sx = forward ? l->ux[seg] : -l->ux[seg], sy = forward ? l->uy[seg] : -l->uy[seg], past[4], rest[8][2];
    int n = 0;
    for (int c = 0; c < 4; c++) past[c] = (q[c][0] - q[0][0]) * sx + (q[c][1] - q[0][1]) * sy - l->len[seg];
    for (int c = 0; c < 4; c++) {
        const int e = (c + 1) & 3;
        if (past[c] > 0.0) { rest[n][0] = q[c][0]; rest[n++][1] = q[c][1]; }
        if ((past[c] > 0.0) != (past[e] > 0.0)) {
            const double f = past[c] / (past[c] - past[e]);
            rest[n][0] = q[c][0] + (q[e][0] - q[c][0]) * f;
            rest[n++][1] = q[c][1] + (q[e][1] - q[c][1]) * f;
        }
    }
    if (n == 0) return true;
    const double r2 = l->half_w * l->half_w * (1.0 + 1e-9);
    size_t j = k;
    for (int d = 0; d < NEAR; d++) {
        if (forward) j = j + 1 < l->n ? j + 1 : 0;
        else         j = j ? j - 1 : l->n - 1;
        if (j == l->open_at || l->turn[j] == TURN_CUT_LONG || (!l->closed && (j == 0 || j + 1 == l->n))) return false;
        const size_t p = j ? j - 1 : l->n - 1;
        const double both = 1.0 + l->ux[p] * l->ux[j] + l->uy[p] * l->uy[j];
        if (both < 1e-9 || !(l->join == 1 || (l->join == 0 && l->miter_limit * l->miter_limit * both >= 2.0))) return false;
        seg = forward ? j : p;
        sx = forward ? l->ux[seg] : -l->ux[seg];
        sy = forward ? l->uy[seg] : -l->uy[seg];
        bool in = true;
        for (int c = 0; c < n && in; c++) {
            const double dx = rest[c][0] - l->x[j], dy = rest[c][1] - l->y[j];
            in = dx * dx + dy * dy <= r2 && dx * sx + dy * sy <= l->len[seg];
        }
        if (in) return true;
    }
    return false;
}

/* Which turns of a line can have their inside cut at the corner where both sides meet, A V B becoming M. That takes
 * the corner V A M B away once from how many times the outline goes around it. Between two such turns the line is a
 * stroke of its own: if the corner is covered by those before and after, no point loses more turns than the strokes it
 * is in less one, as long as they do not close a ring */
static void stroke_plan_turns(stroke_line *l) {
    const size_t n = l->n;
    double reach = 0.0, bx0 = l->x[0], bx1 = bx0, by0 = l->y[0], by1 = by0;
    size_t cut = 0;
    l->open_at = n;
    for (size_t k = 0; k < n; k++) {
        l->turn[k] = TURN_NONE;
        if (l->x[k] < bx0) bx0 = l->x[k]; else if (l->x[k] > bx1) bx1 = l->x[k];
        if (l->y[k] < by0) by0 = l->y[k]; else if (l->y[k] > by1) by1 = l->y[k];
        if (!l->closed && (k == 0 || k + 1 == n)) continue;
        const size_t p = k ? k - 1 : n - 1;
        const double cross = fabs(l->ux[p] * l->uy[k] - l->uy[p] * l->ux[k]);
        const double both = 1.0 + l->ux[p] * l->ux[k] + l->uy[p] * l->uy[k];
        if (cross <= 1e-9) continue;
        const double need = l->half_w * (both < 1.0 ? cross / PGB_MAX(both, 1e-12) : cross);
        if (both > 1e-12 && need <= l->len[p] && need <= l->len[k]) {
            l->turn[k] = TURN_CUT;
            cut++;
            reach = PGB_MAX(reach, l->half_w * sqrt(2.0 / both));
        } else {
            l->turn[k] = TURN_WHOLE;
            if (l->closed && l->open_at == n) l->open_at = k;
        }
    }
    if (cut == n && bx1 - bx0 <= 2.0 * reach && by1 - by0 <= 2.0 * reach) { /* a ring with a point in all its corners */
        l->turn[0] = TURN_WHOLE;
        return;
    }
    for (size_t k = 0; k < n; k++) {
        if (l->turn[k] != TURN_WHOLE || k == l->open_at) continue;
        const size_t p = k ? k - 1 : n - 1;
        const double cross = l->ux[p] * l->uy[k] - l->uy[p] * l->ux[k];
        const double both = 1.0 + l->ux[p] * l->ux[k] + l->uy[p] * l->uy[k], w = cross > 0.0 ? l->half_w : -l->half_w;
        if (both <= 1e-9) continue;
        const double x = l->x[k], y = l->y[k];
        const double q[4][2] = { { x, y }, { x - w * l->uy[p], y + w * l->ux[p] },
                                 { x - w * (l->uy[p] + l->uy[k]) / both, y + w * (l->ux[p] + l->ux[k]) / both },
                                 { x - w * l->uy[k], y + w * l->ux[k] } };
        if (corner_covered(l, k, true, q) && corner_covered(l, k, false, q)) l->turn[k] = TURN_CUT_LONG;
    }
}

/* The right side of a stroke where it turns at P from u0 to u1 (ISO 32000-1 §8.4.3.4). cut: whether
 * its inside is cut where both sides meet.
 * Going through P on the inside of the turn, the outline winds around every point as many times as the segments, each
 * a rectangle, and the wedge of the join do together. Cutting that corner where both sides meet takes away what the two
 * rectangles have in common there, once: it stays covered, and the outline does not cross itself */
static void stroke_emit_turn(stroke_pen *pen, bool cut, double px, double py, double u0x, double u0y, double u1x, double u1y,
                             double half_w, int line_join, double miter_limit, double tol_u) {
    const double r0x = u0y, r0y = -u0x, r1x = u1y, r1y = -u1x; /* to the right */
    const double cross = u0x * u1y - u0y * u1x, dot = u0x * u1x + u0y * u1y, both = 1.0 + dot;
    const double ax = px + half_w * r0x, ay = py + half_w * r0y, bx = px + half_w * r1x, by = py + half_w * r1y;

    if (fabs(cross) <= 1e-9 && dot > 0.0) {
        pen_to(pen, bx, by);
        return;
    }
    /* Where both sides meet, for either side of the turn */
    const double k = both > 1e-12 ? half_w / both : 0.0, mx = px + (r0x + r1x) * k, my = py + (r0y + r1y) * k;
    if (cross < 0.0 && fabs(cross) > 1e-9) { /* inside */
        if (cut) {
            pen_to(pen, mx, my);
        } else {
            pen_to(pen, ax, ay);
            pen_to(pen, px, py);
            pen_to(pen, bx, by);
        }
        return;
    }
    /* A turn too slight for any join to be told from another, or a miter within its limit: L^2 (1 - cos) >= 2 */
    if (vertex_is(px, VERTEX_SOFT)) line_join = 1;
    const bool slight = dot > 0.0 && half_w * cross * cross < tol_u;
    if (slight || (line_join == 0 && fabs(cross) > 1e-9 && both > 1e-12 && miter_limit * miter_limit * both >= 2.0)) {
        pen_to(pen, mx, my);
        return;
    }
    pen_to(pen, ax, ay);
    if (line_join == 1) {
        const double phi = acos(dot > 1.0 ? 1.0 : dot < -1.0 ? -1.0 : dot);
        stroke_emit_arc_sweep(pen->out, px, py, half_w, atan2(r0y, r0x), phi, tol_u);
    }
    pen_to(pen, bx, by);
}

/* The wedge that joins the right side of a stroke where it turns to the left, by itself, if it reaches further than the pen */
static void stroke_emit_wedge(pgb_path *out, double px, double py, double u0x, double u0y, double u1x, double u1y,
                              double half_w, int line_join, double miter_limit) {
    const double cross = u0x * u1y - u0y * u1x, both = 1.0 + u0x * u1x + u0y * u1y;
    if (cross <= 1e-9 || line_join != 0 || both > 1.9 || both <= 1e-12 || miter_limit * miter_limit * both < 2.0 || vertex_is(px, VERTEX_SOFT)) return;
    const double k = half_w / both;
    pgb_path_moveto(out, px, py);
    pgb_path_lineto(out, px + half_w * u0y, py - half_w * u0x);
    pgb_path_lineto(out, px + (u0y + u1y) * k, py - (u0x + u1x) * k);
    pgb_path_lineto(out, px + half_w * u1y, py - half_w * u1x);
    pgb_path_close(out);
}

/* The outline of a stroked polyline, anticlockwise, into `out` (in user space): all around it if it is open; if it is
 * closed, its right side and, the other way, its left one.
 * side: 0, or 1 or -1 for a closed one that is filled too, and has its inside on the left or on the right: then the other side
 * is what it grows to. What the stroke covers inside is filled, or is within reach of the pen past where the inside ends; all
 * but the wedges of its joins there, that go with it */
static void stroke_emit_polyline_outline(pgb_path *out, const double *px, const double *py,
                                         size_t np, bool closed, int side, double half_w,
                                         int line_cap, int line_join, double miter_limit,
                                         double tol_u) {
    if (np == 0) return;
    double stk[6 * 65];
    double *mem = np <= 64 ? stk : (double *)malloc(6u * (np + 1u) * sizeof(double));
    if (!mem) return;
    double *vx = mem, *vy = vx + np + 1, *ux = vy + np + 1, *uy = ux + np + 1, *len = uy + np + 1;
    size_t nv = 0;
    for (size_t i = 0; i < np; i++) { /* without segments of no length */
        if (nv > 0) {
            const double dx = px[i] - vx[nv - 1], dy = py[i] - vy[nv - 1], l = hypot(dx, dy);
            if (l <= 1e-12) continue;
            ux[nv - 1] = dx / l; uy[nv - 1] = dy / l; len[nv - 1] = l;
        }
        vx[nv] = px[i]; vy[nv] = py[i];
        nv++;
    }
    if (closed && nv > 1) {
        const double dx = vx[0] - vx[nv - 1], dy = vy[0] - vy[nv - 1], l = hypot(dx, dy);
        if (l <= 1e-12) nv--;
        else { ux[nv - 1] = dx / l; uy[nv - 1] = dy / l; len[nv - 1] = l; }
    }
    stroke_line line = { vx, vy, ux, uy, len, (uint8_t *)(len + np + 1), nv, nv, closed, half_w, miter_limit, line_join };
    if (nv > 2) stroke_plan_turns(&line);
    else memset(line.turn, TURN_NONE, nv);
    if (nv == 1) {
        if (line_cap == 1) stroke_emit_round_dot_path(out, vx[0], vy[0], half_w, tol_u);
    } else if (closed) {
        stroke_pen right = { out, false }, left = { out, false };
        /* On one side alone there is less to cover the inside of a turn */
        for (size_t k = 0; k < nv && side != 0; k++) if (line.turn[k] == TURN_CUT_LONG) line.turn[k] = TURN_WHOLE;
        for (size_t k = 0; k < nv && side >= 0; k++) {
            const size_t p = k ? k - 1 : nv - 1;
            stroke_emit_turn(&right, line.turn[k] & 1, vx[k], vy[k], ux[p], uy[p], ux[k], uy[k], half_w, line_join, miter_limit, tol_u);
        }
        if (side >= 0) pgb_path_close(out);
        for (size_t k = nv; k-- > 0 && side <= 0;) {
            const size_t p = k ? k - 1 : nv - 1;
            stroke_emit_turn(&left, line.turn[k] & 1, vx[k], vy[k], -ux[k], -uy[k], -ux[p], -uy[p], half_w, line_join, miter_limit, tol_u);
        }
        if (side <= 0) pgb_path_close(out);
        for (size_t k = 0; k < nv && side != 0; k++) {
            const size_t p = k ? k - 1 : nv - 1;
            if (side < 0) stroke_emit_wedge(out, vx[k], vy[k], ux[p], uy[p], ux[k], uy[k], half_w, line_join, miter_limit);
            else          stroke_emit_wedge(out, vx[k], vy[k], -ux[k], -uy[k], -ux[p], -uy[p], half_w, line_join, miter_limit);
        }
    } else {
        const size_t e = nv - 1, z = nv - 2; /* last vertex, last segment */
        stroke_pen pen = { out, false };
        pen_to(&pen, vx[0] + half_w * uy[0], vy[0] - half_w * ux[0]);
        for (size_t k = 1; k < e; k++) {
            stroke_emit_turn(&pen, line.turn[k] & 1, vx[k], vy[k], ux[k - 1], uy[k - 1], ux[k], uy[k], half_w, line_join, miter_limit, tol_u);
        }
        pen_to(&pen, vx[e] + half_w * uy[z], vy[e] - half_w * ux[z]);
        stroke_emit_cap(out, vx[e], vy[e], ux[z], uy[z], half_w, line_cap, tol_u);
        pen_to(&pen, vx[e] - half_w * uy[z], vy[e] + half_w * ux[z]);
        for (size_t k = e; k-- > 1;) {
            stroke_emit_turn(&pen, line.turn[k] & 1, vx[k], vy[k], -ux[k], -uy[k], -ux[k - 1], -uy[k - 1], half_w, line_join, miter_limit, tol_u);
        }
        pen_to(&pen, vx[0] - half_w * uy[0], vy[0] + half_w * ux[0]);
        stroke_emit_cap(out, vx[0], vy[0], -ux[0], -uy[0], half_w, line_cap, tol_u);
        pgb_path_close(out);
    }
    if (mem != stk) free(mem);
}

/* The part [t0, t1] of a segment of length `len` in user space from which a pen reaching `reach` pixels touches the
 * page; empty (t0 > t1) if none does. */
static void stroke_on_page(const pgb_surface *surf, pgb_mat ctm, double ux0, double uy0, double ux1, double uy1,
                           double len, double reach, double *t0, double *t1) {
    double p[2], q[2], f0 = 0.0, f1 = 1.0;
    pgb_mat_apply(ctm, ux0, uy0, &p[0], &p[1]);
    pgb_mat_apply(ctm, ux1, uy1, &q[0], &q[1]);
    const double size[2] = { surf->w, surf->h };
    for (int k = 0; k < 2; k++) {
        const double d = q[k] - p[k], lo = -reach - p[k], hi = size[k] + reach - p[k];
        if (d == 0.0) {
            if (lo > 0.0 || hi < 0.0) f1 = -1.0;
            continue;
        }
        const double fa = (d > 0.0 ? lo : hi) / d, fb = (d > 0.0 ? hi : lo) / d;
        if (fa > f0) f0 = fa;
        if (fb < f1) f1 = fb;
    }
    *t0 = f0 * len;
    *t1 = f1 * len;
}

static inline bool stroke_too_near(pgb_mat m, double dx, double dy, double px) {
    const double x = m.a * dx + m.c * dy, y = m.b * dx + m.d * dy;
    return x * x + y * y < px * px;
}

/* Leaves out the vertices of a polyline that a chord passes by: no edge of its stroke, half_w wide on each side, moves
 * more than FLAT_PX, neither for where they are nor for how much the line turns there. Curves come in chords made
 * for filling, several times finer than that. The ends stay, and with them the corners */
#define FLAT_PX 0.01
static size_t stroke_drop_flat(double *vx, double *vy, size_t n, pgb_mat m, double half_w) {
    enum { MOST = 16 }; /* vertices that a chord may pass by */
    const double half_px = half_w * pgb_mat_scale(m);
    if (n < 3 || !(half_px >= 0.0)) return n;
    const double turn2 = fmin(2.0 * FLAT_PX / (half_px + 1e-9), 0.12); /* of the sine of the angle, squared */
    double qx[MOST + 1], qy[MOST + 1]; /* from the last kept vertex, in pixels */
    size_t kept = 1, at = 0;
    while (at + 1 < n) {
        const double ox = vx[at], oy = vy[at];
        size_t k = 0, good = 1;
        for (; k < MOST && at + k + 1 < n && !(k > 0 && vertex_is(vx[at + k], VERTEX_STAYS)); k++) {
            const double ux = vx[at + k + 1] - ox, uy = vy[at + k + 1] - oy;
            const double x = m.a * ux + m.c * uy, y = m.b * ux + m.d * uy, len2 = x * x + y * y;
            qx[k] = x; qy[k] = y;
            if (k == 0) continue;
            bool flat = len2 > 0.0;
            double px = 0.0, py = 0.0;
            for (size_t i = 0; i <= k && flat; i++) {
                const double off = qx[i] * y - qy[i] * x, sx = qx[i] - px, sy = qy[i] - py;
                const double cross = sx * y - sy * x;
                flat = off * off <= FLAT_PX * FLAT_PX * len2 && sx * x + sy * y > 0.0 &&
                       cross * cross <= turn2 * len2 * (sx * sx + sy * sy);
                px = qx[i]; py = qy[i];
            }
            if (!flat) break;
            good = k + 1;
        }
        at += good;
        vx[kept] = vx[at];
        vy[kept] = vy[at];
        kept++;
    }
    return kept;
}

/* The bends of an outline: from the first of its points on */
static size_t first_bend(const pgb_path *path, uint32_t at) {
    size_t lo = 0, hi = path->n_bends;
    while (lo < hi) { const size_t m = (lo + hi) / 2u; if (path->bends[m].at < at) lo = m + 1u; else hi = m; }
    return lo;
}

/* No more than these many vertices */
static size_t stroke_vertices_most(const pgb_path *path, const pgb_subpath *sp) {
    return path->n_bends ? sp->count + first_bend(path, sp->start + sp->count) - first_bend(path, sp->start) : sp->count;
}

/* The vertices of an outline that is stroked, without those that are the same as the one before, or nearer than `thin` pixels.
 * Next to where a curve starts or ends there is one more, so that it does the way it should */
static size_t stroke_vertices(const pgb_path *path, const pgb_subpath *sp, pgb_mat ctm, double same, double thin, double *vx, double *vy) {
    const double PART = 0.1; /* of the chord */
    const pgb_pt *const pts = path->pts + sp->start;
    size_t nv = 0, b = path->n_bends ? first_bend(path, sp->start) : 0;
    const pgb_bend *start = NULL;
    for (size_t i = 0; i < sp->count; i++) {
        const double px = pts[i].x, py = pts[i].y;
        const pgb_bend *turn = NULL, *next = NULL, *end = NULL;
        for (; b < path->n_bends && path->bends[b].at <= sp->start + i; b++) {
            const pgb_bend *const v = &path->bends[b];
            if (v->at < sp->start + i) continue;
            if (v->kind == BEND_TURN) turn = v; else if (v->kind == BEND_START) next = v; else end = v;
        }
        if (!isfinite(px) || !isfinite(py)) continue;
        const double chord = nv ? hypot(px - vx[nv - 1], py - vy[nv - 1]) : 0.0;
        if (nv == 0 || chord > same) {
            if (thin > 0.0) {
                if (nv > 0 && stroke_too_near(ctm, px - vx[nv - 1], py - vy[nv - 1], thin)) {
                    if (i + 1 < sp->count) continue;
                    if (nv > 1) nv--; /* the end is where it is */
                }
                start = end = NULL;
            }
            const double ox = nv ? vx[nv - 1] : px, oy = nv ? vy[nv - 1] : py;
            const pgb_bend *const way[2] = { nv ? start : NULL, nv ? end : NULL };
            for (int k = 0; k < 2; k++) {
                if (!way[k]) continue;
                const double l = hypot(way[k]->x, way[k]->y), t = PART * chord / l;
                if (!(l > 0.0 && l < INFINITY) || !isfinite(t)) continue;
                vx[nv] = vertex_mark(k ? px - way[k]->x * t : ox + way[k]->x * t, VERTEX_SOFT | VERTEX_STAYS);
                vy[nv++] = k ? py - way[k]->y * t : oy + way[k]->y * t;
            }
            vx[nv] = px; vy[nv] = py; nv++;
            start = NULL;
        }
        if (turn) vx[nv - 1] = vertex_mark(vx[nv - 1], VERTEX_SOFT);
        if (next) start = next;
    }
    if (sp->closed && nv > 1 && hypot(vx[nv - 1] - vx[0], vy[nv - 1] - vy[0]) <= same) nv--;
    return nv;
}

typedef struct stroke_outline_ctx {
    const pgb_path *path;
    pgb_path *parts;
    const size_t *s_lo;
    const size_t *s_hi;
    pgb_mat ctm;
    double same, half_w, tol_u;
    int line_cap, line_join;
    double miter_limit;
} stroke_outline_ctx;

static void stroke_outline_chunk_task(int bi, int wid, void *v) {
    (void)wid;
    const stroke_outline_ctx *c = (const stroke_outline_ctx *)v;
    const pgb_path *path = c->path;
    pgb_path *out = &c->parts[bi];
    const size_t lo = c->s_lo[bi], hi = c->s_hi[bi];
    double vx_stk[64], vy_stk[64];
    for (size_t si = lo; si < hi; si++) {
        const pgb_subpath *sp = &path->subs[si];
        if (sp->count == 0) continue;
        size_t cap_v = stroke_vertices_most(path, sp);
        double *vx = (cap_v <= 64) ? vx_stk : (double *)malloc(cap_v * sizeof(double));
        double *vy = (cap_v <= 64) ? vy_stk : (double *)malloc(cap_v * sizeof(double));
        if (!vx || !vy) {
            if (vx != vx_stk) free(vx);
            if (vy != vy_stk) free(vy);
            continue;
        }
        size_t nv = stroke_vertices(path, sp, c->ctm, c->same, 0.0, vx, vy);
        nv = stroke_drop_flat(vx, vy, nv, c->ctm, c->half_w);
        if (nv == 1) {
            if ((sp->count >= 2 || sp->closed) && c->line_cap == 1) {
                stroke_emit_round_dot_path(out, vx[0], vy[0], c->half_w, c->tol_u);
            }
        } else if (nv >= 2) {
            stroke_emit_polyline_outline(out, vx, vy, nv, sp->closed, 0,
                                         c->half_w, c->line_cap, c->line_join, c->miter_limit, c->tol_u);
        }
        if (vx != vx_stk) free(vx);
        if (vy != vy_stk) free(vy);
    }
}

/* A stroke of very many vertices, by bands of the page: each one takes the segments that touch it, once those that are the same, and
 * resolves them as one outline. What the cuts add at their ends is out of the band */
typedef struct long_line { size_t at, n; bool closed; float y0, y1; } long_line; /* its vertices, and the rows they are in */
typedef struct long_stroke {
    const double *vx, *vy; /* in user space */
    const float *y;        /* on the page */
    const long_line *lines;
    size_t n_lines;
    double half_w, miter_limit, tol_u;
    int line_cap, line_join;
} long_stroke;

static inline uint64_t corner_hash(double ax, double ay, double bx, double by) {
    uint64_t k[4];
    memcpy(k, (const double[4]){ ax, ay, bx, by }, sizeof(k));
    uint64_t h = 0x9E3779B97F4A7C15ull;
    for (int i = 0; i < 4; i++) h = (h ^ k[i] ^ h >> 29) * 0xBF58476D1CE4E5B9ull;
    return h ^ h >> 32;
}

/* The four vertices of a segment and its two corners; one that ends the line repeats its end */
typedef struct long_segment { size_t v[4]; } long_segment;
static inline long_segment long_segment_at(const long_line *l, size_t i) {
    const size_t last = l->n - 1u, j = i == last ? 0 : i + 1u;
    return (long_segment){ { l->at + (i > 0 ? i - 1u : l->closed ? last : i), l->at + i, l->at + j, l->at + (j < last ? j + 1u : l->closed ? 0 : j) } };
}

static bool long_segment_same(const long_stroke *s, const long_segment *a, const long_segment *b) {
    bool there = true, back = true;
    for (int k = 0; k < 4; k++) {
        const size_t p = a->v[k], q = b->v[k], r = b->v[3 - k];
        there = there && s->vx[p] == s->vx[q] && s->vy[p] == s->vy[q];
        back = back && s->vx[p] == s->vx[r] && s->vy[p] == s->vy[r];
    }
    return there || back;
}

/* The end of a line at vertex `at`, that comes from vertex `from` */
static void long_line_cap(const long_stroke *s, size_t at, size_t from, pgb_path *out) {
    const double x = s->vx[at], y = s->vy[at], dx = x - s->vx[from], dy = y - s->vy[from], l = hypot(dx, dy);
    if (s->line_cap == 0 || !(l > 0.0)) return;
    const double ux = dx / l, uy = dy / l, hw = s->half_w;
    pgb_path_moveto(out, x + hw * uy, y - hw * ux);
    stroke_emit_cap(out, x, y, ux, uy, hw, s->line_cap, s->tol_u);
    pgb_path_lineto(out, x - hw * uy, y + hw * ux);
    pgb_path_close(out);
}

/* The segments that were already taken */
typedef struct long_seen { long_segment *v; uint32_t *table; size_t n, slots; } long_seen; /* the table has index + 1 */

static size_t long_seen_slot(const long_seen *t, const long_stroke *s, const long_segment *g) {
    const uint64_t h = corner_hash(s->vx[g->v[0]], s->vy[g->v[0]], s->vx[g->v[1]], s->vy[g->v[1]]) +
                       corner_hash(s->vx[g->v[3]], s->vy[g->v[3]], s->vx[g->v[2]], s->vy[g->v[2]]); /* the same in both directions */
    size_t at = (size_t)(h ^ h >> 31) & (t->slots - 1u);
    while (t->table[at] && !long_segment_same(s, &t->v[t->table[at] - 1u], g)) at = (at + 1u) & (t->slots - 1u);
    return at;
}

/* False if it was there, or there is no room for it */
static bool long_seen_new(long_seen *t, const long_stroke *s, const long_segment *g) {
    if (2u * t->n >= t->slots) {
        long_seen more = { NULL, NULL, t->n, t->slots ? 2u * t->slots : 4096u };
        if (more.slots > UINT32_MAX / 2u) return false;
        uint32_t *const table = (uint32_t *)calloc(more.slots, sizeof(uint32_t));
        long_segment *const v = table ? (long_segment *)realloc(t->v, more.slots / 2u * sizeof(long_segment)) : NULL;
        if (!v) { free(table); return false; }
        more.v = v;
        more.table = table;
        for (size_t i = 0; i < t->n; i++) table[long_seen_slot(&more, s, &v[i])] = (uint32_t)i + 1u;
        free(t->table);
        *t = more;
    }
    const size_t at = long_seen_slot(t, s, g);
    if (t->table[at]) return false;
    t->v[t->n] = *g;
    t->table[at] = (uint32_t)++t->n;
    return true;
}

/* What there is between rows y0 and y1 */
static void long_stroke_band(const long_stroke *s, float y0, float y1, pgb_path *out) {
    enum { RUN = 4096 }; /* vertices that are outlined together */
    long_seen seen = {0};
    double *const rx = (double *)malloc(2u * RUN * sizeof(double)), *const ry = rx ? rx + RUN : NULL;
    for (size_t li = 0; rx && li < s->n_lines; li++) {
        const long_line *const l = &s->lines[li];
        if (l->y1 < y0 || l->y0 > y1) continue;
        if (l->n == 1) {
            if (long_seen_new(&seen, s, &(long_segment){ { l->at, l->at, l->at, l->at } })) stroke_emit_round_dot_path(out, s->vx[l->at], s->vy[l->at], s->half_w, s->tol_u);
            continue;
        }
        const size_t n = l->closed ? l->n : l->n - 1u;
        size_t run = 0; /* vertices of the piece that goes on */
        bool whole = l->closed, ends = false, before = false;
        for (size_t i = 0; i < n; i++) {
            const long_segment g = long_segment_at(l, i);
            const float ya = s->y[g.v[1]], yb = s->y[g.v[2]];
            const bool first = i == 0, last = i + 1u == n;
            bool in = !(ya < y0 && yb < y0) && !(ya > y1 && yb > y1);
            if (in && !long_seen_new(&seen, s, &g)) { /* the way back of the one before: the corner between both is still to be drawn */
                in = before && s->vx[g.v[0]] == s->vx[g.v[2]] && s->vy[g.v[0]] == s->vy[g.v[2]];
                before = false;
            } else {
                before = in;
            }
            if (in) {
                if (run == 0) { rx[0] = s->vx[g.v[1]]; ry[0] = s->vy[g.v[1]]; run = 1; }
                rx[run] = s->vx[g.v[2]];
                ry[run++] = s->vy[g.v[2]];
                ends |= first || last;
                if (!l->closed && first) long_line_cap(s, g.v[1], g.v[2], out);
                if (!l->closed && last) long_line_cap(s, g.v[2], g.v[1], out);
            }
            if (!in || (run == RUN && !last)) whole = false;
            if (run > 1 && (!in || last || run == RUN)) {
                if (whole) run--; /* the last one is the first */
                stroke_emit_polyline_outline(out, rx, ry, run, whole, 0, s->half_w, 0, s->line_join, s->miter_limit, s->tol_u);
                if (in && !last) { /* the next piece has the corner between both */
                    rx[0] = rx[run - 2]; ry[0] = ry[run - 2];
                    rx[1] = rx[run - 1]; ry[1] = ry[run - 1];
                    run = 2;
                } else {
                    run = 0;
                }
            }
        }
        if (l->closed && !whole && ends) { /* the corner where it was cut to begin with */
            const long_segment a = long_segment_at(l, n - 1u), b = long_segment_at(l, 0);
            const double px[3] = { s->vx[a.v[1]], s->vx[b.v[1]], s->vx[b.v[2]] }, py[3] = { s->vy[a.v[1]], s->vy[b.v[1]], s->vy[b.v[2]] };
            stroke_emit_polyline_outline(out, px, py, 3, false, 0, s->half_w, 0, s->line_join, s->miter_limit, s->tol_u);
        }
    }
    free(seen.v);
    free(seen.table);
    free(rx);
}

typedef struct long_bands { const long_stroke *s; const int *rows; pgb_path *out; double reach; } long_bands;
static void long_bands_task(int i, int wid, void *v) {
    (void)wid;
    const long_bands *const c = (const long_bands *)v;
    long_stroke_band(c->s, (float)(c->rows[i] - c->reach), (float)(c->rows[i + 1] + c->reach), &c->out[i]);
}

/* Lines that are gathered to be stroked together */
typedef struct long_lines { double *vx, *vy; long_line *v; size_t n_pts, cap_pts, n, cap; bool failed; } long_lines;

static bool long_room(long_lines *g, size_t more) {
    if (g->n_pts + more > g->cap_pts) {
        const size_t cap = PGB_MAX(PGB_MAX(g->n_pts + more, 2u * g->cap_pts), 4096u);
        double *const x = (double *)realloc(g->vx, cap * sizeof(double));
        if (x) g->vx = x;
        double *const y = x ? (double *)realloc(g->vy, cap * sizeof(double)) : NULL;
        if (y) { g->vy = y; g->cap_pts = cap; }
        else g->failed = true;
    }
    if (g->n == g->cap) {
        const size_t cap = PGB_MAX(2u * g->cap, 256u);
        long_line *const v = (long_line *)realloc(g->v, cap * sizeof(long_line));
        if (v) { g->v = v; g->cap = cap; }
        else g->failed = true;
    }
    return !g->failed;
}
/* One more line, of the last n vertices put after the others */
static void long_add(long_lines *g, size_t n, bool closed) {
    g->v[g->n++] = (long_line){ g->n_pts, n, closed, INFINITY, -INFINITY };
    g->n_pts += n;
}
static void long_dash(long_lines *g, const double *x, const double *y, size_t n) {
    if (!long_room(g, n)) return;
    memcpy(g->vx + g->n_pts, x, n * sizeof(double));
    memcpy(g->vy + g->n_pts, y, n * sizeof(double));
    long_add(g, n, false);
}

/* What a segment has within a box of the page: *t0 and *t1 say from where to where along it. False if nothing */
static bool long_within(const double *box, double ax, double ay, double bx, double by, double *t0, double *t1) {
    const double from[2] = { ax, ay }, go[2] = { bx - ax, by - ay };
    double lo = 0.0, hi = 1.0;
    for (int k = 0; k < 2; k++) {
        if (go[k] == 0.0) {
            if (!(from[k] >= box[k] && from[k] <= box[k + 2])) return false;
            continue;
        }
        const double a = (box[k] - from[k]) / go[k], b = (box[k + 2] - from[k]) / go[k];
        lo = fmax(lo, fmin(a, b));
        hi = fmin(hi, fmax(a, b));
    }
    *t0 = lo;
    *t1 = hi;
    return lo <= hi;
}

/* Cuts the lines to a box around the page, so far that no end shows: one that comes from very far would count in rows where it is not */
static void long_lines_cut(long_lines *g, pgb_mat m, const double *box) {
    long_lines out = {0};
    if (g->failed || !long_room(&out, g->n_pts)) { g->failed = true; free(out.vx); free(out.vy); free(out.v); return; }
    for (size_t li = 0; li < g->n && !out.failed; li++) {
        const long_line l = g->v[li];
        const double *const x = g->vx + l.at, *const y = g->vy + l.at;
        bool all_in = true;
        size_t from = 0; /* a closed one is walked from a vertex that is out */
        for (size_t i = 0; i < l.n && all_in; i++) {
            const double px = m.a * x[i] + m.c * y[i] + m.e, py = m.b * x[i] + m.d * y[i] + m.f;
            if (px >= box[0] && px <= box[2] && py >= box[1] && py <= box[3]) continue;
            all_in = false;
            from = l.closed ? i : 0;
        }
        if (!long_room(&out, 2u * l.n + 2u)) break;
        if (all_in) {
            memcpy(out.vx + out.n_pts, x, l.n * sizeof(double));
            memcpy(out.vy + out.n_pts, y, l.n * sizeof(double));
            long_add(&out, l.n, l.closed);
            continue;
        }
        const size_t n_seg = l.closed ? l.n : l.n - 1u;
        size_t run = 0;
        for (size_t k = 0; k <= n_seg; k++) {
            const size_t i = (from + k) % l.n, j = i + 1u == l.n ? 0 : i + 1u;
            double ax = x[i], ay = y[i], bx = x[j], by = y[j], t0, t1;
            const bool turned = ax > bx || (ax == bx && ay > by); /* the cut is the same in both directions */
            if (turned) { double t = ax; ax = bx; bx = t; t = ay; ay = by; by = t; }
            const bool in = k < n_seg && long_within(box, m.a * ax + m.c * ay + m.e, m.b * ax + m.d * ay + m.f, m.a * bx + m.c * by + m.e, m.b * bx + m.d * by + m.f, &t0, &t1);
            bool goes_on = false;
            if (in) {
                double p[2][2] = { { t0 > 0.0 ? ax + (bx - ax) * t0 : ax, t0 > 0.0 ? ay + (by - ay) * t0 : ay },
                                   { t1 < 1.0 ? ax + (bx - ax) * t1 : bx, t1 < 1.0 ? ay + (by - ay) * t1 : by } };
                const int a = turned ? 1 : 0;
                if (run == 0) { out.vx[out.n_pts] = p[a][0]; out.vy[out.n_pts] = p[a][1]; run = 1; }
                if (p[0][0] != p[1][0] || p[0][1] != p[1][1]) {
                    out.vx[out.n_pts + run] = p[!a][0];
                    out.vy[out.n_pts + run++] = p[!a][1];
                }
                goes_on = turned ? t0 <= 0.0 : t1 >= 1.0;
            }
            if (!goes_on && run > 0) {
                if (run > 1 && long_room(&out, 2u * (n_seg - k) + 2u)) long_add(&out, run, false);
                run = 0;
                if (out.failed || !long_room(&out, 2u * (n_seg - k) + 2u)) break;
            }
        }
    }
    out.failed |= g->failed;
    free(g->vx); free(g->vy); free(g->v);
    *g = out;
}

/* Draws and frees them. False if there was no room for it */
static bool long_lines_draw(long_lines *g, pgb_surface *surf, pgb_mat ctm, double half_w, int line_cap, int line_join, double miter_limit,
                            float r, float gr, float b, float alpha, pgb_blend_mode bm, const uint8_t *smask, int nthreads) {
    enum { BAND = 1 << 17, AT_ONCE = 16 }; /* segments that make a band, and bands that are outlined together */
    const double reach = (hypot(ctm.a, ctm.b) + hypot(ctm.c, ctm.d)) * half_w * fmax(line_join == 0 ? miter_limit : 1.0, 1.5) + 2.0;
    int cx0, y_min, cx1, y_max;
    pgb_surf_clip_bounds(surf, &cx0, &y_min, &cx1, &y_max);
    const int rows = PGB_MAX(y_max - y_min, 0);
    long_lines_cut(g, ctm, (const double[4]){ cx0 - 2.0 * reach - 8.0, y_min - 2.0 * reach - 8.0, cx1 + 2.0 * reach + 8.0, y_max + 2.0 * reach + 8.0 });
    float *const y = (float *)malloc((g->n_pts + 1u) * sizeof(float));
    size_t *const starts = (size_t *)calloc((size_t)rows + 1u, sizeof(size_t)), *const ends = (size_t *)calloc((size_t)rows + 1u, sizeof(size_t));
    const bool ok = y && starts && ends && !g->failed;
    for (size_t li = 0; ok && li < g->n; li++) {
        long_line *const l = &g->v[li];
        for (size_t i = l->at; i < l->at + l->n; i++) {
            const double on = ctm.b * g->vx[i] + ctm.d * g->vy[i] + ctm.f;
            y[i] = isfinite(on) ? (float)pgb_clampd(on, -1e9, 1e9) : 0.0f;
            l->y0 = PGB_MIN(l->y0, y[i]);
            l->y1 = PGB_MAX(l->y1, y[i]);
        }
        const size_t n_seg = l->n == 1 || l->closed ? l->n : l->n - 1u;
        for (size_t i = 0; i < n_seg; i++) {
            const float ya = y[l->at + i], yb = y[l->at + (i + 1u == l->n ? 0 : i + 1u)];
            const double lo = PGB_MIN(ya, yb) - reach - 1.0 - y_min, hi = PGB_MAX(ya, yb) + reach + 1.0 - y_min;
            if (hi < 0.0 || lo >= rows) continue;
            starts[lo > 0.0 ? (int)lo : 0]++;
            ends[hi < rows - 1 ? (int)hi : rows - 1]++;
        }
    }
    const long_stroke s = { g->vx, g->vy, y, g->v, g->n, half_w, miter_limit, 0.01 / pgb_mat_scale(ctm), line_cap, line_join };
    const int at_once = PGB_MAX(1, PGB_MIN(2 * nthreads, AT_ONCE));
    size_t held = 0; /* segments of the row before that go on in the next */
    for (int row = 0; ok && row < rows;) {
        int cut[AT_ONCE + 1], n = 0;
        pgb_path out[AT_ONCE];
        cut[0] = y_min + row;
        for (; n < at_once && row < rows; n++) {
            size_t in = held;
            do {
                in += starts[row];
                held += starts[row] - ends[row];
                row++;
            } while (row < rows && in + starts[row] <= BAND);
            cut[n + 1] = y_min + row;
            pgb_path_init(&out[n]);
        }
        long_bands c = { &s, cut, out, reach };
        pgb_parallel_for_work(n, nthreads, (uint64_t)n * BAND * 40u, long_bands_task, &c);
        for (int i = 0; i < n; i++) {
            out[i].piled = true;
            if (out[i].subs_len > 0) {
                raster_fill_impl(surf, NULL, false, surf->w, surf->h, &out[i], ctm, false, r, gr, b, alpha, bm, smask, nthreads, cut[i], cut[i + 1], NULL, NULL);
            }
            pgb_path_free(&out[i]);
        }
    }
    free(y); free(starts); free(ends);
    free(g->vx); free(g->vy); free(g->v);
    *g = (long_lines){0};
    return ok;
}

static bool raster_stroke_long(pgb_surface *surf, const pgb_path *path, pgb_mat ctm, double line_width, int line_cap, int line_join,
                               double miter_limit, float r, float g, float b, float alpha, pgb_blend_mode bm, const uint8_t *smask, int nthreads) {
    const double half_w = 0.5 * line_width, same = fmin(1e-9, 1e-9 / pgb_mat_scale(ctm)), thin = 0.05;
    long_lines all = {0};
    size_t total = 0;
    for (size_t i = 0; i < path->subs_len; i++) total += stroke_vertices_most(path, &path->subs[i]);
    long_room(&all, total);
    for (size_t si = 0; !all.failed && si < path->subs_len; si++) {
        const pgb_subpath *const sp = &path->subs[si];
        if (sp->count == 0 || !long_room(&all, 0)) continue;
        double *const x = all.vx + all.n_pts, *const y = all.vy + all.n_pts;
        size_t n = stroke_vertices(path, sp, ctm, same, thin, x, y);
        n = stroke_drop_flat(x, y, n, ctm, half_w);
        if (n == 0 || (n == 1 && !((sp->count >= 2 || sp->closed) && line_cap == 1))) continue;
        long_add(&all, n, sp->closed && n > 1);
    }
    return long_lines_draw(&all, surf, ctm, half_w, line_cap, line_join, miter_limit, r, g, b, alpha, bm, smask, nthreads);
}

static void raster_stroke(pgb_surface *surf, const pgb_path *path, pgb_mat ctm,
                          double line_width, int line_cap, int line_join,
                          double miter_limit,
                          const double *dash, int dash_len, double dash_phase,
                          float r, float g, float b, float alpha,
                          pgb_blend_mode bm, const uint8_t *smask, int nthreads) {
    if (!path || path->subs_len == 0) return;

    if (!isfinite(miter_limit) || miter_limit <= 0.0) miter_limit = 10.0;
    else if (miter_limit < 1.0) miter_limit = 1.0;

    double scale = pgb_mat_scale(ctm);
    if (!isfinite(scale) || scale <= 1e-18) return;
    double wpx = line_width * scale;
    if (PGB_UNLIKELY(surf && surf->track_dirty)) {
        double bx0 = 1e30, by0 = 1e30, bx1 = -1e30, by1 = -1e30;
        bool ok_bb = true;
        for (size_t si = 0; si < path->subs_len; si++) {
            const pgb_subpath *sp = &path->subs[si];
            for (uint32_t k = 0; k < sp->count; k++) {
                double dx, dy;
                pgb_mat_apply(ctm, path->pts[sp->start + k].x, path->pts[sp->start + k].y, &dx, &dy);
                if (!isfinite(dx) || !isfinite(dy)) { ok_bb = false; break; }
                if (dx < bx0) bx0 = dx;
                if (dx > bx1) bx1 = dx;
                if (dy < by0) by0 = dy;
                if (dy > by1) by1 = dy;
            }
            if (!ok_bb) break;
        }
        if (ok_bb && bx0 <= bx1 && by0 <= by1) {
            double pad = 0.5 * (isfinite(wpx) && wpx > 0.0 ? wpx : PGB_THINNEST_PX) * fmax(miter_limit, 1.5) + 4.0;
            pgb_surface_mark_dirty(surf, pgb_ifloor(bx0 - pad), pgb_ifloor(by0 - pad),
                                   pgb_iceil(bx1 + pad), pgb_iceil(by1 + pad));
        } else {
            pgb_surface_mark_dirty_full(surf);
        }
    }
    if (!isfinite(wpx) || wpx <= 0.0) {
        wpx = PGB_THINNEST_PX;
        if (dash_len <= 0) { /* that pixel is the same in every direction, also when the CTM stretches */
            pgb_path page;
            pgb_path_init(&page);
            pgb_path_through(path, ctm, &page);
            pgb_raster_stroke(surf, &page, pgb_mat_ident(), PGB_THINNEST_PX, line_cap, line_join, miter_limit,
                              NULL, 0, 0.0, r, g, b, alpha, bm, smask, nthreads);
            pgb_path_free(&page);
            return;
        }
        line_width = wpx / scale;
    }

    float eff_alpha = alpha;
    bool has_dash = false;
    bool use_dash_moments = false;
    double d_stk[3 * 64], *d_arr = d_stk, *d_heap = NULL; /* the pattern, and twice as much for dash_moments_init */
    int d_cnt = 0;
    double total_p = 0.0, on_p = 0.0;
    pgb_dash_moments dm;
    memset(&dm, 0, sizeof(dm));
    pgb_mat inv_ctm = pgb_mat_ident();
    double det_abs = fabs(ctm.a * ctm.d - ctm.b * ctm.c);
    bool ctm_inv_ok = (det_abs > 1e-18 && pgb_mat_invert(ctm, &inv_ctm));

    if (dash && dash_len > 0) {
        int raw_n = dash_len > (1 << 24) ? (1 << 24) : dash_len;
        if (raw_n > 32) {
            d_heap = (double *)malloc((size_t)raw_n * 6u * sizeof(double));
            if (d_heap) d_arr = d_heap; else raw_n = 32;
        }
        if (raw_n & 1) {
            for (int i = 0; i < raw_n; i++) {
                double v = (isfinite(dash[i]) && dash[i] > 0.0) ? dash[i] : 0.0;
                d_arr[i] = v;
                d_arr[i + raw_n] = v;
            }
            d_cnt = raw_n * 2;
        } else {
            for (int i = 0; i < raw_n; i++) {
                d_arr[i] = (isfinite(dash[i]) && dash[i] > 0.0) ? dash[i] : 0.0;
            }
            d_cnt = raw_n;
        }
        for (int i = 0; i < d_cnt; i++) {
            total_p += d_arr[i];
            if ((i & 1) == 0) on_p += d_arr[i];
        }
        if (total_p > 0.0) {
            has_dash = true;
            if (line_cap == 0 && ctm_inv_ok) {
                dash_moments_init(&dm, d_arr, d_cnt, d_arr + d_cnt);
                use_dash_moments = (dm.T > 0.0);
            } else if (total_p * scale < 0.002) {
                /* Micro-dash with round/square cap: if cap extension fills gaps, duty -> 1.0 */
                double eff_on = on_p;
                if (line_cap == 1 || line_cap == 2) {
                    int n_dashes = d_cnt / 2;
                    eff_on += (double)n_dashes * line_width;
                    if (eff_on > total_p) eff_on = total_p;
                }
                eff_alpha *= (float)(eff_on / total_p);
                has_dash = false;
            }
        }
    }
    if (eff_alpha <= 1e-6f) { free(d_heap); return; }

    /* Check if CTM is isotropic (uniform scale + rotation/reflection) */
    double l1_2 = ctm.a * ctm.a + ctm.b * ctm.b;
    double l2_2 = ctm.c * ctm.c + ctm.d * ctm.d;
    double dot12 = ctm.a * ctm.c + ctm.b * ctm.d;
    bool isotropic = (fabs(dot12) <= 1e-6 * (l1_2 + l2_2 + 1e-18) &&
                      fabs(l1_2 - l2_2) <= 1e-5 * (l1_2 + l2_2 + 1e-18));

    if (path->pts_len > MAX_STROKE_PTS && !has_dash &&
        raster_stroke_long(surf, path, ctm, line_width, line_cap, line_join, miter_limit, r, g, b, eff_alpha, bm, smask, nthreads)) {
        free(d_heap);
        return;
    }

    /* All that a stroke covers, in one outline; not needed for a single segment, that is a box or a capsule */
    size_t n_seg = 0;
    for (size_t i = 0; i < path->subs_len && n_seg < 2; i++) n_seg += path->subs[i].count > 1 ? path->subs[i].count - (path->subs[i].closed ? 0u : 1u) : 0;
    bool use_outline = !isotropic || n_seg > 1 || path->n_bends > 0 || (has_dash && wpx >= 0.75);
    long_lines many = {0}; /* the dashes of a path of very many vertices, that are not resolved in one outline */
    const bool gather = has_dash && path->pts_len > MAX_STROKE_PTS;
    use_outline |= gather;
    /* Under this, in user space, two points are one, and a dash is over */
    const double same = fmin(1e-9, 1e-9 / scale), tiny = has_dash ? fmin(1e-12, 1e-12 * total_p) : 1e-12;

    pgb_path outline;
    bool outline_inited = false;
    mom_seg *m_segs = NULL;
    size_t m_len = 0, m_cap = 0;
    size_t *m_ht = NULL;
    size_t m_ht_cap = 0;
    double half_w = 0.5 * line_width;
    double tol_u = 0.01 / scale; /* of an arc from its chords: under 3 levels in 255 */

    const uint64_t stroke_work = (uint64_t)path->pts_len * 40u;
    if (!has_dash && use_outline && path->subs_len >= 64 && pgb_parallel_worth(stroke_work, nthreads)) {
        int nb = nthreads < 16 ? nthreads : 16;
        if ((size_t)nb > path->subs_len) nb = (int)path->subs_len;
        size_t s_lo[16], s_hi[16];
        pgb_path parts[16];
        int n_parts = 0;
        size_t cur_s = 0, acc_pts = 0;
        for (int b = 0; b < nb && cur_s < path->subs_len; b++) {
            size_t target = (path->pts_len * (size_t)(b + 1)) / (size_t)nb;
            size_t s0 = cur_s;
            while (cur_s < path->subs_len && (b == nb - 1 || cur_s == s0 || acc_pts < target)) {
                acc_pts += path->subs[cur_s++].count;
            }
            s_lo[n_parts] = s0;
            s_hi[n_parts] = cur_s;
            pgb_path_init(&parts[n_parts]);
            n_parts++;
        }
        stroke_outline_ctx sctx = {
            path, parts, s_lo, s_hi, ctm, same, half_w, tol_u, line_cap, line_join, miter_limit
        };
        pgb_parallel_for_work(n_parts, nthreads, stroke_work, stroke_outline_chunk_task, &sctx);
        size_t tot_pts = 0, tot_subs = 0;
        for (int b = 0; b < n_parts; b++) {
            tot_pts += parts[b].pts_len;
            tot_subs += parts[b].subs_len;
        }
        if (tot_subs > 0) {
            pgb_path_init(&outline);
            outline_inited = true;
            outline.pts = (pgb_pt *)malloc(tot_pts * sizeof(pgb_pt));
            outline.subs = (pgb_subpath *)malloc(tot_subs * sizeof(pgb_subpath));
            if (outline.pts && outline.subs) {
                outline.pts_cap = tot_pts;
                outline.subs_cap = tot_subs;
                size_t po = 0, so = 0;
                for (int b = 0; b < n_parts; b++) {
                    if (parts[b].pts_len > 0) {
                        memcpy(outline.pts + po, parts[b].pts, parts[b].pts_len * sizeof(pgb_pt));
                    }
                    for (size_t k = 0; k < parts[b].subs_len; k++) {
                        pgb_subpath sp = parts[b].subs[k];
                        sp.start += (uint32_t)po;
                        outline.subs[so++] = sp;
                    }
                    po += parts[b].pts_len;
                }
                outline.pts_len = po;
                outline.subs_len = so;
            } else {
                pgb_path_free(&outline);
                outline_inited = false;
            }
        }
        for (int b = 0; b < n_parts; b++) pgb_path_free(&parts[b]);
        if (outline_inited) {
            if (outline.subs_len > 0) {
                outline.piled = true;
                pgb_raster_fill(surf, &outline, ctm, false, r, g, b, eff_alpha, bm, smask, nthreads);
            }
            pgb_path_free(&outline);
        }
        free(d_heap);
        return;
    }

    for (size_t si = 0; si < path->subs_len; si++) {
        const pgb_subpath *sp = &path->subs[si];
        if (sp->count == 0) continue;

        /* Clean consecutive duplicate vertices in user space to detect degenerate zero-length subpaths */
        double vx_stk[64], vy_stk[64];
        size_t cap_v = stroke_vertices_most(path, sp);
        double *vx = (cap_v <= 64) ? vx_stk : (double *)malloc(cap_v * sizeof(double));
        double *vy = (cap_v <= 64) ? vy_stk : (double *)malloc(cap_v * sizeof(double));
        if (!vx || !vy) {
            if (vx != vx_stk) free(vx);
            if (vy != vy_stk) free(vy);
            continue;
        }
        size_t nv = stroke_vertices(path, sp, ctm, same, 0.0, vx, vy);

        if (!has_dash) nv = stroke_drop_flat(vx, vy, nv, ctm, half_w);

        /* Degenerate zero-length subpath (count==1 closed, count==2 coincident, or count>=3 all coincident!) */
        if (nv == 1) {
            if ((sp->count >= 2 || sp->closed) && line_cap == 1) {
                bool dot_on = true;
                if (has_dash) {
                    double ph = fmod(dash_phase, total_p);
                    if (ph < 0.0) ph += total_p;
                    int di = 0;
                    while (di < d_cnt - 1 && (ph > d_arr[di] || (ph == d_arr[di] && ph > 0.0))) { ph -= d_arr[di]; di++; }
                    dot_on = ((di & 1) == 0);
                }
                if (dot_on) {
                    if (use_outline) {
                        if (!outline_inited) { pgb_path_init(&outline); outline_inited = true; }
                        stroke_emit_round_dot_path(&outline, vx[0], vy[0], half_w, tol_u);
                    } else {
                        draw_round_dot(surf, vx[0], vy[0], half_w, tol_u, ctm,
                                               r, g, b, eff_alpha, bm, smask, nthreads);
                    }
                }
            }
            if (vx != vx_stk) free(vx);
            if (vy != vy_stk) free(vy);
            continue;
        }
        if (nv < 2) {
            if (vx != vx_stk) free(vx);
            if (vy != vy_stk) free(vy);
            continue;
        }

        size_t nseg = sp->closed ? nv : (nv - 1);

        if (!has_dash) {
            if (use_outline) {
                if (!outline_inited) { pgb_path_init(&outline); outline_inited = true; }
                stroke_emit_polyline_outline(&outline, vx, vy, nv, sp->closed, 0,
                                             half_w, line_cap, line_join, miter_limit, tol_u);
            } else {
                for (size_t i = 0; i < nseg; i++) {
                    size_t j = (i + 1 == nv) ? 0 : (i + 1);
                    double x0, y0, x1, y1;
                    pgb_mat_apply(ctm, vx[i], vy[i], &x0, &y0);
                    pgb_mat_apply(ctm, vx[j], vy[j], &x1, &y1);
                    draw_segment_analytic(surf, x0, y0, x1, y1, wpx, line_cap, r, g, b, eff_alpha, bm, smask);
                }
            }
        } else {
            /* Compute total subpath length to pick between O(1) moment integration and explicit dash subdivision */
            double sub_len = 0.0, seen_len = 0.0; /* all of it, and what can touch the page */
            const double reach = (hypot(ctm.a, ctm.b) + hypot(ctm.c, ctm.d)) * half_w * fmax(miter_limit, 1.5) + 2.0;
            for (size_t i = 0; i < nseg; i++) {
                size_t j = (i + 1 == nv) ? 0 : (i + 1);
                double l = hypot(vx[j] - vx[i], vy[j] - vy[i]), t0, t1;
                sub_len += l;
                stroke_on_page(surf, ctm, vx[i], vy[i], vx[j], vy[j], l, reach, &t0, &t1);
                if (t1 > t0) seen_len += t1 - t0;
            }
            const double seen_periods = seen_len / total_p;
            const double seen_points = seen_periods * (d_cnt / 2) *
                                       (line_cap == 1 ? 2.0 * stroke_arc_steps(half_w, M_PI, tol_u, 8) : 4.0);
            /* A few dashes in a clip that takes pixels in part are measured one by one: see line_in_clip */
            const bool in_thin = !gather && nv == 2 && surf->clip_of && total_p * scale > 4.0 && seen_periods < 512.0 && pgb_mask_ref_edges(surf->clip_of);
            bool sub_use_moments = use_dash_moments && !in_thin &&
                ((nv == 2 && !sp->closed) || total_p * scale <= 4.0 || (sub_len / dm.T) > 1024.0 || !use_outline);

            if (sub_use_moments) {
                double cur_phase = fmod(dash_phase, dm.T);
                if (cur_phase < 0.0) cur_phase += dm.T;
                for (size_t i = 0; i < nseg; i++) {
                    size_t j = (i + 1 == nv) ? 0 : (i + 1);
                    double sx0 = vx[i], sy0 = vy[i], sx1 = vx[j], sy1 = vy[j];
                    double slen = hypot(sx1 - sx0, sy1 - sy0);
                    double seg_phase = cur_phase;
                    cur_phase = fmod(cur_phase + slen, dm.T);
                    if (slen < 1e-12) continue;
                    /* Deduplicate identical segments within the same stroke object (ISO §8.5.3.2 set union) */
                    if (m_len * 2 >= m_ht_cap) {
                        size_t ncap = m_ht_cap ? m_ht_cap * 2 : 64;
                        size_t *nht = (size_t *)calloc(ncap, sizeof(size_t));
                        if (nht) {
                            for (size_t k = 0; k < m_len; k++) {
                                uint64_t kh = mom_seg_hash(m_segs[k].ux0, m_segs[k].uy0, m_segs[k].ux1, m_segs[k].uy1, m_segs[k].phase);
                                size_t slot = (size_t)(kh & (ncap - 1));
                                while (nht[slot]) slot = (slot + 1) & (ncap - 1);
                                nht[slot] = k + 1;
                            }
                            free(m_ht);
                            m_ht = nht;
                            m_ht_cap = ncap;
                        }
                    }
                    bool dup = false;
                    if (m_ht) {
                        uint64_t h = mom_seg_hash(sx0, sy0, sx1, sy1, seg_phase);
                        size_t slot = (size_t)(h & (m_ht_cap - 1));
                        while (m_ht[slot]) {
                            const mom_seg *ex_s = &m_segs[m_ht[slot] - 1];
                            if (ex_s->ux0 == sx0 && ex_s->uy0 == sy0 && ex_s->ux1 == sx1 && ex_s->uy1 == sy1 &&
                                ex_s->phase == seg_phase) {
                                dup = true;
                                break;
                            }
                            slot = (slot + 1) & (m_ht_cap - 1);
                        }
                        if (!dup) {
                            if (m_len == m_cap) {
                                size_t nc = m_cap ? m_cap * 2 : 32;
                                mom_seg *ns = (mom_seg *)realloc(m_segs, nc * sizeof(mom_seg));
                                if (!ns) continue;
                                m_segs = ns;
                                m_cap = nc;
                            }
                            m_segs[m_len] = (mom_seg){
                                .ux0 = sx0, .uy0 = sy0, .ux1 = sx1, .uy1 = sy1,
                                .lw = line_width, .phase = seg_phase
                            };
                            m_ht[slot] = ++m_len;
                        }
                    } else {
                        draw_dashed_segment_moments(surf, sx0, sy0, sx1, sy1, line_width,
                                                    ctm, inv_ctm, det_abs, &dm, seg_phase,
                                                    r, g, b, eff_alpha, bm, smask);
                    }
                }
            } else if (!(seen_periods <= 16384.0 && seen_points <= 4e6)) {
                /* Extreme dash count with round/square cap: paint what they cover on average */
                double eff_on = on_p;
                if (line_cap == 1 || line_cap == 2) {
                    eff_on += (double)(d_cnt / 2) * line_width;
                    if (eff_on > total_p) eff_on = total_p;
                }
                float d_alpha = eff_alpha * (float)(eff_on / total_p);
                if (use_outline) {
                    pgb_path whole;
                    pgb_path_init(&whole);
                    stroke_emit_polyline_outline(&whole, vx, vy, nv, sp->closed, 0,
                                                 half_w, line_cap, line_join, miter_limit, tol_u);
                    whole.piled = true;
                    pgb_raster_fill(surf, &whole, ctm, false, r, g, b, d_alpha, bm, smask, nthreads);
                    pgb_path_free(&whole);
                }
                for (size_t i = 0; i < nseg && !use_outline; i++) {
                    size_t j = (i + 1 == nv) ? 0 : (i + 1);
                    double x0, y0, x1, y1;
                    pgb_mat_apply(ctm, vx[i], vy[i], &x0, &y0);
                    pgb_mat_apply(ctm, vx[j], vy[j], &x1, &y1);
                    draw_segment_analytic(surf, x0, y0, x1, y1, wpx, line_cap, r, g, b, d_alpha, bm, smask);
                }
            } else {
                /* Exact user-space dash subdivision preserving corner joins across vertices */
                double ph = fmod(dash_phase, total_p);
                if (ph < 0.0) ph += total_p;
                int di = 0;
                while (di < d_cnt - 1 && (ph > d_arr[di] || (ph == d_arr[di] && ph > 0.0))) { ph -= d_arr[di]; di++; }
                double rem = d_arr[di] - ph;
                bool on = ((di & 1) == 0);

                double cur_dx[128], cur_dy[128];
                size_t cur_n = 0;

                for (size_t i = 0; i < nseg; i++) {
                    size_t j = (i + 1 == nv) ? 0 : (i + 1);
                    double ux0 = vx[i], uy0 = vy[i];
                    double ux1 = vx[j], uy1 = vy[j];
                    double slen = hypot(ux1 - ux0, uy1 - uy0);
                    if (!(slen > 0.0)) continue;
                    double t = 0.0, seen0, seen1;
                    stroke_on_page(surf, ctm, ux0, uy0, ux1, uy1, slen, reach, &seen0, &seen1);
                    while (t < slen - fmin(1e-12, 1e-12 * slen)) {
                        /* Between two dashes and off the page: go on some whole periods */
                        if (!on && (t < seen0 || t > seen1)) {
                            const double off = floor(((t < seen0 && seen0 < seen1 ? seen0 : slen) - t) / total_p) - 1.0;
                            if (off >= 16.0) t += off * total_p;
                        }
                        if (rem <= tiny) {
                            /* A dash of no length is all caps: a dot, or a square along the line */
                            const bool dot = on && d_arr[di] <= tiny;
                            const double f0 = t / slen, px = ux0 + (ux1 - ux0) * f0, py = uy0 + (uy1 - uy0) * f0;
                            if (dot && line_cap == 2) {
                                const double hx = (ux1 - ux0) / slen * half_w, hy = (uy1 - uy0) / slen * half_w;
                                if (gather) {
                                    enum { SHORT = 1 << 20 }; /* what it is long is all of its caps */
                                    const double qx[2] = { px - hx / SHORT, px + hx / SHORT }, qy[2] = { py - hy / SHORT, py + hy / SHORT };
                                    long_dash(&many, qx, qy, 2);
                                } else if (use_outline) {
                                    if (!outline_inited) { pgb_path_init(&outline); outline_inited = true; }
                                    pgb_path_moveto(&outline, px - hx + hy, py - hy - hx);
                                    pgb_path_lineto(&outline, px + hx + hy, py + hy - hx);
                                    pgb_path_lineto(&outline, px + hx - hy, py + hy + hx);
                                    pgb_path_lineto(&outline, px - hx - hy, py - hy + hx);
                                    pgb_path_close(&outline);
                                } else {
                                    double x0, y0, x1, y1;
                                    pgb_mat_apply(ctm, px - hx, py - hy, &x0, &y0);
                                    pgb_mat_apply(ctm, px + hx, py + hy, &x1, &y1);
                                    draw_segment_analytic(surf, x0, y0, x1, y1, wpx, 0, r, g, b, eff_alpha, bm, smask);
                                }
                            } else if (dot && line_cap == 1) {
                                if (gather) {
                                    long_dash(&many, &px, &py, 1);
                                } else if (use_outline) {
                                    if (!outline_inited) { pgb_path_init(&outline); outline_inited = true; }
                                    stroke_emit_round_dot_path(&outline, px, py, half_w, tol_u);
                                } else {
                                    draw_round_dot(surf, px, py, half_w, tol_u, ctm,
                                                           r, g, b, eff_alpha, bm, smask, nthreads);
                                }
                            }
                            di = (di + 1) % d_cnt;
                            rem = d_arr[di];
                            on = ((di & 1) == 0);
                            continue;
                        }
                        double step = rem < (slen - t) ? rem : (slen - t);
                        if (t + step == t) break; /* too far away for a dash to have a place */
                        if (on && step > tiny) {
                            double f0 = t / slen, f1 = (t + step) / slen;
                            double ax = ux0 + (ux1 - ux0) * f0, ay = uy0 + (uy1 - uy0) * f0;
                            double bx = ux0 + (ux1 - ux0) * f1, by = uy0 + (uy1 - uy0) * f1;
                            if (step == slen - t) { bx = ux1; by = uy1; } /* the vertex itself */
                            if (use_outline) {
                                if (cur_n == 0) {
                                    cur_dx[0] = ax; cur_dy[0] = ay; cur_n = 1;
                                }
                                if (cur_n < 128) {
                                    cur_dx[cur_n] = bx; cur_dy[cur_n] = by; cur_n++;
                                } else { /* the next piece has the corner between both */
                                    if (gather) {
                                        long_dash(&many, cur_dx, cur_dy, cur_n);
                                    } else {
                                        if (!outline_inited) { pgb_path_init(&outline); outline_inited = true; }
                                        stroke_emit_polyline_outline(&outline, cur_dx, cur_dy, cur_n, false, 0,
                                                                     half_w, line_cap, line_join, miter_limit, tol_u);
                                    }
                                    cur_dx[0] = cur_dx[cur_n - 2]; cur_dy[0] = cur_dy[cur_n - 2];
                                    cur_dx[1] = cur_dx[cur_n - 1]; cur_dy[1] = cur_dy[cur_n - 1];
                                    cur_dx[2] = bx; cur_dy[2] = by; cur_n = 3;
                                }
                            } else {
                                double x0, y0, x1, y1;
                                pgb_mat_apply(ctm, ax, ay, &x0, &y0);
                                pgb_mat_apply(ctm, bx, by, &x1, &y1);
                                draw_segment_analytic(surf, x0, y0, x1, y1, wpx, line_cap, r, g, b, eff_alpha, bm, smask);
                            }
                        }
                        t += step;
                        rem -= step;
                        if (rem <= tiny) {
                            if (on && use_outline && cur_n >= 2) {
                                if (gather) {
                                    long_dash(&many, cur_dx, cur_dy, cur_n);
                                } else {
                                    if (!outline_inited) { pgb_path_init(&outline); outline_inited = true; }
                                    stroke_emit_polyline_outline(&outline, cur_dx, cur_dy, cur_n, false, 0,
                                                                 half_w, line_cap, line_join, miter_limit, tol_u);
                                }
                                cur_n = 0;
                            }
                            di = (di + 1) % d_cnt;
                            rem = d_arr[di];
                            on = ((di & 1) == 0);
                        }
                    }
                }
                if (gather && cur_n >= 2) {
                    long_dash(&many, cur_dx, cur_dy, cur_n);
                } else if (use_outline && cur_n >= 2) {
                    if (!outline_inited) { pgb_path_init(&outline); outline_inited = true; }
                    stroke_emit_polyline_outline(&outline, cur_dx, cur_dy, cur_n, false, 0,
                                                 half_w, line_cap, line_join, miter_limit, tol_u);
                }
            }
        }

        if (vx != vx_stk) free(vx);
        if (vy != vy_stk) free(vy);
    }

    if (m_len > 0) {
        draw_dashed_moments_batch(surf, m_segs, m_len, ctm, inv_ctm, det_abs, &dm,
                                  r, g, b, eff_alpha, bm, smask, nthreads);
    }
    free(m_segs);
    free(m_ht);

    if (outline_inited) {
        if (outline.subs_len > 0) {
            outline.piled = true;
            pgb_raster_fill(surf, &outline, ctm, false, r, g, b, eff_alpha, bm, smask, nthreads);
        }
        pgb_path_free(&outline);
    }
    if (gather) long_lines_draw(&many, surf, ctm, half_w, line_cap, line_join, miter_limit, r, g, b, eff_alpha, bm, smask, nthreads);
    free(d_heap);
}

void pgb_raster_stroke(pgb_surface *surf, const pgb_path *path, pgb_mat ctm, double line_width, int line_cap, int line_join, double miter_limit,
                       const double *dash, int dash_len, double dash_phase, float r, float g, float b, float alpha,
                       pgb_blend_mode bm, const uint8_t *smask, int nthreads) {
    if (!path || !surf) return;
    inside_all in;
    int box[4];
    bool rim = false;
    if (surf->inside && surf->clip_of) {
        const double reach = 0.5 * fabs(line_width) * PGB_MAX(line_join == 0 ? (miter_limit > 0.0 ? miter_limit : 10.0) : 1.0, 1.5) *
                             hypot(hypot(ctm.a, ctm.b), hypot(ctm.c, ctm.d)) + 3.0;
        inside_path_box(surf, path, ctm, reach, box);
        rim = inside_take_all(surf, box, nthreads, &in);
    }
    raster_stroke(surf, path, ctm, line_width, line_cap, line_join, miter_limit, dash, dash_len, dash_phase, r, g, b, alpha, bm, smask, nthreads);
    if (rim) inside_give_all(&in, nthreads);
}

typedef enum stroke_plan_kind {
    STROKE_PLAN_EMPTY = 0,
    STROKE_PLAN_FILL  = 1,
    STROKE_PLAN_SEG   = 2
} stroke_plan_kind;

struct pgb_stroke_plan {
    stroke_plan_kind kind;
    pgb_fill_plan *fp;
    pgb_surface *surf;
    pgb_clip_state clip;
    double x0, y0, x1, y1, wpx;
    int line_cap;
    int y_min, y_max;
    float r, g, b, alpha;
    pgb_blend_mode bm;
    const uint8_t *smask;
};

pgb_stroke_plan *pgb_raster_stroke_plan(pgb_surface *surf, pgb_clip_state clip, const pgb_path *path, pgb_mat ctm,
                                        double line_width, int line_cap, int line_join, double miter_limit,
                                        const double *dash, int dash_len, double dash_phase,
                                        float r, float g, float b, float alpha, pgb_blend_mode bm, const uint8_t *smask,
                                        pgb_plan_room *room) {
    if (!path || path->subs_len == 0) {
        pgb_stroke_plan *sp = (pgb_stroke_plan *)plan_room_take(room, sizeof(*sp));
        if (sp) memset(sp, 0, sizeof(*sp));
        return sp;
    }
    if (!isfinite(miter_limit) || miter_limit <= 0.0) miter_limit = 10.0;
    else if (miter_limit < 1.0) miter_limit = 1.0;

    double scale = pgb_mat_scale(ctm);
    if (!isfinite(scale) || scale <= 1e-18) {
        pgb_stroke_plan *sp = (pgb_stroke_plan *)plan_room_take(room, sizeof(*sp));
        if (sp) memset(sp, 0, sizeof(*sp));
        return sp;
    }
    double wpx = line_width * scale;
    if (!isfinite(wpx) || wpx <= 0.0) {
        if (dash_len > 0) return NULL;
        /* Hairline 0-width solid stroke: transform to device space at PGB_THINNEST_PX just like pgb_raster_stroke */
        pgb_path page;
        pgb_path_init(&page);
        pgb_path_through(path, ctm, &page);
        pgb_stroke_plan *res = pgb_raster_stroke_plan(surf, clip, &page, pgb_mat_ident(), PGB_THINNEST_PX,
                                                      line_cap, line_join, miter_limit, NULL, 0, 0.0,
                                                      r, g, b, alpha, bm, smask, room);
        pgb_path_free(&page);
        return res;
    }

    /* Handle dashes: reject complex moment-dashes to fall back cleanly to pgb_raster_stroke */
    float eff_alpha = alpha;
    bool has_dash = false;
    double d_stk[64], *d_arr = d_stk;
    int d_cnt = 0;
    double total_p = 0.0, on_p = 0.0;
    if (dash && dash_len > 0) {
        if (dash_len > 32) return NULL;
        if (dash_len & 1) {
            for (int i = 0; i < dash_len; i++) {
                double v = (isfinite(dash[i]) && dash[i] > 0.0) ? dash[i] : 0.0;
                d_arr[i] = v;
                d_arr[i + dash_len] = v;
            }
            d_cnt = dash_len * 2;
        } else {
            for (int i = 0; i < dash_len; i++) {
                d_arr[i] = (isfinite(dash[i]) && dash[i] > 0.0) ? dash[i] : 0.0;
            }
            d_cnt = dash_len;
        }
        for (int i = 0; i < d_cnt; i++) {
            total_p += d_arr[i];
            if ((i & 1) == 0) on_p += d_arr[i];
        }
        if (total_p > 0.0) {
            double det_abs = fabs(ctm.a * ctm.d - ctm.b * ctm.c);
            pgb_mat inv_tmp;
            bool ctm_inv_ok = (det_abs > 1e-18 && pgb_mat_invert(ctm, &inv_tmp));
            if (line_cap == 0 && ctm_inv_ok) return NULL; /* moment-dash path handled directly */
            if (total_p * scale < 0.002) {
                double eff_on = on_p;
                if (line_cap == 1 || line_cap == 2) {
                    eff_on += (double)(d_cnt / 2) * line_width;
                    if (eff_on > total_p) eff_on = total_p;
                }
                eff_alpha *= (float)(eff_on / total_p);
            } else {
                has_dash = true;
            }
        }
    }
    if (eff_alpha <= 1e-6f) {
        pgb_stroke_plan *sp = (pgb_stroke_plan *)plan_room_take(room, sizeof(*sp));
        if (sp) memset(sp, 0, sizeof(*sp));
        return sp;
    }

    double l1_2 = ctm.a * ctm.a + ctm.b * ctm.b;
    double l2_2 = ctm.c * ctm.c + ctm.d * ctm.d;
    double dot12 = ctm.a * ctm.c + ctm.b * ctm.d;
    bool isotropic = (fabs(dot12) <= 1e-6 * (l1_2 + l2_2 + 1e-18) &&
                      fabs(l1_2 - l2_2) <= 1e-5 * (l1_2 + l2_2 + 1e-18));
    size_t n_seg = 0;
    for (size_t i = 0; i < path->subs_len && n_seg < 2; i++) {
        n_seg += path->subs[i].count > 1 ? path->subs[i].count - (path->subs[i].closed ? 0u : 1u) : 0;
    }
    bool use_outline = !isotropic || n_seg > 1 || path->n_bends > 0 || (has_dash && wpx >= 0.75);
    if (path->pts_len > MAX_STROKE_PTS) return NULL; /* see raster_stroke_long */
    if (has_dash) return NULL; /* keep dashed strokes on direct path for bit-exact parity */
    const double same = fmin(1e-9, 1e-9 / scale);
    double half_w = 0.5 * line_width;
    double tol_u = 0.01 / scale;

    if (!use_outline) {
        /* Single isotropic segment: plan directly as analytic row-clipped segment */
        if (path->subs_len != 1) return NULL;
        const pgb_subpath *sub = &path->subs[0];
        if (sub->count < 2 || sub->closed) return NULL;
        const pgb_pt *pts = path->pts + sub->start;
        double vx_s[16], vy_s[16];
        if (sub->count > 16) return NULL;
        size_t nv = 0;
        for (size_t i = 0; i < sub->count; i++) {
            double px = pts[i].x, py = pts[i].y;
            if (!isfinite(px) || !isfinite(py)) continue;
            if (nv == 0 || hypot(px - vx_s[nv - 1], py - vy_s[nv - 1]) > same) {
                vx_s[nv] = px; vy_s[nv] = py; nv++;
            }
        }
        if (nv != 2) return NULL;
        double x0, y0, x1, y1;
        pgb_mat_apply(ctm, vx_s[0], vy_s[0], &x0, &y0);
        pgb_mat_apply(ctm, vx_s[1], vy_s[1], &x1, &y1);
        if (!isfinite(x0) || !isfinite(y0) || !isfinite(x1) || !isfinite(y1)) return NULL;
        line_in_clip(clip.of, &x0, &y0, &x1, &y1, &wpx, &line_cap);
        double hw_px = 0.5 * fmin(wpx, (double)(surf->w + surf->h) * 2.0);
        double pad = (line_cap == 2 ? hw_px * M_SQRT2 : hw_px) + 1.5;
        double fy0 = fmin(y0, y1) - pad, fy1 = fmax(y0, y1) + pad;
        int iy0 = fy0 > 0.0 ? pgb_ifloor(fy0) : 0;
        int iy1 = fy1 < (double)surf->h ? pgb_iceil(fy1) : surf->h;
        if (clip.clip && clip.bounded) {
            if (clip.y0 > iy0) iy0 = clip.y0;
            if (clip.y0 + clip.h < iy1) iy1 = clip.y0 + clip.h;
        }
        pgb_stroke_plan *sp = (pgb_stroke_plan *)plan_room_take(room, sizeof(*sp));
        if (!sp) return NULL;
        memset(sp, 0, sizeof(*sp));
        if (iy0 < iy1) {
            sp->kind = STROKE_PLAN_SEG;
            sp->surf = surf; sp->clip = clip;
            sp->x0 = x0; sp->y0 = y0; sp->x1 = x1; sp->y1 = y1;
            sp->wpx = wpx; sp->line_cap = line_cap;
            sp->y_min = iy0; sp->y_max = iy1;
            sp->r = r; sp->g = g; sp->b = b; sp->alpha = eff_alpha;
            sp->bm = bm; sp->smask = smask;
        }
        return sp;
    }

    /* Outline stroke: emit exact same polyline/round-dot outline as pgb_raster_stroke and build a fill plan! */
    pgb_path outline;
    pgb_path_init(&outline);
    for (size_t si = 0; si < path->subs_len; si++) {
        const pgb_subpath *sub = &path->subs[si];
        if (sub->count == 0) continue;
        double vx_stk[64], vy_stk[64];
        const size_t cap_v = stroke_vertices_most(path, sub);
        double *vx = cap_v <= 64 ? vx_stk : (double *)malloc(cap_v * sizeof(double));
        double *vy = cap_v <= 64 ? vy_stk : (double *)malloc(cap_v * sizeof(double));
        if (!vx || !vy) {
            if (vx != vx_stk) free(vx);
            if (vy != vy_stk) free(vy);
            pgb_path_free(&outline);
            return NULL;
        }
        size_t nv = stroke_vertices(path, sub, ctm, same, 0.0, vx, vy);
        nv = stroke_drop_flat(vx, vy, nv, ctm, half_w);
        if (nv == 1) {
            if ((sub->count >= 2 || sub->closed) && line_cap == 1) {
                stroke_emit_round_dot_path(&outline, vx[0], vy[0], half_w, tol_u);
            }
        } else if (nv >= 2) {
            stroke_emit_polyline_outline(&outline, vx, vy, nv, sub->closed, 0,
                                         half_w, line_cap, line_join, miter_limit, tol_u);
        }
        if (vx != vx_stk) free(vx);
        if (vy != vy_stk) free(vy);
    }

    if (outline.subs_len == 0) {
        pgb_path_free(&outline);
        pgb_stroke_plan *sp = (pgb_stroke_plan *)plan_room_take(room, sizeof(*sp));
        if (sp) memset(sp, 0, sizeof(*sp));
        return sp;
    }

    outline.piled = true;
    pgb_fill_plan *fp = pgb_raster_fill_plan(surf, clip, &outline, ctm, false, r, g, b, eff_alpha, bm, smask, room);
    pgb_path_free(&outline);
    if (!fp) return NULL;
    pgb_stroke_plan *sp = (pgb_stroke_plan *)plan_room_take(room, sizeof(*sp));
    if (!sp) return NULL;
    memset(sp, 0, sizeof(*sp));
    sp->kind = STROKE_PLAN_FILL;
    sp->fp = fp;
    pgb_raster_fill_span(fp, &sp->y_min, &sp->y_max);
    return sp;
}

/* What is covered by filling a path and stroking it, in one: fill it with the same rule unless it is `piled`: then with the nonzero
 * one. It is the outline grown by half the width, or, where the stroke does not go all around or cuts the corners, the path and the
 * whole stroke together: they only pile up, if no point of the path has a winding against the others'. If that is not known, the
 * path and its stroke, the edges of which count for more. False if it cannot be done */
bool pgb_path_grow(const pgb_path *path, pgb_mat ctm, bool even_odd, double width, int cap, int join, double miter, pgb_path *out, int nthreads) {
    const double scale = pgb_mat_scale(ctm), half_w = 0.5 * width;
    if (path->has_deferred_cubics || path->subs_len == 0 || path->pts_len > MAX_STROKE_PTS || !isfinite(scale) || scale <= 1e-18 ||
        !isfinite(width) || width * scale <= 0.0) return false;
    if (!isfinite(miter) || miter <= 0.0) miter = 10.0;
    else if (miter < 1.0) miter = 1.0;
    int32_t sign = 0;
    bool piles = path->simple;
    if (path->simple) {
        double area = 0.0;
        for (size_t i = 0; i < path->subs_len; i++) {
            const pgb_subpath *const sp = &path->subs[i];
            const pgb_pt *const q = path->pts + sp->start;
            for (uint32_t k = 2; k < sp->count; k++) {
                area += ((double)q[k - 1].x - q[0].x) * ((double)q[k].y - q[0].y) - ((double)q[k].x - q[0].x) * ((double)q[k - 1].y - q[0].y);
            }
        }
        sign = area > 0.0 ? 1 : -1;
    } else {
        overlap_list over = { NULL, 0, 0, false };
        uint32_t *const mark = (uint32_t *)calloc(path->subs_len, sizeof(*mark));
        piles = mark && path_find_overlaps(path, mark, &sign, &over, &piles, nthreads) && piles;
        /* Around no point twice: both rules are one */
        for (size_t i = 0; i < path->subs_len && piles && even_odd; i++) piles = (mark[i] & SUB_MAY_OVERLAP) == 0;
        free(mark);
        free(over.v);
        if (sign == 0) sign = 1; /* none has an area */
        if (!piles && path->pts_len > RING) return false;
    }
    if (!piles) {
        for (size_t si = 0; si < path->subs_len; si++) {
            const pgb_subpath *const sp = &path->subs[si];
            if (sp->count < 3) continue;
            for (uint32_t k = 0; k < sp->count; k++) {
                const pgb_pt *const q = &path->pts[sp->start + k];
                if (k == 0) pgb_path_moveto(out, q->x, q->y); else pgb_path_lineto(out, q->x, q->y);
            }
            pgb_path_close(out);
        }
        out->ring_from = out->subs_len;
    }
    const double same = fmin(1e-9, 1e-9 / scale), tol_u = 0.01 / scale;
    double stk[2 * 256], *v = stk;
    size_t cap_v = 256;
    for (size_t si = 0; si < path->subs_len; si++) {
        const pgb_subpath *const sp = &path->subs[si];
        const size_t most = stroke_vertices_most(path, sp);
        if (most > cap_v) {
            if (v != stk) free(v);
            cap_v = most;
            v = (double *)malloc(2u * cap_v * sizeof(double));
            if (!v) return false;
        }
        double *const vx = v, *const vy = v + cap_v;
        size_t nv = stroke_vertices(path, sp, ctm, same, 0.0, vx, vy);
        const bool whole = !sp->closed || join == 2 || !piles;
        if (whole && piles && nv > 2) {
            for (size_t i = 0; i < nv; i++) {
                const size_t k = sign > 0 ? i : nv - 1u - i;
                if (i == 0) pgb_path_moveto(out, vx[k], vy[k]); else pgb_path_lineto(out, vx[k], vy[k]);
            }
            pgb_path_close(out);
        }
        nv = stroke_drop_flat(vx, vy, nv, ctm, half_w);
        if (nv == 1) {
            if (cap == 1 && (sp->count >= 2 || sp->closed)) stroke_emit_round_dot_path(out, vx[0], vy[0], half_w, tol_u);
        } else if (nv >= 2) {
            stroke_emit_polyline_outline(out, vx, vy, nv, sp->closed, whole ? 0 : sign, half_w, cap, join, miter, tol_u);
        }
    }
    if (v != stk) free(v);
    if (out->ring_from == out->subs_len) out->ring_from = 0; /* no stroke */
    else if (out->ring_from == 0) out->piled = true;
    return true;
}

/* A path filled and stroked with the same colour, opaque */
void pgb_raster_both(pgb_surface *surf, const pgb_path *path, pgb_mat ctm, bool even_odd, double width, int cap, int join, double miter,
                     float r, float g, float b, int nthreads) {
    pgb_path grown;
    pgb_path_init(&grown);
    if (pgb_path_grow(path, ctm, even_odd, width, cap, join, miter, &grown, nthreads)) {
        if (grown.subs_len > 0) pgb_raster_fill(surf, &grown, ctm, even_odd && !grown.piled, r, g, b, 1.0f, PGB_BM_NORMAL, NULL, nthreads);
    } else {
        pgb_raster_fill(surf, path, ctm, even_odd, r, g, b, 1.0f, PGB_BM_NORMAL, NULL, nthreads);
        pgb_raster_stroke(surf, path, ctm, width, cap, join, miter, NULL, 0, 0.0, r, g, b, 1.0f, PGB_BM_NORMAL, NULL, nthreads);
    }
    pgb_path_free(&grown);
}

/* The same in rows. *under: what has to be drawn before, or NULL */
pgb_stroke_plan *pgb_raster_both_plan(pgb_surface *surf, pgb_clip_state clip, const pgb_path *path, pgb_mat ctm, bool even_odd,
                                      double width, int cap, int join, double miter, float r, float g, float b,
                                      pgb_fill_plan **under, pgb_plan_room *room) {
    *under = NULL;
    pgb_path grown;
    pgb_path_init(&grown);
    pgb_stroke_plan *sp = NULL;
    if (pgb_path_grow(path, ctm, even_odd, width, cap, join, miter, &grown, 1)) {
        pgb_fill_plan *const fp = grown.subs_len > 0 ? pgb_raster_fill_plan(surf, clip, &grown, ctm, even_odd && !grown.piled, r, g, b, 1.0f, PGB_BM_NORMAL, NULL, room) : NULL;
        sp = fp || grown.subs_len == 0 ? (pgb_stroke_plan *)plan_room_take(room, sizeof(*sp)) : NULL;
        if (sp) memset(sp, 0, sizeof(*sp));
        if (sp && fp) {
            sp->kind = STROKE_PLAN_FILL;
            sp->fp = fp;
            pgb_raster_fill_span(fp, &sp->y_min, &sp->y_max);
        }
    } else {
        *under = pgb_raster_fill_plan(surf, clip, path, ctm, even_odd, r, g, b, 1.0f, PGB_BM_NORMAL, NULL, room);
        if (*under) sp = pgb_raster_stroke_plan(surf, clip, path, ctm, width, cap, join, miter, NULL, 0, 0.0, r, g, b, 1.0f, PGB_BM_NORMAL, NULL, room);
        if (!sp) *under = NULL;
    }
    pgb_path_free(&grown);
    return sp;
}

void pgb_raster_stroke_rows(const pgb_stroke_plan *s, int y0, int y1) {
    if (!s || s->kind == STROKE_PLAN_EMPTY) return;
    if (s->kind == STROKE_PLAN_FILL) {
        pgb_raster_fill_rows(s->fp, y0, y1);
        return;
    }
    if (s->kind == STROKE_PLAN_SEG) {
        int ry0 = PGB_MAX(y0, s->y_min), ry1 = PGB_MIN(y1, s->y_max);
        if (ry0 >= ry1) return;
        pgb_surface s_local = *s->surf;
        pgb_surf_restore_clip(&s_local, s->clip);
        s_local.track_dirty = false;
        inside_set in;
        const bool rim = inside_take(&s_local, (int)pgb_clampd(PGB_MIN(s->x0, s->x1) - s->wpx - 2.0, 0.0, s_local.w), ry0,
                                     (int)pgb_clampd(PGB_MAX(s->x0, s->x1) + s->wpx + 3.0, 0.0, s_local.w), ry1, &in);
        draw_segment_analytic_rows(&s_local, s->x0, s->y0, s->x1, s->y1, s->wpx, s->line_cap,
                                   s->r, s->g, s->b, s->alpha, s->bm, s->smask, ry0, ry1);
        if (rim) inside_give(&s_local, &in);
    }
}

void pgb_raster_stroke_span(const pgb_stroke_plan *s, int *y0, int *y1) {
    if (!s) { *y0 = 0; *y1 = 0; return; }
    *y0 = s->y_min;
    *y1 = s->y_max;
}

/* ============================================================================
 * Built-in Clean Vector Sans-Serif Font (zero external deps!) + Sub-Pixel Ink Area
 * ============================================================================ */
/* Compact stroke table for ASCII 32..126 in 0..6 x 0..9 grid (pairs of x0,y0,x1,y1) */
static const char *glyph_strokes(char ch) {
    /* Encoded as 4-char segments "xyXY" with coords '0'..'6' (x) and '0'..'9' (y, 0=baseline, 7=cap) */
    switch (ch) {
    case '0': return "10404051515656474717170606010110";
    case '1': return "163737301050";
    case '2': return "061717474756565555000050";
    case '3': return "06171747475656545443432343525251514040101001";
    case '4': return "404747020252";
    case '5': return "57070704044444535351514040101001";
    case '6': return "471717060601011010404051515353444404";
    case '7': return "07575720";
    case '8': return "140505060617174747565655554444141403030101101040405151535344";
    case '9': return "104040515156564747171706060404131353";
    case 'A': return "0027273737501242";
    case 'B': return "0007074747565655554444044453535151404000";
    case 'C': return "5647471717060601011010404051";
    case 'D': return "000707373755555252303000";
    case 'E': return "5707070000500444";
    case 'F': return "570707000444";
    case 'G': return "564747171706060101101040405151535333";
    case 'H': return "000750570454";
    case 'I': return "174727201040";
    case 'J': return "4741413030101001";
    case 'K': return "000757032450";
    case 'L': return "07000050";
    case 'M': return "0007073333575750";
    case 'N': return "000707505057";
    case 'O': return "10404051515656474717170606010110";
    case 'P': return "000707474756565454434303";
    case 'Q': return "104040515156564747171706060101103250";
    case 'R': return "0007074747565654544343033350";
    case 'S': return "56474717170606050514144343525251514040101001";
    case 'T': return "07572720";
    case 'U': return "07010110104040515157";
    case 'V': return "072020303057";
    case 'W': return "0710102424404057";
    case 'X': return "07505700";
    case 'Y': return "072457242420";
    case 'Z': return "075757000050";
    case 'a': return "1444445353505212120101101050";
    case 'b': return "07000314144444535351514040101001";
    case 'c': return "5344441414030301011010404051";
    case 'd': return "57505344441414030301011010404051";
    case 'e': return "02525253534444141403030101101040";
    case 'f': return "4727271616100434";
    case 'g': return "5450401010010103031414444453";
    case 'h': return "07000314144444535350";
    case 'i': return "26272420";
    case 'j': return "363734303020";
    case 'k': return "070044022350";
    case 'l': return "2720";
    case 'm': return "04000314142323202334344444535350";
    case 'n': return "04000314144444535350";
    case 'o': return "10404051515353444414140303010110";
    case 'p': return "0400031414444453535151404000";
    case 'q': return "5450534444141403030101101050";
    case 'r': return "040003141444";
    case 's': return "4414140303121242425151404000";
    case 't': return "2621213030400444";
    case 'u': return "04010110104040515450";
    case 'v': return "04202054";
    case 'w': return "0410102323404054";
    case 'x': return "04505400";
    case 'y': return "042154212110";
    case 'z': return "045454000050";
    case '-': return "1343";
    case '.': return "203030313121";
    case ':': return "21312434";
    case '/': return "0057";
    default:  return "";
    }
}

void pgb_raster_segment(pgb_surface *surf, double x0, double y0, double x1, double y1, double width,
                        float r, float g, float b, float alpha, pgb_blend_mode bm, const uint8_t *smask) {
    pgb_surface_mark_dirty_full(surf);
    draw_segment_analytic(surf, x0, y0, x1, y1, width, 0, r, g, b, alpha, bm, smask);
}

void pgb_raster_text(pgb_surface *surf, const uint8_t *str, size_t len,
                     pgb_mat text_to_dev, double font_size,
                     float r, float g, float b, float alpha,
                     pgb_blend_mode bm, const uint8_t *smask) {
    pgb_surface_mark_dirty_full(surf);
    if (len == 0 || alpha <= 1e-6f || !isfinite(font_size) || fabs(font_size) > 1e6) return;
    double scale = pgb_mat_scale(text_to_dev);
    double dev_h = fabs(font_size) * scale;
    if (!isfinite(dev_h) || dev_h <= 1e-6 || dev_h > 100000.0) return;

    int W = surf->w, H = surf->h;
    /* Fast sub-pixel analytical ink-area coverage for microscopic labels (dev_h < 1.2 px, e.g. abismo!) */
    if (dev_h < 1.2) {
        double adv = 0.56 * font_size;
        double total_w_u = adv * (double)len;
        double x0, y0, x1, y1;
        pgb_mat_apply(text_to_dev, 0.0, 0.35 * font_size, &x0, &y0);
        pgb_mat_apply(text_to_dev, total_w_u, 0.35 * font_size, &x1, &y1);
        double dev_len = hypot(x1 - x0, y1 - y0);
        /* Approximate Helvetica ink fill ratio (~0.28 of em box) */
        double ink_w = 0.28 * dev_h;
        if (dev_len < 1e-5) return;
        draw_segment_analytic(surf, x0, y0, x1, y1, ink_w, 0, r, g, b, alpha, bm, smask);
        return;
    }

    /* Crisp vector stroke text rendering for readable labels! */
    double stroke_w = dev_h * 0.09;
    if (stroke_w < 0.65) stroke_w = 0.65;
    double adv = 0.58 * font_size;
    double sx = (0.48 * font_size) / 5.0;
    double sy = (0.72 * font_size) / 7.0;
    double pen_x = 0.0;

    for (size_t i = 0; i < len; i++) {
        char ch = (char)str[i];
        const char *st = glyph_strokes(ch);
        for (const char *q = st; q[0] && q[1] && q[2] && q[3]; q += 4) {
            double ux0 = pen_x + (q[0] - '0') * sx;
            double uy0 = (q[1] - '0') * sy;
            double ux1 = pen_x + (q[2] - '0') * sx;
            double uy1 = (q[3] - '0') * sy;
            double dx0, dy0, dx1, dy1;
            pgb_mat_apply(text_to_dev, ux0, uy0, &dx0, &dy0);
            pgb_mat_apply(text_to_dev, ux1, uy1, &dx1, &dy1);
            if ((dx0 < -10 && dx1 < -10) || (dx0 > W + 10 && dx1 > W + 10) ||
                (dy0 < -10 && dy1 < -10) || (dy0 > H + 10 && dy1 > H + 10)) {
                continue;
            }
            draw_segment_analytic(surf, dx0, dy0, dx1, dy1, stroke_w, 1, r, g, b, alpha, bm, smask);
        }
        pen_x += (ch == 'i' || ch == 'l' || ch == 'I' || ch == ' ') ? (adv * 0.65) : adv;
    }
}
