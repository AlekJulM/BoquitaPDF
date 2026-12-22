#include "pgb_internal.h"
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

pgb_surface pgb_surface_create(int w, int h, uint32_t bg_rgba) {
    pgb_surface s = { 0, 0, NULL, NULL, false };
    if (w <= 0 || h <= 0 || (uint64_t)w * (uint64_t)h > 67108864ULL) return s;
    s.w = w;
    s.h = h;
    size_t n = (size_t)w * (size_t)h;
    s.rgba = (uint8_t *)malloc(n * 4u);
    if (!s.rgba) return s;
    if (bg_rgba == 0) {
        memset(s.rgba, 0, n * 4u);
    } else if (bg_rgba == 0xFFFFFFFFu) {
        memset(s.rgba, 255, n * 4u);
    } else {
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
    free(s->clip);
    s->rgba = NULL;
    s->clip = NULL;
}

/* ISO 32000-1 non-separable blend mode helpers (Lum, SetLum, Sat, SetSat) */
static inline float pdf_lum(float r, float g, float b) {
    return 0.30f * r + 0.59f * g + 0.11f * b;
}

static inline void pdf_clip_color(float *r, float *g, float *b) {
    float l = pdf_lum(*r, *g, *b);
    float n = fminf(*r, fminf(*g, *b));
    float x = fmaxf(*r, fmaxf(*g, *b));
    if (n < 0.0f && l > n) {
        float t = l / (l - n);
        *r = l + (*r - l) * t;
        *g = l + (*g - l) * t;
        *b = l + (*b - l) * t;
    }
    if (x > 1.0f && x > l) {
        float t = (1.0f - l) / (x - l);
        *r = l + (*r - l) * t;
        *g = l + (*g - l) * t;
        *b = l + (*b - l) * t;
    }
}

static inline void pdf_set_lum(float *r, float *g, float *b, float l) {
    float d = l - pdf_lum(*r, *g, *b);
    *r += d; *g += d; *b += d;
    pdf_clip_color(r, g, b);
}

static inline float pdf_sat(float r, float g, float b) {
    return fmaxf(r, fmaxf(g, b)) - fminf(r, fminf(g, b));
}

static inline void pdf_set_sat(float *r, float *g, float *b, float s) {
    float *c[3] = { r, g, b };
    /* Sort pointers so *c[0] <= *c[1] <= *c[2] */
    if (*c[0] > *c[1]) { float *t = c[0]; c[0] = c[1]; c[1] = t; }
    if (*c[1] > *c[2]) { float *t = c[1]; c[1] = c[2]; c[2] = t; }
    if (*c[0] > *c[1]) { float *t = c[0]; c[0] = c[1]; c[1] = t; }
    if (*c[2] > *c[0]) {
        *c[1] = ((*c[1] - *c[0]) * s) / (*c[2] - *c[0]);
        *c[2] = s;
    } else {
        *c[1] = 0.0f;
        *c[2] = 0.0f;
    }
    *c[0] = 0.0f;
}

static inline float pdf_soft_light_ch(float cb, float cs) {
    if (cs <= 0.5f) {
        return cb - (1.0f - 2.0f * cs) * cb * (1.0f - cb);
    }
    float d = (cb <= 0.25f) ? (((16.0f * cb - 12.0f) * cb + 4.0f) * cb) : sqrtf(cb);
    return cb + (2.0f * cs - 1.0f) * (d - cb);
}

static inline float pdf_color_dodge_ch(float cb, float cs) {
    if (cb <= 0.0f) return 0.0f;
    if (cs >= 1.0f) return 1.0f;
    float v = cb / (1.0f - cs);
    return v < 1.0f ? v : 1.0f;
}

static inline float pdf_color_burn_ch(float cb, float cs) {
    if (cb >= 1.0f) return 1.0f;
    if (cs <= 0.0f) return 0.0f;
    float v = (1.0f - cb) / cs;
    return v < 1.0f ? (1.0f - v) : 0.0f;
}

static inline void pdf_blend_rgb(pgb_blend_mode bm,
                                 float br, float bg, float bb,
                                 float sr, float sg, float sb,
                                 float *or_, float *og, float *ob) {
    switch (bm) {
    case PGB_BM_NORMAL:
        *or_ = sr; *og = sg; *ob = sb;
        break;
    case PGB_BM_MULTIPLY:
        *or_ = br * sr; *og = bg * sg; *ob = bb * sb;
        break;
    case PGB_BM_SCREEN:
        *or_ = br + sr - br * sr;
        *og  = bg + sg - bg * sg;
        *ob  = bb + sb - bb * sb;
        break;
    case PGB_BM_DIFFERENCE:
        *or_ = fabsf(br - sr);
        *og  = fabsf(bg - sg);
        *ob  = fabsf(bb - sb);
        break;
    case PGB_BM_LUMINOSITY:
        *or_ = br; *og = bg; *ob = bb;
        pdf_set_lum(or_, og, ob, pdf_lum(sr, sg, sb));
        break;
    case PGB_BM_HUE:
        *or_ = sr; *og = sg; *ob = sb;
        pdf_set_sat(or_, og, ob, pdf_sat(br, bg, bb));
        pdf_set_lum(or_, og, ob, pdf_lum(br, bg, bb));
        break;
    case PGB_BM_DARKEN:
        *or_ = fminf(br, sr); *og = fminf(bg, sg); *ob = fminf(bb, sb);
        break;
    case PGB_BM_LIGHTEN:
        *or_ = fmaxf(br, sr); *og = fmaxf(bg, sg); *ob = fmaxf(bb, sb);
        break;
    case PGB_BM_OVERLAY:
        *or_ = br <= 0.5f ? 2.0f * br * sr : 1.0f - 2.0f * (1.0f - br) * (1.0f - sr);
        *og  = bg <= 0.5f ? 2.0f * bg * sg : 1.0f - 2.0f * (1.0f - bg) * (1.0f - sg);
        *ob  = bb <= 0.5f ? 2.0f * bb * sb : 1.0f - 2.0f * (1.0f - bb) * (1.0f - sb);
        break;
    case PGB_BM_HARD_LIGHT:
        *or_ = sr <= 0.5f ? 2.0f * br * sr : 1.0f - 2.0f * (1.0f - br) * (1.0f - sr);
        *og  = sg <= 0.5f ? 2.0f * bg * sg : 1.0f - 2.0f * (1.0f - bg) * (1.0f - sg);
        *ob  = sb <= 0.5f ? 2.0f * bb * sb : 1.0f - 2.0f * (1.0f - bb) * (1.0f - sb);
        break;
    case PGB_BM_SOFT_LIGHT:
        *or_ = pdf_soft_light_ch(br, sr);
        *og  = pdf_soft_light_ch(bg, sg);
        *ob  = pdf_soft_light_ch(bb, sb);
        break;
    case PGB_BM_COLOR_DODGE:
        *or_ = pdf_color_dodge_ch(br, sr);
        *og  = pdf_color_dodge_ch(bg, sg);
        *ob  = pdf_color_dodge_ch(bb, sb);
        break;
    case PGB_BM_COLOR_BURN:
        *or_ = pdf_color_burn_ch(br, sr);
        *og  = pdf_color_burn_ch(bg, sg);
        *ob  = pdf_color_burn_ch(bb, sb);
        break;
    case PGB_BM_EXCLUSION:
        *or_ = br + sr - 2.0f * br * sr;
        *og  = bg + sg - 2.0f * bg * sg;
        *ob  = bb + sb - 2.0f * bb * sb;
        break;
    case PGB_BM_SATURATION:
        *or_ = br; *og = bg; *ob = bb;
        pdf_set_sat(or_, og, ob, pdf_sat(sr, sg, sb));
        pdf_set_lum(or_, og, ob, pdf_lum(br, bg, bb));
        break;
    case PGB_BM_COLOR:
        *or_ = sr; *og = sg; *ob = sb;
        pdf_set_lum(or_, og, ob, pdf_lum(br, bg, bb));
        break;
    }
}

static const float k_inv_u8[256] = {
    0.0f,
    255.0f/1,255.0f/2,255.0f/3,255.0f/4,255.0f/5,255.0f/6,255.0f/7,255.0f/8,255.0f/9,255.0f/10,255.0f/11,255.0f/12,255.0f/13,255.0f/14,255.0f/15,
    255.0f/16,255.0f/17,255.0f/18,255.0f/19,255.0f/20,255.0f/21,255.0f/22,255.0f/23,255.0f/24,255.0f/25,255.0f/26,255.0f/27,255.0f/28,255.0f/29,255.0f/30,255.0f/31,
    255.0f/32,255.0f/33,255.0f/34,255.0f/35,255.0f/36,255.0f/37,255.0f/38,255.0f/39,255.0f/40,255.0f/41,255.0f/42,255.0f/43,255.0f/44,255.0f/45,255.0f/46,255.0f/47,
    255.0f/48,255.0f/49,255.0f/50,255.0f/51,255.0f/52,255.0f/53,255.0f/54,255.0f/55,255.0f/56,255.0f/57,255.0f/58,255.0f/59,255.0f/60,255.0f/61,255.0f/62,255.0f/63,
    255.0f/64,255.0f/65,255.0f/66,255.0f/67,255.0f/68,255.0f/69,255.0f/70,255.0f/71,255.0f/72,255.0f/73,255.0f/74,255.0f/75,255.0f/76,255.0f/77,255.0f/78,255.0f/79,
    255.0f/80,255.0f/81,255.0f/82,255.0f/83,255.0f/84,255.0f/85,255.0f/86,255.0f/87,255.0f/88,255.0f/89,255.0f/90,255.0f/91,255.0f/92,255.0f/93,255.0f/94,255.0f/95,
    255.0f/96,255.0f/97,255.0f/98,255.0f/99,255.0f/100,255.0f/101,255.0f/102,255.0f/103,255.0f/104,255.0f/105,255.0f/106,255.0f/107,255.0f/108,255.0f/109,255.0f/110,255.0f/111,
    255.0f/112,255.0f/113,255.0f/114,255.0f/115,255.0f/116,255.0f/117,255.0f/118,255.0f/119,255.0f/120,255.0f/121,255.0f/122,255.0f/123,255.0f/124,255.0f/125,255.0f/126,255.0f/127,
    255.0f/128,255.0f/129,255.0f/130,255.0f/131,255.0f/132,255.0f/133,255.0f/134,255.0f/135,255.0f/136,255.0f/137,255.0f/138,255.0f/139,255.0f/140,255.0f/141,255.0f/142,255.0f/143,
    255.0f/144,255.0f/145,255.0f/146,255.0f/147,255.0f/148,255.0f/149,255.0f/150,255.0f/151,255.0f/152,255.0f/153,255.0f/154,255.0f/155,255.0f/156,255.0f/157,255.0f/158,255.0f/159,
    255.0f/160,255.0f/161,255.0f/162,255.0f/163,255.0f/164,255.0f/165,255.0f/166,255.0f/167,255.0f/168,255.0f/169,255.0f/170,255.0f/171,255.0f/172,255.0f/173,255.0f/174,255.0f/175,
    255.0f/176,255.0f/177,255.0f/178,255.0f/179,255.0f/180,255.0f/181,255.0f/182,255.0f/183,255.0f/184,255.0f/185,255.0f/186,255.0f/187,255.0f/188,255.0f/189,255.0f/190,255.0f/191,
    255.0f/192,255.0f/193,255.0f/194,255.0f/195,255.0f/196,255.0f/197,255.0f/198,255.0f/199,255.0f/200,255.0f/201,255.0f/202,255.0f/203,255.0f/204,255.0f/205,255.0f/206,255.0f/207,
    255.0f/208,255.0f/209,255.0f/210,255.0f/211,255.0f/212,255.0f/213,255.0f/214,255.0f/215,255.0f/216,255.0f/217,255.0f/218,255.0f/219,255.0f/220,255.0f/221,255.0f/222,255.0f/223,
    255.0f/224,255.0f/225,255.0f/226,255.0f/227,255.0f/228,255.0f/229,255.0f/230,255.0f/231,255.0f/232,255.0f/233,255.0f/234,255.0f/235,255.0f/236,255.0f/237,255.0f/238,255.0f/239,
    255.0f/240,255.0f/241,255.0f/242,255.0f/243,255.0f/244,255.0f/245,255.0f/246,255.0f/247,255.0f/248,255.0f/249,255.0f/250,255.0f/251,255.0f/252,255.0f/253,255.0f/254,1.0f
};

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

    const float inv255 = 1.0f / 255.0f;
    float as = sa * inv255, ab = da * inv255;
    float s_scale = inv255 * k_inv_u8[sa];
    float b_scale = inv255 * k_inv_u8[da];
    float csr = pgb_clampf(sr * s_scale, 0.0f, 1.0f);
    float csg = pgb_clampf(sg * s_scale, 0.0f, 1.0f);
    float csb = pgb_clampf(sb * s_scale, 0.0f, 1.0f);
    float cbr = pgb_clampf(dst[0] * b_scale, 0.0f, 1.0f);
    float cbg = pgb_clampf(dst[1] * b_scale, 0.0f, 1.0f);
    float cbb = pgb_clampf(dst[2] * b_scale, 0.0f, 1.0f);

    float br = 0.0f, bg = 0.0f, bb = 0.0f;
    pdf_blend_rgb(bm, cbr, cbg, cbb, csr, csg, csb, &br, &bg, &bb);

    float ab_as = ab * as;
    float c1 = (1.0f - as) * ab;
    float c2 = (1.0f - ab) * as;
    dst[0] = pgb_f2u8(c1 * cbr + c2 * csr + ab_as * br);
    dst[1] = pgb_f2u8(c1 * cbg + c2 * csg + ab_as * bg);
    dst[2] = pgb_f2u8(c1 * cbb + c2 * csb + ab_as * bb);
    dst[3] = pgb_f2u8(ab + as - ab_as);
}

static inline void blend_unpremul_cov(uint8_t *dst, float r, float g, float b, float alpha,
                                      pgb_blend_mode bm) {
    if (alpha <= 1e-6f) return;
    if (alpha > 1.0f) alpha = 1.0f;
    uint8_t sa = (uint8_t)(alpha * 255.0f + 0.5f);
    if (sa == 0) return;
    uint8_t sr = (uint8_t)(r * alpha * 255.0f + 0.5f);
    uint8_t sg = (uint8_t)(g * alpha * 255.0f + 0.5f);
    uint8_t sb = (uint8_t)(b * alpha * 255.0f + 0.5f);
    pgb_composite_pixel_premul(dst, sr, sg, sb, sa, bm);
}

/* blend_unpremul_cov in Normal mode over `n` pixels with one and the same coverage */
static void blend_span_unpremul(uint8_t *dst, int n, float r, float g, float b, float alpha) {
    if (alpha <= 1e-6f) return;
    if (alpha > 1.0f) alpha = 1.0f;
    uint8_t sa = (uint8_t)(alpha * 255.0f + 0.5f);
    if (sa == 0) return;
    const uint8_t src[4] = { (uint8_t)(r * alpha * 255.0f + 0.5f), (uint8_t)(g * alpha * 255.0f + 0.5f),
                             (uint8_t)(b * alpha * 255.0f + 0.5f), sa };
    const uint16_t inv = (uint16_t)(255u - sa);
    uint8_t s16[16];
    for (int i = 0; i < 16; i++) s16[i] = src[i & 3];
    int k = 0;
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
    for (; k < n; k++, dst += 4) pgb_composite_pixel_premul(dst, src[0], src[1], src[2], sa, PGB_BM_NORMAL);
}

/* Parallel affine surface compositing (bilinear sampling + blend mode + optional smask) */
typedef struct comp_surf_ctx {
    pgb_surface *dst;
    const pgb_surface *src;
    pgb_mat dst_to_src;
    float alpha;
    pgb_blend_mode bm;
    const uint8_t *smask;
    int x0, x1, y0, y1;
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
    uint32_t w00 = (256u - tx) * (256u - ty), w10 = tx * (256u - ty), w01 = (256u - tx) * ty, w11 = tx * ty;
    for (int k = 0; k < 4; k++) out[k] = p00[k] * w00 + p10[k] * w10 + p01[k] * w01 + p11[k] * w11;
    return true;
}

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

    bool image = c->src->is_image;
    double shrink = sqrt(fabs(m.a * m.d - m.b * m.c));
    int nss = shrink <= 1.05 ? 1 : shrink >= 3.0 ? 4 : (int)ceil(shrink);

    /* Fast path: 1:1 identity mapping (used heavily in malla SMask/Hue composite!) */
    bool is_ident = (fabs(m.a - 1.0) < 1e-6 && fabs(m.d - 1.0) < 1e-6 &&
                     fabs(m.b) < 1e-6 && fabs(m.c) < 1e-6 &&
                     fabs(m.e) < 1e-6 && fabs(m.f) < 1e-6 && sw == dw && sh == c->dst->h);

    for (int y = ty0; y < ty1; y++) {
        uint8_t *drow = drgba + (size_t)y * (size_t)dw * 4u;
        const uint8_t *crow = dclip ? (dclip + (size_t)y * (size_t)dw) : NULL;
        const uint8_t *mrow = smask ? (smask + (size_t)y * (size_t)dw) : NULL;

        if (is_ident) {
            const uint8_t *srow = srgba + (size_t)y * (size_t)sw * 4u;
            if (PGB_LIKELY(bm == PGB_BM_NORMAL && alpha >= 0.999f && !crow && !mrow)) {
                int x = c->x0;
                for (; x + 2 <= c->x1; ) {
                    uint64_t p2;
                    memcpy(&p2, srow + x * 4, 8);
                    if (p2 == 0ULL) { x += 2; continue; }
                    for (int k = 0; k < 2; k++, x++) {
                        uint8_t sa = srow[x * 4 + 3];
                        if (sa == 0) continue;
                        uint8_t *dp = drow + x * 4;
                        if (sa == 255) {
                            dp[0] = srow[x * 4 + 0];
                            dp[1] = srow[x * 4 + 1];
                            dp[2] = srow[x * 4 + 2];
                            dp[3] = 255;
                        } else {
                            uint32_t inv = 255u - sa;
                            uint32_t t0 = dp[0] * inv + 128u; dp[0] = (uint8_t)(srow[x * 4 + 0] + ((t0 + (t0 >> 8)) >> 8));
                            uint32_t t1 = dp[1] * inv + 128u; dp[1] = (uint8_t)(srow[x * 4 + 1] + ((t1 + (t1 >> 8)) >> 8));
                            uint32_t t2 = dp[2] * inv + 128u; dp[2] = (uint8_t)(srow[x * 4 + 2] + ((t2 + (t2 >> 8)) >> 8));
                            uint32_t t3 = dp[3] * inv + 128u; dp[3] = (uint8_t)(sa + ((t3 + (t3 >> 8)) >> 8));
                        }
                    }
                }
                for (; x < c->x1; x++) {
                    uint8_t sa = srow[x * 4 + 3];
                    if (sa == 0) continue;
                    uint8_t *dp = drow + x * 4;
                    if (sa == 255) {
                        dp[0] = srow[x * 4 + 0];
                        dp[1] = srow[x * 4 + 1];
                        dp[2] = srow[x * 4 + 2];
                        dp[3] = 255;
                    } else {
                        uint32_t inv = 255u - sa;
                        uint32_t t0 = dp[0] * inv + 128u; dp[0] = (uint8_t)(srow[x * 4 + 0] + ((t0 + (t0 >> 8)) >> 8));
                        uint32_t t1 = dp[1] * inv + 128u; dp[1] = (uint8_t)(srow[x * 4 + 1] + ((t1 + (t1 >> 8)) >> 8));
                        uint32_t t2 = dp[2] * inv + 128u; dp[2] = (uint8_t)(srow[x * 4 + 2] + ((t2 + (t2 >> 8)) >> 8));
                        uint32_t t3 = dp[3] * inv + 128u; dp[3] = (uint8_t)(sa + ((t3 + (t3 >> 8)) >> 8));
                    }
                }
                continue;
            }
            for (int x = c->x0; x < c->x1; x++) {
                uint8_t sa = srow[x * 4 + 3];
                if (sa == 0) continue;
                float f = alpha;
                if (crow) f *= crow[x] * (1.0f / 255.0f);
                if (mrow) f *= mrow[x] * (1.0f / 255.0f);
                if (f <= 1e-5f) continue;
                uint8_t r = (uint8_t)(srow[x * 4 + 0] * f + 0.5f);
                uint8_t g = (uint8_t)(srow[x * 4 + 1] * f + 0.5f);
                uint8_t b = (uint8_t)(srow[x * 4 + 2] * f + 0.5f);
                uint8_t a = (uint8_t)(sa * f + 0.5f);
                pgb_composite_pixel_premul(drow + x * 4, r, g, b, a, bm);
            }
            continue;
        }

        double py = (double)y + 0.5;
        double bx = m.c * py + m.e + m.a * ((double)c->x0 + 0.5) - 0.5;
        double by = m.d * py + m.f + m.b * ((double)c->x0 + 0.5) - 0.5;
        /* Fixed-point 16.16 bilinear sampling (zero floor() calls, 3x faster on fractal/infinito!) */
        int64_t fx_cur = (int64_t)llround(bx * 65536.0);
        int64_t fy_cur = (int64_t)llround(by * 65536.0);
        int64_t fdx = (int64_t)llround(m.a * 65536.0);
        int64_t fdy = (int64_t)llround(m.b * 65536.0);
        uint32_t alpha_u8 = (uint32_t)(alpha * 255.0f + 0.5f);
        bool no_masks = (!crow && !mrow && alpha_u8 == 255u);

        int64_t x_end = ((int64_t)sw << 16) - 32768, y_end = ((int64_t)sh << 16) - 32768;
        /* Sub-samples of a page pixel, in source units */
        int64_t ss_x[16], ss_y[16];
        for (int k = 0; k < nss * nss; k++) {
            double ox = ((double)(k % nss) + 0.5) / nss - 0.5, oy = ((double)(k / nss) + 0.5) / nss - 0.5;
            ss_x[k] = (int64_t)llround((m.a * ox + m.c * oy) * 65536.0);
            ss_y[k] = (int64_t)llround((m.b * ox + m.d * oy) * 65536.0);
        }

        for (int x = c->x0; x < c->x1; x++, fx_cur += fdx, fy_cur += fdy) {
            if (image && (fx_cur < -32768 || fy_cur < -32768 || fx_cur >= x_end || fy_cur >= y_end)) continue;
            uint32_t px[4];
            if (nss == 1) {
                if (!sample_bilinear(srgba, sw, sh, image, fx_cur, fy_cur, px)) continue;
                for (int k = 0; k < 4; k++) px[k] = (px[k] + 32768u) >> 16;
            } else {
                /* The surface is finer than the page: average over the area of the pixel */
                uint64_t acc[4] = { 0, 0, 0, 0 };
                bool any = false;
                for (int k = 0; k < nss * nss; k++) {
                    if (!sample_bilinear(srgba, sw, sh, image, fx_cur + ss_x[k], fy_cur + ss_y[k], px)) continue;
                    any = true;
                    for (int j = 0; j < 4; j++) acc[j] += px[j];
                }
                if (!any) continue;
                for (int j = 0; j < 4; j++) px[j] = (uint32_t)((acc[j] + (uint64_t)(nss * nss) * 32768u) / ((uint64_t)(nss * nss) << 16));
            }
            uint32_t sr = px[0], sg = px[1], sb = px[2], sa = px[3];
            if (sa == 0) continue;

            if (!no_masks) {
                uint32_t scale = alpha_u8;
                if (crow) scale = (scale * crow[x] + 127u) / 255u;
                if (mrow) scale = (scale * mrow[x] + 127u) / 255u;
                if (scale == 0) continue;
                sr = (sr * scale + 127u) / 255u;
                sg = (sg * scale + 127u) / 255u;
                sb = (sb * scale + 127u) / 255u;
                sa = (sa * scale + 127u) / 255u;
                if (sa == 0) continue;
            }
            pgb_composite_pixel_premul(drow + x * 4, (uint8_t)sr, (uint8_t)sg, (uint8_t)sb, (uint8_t)sa, bm);
        }
    }
}

void pgb_composite_surface(pgb_surface *dst, const pgb_surface *src,
                           pgb_mat src_to_dst, double alpha,
                           pgb_blend_mode bm, const uint8_t *smask, int nthreads) {
    pgb_mat dst_to_src;
    if (!pgb_mat_invert(src_to_dst, &dst_to_src)) return;

    /* Compute tight destination bounding box of src corners */
    double cx[4] = { 0, (double)src->w, (double)src->w, 0 };
    double cy[4] = { 0, 0, (double)src->h, (double)src->h };
    double minx = 1e30, miny = 1e30, maxx = -1e30, maxy = -1e30;
    for (int i = 0; i < 4; i++) {
        double dx, dy;
        pgb_mat_apply(src_to_dst, cx[i], cy[i], &dx, &dy);
        if (dx < minx) minx = dx;
        if (dx > maxx) maxx = dx;
        if (dy < miny) miny = dy;
        if (dy > maxy) maxy = dy;
    }
    int x0 = (int)floor(minx) - 1; if (x0 < 0) x0 = 0;
    int y0 = (int)floor(miny) - 1; if (y0 < 0) y0 = 0;
    int x1 = (int)ceil(maxx) + 1;  if (x1 > dst->w) x1 = dst->w;
    int y1 = (int)ceil(maxy) + 1;  if (y1 > dst->h) y1 = dst->h;
    if (x0 >= x1 || y0 >= y1) return;

    comp_surf_ctx ctx = { dst, src, dst_to_src, (float)alpha, bm, smask, x0, x1, y0, y1 };
    int rows = y1 - y0;
    int ntasks = (rows + 15) / 16;
    if (ntasks <= 1 || (size_t)(x1 - x0) * (size_t)rows < 16384) {
        for (int i = 0; i < ntasks; i++) comp_surf_task(i, 0, &ctx);
    } else {
        pgb_parallel_for(ntasks, nthreads, comp_surf_task, &ctx);
    }
}

/* ============================================================================
 * Path Building (hot ops inlined in pgb_internal.h; cold growth & cubic here)
 * ============================================================================ */
void pgb_path_init(pgb_path *p) { memset(p, 0, sizeof(*p)); }
void pgb_path_free(pgb_path *p) { free(p->pts); free(p->subs); memset(p, 0, sizeof(*p)); }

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

static void flatten_cubic(pgb_path *p,
                          double x0, double y0, double x1, double y1,
                          double x2, double y2, double x3, double y3,
                          double tol2, int depth) {
    double dx = x3 - x0, dy = y3 - y0;
    double d1 = fabs((x1 - x3) * dy - (y1 - y3) * dx);
    double d2 = fabs((x2 - x3) * dy - (y2 - y3) * dx);
    double len2 = dx * dx + dy * dy;
    if (depth >= 9 || (d1 + d2) * (d1 + d2) <= tol2 * (len2 + 1e-6)) {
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

void pgb_path_curveto(pgb_path *p, double x1, double y1, double x2, double y2, double x3, double y3) {
    if (!p->has_cur) pgb_path_moveto(p, x1, y1);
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
    /* Tolerance relative to curve span so flattening is crisp at any coordinate scale */
    double span = fabs(x3 - p->cur_x) + fabs(y3 - p->cur_y) + fabs(x1 - p->cur_x) + fabs(y1 - p->cur_y);
    double tol = span * 0.002;
    if (tol < 1e-4) tol = 1e-4;
    if (tol < p->px_tol) tol = p->px_tol;
    bool prev_ovf = p->raw_overflow;
    p->raw_overflow = true; /* do not pollute raw[] with flattened polyline segments */
    flatten_cubic(p, p->cur_x, p->cur_y, x1, y1, x2, y2, x3, y3, tol * tol, 0);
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
    p->has_cur = false;
    for (int i = 0; i < rlen; i++) {
        const pgb_raw_seg *rs = &p->raw[i];
        if (rs->kind == 0) pgb_path_moveto(p, rs->x0, rs->y0);
        else if (rs->kind == 1) pgb_path_lineto(p, rs->x0, rs->y0);
        else if (rs->kind == 2) {
            double span = fabs(rs->x3 - p->cur_x) + fabs(rs->y3 - p->cur_y) +
                          fabs(rs->x1 - p->cur_x) + fabs(rs->y1 - p->cur_y);
            double tol = span * 0.002;
            if (tol < 1e-4) tol = 1e-4;
            if (tol < p->px_tol) tol = p->px_tol;
            flatten_cubic(p, p->cur_x, p->cur_y, rs->x1, rs->y1, rs->x2, rs->y2, rs->x3, rs->y3, tol * tol, 0);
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

static inline uint32_t rast_f32_bits(float v) {
    uint32_t u;
    memcpy(&u, &v, 4);
    if (u == 0x80000000u) u = 0u; /* canonicalize -0.0f == +0.0f */
    return u;
}

/* Exact directed opposite-edge cancellation (Astra Pass 1 §6 C2):
 * Two edges with bit-identical (x0,y0,x1,y1) and opposite winding dir (+1/-1)
 * cancel to exact mathematical zero in the winding integral (eliminates 100% of
 * exact reverse bridges in large bridged paths without any geometric approximation!). */
static size_t cancel_opposite_edges(rast_edge *edges, size_t ne) {
    if (ne < 4096 || ne > 4000000) return ne;
    size_t hsz = 8192;
    while (hsz < ne * 2) hsz <<= 1;
    size_t hmask = hsz - 1;
    /* Slot stores (edge_idx + 1); 0 = empty, UINT32_MAX = tombstone */
    uint32_t *ht = (uint32_t *)calloc(hsz, sizeof(uint32_t));
    if (!ht) return ne;

    size_t cancelled = 0;
    for (size_t i = 0; i < ne; i++) {
        uint32_t a = rast_f32_bits(edges[i].x0);
        uint32_t b = rast_f32_bits(edges[i].y0);
        uint32_t c = rast_f32_bits(edges[i].x1);
        uint32_t d = rast_f32_bits(edges[i].y1);
        uint64_t h = ((uint64_t)a * 0x9E3779B185EBCA87ULL) ^
                     ((uint64_t)b * 0xC2B2AE3D27D4EB4FULL) ^
                     ((uint64_t)c * 0x165667B19E3779F9ULL) ^
                     ((uint64_t)d * 0x85EBCA77C2B2AE63ULL);
        h ^= h >> 33;
        size_t slot = (size_t)h & hmask;
        size_t first_tomb = hsz;
        bool matched = false;
        for (size_t probe = 0; probe < 32; probe++) {
            uint32_t cur = ht[slot];
            if (cur == 0u) {
                size_t ins = (first_tomb < hsz) ? first_tomb : slot;
                ht[ins] = (uint32_t)(i + 1u);
                matched = true;
                break;
            }
            if (cur == UINT32_MAX) {
                if (first_tomb == hsz) first_tomb = slot;
            } else {
                size_t j = (size_t)(cur - 1u);
                if (edges[j].dir == -edges[i].dir &&
                    rast_f32_bits(edges[j].x0) == a && rast_f32_bits(edges[j].y0) == b &&
                    rast_f32_bits(edges[j].x1) == c && rast_f32_bits(edges[j].y1) == d) {
                    edges[j].dir = 0;
                    edges[i].dir = 0;
                    ht[slot] = UINT32_MAX;
                    cancelled += 2;
                    matched = true;
                    break;
                }
            }
            slot = (slot + 1u) & hmask;
        }
        (void)matched;
    }
    free(ht);

    if (cancelled == 0) return ne;
    size_t out = 0;
    for (size_t i = 0; i < ne; i++) {
        if (edges[i].dir != 0) {
            if (out != i) edges[out] = edges[i];
            out++;
        }
    }
    return out;
}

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
} band_scan_ctx;

static void band_scan_task(int band_idx, int wid, void *v) {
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

    size_t stride = (size_t)(bw + 2);
    size_t nfloats = (size_t)bh * stride;
    float cov_stk[8400], area_stk[8400];
    float *cov = NULL, *area = NULL;
    bool on_heap = (nfloats > 8400);
    if (on_heap) {
        cov = (float *)calloc(nfloats, sizeof(float));
        area = (float *)calloc(nfloats, sizeof(float));
        if (!cov || !area) { free(cov); free(area); return; }
    } else {
        cov = cov_stk;
        area = area_stk;
        memset(cov, 0, nfloats * sizeof(float));
        memset(area, 0, nfloats * sizeof(float));
    }

    const rast_edge *edges = c->edges;
    size_t ne = c->ne;
    float fx0_b = (float)x0_b;
    float fx1_b = (float)x1_b;
    float fH = (float)c->H;

    for (size_t ei = 0; ei < ne; ei++) {
        const rast_edge *e = &edges[ei];
        float ey0 = e->y0, ey1 = e->y1;
        int e_iy0 = (ey0 > 0.0f) ? (int)floorf(ey0) : 0;
        int e_iy1 = (ey1 < fH) ? (int)ceilf(ey1) : c->H;
        if (e_iy1 <= by0 || e_iy0 >= by1) continue;
        int r0 = e_iy0 > by0 ? e_iy0 : by0;
        int r1 = e_iy1 < by1 ? e_iy1 : by1;
        float ex0 = e->x0;
        float dxdy = (e->x1 - ex0) / (ey1 - ey0);
        float sdir = (float)e->dir;

        /* Precompute incremental x along interior full-height rows */
        float cur_sx = ex0 + ((float)r0 - ey0) * dxdy;
        for (int y = r0; y < r1; y++, cur_sx += dxdy) {
            float fy0 = (float)y;
            float fy1 = (float)(y + 1);
            float sx0, sx1, dy;
            if (PGB_LIKELY(ey0 <= fy0 && ey1 >= fy1)) {
                dy = 1.0f;
                sx0 = cur_sx;
                sx1 = cur_sx + dxdy;
            } else {
                float sy0 = ey0 > fy0 ? ey0 : fy0;
                float sy1 = ey1 < fy1 ? ey1 : fy1;
                dy = sy1 - sy0;
                if (dy <= 1e-7f) continue;
                sx0 = ex0 + (sy0 - ey0) * dxdy;
                sx1 = ex0 + (sy1 - ey0) * dxdy;
            }
            float xl = sx0 < sx1 ? sx0 : sx1;
            float xr = sx0 < sx1 ? sx1 : sx0;

            size_t roff = (size_t)(y - by0) * stride;
            float *crow_b = cov + roff;
            float *arow_b = area + roff;

            if (xr <= fx0_b) {
                crow_b[0] += dy * sdir;
                continue;
            }
            if (xl >= fx1_b) continue;

            int ix0 = (xl > -1e8f && xl < 1e8f) ? (int)floorf(xl) : (xl < 0.0f ? x0_b - 1 : x1_b);
            int ix1 = (xr > -1e8f && xr < 1e8f) ? (int)floorf(xr) : (xr < 0.0f ? x0_b - 1 : x1_b);
            if (ix0 == ix1) {
                int lx = ix0 - x0_b;
                if ((unsigned)lx < (unsigned)bw) {
                    float mid = 0.5f * (xl + xr) - (float)ix0;
                    arow_b[lx] += dy * sdir * (1.0f - mid);
                    crow_b[lx + 1] += dy * sdir;
                } else if (lx < 0) {
                    crow_b[0] += dy * sdir;
                }
            } else {
                float inv_dx = 1.0f / (xr - xl);
                float cur_x = xl;
                int start_i = ix0;
                if (start_i < x0_b) {
                    crow_b[0] += (dy * ((fx0_b - xl) * inv_dx)) * sdir;
                    cur_x = fx0_b;
                    start_i = x0_b;
                }
                int end_i = ix1 < x1_b ? ix1 : x1_b - 1;
                for (int ix = start_i; ix <= end_i; ix++) {
                    float nx = (float)(ix + 1);
                    if (nx > xr) nx = xr;
                    float seg_dy = dy * (nx - cur_x) * inv_dx;
                    float mid = 0.5f * (cur_x + nx) - (float)ix;
                    int lx = ix - x0_b;
                    arow_b[lx] += seg_dy * sdir * (1.0f - mid);
                    crow_b[lx + 1] += seg_dy * sdir;
                    cur_x = nx;
                }
            }
        }
    }

    /* Double-precision prefix sum across each scanline eliminates float cancellation drift */
    for (int y = by0; y < by1; y++) {
        size_t roff = (size_t)(y - by0) * stride;
        const float *crow_b = cov + roff;
        const float *arow_b = area + roff;
        double wacc = 0.0;
        if (c->out_mask) {
            uint8_t *mrow = c->out_mask + (size_t)y * (size_t)W;
            if (x0_b > 0) memset(mrow, 0, (size_t)x0_b);
            if (x1_b < W) memset(mrow + x1_b, 0, (size_t)(W - x1_b));
            for (int lx = 0; lx < bw; lx++) {
                int x = x0_b + lx;
                wacc += (double)crow_b[lx];
                double v = wacc + (double)arow_b[lx];
                double ac;
                if (c->even_odd) {
                    double fv = fmod(fabs(v), 2.0);
                    ac = fv <= 1.0 ? fv : (2.0 - fv);
                } else {
                    ac = fabs(v);
                    if (ac > 1.0) ac = 1.0;
                }
                uint8_t m = (uint8_t)(ac * 255.0 + 0.5);
                if (c->mask_intersect) mrow[x] = (uint8_t)(((uint32_t)mrow[x] * m + 127u) / 255u);
                else mrow[x] = m;
            }
        } else {
            uint8_t *drow = c->surf->rgba + (size_t)y * (size_t)W * 4u;
            const uint8_t *crow = c->surf->clip ? (c->surf->clip + (size_t)y * (size_t)W) : NULL;
            const uint8_t *srow = c->smask ? (c->smask + (size_t)y * (size_t)W) : NULL;
            bool fast_solid = (c->bm == PGB_BM_NORMAL && c->alpha >= 0.999f && !crow && !srow);
            uint32_t solid_u32 = 0;
            if (fast_solid) {
                uint8_t spx[4] = { pgb_f2u8(c->r), pgb_f2u8(c->g), pgb_f2u8(c->b), 255 };
                memcpy(&solid_u32, spx, 4);
            }
            for (int lx = 0; lx < bw; lx++) {
                wacc += (double)crow_b[lx];
                double v = wacc + (double)arow_b[lx];
                double ac;
                if (c->even_odd) {
                    double fv = fmod(fabs(v), 2.0);
                    ac = fv <= 1.0 ? fv : (2.0 - fv);
                } else {
                    ac = fabs(v);
                    if (ac > 1.0) ac = 1.0;
                }
                if (ac <= 1e-5) continue;
                int x = x0_b + lx;
                if (fast_solid && ac >= 0.9999) {
                    memcpy(drow + x * 4, &solid_u32, 4);
                    continue;
                }
                float eff = (float)ac * c->alpha;
                if (crow) eff *= crow[x] * (1.0f / 255.0f);
                if (srow) eff *= srow[x] * (1.0f / 255.0f);
                blend_unpremul_cov(drow + x * 4, c->r, c->g, c->b, eff, c->bm);
            }
        }
    }

    if (on_heap) { free(cov); free(area); }
}

/* Exact continuous-X per-pixel winding scanline rasterizer (SUB_Y = 2) for dense self-overlapping
 * paths (ne >= 50000, e.g. ovillo's 333k needles!). Evaluates exact ISO 32000-1 non-zero / even-odd
 * 1D continuous union inside every pixel without x-quantization error or signed-winding overcounting. */
/* O(m) 1-pass 8-bit bucket sort for packed (q16 << 1 | dir) crossings (L1D-hot, ~8x faster than Shellsort!) */
static inline void sort_u32_small(uint32_t *a, size_t n) {
    if (n <= 1) return;
    if (n <= 24) {
        for (size_t i = 1; i < n; i++) {
            uint32_t v = a[i];
            size_t j = i;
            while (j > 0 && a[j - 1] > v) { a[j] = a[j - 1]; j--; }
            a[j] = v;
        }
        return;
    }
    if (n <= 192) {
        /* 5-bit (32-bucket) radix for typical dense-core crossing counts (8x fewer buckets than 256!) */
        uint16_t cnt[32];
        uint16_t off[32];
        uint32_t tmp[192];
        memset(cnt, 0, sizeof(cnt));
        for (size_t i = 0; i < n; i++) cnt[(a[i] >> 12) & 31u]++;
        uint16_t acc = 0;
        for (int b = 0; b < 32; b++) { off[b] = acc; acc = (uint16_t)(acc + cnt[b]); }
        uint16_t cur[32];
        memcpy(cur, off, sizeof(cur));
        for (size_t i = 0; i < n; i++) tmp[cur[(a[i] >> 12) & 31u]++] = a[i];
        for (int b = 0; b < 32; b++) {
            uint16_t c = cnt[b];
            if (c == 0) continue;
            uint16_t s = off[b];
            if (c == 1) {
                a[s] = tmp[s];
            } else if (c == 2) {
                uint32_t u = tmp[s], v = tmp[s + 1];
                if (u <= v) { a[s] = u; a[s + 1] = v; }
                else        { a[s] = v; a[s + 1] = u; }
            } else {
                memcpy(a + s, tmp + s, (size_t)c * sizeof(uint32_t));
                for (uint16_t i = 1; i < c; i++) {
                    uint32_t v = a[s + i];
                    uint16_t j = i;
                    while (j > 0 && a[s + j - 1] > v) { a[s + j] = a[s + j - 1]; j--; }
                    a[s + j] = v;
                }
            }
        }
        return;
    }
    if (n <= 2048) {
        uint16_t cnt[256];
        uint16_t off[256];
        uint32_t tmp[2048];
        memset(cnt, 0, sizeof(cnt));
        for (size_t i = 0; i < n; i++) cnt[(a[i] >> 9) & 255u]++;
        uint16_t acc = 0;
        for (int b = 0; b < 256; b++) { off[b] = acc; acc = (uint16_t)(acc + cnt[b]); }
        uint16_t cur[256];
        memcpy(cur, off, sizeof(cur));
        for (size_t i = 0; i < n; i++) tmp[cur[(a[i] >> 9) & 255u]++] = a[i];
        for (int b = 0; b < 256; b++) {
            uint16_t c = cnt[b];
            if (c == 0) continue;
            uint16_t s = off[b];
            if (c == 1) {
                a[s] = tmp[s];
            } else if (c == 2) {
                uint32_t u = tmp[s], v = tmp[s + 1];
                if (u <= v) { a[s] = u; a[s + 1] = v; }
                else        { a[s] = v; a[s + 1] = u; }
            } else {
                memcpy(a + s, tmp + s, (size_t)c * sizeof(uint32_t));
                for (uint16_t i = 1; i < c; i++) {
                    uint32_t v = a[s + i];
                    uint16_t j = i;
                    while (j > 0 && a[s + j - 1] > v) { a[s + j] = a[s + j - 1]; j--; }
                    a[s + j] = v;
                }
            }
        }
        return;
    }
    static const size_t gaps[] = { 701, 301, 132, 57, 23, 10, 4, 1 };
    for (size_t g = 0; g < 8; g++) {
        size_t gap = gaps[g];
        if (gap >= n) continue;
        for (size_t i = gap; i < n; i++) {
            uint32_t v = a[i];
            size_t j = i;
            while (j >= gap && a[j - gap] > v) { a[j] = a[j - gap]; j -= gap; }
            a[j] = v;
        }
    }
}

typedef struct aet_edge {
    float x; /* at y0: every row starts from the vertex, so no error builds up on the way down */
    float dxdy;
    float y0;
    float y1;
    int8_t dir;
} aet_edge;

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

    size_t aet_cap = 4096u;
    aet_edge *aet = (aet_edge *)malloc(aet_cap * sizeof(aet_edge));
    uint32_t *px_cnt = (uint32_t *)malloc((size_t)(bw + 1) * sizeof(uint32_t));
    uint32_t *px_off = (uint32_t *)malloc((size_t)(bw + 1) * sizeof(uint32_t));
    uint32_t *cov_row = (uint32_t *)malloc((size_t)bw * sizeof(uint32_t));
    if (!aet || !px_cnt || !px_off || !cov_row) {
        free(aet); free(px_cnt); free(px_off); free(cov_row);
        return;
    }

    size_t aet_len = 0;
    /* Seed AET with edges starting strictly above by0 that still reach into [by0, by1) (O(1) row skip!) */
    int pre_rows = by0 - c->y_min;
    float fH = (float)c->H;
    float fx0 = (float)x0_b;
    float fbw = (float)bw;
    for (int pr = 0; pr < pre_rows; pr++) {
        if (g_row_max_y1[pr] <= by0) continue;
        uint32_t ps = g_row_off[pr], pe = g_row_off[pr + 1];
        for (uint32_t k = ps; k < pe; k++) {
            const rast_edge *e = &edges[g_row_idx[k]];
            int e_iy1 = (e->y1 < fH) ? (int)ceilf(e->y1) : c->H;
            if (e_iy1 <= by0) continue;
            if (PGB_UNLIKELY(aet_len >= aet_cap)) {
                size_t ncap = aet_cap * 2u;
                aet_edge *na = (aet_edge *)realloc(aet, ncap * sizeof(aet_edge));
                if (!na) { free(aet); free(px_cnt); free(px_off); free(cov_row); return; }
                aet = na; aet_cap = ncap;
            }
            float dxdy = (e->x1 - e->x0) / (e->y1 - e->y0);
            aet[aet_len++] = (aet_edge){
                e->x0 - fx0,
                dxdy, e->y0, e->y1, (int8_t)e->dir
            };
        }
    }

    uint16_t *tmp_col = NULL;
    uint32_t *tmp_ev  = NULL;
    uint32_t *cross   = NULL;
    size_t cross_cap  = 0;

    /* Fast exact AET-direct crossing pass: compute px_cnt and pack events without redundant branch! */
    int sub_y_cnt = c->sub_y_cnt;
    uint32_t full_cq = 65536u * (uint32_t)sub_y_cnt;
    float inv_full_cq = 1.0f / (65536.0f * (float)sub_y_cnt);

    for (int r = 0; r < bh; r++) {
        int y = by0 + r;
        int gr = y - c->y_min;
        /* Add edges starting on exact row y directly from global CSR (zero per-band b_idx!) */
        uint32_t bs = g_row_off[gr], be = g_row_off[gr + 1];
        if (aet_len + (size_t)(be - bs) > aet_cap) {
            size_t ncap = aet_cap * 2u;
            while (ncap < aet_len + (size_t)(be - bs) + 1024u) ncap *= 2u;
            aet_edge *na = (aet_edge *)realloc(aet, ncap * sizeof(aet_edge));
            if (!na) break;
            aet = na; aet_cap = ncap;
        }
        for (uint32_t k = bs; k < be; k++) {
            const rast_edge *e = &edges[g_row_idx[k]];
            float dxdy = (e->x1 - e->x0) / (e->y1 - e->y0);
            aet[aet_len++] = (aet_edge){
                e->x0 - fx0,
                dxdy, e->y0, e->y1, (int8_t)e->dir
            };
        }

        /* Fast skip if this row has no active edges at all */
        if (aet_len == 0) continue;

        memset(cov_row, 0, (size_t)bw * sizeof(uint32_t));

        for (int s = 0; s < sub_y_cnt; s++) {
            float fy = (float)y + ((float)s + 0.5f) / (float)sub_y_cnt;
            if (aet_len > cross_cap) {
                size_t ncap = aet_len + (aet_len >> 2) + 1024u;
                free(tmp_col); free(tmp_ev); free(cross);
                tmp_col = (uint16_t *)malloc(ncap * sizeof(uint16_t));
                tmp_ev  = (uint32_t *)malloc(ncap * sizeof(uint32_t));
                cross   = (uint32_t *)malloc(ncap * sizeof(uint32_t));
                if (!tmp_col || !tmp_ev || !cross) { cross_cap = 0; break; }
                cross_cap = ncap;
            }

            memset(px_cnt, 0, (size_t)bw * sizeof(uint32_t));
            int wind_left = 0;
            size_t nc = 0;
            float fy_next = (float)(y + 1);

            size_t keep = 0;
            bool last_sub = (s == sub_y_cnt - 1);
            for (size_t i = 0; i < aet_len; i++) {
                aet_edge ae = aet[i];
                if (ae.y1 <= fy) continue;
                if (ae.y0 <= fy) {
                    float rx = ae.x + (fy - ae.y0) * ae.dxdy;
                    if (rx < 0.0f) {
                        wind_left += ae.dir;
                    } else if (rx < fbw) {
                        int lx = (int)rx;
                        if (PGB_UNLIKELY(lx >= bw)) lx = bw - 1;
                        float frac = rx - (float)lx;
                        if (PGB_UNLIKELY(frac < 0.0f)) frac = 0.0f;
                        uint32_t q = (uint32_t)(frac * 65536.0f);
                        if (q > 65535u) q = 65535u;
                        tmp_col[nc] = (uint16_t)lx;
                        tmp_ev[nc]  = (q << 1) | (ae.dir > 0 ? 1u : 0u);
                        px_cnt[lx]++;
                        nc++;
                    }
                }
                if (last_sub && ae.y1 > fy_next) {
                    aet[keep++] = ae;
                }
            }
            if (last_sub) aet_len = keep;
            if (nc == 0) {
                if (c->even_odd ? ((wind_left & 1) != 0) : (wind_left != 0)) {
                    for (int lx = 0; lx < bw; lx++) cov_row[lx] += 65536u;
                }
                continue;
            }
            uint32_t off = 0;
            for (int lx = 0; lx < bw; lx++) {
                px_off[lx] = off;
                off += px_cnt[lx];
                px_cnt[lx] = px_off[lx];
            }
            px_off[bw] = off;
            for (size_t i = 0; i < nc; i++) {
                cross[px_cnt[tmp_col[i]]++] = tmp_ev[i];
            }

            int w = wind_left;
            if (PGB_LIKELY(!c->even_odd)) {
                for (int lx = 0; lx < bw; lx++) {
                    uint32_t cs = px_off[lx], ce = px_off[lx + 1];
                    if (cs == ce) {
                        if (w != 0) cov_row[lx] += 65536u;
                        continue;
                    }
                    size_t m = ce - cs;
                    if (m > 1) sort_u32_small(cross + cs, m);
                    uint32_t prev_q = 0, cq = 0;
                    for (uint32_t k = cs; k < ce; k++) {
                        uint32_t ev = cross[k];
                        uint32_t q = ev >> 1;
                        int d = (ev & 1u) ? 1 : -1;
                        if (w != 0) cq += (q - prev_q);
                        w += d;
                        prev_q = q;
                    }
                    if (w != 0) cq += (65536u - prev_q);
                    cov_row[lx] += cq;
                }
            } else {
                for (int lx = 0; lx < bw; lx++) {
                    uint32_t cs = px_off[lx], ce = px_off[lx + 1];
                    if (cs == ce) {
                        if (w & 1) cov_row[lx] += 65536u;
                        continue;
                    }
                    size_t m = ce - cs;
                    if (m > 1) sort_u32_small(cross + cs, m);
                    uint32_t prev_q = 0, cq = 0;
                    for (uint32_t k = cs; k < ce; k++) {
                        uint32_t ev = cross[k];
                        uint32_t q = ev >> 1;
                        int d = (ev & 1u) ? 1 : -1;
                        if (w & 1) cq += (q - prev_q);
                        w += d;
                        prev_q = q;
                    }
                    if (w & 1) cq += (65536u - prev_q);
                    cov_row[lx] += cq;
                }
            }
        }

        /* Emit row y */
        if (c->out_mask) {
            uint8_t *mrow = c->out_mask + (size_t)y * (size_t)W;
            if (x0_b > 0) memset(mrow, 0, (size_t)x0_b);
            if (x1_b < W) memset(mrow + x1_b, 0, (size_t)(W - x1_b));
            for (int lx = 0; lx < bw; lx++) {
                uint32_t m = (cov_row[lx] * 255u + (full_cq / 2u)) / full_cq;
                if (m > 255u) m = 255u;
                int x = x0_b + lx;
                if (c->mask_intersect) mrow[x] = (uint8_t)(((uint32_t)mrow[x] * m + 127u) / 255u);
                else mrow[x] = (uint8_t)m;
            }
        } else {
            uint8_t *drow = c->surf->rgba + (size_t)y * (size_t)W * 4u;
            const uint8_t *crow = c->surf->clip ? (c->surf->clip + (size_t)y * (size_t)W) : NULL;
            const uint8_t *srow = c->smask ? (c->smask + (size_t)y * (size_t)W) : NULL;
            bool fast_solid = (c->bm == PGB_BM_NORMAL && c->alpha >= 0.999f && !crow && !srow);
            uint32_t solid_u32 = 0;
            if (fast_solid) {
                uint8_t spx[4] = { pgb_f2u8(c->r), pgb_f2u8(c->g), pgb_f2u8(c->b), 255 };
                memcpy(&solid_u32, spx, 4);
            }
            for (int lx = 0; lx < bw; lx++) {
                uint32_t cq = cov_row[lx];
                if (cq == 0) continue;
                int x = x0_b + lx;
                if (fast_solid && cq >= full_cq) {
                    memcpy(drow + x * 4, &solid_u32, 4);
                    continue;
                }
                float ac = (float)cq * inv_full_cq;
                float eff = ac * c->alpha;
                if (crow) eff *= crow[x] * (1.0f / 255.0f);
                if (srow) eff *= srow[x] * (1.0f / 255.0f);
                blend_unpremul_cov(drow + x * 4, c->r, c->g, c->b, eff, c->bm);
            }
        }
    }

    free(tmp_col); free(tmp_ev); free(cross);
    free(aet); free(px_cnt); free(px_off); free(cov_row);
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
#if PGB_ARM64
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

static void raster_fill_impl(pgb_surface *surf, uint8_t *out_mask, bool mask_intersect,
                             int W, int H, const pgb_path *path, pgb_mat ctm,
                             bool even_odd, float r, float g, float b, float alpha,
                             pgb_blend_mode bm, const uint8_t *smask, int nthreads) {
    if (path->subs_len == 0) {
        if (out_mask) memset(out_mask, 0, (size_t)W * (size_t)H); /* an empty clip lets nothing through */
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

        /* Fast-path A0: exact axis-aligned solid rectangle (e.g. page background `0 0 W H re f`!) */
        if (n == 4 &&
            ((fabsf(tx[0] - tx[1]) < 1e-4f && fabsf(ty[1] - ty[2]) < 1e-4f &&
              fabsf(tx[2] - tx[3]) < 1e-4f && fabsf(ty[3] - ty[0]) < 1e-4f) ||
             (fabsf(ty[0] - ty[1]) < 1e-4f && fabsf(tx[1] - tx[2]) < 1e-4f &&
              fabsf(ty[2] - ty[3]) < 1e-4f && fabsf(tx[3] - tx[0]) < 1e-4f))) {
            float rx0 = minx < 0.0f ? 0.0f : minx;
            float rx1 = maxx > (float)W ? (float)W : maxx;
            float ry0 = miny < 0.0f ? 0.0f : miny;
            float ry1 = maxy > (float)H ? (float)H : maxy;
            int iy0 = (int)floorf(ry0), iy1 = (int)ceilf(ry1);
            int ix0 = (int)floorf(rx0), ix1 = (int)ceilf(rx1);
            if (iy0 < 0) iy0 = 0;
            if (iy1 > H) iy1 = H;
            if (ix0 < 0) ix0 = 0;
            if (ix1 > W) ix1 = W;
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
                int in_x0 = (int)ceilf(rx0); if (in_x0 < ix0) in_x0 = ix0;
                int in_x1 = (int)floorf(rx1); if (in_x1 > ix1) in_x1 = ix1;
                if (in_x0 > in_x1) in_x0 = in_x1 = ix0;
                size_t area_px = (size_t)(ix1 - ix0) * (size_t)(iy1 - iy0);
                if (fast_norm && area_px >= 500000u && nthreads > 1) {
                    int bh = 128;
                    int nb = ((iy1 - iy0) + bh - 1) / bh;
                    rect_fill_band_ctx rctx = {
                        surf, ix0, ix1, iy0, iy1, in_x0, in_x1, rx0, rx1, ry0, ry1,
                        r, g, b, alpha, px_u32, base_a, base_sr, base_sg, base_sb, base_inv, bh
                    };
                    pgb_parallel_for_all_cpus(nb, rect_fill_band_task, &rctx);
                    return;
                }
                for (int y = iy0; y < iy1; y++) {
                    float cy0 = (float)y > ry0 ? (float)y : ry0;
                    float cy1 = (float)(y + 1) < ry1 ? (float)(y + 1) : ry1;
                    float cov_y = cy1 - cy0;
                    if (cov_y <= 1e-6f) continue;
                    uint8_t *drow = surf->rgba + (size_t)y * (size_t)W * 4u;
                    const uint8_t *crow = surf->clip ? (surf->clip + (size_t)y * (size_t)W) : NULL;
                    const uint8_t *srow = smask ? (smask + (size_t)y * (size_t)W) : NULL;
                    if (fast_norm && cov_y >= 0.9999f) {
                        int in_x0 = (int)ceilf(rx0); if (in_x0 < ix0) in_x0 = ix0;
                        int in_x1 = (int)floorf(rx1); if (in_x1 > ix1) in_x1 = ix1;
                        if (in_x0 > in_x1) in_x0 = in_x1 = ix0;
                        for (int x = ix0; x < in_x0; x++) {
                            float cx0 = (float)x > rx0 ? (float)x : rx0;
                            float cx1 = (float)(x + 1) < rx1 ? (float)(x + 1) : rx1;
                            float cov = (cx1 - cx0) * cov_y;
                            if (cov > 1e-6f) blend_unpremul_cov(drow + x * 4, r, g, b, cov * alpha, bm);
                        }
                        if (base_a == 255u) {
                            uint32_t *dp32 = (uint32_t *)(drow + in_x0 * 4);
                            int cnt = in_x1 - in_x0;
                            for (int i = 0; i < cnt; i++) dp32[i] = px_u32;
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
                    } else {
                        for (int x = ix0; x < ix1; x++) {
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
                            if (crow) eff *= crow[x] * (1.0f / 255.0f);
                            if (srow) eff *= srow[x] * (1.0f / 255.0f);
                            blend_unpremul_cov(drow + x * 4, r, g, b, eff, bm);
                        }
                    }
                }
            }
            return;
        }

        /* Sub-pixel polygon strictly inside a single integer pixel: exact Shoelace area in ~5 ns! */
        if ((maxx - minx) <= 1.0f && (maxy - miny) <= 1.0f &&
            floorf(minx) == floorf(maxx - 1e-6f) && floorf(miny) == floorf(maxy - 1e-6f)) {
            float area2 = 0.0f;
            for (size_t i = 0; i < n; i++) {
                size_t j = (i + 1 == n) ? 0 : i + 1;
                area2 += tx[i] * ty[j] - tx[j] * ty[i];
            }
            float poly_area = 0.5f * fabsf(area2);
            if (poly_area <= 1e-7f) return;
            float cx = 0.5f * (minx + maxx), cy = 0.5f * (miny + maxy);
            int ix = (int)floorf(cx), iy = (int)floorf(cy);
            if ((unsigned)ix < (unsigned)W && (unsigned)iy < (unsigned)H) {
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
                    if (surf->clip) eff *= surf->clip[(size_t)iy * (size_t)W + (size_t)ix] * (1.0f / 255.0f);
                    if (smask) eff *= smask[(size_t)iy * (size_t)W + (size_t)ix] * (1.0f / 255.0f);
                    blend_unpremul_cov(dp, r, g, b, eff, bm);
                }
            }
            return;
        }

        /* Stack-local exact analytical scanline for small polygons up to 48 px wide! */
        int bx0 = (minx > 0.0f) ? (int)floorf(minx) : 0;
        int bx1 = (maxx < (float)W) ? (int)ceilf(maxx) : W;
        int by0 = (miny > 0.0f) ? (int)floorf(miny) : 0;
        int by1 = (maxy < (float)H) ? (int)ceilf(maxy) : H;
        int bw = bx1 - bx0;
        if (bw > 0 && bw <= 48 && by0 < by1) {
            float cov_loc[52], area_loc[52];
            for (int y = by0; y < by1; y++) {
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
                    int ix0 = (int)floorf(xl), ix1 = (int)floorf(xr);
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
                const uint8_t *crow = surf->clip ? (surf->clip + (size_t)y * (size_t)W) : NULL;
                const uint8_t *srow = smask ? (smask + (size_t)y * (size_t)W) : NULL;
                for (int lx = 0; lx < bw; lx++) {
                    wacc += cov_loc[lx];
                    float v = wacc + area_loc[lx];
                    float ac = even_odd ? (fmodf(fabsf(v), 2.0f) <= 1.0f ? fmodf(fabsf(v), 2.0f) : 2.0f - fmodf(fabsf(v), 2.0f))
                                        : (fabsf(v) > 1.0f ? 1.0f : fabsf(v));
                    if (ac <= 1e-5f) continue;
                    int x = bx0 + lx;
                    float eff = ac * alpha;
                    if (crow) eff *= crow[x] * (1.0f / 255.0f);
                    if (srow) eff *= srow[x] * (1.0f / 255.0f);
                    blend_unpremul_cov(drow + x * 4, r, g, b, eff, bm);
                }
            }
            return;
        }
    }

    /* General exact analytical scanline rasterizer (zero brittle thin-needle shortcuts)! */
    /* Build edge list + per-row bucket list (clipped to [0, H)) */
    size_t max_edges = path->pts_len + path->subs_len;
    rast_edge *edges = (rast_edge *)malloc(max_edges * sizeof(rast_edge));
    if (!edges) {
        if (out_mask) memset(out_mask, 0, (size_t)W * (size_t)H);
        return;
    }
    size_t ne = 0;
    int y_min = H, y_max = 0;
    int x_min = W, x_max = 0;

    for (size_t si = 0; si < path->subs_len; si++) {
        const pgb_subpath *sp = &path->subs[si];
        if (sp->count < 2) continue;
        const pgb_pt *p = path->pts + sp->start;
        float ma = (float)ctm.a, mb = (float)ctm.b, mc = (float)ctm.c, md = (float)ctm.d;
        float me = (float)ctm.e, mf = (float)ctm.f;
        float fH = (float)H, fW = (float)W;
        double px_d, py_d;
        bool use_f32 = (fabs(ctm.e) < 1e6 && fabs(ctm.f) < 1e6 &&
                        fabs(ctm.a) < 1e5 && fabs(ctm.d) < 1e5);
        float px = 0.0f, py = 0.0f, fx = 0.0f, fy = 0.0f;
        double fx_d = 0.0, fy_d = 0.0;
        if (PGB_LIKELY(use_f32)) {
            px = fx = ma * p[0].x + mc * p[0].y + me;
            py = fy = mb * p[0].x + md * p[0].y + mf;
        } else {
            pgb_mat_apply(ctm, p[0].x, p[0].y, &px_d, &py_d);
            fx_d = px_d; fy_d = py_d;
        }
        for (size_t i = 1; i <= sp->count; i++) {
            float x0, y0, x1, y1;
            int32_t dir;
            if (PGB_LIKELY(use_f32)) {
                float nx = (i < sp->count) ? (ma * p[i].x + mc * p[i].y + me) : fx;
                float ny = (i < sp->count) ? (mb * p[i].x + md * p[i].y + mf) : fy;
                if (fabsf(ny - py) > 1e-7f && isfinite(px) && isfinite(py) && isfinite(nx) && isfinite(ny)) {
                    if (py < ny) { x0 = px; y0 = py; x1 = nx; y1 = ny; dir = 1; }
                    else         { x0 = nx; y0 = ny; x1 = px; y1 = py; dir = -1; }
                    if (y1 > 0.0f && y0 < fH) {
                        int r0 = (y0 > 0.0f) ? (int)floorf(y0) : 0;
                        int r1 = (y1 < fH) ? (int)ceilf(y1) : H;
                        if (r0 < y_min) y_min = r0;
                        if (r1 > y_max) y_max = r1;
                        float exmin = x0 < x1 ? x0 : x1;
                        float exmax = x0 > x1 ? x0 : x1;
                        int c0 = (exmin <= 0.0f) ? 0 : ((exmin >= fW) ? W : (int)exmin);
                        int c1 = (exmax <= 0.0f) ? 0 : ((exmax >= fW) ? W : ((int)exmax + 1));
                        if (c0 < x_min) x_min = c0;
                        if (c1 > x_max) x_max = c1;
                        edges[ne++] = (rast_edge){ x0, y0, x1, y1, dir };
                    }
                }
                px = nx; py = ny;
            } else {
                double nx_d, ny_d;
                if (i < sp->count) pgb_mat_apply(ctm, p[i].x, p[i].y, &nx_d, &ny_d);
                else { nx_d = fx_d; ny_d = fy_d; }
                if (isfinite(px_d) && isfinite(py_d) && isfinite(nx_d) && isfinite(ny_d) && fabs(ny_d - py_d) > 1e-7) {
                    if (py_d < ny_d) { x0 = (float)px_d; y0 = (float)py_d; x1 = (float)nx_d; y1 = (float)ny_d; dir = 1; }
                    else             { x0 = (float)nx_d; y0 = (float)ny_d; x1 = (float)px_d; y1 = (float)py_d; dir = -1; }
                    if (isfinite(x0) && isfinite(y0) && isfinite(x1) && isfinite(y1) && y1 > 0.0f && y0 < fH) {
                        int r0 = (y0 > 0.0f) ? (int)floorf(y0) : 0;
                        int r1 = (y1 < fH) ? (int)ceilf(y1) : H;
                        if (r0 < y_min) y_min = r0;
                        if (r1 > y_max) y_max = r1;
                        float exmin = x0 < x1 ? x0 : x1;
                        float exmax = x0 > x1 ? x0 : x1;
                        int c0 = (exmin <= 0.0f) ? 0 : ((exmin >= fW) ? W : (int)floorf(exmin));
                        int c1 = (exmax <= 0.0f) ? 0 : ((exmax >= fW) ? W : (int)ceilf(exmax));
                        if (c0 < x_min) x_min = c0;
                        if (c1 > x_max) x_max = c1;
                        edges[ne++] = (rast_edge){ x0, y0, x1, y1, dir };
                    }
                }
                px_d = nx_d; py_d = ny_d;
            }
        }
    }

    if (ne >= 4096) {
        ne = cancel_opposite_edges(edges, ne);
    }

    if (ne == 0 || y_min >= y_max || x_min >= x_max) {
        if (out_mask) memset(out_mask, 0, (size_t)W * (size_t)H);
        free(edges);
        return;
    }

    if (ne * 4u < max_edges * 3u) {
        rast_edge *shrunk = (rast_edge *)realloc(edges, ne * sizeof(rast_edge));
        if (shrunk) edges = shrunk;
    }

    /* If creating a clip mask and y_min > 0 or y_max < H, zero out-of-range rows */
    if (out_mask) {
        if (y_min > 0) memset(out_mask, 0, (size_t)y_min * (size_t)W);
        if (y_max < H) memset(out_mask + (size_t)y_max * (size_t)W, 0, (size_t)(H - y_max) * (size_t)W);
    }

    /* Adaptive sub-pixel Y sampling (SUB_Y=4 ONLY when sub-pixel-height horizontal features exist,
     * else SUB_Y=2) and tight band partitioning to minimize AET seeding overhead! */
    int bw = x_max - x_min;
    bool use_exact = (ne >= 32768 && bw <= 65535);
    int nt = nthreads > 0 ? nthreads : 1;
    int sub_y_cnt = 2;
    int band_h;
    if (use_exact) {
        size_t short_y = 0;
        for (size_t ei = 0; ei < ne; ei++) {
            float dy = edges[ei].y1 - edges[ei].y0;
            if (dy < 0.75f && fabsf(edges[ei].x1 - edges[ei].x0) > 2.0f * dy) short_y++;
        }
        if (short_y * 100u > ne) sub_y_cnt = 4;
        int target_bands = pgb_num_all_cpus() * 3;
        if (target_bands < 8) target_bands = 8;
        if (target_bands > 32) target_bands = 32;
        band_h = ((y_max - y_min) + target_bands - 1) / target_bands;
        if (band_h < 16) band_h = 16;
    } else {
        band_h = (bw <= 256) ? 32 : ((bw <= 512) ? 16 : 8);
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
                int e_iy0 = (edges[ei].y0 > 0.0f) ? (int)floorf(edges[ei].y0) : 0;
                int e_iy1 = (edges[ei].y1 < fH) ? (int)ceilf(edges[ei].y1) : H;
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
                    int e_iy0 = (edges[ei].y0 > 0.0f) ? (int)floorf(edges[ei].y0) : 0;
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
        surf, out_mask, mask_intersect, r, g, b, alpha, bm, smask
    };
    pgb_parallel_fn task_fn = use_exact ? exact_scan_band_task : band_scan_task;
    if (use_exact && n_bands > 1 && nt > 1) {
        pgb_parallel_for_all_cpus(n_bands, task_fn, &bctx);
    } else if (n_bands > 1 && nt > 1 && (ne >= 512 || (ne >= 128 && (y_max - y_min) >= 64 && bw >= 64))) {
        pgb_parallel_for(n_bands, nt, task_fn, &bctx);
    } else {
        for (int bi = 0; bi < n_bands; bi++) task_fn(bi, 0, &bctx);
    }
    free(g_row_off);
    free(g_row_idx);
    free(g_row_max_y1);
    free(edges);
}

void pgb_raster_fill(pgb_surface *surf, const pgb_path *path, pgb_mat ctm,
                     bool even_odd, float r, float g, float b, float alpha,
                     pgb_blend_mode bm, const uint8_t *smask, int nthreads) {
    raster_fill_impl(surf, NULL, false, surf->w, surf->h, path, ctm, even_odd,
                     r, g, b, alpha, bm, smask, nthreads);
}

void pgb_raster_clip_mask(const pgb_path *path, pgb_mat ctm, bool even_odd,
                          int w, int h, uint8_t *mask, bool intersect) {
    raster_fill_impl(NULL, mask, intersect, w, h, path, ctm, even_odd,
                     0, 0, 0, 1.0f, PGB_BM_NORMAL, NULL, 1);
}

/* ============================================================================
 * Analytical Stroke Rasterizer (with Sub-Pixel Dash Duty-Cycle & Fast Lines!)
 * ============================================================================ */

/* Draw a single thick or thin line segment (x0,y0)-(x1,y1) of device width `wpx`
 * using exact analytical distance/coverage (ultra-fast for guiones & abismo!). */
static void draw_segment_analytic(pgb_surface *surf,
                                  double x0, double y0, double x1, double y1,
                                  double wpx, int line_cap,
                                  float r, float g, float b, float alpha,
                                  pgb_blend_mode bm, const uint8_t *smask) {
    if (!isfinite(x0) || !isfinite(y0) || !isfinite(x1) || !isfinite(y1) || !isfinite(wpx)) return;
    int W = surf->w, H = surf->h;
    if (wpx > (double)(W + H) * 2.0) wpx = (double)(W + H) * 2.0;
    double dx = x1 - x0, dy = y1 - y0;
    double len = hypot(dx, dy);
    if (!isfinite(len)) return;
    if (len < 1e-9) {
        /* ISO 32000-1 §8.4.3.3: zero-length subpath paints a filled circle of diameter wpx ONLY for round cap (1 J) */
        if (line_cap != 1) return;
        double rad = 0.5 * wpx;
        double rad2 = rad * rad;
        int ix0 = (int)floor(x0 - rad); if (ix0 < 0) ix0 = 0;
        int ix1 = (int)ceil(x0 + rad);  if (ix1 > W) ix1 = W;
        int iy0 = (int)floor(y0 - rad); if (iy0 < 0) iy0 = 0;
        int iy1 = (int)ceil(y0 + rad);  if (iy1 > H) iy1 = H;
        if (ix0 >= ix1 || iy0 >= iy1) return;
        for (int py = iy0; py < iy1; py++) {
            uint8_t *drow = surf->rgba + (size_t)py * (size_t)W * 4u;
            const uint8_t *crow = surf->clip ? (surf->clip + (size_t)py * (size_t)W) : NULL;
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
                if (crow) eff *= crow[px] * (1.0f / 255.0f);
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
    double pad = half_w + 1.5;
    double fx0 = fmin(x0, x1) - pad, fx1 = fmax(x0, x1) + pad;
    double fy0 = fmin(y0, y1) - pad, fy1 = fmax(y0, y1) + pad;
    if (fx1 <= 0.0 || fx0 >= (double)W || fy1 <= 0.0 || fy0 >= (double)H) return;
    int ix0 = (fx0 > 0.0) ? (int)floor(fx0) : 0;
    int ix1 = (fx1 < (double)W) ? (int)ceil(fx1) : W;
    int iy0 = (fy0 > 0.0) ? (int)floor(fy0) : 0;
    int iy1 = (fy1 < (double)H) ? (int)ceil(fy1) : H;
    if (ix0 >= ix1 || iy0 >= iy1) return;

    /* Fast path for thin sub-pixel segments (wpx < 1.0, e.g., abismo grids & small borders!) */
    if (wpx < 1.0) {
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
            int ix = (int)floor(cx), iy = (int)floor(cy);
            if ((unsigned)ix < (unsigned)W && (unsigned)iy < (unsigned)H) {
                float eff = (float)(seg_cov * alpha);
                if (surf->clip) eff *= surf->clip[(size_t)iy * (size_t)W + (size_t)ix] * (1.0f / 255.0f);
                if (smask) eff *= smask[(size_t)iy * (size_t)W + (size_t)ix] * (1.0f / 255.0f);
                blend_unpremul_cov(surf->rgba + ((size_t)iy * (size_t)W + (size_t)ix) * 4u,
                                   r, g, b, eff, bm);
            }
        }
        return;
    }

    /* Exact analytical rotated-box coverage for thick segments (crushes guiones!) */
    double ux = dx / len, uy = dy / len;
    double nx = -uy, ny = ux;
    double cap_ext = (line_cap == 2) ? half_w : 0.0; /* butt=0, round=1, square=2 */
    bool fast_norm = (bm == PGB_BM_NORMAL && !surf->clip && !smask && line_cap != 1);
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
            int nxa = (int)floor(xa); if (nxa > rx0) rx0 = nxa;
            int nxb = (int)ceil(xb);  if (nxb < rx1) rx1 = nxb;
        }
        if (rx0 >= rx1) continue;

        uint8_t *drow = surf->rgba + (size_t)y * (size_t)W * 4u;

        if (fast_norm) {
            double px0 = (double)rx0 + 0.5 - x0;
            double along = px0 * ux + py * uy;
            double perp_s = px0 * nx + py * ny;
            double hw_in = half_w - 0.5;
            double hw_out = half_w + 0.5;
            for (int x = rx0; x < rx1; x++, along += ux, perp_s += nx) {
                double ap = fabs(perp_s);
                if (ap >= hw_out) continue;
                if (along <= -cap_ext - 0.5 || along >= len + cap_ext + 0.5) continue;
                uint8_t *dp = drow + x * 4;
                if (ap <= hw_in && along >= -cap_ext + 0.5 && along <= len + cap_ext - 0.5) {
                    /* Interior pixel: 100% coverage -> zero float math, pure integer blend! */
                    dp[0] = (uint8_t)(base_sr + ((dp[0] * base_inv + 127u) / 255u));
                    dp[1] = (uint8_t)(base_sg + ((dp[1] * base_inv + 127u) / 255u));
                    dp[2] = (uint8_t)(base_sb + ((dp[2] * base_inv + 127u) / 255u));
                    dp[3] = (uint8_t)(base_a  + ((dp[3] * base_inv + 127u) / 255u));
                } else {
                    double cp = hw_out - ap; if (cp > 1.0) cp = 1.0;
                    double cs = along + cap_ext + 0.5; if (cs > 1.0) cs = 1.0;
                    double ce = len + cap_ext - along + 0.5; if (ce > 1.0) ce = 1.0;
                    double cov = cp * (cs < ce ? cs : ce);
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

        const uint8_t *crow = surf->clip ? (surf->clip + (size_t)y * (size_t)W) : NULL;
        const uint8_t *mrow = smask ? (smask + (size_t)y * (size_t)W) : NULL;

        for (int x = rx0; x < rx1; x++) {
            double px = (double)x + 0.5 - x0;
            double along = px * ux + py * uy;
            double perp  = fabs(px * nx + py * ny);

            float cov;
            if (line_cap == 1) {
                double cl = along < 0.0 ? 0.0 : (along > len ? len : along);
                double d = hypot(px - cl * ux, py - cl * uy);
                cov = (float)pgb_clampd(half_w + 0.5 - d, 0.0, 1.0);
            } else {
                double c_perp  = pgb_clampd(half_w + 0.5 - perp, 0.0, 1.0);
                double c_start = pgb_clampd(along + cap_ext + 0.5, 0.0, 1.0);
                double c_end   = pgb_clampd(len + cap_ext - along + 0.5, 0.0, 1.0);
                cov = (float)(c_perp * (c_start < c_end ? c_start : c_end));
            }
            if (cov <= 1e-5f) continue;
            float eff = cov * alpha;
            if (crow) eff *= crow[x] * (1.0f / 255.0f);
            if (mrow) eff *= mrow[x] * (1.0f / 255.0f);
            blend_unpremul_cov(drow + x * 4, r, g, b, eff, bm);
        }
    }
}

/* Parallel horizontal-band batch stroke rasterizer (crushes guiones AND abismo block grids!) */
typedef struct stroke_batch_ctx {
    pgb_surface *surf;
    const pgb_stroke_seg *segs;
    size_t n_segs;
    int y_min, y_max;
    int n_bands;
} stroke_batch_ctx;

/* Exact projected unit-square CDF for R = a*U + b*V (U,V ~ Uniform[-0.5,0.5], a >= b >= 0).
 * Astra Pass 2 §1.2-1.4: gives exact clipped square area inside [-hw, +hw] in 8 FLOPs! */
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
        if (wpx < 1.0) {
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
                int ix = (int)floor(cx + i * sx), iy = (int)floor(cy + i * sy);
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
        double pad = half_w + 1.5;
        double bx0_f = fmin(x0, x1) - pad, bx1_f = fmax(x0, x1) + pad;
        double by0_f = fmin(y0, y1) - pad, by1_f = fmax(y0, y1) + pad;
        if (bx1_f <= 0.0 || bx0_f >= (double)W || by1_f <= (double)by0 || by0_f >= (double)by1) continue;
        int ix0 = (bx0_f > 0.0) ? (int)floor(bx0_f) : 0;
        int ix1 = (bx1_f < (double)W) ? (int)ceil(bx1_f) : W;
        int iy0 = (by0_f > (double)by0) ? (int)floor(by0_f) : by0;
        int iy1 = (by1_f < (double)by1) ? (int)ceil(by1_f) : by1;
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
                int nxa = (int)floor(xa); if (nxa > rx0) rx0 = nxa;
                int nxb = (int)ceil(xb);  if (nxb < rx1) rx1 = nxb;
            }
            if (rx0 >= rx1) continue;
            uint8_t *drow = rgba + (size_t)y * (size_t)W * 4u;
            double px0 = (double)rx0 + 0.5 - x0;
            double along = px0 * ux + py * uy;
            double perp_s = px0 * nx + py * ny;
            /* Fast exact interior span [in_l, in_r) where ALL pixels have 100% coverage! */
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
                    double a0 = (-cap_ext + 0.5 - uy * py) / ux + x0 - 0.5;
                    double a1 = (len + cap_ext - 0.5 - uy * py) / ux + x0 - 0.5;
                    if (a0 > a1) { double tmp = a0; a0 = a1; a1 = tmp; }
                    if (a0 > lo_x) lo_x = a0;
                    if (a1 < hi_x) hi_x = a1;
                } else {
                    double av = uy * py;
                    if (av < -cap_ext + 0.5 || av > len + cap_ext - 0.5) lo_x = hi_x;
                }
                in_l = (int)ceil(lo_x);
                in_r = (int)floor(hi_x) + 1;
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
                if (along <= -cap_ext - 0.5 || along >= len + cap_ext + 0.5) continue;
                uint8_t *dp = drow + x * 4;
                if (ap <= hw_in && along >= -cap_ext + 0.5 && along <= len + cap_ext - 0.5) {
                    uint32_t t0 = dp[0] * base_inv + 128u; dp[0] = (uint8_t)(base_sr + ((t0 + (t0 >> 8)) >> 8));
                    uint32_t t1 = dp[1] * base_inv + 128u; dp[1] = (uint8_t)(base_sg + ((t1 + (t1 >> 8)) >> 8));
                    uint32_t t2 = dp[2] * base_inv + 128u; dp[2] = (uint8_t)(base_sb + ((t2 + (t2 >> 8)) >> 8));
                    uint32_t t3 = dp[3] * base_inv + 128u; dp[3] = (uint8_t)(base_a  + ((t3 + (t3 >> 8)) >> 8));
                } else {
                    double cp = sq_proj_cdf(half_w - perp_s, a_n, b_n, r_half) -
                                sq_proj_cdf(-half_w - perp_s, a_n, b_n, r_half);
                    double cs = along + cap_ext + 0.5; if (cs > 1.0) cs = 1.0;
                    double ce = len + cap_ext - along + 0.5; if (ce > 1.0) ce = 1.0;
                    double cov = cp * (cs < ce ? cs : ce);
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

            /* Right boundary pixels [in_r, rx1) */
            for (x = in_r; x < rx1; x++, along += ux, perp_s += nx) {
                double ap = fabs(perp_s);
                if (ap >= hw_out) continue;
                if (along <= -cap_ext - 0.5 || along >= len + cap_ext + 0.5) continue;
                uint8_t *dp = drow + x * 4;
                if (ap <= hw_in && along >= -cap_ext + 0.5 && along <= len + cap_ext - 0.5) {
                    uint32_t t0 = dp[0] * base_inv + 128u; dp[0] = (uint8_t)(base_sr + ((t0 + (t0 >> 8)) >> 8));
                    uint32_t t1 = dp[1] * base_inv + 128u; dp[1] = (uint8_t)(base_sg + ((t1 + (t1 >> 8)) >> 8));
                    uint32_t t2 = dp[2] * base_inv + 128u; dp[2] = (uint8_t)(base_sb + ((t2 + (t2 >> 8)) >> 8));
                    uint32_t t3 = dp[3] * base_inv + 128u; dp[3] = (uint8_t)(base_a  + ((t3 + (t3 >> 8)) >> 8));
                } else {
                    double cp = sq_proj_cdf(half_w - perp_s, a_n, b_n, r_half) -
                                sq_proj_cdf(-half_w - perp_s, a_n, b_n, r_half);
                    double cs = along + cap_ext + 0.5; if (cs > 1.0) cs = 1.0;
                    double ce = len + cap_ext - along + 0.5; if (ce > 1.0) ce = 1.0;
                    double cov = cp * (cs < ce ? cs : ce);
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

/* Conflation-free band accumulator for same-color abutting/overlapping micro-dashed thick strokes
 * (eliminates seam alpha-holes between adjacent strips while preserving exact src_over on overlaps!). */
static void stroke_batch_microdash_band_task(int bidx, int wid, void *v) {
    (void)wid;
    stroke_batch_ctx *c = (stroke_batch_ctx *)v;
    int W = c->surf->w, H = c->surf->h;
    int span = c->y_max - c->y_min;
    int by0 = c->y_min + (bidx * span) / c->n_bands;
    int by1 = c->y_min + ((bidx + 1) * span) / c->n_bands;
    int bh = by1 - by0;
    if (bh <= 0) return;

    size_t npx = (size_t)bh * (size_t)W;
    float *geo = (float *)calloc(npx, sizeof(float));
    float *ink = (float *)calloc(npx, sizeof(float));
    if (!geo || !ink) { free(geo); free(ink); stroke_batch_band_task(bidx, wid, v); return; }

    const pgb_stroke_seg *segs = c->segs;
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
        double pad = half_w + 1.5;
        double bx0_f = fmin(x0, x1) - pad, bx1_f = fmax(x0, x1) + pad;
        double by0_f = fmin(y0, y1) - pad, by1_f = fmax(y0, y1) + pad;
        if (bx1_f <= 0.0 || bx0_f >= (double)W || by1_f <= (double)by0 || by0_f >= (double)by1) continue;
        int ix0 = (bx0_f > 0.0) ? (int)floor(bx0_f) : 0;
        int ix1 = (bx1_f < (double)W) ? (int)ceil(bx1_f) : W;
        int iy0 = (by0_f > (double)by0) ? (int)floor(by0_f) : by0;
        int iy1 = (by1_f < (double)by1) ? (int)ceil(by1_f) : by1;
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

        for (int y = iy0; y < iy1; y++) {
            double py = (double)y + 0.5 - y0;
            int rx0 = ix0, rx1 = ix1;
            if (inv_nx != 0.0) {
                double c_val = -ny * py;
                double bound = half_w + 0.85;
                double xa = (c_val - bound) * inv_nx + x0;
                double xb = (c_val + bound) * inv_nx + x0;
                if (xa > xb) { double t = xa; xa = xb; xb = t; }
                int nxa = (int)floor(xa); if (nxa > rx0) rx0 = nxa;
                int nxb = (int)ceil(xb);  if (nxb < rx1) rx1 = nxb;
            }
            if (rx0 >= rx1) continue;

            float *grow = geo + (size_t)(y - by0) * (size_t)W;
            float *irow = ink + (size_t)(y - by0) * (size_t)W;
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
                    double a0 = (-cap_ext + 0.5 - uy * py) / ux + x0 - 0.5;
                    double a1 = (len + cap_ext - 0.5 - uy * py) / ux + x0 - 0.5;
                    if (a0 > a1) { double tmp = a0; a0 = a1; a1 = tmp; }
                    if (a0 > lo_x) lo_x = a0;
                    if (a1 < hi_x) hi_x = a1;
                } else {
                    double av = uy * py;
                    if (av < -cap_ext + 0.5 || av > len + cap_ext - 0.5) lo_x = hi_x;
                }
                in_l = (int)ceil(lo_x);
                in_r = (int)floor(hi_x) + 1;
                if (in_l < rx0) in_l = rx0;
                if (in_r > rx1) in_r = rx1;
                if (in_l > in_r) in_l = in_r = rx0;
            } else {
                in_l = in_r = rx0;
            }

            for (int x = rx0; x < in_l; x++, along += ux, perp_s += nx) {
                double ap = fabs(perp_s);
                if (ap >= hw_out) continue;
                if (along <= -cap_ext - 0.5 || along >= len + cap_ext + 0.5) continue;
                float q;
                if (ap <= hw_in && along >= -cap_ext + 0.5 && along <= len + cap_ext - 0.5) {
                    q = 1.0f;
                } else {
                    double cp = sq_proj_cdf(half_w - perp_s, a_n, b_n, r_half) -
                                sq_proj_cdf(-half_w - perp_s, a_n, b_n, r_half);
                    double cs = along + cap_ext + 0.5; if (cs > 1.0) cs = 1.0;
                    double ce = len + cap_ext - along + 0.5; if (ce > 1.0) ce = 1.0;
                    q = (float)(cp * (cs < ce ? cs : ce));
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
                double ap = fabs(perp_s);
                if (ap >= hw_out) continue;
                if (along <= -cap_ext - 0.5 || along >= len + cap_ext + 0.5) continue;
                float q;
                if (ap <= hw_in && along >= -cap_ext + 0.5 && along <= len + cap_ext - 0.5) {
                    q = 1.0f;
                } else {
                    double cp = sq_proj_cdf(half_w - perp_s, a_n, b_n, r_half) -
                                sq_proj_cdf(-half_w - perp_s, a_n, b_n, r_half);
                    double cs = along + cap_ext + 0.5; if (cs > 1.0) cs = 1.0;
                    double ce = len + cap_ext - along + 0.5; if (ce > 1.0) ce = 1.0;
                    q = (float)(cp * (cs < ce ? cs : ce));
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

    float fr = segs[0].fr, fg = segs[0].fg, fb = segs[0].fb;
    uint8_t *rgba = c->surf->rgba;
    for (int y = by0; y < by1; y++) {
        const float *irow = ink + (size_t)(y - by0) * (size_t)W;
        uint8_t *drow = rgba + (size_t)y * (size_t)W * 4u;
        for (int x = 0; x < W; x++) {
            float a = irow[x];
            if (a <= 1e-6f) continue;
            if (a > 1.0f) a = 1.0f;
            float inv = 1.0f - a;
            uint8_t *dp = drow + x * 4;
            dp[0] = (uint8_t)(fr * a + (float)dp[0] * inv + 0.5f);
            dp[1] = (uint8_t)(fg * a + (float)dp[1] * inv + 0.5f);
            dp[2] = (uint8_t)(fb * a + (float)dp[2] * inv + 0.5f);
            dp[3] = (uint8_t)(255.0f * a + (float)dp[3] * inv + 0.5f);
        }
    }
    free(geo);
    free(ink);
}

void pgb_raster_stroke_batch(pgb_surface *surf, const pgb_stroke_seg *segs, size_t n_segs, int nthreads) {
    if (n_segs == 0) return;
    int H = surf->h;
    float fmin_y = (float)H, fmax_y = 0.0f;
    bool all_same_microdash = (n_segs >= 2 && segs[0].is_micro_dash && segs[0].wpx >= 1.0f);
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
    int y_min = (fmin_y > 0.0f) ? (int)floorf(fmin_y) : 0;
    int y_max = (fmax_y < (float)H) ? (int)ceilf(fmax_y) : H;
    if (y_min >= y_max) return;
    int span = y_max - y_min;
    int nbands = nthreads > 1 ? nthreads : 1;
    if (nbands > 16) nbands = 16;
    if (nbands > span) nbands = span;
    stroke_batch_ctx ctx = { surf, segs, n_segs, y_min, y_max, nbands };
    pgb_parallel_fn fn = all_same_microdash ? stroke_batch_microdash_band_task : stroke_batch_band_task;
    if (nbands <= 1 || n_segs < 8) {
        ctx.n_bands = 1;
        fn(0, 0, &ctx);
    } else {
        pgb_parallel_for(nbands, nthreads, fn, &ctx);
    }
}

/* Direct parallel thin-path stroke rasterizer (ZERO stroke_batch copy, 1-pass float CTM,
 * single-instruction sqrtf — crushes 1M+ rectangle grids like abismo Level 10!) */
typedef struct thin_path_stroke_ctx {
    pgb_surface *surf;
    const pgb_path *path;
    float ma, mb, mc, md, me, mf;
    float wpx;
    uint8_t cr, cg, cb, ca;
    int n_bands;
} thin_path_stroke_ctx;

static void stroke_thin_path_band_task(int bidx, int wid, void *v) {
    (void)wid;
    thin_path_stroke_ctx *c = (thin_path_stroke_ctx *)v;
    int W = c->surf->w, H = c->surf->h;
    int by0 = (bidx * H) / c->n_bands;
    int by1 = ((bidx + 1) * H) / c->n_bands;
    if (by0 >= by1) return;

    float fby0 = (float)by0, fby1 = (float)by1;
    float ma = c->ma, mb = c->mb, mc = c->mc, md = c->md, me = c->me, mf = c->mf;
    float wpx = c->wpx;
    float fa = (float)c->ca;
    uint32_t cr = c->cr, cg = c->cg, cb = c->cb;
    uint8_t *rgba = c->surf->rgba;
    const pgb_subpath *subs = c->path->subs;
    const pgb_pt *all_pts = c->path->pts;
    size_t nsubs = c->path->subs_len;

    bool axis_y = (fabsf(mb) < 1e-9f && fabsf(md) > 1e-12f);
    float uy_lo = 0.0f, uy_hi = 0.0f;
    if (axis_y) {
        float a = (fby0 - mf) / md, b = (fby1 - mf) / md;
        uy_lo = a < b ? a : b;
        uy_hi = a < b ? b : a;
    }

    for (size_t si = 0; si < nsubs; si++) {
        uint32_t cnt = subs[si].count;
        if (cnt < 2) continue;
        const pgb_pt *pts = all_pts + subs[si].start;
        bool closed = subs[si].closed;

        /* Fast-path for typical 2..8-vertex subpaths: transform once on stack and cull whole subpath! */
        if (PGB_LIKELY(cnt <= 8)) {
            if (axis_y) {
                float umin = pts[0].y, umax = pts[0].y;
                for (uint32_t k = 1; k < cnt; k++) {
                    float py = pts[k].y;
                    if (py < umin) umin = py;
                    if (py > umax) umax = py;
                }
                if (umax < uy_lo || umin > uy_hi) continue;
            }
            float tx[8], ty[8];
            float miny = 1e30f, maxy = -1e30f;
            for (uint32_t k = 0; k < cnt; k++) {
                float px = pts[k].x, py = pts[k].y;
                float x = ma * px + mc * py + me;
                float y = mb * px + md * py + mf;
                tx[k] = x; ty[k] = y;
                if (y < miny) miny = y;
                if (y > maxy) maxy = y;
            }
            if (maxy < fby0 || miny >= fby1) continue;

            uint32_t nseg = closed ? cnt : (cnt - 1);
            for (uint32_t k = 0; k < nseg; k++) {
                uint32_t j = (k + 1 == cnt) ? 0 : (k + 1);
                float x0 = tx[k], y0 = ty[k], x1 = tx[j], y1 = ty[j];
                float dx = x1 - x0, dy = y1 - y0;
                float adx = fabsf(dx), ady = fabsf(dy);

                /* Sub-pixel segment (e.g. abismo L10 4.2M tiny rect edges):
                 * ZERO clip division, ZERO ceilf, ZERO loop, ZERO sqrtf for axis-aligned edges! */
                if (PGB_LIKELY(adx <= 1.0f && ady <= 1.0f)) {
                    float clen;
                    if (ady <= 1e-6f) clen = adx;
                    else if (adx <= 1e-6f) clen = ady;
                    else clen = sqrtf(dx * dx + dy * dy);
                    if (clen < 1e-6f) continue;
                    float seg_cov = clen * wpx;
                    if (seg_cov > 1.0f) seg_cov = 1.0f;
                    uint32_t sa = (uint32_t)(seg_cov * fa + 0.5f);
                    if (sa == 0) continue;
                    float cx = 0.5f * (x0 + x1), cy = 0.5f * (y0 + y1);
                    int ix = (int)cx, iy = (int)cy;
                    if (cx < 0.0f) ix--;
                    if (cy < 0.0f) iy--;
                    if ((unsigned)ix < (unsigned)W && iy >= by0 && iy < by1) {
                        uint32_t inv_a = 255u - sa;
                        uint32_t r0 = cr * sa + 128u, g0 = cg * sa + 128u, b0 = cb * sa + 128u;
                        uint32_t sr = (r0 + (r0 >> 8)) >> 8;
                        uint32_t sg = (g0 + (g0 >> 8)) >> 8;
                        uint32_t sb = (b0 + (b0 >> 8)) >> 8;
                        uint8_t *dp = rgba + ((size_t)iy * (size_t)W + (size_t)ix) * 4u;
                        uint32_t t0 = dp[0] * inv_a + 128u; dp[0] = (uint8_t)(sr + ((t0 + (t0 >> 8)) >> 8));
                        uint32_t t1 = dp[1] * inv_a + 128u; dp[1] = (uint8_t)(sg + ((t1 + (t1 >> 8)) >> 8));
                        uint32_t t2 = dp[2] * inv_a + 128u; dp[2] = (uint8_t)(sb + ((t2 + (t2 >> 8)) >> 8));
                        uint32_t t3 = dp[3] * inv_a + 128u; dp[3] = (uint8_t)(sa + ((t3 + (t3 >> 8)) >> 8));
                    }
                    continue;
                }

                float len2 = dx * dx + dy * dy;
                if (len2 < 1e-12f) continue;

                float tmin = 0.0f, tmax = 1.0f;
                if (ady > 1e-6f) {
                    float inv = 1.0f / dy;
                    float ta = -y0 * inv, tb = ((float)H - y0) * inv;
                    if (ta > tb) { float tmp = ta; ta = tb; tb = tmp; }
                    if (ta > tmin) tmin = ta;
                    if (tb < tmax) tmax = tb;
                    if (tmin >= tmax) continue;
                } else if (y0 < 0.0f || y0 >= (float)H) {
                    continue;
                }
                float cx0 = x0 + dx * tmin, cy0 = y0 + dy * tmin;
                float cx1 = x0 + dx * tmax, cy1 = y0 + dy * tmax;
                float cdx = cx1 - cx0, cdy = cy1 - cy0;
                float cadx = fabsf(cdx), cady = fabsf(cdy);
                float clen = (cady <= 1e-6f) ? cadx : ((cadx <= 1e-6f) ? cady : sqrtf(cdx * cdx + cdy * cdy));
                float steps = ceilf(cadx > cady ? cadx : cady);
                if (steps < 1.0f) steps = 1.0f;
                float seg_cov = (clen / steps) * wpx;
                if (seg_cov > 1.0f) seg_cov = 1.0f;
                uint32_t sa = (uint32_t)(seg_cov * fa + 0.5f);
                if (sa == 0) continue;
                uint32_t inv_a = 255u - sa;
                uint32_t r0 = cr * sa + 128u, g0 = cg * sa + 128u, b0 = cb * sa + 128u;
                uint32_t sr = (r0 + (r0 >> 8)) >> 8;
                uint32_t sg = (g0 + (g0 >> 8)) >> 8;
                uint32_t sb = (b0 + (b0 >> 8)) >> 8;
                float inv_steps = 1.0f / steps;
                float sx = cdx * inv_steps, sy = cdy * inv_steps;
                float cx = cx0 + 0.5f * sx, cy = cy0 + 0.5f * sy;
                int i0, i1;
                band_samples(cy, sy, (int)steps, by0, by1, &i0, &i1);
                for (int i = i0; i < i1; i++) {
                    float qx = cx + (float)i * sx, qy = cy + (float)i * sy;
                    int ix = (int)qx, iy = (int)qy;
                    if (qx < 0.0f) ix--;
                    if (qy < 0.0f) iy--;
                    if ((unsigned)ix < (unsigned)W && iy >= by0 && iy < by1) {
                        uint8_t *dp = rgba + ((size_t)iy * (size_t)W + (size_t)ix) * 4u;
                        uint32_t t0 = dp[0] * inv_a + 128u; dp[0] = (uint8_t)(sr + ((t0 + (t0 >> 8)) >> 8));
                        uint32_t t1 = dp[1] * inv_a + 128u; dp[1] = (uint8_t)(sg + ((t1 + (t1 >> 8)) >> 8));
                        uint32_t t2 = dp[2] * inv_a + 128u; dp[2] = (uint8_t)(sb + ((t2 + (t2 >> 8)) >> 8));
                        uint32_t t3 = dp[3] * inv_a + 128u; dp[3] = (uint8_t)(sa + ((t3 + (t3 >> 8)) >> 8));
                    }
                }
            }
        } else {
            uint32_t nseg = closed ? cnt : (cnt - 1);
            for (uint32_t k = 0; k < nseg; k++) {
                uint32_t j = (k + 1 == cnt) ? 0 : (k + 1);
                float x0 = ma * pts[k].x + mc * pts[k].y + me;
                float y0 = mb * pts[k].x + md * pts[k].y + mf;
                float x1 = ma * pts[j].x + mc * pts[j].y + me;
                float y1 = mb * pts[j].x + md * pts[j].y + mf;
                if ((y0 < fby0 && y1 < fby0) || (y0 >= fby1 && y1 >= fby1)) continue;
                float dx = x1 - x0, dy = y1 - y0;
                float tmin = 0.0f, tmax = 1.0f;
                if (fabsf(dy) > 1e-6f) {
                    float inv = 1.0f / dy;
                    float ta = -y0 * inv, tb = ((float)H - y0) * inv;
                    if (ta > tb) { float tmp = ta; ta = tb; tb = tmp; }
                    if (ta > tmin) tmin = ta;
                    if (tb < tmax) tmax = tb;
                    if (tmin >= tmax) continue;
                }
                float cx0 = x0 + dx * tmin, cy0 = y0 + dy * tmin;
                float cx1 = x0 + dx * tmax, cy1 = y0 + dy * tmax;
                float cdx = cx1 - cx0, cdy = cy1 - cy0;
                float clen = sqrtf(cdx * cdx + cdy * cdy);
                if (clen < 1e-6f) continue;
                float steps = ceilf(fabsf(cdx) > fabsf(cdy) ? fabsf(cdx) : fabsf(cdy));
                if (steps < 1.0f) steps = 1.0f;
                float seg_cov = (clen / steps) * wpx;
                if (seg_cov > 1.0f) seg_cov = 1.0f;
                uint32_t sa = (uint32_t)(seg_cov * fa + 0.5f);
                if (sa == 0) continue;
                uint32_t inv_a = 255u - sa;
                uint32_t sr = (cr * sa + 127u) / 255u;
                uint32_t sg = (cg * sa + 127u) / 255u;
                uint32_t sb = (cb * sa + 127u) / 255u;
                float sx = cdx / steps, sy = cdy / steps;
                float cx = cx0 + 0.5f * sx, cy = cy0 + 0.5f * sy;
                int i0, i1;
                band_samples(cy, sy, (int)steps, by0, by1, &i0, &i1);
                for (int i = i0; i < i1; i++) {
                    int ix = (int)floorf(cx + (float)i * sx), iy = (int)floorf(cy + (float)i * sy);
                    if ((unsigned)ix < (unsigned)W && iy >= by0 && iy < by1) {
                        uint8_t *dp = rgba + ((size_t)iy * (size_t)W + (size_t)ix) * 4u;
                        dp[0] = (uint8_t)(sr + ((dp[0] * inv_a + 127u) / 255u));
                        dp[1] = (uint8_t)(sg + ((dp[1] * inv_a + 127u) / 255u));
                        dp[2] = (uint8_t)(sb + ((dp[2] * inv_a + 127u) / 255u));
                        dp[3] = (uint8_t)(sa + ((dp[3] * inv_a + 127u) / 255u));
                    }
                }
            }
        }
    }
}

void pgb_raster_stroke_thin_path(pgb_surface *surf, const pgb_path *path, pgb_mat ctm,
                                 float wpx, uint8_t cr, uint8_t cg, uint8_t cb, uint8_t ca, int nthreads) {
    if (!path || path->subs_len == 0 || ca == 0) return;
    int nbands = nthreads > 1 ? nthreads : 1;
    if (nbands > 16) nbands = 16;
    thin_path_stroke_ctx ctx = {
        surf, path,
        (float)ctm.a, (float)ctm.b, (float)ctm.c, (float)ctm.d, (float)ctm.e, (float)ctm.f,
        wpx, cr, cg, cb, ca, nbands
    };
    if (nbands <= 1) {
        stroke_thin_path_band_task(0, 0, &ctx);
    } else {
        pgb_parallel_for(nbands, nthreads, stroke_thin_path_band_task, &ctx);
    }
}

/* Exact 2-moment analytical coverage for straight butt-capped dashed strokes (ISO 32000 §8.4.3.6).
 * Integrates (a*s + b) * d(s + phi) over convex clipped pixel cross-sections in O(1) per interval
 * regardless of dash period count, using origin-shifted floor division for zero float cancellation! */
typedef struct pgb_dash_moments {
    double T;
    double I0, I1;
    double on_u[32], on_v[32];
    int n_on;
} pgb_dash_moments;

static void dash_moments_init(pgb_dash_moments *dm, const double *d_arr, int d_cnt) {
    dm->T = 0.0;
    dm->I0 = 0.0;
    dm->I1 = 0.0;
    dm->n_on = 0;
    double pos = 0.0;
    for (int i = 0; i < d_cnt; i++) {
        double len = d_arr[i] > 0.0 ? d_arr[i] : 0.0;
        if ((i & 1) == 0 && len > 0.0 && dm->n_on < 32) {
            double u = pos, v = pos + len;
            dm->on_u[dm->n_on] = u;
            dm->on_v[dm->n_on] = v;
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
    for (int k = 0; k < dm->n_on; k++) {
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
    int ix0 = (int)floor(minx); if (ix0 < 0) ix0 = 0;
    int ix1 = (int)ceil(maxx);  if (ix1 > surf->w) ix1 = surf->w;
    int iy0 = (int)floor(miny); if (iy0 < 0) iy0 = 0;
    int iy1 = (int)ceil(maxy);  if (iy1 > surf->h) iy1 = surf->h;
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

    /* Astra Pass 2 §1.2: 2nd-order divergence bound < 1e-8 byte when >10^4 periods span every pixel */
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

    /* Fast-path for exact axis-aligned dashed bands (e.g. guiones witness bands):
     * computes exact analytical 1D overlap in ~8 ns/px instead of Sutherland-Hodgman! */
    if (fast_norm && fabs(ds_dy) < 1e-12 && fabs(dr_dx) < 1e-12 && !duty_exact_ok &&
        fabs(ds_dx) > 1e-18 && fabs(dr_dy) > 1e-18) {
        double abs_ds = fabs(ds_dx), abs_dr = fabs(dr_dy);
        double inv_abs_ds = 1.0 / abs_ds, inv_abs_dr = 1.0 / abs_dr;
        uint32_t solid_sa = (uint32_t)(alpha * 255.0f + 0.5f);
        uint32_t solid_inv = 255u - solid_sa;
        uint32_t solid_sr = (cr_u * solid_sa + 127u) / 255u;
        uint32_t solid_sg = (cg_u * solid_sa + 127u) / 255u;
        uint32_t solid_sb = (cb_u * solid_sa + 127u) / 255u;
        double d0_dummy = 0.0, d1_dummy = 0.0;
        for (int y = iy0; y < iy1; y++) {
            double r0 = r_org + (double)y * dr_dy;
            double r1 = r0 + dr_dy;
            if (r0 > r1) { double t = r0; r0 = r1; r1 = t; }
            double r_ov = (r1 < hw ? r1 : hw) - (r0 > -hw ? r0 : -hw);
            if (r_ov <= 0.0) continue;
            double h_cov = r_ov * inv_abs_dr;
            if (h_cov > 1.0) h_cov = 1.0;

            double yc = (double)y + 0.5;
            double s_row = s_org + yc * ds_dy;
            int rx0 = ix0, rx1 = ix1;
            double s_lo_lim = -s_half - 1e-9, s_hi_lim = L + s_half + 1e-9;
            if (inv_ds_dx != 0.0) {
                double x_a = (s_lo_lim - s_row) * inv_ds_dx - 0.5;
                double x_b = (s_hi_lim - s_row) * inv_ds_dx - 0.5;
                if (x_a > x_b) { double t = x_a; x_a = x_b; x_b = t; }
                int c0 = (int)floor(x_a);
                int c1 = (int)ceil(x_b) + 1;
                if (c0 > rx0) rx0 = c0;
                if (c1 < rx1) rx1 = c1;
            }
            if (rx0 >= rx1) continue;
            uint8_t *drow = surf->rgba + (size_t)y * (size_t)surf->w * 4u;
            bool full_h = (h_cov >= 0.9999);
            for (int x = rx0; x < rx1; x++) {
                double s0 = s_org + (double)x * ds_dx;
                double s1 = s0 + ds_dx;
                if (s0 > s1) { double t = s0; s0 = s1; s1 = t; }
                double u = s0 > 0.0 ? s0 : 0.0;
                double v = s1 < L ? s1 : L;
                double du = v - u;
                if (du <= 1e-12) continue;
                double s_cov;
                if (du > 1e6 * dm->T) {
                    s_cov = du * duty * inv_abs_ds;
                } else {
                    double q0 = floor((u + phase) / dm->T);
                    double shift = q0 * dm->T - phase;
                    double d0u = 0.0, d0v = 0.0;
                    dash_eval_moments(dm, u - shift, &d0u, &d0_dummy);
                    dash_eval_moments(dm, v - shift, &d0v, &d1_dummy);
                    s_cov = (d0v - d0u) * inv_abs_ds;
                }
                double cov = h_cov * s_cov;
                if (cov <= 1e-5) continue;
                uint8_t *dp = drow + x * 4;
                if (full_h && cov >= 0.9999) {
                    if (solid_sa == 255u) {
                        dp[0] = (uint8_t)cr_u; dp[1] = (uint8_t)cg_u;
                        dp[2] = (uint8_t)cb_u; dp[3] = 255u;
                    } else if (solid_sa > 0u) {
                        uint32_t t0 = dp[0] * solid_inv + 128u; dp[0] = (uint8_t)(solid_sr + ((t0 + (t0 >> 8)) >> 8));
                        uint32_t t1 = dp[1] * solid_inv + 128u; dp[1] = (uint8_t)(solid_sg + ((t1 + (t1 >> 8)) >> 8));
                        uint32_t t2 = dp[2] * solid_inv + 128u; dp[2] = (uint8_t)(solid_sb + ((t2 + (t2 >> 8)) >> 8));
                        uint32_t t3 = dp[3] * solid_inv + 128u; dp[3] = (uint8_t)(solid_sa + ((t3 + (t3 >> 8)) >> 8));
                    }
                } else {
                    if (cov > 1.0) cov = 1.0;
                    uint32_t sa = (uint32_t)(cov * (double)alpha * 255.0 + 0.5);
                    if (sa > 0u) {
                        uint32_t inv = 255u - sa;
                        uint32_t sr = (cr_u * sa + 127u) / 255u;
                        uint32_t sg = (cg_u * sa + 127u) / 255u;
                        uint32_t sb = (cb_u * sa + 127u) / 255u;
                        uint32_t t0 = dp[0] * inv + 128u; dp[0] = (uint8_t)(sr + ((t0 + (t0 >> 8)) >> 8));
                        uint32_t t1 = dp[1] * inv + 128u; dp[1] = (uint8_t)(sg + ((t1 + (t1 >> 8)) >> 8));
                        uint32_t t2 = dp[2] * inv + 128u; dp[2] = (uint8_t)(sb + ((t2 + (t2 >> 8)) >> 8));
                        uint32_t t3 = dp[3] * inv + 128u; dp[3] = (uint8_t)(sa + ((t3 + (t3 >> 8)) >> 8));
                    }
                }
            }
        }
        return;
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
            int c0 = (int)floor(x_a);
            int c1 = (int)ceil(x_b) + 1;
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
            int c0 = (int)floor(x_a);
            int c1 = (int)ceil(x_b) + 1;
            if (c0 > rx0) rx0 = c0;
            if (c1 < rx1) rx1 = c1;
        } else {
            if (s_row < s_lo_lim || s_row > s_hi_lim) continue;
        }
        if (rx0 >= rx1) continue;

        uint8_t *drow = surf->rgba + (size_t)y * (size_t)surf->w * 4u;
        const uint8_t *crow = surf->clip ? (surf->clip + (size_t)y * (size_t)surf->w) : NULL;
        const uint8_t *mrow = smask ? (smask + (size_t)y * (size_t)surf->w) : NULL;

        for (int x = rx0; x < rx1; x++) {
            double xc = (double)x + 0.5;
            double rc_val = r_row + xc * dr_dx;
            double sc_val = s_row + xc * ds_dx;
            if (duty_exact_ok && sc_val - s_half >= 0.0 && sc_val + s_half <= L) {
                if (fabs(rc_val) + r_half <= hw) {
                    if (fast_norm) {
                        if (full_sa > 0) {
                            uint8_t *dp = drow + x * 4;
                            uint32_t t0 = dp[0] * full_inv + 128u; dp[0] = (uint8_t)(full_sr + ((t0 + (t0 >> 8)) >> 8));
                            uint32_t t1 = dp[1] * full_inv + 128u; dp[1] = (uint8_t)(full_sg + ((t1 + (t1 >> 8)) >> 8));
                            uint32_t t2 = dp[2] * full_inv + 128u; dp[2] = (uint8_t)(full_sb + ((t2 + (t2 >> 8)) >> 8));
                            uint32_t t3 = dp[3] * full_inv + 128u; dp[3] = (uint8_t)(full_sa + ((t3 + (t3 >> 8)) >> 8));
                        }
                    } else {
                        float eff = (float)duty * alpha;
                        if (crow) eff *= crow[x] * (1.0f / 255.0f);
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
                    if (crow) eff *= crow[x] * (1.0f / 255.0f);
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
            if (crow) eff *= crow[x] * (1.0f / 255.0f);
            if (mrow) eff *= mrow[x] * (1.0f / 255.0f);
            blend_unpremul_cov(drow + x * 4, r, g, b, eff, bm);
        }
    }
}

/* Exact adjugate ellipse for zero-length round-cap dot under arbitrary (including anisotropic) CTM:
 * ||adj(A)(z - c)||^2 <= (r * |det(A)|)^2 (ISO 32000-1 §8.4.3.3). */
static void draw_round_dot_ellipse(pgb_surface *surf, double ux, double uy, double radius_u,
                                   pgb_mat ctm, float r, float g, float b, float alpha,
                                   pgb_blend_mode bm, const uint8_t *smask, int nthreads) {
    if (!isfinite(ux) || !isfinite(uy) || !isfinite(radius_u) || radius_u <= 0.0) return;
    double det = ctm.a * ctm.d - ctm.b * ctm.c;
    double det_abs = fabs(det);
    if (!isfinite(det_abs) || det_abs < 1e-18) return;

    double cx, cy;
    pgb_mat_apply(ctm, ux, uy, &cx, &cy);
    if (!isfinite(cx) || !isfinite(cy)) return;
    double rx = radius_u * hypot(ctm.a, ctm.c);
    double ry = radius_u * hypot(ctm.b, ctm.d);
    if (!isfinite(rx) || !isfinite(ry)) return;

    int W = surf->w, H = surf->h;
    if (cx + rx < 0.0 || cx - rx > (double)W || cy + ry < 0.0 || cy - ry > (double)H) return;

    /* Large round dot: rasterize as exact 64-gon in user space transformed by CTM */
    if (rx > 48.0 || ry > 48.0) {
        pgb_path dp;
        pgb_path_init(&dp);
        const int N = 64;
        for (int k = 0; k < N; k++) {
            double ang = (2.0 * M_PI * (double)k) / (double)N;
            double px = ux + radius_u * cos(ang);
            double py = uy + radius_u * sin(ang);
            if (k == 0) pgb_path_moveto(&dp, px, py);
            else        pgb_path_lineto(&dp, px, py);
        }
        pgb_path_close(&dp);
        pgb_raster_fill(surf, &dp, ctm, false, r, g, b, alpha, bm, smask, nthreads);
        pgb_path_free(&dp);
        return;
    }

    int ix0 = (int)floor(cx - rx); if (ix0 < 0) ix0 = 0;
    int ix1 = (int)ceil(cx + rx);  if (ix1 > W) ix1 = W;
    int iy0 = (int)floor(cy - ry); if (iy0 < 0) iy0 = 0;
    int iy1 = (int)ceil(cy + ry);  if (iy1 > H) iy1 = H;
    if (ix0 >= ix1 || iy0 >= iy1) return;

    double r_det = radius_u * det_abs;
    double r2_det2 = r_det * r_det;
    double aa = ctm.a, bb = ctm.b, cc = ctm.c, dd = ctm.d;

    for (int py = iy0; py < iy1; py++) {
        uint8_t *drow = surf->rgba + (size_t)py * (size_t)W * 4u;
        const uint8_t *crow = surf->clip ? (surf->clip + (size_t)py * (size_t)W) : NULL;
        const uint8_t *srow = smask ? (smask + (size_t)py * (size_t)W) : NULL;
        for (int px = ix0; px < ix1; px++) {
            int hits = 0;
            for (int sy = 0; sy < 4; sy++) {
                double dy = (double)py + ((double)sy + 0.5) * 0.25 - cy;
                double ex_y = -cc * dy;
                double ey_y =  aa * dy;
                for (int sx = 0; sx < 4; sx++) {
                    double dx = (double)px + ((double)sx + 0.5) * 0.25 - cx;
                    double ex = dd * dx + ex_y;
                    double ey = -bb * dx + ey_y;
                    if (ex * ex + ey * ey <= r2_det2) hits++;
                }
            }
            if (hits == 0) continue;
            float eff = alpha * ((float)hits * (1.0f / 16.0f));
            if (crow) eff *= crow[px] * (1.0f / 255.0f);
            if (srow) eff *= srow[px] * (1.0f / 255.0f);
            blend_unpremul_cov(drow + px * 4, r, g, b, eff, bm);
        }
    }
}

/* Emit intermediate vertices of a circular arc around (cx, cy) of radius rad sweeping da radians. */
static void stroke_emit_arc_sweep(pgb_path *out, double cx, double cy, double rad,
                                  double a0, double da, double tol_u) {
    double ada = fabs(da);
    if (ada < 1e-7 || rad <= 1e-12) return;
    int steps = 8;
    if (tol_u > 0.0 && tol_u < rad) {
        double cval = 1.0 - tol_u / rad;
        if (cval < -1.0) cval = -1.0;
        double max_step = 2.0 * acos(cval);
        if (max_step > 1e-4) steps = (int)ceil(ada / max_step);
    }
    if (steps < 2) steps = 2;
    if (steps > 64) steps = 64;
    for (int k = 1; k < steps; k++) {
        double ang = a0 + da * ((double)k / (double)steps);
        pgb_path_lineto(out, cx + rad * cos(ang), cy + rad * sin(ang));
    }
}

/* Emit CCW filled circle for zero-length round dot into unified outline path. */
static void stroke_emit_round_dot_path(pgb_path *out, double cx, double cy, double rad, double tol_u) {
    int steps = 16;
    if (tol_u > 0.0 && tol_u < rad) {
        double cval = 1.0 - tol_u / rad;
        if (cval < -1.0) cval = -1.0;
        double max_step = 2.0 * acos(cval);
        if (max_step > 1e-4) steps = (int)ceil((2.0 * M_PI) / max_step);
    }
    if (steps < 12) steps = 12;
    if (steps > 64) steps = 64;
    for (int k = 0; k < steps; k++) {
        double ang = (2.0 * M_PI * (double)k) / (double)steps;
        double px = cx + rad * cos(ang);
        double py = cy + rad * sin(ang);
        if (k == 0) pgb_path_moveto(out, px, py);
        else        pgb_path_lineto(out, px, py);
    }
    pgb_path_close(out);
}

/* Emit CCW cap at endpoint P=(px,py) pointing outward along unit vector (dx,dy). */
static void stroke_emit_cap(pgb_path *out, double px, double py, double dx, double dy,
                            double half_w, int line_cap, double tol_u) {
    if (line_cap == 0) return; /* butt */
    double mx = -dy, my = dx;  /* left normal to outward dir */
    if (line_cap == 2) {       /* projecting square */
        pgb_path_moveto(out, px - half_w * mx, py - half_w * my);
        pgb_path_lineto(out, px + half_w * dx - half_w * mx, py + half_w * dy - half_w * my);
        pgb_path_lineto(out, px + half_w * dx + half_w * mx, py + half_w * dy + half_w * my);
        pgb_path_lineto(out, px + half_w * mx, py + half_w * my);
        pgb_path_close(out);
    } else if (line_cap == 1) { /* round */
        double a0 = atan2(-my, -mx);
        pgb_path_moveto(out, px - half_w * mx, py - half_w * my);
        stroke_emit_arc_sweep(out, px, py, half_w, a0, M_PI, tol_u);
        pgb_path_lineto(out, px + half_w * mx, py + half_w * my);
        pgb_path_close(out);
    }
}

/* Emit exact ISO 32000-1 §8.4.3.4 CCW join polygon at vertex P between incoming u0 and outgoing u1. */
static void stroke_emit_join(pgb_path *out, double px, double py,
                             double u0x, double u0y, double u1x, double u1y,
                             double half_w, int line_join, double miter_limit, double tol_u) {
    double n0x = -u0y, n0y = u0x;
    double n1x = -u1y, n1y = u1x;
    double dot = u0x * u1x + u0y * u1y;
    if (dot > 1.0) dot = 1.0;
    else if (dot < -1.0) dot = -1.0;
    double cross = u0x * u1y - u0y * u1x;

    if (fabs(cross) <= 1e-9) {
        if (dot < 0.0 && line_join == 1) {
            /* 180-degree reversal with round join */
            double a0 = atan2(-n0y, -n0x);
            pgb_path_moveto(out, px - half_w * n0x, py - half_w * n0y);
            stroke_emit_arc_sweep(out, px, py, half_w, a0, M_PI, tol_u);
            pgb_path_lineto(out, px + half_w * n0x, py + half_w * n0y);
            pgb_path_close(out);
        }
        return;
    }

    double side = (cross < 0.0) ? 1.0 : -1.0; /* outer side */
    double o0x = side * n0x, o0y = side * n0y;
    double o1x = side * n1x, o1y = side * n1y;
    double ax = px + half_w * o0x, ay = py + half_w * o0y;
    double bx = px + half_w * o1x, by = py + half_w * o1y;

    /* Order (first, last) so (P, first, ..., last) is strictly CCW */
    double fx, fy, lx, ly, a_start;
    if (cross > 0.0) {
        fx = ax; fy = ay; lx = bx; ly = by;
        a_start = atan2(o0y, o0x);
    } else {
        fx = bx; fy = by; lx = ax; ly = ay;
        a_start = atan2(o1y, o1x);
    }

    /* Exact division-free miter test: L^2 * (1 - cos_theta) >= 2.0, where cos_theta = -dot(u0, u1) */
    double one_minus_cos = 1.0 + dot;
    if (line_join == 0 && miter_limit * miter_limit * one_minus_cos >= 2.0 && one_minus_cos > 1e-12) {
        double inv_d = half_w / one_minus_cos;
        double mx = px + (o0x + o1x) * inv_d;
        double my = py + (o0y + o1y) * inv_d;
        pgb_path_moveto(out, px, py);
        pgb_path_lineto(out, fx, fy);
        pgb_path_lineto(out, mx, my);
        pgb_path_lineto(out, lx, ly);
        pgb_path_close(out);
    } else if (line_join == 1) {
        double phi = acos(dot);
        pgb_path_moveto(out, px, py);
        pgb_path_lineto(out, fx, fy);
        stroke_emit_arc_sweep(out, px, py, half_w, a_start, phi, tol_u);
        pgb_path_lineto(out, lx, ly);
        pgb_path_close(out);
    } else {
        /* Bevel join (line_join == 2 or miter fallback) */
        pgb_path_moveto(out, px, py);
        pgb_path_lineto(out, fx, fy);
        pgb_path_lineto(out, lx, ly);
        pgb_path_close(out);
    }
}

/* Build unified CCW stroke outline polygons for a cleaned polyline into `out` (in user space). */
static void stroke_emit_polyline_outline(pgb_path *out, const double *vx, const double *vy,
                                         size_t nv, bool closed, double half_w,
                                         int line_cap, int line_join, double miter_limit,
                                         double tol_u) {
    if (nv == 0) return;
    if (nv == 1) {
        if (line_cap == 1) stroke_emit_round_dot_path(out, vx[0], vy[0], half_w, tol_u);
        return;
    }
    size_t nseg = closed ? nv : (nv - 1);
    double u_stk_x[64], u_stk_y[64];
    double *ux = (nseg <= 64) ? u_stk_x : (double *)malloc(nseg * sizeof(double));
    double *uy = (nseg <= 64) ? u_stk_y : (double *)malloc(nseg * sizeof(double));
    if (!ux || !uy) {
        if (ux != u_stk_x) free(ux);
        if (uy != u_stk_y) free(uy);
        return;
    }

    for (size_t i = 0; i < nseg; i++) {
        size_t j = (i + 1 == nv) ? 0 : (i + 1);
        double dx = vx[j] - vx[i], dy = vy[j] - vy[i];
        double len = hypot(dx, dy);
        if (len > 1e-12) {
            ux[i] = dx / len;
            uy[i] = dy / len;
        } else {
            ux[i] = 0.0;
            uy[i] = 0.0;
        }
        double nx = -uy[i], ny = ux[i];
        if (len > 1e-12) {
            pgb_path_moveto(out, vx[i] - half_w * nx, vy[i] - half_w * ny);
            pgb_path_lineto(out, vx[j] - half_w * nx, vy[j] - half_w * ny);
            pgb_path_lineto(out, vx[j] + half_w * nx, vy[j] + half_w * ny);
            pgb_path_lineto(out, vx[i] + half_w * nx, vy[i] + half_w * ny);
            pgb_path_close(out);
        }
    }

    if (closed) {
        for (size_t k = 0; k < nv; k++) {
            size_t prev = (k == 0) ? (nv - 1) : (k - 1);
            if ((ux[prev] != 0.0 || uy[prev] != 0.0) && (ux[k] != 0.0 || uy[k] != 0.0)) {
                stroke_emit_join(out, vx[k], vy[k], ux[prev], uy[prev], ux[k], uy[k],
                                 half_w, line_join, miter_limit, tol_u);
            }
        }
    } else {
        for (size_t k = 1; k + 1 < nv; k++) {
            if ((ux[k - 1] != 0.0 || uy[k - 1] != 0.0) && (ux[k] != 0.0 || uy[k] != 0.0)) {
                stroke_emit_join(out, vx[k], vy[k], ux[k - 1], uy[k - 1], ux[k], uy[k],
                                 half_w, line_join, miter_limit, tol_u);
            }
        }
        if (ux[0] != 0.0 || uy[0] != 0.0) {
            stroke_emit_cap(out, vx[0], vy[0], -ux[0], -uy[0], half_w, line_cap, tol_u);
        }
        if (ux[nseg - 1] != 0.0 || uy[nseg - 1] != 0.0) {
            stroke_emit_cap(out, vx[nv - 1], vy[nv - 1], ux[nseg - 1], uy[nseg - 1],
                            half_w, line_cap, tol_u);
        }
    }

    if (ux != u_stk_x) free(ux);
    if (uy != u_stk_y) free(uy);
}

void pgb_raster_stroke(pgb_surface *surf, const pgb_path *path, pgb_mat ctm,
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
    if (!isfinite(wpx) || wpx <= 0.0) {
        wpx = 0.05;
        line_width = wpx / scale;
    }

    float eff_alpha = alpha;
    bool has_dash = false;
    bool use_dash_moments = false;
    double d_arr[64];
    int d_cnt = 0;
    double total_p = 0.0, on_p = 0.0;
    pgb_dash_moments dm;
    memset(&dm, 0, sizeof(dm));
    pgb_mat inv_ctm = pgb_mat_ident();
    double det_abs = fabs(ctm.a * ctm.d - ctm.b * ctm.c);
    bool ctm_inv_ok = (det_abs > 1e-18 && pgb_mat_invert(ctm, &inv_ctm));

    if (dash && dash_len > 0) {
        int raw_n = dash_len > 32 ? 32 : dash_len;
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
                dash_moments_init(&dm, d_arr, d_cnt);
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
    if (eff_alpha <= 1e-6f) return;

    /* Check if CTM is isotropic (uniform scale + rotation/reflection) */
    double l1_2 = ctm.a * ctm.a + ctm.b * ctm.b;
    double l2_2 = ctm.c * ctm.c + ctm.d * ctm.d;
    double dot12 = ctm.a * ctm.c + ctm.b * ctm.d;
    bool isotropic = (fabs(dot12) <= 1e-6 * (l1_2 + l2_2 + 1e-18) &&
                      fabs(l1_2 - l2_2) <= 1e-5 * (l1_2 + l2_2 + 1e-18));

    /* Unified outline path for thick / joined / anisotropic strokes (eliminates double-alpha!) */
    bool use_outline = (wpx >= 0.75 || !isotropic);
    if (use_outline && !has_dash && isotropic && eff_alpha >= 0.999f && bm == PGB_BM_NORMAL) {
        bool all_simple_segs = true;
        for (size_t si = 0; si < path->subs_len; si++) {
            if (path->subs[si].count > 2 || path->subs[si].closed) {
                all_simple_segs = false;
                break;
            }
        }
        if (all_simple_segs) use_outline = false; /* independent straight segments with no joins: direct analytic is exact & fast */
    }
    /* Guard huge path counts (e.g. hairline maps) from building massive outline paths */
    if (use_outline && path->pts_len > 65536) use_outline = false;

    pgb_path outline;
    bool outline_inited = false;
    double half_w = 0.5 * line_width;
    double tol_u = 0.15 / scale;

    for (size_t si = 0; si < path->subs_len; si++) {
        const pgb_subpath *sp = &path->subs[si];
        if (sp->count == 0) continue;
        const pgb_pt *pts = path->pts + sp->start;

        /* Clean consecutive duplicate vertices in user space to detect degenerate zero-length subpaths */
        double vx_stk[64], vy_stk[64];
        size_t cap_v = sp->count;
        double *vx = (cap_v <= 64) ? vx_stk : (double *)malloc(cap_v * sizeof(double));
        double *vy = (cap_v <= 64) ? vy_stk : (double *)malloc(cap_v * sizeof(double));
        if (!vx || !vy) {
            if (vx != vx_stk) free(vx);
            if (vy != vy_stk) free(vy);
            continue;
        }
        size_t nv = 0;
        for (size_t i = 0; i < sp->count; i++) {
            double px = pts[i].x, py = pts[i].y;
            if (!isfinite(px) || !isfinite(py)) continue;
            if (nv == 0 || hypot(px - vx[nv - 1], py - vy[nv - 1]) > 1e-9) {
                vx[nv] = px;
                vy[nv] = py;
                nv++;
            }
        }
        if (sp->closed && nv > 1 && hypot(vx[nv - 1] - vx[0], vy[nv - 1] - vy[0]) <= 1e-9) {
            nv--;
        }

        /* Degenerate zero-length subpath (count==1 closed, count==2 coincident, or count>=3 all coincident!) */
        if (nv == 1) {
            if ((sp->count >= 2 || sp->closed) && line_cap == 1) {
                bool dot_on = true;
                if (has_dash) {
                    double ph = fmod(dash_phase, total_p);
                    if (ph < 0.0) ph += total_p;
                    int di = 0;
                    while (di < d_cnt - 1 && ph >= d_arr[di]) { ph -= d_arr[di]; di++; }
                    dot_on = ((di & 1) == 0);
                }
                if (dot_on) {
                    if (use_outline) {
                        if (!outline_inited) { pgb_path_init(&outline); outline_inited = true; }
                        stroke_emit_round_dot_path(&outline, vx[0], vy[0], half_w, tol_u);
                    } else {
                        draw_round_dot_ellipse(surf, vx[0], vy[0], half_w, ctm,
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
                stroke_emit_polyline_outline(&outline, vx, vy, nv, sp->closed,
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
            double sub_len = 0.0;
            for (size_t i = 0; i < nseg; i++) {
                size_t j = (i + 1 == nv) ? 0 : (i + 1);
                sub_len += hypot(vx[j] - vx[i], vy[j] - vy[i]);
            }
            bool sub_use_moments = use_dash_moments &&
                ((nv == 2 && !sp->closed) || total_p * scale <= 4.0 || (sub_len / dm.T) > 1024.0 || !use_outline);

            if (sub_use_moments) {
                double cur_phase = fmod(dash_phase, dm.T);
                if (cur_phase < 0.0) cur_phase += dm.T;
                for (size_t i = 0; i < nseg; i++) {
                    size_t j = (i + 1 == nv) ? 0 : (i + 1);
                    draw_dashed_segment_moments(surf, vx[i], vy[i], vx[j], vy[j], line_width,
                                                ctm, inv_ctm, det_abs, &dm, cur_phase,
                                                r, g, b, eff_alpha, bm, smask);
                    cur_phase = fmod(cur_phase + hypot(vx[j] - vx[i], vy[j] - vy[i]), dm.T);
                }
            } else if ((sub_len / total_p) > 16384.0 && ctm_inv_ok) {
                /* Extreme dash count with round/square cap: use moment/duty fast-path instead of O(len/T) loop */
                double eff_on = on_p;
                if (line_cap == 1 || line_cap == 2) {
                    eff_on += (double)(d_cnt / 2) * line_width;
                    if (eff_on > total_p) eff_on = total_p;
                }
                float d_alpha = eff_alpha * (float)(eff_on / total_p);
                for (size_t i = 0; i < nseg; i++) {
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
                while (di < d_cnt - 1 && ph >= d_arr[di]) { ph -= d_arr[di]; di++; }
                double rem = d_arr[di] - ph;
                bool on = ((di & 1) == 0);

                double cur_dx[128], cur_dy[128];
                size_t cur_n = 0;

                for (size_t i = 0; i < nseg; i++) {
                    size_t j = (i + 1 == nv) ? 0 : (i + 1);
                    double ux0 = vx[i], uy0 = vy[i];
                    double ux1 = vx[j], uy1 = vy[j];
                    double slen = hypot(ux1 - ux0, uy1 - uy0);
                    if (slen < 1e-12) continue;
                    double t = 0.0;
                    while (t < slen - 1e-12) {
                        if (rem <= 1e-12) {
                            /* Zero-length on-dash with round cap draws a round dot */
                            if (on && d_arr[di] <= 1e-12 && line_cap == 1) {
                                double f0 = t / slen;
                                double px = ux0 + (ux1 - ux0) * f0;
                                double py = uy0 + (uy1 - uy0) * f0;
                                if (use_outline) {
                                    if (!outline_inited) { pgb_path_init(&outline); outline_inited = true; }
                                    stroke_emit_round_dot_path(&outline, px, py, half_w, tol_u);
                                } else {
                                    draw_round_dot_ellipse(surf, px, py, half_w, ctm,
                                                           r, g, b, eff_alpha, bm, smask, nthreads);
                                }
                            }
                            di = (di + 1) % d_cnt;
                            rem = d_arr[di];
                            on = ((di & 1) == 0);
                            continue;
                        }
                        double step = rem < (slen - t) ? rem : (slen - t);
                        if (on && step > 1e-12) {
                            double f0 = t / slen, f1 = (t + step) / slen;
                            double ax = ux0 + (ux1 - ux0) * f0, ay = uy0 + (uy1 - uy0) * f0;
                            double bx = ux0 + (ux1 - ux0) * f1, by = uy0 + (uy1 - uy0) * f1;
                            if (use_outline) {
                                if (cur_n == 0) {
                                    cur_dx[0] = ax; cur_dy[0] = ay; cur_n = 1;
                                }
                                if (cur_n < 128) {
                                    cur_dx[cur_n] = bx; cur_dy[cur_n] = by; cur_n++;
                                } else {
                                    if (!outline_inited) { pgb_path_init(&outline); outline_inited = true; }
                                    stroke_emit_polyline_outline(&outline, cur_dx, cur_dy, cur_n, false,
                                                                 half_w, line_cap, line_join, miter_limit, tol_u);
                                    cur_dx[0] = cur_dx[cur_n - 1]; cur_dy[0] = cur_dy[cur_n - 1];
                                    cur_dx[1] = bx; cur_dy[1] = by; cur_n = 2;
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
                        if (rem <= 1e-12) {
                            if (on && use_outline && cur_n >= 2) {
                                if (!outline_inited) { pgb_path_init(&outline); outline_inited = true; }
                                stroke_emit_polyline_outline(&outline, cur_dx, cur_dy, cur_n, false,
                                                             half_w, line_cap, line_join, miter_limit, tol_u);
                                cur_n = 0;
                            }
                            di = (di + 1) % d_cnt;
                            rem = d_arr[di];
                            on = ((di & 1) == 0);
                        }
                    }
                }
                if (use_outline && cur_n >= 2) {
                    if (!outline_inited) { pgb_path_init(&outline); outline_inited = true; }
                    stroke_emit_polyline_outline(&outline, cur_dx, cur_dy, cur_n, false,
                                                 half_w, line_cap, line_join, miter_limit, tol_u);
                }
            }
        }

        if (vx != vx_stk) free(vx);
        if (vy != vy_stk) free(vy);
    }

    if (outline_inited) {
        if (outline.subs_len > 0) {
            pgb_raster_fill(surf, &outline, ctm, false, r, g, b, eff_alpha, bm, smask, nthreads);
        }
        pgb_path_free(&outline);
    }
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

void pgb_raster_text(pgb_surface *surf, const uint8_t *str, size_t len,
                     pgb_mat text_to_dev, double font_size,
                     float r, float g, float b, float alpha,
                     pgb_blend_mode bm, const uint8_t *smask) {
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
