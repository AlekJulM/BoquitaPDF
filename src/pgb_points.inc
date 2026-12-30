/* ============================================================================
 * Trees of layers, blended at points
 *
 * Blend modes and masks are not linear: blending the means of what two layers have within a pixel is not the mean of
 * their blend, and at each level of groups within groups the error is taken for good. Here a group that only lays
 * other groups is a function of the point, the value of its layers there blended in order, and the only mean is that
 * of the points of each pixel, at the very end. A row of points goes through all the levels at once, in planes of 15
 * bits that stay in the first cache; groups used many times keep their points, never averaged.
 * ============================================================================ */
enum { PT_RUN = 512, PT_PAD = 16, PT_ONE = 32767 };

typedef struct pt_run { _Alignas(32) int16_t c[4][PT_RUN + PT_PAD]; } pt_run;

#if PGB_ARM64
typedef int16x8_t ptv;
enum { PTN = 8, PFN = 4 };
typedef float32x4_t ptf;
#define PF_ALL(v) vdupq_n_f32(v)
#define PF_LD(p) vcvtq_f32_s32(vmovl_s16(vld1_s16(p)))
#define PF_ST(p, v) vst1_s16((p), vqmovn_s32(vcvtq_s32_f32(v)))
#define PF_ADD(a, b) vaddq_f32((a), (b))
#define PF_SUB(a, b) vsubq_f32((a), (b))
#define PF_MUL(a, b) vmulq_f32((a), (b))
#define PF_DIV(a, b) vdivq_f32((a), (b))
#define PF_LOW(a, b) vminq_f32((a), (b))
#define PF_TOP(a, b) vmaxq_f32((a), (b))
#define PF_LT(a, b) vreinterpretq_f32_u32(vcltq_f32((a), (b)))
#define PF_SEL(m, a, b) vbslq_f32(vreinterpretq_u32_f32(m), (a), (b))
#define PT_LD(p) vld1q_s16(p)
#define PT_ST(p, v) vst1q_s16((p), (v))
#define PT_MUL(a, b) vqrdmulhq_s16((a), (b))
#define PT_ADD(a, b) vqaddq_s16((a), (b))
#define PT_SUB(a, b) vsubq_s16((a), (b))
#define PT_LOW(a, b) vminq_s16((a), (b))
#define PT_TOP(a, b) vmaxq_s16((a), (b))
#define PT_LE(a, b) vreinterpretq_s16_u16(vcleq_s16((a), (b)))
#define PT_SEL(m, a, b) vbslq_s16(vreinterpretq_u16_s16(m), (a), (b))
#elif defined(__AVX2__)
typedef __m256i ptv;
enum { PTN = 16, PFN = 8 };
typedef __m256 ptf;
#define PF_ALL(v) _mm256_set1_ps(v)
#define PF_LD(p) _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)(const void *)(p))))
static inline void pf_st(int16_t *p, __m256 v) {
    const __m256i i = _mm256_cvttps_epi32(v);
    _mm_storeu_si128((__m128i *)(void *)p, _mm_packs_epi32(_mm256_castsi256_si128(i), _mm256_extracti128_si256(i, 1)));
}
#define PF_ST(p, v) pf_st((p), (v))
#define PF_ADD(a, b) _mm256_add_ps((a), (b))
#define PF_SUB(a, b) _mm256_sub_ps((a), (b))
#define PF_MUL(a, b) _mm256_mul_ps((a), (b))
#define PF_DIV(a, b) _mm256_div_ps((a), (b))
#define PF_LOW(a, b) _mm256_min_ps((a), (b))
#define PF_TOP(a, b) _mm256_max_ps((a), (b))
#define PF_LT(a, b) _mm256_cmp_ps((a), (b), _CMP_LT_OQ)
#define PF_SEL(m, a, b) _mm256_blendv_ps((b), (a), (m))
#define PT_LD(p) _mm256_loadu_si256((const __m256i *)(const void *)(p))
#define PT_ST(p, v) _mm256_storeu_si256((__m256i *)(void *)(p), (v))
#define PT_MUL(a, b) _mm256_mulhrs_epi16((a), (b))
#define PT_ADD(a, b) _mm256_adds_epi16((a), (b))
#define PT_SUB(a, b) _mm256_sub_epi16((a), (b))
#define PT_LOW(a, b) _mm256_min_epi16((a), (b))
#define PT_TOP(a, b) _mm256_max_epi16((a), (b))
#define PT_LE(a, b) _mm256_cmpeq_epi16(_mm256_min_epi16((a), (b)), (a))
#define PT_SEL(m, a, b) _mm256_blendv_epi8((b), (a), (m))
#else
static inline int16_t pt_sat(int v) { return (int16_t)(v > PT_ONE ? PT_ONE : v); }
typedef int16_t ptv;
enum { PTN = 1, PFN = 1 };
typedef float ptf;
#define PF_ALL(v) (v)
#define PF_LD(p) ((float)*(p))
#define PF_ST(p, v) (*(p) = (int16_t)pt_sat((int)(v)))
#define PF_ADD(a, b) ((a) + (b))
#define PF_SUB(a, b) ((a) - (b))
#define PF_MUL(a, b) ((a) * (b))
#define PF_DIV(a, b) ((a) / (b))
#define PF_LOW(a, b) PGB_MIN((a), (b))
#define PF_TOP(a, b) PGB_MAX((a), (b))
#define PF_LT(a, b) ((a) < (b))
#define PF_SEL(m, a, b) ((m) ? (a) : (b))
#define PT_LD(p) (*(p))
#define PT_ST(p, v) (*(p) = (v))
#define PT_MUL(a, b) ((int16_t)(((int32_t)(a) * (int32_t)(b) + 16384) >> 15))
#define PT_ADD(a, b) pt_sat((int)(a) + (int)(b))
#define PT_SUB(a, b) ((int16_t)((a) - (b)))
#define PT_LOW(a, b) PGB_MIN((a), (b))
#define PT_TOP(a, b) PGB_MAX((a), (b))
#define PT_LE(a, b) ((int16_t)((a) <= (b)))
#define PT_SEL(m, a, b) ((m) ? (a) : (b))
#endif

/* Lays n points of s on d. Written so that a point of s with nothing leaves d as it is, bit by bit: past the last one
 * there may be more of d, and s is empty there */
static PGB_ALWAYS_INLINE void pt_blend(int16_t *const d[4], const pt_run *s, int n, pgb_blend_mode bm) {
    for (int i = 0; i < n; i += PTN) {
        const ptv sa = PT_LD(s->c[3] + i), da = PT_LD(d[3] + i);
        for (int k = 0; k < 3; k++) {
            const ptv sc = PT_LD(s->c[k] + i), dc = PT_LD(d[k] + i);
            ptv r;
            if (bm == PGB_BM_NORMAL) {
                r = PT_ADD(PT_SUB(dc, PT_MUL(dc, sa)), sc);
            } else if (bm == PGB_BM_MULTIPLY) {
                r = PT_ADD(PT_ADD(PT_SUB(dc, PT_MUL(dc, sa)), PT_SUB(sc, PT_MUL(sc, da))), PT_MUL(sc, dc));
            } else if (bm == PGB_BM_SCREEN) {
                r = PT_ADD(PT_SUB(dc, PT_MUL(dc, sc)), sc);
            } else if (bm == PGB_BM_EXCLUSION) {
                const ptv p = PT_MUL(dc, sc);
                r = PT_ADD(PT_SUB(dc, p), PT_SUB(sc, p));
            } else {
                const ptv p = PT_MUL(sc, da), q = PT_MUL(dc, sa);
                if (bm == PGB_BM_DIFFERENCE) {
                    const ptv m = PT_LOW(p, q);
                    r = PT_ADD(PT_SUB(dc, m), PT_SUB(sc, m));
                } else {
                    const ptv out = PT_ADD(PT_SUB(dc, q), PT_SUB(sc, p));
                    if (bm == PGB_BM_DARKEN) {
                        r = PT_ADD(out, PT_LOW(p, q));
                    } else if (bm == PGB_BM_LIGHTEN) {
                        r = PT_ADD(out, PT_TOP(p, q));
                    } else { /* Overlay, and Hard Light, which is Overlay with the layers the other way round */
                        const ptv x = bm == PGB_BM_OVERLAY ? dc : sc, xa = bm == PGB_BM_OVERLAY ? da : sa;
                        const ptv both = PT_MUL(sa, da), low = PT_MUL(sc, dc);
                        const ptv high = PT_MUL(PT_SUB(da, dc), PT_SUB(sa, sc));
                        const ptv dark = PT_LE(x, PT_SUB(xa, x));
                        r = PT_ADD(out, PT_SEL(dark, PT_ADD(low, low), PT_SUB(PT_SUB(both, high), high)));
                    }
                }
            }
            PT_ST(d[k] + i, r);
        }
        PT_ST(d[3] + i, PT_ADD(PT_SUB(da, PT_MUL(da, sa)), sa));
    }
}

/* Color and Luminosity: what lies in both is a colour of one with the light of the other, moved towards that light
 * until it fits. All of it is in proportion, so it goes without dividing by the alphas */
static PGB_ALWAYS_INLINE void pt_blend_light(int16_t *const d[4], const pt_run *s, int n, bool luminosity) {
    const ptf in = PF_ALL(1.0f / PT_ONE), one = PF_ALL(1.0f), zero = PF_ALL(0.0f), half = PF_ALL(0.5f), least = PF_ALL(1e-3f);
    const ptf wr = PF_ALL(0.30f), wg = PF_ALL(0.59f), wb = PF_ALL(0.11f);
    for (int i = 0; i < n; i += PFN) {
        const ptf sa = PF_LD(s->c[3] + i), da = PF_LD(d[3] + i), ta = PF_MUL(sa, in), ua = PF_MUL(da, in);
        const ptf top = PF_MUL(sa, ua), hue = luminosity ? ta : ua, lit = luminosity ? ua : ta;
        ptf sc[3], dc[3], c[3];
        for (int k = 0; k < 3; k++) {
            sc[k] = PF_LD(s->c[k] + i);
            dc[k] = PF_LD(d[k] + i);
            c[k] = PF_MUL(luminosity ? dc[k] : sc[k], hue);
        }
        const ptf *const of = luminosity ? sc : dc;
        const ptf l = PF_MUL(PF_ADD(PF_ADD(PF_MUL(of[0], wr), PF_MUL(of[1], wg)), PF_MUL(of[2], wb)), lit);
        const ptf by = PF_SUB(l, PF_ADD(PF_ADD(PF_MUL(c[0], wr), PF_MUL(c[1], wg)), PF_MUL(c[2], wb)));
        for (int k = 0; k < 3; k++) c[k] = PF_ADD(c[k], by);
        const ptf lo = PF_LOW(c[0], PF_LOW(c[1], c[2])), hi = PF_TOP(c[0], PF_TOP(c[1], c[2]));
        /* least: both are 0 where the three are the same */
        const ptf up = PF_SEL(PF_LT(lo, zero), PF_DIV(l, PF_ADD(PF_SUB(l, lo), least)), one);
        const ptf down = PF_SEL(PF_LT(top, hi), PF_DIV(PF_SUB(top, l), PF_ADD(PF_SUB(hi, l), least)), one);
        const ptf f = PF_TOP(PF_LOW(up, down), zero), ks = PF_SUB(one, ua), kd = PF_SUB(one, ta);
        const ptf a = PF_ADD(PF_SUB(PF_ADD(da, sa), top), half);
        for (int k = 0; k < 3; k++) {
            const ptf out = PF_ADD(PF_MUL(dc[k], kd), PF_MUL(sc[k], ks));
            const ptf x = PF_ADD(PF_ADD(out, PF_ADD(l, PF_MUL(PF_SUB(c[k], l), f))), half);
            PF_ST(d[k] + i, PF_LOW(PF_TOP(x, zero), a));
        }
        PF_ST(d[3] + i, a);
    }
}

static void pt_blend_any(int16_t *const d[4], const pt_run *s, int n, pgb_blend_mode bm) {
    for (int i = 0; i < n; i++) {
        uint16_t v[4];
        for (int k = 0; k < 4; k++) v[k] = (uint16_t)(d[k][i] * 2 + (d[k][i] >> 14));
        blend_premul16_px(v, (uint32_t)(s->c[0][i] * 2 + (s->c[0][i] >> 14)), (uint32_t)(s->c[1][i] * 2 + (s->c[1][i] >> 14)),
                          (uint32_t)(s->c[2][i] * 2 + (s->c[2][i] >> 14)), (uint32_t)(s->c[3][i] * 2 + (s->c[3][i] >> 14)), bm);
        if (s->c[3][i]) for (int k = 0; k < 4; k++) d[k][i] = (int16_t)(v[k] >> 1);
    }
}

static void pt_lay(int16_t *const d[4], const pt_run *s, int n, pgb_blend_mode bm) {
    switch (bm) {
    case PGB_BM_NORMAL: pt_blend(d, s, n, PGB_BM_NORMAL); break;
    case PGB_BM_MULTIPLY: pt_blend(d, s, n, PGB_BM_MULTIPLY); break;
    case PGB_BM_SCREEN: pt_blend(d, s, n, PGB_BM_SCREEN); break;
    case PGB_BM_EXCLUSION: pt_blend(d, s, n, PGB_BM_EXCLUSION); break;
    case PGB_BM_DIFFERENCE: pt_blend(d, s, n, PGB_BM_DIFFERENCE); break;
    case PGB_BM_DARKEN: pt_blend(d, s, n, PGB_BM_DARKEN); break;
    case PGB_BM_LIGHTEN: pt_blend(d, s, n, PGB_BM_LIGHTEN); break;
    case PGB_BM_OVERLAY: pt_blend(d, s, n, PGB_BM_OVERLAY); break;
    case PGB_BM_HARD_LIGHT: pt_blend(d, s, n, PGB_BM_HARD_LIGHT); break;
    case PGB_BM_LUMINOSITY: pt_blend_light(d, s, n, true); break;
    case PGB_BM_COLOR: pt_blend_light(d, s, n, false); break;
    default: pt_blend_any(d, s, n, bm); break;
    }
}

/* Which of the n points from x, dx apart, are in [0, 1) */
static void pt_within(double x, double dx, int *from, int *to) {
    if (fabs(dx) < 1e-12) {
        if (!(x >= 0.0 && x < 1.0)) *to = *from;
        return;
    }
    const double a = (dx > 0.0 ? -x : 1.0 - x) / dx, b = (dx > 0.0 ? 1.0 - x : -x) / dx;
    if (!(b > *from && a < *to)) { *to = *from; return; }
    if (a > *from) *from = (int)ceil(a);
    if (b < *to) *to = (int)ceil(b);
    while (*from < *to && !(x + *from * dx >= 0.0 && x + *from * dx < 1.0)) ++*from;
    while (*from < *to && !(x + (*to - 1) * dx >= 0.0 && x + (*to - 1) * dx < 1.0)) --*to;
}

/* Where the points of a run fall on a grid of w x h over the unit square */
typedef struct pt_walk { uint64_t x, y, dx, dy; } pt_walk;
static inline pt_walk pt_walk_on(double x, double y, double dx, double dy, int n, int w, int h) {
    const double one = 4294967296.0, lx = x + (n - 1) * dx, ly = y + (n - 1) * dy;
    const double x0 = floor(pgb_clampd(x * w, 0.0, w - 1e-6) * one), x1 = floor(pgb_clampd(lx * w, 0.0, w - 1e-6) * one);
    const double y0 = floor(pgb_clampd(y * h, 0.0, h - 1e-6) * one), y1 = floor(pgb_clampd(ly * h, 0.0, h - 1e-6) * one);
    const int m = n > 1 ? n - 1 : 1;
    return (pt_walk){ (uint64_t)x0, (uint64_t)y0, (uint64_t)((int64_t)(x1 - x0) / m), (uint64_t)((int64_t)(y1 - y0) / m) };
}

/* Points kept to be read in any direction go by squares of 4 x 4, a line of the cache, within others of 32 x 32, a page:
 * by rows, each step of a walk that is not along them would be somewhere else */
static inline size_t pt_tiles(int w, int h) { return (size_t)((w + 31) >> 5) * (size_t)((h + 31) >> 5) * 1024u; }
static inline uint32_t pt_tiled_x(uint32_t x) { return (x & 3u) | (x & 28u) << 2 | (x >> 5) << 10; }
static inline uint32_t pt_tiled_y(uint32_t y, uint32_t across) { return (y & 3u) << 2 | (y & 28u) << 5 | (y >> 5) * across; }

static bool pt_take(const uint32_t *tex, int w, pt_walk q, int n, pt_run *out) {
    _Alignas(32) uint32_t t[PT_RUN + PT_PAD];
    const uint32_t across = (uint32_t)((w + 31) >> 5) << 10;
    uint32_t any = 0;
    if ((q.y >> 32) == ((q.y + q.dy * (uint64_t)(n - 1)) >> 32)) {
        const uint32_t *row = tex + pt_tiled_y((uint32_t)(q.y >> 32), across);
        for (int i = 0; i < n; i++) t[i] = pt_tiled_x((uint32_t)((q.x + (uint64_t)i * q.dx) >> 32));
        for (int i = 0; i < n; i++) any |= t[i] = row[t[i]];
    } else {
        for (int i = 0; i < n; i++)
            t[i] = pt_tiled_x((uint32_t)((q.x + (uint64_t)i * q.dx) >> 32)) + pt_tiled_y((uint32_t)((q.y + (uint64_t)i * q.dy) >> 32), across);
        for (int i = 0; i < n; i++) any |= t[i] = tex[t[i]];
    }
    if (!any) return false;
    for (int i = n; i < n + PT_PAD; i++) t[i] = 0;
    const uint8_t *b = (const uint8_t *)t;
    for (int i = 0; i < n; i += 16) {
#if PGB_ARM64
        const uint8x16x4_t v = vld4q_u8(b + (size_t)i * 4u);
        for (int k = 0; k < 4; k++) {
            const uint8x16_t half = vshrq_n_u8(v.val[k], 1);
            vst1q_s16(out->c[k] + i, vreinterpretq_s16_u16(vorrq_u16(vshll_n_u8(vget_low_u8(v.val[k]), 7), vmovl_u8(vget_low_u8(half)))));
            vst1q_s16(out->c[k] + i + 8, vreinterpretq_s16_u16(vorrq_u16(vshll_n_u8(vget_high_u8(v.val[k]), 7), vmovl_u8(vget_high_u8(half)))));
        }
#elif defined(__AVX2__)
        const __m256i lo = _mm256_loadu_si256((const __m256i *)(const void *)(b + (size_t)i * 4u));
        const __m256i hi = _mm256_loadu_si256((const __m256i *)(const void *)(b + (size_t)i * 4u + 32));
        const __m256i byte = _mm256_set1_epi32(255);
        for (int k = 0; k < 4; k++) {
            const __m128i by = _mm_cvtsi32_si128(8 * k);
            const __m256i v = _mm256_permute4x64_epi64(_mm256_packus_epi32(_mm256_and_si256(_mm256_srl_epi32(lo, by), byte),
                                                                           _mm256_and_si256(_mm256_srl_epi32(hi, by), byte)), 0xd8);
            _mm256_store_si256((__m256i *)(void *)(out->c[k] + i), _mm256_or_si256(_mm256_slli_epi16(v, 7), _mm256_srli_epi16(v, 1)));
        }
#else
        for (int k = 0; k < 4; k++) for (int j = 0; j < 16; j++) {
            const uint32_t v = b[(size_t)(i + j) * 4u + (size_t)k];
            out->c[k][i + j] = (int16_t)((v << 7) | (v >> 1));
        }
#endif
    }
    return true;
}

/* The same, between the four points around. What comes at an edge is a mean of its sides, so that where it falls
 * among the points of a pixel hardly matters; where there is an edge at most points it would be a mean of all */
static bool pt_take_between(const uint32_t *tex, int w, int h, double x, double y, double dx, double dy, int n, pt_run *out) {
    enum { BITS = 6, ONE = 1 << BITS };
    uint32_t x0[PT_RUN], x1[PT_RUN], y0[PT_RUN], y1[PT_RUN];
    int32_t fx[PT_RUN], fy[PT_RUN];
    const uint32_t across = (uint32_t)((w + 31) >> 5) << 10;
    const double one = 4294967296.0;
    int64_t u = (int64_t)((x * w - 0.5) * one), v = (int64_t)((y * h - 0.5) * one);
    const int64_t du = (int64_t)(dx * w * one), dv = (int64_t)(dy * h * one);
    const int32_t mx = (w - 1) * ONE - 1, my = (h - 1) * ONE - 1;
    for (int i = 0; i < n; i++) {
        const int32_t a = (int32_t)((u + i * du) >> (32 - BITS)), b = (int32_t)((v + i * dv) >> (32 - BITS));
        const int32_t p = PGB_MAX(PGB_MIN(a, mx), 0), q = PGB_MAX(PGB_MIN(b, my), 0);
        x0[i] = pt_tiled_x((uint32_t)(p >> BITS));
        x1[i] = pt_tiled_x((uint32_t)(p >> BITS) + 1);
        y0[i] = pt_tiled_y((uint32_t)(q >> BITS), across);
        y1[i] = pt_tiled_y((uint32_t)(q >> BITS) + 1, across);
        fx[i] = p & (ONE - 1);
        fy[i] = q & (ONE - 1);
    }
    uint32_t any = 0;
    int i = 0;
#if PGB_ARM64
    for (; i < n; i += 4) {
        uint16x4_t r[4];
        for (int j = 0; j < 4; j++) {
            const int k = i + j < n ? i + j : n - 1;
            const uint8x8_t a = vreinterpret_u8_u32(vld1_lane_u32(tex + y0[k] + x1[k], vld1_dup_u32(tex + y0[k] + x0[k]), 1));
            const uint8x8_t b = vreinterpret_u8_u32(vld1_lane_u32(tex + y1[k] + x1[k], vld1_dup_u32(tex + y1[k] + x0[k]), 1));
            const uint16x8_t m = vmlal_u8(vmull_u8(a, vdup_n_u8((uint8_t)(ONE - fy[k]))), b, vdup_n_u8((uint8_t)fy[k]));
            const uint32x4_t s = vmlal_n_u16(vmull_n_u16(vget_low_u16(m), (uint16_t)(ONE - fx[k])), vget_high_u16(m), (uint16_t)fx[k]);
            r[j] = vshrn_n_u32(vsraq_n_u32(s, s, 8), 5);
        }
        const uint16x4x2_t a = vtrn_u16(r[0], r[1]), b = vtrn_u16(r[2], r[3]);
        const uint32x2x2_t c = vtrn_u32(vreinterpret_u32_u16(a.val[0]), vreinterpret_u32_u16(b.val[0]));
        const uint32x2x2_t d = vtrn_u32(vreinterpret_u32_u16(a.val[1]), vreinterpret_u32_u16(b.val[1]));
        const uint16x4_t alpha = vreinterpret_u16_u32(d.val[1]);
        vst1_s16(out->c[0] + i, vreinterpret_s16_u32(c.val[0]));
        vst1_s16(out->c[1] + i, vreinterpret_s16_u32(d.val[0]));
        vst1_s16(out->c[2] + i, vreinterpret_s16_u32(c.val[1]));
        vst1_s16(out->c[3] + i, vreinterpret_s16_u16(alpha));
        any |= vmaxv_u16(alpha);
    }
#elif defined(__AVX2__)
    __m128i some = _mm_setzero_si128();
    for (; i < n; i += 4) {
        __m128i r[4];
        for (int j = 0; j < 4; j++) {
            const int k = i + j < n ? i + j : n - 1;
            const uint32_t *const a = tex + y0[k], *const b = tex + y1[k];
            const __m128i l = _mm_unpacklo_epi8(_mm_cvtsi32_si128((int)a[x0[k]]), _mm_cvtsi32_si128((int)b[x0[k]]));
            const __m128i t = _mm_unpacklo_epi8(_mm_cvtsi32_si128((int)a[x1[k]]), _mm_cvtsi32_si128((int)b[x1[k]]));
            const __m128i m = _mm_maddubs_epi16(_mm_unpacklo_epi64(l, t), _mm_set1_epi16((int16_t)((fy[k] << 8) | (ONE - fy[k]))));
            const __m128i s = _mm_madd_epi16(_mm_unpacklo_epi16(m, _mm_unpackhi_epi64(m, m)), _mm_set1_epi32((fx[k] << 16) | (ONE - fx[k])));
            r[j] = _mm_srli_epi32(_mm_add_epi32(s, _mm_srli_epi32(s, 8)), 5);
        }
        const __m128i lo = _mm_packs_epi32(r[0], r[1]), hi = _mm_packs_epi32(r[2], r[3]);
        const __m128i a = _mm_unpacklo_epi16(lo, _mm_unpackhi_epi64(lo, lo)), b = _mm_unpacklo_epi16(hi, _mm_unpackhi_epi64(hi, hi));
        const __m128i rg = _mm_unpacklo_epi32(a, b), ba = _mm_unpackhi_epi32(a, b);
        _mm_storel_epi64((__m128i *)(void *)(out->c[0] + i), rg);
        _mm_storel_epi64((__m128i *)(void *)(out->c[1] + i), _mm_unpackhi_epi64(rg, rg));
        _mm_storel_epi64((__m128i *)(void *)(out->c[2] + i), ba);
        _mm_storel_epi64((__m128i *)(void *)(out->c[3] + i), _mm_unpackhi_epi64(ba, ba));
        some = _mm_or_si128(some, ba);
    }
    any = !_mm_testz_si128(some, _mm_set_epi32(-1, -1, 0, 0));
#else
    for (; i < n; i++) {
        const uint8_t *a = (const uint8_t *)(tex + y0[i] + x0[i]), *b = (const uint8_t *)(tex + y1[i] + x0[i]);
        const uint8_t *c = (const uint8_t *)(tex + y0[i] + x1[i]), *d = (const uint8_t *)(tex + y1[i] + x1[i]);
        for (int k = 0; k < 4; k++) {
            const uint32_t l = (uint32_t)(a[k] * (ONE - fy[i]) + b[k] * fy[i]), r = (uint32_t)(c[k] * (ONE - fy[i]) + d[k] * fy[i]);
            const uint32_t s = l * (uint32_t)(ONE - fx[i]) + r * (uint32_t)fx[i];
            out->c[k][i] = (int16_t)((s + (s >> 8)) >> 5);
        }
        any |= (uint32_t)out->c[3][i];
    }
#endif
    if (!any) return false;
    for (int k = 0; k < 4; k++) memset(out->c[k] + n, 0, PT_PAD * sizeof(int16_t));
    return true;
}

static void pt_scale(pt_run *s, int n, int alpha, const uint8_t *mask, int mw, pt_walk q) {
    if (alpha >= PT_ONE && !mask) return;
    _Alignas(32) int16_t f[PT_RUN + PT_PAD];
    if (mask) {
        for (int i = 0; i < n; i++, q.x += q.dx, q.y += q.dy) {
            const uint32_t v = mask[(q.y >> 32) * (uint64_t)mw + (q.x >> 32)];
            f[i] = (int16_t)((v << 7) | (v >> 1));
        }
        for (int i = n; i < n + PT_PAD; i++) f[i] = 0;
        if (alpha < PT_ONE) for (int i = 0; i < n; i++) f[i] = (int16_t)((f[i] * alpha + 16384) >> 15);
    } else {
        for (int i = 0; i < n + PT_PAD; i++) f[i] = (int16_t)alpha;
    }
    for (int k = 0; k < 4; k++) for (int i = 0; i < n; i += PTN) PT_ST(s->c[k] + i, PT_MUL(PT_LD(s->c[k] + i), PT_LD(f + i)));
}

/* What the group has at n points from (x, y), each (dx, dy) past the one before. False if nothing */
static bool pt_eval(const pgb_pt_tree *t, const pgb_pt_node *g, double x, double y, double dx, double dy, int n, pt_run *out) {
    if (g->tex && g->smooth) return pt_take_between(g->tex, g->w, g->h, x, y, dx, dy, n, out);
    if (g->tex) return pt_take(g->tex, g->w, pt_walk_on(x, y, dx, dy, n, g->w, g->h), n, out);
    bool any = false;
    pt_run s;
    for (int i = 0; i < g->n; i++) {
        const pgb_pt_layer *l = &g->layers[i];
        const double u = l->m.a * x + l->m.c * y + l->m.e, v = l->m.b * x + l->m.d * y + l->m.f;
        const double du = l->m.a * dx + l->m.c * dy, dv = l->m.b * dx + l->m.d * dy;
        int from = 0, to = n;
        pt_within(u, du, &from, &to);
        pt_within(v, dv, &from, &to);
        if (from >= to || !pt_eval(t, &t->nodes[l->node], u + from * du, v + from * dv, du, dv, to - from, &s)) continue;
        pt_scale(&s, to - from, l->alpha, l->mask, t->mw,
                 l->mask ? pt_walk_on(x + from * dx, y + from * dy, dx, dy, to - from, t->mw, t->mh) : (pt_walk){ 0, 0, 0, 0 });
        if (!any) for (int k = 0; k < 4; k++) memset(out->c[k], 0, sizeof(int16_t) * (size_t)(n + PT_PAD));
        any = true;
        int16_t *const at[4] = { out->c[0] + from, out->c[1] + from, out->c[2] + from, out->c[3] + from };
        pt_lay(at, &s, to - from, l->bm);
    }
    return any;
}

typedef struct pt_job {
    const pgb_pt_tree *t;
    const pgb_pt_node *g;
    uint32_t *tex;
    uint16_t *dst;
    pgb_mat m;
    int w, h, side;
} pt_job;

enum { PT_ROWS = 16 };

static void pt_keep_task(int band, int wid, void *v) {
    (void)wid;
    const pt_job *c = (const pt_job *)v;
    pt_run o;
    for (int y = band * PT_ROWS; y < PGB_MIN(c->h, (band + 1) * PT_ROWS); y++) {
        uint32_t *row = c->tex + pt_tiled_y((uint32_t)y, (uint32_t)((c->w + 31) >> 5) << 10);
        for (int x = 0; x < c->w; x += PT_RUN) {
            const int n = PGB_MIN(PT_RUN, c->w - x);
            if (!pt_eval(c->t, c->g, (x + 0.5) / c->w, (y + 0.5) / c->h, 1.0 / c->w, 0.0, n, &o)) {
                for (int i = 0; i < n; i++) row[pt_tiled_x((uint32_t)(x + i))] = 0;
                continue;
            }
            for (int i = 0; i < n; i++) {
                uint8_t *q = (uint8_t *)(row + pt_tiled_x((uint32_t)(x + i)));
                for (int k = 0; k < 4; k++) q[k] = (uint8_t)((o.c[k][i] * 255 + 16384) >> 15);
            }
        }
    }
}

/* Keeps the points of the group, w x h of them */
bool pgb_points_keep(const pgb_pt_tree *t, pgb_pt_node *g, int w, int h, int nthreads) {
    pt_job c = { .t = t, .g = g, .w = w, .h = h, .tex = (uint32_t *)malloc(pt_tiles(w, h) * 4u) };
    if (!c.tex) return false;
    pgb_parallel_for_work((h + PT_ROWS - 1) / PT_ROWS, nthreads, (uint64_t)w * (uint64_t)h * 8u, pt_keep_task, &c);
    g->tex = c.tex;
    g->w = w; g->h = h;
    return true;
}

static void pt_tile_task(int band, int wid, void *v) {
    (void)wid;
    const pt_job *c = (const pt_job *)v;
    const uint32_t *from = (const uint32_t *)(const void *)c->dst;
    for (int y = band * 32; y < PGB_MIN(c->h, (band + 1) * 32); y++) {
        uint32_t *row = c->tex + pt_tiled_y((uint32_t)y, (uint32_t)((c->w + 31) >> 5) << 10);
        for (int x = 0; x < c->w; x++) row[pt_tiled_x((uint32_t)x)] = from[(size_t)y * (size_t)c->w + (size_t)x];
    }
}

/* Takes the points drawn by rows, in the order they are read best. They are of the group from now on */
bool pgb_points_take(pgb_pt_node *g, uint32_t *rows, int nthreads) {
    pt_job c = { .w = g->w, .h = g->h, .dst = (uint16_t *)(void *)rows, .tex = (uint32_t *)malloc(pt_tiles(g->w, g->h) * 4u) };
    if (c.tex) pgb_parallel_for_work((c.h + 31) / 32, nthreads, (uint64_t)c.w * (uint64_t)c.h, pt_tile_task, &c);
    free(rows);
    g->tex = c.tex;
    return c.tex != NULL;
}

static inline uint32_t pt_sum(const int16_t *p, int n) {
    int i = 0;
    uint32_t sum = 0;
#if PGB_ARM64
    uint32x4_t v = vdupq_n_u32(0);
    for (; i + 8 <= n; i += 8) v = vpadalq_u16(v, vreinterpretq_u16_s16(vld1q_s16(p + i)));
    sum = vaddvq_u32(v);
#elif defined(__SSE2__)
    __m128i v = _mm_setzero_si128();
    for (; i + 8 <= n; i += 8) v = _mm_add_epi32(v, _mm_madd_epi16(_mm_loadu_si128((const __m128i *)(const void *)(p + i)), _mm_set1_epi16(1)));
    v = _mm_add_epi32(v, _mm_unpackhi_epi64(v, v));
    sum = (uint32_t)_mm_cvtsi128_si32(_mm_add_epi32(v, _mm_shuffle_epi32(v, 1)));
#endif
    for (; i < n; i++) sum += (uint32_t)p[i];
    return sum;
}

static void pt_draw_task(int y, int wid, void *v) {
    (void)wid;
    const pt_job *c = (const pt_job *)v;
    const int side = c->side, across = PT_RUN / side;
    const double step = 1.0 / side, du = c->m.a * step, dv = c->m.b * step;
    pt_run o;
    for (int x = 0; x < c->w; x += across) {
        const int px = PGB_MIN(across, c->w - x), n = px * side;
        uint64_t sum[PT_RUN][4];
        memset(sum, 0, (size_t)px * sizeof(sum[0]));
        for (int j = 0; j < side; j++) {
            const double X = x + 0.5 * step, Y = y + (j + 0.5) * step;
            const double u = c->m.a * X + c->m.c * Y + c->m.e, w = c->m.b * X + c->m.d * Y + c->m.f;
            int from = 0, to = n;
            pt_within(u, du, &from, &to);
            pt_within(w, dv, &from, &to);
            if (from >= to || !pt_eval(c->t, c->g, u + from * du, w + from * dv, du, dv, to - from, &o)) continue;
            for (int i = from / side; i * side < to; i++) {
                const int a = PGB_MAX(from, i * side), b = PGB_MIN(to, (i + 1) * side);
                for (int k = 0; k < 4; k++) sum[i][k] += pt_sum(o.c[k] + a - from, b - a);
            }
        }
        const uint64_t most = (uint64_t)(side * side) * PT_ONE;
        uint16_t *q = c->dst + ((size_t)y * (size_t)c->w + (size_t)x) * 4u;
        for (int i = 0; i < px; i++) for (int k = 0; k < 4; k++) *q++ = (uint16_t)((sum[i][k] * 65535u + most / 2u) / most);
    }
}

/* Draws the group on w x h pixels of 16 bits, each the mean of side x side points. m takes a pixel to its unit square */
void pgb_points_draw(const pgb_pt_tree *t, const pgb_pt_node *g, pgb_mat m, uint16_t *dst, int w, int h, int side, int nthreads) {
    pt_job c = { .t = t, .g = g, .dst = dst, .m = m, .w = w, .h = h, .side = side };
    pgb_parallel_for_work(h, nthreads, (uint64_t)w * (uint64_t)h * (uint64_t)(side * side) * 8u, pt_draw_task, &c);
}
