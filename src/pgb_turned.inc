/* A tile laid at an angle, by rows. Each pixel is the average of four samples, and each of these comes from four texels:
 * the same whole numbers as one by one (tile_sample_task), for many at a time */

/* The tile with its first column and row again at the end: the texel next to any other is always at its side */
typedef struct tile_edged {
    uint32_t *px;
    int w, h, stride;
} tile_edged;

static bool tile_edged_make(tile_edged *t, const pgb_surface *tex) {
    t->w = tex->w;
    t->h = tex->h;
    t->stride = tex->w + 1;
    t->px = (uint32_t *)malloc((size_t)t->stride * (size_t)(t->h + 1) * 4u);
    if (!t->px) return false;
    for (int y = 0; y <= t->h; y++) {
        const uint8_t *const from = tex->rgba + (size_t)(y < t->h ? y : 0) * (size_t)t->w * 4u;
        uint32_t *const to = t->px + (size_t)y * (size_t)t->stride;
        memcpy(to, from, (size_t)t->w * 4u);
        memcpy(to + t->w, from, 4);
    }
    return true;
}

#define TILE_RUN 256

/* The n pixels from (x, y) on. `m` goes from the page to the tile */
static void tile_run_turned(const tile_edged *t, const pgb_mat *m, int x, int y, int n, uint32_t *out) {
    const double W = t->w, H = t->h;
    double u[4], v[4];
    for (int s = 0; s < 4; s++) {
        pgb_mat_apply(*m, x + (s & 1 ? 0.75 : 0.25), y + (s & 2 ? 0.75 : 0.25), &u[s], &v[s]);
        u[s] = tile_wrap(u[s] - 0.5, W, 1.0 / W);
        v[s] = tile_wrap(v[s] - 0.5, H, 1.0 / H);
    }
    const double du = tile_wrap(m->a, W, 1.0 / W), dv = tile_wrap(m->b, H, 1.0 / H);
#if PGB_AVX2
    const __m256d w4 = _mm256_set1_pd(W), h4 = _mm256_set1_pd(H), du4 = _mm256_set1_pd(du), dv4 = _mm256_set1_pd(dv);
    const __m256d k256 = _mm256_set1_pd(256.0), half = _mm256_set1_pd(0.5);
    const __m128i w1 = _mm_set1_epi32(t->w - 1), h1 = _mm_set1_epi32(t->h - 1), stride = _mm_set1_epi32(t->stride);
    const __m256i back = _mm256_set1_epi32(PGB_QUAD_LESS + 32768);
    const long long *const top = (const long long *)(const void *)t->px, *const low = (const long long *)(const void *)(t->px + t->stride);
    __m256d u4 = _mm256_loadu_pd(u), v4 = _mm256_loadu_pd(v);
    for (int i = 0; i < n; i++) {
        const __m128i ix = _mm_min_epi32(_mm256_cvttpd_epi32(u4), w1), iy = _mm_min_epi32(_mm256_cvttpd_epi32(v4), h1);
        const __m128i fx = _mm256_cvttpd_epi32(_mm256_add_pd(_mm256_mul_pd(_mm256_sub_pd(u4, _mm256_cvtepi32_pd(ix)), k256), half));
        const __m128i fy = _mm256_cvttpd_epi32(_mm256_add_pd(_mm256_mul_pd(_mm256_sub_pd(v4, _mm256_cvtepi32_pd(iy)), k256), half));
        const __m128i at = _mm_add_epi32(_mm_mullo_epi32(iy, stride), ix);
        const __m256i a = _mm256_i32gather_epi64(top, at, 4), b = _mm256_i32gather_epi64(low, at, 4);
        __m256i s0, s1;
        pgb_quad_mix(a, b, fx, fy, &s0, &s1);
        const __m256i sum = _mm256_add_epi32(_mm256_srli_epi32(_mm256_add_epi32(s0, back), 16), _mm256_srli_epi32(_mm256_add_epi32(s1, back), 16));
        __m128i q = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
        q = _mm_srli_epi32(_mm_add_epi32(q, _mm_set1_epi32(2)), 2);
        q = _mm_packs_epi32(q, q);
        out[i] = (uint32_t)_mm_cvtsi128_si32(_mm_packus_epi16(q, q));
        u4 = _mm256_add_pd(u4, du4);
        v4 = _mm256_add_pd(v4, dv4);
        u4 = _mm256_sub_pd(u4, _mm256_and_pd(_mm256_cmp_pd(u4, w4, _CMP_GE_OQ), w4));
        v4 = _mm256_sub_pd(v4, _mm256_and_pd(_mm256_cmp_pd(v4, h4, _CMP_GE_OQ), h4));
    }
#else
    for (int i = 0; i < n; i++) {
#if PGB_ARM64
        uint16x4_t acc = vdup_n_u16(0);
#else
        uint32_t acc[4] = { 0, 0, 0, 0 };
#endif
        for (int s = 0; s < 4; s++) {
            const int ix = PGB_MIN((int)u[s], t->w - 1), iy = PGB_MIN((int)v[s], t->h - 1);
            const uint32_t fx = (uint32_t)((u[s] - ix) * 256.0 + 0.5), fy = (uint32_t)((v[s] - iy) * 256.0 + 0.5);
            const uint8_t *const r0 = (const uint8_t *)(t->px + (size_t)iy * (size_t)t->stride + ix), *const r1 = r0 + (size_t)t->stride * 4u;
#if PGB_ARM64
            const uint16x8_t p = vmovl_u8(vld1_u8(r0)), q = vmovl_u8(vld1_u8(r1));
            const uint16x4_t a = vmla_n_u16(vmul_n_u16(vget_low_u16(p), (uint16_t)(256u - fx)), vget_high_u16(p), (uint16_t)fx);
            const uint16x4_t b = vmla_n_u16(vmul_n_u16(vget_low_u16(q), (uint16_t)(256u - fx)), vget_high_u16(q), (uint16_t)fx);
            acc = vadd_u16(acc, vrshrn_n_u32(vmlal_n_u16(vmull_n_u16(a, (uint16_t)(256u - fy)), b, (uint16_t)fy), 16));
#else
            tile_bilinear_tap(r0, r1, 0, 1, fx, fy, acc);
#endif
            u[s] += du; if (u[s] >= W) u[s] -= W;
            v[s] += dv; if (v[s] >= H) v[s] -= H;
        }
#if PGB_ARM64
        const uint16x4_t q = vrshr_n_u16(acc, 2);
        vst1_lane_u32(out + i, vreinterpret_u32_u8(vqmovn_u16(vcombine_u16(q, q))), 0);
#else
        uint8_t *const o = (uint8_t *)(out + i);
        for (int k = 0; k < 4; k++) o[k] = (uint8_t)((acc[k] + 2u) >> 2);
#endif
    }
#endif
}

/* n pixels over those of the page, through a mask if there is one: tile_write_rgba for each */
static void tile_over_run(uint8_t *out, const uint32_t *src, const uint8_t *mask, int n, uint32_t alpha) {
    int i = 0;
#if PGB_AVX2
    const __m256i zero = _mm256_setzero_si256(), k128 = _mm256_set1_epi16(128), k255 = _mm256_set1_epi16(255), al = _mm256_set1_epi16((short)alpha);
    const __m256i four = _mm256_setr_epi8(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7);
    const __m256i as = _mm256_setr_epi8(6, -1, 6, -1, 6, -1, 6, -1, 14, -1, 14, -1, 14, -1, 14, -1, 6, -1, 6, -1, 6, -1, 6, -1, 14, -1, 14, -1, 14, -1, 14, -1);
#define TILE_D255(v) __extension__({ const __m256i t_ = _mm256_add_epi16(v, k128); _mm256_srli_epi16(_mm256_add_epi16(t_, _mm256_srli_epi16(t_, 8)), 8); })
    for (; i + 8 <= n; i += 8) {
        const __m256i s = _mm256_loadu_si256((const __m256i *)(const void *)(src + i));
        if (_mm256_testz_si256(s, s)) continue;
        uint64_t m8 = ~(uint64_t)0;
        if (mask) memcpy(&m8, mask + i, 8);
        if (!m8) continue;
        __m256i *const at = (__m256i *)(void *)(out + (size_t)i * 4u);
        const bool all = m8 == ~(uint64_t)0 && alpha == 255u;
        if (all && _mm256_testc_si256(s, _mm256_set1_epi32((int)0xFF000000u))) { _mm256_storeu_si256(at, s); continue; }
        const __m256i d = _mm256_loadu_si256(at);
        __m256i s0 = _mm256_unpacklo_epi8(s, zero), s1 = _mm256_unpackhi_epi8(s, zero);
        if (!all) {
            const __m256i m = _mm256_shuffle_epi8(_mm256_set1_epi64x((long long)m8), four);
            const __m256i e0 = TILE_D255(_mm256_mullo_epi16(_mm256_unpacklo_epi8(m, zero), al)), e1 = TILE_D255(_mm256_mullo_epi16(_mm256_unpackhi_epi8(m, zero), al));
            s0 = TILE_D255(_mm256_mullo_epi16(s0, e0));
            s1 = TILE_D255(_mm256_mullo_epi16(s1, e1));
        }
        const __m256i i0 = _mm256_sub_epi16(k255, _mm256_shuffle_epi8(s0, as)), i1 = _mm256_sub_epi16(k255, _mm256_shuffle_epi8(s1, as));
        s0 = _mm256_add_epi16(s0, TILE_D255(_mm256_mullo_epi16(_mm256_unpacklo_epi8(d, zero), i0)));
        s1 = _mm256_add_epi16(s1, TILE_D255(_mm256_mullo_epi16(_mm256_unpackhi_epi8(d, zero), i1)));
        _mm256_storeu_si256(at, _mm256_packus_epi16(s0, s1));
    }
#undef TILE_D255
#elif PGB_ARM64
#define TILE_D255(v) __extension__({ const uint16x8_t t_ = (v); vraddhn_u16(t_, vrshrq_n_u16(t_, 8)); })
    for (; i + 8 <= n; i += 8) {
        uint8x8x4_t s = vld4_u8((const uint8_t *)(src + i));
        if (!vget_lane_u64(vreinterpret_u64_u8(s.val[3]), 0)) continue;
        uint8x8_t e = vdup_n_u8((uint8_t)alpha);
        if (mask) {
            const uint8x8_t m = vld1_u8(mask + i);
            if (!vget_lane_u64(vreinterpret_u64_u8(m), 0)) continue;
            e = TILE_D255(vmull_u8(m, e));
        }
        uint8x8x4_t d = vld4_u8(out + (size_t)i * 4u);
        for (int k = 0; k < 4; k++) s.val[k] = TILE_D255(vmull_u8(s.val[k], e));
        const uint8x8_t inv = vmvn_u8(s.val[3]);
        for (int k = 0; k < 4; k++) d.val[k] = vqadd_u8(s.val[k], TILE_D255(vmull_u8(d.val[k], inv)));
        vst4_u8(out + (size_t)i * 4u, d);
    }
#undef TILE_D255
#endif
    for (; i < n; i++) {
        const uint32_t m = mask ? mask[i] : 255u;
        const uint8_t *const s = (const uint8_t *)(src + i);
        if (m) tile_write_rgba(out + (size_t)i * 4u, s[0], s[1], s[2], s[3], true, m, alpha);
    }
}

typedef struct tile_turned_ctx {
    tile_edged tile;
    pgb_surface *dst;
    const uint8_t *mask;
    int mask_x0, mask_y0, mask_w;
    bool over;
    uint32_t alpha;
    pgb_mat to_tile;
    px_box box;
} tile_turned_ctx;

static void tile_turned_task(int band, int wid, void *v) {
    (void)wid;
    const tile_turned_ctx *const c = (const tile_turned_ctx *)v;
    uint32_t px[TILE_RUN];
    const int y1 = PGB_MIN(c->box.y0 + (band + 1) * 16, c->box.y1);
    for (int y = c->box.y0 + band * 16; y < y1; y++) {
        const uint8_t *const mask = c->mask ? c->mask + (size_t)(y - c->mask_y0) * (size_t)c->mask_w - c->mask_x0 : NULL;
        int x1 = c->box.x1;
        if (mask) while (x1 > c->box.x0 && !mask[x1 - 1]) x1--;
        for (int x = c->box.x0; x < x1;) {
            if (mask) {
                while (x + 8 <= x1 && tile_u64_zero(mask + x)) x += 8;
                while (x < x1 && !mask[x]) x++;
            }
            const int n = PGB_MIN(TILE_RUN, x1 - x);
            uint8_t *const out = c->dst->rgba + ((size_t)y * (size_t)c->dst->w + (size_t)x) * 4u;
            tile_run_turned(&c->tile, &c->to_tile, x, y, n, px);
            if (c->over) tile_over_run(out, px, mask ? mask + x : NULL, n, c->alpha);
            else if (!mask) memcpy(out, px, (size_t)n * 4u);
            else for (int i = 0; i < n; i++) if (mask[x + i]) memcpy(out + (size_t)i * 4u, px + i, 4);
            x += n;
        }
    }
}

/* False if it is not worth it: a tile with more texels than there are pixels to paint, or no memory */
static bool tile_lay_turned(const tile_sample_ctx *s, int nthreads) {
    const px_box b = s->box;
    if (b.x1 <= b.x0 || b.y1 <= b.y0 || (s->tex->w + 1.0) * (s->tex->h + 1.0) > (double)(b.x1 - b.x0) * (b.y1 - b.y0)) return false;
    tile_turned_ctx c = { { 0 }, s->dst, s->mask, s->mask_x0, s->mask_y0, s->mask_w, s->direct_over, s->alpha_u8, s->dev_to_tex, b };
    if (!tile_edged_make(&c.tile, s->tex)) return false;
    pgb_parallel_for((b.y1 - b.y0 + 15) / 16, nthreads, tile_turned_task, &c);
    free(c.tile.px);
    return true;
}
