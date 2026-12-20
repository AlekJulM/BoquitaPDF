#include "pgb_internal.h"

/* ============================================================================
 * Content Stream Interpreter, Form XObject Cache, Type 1/2/3 Shadings,
 * and Streaming Parallel-Inflate SIMD Box-Filter Giant Image Downsampler.
 * ============================================================================ */

typedef struct gs_state {
    pgb_mat ctm;
    double ctm_scale;     /* cached pgb_mat_scale(ctm), updated only on init/cm */
    float fr, fg, fb;     /* fill RGB */
    float sr, sg, sb;     /* stroke RGB */
    float ca, CA;         /* fill alpha, stroke alpha */
    double lw;
    int line_cap;
    int line_join;
    double dash[32];
    int dash_len;
    double dash_phase;
    pgb_blend_mode bm;
    bool fill_is_pat;
    char fill_pat_name[64];
    char fill_cs_name[64];
    char stroke_cs_name[64];
    uint8_t *smask;       /* W*H luminosity/alpha mask (0..255), or NULL (may borrow from doc->smask_cache!) */
    bool smask_owned;
    uint8_t *saved_clip;  /* owned copy of surf->clip saved on `q` */
} gs_state;

static inline void gs_init_default(gs_state *g, pgb_mat ctm) {
    memset(g, 0, sizeof(*g));
    g->ctm = ctm;
    g->ctm_scale = pgb_mat_scale(ctm);
    g->ca = 1.0f;
    g->CA = 1.0f;
    g->lw = 1.0;
    g->bm = PGB_BM_NORMAL;
}

typedef struct render_ctx {
    pgb_doc *doc;
    pgb_surface *surf;
    const pgb_obj *resources;
    pgb_mat page_to_dev;
    int nthreads;
    int depth;

    gs_state stk[32];
    int sp;

    pgb_path path;
    bool clip_pending;
    bool clip_eo;

    /* Streaming lifetime-telescoping clip-paint engine (optional, top-level page) */
    pgb_clip_lt *lt;
    bool surf_is_uniform;

    /* Deferred first-write background clear (eliminates redundant 45 MB memset on 4000px zoom!) */
    bool bg_pending;
    uint32_t bg_rgba;

    /* Text state */
    bool in_text;
    pgb_mat tm;
    pgb_mat tlm;
    double font_size;
    char font_name[64];

    /* Optional Content Group (OCG) nesting state */
    uint8_t oc_stack[64];
    int oc_sp;
    int oc_hidden_depth;

    /* Content token operand stack (persistent across streaming chunks!) */
    double nums[64];
    int n_nums;
    double arr_nums[64];
    int n_arr_nums;
    bool in_array;
    char prev_name[64];
    char last_name[64];
    uint8_t str_buf[4096];
    size_t str_len;
    bool has_str;

    /* Deferred stroke batch for parallel band rasterization (guiones + abismo!) */
    pgb_stroke_seg *stroke_batch;
    size_t stroke_len, stroke_cap;

    /* Leftover tail bytes from previous streaming chunk */
    uint8_t tail[8192];
    size_t tail_len;
} render_ctx;

typedef struct bg_clear_ctx {
    uint8_t *rgba;
    int w, h, band_h;
    uint32_t px_u32;
    uint8_t mono_byte;
    bool is_mono;
} bg_clear_ctx;

static void bg_clear_band_task(int bidx, int wid, void *v) {
    (void)wid;
    const bg_clear_ctx *c = (const bg_clear_ctx *)v;
    int y0 = bidx * c->band_h;
    int y1 = y0 + c->band_h;
    if (y1 > c->h) y1 = c->h;
    size_t npx = (size_t)(y1 - y0) * (size_t)c->w;
    uint8_t *dst = c->rgba + (size_t)y0 * (size_t)c->w * 4u;
    if (c->is_mono) {
        memset(dst, c->mono_byte, npx * 4u);
    } else {
        uint32_t *p32 = (uint32_t *)dst;
        uint32_t col = c->px_u32;
        size_t i = 0;
#if PGB_ARM64
        uint32x4_t vc = vdupq_n_u32(col);
        for (; i + 8 <= npx; i += 8) {
            vst1q_u32(p32 + i, vc);
            vst1q_u32(p32 + i + 4, vc);
        }
#endif
        for (; i < npx; i++) p32[i] = col;
    }
}

static void ensure_bg_cleared(render_ctx *rc) {
    if (PGB_LIKELY(!rc->bg_pending)) return;
    rc->bg_pending = false;
    int w = rc->surf->w, h = rc->surf->h;
    uint8_t br = (uint8_t)(rc->bg_rgba >> 24);
    uint8_t bg = (uint8_t)(rc->bg_rgba >> 16);
    uint8_t bb = (uint8_t)(rc->bg_rgba >> 8);
    uint8_t ba = (uint8_t)(rc->bg_rgba);
    bool is_mono = (br == bg && bg == bb && bb == ba);
    uint8_t px[4] = { br, bg, bb, ba };
    uint32_t px_u32;
    memcpy(&px_u32, px, 4);
    size_t npx = (size_t)w * (size_t)h;
    if (npx >= 500000u && rc->nthreads > 1) {
        int bh = 128;
        int nb = (h + bh - 1) / bh;
        bg_clear_ctx bctx = { rc->surf->rgba, w, h, bh, px_u32, br, is_mono };
        pgb_parallel_for(nb, rc->nthreads, bg_clear_band_task, &bctx);
    } else if (is_mono) {
        memset(rc->surf->rgba, br, npx * 4u);
    } else {
        uint32_t *p32 = (uint32_t *)rc->surf->rgba;
        for (size_t i = 0; i < npx; i++) p32[i] = px_u32;
    }
}

static inline bool path_covers_full_surface_opaque_rect(const pgb_path *path, pgb_mat ctm,
                                                        int W, int H) {
    if (path->has_deferred_cubics || path->subs_len != 1 || path->subs[0].count != 4) return false;
    const pgb_pt *p = path->pts + path->subs[0].start;
    double tx[4], ty[4];
    double minx = 1e30, miny = 1e30, maxx = -1e30, maxy = -1e30;
    for (int i = 0; i < 4; i++) {
        pgb_mat_apply(ctm, p[i].x, p[i].y, &tx[i], &ty[i]);
        if (tx[i] < minx) minx = tx[i];
        if (tx[i] > maxx) maxx = tx[i];
        if (ty[i] < miny) miny = ty[i];
        if (ty[i] > maxy) maxy = ty[i];
    }
    bool aa = ((fabs(tx[0] - tx[1]) < 1e-4 && fabs(ty[1] - ty[2]) < 1e-4 &&
                fabs(tx[2] - tx[3]) < 1e-4 && fabs(ty[3] - ty[0]) < 1e-4) ||
               (fabs(ty[0] - ty[1]) < 1e-4 && fabs(tx[1] - tx[2]) < 1e-4 &&
                fabs(ty[2] - ty[3]) < 1e-4 && fabs(tx[3] - tx[0]) < 1e-4));
    return aa && minx <= 0.0001 && miny <= 0.0001 && maxx >= (double)W - 0.0001 && maxy >= (double)H - 0.0001;
}

static inline void flush_stroke_batch(render_ctx *rc) {
    if (rc->stroke_len > 0) {
        ensure_bg_cleared(rc);
        pgb_raster_stroke_batch(rc->surf, rc->stroke_batch, rc->stroke_len, rc->nthreads);
        rc->stroke_len = 0;
    }
}

static inline void materialize_lt_if_active(render_ctx *rc, bool need_clip_mask) {
    if (PGB_UNLIKELY(pgb_clip_lt_is_active(rc->lt))) {
        ensure_bg_cleared(rc);
        pgb_clip_lt_materialize(rc->lt, rc->surf, need_clip_mask);
        rc->path.defer_flatten = false;
        rc->surf_is_uniform = false;
    }
}

static inline void push_stroke_seg(render_ctx *rc, double x0, double y0, double x1, double y1,
                                   double wpx, uint8_t cap, uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
    if (PGB_UNLIKELY(rc->stroke_len >= rc->stroke_cap)) {
        size_t nc = rc->stroke_cap ? rc->stroke_cap * 2 : 1024;
        rc->stroke_batch = (pgb_stroke_seg *)realloc(rc->stroke_batch, nc * sizeof(pgb_stroke_seg));
        rc->stroke_cap = nc;
    }
    float pad = (float)(0.5 * wpx + 1.5);
    float fy0 = (float)y0, fy1 = (float)y1;
    rc->stroke_batch[rc->stroke_len++] = (pgb_stroke_seg){
        (float)x0, fy0, (float)x1, fy1, (float)wpx,
        (fy0 < fy1 ? fy0 : fy1) - pad, (fy0 > fy1 ? fy0 : fy1) + pad,
        cap, r, g, b, a
    };
}

static void gs_copy(gs_state *dst, const gs_state *src, size_t surf_px) {
    *dst = *src;
    dst->saved_clip = NULL;
    if (src->smask && src->smask_owned) {
        dst->smask = (uint8_t *)malloc(surf_px);
        if (dst->smask) memcpy(dst->smask, src->smask, surf_px);
        dst->smask_owned = true;
    } else {
        dst->smask = src->smask;
        dst->smask_owned = false;
    }
}

static void gs_cleanup(gs_state *g) {
    if (g->smask_owned) free(g->smask);
    free(g->saved_clip);
    g->smask = NULL;
    g->smask_owned = false;
    g->saved_clip = NULL;
}

/* ============================================================================
 * Fused Parallel-Inflate L1-Hot SIMD Box-Filter Giant Image Downsampler (gigapixel!)
 *   - Consumes 32 KiB L1-resident strips directly out of Phase 3b resolve_chunk_task
 *     (zero resolved[] DRAM buffer, zero row_carry copy, zero Phase 3c bottleneck!)
 *   - Per-worker 16 KiB L1 row accumulator + bounded active-row ring (~1 MB total RAM!)
 *   - Exact byte-offset addressing handles arbitrary mid-pixel strip splits bit-identically!
 * ============================================================================ */
#define PGB_GIANT_MAX_WORKERS 32

typedef struct giant_worker_acc {
    int cur_dy;
    uint64_t bytes;
    uint32_t *r, *g, *b, *c;
} giant_worker_acc;

typedef struct giant_dy_slot {
    int dy;
    uint64_t got_bytes;
    uint64_t exp_bytes;
    uint32_t *r, *g, *b, *c;
} giant_dy_slot;

typedef struct giant_img_ctx {
    int src_w, src_h;
    int dst_w, dst_h;
    int ncomp; /* 1 (Gray) or 3 (RGB) */
    size_t src_row_bytes;
    bool flip_y; /* PDF image y=0 is top, device y=0 is top when mapped normally */
    pgb_surface *dst;
    double alpha;
    pgb_blend_mode bm;
    const uint8_t *smask;

    /* Precomputed horizontal bin boundaries: bin dx covers [bin_x0[dx], bin_x1[dx]) */
    int *bin_x0;
    int *bin_x1;

    /* Per-worker L1 accumulators + bounded active-row ring */
    giant_worker_acc workers[PGB_GIANT_MAX_WORKERS];
    pthread_mutex_t mu;
    giant_dy_slot *slots;
    int slots_cap;
} giant_img_ctx;

static void giant_write_dst_row(const giant_img_ctx *g, int dy,
                                const uint32_t *ar, const uint32_t *ag,
                                const uint32_t *ab, const uint32_t *ac) {
    if (dy < 0 || dy >= g->dst_h) return;
    int out_y = g->flip_y ? (g->dst_h - 1 - dy) : dy;
    uint8_t *drow = g->dst->rgba + (size_t)out_y * (size_t)g->dst->w * 4u;
    const uint8_t *crow = g->dst->clip ? (g->dst->clip + (size_t)out_y * (size_t)g->dst->w) : NULL;
    const uint8_t *srow = g->smask ? (g->smask + (size_t)out_y * (size_t)g->dst->w) : NULL;
    int dw = g->dst_w;
    bool fast_opaque = (g->bm == PGB_BM_NORMAL && g->alpha >= 0.999 && !crow && !srow);

    for (int x = 0; x < dw; x++) {
        uint32_t cnt = ac[x];
        if (cnt == 0) continue;
        uint32_t half = cnt >> 1;
        uint8_t r = (uint8_t)((ar[x] + half) / cnt);
        uint8_t gr = (uint8_t)((ag[x] + half) / cnt);
        uint8_t b = (uint8_t)((ab[x] + half) / cnt);
        if (fast_opaque) {
            drow[x * 4 + 0] = r;
            drow[x * 4 + 1] = gr;
            drow[x * 4 + 2] = b;
            drow[x * 4 + 3] = 255;
        } else {
            float eff = (float)g->alpha;
            if (crow) eff *= crow[x] * (1.0f / 255.0f);
            if (srow) eff *= srow[x] * (1.0f / 255.0f);
            uint8_t sa = (uint8_t)(eff * 255.0f + 0.5f);
            pgb_composite_pixel_premul(drow + x * 4,
                                       (uint8_t)((r * sa + 127u) / 255u),
                                       (uint8_t)((gr * sa + 127u) / 255u),
                                       (uint8_t)((b * sa + 127u) / 255u), sa, g->bm);
        }
    }
}

static inline uint64_t giant_expected_bytes_dy(const giant_img_ctx *g, int dy) {
    int sy_lo = (int)(((uint64_t)dy * (uint64_t)g->src_h + (uint64_t)g->dst_h - 1u) / (uint64_t)g->dst_h);
    int sy_hi = (int)(((uint64_t)(dy + 1) * (uint64_t)g->src_h + (uint64_t)g->dst_h - 1u) / (uint64_t)g->dst_h);
    if (sy_hi > g->src_h) sy_hi = g->src_h;
    if (sy_lo >= sy_hi) return 0;
    return (uint64_t)(sy_hi - sy_lo) * (uint64_t)g->src_row_bytes;
}

static void giant_flush_worker_to_slot(giant_img_ctx *g, giant_worker_acc *w) {
    if (w->cur_dy < 0 || w->bytes == 0 || !w->r) return;
    int dy = w->cur_dy;
    int dw = g->dst_w;

    pthread_mutex_lock(&g->mu);
    int found = -1, free_idx = -1;
    for (int i = 0; i < g->slots_cap; i++) {
        if (g->slots[i].dy == dy) { found = i; break; }
        if (free_idx < 0 && g->slots[i].dy < 0) free_idx = i;
    }
    if (found < 0) {
        if (free_idx < 0) {
            int ncap = g->slots_cap ? g->slots_cap * 2 : 32;
            giant_dy_slot *ns = (giant_dy_slot *)realloc(g->slots, (size_t)ncap * sizeof(giant_dy_slot));
            if (ns) {
                for (int i = g->slots_cap; i < ncap; i++) {
                    memset(&ns[i], 0, sizeof(ns[i]));
                    ns[i].dy = -1;
                }
                free_idx = g->slots_cap;
                g->slots = ns;
                g->slots_cap = ncap;
            }
        }
        if (free_idx >= 0) {
            found = free_idx;
            giant_dy_slot *sl = &g->slots[found];
            if (!sl->r) {
                sl->r = (uint32_t *)malloc((size_t)dw * sizeof(uint32_t));
                sl->g = (uint32_t *)malloc((size_t)dw * sizeof(uint32_t));
                sl->b = (uint32_t *)malloc((size_t)dw * sizeof(uint32_t));
                sl->c = (uint32_t *)malloc((size_t)dw * sizeof(uint32_t));
            }
            if (sl->r && sl->g && sl->b && sl->c) {
                memset(sl->r, 0, (size_t)dw * sizeof(uint32_t));
                memset(sl->g, 0, (size_t)dw * sizeof(uint32_t));
                memset(sl->b, 0, (size_t)dw * sizeof(uint32_t));
                memset(sl->c, 0, (size_t)dw * sizeof(uint32_t));
                sl->dy = dy;
                sl->got_bytes = 0;
                sl->exp_bytes = giant_expected_bytes_dy(g, dy);
            } else {
                found = -1;
            }
        }
    }
    if (found >= 0) {
        giant_dy_slot *sl = &g->slots[found];
        for (int x = 0; x < dw; x++) {
            sl->r[x] += w->r[x];
            sl->g[x] += w->g[x];
            sl->b[x] += w->b[x];
            sl->c[x] += w->c[x];
        }
        sl->got_bytes += w->bytes;
        if (sl->exp_bytes > 0 && sl->got_bytes >= sl->exp_bytes) {
            giant_write_dst_row(g, sl->dy, sl->r, sl->g, sl->b, sl->c);
            sl->dy = -1;
            sl->got_bytes = 0;
        }
    }
    pthread_mutex_unlock(&g->mu);

    memset(w->r, 0, (size_t)dw * sizeof(uint32_t));
    memset(w->g, 0, (size_t)dw * sizeof(uint32_t));
    memset(w->b, 0, (size_t)dw * sizeof(uint32_t));
    memset(w->c, 0, (size_t)dw * sizeof(uint32_t));
    w->bytes = 0;
    w->cur_dy = -1;
}

static int giant_img_par_cb(const uint8_t *data, size_t len,
                            uint64_t byte_offset, int wid, void *v) {
    giant_img_ctx *g = (giant_img_ctx *)v;
    if (wid < 0 || wid >= PGB_GIANT_MAX_WORKERS) wid = 0;
    giant_worker_acc *w = &g->workers[wid];
    int dw = g->dst_w, sw = g->src_w;
    if (!w->r) {
        w->r = (uint32_t *)calloc((size_t)dw, sizeof(uint32_t));
        w->g = (uint32_t *)calloc((size_t)dw, sizeof(uint32_t));
        w->b = (uint32_t *)calloc((size_t)dw, sizeof(uint32_t));
        w->c = (uint32_t *)calloc((size_t)dw, sizeof(uint32_t));
        if (!w->r || !w->g || !w->b || !w->c) return -1;
        w->cur_dy = -1;
        w->bytes = 0;
    }

    size_t rb = g->src_row_bytes;
    const int *bx0 = g->bin_x0;
    const int *bx1 = g->bin_x1;
    uint64_t pos = byte_offset;
    const uint8_t *src = data;
    size_t left = len;

    uint64_t sy_u64 = pos / rb;
    size_t row_off = (size_t)(pos - sy_u64 * rb);
    int cur_sy_hi = -1;
    int cached_dy = -1;

    while (left > 0) {
        if (sy_u64 >= (uint64_t)g->src_h) break;
        int sy = (int)sy_u64;
        if (sy >= cur_sy_hi) {
            cached_dy = (int)(((uint64_t)sy * (uint64_t)g->dst_h) / (uint64_t)g->src_h);
            cur_sy_hi = (int)(((uint64_t)(cached_dy + 1) * (uint64_t)g->src_h + (uint64_t)g->dst_h - 1u) / (uint64_t)g->dst_h);
        }
        int dy = cached_dy;
        if (dy != w->cur_dy) {
            if (w->cur_dy >= 0) giant_flush_worker_to_slot(g, w);
            w->cur_dy = dy;
        }

        size_t take = rb - row_off;
        if (take > left) take = left;
        size_t end = row_off + take;
        const uint8_t *p = src;

        if (g->ncomp == 3) {
            size_t off = row_off;
            while (off < end && (off % 3u) != 0) {
                int sx = (int)(off / 3u);
                int dx = (int)(((uint64_t)sx * (uint64_t)dw) / (uint64_t)sw);
                while (dx > 0 && sx < bx0[dx]) dx--;
                while (dx + 1 < dw && sx >= bx1[dx]) dx++;
                if ((off % 3u) == 1u) w->g[dx] += *p;
                else                  w->b[dx] += *p;
                p++; off++;
            }
            int sx = (int)(off / 3u);
            int sx_end = (int)(end / 3u);
            if (sx < sx_end) {
                int dx = (int)(((uint64_t)sx * (uint64_t)dw) / (uint64_t)sw);
                while (dx > 0 && sx < bx0[dx]) dx--;
                while (dx + 1 < dw && sx >= bx1[dx]) dx++;
                while (sx < sx_end) {
                    int x1 = bx1[dx];
                    if (x1 > sx_end) x1 = sx_end;
                    int n = x1 - sx;
                    uint32_t sr = 0, sg = 0, sb = 0;
#if PGB_ARM64
                    int i = 0;
                    if (n >= 8 && n <= 2048) {
                        uint16x8_t vr = vdupq_n_u16(0), vg = vdupq_n_u16(0), vb = vdupq_n_u16(0);
                        for (; i + 16 <= n; i += 16, p += 48) {
                            uint8x16x3_t rgb = vld3q_u8(p);
                            vr = vpadalq_u8(vr, rgb.val[0]);
                            vg = vpadalq_u8(vg, rgb.val[1]);
                            vb = vpadalq_u8(vb, rgb.val[2]);
                        }
                        if (i + 8 <= n) {
                            uint8x8x3_t rgb8 = vld3_u8(p);
                            vr = vaddw_u8(vr, rgb8.val[0]);
                            vg = vaddw_u8(vg, rgb8.val[1]);
                            vb = vaddw_u8(vb, rgb8.val[2]);
                            i += 8;
                            p += 24;
                        }
                        sr = vaddlvq_u16(vr);
                        sg = vaddlvq_u16(vg);
                        sb = vaddlvq_u16(vb);
                    } else if (n > 2048) {
                        while (i + 16 <= n) {
                            int blk = n - i;
                            if (blk > 2048) blk = 2048;
                            uint16x8_t vr = vdupq_n_u16(0), vg = vdupq_n_u16(0), vb = vdupq_n_u16(0);
                            int j = 0;
                            for (; j + 16 <= blk; j += 16, p += 48) {
                                uint8x16x3_t rgb = vld3q_u8(p);
                                vr = vpadalq_u8(vr, rgb.val[0]);
                                vg = vpadalq_u8(vg, rgb.val[1]);
                                vb = vpadalq_u8(vb, rgb.val[2]);
                            }
                            sr += vaddlvq_u16(vr);
                            sg += vaddlvq_u16(vg);
                            sb += vaddlvq_u16(vb);
                            i += j;
                        }
                    }
                    if (i + 4 <= n) {
                        sr += (uint32_t)p[0] + p[3] + p[6] + p[9];
                        sg += (uint32_t)p[1] + p[4] + p[7] + p[10];
                        sb += (uint32_t)p[2] + p[5] + p[8] + p[11];
                        i += 4;
                        p += 12;
                    }
                    for (; i < n; i++, p += 3) { sr += p[0]; sg += p[1]; sb += p[2]; }
#else
                    for (int i = 0; i < n; i++, p += 3) { sr += p[0]; sg += p[1]; sb += p[2]; }
#endif
                    w->r[dx] += sr;
                    w->g[dx] += sg;
                    w->b[dx] += sb;
                    w->c[dx] += (uint32_t)n;
                    sx = x1;
                    if (sx == bx1[dx] && dx + 1 < dw) dx++;
                }
                off = (size_t)sx_end * 3u;
            }
            while (off < end) {
                int sx2 = (int)(off / 3u);
                int dx = (int)(((uint64_t)sx2 * (uint64_t)dw) / (uint64_t)sw);
                while (dx > 0 && sx2 < bx0[dx]) dx--;
                while (dx + 1 < dw && sx2 >= bx1[dx]) dx++;
                size_t comp = off % 3u;
                if (comp == 0u) { w->r[dx] += *p; w->c[dx] += 1u; }
                else if (comp == 1u) { w->g[dx] += *p; }
                else { w->b[dx] += *p; }
                p++; off++;
            }
        } else {
            int sx = (int)row_off, sx_end = (int)end;
            int dx = (int)(((uint64_t)sx * (uint64_t)dw) / (uint64_t)sw);
            while (dx > 0 && sx < bx0[dx]) dx--;
            while (dx + 1 < dw && sx >= bx1[dx]) dx++;
            while (sx < sx_end) {
                int x1 = bx1[dx];
                if (x1 > sx_end) x1 = sx_end;
                int n = x1 - sx;
                uint32_t sg = 0;
                for (int i = 0; i < n; i++) sg += *p++;
                w->r[dx] += sg; w->g[dx] += sg; w->b[dx] += sg; w->c[dx] += (uint32_t)n;
                sx = x1;
                if (sx == bx1[dx] && dx + 1 < dw) dx++;
            }
        }

        w->bytes += take;
        src += take;
        left -= take;
        row_off += take;
        if (row_off == rb) {
            row_off = 0;
            sy_u64++;
        }
    }
    return 0;
}

static inline bool render_mat_eq(pgb_mat a, pgb_mat b) {
    return fabs(a.a - b.a) <= 1e-12 && fabs(a.b - b.b) <= 1e-12 &&
           fabs(a.c - b.c) <= 1e-12 && fabs(a.d - b.d) <= 1e-12 &&
           fabs(a.e - b.e) <= 1e-12 && fabs(a.f - b.f) <= 1e-12;
}

/* ============================================================================
 * ISO 32000-1 Functions (Types 0/2/3/4) & Color Spaces (Lab, Separation, DeviceN, Indexed)
 * ============================================================================ */
static int eval_pdf_function(pgb_doc *doc, pgb_obj *fobj_raw,
                             const double *in, int n_in, double *out, int max_out, int depth) {
    if (!fobj_raw || depth > 8 || max_out <= 0) return 0;
    bool owned = false;
    pgb_obj *fobj = pgb_resolve(doc, fobj_raw, &owned);
    if (!fobj) return 0;

    int64_t ftype = -1;
    pgb_obj_as_int(pgb_dict_get(fobj, "FunctionType"), &ftype);

    /* Clamp inputs to /Domain if present */
    double cin[16];
    int ni = n_in > 16 ? 16 : n_in;
    for (int i = 0; i < ni; i++) cin[i] = in[i];
    pgb_obj *dom = pgb_dict_get(fobj, "Domain");
    if (dom && dom->type == PGB_OBJ_ARRAY) {
        for (int i = 0; i < ni && (size_t)(i * 2 + 1) < dom->u.arr.len; i++) {
            double d0 = 0.0, d1 = 1.0;
            pgb_obj_as_num(dom->u.arr.items[i * 2], &d0);
            pgb_obj_as_num(dom->u.arr.items[i * 2 + 1], &d1);
            cin[i] = pgb_clampd(cin[i], d0, d1);
        }
    }

    int n_out = 0;
    if (ftype == 2) {
        /* Exponential interpolation */
        double N = 1.0;
        pgb_obj_as_num(pgb_dict_get(fobj, "N"), &N);
        double x = (ni > 0) ? cin[0] : 0.0;
        double d0 = 0.0, d1 = 1.0;
        if (dom && dom->type == PGB_OBJ_ARRAY && dom->u.arr.len >= 2) {
            pgb_obj_as_num(dom->u.arr.items[0], &d0);
            pgb_obj_as_num(dom->u.arr.items[1], &d1);
        }
        double t = (d1 > d0) ? ((x - d0) / (d1 - d0)) : 0.0;
        t = pgb_clampd(t, 0.0, 1.0);
        double s = (fabs(N - 1.0) < 1e-9) ? t : pow(t, N);
        double c0[8] = {0}, c1[8] = {1, 1, 1, 1, 1, 1, 1, 1};
        n_out = 1;
        pgb_obj *a0 = pgb_dict_get(fobj, "C0");
        if (a0 && a0->type == PGB_OBJ_ARRAY && a0->u.arr.len > 0) {
            n_out = (int)a0->u.arr.len;
            if (n_out > max_out) n_out = max_out;
            if (n_out > 8) n_out = 8;
            for (int i = 0; i < n_out; i++) pgb_obj_as_num(a0->u.arr.items[i], &c0[i]);
        }
        pgb_obj *a1 = pgb_dict_get(fobj, "C1");
        if (a1 && a1->type == PGB_OBJ_ARRAY) {
            for (int i = 0; i < n_out && i < (int)a1->u.arr.len; i++) pgb_obj_as_num(a1->u.arr.items[i], &c1[i]);
        }
        for (int i = 0; i < n_out; i++) out[i] = c0[i] + s * (c1[i] - c0[i]);
    } else if (ftype == 3) {
        /* Stitching function */
        pgb_obj *funcs = pgb_dict_get(fobj, "Functions");
        pgb_obj *bounds = pgb_dict_get(fobj, "Bounds");
        pgb_obj *encode = pgb_dict_get(fobj, "Encode");
        if (funcs && funcs->type == PGB_OBJ_ARRAY && funcs->u.arr.len > 0) {
            double x = (ni > 0) ? cin[0] : 0.0;
            double d0 = 0.0, d1 = 1.0;
            if (dom && dom->type == PGB_OBJ_ARRAY && dom->u.arr.len >= 2) {
                pgb_obj_as_num(dom->u.arr.items[0], &d0);
                pgb_obj_as_num(dom->u.arr.items[1], &d1);
            }
            size_t nf = funcs->u.arr.len;
            size_t idx = 0;
            double seg0 = d0, seg1 = d1;
            if (bounds && bounds->type == PGB_OBJ_ARRAY) {
                for (size_t i = 0; i < bounds->u.arr.len && i + 1 < nf; i++) {
                    double bv = 0.0;
                    pgb_obj_as_num(bounds->u.arr.items[i], &bv);
                    if (x < bv) { seg1 = bv; break; }
                    seg0 = bv;
                    idx = i + 1;
                }
            }
            double e0 = 0.0, e1 = 1.0;
            if (encode && encode->type == PGB_OBJ_ARRAY && idx * 2 + 1 < encode->u.arr.len) {
                pgb_obj_as_num(encode->u.arr.items[idx * 2], &e0);
                pgb_obj_as_num(encode->u.arr.items[idx * 2 + 1], &e1);
            }
            double sub_in = (seg1 > seg0) ? (e0 + (x - seg0) / (seg1 - seg0) * (e1 - e0)) : e0;
            n_out = eval_pdf_function(doc, funcs->u.arr.items[idx], &sub_in, 1, out, max_out, depth + 1);
        }
    } else if (ftype == 4 && fobj->type == PGB_OBJ_STREAM) {
        /* PostScript calculator function */
        double fdom[32] = {0}, frng[32] = {0};
        int dom_in = ni;
        if (dom && dom->type == PGB_OBJ_ARRAY && dom->u.arr.len >= 2) {
            dom_in = (int)(dom->u.arr.len / 2);
            if (dom_in > 16) dom_in = 16;
            for (int i = 0; i < dom_in * 2; i++) pgb_obj_as_num(dom->u.arr.items[i], &fdom[i]);
        }
        pgb_obj *rng = pgb_dict_get(fobj, "Range");
        int rng_out = max_out;
        if (rng && rng->type == PGB_OBJ_ARRAY && rng->u.arr.len >= 2) {
            rng_out = (int)(rng->u.arr.len / 2);
            if (rng_out > max_out) rng_out = max_out;
            if (rng_out > 16) rng_out = 16;
            for (int i = 0; i < rng_out * 2; i++) pgb_obj_as_num(rng->u.arr.items[i], &frng[i]);
        }
        uint8_t *code = NULL; size_t clen = 0;
        if (pgb_decode_stream(doc, fobj, 1, &code, &clen) == 0) {
            pgb_ps_func *ps = pgb_ps_compile(code, clen, dom_in, rng_out, fdom, frng);
            free(code);
            if (ps) {
                pgb_ps_eval_scalar(ps, cin, out);
                pgb_ps_free(ps);
                n_out = rng_out;
            }
        }
    } else if (ftype == 0 && fobj->type == PGB_OBJ_STREAM) {
        /* Sampled function (1D/multi-D nearest-linear lookup) */
        pgb_obj *sz_arr = pgb_dict_get(fobj, "Size");
        pgb_obj *rng = pgb_dict_get(fobj, "Range");
        int64_t bps = 8;
        pgb_obj_as_int(pgb_dict_get(fobj, "BitsPerSample"), &bps);
        if (sz_arr && sz_arr->type == PGB_OBJ_ARRAY && sz_arr->u.arr.len >= 1 &&
            rng && rng->type == PGB_OBJ_ARRAY && rng->u.arr.len >= 2 && (bps == 8 || bps == 16)) {
            int m = (int)sz_arr->u.arr.len;
            int n = (int)(rng->u.arr.len / 2);
            if (n > max_out) n = max_out;
            uint8_t *sdata = NULL; size_t slen = 0;
            if (pgb_decode_stream(doc, fobj, 1, &sdata, &slen) == 0) {
                size_t flat = 0, stride = 1;
                for (int i = 0; i < m; i++) {
                    int64_t szi = 1;
                    pgb_obj_as_int(sz_arr->u.arr.items[i], &szi);
                    if (szi < 1) szi = 1;
                    double d0 = 0.0, d1 = 1.0;
                    if (dom && dom->type == PGB_OBJ_ARRAY && (size_t)(i * 2 + 1) < dom->u.arr.len) {
                        pgb_obj_as_num(dom->u.arr.items[i * 2], &d0);
                        pgb_obj_as_num(dom->u.arr.items[i * 2 + 1], &d1);
                    }
                    double xi = (i < ni) ? cin[i] : d0;
                    double t = (d1 > d0) ? ((xi - d0) / (d1 - d0)) : 0.0;
                    t = pgb_clampd(t, 0.0, 1.0);
                    size_t idx = (size_t)llround(t * (double)(szi - 1));
                    if (idx >= (size_t)szi) idx = (size_t)(szi - 1);
                    flat += idx * stride;
                    stride *= (size_t)szi;
                }
                size_t b_per_s = (bps == 16) ? 2u : 1u;
                size_t base_off = flat * (size_t)n * b_per_s;
                double dmax = (bps == 16) ? 65535.0 : 255.0;
                for (int j = 0; j < n; j++) {
                    double r0 = 0.0, r1 = 1.0;
                    pgb_obj_as_num(rng->u.arr.items[j * 2], &r0);
                    pgb_obj_as_num(rng->u.arr.items[j * 2 + 1], &r1);
                    uint32_t sv = 0;
                    if (base_off + (size_t)(j + 1) * b_per_s <= slen) {
                        if (bps == 16) sv = ((uint32_t)sdata[base_off + j * 2] << 8) | sdata[base_off + j * 2 + 1];
                        else           sv = sdata[base_off + j];
                    }
                    out[j] = r0 + ((double)sv / dmax) * (r1 - r0);
                }
                free(sdata);
                n_out = n;
            }
        }
    }

    /* Clamp outputs to /Range if present */
    pgb_obj *rng = pgb_dict_get(fobj, "Range");
    if (rng && rng->type == PGB_OBJ_ARRAY) {
        for (int i = 0; i < n_out && (size_t)(i * 2 + 1) < rng->u.arr.len; i++) {
            double r0 = 0.0, r1 = 1.0;
            pgb_obj_as_num(rng->u.arr.items[i * 2], &r0);
            pgb_obj_as_num(rng->u.arr.items[i * 2 + 1], &r1);
            out[i] = pgb_clampd(out[i], r0, r1);
        }
    }

    if (owned) pgb_obj_free(fobj);
    return n_out;
}

static inline double lab_g(double x) {
    return (x >= 6.0 / 29.0) ? (x * x * x) : ((108.0 / 841.0) * (x - 4.0 / 29.0));
}

static inline double linear_to_srgb(double c) {
    if (c <= 0.0) return 0.0;
    if (c >= 1.0) return 1.0;
    return (c <= 0.0031308) ? (12.92 * c) : (1.055 * pow(c, 1.0 / 2.4) - 0.055);
}

static int cs_num_comps(pgb_doc *doc, const pgb_obj *cs_raw, int depth) {
    if (!cs_raw || depth > 4) return 3;
    bool owned = false;
    pgb_obj *cs = pgb_resolve(doc, (pgb_obj *)cs_raw, &owned);
    int nc = 3;
    if (cs) {
        if (cs->type == PGB_OBJ_NAME) {
            if (strcmp(cs->u.name, "DeviceGray") == 0 || strcmp(cs->u.name, "G") == 0 || strcmp(cs->u.name, "CalGray") == 0) nc = 1;
            else if (strcmp(cs->u.name, "DeviceCMYK") == 0 || strcmp(cs->u.name, "CMYK") == 0) nc = 4;
            else nc = 3;
        } else if (cs->type == PGB_OBJ_ARRAY && cs->u.arr.len >= 1 && cs->u.arr.items[0]->type == PGB_OBJ_NAME) {
            const char *t = cs->u.arr.items[0]->u.name;
            if (strcmp(t, "DeviceGray") == 0 || strcmp(t, "CalGray") == 0 || strcmp(t, "Separation") == 0 || strcmp(t, "Indexed") == 0 || strcmp(t, "I") == 0) nc = 1;
            else if (strcmp(t, "DeviceCMYK") == 0) nc = 4;
            else if (strcmp(t, "DeviceRGB") == 0 || strcmp(t, "CalRGB") == 0 || strcmp(t, "Lab") == 0) nc = 3;
            else if (strcmp(t, "DeviceN") == 0 && cs->u.arr.len >= 2) {
                bool no = false;
                pgb_obj *names = pgb_resolve(doc, cs->u.arr.items[1], &no);
                if (names && names->type == PGB_OBJ_ARRAY) nc = (int)names->u.arr.len;
                if (no) pgb_obj_free(names);
            } else if (strcmp(t, "ICCBased") == 0 && cs->u.arr.len >= 2) {
                bool io = false;
                pgb_obj *icc = pgb_resolve(doc, cs->u.arr.items[1], &io);
                int64_t n = 3;
                if (icc) pgb_obj_as_int(pgb_dict_get(icc, "N"), &n);
                nc = (int)n;
                if (io) pgb_obj_free(icc);
            }
        }
    }
    if (owned) pgb_obj_free(cs);
    return nc < 1 ? 1 : (nc > 16 ? 16 : nc);
}

static bool eval_cs_obj_rgb(pgb_doc *doc, const pgb_obj *cs_raw,
                            const double *comps, int n_comps,
                            float *or_, float *og_, float *ob_, int depth) {
    if (!cs_raw || depth > 4) return false;
    bool owned = false;
    pgb_obj *cs = pgb_resolve(doc, (pgb_obj *)cs_raw, &owned);
    if (!cs) return false;
    bool ok = false;

    if (cs->type == PGB_OBJ_NAME) {
        const char *nm = cs->u.name;
        if ((strcmp(nm, "DeviceRGB") == 0 || strcmp(nm, "RGB") == 0) && n_comps >= 3) {
            *or_ = (float)pgb_clampd(comps[0], 0.0, 1.0);
            *og_ = (float)pgb_clampd(comps[1], 0.0, 1.0);
            *ob_ = (float)pgb_clampd(comps[2], 0.0, 1.0);
            ok = true;
        } else if ((strcmp(nm, "DeviceGray") == 0 || strcmp(nm, "G") == 0) && n_comps >= 1) {
            float g = (float)pgb_clampd(comps[0], 0.0, 1.0);
            *or_ = *og_ = *ob_ = g;
            ok = true;
        } else if ((strcmp(nm, "DeviceCMYK") == 0 || strcmp(nm, "CMYK") == 0) && n_comps >= 4) {
            double c = comps[0], m = comps[1], y = comps[2], k = comps[3];
            *or_ = (float)pgb_clampd((1.0 - c) * (1.0 - k), 0.0, 1.0);
            *og_ = (float)pgb_clampd((1.0 - m) * (1.0 - k), 0.0, 1.0);
            *ob_ = (float)pgb_clampd((1.0 - y) * (1.0 - k), 0.0, 1.0);
            ok = true;
        }
    } else if (cs->type == PGB_OBJ_ARRAY && cs->u.arr.len >= 1 && cs->u.arr.items[0]->type == PGB_OBJ_NAME) {
        const char *tag = cs->u.arr.items[0]->u.name;
        if (strcmp(tag, "DeviceRGB") == 0 || strcmp(tag, "CalRGB") == 0) {
            if (n_comps >= 3) {
                *or_ = (float)pgb_clampd(comps[0], 0.0, 1.0);
                *og_ = (float)pgb_clampd(comps[1], 0.0, 1.0);
                *ob_ = (float)pgb_clampd(comps[2], 0.0, 1.0);
                ok = true;
            }
        } else if (strcmp(tag, "DeviceGray") == 0 || strcmp(tag, "CalGray") == 0) {
            if (n_comps >= 1) {
                float g = (float)pgb_clampd(comps[0], 0.0, 1.0);
                *or_ = *og_ = *ob_ = g;
                ok = true;
            }
        } else if (strcmp(tag, "DeviceCMYK") == 0) {
            if (n_comps >= 4) {
                double c = comps[0], m = comps[1], y = comps[2], k = comps[3];
                *or_ = (float)pgb_clampd((1.0 - c) * (1.0 - k), 0.0, 1.0);
                *og_ = (float)pgb_clampd((1.0 - m) * (1.0 - k), 0.0, 1.0);
                *ob_ = (float)pgb_clampd((1.0 - y) * (1.0 - k), 0.0, 1.0);
                ok = true;
            }
        } else if (strcmp(tag, "Lab") == 0 && cs->u.arr.len >= 2 && n_comps >= 3) {
            bool do_ = false;
            pgb_obj *dict = pgb_resolve(doc, cs->u.arr.items[1], &do_);
            double xw = 0.9505, yw = 1.0, zw = 1.089;
            double amin = -100.0, amax = 100.0, bmin = -100.0, bmax = 100.0;
            if (dict && dict->type == PGB_OBJ_DICT) {
                pgb_obj *wp = pgb_dict_get(dict, "WhitePoint");
                if (wp && wp->type == PGB_OBJ_ARRAY && wp->u.arr.len >= 3) {
                    pgb_obj_as_num(wp->u.arr.items[0], &xw);
                    pgb_obj_as_num(wp->u.arr.items[1], &yw);
                    pgb_obj_as_num(wp->u.arr.items[2], &zw);
                }
                pgb_obj *rg = pgb_dict_get(dict, "Range");
                if (rg && rg->type == PGB_OBJ_ARRAY && rg->u.arr.len >= 4) {
                    pgb_obj_as_num(rg->u.arr.items[0], &amin);
                    pgb_obj_as_num(rg->u.arr.items[1], &amax);
                    pgb_obj_as_num(rg->u.arr.items[2], &bmin);
                    pgb_obj_as_num(rg->u.arr.items[3], &bmax);
                }
            }
            if (do_) pgb_obj_free(dict);
            double L = pgb_clampd(comps[0], 0.0, 100.0);
            double a = pgb_clampd(comps[1], amin, amax);
            double b = pgb_clampd(comps[2], bmin, bmax);
            double M = (L + 16.0) / 116.0;
            double X = xw * lab_g(M + a / 500.0);
            double Y = yw * lab_g(M);
            double Z = zw * lab_g(M - b / 200.0);
            double rl =  3.2404542 * X - 1.5371385 * Y - 0.4985314 * Z;
            double gl = -0.9692660 * X + 1.8760108 * Y + 0.0415560 * Z;
            double bl =  0.0556434 * X - 0.2040259 * Y + 1.0572252 * Z;
            *or_ = (float)linear_to_srgb(rl);
            *og_ = (float)linear_to_srgb(gl);
            *ob_ = (float)linear_to_srgb(bl);
            ok = true;
        } else if ((strcmp(tag, "Separation") == 0 || strcmp(tag, "DeviceN") == 0) && cs->u.arr.len >= 4) {
            double alt_out[8] = {0};
            int n_alt = eval_pdf_function(doc, cs->u.arr.items[3], comps, n_comps, alt_out, 8, 0);
            if (n_alt > 0) {
                ok = eval_cs_obj_rgb(doc, cs->u.arr.items[2], alt_out, n_alt, or_, og_, ob_, depth + 1);
            }
        } else if ((strcmp(tag, "Indexed") == 0 || strcmp(tag, "I") == 0) && cs->u.arr.len >= 4 && n_comps >= 1) {
            int64_t hival = 255;
            pgb_obj_as_int(cs->u.arr.items[2], &hival);
            if (hival < 0) hival = 0;
            if (hival > 255) hival = 255;
            int idx = (int)llround(comps[0]);
            if (idx < 0) idx = 0;
            if (idx > (int)hival) idx = (int)hival;
            int base_nc = cs_num_comps(doc, cs->u.arr.items[1], depth + 1);
            bool lo = false;
            pgb_obj *lookup = pgb_resolve(doc, cs->u.arr.items[3], &lo);
            const uint8_t *lbytes = NULL;
            uint8_t *lalloc = NULL;
            size_t llen = 0;
            if (lookup && lookup->type == PGB_OBJ_STRING) {
                lbytes = lookup->u.str.bytes; llen = lookup->u.str.len;
            } else if (lookup && lookup->type == PGB_OBJ_STREAM) {
                if (pgb_decode_stream(doc, lookup, 1, &lalloc, &llen) == 0) lbytes = lalloc;
            }
            if (lbytes && (size_t)(idx + 1) * (size_t)base_nc <= llen) {
                double bc[8] = {0};
                for (int k = 0; k < base_nc && k < 8; k++) {
                    bc[k] = (double)lbytes[(size_t)idx * (size_t)base_nc + (size_t)k] / 255.0;
                }
                ok = eval_cs_obj_rgb(doc, cs->u.arr.items[1], bc, base_nc, or_, og_, ob_, depth + 1);
            }
            free(lalloc);
            if (lo) pgb_obj_free(lookup);
        } else if (strcmp(tag, "ICCBased") == 0 && cs->u.arr.len >= 2) {
            int nc = cs_num_comps(doc, cs, depth + 1);
            if (nc == 1 && n_comps >= 1) { *or_ = *og_ = *ob_ = (float)pgb_clampd(comps[0], 0.0, 1.0); ok = true; }
            else if (nc == 3 && n_comps >= 3) {
                *or_ = (float)pgb_clampd(comps[0], 0.0, 1.0);
                *og_ = (float)pgb_clampd(comps[1], 0.0, 1.0);
                *ob_ = (float)pgb_clampd(comps[2], 0.0, 1.0);
                ok = true;
            } else if (nc == 4 && n_comps >= 4) {
                double c = comps[0], m = comps[1], y = comps[2], k = comps[3];
                *or_ = (float)pgb_clampd((1.0 - c) * (1.0 - k), 0.0, 1.0);
                *og_ = (float)pgb_clampd((1.0 - m) * (1.0 - k), 0.0, 1.0);
                *ob_ = (float)pgb_clampd((1.0 - y) * (1.0 - k), 0.0, 1.0);
                ok = true;
            }
        }
    }

    if (owned) pgb_obj_free(cs);
    return ok;
}

static bool eval_named_cs_rgb(render_ctx *rc, const char *cs_name,
                              const double *comps, int n_comps,
                              float *or_, float *og_, float *ob_) {
    if (!cs_name || !cs_name[0]) return false;
    if (strcmp(cs_name, "DeviceRGB") == 0) {
        if (n_comps >= 3) {
            *or_ = (float)pgb_clampd(comps[0], 0.0, 1.0);
            *og_ = (float)pgb_clampd(comps[1], 0.0, 1.0);
            *ob_ = (float)pgb_clampd(comps[2], 0.0, 1.0);
            return true;
        }
        return false;
    }
    if (strcmp(cs_name, "DeviceGray") == 0) {
        if (n_comps >= 1) {
            *or_ = *og_ = *ob_ = (float)pgb_clampd(comps[0], 0.0, 1.0);
            return true;
        }
        return false;
    }
    if (strcmp(cs_name, "DeviceCMYK") == 0) {
        if (n_comps >= 4) {
            double c = comps[0], m = comps[1], y = comps[2], k = comps[3];
            *or_ = (float)pgb_clampd((1.0 - c) * (1.0 - k), 0.0, 1.0);
            *og_ = (float)pgb_clampd((1.0 - m) * (1.0 - k), 0.0, 1.0);
            *ob_ = (float)pgb_clampd((1.0 - y) * (1.0 - k), 0.0, 1.0);
            return true;
        }
        return false;
    }
    if (!rc->resources) return false;
    pgb_obj *csd = pgb_dict_get(rc->resources, "ColorSpace");
    bool cd_o = false;
    csd = pgb_resolve(rc->doc, csd, &cd_o);
    bool ok = false;
    if (csd && csd->type == PGB_OBJ_DICT) {
        pgb_obj *cso = pgb_dict_get(csd, cs_name);
        if (cso) ok = eval_cs_obj_rgb(rc->doc, cso, comps, n_comps, or_, og_, ob_, 0);
    }
    if (cd_o) pgb_obj_free(csd);
    return ok;
}

static int render_image_xobject(render_ctx *rc, const pgb_obj *img_obj) {
    int64_t iw = 0, ih = 0, bpc = 8;
    pgb_obj_as_int(pgb_dict_get(img_obj, "Width"), &iw);
    pgb_obj_as_int(pgb_dict_get(img_obj, "Height"), &ih);
    pgb_obj_as_int(pgb_dict_get(img_obj, "BitsPerComponent"), &bpc);
    pgb_obj *im_mask = pgb_dict_get(img_obj, "ImageMask");
    bool is_image_mask = (im_mask && im_mask->type == PGB_OBJ_BOOL && im_mask->u.b);
    if (is_image_mask) bpc = 1;
    if (iw <= 0 || ih <= 0 || iw > 100000 || ih > 100000 ||
        (bpc != 1 && bpc != 2 && bpc != 4 && bpc != 8)) return -1;

    int ncomp = is_image_mask ? 1 : 3;
    bool cs_simple = false;
    pgb_obj *cs_raw = pgb_dict_get(img_obj, "ColorSpace");
    bool cs_owned = false;
    pgb_obj *cs = is_image_mask ? NULL : pgb_resolve(rc->doc, cs_raw, &cs_owned);
    if (cs && cs->type == PGB_OBJ_NAME && rc->resources) {
        /* ColorSpace name might reference /Resources /ColorSpace */
        if (strcmp(cs->u.name, "DeviceRGB") != 0 && strcmp(cs->u.name, "DeviceGray") != 0 &&
            strcmp(cs->u.name, "DeviceCMYK") != 0) {
            bool cdo = false;
            pgb_obj *csd = pgb_resolve(rc->doc, pgb_dict_get(rc->resources, "ColorSpace"), &cdo);
            if (csd && csd->type == PGB_OBJ_DICT) {
                pgb_obj *lu = pgb_dict_get(csd, cs->u.name);
                if (lu) {
                    bool lo = false;
                    pgb_obj *res_cs = pgb_resolve(rc->doc, lu, &lo);
                    if (res_cs) {
                        if (cs_owned) pgb_obj_free(cs);
                        cs = res_cs;
                        cs_owned = lo;
                    }
                }
            }
            if (cdo) pgb_obj_free(csd);
        }
    }
    if (cs) {
        if (cs->type == PGB_OBJ_NAME) {
            if (strcmp(cs->u.name, "DeviceRGB") == 0) { ncomp = 3; cs_simple = true; }
            else if (strcmp(cs->u.name, "DeviceGray") == 0) { ncomp = 1; cs_simple = true; }
            else if (strcmp(cs->u.name, "DeviceCMYK") == 0) { ncomp = 4; }
        } else {
            ncomp = cs_num_comps(rc->doc, cs, 0);
        }
    }

    /* Certify identity /Decode array and read decode bounds */
    bool decode_identity = true;
    double dec_bounds[16];
    for (int i = 0; i < 8; i++) { dec_bounds[i * 2] = 0.0; dec_bounds[i * 2 + 1] = 1.0; }
    pgb_obj *dec_raw = pgb_dict_get(img_obj, "Decode");
    bool dec_owned = false;
    pgb_obj *dec_arr = pgb_resolve(rc->doc, dec_raw, &dec_owned);
    if (dec_arr) {
        if (dec_arr->type != PGB_OBJ_ARRAY || dec_arr->u.arr.len != (size_t)(2 * ncomp)) {
            decode_identity = false;
        } else {
            for (int i = 0; i < ncomp && i < 8; i++) {
                double d0 = 0.0, d1 = 1.0;
                if (!pgb_obj_as_num(dec_arr->u.arr.items[i * 2], &d0) ||
                    !pgb_obj_as_num(dec_arr->u.arr.items[i * 2 + 1], &d1)) {
                    decode_identity = false;
                } else {
                    dec_bounds[i * 2] = d0;
                    dec_bounds[i * 2 + 1] = d1;
                    if (fabs(d0 - 0.0) > 1e-6 || fabs(d1 - 1.0) > 1e-6) decode_identity = false;
                }
            }
        }
    }
    if (dec_owned) pgb_obj_free(dec_arr);

    bool has_img_mask = is_image_mask ||
                        pgb_dict_get(img_obj, "Mask") != NULL ||
                        pgb_dict_get(img_obj, "SMask") != NULL;

    gs_state *g = &rc->stk[rc->sp];
    pgb_mat ctm = g->ctm;

    /* Check if image fills the whole surface axis-aligned (strictly certified fast streaming giant image path!) */
    double x0, y0, x1, y1;
    pgb_mat_apply(ctm, 0.0, 0.0, &x0, &y0);
    pgb_mat_apply(ctm, 1.0, 1.0, &x1, &y1);
    bool axis_aligned = (fabs(ctm.b) < 1e-4 && fabs(ctm.c) < 1e-4);
    uint64_t total_px = (uint64_t)iw * (uint64_t)ih;

    if (bpc == 8 && cs_simple && decode_identity && !has_img_mask && axis_aligned && total_px >= 4000000ULL &&
        fabs(fmin(x0, x1)) < 1.5 && fabs(fmax(x0, x1) - rc->surf->w) < 1.5 &&
        fabs(fmin(y0, y1)) < 1.5 && fabs(fmax(y0, y1) - rc->surf->h) < 1.5) {
        if (cs_owned) pgb_obj_free(cs);
        int dw = rc->surf->w, dh = rc->surf->h;
        giant_img_ctx gi;
        memset(&gi, 0, sizeof(gi));
        gi.src_w = (int)iw;
        gi.src_h = (int)ih;
        gi.dst_w = dw;
        gi.dst_h = dh;
        gi.ncomp = ncomp;
        gi.src_row_bytes = (size_t)iw * (size_t)ncomp;
        gi.flip_y = (y1 > y0);
        gi.dst = rc->surf;
        gi.alpha = g->ca;
        gi.bm = g->bm;
        gi.smask = g->smask;
        for (int i = 0; i < PGB_GIANT_MAX_WORKERS; i++) gi.workers[i].cur_dy = -1;
        pthread_mutex_init(&gi.mu, NULL);

        gi.bin_x0 = (int *)malloc((size_t)dw * sizeof(int));
        gi.bin_x1 = (int *)malloc((size_t)dw * sizeof(int));
        for (int dx = 0; dx < dw; dx++) {
            int s0 = (int)(((uint64_t)dx * (uint64_t)iw) / (uint64_t)dw);
            int s1 = (int)(((uint64_t)(dx + 1) * (uint64_t)iw) / (uint64_t)dw);
            if (s1 <= s0) s1 = s0 + 1;
            if (s1 > (int)iw) s1 = (int)iw;
            gi.bin_x0[dx] = s0;
            gi.bin_x1[dx] = s1;
        }

        int pred = 1;
        if (pgb_stream_is_flate(img_obj, &pred, NULL, NULL, NULL) && pred <= 1) {
            if (rc->doc->fd >= 0) {
                pgb_inflate_zlib_parallel_stream_fd_par(rc->doc->fd, img_obj->u.stm.data_off,
                                                        img_obj->u.stm.data_len, rc->nthreads,
                                                        giant_img_par_cb, &gi);
            } else {
                const uint8_t *raw = rc->doc->map + img_obj->u.stm.data_off;
                pgb_inflate_zlib_parallel_stream_par(raw, img_obj->u.stm.data_len, rc->nthreads,
                                                     giant_img_par_cb, &gi);
            }
        } else {
            uint8_t *dec = NULL; size_t dlen = 0;
            if (pgb_decode_stream(rc->doc, img_obj, rc->nthreads, &dec, &dlen) == 0) {
                giant_img_par_cb(dec, dlen, 0, 0, &gi);
                free(dec);
            }
        }

        for (int wi = 0; wi < PGB_GIANT_MAX_WORKERS; wi++) {
            giant_flush_worker_to_slot(&gi, &gi.workers[wi]);
            free(gi.workers[wi].r); free(gi.workers[wi].g);
            free(gi.workers[wi].b); free(gi.workers[wi].c);
        }
        for (int si = 0; si < gi.slots_cap; si++) {
            if (gi.slots[si].dy >= 0) {
                giant_write_dst_row(&gi, gi.slots[si].dy,
                                    gi.slots[si].r, gi.slots[si].g,
                                    gi.slots[si].b, gi.slots[si].c);
            }
            free(gi.slots[si].r); free(gi.slots[si].g);
            free(gi.slots[si].b); free(gi.slots[si].c);
        }
        free(gi.slots);
        pthread_mutex_destroy(&gi.mu);
        free(gi.bin_x0); free(gi.bin_x1);
        return 0;
    }

    /* General small image & ImageMask path */
    if (total_px > 16777216ULL) { if (cs_owned) pgb_obj_free(cs); return -1; }
    uint8_t *dec = NULL; size_t dlen = 0;
    if (pgb_decode_stream(rc->doc, img_obj, rc->nthreads, &dec, &dlen) != 0) {
        if (cs_owned) pgb_obj_free(cs);
        return -1;
    }
    pgb_surface src = pgb_surface_create((int)iw, (int)ih, 0);
    if (!src.rgba) { free(dec); if (cs_owned) pgb_obj_free(cs); return -1; }

    if (is_image_mask) {
        size_t row_bytes = ((size_t)iw + 7u) / 8u;
        uint8_t fr = pgb_f2u8(g->fr), fg = pgb_f2u8(g->fg), fb = pgb_f2u8(g->fb);
        double d0 = dec_bounds[0], d1 = dec_bounds[1];
        for (int64_t y = 0; y < ih; y++) {
            size_t roff = (size_t)y * row_bytes;
            if (roff >= dlen) break;
            for (int64_t x = 0; x < iw; x++) {
                size_t bi = roff + (size_t)(x >> 3);
                if (bi >= dlen) break;
                int bit = (dec[bi] >> (7 - (x & 7))) & 1;
                double val = d0 + (double)bit * (d1 - d0);
                size_t pi = ((size_t)y * (size_t)iw + (size_t)x) * 4u;
                if (val < 0.5) {
                    src.rgba[pi + 0] = fr;
                    src.rgba[pi + 1] = fg;
                    src.rgba[pi + 2] = fb;
                    src.rgba[pi + 3] = 255;
                }
            }
        }
    } else if (bpc == 8 && cs_simple && decode_identity) {
        size_t npx = (size_t)iw * (size_t)ih;
        for (size_t i = 0; i < npx && i * (size_t)ncomp + (size_t)ncomp <= dlen; i++) {
            if (ncomp == 3) {
                src.rgba[i * 4 + 0] = dec[i * 3 + 0];
                src.rgba[i * 4 + 1] = dec[i * 3 + 1];
                src.rgba[i * 4 + 2] = dec[i * 3 + 2];
            } else {
                src.rgba[i * 4 + 0] = src.rgba[i * 4 + 1] = src.rgba[i * 4 + 2] = dec[i];
            }
            src.rgba[i * 4 + 3] = 255;
        }
    } else {
        /* General bpc (1/2/4/8) + arbitrary /Decode + arbitrary /ColorSpace */
        size_t row_bits = (size_t)iw * (size_t)ncomp * (size_t)bpc;
        size_t row_bytes = (row_bits + 7u) / 8u;
        uint32_t mask = (1u << bpc) - 1u;
        double inv_max = 1.0 / (double)mask;
        bool is_indexed = (cs && cs->type == PGB_OBJ_ARRAY && cs->u.arr.len >= 1 &&
                           cs->u.arr.items[0]->type == PGB_OBJ_NAME &&
                           (strcmp(cs->u.arr.items[0]->u.name, "Indexed") == 0 ||
                            strcmp(cs->u.arr.items[0]->u.name, "I") == 0));
        for (int64_t y = 0; y < ih; y++) {
            size_t roff = (size_t)y * row_bytes;
            if (roff >= dlen) break;
            for (int64_t x = 0; x < iw; x++) {
                double cv[8] = {0};
                for (int c = 0; c < ncomp && c < 8; c++) {
                    size_t bit_idx = ((size_t)x * (size_t)ncomp + (size_t)c) * (size_t)bpc;
                    size_t bi = roff + (bit_idx >> 3);
                    uint32_t raw = 0;
                    if (bi < dlen) {
                        int sh = 8 - (int)bpc - (int)(bit_idx & 7u);
                        raw = (dec[bi] >> sh) & mask;
                    }
                    if (is_indexed && decode_identity) {
                        cv[c] = (double)raw;
                    } else {
                        cv[c] = dec_bounds[c * 2] + ((double)raw * inv_max) * (dec_bounds[c * 2 + 1] - dec_bounds[c * 2]);
                    }
                }
                float r = 0, gr = 0, b = 0;
                if (cs) {
                    eval_cs_obj_rgb(rc->doc, cs, cv, ncomp, &r, &gr, &b, 0);
                } else if (ncomp == 1) {
                    r = gr = b = (float)pgb_clampd(cv[0], 0.0, 1.0);
                } else {
                    r = (float)pgb_clampd(cv[0], 0.0, 1.0);
                    gr = (float)pgb_clampd(cv[1], 0.0, 1.0);
                    b = (float)pgb_clampd(cv[2], 0.0, 1.0);
                }
                size_t pi = ((size_t)y * (size_t)iw + (size_t)x) * 4u;
                src.rgba[pi + 0] = pgb_f2u8(r);
                src.rgba[pi + 1] = pgb_f2u8(gr);
                src.rgba[pi + 2] = pgb_f2u8(b);
                src.rgba[pi + 3] = 255;
            }
        }
    }
    free(dec);
    if (cs_owned) pgb_obj_free(cs);

    /* Map src pixel (px, py) -> unit square (px/iw, 1 - py/ih) -> ctm */
    pgb_mat img_to_unit = { 1.0 / (double)iw, 0.0, 0.0, -1.0 / (double)ih, 0.0, 1.0 };
    pgb_mat src_to_dst = pgb_mat_mul(img_to_unit, ctm);
    pgb_composite_surface(rc->surf, &src, src_to_dst, g->ca, g->bm, g->smask, rc->nthreads);
    pgb_surface_free(&src);
    return 0;
}

/* ============================================================================
 * Shadings: Type 1 (Function-Based), Type 2 (Axial), Type 3 (Radial), Type 5 (Mesh)
 * ============================================================================ */
typedef struct pdf_func_t2 {
    double d0, d1;
    double c0[4], c1[4];
    double N;
    int n_out;
} pdf_func_t2;

static bool load_func_t2(pgb_doc *doc, pgb_obj *fobj, pdf_func_t2 *out) {
    bool owned = false;
    fobj = pgb_resolve(doc, fobj, &owned);
    if (!fobj) return false;
    int64_t ftype = 0;
    pgb_obj_as_int(pgb_dict_get(fobj, "FunctionType"), &ftype);
    if (ftype != 2) { if (owned) pgb_obj_free(fobj); return false; }
    out->d0 = 0.0; out->d1 = 1.0; out->N = 1.0; out->n_out = 1;
    out->c0[0] = 0.0; out->c1[0] = 1.0;
    pgb_obj *dom = pgb_dict_get(fobj, "Domain");
    if (dom && dom->type == PGB_OBJ_ARRAY && dom->u.arr.len >= 2) {
        pgb_obj_as_num(dom->u.arr.items[0], &out->d0);
        pgb_obj_as_num(dom->u.arr.items[1], &out->d1);
    }
    pgb_obj_as_num(pgb_dict_get(fobj, "N"), &out->N);
    pgb_obj *c0 = pgb_dict_get(fobj, "C0");
    if (c0 && c0->type == PGB_OBJ_ARRAY && c0->u.arr.len > 0) {
        out->n_out = (int)c0->u.arr.len;
        if (out->n_out > 4) out->n_out = 4;
        for (int i = 0; i < out->n_out; i++) pgb_obj_as_num(c0->u.arr.items[i], &out->c0[i]);
    }
    pgb_obj *c1 = pgb_dict_get(fobj, "C1");
    if (c1 && c1->type == PGB_OBJ_ARRAY) {
        for (int i = 0; i < out->n_out && i < (int)c1->u.arr.len; i++) pgb_obj_as_num(c1->u.arr.items[i], &out->c1[i]);
    }
    if (owned) pgb_obj_free(fobj);
    return true;
}

typedef struct radial_sh_ctx {
    pgb_surface *surf;
    pgb_mat inv_ctm;
    double x0, y0, r0, x1, y1, r1, dx, dy, dr, A;
    bool ext0, ext1, concentric;
    pdf_func_t2 f2;
    float ca;
    pgb_blend_mode bm;
    bool fast_opaque;
} radial_sh_ctx;

static void radial_sh_band_task(int tile_idx, int wid, void *v) {
    (void)wid;
    radial_sh_ctx *c = (radial_sh_ctx *)v;
    int rows = 16;
    int ty0 = tile_idx * rows;
    int ty1 = ty0 + rows;
    if (ty1 > c->surf->h) ty1 = c->surf->h;
    int W = c->surf->w;
    bool n_is_15 = (fabs(c->f2.N - 1.5) < 1e-9);
    bool n_is_1  = (fabs(c->f2.N - 1.0) < 1e-9);
    pgb_mat m = c->inv_ctm;
    double inv_dr = c->concentric ? (1.0 / c->dr) : 0.0;

    for (int y = ty0; y < ty1; y++) {
        uint8_t *drow = c->surf->rgba + (size_t)y * (size_t)W * 4u;
        const uint8_t *crow = c->surf->clip ? (c->surf->clip + (size_t)y * (size_t)W) : NULL;
        double py = (double)y + 0.5;
        double bx = m.c * py + m.e + m.a * 0.5;
        double by = m.d * py + m.f + m.b * 0.5;
        for (int x = 0; x < W; x++, bx += m.a, by += m.b) {
            double ox = bx - c->x0, oy = by - c->y0;
            double t = -1.0;
            bool valid = false;
            if (c->concentric) {
                double d = sqrt(ox * ox + oy * oy);
                t = (d - c->r0) * inv_dr;
                valid = true;
            } else {
                double B = 2.0 * (ox * c->dx + oy * c->dy + c->r0 * c->dr);
                double C = ox * ox + oy * oy - c->r0 * c->r0;
                double disc = B * B - 4.0 * c->A * C;
                if (disc >= 0.0) {
                    double sd = sqrt(disc);
                    double t_hi = fabs(c->A) > 1e-12 ? ((B + sd) / (2.0 * c->A)) : (C / (B + 1e-12));
                    double t_lo = fabs(c->A) > 1e-12 ? ((B - sd) / (2.0 * c->A)) : t_hi;
                    if (t_hi < t_lo) { double tmp = t_hi; t_hi = t_lo; t_lo = tmp; }
                    if (c->r0 + t_hi * c->dr >= 0.0 && ((t_hi >= 0.0 && t_hi <= 1.0) || (t_hi > 1.0 && c->ext1) || (t_hi < 0.0 && c->ext0))) {
                        t = t_hi; valid = true;
                    } else if (c->r0 + t_lo * c->dr >= 0.0 && ((t_lo >= 0.0 && t_lo <= 1.0) || (t_lo > 1.0 && c->ext1) || (t_lo < 0.0 && c->ext0))) {
                        t = t_lo; valid = true;
                    }
                }
            }
            if (!valid) continue;
            if (t < 0.0) { if (!c->ext0) continue; t = 0.0; }
            if (t > 1.0) { if (!c->ext1) continue; t = 1.0; }
            double s = n_is_1 ? t : (n_is_15 ? (t * sqrt(t)) : pow(t, c->f2.N));
            float r = (float)(c->f2.c0[0] + s * (c->f2.c1[0] - c->f2.c0[0]));
            float gr = c->f2.n_out >= 3 ? (float)(c->f2.c0[1] + s * (c->f2.c1[1] - c->f2.c0[1])) : r;
            float b = c->f2.n_out >= 3 ? (float)(c->f2.c0[2] + s * (c->f2.c1[2] - c->f2.c0[2])) : r;
            if (c->fast_opaque) {
                drow[x * 4 + 0] = pgb_f2u8(r);
                drow[x * 4 + 1] = pgb_f2u8(gr);
                drow[x * 4 + 2] = pgb_f2u8(b);
                drow[x * 4 + 3] = 255;
            } else {
                float eff = c->ca;
                if (crow) eff *= crow[x] * (1.0f / 255.0f);
                uint8_t sa = pgb_f2u8(eff);
                if (sa > 0) {
                    pgb_composite_pixel_premul(drow + x * 4,
                                               pgb_f2u8(r * eff), pgb_f2u8(gr * eff),
                                               pgb_f2u8(b * eff), sa, c->bm);
                }
            }
        }
    }
}

typedef struct axial_sh_ctx {
    pgb_surface *surf;
    pgb_mat inv_ctm;
    double x0, y0, dx, dy, inv_len2;
    double dom0, dom1;
    bool ext0, ext1;
    pdf_func_t2 f2;
    float ca;
    pgb_blend_mode bm;
    const uint8_t *smask;
    bool fast_opaque;
} axial_sh_ctx;

static void axial_sh_band_task(int tile_idx, int wid, void *v) {
    (void)wid;
    axial_sh_ctx *c = (axial_sh_ctx *)v;
    int rows = 16;
    int ty0 = tile_idx * rows;
    int ty1 = ty0 + rows;
    if (ty1 > c->surf->h) ty1 = c->surf->h;
    int W = c->surf->w;
    bool n_is_1 = (fabs(c->f2.N - 1.0) < 1e-9);
    pgb_mat m = c->inv_ctm;
    double fdom_span = c->f2.d1 - c->f2.d0;

    for (int y = ty0; y < ty1; y++) {
        uint8_t *drow = c->surf->rgba + (size_t)y * (size_t)W * 4u;
        const uint8_t *crow = c->surf->clip ? (c->surf->clip + (size_t)y * (size_t)W) : NULL;
        const uint8_t *srow = c->smask ? (c->smask + (size_t)y * (size_t)W) : NULL;
        double py = (double)y + 0.5;
        double bx = m.c * py + m.e + m.a * 0.5;
        double by = m.d * py + m.f + m.b * 0.5;
        for (int x = 0; x < W; x++, bx += m.a, by += m.b) {
            double u = ((bx - c->x0) * c->dx + (by - c->y0) * c->dy) * c->inv_len2;
            if (u < 0.0) { if (!c->ext0) continue; u = 0.0; }
            else if (u > 1.0) { if (!c->ext1) continue; u = 1.0; }
            double t = c->dom0 + u * (c->dom1 - c->dom0);
            double fn_t = (fdom_span > 1e-12) ? pgb_clampd((t - c->f2.d0) / fdom_span, 0.0, 1.0) : 0.0;
            double s = n_is_1 ? fn_t : pow(fn_t, c->f2.N);
            float r = (float)(c->f2.c0[0] + s * (c->f2.c1[0] - c->f2.c0[0]));
            float gr = c->f2.n_out >= 3 ? (float)(c->f2.c0[1] + s * (c->f2.c1[1] - c->f2.c0[1])) : r;
            float b = c->f2.n_out >= 3 ? (float)(c->f2.c0[2] + s * (c->f2.c1[2] - c->f2.c0[2])) : r;
            if (c->fast_opaque) {
                drow[x * 4 + 0] = pgb_f2u8(r);
                drow[x * 4 + 1] = pgb_f2u8(gr);
                drow[x * 4 + 2] = pgb_f2u8(b);
                drow[x * 4 + 3] = 255;
            } else {
                float eff = c->ca;
                if (crow) eff *= crow[x] * (1.0f / 255.0f);
                if (srow) eff *= srow[x] * (1.0f / 255.0f);
                uint8_t sa = pgb_f2u8(eff);
                if (sa > 0) {
                    pgb_composite_pixel_premul(drow + x * 4,
                                               pgb_f2u8(r * eff), pgb_f2u8(gr * eff),
                                               pgb_f2u8(b * eff), sa, c->bm);
                }
            }
        }
    }
}

static int render_shading_obj(render_ctx *rc, const pgb_obj *sh, int sh_num, pgb_mat sh_ctm) {
    if (!sh) return -1;
    gs_state *g = &rc->stk[rc->sp];
    int64_t sh_type = 0;
    pgb_obj_as_int(pgb_dict_get(sh, "ShadingType"), &sh_type);

    int res_rc = 0;
    if (sh_type == 5) {
        res_rc = pgb_render_shading_mesh(rc->doc, sh, sh_num, sh_ctm, rc->surf,
                                         g->ca, g->bm, g->smask, rc->nthreads);
    } else if (sh_type == 4) {
        res_rc = pgb_render_shading_type4(rc->doc, sh, sh_ctm, rc->surf,
                                          g->ca, g->bm, g->smask, rc->nthreads);
    } else if (sh_type == 6 || sh_type == 7) {
        res_rc = pgb_render_shading_type67(rc->doc, sh, (int)sh_type, sh_ctm, rc->surf,
                                           g->ca, g->bm, g->smask, rc->nthreads);
    } else if (sh_type == 1) {
        /* Type 1 Function-Based Shading (used in fractal leaf & oraculo!) */
        double dom[4] = { 0, 1, 0, 1 };
        pgb_obj *da = pgb_dict_get(sh, "Domain");
        if (da && da->type == PGB_OBJ_ARRAY && da->u.arr.len >= 4) {
            for (int i = 0; i < 4; i++) pgb_obj_as_num(da->u.arr.items[i], &dom[i]);
        }
        pgb_mat smat = pgb_mat_ident();
        pgb_obj *ma = pgb_dict_get(sh, "Matrix");
        if (ma && ma->type == PGB_OBJ_ARRAY && ma->u.arr.len >= 6) {
            pgb_obj_as_num(ma->u.arr.items[0], &smat.a);
            pgb_obj_as_num(ma->u.arr.items[1], &smat.b);
            pgb_obj_as_num(ma->u.arr.items[2], &smat.c);
            pgb_obj_as_num(ma->u.arr.items[3], &smat.d);
            pgb_obj_as_num(ma->u.arr.items[4], &smat.e);
            pgb_obj_as_num(ma->u.arr.items[5], &smat.f);
        }
        pgb_mat dom_to_dev = pgb_mat_mul(smat, sh_ctm);
        pgb_mat dev_to_dom;
        if (pgb_mat_invert(dom_to_dev, &dev_to_dom)) {
            pgb_obj *fobj = pgb_dict_get(sh, "Function");
            bool f_owned = false;
            fobj = pgb_resolve(rc->doc, fobj, &f_owned);
            if (fobj && fobj->type == PGB_OBJ_STREAM) {
                int64_t ftype = 0;
                pgb_obj_as_int(pgb_dict_get(fobj, "FunctionType"), &ftype);
                if (ftype == 4) {
                    double fdom[4] = { dom[0], dom[1], dom[2], dom[3] };
                    double frng[6] = { 0, 1, 0, 1, 0, 1 };
                    pgb_obj *fd = pgb_dict_get(fobj, "Domain");
                    if (fd && fd->type == PGB_OBJ_ARRAY && fd->u.arr.len >= 4) {
                        for (int i = 0; i < 4; i++) pgb_obj_as_num(fd->u.arr.items[i], &fdom[i]);
                    }
                    pgb_obj *fr = pgb_dict_get(fobj, "Range");
                    int n_out = 3;
                    if (fr && fr->type == PGB_OBJ_ARRAY && fr->u.arr.len >= 2) {
                        n_out = (int)(fr->u.arr.len / 2);
                        if (n_out > 4) n_out = 4;
                        for (int i = 0; i < n_out * 2; i++) pgb_obj_as_num(fr->u.arr.items[i], &frng[i]);
                    }
                    uint8_t *code = NULL; size_t clen = 0;
                    if (pgb_decode_stream(rc->doc, fobj, 1, &code, &clen) == 0) {
                        pgb_ps_func *ps = pgb_ps_compile(code, clen, 2, n_out, fdom, frng);
                        free(code);
                        if (ps) {
                            bool direct = (g->bm == PGB_BM_NORMAL && g->ca >= 0.999 &&
                                           !rc->surf->clip && !g->smask);
                            if (direct) {
                                pgb_ps_eval_grid_2d_rgb(ps, 0, 0, 0, 0, rc->surf->w, rc->surf->h,
                                                        rc->nthreads, rc->surf->rgba, dom,
                                                        dev_to_dom, 1.0, 1.0);
                            } else {
                                pgb_surface tmp = pgb_surface_create(rc->surf->w, rc->surf->h, 0);
                                pgb_ps_eval_grid_2d_rgb(ps, 0, 0, 0, 0, tmp.w, tmp.h,
                                                        rc->nthreads, tmp.rgba, dom,
                                                        dev_to_dom, 1.0, 1.0);
                                pgb_composite_surface(rc->surf, &tmp, pgb_mat_ident(),
                                                      g->ca, g->bm, g->smask, rc->nthreads);
                                pgb_surface_free(&tmp);
                            }
                            pgb_ps_free(ps);
                        }
                    }
                }
            }
            if (f_owned) pgb_obj_free(fobj);
        }
    } else if (sh_type == 2) {
        /* Type 2 Axial Shading */
        double coords[4] = {0, 0, 1, 0};
        pgb_obj *ca = pgb_dict_get(sh, "Coords");
        if (ca && ca->type == PGB_OBJ_ARRAY && ca->u.arr.len >= 4) {
            for (int i = 0; i < 4; i++) pgb_obj_as_num(ca->u.arr.items[i], &coords[i]);
        }
        double dom[2] = { 0.0, 1.0 };
        pgb_obj *da = pgb_dict_get(sh, "Domain");
        if (da && da->type == PGB_OBJ_ARRAY && da->u.arr.len >= 2) {
            pgb_obj_as_num(da->u.arr.items[0], &dom[0]);
            pgb_obj_as_num(da->u.arr.items[1], &dom[1]);
        }
        bool ext0 = false, ext1 = false;
        pgb_obj *ea = pgb_dict_get(sh, "Extend");
        if (ea && ea->type == PGB_OBJ_ARRAY && ea->u.arr.len >= 2) {
            if (ea->u.arr.items[0]->type == PGB_OBJ_BOOL) ext0 = ea->u.arr.items[0]->u.b;
            if (ea->u.arr.items[1]->type == PGB_OBJ_BOOL) ext1 = ea->u.arr.items[1]->u.b;
        }
        double dx = coords[2] - coords[0], dy = coords[3] - coords[1];
        double len2 = dx * dx + dy * dy;
        pgb_mat inv_ctm;
        if (len2 > 1e-18 && pgb_mat_invert(sh_ctm, &inv_ctm)) {
            pgb_obj *fn_obj = pgb_dict_get(sh, "Function");
            pdf_func_t2 f2;
            if (load_func_t2(rc->doc, fn_obj, &f2)) {
                axial_sh_ctx actx = {
                    rc->surf, inv_ctm, coords[0], coords[1], dx, dy, 1.0 / len2,
                    dom[0], dom[1], ext0, ext1, f2, g->ca, g->bm, g->smask,
                    (g->bm == PGB_BM_NORMAL && g->ca >= 0.999f && !rc->surf->clip && !g->smask)
                };
                int ntasks = (rc->surf->h + 15) / 16;
                if (ntasks <= 1 || (size_t)rc->surf->w * (size_t)rc->surf->h < 16384) {
                    for (int i = 0; i < ntasks; i++) axial_sh_band_task(i, 0, &actx);
                } else {
                    pgb_parallel_for(ntasks, rc->nthreads, axial_sh_band_task, &actx);
                }
            } else if (fn_obj) {
                /* General Function (Type 0/3/4) axial fallback using 256-entry LUT */
                uint8_t lut[257][3];
                pgb_obj *cs_obj = pgb_dict_get(sh, "ColorSpace");
                for (int i = 0; i <= 256; i++) {
                    double t = dom[0] + ((double)i / 256.0) * (dom[1] - dom[0]);
                    double fout[8] = {0};
                    int no = eval_pdf_function(rc->doc, fn_obj, &t, 1, fout, 8, 0);
                    float r = 0, gr = 0, b = 0;
                    if (no > 0) {
                        if (!cs_obj || !eval_cs_obj_rgb(rc->doc, cs_obj, fout, no, &r, &gr, &b, 0)) {
                            r = (float)pgb_clampd(fout[0], 0.0, 1.0);
                            gr = no >= 3 ? (float)pgb_clampd(fout[1], 0.0, 1.0) : r;
                            b = no >= 3 ? (float)pgb_clampd(fout[2], 0.0, 1.0) : r;
                        }
                    }
                    lut[i][0] = pgb_f2u8(r); lut[i][1] = pgb_f2u8(gr); lut[i][2] = pgb_f2u8(b);
                }
                int W = rc->surf->w, H = rc->surf->h;
                double inv_l2 = 1.0 / len2;
                for (int y = 0; y < H; y++) {
                    uint8_t *drow = rc->surf->rgba + (size_t)y * (size_t)W * 4u;
                    const uint8_t *crow = rc->surf->clip ? (rc->surf->clip + (size_t)y * (size_t)W) : NULL;
                    const uint8_t *srow = g->smask ? (g->smask + (size_t)y * (size_t)W) : NULL;
                    double py = (double)y + 0.5;
                    double bx = inv_ctm.c * py + inv_ctm.e + inv_ctm.a * 0.5;
                    double by = inv_ctm.d * py + inv_ctm.f + inv_ctm.b * 0.5;
                    for (int x = 0; x < W; x++, bx += inv_ctm.a, by += inv_ctm.b) {
                        double u = ((bx - coords[0]) * dx + (by - coords[1]) * dy) * inv_l2;
                        if (u < 0.0) { if (!ext0) continue; u = 0.0; }
                        else if (u > 1.0) { if (!ext1) continue; u = 1.0; }
                        int idx = (int)llround(u * 256.0);
                        if (idx < 0) idx = 0; else if (idx > 256) idx = 256;
                        float eff = g->ca;
                        if (crow) eff *= crow[x] * (1.0f / 255.0f);
                        if (srow) eff *= srow[x] * (1.0f / 255.0f);
                        uint8_t sa = pgb_f2u8(eff);
                        if (sa == 255 && g->bm == PGB_BM_NORMAL) {
                            drow[x * 4 + 0] = lut[idx][0];
                            drow[x * 4 + 1] = lut[idx][1];
                            drow[x * 4 + 2] = lut[idx][2];
                            drow[x * 4 + 3] = 255;
                        } else if (sa > 0) {
                            pgb_composite_pixel_premul(drow + x * 4,
                                (uint8_t)((lut[idx][0] * sa + 127u) / 255u),
                                (uint8_t)((lut[idx][1] * sa + 127u) / 255u),
                                (uint8_t)((lut[idx][2] * sa + 127u) / 255u), sa, g->bm);
                        }
                    }
                }
            }
        }
    } else if (sh_type == 3) {
        /* Type 3 Radial Shading (used in fractal's radial Luminosity SMask!) */
        double coords[6] = {0};
        pgb_obj *ca = pgb_dict_get(sh, "Coords");
        if (ca && ca->type == PGB_OBJ_ARRAY && ca->u.arr.len >= 6) {
            for (int i = 0; i < 6; i++) pgb_obj_as_num(ca->u.arr.items[i], &coords[i]);
        }
        bool ext0 = false, ext1 = false;
        pgb_obj *ea = pgb_dict_get(sh, "Extend");
        if (ea && ea->type == PGB_OBJ_ARRAY && ea->u.arr.len >= 2) {
            if (ea->u.arr.items[0]->type == PGB_OBJ_BOOL) ext0 = ea->u.arr.items[0]->u.b;
            if (ea->u.arr.items[1]->type == PGB_OBJ_BOOL) ext1 = ea->u.arr.items[1]->u.b;
        }
        pdf_func_t2 f2;
        pgb_mat inv_ctm;
        if (load_func_t2(rc->doc, pgb_dict_get(sh, "Function"), &f2) && pgb_mat_invert(sh_ctm, &inv_ctm)) {
            double dx = coords[3] - coords[0], dy = coords[4] - coords[1], dr = coords[5] - coords[2];
            radial_sh_ctx rctx = {
                rc->surf, inv_ctm,
                coords[0], coords[1], coords[2], coords[3], coords[4], coords[5],
                dx, dy, dr, dx * dx + dy * dy - dr * dr,
                ext0, ext1, (fabs(dx) < 1e-9 && fabs(dy) < 1e-9 && fabs(dr) > 1e-9),
                f2, g->ca, g->bm, (g->bm == PGB_BM_NORMAL && g->ca >= 0.999f && !rc->surf->clip && !g->smask)
            };
            int ntasks = (rc->surf->h + 15) / 16;
            if (ntasks <= 1 || (size_t)rc->surf->w * (size_t)rc->surf->h < 16384) {
                for (int i = 0; i < ntasks; i++) radial_sh_band_task(i, 0, &rctx);
            } else {
                pgb_parallel_for(ntasks, rc->nthreads, radial_sh_band_task, &rctx);
            }
        }
    }
    return res_rc;
}

static int render_shading(render_ctx *rc, const char *sh_name) {
    if (!rc->resources) return -1;
    pgb_obj *sh_dict = pgb_dict_get(rc->resources, "Shading");
    bool sd_owned = false;
    sh_dict = pgb_resolve(rc->doc, sh_dict, &sd_owned);
    if (!sh_dict) return -1;
    pgb_obj *sh_ref = pgb_dict_get(sh_dict, sh_name);
    int sh_num = (sh_ref && sh_ref->type == PGB_OBJ_REF) ? sh_ref->u.ref.num : 0;
    bool sh_owned = false;
    pgb_obj *sh = pgb_resolve(rc->doc, sh_ref, &sh_owned);
    int res_rc = -1;
    if (sh) {
        res_rc = render_shading_obj(rc, sh, sh_num, rc->stk[rc->sp].ctm);
    }
    if (sh_owned) pgb_obj_free(sh);
    if (sd_owned) pgb_obj_free(sh_dict);
    return res_rc;
}

/* ============================================================================
 * ExtGState & SoftMask (/ca, /CA, /BM, /SMask)
 * ============================================================================ */
static void apply_extgstate(render_ctx *rc, const char *gs_name) {
    if (!rc->resources) return;
    pgb_obj *gsd = pgb_dict_get(rc->resources, "ExtGState");
    bool gd_owned = false;
    gsd = pgb_resolve(rc->doc, gsd, &gd_owned);
    if (!gsd) return;
    pgb_obj *gs = pgb_dict_get(gsd, gs_name);
    bool g_owned = false;
    gs = pgb_resolve(rc->doc, gs, &g_owned);
    if (gs && gs->type == PGB_OBJ_DICT) {
        gs_state *st = &rc->stk[rc->sp];
        double v;
        if (pgb_obj_as_num(pgb_dict_get(gs, "ca"), &v)) st->ca = (float)pgb_clampd(v, 0.0, 1.0);
        if (pgb_obj_as_num(pgb_dict_get(gs, "CA"), &v)) st->CA = (float)pgb_clampd(v, 0.0, 1.0);
        pgb_obj *bm = pgb_dict_get(gs, "BM");
        if (bm && bm->type == PGB_OBJ_NAME) st->bm = pgb_parse_blend_mode(bm->u.name);
        else if (bm && bm->type == PGB_OBJ_ARRAY && bm->u.arr.len > 0 && bm->u.arr.items[0]->type == PGB_OBJ_NAME) {
            st->bm = pgb_parse_blend_mode(bm->u.arr.items[0]->u.name);
        }

        pgb_obj *sm = pgb_dict_get(gs, "SMask");
        if (sm) {
            bool sm_owned = false;
            sm = pgb_resolve(rc->doc, sm, &sm_owned);
            if (sm && sm->type == PGB_OBJ_NAME && strcmp(sm->u.name, "None") == 0) {
                if (st->smask_owned) free(st->smask);
                st->smask = NULL; st->smask_owned = false;
            } else if (sm && sm->type == PGB_OBJ_DICT) {
                pgb_obj *sub = pgb_dict_get(sm, "S");
                bool is_lum = (sub && sub->type == PGB_OBJ_NAME && strcmp(sub->u.name, "Luminosity") == 0);
                pgb_obj *gref = pgb_dict_get(sm, "G");
                int gnum = (gref && gref->type == PGB_OBJ_REF) ? gref->u.ref.num : 0;
                bool gr_owned = false;
                pgb_obj *gform = pgb_resolve(rc->doc, gref, &gr_owned);
                if (gform && gform->type == PGB_OBJ_STREAM) {
                    int W = rc->surf->w, H = rc->surf->h;
                    size_t npx = (size_t)W * (size_t)H;
                    /* Check doc->smask_cache first! Zero-copy borrow -> zero malloc/memcpy/free! */
                    uint8_t *cached_m = NULL;
                    if (gnum > 0) {
                        for (int ci = 0; ci < rc->doc->smask_cache_len; ci++) {
                            pgb_smask_cache_entry *se = &rc->doc->smask_cache[ci];
                            if (se->obj_num == gnum && se->w == W && se->h == H &&
                                se->is_lum == is_lum && render_mat_eq(se->ctm, st->ctm)) {
                                cached_m = se->mask;
                                break;
                            }
                        }
                    }
                    if (st->smask_owned) free(st->smask);
                    st->smask = NULL; st->smask_owned = false;
                    if (cached_m) {
                        st->smask = cached_m;
                        st->smask_owned = false;
                    } else {
                        uint8_t *mbuf = (uint8_t *)malloc(npx);
                        if (mbuf) {
                            pgb_surface msurf = pgb_surface_create(W, H, is_lum ? 0x000000FFu : 0x00000000u);
                            pgb_render_form_xobject(rc->doc, gnum, gform, st->ctm, &msurf,
                                                    1.0, PGB_BM_NORMAL, NULL, rc->nthreads, rc->depth + 1);
                            for (size_t i = 0; i < npx; i++) {
                                if (is_lum) {
                                    uint32_t r = msurf.rgba[i * 4 + 0];
                                    uint32_t gr = msurf.rgba[i * 4 + 1];
                                    uint32_t b = msurf.rgba[i * 4 + 2];
                                    mbuf[i] = (uint8_t)((77u * r + 151u * gr + 28u * b + 128u) >> 8);
                                } else {
                                    mbuf[i] = msurf.rgba[i * 4 + 3];
                                }
                            }
                            pgb_surface_free(&msurf);
                            if (gnum > 0 && rc->doc->smask_cache_len < PGB_SMASK_CACHE_MAX) {
                                rc->doc->smask_cache[rc->doc->smask_cache_len++] = (pgb_smask_cache_entry){
                                    gnum, W, H, is_lum, st->ctm, mbuf
                                };
                                st->smask = mbuf;
                                st->smask_owned = false;
                            } else {
                                st->smask = mbuf;
                                st->smask_owned = true;
                            }
                        }
                    }
                }
                if (gr_owned) pgb_obj_free(gform);
            }
            if (sm_owned) pgb_obj_free(sm);
        }
    }
    if (g_owned) pgb_obj_free(gs);
    if (gd_owned) pgb_obj_free(gsd);
}

/* ============================================================================
 * Projected-Size Form XObject Cache (turns 48.8M fractal rosettes into 12 draws!)
 * ============================================================================ */
static int quantize_res_bucket(double px, int max_dim) {
    /* Quantize projected size * 1.05 to clean power-of-2 buckets so level 10 = 512, level 9 = 256, etc.! */
    int target = (int)ceil(px * 1.05);
    if (target < 48) target = 48;
    if (target > max_dim) target = max_dim;
    if (target <= 64) return 64;
    if (target <= 96) return 96;
    if (target <= 128) return 128;
    if (target <= 192) return 192;
    if (target <= 256) return 256;
    if (target <= 384) return 384;
    if (target <= 512) return 512;
    if (target <= 768) return 768;
    return max_dim;
}

static void exec_content_bytes(render_ctx *rc, const uint8_t *buf, size_t len, bool is_final);

int pgb_render_form_xobject(pgb_doc *doc, int form_obj_num, const pgb_obj *form_obj,
                            pgb_mat ctm, pgb_surface *dst,
                            double alpha, pgb_blend_mode bm, const uint8_t *smask,
                            int nthreads, int depth) {
    if (!form_obj || form_obj->type != PGB_OBJ_STREAM || depth > 32) return -1;

    double bbox[4] = { 0, 0, 1000, 1000 };
    pgb_obj *bb = pgb_dict_get(form_obj, "BBox");
    if (bb && bb->type == PGB_OBJ_ARRAY && bb->u.arr.len >= 4) {
        for (int i = 0; i < 4; i++) pgb_obj_as_num(bb->u.arr.items[i], &bbox[i]);
    }
    pgb_mat fmat = pgb_mat_ident();
    pgb_obj *ma = pgb_dict_get(form_obj, "Matrix");
    if (ma && ma->type == PGB_OBJ_ARRAY && ma->u.arr.len >= 6) {
        pgb_obj_as_num(ma->u.arr.items[0], &fmat.a);
        pgb_obj_as_num(ma->u.arr.items[1], &fmat.b);
        pgb_obj_as_num(ma->u.arr.items[2], &fmat.c);
        pgb_obj_as_num(ma->u.arr.items[3], &fmat.d);
        pgb_obj_as_num(ma->u.arr.items[4], &fmat.e);
        pgb_obj_as_num(ma->u.arr.items[5], &fmat.f);
    }

    pgb_mat full_ctm = pgb_mat_mul(fmat, ctm);
    double bw = fabs(bbox[2] - bbox[0]);
    double bh = fabs(bbox[3] - bbox[1]);
    if (bw <= 1e-9 || bh <= 1e-9) return 0;

    /* Check projected pixel dimensions of this Form XObject! */
    double proj_w = hypot(full_ctm.a * bw, full_ctm.b * bw);
    double proj_h = hypot(full_ctm.c * bh, full_ctm.d * bh);
    if (proj_w < 0.05 && proj_h < 0.05) return 0;

    /* Check if this Form is an isolated transparency group OR has a cacheable /Group /BBox.
     * Note: caching isolated transparency groups (and leaf forms inside them) by (form_obj_num, cw, ch)
     * is 100% general and turns O(b^d) Form XObject DAGs into O(d)! */
    pgb_obj *grp = pgb_dict_get(form_obj, "Group");
    bool is_group = (grp != NULL);

    /* Check if Form BBox covers the entire destination (safe for direct zero-copy render!) */
    double bminx = 1e30, bminy = 1e30, bmaxx = -1e30, bmaxy = -1e30;
    for (int ci = 0; ci < 4; ci++) {
        double cx = (ci & 1) ? bbox[2] : bbox[0];
        double cy = (ci & 2) ? bbox[3] : bbox[1];
        double dx, dy;
        pgb_mat_apply(full_ctm, cx, cy, &dx, &dy);
        if (dx < bminx) bminx = dx;
        if (dx > bmaxx) bmaxx = dx;
        if (dy < bminy) bminy = dy;
        if (dy > bmaxy) bmaxy = dy;
    }
    bool bbox_covers_dst = (bminx <= 0.5 && bminy <= 0.5 &&
                            bmaxx >= (double)dst->w - 0.5 && bmaxy >= (double)dst->h - 0.5);

    /* Cache shared Form XObjects across multi-page documents at moderate resolution (<= 2M px,
     * e.g. pergamino 1000px scroll!). At cold high-resolution zoom (> 2M px, e.g. 4000px = 45 MB),
     * render directly onto dst when uncached & full-BBox — zero 45 MB alloc/clear/composite! */
    bool already_cached_1to1 = false;
    if (form_obj_num > 0) {
        for (int i = 0; i < doc->tex_cache_len; i++) {
            pgb_tex_cache_entry *e = &doc->tex_cache[i];
            if (e->obj_num == form_obj_num && !e->is_mesh && e->w == dst->w && e->h == dst->h) {
                already_cached_1to1 = true;
                break;
            }
        }
    }
    bool too_big_for_cache = ((uint64_t)dst->w * (uint64_t)dst->h > 2000000ULL);
    bool direct_ok = (!is_group && bm == PGB_BM_NORMAL && alpha >= 0.999 && !smask &&
                      !already_cached_1to1 &&
                      ((depth <= 1 && too_big_for_cache && bbox_covers_dst) ||
                       (depth == 0 && !(doc->page_count > 1 && form_obj_num > 0))));
    if (direct_ok) {
        /* Execute directly onto dst */
        pgb_obj *res = pgb_dict_get(form_obj, "Resources");
        bool r_owned = false;
        res = pgb_resolve(doc, res, &r_owned);
        uint8_t *code = NULL; size_t clen = 0;
        if (pgb_decode_stream(doc, form_obj, nthreads, &code, &clen) == 0) {
            render_ctx sub;
            memset(&sub, 0, sizeof(sub));
            sub.doc = doc; sub.surf = dst; sub.resources = res;
            sub.page_to_dev = full_ctm; sub.nthreads = nthreads; sub.depth = depth + 1;
            gs_init_default(&sub.stk[0], full_ctm);
            pgb_path_init(&sub.path);
            exec_content_bytes(&sub, code, clen, true);
            flush_stroke_batch(&sub);
            free(sub.stroke_batch);
            for (int i = 0; i <= sub.sp; i++) gs_cleanup(&sub.stk[i]);
            pgb_path_free(&sub.path);
            free(code);
        }
        if (r_owned) pgb_obj_free(res);
        return 0;
    }

    int max_dim = dst->w > dst->h ? dst->w : dst->h;
    if (max_dim < 64) max_dim = 64;
    int cw, ch;
    /* Exact 1:1 pixel match when Form projects axis-aligned onto the full destination surface
     * (zero resampling blur AND hits 1:1 identity fast composite path!). */
    if (fabs(full_ctm.b) < 1e-6 && fabs(full_ctm.c) < 1e-6 &&
        fabs(proj_w - (double)dst->w) < 1.5 && fabs(proj_h - (double)dst->h) < 1.5) {
        cw = dst->w;
        ch = dst->h;
    } else {
        cw = quantize_res_bucket(proj_w, max_dim);
        ch = quantize_res_bucket(proj_h, max_dim);
    }

    /* Check Form XObject texture cache! */
    uint8_t *cached_rgba = NULL;
    if (form_obj_num > 0) {
        for (int i = 0; i < doc->tex_cache_len; i++) {
            pgb_tex_cache_entry *e = &doc->tex_cache[i];
            if (e->obj_num == form_obj_num && !e->is_mesh && e->w == cw && e->h == ch) {
                cached_rgba = e->rgba;
                break;
            }
        }
    }

    pgb_surface tex;
    bool owned_tex = false;
    if (cached_rgba) {
        tex = (pgb_surface){ cw, ch, cached_rgba, NULL };
    } else {
        tex = pgb_surface_create(cw, ch, 0x00000000u); /* transparent isolated group backdrop! */
        owned_tex = true;

        /* Map Form BBox [bbox[0]..bbox[2]] x [bbox[1]..bbox[3]] -> tex [0..cw] x [ch..0] */
        pgb_mat form_to_tex = {
            (double)cw / bw, 0.0,
            0.0, -(double)ch / bh,
            -bbox[0] * (double)cw / bw, bbox[3] * (double)ch / bh
        };

        pgb_obj *res = pgb_dict_get(form_obj, "Resources");
        bool r_owned = false;
        res = pgb_resolve(doc, res, &r_owned);

        uint8_t *code = NULL; size_t clen = 0;
        if (pgb_decode_stream(doc, form_obj, nthreads, &code, &clen) == 0) {
            render_ctx sub;
            memset(&sub, 0, sizeof(sub));
            sub.doc = doc; sub.surf = &tex; sub.resources = res;
            sub.page_to_dev = form_to_tex; sub.nthreads = nthreads; sub.depth = depth + 1;
            gs_init_default(&sub.stk[0], form_to_tex);
            pgb_path_init(&sub.path);
            exec_content_bytes(&sub, code, clen, true);
            flush_stroke_batch(&sub);
            free(sub.stroke_batch);
            for (int i = 0; i <= sub.sp; i++) gs_cleanup(&sub.stk[i]);
            pgb_path_free(&sub.path);
            free(code);
        }
        if (r_owned) pgb_obj_free(res);

        if (form_obj_num > 0 && doc->tex_cache_len < PGB_TEX_CACHE_MAX) {
            pgb_tex_cache_entry *ce = &doc->tex_cache[doc->tex_cache_len++];
            memset(ce, 0, sizeof(*ce));
            ce->obj_num = form_obj_num;
            ce->w = cw;
            ce->h = ch;
            ce->is_mesh = false;
            ce->rgba = tex.rgba;
            owned_tex = false;
        }
    }

    /* Composite cached Form texture onto dst: tex pixel -> Form BBox -> full_ctm -> dst pixel */
    pgb_mat tex_to_form = {
        bw / (double)cw, 0.0,
        0.0, -bh / (double)ch,
        bbox[0], bbox[3]
    };
    pgb_mat tex_to_dst = pgb_mat_mul(tex_to_form, full_ctm);
    pgb_composite_surface(dst, &tex, tex_to_dst, alpha, bm, smask, nthreads);

    if (owned_tex) pgb_surface_free(&tex);
    else free(tex.clip);
    return 0;
}

void pgb_exec_glyph_stream(pgb_doc *doc, const pgb_obj *resources,
                           const uint8_t *code, size_t clen, pgb_mat glyph_to_dev,
                           pgb_surface *surf, float r, float g, float b, float alpha,
                           pgb_blend_mode bm, const uint8_t *smask, int nthreads, int depth) {
    if (!code || clen == 0 || depth > 16) return;
    render_ctx sub;
    memset(&sub, 0, sizeof(sub));
    sub.doc = doc;
    sub.surf = surf;
    sub.resources = resources;
    sub.page_to_dev = glyph_to_dev;
    sub.nthreads = nthreads;
    sub.depth = depth + 1;
    gs_init_default(&sub.stk[0], glyph_to_dev);
    sub.stk[0].fr = sub.stk[0].sr = r;
    sub.stk[0].fg = sub.stk[0].sg = g;
    sub.stk[0].fb = sub.stk[0].sb = b;
    sub.stk[0].ca = sub.stk[0].CA = alpha;
    sub.stk[0].bm = bm;
    sub.stk[0].smask = (uint8_t *)smask;
    sub.stk[0].smask_owned = false;
    pgb_path_init(&sub.path);
    exec_content_bytes(&sub, code, clen, true);
    flush_stroke_batch(&sub);
    free(sub.stroke_batch);
    for (int i = 0; i <= sub.sp; i++) gs_cleanup(&sub.stk[i]);
    pgb_path_free(&sub.path);
}

/* ============================================================================
 * Unified ISO 32000-1 §8.5.4 Path-Ending Exit (paint under OLD clip, THEN commit W/W*, THEN reset)
 * ============================================================================ */
typedef enum path_end_op {
    PGB_END_N = 0,
    PGB_END_F,
    PGB_END_F_EO,
    PGB_END_S,
    PGB_END_S_CLOSE,
    PGB_END_B,
    PGB_END_B_EO,
    PGB_END_B_CLOSE,
    PGB_END_B_CLOSE_EO
} path_end_op;

static void end_path(render_ctx *rc, path_end_op op) {
    gs_state *g = &rc->stk[rc->sp];
    bool do_close  = (op == PGB_END_S_CLOSE || op == PGB_END_B_CLOSE || op == PGB_END_B_CLOSE_EO);
    bool do_fill   = (op == PGB_END_F || op == PGB_END_F_EO || op == PGB_END_B || op == PGB_END_B_EO ||
                      op == PGB_END_B_CLOSE || op == PGB_END_B_CLOSE_EO);
    bool fill_eo   = (op == PGB_END_F_EO || op == PGB_END_B_EO || op == PGB_END_B_CLOSE_EO);
    bool do_stroke = (op == PGB_END_S || op == PGB_END_S_CLOSE || op == PGB_END_B || op == PGB_END_B_EO ||
                      op == PGB_END_B_CLOSE || op == PGB_END_B_CLOSE_EO);

    if (do_close) pgb_path_close(&rc->path);

    if (rc->oc_hidden_depth > 0) {
        do_fill = false;
        do_stroke = false;
    }

    /* 1. Submit requested painting operation under OLD clip */
    if (do_fill) {
        bool handled_by_lt = false;
        if (pgb_clip_lt_is_active(rc->lt) && !do_stroke && !g->fill_is_pat && !g->smask && rc->stroke_len == 0) {
            if (pgb_clip_lt_paint(rc->lt, &rc->path, g->ctm, g->fr, g->fg, g->fb, g->ca, g->bm)) {
                handled_by_lt = true;
            }
        }
        if (!handled_by_lt) {
            materialize_lt_if_active(rc, true);
            pgb_path_ensure_flat(&rc->path);
            flush_stroke_batch(rc);
            if (rc->bg_pending) {
                if (!g->fill_is_pat && g->bm == PGB_BM_NORMAL && g->ca >= 0.999f &&
                    !rc->surf->clip && !g->smask &&
                    path_covers_full_surface_opaque_rect(&rc->path, g->ctm, rc->surf->w, rc->surf->h)) {
                    rc->bg_pending = false;
                } else {
                    ensure_bg_cleared(rc);
                }
            }
            if (g->fill_is_pat && rc->resources && g->fill_pat_name[0]) {
                pgb_obj *pd = pgb_dict_get(rc->resources, "Pattern");
                bool pd_o = false; pd = pgb_resolve(rc->doc, pd, &pd_o);
                if (pd) {
                    pgb_obj *pref = pgb_dict_get(pd, g->fill_pat_name);
                    int pnum = (pref && pref->type == PGB_OBJ_REF) ? pref->u.ref.num : 0;
                    bool p_o = false; pgb_obj *po = pgb_resolve(rc->doc, pref, &p_o);
                    if (po) {
                        int64_t ptype = 1;
                        pgb_obj_as_int(pgb_dict_get(po, "PatternType"), &ptype);
                        if (ptype == 2) {
                            /* PatternType 2: Shading Pattern! */
                            pgb_mat pmat = pgb_mat_ident();
                            pgb_obj *ma = pgb_dict_get(po, "Matrix");
                            if (ma && ma->type == PGB_OBJ_ARRAY && ma->u.arr.len >= 6) {
                                pgb_obj_as_num(ma->u.arr.items[0], &pmat.a);
                                pgb_obj_as_num(ma->u.arr.items[1], &pmat.b);
                                pgb_obj_as_num(ma->u.arr.items[2], &pmat.c);
                                pgb_obj_as_num(ma->u.arr.items[3], &pmat.d);
                                pgb_obj_as_num(ma->u.arr.items[4], &pmat.e);
                                pgb_obj_as_num(ma->u.arr.items[5], &pmat.f);
                            }
                            pgb_mat sh_ctm = pgb_mat_mul(pmat, rc->page_to_dev);
                            pgb_obj *sh_ref = pgb_dict_get(po, "Shading");
                            int sh_num = (sh_ref && sh_ref->type == PGB_OBJ_REF) ? sh_ref->u.ref.num : 0;
                            bool sh_o = false;
                            pgb_obj *sh = pgb_resolve(rc->doc, sh_ref, &sh_o);
                            if (sh) {
                                size_t npx = (size_t)rc->surf->w * (size_t)rc->surf->h;
                                uint8_t *old_clip = rc->surf->clip;
                                uint8_t *tmp_clip = (uint8_t *)malloc(npx);
                                if (tmp_clip) {
                                    if (old_clip) memcpy(tmp_clip, old_clip, npx);
                                    pgb_raster_clip_mask(&rc->path, g->ctm, fill_eo,
                                                         rc->surf->w, rc->surf->h, tmp_clip, old_clip != NULL);
                                    rc->surf->clip = tmp_clip;
                                    render_shading_obj(rc, sh, sh_num, sh_ctm);
                                    rc->surf->clip = old_clip;
                                    free(tmp_clip);
                                }
                            }
                            if (sh_o) pgb_obj_free(sh);
                        } else {
                            pgb_render_tiling_pattern(rc->doc, pnum, po, rc->page_to_dev, g->ctm,
                                                      &rc->path, rc->surf, g->ca, g->bm, g->smask, rc->nthreads);
                        }
                    }
                    if (p_o) pgb_obj_free(po);
                }
                if (pd_o) pgb_obj_free(pd);
            } else {
                pgb_raster_fill(rc->surf, &rc->path, g->ctm, fill_eo,
                                g->fr, g->fg, g->fb, g->ca, g->bm, g->smask, rc->nthreads);
            }
            rc->surf_is_uniform = false;
        }
    }

    if (do_stroke) {
        materialize_lt_if_active(rc, true);
        ensure_bg_cleared(rc);
        pgb_path_ensure_flat(&rc->path);
        rc->surf_is_uniform = false;
        bool batched = false;
        if (!do_fill && !rc->clip_pending && g->bm == PGB_BM_NORMAL && !rc->surf->clip && !g->smask) {
            double scale = g->ctm_scale;
            double wpx = g->lw * scale;
            if (wpx <= 0.0) wpx = 0.05;
            if (g->line_cap != 1 || wpx <= 1.5) {
                float eff_a = g->CA;
                bool can_batch = true;
                if (g->dash_len > 0) {
                    int dn = g->dash_len > 16 ? 16 : g->dash_len;
                    double total_p = 0.0, on_p = 0.0;
                    if (dn & 1) {
                        for (int k = 0; k < dn; k++) total_p += g->dash[k] * 2.0;
                        on_p = total_p * 0.5;
                    } else {
                        for (int k = 0; k < dn; k++) { total_p += g->dash[k]; if ((k & 1) == 0) on_p += g->dash[k]; }
                    }
                    if (total_p > 0.0) {
                        if (total_p * scale < 0.002) eff_a *= (float)(on_p / total_p);
                        else can_batch = false;
                    }
                }
                if (can_batch) {
                    uint8_t cr = pgb_f2u8(g->sr), cg = pgb_f2u8(g->sg), cb = pgb_f2u8(g->sb), ca = pgb_f2u8(eff_a);
                    if (ca > 0) {
                        if (wpx < 1.0 && rc->path.subs_len >= 4096) {
                            flush_stroke_batch(rc);
                            pgb_raster_stroke_thin_path(rc->surf, &rc->path, g->ctm, (float)wpx,
                                                        cr, cg, cb, ca, rc->nthreads);
                        } else {
                            uint8_t cap_code = (wpx <= 1.5 && g->line_cap == 1) ? 0 : (uint8_t)g->line_cap;
                            float ma = (float)g->ctm.a, mb = (float)g->ctm.b, mc = (float)g->ctm.c, md = (float)g->ctm.d;
                            float me = (float)g->ctm.e, mf = (float)g->ctm.f;
                            for (size_t si = 0; si < rc->path.subs_len; si++) {
                                const pgb_subpath *sp = &rc->path.subs[si];
                                if (sp->count < 2) continue;
                                const pgb_pt *pts = rc->path.pts + sp->start;
                                size_t nseg = sp->closed ? sp->count : (sp->count - 1);
                                for (size_t k = 0; k < nseg; k++) {
                                    size_t j = (k + 1 == sp->count) ? 0 : (k + 1);
                                    float x0 = ma * pts[k].x + mc * pts[k].y + me;
                                    float y0 = mb * pts[k].x + md * pts[k].y + mf;
                                    float x1 = ma * pts[j].x + mc * pts[j].y + me;
                                    float y1 = mb * pts[j].x + md * pts[j].y + mf;
                                    push_stroke_seg(rc, x0, y0, x1, y1, wpx, cap_code, cr, cg, cb, ca);
                                }
                                if (rc->stroke_len >= 262144) flush_stroke_batch(rc);
                            }
                            if (rc->stroke_len >= 65536) flush_stroke_batch(rc);
                        }
                    }
                    batched = true;
                }
            }
        }
        if (!batched) {
            flush_stroke_batch(rc);
            pgb_raster_stroke(rc->surf, &rc->path, g->ctm, g->lw, g->line_cap, g->line_join,
                              g->dash, g->dash_len, g->dash_phase,
                              g->sr, g->sg, g->sb, g->CA, g->bm, g->smask, rc->nthreads);
        }
    }

    /* 2. Commit pending clip (W / W*) AFTER painting under old clip */
    if (rc->clip_pending) {
        bool admitted = false;
        if (rc->lt && !rc->surf->clip) {
            bool use_overlay = !rc->surf_is_uniform || rc->sp > 0;
            if (pgb_clip_lt_add_clip(rc->lt, &rc->path, g->ctm, use_overlay)) {
                admitted = true;
                rc->path.defer_flatten = true;
            }
        }
        if (!admitted) {
            materialize_lt_if_active(rc, true);
            pgb_path_ensure_flat(&rc->path);
            size_t npx = (size_t)rc->surf->w * (size_t)rc->surf->h;
            bool had = (rc->surf->clip != NULL);
            if (!had) rc->surf->clip = (uint8_t *)malloc(npx);
            if (rc->surf->clip) {
                pgb_raster_clip_mask(&rc->path, g->ctm, rc->clip_eo,
                                     rc->surf->w, rc->surf->h, rc->surf->clip, had);
            }
            rc->surf_is_uniform = false;
        }
        rc->clip_pending = false;
    }

    /* 3. Discard current path on this single exit */
    pgb_path_reset(&rc->path);
    if (pgb_clip_lt_is_active(rc->lt)) rc->path.defer_flatten = true;
}

/* ============================================================================
 * Content Stream Operator Dispatch (supports all ISO 32000 + Pluma variants!)
 * ============================================================================ */
static void dispatch_op(render_ctx *rc, const uint8_t *os, size_t olen) {
    gs_state *g = &rc->stk[rc->sp];
    double *N = rc->nums;
    int nn = rc->n_nums;

    if (olen == 1) {
        switch (os[0]) {
        case 'q':
            materialize_lt_if_active(rc, true);
            if (rc->sp + 1 < 32) {
                size_t npx = (size_t)rc->surf->w * (size_t)rc->surf->h;
                gs_copy(&rc->stk[rc->sp + 1], g, npx);
                if (rc->surf->clip) {
                    rc->stk[rc->sp + 1].saved_clip = (uint8_t *)malloc(npx);
                    if (rc->stk[rc->sp + 1].saved_clip) memcpy(rc->stk[rc->sp + 1].saved_clip, rc->surf->clip, npx);
                }
                rc->sp++;
            }
            break;
        case 'Q':
            materialize_lt_if_active(rc, rc->sp == 0);
            flush_stroke_batch(rc);
            if (rc->sp > 0) {
                free(rc->surf->clip);
                rc->surf->clip = g->saved_clip;
                g->saved_clip = NULL;
                gs_cleanup(g);
                rc->sp--;
            }
            break;
        case 'm':
            if (nn >= 2) pgb_path_moveto(&rc->path, N[nn - 2], N[nn - 1]);
            break;
        case 'l':
            if (nn >= 2) pgb_path_lineto(&rc->path, N[nn - 2], N[nn - 1]);
            break;
        case 'c':
            if (nn >= 6) pgb_path_curveto(&rc->path, N[nn - 6], N[nn - 5], N[nn - 4], N[nn - 3], N[nn - 2], N[nn - 1]);
            break;
        case 'v':
            if (nn >= 4) pgb_path_curveto(&rc->path, rc->path.cur_x, rc->path.cur_y, N[nn - 4], N[nn - 3], N[nn - 2], N[nn - 1]);
            break;
        case 'y':
            if (nn >= 4) pgb_path_curveto(&rc->path, N[nn - 4], N[nn - 3], N[nn - 2], N[nn - 1], N[nn - 2], N[nn - 1]);
            break;
        case 'h':
            pgb_path_close(&rc->path);
            break;
        case 'w':
            if (nn >= 1) g->lw = N[nn - 1];
            break;
        case 'J':
            if (nn >= 1) g->line_cap = (int)N[nn - 1];
            break;
        case 'j':
            if (nn >= 1) g->line_join = (int)N[nn - 1];
            break;
        case 'd':
            if (nn >= 1) {
                g->dash_phase = N[nn - 1];
                g->dash_len = rc->n_arr_nums > 32 ? 32 : rc->n_arr_nums;
                for (int i = 0; i < g->dash_len; i++) g->dash[i] = rc->arr_nums[i];
                rc->n_arr_nums = 0;
            }
            break;
        case 'g':
            if (nn >= 1) { g->fr = g->fg = g->fb = (float)pgb_clampd(N[nn - 1], 0.0, 1.0); g->fill_is_pat = false; g->fill_cs_name[0] = '\0'; }
            break;
        case 'G':
            if (nn >= 1) { g->sr = g->sg = g->sb = (float)pgb_clampd(N[nn - 1], 0.0, 1.0); g->stroke_cs_name[0] = '\0'; }
            break;
        case 'k':
            if (nn >= 4) {
                double c = N[nn-4], m = N[nn-3], y = N[nn-2], k = N[nn-1];
                g->fr = (float)pgb_clampd((1.0 - c) * (1.0 - k), 0.0, 1.0);
                g->fg = (float)pgb_clampd((1.0 - m) * (1.0 - k), 0.0, 1.0);
                g->fb = (float)pgb_clampd((1.0 - y) * (1.0 - k), 0.0, 1.0);
                g->fill_is_pat = false;
                g->fill_cs_name[0] = '\0';
            }
            break;
        case 'K':
            if (nn >= 4) {
                double c = N[nn-4], m = N[nn-3], y = N[nn-2], k = N[nn-1];
                g->sr = (float)pgb_clampd((1.0 - c) * (1.0 - k), 0.0, 1.0);
                g->sg = (float)pgb_clampd((1.0 - m) * (1.0 - k), 0.0, 1.0);
                g->sb = (float)pgb_clampd((1.0 - y) * (1.0 - k), 0.0, 1.0);
                g->stroke_cs_name[0] = '\0';
            }
            break;
        case 'W':
            rc->clip_pending = true; rc->clip_eo = false;
            break;
        case 'n':
            end_path(rc, PGB_END_N);
            break;
        case 'f': case 'F':
            end_path(rc, PGB_END_F);
            break;
        case 'S':
            end_path(rc, PGB_END_S);
            break;
        case 's':
            end_path(rc, PGB_END_S_CLOSE);
            break;
        case 'B':
            end_path(rc, PGB_END_B);
            break;
        case 'b':
            end_path(rc, PGB_END_B_CLOSE);
            break;
        }
    } else if (olen == 2) {
        if (memcmp(os, "cm", 2) == 0 && nn >= 6) {
            pgb_mat m = { N[nn-6], N[nn-5], N[nn-4], N[nn-3], N[nn-2], N[nn-1] };
            g->ctm = pgb_mat_mul(m, g->ctm);
            g->ctm_scale = pgb_mat_scale(g->ctm);
        } else if (memcmp(os, "re", 2) == 0 && nn >= 4) {
            pgb_path_rect(&rc->path, N[nn-4], N[nn-3], N[nn-2], N[nn-1]);
        } else if (memcmp(os, "rg", 2) == 0 && nn >= 3) {
            g->fr = (float)pgb_clampd(N[nn-3], 0.0, 1.0);
            g->fg = (float)pgb_clampd(N[nn-2], 0.0, 1.0);
            g->fb = (float)pgb_clampd(N[nn-1], 0.0, 1.0);
            g->fill_is_pat = false;
            g->fill_cs_name[0] = '\0';
        } else if (memcmp(os, "RG", 2) == 0 && nn >= 3) {
            g->sr = (float)pgb_clampd(N[nn-3], 0.0, 1.0);
            g->sg = (float)pgb_clampd(N[nn-2], 0.0, 1.0);
            g->sb = (float)pgb_clampd(N[nn-1], 0.0, 1.0);
            g->stroke_cs_name[0] = '\0';
        } else if (memcmp(os, "cs", 2) == 0) {
            g->fill_is_pat = (strcmp(rc->last_name, "Pattern") == 0);
            snprintf(g->fill_cs_name, sizeof(g->fill_cs_name), "%s", rc->last_name);
        } else if (memcmp(os, "CS", 2) == 0) {
            snprintf(g->stroke_cs_name, sizeof(g->stroke_cs_name), "%s", rc->last_name);
        } else if (memcmp(os, "sc", 2) == 0) {
            if (g->fill_cs_name[0] && eval_named_cs_rgb(rc, g->fill_cs_name, N, nn, &g->fr, &g->fg, &g->fb)) {
                g->fill_is_pat = false;
            } else if (nn >= 3) {
                g->fr = (float)pgb_clampd(N[nn-3], 0.0, 1.0);
                g->fg = (float)pgb_clampd(N[nn-2], 0.0, 1.0);
                g->fb = (float)pgb_clampd(N[nn-1], 0.0, 1.0);
                g->fill_is_pat = false;
            } else if (nn == 1) {
                g->fr = g->fg = g->fb = (float)pgb_clampd(N[0], 0.0, 1.0);
                g->fill_is_pat = false;
            }
        } else if (memcmp(os, "SC", 2) == 0) {
            if (g->stroke_cs_name[0] && eval_named_cs_rgb(rc, g->stroke_cs_name, N, nn, &g->sr, &g->sg, &g->sb)) {
                /* resolved via named stroke colorspace */
            } else if (nn >= 3) {
                g->sr = (float)pgb_clampd(N[nn-3], 0.0, 1.0);
                g->sg = (float)pgb_clampd(N[nn-2], 0.0, 1.0);
                g->sb = (float)pgb_clampd(N[nn-1], 0.0, 1.0);
            } else if (nn == 1) {
                g->sr = g->sg = g->sb = (float)pgb_clampd(N[0], 0.0, 1.0);
            }
        } else if (memcmp(os, "gs", 2) == 0) {
            apply_extgstate(rc, rc->last_name);
        } else if (memcmp(os, "sh", 2) == 0) {
            if (rc->oc_hidden_depth == 0) {
                materialize_lt_if_active(rc, true);
                ensure_bg_cleared(rc);
                flush_stroke_batch(rc);
                rc->surf_is_uniform = false;
                render_shading(rc, rc->last_name);
            }
        } else if (memcmp(os, "Do", 2) == 0) {
            if (rc->oc_hidden_depth == 0) {
                materialize_lt_if_active(rc, true);
                ensure_bg_cleared(rc);
                flush_stroke_batch(rc);
                rc->surf_is_uniform = false;
                if (rc->resources && rc->last_name[0]) {
                    pgb_obj *xod = pgb_dict_get(rc->resources, "XObject");
                    bool xd_o = false; xod = pgb_resolve(rc->doc, xod, &xd_o);
                    if (xod) {
                        pgb_obj *xref = pgb_dict_get(xod, rc->last_name);
                        int xnum = (xref && xref->type == PGB_OBJ_REF) ? xref->u.ref.num : 0;
                        bool x_o = false; pgb_obj *xo = pgb_resolve(rc->doc, xref, &x_o);
                        if (xo && xo->type == PGB_OBJ_STREAM) {
                            pgb_obj *st = pgb_dict_get(xo, "Subtype");
                            if (st && st->type == PGB_OBJ_NAME) {
                                if (strcmp(st->u.name, "Form") == 0) {
                                    pgb_render_form_xobject(rc->doc, xnum, xo, g->ctm, rc->surf,
                                                            g->ca, g->bm, g->smask, rc->nthreads, rc->depth + 1);
                                } else if (strcmp(st->u.name, "Image") == 0) {
                                    render_image_xobject(rc, xo);
                                }
                            }
                        }
                        if (x_o) pgb_obj_free(xo);
                    }
                    if (xd_o) pgb_obj_free(xod);
                }
            }
        } else if (memcmp(os, "f*", 2) == 0) {
            end_path(rc, PGB_END_F_EO);
        } else if (memcmp(os, "B*", 2) == 0) {
            end_path(rc, PGB_END_B_EO);
        } else if (memcmp(os, "b*", 2) == 0) {
            end_path(rc, PGB_END_B_CLOSE_EO);
        } else if (memcmp(os, "W*", 2) == 0) {
            rc->clip_pending = true; rc->clip_eo = true;
        } else if (memcmp(os, "BT", 2) == 0) {
            rc->in_text = true;
            rc->tm = pgb_mat_ident();
            rc->tlm = pgb_mat_ident();
        } else if (memcmp(os, "ET", 2) == 0) {
            rc->in_text = false;
        } else if (memcmp(os, "Tf", 2) == 0 && nn >= 1) {
            rc->font_size = N[nn - 1];
            snprintf(rc->font_name, sizeof(rc->font_name), "%s", rc->last_name);
        } else if ((memcmp(os, "Td", 2) == 0 || memcmp(os, "TD", 2) == 0) && nn >= 2) {
            pgb_mat tr = { 1, 0, 0, 1, N[nn - 2], N[nn - 1] };
            rc->tlm = pgb_mat_mul(tr, rc->tlm);
            rc->tm = rc->tlm;
        } else if (memcmp(os, "Tm", 2) == 0 && nn >= 6) {
            rc->tm = (pgb_mat){ N[nn-6], N[nn-5], N[nn-4], N[nn-3], N[nn-2], N[nn-1] };
            rc->tlm = rc->tm;
        } else if ((memcmp(os, "Tj", 2) == 0 || memcmp(os, "TJ", 2) == 0) && rc->has_str) {
            if (rc->oc_hidden_depth == 0) {
                pgb_mat t2d = pgb_mat_mul(rc->tm, g->ctm);
                double fpx2 = rc->font_size * rc->font_size * (t2d.a * t2d.a + t2d.b * t2d.b);
                if (fpx2 >= 0.1225) {
                    materialize_lt_if_active(rc, true);
                    ensure_bg_cleared(rc);
                    flush_stroke_batch(rc);
                    rc->surf_is_uniform = false;
                    if (!pgb_render_font_text(rc->doc, rc->resources, rc->font_name,
                                              rc->str_buf, rc->str_len, t2d, rc->font_size,
                                              rc->surf, g->fr, g->fg, g->fb, g->ca, g->bm,
                                              g->smask, rc->nthreads, rc->depth)) {
                        pgb_raster_text(rc->surf, rc->str_buf, rc->str_len, t2d, rc->font_size,
                                        g->fr, g->fg, g->fb, g->ca, g->bm, g->smask);
                    }
                }
            }
            rc->has_str = false;
            rc->str_len = 0;
        }
    } else if (olen == 3) {
        if (memcmp(os, "scn", 3) == 0) {
            if (g->fill_is_pat && rc->last_name[0]) {
                snprintf(g->fill_pat_name, sizeof(g->fill_pat_name), "%s", rc->last_name);
            } else if (g->fill_cs_name[0] && eval_named_cs_rgb(rc, g->fill_cs_name, N, nn, &g->fr, &g->fg, &g->fb)) {
                g->fill_is_pat = false;
            } else if (nn >= 3) {
                g->fr = (float)pgb_clampd(N[nn-3], 0.0, 1.0);
                g->fg = (float)pgb_clampd(N[nn-2], 0.0, 1.0);
                g->fb = (float)pgb_clampd(N[nn-1], 0.0, 1.0);
                g->fill_is_pat = false;
            } else if (nn == 1) {
                g->fr = g->fg = g->fb = (float)pgb_clampd(N[0], 0.0, 1.0);
                g->fill_is_pat = false;
            }
        } else if (memcmp(os, "SCN", 3) == 0) {
            if (g->stroke_cs_name[0] && eval_named_cs_rgb(rc, g->stroke_cs_name, N, nn, &g->sr, &g->sg, &g->sb)) {
                /* resolved via named stroke colorspace */
            } else if (nn >= 3) {
                g->sr = (float)pgb_clampd(N[nn-3], 0.0, 1.0);
                g->sg = (float)pgb_clampd(N[nn-2], 0.0, 1.0);
                g->sb = (float)pgb_clampd(N[nn-1], 0.0, 1.0);
            } else if (nn == 1) {
                g->sr = g->sg = g->sb = (float)pgb_clampd(N[0], 0.0, 1.0);
            }
        } else if (memcmp(os, "BMC", 3) == 0) {
            if (rc->oc_sp < 64) rc->oc_stack[rc->oc_sp++] = 0;
        } else if (memcmp(os, "BDC", 3) == 0) {
            uint8_t hidden = 0;
            if (strcmp(rc->prev_name, "OC") == 0 && rc->resources && rc->last_name[0]) {
                pgb_obj *props = pgb_dict_get(rc->resources, "Properties");
                bool po = false; props = pgb_resolve(rc->doc, props, &po);
                if (props && props->type == PGB_OBJ_DICT) {
                    pgb_obj *ocg = pgb_dict_get(props, rc->last_name);
                    if (ocg && ocg->type == PGB_OBJ_REF) {
                        if (pgb_ocg_is_hidden(rc->doc, ocg->u.ref.num)) hidden = 1;
                    }
                }
                if (po) pgb_obj_free(props);
            }
            if (rc->oc_sp < 64) rc->oc_stack[rc->oc_sp++] = hidden;
            if (hidden) rc->oc_hidden_depth++;
        } else if (memcmp(os, "EMC", 3) == 0) {
            if (rc->oc_sp > 0) {
                uint8_t hidden = rc->oc_stack[--rc->oc_sp];
                if (hidden && rc->oc_hidden_depth > 0) rc->oc_hidden_depth--;
            }
        }
    }

    rc->n_nums = 0;
    rc->has_str = false;
    rc->str_len = 0;
    rc->prev_name[0] = '\0';
}

static inline int hex_nibble(uint8_t c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

/* Streaming zero-alloc content stream parser: splices tail in-place on stack (zero 8 MB memcpy!) */
static void exec_content_bytes(render_ctx *rc, const uint8_t *chunk, size_t chunk_len, bool is_final) {
    /* If there is a small leftover tail from the previous chunk, splice ONLY up to the first
     * safe whitespace/newline boundary in `chunk` on the stack, execute it, and stream the rest ZERO-COPY! */
    if (rc->tail_len > 0) {
        size_t take = 0;
        while (take < chunk_len && take < 4096 && chunk[take] != '\n' && chunk[take] != '\r' && chunk[take] != ' ') {
            take++;
        }
        if (take < chunk_len && (chunk[take] == '\n' || chunk[take] == '\r' || chunk[take] == ' ')) take++;
        if (rc->tail_len + take <= sizeof(rc->tail)) {
            uint8_t splice_buf[8192];
            size_t slen = rc->tail_len + take;
            memcpy(splice_buf, rc->tail, rc->tail_len);
            if (take > 0) memcpy(splice_buf + rc->tail_len, chunk, take);
            rc->tail_len = 0;
            chunk += take;
            chunk_len -= take;
            if (chunk_len == 0) {
                exec_content_bytes(rc, splice_buf, slen, is_final);
                return;
            }
            exec_content_bytes(rc, splice_buf, slen, true);
        }
    }
    const uint8_t *buf = chunk;
    size_t len = chunk_len;
    uint8_t *merged = NULL;

    /* When not final, hold back a safe tail to the last newline (or whole small chunk) so a
     * token, string, comment, or #xx name escape is never split across chunk or /Contents boundaries! */
    size_t parse_end = len;
    if (!is_final && len > 0) {
        if (len <= 512 && len < sizeof(rc->tail)) {
            memcpy(rc->tail, buf, len);
            rc->tail_len = len;
            return;
        }
        size_t lim = (len > 512) ? (len - 512) : 0;
        size_t cut = len - 1;
        while (cut > lim && buf[cut] != '\n' && buf[cut] != '\r') cut--;
        if (buf[cut] != '\n' && buf[cut] != '\r') {
            cut = len - 1;
            while (cut > lim && buf[cut] != ' ') cut--;
        }
        if (buf[cut] == '\n' || buf[cut] == '\r' || buf[cut] == ' ') {
            parse_end = cut + 1;
            size_t rem = len - parse_end;
            if (rem < sizeof(rc->tail)) {
                memcpy(rc->tail, buf + parse_end, rem);
                rc->tail_len = rem;
            }
        }
    }

    const uint8_t *p = buf;
    const uint8_t *end = buf + parse_end;

    while (p < end) {
        uint8_t c = *p;
        if (c <= ' ') { p++; continue; }
        if (c == '%') {
            p++;
            while (p < end && *p != '\n' && *p != '\r') p++;
            continue;
        }

        /* Number (tight consecutive-number fast loop for 35M+ numbers in huge vector streams!) */
        if ((c >= '0' && c <= '9') || c == '-' || c == '+' || c == '.') {
            const uint8_t *num_start = p;
            for (;;) {
                double v = 0.0;
                const uint8_t *np = pgb_fast_parse_double(p, end, &v);
                if (PGB_UNLIKELY(np == p)) break;
                if (PGB_UNLIKELY(rc->in_array)) {
                    if (rc->n_arr_nums < 64) rc->arr_nums[rc->n_arr_nums++] = v;
                } else {
                    if (rc->n_nums < 64) rc->nums[rc->n_nums++] = v;
                }
                p = np;
                while (p < end && *p <= ' ') p++;
                if (p >= end) break;
                uint8_t nc = *p;
                if (!((nc >= '0' && nc <= '9') || nc == '-' || nc == '+' || nc == '.')) break;
            }
            if (PGB_UNLIKELY(p == num_start)) p++;
            continue;
        }

        if (c == '[') {
            rc->in_array = true;
            rc->n_arr_nums = 0;
            rc->str_len = 0;
            rc->has_str = false;
            p++;
            continue;
        }
        if (c == ']') {
            rc->in_array = false;
            p++;
            continue;
        }
        if (c == '/') {
            memcpy(rc->prev_name, rc->last_name, sizeof(rc->prev_name));
            p++;
            size_t k = 0;
            while (p < end && *p > ' ' && *p != '/' && *p != '[' && *p != ']' && *p != '(' && *p != ')' && *p != '<' && *p != '>' && *p != '%') {
                uint8_t ch = *p++;
                if (ch == '#' && p + 2 <= end) {
                    int h1 = hex_nibble(p[0]), h2 = hex_nibble(p[1]);
                    if (h1 >= 0 && h2 >= 0) {
                        ch = (uint8_t)((h1 << 4) | h2);
                        p += 2;
                    }
                }
                if (k + 1 < sizeof(rc->last_name)) rc->last_name[k++] = (char)ch;
            }
            rc->last_name[k] = '\0';
            continue;
        }
        if (c == '(') {
            p++;
            int parens = 1;
            gs_state *g_cur = &rc->stk[rc->sp];
            bool skip_tiny = false;
            if (rc->in_text) {
                double a = rc->tm.a * g_cur->ctm.a + rc->tm.b * g_cur->ctm.c;
                double b = rc->tm.a * g_cur->ctm.b + rc->tm.b * g_cur->ctm.d;
                if (rc->font_size * rc->font_size * (a * a + b * b) < 0.1225) skip_tiny = true;
            }
            if (skip_tiny) {
                while (p < end && parens > 0) {
                    uint8_t ch = *p++;
                    if (ch == '\\' && p < end) p++;
                    else if (ch == '(') parens++;
                    else if (ch == ')') parens--;
                }
                continue;
            }
            if (!rc->in_array) rc->str_len = 0;
            while (p < end && parens > 0) {
                uint8_t ch = *p++;
                if (ch == '\\' && p < end) {
                    uint8_t e = *p++;
                    if (e == '\r') { if (p < end && *p == '\n') p++; continue; }
                    if (e == '\n') continue;
                    switch (e) {
                    case 'n': ch = '\n'; break; case 'r': ch = '\r'; break;
                    case 't': ch = '\t'; break; default: ch = e; break;
                    }
                } else if (ch == '(') {
                    parens++;
                } else if (ch == ')') {
                    parens--;
                    if (parens == 0) break;
                }
                if (rc->str_len + 1 < sizeof(rc->str_buf)) rc->str_buf[rc->str_len++] = ch;
            }
            rc->has_str = true;
            continue;
        }
        if (c == '<') {
            if (p + 1 < end && p[1] == '<') {
                /* Inline dictionary in content stream (e.g. BMC/BDC properties) -> skip */
                int d = 1; p += 2;
                while (p + 1 < end && d > 0) {
                    if (p[0] == '<' && p[1] == '<') { d++; p += 2; }
                    else if (p[0] == '>' && p[1] == '>') { d--; p += 2; }
                    else p++;
                }
                continue;
            }
            p++;
            gs_state *g_cur = &rc->stk[rc->sp];
            if (rc->in_text) {
                double a = rc->tm.a * g_cur->ctm.a + rc->tm.b * g_cur->ctm.c;
                double b = rc->tm.a * g_cur->ctm.b + rc->tm.b * g_cur->ctm.d;
                if (rc->font_size * rc->font_size * (a * a + b * b) < 0.1225) {
                    const uint8_t *gt = (const uint8_t *)memchr(p, '>', (size_t)(end - p));
                    p = gt ? (gt + 1) : end;
                    continue;
                }
            }
            if (!rc->in_array) rc->str_len = 0;
            int hi = -1;
            while (p < end && *p != '>') {
                int hv = hex_nibble(*p++);
                if (hv < 0) continue;
                if (hi < 0) hi = hv;
                else {
                    if (rc->str_len + 1 < sizeof(rc->str_buf)) rc->str_buf[rc->str_len++] = (uint8_t)((hi << 4) | hv);
                    hi = -1;
                }
            }
            if (hi >= 0 && rc->str_len + 1 < sizeof(rc->str_buf)) rc->str_buf[rc->str_len++] = (uint8_t)(hi << 4);
            if (p < end && *p == '>') p++;
            rc->has_str = true;
            continue;
        }

        /* Operator token (inlined hot path operators m/l/h/re/rg for 400 MB content streams!) */
        const uint8_t *os = p;
        while (p < end && *p > ' ' && *p != '/' && *p != '[' && *p != ']' && *p != '(' && *p != ')' && *p != '<' && *p != '>' && *p != '%') {
            p++;
        }
        size_t olen = (size_t)(p - os);
        if (olen == 1) {
            uint8_t oc = os[0];
            if (oc == 'l' && rc->n_nums >= 2) {
                pgb_path_lineto(&rc->path, rc->nums[rc->n_nums - 2], rc->nums[rc->n_nums - 1]);
                rc->n_nums = 0;
                continue;
            }
            if (oc == 'm' && rc->n_nums >= 2) {
                pgb_path_moveto(&rc->path, rc->nums[rc->n_nums - 2], rc->nums[rc->n_nums - 1]);
                rc->n_nums = 0;
                continue;
            }
            if (oc == 'c' && rc->n_nums >= 6) {
                int nn = rc->n_nums;
                pgb_path_curveto(&rc->path, rc->nums[nn - 6], rc->nums[nn - 5],
                                 rc->nums[nn - 4], rc->nums[nn - 3],
                                 rc->nums[nn - 2], rc->nums[nn - 1]);
                rc->n_nums = 0;
                continue;
            }
            if (oc == 'h') {
                pgb_path_close(&rc->path);
                rc->n_nums = 0;
                continue;
            }
            if (oc == 'S' && !rc->clip_pending && !pgb_clip_lt_is_active(rc->lt) && rc->oc_hidden_depth == 0) {
                gs_state *g = &rc->stk[rc->sp];
                if (PGB_LIKELY(g->bm == PGB_BM_NORMAL && !rc->surf->clip && !g->smask && g->dash_len == 0 &&
                               !rc->path.defer_flatten && rc->path.subs_len > 0 && rc->path.subs_len < 4096)) {
                    double wpx = g->lw * g->ctm_scale;
                    if (wpx <= 0.0) wpx = 0.05;
                    if (g->line_cap != 1 || wpx <= 1.5) {
                        uint8_t cr = pgb_f2u8(g->sr), cg = pgb_f2u8(g->sg), cb = pgb_f2u8(g->sb), ca = pgb_f2u8(g->CA);
                        if (ca > 0) {
                            uint8_t cap_code = (wpx <= 1.5 && g->line_cap == 1) ? 0 : (uint8_t)g->line_cap;
                            float ma = (float)g->ctm.a, mb = (float)g->ctm.b, mc = (float)g->ctm.c, md = (float)g->ctm.d;
                            float me = (float)g->ctm.e, mf = (float)g->ctm.f;
                            for (size_t si = 0; si < rc->path.subs_len; si++) {
                                const pgb_subpath *sp = &rc->path.subs[si];
                                if (sp->count < 2) continue;
                                const pgb_pt *pts = rc->path.pts + sp->start;
                                size_t nseg = sp->closed ? sp->count : (sp->count - 1);
                                for (size_t k = 0; k < nseg; k++) {
                                    size_t j = (k + 1 == sp->count) ? 0 : (k + 1);
                                    float x0 = ma * pts[k].x + mc * pts[k].y + me;
                                    float y0 = mb * pts[k].x + md * pts[k].y + mf;
                                    float x1 = ma * pts[j].x + mc * pts[j].y + me;
                                    float y1 = mb * pts[j].x + md * pts[j].y + mf;
                                    push_stroke_seg(rc, x0, y0, x1, y1, wpx, cap_code, cr, cg, cb, ca);
                                }
                            }
                            if (rc->stroke_len >= 65536) flush_stroke_batch(rc);
                        }
                        rc->surf_is_uniform = false;
                        pgb_path_reset(&rc->path);
                        rc->n_nums = 0;
                        continue;
                    }
                }
            }
            if (oc == 'f' && rc->stroke_len == 0 && !rc->clip_pending && !pgb_clip_lt_is_active(rc->lt) && rc->oc_hidden_depth == 0) {
                gs_state *g = &rc->stk[rc->sp];
                if (!g->fill_is_pat) {
                    pgb_path_ensure_flat(&rc->path);
                    if (rc->bg_pending) {
                        if (g->bm == PGB_BM_NORMAL && g->ca >= 0.999f && !rc->surf->clip && !g->smask &&
                            path_covers_full_surface_opaque_rect(&rc->path, g->ctm, rc->surf->w, rc->surf->h)) {
                            rc->bg_pending = false;
                        } else {
                            ensure_bg_cleared(rc);
                        }
                    }
                    pgb_raster_fill(rc->surf, &rc->path, g->ctm, false,
                                    g->fr, g->fg, g->fb, g->ca, g->bm, g->smask, rc->nthreads);
                    rc->surf_is_uniform = false;
                    pgb_path_reset(&rc->path);
                    rc->n_nums = 0;
                    continue;
                }
            }
            dispatch_op(rc, os, 1);
        } else if (olen == 2) {
            uint32_t op2 = ((uint32_t)os[0] << 8) | (uint32_t)os[1];
            int nn = rc->n_nums;
            switch (op2) {
            case (('r' << 8) | 'e'):
                if (nn >= 4) pgb_path_rect(&rc->path, rc->nums[nn - 4], rc->nums[nn - 3], rc->nums[nn - 2], rc->nums[nn - 1]);
                rc->n_nums = 0;
                continue;
            case (('r' << 8) | 'g'):
                if (nn >= 3) {
                    gs_state *g = &rc->stk[rc->sp];
                    g->fr = (float)pgb_clampd(rc->nums[nn - 3], 0.0, 1.0);
                    g->fg = (float)pgb_clampd(rc->nums[nn - 2], 0.0, 1.0);
                    g->fb = (float)pgb_clampd(rc->nums[nn - 1], 0.0, 1.0);
                    g->fill_is_pat = false;
                    g->fill_cs_name[0] = '\0';
                }
                rc->n_nums = 0;
                continue;
            case (('R' << 8) | 'G'):
                if (nn >= 3) {
                    gs_state *g = &rc->stk[rc->sp];
                    g->sr = (float)pgb_clampd(rc->nums[nn - 3], 0.0, 1.0);
                    g->sg = (float)pgb_clampd(rc->nums[nn - 2], 0.0, 1.0);
                    g->sb = (float)pgb_clampd(rc->nums[nn - 1], 0.0, 1.0);
                    g->stroke_cs_name[0] = '\0';
                }
                rc->n_nums = 0;
                continue;
            case (('B' << 8) | 'T'):
                rc->in_text = true;
                rc->tm = pgb_mat_ident();
                rc->tlm = pgb_mat_ident();
                rc->n_nums = 0;
                continue;
            case (('E' << 8) | 'T'):
                rc->in_text = false;
                rc->n_nums = 0;
                continue;
            case (('T' << 8) | 'f'):
                if (nn >= 1) rc->font_size = rc->nums[nn - 1];
                snprintf(rc->font_name, sizeof(rc->font_name), "%s", rc->last_name);
                rc->n_nums = 0;
                continue;
            case (('B' << 8) | 'I'): {
                /* Inline image: BI <key/val pairs> ID <1 ws byte> <data> EI */
                int iw = 0, ih = 0, bpc = 8, ncomp = 3;
                bool im_mask = false;
                char flt_name[32] = {0};
                double dec_b[8] = {0, 1, 0, 1, 0, 1, 0, 1};
                while (p < end) {
                    while (p < end && *p <= ' ') p++;
                    if (p + 2 <= end && p[0] == 'I' && p[1] == 'D' &&
                        (p + 2 == end || p[2] <= ' ')) {
                        p += 2;
                        if (p < end && *p == '\r') { p++; if (p < end && *p == '\n') p++; }
                        else if (p < end && *p <= ' ') p++;
                        break;
                    }
                    if (*p != '/') { p++; continue; }
                    p++;
                    char key[32]; size_t kl = 0;
                    while (p < end && *p > ' ' && *p != '/' && *p != '[' && *p != ']' && *p != '<' && *p != '>') {
                        if (kl + 1 < sizeof(key)) key[kl++] = (char)*p;
                        p++;
                    }
                    key[kl] = '\0';
                    size_t vpos = (size_t)(p - buf);
                    pgb_obj *vo = pgb_parse_obj_at(buf, parse_end, &vpos);
                    p = buf + vpos;
                    if (!vo) continue;
                    int64_t iv = 0;
                    if (strcmp(key, "W") == 0 || strcmp(key, "Width") == 0) { if (pgb_obj_as_int(vo, &iv)) iw = (int)iv; }
                    else if (strcmp(key, "H") == 0 || strcmp(key, "Height") == 0) { if (pgb_obj_as_int(vo, &iv)) ih = (int)iv; }
                    else if (strcmp(key, "BPC") == 0 || strcmp(key, "BitsPerComponent") == 0) { if (pgb_obj_as_int(vo, &iv)) bpc = (int)iv; }
                    else if (strcmp(key, "IM") == 0 || strcmp(key, "ImageMask") == 0) { if (vo->type == PGB_OBJ_BOOL) im_mask = vo->u.b; }
                    else if (strcmp(key, "CS") == 0 || strcmp(key, "ColorSpace") == 0) {
                        if (vo->type == PGB_OBJ_NAME) {
                            if (strcmp(vo->u.name, "G") == 0 || strcmp(vo->u.name, "DeviceGray") == 0) ncomp = 1;
                            else if (strcmp(vo->u.name, "RGB") == 0 || strcmp(vo->u.name, "DeviceRGB") == 0) ncomp = 3;
                            else if (strcmp(vo->u.name, "CMYK") == 0 || strcmp(vo->u.name, "DeviceCMYK") == 0) ncomp = 4;
                        }
                    } else if (strcmp(key, "F") == 0 || strcmp(key, "Filter") == 0) {
                        if (vo->type == PGB_OBJ_NAME) snprintf(flt_name, sizeof(flt_name), "%s", vo->u.name);
                        else if (vo->type == PGB_OBJ_ARRAY && vo->u.arr.len > 0 && vo->u.arr.items[0]->type == PGB_OBJ_NAME)
                            snprintf(flt_name, sizeof(flt_name), "%s", vo->u.arr.items[0]->u.name);
                    } else if ((strcmp(key, "D") == 0 || strcmp(key, "Decode") == 0) && vo->type == PGB_OBJ_ARRAY) {
                        for (size_t di = 0; di < vo->u.arr.len && di < 8; di++) pgb_obj_as_num(vo->u.arr.items[di], &dec_b[di]);
                    }
                    pgb_obj_free(vo);
                }
                if (im_mask) { ncomp = 1; bpc = 1; }
                const uint8_t *dstart = p;
                const uint8_t *dend = p;
                size_t expected = 0;
                if (flt_name[0] == '\0' && iw > 0 && ih > 0 && iw <= 16384 && ih <= 16384 && bpc > 0 && bpc <= 8) {
                    expected = (((size_t)iw * (size_t)ncomp * (size_t)bpc + 7u) / 8u) * (size_t)ih;
                }
                if (expected > 0 && dstart + expected <= end) {
                    const uint8_t *q = dstart + expected;
                    while (q < end && *q <= ' ') q++;
                    if (q + 2 <= end && q[0] == 'E' && q[1] == 'I') {
                        dend = dstart + expected;
                        p = q + 2;
                    }
                }
                if (dend == dstart) {
                    while (p + 2 <= end) {
                        if (p[0] == 'E' && p[1] == 'I' &&
                            (p == dstart || p[-1] <= ' ') &&
                            (p + 2 == end || p[2] <= ' ')) {
                            dend = (p > dstart && p[-1] <= ' ') ? (p - 1) : p;
                            p += 2;
                            break;
                        }
                        p++;
                    }
                }
                if (rc->oc_hidden_depth == 0 && iw > 0 && ih > 0 && (uint64_t)iw * (uint64_t)ih <= 4194304ULL && dend > dstart) {
                    size_t dlen = (size_t)(dend - dstart);
                    const uint8_t *img_bytes = dstart;
                    uint8_t *dec_alloc = NULL;
                    if (flt_name[0]) {
                        if (strcmp(flt_name, "Fl") == 0 || strcmp(flt_name, "FlateDecode") == 0) {
                            if (pgb_inflate_zlib(dstart, dlen, &dec_alloc, &dlen, 0) == 0) img_bytes = dec_alloc;
                        } else if (strcmp(flt_name, "A85") == 0 || strcmp(flt_name, "ASCII85Decode") == 0) {
                            if (pgb_decode_ascii85(dstart, dlen, &dec_alloc, &dlen) == 0) img_bytes = dec_alloc;
                        } else if (strcmp(flt_name, "LZW") == 0 || strcmp(flt_name, "LZWDecode") == 0) {
                            if (pgb_decode_lzw(dstart, dlen, 1, &dec_alloc, &dlen) == 0) img_bytes = dec_alloc;
                        } else if (strcmp(flt_name, "DCT") == 0 || strcmp(flt_name, "DCTDecode") == 0) {
                            if (pgb_decode_dct(dstart, dlen, -1, &dec_alloc, &dlen) == 0) img_bytes = dec_alloc;
                        }
                    }
                    materialize_lt_if_active(rc, true);
                    ensure_bg_cleared(rc);
                    flush_stroke_batch(rc);
                    rc->surf_is_uniform = false;
                    pgb_surface src = pgb_surface_create(iw, ih, 0);
                    if (src.rgba) {
                        gs_state *g = &rc->stk[rc->sp];
                        if (im_mask) {
                            size_t rb = ((size_t)iw + 7u) / 8u;
                            uint8_t fr = pgb_f2u8(g->fr), fg = pgb_f2u8(g->fg), fb = pgb_f2u8(g->fb);
                            for (int y = 0; y < ih; y++) {
                                for (int x = 0; x < iw; x++) {
                                    size_t bi = (size_t)y * rb + (size_t)(x >> 3);
                                    if (bi >= dlen) break;
                                    int bit = (img_bytes[bi] >> (7 - (x & 7))) & 1;
                                    double val = dec_b[0] + (double)bit * (dec_b[1] - dec_b[0]);
                                    if (val < 0.5) {
                                        size_t pi = ((size_t)y * (size_t)iw + (size_t)x) * 4u;
                                        src.rgba[pi] = fr; src.rgba[pi+1] = fg; src.rgba[pi+2] = fb; src.rgba[pi+3] = 255;
                                    }
                                }
                            }
                        } else if (bpc == 8) {
                            size_t npx = (size_t)iw * (size_t)ih;
                            for (size_t i = 0; i < npx && (i + 1) * (size_t)ncomp <= dlen; i++) {
                                if (ncomp == 3) {
                                    src.rgba[i*4+0] = img_bytes[i*3+0];
                                    src.rgba[i*4+1] = img_bytes[i*3+1];
                                    src.rgba[i*4+2] = img_bytes[i*3+2];
                                } else if (ncomp == 1) {
                                    src.rgba[i*4+0] = src.rgba[i*4+1] = src.rgba[i*4+2] = img_bytes[i];
                                } else if (ncomp == 4) {
                                    double c = img_bytes[i*4+0]/255.0, m = img_bytes[i*4+1]/255.0,
                                           y2 = img_bytes[i*4+2]/255.0, k = img_bytes[i*4+3]/255.0;
                                    src.rgba[i*4+0] = pgb_f2u8((1.0 - c) * (1.0 - k));
                                    src.rgba[i*4+1] = pgb_f2u8((1.0 - m) * (1.0 - k));
                                    src.rgba[i*4+2] = pgb_f2u8((1.0 - y2) * (1.0 - k));
                                }
                                src.rgba[i*4+3] = 255;
                            }
                        }
                        pgb_mat img_to_unit = { 1.0 / (double)iw, 0.0, 0.0, -1.0 / (double)ih, 0.0, 1.0 };
                        pgb_mat src_to_dst = pgb_mat_mul(img_to_unit, g->ctm);
                        pgb_composite_surface(rc->surf, &src, src_to_dst, g->ca, g->bm, g->smask, rc->nthreads);
                        pgb_surface_free(&src);
                    }
                    free(dec_alloc);
                }
                rc->n_nums = 0;
                continue;
            }
            case (('T' << 8) | 'd'):
            case (('T' << 8) | 'D'):
                if (nn >= 2) {
                    double tx = rc->nums[nn - 2], ty = rc->nums[nn - 1];
                    rc->tlm.e += tx * rc->tlm.a + ty * rc->tlm.c;
                    rc->tlm.f += tx * rc->tlm.b + ty * rc->tlm.d;
                    rc->tm = rc->tlm;
                }
                rc->n_nums = 0;
                continue;
            case (('T' << 8) | 'm'):
                if (nn >= 6) {
                    rc->tm = (pgb_mat){ rc->nums[nn-6], rc->nums[nn-5], rc->nums[nn-4],
                                        rc->nums[nn-3], rc->nums[nn-2], rc->nums[nn-1] };
                    rc->tlm = rc->tm;
                }
                rc->n_nums = 0;
                continue;
            case (('T' << 8) | 'j'):
            case (('T' << 8) | 'J'):
                if (!rc->has_str) {
                    rc->n_nums = 0;
                    continue;
                }
                break;
            default:
                break;
            }
            dispatch_op(rc, os, 2);
        } else if (olen > 0) {
            dispatch_op(rc, os, olen);
        } else {
            p++;
        }
    }

    free(merged);
}

/* ============================================================================
 * Parallel ASCII-to-Binary Content Stream Pre-Lexer (Astra Pass 1 §5.3 + Pass 2 §3.2)
 *   - Splits large decompressed content chunks (>= 256 KiB) on newline boundaries
 *   - Pre-parses ASCII numbers & hot vector/color/text ops IN PARALLEL across all cores
 *   - Emits compact binary ops; any rare/complex statement emits PL_RAW -> exact fallback
 *   - Any unbalanced string/array/dict/BI slice automatically falls back to serial parser
 *   - Crushes 350 MB vector streams (abismo, ovillo, cebolla) by ~4-5x with 0% ISO risk!
 * ============================================================================ */
enum {
    PL_M = 1, PL_L, PL_C, PL_RE, PL_H, PL_F, PL_S,
    PL_RG, PL_RG_S, PL_G, PL_G_S, PL_W, PL_Q, PL_Q_END, PL_CM,
    PL_W_CLIP, PL_W_CLIP_EO, PL_N, PL_TEXT_BLK, PL_RAW
};

typedef struct pl_text_blk {
    double fsz, tma, tmb;
    uint32_t off, len;
} pl_text_blk;

typedef struct prelex_slice {
    const uint8_t *buf;
    size_t start, stop;
    uint8_t *ops;
    size_t len, cap;
    bool fallback;
} prelex_slice;

static inline bool pl_reserve(prelex_slice *s, size_t need) {
    if (PGB_LIKELY(s->len + need <= s->cap)) return true;
    size_t nc = s->cap ? s->cap * 2u : 65536u;
    while (nc < s->len + need) nc *= 2u;
    uint8_t *nb = (uint8_t *)realloc(s->ops, nc);
    if (!nb) { s->fallback = true; return false; }
    s->ops = nb;
    s->cap = nc;
    return true;
}

static inline void pl_emit_u8(prelex_slice *s, uint8_t v) {
    if (pl_reserve(s, 1)) s->ops[s->len++] = v;
}

static inline void pl_emit_bytes(prelex_slice *s, uint8_t tag, const void *data, size_t n) {
    if (pl_reserve(s, 1 + n)) {
        s->ops[s->len++] = tag;
        memcpy(s->ops + s->len, data, n);
        s->len += n;
    }
}

static inline void pl_emit_raw(prelex_slice *s, size_t off, size_t rlen) {
    if (rlen == 0) return;
    uint32_t pair[2] = { (uint32_t)off, (uint32_t)rlen };
    pl_emit_bytes(s, PL_RAW, pair, 8);
}

static void prelex_slice_task(int idx, int wid, void *v) {
    (void)wid;
    prelex_slice *slices = (prelex_slice *)v;
    prelex_slice *s = &slices[idx];
    const uint8_t *buf = s->buf;
    const uint8_t *p = buf + s->start;
    const uint8_t *end = buf + s->stop;

    size_t init_cap = (s->stop - s->start) / 2u + 4096u;
    s->ops = (uint8_t *)malloc(init_cap);
    s->cap = s->ops ? init_cap : 0;
    s->len = 0;
    s->fallback = (!s->ops);
    if (s->fallback) return;

    double nums[64];
    int nn = 0;
    bool has_other_operand = false;
    const uint8_t *stmt_start = p;

    while (p < end && !s->fallback) {
        uint8_t c = *p;
        if (c <= ' ') {
            p++;
            if (nn == 0 && !has_other_operand) stmt_start = p;
            continue;
        }
        if (c == '%') {
            p++;
            while (p < end && *p != '\n' && *p != '\r') p++;
            if (nn == 0 && !has_other_operand) stmt_start = p;
            continue;
        }
        if ((c >= '0' && c <= '9') || c == '-' || c == '+' || c == '.') {
            const uint8_t *ns = p;
            for (;;) {
                double val = 0.0;
                const uint8_t *np = pgb_fast_parse_double(p, end, &val);
                if (PGB_UNLIKELY(np == p)) break;
                if (nn < 64) nums[nn++] = val;
                p = np;
                while (p < end && *p <= ' ') p++;
                if (p >= end) break;
                uint8_t nc = *p;
                if (!((nc >= '0' && nc <= '9') || nc == '-' || nc == '+' || nc == '.')) break;
            }
            if (PGB_UNLIKELY(p == ns)) { s->fallback = true; break; }
            continue;
        }
        if (c == '[') {
            has_other_operand = true;
            p++;
            int depth = 1;
            while (p < end && depth > 0) {
                uint8_t ch = *p++;
                if (ch == '[') depth++;
                else if (ch == ']') depth--;
                else if (ch == '(') {
                    int pd = 1;
                    while (p < end && pd > 0) {
                        uint8_t sc = *p++;
                        if (sc == '\\' && p < end) p++;
                        else if (sc == '(') pd++;
                        else if (sc == ')') pd--;
                    }
                    if (pd != 0) { s->fallback = true; break; }
                } else if (ch == '%') {
                    while (p < end && *p != '\n' && *p != '\r') p++;
                }
            }
            if (depth != 0) { s->fallback = true; break; }
            continue;
        }
        if (c == '(') {
            has_other_operand = true;
            p++;
            int pd = 1;
            while (p < end && pd > 0) {
                uint8_t sc = *p++;
                if (sc == '\\' && p < end) p++;
                else if (sc == '(') pd++;
                else if (sc == ')') pd--;
            }
            if (pd != 0) { s->fallback = true; break; }
            continue;
        }
        if (c == '<') {
            has_other_operand = true;
            if (p + 1 < end && p[1] == '<') {
                int dd = 1; p += 2;
                while (p + 1 < end && dd > 0) {
                    if (p[0] == '<' && p[1] == '<') { dd++; p += 2; }
                    else if (p[0] == '>' && p[1] == '>') { dd--; p += 2; }
                    else p++;
                }
                if (dd != 0) { s->fallback = true; break; }
            } else {
                p++;
                while (p < end && *p != '>') p++;
                if (p >= end) { s->fallback = true; break; }
                p++;
            }
            continue;
        }
        if (c == '/') {
            has_other_operand = true;
            p++;
            while (p < end && *p > ' ' && *p != '/' && *p != '[' && *p != ']' &&
                   *p != '(' && *p != ')' && *p != '<' && *p != '>' && *p != '%') p++;
            continue;
        }
        if (c == ']' || c == ')' || c == '>') {
            s->fallback = true;
            break;
        }

        const uint8_t *os = p;
        while (p < end && *p > ' ' && *p != '/' && *p != '[' && *p != ']' &&
               *p != '(' && *p != ')' && *p != '<' && *p != '>' && *p != '%') p++;
        size_t olen = (size_t)(p - os);

        if (olen == 2 && os[0] == 'B' && os[1] == 'I') {
            /* Inline image binary data -> bail safely to exact serial parser */
            s->fallback = true;
            break;
        }

        /* Fast self-contained BT ... ET text block pre-scan (1.4M tiny labels in abismo!) */
        if (!has_other_operand && nn == 0 && olen == 2 && os[0] == 'B' && os[1] == 'T') {
            const uint8_t *tp = p;
            const uint8_t *tlim = (p + 384 < end) ? (p + 384) : end;
            double fsz = 0.0, tma = 1.0, tmb = 0.0;
            bool has_tf = false, found_et = false, simple = true;
            double tnums[16]; int tnn = 0;
            while (tp < tlim) {
                uint8_t tc = *tp;
                if (tc <= ' ') { tp++; continue; }
                if (tc == '%') { tp++; while (tp < tlim && *tp != '\n' && *tp != '\r') tp++; continue; }
                if ((tc >= '0' && tc <= '9') || tc == '-' || tc == '+' || tc == '.') {
                    double tv = 0.0;
                    const uint8_t *tnp = pgb_fast_parse_double(tp, tlim, &tv);
                    if (tnp == tp) { simple = false; break; }
                    if (tnn < 16) tnums[tnn++] = tv;
                    tp = tnp; continue;
                }
                if (tc == '/') {
                    tp++;
                    while (tp < tlim && *tp > ' ' && *tp != '/' && *tp != '[' && *tp != ']' &&
                           *tp != '(' && *tp != ')' && *tp != '<' && *tp != '>' && *tp != '%') tp++;
                    continue;
                }
                if (tc == '(') {
                    tp++; int pd = 1;
                    while (tp < tlim && pd > 0) {
                        uint8_t sc = *tp++;
                        if (sc == '\\' && tp < tlim) tp++;
                        else if (sc == '(') pd++;
                        else if (sc == ')') pd--;
                    }
                    if (pd != 0) { simple = false; break; }
                    continue;
                }
                if (tc == '<') {
                    if (tp + 1 < tlim && tp[1] == '<') { simple = false; break; }
                    tp++;
                    while (tp < tlim && *tp != '>') tp++;
                    if (tp >= tlim) { simple = false; break; }
                    tp++; continue;
                }
                const uint8_t *tos = tp;
                while (tp < tlim && *tp > ' ' && *tp != '/' && *tp != '[' && *tp != ']' &&
                       *tp != '(' && *tp != ')' && *tp != '<' && *tp != '>' && *tp != '%') tp++;
                size_t tol = (size_t)(tp - tos);
                if (tol == 2 && tos[0] == 'E' && tos[1] == 'T') {
                    found_et = true;
                    break;
                } else if (tol == 2 && tos[0] == 'T' && tos[1] == 'f' && tnn >= 1) {
                    fsz = tnums[tnn - 1]; has_tf = true; tnn = 0;
                } else if (tol == 2 && tos[0] == 'T' && tos[1] == 'm' && tnn >= 6) {
                    tma = tnums[tnn - 6]; tmb = tnums[tnn - 5]; tnn = 0;
                } else if (tol == 2 && tos[0] == 'T' && (tos[1] == 'd' || tos[1] == 'D')) {
                    tnn = 0;
                } else if (tol == 2 && tos[0] == 'T' && (tos[1] == 'j' || tos[1] == 'J')) {
                    tnn = 0;
                } else {
                    simple = false;
                    break;
                }
            }
            if (simple && found_et && has_tf) {
                pl_text_blk blk = {
                    fsz, tma, tmb, (uint32_t)(stmt_start - buf), (uint32_t)(tp - stmt_start)
                };
                pl_emit_bytes(s, PL_TEXT_BLK, &blk, sizeof(blk));
                p = tp;
                stmt_start = p;
                continue;
            }
        }

        if (!has_other_operand) {
            if (olen == 1) {
                uint8_t oc = os[0];
                if (oc == 'l' && nn >= 2) {
                    pl_emit_bytes(s, PL_L, &nums[nn - 2], 16);
                    nn = 0; stmt_start = p; continue;
                } else if (oc == 'm' && nn >= 2) {
                    pl_emit_bytes(s, PL_M, &nums[nn - 2], 16);
                    nn = 0; stmt_start = p; continue;
                } else if (oc == 'c' && nn >= 6) {
                    pl_emit_bytes(s, PL_C, &nums[nn - 6], 48);
                    nn = 0; stmt_start = p; continue;
                } else if (oc == 'h' && nn == 0) {
                    pl_emit_u8(s, PL_H);
                    stmt_start = p; continue;
                } else if (oc == 'f' && nn == 0) {
                    pl_emit_u8(s, PL_F);
                    stmt_start = p; continue;
                } else if (oc == 'S' && nn == 0) {
                    pl_emit_u8(s, PL_S);
                    stmt_start = p; continue;
                } else if (oc == 'W' && nn == 0) {
                    pl_emit_u8(s, PL_W_CLIP);
                    stmt_start = p; continue;
                } else if (oc == 'n' && nn == 0) {
                    pl_emit_u8(s, PL_N);
                    stmt_start = p; continue;
                } else if (oc == 'q' && nn == 0) {
                    pl_emit_u8(s, PL_Q);
                    stmt_start = p; continue;
                } else if (oc == 'Q' && nn == 0) {
                    pl_emit_u8(s, PL_Q_END);
                    stmt_start = p; continue;
                } else if (oc == 'w' && nn >= 1) {
                    pl_emit_bytes(s, PL_W, &nums[nn - 1], 8);
                    nn = 0; stmt_start = p; continue;
                } else if (oc == 'g' && nn >= 1) {
                    float gv = (float)pgb_clampd(nums[nn - 1], 0.0, 1.0);
                    pl_emit_bytes(s, PL_G, &gv, 4);
                    nn = 0; stmt_start = p; continue;
                } else if (oc == 'G' && nn >= 1) {
                    float gv = (float)pgb_clampd(nums[nn - 1], 0.0, 1.0);
                    pl_emit_bytes(s, PL_G_S, &gv, 4);
                    nn = 0; stmt_start = p; continue;
                }
            } else if (olen == 2) {
                uint32_t op2 = ((uint32_t)os[0] << 8) | (uint32_t)os[1];
                if (op2 == (('r' << 8) | 'e') && nn >= 4) {
                    pl_emit_bytes(s, PL_RE, &nums[nn - 4], 32);
                    nn = 0; stmt_start = p; continue;
                } else if (op2 == (('r' << 8) | 'g') && nn >= 3) {
                    float rgb[3] = {
                        (float)pgb_clampd(nums[nn - 3], 0.0, 1.0),
                        (float)pgb_clampd(nums[nn - 2], 0.0, 1.0),
                        (float)pgb_clampd(nums[nn - 1], 0.0, 1.0)
                    };
                    pl_emit_bytes(s, PL_RG, rgb, 12);
                    nn = 0; stmt_start = p; continue;
                } else if (op2 == (('R' << 8) | 'G') && nn >= 3) {
                    float rgb[3] = {
                        (float)pgb_clampd(nums[nn - 3], 0.0, 1.0),
                        (float)pgb_clampd(nums[nn - 2], 0.0, 1.0),
                        (float)pgb_clampd(nums[nn - 1], 0.0, 1.0)
                    };
                    pl_emit_bytes(s, PL_RG_S, rgb, 12);
                    nn = 0; stmt_start = p; continue;
                } else if (op2 == (('c' << 8) | 'm') && nn >= 6) {
                    pl_emit_bytes(s, PL_CM, &nums[nn - 6], 48);
                    nn = 0; stmt_start = p; continue;
                } else if (op2 == (('W' << 8) | '*') && nn == 0) {
                    pl_emit_u8(s, PL_W_CLIP_EO);
                    stmt_start = p; continue;
                }
            }
        }

        pl_emit_raw(s, (size_t)(stmt_start - buf), (size_t)(p - stmt_start));
        nn = 0;
        has_other_operand = false;
        stmt_start = p;
    }

    if (nn > 0 || has_other_operand) {
        /* Leftover operands at slice boundary -> fall back cleanly */
        s->fallback = true;
    }
}

/* Inline fast sub-pixel Shoelace fill for tiny 3..16-vertex single-subpath polygons (1M buildings in abismo!) */
static inline bool try_fast_subpixel_fill(render_ctx *rc, const gs_state *g) {
    if (rc->path.has_deferred_cubics || rc->path.subs_len != 1) return false;
    uint32_t n = rc->path.subs[0].count;
    if (n < 3 || n > 16 || g->bm != PGB_BM_NORMAL || rc->surf->clip || g->smask) return false;
    const pgb_pt *pts = rc->path.pts + rc->path.subs[0].start;
    float ma = (float)g->ctm.a, mb = (float)g->ctm.b, mc = (float)g->ctm.c, md = (float)g->ctm.d;
    float me = (float)g->ctm.e, mf = (float)g->ctm.f;
    float tx[16], ty[16];
    float minx = 1e30f, miny = 1e30f, maxx = -1e30f, maxy = -1e30f;
    for (uint32_t i = 0; i < n; i++) {
        float px = pts[i].x, py = pts[i].y;
        float dx = ma * px + mc * py + me;
        float dy = mb * px + md * py + mf;
        tx[i] = dx; ty[i] = dy;
        if (dx < minx) minx = dx;
        if (dx > maxx) maxx = dx;
        if (dy < miny) miny = dy;
        if (dy > maxy) maxy = dy;
    }
    int W = rc->surf->w, H = rc->surf->h;
    if (maxx <= 0.0f || minx >= (float)W || maxy <= 0.0f || miny >= (float)H) return true;
    if ((maxx - minx) > 1.0f || (maxy - miny) > 1.0f) return false;
    float area2 = 0.0f;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t j = (i + 1 == n) ? 0 : i + 1;
        area2 += tx[i] * ty[j] - tx[j] * ty[i];
    }
    float poly_area = 0.5f * fabsf(area2);
    if (poly_area <= 1e-7f) return true;
    float cx = 0.5f * (minx + maxx), cy = 0.5f * (miny + maxy);
    int ix = (int)cx, iy = (int)cy;
    if (cx < 0.0f) ix--;
    if (cy < 0.0f) iy--;
    if ((unsigned)ix < (unsigned)W && (unsigned)iy < (unsigned)H) {
        ensure_bg_cleared(rc);
        float cov = poly_area > 1.0f ? 1.0f : poly_area;
        uint32_t sa = (uint32_t)(cov * g->ca * 255.0f + 0.5f);
        if (sa > 0) {
            uint32_t inv = 255u - sa;
            uint32_t sr = (uint32_t)(g->fr * (float)sa + 0.5f);
            uint32_t sg = (uint32_t)(g->fg * (float)sa + 0.5f);
            uint32_t sb = (uint32_t)(g->fb * (float)sa + 0.5f);
            uint8_t *dp = rc->surf->rgba + ((size_t)iy * (size_t)W + (size_t)ix) * 4u;
            uint32_t t0 = dp[0] * inv + 128u; dp[0] = (uint8_t)(sr + ((t0 + (t0 >> 8)) >> 8));
            uint32_t t1 = dp[1] * inv + 128u; dp[1] = (uint8_t)(sg + ((t1 + (t1 >> 8)) >> 8));
            uint32_t t2 = dp[2] * inv + 128u; dp[2] = (uint8_t)(sb + ((t2 + (t2 >> 8)) >> 8));
            uint32_t t3 = dp[3] * inv + 128u; dp[3] = (uint8_t)(sa + ((t3 + (t3 >> 8)) >> 8));
        }
    }
    return true;
}

static void exec_content_parallel_prelex(render_ctx *rc, const uint8_t *chunk, size_t chunk_len) {
    /* First splice any leftover tail from the previous chunk */
    if (rc->tail_len > 0) {
        size_t take = 0;
        while (take < chunk_len && take < 4096 && chunk[take] != '\n' && chunk[take] != '\r' && chunk[take] != ' ') {
            take++;
        }
        if (take < chunk_len && (chunk[take] == '\n' || chunk[take] == '\r' || chunk[take] == ' ')) take++;
        if (rc->tail_len + take <= sizeof(rc->tail)) {
            uint8_t splice_buf[8192];
            size_t slen = rc->tail_len + take;
            memcpy(splice_buf, rc->tail, rc->tail_len);
            if (take > 0) memcpy(splice_buf + rc->tail_len, chunk, take);
            rc->tail_len = 0;
            chunk += take;
            chunk_len -= take;
            exec_content_bytes(rc, splice_buf, slen, true);
        }
    }
    if (chunk_len < 256 * 1024 || rc->in_text || rc->in_array || rc->n_nums > 0 || rc->has_str) {
        exec_content_bytes(rc, chunk, chunk_len, false);
        return;
    }

    /* Hold back safe trailing tail after the last newline */
    size_t parse_end = chunk_len;
    size_t lim = (chunk_len > 512) ? (chunk_len - 512) : 0;
    size_t cut = chunk_len - 1;
    while (cut > lim && chunk[cut] != '\n' && chunk[cut] != '\r') cut--;
    if (chunk[cut] != '\n' && chunk[cut] != '\r') {
        exec_content_bytes(rc, chunk, chunk_len, false);
        return;
    }
    parse_end = cut + 1;
    size_t rem = chunk_len - parse_end;
    if (rem >= sizeof(rc->tail)) {
        exec_content_bytes(rc, chunk, chunk_len, false);
        return;
    }
    if (rem > 0) {
        memcpy(rc->tail, chunk + parse_end, rem);
        rc->tail_len = rem;
    }

    int nslices = rc->nthreads * 2;
    if (nslices > 16) nslices = 16;
    if (nslices < 2) nslices = 2;

    prelex_slice slices[16];
    memset(slices, 0, sizeof(slices));
    int actual_slices = 0;
    size_t cur = 0;
    for (int i = 0; i < nslices && cur < parse_end; i++) {
        size_t target = ((size_t)(i + 1) * parse_end) / (size_t)nslices;
        size_t stop = parse_end;
        if (i + 1 < nslices && target < parse_end) {
            size_t pos = target;
            while (pos < parse_end && chunk[pos] != '\n') pos++;
            if (pos < parse_end) stop = pos + 1;
        }
        if (stop > cur) {
            slices[actual_slices].buf = chunk;
            slices[actual_slices].start = cur;
            slices[actual_slices].stop = stop;
            actual_slices++;
            cur = stop;
        }
    }
    if (actual_slices < 2) {
        exec_content_bytes(rc, chunk, parse_end, true);
        return;
    }

    pgb_parallel_for(actual_slices, rc->nthreads, prelex_slice_task, slices);

    bool fell_back = false;
    for (int si = 0; si < actual_slices; si++) {
        if (fell_back || slices[si].fallback) {
            fell_back = true;
            exec_content_bytes(rc, chunk + slices[si].start, slices[si].stop - slices[si].start, true);
            continue;
        }
        const uint8_t *op = slices[si].ops;
        const uint8_t *oend = op + slices[si].len;
        while (op < oend) {
            uint8_t tag = *op++;
            switch (tag) {
            case PL_M: {
                double xy[2]; memcpy(xy, op, 16); op += 16;
                pgb_path_moveto(&rc->path, xy[0], xy[1]);
                break;
            }
            case PL_L: {
                double xy[2]; memcpy(xy, op, 16); op += 16;
                pgb_path_lineto(&rc->path, xy[0], xy[1]);
                break;
            }
            case PL_C: {
                double pts[6]; memcpy(pts, op, 48); op += 48;
                pgb_path_curveto(&rc->path, pts[0], pts[1], pts[2], pts[3], pts[4], pts[5]);
                break;
            }
            case PL_RE: {
                double r[4]; memcpy(r, op, 32); op += 32;
                pgb_path_rect(&rc->path, r[0], r[1], r[2], r[3]);
                break;
            }
            case PL_H:
                pgb_path_close(&rc->path);
                break;
            case PL_F: {
                gs_state *g = &rc->stk[rc->sp];
                if (rc->stroke_len == 0 && !rc->clip_pending && !pgb_clip_lt_is_active(rc->lt) &&
                    rc->oc_hidden_depth == 0 && !g->fill_is_pat) {
                    if (!try_fast_subpixel_fill(rc, g)) {
                        pgb_path_ensure_flat(&rc->path);
                        if (rc->bg_pending) {
                            if (g->bm == PGB_BM_NORMAL && g->ca >= 0.999f && !rc->surf->clip && !g->smask &&
                                path_covers_full_surface_opaque_rect(&rc->path, g->ctm, rc->surf->w, rc->surf->h)) {
                                rc->bg_pending = false;
                            } else {
                                ensure_bg_cleared(rc);
                            }
                        }
                        pgb_raster_fill(rc->surf, &rc->path, g->ctm, false,
                                        g->fr, g->fg, g->fb, g->ca, g->bm, g->smask, rc->nthreads);
                    }
                    rc->surf_is_uniform = false;
                    pgb_path_reset(&rc->path);
                } else {
                    end_path(rc, PGB_END_F);
                }
                break;
            }
            case PL_S:
                end_path(rc, PGB_END_S);
                break;
            case PL_W_CLIP:
                rc->clip_pending = true; rc->clip_eo = false;
                break;
            case PL_W_CLIP_EO:
                rc->clip_pending = true; rc->clip_eo = true;
                break;
            case PL_N:
                end_path(rc, PGB_END_N);
                break;
            case PL_RG: {
                float rgb[3]; memcpy(rgb, op, 12); op += 12;
                gs_state *g = &rc->stk[rc->sp];
                g->fr = rgb[0]; g->fg = rgb[1]; g->fb = rgb[2];
                g->fill_is_pat = false;
                g->fill_cs_name[0] = '\0';
                break;
            }
            case PL_RG_S: {
                float rgb[3]; memcpy(rgb, op, 12); op += 12;
                gs_state *g = &rc->stk[rc->sp];
                g->sr = rgb[0]; g->sg = rgb[1]; g->sb = rgb[2];
                g->stroke_cs_name[0] = '\0';
                break;
            }
            case PL_G: {
                float gv; memcpy(&gv, op, 4); op += 4;
                gs_state *g = &rc->stk[rc->sp];
                g->fr = g->fg = g->fb = gv;
                g->fill_is_pat = false;
                g->fill_cs_name[0] = '\0';
                break;
            }
            case PL_G_S: {
                float gv; memcpy(&gv, op, 4); op += 4;
                gs_state *g = &rc->stk[rc->sp];
                g->sr = g->sg = g->sb = gv;
                g->stroke_cs_name[0] = '\0';
                break;
            }
            case PL_W: {
                double lw; memcpy(&lw, op, 8); op += 8;
                rc->stk[rc->sp].lw = lw;
                break;
            }
            case PL_Q: {
                uint8_t qop = 'q';
                dispatch_op(rc, &qop, 1);
                break;
            }
            case PL_Q_END: {
                uint8_t qop = 'Q';
                dispatch_op(rc, &qop, 1);
                break;
            }
            case PL_CM: {
                double m[6]; memcpy(m, op, 48); op += 48;
                gs_state *g = &rc->stk[rc->sp];
                pgb_mat cm = { m[0], m[1], m[2], m[3], m[4], m[5] };
                g->ctm = pgb_mat_mul(cm, g->ctm);
                g->ctm_scale = pgb_mat_scale(g->ctm);
                break;
            }
            case PL_TEXT_BLK: {
                pl_text_blk blk;
                memcpy(&blk, op, sizeof(blk)); op += sizeof(blk);
                if (rc->oc_hidden_depth == 0) {
                    const gs_state *g = &rc->stk[rc->sp];
                    double a = blk.tma * g->ctm.a + blk.tmb * g->ctm.c;
                    double b = blk.tma * g->ctm.b + blk.tmb * g->ctm.d;
                    if (blk.fsz * blk.fsz * (a * a + b * b) >= 0.1225) {
                        exec_content_bytes(rc, chunk + blk.off, blk.len, true);
                    }
                }
                break;
            }
            case PL_RAW: {
                uint32_t pair[2]; memcpy(pair, op, 8); op += 8;
                exec_content_bytes(rc, chunk + pair[0], pair[1], true);
                break;
            }
            default:
                break;
            }
        }
    }

    for (int si = 0; si < actual_slices; si++) free(slices[si].ops);
}

static int content_stream_cb(const uint8_t *data, size_t len, uint64_t byte_offset, void *v) {
    (void)byte_offset;
    render_ctx *rc = (render_ctx *)v;
    if (len >= 256 * 1024 && rc->nthreads > 1) {
        exec_content_parallel_prelex(rc, data, len);
    } else {
        exec_content_bytes(rc, data, len, false);
    }
    return 0;
}

static void run_content_stream_obj(render_ctx *rc, const pgb_obj *stm) {
    if (!stm || stm->type != PGB_OBJ_STREAM) return;
    int pred = 1;
    /* Stream directly through parallel DEFLATE + parallel pre-lexer for huge content streams! */
    if (pgb_stream_is_flate(stm, &pred, NULL, NULL, NULL) && pred <= 1 && stm->u.stm.data_len >= 1536 * 1024) {
        if (rc->doc->fd >= 0) {
            if (rc->nthreads > 1) {
                pgb_inflate_zlib_parallel_stream_fd(rc->doc->fd, stm->u.stm.data_off, stm->u.stm.data_len,
                                                    rc->nthreads, content_stream_cb, rc);
            } else {
                pgb_inflate_zlib_pipelined_fd(rc->doc->fd, stm->u.stm.data_off, stm->u.stm.data_len,
                                              content_stream_cb, rc);
            }
        } else {
            const uint8_t *raw = rc->doc->map + stm->u.stm.data_off;
            pgb_inflate_zlib_parallel_stream(raw, stm->u.stm.data_len, rc->nthreads, content_stream_cb, rc);
        }
    } else {
        uint8_t *dec = NULL; size_t dlen = 0;
        if (pgb_decode_stream(rc->doc, stm, rc->nthreads, &dec, &dlen) == 0) {
            if (dlen >= 256 * 1024 && rc->nthreads > 1) {
                exec_content_parallel_prelex(rc, dec, dlen);
            } else {
                exec_content_bytes(rc, dec, dlen, false);
            }
            free(dec);
        }
    }
    /* Per ISO 32000-1 §7.7.3.3, /Contents [...] streams concatenate continuously with no synthetic newline! */
}

/* ============================================================================
 * Top-level Page Render Entry Point
 * ============================================================================ */
int pgb_render_page_internal(pgb_doc *doc, int page_index, int w, int h,
                             uint32_t bg_rgba, int nthreads, uint8_t *out_rgba) {
    pgb_page_resolved pr;
    if (pgb_resolve_page(doc, page_index, &pr) != 0) return -1;

    double x0 = pr.box.x0, y0 = pr.box.y0, x1 = pr.box.x1, y1 = pr.box.y1;
    if (x1 < x0) { double t = x0; x0 = x1; x1 = t; }
    if (y1 < y0) { double t = y0; y0 = y1; y1 = t; }
    double pw = x1 - x0, ph = y1 - y0;
    if (pw <= 0.0 || ph <= 0.0) { pgb_page_resolved_free(&pr); return -1; }

    /* Compute page-to-device CTM respecting /Rotate (0, 90, 180, 270) */
    int rot = ((pr.box.rotate % 360) + 360) % 360;
    pgb_mat page_to_dev;
    if (rot == 0) {
        double sx = (double)w / pw, sy = (double)h / ph;
        page_to_dev = (pgb_mat){ sx, 0.0, 0.0, -sy, -x0 * sx, y1 * sy };
    } else if (rot == 90) {
        double sx = (double)w / ph, sy = (double)h / pw;
        page_to_dev = (pgb_mat){ 0.0, sy, sx, 0.0, -y0 * sx, -x0 * sy };
    } else if (rot == 180) {
        double sx = (double)w / pw, sy = (double)h / ph;
        page_to_dev = (pgb_mat){ -sx, 0.0, 0.0, sy, x1 * sx, -y0 * sy };
    } else { /* 270 */
        double sx = (double)w / ph, sy = (double)h / pw;
        page_to_dev = (pgb_mat){ 0.0, -sy, -sx, 0.0, y1 * sx, x1 * sy };
    }

    /* Render directly into caller's out_rgba (zero extra 45 MB allocation & memcpy at 4000px zoom!)
     * Defer bg_rgba clear on large surfaces (>= 500k px) so a full-page opaque fill skips redundant 45 MB memset! */
    pgb_surface surf = { w, h, out_rgba, NULL };
    bool defer_bg = ((size_t)w * (size_t)h >= 500000u);
    if (!defer_bg) {
        uint8_t br = (uint8_t)(bg_rgba >> 24);
        uint8_t bg = (uint8_t)(bg_rgba >> 16);
        uint8_t bb = (uint8_t)(bg_rgba >> 8);
        uint8_t ba = (uint8_t)(bg_rgba);
        size_t npx = (size_t)w * (size_t)h;
        if (br == bg && bg == bb && bb == ba) {
            memset(out_rgba, br, npx * 4u);
        } else {
            uint8_t px[4] = { br, bg, bb, ba };
            uint32_t v;
            memcpy(&v, px, 4);
            uint32_t *p32 = (uint32_t *)out_rgba;
            for (size_t i = 0; i < npx; i++) p32[i] = v;
        }
    }

    const pgb_obj *res = pr.resources ? pr.resources : pgb_dict_get(pr.page_dict, "Resources");

    render_ctx rc;
    memset(&rc, 0, sizeof(rc));
    rc.doc = doc;
    rc.surf = &surf;
    rc.resources = res;
    rc.page_to_dev = page_to_dev;
    rc.nthreads = nthreads > 0 ? nthreads : pgb_num_cpus();
    rc.bg_pending = defer_bg;
    rc.bg_rgba = bg_rgba;
    gs_init_default(&rc.stk[0], page_to_dev);
    pgb_path_init(&rc.path);
    rc.lt = pgb_clip_lt_create(w, h, bg_rgba, rc.nthreads);
    rc.surf_is_uniform = true;

    pgb_obj *contents = pgb_dict_get(pr.page_dict, "Contents");
    bool c_owned = false;
    contents = pgb_resolve(doc, contents, &c_owned);
    if (contents) {
        if (contents->type == PGB_OBJ_STREAM) {
            run_content_stream_obj(&rc, contents);
        } else if (contents->type == PGB_OBJ_ARRAY) {
            for (size_t i = 0; i < contents->u.arr.len; i++) {
                bool s_owned = false;
                pgb_obj *stm = pgb_resolve(doc, contents->u.arr.items[i], &s_owned);
                if (stm) run_content_stream_obj(&rc, stm);
                if (s_owned) pgb_obj_free(stm);
            }
        }
        /* Flush any remaining tail tokens, lifetime clip engine, & deferred strokes! */
        exec_content_bytes(&rc, NULL, 0, true);
        materialize_lt_if_active(&rc, false);
        flush_stroke_batch(&rc);
    }
    ensure_bg_cleared(&rc);
    if (c_owned) pgb_obj_free(contents);

    pgb_clip_lt_free(rc.lt);
    free(rc.stroke_batch);
    for (int i = 0; i <= rc.sp; i++) gs_cleanup(&rc.stk[i]);
    pgb_path_free(&rc.path);
    free(surf.clip);
    pgb_page_resolved_free(&pr);
    return 0;
}
