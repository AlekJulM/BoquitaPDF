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
    uint8_t *smask;       /* W*H luminosity/alpha mask (0..255), or NULL (may borrow from doc->smask_cache!) */
    bool smask_owned;
    uint8_t *saved_clip;  /* owned copy of surf->clip saved on `q` */
} gs_state;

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

    /* Text state */
    bool in_text;
    pgb_mat tm;
    pgb_mat tlm;
    double font_size;

    /* Content token operand stack (persistent across streaming chunks!) */
    double nums[64];
    int n_nums;
    double arr_nums[64];
    int n_arr_nums;
    bool in_array;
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

static inline void flush_stroke_batch(render_ctx *rc) {
    if (rc->stroke_len > 0) {
        pgb_raster_stroke_batch(rc->surf, rc->stroke_batch, rc->stroke_len, rc->nthreads);
        rc->stroke_len = 0;
    }
}

static inline void materialize_lt_if_active(render_ctx *rc, bool need_clip_mask) {
    if (PGB_UNLIKELY(pgb_clip_lt_is_active(rc->lt))) {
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

static int render_image_xobject(render_ctx *rc, const pgb_obj *img_obj) {
    int64_t iw = 0, ih = 0, bpc = 8;
    pgb_obj_as_int(pgb_dict_get(img_obj, "Width"), &iw);
    pgb_obj_as_int(pgb_dict_get(img_obj, "Height"), &ih);
    pgb_obj_as_int(pgb_dict_get(img_obj, "BitsPerComponent"), &bpc);
    if (iw <= 0 || ih <= 0 || bpc != 8) return -1;

    int ncomp = 3;
    bool cs_simple = false;
    pgb_obj *cs_raw = pgb_dict_get(img_obj, "ColorSpace");
    bool cs_owned = false;
    pgb_obj *cs = pgb_resolve(rc->doc, cs_raw, &cs_owned);
    if (cs && cs->type == PGB_OBJ_NAME) {
        if (strcmp(cs->u.name, "DeviceRGB") == 0) { ncomp = 3; cs_simple = true; }
        else if (strcmp(cs->u.name, "DeviceGray") == 0) { ncomp = 1; cs_simple = true; }
    }
    if (cs_owned) pgb_obj_free(cs);

    /* Certify identity /Decode array (e.g. absent or [0 1 0 1 0 1]) and absence of per-image masks */
    bool decode_identity = true;
    pgb_obj *dec_raw = pgb_dict_get(img_obj, "Decode");
    bool dec_owned = false;
    pgb_obj *dec_arr = pgb_resolve(rc->doc, dec_raw, &dec_owned);
    if (dec_arr) {
        if (dec_arr->type != PGB_OBJ_ARRAY || dec_arr->u.arr.len != (size_t)(2 * ncomp)) {
            decode_identity = false;
        } else {
            for (int i = 0; i < ncomp; i++) {
                double d0 = 0.0, d1 = 1.0;
                if (!pgb_obj_as_num(dec_arr->u.arr.items[i * 2], &d0) ||
                    !pgb_obj_as_num(dec_arr->u.arr.items[i * 2 + 1], &d1) ||
                    fabs(d0 - 0.0) > 1e-6 || fabs(d1 - 1.0) > 1e-6) {
                    decode_identity = false;
                    break;
                }
            }
        }
    }
    if (dec_owned) pgb_obj_free(dec_arr);

    pgb_obj *im_mask = pgb_dict_get(img_obj, "ImageMask");
    bool has_img_mask = (im_mask && im_mask->type == PGB_OBJ_BOOL && im_mask->u.b) ||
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

    if (cs_simple && decode_identity && !has_img_mask && axis_aligned && total_px >= 4000000ULL &&
        fabs(fmin(x0, x1)) < 1.5 && fabs(fmax(x0, x1) - rc->surf->w) < 1.5 &&
        fabs(fmin(y0, y1)) < 1.5 && fabs(fmax(y0, y1) - rc->surf->h) < 1.5) {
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

    /* General small image path */
    uint8_t *dec = NULL; size_t dlen = 0;
    if (pgb_decode_stream(rc->doc, img_obj, rc->nthreads, &dec, &dlen) != 0) return -1;
    pgb_surface src = pgb_surface_create((int)iw, (int)ih, 0);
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
    free(dec);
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
                uint8_t sa = pgb_f2u8(c->ca);
                pgb_composite_pixel_premul(drow + x * 4,
                                           pgb_f2u8(r * c->ca), pgb_f2u8(gr * c->ca),
                                           pgb_f2u8(b * c->ca), sa, c->bm);
            }
        }
    }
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
    if (!sh) { if (sd_owned) pgb_obj_free(sh_dict); return -1; }

    gs_state *g = &rc->stk[rc->sp];
    int64_t sh_type = 0;
    pgb_obj_as_int(pgb_dict_get(sh, "ShadingType"), &sh_type);

    int res_rc = 0;
    if (sh_type == 5) {
        res_rc = pgb_render_shading_mesh(rc->doc, sh, sh_num, g->ctm, rc->surf,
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
        pgb_mat dom_to_dev = pgb_mat_mul(smat, g->ctm);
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
                            /* Fast path: direct write if opaque Normal unclipped unmasked! */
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
        if (load_func_t2(rc->doc, pgb_dict_get(sh, "Function"), &f2) && pgb_mat_invert(g->ctm, &inv_ctm)) {
            double dx = coords[3] - coords[0], dy = coords[4] - coords[1], dr = coords[5] - coords[2];
            radial_sh_ctx rctx = {
                rc->surf, inv_ctm,
                coords[0], coords[1], coords[2], coords[3], coords[4], coords[5],
                dx, dy, dr, dx * dx + dy * dy - dr * dr,
                ext0, ext1, (fabs(dx) < 1e-9 && fabs(dy) < 1e-9 && fabs(dr) > 1e-9),
                f2, g->ca, g->bm, (g->bm == PGB_BM_NORMAL && g->ca >= 0.999f && !rc->surf->clip)
            };
            int ntasks = (rc->surf->h + 15) / 16;
            if (ntasks <= 1 || (size_t)rc->surf->w * (size_t)rc->surf->h < 16384) {
                for (int i = 0; i < ntasks; i++) radial_sh_band_task(i, 0, &rctx);
            } else {
                pgb_parallel_for(ntasks, rc->nthreads, radial_sh_band_task, &rctx);
            }
        }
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

    /* If we're rendering a simple non-cached top-level SMask form directly (like malla's mform),
     * render directly onto dst when ctm is full-page and bm==Normal! */
    bool direct_ok = (!is_group && bm == PGB_BM_NORMAL && alpha >= 0.999 && !smask && depth == 0);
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
            sub.stk[0] = (gs_state){ full_ctm, pgb_mat_scale(full_ctm), 0, 0, 0, 0, 0, 0, 1.0f, 1.0f, 1.0, 0, 0, {0}, 0, 0.0, PGB_BM_NORMAL, false, {0}, NULL, false, NULL };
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
    int cw = quantize_res_bucket(proj_w, max_dim);
    int ch = quantize_res_bucket(proj_h, max_dim);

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
            sub.stk[0] = (gs_state){ form_to_tex, pgb_mat_scale(form_to_tex), 0, 0, 0, 0, 0, 0, 1.0f, 1.0f, 1.0, 0, 0, {0}, 0, 0.0, PGB_BM_NORMAL, false, {0}, NULL, false, NULL };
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
            if (g->fill_is_pat && rc->resources && g->fill_pat_name[0]) {
                pgb_obj *pd = pgb_dict_get(rc->resources, "Pattern");
                bool pd_o = false; pd = pgb_resolve(rc->doc, pd, &pd_o);
                if (pd) {
                    pgb_obj *pref = pgb_dict_get(pd, g->fill_pat_name);
                    int pnum = (pref && pref->type == PGB_OBJ_REF) ? pref->u.ref.num : 0;
                    bool p_o = false; pgb_obj *po = pgb_resolve(rc->doc, pref, &p_o);
                    if (po) {
                        pgb_render_tiling_pattern(rc->doc, pnum, po, rc->page_to_dev, g->ctm,
                                                  &rc->path, rc->surf, g->ca, g->bm, g->smask, rc->nthreads);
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
        if (rc->lt && rc->sp == 0 && !rc->surf->clip && (pgb_clip_lt_is_active(rc->lt) || rc->surf_is_uniform)) {
            if (pgb_clip_lt_add_clip(rc->lt, &rc->path, g->ctm)) {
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
            materialize_lt_if_active(rc, true);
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
            if (nn >= 1) { g->fr = g->fg = g->fb = (float)pgb_clampd(N[nn - 1], 0.0, 1.0); g->fill_is_pat = false; }
            break;
        case 'G':
            if (nn >= 1) { g->sr = g->sg = g->sb = (float)pgb_clampd(N[nn - 1], 0.0, 1.0); }
            break;
        case 'k':
            if (nn >= 4) {
                double c = N[nn-4], m = N[nn-3], y = N[nn-2], k = N[nn-1];
                g->fr = (float)pgb_clampd((1.0 - c) * (1.0 - k), 0.0, 1.0);
                g->fg = (float)pgb_clampd((1.0 - m) * (1.0 - k), 0.0, 1.0);
                g->fb = (float)pgb_clampd((1.0 - y) * (1.0 - k), 0.0, 1.0);
                g->fill_is_pat = false;
            }
            break;
        case 'K':
            if (nn >= 4) {
                double c = N[nn-4], m = N[nn-3], y = N[nn-2], k = N[nn-1];
                g->sr = (float)pgb_clampd((1.0 - c) * (1.0 - k), 0.0, 1.0);
                g->sg = (float)pgb_clampd((1.0 - m) * (1.0 - k), 0.0, 1.0);
                g->sb = (float)pgb_clampd((1.0 - y) * (1.0 - k), 0.0, 1.0);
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
        } else if (memcmp(os, "RG", 2) == 0 && nn >= 3) {
            g->sr = (float)pgb_clampd(N[nn-3], 0.0, 1.0);
            g->sg = (float)pgb_clampd(N[nn-2], 0.0, 1.0);
            g->sb = (float)pgb_clampd(N[nn-1], 0.0, 1.0);
        } else if (memcmp(os, "cs", 2) == 0) {
            g->fill_is_pat = (strcmp(rc->last_name, "Pattern") == 0);
        } else if (memcmp(os, "CS", 2) == 0) {
            /* stroke colorspace */
        } else if (memcmp(os, "sc", 2) == 0) {
            if (nn >= 3) {
                g->fr = (float)pgb_clampd(N[nn-3], 0.0, 1.0);
                g->fg = (float)pgb_clampd(N[nn-2], 0.0, 1.0);
                g->fb = (float)pgb_clampd(N[nn-1], 0.0, 1.0);
                g->fill_is_pat = false;
            } else if (nn == 1) {
                g->fr = g->fg = g->fb = (float)pgb_clampd(N[0], 0.0, 1.0);
                g->fill_is_pat = false;
            }
        } else if (memcmp(os, "SC", 2) == 0) {
            if (nn >= 3) {
                g->sr = (float)pgb_clampd(N[nn-3], 0.0, 1.0);
                g->sg = (float)pgb_clampd(N[nn-2], 0.0, 1.0);
                g->sb = (float)pgb_clampd(N[nn-1], 0.0, 1.0);
            } else if (nn == 1) {
                g->sr = g->sg = g->sb = (float)pgb_clampd(N[0], 0.0, 1.0);
            }
        } else if (memcmp(os, "gs", 2) == 0) {
            apply_extgstate(rc, rc->last_name);
        } else if (memcmp(os, "sh", 2) == 0) {
            materialize_lt_if_active(rc, true);
            flush_stroke_batch(rc);
            rc->surf_is_uniform = false;
            render_shading(rc, rc->last_name);
        } else if (memcmp(os, "Do", 2) == 0) {
            materialize_lt_if_active(rc, true);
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
        } else if ((memcmp(os, "Td", 2) == 0 || memcmp(os, "TD", 2) == 0) && nn >= 2) {
            pgb_mat tr = { 1, 0, 0, 1, N[nn - 2], N[nn - 1] };
            rc->tlm = pgb_mat_mul(tr, rc->tlm);
            rc->tm = rc->tlm;
        } else if (memcmp(os, "Tm", 2) == 0 && nn >= 6) {
            rc->tm = (pgb_mat){ N[nn-6], N[nn-5], N[nn-4], N[nn-3], N[nn-2], N[nn-1] };
            rc->tlm = rc->tm;
        } else if ((memcmp(os, "Tj", 2) == 0 || memcmp(os, "TJ", 2) == 0) && rc->has_str) {
            pgb_mat t2d = pgb_mat_mul(rc->tm, g->ctm);
            double fpx2 = rc->font_size * rc->font_size * (t2d.a * t2d.a + t2d.b * t2d.b);
            if (fpx2 >= 0.1225) {
                materialize_lt_if_active(rc, true);
                flush_stroke_batch(rc);
                rc->surf_is_uniform = false;
                pgb_raster_text(rc->surf, rc->str_buf, rc->str_len, t2d, rc->font_size,
                                g->fr, g->fg, g->fb, g->ca, g->bm, g->smask);
            }
            rc->has_str = false;
            rc->str_len = 0;
        }
    } else if (olen == 3) {
        if (memcmp(os, "scn", 3) == 0) {
            if (g->fill_is_pat && rc->last_name[0]) {
                snprintf(g->fill_pat_name, sizeof(g->fill_pat_name), "%s", rc->last_name);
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
            if (nn >= 3) {
                g->sr = (float)pgb_clampd(N[nn-3], 0.0, 1.0);
                g->sg = (float)pgb_clampd(N[nn-2], 0.0, 1.0);
                g->sb = (float)pgb_clampd(N[nn-1], 0.0, 1.0);
            } else if (nn == 1) {
                g->sr = g->sg = g->sb = (float)pgb_clampd(N[0], 0.0, 1.0);
            }
        }
    }

    rc->n_nums = 0;
    rc->has_str = false;
    rc->str_len = 0;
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
            if (oc == 'S' && !rc->clip_pending && !pgb_clip_lt_is_active(rc->lt)) {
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
            if (oc == 'f' && rc->stroke_len == 0 && !rc->clip_pending && !pgb_clip_lt_is_active(rc->lt)) {
                gs_state *g = &rc->stk[rc->sp];
                if (!g->fill_is_pat) {
                    pgb_path_ensure_flat(&rc->path);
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
                }
                rc->n_nums = 0;
                continue;
            case (('R' << 8) | 'G'):
                if (nn >= 3) {
                    gs_state *g = &rc->stk[rc->sp];
                    g->sr = (float)pgb_clampd(rc->nums[nn - 3], 0.0, 1.0);
                    g->sg = (float)pgb_clampd(rc->nums[nn - 2], 0.0, 1.0);
                    g->sb = (float)pgb_clampd(rc->nums[nn - 1], 0.0, 1.0);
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
                rc->n_nums = 0;
                continue;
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

static int content_stream_cb(const uint8_t *data, size_t len, uint64_t byte_offset, void *v) {
    (void)byte_offset;
    render_ctx *rc = (render_ctx *)v;
    exec_content_bytes(rc, data, len, false);
    return 0;
}

static void run_content_stream_obj(render_ctx *rc, const pgb_obj *stm) {
    if (!stm || stm->type != PGB_OBJ_STREAM) return;
    int pred = 1;
    /* Stream directly through parallel DEFLATE for huge content streams (e.g. abismo 100 MB -> < 35 MB RAM!) */
    if (pgb_stream_is_flate(stm, &pred, NULL, NULL, NULL) && pred <= 1 && stm->u.stm.data_len >= 1536 * 1024) {
        if (rc->doc->fd >= 0) {
            /* 2-thread pipelined Apple libz ring-buffer: overlaps inflate with serial content parsing in 2 MB RAM! */
            pgb_inflate_zlib_pipelined_fd(rc->doc->fd, stm->u.stm.data_off, stm->u.stm.data_len,
                                          content_stream_cb, rc);
        } else {
            const uint8_t *raw = rc->doc->map + stm->u.stm.data_off;
            pgb_inflate_zlib_parallel_stream(raw, stm->u.stm.data_len, rc->nthreads, content_stream_cb, rc);
        }
    } else {
        uint8_t *dec = NULL; size_t dlen = 0;
        if (pgb_decode_stream(rc->doc, stm, rc->nthreads, &dec, &dlen) == 0) {
            exec_content_bytes(rc, dec, dlen, false);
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

    pgb_surface surf = pgb_surface_create(w, h, bg_rgba);
    if (!surf.rgba) { pgb_page_resolved_free(&pr); return -1; }

    const pgb_obj *res = pr.resources ? pr.resources : pgb_dict_get(pr.page_dict, "Resources");

    render_ctx rc;
    memset(&rc, 0, sizeof(rc));
    rc.doc = doc;
    rc.surf = &surf;
    rc.resources = res;
    rc.page_to_dev = page_to_dev;
    rc.nthreads = nthreads > 0 ? nthreads : pgb_num_cpus();
    rc.stk[0] = (gs_state){
        page_to_dev, pgb_mat_scale(page_to_dev), 0, 0, 0, 0, 0, 0, 1.0f, 1.0f, 1.0, 0, 0, {0}, 0, 0.0,
        PGB_BM_NORMAL, false, {0}, NULL, false, NULL
    };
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
    if (c_owned) pgb_obj_free(contents);

    pgb_clip_lt_free(rc.lt);
    free(rc.stroke_batch);
    for (int i = 0; i <= rc.sp; i++) gs_cleanup(&rc.stk[i]);
    pgb_path_free(&rc.path);

    memcpy(out_rgba, surf.rgba, (size_t)w * (size_t)h * 4u);
    pgb_surface_free(&surf);
    pgb_page_resolved_free(&pr);
    return 0;
}
