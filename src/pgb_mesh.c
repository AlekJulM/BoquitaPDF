#include "pgb_internal.h"

/* ============================================================================
 * Streaming Type 5 (Lattice Gouraud) Mesh Shading Rasterizer
 *   - Streams directly out of parallel DEFLATE in 128-row batches (~2.7 MB)
 *   - Parallelizes each batch across N sub-strips with tight per-strip y-bands
 *     (fits in L2 cache, preserves EXACT PDF painter's order, < 30 MB peak RAM!)
 *   - Caches rendered shading RGBA on `doc` so reused shadings (e.g. SMask)
 *     hit in O(1) with zero recomputation!
 * ============================================================================ */

typedef struct mesh_vtx {
    float x, y;
    uint8_t r, g, b, pad;
} mesh_vtx;

typedef struct mesh_strip_out {
    int y0, y1;
    uint32_t *px;       /* 0 = uncovered, otherwise 0xFFBBGGRR premultiplied opaque */
    size_t cap;         /* reusable pixel capacity across batches */
    uint64_t *tile_vis; /* 8x8 tile 64-bit visibility bitmask for reverse-order culling */
    size_t tile_cap;
    mesh_vtx *row_a;    /* 2-row L1-resident vertex ring (eliminates 18 MB verts_buf DRAM round-trip!) */
    mesh_vtx *row_b;
    size_t row_vcap;
} mesh_strip_out;

static inline void raster_tri_band_rev(const mesh_vtx *a, const mesh_vtx *b, const mesh_vtx *c,
                                       int W, int by0, int by1, uint32_t *band,
                                       uint64_t *tile_vis, int tw) {
    float ax = a->x, ay = a->y;
    float bx = b->x, by = b->y;
    float cx = c->x, cy = c->y;

    float minx = fminf(ax, fminf(bx, cx));
    float maxx = fmaxf(ax, fmaxf(bx, cx));
    float miny = fminf(ay, fminf(by, cy));
    float maxy = fmaxf(ay, fmaxf(by, cy));

    if (maxx < 0.0f || minx >= (float)W || maxy < (float)by0 || miny >= (float)by1) return;

    int ix0 = pgb_ifloorf(minx); if (ix0 < 0) ix0 = 0;
    int ix1 = pgb_ifloorf(maxx); if (ix1 >= W) ix1 = W - 1;
    int iy0 = pgb_ifloorf(miny); if (iy0 < by0) iy0 = by0;
    int iy1 = pgb_ifloorf(maxy); if (iy1 >= by1) iy1 = by1 - 1;
    if (ix0 > ix1 || iy0 > iy1) return;

    /* Fast path: single-pixel bounding box (>80% of dense mesh triangles!).
     * Under reverse painter's order, an already-covered pixel skips area, division, edge tests & shading! */
    if (PGB_LIKELY(ix0 == ix1 && iy0 == iy1)) {
        int ly = iy0 - by0;
        uint32_t *dst_px = band + (size_t)ly * (size_t)W + (size_t)ix0;
        if (PGB_LIKELY(*dst_px != 0u)) return;

        float area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
        if (fabsf(area) < 1e-7f) return;
        if (area < 0.0f) {
            const mesh_vtx *tmp = b; b = c; c = tmp;
            float tx = bx, ty = by; bx = cx; by = cy; cx = tx; cy = ty;
            area = -area;
        }
        float px = (float)ix0 + 0.5f;
        float py = (float)iy0 + 0.5f;
        float w0 = (cx - bx) * (py - by) - (cy - by) * (px - bx);
        if (w0 < 0.0f) return;
        float w1 = (ax - cx) * (py - cy) - (ay - cy) * (px - cx);
        if (w1 < 0.0f) return;
        float w2 = (bx - ax) * (py - ay) - (by - ay) * (px - ax);
        if (w2 < 0.0f) return;
        float inv_area = 1.0f / area;
        w0 *= inv_area; w1 *= inv_area; w2 *= inv_area;
        uint32_t rr = (uint32_t)(w0 * a->r + w1 * b->r + w2 * c->r + 0.5f);
        uint32_t gg = (uint32_t)(w0 * a->g + w1 * b->g + w2 * c->g + 0.5f);
        uint32_t bb = (uint32_t)(w0 * a->b + w1 * b->b + w2 * c->b + 0.5f);
        if (rr > 255u) rr = 255u;
        if (gg > 255u) gg = 255u;
        if (bb > 255u) bb = 255u;
        *dst_px = rr | (gg << 8) | (bb << 16) | 0xFF000000u;
        tile_vis[(size_t)(ly >> 3) * (size_t)tw + (size_t)(ix0 >> 3)] |=
            1ULL << (((ly & 7) << 3) | (ix0 & 7));
        return;
    }

    /* 8x8 hierarchical tile early-out before area/division/edge setup! */
    int tx0 = ix0 >> 3, tx1 = ix1 >> 3;
    int ty0 = (iy0 - by0) >> 3, ty1 = (iy1 - by0) >> 3;
    bool all_full = true;
    for (int ty = ty0; ty <= ty1 && all_full; ty++) {
        const uint64_t *trow = tile_vis + (size_t)ty * (size_t)tw;
        for (int tx = tx0; tx <= tx1; tx++) {
            if (trow[tx] != ~0ULL) { all_full = false; break; }
        }
    }
    if (all_full) return;

    /* Signed 2x area (cross product) */
    float area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
    if (fabsf(area) < 1e-7f) return;

    /* Ensure CCW winding (area > 0) so all 3 edge tests are >= 0 */
    if (area < 0.0f) {
        const mesh_vtx *tmp = b; b = c; c = tmp;
        float tx = bx, ty = by; bx = cx; by = cy; cx = tx; cy = ty;
        area = -area;
    }
    float inv_area = 1.0f / area;

    /* Multi-pixel incremental edge equations with per-pixel reverse-order occlusion skip */
    float dx0 = -(cy - by), dy0 = (cx - bx);
    float dx1 = -(ay - cy), dy1 = (ax - cx);
    float dx2 = -(by - ay), dy2 = (bx - ax);

    float sx = (float)ix0 + 0.5f;
    float sy = (float)iy0 + 0.5f;
    float w0_row = (cx - bx) * (sy - by) - (cy - by) * (sx - bx);
    float w1_row = (ax - cx) * (sy - cy) - (ay - cy) * (sx - cx);
    float w2_row = (bx - ax) * (sy - ay) - (by - ay) * (sx - ax);

    for (int y = iy0; y <= iy1; y++) {
        int ly = y - by0;
        float w0 = w0_row, w1 = w1_row, w2 = w2_row;
        uint32_t *row = band + (size_t)ly * (size_t)W;
        uint64_t *trow = tile_vis + (size_t)(ly >> 3) * (size_t)tw;
        int bit_y = (ly & 7) << 3;
        for (int x = ix0; x <= ix1; x++) {
            if (row[x] == 0u && w0 >= 0.0f && w1 >= 0.0f && w2 >= 0.0f) {
                float u0 = w0 * inv_area, u1 = w1 * inv_area, u2 = w2 * inv_area;
                uint32_t rr = (uint32_t)(u0 * a->r + u1 * b->r + u2 * c->r + 0.5f);
                uint32_t gg = (uint32_t)(u0 * a->g + u1 * b->g + u2 * c->g + 0.5f);
                uint32_t bb = (uint32_t)(u0 * a->b + u1 * b->b + u2 * c->b + 0.5f);
                if (rr > 255u) rr = 255u;
                if (gg > 255u) gg = 255u;
                if (bb > 255u) bb = 255u;
                row[x] = rr | (gg << 8) | (bb << 16) | 0xFF000000u;
                trow[x >> 3] |= 1ULL << (bit_y | (x & 7));
            }
            w0 += dx0; w1 += dx1; w2 += dx2;
        }
        w0_row += dy0; w1_row += dy1; w2_row += dy2;
    }
}

typedef struct mesh_batch_ctx {
    const uint8_t *prev_row;
    const uint8_t *rows_ptr;
    bool has_prev_row;
    int vpr;
    int n_rows; /* total vertex rows in this batch (including 1 overlap row if not first) */
    int bpc_coord;
    size_t vtx_bytes;
    size_t row_bytes;
    double x0, xs, y0, ys;
    double r0, rs, g0, gs, b0, bs;
    pgb_mat ctm;
    bool fast_rgb;
    float fa, fb, fmc, fmd, fe, ff;
    int W, H;
    int n_strips;
    mesh_strip_out *strips;
} mesh_batch_ctx;

static inline const uint8_t *mesh_raw_row_ptr(const mesh_batch_ctx *c, int r) {
    if (c->has_prev_row) {
        return (r == 0) ? c->prev_row : (c->rows_ptr + (size_t)(r - 1) * c->row_bytes);
    }
    return c->rows_ptr + (size_t)r * c->row_bytes;
}

static void mesh_decode_row(const mesh_batch_ctx *c, int r, mesh_vtx *out) {
    const uint8_t *p = mesh_raw_row_ptr(c, r);
    int vpr = c->vpr;
    if (c->fast_rgb) {
        float a = c->fa, b = c->fb, mc = c->fmc, md = c->fmd, e = c->fe, f = c->ff;
        for (int i = 0; i < vpr; i++, p += 7) {
            float ux = (float)(((uint32_t)p[0] << 8) | p[1]);
            float uy = (float)(((uint32_t)p[2] << 8) | p[3]);
            out[i].x = a * ux + mc * uy + e;
            out[i].y = b * ux + md * uy + f;
            out[i].r = p[4];
            out[i].g = p[5];
            out[i].b = p[6];
            out[i].pad = 255;
        }
    } else {
        pgb_mat m = c->ctm;
        int cb = c->bpc_coord / 8;
        for (int i = 0; i < vpr; i++, p += c->vtx_bytes) {
            uint64_t ux = 0, uy = 0;
            for (int k = 0; k < cb; k++) ux = (ux << 8) | p[k];
            for (int k = 0; k < cb; k++) uy = (uy << 8) | p[cb + k];
            double dx = c->x0 + (double)ux * c->xs;
            double dy = c->y0 + (double)uy * c->ys;
            double sx, sy;
            pgb_mat_apply(m, dx, dy, &sx, &sy);
            out[i].x = (float)sx;
            out[i].y = (float)sy;
            const uint8_t *cp = p + 2 * cb;
            out[i].r = pgb_f2u8(c->r0 + (cp[0] / 255.0) * c->rs);
            out[i].g = pgb_f2u8(c->g0 + (cp[1] / 255.0) * c->gs);
            out[i].b = pgb_f2u8(c->b0 + (cp[2] / 255.0) * c->bs);
            out[i].pad = 255;
        }
    }
}

static void mesh_decode_strip_task(int sidx, int wid, void *v) {
    (void)wid;
    mesh_batch_ctx *c = (mesh_batch_ctx *)v;
    int quad_rows = c->n_rows - 1;
    int r0 = (sidx * quad_rows) / c->n_strips;
    int r1 = ((sidx + 1) * quad_rows) / c->n_strips;
    if (r0 >= r1) {
        c->strips[sidx].y0 = 0; c->strips[sidx].y1 = 0;
        return;
    }

    int vpr = c->vpr;
    int W = c->W, H = c->H;

    /* Find tight y-bounds directly from compact 7-byte raw stream (zero verts_buf DRAM!) */
    float miny = (float)H, maxy = 0.0f;
    if (c->fast_rgb && fabsf(c->fb) < 1e-9f) {
        uint32_t min_uy = 65535u, max_uy = 0u;
        for (int r = r0; r <= r1; r++) {
            const uint8_t *p = mesh_raw_row_ptr(c, r);
            for (int i = 0; i < vpr; i++, p += 7) {
                uint32_t uy = ((uint32_t)p[2] << 8) | p[3];
                if (uy < min_uy) min_uy = uy;
                if (uy > max_uy) max_uy = uy;
            }
        }
        float y_a = c->fmd * (float)min_uy + c->ff;
        float y_b = c->fmd * (float)max_uy + c->ff;
        miny = fminf(y_a, y_b);
        maxy = fmaxf(y_a, y_b);
    } else if (c->fast_rgb) {
        float b = c->fb, md = c->fmd, f = c->ff;
        for (int r = r0; r <= r1; r++) {
            const uint8_t *p = mesh_raw_row_ptr(c, r);
            for (int i = 0; i < vpr; i++, p += 7) {
                float ux = (float)(((uint32_t)p[0] << 8) | p[1]);
                float uy = (float)(((uint32_t)p[2] << 8) | p[3]);
                float y = b * ux + md * uy + f;
                if (y < miny) miny = y;
                if (y > maxy) maxy = y;
            }
        }
    } else {
        int cb = c->bpc_coord / 8;
        pgb_mat m = c->ctm;
        for (int r = r0; r <= r1; r++) {
            const uint8_t *p = mesh_raw_row_ptr(c, r);
            for (int i = 0; i < vpr; i++, p += c->vtx_bytes) {
                uint64_t ux = 0, uy = 0;
                for (int k = 0; k < cb; k++) ux = (ux << 8) | p[k];
                for (int k = 0; k < cb; k++) uy = (uy << 8) | p[cb + k];
                double dx = c->x0 + (double)ux * c->xs;
                double dy = c->y0 + (double)uy * c->ys;
                double sx, sy;
                pgb_mat_apply(m, dx, dy, &sx, &sy);
                float y = (float)sy;
                if (y < miny) miny = y;
                if (y > maxy) maxy = y;
            }
        }
    }

    int by0 = pgb_ifloorf(miny); if (by0 < 0) by0 = 0;
    int by1 = pgb_iceilf(maxy) + 1; if (by1 > H) by1 = H;
    if (by0 >= by1) {
        c->strips[sidx].y0 = 0; c->strips[sidx].y1 = 0;
        return;
    }

    if ((size_t)vpr > c->strips[sidx].row_vcap) {
        mesh_vtx *ra = (mesh_vtx *)realloc(c->strips[sidx].row_a, (size_t)vpr * sizeof(mesh_vtx));
        mesh_vtx *rb = (mesh_vtx *)realloc(c->strips[sidx].row_b, (size_t)vpr * sizeof(mesh_vtx));
        if (!ra || !rb) {
            if (ra) c->strips[sidx].row_a = ra;
            if (rb) c->strips[sidx].row_b = rb;
            c->strips[sidx].y0 = 0; c->strips[sidx].y1 = 0;
            return;
        }
        c->strips[sidx].row_a = ra;
        c->strips[sidx].row_b = rb;
        c->strips[sidx].row_vcap = (size_t)vpr;
    }

    size_t need = (size_t)(by1 - by0) * (size_t)W;
    if (need > c->strips[sidx].cap) {
        uint32_t *nb = (uint32_t *)realloc(c->strips[sidx].px, need * sizeof(uint32_t));
        if (!nb) { c->strips[sidx].y0 = 0; c->strips[sidx].y1 = 0; return; }
        c->strips[sidx].px = nb;
        c->strips[sidx].cap = need;
    }
    int tw = (W + 7) >> 3;
    int th = ((by1 - by0) + 7) >> 3;
    size_t need_tiles = (size_t)tw * (size_t)th;
    if (need_tiles > c->strips[sidx].tile_cap) {
        uint64_t *nt = (uint64_t *)realloc(c->strips[sidx].tile_vis, need_tiles * sizeof(uint64_t));
        if (!nt) { c->strips[sidx].y0 = 0; c->strips[sidx].y1 = 0; return; }
        c->strips[sidx].tile_vis = nt;
        c->strips[sidx].tile_cap = need_tiles;
    }
    uint32_t *band = c->strips[sidx].px;
    uint64_t *tile_vis = c->strips[sidx].tile_vis;
    memset(band, 0, need * sizeof(uint32_t));
    memset(tile_vis, 0, need_tiles * sizeof(uint64_t));

    /* Fused L1 2-row vertex decode + quad-culled reverse painter's order rasterization! */
    mesh_vtx *row_hi = c->strips[sidx].row_a;
    mesh_vtx *row_lo = c->strips[sidx].row_b;
    float fW = (float)W, fby0 = (float)by0, fby1 = (float)by1;
    mesh_decode_row(c, r1, row_hi);
    for (int r = r1 - 1; r >= r0; r--) {
        mesh_decode_row(c, r, row_lo);
        for (int i = vpr - 2; i >= 0; i--) {
            const mesh_vtx *v00 = &row_lo[i], *v01 = &row_lo[i + 1];
            const mesh_vtx *v10 = &row_hi[i], *v11 = &row_hi[i + 1];
            /* Quad-level 1-load occlusion early-out (skips both triangles on >85% of dense quads!) */
            float qx0 = fminf(fminf(v00->x, v01->x), fminf(v10->x, v11->x));
            float qx1 = fmaxf(fmaxf(v00->x, v01->x), fmaxf(v10->x, v11->x));
            float qy0 = fminf(fminf(v00->y, v01->y), fminf(v10->y, v11->y));
            float qy1 = fmaxf(fmaxf(v00->y, v01->y), fmaxf(v10->y, v11->y));
            if (qx1 < 0.0f || qx0 >= fW || qy1 < fby0 || qy0 >= fby1) continue;
            int ix0 = (qx0 > 0.0f) ? (int)qx0 : 0;
            int ix1 = (qx1 < fW) ? (int)qx1 : (W - 1);
            int iy0 = (qy0 > fby0) ? (int)qy0 : by0;
            int iy1 = (qy1 < fby1) ? (int)qy1 : (by1 - 1);
            if (PGB_LIKELY(ix0 == ix1 && iy0 == iy1)) {
                if (PGB_LIKELY(band[(size_t)(iy0 - by0) * (size_t)W + (size_t)ix0] != 0u)) continue;
            } else {
                int tx0 = ix0 >> 3, tx1 = ix1 >> 3;
                int ty0 = (iy0 - by0) >> 3, ty1 = (iy1 - by0) >> 3;
                if (PGB_LIKELY(tx0 == tx1 && ty0 == ty1)) {
                    if (PGB_LIKELY(tile_vis[(size_t)ty0 * (size_t)tw + (size_t)tx0] == ~0ULL)) continue;
                }
            }
            /* Exact reverse ISO 32000 Type 5 lattice triangulation: (v01, v11, v10) then (v00, v01, v10) */
            raster_tri_band_rev(v01, v11, v10, W, by0, by1, band, tile_vis, tw);
            raster_tri_band_rev(v00, v01, v10, W, by0, by1, band, tile_vis, tw);
        }
        mesh_vtx *tmp = row_hi; row_hi = row_lo; row_lo = tmp;
    }

    c->strips[sidx].y0 = by0;
    c->strips[sidx].y1 = by1;
}

/* Streaming callback state for Type 5 mesh */
typedef struct mesh_stream_state {
    int vpr;
    int bpc_coord;
    size_t vtx_bytes;
    size_t row_bytes;
    double decode[10];
    pgb_mat ctm;
    int W, H;
    int nthreads;

    /* Accumulate batches of up to BATCH_ROWS complete vertex rows */
    uint8_t *row_buf;
    size_t row_buf_len;
    size_t row_buf_cap;
    uint8_t *prev_row;
    bool has_prev_row;

    /* Reusable strip buffers across batches (zero malloc/free per batch!) */
    mesh_strip_out strips[32];

    uint32_t *out_rgba; /* W * H premultiplied RGBA8 (0xFFBBGGRR or 0) */
} mesh_stream_state;

typedef struct mesh_merge_ctx {
    mesh_strip_out *strips;
    int n_strips;
    uint32_t *out_rgba;
    int W, y0, y1, n_bands;
} mesh_merge_ctx;

static void mesh_merge_band_task(int bidx, int wid, void *v) {
    (void)wid;
    mesh_merge_ctx *m = (mesh_merge_ctx *)v;
    int total_h = m->y1 - m->y0;
    int ry0 = m->y0 + (total_h * bidx) / m->n_bands;
    int ry1 = m->y0 + (total_h * (bidx + 1)) / m->n_bands;
    for (int s = 0; s < m->n_strips; s++) {
        int sy0 = m->strips[s].y0, sy1 = m->strips[s].y1;
        if (sy0 >= sy1 || !m->strips[s].px) continue;
        int y_lo = sy0 > ry0 ? sy0 : ry0;
        int y_hi = sy1 < ry1 ? sy1 : ry1;
        if (y_lo >= y_hi) continue;
        const uint32_t *src = m->strips[s].px;
        for (int y = y_lo; y < y_hi; y++) {
            uint32_t *dst = m->out_rgba + (size_t)y * (size_t)m->W;
            const uint32_t *sr = src + (size_t)(y - sy0) * (size_t)m->W;
            for (int x = 0; x < m->W; x++) {
                if (sr[x]) dst[x] = sr[x];
            }
        }
    }
}

static void mesh_flush_batch(mesh_stream_state *st, const uint8_t *rows_ptr, int n_new_rows) {
    if (n_new_rows <= 0) return;
    int total_rows = n_new_rows + (st->has_prev_row ? 1 : 0);
    if (total_rows < 2) {
        memcpy(st->prev_row, rows_ptr, st->row_bytes);
        st->has_prev_row = true;
        return;
    }

    /* Rasterize `total_rows - 1` quad rows in parallel strips with fused L1 vertex decode! */
    int n_strips = st->nthreads > 0 ? st->nthreads : pgb_num_cpus();
    if (n_strips > total_rows - 1) n_strips = total_rows - 1;
    if (n_strips > 32) n_strips = 32;
    if (n_strips < 1) n_strips = 1;

    double cmax = (double)((1ULL << st->bpc_coord) - 1ULL);
    double x0 = st->decode[0], xs = (st->decode[1] - st->decode[0]) / cmax;
    double y0 = st->decode[2], ys = (st->decode[3] - st->decode[2]) / cmax;
    double r0 = st->decode[4], rs = st->decode[5] - st->decode[4];
    double g0 = st->decode[6], gs = st->decode[7] - st->decode[6];
    double b0 = st->decode[8], bs = st->decode[9] - st->decode[8];
    pgb_mat m = st->ctm;
    bool fast_rgb = (st->bpc_coord == 16 && st->vtx_bytes == 7 &&
                     r0 == 0.0 && rs == 1.0 && g0 == 0.0 && gs == 1.0 && b0 == 0.0 && bs == 1.0);

    mesh_batch_ctx bctx;
    bctx.prev_row = st->prev_row;
    bctx.rows_ptr = rows_ptr;
    bctx.has_prev_row = st->has_prev_row;
    bctx.vpr = st->vpr;
    bctx.n_rows = total_rows;
    bctx.bpc_coord = st->bpc_coord;
    bctx.vtx_bytes = st->vtx_bytes;
    bctx.row_bytes = st->row_bytes;
    bctx.x0 = x0; bctx.xs = xs; bctx.y0 = y0; bctx.ys = ys;
    bctx.r0 = r0; bctx.rs = rs; bctx.g0 = g0; bctx.gs = gs; bctx.b0 = b0; bctx.bs = bs;
    bctx.ctm = m;
    bctx.fast_rgb = fast_rgb;
    bctx.fa = (float)(m.a * xs);
    bctx.fb = (float)(m.b * xs);
    bctx.fmc = (float)(m.c * ys);
    bctx.fmd = (float)(m.d * ys);
    bctx.fe = (float)(m.a * x0 + m.c * y0 + m.e);
    bctx.ff = (float)(m.b * x0 + m.d * y0 + m.f);
    bctx.W = st->W;
    bctx.H = st->H;
    bctx.n_strips = n_strips;
    bctx.strips = st->strips;

    pgb_parallel_for(n_strips, st->nthreads, mesh_decode_strip_task, &bctx);

    /* Save last row for next batch overlap AFTER parallel strips finish reading prev_row! */
    memcpy(st->prev_row, rows_ptr + (size_t)(n_new_rows - 1) * st->row_bytes, st->row_bytes);
    st->has_prev_row = true;

    /* Merge strips onto st->out_rgba in exact painter's order (0 -> n_strips - 1), parallelized by row bands! */
    int merge_y0 = st->H, merge_y1 = 0;
    for (int s = 0; s < n_strips; s++) {
        if (st->strips[s].y0 < st->strips[s].y1 && st->strips[s].px) {
            if (st->strips[s].y0 < merge_y0) merge_y0 = st->strips[s].y0;
            if (st->strips[s].y1 > merge_y1) merge_y1 = st->strips[s].y1;
        }
    }
    if (merge_y0 < merge_y1) {
        int nb = st->nthreads > 0 ? st->nthreads * 2 : pgb_num_cpus() * 2;
        if (nb > merge_y1 - merge_y0) nb = merge_y1 - merge_y0;
        if (nb > 1 && (merge_y1 - merge_y0) >= 32) {
            mesh_merge_ctx mctx = { st->strips, n_strips, st->out_rgba, st->W, merge_y0, merge_y1, nb };
            pgb_parallel_for(nb, st->nthreads, mesh_merge_band_task, &mctx);
        } else {
            for (int s = 0; s < n_strips; s++) {
                int y0 = st->strips[s].y0, y1 = st->strips[s].y1;
                if (y0 >= y1 || !st->strips[s].px) continue;
                const uint32_t *src = st->strips[s].px;
                for (int y = y0; y < y1; y++) {
                    uint32_t *dst = st->out_rgba + (size_t)y * (size_t)st->W;
                    const uint32_t *sr = src + (size_t)(y - y0) * (size_t)st->W;
                    for (int x = 0; x < st->W; x++) {
                        if (sr[x]) dst[x] = sr[x];
                    }
                }
            }
        }
    }
}

static int mesh_chunk_cb(const uint8_t *data, size_t len, uint64_t byte_offset, void *v) {
    (void)byte_offset;
    mesh_stream_state *st = (mesh_stream_state *)v;
    size_t batch_rows = ((size_t)64 << 20) / st->row_bytes;
    batch_rows = batch_rows > 1024 ? 1024 : batch_rows < 2 ? 2 : batch_rows;
    const size_t batch_bytes = batch_rows * st->row_bytes;

    size_t pos = 0;
    while (pos < len) {
        size_t take = len - pos;
        if (st->row_buf_len + take > batch_bytes) take = batch_bytes - st->row_buf_len;
        if (st->row_buf_len + take > st->row_buf_cap) {
            /* Grows with the data that arrives, not with the row length the file declares */
            size_t cap = (st->row_buf_len + take) * 2u;
            if (cap > batch_bytes) cap = batch_bytes;
            uint8_t *grown = (uint8_t *)realloc(st->row_buf, cap);
            if (!grown) return -1;
            st->row_buf = grown;
            st->row_buf_cap = cap;
        }
        memcpy(st->row_buf + st->row_buf_len, data + pos, take);
        st->row_buf_len += take;
        pos += take;

        if (st->row_buf_len >= batch_bytes) {
            int full_rows = (int)(st->row_buf_len / st->row_bytes);
            mesh_flush_batch(st, st->row_buf, full_rows);
            size_t rem = st->row_buf_len - (size_t)full_rows * st->row_bytes;
            if (rem > 0) memmove(st->row_buf, st->row_buf + (size_t)full_rows * st->row_bytes, rem);
            st->row_buf_len = rem;
        }
    }
    return 0;
}

static inline bool mat_exact_eq(pgb_mat a, pgb_mat b) {
    return fabs(a.a - b.a) <= 1e-12 && fabs(a.b - b.b) <= 1e-12 &&
           fabs(a.c - b.c) <= 1e-12 && fabs(a.d - b.d) <= 1e-12 &&
           fabs(a.e - b.e) <= 1e-12 && fabs(a.f - b.f) <= 1e-12;
}

static int render_lattice_general(pgb_doc *doc, const pgb_obj *sh_obj, pgb_mat ctm, pgb_surface *dst,
                                  double alpha, pgb_blend_mode bm, const uint8_t *smask, int nthreads);

int pgb_render_shading_mesh(pgb_doc *doc, const pgb_obj *sh_obj, int sh_obj_num,
                            pgb_mat ctm, pgb_surface *dst,
                            double alpha, pgb_blend_mode bm, const uint8_t *smask,
                            int nthreads) {
    if (!sh_obj || sh_obj->type != PGB_OBJ_STREAM) return -1;
    pgb_cs *mcs = pgb_cs_load(doc, NULL, pgb_dict_get(sh_obj, "ColorSpace"));
    bool rgb8 = (!mcs || (pgb_cs_get_kind(mcs) == PGB_CS_RGB && !pgb_cs_profile(mcs))) && !pgb_dict_get(sh_obj, "Function");
    pgb_cs_free(doc, mcs);
    int64_t bcomp = 8, bcoord = 16;
    pgb_obj_as_int(pgb_dict_val(doc, sh_obj, "BitsPerComponent"), &bcomp);
    pgb_obj_as_int(pgb_dict_val(doc, sh_obj, "BitsPerCoordinate"), &bcoord);
    if (!rgb8 || bcomp != 8 || (bcoord != 8 && bcoord != 16 && bcoord != 32)) {
        return render_lattice_general(doc, sh_obj, ctm, dst, alpha, bm, smask, nthreads);
    }

    double decode[10] = { 0, 1, 0, 1, 0, 1, 0, 1, 0, 1 };
    pgb_obj *dec_arr = pgb_dict_get(sh_obj, "Decode");
    if (dec_arr && dec_arr->type == PGB_OBJ_ARRAY) {
        for (size_t i = 0; i < dec_arr->u.arr.len && i < 10; i++) {
            pgb_obj_as_num(pgb_val(doc, dec_arr->u.arr.items[i]), &decode[i]);
        }
    }

    /* Check texture cache using exact 6-double CTM + exact Decode comparison (zero hash collisions!) */
    uint8_t *cached_rgba = NULL;
    if (sh_obj_num > 0) {
        for (int i = 0; i < doc->tex_cache_len; i++) {
            pgb_tex_cache_entry *e = &doc->tex_cache[i];
            if (e->obj_num == sh_obj_num && e->is_mesh && e->w == dst->w && e->h == dst->h &&
                mat_exact_eq(e->ctm, ctm) && memcmp(e->decode, decode, sizeof(decode)) == 0) {
                e->page_seq = doc->page_seq;
                cached_rgba = e->rgba;
                break;
            }
        }
    }

    uint8_t *mesh_rgba = cached_rgba;
    bool owned_rgba = false;

    if (!mesh_rgba) {
        int64_t sh_type = 0, bpc_coord = 16, bpc_comp = 8, vpr = 0;
        pgb_obj_as_int(pgb_dict_val(doc, sh_obj, "ShadingType"), &sh_type);
        pgb_obj_as_int(pgb_dict_val(doc, sh_obj, "BitsPerCoordinate"), &bpc_coord);
        pgb_obj_as_int(pgb_dict_val(doc, sh_obj, "BitsPerComponent"), &bpc_comp);
        pgb_obj_as_int(pgb_dict_val(doc, sh_obj, "VerticesPerRow"), &vpr);
        if (sh_type != 5 || vpr < 2 || vpr > 1000000 || bpc_comp != 8 || (bpc_coord != 8 && bpc_coord != 16 && bpc_coord != 32)) {
            return -1;
        }

        mesh_rgba = (uint8_t *)calloc((size_t)dst->w * (size_t)dst->h, 4u);
        if (!mesh_rgba) return -1;
        owned_rgba = true;

        size_t vtx_bytes = (size_t)(2 * (bpc_coord / 8) + 3);
        mesh_stream_state st;
        memset(&st, 0, sizeof(st));
        st.vpr = (int)vpr;
        st.bpc_coord = (int)bpc_coord;
        st.vtx_bytes = vtx_bytes;
        st.row_bytes = (size_t)vpr * vtx_bytes;
        memcpy(st.decode, decode, sizeof(decode));
        st.ctm = ctm;
        st.W = dst->w;
        st.H = dst->h;
        st.nthreads = nthreads;
        st.prev_row = (uint8_t *)malloc(st.row_bytes);
        if (!st.prev_row) { free(mesh_rgba); return -1; }
        st.out_rgba = (uint32_t *)mesh_rgba;

        pgb_flate_src f = { .fd = -1 };
        if (pgb_flate_open(doc, sh_obj, nthreads, &f) && f.pred <= 1) {
            if (f.fd >= 0) pgb_inflate_zlib_parallel_stream_fd(f.fd, f.off, f.len, nthreads, mesh_chunk_cb, &st);
            else pgb_inflate_zlib_parallel_stream(f.data, f.len, nthreads, mesh_chunk_cb, &st);
        } else {
            uint8_t *dec = NULL;
            size_t dlen = 0;
            if (pgb_decode_stream(doc, sh_obj, nthreads, &dec, &dlen) == 0) {
                mesh_chunk_cb(dec, dlen, 0, &st);
                free(dec);
            }
        }
        pgb_flate_close(&f);

        /* Flush remaining rows */
        if (st.row_buf_len >= st.row_bytes) {
            int full_rows = (int)(st.row_buf_len / st.row_bytes);
            mesh_flush_batch(&st, st.row_buf, full_rows);
        }
        free(st.row_buf);
        free(st.prev_row);
        for (int s = 0; s < 32; s++) {
            free(st.strips[s].px);
            free(st.strips[s].tile_vis);
            free(st.strips[s].row_a);
            free(st.strips[s].row_b);
        }

        /* Store in doc->tex_cache if space available! */
        if (sh_obj_num > 0 && doc->tex_cache_len < PGB_TEX_CACHE_MAX) {
            pgb_tex_cache_entry *ce = &doc->tex_cache[doc->tex_cache_len++];
            memset(ce, 0, sizeof(*ce));
            ce->obj_num = sh_obj_num;
            ce->w = dst->w;
            ce->h = dst->h;
            ce->is_mesh = true;
            ce->page_seq = doc->page_seq;
            ce->ctm = ctm;
            memcpy(ce->decode, decode, sizeof(decode));
            ce->rgba = mesh_rgba;
            owned_rgba = false;
        }
    }

    /* Fast opaque Normal blit (hits s1 on main page & inside mform!) */
    if (bm == PGB_BM_NORMAL && alpha >= 0.999 && !smask && !dst->clip) {
        pgb_surface_mark_dirty_full(dst);
        const uint32_t *sp = (const uint32_t *)mesh_rgba;
        uint32_t *dp = (uint32_t *)dst->rgba;
        size_t npx = (size_t)dst->w * (size_t)dst->h;
        for (size_t i = 0; i < npx; i++) {
            if (sp[i]) dp[i] = sp[i];
        }
    } else {
        /* Composite mesh_rgba onto dst with alpha, blend mode, clip, and smask */
        pgb_surface src = { .w = dst->w, .h = dst->h, .rgba = mesh_rgba };
        pgb_composite_surface(dst, &src, pgb_mat_ident(), alpha, bm, smask, nthreads);
    }

    if (owned_rgba) free(mesh_rgba);
    return 0;
}

/* ============================================================================
 * ShadingType 4 (Free-Form Gouraud), Type 6 (Coons Patch), Type 7 (Tensor Patch)
 * ============================================================================ */
typedef struct sh_vtx {
    float x, y;
    uint8_t r, g, b, pad;
    float t; /* function parameter, 0..1 over its range */
} sh_vtx;

typedef struct sh_bitr {
    const uint8_t *data;
    size_t len;
    size_t byte_pos;
    uint64_t buf;
    int bits;
} sh_bitr;

static bool sh_read_bits(sh_bitr *br, int n, uint32_t *out) {
    while (br->bits < n && br->byte_pos < br->len) {
        br->buf = (br->buf << 8) | br->data[br->byte_pos++];
        br->bits += 8;
    }
    if (br->bits < n) return false;
    br->bits -= n;
    *out = (n == 32) ? (uint32_t)(br->buf >> br->bits)
                     : (uint32_t)((br->buf >> br->bits) & ((1ULL << n) - 1ULL));
    return true;
}

static bool sh_read_xy(sh_bitr *br, int bpc_coord, const double *dec, pgb_mat ctm,
                       float *ox, float *oy) {
    uint32_t rx = 0, ry = 0;
    if (!sh_read_bits(br, bpc_coord, &rx) || !sh_read_bits(br, bpc_coord, &ry)) return false;
    double cmax = (bpc_coord == 32) ? 4294967295.0 : (double)((1ULL << bpc_coord) - 1ULL);
    double x = dec[0] + ((double)rx / cmax) * (dec[1] - dec[0]);
    double y = dec[2] + ((double)ry / cmax) * (dec[3] - dec[2]);
    double dx, dy;
    pgb_mat_apply(ctm, x, y, &dx, &dy);
    *ox = (float)dx;
    *oy = (float)dy;
    return true;
}

/* What the components of a mesh vertex mean: colours of `cs`, or the parameter of `ramp` */
typedef struct sh_color {
    pgb_cs *cs;
    pgb_fn *fn;
    int ncomp;              /* values stored per vertex */
    uint32_t *ramp;         /* with a /Function: packed colours over t in [t0, t1] */
    double t0, t1;
} sh_color;
#define SH_RAMP_N 65535

static uint32_t sh_pack(const float rgb[3]) {
    return (uint32_t)pgb_f2u8(rgb[0]) | ((uint32_t)pgb_f2u8(rgb[1]) << 8) |
           ((uint32_t)pgb_f2u8(rgb[2]) << 16) | 0xFF000000u;
}

/* Reads one colour: resolved to RGB, or kept as a parameter when there is a function. */
static bool sh_read_rgb(sh_bitr *br, int bpc_comp, const sh_color *col, const double *dec, sh_vtx *v) {
    double cmax = (double)((1ULL << bpc_comp) - 1ULL);
    double cv[PGB_FN_MAX_OUT] = {0};
    for (int i = 0; i < col->ncomp; i++) {
        uint32_t raw = 0;
        if (!sh_read_bits(br, bpc_comp, &raw)) return false;
        cv[i] = dec[4 + i * 2] + ((double)raw / cmax) * (dec[5 + i * 2] - dec[4 + i * 2]);
    }
    if (col->ramp) {
        double u = col->t1 > col->t0 ? pgb_clampd((cv[0] - col->t0) / (col->t1 - col->t0), 0.0, 1.0) : 0.0;
        v->t = (float)u;
        return true;
    }
    float rgb[3];
    pgb_cs_to_rgb(col->cs, cv, rgb);
    v->r = pgb_f2u8(rgb[0]);
    v->g = pgb_f2u8(rgb[1]);
    v->b = pgb_f2u8(rgb[2]);
    return true;
}

/* Vertex and patch records start on a byte boundary (§8.7.4.5.5) */
static void sh_align(sh_bitr *br) {
    br->bits -= br->bits % 8;
}

/* Forward-painter's-order Gouraud triangle into a premul RGBA surface */
static void raster_tri_fwd(const sh_vtx *a, const sh_vtx *b, const sh_vtx *c,
                           int W, int H, uint32_t *px_buf, const uint32_t *ramp) {
    float ax = a->x, ay = a->y;
    float bx = b->x, by = b->y;
    float cx = c->x, cy = c->y;
    float minx = PGB_MIN(ax, PGB_MIN(bx, cx));
    float maxx = PGB_MAX(ax, PGB_MAX(bx, cx));
    float miny = PGB_MIN(ay, PGB_MIN(by, cy));
    float maxy = PGB_MAX(ay, PGB_MAX(by, cy));
    if (maxx < 0.0f || minx >= (float)W || maxy < 0.0f || miny >= (float)H) return;

    /* Only pixels whose centre can be in it: many triangles are smaller than a pixel and have none */
    int ix0 = (minx > 0.0f) ? pgb_ifloorf(minx + 0.49f) : 0;
    int ix1 = (maxx < (float)W) ? pgb_ifloorf(maxx - 0.49f) : (W - 1);
    int iy0 = (miny > 0.0f) ? pgb_ifloorf(miny + 0.49f) : 0;
    int iy1 = (maxy < (float)H) ? pgb_ifloorf(maxy - 0.49f) : (H - 1);
    if (ix0 > ix1 || iy0 > iy1) return;

    float area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
    if (fabsf(area) < 1e-7f) return;
    if (area < 0.0f) {
        const sh_vtx *tmp = b; b = c; c = tmp;
        float tx = bx, ty = by; bx = cx; by = cy; cx = tx; cy = ty;
        area = -area;
    }
    float inv_area = 1.0f / area;
    float dx0 = -(cy - by), dy0 = (cx - bx);
    float dx1 = -(ay - cy), dy1 = (ax - cx);
    float dx2 = -(by - ay), dy2 = (bx - ax);

    float sx = (float)ix0 + 0.5f, sy = (float)iy0 + 0.5f;
    float w0_row = (cx - bx) * (sy - by) - (cy - by) * (sx - bx);
    float w1_row = (ax - cx) * (sy - cy) - (ay - cy) * (sx - cx);
    float w2_row = (bx - ax) * (sy - ay) - (by - ay) * (sx - ax);

    for (int y = iy0; y <= iy1; y++) {
        float w0 = w0_row, w1 = w1_row, w2 = w2_row;
        uint32_t *row = px_buf + (size_t)y * (size_t)W;
        for (int x = ix0; x <= ix1; x++) {
            if (w0 >= -1e-4f && w1 >= -1e-4f && w2 >= -1e-4f) {
                float u0 = w0 * inv_area, u1 = w1 * inv_area, u2 = w2 * inv_area;
                if (ramp) {
                    float t = u0 * a->t + u1 * b->t + u2 * c->t;
                    row[x] = ramp[t <= 0.0f ? 0 : (t >= 1.0f ? SH_RAMP_N : (int)(t * SH_RAMP_N + 0.5f))];
                    w0 += dx0; w1 += dx1; w2 += dx2;
                    continue;
                }
                uint32_t rr = (uint32_t)(u0 * a->r + u1 * b->r + u2 * c->r + 0.5f);
                uint32_t gg = (uint32_t)(u0 * a->g + u1 * b->g + u2 * c->g + 0.5f);
                uint32_t bb = (uint32_t)(u0 * a->b + u1 * b->b + u2 * c->b + 0.5f);
                if (rr > 255u) rr = 255u;
                if (gg > 255u) gg = 255u;
                if (bb > 255u) bb = 255u;
                row[x] = rr | (gg << 8) | (bb << 16) | 0xFF000000u;
            }
            w0 += dx0; w1 += dx1; w2 += dx2;
        }
        w0_row += dy0; w1_row += dy1; w2_row += dy2;
    }
}

#define SH_DEC_LEN (4 + 2 * PGB_FN_MAX_OUT)

static void sh_color_free(pgb_doc *doc, sh_color *col) {
    pgb_cs_free(doc, col->cs);
    pgb_fn_free(doc, col->fn);
    free(col->ramp);
    memset(col, 0, sizeof(*col));
}

static bool sh_parse_common(pgb_doc *doc, const pgb_obj *sh_obj,
                            int *bpf, int *bpc_coord, int *bpc_comp,
                            sh_color *col, double dec[SH_DEC_LEN]) {
    int64_t f = 8, cc = 16, cp = 8;
    pgb_obj_as_int(pgb_dict_val(doc, sh_obj, "BitsPerFlag"), &f);
    pgb_obj_as_int(pgb_dict_val(doc, sh_obj, "BitsPerCoordinate"), &cc);
    pgb_obj_as_int(pgb_dict_val(doc, sh_obj, "BitsPerComponent"), &cp);
    if ((f != 2 && f != 4 && f != 8) || cc < 1 || cc > 32 || cp < 1 || cp > 16) return false;
    *bpf = (int)f;
    *bpc_coord = (int)cc;
    *bpc_comp = (int)cp;

    memset(col, 0, sizeof(*col));
    for (int i = 0; i < SH_DEC_LEN; i++) dec[i] = (double)(i & 1);
    pgb_obj *da = pgb_dict_get(sh_obj, "Decode");
    bool da_o = false;
    da = pgb_resolve(doc, da, &da_o);
    if (da && da->type == PGB_OBJ_ARRAY) {
        for (size_t i = 0; i < da->u.arr.len && i < SH_DEC_LEN; i++) pgb_obj_as_num(pgb_val(doc, da->u.arr.items[i]), &dec[i]);
    }
    if (da_o) pgb_obj_free(da);

    col->cs = pgb_cs_load(doc, NULL, pgb_dict_get(sh_obj, "ColorSpace"));
    if (!col->cs || pgb_cs_components(col->cs) < 1) { sh_color_free(doc, col); return false; }
    col->ncomp = pgb_cs_components(col->cs);
    if (pgb_dict_get(sh_obj, "Function")) {
        col->fn = pgb_fn_load(doc, pgb_dict_get(sh_obj, "Function"));
        if (!col->fn || pgb_fn_inputs(col->fn) != 1 || pgb_fn_outputs(col->fn) < col->ncomp ||
            !(col->ramp = (uint32_t *)malloc((SH_RAMP_N + 1) * sizeof(uint32_t)))) {
            sh_color_free(doc, col);
            return false;
        }
        col->ncomp = 1;
        col->t0 = dec[4];
        col->t1 = dec[5];
        for (int i = 0; i <= SH_RAMP_N; i++) {
            double t = col->t0 + ((double)i / SH_RAMP_N) * (col->t1 - col->t0), out[PGB_FN_MAX_OUT] = {0};
            float rgb[3];
            pgb_fn_eval(col->fn, &t, 1, out);
            pgb_cs_to_rgb(col->cs, out, rgb);
            col->ramp[i] = sh_pack(rgb);
        }
    }
    return true;
}

static void sh_blit_rgba(pgb_surface *dst, uint8_t *mesh_rgba, double alpha,
                         pgb_blend_mode bm, const uint8_t *smask, int nthreads) {
    if (bm == PGB_BM_NORMAL && alpha >= 0.999 && !smask && !dst->clip) {
        pgb_surface_mark_dirty_full(dst);
        const uint32_t *sp = (const uint32_t *)mesh_rgba;
        uint32_t *dp = (uint32_t *)dst->rgba;
        size_t npx = (size_t)dst->w * (size_t)dst->h;
        for (size_t i = 0; i < npx; i++) {
            if (sp[i]) dp[i] = sp[i];
        }
    } else {
        pgb_surface src = { .w = dst->w, .h = dst->h, .rgba = mesh_rgba };
        pgb_composite_surface(dst, &src, pgb_mat_ident(), alpha, bm, smask, nthreads);
    }
}

int pgb_render_shading_type4(pgb_doc *doc, const pgb_obj *sh_obj,
                             pgb_mat ctm, pgb_surface *dst,
                             double alpha, pgb_blend_mode bm, const uint8_t *smask,
                             int nthreads) {
    int bpf, bpc_coord, bpc_comp;
    double dec[SH_DEC_LEN];
    sh_color col;
    if (!sh_parse_common(doc, sh_obj, &bpf, &bpc_coord, &bpc_comp, &col, dec)) return -1;

    uint8_t *data = NULL;
    size_t dlen = 0;
    if (pgb_decode_stream(doc, sh_obj, nthreads, &data, &dlen) != 0) { sh_color_free(doc, &col); return -1; }

    uint8_t *mesh_rgba = (uint8_t *)calloc((size_t)dst->w * (size_t)dst->h * 4u, 1);
    if (!mesh_rgba) { free(data); sh_color_free(doc, &col); return -1; }
    uint32_t *px_buf = (uint32_t *)mesh_rgba;

    sh_bitr br = { data, dlen, 0, 0, 0 };
    sh_vtx va = {0}, vb = {0}, vc = {0};
    bool has_tri = false;

    for (int iter = 0; iter < 5000000; iter++) {
        uint32_t flag = 0;
        if (!sh_read_bits(&br, bpf, &flag)) break;
        sh_vtx v = {0};
        if (!sh_read_xy(&br, bpc_coord, dec, ctm, &v.x, &v.y)) break;
        if (!sh_read_rgb(&br, bpc_comp, &col, dec, &v)) break;
        sh_align(&br);

        if (flag == 0) {
            uint32_t f1 = 0, f2 = 0;
            sh_vtx v1 = {0}, v2 = {0};
            if (!sh_read_bits(&br, bpf, &f1) || !sh_read_xy(&br, bpc_coord, dec, ctm, &v1.x, &v1.y) ||
                !sh_read_rgb(&br, bpc_comp, &col, dec, &v1)) break;
            sh_align(&br);
            if (!sh_read_bits(&br, bpf, &f2) || !sh_read_xy(&br, bpc_coord, dec, ctm, &v2.x, &v2.y) ||
                !sh_read_rgb(&br, bpc_comp, &col, dec, &v2)) break;
            sh_align(&br);
            va = v; vb = v1; vc = v2;
            has_tri = true;
            raster_tri_fwd(&va, &vb, &vc, dst->w, dst->h, px_buf, col.ramp);
        } else if (flag == 1 && has_tri) {
            va = vb; vb = vc; vc = v;
            raster_tri_fwd(&va, &vb, &vc, dst->w, dst->h, px_buf, col.ramp);
        } else if (flag == 2 && has_tri) {
            vb = vc; vc = v;
            raster_tri_fwd(&va, &vb, &vc, dst->w, dst->h, px_buf, col.ramp);
        } else {
            break;
        }
    }

    free(data);
    sh_blit_rgba(dst, mesh_rgba, alpha, bm, smask, nthreads);
    free(mesh_rgba);
    sh_color_free(doc, &col);
    return 0;
}

/* Type 5 for the depths, colour spaces and functions that the streaming RGB path does not take */
static int render_lattice_general(pgb_doc *doc, const pgb_obj *sh_obj, pgb_mat ctm, pgb_surface *dst,
                                  double alpha, pgb_blend_mode bm, const uint8_t *smask, int nthreads) {
    int bpf, bpc_coord, bpc_comp;
    double dec[SH_DEC_LEN];
    sh_color col;
    int64_t vpr = 0;
    pgb_obj_as_int(pgb_dict_val(doc, sh_obj, "VerticesPerRow"), &vpr);
    if (vpr < 2 || vpr > 1000000 || !sh_parse_common(doc, sh_obj, &bpf, &bpc_coord, &bpc_comp, &col, dec)) return -1;
    uint8_t *data = NULL;
    size_t dlen = 0;
    uint8_t *mesh_rgba = (uint8_t *)calloc((size_t)dst->w * (size_t)dst->h * 4u, 1);
    sh_vtx *rows = (sh_vtx *)calloc((size_t)vpr * 2u, sizeof(sh_vtx));
    int rc = -1;
    if (mesh_rgba && rows && pgb_decode_stream(doc, sh_obj, nthreads, &data, &dlen) == 0) {
        sh_bitr br = { data, dlen, 0, 0, 0 };
        sh_vtx *prev = rows, *cur = rows + vpr;
        for (int64_t r = 0;; r++) {
            int64_t i = 0;
            for (; i < vpr; i++) {
                if (!sh_read_xy(&br, bpc_coord, dec, ctm, &cur[i].x, &cur[i].y) ||
                    !sh_read_rgb(&br, bpc_comp, &col, dec, &cur[i])) break;
                sh_align(&br);
            }
            if (i < vpr) break;
            for (i = 0; r > 0 && i + 1 < vpr; i++) {
                raster_tri_fwd(&prev[i], &prev[i + 1], &cur[i], dst->w, dst->h, (uint32_t *)mesh_rgba, col.ramp);
                raster_tri_fwd(&prev[i + 1], &cur[i + 1], &cur[i], dst->w, dst->h, (uint32_t *)mesh_rgba, col.ramp);
            }
            sh_vtx *t = prev; prev = cur; cur = t;
        }
        sh_blit_rgba(dst, mesh_rgba, alpha, bm, smask, nthreads);
        rc = 0;
    }
    free(data);
    free(rows);
    free(mesh_rgba);
    sh_color_free(doc, &col);
    return rc;
}

static inline void eval_cubic_pt(float x0, float y0, float x1, float y1,
                                 float x2, float y2, float x3, float y3,
                                 float t, float *ox, float *oy) {
    float it = 1.0f - t;
    float b0 = it * it * it;
    float b1 = 3.0f * it * it * t;
    float b2 = 3.0f * it * t * t;
    float b3 = t * t * t;
    *ox = b0 * x0 + b1 * x1 + b2 * x2 + b3 * x3;
    *oy = b0 * y0 + b1 * y1 + b2 * y2 + b3 * y3;
}

int pgb_render_shading_type67(pgb_doc *doc, const pgb_obj *sh_obj, int sh_type,
                              pgb_mat ctm, pgb_surface *dst,
                              double alpha, pgb_blend_mode bm, const uint8_t *smask,
                              int nthreads) {
    int bpf, bpc_coord, bpc_comp;
    double dec[SH_DEC_LEN];
    sh_color col;
    if (!sh_parse_common(doc, sh_obj, &bpf, &bpc_coord, &bpc_comp, &col, dec)) return -1;

    uint8_t *data = NULL;
    size_t dlen = 0;
    if (pgb_decode_stream(doc, sh_obj, nthreads, &data, &dlen) != 0) { sh_color_free(doc, &col); return -1; }

    uint8_t *mesh_rgba = (uint8_t *)calloc((size_t)dst->w * (size_t)dst->h * 4u, 1);
    if (!mesh_rgba) { free(data); sh_color_free(doc, &col); return -1; }
    uint32_t *px_buf = (uint32_t *)mesh_rgba;

    sh_bitr br = { data, dlen, 0, 0, 0 };
    float px[16] = {0}, py[16] = {0};
    sh_vtx cc[4];
    memset(cc, 0, sizeof(cc));
    bool has_prev = false;
    bool is_tensor = (sh_type == 7);

    enum { GRID_N = 16 };
    sh_vtx grid[(GRID_N + 1) * (GRID_N + 1)];

    for (int iter = 0; iter < 100000; iter++) {
        uint32_t flag = 0;
        if (!sh_read_bits(&br, bpf, &flag)) break;
        if (flag == 0) {
            int npts = is_tensor ? 16 : 12;
            bool ok = true;
            for (int i = 0; i < npts; i++) {
                if (!sh_read_xy(&br, bpc_coord, dec, ctm, &px[i], &py[i])) { ok = false; break; }
            }
            if (!ok) break;
            for (int i = 0; i < 4; i++) {
                if (!sh_read_rgb(&br, bpc_comp, &col, dec, &cc[i])) { ok = false; break; }
            }
            if (!ok) break;
            has_prev = true;
        } else if (flag <= 3 && has_prev) {
            float npx[16] = {0}, npy[16] = {0};
            sh_vtx nc[4];
            memset(nc, 0, sizeof(nc));
            if (flag == 1) {
                for (int k = 0; k < 4; k++) { npx[k] = px[3 + k]; npy[k] = py[3 + k]; }
                nc[0] = cc[1];
                nc[1] = cc[2];
            } else if (flag == 2) {
                for (int k = 0; k < 4; k++) { npx[k] = px[6 + k]; npy[k] = py[6 + k]; }
                nc[0] = cc[2];
                nc[1] = cc[3];
            } else {
                npx[0] = px[9]; npy[0] = py[9];
                npx[1] = px[10]; npy[1] = py[10];
                npx[2] = px[11]; npy[2] = py[11];
                npx[3] = px[0]; npy[3] = py[0];
                nc[0] = cc[3];
                nc[1] = cc[0];
            }
            int npts = is_tensor ? 16 : 12;
            bool ok = true;
            for (int i = 4; i < npts; i++) {
                if (!sh_read_xy(&br, bpc_coord, dec, ctm, &npx[i], &npy[i])) { ok = false; break; }
            }
            if (!ok) break;
            for (int i = 2; i < 4; i++) {
                if (!sh_read_rgb(&br, bpc_comp, &col, dec, &nc[i])) { ok = false; break; }
            }
            if (!ok) break;
            memcpy(px, npx, sizeof(px)); memcpy(py, npy, sizeof(py));
            memcpy(cc, nc, sizeof(cc));
        } else {
            break;
        }

        sh_align(&br);

        float lo_x = px[0], hi_x = px[0], lo_y = py[0], hi_y = py[0];
        for (int i = 1; i < (is_tensor ? 16 : 12); i++) {
            lo_x = PGB_MIN(lo_x, px[i]); hi_x = PGB_MAX(hi_x, px[i]);
            lo_y = PGB_MIN(lo_y, py[i]); hi_y = PGB_MAX(hi_y, py[i]);
        }
        /* It can leave the box of its points, by less than twice their size */
        const float size = PGB_MAX(hi_x - lo_x, hi_y - lo_y), out = 2.0f * size + 1.0f;
        if (hi_x < -out || lo_x > (float)dst->w + out || hi_y < -out || lo_y > (float)dst->h + out) continue;

        /* Evaluate patch on (GRID_N+1) x (GRID_N+1) parametric grid */
        float Bx[4][4], By[4][4];
        if (is_tensor) {
            Bx[0][0] = px[0];  By[0][0] = py[0];
            Bx[0][1] = px[1];  By[0][1] = py[1];
            Bx[0][2] = px[2];  By[0][2] = py[2];
            Bx[0][3] = px[3];  By[0][3] = py[3];
            Bx[1][3] = px[4];  By[1][3] = py[4];
            Bx[2][3] = px[5];  By[2][3] = py[5];
            Bx[3][3] = px[6];  By[3][3] = py[6];
            Bx[3][2] = px[7];  By[3][2] = py[7];
            Bx[3][1] = px[8];  By[3][1] = py[8];
            Bx[3][0] = px[9];  By[3][0] = py[9];
            Bx[2][0] = px[10]; By[2][0] = py[10];
            Bx[1][0] = px[11]; By[1][0] = py[11];
            Bx[1][1] = px[12]; By[1][1] = py[12];
            Bx[1][2] = px[13]; By[1][2] = py[13];
            Bx[2][2] = px[14]; By[2][2] = py[14];
            Bx[2][1] = px[15]; By[2][1] = py[15];
        }

        for (int iv = 0; iv <= GRID_N; iv++) {
            float v = (float)iv / (float)GRID_N;
            float iv1 = 1.0f - v;
            float bv[4] = { iv1*iv1*iv1, 3.0f*iv1*iv1*v, 3.0f*iv1*v*v, v*v*v };
            float d1x = 0, d1y = 0, d2x = 0, d2y = 0;
            if (!is_tensor) {
                eval_cubic_pt(px[0], py[0], px[1], py[1], px[2], py[2], px[3], py[3], v, &d1x, &d1y);
                eval_cubic_pt(px[9], py[9], px[8], py[8], px[7], py[7], px[6], py[6], v, &d2x, &d2y);
            }
            for (int iu = 0; iu <= GRID_N; iu++) {
                float u = (float)iu / (float)GRID_N;
                float iu1 = 1.0f - u;
                float sx = 0, sy = 0;
                if (!is_tensor) {
                    float c1x, c1y, c2x, c2y;
                    eval_cubic_pt(px[0], py[0], px[11], py[11], px[10], py[10], px[9], py[9], u, &c1x, &c1y);
                    eval_cubic_pt(px[3], py[3], px[4], py[4], px[5], py[5], px[6], py[6], u, &c2x, &c2y);
                    float sbx = iu1*iv1*px[0] + iu1*v*px[3] + u*v*px[6] + u*iv1*px[9];
                    float sby = iu1*iv1*py[0] + iu1*v*py[3] + u*v*py[6] + u*iv1*py[9];
                    sx = iv1 * c1x + v * c2x + iu1 * d1x + u * d2x - sbx;
                    sy = iv1 * c1y + v * c2y + iu1 * d1y + u * d2y - sby;
                } else {
                    float bu[4] = { iu1*iu1*iu1, 3.0f*iu1*iu1*u, 3.0f*iu1*u*u, u*u*u };
                    for (int i = 0; i < 4; i++) {
                        for (int j = 0; j < 4; j++) {
                            float w = bu[i] * bv[j];
                            sx += w * Bx[i][j];
                            sy += w * By[i][j];
                        }
                    }
                }
                float rr = iu1*iv1*cc[0].r + iu1*v*cc[1].r + u*v*cc[2].r + u*iv1*cc[3].r;
                float gg = iu1*iv1*cc[0].g + iu1*v*cc[1].g + u*v*cc[2].g + u*iv1*cc[3].g;
                float bb = iu1*iv1*cc[0].b + iu1*v*cc[1].b + u*v*cc[2].b + u*iv1*cc[3].b;
                float tt = iu1*iv1*cc[0].t + iu1*v*cc[1].t + u*v*cc[2].t + u*iv1*cc[3].t;
                grid[iv * (GRID_N + 1) + iu] = (sh_vtx){
                    sx, sy,
                    (uint8_t)(rr + 0.5f), (uint8_t)(gg + 0.5f), (uint8_t)(bb + 0.5f), 0, tt
                };
            }
        }

        for (int iv = 0; iv < GRID_N; iv++) {
            for (int iu = 0; iu < GRID_N; iu++) {
                const sh_vtx *v00 = &grid[iv * (GRID_N + 1) + iu];
                const sh_vtx *v10 = &grid[iv * (GRID_N + 1) + iu + 1];
                const sh_vtx *v01 = &grid[(iv + 1) * (GRID_N + 1) + iu];
                const sh_vtx *v11 = &grid[(iv + 1) * (GRID_N + 1) + iu + 1];
                raster_tri_fwd(v00, v10, v11, dst->w, dst->h, px_buf, col.ramp);
                raster_tri_fwd(v00, v11, v01, dst->w, dst->h, px_buf, col.ramp);
            }
        }
    }

    free(data);
    sh_blit_rgba(dst, mesh_rgba, alpha, bm, smask, nthreads);
    free(mesh_rgba);
    sh_color_free(doc, &col);
    return 0;
}
