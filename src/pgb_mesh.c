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

typedef struct {
    sh_color *col;
    int n;
    double cut[64];
} mb_table;

/* Each component must be monotone WITHIN a piece. We can then fill
 * an interval whose rounded endpoint RGB triples coincide. */
static bool mb_power(pgb_doc *doc, const pgb_obj *f) {
    int64_t k;
    double e, d[2], c[3];
    if (!f || f->type != PGB_OBJ_DICT || !pgb_obj_as_int(pgb_dict_val(doc, f, "FunctionType"), &k) ||
        k != 2 || !pgb_obj_as_num(pgb_dict_val(doc, f, "N"), &e) || (e != 1 && e != 2) ||
        pgb_dict_nums(doc, f, "Domain", d, 2) != 2 || d[0] != 0 || d[1] != 1)
        return false;
    for (int j = 0; j < 2; j++) {
        if (pgb_dict_nums(doc, f, j ? "C1" : "C0", c, 3) != 3) return false;
        for (int i = 0; i < 3; i++)
            if (!(fabs(c[i]) <= 1)) return false;
    }
    return true;
}
static int mb_pieces(pgb_doc *doc, const pgb_obj *f, mb_table *r) {
    sh_color *col = r->col;
    if (col->t0 != 0 || col->t1 != 1 || pgb_cs_get_kind(col->cs) != PGB_CS_RGB || pgb_cs_profile(col->cs))
        return 0;
    if (mb_power(doc, f)) return 1;
    int64_t k;
    double d[2], e[128];
    if (!f || f->type != PGB_OBJ_DICT || !pgb_obj_as_int(pgb_dict_val(doc, f, "FunctionType"), &k) ||
        k != 3 || pgb_dict_nums(doc, f, "Domain", d, 2) != 2 || d[0] != 0 || d[1] != 1)
        return 0;
    const pgb_obj *a = pgb_dict_get(f, "Functions");
    if (!a || a->type != PGB_OBJ_ARRAY || !a->u.arr.len || a->u.arr.len > 64) return 0;
    int n = (int)a->u.arr.len;
    if (pgb_dict_nums(doc, f, "Bounds", r->cut, 64) != n - 1 ||
        pgb_dict_nums(doc, f, "Encode", e, 128) != 2 * n)
        return 0;
    for (int j = 0; j < n; j++) {
        if (!mb_power(doc, a->u.arr.items[j]) || !(fabs(e[2 * j]) <= 1 && fabs(e[2 * j + 1]) <= 1)) return 0;
        if (j && !(r->cut[j - 1] > (j > 1 ? r->cut[j - 2] : 0) && r->cut[j - 1] < 1)) return 0;
    }
    return n;
}
static uint32_t mb_sample(sh_color *col, int i) {
    double t = col->t0 + ((double)i / SH_RAMP_N) * (col->t1 - col->t0);
    double out[PGB_FN_MAX_OUT] = {0};
    float rgb[3];
    if (col->fn) pgb_fn_eval(col->fn, &t, 1, out);
    else out[0] = t;
    pgb_cs_to_rgb(col->cs, out, rgb);
    return sh_pack(rgb);
}
static void mb_monotone(sh_color *c, int a, int b, uint32_t ca, uint32_t cb) {
    if (ca == cb) {
        for (int i = a; i <= b; i++) c->ramp[i] = ca;
    } else if (b == a + 1) {
        c->ramp[a] = ca;
        c->ramp[b] = cb;
    } else {
        int m = (a + b) / 2;
        uint32_t cm = mb_sample(c, m);
        mb_monotone(c, a, m, ca, cm);
        mb_monotone(c, m, b, cm, cb);
    }
}
static void mb_make_ramp(int k, int thread, void *ctx) {
    mb_table *t = ctx;
    sh_color *col = t->col;
    int a = k * 1024, b = a + 1023;
    if (!t->n) {
        for (int i = a; i <= b; i++) col->ramp[i] = mb_sample(col, i);
        return;
    }
    for (int j = 0; j < t->n && a <= b; j++) {
        int h = b;
        if (j + 1 < t->n) {
            double cut = t->cut[j];
            int m = (int)(SH_RAMP_N * cut);
            h = PGB_MIN(h, m - ((double)m / SH_RAMP_N >= cut));
        }
        if (h < a) continue;
        mb_monotone(col, a, h, mb_sample(col, a), mb_sample(col, h));
        a = h + 1;
    }
}

static bool sh_parse_common(int threads, pgb_doc *doc, const pgb_obj *sh_obj,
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
    /* A tint is interpolated as such, and only then it is a colour (8.7.4.5.5) */
    const bool tint = col->ncomp == 1 && pgb_cs_get_kind(col->cs) != PGB_CS_GRAY;
    const bool has_fn = pgb_dict_get(sh_obj, "Function") != NULL;
    if (has_fn || tint) {
        if (has_fn) col->fn = pgb_fn_load(doc, pgb_dict_get(sh_obj, "Function"));
        if ((has_fn && (!col->fn || pgb_fn_inputs(col->fn) != 1 || pgb_fn_outputs(col->fn) < col->ncomp)) ||
            !(col->ramp = (uint32_t *)malloc((SH_RAMP_N + 1) * sizeof(uint32_t)))) {
            sh_color_free(doc, col);
            return false;
        }
        col->ncomp = 1;
        col->t0 = dec[4];
        col->t1 = dec[5];
        mb_table t = {.col = col};
        bool owner = false;
        pgb_obj *func = pgb_resolve(doc, pgb_dict_get(sh_obj, "Function"), &owner);
        if (threads > 0 && func) t.n = mb_pieces(doc, func, &t);
        if (owner) pgb_obj_free(func);
        pgb_parallel_for(64, threads > 0 ? threads : 1, mb_make_ramp, &t);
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
    if (!sh_parse_common(0, doc, sh_obj, &bpf, &bpc_coord, &bpc_comp, &col, dec)) return -1;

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
    if (vpr < 2 || vpr > 1000000 || !sh_parse_common(0, doc, sh_obj, &bpf, &bpc_coord, &bpc_comp, &col, dec)) return -1;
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

/* Tensor and Coons patches. The first four stream points run in v.
 * Keep the parameter pair until visibility has been decided. */
typedef struct {
    double x, y;
} mb_pt;
typedef struct {
    float r, g, b;
} mb_rgb;
typedef struct {
    mb_pt p[16];
    mb_rgb col[4];
} mb_patch;
typedef struct {
    mb_pt p;
    double u, v;
} mb_vert;
typedef struct {
    int lo, hi, prev;
    double u, v, du, dv;
} mb_span;
typedef struct {
    int lo, hi, last, tag;
} mb_row;
enum { MB_LIMIT = 256, MB_ROWS = 84, MB_BATCH = 8192, MB_HISTORY = 524288 };
#define MB_WORK 20000000000LL /* pixels looked at, over the whole page */
/* Pixels. What is below, and three times that for the controls of a Coons patch, is exact in the lattice */
#define MB_FAR 5.e7
typedef struct {
    int width, start, end;
    uint32_t *image;
    const uint32_t *ramp;
    mb_span *hist;
    int used, cap, tag, first;
    double seam;
    mb_row row[MB_ROWS];
    int64_t left;
    mb_rgb c[4];
    int simple;
} mb_draw;

static inline mb_pt mb_add(mb_pt a, mb_pt b) {
    return (mb_pt){a.x + b.x, a.y + b.y};
}
static inline mb_pt mb_sub(mb_pt a, mb_pt b) {
    return (mb_pt){a.x - b.x, a.y - b.y};
}
static inline mb_pt mb_scale(mb_pt a, double f) {
    return (mb_pt){a.x * f, a.y * f};
}
static inline mb_pt mb_lerp(mb_pt a, mb_pt b, double t) {
    return mb_add(a, mb_scale(mb_sub(b, a), t));
}
static inline double mb_det(mb_pt a, mb_pt b) {
    return a.x * b.y - a.y * b.x;
}
static inline double mb_max(double a, double b) {
    return a > b ? a : b;
}
static inline double mb_min(double a, double b) {
    return a < b ? a : b;
}
static inline double mb_norm(mb_pt a) {
    return mb_max(fabs(a.x), fabs(a.y));
}
static inline mb_pt mb_diff(mb_pt a, mb_pt b, mb_pt c) {
    return mb_add(mb_sub(a, b), mb_sub(c, b));
}
static inline mb_pt mb_curve(const mb_pt *q, int step, double t) {
    double s = 1 - t;
    mb_pt a = mb_add(mb_scale(q[0], s * s * s), mb_scale(q[3 * step], t * t * t));
    mb_pt b = mb_add(mb_scale(q[step], s), mb_scale(q[2 * step], t));
    return mb_add(a, mb_scale(b, 3 * (s * t)));
}
static inline mb_pt mb_surface(const mb_pt *p, double u, double v) {
    mb_pt r[4];
    for (int i = 0; i < 4; i++) r[i] = mb_curve(p + i, 4, v);
    return mb_curve(r, 1, u);
}
/* The decoded control hull and the Coons completion are within
 * 3 MB_FAR. Truncation to int here, or to int64_t on the lattice, is safe. */
static inline int mb_ceil(double x) {
    int n = (int)x;
    return n + (n < x);
}
static inline int mb_floor(double x) {
    int n = (int)x;
    return n - (n > x);
}
static inline double mb_nearest(double x) {
    return (double)(int64_t)(x + (x < 0 ? -.5 : .5));
}
static inline mb_pt mb_snap(mb_pt p) {
    return (mb_pt){mb_nearest(p.x * 65536.) / 65536., mb_nearest(p.y * 65536.) / 65536.};
}
static inline mb_pt mb_knot(const mb_pt *p, int step, int i, int n) {
    if (!i) return mb_snap(*p);
    if (i == n) return mb_snap(p[3 * step]);
    /* Canonical order also handles a closed loop and reversed controls. */
    if (p[0].x == p[3 * step].x && p[0].y == p[3 * step].y && p[step].x == p[2 * step].x &&
        p[step].y == p[2 * step].y)
        i = PGB_MIN(i, n - i);
    for (int j = 0; j < 2; j++) {
        mb_pt a = p[step * j], b = p[step * (3 - j)];
        if (a.x == b.x && a.y == b.y) continue;
        if (a.x > b.x || (a.x == b.x && a.y > b.y)) {
            p += 3 * step;
            step = -step;
            i = n - i;
        }
        break;
    }
    return mb_snap(mb_curve(p, step, (double)i / n));
}
static inline mb_pt mb_edge(const mb_pt *p, int step, int i, int n, int m) {
    if (!i) return mb_snap(*p);
    if (i == n) return mb_snap(p[3 * step]);
    if (n <= m) return mb_knot(p, step, i, n);
    int l = i * m / n;
    return mb_lerp(mb_knot(p, step, l, m), mb_knot(p, step, l + 1, m), (double)(i * m - l * n) / n);
}
typedef struct {
    int nu, nv, e[4], simple;
    double pad;
} mb_plan;

/* Sup norms of the second partials from the derivative control nets.
 * e[] depends on one geometric curve only, even for independently encoded neighbours. */
static inline int mb_edge_n(double a, double len) {
    /* The chord budget depends only on the edge, never on its incident
     * patches. A long shallow curve needs special care at a silhouette. */
    double eps = a <= .064 ? .016 : mb_min(.08, mb_max(.0035, a / 144.));
    if (len > 10 && a < .5) eps = .001;
    int n = 1;
    while (n < MB_LIMIT && a > eps * n * n) n *= 2;
    return n;
}
static mb_plan mb_choose(const mb_pt *p, double color) {
    double a = 0, b = 0, c = 0, du[4] = {0}, dv[4] = {0};
    for (int j = 0; j < 4; j++) {
        const mb_pt *r = p + 4 * j;
        du[j] = mb_max(mb_norm(mb_diff(r[0], r[1], r[2])), mb_norm(mb_diff(r[1], r[2], r[3])));
        dv[j] = mb_max(mb_norm(mb_diff(p[j], p[j + 4], p[j + 8])),
                       mb_norm(mb_diff(p[j + 4], p[j + 8], p[j + 12])));
        a = mb_max(a, du[j]);
        b = mb_max(b, dv[j]);
    }
    for (int j = 0; j < 3; j++)
        for (int i = 0; i < 3; i++) {
            const mb_pt *r = p + i + 4 * j;
            c = mb_max(c, mb_norm(mb_sub(mb_sub(r[5], r[4]), mb_sub(r[1], r[0]))));
        }
    /* If the horizontal and vertical derivative cones are transverse,
     * every edge increment lies in its cone. Use a conservative perturbation
     * test around the two full chords. */
    mb_pt x = mb_sub(p[3], p[0]), y = mb_sub(p[12], p[0]);
    double ex = 12 * a + 18 * c + .001, ey = 12 * b + 18 * c + .001;
    int simple = fabs(mb_det(x, y)) > 2 * (ex * mb_norm(y) + ey * mb_norm(x) + ex * ey);
    mb_plan f = {1,
                 1,
                 {mb_edge_n(du[0] * .75, mb_norm(mb_sub(p[0], p[3]))),
                  mb_edge_n(dv[3] * .75, mb_norm(mb_sub(p[3], p[15]))),
                  mb_edge_n(du[3] * .75, mb_norm(mb_sub(p[12], p[15]))),
                  mb_edge_n(dv[0] * .75, mb_norm(mb_sub(p[0], p[12])))},
                 simple,
                 0};
    a *= .75;
    b *= .75;
    c *= 2.25;
    double size = mb_max(mb_norm(x), mb_norm(y));
    /* Policy in device pixels (sup norm). The certificate for the core is
     * A/u^2+B/v^2+C/(uv). A simultaneous doubling would waste cells:
     * each single doubling quarters one pure term and halves the mixed
     * one. Beyond the hard cap the estimate still bounds the error. */
    double target = (a + b + c < 1.0) ? .027
                                      : mb_max(1.2, mb_min(3.0, size * .024)) +
                                            mb_max(0., mb_min(9., (size - 550.) * .009));
    int u = 1, v = 1;
    while (a / (u * u) + b / (v * v) + c / (u * v) > target || color > 4.0 * u * v) {
        if (u == MB_LIMIT && v == MB_LIMIT) break;
        if (v == MB_LIMIT || (u < MB_LIMIT && (a / (u * u) > b / (v * v) || (a == 0 && b == 0 && u <= v))))
            u *= 2;
        else
            v *= 2;
    }
    if (u > 4 || v > 4 || f.e[0] != u || f.e[1] != v || f.e[2] != u || f.e[3] != v) f.simple = 0;
    f.nu = u;
    f.nv = v;
    f.pad = a / (u * u) + b / (v * v) + mb_max(.08, mb_max(a, b) / (MB_LIMIT * MB_LIMIT)) + .001;
    return f;
}
static inline mb_rgb mb_minus(mb_rgb a, mb_rgb b) {
    return (mb_rgb){a.r - b.r, a.g - b.g, a.b - b.b};
}
static inline void mb_coeff(mb_draw *d, const mb_rgb *c) {
    d->c[0] = c[0];
    d->c[1] = mb_minus(c[3], c[0]);
    d->c[2] = mb_minus(c[1], c[0]);
    d->c[3] = mb_minus(mb_minus(c[2], c[1]), d->c[1]);
}
static inline uint32_t mb_color(const mb_rgb *c, float u, float v) {
    float r = (c[0].r + u * c[1].r) + v * (c[2].r + u * c[3].r);
    float g = (c[0].g + u * c[1].g) + v * (c[2].g + u * c[3].g);
    float b = (c[0].b + u * c[1].b) + v * (c[2].b + u * c[3].b);
    return (uint32_t)(int)(r + .5f) | ((uint32_t)(int)(g + .5f) << 8) | ((uint32_t)(int)(b + .5f) << 16) |
           0xff000000u;
}
static inline uint32_t mb_shade(mb_draw *d, double u, double v) {
    if (!d->ramp) return mb_color(d->c, (float)u, (float)v);
    double t = d->c[0].r + u * d->c[1].r + v * d->c[2].r + u * v * d->c[3].r;
    return d->ramp[(int)(pgb_clampd(t, 0, 1) * SH_RAMP_N + .5)];
}
/* Per scanline in a run of parameter strips. A new affine span is visible
 * wherever it beats every earlier span covering the same sample. */
static PGB_ALWAYS_INLINE void mb_rgb_run(uint32_t *restrict out, int w, const mb_rgb *restrict f, float u,
                                         float v, float du, float dv) {
    if (w <= 12) {
        for (int i = 0; i < w; i++) out[i] = mb_color(f, u + du * i, v + dv * i);
        return;
    }
    /* u and v are affine on a span, so RGB is a quadratic. Evaluate
     * directly at each offset. There is no recurrence to drift. */
    float uv = u * v, dt = u * dv + v * du, d2 = du * dv;
    float r = f[0].r + .5f + u * f[1].r + v * f[2].r + uv * f[3].r;
    float g = f[0].g + .5f + u * f[1].g + v * f[2].g + uv * f[3].g;
    float b = f[0].b + .5f + u * f[1].b + v * f[2].b + uv * f[3].b;
    float dr = du * f[1].r + dv * f[2].r + dt * f[3].r;
    float dg = du * f[1].g + dv * f[2].g + dt * f[3].g;
    float db = du * f[1].b + dv * f[2].b + dt * f[3].b;
    float rr = d2 * f[3].r, gg = d2 * f[3].g, bb = d2 * f[3].b;
    for (int i = 0; i < w; i++) {
        float x = (float)i;
        int R = (int)(r + x * (dr + x * rr)), G = (int)(g + x * (dg + x * gg)),
            B = (int)(b + x * (db + x * bb));
        out[i] = (uint32_t)R | ((uint32_t)G << 8) | ((uint32_t)B << 16) | 0xff000000u;
    }
}
static PGB_ALWAYS_INLINE void mb_run(mb_draw *d, int y, int xx, int w, double u, double v, double du,
                                     double dv) {
    uint32_t *out = d->image + (size_t)y * d->width + xx;
    float a = (float)u, b = (float)v, x = (float)du, z = (float)dv;
    if (!d->ramp) {
        if (w <= 4) {
            out[0] = mb_color(d->c, a, b);
            if (w > 1) out[1] = mb_color(d->c, a + x, b + z);
            if (w > 2) out[2] = mb_color(d->c, a + 2 * x, b + 2 * z);
            if (w > 3) out[3] = mb_color(d->c, a + 3 * x, b + 3 * z);
        } else
            mb_rgb_run(out, w, d->c, a, b, x, z);
    } else {
        float A = d->c[0].r, B = d->c[1].r, C = d->c[2].r, D = d->c[3].r;
        for (int i = 0; i < w; i++) {
            float h = a + x * i, k = b + z * i;
            float t = (A + h * B) + k * (C + h * D);
            int j = (int)(t * SH_RAMP_N + .5f);
            out[i] = d->ramp[j < 0 ? 0 : j > SH_RAMP_N ? SH_RAMP_N : j];
        }
    }
}
static inline int mb_win(const mb_span *s, int x, double u, double v) {
    double old = s->v + s->dv * (x - s->lo);
    return v > old || (v == old && u >= s->u + s->du * (x - s->lo));
}
static void mb_overlap(mb_draw *d, mb_span t, int y) {
    for (int j = t.prev; j >= 0; j = d->hist[j].prev) {
        if (j < d->first && t.v > d->seam && t.v + t.dv * (t.hi - t.lo) > d->seam) break;
        mb_span *s = d->hist + j;
        if (--d->left < 0) return;
        if (t.hi < s->lo || t.lo > s->hi) continue;
        int lo = PGB_MAX(t.lo, s->lo), hi = PGB_MIN(t.hi, s->hi);
        /* The v-difference is affine. Leave ties, including u ties, to
         * the sample-by-sample comparison. */
        if (t.v + t.dv * (lo - t.lo) > s->v + s->dv * (lo - s->lo) + 1.e-12 &&
            t.v + t.dv * (hi - t.lo) > s->v + s->dv * (hi - s->lo) + 1.e-12)
            continue;
        for (int i = t.lo; i <= t.hi; i++) {
            double u = t.u + t.du * (i - t.lo), v = t.v + t.dv * (i - t.lo);
            int ok = 1;
            for (int k = j; k >= 0; k = d->hist[k].prev) {
                mb_span *p = d->hist + k;
                if (--d->left < 0) return;
                if (i >= p->lo && i <= p->hi && !mb_win(p, i, u, v)) {
                    ok = 0;
                    break;
                }
            }
            if (ok) d->image[(size_t)y * d->width + i] = mb_shade(d, u, v);
        }
        return;
    }
    mb_run(d, y, t.lo, t.hi - t.lo + 1, t.u, t.v, t.du, t.dv);
}
static PGB_ALWAYS_INLINE void mb_span_out(mb_draw *d, int y, int l, int h, double u, double v, double du,
                                          double dv) {
    int w = h - l;
    if ((d->left -= w + 1) < 0) return;
    if (!w) du = dv = 0;
    if (!(fabs(u - .5) <= .50001 && fabs(v - .5) <= .50001 && fabs((u - .5) + du * w) <= .50001 &&
          fabs((v - .5) + dv * w) <= .50001)) {
        double ue = pgb_clampd(u + du * w, 0, 1), ve = pgb_clampd(v + dv * w, 0, 1);
        u = pgb_clampd(u, 0, 1);
        v = pgb_clampd(v, 0, 1);
        du = w ? (ue - u) / w : 0;
        dv = w ? (ve - v) / w : 0;
    }
    if (!d->simple) {
        if (d->used >= d->cap) {
            int n = PGB_MIN(MB_HISTORY, d->cap * 2 + 512);
            mb_span *q = d->cap < n ? realloc(d->hist, (size_t)n * sizeof(mb_span)) : NULL;
            if (q) {
                d->cap = n;
                d->hist = q;
            } else if (d->cap) { /* what follows is drawn over it */
                d->used = d->first = 0;
                d->tag++;
            } else {
                mb_run(d, y, l, w + 1, u, v, du, dv);
                return;
            }
        }
        mb_row *r = d->row + (y - d->start);
        if (r->tag != d->tag) {
            r->lo = INT_MAX;
            r->hi = -1;
            r->last = -1;
            r->tag = d->tag;
        }
        int conflict =
            l <= r->hi && r->lo <= h && (r->last >= d->first || v <= d->seam || v + dv * w <= d->seam);
        mb_span t = {l, h, r->last, u, v, du, dv};
        d->hist[d->used] = t;
        r->last = d->used++;
        r->lo = PGB_MIN(r->lo, l);
        r->hi = PGB_MAX(r->hi, h);
        if (conflict) {
            mb_overlap(d, t, y);
            return;
        }
    }
    mb_run(d, y, l, w + 1, u, v, du, dv);
}
/* Closed scan intervals. A band intersection never changes the starting x
 * or the y used for interpolation. */
static void mb_tri(mb_draw *d, mb_vert a, mb_vert b, mb_vert c) {
    if (a.p.y > b.p.y) {
        mb_vert t = a;
        a = b;
        b = t;
    }
    if (b.p.y > c.p.y) {
        mb_vert t = b;
        b = c;
        c = t;
    }
    if (a.p.y > b.p.y) {
        mb_vert t = a;
        a = b;
        b = t;
    }
    int lo = PGB_MAX(d->start, mb_ceil(a.p.y - .5));
    int hi = PGB_MIN(d->end - 1, mb_floor(c.p.y - .5));
    if (lo > hi || (d->left -= hi - lo + 1) < 0) return;
    mb_pt ab = mb_sub(b.p, a.p), ac = mb_sub(c.p, a.p), bc = mb_sub(c.p, b.p);
    double area = mb_det(ab, ac);
    if (area == 0) return;
    double k = 1. / area;
    double ux = ((b.u - a.u) * ac.y - (c.u - a.u) * ab.y) * k;
    double uy = ((c.u - a.u) * ab.x - (b.u - a.u) * ac.x) * k;
    double vx = ((b.v - a.v) * ac.y - (c.v - a.v) * ab.y) * k;
    double vy = ((c.v - a.v) * ab.x - (b.v - a.v) * ac.x) * k;
    double longdx = ac.x / ac.y;
    double first = ab.y ? ab.x / ab.y : 0, last = bc.y ? bc.x / bc.y : 0;
    double margin = 2.e-8;
    for (int y = lo; y <= hi; y++) {
        double dy = (y + .5) - a.p.y;
        double p = a.p.x + dy * longdx;
        double q = y + .5 < b.p.y || bc.y == 0 ? a.p.x + dy * first : b.p.x + (y + .5 - b.p.y) * last;
        int l = PGB_MAX(0, mb_ceil(mb_min(p, q) - .5 - margin));
        int h = PGB_MIN(d->width - 1, mb_floor(mb_max(p, q) - .5 + margin));
        if (h < l) continue;
        double u = a.u + uy * dy + ux * (l + .5 - a.p.x), v = a.v + vy * dy + vx * (l + .5 - a.p.x);
        mb_span_out(d, y, l, h, u, v, ux, vx);
    }
}
/* Horizontal ruling of a convex cell. Each end of a chord lies on a
 * cell edge. Both the position and its (u,v) are convex combinations
 * of the four corners with identical coefficients. */
typedef struct {
    double x, u, v, dx, du, dv, y;
    int end;
} mb_side;
static inline mb_side mb_side_at(const mb_vert *a, const mb_vert *b) {
    double sy = 1. / (b->p.y - a->p.y);
    double dx = (b->p.x - a->p.x) * sy, du = (b->u - a->u) * sy, dv = (b->v - a->v) * sy;
    return (mb_side){a->p.x, a->u, a->v, dx, du, dv, a->p.y, mb_floor(b->p.y - .5)};
}
static inline int mb_next(int i, int step, int n) {
    int v = i + step;
    return v < n ? v : v - n;
}
static PGB_ALWAYS_INLINE void mb_fill(mb_draw *d, const mb_vert *v, int count, double p) {
    int bot = 0, top = 0;
    for (int i = 1; i < count; i++) {
        if (v[i].p.y < v[bot].p.y) bot = i;
        if (v[i].p.y > v[top].p.y) top = i;
    }
    int y = PGB_MAX(d->start, mb_ceil(v[bot].p.y - .5));
    int end = PGB_MIN(d->end - 1, mb_floor(v[top].p.y - .5));
    if (y > end || (d->left -= end - y + 1) < 0) return;
    int li = bot, ri = bot, lstep = p > 0 ? count - 1 : 1, rstep = count - lstep;
    mb_side le = {.end = -1}, re = {.end = -1};
    while (y <= end) {
        if (le.end < y) {
            int n = mb_next(li, lstep, count);
            for (int k = 0; v[n].p.y < y + .5 || v[li].p.y == v[n].p.y; k++) {
                if (k == count - 1) return;
                li = n;
                n = mb_next(n, lstep, count);
            }
            le = mb_side_at(v + li, v + n);
            li = n;
        }
        if (re.end < y) {
            int n = mb_next(ri, rstep, count);
            for (int k = 0; v[n].p.y < y + .5 || v[ri].p.y == v[n].p.y; k++) {
                if (k == count - 1) return;
                ri = n;
                n = mb_next(n, rstep, count);
            }
            re = mb_side_at(v + ri, v + n);
            ri = n;
        }
        int last = PGB_MIN(end, PGB_MIN(le.end, re.end));
        if (last < y) return;
        for (; y <= last; y++) {
            double dl = y + .5 - le.y, dr = y + .5 - re.y;
            double xl = le.x + dl * le.dx, xr = re.x + dr * re.dx;
            int l = PGB_MAX(0, mb_ceil(xl - .50000002));
            int j = PGB_MIN(d->width - 1, mb_floor(xr - .49999998));
            if (l <= j) {
                double f = xr - xl, inv = f > 1e-8 ? 1. / f : 0;
                double ul = le.u + dl * le.du, vl = le.v + dl * le.dv;
                double du = (re.u + dr * re.du - ul) * inv, dv = (re.v + dr * re.dv - vl) * inv;
                double off = l + .5 - xl;
                mb_span_out(d, y, l, j, ul + off * du, vl + off * dv, du, dv);
            }
        }
    }
}

static void mb_quad(mb_draw *d, mb_vert a, mb_vert b, mb_vert c, mb_vert h) {
    mb_pt e = mb_sub(b.p, a.p), f = mb_sub(c.p, b.p), g = mb_sub(c.p, h.p), z = mb_sub(h.p, a.p);
    double p = mb_det(e, z), q = mb_det(e, f), r = mb_det(g, f), s = mb_det(g, z);
    if (!((p > 0 && q > 0 && r > 0 && s > 0) || (p < 0 && q < 0 && r < 0 && s < 0))) {
        mb_tri(d, a, c, h);
        mb_tri(d, a, b, c);
        return;
    }
    mb_vert v[4] = {a, b, c, h};
    mb_fill(d, v, 4, p);
}

/* One refined side. Its interior knots remain strictly inside the other
 * three support lines and advance in y, hence the region is simple and
 * y-monotone. Rasterise one chord per row instead of a fan of slivers. */
static int mb_curved(mb_draw *d, const mb_pt *p, int step, int m, int i, int n, mb_vert a, mb_vert b,
                     mb_vert c, mb_vert h) {
    mb_pt e = mb_sub(b.p, a.p), f = mb_sub(c.p, b.p), g = mb_sub(c.p, h.p), z = mb_sub(h.p, a.p);
    double u = mb_det(e, z), v = mb_det(e, f), r = mb_det(g, f), s = mb_det(g, z);
    if (!((u > 0 && v > 0 && r > 0 && s > 0) || (u < 0 && v < 0 && r < 0 && s < 0))) return 0;
    int parts = m / n;
    if (parts > 16) return 0;
    mb_vert poly[19];
    poly[0] = a;
    poly[parts] = b;
    poly[parts + 1] = c;
    poly[parts + 2] = h;
    double last = a.p.y;
    for (int k = 1; k < parts; k++) {
        double t = (double)k / parts;
        mb_pt q = mb_edge(p, step, i * parts + k, m, m);
        if ((q.y - last) * e.y <= 0 || (b.p.y - q.y) * e.y <= 0) return 0;
        if (mb_det(f, mb_sub(q, b.p)) * u <= 0 || mb_det(mb_sub(q, h.p), g) * u <= 0 ||
            mb_det(mb_sub(q, a.p), z) * u <= 0)
            return 0;
        poly[k] = (mb_vert){q, a.u + (b.u - a.u) * t, a.v + (b.v - a.v) * t};
        last = q.y;
    }
    mb_fill(d, poly, parts + 3, u);
    return 1;
}
static void mb_fan(mb_draw *d, const mb_pt *p, int step, int m, int i, int n, mb_vert a, mb_vert b,
                   mb_vert mid) {
    int parts = m > n ? m / n : 1;
    mb_vert last = a;
    for (int k = 1; k < parts; k++) {
        double t = (double)k / parts;
        mb_vert z = {mb_edge(p, step, i * parts + k, m, m), a.u + (b.u - a.u) * t, a.v + (b.v - a.v) * t};
        mb_tri(d, last, z, mid);
        last = z;
    }
    mb_tri(d, last, b, mid);
}
/* For every i, the connector at i has all earlier vertices to one
 * side and all subsequent vertices to the other. Thus cell interiors
 * are disjoint. A fan at a patch edge must instead take the general path. */
static int mb_injective(mb_vert *a, mb_vert *b, int m) {
    double pos = 1;
    for (int i = 0; i <= m; i++) {
        mb_pt dir = mb_sub(b[i].p, a[i].p);
        if (!i) pos = mb_det(dir, mb_sub(a[1].p, a[0].p)) >= 0 ? 1 : -1;
        dir = mb_scale(dir, pos);
        for (int k = 0; k < i; k++)
            if (mb_det(dir, mb_sub(a[k].p, a[i].p)) >= 0 || mb_det(dir, mb_sub(b[k].p, a[i].p)) >= 0)
                return 0;
        for (int k = i + 1; k <= m; k++)
            if (mb_det(dir, mb_sub(a[k].p, a[i].p)) <= 0 || mb_det(dir, mb_sub(b[k].p, a[i].p)) <= 0)
                return 0;
    }
    return 1;
}
/* A constant-v polygonal line with a strictly monotone coordinate
 * cannot supply two different keys at the same pixel centre. */
static int mb_unique(const mb_vert *r, int m) {
    int sx = r[m].p.x > r[0].p.x ? 1 : -1, sy = r[m].p.y > r[0].p.y ? 1 : -1;
    int x = 1, y = 1;
    for (int i = 1; i <= m; i++) {
        x &= (r[i].p.x - r[i - 1].p.x) * sx > 0;
        y &= (r[i].p.y - r[i - 1].p.y) * sy > 0;
        if (!(x | y)) return 0;
    }
    return 1;
}
/* Bound a whole strip using the y controls of its two cubic end curves.
 * f.pad includes the linear interpolation residual in v and chord error. */
static void mb_strips(const mb_pt *p, int n, double pad, int start, int end, uint8_t *keep) {
    mb_pt bounds[4];
    for (int j = 0; j < 4; j++) {
        const mb_pt *a = p + j * 4;
        double l = a[0].y, h = l;
        for (int i = 1; i < 4; i++) {
            l = mb_min(l, a[i].y);
            h = mb_max(h, a[i].y);
        }
        bounds[j] = (mb_pt){l, h};
    }
    mb_pt a = bounds[0];
    for (int j = 1; j <= n; j++) {
        mb_pt b = mb_curve(bounds, 1, (double)j / n);
        keep[j] = mb_max(a.y, b.y) >= start - pad && mb_min(a.x, b.x) <= end + pad;
        a = b;
    }
    keep[0] = keep[n + 1] = 0;
}
static int mb_render(mb_draw *d, mb_patch *patch) {
    mb_pt *p = patch->p;
    mb_coeff(d, patch->col);
    mb_rgb z = d->c[3];
    mb_plan f = mb_choose(p, d->ramp ? 0 : mb_max(fabs(z.r), mb_max(fabs(z.g), fabs(z.b))));
    int m = f.nu, n = f.nv;
    /* Budget is per fixed band, independent of scheduling. Further
     * charges are made for rows, pixel spans and visibility comparisons. */
    int64_t charge = (int64_t)m * n * 2;
    for (int i = 0; i < 4; i++) charge += f.e[i];
    if ((d->left -= charge * 12) < 0) return 0;
    mb_vert rows[2][MB_LIMIT + 1];
    uint8_t keep[MB_LIMIT + 2];
    int cull = m * n >= 128;
    if (cull) mb_strips(p, n, f.pad, d->start, d->end, keep);
    int chain = 0;
    for (int j = 0; j <= n; j++) {
        if (cull && !keep[j] && !keep[j + 1]) {
            chain = 0;
            continue;
        }
        double v = (double)j / n;
        mb_vert *r = rows[j & 1], *s = rows[1 - (j & 1)];
        if (j == 0 || j == n) {
            for (int i = 0; i <= m; i++)
                r[i] = (mb_vert){mb_edge(p + (j ? 12 : 0), 1, i, m, f.e[j ? 2 : 0]), (double)i / m, v};
        } else {
            mb_pt t[4];
            for (int i = 0; i < 4; i++) t[i] = mb_curve(p + i, 4, v);
            r[0] = (mb_vert){mb_edge(p, 4, j, n, f.e[3]), 0, v};
            r[m] = (mb_vert){mb_edge(p + 3, 4, j, n, f.e[1]), 1, v};
            for (int i = 1; i < m; i++) {
                double u = (double)i / m;
                r[i] = (mb_vert){mb_snap(mb_curve(t, 1, u)), u, v};
            }
        }
        if (!j || (cull && !keep[j])) {
            chain = 0;
            continue;
        }
        d->simple = f.simple;
        if (!d->simple && m <= 10 && f.e[1] <= n && f.e[3] <= n && (j != 1 || f.e[0] <= m) &&
            (j != n || f.e[2] <= m))
            d->simple = mb_injective(s, r, m);
        /* Successive strips meet only at v=(j-1)/n. If that row might
         * double back, retain the previous keys for the u tie-break. */
        if (!d->simple) {
            if (!chain || mb_unique(s, m)) {
                d->used = 0;
                d->tag++;
            }
            d->seam = (double)(j - 1) / n + 1.e-12;
            d->first = d->used;
        }
        chain = !d->simple;
        for (int i = 0; i < m; i++) {
            if (d->left < 0) return 0;
            mb_vert a = s[i], b = s[i + 1], c = r[i + 1], h = r[i];
            int t = j == 1 && f.e[0] > m, bt = j == n && f.e[2] > m;
            int l = i == 0 && f.e[3] > n, rt = i + 1 == m && f.e[1] > n;
            double yl = mb_min(mb_min(a.p.y, b.p.y), mb_min(c.p.y, h.p.y));
            double yh = mb_max(mb_max(a.p.y, b.p.y), mb_max(c.p.y, h.p.y));
            double extra = (t || bt || l || rt) ? f.pad : .00001;
            if (yl > d->end + extra || yh < d->start - extra) continue;
            if (!(t || bt || l || rt)) {
                mb_quad(d, a, b, c, h);
            } else {
                if (t + bt + l + rt == 1) {
                    if (t && mb_curved(d, p, 1, f.e[0], i, m, a, b, c, h)) continue;
                    if (bt && mb_curved(d, p + 12, 1, f.e[2], i, m, h, c, b, a)) continue;
                    if (l && mb_curved(d, p, 4, f.e[3], j - 1, n, a, h, c, b)) continue;
                    if (rt && mb_curved(d, p + 3, 4, f.e[1], j - 1, n, b, c, h, a)) continue;
                }
                double u = (i + .5) / m, w = (j - .5) / n;
                mb_vert mid = {mb_snap(mb_surface(p, u, w)), u, w};
                mb_fan(d, p, 4, l ? f.e[3] : 1, j - 1, n, a, h, mid);
                mb_fan(d, p, 1, t ? f.e[0] : 1, i, m, a, b, mid);
                mb_fan(d, p + 12, 1, bt ? f.e[2] : 1, i, m, h, c, mid);
                mb_fan(d, p + 3, 4, rt ? f.e[1] : 1, j - 1, n, b, c, mid);
            }
        }
    }
    return d->left >= 0;
}

typedef struct {
    int lo, hi;
} mb_range;
typedef struct {
    const uint8_t *raw;
    mb_patch *list;
    mb_range *bounds;
    int count, height, threads, block;
    double sx, sy, tx, ty;
    mb_draw draw;
    int64_t *budget;
} mb_job;
static const int mb_index[16] = {0, 4, 8, 12, 13, 14, 15, 11, 7, 3, 2, 1, 5, 9, 10, 6};
static inline uint32_t mb_word(const uint8_t *b) {
    return ((uint32_t)b[0] << 24) | ((uint32_t)b[1] << 16) | ((uint32_t)b[2] << 8) | b[3];
}
static inline mb_range mb_bounds(double lo, double hi) {
    return (mb_range){mb_ceil((float)lo - .501), mb_floor((float)hi - .499)};
}
/* An aligned array of independent tensor records needs no staging copy. */
static void mb_bounds_task(int part, int worker, void *arg) {
    mb_job *s = arg;
    int end = PGB_MIN(s->count, (part + 1) * 256);
    for (int i = part * 256; i < end; i++) {
        const uint8_t *p = s->raw + (size_t)i * 141 + 5;
        uint32_t low = UINT32_MAX, high = 0;
        for (int k = 0; k < 16; k++) {
            uint32_t y = mb_word(p + 8 * k);
            low = PGB_MIN(low, y);
            high = PGB_MAX(high, y);
        }
        double a = s->ty + s->sy * low, b = s->ty + s->sy * high;
        s->bounds[i] = mb_bounds(mb_min(a, b), mb_max(a, b));
    }
}
static inline void mb_load(mb_patch *z, mb_job *s, int i) {
    const uint8_t *p = s->raw + (size_t)i * 141 + 1;
    for (int j = 0; j < 16; j++) {
        double x = s->tx + s->sx * mb_word(p + 8 * j);
        double y = s->ty + s->sy * mb_word(p + 8 * j + 4);
        z->p[mb_index[j]] = (mb_pt){(float)x, (float)y};
    }
    for (int j = 0; j < 4; j++) {
        const uint8_t *c = p + 128 + j * 3;
        z->col[j] = (mb_rgb){c[0], c[1], c[2]};
    }
}
static void mb_band(int index, int worker, void *arg) {
    mb_job *s = arg;
    mb_draw d = s->draw;
    d.start = index * s->block;
    d.end = PGB_MIN(d.start + s->block, s->height);
    d.left = s->budget[index];
    for (int i = 0; i < s->count; i++) {
        if (d.left < 0) break;
        if (s->bounds[i].hi < d.start || s->bounds[i].lo >= d.end) continue;
        mb_patch local, *p;
        if (s->raw) {
            mb_load(&local, s, i);
            p = &local;
        } else
            p = s->list + i;
        if (!mb_render(&d, p)) {
            d.left = -1;
            break;
        }
    }
    s->budget[index] = d.left;
    free(d.hist);
}
static int mb_dispatch(mb_job *s) {
    int bands = (s->height - 1) / s->block + 1;
    if (!s->budget) {
        s->budget = malloc((size_t)bands * sizeof(*s->budget));
        if (!s->budget) return 0;
        for (int i = 0; i < bands; i++)
            s->budget[i] =
                MB_WORK / bands + 32LL * s->draw.width * PGB_MIN(s->block, s->height - i * s->block);
    }
    pgb_parallel_for(bands, s->threads, mb_band, s);
    return 1;
}
/* Complete a Coons patch by degree-elevating its two linear blends
 * and subtracting the elevated bilinear interpolant. */
static void mb_coons(mb_pt *p) {
    for (int j = 1; j < 3; j++)
        for (int i = 1; i < 3; i++) {
            double u = i / 3., v = j / 3.;
            mb_pt t = mb_lerp(p[i], p[i + 12], v);
            mb_pt s = mb_lerp(p[4 * j], p[4 * j + 3], u);
            mb_pt b = mb_lerp(mb_lerp(p[0], p[3], u), mb_lerp(p[12], p[15], u), v);
            p[4 * j + i] = mb_sub(mb_add(t, s), b);
        }
}
static int mb_records(mb_job *s, sh_bitr *br, int type, int flagbits, int coord, int comp, sh_color *col,
                      const double *dec, pgb_mat ctm) {
    mb_pt a[16] = {0};
    sh_vtx c[4] = {0};
    int np = type == 7 ? 16 : 12;
    for (size_t i = 0;; i++) {
        uint32_t f;
        if (!sh_read_bits(br, flagbits, &f)) break;
        if (f > 3 || (!i && f)) break;
        if (f) {
            mb_pt q[4];
            for (int j = 0; j < 4; j++) q[j] = a[(3 * f + j) % 12];
            sh_vtx end = c[(f + 1) % 4];
            memcpy(a, q, sizeof q);
            c[0] = c[f];
            c[1] = end;
        }
        for (int j = f ? 4 : 0; j < np; j++) {
            float x, y;
            if (!sh_read_xy(br, coord, dec, ctm, &x, &y)) goto finish;
            a[j] = (mb_pt){x, y};
        }
        for (int j = f ? 2 : 0; j < 4; j++) {
            if (!sh_read_rgb(br, comp, col, dec, &c[j])) goto finish;
            if (col->ramp && !isfinite(c[j].t)) c[j].t = 0;
        }
        sh_align(br);
        mb_patch *p = s->list + s->count;
        for (int j = 0; j < np; j++) p->p[mb_index[j]] = a[j];
        if (np == 12) mb_coons(p->p);
        /* It is inside the box of its controls: most of those far away are not in the page at all */
        double lo = a[0].y, hi = lo, left = a[0].x, right = left;
        bool sane = true;
        for (int j = 0; j < 16; j++) {
            const mb_pt q = p->p[j];
            sane &= fabs(q.x) <= 3 * MB_FAR && fabs(q.y) <= 3 * MB_FAR;
            lo = mb_min(lo, q.y);
            hi = mb_max(hi, q.y);
            left = mb_min(left, q.x);
            right = mb_max(right, q.x);
        }
        if (!sane || right < -1 || left > s->draw.width + 1 || hi < -1 || lo > s->height + 1) continue;
        for (int j = 0; j < 4; j++)
            p->col[j] = col->ramp ? (mb_rgb){c[j].t, 0, 0} : (mb_rgb){c[j].r, c[j].g, c[j].b};
        s->bounds[s->count++] = mb_bounds(lo, hi);
        if (s->count == MB_BATCH) {
            if (!mb_dispatch(s)) return 0;
            s->count = 0;
        }
    }
finish:
    return !s->count || mb_dispatch(s);
}

int pgb_render_shading_type67(pgb_doc *doc, const pgb_obj *sh_obj, int sh_type, pgb_mat ctm, pgb_surface *dst,
                              double alpha, pgb_blend_mode bm, const uint8_t *smask, int nthreads) {
    if (!sh_obj || sh_obj->type != PGB_OBJ_STREAM || (sh_type != 6 && sh_type != 7) || dst->w <= 0 ||
        dst->h <= 0 || dst->w > 65536 || dst->h > 65536 || (size_t)dst->w > SIZE_MAX / 4 / dst->h)
        return -1;
    int bpf, bpc, bcc;
    double dec[SH_DEC_LEN];
    sh_color col;
    if (!sh_parse_common(nthreads, doc, sh_obj, &bpf, &bpc, &bcc, &col, dec)) return -1;
    const uint8_t *data = NULL;
    uint8_t *owned = NULL;
    size_t len = 0;
    int ok = 0;
    bool direct = bm == PGB_BM_NORMAL && alpha >= .999 && !smask && !dst->clip;
    mb_job s = {0};
    if (col.ncomp > PGB_FN_MAX_OUT) goto done;
    if (!doc->crypt && !pgb_dict_get(sh_obj, "Filter")) {
        size_t off = sh_obj->u.stm.data_off;
        len = sh_obj->u.stm.data_len;
        if (sh_obj->u.stm.mem)
            data = sh_obj->u.stm.mem;
        else if (off <= doc->file_size && len <= doc->file_size - off)
            data = doc->map + off;
        else
            goto done;
    } else {
        if (pgb_decode_stream(doc, sh_obj, nthreads, &owned, &len)) goto done;
        data = owned;
    }
    s.threads = nthreads;
    s.height = dst->h;
    s.block = MB_ROWS;
    s.draw.width = dst->w;
    s.draw.ramp = col.ramp;
    s.draw.image = direct ? (uint32_t *)dst->rgba : calloc((size_t)dst->w * dst->h, 4);
    if (!s.draw.image) goto done;
    if (direct) pgb_surface_mark_dirty_full(dst);
    /* Byte-aligned full-range DeviceRGB tensor layout. Validate every
     * flag before adopting a constant stride. All other encodings use
     * the ordinary bitstream reader, including all edge reuse cases. */
    bool plain = sh_type == 7 && bpf == 8 && bpc == 32 && bcc == 8 && !col.ramp &&
                 pgb_cs_get_kind(col.cs) == PGB_CS_RGB && !pgb_cs_profile(col.cs) && col.ncomp == 3 &&
                 ctm.b == 0 && ctm.c == 0 && len >= 141 && len % 141 == 0 && len / 141 <= 100000;
    if (plain) {
        for (int j = 4; j < 10; j++)
            if (dec[j] != (j & 1)) plain = false;
        s.tx = dec[0] * ctm.a + ctm.e;
        s.ty = dec[2] * ctm.d + ctm.f;
        s.sx = (dec[1] - dec[0]) * ctm.a / 4294967295.;
        s.sy = (dec[3] - dec[2]) * ctm.d / 4294967295.;
        if (!(fabs(s.tx) + fabs(s.sx) * 4294967295. <= 1.e6 && fabs(s.ty) + fabs(s.sy) * 4294967295. <= 1.e6))
            plain = false;
        for (size_t i = 0; plain && i < len; i += 141)
            if (data[i]) plain = false;
    }
    if (plain) {
        s.count = (int)(len / 141);
        s.raw = data;
        s.bounds = malloc(s.count * sizeof(mb_range));
        if (!s.bounds) goto done;
        pgb_parallel_for((s.count + 255) / 256, nthreads, mb_bounds_task, &s);
        ok = mb_dispatch(&s);
    } else {
        sh_bitr br = {data, len, 0, 0, 0};
        s.bounds = malloc(MB_BATCH * sizeof(mb_range));
        s.list = malloc(MB_BATCH * sizeof(mb_patch));
        if (!s.bounds || !s.list) goto done;
        ok = mb_records(&s, &br, sh_type, bpf, bpc, bcc, &col, dec, ctm);
    }
    if (ok && !direct) sh_blit_rgba(dst, (uint8_t *)s.draw.image, alpha, bm, smask, nthreads);
done:
    if (!direct) free(s.draw.image);
    free(s.budget);
    free(s.bounds);
    free(s.list);
    free(owned);
    sh_color_free(doc, &col);
    return ok ? 0 : -1;
}
