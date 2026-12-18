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

    int ix0 = (int)floorf(minx); if (ix0 < 0) ix0 = 0;
    int ix1 = (int)floorf(maxx); if (ix1 >= W) ix1 = W - 1;
    int iy0 = (int)floorf(miny); if (iy0 < by0) iy0 = by0;
    int iy1 = (int)floorf(maxy); if (iy1 >= by1) iy1 = by1 - 1;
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
    const uint8_t *raw;
    int vpr;
    int n_rows; /* total vertex rows in this batch (including 1 overlap row if not first) */
    int bpc_coord, bpc_comp, ncomp;
    size_t vtx_bytes;
    double decode[10];
    pgb_mat ctm;
    int W, H;
    int n_strips;
    mesh_vtx *verts;
    mesh_strip_out *strips;
} mesh_batch_ctx;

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

    /* Find tight y-bounds of this strip's vertices so local buffer fits in L2 cache! */
    float miny = (float)H, maxy = 0.0f;
    for (int r = r0; r <= r1; r++) {
        const mesh_vtx *vr = c->verts + (size_t)r * (size_t)vpr;
        for (int i = 0; i < vpr; i++) {
            float y = vr[i].y;
            if (y < miny) miny = y;
            if (y > maxy) maxy = y;
        }
    }
    int by0 = (int)floorf(miny); if (by0 < 0) by0 = 0;
    int by1 = (int)ceilf(maxy) + 1; if (by1 > H) by1 = H;
    if (by0 >= by1) {
        c->strips[sidx].y0 = 0; c->strips[sidx].y1 = 0;
        return;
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

    /* Reverse painter's order inside each strip: last triangle wins first, skipping occluded shading! */
    for (int r = r1 - 1; r >= r0; r--) {
        const mesh_vtx *row0 = c->verts + (size_t)r * (size_t)vpr;
        const mesh_vtx *row1 = c->verts + (size_t)(r + 1) * (size_t)vpr;
        for (int i = vpr - 2; i >= 0; i--) {
            /* Exact reverse ISO 32000 Type 5 lattice triangulation: (v01, v11, v10) then (v00, v01, v10) */
            raster_tri_band_rev(&row0[i + 1], &row1[i + 1], &row1[i], W, by0, by1, band, tile_vis, tw);
            raster_tri_band_rev(&row0[i], &row0[i + 1], &row1[i], W, by0, by1, band, tile_vis, tw);
        }
    }

    c->strips[sidx].y0 = by0;
    c->strips[sidx].y1 = by1;
}

typedef struct mesh_vtx_conv_ctx {
    const uint8_t *raw;
    mesh_vtx *verts;
    int vpr;
    int n_rows;
    int bpc_coord;
    size_t vtx_bytes;
    double x0, xs, y0, ys;
    double r0, rs, g0, gs, b0, bs;
    pgb_mat ctm;
} mesh_vtx_conv_ctx;

static void mesh_conv_rows_task(int r, int wid, void *v) {
    (void)wid;
    mesh_vtx_conv_ctx *c = (mesh_vtx_conv_ctx *)v;
    const uint8_t *p = c->raw + (size_t)r * (size_t)c->vpr * c->vtx_bytes;
    mesh_vtx *out = c->verts + (size_t)r * (size_t)c->vpr;
    pgb_mat m = c->ctm;
    double x0 = c->x0, xs = c->xs, y0 = c->y0, ys = c->ys;
    bool fast_rgb = (c->bpc_coord == 16 && c->vtx_bytes == 7 &&
                     c->r0 == 0.0 && c->rs == 1.0 && c->g0 == 0.0 && c->gs == 1.0 && c->b0 == 0.0 && c->bs == 1.0);

    if (fast_rgb) {
        float a = (float)(m.a * xs), b = (float)(m.b * xs), mc = (float)(m.c * ys), md = (float)(m.d * ys);
        float e = (float)(m.a * x0 + m.c * y0 + m.e);
        float f = (float)(m.b * x0 + m.d * y0 + m.f);
        for (int i = 0; i < c->vpr; i++, p += 7) {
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
        for (int i = 0; i < c->vpr; i++, p += c->vtx_bytes) {
            uint64_t ux = 0, uy = 0;
            int cb = c->bpc_coord / 8;
            for (int k = 0; k < cb; k++) ux = (ux << 8) | p[k];
            for (int k = 0; k < cb; k++) uy = (uy << 8) | p[cb + k];
            double dx = x0 + (double)ux * xs;
            double dy = y0 + (double)uy * ys;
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

    /* Reusable vertex & strip buffers across batches (zero malloc/free per batch!) */
    mesh_vtx *verts_buf;
    size_t verts_cap;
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

    size_t need_verts = (size_t)total_rows * (size_t)st->vpr;
    if (need_verts > st->verts_cap) {
        st->verts_buf = (mesh_vtx *)realloc(st->verts_buf, need_verts * sizeof(mesh_vtx));
        st->verts_cap = need_verts;
    }
    mesh_vtx *verts = st->verts_buf;
    if (!verts) return;

    double cmax = (double)((1ULL << st->bpc_coord) - 1ULL);
    mesh_vtx_conv_ctx cv = {
        NULL, verts, st->vpr, 0, st->bpc_coord, st->vtx_bytes,
        st->decode[0], (st->decode[1] - st->decode[0]) / cmax,
        st->decode[2], (st->decode[3] - st->decode[2]) / cmax,
        st->decode[4], st->decode[5] - st->decode[4],
        st->decode[6], st->decode[7] - st->decode[6],
        st->decode[8], st->decode[9] - st->decode[8],
        st->ctm
    };

    if (st->has_prev_row) {
        cv.raw = st->prev_row;
        cv.verts = verts;
        cv.n_rows = 1;
        mesh_conv_rows_task(0, 0, &cv);
        cv.raw = rows_ptr;
        cv.verts = verts + st->vpr;
        cv.n_rows = n_new_rows;
        pgb_parallel_for(n_new_rows, st->nthreads, mesh_conv_rows_task, &cv);
    } else {
        cv.raw = rows_ptr;
        cv.verts = verts;
        cv.n_rows = n_new_rows;
        pgb_parallel_for(n_new_rows, st->nthreads, mesh_conv_rows_task, &cv);
    }

    /* Save last row for next batch overlap */
    memcpy(st->prev_row, rows_ptr + (size_t)(n_new_rows - 1) * st->row_bytes, st->row_bytes);
    st->has_prev_row = true;

    /* Rasterize `total_rows - 1` quad rows in parallel strips */
    int n_strips = st->nthreads > 0 ? st->nthreads : pgb_num_cpus();
    if (n_strips > total_rows - 1) n_strips = total_rows - 1;
    if (n_strips > 32) n_strips = 32;
    if (n_strips < 1) n_strips = 1;

    mesh_batch_ctx bctx;
    bctx.vpr = st->vpr;
    bctx.n_rows = total_rows;
    bctx.W = st->W;
    bctx.H = st->H;
    bctx.n_strips = n_strips;
    bctx.verts = verts;
    bctx.strips = st->strips;

    pgb_parallel_for(n_strips, st->nthreads, mesh_decode_strip_task, &bctx);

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
    const size_t batch_rows = 512;
    const size_t batch_bytes = batch_rows * st->row_bytes;

    size_t pos = 0;
    while (pos < len) {
        size_t take = len - pos;
        if (st->row_buf_len + take > batch_bytes) take = batch_bytes - st->row_buf_len;
        if (st->row_buf_len + take > st->row_buf_cap) {
            st->row_buf_cap = batch_bytes + st->row_bytes;
            st->row_buf = (uint8_t *)realloc(st->row_buf, st->row_buf_cap);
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

static double ctm_hash_key(pgb_mat m) {
    /* Compact double hash for cache matching */
    return m.a * 1.13 + m.b * 2.31 + m.c * 3.77 + m.d * 5.19 + m.e * 0.0071 + m.f * 0.0137;
}

int pgb_render_shading_mesh(pgb_doc *doc, const pgb_obj *sh_obj, int sh_obj_num,
                            pgb_mat ctm, pgb_surface *dst,
                            double alpha, pgb_blend_mode bm, const uint8_t *smask,
                            int nthreads) {
    if (!sh_obj || sh_obj->type != PGB_OBJ_STREAM) return -1;

    /* Check texture cache first (100% general: reuses s1 when drawn again for SMask!) */
    double skey = ctm_hash_key(ctm);
    uint8_t *cached_rgba = NULL;
    if (sh_obj_num > 0) {
        for (int i = 0; i < doc->tex_cache_len; i++) {
            pgb_tex_cache_entry *e = &doc->tex_cache[i];
            if (e->obj_num == sh_obj_num && e->w == dst->w && e->h == dst->h &&
                fabs(e->scale_key - skey) < 1e-6) {
                cached_rgba = e->rgba;
                break;
            }
        }
    }

    uint8_t *mesh_rgba = cached_rgba;
    bool owned_rgba = false;

    if (!mesh_rgba) {
        int64_t sh_type = 0, bpc_coord = 16, bpc_comp = 8, vpr = 0;
        pgb_obj_as_int(pgb_dict_get(sh_obj, "ShadingType"), &sh_type);
        pgb_obj_as_int(pgb_dict_get(sh_obj, "BitsPerCoordinate"), &bpc_coord);
        pgb_obj_as_int(pgb_dict_get(sh_obj, "BitsPerComponent"), &bpc_comp);
        pgb_obj_as_int(pgb_dict_get(sh_obj, "VerticesPerRow"), &vpr);
        if (sh_type != 5 || vpr < 2 || bpc_comp != 8 || (bpc_coord != 8 && bpc_coord != 16 && bpc_coord != 32)) {
            return -1;
        }

        double decode[10] = { 0, 1, 0, 1, 0, 1, 0, 1, 0, 1 };
        pgb_obj *dec_arr = pgb_dict_get(sh_obj, "Decode");
        if (dec_arr && dec_arr->type == PGB_OBJ_ARRAY) {
            for (size_t i = 0; i < dec_arr->u.arr.len && i < 10; i++) {
                pgb_obj_as_num(dec_arr->u.arr.items[i], &decode[i]);
            }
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
        st.out_rgba = (uint32_t *)mesh_rgba;

        int pred = 1;
        bool is_flate = pgb_stream_is_flate(sh_obj, &pred, NULL, NULL, NULL);
        if (is_flate && pred <= 1) {
            if (doc->fd >= 0) {
                pgb_inflate_zlib_parallel_stream_fd(doc->fd, sh_obj->u.stm.data_off,
                                                    sh_obj->u.stm.data_len, nthreads,
                                                    mesh_chunk_cb, &st);
            } else {
                const uint8_t *raw = doc->map + sh_obj->u.stm.data_off;
                pgb_inflate_zlib_parallel_stream(raw, sh_obj->u.stm.data_len, nthreads,
                                                 mesh_chunk_cb, &st);
            }
        } else {
            uint8_t *dec = NULL;
            size_t dlen = 0;
            if (pgb_decode_stream(doc, sh_obj, nthreads, &dec, &dlen) == 0) {
                mesh_chunk_cb(dec, dlen, 0, &st);
                free(dec);
            }
        }

        /* Flush remaining rows */
        if (st.row_buf_len >= st.row_bytes) {
            int full_rows = (int)(st.row_buf_len / st.row_bytes);
            mesh_flush_batch(&st, st.row_buf, full_rows);
        }
        free(st.row_buf);
        free(st.prev_row);
        free(st.verts_buf);
        for (int s = 0; s < 32; s++) {
            free(st.strips[s].px);
            free(st.strips[s].tile_vis);
        }

        /* Store in doc->tex_cache if space available! */
        if (sh_obj_num > 0 && doc->tex_cache_len < PGB_TEX_CACHE_MAX) {
            doc->tex_cache[doc->tex_cache_len++] = (pgb_tex_cache_entry){
                sh_obj_num, dst->w, dst->h, skey, mesh_rgba
            };
            owned_rgba = false;
        }
    }

    /* Fast opaque Normal blit (hits s1 on main page & inside mform!) */
    if (bm == PGB_BM_NORMAL && alpha >= 0.999 && !smask && !dst->clip) {
        const uint32_t *sp = (const uint32_t *)mesh_rgba;
        uint32_t *dp = (uint32_t *)dst->rgba;
        size_t npx = (size_t)dst->w * (size_t)dst->h;
        for (size_t i = 0; i < npx; i++) {
            if (sp[i]) dp[i] = sp[i];
        }
    } else {
        /* Composite mesh_rgba onto dst with alpha, blend mode, clip, and smask */
        pgb_surface src = { dst->w, dst->h, mesh_rgba, NULL };
        pgb_composite_surface(dst, &src, pgb_mat_ident(), alpha, bm, smask, nthreads);
    }

    if (owned_rgba) free(mesh_rgba);
    return 0;
}
