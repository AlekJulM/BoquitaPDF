#include "pgb_internal.h"

/* ============================================================================
 * Parallel Binary Time-Interval Tree Clip-Paint Engine (Astra Pass 1 §5 C)
 *
 * For any sequence of closed clip paths C_0, ..., C_{N-1} interleaved with
 * uniform full-cover paints (opaque, translucent, or ISO 32000 blended):
 *   V_0 = initial background, V_{j+1} = F_{j+1}(V_j)
 *   d(z) = min({ j in [0, N) : z not in C_j } U { N })
 *   Final color at z = V_{d(z)} (exact telescoping!)
 *
 * Each clip records:
 *   - exact enclosing AABB + exact degree-6 Bernstein enclosing/inscribed disks
 *   - certified inscribed inner AABB (valid even for non-convex Jordan loops!)
 * A bottom-up binary time-interval tree merges both inner boxes AND maximal
 * inscribed disks (proven via triangle inequality: r = (r1 + r2 - d) / 2),
 * giving O(log N) first-exclusion localization per 8x8 tile / pixel across
 * all CPU cores with zero serial boundary merging!
 * ============================================================================ */

typedef struct lt_f32_cubic {
    float x0, y0, x1, y1, x2, y2, x3, y3;
} lt_f32_cubic;

typedef struct lt_bclip {
    float ox0, oy0, ox1, oy1; /* exact outer AABB */
    float ix0, iy0, ix1, iy1; /* certified inscribed inner AABB (ix0 > ix1 if empty) */
    float cx, cy;             /* witness point */
    float r_in, r_out;        /* certified inscribed & enclosing radii */
    float r2_in, r2_out;      /* squared radii */
    uint32_t cubic_off;       /* offset in lt->cubics[] */
    uint16_t n_cubics;        /* number of cubics in loop */
    uint16_t pad;
    uint32_t color_before;    /* packed RGBA8 U_j painted BEFORE clip j excludes z */
} lt_bclip;

typedef struct lt_bnode {
    float ix0, iy0, ix1, iy1; /* intersection of inscribed inner AABBs */
    float icx, icy, ir, ir2;  /* maximal inscribed disk of subtree intersection (ir <= 0 if empty) */
} lt_bnode;

struct pgb_clip_lt {
    int w, h;
    int nthreads;
    bool active;
    bool is_empty;

    double live_x0, live_y0, live_x1, live_y1; /* conservative bbox of current S_t */

    float u0_r, u0_g, u0_b, u0_a;
    float ur, ug, ub, ua;
    uint32_t cur_rgba;

    lt_bclip *clips;
    int n_clips, clips_cap;

    lt_f32_cubic *cubics;
    uint32_t n_cubics, cubics_cap;
};

static inline uint32_t lt_pack_rgba(float r, float g, float b, float a) {
    uint32_t rr = pgb_f2u8(r);
    uint32_t gg = pgb_f2u8(g);
    uint32_t bb = pgb_f2u8(b);
    uint32_t aa = pgb_f2u8(a);
    return rr | (gg << 8) | (bb << 16) | (aa << 24);
}

/* Exact degree-6 Bernstein polynomial convex-hull squared radial bounds of cubic about (ox, oy) */
static inline void lt_radial_bounds_sq(const lt_f32_cubic *c, double ox, double oy,
                                       double *out_lo, double *out_hi) {
    double dx0 = (double)c->x0 - ox, dy0 = (double)c->y0 - oy;
    double dx1 = (double)c->x1 - ox, dy1 = (double)c->y1 - oy;
    double dx2 = (double)c->x2 - ox, dy2 = (double)c->y2 - oy;
    double dx3 = (double)c->x3 - ox, dy3 = (double)c->y3 - oy;

    double d00 = dx0 * dx0 + dy0 * dy0;
    double d01 = dx0 * dx1 + dy0 * dy1;
    double d02 = dx0 * dx2 + dy0 * dy2;
    double d03 = dx0 * dx3 + dy0 * dy3;
    double d11 = dx1 * dx1 + dy1 * dy1;
    double d12 = dx1 * dx2 + dy1 * dy2;
    double d13 = dx1 * dx3 + dy1 * dy3;
    double d22 = dx2 * dx2 + dy2 * dy2;
    double d23 = dx2 * dx3 + dy2 * dy3;
    double d33 = dx3 * dx3 + dy3 * dy3;

    double B[7];
    B[0] = d00;
    B[1] = d01;
    B[2] = (3.0 * d11 + 2.0 * d02) * 0.2;
    B[3] = (9.0 * d12 + d03) * 0.1;
    B[4] = (3.0 * d22 + 2.0 * d13) * 0.2;
    B[5] = d23;
    B[6] = d33;

    double lo = B[0], hi = B[0];
    for (int i = 1; i < 7; i++) {
        if (B[i] < lo) lo = B[i];
        if (B[i] > hi) hi = B[i];
    }
    if (lo < 0.0) lo = 0.0;
    *out_lo = lo;
    *out_hi = hi;
}

/* Exact horizontal +x ray winding count for a cubic curve using half-open y rule */
static int lt_cubic_ray_wind(double x0, double y0, double x1, double y1,
                             double x2, double y2, double x3, double y3,
                             double px, double py, int depth) {
    double ymin = fmin(fmin(y0, y1), fmin(y2, y3));
    double ymax = fmax(fmax(y0, y1), fmax(y2, y3));
    if (py < ymin || py > ymax) return 0;

    double xmax = fmax(fmax(x0, x1), fmax(x2, x3));
    if (px >= xmax) return 0;

    double xmin = fmin(fmin(x0, x1), fmin(x2, x3));
    if (px < xmin) {
        /* Entire cubic lies strictly right of px -> exact net winding depends only on endpoints! */
        if (y0 <= py && y3 > py) return 1;
        if (y3 <= py && y0 > py) return -1;
        return 0;
    }

    /* Check flatness */
    double ux = 3.0 * x1 - 2.0 * x0 - x3;
    double uy = 3.0 * y1 - 2.0 * y0 - y3;
    double vx = 3.0 * x2 - 2.0 * x3 - x0;
    double vy = 3.0 * y2 - 2.0 * y3 - y0;
    double err2 = fmax(ux * ux, vx * vx) + fmax(uy * uy, vy * vy);
    if (err2 <= 1e-6 || depth >= 10) {
        if (y0 <= py && y3 > py) {
            double t = (py - y0) / (y3 - y0);
            return (x0 + t * (x3 - x0) > px) ? 1 : 0;
        }
        if (y3 <= py && y0 > py) {
            double t = (py - y3) / (y0 - y3);
            return (x3 + t * (x0 - x3) > px) ? -1 : 0;
        }
        return 0;
    }

    /* De Casteljau split at t = 0.5 */
    double x01 = 0.5 * (x0 + x1), y01 = 0.5 * (y0 + y1);
    double x12 = 0.5 * (x1 + x2), y12 = 0.5 * (y1 + y2);
    double x23 = 0.5 * (x2 + x3), y23 = 0.5 * (y2 + y3);
    double x012 = 0.5 * (x01 + x12), y012 = 0.5 * (y01 + y12);
    double x123 = 0.5 * (x12 + x23), y123 = 0.5 * (y12 + y23);
    double xm = 0.5 * (x012 + x123), ym = 0.5 * (y012 + y123);

    return lt_cubic_ray_wind(x0, y0, x01, y01, x012, y012, xm, ym, px, py, depth + 1) +
           lt_cubic_ray_wind(xm, ym, x123, y123, x23, y23, x3, y3, px, py, depth + 1);
}

static inline bool lt_bclip_contains_pt(const pgb_clip_lt *lt, int j, float px, float py) {
    const lt_bclip *cl = &lt->clips[j];
    if (px < cl->ox0 || px > cl->ox1 || py < cl->oy0 || py > cl->oy1) return false;
    float dx = px - cl->cx, dy = py - cl->cy;
    float d2 = dx * dx + dy * dy;
    if (d2 <= cl->r2_in) return true;
    if (d2 >= cl->r2_out) return false;

    const lt_f32_cubic *cs = &lt->cubics[cl->cubic_off];
    int wind = 0;
    int nc = cl->n_cubics;
    for (int i = 0; i < nc; i++) {
        const lt_f32_cubic *c = &cs[i];
        wind += lt_cubic_ray_wind(c->x0, c->y0, c->x1, c->y1, c->x2, c->y2, c->x3, c->y3,
                                  (double)px, (double)py, 0);
    }
    return wind != 0;
}

static inline bool lt_tile_in_disk(float rx0, float ry0, float rx1, float ry1,
                                   float cx, float cy, float r2) {
    float dx0 = fabsf(rx0 - cx), dx1 = fabsf(rx1 - cx);
    float dy0 = fabsf(ry0 - cy), dy1 = fabsf(ry1 - cy);
    float fx = dx0 > dx1 ? dx0 : dx1;
    float fy = dy0 > dy1 ? dy0 : dy1;
    return fx * fx + fy * fy <= r2;
}

static inline bool lt_tile_out_disk(float rx0, float ry0, float rx1, float ry1,
                                    float cx, float cy, float r2) {
    float nx = (cx < rx0) ? (rx0 - cx) : ((cx > rx1) ? (cx - rx1) : 0.0f);
    float ny = (cy < ry0) ? (ry0 - cy) : ((cy > ry1) ? (cy - ry1) : 0.0f);
    return nx * nx + ny * ny >= r2;
}

static inline lt_bnode lt_bnode_merge(lt_bnode a, lt_bnode b) {
    lt_bnode out;
    out.ix0 = a.ix0 > b.ix0 ? a.ix0 : b.ix0;
    out.iy0 = a.iy0 > b.iy0 ? a.iy0 : b.iy0;
    out.ix1 = a.ix1 < b.ix1 ? a.ix1 : b.ix1;
    out.iy1 = a.iy1 < b.iy1 ? a.iy1 : b.iy1;

    if (a.ir <= 0.0f || b.ir <= 0.0f) {
        out.icx = 0.0f; out.icy = 0.0f; out.ir = -1.0f; out.ir2 = -1.0f;
        return out;
    }
    double dx = (double)b.icx - (double)a.icx;
    double dy = (double)b.icy - (double)a.icy;
    double d = hypot(dx, dy);
    if (d + (double)a.ir <= (double)b.ir) {
        out.icx = a.icx; out.icy = a.icy; out.ir = a.ir; out.ir2 = a.ir2;
    } else if (d + (double)b.ir <= (double)a.ir) {
        out.icx = b.icx; out.icy = b.icy; out.ir = b.ir; out.ir2 = b.ir2;
    } else if (d >= (double)a.ir + (double)b.ir) {
        out.icx = 0.0f; out.icy = 0.0f; out.ir = -1.0f; out.ir2 = -1.0f;
    } else {
        double r = 0.5 * ((double)a.ir + (double)b.ir - d) * (1.0 - 1e-5);
        if (r <= 0.0) {
            out.icx = 0.0f; out.icy = 0.0f; out.ir = -1.0f; out.ir2 = -1.0f;
        } else {
            double t = 0.5 + ((double)a.ir - (double)b.ir) / (2.0 * d);
            out.icx = (float)((double)a.icx + t * dx);
            out.icy = (float)((double)a.icy + t * dy);
            out.ir  = (float)r;
            out.ir2 = (float)(r * r);
        }
    }
    return out;
}

static inline int lt_btree_first_excl_pt(const lt_bnode *tree, int L,
                                         const pgb_clip_lt *lt, float px, float py) {
    int stk[24], sp = 0;
    stk[sp++] = 1;
    while (sp > 0) {
        int u = stk[--sp];
        const lt_bnode *nd = &tree[u];
        if (px >= nd->ix0 && px <= nd->ix1 && py >= nd->iy0 && py <= nd->iy1) continue;
        if (nd->ir > 0.0f) {
            float dx = px - nd->icx, dy = py - nd->icy;
            if (dx * dx + dy * dy <= nd->ir2) continue;
        }
        if (u >= L) {
            int j = u - L;
            if (j < lt->n_clips && !lt_bclip_contains_pt(lt, j, px, py)) return j;
            continue;
        }
        stk[sp++] = u * 2 + 1;
        stk[sp++] = u * 2;
    }
    return lt->n_clips;
}

/* Returns d in [0..N] if ALL points in [rx0,rx1]x[ry0,ry1] have exact first exclusion d;
 * returns -1 if the tile straddles a clip boundary and must be subdivided. */
static inline int lt_btree_first_excl_tile(const lt_bnode *tree, int L,
                                           const pgb_clip_lt *lt,
                                           float rx0, float ry0, float rx1, float ry1) {
    int stk[24], sp = 0;
    stk[sp++] = 1;
    while (sp > 0) {
        int u = stk[--sp];
        const lt_bnode *nd = &tree[u];
        if (rx0 >= nd->ix0 && rx1 <= nd->ix1 && ry0 >= nd->iy0 && ry1 <= nd->iy1) continue;
        if (nd->ir > 0.0f && lt_tile_in_disk(rx0, ry0, rx1, ry1, nd->icx, nd->icy, nd->ir2)) continue;
        if (u >= L) {
            int j = u - L;
            if (j >= lt->n_clips) continue;
            const lt_bclip *cl = &lt->clips[j];
            if (cl->r2_in > 0.0f && lt_tile_in_disk(rx0, ry0, rx1, ry1, cl->cx, cl->cy, cl->r2_in)) continue;
            if (rx1 <= cl->ox0 || rx0 >= cl->ox1 || ry1 <= cl->oy0 || ry0 >= cl->oy1 ||
                lt_tile_out_disk(rx0, ry0, rx1, ry1, cl->cx, cl->cy, cl->r2_out)) {
                return j;
            }
            return -1; /* Tile straddles clip j's boundary -> subdivide */
        }
        stk[sp++] = u * 2 + 1;
        stk[sp++] = u * 2;
    }
    return lt->n_clips;
}

/* ============================================================================
 * Public Lifecycle & Admission API
 * ============================================================================ */

pgb_clip_lt *pgb_clip_lt_create(int w, int h, uint32_t bg_rgba, int nthreads) {
    pgb_clip_lt *lt = (pgb_clip_lt *)calloc(1, sizeof(pgb_clip_lt));
    if (!lt) return NULL;
    lt->w = w; lt->h = h;
    lt->nthreads = nthreads > 0 ? nthreads : pgb_num_cpus();
    lt->u0_r = (float)(bg_rgba & 0xFFu) / 255.0f;
    lt->u0_g = (float)((bg_rgba >> 8) & 0xFFu) / 255.0f;
    lt->u0_b = (float)((bg_rgba >> 16) & 0xFFu) / 255.0f;
    lt->u0_a = (float)((bg_rgba >> 24) & 0xFFu) / 255.0f;
    lt->ur = lt->u0_r; lt->ug = lt->u0_g; lt->ub = lt->u0_b; lt->ua = lt->u0_a;
    lt->cur_rgba = lt_pack_rgba(lt->ur, lt->ug, lt->ub, 1.0f);
    lt->live_x0 = 0.0; lt->live_y0 = 0.0;
    lt->live_x1 = (double)w; lt->live_y1 = (double)h;
    return lt;
}

void pgb_clip_lt_free(pgb_clip_lt *lt) {
    if (!lt) return;
    free(lt->clips);
    free(lt->cubics);
    free(lt);
}

bool pgb_clip_lt_is_active(const pgb_clip_lt *lt) {
    return lt && lt->active;
}

/* Extract a single closed subpath into cubics (max 64). Returns count or 0 if not admissible. */
static int lt_extract_loop_cubics(const pgb_path *path, pgb_mat ctm,
                                  lt_f32_cubic *out, int max_out) {
    if (path->raw_overflow || path->raw_len < 2) return 0;
    int n_subs = 0;
    int n = 0;
    double sx = 0, sy = 0, cx = 0, cy = 0;
    bool has_sub = false;
    for (int i = 0; i < path->raw_len; i++) {
        const pgb_raw_seg *rs = &path->raw[i];
        if (rs->kind == 0) {
            if (n_subs > 0) return 0; /* multiple subpaths -> fallback */
            n_subs++;
            pgb_mat_apply(ctm, rs->x0, rs->y0, &sx, &sy);
            cx = sx; cy = sy;
            has_sub = true;
        } else if (rs->kind == 1) {
            if (!has_sub || n >= max_out) return 0;
            double nx, ny;
            pgb_mat_apply(ctm, rs->x0, rs->y0, &nx, &ny);
            if (fabs(nx - cx) > 1e-9 || fabs(ny - cy) > 1e-9) {
                out[n++] = (lt_f32_cubic){
                    (float)cx, (float)cy,
                    (float)((2.0 * cx + nx) / 3.0), (float)((2.0 * cy + ny) / 3.0),
                    (float)((cx + 2.0 * nx) / 3.0), (float)((cy + 2.0 * ny) / 3.0),
                    (float)nx, (float)ny
                };
                cx = nx; cy = ny;
            }
        } else if (rs->kind == 2) {
            if (!has_sub || n >= max_out) return 0;
            double x1, y1, x2, y2, x3, y3;
            pgb_mat_apply(ctm, rs->x0, rs->y0, &x1, &y1);
            pgb_mat_apply(ctm, rs->x1, rs->y1, &x2, &y2);
            pgb_mat_apply(ctm, rs->x2, rs->y2, &x3, &y3);
            out[n++] = (lt_f32_cubic){
                (float)cx, (float)cy, (float)x1, (float)y1,
                (float)x2, (float)y2, (float)x3, (float)y3
            };
            cx = x3; cy = y3;
        } else if (rs->kind == 3) {
            if (has_sub && (fabs(sx - cx) > 1e-9 || fabs(sy - cy) > 1e-9)) {
                if (n >= max_out) return 0;
                out[n++] = (lt_f32_cubic){
                    (float)cx, (float)cy,
                    (float)((2.0 * cx + sx) / 3.0), (float)((2.0 * cy + sy) / 3.0),
                    (float)((cx + 2.0 * sx) / 3.0), (float)((cy + 2.0 * sy) / 3.0),
                    (float)sx, (float)sy
                };
                cx = sx; cy = sy;
            }
        }
    }
    if (!has_sub || n < 2) return 0;
    if (fabs(sx - cx) > 1e-6 || fabs(sy - cy) > 1e-6) {
        if (n >= max_out) return 0;
        out[n++] = (lt_f32_cubic){
            (float)cx, (float)cy,
            (float)((2.0 * cx + sx) / 3.0), (float)((2.0 * cy + sy) / 3.0),
            (float)((cx + 2.0 * sx) / 3.0), (float)((cy + 2.0 * sy) / 3.0),
            (float)sx, (float)sy
        };
    }
    return n;
}

bool pgb_clip_lt_add_clip(pgb_clip_lt *lt, const pgb_path *path, pgb_mat ctm) {
    if (!lt || path->raw_overflow || path->raw_len < 2) return false;
    if (lt->active && lt->is_empty) return true;
    if (!lt->active) {
        if (lt->u0_a < 0.999f || (int64_t)lt->w * (int64_t)lt->h > 2097152) return false;
    }
    /* Cap recorded clip chain at 262,144 to keep peak RSS strictly bounded */
    if (lt->n_clips >= 262144) return false;

    lt_f32_cubic tmp[64];
    int nc = lt_extract_loop_cubics(path, ctm, tmp, 64);
    if (nc < 2) return false;

    /* Compute exact outer AABB and endpoint centroid */
    double ox0 = 1e30, oy0 = 1e30, ox1 = -1e30, oy1 = -1e30;
    double sx = 0.0, sy = 0.0;
    for (int i = 0; i < nc; i++) {
        const lt_f32_cubic *c = &tmp[i];
        sx += (double)c->x0; sy += (double)c->y0;
        double xs[4] = { c->x0, c->x1, c->x2, c->x3 };
        double ys[4] = { c->y0, c->y1, c->y2, c->y3 };
        for (int k = 0; k < 4; k++) {
            if (xs[k] < ox0) ox0 = xs[k];
            if (xs[k] > ox1) ox1 = xs[k];
            if (ys[k] < oy0) oy0 = ys[k];
            if (ys[k] > oy1) oy1 = ys[k];
        }
    }
    double cx = sx / (double)nc;
    double cy = sy / (double)nc;

    /* Exact degree-6 Bernstein squared radial bounds around (cx, cy) */
    double r2_in = 1e30, r2_out = 0.0;
    int wind = 0;
    for (int i = 0; i < nc; i++) {
        double lo, hi;
        lt_radial_bounds_sq(&tmp[i], cx, cy, &lo, &hi);
        if (lo < r2_in) r2_in = lo;
        if (hi > r2_out) r2_out = hi;
        wind += lt_cubic_ray_wind(tmp[i].x0, tmp[i].y0, tmp[i].x1, tmp[i].y1,
                                  tmp[i].x2, tmp[i].y2, tmp[i].x3, tmp[i].y3, cx, cy, 0);
    }

    float r_in_f = -1.0f, r2_in_f = -1.0f;
    float ix0 = 1e30f, iy0 = 1e30f, ix1 = -1e30f, iy1 = -1e30f;
    if (wind != 0 && r2_in > 1e-6) {
        /* Jordan Curve Theorem: boundary never enters D(c, sqrt(r2_in)) and c is inside ->
         * entire disk and inscribed square are 100% certified inside this clip! */
        double ri = sqrt(r2_in) * (1.0 - 2e-5);
        if (ri > 1e-4) {
            r_in_f = (float)ri;
            r2_in_f = (float)(ri * ri);
            double half = ri * 0.7071060;
            ix0 = (float)(cx - half); iy0 = (float)(cy - half);
            ix1 = (float)(cx + half); iy1 = (float)(cy + half);
        }
    }
    double ro = sqrt(r2_out) * (1.0 + 2e-5) + 1e-3;
    float r_out_f = (float)ro;
    float r2_out_f = (float)(ro * ro);

    /* Ensure storage */
    if (lt->n_clips >= lt->clips_cap) {
        int ncap = lt->clips_cap ? lt->clips_cap * 2 : 1024;
        lt_bclip *nc_arr = (lt_bclip *)realloc(lt->clips, (size_t)ncap * sizeof(lt_bclip));
        if (!nc_arr) return false;
        lt->clips = nc_arr; lt->clips_cap = ncap;
    }
    if (lt->n_cubics + (uint32_t)nc > lt->cubics_cap) {
        uint32_t ncap = lt->cubics_cap ? lt->cubics_cap * 2 : 8192u;
        while (ncap < lt->n_cubics + (uint32_t)nc) ncap *= 2;
        lt_f32_cubic *ncu = (lt_f32_cubic *)realloc(lt->cubics, (size_t)ncap * sizeof(lt_f32_cubic));
        if (!ncu) return false;
        lt->cubics = ncu; lt->cubics_cap = ncap;
    }

    uint32_t coff = lt->n_cubics;
    memcpy(lt->cubics + coff, tmp, (size_t)nc * sizeof(lt_f32_cubic));
    lt->n_cubics += (uint32_t)nc;

    lt->clips[lt->n_clips++] = (lt_bclip){
        (float)(ox0 - 1e-3), (float)(oy0 - 1e-3), (float)(ox1 + 1e-3), (float)(oy1 + 1e-3),
        ix0, iy0, ix1, iy1,
        (float)cx, (float)cy,
        r_in_f, r_out_f, r2_in_f, r2_out_f,
        coff, (uint16_t)nc, 0u,
        lt->cur_rgba
    };

    if (!lt->active) {
        lt->active = true;
        lt->live_x0 = fmax(0.0, ox0);
        lt->live_y0 = fmax(0.0, oy0);
        lt->live_x1 = fmin((double)lt->w, ox1);
        lt->live_y1 = fmin((double)lt->h, oy1);
    } else {
        if (ox0 > lt->live_x0) lt->live_x0 = ox0;
        if (oy0 > lt->live_y0) lt->live_y0 = oy0;
        if (ox1 < lt->live_x1) lt->live_x1 = ox1;
        if (oy1 < lt->live_y1) lt->live_y1 = oy1;
    }
    if (lt->live_x0 >= lt->live_x1 || lt->live_y0 >= lt->live_y1) {
        lt->is_empty = true;
    }
    return true;
}

/* Check if a path provably covers the entire conservative bbox [x0, x1] x [y0, y1] of S_t. */
static bool lt_path_covers_bbox(const pgb_path *path, pgb_mat ctm,
                                double x0, double y0, double x1, double y1) {
    if (path->raw_overflow || path->raw_len < 4) return false;
    double vx[32], vy[32];
    int nv = 0, n_subs = 0;
    for (int i = 0; i < path->raw_len; i++) {
        const pgb_raw_seg *rs = &path->raw[i];
        if (rs->kind == 0) {
            if (n_subs > 0 || nv >= 32) return false;
            n_subs++;
            pgb_mat_apply(ctm, rs->x0, rs->y0, &vx[nv], &vy[nv]);
            nv++;
        } else if (rs->kind == 1) {
            if (nv >= 32) return false;
            double px, py;
            pgb_mat_apply(ctm, rs->x0, rs->y0, &px, &py);
            if (nv == 0 || hypot(px - vx[nv - 1], py - vy[nv - 1]) > 1e-9) {
                vx[nv] = px; vy[nv] = py; nv++;
            }
        } else if (rs->kind == 3) {
            if (nv > 1 && hypot(vx[nv - 1] - vx[0], vy[nv - 1] - vy[0]) <= 1e-9) nv--;
        } else {
            return false;
        }
    }
    if (n_subs != 1 || nv < 3) return false;
    if (hypot(vx[nv - 1] - vx[0], vy[nv - 1] - vy[0]) <= 1e-9) nv--;
    if (nv < 3) return false;

    int sign = 0;
    for (int i = 0; i < nv; i++) {
        int j = (i + 1) % nv, k = (i + 2) % nv;
        double cr = (vx[j] - vx[i]) * (vy[k] - vy[j]) - (vy[j] - vy[i]) * (vx[k] - vx[j]);
        if (fabs(cr) <= 1e-9) continue;
        int s = (cr > 0.0) ? 1 : -1;
        if (sign == 0) sign = s;
        else if (s != sign) return false;
    }
    if (sign == 0) return false;

    double cx[4] = { x0, x1, x1, x0 };
    double cy[4] = { y0, y0, y1, y1 };
    for (int c = 0; c < 4; c++) {
        for (int i = 0; i < nv; i++) {
            int j = (i + 1) % nv;
            double cr = (vx[j] - vx[i]) * (cy[c] - vy[i]) - (vy[j] - vy[i]) * (cx[c] - vx[i]);
            if ((double)sign * cr < -1e-7) return false;
        }
    }
    return true;
}

bool pgb_clip_lt_paint(pgb_clip_lt *lt, const pgb_path *path, pgb_mat ctm,
                       float r, float g, float b, float alpha, pgb_blend_mode bm) {
    if (!lt || !lt->active) return false;
    if (lt->is_empty) return true;
    if (!lt_path_covers_bbox(path, ctm, lt->live_x0, lt->live_y0, lt->live_x1, lt->live_y1)) {
        return false;
    }
    if (alpha <= 0.0f) return true;

    if (bm == PGB_BM_NORMAL && alpha >= 1.0f) {
        lt->ur = r; lt->ug = g; lt->ub = b; lt->ua = 1.0f;
    } else {
        uint8_t px[4] = { pgb_f2u8(lt->ur), pgb_f2u8(lt->ug), pgb_f2u8(lt->ub), 255 };
        uint8_t sa = pgb_f2u8(alpha);
        pgb_composite_pixel_premul(px, pgb_f2u8(r * alpha), pgb_f2u8(g * alpha), pgb_f2u8(b * alpha), sa, bm);
        lt->ur = (float)px[0] / 255.0f;
        lt->ug = (float)px[1] / 255.0f;
        lt->ub = (float)px[2] / 255.0f;
        lt->ua = 1.0f;
    }
    lt->cur_rgba = lt_pack_rgba(lt->ur, lt->ug, lt->ub, 1.0f);
    return true;
}

/* ============================================================================
 * Parallel 8x8 Tile + 4x4 Boundary Supersampling Materialization
 * ============================================================================ */

typedef struct lt_mat_ctx {
    const pgb_clip_lt *lt;
    const lt_bnode *tree;
    int L;
    uint32_t final_rgba;
    uint32_t *out_rgba;
    uint8_t *out_clip;
    int w, h;
} lt_mat_ctx;

static inline uint32_t lt_color_for_d(const lt_mat_ctx *mc, int d) {
    return (d < mc->lt->n_clips) ? mc->lt->clips[d].color_before : mc->final_rgba;
}

static void lt_render_tile(const lt_mat_ctx *mc, int x0, int y0, int x1, int y1) {
    int tw = x1 - x0, th = y1 - y0;
    if (tw <= 0 || th <= 0) return;

    int d = lt_btree_first_excl_tile(mc->tree, mc->L, mc->lt,
                                     (float)x0, (float)y0, (float)x1, (float)y1);
    if (d >= 0) {
        uint32_t col = lt_color_for_d(mc, d);
        uint8_t cm = (d == mc->lt->n_clips) ? 255u : 0u;
        for (int y = y0; y < y1; y++) {
            uint32_t *row = mc->out_rgba + (size_t)y * (size_t)mc->w + (size_t)x0;
            for (int i = 0; i < tw; i++) row[i] = col;
            if (mc->out_clip) {
                memset(mc->out_clip + (size_t)y * (size_t)mc->w + (size_t)x0, cm, (size_t)tw);
            }
        }
        return;
    }

    if (tw > 1 || th > 1) {
        int mx = (tw > 1) ? (x0 + tw / 2) : x1;
        int my = (th > 1) ? (y0 + th / 2) : y1;
        lt_render_tile(mc, x0, y0, mx, my);
        if (mx < x1) lt_render_tile(mc, mx, y0, x1, my);
        if (my < y1) lt_render_tile(mc, x0, my, mx, y1);
        if (mx < x1 && my < y1) lt_render_tile(mc, mx, my, x1, y1);
        return;
    }

    /* 1x1 boundary pixel: exact 4x4 stratified subpixel averaging */
    uint32_t sr = 0, sg = 0, sb = 0, sc = 0;
    int N = mc->lt->n_clips;
    for (int sy = 0; sy < 4; sy++) {
        float py = (float)y0 + ((float)sy + 0.5f) * 0.25f;
        for (int sx = 0; sx < 4; sx++) {
            float px = (float)x0 + ((float)sx + 0.5f) * 0.25f;
            int sd = lt_btree_first_excl_pt(mc->tree, mc->L, mc->lt, px, py);
            uint32_t c = lt_color_for_d(mc, sd);
            sr += c & 0xFFu;
            sg += (c >> 8) & 0xFFu;
            sb += (c >> 16) & 0xFFu;
            if (sd == N) sc++;
        }
    }
    uint32_t rr = (sr + 8u) >> 4;
    uint32_t gg = (sg + 8u) >> 4;
    uint32_t bb = (sb + 8u) >> 4;
    mc->out_rgba[(size_t)y0 * (size_t)mc->w + (size_t)x0] = rr | (gg << 8) | (bb << 16) | 0xFF000000u;
    if (mc->out_clip) {
        mc->out_clip[(size_t)y0 * (size_t)mc->w + (size_t)x0] = (uint8_t)((sc * 255u + 8u) >> 4);
    }
}

static void lt_mat_strip_task(int strip_idx, int wid, void *v) {
    (void)wid;
    const lt_mat_ctx *mc = (const lt_mat_ctx *)v;
    int y0 = strip_idx * 8;
    int y1 = y0 + 8;
    if (y1 > mc->h) y1 = mc->h;
    for (int x0 = 0; x0 < mc->w; x0 += 8) {
        int x1 = x0 + 8;
        if (x1 > mc->w) x1 = mc->w;
        lt_render_tile(mc, x0, y0, x1, y1);
    }
}

void pgb_clip_lt_materialize(pgb_clip_lt *lt, pgb_surface *surf, bool need_clip_mask) {
    if (!lt || !lt->active) return;

    int N = lt->n_clips;
    if (N > 0) {
        int L = 1;
        while (L < N) L <<= 1;
        lt_bnode *tree = (lt_bnode *)malloc((size_t)(2 * L) * sizeof(lt_bnode));
        if (tree) {
            for (int j = 0; j < N; j++) {
                const lt_bclip *cl = &lt->clips[j];
                tree[L + j] = (lt_bnode){
                    cl->ix0, cl->iy0, cl->ix1, cl->iy1,
                    cl->cx, cl->cy, cl->r_in, cl->r2_in
                };
            }
            lt_bnode ident = { -1e9f, -1e9f, 1e9f, 1e9f, 0.0f, 0.0f, 1e9f, 1e18f };
            for (int j = N; j < L; j++) tree[L + j] = ident;
            for (int u = L - 1; u >= 1; u--) {
                tree[u] = lt_bnode_merge(tree[u * 2], tree[u * 2 + 1]);
            }

            uint8_t *clip_out = NULL;
            if (need_clip_mask) {
                size_t npx = (size_t)surf->w * (size_t)surf->h;
                if (!surf->clip) surf->clip = (uint8_t *)malloc(npx);
                clip_out = surf->clip;
            }

            lt_mat_ctx mc = { lt, tree, L, lt->cur_rgba, (uint32_t *)surf->rgba, clip_out, lt->w, lt->h };
            int n_strips = (lt->h + 7) / 8;
            pgb_parallel_for(n_strips, lt->nthreads, lt_mat_strip_task, &mc);
            free(tree);
        }
    }

    /* Reset engine and immediately release clip buffers */
    free(lt->clips);  lt->clips = NULL;  lt->n_clips = 0;  lt->clips_cap = 0;
    free(lt->cubics); lt->cubics = NULL; lt->n_cubics = 0; lt->cubics_cap = 0;
    lt->active = false;
    lt->is_empty = false;
    lt->live_x0 = 0.0; lt->live_y0 = 0.0;
    lt->live_x1 = (double)lt->w; lt->live_y1 = (double)lt->h;
}
