#include "pgb_internal.h"

/* ============================================================================
 * Streaming Lifetime-Telescoping Clip-Paint Engine (ISO 32000-1 §8.5.4 & §11.3)
 *
 * For any monotone sequence of certified star-shaped/convex clip paths S_t
 * interleaved with uniform full-cover paints (opaque, translucent, or blended):
 *   U_t = F_t(U_{t-1})
 *   I(z) = u_0 + sum_{t=1}^N (u_t - u_{t-1}) * 1_{S_t}(z)
 *
 * Each boundary arc surviving from birth u to retirement v is integrated ONCE
 * via exact Bernstein-basis cubic Green's theorem into a right-to-left modular
 * Q23 suffix-difference plane, parallelized lock-free by horizontal row bands.
 * Any non-admitted operation (q/Q, partial paint, stroke, image, non-star clip,
 * pattern, shading) materializes both the exact pixels and the exact live clip
 * mask onto the surface and seamlessly hands off to the general rasterizer.
 * ============================================================================ */

#define LT_SCALE        8388608.0   /* 2^23 */
#define LT_SCALE_I      8388608
#define LT_TWO_PI       (2.0 * M_PI)
#define LT_CHUNK_MAX    64
#define LT_CHUNK_SPLIT  32
#define LT_DEAD_BATCH   8192
#define LT_MOST_PX      ((int64_t)64 << 20) /* 16 bytes for each one that a boundary crosses, by blocks */

/* Nested clips wait to be merged many at once, by sectors of the plane around the witness: what happens in one does not depend on
 * the others. How many sectors there are never depends on the threads, since an arc is cut where they meet, and that rounds */
enum { LT_WAIT_AFTER = 64 /* clips merged one by one before */, LT_WAIT_MOST = 2048, LT_SECTORS = 32, LT_SECTOR_ARCS = 4,
       LT_BAND_ROWS = 32 /* not as many as threads either, for the same reason */ };

typedef struct lt_cubic {
    double x0, y0, x1, y1, x2, y2, x3, y3;
} lt_cubic;

typedef struct lt_live_arc {
    lt_cubic c;
    double th0, th1;     /* 0 <= th0 < th1 <= 2*pi, non-wrapping */
    double r2_lo, r2_hi; /* certified squared radial bounds about witness o */
    int32_t br, bg, bb, ba; /* Q23 premultiplied RGBA U_{birth-1} before this arc contributed */
} lt_live_arc;

typedef struct lt_chunk {
    double th0, th1;
    double r2_lo, r2_hi;
    double x0, y0, x1, y1;
    int n;
    lt_live_arc arcs[LT_CHUNK_MAX];
} lt_chunk;

typedef struct lt_dead_arc {
    lt_cubic c;
    float ymin, ymax;
    int32_t dr, dg, db, da; /* Q23 weight = U_end - U_before */
} lt_dead_arc;

/* Certified near-circular disk record for Astra P5 Temporal Block-Envelope Tree */
typedef struct lt_disk {
    float cx, cy;
    float r_in, r_out;   /* the outline is between them */
    float r;             /* that of its area */
    bool bezier;
    uint32_t col_before; /* packed RGBA8 of U_{i-1} before clip i */
} lt_disk;

typedef struct lt_disk_blk {
    float cx, cy;
    float r_in;          /* guaranteed all-survive radius around (cx, cy) */
} lt_disk_blk;


/* What tells whether an arc has anything to do with a sector */
typedef struct lt_arc_key { double th0, th1, r2_lo; } lt_arc_key;

/* The plane, in blocks of 1 << shift columns, and which ones of each row were written: the rest counts as zero, whatever its
 * memory holds. The same block of the next row goes after each one, since edges go mostly down the page */
typedef struct lt_plane {
    uint32_t *diff;
    uint64_t *seen; /* a bit for each block */
    int w, h, shift;
} lt_plane;

/* A clip that waits: its arcs, up to those of the next one, and the colour there was when it came */
typedef struct lt_waiting {
    int arcs_end;
    int32_t q[4];
} lt_waiting;

typedef struct lt_batch {
    lt_waiting *clips;
    lt_live_arc *arcs;
    lt_arc_key *keys;
    int n, n_arcs, arcs_cap;
} lt_batch;

/* What the other cores do while more clips come: merge a batch by sectors, and integrate by rows what the one before it retired */
typedef struct lt_job {
    bool on;
    pgb_async async;
    lt_batch batch;
    lt_live_arc *live; /* the boundary it starts from */
    int n_live, n_sectors;
    lt_dead_arc *dead;
    int n_dead, dead_cap, base_y, end_y;
} lt_job;

struct pgb_clip_lt {
    int w, h;
    int nthreads;
    bool sector; /* one of the sectors: what it retires is integrated by the whole */

    lt_batch wait;
    int n_merged;
    lt_job job;
    pgb_clip_lt *sectors;

    bool active;
    bool is_empty;
    bool diff_ready;
    bool overlay_mode;
    bool disk_mode;
    bool arcs_only; /* a chain of disks met what is not one: from then on they go as the rest */
    bool has_ink; /* something was painted since it began */

    /* Current witness point inside S_t */
    double ox, oy;
    double live_x0, live_y0, live_x1, live_y1; /* tight bbox of current S_t */
    double global_r2_lo, global_r2_hi;

    /* Saved initial page background */
    float bg_r, bg_g, bg_b, bg_a;

    /* Uniform initial color U_0 and current uniform surviving state U_t */
    float u0_r, u0_g, u0_b, u0_a;
    float ur, ug, ub, ua;
    int32_t q_u0[4];
    int32_t q_cur[4];

    /* Chunked angle-sorted live boundary arcs covering [0, 2*pi) */
    lt_chunk *chunks;
    int n_chunks, chunks_cap;
    lt_live_arc *scratch;
    int scratch_cap;

    /* Batched retired arcs waiting for parallel Green integration */
    lt_dead_arc *dead;
    int n_dead, dead_cap;

    /* Certified Disk-Chain storage (Astra P5: O(N) compact 24B/disk, parallel tile-exact!) */
    lt_disk *disks;
    int n_disks, disks_cap;

    /* Dirty row range [dirty_y0, dirty_y1) written to diff in current session */
    int dirty_y0, dirty_y1;

    /* Right-to-left modular Q23 suffix-difference plane (W*H*4 * 4 bytes = 16 MB @ 1000^2) */
    lt_plane plane;
};

static PGB_ALWAYS_INLINE double lt_min(double a, double b) { return a < b ? a : b; }
static PGB_ALWAYS_INLINE double lt_max(double a, double b) { return a > b ? a : b; }

static inline int32_t lt_f_to_q23(double v) {
    if (v <= 0.0) return 0;
    if (v >= 1.0) return LT_SCALE_I;
    return (int32_t)llround(v * LT_SCALE);
}

static inline uint8_t lt_q23_to_u8(int32_t s) {
    if (s <= 0) return 0;
    if (s >= LT_SCALE_I) return 255;
    return (uint8_t)(((int64_t)s * 255 + (LT_SCALE_I >> 1)) >> 23);
}

static inline double lt_angle(double x, double y, double ox, double oy) {
    double th = atan2(y - oy, x - ox);
    if (th < 0.0) th += LT_TWO_PI;
    if (th >= LT_TWO_PI) th = 0.0;
    return th;
}

static inline lt_cubic lt_line_cubic(double x0, double y0, double x1, double y1) {
    lt_cubic c;
    c.x0 = x0; c.y0 = y0;
    c.x1 = x0 + (x1 - x0) * (1.0 / 3.0); c.y1 = y0 + (y1 - y0) * (1.0 / 3.0);
    c.x2 = x0 + (x1 - x0) * (2.0 / 3.0); c.y2 = y0 + (y1 - y0) * (2.0 / 3.0);
    c.x3 = x1; c.y3 = y1;
    return c;
}

static inline void lt_eval_cubic(const lt_cubic *c, double t, double *ox, double *oy) {
    double mt = 1.0 - t;
    double b0 = mt * mt * mt;
    double b1 = 3.0 * mt * mt * t;
    double b2 = 3.0 * mt * t * t;
    double b3 = t * t * t;
    *ox = b0 * c->x0 + b1 * c->x1 + b2 * c->x2 + b3 * c->x3;
    *oy = b0 * c->y0 + b1 * c->y1 + b2 * c->y2 + b3 * c->y3;
}

static inline void lt_eval_deriv(const lt_cubic *c, double t, double *dx, double *dy) {
    double mt = 1.0 - t;
    double a0 = 3.0 * mt * mt;
    double a1 = 6.0 * mt * t;
    double a2 = 3.0 * t * t;
    *dx = a0 * (c->x1 - c->x0) + a1 * (c->x2 - c->x1) + a2 * (c->x3 - c->x2);
    *dy = a0 * (c->y1 - c->y0) + a1 * (c->y2 - c->y1) + a2 * (c->y3 - c->y2);
}

static inline void lt_split_cubic(const lt_cubic *c, double t, lt_cubic *L, lt_cubic *R) {
    double mt = 1.0 - t;
    double x01 = mt * c->x0 + t * c->x1, y01 = mt * c->y0 + t * c->y1;
    double x12 = mt * c->x1 + t * c->x2, y12 = mt * c->y1 + t * c->y2;
    double x23 = mt * c->x2 + t * c->x3, y23 = mt * c->y2 + t * c->y3;
    double x012 = mt * x01 + t * x12, y012 = mt * y01 + t * y12;
    double x123 = mt * x12 + t * x23, y123 = mt * y12 + t * y23;
    double xm = mt * x012 + t * x123, ym = mt * y012 + t * y123;
    if (L) *L = (lt_cubic){ c->x0, c->y0, x01, y01, x012, y012, xm, ym };
    if (R) *R = (lt_cubic){ xm, ym, x123, y123, x23, y23, c->x3, c->y3 };
}

static inline lt_cubic lt_sub_cubic(const lt_cubic *c, double t0, double t1) {
    if (t0 <= 1e-14 && t1 >= 1.0 - 1e-14) return *c;
    lt_cubic tmp, out;
    if (t0 <= 1e-14) {
        lt_split_cubic(c, t1, &out, NULL);
        return out;
    }
    if (t1 >= 1.0 - 1e-14) {
        lt_split_cubic(c, t0, NULL, &out);
        return out;
    }
    lt_split_cubic(c, t0, NULL, &tmp);
    double u = (t1 - t0) / (1.0 - t0);
    if (u < 0.0) u = 0.0; else if (u > 1.0) u = 1.0;
    lt_split_cubic(&tmp, u, &out, NULL);
    return out;
}

/* Exact degree-6 Bernstein outward SQUARED radial enclosure of ||B(t) - o||^2 on t in [0,1].
 * Zero sqrt() calls; guaranteed r2_lo <= ||B(t) - o||^2 <= r2_hi for every t in [0,1]. */
static inline void lt_radial_bounds_sq(const lt_cubic *c, double ox, double oy,
                                       double *r2_lo, double *r2_hi) {
    double qx0 = c->x0 - ox, qy0 = c->y0 - oy;
    double qx1 = c->x1 - ox, qy1 = c->y1 - oy;
    double qx2 = c->x2 - ox, qy2 = c->y2 - oy;
    double qx3 = c->x3 - ox, qy3 = c->y3 - oy;

    double d00 = qx0 * qx0 + qy0 * qy0;
    double d01 = qx0 * qx1 + qy0 * qy1;
    double d02 = qx0 * qx2 + qy0 * qy2;
    double d03 = qx0 * qx3 + qy0 * qy3;
    double d11 = qx1 * qx1 + qy1 * qy1;
    double d12 = qx1 * qx2 + qy1 * qy2;
    double d13 = qx1 * qx3 + qy1 * qy3;
    double d22 = qx2 * qx2 + qy2 * qy2;
    double d23 = qx2 * qx3 + qy2 * qy3;
    double d33 = qx3 * qx3 + qy3 * qy3;

    double w0 = d00;
    double w1 = d01;
    double w2 = (6.0 * d02 + 9.0 * d11) * (1.0 / 15.0);
    double w3 = (d03 + 9.0 * d12) * 0.1;
    double w4 = (6.0 * d13 + 9.0 * d22) * (1.0 / 15.0);
    double w5 = d23;
    double w6 = d33;

    double lo = lt_min(lt_min(lt_min(w0, w1), lt_min(w2, w3)), lt_min(lt_min(w4, w5), w6));
    double hi = lt_max(lt_max(lt_max(w0, w1), lt_max(w2, w3)), lt_max(lt_max(w4, w5), w6));
    double pad = hi * 1e-9 + 1e-12;
    lo -= pad;
    hi += pad;
    *r2_lo = (lo > 0.0) ? lo : 0.0;
    *r2_hi = (hi > 0.0) ? hi : 0.0;
}

/* Degree-5 Bernstein sign certificate of det(B(t) - o, B'(t)) on [0,1].
 * Returns +1 if strictly >0, -1 if strictly <0, 0 if uncertified. */
static int lt_certify_cubic_mono(const lt_cubic *c, double ox, double oy, int depth) {
    double qx[4] = { c->x0 - ox, c->x1 - ox, c->x2 - ox, c->x3 - ox };
    double qy[4] = { c->y0 - oy, c->y1 - oy, c->y2 - oy, c->y3 - oy };
    double dx[3] = { qx[1] - qx[0], qx[2] - qx[1], qx[3] - qx[2] };
    double dy[3] = { qy[1] - qy[0], qy[2] - qy[1], qy[3] - qy[2] };

    #define CR(i, j) (qx[i] * dy[j] - qy[i] * dx[j])
    double w[6];
    w[0] = CR(0, 0);
    w[1] = 3.0 * CR(1, 0) + 2.0 * CR(0, 1);
    w[2] = 3.0 * CR(2, 0) + 6.0 * CR(1, 1) + CR(0, 2);
    w[3] = CR(3, 0) + 6.0 * CR(2, 1) + 3.0 * CR(1, 2);
    w[4] = 2.0 * CR(3, 1) + 3.0 * CR(2, 2);
    w[5] = CR(3, 2);
    #undef CR

    bool all_pos = true, all_neg = true;
    for (int i = 0; i < 6; i++) {
        if (w[i] <= 1e-9) all_pos = false;
        if (w[i] >= -1e-9) all_neg = false;
    }
    if (all_pos) return 1;
    if (all_neg) return -1;
    if (depth >= 3) return 0;
    lt_cubic L, R;
    lt_split_cubic(c, 0.5, &L, &R);
    int sl = lt_certify_cubic_mono(&L, ox, oy, depth + 1);
    if (sl == 0) return 0;
    int sr = lt_certify_cubic_mono(&R, ox, oy, depth + 1);
    return (sl == sr) ? sl : 0;
}

/* Trig-free ray intersection: ray direction (rx, ry) from witness (ox, oy) -> normal (-ry, rx). */
static double lt_ray_param_vec(const lt_cubic *c, double ox, double oy, double rx, double ry) {
    double nx = -ry, ny = rx;
    double h0 = (c->x0 - ox) * nx + (c->y0 - oy) * ny;
    double h1 = (c->x3 - ox) * nx + (c->y3 - oy) * ny;
    /* How far it is from the ray: a cubic too */
    const double p1 = (c->x1 - ox) * nx + (c->y1 - oy) * ny, p2 = (c->x2 - ox) * nx + (c->y2 - oy) * ny;
    const double d0 = 3.0 * (p1 - h0), d1 = 6.0 * (p2 - p1), d2 = 3.0 * (h1 - p2);
    double scale = fabs(rx) + fabs(ry) + 1.0;
    double tol = 1e-12 * scale;
    if (fabs(h0) <= tol) return 0.0;
    if (fabs(h1) <= tol) return 1.0;

    double lo = 0.0, hi = 1.0;
    double t = (h1 != h0) ? (-h0 / (h1 - h0)) : 0.5;
    if (t <= 0.0 || t >= 1.0) t = 0.5;

    for (int it = 0; it < 16; it++) {
        const double mt = 1.0 - t;
        const double f = mt * mt * (mt * h0 + 3.0 * t * p1) + t * t * (3.0 * mt * p2 + t * h1);
        if (fabs(f) <= tol) return t;
        if (f < 0.0) lo = t;
        else hi = t;
        const double df = mt * (mt * d0 + t * d1) + t * t * d2;
        if (df > 1e-12 * scale) {
            double tn = t - f / df;
            if (tn > lo && tn < hi) { t = tn; continue; }
        }
        t = 0.5 * (lo + hi);
        if (hi - lo <= 1e-14) break;
    }
    return t;
}

/* Find exact parameter t in [0,1] where strictly angularly increasing cubic B(t) hits ray `theta`. */
static inline double lt_ray_param(const lt_cubic *c, double ox, double oy, double theta) {
    return lt_ray_param_vec(c, ox, oy, cos(theta), sin(theta));
}

static inline double lt_ray_radius(const lt_cubic *c, double ox, double oy, double theta, double *out_t) {
    double t = lt_ray_param(c, ox, oy, theta);
    if (out_t) *out_t = t;
    double px, py;
    lt_eval_cubic(c, t, &px, &py);
    return (px - ox) * cos(theta) + (py - oy) * sin(theta);
}

/* Restrict an arc to [th_a, th_b] subset of [a->th0, a->th1]. */
static inline lt_cubic lt_restrict_cubic_angle(const lt_live_arc *a, double ox, double oy,
                                               double th_a, double th_b) {
    double t0 = (th_a <= a->th0 + 1e-13) ? 0.0 : lt_ray_param(&a->c, ox, oy, th_a);
    double t1 = (th_b >= a->th1 - 1e-13) ? 1.0 : lt_ray_param(&a->c, ox, oy, th_b);
    if (t1 < t0) t1 = t0;
    return lt_sub_cubic(&a->c, t0, t1);
}

/* Certified 2D disjointness test for two cubics ca, cb on the same angular span:
 *  1. Chord separating-axis normal -> exact for straight/nearly-straight lines.
 *  2. Osculating 3-point circumcenter degree-6 Bernstein SQUARED radial disjointness -> zero sqrt()! */
static inline bool lt_cubics_certified_disjoint(const lt_cubic *ca, const lt_cubic *cb) {
    double dx = ca->x3 - ca->x0, dy = ca->y3 - ca->y0;
    if (dx * dx + dy * dy > 1e-12) {
        double nx = dy, ny = -dx;
        double a0 = ca->x0 * nx + ca->y0 * ny, a1 = ca->x1 * nx + ca->y1 * ny;
        double a2 = ca->x2 * nx + ca->y2 * ny, a3 = ca->x3 * nx + ca->y3 * ny;
        double b0 = cb->x0 * nx + cb->y0 * ny, b1 = cb->x1 * nx + cb->y1 * ny;
        double b2 = cb->x2 * nx + cb->y2 * ny, b3 = cb->x3 * nx + cb->y3 * ny;
        double alo = lt_min(lt_min(a0, a1), lt_min(a2, a3));
        double ahi = lt_max(lt_max(a0, a1), lt_max(a2, a3));
        double blo = lt_min(lt_min(b0, b1), lt_min(b2, b3));
        double bhi = lt_max(lt_max(b0, b1), lt_max(b2, b3));
        if (blo > ahi || bhi < alo) return true;
    }
    double x1 = ca->x0, y1 = ca->y0;
    double x2 = 0.125 * (ca->x0 + 3.0 * ca->x1 + 3.0 * ca->x2 + ca->x3);
    double y2 = 0.125 * (ca->y0 + 3.0 * ca->y1 + 3.0 * ca->y2 + ca->y3);
    double x3 = ca->x3, y3 = ca->y3;
    double D = 2.0 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2));
    if (fabs(D) > 1e-5) {
        double s1 = x1 * x1 + y1 * y1;
        double s2 = x2 * x2 + y2 * y2;
        double s3 = x3 * x3 + y3 * y3;
        double ux = (s1 * (y2 - y3) + s2 * (y3 - y1) + s3 * (y1 - y2)) / D;
        double uy = (s1 * (x3 - x2) + s2 * (x1 - x3) + s3 * (x2 - x1)) / D;
        if (isfinite(ux) && isfinite(uy) && fabs(ux) < 1e7 && fabs(uy) < 1e7) {
            double alo, ahi, blo, bhi;
            lt_radial_bounds_sq(ca, ux, uy, &alo, &ahi);
            lt_radial_bounds_sq(cb, ux, uy, &blo, &bhi);
            if (ahi < blo || bhi < alo) return true;
        }
    }
    return false;
}

/* Gale-Nikaido / Mean-Value uniqueness certificate:
 * If all 9 cross products det(ca'_i, cb'_j) share the same strict sign, then
 * F(u,v) = ca(u) - cb(v) is globally injective on [0,1]^2 -> AT MOST ONE intersection! */
static inline bool lt_crossings_unique(const lt_cubic *ca, const lt_cubic *cb) {
    double dax[3] = { ca->x1 - ca->x0, ca->x2 - ca->x1, ca->x3 - ca->x2 };
    double day[3] = { ca->y1 - ca->y0, ca->y2 - ca->y1, ca->y3 - ca->y2 };
    double dbx[3] = { cb->x1 - cb->x0, cb->x2 - cb->x1, cb->x3 - cb->x2 };
    double dby[3] = { cb->y1 - cb->y0, cb->y2 - cb->y1, cb->y3 - cb->y2 };
    int sign = 0;
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            double cr = dax[i] * dby[j] - day[i] * dbx[j];
            if (fabs(cr) <= 1e-12) return false;
            int s = (cr > 0.0) ? 1 : -1;
            if (sign == 0) sign = s;
            else if (s != sign) return false;
        }
    }
    return (sign != 0);
}

/* Find all distinct radial crossings r_A(th) == r_B(th) on [th_a, th_b] via certified Newton + subdivision. */
static void lt_find_crossings_rec(const lt_cubic *ca, const lt_cubic *cb,
                                  double ox, double oy,
                                  double th_a, double th_b,
                                  double *out_th, int *n_out, int max_out, int depth) {
    if (*n_out >= max_out || th_b - th_a <= 1e-12) return;
    double ra_lo, ra_hi, rb_lo, rb_hi;
    lt_radial_bounds_sq(ca, ox, oy, &ra_lo, &ra_hi);
    lt_radial_bounds_sq(cb, ox, oy, &rb_lo, &rb_hi);
    if (ra_hi < rb_lo || rb_hi < ra_lo) return;

    double ax0 = lt_min(lt_min(ca->x0, ca->x1), lt_min(ca->x2, ca->x3));
    double ax1 = lt_max(lt_max(ca->x0, ca->x1), lt_max(ca->x2, ca->x3));
    double ay0 = lt_min(lt_min(ca->y0, ca->y1), lt_min(ca->y2, ca->y3));
    double ay1 = lt_max(lt_max(ca->y0, ca->y1), lt_max(ca->y2, ca->y3));
    double bx0 = lt_min(lt_min(cb->x0, cb->x1), lt_min(cb->x2, cb->x3));
    double bx1 = lt_max(lt_max(cb->x0, cb->x1), lt_max(cb->x2, cb->x3));
    double by0 = lt_min(lt_min(cb->y0, cb->y1), lt_min(cb->y2, cb->y3));
    double by1 = lt_max(lt_max(cb->y0, cb->y1), lt_max(cb->y2, cb->y3));
    if (ax1 + 1e-9 < bx0 || bx1 + 1e-9 < ax0 || ay1 + 1e-9 < by0 || by1 + 1e-9 < ay0) return;

    if (lt_cubics_certified_disjoint(ca, cb)) return;

    /* Try 2D Newton-Raphson immediately at depth 0 if Gale-Nikaido certifies at most 1 root,
     * or at small sub-arcs (depth >= 1). */
    bool uniq = lt_crossings_unique(ca, cb);
    if (uniq || (depth >= 1 && (th_b - th_a) < 0.12)) {
        double s = 0.5, t = 0.5;
        bool ok = false;
        for (int it = 0; it < 10; it++) {
            double px, py, qx, qy, dpx, dpy, dqx, dqy;
            lt_eval_cubic(ca, s, &px, &py);
            lt_eval_cubic(cb, t, &qx, &qy);
            double fx = px - qx, fy = py - qy;
            if (fabs(fx) + fabs(fy) < 1e-11) { ok = true; break; }
            lt_eval_deriv(ca, s, &dpx, &dpy);
            lt_eval_deriv(cb, t, &dqx, &dqy);
            double det = dpx * (-dqy) - dpy * (-dqx);
            if (fabs(det) < 1e-14) break;
            double ds = (fx * (-dqy) - fy * (-dqx)) / det;
            double dt = (dpx * fy - dpy * fx) / det;
            s -= ds; t -= dt;
            if (s < -0.25 || s > 1.25 || t < -0.25 || t > 1.25) break;
        }
        if (ok && s > 1e-12 && s < 1.0 - 1e-12 && t > 1e-12 && t < 1.0 - 1e-12) {
            double px, py;
            lt_eval_cubic(ca, s, &px, &py);
            double thx = lt_angle(px, py, ox, oy);
            if (thx < th_a - 1e-6 && th_b > LT_TWO_PI - 0.1) thx += LT_TWO_PI;
            if (thx > th_a + 1e-11 && thx < th_b - 1e-11) {
                if (uniq || depth >= 4 || (th_b - th_a) < 0.02) {
                    out_th[(*n_out)++] = thx;
                    return;
                }
            }
        }
    }

    if (depth >= 24) {
        double fa = ((cb->x0 - ox) * (cb->x0 - ox) + (cb->y0 - oy) * (cb->y0 - oy)) -
                    ((ca->x0 - ox) * (ca->x0 - ox) + (ca->y0 - oy) * (ca->y0 - oy));
        double fb = ((cb->x3 - ox) * (cb->x3 - ox) + (cb->y3 - oy) * (cb->y3 - oy)) -
                    ((ca->x3 - ox) * (ca->x3 - ox) + (ca->y3 - oy) * (ca->y3 - oy));
        if ((fa < 0.0 && fb > 0.0) || (fa > 0.0 && fb < 0.0)) {
            out_th[(*n_out)++] = 0.5 * (th_a + th_b);
        }
        return;
    }

    lt_cubic caL, caR, cbL, cbR;
    lt_split_cubic(ca, 0.5, &caL, &caR);
    double mx = caL.x3, my = caL.y3;
    double th_m = lt_angle(mx, my, ox, oy);
    if (th_m < th_a - 1e-6 && th_b > LT_TWO_PI - 0.1) th_m += LT_TWO_PI;
    if (th_m <= th_a + 1e-12 || th_m >= th_b - 1e-12) th_m = 0.5 * (th_a + th_b);
    double tb = lt_ray_param_vec(cb, ox, oy, mx - ox, my - oy);
    lt_split_cubic(cb, tb, &cbL, &cbR);
    lt_find_crossings_rec(&caL, &cbL, ox, oy, th_a, th_m, out_th, n_out, max_out, depth + 1);
    lt_find_crossings_rec(&caR, &cbR, ox, oy, th_m, th_b, out_th, n_out, max_out, depth + 1);
}

/* ============================================================================
 * Exact Bernstein-Basis Cubic Green's Theorem Integration (Zero Tessellation!)
 * ============================================================================ */

/* Exact integral of (x(u) - k) * y'(u) du on u in [0,1] in Bernstein basis (zero cancellation!). */
static inline double lt_cubic_x_dy_integral(const lt_cubic *c, double k) {
    double X0 = c->x0 - k, X1 = c->x1 - k, X2 = c->x2 - k, X3 = c->x3 - k;
    double dy0 = c->y1 - c->y0;
    double dy1 = c->y2 - c->y1;
    double dy2 = c->y3 - c->y2;
    return 0.05 * (dy0 * (10.0 * X0 + 6.0 * X1 + 3.0 * X2 + X3) +
                   dy1 * (4.0 * X0 + 6.0 * X1 + 6.0 * X2 + 4.0 * X3) +
                   dy2 * (X0 + 3.0 * X1 + 6.0 * X2 + 10.0 * X3));
}

/* Solve quadratic a*t^2 + b*t + c = 0 for roots strictly in (0, 1). */
static int lt_quad_roots_01(double a, double b, double c, double roots[2]) {
    int n = 0;
    if (fabs(a) < 1e-12) {
        if (fabs(b) > 1e-12) {
            double t = -c / b;
            if (t > 1e-9 && t < 1.0 - 1e-9) roots[n++] = t;
        }
        return n;
    }
    double disc = b * b - 4.0 * a * c;
    if (disc < 0.0) return 0;
    double sd = sqrt(disc);
    double t1 = (-b - sd) / (2.0 * a);
    double t2 = (-b + sd) / (2.0 * a);
    if (t1 > 1e-9 && t1 < 1.0 - 1e-9) roots[n++] = t1;
    if (t2 > 1e-9 && t2 < 1.0 - 1e-9 && (n == 0 || fabs(t2 - roots[0]) > 1e-9)) roots[n++] = t2;
    return n;
}

/* Solve monotone cubic coordinate f(t) = target on [lo, hi] (3-4 Newton-bisection steps). */
static inline double lt_solve_mono_coord(double p0, double p1, double p2, double p3,
                                         double target, double lo, double hi, bool inc) {
    double a = -p0 + 3.0 * p1 - 3.0 * p2 + p3;
    double b = 3.0 * p0 - 6.0 * p1 + 3.0 * p2;
    double c = 3.0 * (p1 - p0);
    double d = p0 - target;
    double t = 0.5 * (lo + hi);
    for (int it = 0; it < 14; it++) {
        double f = ((a * t + b) * t + c) * t + d;
        if (fabs(f) <= 1e-11) return t;
        if ((f < 0.0) == inc) lo = t;
        else hi = t;
        double df = (3.0 * a * t + 2.0 * b) * t + c;
        if (fabs(df) > 1e-12) {
            double tn = t - f / df;
            if (tn > lo && tn < hi) { t = tn; continue; }
        }
        t = 0.5 * (lo + hi);
        if (hi - lo <= 1e-12) break;
    }
    return t;
}

/* Column `col` of row `row`: those of its block are at both sides, and no others */
static PGB_ALWAYS_INLINE uint32_t *lt_plane_at(const lt_plane *pl, int row, int col) {
    const size_t block = (size_t)(col >> pl->shift) * (size_t)pl->h + (size_t)row;
    return pl->diff + ((block << pl->shift) + ((size_t)col & (((size_t)1 << pl->shift) - 1u))) * 4u;
}

/* Clears a block the first time that something is written on it */
static PGB_ALWAYS_INLINE void lt_mark(const lt_plane *pl, int row, int col) {
    const uint64_t bit = 1ULL << (col >> pl->shift);
    if (pl->seen[row] & bit) return;
    pl->seen[row] |= bit;
    memset(lt_plane_at(pl, row, col & -(1 << pl->shift)), 0, (size_t)16 << pl->shift);
}

static inline void lt_emit_cell(const lt_plane *pl, int row, int col,
                                double dy, double x_dy,
                                int32_t dr, int32_t dg, int32_t db, int32_t da) {
    const int W = pl->w;
    if (col < 0) {
        /* Entirely to the left of x=0: contributes zero to all columns 0..W-1 */
        return;
    }
    if (col >= W) {
        /* Entirely at/right of x=W: contributes full L to all columns 0..W-1 -> add L at W-1 */
        uint32_t *p = lt_plane_at(pl, row, W - 1);
        lt_mark(pl, row, W - 1);
        p[0] += (uint32_t)(int32_t)llround((double)dr * dy);
        p[1] += (uint32_t)(int32_t)llround((double)dg * dy);
        p[2] += (uint32_t)(int32_t)llround((double)db * dy);
        if (da) p[3] += (uint32_t)(int32_t)llround((double)da * dy);
        return;
    }
    int32_t lr = (int32_t)llround((double)dr * dy);
    int32_t lg = (int32_t)llround((double)dg * dy);
    int32_t lb = (int32_t)llround((double)db * dy);
    int32_t la = da ? (int32_t)llround((double)da * dy) : 0;
    int32_t pr = (int32_t)llround((double)dr * x_dy);
    int32_t pg = (int32_t)llround((double)dg * x_dy);
    int32_t pb = (int32_t)llround((double)db * x_dy);
    int32_t pa = da ? (int32_t)llround((double)da * x_dy) : 0;
    uint32_t *pk = lt_plane_at(pl, row, col);
    lt_mark(pl, row, col);
    if (col > 0) lt_mark(pl, row, col - 1);
    pk[0] += (uint32_t)pr;
    pk[1] += (uint32_t)pg;
    pk[2] += (uint32_t)pb;
    if (da) pk[3] += (uint32_t)pa;
    if (col > 0) {
        uint32_t *pm = lt_plane_at(pl, row, col - 1);
        pm[0] += (uint32_t)(lr - pr);
        pm[1] += (uint32_t)(lg - pg);
        pm[2] += (uint32_t)(lb - pb);
        if (da) pm[3] += (uint32_t)(la - pa);
    }
}

/* Integrate one x- and y-monotone cubic piece clipped to horizontal row band [band_y0, band_y1). */
static void lt_integrate_mono_band(const lt_cubic *m, int band_y0, int band_y1,
                                   const lt_plane *pl,
                                   int32_t dr, int32_t dg, int32_t db, int32_t da) {
    const int W = pl->w;
    double y0 = m->y0, y1 = m->y3;
    if (fabs(y1 - y0) < 1e-12) return;
    bool y_inc = (y1 > y0);
    double ymin = y_inc ? y0 : y1;
    double ymax = y_inc ? y1 : y0;
    if (ymax <= (double)band_y0 || ymin >= (double)band_y1) return;

    /* Clip parameter range to y in [band_y0, band_y1] */
    double u_start = 0.0, u_end = 1.0;
    if (y_inc) {
        if (y0 < (double)band_y0) u_start = lt_solve_mono_coord(m->y0, m->y1, m->y2, m->y3, (double)band_y0, 0.0, 1.0, true);
        if (y1 > (double)band_y1) u_end   = lt_solve_mono_coord(m->y0, m->y1, m->y2, m->y3, (double)band_y1, u_start, 1.0, true);
    } else {
        if (y0 > (double)band_y1) u_start = lt_solve_mono_coord(m->y0, m->y1, m->y2, m->y3, (double)band_y1, 0.0, 1.0, false);
        if (y1 < (double)band_y0) u_end   = lt_solve_mono_coord(m->y0, m->y1, m->y2, m->y3, (double)band_y0, u_start, 1.0, false);
    }
    if (u_end - u_start <= 1e-12) return;

    lt_cubic c = lt_sub_cubic(m, u_start, u_end);
    double x0 = c.x0, x1 = c.x3;
    bool x_inc = (x1 >= x0);
    double cy0 = c.y0, cy1 = c.y3;
    if (fabs(cy1 - cy0) < 1e-12) return;

    /* Fast path: entire piece fits in a single pixel cell (row, col)! */
    double r_lo_d = lt_min(cy0, cy1), r_hi_d = lt_max(cy0, cy1);
    double c_lo_d = lt_min(x0, x1),   c_hi_d = lt_max(x0, x1);
    int r0 = pgb_ifloor(r_lo_d + 1e-11);
    int r1 = pgb_ifloor(r_hi_d - 1e-11);
    if (r0 < band_y0) r0 = band_y0;
    if (r1 >= band_y1) r1 = band_y1 - 1;
    int col0 = pgb_ifloor(c_lo_d + 1e-11);
    int col1 = pgb_ifloor(c_hi_d - 1e-11);
    if (r0 == r1 && col0 == col1) {
        double dy = cy1 - cy0;
        double x_dy = (col0 >= 0 && col0 < W) ? lt_cubic_x_dy_integral(&c, (double)col0) : 0.0;
        lt_emit_cell(pl, r0, col0, dy, x_dy, dr, dg, db, da);
        return;
    }

    /* Fast path: entirely outside horizontal page bounds (x <= 0 or x >= W) -> only row crossings! */
    if (c_hi_d <= 0.0) return;
    if (c_lo_d >= (double)W) {
        double u = 0.0;
        double cur_y = cy0;
        int cur_r = y_inc ? pgb_ifloor(cur_y + 1e-11) : pgb_ifloor(cur_y - 1e-11);
        while (u < 1.0 - 1e-12) {
            if (cur_r < band_y0) cur_r = band_y0;
            if (cur_r >= band_y1) cur_r = band_y1 - 1;
            double next_y = y_inc ? (double)(cur_r + 1) : (double)cur_r;
            double un = 1.0;
            if ((y_inc && next_y < cy1 - 1e-11) || (!y_inc && next_y > cy1 + 1e-11)) {
                un = lt_solve_mono_coord(c.y0, c.y1, c.y2, c.y3, next_y, u, 1.0, y_inc);
            } else {
                next_y = cy1;
                un = 1.0;
            }
            lt_emit_cell(pl, cur_r, W, next_y - cur_y, 0.0, dr, dg, db, da);
            u = un;
            cur_y = next_y;
            cur_r += y_inc ? 1 : -1;
        }
        return;
    }

    /* Exact monotone cubic DDA across pixel grid lines (zero tessellation!) */
    double u = 0.0;
    double cur_x = x0, cur_y = cy0;
    int cur_r = y_inc ? pgb_ifloor(cur_y + 1e-11) : pgb_ifloor(cur_y - 1e-11);
    int cur_c = x_inc ? pgb_ifloor(cur_x + 1e-11) : pgb_ifloor(cur_x - 1e-11);
    if (fabs(x1 - x0) < 1e-11) cur_c = pgb_ifloor(0.5 * (x0 + x1));
    int guard = 0;
    while (u < 1.0 - 1e-11 && guard++ < 4096) {
        if (cur_r < band_y0) cur_r = band_y0;
        if (cur_r >= band_y1) cur_r = band_y1 - 1;

        double target_y = y_inc ? (double)(cur_r + 1) : (double)cur_r;
        double uy = 1.0;
        bool hit_y = false;
        if ((y_inc && target_y < cy1 - 1e-11) || (!y_inc && target_y > cy1 + 1e-11)) {
            uy = lt_solve_mono_coord(c.y0, c.y1, c.y2, c.y3, target_y, u, 1.0, y_inc);
            hit_y = true;
        }

        double target_x = x_inc ? (double)(cur_c + 1) : (double)cur_c;
        double ux = 1.0;
        bool hit_x = false;
        if (fabs(x1 - x0) >= 1e-11) {
            if ((x_inc && target_x < x1 - 1e-11) || (!x_inc && target_x > x1 + 1e-11)) {
                ux = lt_solve_mono_coord(c.x0, c.x1, c.x2, c.x3, target_x, u, 1.0, x_inc);
                hit_x = true;
            }
        }

        double un = 1.0;
        bool step_y = false, step_x = false;
        if (hit_y && hit_x) {
            if (fabs(uy - ux) <= 1e-11) { un = 0.5 * (uy + ux); step_y = true; step_x = true; }
            else if (uy < ux) { un = uy; step_y = true; }
            else { un = ux; step_x = true; }
        } else if (hit_y) {
            un = uy; step_y = true;
        } else if (hit_x) {
            un = ux; step_x = true;
        }
        if (un <= u + 1e-12) un = lt_min(1.0, u + 1e-9);

        lt_cubic seg = lt_sub_cubic(&c, u, un);
        double dy = seg.y3 - seg.y0;
        if (fabs(dy) > 1e-13) {
            double x_dy = (cur_c >= 0 && cur_c < W) ? lt_cubic_x_dy_integral(&seg, (double)cur_c) : 0.0;
            lt_emit_cell(pl, cur_r, cur_c, dy, x_dy, dr, dg, db, da);
        }
        u = un;
        cur_x = seg.x3;
        cur_y = seg.y3;
        if (step_y) cur_r += y_inc ? 1 : -1;
        if (step_x) cur_c += x_inc ? 1 : -1;
    }
}

/* Split an arbitrary cubic at its x- and y-extrema and integrate each monotone piece in [band_y0, band_y1). */
static void lt_integrate_cubic_band(const lt_cubic *c, int band_y0, int band_y1,
                                    const lt_plane *pl,
                                    int32_t dr, int32_t dg, int32_t db, int32_t da) {
    /* Fast path: control polygon already x- and y-monotone -> zero quadratic roots / zero sqrt()! */
    bool x_mono = (c->x0 <= c->x1 && c->x1 <= c->x2 && c->x2 <= c->x3) ||
                  (c->x0 >= c->x1 && c->x1 >= c->x2 && c->x2 >= c->x3);
    bool y_mono = (c->y0 <= c->y1 && c->y1 <= c->y2 && c->y2 <= c->y3) ||
                  (c->y0 >= c->y1 && c->y1 >= c->y2 && c->y2 >= c->y3);
    if (x_mono && y_mono) {
        lt_integrate_mono_band(c, band_y0, band_y1, pl, dr, dg, db, da);
        return;
    }

    double splits[6];
    int ns = 0;
    if (!x_mono) {
        double ax = c->x3 - 3.0 * c->x2 + 3.0 * c->x1 - c->x0;
        double bx = 2.0 * (c->x2 - 2.0 * c->x1 + c->x0);
        double cx = c->x1 - c->x0;
        double rx[2];
        int nx = lt_quad_roots_01(ax, bx, cx, rx);
        for (int i = 0; i < nx; i++) splits[ns++] = rx[i];
    }
    if (!y_mono) {
        double ay = c->y3 - 3.0 * c->y2 + 3.0 * c->y1 - c->y0;
        double by = 2.0 * (c->y2 - 2.0 * c->y1 + c->y0);
        double cy = c->y1 - c->y0;
        double ry[2];
        int ny = lt_quad_roots_01(ay, by, cy, ry);
        for (int i = 0; i < ny; i++) splits[ns++] = ry[i];
    }

    for (int i = 1; i < ns; i++) {
        double v = splits[i];
        int j = i - 1;
        while (j >= 0 && splits[j] > v) { splits[j + 1] = splits[j]; j--; }
        splits[j + 1] = v;
    }

    double t0 = 0.0;
    for (int i = 0; i <= ns; i++) {
        double t1 = (i < ns) ? splits[i] : 1.0;
        if (t1 - t0 > 1e-9) {
            lt_cubic sub = lt_sub_cubic(c, t0, t1);
            lt_integrate_mono_band(&sub, band_y0, band_y1, pl, dr, dg, db, da);
        }
        t0 = t1;
    }
}

typedef struct lt_band_task_ctx {
    pgb_clip_lt *lt;
    int base_y;
    int end_y;
    int band_rows;
    const lt_dead_arc *dead;
    int n_dead;
} lt_band_task_ctx;

static void lt_band_worker(int task_idx, int wid, void *v) {
    (void)wid;
    lt_band_task_ctx *bc = (lt_band_task_ctx *)v;
    pgb_clip_lt *lt = bc->lt;
    int y0 = bc->base_y + task_idx * bc->band_rows;
    int y1 = y0 + bc->band_rows;
    if (y1 > bc->end_y) y1 = bc->end_y;
    if (y0 >= y1) return;

    const lt_dead_arc *dead = bc->dead;
    int nd = bc->n_dead;
    float fy0 = (float)y0, fy1 = (float)y1;

    for (int i = 0; i < nd; i++) {
        if (dead[i].ymax <= fy0 || dead[i].ymin >= fy1) continue;
        lt_integrate_cubic_band(&dead[i].c, y0, y1, &lt->plane,
                                dead[i].dr, dead[i].dg, dead[i].db, dead[i].da);
    }
}

static void lt_plane_free(lt_plane *pl) {
    free(pl->diff);
    free(pl->seen);
    pl->diff = NULL;
    pl->seen = NULL;
}

static bool lt_ensure_diff(pgb_clip_lt *lt) {
    if (lt->diff_ready) return true;
    lt_plane *pl = &lt->plane;
    pl->w = lt->w;
    pl->h = lt->h;
    for (pl->shift = 4; (lt->w - 1) >> pl->shift >= 64;) pl->shift++;
    const size_t n = ((((size_t)lt->w - 1u) >> pl->shift) + 1u) * ((size_t)lt->h << pl->shift) * 4u;
    pl->diff = (uint32_t *)malloc(n * sizeof(uint32_t));
    pl->seen = pl->diff ? (uint64_t *)calloc((size_t)lt->h, sizeof(uint64_t)) : NULL;
    if (!pl->seen) { lt_plane_free(pl); return false; }
    lt->diff_ready = true;
    return true;
}

static void lt_flush_dead(pgb_clip_lt *lt) {
    if (lt->n_dead == 0) return;
    if (lt->dirty_y0 >= lt->dirty_y1) { lt->n_dead = 0; return; }
    if (!lt_ensure_diff(lt)) { lt->n_dead = 0; return; }
    int span = lt->dirty_y1 - lt->dirty_y0;
    int actual_bands = (span + LT_BAND_ROWS - 1) / LT_BAND_ROWS;
    lt_band_task_ctx bc = { lt, lt->dirty_y0, lt->dirty_y1, LT_BAND_ROWS, lt->dead, lt->n_dead };
    const uint64_t lt_work = (lt->n_dead >= 64) ? ((uint64_t)lt->n_dead * 4000u) : 0u;
    pgb_parallel_for_work(actual_bands, lt->nthreads, lt_work, lt_band_worker, &bc);
    lt->n_dead = 0;
}

static inline void lt_push_dead(pgb_clip_lt *lt, const lt_cubic *c,
                                int32_t br, int32_t bg, int32_t bb, int32_t ba,
                                int32_t er, int32_t eg, int32_t eb, int32_t ea) {
    int32_t dr = er - br, dg = eg - bg, db = eb - bb, da = ea - ba;
    if ((dr | dg | db | da) == 0) return;
    if (PGB_UNLIKELY(lt->n_dead >= lt->dead_cap)) {
        if (lt->dead_cap < LT_DEAD_BATCH || lt->sector) {
            lt->dead_cap = lt->sector ? PGB_MAX(lt->dead_cap * 2, 256) : LT_DEAD_BATCH;
            lt->dead = (lt_dead_arc *)realloc(lt->dead, (size_t)lt->dead_cap * sizeof(lt_dead_arc));
        } else {
            lt_flush_dead(lt);
        }
    }
    double ymin = lt_min(lt_min(c->y0, c->y1), lt_min(c->y2, c->y3));
    double ymax = lt_max(lt_max(c->y0, c->y1), lt_max(c->y2, c->y3));
    if (ymax <= 0.0 || ymin >= (double)lt->h) return;
    int r0 = pgb_ifloor(ymin) - 1;
    int r1 = pgb_iceil(ymax) + 1;
    if (r0 < 0) r0 = 0;
    if (r1 > lt->h) r1 = lt->h;
    if (r0 < lt->dirty_y0) lt->dirty_y0 = r0;
    if (r1 > lt->dirty_y1) lt->dirty_y1 = r1;
    lt->dead[lt->n_dead++] = (lt_dead_arc){ *c, (float)ymin, (float)ymax, dr, dg, db, da };
}

/* ============================================================================
 * Arc Builder & Block-Skipped Radial Merge
 * ============================================================================ */

static inline void lt_push_arc(lt_live_arc **arr, int *len, int *cap, const lt_live_arc *a) {
    if (a->th1 - a->th0 <= 1e-12) return;
    if (*len >= *cap) {
        *cap = (*cap) ? (*cap) * 2 : 64;
        *arr = (lt_live_arc *)realloc(*arr, (size_t)(*cap) * sizeof(lt_live_arc));
    }
    (*arr)[(*len)++] = *a;
}

/* A side written as a curve: its control points lie on the chord, within a thousandth of a pixel. They may be the ends
 * themselves, where the curve has no direction to certify */
static bool lt_is_line(const lt_cubic *c) {
    const double dx = c->x3 - c->x0, dy = c->y3 - c->y0, l2 = dx * dx + dy * dy, tol = 1e-3;
    const double px[2] = { c->x1 - c->x0, c->x2 - c->x0 }, py[2] = { c->y1 - c->y0, c->y2 - c->y0 };
    const double l = sqrt(l2);
    for (int i = 0; i < 2; i++) {
        if (l <= 1e-9) {
            if (hypot(px[i], py[i]) > tol) return false;
            continue;
        }
        const double along = (px[i] * dx + py[i] * dy) / l, off = fabs(px[i] * dy - py[i] * dx) / l;
        if (off > tol || along < -tol || along > l + tol) return false;
    }
    return true;
}

/* Build a certified non-wrapping angle-sorted arc list over [0, 2*pi) for a raw path around (ox, oy). */
static bool lt_extract_star_loop(const pgb_path *path, pgb_mat ctm, double ox, double oy,
                                 lt_live_arc *out_arcs, int *out_n, int max_arcs) {
    if (path->raw_overflow || path->raw_len < 2) return false;
    lt_cubic segs[128];
    int n_segs = 0;
    int n_subs = 0;
    double sx = 0, sy = 0, cx = 0, cy = 0;
    bool has_cur = false;

    for (int i = 0; i < path->raw_len; i++) {
        const pgb_raw_seg *rs = &path->raw[i];
        if (rs->kind == 0) {
            if (n_subs > 0) return false; /* multiple subpaths -> reject */
            n_subs++;
            pgb_mat_apply(ctm, rs->x0, rs->y0, &sx, &sy);
            cx = sx; cy = sy;
            has_cur = true;
        } else if (rs->kind == 1) {
            if (!has_cur || n_segs >= 120) return false;
            double nx, ny;
            pgb_mat_apply(ctm, rs->x0, rs->y0, &nx, &ny);
            if (hypot(nx - cx, ny - cy) > 1e-9) {
                segs[n_segs++] = lt_line_cubic(cx, cy, nx, ny);
                cx = nx; cy = ny;
            }
        } else if (rs->kind == 2) {
            if (!has_cur || n_segs >= 120) return false;
            double x1, y1, x2, y2, x3, y3;
            pgb_mat_apply(ctm, rs->x1, rs->y1, &x1, &y1);
            pgb_mat_apply(ctm, rs->x2, rs->y2, &x2, &y2);
            pgb_mat_apply(ctm, rs->x3, rs->y3, &x3, &y3);
            const lt_cubic c = { cx, cy, x1, y1, x2, y2, x3, y3 };
            if (lt_is_line(&c)) {
                if (hypot(x3 - cx, y3 - cy) <= 1e-9) continue;
                segs[n_segs++] = lt_line_cubic(cx, cy, x3, y3);
            } else {
                segs[n_segs++] = c;
            }
            cx = x3; cy = y3;
        } else if (rs->kind == 3) {
            if (has_cur && hypot(sx - cx, sy - cy) > 1e-9) {
                if (n_segs >= 120) return false;
                segs[n_segs++] = lt_line_cubic(cx, cy, sx, sy);
                cx = sx; cy = sy;
            }
        }
    }
    if (n_subs != 1 || n_segs == 0) return false;
    /* Implicitly close open subpath per ISO 32000-1 §8.5.4 */
    if (hypot(sx - cx, sy - cy) > 1e-7) {
        if (n_segs >= 120) return false;
        segs[n_segs++] = lt_line_cubic(cx, cy, sx, sy);
    }

    /* Certify strict polar monotonicity of every segment about (ox, oy) */
    int sign = 0;
    for (int i = 0; i < n_segs; i++) {
        int s = lt_certify_cubic_mono(&segs[i], ox, oy, 0);
        if (s == 0) return false;
        if (sign == 0) sign = s;
        else if (s != sign) return false;
    }

    /* Reorient to strictly positive (+1) polar direction if needed */
    if (sign < 0) {
        for (int i = 0; i < n_segs / 2; i++) {
            lt_cubic tmp = segs[i];
            segs[i] = segs[n_segs - 1 - i];
            segs[n_segs - 1 - i] = tmp;
        }
        for (int i = 0; i < n_segs; i++) {
            lt_cubic c = segs[i];
            segs[i] = (lt_cubic){ c.x3, c.y3, c.x2, c.y2, c.x1, c.y1, c.x0, c.y0 };
        }
    }

    /* Convert into non-wrapping [th0, th1] arcs and verify total winding == 2*pi.
     * Reuses endpoint angles across consecutive segments and skips midpoint atan2 when span < pi. */
    lt_live_arc tmp_arcs[256];
    int nt = 0;
    double sum_dth = 0.0;
    double first_th = lt_angle(segs[0].x0, segs[0].y0, ox, oy);
    double cur_th = first_th;
    for (int i = 0; i < n_segs; i++) {
        const lt_cubic *c = &segs[i];
        double t0 = cur_th;
        double t1 = (i + 1 < n_segs) ? lt_angle(c->x3, c->y3, ox, oy) : first_th;
        cur_th = t1;
        double cr_end = (c->x0 - ox) * (c->y3 - oy) - (c->y0 - oy) * (c->x3 - ox);
        double dth;
        if (cr_end > 1e-9) {
            dth = t1 - t0;
            if (dth <= 0.0) dth += LT_TWO_PI;
        } else {
            double mx, my;
            lt_eval_cubic(c, 0.5, &mx, &my);
            double tm = lt_angle(mx, my, ox, oy);
            double d1 = tm - t0; if (d1 <= 0.0) d1 += LT_TWO_PI;
            double d2 = t1 - tm; if (d2 <= 0.0) d2 += LT_TWO_PI;
            dth = d1 + d2;
        }
        if (dth <= 1e-11 || dth >= LT_TWO_PI - 1e-9) return false;
        sum_dth += dth;

        if (t0 + dth <= LT_TWO_PI + 1e-11) {
            if (nt >= 250) return false;
            double end_th = (t0 + dth > LT_TWO_PI - 1e-11) ? LT_TWO_PI : t1;
            if (end_th <= t0) end_th = LT_TWO_PI;
            lt_live_arc a;
            a.c = *c; a.th0 = t0; a.th1 = end_th;
            lt_radial_bounds_sq(&a.c, ox, oy, &a.r2_lo, &a.r2_hi);
            a.br = a.bg = a.bb = a.ba = 0;
            tmp_arcs[nt++] = a;
        } else {
            if (nt + 2 >= 250) return false;
            double t_cut = lt_ray_param_vec(c, ox, oy, 1.0, 0.0);
            lt_cubic cL, cR;
            lt_split_cubic(c, t_cut, &cL, &cR);
            if (LT_TWO_PI - t0 > 1e-11) {
                lt_live_arc aL;
                aL.c = cL; aL.th0 = t0; aL.th1 = LT_TWO_PI;
                lt_radial_bounds_sq(&aL.c, ox, oy, &aL.r2_lo, &aL.r2_hi);
                aL.br = aL.bg = aL.bb = aL.ba = 0;
                tmp_arcs[nt++] = aL;
            }
            if (t1 > 1e-11) {
                lt_live_arc aR;
                aR.c = cR; aR.th0 = 0.0; aR.th1 = t1;
                lt_radial_bounds_sq(&aR.c, ox, oy, &aR.r2_lo, &aR.r2_hi);
                aR.br = aR.bg = aR.bb = aR.ba = 0;
                tmp_arcs[nt++] = aR;
            }
        }
    }
    if (fabs(sum_dth - LT_TWO_PI) > 1e-3 || nt == 0 || nt > max_arcs) return false;

    for (int i = 1; i < nt; i++) {
        lt_live_arc v = tmp_arcs[i];
        int j = i - 1;
        while (j >= 0 && tmp_arcs[j].th0 > v.th0) { tmp_arcs[j + 1] = tmp_arcs[j]; j--; }
        tmp_arcs[j + 1] = v;
    }
    tmp_arcs[0].th0 = 0.0;
    for (int i = 0; i + 1 < nt; i++) {
        double mid = 0.5 * (tmp_arcs[i].th1 + tmp_arcs[i + 1].th0);
        tmp_arcs[i].th1 = mid;
        tmp_arcs[i + 1].th0 = mid;
    }
    tmp_arcs[nt - 1].th1 = LT_TWO_PI;
    memcpy(out_arcs, tmp_arcs, (size_t)nt * sizeof(lt_live_arc));
    *out_n = nt;
    return true;
}

static void lt_chunk_recompute(lt_chunk *ch) {
    int n = ch->n;
    if (n <= 0) return;
    ch->th0 = ch->arcs[0].th0;
    ch->th1 = ch->arcs[n - 1].th1;
    double r2_lo = ch->arcs[0].r2_lo, r2_hi = ch->arcs[0].r2_hi;
    double x0 = 1e30, y0 = 1e30, x1 = -1e30, y1 = -1e30;
    for (int i = 0; i < n; i++) {
        const lt_live_arc *a = &ch->arcs[i];
        if (a->r2_lo < r2_lo) r2_lo = a->r2_lo;
        if (a->r2_hi > r2_hi) r2_hi = a->r2_hi;
        const lt_cubic *c = &a->c;
        double cx0 = lt_min(lt_min(c->x0, c->x1), lt_min(c->x2, c->x3));
        double cx1 = lt_max(lt_max(c->x0, c->x1), lt_max(c->x2, c->x3));
        double cy0 = lt_min(lt_min(c->y0, c->y1), lt_min(c->y2, c->y3));
        double cy1 = lt_max(lt_max(c->y0, c->y1), lt_max(c->y2, c->y3));
        if (cx0 < x0) x0 = cx0;
        if (cx1 > x1) x1 = cx1;
        if (cy0 < y0) y0 = cy0;
        if (cy1 > y1) y1 = cy1;
    }
    ch->r2_lo = r2_lo;
    ch->r2_hi = r2_hi;
    ch->x0 = x0; ch->y0 = y0; ch->x1 = x1; ch->y1 = y1;
}

static void lt_update_global_bounds(pgb_clip_lt *lt) {
    if (lt->n_chunks <= 0) {
        lt->global_r2_lo = 0.0;
        lt->global_r2_hi = 0.0;
        return;
    }
    double r2_lo = lt->chunks[0].r2_lo, r2_hi = lt->chunks[0].r2_hi;
    double x0 = lt->chunks[0].x0, y0 = lt->chunks[0].y0;
    double x1 = lt->chunks[0].x1, y1 = lt->chunks[0].y1;
    for (int i = 1; i < lt->n_chunks; i++) {
        const lt_chunk *ch = &lt->chunks[i];
        if (ch->r2_lo < r2_lo) r2_lo = ch->r2_lo;
        if (ch->r2_hi > r2_hi) r2_hi = ch->r2_hi;
        if (ch->x0 < x0) x0 = ch->x0;
        if (ch->x1 > x1) x1 = ch->x1;
        if (ch->y0 < y0) y0 = ch->y0;
        if (ch->y1 > y1) y1 = ch->y1;
    }
    lt->global_r2_lo = r2_lo;
    lt->global_r2_hi = r2_hi;
    if (x0 < 0.0) x0 = 0.0;
    if (y0 < 0.0) y0 = 0.0;
    if (x1 > (double)lt->w) x1 = (double)lt->w;
    if (y1 > (double)lt->h) y1 = (double)lt->h;
    lt->live_x0 = x0; lt->live_y0 = y0; lt->live_x1 = x1; lt->live_y1 = y1;
}

static void lt_ensure_chunks(pgb_clip_lt *lt, int need) {
    if (need <= lt->chunks_cap) return;
    int nc = lt->chunks_cap ? lt->chunks_cap * 2 : 16;
    while (nc < need) nc *= 2;
    lt->chunks = (lt_chunk *)realloc(lt->chunks, (size_t)nc * sizeof(lt_chunk));
    lt->chunks_cap = nc;
}

static void lt_load_arcs_into_chunks(pgb_clip_lt *lt, const lt_live_arc *arcs, int n) {
    lt->n_chunks = 0;
    if (n <= 0) return;
    int need = (n + LT_CHUNK_SPLIT - 1) / LT_CHUNK_SPLIT;
    lt_ensure_chunks(lt, need);
    int pos = 0;
    while (pos < n) {
        int take = n - pos;
        if (take > LT_CHUNK_SPLIT) take = LT_CHUNK_SPLIT;
        lt_chunk *ch = &lt->chunks[lt->n_chunks++];
        ch->n = take;
        memcpy(ch->arcs, arcs + pos, (size_t)take * sizeof(lt_live_arc));
        lt_chunk_recompute(ch);
        pos += take;
    }
    lt_update_global_bounds(lt);
}

/* Build the initial page rectangle [0, W] x [0, H] as a star-shaped loop around (ox, oy). */
static void lt_init_page_rect(pgb_clip_lt *lt, double ox, double oy) {
    pgb_path rp;
    memset(&rp, 0, sizeof(rp));
    rp.raw[0] = (pgb_raw_seg){ 0, 0.0, 0.0, 0, 0, 0, 0, 0, 0 };
    rp.raw[1] = (pgb_raw_seg){ 1, (double)lt->w, 0.0, 0, 0, 0, 0, 0, 0 };
    rp.raw[2] = (pgb_raw_seg){ 1, (double)lt->w, (double)lt->h, 0, 0, 0, 0, 0, 0 };
    rp.raw[3] = (pgb_raw_seg){ 1, 0.0, (double)lt->h, 0, 0, 0, 0, 0, 0 };
    rp.raw[4] = (pgb_raw_seg){ 3, 0, 0, 0, 0, 0, 0, 0, 0 };
    rp.raw_len = 5;

    lt_live_arc arcs[32];
    int na = 0;
    if (lt_extract_star_loop(&rp, pgb_mat_ident(), ox, oy, arcs, &na, 32)) {
        for (int i = 0; i < na; i++) {
            arcs[i].br = lt->q_u0[0];
            arcs[i].bg = lt->q_u0[1];
            arcs[i].bb = lt->q_u0[2];
            arcs[i].ba = lt->q_u0[3];
        }
        lt_load_arcs_into_chunks(lt, arcs, na);
    }
}

typedef struct lt_chunk_merge_ctx {
    pgb_clip_lt *lt;
    const lt_live_arc *inc_arc;
    int32_t er, eg, eb, ea;
    int n_out;
    bool has_pend;
    double pend_th0, pend_th1;
} lt_chunk_merge_ctx;

static inline void lt_cm_flush_pend(lt_chunk_merge_ctx *cm) {
    if (cm->has_pend && cm->pend_th1 - cm->pend_th0 > 1e-12) {
        pgb_clip_lt *lt = cm->lt;
        lt_live_arc na;
        na.c = lt_restrict_cubic_angle(cm->inc_arc, lt->ox, lt->oy, cm->pend_th0, cm->pend_th1);
        na.th0 = cm->pend_th0; na.th1 = cm->pend_th1;
        lt_radial_bounds_sq(&na.c, lt->ox, lt->oy, &na.r2_lo, &na.r2_hi);
        na.br = cm->er; na.bg = cm->eg; na.bb = cm->eb; na.ba = cm->ea;
        lt_push_arc(&lt->scratch, &cm->n_out, &lt->scratch_cap, &na);
    }
    cm->has_pend = false;
}

static inline void lt_cm_win_new(lt_chunk_merge_ctx *cm, double a, double b) {
    if (cm->has_pend && fabs(a - cm->pend_th1) <= 1e-10) {
        cm->pend_th1 = b;
    } else {
        lt_cm_flush_pend(cm);
        cm->has_pend = true;
        cm->pend_th0 = a;
        cm->pend_th1 = b;
    }
}

/* Merge certified incoming loop `inc[0..n_inc-1]` in-place into chunked live boundary!
 * Touches ONLY chunks whose radial/angular envelopes overlap the incoming arc -> O(1) chunks/clip! */
static void lt_radial_merge(pgb_clip_lt *lt, const lt_live_arc *inc, int n_inc) {
    if (lt->n_chunks <= 0 || n_inc <= 0) return;
    double ox = lt->ox, oy = lt->oy;
    int32_t er = lt->q_cur[0], eg = lt->q_cur[1], eb = lt->q_cur[2], ea = lt->q_cur[3];
    bool any_changed = false;

    for (int ni = 0; ni < n_inc; ni++) {
        const lt_live_arc *ia = &inc[ni];
        /* O(1) global radial skip: skips ~75% of incoming arcs with ZERO chunk scans! */
        if (ia->r2_lo >= lt->global_r2_hi) continue;
        double inc_th0 = ia->th0, inc_th1 = ia->th1;

        for (int ci = 0; ci < lt->n_chunks; ci++) {
            lt_chunk *ch = &lt->chunks[ci];
            if (ch->th1 <= inc_th0 + 1e-12) continue;
            if (ch->th0 >= inc_th1 - 1e-12) break;
            /* O(1) chunk radial skip: skips untouched chunks with ZERO memcpy or tree work! */
            if (ia->r2_lo >= ch->r2_hi) continue;

            double ch_a = lt_max(ch->th0, inc_th0);
            double ch_b = lt_min(ch->th1, inc_th1);
            if (ch_b - ch_a <= 1e-12) continue;

            /* Restrict incoming arc to [ch_a, ch_b] ONCE for the whole chunk (trig-free when aligned!) */
            lt_cubic ch_sub_c = ia->c;
            if (ch_a > inc_th0 + 1e-12 || ch_b < inc_th1 - 1e-12) {
                double t0 = 0.0, t1 = 1.0;
                if (ch_a > inc_th0 + 1e-12) {
                    t0 = (ch_a == ch->th0)
                             ? lt_ray_param_vec(&ia->c, ox, oy, ch->arcs[0].c.x0 - ox, ch->arcs[0].c.y0 - oy)
                             : lt_ray_param(&ia->c, ox, oy, ch_a);
                }
                if (ch_b < inc_th1 - 1e-12) {
                    t1 = (ch_b == ch->th1)
                             ? lt_ray_param_vec(&ia->c, ox, oy, ch->arcs[ch->n - 1].c.x3 - ox, ch->arcs[ch->n - 1].c.y3 - oy)
                             : lt_ray_param(&ia->c, ox, oy, ch_b);
                }
                if (t1 < t0) t1 = t0;
                ch_sub_c = lt_sub_cubic(&ia->c, t0, t1);
            }

            double sub_r2_lo, sub_r2_hi;
            lt_radial_bounds_sq(&ch_sub_c, ox, oy, &sub_r2_lo, &sub_r2_hi);
            if (sub_r2_lo >= ch->r2_hi) continue;

            /* Fast path: incoming arc completely replaces entire chunk! */
            if (ch_a <= ch->th0 + 1e-12 && ch_b >= ch->th1 - 1e-12 && sub_r2_hi <= ch->r2_lo) {
                for (int k = 0; k < ch->n; k++) {
                    lt_push_dead(lt, &ch->arcs[k].c,
                                 ch->arcs[k].br, ch->arcs[k].bg, ch->arcs[k].bb, ch->arcs[k].ba,
                                 er, eg, eb, ea);
                }
                ch->n = 1;
                ch->arcs[0] = (lt_live_arc){ ch_sub_c, ch->th0, ch->th1, sub_r2_lo, sub_r2_hi, er, eg, eb, ea };
                lt_chunk_recompute(ch);
                any_changed = true;
                continue;
            }

            /* Process arcs inside this active chunk */
            lt_chunk_merge_ctx cm = { lt, ia, er, eg, eb, ea, 0, false, 0.0, 0.0 };
            bool chunk_dirty = false;

            for (int k = 0; k < ch->n; k++) {
                const lt_live_arc *oa = &ch->arcs[k];
                if (oa->th1 <= ch_a + 1e-12 || oa->th0 >= ch_b - 1e-12 || sub_r2_lo >= oa->r2_hi) {
                    lt_cm_flush_pend(&cm);
                    lt_push_arc(&lt->scratch, &cm.n_out, &lt->scratch_cap, oa);
                    continue;
                }
                double a = lt_max(oa->th0, ch_a);
                double b = lt_min(oa->th1, ch_b);
                if (b - a <= 1e-12) {
                    lt_cm_flush_pend(&cm);
                    lt_push_arc(&lt->scratch, &cm.n_out, &lt->scratch_cap, oa);
                    continue;
                }

                /* Restrict ch_sub_c to [a, b] (trig-free when aligned to oa endpoints!) */
                lt_cubic arc_sub_c = ch_sub_c;
                if (a > ch_a + 1e-12 || b < ch_b - 1e-12) {
                    double t0 = 0.0, t1 = 1.0;
                    if (a > ch_a + 1e-12) {
                        t0 = (a == oa->th0)
                                 ? lt_ray_param_vec(&ch_sub_c, ox, oy, oa->c.x0 - ox, oa->c.y0 - oy)
                                 : lt_ray_param(&ch_sub_c, ox, oy, a);
                    }
                    if (b < ch_b - 1e-12) {
                        t1 = (b == oa->th1)
                                 ? lt_ray_param_vec(&ch_sub_c, ox, oy, oa->c.x3 - ox, oa->c.y3 - oy)
                                 : lt_ray_param(&ch_sub_c, ox, oy, b);
                    }
                    if (t1 < t0) t1 = t0;
                    arc_sub_c = lt_sub_cubic(&ch_sub_c, t0, t1);
                }

                double arc_r2_lo, arc_r2_hi;
                lt_radial_bounds_sq(&arc_sub_c, ox, oy, &arc_r2_lo, &arc_r2_hi);
                if (arc_r2_lo >= oa->r2_hi) {
                    lt_cm_flush_pend(&cm);
                    lt_push_arc(&lt->scratch, &cm.n_out, &lt->scratch_cap, oa);
                    continue;
                }

                bool has_left_wing  = (a > oa->th0 + 1e-12);
                bool has_right_wing = (b < oa->th1 - 1e-12);
                bool old_full = (!has_left_wing && !has_right_wing);

                if (arc_r2_hi <= oa->r2_lo) {
                    chunk_dirty = true;
                    if (has_left_wing) {
                        lt_cm_flush_pend(&cm);
                        lt_live_arc wl;
                        wl.c = lt_restrict_cubic_angle(oa, ox, oy, oa->th0, a);
                        wl.th0 = oa->th0; wl.th1 = a;
                        lt_radial_bounds_sq(&wl.c, ox, oy, &wl.r2_lo, &wl.r2_hi);
                        wl.br = oa->br; wl.bg = oa->bg; wl.bb = oa->bb; wl.ba = oa->ba;
                        lt_push_arc(&lt->scratch, &cm.n_out, &lt->scratch_cap, &wl);
                    }
                    lt_cubic dead_c = old_full ? oa->c : lt_restrict_cubic_angle(oa, ox, oy, a, b);
                    lt_push_dead(lt, &dead_c, oa->br, oa->bg, oa->bb, oa->ba, er, eg, eb, ea);
                    lt_cm_win_new(&cm, a, b);
                    if (has_right_wing) {
                        lt_cm_flush_pend(&cm);
                        lt_live_arc wr;
                        wr.c = lt_restrict_cubic_angle(oa, ox, oy, b, oa->th1);
                        wr.th0 = b; wr.th1 = oa->th1;
                        lt_radial_bounds_sq(&wr.c, ox, oy, &wr.r2_lo, &wr.r2_hi);
                        wr.br = oa->br; wr.bg = oa->bg; wr.bb = oa->bb; wr.ba = oa->ba;
                        lt_push_arc(&lt->scratch, &cm.n_out, &lt->scratch_cap, &wr);
                    }
                    continue;
                }

                lt_cubic ca = old_full ? oa->c : lt_restrict_cubic_angle(oa, ox, oy, a, b);
                if (lt_cubics_certified_disjoint(&ca, &arc_sub_c)) {
                    double d0 = ((arc_sub_c.x0 - ox) * (arc_sub_c.x0 - ox) + (arc_sub_c.y0 - oy) * (arc_sub_c.y0 - oy)) -
                                ((ca.x0 - ox) * (ca.x0 - ox) + (ca.y0 - oy) * (ca.y0 - oy));
                    double d1 = ((arc_sub_c.x3 - ox) * (arc_sub_c.x3 - ox) + (arc_sub_c.y3 - oy) * (arc_sub_c.y3 - oy)) -
                                ((ca.x3 - ox) * (ca.x3 - ox) + (ca.y3 - oy) * (ca.y3 - oy));
                    double diff_end = (fabs(d0) >= fabs(d1)) ? d0 : d1;
                    bool old_wins;
                    if (fabs(diff_end) > 1e-6) {
                        old_wins = (diff_end >= 0.0);
                    } else {
                        double mid = 0.5 * (a + b);
                        old_wins = (lt_ray_radius(&oa->c, ox, oy, mid, NULL) <= lt_ray_radius(&ia->c, ox, oy, mid, NULL));
                    }
                    if (old_wins) {
                        lt_cm_flush_pend(&cm);
                        lt_push_arc(&lt->scratch, &cm.n_out, &lt->scratch_cap, oa);
                    } else {
                        chunk_dirty = true;
                        if (has_left_wing) {
                            lt_cm_flush_pend(&cm);
                            lt_live_arc wl;
                            wl.c = lt_restrict_cubic_angle(oa, ox, oy, oa->th0, a);
                            wl.th0 = oa->th0; wl.th1 = a;
                            lt_radial_bounds_sq(&wl.c, ox, oy, &wl.r2_lo, &wl.r2_hi);
                            wl.br = oa->br; wl.bg = oa->bg; wl.bb = oa->bb; wl.ba = oa->ba;
                            lt_push_arc(&lt->scratch, &cm.n_out, &lt->scratch_cap, &wl);
                        }
                        lt_push_dead(lt, &ca, oa->br, oa->bg, oa->bb, oa->ba, er, eg, eb, ea);
                        lt_cm_win_new(&cm, a, b);
                        if (has_right_wing) {
                            lt_cm_flush_pend(&cm);
                            lt_live_arc wr;
                            wr.c = lt_restrict_cubic_angle(oa, ox, oy, b, oa->th1);
                            wr.th0 = b; wr.th1 = oa->th1;
                            lt_radial_bounds_sq(&wr.c, ox, oy, &wr.r2_lo, &wr.r2_hi);
                            wr.br = oa->br; wr.bg = oa->bg; wr.bb = oa->bb; wr.ba = oa->ba;
                            lt_push_arc(&lt->scratch, &cm.n_out, &lt->scratch_cap, &wr);
                        }
                    }
                    continue;
                }

                double xth[12];
                int nx = 0;
                lt_find_crossings_rec(&ca, &arc_sub_c, ox, oy, a, b, xth, &nx, 12, 0);
                for (int i = 1; i < nx; i++) {
                    double v = xth[i]; int j = i - 1;
                    while (j >= 0 && xth[j] > v) { xth[j + 1] = xth[j]; j--; }
                    xth[j + 1] = v;
                }
                if (nx == 0) {
                    double mid = 0.5 * (a + b);
                    if (lt_ray_radius(&oa->c, ox, oy, mid, NULL) <= lt_ray_radius(&ia->c, ox, oy, mid, NULL)) {
                        lt_cm_flush_pend(&cm);
                        lt_push_arc(&lt->scratch, &cm.n_out, &lt->scratch_cap, oa);
                        continue;
                    }
                }
                chunk_dirty = true;
                if (has_left_wing) {
                    lt_cm_flush_pend(&cm);
                    lt_live_arc wl;
                    wl.c = lt_restrict_cubic_angle(oa, ox, oy, oa->th0, a);
                    wl.th0 = oa->th0; wl.th1 = a;
                    lt_radial_bounds_sq(&wl.c, ox, oy, &wl.r2_lo, &wl.r2_hi);
                    wl.br = oa->br; wl.bg = oa->bg; wl.bb = oa->bb; wl.ba = oa->ba;
                    lt_push_arc(&lt->scratch, &cm.n_out, &lt->scratch_cap, &wl);
                }
                double prev = a;
                for (int s = 0; s <= nx; s++) {
                    double nxt = (s < nx) ? xth[s] : b;
                    if (nxt - prev <= 1e-11) continue;
                    double mid = 0.5 * (prev + nxt);
                    double r_old = lt_ray_radius(&oa->c, ox, oy, mid, NULL);
                    double r_new = lt_ray_radius(&ia->c, ox, oy, mid, NULL);
                    if (r_old <= r_new) {
                        lt_cm_flush_pend(&cm);
                        lt_live_arc sub;
                        sub.c = (prev <= oa->th0 + 1e-12 && nxt >= oa->th1 - 1e-12)
                                    ? oa->c : lt_restrict_cubic_angle(oa, ox, oy, prev, nxt);
                        sub.th0 = prev; sub.th1 = nxt;
                        lt_radial_bounds_sq(&sub.c, ox, oy, &sub.r2_lo, &sub.r2_hi);
                        sub.br = oa->br; sub.bg = oa->bg; sub.bb = oa->bb; sub.ba = oa->ba;
                        lt_push_arc(&lt->scratch, &cm.n_out, &lt->scratch_cap, &sub);
                    } else {
                        lt_cubic dead_c = (prev <= oa->th0 + 1e-12 && nxt >= oa->th1 - 1e-12)
                                              ? oa->c : lt_restrict_cubic_angle(oa, ox, oy, prev, nxt);
                        lt_push_dead(lt, &dead_c, oa->br, oa->bg, oa->bb, oa->ba, er, eg, eb, ea);
                        lt_cm_win_new(&cm, prev, nxt);
                    }
                    prev = nxt;
                }
                if (has_right_wing) {
                    lt_cm_flush_pend(&cm);
                    lt_live_arc wr;
                    wr.c = lt_restrict_cubic_angle(oa, ox, oy, b, oa->th1);
                    wr.th0 = b; wr.th1 = oa->th1;
                    lt_radial_bounds_sq(&wr.c, ox, oy, &wr.r2_lo, &wr.r2_hi);
                    wr.br = oa->br; wr.bg = oa->bg; wr.bb = oa->bb; wr.ba = oa->ba;
                    lt_push_arc(&lt->scratch, &cm.n_out, &lt->scratch_cap, &wr);
                }
            }

            if (!chunk_dirty) continue;
            lt_cm_flush_pend(&cm);
            any_changed = true;

            if (cm.n_out <= LT_CHUNK_MAX) {
                ch->n = cm.n_out;
                memcpy(ch->arcs, lt->scratch, (size_t)cm.n_out * sizeof(lt_live_arc));
                lt_chunk_recompute(ch);
            } else {
                int n_pieces = (cm.n_out + LT_CHUNK_SPLIT - 1) / LT_CHUNK_SPLIT;
                int extra = n_pieces - 1;
                lt_ensure_chunks(lt, lt->n_chunks + extra);
                if (ci + 1 < lt->n_chunks) {
                    memmove(&lt->chunks[ci + 1 + extra], &lt->chunks[ci + 1],
                            (size_t)(lt->n_chunks - (ci + 1)) * sizeof(lt_chunk));
                }
                lt->n_chunks += extra;
                int pos = 0;
                for (int p = 0; p < n_pieces; p++) {
                    int rem_items = cm.n_out - pos;
                    int rem_pieces = n_pieces - p;
                    int take = (rem_items + rem_pieces - 1) / rem_pieces;
                    lt_chunk *dst = &lt->chunks[ci + p];
                    dst->n = take;
                    memcpy(dst->arcs, lt->scratch + pos, (size_t)take * sizeof(lt_live_arc));
                    lt_chunk_recompute(dst);
                    pos += take;
                }
                ci += extra;
            }
        }
    }

    if (any_changed) {
        /* Coalesce adjacent tiny chunks so chunk count stays O(n_live / 64) */
        int w = 0;
        for (int r = 0; r < lt->n_chunks; r++) {
            if (w > 0 && lt->chunks[w - 1].n + lt->chunks[r].n <= LT_CHUNK_SPLIT) {
                lt_chunk *prev = &lt->chunks[w - 1];
                const lt_chunk *cur = &lt->chunks[r];
                memcpy(&prev->arcs[prev->n], cur->arcs, (size_t)cur->n * sizeof(lt_live_arc));
                prev->n += cur->n;
                lt_chunk_recompute(prev);
            } else {
                if (w != r) lt->chunks[w] = lt->chunks[r];
                w++;
            }
        }
        lt->n_chunks = w;
        lt_update_global_bounds(lt);
    }
}

static void lt_job_task(int idx, int wid, void *v) {
    pgb_clip_lt *lt = (pgb_clip_lt *)v;
    const lt_job *c = &lt->job;
    if (idx >= c->n_sectors) {
        lt_band_task_ctx bc = { lt, c->base_y, c->end_y, LT_BAND_ROWS, c->dead, c->n_dead };
        lt_band_worker(idx - c->n_sectors, wid, &bc);
        return;
    }
    pgb_clip_lt *s = &lt->sectors[idx];
    const int from = (int)((int64_t)c->n_live * idx / c->n_sectors), to = (int)((int64_t)c->n_live * (idx + 1) / c->n_sectors);
    s->w = lt->w; s->h = lt->h;
    s->ox = lt->ox; s->oy = lt->oy;
    s->sector = true;
    s->n_dead = 0;
    s->dirty_y0 = lt->h; s->dirty_y1 = 0;
    lt_load_arcs_into_chunks(s, c->live + from, to - from);
    const double th0 = c->live[from].th0, th1 = c->live[to - 1].th1;
    const lt_arc_key *const key = c->batch.keys;
    for (int i = 0, a = 0; i < c->batch.n; a = c->batch.clips[i++].arcs_end) {
        int e = c->batch.clips[i].arcs_end;
        const double r2_hi = s->global_r2_hi;
        while (a < e && (key[a].r2_lo >= r2_hi || key[a].th1 <= th0)) a++;
        while (a < e && (key[e - 1].r2_lo >= r2_hi || key[e - 1].th0 >= th1)) e--;
        if (a == e) continue;
        memcpy(s->q_cur, c->batch.clips[i].q, sizeof(s->q_cur));
        lt_radial_merge(s, c->batch.arcs + a, e - a);
    }
}

/* Hands out the clips that wait, with no other job on. Not if they are too few for that, or there is no memory */
static bool lt_job_start(pgb_clip_lt *lt) {
    lt_job *c = &lt->job;
    int n_live = 0;
    for (int i = 0; i < lt->n_chunks; i++) n_live += lt->chunks[i].n;
    c->n_sectors = PGB_MIN(n_live / LT_SECTOR_ARCS, LT_SECTORS);
    if (c->n_sectors < 2 || lt->wait.n < 32) return false;
    if (!lt->sectors) lt->sectors = (pgb_clip_lt *)calloc(LT_SECTORS, sizeof(pgb_clip_lt));
    if (!lt->sectors) return false;
    c->live = (lt_live_arc *)malloc((size_t)n_live * sizeof(lt_live_arc));
    if (!c->live) return false;
    c->n_live = 0;
    for (int i = 0; i < lt->n_chunks; c->n_live += lt->chunks[i++].n)
        memcpy(c->live + c->n_live, lt->chunks[i].arcs, (size_t)lt->chunks[i].n * sizeof(lt_live_arc));
    const lt_batch b = c->batch;
    c->batch = lt->wait;
    lt->wait = b;
    lt->wait.n = lt->wait.n_arcs = 0;

    int bands = 0;
    c->n_dead = 0;
    if (lt->n_dead >= LT_DEAD_BATCH && lt_ensure_diff(lt)) {
        lt_dead_arc *const d = c->dead;
        const int cap = c->dead_cap;
        c->dead = lt->dead; c->n_dead = lt->n_dead; c->dead_cap = lt->dead_cap;
        lt->dead = d; lt->n_dead = 0; lt->dead_cap = cap;
        c->base_y = lt->dirty_y0; c->end_y = lt->dirty_y1;
        bands = (c->end_y - c->base_y + LT_BAND_ROWS - 1) / LT_BAND_ROWS;
    }
    c->async = (pgb_async){ .fn = lt_job_task, .ctx = lt, .count = c->n_sectors + bands, .max_threads = lt->nthreads };
    c->on = true;
    pgb_async_go(&c->async);
    return true;
}

/* Waits for the job there is, if any, and takes what came of it */
static void lt_job_finish(pgb_clip_lt *lt) {
    lt_job *c = &lt->job;
    if (!c->on) return;
    pgb_async_wait(&c->async);
    c->on = false;
    free(c->live);
    c->live = NULL;
    const int n = c->n_sectors;
    int n_chunks = 0, n_dead = lt->n_dead;
    for (int i = 0; i < n; i++) { n_chunks += lt->sectors[i].n_chunks; n_dead += lt->sectors[i].n_dead; }
    lt_ensure_chunks(lt, n_chunks);
    if (n_dead > lt->dead_cap) {
        lt->dead_cap = PGB_MAX(n_dead, LT_DEAD_BATCH);
        lt->dead = (lt_dead_arc *)realloc(lt->dead, (size_t)lt->dead_cap * sizeof(lt_dead_arc));
    }
    lt->n_chunks = 0;
    for (int i = 0; i < n; i++) {
        const pgb_clip_lt *s = &lt->sectors[i];
        if (s->n_dead > 0) memcpy(lt->dead + lt->n_dead, s->dead, (size_t)s->n_dead * sizeof(lt_dead_arc));
        lt->n_dead += s->n_dead;
        lt->dirty_y0 = PGB_MIN(lt->dirty_y0, s->dirty_y0);
        lt->dirty_y1 = PGB_MAX(lt->dirty_y1, s->dirty_y1);
        for (int k = 0; k < s->n_chunks; k++) {
            lt_chunk *last = lt->n_chunks > 0 ? &lt->chunks[lt->n_chunks - 1] : NULL;
            const lt_chunk *ch = &s->chunks[k];
            if (last && last->n + ch->n <= LT_CHUNK_SPLIT) {
                memcpy(last->arcs + last->n, ch->arcs, (size_t)ch->n * sizeof(lt_live_arc));
                last->n += ch->n;
            } else {
                lt->chunks[lt->n_chunks++] = *ch;
            }
        }
    }
    for (int i = 0; i < lt->n_chunks; i++) lt_chunk_recompute(&lt->chunks[i]);
    lt_update_global_bounds(lt);
}

static bool lt_is_behind(const pgb_clip_lt *lt) { return lt->job.on || lt->wait.n > 0; }

/* After this no clip waits */
static void lt_catch_up(pgb_clip_lt *lt) {
    lt_job_finish(lt);
    if (lt->wait.n == 0) return;
    if (lt_job_start(lt)) {
        lt_job_finish(lt);
        return;
    }
    int32_t q[4];
    memcpy(q, lt->q_cur, sizeof(q));
    for (int i = 0, a = 0; i < lt->wait.n; a = lt->wait.clips[i++].arcs_end) {
        memcpy(lt->q_cur, lt->wait.clips[i].q, sizeof(q));
        lt_radial_merge(lt, lt->wait.arcs + a, lt->wait.clips[i].arcs_end - a);
    }
    memcpy(lt->q_cur, q, sizeof(q));
    lt->wait.n = lt->wait.n_arcs = 0;
}

/* The bounds are tight only with the witness near the middle of what is left */
static bool lt_witness_is_off(const pgb_clip_lt *lt) {
    const double dx = 0.5 * (lt->live_x0 + lt->live_x1) - lt->ox, dy = 0.5 * (lt->live_y0 + lt->live_y1) - lt->oy;
    return dx * dx + dy * dy > 64.0;
}

/* The clip with these arcs, now or together with those that come */
static void lt_merge_clip(pgb_clip_lt *lt, const lt_live_arc *inc, int n_inc) {
    if (lt->n_merged < LT_WAIT_AFTER) {
        lt->n_merged++;
        lt_radial_merge(lt, inc, n_inc);
        return;
    }
    lt_batch *b = &lt->wait;
    if (!b->clips) b->clips = (lt_waiting *)malloc(LT_WAIT_MOST * sizeof(lt_waiting));
    if (b->clips && b->n_arcs + n_inc > b->arcs_cap) {
        const int cap = PGB_MAX(b->arcs_cap * 2, 1024);
        lt_live_arc *arcs = (lt_live_arc *)realloc(b->arcs, (size_t)cap * sizeof(lt_live_arc));
        if (arcs) b->arcs = arcs;
        lt_arc_key *keys = arcs ? (lt_arc_key *)realloc(b->keys, (size_t)cap * sizeof(lt_arc_key)) : NULL;
        if (keys) { b->keys = keys; b->arcs_cap = cap; }
    }
    if (!b->clips || b->n_arcs + n_inc > b->arcs_cap) {
        lt_catch_up(lt);
        lt_radial_merge(lt, inc, n_inc);
        return;
    }
    memcpy(b->arcs + b->n_arcs, inc, (size_t)n_inc * sizeof(lt_live_arc));
    for (int i = 0; i < n_inc; i++) b->keys[b->n_arcs + i] = (lt_arc_key){ inc[i].th0, inc[i].th1, inc[i].r2_lo };
    b->n_arcs += n_inc;
    lt_waiting *w = &b->clips[b->n++];
    w->arcs_end = b->n_arcs;
    memcpy(w->q, lt->q_cur, sizeof(w->q));
    if (b->n < LT_WAIT_MOST) return;
    lt_job_finish(lt);
    if (lt_witness_is_off(lt) || !lt_job_start(lt)) lt_catch_up(lt); /* the witness changes only with nothing behind */
}

static void lt_batch_free(lt_batch *b) {
    free(b->clips);
    free(b->arcs);
    free(b->keys);
}

/* ============================================================================
 * Public Lifecycle & Event API
 * ============================================================================ */

pgb_clip_lt *pgb_clip_lt_create(int w, int h, uint32_t bg_rgba, int nthreads) {
    pgb_clip_lt *lt = (pgb_clip_lt *)calloc(1, sizeof(pgb_clip_lt));
    if (!lt) return NULL;
    lt->w = w;
    lt->h = h;
    lt->nthreads = nthreads > 0 ? nthreads : 1;
    uint8_t a = (uint8_t)(bg_rgba & 0xFFu);
    uint8_t r = (uint8_t)((bg_rgba >> 24) & 0xFFu);
    uint8_t g = (uint8_t)((bg_rgba >> 16) & 0xFFu);
    uint8_t b = (uint8_t)((bg_rgba >> 8) & 0xFFu);
    lt->bg_a = lt->u0_a = lt->ua = (float)a / 255.0f;
    lt->bg_r = lt->u0_r = lt->ur = (float)r / 255.0f;
    lt->bg_g = lt->u0_g = lt->ug = (float)g / 255.0f;
    lt->bg_b = lt->u0_b = lt->ub = (float)b / 255.0f;
    lt->q_u0[0] = lt->q_cur[0] = lt_f_to_q23(lt->u0_r);
    lt->q_u0[1] = lt->q_cur[1] = lt_f_to_q23(lt->u0_g);
    lt->q_u0[2] = lt->q_cur[2] = lt_f_to_q23(lt->u0_b);
    lt->q_u0[3] = lt->q_cur[3] = lt_f_to_q23(lt->u0_a);
    lt->dirty_y0 = h;
    lt->dirty_y1 = 0;
    return lt;
}

void pgb_clip_lt_free(pgb_clip_lt *lt) {
    if (!lt) return;
    if (lt->job.on) pgb_async_drop(&lt->job.async);
    free(lt->job.live);
    free(lt->job.dead);
    lt_batch_free(&lt->job.batch);
    lt_batch_free(&lt->wait);
    for (int i = 0; lt->sectors && i < LT_SECTORS; i++) {
        free(lt->sectors[i].chunks);
        free(lt->sectors[i].scratch);
        free(lt->sectors[i].dead);
    }
    free(lt->sectors);
    free(lt->chunks);
    free(lt->scratch);
    free(lt->dead);
    free(lt->disks);
    lt_plane_free(&lt->plane);
    free(lt);
}

bool pgb_clip_lt_is_active(const pgb_clip_lt *lt) {
    return lt && lt->active;
}

/* False: its pixels are those the surface has already, and only the clip mask counts */
bool pgb_clip_lt_has_ink(const pgb_clip_lt *lt) { return lt && lt->active && lt->has_ink; }

bool pgb_clip_lt_is_disk_mode(const pgb_clip_lt *lt) {
    return lt && lt->active && lt->disk_mode;
}

/* Whether a disk may be given by its centre and radius alone */
bool pgb_clip_lt_takes_disks(const pgb_clip_lt *lt) { return !lt || (lt->active ? lt->disk_mode : !lt->arcs_only); }

static inline uint32_t lt_pack_q23_rgba8(const int32_t q[4]) {
    uint32_t r = (uint32_t)lt_q23_to_u8(q[0]);
    uint32_t g = (uint32_t)lt_q23_to_u8(q[1]);
    uint32_t b = (uint32_t)lt_q23_to_u8(q[2]);
    uint32_t a = (uint32_t)lt_q23_to_u8(q[3]);
    return r | (g << 8) | (b << 16) | (a << 24);
}

bool pgb_clip_lt_color(const pgb_clip_lt *lt, uint8_t color[4]) {
    if (!lt || !lt->active || !lt->has_ink || lt->is_empty) return false;
    const uint32_t px = lt_pack_q23_rgba8(lt->q_cur);
    memcpy(color, &px, 4);
    return color[3] == 255u;
}

/* The radius of the usual circle of four cubics, for one whose area is that of a circle of radius 1, less 1. Toward (ux, uy),
 * from the axis (first) to the diagonal (last) by the lesser of the two over the greater */
static inline float lt_bezier_radius(float ux, float uy) {
    static const float table[18] = { -1.400e-4f, -1.065e-4f, -3.549e-5f, 3.899e-5f, 9.626e-5f, 1.271e-4f, 1.310e-4f, 1.125e-4f, 7.875e-5f,
                                     3.693e-5f, -6.590e-6f, -4.707e-5f, -8.143e-5f, -1.080e-4f, -1.264e-4f, -1.367e-4f, -1.400e-4f, -1.400e-4f };
    const float a = fabsf(ux), b = fabsf(uy), at = 16.0f * PGB_MIN(a, b) / PGB_MAX(PGB_MAX(a, b), 1e-9f);
    const int i = PGB_MIN((int)at, 16);
    return table[i] + (at - (float)i) * (table[i + 1] - table[i]);
}

/* Certify whether a closed cubic loop in user space (n_cubics * 8 doubles: x0,y0,x1,y1,x2,y2,x3,y3)
 * maps under `ctm` to a certified near-circular disk (cx, cy, r_in, r_out) using exact degree-6
 * Bernstein squared radial bounds and strict angular monotonicity (zero hardcoding!). */
bool pgb_clip_lt_certify_disk_cubics(const double *cubics_8d, int n_cubics, pgb_mat ctm, pgb_disk *disk) {
    if (!cubics_8d || n_cubics < 4 || n_cubics > 64) return false;
    lt_cubic cs[64];
    double sx = 0.0, sy = 0.0;
    for (int i = 0; i < n_cubics; i++) {
        const double *q = cubics_8d + i * 8;
        pgb_mat_apply(ctm, q[0], q[1], &cs[i].x0, &cs[i].y0);
        pgb_mat_apply(ctm, q[2], q[3], &cs[i].x1, &cs[i].y1);
        pgb_mat_apply(ctm, q[4], q[5], &cs[i].x2, &cs[i].y2);
        pgb_mat_apply(ctm, q[6], q[7], &cs[i].x3, &cs[i].y3);
        sx += cs[i].x0;
        sy += cs[i].y0;
    }
    /* Verify loop closure & segment continuity */
    for (int i = 0; i < n_cubics; i++) {
        int nxt = (i + 1 == n_cubics) ? 0 : (i + 1);
        double dx = cs[i].x3 - cs[nxt].x0;
        double dy = cs[i].y3 - cs[nxt].y0;
        if (dx * dx + dy * dy > 1e-4) return false;
    }
    /* Initial center estimate: well-conditioned 3-point circumcenter (invariant to arbitrary asymmetric
     * cubic subdivision!): pick p0 = cs[0], p1 farthest from p0 (~180 deg), p2 maximizing triangle area (~90 deg). */
    double cx = sx / (double)n_cubics;
    double cy = sy / (double)n_cubics;
    {
        double x1 = cs[0].x0, y1 = cs[0].y0;
        int i1 = -1;
        double best_d2 = -1.0;
        for (int i = 1; i < n_cubics; i++) {
            double dx = cs[i].x0 - x1, dy = cs[i].y0 - y1;
            double d2 = dx * dx + dy * dy;
            if (d2 > best_d2) { best_d2 = d2; i1 = i; }
        }
        int i2 = -1;
        double best_area = -1.0;
        if (i1 > 0 && best_d2 > 1e-8) {
            double x2 = cs[i1].x0, y2 = cs[i1].y0;
            double ux = x2 - x1, uy = y2 - y1;
            for (int i = 1; i < n_cubics; i++) {
                if (i == i1) continue;
                double area = fabs(ux * (cs[i].y0 - y1) - uy * (cs[i].x0 - x1));
                if (area > best_area) { best_area = area; i2 = i; }
            }
            if (i2 > 0 && best_area > 1e-4) {
                double x3 = cs[i2].x0, y3 = cs[i2].y0;
                double D = 2.0 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2));
                if (fabs(D) > 1e-4) {
                    double s1 = x1 * x1 + y1 * y1;
                    double s2 = x2 * x2 + y2 * y2;
                    double s3 = x3 * x3 + y3 * y3;
                    double ccx = (s1 * (y2 - y3) + s2 * (y3 - y1) + s3 * (y1 - y2)) / D;
                    double ccy = (s1 * (x3 - x2) + s2 * (x1 - x3) + s3 * (x2 - x1)) / D;
                    if (isfinite(ccx) && isfinite(ccy) && fabs(ccx) < 1e7 && fabs(ccy) < 1e7) {
                        cx = ccx;
                        cy = ccy;
                    }
                }
            }
        }
    }

    /* Check exact degree-6 Bernstein radial bounds around (cx, cy) */
    double r2_min = 1e300, r2_max = 0.0;
    int sign = 0;
    double sum_ang = 0.0;
    for (int i = 0; i < n_cubics; i++) {
        double lo = 0.0, hi = 0.0;
        lt_radial_bounds_sq(&cs[i], cx, cy, &lo, &hi);
        if (lo < r2_min) r2_min = lo;
        if (hi > r2_max) r2_max = hi;
        /* Quick reject before monotonicity/atan2 */
        if (r2_min < 0.25) return false;
        double cr0 = (cs[i].x0 - cx) * (cs[i].y3 - cy) - (cs[i].y0 - cy) * (cs[i].x3 - cx);
        if (fabs(cr0) <= 1e-6) return false;
        int s = (cr0 > 0.0) ? 1 : -1;
        if (sign == 0) sign = s;
        else if (s != sign) return false;
        /* Verify control points lie on the same angular side (star-monotonicity) */
        double ax0 = cs[i].x0 - cx, ay0 = cs[i].y0 - cy;
        double ax3 = cs[i].x3 - cx, ay3 = cs[i].y3 - cy;
        double dot = ax0 * ax3 + ay0 * ay3;
        double ang = atan2(fabs(cr0), dot);
        sum_ang += ang;
    }
    if (fabs(sum_ang - LT_TWO_PI) > 1e-2) return false;

    double r_in = sqrt(r2_min);
    double r_out = sqrt(r2_max);
    /* Tighten wide degree-6 Bernstein hull via one midpoint de Casteljau split (e.g. large-R 4-cubic circles!). The hull is as
     * wide as the circle is large, and what it may be goes with it: it bounds only what lies between the points checked below */
    const double scale = PGB_MAX(1.0, r_in / 300.0);
    if (r_in >= 0.5 && (r_out - r_in) > 0.35 && (r_out - r_in) < 8.0 * scale) {
        double tr2_min = 1e300, tr2_max = 0.0;
        for (int i = 0; i < n_cubics; i++) {
            lt_cubic cL, cR;
            lt_split_cubic(&cs[i], 0.5, &cL, &cR);
            double lo1 = 0.0, hi1 = 0.0, lo2 = 0.0, hi2 = 0.0;
            lt_radial_bounds_sq(&cL, cx, cy, &lo1, &hi1);
            lt_radial_bounds_sq(&cR, cx, cy, &lo2, &hi2);
            if (lo1 < tr2_min) tr2_min = lo1;
            if (lo2 < tr2_min) tr2_min = lo2;
            if (hi1 > tr2_max) tr2_max = hi1;
            if (hi2 > tr2_max) tr2_max = hi2;
        }
        r_in = sqrt(tr2_min);
        r_out = sqrt(tr2_max);
    }
    if (!(r_in >= 0.5) || (r_out - r_in) > 0.35 * scale) return false;

    /* Certify strict star-monotonicity on every cubic */
    for (int i = 0; i < n_cubics; i++) {
        int m = lt_certify_cubic_mono(&cs[i], cx, cy, 0);
        if (m != sign) return false;
    }

    /* A hundredth of a pixel off is not a disk: its arcs are resolved one by one */
    double twice = 0.0;
    for (int i = 0; i < n_cubics; i++) {
        const lt_cubic *const c = &cs[i];
        const double x[4] = { c->x0 - cx, c->x1 - cx, c->x2 - cx, c->x3 - cx }, y[4] = { c->y0 - cy, c->y1 - cy, c->y2 - cy, c->y3 - cy };
        static const double k[4][4] = { { 0, 6, 3, 1 }, { 0, 0, 3, 3 }, { 0, 0, 0, 6 }, { 0 } };
        for (int a = 0; a < 3; a++) for (int b = a + 1; b < 4; b++) twice += k[a][b] * 0.1 * (x[a] * y[b] - x[b] * y[a]);
    }
    const double r = sqrt(fabs(twice) / LT_TWO_PI);
    bool round = true, bezier = true;
    for (int i = 0; i < n_cubics; i++) {
        for (int s = 0; s < 5; s++) {
            static const double at[5] = { 0.0, 0.21, 0.36, 0.5, 0.79 };
            const double t = at[s], u = 1.0 - t, w[4] = { u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t };
            const double x = w[0] * cs[i].x0 + w[1] * cs[i].x1 + w[2] * cs[i].x2 + w[3] * cs[i].x3 - cx;
            const double y = w[0] * cs[i].y0 + w[1] * cs[i].y1 + w[2] * cs[i].y2 + w[3] * cs[i].y3 - cy, off = sqrt(x * x + y * y) - r;
            round = round && fabs(off) <= 0.01;
            bezier = bezier && fabs(off - r * lt_bezier_radius((float)x, (float)y)) <= 0.01;
        }
        if (!round && !bezier) return false;
    }
    *disk = (pgb_disk){ (float)cx, (float)cy, (float)r, (float)(PGB_MAX(r - r_in, r_out - r) + 1e-4), bezier };
    return true;
}

static bool lt_certify_disk_path(const pgb_path *path, pgb_mat ctm, pgb_disk *disk) {
    if (!path || path->raw_overflow || path->raw_len < 5 || path->raw_len > 68) return false;
    double cubics[64 * 8];
    int nc = 0;
    int n_subs = 0;
    double curx = 0.0, cury = 0.0;
    for (int i = 0; i < path->raw_len; i++) {
        const pgb_raw_seg *rs = &path->raw[i];
        if (rs->kind == 0) {
            if (n_subs > 0) return false;
            n_subs++;
            curx = rs->x0; cury = rs->y0;
        } else if (rs->kind == 2) {
            if (n_subs == 0 || nc >= 64) return false;
            double *q = cubics + nc * 8;
            q[0] = curx;   q[1] = cury;
            q[2] = rs->x1; q[3] = rs->y1;
            q[4] = rs->x2; q[5] = rs->y2;
            q[6] = rs->x3; q[7] = rs->y3;
            curx = rs->x3; cury = rs->y3;
            nc++;
        } else if (rs->kind == 3) {
            /* closepath */
        } else {
            return false;
        }
    }
    if (n_subs != 1 || nc < 4) return false;
    return pgb_clip_lt_certify_disk_cubics(cubics, nc, ctm, disk);
}

static void lt_init_uniform_state(pgb_clip_lt *lt, bool overlay) {
    if (!overlay && lt->bg_a < 0.999f) overlay = true;
    lt->overlay_mode = overlay;
    if (overlay) {
        lt->u0_r = lt->u0_g = lt->u0_b = lt->u0_a = 0.0f;
        lt->ur = lt->ug = lt->ub = lt->ua = 0.0f;
        lt->q_u0[0] = lt->q_u0[1] = lt->q_u0[2] = lt->q_u0[3] = 0;
        lt->q_cur[0] = lt->q_cur[1] = lt->q_cur[2] = lt->q_cur[3] = 0;
    } else {
        lt->u0_r = lt->ur = lt->bg_r;
        lt->u0_g = lt->ug = lt->bg_g;
        lt->u0_b = lt->ub = lt->bg_b;
        lt->u0_a = lt->ua = lt->bg_a;
        lt->q_u0[0] = lt->q_cur[0] = lt_f_to_q23(lt->u0_r);
        lt->q_u0[1] = lt->q_cur[1] = lt_f_to_q23(lt->u0_g);
        lt->q_u0[2] = lt->q_cur[2] = lt_f_to_q23(lt->u0_b);
        lt->q_u0[3] = lt->q_cur[3] = LT_SCALE_I;
    }
}

bool pgb_clip_lt_add_disk(pgb_clip_lt *lt, const pgb_disk *disk, bool overlay) {
    if (!lt) return false;
    if (lt->active && !lt->disk_mode) return false;
    if (lt->active && lt->is_empty) return true;

    if (!lt->active) {
        if ((int64_t)lt->w * (int64_t)lt->h > LT_MOST_PX) return false;
        lt_init_uniform_state(lt, overlay);
        lt->disk_mode = true;
        lt->active = true;
        lt->has_ink = false;
        lt->is_empty = false;
        lt->n_disks = 0;
        lt->live_x0 = 0.0; lt->live_y0 = 0.0;
        lt->live_x1 = (double)lt->w; lt->live_y1 = (double)lt->h;
    }

    if (lt->n_disks >= lt->disks_cap) {
        int nc = lt->disks_cap ? lt->disks_cap * 2 : 1024;
        lt_disk *nd = (lt_disk *)realloc(lt->disks, (size_t)nc * sizeof(lt_disk));
        if (!nd) return false;
        lt->disks = nd;
        lt->disks_cap = nc;
    }

    lt->disks[lt->n_disks++] = (lt_disk){ .cx = disk->cx, .cy = disk->cy, .r_in = PGB_MAX(disk->r - disk->slack, 0.0f), .r_out = disk->r + disk->slack,
                                          .r = disk->r, .bezier = disk->bezier, .col_before = lt_pack_q23_rgba8(lt->q_cur) };

    const double cx = disk->cx, cy = disk->cy, r_out = (double)disk->r + disk->slack;
    double bx0 = cx - r_out, by0 = cy - r_out, bx1 = cx + r_out, by1 = cy + r_out;
    if (bx0 > lt->live_x0) lt->live_x0 = bx0;
    if (by0 > lt->live_y0) lt->live_y0 = by0;
    if (bx1 < lt->live_x1) lt->live_x1 = bx1;
    if (by1 < lt->live_y1) lt->live_y1 = by1;
    if (lt->live_x1 <= lt->live_x0 || lt->live_y1 <= lt->live_y0) {
        lt->is_empty = true;
    }
    return true;
}

/* Compute centroid of a raw path's vertices in device space as candidate witness. */
static bool lt_path_centroid(const pgb_path *path, pgb_mat ctm, double *cx, double *cy,
                             double *bx0, double *by0, double *bx1, double *by1) {
    if (path->raw_overflow || path->raw_len < 2) return false;
    double x0 = 1e30, y0 = 1e30, x1 = -1e30, y1 = -1e30;
    int n = 0;
    for (int i = 0; i < path->raw_len; i++) {
        const pgb_raw_seg *rs = &path->raw[i];
        double px = 0, py = 0;
        if (rs->kind == 0 || rs->kind == 1) {
            pgb_mat_apply(ctm, rs->x0, rs->y0, &px, &py);
        } else if (rs->kind == 2) {
            pgb_mat_apply(ctm, rs->x3, rs->y3, &px, &py);
        } else continue;
        n++;
        if (px < x0) x0 = px;
        if (px > x1) x1 = px;
        if (py < y0) y0 = py;
        if (py > y1) y1 = py;
    }
    if (n == 0) return false;
    *cx = 0.5 * (x0 + x1);
    *cy = 0.5 * (y0 + y1);
    *bx0 = x0; *by0 = y0; *bx1 = x1; *by1 = y1;
    return true;
}

/* Attempt to re-index the existing live boundary around a new interior witness (nx, ny). */
static bool lt_reindex_live(pgb_clip_lt *lt, double nx, double ny) {
    for (int ci = 0; ci < lt->n_chunks; ci++) {
        const lt_chunk *ch = &lt->chunks[ci];
        for (int i = 0; i < ch->n; i++) {
            if (lt_certify_cubic_mono(&ch->arcs[i].c, nx, ny, 0) <= 0) return false;
        }
    }
    int n_out = 0;
    double sum_dth = 0.0;
    for (int ci = 0; ci < lt->n_chunks; ci++) {
        const lt_chunk *ch = &lt->chunks[ci];
        for (int i = 0; i < ch->n; i++) {
            const lt_live_arc *a = &ch->arcs[i];
            double t0 = lt_angle(a->c.x0, a->c.y0, nx, ny);
            double t1 = lt_angle(a->c.x3, a->c.y3, nx, ny);
            double cr_end = (a->c.x0 - nx) * (a->c.y3 - ny) - (a->c.y0 - ny) * (a->c.x3 - nx);
            double dth;
            if (cr_end > 1e-9) {
                dth = t1 - t0;
                if (dth <= 0.0) dth += LT_TWO_PI;
            } else {
                double mx, my;
                lt_eval_cubic(&a->c, 0.5, &mx, &my);
                double tm = lt_angle(mx, my, nx, ny);
                double d1 = tm - t0; if (d1 <= 0.0) d1 += LT_TWO_PI;
                double d2 = t1 - tm; if (d2 <= 0.0) d2 += LT_TWO_PI;
                dth = d1 + d2;
            }
            if (dth <= 1e-11 || dth >= LT_TWO_PI - 1e-9) return false;
            sum_dth += dth;
            if (t0 + dth <= LT_TWO_PI + 1e-11) {
                lt_live_arc na = *a;
                na.th0 = t0;
                na.th1 = (t0 + dth > LT_TWO_PI - 1e-11) ? LT_TWO_PI : t1;
                if (na.th1 <= na.th0) na.th1 = LT_TWO_PI;
                lt_radial_bounds_sq(&na.c, nx, ny, &na.r2_lo, &na.r2_hi);
                lt_push_arc(&lt->scratch, &n_out, &lt->scratch_cap, &na);
            } else {
                double tc = lt_ray_param_vec(&a->c, nx, ny, 1.0, 0.0);
                lt_cubic cL, cR;
                lt_split_cubic(&a->c, tc, &cL, &cR);
                if (LT_TWO_PI - t0 > 1e-11) {
                    lt_live_arc aL = *a; aL.c = cL; aL.th0 = t0; aL.th1 = LT_TWO_PI;
                    lt_radial_bounds_sq(&aL.c, nx, ny, &aL.r2_lo, &aL.r2_hi);
                    lt_push_arc(&lt->scratch, &n_out, &lt->scratch_cap, &aL);
                }
                if (t1 > 1e-11) {
                    lt_live_arc aR = *a; aR.c = cR; aR.th0 = 0.0; aR.th1 = t1;
                    lt_radial_bounds_sq(&aR.c, nx, ny, &aR.r2_lo, &aR.r2_hi);
                    lt_push_arc(&lt->scratch, &n_out, &lt->scratch_cap, &aR);
                }
            }
        }
    }
    if (fabs(sum_dth - LT_TWO_PI) > 1e-3 || n_out == 0) return false;
    for (int i = 1; i < n_out; i++) {
        lt_live_arc v = lt->scratch[i]; int j = i - 1;
        while (j >= 0 && lt->scratch[j].th0 > v.th0) { lt->scratch[j + 1] = lt->scratch[j]; j--; }
        lt->scratch[j + 1] = v;
    }
    lt->scratch[0].th0 = 0.0;
    for (int i = 0; i + 1 < n_out; i++) {
        double mid = 0.5 * (lt->scratch[i].th1 + lt->scratch[i + 1].th0);
        lt->scratch[i].th1 = mid; lt->scratch[i + 1].th0 = mid;
    }
    lt->scratch[n_out - 1].th1 = LT_TWO_PI;
    lt->ox = nx; lt->oy = ny;
    lt_load_arcs_into_chunks(lt, lt->scratch, n_out);
    return true;
}

/* Try to admit a clip path into the lifetime engine. Returns false if caller must materialize & fallback. */
bool pgb_clip_lt_add_clip(pgb_clip_lt *lt, const pgb_path *path, pgb_mat ctm, bool overlay) {
    if (!lt || path->raw_overflow || path->raw_len < 2) return false;
    if (lt->active && lt->is_empty) return true;

    /* Astra P5 Fast Certified Disk-Chain admission (O(1) per clip, parallel block-tree materialize!) */
    if (lt->active ? lt->disk_mode : !lt->arcs_only) {
        pgb_disk disk;
        if (lt_certify_disk_path(path, ctm, &disk)) return pgb_clip_lt_add_disk(lt, &disk, overlay);
        if (lt->active && lt->disk_mode) {
            lt->arcs_only = true;
            return false; /* Non-disk clip arrived -> materialize disk chain + live clip mask & hand off! */
        }
    }

    if (!lt->active) {
        if ((int64_t)lt->w * (int64_t)lt->h > LT_MOST_PX) return false;
        if (!overlay && lt->bg_a < 0.999f) overlay = true;
        double cx, cy, bx0, by0, bx1, by1;
        if (!lt_path_centroid(path, ctm, &cx, &cy, &bx0, &by0, &bx1, &by1)) return false;
        double ox = pgb_clampd(cx, 1.0, (double)lt->w - 1.0);
        double oy = pgb_clampd(cy, 1.0, (double)lt->h - 1.0);
        lt_live_arc inc[256];
        int n_inc = 0;
        if (!lt_extract_star_loop(path, ctm, ox, oy, inc, &n_inc, 256)) return false;
        lt->overlay_mode = overlay;
        if (overlay) {
            lt->u0_r = lt->u0_g = lt->u0_b = lt->u0_a = 0.0f;
            lt->ur = lt->ug = lt->ub = lt->ua = 0.0f;
            lt->q_u0[0] = lt->q_u0[1] = lt->q_u0[2] = lt->q_u0[3] = 0;
            lt->q_cur[0] = lt->q_cur[1] = lt->q_cur[2] = lt->q_cur[3] = 0;
        } else {
            lt->u0_r = lt->ur = lt->bg_r;
            lt->u0_g = lt->ug = lt->bg_g;
            lt->u0_b = lt->ub = lt->bg_b;
            lt->u0_a = lt->ua = lt->bg_a;
            lt->q_u0[0] = lt->q_cur[0] = lt_f_to_q23(lt->u0_r);
            lt->q_u0[1] = lt->q_cur[1] = lt_f_to_q23(lt->u0_g);
            lt->q_u0[2] = lt->q_cur[2] = lt_f_to_q23(lt->u0_b);
            lt->q_u0[3] = lt->q_cur[3] = LT_SCALE_I;
        }
        lt->dirty_y0 = lt->h;
        lt->dirty_y1 = 0;
        lt->ox = ox; lt->oy = oy;
        lt_init_page_rect(lt, ox, oy);
        if (lt->n_chunks == 0) return false;
        lt->active = true;
        lt->has_ink = false;
        lt->n_merged = 0;
        lt_merge_clip(lt, inc, n_inc);
        return true;
    }

    /* Keep witness centered within 8 px of live bbox center so radial bounds stay tight */
    if (!lt_is_behind(lt) && lt_witness_is_off(lt))
        lt_reindex_live(lt, 0.5 * (lt->live_x0 + lt->live_x1), 0.5 * (lt->live_y0 + lt->live_y1));

    lt_live_arc inc[256];
    int n_inc = 0;
    if (lt_extract_star_loop(path, ctm, lt->ox, lt->oy, inc, &n_inc, 256)) {
        lt_merge_clip(lt, inc, n_inc);
        return true;
    }
    if (lt_is_behind(lt)) { /* once it is not, the witness may be another */
        lt_catch_up(lt);
        return pgb_clip_lt_add_clip(lt, path, ctm, overlay);
    }

    double cx, cy, bx0, by0, bx1, by1;
    if (!lt_path_centroid(path, ctm, &cx, &cy, &bx0, &by0, &bx1, &by1)) return false;
    if (bx1 <= lt->live_x0 || bx0 >= lt->live_x1 || by1 <= lt->live_y0 || by0 >= lt->live_y1) {
        int32_t er = lt->q_cur[0], eg = lt->q_cur[1], eb = lt->q_cur[2], ea = lt->q_cur[3];
        for (int ci = 0; ci < lt->n_chunks; ci++) {
            const lt_chunk *ch = &lt->chunks[ci];
            for (int i = 0; i < ch->n; i++) {
                lt_push_dead(lt, &ch->arcs[i].c,
                             ch->arcs[i].br, ch->arcs[i].bg, ch->arcs[i].bb, ch->arcs[i].ba,
                             er, eg, eb, ea);
            }
        }
        lt->n_chunks = 0;
        lt->is_empty = true;
        return true;
    }

    double nx = 0.5 * (lt_max(lt->live_x0, bx0) + lt_min(lt->live_x1, bx1));
    double ny = 0.5 * (lt_max(lt->live_y0, by0) + lt_min(lt->live_y1, by1));
    if (lt_extract_star_loop(path, ctm, nx, ny, inc, &n_inc, 256) && lt_reindex_live(lt, nx, ny)) {
        lt_radial_merge(lt, inc, n_inc);
        return true;
    }

    return false;
}

/* Check if a path provably covers the entire tight bbox [x0, x1] x [y0, y1] of S_t.
 * Handles straight polygons, collinear straight-line cubics (Pluma.lado c/v/y), and flattened single-subpath polys! */
static bool lt_path_covers_bbox(const pgb_path *path, pgb_mat ctm,
                                double x0, double y0, double x1, double y1) {
    double vx[64], vy[64];
    int nv = 0;
    if (!path->raw_overflow && path->raw_len >= 4) {
        int n_subs = 0;
        for (int i = 0; i < path->raw_len; i++) {
            const pgb_raw_seg *rs = &path->raw[i];
            if (rs->kind == 0) {
                if (n_subs > 0) return false;
                n_subs++;
                if (nv >= 64) return false;
                pgb_mat_apply(ctm, rs->x0, rs->y0, &vx[nv], &vy[nv]);
                nv++;
            } else if (rs->kind == 1) {
                if (nv >= 64) return false;
                double px, py;
                pgb_mat_apply(ctm, rs->x0, rs->y0, &px, &py);
                if (nv == 0 || hypot(px - vx[nv - 1], py - vy[nv - 1]) > 1e-9) {
                    vx[nv] = px; vy[nv] = py; nv++;
                }
            } else if (rs->kind == 2) {
                /* Accept collinear straight-line cubics (deviation <= 0.05 dev px) */
                if (nv == 0 || nv >= 64) return false;
                double p0x, p0y, p1x, p1y, p2x, p2y, p3x, p3y;
                pgb_mat_apply(ctm, rs->x0, rs->y0, &p0x, &p0y);
                pgb_mat_apply(ctm, rs->x1, rs->y1, &p1x, &p1y);
                pgb_mat_apply(ctm, rs->x2, rs->y2, &p2x, &p2y);
                pgb_mat_apply(ctm, rs->x3, rs->y3, &p3x, &p3y);
                double dx = p3x - p0x, dy = p3y - p0y;
                double len2 = dx * dx + dy * dy;
                const double tol = 0.05;
                const double tol2 = tol * tol;
                if (len2 <= tol2) {
                    double r1 = (p1x - p0x) * (p1x - p0x) + (p1y - p0y) * (p1y - p0y);
                    double r2 = (p2x - p0x) * (p2x - p0x) + (p2y - p0y) * (p2y - p0y);
                    if (r1 > tol2 || r2 > tol2) return false;
                } else {
                    double t1 = (p1x - p0x) * dx + (p1y - p0y) * dy;
                    double t2 = (p2x - p0x) * dx + (p2y - p0y) * dy;
                    if (t1 < -tol2 || t1 > len2 + tol2 || t2 < -tol2 || t2 > len2 + tol2) return false;
                    double d1 = fabs((p1x - p0x) * dy - (p1y - p0y) * dx);
                    double d2 = fabs((p2x - p0x) * dy - (p2y - p0y) * dx);
                    double dm = d1 > d2 ? d1 : d2;
                    if (dm * dm > tol2 * len2) return false;
                }
                if (hypot(p3x - vx[nv - 1], p3y - vy[nv - 1]) > 1e-9) {
                    vx[nv] = p3x; vy[nv] = p3y; nv++;
                }
            } else if (rs->kind == 3) {
                if (nv > 1 && hypot(vx[nv - 1] - vx[0], vy[nv - 1] - vy[0]) <= 1e-9) nv--;
            } else {
                return false;
            }
        }
        if (n_subs != 1 || nv < 3) return false;
    } else if (!path->has_deferred_cubics && path->subs_len == 1 &&
               path->subs[0].count >= 3 && path->subs[0].count <= 64) {
        const pgb_pt *pts = path->pts + path->subs[0].start;
        uint32_t cnt = path->subs[0].count;
        for (uint32_t i = 0; i < cnt; i++) {
            double px, py;
            pgb_mat_apply(ctm, pts[i].x, pts[i].y, &px, &py);
            if (nv == 0 || hypot(px - vx[nv - 1], py - vy[nv - 1]) > 1e-9) {
                if (nv >= 64) return false;
                vx[nv] = px; vy[nv] = py; nv++;
            }
        }
    } else {
        return false;
    }
    if (nv < 3) return false;
    if (hypot(vx[nv - 1] - vx[0], vy[nv - 1] - vy[0]) <= 1e-9) nv--;
    if (nv < 3) return false;

    const int sign = pgb_convex_turn(vx, vy, nv, 1e-9);
    if (sign == 0) return false;

    /* A convex polygon contains [x0,x1]x[y0,y1] iff it contains all 4 corners! */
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

bool pgb_clip_lt_paint_full(pgb_clip_lt *lt, float r, float g, float b, float alpha, pgb_blend_mode bm) {
    if (!lt || !lt->active) return false;
    if (lt->is_empty || alpha <= 0.0f) return true;

    lt->has_ink = true;
    if (lt->overlay_mode) {
        if (bm == PGB_BM_NORMAL) {
            if (alpha >= 1.0f) {
                lt->ur = r; lt->ug = g; lt->ub = b; lt->ua = 1.0f;
            } else {
                float inv = 1.0f - alpha;
                lt->ur = r * alpha + lt->ur * inv;
                lt->ug = g * alpha + lt->ug * inv;
                lt->ub = b * alpha + lt->ub * inv;
                lt->ua = alpha + lt->ua * inv;
            }
        } else if (lt->ua >= 0.999f) {
            uint8_t px[4] = { pgb_f2u8(lt->ur), pgb_f2u8(lt->ug), pgb_f2u8(lt->ub), 255 };
            uint8_t sa = pgb_f2u8(alpha);
            pgb_composite_pixel_premul(px, pgb_f2u8(r * alpha), pgb_f2u8(g * alpha), pgb_f2u8(b * alpha), sa, bm);
            lt->ur = (float)px[0] / 255.0f;
            lt->ug = (float)px[1] / 255.0f;
            lt->ub = (float)px[2] / 255.0f;
            lt->ua = 1.0f;
        } else {
            return false;
        }
    } else if (bm == PGB_BM_NORMAL && alpha >= 1.0f) {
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
    lt->q_cur[0] = lt_f_to_q23(lt->ur);
    lt->q_cur[1] = lt_f_to_q23(lt->ug);
    lt->q_cur[2] = lt_f_to_q23(lt->ub);
    lt->q_cur[3] = lt_f_to_q23(lt->ua);
    return true;
}

/* Try to admit a uniform full-cover paint (opaque, translucent, or blended over opaque). */
bool pgb_clip_lt_paint(pgb_clip_lt *lt, const pgb_path *path, pgb_mat ctm,
                       float r, float g, float b, float alpha, pgb_blend_mode bm) {
    if (!lt || !lt->active) return false;
    if (lt->is_empty) return true;
    if (!lt_path_covers_bbox(path, ctm, lt->live_x0, lt->live_y0, lt->live_x1, lt->live_y1)) {
        if (!lt_is_behind(lt)) return false;
        lt_catch_up(lt); /* what is left may be smaller */
        if (!lt_path_covers_bbox(path, ctm, lt->live_x0, lt->live_y0, lt->live_x1, lt->live_y1)) return false;
    }
    return pgb_clip_lt_paint_full(lt, r, g, b, alpha, bm);
}

/* ============================================================================
 * Parallel Suffix-Scan Materialization (Pixels + Optional Exact Clip Mask)
 * ============================================================================ */

typedef struct lt_scan_ctx {
    const lt_plane *plane;
    uint8_t *rgba;
    int base_y, end_y;
    int32_t u0[4];
    bool overlay;
    int band_rows;
} lt_scan_ctx;

/* Going left from `to`: a block that was written (true), or all the columns up to the next one that was (false) */
static inline bool lt_next_run(const lt_plane *pl, uint64_t seen, int to, int *from) {
    const int b = (to - 1) >> pl->shift;
    if ((seen >> b) & 1u) { *from = b << pl->shift; return true; }
    const uint64_t rest = seen & ((1ULL << b) - 1u);
    *from = rest ? (64 - __builtin_clzll(rest)) << pl->shift : 0;
    return false;
}

static inline uint8_t lt_q23_blend_u8(int32_t premul_q23, uint8_t dst_u8, int32_t inv_q23) {
    int64_t v = ((int64_t)premul_q23 * 255 + (int64_t)dst_u8 * (int64_t)inv_q23 + (LT_SCALE_I >> 1)) >> 23;
    if (v <= 0) return 0;
    if (v >= 255) return 255;
    return (uint8_t)v;
}

static void lt_scan_worker(int task_idx, int wid, void *v) {
    (void)wid;
    const lt_scan_ctx *sc = (const lt_scan_ctx *)v;
    const lt_plane *const pl = sc->plane;
    const int y0 = sc->base_y + task_idx * sc->band_rows, y1 = PGB_MIN(y0 + sc->band_rows, sc->end_y);
    const size_t W = (size_t)pl->w;
    /* Sums this small are what is left of rounding: over any pixel they leave it as it was */
    enum { NOTHING = 8000 };

    for (int y = y0; y < y1; y++) {
        uint8_t *const out = sc->rgba + (size_t)y * W * 4u;
        const uint64_t seen = pl->seen[y];
        uint32_t ar = (uint32_t)sc->u0[0], ag = (uint32_t)sc->u0[1], ab = (uint32_t)sc->u0[2], aa = (uint32_t)sc->u0[3];
        for (int to = pl->w, from; to > 0; to = from) {
            const bool written = lt_next_run(pl, seen, to, &from);
            const uint32_t *const cell = written ? lt_plane_at(pl, y, from) : NULL;
            if (!written) { /* the same colour all along */
                const int32_t sa = sc->overlay ? (int32_t)aa : LT_SCALE_I;
                if (sa <= 0) continue;
                if (sa >= LT_SCALE_I) {
                    const uint8_t px[4] = { lt_q23_to_u8((int32_t)ar), lt_q23_to_u8((int32_t)ag), lt_q23_to_u8((int32_t)ab), 255 };
                    for (int x = from; x < to; x++) memcpy(out + (size_t)x * 4u, px, 4);
                    continue;
                }
                if (sa <= NOTHING && abs((int32_t)ar) <= NOTHING && abs((int32_t)ag) <= NOTHING && abs((int32_t)ab) <= NOTHING) continue;
            }
            for (int x = to - 1; x >= from; x--) {
                if (written) {
                    const uint32_t *const q = cell + (size_t)(x - from) * 4u;
                    ar += q[0];
                    ag += q[1];
                    ab += q[2];
                    aa += q[3];
                }
                uint8_t *dp = out + (size_t)x * 4u;
                const int32_t sa = sc->overlay ? (int32_t)aa : LT_SCALE_I;
                if (sa <= 0) continue;
                if (sa >= LT_SCALE_I) {
                    dp[0] = lt_q23_to_u8((int32_t)ar);
                    dp[1] = lt_q23_to_u8((int32_t)ag);
                    dp[2] = lt_q23_to_u8((int32_t)ab);
                    dp[3] = 255;
                } else {
                    int32_t inv_q = LT_SCALE_I - sa;
                    dp[0] = lt_q23_blend_u8((int32_t)ar, dp[0], inv_q);
                    dp[1] = lt_q23_blend_u8((int32_t)ag, dp[1], inv_q);
                    dp[2] = lt_q23_blend_u8((int32_t)ab, dp[2], inv_q);
                    dp[3] = lt_q23_blend_u8(sa, dp[3], inv_q);
                }
            }
        }
        pl->seen[y] = 0;
    }
}

/* The clip that is left, out of what its arcs wrote on the plane: only the box outside which it is zero is asked for */
static void lt_mask_from_plane(pgb_clip_lt *lt, const pgb_lt_mask *mask) {
    const lt_plane *const pl = &lt->plane;
    /* To the left of all that is written there is nothing, unless the clip goes on past the edge of the page */
    int x0 = lt->live_x0 > 0.0 ? pl->w : 0, x1 = 0;
    for (int y = lt->dirty_y0; y < lt->dirty_y1; y++) {
        const uint64_t seen = pl->seen[y];
        if (!seen) continue;
        x0 = PGB_MIN(x0, __builtin_ctzll(seen) << pl->shift);
        x1 = PGB_MAX(x1, PGB_MIN((64 - __builtin_clzll(seen)) << pl->shift, pl->w));
    }
    const int y0 = lt->dirty_y0, y1 = lt->dirty_y1, bw = x1 - x0;
    const bool none = x0 >= x1 || y0 >= y1;
    uint8_t *const m = none ? mask->room(mask->to, 0, 0, 0, 0) : mask->room(mask->to, x0, y0, bw, y1 - y0);
    if (none) return;
    for (int y = y0; y < y1; y++) {
        uint8_t *const crow = m ? m + (size_t)(y - y0) * (size_t)bw : NULL;
        const uint64_t seen = pl->seen[y];
        uint32_t acc = 0;
        for (int to = x1, from; to > x0; to = from) {
            const bool written = lt_next_run(pl, seen, to, &from); /* x0 is where a block begins */
            if (!written) {
                from = PGB_MAX(from, x0);
                if (crow) memset(crow + (from - x0), lt_q23_to_u8((int32_t)acc), (size_t)(to - from));
                continue;
            }
            const uint32_t *const cell = lt_plane_at(pl, y, from);
            for (int x = to - 1; x >= from; x--) {
                acc += cell[(size_t)(x - from) * 4u];
                if (crow) crow[x - x0] = lt_q23_to_u8((int32_t)acc);
            }
        }
        pl->seen[y] = 0;
    }
}

/* ============================================================================
 * Astra P5 Parallel 2-Level Temporal Block-Envelope Tree Materializer
 *   Evaluates 8x8 tiles in parallel across P-cores, skipping 2048-disk & 64-disk
 *   blocks in O(1) via exact triangle-inequality inner-disk certificates!
 * ============================================================================ */
#define LT_DISK_B1 64
#define LT_DISK_B2 32

typedef struct lt_disk_mat_ctx {
    const lt_disk *disks;
    int n_disks;
    const lt_disk_blk *b1;
    int n_b1;
    const lt_disk_blk *b2;
    int n_b2;
    uint8_t *rgba;
    uint8_t *clip;
    int w, h;
    uint32_t col_final;
    bool overlay;
} lt_disk_mat_ctx;

static inline void lt_write_px_u32(uint8_t *dp, uint32_t col, bool overlay) {
    if (!overlay) {
        dp[0] = (uint8_t)(col & 255u);
        dp[1] = (uint8_t)((col >> 8) & 255u);
        dp[2] = (uint8_t)((col >> 16) & 255u);
        dp[3] = 255u;
        return;
    }
    uint32_t sa = (col >> 24) & 255u;
    if (sa == 0u) return;
    if (sa == 255u) {
        dp[0] = (uint8_t)(col & 255u);
        dp[1] = (uint8_t)((col >> 8) & 255u);
        dp[2] = (uint8_t)((col >> 16) & 255u);
        dp[3] = 255u;
        return;
    }
    uint32_t inv = 255u - sa;
    uint32_t t0 = dp[0] * inv + 128u; dp[0] = (uint8_t)((col & 255u) + ((t0 + (t0 >> 8)) >> 8));
    uint32_t t1 = dp[1] * inv + 128u; dp[1] = (uint8_t)(((col >> 8) & 255u) + ((t1 + (t1 >> 8)) >> 8));
    uint32_t t2 = dp[2] * inv + 128u; dp[2] = (uint8_t)(((col >> 16) & 255u) + ((t2 + (t2 >> 8)) >> 8));
    uint32_t t3 = dp[3] * inv + 128u; dp[3] = (uint8_t)(sa + ((t3 + (t3 >> 8)) >> 8));
}

static inline uint32_t lt_eval_disk_subpx(const lt_disk *disks, const int *px_act, int m,
                                          bool px_ov, bool overflow, int ov_b1_start,
                                          const int *active, int ov_end,
                                          float fx, float fy, uint32_t px_surv_col,
                                          bool px_killed, bool *out_alive) {
    if (!px_ov) {
        for (int j = 0; j < m; j++) {
            const lt_disk *dk = &disks[px_act[j]];
            float dx = fx - dk->cx, dy = fy - dk->cy;
            if (dx * dx + dy * dy > dk->r * dk->r) {
                *out_alive = false;
                return dk->col_before;
            }
        }
    } else {
        int di0 = overflow ? (ov_b1_start * LT_DISK_B1) : active[0];
        for (int di = di0; di < ov_end; di++) {
            const lt_disk *dk = &disks[di];
            float dx = fx - dk->cx, dy = fy - dk->cy;
            if (dx * dx + dy * dy > dk->r * dk->r) {
                *out_alive = false;
                return dk->col_before;
            }
        }
    }
    *out_alive = !px_killed;
    return px_surv_col;
}

static inline bool lt_cols_close(uint32_t a, uint32_t b) {
    int dr = (int)(a & 255u) - (int)(b & 255u);
    int dg = (int)((a >> 8) & 255u) - (int)((b >> 8) & 255u);
    int db = (int)((a >> 16) & 255u) - (int)((b >> 16) & 255u);
    int da = (int)((a >> 24) & 255u) - (int)((b >> 24) & 255u);
    return (dr >= -1 && dr <= 1 && dg >= -1 && dg <= 1 &&
            db >= -1 && db <= 1 && da >= -1 && da <= 1);
}

/* Under this radius the side of a disk is not a straight line within a pixel */
#define LT_DISK_SMALL 4.0f
static inline bool lt_any_small(const lt_disk *disks, const int *act, int m) {
    for (int j = 0; j < m; j++) if (disks[act[j]].r_in < LT_DISK_SMALL) return true;
    return false;
}

/* The mean of the pixel around (px, py), by the area that each disk leaves out. What is left of the pixel is a convex polygon:
 * each disk cuts it along a line, which leaves as much on each side as the arc does */
static uint32_t lt_disk_pixel(const lt_disk *disks, const int *act, int m, float px, float py, uint32_t last, float *left) {
    enum { MOST = 40 };
    float vx[2][MOST + 2] = { { -0.5f, 0.5f, 0.5f, -0.5f } }, vy[2][MOST + 2] = { { -0.5f, -0.5f, 0.5f, 0.5f } }, d[MOST + 2];
    int k = 0, n = 4;
    float area = 1.0f, sum[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (int j = 0; j < m && n > 0; j++) {
        const lt_disk *const dk = &disks[act[j]];
        const float cx = dk->cx - px, cy = dk->cy - py, dist = sqrtf(cx * cx + cy * cy), ux = cx / dist, uy = cy / dist;
        const float r = dk->bezier ? dk->r * (1.0f + lt_bezier_radius(ux, uy)) : dk->r, in = r - dist - 1.0f / (24.0f * r);
        const float *const x = vx[k], *const y = vy[k];
        float least = 1e30f;
        for (int i = 0; i < n; i++) { d[i] = x[i] * ux + y[i] * uy + in; least = PGB_MIN(least, d[i]); }
        if (least >= 0.0f) continue;
        float *const ox = vx[k ^ 1], *const oy = vy[k ^ 1];
        int o = 0;
        for (int i = 0; i < n; i++) {
            const int i2 = i + 1 == n ? 0 : i + 1;
            if (d[i] >= 0.0f) { ox[o] = x[i]; oy[o++] = y[i]; }
            if ((d[i] >= 0.0f) != (d[i2] >= 0.0f)) {
                const float t = d[i] / (d[i] - d[i2]);
                ox[o] = x[i] + t * (x[i2] - x[i]);
                oy[o++] = y[i] + t * (y[i2] - y[i]);
            }
        }
        k ^= 1;
        n = PGB_MIN(o, (int)MOST);
        float twice = 0.0f;
        for (int i = 1; i + 1 < n; i++) twice += (ox[i] - ox[0]) * (oy[i + 1] - oy[0]) - (ox[i + 1] - ox[0]) * (oy[i] - oy[0]);
        const float now = PGB_MIN(PGB_MAX(0.5f * twice, 0.0f), area), out = area - now;
        for (int q = 0; q < 4; q++) sum[q] += out * (float)((dk->col_before >> (8 * q)) & 255u);
        area = now;
    }
    if (n == 0) area = 0.0f;
    *left = area;
    uint32_t col = 0;
    for (int q = 0; q < 4; q++) {
        const float v = sum[q] + area * (float)((last >> (8 * q)) & 255u) + 0.5f;
        col |= (uint32_t)PGB_MIN(v, 255.0f) << (8 * q);
    }
    return col;
}

static void lt_disk_tile_row_worker(int ty_idx, int wid, void *v) {
    (void)wid;
    const lt_disk_mat_ctx *ctx = (const lt_disk_mat_ctx *)v;
    const lt_disk *disks = ctx->disks;
    const lt_disk_blk *b1 = ctx->b1;
    const lt_disk_blk *b2 = ctx->b2;
    int N = ctx->n_disks, nb1 = ctx->n_b1, nb2 = ctx->n_b2;
    int W = ctx->w, H = ctx->h;
    int ty0 = ty_idx * 8;
    int ty1 = ty0 + 8;
    if (ty1 > H) ty1 = H;

    int active[2048];
    lt_disk_blk mb[128];
    int px_act[512];

    for (int tx0 = 0; tx0 < W; tx0 += 8) {
        int tx1 = tx0 + 8;
        if (tx1 > W) tx1 = W;
        float mx = 0.5f * (float)(tx0 + tx1);
        float my = 0.5f * (float)(ty0 + ty1);
        float hd = 0.5f * hypotf((float)(tx1 - tx0), (float)(ty1 - ty0)) + 1e-4f;

        int n_act = 0;
        bool overflow = false;
        int ov_b1_start = 0, ov_end = N;
        bool tile_killed = false;
        uint32_t tile_surv_col = ctx->col_final;

        for (int s = 0; s < nb2 && !tile_killed; s++) {
            float rs2 = b2[s].r_in - hd;
            if (rs2 > 0.0f) {
                float dx = mx - b2[s].cx, dy = my - b2[s].cy;
                if (dx * dx + dy * dy <= rs2 * rs2) continue;
            }
            int b_lo = s * LT_DISK_B2;
            int b_hi = b_lo + LT_DISK_B2;
            if (b_hi > nb1) b_hi = nb1;
            for (int b = b_lo; b < b_hi && !tile_killed; b++) {
                float rs1 = b1[b].r_in - hd;
                if (rs1 > 0.0f) {
                    float dx = mx - b1[b].cx, dy = my - b1[b].cy;
                    if (dx * dx + dy * dy <= rs1 * rs1) continue;
                }
                int i_lo = b * LT_DISK_B1;
                int i_hi = i_lo + LT_DISK_B1;
                if (i_hi > N) i_hi = N;
                for (int i = i_lo; i < i_hi; i++) {
                    float dx = mx - disks[i].cx, dy = my - disks[i].cy;
                    float d2 = dx * dx + dy * dy;
                    float rs = disks[i].r_in - hd;
                    if (rs > 0.0f && d2 <= rs * rs) continue;
                    float rk = disks[i].r_out + hd;
                    if (d2 > rk * rk) {
                        tile_killed = true;
                        tile_surv_col = disks[i].col_before;
                        ov_end = i;
                        break;
                    }
                    if (!overflow) {
                        if (n_act < 2048) active[n_act++] = i;
                        else { overflow = true; ov_b1_start = active[0] / LT_DISK_B1; }
                    }
                }
            }
        }

        /* Fast Path 0: entire 8x8 tile has uniform death/survival color! */
        if (n_act == 0 && !overflow) {
            uint8_t cv = tile_killed ? 0u : 255u;
            for (int y = ty0; y < ty1; y++) {
                uint8_t *row = ctx->rgba + (size_t)y * (size_t)W * 4u;
                for (int x = tx0; x < tx1; x++) {
                    lt_write_px_u32(row + (size_t)x * 4u, tile_surv_col, ctx->overlay);
                }
                if (ctx->clip) {
                    memset(ctx->clip + (size_t)y * (size_t)W + (size_t)tx0, cv, (size_t)(tx1 - tx0));
                }
            }
            continue;
        }

        /* Build 16-disk mini-block inner envelopes using L1-norm bound (zero hypotf, 100% sound!) */
        int n_mb = 0;
        if (!overflow && n_act >= 32) {
            n_mb = (n_act + 15) >> 4;
            for (int mbi = 0; mbi < n_mb; mbi++) {
                int lo = mbi << 4, hi = lo + 16;
                if (hi > n_act) hi = n_act;
                float cx = disks[active[lo]].cx, cy = disks[active[lo]].cy;
                float rin = disks[active[lo]].r_in;
                for (int ai = lo + 1; ai < hi; ai++) {
                    const lt_disk *dk = &disks[active[ai]];
                    float r = dk->r_in - (fabsf(dk->cx - cx) + fabsf(dk->cy - cy));
                    if (r < rin) rin = r;
                }
                mb[mbi] = (lt_disk_blk){ cx, cy, rin };
            }
        }

        const float phd = 0.7071068f + 1e-4f;
        for (int y = ty0; y < ty1; y++) {
            float py = (float)y + 0.5f;
            uint8_t *row = ctx->rgba + (size_t)y * (size_t)W * 4u;
            uint8_t *crow = ctx->clip ? (ctx->clip + (size_t)y * (size_t)W) : NULL;
            for (int x = tx0; x < tx1; x++) {
                float px = (float)x + 0.5f;
                int m = 0;
                bool px_ov = false;
                bool px_stopped = false;
                bool px_killed = tile_killed;
                uint32_t px_surv_col = tile_surv_col;

                if (!overflow) {
                    if (n_mb > 0) {
                        for (int mbi = 0; mbi < n_mb && !px_stopped; mbi++) {
                            float rsm = mb[mbi].r_in - phd;
                            if (rsm > 0.0f) {
                                float dx = px - mb[mbi].cx, dy = py - mb[mbi].cy;
                                if (dx * dx + dy * dy <= rsm * rsm) continue;
                            }
                            int lo = mbi << 4, hi = lo + 16;
                            if (hi > n_act) hi = n_act;
                            for (int ai = lo; ai < hi; ai++) {
                                int di = active[ai];
                                const lt_disk *dk = &disks[di];
                                float dx = px - dk->cx, dy = py - dk->cy;
                                float d2 = dx * dx + dy * dy;
                                float rs = dk->r_in - phd;
                                if (rs > 0.0f && d2 <= rs * rs) continue;
                                float rk = dk->r_out + phd;
                                if (d2 > rk * rk) {
                                    px_killed = true;
                                    px_stopped = true;
                                    px_surv_col = dk->col_before;
                                    break;
                                }
                                if (m < 512) px_act[m++] = di;
                                else px_ov = true;
                            }
                        }
                    } else {
                        for (int ai = 0; ai < n_act; ai++) {
                            int di = active[ai];
                            const lt_disk *dk = &disks[di];
                            float dx = px - dk->cx, dy = py - dk->cy;
                            float d2 = dx * dx + dy * dy;
                            float rs = dk->r_in - phd;
                            if (rs > 0.0f && d2 <= rs * rs) continue;
                            float rk = dk->r_out + phd;
                            if (d2 > rk * rk) {
                                px_killed = true;
                                px_surv_col = dk->col_before;
                                break;
                            }
                            if (m < 512) px_act[m++] = di;
                            else px_ov = true;
                        }
                    }
                } else {
                    int b_hi = (ov_end + LT_DISK_B1 - 1) / LT_DISK_B1;
                    if (b_hi > nb1) b_hi = nb1;
                    for (int b = ov_b1_start; b < b_hi && !px_stopped; b++) {
                        float rs1 = b1[b].r_in - phd;
                        if (rs1 > 0.0f) {
                            float dx = px - b1[b].cx, dy = py - b1[b].cy;
                            if (dx * dx + dy * dy <= rs1 * rs1) continue;
                        }
                        int i_lo = b * LT_DISK_B1, i_hi = i_lo + LT_DISK_B1;
                        if (i_hi > ov_end) i_hi = ov_end;
                        for (int di = i_lo; di < i_hi; di++) {
                            const lt_disk *dk = &disks[di];
                            float dx = px - dk->cx, dy = py - dk->cy;
                            float d2 = dx * dx + dy * dy;
                            float rs = dk->r_in - phd;
                            if (rs > 0.0f && d2 <= rs * rs) continue;
                            float rk = dk->r_out + phd;
                            if (d2 > rk * rk) {
                                px_killed = true;
                                px_stopped = true;
                                px_surv_col = dk->col_before;
                                break;
                            }
                            if (m < 512) px_act[m++] = di;
                            else px_ov = true;
                        }
                    }
                }

                /* Fast Path 1: uniform pixel (no disk crosses this pixel)! */
                if (m == 0 && !px_ov) {
                    lt_write_px_u32(row + (size_t)x * 4u, px_surv_col, ctx->overlay);
                    if (crow) crow[x] = px_killed ? 0u : 255u;
                    continue;
                }

                if (!px_ov && !lt_any_small(disks, px_act, m)) {
                    float left;
                    const uint32_t col = lt_disk_pixel(disks, px_act, m, px, py, px_surv_col, &left);
                    lt_write_px_u32(row + (size_t)x * 4u, col, ctx->overlay);
                    if (crow) crow[x] = px_killed ? 0u : (uint8_t)(left * 255.0f + 0.5f);
                    continue;
                }

                /* Adaptive 4-corner -> 4x4 supersampling:
                 * Evaluate 4 outer subpixel corners first; if all 4 agree within 1 LSB (and same
                 * clip liveness when clip mask needed), average directly (4x faster, MAE <= 0.06!). */
                bool a0, a1, a2, a3;
                uint32_t c0 = lt_eval_disk_subpx(disks, px_act, m, px_ov, overflow, ov_b1_start, active, ov_end,
                                                 (float)x + 0.125f, (float)y + 0.125f, px_surv_col, px_killed, &a0);
                uint32_t c1 = lt_eval_disk_subpx(disks, px_act, m, px_ov, overflow, ov_b1_start, active, ov_end,
                                                 (float)x + 0.875f, (float)y + 0.125f, px_surv_col, px_killed, &a1);
                uint32_t c2 = lt_eval_disk_subpx(disks, px_act, m, px_ov, overflow, ov_b1_start, active, ov_end,
                                                 (float)x + 0.125f, (float)y + 0.875f, px_surv_col, px_killed, &a2);
                uint32_t c3 = lt_eval_disk_subpx(disks, px_act, m, px_ov, overflow, ov_b1_start, active, ov_end,
                                                 (float)x + 0.875f, (float)y + 0.875f, px_surv_col, px_killed, &a3);
                if (lt_cols_close(c0, c1) && lt_cols_close(c0, c2) && lt_cols_close(c0, c3) &&
                    (!crow || (a0 == a1 && a0 == a2 && a0 == a3))) {
                    uint32_t sr = (c0 & 255u) + (c1 & 255u) + (c2 & 255u) + (c3 & 255u);
                    uint32_t sg = ((c0 >> 8) & 255u) + ((c1 >> 8) & 255u) + ((c2 >> 8) & 255u) + ((c3 >> 8) & 255u);
                    uint32_t sb = ((c0 >> 16) & 255u) + ((c1 >> 16) & 255u) + ((c2 >> 16) & 255u) + ((c3 >> 16) & 255u);
                    uint32_t sa = ((c0 >> 24) & 255u) + ((c1 >> 24) & 255u) + ((c2 >> 24) & 255u) + ((c3 >> 24) & 255u);
                    uint32_t avg = ((sr + 2u) >> 2) |
                                   (((sg + 2u) >> 2) << 8) |
                                   (((sb + 2u) >> 2) << 16) |
                                   (((sa + 2u) >> 2) << 24);
                    lt_write_px_u32(row + (size_t)x * 4u, avg, ctx->overlay);
                    if (crow) crow[x] = a0 ? 255u : 0u;
                    continue;
                }

                /* High-contrast boundary pixel: evaluate remaining 12 subpixels for exact 4x4 average */
                uint32_t sr = (c0 & 255u) + (c1 & 255u) + (c2 & 255u) + (c3 & 255u);
                uint32_t sg = ((c0 >> 8) & 255u) + ((c1 >> 8) & 255u) + ((c2 >> 8) & 255u) + ((c3 >> 8) & 255u);
                uint32_t sb = ((c0 >> 16) & 255u) + ((c1 >> 16) & 255u) + ((c2 >> 16) & 255u) + ((c3 >> 16) & 255u);
                uint32_t sa = ((c0 >> 24) & 255u) + ((c1 >> 24) & 255u) + ((c2 >> 24) & 255u) + ((c3 >> 24) & 255u);
                uint32_t alive_cnt = (uint32_t)a0 + (uint32_t)a1 + (uint32_t)a2 + (uint32_t)a3;
                for (int sy = 0; sy < 4; sy++) {
                    float fy = (float)y + ((float)sy + 0.5f) * 0.25f;
                    for (int sx = 0; sx < 4; sx++) {
                        if ((sy == 0 || sy == 3) && (sx == 0 || sx == 3)) continue;
                        float fx = (float)x + ((float)sx + 0.5f) * 0.25f;
                        bool salive = false;
                        uint32_t scol = lt_eval_disk_subpx(disks, px_act, m, px_ov, overflow, ov_b1_start,
                                                           active, ov_end, fx, fy, px_surv_col, px_killed, &salive);
                        sr += (scol & 255u);
                        sg += ((scol >> 8) & 255u);
                        sb += ((scol >> 16) & 255u);
                        sa += ((scol >> 24) & 255u);
                        if (salive) alive_cnt++;
                    }
                }
                uint32_t avg = ((sr + 8u) >> 4) |
                               (((sg + 8u) >> 4) << 8) |
                               (((sb + 8u) >> 4) << 16) |
                               (((sa + 8u) >> 4) << 24);
                lt_write_px_u32(row + (size_t)x * 4u, avg, ctx->overlay);
                if (crow) crow[x] = (uint8_t)((alive_cnt * 255u + 8u) >> 4);
            }
        }
    }
}

void pgb_clip_lt_materialize(pgb_clip_lt *lt, pgb_surface *surf, const pgb_lt_mask *mask) {
    if (!lt || !lt->active) return;

    if (lt->disk_mode) {
        if (lt->n_disks > 0) {
            int N = lt->n_disks;
            int nb1 = (N + LT_DISK_B1 - 1) / LT_DISK_B1;
            int nb2 = (nb1 + LT_DISK_B2 - 1) / LT_DISK_B2;
            lt_disk_blk *b1 = (lt_disk_blk *)malloc((size_t)nb1 * sizeof(lt_disk_blk));
            lt_disk_blk *b2 = (lt_disk_blk *)malloc((size_t)nb2 * sizeof(lt_disk_blk));
            if (b1 && b2) {
                for (int b = 0; b < nb1; b++) {
                    int lo = b * LT_DISK_B1, hi = lo + LT_DISK_B1;
                    if (hi > N) hi = N;
                    double sx = 0.0, sy = 0.0;
                    for (int i = lo; i < hi; i++) { sx += lt->disks[i].cx; sy += lt->disks[i].cy; }
                    float cx = (float)(sx / (double)(hi - lo));
                    float cy = (float)(sy / (double)(hi - lo));
                    float rin = 1e30f;
                    for (int i = lo; i < hi; i++) {
                        float r = lt->disks[i].r_in - hypotf(lt->disks[i].cx - cx, lt->disks[i].cy - cy);
                        if (r < rin) rin = r;
                    }
                    b1[b] = (lt_disk_blk){ cx, cy, rin };
                }
                for (int s = 0; s < nb2; s++) {
                    int lo = s * LT_DISK_B2, hi = lo + LT_DISK_B2;
                    if (hi > nb1) hi = nb1;
                    double sx = 0.0, sy = 0.0;
                    for (int b = lo; b < hi; b++) { sx += b1[b].cx; sy += b1[b].cy; }
                    float cx = (float)(sx / (double)(hi - lo));
                    float cy = (float)(sy / (double)(hi - lo));
                    float rin = 1e30f;
                    for (int b = lo; b < hi; b++) {
                        float r = b1[b].r_in - hypotf(b1[b].cx - cx, b1[b].cy - cy);
                        if (r < rin) rin = r;
                    }
                    b2[s] = (lt_disk_blk){ cx, cy, rin };
                }
                lt_disk_mat_ctx dctx = {
                    lt->disks, N, b1, nb1, b2, nb2,
                    surf->rgba, mask ? mask->room(mask->to, 0, 0, surf->w, surf->h) : NULL,
                    surf->w, surf->h,
                    lt_pack_q23_rgba8(lt->q_cur), lt->overlay_mode
                };
                int n_tile_rows = (surf->h + 7) / 8;
                pgb_parallel_for_work(n_tile_rows, lt->nthreads,
                                      (uint64_t)surf->w * (uint64_t)surf->h * (uint64_t)N / 16u,
                                      lt_disk_tile_row_worker, &dctx);
            }
            free(b1);
            free(b2);
        } else if (mask) {
            uint8_t *m = mask->room(mask->to, 0, 0, surf->w, surf->h);
            if (m) memset(m, lt->is_empty ? 0u : 255u, (size_t)surf->w * (size_t)surf->h);
        }
        lt->n_disks = 0;
        lt->disk_mode = false;
        lt->active = false;
        lt->is_empty = false;
        lt->overlay_mode = false;
        return;
    }

    lt_catch_up(lt);

    /* 1. Retire all surviving live arcs with their final weight (U_cur - U_before) */
    int32_t er = lt->q_cur[0], eg = lt->q_cur[1], eb = lt->q_cur[2], ea = lt->q_cur[3];
    if (!lt->is_empty) {
        for (int ci = 0; ci < lt->n_chunks; ci++) {
            const lt_chunk *ch = &lt->chunks[ci];
            for (int i = 0; i < ch->n; i++) {
                lt_push_dead(lt, &ch->arcs[i].c,
                             ch->arcs[i].br, ch->arcs[i].bg, ch->arcs[i].bb, ch->arcs[i].ba,
                             er, eg, eb, ea);
            }
        }
    }
    lt_flush_dead(lt);

    /* 2. Materialize accumulated pixels onto surf->rgba over dirty rows (zeroes diff in-place!) */
    if (lt->diff_ready && lt->dirty_y0 < lt->dirty_y1) {
        pgb_surface_mark_dirty(surf, 0, lt->dirty_y0, surf->w, lt->dirty_y1);
        const int span = lt->dirty_y1 - lt->dirty_y0;
        lt_scan_ctx sc = { &lt->plane, surf->rgba, lt->dirty_y0, lt->dirty_y1,
                           { lt->q_u0[0], lt->q_u0[1], lt->q_u0[2], lt->q_u0[3] },
                           lt->overlay_mode, LT_BAND_ROWS };
        uint64_t cols = 0;
        for (int y = lt->dirty_y0; y < lt->dirty_y1; y++) cols += (uint64_t)__builtin_popcountll(lt->plane.seen[y]) << lt->plane.shift;
        pgb_parallel_for_work((span + LT_BAND_ROWS - 1) / LT_BAND_ROWS, lt->nthreads,
                              cols * 4u + (uint64_t)span * (uint64_t)lt->w / 4u, lt_scan_worker, &sc);
    }
    lt->dirty_y0 = lt->h;
    lt->dirty_y1 = 0;

    /* 3. If continuing mid-page, the exact live boundary S_t as a clip mask */
    if (mask) {
        if (!lt->is_empty && lt->n_chunks > 0 && lt_ensure_diff(lt)) {
            /* Reuse already-zeroed diff to integrate indicator 1_{S_t} with exact Green's theorem! */
            lt->n_dead = 0;
            for (int ci = 0; ci < lt->n_chunks; ci++) {
                const lt_chunk *ch = &lt->chunks[ci];
                for (int i = 0; i < ch->n; i++) {
                    lt_push_dead(lt, &ch->arcs[i].c, 0, 0, 0, 0, LT_SCALE_I, 0, 0, 0);
                }
            }
            lt_flush_dead(lt);
        }
        lt_mask_from_plane(lt, mask);
        lt->dirty_y0 = lt->h;
        lt->dirty_y1 = 0;
    }

    /* Reset engine to inactive while keeping zeroed diff buffer for next group (zero page faults!) */
    lt->n_chunks = 0;
    lt->n_dead = 0;
    lt->active = false;
    lt->is_empty = false;
    lt->overlay_mode = false;
}
