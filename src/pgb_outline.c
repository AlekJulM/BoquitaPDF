#include "pgb_internal.h"

/* Outlines of glyphs, each with no more vertices than its size on the page asks for.
 *
 * What a pixel is covered changes, when an outline is replaced by another, by no more than the area between the two in
 * that pixel. So a curve becomes chords that leave as much area on one side as on the other, and then edges are fused, two
 * into the lines on their sides, in the only way that keeps the area. Each vertex left answers for all the area moved
 * around it, against the true curve. That area is of the outline: a matrix multiplies it by its determinant, whatever it
 * stretches, and an outline serves at any place, in any direction. */

/* Area that may change sides around a vertex, in pixels */
#define MOVED_PX 0.004
/* A curve is first split so that each piece moves this part of it */
#define FIRST_PART 0.2
/* Size k is for determinants up to 2^(k / 2 + LOWEST) */
enum { LOWEST = -30 };

int pgb_size_of(double det) {
    int e;
    det = fabs(det);
    if (!(det > 0.0) || !isfinite(det)) return -1;
    const double m = frexp(det, &e); /* det = m * 2^e, 0.5 <= m < 1 */
    const int k = 2 * (e - LOWEST) - (m <= 0.7071);
    return k < 0 ? 0 : k < PGB_SIZES ? k : -1;
}

typedef struct vertex { double x, y, moved; } vertex; /* moved: area around it that has changed sides so far */

typedef struct vertex_list { vertex *v; size_t n, cap; vertex few[512]; } vertex_list;

static inline void vertex_add(vertex_list *l, double x, double y, double moved) {
    if (PGB_UNLIKELY(l->n == l->cap)) {
        vertex *w = (vertex *)malloc(l->cap * 2u * sizeof(vertex));
        if (!w) return;
        memcpy(w, l->v, l->n * sizeof(vertex));
        if (l->v != l->few) free(l->v);
        l->v = w;
        l->cap *= 2u;
    }
    l->v[l->n++] = (vertex){ x, y, moved };
}

/* Pieces for a curve whose direction turns `turn` (derivatives multiplied, at most) not to move more than `most` in each:
 * two chords that enclose as much as a parabola move 0.0988 of its height by its chord */
static inline int pieces_for(double turn, double most) {
    const double n = ceil(cbrt(0.01235 * turn / most));
    return n >= 1.0 ? (n < 128.0 ? (int)n : 128) : 1; /* none if it is not a number */
}

/* The last vertex is where the curve starts */
static void add_quadratic(vertex_list *l, double qx, double qy, double x2, double y2, double most) {
    const double x0 = l->v[l->n - 1].x, y0 = l->v[l->n - 1].y;
    const double ax = qx - x0, ay = qy - y0, cx = x2 - qx, cy = y2 - qy, turn = 4.0 * fabs(ax * cy - ay * cx);
    const int n = pieces_for(turn, most);
    const double h = 1.0 / n, each = 0.01235 * turn * h * h * h, ddx = cx - ax, ddy = cy - ay;
    double px = x0, py = y0;
    for (int i = 0; i < n; i++) {
        const double t = i * h, u = t + h;
        const double ex = i + 1 < n ? x0 + u * (2.0 * ax + u * ddx) : x2, ey = i + 1 < n ? y0 + u * (2.0 * ay + u * ddy) : y2;
        const double kx = px + h * (ax + t * ddx), ky = py + h * (ay + t * ddy); /* where its tangents meet */
        vertex_add(l, (px + ex) * (1.0 / 6.0) + kx * (2.0 / 3.0), (py + ey) * (1.0 / 6.0) + ky * (2.0 / 3.0), each);
        vertex_add(l, ex, ey, 0.0);
        px = ex; py = ey;
    }
}

static void add_cubic(vertex_list *l, double x1, double y1, double x2, double y2, double x3, double y3, double most) {
    const double x0 = l->v[l->n - 1].x, y0 = l->v[l->n - 1].y;
    const double ax = x1 - x0, ay = y1 - y0, bx = x2 - x1, by = y2 - y1, cx = x3 - x2, cy = y3 - y2;
    const double ab = fabs(ax * by - ay * bx), ac = fabs(ax * cy - ay * cx), bc = fabs(bx * cy - by * cx);
    const double turn = 18.0 * PGB_MAX(PGB_MAX(ab, bc), 0.5 * ac);
    const int n = pieces_for(turn, most);
    const double h = 1.0 / n, each = 0.01235 * turn * h * h * h;
    double px = x0, py = y0, dx = ax * h, dy = ay * h; /* a third of the derivative, by h */
    for (int i = 1; i <= n; i++) {
        double ex = x3, ey = y3, fx = cx * h, fy = cy * h;
        if (i < n) {
            const double t = i * h, s = 1.0 - t, s2 = s * s, st2 = 2.0 * s * t, t2 = t * t;
            fx = (s2 * ax + st2 * bx + t2 * cx) * h;
            fy = (s2 * ay + st2 * by + t2 * cy) * h;
            const double k1 = 3.0 * s2 * t, k2 = 3.0 * s * t2, k3 = t2 * t;
            ex = x0 + k1 * ax + k2 * (x2 - x0) + k3 * (x3 - x0);
            ey = y0 + k1 * ay + k2 * (y2 - y0) + k3 * (y3 - y0);
        }
        /* From its first end: control points (dx, dy) and (gx, gy), and the last one (wx, wy) */
        const double wx = ex - px, wy = ey - py, gx = wx - fx, gy = wy - fy;
        const double area2 = 0.3 * ((dx * gy - dy * gx) + (dx * wy - dy * wx) + 2.0 * (gx * wy - gy * wx));
        const double mx = 0.375 * (dx + gx - wx), my = 0.375 * (dy + gy - wy); /* from the middle of the chord to that of the curve */
        const double tall2 = mx * wy - my * wx;
        double k = tall2 != 0.0 ? area2 / tall2 : 0.0, moved = each;
        if (!(k > 0.5 && k < 2.0)) { /* it goes from one side to the other, or back to where it starts */
            k = 1.0;
            moved += 0.5 * fabs(area2 - tall2);
        }
        if (moved > each || fabs(area2) > 1e-3 * most) vertex_add(l, px + 0.5 * wx + k * mx, py + 0.5 * wy + k * my, moved);
        vertex_add(l, ex, ey, 0.0);
        px = ex; py = ey; dx = fx; dy = fy;
    }
}

/* The vertex that may stand for b and c, between a and d: on line ab or on line cd, and with it the area is the same.
 * Returns what area changes sides */
static inline double fuse(const vertex *a, const vertex *b, const vertex *c, const vertex *d, double *x, double *y) {
    const double ux = d->x - a->x, uy = d->y - a->y;
    const double bx = b->x - a->x, by = b->y - a->y, cx = c->x - a->x, cy = c->y - a->y;
    const double hb = bx * uy - by * ux, hc = cx * uy - cy * ux, all = (bx * cy - by * cx) + hc;
    const bool on_ab = fabs(hb) >= fabs(hc);
    const double k = all / (on_ab ? hb : hc);
    if (!(k > 0.0 && k < 3.0)) { /* all four in a line, or nearly */
        if (hb != 0.0 || hc != 0.0) return 1e300;
        *x = b->x; *y = b->y;
        return (cx - bx) * ux + (cy - by) * uy >= 0.0 && bx * ux + by * uy >= 0.0 && (ux - cx) * ux + (uy - cy) * uy >= 0.0 ? 0.0 : 1e300;
    }
    const vertex *near = on_ab ? b : c, *far = on_ab ? c : b, *end = on_ab ? d : a;
    const double ox = on_ab ? a->x : d->x, oy = on_ab ? a->y : d->y;
    const double ex = ox + k * (near->x - ox), ey = oy + k * (near->y - oy);
    *x = ex; *y = ey;
    /* The new edge cuts the one that goes: two triangles alike */
    const double vx = end->x - ex, vy = end->y - ey;
    const double dn = fabs((near->x - ex) * vy - (near->y - ey) * vx), df = fabs((far->x - ex) * vy - (far->y - ey) * vx);
    const double tri = fabs((far->x - near->x) * (end->y - near->y) - (far->y - near->y) * (end->x - near->x));
    return dn + df > 0.0 ? tri * df / (dn + df) : 0.0;
}

/* Fuses edges of a closed outline while no vertex has to answer for more than `most` */
static size_t thin(vertex *v, size_t n, double most) {
    size_t gone;
    do { /* after two that fuse, the next edge stays: they go evenly all along */
        size_t out = 1, i = 1;
        while (i + 1 < n && out + (n - i) > 3) {
            const vertex *const b = &v[i], *const c = &v[i + 1], *const d = &v[i + 2 < n ? i + 2 : 0];
            double x = 0.0, y = 0.0, moved = b->moved + c->moved;
            if (moved < most && (moved += fuse(&v[out - 1], b, c, d, &x, &y)) <= most) {
                v[out++] = (vertex){ x, y, moved };
                i += 2;
                if (i < n) v[out++] = v[i++];
            } else {
                v[out++] = v[i++];
            }
        }
        while (i < n) v[out++] = v[i++];
        gone = n - out;
        n = out;
    } while (gone * 32u > n);
    for (int k = 0; k < 2 && n > 3; k++) { /* and the two edges of v[0] */
        const vertex *const b = k ? &v[0] : &v[n - 1], *const c = k ? &v[1] : &v[0];
        double x = 0.0, y = 0.0;
        const double moved = b->moved + c->moved + fuse(k ? &v[n - 1] : &v[n - 2], b, c, k ? &v[2] : &v[1], &x, &y);
        if (!(moved <= most)) continue;
        v[0] = (vertex){ x, y, moved };
        n--;
        if (k) memmove(v + 1, v + 2, (n - 1u) * sizeof(*v));
    }
    return n;
}

/* The pieces of one outline after another */
static void outline_vertices(vertex_list *l, const pgb_outline *c, const pgb_subpath *sp, uint32_t *ctl, double most) {
    const pgb_pt *const q = c->pts;
    const uint32_t end = sp->start + sp->count;
    l->n = 0;
    if (sp->count) vertex_add(l, q[sp->start].x, q[sp->start].y, 0.0);
    for (uint32_t i = sp->start + 1u; i < end;) {
        const uint32_t next = *ctl < c->n_ctl ? c->ctl[*ctl] : UINT32_MAX;
        if ((next >> 1) != i) {
            if (q[i].x != q[i - 1].x || q[i].y != q[i - 1].y) vertex_add(l, q[i].x, q[i].y, 0.0);
            i++;
        } else if (next & 1u) {
            add_quadratic(l, q[i].x, q[i].y, q[i + 1].x, q[i + 1].y, most);
            i += 2; ++*ctl;
        } else {
            add_cubic(l, q[i].x, q[i].y, q[i + 1].x, q[i + 1].y, q[i + 2].x, q[i + 2].y, most);
            i += 3; ++*ctl;
        }
    }
    while (l->n > 1 && l->v[l->n - 1].x == l->v[0].x && l->v[l->n - 1].y == l->v[0].y) l->n--;
}

static pgb_outline *outline_new(size_t n_pts, size_t n_subs, size_t n_ctl) {
    pgb_outline *o = (pgb_outline *)malloc(sizeof(*o) + n_subs * sizeof(pgb_subpath) + n_pts * sizeof(pgb_pt) + n_ctl * sizeof(uint32_t));
    if (!o) return NULL;
    o->n_pts = (uint32_t)n_pts;
    o->n_subs = (uint32_t)n_subs;
    o->n_ctl = (uint32_t)n_ctl;
    o->subs = (pgb_subpath *)(o + 1);
    o->pts = (pgb_pt *)(o->subs + n_subs);
    o->ctl = (uint32_t *)(o->pts + n_pts);
    return o;
}

pgb_outline pgb_outline_of(const pgb_path *p) {
    return (pgb_outline){ p->subs_len ? (uint32_t)p->pts_len : 0u, (uint32_t)p->subs_len, (uint32_t)p->n_ctl, p->pts, p->subs, p->ctl };
}

pgb_outline *pgb_outline_keep(const pgb_path *p) {
    const pgb_outline c = pgb_outline_of(p);
    pgb_outline *o = outline_new(c.n_pts, c.n_subs, c.n_ctl);
    if (!o) return NULL;
    if (c.n_subs) memcpy(o->subs, c.subs, c.n_subs * sizeof(*c.subs));
    if (c.n_pts) memcpy(o->pts, c.pts, c.n_pts * sizeof(*c.pts));
    if (c.n_ctl) memcpy(o->ctl, c.ctl, c.n_ctl * sizeof(*c.ctl));
    return o;
}

pgb_outline *pgb_outline_fit(const pgb_outline *c, int size) {
    enum { FEW = 1024 };
    const double most = MOVED_PX * exp2(-0.5 * size - LOWEST);
    pgb_pt few[FEW], *pts = few;
    size_t n_pts = 0, cap = FEW, n_subs = 0;
    pgb_subpath few_subs[64], *subs = c->n_subs > 64u ? (pgb_subpath *)malloc(c->n_subs * sizeof(*subs)) : few_subs;
    if (!subs) return NULL;
    vertex_list l;
    l.v = l.few;
    l.cap = sizeof(l.few) / sizeof(l.few[0]);
    uint32_t ctl = 0;
    pgb_outline *o = NULL;
    for (uint32_t s = 0; s < c->n_subs; s++) {
        outline_vertices(&l, c, &c->subs[s], &ctl, most * FIRST_PART);
        if (l.n < 3) continue; /* no area */
        const size_t n = thin(l.v, l.n, most);
        if (n_pts + n > cap) {
            cap = (n_pts + n) * 2u;
            pgb_pt *q = (pgb_pt *)malloc(cap * sizeof(*q));
            if (!q) goto done;
            memcpy(q, pts, n_pts * sizeof(*q));
            if (pts != few) free(pts);
            pts = q;
        }
        subs[n_subs++] = (pgb_subpath){ (uint32_t)n_pts, (uint32_t)n, true, 0, 0 };
        for (size_t i = 0; i < n; i++) pts[n_pts++] = (pgb_pt){ (float)l.v[i].x, (float)l.v[i].y };
    }
    o = outline_new(n_pts, n_subs, 0);
    if (o && n_subs) {
        memcpy(o->subs, subs, n_subs * sizeof(*subs));
        memcpy(o->pts, pts, n_pts * sizeof(*pts));
    }
done:
    if (l.v != l.few) free(l.v);
    if (pts != few) free(pts);
    if (subs != few_subs) free(subs);
    return o;
}

const pgb_outline *pgb_outline_publish(pgb_outline_at *at, pgb_outline *mine) {
    pgb_outline *there = NULL;
    if (!mine || atomic_compare_exchange_strong_explicit(at, &there, mine, memory_order_acq_rel, memory_order_acquire)) return mine;
    free(mine);
    return there;
}

const pgb_outline *pgb_shape_at(pgb_shape *s, int size) {
    const pgb_outline *o = atomic_load_explicit(&s->at[size], memory_order_acquire);
    return o || !s->curves ? o : pgb_outline_publish(&s->at[size], pgb_outline_fit(s->curves, size));
}

void pgb_shape_free(pgb_shape *s) {
    if (!s) return;
    free(s->curves);
    for (int i = 0; i < PGB_SIZES; i++) free(atomic_load_explicit(&s->at[i], memory_order_relaxed));
    free(s);
}

void pgb_path_take_shape(pgb_path *p) {
    pgb_path was = *p;
    pgb_path_init(p);
    p->raw_overflow = true;
    p->shape = (pgb_shape *)calloc(1, sizeof(*p->shape));
    if (p->shape) p->shape->curves = pgb_outline_keep(&was);
    size_t ctl = 0;
    for (size_t s = 0; s < was.subs_len; s++) {
        const pgb_subpath *const sp = &was.subs[s];
        const pgb_pt *const q = was.pts;
        for (uint32_t i = sp->start; i < sp->start + sp->count;) {
            const uint32_t next = ctl < was.n_ctl ? was.ctl[ctl] : UINT32_MAX;
            if ((next >> 1) != i) {
                if (i == sp->start) pgb_path_moveto(p, q[i].x, q[i].y);
                else                pgb_path_lineto(p, q[i].x, q[i].y);
                i++;
                continue;
            }
            const pgb_pt a = q[i - 1], b = q[i], c = q[i + 1];
            if (next & 1u) {
                pgb_path_curveto(p, a.x + (2.0 / 3.0) * (b.x - a.x), a.y + (2.0 / 3.0) * (b.y - a.y),
                                 c.x + (2.0 / 3.0) * (b.x - c.x), c.y + (2.0 / 3.0) * (b.y - c.y), c.x, c.y);
            } else {
                pgb_path_curveto(p, b.x, b.y, c.x, c.y, q[i + 2].x, q[i + 2].y);
            }
            i += (next & 1u) ? 2u : 3u;
            ctl++;
        }
        if (sp->closed) pgb_path_close(p);
    }
    pgb_path_free(&was);
}
