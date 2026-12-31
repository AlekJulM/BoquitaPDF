/* Included by pgb_rast.c. Hairlines whose lengths add up to more than can be painted as they come: what do they cover?
 *
 * The strokes of two lines of width w that cross at an angle t share w * w / sin(t) of a pixel, which is nothing for a w this small,
 * unless they go along each other. So the page is cut into cells of a few pixels, and in each one every line is compared with those
 * before it that go nearly its way: to the sum goes what they leave uncovered of its width, along it. */

enum { HAIR_CELL = 4, HAIR_BAND = 64, HAIR_ACROSS = HAIR_CELL * HAIR_CELL };
#define HAIR_ENDS 0.008                /* of a pixel: what all the ends that do not count may be */
#define HAIR_CROSS 0.003f              /* of a pixel: what two lines may share without being looked at */
#define HAIR_STRIP 0.0125f             /* of a pixel: a line goes to one side or the other of a pixel's edge in strips this wide at most */
#define HAIR_FINE 0.003f               /* the same, if it goes along the edge */
#define HAIR_SHORT 32.0                /* widths; in a shorter line the ends count */
#define HAIR_THINNEST (1.0 / 512.0)    /* so that no sum overflows */
#define HAIR_PAIRS ((uint64_t)1 << 29) /* that are compared at most */

typedef struct hair_line { uint32_t from, to; } hair_line; /* points of the path */

/* The part of a line that is in a cell: s * (ux, uy) + rho * (uy, -ux) from its middle, for s from s0 to s1 */
typedef struct hair_piece { float ux, uy, rho, s0, s1; uint32_t cell, line; } hair_piece; /* line: twice which one, and 1 if it goes from s1 to s0 */

typedef struct hair_kept { float *ux, *uy, *rho, *s0, *s1; uint32_t *line; uint8_t *hit; void *mem; size_t n, cap; } hair_kept;

typedef struct hair_check {
    const hair_ctx *h;
    const hair_line *lines;
    const size_t *first; /* those of each band */
    float same;          /* two lines are one if they are this near */
    float along;         /* sine of the angle under which two lines are compared */
    int strips, fine;
    atomic_ullong pairs;
    atomic_int doubt;
} hair_check;

static bool hair_kept_room(hair_kept *k, size_t more) {
    if (k->n + more <= k->cap) return true;
    const size_t cap = ((k->n + more) * 2u + 63u) & ~(size_t)63u;
    float *const m = (float *)malloc(cap * (5u * sizeof(float) + sizeof(uint32_t) + 1u));
    if (!m) return false;
    float *const to[5] = { m, m + cap, m + 2u * cap, m + 3u * cap, m + 4u * cap };
    float *const was[5] = { k->ux, k->uy, k->rho, k->s0, k->s1 };
    uint32_t *const line = (uint32_t *)(m + 5u * cap);
    for (int i = 0; i < 5 && k->n; i++) memcpy(to[i], was[i], k->n * sizeof(float));
    if (k->n) memcpy(line, k->line, k->n * sizeof(*line));
    free(k->mem);
    k->mem = m;
    k->ux = to[0]; k->uy = to[1]; k->rho = to[2]; k->s0 = to[3]; k->s1 = to[4];
    k->line = line;
    k->hit = (uint8_t *)(line + cap);
    k->cap = cap;
    return true;
}

/* Which of those that are kept go the way of p, and near enough to share something within the cell */
static size_t hair_near(const hair_kept *restrict k, const hair_piece *p, float width, float most) {
    const float reach = 0.7072f * (float)HAIR_CELL, ux = p->ux, uy = p->uy, rho = p->rho, mid = 0.5f * (p->s0 + p->s1), half = 0.5f * (p->s1 - p->s0);
    const float *restrict const kx = k->ux, *restrict const ky = k->uy, *restrict const kr = k->rho;
    const float *restrict const k0 = k->s0, *restrict const k1 = k->s1;
    uint8_t *restrict const hit = k->hit;
    const size_t n = k->n;
    int any = 0;
    for (size_t i = 0; i < n; i++) {
        const float across = fabsf(ux * ky[i] - uy * kx[i]), along = ux * kx[i] + uy * ky[i];
        const float apart = fabsf(rho - (along < 0.0f ? -kr[i] : kr[i]));
        const float there = 0.5f * (k0[i] + k1[i]), off = fabsf(mid - (along < 0.0f ? -there : there));
        const int h = (across < most) & (apart < width + 1.05f * across * reach) & (off < half + 0.5f * (k1[i] - k0[i]) + 2.1f * across * reach);
        hit[i] = (uint8_t)h;
        any |= h;
    }
    return any ? n : 0;
}

/* Adds `share` of what p has between a and b to the sum, strip by strip */
static void hair_put(const hair_check *c, const hair_piece *p, int cx, int cy, float a, float b, float share) {
    const hair_ctx *const h = c->h;
    const float half = 0.5f * (float)HAIR_CELL, dx = (b - a) * p->ux, dy = (b - a) * p->uy, reach = 0.5f * h->width;
    int strips = c->strips;
    if (fabsf(dx) < 0.05f * fabsf(dy) || fabsf(dy) < 0.05f * fabsf(dx)) {
        const bool flat = fabsf(dy) < fabsf(dx);
        const float at = flat ? a * p->uy - p->rho * p->ux : a * p->ux + p->rho * p->uy, to = at + (flat ? dy : dx);
        if (floorf(PGB_MIN(at, to) - reach) != floorf(PGB_MAX(at, to) + reach)) strips = c->fine;
    }
    const float each = share / (float)strips;
    const float ix = dx != 0.0f ? 1.0f / dx : 0.0f, iy = dy != 0.0f ? 1.0f / dy : 0.0f;
    for (int s = 0; s < strips; s++) {
        const float rho = p->rho + (((float)s + 0.5f) / (float)strips - 0.5f) * h->width;
        const float x0 = half + a * p->ux + rho * p->uy, y0 = half + a * p->uy - rho * p->ux;
        float t[2 * HAIR_CELL + 4]; /* where it goes from a pixel to another */
        int n = 0;
        t[n++] = 0.0f;
        for (int i = 0; i <= HAIR_CELL; i++) {
            const float u = ((float)i - x0) * ix, v = ((float)i - y0) * iy;
            if (u > 0.0f && u < 1.0f) t[n++] = u;
            if (v > 0.0f && v < 1.0f) t[n++] = v;
        }
        if (n > 2) for (int i = 2; i < n; i++) {
            const float v = t[i];
            int j = i;
            for (; j > 1 && t[j - 1] > v; j--) t[j] = t[j - 1];
            t[j] = v;
        }
        t[n++] = 1.0f;
        for (int i = 0; i + 1 < n; i++) {
            const float mid = 0.5f * (t[i] + t[i + 1]), len = (t[i + 1] - t[i]) * (b - a) * each;
            const int x = (int)floorf(x0 + mid * dx), y = (int)floorf(y0 + mid * dy), px = cx + x, py = cy + y;
            if (px < 0 || py < 0 || px >= h->surf->w || py >= h->rows || !(len > 0.0f)) continue;
            uint32_t *const at = h->len + (size_t)py * (size_t)h->surf->w + (size_t)px;
            const uint32_t v = (uint32_t)(len * HAIR_ONE + 0.5f);
            const int row = py & (HAIR_BAND - 1);
            if (row == 0 || row == HAIR_BAND - 1) __atomic_fetch_add(at, v, __ATOMIC_RELAXED); /* a strip can be in the next band */
            else                                  *at += v;
        }
    }
}

/* How much of a width w two lines share between a and b, as a mean, if they go from `da` apart to `db` */
static float hair_shared(float da, float db, float w) {
    const float lo = PGB_MIN(da, db), hi = PGB_MAX(da, db);
    if (hi - lo < 1e-3f * w) return PGB_MAX(0.0f, 1.0f - fabsf(0.5f * (lo + hi)) / w);
    const float a = pgb_clampf(lo, -w, w), b = pgb_clampf(hi, -w, w);
    const float up = PGB_MIN(b, 0.0f) - PGB_MIN(a, 0.0f), down = PGB_MAX(b, 0.0f) - PGB_MAX(a, 0.0f); /* before the middle, and after */
    const float area = up * (w + 0.5f * (PGB_MIN(a, 0.0f) + PGB_MIN(b, 0.0f))) + down * (w - 0.5f * (PGB_MAX(a, 0.0f) + PGB_MAX(b, 0.0f)));
    return area / (w * (hi - lo));
}

/* Is one the continuation of the other, going on more or less the same way? The little they share inside the turn is what the
 * join adds outside of it */
static inline bool hair_goes_on(const hair_check *c, uint32_t a, uint32_t b, bool back) {
    const hair_line p = c->lines[a >> 1], q = c->lines[b >> 1];
    return (p.from == q.to || p.to == q.from) && (((a ^ b) & 1u) != 0) == back;
}

/* A line that covers part of the width of another between a and b: how far across it is at a, and what it moves from there */
typedef struct hair_side { float a, b, off, slope; } hair_side;

/* Adds what `n` lines leave uncovered of p between a and b */
static void hair_put_rest(const hair_check *c, const hair_piece *p, int cx, int cy, float a, float b, const hair_side *side, int n) {
    enum { STEPS = 8 };
    const float w = c->h->width;
    while (a < b) {
        float to = b; /* no line begins or ends before it */
        for (int i = 0; i < n; i++) {
            if (side[i].a > a && side[i].a < to) to = side[i].a;
            if (side[i].b > a && side[i].b < to) to = side[i].b;
        }
        int one = -1, those = 0;
        for (int i = 0; i < n; i++) if (side[i].a <= a && side[i].b >= to) { one = i; those++; }
        if (those == 0) {
            hair_put(c, p, cx, cy, a, to, 1.0f);
        } else if (those == 1) {
            const hair_side *const s = &side[one];
            hair_put(c, p, cx, cy, a, to, 1.0f - hair_shared(s->off + (a - s->a) * s->slope, s->off + (to - s->a) * s->slope, w));
        } else { /* all are as wide, so only the nearest one of each side counts */
            const float step = (to - a) / (float)STEPS;
            for (int k = 0; k < STEPS; k++) {
                const float at = a + ((float)k + 0.5f) * step;
                float below = w, above = w;
                for (int i = 0; i < n; i++) {
                    if (!(side[i].a <= a && side[i].b >= to)) continue;
                    const float off = side[i].off + (at - side[i].a) * side[i].slope;
                    if (off < 0.0f) below = PGB_MIN(below, -off); else above = PGB_MIN(above, off);
                }
                const float rest = below + above - w;
                if (rest > 0.0f) hair_put(c, p, cx, cy, a + (float)k * step, a + (float)(k + 1) * step, PGB_MIN(rest / w, 1.0f));
            }
        }
        a = to;
    }
}

/* The lines of a cell, in the order of the path. False if there are too many */
static bool hair_cell(const hair_check *c, hair_kept *k, const hair_piece *v, size_t n, int cx, int cy) {
    enum { PARTS = 32, SIDES = 64 };
    const float w = c->h->width;
    float total = 0.0f;
    size_t met = 0, most = 16u * n + 1024u; /* lines along others; with more, the outlines cost less */
    k->n = 0;
    for (size_t i = 0; i < n; i++) {
        const hair_piece *const p = &v[i];
        if (total * w > (float)(HAIR_ACROSS * HAIR_FULL)) return false; /* some pixel has too much */
        float from[PARTS] = { p->s0 }, to[PARTS] = { p->s1 }; /* what is left of it */
        hair_side side[SIDES];
        int parts = 1, sides = 0;
        const size_t m = hair_near(k, p, w, c->along);
        for (size_t j = 0; j < m && parts > 0; j++) {
            if (!k->hit[j]) continue;
            const bool back = p->ux * k->ux[j] + p->uy * k->uy[j] < 0.0f;
            const float ux = back ? -k->ux[j] : k->ux[j], uy = back ? -k->uy[j] : k->uy[j], rho = back ? -k->rho[j] : k->rho[j];
            const float t0 = back ? -k->s1[j] : k->s0[j], t1 = back ? -k->s0[j] : k->s1[j];
            const float across = p->ux * uy - p->uy * ux, along = p->ux * ux + p->uy * uy;
            const float a = PGB_MAX(p->s0, t0 * along + rho * across), b = PGB_MIN(p->s1, t1 * along + rho * across);
            if (!(b > a) || hair_goes_on(c, p->line, k->line[j], back)) continue;
            const float da = rho * along - (a - rho * across) / along * across - p->rho;
            const float db = rho * along - (b - rho * across) / along * across - p->rho, slope = (db - da) / (b - a);
            if (PGB_MAX(fabsf(da), fabsf(db)) > c->same) {
                if (b - a <= 0.5f * w) continue; /* they touch */
                float ga = a, gb = b; /* where they share something */
                if (slope != 0.0f) {
                    const float ra = a + (-w - da) / slope, rb = a + (w - da) / slope;
                    ga = PGB_MAX(ga, PGB_MIN(ra, rb));
                    gb = PGB_MIN(gb, PGB_MAX(ra, rb));
                } else if (fabsf(da) >= w) {
                    continue;
                }
                if (!(gb > ga)) continue;
                if (sides == SIDES || ++met > most) return false;
                side[sides++] = (hair_side){ ga, gb, da + (ga - a) * slope, slope };
                continue;
            }
            for (int q = 0; q < parts; q++) { /* it is the same line there */
                const float pa = PGB_MAX(from[q], a), pb = PGB_MIN(to[q], b), end = to[q];
                if (!(pb > pa)) continue;
                to[q] = pa;
                if (end > pb) {
                    if (parts == PARTS) return false;
                    from[parts] = pb;
                    to[parts++] = end;
                }
                if (to[q] <= from[q]) {
                    parts--;
                    from[q] = from[parts];
                    to[q] = to[parts];
                    q--;
                }
            }
        }
        if (!hair_kept_room(k, (size_t)parts)) return false;
        for (int q = 0; q < parts; q++) {
            if (!(to[q] > from[q])) continue;
            hair_put_rest(c, p, cx, cy, from[q], to[q], side, sides);
            total += to[q] - from[q];
            const size_t at = k->n++;
            k->ux[at] = p->ux; k->uy[at] = p->uy; k->rho[at] = p->rho; k->s0[at] = from[q]; k->s1[at] = to[q]; k->line[at] = p->line;
        }
    }
    return true;
}

typedef struct hair_pieces { hair_piece *v; size_t n, cap; } hair_pieces;

/* Cuts a line by the cells of a band whose first row is y0 */
static bool hair_cut(hair_pieces *out, uint32_t line, double ax, double ay, double bx, double by, int y0, int cols, int rows) {
    const double dx = bx - ax, dy = by - ay, l = sqrt(dx * dx + dy * dy);
    if (!(l > 0.0) || !isfinite(l)) return true;
    const double side = (double)HAIR_CELL, p[4] = { -dx, dx, -dy, dy };
    const double q[4] = { ax, cols * side - ax, ay - y0, y0 + rows * side - ay };
    double t = 0.0, end = 1.0;
    for (int i = 0; i < 4; i++) {
        if (p[i] == 0.0) { if (q[i] < 0.0) return true; }
        else if (p[i] < 0.0) t = PGB_MAX(t, q[i] / p[i]);
        else end = PGB_MIN(end, q[i] / p[i]);
    }
    if (!(t < end)) return true;
    const double turn = dy < 0.0 || (dy == 0.0 && dx < 0.0) ? -1.0 : 1.0, ux = turn * dx / l, uy = turn * dy / l;
    const int sx = dx > 0.0 ? 1 : -1, sy = dy > 0.0 ? 1 : -1;
    const double in = 0.5 * PGB_MIN(end - t, 1e-6); /* a little further on, so as to be in the cell and not on its side */
    int cx = PGB_MIN(PGB_MAX((int)((ax + (t + in) * dx) / side), 0), cols - 1), cy = PGB_MIN(PGB_MAX((int)((ay + (t + in) * dy - y0) / side), 0), rows - 1);
    while (t < end && cx >= 0 && cx < cols && cy >= 0 && cy < rows) {
        const double tx = dx != 0.0 ? ((cx + (sx > 0)) * side - ax) / dx : 2.0, ty = dy != 0.0 ? (y0 + (cy + (sy > 0)) * side - ay) / dy : 2.0;
        const double to = PGB_MAX(t, PGB_MIN(end, PGB_MIN(tx, ty)));
        if (to > t) {
            if (out->n == out->cap) {
                const size_t cap = out->cap * 2u + 1024u;
                hair_piece *const v = (hair_piece *)realloc(out->v, cap * sizeof(*v));
                if (!v) return false;
                out->v = v;
                out->cap = cap;
            }
            const double mx = ax - (cx + 0.5) * side, my = ay - (y0 + (cy + 0.5) * side); /* from the middle of the cell */
            const double s = mx * ux + my * uy, a = s + turn * t * l, b = s + turn * to * l;
            out->v[out->n++] = (hair_piece){ (float)ux, (float)uy, (float)(mx * uy - my * ux), (float)PGB_MIN(a, b), (float)PGB_MAX(a, b),
                                             (uint32_t)cy * (uint32_t)cols + (uint32_t)cx, line * 2u + (turn < 0.0) };
        }
        t = to;
        if (tx < ty) cx += sx; else cy += sy;
    }
    return true;
}

static void hair_check_task(int band, int wid, void *v) {
    (void)wid;
    hair_check *const c = (hair_check *)v;
    const hair_ctx *const h = c->h;
    const pgb_pt *const pt = h->path->pts;
    if (atomic_load_explicit(&c->doubt, memory_order_relaxed) || c->first[band] == c->first[band + 1]) return;
    const int y0 = band * HAIR_BAND, rows = (PGB_MIN(HAIR_BAND, h->rows - y0) + HAIR_CELL - 1) / HAIR_CELL, cols = (h->surf->w + HAIR_CELL - 1) / HAIR_CELL;
    const size_t cells = (size_t)rows * (size_t)cols;
    hair_pieces in = {0};
    hair_kept kept = {0};
    uint32_t *const at = (uint32_t *)calloc(cells + 1u, sizeof(uint32_t));
    hair_piece *by_cell = NULL;
    bool ok = at != NULL;
    for (size_t i = c->first[band]; ok && i < c->first[band + 1]; i++) {
        const pgb_pt a = pt[c->lines[i].from], b = pt[c->lines[i].to];
        ok = hair_cut(&in, (uint32_t)i, (double)h->ma * a.x + (double)h->mc * a.y + h->me, (double)h->mb * a.x + (double)h->md * a.y + h->mf,
                      (double)h->ma * b.x + (double)h->mc * b.y + h->me, (double)h->mb * b.x + (double)h->md * b.y + h->mf, y0, cols, rows);
    }
    if (ok && in.n > 0) ok = in.n < UINT32_MAX && (by_cell = (hair_piece *)malloc(in.n * sizeof(*by_cell))) != NULL;
    uint64_t pairs = 0;
    for (size_t i = 0; ok && i < in.n; i++) pairs += at[in.v[i].cell + 1u]++;
    ok = ok && atomic_fetch_add_explicit(&c->pairs, pairs, memory_order_relaxed) + pairs <= HAIR_PAIRS;
    if (ok) {
        for (size_t i = 0; i < cells; i++) at[i + 1u] += at[i];
        for (size_t i = 0; i < in.n; i++) by_cell[at[in.v[i].cell]++] = in.v[i];
        for (size_t i = cells; i > 0; i--) at[i] = at[i - 1u]; /* where each one starts again */
        at[0] = 0;
    }
    for (size_t i = 0; ok && i < cells; i++) {
        const size_t n = at[i + 1u] - at[i];
        if (n > 0) ok = hair_cell(c, &kept, by_cell + at[i], n, (int)(i % (size_t)cols) * HAIR_CELL, y0 + (int)(i / (size_t)cols) * HAIR_CELL);
    }
    if (!ok) atomic_store_explicit(&c->doubt, 1, memory_order_relaxed);
    free(in.v);
    free(by_cell);
    free(at);
    free(kept.mem);
}

/* Makes the sum again with what the lines cover, each part once. False if it cannot */
static bool hair_once(const hair_ctx *h, int nthreads) {
    enum { MOST = 1 << 24 }; /* with what a line is in several bands, twice their number still fits */
    const pgb_path *const path = h->path;
    const int bands = (h->rows + HAIR_BAND - 1) / HAIR_BAND;
    if (path->pts_len > MOST || h->width < HAIR_THINNEST) return false;
    size_t *const first = (size_t *)calloc((size_t)bands + 2u, sizeof(size_t));
    hair_line *lines = NULL;
    double far = 0.0, brief = 0.0; /* the farthest coordinate, and how many lines are so short that their ends count */
    bool ok = first != NULL;
    for (int pass = 0; ok && pass < 2; pass++) {
        for (size_t si = 0; si < path->subs_len; si++) {
            const pgb_subpath *const sp = &path->subs[si];
            if (sp->count == 0) continue;
            const pgb_pt *const p = path->pts + sp->start;
            uint32_t k = sp->closed ? 0 : 1, prev = sp->closed ? sp->count - 1 : 0;
            float x0 = h->ma * p[prev].x + h->mc * p[prev].y + h->me, y0 = h->mb * p[prev].x + h->md * p[prev].y + h->mf, l = 0.0f;
            for (; k < sp->count; prev = k++) {
                const float x1 = h->ma * p[k].x + h->mc * p[k].y + h->me, y1 = h->mb * p[k].x + h->md * p[k].y + h->mf;
                const float top = PGB_MIN(y0, y1), bottom = PGB_MAX(y0, y1);
                l += fabsf(x1 - x0) + fabsf(y1 - y0);
                if (pass == 0) far = fmax(far, fmax(fabs((double)p[k].x), fabs((double)p[k].y)));
                if (bottom >= 0.0f && top <= (float)h->rows) {
                    const int a = (int)PGB_MAX(top, 0.0f) / HAIR_BAND, b = PGB_MIN((int)PGB_MIN(bottom, (float)h->rows) / HAIR_BAND, bands - 1);
                    for (int i = a; i <= b; i++) {
                        if (pass == 0) first[i + 2]++;
                        else           lines[first[i + 1]++] = (hair_line){ sp->start + prev, sp->start + k };
                    }
                }
                x0 = x1;
                y0 = y1;
            }
            if (pass > 0) continue;
            /* What a line without caps covers is its length times its width, however short */
            brief += l < HAIR_SHORT * h->width && !(h->butt && sp->count == 2 && !sp->closed);
        }
        if (pass > 0) break;
        for (int i = 2; i <= bands + 1; i++) first[i] += first[i - 1];
        lines = (hair_line *)malloc((first[bands + 1] + 1u) * sizeof(*lines));
        ok = lines && brief * h->width * h->width <= HAIR_ENDS;
    }
    if (ok) {
        const double unit = far * hypot(hypot(h->ma, h->mb), hypot(h->mc, h->md)) / 8388608.0; /* what a coordinate can be off */
        hair_check c = { .h = h, .lines = lines, .first = first, .same = (float)fmax(h->width / 16.0, 2.0 * unit),
                         .along = PGB_MIN(0.7f, PGB_MAX(0.05f, h->width * h->width / HAIR_CROSS)), .strips = (int)ceilf(h->width / HAIR_STRIP), .fine = (int)ceilf(h->width / HAIR_FINE) };
        ok = c.same < 0.5f * h->width;
        if (ok) memset(h->len, 0, (size_t)h->surf->w * (size_t)h->rows * sizeof(*h->len));
        if (ok) pgb_parallel_for_work(bands, nthreads, (uint64_t)first[bands] * 400u, hair_check_task, &c);
        ok = ok && !atomic_load(&c.doubt);
    }
    free(first);
    free(lines);
    return ok;
}
