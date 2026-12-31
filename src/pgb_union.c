#include "pgb_internal.h"

/* How much of each pixel the shapes of a path cover together, when they cross each other so much that scanlines cost too much or tell too little.
 *
 * An outline is cut wherever it comes back to a point where it has been. That leaves closed loops, and going around them one by one adds
 * up to the same winding. The convex ones that turn the same way fill just their union, whatever the way from each to the next. The others,
 * if they go around no point the other way, add theirs to it: see solid_strips.
 *
 * All of it becomes strips, between two lines. Where they are few, what they cover of each pixel is found without error, going around the
 * outline of their union. Where there are very many, thin and at random, those of about the same direction depend on each other, as they lie
 * side by side or one on another: in a tile of a few pixels, sorted by their slope they are also sorted by where they are, and what they
 * cover is summed exactly. Those of directions apart cross all over the pixel, and what they leave free is multiplied. That only holds at
 * random: what is wide, what shares a side with another and what lies bunched is resolved without error, and each block is checked along
 * a line. If it does not agree there is no answer, and the path is drawn in the other ways. */

enum { TILE = 10, SPAN = 4, BLOCK = TILE * SPAN };
/* A shape no wider than this, in pixels, is as good as a line */
#define THIN_LINE (1.0 / 128.0)
/* Directions go around from -1 to 3, where 4 is half a turn */
#define TURN 4.0

/* broad: PIECE if it is a part of something wider, WIDE if it may cover most of a pixel; end: another strip of the same shape is longer.
 * From v = a + b u to v = c + d u, where lo < u < hi. The page has u along x and v along y, or the other way if turned:
 * the way in which it is longer */
typedef struct strip { double a, b, c, d, lo, hi, key; short turned, broad; int end; } strip;
enum { WIDE = 1, PIECE = 2 };
typedef struct dot { double x, y; } dot;

static inline double least(double a, double b) { return a < b ? a : b; }
static inline double most(double a, double b) { return a > b ? a : b; }

/* Leaves of l..h the part where c + d t >= 0 */
static inline bool keep_where(double c, double d, double *l, double *h, bool on_edge) {
    if (d > 0.0) *l = most(*l, -c / d);
    else if (d < 0.0) *h = least(*h, -c / d);
    else if (c < 0.0 || (c == 0.0 && !on_edge)) return false;
    return *l < *h;
}

/* Mean of max(0, x) while x goes evenly from u to v */
static inline double mean_over(double u, double v) {
    if (u >= 0.0 && v >= 0.0) return (u + v) * 0.5;
    if (u <= 0.0 && v <= 0.0) return 0.0;
    const double m = most(u, v);
    return m * m * 0.5 / fabs(u - v);
}

/* What the pixel at 0, 0 has between two lines, that go from a to b and from c to d across it */
static inline double between(double a, double b, double c, double d) {
    if (a >= 0.0 && b >= 0.0 && c <= 1.0 && d <= 1.0) return ((c - a) + (d - b)) * 0.5;
    return mean_over(c, d) - mean_over(a, b) - mean_over(c - 1.0, d - 1.0) + mean_over(a - 1.0, b - 1.0);
}

static inline double strip_area(const strip *t) {
    return (t->hi - t->lo) * between(t->a + t->b * t->lo, t->a + t->b * t->hi, t->c + t->d * t->lo, t->c + t->d * t->hi);
}

/* ---- One pixel: the strips are given from its corner ---- */

/* 0: it does not touch the pixel; 2: it covers it all */
static int in_pixel(const strip *q, int x, int y, strip *to) {
    const int u = q->turned ? y : x, v = q->turned ? x : y;
    const double lo = most(0.0, q->lo - u), hi = least(1.0, q->hi - u);
    if (!(lo < hi)) return 0;
    const double a = q->b * u + q->a - v, b = q->b, c = q->d * u + q->c - v, d = q->d;
    if (least(a + b * lo, a + b * hi) >= 1.0 || most(c + d * lo, c + d * hi) <= 0.0) return 0;
    if (lo == 0.0 && hi == 1.0 && most(a, a + b) <= 0.0 && least(c, c + d) >= 1.0) return 2;
    *to = (strip){ a, b, c, d, lo, hi, q->key, q->turned, q->broad, q->end };
    return 1;
}

/* Puts g into f if both together are a strip too */
static inline bool strip_join(strip *f, const strip *g) {
    if (f->turned != g->turned || f->lo > 0.0 || g->lo > 0.0 || f->hi < 1.0 || g->hi < 1.0) return false;
    const double a0 = f->a, a1 = f->a + f->b, c0 = f->c, c1 = f->c + f->d;
    const double e0 = g->a, e1 = g->a + g->b, g0 = g->c, g1 = g->c + g->d;
    if (a0 > g0 || a1 > g1 || e0 > c0 || e1 > c1) return false;
    if ((a0 < e0 && a1 > e1) || (a0 > e0 && a1 < e1) || (c0 < g0 && c1 > g1) || (c0 > g0 && c1 < g1)) return false;
    if (a0 > e0 || a1 > e1) { f->a = g->a; f->b = g->b; }
    if (g0 > c0 || g1 > c1) { f->c = g->c; f->d = g->d; }
    return true;
}

/* A strip seen by slices across t: where each slice meets it */
typedef struct sliced {
    double a, b, c, d, lo, hi;
    enum { INSIDE, ALONG, ALONG_PART, ACROSS } how; /* inside: it does not leave the pixel by the sides */
} sliced;
typedef struct span { double l, h; int of, next; } span;

static inline sliced slice_along(double a, double b, double c, double d, double lo, double hi) {
    const bool in = least(a, a + b) >= lo && most(c, c + d) <= hi && most(a, a + b) <= hi && least(c, c + d) >= lo;
    return (sliced){ a, b, c, d, lo, hi, in ? INSIDE : ALONG };
}

static inline sliced slice_way(const strip *q, bool turned) {
    if ((bool)q->turned == turned && !(q->lo > 0.0) && !(q->hi < 1.0)) return slice_along(q->a, q->b, q->c, q->d, 0.0, 1.0);
    if ((bool)q->turned == turned) return (sliced){ q->a, q->b, q->c, q->d, q->lo, q->hi, ALONG_PART };
    if (q->b > 0.125 && q->d > 0.125) return slice_along(-q->c / q->d, 1.0 / q->d, -q->a / q->b, 1.0 / q->b, q->lo, q->hi);
    if (q->b < -0.125 && q->d < -0.125) return slice_along(-q->a / q->b, 1.0 / q->b, -q->c / q->d, 1.0 / q->d, q->lo, q->hi);
    return (sliced){ q->a, q->b, q->c, q->d, q->lo, q->hi, ACROSS };
}

/* Mean of a + b t kept within l..h, for t in 0..1 */
static inline double mean_within(double a, double b, double l, double h) {
    const double v = a + b;
    if (a >= l && a <= h && v >= l && v <= h) return a + 0.5 * b;
    if (a <= l && v <= l) return l;
    if (a >= h && v >= h) return h;
    return l + mean_over(a - l, v - l) - mean_over(a - h, v - h);
}

/* An interval as long as what the strip covers of the slice from l on, and about where it is */
static inline bool slice_span(const sliced *p, double l, double step, double *lo, double *hi) {
    const double h = l + step;
    if (p->how == INSIDE) {
        const double m = l + 0.5 * step;
        *lo = p->a + p->b * m;
        *hi = p->c + p->d * m;
    } else if (p->how == ALONG) {
        *lo = mean_within(p->a + l * p->b, step * p->b, p->lo, p->hi);
        *hi = mean_within(p->c + l * p->d, step * p->d, p->lo, p->hi);
    } else if (p->how == ALONG_PART) {
        const double from = most(l, p->lo), to = least(h, p->hi);
        if (!(from < to)) return false;
        const double u = mean_within(p->a + p->b * from, (to - from) * p->b, 0.0, 1.0), v = mean_within(p->c + p->d * from, (to - from) * p->d, 0.0, 1.0);
        const double less = 0.5 * (1.0 - (to - from) / step) * (v - u);
        *lo = u + less;
        *hi = v - less;
    } else {
        const double a = p->a + p->b * p->lo, b = p->a + p->b * p->hi, c = p->c + p->d * p->lo, d = p->c + p->d * p->hi;
        double w = (p->hi - p->lo) * (mean_over(c - l, d - l) - mean_over(a - l, b - l) - mean_over(c - h, d - h) + mean_over(a - h, b - h)) / step;
        if (!(w > 0.0)) return false;
        const double t = (l + h) * 0.5;
        double u = p->lo, v = p->hi;
        if (!keep_where(t - p->a, -p->b, &u, &v, true) || !keep_where(p->c - t, p->d, &u, &v, true)) u = v = (p->lo + p->hi) * 0.5;
        w = least(w, p->hi - p->lo);
        *lo = most(p->lo, least(p->hi - w, 0.5 * (u + v - w)));
        *hi = *lo + w;
    }
    return *hi > *lo;
}

typedef struct tile_room { /* of each thread */
    strip *pieces;
    sliced *sliced;
    span *spans;
    int *heads;
    uint32_t *ids, *split, *lists;
    float *fine;
    bool failed;
} tile_room;

/* Part of an edge x + dx t, y + dy t of a strip or of the pixel; sign: on which side the inside is */
typedef struct edge { double x, y, dx, dy; int sign; } edge;

static inline edge edge_turned(edge p) { return (edge){ p.y, p.x, p.dy, p.dx, -p.sign }; }

/* Where an edge runs along that of another strip, only one of them counts: that of the first. One of the pixel (i < 0) does not count
 * outside of the strip */
static inline bool edge_yields(edge p, double a, double b, int i, int j) {
    const bool same = p.sign * (p.dx * b - p.dy * a) > 0.0;
    return i < 0 ? same : !same || j < i;
}

/* Leaves of l..h the part of edge p, of strip i, that is within strip j */
static inline bool edge_within(edge p, const strip *s, int j, int i, double *l, double *h) {
    if (!keep_where(p.y - (s->a + s->b * p.x), p.dy - s->b * p.dx, l, h, edge_yields(p, -s->b, 1.0, i, j))) return false;
    if (!keep_where(s->c + s->d * p.x - p.y, s->d * p.dx - p.dy, l, h, edge_yields(p, s->d, -1.0, i, j))) return false;
    if (s->lo > 0.0 && !keep_where(p.x - s->lo, p.dx, l, h, edge_yields(p, 1.0, 0.0, i, j))) return false;
    return !(s->hi < 1.0) || keep_where(s->hi - p.x, -p.dx, l, h, edge_yields(p, -1.0, 0.0, i, j));
}

enum { EXACT_MOST = 256 };

/* Twice what an edge adds to the area of the union: the part of it that no other strip covers; or if it is of the pixel, that some do */
static double edge_adds(edge p, double l, double h, int i, const strip *r, int n) {
    if (!(l < h)) return 0.0;
    if (i >= 0 && !(keep_where(p.x, p.dx, &l, &h, false) && keep_where(1.0 - p.x, -p.dx, &l, &h, false) &&
                    keep_where(p.y, p.dy, &l, &h, false) && keep_where(1.0 - p.y, -p.dy, &l, &h, false))) return 0.0;
    const double weight = p.sign * (p.x * p.dy - p.y * p.dx);
    if (weight == 0.0) return 0.0;
    const edge q = edge_turned(p);
    double from[EXACT_MOST], to[EXACT_MOST], covered = 0.0, top = l;
    int m = 0;
    for (int j = 0; j < n; j++) {
        double a = l, b = h;
        if (j == i || !edge_within(r[j].turned ? q : p, &r[j], j, i, &a, &b)) continue;
        if (a == l && b == h) return i < 0 ? weight * (h - l) : 0.0;
        int k = m++;
        while (k && from[k - 1] > a) { from[k] = from[k - 1]; to[k] = to[k - 1]; k--; }
        from[k] = a;
        to[k] = b;
    }
    for (int k = 0; k < m; k++) {
        covered += most(0.0, to[k] - most(top, from[k]));
        top = most(top, to[k]);
    }
    return weight * (i < 0 ? covered : most(0.0, (h - l) - covered));
}

/* The same as below without error, going around the outline of what they cover. The two sides of the pixel that meet at 0, 0 add nothing */
static double pixel_union_exact(const strip *r, int n) {
    double twice = edge_adds((edge){ 1.0, 0.0, 0.0, 1.0, 1 }, 0.0, 1.0, -1, r, n) + edge_adds((edge){ 0.0, 1.0, 1.0, 0.0, -1 }, 0.0, 1.0, -1, r, n);
    for (int i = 0; i < n; i++) {
        const strip *const s = &r[i];
        const edge side[4] = { { 0.0, s->a, 1.0, s->b, 1 }, { 0.0, s->c, 1.0, s->d, -1 }, { s->lo, 0.0, 0.0, 1.0, -1 }, { s->hi, 0.0, 0.0, 1.0, 1 } };
        for (int k = 0; k < 4; k++) {
            if ((k == 2 && !(s->lo > 0.0)) || (k == 3 && !(s->hi < 1.0))) continue;
            const double at = k == 2 ? s->lo : s->hi, l = k < 2 ? s->lo : s->a + at * s->b, h = k < 2 ? s->hi : s->c + at * s->d;
            twice += edge_adds(s->turned ? edge_turned(side[k]) : side[k], l, h, i, r, n);
        }
    }
    return least(1.0, most(0.0, 0.5 * twice));
}

/* What n strips cover of the pixel together */
static double pixel_union(const strip *r, int n, tile_room *w, int slices) {
    if (n <= 1) return n ? strip_area(r) : 0.0;
    double upright = 0.0;
    bool wide = false;
    for (int i = 0; i < n; i++) {
        const strip *q = &r[i];
        const double across = q->c - q->a + (q->d - q->b) * ((q->lo + q->hi) * 0.5);
        upright += (q->turned ? across : -across) * (q->hi - q->lo);
        wide = wide || across > THIN_LINE;
    }
    if (wide && n <= 64) slices *= 4; /* what two of them share where they cross counts */
    if (n <= slices) return pixel_union_exact(r, n);
    for (int i = 0; i < n; i++) w->sliced[i] = slice_way(&r[i], upright > 0.0);
    const double step = 1.0 / slices;
    span *const at = w->spans, *const first = at + n;
    for (int i = 0; i < n; i++) {
        span *const p = &first[i];
        if (!slice_span(&w->sliced[i], 0.0, step, &p->l, &p->h)) p->l = p->h = 0.0;
        p->of = i;
    }
    if (n <= 16) {
        memcpy(at, first, (size_t)n * sizeof(*at));
    } else { /* about sorted */
        const int bins = 2 * n;
        int m = 0;
        memset(w->heads, 0xff, (size_t)bins * sizeof(int));
        for (int i = n - 1; i >= 0; i--) {
            int *const head = &w->heads[(int)least(bins - 1, most(0.0, first[i].l * bins))];
            first[i].next = *head;
            *head = i;
        }
        for (int j = 0; j < bins; j++) for (int i = w->heads[j]; i >= 0; i = first[i].next) at[m++] = first[i];
    }
    double all = 0.0;
    for (int t = 0; t < slices; t++) {
        double top = 0.0;
        for (int i = 0; i < n; i++) { /* from one slice to the next few change places */
            span q = at[i];
            if (t && !slice_span(&w->sliced[q.of], t * step, step, &q.l, &q.h)) q.l = q.h = at[i].l;
            int j = i;
            while (j && at[j - 1].l > q.l) { at[j] = at[j - 1]; j--; }
            at[j] = q;
        }
        for (int i = 0; i < n; i++) {
            const double l = most(at[i].l, top);
            if (at[i].h > l) { all += at[i].h - l; top = at[i].h; }
        }
    }
    return least(1.0, most(0.0, all * step));
}
static int strip_order(const void *a, const void *b) { /* those that go all through first, one after another */
    const strip *const p = (const strip *)a, *const q = (const strip *)b;
    const int i = (p->lo > 0.0 || p->hi < 1.0 ? 2 : 0) + p->turned, j = (q->lo > 0.0 || q->hi < 1.0 ? 2 : 0) + q->turned;
    if (i != j) return i - j;
    const double u = p->a + 0.5 * p->b, v = q->a + 0.5 * q->b;
    return (u > v) - (u < v);
}

/* Without error, or not at all */
static double pixel_union_sure(strip *r, int n, tile_room *w) {
    if (n > 8) {
        int k = 1;
        while (k < n && strip_order(&r[k - 1], &r[k]) <= 0) k++;
        if (k < n) qsort(r, (size_t)n, sizeof(*r), strip_order);
        k = 1;
        for (int i = 1; i < n; i++) if (!strip_join(&r[k - 1], &r[i])) r[k++] = r[i];
        n = k;
    }
    if (n > EXACT_MOST) { w->failed = true; return 0.0; }
    return n > 1 ? pixel_union_exact(r, n) : n ? strip_area(r) : 0.0;
}

enum { SLICES = 8, FEW_SLICES = 4, MANY_SLICES = 16 };

/* ---- A tile ---- */

typedef struct tile_in {
    const strip *all;
    const uint32_t *ids; /* by direction */
    int n, x, y;
    bool exact; /* pixel by pixel, whatever it takes */
    double apart; /* two directions with nothing in between are taken as independent from here on */
    tile_room *w;
    float *cov; /* of its first pixel */
    size_t stride;
} tile_in;

/* The more there are, the closer those that belong together come */
static inline double apart_for(int n) { return least(1.0 / 32.0, most(1.0 / 256.0, 32.0 / n)); }

/* The strips i..end of the tile that touch a pixel, after the n there are; -1 if one covers it */
static int take(const tile_in *b, int i, int end, int n, int x, int y) {
    strip *const s = b->w->pieces;
    for (; i < end; i++) {
        strip z;
        const int in = in_pixel(&b->all[b->ids[i]], x, y, &z);
        if (in == 2) return -1;
        if (in && (!n || !strip_join(&s[n - 1], &z))) s[n++] = z;
    }
    return n;
}

/* Few strips, or all of about the same direction: pixel by pixel */
static void tile_by_pixels(const tile_in *b, bool sure) {
    enum { MOST = 20000 };
    int count[TILE * TILE] = { 0 }, bare = TILE * TILE;
    bool full[TILE * TILE] = { false };
    const bool listed = b->n <= MOST; /* which ones each pixel has */
    if (listed) for (int i = 0; i < b->n && bare; i++) {
        const uint32_t id = b->ids[i];
        const strip *q = &b->all[id];
        const int u = q->turned ? b->y : b->x, v = q->turned ? b->x : b->y;
        const double l = most(u, q->lo), h = least(u + TILE, q->hi);
        for (int j = (int)l; j < h; j++) {
            const double s = most(l, j), e = least(h, j + 1);
            const double a = q->b * s + q->a - v, c = q->b * e + q->a - v, d = q->d * s + q->c - v, f = q->d * e + q->c - v;
            const double top = least(TILE, most(d, f)), bottom = most(0.0, least(a, c));
            const double from = most(a, c), to = e - s >= 1.0 ? least(d, f) : -1.0; /* it covers all in between */
            for (int z = (int)bottom; z < top; z++) {
                const int px = q->turned ? (j - u) * TILE + z : z * TILE + (j - u);
                if (full[px]) continue;
                if (z >= from && z + 1 <= to) { full[px] = true; bare--; continue; }
                b->w->lists[(size_t)px * (size_t)b->n + (size_t)count[px]++] = id;
            }
        }
    }
    for (int px = 0; px < TILE * TILE; px++) {
        const int x = b->x + px % TILE, y = b->y + px / TILE;
        float *const at = &b->cov[(size_t)(y - b->y) * b->stride + (size_t)(x - b->x)];
        if (full[px]) { *at = 1.0f; continue; }
        tile_in own = *b;
        if (listed) { own.ids = b->w->lists + (size_t)px * (size_t)b->n; own.n = count[px]; }
        const int n = take(&own, 0, own.n, 0, x, y);
        *at = n < 0 ? 1.0f : (float)(sure ? pixel_union_sure(b->w->pieces, n, b->w) : pixel_union(b->w->pieces, n, b->w, SLICES));
    }
}

/* Whether their directions are so many and so even that strips side by side do not count */
static bool from_all_sides(const tile_in *b) {
    if (b->n < 32 * TILE) return false;
    double before = b->all[b->ids[b->n - 1]].key - TURN;
    int64_t pairs = 0;
    int last = -1, here = 0;
    for (int i = 0; i < b->n; i++) {
        const double key = b->all[b->ids[i]].key;
        if (key - before > 1.0 / 8.0) return false;
        before = key;
        const int k = PGB_MIN((int)((key + 1.0) * 16.0), 63);
        if (k != last) { last = k; here = 0; }
        pairs += 2 * here + 1;
        here++;
    }
    return 32 * pairs <= (int64_t)b->n * b->n;
}

static inline double square_over(double a) { return a > 0.0 ? a * a : 0.0; }

/* What each strip leaves free of each pixel, multiplied. For a tile or a whole block */
static void tile_from_all_sides(const tile_in *b, int size) {
    enum { ROOM = BLOCK + 6 };
    double grid[ROOM * ROOM], *const at = grid + 3 * ROOM + 3; /* some more around, for what falls outside */
    for (int i = 0; i < ROOM * ROOM; i++) grid[i] = 1.0;
    for (int i = 0; i < b->n; i++) {
        const strip *q = &b->all[b->ids[i]];
        const int u = q->turned ? b->y : b->x, v = q->turned ? b->x : b->y;
        const int du = q->turned ? ROOM : 1, dv = q->turned ? 1 : ROOM;
        const double lo = most(0.0, q->lo - u), hi = least(size, q->hi - u);
        if (!(lo < hi)) continue;
        const double sb = q->b, sd = q->d;
        double a = q->a - v + sb * u, c = q->c - v + sd * u;
        int j0 = (int)ceil(lo), j1 = (int)hi;
        if (sb * sd <= 0.0 || fabs(sd) < 0x1p-14 || fabs(sb) < 0x1p-14 || most(fabs(sb), fabs(sd)) > 1.25) j0 = j1 = (int)ceil(hi);
        if (j1 < j0) j1 = j0;
        if (lo < j0 || hi > j1) {
            for (int j = lo < j0 ? (int)lo : j1; j < hi;) {
                const double s = most(lo, j), e = least(hi, j + 1);
                const double p = a + sb * s, t = a + sb * e, g = c + sd * s, h = c + sd * e;
                for (int f = (int)most(0.0, least(p, t)); f < least(size, most(g, h)); f++) at[j * du + f * dv] *= 1.0 - (e - s) * between(p - f, t - f, g - f, h - f);
                j++;
                if (j == j0) j = j1;
            }
        }
        if (j0 >= j1) continue;
        double l = j0, h = j1;
        if (!keep_where(a + 1.5, sb, &l, &h, true) || !keep_where(size + 0.5 - a, -sb, &l, &h, true)) continue;
        j0 = (int)l;
        j1 = (int)ceil(h);
        const double m = fabs(sb), n = fabs(sd), im = 0.5 / m, in = 0.5 / n;
        a += least(sb, 0.0);
        c += least(sd, 0.0);
        for (int j = j0; j < j1; j++) { /* across a pixel it goes through three at most */
            const double p = a + sb * j, t = c + sd * j;
            const int f = (int)(p + 3.0) - 3;
            const double x = t - (f + 1), w = p - (f + 1);
            const double total = (t - p) + 0.5 * (n - m);
            const double over = (square_over(x + n) - square_over(x)) * in - square_over(w + m) * im;
            double *const z = at + j * du + f * dv;
            z[0] *= 1.0 - (total - over);
            if (x + n <= 1.0) z[dv] *= 1.0 - over;
            else {
                const double tip = square_over(x + n - 1.0) * in - square_over(w + m - 1.0) * im;
                z[dv] *= 1.0 - (over - tip);
                z[2 * dv] *= 1.0 - tip;
            }
        }
    }
    for (int y = 0; y < size; y++)
        for (int x = 0; x < size; x++) b->cov[(size_t)y * b->stride + (size_t)x] = (float)most(0.0, least(1.0, 1.0 - at[y * ROOM + x]));
}

/* ---- Strips side by side all through a tile ---- */

typedef struct lines { double a, b, c, d; } lines; /* the two of a strip, from the corner of the tile */
enum { PILE_FEW = 48, PILE_MOST = 2048 };

static inline lines lines_of(const strip *q, int u, int v) { return (lines){ q->b * u + (q->a - v), q->b, q->d * u + (q->c - v), q->d }; }
static inline bool goes_through(const strip *q, int turned, int u) {
    return q->lo <= u && q->hi >= u + TILE && q->turned == turned && fabs(q->b) >= 0x1p-12 && fabs(q->d) >= 0x1p-12;
}
static inline bool comes_after(const lines *p, const lines *q) { return p->c <= q->a && p->c + TILE * p->d <= q->a + TILE * q->b; }

/* What is under a line up to a corner of the pixels, seen from below, is a parabola. So those that lie wholly under it add up
 * to a polynomial of five terms, whatever their number, and one at most is there in part. */
typedef struct under { double y2, y1, y0, x1, x2; } under;
typedef struct pile { double cover[TILE][TILE]; int from[TILE][TILE], to[TILE][TILE]; } pile; /* by u and v */

static void pile_cover(const lines *p, int n, pile *out) {
    under sum[PILE_MOST + 1];
    under z = { 0.0, 0.0, 0.0, 0.0, 0.0 };
    sum[0] = z;
    for (int i = 0; i < n; i++) {
        const double a = p[i].a, b = p[i].b, c = p[i].c, d = p[i].d, ib = 1.0 / b, id = 1.0 / d;
        z.y2 += 0.5 * (id - ib);
        z.y1 += a * ib - c * id;
        z.y0 += 0.5 * (c * c * id - a * a * ib);
        z.x1 += c - a;
        z.x2 += 0.5 * (d - b);
        sum[i + 1] = z;
    }
    double before[TILE] = { 0.0 };
    int low[TILE] = { 0 }, high[TILE] = { 0 };
    for (int i = 0; i <= TILE; i++) {
        int k = 0, first = 0;
        double left = 0.0;
        for (int j = 0; j <= TILE; j++) {
            while (k < n && p[k].c + p[k].d * i <= j) k++;
            double all = (sum[k].y2 * j + sum[k].y1) * j + sum[k].y0 + (sum[k].x2 * i + sum[k].x1) * i;
            int last = k;
            if (k < n) {
                const double f = j - (p[k].a + p[k].b * i);
                if (f > 0.0) { all -= 0.5 * f * f / p[k].b; last++; }
            }
            if (j) {
                const double here = all - left;
                if (i) {
                    out->from[i - 1][j - 1] = PGB_MIN(low[j - 1], first);
                    out->to[i - 1][j - 1] = PGB_MAX(high[j - 1], last);
                    out->cover[i - 1][j - 1] = least(1.0, most(0.0, here - before[j - 1]));
                }
                before[j - 1] = here;
                low[j - 1] = first;
                high[j - 1] = last;
            }
            left = all;
            first = k;
        }
    }
}

static void pile_reverse(lines *p, int n) {
    for (int i = 0; i < n / 2; i++) { const lines z = p[i]; p[i] = p[n - 1 - i]; p[n - 1 - i] = z; }
}

/* ---- Runs of directions, pixel by pixel ---- */

/* The run that a pixel is going through. While its strips come one after another, sorted, only the last one has to be known */
typedef struct px_run {
    double a, b, c, d, last, sum, open;
    enum { ANY, UP, DOWN, MIXED } order;
    int first, tail, all, caps, runs;
    int early, early_from; /* the first run of all may go on with the last: it ends before the strip `early` */
} px_run;

static double run_again(const tile_in *b, const px_run *p, int px, bool closes) {
    const int x = b->x + px % TILE, y = b->y + px / TILE;
    int n = take(b, p->first, p->tail + 1, 0, x, y);
    if (closes && p->early && n >= 0) n = take(b, 0, p->early, n, x, y);
    return n < 0 ? 1.0 : pixel_union(b->w->pieces, n, b->w, FEW_SLICES);
}

static inline void end_run(const tile_in *b, px_run *p, int px) {
    if (b->all[b->ids[p->first]].key < -1.0 + b->apart && !p->early) {
        p->early = p->tail + 1;
        p->early_from = p->first;
        return;
    }
    p->open *= 1.0 - least(1.0, most(0.0, p->order == MIXED ? run_again(b, p, px, false) : p->sum));
}

/* Strip i goes through the pixel between the lines from a to b and from c to d, and covers `cover` of it */
static inline void run_add(const tile_in *b, px_run *p, int px, int i, const strip *q, double a, double e, double c, double d, bool cap, double cover) {
    p->all++;
    p->caps += cap;
    int order = p->order;
    if (q->key - p->last > b->apart) {
        if (p->first >= 0) end_run(b, p, px);
        p->runs++;
        p->first = i;
        p->sum = 0.0;
        order = ANY;
    } else if (order == MIXED || cap || b->all[b->ids[p->tail]].turned != q->turned) {
        p->order = MIXED;
        p->tail = i;
        p->last = q->key;
        return;
    } else if (order != DOWN && a >= p->a && e >= p->b && c >= p->c && d >= p->d) {
        order = UP;
        if (a < p->c || e < p->d) {
            if (a > p->c || e > p->d) order = MIXED;
            else cover = mean_over(c, d) - mean_over(p->c, p->d) - mean_over(c - 1.0, d - 1.0) + mean_over(p->c - 1.0, p->d - 1.0);
        }
    } else if (order != UP && a <= p->a && e <= p->b && c <= p->c && d <= p->d) {
        order = DOWN;
        if (c > p->a || d > p->b) {
            if (c < p->a || d < p->b) order = MIXED;
            else cover = mean_over(p->a, p->b) - mean_over(a, e) - mean_over(p->a - 1.0, p->b - 1.0) + mean_over(a - 1.0, e - 1.0);
        }
    } else {
        order = MIXED;
    }
    p->order = cap ? MIXED : order;
    p->a = a; p->b = e; p->c = c; p->d = d;
    p->sum += cover;
    p->tail = i;
    p->last = q->key;
}

/* The same for those from first to last, that lie side by side */
static inline void run_add_pile(const tile_in *b, px_run *p, int px, int first, int last, int order, const lines *f, const lines *l, int u, int v, double cover) {
    const strip *const q = &b->all[b->ids[first]];
    const double a = f->a + u * f->b - v, c = f->c + u * f->d - v;
    if (first == last) {
        run_add(b, p, px, first, q, a, a + f->b, c, c + f->d, false, cover);
        return;
    }
    if (q->key - p->last > b->apart) {
        if (p->first >= 0) end_run(b, p, px);
        p->runs++;
        p->first = first;
        p->sum = cover;
        p->order = order;
    } else if (((int)p->order == order || p->order == ANY) && q->turned == b->all[b->ids[p->tail]].turned &&
               (order == UP ? p->c <= a && p->d <= a + f->b : p->a >= c && p->b >= c + f->d)) {
        p->sum += cover;
        p->order = order;
    } else {
        p->order = MIXED;
    }
    p->all += last - first + 1;
    p->last = b->all[b->ids[last]].key;
    p->tail = last;
    p->a = l->a + u * l->b - v;
    p->b = p->a + l->b;
    p->c = l->c + u * l->d - v;
    p->d = p->c + l->d;
}

/* How many from i on lie side by side; if they are enough, they are added at once */
static int add_pile(const tile_in *b, px_run *runs, int i, int u, int v) {
    enum { MOST = 512 };
    lines p[MOST];
    const strip *q = &b->all[b->ids[i]];
    const int turned = q->turned;
    if (!goes_through(q, turned, u)) return 0;
    double before = q->key;
    bool up = true, down = true;
    int n = 1;
    p[0] = lines_of(q, u, v);
    for (; n < MOST && i + n < b->n; n++) {
        q = &b->all[b->ids[i + n]];
        if (!goes_through(q, turned, u) || q->key - before > b->apart) break;
        before = q->key;
        p[n] = lines_of(q, u, v);
        const bool still_up = up && comes_after(&p[n - 1], &p[n]), still_down = down && comes_after(&p[n], &p[n - 1]);
        if (!still_up && !still_down) break;
        up = still_up;
        down = still_down;
    }
    if (n < PILE_FEW) return n;
    pile z;
    if (!up) pile_reverse(p, n);
    pile_cover(p, n, &z);
    for (int s = 0; s < TILE; s++) for (int t = 0; t < TILE; t++) {
        const int l = z.from[s][t], h = z.to[s][t];
        if (l >= h) continue;
        const int px = turned ? s * TILE + t : t * TILE + s;
        if (up) run_add_pile(b, &runs[px], px, i + l, i + h - 1, UP, &p[l], &p[h - 1], s, t, z.cover[s][t]);
        else run_add_pile(b, &runs[px], px, i + n - h, i + n - 1 - l, DOWN, &p[h - 1], &p[l], s, t, z.cover[s][t]);
    }
    return n;
}

/* A pixel where many strips end. Runs that cover next to nothing count as apart from the others */
static double pixel_of_ends(const tile_in *b, int px) {
    const int x = b->x + px % TILE, y = b->y + px / TILE;
    strip *const s = b->w->pieces;
    int n = 0, k = 0;
    for (int i = 0; i < b->n; i++) {
        const int in = in_pixel(&b->all[b->ids[i]], x, y, &s[n]);
        if (in == 2) return 1.0;
        n += in;
    }
    double little = 0.0;
    for (int i = 0; i < n;) {
        double sum = 0.0;
        int h = k;
        do {
            const strip q = s[i];
            sum += strip_area(&q);
            if (h == k || !strip_join(&s[h - 1], &q)) s[h++] = q;
            i++;
        } while (i < n && s[i].key - s[i - 1].key <= b->apart);
        if (little + sum <= 1.0 / 512.0) little += sum;
        else k = h;
    }
    const double c = k ? pixel_union(s, k, b->w, MANY_SLICES) : 0.0;
    return c + (1.0 - c) * little;
}

/* `partly`: other runs of the tile are left out, and counted elsewhere */
static void tile_by_runs(const tile_in *b, bool partly) {
    px_run runs[TILE * TILE];
    for (int i = 0; i < TILE * TILE; i++) runs[i] = (px_run){ .first = -1, .open = 1.0, .last = -9.0 };
    int next = 0; /* where to look for a pile */
    for (int i = 0; i < b->n; i++) {
        const strip *const q = &b->all[b->ids[i]];
        const int u = q->turned ? b->y : b->x, v = q->turned ? b->x : b->y;
        if (i >= next) {
            const int n = add_pile(b, runs, i, u, v);
            if (n >= PILE_FEW) { i += n - 1; continue; }
            next = i + n;
        }
        const double l = most(u, q->lo), h = least(u + TILE, q->hi), qa = q->a - v, qc = q->c - v;
        for (int z = (int)l; z < h; z++) {
            const double s = most(l, z), e = least(h, z + 1);
            const bool cap = s > z || e < z + 1;
            const double a = q->b * s + qa, c = q->b * e + qa, d = q->d * s + qc, f = q->d * e + qc;
            const double bottom = most(0.0, least(a, c)), top = least(TILE, most(d, f));
            for (int o = (int)bottom; o < top; o++) {
                const int px = q->turned ? (z - u) * TILE + o : o * TILE + (z - u);
                run_add(b, &runs[px], px, i, q, a - o, c - o, d - o, f - o, cap, between(a - o, c - o, d - o, f - o) * (e - s));
            }
        }
    }
    for (int px = 0; px < TILE * TILE; px++) {
        px_run *const p = &runs[px];
        float *const to = &b->cov[(size_t)(px / TILE) * b->stride + (size_t)(px % TILE)];
        *to = 0.0f;
        if (p->first < 0) continue;
        if (p->caps >= 2 + p->all / 24) {
            *to = (float)pixel_of_ends(b, px);
            continue;
        }
        const bool closes = p->early && p->last + b->apart >= 3.0 && b->all[b->ids[p->early_from]].key + TURN - p->last <= b->apart;
        if (!closes && p->early) {
            const px_run early = { .first = p->early_from, .tail = p->early - 1 };
            p->open *= 1.0 - run_again(b, &early, px, false);
        }
        if (!partly && (p->runs - closes == 2 || p->all < 12)) {
            const int n = take(b, 0, b->n, 0, b->x + px % TILE, b->y + px / TILE);
            *to = n < 0 ? 1.0f : (float)pixel_union(b->w->pieces, n, b->w, SLICES);
            continue;
        }
        p->open *= 1.0 - least(1.0, most(0.0, closes || p->order == MIXED ? run_again(b, p, px, closes) : p->sum));
        *to = (float)most(0.0, least(1.0, 1.0 - p->open));
    }
}

/* Whether the whole run i..end lies side by side, and then what it leaves free */
static bool run_through(const tile_in *b, int i, int end, double free_of[TILE * TILE]) {
    const int n = end - i, turned = b->all[b->ids[i]].turned, u = turned ? b->y : b->x, v = turned ? b->x : b->y;
    if (n < 4 || n > PILE_MOST || turned != b->all[b->ids[end - 1]].turned) return false;
    lines p[PILE_MOST];
    bool up = true, down = true;
    for (int k = 0; k < n; k++) {
        const strip *const q = &b->all[b->ids[i + k]];
        if (!goes_through(q, turned, u)) return false;
        p[k] = lines_of(q, u, v);
        if (k) {
            up = up && comes_after(&p[k - 1], &p[k]);
            down = down && comes_after(&p[k], &p[k - 1]);
            if (!up && !down) return false;
        }
    }
    pile z;
    if (!up) pile_reverse(p, n);
    pile_cover(p, n, &z);
    for (int s = 0; s < TILE; s++) for (int t = 0; t < TILE; t++) free_of[turned ? s * TILE + t : t * TILE + s] *= 1.0 - z.cover[s][t];
    return true;
}

/* ---- Strips that are not so thin ---- */

/* Each pixel, by FINE x FINE smaller ones: within them any two are taken as independent */
enum { FINE = 16, FINE_ROW = FINE * TILE, FINE_EDGE = 4, FINE_PITCH = FINE_ROW + 2 * FINE_EDGE };

static inline void fine_step(float *at, int du, int dv, double a, double b, double c, double d, int j, double l, double h) {
    if (!(l < h)) return;
    const double m = (l + h) * 0.5, w = most(0.0, a + b * m), z = least(FINE_ROW, c + d * m);
    if (!(w < z)) return;
    for (int o = (int)w; o < z; o++) at[j * du + o * dv] *= (float)(1.0 - (h - l) * (least(o + 1, z) - most(o, w)));
}

static void tile_finely(const tile_in *b) {
    float *const all = b->w->fine, *const at = all + FINE_EDGE * FINE_PITCH + FINE_EDGE;
    for (int i = 0; i < FINE_PITCH * FINE_PITCH; i++) all[i] = 1.0f;
    for (int i = 0; i < b->n; i++) {
        const strip *const q = &b->all[b->ids[i]];
        const int u = q->turned ? b->y : b->x, v = q->turned ? b->x : b->y;
        const int du = q->turned ? FINE_PITCH : 1, dv = q->turned ? 1 : FINE_PITCH;
        const double l = most(0.0, (q->lo - u) * FINE), h = least(FINE_ROW, (q->hi - u) * FINE);
        const double sb = q->b, sa = ((q->a - v) + sb * u) * FINE, sd = q->d, sc = ((q->c - v) + sd * u) * FINE;
        if (!(l < h)) continue;
        int low = (int)ceil(l), high = (int)h;
        if (low > l) fine_step(at, du, dv, sa, sb, sc, sd, low - 1, l, least(h, low));
        if (high >= low && high < h) fine_step(at, du, dv, sa, sb, sc, sd, high, high, h);
        if (low >= high) continue;
        double from = low + 0.5, to = high - 0.5;
        const double wide = sc - sa + most((sd - sb) * from, (sd - sb) * to);
        if (wide >= 2.0) {
            if (most(fabs(sb), fabs(sd)) > 64.0) {
                for (int j = low; j < high; j++) fine_step(at, du, dv, sa, sb, sc, sd, j, j, j + 1);
                continue;
            }
            /* In 32.32, from -1 to one more than there are */
            int64_t f = llrint((sa + sb * (low + 0.5) + 1.0) * 0x1p32), z = llrint((sc + sd * (low + 0.5) + 1.0) * 0x1p32);
            const int64_t df = llrint(sb * 0x1p32), dz = llrint(sd * 0x1p32), end = (int64_t)(FINE_ROW + 1) << 32, one = (int64_t)1 << 32;
            float *s = at + low * du - dv;
            for (int j = low; j < high; j++, s += du, f += df, z += dz) {
                const int64_t g = PGB_MAX(f, one - 1), h = PGB_MIN(z, end);
                if (g >= h) continue;
                const int first = (int)(g >> 32), last = (int)(h >> 32); /* those between are covered whole */
                const float left = (float)(uint32_t)g * 0x1p-32f, right = (float)(uint32_t)h * 0x1p-32f;
                if (first == last) { s[first * dv] *= 1.0f - (right - left); continue; }
                s[first * dv] *= left;
                for (int k = first + 1; k < last; k++) s[k * dv] = 0.0f;
                s[last * dv] *= 1.0f - right;
            }
            continue;
        }
        if (!keep_where(sa + 2.5, sb, &from, &to, true) || !keep_where(FINE_ROW + 0.5 - sa, -sb, &from, &to, true)) {
            if (low + 1 == high) fine_step(at, du, dv, sa, sb, sc, sd, low, low, high);
            continue;
        }
        low = (int)ceil(from - 0.5);
        high = (int)(to + 0.5);
        const double start = sa + sb * (low + 0.5) + FINE_EDGE, stop = sc + sd * (low + 0.5) + FINE_EDGE;
        float *s = at + low * du;
        for (int j = 0; j < high - low; j++, s += du) {
            const double f = start + sb * j;
            const int k = (int)f;
            const double z = stop + sd * j - k;
            float *const t = s + (k - FINE_EDGE) * dv;
            t[0] *= (float)(1.0 - (least(1.0, z) - (f - k)));
            t[dv] *= (float)(1.0 - most(0.0, least(1.0, z - 1.0)));
            if (wide >= 1.0) t[2 * dv] *= (float)(1.0 - most(0.0, z - 2.0));
        }
    }
    for (int y = 0; y < TILE; y++) for (int x = 0; x < TILE; x++) {
        uint64_t s = 0;
        for (int g = 0; g < FINE; g++) for (int h = 0; h < FINE; h++) s += (uint32_t)(most(0.0, least(1.0, at[(y * FINE + g) * FINE_PITCH + x * FINE + h])) * 0x1p24);
        b->cov[(size_t)y * b->stride + (size_t)x] = (float)(1.0 - (double)s * (0x1p-24 / (FINE * FINE)));
    }
}

static inline double strip_width(const strip *q) { return most((q->c - q->a) + (q->d - q->b) * q->lo, (q->c - q->a) + (q->d - q->b) * q->hi); }

/* Where a strip would cross the middle of the tile if all of it went its way, even an end of a shape */
static inline double strip_place(const tile_in *b, const strip *q) {
    const int u = q->turned ? b->y : b->x;
    const double at = 0.5 * (most(u, q->lo) + least(u + TILE, q->hi));
    return 0.5 * (q->a + q->c + (q->b + q->d) * at) + (q->turned ? 2.0 - q->key : q->key) * (u + 0.5 * TILE - at);
}

/* Whether those of about the same direction do not come one after another in place too */
static bool scattered(const tile_in *b) {
    int turns = 0, steps = 0, way = 0;
    double before = 0.0;
    for (int i = 0; i < b->n; i++) {
        const strip *const q = &b->all[b->ids[i]], *const p = i ? &b->all[b->ids[i - 1]] : NULL;
        const double place = strip_place(b, q), d = place - before;
        before = place;
        if (!p || q->key - p->key > b->apart || q->turned != p->turned) { way = 0; continue; }
        const int now = (d > 1e-6) - (d < -1e-6);
        if (way && now) { steps++; turns += now != way; }
        way = now ? now : way;
    }
    return steps * 2 < b->n || turns * 3 > steps;
}

enum { FEW = 8 * TILE }; /* fewer than these in a tile are resolved pixel by pixel */

/* Whether some that are parallel, side by side, fill together a good part of a pixel: then what they leave free of it is not spread evenly */
static bool bunched(const tile_in *b) {
    enum { PER_PIXEL = 4, PLACES = 64 };
    for (int i = 0; i < b->n;) {
        const double key = b->all[b->ids[i]].key;
        int j = i + 1;
        while (j < b->n && b->all[b->ids[j]].key - key <= 1e-4) j++;
        float in[PLACES];
        int shapes[PLACES]; /* two can meet by chance */
        if (j - i > 2) for (int k = 0; k < PLACES; k++) in[k] = 0.0f, shapes[k] = 0;
        for (int k = i; j - i > 2 && k < j; k++) {
            const strip *const q = &b->all[b->ids[k]];
            if (q->end) continue;
            const double wide = strip_width(q), at = (strip_place(b, q) - (q->turned ? b->x : b->y)) * PER_PIXEL + 0.5 * (PLACES - TILE * PER_PIXEL);
            int before = -1;
            for (int h = -1; h < 2; h += 2) { /* each half */
                const double z = at + h * wide * 0.25 * PER_PIXEL;
                if (!(z >= 0.0 && z < PLACES)) continue;
                in[(int)z] += (float)(0.5 * wide);
                shapes[(int)z] += (int)z != before;
                before = (int)z;
                if (in[(int)z] >= 0.8f / PER_PIXEL && shapes[(int)z] > 2) return true;
            }
        }
        i = j;
    }
    return false;
}

/* Nearly all of them */
static bool same_way(const tile_in *b) {
    const int cut = b->n / 64;
    return b->n >= 32 && b->all[b->ids[b->n - 1 - cut]].key - b->all[b->ids[cut]].key <= 1.0 / 32.0;
}

static void tile_add(const tile_in *b, const float *also) {
    for (int i = 0; i < TILE * TILE; i++) {
        float *const to = &b->cov[(size_t)(i / TILE) * b->stride + (size_t)(i % TILE)];
        *to = 1.0f - (1.0f - *to) * (1.0f - also[i]);
    }
}

/* Thin ones, or many, that cross each other all over it */
static void tile_at_random(const tile_in *b) {
    if (b->w->fine) {
        double widest = 0.0;
        for (int i = 0; i < b->n; i++) widest = most(widest, strip_width(&b->all[b->ids[i]]));
        if (widest > THIN_LINE && scattered(b)) { tile_finely(b); return; }
        if (widest > 0.5) { tile_by_pixels(b, true); return; }
    }
    if (from_all_sides(b)) { tile_from_all_sides(b, TILE); return; }
    for (int i = 0; i < b->n; i++) {
        const strip *const q = &b->all[b->ids[i]];
        const int u = q->turned ? b->y : b->x;
        if (q->lo > u || q->hi < u + TILE) { tile_by_runs(b, false); return; }
    }
    const bool closes = b->all[b->ids[0]].key + TURN - b->all[b->ids[b->n - 1]].key <= b->apart;
    double free_of[TILE * TILE];
    for (int i = 0; i < TILE * TILE; i++) free_of[i] = 1.0;
    int left = 0, runs = 0;
    for (int i = 0; i < b->n;) {
        int j = i + 1;
        while (j < b->n && b->all[b->ids[j]].key - b->all[b->ids[j - 1]].key <= b->apart) j++;
        if ((closes && (!i || j == b->n)) || !run_through(b, i, j, free_of)) {
            memcpy(b->w->ids + left, b->ids + i, (size_t)(j - i) * sizeof(*b->ids));
            left += j - i;
        }
        runs++;
        i = j;
    }
    if (runs - closes <= 2) { tile_by_runs(b, false); return; }
    if (left) {
        tile_in rest = *b;
        rest.ids = b->w->ids;
        rest.n = left;
        tile_by_runs(&rest, true);
    }
    for (int i = 0; i < TILE * TILE; i++) {
        float *const to = &b->cov[(size_t)(i / TILE) * b->stride + (size_t)(i % TILE)];
        *to = (float)(1.0 - free_of[i] * (1.0 - (left ? *to : 0.0f)));
    }
}

static void tile_cover(const tile_in *b) {
    if (b->exact || b->n < FEW) { tile_by_pixels(b, true); return; }
    int n_broad[3] = { 0 };
    double widest = 0.0;
    for (int i = 0; i < b->n; i++) {
        const strip *const q = &b->all[b->ids[i]];
        n_broad[q->broad]++;
        if (q->broad == WIDE) widest = most(widest, strip_width(q));
    }
    /* So many that cover less than a pixel each are like the others */
    const int from = n_broad[WIDE] >= FEW && widest <= 1.0 ? PIECE : WIDE, broad = n_broad[PIECE] + (from == WIDE ? n_broad[WIDE] : 0);
    if (broad) { /* those cross no pixel evenly: only what very many others leave free there does not depend on them */
        tile_in thin = *b, rest = *b;
        uint32_t *const ids = b->w->split;
        thin.ids = ids;
        rest.ids = ids + (b->n - broad);
        thin.n = rest.n = 0;
        for (int i = 0; i < b->n; i++) {
            if (b->all[b->ids[i]].broad >= from) ids[b->n - broad + rest.n++] = b->ids[i];
            else ids[thin.n++] = b->ids[i];
        }
        if (thin.n < FEW || same_way(&thin) || bunched(&thin)) { tile_by_pixels(b, true); return; }
        float also[TILE * TILE];
        rest.cov = also;
        rest.stride = TILE;
        tile_by_pixels(&rest, true);
        tile_at_random(&thin);
        tile_add(b, also);
        return;
    }
    if (same_way(b)) { tile_by_pixels(b, n_broad[WIDE] > 0); return; }
    if (bunched(b)) { tile_by_pixels(b, true); return; }
    tile_at_random(b);
}

/* ---- The page ---- */

typedef struct union_ctx {
    const strip *all;
    size_t n;
    int W, H;
    size_t stride;
    bool wide; /* some are not so thin */
    bool exact; /* few enough for each pixel */
    float *cov;
    atomic_bool failed;
} union_ctx;

/* The columns it goes through between y0 and y1 */
static inline bool strip_reach(const strip *q, double y0, double y1, double *x0, double *x1) {
    double l = q->lo, h = q->hi;
    if (q->turned) {
        l = most(l, y0);
        h = least(h, y1);
        if (!(l < h)) return false;
        *x0 = least(q->a + q->b * l, q->a + q->b * h);
        *x1 = most(q->c + q->d * l, q->c + q->d * h);
        return true;
    }
    if (!keep_where(y1 - q->a, -q->b, &l, &h, false) || !keep_where(q->c - y0, q->d, &l, &h, false)) return false;
    *x0 = l;
    *x1 = h;
    return true;
}

/* Along a line across a block it is easy to tell without error what is covered. If that is too far from what the pixels under it have, these
 * shapes do not lie at random. Or one of them goes along the line: so it has to be the same with others */
static bool lines_agree(const tile_in *b) {
    span *const at = b->w->spans, *const first = at + b->n;
    static const double slopes[4] = { 0.6180339887, -0.6180339887, 0.2360679775, -0.3819660113 }, starts[4] = { 0.21, 0.83, 0.61, 0.43 };
    for (int line = 0; line < 4; line++) {
        const double m = slopes[line], y0 = b->y + starts[line] * BLOCK - m * b->x; /* y = y0 + m x */
        int n = 0;
        for (int i = 0; i < b->n; i++) {
            const strip *const q = &b->all[b->ids[i]];
            double l = b->x, h = b->x + BLOCK;
            const bool in = q->turned ? keep_where(-(q->a + q->b * y0), 1.0 - q->b * m, &l, &h, true) && keep_where(q->c + q->d * y0, q->d * m - 1.0, &l, &h, true) &&
                                            keep_where(y0 - q->lo, m, &l, &h, true) && keep_where(q->hi - y0, -m, &l, &h, true)
                                      : keep_where(y0 - q->a, m - q->b, &l, &h, true) && keep_where(q->c - y0, q->d - m, &l, &h, true) && (l = most(l, q->lo)) < (h = least(h, q->hi));
            if (in) first[n++] = (span){ l - b->x, h - b->x, 0, 0 };
        }
        const int bins = n + 1;
        for (int i = 0; i < bins; i++) b->w->heads[i] = -1;
        for (int i = 0; i < n; i++) {
            int *const head = &b->w->heads[(int)(first[i].l * (1.0 / BLOCK) * n)];
            first[i].next = *head;
            *head = i;
        }
        double top = 0.0, covered = 0.0, gaps = 0.0, full = 0.0, from = 0.0; /* the squares of how long each one is */
        for (int j = 0; j < bins; j++) {
            int k = 0;
            for (int i = b->w->heads[j]; i >= 0; i = first[i].next) {
                int h = k++;
                while (h && at[h - 1].l > first[i].l) { at[h] = at[h - 1]; h--; }
                at[h] = first[i];
            }
            for (int i = 0; i < k; i++) {
                if (at[i].l > top) {
                    covered += top - from;
                    full += (top - from) * (top - from);
                    gaps += (at[i].l - top) * (at[i].l - top);
                    from = top = at[i].l;
                }
                top = most(top, at[i].h);
            }
        }
        covered += top - from;
        full += (top - from) * (top - from);
        gaps += (BLOCK - top) * (BLOCK - top);
        double seen = 0.0;
        for (int x = 0; x < BLOCK; x++) {
            const double v = y0 - b->y + m * (b->x + x), w = v + m;
            const int y = (int)least(v, w), y1 = PGB_MIN((int)most(v, w), BLOCK - 1);
            const double part = y1 > y ? ((m > 0.0 ? y1 - v : v - y1) / fabs(m)) : 1.0; /* in the first one of the two */
            const int one = m > 0.0 ? y : y1, two = m > 0.0 ? y1 : y;
            seen += part * b->cov[(size_t)one * b->stride + (size_t)x] + (1.0 - part) * b->cov[(size_t)two * b->stride + (size_t)x];
        }
        const double c = covered / BLOCK, spread = sqrt(full * (1.0 - c) * (1.0 - c) + gaps * c * c);
        if (fabs(seen - covered) <= 0.02 * BLOCK + 5.0 * spread) return true;
    }
    return false;
}

static void union_row_task(int idx, int wid, void *v) {
    (void)wid;
    union_ctx *const c = (union_ctx *)v;
    const int blocks = (c->W + BLOCK - 1) / BLOCK, y = idx * BLOCK;
    typedef struct reach { uint32_t id; uint16_t a, b; } reach;
    reach *const in = (reach *)malloc((c->n + 1u) * sizeof(*in));
    size_t *const off = (size_t *)calloc((size_t)blocks + 2u, sizeof(*off));
    uint32_t *ids = NULL, *fine_ids = NULL;
    tile_room w = { 0 };
    bool ok = in && off;
    if (!ok) goto done;
    size_t n = 0;
    for (size_t i = 0; i < c->n; i++) {
        double x0, x1;
        if (!strip_reach(&c->all[i], y, y + BLOCK, &x0, &x1) || !(x1 > 0.0) || !(x0 < c->W)) continue;
        const int a = (int)most(x0, 0.0) / BLOCK, b = PGB_MIN((int)least(x1, c->W) / BLOCK, blocks - 1);
        in[n++] = (reach){ (uint32_t)i, (uint16_t)a, (uint16_t)b };
        for (int k = a; k <= b; k++) off[k + 2]++;
    }
    size_t widest = 0;
    for (int k = 0; k < blocks; k++) {
        widest = PGB_MAX(widest, off[k + 2]);
        off[k + 2] += off[k + 1];
    }
    if (!n) goto done;
    ok = widest < (1u << 26);
    if (!ok) goto done;
    ids = (uint32_t *)malloc(off[blocks + 1] * sizeof(*ids));
    fine_ids = (uint32_t *)malloc(widest * SPAN * sizeof(*fine_ids));
    w.pieces = (strip *)malloc((widest + 1u) * sizeof(*w.pieces));
    w.sliced = (sliced *)malloc((widest + 1u) * sizeof(*w.sliced));
    w.spans = (span *)malloc((widest + 1u) * 2u * sizeof(*w.spans));
    w.heads = (int *)malloc((widest + 1u) * 2u * sizeof(*w.heads));
    w.ids = (uint32_t *)malloc((widest + 1u) * sizeof(*w.ids));
    w.split = (uint32_t *)malloc((widest + 1u) * sizeof(*w.split));
    w.lists = (uint32_t *)malloc(PGB_MIN(widest, (size_t)20000) * TILE * TILE * sizeof(*w.lists));
    if (c->wide) w.fine = (float *)malloc(FINE_PITCH * FINE_PITCH * sizeof(*w.fine));
    ok = ids && fine_ids && w.pieces && w.sliced && w.spans && w.heads && w.ids && w.split && w.lists && (w.fine || !c->wide);
    if (!ok) goto done;
    for (size_t i = 0; i < n; i++) for (int k = in[i].a; k <= in[i].b; k++) ids[off[k + 1]++] = in[i].id;
    for (int k = 0; k < blocks; k++) {
        const int x = k * BLOCK;
        tile_in b = { c->all, ids + off[k], (int)(off[k + 1] - off[k]), x, y, c->exact, 0.0, &w, c->cov + (size_t)y * c->stride + (size_t)x, c->stride };
        if (!b.n) continue;
        bool wide = false;
        tile_in thin = b;
        thin.ids = w.split;
        thin.n = 0;
        for (int i = 0; i < b.n && !wide; i++) {
            const strip *const q = &c->all[b.ids[i]];
            if (!q->broad) w.split[thin.n++] = b.ids[i];
            wide = c->wide && !q->broad && strip_width(q) > THIN_LINE;
        }
        const bool only_broad = !c->exact && !wide && thin.n && from_all_sides(&thin);
        if (only_broad) {
            tile_from_all_sides(&thin, BLOCK);
            if (thin.n == b.n) { w.failed = w.failed || !lines_agree(&b); continue; }
        }
        for (int t = 0; t < SPAN; t++) {
            int count[SPAN] = { 0 };
            const int ty = y + t * TILE;
            for (int i = 0; i < b.n; i++) {
                double x0, x1;
                if (only_broad && !c->all[b.ids[i]].broad) continue;
                if (!strip_reach(&c->all[b.ids[i]], ty, ty + TILE, &x0, &x1)) continue;
                const double from = (x0 - x) * (1.0 / TILE), to = (x1 - x) * (1.0 / TILE);
                if (!(to > 0.0) || !(from < SPAN)) continue;
                for (int s = (int)most(from, 0.0), e = PGB_MIN((int)least(to, SPAN), SPAN - 1); s <= e; s++) fine_ids[(size_t)s * (size_t)b.n + (size_t)count[s]++] = b.ids[i];
            }
            for (int s = 0; s < SPAN; s++) {
                if (!count[s]) continue;
                tile_in q = { c->all, fine_ids + (size_t)s * (size_t)b.n, count[s], x + s * TILE, ty, c->exact, apart_for(count[s]), &w, b.cov + (size_t)(t * TILE) * c->stride + (size_t)(s * TILE), c->stride };
                if (!only_broad) { tile_cover(&q); continue; }
                float also[TILE * TILE];
                float *const cov = q.cov;
                q.cov = also;
                q.stride = TILE;
                tile_by_pixels(&q, true);
                q.cov = cov;
                q.stride = c->stride;
                tile_add(&q, also);
            }
        }
        w.failed = w.failed || (!c->exact && !lines_agree(&b));
        if (w.failed || atomic_load(&c->failed)) break;
    }
    ok = !w.failed;
done:
    if (!ok) atomic_store(&c->failed, true);
    free(in);
    free(off);
    free(ids);
    free(fine_ids);
    free(w.pieces);
    free(w.sliced);
    free(w.spans);
    free(w.heads);
    free(w.ids);
    free(w.split);
    free(w.lists);
    free(w.fine);
}

/* ---- Loops ---- */

/* The strips of a convex loop, no more than its points, and how wide it gets */
static int convex_strips(const dot *p, int n, int W, int H, strip *out, double *widest) {
    double x0 = p[0].x, x1 = x0, y0 = p[0].y, y1 = y0;
    for (int i = 1; i < n; i++) {
        x0 = least(x0, p[i].x); x1 = most(x1, p[i].x);
        y0 = least(y0, p[i].y); y1 = most(y1, p[i].y);
    }
    if (x1 <= 0.0 || y1 <= 0.0 || x0 >= W || y0 >= H) return 0;
    const bool turned = y1 - y0 > x1 - x0;
#define U(i) (turned ? p[i].y : p[i].x)
#define V(i) (turned ? p[i].x : p[i].y)
    int first = 0, last = 0;
    for (int i = 1; i < n; i++) {
        if (U(i) < U(first)) first = i;
        if (U(i) > U(last)) last = i;
    }
    const double end = turned ? H : W;
    const double slope = least(1.0, most(-1.0, (V(last) - V(first)) / (U(last) - U(first)))), key = turned ? 2.0 - slope : slope;
    int k = 0, longest = 0, i = first, j = first; /* one goes around each way */
    double at = U(first);
    while (at < U(last)) {
        int i1 = i + 1 < n ? i + 1 : 0, j1 = j ? j - 1 : n - 1;
        while (U(i1) <= at) { i = i1; i1 = i + 1 < n ? i + 1 : 0; }
        while (U(j1) <= at) { j = j1; j1 = j ? j - 1 : n - 1; }
        const double next = least(U(i1), U(j1));
        const double b = (V(i1) - V(i)) / (U(i1) - U(i)), a = V(i) - b * U(i), d = (V(j1) - V(j)) / (U(j1) - U(j)), c = V(j) - d * U(j);
        const double w0 = (c - a) + (d - b) * at, w1 = (c - a) + (d - b) * next;
        *widest = most(*widest, most(fabs(w0), fabs(w1)));
        if (next > 0.0 && at < end) {
            const double lo = most(at, 0.0), hi = least(next, end);
            out[k++] = w0 + w1 >= 0.0 ? (strip){ a, b, c, d, lo, hi, key, turned, 0, 1 } : (strip){ c, d, a, b, lo, hi, key, turned, 0, 1 };
            if (out[k - 1].hi - out[k - 1].lo > out[longest].hi - out[longest].lo) longest = k - 1;
            out[k - 1].broad = strip_width(&out[k - 1]) > 0.5 ? WIDE : 0;
        }
        at = next;
    }
#undef U
#undef V
    if (k) out[longest].end = 0;
    return k;
}

/* 1 or -1 if the loop is convex, by the way it turns; 0 if it is not, or 2 if there is nothing in it */
static int convex_way(const dot *p, int n) {
    if (n < 3) return 2;
    int way = 0, turns = 0, side = 0;
    for (int i = 0; i < n; i++) {
        const dot *a = &p[i], *b = &p[i + 1 < n ? i + 1 : 0], *c = &p[i + 2 < n ? i + 2 : i + 2 - n];
        const double ux = b->x - a->x, uy = b->y - a->y, z = ux * (c->y - b->y) - uy * (c->x - b->x);
        const int s = (z > 0.0) - (z < 0.0), to = ux > 0.0 || (ux == 0.0 && uy > 0.0) ? 1 : -1;
        if (s) {
            if (way && s != way) return 0;
            way = s;
        }
        turns += side && to != side;
        side = to;
    }
    if (!way) return 2;
    return turns <= 2 ? way : 0; /* or it goes around more than once */
}

typedef struct box { double x0, y0, x1, y1; } box;
static inline box box_of(const dot *p, size_t n) {
    box b = { p[0].x, p[0].y, p[0].x, p[0].y };
    for (size_t i = 1; i < n; i++) {
        b.x0 = least(b.x0, p[i].x); b.x1 = most(b.x1, p[i].x);
        b.y0 = least(b.y0, p[i].y); b.y1 = most(b.y1, p[i].y);
    }
    return b;
}

typedef struct loops_part { /* of the subpaths from..to */
    size_t from, to, strips_at, n_strips;
    dot *solid; /* the points of the loops that are not convex, or turn the other way */
    uint32_t *solid_len;
    size_t n_solid, solid_cap, n_len, len_cap;
    double joined; /* pixels that the strips of loops that share a side with the one before touch */
    bool wide, ok;
} loops_part;
enum { HOLES_MOST = 64 };
typedef struct loops_ctx {
    const pgb_path *path;
    pgb_mat ctm;
    int W, H, way; /* most turn this way */
    strip *strips;
    loops_part *part;
    const box *near; /* the convex ones that touch any of these boxes, unless they are thin, go with the others: they have holes */
    int n_near;
} loops_ctx;

static bool solid_add(loops_part *t, const dot *p, int n) {
    if (t->n_solid + (size_t)n > t->solid_cap) {
        const size_t cap = 2u * (t->n_solid + (size_t)n) + 256u;
        dot *const q = (dot *)realloc(t->solid, cap * sizeof(*q));
        if (!q) return false;
        t->solid = q;
        t->solid_cap = cap;
    }
    if (t->n_len == t->len_cap) {
        const size_t cap = 2u * t->len_cap + 64u;
        uint32_t *const q = (uint32_t *)realloc(t->solid_len, cap * sizeof(*q));
        if (!q) return false;
        t->solid_len = q;
        t->len_cap = cap;
    }
    memcpy(t->solid + t->n_solid, p, (size_t)n * sizeof(*p));
    t->n_solid += (size_t)n;
    t->solid_len[t->n_len++] = (uint32_t)n;
    return true;
}

static bool share_side(const dot *p, int n, const dot *q, int m) {
    for (int i = 0; i < n; i++)
        for (int j = 0; j < m; j++) {
            const dot *const a = &p[i + 1 < n ? i + 1 : 0], *const b = &q[j + 1 < m ? j + 1 : 0];
            if (p[i].x == b->x && p[i].y == b->y && a->x == q[j].x && a->y == q[j].y) return true;
        }
    return false;
}

static void loops_task(int idx, int wid, void *v) {
    (void)wid;
    const loops_ctx *const c = (const loops_ctx *)v;
    loops_part *const t = &c->part[idx];
    size_t longest = 0;
    for (size_t s = t->from; s < t->to; s++) longest = PGB_MAX(longest, (size_t)c->path->subs[s].count);
    size_t places = 16;
    while (places < 2u * longest) places *= 2u;
    dot *const pts = (dot *)malloc((longest + 1u) * sizeof(*pts)); /* the way from the start of the outline, without loops */
    pgb_pt *const at = (pgb_pt *)malloc((longest + 1u) * sizeof(*at));
    uint32_t *const seen = (uint32_t *)malloc(places * sizeof(*seen)); /* where in it a point may be */
    uint32_t *const kept = (uint32_t *)malloc((longest + 1u) * sizeof(*kept)); /* and where in `seen` each point is */
    t->ok = pts && at && seen && kept;
    enum { SIDES = 8 };
    dot last[SIDES];
    int n_last = 0;
    size_t last_at = 0;
    for (size_t s = t->from; s < t->to && t->ok; s++) {
        const pgb_pt *const p = c->path->pts + c->path->subs[s].start;
        const uint32_t count = c->path->subs[s].count;
        if (count < 3u) continue;
        uint32_t bits = 4, n = 0;
        while (((size_t)1 << bits) < 2u * (size_t)count) bits++;
        const uint32_t mask = (1u << bits) - 1u;
        memset(seen, 0xff, ((size_t)1 << bits) * sizeof(*seen));
        for (uint32_t i = 0; i <= count; i++) {
            const pgb_pt q = { p[i < count ? i : 0].x + 0.0f, p[i < count ? i : 0].y + 0.0f }; /* no -0 */
            uint32_t kx, ky;
            memcpy(&kx, &q.x, 4);
            memcpy(&ky, &q.y, 4);
            uint32_t h = (kx * 0x9e3779b1u) ^ (ky * 0x85ebca6bu);
            h = ((h ^ (h >> 15)) * 0x2c1b3c6du) >> (32u - bits);
            /* A place whose point is no longer on the way can be used again, but does not end the search */
            uint32_t j = UINT32_MAX, put = UINT32_MAX;
            for (;; h = (h + 1u) & mask) {
                const uint32_t k = seen[h];
                if (k == UINT32_MAX) { if (put == UINT32_MAX) put = h; break; }
                if (k >= n || kept[k] != h) { if (put == UINT32_MAX) put = h; continue; }
                if (at[k].x == q.x && at[k].y == q.y) { j = k; break; }
            }
            if (j == UINT32_MAX) {
                seen[put] = n;
                kept[n] = put;
                at[n] = q;
                pts[n++] = (dot){ c->ctm.a * q.x + c->ctm.c * q.y + c->ctm.e, c->ctm.b * q.x + c->ctm.d * q.y + c->ctm.f };
                continue;
            }
            const int len = (int)(n - j), way = convex_way(pts + j, len);
            n = j + 1;
            if (way == 2) continue;
            /* Those that share a side are pieces of something: they do not lie at random */
            const int sides = len <= SIDES ? len : 0;
            const bool joined = share_side(pts + j, sides, last, n_last);
            const size_t from = joined ? last_at : t->n_strips;
            last_at = t->n_strips;
            n_last = sides;
            memcpy(last, pts + j, (size_t)sides * sizeof(*last));
            if (way == c->way) {
                double widest = 0.0;
                const int k = convex_strips(pts + j, len, c->W, c->H, c->strips + t->strips_at + t->n_strips, &widest);
                bool alone = true;
                if (widest > 1.0 / 12.0 && c->n_near) {
                    const box q = box_of(pts + j, (size_t)len);
                    for (int h = 0; h < c->n_near && alone; h++) alone = q.x1 < c->near[h].x0 || q.x0 > c->near[h].x1 || q.y1 < c->near[h].y0 || q.y0 > c->near[h].y1;
                }
                if (alone) {
                    t->n_strips += (size_t)k;
                    for (size_t h = from; joined && h < t->n_strips; h++) {
                        strip *const q = &c->strips[t->strips_at + h];
                        q->broad = PIECE;
                        t->joined += (q->hi - q->lo) * (1.5 + strip_width(q));
                    }
                    t->wide = t->wide || widest > THIN_LINE;
                    continue;
                }
            }
            if (!solid_add(t, pts + j, len)) { t->ok = false; break; }
        }
    }
    free(pts);
    free(at);
    free(seen);
    free(kept);
}

/* ---- The other loops ---- */

typedef struct side { /* downwards */
    double x0, y0, x1, y1, x, from, to;
    const struct side *right; /* from..to: what lies between both is inside */
    int way;
} side;

static int side_order(const void *a, const void *b) {
    const side *p = (const side *)a, *q = (const side *)b;
    return (p->y0 > q->y0) - (p->y0 < q->y0);
}
static int number_order(const void *a, const void *b) {
    const double p = *(const double *)a, q = *(const double *)b;
    return (p > q) - (p < q);
}

typedef struct strips_out { strip *at; size_t n, cap; } strips_out;

/* What lies between a side and the one on its right */
static bool side_ends(side *s, strips_out *o) {
    if (!s->right) return true;
    if (o->n == o->cap) {
        const size_t cap = o->cap ? 2u * o->cap : 256u;
        strip *const more = cap <= (1u << 20) ? (strip *)realloc(o->at, cap * sizeof(*more)) : NULL;
        if (!more) return false;
        o->at = more;
        o->cap = cap;
    }
    const side *const r = s->right;
    const double b = (s->x1 - s->x0) / (s->y1 - s->y0), d = (r->x1 - r->x0) / (r->y1 - r->y0);
    o->at[o->n++] = (strip){ s->x0 - b * s->y0, b, r->x0 - d * r->y0, d, s->from, s->to, 2.0 - least(1.0, most(-1.0, 0.5 * (b + d))), 1, PIECE, 0 };
    s->right = NULL;
    return true;
}

/* What the loops fill, as strips. Between two heights where none of their sides ends or meets another, that is what lies between
 * some of these and others. False if they go around some point the way other than `way`, where the convex ones would not add to them */
static bool solid_strips(side *s, size_t n, int way, int H, strips_out *o) {
    enum { CUTS = 24 };
    double *const ys = (double *)malloc((2u * n + 2u) * sizeof(*ys));
    side **const on = (side **)malloc((n + 1u) * sizeof(*on));
    bool ok = ys && on;
    if (!ok) goto done;
    size_t m = 0, k = 0, next = 0;
    for (size_t i = 0; i < n; i++) {
        ys[m++] = least(H, most(0.0, s[i].y0));
        ys[m++] = least(H, most(0.0, s[i].y1));
    }
    qsort(ys, m, sizeof(*ys), number_order);
    qsort(s, n, sizeof(*s), side_order);
    uint64_t looked = 0;
    for (size_t i = 0; i + 1 < m && ok; i++) {
        if (!(ys[i] < ys[i + 1])) continue;
        while (next < n && s[next].y0 <= ys[i]) on[k++] = &s[next++];
        size_t left = 0;
        for (size_t j = 0; j < k; j++) if (on[j]->y1 > ys[i]) on[left++] = on[j];
        k = left;
        double ends[CUTS];
        int cuts = 0;
        ends[cuts++] = ys[i + 1];
        for (double y0 = ys[i]; cuts && ok;) {
            const double y1 = ends[cuts - 1], mid = 0.5 * (y0 + y1);
            for (size_t j = 0; j < k; j++) on[j]->x = on[j]->x0 + (mid - on[j]->y0) * ((on[j]->x1 - on[j]->x0) / (on[j]->y1 - on[j]->y0));
            for (size_t j = 1; j < k; j++) {
                side *const q = on[j];
                size_t h = j;
                while (h && on[h - 1]->x > q->x) { on[h] = on[h - 1]; h--; }
                on[h] = q;
            }
            looked += k + 1u;
            if (looked > (1u << 26)) { ok = false; break; }
            bool meet = false;
            const double half = 0.5 * (y1 - y0);
            for (size_t j = 1; j < k && !meet && y1 - y0 > 1.0 / 256.0 && cuts < CUTS; j++) {
                const double a = (on[j - 1]->x1 - on[j - 1]->x0) / (on[j - 1]->y1 - on[j - 1]->y0) * half, b = (on[j]->x1 - on[j]->x0) / (on[j]->y1 - on[j]->y0) * half;
                meet = on[j]->x - on[j - 1]->x + 1e-9 < fabs(b - a);
            }
            if (meet) { ends[cuts++] = mid; continue; }
            int around = 0;
            double before = 0.0;
            side *open = NULL;
            for (size_t j = 0; j < k && ok; j++) {
                const double e = (on[j]->x1 - on[j]->x0) / (on[j]->y1 - on[j]->y0) * half;
                /* Two sides along each other can come in any order */
                if (around < 0 && most(on[j]->x - e - (on[j - 1]->x - before), on[j]->x + e - (on[j - 1]->x + before)) > 1e-4) { ok = false; break; }
                const int then = around + on[j]->way * way;
                if (around <= 0 && then > 0) open = on[j];
                if (around > 0 && then <= 0) {
                    if (open->right != on[j] || open->to != y0) { /* else it goes on as it was above */
                        ok = side_ends(open, o);
                        open->right = on[j];
                        open->from = y0;
                    }
                    open->to = y1;
                }
                around = then;
                before = e;
            }
            y0 = y1;
            cuts--;
        }
    }
    for (size_t i = 0; i < n && ok; i++) ok = side_ends(&s[i], o);
done:
    free(ys);
    free(on);
    return ok;
}

/* ---- All together ---- */

typedef struct tag { uint32_t key, id; } tag;

static void tags_sort(tag *a, tag *t, size_t n) { /* three passes: they end up in t */
    for (int shift = 0; shift < 33; shift += 11) {
        uint32_t at[2049] = { 0 };
        for (size_t i = 0; i < n; i++) at[((a[i].key >> shift) & 2047u) + 1u]++;
        for (int i = 0; i < 2048; i++) at[i + 1] += at[i];
        for (size_t i = 0; i < n; i++) t[at[(a[i].key >> shift) & 2047u]++] = a[i];
        tag *const z = a;
        a = t;
        t = z;
    }
}

typedef struct tie { double a; uint32_t id; } tie;
static int tie_order(const void *a, const void *b) {
    const tie *p = (const tie *)a, *q = (const tie *)b;
    if (p->a != q->a) return p->a < q->a ? -1 : 1;
    return (p->id > q->id) - (p->id < q->id);
}

static inline bool strip_same(const strip *p, const strip *q) {
    return p->a == q->a && p->b == q->b && p->c == q->c && p->d == q->d && p->lo == q->lo && p->hi == q->hi && p->turned == q->turned;
}

typedef struct twin { strip s; uint32_t at; } twin;
static int twin_order(const void *a, const void *b) {
    const twin *const p = (const twin *)a, *const q = (const twin *)b;
    const double u[6] = { p->s.b, p->s.c, p->s.d, p->s.lo, p->s.hi, p->s.turned }, v[6] = { q->s.b, q->s.c, q->s.d, q->s.lo, q->s.hi, q->s.turned };
    for (int i = 0; i < 6; i++) if (u[i] != v[i]) return u[i] < v[i] ? -1 : 1;
    return (p->at > q->at) - (p->at < q->at);
}

/* Leaves the first of each strip that is repeated, in the same order. All have the same key and the same a */
static size_t strips_once(strip *v, size_t n) {
    enum { FEW = 16 };
    twin *const t = n > FEW ? (twin *)malloc(n * sizeof(*t)) : NULL;
    size_t left = 0;
    if (t) {
        for (size_t i = 0; i < n; i++) t[i] = (twin){ v[i], (uint32_t)i };
        qsort(t, n, sizeof(*t), twin_order);
        bool *const again = (bool *)calloc(n, sizeof(bool));
        for (size_t i = 1; again && i < n; i++) if (strip_same(&t[i - 1].s, &t[i].s)) again[t[i].at] = true;
        for (size_t i = 0; again && i < n; i++) if (!again[i]) v[left++] = v[i];
        free(again);
        free(t);
        if (again) return left;
    }
    for (size_t i = 0; i < n; i++) {
        bool there = false;
        for (size_t j = 0; j < left && !there; j++) there = strip_same(&v[j], &v[i]);
        if (!there) v[left++] = v[i];
    }
    return left;
}

/* The strips by direction, and those of the same one by where they are. Repeated ones, once: n is how many are left */
static strip *strips_sorted(const strip *from, const loops_part *part, int parts, size_t *n_all) {
    const size_t n = *n_all;
    tag *const tags = (tag *)malloc(2u * n * sizeof(*tags));
    strip *const out = (strip *)malloc(n * sizeof(*out));
    tie *ties = NULL;
    size_t k = 0, cap = 0;
    if (!tags || !out) { free(tags); free(out); return NULL; }
    for (int i = 0; i < parts; i++)
        for (size_t j = 0; j < part[i].n_strips; j++) {
            const size_t id = part[i].strips_at + j;
            tags[k++] = (tag){ (uint32_t)((from[id].key + 1.0) * 0x1p29), (uint32_t)id };
        }
    tag *const t = tags + n;
    tags_sort(tags, t, n);
    for (size_t i = 0; i < n;) {
        size_t j = i + 1;
        while (j < n && t[j].key == t[i].key) j++;
        if (j - i > 1) {
            if (j - i > cap) {
                cap = 2u * (j - i);
                free(ties);
                ties = (tie *)malloc(cap * sizeof(*ties));
            }
            if (!ties) { free(tags); free(out); return NULL; }
            for (size_t h = i; h < j; h++) ties[h - i] = (tie){ from[t[h].id].a, t[h].id };
            qsort(ties, j - i, sizeof(*ties), tie_order);
            for (size_t h = i; h < j; h++) t[h].id = ties[h - i].id;
        }
        i = j;
    }
    size_t left = 0;
    for (size_t i = 0; i < n;) {
        const size_t first = left;
        out[left++] = from[t[i++].id];
        while (i < n && from[t[i].id].key == out[first].key && from[t[i].id].a == out[first].a) out[left++] = from[t[i++].id];
        if (left - first > 1) left = first + strips_once(out + first, left - first);
    }
    *n_all = left;
    free(ties);
    free(tags);
    return out;
}

float *pgb_union_cover(const pgb_path *path, pgb_mat ctm, int W, int H, size_t *stride) {
    enum { PARTS = 32, SOLID_MOST = 1 << 16 };
    if (W <= 0 || H <= 0 || W > (1 << 20) || H > (1 << 20) || path->pts_len > (1u << 23)) return NULL;
    loops_part part[PARTS + 1]; /* and one for what solid_strips makes */
    memset(part, 0, sizeof(part));
    int parts = 0;
    size_t points = 0;
    for (size_t s = 0; s < path->subs_len; s++) points += path->subs[s].count;
    if (!points) return NULL;
    size_t at = 0;
    for (size_t s = 0, first = 0; s < path->subs_len; s++) {
        at += path->subs[s].count;
        if (s + 1 < path->subs_len && at * PARTS < points * (size_t)(parts + 1)) continue;
        part[parts].from = first;
        part[parts].to = first = s + 1;
        if (++parts == PARTS) { part[PARTS - 1].to = path->subs_len; break; }
    }
    float *cov = NULL;
    strip *sorted = NULL;
    side *sides = NULL;
    strip *strips = (strip *)malloc(points * sizeof(*strips));
    double twice = 0.0; /* the area, all together: its sign is that of what is not a hole */
    for (size_t s = 0; s < path->subs_len; s++) {
        const pgb_pt *const p = path->pts + path->subs[s].start;
        for (uint32_t i = 2; i < path->subs[s].count; i++) twice += ((double)p[i - 1].x - p[0].x) * ((double)p[i].y - p[0].y) - ((double)p[i - 1].y - p[0].y) * ((double)p[i].x - p[0].x);
    }
    const int way = twice * (ctm.a * ctm.d - ctm.b * ctm.c) > 0.0 ? 1 : -1;
    box near[HOLES_MOST];
    loops_ctx l = { path, ctm, W, H, way, strips, part, near, 0 };
    size_t n = 0, n_sides = 0;
    double joined = 0.0;
    bool ok = strips != NULL, wide = false;
    for (int again = 0; ok && again < 2; again++) {
        size_t start = 0;
        for (int i = 0; i < parts; i++) {
            loops_part *const t = &part[i];
            const loops_part fresh = { .from = t->from, .to = t->to, .strips_at = start, .solid = t->solid, .solid_len = t->solid_len, .solid_cap = t->solid_cap, .len_cap = t->len_cap };
            *t = fresh;
            for (size_t s = t->from; s < t->to; s++) start += path->subs[s].count;
        }
        pgb_parallel_for_all_cpus_work(parts, (uint64_t)points * 20u, loops_task, &l);
        n = n_sides = 0;
        joined = 0.0;
        wide = false;
        for (int i = 0; i < parts; i++) {
            ok = ok && part[i].ok;
            n += part[i].n_strips;
            n_sides += part[i].n_solid;
            joined += part[i].joined;
            wide = wide || part[i].wide;
        }
        /* If there is more than convex shapes and some others, this is not for it */
        ok = ok && n && n_sides <= SOLID_MOST && n_sides * 8u <= points;
        if (!ok || !n_sides || again) break;
        for (int i = 0; i < parts; i++) {
            const dot *p = part[i].solid;
            for (size_t j = 0; j < part[i].n_len; p += part[i].solid_len[j++]) {
                double turn = 0.0;
                for (uint32_t h = 2; h < part[i].solid_len[j]; h++) turn += (p[h - 1].x - p[0].x) * (p[h].y - p[0].y) - (p[h - 1].y - p[0].y) * (p[h].x - p[0].x);
                if (turn * way > 0.0) continue; /* it needs no other */
                const box q = box_of(p, part[i].solid_len[j]);
                if (l.n_near < HOLES_MOST) { near[l.n_near++] = q; continue; }
                box *const z = &near[HOLES_MOST - 1]; /* this one takes the rest */
                *z = (box){ least(z->x0, q.x0), least(z->y0, q.y0), most(z->x1, q.x1), most(z->y1, q.y1) };
            }
        }
        if (!l.n_near) break;
    }
    if (!ok) goto done;
    if (n_sides) {
        sides = (side *)malloc(n_sides * sizeof(*sides));
        ok = sides != NULL;
        size_t k = 0;
        for (int i = 0; i < parts && ok; i++) {
            const dot *p = part[i].solid;
            for (size_t j = 0; j < part[i].n_len; p += part[i].solid_len[j++]) {
                const uint32_t len = part[i].solid_len[j];
                for (uint32_t h = 0; h < len; h++) {
                    const dot a = p[h], b = p[h + 1 < len ? h + 1 : 0];
                    if (a.y < b.y) sides[k++] = (side){ .x0 = a.x, .y0 = a.y, .x1 = b.x, .y1 = b.y, .way = -1 };
                    else if (b.y < a.y) sides[k++] = (side){ .x0 = b.x, .y0 = b.y, .x1 = a.x, .y1 = a.y, .way = 1 };
                }
            }
        }
        strips_out more = { NULL, 0, 0 };
        ok = ok && solid_strips(sides, k, way, H, &more);
        strip *const both = ok ? (strip *)realloc(strips, (points + more.n) * sizeof(*both)) : NULL;
        ok = both != NULL;
        if (both) {
            strips = both;
            if (more.n) memcpy(strips + points, more.at, more.n * sizeof(*both));
            part[parts].strips_at = points;
            part[parts].n_strips = more.n;
            n += more.n;
        }
        free(more.at);
        if (!ok) goto done;
    }
    sorted = strips_sorted(strips, part, parts + 1, &n);
    const int down = (H + BLOCK - 1) / BLOCK;
    *stride = (size_t)((W + BLOCK - 1) / BLOCK) * BLOCK;
    cov = (float *)calloc(*stride * (size_t)down * BLOCK, sizeof(*cov));
    ok = sorted && cov;
    if (!ok) goto done;
    double touched = 0.0; /* pixels by all of them */
    for (size_t i = 0; i < n; i++) touched += (sorted[i].hi - sorted[i].lo) * (1.5 + strip_width(&sorted[i]));
    const double most_work = 2e7 * W * H;
    const bool exact = touched * touched <= most_work;
    ok = exact || (n > 4096u && joined * joined <= most_work);
    if (!ok) goto done;
    union_ctx u = { .all = sorted, .n = n, .W = W, .H = H, .stride = *stride, .wide = wide, .exact = exact, .cov = cov };
    pgb_parallel_for_all_cpus_work(down, (uint64_t)n * 1000u, union_row_task, &u);
    ok = !atomic_load(&u.failed);
done:
    for (int i = 0; i < parts; i++) {
        free(part[i].solid);
        free(part[i].solid_len);
    }
    free(strips);
    free(sorted);
    free(sides);
    if (ok) return cov;
    free(cov);
    return NULL;
}
