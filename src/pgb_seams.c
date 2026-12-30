/* Opaque shapes that share a side. Each covers part of the pixels that the side goes through, and mixing them one after another, as
 * if where they lie within a pixel had nothing to do, lets the background show through a seam that is not there. Where the paths
 * say so, what each one leaves of the others and of the background is kept for those pixels, and nothing else shows. */
#include "pgb_internal.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

enum { STRIP = 32, PARTS = 6, SAYS = 4, STRIP_MOST = 1 << 15 };

/* What a pixel has: `u` of it is still of the colour q, and each part, of the shape that was painted there. All is premultiplied */
typedef struct seam_part { float a; uint32_t who; uint8_t c[4]; } seam_part; /* who: the shape, and above which half of it */
typedef struct seam_px {
    uint16_t x, y;
    uint8_t seen[4];    /* its bytes when that was written: if they are others, something else was painted */
    uint32_t taken;     /* by which shape it was, the last time, and */
    uint32_t at;        /* where in the list of those that it took */
    float u;
    uint8_t q[4];
    uint32_t n;
    seam_part part[PARTS];
} seam_px;

/* And what is needed of one while a shape is painted */
typedef struct seam_took {
    uint32_t px, old;
    uint32_t with[SAYS]; /* the shapes that share a side with that one here, */
    uint8_t same[SAYS], half[SAYS], n_says; /* and if they are on the same side */
    uint8_t two[2][4];   /* the shape has these colors, */
    float cut;           /* and this is the part of the pixel that is of the first one; or less than 0 */
} seam_took;

typedef struct seam_strip {
    uint32_t *slot; /* 1 more than the index in px, or 0 */
    uint32_t slots, n, cap, n_took, cap_took, run;
    seam_px *px;
    seam_took *took;
} seam_strip;

struct pgb_seams { int w, n; seam_strip strip[]; };

pgb_seams *pgb_seams_new(int w, int h) {
    const int n = (h + STRIP - 1) / STRIP;
    pgb_seams *const s = (pgb_seams *)calloc(1, sizeof(*s) + (size_t)n * sizeof(seam_strip));
    if (s) { s->w = w; s->n = n; }
    return s;
}

void pgb_seams_free(pgb_seams *s) {
    if (!s) return;
    for (int i = 0; i < s->n; i++) { free(s->strip[i].slot); free(s->strip[i].px); free(s->strip[i].took); }
    free(s);
}

static inline uint32_t seam_hash(int x, int y) {
    uint32_t h = (uint32_t)x * 0x9e3779b1u ^ (uint32_t)y * 0x85ebca77u;
    return h ^ h >> 15;
}

static bool strip_grow(seam_strip *t) {
    const uint32_t cap = t->cap ? 2u * t->cap : 128u, slots = 2u * cap;
    if (cap > STRIP_MOST) return false;
    seam_px *const px = (seam_px *)realloc(t->px, cap * sizeof(*px));
    if (!px) return false;
    t->px = px;
    uint32_t *const slot = (uint32_t *)calloc(slots, sizeof(*slot));
    if (!slot) return false;
    free(t->slot);
    t->slot = slot;
    t->slots = slots;
    t->cap = cap;
    for (uint32_t i = 0; i < t->n; i++) {
        uint32_t h = seam_hash(px[i].x, px[i].y) & (slots - 1u);
        while (slot[h]) h = (h + 1u) & (slots - 1u);
        slot[h] = i + 1u;
    }
    return true;
}

/* NULL if there is no room */
static seam_px *strip_at(seam_strip *t, int x, int y) {
    if (t->n == t->cap && !strip_grow(t)) return NULL;
    uint32_t h = seam_hash(x, y) & (t->slots - 1u);
    for (; t->slot[h]; h = (h + 1u) & (t->slots - 1u)) {
        seam_px *const p = &t->px[t->slot[h] - 1u];
        if (p->x == x && p->y == y) return p;
    }
    seam_px *const p = &t->px[t->n];
    p->x = (uint16_t)x;
    p->y = (uint16_t)y;
    p->taken = 0;
    p->n = 0;
    p->u = 0.0f;
    memset(p->seen, 0, 4);
    t->slot[h] = ++t->n;
    return p;
}

static inline uint32_t who_is(uint32_t shape, uint32_t half) { return (shape & 0x3fffffffu) | half << 30; }
static inline uint32_t shape_of(uint32_t who) { return who & 0x3fffffffu; }
static inline uint32_t half_of(uint32_t who) { return who >> 30; }
static inline uint32_t bytes_of(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }

static void strip_take(seam_strip *t, const pgb_surface *s, const pgb_seam *e, uint32_t shape, int y0, int y1) {
    const double ax = e->x0, ay = e->y0, bx = e->x1, by = e->y1;
    const double turn = by > ay ? (bx - ax) / (by - ay) : 0.0;
    for (int y = PGB_MAX(y0, (int)ay); y < y1 && y < by; y++) {
        const double p = ay < y ? ax + (y - ay) * turn : ax, q = by > y + 1 ? ax + (y + 1 - ay) * turn : bx;
        const double l = PGB_MIN(p, q), r = PGB_MAX(p, q);
        if (!(r > 0.0) || !(l < s->w)) continue;
        const int x0 = PGB_MAX((int)l, 0), x1 = r < s->w ? PGB_MAX((int)ceil(r), x0 + 1) : s->w;
        int cx0 = 0, cx1 = s->w;
        const uint8_t *const clip = s->clip ? pgb_surf_clip_row(s, y, &cx0, &cx1) : NULL;
        if (s->clip && !clip) continue;
        for (int x = PGB_MAX(x0, cx0); x < PGB_MIN(x1, cx1); x++) {
            if (clip && clip[x - cx0] != 255) continue;
            seam_px *const at = strip_at(t, x, y);
            if (!at) return;
            uint8_t *const px = s->rgba + ((size_t)y * (size_t)s->w + (size_t)x) * 4u;
            if (at->taken != shape) {
                if (t->n_took == t->cap_took) {
                    const uint32_t cap = t->cap_took ? 2u * t->cap_took : 64u;
                    seam_took *const more = (seam_took *)realloc(t->took, cap * sizeof(*more));
                    if (!more) return;
                    t->took = more;
                    t->cap_took = cap;
                }
                const uint32_t is = bytes_of(px);
                if (!at->taken || bytes_of(at->seen) != is) {
                    at->n = 0;
                    at->u = 1.0f;
                    memcpy(at->q, px, 4);
                }
                at->taken = shape;
                at->at = t->n_took;
                seam_took *const k = &t->took[t->n_took++];
                k->px = (uint32_t)(at - t->px);
                k->old = is;
                k->n_says = 0;
                k->cut = -1.0f;
                memset(px, 0, 4);
            }
            seam_took *const k = &t->took[at->at];
            if (e->two) {
                k->cut = (float)(e->y0 == e->y1 ? ay - y : x + 1 - ax);
                memcpy(k->two, e->ink, sizeof(k->two));
            }
            if (k->n_says < SAYS) {
                k->with[k->n_says] = e->with;
                k->half[k->n_says] = e->half;
                k->same[k->n_says++] = e->same;
            }
        }
    }
}

/* `b` of the pixel is of a new shape. What it covers of each of the others is what the sides that they share say */
static void seam_cover(seam_px *p, const seam_took *t, float b, const uint8_t ink[4], uint32_t shape) {
    float left = b;
    bool known = false, locked[PARTS] = { false };
    for (int k = 0; k < t->n_says; k++) {
        for (uint32_t i = 0; i < p->n; i++) {
            if (shape_of(p->part[i].who) != shape_of(t->with[k])) continue;
            known = locked[i] = true;
            const uint32_t half = half_of(p->part[i].who);
            if (half ? half == t->half[k] : t->same[k]) {
                const float o = PGB_MIN(p->part[i].a, left);
                p->part[i].a -= o;
                left -= o;
            }
        }
    }
    if (known) {
        const float o = PGB_MIN(p->u, left);
        p->u -= o;
        left -= o;
        for (int again = 0; again < 2 && left > 0.0f; again++) {
            float sum = 0.0f;
            for (uint32_t i = 0; i < p->n; i++) if (locked[i] == (again == 1)) sum += p->part[i].a;
            if (!(sum > 0.0f)) continue;
            const float f = PGB_MIN(1.0f, left / sum);
            for (uint32_t i = 0; i < p->n; i++) if (locked[i] == (again == 1)) p->part[i].a -= p->part[i].a * f;
            left -= f * sum;
        }
    } else {
        p->u *= 1.0f - b;
        for (uint32_t i = 0; i < p->n; i++) p->part[i].a *= 1.0f - b;
    }
    uint32_t n = 0;
    for (uint32_t i = 0; i < p->n; i++) if (p->part[i].a > 0.001f) p->part[n++] = p->part[i];
    if (n == PARTS) { /* the two oldest are one from now on */
        seam_part *const f = &p->part[0], *const g = &p->part[1];
        const float a = f->a + g->a;
        for (int k = 0; k < 3; k++) f->c[k] = (uint8_t)((f->c[k] * f->a + g->c[k] * g->a) / a + 0.5f);
        f->a = a;
        f->who = 0;
        memmove(g, g + 1, (size_t)(PARTS - 2) * sizeof(*g));
        n--;
    }
    p->part[n].a = b;
    p->part[n].who = who_is(shape, 0);
    memcpy(p->part[n].c, ink, sizeof(p->part[n].c));
    p->n = n + 1u;
    if (known && p->u < 0.0025f * (float)(n + 1)) p->u = 0.0f; /* each comes rounded to a byte */
}

/* A shape that is all over the pixel, with a color on each side of a line. False if what was painted is not that */
static bool seam_halves(seam_px *p, const seam_took *t, const uint8_t *px, uint32_t shape) {
    if (px[3] != 255 || !(t->cut > 0.0f && t->cut < 1.0f)) return false;
    for (int k = 0; k < 3; k++) if (fabsf(t->cut * t->two[0][k] + (1.0f - t->cut) * t->two[1][k] - px[k]) > 1.5f) return false;
    p->u = 0.0f;
    p->n = 2;
    for (int i = 0; i < 2; i++) {
        p->part[i] = (seam_part){ .a = i ? 1.0f - t->cut : t->cut, .who = who_is(shape, (uint32_t)i + 1u) };
        memcpy(p->part[i].c, t->two[i], 3);
        p->part[i].c[3] = 255;
    }
    return true;
}

static void strip_give(seam_strip *t, const pgb_surface *s, const uint8_t *ink, uint32_t shape) {
    for (uint32_t i = 0; i < t->n_took; i++) {
        const seam_took *const k = &t->took[i];
        seam_px *const p = &t->px[k->px];
        uint8_t *const px = s->rgba + ((size_t)p->y * (size_t)s->w + (size_t)p->x) * 4u;
        if (px[3] == 0) {
            memcpy(px, &k->old, 4);
            memcpy(p->seen, &k->old, 4);
        } else if (ink || !seam_halves(p, k, px, shape)) {
            uint8_t own[4] = { 0, 0, 0, 255 };
            for (int k = 0; !ink && k < 3; k++) own[k] = (uint8_t)PGB_MIN((px[k] * 255u + px[3] / 2u) / px[3], 255u);
            seam_cover(p, k, (float)px[3] * (1.0f / 255.0f), ink ? ink : own, shape);
            float sum = p->u, v[4];
            for (int k = 0; k < 4; k++) v[k] = p->u * p->q[k];
            for (uint32_t j = 0; j < p->n; j++) {
                sum += p->part[j].a;
                for (int k = 0; k < 4; k++) v[k] += p->part[j].a * p->part[j].c[k];
            }
            const float f = sum > 0.0f ? 1.0f / sum : 0.0f;
            for (int k = 0; k < 4; k++) px[k] = p->seen[k] = (uint8_t)PGB_MIN(v[k] * f + 0.5f, 255.0f);
        } else {
            memcpy(p->seen, px, 4);
        }
    }
    t->n_took = 0;
}

/* The strips of the rows [y0, y1) that these lines go through */
static void seam_strips(const pgb_seams *m, const pgb_seam *e, size_t n, int y0, int y1, int *first, int *end) {
    float lo = (float)y1, hi = (float)y0;
    for (size_t k = 0; k < n; k++) { lo = PGB_MIN(lo, e[k].y0); hi = PGB_MAX(hi, e[k].y1); }
    *first = (int)PGB_MAX(lo, (float)PGB_MAX(y0, 0)) / STRIP;
    *end = hi > 0.0f ? PGB_MIN((int)PGB_MIN(hi, (float)y1) / STRIP + 1, m->n) : 0;
}

/* Before the shape is painted in the rows [y0, y1): the pixels that its seams go through are left empty, to see what it covers.
 * Each strip of 32 rows is of one thread at a time */
void pgb_seams_take(pgb_seams *m, const pgb_surface *s, const pgb_seam *e, size_t n, uint32_t run, uint32_t shape, int y0, int y1) {
    int first, end;
    seam_strips(m, e, n, y0, y1, &first, &end);
    for (int i = first; i < end && i * STRIP < y1; i++) {
        seam_strip *const t = &m->strip[i];
        if (t->run == run) continue;
        if (t->n) memset(t->slot, 0, t->slots * sizeof(*t->slot));
        t->n = 0;
        t->run = run;
    }
    y0 = PGB_MAX(y0, 0);
    y1 = PGB_MIN(y1, s->h);
    for (size_t k = 0; k < n; k++) {
        const int a = e[k].y0 > (float)y0 ? (int)PGB_MIN(e[k].y0, (float)y1) : y0, b = e[k].y1 < (float)y1 ? (int)ceilf(PGB_MAX(e[k].y1, 0.0f)) : y1;
        for (int i = a / STRIP; i * STRIP < b; i++) strip_take(&m->strip[i], s, &e[k], shape, PGB_MAX(a, i * STRIP), PGB_MIN(b, (i + 1) * STRIP));
    }
}

/* And after it. rgb: its colour, or NULL if it has several */
void pgb_seams_give(pgb_seams *m, const pgb_surface *s, const pgb_seam *e, size_t n, const float rgb[3], uint32_t shape, int y0, int y1) {
    uint8_t ink[4] = { 0, 0, 0, 255 };
    for (int k = 0; rgb && k < 3; k++) ink[k] = (uint8_t)(PGB_MIN(PGB_MAX(rgb[k], 0.0f), 1.0f) * 255.0f + 0.5f);
    int first, end;
    seam_strips(m, e, n, y0, y1, &first, &end);
    for (int i = first; i < end && i * STRIP < y1; i++) strip_give(&m->strip[i], s, rgb ? ink : NULL, shape);
}
