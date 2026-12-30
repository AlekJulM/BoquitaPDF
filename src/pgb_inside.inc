/* Included by pgb_rast.c. What is painted within a clip changes only the part of a pixel that is inside of it.
 *
 * Of a pixel that the clip lets through in part, a, the page has the mean P of what is inside, Q, and what is outside. A paint
 * that turns Q into Q' leaves P + a (Q' - Q). To blend it with P instead, as if the background were everywhere in the pixel, is
 * right only for the first one: with each one after it the background is seen again, and it had to be covered.
 *
 * No painter has to know. Where the clip has a rim they find Q in place of P, and they leave Q + a (Q' - Q), as with any clip:
 * what they add is what the page takes. Q is kept for the paints that come within the same clip, or within one cut out of it.
 * It is of no use once something else changed the pixel, which is told by its bytes.
 *
 * Two rectangles may meet within a pixel, as the halves of a picture do. What is outside of the first one is known then, from P
 * and Q, and the second one is painted on that: it does not see the first. */

enum { INSIDE_TILE = 8, INSIDE_SLAB = 1024 /* tiles */, INSIDE_FEW = 128, INSIDE_ONE = 64 /* parts of a level */ };

typedef struct inside_px { uint32_t clip, seen; int16_t q[4]; uint8_t part[4]; } inside_px; /* part: of the pixel, x0 y0 x1 y1, if the clip is a rectangle */

/* The tiles come out of a few blocks. One by one, from many threads, they had the system stop them all again and again */
struct pgb_inside {
    int cols, rows;
    atomic_uint taken;
    inside_px *_Atomic *slabs;
    inside_px *_Atomic tiles[];
};

void pgb_inside_begin(pgb_surface *s) {
    if (s->inside || !s->rgba || s->rgba16 || s->w <= 0 || s->h <= 0) return;
    const int cols = (s->w + INSIDE_TILE - 1) / INSIDE_TILE, rows = (s->h + INSIDE_TILE - 1) / INSIDE_TILE;
    const size_t n = (size_t)cols * (size_t)rows;
    struct pgb_inside *in = (struct pgb_inside *)calloc(1, sizeof(*in) + (n + n / INSIDE_SLAB + 1u) * sizeof(in->tiles[0]));
    if (!in) return;
    in->cols = cols;
    in->rows = rows;
    in->slabs = in->tiles + n;
    s->inside = in;
}

void pgb_inside_end(pgb_surface *s) {
    struct pgb_inside *const in = s->inside;
    s->inside = NULL;
    if (!in) return;
    for (size_t i = 0; i <= (size_t)in->cols * (size_t)in->rows / INSIDE_SLAB; i++) free(in->slabs[i]);
    free(in);
}

/* The k-th one */
static inside_px *inside_new_tile(struct pgb_inside *in, unsigned k) {
    enum { PX = INSIDE_TILE * INSIDE_TILE };
    if (k >= (unsigned)in->cols * (unsigned)in->rows) return NULL; /* after some for which there was no memory */
    inside_px *_Atomic *const at = &in->slabs[k / INSIDE_SLAB];
    inside_px *slab = atomic_load_explicit(at, memory_order_acquire);
    if (!slab) {
        inside_px *const made = (inside_px *)calloc((size_t)PGB_MIN((unsigned)in->cols * (unsigned)in->rows, (unsigned)INSIDE_SLAB) * PX, sizeof(*made));
        if (!made) return NULL;
        if (atomic_compare_exchange_strong_explicit(at, &slab, made, memory_order_acq_rel, memory_order_acquire)) slab = made;
        else free(made);
    }
    inside_px *const tile = slab + (size_t)(k % INSIDE_SLAB) * PX;
    pgb_own_pages(tile, PX * sizeof(*tile)); /* it will be read before it is written */
    return tile;
}

static inside_px k_inside_busy;

/* Two threads never paint the same pixel, but they may meet in a tile. One makes it, and the other waits: there are as many as
 * there may be, and what is kept can not depend on who came first */
static inside_px *inside_meet(struct pgb_inside *in, inside_px *_Atomic *at) {
    inside_px *t = NULL;
    if (atomic_compare_exchange_strong_explicit(at, &t, &k_inside_busy, memory_order_acquire, memory_order_acquire)) {
        t = inside_new_tile(in, atomic_fetch_add_explicit(&in->taken, 1u, memory_order_relaxed));
        atomic_store_explicit(at, t, memory_order_release);
        return t;
    }
    while (t == &k_inside_busy) {
        sched_yield();
        t = atomic_load_explicit(at, memory_order_acquire);
    }
    return t;
}

static inline inside_px *inside_at(struct pgb_inside *in, int x, int y) {
    inside_px *_Atomic *const at = &in->tiles[(size_t)(y / INSIDE_TILE) * (size_t)in->cols + (size_t)(x / INSIDE_TILE)];
    inside_px *t = atomic_load_explicit(at, memory_order_acquire);
    if (PGB_UNLIKELY(!t || t == &k_inside_busy) && !(t = inside_meet(in, at))) return NULL;
    return t + (y % INSIDE_TILE) * INSIDE_TILE + x % INSIDE_TILE;
}

/* Which one of the clips that the rim comes from, itself being the first, left there what is known of the inside of the pixel. -1: none */
static inline int inside_known(const inside_px *px, const pgb_rim *rim, uint32_t page) {
    if (px->clip == 0u || px->seen != page) return -1;
    if (px->clip == rim->id) return 0;
    for (int k = 0; k < PGB_RIM_UP; k++) if (px->clip == rim->up[k]) return k + 1;
    return -1;
}

static inline uint8_t inside_level(int q) { return (uint8_t)PGB_MIN(PGB_MAX((q + INSIDE_ONE / 2) >> 6, 0), 255); }

/* What part of a pixel is in a rectangle. All of it if there is no such */
static inline void inside_part(const float *edge, int x, int y, uint8_t part[4]) {
    for (int k = 0; k < 4; k++) part[k] = !edge ? (k < 2 ? 0 : 255) : (uint8_t)(pgb_clampf(edge[k] - (float)(k & 1 ? y : x), 0.0f, 1.0f) * 255.0f + 0.5f);
}

/* What is outside of the last clip, if it is a rectangle and this part of the pixel is all outside of it */
static bool inside_beside(const inside_px *px, const uint8_t part[4], const uint8_t page[4], int16_t q[4]) {
    const uint8_t *const o = px->part;
    if (o[2] <= o[0] || o[3] <= o[1] || part[2] <= part[0] || part[3] <= part[1]) return false;
    if (part[0] + 1 < o[2] && o[0] + 1 < part[2] && part[1] + 1 < o[3] && o[1] + 1 < part[3]) return false;
    const int in = ((o[2] - o[0]) * (o[3] - o[1]) + 127) / 255, out = 255 - in;
    if (out <= 0) return false;
    for (int k = 3; k >= 0; k--) {
        const int v = ((int)page[k] * 255 * INSIDE_ONE - px->q[k] * in) / out;
        q[k] = (int16_t)PGB_MIN(PGB_MAX(v, 0), k < 3 ? (int)q[3] : 255 * INSIDE_ONE);
    }
    return true;
}

typedef struct inside_one { inside_px *px; uint8_t *at; uint32_t page; int16_t q[4]; uint8_t shown[4], a, part[4]; } inside_one;
typedef struct inside_set { size_t n, cap; inside_one *one, few[INSIDE_FEW]; } inside_set;

/* The inside of a pixel takes the place of what the page has there. Whose it is, as in inside_known */
static inline int inside_show(inside_one *o, const pgb_rim *rim, bool box) {
    memcpy(&o->page, o->at, 4);
    memcpy(o->shown, o->at, 4);
    const int whose = inside_known(o->px, rim, o->page);
    if (whose >= 0) memcpy(o->q, o->px->q, sizeof(o->q));
    if (whose >= 0 || (box && o->px->clip != 0u && o->px->seen == o->page && inside_beside(o->px, o->part, o->shown, o->q))) {
        o->shown[3] = inside_level(o->q[3]);
        for (int k = 0; k < 3; k++) o->shown[k] = PGB_MIN(inside_level(o->q[k]), o->shown[3]);
        memcpy(o->at, o->shown, 4);
    } else {
        for (int k = 0; k < 4; k++) o->q[k] = (int16_t)(o->shown[k] * INSIDE_ONE);
    }
    return whose;
}

/* The painter finds the inside of the pixels of the rim in the box. False if there are none, and there is nothing to give */
static bool inside_take(const pgb_surface *s, int x0, int y0, int x1, int y1, inside_set *set) {
    if (!s->inside || !s->clip || !s->clip_of || s->rgba16) return false;
    pgb_rim *const rim = pgb_mask_ref_rim(s->clip_of);
    if (!rim || rim->of != s->clip) return false;
    y0 = PGB_MAX(y0, rim->y0);
    y1 = PGB_MIN(y1, rim->y0 + rim->h);
    if (y0 >= y1 || x0 >= x1) return false;
    const float *const edge = pgb_mask_ref_edges(s->clip_of);
    set->n = 0;
    set->cap = INSIDE_FEW;
    set->one = set->few;
    uintptr_t own = 0; /* the last page of memory that was made sure to be of the surface */
    for (int y = y0; y < y1; y++) {
        const pgb_rim_px *end, *i = pgb_rim_row(rim, y - rim->y0, &end);
        for (const pgb_rim_px *to = end; to - i > 8;) { /* the first one from x0 on */
            const pgb_rim_px *const mid = i + (to - i) / 2;
            if ((int)mid->x < x0) i = mid; else to = mid;
        }
        for (; i < end; i++) {
            const pgb_rim_px p = *i;
            if ((int)p.x < x0) continue;
            if ((int)p.x >= x1) break;
            if (set->n == set->cap) {
                inside_one *const more = (inside_one *)malloc(set->cap * 4u * sizeof(*more));
                if (!more) return true;
                memcpy(more, set->one, set->n * sizeof(*more));
                if (set->one != set->few) free(set->one);
                set->one = more;
                set->cap *= 4u;
            }
            inside_one *const o = &set->one[set->n];
            if (!(o->px = inside_at(s->inside, (int)p.x, y))) continue;
            o->at = s->rgba + ((size_t)y * (size_t)s->w + p.x) * 4u;
            o->a = (uint8_t)p.a;
            if (((uintptr_t)o->at | 4095u) != own) {
                pgb_own_pages(o->at, 1);
                own = (uintptr_t)o->at | 4095u;
            }
            inside_part(edge, (int)p.x, y, o->part);
            const int whose = inside_show(o, rim, edge != NULL);
            if (whose > PGB_RIM_UP / 2) o->px->clip = rim->id; /* it would be forgotten if nothing more changes the pixel */
            set->n++;
        }
    }
    return set->n > 0;
}

/* What it left goes to the page, and to the inside. The page less its part of the inside is what is outside, and stays */
static void inside_give(const pgb_surface *s, inside_set *set) {
    const uint32_t id = pgb_mask_ref_rim(s->clip_of)->id;
    for (size_t i = 0; i < set->n; i++) {
        const inside_one *const o = &set->one[i];
        if (memcmp(o->at, o->shown, 4) == 0) { memcpy(o->at, &o->page, 4); continue; }
        uint8_t page[4];
        memcpy(page, &o->page, 4);
        for (int k = 3; k >= 0; k--) {
            const int more = (int)o->at[k] - (int)o->shown[k];
            const int p = page[k] + more, all = more * 255 * INSIDE_ONE;
            const int q = o->q[k] + (all + (all < 0 ? -(int)o->a / 2 : o->a / 2)) / o->a;
            page[k] = (uint8_t)PGB_MIN(PGB_MAX(p, 0), k < 3 ? (int)page[3] : 255);
            o->px->q[k] = (int16_t)PGB_MIN(PGB_MAX(q, INT16_MIN), INT16_MAX);
        }
        memcpy(o->at, page, 4);
        memcpy(&o->px->seen, page, 4);
        o->px->clip = id;
        memcpy(o->px->part, o->part, 4);
    }
    if (set->one != set->few) free(set->one);
}

/* The same for a paint that is not of one strip: a big one is taken, and given, by many threads */
typedef struct pgb_inside_all { const pgb_surface *s; int box[4], n, rows; inside_set one, *many; bool *any; } inside_all;

static void inside_take_task(int i, int wid, void *v) {
    (void)wid;
    inside_all *const a = (inside_all *)v;
    const int y0 = a->box[1] + i * a->rows;
    a->any[i] = inside_take(a->s, a->box[0], y0, a->box[2], PGB_MIN(y0 + a->rows, a->box[3]), &a->many[i]);
}

static void inside_give_task(int i, int wid, void *v) {
    (void)wid;
    inside_all *const a = (inside_all *)v;
    if (a->any[i]) inside_give(a->s, &a->many[i]);
}

static inline uint64_t inside_work(const inside_all *a) { return (uint64_t)a->s->clip_w * (uint64_t)(a->box[3] - a->box[1]) / 4u; }

static bool inside_take_all(const pgb_surface *s, const int box[4], int nthreads, inside_all *a) {
    a->many = NULL;
    if (!s->inside || !s->clip || !s->clip_of || s->rgba16) return false;
    int cx0, cy0, cx1, cy1;
    pgb_surf_clip_bounds(s, &cx0, &cy0, &cx1, &cy1);
    a->s = s;
    a->box[0] = PGB_MAX(box[0], cx0); a->box[1] = PGB_MAX(box[1], cy0);
    a->box[2] = PGB_MIN(box[2], cx1); a->box[3] = PGB_MIN(box[3], cy1);
    if (a->box[0] >= a->box[2] || a->box[1] >= a->box[3]) return false;
    if (nthreads > 1 && pgb_parallel_worth(inside_work(a), nthreads)) {
        a->rows = PGB_RIM_ROWS;
        a->n = (a->box[3] - a->box[1] + a->rows - 1) / a->rows;
        a->many = (inside_set *)malloc((size_t)a->n * (sizeof(inside_set) + sizeof(bool)));
        if (a->many) {
            a->any = (bool *)(a->many + a->n);
            pgb_parallel_for_work(a->n, nthreads, inside_work(a), inside_take_task, a);
            return true;
        }
    }
    return inside_take(s, a->box[0], a->box[1], a->box[2], a->box[3], &a->one);
}

static void inside_give_all(inside_all *a, int nthreads) {
    if (!a->many) { inside_give(a->s, &a->one); return; }
    pgb_parallel_for_work(a->n, nthreads, inside_work(a), inside_give_task, a);
    free(a->many);
}

struct pgb_inside_all *pgb_inside_open(const pgb_surface *s, const int box[4], int nthreads) {
    if (!s->inside || !s->clip || !s->clip_of || s->rgba16) return NULL;
    inside_all *const a = (inside_all *)malloc(sizeof(*a));
    if (a && inside_take_all(s, box, nthreads, a)) return a;
    free(a);
    return NULL;
}

void pgb_inside_close(struct pgb_inside_all *a, int nthreads) {
    if (!a) return;
    inside_give_all(a, nthreads);
    free(a);
}

/* The box of a path, `pad` pixels wider */
static void inside_path_box(const pgb_surface *s, const pgb_path *path, pgb_mat m, double pad, int box[4]) {
    double x0 = 1e30, y0 = 1e30, x1 = -1e30, y1 = -1e30;
    bool known = !path->has_deferred_cubics && isfinite(pad);
    for (size_t i = 0; known && i < path->pts_len; i++) {
        double x, y;
        pgb_mat_apply(m, path->pts[i].x, path->pts[i].y, &x, &y);
        known = isfinite(x) && isfinite(y);
        x0 = PGB_MIN(x0, x); x1 = PGB_MAX(x1, x);
        y0 = PGB_MIN(y0, y); y1 = PGB_MAX(y1, y);
    }
    if (!known) { box[0] = box[1] = 0; box[2] = s->w; box[3] = s->h; return; }
    box[0] = (int)pgb_clampd(floor(x0 - pad) - 1.0, 0.0, s->w); box[1] = (int)pgb_clampd(floor(y0 - pad) - 1.0, 0.0, s->h);
    box[2] = (int)pgb_clampd(ceil(x1 + pad) + 1.0, 0.0, s->w); box[3] = (int)pgb_clampd(ceil(y1 + pad) + 1.0, 0.0, s->h);
}

/* All that is inside the clip has this colour, premultiplied */
void pgb_inside_set(pgb_surface *s, const uint8_t color[4]) {
    if (!s->inside || !s->clip || !s->clip_of || s->rgba16) return;
    pgb_rim *const rim = pgb_mask_ref_rim(s->clip_of);
    if (!rim || rim->of != s->clip) return;
    const float *const edge = pgb_mask_ref_edges(s->clip_of);
    for (int y = 0; y < rim->h; y++) {
        const pgb_rim_px *end;
        for (const pgb_rim_px *i = pgb_rim_row(rim, y, &end); i < end; i++) {
            const int x = (int)i->x;
            inside_px *const p = inside_at(s->inside, x, rim->y0 + y);
            if (!p) return;
            p->clip = rim->id;
            inside_part(edge, x, rim->y0 + y, p->part);
            memcpy(&p->seen, s->rgba + ((size_t)(rim->y0 + y) * (size_t)s->w + (size_t)x) * 4u, 4);
            for (int k = 0; k < 4; k++) p->q[k] = (int16_t)(color[k] * INSIDE_ONE);
        }
    }
}

/* A rectangle is to have this colour, premultiplied, all of it: it is painted between these two. There is no clip for it. NULL if
 * there is nothing to do after it */
struct pgb_inside_box { inside_set set; uint32_t id; };

struct pgb_inside_box *pgb_inside_open_box(pgb_surface *s, uint32_t id, const float box[4]) {
    if (!s->inside || !s->rgba || s->rgba16) return NULL;
    const int x0 = PGB_MAX(pgb_ifloorf(box[0]), 0), x1 = PGB_MIN(pgb_iceilf(box[2]), s->w);
    const int y0 = PGB_MAX(pgb_ifloorf(box[1]), 0), y1 = PGB_MIN(pgb_iceilf(box[3]), s->h);
    const bool side[4] = { box[0] > (float)x0, box[1] > (float)y0, box[2] < (float)x1, box[3] < (float)y1 };
    if (x0 >= x1 || y0 >= y1 || !(side[0] || side[1] || side[2] || side[3])) return NULL;
    const size_t most = ((size_t)side[0] + side[2]) * (size_t)(y1 - y0) + ((size_t)side[1] + side[3]) * (size_t)(x1 - x0);
    struct pgb_inside_box *const b = (struct pgb_inside_box *)malloc(sizeof(*b));
    if (!b) return NULL;
    b->id = id;
    b->set = (inside_set){ .cap = INSIDE_FEW, .one = b->set.few };
    if (most > INSIDE_FEW) {
        b->set.cap = most;
        if (!(b->set.one = (inside_one *)malloc(most * sizeof(inside_one)))) { free(b); return NULL; }
    }
    const pgb_rim own = { .id = id };
    for (int y = y0; y < y1; y++) {
        const bool all = (y == y0 && side[1]) || (y == y1 - 1 && side[3]);
        for (int x = x0; x < x1; x++) {
            if (!all && !(x == x0 && side[0]) && !(x == x1 - 1 && side[2])) {
                if (x < x1 - 2) x = x1 - 2; /* nothing until the other side */
                continue;
            }
            inside_one *const o = &b->set.one[b->set.n];
            if (!(o->px = inside_at(s->inside, x, y))) continue;
            o->at = s->rgba + ((size_t)y * (size_t)s->w + (size_t)x) * 4u;
            inside_part(box, x, y, o->part);
            inside_show(o, &own, true);
            b->set.n++;
        }
    }
    return b;
}

void pgb_inside_close_box(struct pgb_inside_box *b, const uint8_t color[4]) {
    if (!b) return;
    for (size_t i = 0; i < b->set.n; i++) {
        const inside_one *const o = &b->set.one[i];
        uint8_t page[4];
        memcpy(page, &o->page, 4);
        for (int k = 3; k >= 0; k--) {
            page[k] = (uint8_t)PGB_MIN(PGB_MAX((int)page[k] + (int)o->at[k] - (int)o->shown[k], 0), k < 3 ? (int)page[3] : 255);
            o->px->q[k] = (int16_t)(color[k] * INSIDE_ONE);
        }
        memcpy(o->at, page, 4);
        memcpy(&o->px->seen, page, 4);
        memcpy(o->px->part, o->part, 4);
        o->px->clip = b->id;
    }
    if (b->set.one != b->set.few) free(b->set.one);
    free(b);
}

/* What is inside of a pixel, as far as it is known, premultiplied; and what it is from now on, for the bytes the page has */
bool pgb_inside_get(const pgb_surface *s, int x, int y, float q[4]) {
    uint32_t page;
    memcpy(&page, s->rgba + ((size_t)y * (size_t)s->w + (size_t)x) * 4u, 4);
    const inside_px *const p = s->inside && s->clip_of ? inside_at(s->inside, x, y) : NULL;
    const pgb_rim *const rim = p ? pgb_mask_ref_rim(s->clip_of) : NULL;
    if (!rim || inside_known(p, rim, page) < 0) return false;
    for (int k = 0; k < 4; k++) q[k] = (float)p->q[k] * (1.0f / INSIDE_ONE);
    return true;
}
