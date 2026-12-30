/* Included by pgb_render.c. Opaque fills that follow one another wait here, until it is known which of them share a side: see
 * pgb_seams.c for what is done with that. Rectangles come together, as many as there are between other shapes. All leave in the
 * order they came, with any number of threads */
enum {
    RUN_FILLS = 1024, RUN_POINTS = 1 << 16, RUN_EDGES = 1 << 17, RUN_LINKS = 1 << 18, RUN_HEADS = 1 << 16,
    RUN_LOOK = 16, RUN_STEPS = 64, RUN_WINDS = 1 << 22, RUN_SMALL = 24, RUN_STEP = 8
};

typedef struct run_edge { float x0, y0, x1, y1; uint32_t fill, sub; bool back; } run_edge; /* from the lesser end. back: the path goes to it */
typedef struct run_link { uint32_t edge, next, hash; } run_link; /* edge and next: 1 more than the number, or 0 */
typedef struct run_seam { pgb_seam s; uint32_t next; } run_seam;
typedef struct run_fill {
    pgb_mat m;
    float ink[3];
    bool even_odd, simple, piled;
    size_t ring_from, pts, n_pts, subs, n_subs, rects, n_rects; /* it has either points or rectangles */
    uint32_t seams; /* 1 more than the index of the last one, or 0 */
    uint32_t link;  /* how many links there were before its own */
    pgb_clip_state clip;
    pgb_mask_ref *clip_ref;
} run_fill;

struct fill_run {
    uint32_t n, first, run; /* the shape of fill[i] is first + i */
    uint32_t matched;       /* how many of them have been looked for among those before */
    run_fill fill[RUN_FILLS];
    pgb_pt *pts;
    pgb_subpath *subs;
    int8_t *side; /* of each of subs: 1 if the fill is on the left, going along it, or -1; 0 if on both or none; 2 if not known yet */
    field_rect *rects;
    size_t n_pts, n_subs, n_rects, cap_pts, cap_subs, cap_side, cap_rects;
    float (*at)[2]; /* the points of one, in the page */
    size_t cap_at;
    uint32_t n_edges, n_links, from; /* all that there were, and the first link that counts */
    run_edge edge[RUN_EDGES]; /* the last ones */
    run_link link[RUN_LINKS];
    uint32_t head[RUN_HEADS]; /* by where both ends of an edge are, and by the places that its line goes through */
    run_seam *seam;
    size_t n_seams, cap_seams;
    pgb_seam *out;
    size_t cap_out;
    size_t work; /* points looked at to know on which side of the edges the fills are */
    pgb_seams *seams;
};

static void run_drop(struct fill_run *r, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) mask_ref_release(r->fill[i].clip_ref);
}

static void run_free(struct fill_run *r) {
    if (!r) return;
    run_drop(r, r->n);
    pgb_seams_free(r->seams);
    free(r->pts);
    free(r->subs);
    free(r->side);
    free(r->rects);
    free(r->at);
    free(r->seam);
    free(r->out);
    free(r);
}

static bool run_room(void **a, size_t *cap, size_t need, size_t size) {
    if (need <= *cap) return true;
    const size_t c = need + need / 2u + 64u;
    void *const p = realloc(*a, c * size);
    if (!p) return false;
    *a = p;
    *cap = c;
    return true;
}

/* The one of its rectangles that is seen there. NULL if there is none */
static const field_rect *run_top(const struct fill_run *r, const run_fill *f, double x, double y) {
    for (size_t i = f->n_rects; i-- > 0;) {
        const field_rect *const q = &r->rects[f->rects + i];
        if (x > q->l && x < q->r && y > q->t && y < q->b) return q;
    }
    return NULL;
}

static bool run_has(const struct fill_run *r, const run_fill *f, double x, double y) {
    if (f->n_rects) return run_top(r, f, x, y) != NULL;
    int w = 0; /* how many times it goes around the point */
    for (size_t s = 0; s < f->n_subs; s++) {
        const pgb_pt *const p = r->pts + f->pts + r->subs[f->subs + s].start;
        const size_t n = r->subs[f->subs + s].count;
        if (!n) continue;
        double ax, ay, bx, by;
        pgb_mat_apply(f->m, p[n - 1u].x, p[n - 1u].y, &ax, &ay);
        for (size_t i = 0; i < n; i++, ax = bx, ay = by) {
            pgb_mat_apply(f->m, p[i].x, p[i].y, &bx, &by);
            if ((ay <= y) != (by <= y) && ax + (y - ay) / (by - ay) * (bx - ax) > x) w += ay <= y ? 1 : -1;
        }
    }
    return f->even_odd ? w & 1 : w != 0;
}

/* On which side of an edge is the fill, at the middle of `at`: 1 or -1, or 0 if both sides are alike, or there are too many to
 * look at. Along a long path one edge tells for the others. ink: of each side, if there are two, and then it is TWO */
enum { RUN_TWO = 2 };
static int run_side(struct fill_run *r, const run_edge *e, const pgb_seam *at, uint8_t ink[2][4]) {
    const run_fill *const f = &r->fill[e->fill - r->first];
    int8_t *const all = f->n_pts > RUN_SMALL ? &r->side[f->subs + e->sub] : NULL;
    if (all && *all != 2) return e->back ? -*all : *all;
    r->work += f->n_pts + f->n_rects;
    if (r->work > RUN_WINDS) return 0;
    const double dx = (double)e->x1 - e->x0, dy = (double)e->y1 - e->y0, k = 0.01 / hypot(dx, dy);
    const double x = 0.5 * ((double)at->x0 + at->x1), y = 0.5 * ((double)at->y0 + at->y1);
    if (f->n_rects) {
        const field_rect *const a = run_top(r, f, x + dy * k, y - dx * k), *const b = run_top(r, f, x - dy * k, y + dx * k);
        if (!a || !b || a == b || !ink) return (int)(a != NULL) - (int)(b != NULL);
        for (int c = 0; c < 4; c++) {
            ink[0][c] = (uint8_t)(a->ink.c[c] * 255.0 + 0.5);
            ink[1][c] = (uint8_t)(b->ink.c[c] * 255.0 + 0.5);
        }
        return RUN_TWO;
    }
    const int side = (int)run_has(r, f, x + dy * k, y - dx * k) - (int)run_has(r, f, x - dy * k, y + dx * k);
    if (all) *all = (int8_t)(e->back ? -side : side);
    return side;
}

static bool run_say(struct fill_run *r, uint32_t shape, pgb_seam at, uint32_t with) {
    if (!run_room((void **)&r->seam, &r->cap_seams, r->n_seams + 1u, sizeof(*r->seam))) return false;
    run_fill *const f = &r->fill[shape - r->first];
    at.with = with;
    r->seam[r->n_seams] = (run_seam){ at, f->seams };
    f->seams = (uint32_t)++r->n_seams;
    return true;
}

/* What two edges on a line have in common, from top to bottom. False if they are on others, or it is next to nothing */
static bool run_common(const run_edge *a, const run_edge *b, bool flat, pgb_seam *at) {
    const float a0 = flat ? a->x0 : PGB_MIN(a->y0, a->y1), a1 = flat ? a->x1 : PGB_MAX(a->y0, a->y1);
    const float b0 = flat ? b->x0 : PGB_MIN(b->y0, b->y1), b1 = flat ? b->x1 : PGB_MAX(b->y0, b->y1);
    const float lo = PGB_MAX(a0, b0), hi = PGB_MIN(a1, b1);
    if (!(hi - lo > 0.25f)) return false;
    float at_[2][2];
    for (int k = 0; k < 2; k++) {
        const run_edge *const e = k ? b : a;
        for (int i = 0; i < 2; i++) {
            const float v = i ? hi : lo;
            const float z = flat ? e->y0 + (v - e->x0) * ((e->y1 - e->y0) / (e->x1 - e->x0)) : e->x0 + (v - e->y0) * ((e->x1 - e->x0) / (e->y1 - e->y0));
            if (k && !(fabsf(z - at_[0][i]) < 0.02f)) return false;
            at_[k][i] = z;
        }
    }
    *at = flat ? (pgb_seam){ .x0 = lo, .y0 = at_[0][0], .x1 = hi, .y1 = at_[0][1] } : (pgb_seam){ .x0 = at_[0][0], .y0 = lo, .x1 = at_[0][1], .y1 = hi };
    if (at->y0 > at->y1) *at = (pgb_seam){ .x0 = at->x1, .y0 = at->y1, .x1 = at->x0, .y1 = at->y0 };
    return true;
}

static inline uint32_t run_hash(uint64_t a, uint64_t b) {
    uint64_t h = a * 0x9e3779b97f4a7c15u ^ b;
    h = (h ^ h >> 29) * 0xbf58476d1ce4e5b9u;
    return (uint32_t)((h ^ h >> 32) * 0x94d049bb133111ebu >> 32);
}

/* Looks for others in that place, the last ones first: on each side, one covers those before, unless they are all those of a
 * line (`line` < 0). `line` is the first of the places of
 * the line in both, or below them if it does not matter. False if there is no room */
static bool run_look(struct fill_run *r, uint32_t hash, const run_edge *e, int *side, bool has[2], bool ends, bool flat, float line) {
    int looks = 0, steps = 0;
    for (uint32_t k = r->head[hash % RUN_HEADS]; k > r->from && r->n_links - (k - 1u) < RUN_LINKS && !(has[0] && has[1]) && steps < RUN_STEPS; steps++) {
        const run_link *const l = &r->link[(k - 1u) % RUN_LINKS];
        k = l->next;
        if (l->hash != hash) continue;
        if (looks++ == RUN_LOOK) break;
        if (r->n_edges - (l->edge - 1u) >= RUN_EDGES) break;
        const run_edge *const o = &r->edge[(l->edge - 1u) % RUN_EDGES];
        if (o->fill == e->fill || o->fill < r->first) continue;
        pgb_seam at;
        const bool all = fabsf(o->x0 - e->x0) < 0.01f && fabsf(o->y0 - e->y0) < 0.01f && fabsf(o->x1 - e->x1) < 0.01f && fabsf(o->y1 - e->y1) < 0.01f;
        if (ends) {
            if (!all) continue;
            at = e->y0 <= e->y1 ? (pgb_seam){ .x0 = e->x0, .y0 = e->y0, .x1 = e->x1, .y1 = e->y1 } : (pgb_seam){ .x0 = e->x1, .y0 = e->y1, .x1 = e->x0, .y1 = e->y0 };
        } else if (all || !run_common(e, o, flat, &at)) {
            continue;
        }
        if (*side == 2 || !ends) *side = run_side(r, e, &at, NULL);
        if (!*side) return true;
        uint8_t ink[2][4];
        const int other = run_side(r, o, &at, ink);
        if (!other) continue;
        const bool two = other == RUN_TWO, same = two || other == *side;
        if (has[same]) continue;
        has[same] = line >= 0.0f;
        if (two) has[false] = has[true];
        if (line - RUN_STEP >= (flat ? PGB_MIN(at.x0, at.x1) : at.y0)) continue; /* it was found before */
        at.same = same;
        at.half = !two ? 0 : *side > 0 ? 1 : 2;
        if (!run_say(r, e->fill, at, o->fill)) return false;
        at.half = 0;
        at.two = two;
        if (two) memcpy(at.ink, ink, sizeof(at.ink));
        if (!run_say(r, o->fill, at, e->fill)) return false;
    }
    return true;
}

static inline void run_put(struct fill_run *r, uint32_t hash) {
    uint32_t *const head = &r->head[hash % RUN_HEADS];
    r->link[r->n_links % RUN_LINKS] = (run_link){ r->n_edges, *head, hash };
    *head = ++r->n_links;
}

/* A side of a fill: which of those that were there share it. False if there is no room */
static bool run_edge_in(struct fill_run *r, uint32_t fill, const float p[2], const float q[2], uint32_t sub) {
    const float dx = q[0] - p[0], dy = q[1] - p[1];
    if (!(dx * dx + dy * dy >= 0.0625f)) return true;
    const bool back = q[0] < p[0] || (q[0] == p[0] && q[1] < p[1]);
    const float *const a = back ? q : p, *const b = back ? p : q;
    const run_edge e = { a[0], a[1], b[0], b[1], fill, sub, back };
    bool has[2] = { false, false };
    int side = 2;
    const uint32_t ends = run_hash((uint64_t)(uint32_t)lrintf(e.x0 * 64.0f) << 32 | (uint32_t)lrintf(e.y0 * 64.0f),
                                   (uint64_t)(uint32_t)lrintf(e.x1 * 64.0f) << 32 | (uint32_t)lrintf(e.y1 * 64.0f));
    if (!run_look(r, ends, &e, &side, has, true, false, 0.0f)) return false;
    r->edge[r->n_edges++ % RUN_EDGES] = e;
    run_put(r, ends);
    /* Those that share only a part of it. One that is upright or level is looked for by its line, and the others by where they
     * cross one of each 8 rows, or columns if there are more of those */
    const bool flat = fabsf(dx) > fabsf(dy);
    if ((flat ? fabsf(dy) : fabsf(dx)) < 0.001f) {
        const uint32_t line = run_hash((uint64_t)(uint32_t)lrintf((flat ? e.y0 : e.x0) * 64.0f), flat ? 1u : 2u);
        if (!run_look(r, line, &e, &side, has, false, flat, -1e9f)) return false;
        run_put(r, line);
        return true;
    }
    const float lo = flat ? e.x0 : PGB_MIN(e.y0, e.y1), hi = flat ? e.x1 : PGB_MAX(e.y0, e.y1), turn = flat ? dy / dx : dx / dy;
    if (hi < 0.0f || lo > 16384.0f) return true;
    for (int g = (int)ceilf(PGB_MAX(lo, 0.0f) / RUN_STEP); (float)(g * RUN_STEP) <= PGB_MIN(hi, 16384.0f); g++) {
        const float v = (float)(g * RUN_STEP), z = (flat ? e.y0 + (v - e.x0) * turn : e.x0 + (v - e.y0) * turn) * 8.0f;
        const int c = (int)floorf(z);
        const uint32_t cell = run_hash((uint64_t)(uint32_t)c << 32 | (uint32_t)g, flat ? 3u : 4u);
        bool here[2] = { has[0], has[1] };
        if (!run_look(r, cell, &e, &side, here, false, flat, v)) return false;
        const float part = z - (float)c;
        if ((part < 0.2f || part > 0.8f) &&
            !run_look(r, run_hash((uint64_t)(uint32_t)(part < 0.5f ? c - 1 : c + 1) << 32 | (uint32_t)g, flat ? 3u : 4u), &e, &side, here, false, flat, v)) return false;
        run_put(r, cell);
    }
    return true;
}

static void run_match(struct fill_run *r, uint32_t k) {
    run_fill *const f = &r->fill[k];
    f->link = r->n_links;
    if (!run_room((void **)&r->at, &r->cap_at, f->n_pts, sizeof(*r->at))) return;
    for (size_t i = 0; i < f->n_pts; i++) {
        double x, y;
        pgb_mat_apply(f->m, r->pts[f->pts + i].x, r->pts[f->pts + i].y, &x, &y);
        r->at[i][0] = (float)x;
        r->at[i][1] = (float)y;
    }
    for (size_t s = 0; s < f->n_subs; s++) {
        const size_t a = r->subs[f->subs + s].start, n = r->subs[f->subs + s].count;
        for (size_t i = 0; n >= 3 && i < n; i++) if (!run_edge_in(r, r->first + k, r->at[a + i], r->at[a + (i + 1 < n ? i + 1 : 0)], (uint32_t)s)) return;
    }
    for (size_t i = 0; i < f->n_rects; i++) {
        const field_rect *const q = &r->rects[f->rects + i];
        const float c[4][2] = { { (float)q->l, (float)q->t }, { (float)q->r, (float)q->t }, { (float)q->r, (float)q->b }, { (float)q->l, (float)q->b } };
        for (int j = 0; j < 4; j++) if (!run_edge_in(r, r->first + k, c[j], c[(j + 1) & 3], 0)) return;
    }
}

/* One alone shares nothing: it is not even looked at until there is another */
static inline void run_match_all(struct fill_run *r) {
    for (; r->n > 1u && r->matched < r->n; r->matched++) run_match(r, r->matched);
}

static bool run_add_field(render_ctx *rc);

/* The first n go to the page, or to the list of what waits to be painted */
static void run_let(render_ctx *rc, uint32_t n) {
    struct fill_run *const r = rc->field->run;
    if (!n) return;
    pgb_surface *const s = rc->surf;
    const pgb_clip_state was = pgb_surf_save_clip(s);
    for (uint32_t i = 0; i < n; i++) {
        run_fill *const f = &r->fill[i];
        size_t k = 0;
        for (uint32_t j = f->seams; j; j = r->seam[j - 1u].next) {
            if (!run_room((void **)&r->out, &r->cap_out, k + 1u, sizeof(*r->out))) break;
            r->out[k++] = r->seam[j - 1u].s;
        }
        if (k && !r->seams && !(r->seams = pgb_seams_new(s->w, s->h))) k = 0;
        const pgb_seamed seamed = { r->seams, r->out, k, r->run, r->first + i };
        pgb_path path;
        pgb_path_init(&path);
        path.pts = r->pts ? r->pts + f->pts : NULL;
        path.subs = r->subs ? r->subs + f->subs : NULL;
        path.pts_len = path.pts_cap = f->n_pts;
        path.subs_len = path.subs_cap = f->n_subs;
        path.simple = f->simple;
        path.piled = f->piled;
        path.ring_from = f->ring_from;
        pgb_surf_restore_clip(s, f->clip);
        if (rc->later && (f->n_rects ? pgb_later_field(rc->later, s, r->rects + f->rects, (int)f->n_rects, k ? &seamed : NULL)
                                     : pgb_later_fill(rc->later, s, f->clip_ref, &path, f->m, f->even_odd, f->ink[0], f->ink[1], f->ink[2],
                                                      1.0f, PGB_BM_NORMAL, NULL, NULL, k ? &seamed : NULL))) {
            rc->later_waits = true;
            continue;
        }
        if (rc->later) pgb_later_settle(rc->later);
        if (k) pgb_seams_take(seamed.m, s, seamed.of, seamed.n, seamed.run, seamed.shape, 0, s->h);
        if (!f->n_rects) pgb_raster_fill(s, &path, f->m, f->even_odd, f->ink[0], f->ink[1], f->ink[2], 1.0f, PGB_BM_NORMAL, NULL, rc->nthreads);
        else if (!pgb_field_draw(s, r->rects + f->rects, (int)f->n_rects, rc->nthreads)) rc->field_error = true;
        if (k) pgb_seams_give(seamed.m, s, seamed.of, seamed.n, f->n_rects ? NULL : f->ink, seamed.shape, 0, s->h);
    }
    pgb_surf_restore_clip(s, was);
    run_drop(r, n);
    r->from = n < r->matched ? r->fill[n].link : r->n_links; /* those before are of what leaves: not even to be read */
    r->first += n;
    r->n -= n;
    r->matched = r->matched > n ? r->matched - n : 0;
    if (!r->n) {
        r->n_pts = r->n_subs = r->n_rects = r->n_seams = 0;
        return;
    }
    memmove(r->fill, r->fill + n, r->n * sizeof(*r->fill));
    const size_t p = r->fill[0].pts, q = r->fill[0].subs, t = r->fill[0].rects;
    if (r->n_pts > p) memmove(r->pts, r->pts + p, (r->n_pts - p) * sizeof(*r->pts));
    if (r->n_subs > q) {
        memmove(r->subs, r->subs + q, (r->n_subs - q) * sizeof(*r->subs));
        memmove(r->side, r->side + q, r->n_subs - q);
    }
    if (r->n_rects > t) memmove(r->rects, r->rects + t, (r->n_rects - t) * sizeof(*r->rects));
    r->n_pts -= p;
    r->n_subs -= q;
    r->n_rects -= t;
    for (uint32_t i = 0; i < r->n; i++) { r->fill[i].pts -= p; r->fill[i].subs -= q; r->fill[i].rects -= t; }
}

static inline bool run_waits(const render_ctx *rc) { return rc->field && rc->field->run && rc->field->run->n; }

/* Something else is to be painted */
static void run_close(render_ctx *rc) {
    if (!run_waits(rc)) return;
    if (rc->field->n) (void)run_add_field(rc);
    struct fill_run *const r = rc->field->run;
    run_let(rc, r->n);
    r->from = r->n_links;
    r->run++;
    r->work = 0;
}

/* Room for one more. NULL if there is none */
static struct fill_run *run_next(render_ctx *rc, size_t n_pts, size_t n_rects) {
    struct fill_run *r = rc->field->run;
    if (!r) {
        if (!(r = rc->field->run = (struct fill_run *)calloc(1, sizeof(*r)))) return NULL;
        r->first = r->run = 1;
    }
    if (r->n == RUN_FILLS || r->n_pts + n_pts > RUN_POINTS || 4u * (r->n_rects + n_rects) > RUN_POINTS) {
        uint32_t n = r->n / 2u;
        while (n < r->n && (r->n_pts - r->fill[n].pts + n_pts > RUN_POINTS || 4u * (r->n_rects - r->fill[n].rects + n_rects) > RUN_POINTS)) n++;
        run_let(rc, n);
    }
    return r;
}

/* The rectangles of the field, if they are opaque. False if they cannot wait here */
static bool run_add_field(render_ctx *rc) {
    pgb_field *const f = rc->field;
    const field_rect *const q = field_rects(f);
    if (f->n > FIELD_LIMIT) return false;
    for (int i = 0; i < f->n; i++) if (q[i].ink.c[3] != 1.0) return false;
    struct fill_run *const r = run_next(rc, 0, (size_t)f->n);
    if (!r || !run_room((void **)&r->rects, &r->cap_rects, r->n_rects + (size_t)f->n, sizeof(*r->rects))) return false;
    memcpy(r->rects + r->n_rects, q, (size_t)f->n * sizeof(*q));
    const pgb_clip_state clip = pgb_surf_save_clip(rc->surf); /* it may be set after them: they were written without any */
    pgb_surf_clear_clip(rc->surf);
    r->fill[r->n++] = (run_fill){ .pts = r->n_pts, .subs = r->n_subs, .rects = r->n_rects, .n_rects = (size_t)f->n, .clip = pgb_surf_save_clip(rc->surf) };
    pgb_surf_restore_clip(rc->surf, clip);
    r->n_rects += (size_t)f->n;
    f->n = 0;
    run_match_all(r);
    return true;
}

/* False if it cannot wait here */
static bool run_add(render_ctx *rc, const pgb_path *path, pgb_mat m, bool even_odd, const float ink[3]) {
    if (path->has_deferred_cubics || path->px_tol != 0.0 || path->keep_curves || path->pts_len > RUN_POINTS / 2 || !path->subs_len) return false;
    struct fill_run *const r = run_next(rc, path->pts_len, 0);
    if (!r) return false;
    if (r->n) { /* the same again: what was there is not seen */
        run_fill *const f = &r->fill[r->n - 1u];
        if (f->n_pts == path->pts_len && f->n_subs == path->subs_len && f->even_odd == even_odd && f->clip_ref == rc->clip_ref && f->clip.clip == rc->surf->clip &&
            !memcmp(&f->m, &m, sizeof(m)) && !memcmp(r->pts + f->pts, path->pts, f->n_pts * sizeof(*r->pts)) &&
            !memcmp(r->subs + f->subs, path->subs, f->n_subs * sizeof(*r->subs))) {
            memcpy(f->ink, ink, sizeof(f->ink));
            return true;
        }
    }
    if (!run_room((void **)&r->pts, &r->cap_pts, r->n_pts + path->pts_len, sizeof(*r->pts)) ||
        !run_room((void **)&r->subs, &r->cap_subs, r->n_subs + path->subs_len, sizeof(*r->subs)) ||
        !run_room((void **)&r->side, &r->cap_side, r->n_subs + path->subs_len, 1)) return false;
    for (size_t i = 0; i < path->pts_len; i++) {
        double x, y;
        pgb_mat_apply(m, path->pts[i].x, path->pts[i].y, &x, &y);
        if (!(fabs(x) < 1e6) || !(fabs(y) < 1e6)) return false;
    }
    memcpy(r->pts + r->n_pts, path->pts, path->pts_len * sizeof(*r->pts));
    memcpy(r->subs + r->n_subs, path->subs, path->subs_len * sizeof(*r->subs));
    memset(r->side + r->n_subs, 2, path->subs_len);
    r->fill[r->n++] = (run_fill){ .m = m, .ink = { ink[0], ink[1], ink[2] }, .even_odd = even_odd, .simple = path->simple, .piled = path->piled,
                                  .ring_from = path->ring_from, .pts = r->n_pts, .n_pts = path->pts_len, .subs = r->n_subs, .n_subs = path->subs_len,
                                  .rects = r->n_rects, .clip = pgb_surf_save_clip(rc->surf), .clip_ref = mask_ref_retain(rc->clip_ref) };
    r->n_pts += path->pts_len;
    r->n_subs += path->subs_len;
    run_match_all(r);
    return true;
}
