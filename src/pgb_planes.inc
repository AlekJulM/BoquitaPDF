/* Parametric (F, A, R) transparency group planes (ISO 32000-1 §11.4.5-6 / Theorem 6), included by pgb_render.c.
 * Rows are composited pixel by pixel, a pixel at a time in four lanes. What was below a group when it was opened does not
 * change while it is open: a group within others takes it from the one it is in once for each pixel that asks for it, and
 * not again from all those around it for each object. */
enum { PLANE_RUN = 64 }; /* pixels whose backdrop is looked at together */

typedef struct pgb_group_plane {
    int x0, y0, w, h; /* origin in pixels of the surface it was opened on: page or enclosing group */
    bool isolated;
    bool knockout;
    bool shape_observed; /* an enclosing knockout needs F separately from A, even across isolation */
    bool gray;        /* blending space is DeviceGray */
    bool bg_dst_hi;   /* whether bg_dst uses rgba16 while this plane is active */
    const pgb_surface *bg_dst;            /* borrowed immutable parent surface while active */
    const struct pgb_group_plane *bg_grp; /* borrowed immutable enclosing group while active */
    float *px;        /* 4*w*h: premultiplied group result RGB, and group alpha */
    float *F;         /* w*h group shape, NULL when compositing directly to the page */
    float *below;     /* 4*w*h: what bg_grp shows, where it has been asked for. NULL without bg_grp */
    int (*row)[4];    /* h entries: first touched x and past-end (w, 0 if clean); the same of `below` */
    float *block;     /* all of it: room pixels, `each` floats for each */
    size_t room;
    int each;
    bool fresh;       /* memory never used before */
} pgb_group_plane;

/* Blocks that groups of this page are done with, their px and F all zero again. Together with those in use they take no more
 * than PLANE_POOL_MOST, or than there have been in use at once: to keep them never makes a page need more than it did */
typedef struct pgb_plane_pool {
    struct { float *block; size_t room; } at[8];
    size_t bytes, used, most;
} pgb_plane_pool;
enum { PLANE_EACH = 9 };
#define PLANE_POOL_MOST ((size_t)128 << 20)
#define PLANE_BYTES(room) ((room) * PLANE_EACH * sizeof(float))

static pgb_plane_pool *plane_pool_of(pgb_doc *doc) {
    if (!doc || pgb_in_parallel()) return NULL;
    if (!doc->plane_pool) {
        doc->plane_pool = (pgb_plane_pool *)calloc(1, sizeof(pgb_plane_pool));
        if (doc->plane_pool) doc->plane_pool->most = PLANE_POOL_MOST;
    }
    return doc->plane_pool;
}

/* Lets go of the smallest one. False if there is none */
static bool plane_pool_drop(pgb_plane_pool *p) {
    int least = -1;
    for (int i = 0; i < (int)(sizeof(p->at) / sizeof(p->at[0])); i++) {
        if (p->at[i].block && (least < 0 || p->at[i].room < p->at[least].room)) least = i;
    }
    if (least < 0) return false;
    free(p->at[least].block);
    p->bytes -= PLANE_BYTES(p->at[least].room);
    p->at[least].block = NULL;
    p->at[least].room = 0;
    return true;
}

static void plane_pool_free(pgb_doc *doc) {
    pgb_plane_pool *const p = doc->plane_pool;
    for (size_t i = 0; p && i < sizeof(p->at) / sizeof(p->at[0]); i++) free(p->at[i].block);
    free(p);
    doc->plane_pool = NULL;
}

static float *plane_block_take(pgb_doc *doc, size_t n, size_t *room, bool *fresh) {
    pgb_plane_pool *const p = plane_pool_of(doc);
    int best = -1;
    for (int i = 0; p && i < (int)(sizeof(p->at) / sizeof(p->at[0])); i++) {
        if (p->at[i].block && p->at[i].room >= n && (best < 0 || p->at[i].room < p->at[best].room)) best = i;
    }
    float *b;
    if (best >= 0) {
        b = p->at[best].block;
        *room = p->at[best].room;
        p->bytes -= PLANE_BYTES(*room);
        p->at[best].block = NULL;
        p->at[best].room = 0;
    } else {
        *room = n + n / 8u;
        *fresh = true;
        while (p && p->bytes + p->used + PLANE_BYTES(*room) > p->most && plane_pool_drop(p)) {}
        b = (float *)pgb_large_pages(calloc(*room, PLANE_EACH * sizeof(float)), PLANE_BYTES(*room));
    }
    if (p && b) {
        p->used += PLANE_BYTES(*room);
        p->most = PGB_MAX(p->most, p->used);
    }
    return b;
}

/* True if the pool keeps it. Of what does not fit, the larger ones stay */
static bool plane_block_give(pgb_doc *doc, float *block, size_t room) {
    pgb_plane_pool *const p = plane_pool_of(doc);
    if (!p) return false;
    const size_t bytes = PLANE_BYTES(room);
    p->used -= PGB_MIN(p->used, bytes);
    for (;;) {
        int least = -1, empty = -1;
        for (int i = 0; i < (int)(sizeof(p->at) / sizeof(p->at[0])); i++) {
            if (!p->at[i].block) empty = i;
            else if (least < 0 || p->at[i].room < p->at[least].room) least = i;
        }
        if (empty >= 0 && p->bytes + p->used + bytes <= p->most) {
            p->at[empty].block = block;
            p->at[empty].room = room;
            p->bytes += bytes;
            return true;
        }
        if (least < 0 || p->at[least].room >= room) return false;
        plane_pool_drop(p);
    }
}

static inline float gray_of(float r, float g, float b) { return 0.3f * r + 0.59f * g + 0.11f * b; } /* §10.3.2 */

/* Pixels [x0, x1) of a row of a surface, premultiplied: nothing beyond it */
static void surface_seen(const pgb_surface *d, bool hi, int y, int x0, int x1, float *out) {
    const bool deep = hi && d->rgba16;
    const int a = PGB_MIN(PGB_MAX(x0, 0), x1), b = PGB_MAX(PGB_MIN(x1, d->w), a);
    if (y < 0 || y >= d->h || (!deep && !d->rgba)) { memset(out, 0, (size_t)(x1 - x0) * 4u * sizeof(float)); return; }
    if (a > x0) memset(out, 0, (size_t)(a - x0) * 4u * sizeof(float));
    if (x1 > b) memset(out + (size_t)(b - x0) * 4u, 0, (size_t)(x1 - b) * 4u * sizeof(float));
    float *o = out + (size_t)(a - x0) * 4u;
    const size_t at = ((size_t)y * (size_t)d->w + (size_t)a) * 4u;
    if (deep) {
        const uint16_t *s = d->rgba16 + at;
        const pgb_f4 k = f4_all(1.0f / 65535.0f);
        for (int x = a; x < b; x++, s += 4, o += 4) f4_store(o, f4_mul(f4_words(s), k));
    } else {
        const uint8_t *s = d->rgba + at;
        const pgb_f4 k = f4_all(1.0f / 255.0f);
        for (int x = a; x < b; x++, s += 4, o += 4) f4_store(o, f4_mul(f4_bytes(s), k));
    }
}

static const float *plane_below(const pgb_group_plane *gp, int y, int x0, int x1, float *room);

/* The same of an open group: its result so far over what it has below. `room`: for PLANE_RUN pixels, to work in */
static void plane_seen(const pgb_group_plane *of, int y, int x0, int x1, float *out, float *room) {
    const int a = PGB_MIN(PGB_MAX(x0, 0), x1), b = PGB_MAX(PGB_MIN(x1, of->w), a);
    if (y < 0 || y >= of->h) { memset(out, 0, (size_t)(x1 - x0) * 4u * sizeof(float)); return; }
    if (a > x0) memset(out, 0, (size_t)(a - x0) * 4u * sizeof(float));
    if (x1 > b) memset(out + (size_t)(b - x0) * 4u, 0, (size_t)(x1 - b) * 4u * sizeof(float));
    for (int x = a; x < b; x += PLANE_RUN) {
        const int n = PGB_MIN(PLANE_RUN, b - x);
        const float *const under = plane_below(of, y, x, x + n, room);
        float *const o = out + (size_t)(x - x0) * 4u;
        const float *const own = of->px + ((size_t)y * (size_t)of->w + (size_t)x) * 4u;
        if (of->knockout || x >= of->row[y][1] || x + n <= of->row[y][0]) { /* a knockout shows each object only what is below it */
            if (under) memcpy(o, under, (size_t)n * 4u * sizeof(float));
            else       memset(o, 0, (size_t)n * 4u * sizeof(float));
        } else if (!under) {
            memcpy(o, own, (size_t)n * 4u * sizeof(float));
        } else {
            for (int i = 0; i < n * 4; i += 4)
                f4_store(o + i, f4_add(f4_load(own + i), f4_mul(f4_all(1.0f - own[i + 3]), f4_load(under + i))));
        }
    }
}

/* What was below pixels [x0, x1) of a row, PLANE_RUN at most, when the group was opened: NULL if nothing */
static const float *plane_below(const pgb_group_plane *gp, int y, int x0, int x1, float *room) {
    if (gp->isolated) return NULL;
    if (!gp->bg_grp) {
        if (!gp->bg_dst) return NULL;
        surface_seen(gp->bg_dst, gp->bg_dst_hi, gp->y0 + y, gp->x0 + x0, gp->x0 + x1, room);
        return room;
    }
    float *const at = gp->below + (size_t)y * (size_t)gp->w * 4u;
    int *const known = gp->row[y] + 2;
    if (known[0] >= known[1]) {
        plane_seen(gp->bg_grp, gp->y0 + y, gp->x0 + x0, gp->x0 + x1, at + (size_t)x0 * 4u, room);
        known[0] = x0;
        known[1] = x1;
    } else {
        if (x0 < known[0]) {
            plane_seen(gp->bg_grp, gp->y0 + y, gp->x0 + x0, gp->x0 + known[0], at + (size_t)x0 * 4u, room);
            known[0] = x0;
        }
        if (x1 > known[1]) {
            plane_seen(gp->bg_grp, gp->y0 + y, gp->x0 + known[1], gp->x0 + x1, at + (size_t)known[1] * 4u, room);
            known[1] = x1;
        }
    }
    return at + (size_t)x0 * 4u;
}

static void group_plane_free(pgb_doc *doc, pgb_group_plane *gp) {
    if (!gp) return;
    for (int y = 0; gp->each == PLANE_EACH && y < gp->h; y++) {
        const int x0 = gp->row[y][0], n = gp->row[y][1] - x0;
        const size_t i = (size_t)y * (size_t)gp->w + (size_t)x0;
        if (n <= 0) continue;
        memset(gp->px + i * 4u, 0, (size_t)n * 4u * sizeof(float));
        if (gp->F) memset(gp->F + i, 0, (size_t)n * sizeof(float));
    }
    if (gp->each != PLANE_EACH || !plane_block_give(doc, gp->block, gp->room)) free(gp->block);
    free(gp->row);
    free(gp);
}

static bool plane_rows(pgb_group_plane *gp) {
    gp->row = (int (*)[4])malloc((size_t)gp->h * sizeof(gp->row[0]));
    for (int y = 0; gp->row && y < gp->h; y++) {
        gp->row[y][0] = gp->w;
        gp->row[y][1] = gp->row[y][2] = gp->row[y][3] = 0;
    }
    return gp->row != NULL;
}

static pgb_group_plane *group_plane_create(pgb_doc *doc, int x0, int y0, int w, int h,
                                           bool isolated, bool knockout,
                                           const pgb_surface *parent_dst,
                                           const pgb_group_plane *parent_grp) {
    if (w <= 0 || h <= 0) return NULL;
    pgb_group_plane *gp = (pgb_group_plane *)calloc(1, sizeof(pgb_group_plane));
    if (!gp) return NULL;
    gp->x0 = x0; gp->y0 = y0; gp->w = w; gp->h = h;
    gp->isolated = isolated;
    gp->knockout = knockout;
    gp->shape_observed = parent_grp && (parent_grp->knockout || parent_grp->shape_observed);
    if (!isolated) {
        gp->bg_grp = parent_grp;
        gp->bg_dst = parent_grp ? NULL : parent_dst;
        gp->bg_dst_hi = (gp->bg_dst && gp->bg_dst->rgba16 && gp->bg_dst->hi_state == 1);
    }
    gp->each = PLANE_EACH;
    gp->block = plane_block_take(doc, (size_t)w * (size_t)h, &gp->room, &gp->fresh);
    if (!gp->block || !plane_rows(gp)) {
        free(gp->block);
        free(gp);
        return NULL;
    }
    gp->px = gp->block;
    /* Exit to a surface observes only A and R. Even for a knockout, the
     * internal recurrence uses each input's shape, never the accumulated F. */
    gp->F = parent_grp ? gp->block + gp->room * 4u : NULL;
    gp->below = gp->bg_grp ? gp->block + gp->room * 5u : NULL;
    return gp;
}

/* Its result alone, of a box of it that has all it touched */
static pgb_group_plane *plane_copy(const pgb_group_plane *gp, int x0, int y0, int w, int h) {
    pgb_group_plane *const own = (pgb_group_plane *)calloc(1, sizeof(*own));
    if (!own) return NULL;
    own->x0 = gp->x0 + x0; own->y0 = gp->y0 + y0; own->w = w; own->h = h;
    own->isolated = true;
    own->knockout = gp->knockout;
    own->shape_observed = gp->shape_observed;
    own->gray = gp->gray;
    own->room = (size_t)w * (size_t)h;
    own->each = gp->F ? 5 : 4;
    own->block = (float *)malloc(own->room * (size_t)own->each * sizeof(float));
    if (!own->block || !plane_rows(own)) {
        free(own->block);
        free(own);
        return NULL;
    }
    own->px = own->block;
    own->F = gp->F ? own->block + own->room * 4u : NULL;
    for (int y = 0; y < h; y++) {
        const size_t from = (size_t)(y0 + y) * (size_t)gp->w + (size_t)x0, to = (size_t)y * (size_t)w;
        memcpy(own->px + to * 4u, gp->px + from * 4u, (size_t)w * 4u * sizeof(float));
        if (gp->F) memcpy(own->F + to, gp->F + from, (size_t)w * sizeof(float));
        if (gp->row[y0 + y][0] < gp->row[y0 + y][1]) {
            own->row[y][0] = gp->row[y0 + y][0] - x0;
            own->row[y][1] = gp->row[y0 + y][1] - x0;
        }
    }
    return own;
}

/* The colour a source has once it is blended with a premultiplied backdrop: its own where there is none. One in the last lane */
static PGB_ALWAYS_INLINE pgb_f4 blend_over(pgb_blend_mode bm, pgb_f4 back, pgb_f4 s) {
    const pgb_f4 one = f4_all(1.0f), a = f4_last(back), b = f4_unit(f4_div(back, a));
    const pgb_f4 mixed = f4_add(f4_mul(f4_sub(one, a), s), f4_mul(a, blend_px(bm, b, s)));
    return f4_pick(i4_and(f4_lt(f4_all(1e-6f), a), i4_of(-1, -1, -1, 0)), mixed, s);
}

/* Adds an object of colour s (one in the last lane), shape f and shape by opacity a to a pixel of a group */
static PGB_ALWAYS_INLINE void plane_put(float *px, float *F, const float *below, pgb_f4 s, float f, float a, bool ko, pgb_blend_mode bm) {
    const pgb_f4 cur = f4_load(px);
    if (bm != PGB_BM_NORMAL && a > 0.0f) {
        pgb_f4 back = ko ? f4_all(0.0f) : cur;
        if (below) back = ko ? f4_load(below) : f4_add(cur, f4_mul(f4_all(1.0f - px[3]), f4_load(below)));
        s = blend_over(bm, back, s);
    }
    const float left = 1.0f - f;
    pgb_f4 was = f4_mul(f4_all(left), cur);
    if (!ko) was = f4_add(was, f4_mul(f4_all(f - a), cur));
    f4_store(px, f4_add(was, f4_mul(f4_all(a), s)));
    if (F) *F = f + left * *F;
}

/* Pixels [x0, x1) of a row are going to be read and written. Those never touched are cleared again, though they are clear: a
 * page of memory whose first use is a read is mapped twice, and the second time all the threads have to be told */
static PGB_ALWAYS_INLINE void plane_first_use(pgb_group_plane *gp, int y, int x0, int x1) {
    if (!gp->fresh || x0 >= x1) return;
    const int a = gp->row[y][0], b = gp->row[y][1];
    const size_t at = (size_t)y * (size_t)gp->w;
    const int l1 = a < b ? PGB_MIN(x1, a) : x1, r0 = a < b ? PGB_MAX(x0, b) : x1;
    if (x0 < l1) {
        memset(gp->px + (at + (size_t)x0) * 4u, 0, (size_t)(l1 - x0) * 4u * sizeof(float));
        if (gp->F) memset(gp->F + at + x0, 0, (size_t)(l1 - x0) * sizeof(float));
    }
    if (r0 < x1) {
        memset(gp->px + (at + (size_t)r0) * 4u, 0, (size_t)(x1 - r0) * 4u * sizeof(float));
        if (gp->F) memset(gp->F + at + r0, 0, (size_t)(x1 - r0) * sizeof(float));
    }
}

/* How many of n pixels, from the first on, are opaque and whole within the clip */
static PGB_ALWAYS_INLINE int plane_full_run(const uint8_t *o, const uint8_t *crow, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w;
        uint32_t all = 0xFFu;
        if (crow) {
            memcpy(&w, crow + i, 8);
            if (w != ~(uint64_t)0) break;
        }
        for (int k = 0; k < 8; k++) all &= o[(i + k) * 4 + 3];
        if (all != 0xFFu) break;
    }
    while (i < n && o[i * 4 + 3] == 255u && (!crow || crow[i] == 255u)) i++;
    return i;
}

/* plane_put of a colour s with shape one and opacity a over n pixels */
static PGB_ALWAYS_INLINE void plane_put_run(float *px, float *F, int n, pgb_f4 s, float a, bool ko) {
    const pgb_f4 add = f4_mul(f4_all(a), s);
    for (int i = 0; F && i < n; i++) F[i] = 1.0f;
    if (ko || a >= 1.0f) {
        for (int i = 0; i < n; i++) f4_store(px + i * 4, add);
        return;
    }
    const pgb_f4 left = f4_all(1.0f - a);
    for (int i = 0; i < n; i++) f4_store(px + i * 4, f4_add(f4_mul(left, f4_load(px + i * 4)), add));
}

typedef struct plane_obj {
    pgb_group_plane *gp;
    const pgb_surface *obj, *clip, *shape;
    int ox0, oy0, x0, x1, y0, y1;
    bool one_color;
    float color[4], q;
    pgb_blend_mode bm;
    const uint8_t *smask;
} plane_obj;

static PGB_ALWAYS_INLINE void plane_obj_row(const plane_obj *c, int y, pgb_blend_mode bm) {
    pgb_group_plane *const gp = c->gp;
    const int gy = c->oy0 + y;
    int rcx0 = 0, rcx1 = gp->w;
    const uint8_t *const crow = c->clip ? pgb_surf_clip_row(c->clip, gy, &rcx0, &rcx1) : NULL;
    if (c->clip && !crow) return;
    int sx0 = crow ? PGB_MAX(c->x0, rcx0 - c->ox0) : c->x0;
    int sx1 = crow ? PGB_MIN(c->x1, rcx1 - c->ox0) : c->x1;
    const uint8_t *const o = c->obj->rgba + (size_t)y * (size_t)c->obj->w * 4u;
    const uint8_t *const sh = c->shape ? c->shape->rgba + (size_t)y * (size_t)c->obj->w * 4u : NULL;
    const uint8_t *const srow = c->smask ? c->smask + (size_t)gy * (size_t)gp->w : NULL;
    float *const row = gp->px + (size_t)gy * (size_t)gp->w * 4u, *const frow = gp->F ? gp->F + (size_t)gy * (size_t)gp->w : NULL;
    const bool ko = gp->knockout;
    const pgb_f4 color = f4_load(c->color);
    float room[PLANE_RUN * 4];
    int from = gp->w, past = 0;
    if (!sh) { /* transparent ends */
        while (sx0 < sx1 && o[sx0 * 4 + 3] == 0) sx0++;
        while (sx1 > sx0 && o[sx1 * 4 - 1] == 0) sx1--;
    }
    plane_first_use(gp, gy, c->ox0 + sx0, c->ox0 + sx1);
    /* One colour that does not depend on what is below */
    const bool flat = c->one_color && !sh && !srow && (bm == PGB_BM_NORMAL || (ko && gp->isolated));
    for (int run = sx0; run < sx1; run += PLANE_RUN) {
        const int end = PGB_MIN(run + PLANE_RUN, sx1);
        const float *below = NULL;
        bool looked = bm == PGB_BM_NORMAL;
        for (int x = run; x < end; x++) {
            const uint8_t *const op = o + x * 4;
            const uint8_t oa = op[3], fa = sh ? PGB_MAX(oa, sh[x * 4 + 3]) : oa;
            const int gx = c->ox0 + x;
            const uint8_t cv = crow ? crow[gx - rcx0] : 255u;
            if (fa == 0 || cv == 0) continue;
            if (flat && oa == 255u && cv == 255u) {
                const int n = plane_full_run(op, crow ? crow + (gx - rcx0) : NULL, end - x);
                plane_put_run(row + (size_t)gx * 4u, frow ? frow + gx : NULL, n, color, c->q, ko);
                if (gx < from) from = gx;
                past = gx + n;
                x += n - 1;
                continue;
            }
            if (!looked) {
                looked = true;
                below = plane_below(gp, gy, c->ox0 + run, c->ox0 + end, room);
            }
            if (gx < from) from = gx;
            past = gx + 1;
            float f = (float)fa * (1.0f / 255.0f);
            if (cv < 255u) f *= (float)cv * (1.0f / 255.0f);
            float q = sh ? c->q * (float)oa / (float)fa : c->q;
            if (srow) q *= (float)srow[gx] * (1.0f / 255.0f);
            pgb_f4 s = color;
            if (!c->one_color) {
                s = f4_min(f4_div(f4_bytes(op), f4_all((float)PGB_MAX(oa, 1))), f4_all(1.0f));
                if (gp->gray) {
                    float v[4];
                    f4_store(v, s);
                    s = f4_all(gray_of(v[0], v[1], v[2]));
                }
                s = f4_pick(i4_of(-1, -1, -1, 0), s, f4_all(1.0f));
            }
            plane_put(row + (size_t)gx * 4u, frow ? frow + gx : NULL, below ? below + (size_t)(x - run) * 4u : NULL, s, f, f * q, ko, bm);
        }
    }
    if (from < past) {
        if (from < gp->row[gy][0]) gp->row[gy][0] = from;
        if (past > gp->row[gy][1]) gp->row[gy][1] = past;
    }
}

/* A loop of its own for the modes most used */
#define EACH_BLEND(bm, act) switch (bm) { \
    case PGB_BM_NORMAL:   act(PGB_BM_NORMAL); break; \
    case PGB_BM_MULTIPLY: act(PGB_BM_MULTIPLY); break; \
    case PGB_BM_SCREEN:   act(PGB_BM_SCREEN); break; \
    default:              act(bm); break; }

enum { PLANE_ROWS = 16 };
static void plane_obj_task(int idx, int wid, void *v) {
    (void)wid;
    const plane_obj *const c = (const plane_obj *)v;
    const int y0 = c->y0 + idx * PLANE_ROWS, y1 = PGB_MIN(y0 + PLANE_ROWS, c->y1);
#define ROWS(m) for (int y = y0; y < y1; y++) plane_obj_row(c, y, m)
    EACH_BLEND(c->bm, ROWS)
#undef ROWS
}

/* Commit an atomic object rendered over [ox0,ox0+w)x[oy0,oy0+h) (at alpha=1, BM_NORMAL, no smask) into gp.
 * If clip_surf has an active clip, modulates shape f_j by its clip value at (gx, gy).
 * If const_rgb is true, uses (cr, cg, cb) as unpremultiplied C_s and obj_surf alpha as shape f_j.
 * `shape`, if not NULL, has f_j in its alpha, and obj_surf has there the opacity too */
static void group_commit_object_box(pgb_group_plane *gp, const pgb_surface *obj_surf,
                                    int ox0, int oy0, const pgb_surface *clip_surf,
                                    bool const_rgb, float cr, float cg, float cb,
                                    float q_const, pgb_blend_mode bm, const uint8_t *smask, const pgb_surface *shape, int nthreads) {
    if (!gp || !obj_surf || !obj_surf->rgba) return;
    const int ow = obj_surf->w, oh = obj_surf->h;
    plane_obj c = { .gp = gp, .obj = obj_surf, .clip = clip_surf && clip_surf->clip ? clip_surf : NULL, .shape = shape,
                    .ox0 = ox0, .oy0 = oy0, .x0 = PGB_MAX(0, -ox0), .x1 = PGB_MIN(ow, gp->w - ox0), .y0 = PGB_MAX(0, -oy0), .y1 = PGB_MIN(oh, gp->h - oy0),
                    .one_color = const_rgb, .color = { cr, cg, cb, 1.0f }, .q = q_const, .bm = bm, .smask = smask };
    if (gp->gray) c.color[0] = c.color[1] = c.color[2] = gray_of(cr, cg, cb);
    if (obj_surf->track_dirty) {
        c.x0 = PGB_MAX(c.x0, obj_surf->dirty_x0); c.x1 = PGB_MIN(c.x1, obj_surf->dirty_x1);
        c.y0 = PGB_MAX(c.y0, obj_surf->dirty_y0); c.y1 = PGB_MIN(c.y1, obj_surf->dirty_y1);
    }
    if (c.clip) {
        int cx0, cy0, cx1, cy1;
        pgb_surf_clip_bounds(c.clip, &cx0, &cy0, &cx1, &cy1);
        c.y0 = PGB_MAX(c.y0, cy0 - oy0); c.y1 = PGB_MIN(c.y1, cy1 - oy0);
    }
    if (c.x0 >= c.x1 || c.y0 >= c.y1) return;
    const int rows = c.y1 - c.y0;
    pgb_parallel_for_work((rows + PLANE_ROWS - 1) / PLANE_ROWS, nthreads, (uint64_t)rows * (uint64_t)(c.x1 - c.x0) * 4u, plane_obj_task, &c);
}

static void group_commit_object(pgb_group_plane *gp, const pgb_surface *obj_surf,
                                bool const_rgb, float cr, float cg, float cb,
                                float q_const, pgb_blend_mode bm, const uint8_t *smask, int nthreads) {
    group_commit_object_box(gp, obj_surf, 0, 0, NULL, const_rgb, cr, cg, cb, q_const, bm, smask, NULL, nthreads);
}

typedef struct group_exit_ctx {
    const pgb_group_plane *gp;
    pgb_surface *dst;
    pgb_group_plane *parent_grp;
    float grp_alpha;
    pgb_blend_mode grp_bm;
    const uint8_t *smask;
    int y0, y1;
    bool dst_hi;
} group_exit_ctx;

/* The columns of a finished group that fall in the parent and its clip; `crow` is NULL without one. False if none */
static bool plane_exit_span(const group_exit_ctx *c, int y, int py, int w, const pgb_surface *clip, int *sx0, int *sx1, const uint8_t **crow, int *rcx0) {
    const pgb_group_plane *const gp = c->gp;
    int rcx1 = w;
    *rcx0 = 0;
    *crow = clip && clip->clip ? pgb_surf_clip_row(clip, py, rcx0, &rcx1) : NULL;
    if (clip && clip->clip && !*crow) return false;
    *sx0 = PGB_MAX(gp->row[y][0], PGB_MAX(*rcx0, 0) - gp->x0);
    *sx1 = PGB_MIN(gp->row[y][1], PGB_MIN(rcx1, w) - gp->x0);
    return *sx0 < *sx1;
}

static PGB_ALWAYS_INLINE void plane_exit_to_group(const group_exit_ctx *c, int y, pgb_blend_mode bm) {
    const pgb_group_plane *const gp = c->gp;
    pgb_group_plane *const to = c->parent_grp;
    const int py = gp->y0 + y;
    int sx0, sx1, rcx0;
    const uint8_t *crow;
    if (py < 0 || py >= to->h || !plane_exit_span(c, y, py, to->w, c->dst, &sx0, &sx1, &crow, &rcx0)) return;
    const uint8_t *const srow = c->smask && c->dst ? c->smask + (size_t)py * (size_t)c->dst->w : NULL;
    const size_t from = (size_t)y * (size_t)gp->w, into = (size_t)py * (size_t)to->w;
    const pgb_f4 one = f4_all(1.0f);
    const bool ko = to->knockout;
    float room[PLANE_RUN * 4];
    int first = to->w, past = 0;
    plane_first_use(to, py, gp->x0 + sx0, gp->x0 + sx1);
    for (int run = sx0; run < sx1; run += PLANE_RUN) {
        const int end = PGB_MIN(run + PLANE_RUN, sx1);
        const float *below = NULL;
        bool looked = bm == PGB_BM_NORMAL;
        for (int x = run; x < end; x++) {
            const float *const own = gp->px + (from + (size_t)x) * 4u;
            const float fg = gp->F[from + (size_t)x], ag = own[3];
            const int px = gp->x0 + x;
            const uint8_t cv = crow ? crow[px - rcx0] : 255u;
            if ((fg <= 1e-6f && ag <= 1e-6f) || cv == 0) continue;
            if (!looked) {
                looked = true;
                below = plane_below(to, py, gp->x0 + run, gp->x0 + end, room);
            }
            if (px < first) first = px;
            past = px + 1;
            const float clip_v = cv < 255u ? (float)cv * (1.0f / 255.0f) : 1.0f;
            float q = c->grp_alpha;
            if (srow) q *= (float)srow[px] * (1.0f / 255.0f);
            pgb_f4 s = f4_all(0.0f);
            if (ag > 1e-6f) s = f4_unit(f4_div(f4_load(own), f4_all(ag)));
            if (to->gray) {
                float v[4];
                f4_store(v, s);
                s = f4_all(gray_of(v[0], v[1], v[2]));
            }
            s = f4_pick(i4_of(-1, -1, -1, 0), s, one);
            plane_put(to->px + (into + (size_t)px) * 4u, to->F ? to->F + into + px : NULL,
                      below ? below + (size_t)(x - run) * 4u : NULL, s, fg * clip_v, ag * clip_v * q, ko, bm);
        }
    }
    if (first < past) {
        if (first < to->row[py][0]) to->row[py][0] = first;
        if (past > to->row[py][1]) to->row[py][1] = past;
    }
}

static PGB_ALWAYS_INLINE void plane_exit_to_surface(const group_exit_ctx *c, int y, pgb_blend_mode bm) {
    const pgb_group_plane *const gp = c->gp;
    pgb_surface *const dst = c->dst;
    const int dy = gp->y0 + y;
    int sx0, sx1, rcx0;
    const uint8_t *crow;
    if (dy < 0 || dy >= dst->h || !plane_exit_span(c, y, dy, dst->w, dst, &sx0, &sx1, &crow, &rcx0)) return;
    const size_t at = (size_t)dy * (size_t)dst->w;
    uint16_t *const d16 = c->dst_hi ? dst->rgba16 + at * 4u : NULL;
    uint8_t *const d8 = c->dst_hi ? NULL : dst->rgba + at * 4u;
    const uint8_t *const srow = c->smask ? c->smask + at : NULL;
    const float *own = gp->px + ((size_t)y * (size_t)gp->w + (size_t)sx0) * 4u;
    const pgb_f4 in = f4_all(d16 ? 1.0f / 65535.0f : 1.0f / 255.0f);
    for (int x = sx0; x < sx1; x++, own += 4) {
        const float A = own[3];
        if (A <= 1e-6f) continue;
        const size_t dx = (size_t)(gp->x0 + x);
        float q = c->grp_alpha;
        if (crow) q *= (float)crow[dx - (size_t)rcx0] * (1.0f / 255.0f);
        if (srow) q *= (float)srow[dx] * (1.0f / 255.0f);
        if (q <= 1e-6f) continue;
        const pgb_f4 d = f4_mul(d16 ? f4_words(d16 + dx * 4u) : f4_bytes(d8 + dx * 4u), in);
        const float a = pgb_clampf(A * q, 0.0f, 1.0f);
        pgb_f4 out;
        if (bm == PGB_BM_NORMAL) {
            out = f4_mul(f4_all(q), f4_load(own));
        } else {
            const pgb_f4 s = f4_unit(f4_div(f4_load(own), f4_all(A)));
            out = f4_mul(f4_all(a), blend_over(bm, d, f4_pick(i4_of(-1, -1, -1, 0), s, f4_all(1.0f))));
        }
        out = f4_unit(f4_add(out, f4_mul(f4_all(1.0f - a), d)));
        if (d16) i4_to_words(d16 + dx * 4u, f4_trunc(f4_add(f4_mul(out, f4_all(65535.0f)), f4_all(0.5f))));
        else     i4_to_bytes(d8 + dx * 4u, f4_level(out));
    }
}

static void group_exit_task(int idx, int wid, void *arg) {
    (void)wid;
    const group_exit_ctx *const c = (const group_exit_ctx *)arg;
    const int y0 = c->y0 + idx * PLANE_ROWS, y1 = PGB_MIN(y0 + PLANE_ROWS, c->y1);
#define ROWS(m) for (int y = y0; y < y1; y++) { if (c->parent_grp) plane_exit_to_group(c, y, m); else plane_exit_to_surface(c, y, m); }
    EACH_BLEND(c->grp_bm, ROWS)
#undef ROWS
}
#undef EACH_BLEND

/* Composite completed group plane back onto parent destination surface or enclosing group plane. */
static void group_plane_composite_exit(const pgb_group_plane *gp, pgb_surface *dst,
                                       pgb_group_plane *parent_grp,
                                       float grp_alpha, pgb_blend_mode grp_bm,
                                       const uint8_t *smask, int nthreads) {
    if (!gp) return;
    if (!parent_grp && (!dst || (!dst->rgba && !(dst->rgba16 && dst->hi_state == 1)))) return;
    int y0 = gp->h, y1 = 0;
    uint64_t dirty_px = 0;
    for (int y = 0; y < gp->h; y++) {
        if (gp->row[y][0] >= gp->row[y][1]) continue;
        y0 = PGB_MIN(y0, y);
        y1 = y + 1;
        dirty_px += (uint64_t)(gp->row[y][1] - gp->row[y][0]);
    }
    if (y0 >= y1) return;
    if (!parent_grp) pgb_surface_mark_dirty_full(dst);
    group_exit_ctx ctx = {
        .gp = gp, .dst = dst, .parent_grp = parent_grp,
        .grp_alpha = grp_alpha, .grp_bm = grp_bm, .smask = smask,
        .y0 = y0, .y1 = y1,
        .dst_hi = (!parent_grp && dst->rgba16 != NULL && dst->hi_state == 1)
    };
    pgb_parallel_for_work((y1 - y0 + PLANE_ROWS - 1) / PLANE_ROWS, nthreads, dirty_px * 5u, group_exit_task, &ctx);
}
