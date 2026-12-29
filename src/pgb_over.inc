/* Included by pgb_rast.c. A suffix of normal, flat, unmasked paints is
 * a function of four incoming bytes. Different regions share the rest
 * of that function. Its argument can disappear even with no opaque paint.
 *
 * Everything here, including the edge calculations, targets the *existing*
 * byte compositor. Real-valued associativity would give different results.
 */
bool pgb_over_candidate(const pgb_fill_plan *f) {
    return f && f->quick && f->over_box;
}

typedef struct over_src { uint8_t c[4]; } over_src;
typedef struct over_node {
    over_src src;
    uint16_t next, depth;
} over_node;
typedef struct over_region {
    uint16_t x0, y0, x1, y1;
    uint16_t todo, head;
} over_region;
typedef struct over_leaf {
    over_region box;
    over_src value; /* resolved if head == 0 */
} over_leaf;
typedef struct over_cut {
    int x0, y0, x1, y1, ix0, iy0, ix1, iy1;
    over_src solid;
} over_cut;

enum { OVER_PARTS = 1024, OVER_NODES = 4096, OVER_STEPS = 16384 };
typedef struct over_space {
    over_region stack[OVER_PARTS];
    over_leaf leaves[OVER_PARTS];
    over_node nodes[OVER_NODES];
    over_cut cuts[PGB_OVER_MAX];
} over_space;

static inline uint32_t over_word(over_src a) {
    uint32_t w; memcpy(&w, a.c, 4); return w;
}
static inline void over_one(over_src *d, over_src s) {
    over_premul(d->c, s.c[0], s.c[1], s.c[2], s.c[3]);
}

/* Streaming case. The map lives in one deferred job and need not grow
 * with the number of input operators. Only the last job not in flight
 * can be extended. An already constant function stays constant. */
void pgb_over_append(pgb_over_map *t, float r, float g, float b, float alpha) {
    const unsigned a = (unsigned)(alpha * 255.0f + 0.5f);
    if (!a) return;
    over_src src = {{(uint8_t)(r * (float)a + 0.5f), (uint8_t)(g * (float)a + 0.5f),
                     (uint8_t)(b * (float)a + 0.5f), (uint8_t)a}};
    pgb_rank_append(&t->channels, src.c);
}

pgb_over_map *pgb_over_begin(pgb_surface *surf, const pgb_path *path, pgb_mat m,
                              float r, float g, float b, float alpha) {
    /* Reuse the real transform and classification. No second interpretation
     * of floating coordinates, clipping, or the small-polygon route. */
    pgb_plan_room room = {0};
    const pgb_fill_plan *p = pgb_raster_fill_plan(surf, (pgb_clip_state){0}, path, m, false,
                                                   r, g, b, alpha, PGB_BM_NORMAL, NULL, &room);
    pgb_over_map *t = NULL;
    if (pgb_over_candidate(p) && floorf(p->left) == p->left && floorf(p->right) == p->right &&
        floorf(p->top) == p->top && floorf(p->bottom) == p->bottom &&
        (p->right - p->left) * (p->bottom - p->top) >= 4096.f) {
        t = (pgb_over_map *)malloc(sizeof(*t));
        if (t) {
            t->x0 = (int)p->left; t->x1 = (int)p->right;
            t->y0 = (int)p->top; t->y1 = (int)p->bottom;
            pgb_rank_init(&t->channels);
            pgb_over_append(t, r, g, b, alpha);
        }
    }
    pgb_plan_room_free(&room);
    return t;
}

void pgb_over_apply(const pgb_over_map *t, pgb_surface *s, int y0, int y1) {
    const int width = t->x1 - t->x0;
    uint32_t value;
    memcpy(&value, t->channels.lo, 4);
    const bool constant = !memcmp(t->channels.lo, t->channels.hi, 4);
    uint8_t table[256][4];
    if (!constant) pgb_rank_expand(&t->channels, table);
    for (int y = PGB_MAX(y0, t->y0); y < PGB_MIN(y1, t->y1); y++) {
        uint8_t *d = s->rgba + ((size_t)y * s->w + t->x0) * 4u;
        if (constant) {
            over_span(d, width, value, 255);
        } else {
            for (int i = 0; i < width; i++, d += 4) {
                d[0] = table[d[0]][0]; d[1] = table[d[1]][1];
                d[2] = table[d[2]][2]; d[3] = table[d[3]][3];
            }
        }
    }
}

static inline over_cut over_geometry(const pgb_fill_plan *p) {
    const band_scan_ctx *c = &p->c;
    unsigned a = (unsigned)(c->alpha * 255.0f + 0.5f);
    over_src solid = {{(uint8_t)(c->r * (float)a + 0.5f), (uint8_t)(c->g * (float)a + 0.5f),
                       (uint8_t)(c->b * (float)a + 0.5f), (uint8_t)a}};
    return (over_cut){pgb_ifloorf(p->left), pgb_ifloorf(p->top), pgb_iceilf(p->right), pgb_iceilf(p->bottom),
                      pgb_iceilf(p->left), pgb_iceilf(p->top), pgb_ifloorf(p->right), pgb_ifloorf(p->bottom), solid};
}

/* After all cuts, every pixel in b has exactly the coverage of its first pixel.
 * The full-column route rounds opacity BEFORE multiplying by colour only on
 * full rows, just as in raster_fill_impl. Edges use blend_unpremul_cov. */
static inline over_src over_source(const pgb_fill_plan *p, const over_cut *q, over_region b) {
    const bool col = b.x0 >= q->ix0 && b.x1 <= q->ix1;
    const float cy = PGB_MIN((float)(b.y0 + 1), p->bottom) - PGB_MAX((float)b.y0, p->top);
    if (col && cy >= 0.9999f) return q->solid;
    const float cx = PGB_MIN((float)(b.x0 + 1), p->right) - PGB_MAX((float)b.x0, p->left);
    const float area = cx * cy;
    over_src z = {{0,0,0,0}};
    const band_scan_ctx *c = &p->c;
    if (cy > 1e-6f && area > 1e-6f)
        blend_unpremul_cov(z.c, c->r, c->g, c->b, area * c->alpha, PGB_BM_NORMAL);
    return z;
}

/* Test the whole domain. Each channel of a valid premultiplied source
 * acts by t -> s + round((255-a)t/255). Increments are 0 or 1.
 * The constant test does not require a bound on accumulated roundoff. */
static bool over_constant(const over_node *nodes, unsigned head, over_src *result) {
    over_src lo = {{0,0,0,0}}, hi = {{255,255,255,255}};
    for (unsigned i = head; i; i = nodes[i].next) {
        over_one(&lo, nodes[i].src); over_one(&hi, nodes[i].src);
    }
    *result = lo;
    return over_word(lo) == over_word(hi);
}

static void over_emit(uint8_t *dst, int w, const over_node *nodes, over_leaf a) {
    const over_region b = a.box;
    const int width = b.x1 - b.x0, height = b.y1 - b.y0;
    const size_t stride = (size_t)w * 4u;
    uint8_t *const start = dst + stride * b.y0 + 4u * b.x0;
    const unsigned depth = nodes[b.head].depth;
    bool flat = !b.head;
    if (!flat && depth >= 3) {
        /* Narrow the domain to the actual input if the backdrop is a solid. */
        memcpy(a.value.c, start, 4);
        uint8_t row[32];
        for (int k = 0; k < 32; k += 4) memcpy(row + k, a.value.c, 4);
        flat = true;
        for (int y = 0; y < height && flat; ++y) {
            const uint8_t *s = start + stride * y;
            int k = 0;
            for (; k + 8 <= width; k += 8)
                if (memcmp(s + k * 4, row, 32)) { flat = false; break; }
            if (flat && k < width && memcmp(s + k * 4, row, (size_t)(width - k) * 4u)) flat = false;
        }
        if (flat) for (unsigned i = b.head; i; i = nodes[i].next) over_one(&a.value, nodes[i].src);
    }
    if (flat) {
        for (int y = 0; y < height; y++)
            over_span(start + stride * y, width, over_word(a.value), 255u);
    } else if (depth >= 6 && (size_t)width * height >= 768u) {
        /* A diagonal ramp tabulates all 256^4 inputs, by channel independence. */
        uint8_t table[256][4];
        for (int i = 0; i < 256; i++) memset(table[i], i, 4);
        for (unsigned i = b.head; i; i = nodes[i].next) {
            const over_src src = nodes[i].src;
            over_span((uint8_t *)table, 256, over_word(src), src.c[3]);
        }
        for (int y = 0; y < height; y++) {
            uint8_t *d = start + stride * y;
            for (int x = 0; x < width; x++, d += 4) {
                d[0] = table[d[0]][0]; d[1] = table[d[1]][1];
                d[2] = table[d[2]][2]; d[3] = table[d[3]][3];
            }
        }
    } else {
        for (unsigned i = b.head; i; i = nodes[i].next) {
            const over_src src = nodes[i].src;
            for (int y = 0; y < height; y++)
                over_span(start + stride * y, width, over_word(src), src.c[3]);
        }
    }
}

/* Compile first. Failure cannot have changed the destination. With independent
 * set, success proves that earlier planned jobs on this entire strip can go.
 * All pending regions are disjoint. A head points towards later paints, so the
 * list, built backwards, is applied in the original PDF order. */
static bool over_compile(over_space *m, const pgb_fill_plan *const *plans, int n, int y0, int y1, bool independent) {
    pgb_surface *s = plans[0]->c.surf;
    unsigned pending = 1, used = 1, leaves = 0, steps = 0;
    m->nodes[0] = (over_node){0};
    m->stack[0] = (over_region){0, (uint16_t)y0, (uint16_t)s->w, (uint16_t)y1, (uint16_t)n, 0};
    for (int i = 0; i < n; i++) m->cuts[i] = over_geometry(plans[i]);
    while (pending) {
        over_region b = m->stack[--pending];
        over_src value = {{0,0,0,0}};
        bool frozen = false;
        while (b.todo) {
            if (++steps > OVER_STEPS) return false;
            const int i = b.todo - 1;
            const over_cut *q = &m->cuts[i];
            if (b.x0 >= q->x1 || b.y0 >= q->y1 || b.x1 <= q->x0 || b.y1 <= q->y0) {
                --b.todo;
                continue;
            }
            /* Peel off the exterior first. Then split whole columns/rows
             * from the fractional ones. No recursion, including on thin shapes. */
            if (pending >= OVER_PARTS) return false;
            over_region other = b;
            --other.todo;
            if (b.x0 < q->x0) { other.x1 = b.x0 = (uint16_t)q->x0; m->stack[pending++] = other; continue; }
            if (b.x1 > q->x1) { other.x0 = b.x1 = (uint16_t)q->x1; m->stack[pending++] = other; continue; }
            if (b.y0 < q->y0) { other.y1 = b.y0 = (uint16_t)q->y0; m->stack[pending++] = other; continue; }
            if (b.y1 > q->y1) { other.y0 = b.y1 = (uint16_t)q->y1; m->stack[pending++] = other; continue; }
            other.todo = b.todo;
            if (b.x0 < q->ix0 && q->ix0 < b.x1) { other.x1 = b.x0 = (uint16_t)q->ix0; m->stack[pending++] = other; continue; }
            if (b.x0 < q->ix1 && q->ix1 < b.x1) { other.x0 = b.x1 = (uint16_t)q->ix1; m->stack[pending++] = other; continue; }
            if (b.y0 < q->iy0 && q->iy0 < b.y1) { other.y1 = b.y0 = (uint16_t)q->iy0; m->stack[pending++] = other; continue; }
            if (b.y0 < q->iy1 && q->iy1 < b.y1) { other.y0 = b.y1 = (uint16_t)q->iy1; m->stack[pending++] = other; continue; }
            --b.todo;
            const over_src src = over_source(plans[i], q, b);
            if (!src.c[3]) continue;
            if (used >= OVER_NODES || src.c[0] > src.c[3] || src.c[1] > src.c[3] || src.c[2] > src.c[3]) return false;
            const unsigned depth = m->nodes[b.head].depth + 1u;
            m->nodes[used] = (over_node){src, b.head, (uint16_t)depth};
            b.head = (uint16_t)used++;
            /* Geometric checkpoints keep the cost linear on a single history. */
            if (src.c[3] == 255 || (depth >= 8 && !(depth & (depth - 1))) || !b.todo) {
                if (over_constant(m->nodes, b.head, &value)) { frozen = true; b.head = 0; break; }
            }
        }
        if (independent && !frozen) return false;
        if (!b.head && !frozen) continue;
        if (leaves >= OVER_PARTS) return false;
        m->leaves[leaves++] = (over_leaf){b, value};
    }
    /* A narrow, still-dependent leaf can be more expensive than a whole
     * vectorised span. Compare predicted work only after compilation, before
     * the first store. Falling back preserves all layer boundaries. */
    if (!independent && leaves > 8) {
        uint64_t straight = 0, split = 0;
        for (int i = 0; i < n; ++i) {
            const over_cut *q = &m->cuts[i];
            int h = PGB_MAX(0, PGB_MIN(q->y1, y1) - PGB_MAX(q->y0, y0));
            straight += (uint64_t)h * (q->x1 - q->x0 + 8);
        }
        for (unsigned k = 0; k < leaves; ++k) {
            const over_region b = m->leaves[k].box;
            const uint64_t w = b.x1 - b.x0, h = b.y1 - b.y0, depth = m->nodes[b.head].depth;
            split += !depth ? h * (w + 8) : depth >= 6 && w * h >= 768 ?
                     256 * depth + 3 * w * h : depth * h * (w + 8);
        }
        if (split >= straight) return false;
    }
    for (unsigned k = 0; k < leaves; k++) over_emit(s->rgba, s->w, m->nodes, m->leaves[k]);
    return true;
}

bool pgb_over_strip(const pgb_fill_plan *const *plans, int n, int y0, int y1, bool independent) {
    if (n <= 0 || n > PGB_OVER_MAX || !pgb_over_candidate(plans[0])) return false;
    pgb_surface *s = plans[0]->c.surf;
    if (s->w < 1 || s->w > UINT16_MAX || y0 < 0 || y0 >= y1 || y1 > s->h || y1 > UINT16_MAX) return false;
    double work = 0;
    for (int i = 0; i < n; i++) {
        const pgb_fill_plan *p = plans[i];
        if (!pgb_over_candidate(p) || p->c.surf != s) return false;
        work += (double)(p->right - p->left) * PGB_MAX(0.f, PGB_MIN(p->bottom, (float)y1) - PGB_MAX(p->top, (float)y0));
    }
    if (work < (independent ? (double)s->w * (y1 - y0) : 8192.0)) return false;
    over_space *m = (over_space *)malloc(sizeof(*m));
    if (!m) return false;
    bool ok = over_compile(m, plans, n, y0, y1, independent);
    free(m);
    return ok;
}
