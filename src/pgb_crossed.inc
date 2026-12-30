/* Many edges that cross each other in a strip. To cut the strip at each crossing, from side to side, would take as many times all the
 * edges as crossings there are. But a crossing changes only the two that cross: how much the winding is to the left of each one. So each
 * edge is followed on its own, up and down from the middle of the strip, by the crossings it has, and is added in as many pieces as
 * times it starts or ceases to be the outline */

enum { CROSSED_FEW = 5, CROSSED_STACK = 1024, CROSSED_MOST = 1 << 20 };

typedef struct edge_cross { uint32_t l, r; float t; } edge_cross; /* the edges, from left to right in the middle, and where: 0 to 1 */
typedef struct cross_at { float t; int32_t turn; } cross_at;
typedef struct cross_key { float x; uint32_t i; } cross_key;

typedef struct cross_list { edge_cross *at, *own; size_t n, cap, most; } cross_list;

static bool cross_room(cross_list *l) {
    const size_t cap = l->cap * 4u;
    if (l->n >= l->most) return false;
    edge_cross *const p = (edge_cross *)realloc(l->own, cap * sizeof(*p));
    if (!p) return false;
    if (!l->own) memcpy(p, l->at, l->n * sizeof(*p));
    l->own = l->at = p;
    l->cap = cap;
    return true;
}

/* The pairs that have the other order at the top of the strip, or at its bottom, than in the middle */
static bool cross_find(const strip_edge *se, size_t m, bool top, cross_key *key, cross_list *l) {
    const float least = top ? 0.0f : 0.5f, most = top ? 0.5f : 1.0f;
    for (size_t i = 0; i < m; i++) {
        const cross_key v = { top ? se[i].xa : se[i].xb, (uint32_t)i };
        size_t j = i;
        for (; j > 0 && key[j - 1].x > v.x; j--) {
            const strip_edge *const p = &se[key[j - 1].i], *const q = &se[i];
            const float da = p->xa - q->xa, db = q->xb - p->xb; /* of the same sign: how far apart they are at each end */
            key[j] = key[j - 1];
            if (l->n == l->cap && !cross_room(l)) return false;
            /* one upon the other, they may seem to cross anywhere: always in this half */
            l->at[l->n++] = (edge_cross){ key[j - 1].i, (uint32_t)i, da + db != 0.0f ? pgb_clampf(da / (da + db), least, most) : 0.5f };
        }
        key[j] = v;
    }
    return true;
}

/* Adds one edge from the middle of the strip on, up or down, by its crossings, sorted by how far they are. w: the winding on its left */
static void cross_follow(const strip_edge *e, cross_at *c, size_t n, int32_t w, bool up, float ya, float high, float ytop, const row_out *o) {
    for (size_t i = 1; i < n; i++) {
        const cross_at v = c[i];
        size_t j = i;
        for (; j > 0 && (up ? c[j - 1].t < v.t : c[j - 1].t > v.t); j--) c[j] = c[j - 1];
        c[j] = v;
    }
    const float end = up ? 0.0f : 1.0f;
    float from = 0.5f;
    bool in0 = winds_in(o, w), in1 = winds_in(o, w + e->dir);
    for (size_t i = 0; i <= n; i++) {
        bool is0 = in0, is1 = in1;
        if (i < n) {
            w += c[i].turn;
            is0 = winds_in(o, w);
            is1 = winds_in(o, w + e->dir);
            if (is0 == in0 && is1 == in1) continue;
        }
        const float to = i < n ? c[i].t : end;
        if (in0 != in1) {
            const int32_t dy = abs(in_parts(ya + high * to - ytop) - in_parts(ya + high * from - ytop));
            const float a = e->xa + (e->xb - e->xa) * from, b = e->xa + (e->xb - e->xa) * to;
            row_add_edge(o->row, o->x0, o->x1, PGB_MIN(a, b), PGB_MAX(a, b), in1 == (o->sign > 0) ? dy : -dy);
        }
        in0 = is0;
        in1 = is1;
        from = to;
    }
}

/* The strip from ya to yb, with its edges in the order they have in the middle. False if it did nothing */
static bool strip_crossed(const strip_edge *se, size_t m, float ya, float yb, float ytop, int32_t w0, const row_out *o) {
    edge_cross few[CROSSED_STACK];
    const size_t each = sizeof(cross_key) + sizeof(int32_t) + sizeof(uint32_t);
    uint64_t mem_few[1024];
    char *const mem = (m + 1u) * each <= sizeof(mem_few) ? (char *)mem_few : (char *)malloc((m + 1u) * each);
    if (!mem) return false;
    cross_key *const key = (cross_key *)mem;
    int32_t *const left = (int32_t *)(key + m + 1u);
    uint32_t *const first = (uint32_t *)(left + m + 1u);
    cross_at at_few[CROSSED_STACK], *at = at_few;
    cross_list l = { few, NULL, 0, CROSSED_STACK, PGB_MIN(m * 256u, (size_t)CROSSED_MOST) };
    left[0] = w0;
    for (size_t i = 0; i < m; i++) left[i + 1u] = left[i] + se[i].dir;
    bool all = true;
    for (int half = 0; half < 2 && all; half++) {
        const bool up = half == 0;
        if (up) {
            all = cross_find(se, m, true, key, &l);
            const size_t n_up = l.n;
            all = all && cross_find(se, m, false, key, &l);
            if (all && 2u * l.n > CROSSED_STACK) at = (cross_at *)malloc(2u * l.n * sizeof(*at));
            all = all && at;
            if (!all) break;
            first[m] = (uint32_t)n_up; /* kept for the other half */
        }
        const size_t n_up = first[m], a = up ? 0 : n_up, b = up ? n_up : l.n;
        memset(first, 0, m * sizeof(*first));
        for (size_t i = a; i < b; i++) first[l.at[i].l]++, first[l.at[i].r]++;
        uint32_t sum = 0;
        for (size_t i = 0; i < m; i++) { const uint32_t n = first[i]; first[i] = sum; sum += n; }
        for (size_t i = a; i < b; i++) {
            const edge_cross *const c = &l.at[i];
            at[first[c->l]++] = (cross_at){ c->t, se[c->r].dir };
            at[first[c->r]++] = (cross_at){ c->t, -se[c->l].dir };
        }
        for (size_t i = 0; i < m; i++) { /* first[i] is now where those of i end */
            const uint32_t from = i ? first[i - 1] : 0;
            cross_follow(&se[i], at + from, first[i] - from, left[i], up, ya, yb - ya, ytop, o);
        }
        first[m] = (uint32_t)n_up;
    }
    if (at != at_few) free(at);
    free(l.own);
    if (mem != (char *)mem_few) free(mem);
    return all;
}
