/* Included by pgb_rast.c. Outlines that go around no point the other way, as those of strokes: they pile up where a line crosses
 * itself or turns, and the winding is 1, 2, 3 there, but never less than 0.
 *
 * Adding their signed areas, up to a whole pixel, gives the coverage of any pixel but those that have a part with a winding of 0
 * and another with 2 or more. In a row, whatever goes through it does so in pieces that only go down, or only up, and each one is
 * crossed once at most on the way from the left to a point. So the pieces that touch a pixel, and what is on the left of it, bound
 * the winding there; and the few pixels where it may be both are drawn from the true outline of the pieces around them. */

typedef struct row_piece {
    int lo, hi;        /* the pixels it touches; x0 - 1: those on the left, x1: on the right */
    float top, bottom; /* where it starts and ends in the row */
    uint32_t e0, e1;   /* its edges, all of them between these */
    int dir;           /* 1: what is on its right is in once more */
    int next;          /* in the row, or -1 */
} row_piece;

typedef struct loose_end { float y; int turn, piece; } loose_end;

/* Where there are very many, a sweep down the row. The edges are kept from left to right, and nothing is done but where one starts or
 * ends, or two that are next to each other change places: so the work goes with the times that happens, and not with their square */
typedef struct sweep_edge {
    double x, y, slope, end; /* goes through (x, y), and ends at row `end`; rows count from the top of this one */
    float since;             /* from where it has not been added yet */
    int32_t dir, w;          /* how many times what is on its left is in, and what it adds to that */
    int32_t place;           /* in `line`, or -1 */
} sweep_edge;
enum { SLOTS = 2048 };
typedef struct sweep_turn { double y; int32_t a, b; } sweep_turn; /* a, that was on the left of b, goes past it */
typedef struct sweep_wait { sweep_turn t; int32_t next; } sweep_wait;
typedef struct sweep_key { double x, slope; int32_t e; } sweep_key;

typedef struct sweep {
    sweep_edge *e;
    int32_t *line;           /* from left to right, with free places (-1) among them */
    int32_t *starts, *ends;
    sweep_key *keys;
    size_t cap, n_line;
    void *mem;
    sweep_turn *heap;        /* those of the slot of the row that is under way and before */
    size_t n_heap, cap_heap;
    sweep_wait *wait;        /* the others, by slot */
    size_t cap_wait;
    int32_t slots[SLOTS], unused, slot, n_slots;
    int32_t *row;
    int x0, x1;
} sweep;

typedef struct piled_room {
    row_piece *all;     /* of all the rows */
    size_t n_all, cap_all;
    row_piece **by_lo, **by_hi;
    row_piece **near;   /* those that the next pixels to be drawn may touch */
    loose_end *loose;
    int *up, *open;     /* pieces on the left that end where another starts are one; and how many ends of each have no other */
    int *with;          /* those on the left that the pixels in doubt need */
    int *left;          /* those on the left that may be needed, by place in by_hi */
    size_t cap_row;
    void *row_mem;
    row_scratch rs;
    void *rs_mem;
    int32_t *tmp;
    size_t cap_tmp;
    sweep sw;
} piled_room;

static void piled_room_free(piled_room *r) {
    free(r->all);
    free(r->row_mem);
    free(r->rs_mem);
    free(r->tmp);
    free(r->sw.mem);
    free(r->sw.heap);
    free(r->sw.wait);
}

static bool piled_row_room(piled_room *r, size_t n) {
    if (n <= r->cap_row) return true;
    const size_t cap = PGB_MAX(n, r->cap_row * 2u + 64u);
    free(r->row_mem);
    r->cap_row = 0;
    uint8_t *m = (uint8_t *)(r->row_mem = malloc(cap * (3u * sizeof(row_piece *) + 2u * sizeof(loose_end) + 4u * sizeof(int))));
    if (!m) return false;
    r->by_lo = (row_piece **)m; m += cap * sizeof(row_piece *);
    r->by_hi = (row_piece **)m; m += cap * sizeof(row_piece *);
    r->near = (row_piece **)m; m += cap * sizeof(row_piece *);
    r->loose = (loose_end *)m; m += 2u * cap * sizeof(loose_end);
    r->up = (int *)m;
    r->open = r->up + cap;
    r->with = r->open + cap;
    r->left = r->with + cap;
    r->cap_row = cap;
    return true;
}

static bool piled_scan_room(piled_room *r, size_t n) {
    if (n <= r->rs.cap) return true;
    const size_t cap = PGB_MAX(n, r->rs.cap * 2u + 64u);
    free(r->rs_mem);
    r->rs.cap = 0;
    r->rs_mem = malloc(cap * (2u * sizeof(strip_edge) + sizeof(row_edge) + 2u * sizeof(float) + 3u * sizeof(uint32_t) + 2u * sizeof(int32_t)) + 64u);
    if (!r->rs_mem) return false;
    r->rs.re = (row_edge *)r->rs_mem;
    r->rs.se = (strip_edge *)(r->rs.re + cap);
    r->rs.ys = (float *)(r->rs.se + 2u * cap);
    r->rs.first = (uint32_t *)(r->rs.ys + 2u * cap + 2u);
    r->rs.turn = (int32_t *)(r->rs.first + 2u * cap + 3u);
    r->rs.order = (uint32_t *)(r->rs.turn + 2u * cap + 3u);
    r->rs.cap = cap;
    return true;
}

static int cmp_piece_lo(const void *a, const void *b) { return (*(row_piece *const *)a)->lo - (*(row_piece *const *)b)->lo; }
static int cmp_piece_hi(const void *a, const void *b) { return (*(row_piece *const *)a)->hi - (*(row_piece *const *)b)->hi; }

static void sort_pieces(row_piece **a, size_t n, bool by_hi) {
    if (n > 32) { qsort(a, n, sizeof(*a), by_hi ? cmp_piece_hi : cmp_piece_lo); return; }
    for (size_t i = 1; i < n; i++) {
        row_piece *const v = a[i];
        size_t j = i;
        if (by_hi) for (; j > 0 && a[j - 1]->hi > v->hi; j--) a[j] = a[j - 1];
        else       for (; j > 0 && a[j - 1]->lo > v->lo; j--) a[j] = a[j - 1];
        a[j] = v;
    }
}

/* An end that is within the row. What it changes on its right, below it, is undone where another piece goes on from there */
static size_t piled_end(piled_room *r, size_t n_loose, int piece, float y, int turn) {
    enum { TOL_INV = 4096 };
    for (size_t i = n_loose; i-- > 0;) {
        const loose_end q = r->loose[i];
        if (q.turn != -turn || fabsf(q.y - y) * (float)TOL_INV > 1.0f) continue;
        int a = piece, b = q.piece;
        while (r->up[a] != a) a = r->up[a] = r->up[r->up[a]];
        while (r->up[b] != b) b = r->up[b] = r->up[r->up[b]];
        r->open[b]--;
        if (a != b) { r->up[a] = b; r->open[b] += r->open[a]; }
        r->loose[i] = r->loose[n_loose - 1u];
        return n_loose - 1u;
    }
    int a = piece;
    while (r->up[a] != a) a = r->up[a];
    r->open[a]++;
    r->loose[n_loose] = (loose_end){ y, turn, piece };
    return n_loose + 1u;
}

/* The pixels [p, q) of a row, from the n pieces of `near` that touch them and `with`; w0: how many times what else is on the left goes around */
static void piled_draw(piled_room *r, const rast_edge *edges, size_t n, size_t n_with, int w0, float ytop, int32_t sign,
                       int32_t *row, int x0, int x1, int p, int q, int *at, int32_t *sum) {
    const float ybot = ytop + 1.0f;
    size_t ne = 0;
    for (size_t i = 0; i < n + n_with; i++) {
        const row_piece *const c = i < n ? r->near[i] : &r->all[r->with[i - n]];
        if (i < n && (c->lo >= q || c->hi < p)) continue;
        ne += c->e1 - c->e0 + 1u;
    }
    const size_t wide = (size_t)(q - p) + 4u;
    if (wide > r->cap_tmp) {
        free(r->tmp);
        r->cap_tmp = wide * 2u + 64u;
        r->tmp = (int32_t *)malloc(r->cap_tmp * sizeof(int32_t));
        if (!r->tmp) r->cap_tmp = 0;
    }
    if (!r->tmp || !piled_scan_room(r, ne)) return; /* it stays as the sum */
    ne = 0;
    for (size_t i = 0; i < n + n_with; i++) {
        const row_piece *const c = i < n ? r->near[i] : &r->all[r->with[i - n]];
        if (i < n && (c->lo >= q || c->hi < p)) continue;
        for (uint32_t k = c->e0; k <= c->e1; k++) {
            const rast_edge *const e = &edges[k];
            if (e->y0 >= ybot || e->y1 <= ytop) continue;
            const float slope = (e->x1 - e->x0) / (e->y1 - e->y0);
            const float xa = e->y0 >= ytop ? e->x0 : e->x0 + (ytop - e->y0) * slope, xb = e->y1 <= ybot ? e->x1 : e->x0 + (ybot - e->y0) * slope;
            r->rs.re[ne++] = (row_edge){ PGB_MIN(xa, xb), PGB_MAX(xa, xb), xa, xb, e, 0, 0 };
        }
    }
    memset(r->tmp, 0, wide * sizeof(int32_t));
    if (w0 != 0) r->tmp[0] = sign * WHOLE;
    if (ne > 0) {
        const row_out o = { r->tmp, p, q, sign, false, INT32_MAX };
        int32_t net;
        bool same;
        sort_row_edges(r->rs.re, ne);
        const size_t nu = row_strips(r->rs.re, ne, ytop, ybot, &r->rs, &net, &same);
        row_walk(r->rs.re, ne, nu, ybot, sign * w0, &r->rs, &o);
    }
    for (; *at < p; ++*at) *sum += row[*at - x0];
    int32_t was = *sum, is = was, all = 0;
    for (int x = p; x < q; x++) {
        was += row[x - x0];
        all += r->tmp[x - p];
        const int32_t v = sign * cover_of(all, false);
        row[x - x0] = v - is;
        is = v;
    }
    if (q < x1) row[q - x0] += was - is;
    *at = q;
    *sum = is;
}

enum { NO_W = INT32_MIN / 2 }; /* of an edge that has just come */

static inline double sweep_x(const sweep_edge *e, double y) { return e->x + (y - e->y) * e->slope; }
static inline int sweep_side(const sweep_edge *e) { return (e->w + e->dir > 0) - (e->w > 0); } /* 1: it is where the inside starts */

/* What edge e covers down to y */
static void sweep_add(sweep *s, sweep_edge *e, float y) {
    const int side = sweep_side(e);
    if (side != 0 && y > e->since) {
        const float a = (float)sweep_x(e, e->since), b = (float)sweep_x(e, y);
        const int32_t dy = in_parts(y) - in_parts(e->since);
        if (dy != 0) row_add_edge(s->row, s->x0, s->x1, PGB_MIN(a, b), PGB_MAX(a, b), side > 0 ? dy : -dy);
    }
    e->since = y;
}

static void sweep_push(sweep *s, sweep_turn t) {
    if (s->n_heap == s->cap_heap) {
        const size_t cap = s->cap_heap * 2u + 64u;
        sweep_turn *const h = (sweep_turn *)realloc(s->heap, cap * sizeof(sweep_turn));
        if (!h) return;
        s->heap = h;
        s->cap_heap = cap;
    }
    size_t k = s->n_heap++;
    for (; k > 0 && s->heap[(k - 1u) / 2u].y > t.y; k = (k - 1u) / 2u) s->heap[k] = s->heap[(k - 1u) / 2u];
    s->heap[k] = t;
}

/* Notes where the edge at place i goes past the next one, if it does */
static void sweep_look(sweep *s, size_t i, double now) {
    size_t j = i + 1u;
    while (j < s->n_line && s->line[j] < 0) j++;
    if (j >= s->n_line) return;
    const int32_t a = s->line[i], b = s->line[j];
    const sweep_edge *const p = &s->e[a], *const q = &s->e[b];
    const double nearer = p->slope - q->slope;
    if (!(nearer > 0.0)) return; /* so two of them change places only once */
    const double y = PGB_MAX(now, now + (sweep_x(q, now) - sweep_x(p, now)) / nearer);
    if (!(y < PGB_MIN(p->end, q->end))) return;
    const sweep_turn t = { y, a, b };
    const int32_t slot = (int32_t)(y * (double)s->n_slots);
    if (slot <= s->slot) { sweep_push(s, t); return; }
    int32_t k = s->unused;
    if (PGB_UNLIKELY(k < 0)) {
        const size_t cap = s->cap_wait * 2u + 1024u;
        sweep_wait *const v = (sweep_wait *)realloc(s->wait, cap * sizeof(sweep_wait));
        if (!v) return;
        s->wait = v;
        for (size_t n = cap; n-- > s->cap_wait;) { v[n].next = k; k = (int32_t)n; }
        s->cap_wait = cap;
    }
    s->unused = s->wait[k].next;
    s->wait[k] = (sweep_wait){ t, s->slots[slot] };
    s->slots[slot] = k;
}

static sweep_turn sweep_pop(sweep *s) {
    const sweep_turn top = s->heap[0], v = s->heap[--s->n_heap];
    size_t k = 0;
    for (size_t c; (c = 2u * k + 1u) < s->n_heap; k = c) {
        if (c + 1u < s->n_heap && s->heap[c + 1u].y < s->heap[c].y) c++;
        if (s->heap[c].y >= v.y) break;
        s->heap[k] = s->heap[c];
    }
    s->heap[k] = v;
    return top;
}

/* Whether there is one before y; if so it is at the top of the heap */
static bool sweep_turns(sweep *s, double y) {
    const int32_t to = PGB_MIN((int32_t)(y * (double)s->n_slots), s->n_slots - 1);
    while (s->n_heap == 0 && s->slot < to) {
        int32_t k = s->slots[++s->slot];
        while (k >= 0) {
            const int32_t next = s->wait[k].next;
            sweep_push(s, s->wait[k].t);
            s->wait[k].next = s->unused;
            s->unused = k;
            k = next;
        }
    }
    return s->n_heap > 0 && s->heap[0].y < y;
}

static int cmp_sweep_key(const void *a, const void *b) {
    const sweep_key *const p = (const sweep_key *)a, *const q = (const sweep_key *)b;
    return p->x != q->x ? (p->x > q->x) - (p->x < q->x) : p->slope != q->slope ? (p->slope > q->slope) - (p->slope < q->slope) : (p->e > q->e) - (p->e < q->e);
}

/* The same for the first n edges, but only along some lines of the row: for where nearly all of them go past each other */
static void sweep_lines(sweep *s, size_t n, size_t n_starts) {
    enum { LINES = 32 };
    size_t m = 0, is = 0;
    sweep_key *const v = s->keys;
    for (size_t i = 0; i < n; i++) if (s->e[i].y <= 0.0) v[m++].e = (int32_t)i;
    for (int l = 0; l < LINES; l++) {
        const double y = ((double)l + 0.5) / LINES;
        size_t kept = 0;
        for (size_t i = 0; i < m; i++) if (s->e[v[i].e].end > y) v[kept++].e = v[i].e;
        for (m = kept; is < n_starts && s->e[s->starts[is]].y <= y; is++) if (s->e[s->starts[is]].end > y) v[m++].e = s->starts[is];
        size_t moves = 0;
        for (size_t i = 0; i < m; i++) v[i].x = sweep_x(&s->e[v[i].e], y);
        for (size_t i = 1; i < m && moves < m * 16u; i++) { /* most are still in their order */
            const sweep_key k = v[i];
            size_t j = i;
            for (; j > 0 && v[j - 1u].x > k.x; j--) v[j] = v[j - 1u];
            v[j] = k;
            moves += i - j;
        }
        if (moves >= m * 16u) qsort(v, m, sizeof(*v), cmp_sweep_key);
        int32_t w = 0;
        for (size_t i = 0; i < m; i++) {
            const int32_t was = w;
            w += s->e[v[i].e].dir;
            if ((was > 0) != (w > 0)) row_add_edge(s->row, s->x0, s->x1, (float)v[i].x, (float)v[i].x, w > 0 ? WHOLE / LINES : -(WHOLE / LINES));
        }
    }
}

/* The first that is there from place i on, and the last before it; n_line and SIZE_MAX if there is none */
static inline size_t sweep_next(const sweep *s, size_t i) {
    while (i < s->n_line && s->line[i] < 0) i++;
    return i;
}
static inline size_t sweep_prev(const sweep *s, size_t i) {
    while (i-- > 0) if (s->line[i] >= 0) return i;
    return SIZE_MAX;
}

static inline void sweep_move(sweep *s, size_t to, size_t from) {
    const int32_t e = s->line[to] = s->line[from];
    s->e[e].place = (int32_t)to;
}

/* Puts edge e, that starts at y, where it goes: the others make room up to the closest free place. All that moves is in [*lo, *hi] */
static void sweep_put(sweep *s, int32_t e, double y, size_t *lo, size_t *hi) {
    const double x = s->e[e].x, slope = s->e[e].slope;
    size_t a = 0, b = s->n_line;
    while (a < b) {
        const size_t mid = (a + b) / 2u, k = sweep_next(s, mid);
        if (k >= b) { b = mid; continue; }
        const sweep_edge *const q = &s->e[s->line[k]];
        const double at = sweep_x(q, y);
        if (at > x || (at == x && q->slope > slope)) b = mid; else a = k + 1u;
    }
    size_t far = 0;
    for (;; far++) {
        if (a + far >= s->n_line) { /* the end, there is always room */
            s->line[s->n_line++] = -1;
            far = s->n_line - 1u - a;
        }
        if (s->line[a + far] < 0) {
            for (size_t k = a + far; k > a; k--) sweep_move(s, k, k - 1u);
            *lo = PGB_MIN(*lo, a);
            *hi = PGB_MAX(*hi, a + far);
            break;
        }
        if (a > far && s->line[a - 1u - far] < 0) {
            const size_t free_at = a - 1u - far;
            for (size_t k = free_at; k + 1u < a; k++) sweep_move(s, k, k + 1u);
            *lo = PGB_MIN(*lo, free_at);
            *hi = PGB_MAX(*hi, a - 1u);
            a--;
            break;
        }
    }
    s->line[a] = e;
    s->e[e].place = (int32_t)a;
}

static bool sweep_room(sweep *s, size_t n) {
    if (n <= s->cap) return true;
    const size_t cap = n + n / 2u;
    free(s->mem);
    s->cap = 0;
    uint8_t *m = (uint8_t *)(s->mem = malloc(cap * (sizeof(sweep_edge) + sizeof(sweep_key) + 4u * sizeof(int32_t))));
    if (!m) return false;
    s->e = (sweep_edge *)m; m += cap * sizeof(sweep_edge);
    s->keys = (sweep_key *)m; m += cap * sizeof(sweep_key);
    s->line = (int32_t *)m;
    s->starts = s->line + 2u * cap;
    s->ends = s->starts + cap;
    s->cap = cap;
    return true;
}

/* A whole row, that has `ne` edges or fewer. False if there is no room */
static bool piled_sweep(piled_room *r, const rast_edge *edges, int first, size_t ne, float ytop, int32_t sign, int32_t *row, int x0, int x1) {
    sweep *const s = &r->sw;
    const size_t wide = (size_t)(x1 - x0) + 4u;
    if (wide > r->cap_tmp) {
        free(r->tmp);
        r->cap_tmp = wide;
        r->tmp = (int32_t *)malloc(wide * sizeof(int32_t));
        if (!r->tmp) r->cap_tmp = 0;
    }
    if (!r->tmp || !sweep_room(s, ne)) return false;
    memset(r->tmp, 0, wide * sizeof(int32_t));
    s->row = r->tmp;
    s->x0 = x0;
    s->x1 = x1;
    s->n_heap = 0;
    s->unused = -1;
    for (size_t k = 0; k < s->cap_wait; k++) { s->wait[k].next = s->unused; s->unused = (int32_t)k; }
    s->slot = 0;
    s->n_slots = (int32_t)PGB_MIN(PGB_MAX(ne * 2u, (size_t)32), (size_t)SLOTS);
    memset(s->slots, -1, (size_t)s->n_slots * sizeof(*s->slots));
    size_t n = 0, n_keys = 0, n_starts = 0, n_ends = 0;
    for (int i = first; i >= 0; i = r->all[i].next) {
        for (uint32_t k = r->all[i].e0; k <= r->all[i].e1; k++) {
            const rast_edge *const e = &edges[k];
            const double a = (double)e->y0 - ytop, b = (double)e->y1 - ytop;
            if (a >= 1.0 || b <= 0.0) continue;
            const double slope = ((double)e->x1 - e->x0) / ((double)e->y1 - e->y0);
            s->e[n] = (sweep_edge){ a >= 0.0 ? e->x0 : e->x0 - a * slope, PGB_MAX(a, 0.0), slope, PGB_MIN(b, 1.0), (float)PGB_MAX(a, 0.0), e->dir * sign, 0, -1 };
            if (a > 0.0) s->starts[n_starts++] = (int32_t)n;
            else         s->keys[n_keys++] = (sweep_key){ s->e[n].x, slope, (int32_t)n };
            n++;
        }
    }
    qsort(s->keys, n_keys, sizeof(*s->keys), cmp_sweep_key);
    enum { APART = 4 }; /* a free place after this many */
    int32_t w = 0;
    s->n_line = 0;
    for (size_t i = 0; i < n_keys; i++) {
        sweep_edge *const e = &s->e[s->keys[i].e];
        e->place = (int32_t)s->n_line;
        e->w = w;
        w += e->dir;
        s->line[s->n_line++] = s->keys[i].e;
        if (i % APART == APART - 1u && n_starts > 0) s->line[s->n_line++] = -1;
    }
    for (size_t i = 0; i < s->n_line; i++) if (s->line[i] >= 0) sweep_look(s, i, 0.0);
    n_keys = 0;
    for (size_t i = 0; i < n_starts; i++) s->keys[n_keys++] = (sweep_key){ s->e[s->starts[i]].y, 0.0, s->starts[i] };
    qsort(s->keys, n_keys, sizeof(*s->keys), cmp_sweep_key);
    for (size_t i = 0; i < n_starts; i++) s->starts[i] = s->keys[i].e;
    n_keys = 0;
    for (size_t i = 0; i < n; i++) if (s->e[i].end < 1.0) s->keys[n_keys++] = (sweep_key){ s->e[i].end, 0.0, (int32_t)i };
    qsort(s->keys, n_keys, sizeof(*s->keys), cmp_sweep_key);
    for (n_ends = 0; n_ends < n_keys; n_ends++) s->ends[n_ends] = s->keys[n_ends].e;

    size_t turns = 0;
    const size_t most = n * 16u + 32768u; /* so a row takes a few milliseconds at worst */
    for (size_t is = 0, ie = 0;;) {
        const double y = PGB_MIN(is < n_starts ? s->e[s->starts[is]].y : 1.0, ie < n_ends ? s->e[s->ends[ie]].end : 1.0);
        while (turns <= most && sweep_turns(s, y)) {
            const sweep_turn t = sweep_pop(s);
            turns++;
            sweep_edge *const a = &s->e[t.a], *const b = &s->e[t.b];
            if (a->place < 0 || b->place <= a->place) continue; /* it has ended, or this had been noted twice */
            const size_t at = (size_t)a->place, by = (size_t)b->place;
            if (by != at + 1u && sweep_next(s, at + 1u) != by) continue; /* another is between them */
            const int before[2] = { sweep_side(a), sweep_side(b) };
            const int32_t left = a->w;
            const sweep_edge was_a = *a, was_b = *b;
            b->w = left;
            a->w = left + b->dir;
            if (sweep_side(a) != before[0]) { const int32_t now = a->w; a->w = was_a.w; sweep_add(s, a, (float)t.y); a->w = now; }
            if (sweep_side(b) != before[1]) { const int32_t now = b->w; b->w = was_b.w; sweep_add(s, b, (float)t.y); b->w = now; }
            s->line[at] = t.b;
            s->line[by] = t.a;
            b->place = (int32_t)at;
            a->place = (int32_t)by;
            const size_t before_b = sweep_prev(s, at);
            if (before_b != SIZE_MAX) sweep_look(s, before_b, t.y);
            sweep_look(s, by, t.y);
        }
        if (turns > most) {
            memset(r->tmp, 0, wide * sizeof(int32_t));
            sweep_lines(s, n, n_starts);
            break;
        }
        if (y >= 1.0) break;
        /* All that starts or ends at y */
        size_t lo = SIZE_MAX, hi = 0;
        for (; ie < n_ends && s->e[s->ends[ie]].end == y; ie++) {
            sweep_edge *const e = &s->e[s->ends[ie]];
            if (e->place < 0) continue;
            sweep_add(s, e, (float)y);
            lo = PGB_MIN(lo, (size_t)e->place);
            hi = PGB_MAX(hi, (size_t)e->place);
            s->line[e->place] = -1;
            e->place = -1;
        }
        for (; is < n_starts && s->e[s->starts[is]].y == y; is++) {
            s->e[s->starts[is]].w = NO_W;
            sweep_put(s, s->starts[is], y, &lo, &hi);
        }
        const size_t left = sweep_prev(s, lo);
        w = left != SIZE_MAX ? s->e[s->line[left]].w + s->e[s->line[left]].dir : 0;
        for (size_t i = lo; i < s->n_line; i++) {
            if (s->line[i] < 0) continue;
            sweep_edge *const e = &s->e[s->line[i]];
            if (e->w == w && i > hi) break;
            if (e->w != w) {
                const int32_t was = e->w;
                const int side = sweep_side(e);
                e->w = w;
                if (was != NO_W && sweep_side(e) != side) { e->w = was; sweep_add(s, e, (float)y); e->w = w; }
            }
            w += e->dir;
        }
        if (left != SIZE_MAX) sweep_look(s, left, y);
        for (size_t i = lo; i <= hi && i < s->n_line; i++) if (s->line[i] >= 0) sweep_look(s, i, y);
    }
    if (turns <= most) for (size_t i = 0; i < s->n_line; i++) if (s->line[i] >= 0) sweep_add(s, &s->e[s->line[i]], 1.0f);
    int32_t all = 0, was = 0;
    for (int x = x0; x < x1; x++) {
        all += r->tmp[x - x0];
        const int32_t v = sign * cover_of(all, false);
        row[x - x0] = v - was;
        was = v;
    }
    return true;
}

/* Those that touch pixel `from` or what is on its right, of the ones there were and by_lo[*taken, a) */
static size_t piled_near(piled_room *r, size_t n, size_t *taken, size_t a, int from) {
    size_t kept = 0;
    for (size_t i = 0; i < n; i++) if (r->near[i]->hi >= from) r->near[kept++] = r->near[i];
    for (; *taken < a; ++*taken) if (r->by_lo[*taken]->hi >= from) r->near[kept++] = r->by_lo[*taken];
    return kept;
}

/* Those of a row, `n` of them */
static void piled_row(piled_room *r, const rast_edge *edges, int first, size_t n, float ytop, int32_t sign, int32_t *row, int x0, int x1) {
    enum { SWEEP = 32 }; /* pieces from which it pays */
    if (n >= SWEEP) {
        size_t ne = 0;
        for (int i = first; i >= 0; i = r->all[i].next) ne += r->all[i].e1 - r->all[i].e0 + 1u;
        if (piled_sweep(r, edges, first, ne, ytop, sign, row, x0, x1)) return;
    }
    if (!piled_row_room(r, n)) return;
    size_t k = 0;
    for (int i = first; i >= 0; i = r->all[i].next) r->by_lo[k++] = &r->all[i];
    sort_pieces(r->by_lo, n, false);
    memcpy(r->by_hi, r->by_lo, n * sizeof(*r->by_hi));
    sort_pieces(r->by_hi, n, true);
    /* by place in by_hi, as they come to be on the left */
    enum { MANY = 8 }; /* pieces that are drawn together, more or less: the work goes with their square */
    size_t a = 0, b = 0, n_loose = 0, n_with = 0, n_near = 0, n_left = 0, a_from = 0, taken = 0;
    int base = 0, ups = 0, downs = 0, from = -1, to = -1, w0 = 0, at = x0;
    int32_t sum = 0;
    const float ybot = ytop + 1.0f;
    while (b < n) {
        int p = r->by_hi[b]->hi + 1;
        if (a < n) p = PGB_MIN(p, r->by_lo[a]->lo);
        if (p >= x1) break;
        for (; b < n && r->by_hi[b]->hi < p; b++) {
            const row_piece *const c = r->by_hi[b];
            r->up[b] = (int)b;
            r->open[b] = 0;
            r->left[n_left++] = (int)b;
            if (c->dir > 0) ups--; else downs--;
            if (c->top <= ytop) base += c->dir;
            else                n_loose = piled_end(r, n_loose, (int)b, c->top, c->dir);
            if (c->bottom < ybot) n_loose = piled_end(r, n_loose, (int)b, c->bottom, -c->dir);
        }
        for (; a < n && r->by_lo[a]->lo <= p; a++) if (r->by_lo[a]->dir > 0) ups++; else downs++;
        int least = base - downs, most = base + ups;
        for (size_t i = 0; i < n_loose; i++) if (r->loose[i].turn > 0) most++; else least--;
        if (most < 2 || least > 0) continue;
        int q = b < n ? r->by_hi[b]->hi + 1 : x1;
        if (a < n) q = PGB_MIN(q, r->by_lo[a]->lo);
        p = PGB_MAX(p, x0);
        q = PGB_MIN(q, x1);
        if (p >= q) continue;
        if (from >= 0 && p == to && a - a_from <= MANY) { to = q; continue; }
        if (from >= 0) {
            n_near = piled_near(r, n_near, &taken, a, from);
            piled_draw(r, edges, n_near, n_with, w0, ytop, sign, row, x0, x1, from, to, &at, &sum);
        }
        from = p;
        to = q;
        a_from = a;
        n_with = 0;
        w0 = base;
        size_t still = 0;
        for (size_t i = 0; i < n_left; i++) {
            int g = r->left[i];
            const row_piece *const c = r->by_hi[g];
            while (r->up[g] != g) g = r->up[g] = r->up[r->up[g]];
            if (r->open[g] == 0) continue; /* and no other will ever join these */
            r->left[still++] = r->left[i];
            if (c->top <= ytop) w0 -= c->dir;
            r->with[n_with++] = (int)(c - r->all);
        }
        n_left = still;
    }
    if (from >= 0) {
        n_near = piled_near(r, n_near, &taken, a, from);
        piled_draw(r, edges, n_near, n_with, w0, ytop, sign, row, x0, x1, from, to, &at, &sum);
    }
}

/* The rows of a band, which have the sum of the edges already */
static void piled_rows(const rast_edge *edges, size_t ne, int H, int32_t sign, const band_rows *rows) {
    enum { ROWS = 32, FEW = 192 };
    row_piece few[FEW];
    piled_room r;
    memset(&r, 0, sizeof(r));
    const int x0 = rows->x0, x1 = rows->x1;
    const float left = (float)(x0 - 1), right = (float)x1, fH = (float)H;
    row_piece *all = few;
    size_t n = 0, cap = FEW;
    for (int by = rows->y0; by < rows->y1; by += ROWS) {
        const int bh = PGB_MIN(rows->y1 - by, (int)ROWS);
        int first[ROWS], last[ROWS], ups[ROWS] = {0};
        uint32_t count[ROWS] = {0};
        memset(first, -1, sizeof(first));
        memset(last, -1, sizeof(last));
        n = 0;
        for (size_t i = 0; i < ne; i++) {
            const rast_edge *const e = &edges[i];
            if (e->y1 <= (float)by || e->y0 >= (float)(by + bh) || (e->x0 >= right && e->x1 >= right)) continue;
            const int y0 = PGB_MAX(e->y0 > 0.0f ? (int)e->y0 : 0, by), y1 = PGB_MIN(e->y1 < fH ? pgb_iceilf(e->y1) : H, by + bh);
            const rast_edge *const was = i > 0 ? e - 1 : e;
            const bool joined = i > 0 && was->dir == e->dir && (e->dir > 0 ? was->x1 == e->x0 && was->y1 == e->y0 : was->x0 == e->x1 && was->y0 == e->y1);
            const float slope = (e->x1 - e->x0) / (e->y1 - e->y0);
            if (n + (size_t)PGB_MAX(y1 - y0, 0) > cap) {
                const size_t more = (cap + (size_t)(y1 - y0)) * 2u;
                row_piece *const v = (row_piece *)(all == few ? malloc(more * sizeof(*v)) : realloc(all, more * sizeof(*v)));
                if (!v) { r.all = all == few ? NULL : all; piled_room_free(&r); return; }
                if (all == few) memcpy(v, few, n * sizeof(*v));
                all = v;
                cap = more;
            }
            for (int y = y0; y < y1; y++) {
                const float ytop = (float)y, ybot = ytop + 1.0f;
                const float xa = e->y0 >= ytop ? e->x0 : e->x0 + (ytop - e->y0) * slope, xb = e->y1 <= ybot ? e->x1 : e->x0 + (ybot - e->y0) * slope;
                const int lo = (int)PGB_MIN(PGB_MAX(PGB_MIN(xa, xb), left), right), hi = (int)PGB_MIN(PGB_MAX(PGB_MAX(xa, xb), left), right);
                const float top = PGB_MAX(e->y0, ytop), bottom = PGB_MIN(e->y1, ybot);
                const int k = y - by;
                row_piece *const l = last[k] >= 0 ? &all[last[k]] : NULL;
                if (joined && l && l->e1 + 1u == (uint32_t)i) {
                    l->lo = PGB_MIN(l->lo, lo);
                    l->hi = PGB_MAX(l->hi, hi);
                    l->top = PGB_MIN(l->top, top);
                    l->bottom = PGB_MAX(l->bottom, bottom);
                    l->e1 = (uint32_t)i;
                    continue;
                }
                const int dir = e->dir * sign;
                all[n] = (row_piece){ lo, hi, top, bottom, (uint32_t)i, (uint32_t)i, dir, -1 };
                if (l) l->next = (int)n; else first[k] = (int)n;
                last[k] = (int)n++;
                ups[k] += dir > 0;
                count[k]++;
            }
        }
        r.all = all;
        for (int k = 0; k < bh; k++) {
            if (ups[k] > 1) piled_row(&r, edges, first[k], count[k], (float)(by + k), sign, band_row(rows, by + k), x0, x1);
        }
    }
    r.all = all == few ? NULL : all;
    piled_room_free(&r);
}
