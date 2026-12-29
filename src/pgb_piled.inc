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

typedef struct piled_room {
    row_piece *all;     /* of all the rows */
    size_t n_all, cap_all;
    row_piece **by_lo, **by_hi;
    loose_end *loose;
    int *up, *open;     /* pieces on the left that end where another starts are one; and how many ends of each have no other */
    int *with;          /* those on the left that the pixels in doubt need */
    size_t cap_row;
    void *row_mem;
    row_scratch rs;
    void *rs_mem;
    int32_t *tmp;
    size_t cap_tmp;
} piled_room;

static void piled_room_free(piled_room *r) {
    free(r->all);
    free(r->row_mem);
    free(r->rs_mem);
    free(r->tmp);
}

static bool piled_row_room(piled_room *r, size_t n) {
    if (n <= r->cap_row) return true;
    const size_t cap = PGB_MAX(n, r->cap_row * 2u + 64u);
    free(r->row_mem);
    r->cap_row = 0;
    uint8_t *m = (uint8_t *)(r->row_mem = malloc(cap * (2u * sizeof(row_piece *) + 2u * sizeof(loose_end) + 3u * sizeof(int))));
    if (!m) return false;
    r->by_lo = (row_piece **)m; m += cap * sizeof(row_piece *);
    r->by_hi = (row_piece **)m; m += cap * sizeof(row_piece *);
    r->loose = (loose_end *)m; m += 2u * cap * sizeof(loose_end);
    r->up = (int *)m;
    r->open = r->up + cap;
    r->with = r->open + cap;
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

/* The pixels [p, q) of a row, from the pieces that touch them and `with`; w0: how many times what else is on the left goes around */
static void piled_draw(piled_room *r, const rast_edge *edges, size_t n, size_t n_with, int w0, float ytop, int32_t sign,
                       int32_t *row, int x0, int x1, int p, int q, int *at, int32_t *sum) {
    const float ybot = ytop + 1.0f;
    size_t ne = 0;
    for (size_t i = 0; i < n + n_with; i++) {
        const row_piece *const c = i < n ? r->by_lo[i] : &r->all[r->with[i - n]];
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
        const row_piece *const c = i < n ? r->by_lo[i] : &r->all[r->with[i - n]];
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

/* Those of a row, `n` of them */
static void piled_row(piled_room *r, const rast_edge *edges, int first, size_t n, float ytop, int32_t sign, int32_t *row, int x0, int x1) {
    if (!piled_row_room(r, n)) return;
    size_t k = 0;
    for (int i = first; i >= 0; i = r->all[i].next) r->by_lo[k++] = &r->all[i];
    sort_pieces(r->by_lo, n, false);
    memcpy(r->by_hi, r->by_lo, n * sizeof(*r->by_hi));
    sort_pieces(r->by_hi, n, true);
    /* by place in by_hi, as they come to be on the left */
    size_t a = 0, b = 0, n_loose = 0, n_with = 0;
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
        if (from >= 0 && p == to) { to = q; continue; }
        if (from >= 0) piled_draw(r, edges, n, n_with, w0, ytop, sign, row, x0, x1, from, to, &at, &sum);
        from = p;
        to = q;
        n_with = 0;
        w0 = base;
        for (size_t i = 0; i < b && n_loose > 0; i++) {
            int g = (int)i;
            while (r->up[g] != g) g = r->up[g];
            if (r->open[g] == 0) continue;
            const row_piece *const c = r->by_hi[i];
            if (c->top <= ytop) w0 -= c->dir;
            r->with[n_with++] = (int)(c - r->all);
        }
    }
    if (from >= 0) piled_draw(r, edges, n, n_with, w0, ytop, sign, row, x0, x1, from, to, &at, &sum);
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
