/* Included by pgb_render.c. Axial and radial shadings, a run of pixels at a time: first how far along the shading each one is,
 * then its colour, and then what is seen of it. Plain loops over arrays, for the compiler to do several at once. */

enum { SHADE_RUN = 256, SHADE_POWERS = 2048, SHADE_FEW = 8192 };

/* What gives the colours: a table of them, or an exponential function that writes straight into gray or RGB */
typedef struct shade_ink {
    const shading_lut *lut;
    pdf_func_t2 f2;
    double dom0, dom1;
    float *powers;         /* t^N at i / SHADE_POWERS, or none */
    float ca;
    pgb_blend_mode bm;
} shade_ink;

/* A curve that is not one of the usual ones is read between points of it; if it starts upright, it is not */
static float *shade_powers(const shading_lut *lut, double N, const px_box *box) {
    if (lut || !(N > 1.0 && N < 64.0) || N == 1.5 || N == 2.0) return NULL;
    if ((int64_t)(box->x1 - box->x0) * (int64_t)(box->y1 - box->y0) < SHADE_FEW) return NULL;
    float *const p = (float *)malloc((SHADE_POWERS + 2u) * sizeof(*p));
    for (int i = 0; p && i <= SHADE_POWERS + 1; i++) p[i] = (float)pow((double)PGB_MIN(i, SHADE_POWERS) / SHADE_POWERS, N);
    return p;
}

/* u: from 0 to 1, or less than 0 where there is nothing of the shading */
static void shade_run(const shade_ink *k, const float *u, int n, const uint8_t *clip, const uint8_t *mask, uint8_t *dst) {
    float r[SHADE_RUN + 3], g[SHADE_RUN + 3], b[SHADE_RUN + 3], a[SHADE_RUN + 3];
    uint8_t px[(SHADE_RUN + 3) * 4];
    if (k->lut) {
        const float most = (float)k->lut->n;
        for (int i = 0; i < n; i++) {
            const float *const c = k->lut->c[(int)(PGB_MAX(u[i], 0.0f) * most + 0.5f)];
            r[i] = c[0]; g[i] = c[1]; b[i] = c[2];
        }
    } else {
        float s[SHADE_RUN];
        const float d0 = (float)k->dom0, dd = (float)(k->dom1 - k->dom0), lo = (float)k->f2.d0, hi = (float)k->f2.d1;
        for (int i = 0; i < n; i++) {
            const float t = d0 + PGB_MAX(u[i], 0.0f) * dd;
            s[i] = PGB_MIN(PGB_MAX(t, lo), hi);
        }
        if (k->f2.N == 1.5) for (int i = 0; i < n; i++) s[i] *= sqrtf(PGB_MAX(s[i], 0.0f));
        else if (k->f2.N == 2.0) for (int i = 0; i < n; i++) s[i] *= s[i];
        else if (k->powers && lo >= 0.0f && hi <= 1.0f) {
            for (int i = 0; i < n; i++) {
                const float at = s[i] * SHADE_POWERS;
                const int j = (int)at;
                s[i] = k->powers[j] + (at - (float)j) * (k->powers[j + 1] - k->powers[j]);
            }
        }
        else if (k->f2.N != 1.0) for (int i = 0; i < n; i++) s[i] = (float)pow(s[i], k->f2.N);
        const float r0 = (float)k->f2.c0[0], r1 = (float)(k->f2.c1[0] - k->f2.c0[0]);
        for (int i = 0; i < n; i++) r[i] = r0 + s[i] * r1;
        if (k->f2.n_out >= 3) {
            const float g0 = (float)k->f2.c0[1], g1 = (float)(k->f2.c1[1] - k->f2.c0[1]);
            const float b0 = (float)k->f2.c0[2], b1 = (float)(k->f2.c1[2] - k->f2.c0[2]);
            for (int i = 0; i < n; i++) { g[i] = g0 + s[i] * g1; b[i] = b0 + s[i] * b1; }
        } else {
            memcpy(g, r, (size_t)n * sizeof(*g));
            memcpy(b, r, (size_t)n * sizeof(*b));
        }
    }
    const float ca = k->ca;
    for (int i = 0; i < n; i++) a[i] = u[i] < 0.0f ? 0.0f : ca;
    if (clip) for (int i = 0; i < n; i++) a[i] *= (float)clip[i] * (1.0f / 255.0f);
    if (mask) for (int i = 0; i < n; i++) a[i] *= (float)mask[i] * (1.0f / 255.0f);
    for (int i = n; i & 3; i++) { r[i] = g[i] = b[i] = 0.0f; a[i] = 1.0f; }
    pgb_f4 least = f4_all(1.0f);
    for (int i = 0; i < n; i += 4) least = f4_min(least, f4_load(a + i));
    const bool all = k->bm == PGB_BM_NORMAL && i4_bits(f4_lt(least, f4_all(0.999f))) == 0;
    const pgb_f4 none = f4_all(0.0f), one = f4_all(1.0f), full = f4_all(255.0f), half = f4_all(0.5f);
    for (int i = 0; i < n; i += 4) {
        pgb_f4 v[4] = { f4_load(r + i), f4_load(g + i), f4_load(b + i), f4_load(a + i) };
        for (int j = 0; j < 3; j++) v[j] = f4_mul(v[j], v[3]);
        for (int j = 0; j < 4; j++) v[j] = f4_add(f4_mul(f4_min(f4_max(v[j], none), one), full), half);
        f4_turn(&v[0], &v[1], &v[2], &v[3]);
        for (int j = 0; j < 4; j++) i4_to_bytes(px + (i + j) * 4, f4_trunc(v[j]));
    }
    if (all) memcpy(dst, px, (size_t)n * 4u);
    else pgb_blend_row(dst, px, n, k->bm);
}

typedef struct shade_ctx {
    pgb_surface *surf;
    const uint8_t *smask;
    px_box box;
    pgb_mat m;             /* from pixels to the space of the shading */
    bool radial, ext0, ext1;
    double x0, y0, dx, dy; /* where it starts, and from there to the end */
    double inv_len2;       /* axial */
    double r0, dr, A;      /* radial */
    shade_ink ink;
} shade_ctx;

/* For n points from (ox, oy) on, (ax, ay) apart, the circle that passes over each one: of the two that do, the one farther along, if it
 * is there and has a radius. All that does not change is taken out of the loops, so that several points go at once */
static void shade_circles(const shade_ctx *c, double ox, double oy, double ax, double ay, bool same, int n, float *restrict u) {
    const double before = c->ext0 ? 0.0 : -1.0, after = c->ext1 ? 1.0 : -1.0, r0 = c->r0, dr = c->dr, dx = c->dx, dy = c->dy;
    if (same) {
        const double inv_dr = 1.0 / dr;
        for (int i = 0; i < n; i++) {
            const double x = ox + i * ax, y = oy + i * ay;
            const double t = (sqrt(x * x + y * y) - r0) * inv_dr, in = t > 1.0 ? after : t;
            u[i] = (float)(t < 0.0 ? before : in);
        }
        return;
    }
    const double inv_2a = fabs(c->A) > 1e-12 ? 0.5 / c->A : 0.0, by_4a = 4.0 * c->A, rr = r0 * r0, r_dr = r0 * dr;
    double p[SHADE_RUN], q[SHADE_RUN], disc[SHADE_RUN];
    for (int i = 0; i < n; i++) {
        const double x = ox + i * ax, y = oy + i * ay;
        const double B = 2.0 * (x * dx + y * dy + r_dr), C = x * x + y * y - rr;
        disc[i] = B * B - by_4a * C;
        p[i] = B;
        q[i] = C;
    }
    if (inv_2a != 0.0) {
        for (int i = 0; i < n; i++) {
            const double B = p[i], d = disc[i] > 0.0 ? disc[i] : 0.0, sd = sqrt(d);
            p[i] = (B + sd) * inv_2a;
            q[i] = (B - sd) * inv_2a;
        }
    } else {
        for (int i = 0; i < n; i++) p[i] = q[i] = q[i] / (p[i] + 1e-12);
    }
    for (int i = 0; i < n; i++) {
        const double hi = p[i] > q[i] ? p[i] : q[i], lo = p[i] > q[i] ? q[i] : p[i];
        const double hi_a = hi > 1.0 ? after : hi, hi_b = hi < 0.0 ? before : hi_a, lo_a = lo > 1.0 ? after : lo, lo_b = lo < 0.0 ? before : lo_a;
        const double hi_ok = r0 + hi * dr >= 0.0 ? hi_b : -1.0, lo_ok = r0 + lo * dr >= 0.0 ? lo_b : -1.0;
        const double at = hi_ok >= 0.0 ? hi_ok : lo_ok;
        u[i] = (float)(disc[i] >= 0.0 ? at : -1.0);
    }
}

static void shade_band_task(int band, int wid, void *v) {
    (void)wid;
    const shade_ctx *const c = (const shade_ctx *)v;
    const int W = c->surf->w, y0 = c->box.y0 + band * 16, y1 = PGB_MIN(y0 + 16, c->box.y1);
    const pgb_mat m = c->m;
    const bool same = c->radial && fabs(c->dx) < 1e-9 && fabs(c->dy) < 1e-9 && fabs(c->dr) > 1e-9;
    const float under = c->ext0 ? 0.0f : -1.0f, over = c->ext1 ? 1.0f : -1.0f;
    for (int y = y0; y < y1; y++) {
        int cx0 = 0, cx1 = W;
        const uint8_t *const clip = pgb_surf_clip_row(c->surf, y, &cx0, &cx1);
        if (c->surf->clip && !clip) continue;
        int from = c->box.x0, to = c->box.x1;
        if (clip) {
            from = PGB_MAX(from, cx0);
            to = PGB_MIN(to, cx1);
            while (from < to && !clip[from - cx0]) from++;
            while (from < to && !clip[to - 1 - cx0]) to--;
        }
        uint8_t *const row = c->surf->rgba + (size_t)y * (size_t)W * 4u;
        const uint8_t *const mask = c->smask ? c->smask + (size_t)y * (size_t)W : NULL;
        const double ox = m.a * 0.5 + m.c * (y + 0.5) + m.e - c->x0, oy = m.b * 0.5 + m.d * (y + 0.5) + m.f - c->y0;
        const double at = (ox * c->dx + oy * c->dy) * c->inv_len2, step = (m.a * c->dx + m.b * c->dy) * c->inv_len2;
        for (int x = from, n; x < to; x += n) {
            float u[SHADE_RUN];
            n = PGB_MIN(to - x, SHADE_RUN);
            if (!c->radial) {
                for (int i = 0; i < n; i++) {
                    const float t = (float)(at + (double)(x + i) * step);
                    u[i] = t < 0.0f ? under : t > 1.0f ? over : t;
                }
            }
            else shade_circles(c, ox + x * m.a, oy + x * m.b, m.a, m.b, same, n, u);
            shade_run(&c->ink, u, n, clip ? clip + (x - cx0) : NULL, mask ? mask + x : NULL, row + (size_t)x * 4u);
        }
    }
}

static void shade_box(shade_ctx *c, int nthreads) {
    const px_box *const b = &c->box;
    c->ink.powers = shade_powers(c->ink.lut, c->ink.f2.N, b);
    pgb_parallel_for_work((b->y1 - b->y0 + 15) / 16, nthreads, (uint64_t)(b->x1 - b->x0) * (uint64_t)(b->y1 - b->y0) * (c->radial ? 6u : 4u), shade_band_task, c);
    free(c->ink.powers);
}
