#include "pgb_internal.h"
#include "pgb_v4.h"

/* ============================================================================
 * Recursive Type 1 Tiling Pattern DAG Evaluator (ISO 32000-1 §8.7.3)
 *   - Supports Colored (PaintType 1) and Uncolored (PaintType 2) patterns
 *   - Exact premultiplied RGBA evaluation: unpainted cell regions are
 *     transparent (alpha = 0) per ISO §8.7.3.1, preserving underlying backdrop
 *   - Fast axis-aligned rect commands AND exact general polygon/curve geometry
 *     (rotated/skewed cm, triangles, cubics, arbitrary subpaths)
 *   - Bottom-up exact area-weighted average premultiplied RGBA for deep DAGs
 *     (42+ levels, 10^84 cells) + double-precision scale-skipping (10^20x zoom)
 *   - Parallel quadtree + 4x4 quadrature + finite lattice quotient fast-path
 * ============================================================================ */

typedef enum pat_cmd_kind {
    PAT_CMD_FILL_RECT = 0,
    PAT_CMD_STROKE_RECT,
    PAT_CMD_FILL_SUBPAT_RECT,
    PAT_CMD_FILL_POLY,
    PAT_CMD_STROKE_POLY,
    PAT_CMD_FILL_SUBPAT_POLY
} pat_cmd_kind;

typedef struct pat_poly {
    double *x;
    double *y;
    int n;
    bool closed;
    bool eo;
    /* Sides by height: those that reach the slice b of [y0, y0 + n_bins / per_y) are at[off[b] .. off[b + 1]) */
    int n_bins;
    int *off, *at;
    double y0, per_y;
} pat_poly;

/* Compact 48-byte command (fits cleanly in one 64B cache line for deep DAGs like babel!) */
typedef struct pat_cmd {
    double x0, y0, x1, y1; /* in pattern cell space (tight AABB for poly cmds) */
    double lw;             /* for STROKE_RECT / STROKE_POLY */
    float r, g, b;         /* for solid fill/stroke */
    int sub_pat_idx;       /* sub_pat index for SUBPAT_RECT/POLY, or poly index for FILL/STROKE_POLY */
    int poly_idx;          /* index into pat_node.polys[] for POLY cmds (-1 for RECT) */
    uint8_t kind;          /* pat_cmd_kind */
} pat_cmd;

typedef struct pat_node {
    int obj_num;
    int paint_type;     /* 1 = colored, 2 = uncolored */
    double bbox[4];
    double xstep, ystep;
    double inv_xstep, inv_ystep;
    double cutoff_px;   /* pixel size, in pattern units, from which a cell is just its average colour: two cells per pixel */
    pgb_mat matrix;     /* pattern space -> parent space */
    pgb_mat inv_matrix; /* parent space -> pattern space */
    double inv_scale;   /* precomputed pgb_mat_scale(inv_matrix) */
    pat_cmd *cmds;
    int n_cmds, cmds_cap;
    pat_poly *polys;
    int n_polys, polys_cap;
    float avg_rgba[4];  /* bottom-up area-weighted average premultiplied RGBA */
    bool avg_computed;
    bool is_opaque;     /* true iff cell has full alpha=1 everywhere */
    bool has_poly;      /* true if any cmd is a non-rect polygon */
    bool full_bbox;     /* true iff xstep == bbox_w && ystep == bbox_h */
    bool valid;
    /* The cell already averaged at the spacing of the samples of a pixel, for pixels of about `soft_px`: soft_w x soft_h
     * premultiplied RGBA. A few samples of the raw cell leave noise; of this, none */
    float *soft;
    int soft_w, soft_h;
    double soft_px;
    /* And averaged over a square of the page with sides of 1, 1/2, 1/4 and 1/8 of a pixel, one after the other, each of
     * soft_w x soft_h; for each way that pixels come to the cell, wherever they fall */
    struct pat_wide { pgb_mat m; float *tex; } wide[8];
    int n_wide;
} pat_node;

typedef struct pat_dag {
    pgb_doc *doc;
    float uncol_r, uncol_g, uncol_b;
    pat_node *pats;
    int n_pats, pats_cap;
    bool unsupported;       /* some cell needs the full interpreter */
    bool has_wide;          /* some cell has `wide` */
    bool only_rects;        /* and no pattern that lets see others is over anything */
    bool fast_opaque_rects; /* true iff entire DAG is opaque, rect-only, full-bbox */
} pat_dag;

static void pat_dag_free(pat_dag *dag) {
    for (int i = 0; i < dag->n_pats; i++) {
        pat_node *pn = &dag->pats[i];
        for (int j = 0; j < pn->n_polys; j++) {
            free(pn->polys[j].x);
            free(pn->polys[j].y);
            free(pn->polys[j].off);
        }
        free(pn->polys);
        free(pn->cmds);
        free(pn->soft);
        for (int k = 0; k < pn->n_wide; k++) free(pn->wide[k].tex);
    }
    free(dag->pats);
    dag->pats = NULL;
    dag->n_pats = dag->pats_cap = 0;
}

static int pat_dag_find(const pat_dag *dag, int obj_num) {
    for (int i = 0; i < dag->n_pats; i++) {
        if (dag->pats[i].obj_num == obj_num) return i;
    }
    return -1;
}

/* So that a point is only tried against the sides at its height. Without memory for it, against all */
static void pat_poly_index(pat_poly *pl) {
    double lo = 1e300, hi = -1e300;
    for (int i = 0; i < pl->n; i++) {
        lo = fmin(lo, pl->y[i]);
        hi = fmax(hi, pl->y[i]);
    }
    if (pl->n < 12 || !(hi > lo) || !isfinite(hi - lo)) return;
    const int nb = pl->n;
    const double per_y = nb / (hi - lo);
    int *off = NULL;
    size_t total = 0;
    for (int pass = 0; pass < 2; pass++) {
        for (int i = 0, j = pl->n - 1; i < pl->n; j = i++) {
            int b0 = (int)((fmin(pl->y[i], pl->y[j]) - lo) * per_y) - 1, b1 = (int)((fmax(pl->y[i], pl->y[j]) - lo) * per_y) + 1;
            if (b0 < 0) b0 = 0;
            if (b1 >= nb) b1 = nb - 1;
            if (pass == 0) total += (size_t)(b1 - b0 + 1);
            else for (int b = b0; b <= b1; b++) off[nb + 1 + off[b + 1]++] = i;
        }
        if (pass == 1) break;
        /* off[b + 1] goes from where slice b starts to where it ends */
        if (total > 64u * (size_t)nb || !(off = (int *)calloc((size_t)nb + 1u + total, sizeof(int)))) return;
        for (int i = 0, j = pl->n - 1; i < pl->n; j = i++) {
            int b0 = (int)((fmin(pl->y[i], pl->y[j]) - lo) * per_y) - 1, b1 = (int)((fmax(pl->y[i], pl->y[j]) - lo) * per_y) + 1;
            for (int b = b0 < 0 ? 0 : b0; b <= b1 && b + 2 <= nb; b++) off[b + 2]++;
        }
        for (int b = 2; b <= nb; b++) off[b] += off[b - 1];
    }
    pl->n_bins = nb;
    pl->off = off;
    pl->at = off + nb + 1;
    pl->y0 = lo;
    pl->per_y = per_y;
}

static int pat_add_poly(pat_node *pn, double *px, double *py, int n, bool closed, bool eo) {
    if (pn->n_polys >= pn->polys_cap) {
        int ncap = pn->polys_cap ? pn->polys_cap * 2 : 8;
        pat_poly *np = (pat_poly *)realloc(pn->polys, (size_t)ncap * sizeof(pat_poly));
        if (!np) { free(px); free(py); return -1; }
        pn->polys = np;
        pn->polys_cap = ncap;
    }
    int idx = pn->n_polys++;
    pn->polys[idx] = (pat_poly){ px, py, n, closed, eo, 0, NULL, NULL, 0.0, 0.0 };
    pat_poly_index(&pn->polys[idx]);
    return idx;
}

static void pat_add_cmd(pat_node *pn, pat_cmd cmd) {
    /* What is painted again over the same place with the same pattern is not seen: where the pattern has marks the new ones
     * hide it, and where it has none there is nothing */
    for (int i = pn->n_cmds - 1; cmd.kind == PAT_CMD_FILL_SUBPAT_RECT && i >= 0 && i >= pn->n_cmds - 8; i--) {
        const pat_cmd *const was = &pn->cmds[i];
        if (was->kind != cmd.kind || was->sub_pat_idx != cmd.sub_pat_idx || was->x0 != cmd.x0 || was->y0 != cmd.y0 ||
            was->x1 != cmd.x1 || was->y1 != cmd.y1) continue;
        memmove(&pn->cmds[i], &pn->cmds[i + 1], (size_t)(pn->n_cmds - 1 - i) * sizeof(pat_cmd));
        pn->n_cmds--;
        break;
    }
    if (pn->n_cmds >= pn->cmds_cap) {
        int ncap = pn->cmds_cap ? pn->cmds_cap * 2 : 16;
        pat_cmd *nc = (pat_cmd *)realloc(pn->cmds, (size_t)ncap * sizeof(pat_cmd));
        if (!nc) return;
        pn->cmds = nc;
        pn->cmds_cap = ncap;
    }
    if (cmd.kind == PAT_CMD_FILL_POLY || cmd.kind == PAT_CMD_STROKE_POLY ||
        cmd.kind == PAT_CMD_FILL_SUBPAT_POLY) {
        pn->has_poly = true;
    }
    pn->cmds[pn->n_cmds++] = cmd;
}

/* Helper: detect whether a sequence of vertices represents an axis-aligned rectangle. */
static bool pat_is_axis_rect(const double *xs, const double *ys, int n,
                             double *ox0, double *oy0, double *ox1, double *oy1) {
    int m = n;
    if (m == 5 && fabs(xs[4] - xs[0]) < 1e-6 && fabs(ys[4] - ys[0]) < 1e-6) m = 4;
    if (m != 4) return false;
    bool c1 = (fabs(xs[0] - xs[1]) < 1e-6 && fabs(ys[1] - ys[2]) < 1e-6 &&
               fabs(xs[2] - xs[3]) < 1e-6 && fabs(ys[3] - ys[0]) < 1e-6);
    bool c2 = (fabs(ys[0] - ys[1]) < 1e-6 && fabs(xs[1] - xs[2]) < 1e-6 &&
               fabs(ys[2] - ys[3]) < 1e-6 && fabs(xs[3] - xs[0]) < 1e-6);
    if (!c1 && !c2) return false;
    double x0 = xs[0], x1 = xs[0], y0 = ys[0], y1 = ys[0];
    for (int i = 1; i < 4; i++) {
        if (xs[i] < x0) x0 = xs[i];
        if (xs[i] > x1) x1 = xs[i];
        if (ys[i] < y0) y0 = ys[i];
        if (ys[i] > y1) y1 = ys[i];
    }
    *ox0 = x0; *oy0 = y0; *ox1 = x1; *oy1 = y1;
    return true;
}

/* Temporary subpath accumulator during pattern stream parsing */
typedef struct pat_sub_tmp {
    double *xs;
    double *ys;
    int n, cap;
    bool closed;
    bool is_rect;
    bool cut;           /* some of its points did not fit */
    double rx0, ry0, rx1, ry1;
} pat_sub_tmp;

/* Whether two parts of a path share some place: what is inside then depends on both */
static bool pat_subs_touch(const pat_sub_tmp *subs, int n) {
    double box[64][4];
    for (int i = 0; i < n; i++) {
        const pat_sub_tmp *s = &subs[i];
        double *b = box[i];
        b[0] = b[1] = 1e300;
        b[2] = b[3] = -1e300;
        if (s->is_rect) { b[0] = s->rx0; b[1] = s->ry0; b[2] = s->rx1; b[3] = s->ry1; }
        for (int k = 0; k < s->n; k++) {
            b[0] = fmin(b[0], s->xs[k]); b[2] = fmax(b[2], s->xs[k]);
            b[1] = fmin(b[1], s->ys[k]); b[3] = fmax(b[3], s->ys[k]);
        }
        for (int j = 0; j < i; j++) {
            if (box[j][0] < b[2] && b[0] < box[j][2] && box[j][1] < b[3] && b[1] < box[j][3]) return true;
        }
    }
    return false;
}

/* Whether what the cell paints reaches past one step: it then shows in the next copies too */
static bool pat_goes_past_step(const pat_node *pn) {
    const double ex = 1e-6 * pn->xstep, ey = 1e-6 * pn->ystep;
    if (pn->bbox[2] - pn->bbox[0] <= pn->xstep + ex && pn->bbox[3] - pn->bbox[1] <= pn->ystep + ey) return false;
    for (int i = 0; i < pn->n_cmds; i++) {
        const pat_cmd *c = &pn->cmds[i];
        const double hw = c->kind == PAT_CMD_STROKE_RECT || c->kind == PAT_CMD_STROKE_POLY ? 0.5 * c->lw : 0.0;
        if (fmin(c->x1 + hw, pn->bbox[2]) > pn->bbox[0] + pn->xstep + ex ||
            fmin(c->y1 + hw, pn->bbox[3]) > pn->bbox[1] + pn->ystep + ey) return true;
    }
    return false;
}

static void pat_sub_push(pat_sub_tmp *s, double x, double y) {
    if (s->n >= 4096) { s->cut = true; return; }
    if (s->n >= s->cap) {
        int ncap = s->cap ? s->cap * 2 : 16;
        double *nx = (double *)realloc(s->xs, (size_t)ncap * sizeof(double));
        double *ny = (double *)realloc(s->ys, (size_t)ncap * sizeof(double));
        if (!nx || !ny) {
            if (nx) s->xs = nx;
            if (ny) s->ys = ny;
            return;
        }
        s->xs = nx; s->ys = ny; s->cap = ncap;
    }
    s->xs[s->n] = x;
    s->ys[s->n] = y;
    s->n++;
}

static void pat_sub_free(pat_sub_tmp *s) {
    free(s->xs);
    free(s->ys);
    memset(s, 0, sizeof(*s));
}

static void pat_emit_sub_cmd(pat_node *pn, const pat_sub_tmp *s,
                             bool is_stroke, bool eo,
                             bool fill_is_pat, int fill_pat_idx,
                             float r, float g, float b, double lw) {
    if (s->is_rect) {
        pat_cmd cmd;
        memset(&cmd, 0, sizeof(cmd));
        cmd.poly_idx = -1;
        cmd.x0 = s->rx0; cmd.y0 = s->ry0;
        cmd.x1 = s->rx1; cmd.y1 = s->ry1;
        if (is_stroke) {
            cmd.kind = PAT_CMD_STROKE_RECT;
            cmd.lw = lw;
            cmd.r = r; cmd.g = g; cmd.b = b;
        } else if (fill_is_pat && fill_pat_idx >= 0) {
            cmd.kind = PAT_CMD_FILL_SUBPAT_RECT;
            cmd.sub_pat_idx = fill_pat_idx;
        } else {
            cmd.kind = PAT_CMD_FILL_RECT;
            cmd.r = r; cmd.g = g; cmd.b = b;
        }
        pat_add_cmd(pn, cmd);
        return;
    }
    if (s->n < (is_stroke ? 2 : 3)) return;
    double rx0, ry0, rx1, ry1;
    if ((!is_stroke || s->closed) && pat_is_axis_rect(s->xs, s->ys, s->n, &rx0, &ry0, &rx1, &ry1)) {
        pat_cmd cmd;
        memset(&cmd, 0, sizeof(cmd));
        cmd.poly_idx = -1;
        cmd.x0 = rx0; cmd.y0 = ry0; cmd.x1 = rx1; cmd.y1 = ry1;
        if (is_stroke) {
            cmd.kind = PAT_CMD_STROKE_RECT;
            cmd.lw = lw;
            cmd.r = r; cmd.g = g; cmd.b = b;
        } else if (fill_is_pat && fill_pat_idx >= 0) {
            cmd.kind = PAT_CMD_FILL_SUBPAT_RECT;
            cmd.sub_pat_idx = fill_pat_idx;
        } else {
            cmd.kind = PAT_CMD_FILL_RECT;
            cmd.r = r; cmd.g = g; cmd.b = b;
        }
        pat_add_cmd(pn, cmd);
        return;
    }

    double *px = (double *)malloc((size_t)s->n * sizeof(double));
    double *py = (double *)malloc((size_t)s->n * sizeof(double));
    if (!px || !py) { free(px); free(py); return; }
    memcpy(px, s->xs, (size_t)s->n * sizeof(double));
    memcpy(py, s->ys, (size_t)s->n * sizeof(double));
    int pidx = pat_add_poly(pn, px, py, s->n, s->closed, eo);
    if (pidx < 0) return;

    pat_cmd cmd;
    memset(&cmd, 0, sizeof(cmd));
    cmd.poly_idx = pidx;

    double minx = s->xs[0], maxx = s->xs[0], miny = s->ys[0], maxy = s->ys[0];
    for (int i = 1; i < s->n; i++) {
        if (s->xs[i] < minx) minx = s->xs[i];
        if (s->xs[i] > maxx) maxx = s->xs[i];
        if (s->ys[i] < miny) miny = s->ys[i];
        if (s->ys[i] > maxy) maxy = s->ys[i];
    }
    cmd.x0 = minx; cmd.y0 = miny; cmd.x1 = maxx; cmd.y1 = maxy;
    if (is_stroke) {
        cmd.kind = PAT_CMD_STROKE_POLY;
        cmd.lw = lw;
        cmd.r = r; cmd.g = g; cmd.b = b;
    } else if (fill_is_pat && fill_pat_idx >= 0) {
        cmd.kind = PAT_CMD_FILL_SUBPAT_POLY;
        cmd.sub_pat_idx = fill_pat_idx;
    } else {
        cmd.kind = PAT_CMD_FILL_POLY;
        cmd.r = r; cmd.g = g; cmd.b = b;
    }
    pat_add_cmd(pn, cmd);
}

/* Parse a tiling pattern content stream into rect and general polygon fill/stroke/subpattern ops. */
static int pat_dag_load(pat_dag *dag, int obj_num, const pgb_obj *preloaded) {
    if (dag->unsupported) return -1;
    if (obj_num > 0) {
        int existing = pat_dag_find(dag, obj_num);
        if (existing >= 0) return existing;
    }

    pgb_obj *owned_obj = NULL;
    const pgb_obj *pobj = preloaded;
    if (!pobj) {
        owned_obj = pgb_load_obj(dag->doc, obj_num);
        pobj = owned_obj;
    }
    if (!pobj || pobj->type != PGB_OBJ_STREAM) {
        pgb_obj_free(owned_obj);
        return -1;
    }

    if (dag->n_pats >= dag->pats_cap) {
        int ncap = dag->pats_cap ? dag->pats_cap * 2 : 64;
        pat_node *np = (pat_node *)realloc(dag->pats, (size_t)ncap * sizeof(pat_node));
        if (!np) {
            pgb_obj_free(owned_obj);
            return -1;
        }
        dag->pats = np;
        dag->pats_cap = ncap;
    }
    int64_t kind = 1;
    if (pgb_obj_as_int(pgb_dict_val(dag->doc, pobj, "PatternType"), &kind) && kind != 1) dag->unsupported = true;
    int my_idx = dag->n_pats++;
    memset(&dag->pats[my_idx], 0, sizeof(pat_node));
    dag->pats[my_idx].obj_num = obj_num;

    int64_t ptype = 1;
    pgb_obj_as_int(pgb_dict_val(dag->doc, pobj, "PaintType"), &ptype);
    dag->pats[my_idx].paint_type = (ptype == 2) ? 2 : 1;

    double bbox[4] = { 0, 0, 100, 100 };
    pgb_dict_nums(dag->doc, pobj, "BBox", bbox, 4);
    if (bbox[0] > bbox[2]) { double t = bbox[0]; bbox[0] = bbox[2]; bbox[2] = t; }
    if (bbox[1] > bbox[3]) { double t = bbox[1]; bbox[1] = bbox[3]; bbox[3] = t; }

    double xstep = bbox[2] - bbox[0], ystep = bbox[3] - bbox[1];
    pgb_obj_as_num(pgb_dict_val(dag->doc, pobj, "XStep"), &xstep);
    pgb_obj_as_num(pgb_dict_val(dag->doc, pobj, "YStep"), &ystep);
    xstep = fabs(xstep); ystep = fabs(ystep);

    pgb_mat mat = pgb_mat_ident();
    pgb_dict_mat(dag->doc, pobj, "Matrix", &mat);

    memcpy(dag->pats[my_idx].bbox, bbox, sizeof(bbox));
    dag->pats[my_idx].xstep = xstep;
    dag->pats[my_idx].ystep = ystep;
    dag->pats[my_idx].inv_xstep = xstep > 0.0 ? 1.0 / xstep : 0.0;
    dag->pats[my_idx].inv_ystep = ystep > 0.0 ? 1.0 / ystep : 0.0;
    dag->pats[my_idx].cutoff_px = 2.0 * fmin(xstep, ystep);
    dag->pats[my_idx].full_bbox = (fabs(xstep - (bbox[2] - bbox[0])) < 1e-6 &&
                                   fabs(ystep - (bbox[3] - bbox[1])) < 1e-6);
    dag->pats[my_idx].matrix = mat;
    pgb_mat_invert(mat, &dag->pats[my_idx].inv_matrix);
    dag->pats[my_idx].inv_scale = pgb_mat_scale(dag->pats[my_idx].inv_matrix);

    /* Resolve /Resources -> /Pattern sub-dictionary */
    pgb_obj *res = pgb_dict_get(pobj, "Resources");
    bool res_owned = false;
    res = pgb_resolve(dag->doc, res, &res_owned);
    pgb_obj *pat_dict = res ? pgb_dict_get(res, "Pattern") : NULL;
    bool pd_owned = false;
    pat_dict = pgb_resolve(dag->doc, pat_dict, &pd_owned);

    for (int n = 1; n <= 4 && res; n += n == 1 ? 2 : 1) { /* default colour spaces are not followed here */
        pgb_cs *def = pgb_cs_default_of(dag->doc, res, n);
        if (def) dag->unsupported = true;
        pgb_cs_free(dag->doc, def);
    }

    uint8_t *stream = NULL;
    size_t slen = 0;
    if (pgb_decode_stream(dag->doc, pobj, 1, &stream, &slen) != 0) {
        if (pd_owned) pgb_obj_free(pat_dict);
        if (res_owned) pgb_obj_free(res);
        pgb_obj_free(owned_obj);
        return my_idx;
    }

    /* Mini graphics state for parsing cell content */
    typedef struct gs {
        pgb_mat ctm;
        float fr, fg, fb;
        float sr, sg, sb;
        double lw;
        bool fill_is_pat;
        int fill_pat_idx;
    } gs;
    gs st_stk[16];
    int sp = 0;
    bool uncolored = (dag->pats[my_idx].paint_type == 2);
    float init_r = uncolored ? dag->uncol_r : 0.0f;
    float init_g = uncolored ? dag->uncol_g : 0.0f;
    float init_b = uncolored ? dag->uncol_b : 0.0f;
    st_stk[0] = (gs){ pgb_mat_ident(), init_r, init_g, init_b, init_r, init_g, init_b, 1.0, false, -1 };

    pat_sub_tmp subs[64];
    int n_subs = 0;
    pat_sub_tmp cur_sub;
    memset(&cur_sub, 0, sizeof(cur_sub));
    double cur_ux = 0.0, cur_uy = 0.0;
    bool has_cur = false;

    double num_stk[16];
    int n_nums = 0;
    char last_name[64] = {0};

    const uint8_t *p = stream, *end = stream + slen;
    while (p < end) {
        while (p < end && (*p <= ' ' || *p == '%')) {
            if (*p == '%') { while (p < end && *p != '\n' && *p != '\r') p++; }
            else p++;
        }
        if (p >= end) break;

        if (*p == '/') {
            p++;
            size_t k = 0;
            while (p < end && *p > ' ' && *p != '/' && *p != '[' && *p != ']' && *p != '<' && *p != '>') {
                if (k + 1 < sizeof(last_name)) last_name[k++] = (char)*p;
                p++;
            }
            last_name[k] = '\0';
            continue;
        }
        if ((*p >= '0' && *p <= '9') || *p == '-' || *p == '+' || *p == '.') {
            double v = 0;
            const uint8_t *np = pgb_fast_parse_double(p, end, &v);
            if (np == p) { p++; continue; } /* a sign or a point alone */
            p = pgb_number_rest(np, end);
            if (n_nums < 16) num_stk[n_nums++] = v;
            continue;
        }
        if (*p == '[' || *p == ']' || *p == '(' || *p == '<' || *p == '>') {
            p++; continue;
        }

        const uint8_t *os = p;
        while (p < end && *p > ' ' && *p != '/' && *p != '[' && *p != ']' && *p != '(' && *p != '<' && *p != '>') p++;
        size_t olen = (size_t)(p - os);

        gs *g = &st_stk[sp];

        if (olen == 1 && os[0] == 'q') {
            if (sp + 1 < 16) { st_stk[sp + 1] = st_stk[sp]; sp++; }
            else dag->unsupported = true;
        } else if (olen == 1 && os[0] == 'Q') {
            if (sp > 0) sp--;
        } else if (olen == 2 && memcmp(os, "cm", 2) == 0 && n_nums >= 6) {
            pgb_mat m = { num_stk[n_nums-6], num_stk[n_nums-5], num_stk[n_nums-4],
                          num_stk[n_nums-3], num_stk[n_nums-2], num_stk[n_nums-1] };
            g->ctm = pgb_mat_mul(m, g->ctm);
        } else if (olen == 1 && os[0] == 'w' && n_nums >= 1) {
            g->lw = num_stk[n_nums - 1];
        } else if (olen == 2 && memcmp(os, "rg", 2) == 0 && n_nums >= 3) {
            if (!uncolored) {
                g->fr = (float)pgb_clampd(num_stk[n_nums-3], 0.0, 1.0);
                g->fg = (float)pgb_clampd(num_stk[n_nums-2], 0.0, 1.0);
                g->fb = (float)pgb_clampd(num_stk[n_nums-1], 0.0, 1.0);
                g->fill_is_pat = false;
            }
        } else if (olen == 2 && memcmp(os, "RG", 2) == 0 && n_nums >= 3) {
            if (!uncolored) {
                g->sr = (float)pgb_clampd(num_stk[n_nums-3], 0.0, 1.0);
                g->sg = (float)pgb_clampd(num_stk[n_nums-2], 0.0, 1.0);
                g->sb = (float)pgb_clampd(num_stk[n_nums-1], 0.0, 1.0);
            }
        } else if (olen == 1 && os[0] == 'g' && n_nums >= 1) {
            if (!uncolored) {
                g->fr = g->fg = g->fb = (float)pgb_clampd(num_stk[n_nums - 1], 0.0, 1.0);
                g->fill_is_pat = false;
            }
        } else if (olen == 1 && os[0] == 'G' && n_nums >= 1) {
            if (!uncolored) {
                g->sr = g->sg = g->sb = (float)pgb_clampd(num_stk[n_nums - 1], 0.0, 1.0);
            }
        } else if (olen == 1 && os[0] == 'k' && n_nums >= 4) {
            if (!uncolored) {
                float rgb[3];
                pgb_icc_cmyk(NULL, num_stk + n_nums - 4, rgb);
                g->fr = rgb[0]; g->fg = rgb[1]; g->fb = rgb[2];
                g->fill_is_pat = false;
            }
        } else if (olen == 1 && os[0] == 'K' && n_nums >= 4) {
            if (!uncolored) {
                float rgb[3];
                pgb_icc_cmyk(NULL, num_stk + n_nums - 4, rgb);
                g->sr = rgb[0]; g->sg = rgb[1]; g->sb = rgb[2];
            }
        } else if (olen == 2 && memcmp(os, "cs", 2) == 0) {
            if (!uncolored) g->fill_is_pat = (strcmp(last_name, "Pattern") == 0);
            if (strcmp(last_name, "Pattern") != 0 && strcmp(last_name, "DeviceRGB") != 0 &&
                strcmp(last_name, "DeviceGray") != 0) dag->unsupported = true;
        } else if ((olen == 2 && memcmp(os, "sc", 2) == 0) || (olen == 3 && memcmp(os, "scn", 3) == 0)) {
            if (!uncolored) {
                if (g->fill_is_pat && pat_dict && last_name[0]) {
                    pgb_obj *ref = pgb_dict_get(pat_dict, last_name);
                    if (ref && ref->type == PGB_OBJ_REF) {
                        /* Note: pat_dag_load may realloc dag->pats! */
                        g->fill_pat_idx = pat_dag_load(dag, ref->u.ref.num, NULL);
                        if (g->fill_pat_idx < 0) dag->unsupported = true;
                    }
                } else if (n_nums >= 3) {
                    g->fr = (float)pgb_clampd(num_stk[n_nums-3], 0.0, 1.0);
                    g->fg = (float)pgb_clampd(num_stk[n_nums-2], 0.0, 1.0);
                    g->fb = (float)pgb_clampd(num_stk[n_nums-1], 0.0, 1.0);
                    g->fill_is_pat = false;
                } else if (n_nums == 1) {
                    g->fr = g->fg = g->fb = (float)pgb_clampd(num_stk[0], 0.0, 1.0);
                    g->fill_is_pat = false;
                }
            }
        } else if (olen == 2 && memcmp(os, "CS", 2) == 0) {
            if (strcmp(last_name, "DeviceRGB") != 0 && strcmp(last_name, "DeviceGray") != 0) dag->unsupported = true;
            else if (!uncolored) g->sr = g->sg = g->sb = 0.0f;
        } else if ((olen == 2 && memcmp(os, "SC", 2) == 0) || (olen == 3 && memcmp(os, "SCN", 3) == 0)) {
            if (!uncolored) {
                if (n_nums >= 3) {
                    g->sr = (float)pgb_clampd(num_stk[n_nums-3], 0.0, 1.0);
                    g->sg = (float)pgb_clampd(num_stk[n_nums-2], 0.0, 1.0);
                    g->sb = (float)pgb_clampd(num_stk[n_nums-1], 0.0, 1.0);
                } else if (n_nums == 1) {
                    g->sr = g->sg = g->sb = (float)pgb_clampd(num_stk[0], 0.0, 1.0);
                }
            }
        } else if (olen == 2 && memcmp(os, "re", 2) == 0 && n_nums >= 4) {
            if (cur_sub.n > 0) {
                if (n_subs < 64) subs[n_subs++] = cur_sub;
                else { pat_sub_free(&cur_sub); dag->unsupported = true; }
                memset(&cur_sub, 0, sizeof(cur_sub));
            }
            double rx = num_stk[n_nums-4], ry = num_stk[n_nums-3];
            double rw = num_stk[n_nums-2], rh = num_stk[n_nums-1];
            double cx[4], cy[4];
            pgb_mat_apply(g->ctm, rx,      ry,      &cx[0], &cy[0]);
            pgb_mat_apply(g->ctm, rx + rw, ry,      &cx[1], &cy[1]);
            pgb_mat_apply(g->ctm, rx + rw, ry + rh, &cx[2], &cy[2]);
            pgb_mat_apply(g->ctm, rx,      ry + rh, &cx[3], &cy[3]);
            double x0, y0, x1, y1;
            if (n_subs < 64) {
                pat_sub_tmp rs;
                memset(&rs, 0, sizeof(rs));
                rs.closed = true;
                if (pat_is_axis_rect(cx, cy, 4, &x0, &y0, &x1, &y1)) {
                    rs.is_rect = true;
                    rs.rx0 = x0; rs.ry0 = y0; rs.rx1 = x1; rs.ry1 = y1;
                } else {
                    for (int k = 0; k < 4; k++) pat_sub_push(&rs, cx[k], cy[k]);
                }
                subs[n_subs++] = rs;
            } else {
                dag->unsupported = true;
            }
            cur_ux = rx; cur_uy = ry; has_cur = true;
        } else if (olen == 1 && os[0] == 'm' && n_nums >= 2) {
            if (cur_sub.n > 0) {
                if (n_subs < 64) subs[n_subs++] = cur_sub;
                else { pat_sub_free(&cur_sub); dag->unsupported = true; }
                memset(&cur_sub, 0, sizeof(cur_sub));
            }
            cur_ux = num_stk[n_nums-2]; cur_uy = num_stk[n_nums-1]; has_cur = true;
            double x, y; pgb_mat_apply(g->ctm, cur_ux, cur_uy, &x, &y);
            pat_sub_push(&cur_sub, x, y);
        } else if (olen == 1 && os[0] == 'l' && n_nums >= 2) {
            if (cur_sub.n == 0) dag->unsupported = true; /* goes on from a part already closed */
            cur_ux = num_stk[n_nums-2]; cur_uy = num_stk[n_nums-1]; has_cur = true;
            double x, y; pgb_mat_apply(g->ctm, cur_ux, cur_uy, &x, &y);
            pat_sub_push(&cur_sub, x, y);
        } else if (olen == 1 && (os[0] == 'c' || os[0] == 'v' || os[0] == 'y')) {
            double x0 = cur_ux, y0 = cur_uy, x1 = x0, y1 = y0, x2 = x0, y2 = y0, x3 = x0, y3 = y0;
            bool ok = false;
            if (os[0] == 'c' && n_nums >= 6) {
                x1 = num_stk[n_nums-6]; y1 = num_stk[n_nums-5];
                x2 = num_stk[n_nums-4]; y2 = num_stk[n_nums-3];
                x3 = num_stk[n_nums-2]; y3 = num_stk[n_nums-1];
                ok = true;
            } else if (os[0] == 'v' && n_nums >= 4) {
                x2 = num_stk[n_nums-4]; y2 = num_stk[n_nums-3];
                x3 = num_stk[n_nums-2]; y3 = num_stk[n_nums-1];
                ok = true;
            } else if (os[0] == 'y' && n_nums >= 4) {
                x1 = num_stk[n_nums-4]; y1 = num_stk[n_nums-3];
                x2 = x3 = num_stk[n_nums-2]; y2 = y3 = num_stk[n_nums-1];
                ok = true;
            }
            if (ok && has_cur) {
                if (cur_sub.n == 0) dag->unsupported = true;
                /* A cell may be seen from as near as one likes: within 1/50000 of its size */
                double qx[4], qy[4];
                const double ctrl[8] = { x0, y0, x1, y1, x2, y2, x3, y3 };
                for (int k = 0; k < 4; k++) pgb_mat_apply(g->ctm, ctrl[2 * k], ctrl[2 * k + 1], &qx[k], &qy[k]);
                double bend = fmax(hypot(qx[0] - 2.0 * qx[1] + qx[2], qy[0] - 2.0 * qy[1] + qy[2]),
                                   hypot(qx[1] - 2.0 * qx[2] + qx[3], qy[1] - 2.0 * qy[2] + qy[3]));
                double want = sqrt(0.75 * bend / (2e-5 * fmin(xstep, ystep) + 1e-300));
                const int n_part = !(want > 8.0) || cur_sub.n > 2048 ? 8 : want < 128.0 ? pgb_iceil(want) : 128;
                for (int k = 1; k <= n_part; k++) {
                    double t = (double)k / n_part, mt = 1.0 - t;
                    double bx = mt*mt*mt*x0 + 3.0*mt*mt*t*x1 + 3.0*mt*t*t*x2 + t*t*t*x3;
                    double by = mt*mt*mt*y0 + 3.0*mt*mt*t*y1 + 3.0*mt*t*t*y2 + t*t*t*y3;
                    double dx, dy; pgb_mat_apply(g->ctm, bx, by, &dx, &dy);
                    pat_sub_push(&cur_sub, dx, dy);
                }
                cur_ux = x3; cur_uy = y3;
            }
        } else if (olen == 1 && os[0] == 'h') {
            if (cur_sub.n > 0) {
                cur_sub.closed = true;
                if (n_subs < 64) subs[n_subs++] = cur_sub;
                else { pat_sub_free(&cur_sub); dag->unsupported = true; }
                memset(&cur_sub, 0, sizeof(cur_sub));
            }
        } else if (olen == 1 && os[0] == 'n') {
            pat_sub_free(&cur_sub);
            for (int k = 0; k < n_subs; k++) pat_sub_free(&subs[k]);
            n_subs = 0;
        } else if ((olen == 1 && (os[0] == 'f' || os[0] == 'F' || os[0] == 'S' || os[0] == 's' ||
                                  os[0] == 'B' || os[0] == 'b')) ||
                   (olen == 2 && (memcmp(os, "f*", 2) == 0 || memcmp(os, "B*", 2) == 0 ||
                                  memcmp(os, "b*", 2) == 0))) {
            bool close_it = (os[0] == 's' || os[0] == 'b');
            if (cur_sub.n > 0) {
                if (close_it) cur_sub.closed = true;
                if (n_subs < 64) subs[n_subs++] = cur_sub;
                else { pat_sub_free(&cur_sub); dag->unsupported = true; }
                memset(&cur_sub, 0, sizeof(cur_sub));
            }
            bool do_fill = (os[0] == 'f' || os[0] == 'F' || os[0] == 'B' || os[0] == 'b');
            bool do_stroke = (os[0] == 'S' || os[0] == 's' || os[0] == 'B' || os[0] == 'b');
            bool eo = (olen == 2 && os[1] == '*');
            double lw_cell = g->lw * pgb_mat_scale(g->ctm);
            float fr = uncolored ? dag->uncol_r : g->fr;
            float fg = uncolored ? dag->uncol_g : g->fg;
            float fb = uncolored ? dag->uncol_b : g->fb;
            float sr = uncolored ? dag->uncol_r : g->sr;
            float sg = uncolored ? dag->uncol_g : g->sg;
            float sb = uncolored ? dag->uncol_b : g->sb;
            if (do_fill && n_subs > 1 && pat_subs_touch(subs, n_subs)) dag->unsupported = true;
            for (int k = 0; k < n_subs; k++) {
                if (subs[k].cut) dag->unsupported = true;
                if (do_fill) {
                    pat_emit_sub_cmd(&dag->pats[my_idx], &subs[k], false, eo,
                                     !uncolored && g->fill_is_pat, g->fill_pat_idx,
                                     fr, fg, fb, lw_cell);
                }
                if (do_stroke) {
                    pat_emit_sub_cmd(&dag->pats[my_idx], &subs[k], true, false,
                                     false, -1, sr, sg, sb, lw_cell);
                }
                pat_sub_free(&subs[k]);
            }
            n_subs = 0;
        } else if (!(olen == 1 && (os[0] == 'j' || os[0] == 'M' || os[0] == 'i')) &&
                   !(olen == 2 && memcmp(os, "ri", 2) == 0) &&
                   !(olen == 1 && os[0] == 'J' && n_nums >= 1 && num_stk[n_nums - 1] == 0.0)) {
            dag->unsupported = true;
            break;
        }
        n_nums = 0;
    }

    pat_sub_free(&cur_sub);
    for (int k = 0; k < n_subs; k++) pat_sub_free(&subs[k]);

    if (pat_goes_past_step(&dag->pats[my_idx])) dag->unsupported = true;
    dag->pats[my_idx].valid = true;
    free(stream);
    if (pd_owned) pgb_obj_free(pat_dict);
    if (res_owned) pgb_obj_free(res);
    pgb_obj_free(owned_obj);
    return my_idx;
}

/* Exact point-in-polygon test (non-zero winding or even-odd) */
static inline bool pat_pt_in_poly(const pat_node *pn, const pat_cmd *c, double u, double v) {
    if (u < c->x0 || u > c->x1 || v < c->y0 || v > c->y1 || c->poly_idx < 0) return false;
    const pat_poly *pl = &pn->polys[c->poly_idx];
    int n = pl->n;
    const double *px = pl->x, *py = pl->y;
    int wn = 0, k0 = 0, k1 = n;
    if (pl->n_bins > 0) {
        int b = (int)((v - pl->y0) * pl->per_y);
        b = b < 0 ? 0 : b >= pl->n_bins ? pl->n_bins - 1 : b;
        k0 = pl->off[b];
        k1 = pl->off[b + 1];
    }
    for (int k = k0; k < k1; k++) {
        const int i = pl->n_bins > 0 ? pl->at[k] : k, j = i > 0 ? i - 1 : n - 1;
        double y0 = py[j], y1 = py[i];
        if (y0 <= v) {
            if (y1 > v) {
                double is_left = (px[i] - px[j]) * (v - y0) - (u - px[j]) * (y1 - y0);
                if (is_left > 0.0) wn++;
            }
        } else {
            if (y1 <= v) {
                double is_left = (px[i] - px[j]) * (v - y0) - (u - px[j]) * (y1 - y0);
                if (is_left < 0.0) wn--;
            }
        }
    }
    return pl->eo ? ((wn & 1) != 0) : (wn != 0);
}

/* Whether a side of the polygon, as wide as `pad` to each side, may touch a turned box that is within that one, whose half
 * sides are the vectors in `half`. Without any, all of it is as one point is */
static bool pat_poly_crosses(const pat_node *pn, const pat_cmd *c, double u0, double v0, double u1, double v1, const double half[4], double pad) {
    if (c->poly_idx < 0) return true;
    const pat_poly *pl = &pn->polys[c->poly_idx];
    const double *px = pl->x, *py = pl->y;
    u0 -= pad; v0 -= pad; u1 += pad; v1 += pad;
    int k0 = 0, k1 = pl->n;
    if (pl->n_bins > 0) {
        const double b0 = floor((v0 - pl->y0) * pl->per_y), b1 = floor((v1 - pl->y0) * pl->per_y);
        if (b1 - b0 > 0.5 * pl->n_bins) return true; /* so tall a box is split first */
        k0 = pl->off[(int)pgb_clampd(b0, 0.0, pl->n_bins - 1)];
        k1 = pl->off[(int)pgb_clampd(b1, 0.0, pl->n_bins - 1) + 1];
    }
    const double mu = 0.5 * (u0 + u1), mv = 0.5 * (v0 + v1), hu = u1 - mu, hv = v1 - mv;
    for (int k = k0; k < k1; k++) {
        const int i = pl->n_bins > 0 ? pl->at[k] : k, j = i > 0 ? i - 1 : pl->n - 1;
        const double ax = px[j] - mu, ay = py[j] - mv, bx = px[i] - mu, by = py[i] - mv;
        if ((ax < -hu && bx < -hu) || (ax > hu && bx > hu) || (ay < -hv && by < -hv) || (ay > hv && by > hv)) continue;
        const double dx = bx - ax, dy = by - ay;
        const double reach = fabs(half[0] * dy - half[1] * dx) + fabs(half[2] * dy - half[3] * dx);
        if (fabs(ax * dy - ay * dx) <= reach + pad * (fabs(dx) + fabs(dy))) return true;
    }
    return false;
}

/* Exact point-to-polyline distance test for stroked polygon commands */
static inline bool pat_pt_on_stroke_poly(const pat_node *pn, const pat_cmd *c, double u, double v) {
    double hw = 0.5 * c->lw;
    if (u < c->x0 - hw || u > c->x1 + hw || v < c->y0 - hw || v > c->y1 + hw || c->poly_idx < 0) return false;
    const pat_poly *pl = &pn->polys[c->poly_idx];
    double hw2 = hw * hw;
    int n = pl->n;
    int nseg = pl->closed ? n : (n - 1);
    const double *px = pl->x, *py = pl->y;
    for (int i = 0; i < nseg; i++) {
        int j = (i + 1 == n) ? 0 : (i + 1);
        double ax = px[i], ay = py[i];
        double dx = px[j] - ax, dy = py[j] - ay;
        double l2 = dx * dx + dy * dy;
        double t = (l2 > 1e-18) ? (((u - ax) * dx + (v - ay) * dy) / l2) : 0.0;
        if (t < 0.0) t = 0.0;
        else if (t > 1.0) t = 1.0;
        double ex = ax + t * dx - u, ey = ay + t * dy - v;
        if (ex * ex + ey * ey <= hw2) return true;
    }
    return false;
}

static inline bool pat_cmd_hits_pt(const pat_node *pn, const pat_cmd *c, double u, double v) {
    switch (c->kind) {
    case PAT_CMD_FILL_RECT:
    case PAT_CMD_FILL_SUBPAT_RECT:
        return (u >= c->x0 && u < c->x1 && v >= c->y0 && v < c->y1);
    case PAT_CMD_STROKE_RECT: {
        double hw = 0.5 * c->lw;
        bool in_outer = (u >= c->x0 - hw && u <= c->x1 + hw && v >= c->y0 - hw && v <= c->y1 + hw);
        if (!in_outer) return false;
        bool in_inner = (u > c->x0 + hw && u < c->x1 - hw && v > c->y0 + hw && v < c->y1 - hw);
        return !in_inner;
    }
    case PAT_CMD_FILL_POLY:
    case PAT_CMD_FILL_SUBPAT_POLY:
        return pat_pt_in_poly(pn, c, u, v);
    case PAT_CMD_STROKE_POLY:
        return pat_pt_on_stroke_poly(pn, c, u, v);
    }
    return false;
}

/* Evaluate one point (u, v) inside cell `pn` (already modulo xstep/ystep).
 * Returns: -2 = opaque solid hit (out_rgba = (r,g,b,1)),
 *          -1 = transparent miss (out_rgba = (0,0,0,0)),
 *         >=0 = sub-pattern index hit (and *out_cmd_idx = command index in pn->cmds). */
static inline int eval_cell_cmds_from(const pat_node *pn, int start_i, double u, double v,
                                      float out_rgba[4], int *out_cmd_idx) {
    /* ISO 32000-1 §8.7.3.1: pattern cell content is clipped to BBox */
    if (u < pn->bbox[0] || u > pn->bbox[2] || v < pn->bbox[1] || v > pn->bbox[3]) {
        out_rgba[0] = out_rgba[1] = out_rgba[2] = out_rgba[3] = 0.0f;
        return -1;
    }
    for (int i = start_i; i >= 0; i--) {
        const pat_cmd *c = &pn->cmds[i];
        if (!pat_cmd_hits_pt(pn, c, u, v)) continue;
        if (c->kind == PAT_CMD_FILL_SUBPAT_RECT || c->kind == PAT_CMD_FILL_SUBPAT_POLY) {
            if (out_cmd_idx) *out_cmd_idx = i;
            return c->sub_pat_idx;
        }
        out_rgba[0] = c->r;
        out_rgba[1] = c->g;
        out_rgba[2] = c->b;
        out_rgba[3] = 1.0f;
        return -2;
    }
    /* Transparent cell background per ISO 32000-1 §8.7.3.1 */
    out_rgba[0] = out_rgba[1] = out_rgba[2] = out_rgba[3] = 0.0f;
    return -1;
}

/* Evaluate exact premultiplied RGBA at point (u, v) using average RGBA of any hit sub-patterns
 * (composites through semi-transparent sub-patterns to earlier cell commands!). */
static inline void eval_cell_avg_pt(const pat_dag *dag, const pat_node *pn,
                                    double u, double v, float out_rgba[4]) {
    float acc_r = 0.0f, acc_g = 0.0f, acc_b = 0.0f, acc_a = 0.0f;
    int idx = pn->n_cmds - 1;
    while (idx >= 0 && acc_a < 0.9999f) {
        float c_rgba[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        int cmd_i = -1;
        int hit = eval_cell_cmds_from(pn, idx, u, v, c_rgba, &cmd_i);
        if (hit == -1) break;
        float rem = 1.0f - acc_a;
        if (hit == -2) {
            acc_r += rem * c_rgba[0];
            acc_g += rem * c_rgba[1];
            acc_b += rem * c_rgba[2];
            acc_a = 1.0f;
            break;
        }
        const pat_node *sub = &dag->pats[hit];
        acc_r += rem * sub->avg_rgba[0];
        acc_g += rem * sub->avg_rgba[1];
        acc_b += rem * sub->avg_rgba[2];
        acc_a += rem * sub->avg_rgba[3];
        idx = cmd_i - 1;
    }
    out_rgba[0] = acc_r; out_rgba[1] = acc_g; out_rgba[2] = acc_b; out_rgba[3] = acc_a;
}

static int pat_cmp_double(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

/* The last point taken of a pattern, and what it was: patterns that share others ask for the same one again and again.
 * And the last tile, and whether it was blank there */
typedef struct pat_seen {
    double x, y, px;
    float rgba[4];
    pgb_mat m;
    double tile[4];
    bool set, asked, blank;
} pat_seen;
static pat_seen *pat_seen_new(const pat_dag *dag) {
    return dag->fast_opaque_rects || dag->n_pats < 2 ? NULL : (pat_seen *)calloc((size_t)dag->n_pats, sizeof(pat_seen));
}
static void sample_pattern_pt_depth(const pat_dag *dag, pat_seen *seen, int pat_idx, double x, double y, double px_size, int depth, float out_rgba[4]);

/* Whether a pattern within has cells so large that where the marks fall in them matters: its average will not do */
static bool cell_shows_within(const pat_dag *dag, const pat_node *pn) {
    for (int i = 0; i < pn->n_cmds; i++) {
        const pat_cmd *const c = &pn->cmds[i];
        if ((c->kind != PAT_CMD_FILL_SUBPAT_RECT && c->kind != PAT_CMD_FILL_SUBPAT_POLY) || c->sub_pat_idx < 0) continue;
        const pat_node *const in = &dag->pats[c->sub_pat_idx];
        if (in->xstep * hypot(in->matrix.a, in->matrix.b) > 0.125 * pn->xstep ||
            in->ystep * hypot(in->matrix.c, in->matrix.d) > 0.125 * pn->ystep) return true;
    }
    return false;
}

/* Compute exact bottom-up area-weighted average premultiplied RGBA of a pattern cell. */
static void compute_avg_rgba(pat_dag *dag, int idx) {
    pat_node *pn = &dag->pats[idx];
    if (pn->avg_computed) return;
    pn->avg_computed = true; /* guard against cycles */

    for (int i = 0; i < pn->n_cmds; i++) {
        if ((pn->cmds[i].kind == PAT_CMD_FILL_SUBPAT_RECT ||
             pn->cmds[i].kind == PAT_CMD_FILL_SUBPAT_POLY) &&
            pn->cmds[i].sub_pat_idx >= 0) {
            compute_avg_rgba(dag, pn->cmds[i].sub_pat_idx);
        }
    }

    double x0 = pn->bbox[0], y0 = pn->bbox[1];
    double x1 = x0 + pn->xstep, y1 = y0 + pn->ystep;
    if (pn->xstep <= 0.0 || pn->ystep <= 0.0) {
        memset(pn->avg_rgba, 0, sizeof(pn->avg_rgba));
        pn->is_opaque = false;
        return;
    }

    const bool within = cell_shows_within(dag, pn);
    if (!within && !pn->has_poly && pn->n_cmds <= 24) {
        double xs[128], ys[128];
        int nx = 0, ny = 0;
        xs[nx++] = x0; xs[nx++] = x1;
        ys[ny++] = y0; ys[ny++] = y1;
        if (pn->bbox[2] > x0 && pn->bbox[2] < x1) xs[nx++] = pn->bbox[2];
        if (pn->bbox[3] > y0 && pn->bbox[3] < y1) ys[ny++] = pn->bbox[3];
        bool ok = true;
        for (int i = 0; i < pn->n_cmds; i++) {
            const pat_cmd *c = &pn->cmds[i];
            if (c->kind == PAT_CMD_STROKE_RECT) {
                double hw = 0.5 * c->lw;
                double cx[4] = { c->x0 - hw, c->x0 + hw, c->x1 - hw, c->x1 + hw };
                double cy[4] = { c->y0 - hw, c->y0 + hw, c->y1 - hw, c->y1 + hw };
                if (nx + 4 > 128 || ny + 4 > 128) { ok = false; break; }
                for (int k = 0; k < 4; k++) {
                    xs[nx++] = pgb_clampd(cx[k], x0, x1);
                    ys[ny++] = pgb_clampd(cy[k], y0, y1);
                }
            } else {
                if (nx + 2 > 128 || ny + 2 > 128) { ok = false; break; }
                xs[nx++] = pgb_clampd(c->x0, x0, x1);
                xs[nx++] = pgb_clampd(c->x1, x0, x1);
                ys[ny++] = pgb_clampd(c->y0, y0, y1);
                ys[ny++] = pgb_clampd(c->y1, y0, y1);
            }
        }
        if (ok) {
            qsort(xs, (size_t)nx, sizeof(double), pat_cmp_double);
            qsort(ys, (size_t)ny, sizeof(double), pat_cmp_double);
            int ux = 0, uy = 0;
            for (int i = 0; i < nx; i++) {
                if (ux == 0 || xs[i] - xs[ux - 1] > 1e-9) xs[ux++] = xs[i];
            }
            for (int i = 0; i < ny; i++) {
                if (uy == 0 || ys[i] - ys[uy - 1] > 1e-9) ys[uy++] = ys[i];
            }
            if (ux >= 2 && uy >= 2 && ux * uy <= 1024) {
                double sr = 0.0, sg = 0.0, sb = 0.0, sa = 0.0;
                for (int j = 0; j < uy - 1; j++) {
                    double dy = ys[j + 1] - ys[j];
                    double v = 0.5 * (ys[j] + ys[j + 1]);
                    for (int i = 0; i < ux - 1; i++) {
                        double area = (xs[i + 1] - xs[i]) * dy;
                        double u = 0.5 * (xs[i] + xs[i + 1]);
                        float rgba[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                        eval_cell_avg_pt(dag, pn, u, v, rgba);
                        sr += rgba[0] * area;
                        sg += rgba[1] * area;
                        sb += rgba[2] * area;
                        sa += rgba[3] * area;
                    }
                }
                double inv = 1.0 / (pn->xstep * pn->ystep);
                pn->avg_rgba[0] = (float)pgb_clampd(sr * inv, 0.0, 1.0);
                pn->avg_rgba[1] = (float)pgb_clampd(sg * inv, 0.0, 1.0);
                pn->avg_rgba[2] = (float)pgb_clampd(sb * inv, 0.0, 1.0);
                pn->avg_rgba[3] = (float)pgb_clampd(sa * inv, 0.0, 1.0);
                pn->is_opaque = (pn->avg_rgba[3] >= 0.9999f);
                return;
            }
        }
    }

    /* A Fibonacci lattice here too: each row and each column has one point, so a border as thin as it may be weighs what
     * it should (in a regular grid of 50 x 50 one of 3% weighs 2% or 4%, and it adds up level after level) */
    enum { MEAN_N = 6765, MEAN_STEP = 4181 };
    pat_seen *const seen = within ? pat_seen_new(dag) : NULL;
    double sr = 0.0, sg = 0.0, sb = 0.0, sa = 0.0;
    for (int k = 0, t = 0; k < MEAN_N; k++) {
        float rgba[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        const double u = x0 + (k + 0.5) * pn->xstep / MEAN_N, v = y0 + (t + 0.5) * pn->ystep / MEAN_N;
        if (within) sample_pattern_pt_depth(dag, seen, idx, u, v, fmin(pn->xstep, pn->ystep) / 80.0, 0, rgba);
        else eval_cell_avg_pt(dag, pn, u, v, rgba);
        sr += rgba[0]; sg += rgba[1]; sb += rgba[2]; sa += rgba[3];
        t += MEAN_STEP;
        if (t >= MEAN_N) t -= MEAN_N;
    }
    free(seen);
    double inv = 1.0 / (double)MEAN_N;
    pn->avg_rgba[0] = (float)pgb_clampd(sr * inv, 0.0, 1.0);
    pn->avg_rgba[1] = (float)pgb_clampd(sg * inv, 0.0, 1.0);
    pn->avg_rgba[2] = (float)pgb_clampd(sb * inv, 0.0, 1.0);
    pn->avg_rgba[3] = (float)pgb_clampd(sa * inv, 0.0, 1.0);
    pn->is_opaque = (pn->avg_rgba[3] >= 0.9999f);
}

/* Between texels, and round the cell: the one beside it is the same */
static inline void pat_tex_at(const pat_node *pn, const float *tex, double u, double v, float out[4]) {
    const int w = pn->soft_w, h = pn->soft_h; /* powers of two */
    const float x = (float)((u - pn->bbox[0]) * pn->inv_xstep) * (float)w + 0.5f, y = (float)((v - pn->bbox[1]) * pn->inv_ystep) * (float)h + 0.5f;
    const int ix = (int)x, iy = (int)y;
    const pgb_f4 fx = f4_all(x - (float)ix), fy = f4_all(y - (float)iy);
    const size_t xa = 4u * (size_t)((ix - 1) & (w - 1)), xb = 4u * (size_t)(ix & (w - 1));
    const float *const p = tex + 4u * (size_t)((iy - 1) & (h - 1)) * (size_t)w, *const q = tex + 4u * (size_t)(iy & (h - 1)) * (size_t)w;
    const pgb_f4 pa = f4_load(p + xa), qa = f4_load(q + xa);
    const pgb_f4 pm = f4_add(pa, f4_mul(fx, f4_sub(f4_load(p + xb), pa))), qm = f4_add(qa, f4_mul(fx, f4_sub(f4_load(q + xb), qa)));
    f4_store(out, f4_add(pm, f4_mul(fy, f4_sub(qm, pm))));
}
static inline void pat_soft_at(const pat_node *pn, double u, double v, float out[4]) { pat_tex_at(pn, pn->soft, u, v, out); }
static inline bool pat_soft_for(const pat_node *pn, double px) {
    return pn->soft && px > 0.99 * pn->soft_px && px < 1.01 * pn->soft_px;
}

static inline double mod_cell_fast_d(double x, double origin, double step, double inv_step) {
    double d = x - origin;
    double q = floor(d * inv_step);
    double r = d - q * step;
    if (r < 0.0) r += step;
    else if (r >= step) r -= step;
    return r + origin;
}

/* Inlined zero-recursion fast sampler for fully opaque, rect-only, full-BBox DAGs (e.g. babel!) */
static inline void sample_pattern_pt_fast(const pat_dag *dag, int pat_idx,
                                          double x, double y, double px_size,
                                          int depth, float out_rgb[4]) {
    const pat_node *pats = dag->pats;
    for (; pat_idx >= 0 && depth < 128; depth++) {
        const pat_node *pn = &pats[pat_idx];
        if (px_size > pn->cutoff_px) {
            out_rgb[0] = pn->avg_rgba[0]; out_rgb[1] = pn->avg_rgba[1]; out_rgb[2] = pn->avg_rgba[2];
            return;
        }
        double u = mod_cell_fast_d(x, pn->bbox[0], pn->xstep, pn->inv_xstep);
        double v = mod_cell_fast_d(y, pn->bbox[1], pn->ystep, pn->inv_ystep);
        if (pat_soft_for(pn, px_size)) { pat_soft_at(pn, u, v, out_rgb); return; }
        int hit = -1;
        for (int i = pn->n_cmds - 1; i >= 0; i--) {
            const pat_cmd *c = &pn->cmds[i];
            if (c->kind == PAT_CMD_STROKE_RECT) {
                double hw = 0.5 * c->lw;
                if (u >= c->x0 - hw && u <= c->x1 + hw && v >= c->y0 - hw && v <= c->y1 + hw) {
                    if (!(u > c->x0 + hw && u < c->x1 - hw && v > c->y0 + hw && v < c->y1 - hw)) {
                        out_rgb[0] = c->r; out_rgb[1] = c->g; out_rgb[2] = c->b;
                        return;
                    }
                }
            } else if (u >= c->x0 && u < c->x1 && v >= c->y0 && v < c->y1) {
                if (c->kind == PAT_CMD_FILL_RECT) {
                    out_rgb[0] = c->r; out_rgb[1] = c->g; out_rgb[2] = c->b;
                    return;
                }
                hit = c->sub_pat_idx;
                break;
            }
        }
        if (hit < 0) {
            out_rgb[0] = pn->avg_rgba[0]; out_rgb[1] = pn->avg_rgba[1]; out_rgb[2] = pn->avg_rgba[2];
            return;
        }
        const pat_node *sub = &pats[hit];
        double nx = sub->inv_matrix.a * u + sub->inv_matrix.c * v + sub->inv_matrix.e;
        double ny = sub->inv_matrix.b * u + sub->inv_matrix.d * v + sub->inv_matrix.f;
        px_size *= sub->inv_scale;
        x = nx; y = ny;
        pat_idx = hit;
    }
    out_rgb[0] = out_rgb[1] = out_rgb[2] = 0.0f;
}

static void sample_pattern_pt_depth(const pat_dag *dag, pat_seen *seen, int pat_idx,
                                    double x, double y, double px_size,
                                    int depth, float out_rgba[4]) {
    const pat_node *pats = dag->pats;
    float acc_r = 0.0f, acc_g = 0.0f, acc_b = 0.0f, acc_a = 0.0f;

    for (; pat_idx >= 0 && depth < 128; depth++) {
        const pat_node *pn = &pats[pat_idx];
        if (px_size > pn->cutoff_px) {
            float rem = 1.0f - acc_a;
            out_rgba[0] = acc_r + rem * pn->avg_rgba[0];
            out_rgba[1] = acc_g + rem * pn->avg_rgba[1];
            out_rgba[2] = acc_b + rem * pn->avg_rgba[2];
            out_rgba[3] = acc_a + rem * pn->avg_rgba[3];
            return;
        }
        double u = mod_cell_fast_d(x, pn->bbox[0], pn->xstep, pn->inv_xstep);
        double v = mod_cell_fast_d(y, pn->bbox[1], pn->ystep, pn->inv_ystep);
        if (pat_soft_for(pn, px_size)) {
            float s[4];
            pat_soft_at(pn, u, v, s);
            const float rem = 1.0f - acc_a;
            out_rgba[0] = acc_r + rem * s[0]; out_rgba[1] = acc_g + rem * s[1];
            out_rgba[2] = acc_b + rem * s[2]; out_rgba[3] = acc_a + rem * s[3];
            return;
        }

        int idx = pn->n_cmds - 1;
        bool tail_descend = false;
        while (idx >= 0 && acc_a < 0.9999f) {
            float c_rgba[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            int cmd_i = -1;
            int hit = eval_cell_cmds_from(pn, idx, u, v, c_rgba, &cmd_i);
            if (hit == -1) break;
            if (hit == -2) {
                float rem = 1.0f - acc_a;
                out_rgba[0] = acc_r + rem * c_rgba[0];
                out_rgba[1] = acc_g + rem * c_rgba[1];
                out_rgba[2] = acc_b + rem * c_rgba[2];
                out_rgba[3] = 1.0f;
                return;
            }
            const pat_node *sub = &pats[hit];
            double nx = sub->inv_matrix.a * u + sub->inv_matrix.c * v + sub->inv_matrix.e;
            double ny = sub->inv_matrix.b * u + sub->inv_matrix.d * v + sub->inv_matrix.f;
            if (sub->is_opaque || cmd_i == 0) {
                /* Tail-descend directly with zero recursion stack overhead! */
                px_size *= sub->inv_scale;
                x = nx; y = ny;
                pat_idx = hit;
                tail_descend = true;
                break;
            }
            float sub_rgba[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            pat_seen *const s = seen ? &seen[hit] : NULL;
            const double px = px_size * sub->inv_scale;
            if (s && s->set && s->x == nx && s->y == ny && s->px == px) {
                memcpy(sub_rgba, s->rgba, sizeof(sub_rgba));
            } else {
                sample_pattern_pt_depth(dag, seen, hit, nx, ny, px, depth + 1, sub_rgba);
                if (s) {
                    *s = (pat_seen){ .x = nx, .y = ny, .px = px, .set = true };
                    memcpy(s->rgba, sub_rgba, sizeof(sub_rgba));
                }
            }
            float rem = 1.0f - acc_a;
            acc_r += rem * sub_rgba[0];
            acc_g += rem * sub_rgba[1];
            acc_b += rem * sub_rgba[2];
            acc_a += rem * sub_rgba[3];
            idx = cmd_i - 1;
        }
        if (!tail_descend) {
            out_rgba[0] = acc_r; out_rgba[1] = acc_g; out_rgba[2] = acc_b; out_rgba[3] = acc_a;
            return;
        }
    }
    out_rgba[0] = acc_r; out_rgba[1] = acc_g; out_rgba[2] = acc_b; out_rgba[3] = acc_a;
}

static inline uint32_t pat_pack_rgba(float r, float g, float b) {
    return (uint32_t)pgb_f2u8(r) | ((uint32_t)pgb_f2u8(g) << 8) | ((uint32_t)pgb_f2u8(b) << 16) | 0xFF000000u;
}

/* Consecutive Fibonacci numbers */
#ifndef PAT_LATTICE_N
#define PAT_LATTICE_N 144
#define PAT_LATTICE_STEP 89
#endif

typedef struct pat_soft_ctx { const pat_dag *dag; pat_node *pn; float *out; int w, h, n, step; } pat_soft_ctx;
static void pat_soft_row(int y, int wid, void *v) {
    (void)wid;
    const pat_soft_ctx *c = (const pat_soft_ctx *)v;
    const pat_node *pn = c->pn;
    const double tw = pn->xstep / c->w, th = pn->ystep / c->h;
    for (int x = 0; x < c->w; x++) {
        double sum[4] = { 0.0, 0.0, 0.0, 0.0 };
        for (int k = 0, t = 0; k < c->n; k++) {
            float s[4];
            eval_cell_avg_pt(c->dag, pn, pn->bbox[0] + (x + (k + 0.5) / c->n) * tw, pn->bbox[1] + (y + (t + 0.5) / c->n) * th, s);
            for (int i = 0; i < 4; i++) sum[i] += s[i];
            t += c->step;
            if (t >= c->n) t -= c->n;
        }
        for (int i = 0; i < 4; i++) c->out[4 * ((size_t)y * (size_t)c->w + (size_t)x) + (size_t)i] = (float)(sum[i] / c->n);
    }
}

/* A turned square is four of half its side: from the averages over those, those over it. Each point is read between
 * its 4 x 4 neighbours by cubics that go through them, which does not blur */
enum { WIDE_SIDES = 4 };
typedef struct pat_wide_ctx { const float *from; float *to; int w, h; double dx[4], dy[4]; } pat_wide_ctx;
static inline void pat_cubic(float t, float k[4]) {
    k[0] = t * (-0.5f + t * (1.0f - 0.5f * t));
    k[1] = 1.0f + t * t * (-2.5f + 1.5f * t);
    k[2] = t * (0.5f + t * (2.0f - 1.5f * t));
    k[3] = t * t * (-0.5f + 0.5f * t);
}
static void pat_wide_row(int y, int wid, void *v) {
    (void)wid;
    const pat_wide_ctx *c = (const pat_wide_ctx *)v;
    const int w = c->w, h = c->h;
    float *out = c->to + 4 * (size_t)y * (size_t)w;
    memset(out, 0, (size_t)w * 4u * sizeof(float));
    for (int i = 0; i < 4; i++) {
        const double ax = floor(c->dx[i]), ay = floor(c->dy[i]);
        const int ix = (int)ax, iy = (int)ay;
        float kx[4], ky[4];
        pat_cubic((float)(c->dx[i] - ax), kx);
        pat_cubic((float)(c->dy[i] - ay), ky);
        for (int j = 0; j < 4; j++) {
            const float *row = c->from + 4 * (size_t)((((y + iy + j - 1) % h) + h) % h) * (size_t)w;
            for (int k = 0; k < 4; k++) {
                const pgb_f4 f = f4_all(0.25f * ky[j] * kx[k]);
                int from = (((ix + k - 1) % w) + w) % w;
                for (int x = 0; x < w; x++) {
                    f4_store(out + 4 * x, f4_add(f4_load(out + 4 * x), f4_mul(f, f4_load(row + 4 * from))));
                    if (++from == w) from = 0;
                }
            }
        }
    }
}
static inline const float *pat_wide_for(const pat_node *pn, pgb_mat m) {
    for (int i = 0; i < pn->n_wide; i++) {
        const pgb_mat *const w = &pn->wide[i].m;
        if (fabs(m.a - w->a) + fabs(m.b - w->b) + fabs(m.c - w->c) + fabs(m.d - w->d) <= 0.01 * pn->soft_px) return pn->wide[i].tex;
    }
    return NULL;
}
static void pat_widen(pat_node *pn, pgb_mat m, int nthreads) {
    if (pn->n_wide == (int)(sizeof(pn->wide) / sizeof(pn->wide[0])) || pat_wide_for(pn, m)) return;
    const size_t each = 4u * (size_t)pn->soft_w * (size_t)pn->soft_h;
    float *wide = (float *)malloc(WIDE_SIDES * each * sizeof(float));
    if (!wide) return;
    const double kx = pn->soft_w * pn->inv_xstep, ky = pn->soft_h * pn->inv_ystep;
    const float *from = pn->soft;
    double side = 1.0 / (1 << WIDE_SIDES);
    /* The first one, half as large as the smallest that is kept, takes the place of the next but one until that is made */
    for (int s = WIDE_SIDES; s >= 0; s--, side *= 2.0) {
        pat_wide_ctx c = { from, wide + (size_t)(s < WIDE_SIDES ? s : WIDE_SIDES - 2) * each, pn->soft_w, pn->soft_h, { 0 }, { 0 } };
        double d = 0.25 * side;
        if (s == WIDE_SIDES) { /* texels are squares that already average: only what is missing */
            const double texel = 1.0 / sqrt(kx * ky) / pn->soft_px;
            d = sqrt(fmax(0.0, side * side - texel * texel) / 12.0);
        }
        for (int i = 0; i < 4; i++) {
            const double x = i & 1 ? d : -d, y = i & 2 ? d : -d;
            c.dx[i] = (m.a * x + m.c * y) * kx;
            c.dy[i] = (m.b * x + m.d * y) * ky;
        }
        pgb_parallel_for_work(c.h, nthreads, (uint64_t)each * 40u, pat_wide_row, &c);
        from = c.to;
    }
    pn->wide[pn->n_wide++] = (struct pat_wide){ m, wide };
}
static inline bool pat_mat_even(pgb_mat m) {
    const double a = m.a * m.a + m.b * m.b, b = m.c * m.c + m.d * m.d;
    return fabs(a - b) <= 0.05 * (a + b) && fabs(m.a * m.c + m.b * m.d) <= 0.05 * (a + b);
}

/* Goes down from the cell seen with pixels of `px`, that come to it by `m`, to those that are of the size of a pixel, and averages them once.
 * Only where nothing else is left inside to go down to */
static void pat_soften(pat_dag *dag, int idx, pgb_mat m, double px, int depth, uint8_t *seen, int nthreads) {
    enum { SIDE = 96, PER_PX = 16, WORK = 16384, VISITS = 16 };
    pat_node *pn = &dag->pats[idx];
    if (seen[idx] == VISITS || depth > 128 || !(px > 0.0) || px > pn->cutoff_px) return;
    seen[idx]++;
    if (pn->soft) { /* by another way */
        if (pat_soft_for(pn, px)) pat_widen(pn, m, nthreads);
        return;
    }
    bool last = true;
    for (int i = 0; i < pn->n_cmds; i++) {
        const pat_cmd *c = &pn->cmds[i];
        if ((c->kind != PAT_CMD_FILL_SUBPAT_RECT && c->kind != PAT_CMD_FILL_SUBPAT_POLY) || c->sub_pat_idx < 0) continue;
        const pat_node *sub = &dag->pats[c->sub_pat_idx];
        if (px * sub->inv_scale > sub->cutoff_px) continue;
        last = false;
        if (pat_mat_even(sub->inv_matrix)) pat_soften(dag, c->sub_pat_idx, pgb_mat_mul(m, sub->inv_matrix), px * sub->inv_scale, depth + 1, seen, nthreads);
    }
    if (!last || px * SIDE < PER_PX * fmax(pn->xstep, pn->ystep)) return;
    int w = 4, h = 4;
    while (w * px < PER_PX * pn->xstep) w *= 2;
    while (h * px < PER_PX * pn->ystep) h *= 2;
    static const int fib[][2] = { { 233, 144 }, { 89, 55 }, { 55, 34 }, { 34, 21 }, { 21, 13 }, { 13, 8 }, { 8, 5 } };
    size_t f = 0;
    while (f + 1 < sizeof(fib) / sizeof(fib[0]) && w * h * fib[f][0] > WORK) f++;
    float *out = (float *)malloc((size_t)w * (size_t)h * 4u * sizeof(float));
    if (!out) return;
    pat_soft_ctx c = { dag, pn, out, w, h, fib[f][0], fib[f][1] };
    pgb_parallel_for(h, nthreads, pat_soft_row, &c);
    pn->soft = out; pn->soft_w = w; pn->soft_h = h; pn->soft_px = px;
    pat_widen(pn, m, nthreads);
    dag->has_wide |= pn->n_wide > 0;
}

typedef struct pat_quad_ctx {
    const pat_dag *dag;
    int start_pat;
    pgb_mat dev_to_start;
    double start_px_size;
    pgb_surface *dst;
    float alpha;
    pgb_blend_mode bm;
    const uint8_t *smask;
    const uint8_t *fill_mask; /* of the pixels in `box`, or NULL */
    int box[4];
    bool fast_opaque;
    pat_seen *seen; /* or NULL. Of each task */
} pat_quad_ctx;

static inline const uint8_t *pat_mask_row(const pat_quad_ctx *c, int y) {
    return c->fill_mask ? c->fill_mask + (size_t)(y - c->box[1]) * (size_t)(c->box[2] - c->box[0]) : NULL;
}

/* An opaque colour through the mask alone */
static inline void pat_put_masked(uint8_t *dp, const uint8_t s[4], uint8_t fm) {
    if (PGB_LIKELY(fm == 255)) { memcpy(dp, s, 4); return; }
    const uint32_t inv = 255u - fm;
    dp[0] = (uint8_t)(((s[0] * fm + 127u) / 255u) + ((dp[0] * inv + 127u) / 255u));
    dp[1] = (uint8_t)(((s[1] * fm + 127u) / 255u) + ((dp[1] * inv + 127u) / 255u));
    dp[2] = (uint8_t)(((s[2] * fm + 127u) / 255u) + ((dp[2] * inv + 127u) / 255u));
    dp[3] = (uint8_t)(fm + ((dp[3] * inv + 127u) / 255u));
}

/* A premultiplied colour, and what of it goes on each pixel of a row [x0, x1): `each` is 4 to take one for each, 0 for one for all */
static void pat_put_row(const pat_quad_ctx *c, int y, int x0, int x1, const uint8_t *s, int each) {
    int rcx0, rcx1;
    const uint8_t *crow = pgb_surf_clip_row(c->dst, y, &rcx0, &rcx1);
    if (c->dst->clip && !crow) return;
    uint8_t *drow = c->dst->rgba + (size_t)y * (size_t)c->dst->w * 4u;
    const uint8_t *frow = pat_mask_row(c, y);
    const uint8_t *srow = c->smask ? c->smask + (size_t)y * (size_t)c->dst->w : NULL;
    const uint32_t alpha_u8 = (uint32_t)(pgb_clampf(c->alpha, 0.0f, 1.0f) * 255.0f + 0.5f);
    const bool alone = c->bm == PGB_BM_NORMAL && c->alpha >= 0.999f && !c->dst->clip && !c->smask && frow;
    for (int x = x0; x < x1; x++, s += each) {
        uint32_t cov = alpha_u8;
        const uint8_t fm = frow ? frow[x - c->box[0]] : 255;
        if (fm == 0 || s[3] == 0) continue;
        if (alone && s[3] == 255) { pat_put_masked(drow + x * 4, s, fm); continue; }
        if (frow) cov = (cov * fm + 127u) / 255u;
        if (crow) { uint8_t cv = crow[x - rcx0]; if (cv == 0) continue; cov = (cov * cv + 127u) / 255u; }
        if (srow) { if (srow[x] == 0) continue; cov = (cov * srow[x] + 127u) / 255u; }
        const uint8_t sa = (uint8_t)((s[3] * cov + 127u) / 255u);
        if (sa == 0) continue;
        const uint8_t sr = (uint8_t)((s[0] * cov + 127u) / 255u), sg = (uint8_t)((s[1] * cov + 127u) / 255u), sb = (uint8_t)((s[2] * cov + 127u) / 255u);
        pgb_composite_pixel_premul(drow + x * 4, PGB_MIN(sr, sa), PGB_MIN(sg, sa), PGB_MIN(sb, sa), sa, c->bm);
    }
}

/* Composite premultiplied tile color (pr, pg, pb, pa) over [x0, x1) x [y0, y1). */
static inline void pat_fill_tile_solid(const pat_quad_ctx *c, int x0, int y0, int x1, int y1,
                                       float pr, float pg, float pb, float pa) {
    if (pa <= 1e-5f) return; /* Transparent cell region preserves underlying page backdrop! */
    int W = c->dst->w;
    if (c->fast_opaque && pa >= 0.9999f) {
        uint32_t col = pat_pack_rgba(pr, pg, pb);
        uint32_t *rgba = (uint32_t *)c->dst->rgba;
        for (int y = y0; y < y1; y++) {
            uint32_t *row = rgba + (size_t)y * (size_t)W + (size_t)x0;
            int n = x1 - x0;
            for (int i = 0; i < n; i++) row[i] = col;
        }
        return;
    }
    uint8_t px[4] = { pgb_f2u8(pr), pgb_f2u8(pg), pgb_f2u8(pb), pgb_f2u8(pa) };
    if (px[3] == 0) return;
    for (int k = 0; k < 3; k++) px[k] = PGB_MIN(px[k], px[3]);
    int cy0, cy1, cx0_b, cx1_b;
    pgb_surf_clip_bounds(c->dst, &cx0_b, &cy0, &cx1_b, &cy1);
    for (int y = PGB_MAX(y0, cy0); y < PGB_MIN(y1, cy1); y++) pat_put_row(c, y, PGB_MAX(x0, cx0_b), PGB_MIN(x1, cx1_b), px, 0);
}

static inline bool pat_tile_fill_mask_empty(const pat_quad_ctx *c, int x0, int y0, int x1, int y1) {
    for (int y = y0; y < y1; y++) {
        const uint8_t *row = pat_mask_row(c, y) + (x0 - c->box[0]);
        int n = x1 - x0;
        int x = 0;
        for (; x + 8 <= n; x += 8) {
            uint64_t v;
            memcpy(&v, row + x, 8);
            if (v != 0ULL) return false;
        }
        for (; x < n; x++) {
            if (row[x] != 0) return false;
        }
    }
    return true;
}

/* Whether it is known that a pattern paints nothing in those pixels. `d2p` goes from them to its space */
static bool pat_blank_at(const pat_quad_ctx *c, int pat, pgb_mat d2p, double px_sz, const double tile[4], int depth) {
    const pat_node *const pn = &c->dag->pats[pat];
    if (depth >= 128 || px_sz > pn->cutoff_px || pn->soft) return pn->avg_rgba[3] == 0.0f;
    pat_seen *const s = c->seen ? &c->seen[pat] : NULL;
    if (s && s->asked && memcmp(s->tile, tile, sizeof(s->tile)) == 0 && memcmp(&s->m, &d2p, sizeof(d2p)) == 0) return s->blank;
    const double w = tile[2] - tile[0], h = tile[3] - tile[1];
    double u0, v0;
    pgb_mat_apply(d2p, tile[0], tile[1], &u0, &v0);
    double u1 = u0 + fmax(0.0, d2p.a * w) + fmax(0.0, d2p.c * h), v1 = v0 + fmax(0.0, d2p.b * w) + fmax(0.0, d2p.d * h);
    u0 += fmin(0.0, d2p.a * w) + fmin(0.0, d2p.c * h);
    v0 += fmin(0.0, d2p.b * w) + fmin(0.0, d2p.d * h);
    const double tx = floor((u0 - pn->bbox[0]) * pn->inv_xstep), ty = floor((v0 - pn->bbox[1]) * pn->inv_ystep);
    bool blank = tx == floor((u1 - pn->bbox[0]) * pn->inv_xstep) && ty == floor((v1 - pn->bbox[1]) * pn->inv_ystep);
    const double ox = tx * pn->xstep, oy = ty * pn->ystep;
    u0 -= ox; u1 -= ox;
    v0 -= oy; v1 -= oy;
    const bool out = u0 > pn->bbox[2] || v0 > pn->bbox[3];
    for (int i = pn->n_cmds - 1; blank && !out && i >= 0; i--) {
        const pat_cmd *const cmd = &pn->cmds[i];
        const double pad = cmd->kind == PAT_CMD_STROKE_RECT || cmd->kind == PAT_CMD_STROKE_POLY ? 0.5 * cmd->lw : 0.0;
        if (u1 < cmd->x0 - pad || u0 > cmd->x1 + pad || v1 < cmd->y0 - pad || v0 > cmd->y1 + pad) continue;
        if (cmd->kind != PAT_CMD_FILL_SUBPAT_RECT && cmd->kind != PAT_CMD_FILL_SUBPAT_POLY) {
            blank = false;
            break;
        }
        const pat_node *const in = &c->dag->pats[cmd->sub_pat_idx];
        const pgb_mat shift = { 1.0, 0.0, 0.0, 1.0, -ox, -oy };
        blank = pat_blank_at(c, cmd->sub_pat_idx, pgb_mat_mul(pgb_mat_mul(d2p, shift), in->inv_matrix), px_sz * in->inv_scale, tile, depth + 1);
    }
    if (s) {
        s->asked = true;
        s->blank = blank;
        s->m = d2p;
        memcpy(s->tile, tile, sizeof(s->tile));
    }
    return blank;
}

/* Where a tile of the page has got to in the patterns: the one it is in, how it goes to its space, and the size of a pixel there */
typedef struct pat_place { pgb_mat d2p; double px; int pat, depth; } pat_place;

/* Goes down with a tile while it is within one thing alone. True: it is of one colour, or known as a whole. `side`: that of
 * the tile is of 1 / 2^side pixels; or < 0, it is larger */
static bool pat_tile_down(const pat_quad_ctx *c, pat_place *at, double x0, double y0, double x1, double y1, int side, float out[4]) {
    const pat_dag *dag = c->dag;
    int cur_pat = at->pat, depth = at->depth;
    pgb_mat d2p = at->d2p;
    double px_sz = at->px;
    for (; depth < 128; depth++) {
        const pat_node *pn = &dag->pats[cur_pat];
        if (px_sz > pn->cutoff_px) {
            memcpy(out, pn->avg_rgba, sizeof(pn->avg_rgba));
            return true;
        }

        const float *const wide = pn->n_wide ? pat_wide_for(pn, d2p) : NULL;
        if (wide) {
            if (side < 0) break;
            const double mx = 0.5 * (x0 + x1), my = 0.5 * (y0 + y1);
            const double u = mod_cell_fast_d(d2p.a * mx + d2p.c * my + d2p.e, pn->bbox[0], pn->xstep, pn->inv_xstep);
            const double v = mod_cell_fast_d(d2p.b * mx + d2p.d * my + d2p.f, pn->bbox[1], pn->ystep, pn->inv_ystep);
            pat_tex_at(pn, wide + (size_t)side * 4u * (size_t)pn->soft_w * (size_t)pn->soft_h, u, v, out);
            return true;
        }

        const double hx = 0.5 * (x1 - x0), hy = 0.5 * (y1 - y0), mx = x0 + hx, my = y0 + hy;
        const double hu = fabs(d2p.a) * hx + fabs(d2p.c) * hy, hv = fabs(d2p.b) * hx + fabs(d2p.d) * hy;
        const double mu = d2p.a * mx + d2p.c * my + d2p.e, mv = d2p.b * mx + d2p.d * my + d2p.f;
        const double minx = mu - hu, maxx = mu + hu, miny = mv - hv, maxy = mv + hv;

        double tx = floor((minx - pn->bbox[0]) * pn->inv_xstep);
        double tx2 = floor((maxx - pn->bbox[0]) * pn->inv_xstep);
        double ty = floor((miny - pn->bbox[1]) * pn->inv_ystep);
        double ty2 = floor((maxy - pn->bbox[1]) * pn->inv_ystep);
        if (tx != tx2 || ty != ty2) break; /* crosses cell boundary -> subdivide */

        double ox = tx * pn->xstep, oy = ty * pn->ystep;
        double u0 = minx - ox, u1 = maxx - ox;
        double v0 = miny - oy, v1 = maxy - oy;

        if (!pn->full_bbox) {
            if (u1 <= pn->bbox[0] || u0 >= pn->bbox[2] || v1 <= pn->bbox[1] || v0 >= pn->bbox[3]) {
                memset(out, 0, 4 * sizeof(*out));
                return true;
            }
            if (u0 < pn->bbox[0] || u1 > pn->bbox[2] || v0 < pn->bbox[1] || v1 > pn->bbox[3]) {
                break;
            }
        }

        int found_sub = -1;
        int found_sub_cmd = -1;
        bool straddles = false;
        for (int i = pn->n_cmds - 1; i >= 0; i--) {
            const pat_cmd *cmd = &pn->cmds[i];
            if (cmd->kind == PAT_CMD_STROKE_RECT) {
                double hw = 0.5 * cmd->lw;
                bool strictly_in_hole = (u0 > cmd->x0 + hw && u1 < cmd->x1 - hw &&
                                         v0 > cmd->y0 + hw && v1 < cmd->y1 - hw);
                bool strictly_out = (u1 < cmd->x0 - hw || u0 > cmd->x1 + hw ||
                                     v1 < cmd->y0 - hw || v0 > cmd->y1 + hw);
                if (!strictly_in_hole && !strictly_out) {
                    bool on_edge = (u0 >= cmd->x0 - hw && u1 <= cmd->x1 + hw &&
                                    v0 >= cmd->y0 - hw && v1 <= cmd->y1 + hw) &&
                                   (u1 <= cmd->x0 + hw || u0 >= cmd->x1 - hw ||
                                    v1 <= cmd->y0 + hw || v0 >= cmd->y1 - hw);
                    if (on_edge) {
                        out[0] = cmd->r; out[1] = cmd->g; out[2] = cmd->b; out[3] = 1.0f;
                        return true;
                    }
                    straddles = true;
                    break;
                }
            } else if (cmd->kind == PAT_CMD_FILL_RECT) {
                if (u0 >= cmd->x0 && u1 <= cmd->x1 && v0 >= cmd->y0 && v1 <= cmd->y1) {
                    out[0] = cmd->r; out[1] = cmd->g; out[2] = cmd->b; out[3] = 1.0f;
                    return true;
                }
                if (!(u1 <= cmd->x0 || u0 >= cmd->x1 || v1 <= cmd->y0 || v0 >= cmd->y1)) {
                    straddles = true;
                    break;
                }
            } else if (cmd->kind == PAT_CMD_FILL_SUBPAT_RECT) {
                if (u1 <= cmd->x0 || u0 >= cmd->x1 || v1 <= cmd->y0 || v0 >= cmd->y1) continue;
                const pat_node *const in = &dag->pats[cmd->sub_pat_idx];
                if (i > 0 && !in->is_opaque) {
                    const pgb_mat shift = { 1.0, 0.0, 0.0, 1.0, -ox, -oy };
                    const double tile[4] = { x0, y0, x1, y1 };
                    if (pat_blank_at(c, cmd->sub_pat_idx, pgb_mat_mul(pgb_mat_mul(d2p, shift), in->inv_matrix), px_sz * in->inv_scale, tile, depth + 1)) continue;
                }
                if (u0 >= cmd->x0 && u1 <= cmd->x1 && v0 >= cmd->y0 && v1 <= cmd->y1) {
                    found_sub = cmd->sub_pat_idx;
                    found_sub_cmd = i;
                    break;
                }
                straddles = true;
                break;
            } else {
                const bool stroke = cmd->kind == PAT_CMD_STROKE_POLY;
                const double pad = stroke ? 0.5 * cmd->lw : 0.0;
                if (u1 <= cmd->x0 - pad || u0 >= cmd->x1 + pad || v1 <= cmd->y0 - pad || v0 >= cmd->y1 + pad) continue;
                const double half[4] = { d2p.a * hx, d2p.b * hx, d2p.c * hy, d2p.d * hy };
                if (pat_poly_crosses(pn, cmd, u0, v0, u1, v1, half, pad)) {
                    straddles = true;
                    break;
                }
                if (stroke || !pat_pt_in_poly(pn, cmd, 0.5 * (u0 + u1), 0.5 * (v0 + v1))) continue;
                if (cmd->kind == PAT_CMD_FILL_POLY) {
                    out[0] = cmd->r; out[1] = cmd->g; out[2] = cmd->b; out[3] = 1.0f;
                    return true;
                }
                found_sub = cmd->sub_pat_idx;
                found_sub_cmd = i;
                break;
            }
        }
        if (straddles) break;
        if (found_sub < 0) {
            /* Strictly misses all commands -> transparent cell background! */
            memset(out, 0, 4 * sizeof(*out));
            return true;
        }
        /* If sub-pattern has transparency AND earlier cmds overlap [u0,u1]x[v0,v1], subdivide instead of tail-descending */
        if (!dag->pats[found_sub].is_opaque && found_sub_cmd > 0) {
            bool under_overlap = false;
            for (int j = found_sub_cmd - 1; j >= 0; j--) {
                const pat_cmd *uc = &pn->cmds[j];
                double pad = (uc->kind == PAT_CMD_STROKE_RECT || uc->kind == PAT_CMD_STROKE_POLY)
                                 ? (0.5 * uc->lw) : 0.0;
                if (!(u1 <= uc->x0 - pad || u0 >= uc->x1 + pad ||
                      v1 <= uc->y0 - pad || v0 >= uc->y1 + pad)) {
                    under_overlap = true;
                    break;
                }
            }
            if (under_overlap) break;
        }
        /* Strictly inside sub-pattern -> compose inv_matrix once for entire tile! */
        pgb_mat shift = { 1.0, 0.0, 0.0, 1.0, -ox, -oy };
        d2p = pgb_mat_mul(pgb_mat_mul(d2p, shift), dag->pats[found_sub].inv_matrix);
        px_sz *= dag->pats[found_sub].inv_scale;
        cur_pat = found_sub;
    }
    *at = (pat_place){ d2p, px_sz, cur_pat, depth };
    return false;
}

/* `n` points in a square, of a Fibonacci lattice: no two share a row or a column, so an edge at any angle gets n
 * different coverages (a regular 4x4 grid only has 5 for an upright one) */
static inline void pat_lattice(const pat_quad_ctx *c, const pat_place *at, double x0, double y0, double size, int n, int step, double sum[4]) {
    const pat_dag *dag = c->dag;
    const pgb_mat d2p = at->d2p;
    const double each = size / n;
    double s[4] = { 0.0, 0.0, 0.0, 0.0 };
    for (int k = 0, t = 0; k < n; k++) {
        const double px = x0 + (k + 0.5) * each, py = y0 + (t + 0.5) * each;
        t += step;
        if (t >= n) t -= n;
        const double x = d2p.a * px + d2p.c * py + d2p.e, y = d2p.b * px + d2p.d * py + d2p.f;
        float v[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
        if (PGB_LIKELY(dag->fast_opaque_rects)) sample_pattern_pt_fast(dag, at->pat, x, y, at->px, at->depth, v);
        else sample_pattern_pt_depth(dag, c->seen, at->pat, x, y, at->px, at->depth, v);
        for (int i = 0; i < 4; i++) s[i] += v[i];
    }
    for (int i = 0; i < 4; i++) sum[i] += s[i] * (size * size / n);
}

#ifndef LEAF_N
#define LEAF_N 8
#define LEAF_STEP 5
#define LEAF_SIDE 3
#endif
/* What a pixel, or a part of it, that crosses edges is on the whole: by quarters, down to what is within one thing alone
 * and to eighths of a pixel. Most of it is averages that are known, and only what the edges cross is sampled */
static void pat_pixel_parts(const pat_quad_ctx *c, const pat_place *at, double x0, double y0, int side, double sum[4]) {
    const double half = 0.5 / (1 << side);
    side++;
    for (int i = 0; i < 4; i++) {
        const double x = x0 + (i & 1 ? half : 0.0), y = y0 + (i & 2 ? half : 0.0);
        pat_place in = *at;
        float v[4];
        if (pat_tile_down(c, &in, x, y, x + half, y + half, side, v)) for (int k = 0; k < 4; k++) sum[k] += v[k] * (half * half);
        else if (side < LEAF_SIDE) pat_pixel_parts(c, &in, x, y, side, sum);
        else pat_lattice(c, &in, x, y, half, LEAF_N, LEAF_STEP, sum);
    }
}

/* A part of a pixel with straight sides, in the space of a pattern, and how much of the pixel one unit of it is */
enum { PIECE_PTS = 24 };
typedef struct pat_piece { double x[PIECE_PTS], y[PIECE_PTS], each; int n; } pat_piece;

/* Cuts it at x = at, or y = at if `by_y`: what is below stays, and what is above goes to `up` */
static void pat_piece_cut(pat_piece *p, bool by_y, double at, pat_piece *up) {
    const pat_piece in = *p;
    const double *const k = by_y ? in.y : in.x;
    p->n = up->n = 0;
    up->each = in.each;
    for (int i = 0, j = in.n - 1; i < in.n; j = i++) {
        if ((k[i] < at) != (k[j] < at)) {
            const double t = (at - k[j]) / (k[i] - k[j]);
            const double x = by_y ? in.x[j] + t * (in.x[i] - in.x[j]) : at, y = by_y ? at : in.y[j] + t * (in.y[i] - in.y[j]);
            p->x[p->n] = up->x[up->n] = x;
            p->y[p->n++] = up->y[up->n++] = y;
        }
        pat_piece *const to = k[i] < at ? p : up;
        to->x[to->n] = in.x[i];
        to->y[to->n++] = in.y[i];
    }
}

/* What a piece is on the whole in a pattern where everything is rectangles: it is cut along their sides and those of the
 * cells until each part is within one thing alone. Exact at any angle; after `cuts`, a point of each part does */
static void pat_piece_sum(const pat_dag *dag, pat_piece *p, int pat, double px, int depth, int *cuts, double sum[4]) {
    for (; depth < 128; depth++) {
        const pat_node *pn = &dag->pats[pat];
        double u0 = 1e300, v0 = 1e300, u1 = -1e300, v1 = -1e300, area = 0.0;
        for (int i = 0, j = p->n - 1; i < p->n; j = i++) {
            u0 = PGB_MIN(u0, p->x[i]); u1 = PGB_MAX(u1, p->x[i]);
            v0 = PGB_MIN(v0, p->y[i]); v1 = PGB_MAX(v1, p->y[i]);
            area += (p->x[j] - p->x[0]) * (p->y[i] - p->y[0]) - (p->x[i] - p->x[0]) * (p->y[j] - p->y[0]);
        }
        area = 0.5 * fabs(area) * p->each;
        const double eps = 1e-7 * px;
        u0 += eps; v0 += eps; u1 -= eps; v1 -= eps;
        if (!(u1 > u0 && v1 > v0)) return;
        const float *ink = NULL;
        float solid[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
        double at = 0.0;
        bool cut = false, by_y = false;
#define CUT_AT(lo, hi, where, is_y) if (!cut && (where) > (lo) && (where) < (hi)) { cut = true; by_y = (is_y); at = (where); }
        if (px > pn->cutoff_px) ink = pn->avg_rgba;
        else {
            const double tx = floor((u0 - pn->bbox[0]) * pn->inv_xstep), ty = floor((v0 - pn->bbox[1]) * pn->inv_ystep);
            CUT_AT(u0, u1, pn->bbox[0] + (tx + 1.0) * pn->xstep, false)
            CUT_AT(v0, v1, pn->bbox[1] + (ty + 1.0) * pn->ystep, true)
            const double ox = tx * pn->xstep, oy = ty * pn->ystep;
            int sub = -1;
            if (!cut) {
                for (int i = 0; i < p->n; i++) { p->x[i] -= ox; p->y[i] -= oy; }
                u0 -= ox; u1 -= ox; v0 -= oy; v1 -= oy;
                CUT_AT(u0, u1, pn->bbox[2], false)
                CUT_AT(v0, v1, pn->bbox[3], true)
                if (!cut && (u0 >= pn->bbox[2] || v0 >= pn->bbox[3])) return;
            }
            for (int i = pn->n_cmds - 1; i >= 0 && !cut && !ink && sub < 0; i--) {
                const pat_cmd *const c = &pn->cmds[i];
                const bool ring = c->kind == PAT_CMD_STROKE_RECT;
                const double hw = ring ? 0.5 * c->lw : 0.0;
                if (u1 <= c->x0 - hw || u0 >= c->x1 + hw || v1 <= c->y0 - hw || v0 >= c->y1 + hw) continue;
                if (ring && u0 >= c->x0 + hw && u1 <= c->x1 - hw && v0 >= c->y0 + hw && v1 <= c->y1 - hw) continue;
                CUT_AT(u0, u1, c->x0 - hw, false)
                CUT_AT(u0, u1, c->x1 + hw, false)
                CUT_AT(v0, v1, c->y0 - hw, true)
                CUT_AT(v0, v1, c->y1 + hw, true)
                if (ring && c->x0 + hw < c->x1 - hw && c->y0 + hw < c->y1 - hw && /* some of the hole */
                    u1 > c->x0 + hw && u0 < c->x1 - hw && v1 > c->y0 + hw && v0 < c->y1 - hw) {
                    CUT_AT(u0, u1, c->x0 + hw, false)
                    CUT_AT(u0, u1, c->x1 - hw, false)
                    CUT_AT(v0, v1, c->y0 + hw, true)
                    CUT_AT(v0, v1, c->y1 - hw, true)
                }
                if (cut) break;
                if (c->kind == PAT_CMD_FILL_SUBPAT_RECT) { sub = c->sub_pat_idx; break; }
                solid[0] = c->r; solid[1] = c->g; solid[2] = c->b;
                ink = solid;
            }
            if (!cut && sub >= 0) {
                const pat_node *const in = &dag->pats[sub];
                const pgb_mat m = in->inv_matrix;
                for (int i = 0; i < p->n; i++) {
                    const double x = p->x[i], y = p->y[i];
                    p->x[i] = m.a * x + m.c * y + m.e;
                    p->y[i] = m.b * x + m.d * y + m.f;
                }
                p->each /= fabs(m.a * m.d - m.b * m.c);
                px *= in->inv_scale;
                pat = sub;
                continue;
            }
            if (!cut && !ink) return;
        }
#undef CUT_AT
        if (ink) {
            for (int k = 0; k < 4; k++) sum[k] += ink[k] * area;
            return;
        }
        if (--*cuts < 0 || p->n > PIECE_PTS - 2) {
            double x = 0.0, y = 0.0;
            for (int i = 0; i < p->n; i++) { x += p->x[i] / p->n; y += p->y[i] / p->n; }
            float v[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            sample_pattern_pt_depth(dag, NULL, pat, x, y, px, depth, v);
            for (int k = 0; k < 4; k++) sum[k] += v[k] * area;
            return;
        }
        pat_piece up;
        pat_piece_cut(p, by_y, at, &up);
        if (up.n >= 3) pat_piece_sum(dag, &up, pat, px, depth, cuts, sum);
        if (p->n < 3) return;
        depth--;
    }
}

static void pat_eval_tile_quad(const pat_quad_ctx *c, const pat_place *from, int x0, int y0, int x1, int y1) {
    if (c->fill_mask && pat_tile_fill_mask_empty(c, x0, y0, x1, y1)) return;

    const int tw = x1 - x0, th = y1 - y0;
    const bool one = tw == 1 && th == 1;
    pat_place at = *from;
    float v[4];
    if (pat_tile_down(c, &at, x0, y0, x1, y1, one ? 0 : -1, v)) {
        pat_fill_tile_solid(c, x0, y0, x1, y1, v[0], v[1], v[2], v[3]);
        return;
    }
    if (!one) {
        int mx = (tw > 1) ? (x0 + tw / 2) : x1;
        int my = (th > 1) ? (y0 + th / 2) : y1;
        pat_eval_tile_quad(c, &at, x0, y0, mx, my);
        if (mx < x1) pat_eval_tile_quad(c, &at, mx, y0, x1, my);
        if (my < y1) pat_eval_tile_quad(c, &at, x0, my, mx, y1);
        if (mx < x1 && my < y1) pat_eval_tile_quad(c, &at, mx, my, x1, y1);
        return;
    }

    double sum[4] = { 0.0, 0.0, 0.0, 0.0 };
    if (c->dag->only_rects) {
        const pgb_mat m = at.d2p;
        pat_piece p = { .n = 4, .each = 1.0 / fabs(m.a * m.d - m.b * m.c) };
        for (int i = 0; i < 4; i++) pgb_mat_apply(m, x0 + (i == 1 || i == 2), y0 + (i >= 2), &p.x[i], &p.y[i]);
        int cuts = 256;
        pat_piece_sum(c->dag, &p, at.pat, at.px, at.depth, &cuts, sum);
    } else if (c->dag->has_wide) pat_pixel_parts(c, &at, x0, y0, 0, sum);
    else pat_lattice(c, &at, x0, y0, 1.0, PAT_LATTICE_N, PAT_LATTICE_STEP, sum);
    pat_fill_tile_solid(c, x0, y0, x1, y1, (float)sum[0], (float)sum[1], (float)sum[2], (float)sum[3]);
}

static int pat_strip_rows(const pat_quad_ctx *c) { return c->dst->h <= 256 ? 8 : 16; }
static int pat_strips(const pat_quad_ctx *c) { return (c->box[3] - c->box[1] + pat_strip_rows(c) - 1) / pat_strip_rows(c); }
static void pat_quad_strip_task(int strip_idx, int wid, void *v) {
    (void)wid;
    pat_quad_ctx own = *(const pat_quad_ctx *)v, *const c = &own;
    own.seen = pat_seen_new(own.dag);
    const pat_place from = { c->dev_to_start, c->start_px_size, c->start_pat, 0 };
    const int y0 = c->box[1] + strip_idx * pat_strip_rows(c), y1 = PGB_MIN(y0 + pat_strip_rows(c), c->box[3]);
    for (int x0 = c->box[0]; x0 < c->box[2]; x0 += 16) pat_eval_tile_quad(c, &from, x0, y0, PGB_MIN(x0 + 16, c->box[2]), y1);
    free(own.seen);
}

typedef struct pat_tile_rep_ctx {
    const uint8_t *cell;
    int nx, ny;
    uint8_t *dst;
    int W, H;
    int band_h;
} pat_tile_rep_ctx;

static void pat_tile_rep_task(int bidx, int wid, void *v) {
    (void)wid;
    const pat_tile_rep_ctx *c = (const pat_tile_rep_ctx *)v;
    int y0 = bidx * c->band_h;
    int y1 = y0 + c->band_h;
    if (y1 > c->H) y1 = c->H;
    size_t row_bytes = (size_t)c->nx * 4u;
    size_t dst_stride = (size_t)c->W * 4u;
    for (int y = y0; y < y1; y++) {
        const uint8_t *srow = c->cell + (size_t)(y % c->ny) * row_bytes;
        uint8_t *drow = c->dst + (size_t)y * dst_stride;
        int x = 0;
        for (; x + c->nx <= c->W; x += c->nx) {
            memcpy(drow + (size_t)x * 4u, srow, row_bytes);
        }
        if (x < c->W) {
            memcpy(drow + (size_t)x * 4u, srow, (size_t)(c->W - x) * 4u);
        }
    }
}

/* What it takes to draw a pattern on w x h pixels: its cells, with averages, and the one to start from. 1 if it is not one for
 * this, < 0 if it cannot be drawn; of the cells nothing is left then */
static int pat_prepare(pgb_doc *doc, pat_dag *dag, int pat_obj_num, const pgb_obj *pat_obj, pgb_mat page_to_dev,
                       float uncol_r, float uncol_g, float uncol_b, int w, int h, pat_place *start, int nthreads) {
    *dag = (pat_dag){ 0 };
    dag->doc = doc;
    dag->uncol_r = uncol_r;
    dag->uncol_g = uncol_g;
    dag->uncol_b = uncol_b;

    int root_idx = pat_dag_load(dag, pat_obj_num, pat_obj);
    if (dag->unsupported) {
        pat_dag_free(dag);
        if (pat_obj_num > 0) {
            const int cap = (int)(sizeof(doc->pat_general) / sizeof(doc->pat_general[0]));
            doc->pat_general[doc->pat_general_len++ % cap] = pat_obj_num;
        }
        return 1;
    }
    if (root_idx < 0 || !dag->pats[root_idx].valid ||
        dag->pats[root_idx].xstep <= 0.0 || dag->pats[root_idx].ystep <= 0.0) {
        pat_dag_free(dag);
        return -1;
    }

    /* Per ISO 32000 §8.7.3.1, Pattern Matrix maps pattern space to initial page space (`page_to_dev`). */
    pgb_mat pat_to_dev = pgb_mat_mul(dag->pats[root_idx].matrix, page_to_dev);
    pgb_mat dev_to_pat;
    if (!pgb_mat_invert(pat_to_dev, &dev_to_pat)) {
        pat_dag_free(dag);
        return -1;
    }

    /* Curves and slanted lines with no patterns within: drawn once, and right, as any other content. Sampling is for the
     * patterns that go on inside, and for cells as small as a pixel */
    const pat_node *top = &dag->pats[root_idx];
    if (top->has_poly && dag->n_pats == 1 && top->xstep * hypot(pat_to_dev.a, pat_to_dev.b) >= 2.0 &&
        top->ystep * hypot(pat_to_dev.c, pat_to_dev.d) >= 2.0) {
        pat_dag_free(dag);
        return 1;
    }
    /* Narrower than a pixel one way but not the other: neither its average nor points of it */
    const double wide = top->xstep * hypot(pat_to_dev.a, pat_to_dev.b), high = top->ystep * hypot(pat_to_dev.c, pat_to_dev.d);
    if (dag->n_pats == 1 && fmin(wide, high) < 0.5 && fmax(wide, high) >= 0.5) {
        pat_dag_free(dag);
        return 1;
    }

    compute_avg_rgba(dag, root_idx);
    dag->fast_opaque_rects = true;
    for (int i = 0; i < dag->n_pats; i++) {
        if (!dag->pats[i].is_opaque || dag->pats[i].has_poly || !dag->pats[i].full_bbox) {
            dag->fast_opaque_rects = false;
            break;
        }
    }
    dag->only_rects = true;
    for (int i = 0; i < dag->n_pats && dag->only_rects; i++) {
        const pat_node *const pn = &dag->pats[i];
        if (pn->has_poly || pn->bbox[2] - pn->bbox[0] > pn->xstep * (1.0 + 1e-9) || pn->bbox[3] - pn->bbox[1] > pn->ystep * (1.0 + 1e-9)) dag->only_rects = false;
        for (int k = 0; k < pn->n_cmds; k++) {
            const pat_cmd *const cmd = &pn->cmds[k];
            if (cmd->kind != PAT_CMD_FILL_RECT && cmd->kind != PAT_CMD_STROKE_RECT &&
                (cmd->kind != PAT_CMD_FILL_SUBPAT_RECT || (k > 0 && !dag->pats[cmd->sub_pat_idx].is_opaque))) dag->only_rects = false;
        }
    }

    /* Exact scale-skipping for extreme zooms (e.g. 10^20x!) */
    int cur_pat = root_idx;
    pgb_mat cur_d2p = dev_to_pat;
    double cur_px = pgb_mat_scale(cur_d2p);

    for (int skip = 0; skip < 128; skip++) {
        const pat_node *pn = &dag->pats[cur_pat];
        double cx[4], cy[4];
        pgb_mat_apply(cur_d2p, 0, 0, &cx[0], &cy[0]);
        pgb_mat_apply(cur_d2p, w, 0, &cx[1], &cy[1]);
        pgb_mat_apply(cur_d2p, w, h, &cx[2], &cy[2]);
        pgb_mat_apply(cur_d2p, 0, h, &cx[3], &cy[3]);
        double minx = fmin(fmin(cx[0], cx[1]), fmin(cx[2], cx[3]));
        double maxx = fmax(fmax(cx[0], cx[1]), fmax(cx[2], cx[3]));
        double miny = fmin(fmin(cy[0], cy[1]), fmin(cy[2], cy[3]));
        double maxy = fmax(fmax(cy[0], cy[1]), fmax(cy[2], cy[3]));

        double span_x = maxx - minx, span_y = maxy - miny;
        if (span_x > 0.5 * pn->xstep || span_y > 0.5 * pn->ystep) break;

        double tx = floor((minx - pn->bbox[0]) / pn->xstep);
        double ty = floor((miny - pn->bbox[1]) / pn->ystep);
        double tx2 = floor((maxx - pn->bbox[0]) / pn->xstep);
        double ty2 = floor((maxy - pn->bbox[1]) / pn->ystep);
        if (tx != tx2 || ty != ty2) break;

        double ox = tx * pn->xstep, oy = ty * pn->ystep;
        double u0 = minx - ox, u1 = maxx - ox;
        double v0 = miny - oy, v1 = maxy - oy;
        if (u0 < pn->bbox[0] || u1 > pn->bbox[2] || v0 < pn->bbox[1] || v1 > pn->bbox[3]) break;

        int found_sub = -1;
        int found_sub_cmd = -1;
        bool blocked = false;
        for (int i = pn->n_cmds - 1; i >= 0; i--) {
            const pat_cmd *cmd = &pn->cmds[i];
            if (cmd->kind == PAT_CMD_STROKE_RECT) {
                double hw = 0.5 * cmd->lw;
                bool strictly_inside_hole = (u0 > cmd->x0 + hw && u1 < cmd->x1 - hw &&
                                             v0 > cmd->y0 + hw && v1 < cmd->y1 - hw);
                bool strictly_outside = (u1 < cmd->x0 - hw || u0 > cmd->x1 + hw ||
                                         v1 < cmd->y0 - hw || v0 > cmd->y1 + hw);
                if (!strictly_inside_hole && !strictly_outside) { blocked = true; break; }
            } else if (cmd->kind == PAT_CMD_FILL_RECT) {
                if (!(u1 <= cmd->x0 || u0 >= cmd->x1 || v1 <= cmd->y0 || v0 >= cmd->y1)) {
                    blocked = true; break;
                }
            } else if (cmd->kind == PAT_CMD_FILL_SUBPAT_RECT) {
                if (u0 >= cmd->x0 && u1 <= cmd->x1 && v0 >= cmd->y0 && v1 <= cmd->y1) {
                    found_sub = cmd->sub_pat_idx;
                    found_sub_cmd = i;
                    break;
                } else if (!(u1 <= cmd->x0 || u0 >= cmd->x1 || v1 <= cmd->y0 || v0 >= cmd->y1)) {
                    blocked = true; break;
                }
            } else {
                double pad = (cmd->kind == PAT_CMD_STROKE_POLY) ? (0.5 * cmd->lw) : 0.0;
                if (!(u1 <= cmd->x0 - pad || u0 >= cmd->x1 + pad ||
                      v1 <= cmd->y0 - pad || v0 >= cmd->y1 + pad)) {
                    blocked = true; break;
                }
            }
        }
        if (blocked || found_sub < 0) break;
        if (!dag->pats[found_sub].is_opaque && found_sub_cmd > 0) break;

        pgb_mat shift = { 1, 0, 0, 1, -ox, -oy };
        pgb_mat local_d2p = pgb_mat_mul(cur_d2p, shift);
        cur_d2p = pgb_mat_mul(local_d2p, dag->pats[found_sub].inv_matrix);
        cur_px = pgb_mat_scale(cur_d2p);
        cur_pat = found_sub;
    }

    if ((size_t)w * (size_t)h >= 4096 && pat_mat_even(cur_d2p) && !(dag->only_rects && dag->n_pats == 1)) {
        uint8_t *seen = (uint8_t *)calloc((size_t)dag->n_pats, 1);
        if (seen) pat_soften(dag, cur_pat, cur_d2p, cur_px, 0, seen, nthreads);
        free(seen);
    }
    *start = (pat_place){ cur_d2p, cur_px, cur_pat, 0 };
    return 0;
}

/* The page as a pattern paints it, in tiles of 16 x 16 that are drawn when something first shows them: from the second
 * object that it fills, however many there are */
enum { PAT_LAYERS = 64, PAT_LAYER_PX = 40 * 1024 * 1024, PAT_TILE = 16 };
typedef struct pat_layer {
    int num, w, h, state; /* 0: seen once, 1: ready, -1: not for this */
    int refused;          /* what pat_prepare said, if that is why */
    pgb_mat m;
    uint32_t last;
    bool bare;            /* uncoloured: only its alpha matters */
    pat_dag dag;
    pat_place start;
    uint8_t *rgba, *done;
} pat_layer;
struct pgb_pat_layers { pat_layer at[PAT_LAYERS]; uint32_t uses; size_t px; /* of those ready */ };

static void pat_layer_drop(struct pgb_pat_layers *all, pat_layer *l) {
    if (l->state == 1) {
        pat_dag_free(&l->dag);
        all->px -= (size_t)l->w * (size_t)l->h;
    }
    free(l->rgba);
    free(l->done);
    *l = (pat_layer){ 0 };
}
void pgb_pat_layers_free(pgb_doc *doc) {
    for (int i = 0; doc->pat_layers && i < PAT_LAYERS; i++) pat_layer_drop(doc->pat_layers, &doc->pat_layers->at[i]);
    free(doc->pat_layers);
    doc->pat_layers = NULL;
}

static pat_layer *pat_layer_for(pgb_doc *doc, int num, const pgb_obj *obj, pgb_mat m, int w, int h, int nthreads) {
    const size_t px = (size_t)w * (size_t)h;
    if (num <= 0 || pgb_in_parallel() || px > PAT_LAYER_PX / 2) return NULL;
    if (!doc->pat_layers && !(doc->pat_layers = (struct pgb_pat_layers *)calloc(1, sizeof(struct pgb_pat_layers)))) return NULL;
    struct pgb_pat_layers *const all = doc->pat_layers;
    int64_t type = 1;
    pgb_obj_as_int(pgb_dict_val(doc, obj, "PaintType"), &type);
    const bool bare = type == 2;
    pat_layer *l = &all->at[0];
    bool found = false;
    for (int i = 0; i < PAT_LAYERS && !found; i++) {
        pat_layer *const k = &all->at[i];
        found = k->num == num && k->w == w && k->h == h && memcmp(&k->m, &m, sizeof(m)) == 0;
        if (found || k->last < l->last) l = k;
    }
    if (!found) {
        pat_layer_drop(all, l);
        *l = (pat_layer){ .num = num, .w = w, .h = h, .m = m, .bare = bare, .last = ++all->uses };
        return NULL;
    }
    l->last = ++all->uses;
    if (l->state == 0) {
        l->state = -1;
        while (all->px + px > PAT_LAYER_PX) {
            pat_layer *old = NULL;
            for (int i = 0; i < PAT_LAYERS; i++) if (all->at[i].state == 1 && (!old || all->at[i].last < old->last)) old = &all->at[i];
            pat_layer_drop(all, old);
        }
        l->refused = pat_prepare(doc, &l->dag, num, obj, m, 1.0f, 1.0f, 1.0f, w, h, &l->start, nthreads);
        if (l->refused == 0) {
            l->state = 1;
            l->rgba = (uint8_t *)calloc((size_t)w * (size_t)h, 4);
            l->done = (uint8_t *)calloc((size_t)((w + PAT_TILE - 1) / PAT_TILE), (size_t)((h + PAT_TILE - 1) / PAT_TILE));
            if (!l->rgba || !l->done || (bare && l->dag.n_pats > 1)) { pat_dag_free(&l->dag); l->state = -1; }
            else all->px += px;
        }
    }
    return l->state == 1 || l->refused ? l : NULL;
}

typedef struct pat_tiles_ctx { pat_layer *l; pgb_surface to; pat_quad_ctx q; const int *tiles; int across; } pat_tiles_ctx;
static void pat_tiles_task(int i, int wid, void *v) {
    (void)wid;
    const pat_tiles_ctx *c = (const pat_tiles_ctx *)v;
    pat_quad_ctx q = c->q;
    q.seen = pat_seen_new(q.dag);
    const int x = c->tiles[i] % c->across * PAT_TILE, y = c->tiles[i] / c->across * PAT_TILE;
    pat_eval_tile_quad(&q, &c->l->start, x, y, PGB_MIN(x + PAT_TILE, c->l->w), PGB_MIN(y + PAT_TILE, c->l->h));
    free(q.seen);
}

/* Lays on q->dst what the mask of q->box lets see of a layer, which starts at (-ox, -oy) of it */
static bool pat_layer_put(pat_layer *l, const pat_quad_ctx *q, int ox, int oy, const float col[3], int nthreads) {
    const int *b = q->box, across = (l->w + PAT_TILE - 1) / PAT_TILE;
    if (b[0] + ox < 0 || b[1] + oy < 0 || b[2] + ox > l->w || b[3] + oy > l->h) return false;
    const int tx0 = (b[0] + ox) / PAT_TILE, tx1 = (b[2] + ox - 1) / PAT_TILE, ty0 = (b[1] + oy) / PAT_TILE, ty1 = (b[3] + oy - 1) / PAT_TILE;
    int *const want = (int *)malloc((size_t)(tx1 - tx0 + 1) * (size_t)(ty1 - ty0 + 1) * sizeof(int)), n = 0;
    if (!want) return false;
    for (int ty = ty0; ty <= ty1; ty++) for (int tx = tx0; tx <= tx1; tx++) {
        const int k = ty * across + tx;
        if (l->done[k]) continue;
        if (q->fill_mask && pat_tile_fill_mask_empty(q, PGB_MAX(tx * PAT_TILE - ox, b[0]), PGB_MAX(ty * PAT_TILE - oy, b[1]),
                                                     PGB_MIN((tx + 1) * PAT_TILE - ox, b[2]), PGB_MIN((ty + 1) * PAT_TILE - oy, b[3]))) continue;
        l->done[k] = 1;
        want[n++] = k;
    }
    if (n > 0) {
        pat_tiles_ctx c = { .l = l, .to = { .w = l->w, .h = l->h, .rgba = l->rgba }, .tiles = want, .across = across };
        c.q = (pat_quad_ctx){ .dag = &l->dag, .dst = &c.to, .alpha = 1.0f, .bm = PGB_BM_NORMAL, .box = { 0, 0, l->w, l->h },
                              .fast_opaque = l->dag.pats[l->start.pat].is_opaque };
        pgb_parallel_for_work(n, nthreads, (uint64_t)n * PAT_TILE * PAT_TILE * 200u, pat_tiles_task, &c);
    }
    free(want);
    int x0, y0, x1, y1;
    pgb_surf_clip_bounds(q->dst, &x0, &y0, &x1, &y1);
    x0 = PGB_MAX(x0, b[0]); x1 = PGB_MIN(x1, b[2]);
    uint8_t inks[256][4];
    if (l->bare) for (int a = 0; a < 256; a++) {
        for (int k = 0; k < 3; k++) inks[a][k] = (uint8_t)PGB_MIN((int)pgb_f2u8(col[k] * (float)a / 255.0f), a);
        inks[a][3] = (uint8_t)a;
    }
    for (int y = PGB_MAX(y0, b[1]); y < PGB_MIN(y1, b[3]); y++) {
        const uint8_t *row = l->rgba + 4u * ((size_t)(y + oy) * (size_t)l->w + (size_t)(x0 + ox));
        if (!l->bare) { pat_put_row(q, y, x0, x1, row, 4); continue; }
        uint8_t inked[4 * 256];
        for (int x = x0; x < x1; x += 256, row += 4 * 256) {
            const int m = PGB_MIN(256, x1 - x);
            for (int k = 0; k < m; k++) memcpy(inked + 4 * k, inks[row[4 * k + 3]], 4);
            pat_put_row(q, y, x, x + m, inked, 4);
        }
    }
    return true;
}

int pgb_render_tiling_pattern(pgb_doc *doc, int pat_obj_num, const pgb_obj *pat_obj,
                              pgb_mat page_to_dev, pgb_mat ctm,
                              const pgb_path *clip_path, bool even_odd,
                              float uncol_r, float uncol_g, float uncol_b,
                              pgb_surface *dst,
                              double alpha, pgb_blend_mode bm, const uint8_t *smask,
                              int nthreads, const int page[4]) {
    for (size_t i = 0; pat_obj_num > 0 && i < sizeof(doc->pat_general) / sizeof(doc->pat_general[0]); i++) {
        if (doc->pat_general[i] == pat_obj_num) return 1;
    }
    const int W = dst->w, H = dst->h;
    int box[4] = { 0, 0, W, H };
    if (clip_path && clip_path->subs_len > 0 && !pgb_path_dev_box(clip_path, ctm, 2.0, W, H, box)) return 0;
    const float col[3] = { uncol_r, uncol_g, uncol_b };
    pgb_mat on_page = page_to_dev;
    on_page.e += page[0];
    on_page.f += page[1];
    pat_layer *const layer = pat_layer_for(doc, pat_obj_num, pat_obj, on_page, page[2], page[3], nthreads);
    pat_dag dag;
    pat_place start;
    if (layer && layer->refused) return layer->refused;
    if (!layer) {
        const int r = pat_prepare(doc, &dag, pat_obj_num, pat_obj, page_to_dev, uncol_r, uncol_g, uncol_b, W, H, &start, nthreads);
        if (r != 0) return r;
    }

    /* Rasterize fill path mask (honoring even_odd for `f*`!) unless clip_path is an axis-aligned full-viewport rect */
    uint8_t *fill_mask = NULL;
    if (clip_path && clip_path->subs_len > 0) {
        bool covers_all = false;
        if (clip_path->subs_len == 1 && clip_path->subs[0].count == 4) {
            const pgb_pt *p = clip_path->pts + clip_path->subs[0].start;
            double dx[4], dy[4];
            for (int i = 0; i < 4; i++) pgb_mat_apply(ctm, p[i].x, p[i].y, &dx[i], &dy[i]);
            double x0, y0, x1, y1;
            if (pat_is_axis_rect(dx, dy, 4, &x0, &y0, &x1, &y1) &&
                x0 <= 0.001 && y0 <= 0.001 && x1 >= dst->w - 0.001 && y1 >= dst->h - 0.001) {
                covers_all = true;
            }
        }
        if (covers_all) {
            box[0] = box[1] = 0; box[2] = W; box[3] = H;
        } else {
            const int bw = box[2] - box[0], bh = box[3] - box[1];
            const pgb_mat shift = { 1.0, 0.0, 0.0, 1.0, -(double)box[0], -(double)box[1] };
            fill_mask = (uint8_t *)calloc((size_t)bw * (size_t)bh, 1);
            if (fill_mask) pgb_raster_clip_mask_mt(clip_path, box[0] || box[1] ? pgb_mat_mul(ctm, shift) : ctm, even_odd, bw, bh, fill_mask, false, nthreads);
        }
    }

    if (layer) {
        const pat_quad_ctx q = { .dst = dst, .alpha = (float)alpha, .bm = bm, .smask = smask, .fill_mask = fill_mask, .box = { box[0], box[1], box[2], box[3] } };
        pgb_surface_mark_dirty(dst, box[0], box[1], box[2], box[3]);
        const bool put = pat_layer_put(layer, &q, page[0], page[1], col, nthreads);
        free(fill_mask);
        return put ? 0 : -1;
    }
    const int cur_pat = start.pat;
    const pgb_mat cur_d2p = start.d2p;
    const double cur_px = start.px;

    bool pat_opaque = dag.pats[cur_pat].is_opaque;
    bool fast_opaque = (pat_opaque && bm == PGB_BM_NORMAL && alpha >= 0.999 && !dst->clip && !smask && !fill_mask);
    pgb_surface_mark_dirty(dst, box[0], box[1], box[2], box[3]);

    /* Exact Finite Lattice Quotient Z^2 / Lambda (only when pattern is fully opaque and unmasked) */
    bool used_quotient = false;
    if (fast_opaque) {
        pgb_mat cur_p2d;
        const pat_node *pn_cur = &dag.pats[cur_pat];
        if (pn_cur->xstep > 0.0 && pn_cur->ystep > 0.0 && pgb_mat_invert(cur_d2p, &cur_p2d)) {
            double vxx = cur_p2d.a * pn_cur->xstep, vxy = cur_p2d.b * pn_cur->xstep;
            double vyx = cur_p2d.c * pn_cur->ystep, vyy = cur_p2d.d * pn_cur->ystep;
            if (fabs(vxy) < 1e-6 && fabs(vyx) < 1e-6) {
                double ax = fabs(vxx), ay = fabs(vyy);
                int nx = (int)llround(ax), ny = (int)llround(ay);
                if (nx >= 4 && ny >= 4 && nx <= 512 && ny <= 512 &&
                    (size_t)nx * (size_t)ny <= 65536u &&
                    (nx < dst->w || ny < dst->h) &&
                    fabs(ax - (double)nx) < 1e-5 && fabs(ay - (double)ny) < 1e-5) {
                    uint8_t *cell_rgba = (uint8_t *)malloc((size_t)nx * (size_t)ny * 4u);
                    if (cell_rgba) {
                        pgb_surface cell_surf = { .w = nx, .h = ny, .rgba = cell_rgba };
                        pat_quad_ctx cctx = { &dag, cur_pat, cur_d2p, cur_px, &cell_surf,
                                              1.0f, PGB_BM_NORMAL, NULL, NULL, { 0, 0, nx, ny }, true, NULL };
                        int ctasks = pat_strips(&cctx);
                        if (ctasks > 1 && nthreads > 1) {
                            pgb_parallel_for(ctasks, nthreads, pat_quad_strip_task, &cctx);
                        } else {
                            for (int i = 0; i < ctasks; i++) pat_quad_strip_task(i, 0, &cctx);
                        }
                        int rep_bh = 64;
                        int rep_tasks = (dst->h + rep_bh - 1) / rep_bh;
                        pat_tile_rep_ctx rctx = { cell_rgba, nx, ny, dst->rgba, dst->w, dst->h, rep_bh };
                        if (rep_tasks > 1 && nthreads > 1) {
                            pgb_parallel_for(rep_tasks, nthreads, pat_tile_rep_task, &rctx);
                        } else {
                            for (int i = 0; i < rep_tasks; i++) pat_tile_rep_task(i, 0, &rctx);
                        }
                        free(cell_rgba);
                        used_quotient = true;
                    }
                }
            }
        }
    }

    if (!used_quotient) {
        pat_quad_ctx qctx = { &dag, cur_pat, cur_d2p, cur_px, dst, (float)alpha, bm, smask, fill_mask,
                              { box[0], box[1], box[2], box[3] }, fast_opaque, NULL };
        pgb_parallel_for_work(pat_strips(&qctx), nthreads, (uint64_t)(box[2] - box[0]) * (uint64_t)(box[3] - box[1]) * 200u, pat_quad_strip_task, &qctx);
    }

    free(fill_mask);
    pat_dag_free(&dag);
    return 0;
}
