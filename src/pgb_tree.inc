/* ============================================================================
 * Groups that only lay other groups, as trees of layers (see pgb_points.inc)
 * ============================================================================ */
enum {
    TREE_NODES = 256, TREE_LAYERS = 4096, TREE_DEPTH = 28,
    TREE_SIDE = 16,           /* points of a pixel, along each side */
    TREE_FINEST = 4096,       /* points of a drawing, at most along each side, and those of any, if it is asked for as many */
    TREE_DRAWN = 1024,
    TREE_KEPT = 72 << 20,     /* points kept, all together: 288 MiB */
    TREE_SMALL = 4 << 20,
    TREE_COST = 1200000000    /* points blended, read or drawn: about half a second of four threads */
};
/* How much edge the drawings of a tree have to have for each pixel, once laid all the times they are, for it to matter
 * that they are blended before they are averaged: with less, few pixels hold parts of two of them */
#define TREE_EDGES 0.05
/* The part of the points of a drawing with an edge between them and the next, at most, for it to be read between its points */
#define TREE_CLEAR 0.05

typedef struct tree_node {
    int num;                  /* the object */
    double box[4];
    double across, up;        /* points along each side of it, where it is seen largest */
    double seen;              /* points of it that the ones above ask for */
    double edges;             /* pixels around it, all the times it is laid */
    double holds;             /* how much edge there is in it, for each unit of that around it */
    bool draws;               /* it is not made of layers: it is drawn, and its points kept */
    int cap;
} tree_node;

struct layer_tree {
    pgb_doc *doc;
    pgb_pt_tree t;
    tree_node *of;
    int nthreads, layers, n_open, open[TREE_DEPTH];
    pgb_pt_node *now;         /* the one whose layers are being found */
    tree_node *now_of;
    pgb_mask_ref **masks;     /* kept until the end */
    int n_masks, cap_masks;
    bool ok, bends;           /* whether anything in it is not linear */
    bool clear;               /* few points are at an edge: they are read between them */
    bool plain;               /* what `now` holds are layers, so far */
};

/* Only q, Q, cm, gs and Do, with their operands */
static bool text_only_lays(const uint8_t *p, size_t n) {
    const uint8_t *const end = p + n;
    bool lays = false;
    while (p < end) {
        if (*p <= ' ') { p++; continue; }
        if (*p == '%') { while (p < end && *p != '\n' && *p != '\r') p++; continue; }
        const uint8_t *const s = p;
        if (*p == '/') {
            for (p++; p < end && *p > ' ' && !strchr("()<>[]{}/%", *p); p++) {}
            continue;
        }
        while (p < end && *p > ' ' && !strchr("()<>[]{}/%", *p)) p++;
        if (p == s) return false;
        if ((*s >= '0' && *s <= '9') || *s == '-' || *s == '+' || *s == '.') continue;
        const size_t len = (size_t)(p - s);
        const bool known = (len == 1 && (*s == 'q' || *s == 'Q')) ||
                           (len == 2 && (!memcmp(s, "cm", 2) || !memcmp(s, "gs", 2) || !memcmp(s, "Do", 2)));
        if (!known) return false;
        lays |= len == 2 && *s == 'D';
    }
    return lays;
}

static bool tree_group_fits(pgb_doc *doc, const pgb_obj *form) {
    bool own = false;
    pgb_obj *grp = pgb_resolve(doc, pgb_dict_get(form, "Group"), &own);
    bool fits = grp && grp->type == PGB_OBJ_DICT;
    if (fits) {
        const pgb_obj *k = pgb_dict_val(doc, grp, "K"), *i = pgb_dict_val(doc, grp, "I");
        const bool alone = i && i->type == PGB_OBJ_BOOL && i->u.b;
        fits = !(k && k->type == PGB_OBJ_BOOL && k->u.b) && (alone || !form_may_use_backdrop(doc, form));
        pgb_cs *space = fits && alone ? pgb_cs_load(doc, NULL, pgb_dict_get(grp, "CS")) : NULL;
        if (space && pgb_cs_components(space) == 1 && pgb_cs_get_kind(space) != PGB_CS_INDEXED) fits = false;
        pgb_cs_free(doc, space);
    }
    if (own) pgb_obj_free(grp);
    return fits;
}

/* The unit square is the box of the form, with y down as in its points */
static pgb_mat tree_from_unit(const double box[4]) {
    return (pgb_mat){ box[2] - box[0], 0.0, 0.0, box[1] - box[3], box[0], box[3] };
}

/* The node of a form, with those it needs before it. -1 if this is not for a tree */
static int tree_node_of(layer_tree *b, int num, const pgb_obj *form, int depth) {
    for (int i = 0; i < b->t.n; i++) if (b->of[i].num == num) return i;
    for (int i = 0; i < b->n_open; i++) if (b->open[i] == num) return -1;
    if (num <= 0 || depth >= TREE_DEPTH - 1 || !tree_group_fits(b->doc, form)) return -1;
    tree_node me = { .num = num };
    pgb_pt_node g = { 0 };
    pgb_mat fmat;
    parse_form_bbox_matrix(b->doc, form, me.box, &fmat);
    if (!(me.box[2] - me.box[0] > 1e-9) || !(me.box[3] - me.box[1] > 1e-9)) return -1;
    b->open[b->n_open++] = num;

    uint8_t *code = NULL;
    size_t len = 0;
    me.draws = form->u.stm.data_len > 65536 || pgb_decode_stream(b->doc, form, b->nthreads, &code, &len) != 0 ||
               len > 262144 || !text_only_lays(code, len);
    if (!me.draws) {
        pgb_pt_node *const was = b->now;
        tree_node *const was_of = b->now_of;
        const bool was_plain = b->plain;
        const int layers = b->layers;
        b->now = &g; b->now_of = &me;
        b->plain = true;
        bool own = false;
        pgb_obj *res = form_resources(b->doc, form, &own);
        pgb_surface none = { .w = b->t.mw, .h = b->t.mh };
        const pgb_mat unit = tree_from_unit(me.box);
        pgb_mat in;
        render_ctx sub;
        memset(&sub, 0, sizeof(sub));
        gs_stack_init(&sub);
        sub.doc = b->doc; sub.surf = &none; sub.resources = res;
        sub.nthreads = b->nthreads; sub.depth = depth + 1;
        sub.tree = b;
        if (pgb_mat_invert(unit, &in)) {
            sub.page_to_dev = pgb_mat_mul(in, (pgb_mat){ b->t.mw, 0.0, 0.0, b->t.mh, 0.0, 0.0 });
            form_inherits(&sub, NULL, sub.page_to_dev, sub.page_to_dev);
            pgb_path_init(&sub.path);
            pgb_path_init(&sub.text_clip_path);
            exec_content_bytes(&sub, code, len, true);
            exec_content_end(&sub);
            free_ir_pool(&sub);
            clear_cached_font(&sub);
            pgb_path_free(&sub.path);
            pgb_path_free(&sub.text_clip_path);
        } else {
            b->plain = false;
        }
        gs_stack_free(&sub);
        mask_ref_release(sub.clip_ref);
        if (own) pgb_obj_free(res);
        me.draws = !b->plain;
        if (me.draws) {
            b->layers = layers;
            free(g.layers);
            memset(&g, 0, sizeof(g));
        }
        b->now = was; b->now_of = was_of;
        b->plain = was_plain;
    }
    free(code);
    b->n_open--;
    if (!b->ok || b->t.n >= TREE_NODES) {
        b->ok = false;
        free(g.layers);
        return -1;
    }
    b->t.nodes[b->t.n] = g;
    b->of[b->t.n] = me;
    return b->t.n++;
}

/* A Do within a group that may only have layers */
static void tree_take_layer(render_ctx *rc, int num, const pgb_obj *form) {
    layer_tree *const b = rc->tree;
    if (!b->ok || !b->plain) return;
    gs_state *const g = &rc->stk[rc->sp];
    bool own = true;
    pgb_mat fmat, in;
    double box[4];
    parse_form_bbox_matrix(b->doc, form, box, &fmat);
    const pgb_mat to_form = pgb_mat_mul(tree_from_unit(box), fmat);
    const pgb_mat to_here = pgb_mat_mul(pgb_mat_mul(to_form, g->ctm), (pgb_mat){ 1.0 / b->t.mw, 0.0, 0.0, 1.0 / b->t.mh, 0.0, 0.0 });
    if (form_look(b->doc, rc, &own) || !own || pgb_dict_get(form, "OC")) { b->plain = false; return; }
    if (!pgb_mat_invert(to_here, &in)) return; /* it has no area */
    const int id = tree_node_of(b, num, form, rc->depth);
    if (id < 0) { b->plain = false; return; }
    if (g->ca <= 0.0f) return;
    pgb_pt_node *const n = b->now;
    if (++b->layers > TREE_LAYERS) { b->ok = false; return; }
    if (n->n == b->now_of->cap) {
        const int cap = n->n ? n->n * 2 : 8;
        pgb_pt_layer *more = (pgb_pt_layer *)realloc(n->layers, (size_t)cap * sizeof(*more));
        if (!more) { b->ok = false; return; }
        n->layers = more;
        b->now_of->cap = cap;
    }
    if (g->smask_ref) {
        if (b->n_masks == b->cap_masks) {
            const int cap = b->cap_masks ? b->cap_masks * 2 : 8;
            pgb_mask_ref **more = (pgb_mask_ref **)realloc(b->masks, (size_t)cap * sizeof(*more));
            if (!more) { b->ok = false; return; }
            b->masks = more;
            b->cap_masks = cap;
        }
        b->masks[b->n_masks++] = mask_ref_retain(g->smask_ref);
    }
    n->layers[n->n++] = (pgb_pt_layer){ id, (int)(pgb_clampd(g->ca, 0.0, 1.0) * 32767.0 + 0.5), in, g->bm, g->smask };
    b->bends |= g->bm != PGB_BM_NORMAL || g->smask;
}

/* How many points of each node are needed for `side` to a pixel, which of them are kept, and what it all costs */
static double tree_plan(layer_tree *b, int root, pgb_mat to_px, double w, double h, int side) {
    pgb_pt_tree *const t = &b->t;
    for (int i = 0; i <= root; i++) b->of[i].across = b->of[i].up = b->of[i].seen = b->of[i].edges = 0.0;
    tree_node *const top = &b->of[root];
    const double wide = hypot(to_px.a, to_px.b), high = hypot(to_px.c, to_px.d);
    top->across = wide * side;
    top->up = high * side;
    top->seen = fmin(fabs(to_px.a * to_px.d - to_px.b * to_px.c), w * h) * side * side;
    top->edges = 2.0 * (wide + high);
    double cost = 0.0, room = TREE_KEPT;
    for (int i = 0; i <= root; i++) {
        double sum = 0.0;
        for (int k = 0; k < t->nodes[i].n; k++) {
            const pgb_pt_layer *const l = &t->nodes[i].layers[k];
            pgb_mat m;
            if (pgb_mat_invert(l->m, &m)) sum += b->of[l->node].holds * (hypot(m.a, m.b) + hypot(m.c, m.d)) * 0.5;
        }
        b->of[i].holds = b->of[i].draws ? 1.0 : sum;
    }
    for (int i = root; i >= 0; i--) {
        tree_node *const of = &b->of[i];
        pgb_pt_node *const g = &t->nodes[i];
        g->w = g->h = 0;
        if (of->seen <= 0.0 || of->across <= 0.0 || of->up <= 0.0) continue;
        /* Even where it is seen smaller than a pixel, all of it is in the mean: as many points as it is asked for */
        const double most = of->draws ? TREE_DRAWN * TREE_DRAWN : 4096.0 * side * side;
        double f = fmax(1.0, sqrt(fmin(of->seen, most) / (of->across * of->up)));
        if (of->draws) f = fmin(f, TREE_FINEST / fmax(of->across, of->up));
        const double gw = pgb_clampd(ceil(of->across * f), 1.0, 65536.0), gh = pgb_clampd(ceil(of->up * f), 1.0, 65536.0);
        /* A large one is only worth keeping if it is read many times */
        if (of->draws || (i != root && gw * gh < of->seen * (gw * gh < TREE_SMALL ? 1.5 : 0.35) && gw * gh <= room / 2.0)) {
            g->w = (int)gw; g->h = (int)gh;
            g->smooth = b->clear && g->w > 1 && g->h > 1 && 2.0 * (gw + gh) * of->holds < TREE_CLEAR * gw * gh;
            room -= gw * gh;
            if (room < 0.0) return 1e30;
        }
        const double at = g->w ? gw * gh : of->seen, aw = g->w ? gw : of->across, ah = g->w ? gh : of->up;
        if (g->w) cost += of->seen + (of->draws ? 4.0 * at : 0.0);
        for (int k = 0; k < g->n; k++) {
            pgb_mat m;
            if (!pgb_mat_invert(g->layers[k].m, &m)) continue;
            tree_node *const c = &b->of[g->layers[k].node];
            const double part = fmin(1.0, fabs(m.a * m.d - m.b * m.c));
            const double cw = hypot(m.a * aw, m.b * ah), ch = hypot(m.c * aw, m.d * ah);
            c->across = fmax(c->across, cw);
            c->up = fmax(c->up, ch);
            c->seen += at * part;
            c->edges += of->edges * (cw + ch) / (aw + ah);
            cost += at * part;
        }
    }
    return cost;
}

/* Edge of what the tree draws, for each pixel it covers */
static double tree_edges(const layer_tree *b, int root, int side) {
    double sum = 0.0;
    for (int i = 0; i < root; i++) if (b->of[i].draws) sum += b->of[i].edges;
    return sum * side * side / fmax(b->of[root].seen, 1.0);
}

/* Draws a form on points of its own */
static bool tree_draw_node(layer_tree *b, int i, int depth) {
    pgb_pt_node *const g = &b->t.nodes[i];
    const tree_node *const of = &b->of[i];
    pgb_obj *form = pgb_load_obj(b->doc, of->num);
    pgb_surface s = pgb_surface_create(g->w, g->h, 0);
    pgb_mat fmat, back, unit;
    double box[4];
    bool ok = form && form->type == PGB_OBJ_STREAM && s.rgba;
    if (ok) {
        parse_form_bbox_matrix(b->doc, form, box, &fmat);
        ok = pgb_mat_invert(fmat, &back) && pgb_mat_invert(tree_from_unit(of->box), &unit);
    }
    if (ok) {
        const pgb_mat m = pgb_mat_mul(back, pgb_mat_mul(unit, (pgb_mat){ g->w, 0.0, 0.0, g->h, 0.0, 0.0 }));
        ok = render_form_xobject_ex(b->doc, of->num, form, m, &s, NULL, 1.0, PGB_BM_NORMAL, NULL, b->nthreads, depth, true, NULL) == 0;
    }
    if (form) pgb_obj_free(form);
    if (!ok) { pgb_surface_free(&s); return false; }
    uint32_t *const rows = (uint32_t *)(void *)s.rgba;
    s.rgba = NULL;
    pgb_surface_free(&s);
    return pgb_points_take(g, rows, b->nthreads);
}

/* Draws a group whose layers are groups that lay groups in turn, where blends or masks see what each has. What is seen of it,
 * w x h pixels, goes to dst in 16 bits. False if it is not such a group, if it would come out the same with its layers
 * averaged one by one, or if it would cost too much */
static bool draw_as_tree(pgb_doc *doc, int num, const pgb_obj *form, pgb_mat to_px, int w, int h, uint16_t *dst, int nthreads, int depth) {
    const double left = 2.0 * TREE_COST - (double)doc->tree_work;
    if (doc->tree_open || num <= 0 || left < 0.0) return false;
    layer_tree b = { .doc = doc, .nthreads = nthreads, .ok = true };
    double box[4];
    pgb_mat fmat, px_to_unit;
    parse_form_bbox_matrix(doc, form, box, &fmat);
    const double bw = box[2] - box[0], bh = box[3] - box[1];
    const pgb_mat unit_to_px = pgb_mat_mul(tree_from_unit(box), to_px);
    if (!(bw > 1e-9 && bh > 1e-9) || !pgb_mat_invert(unit_to_px, &px_to_unit)) return false;
    /* The masks take a few points of a pixel */
    int mask = 64;
    while (mask < TREE_DRAWN && mask < 4 * PGB_MAX(w, h)) mask *= 2;
    b.t.mw = (int)fmax(1.0, ceil(mask * fmin(1.0, bw / bh)));
    b.t.mh = (int)fmax(1.0, ceil(mask * fmin(1.0, bh / bw)));
    b.t.nodes = (pgb_pt_node *)calloc(TREE_NODES, sizeof(*b.t.nodes));
    b.of = (tree_node *)calloc(TREE_NODES, sizeof(*b.of));
    doc->tree_open = true;
    const int root = b.t.nodes && b.of ? tree_node_of(&b, num, form, depth) : -1;
    bool ok = root >= 0 && b.ok && b.bends && !b.of[root].draws, nests = false;
    for (int k = 0; ok && k < b.t.nodes[root].n; k++) nests |= !b.of[b.t.nodes[root].layers[k].node].draws;
    if (ok && nests) {
        int side = TREE_SIDE;
        double cost = tree_plan(&b, root, unit_to_px, w, h, side);
        const double edges = tree_edges(&b, root, side);
        const bool matters = edges >= TREE_EDGES;
        while (matters && side > 4 && !(cost < fmin(left, TREE_COST))) cost = tree_plan(&b, root, unit_to_px, w, h, side -= 4);
        ok = matters && cost < fmin(left, TREE_COST);
        /* Read between its points, three for each four come out nearer */
        b.clear = ok && edges < TREE_CLEAR * side;
        if (b.clear) cost = tree_plan(&b, root, unit_to_px, w, h, side = side * 3 / 4);
        if (ok) doc->tree_work += (uint64_t)cost;
        for (int i = 0; ok && i < root; i++) {
            pgb_pt_node *const g = &b.t.nodes[i];
            if (g->w) ok = b.of[i].draws ? tree_draw_node(&b, i, depth + 1) : pgb_points_keep(&b.t, g, g->w, g->h, nthreads);
        }
        if (ok) pgb_points_draw(&b.t, &b.t.nodes[root], px_to_unit, dst, w, h, side, nthreads);
    } else {
        ok = false;
    }
    doc->tree_open = false;
    for (int i = 0; i < b.n_masks; i++) mask_ref_release(b.masks[i]);
    for (int i = 0; b.t.nodes && i < b.t.n; i++) { free(b.t.nodes[i].layers); free(b.t.nodes[i].tex); }
    free(b.masks);
    free(b.t.nodes);
    free(b.of);
    return ok;
}
