#include "pgb_internal.h"

/* ============================================================================
 * Content Stream Interpreter, Form XObject Cache, Type 1/2/3 Shadings,
 * and Streaming Parallel-Inflate SIMD Box-Filter Giant Image Downsampler.
 * ============================================================================ */

/* Refcounted Copy-on-Write 8-bit mask buffer (eliminates eager W*H malloc+memcpy on q/Q!) */
typedef struct pgb_mask_ref {
    uint32_t refs;
    uint8_t data[];
} pgb_mask_ref;

static inline pgb_mask_ref *mask_ref_alloc(size_t n) {
    pgb_mask_ref *m = (pgb_mask_ref *)malloc(sizeof(pgb_mask_ref) + n);
    if (m) m->refs = 1;
    return m;
}

static inline pgb_mask_ref *mask_ref_retain(pgb_mask_ref *m) {
    if (m) m->refs++;
    return m;
}

static inline void mask_ref_release(pgb_mask_ref *m) {
    if (m && --m->refs == 0) free(m);
}

static inline bool mask_ref_ensure_unique(pgb_mask_ref **mp, size_t n) {
    if (!*mp) {
        *mp = mask_ref_alloc(n);
        return (*mp != NULL);
    }
    if ((*mp)->refs > 1) {
        pgb_mask_ref *copy = mask_ref_alloc(n);
        if (!copy) return false;
        memcpy(copy->data, (*mp)->data, n);
        (*mp)->refs--;
        *mp = copy;
    }
    return true;
}

/* ============================================================================
 * ISO 32000-1 §11.3.5 Complete Float Blend Modes & Theorem 6 (F, A, R) Group Plane
 * ============================================================================ */
static inline float bm_lum(float r, float g, float b) {
    return 0.3f * r + 0.59f * g + 0.11f * b;
}

static inline void bm_clip_color(float *r, float *g, float *b) {
    float l = bm_lum(*r, *g, *b);
    float n = fminf(*r, fminf(*g, *b));
    float x = fmaxf(*r, fmaxf(*g, *b));
    if (n < 0.0f && l > n) {
        float t = l / (l - n);
        *r = l + (*r - l) * t;
        *g = l + (*g - l) * t;
        *b = l + (*b - l) * t;
    }
    if (x > 1.0f && x > l) {
        float t = (1.0f - l) / (x - l);
        *r = l + (*r - l) * t;
        *g = l + (*g - l) * t;
        *b = l + (*b - l) * t;
    }
}

static inline void bm_set_lum(float *r, float *g, float *b, float l) {
    float d = l - bm_lum(*r, *g, *b);
    *r += d; *g += d; *b += d;
    bm_clip_color(r, g, b);
}

static inline float bm_sat(float r, float g, float b) {
    return fmaxf(r, fmaxf(g, b)) - fminf(r, fminf(g, b));
}

static inline void bm_set_sat(float *r, float *g, float *b, float s) {
    float *c[3] = { r, g, b };
    if (*c[0] > *c[1]) { float *t = c[0]; c[0] = c[1]; c[1] = t; }
    if (*c[1] > *c[2]) { float *t = c[1]; c[1] = c[2]; c[2] = t; }
    if (*c[0] > *c[1]) { float *t = c[0]; c[0] = c[1]; c[1] = t; }
    if (*c[2] > *c[0]) {
        *c[1] = ((*c[1] - *c[0]) * s) / (*c[2] - *c[0]);
        *c[2] = s;
    } else {
        *c[1] = 0.0f;
        *c[2] = 0.0f;
    }
    *c[0] = 0.0f;
}

static inline float bm_sep(pgb_blend_mode bm, float cb, float cs) {
    switch (bm) {
    case PGB_BM_MULTIPLY: return cb * cs;
    case PGB_BM_SCREEN:   return cb + cs - cb * cs;
    case PGB_BM_OVERLAY:  return (cb <= 0.5f) ? (2.0f * cb * cs) : (1.0f - 2.0f * (1.0f - cb) * (1.0f - cs));
    case PGB_BM_DARKEN:   return cb < cs ? cb : cs;
    case PGB_BM_LIGHTEN:  return cb > cs ? cb : cs;
    case PGB_BM_COLOR_DODGE:
        if (cb <= 0.0f) return 0.0f;
        if (cs >= 1.0f) return 1.0f;
        return fminf(1.0f, cb / (1.0f - cs));
    case PGB_BM_COLOR_BURN:
        if (cb >= 1.0f) return 1.0f;
        if (cs <= 0.0f) return 0.0f;
        return 1.0f - fminf(1.0f, (1.0f - cb) / cs);
    case PGB_BM_HARD_LIGHT:
        return (cs <= 0.5f) ? (2.0f * cb * cs) : (1.0f - 2.0f * (1.0f - cb) * (1.0f - cs));
    case PGB_BM_SOFT_LIGHT:
        if (cs <= 0.5f) {
            return cb - (1.0f - 2.0f * cs) * cb * (1.0f - cb);
        } else {
            float d = (cb <= 0.25f) ? (((16.0f * cb - 12.0f) * cb + 4.0f) * cb) : sqrtf(cb);
            return cb + (2.0f * cs - 1.0f) * (d - cb);
        }
    case PGB_BM_DIFFERENCE: return fabsf(cb - cs);
    case PGB_BM_EXCLUSION:  return cb + cs - 2.0f * cb * cs;
    default: return cs;
    }
}

static inline void pgb_blend_rgb_f(pgb_blend_mode bm,
                                   float br, float bg, float bb,
                                   float sr, float sg, float sb,
                                   float *or_, float *og_, float *ob_) {
    if (bm == PGB_BM_NORMAL) {
        *or_ = sr; *og_ = sg; *ob_ = sb;
        return;
    }
    if (bm == PGB_BM_HUE) {
        float r = sr, g = sg, b = sb;
        bm_set_sat(&r, &g, &b, bm_sat(br, bg, bb));
        bm_set_lum(&r, &g, &b, bm_lum(br, bg, bb));
        *or_ = r; *og_ = g; *ob_ = b;
        return;
    }
    if (bm == PGB_BM_SATURATION) {
        float r = br, g = bg, b = bb;
        bm_set_sat(&r, &g, &b, bm_sat(sr, sg, sb));
        bm_set_lum(&r, &g, &b, bm_lum(br, bg, bb));
        *or_ = r; *og_ = g; *ob_ = b;
        return;
    }
    if (bm == PGB_BM_COLOR) {
        float r = sr, g = sg, b = sb;
        bm_set_lum(&r, &g, &b, bm_lum(br, bg, bb));
        *or_ = r; *og_ = g; *ob_ = b;
        return;
    }
    if (bm == PGB_BM_LUMINOSITY) {
        float r = br, g = bg, b = bb;
        bm_set_lum(&r, &g, &b, bm_lum(sr, sg, sb));
        *or_ = r; *og_ = g; *ob_ = b;
        return;
    }
    *or_ = bm_sep(bm, br, sr);
    *og_ = bm_sep(bm, bg, sg);
    *ob_ = bm_sep(bm, bb, sb);
}

/* Parametric (F, A, R) Transparency Group Plane (ISO 32000-1 §11.4.5-6 / Theorem 6) */
typedef struct pgb_group_plane {
    int x0, y0, w, h;
    bool isolated;
    bool knockout;
    float *P0;      /* 3*w*h premultiplied initial backdrop RGB */
    float *alpha0;  /* w*h initial backdrop alpha */
    float *R;       /* 3*w*h premultiplied group result RGB */
    float *A;       /* w*h group alpha */
    float *F;       /* w*h group shape */
} pgb_group_plane;

static pgb_group_plane *group_plane_create(int x0, int y0, int w, int h,
                                           bool isolated, bool knockout,
                                           const pgb_surface *parent_dst,
                                           const pgb_group_plane *parent_grp) {
    if (w <= 0 || h <= 0) return NULL;
    size_t npx = (size_t)w * (size_t)h;
    pgb_group_plane *gp = (pgb_group_plane *)calloc(1, sizeof(pgb_group_plane));
    if (!gp) return NULL;
    gp->x0 = x0; gp->y0 = y0; gp->w = w; gp->h = h;
    gp->isolated = isolated;
    gp->knockout = knockout;
    gp->P0 = (float *)calloc(npx * 3u, sizeof(float));
    gp->alpha0 = (float *)calloc(npx, sizeof(float));
    gp->R = (float *)calloc(npx * 3u, sizeof(float));
    gp->A = (float *)calloc(npx, sizeof(float));
    gp->F = (float *)calloc(npx, sizeof(float));
    if (!gp->P0 || !gp->alpha0 || !gp->R || !gp->A || !gp->F) {
        free(gp->P0); free(gp->alpha0); free(gp->R); free(gp->A); free(gp->F);
        free(gp);
        return NULL;
    }
    if (!isolated) {
        if (parent_grp) {
            for (int y = 0; y < h; y++) {
                int py = y0 + y - parent_grp->y0;
                if (py < 0 || py >= parent_grp->h) continue;
                for (int x = 0; x < w; x++) {
                    int px = x0 + x - parent_grp->x0;
                    if (px < 0 || px >= parent_grp->w) continue;
                    size_t si = (size_t)py * (size_t)parent_grp->w + (size_t)px;
                    size_t di = (size_t)y * (size_t)w + (size_t)x;
                    float a_b, p_r, p_g, p_b;
                    if (parent_grp->knockout) {
                        a_b = parent_grp->alpha0[si];
                        p_r = parent_grp->P0[si * 3 + 0];
                        p_g = parent_grp->P0[si * 3 + 1];
                        p_b = parent_grp->P0[si * 3 + 2];
                    } else {
                        float invA = 1.0f - parent_grp->A[si];
                        a_b = parent_grp->A[si] + invA * parent_grp->alpha0[si];
                        p_r = parent_grp->R[si * 3 + 0] + invA * parent_grp->P0[si * 3 + 0];
                        p_g = parent_grp->R[si * 3 + 1] + invA * parent_grp->P0[si * 3 + 1];
                        p_b = parent_grp->R[si * 3 + 2] + invA * parent_grp->P0[si * 3 + 2];
                    }
                    gp->alpha0[di] = a_b;
                    gp->P0[di * 3 + 0] = p_r;
                    gp->P0[di * 3 + 1] = p_g;
                    gp->P0[di * 3 + 2] = p_b;
                }
            }
        } else if (parent_dst && parent_dst->rgba) {
            for (int y = 0; y < h; y++) {
                int dy = y0 + y;
                if (dy < 0 || dy >= parent_dst->h) continue;
                const uint8_t *srow = parent_dst->rgba + (size_t)dy * (size_t)parent_dst->w * 4u;
                for (int x = 0; x < w; x++) {
                    int dx = x0 + x;
                    if (dx < 0 || dx >= parent_dst->w) continue;
                    size_t di = (size_t)y * (size_t)w + (size_t)x;
                    const uint8_t *sp = srow + (size_t)dx * 4u;
                    gp->P0[di * 3 + 0] = (float)sp[0] * (1.0f / 255.0f);
                    gp->P0[di * 3 + 1] = (float)sp[1] * (1.0f / 255.0f);
                    gp->P0[di * 3 + 2] = (float)sp[2] * (1.0f / 255.0f);
                    gp->alpha0[di]     = (float)sp[3] * (1.0f / 255.0f);
                }
            }
        }
    }
    return gp;
}

static void group_plane_free(pgb_group_plane *gp) {
    if (!gp) return;
    free(gp->P0); free(gp->alpha0); free(gp->R); free(gp->A); free(gp->F);
    free(gp);
}

/* Commit an atomic object (rendered into obj_surf at alpha=1, BM_NORMAL, no smask) into gp.
 * If const_rgb is true, uses (cr, cg, cb) as unpremultiplied C_s and obj_surf alpha as shape f_j.
 * Otherwise extracts C_s = premul / a_j and f_j = a_j from obj_surf. */
static void group_commit_object(pgb_group_plane *gp, const pgb_surface *obj_surf,
                                bool const_rgb, float cr, float cg, float cb,
                                float q_const, pgb_blend_mode bm, const uint8_t *smask) {
    if (!gp || !obj_surf || !obj_surf->rgba) return;
    size_t npx = (size_t)gp->w * (size_t)gp->h;
    bool ko = gp->knockout;
    for (size_t i = 0; i < npx; i++) {
        uint8_t oa = obj_surf->rgba[i * 4u + 3u];
        if (oa == 0) continue;
        float f = (float)oa * (1.0f / 255.0f);
        float sr, sg, sb;
        if (const_rgb) {
            sr = cr; sg = cg; sb = cb;
        } else {
            float inv = 1.0f / (float)oa;
            sr = pgb_clampf((float)obj_surf->rgba[i * 4u + 0u] * inv, 0.0f, 1.0f);
            sg = pgb_clampf((float)obj_surf->rgba[i * 4u + 1u] * inv, 0.0f, 1.0f);
            sb = pgb_clampf((float)obj_surf->rgba[i * 4u + 2u] * inv, 0.0f, 1.0f);
        }
        float q = q_const;
        if (smask) q *= (float)smask[i] * (1.0f / 255.0f);
        float a = f * q;

        float cur_F = gp->F[i];
        float cur_A = gp->A[i];
        float cur_Rr = gp->R[i * 3u + 0u];
        float cur_Rg = gp->R[i * 3u + 1u];
        float cur_Rb = gp->R[i * 3u + 2u];

        float A_b, R_br, R_bg, R_bb, alpha_b, P_br, P_bg, P_bb;
        if (ko) {
            A_b = 0.0f; R_br = R_bg = R_bb = 0.0f;
            alpha_b = gp->alpha0[i];
            P_br = gp->P0[i * 3u + 0u];
            P_bg = gp->P0[i * 3u + 1u];
            P_bb = gp->P0[i * 3u + 2u];
        } else {
            A_b = cur_A; R_br = cur_Rr; R_bg = cur_Rg; R_bb = cur_Rb;
            float invA = 1.0f - cur_A;
            alpha_b = cur_A + invA * gp->alpha0[i];
            P_br = cur_Rr + invA * gp->P0[i * 3u + 0u];
            P_bg = cur_Rg + invA * gp->P0[i * 3u + 1u];
            P_bb = cur_Rb + invA * gp->P0[i * 3u + 2u];
        }

        float hr = sr, hg = sg, hb = sb;
        if (a > 0.0f && alpha_b > 1e-6f && bm != PGB_BM_NORMAL) {
            float inv_ab = 1.0f / alpha_b;
            float b_r = pgb_clampf(P_br * inv_ab, 0.0f, 1.0f);
            float b_g = pgb_clampf(P_bg * inv_ab, 0.0f, 1.0f);
            float b_b = pgb_clampf(P_bb * inv_ab, 0.0f, 1.0f);
            float blr, blg, blb;
            pgb_blend_rgb_f(bm, b_r, b_g, b_b, sr, sg, sb, &blr, &blg, &blb);
            float inv_a_b = 1.0f - alpha_b;
            hr = inv_a_b * sr + alpha_b * blr;
            hg = inv_a_b * sg + alpha_b * blg;
            hb = inv_a_b * sb + alpha_b * blb;
        }

        float inv_f = 1.0f - f;
        float f_m_a = f - a;
        gp->F[i] = f + inv_f * cur_F;
        gp->A[i] = inv_f * cur_A + f_m_a * A_b + a;
        gp->R[i * 3u + 0u] = inv_f * cur_Rr + f_m_a * R_br + a * hr;
        gp->R[i * 3u + 1u] = inv_f * cur_Rg + f_m_a * R_bg + a * hg;
        gp->R[i * 3u + 2u] = inv_f * cur_Rb + f_m_a * R_bb + a * hb;
    }
}

/* Composite completed group plane back onto parent destination surface or enclosing group plane. */
static void group_plane_composite_exit(const pgb_group_plane *gp, pgb_surface *dst,
                                       pgb_group_plane *parent_grp,
                                       float grp_alpha, pgb_blend_mode grp_bm,
                                       const uint8_t *smask) {
    if (!gp) return;
    if (parent_grp) {
        /* Nested group -> fold (F, A, R) into enclosing group plane via Theorem 6 recurrence */
        bool ko = parent_grp->knockout;
        for (int y = 0; y < gp->h; y++) {
            int py = gp->y0 + y - parent_grp->y0;
            if (py < 0 || py >= parent_grp->h) continue;
            for (int x = 0; x < gp->w; x++) {
                int px = gp->x0 + x - parent_grp->x0;
                if (px < 0 || px >= parent_grp->w) continue;
                size_t si = (size_t)y * (size_t)gp->w + (size_t)x;
                float fg = gp->F[si];
                float ag = gp->A[si];
                if (fg <= 1e-6f && ag <= 1e-6f) continue;
                size_t di = (size_t)py * (size_t)parent_grp->w + (size_t)px;
                float clip_v = (dst && dst->clip) ? ((float)dst->clip[(size_t)(gp->y0 + y) * (size_t)dst->w + (size_t)(gp->x0 + x)] * (1.0f / 255.0f)) : 1.0f;
                float q = grp_alpha;
                if (smask && dst) q *= (float)smask[(size_t)(gp->y0 + y) * (size_t)dst->w + (size_t)(gp->x0 + x)] * (1.0f / 255.0f);
                float f = fg * clip_v;
                float a = ag * clip_v * q;
                float sr = (ag > 1e-6f) ? pgb_clampf(gp->R[si * 3u + 0u] / ag, 0.0f, 1.0f) : 0.0f;
                float sg = (ag > 1e-6f) ? pgb_clampf(gp->R[si * 3u + 1u] / ag, 0.0f, 1.0f) : 0.0f;
                float sb = (ag > 1e-6f) ? pgb_clampf(gp->R[si * 3u + 2u] / ag, 0.0f, 1.0f) : 0.0f;

                float cur_F = parent_grp->F[di], cur_A = parent_grp->A[di];
                float cur_Rr = parent_grp->R[di * 3u + 0u], cur_Rg = parent_grp->R[di * 3u + 1u], cur_Rb = parent_grp->R[di * 3u + 2u];
                float A_b, R_br, R_bg, R_bb, alpha_b, P_br, P_bg, P_bb;
                if (ko) {
                    A_b = 0.0f; R_br = R_bg = R_bb = 0.0f;
                    alpha_b = parent_grp->alpha0[di];
                    P_br = parent_grp->P0[di * 3u + 0u]; P_bg = parent_grp->P0[di * 3u + 1u]; P_bb = parent_grp->P0[di * 3u + 2u];
                } else {
                    A_b = cur_A; R_br = cur_Rr; R_bg = cur_Rg; R_bb = cur_Rb;
                    float invA = 1.0f - cur_A;
                    alpha_b = cur_A + invA * parent_grp->alpha0[di];
                    P_br = cur_Rr + invA * parent_grp->P0[di * 3u + 0u];
                    P_bg = cur_Rg + invA * parent_grp->P0[di * 3u + 1u];
                    P_bb = cur_Rb + invA * parent_grp->P0[di * 3u + 2u];
                }
                float hr = sr, hg = sg, hb = sb;
                if (a > 0.0f && alpha_b > 1e-6f && grp_bm != PGB_BM_NORMAL) {
                    float inv_ab = 1.0f / alpha_b;
                    float blr, blg, blb;
                    pgb_blend_rgb_f(grp_bm, pgb_clampf(P_br * inv_ab, 0.0f, 1.0f),
                                    pgb_clampf(P_bg * inv_ab, 0.0f, 1.0f),
                                    pgb_clampf(P_bb * inv_ab, 0.0f, 1.0f), sr, sg, sb, &blr, &blg, &blb);
                    float inv_a_b = 1.0f - alpha_b;
                    hr = inv_a_b * sr + alpha_b * blr;
                    hg = inv_a_b * sg + alpha_b * blg;
                    hb = inv_a_b * sb + alpha_b * blb;
                }
                float inv_f = 1.0f - f, f_m_a = f - a;
                parent_grp->F[di] = f + inv_f * cur_F;
                parent_grp->A[di] = inv_f * cur_A + f_m_a * A_b + a;
                parent_grp->R[di * 3u + 0u] = inv_f * cur_Rr + f_m_a * R_br + a * hr;
                parent_grp->R[di * 3u + 1u] = inv_f * cur_Rg + f_m_a * R_bg + a * hg;
                parent_grp->R[di * 3u + 2u] = inv_f * cur_Rb + f_m_a * R_bb + a * hb;
            }
        }
        return;
    }
    if (!dst || !dst->rgba) return;
    int W = dst->w, H = dst->h;
    for (int y = 0; y < gp->h; y++) {
        int dy = gp->y0 + y;
        if (dy < 0 || dy >= H) continue;
        uint8_t *drow = dst->rgba + (size_t)dy * (size_t)W * 4u;
        const uint8_t *crow = dst->clip ? (dst->clip + (size_t)dy * (size_t)W) : NULL;
        const uint8_t *srow = smask ? (smask + (size_t)dy * (size_t)W) : NULL;
        for (int x = 0; x < gp->w; x++) {
            int dx = gp->x0 + x;
            if (dx < 0 || dx >= W) continue;
            size_t si = (size_t)y * (size_t)gp->w + (size_t)x;
            float A = gp->A[si];
            if (A <= 1e-6f) continue;
            float q = grp_alpha;
            if (crow) q *= (float)crow[dx] * (1.0f / 255.0f);
            if (srow) q *= (float)srow[dx] * (1.0f / 255.0f);
            if (q <= 1e-6f) continue;

            uint8_t *dp = drow + (size_t)dx * 4u;
            float d_r = (float)dp[0] * (1.0f / 255.0f);
            float d_g = (float)dp[1] * (1.0f / 255.0f);
            float d_b = (float)dp[2] * (1.0f / 255.0f);
            float d_a = (float)dp[3] * (1.0f / 255.0f);

            float a_eff = pgb_clampf(A * q, 0.0f, 1.0f);
            float out_a = a_eff + (1.0f - a_eff) * d_a;
            float out_r, out_g, out_b;
            if (grp_bm == PGB_BM_NORMAL) {
                float inv = 1.0f - a_eff;
                out_r = q * gp->R[si * 3u + 0u] + inv * d_r;
                out_g = q * gp->R[si * 3u + 1u] + inv * d_g;
                out_b = q * gp->R[si * 3u + 2u] + inv * d_b;
            } else {
                float cg_r = pgb_clampf(gp->R[si * 3u + 0u] / A, 0.0f, 1.0f);
                float cg_g = pgb_clampf(gp->R[si * 3u + 1u] / A, 0.0f, 1.0f);
                float cg_b = pgb_clampf(gp->R[si * 3u + 2u] / A, 0.0f, 1.0f);
                float hr = cg_r, hg = cg_g, hb = cg_b;
                if (d_a > 1e-6f) {
                    float inv_da = 1.0f / d_a;
                    float blr, blg, blb;
                    pgb_blend_rgb_f(grp_bm, pgb_clampf(d_r * inv_da, 0.0f, 1.0f),
                                    pgb_clampf(d_g * inv_da, 0.0f, 1.0f),
                                    pgb_clampf(d_b * inv_da, 0.0f, 1.0f),
                                    cg_r, cg_g, cg_b, &blr, &blg, &blb);
                    hr = (1.0f - d_a) * cg_r + d_a * blr;
                    hg = (1.0f - d_a) * cg_g + d_a * blg;
                    hb = (1.0f - d_a) * cg_b + d_a * blb;
                }
                float inv = 1.0f - a_eff;
                out_r = a_eff * hr + inv * d_r;
                out_g = a_eff * hg + inv * d_g;
                out_b = a_eff * hb + inv * d_b;
            }
            dp[0] = pgb_f2u8(out_r);
            dp[1] = pgb_f2u8(out_g);
            dp[2] = pgb_f2u8(out_b);
            dp[3] = pgb_f2u8(out_a);
        }
    }
}

typedef struct gs_state {
    pgb_mat ctm;
    double ctm_scale;     /* cached pgb_mat_scale(ctm), updated only on init/cm */
    float fr, fg, fb;     /* fill RGB */
    float sr, sg, sb;     /* stroke RGB */
    float ca, CA;         /* fill alpha, stroke alpha */
    double lw;
    int line_cap;
    int line_join;
    double miter_limit;   /* ISO 32000-1 §8.4.3.5 default 10.0 */
    double dash[32];
    int dash_len;
    double dash_phase;
    pgb_blend_mode bm;
    int text_render_mode; /* ISO 32000-1 §9.3.6 Tr: 0..7, default 0 */
    double tc, tw, tz, tl, trise;
    bool fill_is_pat;
    char fill_pat_name[64];
    char pat_base_cs[64];
    char fill_cs_name[64];
    char stroke_cs_name[64];
    const uint8_t *smask;         /* active W*H soft mask bytes (points to smask_ref->data or smask_cache) */
    pgb_mask_ref *smask_ref;      /* owned CoW refcounted smask (NULL if borrowed from cache or none) */
    pgb_mask_ref *saved_clip_ref; /* O(1) CoW refcounted clip saved on `q` */
    bool lt_saved_clip;           /* true when `q` deferred lt materialization */
    bool clip_is_rect;    /* true when surf->clip is an exact axis-aligned rectangle [clip_x0..clip_x1]x[clip_y0..clip_y1] */
    float clip_x0, clip_y0, clip_x1, clip_y1;
} gs_state;

static inline void gs_init_default(gs_state *g, pgb_mat ctm) {
    memset(g, 0, sizeof(*g));
    g->ctm = ctm;
    g->ctm_scale = pgb_mat_scale(ctm);
    g->ca = 1.0f;
    g->CA = 1.0f;
    g->lw = 1.0;
    g->miter_limit = 10.0;
    g->bm = PGB_BM_NORMAL;
    g->tz = 100.0;
}

typedef struct render_ctx {
    pgb_doc *doc;
    pgb_surface *surf;
    const pgb_obj *resources;
    pgb_mat page_to_dev;
    int nthreads;
    int depth;

    gs_state stk[32];
    int sp;

    pgb_mask_ref *clip_ref; /* owned CoW clip mask (surf->clip == clip_ref ? clip_ref->data : ext_clip) */
    uint8_t *ext_clip;      /* optional read-only inherited clip from caller */

    pgb_path path;
    bool clip_pending;
    bool clip_eo;

    /* Streaming lifetime-telescoping clip-paint engine (optional) */
    pgb_clip_lt *lt;
    int lt_base_sp;
    bool surf_is_uniform;

    /* Parametric (F, A, R) transparency group plane when rendering /I false or /K true group */
    pgb_group_plane *grp;

    /* Deferred first-write background clear (eliminates redundant 45 MB memset on 4000px zoom!) */
    bool bg_pending;
    uint32_t bg_rgba;

    /* Text state & text clipping path (ISO 32000-1 §9.3.6 Tr 4..7) */
    bool in_text;
    pgb_mat tm;
    pgb_mat tlm;
    double font_size;
    char font_name[64];
    pgb_path text_clip_path;
    bool has_text_clip;

    /* Per-context resolved /Resources /Font cache (avoids 20k-1.4M redundant PDF object parses!) */
    const pgb_obj *cached_fdict_res;
    pgb_obj *cached_fdict_obj;
    bool cached_fdict_owned;
    char cached_font_name[64];
    pgb_obj *cached_font_obj;
    bool cached_font_owned;
    bool cached_font_is_t3;

    /* Cached neutral ExtGState names for O(1) neutral-op invariance */
    char neutral_gs[8][32];
    int n_neutral_gs;
    const pgb_obj *neutral_gs_res;

    /* Optional Content Group (OCG) nesting state */
    uint8_t oc_stack[64];
    int oc_sp;
    int oc_hidden_depth;

    /* Content token operand stack (persistent across streaming chunks!) */
    double nums[64];
    int n_nums;
    double arr_nums[64];
    int n_arr_nums;
    bool in_array;
    char prev_name[64];
    char last_name[64];
    uint8_t str_buf[4096];
    size_t str_len;
    bool has_str;
    pgb_tj_adj tj[512];   /* numeric elements of the current TJ array */
    int n_tj;

    /* Deferred stroke batch for parallel band rasterization (guiones + abismo!) */
    pgb_stroke_seg *stroke_batch;
    size_t stroke_len, stroke_cap;

    /* Exact 4x4 subpixel bitmask batch for same-color opaque round-cap zero-length strokes (ISO 32000 §8.4.3.3) */
    uint16_t *dot_mask;
    bool dot_active;
    uint8_t dot_r, dot_g, dot_b;
    int dot_y0, dot_y1;

    /* Reusable parallel IR slice pool (eliminates 2,500+ realloc/free cycles on abismo/cebolla) */
    struct ir_slice *ir_pool;
    uint8_t *ir_bridges;

    /* Leftover tail bytes from previous streaming chunk */
    uint8_t tail[8192];
    size_t tail_len;
} render_ctx;

typedef struct bg_clear_ctx {
    uint8_t *rgba;
    int w, h, band_h;
    uint32_t px_u32;
    uint8_t mono_byte;
    bool is_mono;
} bg_clear_ctx;

static void bg_clear_band_task(int bidx, int wid, void *v) {
    (void)wid;
    const bg_clear_ctx *c = (const bg_clear_ctx *)v;
    int y0 = bidx * c->band_h;
    int y1 = y0 + c->band_h;
    if (y1 > c->h) y1 = c->h;
    size_t npx = (size_t)(y1 - y0) * (size_t)c->w;
    uint8_t *dst = c->rgba + (size_t)y0 * (size_t)c->w * 4u;
    if (c->is_mono) {
        memset(dst, c->mono_byte, npx * 4u);
    } else {
        uint32_t *p32 = (uint32_t *)dst;
        uint32_t col = c->px_u32;
        size_t i = 0;
#if PGB_ARM64
        uint32x4_t vc = vdupq_n_u32(col);
        for (; i + 8 <= npx; i += 8) {
            vst1q_u32(p32 + i, vc);
            vst1q_u32(p32 + i + 4, vc);
        }
#endif
        for (; i < npx; i++) p32[i] = col;
    }
}

static void ensure_bg_cleared(render_ctx *rc) {
    if (PGB_LIKELY(!rc->bg_pending)) return;
    rc->bg_pending = false;
    int w = rc->surf->w, h = rc->surf->h;
    uint8_t br = (uint8_t)(rc->bg_rgba >> 24);
    uint8_t bg = (uint8_t)(rc->bg_rgba >> 16);
    uint8_t bb = (uint8_t)(rc->bg_rgba >> 8);
    uint8_t ba = (uint8_t)(rc->bg_rgba);
    bool is_mono = (br == bg && bg == bb && bb == ba);
    uint8_t px[4] = { br, bg, bb, ba };
    uint32_t px_u32;
    memcpy(&px_u32, px, 4);
    size_t npx = (size_t)w * (size_t)h;
    if (npx >= 500000u && rc->nthreads > 1) {
        int bh = 128;
        int nb = (h + bh - 1) / bh;
        bg_clear_ctx bctx = { rc->surf->rgba, w, h, bh, px_u32, br, is_mono };
        pgb_parallel_for(nb, rc->nthreads, bg_clear_band_task, &bctx);
    } else if (is_mono) {
        memset(rc->surf->rgba, br, npx * 4u);
    } else {
        uint32_t *p32 = (uint32_t *)rc->surf->rgba;
        for (size_t i = 0; i < npx; i++) p32[i] = px_u32;
    }
}

static inline bool path_covers_full_surface_opaque_rect(const pgb_path *path, pgb_mat ctm,
                                                        int W, int H) {
    if (path->has_deferred_cubics || path->subs_len != 1 || path->subs[0].count != 4) return false;
    const pgb_pt *p = path->pts + path->subs[0].start;
    double tx[4], ty[4];
    double minx = 1e30, miny = 1e30, maxx = -1e30, maxy = -1e30;
    for (int i = 0; i < 4; i++) {
        pgb_mat_apply(ctm, p[i].x, p[i].y, &tx[i], &ty[i]);
        if (tx[i] < minx) minx = tx[i];
        if (tx[i] > maxx) maxx = tx[i];
        if (ty[i] < miny) miny = ty[i];
        if (ty[i] > maxy) maxy = ty[i];
    }
    bool aa = ((fabs(tx[0] - tx[1]) < 1e-4 && fabs(ty[1] - ty[2]) < 1e-4 &&
                fabs(tx[2] - tx[3]) < 1e-4 && fabs(ty[3] - ty[0]) < 1e-4) ||
               (fabs(ty[0] - ty[1]) < 1e-4 && fabs(tx[1] - tx[2]) < 1e-4 &&
                fabs(ty[2] - ty[3]) < 1e-4 && fabs(tx[3] - tx[0]) < 1e-4));
    return aa && minx <= 0.0001 && miny <= 0.0001 && maxx >= (double)W - 0.0001 && maxy >= (double)H - 0.0001;
}

static inline bool path_is_axis_aligned_rect(const pgb_path *path, pgb_mat ctm,
                                             float *ox0, float *oy0, float *ox1, float *oy1) {
    if (path->has_deferred_cubics || path->subs_len != 1) return false;
    uint32_t n = path->subs[0].count;
    if (n < 4 || n > 256) return false;
    const pgb_pt *p = path->pts + path->subs[0].start;
    double tx[256], ty[256];
    double minx = 1e30, maxx = -1e30, miny = 1e30, maxy = -1e30;
    for (uint32_t i = 0; i < n; i++) {
        pgb_mat_apply(ctm, p[i].x, p[i].y, &tx[i], &ty[i]);
        if (tx[i] < minx) minx = tx[i];
        if (tx[i] > maxx) maxx = tx[i];
        if (ty[i] < miny) miny = ty[i];
        if (ty[i] > maxy) maxy = ty[i];
    }
    double w = maxx - minx, h = maxy - miny;
    if (w <= 1e-3 || h <= 1e-3) return false;
    double area2 = 0.0;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t j = (i + 1 == n) ? 0 : (i + 1);
        bool on_side = ((fabs(tx[i] - minx) < 1e-2 && fabs(tx[j] - minx) < 1e-2) ||
                        (fabs(tx[i] - maxx) < 1e-2 && fabs(tx[j] - maxx) < 1e-2) ||
                        (fabs(ty[i] - miny) < 1e-2 && fabs(ty[j] - miny) < 1e-2) ||
                        (fabs(ty[i] - maxy) < 1e-2 && fabs(ty[j] - maxy) < 1e-2));
        if (!on_side) return false;
        area2 += tx[i] * ty[j] - tx[j] * ty[i];
    }
    double rect_area = w * h;
    if (fabs(0.5 * fabs(area2) - rect_area) > 1e-3 * rect_area + 1e-2) return false;
    *ox0 = (float)minx; *oy0 = (float)miny;
    *ox1 = (float)maxx; *oy1 = (float)maxy;
    return true;
}

static inline void dot_4x4_clip_bounds(int W, int H, bool has_rect_clip,
                                       float rx0, float ry0, float rx1, float ry1,
                                       int *ogx0, int *ogx1, int *ogy0, int *ogy1) {
    int cgx0 = 0, cgx1 = W * 4 - 1, cgy0 = 0, cgy1 = H * 4 - 1;
    if (has_rect_clip) {
        int rx0i = (int)ceilf(rx0 * 4.0f - 0.5f);
        int rx1i = (int)floorf(rx1 * 4.0f - 0.5f);
        int ry0i = (int)ceilf(ry0 * 4.0f - 0.5f);
        int ry1i = (int)floorf(ry1 * 4.0f - 0.5f);
        if (rx0i > cgx0) cgx0 = rx0i;
        if (rx1i < cgx1) cgx1 = rx1i;
        if (ry0i > cgy0) cgy0 = ry0i;
        if (ry1i < cgy1) cgy1 = ry1i;
    }
    *ogx0 = cgx0; *ogx1 = cgx1; *ogy0 = cgy0; *ogy1 = cgy1;
}

static inline bool ctm_is_isotropic(pgb_mat m) {
    double n1 = m.a * m.a + m.b * m.b;
    double n2 = m.c * m.c + m.d * m.d;
    double dot = m.a * m.c + m.b * m.d;
    double tol = 1e-6 * (n1 + n2 + 1e-18);
    return fabs(n1 - n2) <= tol && fabs(dot) <= tol;
}

static inline void stamp_dot_4x4_subpx(uint16_t *mask, int W, float scx, float scy,
                                       float r4, float r2_16,
                                       int cgx0, int cgx1, int cgy0, int cgy1,
                                       int *dy0, int *dy1) {
    /* Astra §3.6 single-site fast path: when diameter < 0.25 px (r4 < 0.5 subpixels),
     * at most ONE 4x4 lattice site (nearest integer) can ever lie inside the disk! */
    if (PGB_LIKELY(r4 < 0.5f)) {
        float sx = scx + 0.5f;
        int gx = (int)sx; if ((float)gx > sx) gx--;
        if (gx < cgx0 || gx > cgx1) return;
        float sy = scy + 0.5f;
        int gy = (int)sy; if ((float)gy > sy) gy--;
        if (gy < cgy0 || gy > cgy1) return;
        float dx = (float)gx - scx, dy = (float)gy - scy;
        if (dx * dx + dy * dy <= r2_16) {
            int iy = gy >> 2;
            if (iy < *dy0) *dy0 = iy;
            if (iy + 1 > *dy1) *dy1 = iy + 1;
            mask[(size_t)iy * (size_t)W + (size_t)(gx >> 2)] |=
                (uint16_t)(1u << (((gy & 3) << 2) | (gx & 3)));
        }
        return;
    }
    float fx0 = scx - r4, fx1 = scx + r4;
    if (fx1 < (float)cgx0 || fx0 > (float)cgx1) return;
    float fy0 = scy - r4, fy1 = scy + r4;
    if (fy1 < (float)cgy0 || fy0 > (float)cgy1) return;
    int gx0 = (int)fx0; if ((float)gx0 < fx0) gx0++;
    int gx1 = (int)fx1; if ((float)gx1 > fx1) gx1--;
    if (gx0 < cgx0) gx0 = cgx0;
    if (gx1 > cgx1) gx1 = cgx1;
    if (gx0 > gx1) return;
    int gy0 = (int)fy0; if ((float)gy0 < fy0) gy0++;
    int gy1 = (int)fy1; if ((float)gy1 > fy1) gy1--;
    if (gy0 < cgy0) gy0 = cgy0;
    if (gy1 > cgy1) gy1 = cgy1;
    if (gy0 > gy1) return;
    int py0 = gy0 >> 2, py1 = (gy1 >> 2) + 1;
    if (py0 < *dy0) *dy0 = py0;
    if (py1 > *dy1) *dy1 = py1;
    for (int gy = gy0; gy <= gy1; gy++) {
        float dy = (float)gy - scy;
        float dy2 = dy * dy;
        int iy = gy >> 2;
        int sy = gy & 3;
        uint16_t *mrow = mask + (size_t)iy * (size_t)W;
        for (int gx = gx0; gx <= gx1; gx++) {
            float dx = (float)gx - scx;
            if (dx * dx + dy2 <= r2_16) {
                mrow[gx >> 2] |= (uint16_t)(1u << ((sy << 2) | (gx & 3)));
            }
        }
    }
}

/* Exact Astra §3.6 adjugate quadratic form ||adj(A)(z - c)||^2 <= r_u^2 * det(A)^2
 * for non-isotropic / sheared / reflected CTMs (zero division by det(A)). */
static inline void stamp_dot_4x4_ellipse(uint16_t *mask, int W, float scx, float scy,
                                         pgb_mat A, double r_u,
                                         int cgx0, int cgx1, int cgy0, int cgy1,
                                         int *dy0, int *dy1) {
    double det = A.a * A.d - A.b * A.c;
    if (fabs(det) <= 1e-18) return;
    double ex4 = 4.0 * r_u * hypot(A.a, A.c);
    double ey4 = 4.0 * r_u * hypot(A.b, A.d);
    double rhs = (4.0 * r_u * det) * (4.0 * r_u * det);
    double fx0 = (double)scx - ex4, fx1 = (double)scx + ex4;
    if (fx1 < (double)cgx0 || fx0 > (double)cgx1) return;
    double fy0 = (double)scy - ey4, fy1 = (double)scy + ey4;
    if (fy1 < (double)cgy0 || fy0 > (double)cgy1) return;
    int gx0 = (int)ceil(fx0), gx1 = (int)floor(fx1);
    if (gx0 < cgx0) gx0 = cgx0;
    if (gx1 > cgx1) gx1 = cgx1;
    if (gx0 > gx1) return;
    int gy0 = (int)ceil(fy0), gy1 = (int)floor(fy1);
    if (gy0 < cgy0) gy0 = cgy0;
    if (gy1 > cgy1) gy1 = cgy1;
    if (gy0 > gy1) return;
    int py0 = gy0 >> 2, py1 = (gy1 >> 2) + 1;
    if (py0 < *dy0) *dy0 = py0;
    if (py1 > *dy1) *dy1 = py1;
    for (int gy = gy0; gy <= gy1; gy++) {
        double dy = (double)gy - (double)scy;
        int iy = gy >> 2;
        int sy = gy & 3;
        uint16_t *mrow = mask + (size_t)iy * (size_t)W;
        for (int gx = gx0; gx <= gx1; gx++) {
            double dx = (double)gx - (double)scx;
            double u = A.d * dx - A.c * dy;
            double v = -A.b * dx + A.a * dy;
            if (u * u + v * v <= rhs) {
                mrow[gx >> 2] |= (uint16_t)(1u << ((sy << 2) | (gx & 3)));
            }
        }
    }
}

static void flush_dot_batch(render_ctx *rc) {
    if (!rc->dot_active || !rc->dot_mask) return;
    ensure_bg_cleared(rc);
    int W = rc->surf->w, H = rc->surf->h;
    int y0 = rc->dot_y0 < 0 ? 0 : rc->dot_y0;
    int y1 = rc->dot_y1 > H ? H : rc->dot_y1;
    uint8_t cr = rc->dot_r, cg = rc->dot_g, cb = rc->dot_b;
    const gs_state *g = &rc->stk[rc->sp];
    const uint8_t *clip = (!g->clip_is_rect) ? rc->surf->clip : NULL;
    for (int y = y0; y < y1; y++) {
        uint16_t *mrow = rc->dot_mask + (size_t)y * (size_t)W;
        uint8_t *drow = rc->surf->rgba + (size_t)y * (size_t)W * 4u;
        const uint8_t *crow = clip ? (clip + (size_t)y * (size_t)W) : NULL;
        for (int x = 0; x < W; x++) {
            uint16_t m = mrow[x];
            if (!m) continue;
            mrow[x] = 0;
            uint8_t *dp = drow + (size_t)x * 4u;
            if (m == 0xFFFFu && !crow) {
                dp[0] = cr; dp[1] = cg; dp[2] = cb; dp[3] = 255;
            } else {
                uint32_t pop = (uint32_t)__builtin_popcount((unsigned)m);
                uint32_t sa = (pop * 255u + 8u) >> 4;
                if (crow) sa = (sa * (uint32_t)crow[x] + 127u) / 255u;
                if (sa == 0) continue;
                if (sa == 255u) {
                    dp[0] = cr; dp[1] = cg; dp[2] = cb; dp[3] = 255;
                } else {
                    uint32_t inv = 255u - sa;
                    uint32_t sr = (cr * sa + 128u); sr = (sr + (sr >> 8)) >> 8;
                    uint32_t sg = (cg * sa + 128u); sg = (sg + (sg >> 8)) >> 8;
                    uint32_t sb = (cb * sa + 128u); sb = (sb + (sb >> 8)) >> 8;
                    uint32_t t0 = dp[0] * inv + 128u; dp[0] = (uint8_t)(sr + ((t0 + (t0 >> 8)) >> 8));
                    uint32_t t1 = dp[1] * inv + 128u; dp[1] = (uint8_t)(sg + ((t1 + (t1 >> 8)) >> 8));
                    uint32_t t2 = dp[2] * inv + 128u; dp[2] = (uint8_t)(sb + ((t2 + (t2 >> 8)) >> 8));
                    uint32_t t3 = dp[3] * inv + 128u; dp[3] = (uint8_t)(sa + ((t3 + (t3 >> 8)) >> 8));
                }
            }
        }
    }
    rc->dot_active = false;
    rc->dot_y0 = H;
    rc->dot_y1 = 0;
    rc->surf_is_uniform = false;
}

static inline void flush_stroke_batch(render_ctx *rc) {
    if (PGB_UNLIKELY(rc->dot_active)) flush_dot_batch(rc);
    if (rc->stroke_len > 0) {
        ensure_bg_cleared(rc);
        pgb_raster_stroke_batch(rc->surf, rc->stroke_batch, rc->stroke_len, rc->nthreads);
        rc->stroke_len = 0;
    }
}

static inline void materialize_lt_if_active(render_ctx *rc, bool need_clip_mask) {
    if (PGB_UNLIKELY(pgb_clip_lt_is_active(rc->lt))) {
        bool any_deferred_q = false;
        for (int k = rc->lt_base_sp + 1; k <= rc->sp; k++) {
            if (rc->stk[k].lt_saved_clip) { any_deferred_q = true; break; }
        }
        if (any_deferred_q) need_clip_mask = true;
        ensure_bg_cleared(rc);
        if (need_clip_mask && !rc->clip_ref) {
            size_t npx = (size_t)rc->surf->w * (size_t)rc->surf->h;
            rc->clip_ref = mask_ref_alloc(npx);
            rc->surf->clip = rc->clip_ref ? rc->clip_ref->data : NULL;
        }
        pgb_clip_lt_materialize(rc->lt, rc->surf, need_clip_mask);
        if (any_deferred_q) {
            for (int k = rc->lt_base_sp + 1; k <= rc->sp; k++) {
                if (rc->stk[k].lt_saved_clip) {
                    mask_ref_release(rc->stk[k].saved_clip_ref);
                    rc->stk[k].saved_clip_ref = mask_ref_retain(rc->clip_ref);
                    rc->stk[k].lt_saved_clip = false;
                }
            }
        }
        rc->path.defer_flatten = false;
        rc->surf_is_uniform = false;
    }
}

static inline void push_stroke_seg(render_ctx *rc, double x0, double y0, double x1, double y1,
                                   double wpx, uint8_t cap,
                                   float fr, float fg, float fb, float alpha_f,
                                   uint8_t r, uint8_t g, uint8_t b, uint8_t a,
                                   uint8_t is_micro_dash) {
    if (PGB_UNLIKELY(rc->stroke_len >= rc->stroke_cap)) {
        size_t nc = rc->stroke_cap ? rc->stroke_cap * 2 : 1024;
        rc->stroke_batch = (pgb_stroke_seg *)realloc(rc->stroke_batch, nc * sizeof(pgb_stroke_seg));
        rc->stroke_cap = nc;
    }
    float pad = (float)(0.5 * wpx + 1.5);
    float fy0 = (float)y0, fy1 = (float)y1;
    rc->stroke_batch[rc->stroke_len++] = (pgb_stroke_seg){
        (float)x0, fy0, (float)x1, fy1, (float)wpx,
        (fy0 < fy1 ? fy0 : fy1) - pad, (fy0 > fy1 ? fy0 : fy1) + pad,
        alpha_f, fr * 255.0f, fg * 255.0f, fb * 255.0f,
        cap, r, g, b, a, is_micro_dash
    };
}

static inline void gs_copy(gs_state *dst, const gs_state *src) {
    *dst = *src;
    dst->saved_clip_ref = NULL;
    dst->lt_saved_clip = false;
    dst->smask_ref = mask_ref_retain(src->smask_ref);
    dst->smask = dst->smask_ref ? dst->smask_ref->data : src->smask;
}

static inline void gs_cleanup(gs_state *g) {
    mask_ref_release(g->smask_ref);
    mask_ref_release(g->saved_clip_ref);
    g->smask = NULL;
    g->smask_ref = NULL;
    g->saved_clip_ref = NULL;
    g->lt_saved_clip = false;
}

/* ============================================================================
 * Fused Parallel-Inflate L1-Hot SIMD Box-Filter Giant Image Downsampler (gigapixel!)
 *   - Consumes 32 KiB L1-resident strips directly out of Phase 3b resolve_chunk_task
 *     (zero resolved[] DRAM buffer, zero row_carry copy, zero Phase 3c bottleneck!)
 *   - Per-worker 16 KiB L1 row accumulator + bounded active-row ring (~1 MB total RAM!)
 *   - Exact byte-offset addressing handles arbitrary mid-pixel strip splits bit-identically!
 * ============================================================================ */
#define PGB_GIANT_MAX_WORKERS 32

typedef struct giant_worker_acc {
    int cur_dy;
    uint64_t bytes;
    uint32_t *r, *g, *b, *k, *c;
} giant_worker_acc;

typedef struct giant_dy_slot {
    int dy;
    uint64_t got_bytes;
    uint64_t exp_bytes;
    uint32_t *r, *g, *b, *k, *c;
} giant_dy_slot;

typedef struct giant_img_ctx {
    int src_w, src_h;
    int dst_x0, dst_y0;
    int dst_w, dst_h;
    int bin_x_cnt, bin_y_cnt; /* equals (dst_w, dst_h) if !swap_xy, else (dst_h, dst_w) */
    int vis_dy0, vis_dy1;     /* inclusive..exclusive live dy range after viewport/clip-rect cull */
    int ncomp;                /* 1 (Gray), 3 (RGB), or 4 (CMYK) */
    size_t src_row_bytes;
    bool swap_xy;             /* true for 90/270-degree axis-aligned dihedral orientations */
    bool flip_x;              /* flip along source X -> target axis */
    bool flip_y;              /* flip along source Y -> target axis */
    bool has_decode;
    double dec[8];            /* [d0, d1] per component */
    pgb_surface *dst;
    double alpha;
    pgb_blend_mode bm;
    const uint8_t *smask;

    /* Precomputed horizontal bin boundaries: bin bx covers [bin_x0[bx], bin_x1[bx]) */
    int *bin_x0;
    int *bin_x1;

    /* Per-worker L1 accumulators + bounded active-row ring */
    giant_worker_acc workers[PGB_GIANT_MAX_WORKERS];
    pthread_mutex_t mu;
    giant_dy_slot *slots;
    int slots_cap;
} giant_img_ctx;

static inline uint8_t giant_apply_dec(double v01, const giant_img_ctx *g, int comp) {
    if (PGB_UNLIKELY(g->has_decode)) {
        v01 = g->dec[comp * 2] + v01 * (g->dec[comp * 2 + 1] - g->dec[comp * 2]);
    }
    return pgb_f2u8(v01);
}

static void giant_write_dst_row(const giant_img_ctx *g, int dy,
                                const uint32_t *ar, const uint32_t *ag,
                                const uint32_t *ab, const uint32_t *ak,
                                const uint32_t *ac) {
    if (dy < g->vis_dy0 || dy >= g->vis_dy1) return;
    int sw = g->dst->w, sh = g->dst->h;
    int bx_cnt = g->bin_x_cnt;

    if (!g->swap_xy) {
        int out_y = g->dst_y0 + (g->flip_y ? (g->dst_h - 1 - dy) : dy);
        if (out_y < 0 || out_y >= sh) return;
        uint8_t *drow = g->dst->rgba + (size_t)out_y * (size_t)sw * 4u;
        const uint8_t *crow = g->dst->clip ? (g->dst->clip + (size_t)out_y * (size_t)sw) : NULL;
        const uint8_t *srow = g->smask ? (g->smask + (size_t)out_y * (size_t)sw) : NULL;
        bool fast_opaque = (g->bm == PGB_BM_NORMAL && g->alpha >= 0.999 && !crow && !srow);

        for (int x = 0; x < bx_cnt; x++) {
            int out_x = g->dst_x0 + (g->flip_x ? (bx_cnt - 1 - x) : x);
            if ((unsigned)out_x >= (unsigned)sw) continue;
            uint32_t cnt = ac[x];
            if (cnt == 0) continue;
            uint8_t r, gr, b;
            if (PGB_UNLIKELY(g->ncomp == 4)) {
                double inv = 1.0 / ((double)cnt * 255.0);
                double c = ar[x] * inv, m = ag[x] * inv, y = ab[x] * inv, k = ak ? (ak[x] * inv) : 0.0;
                if (g->has_decode) {
                    c = g->dec[0] + c * (g->dec[1] - g->dec[0]);
                    m = g->dec[2] + m * (g->dec[3] - g->dec[2]);
                    y = g->dec[4] + y * (g->dec[5] - g->dec[4]);
                    k = g->dec[6] + k * (g->dec[7] - g->dec[6]);
                }
                r  = pgb_f2u8((1.0 - c) * (1.0 - k));
                gr = pgb_f2u8((1.0 - m) * (1.0 - k));
                b  = pgb_f2u8((1.0 - y) * (1.0 - k));
            } else if (PGB_UNLIKELY(g->has_decode)) {
                double inv = 1.0 / ((double)cnt * 255.0);
                if (g->ncomp == 1) {
                    r = gr = b = giant_apply_dec(ar[x] * inv, g, 0);
                } else {
                    r  = giant_apply_dec(ar[x] * inv, g, 0);
                    gr = giant_apply_dec(ag[x] * inv, g, 1);
                    b  = giant_apply_dec(ab[x] * inv, g, 2);
                }
            } else {
                uint32_t half = cnt >> 1;
                r  = (uint8_t)((ar[x] + half) / cnt);
                gr = (uint8_t)((ag[x] + half) / cnt);
                b  = (uint8_t)((ab[x] + half) / cnt);
            }
            if (fast_opaque) {
                drow[(size_t)out_x * 4u + 0] = r;
                drow[(size_t)out_x * 4u + 1] = gr;
                drow[(size_t)out_x * 4u + 2] = b;
                drow[(size_t)out_x * 4u + 3] = 255;
            } else {
                float eff = (float)g->alpha;
                if (crow) eff *= crow[out_x] * (1.0f / 255.0f);
                if (srow) eff *= srow[out_x] * (1.0f / 255.0f);
                uint8_t sa = (uint8_t)(eff * 255.0f + 0.5f);
                pgb_composite_pixel_premul(drow + (size_t)out_x * 4u,
                                           (uint8_t)((r * sa + 127u) / 255u),
                                           (uint8_t)((gr * sa + 127u) / 255u),
                                           (uint8_t)((b * sa + 127u) / 255u), sa, g->bm);
            }
        }
    } else {
        /* 90/270-degree transposed dihedral orientation: source row dy -> destination column out_x */
        int out_x = g->dst_x0 + (g->flip_y ? (g->dst_w - 1 - dy) : dy);
        if (out_x < 0 || out_x >= sw) return;
        bool fast_opaque = (g->bm == PGB_BM_NORMAL && g->alpha >= 0.999 && !g->dst->clip && !g->smask);
        for (int x = 0; x < bx_cnt; x++) {
            int out_y = g->dst_y0 + (g->flip_x ? (bx_cnt - 1 - x) : x);
            if ((unsigned)out_y >= (unsigned)sh) continue;
            uint32_t cnt = ac[x];
            if (cnt == 0) continue;
            uint8_t r, gr, b;
            if (PGB_UNLIKELY(g->ncomp == 4)) {
                double inv = 1.0 / ((double)cnt * 255.0);
                double c = ar[x] * inv, m = ag[x] * inv, y = ab[x] * inv, k = ak ? (ak[x] * inv) : 0.0;
                if (g->has_decode) {
                    c = g->dec[0] + c * (g->dec[1] - g->dec[0]);
                    m = g->dec[2] + m * (g->dec[3] - g->dec[2]);
                    y = g->dec[4] + y * (g->dec[5] - g->dec[4]);
                    k = g->dec[6] + k * (g->dec[7] - g->dec[6]);
                }
                r  = pgb_f2u8((1.0 - c) * (1.0 - k));
                gr = pgb_f2u8((1.0 - m) * (1.0 - k));
                b  = pgb_f2u8((1.0 - y) * (1.0 - k));
            } else if (PGB_UNLIKELY(g->has_decode)) {
                double inv = 1.0 / ((double)cnt * 255.0);
                if (g->ncomp == 1) {
                    r = gr = b = giant_apply_dec(ar[x] * inv, g, 0);
                } else {
                    r  = giant_apply_dec(ar[x] * inv, g, 0);
                    gr = giant_apply_dec(ag[x] * inv, g, 1);
                    b  = giant_apply_dec(ab[x] * inv, g, 2);
                }
            } else {
                uint32_t half = cnt >> 1;
                r  = (uint8_t)((ar[x] + half) / cnt);
                gr = (uint8_t)((ag[x] + half) / cnt);
                b  = (uint8_t)((ab[x] + half) / cnt);
            }
            size_t pidx = (size_t)out_y * (size_t)sw + (size_t)out_x;
            uint8_t *dp = g->dst->rgba + pidx * 4u;
            if (fast_opaque) {
                dp[0] = r; dp[1] = gr; dp[2] = b; dp[3] = 255;
            } else {
                float eff = (float)g->alpha;
                if (g->dst->clip) eff *= g->dst->clip[pidx] * (1.0f / 255.0f);
                if (g->smask)     eff *= g->smask[pidx] * (1.0f / 255.0f);
                uint8_t sa = (uint8_t)(eff * 255.0f + 0.5f);
                pgb_composite_pixel_premul(dp,
                                           (uint8_t)((r * sa + 127u) / 255u),
                                           (uint8_t)((gr * sa + 127u) / 255u),
                                           (uint8_t)((b * sa + 127u) / 255u), sa, g->bm);
            }
        }
    }
}

static inline uint64_t giant_expected_bytes_dy(const giant_img_ctx *g, int dy) {
    int by = g->bin_y_cnt;
    int sy_lo = (int)(((uint64_t)dy * (uint64_t)g->src_h + (uint64_t)by - 1u) / (uint64_t)by);
    int sy_hi = (int)(((uint64_t)(dy + 1) * (uint64_t)g->src_h + (uint64_t)by - 1u) / (uint64_t)by);
    if (sy_hi > g->src_h) sy_hi = g->src_h;
    if (sy_lo >= sy_hi) return 0;
    return (uint64_t)(sy_hi - sy_lo) * (uint64_t)g->src_row_bytes;
}

static void giant_flush_worker_to_slot(giant_img_ctx *g, giant_worker_acc *w) {
    if (w->cur_dy < 0 || w->bytes == 0 || !w->r) return;
    int dy = w->cur_dy;
    int dw = g->bin_x_cnt;
    bool has_k = (g->ncomp == 4);

    pthread_mutex_lock(&g->mu);
    int found = -1, free_idx = -1;
    for (int i = 0; i < g->slots_cap; i++) {
        if (g->slots[i].dy == dy) { found = i; break; }
        if (free_idx < 0 && g->slots[i].dy < 0) free_idx = i;
    }
    if (found < 0) {
        if (free_idx < 0) {
            int ncap = g->slots_cap ? g->slots_cap * 2 : 32;
            giant_dy_slot *ns = (giant_dy_slot *)realloc(g->slots, (size_t)ncap * sizeof(giant_dy_slot));
            if (ns) {
                for (int i = g->slots_cap; i < ncap; i++) {
                    memset(&ns[i], 0, sizeof(ns[i]));
                    ns[i].dy = -1;
                }
                free_idx = g->slots_cap;
                g->slots = ns;
                g->slots_cap = ncap;
            }
        }
        if (free_idx >= 0) {
            found = free_idx;
            giant_dy_slot *sl = &g->slots[found];
            if (!sl->r) {
                sl->r = (uint32_t *)malloc((size_t)dw * sizeof(uint32_t));
                sl->g = (uint32_t *)malloc((size_t)dw * sizeof(uint32_t));
                sl->b = (uint32_t *)malloc((size_t)dw * sizeof(uint32_t));
                sl->c = (uint32_t *)malloc((size_t)dw * sizeof(uint32_t));
                if (has_k) sl->k = (uint32_t *)malloc((size_t)dw * sizeof(uint32_t));
            }
            if (sl->r && sl->g && sl->b && sl->c && (!has_k || sl->k)) {
                memset(sl->r, 0, (size_t)dw * sizeof(uint32_t));
                memset(sl->g, 0, (size_t)dw * sizeof(uint32_t));
                memset(sl->b, 0, (size_t)dw * sizeof(uint32_t));
                memset(sl->c, 0, (size_t)dw * sizeof(uint32_t));
                if (has_k) memset(sl->k, 0, (size_t)dw * sizeof(uint32_t));
                sl->dy = dy;
                sl->got_bytes = 0;
                sl->exp_bytes = giant_expected_bytes_dy(g, dy);
            } else {
                found = -1;
            }
        }
    }
    if (found >= 0) {
        giant_dy_slot *sl = &g->slots[found];
        for (int x = 0; x < dw; x++) {
            sl->r[x] += w->r[x];
            sl->g[x] += w->g[x];
            sl->b[x] += w->b[x];
            sl->c[x] += w->c[x];
        }
        if (has_k && sl->k && w->k) {
            for (int x = 0; x < dw; x++) sl->k[x] += w->k[x];
        }
        sl->got_bytes += w->bytes;
        if (sl->exp_bytes > 0 && sl->got_bytes >= sl->exp_bytes) {
            giant_write_dst_row(g, sl->dy, sl->r, sl->g, sl->b, sl->k, sl->c);
            sl->dy = -1;
            sl->got_bytes = 0;
        }
    }
    pthread_mutex_unlock(&g->mu);

    memset(w->r, 0, (size_t)dw * sizeof(uint32_t));
    memset(w->g, 0, (size_t)dw * sizeof(uint32_t));
    memset(w->b, 0, (size_t)dw * sizeof(uint32_t));
    memset(w->c, 0, (size_t)dw * sizeof(uint32_t));
    if (has_k && w->k) memset(w->k, 0, (size_t)dw * sizeof(uint32_t));
    w->bytes = 0;
    w->cur_dy = -1;
}

static int giant_img_par_cb(const uint8_t *data, size_t len,
                            uint64_t byte_offset, int wid, void *v) {
    giant_img_ctx *g = (giant_img_ctx *)v;
    if (wid < 0 || wid >= PGB_GIANT_MAX_WORKERS) wid = 0;
    giant_worker_acc *w = &g->workers[wid];
    int dw = g->bin_x_cnt, by_cnt = g->bin_y_cnt, sw = g->src_w;
    bool has_k = (g->ncomp == 4);
    if (!w->r) {
        w->r = (uint32_t *)calloc((size_t)dw, sizeof(uint32_t));
        w->g = (uint32_t *)calloc((size_t)dw, sizeof(uint32_t));
        w->b = (uint32_t *)calloc((size_t)dw, sizeof(uint32_t));
        w->c = (uint32_t *)calloc((size_t)dw, sizeof(uint32_t));
        if (has_k) w->k = (uint32_t *)calloc((size_t)dw, sizeof(uint32_t));
        if (!w->r || !w->g || !w->b || !w->c || (has_k && !w->k)) return -1;
        w->cur_dy = -1;
        w->bytes = 0;
    }

    size_t rb = g->src_row_bytes;
    const int *bx0 = g->bin_x0;
    const int *bx1 = g->bin_x1;
    uint64_t pos = byte_offset;
    const uint8_t *src = data;
    size_t left = len;

    uint64_t sy_u64 = pos / rb;
    size_t row_off = (size_t)(pos - sy_u64 * rb);
    int cur_sy_hi = -1;
    int cached_dy = -1;

    while (left > 0) {
        if (sy_u64 >= (uint64_t)g->src_h) break;
        int sy = (int)sy_u64;
        if (sy >= cur_sy_hi) {
            cached_dy = (int)(((uint64_t)sy * (uint64_t)by_cnt) / (uint64_t)g->src_h);
            cur_sy_hi = (int)(((uint64_t)(cached_dy + 1) * (uint64_t)g->src_h + (uint64_t)by_cnt - 1u) / (uint64_t)by_cnt);
        }
        int dy = cached_dy;
        size_t take = rb - row_off;
        if (take > left) take = left;

        /* Tile/row-level clip & viewport culling: skip invisible rows with zero accumulation work! */
        if (dy < g->vis_dy0 || dy >= g->vis_dy1) {
            src += take;
            left -= take;
            row_off += take;
            if (row_off == rb) { row_off = 0; sy_u64++; }
            continue;
        }

        if (dy != w->cur_dy) {
            if (w->cur_dy >= 0) giant_flush_worker_to_slot(g, w);
            w->cur_dy = dy;
        }

        size_t end = row_off + take;
        const uint8_t *p = src;

        if (g->ncomp == 3) {
            size_t off = row_off;
            while (off < end && (off % 3u) != 0) {
                int sx = (int)(off / 3u);
                int dx = (int)(((uint64_t)sx * (uint64_t)dw) / (uint64_t)sw);
                while (dx > 0 && sx < bx0[dx]) dx--;
                while (dx + 1 < dw && sx >= bx1[dx]) dx++;
                if ((off % 3u) == 1u) w->g[dx] += *p;
                else                  w->b[dx] += *p;
                p++; off++;
            }
            int sx = (int)(off / 3u);
            int sx_end = (int)(end / 3u);
            if (sx < sx_end) {
                int dx = (int)(((uint64_t)sx * (uint64_t)dw) / (uint64_t)sw);
                while (dx > 0 && sx < bx0[dx]) dx--;
                while (dx + 1 < dw && sx >= bx1[dx]) dx++;
                while (sx < sx_end) {
                    int x1 = bx1[dx];
                    if (x1 > sx_end) x1 = sx_end;
                    int n = x1 - sx;
                    uint32_t sr = 0, sg = 0, sb = 0;
#if PGB_ARM64
                    int i = 0;
                    if (n >= 8 && n <= 2048) {
                        uint16x8_t vr = vdupq_n_u16(0), vg = vdupq_n_u16(0), vb = vdupq_n_u16(0);
                        for (; i + 16 <= n; i += 16, p += 48) {
                            uint8x16x3_t rgb = vld3q_u8(p);
                            vr = vpadalq_u8(vr, rgb.val[0]);
                            vg = vpadalq_u8(vg, rgb.val[1]);
                            vb = vpadalq_u8(vb, rgb.val[2]);
                        }
                        if (i + 8 <= n) {
                            uint8x8x3_t rgb8 = vld3_u8(p);
                            vr = vaddw_u8(vr, rgb8.val[0]);
                            vg = vaddw_u8(vg, rgb8.val[1]);
                            vb = vaddw_u8(vb, rgb8.val[2]);
                            i += 8;
                            p += 24;
                        }
                        sr = vaddlvq_u16(vr);
                        sg = vaddlvq_u16(vg);
                        sb = vaddlvq_u16(vb);
                    } else if (n > 2048) {
                        while (i + 16 <= n) {
                            int blk = n - i;
                            if (blk > 2048) blk = 2048;
                            uint16x8_t vr = vdupq_n_u16(0), vg = vdupq_n_u16(0), vb = vdupq_n_u16(0);
                            int j = 0;
                            for (; j + 16 <= blk; j += 16, p += 48) {
                                uint8x16x3_t rgb = vld3q_u8(p);
                                vr = vpadalq_u8(vr, rgb.val[0]);
                                vg = vpadalq_u8(vg, rgb.val[1]);
                                vb = vpadalq_u8(vb, rgb.val[2]);
                            }
                            sr += vaddlvq_u16(vr);
                            sg += vaddlvq_u16(vg);
                            sb += vaddlvq_u16(vb);
                            i += j;
                        }
                    }
                    if (i + 4 <= n) {
                        sr += (uint32_t)p[0] + p[3] + p[6] + p[9];
                        sg += (uint32_t)p[1] + p[4] + p[7] + p[10];
                        sb += (uint32_t)p[2] + p[5] + p[8] + p[11];
                        i += 4;
                        p += 12;
                    }
                    for (; i < n; i++, p += 3) { sr += p[0]; sg += p[1]; sb += p[2]; }
#else
                    int i = 0;
                    for (; i + 4 <= n; i += 4, p += 12) {
                        sr += (uint32_t)p[0] + p[3] + p[6] + p[9];
                        sg += (uint32_t)p[1] + p[4] + p[7] + p[10];
                        sb += (uint32_t)p[2] + p[5] + p[8] + p[11];
                    }
                    for (; i < n; i++, p += 3) { sr += p[0]; sg += p[1]; sb += p[2]; }
#endif
                    w->r[dx] += sr;
                    w->g[dx] += sg;
                    w->b[dx] += sb;
                    w->c[dx] += (uint32_t)n;
                    sx = x1;
                    if (sx == bx1[dx] && dx + 1 < dw) dx++;
                }
                off = (size_t)sx_end * 3u;
            }
            while (off < end) {
                int sx2 = (int)(off / 3u);
                int dx = (int)(((uint64_t)sx2 * (uint64_t)dw) / (uint64_t)sw);
                while (dx > 0 && sx2 < bx0[dx]) dx--;
                while (dx + 1 < dw && sx2 >= bx1[dx]) dx++;
                size_t comp = off % 3u;
                if (comp == 0u) { w->r[dx] += *p; w->c[dx] += 1u; }
                else if (comp == 1u) { w->g[dx] += *p; }
                else { w->b[dx] += *p; }
                p++; off++;
            }
        } else if (g->ncomp == 4) {
            size_t off = row_off;
            while (off < end) {
                int sx2 = (int)(off >> 2);
                int dx = (int)(((uint64_t)sx2 * (uint64_t)dw) / (uint64_t)sw);
                while (dx > 0 && sx2 < bx0[dx]) dx--;
                while (dx + 1 < dw && sx2 >= bx1[dx]) dx++;
                size_t comp = off & 3u;
                if (comp == 0u)      { w->r[dx] += *p; w->c[dx] += 1u; }
                else if (comp == 1u) { w->g[dx] += *p; }
                else if (comp == 2u) { w->b[dx] += *p; }
                else                 { w->k[dx] += *p; }
                p++; off++;
            }
        } else {
            int sx = (int)row_off, sx_end = (int)end;
            int dx = (int)(((uint64_t)sx * (uint64_t)dw) / (uint64_t)sw);
            while (dx > 0 && sx < bx0[dx]) dx--;
            while (dx + 1 < dw && sx >= bx1[dx]) dx++;
            while (sx < sx_end) {
                int x1 = bx1[dx];
                if (x1 > sx_end) x1 = sx_end;
                int n = x1 - sx;
                uint32_t sg = 0;
                for (int i = 0; i < n; i++) sg += *p++;
                w->r[dx] += sg; w->g[dx] += sg; w->b[dx] += sg; w->c[dx] += (uint32_t)n;
                sx = x1;
                if (sx == bx1[dx] && dx + 1 < dw) dx++;
            }
        }

        w->bytes += take;
        src += take;
        left -= take;
        row_off += take;
        if (row_off == rb) {
            row_off = 0;
            sy_u64++;
        }
    }
    return 0;
}

static inline bool render_mat_eq(pgb_mat a, pgb_mat b) {
    return fabs(a.a - b.a) <= 1e-12 && fabs(a.b - b.b) <= 1e-12 &&
           fabs(a.c - b.c) <= 1e-12 && fabs(a.d - b.d) <= 1e-12 &&
           fabs(a.e - b.e) <= 1e-12 && fabs(a.f - b.f) <= 1e-12;
}

/* ============================================================================
 * ISO 32000-1 Functions (Types 0/2/3/4) & Color Spaces (Lab, Separation, DeviceN, Indexed)
 * ============================================================================ */
static int eval_pdf_function(pgb_doc *doc, pgb_obj *fobj_raw,
                             const double *in, int n_in, double *out, int max_out, int depth) {
    if (!fobj_raw || depth > 8 || max_out <= 0) return 0;
    bool owned = false;
    pgb_obj *fobj = pgb_resolve(doc, fobj_raw, &owned);
    if (!fobj) return 0;

    int64_t ftype = -1;
    pgb_obj_as_int(pgb_dict_get(fobj, "FunctionType"), &ftype);

    /* Clamp inputs to /Domain if present */
    double cin[16];
    int ni = n_in > 16 ? 16 : n_in;
    for (int i = 0; i < ni; i++) cin[i] = in[i];
    pgb_obj *dom = pgb_dict_get(fobj, "Domain");
    if (dom && dom->type == PGB_OBJ_ARRAY) {
        for (int i = 0; i < ni && (size_t)(i * 2 + 1) < dom->u.arr.len; i++) {
            double d0 = 0.0, d1 = 1.0;
            pgb_obj_as_num(dom->u.arr.items[i * 2], &d0);
            pgb_obj_as_num(dom->u.arr.items[i * 2 + 1], &d1);
            cin[i] = pgb_clampd(cin[i], d0, d1);
        }
    }

    int n_out = 0;
    if (ftype == 2) {
        /* Exponential interpolation */
        double N = 1.0;
        pgb_obj_as_num(pgb_dict_get(fobj, "N"), &N);
        double x = (ni > 0) ? cin[0] : 0.0;
        double d0 = 0.0, d1 = 1.0;
        if (dom && dom->type == PGB_OBJ_ARRAY && dom->u.arr.len >= 2) {
            pgb_obj_as_num(dom->u.arr.items[0], &d0);
            pgb_obj_as_num(dom->u.arr.items[1], &d1);
        }
        double t = (d1 > d0) ? ((x - d0) / (d1 - d0)) : 0.0;
        t = pgb_clampd(t, 0.0, 1.0);
        double s = (fabs(N - 1.0) < 1e-9) ? t : pow(t, N);
        double c0[8] = {0}, c1[8] = {1, 1, 1, 1, 1, 1, 1, 1};
        n_out = 1;
        pgb_obj *a0 = pgb_dict_get(fobj, "C0");
        if (a0 && a0->type == PGB_OBJ_ARRAY && a0->u.arr.len > 0) {
            n_out = (int)a0->u.arr.len;
            if (n_out > max_out) n_out = max_out;
            if (n_out > 8) n_out = 8;
            for (int i = 0; i < n_out; i++) pgb_obj_as_num(a0->u.arr.items[i], &c0[i]);
        }
        pgb_obj *a1 = pgb_dict_get(fobj, "C1");
        if (a1 && a1->type == PGB_OBJ_ARRAY) {
            for (int i = 0; i < n_out && i < (int)a1->u.arr.len; i++) pgb_obj_as_num(a1->u.arr.items[i], &c1[i]);
        }
        for (int i = 0; i < n_out; i++) out[i] = c0[i] + s * (c1[i] - c0[i]);
    } else if (ftype == 3) {
        /* Stitching function */
        pgb_obj *funcs = pgb_dict_get(fobj, "Functions");
        pgb_obj *bounds = pgb_dict_get(fobj, "Bounds");
        pgb_obj *encode = pgb_dict_get(fobj, "Encode");
        if (funcs && funcs->type == PGB_OBJ_ARRAY && funcs->u.arr.len > 0) {
            double x = (ni > 0) ? cin[0] : 0.0;
            double d0 = 0.0, d1 = 1.0;
            if (dom && dom->type == PGB_OBJ_ARRAY && dom->u.arr.len >= 2) {
                pgb_obj_as_num(dom->u.arr.items[0], &d0);
                pgb_obj_as_num(dom->u.arr.items[1], &d1);
            }
            size_t nf = funcs->u.arr.len;
            size_t idx = 0;
            double seg0 = d0, seg1 = d1;
            if (bounds && bounds->type == PGB_OBJ_ARRAY) {
                for (size_t i = 0; i < bounds->u.arr.len && i + 1 < nf; i++) {
                    double bv = 0.0;
                    pgb_obj_as_num(bounds->u.arr.items[i], &bv);
                    if (x < bv) { seg1 = bv; break; }
                    seg0 = bv;
                    idx = i + 1;
                }
            }
            double e0 = 0.0, e1 = 1.0;
            if (encode && encode->type == PGB_OBJ_ARRAY && idx * 2 + 1 < encode->u.arr.len) {
                pgb_obj_as_num(encode->u.arr.items[idx * 2], &e0);
                pgb_obj_as_num(encode->u.arr.items[idx * 2 + 1], &e1);
            }
            double sub_in = (seg1 > seg0) ? (e0 + (x - seg0) / (seg1 - seg0) * (e1 - e0)) : e0;
            n_out = eval_pdf_function(doc, funcs->u.arr.items[idx], &sub_in, 1, out, max_out, depth + 1);
        }
    } else if (ftype == 4 && fobj->type == PGB_OBJ_STREAM) {
        /* PostScript calculator function */
        double fdom[32] = {0}, frng[32] = {0};
        int dom_in = ni;
        if (dom && dom->type == PGB_OBJ_ARRAY && dom->u.arr.len >= 2) {
            dom_in = (int)(dom->u.arr.len / 2);
            if (dom_in > 16) dom_in = 16;
            for (int i = 0; i < dom_in * 2; i++) pgb_obj_as_num(dom->u.arr.items[i], &fdom[i]);
        }
        pgb_obj *rng = pgb_dict_get(fobj, "Range");
        int rng_out = max_out;
        if (rng && rng->type == PGB_OBJ_ARRAY && rng->u.arr.len >= 2) {
            rng_out = (int)(rng->u.arr.len / 2);
            if (rng_out > max_out) rng_out = max_out;
            if (rng_out > 16) rng_out = 16;
            for (int i = 0; i < rng_out * 2; i++) pgb_obj_as_num(rng->u.arr.items[i], &frng[i]);
        }
        uint8_t *code = NULL; size_t clen = 0;
        if (pgb_decode_stream(doc, fobj, 1, &code, &clen) == 0) {
            pgb_ps_func *ps = pgb_ps_compile(code, clen, dom_in, rng_out, fdom, frng);
            free(code);
            if (ps) {
                pgb_ps_eval_scalar(ps, cin, out);
                pgb_ps_free(ps);
                n_out = rng_out;
            }
        }
    } else if (ftype == 0 && fobj->type == PGB_OBJ_STREAM) {
        /* Sampled function (1D/multi-D nearest-linear lookup) */
        pgb_obj *sz_arr = pgb_dict_get(fobj, "Size");
        pgb_obj *rng = pgb_dict_get(fobj, "Range");
        int64_t bps = 8;
        pgb_obj_as_int(pgb_dict_get(fobj, "BitsPerSample"), &bps);
        if (sz_arr && sz_arr->type == PGB_OBJ_ARRAY && sz_arr->u.arr.len >= 1 &&
            rng && rng->type == PGB_OBJ_ARRAY && rng->u.arr.len >= 2 && (bps == 8 || bps == 16)) {
            int m = (int)sz_arr->u.arr.len;
            int n = (int)(rng->u.arr.len / 2);
            if (n > max_out) n = max_out;
            uint8_t *sdata = NULL; size_t slen = 0;
            if (pgb_decode_stream(doc, fobj, 1, &sdata, &slen) == 0) {
                size_t flat = 0, stride = 1;
                for (int i = 0; i < m; i++) {
                    int64_t szi = 1;
                    pgb_obj_as_int(sz_arr->u.arr.items[i], &szi);
                    if (szi < 1) szi = 1;
                    double d0 = 0.0, d1 = 1.0;
                    if (dom && dom->type == PGB_OBJ_ARRAY && (size_t)(i * 2 + 1) < dom->u.arr.len) {
                        pgb_obj_as_num(dom->u.arr.items[i * 2], &d0);
                        pgb_obj_as_num(dom->u.arr.items[i * 2 + 1], &d1);
                    }
                    double xi = (i < ni) ? cin[i] : d0;
                    double t = (d1 > d0) ? ((xi - d0) / (d1 - d0)) : 0.0;
                    t = pgb_clampd(t, 0.0, 1.0);
                    size_t idx = (size_t)llround(t * (double)(szi - 1));
                    if (idx >= (size_t)szi) idx = (size_t)(szi - 1);
                    flat += idx * stride;
                    stride *= (size_t)szi;
                }
                size_t b_per_s = (bps == 16) ? 2u : 1u;
                size_t base_off = flat * (size_t)n * b_per_s;
                double dmax = (bps == 16) ? 65535.0 : 255.0;
                for (int j = 0; j < n; j++) {
                    double r0 = 0.0, r1 = 1.0;
                    pgb_obj_as_num(rng->u.arr.items[j * 2], &r0);
                    pgb_obj_as_num(rng->u.arr.items[j * 2 + 1], &r1);
                    uint32_t sv = 0;
                    if (base_off + (size_t)(j + 1) * b_per_s <= slen) {
                        if (bps == 16) sv = ((uint32_t)sdata[base_off + j * 2] << 8) | sdata[base_off + j * 2 + 1];
                        else           sv = sdata[base_off + j];
                    }
                    out[j] = r0 + ((double)sv / dmax) * (r1 - r0);
                }
                free(sdata);
                n_out = n;
            }
        }
    }

    /* Clamp outputs to /Range if present */
    pgb_obj *rng = pgb_dict_get(fobj, "Range");
    if (rng && rng->type == PGB_OBJ_ARRAY) {
        for (int i = 0; i < n_out && (size_t)(i * 2 + 1) < rng->u.arr.len; i++) {
            double r0 = 0.0, r1 = 1.0;
            pgb_obj_as_num(rng->u.arr.items[i * 2], &r0);
            pgb_obj_as_num(rng->u.arr.items[i * 2 + 1], &r1);
            out[i] = pgb_clampd(out[i], r0, r1);
        }
    }

    if (owned) pgb_obj_free(fobj);
    return n_out;
}

static inline double lab_g(double x) {
    return (x >= 6.0 / 29.0) ? (x * x * x) : ((108.0 / 841.0) * (x - 4.0 / 29.0));
}

static inline double linear_to_srgb(double c) {
    if (c <= 0.0) return 0.0;
    if (c >= 1.0) return 1.0;
    return (c <= 0.0031308) ? (12.92 * c) : (1.055 * pow(c, 1.0 / 2.4) - 0.055);
}

static int cs_num_comps(pgb_doc *doc, const pgb_obj *cs_raw, int depth) {
    if (!cs_raw || depth > 4) return 3;
    bool owned = false;
    pgb_obj *cs = pgb_resolve(doc, (pgb_obj *)cs_raw, &owned);
    int nc = 3;
    if (cs) {
        if (cs->type == PGB_OBJ_NAME) {
            if (strcmp(cs->u.name, "DeviceGray") == 0 || strcmp(cs->u.name, "G") == 0 || strcmp(cs->u.name, "CalGray") == 0) nc = 1;
            else if (strcmp(cs->u.name, "DeviceCMYK") == 0 || strcmp(cs->u.name, "CMYK") == 0) nc = 4;
            else nc = 3;
        } else if (cs->type == PGB_OBJ_ARRAY && cs->u.arr.len >= 1 && cs->u.arr.items[0]->type == PGB_OBJ_NAME) {
            const char *t = cs->u.arr.items[0]->u.name;
            if (strcmp(t, "DeviceGray") == 0 || strcmp(t, "CalGray") == 0 || strcmp(t, "Separation") == 0 || strcmp(t, "Indexed") == 0 || strcmp(t, "I") == 0) nc = 1;
            else if (strcmp(t, "DeviceCMYK") == 0) nc = 4;
            else if (strcmp(t, "DeviceRGB") == 0 || strcmp(t, "CalRGB") == 0 || strcmp(t, "Lab") == 0) nc = 3;
            else if (strcmp(t, "DeviceN") == 0 && cs->u.arr.len >= 2) {
                bool no = false;
                pgb_obj *names = pgb_resolve(doc, cs->u.arr.items[1], &no);
                if (names && names->type == PGB_OBJ_ARRAY) nc = (int)names->u.arr.len;
                if (no) pgb_obj_free(names);
            } else if (strcmp(t, "ICCBased") == 0 && cs->u.arr.len >= 2) {
                bool io = false;
                pgb_obj *icc = pgb_resolve(doc, cs->u.arr.items[1], &io);
                int64_t n = 3;
                if (icc) pgb_obj_as_int(pgb_dict_get(icc, "N"), &n);
                nc = (int)n;
                if (io) pgb_obj_free(icc);
            }
        }
    }
    if (owned) pgb_obj_free(cs);
    return nc < 1 ? 1 : (nc > 16 ? 16 : nc);
}

static bool eval_cs_obj_rgb(pgb_doc *doc, const pgb_obj *cs_raw,
                            const double *comps, int n_comps,
                            float *or_, float *og_, float *ob_, int depth) {
    if (!cs_raw || depth > 4) return false;
    bool owned = false;
    pgb_obj *cs = pgb_resolve(doc, (pgb_obj *)cs_raw, &owned);
    if (!cs) return false;
    bool ok = false;

    if (cs->type == PGB_OBJ_NAME) {
        const char *nm = cs->u.name;
        if ((strcmp(nm, "DeviceRGB") == 0 || strcmp(nm, "RGB") == 0) && n_comps >= 3) {
            *or_ = (float)pgb_clampd(comps[0], 0.0, 1.0);
            *og_ = (float)pgb_clampd(comps[1], 0.0, 1.0);
            *ob_ = (float)pgb_clampd(comps[2], 0.0, 1.0);
            ok = true;
        } else if ((strcmp(nm, "DeviceGray") == 0 || strcmp(nm, "G") == 0) && n_comps >= 1) {
            float g = (float)pgb_clampd(comps[0], 0.0, 1.0);
            *or_ = *og_ = *ob_ = g;
            ok = true;
        } else if ((strcmp(nm, "DeviceCMYK") == 0 || strcmp(nm, "CMYK") == 0) && n_comps >= 4) {
            double c = comps[0], m = comps[1], y = comps[2], k = comps[3];
            *or_ = (float)pgb_clampd((1.0 - c) * (1.0 - k), 0.0, 1.0);
            *og_ = (float)pgb_clampd((1.0 - m) * (1.0 - k), 0.0, 1.0);
            *ob_ = (float)pgb_clampd((1.0 - y) * (1.0 - k), 0.0, 1.0);
            ok = true;
        }
    } else if (cs->type == PGB_OBJ_ARRAY && cs->u.arr.len >= 1 && cs->u.arr.items[0]->type == PGB_OBJ_NAME) {
        const char *tag = cs->u.arr.items[0]->u.name;
        if (strcmp(tag, "DeviceRGB") == 0 || strcmp(tag, "CalRGB") == 0) {
            if (n_comps >= 3) {
                *or_ = (float)pgb_clampd(comps[0], 0.0, 1.0);
                *og_ = (float)pgb_clampd(comps[1], 0.0, 1.0);
                *ob_ = (float)pgb_clampd(comps[2], 0.0, 1.0);
                ok = true;
            }
        } else if (strcmp(tag, "DeviceGray") == 0 || strcmp(tag, "CalGray") == 0) {
            if (n_comps >= 1) {
                float g = (float)pgb_clampd(comps[0], 0.0, 1.0);
                *or_ = *og_ = *ob_ = g;
                ok = true;
            }
        } else if (strcmp(tag, "DeviceCMYK") == 0) {
            if (n_comps >= 4) {
                double c = comps[0], m = comps[1], y = comps[2], k = comps[3];
                *or_ = (float)pgb_clampd((1.0 - c) * (1.0 - k), 0.0, 1.0);
                *og_ = (float)pgb_clampd((1.0 - m) * (1.0 - k), 0.0, 1.0);
                *ob_ = (float)pgb_clampd((1.0 - y) * (1.0 - k), 0.0, 1.0);
                ok = true;
            }
        } else if (strcmp(tag, "Lab") == 0 && cs->u.arr.len >= 2 && n_comps >= 3) {
            bool do_ = false;
            pgb_obj *dict = pgb_resolve(doc, cs->u.arr.items[1], &do_);
            double xw = 0.9505, yw = 1.0, zw = 1.089;
            double amin = -100.0, amax = 100.0, bmin = -100.0, bmax = 100.0;
            if (dict && dict->type == PGB_OBJ_DICT) {
                pgb_obj *wp = pgb_dict_get(dict, "WhitePoint");
                if (wp && wp->type == PGB_OBJ_ARRAY && wp->u.arr.len >= 3) {
                    pgb_obj_as_num(wp->u.arr.items[0], &xw);
                    pgb_obj_as_num(wp->u.arr.items[1], &yw);
                    pgb_obj_as_num(wp->u.arr.items[2], &zw);
                }
                pgb_obj *rg = pgb_dict_get(dict, "Range");
                if (rg && rg->type == PGB_OBJ_ARRAY && rg->u.arr.len >= 4) {
                    pgb_obj_as_num(rg->u.arr.items[0], &amin);
                    pgb_obj_as_num(rg->u.arr.items[1], &amax);
                    pgb_obj_as_num(rg->u.arr.items[2], &bmin);
                    pgb_obj_as_num(rg->u.arr.items[3], &bmax);
                }
            }
            if (do_) pgb_obj_free(dict);
            double L = pgb_clampd(comps[0], 0.0, 100.0);
            double a = pgb_clampd(comps[1], amin, amax);
            double b = pgb_clampd(comps[2], bmin, bmax);
            double M = (L + 16.0) / 116.0;
            double X = xw * lab_g(M + a / 500.0);
            double Y = yw * lab_g(M);
            double Z = zw * lab_g(M - b / 200.0);
            double rl =  3.2404542 * X - 1.5371385 * Y - 0.4985314 * Z;
            double gl = -0.9692660 * X + 1.8760108 * Y + 0.0415560 * Z;
            double bl =  0.0556434 * X - 0.2040259 * Y + 1.0572252 * Z;
            *or_ = (float)linear_to_srgb(rl);
            *og_ = (float)linear_to_srgb(gl);
            *ob_ = (float)linear_to_srgb(bl);
            ok = true;
        } else if ((strcmp(tag, "Separation") == 0 || strcmp(tag, "DeviceN") == 0) && cs->u.arr.len >= 4) {
            double alt_out[8] = {0};
            int n_alt = eval_pdf_function(doc, cs->u.arr.items[3], comps, n_comps, alt_out, 8, 0);
            if (n_alt > 0) {
                ok = eval_cs_obj_rgb(doc, cs->u.arr.items[2], alt_out, n_alt, or_, og_, ob_, depth + 1);
            }
        } else if ((strcmp(tag, "Indexed") == 0 || strcmp(tag, "I") == 0) && cs->u.arr.len >= 4 && n_comps >= 1) {
            int64_t hival = 255;
            pgb_obj_as_int(cs->u.arr.items[2], &hival);
            if (hival < 0) hival = 0;
            if (hival > 255) hival = 255;
            int idx = (int)llround(comps[0]);
            if (idx < 0) idx = 0;
            if (idx > (int)hival) idx = (int)hival;
            int base_nc = cs_num_comps(doc, cs->u.arr.items[1], depth + 1);
            bool lo = false;
            pgb_obj *lookup = pgb_resolve(doc, cs->u.arr.items[3], &lo);
            const uint8_t *lbytes = NULL;
            uint8_t *lalloc = NULL;
            size_t llen = 0;
            if (lookup && lookup->type == PGB_OBJ_STRING) {
                lbytes = lookup->u.str.bytes; llen = lookup->u.str.len;
            } else if (lookup && lookup->type == PGB_OBJ_STREAM) {
                if (pgb_decode_stream(doc, lookup, 1, &lalloc, &llen) == 0) lbytes = lalloc;
            }
            if (lbytes && (size_t)(idx + 1) * (size_t)base_nc <= llen) {
                double bc[8] = {0};
                for (int k = 0; k < base_nc && k < 8; k++) {
                    bc[k] = (double)lbytes[(size_t)idx * (size_t)base_nc + (size_t)k] / 255.0;
                }
                ok = eval_cs_obj_rgb(doc, cs->u.arr.items[1], bc, base_nc, or_, og_, ob_, depth + 1);
            }
            free(lalloc);
            if (lo) pgb_obj_free(lookup);
        } else if (strcmp(tag, "ICCBased") == 0 && cs->u.arr.len >= 2) {
            int nc = cs_num_comps(doc, cs, depth + 1);
            if (nc == 1 && n_comps >= 1) { *or_ = *og_ = *ob_ = (float)pgb_clampd(comps[0], 0.0, 1.0); ok = true; }
            else if (nc == 3 && n_comps >= 3) {
                *or_ = (float)pgb_clampd(comps[0], 0.0, 1.0);
                *og_ = (float)pgb_clampd(comps[1], 0.0, 1.0);
                *ob_ = (float)pgb_clampd(comps[2], 0.0, 1.0);
                ok = true;
            } else if (nc == 4 && n_comps >= 4) {
                double c = comps[0], m = comps[1], y = comps[2], k = comps[3];
                *or_ = (float)pgb_clampd((1.0 - c) * (1.0 - k), 0.0, 1.0);
                *og_ = (float)pgb_clampd((1.0 - m) * (1.0 - k), 0.0, 1.0);
                *ob_ = (float)pgb_clampd((1.0 - y) * (1.0 - k), 0.0, 1.0);
                ok = true;
            }
        }
    }

    if (owned) pgb_obj_free(cs);
    return ok;
}

static bool eval_named_cs_rgb(render_ctx *rc, const char *cs_name,
                              const double *comps, int n_comps,
                              float *or_, float *og_, float *ob_) {
    if (!cs_name || !cs_name[0]) return false;
    if (strcmp(cs_name, "DeviceRGB") == 0) {
        if (n_comps >= 3) {
            *or_ = (float)pgb_clampd(comps[0], 0.0, 1.0);
            *og_ = (float)pgb_clampd(comps[1], 0.0, 1.0);
            *ob_ = (float)pgb_clampd(comps[2], 0.0, 1.0);
            return true;
        }
        return false;
    }
    if (strcmp(cs_name, "DeviceGray") == 0) {
        if (n_comps >= 1) {
            *or_ = *og_ = *ob_ = (float)pgb_clampd(comps[0], 0.0, 1.0);
            return true;
        }
        return false;
    }
    if (strcmp(cs_name, "DeviceCMYK") == 0) {
        if (n_comps >= 4) {
            double c = comps[0], m = comps[1], y = comps[2], k = comps[3];
            *or_ = (float)pgb_clampd((1.0 - c) * (1.0 - k), 0.0, 1.0);
            *og_ = (float)pgb_clampd((1.0 - m) * (1.0 - k), 0.0, 1.0);
            *ob_ = (float)pgb_clampd((1.0 - y) * (1.0 - k), 0.0, 1.0);
            return true;
        }
        return false;
    }
    if (!rc->resources) return false;
    pgb_obj *csd = pgb_dict_get(rc->resources, "ColorSpace");
    bool cd_o = false;
    csd = pgb_resolve(rc->doc, csd, &cd_o);
    bool ok = false;
    if (csd && csd->type == PGB_OBJ_DICT) {
        pgb_obj *cso = pgb_dict_get(csd, cs_name);
        if (cso) ok = eval_cs_obj_rgb(rc->doc, cso, comps, n_comps, or_, og_, ob_, 0);
    }
    if (cd_o) pgb_obj_free(csd);
    return ok;
}

static int render_image_xobject(render_ctx *rc, const pgb_obj *img_obj) {
    int64_t iw = 0, ih = 0, bpc = 8;
    pgb_obj_as_int(pgb_dict_get(img_obj, "Width"), &iw);
    pgb_obj_as_int(pgb_dict_get(img_obj, "Height"), &ih);
    pgb_obj_as_int(pgb_dict_get(img_obj, "BitsPerComponent"), &bpc);
    pgb_obj *im_mask = pgb_dict_get(img_obj, "ImageMask");
    bool is_image_mask = (im_mask && im_mask->type == PGB_OBJ_BOOL && im_mask->u.b);
    if (is_image_mask) bpc = 1;
    if (iw <= 0 || ih <= 0 || iw > 100000 || ih > 100000 ||
        (bpc != 1 && bpc != 2 && bpc != 4 && bpc != 8)) return -1;

    int ncomp = is_image_mask ? 1 : 3;
    bool cs_simple = false;
    pgb_obj *cs_raw = pgb_dict_get(img_obj, "ColorSpace");
    bool cs_owned = false;
    pgb_obj *cs = is_image_mask ? NULL : pgb_resolve(rc->doc, cs_raw, &cs_owned);
    if (cs && cs->type == PGB_OBJ_NAME && rc->resources) {
        /* ColorSpace name might reference /Resources /ColorSpace */
        if (strcmp(cs->u.name, "DeviceRGB") != 0 && strcmp(cs->u.name, "DeviceGray") != 0 &&
            strcmp(cs->u.name, "DeviceCMYK") != 0) {
            bool cdo = false;
            pgb_obj *csd = pgb_resolve(rc->doc, pgb_dict_get(rc->resources, "ColorSpace"), &cdo);
            if (csd && csd->type == PGB_OBJ_DICT) {
                pgb_obj *lu = pgb_dict_get(csd, cs->u.name);
                if (lu) {
                    bool lo = false;
                    pgb_obj *res_cs = pgb_resolve(rc->doc, lu, &lo);
                    if (res_cs) {
                        if (cs_owned) pgb_obj_free(cs);
                        cs = res_cs;
                        cs_owned = lo;
                    }
                }
            }
            if (cdo) pgb_obj_free(csd);
        }
    }
    if (cs) {
        if (cs->type == PGB_OBJ_NAME) {
            if (strcmp(cs->u.name, "DeviceRGB") == 0 || strcmp(cs->u.name, "RGB") == 0 || strcmp(cs->u.name, "CalRGB") == 0) {
                ncomp = 3; cs_simple = true;
            } else if (strcmp(cs->u.name, "DeviceGray") == 0 || strcmp(cs->u.name, "G") == 0 || strcmp(cs->u.name, "CalGray") == 0) {
                ncomp = 1; cs_simple = true;
            } else if (strcmp(cs->u.name, "DeviceCMYK") == 0 || strcmp(cs->u.name, "CMYK") == 0) {
                ncomp = 4; cs_simple = true;
            }
        } else if (cs->type == PGB_OBJ_ARRAY && cs->u.arr.len >= 1 && cs->u.arr.items[0]->type == PGB_OBJ_NAME) {
            const char *tag = cs->u.arr.items[0]->u.name;
            if (strcmp(tag, "DeviceRGB") == 0 || strcmp(tag, "RGB") == 0 || strcmp(tag, "CalRGB") == 0) {
                ncomp = 3; cs_simple = true;
            } else if (strcmp(tag, "DeviceGray") == 0 || strcmp(tag, "G") == 0 || strcmp(tag, "CalGray") == 0) {
                ncomp = 1; cs_simple = true;
            } else if (strcmp(tag, "DeviceCMYK") == 0 || strcmp(tag, "CMYK") == 0) {
                ncomp = 4; cs_simple = true;
            } else if (strcmp(tag, "ICCBased") == 0) {
                ncomp = cs_num_comps(rc->doc, cs, 0);
                if (ncomp == 1 || ncomp == 3 || ncomp == 4) cs_simple = true;
            } else {
                ncomp = cs_num_comps(rc->doc, cs, 0);
            }
        } else {
            ncomp = cs_num_comps(rc->doc, cs, 0);
        }
    } else if (!is_image_mask) {
        cs_simple = true;
    }

    /* Certify identity /Decode array and read decode bounds */
    bool decode_identity = true;
    double dec_bounds[16];
    for (int i = 0; i < 8; i++) { dec_bounds[i * 2] = 0.0; dec_bounds[i * 2 + 1] = 1.0; }
    pgb_obj *dec_raw = pgb_dict_get(img_obj, "Decode");
    bool dec_owned = false;
    pgb_obj *dec_arr = pgb_resolve(rc->doc, dec_raw, &dec_owned);
    if (dec_arr) {
        if (dec_arr->type != PGB_OBJ_ARRAY || dec_arr->u.arr.len != (size_t)(2 * ncomp)) {
            decode_identity = false;
        } else {
            for (int i = 0; i < ncomp && i < 8; i++) {
                double d0 = 0.0, d1 = 1.0;
                if (!pgb_obj_as_num(dec_arr->u.arr.items[i * 2], &d0) ||
                    !pgb_obj_as_num(dec_arr->u.arr.items[i * 2 + 1], &d1)) {
                    decode_identity = false;
                } else {
                    dec_bounds[i * 2] = d0;
                    dec_bounds[i * 2 + 1] = d1;
                    if (fabs(d0 - 0.0) > 1e-6 || fabs(d1 - 1.0) > 1e-6) decode_identity = false;
                }
            }
        }
    }
    if (dec_owned) pgb_obj_free(dec_arr);

    bool has_img_mask = is_image_mask ||
                        pgb_dict_get(img_obj, "Mask") != NULL ||
                        pgb_dict_get(img_obj, "SMask") != NULL;

    gs_state *g = &rc->stk[rc->sp];
    pgb_mat ctm = g->ctm;

    /* General axis-aligned streaming giant image path: supports ALL 8 dihedral orientations
     * (0/90/180/270 + flip), arbitrary margins/positions, linear /Decode, and viewport/clip row skip! */
    double x0, y0, x1, y1;
    pgb_mat_apply(ctm, 0.0, 0.0, &x0, &y0);
    pgb_mat_apply(ctm, 1.0, 1.0, &x1, &y1);
    bool aa_norm = (fabs(ctm.b) < 1e-4 && fabs(ctm.c) < 1e-4);
    bool aa_swap = (!aa_norm && fabs(ctm.a) < 1e-4 && fabs(ctm.d) < 1e-4);
    bool axis_aligned = (aa_norm || aa_swap);
    uint64_t total_px = (uint64_t)iw * (uint64_t)ih;
    double rx0 = fmin(x0, x1), rx1 = fmax(x0, x1);
    double ry0 = fmin(y0, y1), ry1 = fmax(y0, y1);
    int ox0 = (int)floor(rx0 + 1e-6), ox1 = (int)ceil(rx1 - 1e-6);
    int oy0 = (int)floor(ry0 + 1e-6), oy1 = (int)ceil(ry1 - 1e-6);
    int dw = ox1 - ox0, dh = oy1 - oy0;

    if (!rc->grp && bpc == 8 && cs_simple && !has_img_mask && axis_aligned && total_px >= 4000000ULL &&
        dw >= 1 && dh >= 1 && dw <= 16384 && dh <= 16384) {
        if (cs_owned) pgb_obj_free(cs);
        if (ox1 <= 0 || ox0 >= rc->surf->w || oy1 <= 0 || oy0 >= rc->surf->h) return 0;
        giant_img_ctx gi;
        memset(&gi, 0, sizeof(gi));
        gi.src_w = (int)iw;
        gi.src_h = (int)ih;
        gi.dst_x0 = ox0;
        gi.dst_y0 = oy0;
        gi.dst_w = dw;
        gi.dst_h = dh;
        gi.swap_xy = aa_swap;
        gi.bin_x_cnt = aa_swap ? dh : dw;
        gi.bin_y_cnt = aa_swap ? dw : dh;
        gi.ncomp = ncomp;
        gi.src_row_bytes = (size_t)iw * (size_t)ncomp;
        if (!aa_swap) {
            gi.flip_x = (ctm.a < 0.0);
            gi.flip_y = (ctm.d > 0.0);
        } else {
            gi.flip_x = (ctm.b < 0.0);
            gi.flip_y = (ctm.c > 0.0);
        }
        gi.has_decode = !decode_identity;
        for (int i = 0; i < 8; i++) gi.dec[i] = dec_bounds[i];
        gi.dst = rc->surf;
        gi.alpha = g->ca;
        gi.bm = g->bm;
        gi.smask = g->smask;

        /* Compute visible dy range [vis_dy0, vis_dy1) against viewport & optional rect clip */
        int v_lo = 0, v_hi = gi.bin_y_cnt;
        int clip_lo_px = 0, clip_hi_px = aa_swap ? rc->surf->w : rc->surf->h;
        if (rc->surf->clip && g->clip_is_rect) {
            int clo = (int)floorf(aa_swap ? g->clip_x0 : g->clip_y0);
            int chi = (int)ceilf(aa_swap ? g->clip_x1 : g->clip_y1);
            if (clo > clip_lo_px) clip_lo_px = clo;
            if (chi < clip_hi_px) clip_hi_px = chi;
        }
        int base_px = aa_swap ? ox0 : oy0;
        if (!gi.flip_y) {
            int a = clip_lo_px - base_px;
            int b = clip_hi_px - base_px;
            if (a > v_lo) v_lo = a;
            if (b < v_hi) v_hi = b;
        } else {
            int a = base_px + gi.bin_y_cnt - clip_hi_px;
            int b = base_px + gi.bin_y_cnt - clip_lo_px;
            if (a > v_lo) v_lo = a;
            if (b < v_hi) v_hi = b;
        }
        if (v_lo >= v_hi) return 0;
        gi.vis_dy0 = v_lo;
        gi.vis_dy1 = v_hi;

        for (int i = 0; i < PGB_GIANT_MAX_WORKERS; i++) gi.workers[i].cur_dy = -1;
        pthread_mutex_init(&gi.mu, NULL);

        int bx_cnt = gi.bin_x_cnt;
        gi.bin_x0 = (int *)malloc((size_t)bx_cnt * sizeof(int));
        gi.bin_x1 = (int *)malloc((size_t)bx_cnt * sizeof(int));
        for (int dx = 0; dx < bx_cnt; dx++) {
            int s0 = (int)(((uint64_t)dx * (uint64_t)iw) / (uint64_t)bx_cnt);
            int s1 = (int)(((uint64_t)(dx + 1) * (uint64_t)iw) / (uint64_t)bx_cnt);
            if (s1 <= s0) s1 = s0 + 1;
            if (s1 > (int)iw) s1 = (int)iw;
            gi.bin_x0[dx] = s0;
            gi.bin_x1[dx] = s1;
        }

        int pred = 1;
        bool is_enc = (rc->doc->crypt && rc->doc->crypt->active);
        if (!is_enc && pgb_stream_is_flate(img_obj, &pred, NULL, NULL, NULL) && pred <= 1) {
            if (rc->doc->fd >= 0) {
                pgb_inflate_zlib_parallel_stream_fd_par(rc->doc->fd, img_obj->u.stm.data_off,
                                                        img_obj->u.stm.data_len, rc->nthreads,
                                                        giant_img_par_cb, &gi);
            } else {
                const uint8_t *raw = rc->doc->map + img_obj->u.stm.data_off;
                pgb_inflate_zlib_parallel_stream_par(raw, img_obj->u.stm.data_len, rc->nthreads,
                                                     giant_img_par_cb, &gi);
            }
        } else {
            uint8_t *dec = NULL; size_t dlen = 0;
            if (pgb_decode_stream(rc->doc, img_obj, rc->nthreads, &dec, &dlen) == 0) {
                giant_img_par_cb(dec, dlen, 0, 0, &gi);
                free(dec);
            }
        }

        for (int wi = 0; wi < PGB_GIANT_MAX_WORKERS; wi++) {
            giant_flush_worker_to_slot(&gi, &gi.workers[wi]);
            free(gi.workers[wi].r); free(gi.workers[wi].g);
            free(gi.workers[wi].b); free(gi.workers[wi].k); free(gi.workers[wi].c);
        }
        for (int si = 0; si < gi.slots_cap; si++) {
            if (gi.slots[si].dy >= 0) {
                giant_write_dst_row(&gi, gi.slots[si].dy,
                                    gi.slots[si].r, gi.slots[si].g,
                                    gi.slots[si].b, gi.slots[si].k, gi.slots[si].c);
            }
            free(gi.slots[si].r); free(gi.slots[si].g);
            free(gi.slots[si].b); free(gi.slots[si].k); free(gi.slots[si].c);
        }
        free(gi.slots);
        pthread_mutex_destroy(&gi.mu);
        free(gi.bin_x0); free(gi.bin_x1);
        return 0;
    }

    /* General small image, ImageMask, Color-Key Mask, & Image /SMask path */
    if (total_px > 16777216ULL) { if (cs_owned) pgb_obj_free(cs); return -1; }
    uint8_t *dec = NULL; size_t dlen = 0;
    if (pgb_decode_stream(rc->doc, img_obj, rc->nthreads, &dec, &dlen) != 0) {
        if (cs_owned) pgb_obj_free(cs);
        return -1;
    }
    pgb_surface src = pgb_surface_create((int)iw, (int)ih, 0);
    if (!src.rgba) { free(dec); if (cs_owned) pgb_obj_free(cs); return -1; }

    /* Resolve /SMask (ISO §11.6.5.1 overrides /Mask) and /Mask (ISO §8.9.6.3-4) */
    bool sm_owned = false;
    pgb_obj *img_sm = (!is_image_mask) ? pgb_resolve(rc->doc, pgb_dict_get(img_obj, "SMask"), &sm_owned) : NULL;
    bool has_img_smask = (img_sm && img_sm->type == PGB_OBJ_STREAM);

    bool mk_owned = false;
    pgb_obj *img_mk = (!is_image_mask && !has_img_smask)
                          ? pgb_resolve(rc->doc, pgb_dict_get(img_obj, "Mask"), &mk_owned) : NULL;
    bool has_ck_mask = false;
    int64_t ck_min[8] = {0}, ck_max[8] = {0};
    if (img_mk && img_mk->type == PGB_OBJ_ARRAY && img_mk->u.arr.len >= (size_t)(2 * ncomp) && ncomp <= 8) {
        has_ck_mask = true;
        for (int c = 0; c < ncomp; c++) {
            if (!pgb_obj_as_int(img_mk->u.arr.items[c * 2], &ck_min[c]) ||
                !pgb_obj_as_int(img_mk->u.arr.items[c * 2 + 1], &ck_max[c])) {
                has_ck_mask = false;
                break;
            }
        }
    }

    if (is_image_mask) {
        size_t row_bytes = ((size_t)iw + 7u) / 8u;
        uint8_t fr = pgb_f2u8(g->fr), fg = pgb_f2u8(g->fg), fb = pgb_f2u8(g->fb);
        double d0 = dec_bounds[0], d1 = dec_bounds[1];
        for (int64_t y = 0; y < ih; y++) {
            size_t roff = (size_t)y * row_bytes;
            if (roff >= dlen) break;
            for (int64_t x = 0; x < iw; x++) {
                size_t bi = roff + (size_t)(x >> 3);
                if (bi >= dlen) break;
                int bit = (dec[bi] >> (7 - (x & 7))) & 1;
                double val = d0 + (double)bit * (d1 - d0);
                size_t pi = ((size_t)y * (size_t)iw + (size_t)x) * 4u;
                if (val < 0.5) {
                    src.rgba[pi + 0] = fr;
                    src.rgba[pi + 1] = fg;
                    src.rgba[pi + 2] = fb;
                    src.rgba[pi + 3] = 255;
                }
            }
        }
    } else if (bpc == 8 && cs_simple && decode_identity && (ncomp == 1 || ncomp == 3)) {
        size_t npx = (size_t)iw * (size_t)ih;
        for (size_t i = 0; i < npx && i * (size_t)ncomp + (size_t)ncomp <= dlen; i++) {
            if (has_ck_mask) {
                bool match = true;
                for (int c = 0; c < ncomp; c++) {
                    int64_t rv = dec[i * (size_t)ncomp + (size_t)c];
                    if (rv < ck_min[c] || rv > ck_max[c]) { match = false; break; }
                }
                if (match) continue; /* alpha remains 0 */
            }
            if (ncomp == 3) {
                src.rgba[i * 4 + 0] = dec[i * 3 + 0];
                src.rgba[i * 4 + 1] = dec[i * 3 + 1];
                src.rgba[i * 4 + 2] = dec[i * 3 + 2];
            } else {
                src.rgba[i * 4 + 0] = src.rgba[i * 4 + 1] = src.rgba[i * 4 + 2] = dec[i];
            }
            src.rgba[i * 4 + 3] = 255;
        }
    } else {
        /* General bpc (1/2/4/8) + arbitrary /Decode + arbitrary /ColorSpace + raw Color-Key Mask */
        size_t row_bits = (size_t)iw * (size_t)ncomp * (size_t)bpc;
        size_t row_bytes = (row_bits + 7u) / 8u;
        uint32_t mask = (1u << bpc) - 1u;
        double inv_max = 1.0 / (double)mask;
        bool is_indexed = (cs && cs->type == PGB_OBJ_ARRAY && cs->u.arr.len >= 1 &&
                           cs->u.arr.items[0]->type == PGB_OBJ_NAME &&
                           (strcmp(cs->u.arr.items[0]->u.name, "Indexed") == 0 ||
                            strcmp(cs->u.arr.items[0]->u.name, "I") == 0));
        for (int64_t y = 0; y < ih; y++) {
            size_t roff = (size_t)y * row_bytes;
            if (roff >= dlen) break;
            for (int64_t x = 0; x < iw; x++) {
                double cv[8] = {0};
                bool ck_hit = has_ck_mask;
                for (int c = 0; c < ncomp && c < 8; c++) {
                    size_t bit_idx = ((size_t)x * (size_t)ncomp + (size_t)c) * (size_t)bpc;
                    size_t bi = roff + (bit_idx >> 3);
                    uint32_t raw = 0;
                    if (bi < dlen) {
                        int sh = 8 - (int)bpc - (int)(bit_idx & 7u);
                        raw = (dec[bi] >> sh) & mask;
                    }
                    if (ck_hit && ((int64_t)raw < ck_min[c] || (int64_t)raw > ck_max[c])) {
                        ck_hit = false;
                    }
                    if (is_indexed && decode_identity) {
                        cv[c] = (double)raw;
                    } else {
                        cv[c] = dec_bounds[c * 2] + ((double)raw * inv_max) * (dec_bounds[c * 2 + 1] - dec_bounds[c * 2]);
                    }
                }
                if (ck_hit) continue; /* raw integer sample matched /Mask -> transparent */
                float r = 0, gr = 0, b = 0;
                if (cs) {
                    eval_cs_obj_rgb(rc->doc, cs, cv, ncomp, &r, &gr, &b, 0);
                } else if (ncomp == 1) {
                    r = gr = b = (float)pgb_clampd(cv[0], 0.0, 1.0);
                } else {
                    r = (float)pgb_clampd(cv[0], 0.0, 1.0);
                    gr = (float)pgb_clampd(cv[1], 0.0, 1.0);
                    b = (float)pgb_clampd(cv[2], 0.0, 1.0);
                }
                size_t pi = ((size_t)y * (size_t)iw + (size_t)x) * 4u;
                src.rgba[pi + 0] = pgb_f2u8(r);
                src.rgba[pi + 1] = pgb_f2u8(gr);
                src.rgba[pi + 2] = pgb_f2u8(b);
                src.rgba[pi + 3] = 255;
            }
        }
    }
    free(dec);

    /* Apply Image /SMask stream (ISO 32000-1 §11.6.5.1-3: 1/2/4/8 bpc + /Decode + /Matte) */
    if (has_img_smask) {
        int64_t smw = 0, smh = 0, smbpc = 8;
        pgb_obj_as_int(pgb_dict_get(img_sm, "Width"), &smw);
        pgb_obj_as_int(pgb_dict_get(img_sm, "Height"), &smh);
        pgb_obj_as_int(pgb_dict_get(img_sm, "BitsPerComponent"), &smbpc);
        if (smw > 0 && smh > 0 && (uint64_t)smw * (uint64_t)smh <= 16777216ULL &&
            (smbpc == 1 || smbpc == 2 || smbpc == 4 || smbpc == 8)) {
            double sm_d0 = 0.0, sm_d1 = 1.0;
            bool smdo = false;
            pgb_obj *sdec = pgb_resolve(rc->doc, pgb_dict_get(img_sm, "Decode"), &smdo);
            if (sdec && sdec->type == PGB_OBJ_ARRAY && sdec->u.arr.len >= 2) {
                pgb_obj_as_num(sdec->u.arr.items[0], &sm_d0);
                pgb_obj_as_num(sdec->u.arr.items[1], &sm_d1);
            }
            if (smdo) pgb_obj_free(sdec);

            bool has_matte = false;
            float mr = 0.0f, mg = 0.0f, mb = 0.0f;
            bool mato = false;
            pgb_obj *matte = pgb_resolve(rc->doc, pgb_dict_get(img_sm, "Matte"), &mato);
            if (matte && matte->type == PGB_OBJ_ARRAY && matte->u.arr.len >= 1) {
                double mv[8] = {0};
                int mnc = (int)matte->u.arr.len;
                if (mnc > 8) mnc = 8;
                for (int i = 0; i < mnc; i++) pgb_obj_as_num(matte->u.arr.items[i], &mv[i]);
                if (cs && eval_cs_obj_rgb(rc->doc, cs, mv, mnc, &mr, &mg, &mb, 0)) {
                    has_matte = true;
                } else if (mnc >= 3) {
                    mr = (float)pgb_clampd(mv[0], 0.0, 1.0);
                    mg = (float)pgb_clampd(mv[1], 0.0, 1.0);
                    mb = (float)pgb_clampd(mv[2], 0.0, 1.0);
                    has_matte = true;
                } else {
                    mr = mg = mb = (float)pgb_clampd(mv[0], 0.0, 1.0);
                    has_matte = true;
                }
            }
            if (mato) pgb_obj_free(matte);

            uint8_t *sdata = NULL; size_t slen = 0;
            if (pgb_decode_stream(rc->doc, img_sm, 1, &sdata, &slen) == 0) {
                size_t srb = ((size_t)smw * (size_t)smbpc + 7u) / 8u;
                uint32_t smask_bits = (1u << smbpc) - 1u;
                double sinv = 1.0 / (double)smask_bits;
                for (int64_t y = 0; y < ih; y++) {
                    int64_t sy = (y * smh) / ih;
                    size_t sroff = (size_t)sy * srb;
                    for (int64_t x = 0; x < iw; x++) {
                        int64_t sx = (x * smw) / iw;
                        size_t bit_idx = (size_t)sx * (size_t)smbpc;
                        size_t bi = sroff + (bit_idx >> 3);
                        uint32_t raw = 0;
                        if (bi < slen) {
                            int sh = 8 - (int)smbpc - (int)(bit_idx & 7u);
                            raw = (sdata[bi] >> sh) & smask_bits;
                        }
                        double am = pgb_clampd(sm_d0 + ((double)raw * sinv) * (sm_d1 - sm_d0), 0.0, 1.0);
                        size_t pi = ((size_t)y * (size_t)iw + (size_t)x) * 4u;
                        if (am <= 1e-6) {
                            src.rgba[pi + 0] = src.rgba[pi + 1] = src.rgba[pi + 2] = src.rgba[pi + 3] = 0;
                        } else {
                            double cr = (double)src.rgba[pi + 0] / 255.0;
                            double cg = (double)src.rgba[pi + 1] / 255.0;
                            double cb = (double)src.rgba[pi + 2] / 255.0;
                            if (has_matte) {
                                cr = pgb_clampd(mr + (cr - mr) / am, 0.0, 1.0);
                                cg = pgb_clampd(mg + (cg - mg) / am, 0.0, 1.0);
                                cb = pgb_clampd(mb + (cb - mb) / am, 0.0, 1.0);
                            }
                            src.rgba[pi + 0] = pgb_f2u8(cr * am);
                            src.rgba[pi + 1] = pgb_f2u8(cg * am);
                            src.rgba[pi + 2] = pgb_f2u8(cb * am);
                            src.rgba[pi + 3] = pgb_f2u8(am);
                        }
                    }
                }
                free(sdata);
            }
        }
    } else if (img_mk && img_mk->type == PGB_OBJ_STREAM) {
        /* Explicit stencil ImageMask stream (ISO 32000-1 §8.9.6.3) */
        int64_t mw = 0, mh = 0;
        pgb_obj_as_int(pgb_dict_get(img_mk, "Width"), &mw);
        pgb_obj_as_int(pgb_dict_get(img_mk, "Height"), &mh);
        if (mw > 0 && mh > 0 && (uint64_t)mw * (uint64_t)mh <= 16777216ULL) {
            double md0 = 0.0, md1 = 1.0;
            bool mdo = false;
            pgb_obj *mdec = pgb_resolve(rc->doc, pgb_dict_get(img_mk, "Decode"), &mdo);
            if (mdec && mdec->type == PGB_OBJ_ARRAY && mdec->u.arr.len >= 2) {
                pgb_obj_as_num(mdec->u.arr.items[0], &md0);
                pgb_obj_as_num(mdec->u.arr.items[1], &md1);
            }
            if (mdo) pgb_obj_free(mdec);
            uint8_t *mdata = NULL; size_t mlen = 0;
            if (pgb_decode_stream(rc->doc, img_mk, 1, &mdata, &mlen) == 0) {
                size_t mrb = ((size_t)mw + 7u) / 8u;
                for (int64_t y = 0; y < ih; y++) {
                    int64_t my = (y * mh) / ih;
                    size_t mroff = (size_t)my * mrb;
                    for (int64_t x = 0; x < iw; x++) {
                        int64_t mx = (x * mw) / iw;
                        size_t bi = mroff + (size_t)(mx >> 3);
                        int bit = (bi < mlen) ? ((mdata[bi] >> (7 - (mx & 7))) & 1) : 1;
                        double val = md0 + (double)bit * (md1 - md0);
                        if (val >= 0.5) {
                            size_t pi = ((size_t)y * (size_t)iw + (size_t)x) * 4u;
                            src.rgba[pi + 0] = src.rgba[pi + 1] = src.rgba[pi + 2] = src.rgba[pi + 3] = 0;
                        }
                    }
                }
                free(mdata);
            }
        }
    }

    if (sm_owned) pgb_obj_free(img_sm);
    if (mk_owned) pgb_obj_free(img_mk);
    if (cs_owned) pgb_obj_free(cs);

    /* Map src pixel (px, py) -> unit square (px/iw, 1 - py/ih) -> ctm */
    pgb_mat img_to_unit = { 1.0 / (double)iw, 0.0, 0.0, -1.0 / (double)ih, 0.0, 1.0 };
    pgb_mat src_to_dst = pgb_mat_mul(img_to_unit, ctm);
    if (rc->grp) {
        pgb_surface obj = pgb_surface_create(rc->surf->w, rc->surf->h, 0);
        if (obj.rgba) {
            obj.clip = rc->surf->clip;
            pgb_composite_surface(&obj, &src, src_to_dst, 1.0, PGB_BM_NORMAL, NULL, rc->nthreads);
            obj.clip = NULL;
            group_commit_object(rc->grp, &obj, false, 0, 0, 0, g->ca, g->bm, g->smask);
            pgb_surface_free(&obj);
        }
    } else {
        pgb_composite_surface(rc->surf, &src, src_to_dst, g->ca, g->bm, g->smask, rc->nthreads);
    }
    pgb_surface_free(&src);
    return 0;
}

/* ============================================================================
 * Shadings: Type 1 (Function-Based), Type 2 (Axial), Type 3 (Radial), Type 5 (Mesh)
 * ============================================================================ */
typedef struct pdf_func_t2 {
    double d0, d1;
    double c0[4], c1[4];
    double N;
    int n_out;
} pdf_func_t2;

static bool load_func_t2(pgb_doc *doc, pgb_obj *fobj, pdf_func_t2 *out) {
    bool owned = false;
    fobj = pgb_resolve(doc, fobj, &owned);
    if (!fobj) return false;
    int64_t ftype = 0;
    pgb_obj_as_int(pgb_dict_get(fobj, "FunctionType"), &ftype);
    if (ftype != 2) { if (owned) pgb_obj_free(fobj); return false; }
    out->d0 = 0.0; out->d1 = 1.0; out->N = 1.0; out->n_out = 1;
    out->c0[0] = 0.0; out->c1[0] = 1.0;
    pgb_obj *dom = pgb_dict_get(fobj, "Domain");
    if (dom && dom->type == PGB_OBJ_ARRAY && dom->u.arr.len >= 2) {
        pgb_obj_as_num(dom->u.arr.items[0], &out->d0);
        pgb_obj_as_num(dom->u.arr.items[1], &out->d1);
    }
    pgb_obj_as_num(pgb_dict_get(fobj, "N"), &out->N);
    pgb_obj *c0 = pgb_dict_get(fobj, "C0");
    if (c0 && c0->type == PGB_OBJ_ARRAY && c0->u.arr.len > 0) {
        out->n_out = (int)c0->u.arr.len;
        if (out->n_out > 4) out->n_out = 4;
        for (int i = 0; i < out->n_out; i++) pgb_obj_as_num(c0->u.arr.items[i], &out->c0[i]);
    }
    pgb_obj *c1 = pgb_dict_get(fobj, "C1");
    if (c1 && c1->type == PGB_OBJ_ARRAY) {
        for (int i = 0; i < out->n_out && i < (int)c1->u.arr.len; i++) pgb_obj_as_num(c1->u.arr.items[i], &out->c1[i]);
    }
    if (owned) pgb_obj_free(fobj);
    return true;
}

typedef struct radial_sh_ctx {
    pgb_surface *surf;
    pgb_mat inv_ctm;
    double x0, y0, r0, x1, y1, r1, dx, dy, dr, A;
    bool ext0, ext1, concentric;
    pdf_func_t2 f2;
    float ca;
    pgb_blend_mode bm;
    bool fast_opaque;
} radial_sh_ctx;

static void radial_sh_band_task(int tile_idx, int wid, void *v) {
    (void)wid;
    radial_sh_ctx *c = (radial_sh_ctx *)v;
    int rows = 16;
    int ty0 = tile_idx * rows;
    int ty1 = ty0 + rows;
    if (ty1 > c->surf->h) ty1 = c->surf->h;
    int W = c->surf->w;
    bool n_is_15 = (fabs(c->f2.N - 1.5) < 1e-9);
    bool n_is_1  = (fabs(c->f2.N - 1.0) < 1e-9);
    pgb_mat m = c->inv_ctm;
    double inv_dr = c->concentric ? (1.0 / c->dr) : 0.0;

    for (int y = ty0; y < ty1; y++) {
        uint8_t *drow = c->surf->rgba + (size_t)y * (size_t)W * 4u;
        const uint8_t *crow = c->surf->clip ? (c->surf->clip + (size_t)y * (size_t)W) : NULL;
        double py = (double)y + 0.5;
        double bx = m.c * py + m.e + m.a * 0.5;
        double by = m.d * py + m.f + m.b * 0.5;
        for (int x = 0; x < W; x++, bx += m.a, by += m.b) {
            double ox = bx - c->x0, oy = by - c->y0;
            double t = -1.0;
            bool valid = false;
            if (c->concentric) {
                double d = sqrt(ox * ox + oy * oy);
                t = (d - c->r0) * inv_dr;
                valid = true;
            } else {
                double B = 2.0 * (ox * c->dx + oy * c->dy + c->r0 * c->dr);
                double C = ox * ox + oy * oy - c->r0 * c->r0;
                double disc = B * B - 4.0 * c->A * C;
                if (disc >= 0.0) {
                    double sd = sqrt(disc);
                    double t_hi = fabs(c->A) > 1e-12 ? ((B + sd) / (2.0 * c->A)) : (C / (B + 1e-12));
                    double t_lo = fabs(c->A) > 1e-12 ? ((B - sd) / (2.0 * c->A)) : t_hi;
                    if (t_hi < t_lo) { double tmp = t_hi; t_hi = t_lo; t_lo = tmp; }
                    if (c->r0 + t_hi * c->dr >= 0.0 && ((t_hi >= 0.0 && t_hi <= 1.0) || (t_hi > 1.0 && c->ext1) || (t_hi < 0.0 && c->ext0))) {
                        t = t_hi; valid = true;
                    } else if (c->r0 + t_lo * c->dr >= 0.0 && ((t_lo >= 0.0 && t_lo <= 1.0) || (t_lo > 1.0 && c->ext1) || (t_lo < 0.0 && c->ext0))) {
                        t = t_lo; valid = true;
                    }
                }
            }
            if (!valid) continue;
            if (t < 0.0) { if (!c->ext0) continue; t = 0.0; }
            if (t > 1.0) { if (!c->ext1) continue; t = 1.0; }
            double s = n_is_1 ? t : (n_is_15 ? (t * sqrt(t)) : pow(t, c->f2.N));
            float r = (float)(c->f2.c0[0] + s * (c->f2.c1[0] - c->f2.c0[0]));
            float gr = c->f2.n_out >= 3 ? (float)(c->f2.c0[1] + s * (c->f2.c1[1] - c->f2.c0[1])) : r;
            float b = c->f2.n_out >= 3 ? (float)(c->f2.c0[2] + s * (c->f2.c1[2] - c->f2.c0[2])) : r;
            if (c->fast_opaque) {
                drow[x * 4 + 0] = pgb_f2u8(r);
                drow[x * 4 + 1] = pgb_f2u8(gr);
                drow[x * 4 + 2] = pgb_f2u8(b);
                drow[x * 4 + 3] = 255;
            } else {
                float eff = c->ca;
                if (crow) eff *= crow[x] * (1.0f / 255.0f);
                uint8_t sa = pgb_f2u8(eff);
                if (sa > 0) {
                    pgb_composite_pixel_premul(drow + x * 4,
                                               pgb_f2u8(r * eff), pgb_f2u8(gr * eff),
                                               pgb_f2u8(b * eff), sa, c->bm);
                }
            }
        }
    }
}

typedef struct axial_sh_ctx {
    pgb_surface *surf;
    pgb_mat inv_ctm;
    double x0, y0, dx, dy, inv_len2;
    double dom0, dom1;
    bool ext0, ext1;
    pdf_func_t2 f2;
    float ca;
    pgb_blend_mode bm;
    const uint8_t *smask;
    bool fast_opaque;
} axial_sh_ctx;

static void axial_sh_band_task(int tile_idx, int wid, void *v) {
    (void)wid;
    axial_sh_ctx *c = (axial_sh_ctx *)v;
    int rows = 16;
    int ty0 = tile_idx * rows;
    int ty1 = ty0 + rows;
    if (ty1 > c->surf->h) ty1 = c->surf->h;
    int W = c->surf->w;
    bool n_is_1 = (fabs(c->f2.N - 1.0) < 1e-9);
    pgb_mat m = c->inv_ctm;
    double fdom_span = c->f2.d1 - c->f2.d0;

    for (int y = ty0; y < ty1; y++) {
        uint8_t *drow = c->surf->rgba + (size_t)y * (size_t)W * 4u;
        const uint8_t *crow = c->surf->clip ? (c->surf->clip + (size_t)y * (size_t)W) : NULL;
        const uint8_t *srow = c->smask ? (c->smask + (size_t)y * (size_t)W) : NULL;
        double py = (double)y + 0.5;
        double bx = m.c * py + m.e + m.a * 0.5;
        double by = m.d * py + m.f + m.b * 0.5;
        for (int x = 0; x < W; x++, bx += m.a, by += m.b) {
            double u = ((bx - c->x0) * c->dx + (by - c->y0) * c->dy) * c->inv_len2;
            if (u < 0.0) { if (!c->ext0) continue; u = 0.0; }
            else if (u > 1.0) { if (!c->ext1) continue; u = 1.0; }
            double t = c->dom0 + u * (c->dom1 - c->dom0);
            double fn_t = (fdom_span > 1e-12) ? pgb_clampd((t - c->f2.d0) / fdom_span, 0.0, 1.0) : 0.0;
            double s = n_is_1 ? fn_t : pow(fn_t, c->f2.N);
            float r = (float)(c->f2.c0[0] + s * (c->f2.c1[0] - c->f2.c0[0]));
            float gr = c->f2.n_out >= 3 ? (float)(c->f2.c0[1] + s * (c->f2.c1[1] - c->f2.c0[1])) : r;
            float b = c->f2.n_out >= 3 ? (float)(c->f2.c0[2] + s * (c->f2.c1[2] - c->f2.c0[2])) : r;
            if (c->fast_opaque) {
                drow[x * 4 + 0] = pgb_f2u8(r);
                drow[x * 4 + 1] = pgb_f2u8(gr);
                drow[x * 4 + 2] = pgb_f2u8(b);
                drow[x * 4 + 3] = 255;
            } else {
                float eff = c->ca;
                if (crow) eff *= crow[x] * (1.0f / 255.0f);
                if (srow) eff *= srow[x] * (1.0f / 255.0f);
                uint8_t sa = pgb_f2u8(eff);
                if (sa > 0) {
                    pgb_composite_pixel_premul(drow + x * 4,
                                               pgb_f2u8(r * eff), pgb_f2u8(gr * eff),
                                               pgb_f2u8(b * eff), sa, c->bm);
                }
            }
        }
    }
}

static int render_shading_obj(render_ctx *rc, const pgb_obj *sh, int sh_num, pgb_mat sh_ctm) {
    if (!sh) return -1;
    gs_state *g = &rc->stk[rc->sp];
    int64_t sh_type = 0;
    pgb_obj_as_int(pgb_dict_get(sh, "ShadingType"), &sh_type);

    int res_rc = 0;
    if (sh_type == 5) {
        res_rc = pgb_render_shading_mesh(rc->doc, sh, sh_num, sh_ctm, rc->surf,
                                         g->ca, g->bm, g->smask, rc->nthreads);
    } else if (sh_type == 4) {
        res_rc = pgb_render_shading_type4(rc->doc, sh, sh_ctm, rc->surf,
                                          g->ca, g->bm, g->smask, rc->nthreads);
    } else if (sh_type == 6 || sh_type == 7) {
        res_rc = pgb_render_shading_type67(rc->doc, sh, (int)sh_type, sh_ctm, rc->surf,
                                           g->ca, g->bm, g->smask, rc->nthreads);
    } else if (sh_type == 1) {
        /* Type 1 Function-Based Shading (used in fractal leaf & oraculo!) */
        double dom[4] = { 0, 1, 0, 1 };
        pgb_obj *da = pgb_dict_get(sh, "Domain");
        if (da && da->type == PGB_OBJ_ARRAY && da->u.arr.len >= 4) {
            for (int i = 0; i < 4; i++) pgb_obj_as_num(da->u.arr.items[i], &dom[i]);
        }
        pgb_mat smat = pgb_mat_ident();
        pgb_obj *ma = pgb_dict_get(sh, "Matrix");
        if (ma && ma->type == PGB_OBJ_ARRAY && ma->u.arr.len >= 6) {
            pgb_obj_as_num(ma->u.arr.items[0], &smat.a);
            pgb_obj_as_num(ma->u.arr.items[1], &smat.b);
            pgb_obj_as_num(ma->u.arr.items[2], &smat.c);
            pgb_obj_as_num(ma->u.arr.items[3], &smat.d);
            pgb_obj_as_num(ma->u.arr.items[4], &smat.e);
            pgb_obj_as_num(ma->u.arr.items[5], &smat.f);
        }
        pgb_mat dom_to_dev = pgb_mat_mul(smat, sh_ctm);
        pgb_mat dev_to_dom;
        if (pgb_mat_invert(dom_to_dev, &dev_to_dom)) {
            pgb_obj *fobj = pgb_dict_get(sh, "Function");
            bool f_owned = false;
            fobj = pgb_resolve(rc->doc, fobj, &f_owned);
            if (fobj && fobj->type == PGB_OBJ_STREAM) {
                int64_t ftype = 0;
                pgb_obj_as_int(pgb_dict_get(fobj, "FunctionType"), &ftype);
                if (ftype == 4) {
                    double fdom[4] = { dom[0], dom[1], dom[2], dom[3] };
                    double frng[6] = { 0, 1, 0, 1, 0, 1 };
                    pgb_obj *fd = pgb_dict_get(fobj, "Domain");
                    if (fd && fd->type == PGB_OBJ_ARRAY && fd->u.arr.len >= 4) {
                        for (int i = 0; i < 4; i++) pgb_obj_as_num(fd->u.arr.items[i], &fdom[i]);
                    }
                    pgb_obj *fr = pgb_dict_get(fobj, "Range");
                    int n_out = 3;
                    if (fr && fr->type == PGB_OBJ_ARRAY && fr->u.arr.len >= 2) {
                        n_out = (int)(fr->u.arr.len / 2);
                        if (n_out > 4) n_out = 4;
                        for (int i = 0; i < n_out * 2; i++) pgb_obj_as_num(fr->u.arr.items[i], &frng[i]);
                    }
                    uint8_t *code = NULL; size_t clen = 0;
                    if (pgb_decode_stream(rc->doc, fobj, 1, &code, &clen) == 0) {
                        pgb_ps_func *ps = pgb_ps_compile(code, clen, 2, n_out, fdom, frng);
                        free(code);
                        if (ps) {
                            bool direct = (g->bm == PGB_BM_NORMAL && g->ca >= 0.999 &&
                                           !rc->surf->clip && !g->smask);
                            if (direct) {
                                pgb_ps_eval_grid_2d_rgb(ps, 0, 0, 0, 0, rc->surf->w, rc->surf->h,
                                                        rc->nthreads, rc->surf->rgba, dom,
                                                        dev_to_dom, 1.0, 1.0);
                            } else {
                                pgb_surface tmp = pgb_surface_create(rc->surf->w, rc->surf->h, 0);
                                pgb_ps_eval_grid_2d_rgb(ps, 0, 0, 0, 0, tmp.w, tmp.h,
                                                        rc->nthreads, tmp.rgba, dom,
                                                        dev_to_dom, 1.0, 1.0);
                                pgb_composite_surface(rc->surf, &tmp, pgb_mat_ident(),
                                                      g->ca, g->bm, g->smask, rc->nthreads);
                                pgb_surface_free(&tmp);
                            }
                            pgb_ps_free(ps);
                        }
                    }
                }
            }
            if (f_owned) pgb_obj_free(fobj);
        }
    } else if (sh_type == 2) {
        /* Type 2 Axial Shading */
        double coords[4] = {0, 0, 1, 0};
        pgb_obj *ca = pgb_dict_get(sh, "Coords");
        if (ca && ca->type == PGB_OBJ_ARRAY && ca->u.arr.len >= 4) {
            for (int i = 0; i < 4; i++) pgb_obj_as_num(ca->u.arr.items[i], &coords[i]);
        }
        double dom[2] = { 0.0, 1.0 };
        pgb_obj *da = pgb_dict_get(sh, "Domain");
        if (da && da->type == PGB_OBJ_ARRAY && da->u.arr.len >= 2) {
            pgb_obj_as_num(da->u.arr.items[0], &dom[0]);
            pgb_obj_as_num(da->u.arr.items[1], &dom[1]);
        }
        bool ext0 = false, ext1 = false;
        pgb_obj *ea = pgb_dict_get(sh, "Extend");
        if (ea && ea->type == PGB_OBJ_ARRAY && ea->u.arr.len >= 2) {
            if (ea->u.arr.items[0]->type == PGB_OBJ_BOOL) ext0 = ea->u.arr.items[0]->u.b;
            if (ea->u.arr.items[1]->type == PGB_OBJ_BOOL) ext1 = ea->u.arr.items[1]->u.b;
        }
        double dx = coords[2] - coords[0], dy = coords[3] - coords[1];
        double len2 = dx * dx + dy * dy;
        pgb_mat inv_ctm;
        if (len2 > 1e-18 && pgb_mat_invert(sh_ctm, &inv_ctm)) {
            pgb_obj *fn_obj = pgb_dict_get(sh, "Function");
            pdf_func_t2 f2;
            if (load_func_t2(rc->doc, fn_obj, &f2)) {
                axial_sh_ctx actx = {
                    rc->surf, inv_ctm, coords[0], coords[1], dx, dy, 1.0 / len2,
                    dom[0], dom[1], ext0, ext1, f2, g->ca, g->bm, g->smask,
                    (g->bm == PGB_BM_NORMAL && g->ca >= 0.999f && !rc->surf->clip && !g->smask)
                };
                int ntasks = (rc->surf->h + 15) / 16;
                if (ntasks <= 1 || (size_t)rc->surf->w * (size_t)rc->surf->h < 16384) {
                    for (int i = 0; i < ntasks; i++) axial_sh_band_task(i, 0, &actx);
                } else {
                    pgb_parallel_for(ntasks, rc->nthreads, axial_sh_band_task, &actx);
                }
            } else if (fn_obj) {
                /* General Function (Type 0/3/4) axial fallback using 256-entry LUT */
                uint8_t lut[257][3];
                pgb_obj *cs_obj = pgb_dict_get(sh, "ColorSpace");
                for (int i = 0; i <= 256; i++) {
                    double t = dom[0] + ((double)i / 256.0) * (dom[1] - dom[0]);
                    double fout[8] = {0};
                    int no = eval_pdf_function(rc->doc, fn_obj, &t, 1, fout, 8, 0);
                    float r = 0, gr = 0, b = 0;
                    if (no > 0) {
                        if (!cs_obj || !eval_cs_obj_rgb(rc->doc, cs_obj, fout, no, &r, &gr, &b, 0)) {
                            r = (float)pgb_clampd(fout[0], 0.0, 1.0);
                            gr = no >= 3 ? (float)pgb_clampd(fout[1], 0.0, 1.0) : r;
                            b = no >= 3 ? (float)pgb_clampd(fout[2], 0.0, 1.0) : r;
                        }
                    }
                    lut[i][0] = pgb_f2u8(r); lut[i][1] = pgb_f2u8(gr); lut[i][2] = pgb_f2u8(b);
                }
                int W = rc->surf->w, H = rc->surf->h;
                double inv_l2 = 1.0 / len2;
                for (int y = 0; y < H; y++) {
                    uint8_t *drow = rc->surf->rgba + (size_t)y * (size_t)W * 4u;
                    const uint8_t *crow = rc->surf->clip ? (rc->surf->clip + (size_t)y * (size_t)W) : NULL;
                    const uint8_t *srow = g->smask ? (g->smask + (size_t)y * (size_t)W) : NULL;
                    double py = (double)y + 0.5;
                    double bx = inv_ctm.c * py + inv_ctm.e + inv_ctm.a * 0.5;
                    double by = inv_ctm.d * py + inv_ctm.f + inv_ctm.b * 0.5;
                    for (int x = 0; x < W; x++, bx += inv_ctm.a, by += inv_ctm.b) {
                        double u = ((bx - coords[0]) * dx + (by - coords[1]) * dy) * inv_l2;
                        if (u < 0.0) { if (!ext0) continue; u = 0.0; }
                        else if (u > 1.0) { if (!ext1) continue; u = 1.0; }
                        int idx = (int)llround(u * 256.0);
                        if (idx < 0) idx = 0; else if (idx > 256) idx = 256;
                        float eff = g->ca;
                        if (crow) eff *= crow[x] * (1.0f / 255.0f);
                        if (srow) eff *= srow[x] * (1.0f / 255.0f);
                        uint8_t sa = pgb_f2u8(eff);
                        if (sa == 255 && g->bm == PGB_BM_NORMAL) {
                            drow[x * 4 + 0] = lut[idx][0];
                            drow[x * 4 + 1] = lut[idx][1];
                            drow[x * 4 + 2] = lut[idx][2];
                            drow[x * 4 + 3] = 255;
                        } else if (sa > 0) {
                            pgb_composite_pixel_premul(drow + x * 4,
                                (uint8_t)((lut[idx][0] * sa + 127u) / 255u),
                                (uint8_t)((lut[idx][1] * sa + 127u) / 255u),
                                (uint8_t)((lut[idx][2] * sa + 127u) / 255u), sa, g->bm);
                        }
                    }
                }
            }
        }
    } else if (sh_type == 3) {
        /* Type 3 Radial Shading (used in fractal's radial Luminosity SMask!) */
        double coords[6] = {0};
        pgb_obj *ca = pgb_dict_get(sh, "Coords");
        if (ca && ca->type == PGB_OBJ_ARRAY && ca->u.arr.len >= 6) {
            for (int i = 0; i < 6; i++) pgb_obj_as_num(ca->u.arr.items[i], &coords[i]);
        }
        bool ext0 = false, ext1 = false;
        pgb_obj *ea = pgb_dict_get(sh, "Extend");
        if (ea && ea->type == PGB_OBJ_ARRAY && ea->u.arr.len >= 2) {
            if (ea->u.arr.items[0]->type == PGB_OBJ_BOOL) ext0 = ea->u.arr.items[0]->u.b;
            if (ea->u.arr.items[1]->type == PGB_OBJ_BOOL) ext1 = ea->u.arr.items[1]->u.b;
        }
        pdf_func_t2 f2;
        pgb_mat inv_ctm;
        if (load_func_t2(rc->doc, pgb_dict_get(sh, "Function"), &f2) && pgb_mat_invert(sh_ctm, &inv_ctm)) {
            double dx = coords[3] - coords[0], dy = coords[4] - coords[1], dr = coords[5] - coords[2];
            radial_sh_ctx rctx = {
                rc->surf, inv_ctm,
                coords[0], coords[1], coords[2], coords[3], coords[4], coords[5],
                dx, dy, dr, dx * dx + dy * dy - dr * dr,
                ext0, ext1, (fabs(dx) < 1e-9 && fabs(dy) < 1e-9 && fabs(dr) > 1e-9),
                f2, g->ca, g->bm, (g->bm == PGB_BM_NORMAL && g->ca >= 0.999f && !rc->surf->clip && !g->smask)
            };
            int ntasks = (rc->surf->h + 15) / 16;
            if (ntasks <= 1 || (size_t)rc->surf->w * (size_t)rc->surf->h < 16384) {
                for (int i = 0; i < ntasks; i++) radial_sh_band_task(i, 0, &rctx);
            } else {
                pgb_parallel_for(ntasks, rc->nthreads, radial_sh_band_task, &rctx);
            }
        }
    }
    return res_rc;
}

static int render_shading(render_ctx *rc, const char *sh_name) {
    if (!rc->resources) return -1;
    pgb_obj *sh_dict = pgb_dict_get(rc->resources, "Shading");
    bool sd_owned = false;
    sh_dict = pgb_resolve(rc->doc, sh_dict, &sd_owned);
    if (!sh_dict) return -1;
    pgb_obj *sh_ref = pgb_dict_get(sh_dict, sh_name);
    int sh_num = (sh_ref && sh_ref->type == PGB_OBJ_REF) ? sh_ref->u.ref.num : 0;
    bool sh_owned = false;
    pgb_obj *sh = pgb_resolve(rc->doc, sh_ref, &sh_owned);
    int res_rc = -1;
    if (sh) {
        res_rc = render_shading_obj(rc, sh, sh_num, rc->stk[rc->sp].ctm);
    }
    if (sh_owned) pgb_obj_free(sh);
    if (sd_owned) pgb_obj_free(sh_dict);
    return res_rc;
}

/* ============================================================================
 * ExtGState & SoftMask (/ca, /CA, /BM, /SMask + /BC + /TR + Neutral Cache)
 * ============================================================================ */
static void exec_content_bytes(render_ctx *rc, const uint8_t *buf, size_t len, bool is_final);
static void run_content_stream_obj(render_ctx *rc, const pgb_obj *stm);
static void free_ir_pool(render_ctx *rc);
static int render_form_xobject_ex(pgb_doc *doc, int form_obj_num, const pgb_obj *form_obj,
                                  pgb_mat ctm, pgb_surface *dst, pgb_group_plane *parent_grp,
                                  double alpha, pgb_blend_mode bm, const uint8_t *smask,
                                  int nthreads, int depth, bool force_isolated);

static bool extgstate_dict_is_neutral(const pgb_obj *gs) {
    if (!gs || gs->type != PGB_OBJ_DICT) return false;
    if (pgb_dict_get(gs, "ca") || pgb_dict_get(gs, "CA") ||
        pgb_dict_get(gs, "BM") || pgb_dict_get(gs, "SMask") ||
        pgb_dict_get(gs, "LW") || pgb_dict_get(gs, "LC") ||
        pgb_dict_get(gs, "LJ") || pgb_dict_get(gs, "ML") ||
        pgb_dict_get(gs, "D")  || pgb_dict_get(gs, "Font")) {
        return false;
    }
    return true;
}

static void cache_neutral_gs_name(render_ctx *rc, const char *gs_name) {
    if (!gs_name || !gs_name[0] || strlen(gs_name) >= 32) return;
    if (rc->neutral_gs_res != rc->resources) {
        rc->n_neutral_gs = 0;
        rc->neutral_gs_res = rc->resources;
    }
    for (int i = 0; i < rc->n_neutral_gs; i++) {
        if (strcmp(rc->neutral_gs[i], gs_name) == 0) return;
    }
    if (rc->n_neutral_gs < 8) {
        snprintf(rc->neutral_gs[rc->n_neutral_gs++], 32, "%s", gs_name);
    }
}

static bool is_cached_neutral_gs(const render_ctx *rc, const char *gs_name) {
    if (rc->neutral_gs_res != rc->resources || !gs_name || !gs_name[0]) return false;
    for (int i = 0; i < rc->n_neutral_gs; i++) {
        if (strcmp(rc->neutral_gs[i], gs_name) == 0) return true;
    }
    return false;
}

static void collect_neutral_gs_from_resources(render_ctx *rc) {
    if (rc->neutral_gs_res == rc->resources) return;
    rc->n_neutral_gs = 0;
    rc->neutral_gs_res = rc->resources;
    if (!rc->resources) return;
    pgb_obj *gsd = pgb_dict_get(rc->resources, "ExtGState");
    bool gd_o = false;
    gsd = pgb_resolve(rc->doc, gsd, &gd_o);
    if (gsd && gsd->type == PGB_OBJ_DICT) {
        for (size_t i = 0; i < gsd->u.dict.len && rc->n_neutral_gs < 8; i++) {
            const char *k = gsd->u.dict.items[i].key;
            if (!k || strlen(k) >= 32) continue;
            bool go = false;
            pgb_obj *gv = pgb_resolve(rc->doc, gsd->u.dict.items[i].val, &go);
            if (extgstate_dict_is_neutral(gv)) {
                snprintf(rc->neutral_gs[rc->n_neutral_gs++], 32, "%s", k);
            }
            if (go) pgb_obj_free(gv);
        }
    }
    if (gd_o) pgb_obj_free(gsd);
}

static void apply_extgstate(render_ctx *rc, const char *gs_name) {
    if (!rc->resources || !gs_name || !gs_name[0]) return;
    if (is_cached_neutral_gs(rc, gs_name)) return;
    pgb_obj *gsd = pgb_dict_get(rc->resources, "ExtGState");
    bool gd_owned = false;
    gsd = pgb_resolve(rc->doc, gsd, &gd_owned);
    if (!gsd) return;
    pgb_obj *gs = pgb_dict_get(gsd, gs_name);
    bool g_owned = false;
    gs = pgb_resolve(rc->doc, gs, &g_owned);
    if (gs && gs->type == PGB_OBJ_DICT) {
        gs_state *st = &rc->stk[rc->sp];
        bool touched = false;
        double v;
        if (pgb_obj_as_num(pgb_dict_get(gs, "ca"), &v)) { st->ca = (float)pgb_clampd(v, 0.0, 1.0); touched = true; }
        if (pgb_obj_as_num(pgb_dict_get(gs, "CA"), &v)) { st->CA = (float)pgb_clampd(v, 0.0, 1.0); touched = true; }
        if (pgb_obj_as_num(pgb_dict_get(gs, "LW"), &v)) { st->lw = v; touched = true; }
        if (pgb_obj_as_num(pgb_dict_get(gs, "LC"), &v)) { st->line_cap = (int)v; touched = true; }
        if (pgb_obj_as_num(pgb_dict_get(gs, "LJ"), &v)) { st->line_join = (int)v; touched = true; }
        if (pgb_obj_as_num(pgb_dict_get(gs, "ML"), &v) && v >= 1.0) { st->miter_limit = v; touched = true; }
        pgb_obj *bm = pgb_dict_get(gs, "BM");
        if (bm && bm->type == PGB_OBJ_NAME) { st->bm = pgb_parse_blend_mode(bm->u.name); touched = true; }
        else if (bm && bm->type == PGB_OBJ_ARRAY && bm->u.arr.len > 0 && bm->u.arr.items[0]->type == PGB_OBJ_NAME) {
            st->bm = pgb_parse_blend_mode(bm->u.arr.items[0]->u.name);
            touched = true;
        }

        pgb_obj *sm = pgb_dict_get(gs, "SMask");
        if (sm) {
            touched = true;
            bool sm_owned = false;
            sm = pgb_resolve(rc->doc, sm, &sm_owned);
            if (sm && sm->type == PGB_OBJ_NAME && strcmp(sm->u.name, "None") == 0) {
                mask_ref_release(st->smask_ref);
                st->smask_ref = NULL;
                st->smask = NULL;
            } else if (sm && sm->type == PGB_OBJ_DICT) {
                pgb_obj *sub = pgb_dict_get(sm, "S");
                bool is_lum = (sub && sub->type == PGB_OBJ_NAME && strcmp(sub->u.name, "Luminosity") == 0);
                pgb_obj *gref = pgb_dict_get(sm, "G");
                int gnum = (gref && gref->type == PGB_OBJ_REF) ? gref->u.ref.num : 0;
                bool gr_owned = false;
                pgb_obj *gform = pgb_resolve(rc->doc, gref, &gr_owned);
                if (gform && gform->type == PGB_OBJ_STREAM) {
                    /* Parse /BC backdrop color (ISO 32000-1 §11.6.5.2-3) */
                    double bc[4] = { 0.0, 0.0, 0.0, 0.0 };
                    int bc_len = 0;
                    bool bco = false;
                    pgb_obj *bc_arr = pgb_resolve(rc->doc, pgb_dict_get(sm, "BC"), &bco);
                    if (bc_arr && bc_arr->type == PGB_OBJ_ARRAY && bc_arr->u.arr.len > 0) {
                        bc_len = (int)(bc_arr->u.arr.len > 4 ? 4 : bc_arr->u.arr.len);
                        for (int i = 0; i < bc_len; i++) pgb_obj_as_num(bc_arr->u.arr.items[i], &bc[i]);
                    }
                    if (bco) pgb_obj_free(bc_arr);

                    /* Parse /TR transfer function (ISO 32000-1 §11.6.5.2) */
                    bool has_tr = false;
                    int tr_obj_num = 0;
                    uint64_t tr_hash = 0;
                    uint8_t tr_lut[256];
                    pgb_obj *tr_ref = pgb_dict_get(sm, "TR");
                    if (tr_ref) {
                        if (tr_ref->type == PGB_OBJ_REF) tr_obj_num = tr_ref->u.ref.num;
                        bool tro = false;
                        pgb_obj *tr_obj = pgb_resolve(rc->doc, tr_ref, &tro);
                        if (tr_obj && !(tr_obj->type == PGB_OBJ_NAME && strcmp(tr_obj->u.name, "Identity") == 0)) {
                            has_tr = true;
                            uint64_t h = 14695981039346656037ULL;
                            for (int i = 0; i < 256; i++) {
                                double x_in = (double)i / 255.0;
                                double y_out = x_in;
                                if (eval_pdf_function(rc->doc, tr_obj, &x_in, 1, &y_out, 1, 0) > 0) {
                                    tr_lut[i] = pgb_f2u8(pgb_clampd(y_out, 0.0, 1.0));
                                } else {
                                    tr_lut[i] = (uint8_t)i;
                                }
                                h ^= (uint64_t)tr_lut[i];
                                h *= 1099511628211ULL;
                            }
                            tr_hash = h;
                        }
                        if (tro) pgb_obj_free(tr_obj);
                    }

                    int W = rc->surf->w, H = rc->surf->h;
                    size_t npx = (size_t)W * (size_t)H;
                    /* Check doc->smask_cache first (keyed by obj_num, W, H, is_lum, ctm, bc, tr!) */
                    uint8_t *cached_m = NULL;
                    if (gnum > 0) {
                        for (int ci = 0; ci < rc->doc->smask_cache_len; ci++) {
                            pgb_smask_cache_entry *se = &rc->doc->smask_cache[ci];
                            if (se->obj_num == gnum && se->w == W && se->h == H &&
                                se->is_lum == is_lum && render_mat_eq(se->ctm, st->ctm) &&
                                se->bc_len == bc_len && se->has_tr == has_tr &&
                                (!has_tr || (se->tr_obj_num == tr_obj_num && se->tr_hash == tr_hash))) {
                                bool bc_eq = true;
                                for (int bi = 0; bi < bc_len; bi++) {
                                    if (fabs(se->bc[bi] - bc[bi]) > 1e-6) { bc_eq = false; break; }
                                }
                                if (bc_eq) { cached_m = se->mask; break; }
                            }
                        }
                    }
                    mask_ref_release(st->smask_ref);
                    st->smask_ref = NULL;
                    st->smask = NULL;
                    if (cached_m) {
                        st->smask = cached_m;
                    } else {
                        /* Determine clear color for mask surface from /BC in /G's /Group /CS */
                        uint32_t mbg = 0x00000000u;
                        if (is_lum) {
                            float br = 0.0f, bg = 0.0f, bb = 0.0f;
                            if (bc_len > 0) {
                                bool grpo = false;
                                pgb_obj *ggrp = pgb_resolve(rc->doc, pgb_dict_get(gform, "Group"), &grpo);
                                pgb_obj *gcs = (ggrp && ggrp->type == PGB_OBJ_DICT) ? pgb_dict_get(ggrp, "CS") : NULL;
                                if (!gcs || !eval_cs_obj_rgb(rc->doc, gcs, bc, bc_len, &br, &bg, &bb, 0)) {
                                    if (bc_len == 1) {
                                        br = bg = bb = (float)pgb_clampd(bc[0], 0.0, 1.0);
                                    } else if (bc_len >= 4) {
                                        br = (float)pgb_clampd((1.0 - bc[0]) * (1.0 - bc[3]), 0.0, 1.0);
                                        bg = (float)pgb_clampd((1.0 - bc[1]) * (1.0 - bc[3]), 0.0, 1.0);
                                        bb = (float)pgb_clampd((1.0 - bc[2]) * (1.0 - bc[3]), 0.0, 1.0);
                                    } else if (bc_len >= 3) {
                                        br = (float)pgb_clampd(bc[0], 0.0, 1.0);
                                        bg = (float)pgb_clampd(bc[1], 0.0, 1.0);
                                        bb = (float)pgb_clampd(bc[2], 0.0, 1.0);
                                    }
                                }
                                if (grpo) pgb_obj_free(ggrp);
                            }
                            mbg = ((uint32_t)pgb_f2u8(br) << 24) |
                                  ((uint32_t)pgb_f2u8(bg) << 16) |
                                  ((uint32_t)pgb_f2u8(bb) << 8)  | 0xFFu;
                        }
                        bool can_cache = (gnum > 0 && rc->doc->smask_cache_len < PGB_SMASK_CACHE_MAX);
                        pgb_mask_ref *mref = can_cache ? NULL : mask_ref_alloc(npx);
                        uint8_t *mbuf = can_cache ? (uint8_t *)malloc(npx) : (mref ? mref->data : NULL);
                        if (mbuf) {
                            pgb_surface msurf = pgb_surface_create(W, H, mbg);
                            /* Per ISO §11.6.5.2, /G is ALWAYS rendered as an isolated group! */
                            render_form_xobject_ex(rc->doc, gnum, gform, st->ctm, &msurf, NULL,
                                                   1.0, PGB_BM_NORMAL, NULL, rc->nthreads,
                                                   rc->depth + 1, true);
                            for (size_t i = 0; i < npx; i++) {
                                uint8_t mv;
                                if (is_lum) {
                                    uint32_t r = msurf.rgba[i * 4 + 0];
                                    uint32_t gr = msurf.rgba[i * 4 + 1];
                                    uint32_t b = msurf.rgba[i * 4 + 2];
                                    mv = (uint8_t)((77u * r + 151u * gr + 28u * b + 128u) >> 8);
                                } else {
                                    mv = msurf.rgba[i * 4 + 3];
                                }
                                mbuf[i] = has_tr ? tr_lut[mv] : mv;
                            }
                            pgb_surface_free(&msurf);
                            if (can_cache) {
                                pgb_smask_cache_entry *se = &rc->doc->smask_cache[rc->doc->smask_cache_len++];
                                memset(se, 0, sizeof(*se));
                                se->obj_num = gnum;
                                se->w = W; se->h = H;
                                se->is_lum = is_lum;
                                se->ctm = st->ctm;
                                for (int bi = 0; bi < 4; bi++) se->bc[bi] = bc[bi];
                                se->bc_len = bc_len;
                                se->has_tr = has_tr;
                                se->tr_obj_num = tr_obj_num;
                                se->tr_hash = tr_hash;
                                se->mask = mbuf;
                                st->smask = mbuf;
                                st->smask_ref = NULL;
                            } else {
                                st->smask_ref = mref;
                                st->smask = mref->data;
                            }
                        }
                    }
                }
                if (gr_owned) pgb_obj_free(gform);
            }
            if (sm_owned) pgb_obj_free(sm);
        }
        if (!touched && !pgb_dict_get(gs, "D") && !pgb_dict_get(gs, "Font")) {
            cache_neutral_gs_name(rc, gs_name);
        }
    }
    if (g_owned) pgb_obj_free(gs);
    if (gd_owned) pgb_obj_free(gsd);
}

/* ============================================================================
 * Projected-Size Form XObject Cache (Theorem 9 Minimax Reuse + (F, A, R) Groups)
 * ============================================================================ */
static int quantize_res_bucket(double px, int max_dim) {
    int target = (int)ceil(px * 1.05);
    if (target < 48) target = 48;
    if (target > max_dim) target = max_dim;
    if (target <= 64) return 64;
    if (target <= 96) return 96;
    if (target <= 128) return 128;
    if (target <= 192) return 192;
    if (target <= 256) return 256;
    if (target <= 384) return 384;
    if (target <= 512) return 512;
    if (target <= 768) return 768;
    return max_dim;
}

static void parse_form_bbox_matrix(const pgb_obj *form_obj, double bbox[4], pgb_mat *fmat) {
    bbox[0] = 0.0; bbox[1] = 0.0; bbox[2] = 1000.0; bbox[3] = 1000.0;
    pgb_obj *bb = pgb_dict_get(form_obj, "BBox");
    if (bb && bb->type == PGB_OBJ_ARRAY && bb->u.arr.len >= 4) {
        for (int i = 0; i < 4; i++) pgb_obj_as_num(bb->u.arr.items[i], &bbox[i]);
    }
    *fmat = pgb_mat_ident();
    pgb_obj *ma = pgb_dict_get(form_obj, "Matrix");
    if (ma && ma->type == PGB_OBJ_ARRAY && ma->u.arr.len >= 6) {
        pgb_obj_as_num(ma->u.arr.items[0], &fmat->a);
        pgb_obj_as_num(ma->u.arr.items[1], &fmat->b);
        pgb_obj_as_num(ma->u.arr.items[2], &fmat->c);
        pgb_obj_as_num(ma->u.arr.items[3], &fmat->d);
        pgb_obj_as_num(ma->u.arr.items[4], &fmat->e);
        pgb_obj_as_num(ma->u.arr.items[5], &fmat->f);
    }
}

static pgb_tex_cache_entry *find_tex_cache_entry(pgb_doc *doc, int form_obj_num, int cw, int ch) {
    if (form_obj_num <= 0) return NULL;
    for (int i = 0; i < doc->tex_cache_len; i++) {
        pgb_tex_cache_entry *e = &doc->tex_cache[i];
        if (e->obj_num == form_obj_num && !e->is_mesh && e->w == cw && e->h == ch) {
            return e;
        }
    }
    return NULL;
}

static bool extgstate_dict_has_non_normal_bm(pgb_doc *doc, const pgb_obj *res) {
    bool go = false;
    pgb_obj *gsd = pgb_resolve(doc, pgb_dict_get(res, "ExtGState"), &go);
    bool uses_bm = false;
    if (gsd && gsd->type == PGB_OBJ_DICT) {
        for (size_t i = 0; i < gsd->u.dict.len; i++) {
            bool evo = false;
            pgb_obj *gs = pgb_resolve(doc, gsd->u.dict.items[i].val, &evo);
            if (gs && gs->type == PGB_OBJ_DICT) {
                pgb_obj *bm = pgb_dict_get(gs, "BM");
                if (bm) {
                    const char *bn = NULL;
                    if (bm->type == PGB_OBJ_NAME) bn = bm->u.name;
                    else if (bm->type == PGB_OBJ_ARRAY && bm->u.arr.len > 0 && bm->u.arr.items[0]->type == PGB_OBJ_NAME)
                        bn = bm->u.arr.items[0]->u.name;
                    if (bn && strcmp(bn, "Normal") != 0 && strcmp(bn, "Compatible") != 0) uses_bm = true;
                }
            }
            if (evo) pgb_obj_free(gs);
            if (uses_bm) break;
        }
    }
    if (go) pgb_obj_free(gsd);
    return uses_bm;
}

/* Exact ISO 32000-1 §11.4.4 backdrop-dependency check for non-knockout (/K false), non-isolated (/I false) groups:
 * By Porter-Duff associativity of Normal blend mode, a /K=false /I=false group produces identical (C_g, alpha_g)
 * to an isolated group UNLESS some elementary object or non-isolated child group in its transitive closure uses
 * a non-Normal /BM or knockout /K=true! Memoized by visited obj_num so Form DAGs are O(V). */
static bool form_may_use_backdrop_rec(pgb_doc *doc, const pgb_obj *form_obj,
                                      int *visited, int *n_vis, int depth) {
    if (depth > 24) return true;
    bool ro = false;
    pgb_obj *res = pgb_resolve(doc, pgb_dict_get(form_obj, "Resources"), &ro);
    if (!res || res->type != PGB_OBJ_DICT) {
        if (ro) pgb_obj_free(res);
        return false;
    }
    if (extgstate_dict_has_non_normal_bm(doc, res)) {
        if (ro) pgb_obj_free(res);
        return true;
    }
    /* Check Tiling Patterns in /Pattern (could contain non-Normal /BM in their own /Resources) */
    bool po = false;
    pgb_obj *pats = pgb_resolve(doc, pgb_dict_get(res, "Pattern"), &po);
    if (pats && pats->type == PGB_OBJ_DICT) {
        for (size_t i = 0; i < pats->u.dict.len; i++) {
            bool pto = false;
            pgb_obj *pat = pgb_resolve(doc, pats->u.dict.items[i].val, &pto);
            bool pat_bm = false;
            if (pat && pat->type == PGB_OBJ_STREAM) {
                int64_t ptype = 0;
                pgb_obj_as_int(pgb_dict_get(pat, "PatternType"), &ptype);
                if (ptype == 1) {
                    pat_bm = form_may_use_backdrop_rec(doc, pat, visited, n_vis, depth + 1);
                }
            }
            if (pto) pgb_obj_free(pat);
            if (pat_bm) {
                if (po) pgb_obj_free(pats);
                if (ro) pgb_obj_free(res);
                return true;
            }
        }
    }
    if (po) pgb_obj_free(pats);

    /* Recursively inspect only non-isolated child Form XObjects (Images & /I true groups ignore parent backdrop) */
    bool xo_o = false;
    pgb_obj *xod = pgb_resolve(doc, pgb_dict_get(res, "XObject"), &xo_o);
    bool uses = false;
    if (xod && xod->type == PGB_OBJ_DICT) {
        for (size_t i = 0; i < xod->u.dict.len; i++) {
            pgb_obj *xref = xod->u.dict.items[i].val;
            int xnum = (xref && xref->type == PGB_OBJ_REF) ? xref->u.ref.num : 0;
            if (xnum > 0) {
                bool seen = false;
                for (int vi = 0; vi < *n_vis; vi++) {
                    if (visited[vi] == xnum) { seen = true; break; }
                }
                if (seen) continue;
            }
            bool co = false;
            pgb_obj *child = pgb_resolve(doc, xref, &co);
            if (child && child->type == PGB_OBJ_STREAM) {
                pgb_obj *st = pgb_dict_get(child, "Subtype");
                if (st && st->type == PGB_OBJ_NAME && strcmp(st->u.name, "Form") == 0) {
                    bool child_iso = false, child_ko = false;
                    bool cgo = false;
                    pgb_obj *cgrp = pgb_resolve(doc, pgb_dict_get(child, "Group"), &cgo);
                    if (cgrp && cgrp->type == PGB_OBJ_DICT) {
                        pgb_obj *io = pgb_dict_get(cgrp, "I");
                        if (io && io->type == PGB_OBJ_BOOL) child_iso = io->u.b;
                        pgb_obj *ko = pgb_dict_get(cgrp, "K");
                        if (ko && ko->type == PGB_OBJ_BOOL) child_ko = ko->u.b;
                    }
                    if (cgo) pgb_obj_free(cgrp);

                    if (child_ko) {
                        uses = true;
                    } else if (!child_iso) {
                        if (xnum > 0) {
                            if (*n_vis < 64) {
                                visited[(*n_vis)++] = xnum;
                            } else {
                                uses = true;
                            }
                        }
                        if (!uses && form_may_use_backdrop_rec(doc, child, visited, n_vis, depth + 1)) {
                            uses = true;
                        }
                    }
                }
            }
            if (co) pgb_obj_free(child);
            if (uses) break;
        }
    }
    if (xo_o) pgb_obj_free(xod);
    if (ro) pgb_obj_free(res);
    return uses;
}

static bool form_may_use_backdrop(pgb_doc *doc, const pgb_obj *form_obj) {
    int visited[64];
    int n_vis = 0;
    return form_may_use_backdrop_rec(doc, form_obj, visited, &n_vis, 0);
}

static inline void clear_cached_font(render_ctx *rc) {
    if (rc->cached_font_owned && rc->cached_font_obj) {
        pgb_obj_free(rc->cached_font_obj);
    }
    if (rc->cached_fdict_owned && rc->cached_fdict_obj) {
        pgb_obj_free(rc->cached_fdict_obj);
    }
    rc->cached_fdict_res = NULL;
    rc->cached_fdict_obj = NULL;
    rc->cached_fdict_owned = false;
    rc->cached_font_name[0] = '\0';
    rc->cached_font_obj = NULL;
    rc->cached_font_owned = false;
    rc->cached_font_is_t3 = false;
}

static pgb_obj *resolve_cached_font(render_ctx *rc, bool *out_is_t3) {
    if (!rc->resources || !rc->font_name[0]) {
        if (out_is_t3) *out_is_t3 = false;
        return NULL;
    }
    if (rc->cached_fdict_res == rc->resources &&
        strcmp(rc->cached_font_name, rc->font_name) == 0) {
        if (out_is_t3) *out_is_t3 = rc->cached_font_is_t3;
        return rc->cached_font_obj;
    }
    if (rc->cached_fdict_res != rc->resources) {
        clear_cached_font(rc);
        bool fd_o = false;
        pgb_obj *fdict = pgb_resolve(rc->doc, pgb_dict_get(rc->resources, "Font"), &fd_o);
        rc->cached_fdict_res = rc->resources;
        rc->cached_fdict_obj = (fdict && fdict->type == PGB_OBJ_DICT) ? fdict : NULL;
        rc->cached_fdict_owned = fd_o && (rc->cached_fdict_obj != NULL);
        if (fd_o && !rc->cached_fdict_obj) pgb_obj_free(fdict);
    } else if (rc->cached_font_owned && rc->cached_font_obj) {
        pgb_obj_free(rc->cached_font_obj);
        rc->cached_font_obj = NULL;
        rc->cached_font_owned = false;
    }
    rc->cached_font_obj = NULL;
    rc->cached_font_owned = false;
    rc->cached_font_is_t3 = false;
    snprintf(rc->cached_font_name, sizeof(rc->cached_font_name), "%s", rc->font_name);
    if (rc->cached_fdict_obj) {
        bool f_o = false;
        pgb_obj *fo = pgb_resolve(rc->doc, pgb_dict_get(rc->cached_fdict_obj, rc->font_name), &f_o);
        rc->cached_font_obj = fo;
        rc->cached_font_owned = f_o;
        if (fo && fo->type == PGB_OBJ_DICT) {
            pgb_obj *sub = pgb_dict_get(fo, "Subtype");
            if (sub && sub->type == PGB_OBJ_NAME && strcmp(sub->u.name, "Type3") == 0) {
                rc->cached_font_is_t3 = true;
            }
        }
    }
    if (out_is_t3) *out_is_t3 = rc->cached_font_is_t3;
    return rc->cached_font_obj;
}

static int render_form_xobject_ex(pgb_doc *doc, int form_obj_num, const pgb_obj *form_obj,
                                  pgb_mat ctm, pgb_surface *dst, pgb_group_plane *parent_grp,
                                  double alpha, pgb_blend_mode bm, const uint8_t *smask,
                                  int nthreads, int depth, bool force_isolated) {
    if (!form_obj || form_obj->type != PGB_OBJ_STREAM || depth > 32) return -1;

    double bbox[4];
    pgb_mat fmat;
    parse_form_bbox_matrix(form_obj, bbox, &fmat);

    pgb_mat full_ctm = pgb_mat_mul(fmat, ctm);
    double bw = fabs(bbox[2] - bbox[0]);
    double bh = fabs(bbox[3] - bbox[1]);
    if (bw <= 1e-9 || bh <= 1e-9) return 0;

    double proj_w = hypot(full_ctm.a * bw, full_ctm.b * bw);
    double proj_h = hypot(full_ctm.c * bh, full_ctm.d * bh);
    if (proj_w < 0.05 && proj_h < 0.05) return 0;

    /* Parse /Group dictionary (ISO 32000-1 §11.6.6: /I defaults to false, /K defaults to false!) */
    bool grp_o = false;
    pgb_obj *grp = pgb_resolve(doc, pgb_dict_get(form_obj, "Group"), &grp_o);
    bool is_group = (grp != NULL && grp->type == PGB_OBJ_DICT);
    bool grp_isolated = force_isolated;
    bool grp_knockout = false;
    if (is_group) {
        if (!force_isolated) {
            pgb_obj *io = pgb_dict_get(grp, "I");
            if (io && io->type == PGB_OBJ_BOOL) grp_isolated = io->u.b;
        }
        pgb_obj *ko = pgb_dict_get(grp, "K");
        if (ko && ko->type == PGB_OBJ_BOOL) grp_knockout = ko->u.b;
    }
    if (grp_o) pgb_obj_free(grp);

    double bminx = 1e30, bminy = 1e30, bmaxx = -1e30, bmaxy = -1e30;
    for (int ci = 0; ci < 4; ci++) {
        double cx = (ci & 1) ? bbox[2] : bbox[0];
        double cy = (ci & 2) ? bbox[3] : bbox[1];
        double dx, dy;
        pgb_mat_apply(full_ctm, cx, cy, &dx, &dy);
        if (dx < bminx) bminx = dx;
        if (dx > bmaxx) bmaxx = dx;
        if (dy < bminy) bminy = dy;
        if (dy > bmaxy) bmaxy = dy;
    }

    /* Non-isolated (/I false with non-Normal BM or child XObjects) OR Knockout (/K true) Group:
     * Execute exact Theorem 6 parametric (F, A, R) compositing plane! NEVER cache /I false! */
    bool needs_far_group = is_group && (grp_knockout || (!grp_isolated && form_may_use_backdrop(doc, form_obj)));
    if (needs_far_group) {
        int gx0 = (int)floor(bminx); if (gx0 < 0) gx0 = 0;
        int gy0 = (int)floor(bminy); if (gy0 < 0) gy0 = 0;
        int gx1 = (int)ceil(bmaxx);  if (gx1 > dst->w) gx1 = dst->w;
        int gy1 = (int)ceil(bmaxy);  if (gy1 > dst->h) gy1 = dst->h;
        int gw = gx1 - gx0, gh = gy1 - gy0;
        if (gw <= 0 || gh <= 0) return 0;

        pgb_group_plane *gp = group_plane_create(gx0, gy0, gw, gh, grp_isolated, grp_knockout,
                                                 dst, parent_grp);
        if (!gp) return -1;

        pgb_surface sub_surf = { gw, gh, NULL, NULL };
        pgb_mat shift = { 1.0, 0.0, 0.0, 1.0, -(double)gx0, -(double)gy0 };
        pgb_mat sub_ctm = pgb_mat_mul(full_ctm, shift);

        pgb_obj *res = pgb_dict_get(form_obj, "Resources");
        bool r_owned = false;
        res = pgb_resolve(doc, res, &r_owned);

        uint8_t *code = NULL; size_t clen = 0;
        if (pgb_decode_stream(doc, form_obj, nthreads, &code, &clen) == 0) {
            render_ctx sub;
            memset(&sub, 0, sizeof(sub));
            sub.doc = doc; sub.surf = &sub_surf; sub.resources = res;
            sub.page_to_dev = sub_ctm; sub.nthreads = nthreads; sub.depth = depth + 1;
            sub.grp = gp;
            gs_init_default(&sub.stk[0], sub_ctm);
            pgb_path_init(&sub.path);
            pgb_path_init(&sub.text_clip_path);
            exec_content_bytes(&sub, code, clen, true);
            flush_stroke_batch(&sub);
            free(sub.dot_mask);
            free(sub.stroke_batch);
            for (int i = 0; i <= sub.sp; i++) gs_cleanup(&sub.stk[i]);
            mask_ref_release(sub.clip_ref);
            clear_cached_font(&sub);
            pgb_path_free(&sub.path);
            pgb_path_free(&sub.text_clip_path);
            free(code);
        }
        if (r_owned) pgb_obj_free(res);

        group_plane_composite_exit(gp, dst, parent_grp, (float)alpha, bm, smask);
        group_plane_free(gp);
        return 0;
    }

    int max_dim = dst->w > dst->h ? dst->w : dst->h;
    if (max_dim < 64) max_dim = 64;
    int cw, ch;
    if (fabs(full_ctm.b) < 1e-6 && fabs(full_ctm.c) < 1e-6 &&
        fabs(proj_w - (double)dst->w) < 1.5 && fabs(proj_h - (double)dst->h) < 1.5) {
        cw = dst->w;
        ch = dst->h;
    } else {
        cw = quantize_res_bucket(proj_w, max_dim);
        ch = quantize_res_bucket(proj_h, max_dim);
    }

    bool bbox_covers_dst = (bminx <= 0.5 && bminy <= 0.5 &&
                            bmaxx >= (double)dst->w - 0.5 && bmaxy >= (double)dst->h - 0.5);
    bool too_big_for_cache = ((uint64_t)cw * (uint64_t)ch > 2000000ULL);

    /* Check Form XObject texture cache with Theorem 9 minimax reuse threshold:
     *  - depth == 0 (top-level page Form, e.g. envolver / pergamino): B = 2 (render direct on 1st use, cache on 2nd!)
     *  - depth >= 1 (nested Form DAG, e.g. fractal): B = 1 (cache on 1st use to keep O(d) DAG complexity!) */
    pgb_tex_cache_entry *ce = find_tex_cache_entry(doc, form_obj_num, cw, ch);
    uint8_t *cached_rgba = (ce && ce->rgba) ? ce->rgba : NULL;
    if (ce) ce->use_count++;

    bool direct_ok = (!is_group && !parent_grp && !force_isolated &&
                      bm == PGB_BM_NORMAL && alpha >= 0.999 && !smask &&
                      !cached_rgba &&
                      ((depth <= 1 && too_big_for_cache && bbox_covers_dst) ||
                       (depth == 0 && (!ce || ce->use_count < 2) && bbox_covers_dst)));
    if (direct_ok) {
        if (!ce && form_obj_num > 0 && !too_big_for_cache && doc->tex_cache_len < PGB_TEX_CACHE_MAX) {
            pgb_tex_cache_entry *ne = &doc->tex_cache[doc->tex_cache_len++];
            memset(ne, 0, sizeof(*ne));
            ne->obj_num = form_obj_num;
            ne->w = cw; ne->h = ch;
            ne->is_mesh = false;
            ne->use_count = 1;
            ne->rgba = NULL;
        }
        pgb_obj *res = pgb_dict_get(form_obj, "Resources");
        bool r_owned = false;
        res = pgb_resolve(doc, res, &r_owned);
        render_ctx sub;
        memset(&sub, 0, sizeof(sub));
        sub.doc = doc; sub.surf = dst; sub.resources = res;
        sub.ext_clip = dst->clip;
        sub.page_to_dev = full_ctm; sub.nthreads = nthreads; sub.depth = depth + 1;
        gs_init_default(&sub.stk[0], full_ctm);
        pgb_path_init(&sub.path);
        pgb_path_init(&sub.text_clip_path);
        run_content_stream_obj(&sub, form_obj);
        exec_content_bytes(&sub, NULL, 0, true);
        flush_stroke_batch(&sub);
        free_ir_pool(&sub);
        free(sub.dot_mask);
        free(sub.stroke_batch);
        for (int i = 0; i <= sub.sp; i++) gs_cleanup(&sub.stk[i]);
        mask_ref_release(sub.clip_ref);
        clear_cached_font(&sub);
        dst->clip = sub.ext_clip;
        pgb_path_free(&sub.path);
        pgb_path_free(&sub.text_clip_path);
        if (r_owned) pgb_obj_free(res);
        return 0;
    }

    pgb_surface tex;
    bool owned_tex = false;
    if (cached_rgba) {
        tex = (pgb_surface){ cw, ch, cached_rgba, NULL };
    } else {
        tex = pgb_surface_create(cw, ch, 0x00000000u); /* transparent isolated group backdrop */
        owned_tex = true;

        pgb_mat form_to_tex = {
            (double)cw / bw, 0.0,
            0.0, -(double)ch / bh,
            -bbox[0] * (double)cw / bw, bbox[3] * (double)ch / bh
        };

        pgb_obj *res = pgb_dict_get(form_obj, "Resources");
        bool r_owned = false;
        res = pgb_resolve(doc, res, &r_owned);

        uint8_t *code = NULL; size_t clen = 0;
        if (pgb_decode_stream(doc, form_obj, nthreads, &code, &clen) == 0) {
            render_ctx sub;
            memset(&sub, 0, sizeof(sub));
            sub.doc = doc; sub.surf = &tex; sub.resources = res;
            sub.page_to_dev = form_to_tex; sub.nthreads = nthreads; sub.depth = depth + 1;
            gs_init_default(&sub.stk[0], form_to_tex);
            pgb_path_init(&sub.path);
            pgb_path_init(&sub.text_clip_path);
            if (is_group && depth == 1 && (uint64_t)cw * (uint64_t)ch <= 4194304ULL) {
                sub.lt = pgb_clip_lt_create(cw, ch, 0x00000000u, nthreads);
                sub.surf_is_uniform = true;
            }
            exec_content_bytes(&sub, code, clen, true);
            materialize_lt_if_active(&sub, false);
            flush_stroke_batch(&sub);
            pgb_clip_lt_free(sub.lt);
            free(sub.dot_mask);
            free(sub.stroke_batch);
            for (int i = 0; i <= sub.sp; i++) gs_cleanup(&sub.stk[i]);
            mask_ref_release(sub.clip_ref);
            clear_cached_font(&sub);
            tex.clip = NULL;
            pgb_path_free(&sub.path);
            pgb_path_free(&sub.text_clip_path);
            free(code);
        }
        if (r_owned) pgb_obj_free(res);

        if (form_obj_num > 0 && !too_big_for_cache) {
            if (ce) {
                ce->rgba = tex.rgba;
                owned_tex = false;
            } else if (doc->tex_cache_len < PGB_TEX_CACHE_MAX) {
                pgb_tex_cache_entry *ne = &doc->tex_cache[doc->tex_cache_len++];
                memset(ne, 0, sizeof(*ne));
                ne->obj_num = form_obj_num;
                ne->w = cw; ne->h = ch;
                ne->is_mesh = false;
                ne->use_count = 1;
                ne->rgba = tex.rgba;
                owned_tex = false;
            }
        }
    }

    pgb_mat tex_to_form = {
        bw / (double)cw, 0.0,
        0.0, -bh / (double)ch,
        bbox[0], bbox[3]
    };
    pgb_mat tex_to_dst = pgb_mat_mul(tex_to_form, full_ctm);
    if (parent_grp) {
        pgb_surface obj = pgb_surface_create(dst->w, dst->h, 0);
        if (obj.rgba) {
            obj.clip = dst->clip;
            pgb_composite_surface(&obj, &tex, tex_to_dst, 1.0, PGB_BM_NORMAL, NULL, nthreads);
            obj.clip = NULL;
            group_commit_object(parent_grp, &obj, false, 0, 0, 0, (float)alpha, bm, smask);
            pgb_surface_free(&obj);
        }
    } else {
        pgb_composite_surface(dst, &tex, tex_to_dst, alpha, bm, smask, nthreads);
    }

    if (owned_tex) pgb_surface_free(&tex);
    else free(tex.clip);
    return 0;
}

int pgb_render_form_xobject(pgb_doc *doc, int form_obj_num, const pgb_obj *form_obj,
                            pgb_mat ctm, pgb_surface *dst,
                            double alpha, pgb_blend_mode bm, const uint8_t *smask,
                            int nthreads, int depth) {
    return render_form_xobject_ex(doc, form_obj_num, form_obj, ctm, dst, NULL,
                                  alpha, bm, smask, nthreads, depth, false);
}

void pgb_exec_glyph_stream(pgb_doc *doc, const pgb_obj *resources,
                           const uint8_t *code, size_t clen, pgb_mat glyph_to_dev,
                           pgb_surface *surf, float r, float g, float b, float alpha,
                           pgb_blend_mode bm, const uint8_t *smask, int nthreads, int depth) {
    if (!code || clen == 0 || depth > 16) return;
    render_ctx sub;
    memset(&sub, 0, sizeof(sub));
    sub.doc = doc;
    sub.surf = surf;
    sub.ext_clip = surf->clip;
    sub.resources = resources;
    sub.page_to_dev = glyph_to_dev;
    sub.nthreads = nthreads;
    sub.depth = depth + 1;
    gs_init_default(&sub.stk[0], glyph_to_dev);
    sub.stk[0].fr = sub.stk[0].sr = r;
    sub.stk[0].fg = sub.stk[0].sg = g;
    sub.stk[0].fb = sub.stk[0].sb = b;
    sub.stk[0].ca = sub.stk[0].CA = alpha;
    sub.stk[0].bm = bm;
    sub.stk[0].smask = smask;
    sub.stk[0].smask_ref = NULL;
    pgb_path_init(&sub.path);
    pgb_path_init(&sub.text_clip_path);
    exec_content_bytes(&sub, code, clen, true);
    flush_stroke_batch(&sub);
    free(sub.dot_mask);
    free(sub.stroke_batch);
    for (int i = 0; i <= sub.sp; i++) gs_cleanup(&sub.stk[i]);
    mask_ref_release(sub.clip_ref);
    clear_cached_font(&sub);
    surf->clip = sub.ext_clip;
    pgb_path_free(&sub.path);
    pgb_path_free(&sub.text_clip_path);
}

/* ============================================================================
 * Unified ISO 32000-1 §8.5.4 Path-Ending Exit (paint under OLD clip, THEN commit W/W*, THEN reset)
 * ============================================================================ */
typedef enum path_end_op {
    PGB_END_N = 0,
    PGB_END_F,
    PGB_END_F_EO,
    PGB_END_S,
    PGB_END_S_CLOSE,
    PGB_END_B,
    PGB_END_B_EO,
    PGB_END_B_CLOSE,
    PGB_END_B_CLOSE_EO
} path_end_op;

static bool try_stroke_zero_len_dots(render_ctx *rc, const gs_state *g) {
    if (rc->grp || rc->path.has_deferred_cubics || rc->path.subs_len == 0) return false;
    for (size_t si = 0; si < rc->path.subs_len; si++) {
        const pgb_subpath *sp = &rc->path.subs[si];
        if (sp->count == 1) continue;
        if (sp->count >= 2) {
            const pgb_pt *pts = rc->path.pts + sp->start;
            bool all_eq = true;
            for (uint32_t k = 1; k < sp->count; k++) {
                if (pts[k].x != pts[0].x || pts[k].y != pts[0].y) { all_eq = false; break; }
            }
            if (all_eq) continue;
        }
        return false;
    }
    /* All subpaths are zero-length: ISO 32000-1 §8.4.3.3 draws filled circles ONLY for round cap (1 J) */
    if (g->line_cap != 1) return true;
    double wpx = g->lw * g->ctm_scale;
    if (wpx <= 0.0) wpx = 0.05;
    int W = rc->surf->w, H = rc->surf->h;
    if (g->bm == PGB_BM_NORMAL && g->CA >= 0.999f && !g->smask && g->dash_len == 0 &&
        wpx <= 8.0 && (int64_t)W * (int64_t)H <= 4194304) {
        if (rc->stroke_len > 0) flush_stroke_batch(rc);
        uint8_t cr = pgb_f2u8(g->sr), cg = pgb_f2u8(g->sg), cb = pgb_f2u8(g->sb);
        if (rc->dot_active && (rc->dot_r != cr || rc->dot_g != cg || rc->dot_b != cb)) {
            flush_dot_batch(rc);
        }
        if (!rc->dot_mask) {
            rc->dot_mask = (uint16_t *)calloc((size_t)W * (size_t)H, sizeof(uint16_t));
            if (!rc->dot_mask) return false;
            rc->dot_y0 = H; rc->dot_y1 = 0;
        }
        rc->dot_active = true;
        rc->dot_r = cr; rc->dot_g = cg; rc->dot_b = cb;
        float r4 = (float)(2.0 * wpx);
        float r2_16 = r4 * r4;
        float ma4 = (float)(g->ctm.a * 4.0), mb4 = (float)(g->ctm.b * 4.0);
        float mc4 = (float)(g->ctm.c * 4.0), md4 = (float)(g->ctm.d * 4.0);
        float me4 = (float)(g->ctm.e * 4.0 - 0.5), mf4 = (float)(g->ctm.f * 4.0 - 0.5);
        int cgx0, cgx1, cgy0, cgy1;
        dot_4x4_clip_bounds(W, H, g->clip_is_rect, g->clip_x0, g->clip_y0, g->clip_x1, g->clip_y1,
                            &cgx0, &cgx1, &cgy0, &cgy1);
        bool iso = ctm_is_isotropic(g->ctm);
        double r_u = (g->lw > 0.0) ? (0.5 * g->lw) : (0.025 / (g->ctm_scale + 1e-18));
        for (size_t si = 0; si < rc->path.subs_len; si++) {
            const pgb_subpath *sp = &rc->path.subs[si];
            /* ISO 32000-1 §8.5.3.2: a lone unclosed moveto produces NO mark */
            if (sp->count == 1 && !sp->closed) continue;
            const pgb_pt pt = rc->path.pts[sp->start];
            float scx = ma4 * pt.x + mc4 * pt.y + me4;
            float scy = mb4 * pt.x + md4 * pt.y + mf4;
            if (PGB_LIKELY(iso)) {
                stamp_dot_4x4_subpx(rc->dot_mask, W, scx, scy, r4, r2_16,
                                    cgx0, cgx1, cgy0, cgy1, &rc->dot_y0, &rc->dot_y1);
            } else {
                stamp_dot_4x4_ellipse(rc->dot_mask, W, scx, scy, g->ctm, r_u,
                                      cgx0, cgx1, cgy0, cgy1, &rc->dot_y0, &rc->dot_y1);
            }
        }
        return true;
    }
    /* General fallback (translucent, blend mode, smask, or large diameter > 8 px) -> draw_segment_analytic */
    return false;
}

static inline bool path_has_stroke_joins(const pgb_path *path) {
    for (size_t si = 0; si < path->subs_len; si++) {
        const pgb_subpath *sp = &path->subs[si];
        if (sp->count >= 3 || (sp->count >= 2 && sp->closed)) return true;
    }
    return false;
}

static inline void commit_clip_path_cow(render_ctx *rc, const pgb_path *cpath, pgb_mat ctm,
                                        bool eo, bool check_rect) {
    size_t npx = (size_t)rc->surf->w * (size_t)rc->surf->h;
    bool had = (rc->surf->clip != NULL);
    float rx0 = 0.0f, ry0 = 0.0f, rx1 = 0.0f, ry1 = 0.0f;
    bool is_rect = check_rect && path_is_axis_aligned_rect(cpath, ctm, &rx0, &ry0, &rx1, &ry1);
    if (!rc->clip_ref) {
        rc->clip_ref = mask_ref_alloc(npx);
        if (rc->clip_ref && rc->ext_clip) memcpy(rc->clip_ref->data, rc->ext_clip, npx);
    } else {
        mask_ref_ensure_unique(&rc->clip_ref, npx);
    }
    if (rc->clip_ref) {
        rc->surf->clip = rc->clip_ref->data;
        pgb_raster_clip_mask(cpath, ctm, eo, rc->surf->w, rc->surf->h, rc->surf->clip, had);
        gs_state *g = &rc->stk[rc->sp];
        if (!had && is_rect) {
            g->clip_is_rect = true;
            g->clip_x0 = rx0; g->clip_y0 = ry0;
            g->clip_x1 = rx1; g->clip_y1 = ry1;
        } else if (had && g->clip_is_rect && is_rect) {
            if (rx0 > g->clip_x0) g->clip_x0 = rx0;
            if (ry0 > g->clip_y0) g->clip_y0 = ry0;
            if (rx1 < g->clip_x1) g->clip_x1 = rx1;
            if (ry1 < g->clip_y1) g->clip_y1 = ry1;
        } else {
            g->clip_is_rect = false;
        }
    }
    rc->surf_is_uniform = false;
}

static void commit_text_clip(render_ctx *rc) {
    if (!rc->has_text_clip) return;
    rc->has_text_clip = false;
    if (rc->text_clip_path.subs_len > 0) {
        materialize_lt_if_active(rc, true);
        flush_stroke_batch(rc);
        pgb_path_ensure_flat(&rc->text_clip_path);
        commit_clip_path_cow(rc, &rc->text_clip_path, pgb_mat_ident(), false, false);
    }
    pgb_path_reset(&rc->text_clip_path);
}

static void fill_path_with_pattern(render_ctx *rc, const pgb_path *path, pgb_mat path_ctm, bool fill_eo) {
    gs_state *g = &rc->stk[rc->sp];
    if (!rc->resources || !g->fill_pat_name[0]) return;
    pgb_obj *pd = pgb_dict_get(rc->resources, "Pattern");
    bool pd_o = false; pd = pgb_resolve(rc->doc, pd, &pd_o);
    if (pd) {
        pgb_obj *pref = pgb_dict_get(pd, g->fill_pat_name);
        int pnum = (pref && pref->type == PGB_OBJ_REF) ? pref->u.ref.num : 0;
        bool p_o = false; pgb_obj *po = pgb_resolve(rc->doc, pref, &p_o);
        if (po) {
            int64_t ptype = 1;
            pgb_obj_as_int(pgb_dict_get(po, "PatternType"), &ptype);
            if (ptype == 2) {
                /* PatternType 2: Shading Pattern (ISO §8.7.4.3 supports /Background!) */
                pgb_mat pmat = pgb_mat_ident();
                pgb_obj *ma = pgb_dict_get(po, "Matrix");
                if (ma && ma->type == PGB_OBJ_ARRAY && ma->u.arr.len >= 6) {
                    pgb_obj_as_num(ma->u.arr.items[0], &pmat.a);
                    pgb_obj_as_num(ma->u.arr.items[1], &pmat.b);
                    pgb_obj_as_num(ma->u.arr.items[2], &pmat.c);
                    pgb_obj_as_num(ma->u.arr.items[3], &pmat.d);
                    pgb_obj_as_num(ma->u.arr.items[4], &pmat.e);
                    pgb_obj_as_num(ma->u.arr.items[5], &pmat.f);
                }
                pgb_mat sh_ctm = pgb_mat_mul(pmat, rc->page_to_dev);
                pgb_obj *sh_ref = pgb_dict_get(po, "Shading");
                int sh_num = (sh_ref && sh_ref->type == PGB_OBJ_REF) ? sh_ref->u.ref.num : 0;
                bool sh_o = false;
                pgb_obj *sh = pgb_resolve(rc->doc, sh_ref, &sh_o);
                if (sh) {
                    /* Parse optional /Background on Shading Pattern (NEVER on bare `sh`!) */
                    bool has_sh_bg = false;
                    float bgr = 0.0f, bgg = 0.0f, bgb = 0.0f;
                    bool bgo = false;
                    pgb_obj *bg_arr = pgb_resolve(rc->doc, pgb_dict_get(sh, "Background"), &bgo);
                    if (bg_arr && bg_arr->type == PGB_OBJ_ARRAY && bg_arr->u.arr.len > 0) {
                        double bc[8] = {0};
                        int nbc = (int)(bg_arr->u.arr.len > 8 ? 8 : bg_arr->u.arr.len);
                        for (int bi = 0; bi < nbc; bi++) pgb_obj_as_num(bg_arr->u.arr.items[bi], &bc[bi]);
                        pgb_obj *scs = pgb_dict_get(sh, "ColorSpace");
                        if (scs && eval_cs_obj_rgb(rc->doc, scs, bc, nbc, &bgr, &bgg, &bgb, 0)) {
                            has_sh_bg = true;
                        } else if (nbc == 1) {
                            bgr = bgg = bgb = (float)pgb_clampd(bc[0], 0.0, 1.0);
                            has_sh_bg = true;
                        } else if (nbc >= 3) {
                            bgr = (float)pgb_clampd(bc[0], 0.0, 1.0);
                            bgg = (float)pgb_clampd(bc[1], 0.0, 1.0);
                            bgb = (float)pgb_clampd(bc[2], 0.0, 1.0);
                            has_sh_bg = true;
                        }
                    }
                    if (bgo) pgb_obj_free(bg_arr);

                    size_t npx = (size_t)rc->surf->w * (size_t)rc->surf->h;
                    uint8_t *old_clip = rc->surf->clip;
                    uint8_t *tmp_clip = (uint8_t *)malloc(npx);
                    if (tmp_clip) {
                        if (old_clip) memcpy(tmp_clip, old_clip, npx);
                        pgb_raster_clip_mask(path, path_ctm, fill_eo,
                                             rc->surf->w, rc->surf->h, tmp_clip, old_clip != NULL);
                        if (rc->grp || (has_sh_bg && (g->ca < 0.999f || g->bm != PGB_BM_NORMAL || g->smask))) {
                            pgb_surface obj = pgb_surface_create(rc->surf->w, rc->surf->h, 0);
                            if (obj.rgba) {
                                obj.clip = tmp_clip;
                                if (has_sh_bg) {
                                    pgb_raster_fill(&obj, path, path_ctm, fill_eo,
                                                    bgr, bgg, bgb, 1.0f, PGB_BM_NORMAL, NULL, rc->nthreads);
                                }
                                pgb_surface *saved_surf = rc->surf;
                                float saved_ca = g->ca;
                                pgb_blend_mode saved_bm = g->bm;
                                const uint8_t *saved_sm = g->smask;
                                rc->surf = &obj; g->ca = 1.0f; g->bm = PGB_BM_NORMAL; g->smask = NULL;
                                render_shading_obj(rc, sh, sh_num, sh_ctm);
                                rc->surf = saved_surf; g->ca = saved_ca; g->bm = saved_bm; g->smask = saved_sm;
                                obj.clip = NULL;
                                if (rc->grp) {
                                    group_commit_object(rc->grp, &obj, false, 0, 0, 0, g->ca, g->bm, g->smask);
                                } else {
                                    pgb_composite_surface(rc->surf, &obj, pgb_mat_ident(),
                                                          g->ca, g->bm, g->smask, rc->nthreads);
                                }
                                pgb_surface_free(&obj);
                            }
                        } else {
                            if (has_sh_bg) {
                                pgb_raster_fill(rc->surf, path, path_ctm, fill_eo,
                                                bgr, bgg, bgb, g->ca, g->bm, g->smask, rc->nthreads);
                            }
                            rc->surf->clip = tmp_clip;
                            render_shading_obj(rc, sh, sh_num, sh_ctm);
                            rc->surf->clip = old_clip;
                        }
                        free(tmp_clip);
                    }
                }
                if (sh_o) pgb_obj_free(sh);
            } else {
                if (rc->grp) {
                    pgb_surface obj = pgb_surface_create(rc->surf->w, rc->surf->h, 0);
                    if (obj.rgba) {
                        obj.clip = rc->surf->clip;
                        pgb_render_tiling_pattern(rc->doc, pnum, po, rc->page_to_dev, path_ctm,
                                                  path, fill_eo, g->fr, g->fg, g->fb,
                                                  &obj, 1.0, PGB_BM_NORMAL, NULL, rc->nthreads);
                        obj.clip = NULL;
                        group_commit_object(rc->grp, &obj, false, 0, 0, 0, g->ca, g->bm, g->smask);
                        pgb_surface_free(&obj);
                    }
                } else {
                    pgb_render_tiling_pattern(rc->doc, pnum, po, rc->page_to_dev, path_ctm,
                                              path, fill_eo, g->fr, g->fg, g->fb,
                                              rc->surf, g->ca, g->bm, g->smask, rc->nthreads);
                }
            }
        }
        if (p_o) pgb_obj_free(po);
    }
    if (pd_o) pgb_obj_free(pd);
}

static void end_path(render_ctx *rc, path_end_op op) {
    gs_state *g = &rc->stk[rc->sp];
    bool do_close  = (op == PGB_END_S_CLOSE || op == PGB_END_B_CLOSE || op == PGB_END_B_CLOSE_EO);
    bool do_fill   = (op == PGB_END_F || op == PGB_END_F_EO || op == PGB_END_B || op == PGB_END_B_EO ||
                      op == PGB_END_B_CLOSE || op == PGB_END_B_CLOSE_EO);
    bool fill_eo   = (op == PGB_END_F_EO || op == PGB_END_B_EO || op == PGB_END_B_CLOSE_EO);
    bool do_stroke = (op == PGB_END_S || op == PGB_END_S_CLOSE || op == PGB_END_B || op == PGB_END_B_EO ||
                      op == PGB_END_B_CLOSE || op == PGB_END_B_CLOSE_EO);

    if (do_close) pgb_path_close(&rc->path);

    if (rc->oc_hidden_depth > 0) {
        do_fill = false;
        do_stroke = false;
    }

    /* 1. Submit requested painting operation under OLD clip */
    if (do_fill) {
        bool handled_by_lt = false;
        if (!rc->grp && pgb_clip_lt_is_active(rc->lt) && !do_stroke && !g->fill_is_pat && !g->smask && rc->stroke_len == 0) {
            if (pgb_clip_lt_paint(rc->lt, &rc->path, g->ctm, g->fr, g->fg, g->fb, g->ca, g->bm)) {
                handled_by_lt = true;
            }
        }
        if (!handled_by_lt) {
            materialize_lt_if_active(rc, true);
            pgb_path_ensure_flat(&rc->path);
            flush_stroke_batch(rc);
            if (!rc->grp && rc->bg_pending) {
                if (!g->fill_is_pat && g->bm == PGB_BM_NORMAL && g->ca >= 0.999f &&
                    !rc->surf->clip && !g->smask &&
                    path_covers_full_surface_opaque_rect(&rc->path, g->ctm, rc->surf->w, rc->surf->h)) {
                    rc->bg_pending = false;
                } else {
                    ensure_bg_cleared(rc);
                }
            }
            if (g->fill_is_pat && rc->resources && g->fill_pat_name[0]) {
                fill_path_with_pattern(rc, &rc->path, g->ctm, fill_eo);
            } else if (rc->grp) {
                pgb_surface obj = pgb_surface_create(rc->surf->w, rc->surf->h, 0);
                if (obj.rgba) {
                    obj.clip = rc->surf->clip;
                    pgb_raster_fill(&obj, &rc->path, g->ctm, fill_eo,
                                    g->fr, g->fg, g->fb, 1.0f, PGB_BM_NORMAL, NULL, rc->nthreads);
                    obj.clip = NULL;
                    group_commit_object(rc->grp, &obj, true, g->fr, g->fg, g->fb, g->ca, g->bm, g->smask);
                    pgb_surface_free(&obj);
                }
            } else {
                pgb_raster_fill(rc->surf, &rc->path, g->ctm, fill_eo,
                                g->fr, g->fg, g->fb, g->ca, g->bm, g->smask, rc->nthreads);
            }
            rc->surf_is_uniform = false;
        }
    }

    if (do_stroke) {
        materialize_lt_if_active(rc, true);
        if (!rc->grp) ensure_bg_cleared(rc);
        pgb_path_ensure_flat(&rc->path);
        rc->surf_is_uniform = false;
        bool batched = (!rc->grp && !do_fill && !rc->clip_pending && try_stroke_zero_len_dots(rc, g));
        if (!batched && !rc->grp && !do_fill && !rc->clip_pending && g->bm == PGB_BM_NORMAL && !rc->surf->clip && !g->smask) {
            double scale = g->ctm_scale;
            double wpx = g->lw * scale;
            if (wpx <= 0.0) wpx = 0.05;
            bool joins_matter = ((wpx > 1.5 || (g->line_join == 0 && wpx > 1.0)) && path_has_stroke_joins(&rc->path));
            if (!joins_matter && (g->line_cap != 1 || wpx <= 1.5)) {
                float eff_a = g->CA;
                bool can_batch = true;
                uint8_t is_md = 0;
                if (g->dash_len > 0) {
                    int dn = g->dash_len > 32 ? 32 : g->dash_len;
                    double total_p = 0.0, on_p = 0.0;
                    if (dn & 1) {
                        for (int k = 0; k < dn; k++) total_p += g->dash[k] * 2.0;
                        on_p = total_p * 0.5;
                    } else {
                        for (int k = 0; k < dn; k++) { total_p += g->dash[k]; if ((k & 1) == 0) on_p += g->dash[k]; }
                    }
                    if (total_p > 0.0) {
                        if (total_p * scale < 0.002) { eff_a *= (float)(on_p / total_p); is_md = 1; }
                        else can_batch = false;
                    }
                }
                if (can_batch) {
                    /* Flush when color or micro-dash mode changes so each same-color micro-dash family
                     * is accumulated cleanly without conflation holes! */
                    if (rc->stroke_len > 0 &&
                        (rc->stroke_batch[0].is_micro_dash != is_md ||
                         (is_md && (rc->stroke_batch[0].fr != g->sr * 255.0f ||
                                    rc->stroke_batch[0].fg != g->sg * 255.0f ||
                                    rc->stroke_batch[0].fb != g->sb * 255.0f)))) {
                        flush_stroke_batch(rc);
                    }
                    uint8_t cr = pgb_f2u8(g->sr), cg = pgb_f2u8(g->sg), cb = pgb_f2u8(g->sb), ca = pgb_f2u8(eff_a);
                    if (eff_a > 1e-6f) {
                        if (wpx < 1.0 && rc->path.subs_len >= 4096) {
                            flush_stroke_batch(rc);
                            pgb_raster_stroke_thin_path(rc->surf, &rc->path, g->ctm, (float)wpx,
                                                        cr, cg, cb, ca, rc->nthreads);
                            /* Reclaim massive transient path buffers (e.g. abismo L10 1M rects = 64 MB) */
                            if (rc->path.pts_cap > 262144) {
                                pgb_path_free(&rc->path);
                                pgb_path_init(&rc->path);
                            }
                        } else {
                            uint8_t cap_code = (wpx <= 1.5 && g->line_cap == 1) ? 0 : (uint8_t)g->line_cap;
                            float ma = (float)g->ctm.a, mb = (float)g->ctm.b, mc = (float)g->ctm.c, md = (float)g->ctm.d;
                            float me = (float)g->ctm.e, mf = (float)g->ctm.f;
                            for (size_t si = 0; si < rc->path.subs_len; si++) {
                                const pgb_subpath *sp = &rc->path.subs[si];
                                if (sp->count < 2) continue;
                                const pgb_pt *pts = rc->path.pts + sp->start;
                                size_t nseg = sp->closed ? sp->count : (sp->count - 1);
                                for (size_t k = 0; k < nseg; k++) {
                                    size_t j = (k + 1 == sp->count) ? 0 : (k + 1);
                                    float x0 = ma * pts[k].x + mc * pts[k].y + me;
                                    float y0 = mb * pts[k].x + md * pts[k].y + mf;
                                    float x1 = ma * pts[j].x + mc * pts[j].y + me;
                                    float y1 = mb * pts[j].x + md * pts[j].y + mf;
                                    push_stroke_seg(rc, x0, y0, x1, y1, wpx, cap_code,
                                                    g->sr, g->sg, g->sb, eff_a, cr, cg, cb, ca, is_md);
                                }
                                if (rc->stroke_len >= 262144) flush_stroke_batch(rc);
                            }
                            if (rc->stroke_len >= 65536) flush_stroke_batch(rc);
                        }
                    }
                    batched = true;
                }
            }
        }
        if (!batched) {
            flush_stroke_batch(rc);
            if (rc->grp) {
                pgb_surface obj = pgb_surface_create(rc->surf->w, rc->surf->h, 0);
                if (obj.rgba) {
                    obj.clip = rc->surf->clip;
                    pgb_raster_stroke(&obj, &rc->path, g->ctm, g->lw, g->line_cap, g->line_join,
                                      g->miter_limit, g->dash, g->dash_len, g->dash_phase,
                                      g->sr, g->sg, g->sb, 1.0f, PGB_BM_NORMAL, NULL, rc->nthreads);
                    obj.clip = NULL;
                    group_commit_object(rc->grp, &obj, true, g->sr, g->sg, g->sb, g->CA, g->bm, g->smask);
                    pgb_surface_free(&obj);
                }
            } else {
                pgb_raster_stroke(rc->surf, &rc->path, g->ctm, g->lw, g->line_cap, g->line_join,
                                  g->miter_limit, g->dash, g->dash_len, g->dash_phase,
                                  g->sr, g->sg, g->sb, g->CA, g->bm, g->smask, rc->nthreads);
            }
        }
    }

    /* 2. Commit pending clip (W / W*) AFTER painting under old clip */
    if (rc->clip_pending) {
        if (rc->dot_active || rc->stroke_len > 0) flush_stroke_batch(rc);
        /* If lt is active at a shallower q depth, materialize & backfill saved clips before clipping! */
        if (pgb_clip_lt_is_active(rc->lt) && rc->sp > rc->lt_base_sp) {
            materialize_lt_if_active(rc, true);
        }
        bool admitted = false;
        if (!rc->grp && rc->lt && !rc->surf->clip) {
            bool was_active = pgb_clip_lt_is_active(rc->lt);
            bool use_overlay = !rc->surf_is_uniform || rc->sp > 0;
            if (pgb_clip_lt_add_clip(rc->lt, &rc->path, g->ctm, use_overlay)) {
                admitted = true;
                if (!was_active) rc->lt_base_sp = rc->sp;
                rc->path.defer_flatten = true;
            }
        }
        if (!admitted) {
            materialize_lt_if_active(rc, true);
            pgb_path_ensure_flat(&rc->path);
            commit_clip_path_cow(rc, &rc->path, g->ctm, rc->clip_eo, true);
        }
        rc->clip_pending = false;
    }

    /* 3. Discard current path on this single exit */
    pgb_path_reset(&rc->path);
    if (pgb_clip_lt_is_active(rc->lt)) rc->path.defer_flatten = true;
}

/* Inline a non-group Form XObject directly onto caller's render_ctx (preserves rc->lt & CoW clip!) */
static void inline_form_xobject(render_ctx *rc, const pgb_obj *form_obj,
                                const double bbox[4], pgb_mat full_ctm, bool bbox_covers_dst) {
    if (rc->depth > 32) return;
    /* Save outer streaming tail & state */
    uint8_t saved_tail[8192];
    size_t saved_tail_len = rc->tail_len;
    if (saved_tail_len > 0) {
        if (saved_tail_len > sizeof(saved_tail)) saved_tail_len = sizeof(saved_tail);
        memcpy(saved_tail, rc->tail, saved_tail_len);
        rc->tail_len = 0;
    }
    const pgb_obj *saved_res = rc->resources;
    pgb_mat saved_p2d = rc->page_to_dev;
    int saved_depth = rc->depth;
    int saved_sp = rc->sp;
    int saved_oc_sp = rc->oc_sp;
    int saved_oc_hidden = rc->oc_hidden_depth;

    /* Implicit ISO §8.10.1 Form q-frame (CoW, preserves rc->lt!) */
    if (rc->sp + 1 < 32) {
        gs_state *g = &rc->stk[rc->sp];
        gs_copy(&rc->stk[rc->sp + 1], g);
        if (pgb_clip_lt_is_active(rc->lt)) {
            rc->stk[rc->sp + 1].lt_saved_clip = true;
            rc->stk[rc->sp + 1].saved_clip_ref = NULL;
        } else {
            rc->stk[rc->sp + 1].lt_saved_clip = false;
            rc->stk[rc->sp + 1].saved_clip_ref = mask_ref_retain(rc->clip_ref);
        }
        rc->sp++;
    }
    gs_state *fg = &rc->stk[rc->sp];
    fg->ctm = full_ctm;
    fg->ctm_scale = pgb_mat_scale(full_ctm);
    rc->page_to_dev = full_ctm;
    rc->depth = saved_depth + 1;

    bool r_owned = false;
    pgb_obj *fres = pgb_resolve(rc->doc, pgb_dict_get(form_obj, "Resources"), &r_owned);
    if (fres) rc->resources = fres;

    /* Clip to Form /BBox unless it already provably covers the entire destination */
    if (!bbox_covers_dst) {
        pgb_path bpath;
        pgb_path_init(&bpath);
        pgb_path_rect(&bpath, bbox[0], bbox[1], bbox[2] - bbox[0], bbox[3] - bbox[1]);
        if (pgb_clip_lt_is_active(rc->lt) && rc->sp > rc->lt_base_sp) {
            materialize_lt_if_active(rc, true);
        }
        materialize_lt_if_active(rc, true);
        pgb_path_ensure_flat(&bpath);
        commit_clip_path_cow(rc, &bpath, full_ctm, false, true);
        pgb_path_free(&bpath);
    }

    rc->n_nums = 0;
    rc->in_array = false;
    rc->has_str = false;
    rc->str_len = 0;

    run_content_stream_obj(rc, form_obj);
    exec_content_bytes(rc, NULL, 0, true);
    flush_stroke_batch(rc);

    /* Unwind Form q-frame (and any unbalanced inner q frames) back to saved_sp */
    while (rc->sp > saved_sp) {
        gs_state *top = &rc->stk[rc->sp];
        if (pgb_clip_lt_is_active(rc->lt)) {
            if (!top->lt_saved_clip) {
                materialize_lt_if_active(rc, false);
                mask_ref_release(rc->clip_ref);
                rc->clip_ref = top->saved_clip_ref;
                top->saved_clip_ref = NULL;
                rc->surf->clip = rc->clip_ref ? rc->clip_ref->data : rc->ext_clip;
            }
        } else {
            mask_ref_release(rc->clip_ref);
            rc->clip_ref = top->saved_clip_ref;
            top->saved_clip_ref = NULL;
            rc->surf->clip = rc->clip_ref ? rc->clip_ref->data : rc->ext_clip;
        }
        gs_cleanup(top);
        rc->sp--;
    }

    rc->resources = saved_res;
    rc->page_to_dev = saved_p2d;
    rc->depth = saved_depth;
    rc->oc_sp = saved_oc_sp;
    rc->oc_hidden_depth = saved_oc_hidden;
    if (r_owned) {
        if (rc->cached_fdict_res == fres) clear_cached_font(rc);
        pgb_obj_free(fres);
    }

    if (saved_tail_len > 0) {
        memcpy(rc->tail, saved_tail, saved_tail_len);
        rc->tail_len = saved_tail_len;
    }
}

/* ============================================================================
 * Content Stream Operator Dispatch (supports all ISO 32000 + Pluma variants!)
 * ============================================================================ */
static void dispatch_op(render_ctx *rc, const uint8_t *os, size_t olen) {
    gs_state *g = &rc->stk[rc->sp];
    double *N = rc->nums;
    int nn = rc->n_nums;

    if (olen == 1 && (os[0] == '\'' || os[0] == '"')) {
        /* ISO 32000-1 Table 109: next line (setting Tw and Tc first for ") and show the string */
        if (os[0] == '"' && nn >= 2) { g->tw = N[nn - 2]; g->tc = N[nn - 1]; }
        pgb_mat tr = { 1, 0, 0, 1, 0.0, -g->tl };
        rc->tlm = pgb_mat_mul(tr, rc->tlm);
        rc->tm = rc->tlm;
        os = (const uint8_t *)"Tj";
        olen = 2;
    }

    if (olen == 1) {
        switch (os[0]) {
        case 'q':
            /* CoW frame push: NEVER eagerly materialize rc->lt or memcpy(W*H)! */
            if (rc->stroke_len > 0 || rc->dot_active) flush_stroke_batch(rc);
            if (rc->sp + 1 < 32) {
                gs_copy(&rc->stk[rc->sp + 1], g);
                if (pgb_clip_lt_is_active(rc->lt)) {
                    rc->stk[rc->sp + 1].lt_saved_clip = true;
                    rc->stk[rc->sp + 1].saved_clip_ref = NULL;
                } else {
                    rc->stk[rc->sp + 1].lt_saved_clip = false;
                    rc->stk[rc->sp + 1].saved_clip_ref = mask_ref_retain(rc->clip_ref);
                }
                rc->sp++;
            }
            break;
        case 'Q':
            if (rc->stroke_len > 0 || rc->dot_active) flush_stroke_batch(rc);
            if (rc->sp > 0) {
                if (pgb_clip_lt_is_active(rc->lt)) {
                    if (!g->lt_saved_clip) {
                        /* lt started inside this q..Q frame -> materialize pixels and restore outer clip */
                        materialize_lt_if_active(rc, false);
                        mask_ref_release(rc->clip_ref);
                        rc->clip_ref = g->saved_clip_ref;
                        g->saved_clip_ref = NULL;
                        rc->surf->clip = rc->clip_ref ? rc->clip_ref->data : rc->ext_clip;
                    }
                    /* else: no clip modified inside q..Q -> keep rc->lt live in O(1)! */
                } else {
                    mask_ref_release(rc->clip_ref);
                    rc->clip_ref = g->saved_clip_ref;
                    g->saved_clip_ref = NULL;
                    rc->surf->clip = rc->clip_ref ? rc->clip_ref->data : rc->ext_clip;
                }
                gs_cleanup(g);
                rc->sp--;
            }
            break;
        case 'm':
            if (nn >= 2) pgb_path_moveto(&rc->path, N[nn - 2], N[nn - 1]);
            break;
        case 'l':
            if (nn >= 2) pgb_path_lineto(&rc->path, N[nn - 2], N[nn - 1]);
            break;
        case 'c':
            if (nn >= 6) pgb_path_curveto(&rc->path, N[nn - 6], N[nn - 5], N[nn - 4], N[nn - 3], N[nn - 2], N[nn - 1]);
            break;
        case 'v':
            if (nn >= 4) pgb_path_curveto(&rc->path, rc->path.cur_x, rc->path.cur_y, N[nn - 4], N[nn - 3], N[nn - 2], N[nn - 1]);
            break;
        case 'y':
            if (nn >= 4) pgb_path_curveto(&rc->path, N[nn - 4], N[nn - 3], N[nn - 2], N[nn - 1], N[nn - 2], N[nn - 1]);
            break;
        case 'h':
            pgb_path_close(&rc->path);
            break;
        case 'w':
            if (nn >= 1) g->lw = N[nn - 1];
            break;
        case 'J':
            if (nn >= 1) g->line_cap = (int)N[nn - 1];
            break;
        case 'j':
            if (nn >= 1) g->line_join = (int)N[nn - 1];
            break;
        case 'M':
            if (nn >= 1 && N[nn - 1] >= 1.0) g->miter_limit = N[nn - 1];
            break;
        case 'd':
            if (nn >= 1) {
                g->dash_phase = N[nn - 1];
                g->dash_len = rc->n_arr_nums > 32 ? 32 : rc->n_arr_nums;
                for (int i = 0; i < g->dash_len; i++) g->dash[i] = rc->arr_nums[i];
                rc->n_arr_nums = 0;
            }
            break;
        case 'g':
            if (nn >= 1) { g->fr = g->fg = g->fb = (float)pgb_clampd(N[nn - 1], 0.0, 1.0); g->fill_is_pat = false; g->fill_cs_name[0] = '\0'; }
            break;
        case 'G':
            if (nn >= 1) { g->sr = g->sg = g->sb = (float)pgb_clampd(N[nn - 1], 0.0, 1.0); g->stroke_cs_name[0] = '\0'; }
            break;
        case 'k':
            if (nn >= 4) {
                double c = N[nn-4], m = N[nn-3], y = N[nn-2], k = N[nn-1];
                g->fr = (float)pgb_clampd((1.0 - c) * (1.0 - k), 0.0, 1.0);
                g->fg = (float)pgb_clampd((1.0 - m) * (1.0 - k), 0.0, 1.0);
                g->fb = (float)pgb_clampd((1.0 - y) * (1.0 - k), 0.0, 1.0);
                g->fill_is_pat = false;
                g->fill_cs_name[0] = '\0';
            }
            break;
        case 'K':
            if (nn >= 4) {
                double c = N[nn-4], m = N[nn-3], y = N[nn-2], k = N[nn-1];
                g->sr = (float)pgb_clampd((1.0 - c) * (1.0 - k), 0.0, 1.0);
                g->sg = (float)pgb_clampd((1.0 - m) * (1.0 - k), 0.0, 1.0);
                g->sb = (float)pgb_clampd((1.0 - y) * (1.0 - k), 0.0, 1.0);
                g->stroke_cs_name[0] = '\0';
            }
            break;
        case 'W':
            rc->clip_pending = true; rc->clip_eo = false;
            break;
        case 'n':
            end_path(rc, PGB_END_N);
            break;
        case 'f': case 'F':
            end_path(rc, PGB_END_F);
            break;
        case 'S':
            end_path(rc, PGB_END_S);
            break;
        case 's':
            end_path(rc, PGB_END_S_CLOSE);
            break;
        case 'B':
            end_path(rc, PGB_END_B);
            break;
        case 'b':
            end_path(rc, PGB_END_B_CLOSE);
            break;
        }
    } else if (olen == 2) {
        if (memcmp(os, "cm", 2) == 0 && nn >= 6) {
            pgb_mat m = { N[nn-6], N[nn-5], N[nn-4], N[nn-3], N[nn-2], N[nn-1] };
            if (!(fabs(m.a - 1.0) <= 1e-12 && fabs(m.b) <= 1e-12 && fabs(m.c) <= 1e-12 &&
                  fabs(m.d - 1.0) <= 1e-12 && fabs(m.e) <= 1e-12 && fabs(m.f) <= 1e-12)) {
                g->ctm = pgb_mat_mul(m, g->ctm);
                g->ctm_scale = pgb_mat_scale(g->ctm);
            }
        } else if (memcmp(os, "re", 2) == 0 && nn >= 4) {
            pgb_path_rect(&rc->path, N[nn-4], N[nn-3], N[nn-2], N[nn-1]);
        } else if (memcmp(os, "rg", 2) == 0 && nn >= 3) {
            g->fr = (float)pgb_clampd(N[nn-3], 0.0, 1.0);
            g->fg = (float)pgb_clampd(N[nn-2], 0.0, 1.0);
            g->fb = (float)pgb_clampd(N[nn-1], 0.0, 1.0);
            g->fill_is_pat = false;
            g->fill_cs_name[0] = '\0';
        } else if (memcmp(os, "RG", 2) == 0 && nn >= 3) {
            g->sr = (float)pgb_clampd(N[nn-3], 0.0, 1.0);
            g->sg = (float)pgb_clampd(N[nn-2], 0.0, 1.0);
            g->sb = (float)pgb_clampd(N[nn-1], 0.0, 1.0);
            g->stroke_cs_name[0] = '\0';
        } else if (memcmp(os, "cs", 2) == 0) {
            g->fill_is_pat = false;
            g->pat_base_cs[0] = '\0';
            if (strcmp(rc->last_name, "Pattern") == 0) {
                g->fill_is_pat = true;
                g->fill_cs_name[0] = '\0';
            } else if (strcmp(rc->last_name, "DeviceRGB") == 0) {
                g->fill_cs_name[0] = '\0';
            } else {
                snprintf(g->fill_cs_name, sizeof(g->fill_cs_name), "%s", rc->last_name);
                /* Check if named CS resolves to [/Pattern <baseCS>] for uncolored tiling patterns */
                if (rc->resources) {
                    bool cdo = false;
                    pgb_obj *csd = pgb_resolve(rc->doc, pgb_dict_get(rc->resources, "ColorSpace"), &cdo);
                    if (csd && csd->type == PGB_OBJ_DICT) {
                        bool cso = false;
                        pgb_obj *cs_val = pgb_resolve(rc->doc, pgb_dict_get(csd, rc->last_name), &cso);
                        if (cs_val && cs_val->type == PGB_OBJ_ARRAY && cs_val->u.arr.len >= 1 &&
                            cs_val->u.arr.items[0]->type == PGB_OBJ_NAME &&
                            strcmp(cs_val->u.arr.items[0]->u.name, "Pattern") == 0) {
                            g->fill_is_pat = true;
                            if (cs_val->u.arr.len >= 2 && cs_val->u.arr.items[1]->type == PGB_OBJ_NAME) {
                                snprintf(g->pat_base_cs, sizeof(g->pat_base_cs), "%s", cs_val->u.arr.items[1]->u.name);
                            }
                        }
                        if (cso) pgb_obj_free(cs_val);
                    }
                    if (cdo) pgb_obj_free(csd);
                }
            }
        } else if (memcmp(os, "CS", 2) == 0) {
            if (strcmp(rc->last_name, "DeviceRGB") == 0) g->stroke_cs_name[0] = '\0';
            else snprintf(g->stroke_cs_name, sizeof(g->stroke_cs_name), "%s", rc->last_name);
        } else if (memcmp(os, "sc", 2) == 0) {
            if (g->fill_cs_name[0] && eval_named_cs_rgb(rc, g->fill_cs_name, N, nn, &g->fr, &g->fg, &g->fb)) {
                g->fill_is_pat = false;
            } else if (nn >= 3) {
                g->fr = (float)pgb_clampd(N[nn-3], 0.0, 1.0);
                g->fg = (float)pgb_clampd(N[nn-2], 0.0, 1.0);
                g->fb = (float)pgb_clampd(N[nn-1], 0.0, 1.0);
                g->fill_is_pat = false;
            } else if (nn == 1) {
                g->fr = g->fg = g->fb = (float)pgb_clampd(N[0], 0.0, 1.0);
                g->fill_is_pat = false;
            }
        } else if (memcmp(os, "SC", 2) == 0) {
            if (g->stroke_cs_name[0] && eval_named_cs_rgb(rc, g->stroke_cs_name, N, nn, &g->sr, &g->sg, &g->sb)) {
                /* resolved via named stroke colorspace */
            } else if (nn >= 3) {
                g->sr = (float)pgb_clampd(N[nn-3], 0.0, 1.0);
                g->sg = (float)pgb_clampd(N[nn-2], 0.0, 1.0);
                g->sb = (float)pgb_clampd(N[nn-1], 0.0, 1.0);
            } else if (nn == 1) {
                g->sr = g->sg = g->sb = (float)pgb_clampd(N[0], 0.0, 1.0);
            }
        } else if (memcmp(os, "gs", 2) == 0) {
            apply_extgstate(rc, rc->last_name);
        } else if (memcmp(os, "sh", 2) == 0) {
            if (rc->oc_hidden_depth == 0) {
                materialize_lt_if_active(rc, true);
                if (!rc->grp) ensure_bg_cleared(rc);
                flush_stroke_batch(rc);
                rc->surf_is_uniform = false;
                if (rc->grp) {
                    pgb_surface obj = pgb_surface_create(rc->surf->w, rc->surf->h, 0);
                    if (obj.rgba) {
                        obj.clip = rc->surf->clip;
                        pgb_surface *saved_surf = rc->surf;
                        float saved_ca = g->ca;
                        pgb_blend_mode saved_bm = g->bm;
                        const uint8_t *saved_sm = g->smask;
                        rc->surf = &obj; g->ca = 1.0f; g->bm = PGB_BM_NORMAL; g->smask = NULL;
                        render_shading(rc, rc->last_name);
                        rc->surf = saved_surf; g->ca = saved_ca; g->bm = saved_bm; g->smask = saved_sm;
                        obj.clip = NULL;
                        group_commit_object(rc->grp, &obj, false, 0, 0, 0, g->ca, g->bm, g->smask);
                        pgb_surface_free(&obj);
                    }
                } else {
                    render_shading(rc, rc->last_name);
                }
            }
        } else if (memcmp(os, "Do", 2) == 0) {
            if (rc->oc_hidden_depth == 0 && rc->resources && rc->last_name[0]) {
                pgb_obj *xod = pgb_dict_get(rc->resources, "XObject");
                bool xd_o = false; xod = pgb_resolve(rc->doc, xod, &xd_o);
                if (xod) {
                    pgb_obj *xref = pgb_dict_get(xod, rc->last_name);
                    int xnum = (xref && xref->type == PGB_OBJ_REF) ? xref->u.ref.num : 0;
                    bool x_o = false; pgb_obj *xo = pgb_resolve(rc->doc, xref, &x_o);
                    if (xo && xo->type == PGB_OBJ_STREAM) {
                        /* ISO §8.11.3.2: check XObject /OC visibility via OCMD/OCG */
                        pgb_obj *xoc = pgb_dict_get(xo, "OC");
                        if (!xoc || !pgb_oc_dict_is_hidden(rc->doc, xoc)) {
                            pgb_obj *st = pgb_dict_get(xo, "Subtype");
                            if (st && st->type == PGB_OBJ_NAME) {
                                if (strcmp(st->u.name, "Form") == 0) {
                                    /* Fast check: if Form has /Group, skip inline analysis & go straight to render_form_xobject_ex! */
                                    bool has_group_key = (pgb_dict_get(xo, "Group") != NULL);
                                    bool did_inline = false;
                                    if (!has_group_key &&
                                        (rc->grp != NULL || (g->bm == PGB_BM_NORMAL && g->ca >= 0.999f && !g->smask))) {
                                        double bbox[4];
                                        pgb_mat fmat;
                                        parse_form_bbox_matrix(xo, bbox, &fmat);
                                        pgb_mat full_ctm = pgb_mat_mul(fmat, g->ctm);
                                        double bw = fabs(bbox[2] - bbox[0]), bh = fabs(bbox[3] - bbox[1]);
                                        double proj_w = hypot(full_ctm.a * bw, full_ctm.b * bw);
                                        double proj_h = hypot(full_ctm.c * bh, full_ctm.d * bh);
                                        double bminx = 1e30, bminy = 1e30, bmaxx = -1e30, bmaxy = -1e30;
                                        for (int ci = 0; ci < 4; ci++) {
                                            double cx = (ci & 1) ? bbox[2] : bbox[0];
                                            double cy = (ci & 2) ? bbox[3] : bbox[1];
                                            double dx, dy;
                                            pgb_mat_apply(full_ctm, cx, cy, &dx, &dy);
                                            if (dx < bminx) bminx = dx;
                                            if (dx > bmaxx) bmaxx = dx;
                                            if (dy < bminy) bminy = dy;
                                            if (dy > bmaxy) bmaxy = dy;
                                        }
                                        bool bbox_covers_dst = (bminx <= 0.5 && bminy <= 0.5 &&
                                                                bmaxx >= (double)rc->surf->w - 0.5 &&
                                                                bmaxy >= (double)rc->surf->h - 0.5);
                                        int max_dim = rc->surf->w > rc->surf->h ? rc->surf->w : rc->surf->h;
                                        if (max_dim < 64) max_dim = 64;
                                        int cw, ch;
                                        if (fabs(full_ctm.b) < 1e-6 && fabs(full_ctm.c) < 1e-6 &&
                                            fabs(proj_w - (double)rc->surf->w) < 1.5 &&
                                            fabs(proj_h - (double)rc->surf->h) < 1.5) {
                                            cw = rc->surf->w; ch = rc->surf->h;
                                        } else {
                                            cw = quantize_res_bucket(proj_w, max_dim);
                                            ch = quantize_res_bucket(proj_h, max_dim);
                                        }
                                        bool too_big = ((uint64_t)cw * (uint64_t)ch > 2000000ULL);
                                        pgb_tex_cache_entry *ce = find_tex_cache_entry(rc->doc, xnum, cw, ch);
                                        bool has_cached = (ce && ce->rgba != NULL);
                                        bool can_inline = (rc->grp != NULL ||
                                                           (!has_cached && bbox_covers_dst &&
                                                            ((rc->depth <= 2 && (!ce || ce->use_count < 1)) ||
                                                             (rc->depth <= 1 && too_big))));
                                        if (can_inline && bw > 1e-9 && bh > 1e-9 && (proj_w >= 0.05 || proj_h >= 0.05)) {
                                            if (!rc->grp && !ce && xnum > 0 && !too_big &&
                                                rc->doc->tex_cache_len < PGB_TEX_CACHE_MAX) {
                                                pgb_tex_cache_entry *ne = &rc->doc->tex_cache[rc->doc->tex_cache_len++];
                                                memset(ne, 0, sizeof(*ne));
                                                ne->obj_num = xnum; ne->w = cw; ne->h = ch;
                                                ne->is_mesh = false; ne->use_count = 1; ne->rgba = NULL;
                                            }
                                            inline_form_xobject(rc, xo, bbox, full_ctm, bbox_covers_dst);
                                            did_inline = true;
                                        }
                                    }
                                    if (!did_inline) {
                                        materialize_lt_if_active(rc, true);
                                        if (!rc->grp) ensure_bg_cleared(rc);
                                        flush_stroke_batch(rc);
                                        rc->surf_is_uniform = false;
                                        render_form_xobject_ex(rc->doc, xnum, xo, g->ctm, rc->surf, rc->grp,
                                                               g->ca, g->bm, g->smask, rc->nthreads,
                                                               rc->depth + 1, false);
                                    }
                                } else if (strcmp(st->u.name, "Image") == 0) {
                                    materialize_lt_if_active(rc, true);
                                    if (!rc->grp) ensure_bg_cleared(rc);
                                    flush_stroke_batch(rc);
                                    rc->surf_is_uniform = false;
                                    render_image_xobject(rc, xo);
                                }
                            }
                        }
                    }
                    if (x_o) pgb_obj_free(xo);
                }
                if (xd_o) pgb_obj_free(xod);
            }
        } else if (memcmp(os, "f*", 2) == 0) {
            end_path(rc, PGB_END_F_EO);
        } else if (memcmp(os, "B*", 2) == 0) {
            end_path(rc, PGB_END_B_EO);
        } else if (memcmp(os, "b*", 2) == 0) {
            end_path(rc, PGB_END_B_CLOSE_EO);
        } else if (memcmp(os, "W*", 2) == 0) {
            rc->clip_pending = true; rc->clip_eo = true;
        } else if (memcmp(os, "BT", 2) == 0) {
            rc->in_text = true;
            rc->tm = pgb_mat_ident();
            rc->tlm = pgb_mat_ident();
            pgb_path_reset(&rc->text_clip_path);
            rc->has_text_clip = false;
        } else if (memcmp(os, "ET", 2) == 0) {
            rc->in_text = false;
            commit_text_clip(rc);
        } else if (memcmp(os, "Tf", 2) == 0 && nn >= 1) {
            rc->font_size = N[nn - 1];
            snprintf(rc->font_name, sizeof(rc->font_name), "%s", rc->last_name);
        } else if (memcmp(os, "Tr", 2) == 0 && nn >= 1) {
            int rm = (int)N[nn - 1];
            if (rm >= 0 && rm <= 7) g->text_render_mode = rm;
        } else if (memcmp(os, "Tc", 2) == 0 && nn >= 1) {
            g->tc = N[nn - 1];
        } else if (memcmp(os, "Tw", 2) == 0 && nn >= 1) {
            g->tw = N[nn - 1];
        } else if (memcmp(os, "Tz", 2) == 0 && nn >= 1) {
            g->tz = N[nn - 1];
        } else if (memcmp(os, "TL", 2) == 0 && nn >= 1) {
            g->tl = N[nn - 1];
        } else if (memcmp(os, "Ts", 2) == 0 && nn >= 1) {
            g->trise = N[nn - 1];
        } else if (memcmp(os, "T*", 2) == 0) {
            pgb_mat tr = { 1, 0, 0, 1, 0.0, -g->tl };
            rc->tlm = pgb_mat_mul(tr, rc->tlm);
            rc->tm = rc->tlm;
        } else if ((memcmp(os, "Td", 2) == 0 || memcmp(os, "TD", 2) == 0) && nn >= 2) {
            if (os[1] == 'D') g->tl = -N[nn - 1];
            pgb_mat tr = { 1, 0, 0, 1, N[nn - 2], N[nn - 1] };
            rc->tlm = pgb_mat_mul(tr, rc->tlm);
            rc->tm = rc->tlm;
        } else if (memcmp(os, "Tm", 2) == 0 && nn >= 6) {
            rc->tm = (pgb_mat){ N[nn-6], N[nn-5], N[nn-4], N[nn-3], N[nn-2], N[nn-1] };
            rc->tlm = rc->tm;
        } else if ((memcmp(os, "Tj", 2) == 0 || memcmp(os, "TJ", 2) == 0) && rc->has_str) {
            if (rc->oc_hidden_depth == 0) {
                pgb_mat t2d = pgb_mat_mul(rc->tm, g->ctm);
                double fpx2 = rc->font_size * rc->font_size * (t2d.a * t2d.a + t2d.b * t2d.b);
                int trm = g->text_render_mode;
                if (trm >= 4 || fpx2 >= 0.1225) {
                    bool paints = (trm != 3 && trm != 7);
                    if (paints) {
                        materialize_lt_if_active(rc, true);
                        if (!rc->grp) ensure_bg_cleared(rc);
                        flush_stroke_batch(rc);
                        rc->surf_is_uniform = false;
                    }
                    if (trm >= 4) rc->has_text_clip = true;

                    /* Resolve font_dict from /Resources /Font via per-context O(1) cache */
                    bool is_type3 = false;
                    pgb_obj *font_obj = resolve_cached_font(rc, &is_type3);

                    double adv_x = 0.0, adv_y = 0.0;
                    bool handled = false;
                    bool text_fills = (trm == 0 || trm == 2 || trm == 4 || trm == 6);
                    pgb_font_set_tj(rc->tj, rc->n_tj);
                    if (is_type3 && trm < 4 && !rc->grp && !g->fill_is_pat) {
                        handled = pgb_render_font_text(rc->doc, rc->resources, rc->font_name,
                                                       rc->str_buf, rc->str_len,
                                                       rc->font_size, g->tc, g->tw, g->tz, g->trise,
                                                       rc->tm, g->ctm,
                                                       rc->surf, g->fr, g->fg, g->fb, g->ca, g->bm,
                                                       g->smask, trm, &adv_x, &adv_y, rc->nthreads, rc->depth);
                        if (handled) {
                            rc->tm.e += adv_x * rc->tm.a + adv_y * rc->tm.c;
                            rc->tm.f += adv_x * rc->tm.b + adv_y * rc->tm.d;
                        }
                    } else if (font_obj && g->fill_is_pat && text_fills) {
                        /* ISO 32000-1 §9.3.6: fill text glyph outlines through active Pattern color space! */
                        pgb_path pat_text;
                        pgb_path_init(&pat_text);
                        handled = pgb_render_font_text_ex(rc->doc, font_obj, rc->str_buf, rc->str_len,
                                                          rc->font_size, g->tc, g->tw, g->tz, g->trise,
                                                          rc->tm, g->ctm, rc->surf,
                                                          g->fr, g->fg, g->fb, g->ca, g->bm, g->smask,
                                                          7, &pat_text, &adv_x, &adv_y);
                        if (handled && pat_text.subs_len > 0) {
                            pgb_path_ensure_flat(&pat_text);
                            fill_path_with_pattern(rc, &pat_text, pgb_mat_ident(), false);
                            if (trm == 2 || trm == 6) {
                                /* Fill then stroke */
                                pgb_font_set_tj(rc->tj, rc->n_tj);
                                pgb_render_font_text_ex(rc->doc, font_obj, rc->str_buf, rc->str_len,
                                                        rc->font_size, g->tc, g->tw, g->tz, g->trise,
                                                        rc->tm, g->ctm, rc->surf,
                                                        g->sr, g->sg, g->sb, g->CA, g->bm, g->smask,
                                                        1, NULL, NULL, NULL);
                            }
                            if (trm >= 4) {
                                /* Append flattened glyph outlines to text_clip_path */
                                for (size_t si = 0; si < pat_text.subs_len; si++) {
                                    const pgb_subpath *sp = &pat_text.subs[si];
                                    if (sp->count == 0) continue;
                                    const pgb_pt *pts = pat_text.pts + sp->start;
                                    pgb_path_moveto(&rc->text_clip_path, pts[0].x, pts[0].y);
                                    for (uint32_t k = 1; k < sp->count; k++) {
                                        pgb_path_lineto(&rc->text_clip_path, pts[k].x, pts[k].y);
                                    }
                                    if (sp->closed) pgb_path_close(&rc->text_clip_path);
                                }
                            }
                        }
                        pgb_path_free(&pat_text);
                        if (handled && (adv_x != 0.0 || adv_y != 0.0)) {
                            rc->tm.e += adv_x * rc->tm.a + adv_y * rc->tm.c;
                            rc->tm.f += adv_x * rc->tm.b + adv_y * rc->tm.d;
                        }
                    } else if (font_obj) {
                        if (rc->grp && paints) {
                            pgb_surface obj = pgb_surface_create(rc->surf->w, rc->surf->h, 0);
                            if (obj.rgba) {
                                obj.clip = rc->surf->clip;
                                handled = pgb_render_font_text_ex(rc->doc, font_obj, rc->str_buf, rc->str_len,
                                                                  rc->font_size, g->tc, g->tw, g->tz, g->trise,
                                                                  rc->tm, g->ctm, &obj,
                                                                  g->fr, g->fg, g->fb, 1.0f, PGB_BM_NORMAL, NULL,
                                                                  trm, (trm >= 4 ? &rc->text_clip_path : NULL),
                                                                  &adv_x, &adv_y);
                                obj.clip = NULL;
                                if (handled) {
                                    group_commit_object(rc->grp, &obj, true, g->fr, g->fg, g->fb,
                                                        g->ca, g->bm, g->smask);
                                }
                                pgb_surface_free(&obj);
                            }
                        } else {
                            handled = pgb_render_font_text_ex(rc->doc, font_obj, rc->str_buf, rc->str_len,
                                                              rc->font_size, g->tc, g->tw, g->tz, g->trise,
                                                              rc->tm, g->ctm, rc->surf,
                                                              g->fr, g->fg, g->fb, g->ca, g->bm, g->smask,
                                                              trm, (trm >= 4 ? &rc->text_clip_path : NULL),
                                                              &adv_x, &adv_y);
                        }
                        if (handled && (adv_x != 0.0 || adv_y != 0.0)) {
                            rc->tm.e += adv_x * rc->tm.a + adv_y * rc->tm.c;
                            rc->tm.f += adv_x * rc->tm.b + adv_y * rc->tm.d;
                        }
                    }
                    pgb_font_set_tj(NULL, 0);
                    if (!handled && paints) {
                        if (rc->grp) {
                            pgb_surface obj = pgb_surface_create(rc->surf->w, rc->surf->h, 0);
                            if (obj.rgba) {
                                obj.clip = rc->surf->clip;
                                pgb_raster_text(&obj, rc->str_buf, rc->str_len, t2d, rc->font_size,
                                                g->fr, g->fg, g->fb, 1.0f, PGB_BM_NORMAL, NULL);
                                obj.clip = NULL;
                                group_commit_object(rc->grp, &obj, true, g->fr, g->fg, g->fb,
                                                    g->ca, g->bm, g->smask);
                                pgb_surface_free(&obj);
                            }
                        } else {
                            pgb_raster_text(rc->surf, rc->str_buf, rc->str_len, t2d, rc->font_size,
                                            g->fr, g->fg, g->fb, g->ca, g->bm, g->smask);
                        }
                    }
                }
            }
            rc->has_str = false;
            rc->str_len = 0;
            rc->n_tj = 0;
        }
    } else if (olen == 3) {
        if (memcmp(os, "scn", 3) == 0) {
            if (g->fill_is_pat && rc->last_name[0]) {
                snprintf(g->fill_pat_name, sizeof(g->fill_pat_name), "%s", rc->last_name);
                /* Uncolored tiling pattern (PaintType 2) passes base color operands before /PatName! */
                if (nn > 0) {
                    if (g->pat_base_cs[0] && eval_named_cs_rgb(rc, g->pat_base_cs, N, nn, &g->fr, &g->fg, &g->fb)) {
                        /* resolved via underlying base CS */
                    } else if (nn >= 4) {
                        double c = N[nn-4], m = N[nn-3], y = N[nn-2], k = N[nn-1];
                        g->fr = (float)pgb_clampd((1.0 - c) * (1.0 - k), 0.0, 1.0);
                        g->fg = (float)pgb_clampd((1.0 - m) * (1.0 - k), 0.0, 1.0);
                        g->fb = (float)pgb_clampd((1.0 - y) * (1.0 - k), 0.0, 1.0);
                    } else if (nn >= 3) {
                        g->fr = (float)pgb_clampd(N[nn-3], 0.0, 1.0);
                        g->fg = (float)pgb_clampd(N[nn-2], 0.0, 1.0);
                        g->fb = (float)pgb_clampd(N[nn-1], 0.0, 1.0);
                    } else if (nn == 1) {
                        g->fr = g->fg = g->fb = (float)pgb_clampd(N[0], 0.0, 1.0);
                    }
                }
            } else if (g->fill_cs_name[0] && eval_named_cs_rgb(rc, g->fill_cs_name, N, nn, &g->fr, &g->fg, &g->fb)) {
                g->fill_is_pat = false;
            } else if (nn >= 3) {
                g->fr = (float)pgb_clampd(N[nn-3], 0.0, 1.0);
                g->fg = (float)pgb_clampd(N[nn-2], 0.0, 1.0);
                g->fb = (float)pgb_clampd(N[nn-1], 0.0, 1.0);
                g->fill_is_pat = false;
            } else if (nn == 1) {
                g->fr = g->fg = g->fb = (float)pgb_clampd(N[0], 0.0, 1.0);
                g->fill_is_pat = false;
            }
        } else if (memcmp(os, "SCN", 3) == 0) {
            if (g->stroke_cs_name[0] && eval_named_cs_rgb(rc, g->stroke_cs_name, N, nn, &g->sr, &g->sg, &g->sb)) {
                /* resolved via named stroke colorspace */
            } else if (nn >= 3) {
                g->sr = (float)pgb_clampd(N[nn-3], 0.0, 1.0);
                g->sg = (float)pgb_clampd(N[nn-2], 0.0, 1.0);
                g->sb = (float)pgb_clampd(N[nn-1], 0.0, 1.0);
            } else if (nn == 1) {
                g->sr = g->sg = g->sb = (float)pgb_clampd(N[0], 0.0, 1.0);
            }
        } else if (memcmp(os, "BMC", 3) == 0) {
            if (rc->oc_sp < 64) rc->oc_stack[rc->oc_sp++] = 0;
        } else if (memcmp(os, "BDC", 3) == 0) {
            uint8_t hidden = 0;
            if (strcmp(rc->prev_name, "OC") == 0 && rc->resources && rc->last_name[0]) {
                pgb_obj *props = pgb_dict_get(rc->resources, "Properties");
                bool po = false; props = pgb_resolve(rc->doc, props, &po);
                if (props && props->type == PGB_OBJ_DICT) {
                    pgb_obj *ocg = pgb_dict_get(props, rc->last_name);
                    if (ocg && pgb_oc_dict_is_hidden(rc->doc, ocg)) hidden = 1;
                }
                if (po) pgb_obj_free(props);
            }
            if (rc->oc_sp < 64) rc->oc_stack[rc->oc_sp++] = hidden;
            if (hidden) rc->oc_hidden_depth++;
        } else if (memcmp(os, "EMC", 3) == 0) {
            if (rc->oc_sp > 0) {
                uint8_t hidden = rc->oc_stack[--rc->oc_sp];
                if (hidden && rc->oc_hidden_depth > 0) rc->oc_hidden_depth--;
            }
        }
    }

    rc->n_nums = 0;
    rc->has_str = false;
    rc->str_len = 0;
    rc->prev_name[0] = '\0';
}

/* TJ numbers that come before any shown byte (or with no string at all) just move the text matrix. */
static void tj_apply_leading(render_ctx *rc, double value) {
    const gs_state *g = &rc->stk[rc->sp];
    double tx = -0.001 * value * rc->font_size * g->tz * 0.01;
    rc->tm.e += tx * rc->tm.a;
    rc->tm.f += tx * rc->tm.b;
}

static void tj_push(render_ctx *rc, double value) {
    if (rc->str_len == 0) { tj_apply_leading(rc, value); return; }
    if (rc->n_tj >= (int)(sizeof(rc->tj) / sizeof(rc->tj[0]))) {
        dispatch_op(rc, (const uint8_t *)"TJ", 2); /* flush what is already queued */
        tj_apply_leading(rc, value);
        return;
    }
    rc->tj[rc->n_tj].offset = (uint32_t)rc->str_len;
    rc->tj[rc->n_tj].value = value;
    rc->n_tj++;
}

/* Start a string operand: a plain one replaces the previous, inside an array it is appended. */
static inline void begin_string(render_ctx *rc) {
    if (!rc->in_array) {
        rc->str_len = 0;
        rc->n_tj = 0;
    } else if (rc->in_text && rc->has_str && rc->str_len > sizeof(rc->str_buf) / 2u) {
        dispatch_op(rc, (const uint8_t *)"TJ", 2);
    }
}

static inline int hex_nibble(uint8_t c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

/* Exact Sutherland-Hodgman half-plane clip of a small polygon against x <= v / x >= v / y <= v / y >= v. */
static int sh_clip_poly_axis(const float *ix, const float *iy, int n,
                             float *ox, float *oy, int max_out,
                             bool is_y, bool keep_ge, float bound) {
    if (n < 3) return 0;
    int m = 0;
    float px = ix[n - 1], py = iy[n - 1];
    float pv = is_y ? py : px;
    bool p_in = keep_ge ? (pv >= bound) : (pv <= bound);
    for (int i = 0; i < n; i++) {
        float cx = ix[i], cy = iy[i];
        float cv = is_y ? cy : cx;
        bool c_in = keep_ge ? (cv >= bound) : (cv <= bound);
        if (p_in != c_in) {
            float dv = cv - pv;
            float t = (fabsf(dv) > 1e-12f) ? ((bound - pv) / dv) : 0.0f;
            if (m < max_out) {
                ox[m] = px + t * (cx - px);
                oy[m] = py + t * (cy - py);
                m++;
            }
        }
        if (c_in) {
            if (m < max_out) { ox[m] = cx; oy[m] = cy; m++; }
        }
        px = cx; py = cy; pv = cv; p_in = c_in;
    }
    return m;
}

static inline float poly_area_f(const float *x, const float *y, int n) {
    if (n < 3) return 0.0f;
    float a2 = 0.0f;
    for (int i = 0; i < n; i++) {
        int j = (i + 1 == n) ? 0 : (i + 1);
        a2 += x[i] * y[j] - x[j] * y[i];
    }
    return 0.5f * fabsf(a2);
}

/* Split a sub-pixel polygon (bbox <= 1x1 px) into exact pixel coverages (1, 2, or 4 pixels).
 * Zero-floorf integer binning + exact 4-mul box split for rectangles / tiny sub-pixel polygons! */
static inline int subpx_poly_to_pixels(const float *tx, const float *ty, int n,
                                       float minx, float miny, float maxx, float maxy,
                                       int W, int H,
                                       int out_ix[4], int out_iy[4], float out_cov[4]) {
    int ix0 = (int)minx; if (minx < (float)ix0) ix0--;
    float mx1 = maxx - 1e-6f;
    int ix1 = (int)mx1; if (mx1 < (float)ix1) ix1--;
    int iy0 = (int)miny; if (miny < (float)iy0) iy0--;
    float my1 = maxy - 1e-6f;
    int iy1 = (int)my1; if (my1 < (float)iy1) iy1--;
    if (ix1 < ix0) ix1 = ix0;
    if (iy1 < iy0) iy1 = iy0;
    if (PGB_LIKELY(ix0 == ix1 && iy0 == iy1)) {
        if ((unsigned)ix0 >= (unsigned)W || (unsigned)iy0 >= (unsigned)H) return 0;
        float area = poly_area_f(tx, ty, n);
        if (area <= 1e-7f) return 0;
        out_ix[0] = ix0; out_iy[0] = iy0;
        out_cov[0] = area > 1.0f ? 1.0f : area;
        return 1;
    }
    if (ix1 - ix0 > 1 || iy1 - iy0 > 1) return -1; /* spans > 2x2 -> fallback to general rasterizer */

    float area = poly_area_f(tx, ty, n);
    if (area <= 1e-7f) return 0;
    float bw = maxx - minx, bh = maxy - miny;
    float box_a = bw * bh;

    /* Fast exact 4-multiply box split for axis-aligned rects & tiny sub-pixel polygons (< 0.45 px) */
    if ((n == 4 && fabsf(area - box_a) <= 1e-3f * box_a + 1e-5f) ||
        (box_a > 1e-9f && bw <= 0.45f && bh <= 0.45f)) {
        float scale = (box_a > 1e-9f) ? (area / box_a) : 1.0f;
        float wx[2], hy[2];
        if (ix0 == ix1) { wx[0] = bw; wx[1] = 0.0f; }
        else            { float xc = (float)ix1; wx[0] = xc - minx; wx[1] = maxx - xc; }
        if (iy0 == iy1) { hy[0] = bh; hy[1] = 0.0f; }
        else            { float yc = (float)iy1; hy[0] = yc - miny; hy[1] = maxy - yc; }
        int cnt = 0;
        for (int dx = 0; dx <= (ix1 - ix0); dx++) {
            int px = ix0 + dx;
            if ((unsigned)px >= (unsigned)W || wx[dx] <= 1e-7f) continue;
            for (int dy = 0; dy <= (iy1 - iy0); dy++) {
                int py = iy0 + dy;
                if ((unsigned)py >= (unsigned)H || hy[dy] <= 1e-7f) continue;
                float cov = wx[dx] * hy[dy] * scale;
                if (cov > 1e-4f) {
                    out_ix[cnt] = px; out_iy[cnt] = py;
                    out_cov[cnt] = cov > 1.0f ? 1.0f : cov;
                    cnt++;
                }
            }
        }
        return cnt;
    }

    int cnt = 0;
    float xsplit = (float)ix1;
    float ysplit = (float)iy1;
    for (int px = ix0; px <= ix1; px++) {
        if ((unsigned)px >= (unsigned)W) continue;
        float bx[24], by[24];
        int bn;
        if (ix0 == ix1) {
            memcpy(bx, tx, (size_t)n * sizeof(float));
            memcpy(by, ty, (size_t)n * sizeof(float));
            bn = n;
        } else {
            bn = sh_clip_poly_axis(tx, ty, n, bx, by, 24, false, px == ix1, xsplit);
        }
        if (bn < 3) continue;
        for (int py = iy0; py <= iy1; py++) {
            if ((unsigned)py >= (unsigned)H) continue;
            if (iy0 == iy1) {
                float a = poly_area_f(bx, by, bn);
                if (a > 1e-7f) {
                    out_ix[cnt] = px; out_iy[cnt] = py;
                    out_cov[cnt] = a > 1.0f ? 1.0f : a;
                    cnt++;
                }
            } else {
                float cx[28], cy[28];
                int cn = sh_clip_poly_axis(bx, by, bn, cx, cy, 28, true, py == iy1, ysplit);
                float a = poly_area_f(cx, cy, cn);
                if (a > 1e-7f) {
                    out_ix[cnt] = px; out_iy[cnt] = py;
                    out_cov[cnt] = a > 1.0f ? 1.0f : a;
                    cnt++;
                }
            }
        }
    }
    return cnt;
}

/* Inline fast sub-pixel Shoelace fill for tiny 3..16-vertex single-subpath polygons (exact pixel clip!) */
static inline bool try_fast_subpixel_fill(render_ctx *rc, const gs_state *g) {
    if (rc->grp || rc->path.has_deferred_cubics || rc->path.subs_len != 1) return false;
    uint32_t n = rc->path.subs[0].count;
    if (n < 3 || n > 16 || g->bm != PGB_BM_NORMAL || rc->surf->clip || g->smask) return false;
    const pgb_pt *pts = rc->path.pts + rc->path.subs[0].start;
    float ma = (float)g->ctm.a, mb = (float)g->ctm.b, mc = (float)g->ctm.c, md = (float)g->ctm.d;
    float me = (float)g->ctm.e, mf = (float)g->ctm.f;
    float tx[16], ty[16];
    float minx = 1e30f, miny = 1e30f, maxx = -1e30f, maxy = -1e30f;
    for (uint32_t i = 0; i < n; i++) {
        float px = pts[i].x, py = pts[i].y;
        float dx = ma * px + mc * py + me;
        float dy = mb * px + md * py + mf;
        tx[i] = dx; ty[i] = dy;
        if (dx < minx) minx = dx;
        if (dx > maxx) maxx = dx;
        if (dy < miny) miny = dy;
        if (dy > maxy) maxy = dy;
    }
    int W = rc->surf->w, H = rc->surf->h;
    if (maxx <= 0.0f || minx >= (float)W || maxy <= 0.0f || miny >= (float)H) return true;
    if ((maxx - minx) > 1.0f || (maxy - miny) > 1.0f) return false;
    int pix_x[4], pix_y[4];
    float pix_cov[4];
    int np = subpx_poly_to_pixels(tx, ty, (int)n, minx, miny, maxx, maxy, W, H, pix_x, pix_y, pix_cov);
    if (np < 0) return false;
    if (np > 0) {
        ensure_bg_cleared(rc);
        for (int k = 0; k < np; k++) {
            uint32_t sa = (uint32_t)(pix_cov[k] * g->ca * 255.0f + 0.5f);
            if (sa > 0) {
                uint32_t inv = 255u - sa;
                uint32_t sr = (uint32_t)(g->fr * (float)sa + 0.5f);
                uint32_t sg = (uint32_t)(g->fg * (float)sa + 0.5f);
                uint32_t sb = (uint32_t)(g->fb * (float)sa + 0.5f);
                uint8_t *dp = rc->surf->rgba + ((size_t)pix_y[k] * (size_t)W + (size_t)pix_x[k]) * 4u;
                uint32_t t0 = dp[0] * inv + 128u; dp[0] = (uint8_t)(sr + ((t0 + (t0 >> 8)) >> 8));
                uint32_t t1 = dp[1] * inv + 128u; dp[1] = (uint8_t)(sg + ((t1 + (t1 >> 8)) >> 8));
                uint32_t t2 = dp[2] * inv + 128u; dp[2] = (uint8_t)(sb + ((t2 + (t2 >> 8)) >> 8));
                uint32_t t3 = dp[3] * inv + 128u; dp[3] = (uint8_t)(sa + ((t3 + (t3 >> 8)) >> 8));
            }
        }
    }
    return true;
}

/* Streaming zero-alloc content stream parser: splices tail in-place on stack (zero 8 MB memcpy!) */
static void exec_content_bytes(render_ctx *rc, const uint8_t *chunk, size_t chunk_len, bool is_final) {
    /* If there is a small leftover tail from the previous chunk, splice ONLY up to the first
     * safe whitespace/newline boundary in `chunk` on the stack, execute it, and stream the rest ZERO-COPY! */
    if (rc->tail_len > 0) {
        size_t take = 0;
        while (take < chunk_len && take < 4096 && chunk[take] != '\n' && chunk[take] != '\r' && chunk[take] != ' ') {
            take++;
        }
        if (take < chunk_len && (chunk[take] == '\n' || chunk[take] == '\r' || chunk[take] == ' ')) take++;
        if (rc->tail_len + take <= sizeof(rc->tail)) {
            uint8_t splice_buf[8192];
            size_t slen = rc->tail_len + take;
            memcpy(splice_buf, rc->tail, rc->tail_len);
            if (take > 0) memcpy(splice_buf + rc->tail_len, chunk, take);
            rc->tail_len = 0;
            chunk += take;
            chunk_len -= take;
            if (chunk_len == 0) {
                exec_content_bytes(rc, splice_buf, slen, is_final);
                return;
            }
            exec_content_bytes(rc, splice_buf, slen, true);
        }
    }
    const uint8_t *buf = chunk;
    size_t len = chunk_len;
    uint8_t *merged = NULL;

    /* When not final, hold back a safe tail to the last newline (or whole small chunk) so a
     * token, string, comment, or #xx name escape is never split across chunk or /Contents boundaries! */
    size_t parse_end = len;
    if (!is_final && len > 0) {
        if (len <= 512 && len < sizeof(rc->tail)) {
            memcpy(rc->tail, buf, len);
            rc->tail_len = len;
            return;
        }
        size_t lim = (len > 512) ? (len - 512) : 0;
        size_t cut = len - 1;
        while (cut > lim && buf[cut] != '\n' && buf[cut] != '\r') cut--;
        if (buf[cut] != '\n' && buf[cut] != '\r') {
            cut = len - 1;
            while (cut > lim && buf[cut] != ' ') cut--;
        }
        if (buf[cut] == '\n' || buf[cut] == '\r' || buf[cut] == ' ') {
            parse_end = cut + 1;
            size_t rem = len - parse_end;
            if (rem < sizeof(rc->tail)) {
                memcpy(rc->tail, buf + parse_end, rem);
                rc->tail_len = rem;
            }
        }
    }

    const uint8_t *p = buf;
    const uint8_t *end = buf + parse_end;

    while (p < end) {
        uint8_t c = *p;
        if (c <= ' ') { p++; continue; }
        if (c == '%') {
            p++;
            while (p < end && *p != '\n' && *p != '\r') p++;
            continue;
        }

        /* Number (tight consecutive-number fast loop for 35M+ numbers in huge vector streams!) */
        if ((c >= '0' && c <= '9') || c == '-' || c == '+' || c == '.') {
            const uint8_t *num_start = p;
            for (;;) {
                double v = 0.0;
                const uint8_t *np = pgb_fast_parse_double(p, end, &v);
                if (PGB_UNLIKELY(np == p)) break;
                if (PGB_UNLIKELY(rc->in_array)) {
                    if (rc->n_arr_nums < 64) rc->arr_nums[rc->n_arr_nums++] = v;
                    if (rc->in_text) tj_push(rc, v);
                } else {
                    if (rc->n_nums < 64) rc->nums[rc->n_nums++] = v;
                }
                p = np;
                while (p < end && *p <= ' ') p++;
                if (p >= end) break;
                uint8_t nc = *p;
                if (!((nc >= '0' && nc <= '9') || nc == '-' || nc == '+' || nc == '.')) break;
            }
            if (PGB_UNLIKELY(p == num_start)) p++;
            continue;
        }

        if (c == '[') {
            rc->in_array = true;
            rc->n_arr_nums = 0;
            rc->n_tj = 0;
            rc->str_len = 0;
            rc->has_str = false;
            p++;
            continue;
        }
        if (c == ']') {
            rc->in_array = false;
            p++;
            continue;
        }
        if (c == '/') {
            memcpy(rc->prev_name, rc->last_name, sizeof(rc->prev_name));
            p++;
            size_t k = 0;
            while (p < end && *p > ' ' && *p != '/' && *p != '[' && *p != ']' && *p != '(' && *p != ')' && *p != '<' && *p != '>' && *p != '%') {
                uint8_t ch = *p++;
                if (ch == '#' && p + 2 <= end) {
                    int h1 = hex_nibble(p[0]), h2 = hex_nibble(p[1]);
                    if (h1 >= 0 && h2 >= 0) {
                        ch = (uint8_t)((h1 << 4) | h2);
                        p += 2;
                    }
                }
                if (k + 1 < sizeof(rc->last_name)) rc->last_name[k++] = (char)ch;
            }
            rc->last_name[k] = '\0';
            continue;
        }
        if (c == '(') {
            p++;
            int parens = 1;
            gs_state *g_cur = &rc->stk[rc->sp];
            bool skip_tiny = false;
            if (rc->in_text && g_cur->text_render_mode < 4) {
                double a = rc->tm.a * g_cur->ctm.a + rc->tm.b * g_cur->ctm.c;
                double b = rc->tm.a * g_cur->ctm.b + rc->tm.b * g_cur->ctm.d;
                if (rc->font_size * rc->font_size * (a * a + b * b) < 0.1225) skip_tiny = true;
            }
            if (skip_tiny) {
                while (p < end && parens > 0) {
                    uint8_t ch = *p++;
                    if (ch == '\\' && p < end) p++;
                    else if (ch == '(') parens++;
                    else if (ch == ')') parens--;
                }
                continue;
            }
            begin_string(rc);
            while (p < end && parens > 0) {
                uint8_t ch = *p++;
                if (ch == '\\' && p < end) {
                    uint8_t e = *p++;
                    if (e == '\r') { if (p < end && *p == '\n') p++; continue; }
                    if (e == '\n') continue;
                    switch (e) {
                    case 'n': ch = '\n'; break; case 'r': ch = '\r'; break;
                    case 't': ch = '\t'; break; case 'b': ch = '\b'; break;
                    case 'f': ch = '\f'; break;
                    default:
                        ch = e;
                        if (e >= '0' && e <= '7') { /* \ddd: one to three octal digits */
                            int v = e - '0';
                            for (int k = 0; k < 2 && p < end && *p >= '0' && *p <= '7'; k++) v = v * 8 + (*p++ - '0');
                            ch = (uint8_t)v;
                        }
                        break;
                    }
                } else if (ch == '(') {
                    parens++;
                } else if (ch == ')') {
                    parens--;
                    if (parens == 0) break;
                }
                if (rc->str_len + 1 < sizeof(rc->str_buf)) rc->str_buf[rc->str_len++] = ch;
            }
            rc->has_str = true;
            continue;
        }
        if (c == '<') {
            if (p + 1 < end && p[1] == '<') {
                /* Inline dictionary in content stream (e.g. BMC/BDC properties) -> skip */
                int d = 1; p += 2;
                while (p + 1 < end && d > 0) {
                    if (p[0] == '<' && p[1] == '<') { d++; p += 2; }
                    else if (p[0] == '>' && p[1] == '>') { d--; p += 2; }
                    else p++;
                }
                continue;
            }
            p++;
            gs_state *g_cur = &rc->stk[rc->sp];
            if (rc->in_text && g_cur->text_render_mode < 4) {
                double a = rc->tm.a * g_cur->ctm.a + rc->tm.b * g_cur->ctm.c;
                double b = rc->tm.a * g_cur->ctm.b + rc->tm.b * g_cur->ctm.d;
                if (rc->font_size * rc->font_size * (a * a + b * b) < 0.1225) {
                    const uint8_t *gt = (const uint8_t *)memchr(p, '>', (size_t)(end - p));
                    p = gt ? (gt + 1) : end;
                    continue;
                }
            }
            begin_string(rc);
            int hi = -1;
            while (p < end && *p != '>') {
                int hv = hex_nibble(*p++);
                if (hv < 0) continue;
                if (hi < 0) hi = hv;
                else {
                    if (rc->str_len + 1 < sizeof(rc->str_buf)) rc->str_buf[rc->str_len++] = (uint8_t)((hi << 4) | hv);
                    hi = -1;
                }
            }
            if (hi >= 0 && rc->str_len + 1 < sizeof(rc->str_buf)) rc->str_buf[rc->str_len++] = (uint8_t)(hi << 4);
            if (p < end && *p == '>') p++;
            rc->has_str = true;
            continue;
        }

        /* Operator token (inlined hot path operators m/l/h/re/rg for 400 MB content streams!) */
        const uint8_t *os = p;
        while (p < end && *p > ' ' && *p != '/' && *p != '[' && *p != ']' && *p != '(' && *p != ')' && *p != '<' && *p != '>' && *p != '%') {
            p++;
        }
        size_t olen = (size_t)(p - os);
        if (olen == 1) {
            uint8_t oc = os[0];
            if (oc == 'l' && rc->n_nums >= 2) {
                pgb_path_lineto(&rc->path, rc->nums[rc->n_nums - 2], rc->nums[rc->n_nums - 1]);
                rc->n_nums = 0;
                continue;
            }
            if (oc == 'm' && rc->n_nums >= 2) {
                pgb_path_moveto(&rc->path, rc->nums[rc->n_nums - 2], rc->nums[rc->n_nums - 1]);
                rc->n_nums = 0;
                continue;
            }
            if (oc == 'c' && rc->n_nums >= 6) {
                int nn = rc->n_nums;
                pgb_path_curveto(&rc->path, rc->nums[nn - 6], rc->nums[nn - 5],
                                 rc->nums[nn - 4], rc->nums[nn - 3],
                                 rc->nums[nn - 2], rc->nums[nn - 1]);
                rc->n_nums = 0;
                continue;
            }
            if (oc == 'h') {
                pgb_path_close(&rc->path);
                rc->n_nums = 0;
                continue;
            }
            if (oc == 'S' && !rc->grp && !rc->clip_pending && !pgb_clip_lt_is_active(rc->lt) && rc->oc_hidden_depth == 0) {
                gs_state *g = &rc->stk[rc->sp];
                if (rc->path.subs_len == 1 && !rc->path.has_deferred_cubics) {
                    const pgb_subpath *sp0 = &rc->path.subs[0];
                    const pgb_pt *p0 = rc->path.pts + sp0->start;
                    if (sp0->count == 1 || (sp0->count == 2 && p0[0].x == p0[1].x && p0[0].y == p0[1].y)) {
                        if (try_stroke_zero_len_dots(rc, g)) {
                            pgb_path_reset(&rc->path);
                            rc->n_nums = 0;
                            continue;
                        }
                    }
                }
                if (PGB_LIKELY(g->bm == PGB_BM_NORMAL && !rc->surf->clip && !g->smask && g->dash_len == 0 &&
                               !rc->path.defer_flatten && rc->path.subs_len > 0 && rc->path.subs_len < 4096)) {
                    double wpx = g->lw * g->ctm_scale;
                    if (wpx <= 0.0) wpx = 0.05;
                    bool joins_matter = ((wpx > 1.5 || (g->line_join == 0 && wpx > 1.0)) && path_has_stroke_joins(&rc->path));
                    if (!joins_matter && (g->line_cap != 1 || wpx <= 1.5)) {
                        uint8_t cr = pgb_f2u8(g->sr), cg = pgb_f2u8(g->sg), cb = pgb_f2u8(g->sb), ca = pgb_f2u8(g->CA);
                        if (ca > 0) {
                            if (PGB_UNLIKELY(rc->dot_active)) flush_dot_batch(rc);
                            if (rc->stroke_len > 0 && rc->stroke_batch[0].is_micro_dash) flush_stroke_batch(rc);
                            uint8_t cap_code = (wpx <= 1.5 && g->line_cap == 1) ? 0 : (uint8_t)g->line_cap;
                            float ma = (float)g->ctm.a, mb = (float)g->ctm.b, mc = (float)g->ctm.c, md = (float)g->ctm.d;
                            float me = (float)g->ctm.e, mf = (float)g->ctm.f;
                            for (size_t si = 0; si < rc->path.subs_len; si++) {
                                const pgb_subpath *sp = &rc->path.subs[si];
                                if (sp->count < 2) continue;
                                const pgb_pt *pts = rc->path.pts + sp->start;
                                size_t nseg = sp->closed ? sp->count : (sp->count - 1);
                                for (size_t k = 0; k < nseg; k++) {
                                    size_t j = (k + 1 == sp->count) ? 0 : (k + 1);
                                    float x0 = ma * pts[k].x + mc * pts[k].y + me;
                                    float y0 = mb * pts[k].x + md * pts[k].y + mf;
                                    float x1 = ma * pts[j].x + mc * pts[j].y + me;
                                    float y1 = mb * pts[j].x + md * pts[j].y + mf;
                                    push_stroke_seg(rc, x0, y0, x1, y1, wpx, cap_code,
                                                    g->sr, g->sg, g->sb, g->CA, cr, cg, cb, ca, 0);
                                }
                            }
                            if (rc->stroke_len >= 65536) flush_stroke_batch(rc);
                        }
                        rc->surf_is_uniform = false;
                        pgb_path_reset(&rc->path);
                        rc->n_nums = 0;
                        continue;
                    }
                }
            }
            if (oc == 'f' && !rc->grp && rc->stroke_len == 0 && !rc->dot_active && !rc->clip_pending && !pgb_clip_lt_is_active(rc->lt) && rc->oc_hidden_depth == 0) {
                gs_state *g = &rc->stk[rc->sp];
                if (!g->fill_is_pat) {
                    if (!try_fast_subpixel_fill(rc, g)) {
                        pgb_path_ensure_flat(&rc->path);
                        if (rc->bg_pending) {
                            if (g->bm == PGB_BM_NORMAL && g->ca >= 0.999f && !rc->surf->clip && !g->smask &&
                                path_covers_full_surface_opaque_rect(&rc->path, g->ctm, rc->surf->w, rc->surf->h)) {
                                rc->bg_pending = false;
                            } else {
                                ensure_bg_cleared(rc);
                            }
                        }
                        pgb_raster_fill(rc->surf, &rc->path, g->ctm, false,
                                        g->fr, g->fg, g->fb, g->ca, g->bm, g->smask, rc->nthreads);
                    }
                    rc->surf_is_uniform = false;
                    pgb_path_reset(&rc->path);
                    rc->n_nums = 0;
                    continue;
                }
            }
            dispatch_op(rc, os, 1);
        } else if (olen == 2) {
            uint32_t op2 = ((uint32_t)os[0] << 8) | (uint32_t)os[1];
            int nn = rc->n_nums;
            switch (op2) {
            case (('r' << 8) | 'e'):
                if (nn >= 4) pgb_path_rect(&rc->path, rc->nums[nn - 4], rc->nums[nn - 3], rc->nums[nn - 2], rc->nums[nn - 1]);
                rc->n_nums = 0;
                continue;
            case (('r' << 8) | 'g'):
                if (nn >= 3) {
                    gs_state *g = &rc->stk[rc->sp];
                    g->fr = (float)pgb_clampd(rc->nums[nn - 3], 0.0, 1.0);
                    g->fg = (float)pgb_clampd(rc->nums[nn - 2], 0.0, 1.0);
                    g->fb = (float)pgb_clampd(rc->nums[nn - 1], 0.0, 1.0);
                    g->fill_is_pat = false;
                    g->fill_cs_name[0] = '\0';
                }
                rc->n_nums = 0;
                continue;
            case (('R' << 8) | 'G'):
                if (nn >= 3) {
                    gs_state *g = &rc->stk[rc->sp];
                    g->sr = (float)pgb_clampd(rc->nums[nn - 3], 0.0, 1.0);
                    g->sg = (float)pgb_clampd(rc->nums[nn - 2], 0.0, 1.0);
                    g->sb = (float)pgb_clampd(rc->nums[nn - 1], 0.0, 1.0);
                    g->stroke_cs_name[0] = '\0';
                }
                rc->n_nums = 0;
                continue;
            case (('B' << 8) | 'T'):
                rc->in_text = true;
                rc->tm = pgb_mat_ident();
                rc->tlm = pgb_mat_ident();
                pgb_path_reset(&rc->text_clip_path);
                rc->has_text_clip = false;
                rc->n_nums = 0;
                continue;
            case (('E' << 8) | 'T'):
                rc->in_text = false;
                commit_text_clip(rc);
                rc->n_nums = 0;
                continue;
            case (('T' << 8) | 'f'):
                if (nn >= 1) rc->font_size = rc->nums[nn - 1];
                snprintf(rc->font_name, sizeof(rc->font_name), "%s", rc->last_name);
                rc->n_nums = 0;
                continue;
            case (('B' << 8) | 'I'): {
                /* Inline image: BI <key/val pairs> ID <1 ws byte> <data> EI */
                int iw = 0, ih = 0, bpc = 8, ncomp = 3;
                bool im_mask = false;
                char flt_name[32] = {0};
                double dec_b[8] = {0, 1, 0, 1, 0, 1, 0, 1};
                while (p < end) {
                    while (p < end && *p <= ' ') p++;
                    if (p + 2 <= end && p[0] == 'I' && p[1] == 'D' &&
                        (p + 2 == end || p[2] <= ' ')) {
                        p += 2;
                        if (p < end && *p == '\r') { p++; if (p < end && *p == '\n') p++; }
                        else if (p < end && *p <= ' ') p++;
                        break;
                    }
                    if (*p != '/') { p++; continue; }
                    p++;
                    char key[32]; size_t kl = 0;
                    while (p < end && *p > ' ' && *p != '/' && *p != '[' && *p != ']' && *p != '<' && *p != '>') {
                        if (kl + 1 < sizeof(key)) key[kl++] = (char)*p;
                        p++;
                    }
                    key[kl] = '\0';
                    size_t vpos = (size_t)(p - buf);
                    pgb_obj *vo = pgb_parse_obj_at(buf, parse_end, &vpos);
                    p = buf + vpos;
                    if (!vo) continue;
                    int64_t iv = 0;
                    if (strcmp(key, "W") == 0 || strcmp(key, "Width") == 0) { if (pgb_obj_as_int(vo, &iv)) iw = (int)iv; }
                    else if (strcmp(key, "H") == 0 || strcmp(key, "Height") == 0) { if (pgb_obj_as_int(vo, &iv)) ih = (int)iv; }
                    else if (strcmp(key, "BPC") == 0 || strcmp(key, "BitsPerComponent") == 0) { if (pgb_obj_as_int(vo, &iv)) bpc = (int)iv; }
                    else if (strcmp(key, "IM") == 0 || strcmp(key, "ImageMask") == 0) { if (vo->type == PGB_OBJ_BOOL) im_mask = vo->u.b; }
                    else if (strcmp(key, "CS") == 0 || strcmp(key, "ColorSpace") == 0) {
                        if (vo->type == PGB_OBJ_NAME) {
                            if (strcmp(vo->u.name, "G") == 0 || strcmp(vo->u.name, "DeviceGray") == 0) ncomp = 1;
                            else if (strcmp(vo->u.name, "RGB") == 0 || strcmp(vo->u.name, "DeviceRGB") == 0) ncomp = 3;
                            else if (strcmp(vo->u.name, "CMYK") == 0 || strcmp(vo->u.name, "DeviceCMYK") == 0) ncomp = 4;
                        }
                    } else if (strcmp(key, "F") == 0 || strcmp(key, "Filter") == 0) {
                        if (vo->type == PGB_OBJ_NAME) snprintf(flt_name, sizeof(flt_name), "%s", vo->u.name);
                        else if (vo->type == PGB_OBJ_ARRAY && vo->u.arr.len > 0 && vo->u.arr.items[0]->type == PGB_OBJ_NAME)
                            snprintf(flt_name, sizeof(flt_name), "%s", vo->u.arr.items[0]->u.name);
                    } else if ((strcmp(key, "D") == 0 || strcmp(key, "Decode") == 0) && vo->type == PGB_OBJ_ARRAY) {
                        for (size_t di = 0; di < vo->u.arr.len && di < 8; di++) pgb_obj_as_num(vo->u.arr.items[di], &dec_b[di]);
                    }
                    pgb_obj_free(vo);
                }
                if (im_mask) { ncomp = 1; bpc = 1; }
                const uint8_t *dstart = p;
                const uint8_t *dend = p;
                size_t expected = 0;
                if (flt_name[0] == '\0' && iw > 0 && ih > 0 && iw <= 16384 && ih <= 16384 && bpc > 0 && bpc <= 8) {
                    expected = (((size_t)iw * (size_t)ncomp * (size_t)bpc + 7u) / 8u) * (size_t)ih;
                }
                if (expected > 0 && dstart + expected <= end) {
                    const uint8_t *q = dstart + expected;
                    while (q < end && *q <= ' ') q++;
                    if (q + 2 <= end && q[0] == 'E' && q[1] == 'I') {
                        dend = dstart + expected;
                        p = q + 2;
                    }
                }
                if (dend == dstart) {
                    while (p + 2 <= end) {
                        if (p[0] == 'E' && p[1] == 'I' &&
                            (p == dstart || p[-1] <= ' ') &&
                            (p + 2 == end || p[2] <= ' ')) {
                            dend = (p > dstart && p[-1] <= ' ') ? (p - 1) : p;
                            p += 2;
                            break;
                        }
                        p++;
                    }
                }
                if (rc->oc_hidden_depth == 0 && iw > 0 && ih > 0 && (uint64_t)iw * (uint64_t)ih <= 4194304ULL && dend > dstart) {
                    size_t dlen = (size_t)(dend - dstart);
                    const uint8_t *img_bytes = dstart;
                    uint8_t *dec_alloc = NULL;
                    if (flt_name[0]) {
                        if (strcmp(flt_name, "Fl") == 0 || strcmp(flt_name, "FlateDecode") == 0) {
                            if (pgb_inflate_zlib(dstart, dlen, &dec_alloc, &dlen, 0) == 0) img_bytes = dec_alloc;
                        } else if (strcmp(flt_name, "A85") == 0 || strcmp(flt_name, "ASCII85Decode") == 0) {
                            if (pgb_decode_ascii85(dstart, dlen, &dec_alloc, &dlen) == 0) img_bytes = dec_alloc;
                        } else if (strcmp(flt_name, "LZW") == 0 || strcmp(flt_name, "LZWDecode") == 0) {
                            if (pgb_decode_lzw(dstart, dlen, 1, &dec_alloc, &dlen) == 0) img_bytes = dec_alloc;
                        } else if (strcmp(flt_name, "DCT") == 0 || strcmp(flt_name, "DCTDecode") == 0) {
                            if (pgb_decode_dct(dstart, dlen, -1, &dec_alloc, &dlen) == 0) img_bytes = dec_alloc;
                        }
                    }
                    materialize_lt_if_active(rc, true);
                    ensure_bg_cleared(rc);
                    flush_stroke_batch(rc);
                    rc->surf_is_uniform = false;
                    pgb_surface src = pgb_surface_create(iw, ih, 0);
                    if (src.rgba) {
                        gs_state *g = &rc->stk[rc->sp];
                        if (im_mask) {
                            size_t rb = ((size_t)iw + 7u) / 8u;
                            uint8_t fr = pgb_f2u8(g->fr), fg = pgb_f2u8(g->fg), fb = pgb_f2u8(g->fb);
                            for (int y = 0; y < ih; y++) {
                                for (int x = 0; x < iw; x++) {
                                    size_t bi = (size_t)y * rb + (size_t)(x >> 3);
                                    if (bi >= dlen) break;
                                    int bit = (img_bytes[bi] >> (7 - (x & 7))) & 1;
                                    double val = dec_b[0] + (double)bit * (dec_b[1] - dec_b[0]);
                                    if (val < 0.5) {
                                        size_t pi = ((size_t)y * (size_t)iw + (size_t)x) * 4u;
                                        src.rgba[pi] = fr; src.rgba[pi+1] = fg; src.rgba[pi+2] = fb; src.rgba[pi+3] = 255;
                                    }
                                }
                            }
                        } else if (bpc == 8) {
                            size_t npx = (size_t)iw * (size_t)ih;
                            for (size_t i = 0; i < npx && (i + 1) * (size_t)ncomp <= dlen; i++) {
                                if (ncomp == 3) {
                                    src.rgba[i*4+0] = img_bytes[i*3+0];
                                    src.rgba[i*4+1] = img_bytes[i*3+1];
                                    src.rgba[i*4+2] = img_bytes[i*3+2];
                                } else if (ncomp == 1) {
                                    src.rgba[i*4+0] = src.rgba[i*4+1] = src.rgba[i*4+2] = img_bytes[i];
                                } else if (ncomp == 4) {
                                    double c = img_bytes[i*4+0]/255.0, m = img_bytes[i*4+1]/255.0,
                                           y2 = img_bytes[i*4+2]/255.0, k = img_bytes[i*4+3]/255.0;
                                    src.rgba[i*4+0] = pgb_f2u8((1.0 - c) * (1.0 - k));
                                    src.rgba[i*4+1] = pgb_f2u8((1.0 - m) * (1.0 - k));
                                    src.rgba[i*4+2] = pgb_f2u8((1.0 - y2) * (1.0 - k));
                                }
                                src.rgba[i*4+3] = 255;
                            }
                        }
                        pgb_mat img_to_unit = { 1.0 / (double)iw, 0.0, 0.0, -1.0 / (double)ih, 0.0, 1.0 };
                        pgb_mat src_to_dst = pgb_mat_mul(img_to_unit, g->ctm);
                        if (rc->grp) {
                            pgb_surface obj = pgb_surface_create(rc->surf->w, rc->surf->h, 0);
                            if (obj.rgba) {
                                obj.clip = rc->surf->clip;
                                pgb_composite_surface(&obj, &src, src_to_dst, 1.0, PGB_BM_NORMAL, NULL, rc->nthreads);
                                obj.clip = NULL;
                                group_commit_object(rc->grp, &obj, false, 0, 0, 0, g->ca, g->bm, g->smask);
                                pgb_surface_free(&obj);
                            }
                        } else {
                            pgb_composite_surface(rc->surf, &src, src_to_dst, g->ca, g->bm, g->smask, rc->nthreads);
                        }
                        pgb_surface_free(&src);
                    }
                    free(dec_alloc);
                }
                rc->n_nums = 0;
                continue;
            }
            case (('T' << 8) | 'd'):
            case (('T' << 8) | 'D'):
                if (nn >= 2) {
                    if (os[1] == 'D') rc->stk[rc->sp].tl = -rc->nums[nn - 1];
                    double tx = rc->nums[nn - 2], ty = rc->nums[nn - 1];
                    rc->tlm.e += tx * rc->tlm.a + ty * rc->tlm.c;
                    rc->tlm.f += tx * rc->tlm.b + ty * rc->tlm.d;
                    rc->tm = rc->tlm;
                }
                rc->n_nums = 0;
                continue;
            case (('T' << 8) | 'm'):
                if (nn >= 6) {
                    rc->tm = (pgb_mat){ rc->nums[nn-6], rc->nums[nn-5], rc->nums[nn-4],
                                        rc->nums[nn-3], rc->nums[nn-2], rc->nums[nn-1] };
                    rc->tlm = rc->tm;
                }
                rc->n_nums = 0;
                continue;
            case (('T' << 8) | 'j'):
            case (('T' << 8) | 'J'):
                if (!rc->has_str) {
                    rc->n_nums = 0;
                    continue;
                }
                {
                    const gs_state *g = &rc->stk[rc->sp];
                    if (g->text_render_mode < 4) {
                        double a = rc->tm.a * g->ctm.a + rc->tm.b * g->ctm.c;
                        double b = rc->tm.a * g->ctm.b + rc->tm.b * g->ctm.d;
                        if (rc->font_size * rc->font_size * (a * a + b * b) < 0.1225) {
                            rc->has_str = false;
                            rc->n_nums = 0;
                            continue;
                        }
                    }
                }
                break;
            default:
                break;
            }
            dispatch_op(rc, os, 2);
        } else if (olen > 0) {
            dispatch_op(rc, os, olen);
        } else {
            p++;
        }
    }

    free(merged);
}

/* ============================================================================
 * Astra P6 Parallel Content-Stream IR Pre-Parser & Sub-Pixel Reducer
 *   - Splits large decoded chunks (>= 128 KB) at newline boundaries across P-cores.
 *   - Parses ASCII numbers, flattens cubics, skips invisible sub-pixel BT..ET text,
 *     and reduces closed sub-pixel polygons to 8-byte premultiplied dots IN PARALLEL.
 *   - Any slice with state changes (q/Q/cm/W/Do/sh/BI/visible text) bails in <50 ns
 *     and falls back cleanly to exact sequential exec_content_bytes().
 * ============================================================================ */
typedef enum ir_op_kind {
    IR_DOT_RUN = 0,
    IR_PATH_CONT,
    IR_PATH_APPEND,
    IR_SET_FRGB,
    IR_SET_SRGB,
    IR_SET_LW,
    IR_FILL,
    IR_STROKE,
    IR_DISK_CLIP,
    IR_FULL_FILL,
    IR_TEXT_BLOCK
} ir_op_kind;

/* Compact 8-byte premultiplied sub-pixel dot record (3x smaller than 24B ir_op!) */
typedef struct ir_dot {
    uint16_t ix, iy;
    uint8_t sr, sg, sb, sa;
} ir_dot;

typedef struct ir_op {
    uint8_t kind;
    uint8_t flags;
    uint16_t pad;
    union {
        struct { uint32_t start, cnt; } run;
        struct { uint32_t pt_start, pt_cnt, sub_start, sub_cnt; } path;
        struct { float a, b, c; } f3;
        struct { float cx, cy, r_in, r_out; } disk;
        struct { uint32_t off, len; } text;
    } u;
} ir_op;

typedef struct ir_slice {
    ir_op *ops;
    size_t ops_len, ops_cap;
    ir_dot *dots;
    size_t dots_len, dots_cap;
    pgb_pt *pts;
    size_t pts_len, pts_cap;
    pgb_subpath *subs;
    size_t subs_len, subs_cap;
    uint16_t *dot_mask;
    size_t dot_mask_cap;
    int dot_y0, dot_y1;
    bool has_dots;
    bool dot_has_own_rgb;
    bool dot_has_own_lw;
    float dot_sr, dot_sg, dot_sb;
    bool used_stroke_cap;
    double end_cur_x, end_cur_y, end_start_x, end_start_y;
    bool has_end_cur;
    bool ok;
    bool read_inherited_frgb;
    bool needs_empty_path_at_entry;
    bool has_cont;
    bool has_disk_clip;
} ir_slice;

#define IR_MAX_SLICES  32
#define IR_BRIDGE_SZ   8192u
#define IR_MAX_BRIDGES 64

static void free_ir_pool(render_ctx *rc) {
    if (rc->ir_pool) {
        for (int i = 0; i < IR_MAX_SLICES; i++) {
            free(rc->ir_pool[i].ops);
            free(rc->ir_pool[i].dots);
            free(rc->ir_pool[i].pts);
            free(rc->ir_pool[i].subs);
            free(rc->ir_pool[i].dot_mask);
        }
        free(rc->ir_pool);
        rc->ir_pool = NULL;
    }
    free(rc->ir_bridges);
    rc->ir_bridges = NULL;
}

typedef struct ir_wave_ctx {
    const uint8_t *s_ptr[IR_MAX_SLICES];
    size_t s_len[IR_MAX_SLICES];
    ir_slice *slices;
    pgb_mat ctm;
    double ctm_scale;
    double ctm_scale2;
    double flat_tol_u;
    float ma, mb, mc, md, me, mf;
    int W, H;
    float init_fr, init_fg, init_fb;
    double init_lw;
    float init_sr, init_sg, init_sb;
    int stroke_cap;
    float dot_radius;
    bool allow_disk_clip;
    bool allow_subpx_dot;
    bool stroke_dot_ok;
    bool has_rect_clip;
    float clip_x0, clip_y0, clip_x1, clip_y1;
    char neutral_gs[8][32];
    int n_neutral_gs;
} ir_wave_ctx;

static inline bool ir_push_op(ir_slice *sl, ir_op op) {
    if (PGB_UNLIKELY(sl->ops_len >= sl->ops_cap)) {
        size_t nc = sl->ops_cap ? sl->ops_cap * 2u : 256u;
        ir_op *no = (ir_op *)realloc(sl->ops, nc * sizeof(ir_op));
        if (!no) return false;
        sl->ops = no; sl->ops_cap = nc;
    }
    sl->ops[sl->ops_len++] = op;
    return true;
}

static inline bool ir_push_dot(ir_slice *sl, uint16_t ix, uint16_t iy,
                               uint8_t sr, uint8_t sg, uint8_t sb, uint8_t sa) {
    if (PGB_UNLIKELY(sl->dots_len >= sl->dots_cap)) {
        size_t nc = sl->dots_cap ? sl->dots_cap * 2u : 1024u;
        ir_dot *nd = (ir_dot *)realloc(sl->dots, nc * sizeof(ir_dot));
        if (!nd) return false;
        sl->dots = nd; sl->dots_cap = nc;
    }
    uint32_t idx = (uint32_t)sl->dots_len;
    sl->dots[sl->dots_len++] = (ir_dot){ ix, iy, sr, sg, sb, sa };
    if (sl->ops_len > 0 && sl->ops[sl->ops_len - 1].kind == IR_DOT_RUN &&
        sl->ops[sl->ops_len - 1].u.run.start + sl->ops[sl->ops_len - 1].u.run.cnt == idx) {
        sl->ops[sl->ops_len - 1].u.run.cnt++;
        return true;
    }
    ir_op op;
    memset(&op, 0, sizeof(op));
    op.kind = IR_DOT_RUN;
    op.u.run.start = idx;
    op.u.run.cnt = 1u;
    return ir_push_op(sl, op);
}

static inline int ir_emit_subpx_poly(ir_slice *sl, const float *tx, const float *ty, int n,
                                     float minx, float miny, float maxx, float maxy,
                                     int W, int H, float fr, float fg, float fb) {
    int pix_x[4], pix_y[4];
    float pix_cov[4];
    int np = subpx_poly_to_pixels(tx, ty, n, minx, miny, maxx, maxy, W, H, pix_x, pix_y, pix_cov);
    if (np < 0) return -1;
    for (int k = 0; k < np; k++) {
        if (pix_x[k] >= 65536 || pix_y[k] >= 65536) return -1;
        uint32_t sa = (uint32_t)(pix_cov[k] * 255.0f + 0.5f);
        if (sa > 0) {
            if (!ir_push_dot(sl, (uint16_t)pix_x[k], (uint16_t)pix_y[k],
                             (uint8_t)(fr * (float)sa + 0.5f),
                             (uint8_t)(fg * (float)sa + 0.5f),
                             (uint8_t)(fb * (float)sa + 0.5f), (uint8_t)sa)) {
                return -2;
            }
        }
    }
    return 1;
}

static inline bool ir_push_pt(ir_slice *sl, float x, float y) {
    if (PGB_UNLIKELY(sl->pts_len >= sl->pts_cap)) {
        size_t nc = sl->pts_cap ? sl->pts_cap * 2u : 1024u;
        pgb_pt *np = (pgb_pt *)realloc(sl->pts, nc * sizeof(pgb_pt));
        if (!np) return false;
        sl->pts = np; sl->pts_cap = nc;
    }
    sl->pts[sl->pts_len++] = (pgb_pt){ x, y };
    return true;
}

static bool ir_flush_lpath(ir_slice *sl, pgb_path *lp) {
    if (lp->subs_len == 0) return true;
    if (sl->pts_len + lp->pts_len > sl->pts_cap) {
        size_t nc = sl->pts_cap ? sl->pts_cap * 2u : 1024u;
        while (nc < sl->pts_len + lp->pts_len) nc *= 2u;
        pgb_pt *np = (pgb_pt *)realloc(sl->pts, nc * sizeof(pgb_pt));
        if (!np) return false;
        sl->pts = np; sl->pts_cap = nc;
    }
    if (sl->subs_len + lp->subs_len > sl->subs_cap) {
        size_t nc = sl->subs_cap ? sl->subs_cap * 2u : 256u;
        while (nc < sl->subs_len + lp->subs_len) nc *= 2u;
        pgb_subpath *ns = (pgb_subpath *)realloc(sl->subs, nc * sizeof(pgb_subpath));
        if (!ns) return false;
        sl->subs = ns; sl->subs_cap = nc;
    }
    uint32_t pt_base = (uint32_t)sl->pts_len;
    uint32_t sub_base = (uint32_t)sl->subs_len;
    memcpy(sl->pts + pt_base, lp->pts, lp->pts_len * sizeof(pgb_pt));
    memcpy(sl->subs + sub_base, lp->subs, lp->subs_len * sizeof(pgb_subpath));
    sl->pts_len += lp->pts_len;
    sl->subs_len += lp->subs_len;
    sl->end_cur_x = lp->cur_x; sl->end_cur_y = lp->cur_y;
    sl->end_start_x = lp->start_x; sl->end_start_y = lp->start_y;
    sl->has_end_cur = lp->has_cur;
    ir_op op;
    memset(&op, 0, sizeof(op));
    op.kind = IR_PATH_APPEND;
    op.u.path.pt_start = pt_base;
    op.u.path.pt_cnt = (uint32_t)lp->pts_len;
    op.u.path.sub_start = sub_base;
    op.u.path.sub_cnt = (uint32_t)lp->subs_len;
    pgb_path_reset(lp);
    lp->raw_overflow = true;
    return ir_push_op(sl, op);
}

static inline void ir_flush_raw_cubics(pgb_path *lpath, const double *raw_c, int *n_raw_c,
                                       bool *raw_c_active, double raw_sx, double raw_sy) {
    if (!*raw_c_active) return;
    pgb_path_moveto(lpath, raw_sx, raw_sy);
    for (int i = 0; i < *n_raw_c; i++) {
        const double *q = raw_c + i * 8;
        pgb_path_curveto(lpath, q[2], q[3], q[4], q[5], q[6], q[7]);
    }
    *raw_c_active = false;
    *n_raw_c = 0;
}

static inline void ir_flush_sp(pgb_path *lpath, const float *spx, const float *spy,
                               int *sp_n, bool *sp_active, bool *sp_closed) {
    if (!*sp_active) return;
    if (*sp_n > 0) {
        pgb_path_moveto(lpath, spx[0], spy[0]);
        for (int i = 1; i < *sp_n; i++) pgb_path_lineto(lpath, spx[i], spy[i]);
        if (*sp_closed) pgb_path_close(lpath);
    }
    *sp_active = false;
    *sp_n = 0;
    *sp_closed = false;
}

/* Exact collinearity test for straight-line cubics (e.g. Pluma.lado):
 * requires control points inside [0,1] chord span AND perp deviation <= min(0.04 dev px, 0.01 * chord),
 * so NO circular arc of ANY radius is ever flattened while 100% of straight cubics become O(1) lines! */
static inline bool ir_cubic_is_straight(double x0, double y0, double x1, double y1,
                                        double x2, double y2, double x3, double y3,
                                        double flat_tol_u) {
    double dx = x3 - x0, dy = y3 - y0;
    double len2 = dx * dx + dy * dy;
    double tol2 = flat_tol_u * flat_tol_u;
    double t1 = (x1 - x0) * dx + (y1 - y0) * dy;
    double t2 = (x2 - x0) * dx + (y2 - y0) * dy;
    if (t1 < -tol2 || t1 > len2 + tol2) return false;
    if (t2 < -tol2 || t2 > len2 + tol2) return false;
    if (len2 <= tol2) {
        double r1 = (x1 - x0) * (x1 - x0) + (y1 - y0) * (y1 - y0);
        double r2 = (x2 - x0) * (x2 - x0) + (y2 - y0) * (y2 - y0);
        return r1 <= tol2 && r2 <= tol2;
    }
    double d1 = fabs((x1 - x0) * dy - (y1 - y0) * dx);
    double d2 = fabs((x2 - x0) * dy - (y2 - y0) * dx);
    double dm = d1 > d2 ? d1 : d2;
    double dm2 = dm * dm;
    return dm2 <= tol2 * len2 && dm2 <= 1e-4 * len2 * len2;
}

static inline bool ir_lpath_covers_surface(const pgb_path *lp, pgb_mat ctm, int W, int H) {
    if (lp->subs_len != 1) return false;
    uint32_t cnt = lp->subs[0].count;
    if (cnt < 3 || cnt > 64) return false;
    const pgb_pt *pts = lp->pts + lp->subs[0].start;
    double vx[64], vy[64];
    int nv = 0;
    for (uint32_t i = 0; i < cnt; i++) {
        double px, py;
        pgb_mat_apply(ctm, pts[i].x, pts[i].y, &px, &py);
        if (nv == 0 || hypot(px - vx[nv - 1], py - vy[nv - 1]) > 1e-6) {
            vx[nv] = px; vy[nv] = py; nv++;
        }
    }
    if (nv > 1 && hypot(vx[nv - 1] - vx[0], vy[nv - 1] - vy[0]) <= 1e-6) nv--;
    if (nv < 3) return false;
    int sign = 0;
    for (int i = 0; i < nv; i++) {
        int j = (i + 1) % nv, k = (i + 2) % nv;
        double cr = (vx[j] - vx[i]) * (vy[k] - vy[j]) - (vy[j] - vy[i]) * (vx[k] - vx[j]);
        if (fabs(cr) <= 1e-6) continue;
        int s = (cr > 0.0) ? 1 : -1;
        if (sign == 0) sign = s;
        else if (s != sign) return false;
    }
    if (sign == 0) return false;
    double cx[4] = { 0.0, (double)W, (double)W, 0.0 };
    double cy[4] = { 0.0, 0.0, (double)H, (double)H };
    for (int c = 0; c < 4; c++) {
        for (int i = 0; i < nv; i++) {
            int j = (i + 1) % nv;
            double cr = (vx[j] - vx[i]) * (cy[c] - vy[i]) - (vy[j] - vy[i]) * (cx[c] - vx[i]);
            if ((double)sign * cr < -1e-6) return false;
        }
    }
    return true;
}

static void content_ir_slice_task(int idx, int wid, void *v) {
    (void)wid;
    ir_wave_ctx *ctx = (ir_wave_ctx *)v;
    ir_slice *sl = &ctx->slices[idx];
    const uint8_t *sbuf = ctx->s_ptr[idx];
    const uint8_t *p = sbuf;
    const uint8_t *end = sbuf + ctx->s_len[idx];

    pgb_path lpath;
    pgb_path_init(&lpath);
    lpath.raw_overflow = true;

    double nums[64];
    int n_nums = 0;
    const uint8_t *tnum_s = NULL, *tnum_e = NULL;
    double raw_c[64 * 8];
    int n_raw_c = 0;
    bool raw_c_active = false;
    double raw_sx = 0.0, raw_sy = 0.0, raw_cx = 0.0, raw_cy = 0.0;
    float spx[16], spy[16];
    int sp_n = 0;
    bool sp_active = false;
    bool sp_closed = false;
    bool ir_clip_pending = false;

    float fr = ctx->init_fr, fg = ctx->init_fg, fb = ctx->init_fb;
    float cur_sr = ctx->init_sr, cur_sg = ctx->init_sg, cur_sb = ctx->init_sb;
    double cur_lw = ctx->init_lw;
    bool has_own_frgb = false;
    bool has_own_srgb = false;
    bool has_own_lw = false;
    bool frgb_dirty = false;
    bool is_devrgb_name = false;
    bool cur_name_is_oc = false;
    bool prev_name_is_oc = false;
    char last_name[32];
    last_name[0] = '\0';
    int bmc_depth = 0;
    int q_depth = 0;
    bool fill_cs_devrgb = true;
    bool stroke_cs_devrgb = true;
    bool in_text = false, tiny_text = false;
    bool bt_has_visible = false, bt_saw_tf = false;
    size_t bt_start = 0;
    double cur_fs = 1.0;
    double tm_scale2 = ctx->ctm_scale2;
    bool in_cont = false;
    bool had_paint = false;
    bool has_non_dot_paint = false;
    bool has_flushed_path = false;
    bool dot_lw_ok = ctx->stroke_dot_ok;
    uint32_t cont_start = 0, cont_cnt = 0;
    int dot_cgx0, dot_cgx1, dot_cgy0, dot_cgy1;
    dot_4x4_clip_bounds(ctx->W, ctx->H, ctx->has_rect_clip,
                        ctx->clip_x0, ctx->clip_y0, ctx->clip_x1, ctx->clip_y1,
                        &dot_cgx0, &dot_cgx1, &dot_cgy0, &dot_cgy1);
    float dot_r4 = ctx->dot_radius * 4.0f;
    float dot_r2_16 = dot_r4 * dot_r4;
    bool dot_iso = ctm_is_isotropic(ctx->ctm);
    double dot_r_u = (ctx->init_lw > 0.0) ? (0.5 * ctx->init_lw) : (0.025 / (ctx->ctm_scale + 1e-18));
    float dot_ma4 = (float)(ctx->ctm.a * 4.0), dot_mb4 = (float)(ctx->ctm.b * 4.0);
    float dot_mc4 = (float)(ctx->ctm.c * 4.0), dot_md4 = (float)(ctx->ctm.d * 4.0);
    float dot_me4 = (float)(ctx->ctm.e * 4.0 - 0.5), dot_mf4 = (float)(ctx->ctm.f * 4.0 - 0.5);
    bool ok = true;

    while (p < end) {
        uint8_t c = *p;
        if (c <= ' ') { p++; continue; }
        if (c == '%') {
            p++;
            while (p < end && *p != '\n' && *p != '\r') p++;
            continue;
        }
        if ((c >= '0' && c <= '9') || c == '-' || c == '+' || c == '.') {
            if (PGB_UNLIKELY(in_text && tiny_text)) {
                if (!tnum_s) tnum_s = p;
                while (p < end) {
                    uint8_t ch = *p;
                    if ((ch >= '0' && ch <= '9') || ch == '-' || ch == '+' || ch == '.') {
                        p++;
                        while (p < end && (((unsigned)(*p - '0') < 10u) || *p == '.' || *p == '-' || *p == '+' || *p == 'e' || *p == 'E')) p++;
                        tnum_e = p;
                        while (p < end && *p <= ' ') p++;
                    } else break;
                }
                continue;
            }
            const uint8_t *ns = p;
            for (;;) {
                double val = 0.0;
                const uint8_t *np = pgb_fast_parse_double(p, end, &val);
                if (PGB_UNLIKELY(np == p)) break;
                if (n_nums < 64) nums[n_nums++] = val;
                p = np;
                while (p < end && *p <= ' ') p++;
                if (p >= end) break;
                uint8_t nc = *p;
                if (!((nc >= '0' && nc <= '9') || nc == '-' || nc == '+' || nc == '.')) break;
            }
            if (PGB_UNLIKELY(p == ns)) { ok = false; break; }
            continue;
        }
        if (in_text) {
            if (c == '/') {
                p++;
                while (p < end && *p > ' ' && *p != '/' && *p != '[' && *p != ']' &&
                       *p != '(' && *p != ')' && *p != '<' && *p != '>' && *p != '%') p++;
                continue;
            }
            if (c == '(') {
                p++;
                int parens = 1;
                while (p < end && parens > 0) {
                    uint8_t ch = *p++;
                    if (ch == '\\' && p < end) p++;
                    else if (ch == '(') parens++;
                    else if (ch == ')') parens--;
                }
                if (parens != 0) { ok = false; break; }
                continue;
            }
            if (c == '<') {
                if (p + 1 < end && p[1] == '<') { ok = false; break; }
                const uint8_t *gt = (const uint8_t *)memchr(p + 1, '>', (size_t)(end - (p + 1)));
                if (!gt) { ok = false; break; }
                p = gt + 1;
                continue;
            }
            if (c == '[') {
                p++;
                while (p < end && *p != ']') {
                    uint8_t ch = *p++;
                    if (ch == '(') {
                        int parens = 1;
                        while (p < end && parens > 0) {
                            uint8_t sc = *p++;
                            if (sc == '\\' && p < end) p++;
                            else if (sc == '(') parens++;
                            else if (sc == ')') parens--;
                        }
                        if (parens != 0) { ok = false; break; }
                    } else if (ch == '<') {
                        if (p < end && *p == '<') { ok = false; break; }
                        const uint8_t *gt = (const uint8_t *)memchr(p, '>', (size_t)(end - p));
                        if (!gt) { ok = false; break; }
                        p = gt + 1;
                    } else if (ch == '[') {
                        ok = false; break;
                    }
                }
                if (!ok || p >= end || *p != ']') { ok = false; break; }
                p++;
                tnum_s = tnum_e = NULL;
                continue;
            }
            if (c == ']') { ok = false; break; }
            const uint8_t *os = p;
            while (p < end && *p > ' ' && *p != '/' && *p != '[' && *p != ']' &&
                   *p != '(' && *p != ')' && *p != '<' && *p != '>' && *p != '%') p++;
            size_t olen = (size_t)(p - os);
            if (olen == 2) {
                uint32_t op2 = ((uint32_t)os[0] << 8) | (uint32_t)os[1];
                if (op2 == (('T' << 8) | 'd') || op2 == (('T' << 8) | 'D')) {
                    if ((tiny_text && tnum_s) || n_nums >= 2) {
                        tnum_s = tnum_e = NULL; n_nums = 0;
                        continue;
                    }
                }
                if (op2 == (('T' << 8) | '*')) {
                    tnum_s = tnum_e = NULL; n_nums = 0;
                    continue;
                }
                if (op2 == (('T' << 8) | 'j') || op2 == (('T' << 8) | 'J')) {
                    if (!tiny_text) {
                        if (!bt_saw_tf || sl->has_dots) { ok = false; break; }
                        bt_has_visible = true;
                    }
                    tnum_s = tnum_e = NULL; n_nums = 0;
                    continue;
                }
                if (op2 == (('E' << 8) | 'T')) {
                    if (bt_has_visible) {
                        if (sp_active || raw_c_active || in_cont || lpath.subs_len > 0 || sl->has_dots) {
                            ok = false; break;
                        }
                        if (frgb_dirty) {
                            ir_op fop; memset(&fop, 0, sizeof(fop));
                            fop.kind = IR_SET_FRGB; fop.u.f3.a = fr; fop.u.f3.b = fg; fop.u.f3.c = fb;
                            if (!ir_push_op(sl, fop)) { ok = false; break; }
                            frgb_dirty = false;
                        }
                        ir_op top; memset(&top, 0, sizeof(top));
                        top.kind = IR_TEXT_BLOCK;
                        top.u.text.off = (uint32_t)bt_start;
                        top.u.text.len = (uint32_t)((size_t)(p - sbuf) - bt_start);
                        if (!ir_push_op(sl, top)) { ok = false; break; }
                        had_paint = true;
                        has_non_dot_paint = true;
                    }
                    in_text = false; tiny_text = false; bt_has_visible = false; bt_saw_tf = false;
                    tnum_s = tnum_e = NULL; n_nums = 0;
                    continue;
                }
                if (op2 == (('T' << 8) | 'f') || op2 == (('T' << 8) | 'm')) {
                    if (tnum_s) {
                        const uint8_t *q = tnum_s;
                        while (q < tnum_e) {
                            while (q < tnum_e && *q <= ' ') q++;
                            if (q >= tnum_e) break;
                            double val = 0.0;
                            const uint8_t *nq = pgb_fast_parse_double(q, tnum_e, &val);
                            if (nq == q) break;
                            if (n_nums < 64) nums[n_nums++] = val;
                            q = nq;
                        }
                        tnum_s = tnum_e = NULL;
                    }
                    if (op2 == (('T' << 8) | 'f') && n_nums >= 1) {
                        cur_fs = nums[n_nums - 1];
                        tiny_text = (cur_fs * cur_fs * tm_scale2 < 0.1225);
                        bt_saw_tf = true;
                        n_nums = 0;
                        continue;
                    }
                    if (op2 == (('T' << 8) | 'm') && n_nums >= 6) {
                        double ta = nums[n_nums - 6] * ctx->ctm.a + nums[n_nums - 5] * ctx->ctm.c;
                        double tb = nums[n_nums - 6] * ctx->ctm.b + nums[n_nums - 5] * ctx->ctm.d;
                        tm_scale2 = ta * ta + tb * tb;
                        tiny_text = (cur_fs * cur_fs * tm_scale2 < 0.1225);
                        n_nums = 0;
                        continue;
                    }
                }
            }
            ok = false; break;
        }

        if (c == '/') {
            p++;
            const uint8_t *ns = p;
            while (p < end && *p > ' ' && *p != '/' && *p != '[' && *p != ']' &&
                   *p != '(' && *p != ')' && *p != '<' && *p != '>' && *p != '%') p++;
            size_t nl = (size_t)(p - ns);
            prev_name_is_oc = cur_name_is_oc;
            cur_name_is_oc = (nl == 2 && ns[0] == 'O' && ns[1] == 'C');
            is_devrgb_name = (nl == 9 && memcmp(ns, "DeviceRGB", 9) == 0);
            size_t cl = nl < sizeof(last_name) - 1 ? nl : sizeof(last_name) - 1;
            memcpy(last_name, ns, cl);
            last_name[cl] = '\0';
            continue;
        }
        if (c == '<' && p + 1 < end && p[1] == '<') {
            /* Inline property dictionary (e.g. /Span << /Lang (es) >> BDC): skip balanced << ... >> */
            int dd = 1;
            p += 2;
            while (p < end && dd > 0) {
                if (*p == '(') {
                    p++;
                    int par = 1;
                    while (p < end && par > 0) {
                        uint8_t sc = *p++;
                        if (sc == '\\' && p < end) p++;
                        else if (sc == '(') par++;
                        else if (sc == ')') par--;
                    }
                    if (par != 0) { ok = false; break; }
                } else if (p + 1 < end && p[0] == '<' && p[1] == '<') {
                    dd++; p += 2;
                } else if (p + 1 < end && p[0] == '>' && p[1] == '>') {
                    dd--; p += 2;
                } else {
                    p++;
                }
            }
            if (!ok || dd != 0) { ok = false; break; }
            continue;
        }
        if (c == '(' || c == ')' || c == '<' || c == '>' || c == '[' || c == ']') {
            ok = false; break;
        }
        const uint8_t *os = p;
        while (p < end && *p > ' ' && *p != '/' && *p != '[' && *p != ']' &&
               *p != '(' && *p != ')' && *p != '<' && *p != '>' && *p != '%') p++;
        size_t olen = (size_t)(p - os);
        if (olen == 1) {
            uint8_t oc = os[0];
            if (oc == 'q') {
                if (ir_clip_pending) { ok = false; break; }
                q_depth++;
                n_nums = 0;
                continue;
            }
            if (oc == 'Q') {
                if (ir_clip_pending || q_depth <= 0) { ok = false; break; }
                q_depth--;
                n_nums = 0;
                continue;
            }
            if (PGB_UNLIKELY(q_depth > 0)) { ok = false; break; }
            if (oc == 'l' && n_nums >= 2) {
                if (ir_clip_pending) { ok = false; break; }
                double nx = nums[n_nums - 2], ny = nums[n_nums - 1];
                if (sp_active) {
                    if (!sp_closed && sp_n < 16) {
                        spx[sp_n] = (float)nx; spy[sp_n] = (float)ny; sp_n++;
                        raw_cx = nx; raw_cy = ny;
                        n_nums = 0;
                        continue;
                    }
                    ir_flush_sp(&lpath, spx, spy, &sp_n, &sp_active, &sp_closed);
                }
                if (raw_c_active) ir_flush_raw_cubics(&lpath, raw_c, &n_raw_c, &raw_c_active, raw_sx, raw_sy);
                if (lpath.has_cur) {
                    pgb_path_lineto(&lpath, nx, ny);
                } else if (!had_paint && lpath.subs_len == 0 && sl->ops_len == 0) {
                    if (!in_cont) { in_cont = true; sl->has_cont = true; cont_start = (uint32_t)sl->pts_len; cont_cnt = 0; }
                    if (!ir_push_pt(sl, (float)nx, (float)ny)) { ok = false; break; }
                    cont_cnt++;
                } else {
                    ok = false; break;
                }
                n_nums = 0;
                continue;
            }
            if (oc == 'm' && n_nums >= 2) {
                if (ir_clip_pending) { ok = false; break; }
                if (in_cont) {
                    ir_op op; memset(&op, 0, sizeof(op));
                    op.kind = IR_PATH_CONT; op.flags = 0;
                    op.u.path.pt_start = cont_start; op.u.path.pt_cnt = cont_cnt;
                    if (!ir_push_op(sl, op)) { ok = false; break; }
                    in_cont = false;
                }
                double mx = nums[n_nums - 2], my = nums[n_nums - 1];
                if (sp_active) {
                    ir_flush_sp(&lpath, spx, spy, &sp_n, &sp_active, &sp_closed);
                    pgb_path_moveto(&lpath, mx, my);
                } else if (raw_c_active) {
                    ir_flush_raw_cubics(&lpath, raw_c, &n_raw_c, &raw_c_active, raw_sx, raw_sy);
                    pgb_path_moveto(&lpath, mx, my);
                } else if (lpath.subs_len == 0 && !has_flushed_path) {
                    sp_active = true;
                    sp_closed = false;
                    sp_n = 1;
                    spx[0] = (float)mx; spy[0] = (float)my;
                    raw_sx = raw_cx = mx;
                    raw_sy = raw_cy = my;
                } else {
                    if (PGB_UNLIKELY(lpath.subs_len >= 2048)) {
                        if (!ir_flush_lpath(sl, &lpath)) { ok = false; break; }
                        has_flushed_path = true;
                    }
                    pgb_path_moveto(&lpath, mx, my);
                }
                n_nums = 0;
                continue;
            }
            if ((oc == 'c' && n_nums >= 6) || ((oc == 'v' || oc == 'y') && n_nums >= 4)) {
                if (ir_clip_pending) { ok = false; break; }
                double x1, y1, x2, y2, x3, y3;
                if (sp_active) {
                    if (oc == 'c') {
                        x1 = nums[n_nums - 6]; y1 = nums[n_nums - 5];
                        x2 = nums[n_nums - 4]; y2 = nums[n_nums - 3];
                        x3 = nums[n_nums - 2]; y3 = nums[n_nums - 1];
                    } else if (oc == 'v') {
                        x1 = raw_cx;           y1 = raw_cy;
                        x2 = nums[n_nums - 4]; y2 = nums[n_nums - 3];
                        x3 = nums[n_nums - 2]; y3 = nums[n_nums - 1];
                    } else {
                        x1 = nums[n_nums - 4]; y1 = nums[n_nums - 3];
                        x3 = nums[n_nums - 2]; y3 = nums[n_nums - 1];
                        x2 = x3;               y2 = y3;
                    }
                    if (!sp_closed && sp_n < 16 &&
                        ir_cubic_is_straight(raw_cx, raw_cy, x1, y1, x2, y2, x3, y3, ctx->flat_tol_u)) {
                        spx[sp_n] = (float)x3; spy[sp_n] = (float)y3; sp_n++;
                        raw_cx = x3; raw_cy = y3;
                        n_nums = 0;
                        continue;
                    }
                    if (!sp_closed && sp_n == 1 && ctx->allow_disk_clip) {
                        /* Promote curved single-subpath directly into raw_c[] for exact disk-clip certification! */
                        sp_active = false; sp_n = 0;
                        raw_c_active = true; n_raw_c = 1;
                        raw_c[0] = raw_sx; raw_c[1] = raw_sy;
                        raw_c[2] = x1;     raw_c[3] = y1;
                        raw_c[4] = x2;     raw_c[5] = y2;
                        raw_c[6] = x3;     raw_c[7] = y3;
                        raw_cx = x3;       raw_cy = y3;
                        n_nums = 0;
                        continue;
                    }
                    ir_flush_sp(&lpath, spx, spy, &sp_n, &sp_active, &sp_closed);
                    pgb_path_curveto(&lpath, x1, y1, x2, y2, x3, y3);
                    n_nums = 0;
                    continue;
                }
                if (raw_c_active && n_raw_c < 64) {
                    if (oc == 'c') {
                        x1 = nums[n_nums - 6]; y1 = nums[n_nums - 5];
                        x2 = nums[n_nums - 4]; y2 = nums[n_nums - 3];
                        x3 = nums[n_nums - 2]; y3 = nums[n_nums - 1];
                    } else if (oc == 'v') {
                        x1 = raw_cx;           y1 = raw_cy;
                        x2 = nums[n_nums - 4]; y2 = nums[n_nums - 3];
                        x3 = nums[n_nums - 2]; y3 = nums[n_nums - 1];
                    } else {
                        x1 = nums[n_nums - 4]; y1 = nums[n_nums - 3];
                        x3 = nums[n_nums - 2]; y3 = nums[n_nums - 1];
                        x2 = x3;               y2 = y3;
                    }
                    double *q = raw_c + n_raw_c * 8;
                    q[0] = raw_cx; q[1] = raw_cy;
                    q[2] = x1;     q[3] = y1;
                    q[4] = x2;     q[5] = y2;
                    q[6] = x3;     q[7] = y3;
                    raw_cx = x3;   raw_cy = y3;
                    n_raw_c++;
                    n_nums = 0;
                    continue;
                }
                if (raw_c_active) ir_flush_raw_cubics(&lpath, raw_c, &n_raw_c, &raw_c_active, raw_sx, raw_sy);
                if (lpath.has_cur) {
                    if (oc == 'c') {
                        x1 = nums[n_nums - 6]; y1 = nums[n_nums - 5];
                        x2 = nums[n_nums - 4]; y2 = nums[n_nums - 3];
                        x3 = nums[n_nums - 2]; y3 = nums[n_nums - 1];
                    } else if (oc == 'v') {
                        x1 = lpath.cur_x;      y1 = lpath.cur_y;
                        x2 = nums[n_nums - 4]; y2 = nums[n_nums - 3];
                        x3 = nums[n_nums - 2]; y3 = nums[n_nums - 1];
                    } else {
                        x1 = nums[n_nums - 4]; y1 = nums[n_nums - 3];
                        x3 = nums[n_nums - 2]; y3 = nums[n_nums - 1];
                        x2 = x3;               y2 = y3;
                    }
                    if (ir_cubic_is_straight(lpath.cur_x, lpath.cur_y, x1, y1, x2, y2, x3, y3, ctx->flat_tol_u)) {
                        pgb_path_lineto(&lpath, x3, y3);
                    } else {
                        pgb_path_curveto(&lpath, x1, y1, x2, y2, x3, y3);
                    }
                    n_nums = 0;
                    continue;
                } else if (in_cont && cont_cnt > 0) {
                    pgb_pt prev = sl->pts[cont_start + cont_cnt - 1];
                    double x0 = prev.x, y0 = prev.y;
                    if (oc == 'c') {
                        x1 = nums[n_nums - 6]; y1 = nums[n_nums - 5];
                        x2 = nums[n_nums - 4]; y2 = nums[n_nums - 3];
                        x3 = nums[n_nums - 2]; y3 = nums[n_nums - 1];
                    } else if (oc == 'v') {
                        x1 = x0;               y1 = y0;
                        x2 = nums[n_nums - 4]; y2 = nums[n_nums - 3];
                        x3 = nums[n_nums - 2]; y3 = nums[n_nums - 1];
                    } else {
                        x1 = nums[n_nums - 4]; y1 = nums[n_nums - 3];
                        x3 = nums[n_nums - 2]; y3 = nums[n_nums - 1];
                        x2 = x3;               y2 = y3;
                    }
                    if (ir_cubic_is_straight(x0, y0, x1, y1, x2, y2, x3, y3, ctx->flat_tol_u)) {
                        if (!ir_push_pt(sl, (float)x3, (float)y3)) { ok = false; break; }
                        cont_cnt++;
                        n_nums = 0;
                        continue;
                    }
                }
                ok = false; break;
            }
            if (oc == 'h') {
                if (ir_clip_pending) { ok = false; break; }
                if (sp_active) {
                    sp_closed = true;
                    raw_cx = raw_sx; raw_cy = raw_sy;
                    n_nums = 0;
                    continue;
                }
                if (raw_c_active) {
                    if (n_raw_c == 0) ir_flush_raw_cubics(&lpath, raw_c, &n_raw_c, &raw_c_active, raw_sx, raw_sy);
                    else { n_nums = 0; continue; }
                }
                if (in_cont) {
                    ir_op op; memset(&op, 0, sizeof(op));
                    op.kind = IR_PATH_CONT; op.flags = 1;
                    op.u.path.pt_start = cont_start; op.u.path.pt_cnt = cont_cnt;
                    if (!ir_push_op(sl, op)) { ok = false; break; }
                    in_cont = false;
                } else if (lpath.has_cur) {
                    pgb_path_close(&lpath);
                } else {
                    ok = false; break;
                }
                n_nums = 0;
                continue;
            }
            if (oc == 'W') {
                if (ctx->allow_disk_clip && raw_c_active && n_raw_c >= 4 && !in_cont && lpath.subs_len == 0) {
                    ir_clip_pending = true;
                    n_nums = 0;
                    continue;
                }
                ok = false; break;
            }
            if (oc == 'n') {
                if (ir_clip_pending && raw_c_active && n_raw_c >= 4) {
                    double dcx, dcy, dr_in, dr_out;
                    if (pgb_clip_lt_certify_disk_cubics(raw_c, n_raw_c, ctx->ctm, &dcx, &dcy, &dr_in, &dr_out)) {
                        if (!had_paint) sl->needs_empty_path_at_entry = true;
                        had_paint = true;
                        sl->has_disk_clip = true;
                        ir_op op; memset(&op, 0, sizeof(op));
                        op.kind = IR_DISK_CLIP;
                        op.u.disk.cx = (float)dcx;
                        op.u.disk.cy = (float)dcy;
                        op.u.disk.r_in = (float)dr_in;
                        op.u.disk.r_out = (float)dr_out;
                        if (!ir_push_op(sl, op)) { ok = false; break; }
                        raw_c_active = false; n_raw_c = 0; ir_clip_pending = false;
                        n_nums = 0;
                        continue;
                    }
                    ok = false; break;
                }
                if (!ir_clip_pending && !in_cont && !has_flushed_path) {
                    sp_active = false; sp_n = 0; sp_closed = false;
                    raw_c_active = false; n_raw_c = 0;
                    pgb_path_reset(&lpath); lpath.raw_overflow = true;
                    n_nums = 0;
                    continue;
                }
                ok = false; break;
            }
            if (oc == 'f' || oc == 'F') {
                if (ir_clip_pending || sl->has_dots) { ok = false; break; }
                if (sp_active) {
                    if (ctx->allow_subpx_dot && !in_cont && !sl->has_cont && !has_flushed_path && sp_n >= 3) {
                        float tx[16], ty[16];
                        float minx = 1e30f, miny = 1e30f, maxx = -1e30f, maxy = -1e30f;
                        for (int i = 0; i < sp_n; i++) {
                            float x = ctx->ma * spx[i] + ctx->mc * spy[i] + ctx->me;
                            float y = ctx->mb * spx[i] + ctx->md * spy[i] + ctx->mf;
                            tx[i] = x; ty[i] = y;
                            if (x < minx) minx = x;
                            if (x > maxx) maxx = x;
                            if (y < miny) miny = y;
                            if (y > maxy) maxy = y;
                        }
                        if (maxx <= 0.0f || minx >= (float)ctx->W || maxy <= 0.0f || miny >= (float)ctx->H) {
                            if (!had_paint) sl->needs_empty_path_at_entry = true;
                            had_paint = true;
                            sp_active = false; sp_n = 0; sp_closed = false;
                            n_nums = 0;
                            continue;
                        }
                        if ((maxx - minx) <= 1.0f && (maxy - miny) <= 1.0f) {
                            int er = ir_emit_subpx_poly(sl, tx, ty, sp_n, minx, miny, maxx, maxy,
                                                        ctx->W, ctx->H, fr, fg, fb);
                            if (er == -2) { ok = false; break; }
                            if (er > 0) {
                                if (!had_paint) sl->needs_empty_path_at_entry = true;
                                if (!has_own_frgb) sl->read_inherited_frgb = true;
                                had_paint = true;
                                has_non_dot_paint = true;
                                sp_active = false; sp_n = 0; sp_closed = false;
                                n_nums = 0;
                                continue;
                            }
                        }
                    }
                    ir_flush_sp(&lpath, spx, spy, &sp_n, &sp_active, &sp_closed);
                }
                if (raw_c_active) ir_flush_raw_cubics(&lpath, raw_c, &n_raw_c, &raw_c_active, raw_sx, raw_sy);
                if (ctx->allow_subpx_dot && !in_cont && !sl->has_cont && !has_flushed_path && ir_lpath_covers_surface(&lpath, ctx->ctm, ctx->W, ctx->H)) {
                    if (!had_paint) sl->needs_empty_path_at_entry = true;
                    had_paint = true;
                    if (frgb_dirty) {
                        ir_op fop; memset(&fop, 0, sizeof(fop));
                        fop.kind = IR_SET_FRGB; fop.u.f3.a = fr; fop.u.f3.b = fg; fop.u.f3.c = fb;
                        if (!ir_push_op(sl, fop)) { ok = false; break; }
                        frgb_dirty = false;
                    }
                    ir_op op; memset(&op, 0, sizeof(op)); op.kind = IR_FULL_FILL;
                    if (!ir_push_op(sl, op)) { ok = false; break; }
                    pgb_path_reset(&lpath); lpath.raw_overflow = true;
                    n_nums = 0;
                    continue;
                }
                if (ctx->allow_subpx_dot && !in_cont && !sl->has_cont && !has_flushed_path && lpath.subs_len == 1 &&
                    lpath.subs[0].count >= 3 && lpath.subs[0].count <= 32) {
                    const pgb_pt *pts = lpath.pts + lpath.subs[0].start;
                    uint32_t n = lpath.subs[0].count;
                    float tx[32], ty[32];
                    float minx = 1e30f, miny = 1e30f, maxx = -1e30f, maxy = -1e30f;
                    for (uint32_t i = 0; i < n; i++) {
                        float x = ctx->ma * pts[i].x + ctx->mc * pts[i].y + ctx->me;
                        float y = ctx->mb * pts[i].x + ctx->md * pts[i].y + ctx->mf;
                        tx[i] = x; ty[i] = y;
                        if (x < minx) minx = x;
                        if (x > maxx) maxx = x;
                        if (y < miny) miny = y;
                        if (y > maxy) maxy = y;
                    }
                    if (maxx <= 0.0f || minx >= (float)ctx->W || maxy <= 0.0f || miny >= (float)ctx->H) {
                        if (!had_paint) sl->needs_empty_path_at_entry = true;
                        had_paint = true;
                        pgb_path_reset(&lpath); lpath.raw_overflow = true;
                        n_nums = 0;
                        continue;
                    }
                    if ((maxx - minx) <= 1.0f && (maxy - miny) <= 1.0f) {
                        int er = ir_emit_subpx_poly(sl, tx, ty, (int)n, minx, miny, maxx, maxy,
                                                    ctx->W, ctx->H, fr, fg, fb);
                        if (er == -2) { ok = false; break; }
                        if (er > 0) {
                            if (!had_paint) sl->needs_empty_path_at_entry = true;
                            if (!has_own_frgb) sl->read_inherited_frgb = true;
                            had_paint = true;
                            has_non_dot_paint = true;
                            pgb_path_reset(&lpath); lpath.raw_overflow = true;
                            n_nums = 0;
                            continue;
                        }
                    }
                }
                if (in_cont) {
                    ir_op op; memset(&op, 0, sizeof(op));
                    op.kind = IR_PATH_CONT; op.flags = 0;
                    op.u.path.pt_start = cont_start; op.u.path.pt_cnt = cont_cnt;
                    if (!ir_push_op(sl, op)) { ok = false; break; }
                    in_cont = false;
                }
                if (!ir_flush_lpath(sl, &lpath)) { ok = false; break; }
                if (frgb_dirty) {
                    ir_op fop; memset(&fop, 0, sizeof(fop));
                    fop.kind = IR_SET_FRGB; fop.u.f3.a = fr; fop.u.f3.b = fg; fop.u.f3.c = fb;
                    if (!ir_push_op(sl, fop)) { ok = false; break; }
                    frgb_dirty = false;
                }
                ir_op op; memset(&op, 0, sizeof(op)); op.kind = IR_FILL; op.flags = 0;
                if (!ir_push_op(sl, op)) { ok = false; break; }
                had_paint = true;
                has_non_dot_paint = true;
                has_flushed_path = false;
                n_nums = 0;
                continue;
            }
            if (oc == 'S' || oc == 's') {
                if (ir_clip_pending) { ok = false; break; }
                /* Exact ISO 32000-1 §8.4.3.3 & §8.5.3.2 zero-length subpath fast path (even after RG/w!) */
                if (sp_active && !in_cont && !sl->has_cont && !has_flushed_path && lpath.subs_len == 0 &&
                    (sp_n == 1 || (sp_n == 2 && spx[0] == spx[1] && spy[0] == spy[1]))) {
                    bool is_lone_open = (sp_n == 1 && !sp_closed && oc == 'S');
                    if (is_lone_open || ctx->stroke_cap != 1) {
                        if (!had_paint) sl->needs_empty_path_at_entry = true;
                        had_paint = true;
                        if (!is_lone_open) sl->used_stroke_cap = true;
                        sp_active = false; sp_n = 0; sp_closed = false;
                        n_nums = 0;
                        continue;
                    }
                    if (ctx->stroke_cap == 1 && dot_lw_ok && !has_non_dot_paint) {
                        if (!had_paint) sl->needs_empty_path_at_entry = true;
                        had_paint = true;
                        sl->used_stroke_cap = true;
                        sl->dot_has_own_rgb = has_own_srgb;
                        sl->dot_has_own_lw = has_own_lw;
                        sl->dot_sr = cur_sr; sl->dot_sg = cur_sg; sl->dot_sb = cur_sb;
                        size_t npx = (size_t)ctx->W * (size_t)ctx->H;
                        if (sl->dot_mask_cap < npx) {
                            free(sl->dot_mask);
                            sl->dot_mask = (uint16_t *)calloc(npx, sizeof(uint16_t));
                            sl->dot_mask_cap = sl->dot_mask ? npx : 0;
                            sl->dot_y0 = ctx->H; sl->dot_y1 = 0;
                        }
                        if (!sl->dot_mask) { ok = false; break; }
                        float scx = dot_ma4 * spx[0] + dot_mc4 * spy[0] + dot_me4;
                        float scy = dot_mb4 * spx[0] + dot_md4 * spy[0] + dot_mf4;
                        if (PGB_LIKELY(dot_iso)) {
                            stamp_dot_4x4_subpx(sl->dot_mask, ctx->W, scx, scy, dot_r4, dot_r2_16,
                                                dot_cgx0, dot_cgx1, dot_cgy0, dot_cgy1,
                                                &sl->dot_y0, &sl->dot_y1);
                        } else {
                            stamp_dot_4x4_ellipse(sl->dot_mask, ctx->W, scx, scy, ctx->ctm, dot_r_u,
                                                  dot_cgx0, dot_cgx1, dot_cgy0, dot_cgy1,
                                                  &sl->dot_y0, &sl->dot_y1);
                        }
                        sl->has_dots = true;
                        sp_active = false; sp_n = 0; sp_closed = false;
                        n_nums = 0;
                        continue;
                    }
                }
                if (sl->has_dots) { ok = false; break; }
                if (sp_active) ir_flush_sp(&lpath, spx, spy, &sp_n, &sp_active, &sp_closed);
                if (raw_c_active) ir_flush_raw_cubics(&lpath, raw_c, &n_raw_c, &raw_c_active, raw_sx, raw_sy);
                if (in_cont) {
                    ir_op op; memset(&op, 0, sizeof(op));
                    op.kind = IR_PATH_CONT; op.flags = (oc == 's') ? 1 : 0;
                    op.u.path.pt_start = cont_start; op.u.path.pt_cnt = cont_cnt;
                    if (!ir_push_op(sl, op)) { ok = false; break; }
                    in_cont = false;
                } else if (oc == 's' && lpath.has_cur) {
                    pgb_path_close(&lpath);
                }
                if (!ir_flush_lpath(sl, &lpath)) { ok = false; break; }
                ir_op op; memset(&op, 0, sizeof(op)); op.kind = IR_STROKE;
                if (!ir_push_op(sl, op)) { ok = false; break; }
                had_paint = true;
                has_non_dot_paint = true;
                has_flushed_path = false;
                n_nums = 0;
                continue;
            }
            if (oc == 'g' && n_nums >= 1) {
                float gv = (float)pgb_clampd(nums[n_nums - 1], 0.0, 1.0);
                fr = fg = fb = gv;
                has_own_frgb = true;
                frgb_dirty = true;
                fill_cs_devrgb = false;
                n_nums = 0;
                continue;
            }
            if (oc == 'k' && n_nums >= 4) {
                double c = nums[n_nums - 4], m = nums[n_nums - 3], y = nums[n_nums - 2], kv = nums[n_nums - 1];
                fr = (float)pgb_clampd((1.0 - c) * (1.0 - kv), 0.0, 1.0);
                fg = (float)pgb_clampd((1.0 - m) * (1.0 - kv), 0.0, 1.0);
                fb = (float)pgb_clampd((1.0 - y) * (1.0 - kv), 0.0, 1.0);
                has_own_frgb = true;
                frgb_dirty = true;
                fill_cs_devrgb = false;
                n_nums = 0;
                continue;
            }
            if (oc == 'w' && n_nums >= 1) {
                if (sl->has_dots) { ok = false; break; }
                cur_lw = nums[n_nums - 1];
                has_own_lw = true;
                double wpx_new = cur_lw * ctx->ctm_scale;
                if (wpx_new <= 0.0) wpx_new = 0.05;
                dot_lw_ok = (ctx->stroke_dot_ok && wpx_new <= 8.0);
                dot_r4 = (float)(2.0 * wpx_new);
                dot_r2_16 = dot_r4 * dot_r4;
                dot_r_u = (cur_lw > 0.0) ? (0.5 * cur_lw) : (0.025 / (ctx->ctm_scale + 1e-18));
                ir_op op; memset(&op, 0, sizeof(op));
                op.kind = IR_SET_LW;
                op.u.f3.a = (float)cur_lw;
                if (!ir_push_op(sl, op)) { ok = false; break; }
                n_nums = 0;
                continue;
            }
            ok = false; break;
        } else if (olen == 2) {
            uint32_t op2 = ((uint32_t)os[0] << 8) | (uint32_t)os[1];
            /* True ISO no-ops allowed even inside balanced q..Q! */
            if (op2 == (('r' << 8) | 'i')) {
                n_nums = 0; last_name[0] = '\0'; prev_name_is_oc = cur_name_is_oc = false;
                continue;
            }
            if (op2 == (('c' << 8) | 'm')) {
                if (n_nums >= 6 &&
                    fabs(nums[n_nums - 6] - 1.0) <= 1e-12 && fabs(nums[n_nums - 5]) <= 1e-12 &&
                    fabs(nums[n_nums - 4]) <= 1e-12 && fabs(nums[n_nums - 3] - 1.0) <= 1e-12 &&
                    fabs(nums[n_nums - 2]) <= 1e-12 && fabs(nums[n_nums - 1]) <= 1e-12) {
                    n_nums = 0;
                    continue;
                }
                ok = false; break;
            }
            if (op2 == (('g' << 8) | 's')) {
                bool is_neut = false;
                for (int gi = 0; gi < ctx->n_neutral_gs; gi++) {
                    if (strcmp(ctx->neutral_gs[gi], last_name) == 0) { is_neut = true; break; }
                }
                if (is_neut) {
                    n_nums = 0; last_name[0] = '\0'; prev_name_is_oc = cur_name_is_oc = false;
                    continue;
                }
                ok = false; break;
            }
            if (PGB_UNLIKELY(q_depth > 0)) { ok = false; break; }
            if (op2 == (('W' << 8) | '*')) {
                if (ctx->allow_disk_clip && raw_c_active && n_raw_c >= 4 && !in_cont && lpath.subs_len == 0) {
                    ir_clip_pending = true;
                    n_nums = 0;
                    continue;
                }
                ok = false; break;
            }
            if (op2 == (('f' << 8) | '*')) {
                if (ir_clip_pending || sl->has_dots) { ok = false; break; }
                if (sp_active) ir_flush_sp(&lpath, spx, spy, &sp_n, &sp_active, &sp_closed);
                if (raw_c_active) ir_flush_raw_cubics(&lpath, raw_c, &n_raw_c, &raw_c_active, raw_sx, raw_sy);
                if (ctx->allow_subpx_dot && !in_cont && !sl->has_cont && !has_flushed_path && ir_lpath_covers_surface(&lpath, ctx->ctm, ctx->W, ctx->H)) {
                    if (!had_paint) sl->needs_empty_path_at_entry = true;
                    had_paint = true;
                    has_non_dot_paint = true;
                    if (frgb_dirty) {
                        ir_op fop; memset(&fop, 0, sizeof(fop));
                        fop.kind = IR_SET_FRGB; fop.u.f3.a = fr; fop.u.f3.b = fg; fop.u.f3.c = fb;
                        if (!ir_push_op(sl, fop)) { ok = false; break; }
                        frgb_dirty = false;
                    }
                    ir_op op; memset(&op, 0, sizeof(op)); op.kind = IR_FULL_FILL;
                    if (!ir_push_op(sl, op)) { ok = false; break; }
                    pgb_path_reset(&lpath); lpath.raw_overflow = true;
                    n_nums = 0;
                    continue;
                }
                ok = false; break;
            }
            if (op2 == (('r' << 8) | 'e') && n_nums >= 4) {
                if (ir_clip_pending) { ok = false; break; }
                if (sp_active) ir_flush_sp(&lpath, spx, spy, &sp_n, &sp_active, &sp_closed);
                if (raw_c_active) ir_flush_raw_cubics(&lpath, raw_c, &n_raw_c, &raw_c_active, raw_sx, raw_sy);
                if (in_cont) {
                    ir_op op; memset(&op, 0, sizeof(op));
                    op.kind = IR_PATH_CONT; op.flags = 0;
                    op.u.path.pt_start = cont_start; op.u.path.pt_cnt = cont_cnt;
                    if (!ir_push_op(sl, op)) { ok = false; break; }
                    in_cont = false;
                }
                if (PGB_UNLIKELY(lpath.subs_len >= 2048)) {
                    if (!ir_flush_lpath(sl, &lpath)) { ok = false; break; }
                    has_flushed_path = true;
                }
                pgb_path_rect(&lpath, nums[n_nums - 4], nums[n_nums - 3], nums[n_nums - 2], nums[n_nums - 1]);
                n_nums = 0;
                continue;
            }
            if (op2 == (('c' << 8) | 's') && is_devrgb_name) {
                fill_cs_devrgb = true; is_devrgb_name = false; n_nums = 0; continue;
            }
            if (op2 == (('C' << 8) | 'S') && is_devrgb_name) {
                stroke_cs_devrgb = true; is_devrgb_name = false; n_nums = 0; continue;
            }
            if ((op2 == (('r' << 8) | 'g') || (op2 == (('s' << 8) | 'c') && fill_cs_devrgb)) && n_nums >= 3) {
                fr = (float)pgb_clampd(nums[n_nums - 3], 0.0, 1.0);
                fg = (float)pgb_clampd(nums[n_nums - 2], 0.0, 1.0);
                fb = (float)pgb_clampd(nums[n_nums - 1], 0.0, 1.0);
                has_own_frgb = true;
                frgb_dirty = true;
                fill_cs_devrgb = true;
                n_nums = 0;
                continue;
            }
            if ((op2 == (('R' << 8) | 'G') || (op2 == (('S' << 8) | 'C') && stroke_cs_devrgb)) && n_nums >= 3) {
                if (sl->has_dots) { ok = false; break; }
                cur_sr = (float)pgb_clampd(nums[n_nums - 3], 0.0, 1.0);
                cur_sg = (float)pgb_clampd(nums[n_nums - 2], 0.0, 1.0);
                cur_sb = (float)pgb_clampd(nums[n_nums - 1], 0.0, 1.0);
                has_own_srgb = true;
                stroke_cs_devrgb = true;
                ir_op op; memset(&op, 0, sizeof(op));
                op.kind = IR_SET_SRGB;
                op.u.f3.a = cur_sr;
                op.u.f3.b = cur_sg;
                op.u.f3.c = cur_sb;
                if (!ir_push_op(sl, op)) { ok = false; break; }
                n_nums = 0;
                continue;
            }
            if (op2 == (('B' << 8) | 'T')) {
                in_text = true; tiny_text = false; bt_has_visible = false; bt_saw_tf = false;
                bt_start = (size_t)(os - sbuf);
                cur_fs = 1.0; tm_scale2 = ctx->ctm_scale2;
                tnum_s = tnum_e = NULL; n_nums = 0;
                continue;
            }
            ok = false; break;
        } else if (olen == 3) {
            if (os[0] == 'B' && os[1] == 'M' && os[2] == 'C') {
                if (cur_name_is_oc) { ok = false; break; }
                bmc_depth++;
                n_nums = 0; last_name[0] = '\0'; prev_name_is_oc = cur_name_is_oc = false;
                continue;
            }
            if (os[0] == 'B' && os[1] == 'D' && os[2] == 'C') {
                if (cur_name_is_oc || prev_name_is_oc) { ok = false; break; }
                bmc_depth++;
                n_nums = 0; last_name[0] = '\0'; prev_name_is_oc = cur_name_is_oc = false;
                continue;
            }
            if (os[0] == 'E' && os[1] == 'M' && os[2] == 'C') {
                if (bmc_depth <= 0) { ok = false; break; }
                bmc_depth--;
                n_nums = 0; last_name[0] = '\0'; prev_name_is_oc = cur_name_is_oc = false;
                continue;
            }
            if (PGB_UNLIKELY(q_depth > 0)) { ok = false; break; }
            if (os[0] == 's' && os[1] == 'c' && os[2] == 'n' && fill_cs_devrgb && n_nums >= 3) {
                fr = (float)pgb_clampd(nums[n_nums - 3], 0.0, 1.0);
                fg = (float)pgb_clampd(nums[n_nums - 2], 0.0, 1.0);
                fb = (float)pgb_clampd(nums[n_nums - 1], 0.0, 1.0);
                has_own_frgb = true;
                frgb_dirty = true;
                n_nums = 0;
                continue;
            }
            if (os[0] == 'S' && os[1] == 'C' && os[2] == 'N' && stroke_cs_devrgb && n_nums >= 3) {
                if (sl->has_dots) { ok = false; break; }
                cur_sr = (float)pgb_clampd(nums[n_nums - 3], 0.0, 1.0);
                cur_sg = (float)pgb_clampd(nums[n_nums - 2], 0.0, 1.0);
                cur_sb = (float)pgb_clampd(nums[n_nums - 1], 0.0, 1.0);
                has_own_srgb = true;
                ir_op op; memset(&op, 0, sizeof(op));
                op.kind = IR_SET_SRGB;
                op.u.f3.a = cur_sr;
                op.u.f3.b = cur_sg;
                op.u.f3.c = cur_sb;
                if (!ir_push_op(sl, op)) { ok = false; break; }
                n_nums = 0;
                continue;
            }
            ok = false; break;
        } else {
            ok = false; break;
        }
    }

    /* NEVER flush an incomplete deferred cubic path across a slice boundary (preserves raw_seg!) */
    if (ok && (in_text || n_nums != 0 || ir_clip_pending || raw_c_active ||
               bmc_depth != 0 || q_depth != 0 ||
               (sp_active && sp_n == 1 && ctx->allow_disk_clip))) ok = false;
    if (ok && sp_active) ir_flush_sp(&lpath, spx, spy, &sp_n, &sp_active, &sp_closed);
    if (ok && frgb_dirty) {
        ir_op fop; memset(&fop, 0, sizeof(fop));
        fop.kind = IR_SET_FRGB; fop.u.f3.a = fr; fop.u.f3.b = fg; fop.u.f3.c = fb;
        if (!ir_push_op(sl, fop)) ok = false;
    }
    if (ok && in_cont) {
        ir_op op; memset(&op, 0, sizeof(op));
        op.kind = IR_PATH_CONT; op.flags = 0;
        op.u.path.pt_start = cont_start; op.u.path.pt_cnt = cont_cnt;
        if (!ir_push_op(sl, op)) ok = false;
    }
    if (ok && !ir_flush_lpath(sl, &lpath)) ok = false;
    pgb_path_free(&lpath);
    sl->ok = ok;
}

/* Find a clean statement boundary (whitespace right after f, F, f-star, S, s, ET outside strings/comments)
 * so Pluma-injected mid-command newlines never split a cubic clip or polygon across IR slices! */
static inline bool ir_is_ws(uint8_t c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\0';
}

static inline bool ir_next_is_num(const uint8_t *data, size_t pos, size_t limit) {
    while (pos < limit && ir_is_ws(data[pos])) pos++;
    if (pos >= limit) return false;
    uint8_t ch = data[pos];
    return (ch >= '0' && ch <= '9') || ch == '-' || ch == '+' || ch == '.';
}

static size_t ir_find_stmt_split(const uint8_t *data, size_t start, size_t limit) {
    size_t scan_end = start + 2048;
    if (scan_end > limit) scan_end = limit;
    int parens = 0;
    size_t first_sub = 0;
    size_t first_nl = 0;
    for (size_t p = start; p < scan_end; p++) {
        uint8_t c = data[p];
        if (parens > 0) {
            if (c == '\\' && p + 1 < scan_end) { p++; continue; }
            if (c == '(') parens++;
            else if (c == ')') parens--;
            continue;
        }
        if (c == '(') { parens = 1; continue; }
        if (c == '%') {
            while (p < scan_end && data[p] != '\n' && data[p] != '\r') p++;
            continue;
        }
        if (c == '\n' && first_nl == 0 && p + 1 < limit) first_nl = p + 1;
        if (ir_is_ws(c) && p >= start + 1) {
            uint8_t b1 = data[p - 1];
            if ((b1 == 'f' || b1 == 'F' || b1 == 'S' || b1 == 's') &&
                (p < 2 || ir_is_ws(data[p - 2]))) {
                return p + 1;
            }
            if (b1 == '*' && p >= 2 && data[p - 2] == 'f' &&
                (p < 3 || ir_is_ws(data[p - 3]))) {
                return p + 1;
            }
            if (b1 == 'T' && p >= 2 && data[p - 2] == 'E' &&
                (p < 3 || ir_is_ws(data[p - 3]))) {
                return p + 1;
            }
            if (first_sub == 0 &&
                ((b1 == 'h' && (p < 2 || ir_is_ws(data[p - 2]))) ||
                 (b1 == 'e' && p >= 2 && data[p - 2] == 'r' && (p < 3 || ir_is_ws(data[p - 3])))) &&
                ir_next_is_num(data, p + 1, limit)) {
                first_sub = p + 1;
            }
        }
    }
    if (first_sub > 0) return first_sub;
    if (first_nl > 0) return first_nl;
    size_t p = start;
    while (p < limit && data[p] != '\n') p++;
    if (p < limit) p++;
    return p;
}

typedef struct ir_wave_item {
    bool is_slice;
    bool is_complete;
    int slice_idx;
    const uint8_t *ptr;
    size_t len;
} ir_wave_item;

static size_t ir_find_stmt_end(const uint8_t *data, size_t len) {
    if (len < 4) return 0;
    size_t lim = (len > 4096) ? (len - 4096) : 0;
    for (size_t cut = len - 1; cut > lim + 2; cut--) {
        if (ir_is_ws(data[cut])) {
            uint8_t b1 = data[cut - 1];
            if (((b1 == 'f' || b1 == 'F' || b1 == 'S' || b1 == 's') && ir_is_ws(data[cut - 2])) ||
                (b1 == '*' && data[cut - 2] == 'f' && cut > 2 && ir_is_ws(data[cut - 3])) ||
                (b1 == 'T' && data[cut - 2] == 'E' && cut > 2 && ir_is_ws(data[cut - 3]))) {
                return cut + 1;
            }
        }
    }
    for (size_t cut = len - 1; cut > lim + 2; cut--) {
        if (ir_is_ws(data[cut])) {
            uint8_t b1 = data[cut - 1];
            if (((b1 == 'h' && ir_is_ws(data[cut - 2])) ||
                 (b1 == 'e' && data[cut - 2] == 'r' && cut > 2 && ir_is_ws(data[cut - 3]))) &&
                ir_next_is_num(data, cut + 1, len)) {
                return cut + 1;
            }
        }
    }
    size_t cut = len - 1;
    while (cut > lim && data[cut] != '\n' && data[cut] != '\r') cut--;
    if (data[cut] == '\n' || data[cut] == '\r') return cut + 1;
    return 0;
}

static void exec_content_parallel_wave(render_ctx *rc, const uint8_t *const *bufs,
                                       const size_t *lens, int n_bufs) {
    size_t total_len = 0;
    for (int i = 0; i < n_bufs; i++) total_len += lens[i];
    if (total_len < 131072 || rc->nthreads <= 1) {
        for (int i = 0; i < n_bufs; i++) {
            if (lens[i] > 0) exec_content_bytes(rc, bufs[i], lens[i], false);
        }
        return;
    }

    const uint8_t *seg_p[64];
    size_t seg_l[64];
    int m = 0;
    for (int i = 0; i < n_bufs && m < 64; i++) {
        if (lens[i] > 0) { seg_p[m] = bufs[i]; seg_l[m] = lens[i]; m++; }
    }
    if (m == 0) return;

    /* 1. Drain any leftover rc->tail from the previous wave cleanly onto stack */
    int s0 = 0;
    while (rc->tail_len > 0 && s0 < m) {
        size_t lim = seg_l[s0] < 3072 ? seg_l[s0] : 3072;
        size_t take = ir_find_stmt_split(seg_p[s0], 0, lim);
        if (take > lim) take = lim;
        if (rc->tail_len + take <= sizeof(rc->tail)) {
            uint8_t splice_buf[8192];
            size_t slen = rc->tail_len + take;
            memcpy(splice_buf, rc->tail, rc->tail_len);
            if (take > 0) memcpy(splice_buf + rc->tail_len, seg_p[s0], take);
            rc->tail_len = 0;
            bool ws_end = (take > 0 && ir_is_ws(seg_p[s0][take - 1]));
            exec_content_bytes(rc, splice_buf, slen, ws_end);
            seg_p[s0] += take;
            seg_l[s0] -= take;
            if (seg_l[s0] == 0) s0++;
            if (rc->tail_len > 0) break;
        } else {
            break;
        }
    }

    size_t rem_total = 0;
    for (int i = s0; i < m; i++) rem_total += seg_l[i];
    const gs_state *g0 = &rc->stk[rc->sp];
    bool lt_ok = (!pgb_clip_lt_is_active(rc->lt) || pgb_clip_lt_is_disk_mode(rc->lt));
    bool clip_ok = (!rc->surf->clip || g0->clip_is_rect);
    if (rc->grp || rc->tail_len > 0 || rem_total < 131072 || rc->in_text || rc->in_array ||
        rc->clip_pending || !lt_ok || rc->oc_hidden_depth != 0 ||
        !clip_ok || g0->smask || g0->bm != PGB_BM_NORMAL || g0->ca < 0.999f ||
        g0->fill_is_pat || g0->text_render_mode >= 4 ||
        g0->fill_cs_name[0] != '\0' || g0->stroke_cs_name[0] != '\0') {
        for (int i = s0; i < m; i++) {
            if (seg_l[i] > 0) exec_content_bytes(rc, seg_p[i], seg_l[i], false);
        }
        return;
    }

    if (!rc->ir_pool) {
        rc->ir_pool = (ir_slice *)calloc(IR_MAX_SLICES, sizeof(ir_slice));
        if (!rc->ir_pool) {
            for (int i = s0; i < m; i++) exec_content_bytes(rc, seg_p[i], seg_l[i], false);
            return;
        }
    }
    if (!rc->ir_bridges) {
        rc->ir_bridges = (uint8_t *)malloc((size_t)IR_MAX_BRIDGES * IR_BRIDGE_SZ);
        if (!rc->ir_bridges) {
            for (int i = s0; i < m; i++) exec_content_bytes(rc, seg_p[i], seg_l[i], false);
            return;
        }
    }

    /* Pre-collect certified neutral ExtGState names for O(1) neutral-op invariance in IR slices */
    collect_neutral_gs_from_resources(rc);

    /* 2. Partition all wave segments into statement-aligned parallel slices + tiny bridges (ZERO big copy!) */
    double wpx0 = g0->lw * g0->ctm_scale;
    if (wpx0 <= 0.0) wpx0 = 0.05;
    ir_wave_ctx wctx;
    memset(&wctx, 0, sizeof(wctx));
    wctx.slices = rc->ir_pool;
    wctx.ctm = g0->ctm;
    wctx.ctm_scale = g0->ctm_scale;
    wctx.ctm_scale2 = g0->ctm_scale * g0->ctm_scale;
    wctx.flat_tol_u = 0.04 / (g0->ctm_scale + 1e-9);
    wctx.ma = (float)g0->ctm.a; wctx.mb = (float)g0->ctm.b;
    wctx.mc = (float)g0->ctm.c; wctx.md = (float)g0->ctm.d;
    wctx.me = (float)g0->ctm.e; wctx.mf = (float)g0->ctm.f;
    wctx.W = rc->surf->w; wctx.H = rc->surf->h;
    wctx.init_fr = g0->fr; wctx.init_fg = g0->fg; wctx.init_fb = g0->fb;
    wctx.init_lw = g0->lw;
    wctx.init_sr = g0->sr; wctx.init_sg = g0->sg; wctx.init_sb = g0->sb;
    wctx.stroke_cap = g0->line_cap;
    wctx.dot_radius = (float)(0.5 * wpx0);
    wctx.allow_disk_clip = (!rc->surf->clip && rc->lt != NULL &&
                            (!pgb_clip_lt_is_active(rc->lt) || rc->sp <= rc->lt_base_sp) &&
                            (int64_t)rc->surf->w * (int64_t)rc->surf->h <= 4194304);
    wctx.allow_subpx_dot = (!rc->surf->clip);
    wctx.stroke_dot_ok = (g0->dash_len == 0 && g0->CA >= 0.999f && wpx0 <= 8.0 &&
                          (int64_t)rc->surf->w * (int64_t)rc->surf->h <= 4194304);
    wctx.has_rect_clip = (rc->surf->clip != NULL && g0->clip_is_rect);
    wctx.clip_x0 = g0->clip_x0; wctx.clip_y0 = g0->clip_y0;
    wctx.clip_x1 = g0->clip_x1; wctx.clip_y1 = g0->clip_y1;
    wctx.n_neutral_gs = rc->n_neutral_gs;
    for (int gi = 0; gi < rc->n_neutral_gs; gi++) {
        memcpy(wctx.neutral_gs[gi], rc->neutral_gs[gi], 32);
    }

    int all_cpus = pgb_num_all_cpus();
    bool use_all_cpus = (rem_total >= 524288u && all_cpus > rc->nthreads);
    int eff_threads = use_all_cpus ? all_cpus : rc->nthreads;
    int max_sl = (wctx.stroke_dot_ok && wctx.stroke_cap == 1 && rc->surf->clip != NULL)
                 ? (rc->nthreads < 16 ? rc->nthreads : 16) : IR_MAX_SLICES;
    int K_target = eff_threads * 2;
    if (K_target < 4) K_target = 4;
    if (K_target > IR_MAX_SLICES) K_target = IR_MAX_SLICES;
    if (K_target > max_sl) K_target = max_sl;
    size_t target_slice = rem_total / (size_t)K_target;
    if (target_slice < 196608u) target_slice = 196608u;

    ir_wave_item items[192];
    int n_items = 0;
    int n_slices = 0;
    int n_bridges = 0;
    uint8_t carry[4096];
    size_t carry_len = 0;
    bool plan_ok = true;

    for (int i = s0; i < m; i++) {
        const uint8_t *p = seg_p[i];
        size_t l = seg_l[i];
        if (carry_len > 0) {
            size_t lim = l < 3072 ? l : 3072;
            size_t take = ir_find_stmt_split(p, 0, lim);
            if (take > lim) take = lim;
            if (take == 0 && carry_len + l <= sizeof(carry)) {
                memcpy(carry + carry_len, p, l);
                carry_len += l;
                continue;
            }
            if (take > 0 && carry_len + take <= IR_BRIDGE_SZ && n_bridges < IR_MAX_BRIDGES && n_items < 192) {
                uint8_t *b = rc->ir_bridges + (size_t)n_bridges * IR_BRIDGE_SZ;
                n_bridges++;
                memcpy(b, carry, carry_len);
                memcpy(b + carry_len, p, take);
                items[n_items++] = (ir_wave_item){ false, ir_is_ws(p[take - 1]), 0, b, carry_len + take };
                carry_len = 0;
                p += take;
                l -= take;
                if (l == 0) continue;
            } else if (n_bridges < IR_MAX_BRIDGES && n_items + 2 <= 192) {
                uint8_t *b = rc->ir_bridges + (size_t)n_bridges * IR_BRIDGE_SZ;
                n_bridges++;
                memcpy(b, carry, carry_len);
                items[n_items++] = (ir_wave_item){ false, false, 0, b, carry_len };
                carry_len = 0;
                items[n_items++] = (ir_wave_item){ false, false, 0, p, l };
                continue;
            } else {
                plan_ok = false;
                break;
            }
        }

        if (l < 65536u || n_slices >= max_sl) {
            if (n_items >= 192) { plan_ok = false; break; }
            size_t sbody = (i + 1 < m) ? ir_find_stmt_end(p, l) : 0;
            if (sbody > 0 && (l - sbody) <= sizeof(carry)) {
                items[n_items++] = (ir_wave_item){ false, true, 0, p, sbody };
                if (l > sbody) {
                    memcpy(carry, p + sbody, l - sbody);
                    carry_len = l - sbody;
                }
            } else {
                items[n_items++] = (ir_wave_item){ false, false, 0, p, l };
            }
            continue;
        }

        size_t body_len = ir_find_stmt_end(p, l);
        size_t tail_l = (body_len > 0) ? (l - body_len) : l;
        if (body_len < 32768u || tail_l > sizeof(carry)) {
            if (n_items >= 192) { plan_ok = false; break; }
            items[n_items++] = (ir_wave_item){ false, false, 0, p, l };
            continue;
        }

        /* Subdivide body_len into sub-slices targeting target_slice bytes each */
        int rem_slots = max_sl - n_slices;
        int ns = (int)((body_len + target_slice / 2u) / target_slice);
        if (ns < 1) ns = 1;
        if (ns > rem_slots) ns = rem_slots;
        if ((size_t)ns * 65536u > body_len) ns = (int)(body_len / 65536u);
        if (ns < 1) ns = 1;

        size_t cur_off = 0;
        for (int s = 1; s < ns; s++) {
            size_t pos = (body_len * (size_t)s) / (size_t)ns;
            if (pos <= cur_off) continue;
            pos = ir_find_stmt_split(p, pos, body_len);
            if (pos > cur_off && pos < body_len) {
                if (n_slices >= max_sl || n_items >= 192) { plan_ok = false; break; }
                wctx.s_ptr[n_slices] = p + cur_off;
                wctx.s_len[n_slices] = pos - cur_off;
                items[n_items++] = (ir_wave_item){ true, true, n_slices, p + cur_off, pos - cur_off };
                n_slices++;
                cur_off = pos;
            }
        }
        if (!plan_ok) break;
        if (cur_off < body_len) {
            if (n_slices >= max_sl || n_items >= 192) { plan_ok = false; break; }
            wctx.s_ptr[n_slices] = p + cur_off;
            wctx.s_len[n_slices] = body_len - cur_off;
            items[n_items++] = (ir_wave_item){ true, true, n_slices, p + cur_off, body_len - cur_off };
            n_slices++;
        }

        if (tail_l > 0) {
            memcpy(carry, p + body_len, tail_l);
            carry_len = tail_l;
        }
    }

    if (!plan_ok || n_slices < 1) {
        for (int i = s0; i < m; i++) {
            if (seg_l[i] > 0) exec_content_bytes(rc, seg_p[i], seg_l[i], false);
        }
        return;
    }

    for (int k = 0; k < n_slices; k++) {
        ir_slice *sl = &wctx.slices[k];
        sl->ops_len = 0; sl->dots_len = 0; sl->pts_len = 0; sl->subs_len = 0;
        sl->has_dots = false; sl->dot_has_own_rgb = false; sl->dot_has_own_lw = false;
        sl->used_stroke_cap = false; sl->dot_y0 = wctx.H; sl->dot_y1 = 0;
        sl->has_end_cur = false; sl->ok = false;
        sl->read_inherited_frgb = false; sl->needs_empty_path_at_entry = false;
        sl->has_cont = false; sl->has_disk_clip = false;
    }

    /* 3. Parse & pre-reduce ALL slices across the entire wave in ONE parallel barrier! */
    if (n_slices == 1) {
        content_ir_slice_task(0, 0, &wctx);
    } else if (use_all_cpus && n_slices >= 4) {
        pgb_parallel_for_all_cpus(n_slices, content_ir_slice_task, &wctx);
    } else {
        pgb_parallel_for(n_slices, rc->nthreads, content_ir_slice_task, &wctx);
    }

    /* 4. Commit all items (parallel slices + tiny boundary bridges) in exact stream order */
    int W = rc->surf->w, H = rc->surf->h;
    size_t retained_pool_bytes = 0;
    const size_t k_max_pool_bytes = 6u * 1024u * 1024u;
    for (int ii = 0; ii < n_items; ii++) {
        if (!items[ii].is_slice) {
            exec_content_bytes(rc, items[ii].ptr, items[ii].len, items[ii].is_complete);
            continue;
        }
        int k = items[ii].slice_idx;
        ir_slice *sl = &wctx.slices[k];
        gs_state *g = &rc->stk[rc->sp];
        bool slice_lt_ok = (!pgb_clip_lt_is_active(rc->lt) || pgb_clip_lt_is_disk_mode(rc->lt));
        bool slice_clip_ok = (!rc->surf->clip && !wctx.has_rect_clip) ||
                             (rc->surf->clip && wctx.has_rect_clip && g->clip_is_rect &&
                              g->clip_x0 == wctx.clip_x0 && g->clip_y0 == wctx.clip_y0 &&
                              g->clip_x1 == wctx.clip_x1 && g->clip_y1 == wctx.clip_y1);
        bool dot_state_ok = (!sl->used_stroke_cap || g->line_cap == wctx.stroke_cap) &&
                            ((!sl->has_dots) ||
                             (g->dash_len == 0 && g->line_cap == 1 && g->CA >= 0.999f &&
                              (sl->dot_has_own_lw || g->lw == wctx.init_lw) &&
                              (sl->dot_has_own_rgb ||
                               (g->sr == wctx.init_sr && g->sg == wctx.init_sg && g->sb == wctx.init_sb))));
        bool cur_ok = sl->ok && rc->tail_len == 0 && !rc->in_text && !rc->in_array &&
                      !rc->clip_pending && slice_lt_ok && slice_clip_ok && dot_state_ok &&
                      rc->oc_hidden_depth == 0 && !g->smask &&
                      g->bm == PGB_BM_NORMAL && g->ca >= 0.999f && !g->fill_is_pat &&
                      g->text_render_mode < 4 &&
                      g->fill_cs_name[0] == '\0' && g->stroke_cs_name[0] == '\0' &&
                      memcmp(&g->ctm, &wctx.ctm, sizeof(pgb_mat)) == 0 &&
                      (!sl->has_disk_clip || (!rc->surf->clip && rc->lt != NULL &&
                                              (!pgb_clip_lt_is_active(rc->lt) || rc->sp <= rc->lt_base_sp))) &&
                      (!sl->read_inherited_frgb ||
                       (g->fr == wctx.init_fr && g->fg == wctx.init_fg && g->fb == wctx.init_fb)) &&
                      (!sl->needs_empty_path_at_entry || rc->path.subs_len == 0) &&
                      (!sl->has_cont || (rc->path.has_cur && rc->path.subs_len > 0));
        if (!cur_ok) {
            if (sl->has_dots && sl->dot_mask && sl->dot_y0 < sl->dot_y1) {
                int cy0 = sl->dot_y0 < 0 ? 0 : sl->dot_y0;
                int cy1 = sl->dot_y1 > H ? H : sl->dot_y1;
                if (cy0 < cy1) {
                    memset(sl->dot_mask + (size_t)cy0 * (size_t)W, 0,
                           (size_t)(cy1 - cy0) * (size_t)W * sizeof(uint16_t));
                }
            }
            bool ws_end = (items[ii].len > 0 && ir_is_ws(items[ii].ptr[items[ii].len - 1]));
            exec_content_bytes(rc, items[ii].ptr, items[ii].len, ws_end);
        } else {
            uint8_t *rgba = rc->surf->rgba;
            for (size_t oi = 0; oi < sl->ops_len; oi++) {
                const ir_op *op = &sl->ops[oi];
                switch (op->kind) {
                case IR_DOT_RUN: {
                    if (PGB_UNLIKELY(pgb_clip_lt_is_active(rc->lt))) materialize_lt_if_active(rc, true);
                    if (PGB_UNLIKELY(rc->stroke_len > 0 || rc->dot_active)) flush_stroke_batch(rc);
                    if (PGB_UNLIKELY(rc->bg_pending)) ensure_bg_cleared(rc);
                    const ir_dot *d = sl->dots + op->u.run.start;
                    uint32_t cnt = op->u.run.cnt;
                    for (uint32_t di = 0; di < cnt; di++) {
                        uint32_t sa = d[di].sa;
                        uint32_t inv = 255u - sa;
                        uint8_t *dp = rgba + ((size_t)d[di].iy * (size_t)W + (size_t)d[di].ix) * 4u;
                        uint32_t t0 = dp[0] * inv + 128u; dp[0] = (uint8_t)(d[di].sr + ((t0 + (t0 >> 8)) >> 8));
                        uint32_t t1 = dp[1] * inv + 128u; dp[1] = (uint8_t)(d[di].sg + ((t1 + (t1 >> 8)) >> 8));
                        uint32_t t2 = dp[2] * inv + 128u; dp[2] = (uint8_t)(d[di].sb + ((t2 + (t2 >> 8)) >> 8));
                        uint32_t t3 = dp[3] * inv + 128u; dp[3] = (uint8_t)(sa + ((t3 + (t3 >> 8)) >> 8));
                    }
                    rc->surf_is_uniform = false;
                    break;
                }
                case IR_DISK_CLIP: {
                    if (PGB_UNLIKELY(rc->stroke_len > 0 || rc->dot_active)) flush_stroke_batch(rc);
                    bool was_active = pgb_clip_lt_is_active(rc->lt);
                    bool use_overlay = !rc->surf_is_uniform || rc->sp > 0;
                    if (pgb_clip_lt_add_disk(rc->lt, op->u.disk.cx, op->u.disk.cy,
                                             op->u.disk.r_in, op->u.disk.r_out, use_overlay)) {
                        if (!was_active) rc->lt_base_sp = rc->sp;
                    }
                    break;
                }
                case IR_FULL_FILL: {
                    if (PGB_LIKELY(pgb_clip_lt_is_active(rc->lt))) {
                        pgb_clip_lt_paint_full(rc->lt, g->fr, g->fg, g->fb, g->ca, g->bm);
                    } else {
                        if (rc->stroke_len > 0 || rc->dot_active) flush_stroke_batch(rc);
                        rc->bg_pending = false;
                        uint8_t px[4] = { pgb_f2u8(g->fr), pgb_f2u8(g->fg), pgb_f2u8(g->fb), 255 };
                        uint32_t v; memcpy(&v, px, 4);
                        size_t npx = (size_t)rc->surf->w * (size_t)rc->surf->h;
                        uint32_t *p32 = (uint32_t *)rc->surf->rgba;
                        for (size_t pi = 0; pi < npx; pi++) p32[pi] = v;
                        rc->surf_is_uniform = false;
                    }
                    break;
                }
                case IR_TEXT_BLOCK: {
                    if (PGB_UNLIKELY(pgb_clip_lt_is_active(rc->lt))) materialize_lt_if_active(rc, true);
                    if (PGB_UNLIKELY(rc->stroke_len > 0 || rc->dot_active)) flush_stroke_batch(rc);
                    if (PGB_UNLIKELY(rc->bg_pending)) ensure_bg_cleared(rc);
                    exec_content_bytes(rc, items[ii].ptr + op->u.text.off, op->u.text.len, true);
                    rc->surf_is_uniform = false;
                    break;
                }
                case IR_PATH_CONT: {
                    rc->path.raw_overflow = true;
                    uint32_t cnt = op->u.path.pt_cnt;
                    if (cnt > 0) {
                        if (rc->path.pts_len + cnt > rc->path.pts_cap) {
                            pgb_path_grow_pts(&rc->path, rc->path.pts_len + cnt);
                        }
                        memcpy(rc->path.pts + rc->path.pts_len, sl->pts + op->u.path.pt_start,
                               (size_t)cnt * sizeof(pgb_pt));
                        rc->path.pts_len += cnt;
                        rc->path.subs[rc->path.subs_len - 1].count += cnt;
                        pgb_pt last = sl->pts[op->u.path.pt_start + cnt - 1];
                        rc->path.cur_x = last.x; rc->path.cur_y = last.y;
                    }
                    if (op->flags) pgb_path_close(&rc->path);
                    break;
                }
                case IR_PATH_APPEND: {
                    rc->path.raw_overflow = true;
                    uint32_t pcnt = op->u.path.pt_cnt;
                    uint32_t scnt = op->u.path.sub_cnt;
                    if (rc->path.pts_len + pcnt > rc->path.pts_cap) {
                        pgb_path_grow_pts(&rc->path, rc->path.pts_len + pcnt);
                    }
                    while (rc->path.subs_len + scnt > rc->path.subs_cap) {
                        pgb_path_grow_subs(&rc->path);
                    }
                    uint32_t dst_pbase = (uint32_t)rc->path.pts_len;
                    memcpy(rc->path.pts + dst_pbase, sl->pts + op->u.path.pt_start,
                           (size_t)pcnt * sizeof(pgb_pt));
                    rc->path.pts_len += pcnt;
                    const pgb_subpath *src_s = sl->subs + op->u.path.sub_start;
                    pgb_subpath *dst_s = rc->path.subs + rc->path.subs_len;
                    for (uint32_t si = 0; si < scnt; si++) {
                        dst_s[si].start = src_s[si].start + dst_pbase;
                        dst_s[si].count = src_s[si].count;
                        dst_s[si].closed = src_s[si].closed;
                    }
                    rc->path.subs_len += scnt;
                    if (scnt > 0) {
                        pgb_subpath ls = dst_s[scnt - 1];
                        pgb_pt sp0 = rc->path.pts[ls.start];
                        pgb_pt sp1 = rc->path.pts[ls.start + ls.count - 1];
                        rc->path.start_x = sp0.x; rc->path.start_y = sp0.y;
                        rc->path.cur_x = ls.closed ? sp0.x : sp1.x;
                        rc->path.cur_y = ls.closed ? sp0.y : sp1.y;
                        rc->path.has_cur = true;
                    }
                    break;
                }
                case IR_SET_FRGB:
                    g->fr = op->u.f3.a; g->fg = op->u.f3.b; g->fb = op->u.f3.c;
                    g->fill_is_pat = false; g->fill_cs_name[0] = '\0';
                    break;
                case IR_SET_SRGB:
                    g->sr = op->u.f3.a; g->sg = op->u.f3.b; g->sb = op->u.f3.c;
                    g->stroke_cs_name[0] = '\0';
                    break;
                case IR_SET_LW:
                    g->lw = op->u.f3.a;
                    break;
                case IR_FILL: {
                    if (PGB_UNLIKELY(pgb_clip_lt_is_active(rc->lt))) {
                        if (rc->stroke_len == 0 && !rc->dot_active &&
                            pgb_clip_lt_paint(rc->lt, &rc->path, g->ctm, g->fr, g->fg, g->fb, g->ca, g->bm)) {
                            pgb_path_reset(&rc->path);
                            break;
                        }
                        materialize_lt_if_active(rc, true);
                    }
                    if (rc->stroke_len > 0 || rc->dot_active) flush_stroke_batch(rc);
                    if (rc->bg_pending) {
                        if (path_covers_full_surface_opaque_rect(&rc->path, g->ctm, rc->surf->w, rc->surf->h)) {
                            rc->bg_pending = false;
                        } else {
                            ensure_bg_cleared(rc);
                        }
                    }
                    pgb_raster_fill(rc->surf, &rc->path, g->ctm, op->flags != 0,
                                    g->fr, g->fg, g->fb, g->ca, g->bm, g->smask, rc->nthreads);
                    rc->surf_is_uniform = false;
                    pgb_path_reset(&rc->path);
                    break;
                }
                case IR_STROKE: {
                    end_path(rc, PGB_END_S);
                    break;
                }
                }
            }
            /* Merge per-slice zero-length round-cap dot mask AFTER any preceding IR_SET_SRGB/LW! */
            if (sl->has_dots && sl->dot_mask && sl->dot_y0 < sl->dot_y1) {
                if (rc->stroke_len > 0) flush_stroke_batch(rc);
                uint8_t cr = pgb_f2u8(g->sr), cg = pgb_f2u8(g->sg), cb = pgb_f2u8(g->sb);
                if (rc->dot_active && (rc->dot_r != cr || rc->dot_g != cg || rc->dot_b != cb)) {
                    flush_dot_batch(rc);
                }
                if (!rc->dot_mask) {
                    rc->dot_mask = (uint16_t *)calloc((size_t)W * (size_t)H, sizeof(uint16_t));
                    rc->dot_y0 = H; rc->dot_y1 = 0;
                }
                if (rc->dot_mask) {
                    int cy0 = sl->dot_y0 < 0 ? 0 : sl->dot_y0;
                    int cy1 = sl->dot_y1 > H ? H : sl->dot_y1;
                    if (cy0 < cy1) {
                        rc->dot_active = true;
                        rc->dot_r = cr; rc->dot_g = cg; rc->dot_b = cb;
                        if (cy0 < rc->dot_y0) rc->dot_y0 = cy0;
                        if (cy1 > rc->dot_y1) rc->dot_y1 = cy1;
                        size_t off = (size_t)cy0 * (size_t)W;
                        size_t cnt = (size_t)(cy1 - cy0) * (size_t)W;
                        uint16_t *dst_m = rc->dot_mask + off;
                        uint16_t *src_m = sl->dot_mask + off;
                        size_t j = 0;
#if PGB_ARM64
                        uint16x8_t vz = vdupq_n_u16(0);
                        for (; j + 8 <= cnt; j += 8) {
                            uint16x8_t sv = vld1q_u16(src_m + j);
                            uint16x8_t dv = vld1q_u16(dst_m + j);
                            vst1q_u16(dst_m + j, vorrq_u16(dv, sv));
                            vst1q_u16(src_m + j, vz);
                        }
#endif
                        for (; j < cnt; j++) { dst_m[j] |= src_m[j]; src_m[j] = 0; }
                    }
                }
            }
        }
        /* Reuse wave buffers within a strict <= 12 MB total pool cap (zero per-wave realloc thrashing!) */
        size_t sl_bytes = sl->pts_cap * sizeof(pgb_pt) + sl->subs_cap * sizeof(pgb_subpath) +
                          sl->ops_cap * sizeof(ir_op) + sl->dots_cap * sizeof(ir_dot);
        if (retained_pool_bytes + sl_bytes > k_max_pool_bytes) {
            if (sl->pts_cap > 65536)  { free(sl->pts);  sl->pts  = NULL; sl->pts_cap  = 0; }
            if (sl->subs_cap > 16384) { free(sl->subs); sl->subs = NULL; sl->subs_cap = 0; }
            if (sl->ops_cap > 16384)  { free(sl->ops);  sl->ops  = NULL; sl->ops_cap  = 0; }
            if (sl->dots_cap > 65536) { free(sl->dots); sl->dots = NULL; sl->dots_cap = 0; }
            sl_bytes = sl->pts_cap * sizeof(pgb_pt) + sl->subs_cap * sizeof(pgb_subpath) +
                       sl->ops_cap * sizeof(ir_op) + sl->dots_cap * sizeof(ir_dot);
        }
        retained_pool_bytes += sl_bytes;
    }

    /* 5. Store final trailing partial statement into rc->tail (or flush if rc->tail already has data) */
    if (carry_len > 0) {
        if (rc->tail_len == 0 && carry_len < sizeof(rc->tail)) {
            memcpy(rc->tail, carry, carry_len);
            rc->tail_len = carry_len;
        } else {
            exec_content_bytes(rc, carry, carry_len, false);
        }
    }
}

static int content_stream_cb(const uint8_t *data, size_t len, uint64_t byte_offset, void *v) {
    (void)byte_offset;
    render_ctx *rc = (render_ctx *)v;
    if (len >= 131072 && rc->nthreads > 1) {
        exec_content_parallel_wave(rc, &data, &len, 1);
    } else {
        exec_content_bytes(rc, data, len, false);
    }
    return 0;
}

static int content_wave_cb(const uint8_t *const *bufs, const size_t *lens, int n_bufs, void *v) {
    render_ctx *rc = (render_ctx *)v;
    exec_content_parallel_wave(rc, bufs, lens, n_bufs);
    return 0;
}

static void run_content_stream_obj(render_ctx *rc, const pgb_obj *stm) {
    if (!stm || stm->type != PGB_OBJ_STREAM) return;
    int pred = 1;
    bool is_enc = (rc->doc->crypt && rc->doc->crypt->active);
    /* Stream directly through wave-parallel DEFLATE for large unencrypted content streams (>= 8 MB:
     * abismo 118 MB, cebolla 19 MB, ovillo), and low-RSS overlapped pipelined inflate for medium streams. */
    if (!is_enc && pgb_stream_is_flate(stm, &pred, NULL, NULL, NULL) && pred <= 1 && stm->u.stm.data_len >= 8 * 1024 * 1024) {
        if (rc->doc->fd >= 0) {
            if (rc->nthreads > 1) {
                pgb_inflate_zlib_parallel_stream_fd_wave(rc->doc->fd, stm->u.stm.data_off, stm->u.stm.data_len,
                                                         rc->nthreads, content_wave_cb, rc);
            } else {
                pgb_inflate_zlib_pipelined_fd(rc->doc->fd, stm->u.stm.data_off, stm->u.stm.data_len,
                                              content_stream_cb, rc);
            }
        } else {
            const uint8_t *raw = rc->doc->map + stm->u.stm.data_off;
            pgb_inflate_zlib_parallel_stream_wave(raw, stm->u.stm.data_len, rc->nthreads, content_wave_cb, rc);
        }
    } else if (!is_enc && pgb_stream_is_flate(stm, &pred, NULL, NULL, NULL) && pred <= 1 && stm->u.stm.data_len >= 256 * 1024 && rc->doc->fd >= 0) {
        pgb_inflate_zlib_pipelined_fd(rc->doc->fd, stm->u.stm.data_off, stm->u.stm.data_len,
                                      content_stream_cb, rc);
    } else {
        uint8_t *dec = NULL; size_t dlen = 0;
        if (pgb_decode_stream(rc->doc, stm, rc->nthreads, &dec, &dlen) == 0) {
            exec_content_bytes(rc, dec, dlen, false);
            free(dec);
        }
    }
    /* Per ISO 32000-1 §7.7.3.3, /Contents [...] streams concatenate continuously with no synthetic newline! */
}

/* ============================================================================
 * Top-level Page Render Entry Point
 * ============================================================================ */
int pgb_render_page_internal(pgb_doc *doc, int page_index, int w, int h,
                             uint32_t bg_rgba, int nthreads, uint8_t *out_rgba) {
    pgb_page_resolved pr;
    if (pgb_resolve_page(doc, page_index, &pr) != 0) return -1;

    double x0 = pr.box.x0, y0 = pr.box.y0, x1 = pr.box.x1, y1 = pr.box.y1;
    if (x1 < x0) { double t = x0; x0 = x1; x1 = t; }
    if (y1 < y0) { double t = y0; y0 = y1; y1 = t; }
    double pw = x1 - x0, ph = y1 - y0;
    if (pw <= 0.0 || ph <= 0.0) { pgb_page_resolved_free(&pr); return -1; }

    /* Compute page-to-device CTM respecting /Rotate (0, 90, 180, 270) */
    int rot = ((pr.box.rotate % 360) + 360) % 360;
    pgb_mat page_to_dev;
    if (rot == 0) {
        double sx = (double)w / pw, sy = (double)h / ph;
        page_to_dev = (pgb_mat){ sx, 0.0, 0.0, -sy, -x0 * sx, y1 * sy };
    } else if (rot == 90) {
        double sx = (double)w / ph, sy = (double)h / pw;
        page_to_dev = (pgb_mat){ 0.0, sy, sx, 0.0, -y0 * sx, -x0 * sy };
    } else if (rot == 180) {
        double sx = (double)w / pw, sy = (double)h / ph;
        page_to_dev = (pgb_mat){ -sx, 0.0, 0.0, sy, x1 * sx, -y0 * sy };
    } else { /* 270 */
        double sx = (double)w / ph, sy = (double)h / pw;
        page_to_dev = (pgb_mat){ 0.0, -sy, -sx, 0.0, y1 * sx, x1 * sy };
    }

    /* Render directly into caller's out_rgba (zero extra 45 MB allocation & memcpy at 4000px zoom!)
     * Defer bg_rgba clear on large surfaces (>= 500k px) so a full-page opaque fill skips redundant 45 MB memset! */
    pgb_surface surf = { w, h, out_rgba, NULL };
    bool defer_bg = ((size_t)w * (size_t)h >= 500000u);
    if (!defer_bg) {
        uint8_t br = (uint8_t)(bg_rgba >> 24);
        uint8_t bg = (uint8_t)(bg_rgba >> 16);
        uint8_t bb = (uint8_t)(bg_rgba >> 8);
        uint8_t ba = (uint8_t)(bg_rgba);
        size_t npx = (size_t)w * (size_t)h;
        if (br == bg && bg == bb && bb == ba) {
            memset(out_rgba, br, npx * 4u);
        } else {
            uint8_t px[4] = { br, bg, bb, ba };
            uint32_t v;
            memcpy(&v, px, 4);
            uint32_t *p32 = (uint32_t *)out_rgba;
            for (size_t i = 0; i < npx; i++) p32[i] = v;
        }
    }

    const pgb_obj *res = pr.resources ? pr.resources : pgb_dict_get(pr.page_dict, "Resources");

    render_ctx rc;
    memset(&rc, 0, sizeof(rc));
    rc.doc = doc;
    rc.surf = &surf;
    rc.resources = res;
    rc.page_to_dev = page_to_dev;
    rc.nthreads = nthreads > 0 ? nthreads : pgb_num_cpus();
    rc.bg_pending = defer_bg;
    rc.bg_rgba = bg_rgba;
    gs_init_default(&rc.stk[0], page_to_dev);
    pgb_path_init(&rc.path);
    pgb_path_init(&rc.text_clip_path);
    rc.lt = pgb_clip_lt_create(w, h, bg_rgba, rc.nthreads);
    rc.surf_is_uniform = true;

    pgb_obj *contents = pgb_dict_get(pr.page_dict, "Contents");
    bool c_owned = false;
    contents = pgb_resolve(doc, contents, &c_owned);
    if (contents) {
        if (contents->type == PGB_OBJ_STREAM) {
            run_content_stream_obj(&rc, contents);
        } else if (contents->type == PGB_OBJ_ARRAY) {
            for (size_t i = 0; i < contents->u.arr.len; i++) {
                bool s_owned = false;
                pgb_obj *stm = pgb_resolve(doc, contents->u.arr.items[i], &s_owned);
                if (stm) run_content_stream_obj(&rc, stm);
                if (s_owned) pgb_obj_free(stm);
            }
        }
        /* Flush any remaining tail tokens, lifetime clip engine, & deferred strokes! */
        exec_content_bytes(&rc, NULL, 0, true);
        materialize_lt_if_active(&rc, false);
        flush_stroke_batch(&rc);
    }
    ensure_bg_cleared(&rc);
    if (c_owned) pgb_obj_free(contents);

    /* Render visible page /Annots Normal Appearance Streams (/AP /N) per ISO 32000-1 §12.5.5 Algorithm 8.1 */
    pgb_obj *annots_raw = pgb_dict_get(pr.page_dict, "Annots");
    if (annots_raw) {
        uint8_t *saved_page_clip = surf.clip;
        surf.clip = NULL; /* Annotations render in fresh unclipped page state */
        bool an_o = false;
        pgb_obj *annots = pgb_resolve(doc, annots_raw, &an_o);
        if (annots && annots->type == PGB_OBJ_ARRAY) {
            for (size_t ai = 0; ai < annots->u.arr.len; ai++) {
                bool a_o = false;
                pgb_obj *ann = pgb_resolve(doc, annots->u.arr.items[ai], &a_o);
                if (ann && ann->type == PGB_OBJ_DICT) {
                    int64_t aflags = 0;
                    pgb_obj_as_int(pgb_dict_get(ann, "F"), &aflags);
                    /* ISO Table 165: bit 2 (2) = Hidden, bit 6 (32) = NoView */
                    pgb_obj *aoc = pgb_dict_get(ann, "OC");
                    if ((aflags & (2 | 32)) == 0 && (!aoc || !pgb_oc_dict_is_hidden(doc, aoc))) {
                        bool ro = false;
                        pgb_obj *rect = pgb_resolve(doc, pgb_dict_get(ann, "Rect"), &ro);
                        if (rect && rect->type == PGB_OBJ_ARRAY && rect->u.arr.len >= 4) {
                            double rx0 = 0, ry0 = 0, rx1 = 0, ry1 = 0;
                            pgb_obj_as_num(rect->u.arr.items[0], &rx0);
                            pgb_obj_as_num(rect->u.arr.items[1], &ry0);
                            pgb_obj_as_num(rect->u.arr.items[2], &rx1);
                            pgb_obj_as_num(rect->u.arr.items[3], &ry1);
                            if (rx1 < rx0) { double t = rx0; rx0 = rx1; rx1 = t; }
                            if (ry1 < ry0) { double t = ry0; ry0 = ry1; ry1 = t; }
                            if (rx1 - rx0 > 1e-9 && ry1 - ry0 > 1e-9) {
                                bool apo = false;
                                pgb_obj *ap = pgb_resolve(doc, pgb_dict_get(ann, "AP"), &apo);
                                if (ap && ap->type == PGB_OBJ_DICT) {
                                    pgb_obj *n_ref = pgb_dict_get(ap, "N");
                                    bool no = false;
                                    pgb_obj *n_obj = pgb_resolve(doc, n_ref, &no);
                                    bool sub_no = false;
                                    pgb_obj *ap_stm = NULL;
                                    int ap_num = 0;
                                    if (n_obj && n_obj->type == PGB_OBJ_STREAM) {
                                        ap_stm = n_obj;
                                        ap_num = (n_ref && n_ref->type == PGB_OBJ_REF) ? n_ref->u.ref.num : 0;
                                    } else if (n_obj && n_obj->type == PGB_OBJ_DICT) {
                                        bool aso = false;
                                        pgb_obj *as_obj = pgb_resolve(doc, pgb_dict_get(ann, "AS"), &aso);
                                        if (as_obj && as_obj->type == PGB_OBJ_NAME) {
                                            pgb_obj *sref = pgb_dict_get(n_obj, as_obj->u.name);
                                            ap_num = (sref && sref->type == PGB_OBJ_REF) ? sref->u.ref.num : 0;
                                            ap_stm = pgb_resolve(doc, sref, &sub_no);
                                        }
                                        if (aso) pgb_obj_free(as_obj);
                                    }
                                    if (ap_stm && ap_stm->type == PGB_OBJ_STREAM) {
                                        double bbox[4];
                                        pgb_mat fmat;
                                        parse_form_bbox_matrix(ap_stm, bbox, &fmat);
                                        double bx0 = 1e30, by0 = 1e30, bx1 = -1e30, by1 = -1e30;
                                        for (int ci = 0; ci < 4; ci++) {
                                            double cx = (ci & 1) ? bbox[2] : bbox[0];
                                            double cy = (ci & 2) ? bbox[3] : bbox[1];
                                            double tx, ty;
                                            pgb_mat_apply(fmat, cx, cy, &tx, &ty);
                                            if (tx < bx0) bx0 = tx;
                                            if (tx > bx1) bx1 = tx;
                                            if (ty < by0) by0 = ty;
                                            if (ty > by1) by1 = ty;
                                        }
                                        double abw = bx1 - bx0, abh = by1 - by0;
                                        if (abw > 1e-9 && abh > 1e-9) {
                                            double sx = (rx1 - rx0) / abw;
                                            double sy = (ry1 - ry0) / abh;
                                            pgb_mat a_mat = { sx, 0.0, 0.0, sy, rx0 - bx0 * sx, ry0 - by0 * sy };
                                            pgb_mat ann_ctm = pgb_mat_mul(a_mat, page_to_dev);
                                            render_form_xobject_ex(doc, ap_num, ap_stm, ann_ctm, &surf, NULL,
                                                                   1.0, PGB_BM_NORMAL, NULL, rc.nthreads, 0, false);
                                        }
                                    }
                                    if (sub_no) pgb_obj_free(ap_stm);
                                    if (no) pgb_obj_free(n_obj);
                                }
                                if (apo) pgb_obj_free(ap);
                            }
                        }
                        if (ro) pgb_obj_free(rect);
                    }
                }
                if (a_o) pgb_obj_free(ann);
            }
        }
        if (an_o) pgb_obj_free(annots);
        surf.clip = saved_page_clip;
    }

    free_ir_pool(&rc);
    pgb_clip_lt_free(rc.lt);
    free(rc.dot_mask);
    free(rc.stroke_batch);
    for (int i = 0; i <= rc.sp; i++) gs_cleanup(&rc.stk[i]);
    mask_ref_release(rc.clip_ref);
    clear_cached_font(&rc);
    pgb_path_free(&rc.path);
    pgb_path_free(&rc.text_clip_path);
    pgb_page_resolved_free(&pr);
    return 0;
}
