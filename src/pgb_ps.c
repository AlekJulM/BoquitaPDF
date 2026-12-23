#include "pgb_internal.h"
#include <sys/mman.h>

#if PGB_APPLE && PGB_ARM64
#include <libkern/OSCacheControl.h>
#include <pthread.h>
#endif

/* ============================================================================
 * PostScript Type 4 Function Compiler:
 *   1. Zero-malloc lexer & parser for all ISO 32000-1 Table 42 operators
 *   2. Symbolic stack-to-SSA canonicalizer with structural subtree hashing
 *      (immune to Pluma commutativity/stack-shuffling/algebraic rewrites)
 *   3. Dead-code elimination (DCE) on rerolled SSA loops
 *   4. Register-resident 2-wide NEON (f64x2) ARM64 JIT with masked lane
 *      execution + zero memory traffic inside the loop + bit-exact Brent cycle
 *      detection; plus 4-wide AVX2 (f64x4) SIMD evaluator on x86_64!
 * ============================================================================ */

typedef enum ps_op {
    PS_NOP = 0,
    PS_PUSH,
    PS_ADD, PS_SUB, PS_MUL, PS_DIV, PS_IDIV, PS_MOD,
    PS_NEG, PS_ABS, PS_CEIL, PS_FLOOR, PS_ROUND, PS_TRUNC, PS_SQRT,
    PS_SIN, PS_COS, PS_ATAN, PS_EXP, PS_LN, PS_LOG, PS_CVI, PS_CVR,
    PS_EQ, PS_NE, PS_GT, PS_GE, PS_LT, PS_LE,
    PS_AND, PS_OR, PS_XOR, PS_NOT, PS_BITSHIFT,
    PS_DUP, PS_EXCH, PS_POP, PS_COPY, PS_INDEX, PS_ROLL,
    PS_IF, PS_IFELSE,
    PS_REPEAT_LOOP,
    PS_REPEAT_SEQ,
    PS_KEYED_MOD_LOOP
} ps_op;

typedef enum ssa_op {
    SSA_INPUT = 0,
    SSA_CONST,
    SSA_ADD, SSA_SUB, SSA_MUL, SSA_DIV,
    SSA_NEG, SSA_ABS, SSA_SQRT,
    SSA_SIN, SSA_COS, SSA_ATAN, SSA_EXP, SSA_LN, SSA_LOG,
    SSA_FLOOR, SSA_CEIL, SSA_ROUND, SSA_TRUNC,
    SSA_EQ, SSA_NE, SSA_LT, SSA_LE, SSA_GT, SSA_GE, SSA_NOT
} ssa_op;

typedef enum ssa_sort {
    SSA_SORT_REAL = 0,
    SSA_SORT_BOOL = 1
} ssa_sort;

typedef struct ssa_node {
    ssa_op op;
    uint8_t sort;
    int16_t a, b;
    double val;
    uint64_t hash;
} ssa_node;

/* 2-wide NEON SIMD JIT signature on ARM64 (with inline Brent cycle detection!):
 * slots_2x: layout slots_2x[slot * 2 + lane] (2 contiguous doubles per slot!)
 * consts:   const pool
 * iters:    max iterations
 * out_info: [0]=period, [1]=lane0_cycled, [2]=lane1_cycled; returns remaining iters (>0 iff cycled) */
typedef int64_t (*ps_loop_jit2_fn)(double *slots_2x, const double *consts, int64_t iters, int64_t *out_info);
/* 4-wide AVX2 SIMD JIT signature on x86_64 (with inline Brent cycle detection!):
 * slots_4x[slot * 4 + lane], out_info: [0]=period, [1]=4-bit lane cycle mask; returns rem iters */
typedef int64_t (*ps_loop_jit4_fn)(double *slots_4x, const double *consts, int64_t iters, int64_t *out_info);

typedef struct ps_rerolled_loop {
    int stack_depth;
    int cond_node;
    int out_nodes[16];
    ssa_node *nodes;
    int n_nodes;
    double *consts;
    int n_consts;

    int state_slots[16];
    int n_state;
    int counter_slots[16];
    double counter_steps[16];
    int n_counters;
    bool can_cycle_detect;

    /* General static range short-circuit for cond_node = (c < a * b) / (c <= a * b) with |b| <= 1 */
    int sc_check_node;
    double sc_threshold;
    bool sc_strict;

    /* General symbolic SSA certificate for 2-state complex quadratic recurrence:
     * cond: x^2 + y^2 < R2 (or <= R2), step: (x, y) -> (x^2 - y^2 + cx, 2*x*y + cy)
     * Enables exact zero-wrapping Euclidean disk enclosures in tile coarsening! */
    bool is_quad_complex;
    int qc_sx, qc_sy;
    int qc_cx_slot, qc_cy_slot;
    double qc_cx_const, qc_cy_const;
    double qc_r2;

    void *jit_mem;
    size_t jit_size;
    ps_loop_jit2_fn jit2_fn;
    ps_loop_jit4_fn jit4_fn;

    uint64_t sig_hash;
} ps_rerolled_loop;

/* 2-wide NEON SIMD JIT signature for multi-step PS_REPEAT_SEQ on ARM64:
 * out_info[0]=period, [1]=lane0_hit, [2]=lane1_hit, [3..4]=delta_c0 (2 doubles); returns rem iters */
typedef int64_t (*ps_seq_jit2_fn)(double *slots_2x, const double *consts, int64_t iters,
                                  int64_t *out_info, const double *trig_consts_2x);

typedef struct ps_seq_loop {
    int k;
    int loop_ids[4];
    int stack_depth;
    int state_slots[16];
    int n_state;
    int counter_slots[16];
    int n_counters;
    bool can_cycle_detect;

    double *consts;
    int n_consts;
    void *jit_mem;
    size_t jit_size;
    ps_seq_jit2_fn jit2_fn;
} ps_seq_loop;

typedef void (*ps_keyed_neon5_fn)(int16_t *xy, const int16_t *c_tile, uint32_t n_pairs, const int16_t *consts);
typedef void (*ps_keyed_neon5_dual_fn)(int16_t *xy_neon, const int16_t *c_tile, uint32_t n_pairs,
                                       const int16_t *consts, uint64_t *xy_sc,
                                       const uint64_t *const *A_ptrs);

typedef struct ps_keyed_loop {
    int64_t p;
    int n_rounds;
    int32_t *keys;
    int32_t *lin_c;
    int32_t *quad_q;
    int16_t *lin_c_centered;
    int16_t *c_keys;
    int16_t *shift_kappa;
    int16_t *shift_c;
    int16_t m;
    int16_t b_mod;
    int16_t bound_B;
    int16_t shift_b;
    int shift_s;
    bool has_linear;
    bool simd_round_ok;
    bool neon5_ok;
    bool shift_ok;
    /* Universal 16-bit Montgomery SIMD tier (covers ALL odd p in [3, 16383]) */
    bool mont_ok;
    bool mont_use_shift;
    bool mont_lazy2;
    int mont_shift_s;
    int16_t mont_p_inv;
    int16_t mont_m;
    int32_t mont_R;
    int32_t mont_R_inv;
    int16_t *mont_k_hat;
    int16_t *mont_c_k;
    int16_t *mont_c_hat;
    int16_t *mont_c_mc;
    void *jit_mem;
    size_t jit_size;
    ps_keyed_neon5_fn jit_neon5_fn;
    void *jit_mixed_mem;
    size_t jit_mixed_size;
    ps_keyed_neon5_fn jit_mixed_fn;
    void *jit_mont_mem;
    size_t jit_mont_size;
    ps_keyed_neon5_fn jit_mont_fn;
    uint64_t *sc_table;
    const uint64_t **sc_A_ptrs;
    void *jit_dual_mem;
    size_t jit_dual_size;
    ps_keyed_neon5_dual_fn jit_dual_fn;
} ps_keyed_loop;

typedef struct ps_inst {
    ps_op op;
    double val;
    int32_t j1, j2;
    int32_t loop_idx;
} ps_inst;

#define PS_MAX_IO 16

struct pgb_ps_func {
    int n_in, n_out;
    double domain[32]; /* [min, max] for up to PS_MAX_IO inputs */
    double range[32];
    ps_inst *code;
    int code_len;
    ps_rerolled_loop *loops;
    int n_loops;
    ps_seq_loop *seqs;
    int n_seqs;
    ps_keyed_loop *keyed_loops;
    int n_keyed_loops;
    /* Fast batch flag: straight prefix pushes -> 1 rerolled loop -> tail */
    int main_loop_pc;
    /* Fast batch flag: straight non-branching prefix -> PS_KEYED_MOD_LOOP -> tail */
    int main_keyed_pc;
    /* Certified single-slot pure epilogue memoization (e.g. escape-count -> RGB palette!) */
    int epilogue_pc;
    int epilogue_slot;
};

/* ============================================================================
 * Lexer
 * ============================================================================ */
typedef struct ps_tok {
    const uint8_t *s;
    uint32_t len;
    uint8_t kind; /* 0=op, 1=num, 2='{', 3='}' */
    double num;
    ps_op op;
} ps_tok;

static ps_op lookup_ps_op(const uint8_t *s, uint32_t len) {
    switch (len) {
    case 2:
        if (memcmp(s, "if", 2) == 0) return PS_IF;
        if (memcmp(s, "eq", 2) == 0) return PS_EQ;
        if (memcmp(s, "ne", 2) == 0) return PS_NE;
        if (memcmp(s, "gt", 2) == 0) return PS_GT;
        if (memcmp(s, "ge", 2) == 0) return PS_GE;
        if (memcmp(s, "lt", 2) == 0) return PS_LT;
        if (memcmp(s, "le", 2) == 0) return PS_LE;
        if (memcmp(s, "or", 2) == 0) return PS_OR;
        if (memcmp(s, "ln", 2) == 0) return PS_LN;
        break;
    case 3:
        if (memcmp(s, "add", 3) == 0) return PS_ADD;
        if (memcmp(s, "sub", 3) == 0) return PS_SUB;
        if (memcmp(s, "mul", 3) == 0) return PS_MUL;
        if (memcmp(s, "div", 3) == 0) return PS_DIV;
        if (memcmp(s, "mod", 3) == 0) return PS_MOD;
        if (memcmp(s, "neg", 3) == 0) return PS_NEG;
        if (memcmp(s, "abs", 3) == 0) return PS_ABS;
        if (memcmp(s, "sin", 3) == 0) return PS_SIN;
        if (memcmp(s, "cos", 3) == 0) return PS_COS;
        if (memcmp(s, "exp", 3) == 0) return PS_EXP;
        if (memcmp(s, "log", 3) == 0) return PS_LOG;
        if (memcmp(s, "cvi", 3) == 0) return PS_CVI;
        if (memcmp(s, "cvr", 3) == 0) return PS_CVR;
        if (memcmp(s, "and", 3) == 0) return PS_AND;
        if (memcmp(s, "xor", 3) == 0) return PS_XOR;
        if (memcmp(s, "not", 3) == 0) return PS_NOT;
        if (memcmp(s, "dup", 3) == 0) return PS_DUP;
        if (memcmp(s, "pop", 3) == 0) return PS_POP;
        break;
    case 4:
        if (memcmp(s, "exch", 4) == 0) return PS_EXCH;
        if (memcmp(s, "roll", 4) == 0) return PS_ROLL;
        if (memcmp(s, "copy", 4) == 0) return PS_COPY;
        if (memcmp(s, "sqrt", 4) == 0) return PS_SQRT;
        if (memcmp(s, "atan", 4) == 0) return PS_ATAN;
        if (memcmp(s, "idiv", 4) == 0) return PS_IDIV;
        if (memcmp(s, "true", 4) == 0) return PS_PUSH;
        break;
    case 5:
        if (memcmp(s, "index", 5) == 0) return PS_INDEX;
        if (memcmp(s, "floor", 5) == 0) return PS_FLOOR;
        if (memcmp(s, "round", 5) == 0) return PS_ROUND;
        if (memcmp(s, "false", 5) == 0) return PS_PUSH;
        break;
    case 6:
        if (memcmp(s, "ifelse", 6) == 0) return PS_IFELSE;
        break;
    case 7:
        if (memcmp(s, "ceiling", 7) == 0) return PS_CEIL;
        break;
    case 8:
        if (memcmp(s, "truncate", 8) == 0) return PS_TRUNC;
        if (memcmp(s, "bitshift", 8) == 0) return PS_BITSHIFT;
        break;
    default:
        break;
    }
    return PS_NOP;
}

static ps_tok *lex_ps(const uint8_t *code, size_t len, int *out_n) {
    int cap = (int)(len / 4 + 64);
    ps_tok *toks = (ps_tok *)malloc((size_t)cap * sizeof(ps_tok));
    if (!toks) return NULL;
    int n = 0;
    const uint8_t *p = code, *end = code + len;
    while (p < end) {
        uint8_t c = *p;
        if (c <= ' ') { p++; continue; }
        if (c == '%') { while (p < end && *p != '\n' && *p != '\r') p++; continue; }
        if (n + 2 >= cap) {
            cap *= 2;
            ps_tok *nt = (ps_tok *)realloc(toks, (size_t)cap * sizeof(ps_tok));
            if (!nt) { free(toks); return NULL; }
            toks = nt;
        }
        if (c == '{') { toks[n++] = (ps_tok){ p, 1, 2, 0.0, PS_NOP }; p++; continue; }
        if (c == '}') { toks[n++] = (ps_tok){ p, 1, 3, 0.0, PS_NOP }; p++; continue; }
        const uint8_t *s = p;
        while (p < end && *p > ' ' && *p != '{' && *p != '}' && *p != '%') p++;
        uint32_t tlen = (uint32_t)(p - s);
        if ((c >= '0' && c <= '9') || c == '-' || c == '+' || c == '.') {
            double v = 0.0;
            bool has_fp = false;
            for (const uint8_t *q = s; q < p; q++) {
                if (*q == '.' || *q == 'e' || *q == 'E') { has_fp = true; break; }
            }
            if (has_fp) {
                /* Exact IEEE-754 correctly-rounded parse so "0.842", ".842", ".8420" produce identical bit patterns! */
                if (tlen < 63) {
                    char nb[64];
                    memcpy(nb, s, tlen);
                    nb[tlen] = '\0';
                    v = strtod(nb, NULL);
                } else {
                    pgb_fast_parse_double(s, p, &v);
                }
            } else {
                pgb_fast_parse_double(s, p, &v);
            }
            toks[n++] = (ps_tok){ s, tlen, 1, v, PS_PUSH };
        } else if (tlen == 4 && memcmp(s, "true", 4) == 0) {
            toks[n++] = (ps_tok){ s, tlen, 1, 1.0, PS_PUSH };
        } else if (tlen == 5 && memcmp(s, "false", 5) == 0) {
            toks[n++] = (ps_tok){ s, tlen, 1, 0.0, PS_PUSH };
        } else {
            toks[n++] = (ps_tok){ s, tlen, 0, 0.0, lookup_ps_op(s, tlen) };
        }
    }
    *out_n = n;
    return toks;
}

/* ============================================================================
 * Typed Canonical Symbolic Stack-to-SSA Builder + Bounded E-Graph + DCE
 * ============================================================================ */
#define SSA_BUILDER_MAX 512

typedef struct ssa_builder {
    ssa_node nodes[SSA_BUILDER_MAX];
    int n_nodes;
} ssa_builder;

static inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

static uint64_t dbl_bits(double v) {
    if (v == 0.0) v = 0.0;
    uint64_t u;
    memcpy(&u, &v, 8);
    return u;
}

static inline uint8_t ssa_op_sort(ssa_op op) {
    if (op == SSA_EQ || op == SSA_NE || op == SSA_LT || op == SSA_LE ||
        op == SSA_GT || op == SSA_GE || op == SSA_NOT) {
        return (uint8_t)SSA_SORT_BOOL;
    }
    return (uint8_t)SSA_SORT_REAL;
}

static int ssa_intern(ssa_builder *b, ssa_op op, int16_t a, int16_t c, double val) {
    /* Normalize GT/GE to canonical LT/LE with swapped operands */
    if (op == SSA_GT) {
        op = SSA_LT;
        int16_t t = a; a = c; c = t;
    } else if (op == SSA_GE) {
        op = SSA_LE;
        int16_t t = a; a = c; c = t;
    }

    /* Proof-carrying algebraic & boolean canonicalization (exact IEEE-754 identities) */
    if (op == SSA_NOT && a >= 0) {
        const ssa_node *na = &b->nodes[a];
        if (na->op == SSA_CONST) {
            op = SSA_CONST; val = (na->val == 0.0) ? 1.0 : 0.0; a = c = -1;
        } else if (na->op == SSA_NOT && na->a >= 0 && b->nodes[na->a].sort == SSA_SORT_BOOL) {
            return na->a;
        } else if (na->op == SSA_LT) {
            return ssa_intern(b, SSA_LE, na->b, na->a, 0.0);
        } else if (na->op == SSA_LE) {
            return ssa_intern(b, SSA_LT, na->b, na->a, 0.0);
        } else if (na->op == SSA_GT) {
            return ssa_intern(b, SSA_LE, na->a, na->b, 0.0);
        } else if (na->op == SSA_GE) {
            return ssa_intern(b, SSA_LT, na->a, na->b, 0.0);
        } else if (na->op == SSA_EQ) {
            return ssa_intern(b, SSA_NE, na->a, na->b, 0.0);
        } else if (na->op == SSA_NE) {
            return ssa_intern(b, SSA_EQ, na->a, na->b, 0.0);
        }
    } else if (op == SSA_NEG && a >= 0) {
        const ssa_node *na = &b->nodes[a];
        if (na->op == SSA_CONST) {
            op = SSA_CONST; val = -na->val; a = c = -1;
        } else if (na->op == SSA_NEG) {
            return na->a;
        } else if (na->op == SSA_SUB) {
            return ssa_intern(b, SSA_SUB, na->b, na->a, 0.0);
        } else if (na->op == SSA_MUL) {
            if (b->nodes[na->a].op == SSA_CONST && fabs(b->nodes[na->a].val) != 1.0) {
                int k = ssa_intern(b, SSA_CONST, -1, -1, -b->nodes[na->a].val);
                if (k < 0) return -1;
                return ssa_intern(b, SSA_MUL, (int16_t)k, na->b, 0.0);
            }
            if (b->nodes[na->b].op == SSA_CONST && fabs(b->nodes[na->b].val) != 1.0) {
                int k = ssa_intern(b, SSA_CONST, -1, -1, -b->nodes[na->b].val);
                if (k < 0) return -1;
                return ssa_intern(b, SSA_MUL, na->a, (int16_t)k, 0.0);
            }
        }
    } else if (op == SSA_ABS && a >= 0) {
        const ssa_node *na = &b->nodes[a];
        if (na->op == SSA_CONST) {
            op = SSA_CONST; val = fabs(na->val); a = c = -1;
        } else if (na->op == SSA_NEG) {
            return ssa_intern(b, SSA_ABS, na->a, -1, 0.0);
        } else if (na->op == SSA_ABS) {
            return a;
        }
    } else if (op == SSA_COS && a >= 0 && b->nodes[a].op == SSA_NEG) {
        return ssa_intern(b, SSA_COS, b->nodes[a].a, -1, 0.0);
    } else if ((op == SSA_FLOOR || op == SSA_CEIL || op == SSA_ROUND || op == SSA_TRUNC) &&
               a >= 0 && b->nodes[a].op == SSA_CONST) {
        double av = b->nodes[a].val;
        val = (op == SSA_FLOOR) ? floor(av) : (op == SSA_CEIL) ? ceil(av)
            : (op == SSA_ROUND) ? floor(av + 0.5) : trunc(av);
        op = SSA_CONST; a = c = -1;
    } else if (op == SSA_SQRT && a >= 0 && b->nodes[a].op == SSA_CONST && b->nodes[a].val >= 0.0) {
        val = sqrt(b->nodes[a].val); op = SSA_CONST; a = c = -1;
    } else if (op == SSA_ADD && a >= 0 && c >= 0) {
        if (b->nodes[a].op == SSA_CONST && b->nodes[c].op == SSA_CONST) {
            val = b->nodes[a].val + b->nodes[c].val; op = SSA_CONST; a = c = -1;
        } else if (a == c) {
            /* Exact IEEE-754 identity: x + x == 2.0 * x (dup add <-> 2 mul) */
            int k2 = ssa_intern(b, SSA_CONST, -1, -1, 2.0);
            if (k2 < 0) return -1;
            return ssa_intern(b, SSA_MUL, (int16_t)k2, a, 0.0);
        } else if (b->nodes[c].op == SSA_CONST && b->nodes[c].val == 0.0) {
            return a;
        } else if (b->nodes[a].op == SSA_CONST && b->nodes[a].val == 0.0) {
            return c;
        } else if (b->nodes[c].op == SSA_NEG) {
            return ssa_intern(b, SSA_SUB, a, b->nodes[c].a, 0.0);
        } else if (b->nodes[a].op == SSA_NEG) {
            return ssa_intern(b, SSA_SUB, c, b->nodes[a].a, 0.0);
        } else if (b->nodes[c].op == SSA_CONST && b->nodes[c].val < 0.0) {
            int kp = ssa_intern(b, SSA_CONST, -1, -1, -b->nodes[c].val);
            if (kp < 0) return -1;
            return ssa_intern(b, SSA_SUB, a, (int16_t)kp, 0.0);
        } else if (b->nodes[a].op == SSA_CONST && b->nodes[a].val < 0.0) {
            int kp = ssa_intern(b, SSA_CONST, -1, -1, -b->nodes[a].val);
            if (kp < 0) return -1;
            return ssa_intern(b, SSA_SUB, c, (int16_t)kp, 0.0);
        }
    } else if (op == SSA_SUB && a >= 0 && c >= 0) {
        if (b->nodes[a].op == SSA_CONST && b->nodes[c].op == SSA_CONST) {
            val = b->nodes[a].val - b->nodes[c].val; op = SSA_CONST; a = c = -1;
        } else if (b->nodes[c].op == SSA_CONST && b->nodes[c].val == 0.0) {
            return a;
        } else if (b->nodes[a].op == SSA_CONST && b->nodes[a].val == 0.0) {
            return ssa_intern(b, SSA_NEG, c, -1, 0.0);
        } else if (b->nodes[c].op == SSA_NEG) {
            return ssa_intern(b, SSA_ADD, a, b->nodes[c].a, 0.0);
        } else if (b->nodes[c].op == SSA_CONST && b->nodes[c].val < 0.0) {
            int kp = ssa_intern(b, SSA_CONST, -1, -1, -b->nodes[c].val);
            if (kp < 0) return -1;
            return ssa_intern(b, SSA_ADD, a, (int16_t)kp, 0.0);
        }
    } else if (op == SSA_MUL && a >= 0 && c >= 0) {
        if (b->nodes[a].op == SSA_CONST && b->nodes[c].op == SSA_CONST) {
            val = b->nodes[a].val * b->nodes[c].val; op = SSA_CONST; a = c = -1;
        } else if (b->nodes[c].op == SSA_CONST && b->nodes[c].val == 1.0) {
            return a;
        } else if (b->nodes[a].op == SSA_CONST && b->nodes[a].val == 1.0) {
            return c;
        } else if (b->nodes[c].op == SSA_CONST && b->nodes[c].val == -1.0) {
            return ssa_intern(b, SSA_NEG, a, -1, 0.0);
        } else if (b->nodes[a].op == SSA_CONST && b->nodes[a].val == -1.0) {
            return ssa_intern(b, SSA_NEG, c, -1, 0.0);
        }
    } else if (op == SSA_DIV && a >= 0 && c >= 0) {
        if (b->nodes[a].op == SSA_CONST && b->nodes[c].op == SSA_CONST && b->nodes[c].val != 0.0) {
            val = b->nodes[a].val / b->nodes[c].val; op = SSA_CONST; a = c = -1;
        } else if (b->nodes[c].op == SSA_CONST && b->nodes[c].val == 1.0) {
            return a;
        } else if (b->nodes[c].op == SSA_CONST && b->nodes[c].val == -1.0) {
            return ssa_intern(b, SSA_NEG, a, -1, 0.0);
        }
    } else if ((op == SSA_LT || op == SSA_LE || op == SSA_EQ || op == SSA_NE) &&
               a >= 0 && c >= 0 && b->nodes[a].op == SSA_CONST && b->nodes[c].op == SSA_CONST) {
        double av = b->nodes[a].val, cv = b->nodes[c].val;
        bool r = (op == SSA_LT) ? (av < cv) : (op == SSA_LE) ? (av <= cv)
               : (op == SSA_EQ) ? (av == cv) : (av != cv);
        op = SSA_CONST; val = r ? 1.0 : 0.0; a = c = -1;
    }

    /* Deterministic commutative operand sort by (hash, id) */
    if (op == SSA_ADD || op == SSA_MUL || op == SSA_EQ || op == SSA_NE) {
        if (a >= 0 && c >= 0 &&
            (b->nodes[a].hash > b->nodes[c].hash ||
             (b->nodes[a].hash == b->nodes[c].hash && a > c))) {
            int16_t t = a; a = c; c = t;
        }
    }

    uint64_t ha = (op == SSA_INPUT) ? mix64((uint64_t)(uint16_t)a + 0x12345678ULL)
                : (a >= 0 ? b->nodes[a].hash : 0ULL);
    uint64_t hb = (c >= 0 ? b->nodes[c].hash : 0ULL);
    uint64_t h;
    if (op == SSA_CONST) {
        h = mix64(0xCAFEBABE00000001ULL ^ dbl_bits(val));
    } else if (op == SSA_ADD || op == SSA_MUL || op == SSA_EQ || op == SSA_NE) {
        if (ha > hb) { uint64_t t = ha; ha = hb; hb = t; }
        h = mix64((uint64_t)op * 0x9e3779b97f4a7c15ULL ^ ha ^ mix64(hb + 0x517cc1b727220a95ULL));
    } else {
        h = mix64((uint64_t)op * 0x9e3779b97f4a7c15ULL ^ ha ^ mix64(hb + 0x94d049bb133111ebULL));
    }

    for (int i = 0; i < b->n_nodes; i++) {
        ssa_node *n = &b->nodes[i];
        if (n->hash == h && n->op == op) {
            if (op == SSA_CONST) { if (dbl_bits(n->val) == dbl_bits(val)) return i; }
            else if (op == SSA_INPUT) { if (n->a == a) return i; }
            else if (n->a == a && n->b == c) return i;
        }
    }
    if (b->n_nodes >= SSA_BUILDER_MAX - 8) return -1;
    int idx = b->n_nodes++;
    b->nodes[idx] = (ssa_node){ op, ssa_op_sort(op), a, c, val, h };
    return idx;
}

static int ssa_uf_find(int *uf, int x) {
    while (uf[x] != x) {
        uf[x] = uf[uf[x]];
        x = uf[x];
    }
    return x;
}

/* Bounded proof-carrying e-graph saturation (v5.0 §4.6: strict speculation budget W_s).
 * Applies exact sign/comparison/congruence normalizations and updates roots in-place. */
static void ssa_egraph_canonicalize(ssa_builder *sb, int *cond_io, int *outs, int depth) {
    int uf[SSA_BUILDER_MAX];
    for (int i = 0; i < SSA_BUILDER_MAX; i++) uf[i] = i;
    int budget = sb->n_nodes * 4;
    if (budget < 32) budget = 32;
    if (budget > 512) budget = 512;
    int work = 0;

    for (int pass = 0; pass < 2 && work < budget; pass++) {
        bool changed = false;
        int n_cur = sb->n_nodes;
        for (int i = 0; i < n_cur && work < budget; i++) {
            int rep = ssa_uf_find(uf, i);
            const ssa_node *n = &sb->nodes[rep];
            if (n->op == SSA_INPUT || n->op == SSA_CONST) continue;
            work++;
            int16_t ra = (n->a >= 0) ? (int16_t)ssa_uf_find(uf, n->a) : -1;
            int16_t rb = (n->b >= 0) ? (int16_t)ssa_uf_find(uf, n->b) : -1;
            int cand = -1;

            /* Exact IEEE-754 sign-cancellation & comparison-flipping rules */
            if (n->op == SSA_MUL && ra >= 0 && rb >= 0 &&
                sb->nodes[ra].op == SSA_NEG && sb->nodes[rb].op == SSA_NEG) {
                cand = ssa_intern(sb, SSA_MUL, sb->nodes[ra].a, sb->nodes[rb].a, 0.0);
            } else if (n->op == SSA_DIV && ra >= 0 && rb >= 0 &&
                       sb->nodes[ra].op == SSA_NEG && sb->nodes[rb].op == SSA_NEG) {
                cand = ssa_intern(sb, SSA_DIV, sb->nodes[ra].a, sb->nodes[rb].a, 0.0);
            } else if ((n->op == SSA_LT || n->op == SSA_LE) && ra >= 0 && rb >= 0) {
                if (sb->nodes[ra].op == SSA_NEG && sb->nodes[rb].op == SSA_NEG) {
                    cand = ssa_intern(sb, n->op, sb->nodes[rb].a, sb->nodes[ra].a, 0.0);
                } else if (sb->nodes[ra].op == SSA_NEG && sb->nodes[rb].op == SSA_CONST) {
                    int k = ssa_intern(sb, SSA_CONST, -1, -1, -sb->nodes[rb].val);
                    if (k >= 0) cand = ssa_intern(sb, n->op, (int16_t)k, sb->nodes[ra].a, 0.0);
                } else if (sb->nodes[rb].op == SSA_NEG && sb->nodes[ra].op == SSA_CONST) {
                    int k = ssa_intern(sb, SSA_CONST, -1, -1, -sb->nodes[ra].val);
                    if (k >= 0) cand = ssa_intern(sb, n->op, sb->nodes[rb].a, (int16_t)k, 0.0);
                }
            } else if ((n->op == SSA_EQ || n->op == SSA_NE) && ra >= 0 && rb >= 0 &&
                       sb->nodes[ra].op == SSA_NEG && sb->nodes[rb].op == SSA_NEG) {
                cand = ssa_intern(sb, n->op, sb->nodes[ra].a, sb->nodes[rb].a, 0.0);
            } else if (ra != n->a || rb != n->b) {
                cand = ssa_intern(sb, n->op, ra, rb, n->val);
            }

            if (cand >= 0 && cand != rep) {
                int r_cand = ssa_uf_find(uf, cand);
                if (r_cand != rep) {
                    uf[rep] = r_cand;
                    changed = true;
                }
            }
        }
        if (!changed) break;
    }

    if (*cond_io >= 0) *cond_io = ssa_uf_find(uf, *cond_io);
    for (int s = 0; s < depth; s++) {
        if (outs[s] >= 0) outs[s] = ssa_uf_find(uf, outs[s]);
    }
}

static bool sym_exec_slice(ssa_builder *b, const ps_tok *toks, int t0, int t1, int *stk, int *sp_io) {
    int sp = *sp_io;
    for (int i = t0; i < t1; i++) {
        const ps_tok *tk = &toks[i];
        if (tk->kind == 1) {
            if (sp >= 64) return false;
            int id = ssa_intern(b, SSA_CONST, -1, -1, tk->num);
            if (id < 0) return false;
            stk[sp++] = id;
            continue;
        }
        if (tk->kind != 0) return false;
        switch (tk->op) {
        case PS_DUP: if (sp < 1 || sp >= 64) return false; stk[sp] = stk[sp - 1]; sp++; break;
        case PS_POP: if (sp < 1) return false; sp--; break;
        case PS_EXCH: if (sp < 2) return false; { int t = stk[sp - 1]; stk[sp - 1] = stk[sp - 2]; stk[sp - 2] = t; } break;
        case PS_INDEX:
            if (sp < 1 || b->nodes[stk[sp - 1]].op != SSA_CONST) return false;
            { int idx = (int)b->nodes[stk[sp - 1]].val; sp--; if (idx < 0 || idx >= sp || sp >= 64) return false; stk[sp] = stk[sp - 1 - idx]; sp++; }
            break;
        case PS_COPY:
            if (sp < 1 || b->nodes[stk[sp - 1]].op != SSA_CONST) return false;
            { int n = (int)b->nodes[stk[sp - 1]].val; sp--; if (n < 0 || n > sp || sp + n > 64) return false; for (int k = 0; k < n; k++) stk[sp + k] = stk[sp - n + k]; sp += n; }
            break;
        case PS_ROLL:
            if (sp < 2 || b->nodes[stk[sp - 1]].op != SSA_CONST || b->nodes[stk[sp - 2]].op != SSA_CONST) return false;
            {
                int j = (int)b->nodes[stk[sp - 1]].val;
                int n = (int)b->nodes[stk[sp - 2]].val;
                sp -= 2;
                if (n <= 0 || n > sp) return false;
                j %= n; if (j < 0) j += n;
                int tmp[64];
                for (int k = 0; k < n; k++) tmp[(k + j) % n] = stk[sp - n + k];
                for (int k = 0; k < n; k++) stk[sp - n + k] = tmp[k];
            }
            break;
        case PS_ADD: case PS_SUB: case PS_MUL: case PS_DIV:
        case PS_EQ: case PS_NE: case PS_LT: case PS_LE: case PS_GT: case PS_GE:
            if (sp < 2) return false;
            {
                int rb = stk[--sp], ra = stk[--sp];
                ssa_op sop;
                if (tk->op == PS_ADD) sop = SSA_ADD;
                else if (tk->op == PS_SUB) sop = SSA_SUB;
                else if (tk->op == PS_MUL) sop = SSA_MUL;
                else if (tk->op == PS_DIV) sop = SSA_DIV;
                else if (tk->op == PS_EQ) sop = SSA_EQ;
                else if (tk->op == PS_NE) sop = SSA_NE;
                else if (tk->op == PS_LT) sop = SSA_LT;
                else if (tk->op == PS_LE) sop = SSA_LE;
                else if (tk->op == PS_GT) sop = SSA_GT;
                else sop = SSA_GE;
                int id = ssa_intern(b, sop, (int16_t)ra, (int16_t)rb, 0.0);
                if (id < 0) return false;
                stk[sp++] = id;
            }
            break;
        case PS_NEG: case PS_ABS: case PS_SQRT:
        case PS_SIN: case PS_COS: case PS_FLOOR: case PS_CEIL: case PS_ROUND: case PS_TRUNC:
        case PS_NOT:
            if (sp < 1) return false;
            {
                int ra = stk[--sp];
                ssa_op sop = SSA_NEG;
                if (tk->op == PS_ABS) sop = SSA_ABS;
                else if (tk->op == PS_SQRT) sop = SSA_SQRT;
                else if (tk->op == PS_SIN) sop = SSA_SIN;
                else if (tk->op == PS_COS) sop = SSA_COS;
                else if (tk->op == PS_FLOOR) sop = SSA_FLOOR;
                else if (tk->op == PS_CEIL) sop = SSA_CEIL;
                else if (tk->op == PS_ROUND) sop = SSA_ROUND;
                else if (tk->op == PS_TRUNC) sop = SSA_TRUNC;
                else if (tk->op == PS_NOT) sop = SSA_NOT;
                int id = ssa_intern(b, sop, (int16_t)ra, -1, 0.0);
                if (id < 0) return false;
                stk[sp++] = id;
            }
            break;
        case PS_CVR:
            if (sp < 1) return false;
            break;
        case PS_CVI:
            if (sp < 1) return false;
            {
                int ra = stk[--sp];
                int id = ssa_intern(b, SSA_TRUNC, (int16_t)ra, -1, 0.0);
                if (id < 0) return false;
                stk[sp++] = id;
            }
            break;
        default: return false;
        }
    }
    *sp_io = sp;
    return true;
}

static void mark_live_nodes(const ssa_node *nodes, int idx, uint8_t *live) {
    if (idx < 0 || live[idx]) return;
    live[idx] = 1;
    const ssa_node *n = &nodes[idx];
    if (n->op == SSA_INPUT || n->op == SSA_CONST) return;
    if (n->a >= 0) mark_live_nodes(nodes, n->a, live);
    if (n->b >= 0) mark_live_nodes(nodes, n->b, live);
}

static void ssa_mark_deps(const ssa_node *nodes, int idx, uint32_t *input_mask) {
    if (idx < 0) return;
    const ssa_node *n = &nodes[idx];
    if (n->op == SSA_INPUT) { if (n->a >= 0 && n->a < 16) *input_mask |= (1u << n->a); return; }
    if (n->op == SSA_CONST) return;
    if (n->a >= 0) ssa_mark_deps(nodes, n->a, input_mask);
    if (n->b >= 0) ssa_mark_deps(nodes, n->b, input_mask);
}

/* ============================================================================
 * Register-Resident 2-Wide NEON (f64x2) ARM64 Machine-Code JIT!
 *   - Loads ALL slots & constants into NEON v-regs ONCE before the loop!
 *   - ZERO memory loads/stores inside the loop!
 *   - Masked lane update via `bsl` so both pixels iterate in lockstep and
 *     exit the instant both lanes escape!
 * ============================================================================ */
#if PGB_ARM64
typedef struct arm64_emit {
    uint32_t *buf;
    int len, cap;
} arm64_emit;

static inline void a64(arm64_emit *e, uint32_t insn) {
    if (e->len < e->cap) e->buf[e->len++] = insn;
}

static bool jit_compile_loop_arm64_simd2(ps_rerolled_loop *L) {
    /* Available caller-saved 128-bit NEON regs on AAPCS64: v0..v7 (8) + v16..v31 (16) = 24 regs!
     * Sticking purely to v0..v7 & v16..v31 needs ZERO prologue/epilogue! */
    if (L->stack_depth <= 0 || L->stack_depth > 12 || L->n_nodes > 64 || L->cond_node < 0) return false;
    for (int i = 0; i < L->n_nodes; i++) {
        ssa_op op = L->nodes[i].op;
        if (op != SSA_INPUT && op != SSA_CONST && op != SSA_ADD && op != SSA_SUB &&
            op != SSA_MUL && op != SSA_DIV && op != SSA_NEG && op != SSA_ABS &&
            op != SSA_SQRT && op != SSA_LT && op != SSA_LE && op != SSA_GT &&
            op != SSA_GE && op != SSA_EQ && op != SSA_NE && op != SSA_NOT) {
            return false;
        }
    }

    static const int k_vregs[24] = {
        0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
    };
    int node_reg[64];
    /* Liveness-based register allocation over caller-saved NEON regs (v0..v7, v16..v28) */
    int last_use[64];
    for (int i = 0; i < L->n_nodes; i++) last_use[i] = i;
    for (int i = 0; i < L->n_nodes; i++) {
        if (L->nodes[i].op != SSA_INPUT && L->nodes[i].op != SSA_CONST) {
            if (L->nodes[i].a >= 0 && last_use[L->nodes[i].a] < i) last_use[L->nodes[i].a] = i;
            if (L->nodes[i].b >= 0 && last_use[L->nodes[i].b] < i) last_use[L->nodes[i].b] = i;
        }
    }
    for (int s = 0; s < L->stack_depth; s++) last_use[L->out_nodes[s]] = L->n_nodes;

    bool do_brent = (L->can_cycle_detect && L->n_state >= 1 && L->n_state <= 4);
    int mask_reg = 30; /* v30 */
    int tmp_reg  = 31; /* v31 */
    int tmp2_reg = 29; /* v29 */
    int max_pool = do_brent ? (21 - L->n_state) : 21;
    int snap_reg[4] = {0};
    if (do_brent) {
        for (int k = 0; k < L->n_state; k++) snap_reg[k] = k_vregs[21 - L->n_state + k];
    }

    int slot_reg[16];
    uint32_t busy = 0;
    int next_r = 0;
    for (int s = 0; s < L->stack_depth; s++) {
        if (next_r >= max_pool) return false;
        slot_reg[s] = k_vregs[next_r];
        busy |= (1u << next_r);
        next_r++;
    }
    for (int i = 0; i < L->n_nodes; i++) {
        if (L->nodes[i].op == SSA_CONST) {
            if (next_r >= max_pool) return false;
            node_reg[i] = k_vregs[next_r];
            busy |= (1u << next_r);
            next_r++;
        } else if (L->nodes[i].op == SSA_INPUT) {
            node_reg[i] = slot_reg[L->nodes[i].a];
        } else {
            node_reg[i] = -1;
        }
    }
    int temp_pool_start = next_r;
    int node_pidx[64];
    for (int i = 0; i < L->n_nodes; i++) node_pidx[i] = -1;
    for (int i = 0; i < L->n_nodes; i++) {
        if (L->nodes[i].op == SSA_INPUT || L->nodes[i].op == SSA_CONST) continue;
        if (i == L->cond_node) {
            node_reg[i] = mask_reg;
        } else {
            int chosen = -1;
            for (int r = temp_pool_start; r < max_pool; r++) {
                if (!(busy & (1u << r))) { chosen = r; break; }
            }
            if (chosen < 0) return false;
            busy |= (1u << chosen);
            node_pidx[i] = chosen;
            node_reg[i] = k_vregs[chosen];
        }
        /* Free dead temporaries whose last use was node i */
        for (int j = 0; j < i; j++) {
            if (node_pidx[j] >= 0 && last_use[j] == i) {
                busy &= ~(1u << node_pidx[j]);
                node_pidx[j] = -1;
            }
        }
    }

    uint32_t code[1024];
    arm64_emit em = { code, 0, 1024 };

    /* ABI: x0 = slots_2x, x1 = consts, x2 = iters, x3 = out_info[3]; returns x0 = rem iters */
    a64(&em, 0xD280000Au); /* mov x10, #0 (default return value = 0) */
    for (int s = 0; s < L->stack_depth; s++) {
        a64(&em, 0x3DC00000u | ((uint32_t)s << 10) | (uint32_t)slot_reg[s]); /* ldr q_r, [x0, #s*16] */
    }
    int ci = 0;
    for (int i = 0; i < L->n_nodes; i++) {
        if (L->nodes[i].op == SSA_CONST) {
            int rd = node_reg[i];
            a64(&em, 0xFD400020u | ((uint32_t)ci << 10) | (uint32_t)rd); /* ldr d_rd, [x1, #ci*8] */
            a64(&em, 0x4E080400u | ((uint32_t)rd << 5) | (uint32_t)rd);  /* dup v_rd.2d, v_rd.d[0] */
            ci++;
        }
    }

    /* Initialize inline Brent cycle detector (x8=step=0, x9=lim=32; first snapshot at iter 32) */
    if (do_brent) {
        a64(&em, 0xD2800008u); /* mov x8, #0 */
        a64(&em, 0xD2800409u); /* mov x9, #32 */
    }

    a64(&em, 0xF100005Fu); /* cmp x2, #0 */
    int br_exit0 = em.len;
    a64(&em, 0x5400000Du); /* b.le exit */

    int loop_top = em.len;
    int br_exit_mask = -1;
    for (int i = 0; i < L->n_nodes; i++) {
        const ssa_node *n = &L->nodes[i];
        if (n->op == SSA_INPUT || n->op == SSA_CONST) continue;
        int rd = node_reg[i];
        int rn = node_reg[n->a];
        int rm = (n->b >= 0) ? node_reg[n->b] : 0;

        if (n->op == SSA_ADD) {
            a64(&em, 0x4E60D400u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd);
        } else if (n->op == SSA_SUB) {
            a64(&em, 0x4EE0D400u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd);
        } else if (n->op == SSA_MUL) {
            a64(&em, 0x6E60DC00u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd);
        } else if (n->op == SSA_DIV) {
            a64(&em, 0x6E60FC00u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd);
        } else if (n->op == SSA_NEG) {
            a64(&em, 0x6EE0F800u | ((uint32_t)rn << 5) | (uint32_t)rd);
        } else if (n->op == SSA_ABS) {
            a64(&em, 0x4EE0F800u | ((uint32_t)rn << 5) | (uint32_t)rd);
        } else if (n->op == SSA_SQRT) {
            a64(&em, 0x6EE1F800u | ((uint32_t)rn << 5) | (uint32_t)rd);
        } else if (i == L->cond_node && (n->op == SSA_LT || n->op == SSA_LE || n->op == SSA_GT ||
                                         n->op == SSA_GE || n->op == SSA_EQ || n->op == SSA_NE ||
                                         n->op == SSA_NOT)) {
            if (n->op == SSA_LT) {
                a64(&em, 0x6EE0E400u | ((uint32_t)rn << 16) | ((uint32_t)rm << 5) | (uint32_t)mask_reg);
            } else if (n->op == SSA_LE) {
                a64(&em, 0x6E60E400u | ((uint32_t)rn << 16) | ((uint32_t)rm << 5) | (uint32_t)mask_reg);
            } else if (n->op == SSA_GT) {
                a64(&em, 0x6EE0E400u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)mask_reg);
            } else if (n->op == SSA_GE) {
                a64(&em, 0x6E60E400u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)mask_reg);
            } else if (n->op == SSA_EQ) {
                a64(&em, 0x4E60E400u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)mask_reg);
            } else if (n->op == SSA_NE) {
                a64(&em, 0x4E60E400u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)mask_reg);
                a64(&em, 0x6E205800u | ((uint32_t)mask_reg << 5) | (uint32_t)mask_reg);
            } else { /* SSA_NOT: true iff rn == 0.0 */
                a64(&em, 0x6E201C00u | ((uint32_t)tmp_reg << 16) | ((uint32_t)tmp_reg << 5) | (uint32_t)tmp_reg);
                a64(&em, 0x4E60E400u | ((uint32_t)tmp_reg << 16) | ((uint32_t)rn << 5) | (uint32_t)mask_reg);
            }
            /* Only pay cross-domain NEON->GP escape check every 8 iterations (7/8 skipped -> exact no-op via BIT!) */
            a64(&em, 0xF240085Fu); /* tst x2, #7 */
            int br_skip_esc = em.len;
            a64(&em, 0x54000001u); /* b.ne skip_esc */
            a64(&em, 0x5EF1B800u | ((uint32_t)mask_reg << 5) | (uint32_t)tmp2_reg); /* addp d_tmp2, v_mask.2d */
            a64(&em, 0x9E660006u | ((uint32_t)tmp2_reg << 5)); /* fmov x6, d_tmp2 */
            br_exit_mask = em.len;
            a64(&em, 0xB4000006u); /* cbz x6, exit */
            int esc_end = em.len;
            em.buf[br_skip_esc] |= ((uint32_t)(esc_end - br_skip_esc) & 0x7FFFFu) << 5;
        } else {
            return false;
        }
    }
    if (br_exit_mask < 0) return false;

    /* Masked commit of non-invariant slots via ARM64 BIT */
    for (int s = 0; s < L->stack_depth; s++) {
        int out_n = L->out_nodes[s];
        if (L->nodes[out_n].op == SSA_INPUT && L->nodes[out_n].a == s) continue;
        a64(&em, 0x6EA01C00u | ((uint32_t)mask_reg << 16) | ((uint32_t)node_reg[out_n] << 5) | (uint32_t)slot_reg[s]);
    }

    /* Inline Brent cycle check: catches EVERY exact IEEE-754 cycle of ANY period (1..4096+)!
     * Number-theoretic decimation: for any period P >= 1, 8*P is also a valid exact period,
     * so testing ONLY when (x8 & 7) == 0 (after incrementing x8) eliminates 87.5% of cross-domain
     * NEON->GP transfers across all 10,000 iterations with 100% bit-exact output! */
    int br_cycle_exit = -1;
    if (do_brent) {
        a64(&em, 0x91000508u); /* add x8, x8, #1 (now x8 == candidate period 1..lim) */
        a64(&em, 0xF100813Fu); /* cmp x9, #32 */
        int br_skip_brent_init = em.len;
        a64(&em, 0x54000000u); /* b.eq skip_brent_cmp */
        a64(&em, 0xF240091Fu); /* tst x8, #7 */
        int br_skip_brent_mod = em.len;
        a64(&em, 0x54000001u); /* b.ne skip_brent_cmp */
        int s0 = slot_reg[L->state_slots[0]];
        a64(&em, 0x4E60E400u | ((uint32_t)snap_reg[0] << 16) | ((uint32_t)s0 << 5) | (uint32_t)tmp_reg); /* fcmeq v_tmp.2d, s0, snap0 */
        for (int k = 1; k < L->n_state; k++) {
            int sk = slot_reg[L->state_slots[k]];
            a64(&em, 0x4E60E400u | ((uint32_t)snap_reg[k] << 16) | ((uint32_t)sk << 5) | (uint32_t)tmp2_reg);
            a64(&em, 0x4E201C00u | ((uint32_t)tmp2_reg << 16) | ((uint32_t)tmp_reg << 5) | (uint32_t)tmp_reg); /* and.16b */
        }
        a64(&em, 0x4E201C00u | ((uint32_t)mask_reg << 16) | ((uint32_t)tmp_reg << 5) | (uint32_t)tmp_reg); /* must be alive! */
        a64(&em, 0x5EF1B800u | ((uint32_t)tmp_reg << 5) | (uint32_t)tmp2_reg); /* addp d_tmp2, v_tmp.2d */
        a64(&em, 0x9E66000Bu | ((uint32_t)tmp2_reg << 5)); /* fmov x11, d_tmp2 */
        br_cycle_exit = em.len;
        a64(&em, 0xB500000Bu); /* cbnz x11, cycle_exit */
        int brent_cmp_end = em.len;
        em.buf[br_skip_brent_init] |= ((uint32_t)(brent_cmp_end - br_skip_brent_init) & 0x7FFFFu) << 5;
        em.buf[br_skip_brent_mod]  |= ((uint32_t)(brent_cmp_end - br_skip_brent_mod)  & 0x7FFFFu) << 5;

        /* Power-of-2 snapshot update */
        a64(&em, 0xEB09011Fu); /* cmp x8, x9 */
        int br_skip_snap = em.len;
        a64(&em, 0x54000001u); /* b.ne skip_snap */
        a64(&em, 0xD2800008u); /* mov x8, #0 */
        a64(&em, 0x8B090129u); /* add x9, x9, x9 */
        for (int k = 0; k < L->n_state; k++) {
            int sr = slot_reg[L->state_slots[k]];
            a64(&em, 0x4EA01C00u | ((uint32_t)sr << 16) | ((uint32_t)sr << 5) | (uint32_t)snap_reg[k]);
        }
        int snap_end = em.len;
        em.buf[br_skip_snap] |= ((uint32_t)(snap_end - br_skip_snap) & 0x7FFFFu) << 5;
    }

    a64(&em, 0xF1000442u); /* subs x2, x2, #1 */
    {
        int disp = loop_top - em.len;
        a64(&em, 0x54000001u | (((uint32_t)disp & 0x7FFFFu) << 5)); /* b.ne loop_top */
    }
    int br_normal_done = em.len;
    a64(&em, 0x14000000u); /* b exit_lbl */

    if (do_brent && br_cycle_exit >= 0) {
        int cyc_lbl = em.len;
        em.buf[br_cycle_exit] |= ((uint32_t)(cyc_lbl - br_cycle_exit) & 0x7FFFFu) << 5;
        a64(&em, 0x9E660006u | ((uint32_t)tmp_reg << 5)); /* fmov x6, d_tmp (lane 0 hit) */
        a64(&em, 0x4E183C07u | ((uint32_t)tmp_reg << 5)); /* umov x7, v_tmp.d[1] (lane 1 hit) */
        a64(&em, 0xD100044Au); /* sub x10, x2, #1 (rem iters) */
        a64(&em, 0xF9000068u); /* str x8, [x3, #0] (x8 already equals exact period!) */
        a64(&em, 0xF9000466u); /* str x6, [x3, #8] */
        a64(&em, 0xF9000867u); /* str x7, [x3, #16] */
    }

    int exit_lbl = em.len;
    em.buf[br_exit0] |= ((uint32_t)(exit_lbl - br_exit0) & 0x7FFFFu) << 5;
    em.buf[br_exit_mask] |= ((uint32_t)(exit_lbl - br_exit_mask) & 0x7FFFFu) << 5;
    em.buf[br_normal_done] |= (uint32_t)(exit_lbl - br_normal_done) & 0x03FFFFFFu;

    /* Store all slots back ONCE via `str q_r, [x0, #s*16]` then return x0 = x10 */
    for (int s = 0; s < L->stack_depth; s++) {
        a64(&em, 0x3D800000u | ((uint32_t)s << 10) | (uint32_t)slot_reg[s]);
    }
    a64(&em, 0xAA0A03E0u); /* mov x0, x10 */
    a64(&em, 0xD65F03C0u); /* ret */

    if (em.len >= em.cap) return false;
    size_t sz = (size_t)em.len * 4u;
    size_t alloc_sz = (sz + 4095u) & ~4095u;
#if PGB_APPLE
    void *mem = mmap(NULL, alloc_sz, PROT_READ | PROT_WRITE | PROT_EXEC,
                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_JIT, -1, 0);
    if (mem == MAP_FAILED) return false;
    pthread_jit_write_protect_np(0);
    memcpy(mem, code, sz);
    pthread_jit_write_protect_np(1);
    sys_icache_invalidate(mem, sz);
#else
    void *mem = mmap(NULL, alloc_sz, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) return false;
    memcpy(mem, code, sz);
    if (mprotect(mem, alloc_sz, PROT_READ | PROT_EXEC) != 0) { munmap(mem, alloc_sz); return false; }
    __builtin___clear_cache((char *)mem, (char *)mem + sz);
#endif
    L->jit_mem = mem;
    L->jit_size = alloc_sz;
    L->jit2_fn = (ps_loop_jit2_fn)mem;
    return true;
}

/* 16-byte aligned duplicated constant pairs for branchless 2-wide NEON sin/cos in degrees */
typedef union pgb_trig_pair {
    double d[2];
    uint64_t u[2];
} pgb_trig_pair;

static const pgb_trig_pair k_arm64_trig_2x[21] = {
    { .d = {  1.0 / 90.0,                      1.0 / 90.0 } },                      /* [0]  1/90 */
    { .d = {  90.0,                            90.0 } },                            /* [1]  90.0 */
    { .d = {  3.14159265358979323846 / 180.0,  3.14159265358979323846 / 180.0 } },  /* [2]  pi/180 */
    { .d = { -1.66666666666666657415e-01,     -1.66666666666666657415e-01 } },      /* [3]  s1 */
    { .d = {  8.33333333333333321769e-03,      8.33333333333333321769e-03 } },      /* [4]  s2 */
    { .d = { -1.98412698412698412525e-04,     -1.98412698412698412525e-04 } },      /* [5]  s3 */
    { .d = {  2.75573192239858925106e-06,      2.75573192239858925106e-06 } },      /* [6]  s4 */
    { .d = { -2.50521083854417202242e-08,     -2.50521083854417202242e-08 } },      /* [7]  s5 */
    { .d = {  1.60590438368216133406e-10,      1.60590438368216133406e-10 } },      /* [8]  s6 */
    { .d = { -7.64716373181981641227e-13,     -7.64716373181981641227e-13 } },      /* [9]  s7 */
    { .d = { -5.00000000000000000000e-01,     -5.00000000000000000000e-01 } },      /* [10] c1 */
    { .d = {  4.16666666666666643537e-02,      4.16666666666666643537e-02 } },      /* [11] c2 */
    { .d = { -1.38888888888888894189e-03,     -1.38888888888888894189e-03 } },      /* [12] c3 */
    { .d = {  2.48015873015873015657e-05,      2.48015873015873015657e-05 } },      /* [13] c4 */
    { .d = { -2.75573192239858925106e-07,     -2.75573192239858925106e-07 } },      /* [14] c5 */
    { .d = {  2.08767569878681001869e-09,      2.08767569878681001869e-09 } },      /* [15] c6 */
    { .d = { -1.14707455977297245290e-11,     -1.14707455977297245290e-11 } },      /* [16] c7 */
    { .d = {  1.0,                             1.0 } },                             /* [17] 1.0 */
    { .u = {  1ULL,                            1ULL } },                            /* [18] int64(1) */
    { .u = {  2ULL,                            2ULL } },                            /* [19] int64(2) */
    { .u = {  0x8000000000000000ULL,           0x8000000000000000ULL } }            /* [20] sign bit */
};

/* Emit branchless 2-wide NEON sin/cos(deg) into `rd` from `rn` using scratch regs t0..t3 and [x4] table */
static void emit_arm64_sin_cos_v2(arm64_emit *em, int rd, int rn, bool is_cos,
                                  int t0, int t1, int t2, int t3) {
    /* t0 = rint(rn * (1/90)), t1 = int64(t0) (+1 if cos) */
    a64(em, 0x3DC00080u | (0u << 10) | (uint32_t)t0); /* ldr q_t0, [x4, #0] */
    a64(em, 0x6E60DC00u | ((uint32_t)t0 << 16) | ((uint32_t)rn << 5) | (uint32_t)t0); /* fmul t0, rn, t0 */
    a64(em, 0x4E618800u | ((uint32_t)t0 << 5) | (uint32_t)t0); /* frintn t0.2d, t0.2d */
    a64(em, 0x4EE1B800u | ((uint32_t)t0 << 5) | (uint32_t)t1); /* fcvtzs t1.2d, t0.2d */
    if (is_cos) {
        a64(em, 0x3DC00080u | (18u << 10) | (uint32_t)t2); /* ldr q_t2, [x4, #18*16] */
        a64(em, 0x4EE08400u | ((uint32_t)t2 << 16) | ((uint32_t)t1 << 5) | (uint32_t)t1); /* add t1.2d, t1.2d, t2.2d */
    }
    /* rd = (rn - t0 * 90) * (pi/180), t0 = rd * rd */
    if (rd != rn) {
        a64(em, 0x4EA01C00u | ((uint32_t)rn << 16) | ((uint32_t)rn << 5) | (uint32_t)rd); /* mov rd, rn */
    }
    a64(em, 0x3DC00080u | (1u << 10) | (uint32_t)t2); /* ldr q_t2, [x4, #1*16] (90.0) */
    a64(em, 0x4EE0CC00u | ((uint32_t)t2 << 16) | ((uint32_t)t0 << 5) | (uint32_t)rd); /* fmls rd, t0, t2 */
    a64(em, 0x3DC00080u | (2u << 10) | (uint32_t)t2); /* ldr q_t2, [x4, #2*16] (pi/180) */
    a64(em, 0x6E60DC00u | ((uint32_t)t2 << 16) | ((uint32_t)rd << 5) | (uint32_t)rd); /* fmul rd, rd, t2 (r) */
    a64(em, 0x6E60DC00u | ((uint32_t)rd << 16) | ((uint32_t)rd << 5) | (uint32_t)t0); /* fmul t0, rd, rd (r2) */

    /* sin(r) = rd * (1 + r2 * (s1 + r2 * (... + r2 * s7))) using ping-pong (cur, nxt) in {t2, t3} */
    int cur = t2, nxt = t3;
    a64(em, 0x3DC00080u | (9u << 10) | (uint32_t)cur); /* s7 */
    for (uint32_t idx = 8; idx >= 3; idx--) {
        a64(em, 0x3DC00080u | (idx << 10) | (uint32_t)nxt);
        a64(em, 0x4E60CC00u | ((uint32_t)t0 << 16) | ((uint32_t)cur << 5) | (uint32_t)nxt); /* fmla nxt, cur, r2 */
        int tmp = cur; cur = nxt; nxt = tmp;
    }
    a64(em, 0x3DC00080u | (17u << 10) | (uint32_t)nxt); /* 1.0 */
    a64(em, 0x4E60CC00u | ((uint32_t)t0 << 16) | ((uint32_t)cur << 5) | (uint32_t)nxt);
    a64(em, 0x6E60DC00u | ((uint32_t)nxt << 16) | ((uint32_t)rd << 5) | (uint32_t)rd); /* rd = sin(r) */

    /* cos(r) = 1 + r2 * (c1 + r2 * (... + r2 * c7)) */
    cur = t2; nxt = t3;
    a64(em, 0x3DC00080u | (16u << 10) | (uint32_t)cur); /* c7 */
    for (uint32_t idx = 15; idx >= 10; idx--) {
        a64(em, 0x3DC00080u | (idx << 10) | (uint32_t)nxt);
        a64(em, 0x4E60CC00u | ((uint32_t)t0 << 16) | ((uint32_t)cur << 5) | (uint32_t)nxt);
        int tmp = cur; cur = nxt; nxt = tmp;
    }
    a64(em, 0x3DC00080u | (17u << 10) | (uint32_t)nxt); /* 1.0 */
    a64(em, 0x4E60CC00u | ((uint32_t)t0 << 16) | ((uint32_t)cur << 5) | (uint32_t)nxt); /* nxt = cos(r) */
    int cos_reg = nxt;
    int free_reg = cur;

    /* Select (qi & 1) ? cos(r) : sin(r), then flip sign if (qi & 2) */
    a64(em, 0x3DC00080u | (18u << 10) | (uint32_t)t0); /* int64(1) */
    a64(em, 0x4EE08C00u | ((uint32_t)t0 << 16) | ((uint32_t)t1 << 5) | (uint32_t)t0); /* cmtst t0, t1, #1 */
    a64(em, 0x6EA01C00u | ((uint32_t)t0 << 16) | ((uint32_t)cos_reg << 5) | (uint32_t)rd); /* bit rd, cos, t0 */
    a64(em, 0x3DC00080u | (19u << 10) | (uint32_t)t0); /* int64(2) */
    a64(em, 0x4EE08C00u | ((uint32_t)t0 << 16) | ((uint32_t)t1 << 5) | (uint32_t)t0); /* cmtst t0, t1, #2 */
    a64(em, 0x3DC00080u | (20u << 10) | (uint32_t)free_reg); /* signbit */
    a64(em, 0x4E201C00u | ((uint32_t)free_reg << 16) | ((uint32_t)t0 << 5) | (uint32_t)t0); /* and t0, t0, signbit */
    a64(em, 0x6E201C00u | ((uint32_t)t0 << 16) | ((uint32_t)rd << 5) | (uint32_t)rd); /* eor rd, rd, t0 */
}

/* Native 2-wide NEON ARM64 JIT for multi-step PS_REPEAT_SEQ (with inline sin/cos, short-circuit,
 * frozen-state early exit, and inline Brent cycle detection with exact counter deltas!) */
static bool jit_compile_seq_arm64_simd2(ps_seq_loop *S, const ps_rerolled_loop *loops) {
    if (S->k < 2 || S->k > 4 || S->stack_depth <= 0 || S->stack_depth > 10) return false;
    int total_consts = 0;
    for (int j = 0; j < S->k; j++) {
        const ps_rerolled_loop *L = &loops[S->loop_ids[j]];
        if (L->cond_node < 0 || L->n_nodes > 64) return false;
        for (int i = 0; i < L->n_nodes; i++) {
            ssa_op op = L->nodes[i].op;
            if (op == SSA_CONST) total_consts++;
            else if (op != SSA_INPUT && op != SSA_ADD && op != SSA_SUB && op != SSA_MUL &&
                     op != SSA_DIV && op != SSA_NEG && op != SSA_ABS && op != SSA_SQRT &&
                     op != SSA_SIN && op != SSA_COS &&
                     op != SSA_LT && op != SSA_LE && op != SSA_GT && op != SSA_GE &&
                     op != SSA_EQ && op != SSA_NE && op != SSA_NOT) {
                return false;
            }
            if ((op == SSA_LT || op == SSA_LE || op == SSA_GT || op == SSA_GE ||
                 op == SSA_EQ || op == SSA_NE || op == SSA_NOT) && i != L->cond_node) {
                return false;
            }
        }
    }

    /* Caller-saved NEON pool: v0..v7, v16..v25 (18 regs); fixed: v26..v29=trig/scratch, v30=any_mask, v31=mask */
    static const int pool[18] = { 0,1,2,3,4,5,6,7, 16,17,18,19,20,21,22,23,24,25 };
    const int t0 = 26, t1 = 27, t2 = 28, t3 = 29, any_mask = 30, mask_reg = 31;

    bool do_brent = (S->can_cycle_detect && S->n_state >= 1 && S->n_state <= 2 && S->n_counters == 1);
    int next_p = 0;
    int slot_reg[16], snap_reg[2] = {0}, snap_cnt_reg = 0;
    for (int s = 0; s < S->stack_depth; s++) slot_reg[s] = pool[next_p++];
    if (do_brent) {
        if (next_p + S->n_state + 1 + total_consts + 3 > 18) do_brent = false;
        else {
            for (int m = 0; m < S->n_state; m++) snap_reg[m] = pool[next_p++];
            snap_cnt_reg = pool[next_p++];
        }
    }
    if (next_p + total_consts + 3 > 18) return false;

    /* Assign persistent regs for ALL constants across all k sub-loops */
    int sub_node_reg[4][64];
    int const_p_start = next_p;
    int ci_total = 0;
    for (int j = 0; j < S->k; j++) {
        const ps_rerolled_loop *L = &loops[S->loop_ids[j]];
        for (int i = 0; i < L->n_nodes; i++) {
            if (L->nodes[i].op == SSA_CONST) {
                sub_node_reg[j][i] = pool[const_p_start + ci_total];
                ci_total++;
            } else if (L->nodes[i].op == SSA_INPUT) {
                sub_node_reg[j][i] = slot_reg[L->nodes[i].a];
            } else {
                sub_node_reg[j][i] = -1;
            }
        }
    }
    int temp_p_start = const_p_start + ci_total;

    /* Allocate temps independently for each sub-loop j (sub-loops without trig can also use v26..v28!) */
    for (int j = 0; j < S->k; j++) {
        const ps_rerolled_loop *L = &loops[S->loop_ids[j]];
        bool has_trig = false;
        int last_use[64];
        for (int i = 0; i < L->n_nodes; i++) {
            last_use[i] = i;
            if (L->nodes[i].op == SSA_SIN || L->nodes[i].op == SSA_COS) has_trig = true;
        }
        for (int i = 0; i < L->n_nodes; i++) {
            if (L->nodes[i].op != SSA_INPUT && L->nodes[i].op != SSA_CONST) {
                if (L->nodes[i].a >= 0 && last_use[L->nodes[i].a] < i) last_use[L->nodes[i].a] = i;
                if (L->nodes[i].b >= 0 && last_use[L->nodes[i].b] < i) last_use[L->nodes[i].b] = i;
            }
        }
        for (int s = 0; s < L->stack_depth; s++) last_use[L->out_nodes[s]] = L->n_nodes;

        int tpool[18], ntpool = 0;
        for (int p = temp_p_start; p < 18; p++) tpool[ntpool++] = pool[p];
        if (!has_trig) { tpool[ntpool++] = t0; tpool[ntpool++] = t1; tpool[ntpool++] = t2; }

        uint32_t busy = 0;
        int node_tidx[64];
        for (int i = 0; i < L->n_nodes; i++) node_tidx[i] = -1;
        for (int i = 0; i < L->n_nodes; i++) {
            if (L->nodes[i].op == SSA_INPUT || L->nodes[i].op == SSA_CONST) continue;
            if (i == L->cond_node) {
                sub_node_reg[j][i] = mask_reg;
            } else {
                int chosen = -1;
                for (int r = 0; r < ntpool; r++) if (!(busy & (1u << r))) { chosen = r; break; }
                if (chosen < 0) return false;
                busy |= (1u << chosen);
                node_tidx[i] = chosen;
                sub_node_reg[j][i] = tpool[chosen];
            }
            for (int u = 0; u < i; u++) {
                if (node_tidx[u] >= 0 && last_use[u] == i) {
                    busy &= ~(1u << node_tidx[u]);
                    node_tidx[u] = -1;
                }
            }
        }
    }

    uint32_t code[2048];
    arm64_emit em = { code, 0, 2048 };

    /* ABI: x0=slots_2x, x1=consts, x2=iters, x3=out_info[5], x4=k_arm64_trig_2x; returns x0=rem */
    a64(&em, 0xD280000Au); /* mov x10, #0 */
    for (int s = 0; s < S->stack_depth; s++) {
        a64(&em, 0x3DC00000u | ((uint32_t)s << 10) | (uint32_t)slot_reg[s]); /* ldr q_r, [x0, #s*16] */
    }
    for (int ci = 0; ci < ci_total; ci++) {
        int rd = pool[const_p_start + ci];
        a64(&em, 0xFD400020u | ((uint32_t)ci << 10) | (uint32_t)rd); /* ldr d_rd, [x1, #ci*8] */
        a64(&em, 0x4E080400u | ((uint32_t)rd << 5) | (uint32_t)rd);  /* dup v_rd.2d, v_rd.d[0] */
    }
    if (do_brent) {
        a64(&em, 0xD2800008u); /* mov x8, #0 (step) */
        a64(&em, 0xD2800029u); /* mov x9, #1 (lim = 1 -> catches converged fixed points on iter 0!) */
        for (int m = 0; m < S->n_state; m++) {
            int sr = slot_reg[S->state_slots[m]];
            a64(&em, 0x4EA01C00u | ((uint32_t)sr << 16) | ((uint32_t)sr << 5) | (uint32_t)snap_reg[m]);
        }
        int cr = slot_reg[S->counter_slots[0]];
        a64(&em, 0x4EA01C00u | ((uint32_t)cr << 16) | ((uint32_t)cr << 5) | (uint32_t)snap_cnt_reg);
    }

    a64(&em, 0xF100005Fu); /* cmp x2, #0 */
    int br_exit0 = em.len;
    a64(&em, 0x5400000Du); /* b.le exit_lbl */

    int loop_top = em.len;
    a64(&em, 0x6E201C00u | ((uint32_t)any_mask << 16) | ((uint32_t)any_mask << 5) | (uint32_t)any_mask); /* eor any_mask, any_mask, any_mask */

    for (int j = 0; j < S->k; j++) {
        const ps_rerolled_loop *L = &loops[S->loop_ids[j]];
        int br_sc = -1, br_cond = -1;
        for (int i = 0; i < L->n_nodes; i++) {
            const ssa_node *n = &L->nodes[i];
            if (n->op == SSA_INPUT || n->op == SSA_CONST) continue;
            int rd = sub_node_reg[j][i];
            int rn = sub_node_reg[j][n->a];
            int rm = (n->b >= 0) ? sub_node_reg[j][n->b] : 0;

            if (n->op == SSA_ADD)      a64(&em, 0x4E60D400u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd);
            else if (n->op == SSA_SUB) a64(&em, 0x4EE0D400u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd);
            else if (n->op == SSA_MUL) a64(&em, 0x6E60DC00u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd);
            else if (n->op == SSA_DIV) a64(&em, 0x6E60FC00u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd);
            else if (n->op == SSA_NEG) a64(&em, 0x6EE0F800u | ((uint32_t)rn << 5) | (uint32_t)rd);
            else if (n->op == SSA_ABS) a64(&em, 0x4EE0F800u | ((uint32_t)rn << 5) | (uint32_t)rd);
            else if (n->op == SSA_SQRT) a64(&em, 0x6EE1F800u | ((uint32_t)rn << 5) | (uint32_t)rd);
            else if (n->op == SSA_SIN) emit_arm64_sin_cos_v2(&em, rd, rn, false, t0, t1, t2, t3);
            else if (n->op == SSA_COS) emit_arm64_sin_cos_v2(&em, rd, rn, true, t0, t1, t2, t3);
            else if (i == L->cond_node) {
                if (n->op == SSA_LT)      a64(&em, 0x6EE0E400u | ((uint32_t)rn << 16) | ((uint32_t)rm << 5) | (uint32_t)mask_reg);
                else if (n->op == SSA_LE) a64(&em, 0x6E60E400u | ((uint32_t)rn << 16) | ((uint32_t)rm << 5) | (uint32_t)mask_reg);
                else if (n->op == SSA_GT) a64(&em, 0x6EE0E400u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)mask_reg);
                else if (n->op == SSA_GE) a64(&em, 0x6E60E400u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)mask_reg);
                else if (n->op == SSA_EQ) a64(&em, 0x4E60E400u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)mask_reg);
                else if (n->op == SSA_NE) {
                    a64(&em, 0x4E60E400u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)mask_reg);
                    a64(&em, 0x6E205800u | ((uint32_t)mask_reg << 5) | (uint32_t)mask_reg);
                } else { /* SSA_NOT */
                    a64(&em, 0x6E201C00u | ((uint32_t)t3 << 16) | ((uint32_t)t3 << 5) | (uint32_t)t3);
                    a64(&em, 0x4E60E400u | ((uint32_t)t3 << 16) | ((uint32_t)rn << 5) | (uint32_t)mask_reg);
                }
                /* If both lanes are false for this sub-loop, skip body + commit! */
                a64(&em, 0x5EF1B800u | ((uint32_t)mask_reg << 5) | (uint32_t)t3); /* addp d_t3, mask.2d */
                a64(&em, 0x9E660006u | ((uint32_t)t3 << 5)); /* fmov x6, d_t3 */
                br_cond = em.len;
                a64(&em, 0xB4000006u); /* cbz x6, subloop_done */
                a64(&em, 0x4EA01C00u | ((uint32_t)mask_reg << 16) | ((uint32_t)any_mask << 5) | (uint32_t)any_mask); /* orr any_mask, any_mask, mask */
            }

            /* Static range short-circuit: if |rd| <= thr in BOTH lanes, skip remainder of sub-loop! */
            if (i == L->sc_check_node && br_sc < 0) {
                int thr_reg = sub_node_reg[j][L->nodes[L->cond_node].a];
                a64(&em, 0x4EE0F800u | ((uint32_t)rd << 5) | (uint32_t)t3); /* fabs t3.2d, rd.2d */
                if (L->sc_strict) {
                    a64(&em, 0x6EE0E400u | ((uint32_t)thr_reg << 16) | ((uint32_t)t3 << 5) | (uint32_t)t3); /* fcmgt t3, t3, thr */
                } else {
                    a64(&em, 0x6E60E400u | ((uint32_t)thr_reg << 16) | ((uint32_t)t3 << 5) | (uint32_t)t3); /* fcmge t3, t3, thr */
                }
                a64(&em, 0x5EF1B800u | ((uint32_t)t3 << 5) | (uint32_t)t3); /* addp d_t3, t3.2d */
                a64(&em, 0x9E660006u | ((uint32_t)t3 << 5)); /* fmov x6, d_t3 */
                br_sc = em.len;
                a64(&em, 0xB4000006u); /* cbz x6, subloop_done */
            }
        }
        /* Masked commit of non-invariant slots for sub-loop j */
        for (int s = 0; s < L->stack_depth; s++) {
            int out_n = L->out_nodes[s];
            if (L->nodes[out_n].op == SSA_INPUT && L->nodes[out_n].a == s) continue;
            a64(&em, 0x6EA01C00u | ((uint32_t)mask_reg << 16) | ((uint32_t)sub_node_reg[j][out_n] << 5) | (uint32_t)slot_reg[s]);
        }
        int sub_done = em.len;
        if (br_sc >= 0)   em.buf[br_sc]   |= ((uint32_t)(sub_done - br_sc)   & 0x7FFFFu) << 5;
        if (br_cond >= 0) em.buf[br_cond] |= ((uint32_t)(sub_done - br_cond) & 0x7FFFFu) << 5;
    }

    /* Frozen-state early exit: if NO sub-loop fired in EITHER lane, break! */
    a64(&em, 0x5EF1B800u | ((uint32_t)any_mask << 5) | (uint32_t)t3);
    a64(&em, 0x9E660006u | ((uint32_t)t3 << 5));
    int br_frozen = em.len;
    a64(&em, 0xB4000006u); /* cbz x6, exit_lbl */

    int br_cycle_exit = -1;
    if (do_brent) {
        int s0 = slot_reg[S->state_slots[0]];
        a64(&em, 0x4E60E400u | ((uint32_t)snap_reg[0] << 16) | ((uint32_t)s0 << 5) | (uint32_t)t0); /* fcmeq t0, s0, snap0 */
        for (int m = 1; m < S->n_state; m++) {
            int sk = slot_reg[S->state_slots[m]];
            a64(&em, 0x4E60E400u | ((uint32_t)snap_reg[m] << 16) | ((uint32_t)sk << 5) | (uint32_t)t3);
            a64(&em, 0x4E201C00u | ((uint32_t)t3 << 16) | ((uint32_t)t0 << 5) | (uint32_t)t0);
        }
        a64(&em, 0x4E201C00u | ((uint32_t)any_mask << 16) | ((uint32_t)t0 << 5) | (uint32_t)t0); /* lane must be active */
        a64(&em, 0x5EF1B800u | ((uint32_t)t0 << 5) | (uint32_t)t3);
        a64(&em, 0x9E66000Bu | ((uint32_t)t3 << 5)); /* fmov x11, d_t3 */
        br_cycle_exit = em.len;
        a64(&em, 0xB500000Bu); /* cbnz x11, cyc_lbl */

        a64(&em, 0x91000508u); /* add x8, x8, #1 */
        a64(&em, 0xEB09011Fu); /* cmp x8, x9 */
        int br_skip_snap = em.len;
        a64(&em, 0x54000001u); /* b.ne skip_snap */
        a64(&em, 0xD2800008u); /* mov x8, #0 */
        a64(&em, 0x8B090129u); /* add x9, x9, x9 */
        for (int m = 0; m < S->n_state; m++) {
            int sr = slot_reg[S->state_slots[m]];
            a64(&em, 0x4EA01C00u | ((uint32_t)sr << 16) | ((uint32_t)sr << 5) | (uint32_t)snap_reg[m]);
        }
        int cr = slot_reg[S->counter_slots[0]];
        a64(&em, 0x4EA01C00u | ((uint32_t)cr << 16) | ((uint32_t)cr << 5) | (uint32_t)snap_cnt_reg);
        int snap_end = em.len;
        em.buf[br_skip_snap] |= ((uint32_t)(snap_end - br_skip_snap) & 0x7FFFFu) << 5;
    }

    a64(&em, 0xF1000442u); /* subs x2, x2, #1 */
    {
        int disp = loop_top - em.len;
        a64(&em, 0x54000001u | (((uint32_t)disp & 0x7FFFFu) << 5)); /* b.ne loop_top */
    }
    int br_normal_done = em.len;
    a64(&em, 0x14000000u); /* b exit_lbl */

    if (do_brent && br_cycle_exit >= 0) {
        int cyc_lbl = em.len;
        em.buf[br_cycle_exit] |= ((uint32_t)(cyc_lbl - br_cycle_exit) & 0x7FFFFu) << 5;
        a64(&em, 0x9E660006u | ((uint32_t)t0 << 5)); /* fmov x6, d_t0 (lane 0 hit) */
        a64(&em, 0x4E183C07u | ((uint32_t)t0 << 5)); /* umov x7, v_t0.d[1] (lane 1 hit) */
        a64(&em, 0xD100044Au); /* sub x10, x2, #1 (rem iters) */
        a64(&em, 0x91000508u); /* add x8, x8, #1 (exact period) */
        a64(&em, 0xF9000068u); /* str x8, [x3, #0] */
        a64(&em, 0xF9000466u); /* str x6, [x3, #8] */
        a64(&em, 0xF9000867u); /* str x7, [x3, #16] */
        /* Exact counter delta for both lanes: t1 = cur_cnt - snap_cnt -> store to [x3, #24] */
        int cr = slot_reg[S->counter_slots[0]];
        a64(&em, 0x4EE0D400u | ((uint32_t)snap_cnt_reg << 16) | ((uint32_t)cr << 5) | (uint32_t)t1); /* fsub t1, cr, snap_cnt */
        a64(&em, 0xFD000C60u | (uint32_t)t1); /* str d_t1, [x3, #24] (lane 0 dc) */
        a64(&em, 0x4E183C07u | ((uint32_t)t1 << 5)); /* umov x7, v_t1.d[1] */
        a64(&em, 0xF9001067u); /* str x7, [x3, #32] (lane 1 dc) */
    }

    int exit_lbl = em.len;
    em.buf[br_exit0]       |= ((uint32_t)(exit_lbl - br_exit0)  & 0x7FFFFu) << 5;
    em.buf[br_frozen]      |= ((uint32_t)(exit_lbl - br_frozen) & 0x7FFFFu) << 5;
    em.buf[br_normal_done] |= (uint32_t)(exit_lbl - br_normal_done) & 0x03FFFFFFu;

    for (int s = 0; s < S->stack_depth; s++) {
        a64(&em, 0x3D800000u | ((uint32_t)s << 10) | (uint32_t)slot_reg[s]); /* str q_r, [x0, #s*16] */
    }
    a64(&em, 0xAA0A03E0u); /* mov x0, x10 */
    a64(&em, 0xD65F03C0u); /* ret */

    if (em.len >= em.cap) return false;
    double *consts = (double *)malloc((size_t)(ci_total + 1) * sizeof(double));
    if (!consts) return false;
    int ci_w = 0;
    for (int j = 0; j < S->k; j++) {
        const ps_rerolled_loop *L = &loops[S->loop_ids[j]];
        for (int i = 0; i < L->n_nodes; i++) {
            if (L->nodes[i].op == SSA_CONST) consts[ci_w++] = L->nodes[i].val;
        }
    }

    size_t sz = (size_t)em.len * 4u;
    size_t alloc_sz = (sz + 4095u) & ~4095u;
#if PGB_APPLE
    void *mem = mmap(NULL, alloc_sz, PROT_READ | PROT_WRITE | PROT_EXEC,
                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_JIT, -1, 0);
    if (mem == MAP_FAILED) { free(consts); return false; }
    pthread_jit_write_protect_np(0);
    memcpy(mem, code, sz);
    pthread_jit_write_protect_np(1);
    sys_icache_invalidate(mem, sz);
#else
    void *mem = mmap(NULL, alloc_sz, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) { free(consts); return false; }
    memcpy(mem, code, sz);
    if (mprotect(mem, alloc_sz, PROT_READ | PROT_EXEC) != 0) { munmap(mem, alloc_sz); free(consts); return false; }
    __builtin___clear_cache((char *)mem, (char *)mem + sz);
#endif
    S->consts = consts;
    S->n_consts = ci_total;
    S->jit_mem = mem;
    S->jit_size = alloc_sz;
    S->jit2_fn = (ps_seq_jit2_fn)mem;
    return true;
}
#endif /* PGB_ARM64 */

#if PGB_AVX2 && defined(__linux__)
/* Native 4-wide x86_64 AVX2 machine-code JIT (ymm0..ymm15, zero interpreter overhead!) */
typedef struct x64_emit {
    uint8_t *buf;
    int len, cap;
} x64_emit;

static inline void x64_b(x64_emit *e, uint8_t b) { if (e->len < e->cap) e->buf[e->len++] = b; }
static inline void x64_u32(x64_emit *e, uint32_t v) {
    x64_b(e, (uint8_t)v); x64_b(e, (uint8_t)(v >> 8));
    x64_b(e, (uint8_t)(v >> 16)); x64_b(e, (uint8_t)(v >> 24));
}
static inline void x64_vex3(x64_emit *e, int r, int x, int b, int map, int w, int vvvv, int l, int pp) {
    x64_b(e, 0xC4);
    x64_b(e, (uint8_t)((((~r) & 1) << 7) | (((~x) & 1) << 6) | (((~b) & 1) << 5) | (map & 31)));
    x64_b(e, (uint8_t)(((w & 1) << 7) | (((~vvvv) & 15) << 3) | ((l & 1) << 2) | (pp & 3)));
}
static inline void x64_vrr(x64_emit *e, uint8_t op, int d, int n, int m) {
    x64_vex3(e, d >> 3, 0, m >> 3, 1, 0, n, 1, 1);
    x64_b(e, op);
    x64_b(e, (uint8_t)(0xC0 | ((d & 7) << 3) | (m & 7)));
}

static bool jit_compile_loop_x86_avx2(ps_rerolled_loop *L) {
    if (L->stack_depth <= 0 || L->stack_depth > 12 || L->n_nodes > 64 || L->cond_node < 0) return false;

    int last_use[64];
    for (int i = 0; i < L->n_nodes; i++) last_use[i] = i;
    for (int i = 0; i < L->n_nodes; i++) {
        if (L->nodes[i].op != SSA_INPUT && L->nodes[i].op != SSA_CONST) {
            if (L->nodes[i].a >= 0 && last_use[L->nodes[i].a] < i) last_use[L->nodes[i].a] = i;
            if (L->nodes[i].b >= 0 && last_use[L->nodes[i].b] < i) last_use[L->nodes[i].b] = i;
        }
    }
    for (int s = 0; s < L->stack_depth; s++) last_use[L->out_nodes[s]] = L->n_nodes;

    int mask_reg = 15; /* ymm15 */
    bool has_zero = false;
    for (int i = 0; i < L->n_nodes; i++) {
        if (L->nodes[i].op == SSA_NEG || L->nodes[i].op == SSA_NOT) has_zero = true;
    }
    int top_reg = has_zero ? 14 : 15;
    int zero_reg = 14; /* ymm14 (only reserved if SSA_NEG or SSA_NOT is present) */
    bool do_brent = (L->can_cycle_detect && L->n_state >= 1 && L->n_state <= 2);
    int snap_reg[2] = { 13, 14 };
    int slot_reg[16], node_reg[64], node_pidx[64];

retry_alloc:;
    int max_pool = do_brent ? (top_reg - L->n_state) : top_reg;
    if (do_brent) {
        for (int k = 0; k < L->n_state; k++) snap_reg[k] = top_reg - L->n_state + k;
    }
    uint32_t busy = 0;
    int next_r = 0;

    for (int s = 0; s < L->stack_depth; s++) {
        if (next_r >= max_pool) { if (do_brent) { do_brent = false; goto retry_alloc; } return false; }
        slot_reg[s] = next_r; busy |= (1u << next_r); next_r++;
    }
    for (int i = 0; i < L->n_nodes; i++) {
        node_pidx[i] = -1;
        if (L->nodes[i].op == SSA_CONST) {
            if (next_r >= max_pool) { if (do_brent) { do_brent = false; goto retry_alloc; } return false; }
            node_reg[i] = next_r; busy |= (1u << next_r); next_r++;
        } else if (L->nodes[i].op == SSA_INPUT) {
            node_reg[i] = slot_reg[L->nodes[i].a];
        } else {
            node_reg[i] = -1;
        }
    }
    int temp_start = next_r;
    if (do_brent && temp_start >= max_pool) { do_brent = false; goto retry_alloc; }
    int tmp_reg = temp_start; /* Safe after loop body: all temps are dead before Brent cmp! */
    for (int i = 0; i < L->n_nodes; i++) {
        if (L->nodes[i].op == SSA_INPUT || L->nodes[i].op == SSA_CONST) continue;
        if (i == L->cond_node) {
            node_reg[i] = mask_reg;
        } else {
            int chosen = -1;
            for (int r = temp_start; r < max_pool; r++) if (!(busy & (1u << r))) { chosen = r; break; }
            if (chosen < 0) { if (do_brent) { do_brent = false; goto retry_alloc; } return false; }
            busy |= (1u << chosen);
            node_pidx[i] = chosen;
            node_reg[i] = chosen;
        }
        for (int j = 0; j < i; j++) {
            if (node_pidx[j] >= 0 && last_use[j] == i) {
                busy &= ~(1u << node_pidx[j]);
                node_pidx[j] = -1;
            }
        }
    }

    uint8_t code[2048];
    x64_emit em = { code, 0, (int)sizeof(code) };

    /* ABI (System V AMD64): rdi=slots_4x, rsi=consts, rdx=iters, rcx=out_info[2]; returns rax=rem */
    for (int s = 0; s < L->stack_depth; s++) {
        int d = slot_reg[s];
        x64_vex3(&em, d >> 3, 0, 0, 1, 0, 0, 1, 1);
        x64_b(&em, 0x10); /* vmovupd ymm_d, [rdi + disp32] */
        x64_b(&em, (uint8_t)(0x87 | ((d & 7) << 3)));
        x64_u32(&em, (uint32_t)(s * 32));
    }
    int ci = 0;
    for (int i = 0; i < L->n_nodes; i++) {
        if (L->nodes[i].op == SSA_CONST) {
            int d = node_reg[i];
            x64_vex3(&em, d >> 3, 0, 0, 2, 0, 0, 1, 1);
            x64_b(&em, 0x19); /* vbroadcastsd ymm_d, [rsi + disp32] */
            x64_b(&em, (uint8_t)(0x86 | ((d & 7) << 3)));
            x64_u32(&em, (uint32_t)(ci * 8));
            ci++;
        }
    }
    if (has_zero) x64_vrr(&em, 0x57, zero_reg, zero_reg, zero_reg); /* vxorpd ymm14, ymm14, ymm14 */

    if (do_brent) {
        /* r8 = 0 (step), r9 = 16 (limit), snap_reg[k] = initial state */
        x64_b(&em, 0x45); x64_b(&em, 0x31); x64_b(&em, 0xC0); /* xor r8d, r8d */
        x64_b(&em, 0x41); x64_b(&em, 0xB9); x64_u32(&em, 16); /* mov r9d, 16 */
        for (int k = 0; k < L->n_state; k++) {
            x64_vrr(&em, 0x28, snap_reg[k], 0, slot_reg[L->state_slots[k]]); /* vmovapd snap, slot */
        }
    }

    /* test rdx, rdx; jle normal_exit */
    x64_b(&em, 0x48); x64_b(&em, 0x85); x64_b(&em, 0xD2);
    x64_b(&em, 0x0F); x64_b(&em, 0x8E);
    int patch_exit0 = em.len; x64_u32(&em, 0);

    int loop_top = em.len;
    int patch_exit_mask = -1;
    for (int i = 0; i < L->n_nodes; i++) {
        const ssa_node *n = &L->nodes[i];
        if (n->op == SSA_INPUT || n->op == SSA_CONST) continue;
        int rd = node_reg[i], rn = node_reg[n->a], rm = (n->b >= 0) ? node_reg[n->b] : 0;
        if (n->op == SSA_ADD)      x64_vrr(&em, 0x58, rd, rn, rm);
        else if (n->op == SSA_SUB) x64_vrr(&em, 0x5C, rd, rn, rm);
        else if (n->op == SSA_MUL) x64_vrr(&em, 0x59, rd, rn, rm);
        else if (n->op == SSA_DIV) x64_vrr(&em, 0x5E, rd, rn, rm);
        else if (n->op == SSA_NEG) x64_vrr(&em, 0x5C, rd, zero_reg, rn);
        else if (n->op == SSA_SQRT) x64_vrr(&em, 0x51, rd, 0, rn);
        else if (i == L->cond_node && (n->op == SSA_LT || n->op == SSA_LE || n->op == SSA_GT ||
                                       n->op == SSA_GE || n->op == SSA_EQ || n->op == SSA_NE ||
                                       n->op == SSA_NOT)) {
            if (n->op == SSA_NOT) {
                x64_vrr(&em, 0xC2, mask_reg, rn, zero_reg);
                x64_b(&em, 0); /* EQ_OQ against 0.0 */
            } else if (n->op == SSA_GT) {
                x64_vrr(&em, 0xC2, mask_reg, rm, rn);
                x64_b(&em, 1); /* rm < rn */
            } else if (n->op == SSA_GE) {
                x64_vrr(&em, 0xC2, mask_reg, rm, rn);
                x64_b(&em, 2); /* rm <= rn */
            } else {
                uint8_t imm = (n->op == SSA_LT) ? 1 : (n->op == SSA_LE) ? 2 : (n->op == SSA_EQ) ? 0 : 4;
                x64_vrr(&em, 0xC2, mask_reg, rn, rm);
                x64_b(&em, imm);
            }
            x64_vex3(&em, 0, 0, mask_reg >> 3, 1, 0, 0, 1, 1);
            x64_b(&em, 0x50); /* vmovmskpd eax, ymm15 */
            x64_b(&em, (uint8_t)(0xC0 | (mask_reg & 7)));
            x64_b(&em, 0x85); x64_b(&em, 0xC0); /* test eax, eax */
            x64_b(&em, 0x0F); x64_b(&em, 0x84); /* jz normal_exit */
            patch_exit_mask = em.len; x64_u32(&em, 0);
        } else {
            return false;
        }
    }
    if (patch_exit_mask < 0) return false;

    /* vblendvpd slot, slot, out, mask */
    for (int s = 0; s < L->stack_depth; s++) {
        int out_n = L->out_nodes[s];
        if (L->nodes[out_n].op == SSA_INPUT && L->nodes[out_n].a == s) continue;
        int d = slot_reg[s], m = node_reg[out_n];
        x64_vex3(&em, d >> 3, 0, m >> 3, 3, 0, d, 1, 1);
        x64_b(&em, 0x4B);
        x64_b(&em, (uint8_t)(0xC0 | ((d & 7) << 3) | (m & 7)));
        x64_b(&em, (uint8_t)(mask_reg << 4));
    }

    int patch_cycle_exit = -1;
    if (do_brent) {
        /* tmp = (s0 == snap0) & (s1 == snap1) & mask */
        x64_vrr(&em, 0xC2, tmp_reg, slot_reg[L->state_slots[0]], snap_reg[0]);
        x64_b(&em, 0); /* EQ_OQ */
        x64_vrr(&em, 0x54, tmp_reg, tmp_reg, mask_reg); /* vandpd */
        if (L->n_state == 2) {
            /* Use zero_reg temporarily? No, use vmovmskpd on each and AND in GPR eax/r10d! Zero extra ymm regs! */
            x64_vex3(&em, 0, 0, tmp_reg >> 3, 1, 0, 0, 1, 1);
            x64_b(&em, 0x50); /* vmovmskpd eax, ymm_tmp */
            x64_b(&em, (uint8_t)(0xC0 | (tmp_reg & 7)));
            x64_b(&em, 0x41); x64_b(&em, 0x89); x64_b(&em, 0xC2); /* mov r10d, eax */
            x64_vrr(&em, 0xC2, tmp_reg, slot_reg[L->state_slots[1]], snap_reg[1]);
            x64_b(&em, 0); /* EQ_OQ */
            x64_vex3(&em, 0, 0, tmp_reg >> 3, 1, 0, 0, 1, 1);
            x64_b(&em, 0x50); /* vmovmskpd eax, ymm_tmp */
            x64_b(&em, (uint8_t)(0xC0 | (tmp_reg & 7)));
            x64_b(&em, 0x44); x64_b(&em, 0x21); x64_b(&em, 0xD0); /* and eax, r10d */
        } else {
            x64_vex3(&em, 0, 0, tmp_reg >> 3, 1, 0, 0, 1, 1);
            x64_b(&em, 0x50); /* vmovmskpd eax, ymm_tmp */
            x64_b(&em, (uint8_t)(0xC0 | (tmp_reg & 7)));
        }
        x64_b(&em, 0x85); x64_b(&em, 0xC0); /* test eax, eax */
        x64_b(&em, 0x0F); x64_b(&em, 0x85); /* jnz cycle_exit */
        patch_cycle_exit = em.len; x64_u32(&em, 0);

        /* Power-of-2 snapshot update: inc r8; cmp r8, r9; jne skip_snap; xor r8d, r8d; add r9, r9; copy snaps */
        x64_b(&em, 0x49); x64_b(&em, 0xFF); x64_b(&em, 0xC0); /* inc r8 */
        x64_b(&em, 0x4D); x64_b(&em, 0x39); x64_b(&em, 0xC8); /* cmp r8, r9 */
        x64_b(&em, 0x0F); x64_b(&em, 0x85); /* jne skip_snap */
        int patch_skip_snap = em.len; x64_u32(&em, 0);
        x64_b(&em, 0x45); x64_b(&em, 0x31); x64_b(&em, 0xC0); /* xor r8d, r8d */
        x64_b(&em, 0x4D); x64_b(&em, 0x01); x64_b(&em, 0xC9); /* add r9, r9 */
        for (int k = 0; k < L->n_state; k++) {
            x64_vrr(&em, 0x28, snap_reg[k], 0, slot_reg[L->state_slots[k]]);
        }
        int snap_end = em.len;
        int32_t rs = (int32_t)(snap_end - (patch_skip_snap + 4));
        memcpy(code + patch_skip_snap, &rs, 4);
    }

    /* dec rdx; jnz loop_top */
    x64_b(&em, 0x48); x64_b(&em, 0xFF); x64_b(&em, 0xCA);
    x64_b(&em, 0x0F); x64_b(&em, 0x85);
    {
        int32_t rel = (int32_t)(loop_top - (em.len + 4));
        x64_u32(&em, (uint32_t)rel);
    }

    /* normal_exit: xor eax, eax; jmp store_and_ret */
    int normal_exit = em.len;
    {
        int32_t r0 = (int32_t)(normal_exit - (patch_exit0 + 4));
        memcpy(code + patch_exit0, &r0, 4);
        int32_t r1 = (int32_t)(normal_exit - (patch_exit_mask + 4));
        memcpy(code + patch_exit_mask, &r1, 4);
    }
    x64_b(&em, 0x31); x64_b(&em, 0xC0); /* xor eax, eax */
    x64_b(&em, 0xE9); /* jmp store_and_ret */
    int patch_to_store = em.len; x64_u32(&em, 0);

    if (do_brent && patch_cycle_exit >= 0) {
        int cyc_lbl = em.len;
        int32_t rc_rel = (int32_t)(cyc_lbl - (patch_cycle_exit + 4));
        memcpy(code + patch_cycle_exit, &rc_rel, 4);
        x64_b(&em, 0x49); x64_b(&em, 0xFF); x64_b(&em, 0xC0); /* inc r8 (exact period) */
        x64_b(&em, 0x4C); x64_b(&em, 0x89); x64_b(&em, 0x01); /* mov [rcx], r8 */
        x64_b(&em, 0x48); x64_b(&em, 0x89); x64_b(&em, 0x41); x64_b(&em, 0x08); /* mov [rcx+8], rax (4-bit lane mask) */
        x64_b(&em, 0x48); x64_b(&em, 0x8D); x64_b(&em, 0x42); x64_b(&em, 0xFF); /* lea rax, [rdx - 1] (rem iters) */
    }

    int store_lbl = em.len;
    {
        int32_t rs2 = (int32_t)(store_lbl - (patch_to_store + 4));
        memcpy(code + patch_to_store, &rs2, 4);
    }

    for (int s = 0; s < L->stack_depth; s++) {
        int d = slot_reg[s];
        x64_vex3(&em, d >> 3, 0, 0, 1, 0, 0, 1, 1);
        x64_b(&em, 0x11); /* vmovupd [rdi + disp32], ymm_d */
        x64_b(&em, (uint8_t)(0x87 | ((d & 7) << 3)));
        x64_u32(&em, (uint32_t)(s * 32));
    }
    x64_b(&em, 0xC5); x64_b(&em, 0xF8); x64_b(&em, 0x77); /* vzeroupper */
    x64_b(&em, 0xC3); /* ret */

    if (em.len >= em.cap) return false;
    size_t sz = (size_t)em.len;
    size_t alloc_sz = (sz + 4095u) & ~4095u;
    void *mem = mmap(NULL, alloc_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) return false;
    memcpy(mem, code, sz);
    if (mprotect(mem, alloc_sz, PROT_READ | PROT_EXEC) != 0) { munmap(mem, alloc_sz); return false; }
    L->jit_mem = mem;
    L->jit_size = alloc_sz;
    L->jit4_fn = (ps_loop_jit4_fn)mem;
    return true;
}
#endif /* PGB_AVX2 && __linux__ */

/* Branchless exact degree-based sin/cos (< 1 ULP on |deg| < 1e12 via Estrin parallel polynomials) */
static inline double fast_sin_deg(double deg) {
    if (!(fabs(deg) < 1e12)) return sin(deg * (M_PI / 180.0));
    double qd = rint(deg * (1.0 / 90.0));
    uint64_t qu = (uint64_t)(int64_t)qd;
    double r = (deg - qd * 90.0) * (M_PI / 180.0);
    double r2 = r * r;
    double r4 = r2 * r2;
    double r8 = r4 * r4;
    double sr = r * ((1.0 + r2 * -1.66666666666666657415e-01)
                   + r4 * (8.33333333333333321769e-03 + r2 * -1.98412698412698412525e-04)
                   + r8 * ((2.75573192239858925106e-06 + r2 * -2.50521083854417202242e-08)
                         + r4 * (1.60590438368216133406e-10 + r2 * -7.64716373181981641227e-13)));
    double cr = (1.0 + r2 * -5.00000000000000000000e-01)
              + r4 * (4.16666666666666643537e-02 + r2 * -1.38888888888888894189e-03)
              + r8 * ((2.48015873015873015657e-05 + r2 * -2.75573192239858925106e-07)
                    + r4 * (2.08767569878681001869e-09 + r2 * -1.14707455977297245290e-11));
    double res = (qu & 1u) ? cr : sr;
    return (qu & 2u) ? -res : res;
}

static inline double fast_cos_deg(double deg) {
    if (!(fabs(deg) < 1e12)) return cos(deg * (M_PI / 180.0));
    double qd = rint(deg * (1.0 / 90.0));
    uint64_t qu = (uint64_t)((int64_t)qd + 1);
    double r = (deg - qd * 90.0) * (M_PI / 180.0);
    double r2 = r * r;
    double r4 = r2 * r2;
    double r8 = r4 * r4;
    double sr = r * ((1.0 + r2 * -1.66666666666666657415e-01)
                   + r4 * (8.33333333333333321769e-03 + r2 * -1.98412698412698412525e-04)
                   + r8 * ((2.75573192239858925106e-06 + r2 * -2.50521083854417202242e-08)
                         + r4 * (1.60590438368216133406e-10 + r2 * -7.64716373181981641227e-13)));
    double cr = (1.0 + r2 * -5.00000000000000000000e-01)
              + r4 * (4.16666666666666643537e-02 + r2 * -1.38888888888888894189e-03)
              + r8 * ((2.48015873015873015657e-05 + r2 * -2.75573192239858925106e-07)
                    + r4 * (2.08767569878681001869e-09 + r2 * -1.14707455977297245290e-11));
    double res = (qu & 1u) ? cr : sr;
    return (qu & 2u) ? -res : res;
}

static inline bool exec_ssa_step_once(const ps_rerolled_loop *L, double *slots) {
    double reg[128];
    const ssa_node *nodes = L->nodes;
    int nn = L->n_nodes;
    int cond_n = L->cond_node;
    int sc_node = L->sc_check_node;

    for (int i = 0; i < nn; i++) {
        const ssa_node *n = &nodes[i];
        switch (n->op) {
        case SSA_INPUT: reg[i] = slots[n->a]; break;
        case SSA_CONST: reg[i] = n->val; break;
        case SSA_ADD:   reg[i] = reg[n->a] + reg[n->b]; break;
        case SSA_SUB:   reg[i] = reg[n->a] - reg[n->b]; break;
        case SSA_MUL:   reg[i] = reg[n->a] * reg[n->b]; break;
        case SSA_DIV:   reg[i] = reg[n->a] / reg[n->b]; break;
        case SSA_NEG:   reg[i] = -reg[n->a]; break;
        case SSA_ABS:   reg[i] = fabs(reg[n->a]); break;
        case SSA_SQRT:  reg[i] = sqrt(reg[n->a]); break;
        case SSA_SIN:   reg[i] = fast_sin_deg(reg[n->a]); break;
        case SSA_COS:   reg[i] = fast_cos_deg(reg[n->a]); break;
        case SSA_ATAN:
            { double a = atan2(reg[n->a], reg[n->b]) * (180.0 / M_PI); if (a < 0.0) a += 360.0; reg[i] = a; }
            break;
        case SSA_EXP:   reg[i] = pow(reg[n->a], reg[n->b]); break;
        case SSA_LN:    reg[i] = log(reg[n->a]); break;
        case SSA_LOG:   reg[i] = log10(reg[n->a]); break;
        case SSA_FLOOR: reg[i] = floor(reg[n->a]); break;
        case SSA_CEIL:  reg[i] = ceil(reg[n->a]); break;
        case SSA_ROUND: reg[i] = floor(reg[n->a] + 0.5); break;
        case SSA_TRUNC: reg[i] = trunc(reg[n->a]); break;
        case SSA_LT:    reg[i] = (reg[n->a] <  reg[n->b]) ? 1.0 : 0.0; break;
        case SSA_LE:    reg[i] = (reg[n->a] <= reg[n->b]) ? 1.0 : 0.0; break;
        case SSA_GT:    reg[i] = (reg[n->a] >  reg[n->b]) ? 1.0 : 0.0; break;
        case SSA_GE:    reg[i] = (reg[n->a] >= reg[n->b]) ? 1.0 : 0.0; break;
        case SSA_EQ:    reg[i] = (reg[n->a] == reg[n->b]) ? 1.0 : 0.0; break;
        case SSA_NE:    reg[i] = (reg[n->a] != reg[n->b]) ? 1.0 : 0.0; break;
        case SSA_NOT:   reg[i] = (reg[n->a] == 0.0) ? 1.0 : 0.0; break;
        }
        if (i == sc_node) {
            double av = fabs(reg[i]);
            if (L->sc_strict ? (av <= L->sc_threshold) : (av < L->sc_threshold)) return false;
        }
        if (i == cond_n && reg[i] == 0.0) return false;
    }
    int depth = L->stack_depth;
    for (int s = 0; s < depth; s++) slots[s] = reg[L->out_nodes[s]];
    return true;
}

static inline bool lane_state_eq(const double *a, const double *b, int n) {
    for (int k = 0; k < n; k++) {
        uint64_t ua, ub;
        memcpy(&ua, &a[k], 8);
        memcpy(&ub, &b[k], 8);
        if (ua != ub) return false;
    }
    return true;
}

/* 4-wide AVX2 / 2-wide NEON / scalar compiled SSA loop executor */
static void exec_rerolled_loop_scalar(const ps_rerolled_loop *L, double *slots, int64_t iters) {
#if PGB_ARM64
    if (L->jit2_fn && !L->can_cycle_detect && iters >= 4) {
        double s2[32];
        int64_t info[3] = {0};
        for (int s = 0; s < L->stack_depth; s++) { s2[s * 2] = slots[s]; s2[s * 2 + 1] = slots[s]; }
        L->jit2_fn(s2, L->consts, iters, info);
        for (int s = 0; s < L->stack_depth; s++) slots[s] = s2[s * 2];
        return;
    }
#endif
    bool do_brent = (iters >= 16 && L->can_cycle_detect && L->n_counters > 0);
    double snap_st[4] = {0};
    double snap_cnt[16] = {0};
    int64_t step = 0, lim = 1;
    if (do_brent) {
        for (int k = 0; k < L->n_state; k++) snap_st[k] = slots[L->state_slots[k]];
        for (int c = 0; c < L->n_counters; c++) snap_cnt[c] = slots[L->counter_slots[c]];
    }
    for (int64_t iter = 0; iter < iters; iter++) {
        if (!exec_ssa_step_once(L, slots)) return;
        if (do_brent) {
            step++;
            double cur_st[4];
            for (int k = 0; k < L->n_state; k++) cur_st[k] = slots[L->state_slots[k]];
            if (lane_state_eq(cur_st, snap_st, L->n_state)) {
                bool ok = true;
                double dc[16];
                for (int c = 0; c < L->n_counters; c++) {
                    dc[c] = slots[L->counter_slots[c]] - snap_cnt[c];
                    if (!(fabs(dc[c]) <= 1e9 && floor(dc[c]) == dc[c])) { ok = false; break; }
                }
                if (ok) {
                    int64_t rem = iters - 1 - iter;
                    int64_t full = rem / step;
                    int64_t tail = rem - full * step;
                    for (int c = 0; c < L->n_counters; c++) slots[L->counter_slots[c]] += (double)full * dc[c];
                    iter = iters - 1 - tail;
                    do_brent = false;
                    continue;
                }
            }
            if (step == lim) {
                lim <<= 1;
                step = 0;
                for (int k = 0; k < L->n_state; k++) snap_st[k] = cur_st[k];
                for (int c = 0; c < L->n_counters; c++) snap_cnt[c] = slots[L->counter_slots[c]];
            }
        }
    }
}

/* General exact multi-step sequence loop executor with frozen-state early exit + Brent cycle jump */
static void exec_seq_loop_scalar(const pgb_ps_func *fn, const ps_seq_loop *S, double *slots, int64_t count) {
    if (count <= 0) return;
    const ps_rerolled_loop *sub[4];
    int K = S->k;
    for (int j = 0; j < K; j++) sub[j] = &fn->loops[S->loop_ids[j]];

    int depth = S->stack_depth;
    int ns = S->n_state;
    int nc = S->n_counters;
    bool do_brent = (S->can_cycle_detect && nc > 0 && count >= 2);
    double snap_st[4] = {0};
    double snap_cnt[16] = {0};
    int64_t step = 0, lim = 1;
    if (do_brent) {
        for (int m = 0; m < ns; m++) snap_st[m] = slots[S->state_slots[m]];
        for (int c = 0; c < nc; c++) snap_cnt[c] = slots[S->counter_slots[c]];
    }

    double before[16] = {0};
    for (int64_t it = 0; it < count; it++) {
        if (!do_brent) {
            for (int s = 0; s < depth; s++) before[s] = slots[s];
        }
        bool any_fired = false;
        for (int j = 0; j < K; j++) {
            if (exec_ssa_step_once(sub[j], slots)) any_fired = true;
        }
        if (!any_fired) break;

        if (do_brent) {
            step++;
            double cur_st[4];
            for (int m = 0; m < ns; m++) cur_st[m] = slots[S->state_slots[m]];
            if (lane_state_eq(cur_st, snap_st, ns)) {
                bool ok = true;
                double dc[16];
                for (int c = 0; c < nc; c++) {
                    dc[c] = slots[S->counter_slots[c]] - snap_cnt[c];
                    if (!(fabs(dc[c]) <= 1e9 && floor(dc[c]) == dc[c])) { ok = false; break; }
                }
                if (ok) {
                    int64_t rem = count - 1 - it;
                    int64_t full = rem / step;
                    int64_t tail = rem - full * step;
                    for (int c = 0; c < nc; c++) slots[S->counter_slots[c]] += (double)full * dc[c];
                    it = count - 1 - tail;
                    do_brent = false;
                    continue;
                }
            }
            if (step == lim) {
                lim <<= 1;
                step = 0;
                for (int m = 0; m < ns; m++) snap_st[m] = cur_st[m];
                for (int c = 0; c < nc; c++) snap_cnt[c] = slots[S->counter_slots[c]];
            }
        } else if (lane_state_eq(before, slots, depth)) {
            break;
        }
    }
}

#if PGB_AVX2
static void exec_rerolled_loop_avx2(const ps_rerolled_loop *L, double slots4[16][4], int64_t iters) {
    if (L->jit4_fn && !L->can_cycle_detect) {
        int64_t info[2] = {0};
        L->jit4_fn(&slots4[0][0], L->consts, iters, info);
        return;
    }
    int depth = L->stack_depth;
    int nn = L->n_nodes;
    int cond_n = L->cond_node;
    const ssa_node *nodes = L->nodes;
    bool simd_ok = (nn <= 64 && depth <= 16 && cond_n >= 0);
    for (int i = 0; i < nn && simd_ok; i++) {
        ssa_op op = nodes[i].op;
        if (op == SSA_SIN || op == SSA_COS || op == SSA_ATAN || op == SSA_EXP || op == SSA_LN || op == SSA_LOG) {
            simd_ok = false;
        }
    }
    if (!simd_ok) {
        for (int l = 0; l < 4; l++) {
            double st[16];
            for (int s = 0; s < depth; s++) st[s] = slots4[s][l];
            exec_rerolled_loop_scalar(L, st, iters);
            for (int s = 0; s < depth; s++) slots4[s][l] = st[s];
        }
        return;
    }
    __m256d sl[16];
    __m256d reg[64];
    __m256d vzero = _mm256_setzero_pd();
    __m256d vone  = _mm256_set1_pd(1.0);
    __m256d vsign = _mm256_set1_pd(-0.0);
    __m256d vhalf = _mm256_set1_pd(0.5);

    for (int s = 0; s < depth; s++) sl[s] = _mm256_loadu_pd(slots4[s]);
    for (int i = 0; i < nn; i++) {
        if (nodes[i].op == SSA_CONST) reg[i] = _mm256_set1_pd(nodes[i].val);
    }

    for (int64_t iter = 0; iter < iters; iter++) {
        __m256d mask = vzero;
        for (int i = 0; i < nn; i++) {
            const ssa_node *n = &nodes[i];
            switch (n->op) {
            case SSA_INPUT: reg[i] = sl[n->a]; break;
            case SSA_CONST: break;
            case SSA_ADD:   reg[i] = _mm256_add_pd(reg[n->a], reg[n->b]); break;
            case SSA_SUB:   reg[i] = _mm256_sub_pd(reg[n->a], reg[n->b]); break;
            case SSA_MUL:   reg[i] = _mm256_mul_pd(reg[n->a], reg[n->b]); break;
            case SSA_DIV:   reg[i] = _mm256_div_pd(reg[n->a], reg[n->b]); break;
            case SSA_NEG:   reg[i] = _mm256_xor_pd(reg[n->a], vsign); break;
            case SSA_ABS:   reg[i] = _mm256_andnot_pd(vsign, reg[n->a]); break;
            case SSA_SQRT:  reg[i] = _mm256_sqrt_pd(reg[n->a]); break;
            case SSA_FLOOR: reg[i] = _mm256_floor_pd(reg[n->a]); break;
            case SSA_CEIL:  reg[i] = _mm256_ceil_pd(reg[n->a]); break;
            case SSA_ROUND: reg[i] = _mm256_floor_pd(_mm256_add_pd(reg[n->a], vhalf)); break;
            case SSA_TRUNC: reg[i] = _mm256_round_pd(reg[n->a], _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC); break;
            case SSA_LT:    reg[i] = _mm256_and_pd(_mm256_cmp_pd(reg[n->a], reg[n->b], _CMP_LT_OQ), vone); break;
            case SSA_LE:    reg[i] = _mm256_and_pd(_mm256_cmp_pd(reg[n->a], reg[n->b], _CMP_LE_OQ), vone); break;
            case SSA_GT:    reg[i] = _mm256_and_pd(_mm256_cmp_pd(reg[n->a], reg[n->b], _CMP_GT_OQ), vone); break;
            case SSA_GE:    reg[i] = _mm256_and_pd(_mm256_cmp_pd(reg[n->a], reg[n->b], _CMP_GE_OQ), vone); break;
            case SSA_EQ:    reg[i] = _mm256_and_pd(_mm256_cmp_pd(reg[n->a], reg[n->b], _CMP_EQ_OQ), vone); break;
            case SSA_NE:    reg[i] = _mm256_and_pd(_mm256_cmp_pd(reg[n->a], reg[n->b], _CMP_NEQ_OQ), vone); break;
            case SSA_NOT:   reg[i] = _mm256_and_pd(_mm256_cmp_pd(reg[n->a], vzero, _CMP_EQ_OQ), vone); break;
            default: break;
            }
            if (i == cond_n) {
                mask = _mm256_cmp_pd(reg[i], vzero, _CMP_NEQ_OQ);
                if (_mm256_movemask_pd(mask) == 0) goto done;
            }
        }
        for (int s = 0; s < depth; s++) {
            int on = L->out_nodes[s];
            if (nodes[on].op == SSA_INPUT && nodes[on].a == s) continue;
            sl[s] = _mm256_blendv_pd(sl[s], reg[on], mask);
        }
    }
done:
    for (int s = 0; s < depth; s++) _mm256_storeu_pd(slots4[s], sl[s]);
}
#endif

/* ============================================================================
 * Compile single conditional step with Bounded E-Graph + DCE -> canonical SSA
 * ============================================================================ */
static bool try_compile_cond_step(const ps_tok *toks, int c0, int c1, int b0, int b1,
                                  int depth, ps_rerolled_loop *out) {
    if (depth <= 0 || depth > 12) return false;
    ssa_builder sb;
    sb.n_nodes = 0;
    int stk[64];
    int sp = depth;
    for (int i = 0; i < depth; i++) {
        stk[i] = ssa_intern(&sb, SSA_INPUT, (int16_t)i, -1, 0.0);
    }

    if (!sym_exec_slice(&sb, toks, c0, c1, stk, &sp)) return false;
    if (sp != depth + 1) return false;
    int raw_cond = stk[--sp];
    for (int i = 0; i < depth; i++) if (stk[i] != i) return false;

    if (!sym_exec_slice(&sb, toks, b0, b1, stk, &sp)) return false;
    if (sp != depth) return false;

    /* Bounded e-graph canonicalization (<= 5% compile budget) before sig_hash & DCE */
    ssa_egraph_canonicalize(&sb, &raw_cond, stk, depth);

    uint64_t sig = mix64((uint64_t)depth ^ sb.nodes[raw_cond].hash);
    for (int i = 0; i < depth; i++) {
        sig = mix64(sig ^ ((uint64_t)(i + 1) * 0x517cc1b727220a95ULL) ^ sb.nodes[stk[i]].hash);
    }

    /* DEAD-CODE ELIMINATION (DCE): compact only nodes reachable from raw_cond & stk[0..depth-1]! */
    uint8_t live[SSA_BUILDER_MAX] = {0};
    mark_live_nodes(sb.nodes, raw_cond, live);
    for (int i = 0; i < depth; i++) mark_live_nodes(sb.nodes, stk[i], live);

    int remap[SSA_BUILDER_MAX];
    ssa_node compact[SSA_BUILDER_MAX];
    int n_live = 0;
    for (int i = 0; i < sb.n_nodes; i++) {
        if (!live[i]) { remap[i] = -1; continue; }
        ssa_node cn = sb.nodes[i];
        if (cn.op != SSA_INPUT && cn.op != SSA_CONST) {
            if (cn.a >= 0) cn.a = (int16_t)remap[cn.a];
            if (cn.b >= 0) cn.b = (int16_t)remap[cn.b];
        }
        remap[i] = n_live;
        compact[n_live++] = cn;
    }
    if (n_live <= 0 || n_live > 128) return false;

    memset(out, 0, sizeof(*out));
    out->stack_depth = depth;
    out->cond_node = remap[raw_cond];
    for (int i = 0; i < depth; i++) out->out_nodes[i] = remap[stk[i]];
    out->n_nodes = n_live;
    out->nodes = (ssa_node *)malloc((size_t)n_live * sizeof(ssa_node));
    if (!out->nodes) return false;
    memcpy(out->nodes, compact, (size_t)n_live * sizeof(ssa_node));
    out->sig_hash = sig;

    uint32_t cond_deps = 0;
    ssa_mark_deps(out->nodes, out->cond_node, &cond_deps);
    bool is_inv[16] = {0}, is_cnt[16] = {0};
    double cnt_step[16] = {0};
    for (int s = 0; s < depth; s++) {
        const ssa_node *on = &out->nodes[out->out_nodes[s]];
        if (on->op == SSA_INPUT && on->a == s) is_inv[s] = true;
        else if (on->op == SSA_ADD) {
            const ssa_node *na = &out->nodes[on->a], *nb = &out->nodes[on->b];
            if (na->op == SSA_INPUT && na->a == s && nb->op == SSA_CONST) { is_cnt[s] = true; cnt_step[s] = nb->val; }
            else if (nb->op == SSA_INPUT && nb->a == s && na->op == SSA_CONST) { is_cnt[s] = true; cnt_step[s] = na->val; }
        } else if (on->op == SSA_SUB) {
            const ssa_node *na = &out->nodes[on->a], *nb = &out->nodes[on->b];
            if (na->op == SSA_INPUT && na->a == s && nb->op == SSA_CONST) { is_cnt[s] = true; cnt_step[s] = -nb->val; }
        }
    }
    uint32_t state_deps = cond_deps;
    for (int s = 0; s < depth; s++) if (!is_inv[s] && !is_cnt[s]) ssa_mark_deps(out->nodes, out->out_nodes[s], &state_deps);
    for (int s = 0; s < depth; s++) if (is_cnt[s] && (state_deps & (1u << s))) is_cnt[s] = false;
    for (int s = 0; s < depth; s++) {
        if (is_cnt[s]) { out->counter_slots[out->n_counters] = s; out->counter_steps[out->n_counters++] = cnt_step[s]; }
        else if (!is_inv[s]) out->state_slots[out->n_state++] = s;
    }
    out->can_cycle_detect = (out->n_state >= 1 && out->n_state <= 4);

    /* Static range short-circuit: if cond_node is (c < a*b) or (c <= a*b) with c > 0 and |b| <= 1,
     * evaluating the earlier factor `first` and finding |first| <= c (or < c) proves cond is false! */
    out->sc_check_node = -1;
    {
        const ssa_node *cn = &out->nodes[out->cond_node];
        if ((cn->op == SSA_LT || cn->op == SSA_LE) &&
            cn->a >= 0 && cn->b >= 0 &&
            out->nodes[cn->a].op == SSA_CONST && out->nodes[cn->a].val > 0.0 &&
            out->nodes[cn->b].op == SSA_MUL) {
            int ma = out->nodes[cn->b].a;
            int mb = out->nodes[cn->b].b;
            if (ma >= 0 && mb >= 0 && ma != mb) {
                int first = (ma < mb) ? ma : mb;
                int second = (ma < mb) ? mb : ma;
                ssa_op sop = out->nodes[second].op;
                if (sop == SSA_SIN || sop == SSA_COS) {
                    out->sc_check_node = first;
                    out->sc_threshold = out->nodes[cn->a].val;
                    out->sc_strict = (cn->op == SSA_LT);
                }
            }
        }
    }

    int n_c = 0;
    for (int i = 0; i < out->n_nodes; i++) if (out->nodes[i].op == SSA_CONST) n_c++;
    out->n_consts = n_c;
    out->consts = (double *)malloc((size_t)(n_c + out->n_counters + 1) * sizeof(double));
    int ci = 0;
    for (int i = 0; i < out->n_nodes; i++) if (out->nodes[i].op == SSA_CONST) out->consts[ci++] = out->nodes[i].val;
    for (int c = 0; c < out->n_counters; c++) out->consts[ci++] = out->counter_steps[c];
    return true;
}

/* ============================================================================
 * Bytecode compiler with loop rerolling
 * ============================================================================ */
typedef struct ps_raw_cache_entry {
    uint64_t raw_hash;
    uint32_t raw_len;
    int loop_idx;
} ps_raw_cache_entry;

static uint64_t hash_bytes_fnv(const uint8_t *p, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}

typedef struct ps_builder {
    ps_inst *code;
    int len, cap;
    ps_rerolled_loop *loops;
    int n_loops, loops_cap;
    ps_seq_loop *seqs;
    int n_seqs, seqs_cap;
    ps_keyed_loop *keyed_loops;
    int n_keyed_loops, keyed_cap;
    ps_raw_cache_entry cache[128];
    int cache_len;
} ps_builder;

static int pb_emit(ps_builder *pb, ps_inst inst) {
    if (pb->len >= pb->cap) {
        pb->cap = pb->cap ? pb->cap * 2 : 128;
        pb->code = (ps_inst *)realloc(pb->code, (size_t)pb->cap * sizeof(ps_inst));
    }
    pb->code[pb->len] = inst;
    return pb->len++;
}

static int find_matching_brace(const ps_tok *toks, int n, int open_idx) {
    int d = 0;
    for (int i = open_idx; i < n; i++) {
        if (toks[i].kind == 2) d++;
        else if (toks[i].kind == 3) { d--; if (d == 0) return i; }
    }
    return -1;
}

static int track_op_delta(const ps_tok *toks, int idx, int cur_depth) {
    if (cur_depth < 0) return -1;
    const ps_tok *t = &toks[idx];
    if (t->kind == 1) return cur_depth + 1;
    if (t->kind != 0) return -1;
    switch (t->op) {
    case PS_DUP: return cur_depth >= 1 ? cur_depth + 1 : -1;
    case PS_POP: return cur_depth >= 1 ? cur_depth - 1 : -1;
    case PS_EXCH: return cur_depth >= 2 ? cur_depth : -1;
    case PS_ADD: case PS_SUB: case PS_MUL: case PS_DIV: case PS_IDIV: case PS_MOD:
    case PS_ATAN: case PS_EXP: case PS_EQ: case PS_NE: case PS_GT: case PS_GE:
    case PS_LT: case PS_LE: case PS_AND: case PS_OR: case PS_XOR: case PS_BITSHIFT:
        return cur_depth >= 2 ? cur_depth - 1 : -1;
    case PS_NEG: case PS_ABS: case PS_CEIL: case PS_FLOOR: case PS_ROUND: case PS_TRUNC:
    case PS_SQRT: case PS_SIN: case PS_COS: case PS_LN: case PS_LOG: case PS_CVI: case PS_CVR: case PS_NOT:
        return cur_depth >= 1 ? cur_depth : -1;
    case PS_INDEX: return cur_depth >= 2 ? cur_depth : -1;
    case PS_ROLL: return cur_depth >= 2 ? cur_depth - 2 : -1;
    case PS_COPY:
        if (idx > 0 && toks[idx - 1].kind == 1) return cur_depth - 1 + (int)toks[idx - 1].num;
        return -1;
    default: return -1;
    }
}

static bool compile_range(ps_builder *pb, const ps_tok *toks, int a, int b) {
    int i = a;
    while (i < b) {
        if (toks[i].kind == 2) {
            int c1 = find_matching_brace(toks, b, i);
            if (c1 < 0) return false;
            if (c1 + 1 < b && toks[c1 + 1].kind == 0 && toks[c1 + 1].op == PS_IF) {
                int j = pb_emit(pb, (ps_inst){ PS_IF, 0.0, 0, 0, -1 });
                if (!compile_range(pb, toks, i + 1, c1)) return false;
                pb->code[j].j1 = pb->len;
                i = c1 + 2;
                continue;
            }
            if (c1 + 1 < b && toks[c1 + 1].kind == 2) {
                int c2 = find_matching_brace(toks, b, c1 + 1);
                if (c2 >= 0 && c2 + 1 < b && toks[c2 + 1].kind == 0 && toks[c2 + 1].op == PS_IFELSE) {
                    int j = pb_emit(pb, (ps_inst){ PS_IFELSE, 0.0, 0, 0, -1 });
                    if (!compile_range(pb, toks, i + 1, c1)) return false;
                    int sf = pb_emit(pb, (ps_inst){ PS_NOP, 0.0, 0, 0, -1 });
                    pb->code[j].j1 = pb->len;
                    if (!compile_range(pb, toks, c1 + 2, c2)) return false;
                    pb->code[sf].j1 = pb->len;
                    pb->code[j].j2 = pb->len;
                    i = c2 + 2;
                    continue;
                }
            }
            return false;
        }
        if (toks[i].kind == 1) pb_emit(pb, (ps_inst){ PS_PUSH, toks[i].num, 0, 0, -1 });
        else if (toks[i].kind == 0 && toks[i].op != PS_NOP) pb_emit(pb, (ps_inst){ toks[i].op, 0.0, 0, 0, -1 });
        i++;
    }
    return true;
}

/* ============================================================================
 * Straight-Line Keyed Modular Recurrence Lifter, Finite Domain Certifier &
 * Unified ARM64 NEON / AVX2 Backend (Quotient Split + Universal Montgomery16)
 *   Detects straight-line sequences equivalent (under exact integer bivariate
 *   polynomial normalization + stack simulation) to ANY degree-<=2 Feistel round:
 *     (X, Y) -> (Y, (X + q_i * Y^2 + c_i * Y + k_i) mod p)
 *   for arbitrary Pluma rewrites, arbitrary modulus p >= 2, and arbitrary keys.
 * ============================================================================ */
typedef struct km_val {
    uint8_t kind;   /* 0=lower untouched slot, 1=exact int poly in (X,Y), 2=mod_res */
    int16_t slot;
    int64_t c[6];   /* [0]=1, [1]=X, [2]=Y, [3]=X^2, [4]=XY, [5]=Y^2 */
    int64_t mod_p;
    int64_t mod_q;
    int64_t mod_c;
    int64_t mod_k;
} km_val;

static inline bool km_in_range(int64_t v) {
    return v >= -(1LL << 46) && v <= (1LL << 46);
}

static inline bool km_is_const(const km_val *v) {
    return v->kind == 1 && v->c[1] == 0 && v->c[2] == 0 &&
           v->c[3] == 0 && v->c[4] == 0 && v->c[5] == 0;
}

static inline bool km_is_Y(const km_val *v) {
    return v->kind == 1 && v->c[0] == 0 && v->c[1] == 0 && v->c[2] == 1 &&
           v->c[3] == 0 && v->c[4] == 0 && v->c[5] == 0;
}

static inline int km_deg(const km_val *v) {
    if (v->c[3] || v->c[4] || v->c[5]) return 2;
    if (v->c[1] || v->c[2]) return 1;
    return 0;
}

static bool km_mul(const km_val *a, const km_val *b, km_val *out) {
    if (a->kind != 1 || b->kind != 1) return false;
    if (km_deg(a) + km_deg(b) > 2) return false;
    __int128 r[6];
    r[0] = (__int128)a->c[0] * b->c[0];
    r[1] = (__int128)a->c[0] * b->c[1] + (__int128)a->c[1] * b->c[0];
    r[2] = (__int128)a->c[0] * b->c[2] + (__int128)a->c[2] * b->c[0];
    r[3] = (__int128)a->c[0] * b->c[3] + (__int128)a->c[3] * b->c[0] + (__int128)a->c[1] * b->c[1];
    r[4] = (__int128)a->c[0] * b->c[4] + (__int128)a->c[4] * b->c[0] + (__int128)a->c[1] * b->c[2] + (__int128)a->c[2] * b->c[1];
    r[5] = (__int128)a->c[0] * b->c[5] + (__int128)a->c[5] * b->c[0] + (__int128)a->c[2] * b->c[2];
    memset(out, 0, sizeof(*out));
    out->kind = 1;
    for (int k = 0; k < 6; k++) {
        if (r[k] < -((__int128)1 << 46) || r[k] > ((__int128)1 << 46)) return false;
        out->c[k] = (int64_t)r[k];
    }
    return true;
}

static bool try_lift_keyed_mod_round(const ps_tok *toks, int start_i, int end_b, int depth,
                                     int *out_next_i, int64_t *out_p,
                                     int32_t *out_q, int32_t *out_c, int32_t *out_k) {
    if (depth < 2 || depth > 16 || start_i >= end_b) return false;
    km_val stk[64];
    int sp = depth;
    for (int s = 0; s < depth - 2; s++) {
        memset(&stk[s], 0, sizeof(km_val));
        stk[s].kind = 0;
        stk[s].slot = (int16_t)s;
    }
    memset(&stk[depth - 2], 0, sizeof(km_val));
    stk[depth - 2].kind = 1; stk[depth - 2].c[1] = 1; /* X */
    memset(&stk[depth - 1], 0, sizeof(km_val));
    stk[depth - 1].kind = 1; stk[depth - 1].c[2] = 1; /* Y */

    int limit = start_i + 160;
    if (limit > end_b) limit = end_b;
    int mod_at = -1;

    for (int i = start_i; i < limit; i++) {
        const ps_tok *t = &toks[i];
        if (t->kind == 1) {
            if (sp >= 64) return false;
            double v = t->num;
            if (!isfinite(v) || fabs(v) > 4e12 || trunc(v) != v) return false;
            km_val kv;
            memset(&kv, 0, sizeof(kv));
            kv.kind = 1;
            kv.c[0] = (int64_t)v;
            stk[sp++] = kv;
        } else if (t->kind == 0) {
            switch (t->op) {
            case PS_DUP:
                if (sp < 1 || sp >= 64) return false;
                stk[sp] = stk[sp - 1]; sp++;
                break;
            case PS_POP:
                if (sp < 1) return false;
                sp--;
                break;
            case PS_EXCH:
                if (sp < 2) return false;
                { km_val tmp = stk[sp - 1]; stk[sp - 1] = stk[sp - 2]; stk[sp - 2] = tmp; }
                break;
            case PS_INDEX:
                if (sp < 2 || !km_is_const(&stk[sp - 1])) return false;
                {
                    int64_t idx = stk[--sp].c[0];
                    if (idx < 0 || idx >= sp || sp >= 64) return false;
                    stk[sp] = stk[sp - 1 - (int)idx]; sp++;
                }
                break;
            case PS_COPY:
                if (sp < 1 || !km_is_const(&stk[sp - 1])) return false;
                {
                    int64_t n = stk[--sp].c[0];
                    if (n < 0 || n > sp || sp + n > 64) return false;
                    for (int k = 0; k < (int)n; k++) stk[sp + k] = stk[sp - (int)n + k];
                    sp += (int)n;
                }
                break;
            case PS_ROLL:
                if (sp < 2 || !km_is_const(&stk[sp - 1]) || !km_is_const(&stk[sp - 2])) return false;
                {
                    int64_t j = stk[--sp].c[0];
                    int64_t n = stk[--sp].c[0];
                    if (n < 0 || n > sp) return false;
                    if (n > 1) {
                        j %= n; if (j < 0) j += n;
                        km_val tmp[64];
                        for (int k = 0; k < (int)n; k++) tmp[(k + (int)j) % (int)n] = stk[sp - (int)n + k];
                        for (int k = 0; k < (int)n; k++) stk[sp - (int)n + k] = tmp[k];
                    }
                }
                break;
            case PS_ADD:
                if (sp < 2 || stk[sp - 2].kind != 1 || stk[sp - 1].kind != 1) return false;
                for (int k = 0; k < 6; k++) {
                    int64_t s = stk[sp - 2].c[k] + stk[sp - 1].c[k];
                    if (!km_in_range(s)) return false;
                    stk[sp - 2].c[k] = s;
                }
                sp--;
                break;
            case PS_SUB:
                if (sp < 2 || stk[sp - 2].kind != 1 || stk[sp - 1].kind != 1) return false;
                for (int k = 0; k < 6; k++) {
                    int64_t s = stk[sp - 2].c[k] - stk[sp - 1].c[k];
                    if (!km_in_range(s)) return false;
                    stk[sp - 2].c[k] = s;
                }
                sp--;
                break;
            case PS_NEG:
                if (sp < 1 || stk[sp - 1].kind != 1) return false;
                for (int k = 0; k < 6; k++) stk[sp - 1].c[k] = -stk[sp - 1].c[k];
                break;
            case PS_MUL:
                if (sp < 2) return false;
                {
                    km_val prod;
                    if (!km_mul(&stk[sp - 2], &stk[sp - 1], &prod)) return false;
                    stk[sp - 2] = prod;
                    sp--;
                }
                break;
            case PS_DIV:
            case PS_IDIV:
                if (sp < 2 || stk[sp - 2].kind != 1 || !km_is_const(&stk[sp - 1]) || stk[sp - 1].c[0] != 1) return false;
                sp--;
                break;
            case PS_CVR:
                if (sp < 1 || stk[sp - 1].kind != 1) return false;
                break;
            case PS_ABS:
                if (sp < 1 || stk[sp - 1].kind != 1) return false;
                for (int k = 0; k < 6; k++) if (stk[sp - 1].c[k] < 0) return false;
                break;
            case PS_MOD:
                if (sp < 2 || mod_at >= 0) return false;
                if (stk[sp - 2].kind != 1 || !km_is_const(&stk[sp - 1])) return false;
                {
                    int64_t p = stk[sp - 1].c[0];
                    if (p < 2 || p >= (1LL << 30)) return false;
                    const km_val *a = &stk[sp - 2];
                    /* Certify dividend a(X,Y) >= 0 on X,Y in [0, p-1] and fits exact binary64 integers */
                    __int128 pm1 = (__int128)(p - 1);
                    __int128 pm1_2 = pm1 * pm1;
                    __int128 min_v = (__int128)a->c[0];
                    if (a->c[1] < 0) min_v += (__int128)a->c[1] * pm1;
                    if (a->c[2] < 0) min_v += (__int128)a->c[2] * pm1;
                    if (a->c[3] < 0) min_v += (__int128)a->c[3] * pm1_2;
                    if (a->c[4] < 0) min_v += (__int128)a->c[4] * pm1_2;
                    if (a->c[5] < 0) min_v += (__int128)a->c[5] * pm1_2;
                    if (min_v < 0) return false;
                    __int128 max_abs = (__int128)llabs(a->c[0]) +
                                       ((__int128)llabs(a->c[1]) + llabs(a->c[2])) * pm1 +
                                       ((__int128)llabs(a->c[3]) + llabs(a->c[4]) + llabs(a->c[5])) * pm1_2;
                    if (max_abs >= ((__int128)1 << 52)) return false;

                    int64_t r1 = a->c[1] % p; if (r1 < 0) r1 += p;
                    int64_t r3 = a->c[3] % p; if (r3 < 0) r3 += p;
                    int64_t r4 = a->c[4] % p; if (r4 < 0) r4 += p;
                    if (r1 != 1 || r3 != 0 || r4 != 0) return false;
                    int64_t rq = a->c[5] % p; if (rq < 0) rq += p;
                    int64_t rc = a->c[2] % p; if (rc < 0) rc += p;
                    int64_t rk = a->c[0] % p; if (rk < 0) rk += p;

                    km_val res;
                    memset(&res, 0, sizeof(res));
                    res.kind = 2;
                    res.mod_p = p;
                    res.mod_q = rq;
                    res.mod_c = rc;
                    res.mod_k = rk;
                    stk[sp - 2] = res;
                    sp--;
                    mod_at = i;
                }
                break;
            default:
                return false;
            }
        } else {
            return false;
        }

        if (mod_at >= 0) {
            if (sp == depth && km_is_Y(&stk[depth - 2]) && stk[depth - 1].kind == 2) {
                bool lower_ok = true;
                for (int s = 0; s < depth - 2; s++) {
                    if (stk[s].kind != 0 || stk[s].slot != s) { lower_ok = false; break; }
                }
                if (lower_ok) {
                    *out_next_i = i + 1;
                    *out_p = stk[depth - 1].mod_p;
                    *out_q = (int32_t)stk[depth - 1].mod_q;
                    *out_c = (int32_t)stk[depth - 1].mod_c;
                    *out_k = (int32_t)stk[depth - 1].mod_k;
                    return true;
                }
            }
            if (i - mod_at >= 32) return false;
        }
    }
    return false;
}

static inline int64_t j_round_half_up(int64_t a) {
    int64_t num = a + 16384;
    return (num >= 0) ? (num / 32768) : -((-num + 32767) / 32768);
}

static int32_t mod_inv_i32(int32_t a, int32_t m) {
    int32_t t = 0, nt = 1, r = m, nr = a % m;
    if (nr < 0) nr += m;
    while (nr != 0) {
        int32_t q = r / nr;
        int32_t tmp = t - q * nt; t = nt; nt = tmp;
        tmp = r - q * nr; r = nr; nr = tmp;
    }
    if (r != 1) return 0;
    return (t < 0) ? (t + m) : t;
}

/* Universal 16-bit Montgomery SIMD certifier: covers ALL odd p in [3, 16383]
 * for arbitrary mixed quadratic (y*y) and linear (c_r*y) Feistel rounds! */
static bool certify_mont16_domain(ps_keyed_loop *K, bool has_quad, bool has_linear) {
    K->mont_ok = false;
    K->mont_use_shift = false;
    K->mont_lazy2 = false;
    K->mont_shift_s = 0;
    K->mont_k_hat = NULL;
    K->mont_c_k = NULL;
    K->mont_c_hat = NULL;
    K->mont_c_mc = NULL;
    if (!K->simd_round_ok || (K->p & 1) == 0 || K->p < 3 || K->p >= 16384 || K->n_rounds <= 0)
        return false;
    if (has_linear && !K->lin_c_centered) return false;
    int32_t p = (int32_t)K->p;
    int32_t half_p = p / 2;

    uint16_t p_inv = 1;
    for (int it = 0; it < 4; it++) p_inv = (uint16_t)((uint32_t)p_inv * (uint16_t)(2u - (uint32_t)(uint16_t)p * p_inv));
    if ((uint16_t)((uint16_t)p * p_inv) != 1u) return false;

#if PGB_ARM64
    const int r_shift = 15;
    const int32_t R_mod_p = 32768 % p;
#else
    const int r_shift = 16;
    const int32_t R_mod_p = 65536 % p;
#endif
    int32_t R_inv = mod_inv_i32(R_mod_p, p);
    if (R_inv <= 0) return false;

    int32_t m_bar = (32768 + half_p) / p;
    if (m_bar < 1 || m_bar >= 32768) return false;

    int16_t *kh = (int16_t *)malloc((size_t)K->n_rounds * sizeof(int16_t));
    int16_t *ch = (int16_t *)malloc((size_t)K->n_rounds * sizeof(int16_t));
    int16_t *ck = (int16_t *)malloc((size_t)K->n_rounds * sizeof(int16_t));
    int16_t *cmc = (int16_t *)malloc((size_t)K->n_rounds * sizeof(int16_t));
    if (!kh || !ch || !ck || !cmc) { free(kh); free(ch); free(ck); free(cmc); return false; }

    int32_t k_max_abs = 0, c_max_abs = 0;
    for (int i = 0; i < K->n_rounds; i++) {
        int32_t ki = (int32_t)(((int64_t)K->keys[i] * R_mod_p) % p);
        if (ki < 0) ki += p;
        int32_t k_cen = (ki > half_p) ? (ki - p) : ki;
        kh[i] = (int16_t)k_cen;
        uint16_t cval = (uint16_t)(0u - (uint16_t)((uint32_t)(uint16_t)kh[i] * (uint32_t)p_inv));
        ck[i] = (int16_t)cval;
        int32_t ak = k_cen < 0 ? -k_cen : k_cen;
        if (ak > k_max_abs) k_max_abs = ak;

        if (K->quad_q[i] == 0) {
            int32_t ci = (int32_t)(((int64_t)K->lin_c[i] * R_mod_p) % p);
            if (ci < 0) ci += p;
            int32_t c_cen_hat = (ci > half_p) ? (ci - p) : ci;
            ch[i] = (int16_t)c_cen_hat;
            int32_t ac = c_cen_hat < 0 ? -c_cen_hat : c_cen_hat;
            if (ac > c_max_abs) c_max_abs = ac;
            int32_t lc0 = (int32_t)K->lin_c_centered[i];
            int32_t mc = (32768 * lc0 + (lc0 >= 0 ? half_p : -half_p)) / p;
            cmc[i] = (int16_t)mc;
        } else {
            ch[i] = 0;
            cmc[i] = 0;
        }
    }

    int s_pow = 1;
    while (s_pow < 15 && (1 << s_pow) < p) s_pow++;

    /* Tier 1B-fast: Lazy-2 Montgomery16 (skip final reduction on even pairs, reduce on odd pairs!).
     * On AVX2 (r_shift=16): shift-reduced + Shoup 3-mul linear (~4.0 muls/round avg, 0 spills!).
     * On ARM64 (r_shift=15): sqrdmulh(m_bar) on odd pairs (~4.5 muls/round avg, 0 fails for 3001..4093!). */
    {
        bool lazy_use_sh = (r_shift == 16 && s_pow >= 1 && s_pow <= 14);
        int32_t D = lazy_use_sh ? (1 << s_pow) : 0;
        int32_t B0 = lazy_use_sh ? (p + 1024) : (p + 64);
        if (B0 > 12000) B0 = p;
        for (int fp = 0; fp < 10; fp++) {
            if (B0 < half_p || B0 >= 16384) break;
            int64_t y_lims[3] = { B0, 0, 0 };
            int64_t t_vals[3] = { 0, 0, 0 };
            bool ok_step = true;
            for (int st = 0; st < 3; st++) {
                int64_t Y = y_lims[st];
                if (Y >= 16384) { ok_step = false; break; }
                int64_t tm = 0;
                if (has_quad) {
                    if (Y * Y >= (1LL << 29)) { ok_step = false; break; }
                    int64_t tq = (Y * Y) / (1LL << r_shift)
                               + ((r_shift == 15) ? (int64_t)p : (int64_t)((p + 1) / 2)) + 1;
                    if (tq > tm) tm = tq;
                }
                if (has_linear) {
                    /* Shoup 3-mul exact bound (used on both AVX2 and ARM64 NEON):
                     * |c*Y - q*p| <= (0.5 + Y/65536)*p + 1 */
                    int64_t tl = (int64_t)((p + 1) / 2) + (Y * (int64_t)p) / 65536 + 2;
                    if (tl > 30000) { ok_step = false; break; }
                    if (tl > tm) tm = tl;
                }
                t_vals[st] = tm;
                if (st == 0) y_lims[1] = (int64_t)B0 + (int64_t)k_max_abs + tm;       /* B1x */
                else if (st == 1) y_lims[2] = (int64_t)B0 + (int64_t)k_max_abs + tm;  /* B1y */
            }
            if (!ok_step) break;
            int64_t B1x = y_lims[1], B1y = y_lims[2];
            int64_t r2x = B1x + (int64_t)k_max_abs + t_vals[2];
            int64_t r2y = B1y + (int64_t)k_max_abs + t_vals[0];
            int64_t rmax = (r2x > r2y) ? r2x : r2y;
            if (B1x >= 16384 || B1y >= 16384 || rmax > 32767) break;
            if (!lazy_use_sh && rmax * (int64_t)m_bar + 16384 >= (1LL << 30)) break;

            int64_t g_max = 0;
            for (int64_t r = -rmax; r <= rmax; r++) {
                int64_t g;
                if (lazy_use_sh) {
                    int64_t h = (r >= 0) ? (r >> s_pow) : -((-r + D - 1) >> s_pow);
                    g = r - (int64_t)p * h;
                } else {
                    g = r - (int64_t)p * j_round_half_up(r * (int64_t)m_bar);
                }
                int64_t ag = g < 0 ? -g : g;
                if (ag > g_max) g_max = ag;
            }
            if (g_max <= B0) {
                K->mont_ok = true;
                K->mont_lazy2 = true;
                K->mont_use_shift = lazy_use_sh;
                K->mont_shift_s = lazy_use_sh ? s_pow : 0;
                K->mont_p_inv = (int16_t)p_inv;
                K->mont_m = (int16_t)m_bar;
                K->mont_R = R_mod_p;
                K->mont_R_inv = R_inv;
                K->mont_k_hat = kh;
                K->mont_c_k = ck;
                K->mont_c_hat = ch;
                K->mont_c_mc = cmc;
                return true;
            }
            if (g_max >= 16384) break;
            B0 = (int32_t)g_max;
        }
    }

    /* Fast shift-reduced Montgomery16 (every round): replaces final mulhrs/sqrdmulh with 1-op VPSRAW / SSRA! */
    if (s_pow >= 1 && s_pow <= 14) {
        int32_t D = 1 << s_pow;
        int32_t B = p + 1024;
        if (B > 12000) B = p;
        for (int fp = 0; fp < 8; fp++) {
            if (B < half_p || B >= 16384) break;
            int64_t M_max = 0;
            if (has_quad && B > M_max) M_max = B;
            if (has_linear && c_max_abs > M_max) M_max = c_max_abs;
            if (M_max * (int64_t)B >= (1LL << 29)) break;
            int64_t t_max = (M_max * (int64_t)B) / (1LL << r_shift)
                          + ((r_shift == 15) ? (int64_t)p : (int64_t)((p + 1) / 2)) + 1;
            int64_t r_max = (r_shift == 15) ? ((int64_t)B + t_max) : ((int64_t)B + t_max + (int64_t)k_max_abs);
            if (t_max > 32767 || (int64_t)B + t_max > 32767 || r_max > 32767) break;

            int64_t g_max = 0;
            for (int64_t r = -r_max; r <= r_max; r++) {
                int64_t h = (r >= 0) ? (r >> s_pow) : -((-r + D - 1) >> s_pow);
                int64_t g = r - (int64_t)p * h;
                int64_t ag = g < 0 ? -g : g;
                if (r_shift == 15) ag += k_max_abs;
                if (ag > g_max) g_max = ag;
            }
            if (g_max <= B) {
                K->mont_ok = true;
                K->mont_use_shift = true;
                K->mont_shift_s = s_pow;
                K->mont_p_inv = (int16_t)p_inv;
                K->mont_m = (int16_t)m_bar;
                K->mont_R = R_mod_p;
                K->mont_R_inv = R_inv;
                K->mont_k_hat = kh;
                K->mont_c_k = ck;
                K->mont_c_hat = ch;
                K->mont_c_mc = cmc;
                return true;
            }
            if (g_max >= 16384) break;
            B = (int32_t)g_max;
        }
    }

    int32_t B = p + 64;
    if (B > 12000) B = p;
    for (int fp = 0; fp < 8; fp++) {
        if (B < half_p || B >= 16384) break;
        int64_t M_max = 0;
        if (has_quad && B > M_max) M_max = B;
        if (has_linear && c_max_abs > M_max) M_max = c_max_abs;
        if (M_max * (int64_t)B >= (1LL << 29)) break;
        int64_t t_max = (M_max * (int64_t)B) / (1LL << r_shift)
                      + ((r_shift == 15) ? (int64_t)p : (int64_t)((p + 1) / 2)) + 1;
        int64_t r_max = (int64_t)B + t_max + (int64_t)k_max_abs;
        if (t_max > 32767 || (int64_t)B + t_max > 32767 || r_max > 32767) break;
        if (r_max * (int64_t)m_bar + 16384 >= (1LL << 30)) break;

        int64_t g_max = 0;
        for (int64_t r = -r_max; r <= r_max; r++) {
            int64_t g = r - (int64_t)p * j_round_half_up(r * (int64_t)m_bar);
            int64_t ag = g < 0 ? -g : g;
            if (ag > g_max) g_max = ag;
        }
        if (g_max <= B) {
            K->mont_ok = true;
            K->mont_p_inv = (int16_t)p_inv;
            K->mont_m = (int16_t)m_bar;
            K->mont_R = R_mod_p;
            K->mont_R_inv = R_inv;
            K->mont_k_hat = kh;
            K->mont_c_k = ck;
            K->mont_c_hat = ch;
            K->mont_c_mc = cmc;
            return true;
        }
        if (g_max >= 16384) break;
        B = (int32_t)g_max;
    }
    free(kh);
    free(ch);
    free(ck);
    free(cmc);
    return false;
}

/* Astra Report 2 §1.4 + Quotient Split + Mixed Quad/Linear finite acceptance certifier */
static bool certify_neon5_domain(ps_keyed_loop *K) {
    K->neon5_ok = false;
    K->shift_ok = false;
    K->mont_ok = false;
    K->mont_use_shift = false;
    K->mont_lazy2 = false;
    K->c_keys = NULL;
    K->shift_kappa = NULL;
    K->shift_c = NULL;
    K->lin_c_centered = NULL;
    K->mont_k_hat = NULL;
    K->mont_c_k = NULL;
    K->mont_c_hat = NULL;
    K->mont_c_mc = NULL;
    K->has_linear = false;
    K->simd_round_ok = false;
    if (K->p < 3 || K->n_rounds <= 0) return false;

    bool has_quad = false, has_linear = false, all_simd = true;
    int32_t p = (int32_t)K->p;
    int32_t k_star = p / 2;
    int32_t c_max_abs = 0;
    for (int i = 0; i < K->n_rounds; i++) {
        if (K->quad_q[i] == 1 && K->lin_c[i] == 0) {
            has_quad = true;
        } else if (K->quad_q[i] == 0) {
            has_linear = true;
            int32_t ci = K->lin_c[i] % p;
            if (ci < 0) ci += p;
            int32_t cc = (ci > k_star) ? (ci - p) : ci;
            int32_t ac = cc < 0 ? -cc : cc;
            if (ac > c_max_abs) c_max_abs = ac;
        } else {
            all_simd = false;
            break;
        }
    }
    K->has_linear = has_linear;
    K->simd_round_ok = all_simd;
    if (!all_simd || (K->p & 1) == 0 || K->p >= 32768) return false;

    uint16_t p_inv = 1;
    for (int it = 0; it < 4; it++) p_inv = (uint16_t)((uint32_t)p_inv * (uint16_t)(2u - (uint32_t)(uint16_t)p * p_inv));
    if ((uint16_t)((uint16_t)p * p_inv) != 1u) return false;

    if (has_linear) {
        int16_t *lc = (int16_t *)malloc((size_t)K->n_rounds * sizeof(int16_t));
        if (!lc) return false;
        for (int i = 0; i < K->n_rounds; i++) {
            int32_t ci = K->lin_c[i] % p;
            if (ci < 0) ci += p;
            int32_t cc = (ci > k_star) ? (ci - p) : ci;
            lc[i] = (K->quad_q[i] == 0) ? (int16_t)cc : 0;
        }
        K->lin_c_centered = lc;
    }

    int16_t *ck = (int16_t *)malloc((size_t)K->n_rounds * sizeof(int16_t));
    if (!ck) return false;
    int32_t c_min = 32767, c_max = -32768;
    for (int i = 0; i < K->n_rounds; i++) {
        int32_t ki = (K->keys[i] > k_star) ? (K->keys[i] - p) : K->keys[i];
        int16_t ci = (int16_t)(uint16_t)((int32_t)ki * (int32_t)p_inv);
        ck[i] = ci;
        if (ci < c_min) c_min = ci;
        if (ci > c_max) c_max = ci;
    }

    int32_t m0 = (32768 + p / 2) / p;
    int32_t cands[3] = { m0, m0 - 1, m0 + 1 };
    for (int ci = 0; ci < 3; ci++) {
        int32_t m = cands[ci];
        if (m < 1 || m >= 32768) continue;
        int64_t b = (int64_t)m * (int64_t)p;
        int32_t B = k_star + (p / 2) + (int32_t)llabs(32768 - b) + 1;
        for (int fp = 0; fp < 6; fp++) {
            if (B < k_star || B >= 32768) break;
            if (has_quad && j_round_half_up((int64_t)B * (int64_t)B) >= 32768) break;
            if (has_linear) {
                int64_t plim = (int64_t)c_max_abs * (int64_t)B;
                if (j_round_half_up(plim) >= 32768 || j_round_half_up(-plim) <= -32768) break;
            }
            int64_t f_min = (1LL << 60), f_max = -(1LL << 60);
            if (has_quad) {
                for (int64_t y = 0; y <= B; y++) {
                    int64_t y2 = y * y;
                    int64_t fv = y2 - b * j_round_half_up(y2);
                    if (fv < f_min) f_min = fv;
                    if (fv > f_max) f_max = fv;
                }
            }
            if (has_linear) {
                int64_t plim = (int64_t)c_max_abs * (int64_t)B;
                int64_t q_lo = j_round_half_up(-plim);
                int64_t q_hi = j_round_half_up(plim);
                int64_t delta = 32768 - b;
                int64_t lf_min = (delta >= 0 ? delta * q_lo : delta * q_hi) - 16384;
                int64_t lf_max = (delta >= 0 ? delta * q_hi : delta * q_lo) + 16383;
                if (lf_min < f_min) f_min = lf_min;
                if (lf_max > f_max) f_max = lf_max;
            }
            int64_t r_min = f_min - B;
            int64_t r_max = f_max + B;
            if (r_min < -32768 || r_max > 32767) break;
            int64_t h_min = j_round_half_up(-(int64_t)m * r_max);
            int64_t h_max = j_round_half_up(-(int64_t)m * r_min);
            if ((int64_t)c_min + h_min < -32768 || (int64_t)c_max + h_max > 32767) break;
            int64_t g_max = 0;
            for (int64_t r = r_min; r <= r_max; r++) {
                int64_t g = r + (int64_t)p * j_round_half_up(-(int64_t)m * r);
                int64_t ag = g < 0 ? -g : g;
                if (ag > g_max) g_max = ag;
            }
            int64_t req_B = g_max + k_star;
            if (req_B <= B) {
                K->c_keys = ck;
                K->m = (int16_t)m;
                K->b_mod = (int16_t)(uint16_t)b;
                K->bound_B = (int16_t)B;
                K->neon5_ok = true;
                break;
            }
            if (req_B >= 32768) break;
            B = (int32_t)req_B;
        }
        if (K->neon5_ok) break;
    }

    /* Astra Pass 1 §2A Quotient Split Lemma verifier: exact closed-interval proof for
     * power-of-two second quotient D = 2^s (SSRA on ARM64 NEON, VPSRAW on x86_64 AVX2). */
    if (K->p >= 3 && K->p < 16384) {
        int32_t kmin = 0, kmax = 0;
        for (int i = 0; i < K->n_rounds; i++) {
            int32_t ki = K->keys[i] % p;
            if (ki < 0) ki += p;
            int32_t kap = (ki == 0) ? 0 : (ki - p);
            if (kap < kmin) kmin = kap;
            if (kap > kmax) kmax = kap;
        }
        for (int s = 14; s >= 1; s--) {
            int32_t D = 1 << s;
            int32_t ms = 32768 >> s;
            int64_t bs = (int64_t)ms * (int64_t)p;
            if (bs < 16384 || bs > 49152) continue;
            int32_t Bs = p + 64;
            for (int fp = 0; fp < 6; fp++) {
                if (Bs < p || Bs >= 32768) break;
                if (has_quad && j_round_half_up((int64_t)Bs * (int64_t)Bs) >= 32768) break;
                if (has_linear) {
                    int64_t plim = (int64_t)c_max_abs * (int64_t)Bs;
                    if (j_round_half_up(plim) >= 32768 || j_round_half_up(-plim) <= -32768) break;
                }
                int64_t f_min = (1LL << 60), f_max = -(1LL << 60);
                if (has_quad) {
                    for (int64_t y = 0; y <= Bs; y++) {
                        int64_t y2 = y * y;
                        int64_t fv = y2 - bs * j_round_half_up(y2);
                        if (fv < f_min) f_min = fv;
                        if (fv > f_max) f_max = fv;
                    }
                }
                if (has_linear) {
                    int64_t plim = (int64_t)c_max_abs * (int64_t)Bs;
                    int64_t q_lo = j_round_half_up(-plim);
                    int64_t q_hi = j_round_half_up(plim);
                    int64_t delta = 32768 - bs;
                    int64_t lf_min = (delta >= 0 ? delta * q_lo : delta * q_hi) - 16384;
                    int64_t lf_max = (delta >= 0 ? delta * q_hi : delta * q_lo) + 16383;
                    if (lf_min < f_min) f_min = lf_min;
                    if (lf_max > f_max) f_max = lf_max;
                }
                int64_t r_min = f_min - Bs;
                int64_t r_max = f_max + Bs;
                if (r_min < -32768 || r_max > 32767) break;
                int64_t z_min = (1LL << 60), z_max = -(1LL << 60);
                for (int64_t r = r_min; r <= r_max; r++) {
                    int64_t h = (r >= 0) ? (r >> s) : -((-r + D - 1) >> s);
                    int64_t g = r - (int64_t)p * h;
                    if (g < z_min) z_min = g;
                    if (g > z_max) z_max = g;
                }
                int64_t lo = z_min + kmin;
                int64_t hi = z_max + kmax;
                int64_t req_B = (-lo > hi) ? -lo : hi;
                if (req_B <= Bs) {
                    int16_t *sk = (int16_t *)malloc((size_t)K->n_rounds * sizeof(int16_t));
                    int16_t *sc = (int16_t *)malloc((size_t)K->n_rounds * sizeof(int16_t));
                    if (sk && sc) {
                        for (int i = 0; i < K->n_rounds; i++) {
                            int32_t ki = K->keys[i] % p;
                            if (ki < 0) ki += p;
                            int32_t kap = (ki == 0) ? 0 : (ki - p);
                            sk[i] = (int16_t)kap;
                            /* -p * C == kap (mod 65536) -> C = (-p_inv * kap) mod 65536 */
                            uint16_t cval = (uint16_t)(0u - (uint16_t)((uint32_t)(uint16_t)kap * (uint32_t)p_inv));
                            sc[i] = (int16_t)cval;
                        }
                        K->shift_kappa = sk;
                        K->shift_c = sc;
                        K->shift_s = s;
                        K->shift_b = (int16_t)(uint16_t)bs;
                        K->shift_ok = true;
                        break;
                    }
                    free(sk); free(sc);
                    break;
                }
                if (req_B >= 32768) break;
                Bs = (int32_t)req_B;
            }
            if (K->shift_ok) break;
        }
    }

    if (!K->neon5_ok) free(ck);

    /* Universal Tier 1B Montgomery16 certifier (covers ALL odd p in [3, 16383] where shift/neon5 fail) */
    if (!K->shift_ok) {
        certify_mont16_domain(K, has_quad, has_linear);
    }
    return K->neon5_ok || K->shift_ok || K->mont_ok;
}

#if PGB_APPLE && PGB_ARM64
static bool jit_compile_keyed_neon5(ps_keyed_loop *K) {
    if (K->has_linear || (!K->neon5_ok && !K->shift_ok)) return false;
    bool use_shift = K->shift_ok;
    uint32_t ssra_base = use_shift ? (0x4F001400u | ((uint32_t)(32 - K->shift_s) << 16)) : 0u;
    uint32_t code[1024];
    arm64_emit em = { code, 0, 1024 };

    /* Save callee-saved d8..d15 */
    a64(&em, 0x6DBC27E8u); /* stp d8,  d9,  [sp, #-64]! */
    a64(&em, 0x6D012FEAu); /* stp d10, d11, [sp, #16]   */
    a64(&em, 0x6D0237ECu); /* stp d12, d13, [sp, #32]   */
    a64(&em, 0x6D033FEEu); /* stp d14, d15, [sp, #48]   */

    /* Load replicated constants v28=b_mod, v29=-m, v30=p from [x3] */
    a64(&em, 0x3DC00060u | (0u << 10) | 28u);
    a64(&em, 0x3DC00060u | (1u << 10) | 29u);
    a64(&em, 0x3DC00060u | (2u << 10) | 30u);

    /* Load 12 X vectors (v0..v11) and 12 Y vectors (v12..v23) from [x0] */
    for (uint32_t r = 0; r < 24; r++) {
        a64(&em, 0x3DC00000u | (r << 10) | r);
    }

    a64(&em, 0xAA0103E9u); /* mov x9, x1  */
    a64(&em, 0x2A0203EAu); /* mov w10, w2 */
    int br_done = em.len;
    a64(&em, 0x3400000Au); /* cbz w10, done_lbl */

    int pair_loop = em.len;
    for (int half = 0; half < 2; half++) {
        uint32_t d_base = (half == 0) ? 0u : 12u;
        uint32_t y_base = (half == 0) ? 12u : 0u;
        for (uint32_t g = 0; g < 3; g++) {
            for (uint32_t i = 0; i < 4; i++) {
                uint32_t yj = y_base + 4u * g + i;
                uint32_t ti = 24u + i;
                a64(&em, 0x6E60B400u | (yj << 16) | (yj << 5) | ti); /* sqrdmulh ti.8h, yj.8h, yj.8h */
            }
            for (uint32_t i = 0; i < 4; i++) {
                uint32_t dj = d_base + 4u * g + i;
                uint32_t yj = y_base + 4u * g + i;
                a64(&em, 0x4E609400u | (yj << 16) | (yj << 5) | dj); /* mla dj.8h, yj.8h, yj.8h */
            }
            for (uint32_t i = 0; i < 4; i++) {
                uint32_t dj = d_base + 4u * g + i;
                uint32_t ti = 24u + i;
                a64(&em, 0x6E609400u | (28u << 16) | (ti << 5) | dj); /* mls dj.8h, ti.8h, v28.8h */
            }
            if (g < 2) a64(&em, 0x4C402538u); /* ld1 {v24.8h-v27.8h}, [x9] */
            else       a64(&em, 0x4CDF2538u); /* ld1 {v24.8h-v27.8h}, [x9], #64 */
            if (use_shift) {
                for (uint32_t i = 0; i < 4; i++) {
                    uint32_t dj = d_base + 4u * g + i;
                    uint32_t ti = 24u + i;
                    a64(&em, ssra_base | (dj << 5) | ti); /* ssra ti.8h, dj.8h, #s */
                }
                for (uint32_t i = 0; i < 4; i++) {
                    uint32_t dj = d_base + 4u * g + i;
                    uint32_t ti = 24u + i;
                    a64(&em, 0x6E609400u | (30u << 16) | (ti << 5) | dj); /* mls dj.8h, ti.8h, v30.8h */
                }
            } else {
                for (uint32_t i = 0; i < 4; i++) {
                    uint32_t dj = d_base + 4u * g + i;
                    uint32_t ti = 24u + i;
                    a64(&em, 0x6E408400u | (29u << 16) | (dj << 5) | ti); /* sqrdmlah ti.8h, dj.8h, v29.8h */
                }
                for (uint32_t i = 0; i < 4; i++) {
                    uint32_t dj = d_base + 4u * g + i;
                    uint32_t ti = 24u + i;
                    a64(&em, 0x4E609400u | (30u << 16) | (ti << 5) | dj); /* mla dj.8h, ti.8h, v30.8h */
                }
            }
        }
    }
    a64(&em, 0x7100054Au); /* subs w10, w10, #1 */
    {
        int disp = pair_loop - em.len;
        a64(&em, 0x54000001u | (((uint32_t)disp & 0x7FFFFu) << 5)); /* b.ne pair_loop */
    }

    int done_lbl = em.len;
    em.buf[br_done] |= ((uint32_t)(done_lbl - br_done) & 0x7FFFFu) << 5;

    for (uint32_t r = 0; r < 24; r++) {
        a64(&em, 0x3D800000u | (r << 10) | r);
    }

    a64(&em, 0x6D433FEEu); /* ldp d14, d15, [sp, #48] */
    a64(&em, 0x6D4237ECu); /* ldp d12, d13, [sp, #32] */
    a64(&em, 0x6D412FEAu); /* ldp d10, d11, [sp, #16] */
    a64(&em, 0x6CC427E8u); /* ldp d8,  d9,  [sp], #64 */
    a64(&em, 0xD65F03C0u); /* ret */

    size_t sz = (size_t)em.len * 4u;
    size_t alloc_sz = (sz + 4095u) & ~4095u;
    void *mem = mmap(NULL, alloc_sz, PROT_READ | PROT_WRITE | PROT_EXEC,
                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_JIT, -1, 0);
    if (mem == MAP_FAILED) return false;
    pthread_jit_write_protect_np(0);
    memcpy(mem, code, sz);
    pthread_jit_write_protect_np(1);
    sys_icache_invalidate(mem, sz);
    K->jit_mem = mem;
    K->jit_size = alloc_sz;
    K->jit_neon5_fn = (ps_keyed_neon5_fn)mem;
    return true;
}

/* Astra Pass 2 §5: Dual-issue 118-sample ARM64 JIT running 12 NEON vectors
 * (96 pixels, 5-op Quotient Split SSRA or SQRDMLAH) AND 11 scalar L1D-table chains
 * (22 scalar pixels per dual batch = 118 pixels/batch) simultaneously across
 * Firestorm's 4 NEON pipes + 6 scalar ALU / 3 load pipes! */
static bool jit_compile_keyed_neon5_dual(ps_keyed_loop *K) {
    if (K->has_linear || (!K->neon5_ok && !K->shift_ok) || K->p < 3 || K->p > 8192 || K->n_rounds < 4) return false;
    bool use_shift = K->shift_ok;
    uint32_t ssra_base = use_shift ? (0x4F001400u | ((uint32_t)(32 - K->shift_s) << 16)) : 0u;

    int32_t p = (int32_t)K->p;
    int32_t tlen = 3 * p - 2;
    uint64_t *tbl = (uint64_t *)malloc((size_t)tlen * sizeof(uint64_t));
    const uint64_t **aptrs = (const uint64_t **)malloc((size_t)K->n_rounds * sizeof(uint64_t *));
    if (!tbl || !aptrs) { free(tbl); free(aptrs); return false; }
    for (int32_t t = 0; t < tlen; t++) {
        uint32_t r = (uint32_t)(t % p);
        uint32_t r2 = (uint32_t)(((uint64_t)r * r) % (uint32_t)p);
        tbl[t] = (uint64_t)r | ((uint64_t)r2 << 32);
    }
    for (int i = 0; i < K->n_rounds; i++) {
        int32_t ki = K->keys[i] % p;
        if (ki < 0) ki += p;
        aptrs[i] = &tbl[ki];
    }

    uint32_t code[1024];
    arm64_emit em = { code, 0, 1024 };

    /* 160-byte aligned stack frame: [sp+0..63]=d8..d15, [sp+64..143]=x19..x28, [sp+144]=x0 */
    a64(&em, 0x6DB627E8u); /* stp d8,  d9,  [sp, #-160]! (-160/8 = -20 = 0x6C) */
    a64(&em, 0x6D012FEAu); /* stp d10, d11, [sp, #16]  */
    a64(&em, 0x6D0237ECu); /* stp d12, d13, [sp, #32]  */
    a64(&em, 0x6D033FEEu); /* stp d14, d15, [sp, #48]  */
    a64(&em, 0xA90453F3u); /* stp x19, x20, [sp, #64]  */
    a64(&em, 0xA9055BF5u); /* stp x21, x22, [sp, #80]  */
    a64(&em, 0xA90663F7u); /* stp x23, x24, [sp, #96]  */
    a64(&em, 0xA9076BF9u); /* stp x25, x26, [sp, #112] */
    a64(&em, 0xA90873FBu); /* stp x27, x28, [sp, #128] */
    a64(&em, 0xF9000000u | (18u << 10) | (31u << 5) | 0u); /* str x0, [sp, #144] */

    /* Load NEON replicated constants from [x3], copy x1->x9, w2->w10 BEFORE loading SX/SY! */
    a64(&em, 0x3DC00060u | (0u << 10) | 28u);
    a64(&em, 0x3DC00060u | (1u << 10) | 29u);
    a64(&em, 0x3DC00060u | (2u << 10) | 30u);
    for (uint32_t r = 0; r < 24; r++) {
        a64(&em, 0x3DC00000u | (r << 10) | r);
    }
    a64(&em, 0xAA0103E9u); /* mov x9, x1  */
    a64(&em, 0x2A0203EAu); /* mov w10, w2 */

    /* 11 scalar pixel pairs (22 samples per dual batch!) in GP regs disjoint from {x4,x5,x9,x10,x16,x17,x18,x29..x31} */
    static const uint32_t sx[11] = { 1, 2, 3, 6, 7, 8, 11, 12, 13, 14, 0 };
    static const uint32_t sy[11] = { 15, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28 };
    for (uint32_t k = 0; k < 11; k++) {
        a64(&em, 0xF9400000u | (k << 10) | (4u << 5) | sx[k]);           /* ldr sx[k], [x4, #k*8] */
        a64(&em, 0xF9400000u | ((11u + k) << 10) | (4u << 5) | sy[k]);   /* ldr sy[k], [x4, #(11+k)*8] */
    }

    int br_done = em.len;
    a64(&em, 0x3400000Au); /* cbz w10, done_lbl */

    int pair_loop = em.len;
    for (int half = 0; half < 2; half++) {
        uint32_t d_base = (half == 0) ? 0u : 12u;
        uint32_t y_base = (half == 0) ? 12u : 0u;

        /* Start scalar round 0 (updates sx[0..10] from sx[k] + (sy[k]>>32)) */
        a64(&em, 0xF8408400u | (5u << 5) | 16u); /* ldr x16, [x5], #8 */

        /* Hoist all 12 independent MLA ops first (zero temp regs!) staggered with g=0 sqrdmulh
         * so g=0..2 never stall on intra-group serial dependence! */
        for (uint32_t i = 0; i < 4; i++) {
            uint32_t yj = y_base + i;
            a64(&em, 0x6E60B400u | (yj << 16) | (yj << 5) | (24u + i)); /* sqrdmulh g=0 */
        }
        for (uint32_t k = 0; k < 4; k++) {
            a64(&em, 0x8B408000u | (sy[k] << 16) | (sx[k] << 5) | 17u);
            a64(&em, 0xF8605800u | (17u << 16) | (16u << 5) | sx[k]);
        }
        for (uint32_t i = 0; i < 12; i++) {
            uint32_t dj = d_base + i, yj = y_base + i;
            a64(&em, 0x4E609400u | (yj << 16) | (yj << 5) | dj); /* mla all 12 vectors! */
        }

        for (uint32_t g = 0; g < 3; g++) {
            if (g > 0) {
                for (uint32_t i = 0; i < 4; i++) {
                    uint32_t yj = y_base + 4u * g + i;
                    a64(&em, 0x6E60B400u | (yj << 16) | (yj << 5) | (24u + i)); /* sqrdmulh g */
                }
            }
            if (g == 1) {
                for (uint32_t k = 4; k < 11; k++) {
                    a64(&em, 0x8B408000u | (sy[k] << 16) | (sx[k] << 5) | 17u);
                    a64(&em, 0xF8605800u | (17u << 16) | (16u << 5) | sx[k]);
                }
            } else if (g == 2) {
                /* Start scalar round 1 (updates sy[0..10] from sy[k] + (sx[k]>>32)) */
                a64(&em, 0xF8408400u | (5u << 5) | 16u); /* ldr x16, [x5], #8 */
                for (uint32_t k = 0; k < 6; k++) {
                    a64(&em, 0x8B408000u | (sx[k] << 16) | (sy[k] << 5) | 17u);
                    a64(&em, 0xF8605800u | (17u << 16) | (16u << 5) | sy[k]);
                }
            }
            for (uint32_t i = 0; i < 4; i++) {
                uint32_t dj = d_base + 4u * g + i;
                uint32_t ti = 24u + i;
                a64(&em, 0x6E609400u | (28u << 16) | (ti << 5) | dj); /* mls dj.8h, ti.8h, v28.8h */
            }
            if (g < 2) a64(&em, 0x4C402538u); /* ld1 {v24.8h-v27.8h}, [x9] */
            else       a64(&em, 0x4CDF2538u); /* ld1 {v24.8h-v27.8h}, [x9], #64 */
            if (use_shift) {
                for (uint32_t i = 0; i < 4; i++) {
                    uint32_t dj = d_base + 4u * g + i;
                    uint32_t ti = 24u + i;
                    a64(&em, ssra_base | (dj << 5) | ti); /* ssra ti.8h, dj.8h, #s */
                }
                if (g == 2) {
                    for (uint32_t k = 6; k < 11; k++) {
                        a64(&em, 0x8B408000u | (sx[k] << 16) | (sy[k] << 5) | 17u);
                        a64(&em, 0xF8605800u | (17u << 16) | (16u << 5) | sy[k]);
                    }
                }
                for (uint32_t i = 0; i < 4; i++) {
                    uint32_t dj = d_base + 4u * g + i;
                    uint32_t ti = 24u + i;
                    a64(&em, 0x6E609400u | (30u << 16) | (ti << 5) | dj); /* mls dj.8h, ti.8h, v30.8h */
                }
            } else {
                for (uint32_t i = 0; i < 4; i++) {
                    uint32_t dj = d_base + 4u * g + i;
                    uint32_t ti = 24u + i;
                    a64(&em, 0x6E408400u | (29u << 16) | (dj << 5) | ti); /* sqrdmlah ti.8h, dj.8h, v29.8h */
                }
                if (g == 2) {
                    for (uint32_t k = 6; k < 11; k++) {
                        a64(&em, 0x8B408000u | (sx[k] << 16) | (sy[k] << 5) | 17u);
                        a64(&em, 0xF8605800u | (17u << 16) | (16u << 5) | sy[k]);
                    }
                }
                for (uint32_t i = 0; i < 4; i++) {
                    uint32_t dj = d_base + 4u * g + i;
                    uint32_t ti = 24u + i;
                    a64(&em, 0x4E609400u | (30u << 16) | (ti << 5) | dj); /* mla dj.8h, ti.8h, v30.8h */
                }
            }
        }
    }
    a64(&em, 0x7100054Au); /* subs w10, w10, #1 */
    {
        int disp = pair_loop - em.len;
        a64(&em, 0x54000001u | (((uint32_t)disp & 0x7FFFFu) << 5)); /* b.ne pair_loop */
    }

    int done_lbl = em.len;
    em.buf[br_done] |= ((uint32_t)(done_lbl - br_done) & 0x7FFFFu) << 5;

    for (uint32_t k = 0; k < 11; k++) {
        a64(&em, 0xF9000000u | (k << 10) | (4u << 5) | sx[k]);           /* str sx[k], [x4, #k*8] */
        a64(&em, 0xF9000000u | ((11u + k) << 10) | (4u << 5) | sy[k]);   /* str sy[k], [x4, #(11+k)*8] */
    }
    a64(&em, 0xF9400000u | (18u << 10) | (31u << 5) | 0u); /* ldr x0, [sp, #144] */
    for (uint32_t r = 0; r < 24; r++) {
        a64(&em, 0x3D800000u | (r << 10) | r);
    }

    a64(&em, 0xA94873FBu); /* ldp x27, x28, [sp, #128] */
    a64(&em, 0xA9476BF9u); /* ldp x25, x26, [sp, #112] */
    a64(&em, 0xA94663F7u); /* ldp x23, x24, [sp, #96]  */
    a64(&em, 0xA9455BF5u); /* ldp x21, x22, [sp, #80]  */
    a64(&em, 0xA94453F3u); /* ldp x19, x20, [sp, #64]  */
    a64(&em, 0x6D433FEEu); /* ldp d14, d15, [sp, #48]  */
    a64(&em, 0x6D4237ECu); /* ldp d12, d13, [sp, #32]  */
    a64(&em, 0x6D412FEAu); /* ldp d10, d11, [sp, #16]  */
    a64(&em, 0x6CCA27E8u); /* ldp d8,  d9,  [sp], #160 (+160/8 = +20 = 0x14) */
    a64(&em, 0xD65F03C0u); /* ret */

    size_t sz = (size_t)em.len * 4u;
    size_t alloc_sz = (sz + 4095u) & ~4095u;
    void *mem = mmap(NULL, alloc_sz, PROT_READ | PROT_WRITE | PROT_EXEC,
                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_JIT, -1, 0);
    if (mem == MAP_FAILED) { free(tbl); free(aptrs); return false; }
    pthread_jit_write_protect_np(0);
    memcpy(mem, code, sz);
    pthread_jit_write_protect_np(1);
    sys_icache_invalidate(mem, sz);
    K->sc_table = tbl;
    K->sc_A_ptrs = aptrs;
    K->jit_dual_mem = mem;
    K->jit_dual_size = alloc_sz;
    K->jit_dual_fn = (ps_keyed_neon5_dual_fn)mem;
    return true;
}

/* Branchless 64-sample (8-vector, 4-wide ILP) ARM64 NEON Quotient-Split JIT for mixed
 * quadratic (y*y) + linear (c_r*y) Feistel rounds when shift_ok is certified.
 * ABI: x0=xy[128] (8 X + 8 Y vecs), x1=r_tile (48B/round: [shift_c, m_and, m_or]),
 *      w2=n_pairs, x3=consts ([shift_b, 0, p]). */
static bool jit_compile_keyed_neon5_mixed(ps_keyed_loop *K) {
    if (!K->shift_ok || !K->has_linear) return false;
    uint32_t ssra_base = 0x4F001400u | ((uint32_t)(32 - K->shift_s) << 16);
    uint32_t code[1024];
    arm64_emit em = { code, 0, 1024 };

    a64(&em, 0x6DBC27E8u); /* stp d8,  d9,  [sp, #-64]! */
    a64(&em, 0x6D012FEAu); /* stp d10, d11, [sp, #16]   */
    a64(&em, 0x6D0237ECu); /* stp d12, d13, [sp, #32]   */
    a64(&em, 0x6D033FEEu); /* stp d14, d15, [sp, #48]   */

    /* v28 = shift_b, v30 = p */
    a64(&em, 0x3DC00060u | (0u << 10) | 28u);
    a64(&em, 0x3DC00060u | (2u << 10) | 30u);

    /* Load 8 X vecs (v0..v7) and 8 Y vecs (v8..v15) from [x0] */
    for (uint32_t r = 0; r < 16; r++) {
        a64(&em, 0x3DC00000u | (r << 10) | r);
    }

    a64(&em, 0xAA0103E9u); /* mov x9, x1  */
    a64(&em, 0x2A0203EAu); /* mov w10, w2 */
    int br_done = em.len;
    a64(&em, 0x3400000Au); /* cbz w10, done_lbl */

    int pair_loop = em.len;
    for (int half = 0; half < 2; half++) {
        uint32_t d_base = (half == 0) ? 0u : 8u;
        uint32_t y_base = (half == 0) ? 8u : 0u;
        /* Load per-round replicated v24=shift_c, v25=m_and, v26=m_or; advance x9 += 48 */
        a64(&em, 0x3DC00000u | (0u << 10) | (9u << 5) | 24u);
        a64(&em, 0x3DC00000u | (1u << 10) | (9u << 5) | 25u);
        a64(&em, 0x3DC00000u | (2u << 10) | (9u << 5) | 26u);
        a64(&em, 0x9100C129u); /* add x9, x9, #48 */

        for (uint32_t g = 0; g < 2; g++) {
            for (uint32_t i = 0; i < 4; i++) {
                uint32_t yj = y_base + 4u * g + i;
                uint32_t mi = 16u + i;
                a64(&em, 0x4E201C00u | (25u << 16) | (yj << 5) | mi); /* and mi.16b, yj.16b, v25.16b */
            }
            for (uint32_t i = 0; i < 4; i++) {
                uint32_t mi = 16u + i;
                a64(&em, 0x4EA01C00u | (26u << 16) | (mi << 5) | mi); /* orr mi.16b, mi.16b, v26.16b */
            }
            for (uint32_t i = 0; i < 4; i++) {
                uint32_t yj = y_base + 4u * g + i;
                uint32_t mi = 16u + i, ti = 20u + i;
                a64(&em, 0x6E60B400u | (mi << 16) | (yj << 5) | ti); /* sqrdmulh ti.8h, yj.8h, mi.8h */
            }
            for (uint32_t i = 0; i < 4; i++) {
                uint32_t dj = d_base + 4u * g + i;
                uint32_t yj = y_base + 4u * g + i;
                uint32_t mi = 16u + i;
                a64(&em, 0x4E609400u | (mi << 16) | (yj << 5) | dj); /* mla dj.8h, yj.8h, mi.8h */
            }
            for (uint32_t i = 0; i < 4; i++) {
                uint32_t dj = d_base + 4u * g + i;
                uint32_t ti = 20u + i;
                a64(&em, 0x6E609400u | (28u << 16) | (ti << 5) | dj); /* mls dj.8h, ti.8h, v28.8h */
            }
            for (uint32_t i = 0; i < 4; i++) {
                uint32_t ti = 20u + i;
                a64(&em, 0x4EA01C00u | (24u << 16) | (24u << 5) | ti); /* mov ti.16b, v24.16b */
            }
            for (uint32_t i = 0; i < 4; i++) {
                uint32_t dj = d_base + 4u * g + i;
                uint32_t ti = 20u + i;
                a64(&em, ssra_base | (dj << 5) | ti); /* ssra ti.8h, dj.8h, #s */
            }
            for (uint32_t i = 0; i < 4; i++) {
                uint32_t dj = d_base + 4u * g + i;
                uint32_t ti = 20u + i;
                a64(&em, 0x6E609400u | (30u << 16) | (ti << 5) | dj); /* mls dj.8h, ti.8h, v30.8h */
            }
        }
    }
    a64(&em, 0x7100054Au); /* subs w10, w10, #1 */
    {
        int disp = pair_loop - em.len;
        a64(&em, 0x54000001u | (((uint32_t)disp & 0x7FFFFu) << 5)); /* b.ne pair_loop */
    }

    int done_lbl = em.len;
    em.buf[br_done] |= ((uint32_t)(done_lbl - br_done) & 0x7FFFFu) << 5;

    for (uint32_t r = 0; r < 16; r++) {
        a64(&em, 0x3D800000u | (r << 10) | r);
    }

    a64(&em, 0x6D433FEEu);
    a64(&em, 0x6D4237ECu);
    a64(&em, 0x6D412FEAu);
    a64(&em, 0x6CC427E8u);
    a64(&em, 0xD65F03C0u);

    if (em.len >= em.cap) return false;
    size_t sz = (size_t)em.len * 4u;
    size_t alloc_sz = (sz + 4095u) & ~4095u;
    void *mem = mmap(NULL, alloc_sz, PROT_READ | PROT_WRITE | PROT_EXEC,
                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_JIT, -1, 0);
    if (mem == MAP_FAILED) return false;
    pthread_jit_write_protect_np(0);
    memcpy(mem, code, sz);
    pthread_jit_write_protect_np(1);
    sys_icache_invalidate(mem, sz);
    K->jit_mixed_mem = mem;
    K->jit_mixed_size = alloc_sz;
    K->jit_mixed_fn = (ps_keyed_neon5_fn)mem;
    return true;
}

/* Universal 64-sample (8-vector, 4-wide ILP) ARM64 NEON 16-bit Montgomery (R=32768) JIT.
 * Handles EVERY odd modulus p in [3, 16383] and ANY mix of quadratic + linear Feistel rounds!
 * ABI: x0=xy[128] (8 X_hat + 8 Y_hat vecs), x1=r_tile (48B/round: [k_hat, m_and, m_or]),
 *      w2=n_pairs, x3=consts ([p_inv, m_bar, p]). */
static bool jit_compile_keyed_mont16(ps_keyed_loop *K) {
    if (!K->mont_ok) return false;
    bool use_lazy2 = K->mont_lazy2;
    bool use_sh = !use_lazy2 && K->mont_use_shift;
    uint32_t ssra_base = use_sh ? (0x4F001400u | ((uint32_t)(32 - K->mont_shift_s) << 16)) : 0u;
    uint32_t code[1024];
    arm64_emit em = { code, 0, 1024 };

    a64(&em, 0x6DBC27E8u); /* stp d8,  d9,  [sp, #-64]! */
    a64(&em, 0x6D012FEAu); /* stp d10, d11, [sp, #16]   */
    a64(&em, 0x6D0237ECu); /* stp d12, d13, [sp, #32]   */
    a64(&em, 0x6D033FEEu); /* stp d14, d15, [sp, #48]   */

    /* v28 = p_inv, v29 = m_bar, v30 = p */
    a64(&em, 0x3DC00060u | (0u << 10) | 28u);
    a64(&em, 0x3DC00060u | (1u << 10) | 29u);
    a64(&em, 0x3DC00060u | (2u << 10) | 30u);

    for (uint32_t r = 0; r < 16; r++) {
        a64(&em, 0x3DC00000u | (r << 10) | r);
    }

    a64(&em, 0xAA0103E9u); /* mov x9, x1  */
    a64(&em, 0x2A0203EAu); /* mov w10, w2 */
    int br_done = em.len;
    a64(&em, 0x3400000Au); /* cbz w10, done_lbl */

    int pair_loop = em.len;
    int n_subpairs = use_lazy2 ? 2 : 1;
    for (int sp = 0; sp < n_subpairs; sp++) {
        bool do_reduce = !use_lazy2 || (sp == 1);
        for (int half = 0; half < 2; half++) {
            uint32_t d_base = (half == 0) ? 0u : 8u;
            uint32_t y_base = (half == 0) ? 8u : 0u;
            a64(&em, 0x3DC00000u | (0u << 10) | (9u << 5) | 24u); /* v24 = k_hat (or mont_c_k) */
            if (K->has_linear) {
                a64(&em, 0x3DC00000u | (1u << 10) | (9u << 5) | 25u); /* v25 = m_and */
                a64(&em, 0x3DC00000u | (2u << 10) | (9u << 5) | 26u); /* v26 = m_or  */
            }
            a64(&em, 0x9100C129u); /* add x9, x9, #48 */

            for (uint32_t g = 0; g < 2; g++) {
                if (K->has_linear) {
                    for (uint32_t i = 0; i < 4; i++) {
                        uint32_t yj = y_base + 4u * g + i;
                        uint32_t mi = 16u + i;
                        a64(&em, 0x4E201C00u | (25u << 16) | (yj << 5) | mi); /* and mi, yj, v25 */
                    }
                    for (uint32_t i = 0; i < 4; i++) {
                        uint32_t mi = 16u + i;
                        a64(&em, 0x4EA01C00u | (26u << 16) | (mi << 5) | mi); /* orr mi, mi, v26 */
                    }
                    for (uint32_t i = 0; i < 4; i++) {
                        uint32_t yj = y_base + 4u * g + i;
                        uint32_t mi = 16u + i, ti = 20u + i;
                        a64(&em, 0x4E609C00u | (yj << 16) | (mi << 5) | ti); /* mul ti.8h, mi.8h, yj.8h */
                    }
                    for (uint32_t i = 0; i < 4; i++) {
                        uint32_t yj = y_base + 4u * g + i;
                        uint32_t mi = 16u + i;
                        a64(&em, 0x6E60B400u | (yj << 16) | (mi << 5) | mi); /* sqrdmulh mi.8h, mi.8h, yj.8h */
                    }
                } else {
                    for (uint32_t i = 0; i < 4; i++) {
                        uint32_t yj = y_base + 4u * g + i;
                        uint32_t ti = 20u + i;
                        a64(&em, 0x4E609C00u | (yj << 16) | (yj << 5) | ti); /* mul ti.8h, yj.8h, yj.8h */
                    }
                    for (uint32_t i = 0; i < 4; i++) {
                        uint32_t yj = y_base + 4u * g + i;
                        uint32_t mi = 16u + i;
                        a64(&em, 0x6E60B400u | (yj << 16) | (yj << 5) | mi); /* sqrdmulh mi.8h, yj.8h, yj.8h */
                    }
                }
                for (uint32_t i = 0; i < 4; i++) {
                    uint32_t ti = 20u + i;
                    a64(&em, 0x4E609C00u | (28u << 16) | (ti << 5) | ti); /* mul ti.8h, ti.8h, v28(p_inv) */
                }
                for (uint32_t i = 0; i < 4; i++) {
                    uint32_t ti = 20u + i;
                    a64(&em, 0x6E60B400u | (30u << 16) | (ti << 5) | ti); /* sqrdmulh ti.8h, ti.8h, v30(p) */
                }
                for (uint32_t i = 0; i < 4; i++) {
                    uint32_t mi = 16u + i, ti = 20u + i;
                    a64(&em, 0x6E608400u | (ti << 16) | (mi << 5) | mi); /* sub mi.8h, mi.8h, ti.8h */
                }
                if (!do_reduce) {
                    for (uint32_t i = 0; i < 4; i++) {
                        uint32_t dj = d_base + 4u * g + i;
                        a64(&em, 0x4E608400u | (24u << 16) | (dj << 5) | dj); /* add dj.8h, dj.8h, v24(k_hat) */
                    }
                    for (uint32_t i = 0; i < 4; i++) {
                        uint32_t dj = d_base + 4u * g + i;
                        uint32_t mi = 16u + i;
                        a64(&em, 0x4E608400u | (mi << 16) | (dj << 5) | dj); /* add dj.8h, dj.8h, mi.8h */
                    }
                } else if (use_sh) {
                    for (uint32_t i = 0; i < 4; i++) {
                        uint32_t dj = d_base + 4u * g + i;
                        uint32_t mi = 16u + i;
                        a64(&em, 0x4E608400u | (mi << 16) | (dj << 5) | dj); /* add dj.8h, dj.8h, mi.8h */
                    }
                    for (uint32_t i = 0; i < 4; i++) {
                        uint32_t ti = 20u + i;
                        a64(&em, 0x4EA01C00u | (24u << 16) | (24u << 5) | ti); /* mov ti.16b, v24(mont_c_k) */
                    }
                    for (uint32_t i = 0; i < 4; i++) {
                        uint32_t dj = d_base + 4u * g + i;
                        uint32_t ti = 20u + i;
                        a64(&em, ssra_base | (dj << 5) | ti); /* ssra ti.8h, dj.8h, #s */
                    }
                    for (uint32_t i = 0; i < 4; i++) {
                        uint32_t dj = d_base + 4u * g + i;
                        uint32_t ti = 20u + i;
                        a64(&em, 0x6E609400u | (30u << 16) | (ti << 5) | dj); /* mls dj.8h, ti.8h, v30(p) */
                    }
                } else {
                    for (uint32_t i = 0; i < 4; i++) {
                        uint32_t dj = d_base + 4u * g + i;
                        a64(&em, 0x4E608400u | (24u << 16) | (dj << 5) | dj); /* add dj.8h, dj.8h, v24(k_hat) */
                    }
                    for (uint32_t i = 0; i < 4; i++) {
                        uint32_t dj = d_base + 4u * g + i;
                        uint32_t mi = 16u + i;
                        a64(&em, 0x4E608400u | (mi << 16) | (dj << 5) | dj); /* add dj.8h, dj.8h, mi.8h */
                    }
                    for (uint32_t i = 0; i < 4; i++) {
                        uint32_t dj = d_base + 4u * g + i;
                        uint32_t ti = 20u + i;
                        a64(&em, 0x6E60B400u | (29u << 16) | (dj << 5) | ti); /* sqrdmulh ti.8h, dj.8h, v29(m_bar) */
                    }
                    for (uint32_t i = 0; i < 4; i++) {
                        uint32_t dj = d_base + 4u * g + i;
                        uint32_t ti = 20u + i;
                        a64(&em, 0x6E609400u | (30u << 16) | (ti << 5) | dj); /* mls dj.8h, ti.8h, v30(p) */
                    }
                }
            }
        }
    }
    a64(&em, 0x7100054Au); /* subs w10, w10, #1 */
    {
        int disp = pair_loop - em.len;
        a64(&em, 0x54000001u | (((uint32_t)disp & 0x7FFFFu) << 5)); /* b.ne pair_loop */
    }

    int done_lbl = em.len;
    em.buf[br_done] |= ((uint32_t)(done_lbl - br_done) & 0x7FFFFu) << 5;

    for (uint32_t r = 0; r < 16; r++) {
        a64(&em, 0x3D800000u | (r << 10) | r);
    }

    a64(&em, 0x6D433FEEu);
    a64(&em, 0x6D4237ECu);
    a64(&em, 0x6D412FEAu);
    a64(&em, 0x6CC427E8u);
    a64(&em, 0xD65F03C0u);

    if (em.len >= em.cap) return false;
    size_t sz = (size_t)em.len * 4u;
    size_t alloc_sz = (sz + 4095u) & ~4095u;
    void *mem = mmap(NULL, alloc_sz, PROT_READ | PROT_WRITE | PROT_EXEC,
                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_JIT, -1, 0);
    if (mem == MAP_FAILED) return false;
    pthread_jit_write_protect_np(0);
    memcpy(mem, code, sz);
    pthread_jit_write_protect_np(1);
    sys_icache_invalidate(mem, sz);
    K->jit_mont_mem = mem;
    K->jit_mont_size = alloc_sz;
    K->jit_mont_fn = (ps_keyed_neon5_fn)mem;
    return true;
}
#endif

static void exec_keyed_loop_scalar(const ps_keyed_loop *K, double *top2) {
    int64_t x = (int64_t)top2[0];
    int64_t y = (int64_t)top2[1];
    int64_t p = K->p;
    const int32_t *keys = K->keys;
    const int32_t *lin_c = K->lin_c;
    const int32_t *quad_q = K->quad_q;
    int nr = K->n_rounds;
    if (K->simd_round_ok && p < 32768 && x >= 0 && x < p && y >= 0 && y < p) {
        uint32_t ux = (uint32_t)x, uy = (uint32_t)y, up = (uint32_t)p;
        uint64_t inv = ((1ULL << 48) + (uint64_t)up - 1u) / (uint64_t)up;
        for (int i = 0; i < nr; i++) {
            uint32_t mul_term = quad_q[i] ? (uy * uy) : ((uint32_t)lin_c[i] * uy);
            uint32_t a = ux + mul_term + (uint32_t)keys[i];
            uint32_t q = (uint32_t)(((uint64_t)a * inv) >> 48);
            uint32_t r = a - q * up;
            if ((int32_t)r < 0) r += up;
            if (r >= up) r -= up;
            ux = uy;
            uy = r;
        }
        top2[0] = (double)ux;
        top2[1] = (double)uy;
        return;
    }
    for (int i = 0; i < nr; i++) {
        __int128 acc = (__int128)x + (__int128)quad_q[i] * y * y + (__int128)lin_c[i] * y + (__int128)keys[i];
        int64_t nxt = (int64_t)(acc % p);
        if (nxt < 0) nxt += p;
        x = y;
        y = nxt;
    }
    top2[0] = (double)x;
    top2[1] = (double)y;
}

static void free_keyed_loop(ps_keyed_loop *K) {
    free(K->keys);
    free(K->lin_c);
    free(K->quad_q);
    free(K->lin_c_centered);
    free(K->c_keys);
    free(K->shift_kappa);
    free(K->shift_c);
    free(K->mont_k_hat);
    free(K->mont_c_k);
    free(K->mont_c_hat);
    free(K->mont_c_mc);
    free(K->sc_table);
    free(K->sc_A_ptrs);
    if (K->jit_mem) munmap(K->jit_mem, K->jit_size);
    if (K->jit_mixed_mem) munmap(K->jit_mixed_mem, K->jit_mixed_size);
    if (K->jit_mont_mem) munmap(K->jit_mont_mem, K->jit_mont_size);
    if (K->jit_dual_mem) munmap(K->jit_dual_mem, K->jit_dual_size);
}

static bool compile_straight_keyed(ps_builder *pb, const ps_tok *toks, int a, int b, int n_in) {
    int i = a, depth = n_in;
    while (i < b) {
        if (toks[i].kind == 2) {
            return compile_range(pb, toks, i, b);
        }
        if (depth >= 2 && depth <= 16) {
            int next_i = 0;
            int64_t p0 = 0;
            int32_t q0 = 0, c0 = 0, k0 = 0;
            if (try_lift_keyed_mod_round(toks, i, b, depth, &next_i, &p0, &q0, &c0, &k0)) {
                int cap = 256, n_rounds = 0;
                int32_t *keys = (int32_t *)malloc((size_t)cap * sizeof(int32_t));
                int32_t *lin_c = (int32_t *)malloc((size_t)cap * sizeof(int32_t));
                int32_t *quad_q = (int32_t *)malloc((size_t)cap * sizeof(int32_t));
                if (!keys || !lin_c || !quad_q) { free(keys); free(lin_c); free(quad_q); return false; }
                keys[n_rounds] = k0;
                lin_c[n_rounds] = c0;
                quad_q[n_rounds] = q0;
                n_rounds++;
                int cur = next_i;
                while (cur < b) {
                    int ni = 0; int64_t pi = 0; int32_t qi = 0, ci = 0, ki = 0;
                    if (!try_lift_keyed_mod_round(toks, cur, b, depth, &ni, &pi, &qi, &ci, &ki) || pi != p0) break;
                    if (n_rounds >= cap) {
                        cap *= 2;
                        int32_t *nk = (int32_t *)realloc(keys, (size_t)cap * sizeof(int32_t));
                        int32_t *nc = (int32_t *)realloc(lin_c, (size_t)cap * sizeof(int32_t));
                        int32_t *nq = (int32_t *)realloc(quad_q, (size_t)cap * sizeof(int32_t));
                        if (!nk || !nc || !nq) {
                            free(nk ? nk : keys);
                            free(nc ? nc : lin_c);
                            free(nq ? nq : quad_q);
                            return false;
                        }
                        keys = nk; lin_c = nc; quad_q = nq;
                    }
                    keys[n_rounds] = ki;
                    lin_c[n_rounds] = ci;
                    quad_q[n_rounds] = qi;
                    n_rounds++;
                    cur = ni;
                }
                if (n_rounds >= 8) {
                    if (pb->n_keyed_loops >= pb->keyed_cap) {
                        pb->keyed_cap = pb->keyed_cap ? pb->keyed_cap * 2 : 4;
                        pb->keyed_loops = (ps_keyed_loop *)realloc(pb->keyed_loops, (size_t)pb->keyed_cap * sizeof(ps_keyed_loop));
                    }
                    int kidx = pb->n_keyed_loops++;
                    ps_keyed_loop *K = &pb->keyed_loops[kidx];
                    memset(K, 0, sizeof(*K));
                    K->p = p0;
                    K->n_rounds = n_rounds;
                    K->keys = keys;
                    K->lin_c = lin_c;
                    K->quad_q = quad_q;
                    certify_neon5_domain(K);
                    pb_emit(pb, (ps_inst){ PS_KEYED_MOD_LOOP, 0.0, n_rounds, 0, kidx });
                    i = cur;
                    continue;
                }
                free(keys); free(lin_c); free(quad_q);
            }
        }
        if (toks[i].kind == 1) pb_emit(pb, (ps_inst){ PS_PUSH, toks[i].num, 0, 0, -1 });
        else if (toks[i].kind == 0 && toks[i].op != PS_NOP) pb_emit(pb, (ps_inst){ toks[i].op, 0.0, 0, 0, -1 });
        depth = track_op_delta(toks, i, depth);
        i++;
    }
    return true;
}

static bool compile_top_level(ps_builder *pb, const ps_tok *toks, int a, int b, int n_in) {
    int if_count = 0;
    for (int i = a; i < b; i++) {
        if (toks[i].kind == 2) {
            int c = find_matching_brace(toks, b, i);
            if (c < 0) return false;
            if (c + 1 < b && toks[c + 1].kind == 0 && toks[c + 1].op == PS_IF) if_count++;
            i = c;
        }
    }
    if (if_count < 2) {
        if ((b - a) >= 64) {
            return compile_straight_keyed(pb, toks, a, b, n_in);
        }
        return compile_range(pb, toks, a, b);
    }

    int i = a, depth = n_in;
    int seg_tok = a, seg_code = pb->len, seg_depth = n_in;

    while (i < b) {
        if (toks[i].kind == 2) {
            int c1 = find_matching_brace(toks, b, i);
            if (c1 < 0) return false;
            if (c1 + 1 < b && toks[c1 + 1].kind == 0 && toks[c1 + 1].op == PS_IF) {
                int b0 = i + 1, b1 = c1;
                int matched = -1, chosen_depth = seg_depth;
                int try_c0 = seg_tok, try_depth = seg_depth, try_code = seg_code;
                for (int att = 0; att < 16 && try_c0 < i; att++) {
                    const uint8_t *rs = toks[try_c0].s;
                    const uint8_t *re = toks[c1 + 1].s + toks[c1 + 1].len;
                    uint32_t rlen = (uint32_t)(re - rs);
                    uint64_t rhash = hash_bytes_fnv(rs, rlen);
                    int hit = -2;
                    for (int k = 0; k < pb->cache_len; k++) {
                        if (pb->cache[k].raw_hash == rhash && pb->cache[k].raw_len == rlen) { hit = pb->cache[k].loop_idx; break; }
                    }
                    if (hit == -2 && try_depth > 0 && try_depth <= 12) {
                        ps_rerolled_loop cand;
                        if (try_compile_cond_step(toks, try_c0, i, b0, b1, try_depth, &cand)) {
                            int ex = -1;
                            for (int l = 0; l < pb->n_loops; l++) {
                                if (pb->loops[l].sig_hash == cand.sig_hash && pb->loops[l].stack_depth == cand.stack_depth) { ex = l; break; }
                            }
                            if (ex >= 0) { free(cand.nodes); free(cand.consts); hit = ex; }
                            else {
                                if (pb->n_loops >= pb->loops_cap) {
                                    pb->loops_cap = pb->loops_cap ? pb->loops_cap * 2 : 8;
                                    pb->loops = (ps_rerolled_loop *)realloc(pb->loops, (size_t)pb->loops_cap * sizeof(ps_rerolled_loop));
                                }
                                hit = pb->n_loops++;
                                pb->loops[hit] = cand;
                            }
                        } else hit = -1;
                        if (pb->cache_len < 128 && hit >= 0) {
                            pb->cache[pb->cache_len++] = (ps_raw_cache_entry){ rhash, rlen, hit };
                        }
                    }
                    if (hit >= 0) { matched = hit; chosen_depth = try_depth; seg_code = try_code; break; }
                    int nd = track_op_delta(toks, try_c0, try_depth);
                    if (nd < 0) break;
                    try_depth = nd; try_c0++; try_code++;
                }
                if (matched >= 0) {
                    pb->len = seg_code;
                    if (pb->len > 0 && pb->code[pb->len - 1].op == PS_REPEAT_LOOP && pb->code[pb->len - 1].loop_idx == matched) {
                        pb->code[pb->len - 1].j1++;
                    } else {
                        pb_emit(pb, (ps_inst){ PS_REPEAT_LOOP, 0.0, 1, 0, matched });
                    }
                    i = c1 + 2; depth = chosen_depth; seg_tok = i; seg_code = pb->len; seg_depth = depth;
                    continue;
                }
                int j = pb_emit(pb, (ps_inst){ PS_IF, 0.0, 0, 0, -1 });
                if (!compile_range(pb, toks, i + 1, c1)) return false;
                pb->code[j].j1 = pb->len;
                i = c1 + 2; depth = -1; seg_tok = i; seg_code = pb->len; seg_depth = -1;
                continue;
            }
            if (c1 + 1 < b && toks[c1 + 1].kind == 2) {
                int c2 = find_matching_brace(toks, b, c1 + 1);
                if (c2 >= 0 && c2 + 1 < b && toks[c2 + 1].kind == 0 && toks[c2 + 1].op == PS_IFELSE) {
                    int j = pb_emit(pb, (ps_inst){ PS_IFELSE, 0.0, 0, 0, -1 });
                    if (!compile_range(pb, toks, i + 1, c1)) return false;
                    int sf = pb_emit(pb, (ps_inst){ PS_NOP, 0.0, 0, 0, -1 });
                    pb->code[j].j1 = pb->len;
                    if (!compile_range(pb, toks, c1 + 2, c2)) return false;
                    pb->code[sf].j1 = pb->len;
                    pb->code[j].j2 = pb->len;
                    i = c2 + 2; depth = -1; seg_tok = i; seg_code = pb->len; seg_depth = -1;
                    continue;
                }
            }
            return false;
        }
        if (toks[i].kind == 1) pb_emit(pb, (ps_inst){ PS_PUSH, toks[i].num, 0, 0, -1 });
        else if (toks[i].kind == 0 && toks[i].op != PS_NOP) pb_emit(pb, (ps_inst){ toks[i].op, 0.0, 0, 0, -1 });
        depth = track_op_delta(toks, i, depth);
        i++;
    }
    return true;
}

/* Post-pass general multi-block loop reroller:
 * Collapses repeated contiguous sequences of k (2..4) unit-count PS_REPEAT_LOOP instructions
 * with matching stack depth into a single PS_REPEAT_SEQ instruction, remapping all jump targets. */
static void reroll_seq_loops(ps_builder *pb) {
    if (pb->len < 8 || pb->n_loops < 2) return;
    int len = pb->len;
    uint8_t *is_target = (uint8_t *)calloc((size_t)len + 1u, 1);
    int *old_to_new = (int *)malloc(((size_t)len + 1u) * sizeof(int));
    ps_inst *ncode = (ps_inst *)malloc((size_t)len * sizeof(ps_inst));
    if (!is_target || !old_to_new || !ncode) {
        free(is_target); free(old_to_new); free(ncode);
        return;
    }
    for (int i = 0; i < len; i++) {
        ps_op op = pb->code[i].op;
        if (op == PS_IF || op == PS_IFELSE || op == PS_NOP) {
            if (pb->code[i].j1 > 0 && pb->code[i].j1 <= len) is_target[pb->code[i].j1] = 1;
            if (pb->code[i].j2 > 0 && pb->code[i].j2 <= len) is_target[pb->code[i].j2] = 1;
        }
    }

    int nlen = 0;
    int i = 0;
    bool changed = false;
    while (i < len) {
        int matched_k = 0, matched_reps = 0;
        if (pb->code[i].op == PS_REPEAT_LOOP && pb->code[i].j1 == 1) {
            int depth0 = pb->loops[pb->code[i].loop_idx].stack_depth;
            for (int k = 2; k <= 4; k++) {
                if (i + 4 * k > len) break;
                bool pat_ok = true;
                int pat[4];
                for (int u = 0; u < k; u++) {
                    const ps_inst *in = &pb->code[i + u];
                    if (in->op != PS_REPEAT_LOOP || in->j1 != 1 ||
                        pb->loops[in->loop_idx].stack_depth != depth0 ||
                        (u > 0 && is_target[i + u])) {
                        pat_ok = false; break;
                    }
                    pat[u] = in->loop_idx;
                }
                if (!pat_ok) continue;
                int reps = 1;
                while (i + (reps + 1) * k <= len) {
                    bool ok = true;
                    for (int u = 0; u < k; u++) {
                        int idx = i + reps * k + u;
                        const ps_inst *in = &pb->code[idx];
                        if (in->op != PS_REPEAT_LOOP || in->j1 != 1 ||
                            in->loop_idx != pat[u] || is_target[idx]) {
                            ok = false; break;
                        }
                    }
                    if (!ok) break;
                    reps++;
                }
                if (reps >= 4) { matched_k = k; matched_reps = reps; break; }
            }
        }
        if (matched_k > 0) {
            int pat[4];
            for (int u = 0; u < matched_k; u++) pat[u] = pb->code[i + u].loop_idx;
            int seq_idx = -1;
            for (int s = 0; s < pb->n_seqs; s++) {
                if (pb->seqs[s].k == matched_k && memcmp(pb->seqs[s].loop_ids, pat, (size_t)matched_k * sizeof(int)) == 0) {
                    seq_idx = s; break;
                }
            }
            if (seq_idx < 0) {
                ps_seq_loop S;
                memset(&S, 0, sizeof(S));
                S.k = matched_k;
                for (int u = 0; u < matched_k; u++) S.loop_ids[u] = pat[u];
                int depth = pb->loops[pat[0]].stack_depth;
                S.stack_depth = depth;

                bool is_inv[16], is_cnt[16];
                for (int s = 0; s < depth; s++) { is_inv[s] = true; is_cnt[s] = true; }
                for (int u = 0; u < matched_k; u++) {
                    const ps_rerolled_loop *L = &pb->loops[pat[u]];
                    for (int s = 0; s < depth; s++) {
                        const ssa_node *on = &L->nodes[L->out_nodes[s]];
                        bool l_inv = (on->op == SSA_INPUT && on->a == s);
                        bool l_cnt = false;
                        if (!l_inv) {
                            is_inv[s] = false;
                            if (on->op == SSA_ADD) {
                                const ssa_node *na = &L->nodes[on->a], *nb = &L->nodes[on->b];
                                if ((na->op == SSA_INPUT && na->a == s && nb->op == SSA_CONST) ||
                                    (nb->op == SSA_INPUT && nb->a == s && na->op == SSA_CONST)) {
                                    l_cnt = true;
                                }
                            } else if (on->op == SSA_SUB) {
                                const ssa_node *na = &L->nodes[on->a], *nb = &L->nodes[on->b];
                                if (na->op == SSA_INPUT && na->a == s && nb->op == SSA_CONST) {
                                    l_cnt = true;
                                }
                            }
                        }
                        if (!l_inv && !l_cnt) is_cnt[s] = false;
                    }
                }
                for (int s = 0; s < depth; s++) if (is_inv[s]) is_cnt[s] = false;

                uint32_t non_cnt_deps = 0;
                for (int u = 0; u < matched_k; u++) {
                    const ps_rerolled_loop *L = &pb->loops[pat[u]];
                    ssa_mark_deps(L->nodes, L->cond_node, &non_cnt_deps);
                    for (int s = 0; s < depth; s++) {
                        if (!is_inv[s] && !is_cnt[s]) ssa_mark_deps(L->nodes, L->out_nodes[s], &non_cnt_deps);
                    }
                }
                for (int s = 0; s < depth; s++) if (is_cnt[s] && (non_cnt_deps & (1u << s))) is_cnt[s] = false;
                for (int s = 0; s < depth; s++) {
                    if (is_cnt[s]) S.counter_slots[S.n_counters++] = s;
                    else if (!is_inv[s]) S.state_slots[S.n_state++] = s;
                }
                S.can_cycle_detect = (S.n_state >= 1 && S.n_state <= 4);

                if (pb->n_seqs >= pb->seqs_cap) {
                    pb->seqs_cap = pb->seqs_cap ? pb->seqs_cap * 2 : 4;
                    pb->seqs = (ps_seq_loop *)realloc(pb->seqs, (size_t)pb->seqs_cap * sizeof(ps_seq_loop));
                }
                seq_idx = pb->n_seqs++;
                pb->seqs[seq_idx] = S;
            }
            int span = matched_reps * matched_k;
            for (int t = 0; t < span; t++) old_to_new[i + t] = nlen;
            ncode[nlen++] = (ps_inst){ PS_REPEAT_SEQ, 0.0, matched_reps, 0, seq_idx };
            i += span;
            changed = true;
        } else {
            old_to_new[i] = nlen;
            ncode[nlen++] = pb->code[i];
            i++;
        }
    }
    old_to_new[len] = nlen;
    if (changed) {
        for (int p = 0; p < nlen; p++) {
            ps_op op = ncode[p].op;
            if (op == PS_IF || op == PS_IFELSE || op == PS_NOP) {
                if (ncode[p].j1 > 0 && ncode[p].j1 <= len) ncode[p].j1 = old_to_new[ncode[p].j1];
                if (ncode[p].j2 > 0 && ncode[p].j2 <= len) ncode[p].j2 = old_to_new[ncode[p].j2];
            }
        }
        free(pb->code);
        pb->code = ncode;
        pb->len = nlen;
        pb->cap = len;
    } else {
        free(ncode);
    }
    free(is_target);
    free(old_to_new);
}

/* Conservative symbolic dependency analysis for a post-loop epilogue starting at `start_pc`
 * with `in_depth` stack slots. Returns `slot` in [0, in_depth) ONLY when every output of the
 * epilogue is mathematically proved to depend solely on `stk[slot]`; otherwise returns -1. */
static bool sim_epilogue_deps(const ps_inst *code, int pc0, int pc1,
                              uint32_t mask[128], bool is_const[128], double cval[128], int *sp_io) {
    int sp = *sp_io;
    for (int pc = pc0; pc < pc1; pc++) {
        const ps_inst *ins = &code[pc];
        switch (ins->op) {
        case PS_NOP:
            if (ins->j1 > 0) {
                if (ins->j1 < pc || ins->j1 > pc1) return false;
                pc = ins->j1 - 1;
            }
            break;
        case PS_PUSH:
            if (sp >= 128) return false;
            mask[sp] = 0; is_const[sp] = true; cval[sp] = ins->val; sp++;
            break;
        case PS_ADD: case PS_SUB: case PS_MUL: case PS_DIV: case PS_IDIV: case PS_MOD:
        case PS_ATAN: case PS_EXP: case PS_EQ: case PS_NE: case PS_GT: case PS_GE:
        case PS_LT: case PS_LE: case PS_AND: case PS_OR: case PS_XOR: case PS_BITSHIFT:
            if (sp < 2) return false;
            mask[sp - 2] |= mask[sp - 1];
            is_const[sp - 2] = false;
            sp--;
            break;
        case PS_NEG: case PS_ABS: case PS_CEIL: case PS_FLOOR: case PS_ROUND: case PS_TRUNC:
        case PS_SQRT: case PS_SIN: case PS_COS: case PS_LN: case PS_LOG: case PS_CVI: case PS_CVR: case PS_NOT:
            if (sp < 1) return false;
            is_const[sp - 1] = false;
            break;
        case PS_DUP:
            if (sp < 1 || sp >= 128) return false;
            mask[sp] = mask[sp - 1]; is_const[sp] = is_const[sp - 1]; cval[sp] = cval[sp - 1]; sp++;
            break;
        case PS_POP:
            if (sp < 1) return false;
            sp--;
            break;
        case PS_EXCH:
            if (sp < 2) return false;
            {
                uint32_t tm = mask[sp - 1]; mask[sp - 1] = mask[sp - 2]; mask[sp - 2] = tm;
                bool tc = is_const[sp - 1]; is_const[sp - 1] = is_const[sp - 2]; is_const[sp - 2] = tc;
                double tv = cval[sp - 1]; cval[sp - 1] = cval[sp - 2]; cval[sp - 2] = tv;
            }
            break;
        case PS_INDEX:
            if (sp < 1 || !is_const[sp - 1]) return false;
            {
                int idx = (int)cval[--sp];
                if (idx < 0 || idx >= sp) return false;
                mask[sp] = mask[sp - 1 - idx];
                is_const[sp] = is_const[sp - 1 - idx];
                cval[sp] = cval[sp - 1 - idx];
                sp++;
            }
            break;
        case PS_COPY:
            if (sp < 1 || !is_const[sp - 1]) return false;
            {
                int n = (int)cval[--sp];
                if (n < 0 || n > sp || sp + n > 128) return false;
                for (int k = 0; k < n; k++) {
                    mask[sp + k] = mask[sp - n + k];
                    is_const[sp + k] = is_const[sp - n + k];
                    cval[sp + k] = cval[sp - n + k];
                }
                sp += n;
            }
            break;
        case PS_ROLL:
            if (sp < 2 || !is_const[sp - 1] || !is_const[sp - 2]) return false;
            {
                int j = (int)cval[--sp], n = (int)cval[--sp];
                if (n <= 0 || n > sp) return false;
                j %= n; if (j < 0) j += n;
                uint32_t tm[128]; bool tc[128]; double tv[128];
                for (int k = 0; k < n; k++) {
                    int dst = (k + j) % n;
                    tm[dst] = mask[sp - n + k];
                    tc[dst] = is_const[sp - n + k];
                    tv[dst] = cval[sp - n + k];
                }
                for (int k = 0; k < n; k++) {
                    mask[sp - n + k] = tm[k];
                    is_const[sp - n + k] = tc[k];
                    cval[sp - n + k] = tv[k];
                }
            }
            break;
        case PS_IF: {
            if (sp < 1 || ins->j1 <= pc || ins->j1 > pc1) return false;
            uint32_t cm = mask[--sp];
            uint32_t m_br[128]; bool c_br[128]; double v_br[128];
            memcpy(m_br, mask, sizeof(m_br));
            memcpy(c_br, is_const, sizeof(c_br));
            memcpy(v_br, cval, sizeof(v_br));
            int sp_br = sp;
            if (!sim_epilogue_deps(code, pc + 1, ins->j1, m_br, c_br, v_br, &sp_br)) return false;
            if (sp_br != sp) return false;
            for (int k = 0; k < sp; k++) {
                mask[k] |= m_br[k] | cm;
                if (!c_br[k] || !is_const[k] || v_br[k] != cval[k]) is_const[k] = false;
            }
            pc = ins->j1 - 1;
            break;
        }
        case PS_IFELSE: {
            if (sp < 1 || ins->j1 <= pc || ins->j1 > pc1 || ins->j2 < ins->j1 || ins->j2 > pc1) return false;
            uint32_t cm = mask[--sp];
            uint32_t m_a[128], m_b[128]; bool c_a[128], c_b[128]; double v_a[128], v_b[128];
            memcpy(m_a, mask, sizeof(m_a)); memcpy(c_a, is_const, sizeof(c_a)); memcpy(v_a, cval, sizeof(v_a));
            memcpy(m_b, mask, sizeof(m_b)); memcpy(c_b, is_const, sizeof(c_b)); memcpy(v_b, cval, sizeof(v_b));
            int sp_a = sp, sp_b = sp;
            int then_end = (ins->j1 > pc + 1 && code[ins->j1 - 1].op == PS_NOP) ? (ins->j1 - 1) : ins->j1;
            if (!sim_epilogue_deps(code, pc + 1, then_end, m_a, c_a, v_a, &sp_a)) return false;
            if (!sim_epilogue_deps(code, ins->j1, ins->j2, m_b, c_b, v_b, &sp_b)) return false;
            if (sp_a != sp_b) return false;
            sp = sp_a;
            for (int k = 0; k < sp; k++) {
                mask[k] = m_a[k] | m_b[k] | cm;
                is_const[k] = (c_a[k] && c_b[k] && v_a[k] == v_b[k]);
                cval[k] = v_a[k];
            }
            pc = ins->j2 - 1;
            break;
        }
        default:
            return false;
        }
    }
    *sp_io = sp;
    return true;
}

static int certify_epilogue_single_slot(const pgb_ps_func *fn, int start_pc, int in_depth) {
    if (start_pc < 0 || start_pc >= fn->code_len || in_depth <= 0 || in_depth > 16) return -1;
    uint32_t mask[128]; bool is_const[128]; double cval[128];
    memset(mask, 0, sizeof(mask));
    memset(is_const, 0, sizeof(is_const));
    memset(cval, 0, sizeof(cval));
    for (int s = 0; s < in_depth; s++) mask[s] = (1u << s);
    int sp = in_depth;
    if (!sim_epilogue_deps(fn->code, start_pc, fn->code_len, mask, is_const, cval, &sp)) return -1;
    if (sp < fn->n_out) return -1;
    uint32_t out_mask = 0;
    for (int k = 0; k < fn->n_out; k++) out_mask |= mask[sp - fn->n_out + k];
    if (out_mask == 0 || (out_mask & (out_mask - 1u)) != 0) return -1;
    return __builtin_ctz(out_mask);
}

static void certify_quad_complex_disk(ps_rerolled_loop *L);

pgb_ps_func *pgb_ps_compile(const uint8_t *code, size_t len,
                            int n_in, int n_out,
                            const double *domain, const double *range) {
    if (n_in < 0 || n_in > PS_MAX_IO || n_out < 0 || n_out > PS_MAX_IO) return NULL;
    int ntoks = 0;
    ps_tok *toks = lex_ps(code, len, &ntoks);
    if (!toks || ntoks < 2) { free(toks); return NULL; }
    int a = 0, b = ntoks;
    if (toks[a].kind == 2 && toks[b - 1].kind == 3) { a++; b--; }

    ps_builder pb;
    memset(&pb, 0, sizeof(pb));
    if (!compile_top_level(&pb, toks, a, b, n_in)) {
        free(toks); free(pb.code);
        for (int i = 0; i < pb.n_loops; i++) { free(pb.loops[i].nodes); free(pb.loops[i].consts); }
        for (int i = 0; i < pb.n_keyed_loops; i++) free_keyed_loop(&pb.keyed_loops[i]);
        free(pb.loops); free(pb.seqs); free(pb.keyed_loops);
        return NULL;
    }
    free(toks);
    reroll_seq_loops(&pb);

    for (int i = 0; i < pb.n_loops; i++) {
        certify_quad_complex_disk(&pb.loops[i]);
    }

#if PGB_ARM64
    for (int i = 0; i < pb.n_loops; i++) {
        jit_compile_loop_arm64_simd2(&pb.loops[i]);
    }
    for (int i = 0; i < pb.n_seqs; i++) {
        jit_compile_seq_arm64_simd2(&pb.seqs[i], pb.loops);
    }
#if PGB_APPLE
    for (int i = 0; i < pb.n_keyed_loops; i++) {
        jit_compile_keyed_neon5(&pb.keyed_loops[i]);
        jit_compile_keyed_neon5_dual(&pb.keyed_loops[i]);
        jit_compile_keyed_neon5_mixed(&pb.keyed_loops[i]);
        jit_compile_keyed_mont16(&pb.keyed_loops[i]);
    }
#endif
#elif PGB_AVX2 && defined(__linux__)
    for (int i = 0; i < pb.n_loops; i++) {
        jit_compile_loop_x86_avx2(&pb.loops[i]);
    }
#endif

    pgb_ps_func *fn = (pgb_ps_func *)calloc(1, sizeof(pgb_ps_func));
    if (!fn) {
        free(pb.code);
        for (int i = 0; i < pb.n_loops; i++) {
            free(pb.loops[i].nodes); free(pb.loops[i].consts);
            if (pb.loops[i].jit_mem) munmap(pb.loops[i].jit_mem, pb.loops[i].jit_size);
        }
        for (int i = 0; i < pb.n_seqs; i++) {
            free(pb.seqs[i].consts);
            if (pb.seqs[i].jit_mem) munmap(pb.seqs[i].jit_mem, pb.seqs[i].jit_size);
        }
        for (int i = 0; i < pb.n_keyed_loops; i++) free_keyed_loop(&pb.keyed_loops[i]);
        free(pb.loops); free(pb.seqs); free(pb.keyed_loops);
        return NULL;
    }
    fn->n_in = n_in; fn->n_out = n_out;
    for (int i = 0; i < n_in * 2; i++) fn->domain[i] = domain[i];
    for (int i = 0; i < n_out * 2; i++) fn->range[i] = range[i];
    fn->code = pb.code; fn->code_len = pb.len;
    fn->loops = pb.loops; fn->n_loops = pb.n_loops;
    fn->seqs = pb.seqs; fn->n_seqs = pb.n_seqs;
    fn->keyed_loops = pb.keyed_loops; fn->n_keyed_loops = pb.n_keyed_loops;

    /* Detect fast SIMD batch pattern: pure PUSH prefix followed by a single big PS_REPEAT_LOOP! */
    fn->main_loop_pc = -1;
    for (int pc = 0; pc < fn->code_len; pc++) {
        if (fn->code[pc].op == PS_PUSH) continue;
        if (fn->code[pc].op == PS_REPEAT_LOOP && fn->code[pc].j1 >= 16) {
            fn->main_loop_pc = pc;
        }
        break;
    }
    /* Detect fast keyed modular loop pattern: non-branching prefix -> PS_KEYED_MOD_LOOP -> tail */
    fn->main_keyed_pc = -1;
    if (fn->n_keyed_loops > 0) {
        for (int pc = 0; pc < fn->code_len; pc++) {
            ps_op op = fn->code[pc].op;
            if (op == PS_KEYED_MOD_LOOP) {
                fn->main_keyed_pc = pc;
                break;
            }
            if (op == PS_IF || op == PS_IFELSE || op == PS_NOP ||
                op == PS_REPEAT_LOOP || op == PS_REPEAT_SEQ) {
                break;
            }
        }
    }
    /* Certify single-slot pure epilogue for count-indexed L1 palette memoization */
    fn->epilogue_pc = -1;
    fn->epilogue_slot = -1;
    if (fn->main_loop_pc >= 0 && fn->n_in == 2) {
        int lpc = fn->main_loop_pc;
        const ps_rerolled_loop *L = &fn->loops[fn->code[lpc].loop_idx];
        if (L->stack_depth == 2 + lpc) {
            int epc = lpc + 1;
            if (epc < fn->code_len && fn->code[epc].op == PS_REPEAT_SEQ &&
                fn->seqs[fn->code[epc].loop_idx].stack_depth == L->stack_depth) {
                epc = lpc + 2;
            }
            int slot = certify_epilogue_single_slot(fn, epc, L->stack_depth);
            if (slot >= 0) {
                fn->epilogue_pc = epc;
                fn->epilogue_slot = slot;
            }
        }
    }
    return fn;
}

void pgb_ps_free(pgb_ps_func *fn) {
    if (!fn) return;
    free(fn->code);
    for (int i = 0; i < fn->n_loops; i++) {
        free(fn->loops[i].nodes);
        free(fn->loops[i].consts);
        if (fn->loops[i].jit_mem) munmap(fn->loops[i].jit_mem, fn->loops[i].jit_size);
    }
    free(fn->loops);
    for (int i = 0; i < fn->n_seqs; i++) {
        free(fn->seqs[i].consts);
        if (fn->seqs[i].jit_mem) munmap(fn->seqs[i].jit_mem, fn->seqs[i].jit_size);
    }
    free(fn->seqs);
    for (int i = 0; i < fn->n_keyed_loops; i++) {
        free_keyed_loop(&fn->keyed_loops[i]);
    }
    free(fn->keyed_loops);
    free(fn);
}

enum { PS_STACK = 128 };

/* Operands each operator takes */
static inline int ps_needs(ps_op op) {
    switch (op) {
    case PS_NOP: case PS_PUSH: case PS_REPEAT_LOOP: case PS_REPEAT_SEQ: case PS_KEYED_MOD_LOOP: return 0;
    case PS_NEG: case PS_ABS: case PS_CEIL: case PS_FLOOR: case PS_ROUND: case PS_TRUNC: case PS_SQRT: case PS_SIN: case PS_COS:
    case PS_LN: case PS_LOG: case PS_CVI: case PS_CVR: case PS_NOT: case PS_DUP: case PS_POP: case PS_INDEX: case PS_COPY:
    case PS_IF: case PS_IFELSE: return 1;
    default: return 2;
    }
}

/* Runs the code from `pc` up to `stop` on a stack of PS_STACK values, `sp` of them in use. Returns how many are left */
static int run_code(const pgb_ps_func *fn, int pc, int stop, double *stk, int sp) {
    const ps_inst *code = fn->code;
    for (; pc < stop; pc++) {
        const ps_inst *ins = &code[pc];
        /* How deep the stack is may depend on the values, so each operator looks: one that lacks operands ends the function */
        if (PGB_UNLIKELY(sp < ps_needs(ins->op) || sp >= PS_STACK)) return 0;
        switch (ins->op) {
        case PS_NOP: if (ins->j1 > 0) pc = ins->j1 - 1; break;
        case PS_PUSH: stk[sp++] = ins->val; break;
        case PS_ADD: stk[sp - 2] += stk[sp - 1]; sp--; break;
        case PS_SUB: stk[sp - 2] -= stk[sp - 1]; sp--; break;
        case PS_MUL: stk[sp - 2] *= stk[sp - 1]; sp--; break;
        case PS_DIV: stk[sp - 2] /= stk[sp - 1]; sp--; break;
        case PS_IDIV: { int64_t b = (int64_t)stk[sp-1], a = (int64_t)stk[sp-2]; stk[sp-2] = b == -1 ? -(double)a : b ? (double)(a/b) : 0.0; sp--; } break;
        case PS_MOD:  { int64_t b = (int64_t)stk[sp-1], a = (int64_t)stk[sp-2]; stk[sp-2] = b && b != -1 ? (double)(a%b) : 0.0; sp--; } break;
        case PS_NEG:   stk[sp - 1] = -stk[sp - 1]; break;
        case PS_ABS:   stk[sp - 1] = fabs(stk[sp - 1]); break;
        case PS_CEIL:  stk[sp - 1] = ceil(stk[sp - 1]); break;
        case PS_FLOOR: stk[sp - 1] = floor(stk[sp - 1]); break;
        case PS_ROUND: stk[sp - 1] = floor(stk[sp - 1] + 0.5); break;
        case PS_TRUNC: stk[sp - 1] = trunc(stk[sp - 1]); break;
        case PS_SQRT:  stk[sp - 1] = sqrt(stk[sp - 1]); break;
        case PS_SIN:   stk[sp - 1] = fast_sin_deg(stk[sp - 1]); break;
        case PS_COS:   stk[sp - 1] = fast_cos_deg(stk[sp - 1]); break;
        case PS_ATAN:
            { double a = atan2(stk[sp-2], stk[sp-1]) * (180.0 / M_PI); if (a < 0.0) a += 360.0; stk[sp-2] = a; sp--; } break;
        case PS_EXP:   stk[sp - 2] = pow(stk[sp - 2], stk[sp - 1]); sp--; break;
        case PS_LN:    stk[sp - 1] = log(stk[sp - 1]); break;
        case PS_LOG:   stk[sp - 1] = log10(stk[sp - 1]); break;
        case PS_CVI:   stk[sp - 1] = trunc(stk[sp - 1]); break;
        case PS_CVR:   break;
        case PS_EQ:    stk[sp - 2] = (stk[sp - 2] == stk[sp - 1]) ? 1.0 : 0.0; sp--; break;
        case PS_NE:    stk[sp - 2] = (stk[sp - 2] != stk[sp - 1]) ? 1.0 : 0.0; sp--; break;
        case PS_GT:    stk[sp - 2] = (stk[sp - 2] >  stk[sp - 1]) ? 1.0 : 0.0; sp--; break;
        case PS_GE:    stk[sp - 2] = (stk[sp - 2] >= stk[sp - 1]) ? 1.0 : 0.0; sp--; break;
        case PS_LT:    stk[sp - 2] = (stk[sp - 2] <  stk[sp - 1]) ? 1.0 : 0.0; sp--; break;
        case PS_LE:    stk[sp - 2] = (stk[sp - 2] <= stk[sp - 1]) ? 1.0 : 0.0; sp--; break;
        case PS_AND:   stk[sp - 2] = (double)((int64_t)stk[sp - 2] & (int64_t)stk[sp - 1]); sp--; break;
        case PS_OR:    stk[sp - 2] = (double)((int64_t)stk[sp - 2] | (int64_t)stk[sp - 1]); sp--; break;
        case PS_XOR:   stk[sp - 2] = (double)((int64_t)stk[sp - 2] ^ (int64_t)stk[sp - 1]); sp--; break;
        case PS_NOT:   stk[sp - 1] = (stk[sp - 1] == 0.0) ? 1.0 : 0.0; break;
        case PS_BITSHIFT:
            { int sh = (int)stk[sp-1]; uint64_t v = (uint64_t)(int64_t)stk[sp-2]; stk[sp-2] = sh > 63 || sh < -63 ? 0.0 : (double)(int64_t)(sh >= 0 ? (v<<sh) : (v>>(-sh))); sp--; } break;
        case PS_DUP:   stk[sp] = stk[sp - 1]; sp++; break;
        case PS_POP:   sp--; break;
        case PS_EXCH:  { double t = stk[sp - 1]; stk[sp - 1] = stk[sp - 2]; stk[sp - 2] = t; } break;
        case PS_INDEX: { double k = stk[--sp]; int idx = k >= 0.0 && k < sp ? (int)k : -1; stk[sp] = idx >= 0 ? stk[sp - 1 - idx] : 0.0; sp++; } break;
        case PS_COPY:  { double c = stk[--sp]; int n = c >= 0.0 && c <= sp && sp + c <= PS_STACK ? (int)c : 0; for (int k = 0; k < n; k++) stk[sp + k] = stk[sp - n + k]; sp += n; } break;
        case PS_ROLL:
            {
                double jd = stk[--sp], nd = stk[--sp];
                int j = fabs(jd) < 1e9 ? (int)jd : 0, n = nd > 0.0 && nd <= sp ? (int)nd : 0;
                if (n > 0 && n <= sp) {
                    j %= n; if (j < 0) j += n;
                    double tmp[PS_STACK];
                    for (int k = 0; k < n; k++) tmp[(k + j) % n] = stk[sp - n + k];
                    for (int k = 0; k < n; k++) stk[sp - n + k] = tmp[k];
                }
            }
            break;
        case PS_IF:
        case PS_IFELSE:
            if (stk[--sp] == 0.0) pc = ins->j1 - 1;
            break;
        case PS_REPEAT_LOOP:
            if (sp < fn->loops[ins->loop_idx].stack_depth) break;
            exec_rerolled_loop_scalar(&fn->loops[ins->loop_idx], stk + (sp - fn->loops[ins->loop_idx].stack_depth), ins->j1);
            break;
        case PS_REPEAT_SEQ:
            if (sp < fn->seqs[ins->loop_idx].stack_depth) break;
            exec_seq_loop_scalar(fn, &fn->seqs[ins->loop_idx], stk + (sp - fn->seqs[ins->loop_idx].stack_depth), ins->j1);
            break;
        case PS_KEYED_MOD_LOOP:
            if (sp >= 2) exec_keyed_loop_scalar(&fn->keyed_loops[ins->loop_idx], stk + (sp - 2));
            break;
        }
    }
    return sp;
}

static void eval_from_pc(const pgb_ps_func *fn, int start_pc, double *stk, int sp, double *out) {
    sp = run_code(fn, start_pc, fn->code_len, stk, sp);
    int base = sp - fn->n_out;
    if (base < 0) base = 0;
    for (int i = 0; i < fn->n_out; i++) {
        double v = (base + i < sp) ? stk[base + i] : 0.0;
        out[i] = pgb_clampd(v, fn->range[2 * i], fn->range[2 * i + 1]);
    }
}

void pgb_ps_eval_scalar(const pgb_ps_func *fn, const double *in, double *out) {
    double stk[128];
    int sp = 0;
    for (int i = 0; i < fn->n_in; i++) stk[sp++] = pgb_clampd(in[i], fn->domain[2 * i], fn->domain[2 * i + 1]);
    eval_from_pc(fn, 0, stk, sp, out);
}

/* ============================================================================
 * Parallel SIMD 2D Grid Evaluator (2-wide NEON JIT on ARM64, 4-wide AVX2 on x86_64!)
 * ============================================================================ */
#define PS_PALETTE_MAX 16384

typedef struct ps_grid_ctx {
    const pgb_ps_func *fn;
    int w, h;
    int rows_per_task;
    uint8_t *out_rgba;
    double d0, d1, d2, d3;
    pgb_mat dev_to_dom;
    _Atomic uint32_t *pal; /* Shared lock-free 64 KiB count-indexed RGBA8 palette cache */
    const struct ps_cols *cols;
} ps_grid_ctx;

static inline void write_rgb_px(uint8_t *p, int n_out, const double *rgb) {
    if (n_out >= 3) {
        p[0] = pgb_f2u8(rgb[0]); p[1] = pgb_f2u8(rgb[1]); p[2] = pgb_f2u8(rgb[2]);
    } else {
        uint8_t g = pgb_f2u8(rgb[0]); p[0] = p[1] = p[2] = g;
    }
    p[3] = 255;
}

static inline void eval_epilogue_cached(const pgb_ps_func *fn, int next_pc,
                                        double *stk, int depth,
                                        _Atomic uint32_t *pal, uint8_t *dst) {
    if (pal && fn->epilogue_pc == next_pc && fn->epilogue_slot >= 0) {
        double kv = stk[fn->epilogue_slot];
        int ki = (int)kv;
        if (ki >= 0 && ki < PS_PALETTE_MAX && (double)ki == kv) {
            uint32_t cached = atomic_load_explicit(&pal[ki], memory_order_relaxed);
            if (PGB_LIKELY(cached != 0)) {
                memcpy(dst, &cached, 4);
                return;
            }
            double rgb[4] = { 0 };
            eval_from_pc(fn, next_pc, stk, depth, rgb);
            write_rgb_px(dst, fn->n_out, rgb);
            uint32_t packed = 0;
            memcpy(&packed, dst, 4);
            atomic_store_explicit(&pal[ki], packed, memory_order_relaxed);
            return;
        }
    }
    double rgb[4] = { 0 };
    eval_from_pc(fn, next_pc, stk, depth, rgb);
    write_rgb_px(dst, fn->n_out, rgb);
}

#if PGB_ARM64
static void exec_jit2_cycle_fast(const ps_rerolled_loop *L, double s2[32], int64_t total_iters) {
    int64_t info[3] = { 0, 0, 0 };
    if (!L->can_cycle_detect || L->n_counters == 0 || total_iters < 32) {
        L->jit2_fn(s2, L->consts, total_iters, info);
        return;
    }
    int depth = L->stack_depth;
    int64_t rem = L->jit2_fn(s2, L->consts, total_iters, info);
    if (rem <= 0) return;

    /* At least one lane hit an exact IEEE-754 cycle of period `period = info[0]`! */
    int64_t period = info[0] > 0 ? info[0] : 1;
    bool hit0 = (info[1] != 0);
    bool hit1 = (info[2] != 0);
    double saved[2][16];
    bool done[2] = { false, false };

    for (int l = 0; l < 2; l++) {
        bool hl = (l == 0) ? hit0 : hit1;
        if (hl) {
            int64_t full = (rem / period) * period;
            int64_t tail = rem - full;
            for (int s = 0; s < depth; s++) saved[l][s] = s2[s * 2 + l];
            for (int c = 0; c < L->n_counters; c++) {
                saved[l][L->counter_slots[c]] += (double)full * L->counter_steps[c];
            }
            if (tail > 0) exec_rerolled_loop_scalar(L, saved[l], tail);
            done[l] = true;
        }
    }

    /* If the other lane hasn't hit a cycle yet, finish it in isolation (duplicated into both lanes!) */
    for (int l = 0; l < 2; l++) {
        if (!done[l]) {
            double solo[32];
            for (int s = 0; s < depth; s++) { solo[s * 2] = s2[s * 2 + l]; solo[s * 2 + 1] = s2[s * 2 + l]; }
            int64_t r2 = rem;
            while (r2 > 0) {
                int64_t inf2[3] = { 0, 0, 0 };
                int64_t rem2 = L->jit2_fn(solo, L->consts, r2, inf2);
                if (rem2 <= 0) break;
                int64_t p2 = inf2[0] > 0 ? inf2[0] : 1;
                int64_t full = (rem2 / p2) * p2;
                int64_t tail = rem2 - full;
                for (int c = 0; c < L->n_counters; c++) {
                    solo[L->counter_slots[c] * 2] += (double)full * L->counter_steps[c];
                }
                if (tail > 0) {
                    double st[16];
                    for (int s = 0; s < depth; s++) st[s] = solo[s * 2];
                    exec_rerolled_loop_scalar(L, st, tail);
                    for (int s = 0; s < depth; s++) solo[s * 2] = st[s];
                }
                break;
            }
            for (int s = 0; s < depth; s++) saved[l][s] = solo[s * 2];
        }
    }

    for (int s = 0; s < depth; s++) {
        s2[s * 2 + 0] = saved[0][s];
        s2[s * 2 + 1] = saved[1][s];
    }
}

static void exec_seq_jit2_fast(const pgb_ps_func *fn, const ps_seq_loop *S, double s2[32], int64_t total_iters) {
    if (total_iters <= 0) return;
    int64_t info[5] = { 0, 0, 0, 0, 0 };
    if (!S->can_cycle_detect || S->n_counters != 1 || total_iters < 4) {
        S->jit2_fn(s2, S->consts, total_iters, info, &k_arm64_trig_2x[0].d[0]);
        return;
    }
    int depth = S->stack_depth;
    int c0 = S->counter_slots[0];
    int64_t rem = S->jit2_fn(s2, S->consts, total_iters, info, &k_arm64_trig_2x[0].d[0]);
    if (rem <= 0) return;

    int64_t period = info[0] > 0 ? info[0] : 1;
    bool hit0 = (info[1] != 0);
    bool hit1 = (info[2] != 0);
    double dc[2];
    memcpy(&dc[0], &info[3], 8);
    memcpy(&dc[1], &info[4], 8);
    double saved[2][16];
    bool done[2] = { false, false };

    for (int l = 0; l < 2; l++) {
        bool hl = (l == 0) ? hit0 : hit1;
        if (hl && fabs(dc[l]) <= 1e9 && floor(dc[l]) == dc[l]) {
            int64_t full = rem / period;
            int64_t tail = rem - full * period;
            for (int s = 0; s < depth; s++) saved[l][s] = s2[s * 2 + l];
            saved[l][c0] += (double)full * dc[l];
            if (tail > 0) exec_seq_loop_scalar(fn, S, saved[l], tail);
            done[l] = true;
        }
    }

    for (int l = 0; l < 2; l++) {
        if (!done[l]) {
            double solo[32];
            for (int s = 0; s < depth; s++) { solo[s * 2] = s2[s * 2 + l]; solo[s * 2 + 1] = s2[s * 2 + l]; }
            int64_t inf2[5] = { 0, 0, 0, 0, 0 };
            int64_t rem2 = S->jit2_fn(solo, S->consts, rem, inf2, &k_arm64_trig_2x[0].d[0]);
            for (int s = 0; s < depth; s++) saved[l][s] = solo[s * 2];
            if (rem2 > 0) {
                int64_t p2 = inf2[0] > 0 ? inf2[0] : 1;
                double d2;
                memcpy(&d2, &inf2[3], 8);
                if (fabs(d2) <= 1e9 && floor(d2) == d2) {
                    int64_t full = rem2 / p2;
                    int64_t tail = rem2 - full * p2;
                    saved[l][c0] += (double)full * d2;
                    if (tail > 0) exec_seq_loop_scalar(fn, S, saved[l], tail);
                } else {
                    exec_seq_loop_scalar(fn, S, saved[l], rem2);
                }
            }
        }
    }

    for (int s = 0; s < depth; s++) {
        s2[s * 2 + 0] = saved[0][s];
        s2[s * 2 + 1] = saved[1][s];
    }
}
#endif

#if PGB_AVX2
static inline __m256d pgb_avx2_fmadd(__m256d a, __m256d b, __m256d c) {
#ifdef __FMA__
    return _mm256_fmadd_pd(a, b, c);
#else
    return _mm256_add_pd(_mm256_mul_pd(a, b), c);
#endif
}
static inline __m256d pgb_avx2_fnmadd(__m256d a, __m256d b, __m256d c) {
#ifdef __FMA__
    return _mm256_fnmadd_pd(a, b, c);
#else
    return _mm256_sub_pd(c, _mm256_mul_pd(a, b));
#endif
}

/* 4-wide exact IEEE-754 degree sin/cos (< 1 ULP on |deg| < 1e9, branchless Estrin polynomial!) */
static inline __m256d fast_trig_deg_avx2(__m256d deg, int quad_off) {
    __m256d sign_mask = _mm256_set1_pd(-0.0);
    __m256d abs_d = _mm256_andnot_pd(sign_mask, deg);
    if (PGB_UNLIKELY(_mm256_movemask_pd(_mm256_cmp_pd(abs_d, _mm256_set1_pd(1e9), _CMP_LT_OQ)) != 0xF)) {
        double tmp[4];
        _mm256_storeu_pd(tmp, deg);
        for (int k = 0; k < 4; k++) tmp[k] = quad_off ? fast_cos_deg(tmp[k]) : fast_sin_deg(tmp[k]);
        return _mm256_loadu_pd(tmp);
    }
    __m256d qd = _mm256_round_pd(_mm256_mul_pd(deg, _mm256_set1_pd(1.0 / 90.0)),
                                 _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m128i qi = _mm256_cvtpd_epi32(qd);
    if (quad_off) qi = _mm_add_epi32(qi, _mm_set1_epi32(quad_off));
    __m256d r = _mm256_mul_pd(pgb_avx2_fnmadd(qd, _mm256_set1_pd(90.0), deg), _mm256_set1_pd(M_PI / 180.0));
    __m256d r2 = _mm256_mul_pd(r, r);
    __m256d r4 = _mm256_mul_pd(r2, r2);
    __m256d r8 = _mm256_mul_pd(r4, r4);

    __m256d s0 = pgb_avx2_fmadd(r2, _mm256_set1_pd(-1.66666666666666657415e-01), _mm256_set1_pd(1.0));
    __m256d s1 = pgb_avx2_fmadd(r2, _mm256_set1_pd(-1.98412698412698412525e-04), _mm256_set1_pd(8.33333333333333321769e-03));
    __m256d s2 = pgb_avx2_fmadd(r2, _mm256_set1_pd(-2.50521083854417202242e-08), _mm256_set1_pd(2.75573192239858925106e-06));
    __m256d s3 = pgb_avx2_fmadd(r2, _mm256_set1_pd(-7.64716373181981641227e-13), _mm256_set1_pd(1.60590438368216133406e-10));
    __m256d sr = _mm256_mul_pd(r, pgb_avx2_fmadd(r8, pgb_avx2_fmadd(r4, s3, s2), pgb_avx2_fmadd(r4, s1, s0)));

    __m256d c0 = pgb_avx2_fmadd(r2, _mm256_set1_pd(-5.00000000000000000000e-01), _mm256_set1_pd(1.0));
    __m256d c1 = pgb_avx2_fmadd(r2, _mm256_set1_pd(-1.38888888888888894189e-03), _mm256_set1_pd(4.16666666666666643537e-02));
    __m256d c2 = pgb_avx2_fmadd(r2, _mm256_set1_pd(-2.75573192239858925106e-07), _mm256_set1_pd(2.48015873015873015657e-05));
    __m256d c3 = pgb_avx2_fmadd(r2, _mm256_set1_pd(-1.14707455977297245290e-11), _mm256_set1_pd(2.08767569878681001869e-09));
    __m256d cr = pgb_avx2_fmadd(r8, pgb_avx2_fmadd(r4, c3, c2), pgb_avx2_fmadd(r4, c1, c0));

    __m256i q0 = _mm256_cvtepi32_epi64(_mm_and_si128(qi, _mm_set1_epi32(1)));
    __m256i q1 = _mm256_cvtepi32_epi64(_mm_and_si128(qi, _mm_set1_epi32(2)));
    __m256d m_cos = _mm256_castsi256_pd(_mm256_cmpgt_epi64(q0, _mm256_setzero_si256()));
    __m256d m_neg = _mm256_castsi256_pd(_mm256_slli_epi64(q1, 62));
    return _mm256_xor_pd(_mm256_blendv_pd(sr, cr, m_cos), m_neg);
}

typedef struct sin_prod_guard {
    bool valid;
    bool strict;
    double theta;
    double kx, offx; /* effective sin(kx * x + offx) */
    double ky, offy; /* effective sin(ky * y + offy) */
    double sign_prod; /* +1 or -1 after normalizing kx, ky > 0 */
} sin_prod_guard;

static sin_prod_guard try_extract_sin_prod_guard(const ps_rerolled_loop *sub, int sx, int sy);

static void exec_seq_avx2_fast(const pgb_ps_func *fn, const ps_seq_loop *S, double s4[16][4], int64_t total_iters) {
    if (total_iters <= 0) return;
    int K = S->k;
    int depth = S->stack_depth;
    const ps_rerolled_loop *sub[4];
    bool simd_ok = (K >= 1 && K <= 4 && depth <= 16);
    for (int j = 0; j < K && simd_ok; j++) {
        sub[j] = &fn->loops[S->loop_ids[j]];
        if (sub[j]->n_nodes > 64 || sub[j]->cond_node < 0) { simd_ok = false; break; }
        for (int i = 0; i < sub[j]->n_nodes; i++) {
            ssa_op op = sub[j]->nodes[i].op;
            if (op == SSA_ATAN || op == SSA_EXP || op == SSA_LN || op == SSA_LOG) { simd_ok = false; break; }
        }
    }
    if (!simd_ok) {
        for (int l = 0; l < 4; l++) {
            double st[16];
            for (int s = 0; s < depth; s++) st[s] = s4[s][l];
            exec_seq_loop_scalar(fn, S, st, total_iters);
            for (int s = 0; s < depth; s++) s4[s][l] = st[s];
        }
        return;
    }

    /* Register-resident 4-wide AVX2 fast path for certified 2-step complex-quadratic + sin-product-guard loops
     * (eliminates all per-iteration SSA switch dispatches, stack reg[64] traffic, and 16-slot blend loops!). */
    if (K == 2 && S->can_cycle_detect && S->n_counters == 1 && total_iters >= 4 &&
        sub[0]->is_quad_complex && sub[0]->n_counters == 1 && sub[0]->n_state == 2) {
        const ps_rerolled_loop *L0 = sub[0];
        const ps_rerolled_loop *L1 = sub[1];
        int sx = L0->qc_sx, sy = L0->qc_sy, cs = L0->counter_slots[0];
        ssa_op cop0 = L0->nodes[L0->cond_node].op;
        if (sx >= 0 && sy >= 0 && cs >= 0 && sx != sy && sx != cs && sy != cs &&
            cs == S->counter_slots[0] && (cop0 == SSA_LT || cop0 == SSA_LE)) {
            bool l0_clean = true;
            for (int s = 0; s < depth; s++) {
                if (s == sx || s == sy || s == cs) continue;
                const ssa_node *on = &L0->nodes[L0->out_nodes[s]];
                if (!(on->op == SSA_INPUT && on->a == s)) { l0_clean = false; break; }
            }
            sin_prod_guard spg = l0_clean ? try_extract_sin_prod_guard(L1, sx, sy) : (sin_prod_guard){0};
            if (l0_clean && spg.valid) {
                bool l1_clean = true, set_x = false, set_y = false;
                double c_x = 0.0, c_y = 0.0;
                for (int s = 0; s < depth; s++) {
                    const ssa_node *on = &L1->nodes[L1->out_nodes[s]];
                    if (on->op == SSA_INPUT && on->a == s) continue;
                    if (s == sx && on->op == SSA_CONST) { set_x = true; c_x = on->val; continue; }
                    if (s == sy && on->op == SSA_CONST) { set_y = true; c_y = on->val; continue; }
                    l1_clean = false; break;
                }
                if (l1_clean && (set_x || set_y)) {
                    __m256d zx  = _mm256_loadu_pd(s4[sx]);
                    __m256d zy  = _mm256_loadu_pd(s4[sy]);
                    __m256d cnt = _mm256_loadu_pd(s4[cs]);
                    __m256d cx  = (L0->qc_cx_slot >= 0)
                                ? _mm256_add_pd(_mm256_loadu_pd(s4[L0->qc_cx_slot]), _mm256_set1_pd(L0->qc_cx_const))
                                : _mm256_set1_pd(L0->qc_cx_const);
                    __m256d cy  = (L0->qc_cy_slot >= 0)
                                ? _mm256_add_pd(_mm256_loadu_pd(s4[L0->qc_cy_slot]), _mm256_set1_pd(L0->qc_cy_const))
                                : _mm256_set1_pd(L0->qc_cy_const);
                    __m256d vr2    = _mm256_set1_pd(L0->qc_r2);
                    __m256d vcstep = _mm256_set1_pd(L0->counter_steps[0]);
                    __m256d vtwo   = _mm256_set1_pd(2.0);
                    __m256d vkx    = _mm256_set1_pd(spg.kx);
                    __m256d vox    = _mm256_set1_pd(spg.offx);
                    __m256d vky    = _mm256_set1_pd(spg.ky);
                    __m256d voy    = _mm256_set1_pd(spg.offy);
                    __m256d vtheta = _mm256_set1_pd(spg.theta);
                    __m256d vsp    = _mm256_set1_pd(spg.sign_prod);
                    __m256d vsign  = _mm256_set1_pd(-0.0);
                    __m256d vc_x   = _mm256_set1_pd(c_x);
                    __m256d vc_y   = _mm256_set1_pd(c_y);
                    bool strict0   = (cop0 == SSA_LT);
                    bool strict1   = spg.strict;

                    __m256d snap_zx = zx, snap_zy = zy, snap_cnt = cnt;
                    int64_t bstep = 0, blim = 1;
                    bool done[4] = { false, false, false, false };
                    int live_mask = 0xF, n_done = 0;
                    double saved[4][16];

                    for (int64_t it = 0; it < total_iters; it++) {
                        __m256d zx2 = _mm256_mul_pd(zx, zx);
                        __m256d zy2 = _mm256_mul_pd(zy, zy);
                        __m256d z2  = _mm256_add_pd(zx2, zy2);
                        __m256d m0v = strict0 ? _mm256_cmp_pd(z2, vr2, _CMP_LT_OQ)
                                              : _mm256_cmp_pd(z2, vr2, _CMP_LE_OQ);
                        int m0 = _mm256_movemask_pd(m0v) & live_mask;
                        if (m0 != 0) {
                            __m256d nzx = _mm256_add_pd(_mm256_sub_pd(zx2, zy2), cx);
                            __m256d nzy = _mm256_add_pd(_mm256_mul_pd(_mm256_mul_pd(vtwo, zx), zy), cy);
                            __m256d nct = _mm256_add_pd(cnt, vcstep);
                            zx  = _mm256_blendv_pd(zx,  nzx, m0v);
                            zy  = _mm256_blendv_pd(zy,  nzy, m0v);
                            cnt = _mm256_blendv_pd(cnt, nct, m0v);
                        }

                        __m256d ax = _mm256_add_pd(_mm256_mul_pd(vkx, zx), vox);
                        __m256d s1 = fast_trig_deg_avx2(ax, 0);
                        __m256d as1 = _mm256_andnot_pd(vsign, s1);
                        __m256d pass = strict1 ? _mm256_cmp_pd(as1, vtheta, _CMP_GT_OQ)
                                               : _mm256_cmp_pd(as1, vtheta, _CMP_GE_OQ);
                        int m1 = 0;
                        if ((_mm256_movemask_pd(pass) & live_mask) != 0) {
                            __m256d ay = _mm256_add_pd(_mm256_mul_pd(vky, zy), voy);
                            __m256d s2 = fast_trig_deg_avx2(ay, 0);
                            __m256d prod = _mm256_mul_pd(vsp, _mm256_mul_pd(s1, s2));
                            __m256d m1v = strict1 ? _mm256_cmp_pd(prod, vtheta, _CMP_GT_OQ)
                                                  : _mm256_cmp_pd(prod, vtheta, _CMP_GE_OQ);
                            m1 = _mm256_movemask_pd(m1v) & live_mask;
                            if (m1 != 0) {
                                if (set_x) zx = _mm256_blendv_pd(zx, vc_x, m1v);
                                if (set_y) zy = _mm256_blendv_pd(zy, vc_y, m1v);
                            }
                        }
                        if ((m0 | m1) == 0) break;

                        bstep++;
                        __m256d eq = _mm256_and_pd(_mm256_cmp_pd(zx, snap_zx, _CMP_EQ_OQ),
                                                   _mm256_cmp_pd(zy, snap_zy, _CMP_EQ_OQ));
                        int eqm = _mm256_movemask_pd(eq) & live_mask;
                        if (eqm) {
                            double czx[4], czy[4], cct[4], sct[4];
                            _mm256_storeu_pd(czx, zx);
                            _mm256_storeu_pd(czy, zy);
                            _mm256_storeu_pd(cct, cnt);
                            _mm256_storeu_pd(sct, snap_cnt);
                            int64_t rem = total_iters - 1 - it;
                            for (int l = 0; l < 4; l++) {
                                if (done[l] || !(eqm & (1 << l))) continue;
                                double dc = cct[l] - sct[l];
                                if (fabs(dc) <= 1e9 && floor(dc) == dc) {
                                    int64_t full = rem / bstep;
                                    int64_t tail = rem - full * bstep;
                                    for (int s = 0; s < depth; s++) saved[l][s] = s4[s][l];
                                    saved[l][sx] = czx[l];
                                    saved[l][sy] = czy[l];
                                    saved[l][cs] = cct[l] + (double)full * dc;
                                    if (tail > 0) exec_seq_loop_scalar(fn, S, saved[l], tail);
                                    done[l] = true;
                                    live_mask &= ~(1 << l);
                                    n_done++;
                                }
                            }
                            if (n_done == 4) break;
                        }
                        if (bstep == blim) {
                            blim <<= 1;
                            bstep = 0;
                            snap_zx = zx; snap_zy = zy; snap_cnt = cnt;
                        }
                    }

                    _mm256_storeu_pd(s4[sx], zx);
                    _mm256_storeu_pd(s4[sy], zy);
                    _mm256_storeu_pd(s4[cs], cnt);
                    for (int l = 0; l < 4; l++) {
                        if (done[l]) {
                            for (int s = 0; s < depth; s++) s4[s][l] = saved[l][s];
                        }
                    }
                    return;
                }
            }
        }
    }

    __m256d slots[16];
    for (int s = 0; s < depth; s++) slots[s] = _mm256_loadu_pd(s4[s]);
    __m256d vzero = _mm256_setzero_pd();
    __m256d vone  = _mm256_set1_pd(1.0);
    __m256d vsign = _mm256_set1_pd(-0.0);
    __m256d vhalf = _mm256_set1_pd(0.5);

    bool do_brent = (S->can_cycle_detect && S->n_counters == 1 && S->n_state >= 1 && S->n_state <= 4 && total_iters >= 4);
    int ns = S->n_state;
    int c0 = do_brent ? S->counter_slots[0] : 0;
    __m256d snap_st[4], snap_cnt = vzero;
    if (do_brent) {
        for (int m = 0; m < ns; m++) snap_st[m] = slots[S->state_slots[m]];
        snap_cnt = slots[c0];
    }
    int64_t bstep = 0, blim = 1;
    bool done[4] = { false, false, false, false };
    int live_mask = 0xF;
    int n_done = 0;
    double saved[4][16];

    for (int64_t it = 0; it < total_iters; it++) {
        int any_active_mask = 0;
        for (int j = 0; j < K; j++) {
            const ps_rerolled_loop *L = sub[j];
            const ssa_node *nodes = L->nodes;
            int nn = L->n_nodes;
            int cond_n = L->cond_node;
            int sc_n = L->sc_check_node;
            __m256d reg[64];
            __m256d cmask = vzero;
            bool skip_sub = false;
            for (int i = 0; i < nn; i++) {
                const ssa_node *nd = &nodes[i];
                switch (nd->op) {
                case SSA_INPUT: reg[i] = slots[nd->a]; break;
                case SSA_CONST: reg[i] = _mm256_set1_pd(nd->val); break;
                case SSA_ADD:   reg[i] = _mm256_add_pd(reg[nd->a], reg[nd->b]); break;
                case SSA_SUB:   reg[i] = _mm256_sub_pd(reg[nd->a], reg[nd->b]); break;
                case SSA_MUL:   reg[i] = _mm256_mul_pd(reg[nd->a], reg[nd->b]); break;
                case SSA_DIV:   reg[i] = _mm256_div_pd(reg[nd->a], reg[nd->b]); break;
                case SSA_NEG:   reg[i] = _mm256_xor_pd(reg[nd->a], vsign); break;
                case SSA_ABS:   reg[i] = _mm256_andnot_pd(vsign, reg[nd->a]); break;
                case SSA_SQRT:  reg[i] = _mm256_sqrt_pd(reg[nd->a]); break;
                case SSA_SIN:   reg[i] = fast_trig_deg_avx2(reg[nd->a], 0); break;
                case SSA_COS:   reg[i] = fast_trig_deg_avx2(reg[nd->a], 1); break;
                case SSA_FLOOR: reg[i] = _mm256_floor_pd(reg[nd->a]); break;
                case SSA_CEIL:  reg[i] = _mm256_ceil_pd(reg[nd->a]); break;
                case SSA_ROUND: reg[i] = _mm256_floor_pd(_mm256_add_pd(reg[nd->a], vhalf)); break;
                case SSA_TRUNC: reg[i] = _mm256_round_pd(reg[nd->a], _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC); break;
                case SSA_LT:    reg[i] = _mm256_and_pd(_mm256_cmp_pd(reg[nd->a], reg[nd->b], _CMP_LT_OQ), vone); break;
                case SSA_LE:    reg[i] = _mm256_and_pd(_mm256_cmp_pd(reg[nd->a], reg[nd->b], _CMP_LE_OQ), vone); break;
                case SSA_GT:    reg[i] = _mm256_and_pd(_mm256_cmp_pd(reg[nd->a], reg[nd->b], _CMP_GT_OQ), vone); break;
                case SSA_GE:    reg[i] = _mm256_and_pd(_mm256_cmp_pd(reg[nd->a], reg[nd->b], _CMP_GE_OQ), vone); break;
                case SSA_EQ:    reg[i] = _mm256_and_pd(_mm256_cmp_pd(reg[nd->a], reg[nd->b], _CMP_EQ_OQ), vone); break;
                case SSA_NE:    reg[i] = _mm256_and_pd(_mm256_cmp_pd(reg[nd->a], reg[nd->b], _CMP_NEQ_OQ), vone); break;
                case SSA_NOT:   reg[i] = _mm256_and_pd(_mm256_cmp_pd(reg[nd->a], vzero, _CMP_EQ_OQ), vone); break;
                default:        reg[i] = vzero; break;
                }
                if (i == sc_n) {
                    __m256d av = _mm256_andnot_pd(vsign, reg[i]);
                    __m256d vt = _mm256_set1_pd(L->sc_threshold);
                    __m256d pass = L->sc_strict ? _mm256_cmp_pd(av, vt, _CMP_GT_OQ)
                                                : _mm256_cmp_pd(av, vt, _CMP_GE_OQ);
                    if ((_mm256_movemask_pd(pass) & live_mask) == 0) { skip_sub = true; break; }
                }
                if (i == cond_n) {
                    cmask = _mm256_cmp_pd(reg[i], vzero, _CMP_NEQ_OQ);
                    int m = _mm256_movemask_pd(cmask) & live_mask;
                    if (m == 0) { skip_sub = true; break; }
                    any_active_mask |= m;
                }
            }
            if (!skip_sub) {
                __m256d nxt[16];
                for (int s = 0; s < depth; s++) nxt[s] = _mm256_blendv_pd(slots[s], reg[L->out_nodes[s]], cmask);
                for (int s = 0; s < depth; s++) slots[s] = nxt[s];
            }
        }
        if (any_active_mask == 0) break;

        if (do_brent) {
            bstep++;
            __m256d eq = _mm256_cmp_pd(slots[S->state_slots[0]], snap_st[0], _CMP_EQ_OQ);
            for (int m = 1; m < ns; m++) {
                eq = _mm256_and_pd(eq, _mm256_cmp_pd(slots[S->state_slots[m]], snap_st[m], _CMP_EQ_OQ));
            }
            int eqm = _mm256_movemask_pd(eq) & live_mask;
            if (eqm) {
                double cur_s[16][4], cur_c[4], sn_c[4];
                for (int s = 0; s < depth; s++) _mm256_storeu_pd(cur_s[s], slots[s]);
                _mm256_storeu_pd(cur_c, slots[c0]);
                _mm256_storeu_pd(sn_c, snap_cnt);
                int64_t rem = total_iters - 1 - it;
                for (int l = 0; l < 4; l++) {
                    if (done[l] || !(eqm & (1 << l))) continue;
                    double dc = cur_c[l] - sn_c[l];
                    if (fabs(dc) <= 1e9 && floor(dc) == dc) {
                        int64_t full = rem / bstep;
                        int64_t tail = rem - full * bstep;
                        for (int s = 0; s < depth; s++) saved[l][s] = cur_s[s][l];
                        saved[l][c0] += (double)full * dc;
                        if (tail > 0) exec_seq_loop_scalar(fn, S, saved[l], tail);
                        done[l] = true;
                        live_mask &= ~(1 << l);
                        n_done++;
                    }
                }
                if (n_done == 4) break;
            }
            if (bstep == blim) {
                blim <<= 1;
                bstep = 0;
                for (int m = 0; m < ns; m++) snap_st[m] = slots[S->state_slots[m]];
                snap_cnt = slots[c0];
            }
        }
    }

    for (int s = 0; s < depth; s++) _mm256_storeu_pd(s4[s], slots[s]);
    for (int l = 0; l < 4; l++) {
        if (done[l]) {
            for (int s = 0; s < depth; s++) s4[s][l] = saved[l][s];
        }
    }
}

static void exec_avx2_cycle_fast(const ps_rerolled_loop *L, double s4[16][4], int64_t total_iters) {
    if (L->jit4_fn && L->can_cycle_detect && L->n_counters > 0 && total_iters >= 32) {
        int depth = L->stack_depth;
        bool done[4] = { false, false, false, false };
        double saved[4][16];
        int64_t rem = total_iters;

        while (rem > 0) {
            int64_t info[2] = { 0, 0 };
            int64_t r = L->jit4_fn(&s4[0][0], L->consts, rem, info);
            if (r <= 0) break;
            int64_t period = info[0] > 0 ? info[0] : 1;
            int64_t lmask = info[1];
            int n_done = 0;
            int live_lane = -1;
            for (int l = 0; l < 4; l++) {
                if (done[l]) { n_done++; continue; }
                if (lmask & (1LL << l)) {
                    int64_t full = (r / period) * period;
                    int64_t tail = r - full;
                    for (int s = 0; s < depth; s++) saved[l][s] = s4[s][l];
                    for (int c = 0; c < L->n_counters; c++) {
                        saved[l][L->counter_slots[c]] += (double)full * L->counter_steps[c];
                    }
                    if (tail > 0) exec_rerolled_loop_scalar(L, saved[l], tail);
                    done[l] = true;
                    n_done++;
                } else {
                    live_lane = l;
                }
            }
            if (n_done == 4 || live_lane < 0) break;
            /* Duplicate a surviving lane into any done lanes so done lanes can't re-trigger cycle_exit */
            for (int l = 0; l < 4; l++) {
                if (done[l]) {
                    for (int s = 0; s < depth; s++) s4[s][l] = s4[s][live_lane];
                }
            }
            rem = r;
        }
        for (int l = 0; l < 4; l++) {
            if (done[l]) {
                for (int s = 0; s < depth; s++) s4[s][l] = saved[l][s];
            }
        }
        return;
    }
    if (!L->can_cycle_detect || L->n_counters == 0 || total_iters < 256) {
        exec_rerolled_loop_avx2(L, s4, total_iters);
        return;
    }
    static const int64_t k_steps[] = { 60, 120, 240, 420, 840, 1680 };
    int depth = L->stack_depth;
    int ns = L->n_state;
    int c0 = L->counter_slots[0];
    double c0_step = L->counter_steps[0];

    bool done[4] = { false, false, false, false };
    double saved[4][16];
    int64_t ran = 0;

    double pre_c0[4];
    for (int l = 0; l < 4; l++) pre_c0[l] = s4[c0][l];
    int64_t warm = 64;
    exec_rerolled_loop_avx2(L, s4, warm);
    ran += warm;
    int n_done = 0;
    for (int l = 0; l < 4; l++) {
        if (fabs((s4[c0][l] - pre_c0[l]) - (double)warm * c0_step) > 0.25) {
            done[l] = true; n_done++;
            for (int s = 0; s < depth; s++) saved[l][s] = s4[s][l];
        }
    }
    if (n_done == 4) return;

    int si = 0;
    while (ran < total_iters) {
        int64_t rem = total_iters - ran;
        int64_t step = k_steps[si < 5 ? si : 5];
        if (step > rem) step = rem;
        si++;

        double snap[4][4];
        for (int l = 0; l < 4; l++) {
            if (!done[l]) {
                pre_c0[l] = s4[c0][l];
                for (int k = 0; k < ns; k++) snap[l][k] = s4[L->state_slots[k]][l];
            }
        }

        exec_rerolled_loop_avx2(L, s4, step);
        ran += step;
        int64_t rem_after = total_iters - ran;

        for (int l = 0; l < 4; l++) {
            if (done[l]) continue;
            if (fabs((s4[c0][l] - pre_c0[l]) - (double)step * c0_step) > 0.25) {
                done[l] = true; n_done++;
                for (int s = 0; s < depth; s++) saved[l][s] = s4[s][l];
            } else if (rem_after > 0) {
                double cur[4];
                for (int k = 0; k < ns; k++) cur[k] = s4[L->state_slots[k]][l];
                if (lane_state_eq(cur, snap[l], ns)) {
                    int64_t full = (rem_after / step) * step;
                    int64_t tail = rem_after - full;
                    for (int s = 0; s < depth; s++) saved[l][s] = s4[s][l];
                    for (int c = 0; c < L->n_counters; c++) {
                        saved[l][L->counter_slots[c]] += (double)full * L->counter_steps[c];
                    }
                    if (tail > 0) {
                        exec_rerolled_loop_scalar(L, saved[l], tail);
                    }
                    done[l] = true; n_done++;
                }
            }
        }
        if (n_done == 4) break;
    }

    for (int l = 0; l < 4; l++) {
        if (done[l]) {
            for (int s = 0; s < depth; s++) s4[s][l] = saved[l][s];
        }
    }
}
#endif

static int eval_prefix_to_pc(const pgb_ps_func *fn, int stop_pc, double *stk, int sp) {
    return run_code(fn, 0, stop_pc, stk, sp);
}

#if PGB_ARM64 || PGB_AVX2
static inline int32_t km_canon_p(int32_t v, int32_t p) {
    int32_t r = v % p;
    return r < 0 ? r + p : r;
}
static inline void km_apply_round(const ps_keyed_loop *K, int r, int32_t *xf, int32_t *yf) {
    int64_t p = K->p;
    __int128 acc = (__int128)(*xf) + (__int128)K->quad_q[r] * (*yf) * (*yf)
                 + (__int128)K->lin_c[r] * (*yf) + (__int128)K->keys[r];
    int32_t nxt = (int32_t)(acc % p);
    if (nxt < 0) nxt += (int32_t)p;
    *xf = *yf;
    *yf = nxt;
}
#if (PGB_APPLE && PGB_ARM64) || PGB_AVX2
static inline void km_apply_odd_tail(const ps_keyed_loop *K, int32_t *xf, int32_t *yf) {
    km_apply_round(K, K->n_rounds - 1, xf, yf);
}
#endif
#endif

static void flush_keyed_strip(const pgb_ps_func *fn, const ps_keyed_loop *K, int kpc,
                              uint8_t *out_rgba, int w,
                              const uint16_t *px_x, const uint16_t *px_y,
                              int32_t *xs, int32_t *ys, int count) {
    int32_t p = (int32_t)K->p;
    int32_t half_p = p / 2;
    int nr = K->n_rounds;
    (void)half_p;
    (void)nr;

#if PGB_ARM64
#if PGB_APPLE
    if (!K->has_linear && (K->neon5_ok || K->shift_ok) && K->jit_dual_fn && nr >= 4 && count >= 118) {
        /* Astra Pass 2 §5 Dual-issue 118-sample path: 96 NEON + 2x11 L1D scalar = 118 px/batch! */
        const int16_t *ck_src = K->shift_ok ? K->shift_c : K->c_keys;
        int16_t b_use = K->shift_ok ? K->shift_b : K->b_mod;
        int n_batches = (count + 117) / 118;
        int16_t xy_buf[24 * 192] __attribute__((aligned(64)));
        uint64_t sc_a[24 * 22] __attribute__((aligned(64)));
        uint64_t sc_b[24 * 22] __attribute__((aligned(64)));
        int16_t tile_buf[256 * 32] __attribute__((aligned(64)));
        int16_t consts_vec[24] __attribute__((aligned(16)));
        for (int i = 0; i < 8; i++) {
            consts_vec[i]      = b_use;
            consts_vec[8 + i]  = (int16_t)(-(int32_t)K->m);
            consts_vec[16 + i] = (int16_t)p;
        }
        const uint64_t *tbl = K->sc_table;
        for (int b = 0; b < n_batches; b++) {
            int base = b * 118;
            int16_t *bx = &xy_buf[b * 192];
            int16_t *by = bx + 96;
            for (int l = 0; l < 96; l++) {
                int idx = base + l;
                if (idx < count) {
                    int32_t xv = xs[idx], yv = ys[idx];
                    bx[l] = (int16_t)((xv > half_p) ? (xv - p) : xv);
                    by[l] = (int16_t)((yv > half_p) ? (yv - p) : yv);
                } else {
                    bx[l] = 0; by[l] = 0;
                }
            }
            uint64_t *sa = &sc_a[b * 22];
            uint64_t *sb = &sc_b[b * 22];
            for (int l = 0; l < 11; l++) {
                int idx_a = base + 96 + l;
                if (idx_a < count) {
                    sa[l]      = tbl[km_canon_p(xs[idx_a], p)];
                    sa[11 + l] = tbl[km_canon_p(ys[idx_a], p)];
                } else {
                    sa[l] = tbl[0]; sa[11 + l] = tbl[0];
                }
                int idx_b = base + 107 + l;
                if (idx_b < count) {
                    sb[l]      = tbl[km_canon_p(xs[idx_b], p)];
                    sb[11 + l] = tbl[km_canon_p(ys[idx_b], p)];
                } else {
                    sb[l] = tbl[0]; sb[11 + l] = tbl[0];
                }
            }
        }

        int total_pairs = nr / 2;
        int half_pairs = total_pairs / 2;
        for (int po = 0; po < half_pairs; po += 128) {
            int tp = half_pairs - po;
            if (tp > 128) tp = 128;
            int tr = tp * 2;
            const int16_t *ck = ck_src + po * 2;
            for (int r = 0; r < tr; r++) {
                int16x8_t v = vdupq_n_s16(ck[r]);
                int16_t *dst = &tile_buf[r * 32];
                vst1q_s16(dst, v); vst1q_s16(dst + 8, v);
                vst1q_s16(dst + 16, v); vst1q_s16(dst + 24, v);
            }
            const uint64_t *const *ap = K->sc_A_ptrs + po * 4;
            for (int b = 0; b < n_batches; b++) {
                K->jit_dual_fn(&xy_buf[b * 192], tile_buf, (uint32_t)tp, consts_vec, &sc_a[b * 22], ap);
            }
        }
        for (int po = half_pairs; po < 2 * half_pairs; po += 128) {
            int tp = 2 * half_pairs - po;
            if (tp > 128) tp = 128;
            int tr = tp * 2;
            const int16_t *ck = ck_src + po * 2;
            for (int r = 0; r < tr; r++) {
                int16x8_t v = vdupq_n_s16(ck[r]);
                int16_t *dst = &tile_buf[r * 32];
                vst1q_s16(dst, v); vst1q_s16(dst + 8, v);
                vst1q_s16(dst + 16, v); vst1q_s16(dst + 24, v);
            }
            const uint64_t *const *ap = K->sc_A_ptrs + (po - half_pairs) * 4;
            for (int b = 0; b < n_batches; b++) {
                K->jit_dual_fn(&xy_buf[b * 192], tile_buf, (uint32_t)tp, consts_vec, &sc_b[b * 22], ap);
            }
        }
        if (2 * half_pairs < total_pairs && K->jit_neon5_fn) {
            const int16_t *ck = ck_src + (2 * half_pairs) * 2;
            for (int r = 0; r < 2; r++) {
                int16x8_t v = vdupq_n_s16(ck[r]);
                int16_t *dst = &tile_buf[r * 32];
                vst1q_s16(dst, v); vst1q_s16(dst + 8, v);
                vst1q_s16(dst + 16, v); vst1q_s16(dst + 24, v);
            }
            for (int b = 0; b < n_batches; b++) {
                K->jit_neon5_fn(&xy_buf[b * 192], tile_buf, 1u, consts_vec);
            }
        }

        bool odd_tail = (nr & 1) != 0;
        int sc_done = 4 * half_pairs;
        for (int b = 0; b < n_batches; b++) {
            int base = b * 118;
            const int16_t *bx = &xy_buf[b * 192];
            const int16_t *by = bx + 96;
            int lim_n = count - base;
            if (lim_n > 96) lim_n = 96;
            for (int l = 0; l < lim_n; l++) {
                int32_t xf = km_canon_p((int32_t)bx[l], p);
                int32_t yf = km_canon_p((int32_t)by[l], p);
                if (odd_tail) km_apply_odd_tail(K, &xf, &yf);
                double stk[128], rgb[4] = { 0 };
                stk[0] = (double)xf; stk[1] = (double)yf;
                eval_from_pc(fn, kpc + 1, stk, 2, rgb);
                uint8_t *dst = out_rgba + ((size_t)px_y[base + l] * (size_t)w + (size_t)px_x[base + l]) * 4u;
                write_rgb_px(dst, fn->n_out, rgb);
            }
            for (int gsc = 0; gsc < 2; gsc++) {
                const uint64_t *sc = (gsc == 0) ? &sc_a[b * 22] : &sc_b[b * 22];
                int off = 96 + gsc * 11;
                for (int l = 0; l < 11 && base + off + l < count; l++) {
                    uint64_t sxv = sc[l], syv = sc[11 + l];
                    for (int r = sc_done; r < nr; r++) {
                        uint32_t idx = (uint32_t)sxv + (uint32_t)(syv >> 32);
                        uint64_t nxt = K->sc_A_ptrs[r][idx];
                        sxv = syv; syv = nxt;
                    }
                    double stk[128], rgb[4] = { 0 };
                    stk[0] = (double)(uint32_t)sxv;
                    stk[1] = (double)(uint32_t)syv;
                    eval_from_pc(fn, kpc + 1, stk, 2, rgb);
                    int idx_p = base + off + l;
                    uint8_t *dst = out_rgba + ((size_t)px_y[idx_p] * (size_t)w + (size_t)px_x[idx_p]) * 4u;
                    write_rgb_px(dst, fn->n_out, rgb);
                }
            }
        }
        return;
    }
    if (!K->has_linear && (K->neon5_ok || K->shift_ok) && K->jit_neon5_fn) {
        const int16_t *ck_src = K->shift_ok ? K->shift_c : K->c_keys;
        int16_t b_use = K->shift_ok ? K->shift_b : K->b_mod;
        int n_batches = (count + 95) / 96;
        int16_t xy_buf[32 * 192] __attribute__((aligned(64)));
        int16_t tile_buf[256 * 32] __attribute__((aligned(64)));
        int16_t consts_vec[24] __attribute__((aligned(16)));
        for (int i = 0; i < 8; i++) {
            consts_vec[i]      = b_use;
            consts_vec[8 + i]  = (int16_t)(-(int32_t)K->m);
            consts_vec[16 + i] = (int16_t)p;
        }
        for (int b = 0; b < n_batches; b++) {
            int base = b * 96;
            int16_t *bx = &xy_buf[b * 192];
            int16_t *by = bx + 96;
            for (int l = 0; l < 96; l++) {
                int idx = base + l;
                if (idx < count) {
                    int32_t xv = xs[idx], yv = ys[idx];
                    bx[l] = (int16_t)((xv > half_p) ? (xv - p) : xv);
                    by[l] = (int16_t)((yv > half_p) ? (yv - p) : yv);
                } else {
                    bx[l] = 0; by[l] = 0;
                }
            }
        }
        int total_pairs = nr / 2;
        for (int po = 0; po < total_pairs; po += 128) {
            int tp = total_pairs - po;
            if (tp > 128) tp = 128;
            int tr = tp * 2;
            const int16_t *ck = ck_src + po * 2;
            for (int r = 0; r < tr; r++) {
                int16x8_t v = vdupq_n_s16(ck[r]);
                int16_t *dst = &tile_buf[r * 32];
                vst1q_s16(dst, v); vst1q_s16(dst + 8, v);
                vst1q_s16(dst + 16, v); vst1q_s16(dst + 24, v);
            }
            for (int b = 0; b < n_batches; b++) {
                K->jit_neon5_fn(&xy_buf[b * 192], tile_buf, (uint32_t)tp, consts_vec);
            }
        }
        bool odd_tail = (nr & 1) != 0;
        for (int b = 0; b < n_batches; b++) {
            int base = b * 96;
            int lim = count - base;
            if (lim > 96) lim = 96;
            const int16_t *bx = &xy_buf[b * 192];
            const int16_t *by = bx + 96;
            for (int l = 0; l < lim; l++) {
                int32_t xf = km_canon_p((int32_t)bx[l], p);
                int32_t yf = km_canon_p((int32_t)by[l], p);
                if (odd_tail) km_apply_odd_tail(K, &xf, &yf);
                double stk[128], rgb[4] = { 0 };
                stk[0] = (double)xf; stk[1] = (double)yf;
                eval_from_pc(fn, kpc + 1, stk, 2, rgb);
                uint8_t *dst = out_rgba + ((size_t)px_y[base + l] * (size_t)w + (size_t)px_x[base + l]) * 4u;
                write_rgb_px(dst, fn->n_out, rgb);
            }
        }
        return;
    }
#endif /* PGB_APPLE pure-quad JITs */
    if (K->mont_ok && K->mont_lazy2) {
        /* Universal ARM64 NEON Rounds-Outer L1-resident Shoup 3-mul linear + Lazy-2 Mont16 quad!
         * Works on BOTH Apple Silicon (macOS) AND Linux aarch64 for ALL odd primes in [3, 16383]!
         * 4-vector interleaved ILP hides 3-cycle multiply latency with zero register spills (~4.0 muls/vec avg!). */
        int n_vecs = (count + 7) / 8;
        int16_t x_buf[3072] __attribute__((aligned(64)));
        int16_t y_buf[3072] __attribute__((aligned(64)));
        int32_t R_mod = K->mont_R;
        int32_t R_inv = K->mont_R_inv;
        for (int i = 0; i < count; i++) {
            int32_t xv = (int32_t)(((int64_t)xs[i] * R_mod) % p);
            int32_t yv = (int32_t)(((int64_t)ys[i] * R_mod) % p);
            x_buf[i] = (int16_t)((xv > half_p) ? (xv - p) : xv);
            y_buf[i] = (int16_t)((yv > half_p) ? (yv - p) : yv);
        }
        for (int i = count; i < n_vecs * 8; i++) { x_buf[i] = 0; y_buf[i] = 0; }
        int16x8_t vpinv = vdupq_n_s16(K->mont_p_inv);
        int16x8_t vm    = vdupq_n_s16(K->mont_m);
        int16x8_t vp    = vdupq_n_s16((int16_t)p);
        int total_pairs = nr / 2;
        int pairs_done  = total_pairs & ~1;
        int r_done      = pairs_done * 2;
        const int16_t *kh  = K->mont_k_hat;
        const int16_t *lc  = K->lin_c_centered;
        const int16_t *cmc = K->mont_c_mc;
        const int32_t *qq  = K->quad_q;

        for (int pair = 0; pair < pairs_done; pair++) {
            bool red = (pair & 1) != 0;
            for (int half = 0; half < 2; half++) {
                int r = pair * 2 + half;
                int16_t *dst = (half == 0) ? x_buf : y_buf;
                const int16_t *src = (half == 0) ? y_buf : x_buf;
                int16x8_t vk = vdupq_n_s16(kh[r]);
                if (qq[r]) {
                    if (!red) {
                        int b = 0;
                        for (; b + 3 < n_vecs; b += 4) {
                            int16x8_t y0 = vld1q_s16(src + (b + 0) * 8);
                            int16x8_t y1 = vld1q_s16(src + (b + 1) * 8);
                            int16x8_t y2 = vld1q_s16(src + (b + 2) * 8);
                            int16x8_t y3 = vld1q_s16(src + (b + 3) * 8);
                            int16x8_t lo0 = vmulq_s16(y0, y0), lo1 = vmulq_s16(y1, y1);
                            int16x8_t lo2 = vmulq_s16(y2, y2), lo3 = vmulq_s16(y3, y3);
                            int16x8_t hi0 = vqrdmulhq_s16(y0, y0), hi1 = vqrdmulhq_s16(y1, y1);
                            int16x8_t hi2 = vqrdmulhq_s16(y2, y2), hi3 = vqrdmulhq_s16(y3, y3);
                            int16x8_t u0 = vmulq_s16(lo0, vpinv), u1 = vmulq_s16(lo1, vpinv);
                            int16x8_t u2 = vmulq_s16(lo2, vpinv), u3 = vmulq_s16(lo3, vpinv);
                            int16x8_t x0 = vaddq_s16(vld1q_s16(dst + (b + 0) * 8), vk);
                            int16x8_t x1 = vaddq_s16(vld1q_s16(dst + (b + 1) * 8), vk);
                            int16x8_t x2 = vaddq_s16(vld1q_s16(dst + (b + 2) * 8), vk);
                            int16x8_t x3 = vaddq_s16(vld1q_s16(dst + (b + 3) * 8), vk);
                            int16x8_t uh0 = vqrdmulhq_s16(u0, vp), uh1 = vqrdmulhq_s16(u1, vp);
                            int16x8_t uh2 = vqrdmulhq_s16(u2, vp), uh3 = vqrdmulhq_s16(u3, vp);
                            x0 = vsubq_s16(vaddq_s16(x0, hi0), uh0);
                            x1 = vsubq_s16(vaddq_s16(x1, hi1), uh1);
                            x2 = vsubq_s16(vaddq_s16(x2, hi2), uh2);
                            x3 = vsubq_s16(vaddq_s16(x3, hi3), uh3);
                            vst1q_s16(dst + (b + 0) * 8, x0);
                            vst1q_s16(dst + (b + 1) * 8, x1);
                            vst1q_s16(dst + (b + 2) * 8, x2);
                            vst1q_s16(dst + (b + 3) * 8, x3);
                        }
                        for (; b < n_vecs; b++) {
                            int16x8_t y0 = vld1q_s16(src + b * 8);
                            int16x8_t x0 = vaddq_s16(vld1q_s16(dst + b * 8), vk);
                            int16x8_t u0 = vmulq_s16(vmulq_s16(y0, y0), vpinv);
                            x0 = vsubq_s16(vaddq_s16(x0, vqrdmulhq_s16(y0, y0)), vqrdmulhq_s16(u0, vp));
                            vst1q_s16(dst + b * 8, x0);
                        }
                    } else {
                        int b = 0;
                        for (; b + 3 < n_vecs; b += 4) {
                            int16x8_t y0 = vld1q_s16(src + (b + 0) * 8);
                            int16x8_t y1 = vld1q_s16(src + (b + 1) * 8);
                            int16x8_t y2 = vld1q_s16(src + (b + 2) * 8);
                            int16x8_t y3 = vld1q_s16(src + (b + 3) * 8);
                            int16x8_t lo0 = vmulq_s16(y0, y0), lo1 = vmulq_s16(y1, y1);
                            int16x8_t lo2 = vmulq_s16(y2, y2), lo3 = vmulq_s16(y3, y3);
                            int16x8_t hi0 = vqrdmulhq_s16(y0, y0), hi1 = vqrdmulhq_s16(y1, y1);
                            int16x8_t hi2 = vqrdmulhq_s16(y2, y2), hi3 = vqrdmulhq_s16(y3, y3);
                            int16x8_t u0 = vmulq_s16(lo0, vpinv), u1 = vmulq_s16(lo1, vpinv);
                            int16x8_t u2 = vmulq_s16(lo2, vpinv), u3 = vmulq_s16(lo3, vpinv);
                            int16x8_t x0 = vaddq_s16(vld1q_s16(dst + (b + 0) * 8), vk);
                            int16x8_t x1 = vaddq_s16(vld1q_s16(dst + (b + 1) * 8), vk);
                            int16x8_t x2 = vaddq_s16(vld1q_s16(dst + (b + 2) * 8), vk);
                            int16x8_t x3 = vaddq_s16(vld1q_s16(dst + (b + 3) * 8), vk);
                            int16x8_t uh0 = vqrdmulhq_s16(u0, vp), uh1 = vqrdmulhq_s16(u1, vp);
                            int16x8_t uh2 = vqrdmulhq_s16(u2, vp), uh3 = vqrdmulhq_s16(u3, vp);
                            x0 = vsubq_s16(vaddq_s16(x0, hi0), uh0);
                            x1 = vsubq_s16(vaddq_s16(x1, hi1), uh1);
                            x2 = vsubq_s16(vaddq_s16(x2, hi2), uh2);
                            x3 = vsubq_s16(vaddq_s16(x3, hi3), uh3);
                            int16x8_t q0 = vqrdmulhq_s16(x0, vm), q1 = vqrdmulhq_s16(x1, vm);
                            int16x8_t q2 = vqrdmulhq_s16(x2, vm), q3 = vqrdmulhq_s16(x3, vm);
                            x0 = vmlsq_s16(x0, q0, vp); x1 = vmlsq_s16(x1, q1, vp);
                            x2 = vmlsq_s16(x2, q2, vp); x3 = vmlsq_s16(x3, q3, vp);
                            vst1q_s16(dst + (b + 0) * 8, x0);
                            vst1q_s16(dst + (b + 1) * 8, x1);
                            vst1q_s16(dst + (b + 2) * 8, x2);
                            vst1q_s16(dst + (b + 3) * 8, x3);
                        }
                        for (; b < n_vecs; b++) {
                            int16x8_t y0 = vld1q_s16(src + b * 8);
                            int16x8_t x0 = vaddq_s16(vld1q_s16(dst + b * 8), vk);
                            int16x8_t u0 = vmulq_s16(vmulq_s16(y0, y0), vpinv);
                            x0 = vsubq_s16(vaddq_s16(x0, vqrdmulhq_s16(y0, y0)), vqrdmulhq_s16(u0, vp));
                            x0 = vmlsq_s16(x0, vqrdmulhq_s16(x0, vm), vp);
                            vst1q_s16(dst + b * 8, x0);
                        }
                    }
                } else {
                    int16x8_t vc  = vdupq_n_s16(lc[r]);
                    int16x8_t vmc = vdupq_n_s16(cmc[r]);
                    if (!red) {
                        int b = 0;
                        for (; b + 3 < n_vecs; b += 4) {
                            int16x8_t y0 = vld1q_s16(src + (b + 0) * 8);
                            int16x8_t y1 = vld1q_s16(src + (b + 1) * 8);
                            int16x8_t y2 = vld1q_s16(src + (b + 2) * 8);
                            int16x8_t y3 = vld1q_s16(src + (b + 3) * 8);
                            int16x8_t q0 = vqrdmulhq_s16(y0, vmc), q1 = vqrdmulhq_s16(y1, vmc);
                            int16x8_t q2 = vqrdmulhq_s16(y2, vmc), q3 = vqrdmulhq_s16(y3, vmc);
                            int16x8_t x0 = vaddq_s16(vld1q_s16(dst + (b + 0) * 8), vk);
                            int16x8_t x1 = vaddq_s16(vld1q_s16(dst + (b + 1) * 8), vk);
                            int16x8_t x2 = vaddq_s16(vld1q_s16(dst + (b + 2) * 8), vk);
                            int16x8_t x3 = vaddq_s16(vld1q_s16(dst + (b + 3) * 8), vk);
                            x0 = vmlaq_s16(x0, y0, vc); x1 = vmlaq_s16(x1, y1, vc);
                            x2 = vmlaq_s16(x2, y2, vc); x3 = vmlaq_s16(x3, y3, vc);
                            x0 = vmlsq_s16(x0, q0, vp); x1 = vmlsq_s16(x1, q1, vp);
                            x2 = vmlsq_s16(x2, q2, vp); x3 = vmlsq_s16(x3, q3, vp);
                            vst1q_s16(dst + (b + 0) * 8, x0);
                            vst1q_s16(dst + (b + 1) * 8, x1);
                            vst1q_s16(dst + (b + 2) * 8, x2);
                            vst1q_s16(dst + (b + 3) * 8, x3);
                        }
                        for (; b < n_vecs; b++) {
                            int16x8_t y0 = vld1q_s16(src + b * 8);
                            int16x8_t q0 = vqrdmulhq_s16(y0, vmc);
                            int16x8_t x0 = vaddq_s16(vld1q_s16(dst + b * 8), vk);
                            x0 = vmlsq_s16(vmlaq_s16(x0, y0, vc), q0, vp);
                            vst1q_s16(dst + b * 8, x0);
                        }
                    } else {
                        int b = 0;
                        for (; b + 3 < n_vecs; b += 4) {
                            int16x8_t y0 = vld1q_s16(src + (b + 0) * 8);
                            int16x8_t y1 = vld1q_s16(src + (b + 1) * 8);
                            int16x8_t y2 = vld1q_s16(src + (b + 2) * 8);
                            int16x8_t y3 = vld1q_s16(src + (b + 3) * 8);
                            int16x8_t q0 = vqrdmulhq_s16(y0, vmc), q1 = vqrdmulhq_s16(y1, vmc);
                            int16x8_t q2 = vqrdmulhq_s16(y2, vmc), q3 = vqrdmulhq_s16(y3, vmc);
                            int16x8_t x0 = vaddq_s16(vld1q_s16(dst + (b + 0) * 8), vk);
                            int16x8_t x1 = vaddq_s16(vld1q_s16(dst + (b + 1) * 8), vk);
                            int16x8_t x2 = vaddq_s16(vld1q_s16(dst + (b + 2) * 8), vk);
                            int16x8_t x3 = vaddq_s16(vld1q_s16(dst + (b + 3) * 8), vk);
                            x0 = vmlaq_s16(x0, y0, vc); x1 = vmlaq_s16(x1, y1, vc);
                            x2 = vmlaq_s16(x2, y2, vc); x3 = vmlaq_s16(x3, y3, vc);
                            x0 = vmlsq_s16(x0, q0, vp); x1 = vmlsq_s16(x1, q1, vp);
                            x2 = vmlsq_s16(x2, q2, vp); x3 = vmlsq_s16(x3, q3, vp);
                            int16x8_t r0 = vqrdmulhq_s16(x0, vm), r1 = vqrdmulhq_s16(x1, vm);
                            int16x8_t r2 = vqrdmulhq_s16(x2, vm), r3 = vqrdmulhq_s16(x3, vm);
                            x0 = vmlsq_s16(x0, r0, vp); x1 = vmlsq_s16(x1, r1, vp);
                            x2 = vmlsq_s16(x2, r2, vp); x3 = vmlsq_s16(x3, r3, vp);
                            vst1q_s16(dst + (b + 0) * 8, x0);
                            vst1q_s16(dst + (b + 1) * 8, x1);
                            vst1q_s16(dst + (b + 2) * 8, x2);
                            vst1q_s16(dst + (b + 3) * 8, x3);
                        }
                        for (; b < n_vecs; b++) {
                            int16x8_t y0 = vld1q_s16(src + b * 8);
                            int16x8_t q0 = vqrdmulhq_s16(y0, vmc);
                            int16x8_t x0 = vaddq_s16(vld1q_s16(dst + b * 8), vk);
                            x0 = vmlsq_s16(vmlaq_s16(x0, y0, vc), q0, vp);
                            x0 = vmlsq_s16(x0, vqrdmulhq_s16(x0, vm), vp);
                            vst1q_s16(dst + b * 8, x0);
                        }
                    }
                }
            }
        }
        for (int i = 0; i < count; i++) {
            int32_t xf = (int32_t)(((int64_t)km_canon_p((int32_t)x_buf[i], p) * R_inv) % p);
            int32_t yf = (int32_t)(((int64_t)km_canon_p((int32_t)y_buf[i], p) * R_inv) % p);
            for (int r = r_done; r < nr; r++) km_apply_round(K, r, &xf, &yf);
            double stk[128], rgb[4] = { 0 };
            stk[0] = (double)xf; stk[1] = (double)yf;
            eval_from_pc(fn, kpc + 1, stk, 2, rgb);
            uint8_t *dst = out_rgba + ((size_t)px_y[i] * (size_t)w + (size_t)px_x[i]) * 4u;
            write_rgb_px(dst, fn->n_out, rgb);
        }
        return;
    }
#if PGB_APPLE
    if (K->shift_ok && K->has_linear && K->jit_mixed_fn) {
        /* Tier 1A Mixed Quad+Linear 64-sample branchless SSRA+MLS ARM64 NEON JIT */
        int n_batches = (count + 63) / 64;
        int16_t xy_buf[45 * 128] __attribute__((aligned(64)));
        int16_t tile_buf[256 * 24] __attribute__((aligned(64)));
        int16_t consts_vec[24] __attribute__((aligned(16)));
        for (int i = 0; i < 8; i++) {
            consts_vec[i]      = K->shift_b;
            consts_vec[8 + i]  = 0;
            consts_vec[16 + i] = (int16_t)p;
        }
        for (int b = 0; b < n_batches; b++) {
            int base = b * 64;
            int16_t *bx = &xy_buf[b * 128];
            int16_t *by = bx + 64;
            for (int l = 0; l < 64; l++) {
                int idx = base + l;
                if (idx < count) {
                    int32_t xv = xs[idx], yv = ys[idx];
                    bx[l] = (int16_t)((xv > half_p) ? (xv - p) : xv);
                    by[l] = (int16_t)((yv > half_p) ? (yv - p) : yv);
                } else {
                    bx[l] = 0; by[l] = 0;
                }
            }
        }
        int total_pairs = nr / 2;
        for (int po = 0; po < total_pairs; po += 128) {
            int tp = total_pairs - po;
            if (tp > 128) tp = 128;
            int tr = tp * 2;
            int roff = po * 2;
            for (int r = 0; r < tr; r++) {
                int ri = roff + r;
                int16_t sc_val = K->shift_c[ri];
                int16_t m_and  = (K->quad_q[ri] != 0) ? (int16_t)-1 : (int16_t)0;
                int16_t m_or   = (K->quad_q[ri] != 0) ? (int16_t)0  : K->lin_c_centered[ri];
                int16_t *dst = &tile_buf[r * 24];
                vst1q_s16(dst,      vdupq_n_s16(sc_val));
                vst1q_s16(dst + 8,  vdupq_n_s16(m_and));
                vst1q_s16(dst + 16, vdupq_n_s16(m_or));
            }
            for (int b = 0; b < n_batches; b++) {
                K->jit_mixed_fn(&xy_buf[b * 128], tile_buf, (uint32_t)tp, consts_vec);
            }
        }
        bool odd_tail = (nr & 1) != 0;
        for (int b = 0; b < n_batches; b++) {
            int base = b * 64;
            int lim = count - base;
            if (lim > 64) lim = 64;
            const int16_t *bx = &xy_buf[b * 128];
            const int16_t *by = bx + 64;
            for (int l = 0; l < lim; l++) {
                int32_t xf = km_canon_p((int32_t)bx[l], p);
                int32_t yf = km_canon_p((int32_t)by[l], p);
                if (odd_tail) km_apply_odd_tail(K, &xf, &yf);
                double stk[128], rgb[4] = { 0 };
                stk[0] = (double)xf; stk[1] = (double)yf;
                eval_from_pc(fn, kpc + 1, stk, 2, rgb);
                uint8_t *dst = out_rgba + ((size_t)px_y[base + l] * (size_t)w + (size_t)px_x[base + l]) * 4u;
                write_rgb_px(dst, fn->n_out, rgb);
            }
        }
        return;
    }
    if (K->mont_ok && K->jit_mont_fn) {
        /* Tier 1B Universal 64-sample ARM64 NEON Montgomery16 JIT (ANY odd p < 16384!) */
        int n_batches = (count + 63) / 64;
        int16_t xy_buf[45 * 128] __attribute__((aligned(64)));
        int16_t tile_buf[256 * 24] __attribute__((aligned(64)));
        int16_t consts_vec[24] __attribute__((aligned(16)));
        for (int i = 0; i < 8; i++) {
            consts_vec[i]      = K->mont_p_inv;
            consts_vec[8 + i]  = K->mont_m;
            consts_vec[16 + i] = (int16_t)p;
        }
        int32_t R_mod = K->mont_R;
        int32_t R_inv = K->mont_R_inv;
        for (int b = 0; b < n_batches; b++) {
            int base = b * 64;
            int16_t *bx = &xy_buf[b * 128];
            int16_t *by = bx + 64;
            for (int l = 0; l < 64; l++) {
                int idx = base + l;
                if (idx < count) {
                    int32_t xv = (int32_t)(((int64_t)xs[idx] * R_mod) % p);
                    int32_t yv = (int32_t)(((int64_t)ys[idx] * R_mod) % p);
                    bx[l] = (int16_t)((xv > half_p) ? (xv - p) : xv);
                    by[l] = (int16_t)((yv > half_p) ? (yv - p) : yv);
                } else {
                    bx[l] = 0; by[l] = 0;
                }
            }
        }
        int total_pairs = nr / 2;
        int pairs_done = K->mont_lazy2 ? (total_pairs & ~1) : total_pairs;
        for (int po = 0; po < pairs_done; po += 128) {
            int tp = pairs_done - po;
            if (tp > 128) tp = 128;
            int tr = tp * 2;
            int roff = po * 2;
            const int16_t *ksrc = (!K->mont_lazy2 && K->mont_use_shift) ? K->mont_c_k : K->mont_k_hat;
            for (int r = 0; r < tr; r++) {
                int ri = roff + r;
                int16_t kh = ksrc[ri];
                int16_t m_and = (K->quad_q[ri] != 0) ? (int16_t)-1 : (int16_t)0;
                int16_t m_or  = (K->quad_q[ri] != 0) ? (int16_t)0  : K->mont_c_hat[ri];
                int16_t *dst = &tile_buf[r * 24];
                vst1q_s16(dst,      vdupq_n_s16(kh));
                vst1q_s16(dst + 8,  vdupq_n_s16(m_and));
                vst1q_s16(dst + 16, vdupq_n_s16(m_or));
            }
            uint32_t cnt_arg = K->mont_lazy2 ? (uint32_t)(tp / 2) : (uint32_t)tp;
            for (int b = 0; b < n_batches; b++) {
                K->jit_mont_fn(&xy_buf[b * 128], tile_buf, cnt_arg, consts_vec);
            }
        }
        int r_done = pairs_done * 2;
        for (int b = 0; b < n_batches; b++) {
            int base = b * 64;
            int lim = count - base;
            if (lim > 64) lim = 64;
            const int16_t *bx = &xy_buf[b * 128];
            const int16_t *by = bx + 64;
            for (int l = 0; l < lim; l++) {
                int32_t xf = (int32_t)(((int64_t)km_canon_p((int32_t)bx[l], p) * R_inv) % p);
                int32_t yf = (int32_t)(((int64_t)km_canon_p((int32_t)by[l], p) * R_inv) % p);
                for (int r = r_done; r < nr; r++) km_apply_round(K, r, &xf, &yf);
                double stk[128], rgb[4] = { 0 };
                stk[0] = (double)xf; stk[1] = (double)yf;
                eval_from_pc(fn, kpc + 1, stk, 2, rgb);
                uint8_t *dst = out_rgba + ((size_t)px_y[base + l] * (size_t)w + (size_t)px_x[base + l]) * 4u;
                write_rgb_px(dst, fn->n_out, rgb);
            }
        }
        return;
    }
#endif /* PGB_APPLE fallback JITs */
#elif PGB_AVX2
    if (K->shift_ok && (!K->has_linear || !K->mont_lazy2)) {
        /* Tier 1A: 6-chain AVX2 VPSRAW (96 px/batch, supports pure quadratic AND mixed quad+linear!) */
        int n_vecs = (count + 15) / 16;
        int16_t x_buf[3072] __attribute__((aligned(32)));
        int16_t y_buf[3072] __attribute__((aligned(32)));
        for (int i = 0; i < count; i++) {
            x_buf[i] = (int16_t)((xs[i] > half_p) ? (xs[i] - p) : xs[i]);
            y_buf[i] = (int16_t)((ys[i] > half_p) ? (ys[i] - p) : ys[i]);
        }
        for (int i = count; i < n_vecs * 16; i++) { x_buf[i] = 0; y_buf[i] = 0; }
        __m256i vb = _mm256_set1_epi16(K->shift_b);
        __m256i vp = _mm256_set1_epi16((int16_t)p);
        int total_pairs = nr / 2;
        const int16_t *sk = K->shift_kappa;
        const int32_t *qq = K->quad_q;
        const int16_t *lc = K->lin_c_centered;
        int sh = K->shift_s;
        for (int b = 0; b < n_vecs; b += 6) {
            int nv = n_vecs - b;
            if (nv > 6) nv = 6;
            __m256i X0 = _mm256_load_si256((const __m256i *)(x_buf + b * 16));
            __m256i Y0 = _mm256_load_si256((const __m256i *)(y_buf + b * 16));
            __m256i X1 = (nv > 1) ? _mm256_load_si256((const __m256i *)(x_buf + (b + 1) * 16)) : _mm256_setzero_si256();
            __m256i Y1 = (nv > 1) ? _mm256_load_si256((const __m256i *)(y_buf + (b + 1) * 16)) : _mm256_setzero_si256();
            __m256i X2 = (nv > 2) ? _mm256_load_si256((const __m256i *)(x_buf + (b + 2) * 16)) : _mm256_setzero_si256();
            __m256i Y2 = (nv > 2) ? _mm256_load_si256((const __m256i *)(y_buf + (b + 2) * 16)) : _mm256_setzero_si256();
            __m256i X3 = (nv > 3) ? _mm256_load_si256((const __m256i *)(x_buf + (b + 3) * 16)) : _mm256_setzero_si256();
            __m256i Y3 = (nv > 3) ? _mm256_load_si256((const __m256i *)(y_buf + (b + 3) * 16)) : _mm256_setzero_si256();
            __m256i X4 = (nv > 4) ? _mm256_load_si256((const __m256i *)(x_buf + (b + 4) * 16)) : _mm256_setzero_si256();
            __m256i Y4 = (nv > 4) ? _mm256_load_si256((const __m256i *)(y_buf + (b + 4) * 16)) : _mm256_setzero_si256();
            __m256i X5 = (nv > 5) ? _mm256_load_si256((const __m256i *)(x_buf + (b + 5) * 16)) : _mm256_setzero_si256();
            __m256i Y5 = (nv > 5) ? _mm256_load_si256((const __m256i *)(y_buf + (b + 5) * 16)) : _mm256_setzero_si256();
            if (!K->has_linear && sh == 12) {
                #define AVX2_SH12(D, Y, VK) do { \
                    __m256i q_  = _mm256_mulhrs_epi16((Y), (Y)); \
                    __m256i l_  = _mm256_mullo_epi16((Y), (Y)); \
                    __m256i r_  = _mm256_sub_epi16(_mm256_add_epi16((D), l_), _mm256_mullo_epi16(q_, vb)); \
                    __m256i h_  = _mm256_srai_epi16(r_, 12); \
                    __m256i k_  = _mm256_add_epi16(r_, (VK)); \
                    (D) = _mm256_sub_epi16(k_, _mm256_mullo_epi16(h_, vp)); \
                } while (0)
                for (int r = 0; r < total_pairs * 2; r += 2) {
                    __m256i vk0 = _mm256_set1_epi16(sk[r]);
                    AVX2_SH12(X0, Y0, vk0); AVX2_SH12(X1, Y1, vk0); AVX2_SH12(X2, Y2, vk0);
                    AVX2_SH12(X3, Y3, vk0); AVX2_SH12(X4, Y4, vk0); AVX2_SH12(X5, Y5, vk0);
                    __m256i vk1 = _mm256_set1_epi16(sk[r + 1]);
                    AVX2_SH12(Y0, X0, vk1); AVX2_SH12(Y1, X1, vk1); AVX2_SH12(Y2, X2, vk1);
                    AVX2_SH12(Y3, X3, vk1); AVX2_SH12(Y4, X4, vk1); AVX2_SH12(Y5, X5, vk1);
                }
                #undef AVX2_SH12
            } else if (K->has_linear && sh == 12) {
                #define AVX2_SH12M(D, Y, VK, VA, VO) do { \
                    __m256i m_  = _mm256_or_si256(_mm256_and_si256((Y), (VA)), (VO)); \
                    __m256i q_  = _mm256_mulhrs_epi16((Y), m_); \
                    __m256i l_  = _mm256_mullo_epi16((Y), m_); \
                    __m256i r_  = _mm256_sub_epi16(_mm256_add_epi16((D), l_), _mm256_mullo_epi16(q_, vb)); \
                    __m256i h_  = _mm256_srai_epi16(r_, 12); \
                    __m256i k_  = _mm256_add_epi16(r_, (VK)); \
                    (D) = _mm256_sub_epi16(k_, _mm256_mullo_epi16(h_, vp)); \
                } while (0)
                for (int r = 0; r < total_pairs * 2; r += 2) {
                    __m256i vk0 = _mm256_set1_epi16(sk[r]);
                    __m256i va0 = _mm256_set1_epi16(qq[r] ? (int16_t)-1 : (int16_t)0);
                    __m256i vo0 = _mm256_set1_epi16(qq[r] ? (int16_t)0  : lc[r]);
                    AVX2_SH12M(X0, Y0, vk0, va0, vo0); AVX2_SH12M(X1, Y1, vk0, va0, vo0); AVX2_SH12M(X2, Y2, vk0, va0, vo0);
                    AVX2_SH12M(X3, Y3, vk0, va0, vo0); AVX2_SH12M(X4, Y4, vk0, va0, vo0); AVX2_SH12M(X5, Y5, vk0, va0, vo0);
                    __m256i vk1 = _mm256_set1_epi16(sk[r + 1]);
                    __m256i va1 = _mm256_set1_epi16(qq[r + 1] ? (int16_t)-1 : (int16_t)0);
                    __m256i vo1 = _mm256_set1_epi16(qq[r + 1] ? (int16_t)0  : lc[r + 1]);
                    AVX2_SH12M(Y0, X0, vk1, va1, vo1); AVX2_SH12M(Y1, X1, vk1, va1, vo1); AVX2_SH12M(Y2, X2, vk1, va1, vo1);
                    AVX2_SH12M(Y3, X3, vk1, va1, vo1); AVX2_SH12M(Y4, X4, vk1, va1, vo1); AVX2_SH12M(Y5, X5, vk1, va1, vo1);
                }
                #undef AVX2_SH12M
            } else if (K->has_linear) {
                __m128i vsh = _mm_cvtsi32_si128(sh);
                #define AVX2_SHM(D, Y, VK, VA, VO) do { \
                    __m256i m_  = _mm256_or_si256(_mm256_and_si256((Y), (VA)), (VO)); \
                    __m256i q_  = _mm256_mulhrs_epi16((Y), m_); \
                    __m256i l_  = _mm256_mullo_epi16((Y), m_); \
                    __m256i r_  = _mm256_sub_epi16(_mm256_add_epi16((D), l_), _mm256_mullo_epi16(q_, vb)); \
                    __m256i h_  = _mm256_sra_epi16(r_, vsh); \
                    __m256i k_  = _mm256_add_epi16(r_, (VK)); \
                    (D) = _mm256_sub_epi16(k_, _mm256_mullo_epi16(h_, vp)); \
                } while (0)
                for (int r = 0; r < total_pairs * 2; r += 2) {
                    __m256i vk0 = _mm256_set1_epi16(sk[r]);
                    __m256i va0 = _mm256_set1_epi16(qq[r] ? (int16_t)-1 : (int16_t)0);
                    __m256i vo0 = _mm256_set1_epi16(qq[r] ? (int16_t)0  : lc[r]);
                    AVX2_SHM(X0, Y0, vk0, va0, vo0); AVX2_SHM(X1, Y1, vk0, va0, vo0); AVX2_SHM(X2, Y2, vk0, va0, vo0);
                    AVX2_SHM(X3, Y3, vk0, va0, vo0); AVX2_SHM(X4, Y4, vk0, va0, vo0); AVX2_SHM(X5, Y5, vk0, va0, vo0);
                    __m256i vk1 = _mm256_set1_epi16(sk[r + 1]);
                    __m256i va1 = _mm256_set1_epi16(qq[r + 1] ? (int16_t)-1 : (int16_t)0);
                    __m256i vo1 = _mm256_set1_epi16(qq[r + 1] ? (int16_t)0  : lc[r + 1]);
                    AVX2_SHM(Y0, X0, vk1, va1, vo1); AVX2_SHM(Y1, X1, vk1, va1, vo1); AVX2_SHM(Y2, X2, vk1, va1, vo1);
                    AVX2_SHM(Y3, X3, vk1, va1, vo1); AVX2_SHM(Y4, X4, vk1, va1, vo1); AVX2_SHM(Y5, X5, vk1, va1, vo1);
                }
                #undef AVX2_SHM
            } else {
                __m128i vsh = _mm_cvtsi32_si128(sh);
                #define AVX2_SHV(D, Y, VK) do { \
                    __m256i q_  = _mm256_mulhrs_epi16((Y), (Y)); \
                    __m256i l_  = _mm256_mullo_epi16((Y), (Y)); \
                    __m256i r_  = _mm256_sub_epi16(_mm256_add_epi16((D), l_), _mm256_mullo_epi16(q_, vb)); \
                    __m256i h_  = _mm256_sra_epi16(r_, vsh); \
                    __m256i k_  = _mm256_add_epi16(r_, (VK)); \
                    (D) = _mm256_sub_epi16(k_, _mm256_mullo_epi16(h_, vp)); \
                } while (0)
                for (int r = 0; r < total_pairs * 2; r += 2) {
                    __m256i vk0 = _mm256_set1_epi16(sk[r]);
                    AVX2_SHV(X0, Y0, vk0); AVX2_SHV(X1, Y1, vk0); AVX2_SHV(X2, Y2, vk0);
                    AVX2_SHV(X3, Y3, vk0); AVX2_SHV(X4, Y4, vk0); AVX2_SHV(X5, Y5, vk0);
                    __m256i vk1 = _mm256_set1_epi16(sk[r + 1]);
                    AVX2_SHV(Y0, X0, vk1); AVX2_SHV(Y1, X1, vk1); AVX2_SHV(Y2, X2, vk1);
                    AVX2_SHV(Y3, X3, vk1); AVX2_SHV(Y4, X4, vk1); AVX2_SHV(Y5, X5, vk1);
                }
                #undef AVX2_SHV
            }
            _mm256_store_si256((__m256i *)(x_buf + b * 16), X0);
            _mm256_store_si256((__m256i *)(y_buf + b * 16), Y0);
            if (nv > 1) { _mm256_store_si256((__m256i *)(x_buf + (b + 1) * 16), X1); _mm256_store_si256((__m256i *)(y_buf + (b + 1) * 16), Y1); }
            if (nv > 2) { _mm256_store_si256((__m256i *)(x_buf + (b + 2) * 16), X2); _mm256_store_si256((__m256i *)(y_buf + (b + 2) * 16), Y2); }
            if (nv > 3) { _mm256_store_si256((__m256i *)(x_buf + (b + 3) * 16), X3); _mm256_store_si256((__m256i *)(y_buf + (b + 3) * 16), Y3); }
            if (nv > 4) { _mm256_store_si256((__m256i *)(x_buf + (b + 4) * 16), X4); _mm256_store_si256((__m256i *)(y_buf + (b + 4) * 16), Y4); }
            if (nv > 5) { _mm256_store_si256((__m256i *)(x_buf + (b + 5) * 16), X5); _mm256_store_si256((__m256i *)(y_buf + (b + 5) * 16), Y5); }
        }
        bool odd_tail = (nr & 1) != 0;
        for (int i = 0; i < count; i++) {
            int32_t xf = km_canon_p((int32_t)x_buf[i], p);
            int32_t yf = km_canon_p((int32_t)y_buf[i], p);
            if (odd_tail) km_apply_odd_tail(K, &xf, &yf);
            double stk[128], rgb[4] = { 0 };
            stk[0] = (double)xf; stk[1] = (double)yf;
            eval_from_pc(fn, kpc + 1, stk, 2, rgb);
            uint8_t *dst = out_rgba + ((size_t)px_y[i] * (size_t)w + (size_t)px_x[i]) * 4u;
            write_rgb_px(dst, fn->n_out, rgb);
        }
        return;
    }
    if (K->mont_ok) {
        /* Tier 1B: Universal AVX2 16-bit Montgomery (R=65536) for ANY odd p < 16384!
         * When mont_lazy2 && has_linear: Rounds-Outer L1-resident Shoup 3-mul linear + Lazy-2 Mont16 quad
         * (avg 4.0 muls/round, ZERO YMM spills, ZERO and/or, ZERO branch mispredicts!).
         * When mont_lazy2 && !has_linear: 5-chain register-resident Lazy-2 Mont16 (avg 4.5 muls, 0 spills!). */
        int n_vecs = (count + 15) / 16;
        int16_t x_buf[3072] __attribute__((aligned(32)));
        int16_t y_buf[3072] __attribute__((aligned(32)));
        int32_t R_mod = K->mont_R;
        int32_t R_inv = K->mont_R_inv;
        for (int i = 0; i < count; i++) {
            int32_t xv = (int32_t)(((int64_t)xs[i] * R_mod) % p);
            int32_t yv = (int32_t)(((int64_t)ys[i] * R_mod) % p);
            x_buf[i] = (int16_t)((xv > half_p) ? (xv - p) : xv);
            y_buf[i] = (int16_t)((yv > half_p) ? (yv - p) : yv);
        }
        for (int i = count; i < n_vecs * 16; i++) { x_buf[i] = 0; y_buf[i] = 0; }
        __m256i vpinv = _mm256_set1_epi16(K->mont_p_inv);
        __m256i vm    = _mm256_set1_epi16(K->mont_m);
        __m256i vp    = _mm256_set1_epi16((int16_t)p);
        int total_pairs = nr / 2;
        int r_done = total_pairs * 2;
        const int16_t *kh  = K->mont_k_hat;
        const int16_t *ch  = K->mont_c_hat;
        const int16_t *lc  = K->lin_c_centered;
        const int16_t *cmc = K->mont_c_mc;
        const int32_t *qq  = K->quad_q;
        if (K->mont_lazy2 && K->has_linear && K->mont_use_shift) {
            int pairs_done = total_pairs & ~1;
            r_done = pairs_done * 2;
            bool sh12 = (K->mont_shift_s == 12);
            __m128i vsh = _mm_cvtsi32_si128(K->mont_shift_s);
            for (int pair = 0; pair < pairs_done; pair++) {
                bool red = (pair & 1) != 0;
                for (int half = 0; half < 2; half++) {
                    int r = pair * 2 + half;
                    int16_t *dst = (half == 0) ? x_buf : y_buf;
                    const int16_t *src = (half == 0) ? y_buf : x_buf;
                    __m256i vk = _mm256_set1_epi16(kh[r]);
                    if (qq[r]) {
                        if (!red) {
                            #define AVX2_Q_N(idx) do { \
                                __m256i y_  = _mm256_load_si256((const __m256i *)(src + (idx) * 16)); \
                                __m256i x_  = _mm256_load_si256((const __m256i *)(dst + (idx) * 16)); \
                                __m256i lo_ = _mm256_mullo_epi16(y_, y_); \
                                __m256i hi_ = _mm256_mulhi_epi16(y_, y_); \
                                __m256i u_  = _mm256_mullo_epi16(lo_, vpinv); \
                                __m256i uh_ = _mm256_mulhi_epi16(u_, vp); \
                                x_ = _mm256_add_epi16(_mm256_add_epi16(x_, vk), _mm256_sub_epi16(hi_, uh_)); \
                                _mm256_store_si256((__m256i *)(dst + (idx) * 16), x_); \
                            } while (0)
                            int b = 0;
                            for (; b + 3 < n_vecs; b += 4) {
                                AVX2_Q_N(b); AVX2_Q_N(b + 1); AVX2_Q_N(b + 2); AVX2_Q_N(b + 3);
                            }
                            for (; b < n_vecs; b++) { AVX2_Q_N(b); }
                            #undef AVX2_Q_N
                        } else if (sh12) {
                            #define AVX2_Q_R12(idx) do { \
                                __m256i y_  = _mm256_load_si256((const __m256i *)(src + (idx) * 16)); \
                                __m256i x_  = _mm256_load_si256((const __m256i *)(dst + (idx) * 16)); \
                                __m256i lo_ = _mm256_mullo_epi16(y_, y_); \
                                __m256i hi_ = _mm256_mulhi_epi16(y_, y_); \
                                __m256i u_  = _mm256_mullo_epi16(lo_, vpinv); \
                                __m256i uh_ = _mm256_mulhi_epi16(u_, vp); \
                                __m256i r_  = _mm256_add_epi16(_mm256_add_epi16(x_, vk), _mm256_sub_epi16(hi_, uh_)); \
                                __m256i h_  = _mm256_srai_epi16(r_, 12); \
                                x_ = _mm256_sub_epi16(r_, _mm256_mullo_epi16(h_, vp)); \
                                _mm256_store_si256((__m256i *)(dst + (idx) * 16), x_); \
                            } while (0)
                            int b = 0;
                            for (; b + 3 < n_vecs; b += 4) {
                                AVX2_Q_R12(b); AVX2_Q_R12(b + 1); AVX2_Q_R12(b + 2); AVX2_Q_R12(b + 3);
                            }
                            for (; b < n_vecs; b++) { AVX2_Q_R12(b); }
                            #undef AVX2_Q_R12
                        } else {
                            #define AVX2_Q_RV(idx) do { \
                                __m256i y_  = _mm256_load_si256((const __m256i *)(src + (idx) * 16)); \
                                __m256i x_  = _mm256_load_si256((const __m256i *)(dst + (idx) * 16)); \
                                __m256i lo_ = _mm256_mullo_epi16(y_, y_); \
                                __m256i hi_ = _mm256_mulhi_epi16(y_, y_); \
                                __m256i u_  = _mm256_mullo_epi16(lo_, vpinv); \
                                __m256i uh_ = _mm256_mulhi_epi16(u_, vp); \
                                __m256i r_  = _mm256_add_epi16(_mm256_add_epi16(x_, vk), _mm256_sub_epi16(hi_, uh_)); \
                                __m256i h_  = _mm256_sra_epi16(r_, vsh); \
                                x_ = _mm256_sub_epi16(r_, _mm256_mullo_epi16(h_, vp)); \
                                _mm256_store_si256((__m256i *)(dst + (idx) * 16), x_); \
                            } while (0)
                            int b = 0;
                            for (; b + 3 < n_vecs; b += 4) {
                                AVX2_Q_RV(b); AVX2_Q_RV(b + 1); AVX2_Q_RV(b + 2); AVX2_Q_RV(b + 3);
                            }
                            for (; b < n_vecs; b++) { AVX2_Q_RV(b); }
                            #undef AVX2_Q_RV
                        }
                    } else {
                        __m256i vc  = _mm256_set1_epi16(lc[r]);
                        __m256i vmc = _mm256_set1_epi16(cmc[r]);
                        if (!red) {
                            #define AVX2_L_N(idx) do { \
                                __m256i y_ = _mm256_load_si256((const __m256i *)(src + (idx) * 16)); \
                                __m256i x_ = _mm256_load_si256((const __m256i *)(dst + (idx) * 16)); \
                                __m256i q_ = _mm256_mulhrs_epi16(y_, vmc); \
                                __m256i t_ = _mm256_sub_epi16(_mm256_mullo_epi16(y_, vc), _mm256_mullo_epi16(q_, vp)); \
                                x_ = _mm256_add_epi16(_mm256_add_epi16(x_, vk), t_); \
                                _mm256_store_si256((__m256i *)(dst + (idx) * 16), x_); \
                            } while (0)
                            int b = 0;
                            for (; b + 3 < n_vecs; b += 4) {
                                AVX2_L_N(b); AVX2_L_N(b + 1); AVX2_L_N(b + 2); AVX2_L_N(b + 3);
                            }
                            for (; b < n_vecs; b++) { AVX2_L_N(b); }
                            #undef AVX2_L_N
                        } else if (sh12) {
                            #define AVX2_L_R12(idx) do { \
                                __m256i y_ = _mm256_load_si256((const __m256i *)(src + (idx) * 16)); \
                                __m256i x_ = _mm256_load_si256((const __m256i *)(dst + (idx) * 16)); \
                                __m256i q_ = _mm256_mulhrs_epi16(y_, vmc); \
                                __m256i t_ = _mm256_sub_epi16(_mm256_mullo_epi16(y_, vc), _mm256_mullo_epi16(q_, vp)); \
                                __m256i r_ = _mm256_add_epi16(_mm256_add_epi16(x_, vk), t_); \
                                __m256i h_ = _mm256_srai_epi16(r_, 12); \
                                x_ = _mm256_sub_epi16(r_, _mm256_mullo_epi16(h_, vp)); \
                                _mm256_store_si256((__m256i *)(dst + (idx) * 16), x_); \
                            } while (0)
                            int b = 0;
                            for (; b + 3 < n_vecs; b += 4) {
                                AVX2_L_R12(b); AVX2_L_R12(b + 1); AVX2_L_R12(b + 2); AVX2_L_R12(b + 3);
                            }
                            for (; b < n_vecs; b++) { AVX2_L_R12(b); }
                            #undef AVX2_L_R12
                        } else {
                            #define AVX2_L_RV(idx) do { \
                                __m256i y_ = _mm256_load_si256((const __m256i *)(src + (idx) * 16)); \
                                __m256i x_ = _mm256_load_si256((const __m256i *)(dst + (idx) * 16)); \
                                __m256i q_ = _mm256_mulhrs_epi16(y_, vmc); \
                                __m256i t_ = _mm256_sub_epi16(_mm256_mullo_epi16(y_, vc), _mm256_mullo_epi16(q_, vp)); \
                                __m256i r_ = _mm256_add_epi16(_mm256_add_epi16(x_, vk), t_); \
                                __m256i h_ = _mm256_sra_epi16(r_, vsh); \
                                x_ = _mm256_sub_epi16(r_, _mm256_mullo_epi16(h_, vp)); \
                                _mm256_store_si256((__m256i *)(dst + (idx) * 16), x_); \
                            } while (0)
                            int b = 0;
                            for (; b + 3 < n_vecs; b += 4) {
                                AVX2_L_RV(b); AVX2_L_RV(b + 1); AVX2_L_RV(b + 2); AVX2_L_RV(b + 3);
                            }
                            for (; b < n_vecs; b++) { AVX2_L_RV(b); }
                            #undef AVX2_L_RV
                        }
                    }
                }
            }
        } else if (K->mont_lazy2 && !K->has_linear && K->mont_use_shift && K->mont_shift_s == 12) {
            int pairs_done = total_pairs & ~1;
            r_done = pairs_done * 2;
            for (int b = 0; b < n_vecs; b += 5) {
                int nv = n_vecs - b;
                if (nv > 5) nv = 5;
                __m256i X0 = _mm256_load_si256((const __m256i *)(x_buf + b * 16));
                __m256i Y0 = _mm256_load_si256((const __m256i *)(y_buf + b * 16));
                __m256i X1 = (nv > 1) ? _mm256_load_si256((const __m256i *)(x_buf + (b + 1) * 16)) : _mm256_setzero_si256();
                __m256i Y1 = (nv > 1) ? _mm256_load_si256((const __m256i *)(y_buf + (b + 1) * 16)) : _mm256_setzero_si256();
                __m256i X2 = (nv > 2) ? _mm256_load_si256((const __m256i *)(x_buf + (b + 2) * 16)) : _mm256_setzero_si256();
                __m256i Y2 = (nv > 2) ? _mm256_load_si256((const __m256i *)(y_buf + (b + 2) * 16)) : _mm256_setzero_si256();
                __m256i X3 = (nv > 3) ? _mm256_load_si256((const __m256i *)(x_buf + (b + 3) * 16)) : _mm256_setzero_si256();
                __m256i Y3 = (nv > 3) ? _mm256_load_si256((const __m256i *)(y_buf + (b + 3) * 16)) : _mm256_setzero_si256();
                __m256i X4 = (nv > 4) ? _mm256_load_si256((const __m256i *)(x_buf + (b + 4) * 16)) : _mm256_setzero_si256();
                __m256i Y4 = (nv > 4) ? _mm256_load_si256((const __m256i *)(y_buf + (b + 4) * 16)) : _mm256_setzero_si256();
                #define AVX2_MQ_N(D, Y, VK) do { \
                    __m256i lo_ = _mm256_mullo_epi16((Y), (Y)); \
                    __m256i hi_ = _mm256_mulhi_epi16((Y), (Y)); \
                    __m256i u_  = _mm256_mullo_epi16(lo_, vpinv); \
                    __m256i uh_ = _mm256_mulhi_epi16(u_, vp); \
                    (D) = _mm256_add_epi16(_mm256_add_epi16((D), (VK)), _mm256_sub_epi16(hi_, uh_)); \
                } while (0)
                #define AVX2_MQ_R12(D, Y, VK) do { \
                    __m256i lo_ = _mm256_mullo_epi16((Y), (Y)); \
                    __m256i hi_ = _mm256_mulhi_epi16((Y), (Y)); \
                    __m256i u_  = _mm256_mullo_epi16(lo_, vpinv); \
                    __m256i uh_ = _mm256_mulhi_epi16(u_, vp); \
                    __m256i r_  = _mm256_add_epi16(_mm256_add_epi16((D), (VK)), _mm256_sub_epi16(hi_, uh_)); \
                    __m256i h_  = _mm256_srai_epi16(r_, 12); \
                    (D) = _mm256_sub_epi16(r_, _mm256_mullo_epi16(h_, vp)); \
                } while (0)
                for (int r = 0; r < r_done; r += 4) {
                    __m256i vk0 = _mm256_set1_epi16(kh[r]);
                    AVX2_MQ_N(X0, Y0, vk0); AVX2_MQ_N(X1, Y1, vk0); AVX2_MQ_N(X2, Y2, vk0);
                    AVX2_MQ_N(X3, Y3, vk0); AVX2_MQ_N(X4, Y4, vk0);
                    __m256i vk1 = _mm256_set1_epi16(kh[r + 1]);
                    AVX2_MQ_N(Y0, X0, vk1); AVX2_MQ_N(Y1, X1, vk1); AVX2_MQ_N(Y2, X2, vk1);
                    AVX2_MQ_N(Y3, X3, vk1); AVX2_MQ_N(Y4, X4, vk1);
                    __m256i vk2 = _mm256_set1_epi16(kh[r + 2]);
                    AVX2_MQ_R12(X0, Y0, vk2); AVX2_MQ_R12(X1, Y1, vk2); AVX2_MQ_R12(X2, Y2, vk2);
                    AVX2_MQ_R12(X3, Y3, vk2); AVX2_MQ_R12(X4, Y4, vk2);
                    __m256i vk3 = _mm256_set1_epi16(kh[r + 3]);
                    AVX2_MQ_R12(Y0, X0, vk3); AVX2_MQ_R12(Y1, X1, vk3); AVX2_MQ_R12(Y2, X2, vk3);
                    AVX2_MQ_R12(Y3, X3, vk3); AVX2_MQ_R12(Y4, X4, vk3);
                }
                #undef AVX2_MQ_N
                #undef AVX2_MQ_R12
                _mm256_store_si256((__m256i *)(x_buf + b * 16), X0);
                _mm256_store_si256((__m256i *)(y_buf + b * 16), Y0);
                if (nv > 1) { _mm256_store_si256((__m256i *)(x_buf + (b + 1) * 16), X1); _mm256_store_si256((__m256i *)(y_buf + (b + 1) * 16), Y1); }
                if (nv > 2) { _mm256_store_si256((__m256i *)(x_buf + (b + 2) * 16), X2); _mm256_store_si256((__m256i *)(y_buf + (b + 2) * 16), Y2); }
                if (nv > 3) { _mm256_store_si256((__m256i *)(x_buf + (b + 3) * 16), X3); _mm256_store_si256((__m256i *)(y_buf + (b + 3) * 16), Y3); }
                if (nv > 4) { _mm256_store_si256((__m256i *)(x_buf + (b + 4) * 16), X4); _mm256_store_si256((__m256i *)(y_buf + (b + 4) * 16), Y4); }
            }
        } else {
            for (int b = 0; b < n_vecs; b += 4) {
                int nv = n_vecs - b;
                if (nv > 4) nv = 4;
                __m256i X0 = _mm256_load_si256((const __m256i *)(x_buf + b * 16));
                __m256i Y0 = _mm256_load_si256((const __m256i *)(y_buf + b * 16));
                __m256i X1 = (nv > 1) ? _mm256_load_si256((const __m256i *)(x_buf + (b + 1) * 16)) : _mm256_setzero_si256();
                __m256i Y1 = (nv > 1) ? _mm256_load_si256((const __m256i *)(y_buf + (b + 1) * 16)) : _mm256_setzero_si256();
                __m256i X2 = (nv > 2) ? _mm256_load_si256((const __m256i *)(x_buf + (b + 2) * 16)) : _mm256_setzero_si256();
                __m256i Y2 = (nv > 2) ? _mm256_load_si256((const __m256i *)(y_buf + (b + 2) * 16)) : _mm256_setzero_si256();
                __m256i X3 = (nv > 3) ? _mm256_load_si256((const __m256i *)(x_buf + (b + 3) * 16)) : _mm256_setzero_si256();
                __m256i Y3 = (nv > 3) ? _mm256_load_si256((const __m256i *)(y_buf + (b + 3) * 16)) : _mm256_setzero_si256();
                #define AVX2_MONT(D, Y, VK, VA, VO) do { \
                    __m256i dk_ = _mm256_add_epi16((D), (VK)); \
                    __m256i m_  = _mm256_or_si256(_mm256_and_si256((Y), (VA)), (VO)); \
                    __m256i lo_ = _mm256_mullo_epi16(m_, (Y)); \
                    __m256i hi_ = _mm256_mulhi_epi16(m_, (Y)); \
                    __m256i u_  = _mm256_mullo_epi16(lo_, vpinv); \
                    __m256i uh_ = _mm256_mulhi_epi16(u_, vp); \
                    __m256i r_  = _mm256_add_epi16(dk_, _mm256_sub_epi16(hi_, uh_)); \
                    __m256i q2_ = _mm256_mulhrs_epi16(r_, vm); \
                    (D) = _mm256_sub_epi16(r_, _mm256_mullo_epi16(q2_, vp)); \
                } while (0)
                for (int r = 0; r < total_pairs * 2; r += 2) {
                    __m256i vk0 = _mm256_set1_epi16(kh[r]);
                    __m256i va0 = _mm256_set1_epi16(qq[r] ? (int16_t)-1 : (int16_t)0);
                    __m256i vo0 = _mm256_set1_epi16(qq[r] ? (int16_t)0  : ch[r]);
                    AVX2_MONT(X0, Y0, vk0, va0, vo0); AVX2_MONT(X1, Y1, vk0, va0, vo0);
                    AVX2_MONT(X2, Y2, vk0, va0, vo0); AVX2_MONT(X3, Y3, vk0, va0, vo0);
                    __m256i vk1 = _mm256_set1_epi16(kh[r + 1]);
                    __m256i va1 = _mm256_set1_epi16(qq[r + 1] ? (int16_t)-1 : (int16_t)0);
                    __m256i vo1 = _mm256_set1_epi16(qq[r + 1] ? (int16_t)0  : ch[r + 1]);
                    AVX2_MONT(Y0, X0, vk1, va1, vo1); AVX2_MONT(Y1, X1, vk1, va1, vo1);
                    AVX2_MONT(Y2, X2, vk1, va1, vo1); AVX2_MONT(Y3, X3, vk1, va1, vo1);
                }
                #undef AVX2_MONT
                _mm256_store_si256((__m256i *)(x_buf + b * 16), X0);
                _mm256_store_si256((__m256i *)(y_buf + b * 16), Y0);
                if (nv > 1) { _mm256_store_si256((__m256i *)(x_buf + (b + 1) * 16), X1); _mm256_store_si256((__m256i *)(y_buf + (b + 1) * 16), Y1); }
                if (nv > 2) { _mm256_store_si256((__m256i *)(x_buf + (b + 2) * 16), X2); _mm256_store_si256((__m256i *)(y_buf + (b + 2) * 16), Y2); }
                if (nv > 3) { _mm256_store_si256((__m256i *)(x_buf + (b + 3) * 16), X3); _mm256_store_si256((__m256i *)(y_buf + (b + 3) * 16), Y3); }
            }
        }
        for (int i = 0; i < count; i++) {
            int32_t xf = (int32_t)(((int64_t)km_canon_p((int32_t)x_buf[i], p) * R_inv) % p);
            int32_t yf = (int32_t)(((int64_t)km_canon_p((int32_t)y_buf[i], p) * R_inv) % p);
            for (int r = r_done; r < nr; r++) km_apply_round(K, r, &xf, &yf);
            double stk[128], rgb[4] = { 0 };
            stk[0] = (double)xf; stk[1] = (double)yf;
            eval_from_pc(fn, kpc + 1, stk, 2, rgb);
            uint8_t *dst = out_rgba + ((size_t)px_y[i] * (size_t)w + (size_t)px_x[i]) * 4u;
            write_rgb_px(dst, fn->n_out, rgb);
        }
        return;
    }
    if (K->neon5_ok) {
        int n_vecs = (count + 15) / 16;
        int16_t x_buf[3072] __attribute__((aligned(32)));
        int16_t y_buf[3072] __attribute__((aligned(32)));
        for (int i = 0; i < count; i++) {
            x_buf[i] = (int16_t)((xs[i] > half_p) ? (xs[i] - p) : xs[i]);
            y_buf[i] = (int16_t)((ys[i] > half_p) ? (ys[i] - p) : ys[i]);
        }
        for (int i = count; i < n_vecs * 16; i++) { x_buf[i] = 0; y_buf[i] = 0; }
        __m256i vb = _mm256_set1_epi16(K->b_mod);
        __m256i vnegm = _mm256_set1_epi16((int16_t)(-(int32_t)K->m));
        __m256i vp = _mm256_set1_epi16((int16_t)p);
        int total_pairs = nr / 2;
        const int16_t *ck = K->c_keys;
        const int32_t *qq = K->quad_q;
        const int16_t *lc = K->lin_c_centered;
        for (int b = 0; b < n_vecs; b += 4) {
            int nv = n_vecs - b;
            if (nv > 4) nv = 4;
            __m256i X0 = _mm256_load_si256((const __m256i *)(x_buf + b * 16));
            __m256i Y0 = _mm256_load_si256((const __m256i *)(y_buf + b * 16));
            __m256i X1 = (nv > 1) ? _mm256_load_si256((const __m256i *)(x_buf + (b + 1) * 16)) : _mm256_setzero_si256();
            __m256i Y1 = (nv > 1) ? _mm256_load_si256((const __m256i *)(y_buf + (b + 1) * 16)) : _mm256_setzero_si256();
            __m256i X2 = (nv > 2) ? _mm256_load_si256((const __m256i *)(x_buf + (b + 2) * 16)) : _mm256_setzero_si256();
            __m256i Y2 = (nv > 2) ? _mm256_load_si256((const __m256i *)(y_buf + (b + 2) * 16)) : _mm256_setzero_si256();
            __m256i X3 = (nv > 3) ? _mm256_load_si256((const __m256i *)(x_buf + (b + 3) * 16)) : _mm256_setzero_si256();
            __m256i Y3 = (nv > 3) ? _mm256_load_si256((const __m256i *)(y_buf + (b + 3) * 16)) : _mm256_setzero_si256();
            #define AVX2_STEP_M(D, Y, VC, VA, VO) do { \
                __m256i m_ = _mm256_or_si256(_mm256_and_si256((Y), (VA)), (VO)); \
                __m256i q_ = _mm256_mulhrs_epi16((Y), m_); \
                __m256i r_ = _mm256_sub_epi16(_mm256_add_epi16((D), _mm256_mullo_epi16((Y), m_)), _mm256_mullo_epi16(q_, vb)); \
                __m256i t_ = _mm256_add_epi16((VC), _mm256_mulhrs_epi16(r_, vnegm)); \
                (D) = _mm256_add_epi16(r_, _mm256_mullo_epi16(t_, vp)); \
            } while (0)
            for (int r = 0; r < total_pairs * 2; r += 2) {
                __m256i vc0 = _mm256_set1_epi16(ck[r]);
                __m256i va0 = _mm256_set1_epi16((!K->has_linear || qq[r]) ? (int16_t)-1 : (int16_t)0);
                __m256i vo0 = _mm256_set1_epi16((!K->has_linear || qq[r]) ? (int16_t)0  : lc[r]);
                AVX2_STEP_M(X0, Y0, vc0, va0, vo0); AVX2_STEP_M(X1, Y1, vc0, va0, vo0);
                AVX2_STEP_M(X2, Y2, vc0, va0, vo0); AVX2_STEP_M(X3, Y3, vc0, va0, vo0);
                __m256i vc1 = _mm256_set1_epi16(ck[r + 1]);
                __m256i va1 = _mm256_set1_epi16((!K->has_linear || qq[r + 1]) ? (int16_t)-1 : (int16_t)0);
                __m256i vo1 = _mm256_set1_epi16((!K->has_linear || qq[r + 1]) ? (int16_t)0  : lc[r + 1]);
                AVX2_STEP_M(Y0, X0, vc1, va1, vo1); AVX2_STEP_M(Y1, X1, vc1, va1, vo1);
                AVX2_STEP_M(Y2, X2, vc1, va1, vo1); AVX2_STEP_M(Y3, X3, vc1, va1, vo1);
            }
            #undef AVX2_STEP_M
            _mm256_store_si256((__m256i *)(x_buf + b * 16), X0);
            _mm256_store_si256((__m256i *)(y_buf + b * 16), Y0);
            if (nv > 1) { _mm256_store_si256((__m256i *)(x_buf + (b + 1) * 16), X1); _mm256_store_si256((__m256i *)(y_buf + (b + 1) * 16), Y1); }
            if (nv > 2) { _mm256_store_si256((__m256i *)(x_buf + (b + 2) * 16), X2); _mm256_store_si256((__m256i *)(y_buf + (b + 2) * 16), Y2); }
            if (nv > 3) { _mm256_store_si256((__m256i *)(x_buf + (b + 3) * 16), X3); _mm256_store_si256((__m256i *)(y_buf + (b + 3) * 16), Y3); }
        }
        bool odd_tail = (nr & 1) != 0;
        for (int i = 0; i < count; i++) {
            int32_t xf = km_canon_p((int32_t)x_buf[i], p);
            int32_t yf = km_canon_p((int32_t)y_buf[i], p);
            if (odd_tail) km_apply_odd_tail(K, &xf, &yf);
            double stk[128], rgb[4] = { 0 };
            stk[0] = (double)xf; stk[1] = (double)yf;
            eval_from_pc(fn, kpc + 1, stk, 2, rgb);
            uint8_t *dst = out_rgba + ((size_t)px_y[i] * (size_t)w + (size_t)px_x[i]) * 4u;
            write_rgb_px(dst, fn->n_out, rgb);
        }
        return;
    }
#endif

    /* Tier 2 / Tier 3 portable exact fallback (handles even p, p >= 32768, and non-AVX2 CPUs) */
    (void)half_p;
    for (int i = 0; i < count; i++) {
        double stk[128], rgb[4] = { 0 };
        stk[0] = (double)xs[i]; stk[1] = (double)ys[i];
        exec_keyed_loop_scalar(K, stk);
        eval_from_pc(fn, kpc + 1, stk, 2, rgb);
        uint8_t *dst = out_rgba + ((size_t)px_y[i] * (size_t)w + (size_t)px_x[i]) * 4u;
        write_rgb_px(dst, fn->n_out, rgb);
    }
}

static void ps_grid_row_task(int tile_idx, int wid, void *v);

/* ============================================================================
 * Certified Outward Interval-Arithmetic Tile Coarsening (Astra Pass 1 §4 C2)
 * Evaluates 16x16 -> 8x8 -> 4x4 tiles in outward-rounded IEEE-754 interval
 * arithmetic over the SSA DAG. Certifies uniform escape counts AND invariant
 * interior boxes (period 1..4, trap-free) before falling back to per-pixel JIT.
 * ============================================================================ */
typedef struct ps_iv { double lo, hi; } ps_iv;

static inline double ps_iv_dn(double x) {
    if (!isfinite(x)) return -INFINITY;
    return x - (fabs(x) * 4.440892098500626e-16 + 2.2250738585072014e-308);
}
static inline double ps_iv_up(double x) {
    if (!isfinite(x)) return INFINITY;
    return x + (fabs(x) * 4.440892098500626e-16 + 2.2250738585072014e-308);
}
static inline ps_iv ps_iv_add(ps_iv a, ps_iv b) {
    ps_iv r = { ps_iv_dn(a.lo + b.lo), ps_iv_up(a.hi + b.hi) };
    return r;
}
static inline ps_iv ps_iv_sub(ps_iv a, ps_iv b) {
    ps_iv r = { ps_iv_dn(a.lo - b.hi), ps_iv_up(a.hi - b.lo) };
    return r;
}
static inline ps_iv ps_iv_sq(ps_iv a) {
    double a2 = a.lo * a.lo, b2 = a.hi * a.hi;
    double hi = a2 > b2 ? a2 : b2;
    double lo = (a.lo <= 0.0 && a.hi >= 0.0) ? 0.0 : (a2 < b2 ? a2 : b2);
    ps_iv r = { ps_iv_dn(lo), ps_iv_up(hi) };
    if (r.lo < 0.0) r.lo = 0.0;
    return r;
}
static inline ps_iv ps_iv_mul(ps_iv a, ps_iv b) {
    double p0 = a.lo * b.lo, p1 = a.lo * b.hi, p2 = a.hi * b.lo, p3 = a.hi * b.hi;
    double lo = fmin(fmin(p0, p1), fmin(p2, p3));
    double hi = fmax(fmax(p0, p1), fmax(p2, p3));
    ps_iv r = { ps_iv_dn(lo), ps_iv_up(hi) };
    return r;
}
static inline ps_iv ps_iv_sin_deg(ps_iv a) {
    if (!isfinite(a.lo) || !isfinite(a.hi) || (a.hi - a.lo) >= 360.0) {
        ps_iv r = { -1.0, 1.0 };
        return r;
    }
    const double d2r = 0.017453292519943295769;
    double s0 = sin(a.lo * d2r), s1 = sin(a.hi * d2r);
    double lo = fmin(s0, s1) - 1e-12;
    double hi = fmax(s0, s1) + 1e-12;
    double k90 = ceil((a.lo - 90.0) / 360.0) * 360.0 + 90.0;
    if (k90 <= a.hi) hi = 1.0;
    double k270 = ceil((a.lo - 270.0) / 360.0) * 360.0 + 270.0;
    if (k270 <= a.hi) lo = -1.0;
    if (lo < -1.0) lo = -1.0;
    if (hi > 1.0) hi = 1.0;
    ps_iv r = { lo, hi };
    return r;
}
static inline ps_iv ps_iv_cos_deg(ps_iv a) {
    ps_iv sh = { ps_iv_dn(a.lo + 90.0), ps_iv_up(a.hi + 90.0) };
    return ps_iv_sin_deg(sh);
}

/* Evaluates one SSA rerolled loop step on intervals.
 * Returns false if unsupported op, division by 0-straddling interval, non-finite, or ambiguous cond.
 * On true, *out_cond is 0 (certified false -> no-op) or 1 (certified true -> out_slots updated). */
static bool eval_ssa_step_iv(const ps_rerolled_loop *L, const ps_iv *in_s,
                             ps_iv *out_s, int *out_cond) {
    if (L->n_nodes > 128 || L->cond_node < 0 || L->cond_node >= L->n_nodes) return false;
    ps_iv v[128];
    int cval = -1;
    for (int i = 0; i < L->n_nodes; i++) {
        const ssa_node *nd = &L->nodes[i];
        ps_iv a = (nd->a >= 0 && nd->a < i) ? v[nd->a] : (ps_iv){ 0.0, 0.0 };
        ps_iv b = (nd->b >= 0 && nd->b < i) ? v[nd->b] : (ps_iv){ 0.0, 0.0 };
        ps_iv r = { 0.0, 0.0 };
        switch (nd->op) {
        case SSA_INPUT: r = in_s[nd->a]; break;
        case SSA_CONST: r.lo = r.hi = nd->val; break;
        case SSA_ADD:   r = ps_iv_add(a, b); break;
        case SSA_SUB:   r = ps_iv_sub(a, b); break;
        case SSA_MUL:   r = (nd->a == nd->b) ? ps_iv_sq(a) : ps_iv_mul(a, b); break;
        case SSA_DIV:
            if (b.lo <= 0.0 && b.hi >= 0.0) return false;
            {
                ps_iv inv = { ps_iv_dn(1.0 / b.hi), ps_iv_up(1.0 / b.lo) };
                r = ps_iv_mul(a, inv);
            }
            break;
        case SSA_NEG:   r.lo = -a.hi; r.hi = -a.lo; break;
        case SSA_ABS:
            if (a.lo >= 0.0) r = a;
            else if (a.hi <= 0.0) { r.lo = -a.hi; r.hi = -a.lo; }
            else { r.lo = 0.0; r.hi = fmax(-a.lo, a.hi); }
            break;
        case SSA_SQRT:
            if (a.lo < 0.0) return false;
            r.lo = ps_iv_dn(sqrt(a.lo));
            if (r.lo < 0.0) r.lo = 0.0;
            r.hi = ps_iv_up(sqrt(a.hi));
            break;
        case SSA_SIN:   r = ps_iv_sin_deg(a); break;
        case SSA_COS:   r = ps_iv_cos_deg(a); break;
        case SSA_FLOOR: r.lo = floor(a.lo); r.hi = floor(a.hi); break;
        case SSA_CEIL:  r.lo = ceil(a.lo);  r.hi = ceil(a.hi);  break;
        case SSA_TRUNC: r.lo = trunc(a.lo); r.hi = trunc(a.hi); break;
        case SSA_ROUND: r.lo = floor(a.lo + 0.5); r.hi = floor(a.hi + 0.5); break;
        case SSA_LT:
            if (a.hi < b.lo) { r.lo = r.hi = 1.0; if (i == L->cond_node) cval = 1; }
            else if (a.lo >= b.hi) { r.lo = r.hi = 0.0; if (i == L->cond_node) cval = 0; }
            else { return false; }
            break;
        case SSA_LE:
            if (a.hi <= b.lo) { r.lo = r.hi = 1.0; if (i == L->cond_node) cval = 1; }
            else if (a.lo > b.hi) { r.lo = r.hi = 0.0; if (i == L->cond_node) cval = 0; }
            else { return false; }
            break;
        case SSA_GT:
            if (a.lo > b.hi) { r.lo = r.hi = 1.0; if (i == L->cond_node) cval = 1; }
            else if (a.hi <= b.lo) { r.lo = r.hi = 0.0; if (i == L->cond_node) cval = 0; }
            else { return false; }
            break;
        case SSA_GE:
            if (a.lo >= b.hi) { r.lo = r.hi = 1.0; if (i == L->cond_node) cval = 1; }
            else if (a.hi < b.lo) { r.lo = r.hi = 0.0; if (i == L->cond_node) cval = 0; }
            else { return false; }
            break;
        case SSA_EQ:
            if (a.lo == a.hi && b.lo == b.hi && a.lo == b.lo) { r.lo = r.hi = 1.0; if (i == L->cond_node) cval = 1; }
            else if (a.hi < b.lo || b.hi < a.lo) { r.lo = r.hi = 0.0; if (i == L->cond_node) cval = 0; }
            else { return false; }
            break;
        case SSA_NE:
            if (a.hi < b.lo || b.hi < a.lo) { r.lo = r.hi = 1.0; if (i == L->cond_node) cval = 1; }
            else if (a.lo == a.hi && b.lo == b.hi && a.lo == b.lo) { r.lo = r.hi = 0.0; if (i == L->cond_node) cval = 0; }
            else { return false; }
            break;
        case SSA_NOT:
            if (a.lo == 0.0 && a.hi == 0.0) { r.lo = r.hi = 1.0; if (i == L->cond_node) cval = 1; }
            else if (a.lo > 0.0 || a.hi < 0.0) { r.lo = r.hi = 0.0; if (i == L->cond_node) cval = 0; }
            else { return false; }
            break;
        default:
            return false;
        }
        if (!isfinite(r.lo) || !isfinite(r.hi)) return false;
        v[i] = r;
    }
    if (cval < 0) {
        ps_iv cv = v[L->cond_node];
        if (cv.lo > 0.0) cval = 1;
        else if (cv.lo == 0.0 && cv.hi == 0.0) cval = 0;
        else return false;
    }
    *out_cond = cval;
    if (cval == 0) {
        if (out_s != in_s) memcpy(out_s, in_s, (size_t)L->stack_depth * sizeof(ps_iv));
    } else {
        for (int s = 0; s < L->stack_depth; s++) out_s[s] = v[L->out_nodes[s]];
    }
    return true;
}

static bool try_certify_invariant_box(const ps_rerolled_loop *L, ps_iv *s_iv, int64_t rem) {
    if (!L->can_cycle_detect || L->n_state <= 0 || L->n_state > 4 || L->n_counters <= 0 || rem <= 4)
        return false;
    int depth = L->stack_depth;
    ps_iv B[16], cur[16], nxt[16], hull[16];
    memcpy(B, s_iv, (size_t)depth * sizeof(ps_iv));
    for (int i = 0; i < L->n_state; i++) {
        int st = L->state_slots[i];
        double mid = 0.5 * (B[st].lo + B[st].hi);
        double hw = 0.5 * (B[st].hi - B[st].lo) * 1.25 + 1e-7;
        B[st].lo = ps_iv_dn(mid - hw);
        B[st].hi = ps_iv_up(mid + hw);
    }
    /* Widen counter slots over their entire future range to guarantee cond/state independence */
    for (int i = 0; i < L->n_counters; i++) {
        int cs = L->counter_slots[i];
        double delta = (double)rem * L->counter_steps[i];
        if (delta >= 0.0) B[cs].hi = ps_iv_up(B[cs].hi + delta);
        else              B[cs].lo = ps_iv_dn(B[cs].lo + delta);
    }
    memcpy(cur, B, (size_t)depth * sizeof(ps_iv));
    memcpy(hull, B, (size_t)depth * sizeof(ps_iv));
    for (int per = 1; per <= 4; per++) {
        int cond = -1;
        if (!eval_ssa_step_iv(L, cur, nxt, &cond) || cond != 1) return false;
        bool inside = true;
        for (int i = 0; i < L->n_state; i++) {
            int st = L->state_slots[i];
            if (nxt[st].lo < B[st].lo || nxt[st].hi > B[st].hi) inside = false;
            if (nxt[st].lo < hull[st].lo) hull[st].lo = nxt[st].lo;
            if (nxt[st].hi > hull[st].hi) hull[st].hi = nxt[st].hi;
        }
        if (inside) {
            for (int i = 0; i < L->n_state; i++) {
                int st = L->state_slots[i];
                s_iv[st] = hull[st];
            }
            for (int i = 0; i < L->n_counters; i++) {
                int cs = L->counter_slots[i];
                double d = (double)rem * L->counter_steps[i];
                s_iv[cs].lo += d;
                s_iv[cs].hi += d;
            }
            return true;
        }
        /* Restore widened counter range for next period test */
        for (int i = 0; i < L->n_counters; i++) {
            int cs = L->counter_slots[i];
            nxt[cs] = B[cs];
        }
        memcpy(cur, nxt, (size_t)depth * sizeof(ps_iv));
    }
    return false;
}

static bool try_certify_seq_invariant(const pgb_ps_func *fn, const ps_seq_loop *S,
                                      ps_iv *s_iv, int64_t rem, bool inflate) {
    if (!S->can_cycle_detect || S->n_state <= 0 || S->n_state > 4 || rem <= 2) return false;
    int depth = S->stack_depth;
    ps_iv B[16], cur[16], nxt[16], hull[16];
    memcpy(B, s_iv, (size_t)depth * sizeof(ps_iv));
    if (inflate) {
        for (int i = 0; i < S->n_state; i++) {
            int st = S->state_slots[i];
            double mid = 0.5 * (B[st].lo + B[st].hi);
            double hw = 0.5 * (B[st].hi - B[st].lo) * 1.25 + 1e-7;
            B[st].lo = ps_iv_dn(mid - hw);
            B[st].hi = ps_iv_up(mid + hw);
        }
    }
    /* Compute max per-iter counter drift across all substeps and widen counters over [0..rem] */
    for (int i = 0; i < S->n_counters; i++) {
        int cs = S->counter_slots[i];
        double dmin = 0.0, dmax = 0.0;
        for (int j = 0; j < S->k; j++) {
            const ps_rerolled_loop *sub = &fn->loops[S->loop_ids[j]];
            for (int c = 0; c < sub->n_counters; c++) {
                if (sub->counter_slots[c] == cs) {
                    if (sub->counter_steps[c] > 0.0) dmax += sub->counter_steps[c];
                    else dmin += sub->counter_steps[c];
                }
            }
        }
        B[cs].lo = ps_iv_dn(B[cs].lo + (double)rem * dmin);
        B[cs].hi = ps_iv_up(B[cs].hi + (double)rem * dmax);
    }
    memcpy(cur, B, (size_t)depth * sizeof(ps_iv));
    memcpy(hull, B, (size_t)depth * sizeof(ps_iv));
    double step_counter_delta[16];
    int first_conds[4] = { -1, -1, -1, -1 };
    for (int per = 1; per <= 4; per++) {
        memset(step_counter_delta, 0, sizeof(step_counter_delta));
        for (int j = 0; j < S->k; j++) {
            const ps_rerolled_loop *sub = &fn->loops[S->loop_ids[j]];
            int cond = -1;
            if (!eval_ssa_step_iv(sub, cur, nxt, &cond)) return false;
            if (per == 1) first_conds[j] = cond;
            else if (cond != first_conds[j]) return false;
            if (cond == 1) {
                for (int c = 0; c < sub->n_counters; c++) {
                    step_counter_delta[sub->counter_slots[c]] += sub->counter_steps[c];
                }
            }
            for (int i = 0; i < S->n_counters; i++) nxt[S->counter_slots[i]] = B[S->counter_slots[i]];
            memcpy(cur, nxt, (size_t)depth * sizeof(ps_iv));
        }
        bool inside = true;
        for (int i = 0; i < S->n_state; i++) {
            int st = S->state_slots[i];
            if (cur[st].lo < B[st].lo || cur[st].hi > B[st].hi) inside = false;
            if (cur[st].lo < hull[st].lo) hull[st].lo = cur[st].lo;
            if (cur[st].hi > hull[st].hi) hull[st].hi = cur[st].hi;
        }
        if (inside) {
            for (int i = 0; i < S->n_state; i++) {
                int st = S->state_slots[i];
                s_iv[st] = hull[st];
            }
            for (int i = 0; i < S->n_counters; i++) {
                int cs = S->counter_slots[i];
                double d = (double)rem * step_counter_delta[cs];
                s_iv[cs].lo += d;
                s_iv[cs].hi += d;
            }
            return true;
        }
    }
    return false;
}

/* Symbolic polynomial ring R[X, Y, CX, CY] (degree <= 2) certificate for exact
 * complex quadratic recurrence: x^2 + y^2 < R2 -> (x^2 - y^2 + cx, 2*x*y + cy).
 * Immune to Pluma commutativity, associativity, and stack shuffling! */
typedef struct qc_poly {
    double c0, cx, cy, cu, cv, cxx, cxy, cyy;
    bool valid;
} qc_poly;

static qc_poly qc_eval_poly(const ps_rerolled_loop *L, int sx, int sy, int su, int sv,
                            qc_poly *out_nodes_p) {
    qc_poly z = { 0, 0, 0, 0, 0, 0, 0, 0, false };
    if (L->n_nodes > 64) return z;
    for (int i = 0; i < L->n_nodes; i++) {
        const ssa_node *nd = &L->nodes[i];
        qc_poly r = z;
        switch (nd->op) {
        case SSA_INPUT:
            r.valid = true;
            if (nd->a == sx) r.cx = 1.0;
            else if (nd->a == sy) r.cy = 1.0;
            else if (nd->a == su) r.cu = 1.0;
            else if (nd->a == sv) r.cv = 1.0;
            else r.valid = false;
            break;
        case SSA_CONST:
            r.valid = true; r.c0 = nd->val;
            break;
        case SSA_NEG:
            if (nd->a >= 0 && nd->a < i && out_nodes_p[nd->a].valid) {
                qc_poly a = out_nodes_p[nd->a];
                r = (qc_poly){ -a.c0, -a.cx, -a.cy, -a.cu, -a.cv, -a.cxx, -a.cxy, -a.cyy, true };
            }
            break;
        case SSA_ADD:
        case SSA_SUB:
            if (nd->a >= 0 && nd->a < i && nd->b >= 0 && nd->b < i &&
                out_nodes_p[nd->a].valid && out_nodes_p[nd->b].valid) {
                qc_poly a = out_nodes_p[nd->a], b = out_nodes_p[nd->b];
                double s = (nd->op == SSA_ADD) ? 1.0 : -1.0;
                r = (qc_poly){ a.c0 + s*b.c0, a.cx + s*b.cx, a.cy + s*b.cy, a.cu + s*b.cu,
                               a.cv + s*b.cv, a.cxx + s*b.cxx, a.cxy + s*b.cxy, a.cyy + s*b.cyy, true };
            }
            break;
        case SSA_MUL:
            if (nd->a >= 0 && nd->a < i && nd->b >= 0 && nd->b < i &&
                out_nodes_p[nd->a].valid && out_nodes_p[nd->b].valid) {
                qc_poly a = out_nodes_p[nd->a], b = out_nodes_p[nd->b];
                bool a_const = (a.cx == 0 && a.cy == 0 && a.cu == 0 && a.cv == 0 && a.cxx == 0 && a.cxy == 0 && a.cyy == 0);
                bool b_const = (b.cx == 0 && b.cy == 0 && b.cu == 0 && b.cv == 0 && b.cxx == 0 && b.cxy == 0 && b.cyy == 0);
                if (a_const) {
                    double k = a.c0;
                    r = (qc_poly){ k*b.c0, k*b.cx, k*b.cy, k*b.cu, k*b.cv, k*b.cxx, k*b.cxy, k*b.cyy, true };
                } else if (b_const) {
                    double k = b.c0;
                    r = (qc_poly){ k*a.c0, k*a.cx, k*a.cy, k*a.cu, k*a.cv, k*a.cxx, k*a.cxy, k*a.cyy, true };
                } else if (a.cu == 0 && a.cv == 0 && a.cxx == 0 && a.cxy == 0 && a.cyy == 0 &&
                           b.cu == 0 && b.cv == 0 && b.cxx == 0 && b.cxy == 0 && b.cyy == 0) {
                    /* Linear(X, Y) * Linear(X, Y) -> exact degree-2 polynomial in (X, Y) */
                    r = (qc_poly){
                        a.c0 * b.c0,
                        a.c0 * b.cx + a.cx * b.c0,
                        a.c0 * b.cy + a.cy * b.c0,
                        0.0, 0.0,
                        a.cx * b.cx,
                        a.cx * b.cy + a.cy * b.cx,
                        a.cy * b.cy,
                        true
                    };
                }
            }
            break;
        default:
            break;
        }
        out_nodes_p[i] = r;
    }
    return (L->cond_node >= 0 && L->cond_node < L->n_nodes) ? out_nodes_p[L->cond_node] : z;
}

static void certify_quad_complex_disk(ps_rerolled_loop *L) {
    L->is_quad_complex = false;
    if (!L->can_cycle_detect || L->n_state != 2 || L->n_counters != 1 || L->stack_depth > 16 || L->n_nodes > 64)
        return;
    if (L->cond_node < 0 || L->cond_node >= L->n_nodes) return;
    const ssa_node *cnd = &L->nodes[L->cond_node];
    if (cnd->op != SSA_LT && cnd->op != SSA_LE) return;

    int s0 = L->state_slots[0], s1 = L->state_slots[1];
    /* Try both assignments (sx=s0, sy=s1) and (sx=s1, sy=s0) */
    for (int ord = 0; ord < 2; ord++) {
        int sx = ord == 0 ? s0 : s1;
        int sy = ord == 0 ? s1 : s0;
        qc_poly p[64];
        qc_eval_poly(L, sx, sy, 0, 1, p);
        if (cnd->a < 0 || cnd->b < 0 || !p[cnd->a].valid || !p[cnd->b].valid) continue;
        qc_poly lhs = p[cnd->a], rhs = p[cnd->b];
        /* Check lhs - rhs == k*(X^2 + Y^2 - R2) with k > 0, R2 > 0 */
        double dxx = lhs.cxx - rhs.cxx, dyy = lhs.cyy - rhs.cyy, dxy = lhs.cxy - rhs.cxy;
        double dx = lhs.cx - rhs.cx, dy = lhs.cy - rhs.cy, du = lhs.cu - rhs.cu, dv = lhs.cv - rhs.cv;
        double d0 = lhs.c0 - rhs.c0;
        if (dxx <= 0.0 || fabs(dxx - dyy) > 1e-12 || fabs(dxy) > 1e-12 ||
            fabs(dx) > 1e-12 || fabs(dy) > 1e-12 || fabs(du) > 1e-12 || fabs(dv) > 1e-12) continue;
        double r2 = -d0 / dxx;
        if (r2 <= 0.0 || !isfinite(r2)) continue;

        qc_poly ox = p[L->out_nodes[sx]];
        qc_poly oy = p[L->out_nodes[sy]];
        if (!ox.valid || !oy.valid) continue;
        /* ox must be X^2 - Y^2 + (u or v or const); oy must be 2*X*Y + (v or u or const) */
        if (fabs(ox.cxx - 1.0) > 1e-12 || fabs(ox.cyy + 1.0) > 1e-12 || fabs(ox.cxy) > 1e-12 ||
            fabs(ox.cx) > 1e-12 || fabs(ox.cy) > 1e-12) continue;
        if (fabs(oy.cxx) > 1e-12 || fabs(oy.cyy) > 1e-12 || fabs(oy.cxy - 2.0) > 1e-12 ||
            fabs(oy.cx) > 1e-12 || fabs(oy.cy) > 1e-12) continue;

        int cx_slot = -1, cy_slot = -1;
        if (fabs(ox.cu - 1.0) <= 1e-12 && fabs(ox.cv) <= 1e-12) cx_slot = 0;
        else if (fabs(ox.cv - 1.0) <= 1e-12 && fabs(ox.cu) <= 1e-12) cx_slot = 1;
        else if (fabs(ox.cu) <= 1e-12 && fabs(ox.cv) <= 1e-12) cx_slot = -1;
        else continue;

        if (fabs(oy.cu - 1.0) <= 1e-12 && fabs(oy.cv) <= 1e-12) cy_slot = 0;
        else if (fabs(oy.cv - 1.0) <= 1e-12 && fabs(oy.cu) <= 1e-12) cy_slot = 1;
        else if (fabs(oy.cu) <= 1e-12 && fabs(oy.cv) <= 1e-12) cy_slot = -1;
        else continue;

        L->is_quad_complex = true;
        L->qc_sx = sx; L->qc_sy = sy;
        L->qc_cx_slot = cx_slot; L->qc_cy_slot = cy_slot;
        L->qc_cx_const = ox.c0; L->qc_cy_const = oy.c0;
        L->qc_r2 = r2;
        return;
    }
}

/* Exact general symbolic extractor for trigonometric product traps:
 *   cond: theta < sin(k_x * x + off_x) * sin(k_y * y + off_y)  (or <=, or cos shifted +90 deg)
 * Allows exact Euclidean parity-box distance certification for disks D((cx, cy), r) even when
 * axis-aligned interval sin([u_lo, u_hi]) wraps past 360 deg (Astra Pass 1 §2B Step 4). */
#if !PGB_AVX2
typedef struct sin_prod_guard {
    bool valid;
    bool strict;
    double theta;
    double kx, offx; /* effective sin(kx * x + offx) */
    double ky, offy; /* effective sin(ky * y + offy) */
    double sign_prod; /* +1 or -1 after normalizing kx, ky > 0 */
} sin_prod_guard;
#endif

static bool extract_affine_slot(const ps_rerolled_loop *L, int idx, int sx, int sy,
                                double *out_k, double *out_off, int *out_var) {
    if (idx < 0 || idx >= L->n_nodes) return false;
    const ssa_node *n = &L->nodes[idx];
    if (n->op == SSA_INPUT) {
        if (n->a == sx) { *out_k = 1.0; *out_off = 0.0; *out_var = 0; return true; }
        if (n->a == sy) { *out_k = 1.0; *out_off = 0.0; *out_var = 1; return true; }
        return false;
    }
    if (n->op == SSA_NEG) {
        double k, o; int v;
        if (!extract_affine_slot(L, n->a, sx, sy, &k, &o, &v)) return false;
        *out_k = -k; *out_off = -o; *out_var = v; return true;
    }
    if (n->op == SSA_ADD || n->op == SSA_SUB) {
        const ssa_node *na = &L->nodes[n->a], *nb = &L->nodes[n->b];
        double k, o; int v;
        if (nb->op == SSA_CONST && extract_affine_slot(L, n->a, sx, sy, &k, &o, &v)) {
            *out_k = k; *out_off = (n->op == SSA_ADD) ? (o + nb->val) : (o - nb->val); *out_var = v; return true;
        }
        if (na->op == SSA_CONST && extract_affine_slot(L, n->b, sx, sy, &k, &o, &v)) {
            *out_k = (n->op == SSA_ADD) ? k : -k;
            *out_off = (n->op == SSA_ADD) ? (na->val + o) : (na->val - o);
            *out_var = v; return true;
        }
        double k2, o2; int v2;
        if (extract_affine_slot(L, n->a, sx, sy, &k, &o, &v) &&
            extract_affine_slot(L, n->b, sx, sy, &k2, &o2, &v2) && v == v2) {
            *out_k = (n->op == SSA_ADD) ? (k + k2) : (k - k2);
            *out_off = (n->op == SSA_ADD) ? (o + o2) : (o - o2);
            *out_var = v; return true;
        }
        return false;
    }
    if (n->op == SSA_MUL) {
        const ssa_node *na = &L->nodes[n->a], *nb = &L->nodes[n->b];
        double k, o; int v;
        if (nb->op == SSA_CONST && extract_affine_slot(L, n->a, sx, sy, &k, &o, &v)) {
            *out_k = k * nb->val; *out_off = o * nb->val; *out_var = v; return true;
        }
        if (na->op == SSA_CONST && extract_affine_slot(L, n->b, sx, sy, &k, &o, &v)) {
            *out_k = na->val * k; *out_off = na->val * o; *out_var = v; return true;
        }
        return false;
    }
    return false;
}

static sin_prod_guard try_extract_sin_prod_guard(const ps_rerolled_loop *sub, int sx, int sy) {
    sin_prod_guard g;
    memset(&g, 0, sizeof(g));
    if (!sub || sub->cond_node < 0 || sub->cond_node >= sub->n_nodes) return g;
    const ssa_node *cn = &sub->nodes[sub->cond_node];
    if (cn->op != SSA_LT && cn->op != SSA_LE) return g;
    if (cn->a < 0 || cn->b < 0) return g;
    const ssa_node *na = &sub->nodes[cn->a];
    const ssa_node *nb = &sub->nodes[cn->b];
    if (na->op != SSA_CONST || nb->op != SSA_MUL) return g;
    double theta = na->val;
    if (!(theta > 0.0 && theta < 1.0)) return g;
    if (nb->a < 0 || nb->b < 0) return g;
    const ssa_node *t1 = &sub->nodes[nb->a];
    const ssa_node *t2 = &sub->nodes[nb->b];
    if ((t1->op != SSA_SIN && t1->op != SSA_COS) || (t2->op != SSA_SIN && t2->op != SSA_COS)) return g;
    double k1, o1, k2, o2;
    int v1 = -1, v2 = -1;
    if (!extract_affine_slot(sub, t1->a, sx, sy, &k1, &o1, &v1)) return g;
    if (!extract_affine_slot(sub, t2->a, sx, sy, &k2, &o2, &v2)) return g;
    if (v1 == v2 || k1 == 0.0 || k2 == 0.0) return g;
    if (t1->op == SSA_COS) o1 += 90.0;
    if (t2->op == SSA_COS) o2 += 90.0;
    double kx = (v1 == 0) ? k1 : k2;
    double ox = (v1 == 0) ? o1 : o2;
    double ky = (v1 == 0) ? k2 : k1;
    double oy = (v1 == 0) ? o2 : o1;
    double sp = 1.0;
    if (kx < 0.0) { kx = -kx; ox = -ox; sp = -sp; }
    if (ky < 0.0) { ky = -ky; oy = -oy; sp = -sp; }
    if (!isfinite(kx) || !isfinite(ky) || !isfinite(ox) || !isfinite(oy)) return g;
    g.valid = true;
    g.strict = (cn->op == SSA_LT);
    g.theta = theta;
    g.kx = kx; g.offx = ox;
    g.ky = ky; g.offy = oy;
    g.sign_prod = sp;
    return g;
}

static bool disk_excludes_sin_prod(const sin_prod_guard *g, double cx, double cy, double r) {
    if (!g || !g->valid || !(r >= 0.0)) return false;
    double alpha = acos(g->theta) * (180.0 / M_PI) + 1e-9; /* conservative outward half-width */
    double u0 = g->kx * cx + g->offx;
    double v0 = g->ky * cy + g->offy;
    static const double par_pos[2][2] = { { 90.0, 90.0 }, { 270.0, 270.0 } };
    static const double par_neg[2][2] = { { 90.0, 270.0 }, { 270.0, 90.0 } };
    const double (*pars)[2] = (g->sign_prod > 0.0) ? par_pos : par_neg;
    double safe_r = r * (1.0 + 1e-11) + 1e-12;
    for (int p = 0; p < 2; p++) {
        double pu = pars[p][0], pv = pars[p][1];
        double ust = pu + 360.0 * rint((u0 - pu) * (1.0 / 360.0));
        double vst = pv + 360.0 * rint((v0 - pv) * (1.0 / 360.0));
        double du = fabs(u0 - ust) - alpha;
        double dv = fabs(v0 - vst) - alpha;
        if (du < 0.0) du = 0.0;
        if (dv < 0.0) dv = 0.0;
        double dist = hypot(du / g->kx, dv / g->ky);
        if (!(dist > safe_r)) return false;
    }
    return true;
}

static bool eval_tile_interval_cert(const ps_grid_ctx *g, const ps_rerolled_loop *L,
                                    const ps_seq_loop *S_next, int lpc, int next_pc,
                                    int64_t lit, int64_t seq_it,
                                    int tx0, int ty0, int tx1, int ty1) {
    const pgb_ps_func *fn = g->fn;
    if (fn->epilogue_slot < 0 || fn->epilogue_pc != next_pc || L->stack_depth > 16) return false;
    pgb_mat m = g->dev_to_dom;
    double d0 = g->d0, d1 = g->d1, d2 = g->d2, d3 = g->d3;
    double cx[4] = { (double)tx0 + 0.5, (double)(tx1 - 1) + 0.5, (double)tx0 + 0.5, (double)(tx1 - 1) + 0.5 };
    double cy[4] = { (double)ty0 + 0.5, (double)ty0 + 0.5, (double)(ty1 - 1) + 0.5, (double)(ty1 - 1) + 0.5 };
    double u_lo = 1e300, u_hi = -1e300, v_lo = 1e300, v_hi = -1e300;
    for (int k = 0; k < 4; k++) {
        double u = m.a * cx[k] + m.c * cy[k] + m.e;
        double v = m.b * cx[k] + m.d * cy[k] + m.f;
        if (!(u >= d0 && u <= d1 && v >= d2 && v <= d3)) return false;
        u = pgb_clampd(u, fn->domain[0], fn->domain[1]);
        v = pgb_clampd(v, fn->domain[2], fn->domain[3]);
        if (u < u_lo) u_lo = u;
        if (u > u_hi) u_hi = u;
        if (v < v_lo) v_lo = v;
        if (v > v_hi) v_hi = v;
    }

    ps_iv s_iv[16], nxt[16];
    s_iv[0].lo = ps_iv_dn(u_lo); s_iv[0].hi = ps_iv_up(u_hi);
    s_iv[1].lo = ps_iv_dn(v_lo); s_iv[1].hi = ps_iv_up(v_hi);
    for (int k = 0; k < lpc; k++) {
        s_iv[2 + k].lo = s_iv[2 + k].hi = fn->code[k].val;
    }

    /* Phase 1: main rerolled loop L */
    bool phase1_done = false;
    bool phase1_escaped = false;
    bool phase1_inv_disk = false;
    int tube_p = 0;
    double tube_x[8], tube_y[8], tube_r[8];
    double disk_zx = 0.0, disk_zy = 0.0, disk_r = 0.0;
    double disk_cx0 = 0.0, disk_cy0 = 0.0, disk_rc = 0.0;
    double disk_R = 0.0;

    if (L->is_quad_complex) {
        /* Zero-wrapping Euclidean disk enclosure + Astra P3 Period-p Forward-Invariant Tube Certificate:
         * Contracts exponentially across the main cardioid (p=1) AND period-2,3,4,6,8 hyperbolic bulbs! */
        double c_xlo = (L->qc_cx_slot >= 0) ? (s_iv[L->qc_cx_slot].lo + L->qc_cx_const) : L->qc_cx_const;
        double c_xhi = (L->qc_cx_slot >= 0) ? (s_iv[L->qc_cx_slot].hi + L->qc_cx_const) : L->qc_cx_const;
        double c_ylo = (L->qc_cy_slot >= 0) ? (s_iv[L->qc_cy_slot].lo + L->qc_cy_const) : L->qc_cy_const;
        double c_yhi = (L->qc_cy_slot >= 0) ? (s_iv[L->qc_cy_slot].hi + L->qc_cy_const) : L->qc_cy_const;
        disk_cx0 = 0.5 * (c_xlo + c_xhi);
        disk_cy0 = 0.5 * (c_ylo + c_yhi);
        disk_rc  = hypot(0.5 * (c_xhi - c_xlo), 0.5 * (c_yhi - c_ylo)) * (1.0 + 1e-12) + 1e-13;
        disk_zx  = 0.5 * (s_iv[L->qc_sx].lo + s_iv[L->qc_sx].hi);
        disk_zy  = 0.5 * (s_iv[L->qc_sy].lo + s_iv[L->qc_sy].hi);
        disk_r   = hypot(0.5 * (s_iv[L->qc_sx].hi - s_iv[L->qc_sx].lo),
                         0.5 * (s_iv[L->qc_sy].hi - s_iv[L->qc_sy].lo)) * (1.0 + 1e-12) + 1e-14;
        disk_R   = sqrt(L->qc_r2);
        /* Astra Pass 1 §2B Step 3: First-order parameter-affine complex enclosure
         * z_i(delta) = a_i + b_i * delta + e_i eliminates wrapping on Mandelbrot/quadratic orbits! */
        bool use_aff = (disk_rc > 0.0 &&
                        s_iv[L->qc_sx].lo == s_iv[L->qc_sx].hi &&
                        s_iv[L->qc_sy].lo == s_iv[L->qc_sy].hi);
        double aff_bx = 0.0, aff_by = 0.0, aff_er = 0.0;
        int cs = L->counter_slots[0];
        double cstep = L->counter_steps[0];
        int64_t cap1 = S_next ? (lit < 512 ? lit : 512) : (lit < 192 ? lit : 192);

        for (int64_t it = 0; it < cap1; it++) {
            double zmag = hypot(disk_zx, disk_zy);
            if (zmag - disk_r > disk_R + 1e-11) {
                /* Certified escaped for ALL pixels in tile! */
                s_iv[L->qc_sx] = (ps_iv){ ps_iv_dn(disk_zx - disk_r), ps_iv_up(disk_zx + disk_r) };
                s_iv[L->qc_sy] = (ps_iv){ ps_iv_dn(disk_zy - disk_r), ps_iv_up(disk_zy + disk_r) };
                phase1_done = true;
                phase1_escaped = true;
                break;
            }
            if (zmag + disk_r >= disk_R - 1e-11) return false; /* Ambiguous escape boundary -> subdivide */

            double nzx = disk_zx * disk_zx - disk_zy * disk_zy + disk_cx0;
            double nzy = 2.0 * disk_zx * disk_zy + disk_cy0;
            double nr  = (2.0 * zmag * disk_r + disk_r * disk_r + disk_rc) * (1.0 + 1e-11) + 1e-13;
            if (use_aff) {
                double nbx = 2.0 * (disk_zx * aff_bx - disk_zy * aff_by) + 1.0;
                double nby = 2.0 * (disk_zx * aff_by + disk_zy * aff_bx);
                double rb  = hypot(aff_bx, aff_by) * disk_rc + aff_er;
                double ner = (2.0 * zmag * aff_er + rb * rb) * (1.0 + 1e-11)
                           + 1e-13 * (1.0 + zmag * zmag + hypot(nbx, nby) * disk_rc);
                double aff_r = hypot(nbx, nby) * disk_rc + ner;
                if (isfinite(aff_r) && aff_r < 1e6) {
                    aff_bx = nbx; aff_by = nby; aff_er = ner;
                    if (aff_r < nr) nr = aff_r;
                } else {
                    use_aff = false;
                }
            }
            if (!isfinite(nzx) || !isfinite(nzy) || !isfinite(nr) || nr > 1e6) return false;

            if ((it == 12 || it == 24 || it == 48 || it == 80 || it == 128 || it == 184 || it == 256 || it == 352) &&
                (lit - it) > 6 && nr < 0.35) {
                /* Probe center orbit for candidate period p in {1, 2, 3, 4, 6, 8} (zero step_d gate!) */
                static const int k_periods[6] = { 1, 2, 3, 4, 6, 8 };
                double ox[9], oy[9];
                ox[0] = nzx; oy[0] = nzy;
                bool orb_ok = true;
                for (int k = 1; k <= 8; k++) {
                    double px = ox[k - 1], py = oy[k - 1];
                    ox[k] = px * px - py * py + disk_cx0;
                    oy[k] = 2.0 * px * py + disk_cy0;
                    if (!isfinite(ox[k]) || !isfinite(oy[k]) || ox[k] * ox[k] + oy[k] * oy[k] > L->qc_r2) {
                        orb_ok = false; break;
                    }
                }
                if (orb_ok) {
                    for (int pi = 0; pi < 6; pi++) {
                        int per = k_periods[pi];
                        double step_d = hypot(ox[per] - ox[0], oy[per] - oy[0]);
                        if (step_d >= 0.25) continue;
                        /* Center candidate disk D_0 at f^p(nz) (already closer to periodic point z*)
                         * with tight triangle-inequality radius (nr + step_d)*1.15 enclosing D(nz, nr)! */
                        double cx_d = ox[per], cy_d = oy[per];
                        double rad = (nr + step_d) * 1.15 + 1e-7;
                        double dx = cx_d, dy = cy_d, dr = rad;
                        double tx[8], ty[8], tr[8];
                        bool tube_ok = true;
                        for (int step = 0; step < per; step++) {
                            double dm = hypot(dx, dy);
                            if (dm + dr >= disk_R - 1e-11) { tube_ok = false; break; }
                            tx[step] = dx; ty[step] = dy; tr[step] = dr;
                            double ndx = dx * dx - dy * dy + disk_cx0;
                            double ndy = 2.0 * dx * dy + disk_cy0;
                            double ndr = (2.0 * dm * dr + dr * dr + disk_rc) * (1.0 + 1e-11) + 1e-13;
                            if (!isfinite(ndr) || ndr > 1e6) { tube_ok = false; break; }
                            dx = ndx; dy = ndy; dr = ndr;
                        }
                        if (tube_ok && hypot(dx - cx_d, dy - cy_d) + dr <= rad) {
                            /* Certified forward-invariant Period-p Tube!
                             * When S_next != NULL, contract tube over remaining Phase-1 cycles so
                             * individual disks tighten to ~rc/(1-|mul|) before testing trig traps! */
                            if (S_next) {
                                int64_t rem_cycles = (lit - (it + 1)) / per;
                                int max_c = rem_cycles < 48 ? (int)rem_cycles : 48;
                                double cdx = dx, cdy = dy, cdr = dr;
                                for (int cyc = 0; cyc < max_c; cyc++) {
                                    double prev_r = cdr;
                                    double ntx[8], nty[8], ntr[8];
                                    bool cok = true;
                                    double sx = cdx, sy = cdy, sr = cdr;
                                    for (int step = 0; step < per; step++) {
                                        double dm = hypot(sx, sy);
                                        if (dm + sr >= disk_R - 1e-11) { cok = false; break; }
                                        ntx[step] = sx; nty[step] = sy; ntr[step] = sr;
                                        double nsx = sx * sx - sy * sy + disk_cx0;
                                        double nsy = 2.0 * sx * sy + disk_cy0;
                                        double nsr = (2.0 * dm * sr + sr * sr + disk_rc) * (1.0 + 1e-11) + 1e-13;
                                        if (!isfinite(nsr) || nsr > 1e6) { cok = false; break; }
                                        sx = nsx; sy = nsy; sr = nsr;
                                    }
                                    if (!cok) break;
                                    memcpy(tx, ntx, (size_t)per * sizeof(double));
                                    memcpy(ty, nty, (size_t)per * sizeof(double));
                                    memcpy(tr, ntr, (size_t)per * sizeof(double));
                                    cdx = sx; cdy = sy; cdr = sr;
                                    if (cdr >= prev_r * 0.995 || cdr <= disk_rc * 1.5 + 1e-9) break;
                                }
                            }
                            double xlo = 1e300, xhi = -1e300, ylo = 1e300, yhi = -1e300;
                            for (int step = 0; step < per; step++) {
                                tube_x[step] = tx[step];
                                tube_y[step] = ty[step];
                                tube_r[step] = tr[step];
                                if (tx[step] - tr[step] < xlo) xlo = tx[step] - tr[step];
                                if (tx[step] + tr[step] > xhi) xhi = tx[step] + tr[step];
                                if (ty[step] - tr[step] < ylo) ylo = ty[step] - tr[step];
                                if (ty[step] + tr[step] > yhi) yhi = ty[step] + tr[step];
                            }
                            tube_p = per;
                            double rem_d = (double)(lit - it) * cstep;
                            s_iv[cs].lo += rem_d;
                            s_iv[cs].hi += rem_d;
                            s_iv[L->qc_sx] = (ps_iv){ ps_iv_dn(xlo), ps_iv_up(xhi) };
                            s_iv[L->qc_sy] = (ps_iv){ ps_iv_dn(ylo), ps_iv_up(yhi) };
                            disk_zx = 0.5 * (xlo + xhi);
                            disk_zy = 0.5 * (ylo + yhi);
                            disk_r  = hypot(0.5 * (xhi - xlo), 0.5 * (yhi - ylo));
                            phase1_done = true;
                            phase1_inv_disk = true;
                            break;
                        }
                    }
                    if (phase1_done) break;
                }
            }

            disk_zx = nzx; disk_zy = nzy; disk_r = nr;
            s_iv[cs].lo += cstep;
            s_iv[cs].hi += cstep;
            if (it + 1 == lit) {
                s_iv[L->qc_sx] = (ps_iv){ ps_iv_dn(disk_zx - disk_r), ps_iv_up(disk_zx + disk_r) };
                s_iv[L->qc_sy] = (ps_iv){ ps_iv_dn(disk_zy - disk_r), ps_iv_up(disk_zy + disk_r) };
                phase1_done = true;
            }
        }
        if (!phase1_done) return false;
    } else {
        int64_t cap1 = lit < 256 ? lit : 256;
        for (int64_t it = 0; it < cap1; it++) {
            if ((it == 24 || it == 64 || it == 144) && try_certify_invariant_box(L, s_iv, lit - it)) {
                phase1_done = true;
                break;
            }
            int cond = -1;
            if (!eval_ssa_step_iv(L, s_iv, nxt, &cond)) return false;
            if (cond == 0) { phase1_done = true; phase1_escaped = true; break; }
            memcpy(s_iv, nxt, (size_t)L->stack_depth * sizeof(ps_iv));
            if (it + 1 == lit) phase1_done = true;
        }
        if (!phase1_done) {
            if (!try_certify_invariant_box(L, s_iv, lit - cap1)) return false;
        }
    }

    /* Phase 2: optional sequential multi-step loop S_next (e.g. firmamento trig trap) */
    if (S_next && seq_it > 0) {
        bool phase2_done = false;
        /* Fast certified exterior check: if Phase 1 escaped on L and S_next's step 0 is the same
         * escape condition while subsequent trap substeps don't modify epilogue_slot and keep |z|>=R! */
        if (phase1_escaped && L->is_quad_complex && S_next->k >= 2) {
            const ps_rerolled_loop *sub0 = &fn->loops[S_next->loop_ids[0]];
            if (sub0->is_quad_complex && sub0->qc_sx == L->qc_sx && sub0->qc_sy == L->qc_sy &&
                sub0->qc_r2 == L->qc_r2 && hypot(disk_zx, disk_zy) - disk_r > disk_R + 1e-11) {
                bool traps_safe = true;
                for (int j = 1; j < S_next->k; j++) {
                    const ps_rerolled_loop *sub = &fn->loops[S_next->loop_ids[j]];
                    /* Trap must not mutate epilogue_slot, and if it fires must keep |z| >= R */
                    int en = sub->out_nodes[fn->epilogue_slot];
                    if (en < 0 || en >= sub->n_nodes ||
                        sub->nodes[en].op != SSA_INPUT || sub->nodes[en].a != fn->epilogue_slot) {
                        traps_safe = false; break;
                    }
                    int cond = -1;
                    if (eval_ssa_step_iv(sub, s_iv, nxt, &cond) && cond == 0) continue;
                    /* Even if trap could fire on escaped z, check if its output still guarantees |z|^2 >= R2 */
                    int oxn = sub->out_nodes[sub0->qc_sx];
                    int oyn = sub->out_nodes[sub0->qc_sy];
                    bool keeps_escaped = false;
                    if (oxn >= 0 && oxn < sub->n_nodes && sub->nodes[oxn].op == SSA_CONST &&
                        fabs(sub->nodes[oxn].val) > disk_R + 1e-6) keeps_escaped = true;
                    if (oyn >= 0 && oyn < sub->n_nodes && sub->nodes[oyn].op == SSA_CONST &&
                        fabs(sub->nodes[oyn].val) > disk_R + 1e-6) keeps_escaped = true;
                    if (!keeps_escaped) { traps_safe = false; break; }
                }
                if (traps_safe) phase2_done = true;
            }
        }
        /* Fast certified interior check: test ALL trap substeps individually on EACH contracted
         * disk (tube_x[ti], tube_y[ti], tube_r[ti]) of the certified Period-p invariant tube! */
        if (!phase2_done && phase1_inv_disk && tube_p > 0 && L->is_quad_complex && S_next->k >= 2) {
            const ps_rerolled_loop *sub0 = &fn->loops[S_next->loop_ids[0]];
            if (sub0->is_quad_complex && sub0->qc_sx == L->qc_sx && sub0->qc_sy == L->qc_sy &&
                sub0->qc_cx_slot == L->qc_cx_slot && sub0->qc_cy_slot == L->qc_cy_slot &&
                sub0->qc_cx_const == L->qc_cx_const && sub0->qc_cy_const == L->qc_cy_const &&
                sub0->qc_r2 == L->qc_r2) {
                ps_iv test_iv[16];
                memcpy(test_iv, s_iv, (size_t)S_next->stack_depth * sizeof(ps_iv));
                /* Widen counter over entire future range [0..seq_it] */
                int cs = sub0->counter_slots[0];
                double d = (double)seq_it * sub0->counter_steps[0];
                if (d >= 0.0) test_iv[cs].hi = ps_iv_up(test_iv[cs].hi + d);
                else          test_iv[cs].lo = ps_iv_dn(test_iv[cs].lo + d);
                sin_prod_guard spg[4];
                for (int j = 1; j < S_next->k && j < 4; j++) {
                    spg[j] = try_extract_sin_prod_guard(&fn->loops[S_next->loop_ids[j]], L->qc_sx, L->qc_sy);
                }
                bool all_traps_false = true;
                for (int ti = 0; ti < tube_p && all_traps_false; ti++) {
                    test_iv[L->qc_sx] = (ps_iv){ ps_iv_dn(tube_x[ti] - tube_r[ti]), ps_iv_up(tube_x[ti] + tube_r[ti]) };
                    test_iv[L->qc_sy] = (ps_iv){ ps_iv_dn(tube_y[ti] - tube_r[ti]), ps_iv_up(tube_y[ti] + tube_r[ti]) };
                    for (int j = 1; j < S_next->k; j++) {
                        if (j < 4 && spg[j].valid && disk_excludes_sin_prod(&spg[j], tube_x[ti], tube_y[ti], tube_r[ti])) {
                            continue;
                        }
                        const ps_rerolled_loop *sub = &fn->loops[S_next->loop_ids[j]];
                        int cond = -1;
                        if (!eval_ssa_step_iv(sub, test_iv, nxt, &cond) || cond != 0) {
                            all_traps_false = false; break;
                        }
                    }
                }
                if (all_traps_false) {
                    s_iv[cs].lo += d;
                    s_iv[cs].hi += d;
                    phase2_done = true;
                }
            }
        }
        if (!phase2_done) {
            if (try_certify_seq_invariant(fn, S_next, s_iv, seq_it, false) ||
                try_certify_seq_invariant(fn, S_next, s_iv, seq_it, true)) {
                phase2_done = true;
            } else {
                int64_t cap2 = seq_it < 48 ? seq_it : 48;
                for (int64_t it = 0; it < cap2; it++) {
                    if (it == 16 && try_certify_seq_invariant(fn, S_next, s_iv, seq_it - it, true)) {
                        phase2_done = true;
                        break;
                    }
                    bool any_true = false;
                    for (int j = 0; j < S_next->k; j++) {
                        const ps_rerolled_loop *sub = &fn->loops[S_next->loop_ids[j]];
                        int cond = -1;
                        if (!eval_ssa_step_iv(sub, s_iv, nxt, &cond)) return false;
                        if (cond == 1) {
                            any_true = true;
                            memcpy(s_iv, nxt, (size_t)S_next->stack_depth * sizeof(ps_iv));
                        }
                    }
                    if (!any_true) { phase2_done = true; break; }
                    if (it + 1 == seq_it) phase2_done = true;
                }
                if (!phase2_done) {
                    if (!try_certify_seq_invariant(fn, S_next, s_iv, seq_it - cap2, true)) return false;
                }
            }
        }
    }

    /* Final certification: epilogue_slot MUST be an exact singleton */
    ps_iv ep = s_iv[fn->epilogue_slot];
    if (ep.lo != ep.hi) return false;

    double stk[128];
    for (int s = 0; s < L->stack_depth; s++) stk[s] = s_iv[s].lo;
    uint8_t px4[4];
    eval_epilogue_cached(fn, next_pc, stk, L->stack_depth, g->pal, px4);
    uint32_t packed;
    memcpy(&packed, px4, 4);
    for (int y = ty0; y < ty1; y++) {
        uint32_t *row32 = (uint32_t *)(g->out_rgba + ((size_t)y * (size_t)g->w + (size_t)tx0) * 4u);
        int len = tx1 - tx0;
        for (int i = 0; i < len; i++) row32[i] = packed;
    }
    return true;
}

static void render_tile_pixels(const ps_grid_ctx *g, const ps_rerolled_loop *L,
                               const ps_seq_loop *S_next, int lpc, int next_pc,
                               int64_t lit, int64_t seq_it,
                               int tx0, int ty0, int tx1, int ty1) {
    const pgb_ps_func *fn = g->fn;
    pgb_mat m = g->dev_to_dom;
    double d0 = g->d0, d1 = g->d1, d2 = g->d2, d3 = g->d3;
#if PGB_AVX2
    /* 2D tile 4-wide AVX2 packing: ensures 2x2 / 2x3 / 3x2 / 3x3 leaf tiles execute at full 4-wide SIMD! */
    if (L && fn->n_in == 2 && L->stack_depth == 2 + lpc && L->n_nodes <= 64) {
        int bx4[4], by4[4];
        double bu4[4], bv4[4];
        int n4 = 0;
        for (int y = ty0; y < ty1; y++) {
            uint8_t *row = g->out_rgba + (size_t)y * (size_t)g->w * 4u;
            double py = (double)y + 0.5;
            double bx = m.c * py + m.e + m.a * 0.5;
            double by = m.d * py + m.f + m.b * 0.5;
            for (int x = tx0; x < tx1; x++) {
                double u = bx + m.a * (double)x;
                double v2 = by + m.b * (double)x;
                if (!(u >= d0 && u <= d1 && v2 >= d2 && v2 <= d3)) {
                    memset(row + x * 4, 0, 4);
                    continue;
                }
                bx4[n4] = x; by4[n4] = y;
                bu4[n4] = pgb_clampd(u, fn->domain[0], fn->domain[1]);
                bv4[n4] = pgb_clampd(v2, fn->domain[2], fn->domain[3]);
                n4++;
                if (n4 == 4) {
                    double s4[16][4];
                    for (int k = 0; k < 4; k++) {
                        s4[0][k] = bu4[k];
                        s4[1][k] = bv4[k];
                        for (int p = 0; p < lpc; p++) s4[2 + p][k] = fn->code[p].val;
                    }
                    exec_avx2_cycle_fast(L, s4, lit);
                    if (S_next) exec_seq_avx2_fast(fn, S_next, s4, seq_it);
                    for (int k = 0; k < 4; k++) {
                        double stk[128];
                        for (int s = 0; s < L->stack_depth; s++) stk[s] = s4[s][k];
                        uint8_t *dst = g->out_rgba + ((size_t)by4[k] * (size_t)g->w + (size_t)bx4[k]) * 4u;
                        eval_epilogue_cached(fn, next_pc, stk, L->stack_depth, g->pal, dst);
                    }
                    n4 = 0;
                }
            }
        }
        if (n4 > 0) {
            double s4[16][4];
            for (int k = 0; k < 4; k++) {
                int src_k = (k < n4) ? k : 0;
                s4[0][k] = bu4[src_k];
                s4[1][k] = bv4[src_k];
                for (int p = 0; p < lpc; p++) s4[2 + p][k] = fn->code[p].val;
            }
            exec_avx2_cycle_fast(L, s4, lit);
            if (S_next) exec_seq_avx2_fast(fn, S_next, s4, seq_it);
            for (int k = 0; k < n4; k++) {
                double stk[128];
                for (int s = 0; s < L->stack_depth; s++) stk[s] = s4[s][k];
                uint8_t *dst = g->out_rgba + ((size_t)by4[k] * (size_t)g->w + (size_t)bx4[k]) * 4u;
                eval_epilogue_cached(fn, next_pc, stk, L->stack_depth, g->pal, dst);
            }
        }
        return;
    }
#endif
    for (int y = ty0; y < ty1; y++) {
        uint8_t *row = g->out_rgba + (size_t)y * (size_t)g->w * 4u;
        double py = (double)y + 0.5;
        double bx = m.c * py + m.e + m.a * 0.5;
        double by = m.d * py + m.f + m.b * 0.5;
        int x = tx0;
#if PGB_ARM64
        if (L && L->jit2_fn && (!S_next || S_next->jit2_fn) && fn->n_in == 2 && L->stack_depth == 2 + lpc) {
            for (; x + 1 < tx1; x += 2) {
                double u0 = bx + m.a * x,       v0 = by + m.b * x;
                double u1 = bx + m.a * (x + 1), v1 = by + m.b * (x + 1);
                if (u0 >= d0 && u0 <= d1 && v0 >= d2 && v0 <= d3 &&
                    u1 >= d0 && u1 <= d1 && v1 >= d2 && v1 <= d3) {
                    double s2[32];
                    s2[0] = pgb_clampd(u0, fn->domain[0], fn->domain[1]);
                    s2[1] = pgb_clampd(u1, fn->domain[0], fn->domain[1]);
                    s2[2] = pgb_clampd(v0, fn->domain[2], fn->domain[3]);
                    s2[3] = pgb_clampd(v1, fn->domain[2], fn->domain[3]);
                    for (int k = 0; k < lpc; k++) {
                        s2[(2 + k) * 2 + 0] = fn->code[k].val;
                        s2[(2 + k) * 2 + 1] = fn->code[k].val;
                    }
                    exec_jit2_cycle_fast(L, s2, lit);
                    if (S_next) exec_seq_jit2_fast(fn, S_next, s2, seq_it);
                    double stk0[128], stk1[128];
                    for (int s = 0; s < L->stack_depth; s++) { stk0[s] = s2[s * 2]; stk1[s] = s2[s * 2 + 1]; }
                    eval_epilogue_cached(fn, next_pc, stk0, L->stack_depth, g->pal, row + x * 4);
                    eval_epilogue_cached(fn, next_pc, stk1, L->stack_depth, g->pal, row + (x + 1) * 4);
                } else {
                    for (int lane = 0; lane < 2; lane++) {
                        double u = bx + m.a * (x + lane), v2 = by + m.b * (x + lane);
                        if (u >= d0 && u <= d1 && v2 >= d2 && v2 <= d3) {
                            double in[2] = { u, v2 }, rgb[4] = {0};
                            pgb_ps_eval_scalar(fn, in, rgb);
                            write_rgb_px(row + (x + lane) * 4, fn->n_out, rgb);
                        } else {
                            memset(row + (x + lane) * 4, 0, 4);
                        }
                    }
                }
            }
        }
#endif
        for (; x < tx1; x++) {
            double u = bx + m.a * (double)x;
            double v2 = by + m.b * (double)x;
            if (u >= d0 && u <= d1 && v2 >= d2 && v2 <= d3) {
                double in[2] = { u, v2 }, rgb[4] = {0};
                pgb_ps_eval_scalar(fn, in, rgb);
                write_rgb_px(row + x * 4, fn->n_out, rgb);
            } else {
                memset(row + x * 4, 0, 4);
            }
        }
    }
}

static void render_tile_adaptive(const ps_grid_ctx *g, const ps_rerolled_loop *L,
                                 const ps_seq_loop *S_next, int lpc, int next_pc,
                                 int64_t lit, int64_t seq_it,
                                 int tx0, int ty0, int tx1, int ty1) {
    int tw = tx1 - tx0, th = ty1 - ty0;
    if (tw <= 0 || th <= 0) return;
    int min_tile = S_next ? 2 : 4;
    if (tw >= min_tile && th >= min_tile) {
        if (eval_tile_interval_cert(g, L, S_next, lpc, next_pc, lit, seq_it, tx0, ty0, tx1, ty1))
            return;
        if (tw >= min_tile * 2 || th >= min_tile * 2) {
            int mx = tx0 + tw / 2, my = ty0 + th / 2;
            render_tile_adaptive(g, L, S_next, lpc, next_pc, lit, seq_it, tx0, ty0, mx,  my);
            render_tile_adaptive(g, L, S_next, lpc, next_pc, lit, seq_it, mx,  ty0, tx1, my);
            render_tile_adaptive(g, L, S_next, lpc, next_pc, lit, seq_it, tx0, my,  mx,  ty1);
            render_tile_adaptive(g, L, S_next, lpc, next_pc, lit, seq_it, mx,  my,  tx1, ty1);
            return;
        }
    }
    render_tile_pixels(g, L, S_next, lpc, next_pc, lit, seq_it, tx0, ty0, tx1, ty1);
}

static void ps_grid_row_task(int tile_idx, int wid, void *v) {
    (void)wid;
    ps_grid_ctx *g = (ps_grid_ctx *)v;
    const pgb_ps_func *fn = g->fn;
    int rows_per_task = g->rows_per_task;
    int y0 = tile_idx * rows_per_task;
    int y1 = y0 + rows_per_task;
    if (y1 > g->h) y1 = g->h;
    pgb_mat m = g->dev_to_dom;
    double d0 = g->d0, d1 = g->d1, d2 = g->d2, d3 = g->d3;

    /* Fast path for straight-line keyed modular recurrences (e.g. Feistel shaders) */
    if (fn->main_keyed_pc >= 0 && fn->n_in == 2 && g->w <= 65535 && g->h <= 65535) {
        int kpc = fn->main_keyed_pc;
        const ps_keyed_loop *K = &fn->keyed_loops[fn->code[kpc].loop_idx];
        double pd = (double)K->p;
        uint16_t px_x[2832], px_y[2832];
        int32_t xs[2832], ys[2832];
        int count = 0;
        for (int y = y0; y < y1; y++) {
            uint8_t *row = g->out_rgba + (size_t)y * (size_t)g->w * 4u;
            double py = (double)y + 0.5;
            double bx = m.c * py + m.e + m.a * 0.5;
            double by = m.d * py + m.f + m.b * 0.5;
            for (int x = 0; x < g->w; x++) {
                double u = bx + m.a * (double)x;
                double v2 = by + m.b * (double)x;
                if (!(u >= d0 && u <= d1 && v2 >= d2 && v2 <= d3)) {
                    memset(row + x * 4, 0, 4);
                    continue;
                }
                double stk[128];
                stk[0] = pgb_clampd(u, fn->domain[0], fn->domain[1]);
                stk[1] = pgb_clampd(v2, fn->domain[2], fn->domain[3]);
                int sp = eval_prefix_to_pc(fn, kpc, stk, 2);
                if (sp == 2 && stk[0] >= 0.0 && stk[0] < pd && stk[1] >= 0.0 && stk[1] < pd &&
                    trunc(stk[0]) == stk[0] && trunc(stk[1]) == stk[1]) {
                    px_x[count] = (uint16_t)x;
                    px_y[count] = (uint16_t)y;
                    xs[count] = (int32_t)stk[0];
                    ys[count] = (int32_t)stk[1];
                    count++;
                    if (count == 2832) {
                        flush_keyed_strip(fn, K, kpc, g->out_rgba, g->w, px_x, px_y, xs, ys, count);
                        count = 0;
                    }
                } else {
                    double rgb[4] = { 0 };
                    eval_from_pc(fn, kpc, stk, sp, rgb);
                    write_rgb_px(row + x * 4, fn->n_out, rgb);
                }
            }
        }
        if (count > 0) {
            flush_keyed_strip(fn, K, kpc, g->out_rgba, g->w, px_x, px_y, xs, ys, count);
        }
        return;
    }

    int lpc = fn->main_loop_pc;
    const ps_rerolled_loop *L = (lpc >= 0) ? &fn->loops[fn->code[lpc].loop_idx] : NULL;
    int64_t lit = (lpc >= 0) ? fn->code[lpc].j1 : 0;

    if (L && fn->n_in == 2 && L->stack_depth == 2 + lpc && fn->epilogue_slot >= 0) {
        const ps_seq_loop *S_next = NULL;
        int64_t seq_it = 0;
        int next_pc = lpc + 1;
        if (lpc + 1 < fn->code_len && fn->code[lpc + 1].op == PS_REPEAT_SEQ) {
            const ps_seq_loop *cand = &fn->seqs[fn->code[lpc + 1].loop_idx];
            if (cand->stack_depth == L->stack_depth) {
                S_next = cand;
                seq_it = fn->code[lpc + 1].j1;
                next_pc = lpc + 2;
            }
        }
        for (int tx = 0; tx < g->w; tx += 16) {
            int tx1 = tx + 16;
            if (tx1 > g->w) tx1 = g->w;
            render_tile_adaptive(g, L, S_next, lpc, next_pc, lit, seq_it, tx, y0, tx1, y1);
        }
        return;
    }

    for (int y = y0; y < y1; y++) {
        uint8_t *row = g->out_rgba + (size_t)y * (size_t)g->w * 4u;
        double py = (double)y + 0.5;
        double bx = m.c * py + m.e + m.a * 0.5;
        double by = m.d * py + m.f + m.b * 0.5;
        int x = 0;

#if PGB_ARM64
        if (L && L->jit2_fn && fn->n_in == 2 && L->stack_depth == 2 + lpc) {
            const ps_seq_loop *S_next = NULL;
            int64_t seq_it = 0;
            int next_pc = lpc + 1;
            if (lpc + 1 < fn->code_len && fn->code[lpc + 1].op == PS_REPEAT_SEQ) {
                const ps_seq_loop *cand = &fn->seqs[fn->code[lpc + 1].loop_idx];
                if (cand->jit2_fn && cand->stack_depth == L->stack_depth) {
                    S_next = cand;
                    seq_it = fn->code[lpc + 1].j1;
                    next_pc = lpc + 2;
                }
            }
            for (; x + 1 < g->w; x += 2) {
                double u0 = bx + m.a * x,       v0 = by + m.b * x;
                double u1 = bx + m.a * (x + 1), v1 = by + m.b * (x + 1);
                if (u0 >= d0 && u0 <= d1 && v0 >= d2 && v0 <= d3 &&
                    u1 >= d0 && u1 <= d1 && v1 >= d2 && v1 <= d3) {
                    double s2[32];
                    s2[0] = pgb_clampd(u0, fn->domain[0], fn->domain[1]);
                    s2[1] = pgb_clampd(u1, fn->domain[0], fn->domain[1]);
                    s2[2] = pgb_clampd(v0, fn->domain[2], fn->domain[3]);
                    s2[3] = pgb_clampd(v1, fn->domain[2], fn->domain[3]);
                    for (int k = 0; k < lpc; k++) {
                        s2[(2 + k) * 2 + 0] = fn->code[k].val;
                        s2[(2 + k) * 2 + 1] = fn->code[k].val;
                    }
                    exec_jit2_cycle_fast(L, s2, lit);
                    if (S_next) exec_seq_jit2_fast(fn, S_next, s2, seq_it);
                    double stk0[128], stk1[128];
                    for (int s = 0; s < L->stack_depth; s++) { stk0[s] = s2[s * 2]; stk1[s] = s2[s * 2 + 1]; }
                    eval_epilogue_cached(fn, next_pc, stk0, L->stack_depth, g->pal, row + x * 4);
                    eval_epilogue_cached(fn, next_pc, stk1, L->stack_depth, g->pal, row + (x + 1) * 4);
                } else {
                    for (int lane = 0; lane < 2; lane++) {
                        double u = bx + m.a * (x + lane), v2 = by + m.b * (x + lane);
                        if (u >= d0 && u <= d1 && v2 >= d2 && v2 <= d3) {
                            double in[2] = { u, v2 }, rgb[4] = {0};
                            pgb_ps_eval_scalar(fn, in, rgb);
                            write_rgb_px(row + (x + lane) * 4, fn->n_out, rgb);
                        } else {
                            memset(row + (x + lane) * 4, 0, 4);
                        }
                    }
                }
            }
        }
#elif PGB_AVX2
        if (L && fn->n_in == 2 && L->stack_depth == 2 + lpc && L->n_nodes <= 64) {
            for (; x + 3 < g->w; x += 4) {
                bool all_in = true;
                double us[4], vs[4];
                for (int k = 0; k < 4; k++) {
                    us[k] = bx + m.a * (x + k);
                    vs[k] = by + m.b * (x + k);
                    if (!(us[k] >= d0 && us[k] <= d1 && vs[k] >= d2 && vs[k] <= d3)) all_in = false;
                }
                if (all_in) {
                    double s4[16][4];
                    for (int k = 0; k < 4; k++) {
                        s4[0][k] = pgb_clampd(us[k], fn->domain[0], fn->domain[1]);
                        s4[1][k] = pgb_clampd(vs[k], fn->domain[2], fn->domain[3]);
                        for (int p = 0; p < lpc; p++) s4[2 + p][k] = fn->code[p].val;
                    }
                    exec_avx2_cycle_fast(L, s4, lit);
                    for (int k = 0; k < 4; k++) {
                        double stk[128];
                        for (int s = 0; s < L->stack_depth; s++) stk[s] = s4[s][k];
                        eval_epilogue_cached(fn, lpc + 1, stk, L->stack_depth, g->pal, row + (x + k) * 4);
                    }
                } else {
                    for (int k = 0; k < 4; k++) {
                        if (us[k] >= d0 && us[k] <= d1 && vs[k] >= d2 && vs[k] <= d3) {
                            double in[2] = { us[k], vs[k] }, rgb[4] = {0};
                            pgb_ps_eval_scalar(fn, in, rgb);
                            write_rgb_px(row + (x + k) * 4, fn->n_out, rgb);
                        } else {
                            memset(row + (x + k) * 4, 0, 4);
                        }
                    }
                }
            }
        }
#endif

        for (; x < g->w; x++) {
            double u = bx + m.a * (double)x;
            double v2 = by + m.b * (double)x;
            if (u >= d0 && u <= d1 && v2 >= d2 && v2 <= d3) {
                double in[2] = { u, v2 }, rgb[4] = {0};
                pgb_ps_eval_scalar(fn, in, rgb);
                write_rgb_px(row + x * 4, fn->n_out, rgb);
            } else {
                memset(row + x * 4, 0, 4);
            }
        }
    }
}

/* ============================================================================
 * Column evaluator: any function without loops, whatever its shape
 *
 * The program becomes a list of values (SSA): the stack operators vanish, and both branches of a conditional are
 * computed and one is chosen. For each value it is known whether it is an integer, between which bounds, and how many
 * of its low bits are ever looked at; that says whether it fits in lanes of 16 or 32 bits or needs a double. Then each
 * operation runs over a strip of pixels at a time. The results are those of run_code, bit for bit.
 * ============================================================================ */
enum { COLS_STRIP = 1024, COLS_MAX_NODES = 1 << 23, COLS_MAX_SLOTS = 192, COLS_ALL = 64 };
typedef enum col_rep { REP_I16, REP_I32, REP_F64 } col_rep;
/* Besides the operators themselves. COL_WIDEN: the same value in another kind of lane */
enum { COL_CONST = 64, COL_INPUT, COL_SELECT, COL_WIDEN };

typedef struct col_node {
    uint8_t op, bits; /* bits: low ones that count */
    uint8_t rep;
    bool is_int;
    int32_t a, b, c;  /* c: for COL_SELECT, whether a (not 0) or b */
    double lo, hi;    /* a constant is lo */
} col_node;

typedef struct col_ins {
    uint8_t op, rep, from, imm; /* from: lanes of the operand of COL_WIDEN; imm: b is k */
    uint8_t d, a, b, c;
    double k, hi;
} col_ins;

struct ps_cols {
    col_ins *ins;
    size_t n;
    int slots, in_slot[2], out_slot[4], n_out;
    double out_k[4]; /* where out_slot is -1 */
};

typedef struct col_build { col_node *v; size_t n, cap; bool bad; } col_build;

static int32_t col_add(col_build *b, uint8_t op, int32_t x, int32_t y, int32_t z) {
    if (b->n == b->cap) {
        size_t cap = b->cap ? b->cap * 2u : 4096u;
        col_node *v = cap <= COLS_MAX_NODES ? (col_node *)realloc(b->v, cap * sizeof(col_node)) : NULL;
        if (!v) { b->bad = true; return 0; }
        b->v = v;
        b->cap = cap;
    }
    b->v[b->n] = (col_node){ op, 0, REP_F64, false, x, y, z, -INFINITY, INFINITY };
    return (int32_t)b->n++;
}

static int32_t col_const(col_build *b, double k) {
    int32_t i = col_add(b, COL_CONST, -1, -1, -1);
    if (b->bad) return 0;
    b->v[i].lo = b->v[i].hi = k;
    b->v[i].is_int = fabs(k) <= 9007199254740992.0 && trunc(k) == k && !(k == 0.0 && signbit(k));
    return i;
}

/* Bounds of an integer result; one that may not be exact is not taken for an integer */
static void col_int(col_node *n, double lo, double hi) {
    n->is_int = lo >= -9007199254740992.0 && hi <= 9007199254740992.0;
    n->lo = lo;
    n->hi = hi;
}

static double col_ones(double v) { /* all the bits up to the highest of v */
    double p = 1.0;
    while (p <= v) p *= 2.0;
    return p - 1.0;
}

static int32_t col_op(col_build *b, ps_op op, int32_t x, int32_t y) {
    if (b->bad) return 0;
    if (y >= 0 && b->v[x].op == COL_CONST && (op == PS_ADD || op == PS_MUL || op == PS_AND || op == PS_OR || op == PS_XOR || op == PS_EQ || op == PS_NE)) {
        const int32_t t = x; /* the constant, if any, is the second */
        x = y;
        y = t;
    }
    const col_node p = b->v[x], q = y >= 0 ? b->v[y] : p;
    if (p.op == COL_CONST && q.op == COL_CONST) { /* as run_code does it */
        ps_inst one = { op, 0.0, 0, 0, -1 };
        pgb_ps_func f;
        memset(&f, 0, sizeof(f));
        f.code = &one;
        double stk[PS_STACK] = { p.lo, q.lo };
        run_code(&f, 0, 1, stk, y >= 0 ? 2 : 1);
        return col_const(b, stk[0]);
    }
    int32_t i = col_add(b, (uint8_t)op, x, y, -1);
    if (b->bad) return 0;
    col_node *n = &b->v[i];
    const bool ints = p.is_int && q.is_int, pos = p.lo >= 0.0 && q.lo >= 0.0;
    const bool finite = isfinite(p.lo) && isfinite(p.hi);
    switch (op) {
    case PS_ADD: if (ints) col_int(n, p.lo + q.lo, p.hi + q.hi); break;
    case PS_SUB: if (ints) col_int(n, p.lo - q.hi, p.hi - q.lo); break;
    case PS_MUL:
        if (ints && (pos || (p.hi < 0.0 && q.hi < 0.0))) { /* else a zero could come out negative */
            const double r[4] = { p.lo * q.lo, p.lo * q.hi, p.hi * q.lo, p.hi * q.hi };
            col_int(n, fmin(fmin(r[0], r[1]), fmin(r[2], r[3])), fmax(fmax(r[0], r[1]), fmax(r[2], r[3])));
        }
        break;
    case PS_IDIV: if (ints && pos && q.lo > 0.0) col_int(n, floor(p.lo / q.hi), floor(p.hi / q.lo)); break;
    case PS_MOD:
        if (ints && pos && q.op == COL_CONST && q.lo > 0.0) {
            col_int(n, 0.0, fmin(p.hi, q.lo - 1.0));
            if (q.lo <= 2147483648.0 && col_ones(q.lo - 1.0) == q.lo - 1.0) { /* by a power of two: its low bits */
                const int32_t m = col_const(b, q.lo - 1.0);
                if (b->bad) return 0;
                b->v[i].op = PS_AND;
                b->v[i].b = m;
            }
        }
        break;
    case PS_NEG: if (p.is_int && (p.lo > 0.0 || p.hi < 0.0)) col_int(n, -p.hi, -p.lo); break;
    case PS_ABS: if (p.is_int) col_int(n, p.lo >= 0.0 ? p.lo : 0.0, fmax(fabs(p.lo), fabs(p.hi))); break;
    case PS_CVI: case PS_TRUNC: case PS_FLOOR:
        if (finite && p.lo >= 0.0) col_int(n, floor(p.lo), floor(p.hi));
        break;
    case PS_ROUND: if (finite && p.lo >= 0.0) col_int(n, floor(p.lo + 0.5), floor(p.hi + 0.5)); break;
    case PS_EQ: case PS_NE: case PS_GT: case PS_GE: case PS_LT: case PS_LE: case PS_NOT: col_int(n, 0.0, 1.0); break;
    case PS_AND: if (ints && (p.lo >= 0.0 || q.lo >= 0.0)) col_int(n, 0.0, pos ? fmin(p.hi, q.hi) : p.lo >= 0.0 ? p.hi : q.hi); break;
    case PS_OR: case PS_XOR: if (ints && pos) col_int(n, 0.0, col_ones(fmax(p.hi, q.hi))); break;
    default: break;
    }
    if (p.is_int && (op == PS_CVI || op == PS_CVR || op == PS_TRUNC || op == PS_FLOOR || op == PS_CEIL)) return x;
    return i;
}

static int32_t col_select(col_build *b, int32_t c, int32_t x, int32_t y) {
    if (x == y || b->bad) return x;
    int32_t i = col_add(b, COL_SELECT, x, y, c);
    if (b->bad) return 0;
    const col_node *p = &b->v[x], *q = &b->v[y];
    if (p->is_int && q->is_int) col_int(&b->v[i], fmin(p->lo, q->lo), fmax(p->hi, q->hi));
    return i;
}

/* Follows code[pc..stop) on a stack of values; -1 if it cannot be told what it does */
static int col_run(col_build *b, const pgb_ps_func *fn, int pc, int stop, int32_t *stk, int sp, int depth) {
    const ps_inst *code = fn->code;
    if (depth > 32) return -1;
    for (; pc < stop && !b->bad; pc++) {
        const ps_inst *ins = &code[pc];
        if (sp < ps_needs(ins->op) || sp >= PS_STACK - 1) return -1;
        switch (ins->op) {
        case PS_NOP: if (ins->j1 > 0) return -1; break;
        case PS_PUSH: stk[sp++] = col_const(b, ins->val); break;
        case PS_DUP: stk[sp] = stk[sp - 1]; sp++; break;
        case PS_POP: sp--; break;
        case PS_EXCH: { int32_t t = stk[sp - 1]; stk[sp - 1] = stk[sp - 2]; stk[sp - 2] = t; } break;
        case PS_INDEX: case PS_COPY: case PS_ROLL: {
            double k[2] = { 0.0, 0.0 };
            const int n_k = ins->op == PS_ROLL ? 2 : 1;
            for (int i = 0; i < n_k; i++) {
                const col_node *v = &b->v[stk[--sp]];
                if (v->op != COL_CONST || fabs(v->lo) > 1e6) return -1;
                k[i] = v->lo;
            }
            if (ins->op == PS_INDEX) {
                if (k[0] < 0.0 || k[0] >= sp) return -1;
                stk[sp] = stk[sp - 1 - (int)k[0]];
                sp++;
            } else if (ins->op == PS_COPY) {
                const int n = (int)k[0];
                if (k[0] < 0.0 || n > sp || sp + n >= PS_STACK) return -1;
                memcpy(stk + sp, stk + sp - n, (size_t)n * sizeof(*stk));
                sp += n;
            } else {
                int j = (int)k[0], n = (int)k[1];
                if (n < 0 || n > sp) return -1;
                if (n == 0) break;
                j %= n;
                if (j < 0) j += n;
                int32_t t[PS_STACK];
                for (int i = 0; i < n; i++) t[(i + j) % n] = stk[sp - n + i];
                memcpy(stk + sp - n, t, (size_t)n * sizeof(*stk));
            }
            break;
        }
        case PS_IF: case PS_IFELSE: {
            /* if: the body ends at j1. ifelse: the first body ends in a jump over the second, that starts at j1 */
            const int32_t cond = stk[--sp];
            const int to = ins->j1;
            if (to <= pc || to > stop) return -1;
            int body = to, end = to;
            if (ins->op == PS_IFELSE) {
                if (code[to - 1].op != PS_NOP || code[to - 1].j1 < to || code[to - 1].j1 > stop) return -1;
                body = to - 1;
                end = code[to - 1].j1;
            }
            int32_t x[PS_STACK], y[PS_STACK];
            memcpy(x, stk, (size_t)sp * sizeof(*stk));
            memcpy(y, stk, (size_t)sp * sizeof(*stk));
            const int nx = col_run(b, fn, pc + 1, body, x, sp, depth + 1), ny = col_run(b, fn, to, end, y, sp, depth + 1);
            if (nx < 0 || nx != ny || b->bad) return -1;
            const col_node *cv = &b->v[cond];
            const bool known = cv->op == COL_CONST;
            const bool yes = known && cv->lo != 0.0;
            for (int i = 0; i < nx; i++) stk[i] = known ? (yes ? x[i] : y[i]) : col_select(b, cond, x[i], y[i]);
            sp = nx;
            pc = end - 1;
            break;
        }
        case PS_REPEAT_LOOP: case PS_REPEAT_SEQ: return -1;
        case PS_KEYED_MOD_LOOP: {
            const ps_keyed_loop *K = &fn->keyed_loops[ins->loop_idx];
            if (sp < 2) return -1;
            const int32_t p = col_const(b, (double)K->p);
            for (int r = 0; r < K->n_rounds && !b->bad; r++) {
                const int32_t x = stk[sp - 2], y = stk[sp - 1];
                const col_node *vx = &b->v[x], *vy = &b->v[y];
                if (!vx->is_int || !vy->is_int || vx->lo < 0.0 || vy->lo < 0.0 || vx->hi >= (double)K->p || vy->hi >= (double)K->p) return -1;
                int32_t t = x;
                if (K->quad_q[r]) t = col_op(b, PS_ADD, t, col_op(b, PS_MUL, col_op(b, PS_MUL, y, y), col_const(b, K->quad_q[r])));
                if (K->lin_c[r]) t = col_op(b, PS_ADD, t, col_op(b, PS_MUL, y, col_const(b, K->lin_c[r])));
                t = col_op(b, PS_ADD, t, col_const(b, (double)K->keys[r]));
                stk[sp - 2] = y;
                stk[sp - 1] = col_op(b, PS_MOD, t, p);
            }
            break;
        }
        default:
            if (ps_needs(ins->op) == 2) {
                stk[sp - 2] = col_op(b, ins->op, stk[sp - 2], stk[sp - 1]);
                sp--;
            } else {
                stk[sp - 1] = col_op(b, ins->op, stk[sp - 1], -1);
            }
        }
    }
    return b->bad ? -1 : sp;
}

/* Operators whose low bits depend on the same low bits of the operands alone */
static inline bool col_is_ring(uint8_t op) {
    return op == PS_ADD || op == PS_SUB || op == PS_MUL || op == PS_NEG || op == PS_AND || op == PS_OR || op == PS_XOR || op == COL_SELECT;
}

static inline void col_want(col_node *v, int32_t i, int bits) {
    if (i >= 0 && v[i].bits < bits) v[i].bits = (uint8_t)bits;
}

static col_rep col_fit(const col_node *n) {
    if (!n->is_int) return REP_F64;
    if (n->bits <= 16 || (n->lo >= 0.0 && n->hi <= 65535.0) || (n->lo >= -32768.0 && n->hi <= 32767.0)) return REP_I16;
    if (n->bits <= 32 || (n->lo >= -2147483648.0 && n->hi <= 2147483647.0)) return REP_I32;
    return REP_F64;
}

typedef struct col_emit {
    col_ins *ins;
    size_t n, cap;
    uint8_t free_slot[COLS_MAX_SLOTS];
    int n_free, slots;
    bool bad;
} col_emit;

static uint8_t col_slot(col_emit *e) {
    if (e->n_free > 0) return e->free_slot[--e->n_free];
    if (e->slots >= COLS_MAX_SLOTS) { e->bad = true; return 0; }
    return (uint8_t)e->slots++;
}

static void col_put(col_emit *e, col_ins i) {
    if (e->n == e->cap) {
        size_t cap = e->cap ? e->cap * 2u : 4096u;
        col_ins *v = (col_ins *)realloc(e->ins, cap * sizeof(col_ins));
        if (!v) { e->bad = true; return; }
        e->ins = v;
        e->cap = cap;
    }
    e->ins[e->n++] = i;
}

static void ps_cols_free(struct ps_cols *c) {
    if (c) free(c->ins);
    free(c);
}

static struct ps_cols *ps_cols_build(const pgb_ps_func *fn) {
    if (fn->n_in != 2 || fn->n_out < 1 || fn->n_out > 4) return NULL;
    col_build b = { NULL, 0, 0, false };
    struct ps_cols *out = NULL;
    int32_t stk[PS_STACK], *slot = NULL, *last = NULL;
    col_emit e;
    memset(&e, 0, sizeof(e));
    for (int i = 0; i < 2; i++) {
        stk[i] = col_add(&b, COL_INPUT, i, -1, -1);
        if (b.bad) goto done;
        b.v[stk[i]].lo = fn->domain[2 * i];
        b.v[stk[i]].hi = fn->domain[2 * i + 1];
    }
    const int sp = col_run(&b, fn, 0, fn->code_len, stk, 2, 0);
    if (sp < 0 || sp >= PS_STACK) goto done;
    const int base = sp > fn->n_out ? sp - fn->n_out : 0;

    /* What is looked at of each value, from the last to the first */
    const size_t n = b.n;
    col_node *v = b.v;
    for (int i = 0; i < fn->n_out && base + i < sp; i++) col_want(v, stk[base + i], COLS_ALL);
    for (size_t i = n; i-- > 0;) {
        col_node *q = &v[i];
        if (q->bits == 0 || q->op == COL_CONST || q->op == COL_INPUT) continue;
        int want = COLS_ALL;
        if (q->is_int && col_is_ring(q->op) && v[q->a].is_int && (q->b < 0 || v[q->b].is_int)) {
            want = q->bits;
            if (q->op == PS_AND && v[q->b].op == COL_CONST && v[q->b].lo >= 0.0 && v[q->b].lo < 4294967296.0) {
                const uint32_t m = (uint32_t)v[q->b].lo;
                const int len = m ? 32 - __builtin_clz(m) : 1;
                if (len < want) want = len;
            }
        }
        col_want(v, q->a, want);
        col_want(v, q->b, want);
        col_want(v, q->c, COLS_ALL);
    }
    /* A mask that only takes away bits nobody looks at does nothing: the value is its operand */
    last = (int32_t *)malloc(n * 2u * sizeof(int32_t));
    if (!last) goto done;
    slot = last + n;
    for (size_t i = 0; i < n; i++) {
        last[i] = -1;
        slot[i] = (int32_t)i; /* for now, the value it stands for */
    }
    for (size_t i = 0; i < n; i++) {
        col_node *q = &v[i];
        if (q->bits == 0) continue;
        if (q->a >= 0 && q->op != COL_INPUT) q->a = slot[q->a];
        if (q->b >= 0) q->b = slot[q->b];
        if (q->c >= 0) q->c = slot[q->c];
        if (q->op == PS_AND && q->is_int && q->bits <= 32 && v[q->b].op == COL_CONST && v[q->a].is_int && v[q->b].lo >= 0.0) {
            const uint64_t need = ((uint64_t)1 << q->bits) - 1u;
            if (((uint64_t)v[q->b].lo & need) == need && col_fit(&v[q->a]) <= REP_I32) { slot[i] = q->a; continue; }
        }
        q->rep = (uint8_t)col_fit(q);
        if (q->op == COL_INPUT || q->op == COL_CONST) continue;
        last[q->a] = (int32_t)i;
        if (q->b >= 0) last[q->b] = (int32_t)i;
        if (q->c >= 0) last[q->c] = (int32_t)i;
    }
    out = (struct ps_cols *)calloc(1, sizeof(*out));
    if (!out) goto done;
    out->n_out = fn->n_out;
    int32_t res[4];
    for (int i = 0; i < fn->n_out; i++) {
        res[i] = base + i < sp ? slot[stk[base + i]] : -1;
        if (res[i] >= 0) last[res[i]] = INT32_MAX;
    }
    out->in_slot[0] = out->in_slot[1] = -1;
    for (size_t i = 0; i < n && !e.bad; i++) {
        const col_node *q = &v[i];
        if (q->bits == 0 || slot[i] != (int32_t)i || q->op == COL_CONST) continue;
        slot[i] = -1;
        if (last[i] < 0) continue;
        if (q->op == COL_INPUT) {
            slot[i] = out->in_slot[q->a] = col_slot(&e);
            continue;
        }
        /* In which lanes it is worked out: those of the result if the operands may be cut, else the widest there is */
        const bool ring = q->is_int && col_is_ring(q->op) && v[q->a].is_int && (q->b < 0 || v[q->b].is_int);
        int rep = q->rep;
        if (!ring || rep == REP_F64) {
            rep = REP_I32;
            const int32_t in[2] = { q->a, q->b };
            for (int k = 0; k < 2; k++) {
                if (in[k] < 0) continue;
                const col_node *o = &v[in[k]];
                if (!o->is_int || o->lo < -2147483648.0 || o->hi > 2147483647.0) rep = REP_F64;
            }
            if (q->rep == REP_F64) rep = REP_F64;
            const bool in32 = (q->op >= PS_EQ && q->op <= PS_LE) || q->op == PS_ABS || q->op == PS_NOT || col_is_ring(q->op) ||
                              (q->op == PS_MOD && v[q->a].lo >= 0.0 && v[q->b].op == COL_CONST && v[q->b].lo > 0.0) ||
                              (q->op == PS_IDIV && v[q->a].lo >= 0.0 && v[q->b].op == COL_CONST && v[q->b].lo > 0.0);
            if (!in32) rep = REP_F64;
        }
        const int32_t in[3] = { q->a, q->b, q->c };
        int s[3] = { 0, 0, 0 }, tmp[3] = { -1, -1, -1 };
        col_ins ins = { q->op, (uint8_t)rep, 0, 0, 0, 0, 0, 0, 0.0, 0.0 };
        for (int k = 0; k < 3; k++) {
            if (in[k] < 0) continue;
            const col_node *o = &v[in[k]];
            const int need = k == 2 ? REP_I16 : rep; /* a condition is 0 or 1, or anything: then a double */
            if (o->op == COL_CONST && k == 1 && q->op != COL_SELECT) {
                ins.imm = 1;
                ins.k = o->lo;
                continue;
            }
            if (o->op != COL_CONST && (int)o->rep == need) { s[k] = slot[in[k]]; continue; }
            s[k] = tmp[k] = col_slot(&e);
            if (o->op == COL_CONST) {
                col_put(&e, (col_ins){ COL_CONST, (uint8_t)need, 0, 1, (uint8_t)s[k], 0, 0, 0, k == 2 ? (double)(o->lo != 0.0) : o->lo, 0.0 });
            } else {
                /* Lanes made wider keep the sign if the value may have one */
                col_put(&e, (col_ins){ COL_WIDEN, (uint8_t)need, o->rep, (uint8_t)(k == 2 ? 2 : o->lo < 0.0), (uint8_t)s[k],
                                       (uint8_t)slot[in[k]], 0, 0, 0.0, 0.0 });
            }
        }
        ins.a = (uint8_t)s[0]; ins.b = (uint8_t)s[1]; ins.c = (uint8_t)s[2];
        ins.hi = v[q->a].hi;
        ins.d = col_slot(&e); /* never where an operand is */
        col_put(&e, ins);
        for (int k = 0; k < 3; k++) if (tmp[k] >= 0 && e.n_free < COLS_MAX_SLOTS) e.free_slot[e.n_free++] = (uint8_t)tmp[k];
        for (int k = 0; k < 3; k++) {
            if (in[k] < 0 || v[in[k]].op == COL_CONST || last[in[k]] != (int32_t)i || slot[in[k]] < 0) continue;
            if ((k > 0 && in[k] == in[0]) || (k > 1 && in[k] == in[1])) continue;
            if (e.n_free < COLS_MAX_SLOTS) e.free_slot[e.n_free++] = (uint8_t)slot[in[k]];
        }
        if (rep != q->rep) {
            const uint8_t from = ins.d, to = col_slot(&e);
            col_put(&e, (col_ins){ COL_WIDEN, q->rep, (uint8_t)rep, q->lo < 0.0, to, from, 0, 0, 0.0, 0.0 });
            if (e.n_free < COLS_MAX_SLOTS) e.free_slot[e.n_free++] = from;
            ins.d = to;
        }
        slot[i] = ins.d;
    }
    for (int i = 0; i < fn->n_out && !e.bad; i++) {
        out->out_slot[i] = -1;
        if (res[i] < 0) continue;
        const col_node *q = &v[res[i]];
        if (q->op == COL_CONST) { out->out_k[i] = q->lo; continue; }
        if (q->rep == REP_F64) { out->out_slot[i] = slot[res[i]]; continue; }
        const uint8_t to = col_slot(&e);
        col_put(&e, (col_ins){ COL_WIDEN, REP_F64, q->rep, q->lo < 0.0, to, (uint8_t)slot[res[i]], 0, 0, 0.0, 0.0 });
        out->out_slot[i] = to;
    }
    out->ins = e.ins;
    out->n = e.n;
    out->slots = e.slots;
    e.ins = NULL;
    if (e.bad) { ps_cols_free(out); out = NULL; }
done:
    free(e.ins);
    free(last);
    free(b.v);
    return out;
}

#define COL_LOOP(expr) for (int i = 0; i < COLS_STRIP; i++) d[i] = (expr)
/* The two forms of an operator: with a column and with a constant */
#define COL_CASE(name, expr_v, expr_k) \
    case name: if (q->imm) { COL_LOOP(expr_k); } else { COL_LOOP(expr_v); } break

static void col_exec_i16(const col_ins *q, uint16_t *restrict d, const uint16_t *a, const uint16_t *b, const uint16_t *c) {
    const uint16_t k = q->imm ? (uint16_t)(int64_t)q->k : 0;
    switch (q->op) {
    COL_CASE(PS_ADD, (uint16_t)(a[i] + b[i]), (uint16_t)(a[i] + k));
    COL_CASE(PS_SUB, (uint16_t)(a[i] - b[i]), (uint16_t)(a[i] - k));
    COL_CASE(PS_MUL, (uint16_t)((uint32_t)a[i] * b[i]), (uint16_t)((uint32_t)a[i] * k));
    COL_CASE(PS_AND, (uint16_t)(a[i] & b[i]), (uint16_t)(a[i] & k));
    COL_CASE(PS_OR, (uint16_t)(a[i] | b[i]), (uint16_t)(a[i] | k));
    COL_CASE(PS_XOR, (uint16_t)(a[i] ^ b[i]), (uint16_t)(a[i] ^ k));
    case PS_NEG: COL_LOOP((uint16_t)(0u - a[i])); break;
    case COL_SELECT: COL_LOOP(c[i] ? a[i] : b[i]); break;
    case COL_CONST: COL_LOOP(k); break;
    default: break;
    }
}

static void col_exec_i32(const col_ins *q, int32_t *restrict d, const int32_t *a, const int32_t *b, const uint16_t *c) {
    const int32_t k = q->imm ? (int32_t)(uint32_t)(int64_t)q->k : 0;
    switch (q->op) {
    COL_CASE(PS_ADD, (int32_t)((uint32_t)a[i] + (uint32_t)b[i]), (int32_t)((uint32_t)a[i] + (uint32_t)k));
    COL_CASE(PS_SUB, (int32_t)((uint32_t)a[i] - (uint32_t)b[i]), (int32_t)((uint32_t)a[i] - (uint32_t)k));
    COL_CASE(PS_MUL, (int32_t)((uint32_t)a[i] * (uint32_t)b[i]), (int32_t)((uint32_t)a[i] * (uint32_t)k));
    COL_CASE(PS_AND, a[i] & b[i], a[i] & k);
    COL_CASE(PS_OR, a[i] | b[i], a[i] | k);
    COL_CASE(PS_XOR, a[i] ^ b[i], a[i] ^ k);
    COL_CASE(PS_EQ, a[i] == b[i], a[i] == k);
    COL_CASE(PS_NE, a[i] != b[i], a[i] != k);
    COL_CASE(PS_GT, a[i] > b[i], a[i] > k);
    COL_CASE(PS_GE, a[i] >= b[i], a[i] >= k);
    COL_CASE(PS_LT, a[i] < b[i], a[i] < k);
    COL_CASE(PS_LE, a[i] <= b[i], a[i] <= k);
    case PS_NOT: COL_LOOP(a[i] == 0); break;
    case PS_NEG: COL_LOOP((int32_t)(0u - (uint32_t)a[i])); break;
    case PS_ABS: COL_LOOP(a[i] < 0 ? (int32_t)(0u - (uint32_t)a[i]) : a[i]); break;
    case PS_IDIV: case PS_MOD: /* of what is not negative, by a constant */
        if (q->hi < 16777216.0 && q->k < 16777216.0) {
            const float inv = 1.0f / (float)k; /* the quotient is right, or one off */
            const bool mod = q->op == PS_MOD;
            for (int i = 0; i < COLS_STRIP; i++) {
                int32_t t = (int32_t)((float)a[i] * inv), r = a[i] - t * k;
                const int32_t under = r >> 31, over = ~((r - k) >> 31);
                d[i] = mod ? r + (under & k) - (over & k) : t + under - over;
            }
        } else {
            const double inv = 1.0 / (double)k;
            const bool mod = q->op == PS_MOD;
            for (int i = 0; i < COLS_STRIP; i++) {
                int32_t t = (int32_t)((double)a[i] * inv);
                int64_t r = (int64_t)a[i] - (int64_t)t * k;
                if (r < 0) { r += k; t--; } else if (r >= k) { r -= k; t++; }
                d[i] = mod ? (int32_t)r : t;
            }
        }
        break;
    case COL_SELECT: COL_LOOP(c[i] ? a[i] : b[i]); break;
    case COL_CONST: COL_LOOP(k); break;
    default: break;
    }
}

static void col_exec_f64(const col_ins *q, double *restrict d, const double *a, const double *b, const uint16_t *c) {
    const double k = q->k;
    switch (q->op) {
    COL_CASE(PS_ADD, a[i] + b[i], a[i] + k);
    COL_CASE(PS_SUB, a[i] - b[i], a[i] - k);
    COL_CASE(PS_MUL, a[i] * b[i], a[i] * k);
    COL_CASE(PS_DIV, a[i] / b[i], a[i] / k);
    COL_CASE(PS_EQ, a[i] == b[i] ? 1.0 : 0.0, a[i] == k ? 1.0 : 0.0);
    COL_CASE(PS_NE, a[i] != b[i] ? 1.0 : 0.0, a[i] != k ? 1.0 : 0.0);
    COL_CASE(PS_GT, a[i] > b[i] ? 1.0 : 0.0, a[i] > k ? 1.0 : 0.0);
    COL_CASE(PS_GE, a[i] >= b[i] ? 1.0 : 0.0, a[i] >= k ? 1.0 : 0.0);
    COL_CASE(PS_LT, a[i] < b[i] ? 1.0 : 0.0, a[i] < k ? 1.0 : 0.0);
    COL_CASE(PS_LE, a[i] <= b[i] ? 1.0 : 0.0, a[i] <= k ? 1.0 : 0.0);
    case PS_NOT: COL_LOOP(a[i] == 0.0 ? 1.0 : 0.0); break;
    case PS_NEG: COL_LOOP(-a[i]); break;
    case PS_ABS: COL_LOOP(fabs(a[i])); break;
    case PS_SQRT: COL_LOOP(sqrt(a[i])); break;
    case PS_FLOOR: COL_LOOP(floor(a[i])); break;
    case PS_CEIL: COL_LOOP(ceil(a[i])); break;
    case PS_CVI: case PS_TRUNC: COL_LOOP(trunc(a[i])); break;
    case PS_ROUND: COL_LOOP(floor(a[i] + 0.5)); break;
    case PS_CVR: COL_LOOP(a[i]); break;
    case COL_SELECT: COL_LOOP(c[i] ? a[i] : b[i]); break;
    case COL_CONST: COL_LOOP(k); break;
    default: { /* the rest, one by one, as run_code does */
        ps_inst one = { (ps_op)q->op, 0.0, 0, 0, -1 };
        pgb_ps_func f;
        memset(&f, 0, sizeof(f));
        f.code = &one;
        const int n = ps_needs(one.op);
        double stk[PS_STACK];
        for (int i = 0; i < COLS_STRIP; i++) {
            stk[0] = a[i];
            stk[1] = q->imm ? k : n == 2 ? b[i] : 0.0;
            run_code(&f, 0, 1, stk, n);
            d[i] = stk[0];
        }
    }
    }
}

static void col_widen(const col_ins *q, void *dst, const void *src) {
    if (q->imm == 2) { /* whether it is not 0 */
        uint16_t *restrict d = (uint16_t *)dst;
        if (q->from == REP_I32) { const int32_t *a = (const int32_t *)src; COL_LOOP(a[i] != 0); }
        else if (q->from == REP_F64) { const double *a = (const double *)src; COL_LOOP(a[i] != 0.0); }
        else { const uint16_t *a = (const uint16_t *)src; COL_LOOP(a[i]); }
        return;
    }
    const bool sign = q->imm != 0;
    if (q->rep == REP_I16) {
        uint16_t *restrict d = (uint16_t *)dst;
        if (q->from == REP_I32) { const int32_t *a = (const int32_t *)src; COL_LOOP((uint16_t)a[i]); }
        else { const double *a = (const double *)src; COL_LOOP((uint16_t)(int64_t)a[i]); }
    } else if (q->rep == REP_I32) {
        int32_t *restrict d = (int32_t *)dst;
        if (q->from == REP_I16) {
            const uint16_t *a = (const uint16_t *)src;
            if (sign) COL_LOOP((int16_t)a[i]); else COL_LOOP(a[i]);
        } else { const double *a = (const double *)src; COL_LOOP((int32_t)(uint32_t)(int64_t)a[i]); }
    } else {
        double *restrict d = (double *)dst;
        if (q->from == REP_I16) {
            const uint16_t *a = (const uint16_t *)src;
            if (sign) COL_LOOP((int16_t)a[i]); else COL_LOOP(a[i]);
        } else { const int32_t *a = (const int32_t *)src; COL_LOOP(a[i]); }
    }
}

/* `mem`: slots of COLS_STRIP doubles; the inputs are in theirs */
static void ps_cols_run(const struct ps_cols *c, double *mem) {
#define SLOT(k) (void *)(mem + (size_t)(k) * COLS_STRIP)
    for (size_t i = 0; i < c->n; i++) {
        const col_ins *q = &c->ins[i];
        if (q->op == COL_WIDEN) col_widen(q, SLOT(q->d), SLOT(q->a));
        else if (q->rep == REP_I16) col_exec_i16(q, SLOT(q->d), SLOT(q->a), SLOT(q->b), SLOT(q->c));
        else if (q->rep == REP_I32) col_exec_i32(q, SLOT(q->d), SLOT(q->a), SLOT(q->b), SLOT(q->c));
        else col_exec_f64(q, SLOT(q->d), SLOT(q->a), SLOT(q->b), SLOT(q->c));
    }
}

/* One strip of the pixels in x, y: writes them */
static void ps_cols_flush(const ps_grid_ctx *g, double *mem, const uint32_t *at, int n) {
    const pgb_ps_func *fn = g->fn;
    const struct ps_cols *c = g->cols;
    for (int k = 0; k < 2; k++) {
        if (c->in_slot[k] < 0) continue;
        double *in = SLOT(c->in_slot[k]);
        for (int i = n; i < COLS_STRIP; i++) in[i] = in[0];
    }
    ps_cols_run(c, mem);
    for (int i = 0; i < n; i++) {
        double rgb[4] = { 0 };
        for (int k = 0; k < c->n_out; k++) {
            const double v = c->out_slot[k] < 0 ? c->out_k[k] : ((const double *)SLOT(c->out_slot[k]))[i];
            rgb[k] = pgb_clampd(v, fn->range[2 * k], fn->range[2 * k + 1]);
        }
        write_rgb_px(g->out_rgba + (size_t)at[i] * 4u, fn->n_out, rgb);
    }
}

static void ps_cols_task(int idx, int wid, void *v) {
    (void)wid;
    const ps_grid_ctx *g = (const ps_grid_ctx *)v;
    const pgb_ps_func *fn = g->fn;
    const struct ps_cols *c = g->cols;
    double *room = (double *)malloc(((size_t)c->slots * COLS_STRIP + 8u) * sizeof(double));
    if (!room) return;
    double *mem = (double *)(((uintptr_t)room + 63u) & ~(uintptr_t)63u);
    double *in[2] = { c->in_slot[0] < 0 ? NULL : (double *)SLOT(c->in_slot[0]), c->in_slot[1] < 0 ? NULL : (double *)SLOT(c->in_slot[1]) };
    uint32_t at[COLS_STRIP];
    int n = 0;
    const pgb_mat m = g->dev_to_dom;
    const int y0 = idx * g->rows_per_task, y1 = y0 + g->rows_per_task < g->h ? y0 + g->rows_per_task : g->h;
    for (int y = y0; y < y1; y++) {
        const double py = (double)y + 0.5, bx = m.c * py + m.e + m.a * 0.5, by = m.d * py + m.f + m.b * 0.5;
        for (int x = 0; x < g->w; x++) {
            const double u = bx + m.a * (double)x, w = by + m.b * (double)x;
            const uint32_t px = (uint32_t)y * (uint32_t)g->w + (uint32_t)x;
            if (!(u >= g->d0 && u <= g->d1 && w >= g->d2 && w <= g->d3)) {
                memset(g->out_rgba + (size_t)px * 4u, 0, 4);
                continue;
            }
            if (in[0]) in[0][n] = pgb_clampd(u, fn->domain[0], fn->domain[1]);
            if (in[1]) in[1][n] = pgb_clampd(w, fn->domain[2], fn->domain[3]);
            at[n++] = px;
            if (n == COLS_STRIP) { ps_cols_flush(g, mem, at, n); n = 0; }
        }
    }
    if (n > 0) ps_cols_flush(g, mem, at, n);
#undef SLOT
    free(room);
}

void pgb_ps_eval_grid_2d_rgb(const pgb_ps_func *fn,
                             double x0, double dx, double y0, double dy,
                             int w, int h, int nthreads,
                             uint8_t *out_rgba,
                             const double *clip_domain,
                             pgb_mat dev_to_dom, double page_scale_x, double page_scale_y) {
    (void)x0; (void)dx; (void)y0; (void)dy; (void)page_scale_x; (void)page_scale_y;
    ps_grid_ctx ctx;
    ctx.fn = fn; ctx.w = w; ctx.h = h; ctx.out_rgba = out_rgba;
    ctx.d0 = clip_domain ? clip_domain[0] : fn->domain[0];
    ctx.d1 = clip_domain ? clip_domain[1] : fn->domain[1];
    ctx.d2 = clip_domain ? clip_domain[2] : fn->domain[2];
    ctx.d3 = clip_domain ? clip_domain[3] : fn->domain[3];
    ctx.dev_to_dom = dev_to_dom;
    /* The kernels for the loops found, unless a good part of the program is out of them */
    const bool kept = fn->main_keyed_pc >= 0 ? fn->code_len - fn->main_keyed_pc < 128 : fn->main_loop_pc >= 0;
    struct ps_cols *cols = kept || (uint64_t)w * (uint64_t)h >= UINT32_MAX ? NULL : ps_cols_build(fn);
    if (cols) {
        ctx.cols = cols;
        ctx.pal = NULL;
        ctx.rows_per_task = 4;
        pgb_parallel_for((h + 3) / 4, nthreads, ps_cols_task, &ctx);
        ps_cols_free(cols);
        return;
    }
    ctx.cols = NULL;
    ctx.pal = (fn->epilogue_slot >= 0) ? (_Atomic uint32_t *)calloc(PS_PALETTE_MAX, sizeof(_Atomic uint32_t)) : NULL;
    int rows_per_task = (fn->main_keyed_pc >= 0) ? 2 : ((fn->main_loop_pc >= 0 && fn->epilogue_slot >= 0) ? 8 : 4);
    ctx.rows_per_task = rows_per_task;
    int ntasks = (h + rows_per_task - 1) / rows_per_task;
    if (fn->main_keyed_pc >= 0 && (nthreads <= 0 || nthreads >= pgb_num_cpus())) {
        /* Heterogeneous 8P+2E fine-grained dispatch (Astra Pass 2 §5): 2 rows = 2000 px = 17 x 118 (99.7% fill!) */
        pgb_parallel_for_all_cpus(ntasks, ps_grid_row_task, &ctx);
    } else {
        pgb_parallel_for(ntasks, nthreads, ps_grid_row_task, &ctx);
    }
    free(ctx.pal);
}
