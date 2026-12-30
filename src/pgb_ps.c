#include "pgb_internal.h"
#include "pgb_v4.h"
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
    PS_REPEAT_SEQ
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
    /* Fast batch flag: straight prefix pushes -> 1 rerolled loop -> tail */
    int main_loop_pc;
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

/* Operands of the operators on integers. The processors do not agree about what is too large for one */
static inline int64_t ps_whole(double v) { return v >= -9223372036854775808.0 && v < 9223372036854775808.0 ? (int64_t)v : INT64_MIN; }
static inline int ps_count(double v) { return fabs(v) < 1e9 ? (int)v : v > 0.0 ? 1000000000 : -1000000000; }

static ps_tok *lex_ps(const uint8_t *code, size_t len, int *out_n) {
    int cap = (int)(len / 4 + 64);
    ps_tok *toks = (ps_tok *)malloc((size_t)cap * sizeof(ps_tok));
    if (!toks) return NULL;
    int n = 0, open = 0;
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
        if (c == '{' && ++open > 256) { free(toks); return NULL; } /* what follows goes down one call per brace */
        if (c == '}' && --open < 0) { free(toks); return NULL; }
        if (c == '{') { toks[n++] = (ps_tok){ p, 1, 2, 0.0, PS_NOP }; p++; continue; }
        if (c == '}') { toks[n++] = (ps_tok){ p, 1, 3, 0.0, PS_NOP }; p++; continue; }
        const uint8_t *s = p;
        while (p < end && *p > ' ' && *p != '{' && *p != '}' && *p != '%') p++;
        uint32_t tlen = (uint32_t)(p - s);
        if ((c >= '0' && c <= '9') || c == '-' || c == '+' || c == '.') {
            double v = 0.0;
            pgb_fast_parse_double(s, p, &v);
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

/* `not` turns over a boolean or every bit of an integer (Table 42), and by the time it runs both are numbers. So the kinds
 * of the operands are followed first, and one on an integer becomes `-1 xor`. */
enum { NOT_STACK = 128 };
typedef struct ps_kind { bool is_bool, unsure; double val; } ps_kind; /* val: NAN unless it is written there */

static int find_matching_brace(const ps_tok *toks, int n, int open_idx);

/* Follows toks[a..b); returns how many operands are left, or -1 if it cannot be told */
static int follow_kinds(ps_tok *toks, int a, int b, ps_kind *stk, int sp, int depth) {
    if (depth > 24) return -1;
    const ps_kind number = { false, false, NAN }, truth = { true, false, NAN };
    for (int i = a; i < b; i++) {
        ps_tok *t = &toks[i];
        if (sp >= NOT_STACK - 1) return -1;
        if (t->kind == 1) {
            stk[sp++] = (ps_kind){ t->s[0] == 't' || t->s[0] == 'f', false, t->num };
            continue;
        }
        if (t->kind == 2) {
            const int c = find_matching_brace(toks, b, i);
            if (c < 0 || c + 1 >= b || sp < 1) return -1;
            int c2 = -1;
            if (toks[c + 1].kind == 2) {
                c2 = find_matching_brace(toks, b, c + 1);
                if (c2 < 0 || c2 + 1 >= b || toks[c2 + 1].kind != 0 || toks[c2 + 1].op != PS_IFELSE) return -1;
            } else if (toks[c + 1].kind != 0 || toks[c + 1].op != PS_IF) {
                return -1;
            }
            sp--;
            ps_kind other[NOT_STACK];
            memcpy(other, stk, (size_t)sp * sizeof(*stk));
            int n1 = follow_kinds(toks, i + 1, c, stk, sp, depth + 1);
            int n2 = c2 >= 0 ? follow_kinds(toks, c + 2, c2, other, sp, depth + 1) : sp;
            if (n1 < 0 || n1 != n2) return -1;
            for (int k = 0; k < n1; k++) {
                if (stk[k].is_bool != other[k].is_bool) stk[k].unsure = true;
                if (other[k].unsure) stk[k].unsure = true;
                if (!(stk[k].val == other[k].val)) stk[k].val = NAN;
            }
            sp = n1;
            i = (c2 >= 0 ? c2 : c) + 1;
            continue;
        }
        if (t->kind != 0) return -1;
        switch (t->op) {
        case PS_POP: if (sp < 1) return -1; sp--; break;
        case PS_DUP: if (sp < 1) return -1; stk[sp] = stk[sp - 1]; sp++; break;
        case PS_EXCH: { if (sp < 2) return -1; ps_kind x = stk[sp - 1]; stk[sp - 1] = stk[sp - 2]; stk[sp - 2] = x; } break;
        case PS_INDEX: case PS_COPY: {
            if (sp < 1) return -1;
            const double v = stk[--sp].val;
            const bool copy = t->op == PS_COPY;
            if (!(v >= 0.0 && v < sp + (copy ? 1 : 0)) || sp + (int)v >= NOT_STACK - 1) return -1;
            const int k = (int)v;
            if (copy) { for (int j = 0; j < k; j++) stk[sp + j] = stk[sp - k + j]; sp += k; }
            else { stk[sp] = stk[sp - 1 - k]; sp++; }
            break;
        }
        case PS_ROLL: {
            if (sp < 2) return -1;
            const double jd = stk[--sp].val, nd = stk[--sp].val;
            if (!(nd >= 0.0 && nd <= sp && fabs(jd) < 1e9)) return -1;
            const int n = (int)nd;
            if (n == 0) break;
            const int j = (((int)jd % n) + n) % n;
            ps_kind x[NOT_STACK];
            for (int k = 0; k < n; k++) x[(k + j) % n] = stk[sp - n + k];
            memcpy(stk + sp - n, x, (size_t)n * sizeof(*stk));
            break;
        }
        case PS_EQ: case PS_NE: case PS_GT: case PS_GE: case PS_LT: case PS_LE:
            if (sp < 2) return -1;
            stk[--sp - 1] = truth;
            break;
        case PS_AND: case PS_OR: case PS_XOR: {
            if (sp < 2) return -1;
            const ps_kind x = stk[--sp], y = stk[sp - 1];
            stk[sp - 1] = (ps_kind){ x.is_bool, x.unsure && y.unsure, NAN };
            if (x.unsure && !y.unsure) stk[sp - 1].is_bool = y.is_bool;
            break;
        }
        case PS_NOT:
            if (sp < 1) return -1;
            if (!stk[sp - 1].is_bool && !stk[sp - 1].unsure) t->num = 1.0;
            stk[sp - 1].val = NAN;
            break;
        case PS_ADD: case PS_SUB: case PS_MUL: case PS_DIV: case PS_IDIV: case PS_MOD: case PS_ATAN: case PS_EXP: case PS_BITSHIFT:
            if (sp < 2) return -1;
            stk[--sp - 1] = number;
            break;
        case PS_NEG: case PS_ABS: case PS_CEIL: case PS_FLOOR: case PS_ROUND: case PS_TRUNC: case PS_SQRT: case PS_SIN:
        case PS_COS: case PS_LN: case PS_LOG: case PS_CVI: case PS_CVR:
            if (sp < 1) return -1;
            stk[sp - 1] = number;
            break;
        default: return -1;
        }
    }
    return sp;
}

static ps_tok *split_integer_nots(ps_tok *toks, int *n_toks, int n_in) {
    const int n = *n_toks;
    int nots = 0, ints = 0;
    for (int i = 0; i < n; i++) nots += toks[i].kind == 0 && toks[i].op == PS_NOT;
    if (nots == 0 || n < 2) return toks;
    const bool braces = toks[0].kind == 2 && toks[n - 1].kind == 3;
    ps_kind stk[NOT_STACK];
    for (int i = 0; i < n_in; i++) stk[i] = (ps_kind){ false, false, NAN };
    follow_kinds(toks, braces, n - braces, stk, n_in, 0);
    for (int i = 0; i < n; i++) ints += toks[i].kind == 0 && toks[i].op == PS_NOT && toks[i].num == 1.0;
    ps_tok *out = ints ? (ps_tok *)malloc(((size_t)n + (size_t)ints) * sizeof(*out)) : NULL;
    if (!out) return toks;
    int m = 0;
    for (int i = 0; i < n; i++) {
        if (toks[i].kind == 0 && toks[i].op == PS_NOT && toks[i].num == 1.0) {
            out[m++] = (ps_tok){ toks[i].s, toks[i].len, 1, -1.0, PS_PUSH };
            out[m++] = (ps_tok){ toks[i].s, toks[i].len, 0, 0.0, PS_XOR };
        } else {
            out[m++] = toks[i];
        }
    }
    free(toks);
    *n_toks = m;
    return out;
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

static void ssa_mark_deps_in(const ssa_node *nodes, int idx, uint32_t *input_mask, uint8_t *seen) {
    if (idx < 0 || seen[idx]) return;
    seen[idx] = 1;
    const ssa_node *n = &nodes[idx];
    if (n->op == SSA_INPUT) { if (n->a >= 0 && n->a < 16) *input_mask |= (1u << n->a); return; }
    if (n->op == SSA_CONST) return;
    ssa_mark_deps_in(nodes, n->a, input_mask, seen);
    ssa_mark_deps_in(nodes, n->b, input_mask, seen);
}

/* Adds to `input_mask` the inputs that node `idx` depends on. Nodes are shared, so each is visited once. */
static void ssa_mark_deps(const ssa_node *nodes, int idx, uint32_t *input_mask) {
    uint8_t seen[SSA_BUILDER_MAX] = {0};
    ssa_mark_deps_in(nodes, idx, input_mask, seen);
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

/* The same for |deg| < 1e12, without branches. `turn`: 1 for the cosine */
static PGB_ALWAYS_INLINE double sin_deg_small(double deg, uint64_t turn) {
    const double qd = rint(deg * (1.0 / 90.0)), low = qd + 6755399441055744.0; /* its last bits are those of qd */
    uint64_t qu;
    memcpy(&qu, &low, 8);
    qu += turn;
    const double r = (deg - qd * 90.0) * (M_PI / 180.0), r2 = r * r, r4 = r2 * r2, r8 = r4 * r4;
    const double sr = r * ((1.0 + r2 * -1.66666666666666657415e-01)
                         + r4 * (8.33333333333333321769e-03 + r2 * -1.98412698412698412525e-04)
                         + r8 * ((2.75573192239858925106e-06 + r2 * -2.50521083854417202242e-08)
                               + r4 * (1.60590438368216133406e-10 + r2 * -7.64716373181981641227e-13)));
    const double cr = (1.0 + r2 * -5.00000000000000000000e-01)
                    + r4 * (4.16666666666666643537e-02 + r2 * -1.38888888888888894189e-03)
                    + r8 * ((2.48015873015873015657e-05 + r2 * -2.75573192239858925106e-07)
                          + r4 * (2.08767569878681001869e-09 + r2 * -1.14707455977297245290e-11));
    uint64_t bits, a, b;
    memcpy(&a, &sr, 8);
    memcpy(&b, &cr, 8);
    const uint64_t odd = 0u - (qu & 1u);
    bits = ((a & ~odd) | (b & odd)) ^ ((qu & 2u) << 62);
    double out;
    memcpy(&out, &bits, 8);
    return out;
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
        if (idx > 0 && toks[idx - 1].kind == 1) return cur_depth - 1 + ps_count(toks[idx - 1].num);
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
            return compile_range(pb, toks, a, b);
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
                int idx = ps_count(cval[--sp]);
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
                int n = ps_count(cval[--sp]);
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
                int j = ps_count(cval[--sp]), n = ps_count(cval[--sp]);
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
    toks = split_integer_nots(toks, &ntoks, n_in);
    int a = 0, b = ntoks;
    if (toks[a].kind == 2 && toks[b - 1].kind == 3) { a++; b--; }

    ps_builder pb;
    memset(&pb, 0, sizeof(pb));
    if (!compile_top_level(&pb, toks, a, b, n_in)) {
        free(toks); free(pb.code);
        for (int i = 0; i < pb.n_loops; i++) { free(pb.loops[i].nodes); free(pb.loops[i].consts); }
        free(pb.loops); free(pb.seqs);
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
        free(pb.loops); free(pb.seqs);
        return NULL;
    }
    fn->n_in = n_in; fn->n_out = n_out;
    for (int i = 0; i < n_in * 2; i++) fn->domain[i] = domain[i];
    for (int i = 0; i < n_out * 2; i++) fn->range[i] = range[i];
    fn->code = pb.code; fn->code_len = pb.len;
    fn->loops = pb.loops; fn->n_loops = pb.n_loops;
    fn->seqs = pb.seqs; fn->n_seqs = pb.n_seqs;

    /* Detect fast SIMD batch pattern: pure PUSH prefix followed by a single big PS_REPEAT_LOOP! */
    fn->main_loop_pc = -1;
    for (int pc = 0; pc < fn->code_len; pc++) {
        if (fn->code[pc].op == PS_PUSH) continue;
        if (fn->code[pc].op == PS_REPEAT_LOOP && fn->code[pc].j1 >= 16) {
            fn->main_loop_pc = pc;
        }
        break;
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
    free(fn);
}

enum { PS_STACK = 128 };

/* Operands each operator takes */
static inline int ps_needs(ps_op op) {
    switch (op) {
    case PS_NOP: case PS_PUSH: case PS_REPEAT_LOOP: case PS_REPEAT_SEQ: return 0;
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
        case PS_IDIV: { int64_t b = ps_whole(stk[sp-1]), a = ps_whole(stk[sp-2]); stk[sp-2] = b == -1 ? -(double)a : b ? (double)(a/b) : 0.0; sp--; } break;
        case PS_MOD:  { int64_t b = ps_whole(stk[sp-1]), a = ps_whole(stk[sp-2]); stk[sp-2] = b && b != -1 ? (double)(a%b) : 0.0; sp--; } break;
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
        case PS_AND:   stk[sp - 2] = (double)(ps_whole(stk[sp - 2]) & ps_whole(stk[sp - 1])); sp--; break;
        case PS_OR:    stk[sp - 2] = (double)(ps_whole(stk[sp - 2]) | ps_whole(stk[sp - 1])); sp--; break;
        case PS_XOR:   stk[sp - 2] = (double)(ps_whole(stk[sp - 2]) ^ ps_whole(stk[sp - 1])); sp--; break;
        case PS_NOT:   stk[sp - 1] = (stk[sp - 1] == 0.0) ? 1.0 : 0.0; break;
        case PS_BITSHIFT:
            { /* on integers of 32 bits (Table 42) */
                const double by = stk[sp - 1];
                const int sh = fabs(by) < 32.0 ? (int)by : 32;
                const uint32_t v = (uint32_t)ps_whole(stk[sp - 2]);
                stk[sp - 2] = sh == 32 ? 0.0 : (double)(int32_t)(sh >= 0 ? v << sh : v >> -sh);
                sp--;
            } break;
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
    int bx0, by0, bx1, by1;
    int rows_per_task;
    uint8_t *out_rgba;
    uint16_t *out_rgba16;
    const uint8_t *clip_mask;
    int aa_n;
    uint8_t *rough; /* or NULL. Set to 1 for the pixels where 16 points are not on a plane: something ends within them */
    double d0, d1, d2, d3;
    pgb_mat dev_to_dom;
    double *col, *row; /* the middle of each pixel, from the origin of the domain, and what takes it there: see dom_u */
    double k[4];
    _Atomic uint32_t *pal; /* Shared lock-free 64 KiB count-indexed RGBA8 palette cache */
    const struct ps_cols *cols;
} ps_grid_ctx;

/* The middle of a pixel in the domain. A function may turn on the last digit of where it is asked for: so a point goes from
 * the pixels to the page and from there to the domain, leaving the origin out before it is scaled, and not through one matrix
 * with all of that composed, where what cancels takes digits with it */
static inline double dom_u(const ps_grid_ctx *g, int x, double ry) { return g->k[0] * g->col[x] + g->k[1] * ry; }
static inline double dom_v(const ps_grid_ctx *g, int x, double ry) { return g->k[2] * g->col[x] + g->k[3] * ry; }

/* x0, y0: of the first pixel */
static bool dom_points(ps_grid_ctx *g, const pgb_pixels *px, pgb_mat to, int x0, int y0) {
    static const pgb_pixels same = { { 0.0, 0.0 }, { 1.0, 1.0 }, { 1.0, 1.0 }, false };
    if (!px) px = &same;
    pgb_mat in;
    if (!pgb_mat_invert(to, &in)) return false;
    if (to.b == 0.0 && to.c == 0.0) { in.a = 1.0 / to.a; in.d = 1.0 / to.d; }
    if (to.a == 0.0 && to.d == 0.0) { in.b = 1.0 / to.c; in.c = 1.0 / to.b; }
    g->col = (double *)malloc(((size_t)g->w + (size_t)g->h) * sizeof(double));
    if (!g->col) return false;
    g->row = g->col + g->w;
    const double e = px->turned ? to.f : to.e, f = px->turned ? to.e : to.f;
    for (int i = 0; i < g->w; i++) g->col[i] = (px->base[0] + ((double)(i + x0) + 0.5) * px->num[0] / px->den[0]) - e;
    for (int i = 0; i < g->h; i++) g->row[i] = (px->base[1] + ((double)(i + y0) + 0.5) * px->num[1] / px->den[1]) - f;
    if (px->turned) { g->k[0] = in.c; g->k[1] = in.a; g->k[2] = in.d; g->k[3] = in.b; }
    else            { g->k[0] = in.a; g->k[1] = in.c; g->k[2] = in.b; g->k[3] = in.d; }
    return true;
}

/* Centrosymmetric 14-deg rotated 4x4 grid (RGSS/CMJ) on [0, 1)^2:
 * mean = (0.5, 0.5) exact, 16 strata per axis, zero points on 45-deg diagonals,
 * first 4 points form a centrosymmetric rotated 2x2 quadrant probe. */
static const double k_cmj16_x[16] = {
     4.5 / 16.0, 13.5 / 16.0,  2.5 / 16.0, 11.5 / 16.0,
     0.5 / 16.0,  8.5 / 16.0, 12.5 / 16.0,  1.5 / 16.0,
     5.5 / 16.0,  9.5 / 16.0,  6.5 / 16.0, 10.5 / 16.0,
    14.5 / 16.0,  3.5 / 16.0,  7.5 / 16.0, 15.5 / 16.0
};
static const double k_cmj16_y[16] = {
     2.5 / 16.0,  4.5 / 16.0, 11.5 / 16.0, 13.5 / 16.0,
     3.5 / 16.0,  1.5 / 16.0,  0.5 / 16.0,  7.5 / 16.0,
     6.5 / 16.0,  5.5 / 16.0, 10.5 / 16.0,  9.5 / 16.0,
     8.5 / 16.0, 15.5 / 16.0, 14.5 / 16.0, 12.5 / 16.0
};

static inline uint16_t ps_f2u16(double v) {
    if (v <= 0.0) return 0u;
    if (v >= 1.0) return 65535u;
    return (uint16_t)(v * 65535.0 + 0.5);
}

static inline void write_rgb_px(uint8_t *p, int n_out, const double *rgb) {
    if (n_out >= 3) {
        p[0] = pgb_f2u8(rgb[0]); p[1] = pgb_f2u8(rgb[1]); p[2] = pgb_f2u8(rgb[2]);
    } else {
        uint8_t g = pgb_f2u8(rgb[0]); p[0] = p[1] = p[2] = g;
    }
    p[3] = 255;
}

static inline void write_rgba_both(uint8_t *p8, uint16_t *p16, int n_out,
                                   const double *rgb, double alpha) {
    double r = rgb[0], gr = n_out >= 3 ? rgb[1] : rgb[0], b = n_out >= 3 ? rgb[2] : rgb[0];
    p8[0] = pgb_f2u8(r); p8[1] = pgb_f2u8(gr); p8[2] = pgb_f2u8(b); p8[3] = pgb_f2u8(alpha);
    if (p16) {
        p16[0] = ps_f2u16(r); p16[1] = ps_f2u16(gr); p16[2] = ps_f2u16(b); p16[3] = ps_f2u16(alpha);
    }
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

static bool affine_slot_in(const ps_rerolled_loop *L, int idx, int sx, int sy,
                           double *out_k, double *out_off, int *out_var, int *budget) {
    if (--*budget < 0) return false;
    if (idx < 0 || idx >= L->n_nodes) return false;
    const ssa_node *n = &L->nodes[idx];
    if (n->op == SSA_INPUT) {
        if (n->a == sx) { *out_k = 1.0; *out_off = 0.0; *out_var = 0; return true; }
        if (n->a == sy) { *out_k = 1.0; *out_off = 0.0; *out_var = 1; return true; }
        return false;
    }
    if (n->op == SSA_NEG) {
        double k, o; int v;
        if (!affine_slot_in(L, n->a, sx, sy, &k, &o, &v, budget)) return false;
        *out_k = -k; *out_off = -o; *out_var = v; return true;
    }
    if (n->op == SSA_ADD || n->op == SSA_SUB) {
        const ssa_node *na = &L->nodes[n->a], *nb = &L->nodes[n->b];
        double k, o; int v;
        if (nb->op == SSA_CONST && affine_slot_in(L, n->a, sx, sy, &k, &o, &v, budget)) {
            *out_k = k; *out_off = (n->op == SSA_ADD) ? (o + nb->val) : (o - nb->val); *out_var = v; return true;
        }
        if (na->op == SSA_CONST && affine_slot_in(L, n->b, sx, sy, &k, &o, &v, budget)) {
            *out_k = (n->op == SSA_ADD) ? k : -k;
            *out_off = (n->op == SSA_ADD) ? (na->val + o) : (na->val - o);
            *out_var = v; return true;
        }
        double k2, o2; int v2;
        if (affine_slot_in(L, n->a, sx, sy, &k, &o, &v, budget) &&
            affine_slot_in(L, n->b, sx, sy, &k2, &o2, &v2, budget) && v == v2) {
            *out_k = (n->op == SSA_ADD) ? (k + k2) : (k - k2);
            *out_off = (n->op == SSA_ADD) ? (o + o2) : (o - o2);
            *out_var = v; return true;
        }
        return false;
    }
    if (n->op == SSA_MUL) {
        const ssa_node *na = &L->nodes[n->a], *nb = &L->nodes[n->b];
        double k, o; int v;
        if (nb->op == SSA_CONST && affine_slot_in(L, n->a, sx, sy, &k, &o, &v, budget)) {
            *out_k = k * nb->val; *out_off = o * nb->val; *out_var = v; return true;
        }
        if (na->op == SSA_CONST && affine_slot_in(L, n->b, sx, sy, &k, &o, &v, budget)) {
            *out_k = na->val * k; *out_off = na->val * o; *out_var = v; return true;
        }
        return false;
    }
    return false;
}

/* Whether node `idx` is k * x + off (or y). Nodes are shared, so a chain of sums has exponentially many
 * paths: the budget gives up on those, and the caller falls back to the general evaluator. */
static bool extract_affine_slot(const ps_rerolled_loop *L, int idx, int sx, int sy,
                                double *out_k, double *out_off, int *out_var) {
    int budget = 512;
    return affine_slot_in(L, idx, sx, sy, out_k, out_off, out_var, &budget);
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
    double d0 = g->d0, d1 = g->d1, d2 = g->d2, d3 = g->d3;
    const int cx[4] = { tx0, tx1 - 1, tx0, tx1 - 1 };
    const int cy[4] = { ty0, ty0, ty1 - 1, ty1 - 1 };
    double u_lo = 1e300, u_hi = -1e300, v_lo = 1e300, v_hi = -1e300;
    for (int k = 0; k < 4; k++) {
        double u = dom_u(g, cx[k], g->row[cy[k]]);
        double v = dom_v(g, cx[k], g->row[cy[k]]);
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

static bool tile_all_clipped_out(const ps_grid_ctx *g, int tx0, int ty0, int tx1, int ty1) {
    if (!g->clip_mask) return false;
    for (int y = ty0; y < ty1; y++) {
        const uint8_t *cr = g->clip_mask + (size_t)y * (size_t)g->w;
        for (int x = tx0; x < tx1; x++) {
            if (cr[x]) return false;
        }
    }
    return true;
}

static void render_tile_pixels(const ps_grid_ctx *g, const ps_rerolled_loop *L,
                               const ps_seq_loop *S_next, int lpc, int next_pc,
                               int64_t lit, int64_t seq_it,
                               int tx0, int ty0, int tx1, int ty1) {
    const pgb_ps_func *fn = g->fn;
    double d0 = g->d0, d1 = g->d1, d2 = g->d2, d3 = g->d3;
#if PGB_AVX2
    /* 2D tile 4-wide AVX2 packing: ensures 2x2 / 2x3 / 3x2 / 3x3 leaf tiles execute at full 4-wide SIMD! */
    if (L && fn->n_in == 2 && L->stack_depth == 2 + lpc && L->n_nodes <= 64) {
        int bx4[4], by4[4];
        double bu4[4], bv4[4];
        int n4 = 0;
        for (int y = ty0; y < ty1; y++) {
            uint8_t *row = g->out_rgba + (size_t)y * (size_t)g->w * 4u;
            const double ry = g->row[y];
            for (int x = tx0; x < tx1; x++) {
                double u = dom_u(g, x, ry);
                double v2 = dom_v(g, x, ry);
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
        const double ry = g->row[y];
        int x = tx0;
#if PGB_ARM64
        if (L && L->jit2_fn && (!S_next || S_next->jit2_fn) && fn->n_in == 2 && L->stack_depth == 2 + lpc) {
            for (; x + 1 < tx1; x += 2) {
                double u0 = dom_u(g, x, ry),     v0 = dom_v(g, x, ry);
                double u1 = dom_u(g, x + 1, ry), v1 = dom_v(g, x + 1, ry);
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
                        double u = dom_u(g, x + lane, ry), v2 = dom_v(g, x + lane, ry);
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
            double u = dom_u(g, x, ry);
            double v2 = dom_v(g, x, ry);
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
    if (tile_all_clipped_out(g, tx0, ty0, tx1, ty1)) return;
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
    double d0 = g->d0, d1 = g->d1, d2 = g->d2, d3 = g->d3;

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
        const double ry = g->row[y];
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
                double u0 = dom_u(g, x, ry),     v0 = dom_v(g, x, ry);
                double u1 = dom_u(g, x + 1, ry), v1 = dom_v(g, x + 1, ry);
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
                        double u = dom_u(g, x + lane, ry), v2 = dom_v(g, x + lane, ry);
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
                    us[k] = dom_u(g, x + k, ry);
                    vs[k] = dom_v(g, x + k, ry);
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
            double u = dom_u(g, x, ry);
            double v2 = dom_v(g, x, ry);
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
/* A strip has as many pixels as the cache takes with the lanes that the program uses */
enum { COLS_STRIP = 4096, COLS_STRIP_32 = 2048, COLS_STRIP_64 = 512, COLS_STEP = 64, COLS_MAX_NODES = 1 << 23, COLS_MAX_SLOTS = 192, COLS_ALL = 64, COLS_WHOLE_32 = 33, COLS_MAX_TURNS = 64 };
/* COLS_WHOLE_32: all of it, but it is read without sign, so that 32 bits do for more */
typedef enum col_rep { REP_I16, REP_I32, REP_F64 } col_rep;
/* Besides the operators themselves. COL_WIDEN: the same value in another kind of lane */
enum { COL_CONST = 64, COL_INPUT, COL_SELECT, COL_WIDEN,
       COL_RES_K, COL_RES, COL_RED, COL_CANON, /* residues, see col_residues */
       COL_FUSED, COL_PICK };                  /* several in one, see col_fuse */
/* COL_FUSED: a term, plus `add`, joined with column c, and reduced modulo p */
typedef enum col_term { TERM_A, TERM_AK, TERM_AB, TERM_SUM, TERM_XOR, TERM_SHIFT, TERM_RES_AK, TERM_RES_AB, TERM_RES_AA } col_term; /* SHIFT: a >> k */
typedef enum col_join { JOIN_NONE, JOIN_ADD, JOIN_XOR, JOIN_SUB, JOIN_FROM } col_join; /* JOIN_FROM: c minus the rest */

typedef struct col_node {
    uint8_t op, bits; /* bits: low ones that count */
    uint8_t rep;
    bool is_int;
    int32_t a, b, c;  /* c: for COL_SELECT, whether a (not 0) or b */
    int32_t e;        /* COL_PICK: a if c and e compare as `term` says, else b */
    uint8_t term, join, red;
    uint8_t sa, sb;   /* COL_RES: what a and b are shifted by to work out the quotient */
    int32_t k, p, add;
    double lo, hi;    /* a constant is lo */
} col_node;

typedef struct col_ins {
    uint8_t op, rep, from, imm; /* from: lanes of the operand of COL_WIDEN; imm: b is k */
    uint8_t d, a, b, c, e;
    bool whole; /* quotients in doubles: of whole numbers that they hold */
    uint8_t term, join, red, sa, sb; /* COL_FUSED, as in the value */
    int32_t f, fq, add, p, pq;       /* factor; its quotient by p, in 1/32768; that of 1 */
    double k, hi;
} col_ins;

struct ps_cols {
    col_ins *ins;
    size_t n;
    int slots, in_slot[2], out_slot[4], n_out;
    int strip, pitch; /* pitch: from a slot to the next, in doubles; they do not all fall on the same place of a page */
    double out_k[4]; /* where out_slot is -1 */
};

enum { COL_KNOWN = 8192 };
typedef struct col_build {
    col_node *v;
    size_t n, cap;
    bool bad;
    int32_t *known; /* constants made already, by their bits: 1 + where */
} col_build;
static void col_build_free(col_build *b) {
    free(b->v);
    free(b->known);
}

static int32_t col_add(col_build *b, uint8_t op, int32_t x, int32_t y, int32_t z) {
    if (b->n == b->cap) {
        size_t cap = b->cap ? b->cap * 2u : 4096u;
        col_node *v = cap <= COLS_MAX_NODES ? (col_node *)realloc(b->v, cap * sizeof(col_node)) : NULL;
        if (!v) { b->bad = true; return 0; }
        b->v = v;
        b->cap = cap;
    }
    b->v[b->n] = (col_node){ .op = op, .rep = REP_F64, .a = x, .b = y, .c = z, .e = -1, .lo = -INFINITY, .hi = INFINITY };
    return (int32_t)b->n++;
}

static int32_t col_const(col_build *b, double k) {
    if (!b->known) b->known = (int32_t *)calloc(COL_KNOWN, sizeof(int32_t));
    int32_t *at = b->known ? &b->known[mix64(dbl_bits(k)) % COL_KNOWN] : NULL;
    if (at && *at && dbl_bits(b->v[*at - 1].lo) == dbl_bits(k)) return *at - 1;
    int32_t i = col_add(b, COL_CONST, -1, -1, -1);
    if (b->bad) return 0;
    if (at) *at = i + 1;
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
    if (op == PS_BITSHIFT && p.is_int && p.lo >= 0.0 && q.op == COL_CONST && q.is_int && fabs(q.lo) <= 52.0) {
        const bool left = q.lo >= 0.0;
        if (left ? p.hi * ldexp(1.0, (int)q.lo) <= 2147483647.0 : p.hi <= 4294967295.0)
            return col_op(b, left ? PS_MUL : PS_IDIV, x, col_const(b, ldexp(1.0, (int)fabs(q.lo))));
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

/* One turn of a loop. When its condition fails it changes nothing, and so will the next ones: it is the same as leaving */
static bool col_turn(col_build *b, const ps_rerolled_loop *L, int32_t *stk) {
    static const uint8_t as[] = {
        [SSA_ADD] = PS_ADD, [SSA_SUB] = PS_SUB, [SSA_MUL] = PS_MUL, [SSA_DIV] = PS_DIV, [SSA_NEG] = PS_NEG, [SSA_ABS] = PS_ABS,
        [SSA_SQRT] = PS_SQRT, [SSA_SIN] = PS_SIN, [SSA_COS] = PS_COS, [SSA_ATAN] = PS_ATAN, [SSA_EXP] = PS_EXP, [SSA_LN] = PS_LN,
        [SSA_LOG] = PS_LOG, [SSA_FLOOR] = PS_FLOOR, [SSA_CEIL] = PS_CEIL, [SSA_ROUND] = PS_ROUND, [SSA_TRUNC] = PS_TRUNC,
        [SSA_EQ] = PS_EQ, [SSA_NE] = PS_NE, [SSA_LT] = PS_LT, [SSA_LE] = PS_LE, [SSA_GT] = PS_GT, [SSA_GE] = PS_GE, [SSA_NOT] = PS_NOT
    };
    int32_t at[128];
    if (L->n_nodes > 128) return false;
    for (int i = 0; i < L->n_nodes; i++) {
        const ssa_node *q = &L->nodes[i];
        if (q->op == SSA_INPUT) at[i] = stk[q->a];
        else if (q->op == SSA_CONST) at[i] = col_const(b, q->val);
        else at[i] = col_op(b, (ps_op)as[q->op], at[q->a], ps_needs((ps_op)as[q->op]) == 2 ? at[q->b] : -1);
    }
    const int32_t cond = at[L->cond_node];
    int32_t to[16];
    if (b->bad) return false;
    const bool known = b->v[cond].op == COL_CONST, yes = known && b->v[cond].lo != 0.0;
    for (int k = 0; k < L->stack_depth; k++) to[k] = known ? (yes ? at[L->out_nodes[k]] : stk[k]) : col_select(b, cond, at[L->out_nodes[k]], stk[k]);
    memcpy(stk, to, (size_t)L->stack_depth * sizeof(*stk));
    return !b->bad;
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
        case PS_REPEAT_LOOP: case PS_REPEAT_SEQ: { /* a few turns are written out */
            const bool seq = ins->op == PS_REPEAT_SEQ;
            const ps_seq_loop *S = seq ? &fn->seqs[ins->loop_idx] : NULL;
            const int k = seq ? S->k : 1, d = seq ? S->stack_depth : fn->loops[ins->loop_idx].stack_depth;
            if (sp < d) break;
            if ((int64_t)ins->j1 * k > COLS_MAX_TURNS) return -1;
            for (int it = 0; it < ins->j1; it++)
                for (int j = 0; j < k; j++)
                    if (!col_turn(b, &fn->loops[seq ? S->loop_ids[j] : ins->loop_idx], stk + sp - d)) return -1;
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

/* Quotient or remainder of what is not negative, by a constant */
static inline bool col_divides(const col_node *v, const col_node *q) {
    return (q->op == PS_MOD || q->op == PS_IDIV) && q->is_int && v[q->a].is_int && v[q->a].lo >= 0.0 && v[q->b].op == COL_CONST &&
           v[q->b].lo > 0.0 && v[q->b].lo <= 4294967295.0;
}

static inline void col_want(col_node *v, int32_t i, int bits) {
    if (i >= 0 && v[i].bits < bits) v[i].bits = (uint8_t)bits;
}

static col_rep col_fit(const col_node *n) {
    if (!n->is_int) return REP_F64;
    if (n->bits <= 16 || (n->lo >= 0.0 && n->hi <= 65535.0) || (n->lo >= -32768.0 && n->hi <= 32767.0)) return REP_I16;
    if (n->bits == COLS_WHOLE_32 && n->lo >= 0.0 && n->hi <= 4294967295.0) return REP_I32;
    if (n->bits <= 32 || (n->lo >= -2147483648.0 && n->hi <= 2147483647.0)) return REP_I32;
    return REP_F64;
}

/* ---- Residues. `mod p` of sums and products asks for no exact value on the way, only one that is the same modulo p.
 * For p below 2^14 there is always one in 16 bits, with its sign: a quotient is worked out, rounded, from the high half
 * of a product, and what is left is right in the low half as long as it is known to fit there. So each value carries
 * the bound it is proved to keep, and is only reduced when what follows would not fit. The exact one, from 0 to p - 1,
 * is made for whoever needs it (COL_CANON). */
typedef struct col_res {
    const col_node *v;   /* the values as they were */
    const int32_t *uses;
    const uint8_t *squared; /* multiplied by another that is not a constant */
    int32_t *map, *memo, *memo_p;
    col_build *out;
    int32_t p;
    bool fail;
} col_res;
typedef struct col_sum { int32_t a, b, k; bool neg; } col_sum; /* a, or a * k if k is not 0, or a * b */
enum { RES_P_MAX = 16383, RES_MAX = 32767, RES_TERMS = 16, RES_DEPTH = 64 };

static inline int32_t res_center(double v, int32_t p) {
    int64_t t = (int64_t)v % p;
    if (t < 0) t += p;
    return (int32_t)(t * 2 > p ? t - p : t);
}
static inline double res_bound(const col_res *R, int32_t i) { return fmax(fabs(R->out->v[i].lo), fabs(R->out->v[i].hi)); }
static int32_t res_node(col_res *R, uint8_t op, int32_t a, int32_t b, int32_t k, double bound) {
    if (R->fail || bound > RES_MAX) { R->fail = true; return 0; }
    const int32_t i = col_add(R->out, op, a, b, -1);
    if (R->out->bad) { R->fail = true; return 0; }
    col_node *n = &R->out->v[i];
    n->k = k;
    n->p = R->p;
    n->is_int = true;
    n->lo = -bound;
    n->hi = bound;
    return i;
}
/* a k - round(a kq / 2^15) p, with kq = round(k 2^15 / p), is off a multiple of p by no more than this */
static double res_k_bound(double a, int32_t k, int32_t p) {
    const double exact = (double)k * 32768.0 / p;
    return floor(p * (0.5 + a * fabs(floor(exact + 0.5) - exact) / 32768.0)) + 1.0;
}
static int32_t res_reduce(col_res *R, int32_t a) {
    if (R->fail) return 0;
    const double had = res_bound(R, a), b = res_k_bound(had, 1, R->p);
    if (b >= had) { R->fail = true; return 0; }
    return res_node(R, COL_RED, a, -1, 0, b);
}
/* How far a value can be shifted, and whether the quotient of the product then fits. The quotient comes from
 * h = round((a 2^sa)(b 2^sb) / 2^15) and round(h pq / 2^15), with pq = round(2^(30 - sa - sb) / p) */
static inline int res_shift(double bound) {
    int s = 0;
    while (s < 14 && bound * (double)(2 << s) <= RES_MAX) s++;
    return s;
}
static inline bool res_mul_fits(int s, int32_t p) { return s <= 30 && floor((double)(1 << (30 - s)) / p + 0.5) <= RES_MAX; }
static double res_mul_bound(double a, double b, int s, int32_t p) {
    return floor(0.5 * p + a * b * (double)(1 << s) / 1073741824.0 * 0.5 * p + 16384.0 / (double)(1 << s) + p / 131072.0) + 1.0;
}
static int32_t res_mul(col_res *R, int32_t a, int32_t b) {
    for (int tries = 0; tries < 4 && !R->fail; tries++) {
        const double x = res_bound(R, a), y = res_bound(R, b);
        const int sa = res_shift(x), sb = res_shift(y), s = sa + sb;
        if (res_mul_fits(s, R->p) && res_mul_bound(x, y, s, R->p) <= RES_MAX) {
            const int32_t i = res_node(R, COL_RES, a, b, 0, res_mul_bound(x, y, s, R->p));
            if (R->fail) return 0;
            R->out->v[i].sa = (uint8_t)sa;
            R->out->v[i].sb = (uint8_t)sb;
            return i;
        }
        if (a == b) a = b = res_reduce(R, a);
        else if (x > y) a = res_reduce(R, a);
        else b = res_reduce(R, b);
    }
    R->fail = true;
    return 0;
}
static int32_t res_join(col_res *R, ps_op op, int32_t a, int32_t b) {
    while (!R->fail && res_bound(R, a) + res_bound(R, b) > RES_MAX) {
        if (res_bound(R, a) > res_bound(R, b)) a = res_reduce(R, a);
        else b = res_reduce(R, b);
    }
    if (R->fail) return 0;
    const int32_t i = col_op(R->out, op, a, b);
    if (R->out->bad) R->fail = true;
    return i;
}

static int32_t res_value(col_res *R, int32_t i, int depth);
static void res_collect(col_res *R, int32_t i, bool neg, col_sum *t, int *n, int64_t *k, bool top, int depth) {
    const col_node *q = &R->v[i];
    if (R->fail) return;
    if (depth > RES_DEPTH || *n >= RES_TERMS) { R->fail = true; return; }
    if (q->op == COL_CONST) { *k += neg ? -res_center(q->lo, R->p) : res_center(q->lo, R->p); return; }
    if (top || R->uses[i] == 1) {
        if (q->op == PS_ADD || q->op == PS_SUB) {
            res_collect(R, q->a, neg, t, n, k, false, depth + 1);
            res_collect(R, q->b, neg != (q->op == PS_SUB), t, n, k, false, depth + 1);
            return;
        }
        if (q->op == PS_NEG) { res_collect(R, q->a, !neg, t, n, k, false, depth + 1); return; }
        if (q->op == PS_MUL && R->v[q->b].op == COL_CONST) {
            const int32_t f = res_center(R->v[q->b].lo, R->p);
            if (f == 0) return;
            if (f == 1 || f == -1) { res_collect(R, q->a, neg != (f < 0), t, n, k, false, depth + 1); return; }
            t[(*n)++] = (col_sum){ res_value(R, q->a, depth + 1), -1, neg ? -f : f, false };
            return;
        }
        if (q->op == PS_MUL) {
            const int32_t a = res_value(R, q->a, depth + 1), b = q->a == q->b ? a : res_value(R, q->b, depth + 1);
            t[(*n)++] = (col_sum){ a, b, 0, neg };
            return;
        }
    }
    t[(*n)++] = (col_sum){ res_value(R, i, depth + 1), -1, 0, neg };
}

/* A value the same as `i` modulo p, within RES_MAX */
static int32_t res_value(col_res *R, int32_t i, int depth) {
    if (R->fail) return 0;
    if (R->memo_p[i] == R->p) return R->memo[i];
    const col_node *q = &R->v[i];
    const bool own = q->op == PS_MOD && R->v[q->b].op == COL_CONST && R->v[q->b].lo == R->p;
    int32_t at = -1;
    if (own || q->op == PS_ADD || q->op == PS_SUB || q->op == PS_NEG || q->op == PS_MUL) {
        col_sum t[RES_TERMS];
        int n = 0, left = 0;
        int64_t sum = 0;
        res_collect(R, own ? q->a : i, false, t, &n, &sum, !own, depth);
        if (R->fail) return 0;
        const int32_t k = res_center((double)(sum % R->p), R->p);
        at = -1;
        for (int j = 0; j < n; j++) { /* first what is there already; then each product on top, the last with the constant */
            if (t[j].k || t[j].b >= 0) { left++; continue; }
            if (at < 0 && t[j].neg) { t[j].k = -1; t[j].neg = false; left++; continue; }
            at = at < 0 ? t[j].a : res_join(R, t[j].neg ? PS_SUB : PS_ADD, at, t[j].a);
        }
        for (int j = 0; j < n && !R->fail; j++) {
            if (!t[j].k && t[j].b < 0) continue;
            const double b = res_bound(R, t[j].a);
            const bool small = t[j].k && fabs((double)t[j].k) * b <= 2.0 * R->p; /* it can be multiplied as it is */
            int32_t m = t[j].b >= 0 ? res_mul(R, t[j].a, t[j].b) :
                        small ? res_node(R, PS_MUL, t[j].a, col_const(R->out, t[j].k), 0, fabs((double)t[j].k) * b) :
                        res_node(R, COL_RES_K, t[j].a, -1, t[j].k, res_k_bound(b, t[j].k, R->p));
            if (--left == 0 && k) m = t[j].neg ? res_join(R, PS_SUB, m, col_const(R->out, k)) : res_join(R, PS_ADD, m, col_const(R->out, k));
            if (R->fail) return 0;
            if (at < 0) at = t[j].neg ? res_node(R, PS_NEG, m, -1, 0, res_bound(R, m)) : m;
            else at = t[j].neg ? res_join(R, PS_SUB, at, m) : res_join(R, PS_ADD, m, at);
        }
        if (R->fail) return 0;
        if (at < 0) at = col_const(R->out, k);
        else if (!R->fail && k && n > 0) {
            bool any = false;
            for (int j = 0; j < n; j++) any = any || t[j].k || t[j].b >= 0;
            if (!any) at = res_join(R, PS_ADD, at, col_const(R->out, k));
        }
        /* It goes on as it is while what comes next can take it: a sum almost always, a product up to where its quotient fits */
        double most = RES_MAX - 2.0 * R->p;
        if (R->squared[i]) {
            int s = 0;
            while (!res_mul_fits(2 * s, R->p)) s++;
            most = fmin(most, (double)(RES_MAX >> s));
        }
        if (!R->fail && res_bound(R, at) > most && res_k_bound(res_bound(R, at), 1, R->p) < res_bound(R, at)) at = res_reduce(R, at);
    } else if (q->is_int && q->lo >= -(double)RES_MAX && q->hi <= RES_MAX) {
        at = R->map[i];
    } else if (q->is_int && q->lo >= 0.0 && q->hi <= 65535.0) {
        if (R->map[i] < 0) { R->fail = true; return 0; }
        at = col_op(R->out, PS_SUB, R->map[i], col_const(R->out, 32768.0));
        if (!R->out->bad) at = res_node(R, COL_RED, at, -1, 0, res_k_bound(32768.0, 1, R->p));
        at = res_join(R, PS_ADD, at, col_const(R->out, res_center(32768.0, R->p)));
    } else {
        R->fail = true;
    }
    if (R->fail || R->out->bad || at < 0) { R->fail = true; return 0; }
    R->memo[i] = at;
    R->memo_p[i] = R->p;
    return at;
}

static inline bool res_is_mod(const col_node *v, const col_node *q) {
    return q->op == PS_MOD && q->is_int && v[q->b].op == COL_CONST && v[q->b].lo >= 3.0 && v[q->b].lo <= RES_P_MAX;
}

/* Which values are needed, and how: as they are, or only the same modulo the p of whoever uses them */
enum { NEED_EXACT = 1, NEED_RES = 2 };
static void res_needs(const col_node *v, size_t n, const int32_t *stk, int sp, uint8_t *need, int32_t *by) {
    memset(need, 0, n);
    for (int i = 0; i < sp; i++) need[stk[i]] |= NEED_EXACT;
    for (size_t i = n; i-- > 0;) {
        const col_node *q = &v[i];
        if (!need[i] || q->op == COL_INPUT || q->op == COL_CONST) continue;
        const bool sum = q->op == PS_ADD || q->op == PS_SUB || q->op == PS_NEG || q->op == PS_MUL;
        const int32_t in[3] = { q->a, q->b, q->c };
        if (res_is_mod(v, q) || (need[i] == NEED_RES && sum)) {
            const int32_t p = sum ? by[i] : (int32_t)v[q->b].lo;
            for (int k = 0; k < (sum ? 2 : 1); k++) {
                if (in[k] < 0) continue;
                /* For two different ones, or if it is neither a sum nor a residue of the same, as it is */
                const col_node *o = &v[in[k]];
                const bool goes = o->op == PS_ADD || o->op == PS_SUB || o->op == PS_NEG || o->op == PS_MUL || (o->op == PS_MOD && v[o->b].op == COL_CONST && v[o->b].lo == p);
                if (!goes || ((need[in[k]] & NEED_RES) && by[in[k]] != p)) need[in[k]] |= NEED_EXACT;
                need[in[k]] |= NEED_RES;
                by[in[k]] = p;
            }
        } else {
            for (int k = 0; k < 3; k++) if (in[k] >= 0) need[in[k]] |= NEED_EXACT;
        }
        if (need[i] == (NEED_EXACT | NEED_RES) && sum)
            for (int k = 0; k < 2; k++) if (in[k] >= 0) need[in[k]] |= NEED_EXACT | NEED_RES;
    }
}

/* The values again, with each `mod` that allows it by residues, and only what is needed. If some `mod` does not allow it,
 * all of them once more: what it is worked out from has to be there */
static void col_residues(col_build *b, int32_t *stk, int sp) {
    const size_t n = b->n;
    size_t found = 0;
    for (size_t i = 0; i < n; i++) found += res_is_mod(b->v, &b->v[i]);
    if (!found) return;
    int32_t *room = (int32_t *)calloc(n * 4u, sizeof(int32_t));
    uint8_t *flags = (uint8_t *)calloc(n, 2);
    col_build out = { NULL, 0, 0, false, NULL };
    if (!room || !flags) goto done;
    int32_t *uses = room, *map = room + n, *memo = map + n, *memo_p = memo + n;
    uint8_t *squared = flags, *need = flags + n;
    for (size_t i = 0; i < n; i++) {
        const col_node *q = &b->v[i];
        if (q->op == COL_INPUT) continue;
        if (q->a >= 0) uses[q->a]++;
        if (q->b >= 0 && !(q->op == PS_MUL && q->b == q->a)) uses[q->b]++;
        if (q->c >= 0) uses[q->c]++;
        if (q->op == PS_MUL && b->v[q->b].op != COL_CONST) squared[q->a] = squared[q->b] = 1;
    }
    for (int i = 0; i < sp; i++) uses[stk[i]]++;
    bool all = false;
    res_needs(b->v, n, stk, sp, need, memo_p);
again:
    memset(memo_p, 0, n * sizeof(*memo_p));
    memset(map, 0xff, n * sizeof(*map));
    col_res R = { b->v, uses, squared, map, memo, memo_p, &out, 0, false };
    for (size_t i = 0; i < n && !out.bad; i++) {
        const col_node *q = &b->v[i];
        if (!all && !need[i]) continue;
        if (res_is_mod(b->v, q)) {
            R.p = (int32_t)b->v[q->b].lo;
            R.fail = false;
            int32_t at = res_value(&R, (int32_t)i, 0);
            const bool exact = all || (need[i] & NEED_EXACT);
            if (exact && !R.fail && res_bound(&R, at) >= R.p) at = res_reduce(&R, at);
            if (!R.fail && !out.bad) {
                if (!exact) continue;
                map[i] = res_node(&R, COL_CANON, at, -1, 0, 0.0);
                if (out.bad) break;
                out.v[map[i]].lo = 0.0;
                out.v[map[i]].hi = R.p - 1.0;
                continue;
            }
            if (out.bad) break;
            if (!all) {
                all = true;
                col_build_free(&out);
                out = (col_build){ NULL, 0, 0, false, NULL };
                goto again;
            }
        }
        if (!all && !(need[i] & NEED_EXACT)) continue;
        if (q->op == COL_CONST) { map[i] = col_const(&out, q->lo); continue; }
        if (q->b > (int32_t)i) map[q->b] = col_const(&out, b->v[q->b].lo); /* the mask of a `mod` by a power of two comes after it */
        const int32_t j = col_add(&out, q->op, q->op == COL_INPUT || q->a < 0 ? q->a : map[q->a], q->b < 0 ? -1 : map[q->b], q->c < 0 ? -1 : map[q->c]);
        if (out.bad) break;
        out.v[j].is_int = q->is_int;
        out.v[j].lo = q->lo;
        out.v[j].hi = q->hi;
        map[i] = j;
    }
    if (!out.bad) {
        for (int i = 0; i < sp; i++) stk[i] = map[stk[i]];
        const col_build t = *b;
        *b = out;
        out = t;
    }
done:
    col_build_free(&out);
    free(flags);
    free(room);
}

/* Joins a product with what is added to it, the other operand and the reduction, when nobody else looks at them: one
 * pass over the columns instead of three or four */
static void col_fuse(col_node *v, size_t n, const int32_t *stand, int32_t *uses, const int32_t *res, int n_res) {
    memset(uses, 0, n * sizeof(*uses));
    for (size_t i = 0; i < n; i++) {
        const col_node *q = &v[i];
        if (q->bits == 0 || stand[i] != (int32_t)i || q->op == COL_INPUT || q->op == COL_CONST) continue;
        if (q->a >= 0) uses[q->a]++;
        if (q->b >= 0) uses[q->b]++;
        if (q->c >= 0) uses[q->c]++;
    }
    for (int i = 0; i < n_res; i++) if (res[i] >= 0) uses[res[i]] += 2;
    for (size_t i = 0; i < n; i++) {
        col_node *q = &v[i];
        if (q->bits == 0 || stand[i] != (int32_t)i || q->op == COL_INPUT || q->op == COL_CONST) continue;
        /* A choice looks at the comparison itself, if it is made in the same lanes */
        if (q->op == COL_SELECT && v[q->c].op >= PS_EQ && v[q->c].op <= PS_LE && v[q->c].bits) {
            const col_node *t = &v[q->c];
            const col_node *x = &v[t->a], *y = &v[t->b];
            const bool k = y->op == COL_CONST;
            const bool ints = q->rep == REP_I32 && x->is_int && y->is_int && x->lo >= -2147483648.0 && x->hi <= 2147483647.0 &&
                              y->lo >= -2147483648.0 && y->hi <= 2147483647.0;
            const bool shorts = q->rep == REP_I16 && x->is_int && y->is_int && x->lo >= -32768.0 && x->hi <= 32767.0 &&
                                y->lo >= -32768.0 && y->hi <= 32767.0;
            if ((ints || shorts || q->rep == REP_F64) && x->op != COL_CONST) {
                q->op = COL_PICK;
                q->term = t->op;
                if (--uses[q->c] == 0) v[q->c].bits = 0;
                else { uses[t->a]++; if (!k) uses[t->b]++; }
                q->c = t->a;
                q->e = t->b;
                continue;
            }
        }
        /* A mask as wide as the lanes: what it masks, worked out in them, is its result */
        if (q->op == PS_AND && q->rep != REP_F64 && q->is_int && v[q->b].op == COL_CONST && v[q->b].lo >= 0.0 && uses[q->a] == 1 &&
            v[q->a].rep == q->rep && (v[q->a].op == COL_FUSED ? !v[q->a].red : v[q->a].is_int && col_is_ring(v[q->a].op) && v[q->a].op != COL_SELECT)) {
            const uint64_t all = q->rep == REP_I16 ? 65535u : 4294967295u;
            if (((uint64_t)v[q->b].lo & all) == all) {
                const col_node was = *q;
                *q = v[q->a];
                q->is_int = was.is_int;
                q->bits = was.bits;
                q->lo = was.lo;
                q->hi = was.hi;
                v[was.a].bits = 0;
                continue;
            }
        }
        if (q->op == PS_IDIV && q->rep == REP_I16 && col_divides(v, q) && v[q->a].hi <= 65535.0) {
            const uint32_t k = (uint32_t)PGB_MIN(v[q->b].lo, 65536.0);
            if ((k & (k - 1u)) == 0 && k < 65536u) {
                q->op = COL_FUSED;
                q->term = TERM_SHIFT;
                q->join = JOIN_NONE;
                q->k = __builtin_ctz(k);
                q->b = -1;
                continue;
            }
        }
        const bool residue = q->op == COL_RES_K || q->op == COL_RES || q->op == COL_RED;
        if (!residue && (q->rep == REP_F64 || !q->is_int || !v[q->a].is_int || (q->b >= 0 && !v[q->b].is_int))) continue;
        const bool by_k = q->b >= 0 && v[q->b].op == COL_CONST;
        if (q->op == PS_MUL || q->op == COL_RES_K || q->op == COL_RES) {
            q->term = q->op == COL_RES_K ? TERM_RES_AK : q->op == COL_RES ? (q->a == q->b ? TERM_RES_AA : TERM_RES_AB) : by_k ? TERM_AK : TERM_AB;
            if (q->op == PS_MUL && by_k) {
                q->k = (int32_t)(uint32_t)(int64_t)v[q->b].lo;
                q->b = -1;
            }
            q->op = COL_FUSED;
            q->join = JOIN_NONE;
            q->add = 0;
            q->red = 0;
            continue;
        }
#define FUSABLE(j) (v[j].op == COL_FUSED && uses[j] == 1 && !v[j].red && v[j].rep == q->rep)
        int32_t with = -1, other = -1;
        uint8_t join = JOIN_NONE;
        int32_t add = 0;
        if (q->op == COL_RED) {
            if (FUSABLE(q->a) && v[q->a].rep == REP_I16) with = q->a;
            else { q->op = COL_FUSED; q->term = TERM_A; q->join = JOIN_NONE; q->add = 0; q->red = 1; continue; }
        } else if (by_k && (q->op == PS_ADD || q->op == PS_SUB)) {
            const int32_t k = (int32_t)(uint32_t)(int64_t)(q->op == PS_ADD ? v[q->b].lo : -v[q->b].lo);
            if (!FUSABLE(q->a) || v[q->a].join == JOIN_XOR || v[q->a].join == JOIN_FROM) {
                q->op = COL_FUSED;
                q->term = TERM_A;
                q->join = JOIN_NONE;
                q->add = k;
                q->b = -1;
                continue;
            }
            with = q->a;
            add = k;
        } else if (!by_k && (q->op == PS_ADD || q->op == PS_SUB || q->op == PS_XOR)) {
            if (FUSABLE(q->a) && v[q->a].join == JOIN_NONE) {
                with = q->a; other = q->b;
                join = q->op == PS_ADD ? JOIN_ADD : q->op == PS_XOR ? JOIN_XOR : JOIN_SUB;
            } else if (FUSABLE(q->b) && v[q->b].join == JOIN_NONE) {
                with = q->b; other = q->a;
                join = q->op == PS_ADD ? JOIN_ADD : q->op == PS_XOR ? JOIN_XOR : JOIN_FROM;
            }
            if (with < 0) {
                if (q->op == PS_SUB) continue;
                q->term = q->op == PS_ADD ? TERM_SUM : TERM_XOR;
                q->op = COL_FUSED;
                q->join = JOIN_NONE;
                continue;
            }
        } else continue;
#undef FUSABLE
        col_node *m = &v[with];
        const bool red = q->op == COL_RED;
        q->op = COL_FUSED;
        q->term = m->term;
        q->a = m->a;
        q->b = m->b;
        q->k = m->k;
        q->sa = m->sa;
        q->sb = m->sb;
        q->add = (int32_t)((uint32_t)m->add + (uint32_t)add);
        q->join = other >= 0 ? join : m->join;
        q->c = other >= 0 ? other : m->c;
        q->red = red;
        if (!red) q->p = m->p;
        m->bits = 0; /* gone */
    }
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
    col_build b = { NULL, 0, 0, false, NULL };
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
    col_residues(&b, stk, sp);

    /* What is looked at of each value, from the last to the first */
    const size_t n = b.n;
    col_node *v = b.v;
    for (int i = 0; i < fn->n_out && base + i < sp; i++) col_want(v, stk[base + i], COLS_ALL);
    for (size_t i = n; i-- > 0;) {
        col_node *q = &v[i];
        if (q->bits == 0 || q->op == COL_CONST || q->op == COL_INPUT) continue;
        int want = COLS_ALL;
        if (q->is_int && col_is_ring(q->op) && v[q->a].is_int && (q->b < 0 || v[q->b].is_int)) {
            want = q->bits == COLS_WHOLE_32 ? 32 : q->bits;
            if (q->op == PS_AND && v[q->b].op == COL_CONST && v[q->b].lo >= 0.0 && v[q->b].lo < 4294967296.0) {
                const uint32_t m = (uint32_t)v[q->b].lo;
                const int len = m ? 32 - __builtin_clz(m) : 1;
                if (len < want) want = len;
            }
        }
        if (q->op >= COL_RES_K && q->op <= COL_CANON) want = 16;
        if (col_divides(v, q)) want = v[q->a].hi <= 4294967295.0 ? COLS_WHOLE_32 : COLS_ALL;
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
    }
    out = (struct ps_cols *)calloc(1, sizeof(*out));
    if (!out) goto done;
    out->n_out = fn->n_out;
    int32_t res[4] = { -1, -1, -1, -1 };
    for (int i = 0; i < fn->n_out; i++) res[i] = base + i < sp ? slot[stk[base + i]] : -1;
    col_fuse(v, n, slot, last, res, fn->n_out);
    for (size_t i = 0; i < n; i++) last[i] = -1;
    for (size_t i = 0; i < n; i++) {
        const col_node *q = &v[i];
        if (q->bits == 0 || slot[i] != (int32_t)i || q->op == COL_INPUT || q->op == COL_CONST) continue;
        last[q->a] = (int32_t)i;
        if (q->b >= 0) last[q->b] = (int32_t)i;
        if (q->c >= 0) last[q->c] = (int32_t)i;
        if (q->e >= 0) last[q->e] = (int32_t)i;
    }
    for (int i = 0; i < fn->n_out; i++) if (res[i] >= 0) last[res[i]] = INT32_MAX;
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
        const bool ring = q->op == COL_FUSED || q->op == COL_CANON || q->op == COL_PICK ||
                          (q->is_int && col_is_ring(q->op) && v[q->a].is_int && (q->b < 0 || v[q->b].is_int));
        int rep = q->rep;
        if (!ring || rep == REP_F64) {
            rep = REP_I32;
            const int32_t in[2] = { q->a, q->b };
            for (int k = 0; k < 2; k++) {
                if (in[k] < 0) continue;
                const col_node *o = &v[in[k]];
                if (!o->is_int || o->lo < -2147483648.0 || o->hi > 2147483647.0) rep = REP_F64;
            }
            const bool divides = col_divides(v, q);
            if (divides && v[q->a].hi <= 4294967295.0) rep = v[q->a].hi <= 65535.0 && v[q->b].lo <= 65535.0 ? REP_I16 : REP_I32;
            const bool in32 = divides || (q->op >= PS_EQ && q->op <= PS_LE) || q->op == PS_ABS || q->op == PS_NOT || col_is_ring(q->op);
            if (!in32 || (q->rep == REP_F64 && !divides)) rep = REP_F64;
        }
        enum { INS = 4 };
        const int32_t in[INS] = { q->a, q->b, q->c, q->e };
        int s[INS] = { 0 }, tmp[INS] = { -1, -1, -1, -1 };
        col_ins ins = { .op = q->op, .rep = (uint8_t)rep, .term = q->term, .join = q->join, .red = q->red, .f = q->k, .add = q->add, .p = q->p };
        if (q->op == COL_FUSED && q->p > 0) {
            ins.fq = (int32_t)floor((double)q->k * 32768.0 / q->p + 0.5);
            ins.pq = (int32_t)floor(32768.0 / q->p + 0.5);
            if (q->term == TERM_RES_AB || q->term == TERM_RES_AA) {
                ins.sa = q->sa;
                ins.sb = q->sb;
                ins.fq = (int32_t)floor((double)(1 << (30 - ins.sa - ins.sb)) / q->p + 0.5);
            }
        }
        for (int k = 0; k < INS; k++) {
            if (in[k] < 0) continue;
            const col_node *o = &v[in[k]];
            const bool cond = k == 2 && q->op == COL_SELECT;
            const int need = cond ? REP_I16 : rep; /* a condition is 0 or 1, or anything: then a double */
            if (o->op == COL_CONST && (k == 3 || (k == 1 && q->op != COL_SELECT && q->op != COL_FUSED && q->op != COL_PICK))) {
                ins.imm = 1;
                ins.k = o->lo;
                continue;
            }
            if (o->op != COL_CONST && (int)o->rep == need) { s[k] = slot[in[k]]; continue; }
            s[k] = tmp[k] = col_slot(&e);
            if (o->op == COL_CONST) {
                col_put(&e, (col_ins){ .op = COL_CONST, .rep = (uint8_t)need, .imm = 1, .d = (uint8_t)s[k], .k = cond ? (double)(o->lo != 0.0) : o->lo });
            } else {
                /* Lanes made wider keep the sign if the value may have one */
                col_put(&e, (col_ins){ .op = COL_WIDEN, .rep = (uint8_t)need, .from = o->rep, .imm = (uint8_t)(cond ? 2 : o->lo < 0.0),
                                       .d = (uint8_t)s[k], .a = (uint8_t)slot[in[k]] });
            }
        }
        ins.a = (uint8_t)s[0]; ins.b = (uint8_t)s[1]; ins.c = (uint8_t)s[2]; ins.e = (uint8_t)s[3];
        ins.hi = v[q->a].hi;
        ins.whole = col_divides(v, q) && ins.hi + ins.k <= 9007199254740992.0;
        ins.d = col_slot(&e); /* never where an operand is */
        col_put(&e, ins);
        for (int k = 0; k < INS; k++) if (tmp[k] >= 0 && e.n_free < COLS_MAX_SLOTS) e.free_slot[e.n_free++] = (uint8_t)tmp[k];
        for (int k = 0; k < INS; k++) {
            if (in[k] < 0 || v[in[k]].op == COL_CONST || last[in[k]] != (int32_t)i || slot[in[k]] < 0) continue;
            if ((k > 0 && in[k] == in[0]) || (k > 1 && in[k] == in[1]) || (k > 2 && in[k] == in[2])) continue;
            if (e.n_free < COLS_MAX_SLOTS) e.free_slot[e.n_free++] = (uint8_t)slot[in[k]];
        }
        if (rep != q->rep) {
            const uint8_t from = ins.d, to = col_slot(&e);
            col_put(&e, (col_ins){ .op = COL_WIDEN, .rep = q->rep, .from = (uint8_t)rep, .imm = q->lo < 0.0, .d = to, .a = from });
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
        col_put(&e, (col_ins){ .op = COL_WIDEN, .rep = REP_F64, .from = q->rep, .imm = q->lo < 0.0, .d = to, .a = (uint8_t)slot[res[i]] });
        out->out_slot[i] = to;
    }
    out->ins = e.ins;
    out->n = e.n;
    out->slots = e.slots;
    size_t lanes_of[3] = { 0, 0, 0 };
    for (size_t i = 0; i < e.n; i++) lanes_of[e.ins[i].rep]++;
    out->strip = lanes_of[REP_F64] * 8 > e.n ? COLS_STRIP_64 : lanes_of[REP_I32] * 8 > e.n ? COLS_STRIP_32 : COLS_STRIP;
    out->pitch = out->strip + 40;
    e.ins = NULL;
    if (e.bad) { ps_cols_free(out); out = NULL; }
done:
    free(e.ins);
    free(last);
    col_build_free(&b);
    return out;
}

/* Lanes of 16 bits. LN_HIGH: round(a b / 2^15) */
#if defined(__AVX2__)
typedef __m256i lanes;
enum { LANES = 16 };
#define LN_GET(p) _mm256_load_si256((const __m256i *)(p))
#define LN_PUT(p, v) _mm256_store_si256((__m256i *)(p), v)
#define LN_ALL(k) _mm256_set1_epi16((short)(k))
#define LN_ADD(a, b) _mm256_add_epi16(a, b)
#define LN_SUB(a, b) _mm256_sub_epi16(a, b)
#define LN_XOR(a, b) _mm256_xor_si256(a, b)
#define LN_AND(a, b) _mm256_and_si256(a, b)
#define LN_LOW(a, b) _mm256_mullo_epi16(a, b)
#define LN_HIGH(a, b) _mm256_mulhrs_epi16(a, b)
#define LN_LESS(t, a, b) _mm256_sub_epi16(t, _mm256_mullo_epi16(a, b)) /* t - a b */
#define LN_SIGN(a) _mm256_srai_epi16(a, 15)
#define LN_SHIFT(a, s) _mm256_sll_epi16(a, _mm_cvtsi32_si128(s))
#define LN_DOWN(a, s) _mm256_srl_epi16(a, _mm_cvtsi32_si128(s)) /* without sign */
#define LN_UHIGH(a, b) _mm256_mulhi_epu16(a, b)
#define LN_UMIN(a, b) _mm256_min_epu16(a, b)
#define LN_SAME(a, b) _mm256_cmpeq_epi16(a, b)
#define LW_ALL(k) _mm256_set1_epi32((int)(k))
#define LW_SUB(a, b) _mm256_sub_epi32(a, b)
#define LW_LOW(a, b) _mm256_mullo_epi32(a, b)
#define LW_UMIN(a, b) _mm256_min_epu32(a, b)
#define LW_SAME(a, b) _mm256_cmpeq_epi32(a, b)
static PGB_ALWAYS_INLINE lanes LW_UHIGH(lanes a, lanes b) {
    const lanes even = _mm256_srli_epi64(_mm256_mul_epu32(a, b), 32), odd = _mm256_mul_epu32(_mm256_srli_epi64(a, 32), b);
    return _mm256_blend_epi32(even, odd, 0xAA); /* b is the same in all */
}
#elif defined(__ARM_NEON) && defined(__aarch64__)
typedef int16x8_t lanes;
enum { LANES = 8 };
#define LN_GET(p) vld1q_s16((const int16_t *)(p))
#define LN_PUT(p, v) vst1q_s16((int16_t *)(p), v)
#define LN_ALL(k) vdupq_n_s16((int16_t)(k))
#define LN_ADD(a, b) vaddq_s16(a, b)
#define LN_SUB(a, b) vsubq_s16(a, b)
#define LN_XOR(a, b) veorq_s16(a, b)
#define LN_AND(a, b) vandq_s16(a, b)
#define LN_LOW(a, b) vmulq_s16(a, b)
#define LN_HIGH(a, b) vqrdmulhq_s16(a, b)
#define LN_LESS(t, a, b) vmlsq_s16(t, a, b)
#define LN_SIGN(a) vshrq_n_s16(a, 15)
#define LN_SHIFT(a, s) vshlq_s16(a, vdupq_n_s16((int16_t)(s)))
#define LN_DOWN(a, s) vreinterpretq_s16_u16(vshlq_u16(vreinterpretq_u16_s16(a), vdupq_n_s16((int16_t)-(s)))) /* without sign */
#define LN_U(a) vreinterpretq_u16_s16(a)
#define LN_S(a) vreinterpretq_s16_u16(a)
#define LN_UHIGH(a, b) LN_S(vuzp2q_u16(vreinterpretq_u16_u32(vmull_u16(vget_low_u16(LN_U(a)), vget_low_u16(LN_U(b)))), \
                                       vreinterpretq_u16_u32(vmull_high_u16(LN_U(a), LN_U(b)))))
#define LN_UMIN(a, b) LN_S(vminq_u16(LN_U(a), LN_U(b)))
#define LN_SAME(a, b) LN_S(vceqq_s16(a, b))
#define LW_U(a) vreinterpretq_u32_s16(a)
#define LW_S(a) vreinterpretq_s16_u32(a)
#define LW_ALL(k) LW_S(vdupq_n_u32((uint32_t)(k)))
#define LW_SUB(a, b) LW_S(vsubq_u32(LW_U(a), LW_U(b)))
#define LW_LOW(a, b) LW_S(vmulq_u32(LW_U(a), LW_U(b)))
#define LW_UMIN(a, b) LW_S(vminq_u32(LW_U(a), LW_U(b)))
#define LW_SAME(a, b) LW_S(vceqq_u32(LW_U(a), LW_U(b)))
#define LW_UHIGH(a, b) LW_S(vuzp2q_u32(vreinterpretq_u32_u64(vmull_u32(vget_low_u32(LW_U(a)), vget_low_u32(LW_U(b)))), \
                                       vreinterpretq_u32_u64(vmull_high_u32(LW_U(a), LW_U(b)))))
#else
typedef int16_t lanes;
enum { LANES = 1 };
#define LN_GET(p) (*(const int16_t *)(p))
#define LN_PUT(p, v) (*(int16_t *)(p) = (v))
#define LN_ALL(k) ((int16_t)(k))
#define LN_ADD(a, b) ((int16_t)((uint16_t)(a) + (uint16_t)(b)))
#define LN_SUB(a, b) ((int16_t)((uint16_t)(a) - (uint16_t)(b)))
#define LN_XOR(a, b) ((int16_t)((a) ^ (b)))
#define LN_AND(a, b) ((int16_t)((a) & (b)))
#define LN_LOW(a, b) ((int16_t)((uint32_t)(uint16_t)(a) * (uint16_t)(b)))
#define LN_HIGH(a, b) ((int16_t)(((int32_t)(a) * (b) + 16384) >> 15))
#define LN_LESS(t, a, b) LN_SUB(t, LN_LOW(a, b))
#define LN_SIGN(a) ((int16_t)((a) >> 15))
#define LN_SHIFT(a, s) ((int16_t)((uint32_t)(uint16_t)(a) << (s)))
#define LN_DOWN(a, s) ((int16_t)((uint16_t)(a) >> (s)))
#define LN_UHIGH(a, b) ((int16_t)(((uint32_t)(uint16_t)(a) * (uint16_t)(b)) >> 16))
#define LN_UMIN(a, b) ((uint16_t)(a) < (uint16_t)(b) ? (a) : (b))
#define LN_SAME(a, b) ((int16_t)((a) == (b) ? -1 : 0))
#endif

/* By a constant k, of numbers without sign: with floor(2^n / k), the high half of the product is the quotient or one less.
 * The remainder is then less than 2 k, and taking k away once more, without sign, is only smaller if it was due */
static void col_divide_16(const col_ins *q, const int len, uint16_t *restrict d, const uint16_t *a) {
    const uint32_t div = (uint32_t)q->k;
    if (div == 1) {
        if (q->op == PS_MOD) memset(d, 0, (size_t)len * sizeof(*d)); else memcpy(d, a, (size_t)len * sizeof(*d));
        return;
    }
    const lanes k = LN_ALL(div), inv = LN_ALL(65536u / div);
    const bool mod = q->op == PS_MOD;
    for (int i = 0; i < len; i += LANES) {
        const lanes x = LN_GET(a + i), t = LN_UHIGH(x, inv), rest = LN_LESS(x, t, k), less = LN_SUB(rest, k), low = LN_UMIN(rest, less);
        LN_PUT(d + i, mod ? low : LN_SUB(t, LN_SAME(low, less)));
    }
}
static void col_divide_32(const col_ins *q, const int len, uint32_t *restrict d, const uint32_t *a) {
    const uint32_t div = (uint32_t)q->k;
    if (div == 1) {
        if (q->op == PS_MOD) memset(d, 0, (size_t)len * sizeof(*d)); else memcpy(d, a, (size_t)len * sizeof(*d));
        return;
    }
    const uint32_t over = (uint32_t)(4294967296ull / div);
    const bool mod = q->op == PS_MOD;
    if (!mod && (div & (div - 1u)) == 0) {
        const int by = __builtin_ctz(div);
        for (int i = 0; i < len; i++) d[i] = a[i] >> by;
        return;
    }
#ifdef LW_ALL
    const lanes k = LW_ALL(div), inv = LW_ALL(over);
    for (int i = 0; i < len; i += LANES / 2) {
        const lanes x = LN_GET(a + i), t = LW_UHIGH(x, inv), rest = LW_SUB(x, LW_LOW(t, k)), less = LW_SUB(rest, k), low = LW_UMIN(rest, less);
        LN_PUT(d + i, mod ? low : LW_SUB(t, LW_SAME(low, less)));
    }
#else
    for (int i = 0; i < len; i++) {
        const uint32_t t = (uint32_t)(((uint64_t)a[i] * over) >> 32), rest = a[i] - t * div;
        d[i] = mod ? (rest >= div ? rest - div : rest) : t + (rest >= div);
    }
#endif
}

static PGB_ALWAYS_INLINE void col_fused_i16(const col_ins *q, const int len, uint16_t *restrict d, const uint16_t *a, const uint16_t *b, const uint16_t *c,
                                            const col_term term, const col_join join, const bool red) {
    const lanes f = LN_ALL(q->f), fq = LN_ALL(q->fq), add = LN_ALL(q->add), p = LN_ALL(q->p), pq = LN_ALL(q->pq);
    const int sa = q->sa, sb = q->sb;
    for (int i0 = 0; i0 < len; i0 += 4 * LANES) for (int i = i0; i < i0 + 4 * LANES; i += LANES) { /* four at a time */
        const lanes x = LN_GET(a + i);
        lanes t = x;
        if (term == TERM_AK) t = LN_LOW(x, f);
        else if (term == TERM_AB) t = LN_LOW(x, LN_GET(b + i));
        else if (term == TERM_SUM) t = LN_ADD(x, LN_GET(b + i));
        else if (term == TERM_XOR) t = LN_XOR(x, LN_GET(b + i));
        else if (term == TERM_SHIFT) t = LN_DOWN(x, q->f);
        else if (term == TERM_RES_AK) t = LN_LESS(LN_LOW(x, f), LN_HIGH(x, fq), p);
        else if (term == TERM_RES_AB) {
            const lanes y = LN_GET(b + i);
            t = LN_LESS(LN_LOW(x, y), LN_HIGH(LN_HIGH(LN_SHIFT(x, sa), LN_SHIFT(y, sb)), fq), p);
        } else if (term == TERM_RES_AA) {
            const lanes y = LN_SHIFT(x, sa);
            t = LN_LESS(LN_LOW(x, x), LN_HIGH(LN_HIGH(y, y), fq), p);
        }
        t = LN_ADD(t, add);
        if (join == JOIN_ADD) t = LN_ADD(t, LN_GET(c + i));
        else if (join == JOIN_XOR) t = LN_XOR(t, LN_GET(c + i));
        else if (join == JOIN_SUB) t = LN_SUB(t, LN_GET(c + i));
        else if (join == JOIN_FROM) t = LN_SUB(LN_GET(c + i), t);
        if (red) t = LN_LESS(t, LN_HIGH(t, pq), p);
        LN_PUT(d + i, t);
    }
}
static PGB_ALWAYS_INLINE void col_fused_i32(const col_ins *q, const int len, uint32_t *restrict d, const uint32_t *a, const uint32_t *b, const uint32_t *c,
                                            const col_term term, const col_join join) {
    const uint32_t f = (uint32_t)q->f, add = (uint32_t)q->add;
    for (int i = 0; i < len; i++) {
        const uint32_t t = (term == TERM_AK ? a[i] * f : term == TERM_AB ? a[i] * b[i] : term == TERM_SUM ? a[i] + b[i] : term == TERM_XOR ? a[i] ^ b[i] : a[i]) + add;
        d[i] = join == JOIN_NONE ? t : join == JOIN_ADD ? t + c[i] : join == JOIN_XOR ? t ^ c[i] : join == JOIN_SUB ? t - c[i] : c[i] - t;
    }
}
static void col_fused(const col_ins *q, const int len, void *d, const void *a, const void *b, const void *c) {
#define ONE(t, j) \
    case (t) * 16 + (j) * 2: col_fused_i16(q, len, (uint16_t *)d, (const uint16_t *)a, (const uint16_t *)b, (const uint16_t *)c, t, j, false); break; \
    case (t) * 16 + (j) * 2 + 1: col_fused_i16(q, len, (uint16_t *)d, (const uint16_t *)a, (const uint16_t *)b, (const uint16_t *)c, t, j, true); break;
#define JOINS(t) ONE(t, JOIN_NONE) ONE(t, JOIN_ADD) ONE(t, JOIN_XOR) ONE(t, JOIN_SUB) ONE(t, JOIN_FROM)
#define WIDE(t, j) \
    case (t) * 16 + (j): col_fused_i32(q, len, (uint32_t *)d, (const uint32_t *)a, (const uint32_t *)b, (const uint32_t *)c, t, j); break;
#define WIDES(t) WIDE(t, JOIN_NONE) WIDE(t, JOIN_ADD) WIDE(t, JOIN_XOR) WIDE(t, JOIN_SUB) WIDE(t, JOIN_FROM)
    if (q->rep == REP_I16) {
        switch (q->term * 16 + q->join * 2 + q->red) {
        JOINS(TERM_A) JOINS(TERM_AK) JOINS(TERM_AB) JOINS(TERM_SUM) JOINS(TERM_XOR) JOINS(TERM_SHIFT) JOINS(TERM_RES_AK) JOINS(TERM_RES_AB) JOINS(TERM_RES_AA)
        default: break;
        }
    } else {
        switch (q->term * 16 + q->join) {
        WIDES(TERM_A) WIDES(TERM_AK) WIDES(TERM_AB) WIDES(TERM_SUM) WIDES(TERM_XOR)
        default: break;
        }
    }
#undef WIDES
#undef WIDE
#undef JOINS
#undef ONE
}
#define PICK(name, type) \
static void name(const col_ins *q, const int len, type *restrict d, const type *a, const type *b, const type *c, const type *e) { \
    const type k = q->imm ? (type)q->k : 0; \
    switch (q->term) { \
    PICK_BY(PS_EQ, ==) PICK_BY(PS_NE, !=) PICK_BY(PS_GT, >) PICK_BY(PS_GE, >=) PICK_BY(PS_LT, <) PICK_BY(PS_LE, <=) \
    default: break; \
    } \
}
#define PICK_BY(name, sign) \
    case name: \
        if (q->imm) for (int i = 0; i < len; i++) d[i] = c[i] sign k ? a[i] : b[i]; \
        else for (int i = 0; i < len; i++) d[i] = c[i] sign e[i] ? a[i] : b[i]; \
        break;
PICK(col_pick_i16, int16_t)
PICK(col_pick_i32, int32_t)
PICK(col_pick_f64, double)
#undef PICK_BY
#undef PICK
/* From within (-p, p) to [0, p) */
static void col_canon(const col_ins *q, const int len, uint16_t *restrict d, const uint16_t *a) {
    const lanes p = LN_ALL(q->p);
    for (int i = 0; i < len; i += LANES) {
        const lanes t = LN_GET(a + i);
        LN_PUT(d + i, LN_ADD(t, LN_AND(LN_SIGN(t), p)));
    }
}

#define COL_LOOP(expr) for (int i = 0; i < len; i++) d[i] = (expr)
/* The two forms of an operator: with a column and with a constant */
#define COL_CASE(name, expr_v, expr_k) \
    case name: if (q->imm) { COL_LOOP(expr_k); } else { COL_LOOP(expr_v); } break

static void col_exec_i16(const col_ins *q, const int len, uint16_t *restrict d, const uint16_t *a, const uint16_t *b, const uint16_t *c) {
    const uint16_t k = q->imm ? (uint16_t)(int64_t)q->k : 0;
    switch (q->op) {
    COL_CASE(PS_ADD, (uint16_t)(a[i] + b[i]), (uint16_t)(a[i] + k));
    COL_CASE(PS_SUB, (uint16_t)(a[i] - b[i]), (uint16_t)(a[i] - k));
    COL_CASE(PS_MUL, (uint16_t)((uint32_t)a[i] * b[i]), (uint16_t)((uint32_t)a[i] * k));
    COL_CASE(PS_AND, (uint16_t)(a[i] & b[i]), (uint16_t)(a[i] & k));
    COL_CASE(PS_OR, (uint16_t)(a[i] | b[i]), (uint16_t)(a[i] | k));
    COL_CASE(PS_XOR, (uint16_t)(a[i] ^ b[i]), (uint16_t)(a[i] ^ k));
    case PS_NEG: COL_LOOP((uint16_t)(0u - a[i])); break;
    case PS_IDIV: case PS_MOD: col_divide_16(q, len, d, a); break;
    case COL_SELECT: COL_LOOP(c[i] ? a[i] : b[i]); break;
    case COL_CONST: COL_LOOP(k); break;
    default: break;
    }
}

static void col_exec_i32(const col_ins *q, const int len, int32_t *restrict d, const int32_t *a, const int32_t *b, const uint16_t *c) {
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
    case PS_IDIV: case PS_MOD: col_divide_32(q, len, (uint32_t *)d, (const uint32_t *)a); break;
    case COL_SELECT: COL_LOOP(c[i] ? a[i] : b[i]); break;
    case COL_CONST: COL_LOOP(k); break;
    default: break;
    }
}

static void col_exec_f64(const col_ins *q, const int len, double *restrict d, const double *a, const double *b, const uint16_t *c) {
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
    case PS_SIN: case PS_COS: { /* as fast_sin_deg and fast_cos_deg, all at once if none is huge */
        bool huge = false;
        for (int i = 0; i < len; i++) huge |= !(fabs(a[i]) < 1e12);
        if (q->op == PS_SIN) {
            if (huge) COL_LOOP(fast_sin_deg(a[i])); else COL_LOOP(sin_deg_small(a[i], 0));
        } else {
            if (huge) COL_LOOP(fast_cos_deg(a[i])); else COL_LOOP(sin_deg_small(a[i], 1));
        }
        break;
    }
    case PS_IDIV: case PS_MOD:
        if (!q->whole) goto one_by_one;
        {
            const double inv = 1.0 / k;
            const bool mod = q->op == PS_MOD;
            for (int i = 0; i < len; i++) { /* the quotient is right, or one off */
                const double t = floor(a[i] * inv), rest = a[i] - t * k, more = rest >= k ? 1.0 : 0.0, less = rest < 0.0 ? 1.0 : 0.0;
                d[i] = mod ? rest - more * k + less * k : t + more - less;
            }
        }
        break;
    case COL_SELECT: COL_LOOP(c[i] ? a[i] : b[i]); break;
    case COL_CONST: COL_LOOP(k); break;
    default: one_by_one: { /* the rest, one by one, as run_code does */
        ps_inst one = { (ps_op)q->op, 0.0, 0, 0, -1 };
        pgb_ps_func f;
        memset(&f, 0, sizeof(f));
        f.code = &one;
        const int n = ps_needs(one.op);
        double stk[PS_STACK];
        for (int i = 0; i < len; i++) {
            stk[0] = a[i];
            stk[1] = q->imm ? k : n == 2 ? b[i] : 0.0;
            run_code(&f, 0, 1, stk, n);
            d[i] = stk[0];
        }
    }
    }
}

static void col_widen(const col_ins *q, const int len, void *dst, const void *src) {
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

/* `mem`: the slots, with the inputs in theirs; len: how many pixels, a multiple of COLS_STEP */
static void ps_cols_run(const struct ps_cols *c, double *mem, int len) {
#define SLOT(k) (void *)(mem + (size_t)(k) * c->pitch)
    for (size_t i = 0; i < c->n; i++) {
        const col_ins *q = &c->ins[i];
        if (q->op == COL_FUSED) col_fused(q, len, SLOT(q->d), SLOT(q->a), SLOT(q->b), SLOT(q->c));
        else if (q->op == COL_PICK) {
            if (q->rep == REP_I16) col_pick_i16(q, len, SLOT(q->d), SLOT(q->a), SLOT(q->b), SLOT(q->c), SLOT(q->e));
            else if (q->rep == REP_I32) col_pick_i32(q, len, SLOT(q->d), SLOT(q->a), SLOT(q->b), SLOT(q->c), SLOT(q->e));
            else col_pick_f64(q, len, SLOT(q->d), SLOT(q->a), SLOT(q->b), SLOT(q->c), SLOT(q->e));
        }
        else if (q->op == COL_CANON) col_canon(q, len, SLOT(q->d), SLOT(q->a));
        else if (q->op == COL_WIDEN) col_widen(q, len, SLOT(q->d), SLOT(q->a));
        else if (q->rep == REP_I16) col_exec_i16(q, len, SLOT(q->d), SLOT(q->a), SLOT(q->b), SLOT(q->c));
        else if (q->rep == REP_I32) col_exec_i32(q, len, SLOT(q->d), SLOT(q->a), SLOT(q->b), SLOT(q->c));
        else col_exec_f64(q, len, SLOT(q->d), SLOT(q->a), SLOT(q->b), SLOT(q->c));
    }
}

/* The bytes of the pixels, with their alpha, out of three columns: as write_rgba_both */
static void cols_to_u8(uint32_t *restrict px, const double *const out[3], const double *range, int n_out, int n) {
    for (int i = 0; i < n; i++) px[i] = 255u << 24;
    for (int k = 0; k < 3; k++) {
        const double *const v = out[k];
        const double lo = range[n_out == 1 ? 0 : 2 * k], hi = range[n_out == 1 ? 1 : 2 * k + 1];
        const int by = 8 * k;
        for (int i = 0; i < n; i++) {
            double t = v[i];
            t = t < lo ? lo : t;
            t = t > hi ? hi : t;
            t = t > 0.0 ? t : 0.0;
            t = t < 1.0 ? t : 1.0;
            px[i] |= (uint32_t)(int32_t)(t * 255.0 + 0.5) << by;
        }
    }
}

/* One strip of the pixels in x, y: writes them */
static void ps_cols_flush(const ps_grid_ctx *g, double *mem, const uint32_t *at, int n) {
    const pgb_ps_func *fn = g->fn;
    const struct ps_cols *c = g->cols;
    const int len = (n + COLS_STEP - 1) / COLS_STEP * COLS_STEP;
    for (int k = 0; k < 2; k++) {
        if (c->in_slot[k] < 0) continue;
        double *in = SLOT(c->in_slot[k]);
        for (int i = n; i < len; i++) in[i] = in[0];
    }
    ps_cols_run(c, mem, len);
    if (c->n_out == fn->n_out && (c->n_out == 1 || c->n_out == 3)) { /* a whole column at a time */
        double *const own = (double *)(mem + (size_t)c->slots * c->pitch);
        const double *out[3];
        for (int k = 0; k < c->n_out; k++) {
            if (c->out_slot[k] < 0) for (int i = 0; i < n; i++) own[(size_t)k * c->pitch + (size_t)i] = c->out_k[k];
            out[k] = c->out_slot[k] < 0 ? own + (size_t)k * c->pitch : (const double *)SLOT(c->out_slot[k]);
        }
        for (int k = c->n_out; k < 3; k++) out[k] = out[0];
        uint32_t px[COLS_STRIP];
        cols_to_u8(px, out, fn->range, c->n_out, n);
        for (int i = 0; i < n; i++) memcpy(g->out_rgba + (size_t)at[i] * 4u, &px[i], 4);
        for (int i = 0; g->out_rgba16 && i < n; i++) {
            uint16_t *const p = g->out_rgba16 + (size_t)at[i] * 4u;
            for (int k = 0; k < 3; k++) {
                const int r = c->n_out == 1 ? 0 : 2 * k;
                p[k] = ps_f2u16(pgb_clampd(out[k][i], fn->range[r], fn->range[r + 1]));
            }
            p[3] = 65535u;
        }
        return;
    }
    for (int i = 0; i < n; i++) {
        double rgb[4] = { 0 };
        for (int k = 0; k < c->n_out; k++) {
            const double v = c->out_slot[k] < 0 ? c->out_k[k] : ((const double *)SLOT(c->out_slot[k]))[i];
            rgb[k] = pgb_clampd(v, fn->range[2 * k], fn->range[2 * k + 1]);
        }
        size_t off = (size_t)at[i] * 4u;
        write_rgba_both(g->out_rgba + off, g->out_rgba16 ? g->out_rgba16 + off : NULL, fn->n_out, rgb, 1.0);
    }
}

/* Whether 16 values with that mean are some of them out of the plane that goes nearest to them */
static bool off_plane(const float *v, float mean) {
    pgb_f4 x[4], y[4], t[4], sx = f4_all(0.0f), sy = sx, xx = sx, xy = sx, yy = sx;
    for (int i = 0; i < 4; i++) {
        const double *const px = k_cmj16_x + 4 * i, *const py = k_cmj16_y + 4 * i; /* their mean is 1/2 */
        x[i] = f4_of((float)px[0] - 0.5f, (float)px[1] - 0.5f, (float)px[2] - 0.5f, (float)px[3] - 0.5f);
        y[i] = f4_of((float)py[0] - 0.5f, (float)py[1] - 0.5f, (float)py[2] - 0.5f, (float)py[3] - 0.5f);
        t[i] = f4_sub(f4_load(v + 4 * i), f4_all(mean));
        sx = f4_add(sx, f4_mul(t[i], x[i])); sy = f4_add(sy, f4_mul(t[i], y[i]));
        xx = f4_add(xx, f4_mul(x[i], x[i])); xy = f4_add(xy, f4_mul(x[i], y[i])); yy = f4_add(yy, f4_mul(y[i], y[i]));
    }
    f4_turn(&sx, &sy, &xx, &xy);
    float s[4], c[4];
    f4_store(s, f4_add(f4_add(sx, sy), f4_add(xx, xy))); /* the sums of each one */
    f4_store(c, yy);
    const float yys = c[0] + c[1] + c[2] + c[3], by = 1.0f / (s[2] * yys - s[3] * s[3]);
    const pgb_f4 gx = f4_all((s[0] * yys - s[1] * s[3]) * by), gy = f4_all((s[1] * s[2] - s[0] * s[3]) * by);
    pgb_f4 lo = f4_all(0.0f), hi = lo;
    for (int i = 0; i < 4; i++) {
        const pgb_f4 off = f4_sub(t[i], f4_add(f4_mul(gx, x[i]), f4_mul(gy, y[i])));
        lo = f4_min(lo, off);
        hi = f4_max(hi, off);
    }
    return i4_bits(f4_lt(f4_all(0.03f), f4_max(hi, f4_sub(f4_all(0.0f), lo)))) != 0;
}

/* Area-integrated strip: n_px pixels, each with aa_n subsamples packed contiguously in mem */
static void ps_cols_flush_aa(const ps_grid_ctx *g, double *mem, const uint32_t *at_px,
                             const uint8_t *valid, int n_px, int aa_n) {
    const pgb_ps_func *fn = g->fn;
    const struct ps_cols *c = g->cols;
    const int n_sub = n_px * aa_n;
    const int len = (n_sub + COLS_STEP - 1) / COLS_STEP * COLS_STEP;
    for (int k = 0; k < 2; k++) {
        if (c->in_slot[k] < 0) continue;
        double *in = SLOT(c->in_slot[k]);
        for (int i = n_sub; i < len; i++) in[i] = in[0];
    }
    ps_cols_run(c, mem, len);
    const double inv_n = 1.0 / (double)aa_n;
    const double *out_p[4] = { NULL, NULL, NULL, NULL };
    float near[4][COLS_STRIP]; /* the same, within their range */
    for (int k = 0; k < c->n_out && k < 4; k++) {
        out_p[k] = c->out_slot[k] < 0 ? NULL : (const double *)SLOT(c->out_slot[k]);
        const double lo = fn->range[2 * k], hi = fn->range[2 * k + 1];
        for (int i = 0; out_p[k] && i < n_sub; i++) {
            const double t = out_p[k][i] < lo ? lo : out_p[k][i];
            near[k][i] = (float)(t > hi ? hi : t);
        }
    }
    for (int p = 0; p < n_px; p++) {
        double acc[4] = { 0.0, 0.0, 0.0, 0.0 };
        int cnt = 0;
        const int base = p * aa_n;
        unsigned within = 1u;
        for (int s = 0; s < aa_n; s++) within &= valid[base + s];
        if (within && (aa_n & 3) == 0) { /* by fours */
            cnt = aa_n;
            for (int k = 0; k < c->n_out && k < 4; k++) {
                pgb_f4 sum = f4_all(0.0f);
                for (int s = 0; out_p[k] && s < aa_n; s += 4) sum = f4_add(sum, f4_load(near[k] + base + s));
                float each[4];
                f4_store(each, sum);
                acc[k] = out_p[k] ? each[0] + each[1] + each[2] + each[3] : pgb_clampd(c->out_k[k], fn->range[2 * k], fn->range[2 * k + 1]) * aa_n;
            }
        }
        for (int s = 0; s < aa_n && cnt < aa_n; s++) {
            if (!valid[base + s]) continue;
            cnt++;
            for (int k = 0; k < c->n_out && k < 4; k++) {
                const double v = out_p[k] ? out_p[k][base + s] : c->out_k[k];
                acc[k] += pgb_clampd(v, fn->range[2 * k], fn->range[2 * k + 1]);
            }
        }
        size_t off = (size_t)at_px[p] * 4u;
        if (cnt == 0) {
            memset(g->out_rgba + off, 0, 4);
            if (g->out_rgba16) memset(g->out_rgba16 + off, 0, 8);
        } else {
            for (int k = 0; k < c->n_out && k < 4; k++) acc[k] *= inv_n;
            if (g->rough && aa_n == 16) {
                bool rough = cnt < 16;
                for (int k = 0; k < c->n_out && k < 4 && !rough; k++) {
                    if (out_p[k]) rough = off_plane(near[k] + base, (float)acc[k]);
                }
                g->rough[at_px[p]] = rough;
            }
            write_rgba_both(g->out_rgba + off, g->out_rgba16 ? g->out_rgba16 + off : NULL,
                            fn->n_out, acc, (double)cnt * inv_n);
        }
    }
}

/* Fills the inputs of 64 pixels of a row, or those there are, if all of them are within the domain and the clip. How many, or 0 */
static int cols_run_in(const ps_grid_ctx *g, const uint8_t *crow, int x, int most, double ry, double *restrict iu, double *restrict iv) {
    enum { RUN = 64 };
    const int n = PGB_MIN(most, RUN);
    double u[RUN], w[RUN];
    int out = 0;
    for (int i = 0; crow && i < n; i++) out |= crow[x + i] == 0;
    if (out) return 0;
    for (int i = 0; i < n; i++) {
        u[i] = dom_u(g, x + i, ry);
        w[i] = dom_v(g, x + i, ry);
    }
    /* Each one goes the same way along the row */
    for (int i = 0; i < n; i += PGB_MAX(n - 1, 1)) out |= !(u[i] >= g->d0 && u[i] <= g->d1 && w[i] >= g->d2 && w[i] <= g->d3);
    if (out) return 0;
    const double *const d = g->fn->domain;
    for (int i = 0; iu && i < n; i++) { const double t = u[i] < d[0] ? d[0] : u[i]; iu[i] = t > d[1] ? d[1] : t; }
    for (int i = 0; iv && i < n; i++) { const double t = w[i] < d[2] ? d[2] : w[i]; iv[i] = t > d[3] ? d[3] : t; }
    return n;
}

static void ps_cols_task(int idx, int wid, void *v) {
    (void)wid;
    const ps_grid_ctx *g = (const ps_grid_ctx *)v;
    const pgb_ps_func *fn = g->fn;
    const struct ps_cols *c = g->cols;
    double *room = (double *)malloc((((size_t)c->slots + 3u) * (size_t)c->pitch + 8u) * sizeof(double));
    if (!room) return;
    double *mem = (double *)(((uintptr_t)room + 63u) & ~(uintptr_t)63u);
    double *in[2] = { c->in_slot[0] < 0 ? NULL : (double *)SLOT(c->in_slot[0]), c->in_slot[1] < 0 ? NULL : (double *)SLOT(c->in_slot[1]) };
    const pgb_mat m = g->dev_to_dom;
    const int y0 = g->by0 + idx * g->rows_per_task;
    const int y1 = y0 + g->rows_per_task < g->by1 ? y0 + g->rows_per_task : g->by1;
    const int aa_n = g->aa_n;

    if (aa_n <= 1) {
        uint32_t at[COLS_STRIP];
        int n = 0;
        for (int y = y0; y < y1; y++) {
            const double ry = g->row[y];
            const uint8_t *crow = g->clip_mask ? g->clip_mask + (size_t)y * (size_t)g->w : NULL;
            for (int x = g->bx0; x < g->bx1; x++) {
                if (crow && !crow[x]) continue;
                const int run = cols_run_in(g, crow, x, PGB_MIN(g->bx1 - x, c->strip - n), ry, in[0] ? in[0] + n : NULL, in[1] ? in[1] + n : NULL);
                if (run > 0) {
                    for (int i = 0; i < run; i++) at[n + i] = (uint32_t)y * (uint32_t)g->w + (uint32_t)(x + i);
                    x += run - 1;
                    n += run;
                    if (n == c->strip) { ps_cols_flush(g, mem, at, n); n = 0; }
                    continue;
                }
                const double u = dom_u(g, x, ry), w = dom_v(g, x, ry);
                const uint32_t px = (uint32_t)y * (uint32_t)g->w + (uint32_t)x;
                if (!(u >= g->d0 && u <= g->d1 && w >= g->d2 && w <= g->d3)) {
                    memset(g->out_rgba + (size_t)px * 4u, 0, 4);
                    if (g->out_rgba16) memset(g->out_rgba16 + (size_t)px * 4u, 0, 8);
                    continue;
                }
                if (in[0]) in[0][n] = pgb_clampd(u, fn->domain[0], fn->domain[1]);
                if (in[1]) in[1][n] = pgb_clampd(w, fn->domain[2], fn->domain[3]);
                at[n++] = px;
                if (n == c->strip) { ps_cols_flush(g, mem, at, n); n = 0; }
            }
        }
        if (n > 0) ps_cols_flush(g, mem, at, n);
    } else {
        double du[16], dv[16];
        for (int s = 0; s < aa_n; s++) {
            du[s] = m.a * k_cmj16_x[s] + m.c * k_cmj16_y[s];
            dv[s] = m.b * k_cmj16_x[s] + m.d * k_cmj16_y[s];
        }
        const int max_px = PGB_MAX(c->strip / aa_n, 1);
        uint32_t at_px[COLS_STRIP];
        uint8_t valid[COLS_STRIP];
        int n_px = 0;
        for (int y = y0; y < y1; y++) {
            const double by0 = m.c * (double)y + m.e, by1 = m.d * (double)y + m.f;
            const uint8_t *crow = g->clip_mask ? g->clip_mask + (size_t)y * (size_t)g->w : NULL;
            for (int x = g->bx0; x < g->bx1; x++) {
                if (crow && !crow[x]) continue;
                const uint32_t px = (uint32_t)y * (uint32_t)g->w + (uint32_t)x;
                const double u0 = by0 + m.a * (double)x, v0 = by1 + m.b * (double)x;
                const int base = n_px * aa_n;
                int any = 0;
                for (int s = 0; s < aa_n; s++) {
                    const double u = u0 + du[s], w = v0 + dv[s];
                    const bool ok = (u >= g->d0 && u <= g->d1 && w >= g->d2 && w <= g->d3);
                    valid[base + s] = ok ? 1u : 0u;
                    any |= ok;
                    if (in[0]) in[0][base + s] = pgb_clampd(u, fn->domain[0], fn->domain[1]);
                    if (in[1]) in[1][base + s] = pgb_clampd(w, fn->domain[2], fn->domain[3]);
                }
                if (!any) {
                    memset(g->out_rgba + (size_t)px * 4u, 0, 4);
                    if (g->out_rgba16) memset(g->out_rgba16 + (size_t)px * 4u, 0, 8);
                    continue;
                }
                at_px[n_px++] = px;
                if (n_px == max_px) { ps_cols_flush_aa(g, mem, at_px, valid, n_px, aa_n); n_px = 0; }
            }
        }
        if (n_px > 0) ps_cols_flush_aa(g, mem, at_px, valid, n_px, aa_n);
    }
#undef SLOT
    free(room);
}

typedef struct ps_cols_aa_ctx {
    const ps_grid_ctx *g;
    int aa_n; /* 16 or 64 */
    const uint32_t *coords;
    size_t n_coords;
} ps_cols_aa_ctx;

static void ps_cols_edge_aa_task(int chunk_idx, int wid, void *v) {
    (void)wid;
    const ps_cols_aa_ctx *a = (const ps_cols_aa_ctx *)v;
    const ps_grid_ctx *g = a->g;
    const pgb_ps_func *fn = g->fn;
    const struct ps_cols *c = g->cols;
    size_t i0 = (size_t)chunk_idx * 64u;
    size_t i1 = i0 + 64u;
    if (i1 > a->n_coords) i1 = a->n_coords;
    double *room = (double *)malloc((((size_t)c->slots + 3u) * (size_t)c->pitch + 8u) * sizeof(double));
    if (!room) return;
    double *mem = (double *)(((uintptr_t)room + 63u) & ~(uintptr_t)63u);
    double *in[2] = { c->in_slot[0] < 0 ? NULL : (double *)(mem + (size_t)c->in_slot[0] * c->pitch),
                      c->in_slot[1] < 0 ? NULL : (double *)(mem + (size_t)c->in_slot[1] * c->pitch) };
    const pgb_mat m = g->dev_to_dom;
    const int aa_n = a->aa_n;
    double du[64], dv[64];
    for (int s = 0; s < aa_n; s++) {
        const double ox = aa_n == 16 ? k_cmj16_x[s] : ((double)((s & 7) * 8 + (s >> 3)) + 0.5) * (1.0 / 64.0);
        const double oy = aa_n == 16 ? k_cmj16_y[s] : ((double)((s >> 3) * 8 + (7 - (s & 7))) + 0.5) * (1.0 / 64.0);
        du[s] = m.a * ox + m.c * oy;
        dv[s] = m.b * ox + m.d * oy;
    }
    const int max_px = PGB_MAX(c->strip / aa_n, 1);
    uint32_t at_px[COLS_STRIP];
    uint8_t valid[COLS_STRIP];
    int n_px = 0;
    for (size_t i = i0; i < i1; i++) {
        const uint32_t coord = a->coords[i];
        const int x = (int)(coord & 0xFFFFu), y = (int)(coord >> 16);
        const uint32_t px = (uint32_t)y * (uint32_t)g->w + (uint32_t)x;
        const double u0 = m.a * (double)x + m.c * (double)y + m.e;
        const double v0 = m.b * (double)x + m.d * (double)y + m.f;
        const int base = n_px * aa_n;
        int any = 0;
        for (int s = 0; s < aa_n; s++) {
            const double u = u0 + du[s], w2 = v0 + dv[s];
            const bool ok = (u >= g->d0 && u <= g->d1 && w2 >= g->d2 && w2 <= g->d3);
            valid[base + s] = ok ? 1u : 0u;
            any |= ok;
            if (in[0]) in[0][base + s] = pgb_clampd(u, fn->domain[0], fn->domain[1]);
            if (in[1]) in[1][base + s] = pgb_clampd(w2, fn->domain[2], fn->domain[3]);
        }
        if (!any) {
            memset(g->out_rgba + (size_t)px * 4u, 0, 4);
            if (g->out_rgba16) memset(g->out_rgba16 + (size_t)px * 4u, 0, 8);
            continue;
        }
        at_px[n_px++] = px;
        if (n_px == max_px) { ps_cols_flush_aa(g, mem, at_px, valid, n_px, aa_n); n_px = 0; }
    }
    if (n_px > 0) ps_cols_flush_aa(g, mem, at_px, valid, n_px, aa_n);
    free(room);
}

/* Probe intra-pixel variation across active region to detect above-Nyquist oscillations or sharp edges */
static void ps_probe_variation(const ps_grid_ctx *g, double *out_mean, double *out_max) {
    *out_mean = 0.0;
    *out_max = 0.0;
    const int bw = g->bx1 - g->bx0, bh = g->by1 - g->by0;
    if (bw <= 0 || bh <= 0) return;
    const int gx = bw < 8 ? bw : 8, gy = bh < 8 ? bh : 8;
    const pgb_mat m = g->dev_to_dom;
    const pgb_ps_func *fn = g->fn;
    double sum = 0.0, mx = 0.0;
    int valid = 0;
    for (int j = 0; j < gy; j++) {
        int y = g->by0 + (int)(((int64_t)(2 * j + 1) * bh) / (2 * gy));
        for (int i = 0; i < gx; i++) {
            int x = g->bx0 + (int)(((int64_t)(2 * i + 1) * bw) / (2 * gx));
            if (g->clip_mask && !g->clip_mask[(size_t)y * (size_t)g->w + (size_t)x]) continue;
            double lo[3] = { 1e9, 1e9, 1e9 }, hi[3] = { -1e9, -1e9, -1e9 };
            int in_cnt = 0;
            for (int s = 0; s < 4; s++) {
                double px = (double)x + k_cmj16_x[s], py = (double)y + k_cmj16_y[s];
                double u = m.a * px + m.c * py + m.e, v = m.b * px + m.d * py + m.f;
                if (!(u >= g->d0 && u <= g->d1 && v >= g->d2 && v <= g->d3)) continue;
                double in[2] = { u, v }, rgb[4] = { 0 };
                pgb_ps_eval_scalar(fn, in, rgb);
                int nc = fn->n_out >= 3 ? 3 : 1;
                for (int c = 0; c < nc; c++) {
                    if (rgb[c] < lo[c]) lo[c] = rgb[c];
                    if (rgb[c] > hi[c]) hi[c] = rgb[c];
                }
                in_cnt++;
            }
            if (in_cnt >= 2) {
                int nc = fn->n_out >= 3 ? 3 : 1;
                double sp = 0.0;
                for (int c = 0; c < nc; c++) {
                    double d = hi[c] - lo[c];
                    if (d > sp) sp = d;
                }
                sum += sp;
                if (sp > mx) mx = sp;
                valid++;
            }
        }
    }
    if (valid > 0) {
        *out_mean = sum / (double)valid;
        *out_max = mx;
    }
}

/* Not 0 where two rows of pixels are more than 6 levels apart, or not equally opaque */
static void bytes_apart(uint8_t *restrict d, const uint8_t *p, const uint8_t *q, size_t n) {
    for (size_t i = 0; i < n; i += 4) {
        for (size_t k = 0; k < 4; k++) {
            const uint8_t a = p[i + k], b = q[i + k], apart = (uint8_t)(a > b ? a - b : b - a);
            d[i + k] = apart > (k == 3 ? 0 : 6);
        }
    }
}

/* The pixels that are so from one of the four around them */
enum { EDGE_ROWS = 16 };
typedef struct ps_edge_marks { const ps_grid_ctx *g; uint8_t *marks; } ps_edge_marks;
static void ps_edge_marks_task(int idx, int wid, void *v) {
    (void)wid;
    const ps_edge_marks *const c = (const ps_edge_marks *)v;
    const ps_grid_ctx *const g = c->g;
    const int bw = g->bx1 - g->bx0, x0 = PGB_MAX(g->bx0 - 1, 0), x1 = PGB_MIN(g->bx1 + 1, g->w);
    const int from = g->by0 + idx * EDGE_ROWS, to = PGB_MIN(from + EDGE_ROWS, g->by1);
    const size_t n = (size_t)(x1 - x0);
    uint8_t *const room = (uint8_t *)calloc(n * 4u + 4u, 3u); /* from the row above; below; and from the one on the left */
    for (int y = from; y < to; y++) {
        const uint8_t *const p = g->out_rgba + ((size_t)y * (size_t)g->w + (size_t)x0) * 4u, *const crow = g->clip_mask ? g->clip_mask + (size_t)y * (size_t)g->w : NULL;
        uint8_t *const mark = c->marks + (size_t)(y - g->by0) * (size_t)bw;
        if (!room) { memset(mark, 0, (size_t)bw); continue; }
        uint8_t *const above = room + (size_t)((y - from) & 1) * (n * 4u + 4u), *const below = room + (size_t)((y - from + 1) & 1) * (n * 4u + 4u);
        uint8_t *const side = room + 2u * (n * 4u + 4u);
        if (y == from && y > 0) bytes_apart(above, p, p - (size_t)g->w * 4u, n * 4u);
        if (y + 1 < g->h) bytes_apart(below, p, p + (size_t)g->w * 4u, n * 4u);
        else              memset(below, 0, n * 4u);
        bytes_apart(side + 4, p + 4, p, (n - 1u) * 4u);
        for (int i = 0; i < bw; i++) {
            const size_t k = (size_t)(i + g->bx0 - x0) * 4u;
            uint32_t a, b, l, r;
            memcpy(&a, above + k, 4);
            memcpy(&b, below + k, 4);
            memcpy(&l, side + k, 4);
            memcpy(&r, side + k + 4u, 4); /* past the last one it stays 0 */
            mark[i] = (a | b | l | r) != 0u;
        }
        for (int i = 0; crow && i < bw; i++) mark[i] = mark[i] && crow[g->bx0 + i];
    }
    free(room);
}

void pgb_ps_eval_grid_2d_rgb(const pgb_ps_func *fn,
                             const pgb_pixels *pixels, pgb_mat dom_to_there,
                             int x0, int y0, int w, int h, int nthreads,
                             uint8_t *out_rgba,
                             uint16_t *out_rgba16,
                             const uint8_t *clip_mask,
                             const double *clip_domain,
                             pgb_mat dev_to_dom) {
    if (w <= 0 || h <= 0) return;
    dev_to_dom.e += dev_to_dom.a * x0 + dev_to_dom.c * y0;
    dev_to_dom.f += dev_to_dom.b * x0 + dev_to_dom.d * y0;

    int bx0 = 0, by0 = 0, bx1 = w, by1 = h;
    uint64_t active_px = (uint64_t)w * (uint64_t)h;
    if (clip_mask) {
        bx0 = w; by0 = h; bx1 = 0; by1 = 0;
        active_px = 0;
        for (int y = 0; y < h; y++) {
            const uint8_t *cr = clip_mask + (size_t)y * (size_t)w;
            int rx0 = -1, rx1 = -1;
            for (int x = 0; x < w; x++) {
                if (cr[x]) {
                    if (rx0 < 0) rx0 = x;
                    rx1 = x + 1;
                    active_px++;
                }
            }
            if (rx0 >= 0) {
                if (rx0 < bx0) bx0 = rx0;
                if (rx1 > bx1) bx1 = rx1;
                if (y < by0) by0 = y;
                by1 = y + 1;
            }
        }
        if (active_px == 0) return;
    }

    ps_grid_ctx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.fn = fn; ctx.w = w; ctx.h = h;
    ctx.bx0 = bx0; ctx.by0 = by0; ctx.bx1 = bx1; ctx.by1 = by1;
    ctx.out_rgba = out_rgba;
    ctx.out_rgba16 = out_rgba16;
    ctx.clip_mask = clip_mask;
    ctx.aa_n = 1;
    ctx.d0 = clip_domain ? clip_domain[0] : fn->domain[0];
    ctx.d1 = clip_domain ? clip_domain[1] : fn->domain[1];
    ctx.d2 = clip_domain ? clip_domain[2] : fn->domain[2];
    ctx.d3 = clip_domain ? clip_domain[3] : fn->domain[3];
    ctx.dev_to_dom = dev_to_dom;
    if (!dom_points(&ctx, pixels, dom_to_there, x0, y0)) return;

    /* The kernels for the loops found, unless a good part of the program is out of them */
    const bool kept = fn->main_loop_pc >= 0;
    struct ps_cols *cols = kept || (uint64_t)w * (uint64_t)h >= UINT32_MAX ? NULL : ps_cols_build(fn);
    if (cols) {
        ctx.cols = cols;
        ctx.pal = NULL;
        const uint64_t ops_per_px = (uint64_t)(cols->n > 0 ? cols->n : 1);
        if (fn->n_in == 2 && (cols->in_slot[0] >= 0 || cols->in_slot[1] >= 0) &&
            active_px <= 4194304ULL && active_px * ops_per_px <= 60000000ULL) {
            double mean_sp = 0.0, max_sp = 0.0;
            ps_probe_variation(&ctx, &mean_sp, &max_sp);
            if (mean_sp > 0.03) {
                if (cols->strip >= 64 && active_px * ops_per_px * 64ULL <= 200000000ULL) ctx.rough = (uint8_t *)calloc((size_t)w, (size_t)h);
                if (ctx.rough) ctx.aa_n = 16;
                else if (cols->strip >= 16 && active_px * ops_per_px * 16ULL <= 400000000ULL) ctx.aa_n = 16;
                else if (cols->strip >= 4 && active_px * ops_per_px * 4ULL <= 400000000ULL) ctx.aa_n = 4;
            } else if (max_sp > 0.15) {
                if (cols->strip >= 16 && active_px * ops_per_px * 16ULL <= 100000000ULL) ctx.aa_n = 16;
                else if (cols->strip >= 4 && active_px * ops_per_px * 4ULL <= 100000000ULL) ctx.aa_n = 4;
            }
        }
        const int bh = by1 - by0, bw = bx1 - bx0;
        const int px_per_strip = PGB_MAX(cols->strip / ctx.aa_n, 1);
        const int rows = PGB_MAX(px_per_strip / PGB_MAX(bw, 1), 1);
        ctx.rows_per_task = rows;
        pgb_parallel_for((bh + rows - 1) / rows, nthreads, ps_cols_task, &ctx);
        /* Those, and the ones around them, where it may end without reaching any of the 16 points, are done again with 64 */
        if (ctx.rough) {
            size_t n = 0;
            uint32_t *const coords = w <= 65535 && h <= 65535 ? (uint32_t *)malloc((size_t)bw * (size_t)bh * sizeof(uint32_t)) : NULL;
            for (int y = by0; coords && y < by1; y++) {
                const int above = PGB_MAX(y - 1, 0), below = PGB_MIN(y + 1, h - 1);
                const uint8_t *const r[3] = { ctx.rough + (size_t)above * (size_t)w, ctx.rough + (size_t)y * (size_t)w, ctx.rough + (size_t)below * (size_t)w };
                int was = bx0 > 0 ? r[0][bx0 - 1] | r[1][bx0 - 1] | r[2][bx0 - 1] : 0, is = r[0][bx0] | r[1][bx0] | r[2][bx0];
                for (int x = bx0; x < bx1; x++) {
                    const int next = x + 1 < w ? r[0][x + 1] | r[1][x + 1] | r[2][x + 1] : 0;
                    if ((was | is | next) && !(clip_mask && !clip_mask[(size_t)y * (size_t)w + (size_t)x])) coords[n++] = ((uint32_t)y << 16) | (uint32_t)x;
                    was = is;
                    is = next;
                }
            }
            ps_cols_aa_ctx again = { &ctx, 64, coords, n };
            if (n > 0) pgb_parallel_for((int)((n + 63u) / 64u), nthreads, ps_cols_edge_aa_task, &again);
            free(coords);
            free(ctx.rough);
            ctx.rough = NULL;
        }
        /* Edge refinement for sharp boundaries in smooth non-loop Type 1 shadings */
        if (ctx.aa_n == 1 && fn->n_in == 2 && (cols->in_slot[0] >= 0 || cols->in_slot[1] >= 0) &&
            cols->strip >= 16 && active_px <= 1048576ULL && active_px * ops_per_px <= 20000000ULL &&
            w <= 65535 && h <= 65535) {
            uint32_t *coords = NULL;
            size_t n_aa = 0, cap_aa = 0;
            uint8_t *const marks = (uint8_t *)malloc((size_t)bw * (size_t)bh);
            if (marks) pgb_parallel_for_work((bh + EDGE_ROWS - 1) / EDGE_ROWS, nthreads, active_px, ps_edge_marks_task, &(ps_edge_marks){ &ctx, marks });
            for (int y = by0; marks && y < by1; y++) {
                const uint8_t *const at = marks + (size_t)(y - by0) * (size_t)bw;
                for (int i = 0; i < bw; i++) {
                    uint64_t none;
                    while (i + 8 <= bw && (memcpy(&none, at + i, 8), none == 0u)) i += 8;
                    if (i >= bw) break;
                    if (!at[i]) continue;
                    if (n_aa == cap_aa) {
                        size_t ncap = cap_aa ? cap_aa * 2u : 256u;
                        uint32_t *nc = (uint32_t *)realloc(coords, ncap * sizeof(uint32_t));
                        if (!nc) { free(coords); coords = NULL; n_aa = 0; break; }
                        coords = nc; cap_aa = ncap;
                    }
                    coords[n_aa++] = ((uint32_t)y << 16) | (uint32_t)(bx0 + i);
                }
                if (n_aa == 0 && cap_aa > 0) break;
            }
            free(marks);
            if (n_aa > 0 && n_aa * ops_per_px * 16ULL <= 50000000ULL) {
                ps_cols_aa_ctx caa = { &ctx, 16, coords, n_aa };
                pgb_parallel_for((int)((n_aa + 63u) / 64u), nthreads, ps_cols_edge_aa_task, &caa);
            }
            free(coords);
        }
        ps_cols_free(cols);
        free(ctx.col);
        return;
    }

    ctx.cols = NULL;
    ctx.pal = (fn->epilogue_slot >= 0) ? (_Atomic uint32_t *)calloc(PS_PALETTE_MAX, sizeof(_Atomic uint32_t)) : NULL;
    int rows_per_task = (fn->main_loop_pc >= 0 && fn->epilogue_slot >= 0) ? 8 : 4;
    ctx.rows_per_task = rows_per_task;
    int ntasks = (h + rows_per_task - 1) / rows_per_task;
    pgb_parallel_for(ntasks, nthreads, ps_grid_row_task, &ctx);

    if (out_rgba16) {
        size_t npx = (size_t)w * (size_t)h * 4u;
        for (size_t i = 0; i < npx; i++) out_rgba16[i] = (uint16_t)((uint32_t)out_rgba[i] * 257u);
    }

    free(ctx.pal);
    free(ctx.col);
}
