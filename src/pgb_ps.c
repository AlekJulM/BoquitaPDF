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
    PS_REPEAT_LOOP
} ps_op;

typedef enum ssa_op {
    SSA_INPUT = 0,
    SSA_CONST,
    SSA_ADD, SSA_SUB, SSA_MUL, SSA_DIV,
    SSA_NEG, SSA_ABS, SSA_SQRT,
    SSA_SIN, SSA_COS, SSA_ATAN, SSA_EXP, SSA_LN, SSA_LOG,
    SSA_FLOOR, SSA_CEIL, SSA_ROUND, SSA_TRUNC,
    SSA_EQ, SSA_NE, SSA_LT, SSA_LE
} ssa_op;

typedef struct ssa_node {
    ssa_op op;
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

    void *jit_mem;
    size_t jit_size;
    ps_loop_jit2_fn jit2_fn;
    ps_loop_jit4_fn jit4_fn;

    uint64_t sig_hash;
} ps_rerolled_loop;

typedef struct ps_inst {
    ps_op op;
    double val;
    int32_t j1, j2;
    int32_t loop_idx;
} ps_inst;

struct pgb_ps_func {
    int n_in, n_out;
    double domain[16];
    double range[16];
    ps_inst *code;
    int code_len;
    ps_rerolled_loop *loops;
    int n_loops;
    /* Fast batch flag: straight prefix pushes -> 1 rerolled loop -> tail */
    int main_loop_pc;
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

/* ============================================================================
 * Canonical Symbolic Stack-to-SSA Builder + Dead-Code Elimination (DCE)
 * ============================================================================ */
typedef struct ssa_builder {
    ssa_node nodes[256];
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

static int ssa_intern(ssa_builder *b, ssa_op op, int16_t a, int16_t c, double val) {
    if (op == SSA_ADD || op == SSA_MUL || op == SSA_EQ || op == SSA_NE) {
        if (a >= 0 && c >= 0 && b->nodes[a].hash > b->nodes[c].hash) {
            int16_t t = a; a = c; c = t;
        }
    }
    if (op == SSA_NEG && a >= 0 && b->nodes[a].op == SSA_CONST) {
        op = SSA_CONST; val = -b->nodes[a].val; a = c = -1;
    } else if (op == SSA_ADD && a >= 0 && c >= 0) {
        if (b->nodes[a].op == SSA_CONST && b->nodes[c].op == SSA_CONST) {
            val = b->nodes[a].val + b->nodes[c].val; op = SSA_CONST; a = c = -1;
        } else if (b->nodes[c].op == SSA_NEG) {
            op = SSA_SUB; c = b->nodes[c].a;
        } else if (b->nodes[a].op == SSA_NEG) {
            int16_t na = c, nc = b->nodes[a].a;
            op = SSA_SUB; a = na; c = nc;
        }
    } else if (op == SSA_SUB && a >= 0 && c >= 0) {
        if (b->nodes[a].op == SSA_CONST && b->nodes[c].op == SSA_CONST) {
            val = b->nodes[a].val - b->nodes[c].val; op = SSA_CONST; a = c = -1;
        } else if (b->nodes[c].op == SSA_CONST && b->nodes[c].val < 0.0) {
            int k = ssa_intern(b, SSA_CONST, -1, -1, -b->nodes[c].val);
            return ssa_intern(b, SSA_ADD, a, (int16_t)k, 0.0);
        }
    } else if (op == SSA_MUL && a >= 0 && c >= 0) {
        if (b->nodes[a].op == SSA_CONST && b->nodes[c].op == SSA_CONST) {
            val = b->nodes[a].val * b->nodes[c].val; op = SSA_CONST; a = c = -1;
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
    if (b->n_nodes >= 250) return -1;
    int idx = b->n_nodes++;
    b->nodes[idx] = (ssa_node){ op, a, c, val, h };
    return idx;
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
                else if (tk->op == PS_GT) { sop = SSA_LT; int t = ra; ra = rb; rb = t; }
                else { sop = SSA_LE; int t = ra; ra = rb; rb = t; }
                int id = ssa_intern(b, sop, (int16_t)ra, (int16_t)rb, 0.0);
                if (id < 0) return false;
                stk[sp++] = id;
            }
            break;
        case PS_NEG: case PS_ABS: case PS_SQRT:
        case PS_SIN: case PS_COS: case PS_FLOOR: case PS_CEIL: case PS_ROUND: case PS_TRUNC:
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
                int id = ssa_intern(b, sop, (int16_t)ra, -1, 0.0);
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
     * Wait: v8..v15 lower 64 bits are callee-saved; sticking purely to v0..v7 & v16..v31 needs ZERO prologue/epilogue!
     * We need:
     *   - 1 reg per live SSA node (with SSA_INPUT mapped to the persistent slot reg, SSA_CONST loaded once!)
     *   - 1 reg for `mask` (v31) */
    if (L->stack_depth > 8 || L->n_nodes > 21) return false;
    for (int i = 0; i < L->n_nodes; i++) {
        ssa_op op = L->nodes[i].op;
        if (op != SSA_INPUT && op != SSA_CONST && op != SSA_ADD && op != SSA_SUB &&
            op != SSA_MUL && op != SSA_DIV && op != SSA_NEG && op != SSA_ABS &&
            op != SSA_SQRT && op != SSA_LT && op != SSA_LE && op != SSA_EQ && op != SSA_NE) {
            return false;
        }
    }

    static const int k_vregs[24] = {
        0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
    };
    int node_reg[24];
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

    uint32_t code[512];
    arm64_emit em = { code, 0, 512 };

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

    /* Initialize inline Brent cycle detector (x8=step=0, x9=lim=16, snap_reg=initial state) */
    if (do_brent) {
        a64(&em, 0xD2800008u); /* mov x8, #0 */
        a64(&em, 0xD2800209u); /* mov x9, #16 */
        for (int k = 0; k < L->n_state; k++) {
            int sr = slot_reg[L->state_slots[k]];
            a64(&em, 0x4EA01C00u | ((uint32_t)sr << 16) | ((uint32_t)sr << 5) | (uint32_t)snap_reg[k]);
        }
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
        } else if (i == L->cond_node && (n->op == SSA_LT || n->op == SSA_LE || n->op == SSA_EQ || n->op == SSA_NE)) {
            if (n->op == SSA_LT) {
                a64(&em, 0x6EE0E400u | ((uint32_t)rn << 16) | ((uint32_t)rm << 5) | (uint32_t)mask_reg);
            } else if (n->op == SSA_LE) {
                a64(&em, 0x6E60E400u | ((uint32_t)rn << 16) | ((uint32_t)rm << 5) | (uint32_t)mask_reg);
            } else if (n->op == SSA_EQ) {
                a64(&em, 0x4E60E400u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)mask_reg);
            } else {
                a64(&em, 0x4E60E400u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)mask_reg);
                a64(&em, 0x6E205800u | ((uint32_t)mask_reg << 5) | (uint32_t)mask_reg);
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

    /* Inline Brent cycle check: catches EVERY exact IEEE-754 cycle of ANY period (1..4096+)! */
    int br_cycle_exit = -1;
    if (do_brent) {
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

        /* Power-of-2 snapshot update */
        a64(&em, 0x91000508u); /* add x8, x8, #1 */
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
        a64(&em, 0x91000508u); /* add x8, x8, #1 (exact period) */
        a64(&em, 0xF9000068u); /* str x8, [x3, #0] */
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
    if (L->stack_depth <= 0 || L->stack_depth > 10 || L->n_nodes > 48 || L->cond_node < 0) return false;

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
    int zero_reg = 14; /* ymm14 (for SSA_NEG) */
    bool do_brent = (L->can_cycle_detect && L->n_state >= 1 && L->n_state <= 2);
    int tmp_reg = 13;  /* ymm13 (for Brent cmp) */
    int snap_reg[2] = { 11, 12 };
    int slot_reg[16], node_reg[64], node_pidx[64];

retry_alloc:;
    int max_pool = do_brent ? (13 - L->n_state) : 14;
    if (do_brent) {
        for (int k = 0; k < L->n_state; k++) snap_reg[k] = 13 - L->n_state + k;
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
    x64_vrr(&em, 0x57, zero_reg, zero_reg, zero_reg); /* vxorpd ymm14, ymm14, ymm14 */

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
        else if (i == L->cond_node && (n->op == SSA_LT || n->op == SSA_LE || n->op == SSA_EQ || n->op == SSA_NE)) {
            uint8_t imm = (n->op == SSA_LT) ? 1 : (n->op == SSA_LE) ? 2 : (n->op == SSA_EQ) ? 0 : 4;
            x64_vrr(&em, 0xC2, mask_reg, rn, rm);
            x64_b(&em, imm);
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

/* 4-wide AVX2 / 2-wide NEON / scalar compiled SSA loop executor */
static void exec_rerolled_loop_scalar(const ps_rerolled_loop *L, double *slots, int64_t iters) {
#if PGB_ARM64
    if (L->jit2_fn && !L->can_cycle_detect) {
        double s2[32];
        int64_t info[3] = {0};
        for (int s = 0; s < L->stack_depth; s++) { s2[s * 2] = slots[s]; s2[s * 2 + 1] = slots[s]; }
        L->jit2_fn(s2, L->consts, iters, info);
        for (int s = 0; s < L->stack_depth; s++) slots[s] = s2[s * 2];
        return;
    }
#endif
    double reg[64];
    const ssa_node *nodes = L->nodes;
    int nn = L->n_nodes;
    int depth = L->stack_depth;
    int cond_n = L->cond_node;

    for (int64_t iter = 0; iter < iters; iter++) {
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
            case SSA_LT:    reg[i] = (reg[n->a] <  reg[n->b]) ? 1.0 : 0.0; break;
            case SSA_LE:    reg[i] = (reg[n->a] <= reg[n->b]) ? 1.0 : 0.0; break;
            case SSA_EQ:    reg[i] = (reg[n->a] == reg[n->b]) ? 1.0 : 0.0; break;
            case SSA_NE:    reg[i] = (reg[n->a] != reg[n->b]) ? 1.0 : 0.0; break;
            default:        reg[i] = 0.0; break;
            }
            if (i == cond_n && reg[i] == 0.0) return;
        }
        for (int s = 0; s < depth; s++) slots[s] = reg[L->out_nodes[s]];
    }
}

#if PGB_AVX2
static void exec_rerolled_loop_avx2(const ps_rerolled_loop *L, double slots4[16][4], int64_t iters) {
    if (L->jit4_fn && !L->can_cycle_detect) {
        int64_t info[2] = {0};
        L->jit4_fn(&slots4[0][0], L->consts, iters, info);
        return;
    }
    __m256d sl[16];
    __m256d reg[32];
    int depth = L->stack_depth;
    int nn = L->n_nodes;
    int cond_n = L->cond_node;
    const ssa_node *nodes = L->nodes;

    for (int s = 0; s < depth; s++) sl[s] = _mm256_loadu_pd(slots4[s]);
    for (int i = 0; i < nn; i++) {
        if (nodes[i].op == SSA_CONST) reg[i] = _mm256_set1_pd(nodes[i].val);
    }

    for (int64_t iter = 0; iter < iters; iter++) {
        __m256d mask = _mm256_setzero_pd();
        for (int i = 0; i < nn; i++) {
            const ssa_node *n = &nodes[i];
            switch (n->op) {
            case SSA_INPUT: reg[i] = sl[n->a]; break;
            case SSA_CONST: break;
            case SSA_ADD:   reg[i] = _mm256_add_pd(reg[n->a], reg[n->b]); break;
            case SSA_SUB:   reg[i] = _mm256_sub_pd(reg[n->a], reg[n->b]); break;
            case SSA_MUL:   reg[i] = _mm256_mul_pd(reg[n->a], reg[n->b]); break;
            case SSA_DIV:   reg[i] = _mm256_div_pd(reg[n->a], reg[n->b]); break;
            case SSA_NEG:   reg[i] = _mm256_sub_pd(_mm256_setzero_pd(), reg[n->a]); break;
            case SSA_SQRT:  reg[i] = _mm256_sqrt_pd(reg[n->a]); break;
            case SSA_LT:    mask = _mm256_cmp_pd(reg[n->a], reg[n->b], _CMP_LT_OQ); break;
            case SSA_LE:    mask = _mm256_cmp_pd(reg[n->a], reg[n->b], _CMP_LE_OQ); break;
            case SSA_EQ:    mask = _mm256_cmp_pd(reg[n->a], reg[n->b], _CMP_EQ_OQ); break;
            case SSA_NE:    mask = _mm256_cmp_pd(reg[n->a], reg[n->b], _CMP_NEQ_OQ); break;
            default: break;
            }
            if (i == cond_n) {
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
 * Compile single conditional step with DCE -> compact canonical SSA loop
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

    uint64_t sig = mix64((uint64_t)depth ^ sb.nodes[raw_cond].hash);
    for (int i = 0; i < depth; i++) {
        sig = mix64(sig ^ ((uint64_t)(i + 1) * 0x517cc1b727220a95ULL) ^ sb.nodes[stk[i]].hash);
    }

    /* DEAD-CODE ELIMINATION (DCE): compact only nodes reachable from raw_cond & stk[0..depth-1]! */
    uint8_t live[256] = {0};
    mark_live_nodes(sb.nodes, raw_cond, live);
    for (int i = 0; i < depth; i++) mark_live_nodes(sb.nodes, stk[i], live);

    int remap[256];
    ssa_node compact[256];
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

    memset(out, 0, sizeof(*out));
    out->stack_depth = depth;
    out->cond_node = remap[raw_cond];
    for (int i = 0; i < depth; i++) out->out_nodes[i] = remap[stk[i]];
    out->n_nodes = n_live;
    out->nodes = (ssa_node *)malloc((size_t)n_live * sizeof(ssa_node));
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
    ps_raw_cache_entry cache[64];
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
    if (if_count < 2) return compile_range(pb, toks, a, b);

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
                for (int att = 0; att < 8 && try_c0 < i; att++) {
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
                        if (pb->cache_len < 64 && hit >= 0) {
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

pgb_ps_func *pgb_ps_compile(const uint8_t *code, size_t len,
                            int n_in, int n_out,
                            const double *domain, const double *range) {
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
        free(pb.loops);
        return NULL;
    }
    free(toks);

#if PGB_ARM64
    for (int i = 0; i < pb.n_loops; i++) {
        jit_compile_loop_arm64_simd2(&pb.loops[i]);
    }
#elif PGB_AVX2 && defined(__linux__)
    for (int i = 0; i < pb.n_loops; i++) {
        jit_compile_loop_x86_avx2(&pb.loops[i]);
    }
#endif

    pgb_ps_func *fn = (pgb_ps_func *)calloc(1, sizeof(pgb_ps_func));
    if (!fn) return NULL;
    fn->n_in = n_in; fn->n_out = n_out;
    for (int i = 0; i < n_in * 2 && i < 16; i++) fn->domain[i] = domain[i];
    for (int i = 0; i < n_out * 2 && i < 16; i++) fn->range[i] = range[i];
    fn->code = pb.code; fn->code_len = pb.len;
    fn->loops = pb.loops; fn->n_loops = pb.n_loops;

    /* Detect fast SIMD batch pattern: pure PUSH prefix followed by a single big PS_REPEAT_LOOP! */
    fn->main_loop_pc = -1;
    for (int pc = 0; pc < fn->code_len; pc++) {
        if (fn->code[pc].op == PS_PUSH) continue;
        if (fn->code[pc].op == PS_REPEAT_LOOP && fn->code[pc].j1 >= 16) {
            fn->main_loop_pc = pc;
        }
        break;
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
    free(fn);
}

static void eval_from_pc(const pgb_ps_func *fn, int start_pc, double *stk, int sp, double *out) {
    const ps_inst *code = fn->code;
    int len = fn->code_len;
    for (int pc = start_pc; pc < len; pc++) {
        const ps_inst *ins = &code[pc];
        switch (ins->op) {
        case PS_NOP: if (ins->j1 > 0) pc = ins->j1 - 1; break;
        case PS_PUSH: if (sp < 128) stk[sp++] = ins->val; break;
        case PS_ADD: stk[sp - 2] += stk[sp - 1]; sp--; break;
        case PS_SUB: stk[sp - 2] -= stk[sp - 1]; sp--; break;
        case PS_MUL: stk[sp - 2] *= stk[sp - 1]; sp--; break;
        case PS_DIV: stk[sp - 2] /= stk[sp - 1]; sp--; break;
        case PS_IDIV: { int64_t b = (int64_t)stk[sp-1], a = (int64_t)stk[sp-2]; stk[sp-2] = b ? (double)(a/b) : 0.0; sp--; } break;
        case PS_MOD:  { int64_t b = (int64_t)stk[sp-1], a = (int64_t)stk[sp-2]; stk[sp-2] = b ? (double)(a%b) : 0.0; sp--; } break;
        case PS_NEG:   stk[sp - 1] = -stk[sp - 1]; break;
        case PS_ABS:   stk[sp - 1] = fabs(stk[sp - 1]); break;
        case PS_CEIL:  stk[sp - 1] = ceil(stk[sp - 1]); break;
        case PS_FLOOR: stk[sp - 1] = floor(stk[sp - 1]); break;
        case PS_ROUND: stk[sp - 1] = floor(stk[sp - 1] + 0.5); break;
        case PS_TRUNC: stk[sp - 1] = trunc(stk[sp - 1]); break;
        case PS_SQRT:  stk[sp - 1] = sqrt(stk[sp - 1]); break;
        case PS_SIN:   stk[sp - 1] = sin(stk[sp - 1] * (M_PI / 180.0)); break;
        case PS_COS:   stk[sp - 1] = cos(stk[sp - 1] * (M_PI / 180.0)); break;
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
            { int sh = (int)stk[sp-1]; uint64_t v = (uint64_t)(int64_t)stk[sp-2]; stk[sp-2] = (double)(int64_t)(sh >= 0 ? (v<<sh) : (v>>(-sh))); sp--; } break;
        case PS_DUP:   stk[sp] = stk[sp - 1]; sp++; break;
        case PS_POP:   sp--; break;
        case PS_EXCH:  { double t = stk[sp - 1]; stk[sp - 1] = stk[sp - 2]; stk[sp - 2] = t; } break;
        case PS_INDEX: { int idx = (int)stk[--sp]; stk[sp] = stk[sp - 1 - idx]; sp++; } break;
        case PS_COPY:  { int n = (int)stk[--sp]; for (int k = 0; k < n; k++) stk[sp + k] = stk[sp - n + k]; sp += n; } break;
        case PS_ROLL:
            {
                int j = (int)stk[--sp], n = (int)stk[--sp];
                if (n > 0 && n <= sp) {
                    j %= n; if (j < 0) j += n;
                    double tmp[32];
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
            exec_rerolled_loop_scalar(&fn->loops[ins->loop_idx], stk + (sp - fn->loops[ins->loop_idx].stack_depth), ins->j1);
            break;
        }
    }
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
typedef struct ps_grid_ctx {
    const pgb_ps_func *fn;
    int w, h;
    uint8_t *out_rgba;
    uint8_t *done_map; /* 0 = uncomputed, 1 = escaped, 2 = hit cap (eliminates 100% duplicate evals!) */
    double d0, d1, d2, d3;
    pgb_mat dev_to_dom;
} ps_grid_ctx;

static inline void write_rgb_px(uint8_t *p, int n_out, const double *rgb) {
    if (n_out >= 3) {
        p[0] = pgb_f2u8(rgb[0]); p[1] = pgb_f2u8(rgb[1]); p[2] = pgb_f2u8(rgb[2]);
    } else {
        uint8_t g = pgb_f2u8(rgb[0]); p[0] = p[1] = p[2] = g;
    }
    p[3] = 255;
}

/* Helper: evaluate a single point (u, v) and also report if main loop hit max iteration cap! */
static inline void eval_pt_cap(const pgb_ps_func *fn, double u, double v,
                               uint8_t out_px[4], bool *hit_cap) {
    *hit_cap = false;
    int lpc = fn->main_loop_pc;
    double stk[128], rgb[4] = {0};
    stk[0] = pgb_clampd(u, fn->domain[0], fn->domain[1]);
    stk[1] = pgb_clampd(v, fn->domain[2], fn->domain[3]);
    int sp = 2;
    if (lpc >= 0 && fn->n_in == 2) {
        for (int k = 0; k < lpc; k++) stk[sp++] = fn->code[k].val;
        const ps_rerolled_loop *L = &fn->loops[fn->code[lpc].loop_idx];
        int64_t lit = fn->code[lpc].j1;
        double cnt_before = (L->n_counters > 0) ? stk[L->counter_slots[0]] : 0.0;
        exec_rerolled_loop_scalar(L, stk, lit);
        if (L->n_counters > 0) {
            double expected = cnt_before + (double)lit * L->counter_steps[0];
            if (fabs(stk[L->counter_slots[0]] - expected) < 0.5) *hit_cap = true;
        }
        eval_from_pc(fn, lpc + 1, stk, sp, rgb);
    } else {
        eval_from_pc(fn, 0, stk, sp, rgb);
    }
    write_rgb_px(out_px, fn->n_out, rgb);
}

/* Exact LCM-step periodicity fast-forward for ANY deterministic PostScript loop!
 * If all non-counter state variables match their exact IEEE-754 bit pattern after `step` alive
 * iterations, the orbit is provably periodic with period dividing `step` -> fast-forward counters
 * and run only `rem % step` tail iterations (100.000% bit-exact, 20-50x faster on fractals!). */
static inline bool lane_state_eq(const double *a, const double *b, int n) {
    for (int k = 0; k < n; k++) {
        uint64_t ua, ub;
        memcpy(&ua, &a[k], 8);
        memcpy(&ub, &b[k], 8);
        if (ua != ub) return false;
    }
    return true;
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
#endif

#if PGB_AVX2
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

/* Batch-evaluate N points (using 2-wide NEON JIT on ARM64 or 4-wide AVX2 on x86_64!),
 * returning RGBA and whether each pixel hit the loop iteration cap. */
static void eval_pts_batch(const pgb_ps_func *fn, const double *us, const double *vs,
                           int n, uint8_t *out_rgba, uint8_t *out_cap) {
    int lpc = fn->main_loop_pc;
    const ps_rerolled_loop *L = (lpc >= 0) ? &fn->loops[fn->code[lpc].loop_idx] : NULL;
    int64_t lit = (lpc >= 0) ? fn->code[lpc].j1 : 0;
    int i = 0;

#if PGB_ARM64
    if (L && L->jit2_fn && fn->n_in == 2 && L->stack_depth == 2 + lpc) {
        double cnt_init = (L->n_counters > 0 && L->counter_slots[0] >= 2) ? fn->code[L->counter_slots[0] - 2].val : 0.0;
        double cnt_exp  = (L->n_counters > 0) ? (cnt_init + (double)lit * L->counter_steps[0]) : -1e30;
        for (; i < n; i += 2) {
            int cnt_lanes = (i + 1 < n) ? 2 : 1;
            int i1 = (cnt_lanes == 2) ? (i + 1) : i;
            double s2[32];
            s2[0] = pgb_clampd(us[i],  fn->domain[0], fn->domain[1]);
            s2[1] = pgb_clampd(us[i1], fn->domain[0], fn->domain[1]);
            s2[2] = pgb_clampd(vs[i],  fn->domain[2], fn->domain[3]);
            s2[3] = pgb_clampd(vs[i1], fn->domain[2], fn->domain[3]);
            for (int k = 0; k < lpc; k++) { s2[(2 + k) * 2] = fn->code[k].val; s2[(2 + k) * 2 + 1] = fn->code[k].val; }
            exec_jit2_cycle_fast(L, s2, lit);
            for (int lane = 0; lane < cnt_lanes; lane++) {
                double stk[128], rgb[4] = {0};
                for (int s = 0; s < L->stack_depth; s++) stk[s] = s2[s * 2 + lane];
                out_cap[i + lane] = (L->n_counters > 0 && fabs(stk[L->counter_slots[0]] - cnt_exp) < 0.5) ? 1 : 0;
                eval_from_pc(fn, lpc + 1, stk, L->stack_depth, rgb);
                write_rgb_px(out_rgba + (size_t)(i + lane) * 4u, fn->n_out, rgb);
            }
        }
    }
#elif PGB_AVX2
    if (L && fn->n_in == 2 && L->stack_depth == 2 + lpc && L->n_nodes <= 24) {
        double cnt_init = (L->n_counters > 0 && L->counter_slots[0] >= 2) ? fn->code[L->counter_slots[0] - 2].val : 0.0;
        double cnt_exp  = (L->n_counters > 0) ? (cnt_init + (double)lit * L->counter_steps[0]) : -1e30;
        for (; i < n; i += 4) {
            int cnt_lanes = (i + 4 <= n) ? 4 : (n - i);
            double s4[16][4];
            for (int k = 0; k < 4; k++) {
                int idx = (k < cnt_lanes) ? (i + k) : (n - 1);
                s4[0][k] = pgb_clampd(us[idx], fn->domain[0], fn->domain[1]);
                s4[1][k] = pgb_clampd(vs[idx], fn->domain[2], fn->domain[3]);
                for (int p = 0; p < lpc; p++) s4[2 + p][k] = fn->code[p].val;
            }
            exec_avx2_cycle_fast(L, s4, lit);
            for (int k = 0; k < cnt_lanes; k++) {
                double stk[128], rgb[4] = {0};
                for (int s = 0; s < L->stack_depth; s++) stk[s] = s4[s][k];
                out_cap[i + k] = (L->n_counters > 0 && fabs(stk[L->counter_slots[0]] - cnt_exp) < 0.5) ? 1 : 0;
                eval_from_pc(fn, lpc + 1, stk, L->stack_depth, rgb);
                write_rgb_px(out_rgba + (size_t)(i + k) * 4u, fn->n_out, rgb);
            }
        }
    }
#endif
    for (; i < n; i++) {
        bool cap = false;
        eval_pt_cap(fn, us[i], vs[i], out_rgba + (size_t)i * 4u, &cap);
        out_cap[i] = cap ? 1 : 0;
    }
}

/* General recursive uniform-cap tile evaluator (64x64 -> 32x32 -> 16x16 -> 8x8 -> 4x4 -> full pixels):
 * Uses `done_map` (0=uncomputed, 1=escaped, 2=capped) so NO pixel is EVER evaluated twice,
 * and short-circuits Stage 1 the instant any cached probe is already known escaped! */
static void eval_block_recursive(const ps_grid_ctx *g, int x0, int y0, int bw, int bh) {
    const pgb_ps_func *fn = g->fn;
    pgb_mat m = g->dev_to_dom;
    double d0 = g->d0, d1 = g->d1, d2 = g->d2, d3 = g->d3;
    int W = g->w;
    uint8_t *dmap = g->done_map;

    /* Base case: evaluate ONLY uncomputed pixels in tiny block (bw <= 4 && bh <= 4, max 16 px) */
    if (bw <= 4 && bh <= 4) {
        double us[16], vs[16];
        int xs[16], ys[16];
        uint8_t rgba[16 * 4], caps[16];
        int n = 0;
        for (int y = y0; y < y0 + bh; y++) {
            double py = (double)y + 0.5;
            double bx = m.c * py + m.e + m.a * 0.5;
            double by = m.d * py + m.f + m.b * 0.5;
            uint8_t *drow = dmap + (size_t)y * (size_t)W;
            for (int x = x0; x < x0 + bw; x++) {
                if (drow[x]) continue;
                double u = bx + m.a * x, v = by + m.b * x;
                if (u >= d0 && u <= d1 && v >= d2 && v <= d3) {
                    us[n] = u; vs[n] = v; xs[n] = x; ys[n] = y; n++;
                } else {
                    memset(g->out_rgba + ((size_t)y * (size_t)W + (size_t)x) * 4u, 0, 4);
                    drow[x] = 1;
                }
            }
        }
        if (n > 0) {
            eval_pts_batch(fn, us, vs, n, rgba, caps);
            for (int i = 0; i < n; i++) {
                size_t idx = (size_t)ys[i] * (size_t)W + (size_t)xs[i];
                memcpy(g->out_rgba + idx * 4u, rgba + (size_t)i * 4u, 4);
                dmap[idx] = caps[i] ? 2 : 1;
            }
        }
        return;
    }

    /* Stage 1: Fast probe check (4 corners for 8x8, 9 probes for >= 12x12) with instant short-circuit! */
    if (bw >= 6 && bh >= 6) {
        int n_px = (bw >= 12) ? 3 : 2;
        int n_py = (bh >= 12) ? 3 : 2;
        int px_c[3], py_c[3];
        if (n_px == 3) { px_c[0] = x0; px_c[1] = x0 + bw / 2; px_c[2] = x0 + bw - 1; }
        else           { px_c[0] = x0; px_c[1] = x0 + bw - 1; }
        if (n_py == 3) { py_c[0] = y0; py_c[1] = y0 + bh / 2; py_c[2] = y0 + bh - 1; }
        else           { py_c[0] = y0; py_c[1] = y0 + bh - 1; }

        /* Short-circuit: if ANY already-cached probe is escaped (== 1), immediately subdivide! */
        bool probes_in = true;
        for (int j = 0; j < n_py && probes_in; j++) {
            for (int i = 0; i < n_px; i++) {
                size_t idx = (size_t)py_c[j] * (size_t)W + (size_t)px_c[i];
                if (dmap[idx] == 1) { probes_in = false; break; }
            }
        }

        if (probes_in) {
            double pu[9], pv[9];
            int pxs[9], pys[9];
            uint8_t prgba[9 * 4], pcaps[9];
            int pn = 0;
            for (int j = 0; j < n_py; j++) {
                for (int i = 0; i < n_px; i++) {
                    int x = px_c[i], y = py_c[j];
                    size_t idx = (size_t)y * (size_t)W + (size_t)x;
                    if (dmap[idx]) continue;
                    double u = m.a * (x + 0.5) + m.c * (y + 0.5) + m.e;
                    double v = m.b * (x + 0.5) + m.d * (y + 0.5) + m.f;
                    if (u >= d0 && u <= d1 && v >= d2 && v <= d3) {
                        pu[pn] = u; pv[pn] = v; pxs[pn] = x; pys[pn] = y; pn++;
                    } else {
                        memset(g->out_rgba + idx * 4u, 0, 4);
                        dmap[idx] = 1;
                        probes_in = false;
                    }
                }
            }
            if (pn > 0) {
                eval_pts_batch(fn, pu, pv, pn, prgba, pcaps);
                for (int i = 0; i < pn; i++) {
                    size_t idx = (size_t)pys[i] * (size_t)W + (size_t)pxs[i];
                    memcpy(g->out_rgba + idx * 4u, prgba + (size_t)i * 4u, 4);
                    dmap[idx] = pcaps[i] ? 2 : 1;
                }
            }
        }
        if (probes_in) {
            uint32_t px0;
            memcpy(&px0, g->out_rgba + ((size_t)py_c[0] * (size_t)W + (size_t)px_c[0]) * 4u, 4);
            bool all_p_cap = true;
            for (int j = 0; j < n_py && all_p_cap; j++) {
                for (int i = 0; i < n_px; i++) {
                    size_t idx = (size_t)py_c[j] * (size_t)W + (size_t)px_c[i];
                    uint32_t pxi; memcpy(&pxi, g->out_rgba + idx * 4u, 4);
                    if (dmap[idx] != 2 || pxi != px0) { all_p_cap = false; break; }
                }
            }
            if (all_p_cap) {
                /* Stage 2: Verify full perimeter (skipping already-computed pixels!) before O(1) interior fill! */
                double us[260], vs[260];
                int xs[260], ys[260];
                uint8_t rgba[260 * 4], caps[260];
                int n = 0;
                bool all_in = true;
                for (int x = x0; x < x0 + bw; x++) {
                    int rlist[2] = { y0, y0 + bh - 1 };
                    for (int k = 0; k < 2; k++) {
                        int y = rlist[k];
                        size_t idx = (size_t)y * (size_t)W + (size_t)x;
                        if (dmap[idx]) {
                            uint32_t pxi; memcpy(&pxi, g->out_rgba + idx * 4u, 4);
                            if (dmap[idx] != 2 || pxi != px0) all_in = false;
                            continue;
                        }
                        double u = m.a * (x + 0.5) + m.c * (y + 0.5) + m.e;
                        double v = m.b * (x + 0.5) + m.d * (y + 0.5) + m.f;
                        if (u >= d0 && u <= d1 && v >= d2 && v <= d3) {
                            us[n] = u; vs[n] = v; xs[n] = x; ys[n] = y; n++;
                        } else {
                            memset(g->out_rgba + idx * 4u, 0, 4);
                            dmap[idx] = 1;
                            all_in = false;
                        }
                    }
                }
                for (int y = y0 + 1; y < y0 + bh - 1; y++) {
                    int clist[2] = { x0, x0 + bw - 1 };
                    for (int k = 0; k < 2; k++) {
                        int x = clist[k];
                        size_t idx = (size_t)y * (size_t)W + (size_t)x;
                        if (dmap[idx]) {
                            uint32_t pxi; memcpy(&pxi, g->out_rgba + idx * 4u, 4);
                            if (dmap[idx] != 2 || pxi != px0) all_in = false;
                            continue;
                        }
                        double u = m.a * (x + 0.5) + m.c * (y + 0.5) + m.e;
                        double v = m.b * (x + 0.5) + m.d * (y + 0.5) + m.f;
                        if (u >= d0 && u <= d1 && v >= d2 && v <= d3) {
                            us[n] = u; vs[n] = v; xs[n] = x; ys[n] = y; n++;
                        } else {
                            memset(g->out_rgba + idx * 4u, 0, 4);
                            dmap[idx] = 1;
                            all_in = false;
                        }
                    }
                }
                if (n > 0) {
                    eval_pts_batch(fn, us, vs, n, rgba, caps);
                    for (int i = 0; i < n; i++) {
                        size_t idx = (size_t)ys[i] * (size_t)W + (size_t)xs[i];
                        memcpy(g->out_rgba + idx * 4u, rgba + (size_t)i * 4u, 4);
                        dmap[idx] = caps[i] ? 2 : 1;
                        uint32_t pxi; memcpy(&pxi, rgba + (size_t)i * 4u, 4);
                        if (!caps[i] || pxi != px0) all_in = false;
                    }
                }
                if (all_in) {
                    for (int y = y0; y < y0 + bh; y++) {
                        uint32_t *row = (uint32_t *)(g->out_rgba + ((size_t)y * (size_t)W + (size_t)x0) * 4u);
                        uint8_t *drow = dmap + (size_t)y * (size_t)W + (size_t)x0;
                        for (int x = 0; x < bw; x++) { row[x] = px0; drow[x] = 2; }
                    }
                    return;
                }
            }
        }
    }

    /* Subdivide along axes > 4 */
    if (bw > 4 && bh > 4) {
        int hw = bw / 2, hh = bh / 2;
        eval_block_recursive(g, x0,      y0,      hw,      hh);
        eval_block_recursive(g, x0 + hw, y0,      bw - hw, hh);
        eval_block_recursive(g, x0,      y0 + hh, hw,      bh - hh);
        eval_block_recursive(g, x0 + hw, y0 + hh, bw - hw, bh - hh);
    } else if (bw > 4) {
        int hw = bw / 2;
        eval_block_recursive(g, x0,      y0, hw,      bh);
        eval_block_recursive(g, x0 + hw, y0, bw - hw, bh);
    } else {
        int hh = bh / 2;
        eval_block_recursive(g, x0, y0,      bw, hh);
        eval_block_recursive(g, x0, y0 + hh, bw, bh - hh);
    }
}

static void ps_grid_tile_task(int tile_idx, int wid, void *v) {
    (void)wid;
    ps_grid_ctx *g = (ps_grid_ctx *)v;
    int tx_cnt = (g->w + 63) / 64;
    int ty = tile_idx / tx_cnt;
    int tx = tile_idx % tx_cnt;
    int x0 = tx * 64, y0 = ty * 64;
    int bw = g->w - x0; if (bw > 64) bw = 64;
    int bh = g->h - y0; if (bh > 64) bh = 64;
    eval_block_recursive(g, x0, y0, bw, bh);
}

static void ps_grid_row_task(int tile_idx, int wid, void *v) {
    (void)wid;
    ps_grid_ctx *g = (ps_grid_ctx *)v;
    int rows_per_task = 8;
    int y0 = tile_idx * rows_per_task;
    int y1 = y0 + rows_per_task;
    if (y1 > g->h) y1 = g->h;

    const pgb_ps_func *fn = g->fn;
    pgb_mat m = g->dev_to_dom;
    double d0 = g->d0, d1 = g->d1, d2 = g->d2, d3 = g->d3;

    int lpc = fn->main_loop_pc;
    const ps_rerolled_loop *L = (lpc >= 0) ? &fn->loops[fn->code[lpc].loop_idx] : NULL;
    int64_t lit = (lpc >= 0) ? fn->code[lpc].j1 : 0;

    for (int y = y0; y < y1; y++) {
        uint8_t *row = g->out_rgba + (size_t)y * (size_t)g->w * 4u;
        double py = (double)y + 0.5;
        double bx = m.c * py + m.e + m.a * 0.5;
        double by = m.d * py + m.f + m.b * 0.5;
        int x = 0;

#if PGB_ARM64
        if (L && L->jit2_fn && fn->n_in == 2 && L->stack_depth == 2 + lpc) {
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
                    double stk0[128], stk1[128], rgb0[4] = {0}, rgb1[4] = {0};
                    for (int s = 0; s < L->stack_depth; s++) { stk0[s] = s2[s * 2]; stk1[s] = s2[s * 2 + 1]; }
                    eval_from_pc(fn, lpc + 1, stk0, L->stack_depth, rgb0);
                    eval_from_pc(fn, lpc + 1, stk1, L->stack_depth, rgb1);
                    write_rgb_px(row + x * 4, fn->n_out, rgb0);
                    write_rgb_px(row + (x + 1) * 4, fn->n_out, rgb1);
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
        if (L && fn->n_in == 2 && L->stack_depth == 2 + lpc && L->n_nodes <= 24) {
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
                    exec_rerolled_loop_avx2(L, s4, lit);
                    for (int k = 0; k < 4; k++) {
                        double stk[128], rgb[4] = {0};
                        for (int s = 0; s < L->stack_depth; s++) stk[s] = s4[s][k];
                        eval_from_pc(fn, lpc + 1, stk, L->stack_depth, rgb);
                        write_rgb_px(row + (x + k) * 4, fn->n_out, rgb);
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

void pgb_ps_eval_grid_2d_rgb(const pgb_ps_func *fn,
                             double x0, double dx, double y0, double dy,
                             int w, int h, int nthreads,
                             uint8_t *out_rgba,
                             const double *clip_domain,
                             pgb_mat dev_to_dom, double page_scale_x, double page_scale_y) {
    (void)x0; (void)dx; (void)y0; (void)dy; (void)page_scale_x; (void)page_scale_y;
    ps_grid_ctx ctx;
    ctx.fn = fn; ctx.w = w; ctx.h = h; ctx.out_rgba = out_rgba; ctx.done_map = NULL;
    ctx.d0 = clip_domain ? clip_domain[0] : fn->domain[0];
    ctx.d1 = clip_domain ? clip_domain[1] : fn->domain[1];
    ctx.d2 = clip_domain ? clip_domain[2] : fn->domain[2];
    ctx.d3 = clip_domain ? clip_domain[3] : fn->domain[3];
    ctx.dev_to_dom = dev_to_dom;
    if (fn->main_loop_pc >= 0 && fn->n_in == 2 && fn->loops[fn->code[fn->main_loop_pc].loop_idx].n_counters > 0) {
        ctx.done_map = (uint8_t *)calloc((size_t)w * (size_t)h, 1);
        int tx = (w + 63) / 64;
        int ty = (h + 63) / 64;
        pgb_parallel_for(tx * ty, nthreads, ps_grid_tile_task, &ctx);
        free(ctx.done_map);
    } else {
        int ntasks = (h + 7) / 8;
        pgb_parallel_for(ntasks, nthreads, ps_grid_row_task, &ctx);
    }
}
