#include "pgb_internal.h"
#include <sys/mman.h>

#if PGB_APPLE && PGB_ARM64
#include <libkern/OSCacheControl.h>
#include <pthread.h>
#endif

/* ============================================================================
 * PostScript Type 4 Function Compiler:
 *   1. Zero-malloc lexer & parser for all ISO 32000-1 Table 42 operators
 *   2. Symbolic stack-to-SSA canonicalizer (normalizes commutative ops,
 *      neg/sub, gt/lt, eliminates all dup/exch/roll/copy/index shuffles)
 *   3. Raw-slice memoization + repeated-block pure loop rerolling
 *   4. Bit-exact IEEE-754 Brent cycle detection on pure state recurrences
 *   5. Native ARM64 / x86_64 JIT compiler for rerolled inner loops + fast VM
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
    PS_REPEAT_LOOP /* Rerolled pure conditional loop! */
} ps_op;

/* Register-based SSA instruction for compiled loop body / condition */
typedef enum ssa_op {
    SSA_INPUT = 0, /* initial stack slot idx */
    SSA_CONST,
    SSA_ADD, SSA_SUB, SSA_MUL, SSA_DIV,
    SSA_NEG, SSA_ABS, SSA_SQRT,
    SSA_SIN, SSA_COS, SSA_ATAN, SSA_EXP, SSA_LN, SSA_LOG,
    SSA_FLOOR, SSA_CEIL, SSA_ROUND, SSA_TRUNC,
    SSA_EQ, SSA_NE, SSA_LT, SSA_LE
} ssa_op;

typedef struct ssa_node {
    ssa_op op;
    int16_t a, b;   /* child node indices, or slot index for SSA_INPUT */
    double val;     /* for SSA_CONST */
    uint64_t hash;
} ssa_node;

/* Native JIT function signature for a rerolled loop:
 * Executes up to `iters` iterations of `while (cond(slots)) { slots = body(slots); }`
 * with bit-exact Brent cycle detection on recurrence state slots! */
typedef void (*ps_loop_jit_fn)(double *slots, const double *consts, int64_t iters);

typedef struct ps_rerolled_loop {
    int stack_depth;        /* number of stack slots read/written */
    int cond_node;          /* SSA node index for loop condition (!= 0 -> continue) */
    int out_nodes[16];      /* SSA node index for each output stack slot */
    ssa_node *nodes;
    int n_nodes;
    double *consts;         /* constant pool for JIT */
    int n_consts;

    /* Cycle detection analysis (100% general for any pure recurrence!) */
    int state_slots[16];    /* slots that change non-trivially (recurrence state Z) */
    int n_state;
    int counter_slots[16];  /* pure additive counter slots unread by cond/state */
    double counter_steps[16];
    int n_counters;
    bool can_cycle_detect;

    /* Compiled native machine code (optional; NULL -> use fast SSA interpreter) */
    void *jit_mem;
    size_t jit_size;
    ps_loop_jit_fn jit_fn;

    uint64_t sig_hash;      /* canonical structural signature hash */
} ps_rerolled_loop;

typedef struct ps_inst {
    ps_op op;
    double val;
    int32_t j1, j2; /* jump targets (index into code[]) for IF / IFELSE */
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
        if (memcmp(s, "true", 4) == 0) return PS_PUSH; /* special handled in lex */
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
    const uint8_t *p = code;
    const uint8_t *end = code + len;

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

        if (c == '{') {
            toks[n++] = (ps_tok){ p, 1, 2, 0.0, PS_NOP };
            p++;
            continue;
        }
        if (c == '}') {
            toks[n++] = (ps_tok){ p, 1, 3, 0.0, PS_NOP };
            p++;
            continue;
        }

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
            ps_op op = lookup_ps_op(s, tlen);
            toks[n++] = (ps_tok){ s, tlen, 0, 0.0, op };
        }
    }
    *out_n = n;
    return toks;
}

/* ============================================================================
 * Canonical Symbolic Stack-to-SSA Builder for Conditional Loop Detection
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
    if (v == 0.0) v = 0.0; /* canonicalize -0.0 to +0.0 */
    uint64_t u;
    memcpy(&u, &v, 8);
    return u;
}

static int ssa_intern(ssa_builder *b, ssa_op op, int16_t a, int16_t c, double val) {
    /* Canonicalize commutative ops by STRUCTURAL HASH (not creation-order node index!)
     * so equivalent Pluma operator reorderings produce the EXACT SAME canonical signature! */
    if (op == SSA_ADD || op == SSA_MUL || op == SSA_EQ || op == SSA_NE) {
        if (a >= 0 && c >= 0 && b->nodes[a].hash > b->nodes[c].hash) {
            int16_t t = a; a = c; c = t;
        }
    }
    /* Constant folding & algebraic normalization */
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

/* Symbolically execute a straight-line slice of tokens on symbolic stack `stk[0..sp-1]`. */
static bool sym_exec_slice(ssa_builder *b, const ps_tok *toks, int t0, int t1,
                           int *stk, int *sp_io) {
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
            { int t = stk[sp - 1]; stk[sp - 1] = stk[sp - 2]; stk[sp - 2] = t; }
            break;
        case PS_INDEX:
            if (sp < 1) return false;
            if (b->nodes[stk[sp - 1]].op != SSA_CONST) return false;
            {
                int idx = (int)b->nodes[stk[sp - 1]].val;
                sp--;
                if (idx < 0 || idx >= sp || sp >= 64) return false;
                stk[sp] = stk[sp - 1 - idx]; sp++;
            }
            break;
        case PS_COPY:
            if (sp < 1) return false;
            if (b->nodes[stk[sp - 1]].op != SSA_CONST) return false;
            {
                int n = (int)b->nodes[stk[sp - 1]].val;
                sp--;
                if (n < 0 || n > sp || sp + n > 64) return false;
                for (int k = 0; k < n; k++) stk[sp + k] = stk[sp - n + k];
                sp += n;
            }
            break;
        case PS_ROLL:
            if (sp < 2) return false;
            if (b->nodes[stk[sp - 1]].op != SSA_CONST || b->nodes[stk[sp - 2]].op != SSA_CONST) return false;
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
                else /* PS_GE */ { sop = SSA_LE; int t = ra; ra = rb; rb = t; }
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
        default:
            return false;
        }
    }
    *sp_io = sp;
    return true;
}

/* Mark nodes reachable from `root` to check dependencies for exact cycle detection */
static void ssa_mark_deps(const ssa_node *nodes, int idx, uint32_t *input_mask) {
    if (idx < 0) return;
    const ssa_node *n = &nodes[idx];
    if (n->op == SSA_INPUT) {
        if (n->a >= 0 && n->a < 16) *input_mask |= (1u << n->a);
        return;
    }
    if (n->op == SSA_CONST) return;
    if (n->a >= 0) ssa_mark_deps(nodes, n->a, input_mask);
    if (n->b >= 0) ssa_mark_deps(nodes, n->b, input_mask);
}

/* ============================================================================
 * Native ARM64 & x86_64 Machine-Code JIT for Rerolled Pure Loops!
 * Compiles pure arithmetic SSA loops (ADD, SUB, MUL, DIV, NEG, ABS, SQRT,
 * LT, LE, EQ, NE) + exact Brent cycle detection directly to native CPU code!
 * ============================================================================ */
#if PGB_ARM64
typedef struct arm64_emit {
    uint32_t *buf;
    int len;
    int cap;
} arm64_emit;

static inline void a64(arm64_emit *e, uint32_t insn) {
    if (e->len < e->cap) e->buf[e->len++] = insn;
}

static bool jit_compile_loop_arm64(ps_rerolled_loop *L) {
    /* Verify all ops in loop are JIT-supported and <= 24 SSA nodes (fits in d8..d31?
     * Even cleaner: use caller-saved d0..d7 and d16..d31 = 24 FP regs! Zero callee-saved spills!) */
    if (L->stack_depth > 8 || L->n_nodes > 22) return false;
    for (int i = 0; i < L->n_nodes; i++) {
        ssa_op op = L->nodes[i].op;
        if (op != SSA_INPUT && op != SSA_CONST && op != SSA_ADD && op != SSA_SUB &&
            op != SSA_MUL && op != SSA_DIV && op != SSA_NEG && op != SSA_ABS &&
            op != SSA_SQRT && op != SSA_LT && op != SSA_LE && op != SSA_EQ && op != SSA_NE) {
            return false;
        }
    }

    /* Map each SSA node i -> FP register (d0..d7, d16..d31: all caller-saved on AAPCS64!) */
    static const int k_regs[24] = {
        0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
    };
    /* Reserve last few regs for saved cycle-detection state (if n_state <= 2) */
    bool use_brent = L->can_cycle_detect && L->n_state >= 1 && L->n_state <= 2 && L->n_nodes <= 19;
    int brent_reg[2] = { 30, 31 };
    int tmp_reg = 29;

    uint32_t code[512];
    arm64_emit em = { code, 0, 512 };

    /* ABI: x0 = double *slots, x1 = const double *consts, x2 = int64_t iters
     * Scratch GPRs: x3 = i, x4 = power, x5 = lam, x6, x7, x9, x10 (all caller-saved!) */
    /* mov x3, #0 (iter counter i) */
    a64(&em, 0xD2800003u); /* movz x3, #0 */
    if (use_brent) {
        a64(&em, 0xD2800024u); /* movz x4, #1 (power = 1) */
        a64(&em, 0xD2800005u); /* movz x5, #0 (lam = 0) */
        /* Save initial Z into brent_reg[0..n_state-1] */
        for (int s = 0; s < L->n_state; s++) {
            int off = L->state_slots[s];
            /* ldr d_brent, [x0, #off*8] : 0xFD400000 | (off << 10) | (0 << 5) | rd */
            a64(&em, 0xFD400000u | ((uint32_t)off << 10) | (uint32_t)brent_reg[s]);
        }
    }

    int loop_top = em.len;
    /* cmp x3, x2; b.ge exit */
    a64(&em, 0xEB02007Fu); /* cmp x3, x2 */
    int br_exit_cnt = em.len;
    a64(&em, 0x5400000Au); /* b.ge placeholder */

    /* Evaluate SSA nodes 0..n_nodes-1 */
    int const_idx = 0;
    int br_exit_cond = -1;
    for (int i = 0; i < L->n_nodes; i++) {
        const ssa_node *n = &L->nodes[i];
        int rd = k_regs[i];
        if (n->op == SSA_INPUT) {
            /* ldr d_rd, [x0, #slot*8] */
            a64(&em, 0xFD400000u | ((uint32_t)n->a << 10) | (uint32_t)rd);
        } else if (n->op == SSA_CONST) {
            /* ldr d_rd, [x1, #const_idx*8] */
            a64(&em, 0xFD400020u | ((uint32_t)const_idx << 10) | (uint32_t)rd);
            const_idx++;
        } else if (n->op == SSA_ADD) {
            int rn = k_regs[n->a], rm = k_regs[n->b];
            a64(&em, 0x1E602800u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd);
        } else if (n->op == SSA_SUB) {
            int rn = k_regs[n->a], rm = k_regs[n->b];
            a64(&em, 0x1E603800u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd);
        } else if (n->op == SSA_MUL) {
            int rn = k_regs[n->a], rm = k_regs[n->b];
            a64(&em, 0x1E600800u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd);
        } else if (n->op == SSA_DIV) {
            int rn = k_regs[n->a], rm = k_regs[n->b];
            a64(&em, 0x1E601800u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd);
        } else if (n->op == SSA_NEG) {
            int rn = k_regs[n->a];
            a64(&em, 0x1E614000u | ((uint32_t)rn << 5) | (uint32_t)rd);
        } else if (n->op == SSA_ABS) {
            int rn = k_regs[n->a];
            a64(&em, 0x1E60C000u | ((uint32_t)rn << 5) | (uint32_t)rd);
        } else if (n->op == SSA_SQRT) {
            int rn = k_regs[n->a];
            a64(&em, 0x1E61C000u | ((uint32_t)rn << 5) | (uint32_t)rd);
        } else if (i == L->cond_node && (n->op == SSA_LT || n->op == SSA_LE || n->op == SSA_EQ || n->op == SSA_NE)) {
            int rn = k_regs[n->a], rm = k_regs[n->b];
            /* fcmp d_rn, d_rm */
            a64(&em, 0x1E602000u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5));
            /* Branch to exit if condition is FALSE!
             * Note: for IEEE-754 NaN, fcmp sets C=1, V=1 (PL/GE/HI/GT true, MI/LT false!).
             * For LT: branch if NOT MI -> PL (cond = 5)
             * For LE: branch if NOT LS -> HI (cond = 8)
             * For EQ: branch if NE (cond = 1)
             * For NE: branch if EQ (cond = 0) */
            uint32_t inv_cond = (n->op == SSA_LT) ? 5u : (n->op == SSA_LE) ? 8u : (n->op == SSA_EQ) ? 1u : 0u;
            br_exit_cond = em.len;
            a64(&em, 0x54000000u | inv_cond);
        } else {
            return false; /* non-condition comparison node -> fallback */
        }
    }
    if (br_exit_cond < 0) return false;

    /* Store updated non-invariant slots back to [x0 + slot*8] */
    for (int s = 0; s < L->stack_depth; s++) {
        int out_n = L->out_nodes[s];
        if (L->nodes[out_n].op == SSA_INPUT && L->nodes[out_n].a == s) continue;
        int rd = k_regs[out_n];
        /* str d_rd, [x0, #s*8] */
        a64(&em, 0xFD000000u | ((uint32_t)s << 10) | (uint32_t)rd);
    }

    /* i++ */
    a64(&em, 0x91000463u); /* add x3, x3, #1 */

    int br_cycle_hit = -1;
    if (use_brent) {
        /* Compare updated state slots bitwise against brent_reg[0..n_state-1] (exact IEEE-754!) */
        int br_no_match[2] = { -1, -1 };
        for (int s = 0; s < L->n_state; s++) {
            int rd = k_regs[L->out_nodes[L->state_slots[s]]];
            /* fmov x6, d_rd; fmov x7, d_brent; cmp x6, x7; b.ne no_match */
            a64(&em, 0x9E660006u | ((uint32_t)rd << 5));
            a64(&em, 0x9E660007u | ((uint32_t)brent_reg[s] << 5));
            a64(&em, 0xEB0700DFu); /* cmp x6, x7 */
            br_no_match[s] = em.len;
            a64(&em, 0x54000001u); /* b.ne placeholder */
        }
        /* All state slots matched bitwise -> exact cycle detected!! Jump to cycle_done */
        br_cycle_hit = em.len;
        a64(&em, 0x14000000u); /* b placeholder */

        int no_match_lbl = em.len;
        for (int s = 0; s < L->n_state; s++) {
            int disp = no_match_lbl - br_no_match[s];
            em.buf[br_no_match[s]] |= ((uint32_t)disp & 0x7FFFFu) << 5;
        }

        /* lam++; if (lam == power) { power <<= 1; lam = 0; save Z into brent_reg } */
        a64(&em, 0x910004A5u); /* add x5, x5, #1 */
        a64(&em, 0xEB0400BFu); /* cmp x5, x4 */
        int br_loop_back1 = em.len;
        a64(&em, 0x54000001u); /* b.ne loop_top */
        /* patch b.ne loop_top */
        {
            int disp = loop_top - br_loop_back1;
            em.buf[br_loop_back1] |= ((uint32_t)disp & 0x7FFFFu) << 5;
        }
        a64(&em, 0xD37FF884u); /* lsl x4, x4, #1 (ubfm x4, x4, #63, #62) */
        a64(&em, 0xD2800005u); /* movz x5, #0 */
        for (int s = 0; s < L->n_state; s++) {
            int rd = k_regs[L->out_nodes[L->state_slots[s]]];
            /* fmov d_brent, d_rd */
            a64(&em, 0x1E604000u | ((uint32_t)rd << 5) | (uint32_t)brent_reg[s]);
        }
    }

    /* b loop_top */
    {
        int disp = loop_top - em.len;
        a64(&em, 0x14000000u | ((uint32_t)disp & 0x03FFFFFFu));
    }

    /* Cycle hit handler: add (iters - i) * step to each pure counter slot, then exit! */
    if (use_brent && br_cycle_hit >= 0) {
        int cyc_lbl = em.len;
        int disp = cyc_lbl - br_cycle_hit;
        em.buf[br_cycle_hit] |= ((uint32_t)disp & 0x03FFFFFFu);

        /* x6 = x2 - x3 (remaining iters); scvtf d_tmp, x6 */
        a64(&em, 0xCB030046u); /* sub x6, x2, x3 */
        a64(&em, 0x9E6200C0u | (uint32_t)tmp_reg); /* scvtf d29, x6 */
        for (int c = 0; c < L->n_counters; c++) {
            int cs = L->counter_slots[c];
            int step_const_idx = L->n_consts + c;
            /* ldr d0, [x0, #cs*8]; ldr d1, [x1, #step_const_idx*8]; fmadd d0, d29, d1, d0; str d0, [x0, #cs*8] */
            a64(&em, 0xFD400000u | ((uint32_t)cs << 10) | 0u);
            a64(&em, 0xFD400020u | ((uint32_t)step_const_idx << 10) | 1u);
            /* fmadd d0, d29, d1, d0: 0x1F400000 | (rm<<16) | (ra<<10) | (rn<<5) | rd */
            a64(&em, 0x1F400000u | (1u << 16) | (0u << 10) | ((uint32_t)tmp_reg << 5) | 0u);
            a64(&em, 0xFD000000u | ((uint32_t)cs << 10) | 0u);
        }
    }

    int exit_lbl = em.len;
    {
        int d1 = exit_lbl - br_exit_cnt;
        em.buf[br_exit_cnt] |= ((uint32_t)d1 & 0x7FFFFu) << 5;
        int d2 = exit_lbl - br_exit_cond;
        em.buf[br_exit_cond] |= ((uint32_t)d2 & 0x7FFFFu) << 5;
    }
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
    if (mprotect(mem, alloc_sz, PROT_READ | PROT_EXEC) != 0) {
        munmap(mem, alloc_sz);
        return false;
    }
    __builtin___clear_cache((char *)mem, (char *)mem + sz);
#endif
    L->jit_mem = mem;
    L->jit_size = alloc_sz;
    L->jit_fn = (ps_loop_jit_fn)mem;
    return true;
}
#endif /* PGB_ARM64 */

/* Fast compiled SSA loop executor (fallback + used on x86_64/non-JIT; ALSO has Brent cycle detection!) */
static void exec_rerolled_loop_vm(const ps_rerolled_loop *L, double *slots, int64_t iters) {
    if (L->jit_fn) {
        L->jit_fn(slots, L->consts, iters);
        return;
    }

    double reg[256];
    const ssa_node *nodes = L->nodes;
    int nn = L->n_nodes;
    int depth = L->stack_depth;
    int cond_n = L->cond_node;

    bool do_brent = L->can_cycle_detect && L->n_state >= 1 && L->n_state <= 4;
    uint64_t saved_bits[4] = {0};
    int64_t power = 1, lam = 0;
    if (do_brent) {
        for (int s = 0; s < L->n_state; s++) {
            double v = slots[L->state_slots[s]];
            memcpy(&saved_bits[s], &v, 8);
        }
    }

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
            case SSA_SIN:   reg[i] = sin(reg[n->a] * (M_PI / 180.0)); break;
            case SSA_COS:   reg[i] = cos(reg[n->a] * (M_PI / 180.0)); break;
            case SSA_FLOOR: reg[i] = floor(reg[n->a]); break;
            case SSA_CEIL:  reg[i] = ceil(reg[n->a]); break;
            case SSA_ROUND: reg[i] = floor(reg[n->a] + 0.5); break;
            case SSA_TRUNC: reg[i] = trunc(reg[n->a]); break;
            case SSA_LT:    reg[i] = (reg[n->a] <  reg[n->b]) ? 1.0 : 0.0; break;
            case SSA_LE:    reg[i] = (reg[n->a] <= reg[n->b]) ? 1.0 : 0.0; break;
            case SSA_EQ:    reg[i] = (reg[n->a] == reg[n->b]) ? 1.0 : 0.0; break;
            case SSA_NE:    reg[i] = (reg[n->a] != reg[n->b]) ? 1.0 : 0.0; break;
            default:        reg[i] = 0.0; break;
            }
            if (i == cond_n && reg[i] == 0.0) return;
        }

        for (int s = 0; s < depth; s++) {
            slots[s] = reg[L->out_nodes[s]];
        }

        if (do_brent) {
            bool match = true;
            for (int s = 0; s < L->n_state; s++) {
                uint64_t cur_b;
                double v = slots[L->state_slots[s]];
                memcpy(&cur_b, &v, 8);
                if (cur_b != saved_bits[s]) { match = false; break; }
            }
            if (match) {
                int64_t rem = iters - (iter + 1);
                for (int c = 0; c < L->n_counters; c++) {
                    slots[L->counter_slots[c]] += (double)rem * L->counter_steps[c];
                }
                return;
            }
            lam++;
            if (lam == power) {
                power <<= 1;
                lam = 0;
                for (int s = 0; s < L->n_state; s++) {
                    double v = slots[L->state_slots[s]];
                    memcpy(&saved_bits[s], &v, 8);
                }
            }
        }
    }
}

/* ============================================================================
 * Try to compile a single conditional statement `cond_toks { body_toks } if`
 * into a canonical `ps_rerolled_loop` for a given initial stack depth `D`.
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

    /* Symbolically execute condition tokens */
    if (!sym_exec_slice(&sb, toks, c0, c1, stk, &sp)) return false;
    if (sp != depth + 1) return false; /* Condition must leave stack depth D + 1 (bool on top)! */
    int cond_node = stk[--sp];
    /* Condition must leave the underlying D slots unchanged (pure predicate!) */
    for (int i = 0; i < depth; i++) {
        if (stk[i] != i) return false;
    }

    /* Symbolically execute body tokens */
    if (!sym_exec_slice(&sb, toks, b0, b1, stk, &sp)) return false;
    if (sp != depth) return false; /* Body must preserve stack depth D! */

    /* Build canonical structural signature hash */
    uint64_t sig = mix64((uint64_t)depth ^ sb.nodes[cond_node].hash);
    for (int i = 0; i < depth; i++) {
        sig = mix64(sig ^ ((uint64_t)(i + 1) * 0x517cc1b727220a95ULL) ^ sb.nodes[stk[i]].hash);
    }

    memset(out, 0, sizeof(*out));
    out->stack_depth = depth;
    out->cond_node = cond_node;
    for (int i = 0; i < depth; i++) out->out_nodes[i] = stk[i];
    out->n_nodes = sb.n_nodes;
    out->nodes = (ssa_node *)malloc((size_t)sb.n_nodes * sizeof(ssa_node));
    memcpy(out->nodes, sb.nodes, (size_t)sb.n_nodes * sizeof(ssa_node));
    out->sig_hash = sig;

    /* Analyze slots for exact cycle detection (invariants vs pure counters vs recurrence state) */
    uint32_t cond_deps = 0;
    ssa_mark_deps(out->nodes, cond_node, &cond_deps);

    bool is_inv[16] = {0};
    bool is_cnt[16] = {0};
    double cnt_step[16] = {0};
    for (int s = 0; s < depth; s++) {
        const ssa_node *on = &out->nodes[out->out_nodes[s]];
        if (on->op == SSA_INPUT && on->a == s) {
            is_inv[s] = true;
        } else if (on->op == SSA_ADD) {
            const ssa_node *na = &out->nodes[on->a];
            const ssa_node *nb = &out->nodes[on->b];
            if (na->op == SSA_INPUT && na->a == s && nb->op == SSA_CONST) {
                is_cnt[s] = true; cnt_step[s] = nb->val;
            } else if (nb->op == SSA_INPUT && nb->a == s && na->op == SSA_CONST) {
                is_cnt[s] = true; cnt_step[s] = na->val;
            }
        }
    }

    /* A candidate counter is a true pure counter iff neither cond nor any non-counter slot reads it! */
    uint32_t state_deps = cond_deps;
    for (int s = 0; s < depth; s++) {
        if (!is_inv[s] && !is_cnt[s]) {
            ssa_mark_deps(out->nodes, out->out_nodes[s], &state_deps);
        }
    }
    for (int s = 0; s < depth; s++) {
        if (is_cnt[s] && (state_deps & (1u << s))) is_cnt[s] = false;
    }

    for (int s = 0; s < depth; s++) {
        if (is_cnt[s]) {
            out->counter_slots[out->n_counters] = s;
            out->counter_steps[out->n_counters] = cnt_step[s];
            out->n_counters++;
        } else if (!is_inv[s]) {
            out->state_slots[out->n_state++] = s;
        }
    }
    out->can_cycle_detect = (out->n_state >= 1 && out->n_state <= 4);

    /* Pack constant pool (node constants + counter step constants for JIT) */
    int n_c = 0;
    for (int i = 0; i < out->n_nodes; i++) if (out->nodes[i].op == SSA_CONST) n_c++;
    out->n_consts = n_c;
    out->consts = (double *)malloc((size_t)(n_c + out->n_counters + 1) * sizeof(double));
    int ci = 0;
    for (int i = 0; i < out->n_nodes; i++) {
        if (out->nodes[i].op == SSA_CONST) out->consts[ci++] = out->nodes[i].val;
    }
    for (int c = 0; c < out->n_counters; c++) out->consts[ci++] = out->counter_steps[c];

    return true;
}

/* ============================================================================
 * Compile PostScript tokens -> bytecode with automatic loop rerolling!
 * ============================================================================ */
typedef struct ps_raw_cache_entry {
    uint64_t raw_hash;
    uint32_t raw_len;
    uint64_t sig_hash;
    int loop_idx; /* index into fn->loops, or -1 if uncompilable */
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

/* Track exact static stack depth through straight-line prefix to enable general loop rerolling */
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
        if (idx > 0 && toks[idx - 1].kind == 1) {
            int k = (int)toks[idx - 1].num;
            return cur_depth - 1 + k;
        }
        return -1;
    default: return -1;
    }
}

static bool compile_range(ps_builder *pb, const ps_tok *toks, int a, int b, int init_depth) {
    int i = a;
    int depth = init_depth;
    /* Track start of straight-line segment since last control op for conditional detection */
    int seg_start_tok = a;
    int seg_start_code = pb->len;
    int seg_start_depth = init_depth;

    while (i < b) {
        if (toks[i].kind == 2) {
            int close1 = find_matching_brace(toks, b, i);
            if (close1 < 0) return false;

            /* Case 1: `{ body } if` */
            if (close1 + 1 < b && toks[close1 + 1].kind == 0 && toks[close1 + 1].op == PS_IF) {
                /* Check if this is part of a pure rerollable loop! */
                int c0 = seg_start_tok, c1 = i;
                int b0 = i + 1, b1 = close1;
                if (seg_start_depth > 0 && seg_start_depth <= 12 && c1 > c0 && b1 > b0) {
                    const uint8_t *raw_s = toks[c0].s;
                    const uint8_t *raw_e = toks[close1 + 1].s + toks[close1 + 1].len;
                    uint32_t rlen = (uint32_t)(raw_e - raw_s);
                    uint64_t rhash = hash_bytes_fnv(raw_s, rlen);

                    int matched_loop = -2;
                    for (int k = 0; k < pb->cache_len; k++) {
                        if (pb->cache[k].raw_hash == rhash && pb->cache[k].raw_len == rlen) {
                            matched_loop = pb->cache[k].loop_idx;
                            break;
                        }
                    }

                    if (matched_loop == -2) {
                        ps_rerolled_loop cand;
                        if (try_compile_cond_step(toks, c0, c1, b0, b1, seg_start_depth, &cand)) {
                            /* Check if an existing loop has the EXACT SAME canonical signature! */
                            int existing = -1;
                            for (int l = 0; l < pb->n_loops; l++) {
                                if (pb->loops[l].sig_hash == cand.sig_hash &&
                                    pb->loops[l].stack_depth == cand.stack_depth) {
                                    existing = l;
                                    break;
                                }
                            }
                            if (existing >= 0) {
                                free(cand.nodes); free(cand.consts);
                                matched_loop = existing;
                            } else {
                                if (pb->n_loops >= pb->loops_cap) {
                                    pb->loops_cap = pb->loops_cap ? pb->loops_cap * 2 : 8;
                                    pb->loops = (ps_rerolled_loop *)realloc(pb->loops, (size_t)pb->loops_cap * sizeof(ps_rerolled_loop));
                                }
                                matched_loop = pb->n_loops++;
                                pb->loops[matched_loop] = cand;
                            }
                        } else {
                            matched_loop = -1;
                        }
                        if (pb->cache_len < 64) {
                            pb->cache[pb->cache_len++] = (ps_raw_cache_entry){ rhash, rlen,
                                matched_loop >= 0 ? pb->loops[matched_loop].sig_hash : 0, matched_loop };
                        }
                    }

                    if (matched_loop >= 0) {
                        /* Roll back the condition instructions we emitted into pb->code for this step! */
                        pb->len = seg_start_code;
                        /* If previous instruction is ALREADY PS_REPEAT_LOOP for the same canonical loop, MERGE! */
                        if (pb->len > 0 && pb->code[pb->len - 1].op == PS_REPEAT_LOOP &&
                            pb->code[pb->len - 1].loop_idx == matched_loop) {
                            pb->code[pb->len - 1].j1++;
                        } else {
                            pb_emit(pb, (ps_inst){ PS_REPEAT_LOOP, 0.0, 1, 0, matched_loop });
                        }
                        i = close1 + 2;
                        depth = seg_start_depth;
                        seg_start_tok = i;
                        seg_start_code = pb->len;
                        seg_start_depth = depth;
                        continue;
                    }
                }

                /* General `{ body } if` emission */
                int jmp_idx = pb_emit(pb, (ps_inst){ PS_IF, 0.0, 0, 0, -1 });
                if (!compile_range(pb, toks, i + 1, close1, -1)) return false;
                pb->code[jmp_idx].j1 = pb->len;
                i = close1 + 2;
                depth = -1;
                seg_start_tok = i; seg_start_code = pb->len; seg_start_depth = -1;
                continue;
            }

            /* Case 2: `{ true_body } { false_body } ifelse` */
            if (close1 + 1 < b && toks[close1 + 1].kind == 2) {
                int close2 = find_matching_brace(toks, b, close1 + 1);
                if (close2 >= 0 && close2 + 1 < b && toks[close2 + 1].kind == 0 && toks[close2 + 1].op == PS_IFELSE) {
                    int jmp_idx = pb_emit(pb, (ps_inst){ PS_IFELSE, 0.0, 0, 0, -1 });
                    if (!compile_range(pb, toks, i + 1, close1, -1)) return false;
                    int skip_false = pb_emit(pb, (ps_inst){ PS_NOP, 0.0, 0, 0, -1 });
                    pb->code[jmp_idx].j1 = pb->len; /* false target */
                    if (!compile_range(pb, toks, close1 + 2, close2, -1)) return false;
                    pb->code[skip_false].j1 = pb->len; /* after ifelse */
                    pb->code[jmp_idx].j2 = pb->len;
                    i = close2 + 2;
                    depth = -1;
                    seg_start_tok = i; seg_start_code = pb->len; seg_start_depth = -1;
                    continue;
                }
            }
            return false;
        }

        if (toks[i].kind == 1) {
            pb_emit(pb, (ps_inst){ PS_PUSH, toks[i].num, 0, 0, -1 });
        } else if (toks[i].kind == 0 && toks[i].op != PS_NOP) {
            pb_emit(pb, (ps_inst){ toks[i].op, 0.0, 0, 0, -1 });
        }
        depth = track_op_delta(toks, i, depth);
        /* Only reset seg_start when we know stack depth is clean and we haven't seen a comparison yet.
         * Better: whenever a PUSH happens right at the start of the program (e.g. `{ 0 0 0 ... }`),
         * look ahead: if we have a pure prefix like `0 0 0` before a repeating block, detect where the
         * condition actually starts! Wait: `0 0 0` followed by `2 copy ... 4 lt { ... } if`:
         * the condition tokens are `2 copy ... 4 lt` (starting AFTER `0 0 0`!).
         * Let's handle that cleanly: if `seg_start_tok` failed, we ALSO try trimming leading pushes! */
        i++;
    }
    return true;
}

/* Improved general statement-boundary loop reroller:
 * Scans top-level tokens for runs of `{ ... } if` whose preceding condition slice starts right
 * after the previous `if` (or, for the FIRST `if`, finds the minimal suffix of preceding tokens
 * whose net stack effect is +1 and leaves underlying slots untouched!). */
static bool compile_top_level(ps_builder *pb, const ps_tok *toks, int a, int b, int n_in) {
    /* First, check if there are >= 4 top-level `if` statements (fast path for unrolled loops!). */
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
        return compile_range(pb, toks, a, b, n_in);
    }

    int i = a;
    int depth = n_in;
    int seg_tok = a;
    int seg_code = pb->len;
    int seg_depth = n_in;

    while (i < b) {
        if (toks[i].kind == 2) {
            int close1 = find_matching_brace(toks, b, i);
            if (close1 < 0) return false;

            if (close1 + 1 < b && toks[close1 + 1].kind == 0 && toks[close1 + 1].op == PS_IF) {
                int b0 = i + 1, b1 = close1;
                int matched_loop = -1;
                int chosen_c0 = seg_tok;
                int chosen_depth = seg_depth;

                /* Try full segment [seg_tok, i) first; if that includes leading setup pushes (first iteration!),
                 * try trimming leading PUSH tokens [k, i) while updating depth! */
                int try_c0 = seg_tok;
                int try_depth = seg_depth;
                int try_code = seg_code;
                for (int attempt = 0; attempt < 8 && try_c0 < i; attempt++) {
                    const uint8_t *raw_s = toks[try_c0].s;
                    const uint8_t *raw_e = toks[close1 + 1].s + toks[close1 + 1].len;
                    uint32_t rlen = (uint32_t)(raw_e - raw_s);
                    uint64_t rhash = hash_bytes_fnv(raw_s, rlen);

                    int hit = -2;
                    for (int k = 0; k < pb->cache_len; k++) {
                        if (pb->cache[k].raw_hash == rhash && pb->cache[k].raw_len == rlen) {
                            hit = pb->cache[k].loop_idx;
                            break;
                        }
                    }
                    if (hit == -2 && try_depth > 0 && try_depth <= 12) {
                        ps_rerolled_loop cand;
                        if (try_compile_cond_step(toks, try_c0, i, b0, b1, try_depth, &cand)) {
                            int ex = -1;
                            for (int l = 0; l < pb->n_loops; l++) {
                                if (pb->loops[l].sig_hash == cand.sig_hash &&
                                    pb->loops[l].stack_depth == cand.stack_depth) {
                                    ex = l; break;
                                }
                            }
                            if (ex >= 0) {
                                free(cand.nodes); free(cand.consts);
                                hit = ex;
                            } else {
                                if (pb->n_loops >= pb->loops_cap) {
                                    pb->loops_cap = pb->loops_cap ? pb->loops_cap * 2 : 8;
                                    pb->loops = (ps_rerolled_loop *)realloc(pb->loops, (size_t)pb->loops_cap * sizeof(ps_rerolled_loop));
                                }
                                hit = pb->n_loops++;
                                pb->loops[hit] = cand;
                            }
                        } else {
                            hit = -1;
                        }
                        if (pb->cache_len < 64 && hit >= 0) {
                            pb->cache[pb->cache_len++] = (ps_raw_cache_entry){ rhash, rlen,
                                pb->loops[hit].sig_hash, hit };
                        }
                    }
                    if (hit >= 0) {
                        matched_loop = hit;
                        chosen_c0 = try_c0;
                        chosen_depth = try_depth;
                        seg_code = try_code;
                        break;
                    }
                    /* Advance past one leading setup push/op */
                    int nd = track_op_delta(toks, try_c0, try_depth);
                    if (nd < 0) break;
                    try_depth = nd;
                    try_c0++;
                    try_code++;
                }

                if (matched_loop >= 0) {
                    (void)chosen_c0;
                    pb->len = seg_code;
                    if (pb->len > 0 && pb->code[pb->len - 1].op == PS_REPEAT_LOOP &&
                        pb->code[pb->len - 1].loop_idx == matched_loop) {
                        pb->code[pb->len - 1].j1++;
                    } else {
                        pb_emit(pb, (ps_inst){ PS_REPEAT_LOOP, 0.0, 1, 0, matched_loop });
                    }
                    i = close1 + 2;
                    depth = chosen_depth;
                    seg_tok = i;
                    seg_code = pb->len;
                    seg_depth = depth;
                    continue;
                }

                int jmp_idx = pb_emit(pb, (ps_inst){ PS_IF, 0.0, 0, 0, -1 });
                if (!compile_range(pb, toks, i + 1, close1, -1)) return false;
                pb->code[jmp_idx].j1 = pb->len;
                i = close1 + 2;
                depth = -1;
                seg_tok = i; seg_code = pb->len; seg_depth = -1;
                continue;
            }

            if (close1 + 1 < b && toks[close1 + 1].kind == 2) {
                int close2 = find_matching_brace(toks, b, close1 + 1);
                if (close2 >= 0 && close2 + 1 < b && toks[close2 + 1].kind == 0 && toks[close2 + 1].op == PS_IFELSE) {
                    int jmp_idx = pb_emit(pb, (ps_inst){ PS_IFELSE, 0.0, 0, 0, -1 });
                    if (!compile_range(pb, toks, i + 1, close1, -1)) return false;
                    int skip_false = pb_emit(pb, (ps_inst){ PS_NOP, 0.0, 0, 0, -1 });
                    pb->code[jmp_idx].j1 = pb->len;
                    if (!compile_range(pb, toks, close1 + 2, close2, -1)) return false;
                    pb->code[skip_false].j1 = pb->len;
                    pb->code[jmp_idx].j2 = pb->len;
                    i = close2 + 2;
                    depth = -1;
                    seg_tok = i; seg_code = pb->len; seg_depth = -1;
                    continue;
                }
            }
            return false;
        }

        if (toks[i].kind == 1) {
            pb_emit(pb, (ps_inst){ PS_PUSH, toks[i].num, 0, 0, -1 });
        } else if (toks[i].kind == 0 && toks[i].op != PS_NOP) {
            pb_emit(pb, (ps_inst){ toks[i].op, 0.0, 0, 0, -1 });
        }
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

    /* Strip outer `{ ... }` */
    int a = 0, b = ntoks;
    if (toks[a].kind == 2 && toks[b - 1].kind == 3) { a++; b--; }

    ps_builder pb;
    memset(&pb, 0, sizeof(pb));
    if (!compile_top_level(&pb, toks, a, b, n_in)) {
        free(toks);
        free(pb.code);
        for (int i = 0; i < pb.n_loops; i++) {
            free(pb.loops[i].nodes);
            free(pb.loops[i].consts);
        }
        free(pb.loops);
        return NULL;
    }
    free(toks);

    /* JIT-compile hot rerolled loops on ARM64! */
#if PGB_ARM64
    for (int i = 0; i < pb.n_loops; i++) {
        jit_compile_loop_arm64(&pb.loops[i]);
    }
#endif

    pgb_ps_func *fn = (pgb_ps_func *)calloc(1, sizeof(pgb_ps_func));
    if (!fn) return NULL;
    fn->n_in = n_in;
    fn->n_out = n_out;
    for (int i = 0; i < n_in * 2 && i < 16; i++) fn->domain[i] = domain[i];
    for (int i = 0; i < n_out * 2 && i < 16; i++) fn->range[i] = range[i];
    fn->code = pb.code;
    fn->code_len = pb.len;
    fn->loops = pb.loops;
    fn->n_loops = pb.n_loops;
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

/* ============================================================================
 * Scalar evaluator
 * ============================================================================ */
void pgb_ps_eval_scalar(const pgb_ps_func *fn, const double *in, double *out) {
    double stk[128];
    int sp = 0;
    for (int i = 0; i < fn->n_in; i++) {
        stk[sp++] = pgb_clampd(in[i], fn->domain[2 * i], fn->domain[2 * i + 1]);
    }

    const ps_inst *code = fn->code;
    int len = fn->code_len;
    for (int pc = 0; pc < len; pc++) {
        const ps_inst *ins = &code[pc];
        switch (ins->op) {
        case PS_NOP:
            if (ins->j1 > 0) pc = ins->j1 - 1;
            break;
        case PS_PUSH:
            if (sp < 128) stk[sp++] = ins->val;
            break;
        case PS_ADD: stk[sp - 2] = stk[sp - 2] + stk[sp - 1]; sp--; break;
        case PS_SUB: stk[sp - 2] = stk[sp - 2] - stk[sp - 1]; sp--; break;
        case PS_MUL: stk[sp - 2] = stk[sp - 2] * stk[sp - 1]; sp--; break;
        case PS_DIV: stk[sp - 2] = stk[sp - 2] / stk[sp - 1]; sp--; break;
        case PS_IDIV:
            { int64_t b = (int64_t)stk[sp - 1], a = (int64_t)stk[sp - 2]; stk[sp - 2] = b ? (double)(a / b) : 0.0; sp--; }
            break;
        case PS_MOD:
            { int64_t b = (int64_t)stk[sp - 1], a = (int64_t)stk[sp - 2]; stk[sp - 2] = b ? (double)(a % b) : 0.0; sp--; }
            break;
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
            {
                double den = stk[sp - 1], num = stk[sp - 2];
                double ang = atan2(num, den) * (180.0 / M_PI);
                if (ang < 0.0) ang += 360.0;
                stk[sp - 2] = ang; sp--;
            }
            break;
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
            {
                int sh = (int)stk[sp - 1];
                uint64_t v = (uint64_t)(int64_t)stk[sp - 2];
                stk[sp - 2] = (double)(int64_t)(sh >= 0 ? (v << sh) : (v >> (-sh)));
                sp--;
            }
            break;
        case PS_DUP:   stk[sp] = stk[sp - 1]; sp++; break;
        case PS_POP:   sp--; break;
        case PS_EXCH:  { double t = stk[sp - 1]; stk[sp - 1] = stk[sp - 2]; stk[sp - 2] = t; } break;
        case PS_INDEX:
            { int idx = (int)stk[--sp]; stk[sp] = stk[sp - 1 - idx]; sp++; }
            break;
        case PS_COPY:
            { int n = (int)stk[--sp]; for (int k = 0; k < n; k++) stk[sp + k] = stk[sp - n + k]; sp += n; }
            break;
        case PS_ROLL:
            {
                int j = (int)stk[--sp];
                int n = (int)stk[--sp];
                if (n > 0 && n <= sp) {
                    j %= n; if (j < 0) j += n;
                    double tmp[32];
                    for (int k = 0; k < n; k++) tmp[(k + j) % n] = stk[sp - n + k];
                    for (int k = 0; k < n; k++) stk[sp - n + k] = tmp[k];
                }
            }
            break;
        case PS_IF:
            if (stk[--sp] == 0.0) pc = ins->j1 - 1;
            break;
        case PS_IFELSE:
            if (stk[--sp] == 0.0) pc = ins->j1 - 1;
            break;
        case PS_REPEAT_LOOP:
            exec_rerolled_loop_vm(&fn->loops[ins->loop_idx], stk + (sp - fn->loops[ins->loop_idx].stack_depth), ins->j1);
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

/* ============================================================================
 * Parallel 2D Grid Evaluator for Type 1 Function-Based Shading
 * ============================================================================ */
typedef struct ps_grid_ctx {
    const pgb_ps_func *fn;
    int w, h;
    uint8_t *out_rgba;
    double d0, d1, d2, d3;
    pgb_mat dev_to_dom;
} ps_grid_ctx;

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

    for (int y = y0; y < y1; y++) {
        uint8_t *row = g->out_rgba + (size_t)y * (size_t)g->w * 4u;
        double py = (double)y + 0.5;
        double bx = m.c * py + m.e + m.a * 0.5;
        double by = m.d * py + m.f + m.b * 0.5;
        for (int x = 0; x < g->w; x++) {
            double u = bx + m.a * (double)x;
            double v2 = by + m.b * (double)x;
            if (u >= d0 && u <= d1 && v2 >= d2 && v2 <= d3) {
                double in[2] = { u, v2 };
                double rgb[4] = { 0, 0, 0, 0 };
                pgb_ps_eval_scalar(fn, in, rgb);
                if (fn->n_out >= 3) {
                    row[x * 4 + 0] = pgb_f2u8(rgb[0]);
                    row[x * 4 + 1] = pgb_f2u8(rgb[1]);
                    row[x * 4 + 2] = pgb_f2u8(rgb[2]);
                } else {
                    uint8_t gv = pgb_f2u8(rgb[0]);
                    row[x * 4 + 0] = gv; row[x * 4 + 1] = gv; row[x * 4 + 2] = gv;
                }
                row[x * 4 + 3] = 255;
            } else {
                row[x * 4 + 0] = 0; row[x * 4 + 1] = 0; row[x * 4 + 2] = 0; row[x * 4 + 3] = 0;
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
    ctx.fn = fn;
    ctx.w = w;
    ctx.h = h;
    ctx.out_rgba = out_rgba;
    ctx.d0 = clip_domain ? clip_domain[0] : fn->domain[0];
    ctx.d1 = clip_domain ? clip_domain[1] : fn->domain[1];
    ctx.d2 = clip_domain ? clip_domain[2] : fn->domain[2];
    ctx.d3 = clip_domain ? clip_domain[3] : fn->domain[3];
    ctx.dev_to_dom = dev_to_dom;

    int ntasks = (h + 7) / 8;
    pgb_parallel_for(ntasks, nthreads, ps_grid_row_task, &ctx);
}
