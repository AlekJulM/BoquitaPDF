#define PGB_THREADS_IMPL 1
#include "pgb_internal.h"
#include <time.h>
#include <unistd.h>
#if PGB_APPLE
#include <sys/sysctl.h>
#endif
#if defined(_WIN32)
#include <windows.h>
#endif

double pgb_now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

/* Where the stack of this thread ends, below which it must not go */
static uintptr_t stack_floor(void) {
#if defined(_WIN32)
    ULONG_PTR lo = 0, hi = 0;
    GetCurrentThreadStackLimits(&lo, &hi);
    return (uintptr_t)lo;
#elif PGB_APPLE
    return (uintptr_t)pthread_get_stackaddr_np(pthread_self()) - pthread_get_stacksize_np(pthread_self());
#elif defined(__linux__)
    pthread_attr_t a;
    void *lo = NULL;
    size_t size = 0;
    if (pthread_getattr_np(pthread_self(), &a) != 0) return 0;
    pthread_attr_getstack(&a, &lo, &size);
    pthread_attr_destroy(&a);
    return (uintptr_t)lo;
#else
    return 0;
#endif
}
bool pgb_stack_is_short(void) {
    static _Thread_local uintptr_t lo;
    if (!lo) lo = stack_floor();
    return lo && (uintptr_t)__builtin_frame_address(0) < lo + 384u * 1024u;
}

int pgb_num_cpus(void) {
    const char *env = getenv("PGB_THREADS");
    if (env && *env) {
        int v = atoi(env);
        if (v >= 1 && v <= 128) return v;
    }
#if PGB_APPLE
    /* On heterogeneous Apple Silicon (e.g. M1 Pro: 8 P-cores + 2 slow E-cores),
     * running barrier-synchronized parallel waves exclusively on P-cores prevents
     * ~2.2x slower E-cores from stalling every wave barrier and inflating RSS! */
    int pcores = 0;
    size_t sz = sizeof(pcores);
    if (sysctlbyname("hw.perflevel0.logicalcpu", &pcores, &sz, NULL, 0) == 0 && pcores >= 1 && pcores <= 64) {
        return pcores;
    }
#endif
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n < 1) n = 1;
    if (n > 64) n = 64;
    return (int)n;
}

int pgb_num_all_cpus(void) {
    const char *env = getenv("PGB_THREADS");
    if (env && *env) {
        int v = atoi(env);
        if (v >= 1 && v <= 128) return v;
    }
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n < 1) n = 1;
    if (n > 64) n = 64;
    return (int)n;
}

#if PGB_APPLE && !defined(PGB_OWN_POOL)
static _Thread_local int tls_in_gcd = 0;

typedef struct pgb_gcd_ctx {
    pgb_parallel_fn fn;
    void *ctx;
    int count;
    int nthreads;
} pgb_gcd_ctx;

static void pgb_gcd_trampoline(void *v, size_t idx) {
    pgb_gcd_ctx *g = (pgb_gcd_ctx *)v;
    tls_in_gcd++;
    g->fn((int)idx, (int)(idx % (size_t)g->nthreads), g->ctx);
    tls_in_gcd--;
}

void pgb_parallel_for(int count, int max_threads, pgb_parallel_fn fn, void *ctx) {
    if (count <= 0) return;
    int nt = max_threads > 0 ? max_threads : pgb_num_cpus();
    if (nt <= 1 || count == 1 || tls_in_gcd > 0) {
        for (int i = 0; i < count; i++) fn(i, 0, ctx);
        return;
    }
    if (nt > count) nt = count;
    pgb_gcd_ctx g = { fn, ctx, count, nt };
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply_f((size_t)count, q, &g, pgb_gcd_trampoline);
}

void pgb_parallel_for_all_cpus(int count, pgb_parallel_fn fn, void *ctx) {
    if (count <= 0) return;
    int nt = pgb_num_all_cpus();
    if (nt <= 1 || count == 1 || tls_in_gcd > 0) {
        for (int i = 0; i < count; i++) fn(i, 0, ctx);
        return;
    }
    if (nt > count) nt = count;
    pgb_gcd_ctx g = { fn, ctx, count, nt };
    /* QOS_CLASS_DEFAULT lets macOS GCD schedule fine-grained tasks across ALL P+E cores! */
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0);
    dispatch_apply_f((size_t)count, q, &g, pgb_gcd_trampoline);
}

bool pgb_in_parallel(void) { return tls_in_gcd > 0; }

static void async_run(pgb_async *a) {
    tls_in_gcd++;
    for (int i; (i = atomic_fetch_add_explicit(&a->next_idx, 1, memory_order_relaxed)) < a->count;) a->fn(i, 0, a->ctx);
    tls_in_gcd--;
}

/* One piece, and to the end of the queue: what others have asked for meanwhile goes first */
static void async_block(void *v) {
    pgb_async *const a = (pgb_async *)v;
    const int i = atomic_fetch_add_explicit(&a->next_idx, 1, memory_order_relaxed);
    if (i >= a->count) return;
    tls_in_gcd++;
    a->fn(i, 0, a->ctx);
    tls_in_gcd--;
    dispatch_group_async_f((dispatch_group_t)a->handle, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), a, async_block);
}

void pgb_async_go(pgb_async *a) {
    if (!a || a->gone) return;
    a->gone = true;
    int nw = PGB_MIN(a->max_threads - 1, a->count);
    if (nw <= 0) return;
    dispatch_group_t group = dispatch_group_create();
    if (!group) return;
    a->handle = (void *)group;
    /* Of a lower class than pgb_parallel_for, which takes the cores from it if it needs them */
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    for (int i = 0; i < nw; i++) dispatch_group_async_f(group, q, a, async_block);
}

void pgb_async_wait(pgb_async *a) {
    pgb_async_go(a);
    async_run(a);
    if (!a->handle) return;
    dispatch_group_wait((dispatch_group_t)a->handle, DISPATCH_TIME_FOREVER);
    dispatch_release((dispatch_group_t)a->handle);
    a->handle = NULL;
}

void pgb_async_help(pgb_async *a) {
    if (a->handle) async_run(a);
}

void pgb_async_drop(pgb_async *a) {
    a->gone = true;
    atomic_store_explicit(&a->next_idx, a->count, memory_order_relaxed);
    pgb_async_wait(a);
}
#else
/* ============================================================================
 * Ultra-low-latency persistent pthread worker pool (Linux/POSIX)
 * ============================================================================ */

#define PGB_POOL_MAX_WORKERS 63

/* Several jobs can be alive at once, one per thread that asks: a program may render two documents at the same time */
#define PGB_POOL_JOBS 72

typedef struct pgb_job {
    pgb_parallel_fn fn;
    void *ctx;
    int count;
    int max_helpers; /* workers besides the thread that asked */
    int joined;      /* workers that ever joined: gives each its id inside the job */
    bool live;       /* open to more workers. This and joined, under the pool mutex */
    atomic_int next_idx;
    atomic_int active; /* workers inside right now */
    bool last;         /* of a pgb_async: only for workers with nothing else, who look again after each piece */
    int turn;          /* its place among all that came */
    bool waiting_done; /* caller thread is sleeping on cv_done; protected by pool mutex */
    bool used;
} pgb_job;

typedef struct pgb_pool {
    pthread_mutex_t mu;
    pthread_cond_t cv_work;
    pthread_cond_t cv_done;
    pthread_t tids[PGB_POOL_MAX_WORKERS];
    int n_workers; /* number of background threads (total = n_workers + 1) */
    int sleeping;  /* workers currently blocked in cv_work; protected by pool mutex */
    pgb_job jobs[PGB_POOL_JOBS];
    atomic_int generation; /* one more with every job */
} pgb_pool;

static pgb_pool g_pool;
static pthread_once_t g_pool_once = PTHREAD_ONCE_INIT;
static _Thread_local int tls_in_pool = 0;

static inline void cpu_relax(void) {
#if PGB_ARM64
    __asm__ __volatile__("yield" ::: "memory");
#elif defined(__x86_64__) || defined(_M_X64)
    __asm__ __volatile__("pause" ::: "memory");
#endif
}

static void job_run(pgb_job *j, int wid) {
    const pgb_parallel_fn fn = j->fn;
    void *const ctx = j->ctx;
    const int count = j->count;
    for (;;) {
        int idx = atomic_fetch_add_explicit(&j->next_idx, 1, memory_order_relaxed);
        if (idx >= count) break;
        fn(idx, wid, ctx);
    }
}

/* A job with work left and room for one more worker. Pool mutex held */
static pgb_job *job_join(int *wid) {
    for (int i = 0; i < PGB_POOL_JOBS; i++) {
        pgb_job *j = &g_pool.jobs[i];
        if (!j->live || j->last || j->joined >= j->max_helpers) continue;
        if (atomic_load_explicit(&j->next_idx, memory_order_relaxed) >= j->count) continue;
        *wid = ++j->joined;
        atomic_fetch_add_explicit(&j->active, 1, memory_order_relaxed);
        return j;
    }
    return NULL;
}

/* A piece of a job that can wait. Pool mutex held */
static pgb_job *job_take_last(int *idx) {
    for (;;) {
        pgb_job *j = NULL; /* the one that came first */
        for (int i = 0; i < PGB_POOL_JOBS; i++) {
            pgb_job *const k = &g_pool.jobs[i];
            if (!k->live || !k->last || atomic_load_explicit(&k->active, memory_order_relaxed) >= k->max_helpers) continue;
            if (!j || (int)((unsigned)k->turn - (unsigned)j->turn) < 0) j = k;
        }
        if (!j) return NULL;
        if ((*idx = atomic_fetch_add_explicit(&j->next_idx, 1, memory_order_relaxed)) < j->count) {
            atomic_fetch_add_explicit(&j->active, 1, memory_order_relaxed);
            return j;
        }
        j->live = false;
    }
}

static void *pgb_pool_worker_main(void *arg) {
    (void)arg;
#if PGB_APPLE
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0); /* the fast cores */
#endif
    tls_in_pool = 1;
    pthread_mutex_lock(&g_pool.mu);
    for (;;) {
        int wid = 0, piece = -1;
        int seen = atomic_load_explicit(&g_pool.generation, memory_order_relaxed);
        pgb_job *j = job_join(&wid);
        if (!j) j = job_take_last(&piece);
        if (j) {
            pthread_mutex_unlock(&g_pool.mu);
            if (piece >= 0) j->fn(piece, 0, j->ctx);
            else            job_run(j, wid);
            pthread_mutex_lock(&g_pool.mu);
            if (atomic_fetch_sub_explicit(&j->active, 1, memory_order_acq_rel) == 1 && j->waiting_done)
                pthread_cond_broadcast(&g_pool.cv_done);
            continue;
        }
        pthread_mutex_unlock(&g_pool.mu);
        /* Brief spin (~10-15 us on modern x86): catches back-to-back jobs without starving thread 0 on VMs */
        for (int sp = 0; sp < 256 && atomic_load_explicit(&g_pool.generation, memory_order_acquire) == seen; sp++) cpu_relax();
        pthread_mutex_lock(&g_pool.mu);
        g_pool.sleeping++;
        while (atomic_load_explicit(&g_pool.generation, memory_order_relaxed) == seen)
            pthread_cond_wait(&g_pool.cv_work, &g_pool.mu);
        g_pool.sleeping--;
    }
    return NULL;
}

static void pgb_pool_init(void) {
    pthread_mutex_init(&g_pool.mu, NULL);
    pthread_cond_init(&g_pool.cv_work, NULL);
    pthread_cond_init(&g_pool.cv_done, NULL);
    atomic_init(&g_pool.generation, 0);

    int nw = pgb_num_cpus() - 1;
    if (nw > PGB_POOL_MAX_WORKERS) nw = PGB_POOL_MAX_WORKERS;

    /* As much stack as a main thread has: the default may be as little as 128 KB (musl). It is taken as it is used */
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, sizeof(void *) < 8 ? 2 * 1024 * 1024 : 8 * 1024 * 1024);
    int created = 0;
    while (created < nw && pthread_create(&g_pool.tids[created], &attr, pgb_pool_worker_main, NULL) == 0) {
        pthread_detach(g_pool.tids[created]);
        created++;
    }
    pthread_attr_destroy(&attr);
    g_pool.n_workers = created;
}

bool pgb_in_parallel(void) { return tls_in_pool != 0; }

/* A job with up to nt - 1 workers, or NULL if none can help */
static pgb_job *job_open(int count, int nt, int max_helpers, bool last, pgb_parallel_fn fn, void *ctx) {
    if (nt <= 1) return NULL;
    pthread_once(&g_pool_once, pgb_pool_init);
    int nw = PGB_MIN(PGB_MIN(nt - 1, g_pool.n_workers), max_helpers);
    if (nw <= 0) return NULL;
    pgb_job *j = NULL;
    pthread_mutex_lock(&g_pool.mu);
    for (int i = 0; i < PGB_POOL_JOBS && !j; i++) if (!g_pool.jobs[i].used) j = &g_pool.jobs[i];
    if (j) {
        j->fn = fn;
        j->ctx = ctx;
        j->count = count;
        j->max_helpers = nw;
        j->joined = 0;
        j->last = last;
        j->waiting_done = false;
        atomic_store_explicit(&j->next_idx, 0, memory_order_relaxed);
        atomic_store_explicit(&j->active, 0, memory_order_relaxed);
        j->used = j->live = true;
        j->turn = atomic_fetch_add_explicit(&g_pool.generation, 1, memory_order_release);
        if (g_pool.sleeping > 0) {
            if (nw == 1) pthread_cond_signal(&g_pool.cv_work);
            else         pthread_cond_broadcast(&g_pool.cv_work);
        }
    }
    pthread_mutex_unlock(&g_pool.mu);
    return j;
}

/* Does what is left of a job, as worker 0, and waits for what others are still doing */
static void job_finish(pgb_job *j) {
    tls_in_pool = 1;
    job_run(j, 0);
    tls_in_pool = 0;
    for (int sp = 0; sp < 512 && atomic_load_explicit(&j->active, memory_order_acquire) > 0; sp++) cpu_relax();
    pthread_mutex_lock(&g_pool.mu);
    j->live = false;
    if (atomic_load_explicit(&j->active, memory_order_acquire) > 0) {
        j->waiting_done = true;
        while (atomic_load_explicit(&j->active, memory_order_acquire) > 0)
            pthread_cond_wait(&g_pool.cv_done, &g_pool.mu);
        j->waiting_done = false;
    }
    j->used = false;
    pthread_mutex_unlock(&g_pool.mu);
}

void pgb_parallel_for(int count, int max_threads, pgb_parallel_fn fn, void *ctx) {
    if (count <= 0) return;
    pgb_job *j = tls_in_pool ? NULL : job_open(count, max_threads > 0 ? max_threads : pgb_num_cpus(), count - 1, false, fn, ctx);
    if (j) job_finish(j);
    else   for (int i = 0; i < count; i++) fn(i, 0, ctx);
}

void pgb_async_go(pgb_async *a) {
    if (!a || a->gone) return;
    a->gone = true;
    a->handle = job_open(a->count, a->max_threads, a->count, true, a->fn, a->ctx);
}

void pgb_async_help(pgb_async *a) {
    if (!a->handle) return;
    tls_in_pool = 1;
    job_run((pgb_job *)a->handle, 0);
    tls_in_pool = 0;
}

void pgb_async_drop(pgb_async *a) {
    if (a->handle) {
        atomic_store_explicit(&((pgb_job *)a->handle)->next_idx, a->count, memory_order_relaxed);
        job_finish((pgb_job *)a->handle);
    }
    a->gone = true;
    a->handle = NULL;
}

void pgb_async_wait(pgb_async *a) {
    pgb_async_go(a);
    if (a->handle) job_finish((pgb_job *)a->handle);
    else           for (int i = 0; i < a->count; i++) a->fn(i, 0, a->ctx);
    a->handle = NULL;
}

void pgb_parallel_for_all_cpus(int count, pgb_parallel_fn fn, void *ctx) {
    pgb_parallel_for(count, pgb_num_all_cpus(), fn, ctx);
}
#endif

bool pgb_parallel_worth(uint64_t work, int max_threads) {
    int nt = max_threads > 0 ? max_threads : pgb_num_cpus();
    return nt > 1 && work >= PGB_PAR_WORK_MIN && !pgb_in_parallel();
}

void pgb_parallel_for_work(int count, int max_threads, uint64_t work, pgb_parallel_fn fn, void *ctx) {
    if (count <= 0) return;
    int nt = max_threads > 0 ? max_threads : pgb_num_cpus();
    if (count == 1 || nt <= 1 || work < PGB_PAR_WORK_MIN || pgb_in_parallel()) {
        for (int i = 0; i < count; i++) fn(i, 0, ctx);
        return;
    }
    uint64_t want = work / (PGB_PAR_WORK_MIN / 2ULL);
    if (want < (uint64_t)nt) nt = (int)want;
    if (nt < 2) nt = 2;
    pgb_parallel_for(count, nt, fn, ctx);
}

void pgb_parallel_for_all_cpus_work(int count, uint64_t work, pgb_parallel_fn fn, void *ctx) {
    if (count <= 0) return;
    int nt = pgb_num_all_cpus();
    if (count == 1 || nt <= 1 || work < PGB_PAR_WORK_MIN || pgb_in_parallel()) {
        for (int i = 0; i < count; i++) fn(i, 0, ctx);
        return;
    }
    pgb_parallel_for_all_cpus(count, fn, ctx);
}

#ifdef PGB_DISPATCH_PROF
#include <stdio.h>

typedef struct dprof_entry {
    const char *tag;
    uint64_t calls;
    uint64_t serial_calls;
    uint64_t sum_count;
    double sum_us;
    double min_us;
    double max_us;
    uint64_t bk[6]; /* <10, 10-30, 30-100, 100-300, 300-1000, >=1000 us */
} dprof_entry;

enum { DPROF_MAX = 256 };
static dprof_entry g_dprof[DPROF_MAX];
static int g_dprof_n = 0;
static pthread_mutex_t g_dprof_mu = PTHREAD_MUTEX_INITIALIZER;
static int g_dprof_init = 0;

static void dprof_dump(void) {
    if (!getenv("PGB_DISPATCH_LOG")) return;
    pthread_mutex_lock(&g_dprof_mu);
    for (int i = 0; i < g_dprof_n; i++) {
        const dprof_entry *e = &g_dprof[i];
        const char *short_tag = strrchr(e->tag, '/');
        short_tag = short_tag ? short_tag + 1 : e->tag;
        fprintf(stderr,
                "DPROF %s calls=%llu serial=%llu avg_cnt=%.1f tot_us=%.1f avg_us=%.1f min_us=%.1f max_us=%.1f bk=%llu,%llu,%llu,%llu,%llu,%llu\n",
                short_tag,
                (unsigned long long)e->calls, (unsigned long long)e->serial_calls,
                e->calls ? (double)e->sum_count / (double)e->calls : 0.0,
                e->sum_us, e->calls ? e->sum_us / (double)e->calls : 0.0,
                e->calls ? e->min_us : 0.0, e->max_us,
                (unsigned long long)e->bk[0], (unsigned long long)e->bk[1],
                (unsigned long long)e->bk[2], (unsigned long long)e->bk[3],
                (unsigned long long)e->bk[4], (unsigned long long)e->bk[5]);
    }
    pthread_mutex_unlock(&g_dprof_mu);
}

static void dprof_record(const char *tag, int count, double us, bool dispatched) {
    if (!getenv("PGB_DISPATCH_LOG")) return;
    pthread_mutex_lock(&g_dprof_mu);
    if (!g_dprof_init) { g_dprof_init = 1; atexit(dprof_dump); }
    int idx = -1;
    for (int i = 0; i < g_dprof_n; i++) {
        if (g_dprof[i].tag == tag || strcmp(g_dprof[i].tag, tag) == 0) { idx = i; break; }
    }
    if (idx < 0 && g_dprof_n < DPROF_MAX) {
        idx = g_dprof_n++;
        g_dprof[idx].tag = tag;
        g_dprof[idx].min_us = 1e30;
    }
    if (idx >= 0) {
        dprof_entry *e = &g_dprof[idx];
        e->calls++;
        if (!dispatched) e->serial_calls++;
        e->sum_count += (uint64_t)(count > 0 ? count : 0);
        e->sum_us += us;
        if (us < e->min_us) e->min_us = us;
        if (us > e->max_us) e->max_us = us;
        int b = us < 10.0 ? 0 : us < 30.0 ? 1 : us < 100.0 ? 2 : us < 300.0 ? 3 : us < 1000.0 ? 4 : 5;
        e->bk[b]++;
    }
    pthread_mutex_unlock(&g_dprof_mu);
}

void pgb_parallel_for_prof(int count, int max_threads, pgb_parallel_fn fn, void *ctx, const char *tag) {
    int nt = max_threads > 0 ? max_threads : pgb_num_cpus();
    bool dispatched = (count > 1 && nt > 1 && !pgb_in_parallel());
    double t0 = pgb_now_s();
    pgb_parallel_for(count, max_threads, fn, ctx);
    double us = (pgb_now_s() - t0) * 1e6;
    dprof_record(tag, count, us, dispatched);
}

void pgb_parallel_for_all_cpus_prof(int count, pgb_parallel_fn fn, void *ctx, const char *tag) {
    int nt = pgb_num_all_cpus();
    bool dispatched = (count > 1 && nt > 1 && !pgb_in_parallel());
    double t0 = pgb_now_s();
    pgb_parallel_for_all_cpus(count, fn, ctx);
    double us = (pgb_now_s() - t0) * 1e6;
    dprof_record(tag, count, us, dispatched);
}

void pgb_parallel_for_work_prof(int count, int max_threads, uint64_t work, pgb_parallel_fn fn, void *ctx, const char *tag) {
    bool dispatched = (count > 1 && pgb_parallel_worth(work, max_threads));
    double t0 = pgb_now_s();
    pgb_parallel_for_work(count, max_threads, work, fn, ctx);
    double us = (pgb_now_s() - t0) * 1e6;
    dprof_record(tag, count, us, dispatched);
}

void pgb_parallel_for_all_cpus_work_prof(int count, uint64_t work, pgb_parallel_fn fn, void *ctx, const char *tag) {
    int nt = pgb_num_all_cpus();
    bool dispatched = (count > 1 && nt > 1 && work >= PGB_PAR_WORK_MIN && !pgb_in_parallel());
    double t0 = pgb_now_s();
    pgb_parallel_for_all_cpus_work(count, work, fn, ctx);
    double us = (pgb_now_s() - t0) * 1e6;
    dprof_record(tag, count, us, dispatched);
}

void pgb_async_go_prof(pgb_async *a, const char *tag) {
    bool was_gone = !a || a->gone;
    double t0 = pgb_now_s();
    pgb_async_go(a);
    double us = (pgb_now_s() - t0) * 1e6;
    if (!was_gone) dprof_record(tag, a->count, us, a->handle != NULL);
}
#endif
