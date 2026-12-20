#include "pgb_internal.h"
#include <unistd.h>
#if PGB_APPLE
#include <sys/sysctl.h>
#endif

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

#if PGB_APPLE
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
#else
/* ============================================================================
 * Ultra-low-latency persistent pthread worker pool (Linux/POSIX)
 * ============================================================================ */

#define PGB_POOL_MAX_WORKERS 63

typedef struct pgb_pool {
    pthread_mutex_t mu;
    pthread_cond_t cv_work;
    pthread_cond_t cv_done;
    pthread_t tids[PGB_POOL_MAX_WORKERS];
    int n_workers; /* number of background threads (total = n_workers + 1) */
    bool initialized;

    /* Current active job */
    pgb_parallel_fn fn;
    void *ctx;
    int count;
    int active_workers;
    atomic_int next_idx;
    atomic_int generation;
    atomic_int done_count;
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

typedef struct pgb_wstart {
    int wid;
} pgb_wstart;

static void *pgb_pool_worker_main(void *arg) {
    int wid = ((pgb_wstart *)arg)->wid;
    free(arg);
    tls_in_pool = 1;

    int seen_gen = 0;
    for (;;) {
        int cur_gen = atomic_load_explicit(&g_pool.generation, memory_order_acquire);
        if (cur_gen == seen_gen) {
            /* Brief spin for back-to-back wave pipelines (< 1 us wake latency!) */
            for (int sp = 0; sp < 4096; sp++) {
                cpu_relax();
                cur_gen = atomic_load_explicit(&g_pool.generation, memory_order_acquire);
                if (cur_gen != seen_gen) break;
            }
        }
        if (cur_gen == seen_gen) {
            pthread_mutex_lock(&g_pool.mu);
            while ((cur_gen = atomic_load_explicit(&g_pool.generation, memory_order_acquire)) == seen_gen) {
                pthread_cond_wait(&g_pool.cv_work, &g_pool.mu);
            }
            pthread_mutex_unlock(&g_pool.mu);
        }
        seen_gen = cur_gen;

        if (wid <= g_pool.active_workers) {
            pgb_parallel_fn fn = g_pool.fn;
            void *ctx = g_pool.ctx;
            int count = g_pool.count;
            for (;;) {
                int idx = atomic_fetch_add_explicit(&g_pool.next_idx, 1, memory_order_relaxed);
                if (idx >= count) break;
                fn(idx, wid, ctx);
            }
            if (atomic_fetch_add_explicit(&g_pool.done_count, 1, memory_order_acq_rel) + 1 == g_pool.active_workers) {
                pthread_mutex_lock(&g_pool.mu);
                pthread_cond_signal(&g_pool.cv_done);
                pthread_mutex_unlock(&g_pool.mu);
            }
        }
    }
    return NULL;
}

static void pgb_pool_init(void) {
    pthread_mutex_init(&g_pool.mu, NULL);
    pthread_cond_init(&g_pool.cv_work, NULL);
    pthread_cond_init(&g_pool.cv_done, NULL);
    atomic_init(&g_pool.generation, 0);
    atomic_init(&g_pool.next_idx, 0);
    atomic_init(&g_pool.done_count, 0);

    int ncpu = pgb_num_cpus();
    int nw = ncpu - 1;
    if (nw > PGB_POOL_MAX_WORKERS) nw = PGB_POOL_MAX_WORKERS;
    if (nw < 0) nw = 0;

    /* Give worker threads generous 2 MB stack on macOS (default pthread stack on macOS is only 512 KB!) */
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 2 * 1024 * 1024);

    int created = 0;
    for (int i = 0; i < nw; i++) {
        pgb_wstart *ws = (pgb_wstart *)malloc(sizeof(pgb_wstart));
        if (!ws) break;
        ws->wid = created + 1;
        if (pthread_create(&g_pool.tids[created], &attr, pgb_pool_worker_main, ws) == 0) {
            pthread_detach(g_pool.tids[created]);
            created++;
        } else {
            free(ws);
            break;
        }
    }
    pthread_attr_destroy(&attr);
    g_pool.n_workers = created;
    g_pool.initialized = true;
}

void pgb_parallel_for(int count, int max_threads, pgb_parallel_fn fn, void *ctx) {
    if (count <= 0) return;
    int nt = max_threads > 0 ? max_threads : pgb_num_cpus();
    if (nt <= 1 || count == 1 || tls_in_pool) {
        for (int i = 0; i < count; i++) fn(i, 0, ctx);
        return;
    }
    pthread_once(&g_pool_once, pgb_pool_init);
    int nw = nt - 1;
    if (nw > g_pool.n_workers) nw = g_pool.n_workers;
    if (nw > count - 1) nw = count - 1;
    if (nw <= 0) {
        for (int i = 0; i < count; i++) fn(i, 0, ctx);
        return;
    }

    tls_in_pool = 1;
    g_pool.fn = fn;
    g_pool.ctx = ctx;
    g_pool.count = count;
    g_pool.active_workers = nw;
    atomic_store_explicit(&g_pool.next_idx, 0, memory_order_relaxed);
    atomic_store_explicit(&g_pool.done_count, 0, memory_order_relaxed);

    /* Release job & wake any sleeping workers */
    pthread_mutex_lock(&g_pool.mu);
    atomic_fetch_add_explicit(&g_pool.generation, 1, memory_order_release);
    pthread_cond_broadcast(&g_pool.cv_work);
    pthread_mutex_unlock(&g_pool.mu);

    /* Main thread participates as worker 0 */
    for (;;) {
        int idx = atomic_fetch_add_explicit(&g_pool.next_idx, 1, memory_order_relaxed);
        if (idx >= count) break;
        fn(idx, 0, ctx);
    }

    /* Wait for all active workers to finish (brief spin before condvar!) */
    if (atomic_load_explicit(&g_pool.done_count, memory_order_acquire) < nw) {
        for (int sp = 0; sp < 4096; sp++) {
            cpu_relax();
            if (atomic_load_explicit(&g_pool.done_count, memory_order_acquire) >= nw) break;
        }
    }
    if (atomic_load_explicit(&g_pool.done_count, memory_order_acquire) < nw) {
        pthread_mutex_lock(&g_pool.mu);
        while (atomic_load_explicit(&g_pool.done_count, memory_order_acquire) < nw) {
            pthread_cond_wait(&g_pool.cv_done, &g_pool.mu);
        }
        pthread_mutex_unlock(&g_pool.mu);
    }
    tls_in_pool = 0;
}

void pgb_parallel_for_all_cpus(int count, pgb_parallel_fn fn, void *ctx) {
    pgb_parallel_for(count, pgb_num_all_cpus(), fn, ctx);
}
#endif
