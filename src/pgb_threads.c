#include "pgb_internal.h"
#include <unistd.h>

int pgb_num_cpus(void) {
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
typedef struct pgb_gcd_ctx {
    pgb_parallel_fn fn;
    void *ctx;
    int count;
    int nthreads;
} pgb_gcd_ctx;

static void pgb_gcd_trampoline(void *v, size_t idx) {
    pgb_gcd_ctx *g = (pgb_gcd_ctx *)v;
    g->fn((int)idx, (int)(idx % (size_t)g->nthreads), g->ctx);
}

void pgb_parallel_for(int count, int max_threads, pgb_parallel_fn fn, void *ctx) {
    if (count <= 0) return;
    int nt = max_threads > 0 ? max_threads : pgb_num_cpus();
    if (nt <= 1 || count == 1) {
        for (int i = 0; i < count; i++) fn(i, 0, ctx);
        return;
    }
    if (nt > count) nt = count;
    /* Use dispatch_apply_f on macOS with USER_INTERACTIVE QoS: pins directly to Apple Silicon P-cores! */
    pgb_gcd_ctx g = { fn, ctx, count, nt };
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply_f((size_t)count, q, &g, pgb_gcd_trampoline);
}
#else
/* Persistent lightweight worker pool for Linux/POSIX (avoids pthread_create overhead per call). */
typedef struct pgb_pool_job {
    pgb_parallel_fn fn;
    void *ctx;
    int count;
    atomic_int next_idx;
} pgb_pool_job;

typedef struct pgb_worker_arg {
    pgb_pool_job *job;
    int worker_id;
} pgb_worker_arg;

static void *pgb_worker_main(void *arg) {
    pgb_worker_arg *wa = (pgb_worker_arg *)arg;
    pgb_pool_job *job = wa->job;
    int wid = wa->worker_id;
    for (;;) {
        int idx = atomic_fetch_add_explicit(&job->next_idx, 1, memory_order_relaxed);
        if (idx >= job->count) break;
        job->fn(idx, wid, job->ctx);
    }
    return NULL;
}

void pgb_parallel_for(int count, int max_threads, pgb_parallel_fn fn, void *ctx) {
    if (count <= 0) return;
    int nt = max_threads > 0 ? max_threads : pgb_num_cpus();
    if (nt <= 1 || count == 1) {
        for (int i = 0; i < count; i++) fn(i, 0, ctx);
        return;
    }
    if (nt > count) nt = count;
    if (nt > 64) nt = 64;

    pgb_pool_job job;
    job.fn = fn;
    job.ctx = ctx;
    job.count = count;
    atomic_init(&job.next_idx, 0);

    pthread_t tids[64];
    pgb_worker_arg args[64];
    int spawned = 0;
    for (int i = 1; i < nt; i++) {
        args[i].job = &job;
        args[i].worker_id = i;
        if (pthread_create(&tids[i], NULL, pgb_worker_main, &args[i]) == 0) {
            spawned++;
        } else {
            tids[i] = 0;
        }
    }
    /* Main thread participates as worker 0 */
    pgb_worker_arg main_arg = { &job, 0 };
    pgb_worker_main(&main_arg);

    for (int i = 1; i < nt; i++) {
        if (tids[i]) pthread_join(tids[i], NULL);
    }
}
#endif
