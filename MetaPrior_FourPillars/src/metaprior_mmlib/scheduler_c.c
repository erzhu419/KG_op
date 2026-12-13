/* MMLIB100 parallel schedule generation. No mutable process-wide state.
 * The graph, assignments and shock panels are row-major arrays from scheduler.py.
 */
#include <math.h>
#include <stdint.h>
#include <string.h>

enum { MAX_JOBS = 100, MODES = 3, SHOCK_WIDTH = MAX_JOBS + 4 };
enum { NOMINAL, REALIZED, COMMON, INDEPENDENT };

typedef struct {
    int32_t d, r1, r2, path;
    double w, drift, half_variance;
} Job;

/* Keep a compact ordered eligible list. Future durations are unavailable here. */
static inline void enqueue(int j, int *queue, int *size, const Job *jobs,
                           const int32_t *ids) {
    int k = (*size)++;
    while (k > 0) {
        int prev = queue[k - 1];
        if (jobs[prev].path > jobs[j].path ||
            (jobs[prev].path == jobs[j].path && ids[prev] < ids[j]))
            break;
        queue[k--] = prev;
    }
    queue[k] = j;
}

static double schedule(int n, const Job *jobs, const int32_t *ids,
                       const int32_t *cap, const int32_t *ptr, const int32_t *succ,
                       const int *indegree, const double *duration) {
    int need[MAX_JOBS], ready[MAX_JOBS], active[MAX_JOBS];
    double finish[MAX_JOBS];
    int free1 = cap[0], free2 = cap[1], nr = 0, na = 0, done = 0;
    double t = 0.0;
    memcpy(need, indegree, n * sizeof(*need));
    for (int j = 0; j < n; j++)
        if (!need[j]) enqueue(j, ready, &nr, jobs, ids);

    while (done < n) {
        int pending = 0;
        for (int i = 0; i < nr; i++) {
            int j = ready[i];
            if (jobs[j].r1 <= free1 && jobs[j].r2 <= free2) {
                free1 -= jobs[j].r1;
                free2 -= jobs[j].r2;
                finish[j] = t + duration[j];
                active[na++] = j;
            } else {
                ready[pending++] = j;
            }
        }
        nr = pending;
        if (!na) return NAN;
        t = finish[active[0]];
        for (int i = 1; i < na; i++)
            if (finish[active[i]] < t) t = finish[active[i]];

        /* Release all simultaneous completions before scanning the list again. */
        int running = 0;
        for (int i = 0; i < na; i++) {
            int j = active[i];
            if (finish[j] != t) {
                active[running++] = j;
                continue;
            }
            done++;
            free1 += jobs[j].r1;
            free2 += jobs[j].r2;
            for (int k = ptr[j]; k < ptr[j+1]; k++) {
                int v = succ[k];
                if (--need[v] == 0) enqueue(v, ready, &nr, jobs, ids);
            }
        }
        na = running;
    }
    return t;
}

/* Output is (assignments, scenarios). REALIZED passes one duration vector,
 * COMMON a single scenario panel, INDEPENDENT one panel per assignment.
 */
int simulate_batch(int n, int assignments, int scenarios, int kind, double zeta,
                   const int32_t *modes, const int32_t *dur, const int32_t *r1,
                   const int32_t *r2, const int32_t *cap, const int32_t *ptr,
                   const int32_t *succ, int edges, const int32_t *topo, const int32_t *ids,
                   const double *exposure, const double *input, double *output) {
    int indegree[MAX_JOBS] = {0};
    if (n <= 0 || n > MAX_JOBS || ptr[0] || ptr[n] != edges) return -1;
    int visited[MAX_JOBS] = {0};
    for (int i = 0; i < n; i++) {
        int j = topo[i];
        if (j < 0 || j >= n || visited[j] || ptr[j] < 0 ||
            ptr[j] > ptr[j+1] || ptr[j+1] > edges) return -1;
        visited[j] = 1;
        for (int k = ptr[j]; k < ptr[j+1]; k++) {
            int v = succ[k];
            if (v < 0 || v >= n || visited[v]) return -1;
            indegree[v]++;
        }
    }
    for (int m = 0; m < assignments; m++) {
        Job jobs[MAX_JOBS];
        double duration[MAX_JOBS];
        for (int i = n - 1; i >= 0; i--) {
            int j = topo[i];
            int ix = MODES * j + modes[m * n + j], longest = 0;
            for (int k = ptr[j]; k < ptr[j+1]; k++) {
                int tail = jobs[succ[k]].path;
                if (tail > longest) longest = tail;
            }
            jobs[j].d = dur[ix];
            jobs[j].path = longest + dur[ix];
            jobs[j].r1 = r1[ix];
            jobs[j].r2 = r2[ix];
            if (kind == NOMINAL || kind == REALIZED) {
                duration[j] = kind == NOMINAL ? dur[ix] : input[j];
            } else {
                double w = exposure[ix], u = 1.0 - w;
                double var = 0.11*0.11 + 0.18*0.18*(w*w + u*u) + 0.12*0.12;
                jobs[j].w = w;
                jobs[j].drift = zeta * (2.0*w - 1.0);
                jobs[j].half_variance = var / 2.0;
            }
        }
        for (int k = 0; k < scenarios; k++) {
            size_t row = (size_t)m * scenarios + k;
            if (kind == COMMON || kind == INDEPENDENT) {
                const double *s = input + (kind == COMMON ? (size_t)k : row) * SHOCK_WIDTH;
                for (int j = 0; j < n; j++) {
                    double w = jobs[j].w;
                    double g = 0.11*s[0] + 0.18*(w*s[1] + (1.0-w)*s[2]) + 0.12*s[4+j];
                    duration[j] = jobs[j].d * exp(jobs[j].drift + g - jobs[j].half_variance)
                                  * (1.0 + 1.5*w*s[3]);
                    if (!isfinite(duration[j])) return -2;
                }
            }
            output[row] = schedule(n, jobs, ids, cap, ptr, succ, indegree, duration);
            if (!isfinite(output[row])) return -2;
        }
    }
    return 0;
}
