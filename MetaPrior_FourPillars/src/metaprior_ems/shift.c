/* Single-threaded marked-day EMS kernel. All clocks are elapsed seconds.
 * See simulator.py for the input contract and the independent event reference.
 * One pending event per occupied unit. Hospital *arrivals* enter the server
 * calendars in chronological order, even when dispatch order differs. */
#define _POSIX_C_SOURCE 200809L
#include <limits.h>
#include <math.h>
#include <time.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum { Z = 24, ACTION = 2 * Z + 1, SHIFT = 28800, SEGMENTS = 10 };
enum { ORDINARY, MOVES, SPILLS, HASH, WARM_BUSY, WARM_QUEUE, WARM_HASH,
       OVERRIDES, OFFLOADS, OFFLOAD_WAIT, DIVERTS, PEAK, DRAIN, DISPATCHES,
       TRAVEL, METRICS };

typedef struct {
    int home, from, dest, busy, pending_home;
    double depart, land;
} Unit;

typedef struct {
    double at;
    int incident, unit, zone, hospital;
} Event;

/* This kernel is loaded on POSIX. Python supplies an absolute monotonic
 * deadline in ns. A zero deadline avoids all clock reads on fixed budgets. */
static int expired(int64_t deadline_ns) {
    if (!deadline_ns) return 0;
    struct timespec stamp;
    if (clock_gettime(CLOCK_MONOTONIC, &stamp)) return 1;
    return (int64_t)stamp.tv_sec * 1000000000 + stamp.tv_nsec >= deadline_ns;
}

/* Each table extent is checked at the ABI boundary before any indexing. */
static int fits(size_t rows, size_t cols, size_t width) {
    return rows <= SIZE_MAX / width / cols;
}

static size_t od(int from, int to) {
    return (size_t)from * Z + to;
}

static int before(Event a, Event b) {
    return a.at < b.at || (a.at == b.at && a.incident < b.incident);
}

static void push(Event *heap, int *count, Event e) {
    size_t i = (*count)++;
    while (i > 0 && before(e, heap[(i-1)/2])) {
        heap[i] = heap[(i-1)/2];
        i = (i-1)/2;
    }
    heap[i] = e;
}

static Event pop(Event *heap, int *count) {
    Event first = heap[0], last = heap[--*count];
    size_t i = 0;
    while (2*i + 1 < (size_t)*count) {
        size_t j = 2*i + 1;
        if (j+1 < (size_t)*count && before(heap[j+1], heap[j])) ++j;
        if (!before(heap[j], last)) break;
        heap[i] = heap[j];
        i = j;
    }
    heap[i] = last;
    return first;
}

static void move(Unit *v, int from, int to, double start, const double *road,
                 double *stats) {
    double duration = from == to ? 0 : road[od(from, to)];
    v->from = from;
    v->dest = to;
    v->depart = start;
    v->land = start + duration;
    stats[TRAVEL] += duration;
}

/* Change home assignments without resetting the warm-up state. Retain as
 * many current bases as possible, matching excess to the nearest vacancy.
 * Busy units complete care, moving idle units complete the current leg. */
static double rebase(int U, Unit *units, int *idle, const int *policy,
                   const double *road, double *stats) {
    int need[Z];
    double pending_at = INFINITY;
    memcpy(need, policy, sizeof need);
    for (int i = 0; i < U; ++i) --need[units[i].home];
    for (int i = 0; i < U; ++i) {
        Unit *v = units+i;
        int old = v->home;
        if (need[old] >= 0) continue;
        int dest = -1;
        for (int z = 0; z < Z; ++z)
            if (need[z] > 0 && (dest < 0 || road[od(old, z)] < road[od(old, dest)]))
                dest = z;
        ++need[old];
        --need[dest];
        v->home = dest;
        if (v->busy) continue;
        if (v->land > SHIFT) {
            v->pending_home = dest;
            pending_at = fmin(pending_at, v->land);
        } else {
            --idle[v->dest];
            ++idle[dest];
            move(v, v->dest, dest, SHIFT, road, stats);
        }
    }
    return pending_at;
}

/* Deficit relative to the greater of explicit reserve and the forecast
 * quarter of base stock idle at the source staffing intensity. */
static void review(int U, Unit *units, int *idle, const int *policy, double now,
                   const double *road, double *stats) {
    int gap[Z];
    for (int z = 0; z < Z; ++z) {
        int target = (policy[z]+3)/4;
        if (target < policy[Z+z]) target = policy[Z+z];
        gap[z] = target-idle[z];
    }
    for (int z = 0; z < Z; ++z) {
        if (gap[z] >= 0) continue;
        int dest = -1;
        for (int k = 0; k < Z; ++k)
            if (gap[k] >= policy[2*Z] && (dest < 0 || gap[k] > gap[dest] ||
                (gap[k] == gap[dest] && road[od(z, k)] < road[od(z, dest)])))
                dest = k;
        if (dest < 0) continue;
        for (int u = 0; u < U; ++u) {
            Unit *v = units+u;
            if (v->busy || v->dest != z || v->land > now) continue;
            move(v, z, dest, now, road, stats);
            ++gap[z]; --gap[dest];
            --idle[z]; ++idle[dest];
            if (now >= SHIFT) ++stats[MOVES];
            break;
        }
    }
}

typedef struct {
    Unit *units;
    Event *heap;
    int *free_ids, *next;
    double *servers;
} Workspace;

static int shift(int n, int U, int blocks, int aid, double recovery,
                 const int *req, const double *marks, const double *roads,
                 const int *hospital, const int *capacity, const int *base,
                 const int *policy, double *wait, double *stats, Workspace w,
                 int64_t deadline_ns) {
    Unit *units = w.units;
    Event *heap = w.heap;
    int idle[Z], head[SEGMENTS], tail[SEGMENTS];
    size_t offset[Z+1] = {0};
    int free_count = 0, busy_count = 0, queued = 0, next = 0, ordinary = 0;
    memset(stats, 0, METRICS * sizeof(double));
    for (int s = 0; s < SEGMENTS; ++s) head[s] = tail[s] = -1;
    for (int z = 0; z < Z; ++z) {
        offset[z+1] = offset[z] + capacity[z];
        idle[z] = base[z];
        for (int a = 0; a < base[z]; ++a) {
            w.free_ids[free_count] = free_count;
            units[free_count++] = (Unit){z,z,z,0,-1,0,0};
        }
    }
    memset(w.servers, 0, offset[Z] * sizeof(double));
    const int *active = base;
    double review_at = 1800, timeout = INFINITY, now = 0;
    double pending_at = INFINITY;
    size_t ticks = 0;
    while (next < n || queued || busy_count || review_at <= SHIFT || isfinite(pending_at)) {
        if (deadline_ns && !(ticks++ % 32) && expired(deadline_ns)) return -4;
        now = fmin(pending_at, fmin(review_at, timeout));
        if (next < n && req[(size_t)3*next] < now) now = req[(size_t)3*next];
        if (busy_count && heap[0].at < now) now = heap[0].at;
        if (!isfinite(now)) return -2;
        if (now >= 3600.0*blocks) return 1; /* extend exogenous shocks */
        const double *road = roads + (size_t)(now/3600)*Z*Z;
        if (review_at == SHIFT && now == SHIFT) {
            stats[WARM_BUSY] = busy_count;
            stats[WARM_QUEUE] = queued;
            stats[WARM_HASH] = stats[HASH];
            active = policy;
            pending_at = rebase(U, units, idle, policy, road, stats);
        }
        if (now == pending_at) {
            pending_at = INFINITY;
            for (int i = 0; i < U; ++i) {
                Unit *v = units+i;
                if (v->pending_home < 0) continue;
                if (v->land > now) {
                    pending_at = fmin(v->land, pending_at);
                } else {
                    --idle[v->dest];
                    ++idle[v->pending_home];
                    move(v, v->dest, v->pending_home, now, road, stats);
                    v->pending_home = -1;
                }
            }
        }
        while (busy_count && heap[0].at <= now) {
            Event e = pop(heap, &busy_count);
            if (e.hospital) {
                double start = now;
                if (capacity[e.zone]) {
                    size_t slot = offset[e.zone];
                    for (size_t j = slot+1; j < offset[e.zone+1]; ++j)
                        if (w.servers[j] < w.servers[slot]) slot = j;
                    if (w.servers[slot] > start) start = w.servers[slot];
                    w.servers[slot] = start + marks[(size_t)4*e.incident+3];
                }
                if (req[(size_t)3*e.incident] >= SHIFT) {
                    ++stats[OFFLOADS];
                    stats[OFFLOAD_WAIT] += start-now;
                }
                e.at = start + marks[(size_t)4*e.incident+3] + recovery;
                e.hospital = 0;
                push(heap, &busy_count, e);
            } else {
                Unit *v = units+e.unit;
                v->busy = 0;
                move(v, e.zone, v->home, now, road, stats);
                ++idle[v->dest];
                w.free_ids[free_count++] = e.unit;
            }
        }
        while (next < n && req[(size_t)3*next] <= now) {
            int s = req[(size_t)3*next+2];
            w.next[next] = -1;
            if (head[s] < 0) head[s] = next;
            else w.next[tail[s]] = next;
            tail[s] = next++;
            ++queued;
        }
        if (now >= SHIFT && queued > stats[PEAK]) stats[PEAK] = queued;
        timeout = INFINITY;
        for (int s = 1; s < SEGMENTS && free_count && queued; ++s) {
            int prev = -1, i = head[s];
            while (i >= 0 && free_count) {
                if (deadline_ns && !(ticks++ % 32) && expired(deadline_ns)) return -4;
                int at = req[(size_t)3*i], zone = req[(size_t)3*i+1], reserve = s > 3 && now < at+600;
                double best = INFINITY, access = 0;
                int winner = -1, best_id = U, src = -1;
                for (int k = 0; k < free_count; ++k) {
                    int id = w.free_ids[k];
                    Unit *v = units+id;
                    int z = v->dest;
                    if ((!aid && v->home != zone) ||
                        (reserve && idle[z] <= active[Z+z])) continue;
                    double leg = v->land > now ? v->land-now : 0;
                    double eta = leg + road[od(z, zone)];
                    /* A divertible unit can finish the leg or turn back at
                     * its current distance from the departure endpoint. */
                    if (leg > 0) {
                        double reverse = fabs(now-v->depart);
                        double alt = reverse + road[od(v->from, zone)];
                        if (alt < eta) {
                            eta = alt; leg = reverse; z = v->from;
                        }
                    }
                    if (eta < best || (eta == best && id < best_id)) {
                        best = eta; access = leg; winner = k; best_id = id; src = z;
                    }
                }
                if (winner < 0) {
                    if (reserve && timeout > at+600) timeout = at+600;
                    if (aid) break;  /* later incidents of this class also blocked */
                    prev = i; i = w.next[i];
                    continue;
                }
                Unit *v = units+best_id;
                if (v->land > now) {
                    if (at >= SHIFT) ++stats[DIVERTS];
                    stats[TRAVEL] -= v->land-now;
                }
                --idle[v->dest];
                /* A diversion cancels the pending relocation. The return
                 * after care already uses the newly assigned home. */
                if (v->pending_home >= 0) {
                    v->pending_home = -1;
                    if (v->land == pending_at) {
                        pending_at = INFINITY;
                        for (int u = 0; u < U; ++u)
                            if (units[u].pending_home >= 0)
                                pending_at = fmin(pending_at, units[u].land);
                    }
                }
                v->busy = 1;
                w.free_ids[winner] = w.free_ids[--free_count];
                double travel = access + road[od(src, zone)] * marks[(size_t)4*i];
                wait[i] = (now-at)+travel;
                stats[TRAVEL] += travel;
                stats[HASH] = ((int64_t)stats[HASH]*1009 + (int64_t)(i+1)*481
                               + (int64_t)best_id*Z + src) % 2147483647;
                if (at >= SHIFT) {
                    ++stats[DISPATCHES];
                    if (src != zone) ++stats[SPILLS];
                    if (s > 3) {
                        stats[ORDINARY] += wait[i]; ++ordinary;
                        if (!reserve) ++stats[OVERRIDES];
                    }
                }
                double depart = now + travel + marks[(size_t)4*i+1];
                double transport = marks[(size_t)4*i+2];
                Event e = {depart+(transport > 0 ? transport : recovery),
                           i, best_id, transport > 0 ? hospital[zone] : zone, transport > 0};
                push(heap, &busy_count, e);
                --queued;
                if (prev < 0) head[s] = w.next[i];
                else w.next[prev] = w.next[i];
                if (tail[s] == i) tail[s] = prev;
                i = w.next[i];
            }
        }
        if (now == review_at) {
            if (aid) review(U, units, idle, active, now, road, stats);
            review_at = now+1800 < 2*SHIFT ? now+1800 : INFINITY;
        }
    }
    if (ordinary) stats[ORDINARY] /= ordinary;
    stats[DRAIN] = now;
    for (int i = 0; i < U; ++i)
        if (units[i].land > stats[DRAIN]) stats[DRAIN] = units[i].land;
    return 0;
}

/* completed is both the count of fully drained shifts and the index of the
 * first unfinished policy. On status 1 extend the road clock and resume there.
 * The incumbent stays separate so the suffix need not duplicate or change it. */
int simulate_day(int n, int P, int U, int blocks, int aid, double recovery,
                 const int *req, const double *marks, const double *roads,
                 const int *hospital, const int *capacity, const int *base,
                 const int *policies, double *wait, double *stats, int *completed,
                 int64_t deadline_ns) {
    *completed = 0;
    if (n < 0 || P < 1 || U < 1 || U > INT_MAX-3 || blocks < 1 ||
        !isfinite(recovery) || recovery < 0 ||
        !fits(U, 1, sizeof(Unit)) || !fits(U, 1, sizeof(Event)) ||
        !fits(U, 1, sizeof(int)) || !fits((size_t)n+1, 1, sizeof(int)) ||
        !fits(n, 3, sizeof(int)) || !fits(n, 4, sizeof(double)) ||
        !fits(blocks, Z*Z, sizeof(double)) || !fits(P, ACTION, sizeof(int)) ||
        !fits(P, METRICS, sizeof(double)) || (n && !fits(P, n, sizeof(double))))
        return -3;
    for (size_t i = 0; i < (size_t)n; ++i) {
        const int *r = req + 3*i;
        if (r[0] < 0 || r[0] >= 2*SHIFT || r[1] < 0 || r[1] >= Z ||
            r[2] < 1 || r[2] >= SEGMENTS) return -3;
    }
    size_t nslots = 1;
    int status = 0;
    for (int z = 0; z < Z; ++z) {
        if (hospital[z] < 0 || hospital[z] >= Z || capacity[z] < 0 ||
            (size_t)capacity[z] > SIZE_MAX - nslots) return -3;
        nslots += capacity[z];
    }
    if (!fits(nslots, 1, sizeof(double))) return -3;
    for (int p = -1; p < P; ++p) {
        const int *a = p < 0 ? base : policies + (size_t)p*ACTION;
        int remaining = U;
        for (int z = 0; z < Z; ++z) {
            if (a[z] < 0 || a[z] > remaining) return -3;
            remaining -= a[z];
        }
        if (remaining || a[2*Z] < 1) return -3;
    }
    Workspace w = {malloc(sizeof(Unit)*U), malloc(sizeof(Event)*U),
                   malloc(sizeof(int)*U), malloc(sizeof(int)*((size_t)n+1)),
                   malloc(sizeof(double)*nslots)};
    if (!w.units || !w.heap || !w.free_ids || !w.next || !w.servers) status = -1;
    for (size_t p = 0; p < (size_t)P && !status; ++p) {
        status = shift(n, U, blocks, aid, recovery, req, marks, roads, hospital,
                       capacity, base, policies+p*ACTION,
                       wait+p*n, stats+p*METRICS, w, deadline_ns);
        if (!status) ++*completed;
    }
    free(w.units); free(w.heap); free(w.free_ids); free(w.next); free(w.servers);
    return status;
}
