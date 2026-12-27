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
    int moving_pos, home_pos;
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

typedef struct {
    Unit *units;
    Event *heap;
    int *stationary, *moving, *next, *reserve_next;
    double *servers;
    uint32_t (*nearest)[Z];
} Workspace;

/* Without aid every stationary car is at home. Its zone heap and the
 * home-specific list of movers together constitute the free list. Only
 * movers can have home != dest (a return spanning the shift boundary). */
typedef struct {
    int *stat_heap[Z], stat_count[Z];
    uint32_t stat_mask, surplus;
    int *moving_ids, moving_count;
    double next_land, last_depart;
    int *home_moving[Z], home_moving_count[Z], home_free_cnt[Z];
    uint32_t home_free_mask;
} IdleIndex;

static uint32_t bit(int z) { return UINT32_C(1) << z; }

static void adjust_idle(IdleIndex *idx, int *idle, const int *active, int z, int delta) {
    idle[z] += delta;
    if (idle[z] > active[Z+z]) idx->surplus |= bit(z);
    else idx->surplus &= ~bit(z);
}

static void park(IdleIndex *idx, int z, int id) {
    int *heap = idx->stat_heap[z];
    int i = idx->stat_count[z]++;
    idx->stat_mask |= bit(z);
    while (i && id < heap[(i-1)/2]) {
        heap[i] = heap[(i-1)/2];
        i = (i-1)/2;
    }
    heap[i] = id;
}

static int unpark(IdleIndex *idx, int z) {
    int *heap = idx->stat_heap[z];
    int first = heap[0], count = --idx->stat_count[z];
    if (!count) {
        idx->stat_mask &= ~bit(z);
        return first;
    }
    int last = heap[count], i = 0;
    while (i < count/2) {
        int j = 2*i + 1;
        if (j+1 < count && heap[j+1] < heap[j]) ++j;
        if (heap[j] >= last) break;
        heap[i] = heap[j];
        i = j;
    }
    heap[i] = last;
    return first;
}

static void add_idle(IdleIndex *idx, Unit *v, int id, int aid, double now) {
    if (!aid) {
        ++idx->home_free_cnt[v->home];
        idx->home_free_mask |= bit(v->home);
    }
    if (v->land <= now) {
        park(idx, v->dest, id);
    } else {
        v->moving_pos = idx->moving_count++;
        idx->moving_ids[v->moving_pos] = id;
        idx->last_depart = now;
        if (v->land < idx->next_land) idx->next_land = v->land;
        if (!aid) {
            v->home_pos = idx->home_moving_count[v->home]++;
            idx->home_moving[v->home][v->home_pos] = id;
        }
    }
}

static void remove_mover(IdleIndex *idx, Unit *units, Unit *v, int aid) {
    int last = idx->moving_ids[--idx->moving_count];
    idx->moving_ids[v->moving_pos] = last;
    units[last].moving_pos = v->moving_pos;
    if (!aid) {
        int z = v->home;
        last = idx->home_moving[z][--idx->home_moving_count[z]];
        idx->home_moving[z][v->home_pos] = last;
        units[last].home_pos = v->home_pos;
    }
}

static void land_movers(IdleIndex *idx, Unit *units, int aid, double now) {
    if (idx->next_land > now) return;
    idx->next_land = INFINITY;
    for (int k = 0; k < idx->moving_count;) {
        int id = idx->moving_ids[k];
        Unit *v = units+id;
        if (v->land <= now) {
            remove_mover(idx, units, v, aid);
            park(idx, v->dest, id);
        } else {
            if (v->land < idx->next_land) idx->next_land = v->land;
            ++k;
        }
    }
}

static void index_idle(IdleIndex *idx, Workspace w, int U, int aid,
                       const int *active, const int *idle, double now) {
    *idx = (IdleIndex){.moving_ids = w.moving, .next_land = INFINITY};
    int *by_home = w.moving + U;
    for (int z = 0; z < Z; ++z) {
        idx->stat_heap[z] = w.stationary + (size_t)z*U;
        if (idle[z] > active[Z+z]) idx->surplus |= bit(z);
        if (!aid) {
            idx->home_moving[z] = by_home;
            by_home += active[z];
        }
    }
    for (int u = 0; u < U; ++u)
        if (!w.units[u].busy) add_idle(idx, w.units+u, u, aid, now);
}

/* Deficit relative to the greater of explicit reserve and the forecast
 * quarter of base stock idle at the source staffing intensity. */
static void review(IdleIndex *idx, Unit *units, int *idle, const int *policy, double now,
                   const double *road, double *stats) {
    land_movers(idx, units, 1, now);
    int gap[Z];
    int max_gap = 0;
    for (int z = 0; z < Z; ++z) {
        int target = (policy[z]+3)/4;
        if (target < policy[Z+z]) target = policy[Z+z];
        gap[z] = target-idle[z];
        if (gap[z] > max_gap) max_gap = gap[z];
    }
    if (max_gap < policy[2*Z]) return;
    for (int z = 0; z < Z; ++z) {
        if (gap[z] >= 0 || !idx->stat_count[z]) continue;
        int dest = -1;
        for (int k = 0; k < Z; ++k)
            if (gap[k] >= policy[2*Z] && (dest < 0 || gap[k] > gap[dest] ||
                (gap[k] == gap[dest] && road[od(z, k)] < road[od(z, dest)])))
                dest = k;
        if (dest < 0) continue;
        int u = unpark(idx, z);
        move(units+u, z, dest, now, road, stats);
        add_idle(idx, units+u, u, 1, now);
        ++gap[z]; --gap[dest];
        adjust_idle(idx, idle, policy, z, -1);
        adjust_idle(idx, idle, policy, dest, 1);
        if (now >= SHIFT) ++stats[MOVES];
    }
}

/* One FIFO per severity with aid, otherwise merge nonblocked zone FIFOs
 * by incident index. A second, lazy FIFO per ordinary severity tracks the
 * first unexpired reserve timeout even for zones with no free cars. */
typedef struct {
    int head[Z], tail[Z];
    uint32_t zones;
    int reserve_head, reserve_tail;
} Queue;

enum { DISPATCHED = -2 };

static int first_incident(const Queue *q, uint32_t zones) {
    int i = q->head[__builtin_ctz(zones)];
    while ((zones &= zones - 1)) {
        int j = q->head[__builtin_ctz(zones)];
        if (j < i) i = j;
    }
    return i;
}

/* The same road block is used across the entire policy batch. Cache all
 * equal minima, since their winning unit IDs can change on every call. */
static uint32_t nearest_zones(const double *road, int zone) {
    double best = INFINITY;
    uint32_t mask = 0;
    for (int z = 0; z < Z; ++z) {
        double eta = road[od(z, zone)];
        if (eta < best) {
            best = eta;
            mask = bit(z);
        } else if (eta == best) mask |= bit(z);
    }
    return mask;
}

typedef struct {
    int id, src;
    double access;
} Choice;

static Choice choose_unit(const IdleIndex *idx, const Workspace *w, int zone,
                          int aid, int reserve, double now, size_t hour, const double *road) {
    Choice winner = {INT_MAX, -1, 0};
    uint32_t allowed = reserve ? idx->surplus : UINT32_MAX;
    if (!allowed) return winner;

    /* Stationary cars at the same destination have equal ETA and reserve
     * eligibility. Only the heap root can win. */
    double best = INFINITY;
    uint32_t roots = idx->stat_mask & allowed;
    uint32_t nearest = 0;
    if (!aid) {
        roots &= bit(zone);
    } else if (roots && hour < 2*SHIFT/3600) {
        uint32_t *mask = &w->nearest[hour][zone];
        if (!*mask) *mask = nearest_zones(road, zone);
        nearest = roots & *mask;
        if (nearest) roots = nearest;
    }
    for (; roots; roots &= roots-1) {
        int z = __builtin_ctz(roots);
        int id = idx->stat_heap[z][0];
        double eta = road[od(z, zone)];
        if (eta < best || (eta == best && id < winner.id)) {
            best = eta;
            winner = (Choice){id, z, 0};
        }
    }

    const int *movers = aid ? idx->moving_ids : idx->home_moving[zone];
    int count = aid ? idx->moving_count : idx->home_moving_count[zone];
    if (nearest && count) {
        /* Both endpoints cost at least the global road minimum. A removed
         * mover can only loosen these bounds. Compare rounded sums so an
         * arbitrarily short leg can still produce a tie. */
        double leg = idx->next_land-now, reverse = now-idx->last_depart;
        double via_dest = leg + best, via_from = reverse + best;
        if (via_dest > best && via_from > best) return winner;
    }
    for (int k = 0; k < count; ++k) {
        int id = movers[k];
        const Unit *v = w->units+id;
        int z = v->dest;
        if (!(allowed & bit(z))) continue;
        double leg = v->land-now;
        double eta = leg + road[od(z, zone)];
        /* A divertible unit can finish the leg or turn back at
         * its current distance from the departure endpoint. */
        double reverse = fabs(now-v->depart);
        double alt = reverse + road[od(v->from, zone)];
        if (alt < eta) {
            eta = alt; leg = reverse; z = v->from;
        }
        if (eta < best || (eta == best && id < winner.id)) {
            best = eta;
            winner = (Choice){id, z, leg};
        }
    }
    return winner;
}

/* In one simulate_day call all policies see exactly the same base policy,
 * marks and roads up to (but excluding) SHIFT. Snapshot before rebase or
 * processing any events at SHIFT. The idle index is rebuilt by rebase. */
typedef struct {
    Workspace state;
    double *wait, stats[METRICS];
    int idle[Z], next, busy_count, queued;
    uint32_t severities;
    Queue queue[SEGMENTS];
} Warmup;

static void copy_warmup(Workspace dst, Workspace src, const Warmup *warm,
                        int U, int aid, size_t slots) {
    memcpy(dst.units, src.units, sizeof(Unit)*U);
    memcpy(dst.heap, src.heap, sizeof(Event)*warm->busy_count);
    memcpy(dst.servers, src.servers, sizeof(double)*slots);
    if (warm->queued) {
        memcpy(dst.next, src.next, sizeof(int)*warm->next);
        if (!aid) memcpy(dst.reserve_next, src.reserve_next, sizeof(int)*warm->next);
    }
}

static int shift(int n, int U, int blocks, int aid, double recovery,
                 const int *req, const double *marks, const double *roads,
                 const int *hospital, const int *capacity, const int *base,
                 const int *policy, double *wait, double *stats, Workspace w,
                 int64_t deadline_ns, Warmup *warm) {
    Unit *units = w.units;
    Event *heap = w.heap;
    int idle[Z];
    IdleIndex idx;
    Queue queue[SEGMENTS];
    uint32_t severities = 0;
    size_t offset[Z+1] = {0};
    int busy_count = 0, queued = 0, next = 0, ordinary = 0;
    const int *active = base;
    double review_at = 1800, timeout = INFINITY, now = 0;
    double pending_at = INFINITY;
    size_t ticks = 0;
    for (int z = 0; z < Z; ++z) offset[z+1] = offset[z] + capacity[z];
    if (warm && warm->next) {
        review_at = SHIFT;
        next = warm->next;
        busy_count = warm->busy_count;
        queued = warm->queued;
        severities = warm->severities;
        memcpy(idle, warm->idle, sizeof idle);
        memcpy(queue, warm->queue, sizeof queue);
        memcpy(stats, warm->stats, sizeof warm->stats);
        memcpy(wait, warm->wait, sizeof(double)*next);
        copy_warmup(w, warm->state, warm, U, aid, offset[Z]);
    } else {
        memset(stats, 0, METRICS * sizeof(double));
        for (int s = 0; s < SEGMENTS; ++s) {
            queue[s].zones = 0;
            queue[s].reserve_head = -1;
        }
        int u = 0;
        for (int z = 0; z < Z; ++z) {
            idle[z] = base[z];
            for (int a = 0; a < base[z]; ++a)
                units[u++] = (Unit){.home=z, .from=z, .dest=z, .pending_home=-1};
        }
        index_idle(&idx, w, U, aid, base, idle, 0);
        memset(w.servers, 0, offset[Z] * sizeof(double));
    }
    while (next < n || queued || busy_count || review_at <= SHIFT || isfinite(pending_at)) {
        if (deadline_ns && !(ticks++ % 32) && expired(deadline_ns)) return -4;
        now = fmin(pending_at, fmin(review_at, timeout));
        if (next < n && req[(size_t)3*next] < now) now = req[(size_t)3*next];
        if (busy_count && heap[0].at < now) now = heap[0].at;
        if (!isfinite(now)) return -2;
        if (now >= 3600.0*blocks) return 1; /* extend exogenous shocks */
        size_t hour = (size_t)(now/3600);
        const double *road = roads + hour*Z*Z;
        if (review_at == SHIFT && now == SHIFT) {
            if (warm && !warm->next) {
                warm->next = next;
                warm->busy_count = busy_count;
                warm->queued = queued;
                warm->severities = severities;
                memcpy(warm->idle, idle, sizeof idle);
                memcpy(warm->queue, queue, sizeof queue);
                memcpy(warm->stats, stats, sizeof warm->stats);
                memcpy(warm->wait, wait, sizeof(double)*next);
                copy_warmup(warm->state, w, warm, U, aid, offset[Z]);
            }
            stats[WARM_BUSY] = busy_count;
            stats[WARM_QUEUE] = queued;
            stats[WARM_HASH] = stats[HASH];
            active = policy;
            pending_at = rebase(U, units, idle, policy, road, stats);
            index_idle(&idx, w, U, aid, policy, idle, now);
        }
        if (now == pending_at) {
            /* These units remain in both moving lists until the landing
             * flush below, which sees the new leg and destination. */
            pending_at = INFINITY;
            for (int i = 0; i < U; ++i) {
                Unit *v = units+i;
                if (v->pending_home < 0) continue;
                if (v->land > now) {
                    pending_at = fmin(v->land, pending_at);
                } else {
                    adjust_idle(&idx, idle, active, v->dest, -1);
                    adjust_idle(&idx, idle, active, v->pending_home, 1);
                    move(v, v->dest, v->pending_home, now, road, stats);
                    idx.last_depart = now;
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
                adjust_idle(&idx, idle, active, v->dest, 1);
                add_idle(&idx, v, e.unit, aid, now);
            }
        }
        while (next < n && req[(size_t)3*next] <= now) {
            int s = req[(size_t)3*next+2];
            int z = aid ? 0 : req[(size_t)3*next+1];
            Queue *q = queue+s;
            severities |= bit(s);
            w.next[next] = -1;
            if (q->zones & bit(z)) w.next[q->tail[z]] = next;
            else q->head[z] = next;
            q->zones |= bit(z);
            q->tail[z] = next;
            if (!aid && s > 3) {
                w.reserve_next[next] = -1;
                if (q->reserve_head < 0) q->reserve_head = next;
                else w.reserve_next[q->reserve_tail] = next;
                q->reserve_tail = next;
            }
            ++next;
            ++queued;
        }
        if (now >= SHIFT && queued > stats[PEAK]) stats[PEAK] = queued;
        timeout = INFINITY;
        if (queued) land_movers(&idx, units, aid, now);
        for (uint32_t todo = severities; todo && busy_count < U; todo &= todo-1) {
            int s = __builtin_ctz(todo);
            Queue *q = queue+s;
            uint32_t eligible = aid ? q->zones : q->zones & idx.home_free_mask;
            int i = -1;
            while (eligible && busy_count < U) {
                if (deadline_ns && !(ticks++ % 32) && expired(deadline_ns)) return -4;
                i = aid ? q->head[0] : first_incident(q, eligible);
                int at = req[(size_t)3*i], zone = req[(size_t)3*i+1];
                int reserve = s > 3 && now < at+600;
                Choice winner = choose_unit(&idx, &w, zone, aid, reserve, now, hour, road);
                if (winner.id == INT_MAX) {
                    if (aid) {
                        if (reserve && timeout > at+600) timeout = at+600;
                        break;
                    }
                    /* Later calls here are no older. Dispatch only reduces
                     * idle counts, so this zone stays blocked for this tick. */
                    eligible &= ~bit(zone);
                    continue;
                }
                int best_id = winner.id, src = winner.src;
                Unit *v = units+best_id;
                if (v->land > now) {
                    if (at >= SHIFT) ++stats[DIVERTS];
                    stats[TRAVEL] -= v->land-now;
                    remove_mover(&idx, units, v, aid);
                } else {
                    unpark(&idx, v->dest);
                }
                if (!aid && !--idx.home_free_cnt[zone]) idx.home_free_mask &= ~bit(zone);
                adjust_idle(&idx, idle, active, v->dest, -1);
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
                double travel = winner.access + road[od(src, zone)] * marks[(size_t)4*i];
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
                int z = aid ? 0 : zone;
                q->head[z] = w.next[i];
                w.next[i] = DISPATCHED;
                if (q->head[z] < 0) q->zones &= ~bit(z);
                eligible &= q->zones;
                if (!aid) eligible &= idx.home_free_mask;
            }
            if (!q->zones) {
                severities &= ~bit(s);
                q->reserve_head = -1;
            } else if (!aid && s > 3) {
                /* Each timeout link is retired at most once. If the last
                 * free unit was used, the original walk stopped at i. */
                while (q->reserve_head >= 0) {
                    int j = q->reserve_head;
                    int until = req[(size_t)3*j]+600;
                    if (w.next[j] != DISPATCHED && now < until) {
                        if ((busy_count < U || j < i) && timeout > until) timeout = until;
                        break;
                    }
                    if (deadline_ns && !(ticks++ % 32) && expired(deadline_ns)) return -4;
                    q->reserve_head = w.reserve_next[j];
                }
            }
        }
        if (now == review_at) {
            if (aid) review(&idx, units, idle, active, now, road, stats);
            review_at = now+1800 < 2*SHIFT ? now+1800 : INFINITY;
        }
    }
    if (ordinary) stats[ORDINARY] /= ordinary;
    stats[DRAIN] = now;
    for (int i = 0; i < U; ++i)
        if (units[i].land > stats[DRAIN]) stats[DRAIN] = units[i].land;
    return 0;
}

static int allocate_state(Workspace *w, int U, int n, int aid, size_t slots) {
    w->units = malloc(sizeof(Unit)*U);
    w->heap = malloc(sizeof(Event)*U);
    w->servers = malloc(sizeof(double)*slots);
    w->next = malloc(sizeof(int)*((size_t)n+1));
    w->reserve_next = aid ? NULL : malloc(sizeof(int)*((size_t)n+1));
    return w->units && w->heap && w->servers && w->next && (aid || w->reserve_next);
}

static void free_state(Workspace w) {
    free(w.units); free(w.heap); free(w.servers);
    free(w.next); free(w.reserve_next);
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
        !fits(U, Z, sizeof(int)) || !fits((size_t)n+1, 1, sizeof(int)) ||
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
    uint32_t nearest[2*SHIFT/3600][Z] = {{0}};
    Workspace w = {.nearest = nearest, .stationary = malloc(sizeof(int)*U*Z),
                   .moving = malloc(sizeof(int)*U*(aid ? 1 : 2))};
    if (!allocate_state(&w, U, n, aid, nslots) || !w.stationary || !w.moving) status = -1;
    /* Keep the full per-shift deadline checks on clock-limited calls.
     * If there is no room for a snapshot, run each warm-up separately. */
    Warmup warm = {0};
    int share = !status && !deadline_ns && P > 1 && n && req[0] < SHIFT;
    if (share) {
        warm.wait = malloc(sizeof(double)*n);
        share = warm.wait && allocate_state(&warm.state, U, n, aid, nslots);
    }
    for (size_t p = 0; p < (size_t)P && !status; ++p) {
        status = shift(n, U, blocks, aid, recovery, req, marks, roads, hospital,
                       capacity, base, policies+p*ACTION,
                       wait+p*n, stats+p*METRICS, w, deadline_ns, share ? &warm : NULL);
        if (!status) ++*completed;
    }
    free(w.stationary); free(w.moving); free_state(w);
    free(warm.wait); free_state(warm.state);
    return status;
}
