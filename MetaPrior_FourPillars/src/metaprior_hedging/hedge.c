/* C99 implementation of the accounting convention in simulator.py. */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

enum { DAYS = 60, N = 49, B = 12, COLS = 55, CONTROLS = 37 };
enum { LOSS, DRAWDOWN, TURNOVER, MARGIN, STOP, BAND, SHORTFALL, WEALTH,
       FEES, BANKRUPT, METRICS };
enum { ENTRY, VOLUNTARY, MANDATORY, INSOLVENT, TERMINAL };

static const double spread = 0.005 / 252.0;
static const double funding = 0.15;

typedef struct {
    double book, rf, basket[B];
} Day;

typedef struct {
    double fees, turnover, multiplier;
    uint64_t fingerprint;
} Trades;

/* Only nonzero trades contribute to the cash ledger and execution fingerprint. */
static inline void trade(Trades *tr, int day, int reason, int j, double amount) {
    if (amount == 0.0) return;
    double size = fabs(amount);
    tr->turnover += size;
    tr->fees += tr->multiplier * (0.00001 + 0.0005 * size + 0.001 * size * size);
    if (reason == MANDATORY) tr->fees += 0.005 * size;
    uint64_t bits;
    memcpy(&bits, &amount, sizeof bits);
    uint64_t event = (uint64_t)((day * 5 + reason) * B + j);
    tr->fingerprint = (tr->fingerprint ^ event) * UINT64_C(1099511628211);
    tr->fingerprint = (tr->fingerprint ^ bits) * UINT64_C(1099511628211);
}

static inline void close_all(Trades *tr, int day, int reason, double *held) {
    for (int j = 0; j < B; ++j) {
        trade(tr, day, reason, j, -held[j]);
        held[j] = 0.0;
    }
}

/* Reuse the exogenous path over all policies. Neither the long book nor the
   basket returns depend on policy decisions. */
static void prepare(Day *days, const double *path, const int *indices,
                    const int *sizes, double initial_rf) {
    double long_positions[N];
    for (int i = 0; i < N; ++i) long_positions[i] = 1.0;
    for (int t = 0; t < DAYS; ++t) {
        const double *r = path + COLS * t;
        days[t].rf = t == 0 ? initial_rf : r[-1];
        double book = 0.0;
        for (int i = 0; i < N; ++i) {
            long_positions[i] *= 1.0 + r[i];
            book += long_positions[i];
        }
        days[t].book = book / N;
        int k = 0;
        for (int j = 0; j < B; ++j) {
            double sum = 0.0;
            for (int i = 0; i < sizes[j]; ++i) sum += r[indices[k++]];
            days[t].basket[j] = sum / sizes[j];
        }
    }
}

static void evaluate(const double *p, const Day *days, double maintenance,
                     double multiplier, int liquidation, int bands, int stops,
                     double *out, uint64_t *fingerprint) {
    Trades tr = {0, 0, multiplier, UINT64_C(14695981039346656037)};
    double held[B], pending[B] = {0}, total = 0.0;
    for (int j = 0; j < B; ++j) total += p[j];
    for (int j = 0; j < B; ++j) {
        held[j] = total >= 0.50 ? p[j] * (0.50 / total)
                                : p[j] + (0.50 - total) * (0.10 - p[j]) / (1.2 - total);
        trade(&tr, 0, ENTRY, j, held[j]);
    }
    double cash = funding - tr.fees, wealth = 1.0 + cash - funding;
    double peak = 1.0, max_dd = 1.0 - wealth, shortfall = 0.0;
    int margin = 0, stopped = 0, breached = 0, day = 0;
    if (wealth <= 0.0) {
        close_all(&tr, 0, INSOLVENT, held);
        wealth = 1.0 - tr.fees;
        max_dd = 1.0 - wealth;
    }
    while (day < DAYS && wealth > 0.0) {
        const Day *d = &days[day++];
        double old_gross = 0.0, gross = 0.0, payout = 0.0;
        for (int j = 0; j < B; ++j) {
            old_gross += held[j];
            payout += held[j] * d->basket[j];
            held[j] *= 1.0 + d->basket[j];
            gross += held[j];
        }
        double carry = cash * d->rf + old_gross * (d->rf - spread)
                       - funding * (d->rf + spread);
        cash += carry - payout;
        double paid = tr.fees;
        if (!margin && liquidation && gross > 0.0 && cash < maintenance * gross) {
            margin = 1;
            close_all(&tr, day, MANDATORY, held);
            gross = 0.0;
        } else if (!margin && d->book + cash - funding > 0.0) {
            /* Fill only yesterday's orders. A buyback cannot flip a short. */
            gross = 0.0;
            for (int j = 0; j < B; ++j) {
                double amount = pending[j] < -held[j] ? -held[j] : pending[j];
                trade(&tr, day, VOLUNTARY, j, amount);
                held[j] += amount;
                gross += held[j];
            }
        }
        cash -= tr.fees - paid;
        wealth = d->book + cash - funding;
        if (wealth > peak) peak = wealth;
        double dd = 1.0 - wealth / peak;
        if (dd > max_dd) max_dd = dd;
        if (0.40 * wealth > gross) shortfall += 0.40 * wealth - gross;
        if (wealth <= 0.0 || day == DAYS) {
            paid = tr.fees;
            close_all(&tr, day, wealth <= 0.0 ? INSOLVENT : TERMINAL, held);
            cash -= tr.fees - paid;
            wealth = d->book + cash - funding;
            dd = 1.0 - wealth / peak;
            if (dd > max_dd) max_dd = dd;
        } else if (!margin) {
            int first_stop = stops && !stopped && dd >= p[36];
            if (first_stop) stopped = 1;
            double target_scale = stopped ? 0.40 / total : 1.0;
            for (int j = 0; j < B; ++j) {
                double drift = p[j] * target_scale * wealth - held[j];
                if (first_stop) {
                    pending[j] = drift;
                } else if (bands && fabs(drift) > p[B + j] * wealth) {
                    breached = 1;
                    pending[j] = drift * p[2 * B + j];
                } else {
                    pending[j] = 0.0;
                }
            }
        }
    }
    out[LOSS] = (1.0 - wealth) * 10000.0;
    out[DRAWDOWN] = max_dd * 10000.0;
    out[TURNOVER] = tr.turnover;
    out[MARGIN] = margin;
    out[STOP] = stopped;
    out[BAND] = breached;
    out[SHORTFALL] = day ? shortfall / day : 0.0;
    out[WEALTH] = wealth;
    out[FEES] = tr.fees;
    out[BANKRUPT] = wealth <= 0.0;
    *fingerprint = tr.fingerprint;
}

/* Linux perf_counter_ns uses CLOCK_MONOTONIC. Each completed path is charged,
   even when an expired deadline prevents returning the rest of the batch. */
static int expired(uint64_t deadline_ns) {
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now) != 0) return 1;
    return (uint64_t)now.tv_sec * UINT64_C(1000000000) + now.tv_nsec >= deadline_ns;
}

static int valid_policy(const double *p) {
    double gross = 0.0;
    for (size_t j = 0; j < B; ++j) {
        /* Positive range tests also reject NaNs and infinities. */
        if (!(p[j] >= 0.0 && p[j] <= 0.10 &&
              p[B + j] >= 0.0025 && p[B + j] <= 0.020 &&
              p[2 * B + j] >= 0.25 && p[2 * B + j] <= 1.0)) return 0;
        gross += p[j];
    }
    return gross >= 0.40 - 1e-12 && gross <= 0.60 + 1e-12 &&
           p[3 * B] >= 0.05 && p[3 * B] <= 0.20;
}

size_t simulate(size_t k, size_t n, const double *policies, const double *paths,
                const int *indices, const int *sizes, const double *initial_rf,
                double maintenance, double multiplier, int liquidation, int bands,
                int stops, double *out, uint64_t *fingerprints, uint64_t deadline_ns) {
    /* Validate the byte products before indexing any caller-owned buffer.
       An invalid batch has zero completed paths and leaves both outputs intact. */
    if (!k || !n || !policies || !paths || !indices || !sizes || !initial_rf ||
        !out || !fingerprints || k > SIZE_MAX / CONTROLS / sizeof *policies ||
        n > SIZE_MAX / DAYS / COLS / sizeof *paths ||
        k > SIZE_MAX / n / METRICS / sizeof *out ||
        k > SIZE_MAX / n / sizeof *fingerprints ||
        !isfinite(maintenance) || maintenance < 0.0 ||
        !isfinite(multiplier) || multiplier < 0.0) return 0;
    size_t members = 0;
    unsigned char seen[N] = {0};
    for (size_t j = 0; j < B; ++j) {
        if (sizes[j] <= 0 || (size_t)sizes[j] > N - members) return 0;
        members += (size_t)sizes[j];
    }
    if (members != N) return 0;
    for (size_t j = 0; j < N; ++j) {
        int index = indices[j];
        if (index < 0 || index >= N || seen[index]) return 0;
        seen[index] = 1;
    }
    for (size_t i = 0; i < k; ++i)
        if (!valid_policy(policies + i * CONTROLS)) return 0;
    for (size_t s = 0; s < n; ++s) {
        if (deadline_ns && expired(deadline_ns)) return 0;
        if (!isfinite(initial_rf[s]) || initial_rf[s] < -1.0) return 0;
        const double *path = paths + s * DAYS * COLS;
        for (size_t j = 0; j < DAYS * COLS; ++j) {
            if (!isfinite(path[j]) ||
                ((j % COLS < N || j % COLS == COLS - 1) && path[j] < -1.0)) return 0;
        }
    }
    Day days[DAYS];
    for (size_t s = 0; s < n; ++s) {
        prepare(days, paths + s * DAYS * COLS, indices, sizes, initial_rf[s]);
        for (size_t i = 0; i < k; ++i) {
            size_t cell = s * k + i;
            if (deadline_ns && expired(deadline_ns)) return cell;
            evaluate(policies + i * CONTROLS, days, maintenance, multiplier,
                     liquidation, bands, stops, out + cell * METRICS, fingerprints + cell);
        }
    }
    return n * k;
}
