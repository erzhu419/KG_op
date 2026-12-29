"""Round 4 development-only replication for ArchiveSubspaceIS at b7c90df1.

Linux usage
    python ArchiveSubspaceIS_R4_probe.py /path/to/ArchiveSubspaceIS
Add --moments-only to skip the full integration replays. Run in the pinned
repository environment with official case118, NumPy and SciPy. No KF data,
case300, remote API, new seeds or repository writes are needed. The script
regenerates v2.2 reference banks and pilots. It does not score promotion.
"""
import argparse
import sys
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("root", type=Path)
parser.add_argument("--moments-only", action="store_true")
opts = parser.parse_args()
sys.path.insert(0, str(opts.root.resolve() / "scripts"))
import run_phase2_v22_study as study  # imports NumPy after setting thread limits
from archive_subspace_is import gates_and_estimators as gates
import numpy as np
from scipy.optimize import brentq
from scipy.special import kl_div
from scipy.stats import norm

DOMAIN = "ieee118"
R = 80
BUDGETS = (128, 256, 512)
EPS = np.array([.001, .01, .05, .1, .25])
args = SimpleNamespace(
    smoke=False, use_kf49_fixture=False, ieee_case_path=None, kf49_data_dir=None,
    domains=[DOMAIN], num_shards=96, ieee_replay_block_size=20,
)
cfg = study.configuration(args)
assert cfg["suite_seed"] == 2028 and cfg["seed"] == 20261231
dev = study.make_suite(args, cfg, DOMAIN, archive=True)
meta, model = study.fit_archive(dev, cfg, DOMAIN)
U, modes, masses = (model[k + "_m1"] for k in ("U", "modes", "weights"))
suite = study.make_suite(args, cfg, DOMAIN, archive=True, basis=U)
centers = np.vstack([modes, -modes])
assert U.shape == (99, 2) and len(model["tail_m1"]) == 425 and len(modes) == 2
assert study.PRIMARY == "focused_G_C_sqrt"
assert cfg["n_oracle"][DOMAIN] == 40000 and cfg["shift_replays"][DOMAIN] == R


def floor_from_paired_bank(W, B, n0):
    """Retrospective bound for fixed archive, task and estimator.

    W has pilots in rows, nominal hits in columns. Apply a minimum-of-pilots
    Markov bound conditional on the shared bank, then binary KL inversion on
    the [0,1] pilot expectation of each nominal hit weight divided by ten.
    The allocation spans 24 fixed IEEE days times three budgets and two steps.
    """
    pilots, h = W.shape
    a = .05 / (2 * 72)
    assert (W >= 0).all() and (W <= 10).all() and pilots == R and h > 0
    z = W.mean(axis=1).min() * a**(1 / R) / 10
    if not 0 < z < 1:
        raise ValueError("Degenerate diagnostic")

    def equation(u):
        return kl_div(z, u) + kl_div(1 - z, 1 - u) + np.log(a) / h

    if equation(1e-12) <= 0:
        return 0., 0.
    lo = max(0., 10 * brentq(equation, 1e-12, z) - 1e-9)
    # When lo > 1 we have (m - p)/(1 - p) >= m >= lo.
    return lo, (.99**2 * B / (B - n0) * lo if lo > 1 else 0.)


def rng_for(*parts):
    return np.random.default_rng(study.stream(DOMAIN, *parts))


def proposal_bank(task, group, index, B, Y):
    """Evaluate every pilot-conditioned likelihood ratio at every nominal hit."""
    n0 = study.N0_SCHEDULE[B]
    arms = gates._probe_arms(masses, n0, None)  # fixed allocation for even n0
    probes = np.vstack([
        gates._draw_pilot(U, centers[arms], n0, rng_for(5, group, index, B, j),
                          "focused", 1.15, 1.45, .35)
        for j in range(R)
    ])
    histories = (task.evaluate(probes) > task.gamma).reshape(R, n0)
    log_ratios, weights = [], []
    for hits in histories:
        abstain, info = gates._pilot_proposal(
            arms, hits, masses, "G_C_sqrt", study.H_SCHEDULE[B], .1, "fixed"
        )
        log_r = np.zeros(len(Y)) if abstain else gates._log_tilt_ratio(
            Y, centers, info["proposal_weights"], gates._scale(1.15, U.shape[1])
        )
        log_ratios.append(log_r)
        weights.append(gates._defensive_weights(log_r, info["alpha_eff"]))
    return histories.sum(axis=1), np.array(log_ratios), np.array(weights)


def probe(key):
    group, i = key
    gi = study.group_id(group)
    task = (suite.target_tasks if group == "aligned" else suite.shift_tasks)[i]
    assert task.gamma == 0
    Z = rng_for(4, gi, i).standard_normal((cfg["n_oracle"][DOMAIN], task.d))
    losses = task.evaluate(Z)
    hit = losses > task.gamma
    p = hit.mean()
    eta = gates.weighted_ru_cvar(losses, np.ones(len(losses)), return_eta=True)[1]
    Y = Z[hit] @ U
    low = np.linalg.norm(Y, axis=1) < 2
    hinge2 = np.maximum(losses[hit] - eta, 0)**2
    small = hinge2 == 0
    assert low.any() and small.any() and (~small).any()
    print(task.task_id, dict(bank=len(losses), p=p, hits=hit.sum(), eta=eta,
          low=low.mean(), low_given_extreme=low[~small].mean(),
          low_given_small=low[small].mean()), flush=True)
    for B in (BUDGETS if group == "shift" else (256,)):
        n0 = study.N0_SCHEDULE[B]
        H, logr, W = proposal_bank(task, gi, i, B, Y)
        delta = np.array([(logr <= np.log(e)).mean() for e in EPS])
        ratio = B / (B - n0) * (W.mean() - p) / (1 - p)
        lower = B / (B - n0) * (delta / (.1 + .9 * EPS) - p) / (1 - p)
        print(task.task_id, B, dict(
            hits_pilot=H.mean(), abstentions=(H < study.H_SCHEDULE[B]).sum(),
            m=W.mean(), W_low=W[:, low].mean(), share_low=W[:, low].sum()/W.sum(),
            W_max_low=W[:, low].max(), frac_W_gt_9_low=(W[:, low] > 9).mean(),
            frac_W_gt_9=(W > 9).mean(), share_small=W[:, small].sum()/W.sum(),
            hinge_second_moment_ratio=np.mean(W @ hinge2)/hinge2.sum(),
            raw_plugin=ratio, delta=delta.tolist(),
            threshold_floors=np.maximum(lower, 0.).tolist(),
        ), flush=True)
        if group == "shift":
            both = low & small
            print("N-2 day 9", B, dict(
                low_and_small=both.sum(), W_low_small=W[:, both].mean(),
                frac_W_gt_9_low_small=(W[:, both] > 9).mean(),
                lower_m_and_cv_risk=floor_from_paired_bank(W, B, n0),
            ), flush=True)
    return losses if group == "shift" else None


def outcomes(job):
    B, losses = job
    gi, i = study.group_id("shift"), 9
    task = suite.shift_tasks[i]
    p = np.mean(losses > task.gamma)
    cvar = gates.weighted_ru_cvar(losses, np.ones(len(losses)))
    truth = np.array([p, p, cvar])
    specs = study.arm_matrix(DOMAIN, model, B)
    estimates = []
    for j in range(R):
        pair = []
        for arm in (study.MC, study.PRIMARY):
            fn, pars, kw = specs[arm]
            res = fn(task, B, rng_for(5, gi, i, B, j), *pars, **kw)
            zero = res.extra["target_frac_zero_is"]
            assert abs(res.p_raw + zero - res.extra["mean_weight"]) < 1e-11
            pair.append([res.p_raw, res.p_cv, res.cvar_99])
        estimates.append(pair)
    mse = np.mean((np.array(estimates) - truth)**2, axis=0)
    print("N-2 day 9", B, "p, CVaR", p, cvar,
          "MSE primary/MC (raw, cv, RU)", mse[1]/mse[0],
          "VRF", mse[0]/mse[1], "MC vs plug-in Bernoulli variance",
          mse[0, 0]/(p*(1-p)/B), flush=True)


if __name__ == "__main__":
    print("Fit", U.shape, len(model["tail_m1"]), modes, masses,
          "eigenvalues", meta["operators"]["m1"]["eigenvalues"][:6])
    print("z=2.627 two-sided p, 27-fold adjusted, Bonferroni z for 18 tests",
          2*norm.sf(2.627), 54*norm.sf(2.627), norm.isf(.05/36))
    print("epsilon grid", EPS)
    with get_context("fork").Pool(3) as pool:
        jobs = [("shift", 9), ("aligned", 9), ("aligned", 1)]
        bank, _, _ = pool.map(probe, jobs, chunksize=1)
        if not opts.moments_only:
            pool.map(outcomes, [(B, bank) for B in BUDGETS], chunksize=1)
