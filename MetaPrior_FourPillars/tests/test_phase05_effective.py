"""Exercise the V3 effective expert schema with synthetic archives and targets."""
from copy import deepcopy
from itertools import product

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.stats import t

from metaprior_var import benchmarks as bench
from metaprior_var import phase05 as study
from metaprior_var.archive import fit_source_archive
from metaprior_var.phase05_summary import CONFIRMATION, _theorem3

FOUR = "Protected_4State_Skew"
GLOBAL = "GlobalProtected_Cal_Skew"


def test_effective_experts_in_confirmation_rows_and_validation():
    rng = np.random.default_rng(585)
    grid = np.asarray(list(product((-1., 1.), repeat=6)))

    def surface(x):
        return .3 * x[:, 0]

    rows = []
    for cell in study.cells(CONFIRMATION, smoke=True):
        # Constant contrasts retain no features. A pure Walsh main effect retains just one.
        constant = "regime" in cell
        tasks = [(grid, np.ones(len(grid)) if constant else np.exp(surface(grid)), 4)]
        src = fit_source_archive(tasks)
        X = grid[rng.choice(len(grid), cell["N"], replace=False)]
        Y = bench._raw(rng, surface(X), cell["r"], study._mean(X))
        test = bench.cube(rng, bench.N_EVAL + bench.MENU, grid.shape[1])
        target = bench.Target(X, Y, test)
        row = study._confirmation_row(src, target, surface, 2.4 if constant else 1.9,
                                      ("signed", "cold"))
        assert row["empty_blocks"] == dict(main_empty=constant, pair_empty=True)
        for main, pair in row["q"].values():
            cold = [1.] + [0.] * (len(main) - 1)
            assert_allclose(pair, cold, atol=1e-15)
            if constant:
                assert main == cold
            else:
                assert min(main) > 0.
        for method, prior in [(FOUR, [.625, .1875, .09375, .09375]), (GLOBAL, [.5, .25, .25])]:
            diag = row["protected"][method]
            penalties = -np.log([1.] if constant else prior) / diag["eta"]
            assert_allclose(np.subtract(diag["bounds"], diag["expert_kl"]), penalties)
            assert diag["penalty_min"] == pytest.approx(penalties.min())
        rows.append(dict(cell=cell, archive_hash=bench._digest(tasks),
                         screen_recall=dict(main=float(not constant), pair=0.), **row))

    def validate(data):
        study.validate(study.pack(CONFIRMATION, 0, True, data))

    validate(rows)
    damaged = deepcopy(rows)
    damaged[0]["protected"][FOUR]["bounds"].append(0.)
    with pytest.raises(ValueError, match="invalid length"):
        validate(damaged)
    damaged = deepcopy(rows)
    damaged[1]["protected"][FOUR]["bounds"][-1] += 1.
    with pytest.raises(ValueError, match="inconsistent protected diagnostics"):
        validate(damaged)
    damaged = deepcopy(rows)
    damaged[1]["q"]["DiagQ_4State_Skew"][1] = [.5, .5, 0., 0.]
    with pytest.raises(ValueError, match="transfer mass on an empty block"):
        validate(damaged)


def test_theorem3_aligns_effective_main_and_pair_experts_across_blocks():
    # Distinct optima force a fixed mask comparison across the four archive patterns.
    main_only, pair_only = [12., 14., 2., 11.], [11., 1., 14., 13.]
    joint = np.arange(16, dtype=float) + 1.

    def row(main_empty, pair_empty, bounds):
        diag = dict(kl=1., bounds=bounds, max_mgf=1., max_curvature=-.1,
                    excess_over_cold=0., penalty_min=0., max_possible_kl=20., nonvacuous=True)
        return dict(empty_blocks=dict(main_empty=main_empty, pair_empty=pair_empty),
                    protected={FOUR: diag})

    rows = [row(True, True, [1.]), row(False, True, main_only),
            row(True, False, pair_only), row(False, False, joint.tolist())]
    summary = _theorem3(rows, FOUR)
    # The four-state lattice varies the pair coordinate fastest.
    bounds = np.stack([np.ones(16), np.repeat(main_only, 4), np.tile(pair_only, 4), joint])
    assert summary["expert"] == np.argmin(bounds.mean(axis=0)) == 9
    assert summary["oracle"] == bounds.mean(axis=0).min()
    gaps = 1. - bounds
    upper = gaps.mean(axis=0) + t.ppf(1 - .05 / 16, 3) * gaps.std(axis=0, ddof=1) / 2
    assert summary["gap"]["ucb95"] == pytest.approx(upper.max())
