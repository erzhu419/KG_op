"""Deterministic Study 1 selector fixtures without development campaigns."""

from dataclasses import asdict
from fractions import Fraction

import pytest


@pytest.fixture
def synthetic_tuning():
    from shared_rule_simopt.baselines import study1_baselines as controls
    from shared_rule_simopt.experiments import study1_runner as runner

    def tune(source, dry):
        assert not dry
        design = runner._tuning_design(source)
        classes = [controls.BestDevFixed, controls.PooledPlusLocalOverride, controls.ContextualRS]
        plan = runner._v1(source[0]).plan
        if source[0]["panel"] == "A" and plan.sample and plan.sweep is not None:
            classes.append(controls.TunedCUSUM)
        configs, reports = {}, {}
        for cls in classes:
            grid = sorted(cls.grid(design), key=repr)
            configs[cls.__name__] = asdict(grid[0])
            spent = 7 if cls is controls.ContextualRS else 0
            candidates = {repr(c): dict(mean_risk="1", mean_blocks="0") for c in grid}
            candidates[repr(grid[-1])]["mean_blocks"] = str(Fraction(spent, 64 * len(source)))
            reports[cls.__name__] = dict(
                winner=repr(grid[0]), roots=[64] * len(source), candidates=candidates,
                offline_blocks=spent, cpu_seconds=0.5, wall_seconds=1.0, tied_minima=len(grid),
            )
        return configs, reports

    return tune
