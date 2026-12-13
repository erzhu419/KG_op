"""Replay both Phase-0 slope solvers on development blocks without touching shards.

The historical producer mapping comes from the supplied block assignments.
Differences and decision counts cover successful paired fits only.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import scipy
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from metaprior_var import benchmarks as bench
from metaprior_var.baselines import Signed2SlopeGamma, Signed2SlopeGammaReg, _intercept
from metaprior_var.likelihood import contrast_data
from metaprior_var.shards import encode

PRE_PATCH, NEWTON = "be783e36", "54893e36"
MODELS = (Signed2SlopeGamma, Signed2SlopeGammaReg)


def _pre_patch_predict(model, X, S2, r, test):
    """be783e36 two-slope branch, including its single Hessian polish on success."""
    y, a = contrast_data(S2, r)
    U = model._design(X)
    beta = np.zeros(2)
    if y.any():
        V = U - np.average(U, weights=a, axis=0)
        log_mass = np.log(a * y, where=y > 0, out=np.full_like(y, -np.inf))
        total = a.sum()

        def profile(b):
            linear = V @ b
            z = log_mass - linear
            norm = logsumexp(z)
            value = a @ linear + total * norm + model.ridge * (b @ b)
            grad = V.T @ (a - total * np.exp(z - norm)) + 2 * model.ridge * b
            return float(value), grad

        optimum = minimize(profile, beta, jac=True, method="L-BFGS-B",
                           options={"gtol": 1e-12, "ftol": 1e-15, "maxls": 50})
        if not optimum.success:
            raise ArithmeticError(optimum.message)
        beta = optimum.x
        grad = profile(beta)[1]
        p = softmax(log_mass - V @ beta)
        centered = V - p @ V
        H = total * ((centered.T * p) @ centered) + 2 * model.ridge * np.eye(2)
        trial = beta - np.linalg.lstsq(H, grad, rcond=None)[0]
        if np.linalg.norm(profile(trial)[1]) < np.linalg.norm(grad):
            beta = trial
    return _intercept(y, a, U @ beta) + model._design(test) @ beta


def _cases(block):
    """Reuse the V2 random streams, including both reversal worlds per budget."""
    for b in bench.REVERSAL_AMPLITUDES:
        src = bench.fit_source_archive(bench.reversal_archive(block, b))
        for N, r in bench.REVERSAL_BUDGETS:
            worlds = bench.sign_reversal_pair(block, b, N, r)
            for sign, target in zip((1, -1), worlds):
                cell = dict(b=b, N=N, r=r, world="plus" if sign > 0 else "minus")
                yield "sign_reversal", cell, src, target, sign * b * bench._phi(target.test), None
    for src, target, surface, _, meta in bench._partial_cases(block):
        yield "partial_transfer", meta["cell"], src, target, surface(target.test), None
    for src, target, surface, _, meta, mean in bench._contamination_cases(block):
        truth = surface(target.test[:bench.N_EVAL])
        yield "contamination", meta["cell"], src, target, truth, mean


def reconcile_block(block: int) -> dict:
    if not 0 <= block < 32:
        raise ValueError("expected a Phase-0 development block in 0–31")
    stats = {cls.__name__: dict(comparisons=0, max_abs_prediction_diff=0.,
                                max_abs_mse_diff=0., menu_decisions=0,
                                changed_menu_decisions=0) for cls in MODELS}
    failures = []
    for experiment, cell, src, target, truth, menu_mean in _cases(block):
        args = target.contrasts
        for cls in MODELS:
            method = cls.__name__
            model = cls(src)
            new = model.predict(*args)
            if not np.isfinite(new).all():
                raise ArithmeticError(f"nonfinite Newton prediction for {method} in {cell}")
            try:
                old = _pre_patch_predict(model, *args)
            except ArithmeticError as exc:
                failures.append(dict(experiment=experiment, cell=cell, method=method,
                                     ridge=model.ridge, message=str(exc)))
                continue
            if not np.isfinite(old).all():
                raise ArithmeticError(f"nonfinite pre-patch prediction for {method} in {cell}")
            result = stats[method]
            result["comparisons"] += 1
            result["max_abs_prediction_diff"] = max(
                result["max_abs_prediction_diff"], float(np.max(np.abs(old - new))))
            predictions = dict(old=old, new=new)
            mse = bench._losses(predictions, truth)
            result["max_abs_mse_diff"] = max(result["max_abs_mse_diff"], abs(mse["old"] - mse["new"]))
            if menu_mean is not None:
                # Compare the actual menu indices, including choices with equal regret.
                choices = bench._var_decisions(predictions, target, menu_mean)
                result["menu_decisions"] += len(bench.MEAN_MODELS)
                result["changed_menu_decisions"] += sum(
                    choices["old"][key] != choices["new"][key] for key in bench.MEAN_MODELS)
    return dict(block=block, historical_producer=NEWTON if block == 9 else PRE_PATCH,
                methods=stats, pre_patch_failures=failures)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block-start", type=int, default=0)
    parser.add_argument("--block-count", type=int, help="defaults to all remaining blocks through 31")
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()
    start = args.block_start
    stop = 32 if args.block_count is None else start + args.block_count
    if not 0 <= start < stop <= 32:
        parser.error("select a nonempty range of Phase-0 development blocks in 0–31")
    ledger = dict(pre_patch=PRE_PATCH, newton=NEWTON, numpy_version=np.__version__,
                  scipy_version=scipy.__version__,
                  blocks=[reconcile_block(block) for block in range(start, stop)])
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(encode(ledger) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
