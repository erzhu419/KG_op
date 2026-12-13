"""Frozen Phase-0.5 designs, prediction ladders, scoring and version-3 shards."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from itertools import groupby, product
import json
from math import isclose, sqrt
from pathlib import Path
import re
from typing import Iterable, Iterator

import numpy as np
from scipy.fft import idct

from . import baselines as controls
from . import benchmarks as bench
from . import shards
from .archive import Float, SourceArchive, Task, fit_source_archive
from .benchmarks import CONTAMINATION, M, MEAN_MODELS, MENU, N_EVAL, RATES, REGIMES, Target, cube
from .kernels import SPECTRAL_CONTROLS, spectral_kernel, spectral_weights, weighted_spectral_kernel
from .likelihood import fit_gamma_laplace_1d_skew, sample_variance
from .shards import code_provenance, encode, producer_fingerprint
from .theory import (
    decode_pair, decode_pair_invariant, rank1_multipair_lower_bound, scale_invariant_info,
)
from .transfer import (
    MASKS_3_CAL, MASKS_4, PRIOR_4, BlockwiseGammaTransfer, Mask, SequentialResult,
    merge_effective_masks,
)

PHASE05_VERSION = 3
EXPERIMENTS = ("exp05a_scale_allocation", "exp05b_multipair_partial",
               "exp05c_ladder_confirmation", "exp05d_spectral_diagnostic")
AMPLITUDES = (0.25, 0.40)
SCALES = ("known_scale", "unknown_scale")
ARCHIVE_BUDGETS = tuple((B, B // r, r) for B in (64, 128) for r in (2, 4, 8, 16, 32))
# Prespecified recall diagnostic across both target budgets. Never filter on recall.
STRONG_ARM_B = dict(B=128, n_s=16, r_s=8, b=0.40)
HIGH_RECALL_THRESHOLD = 0.80
TARGET_BUDGETS = ((14, 4), (16, 2))
METHODS_A = (
    "DecodedGamma_Skew", "DecodedGamma_Raw", "DecodedLogRidge",
    "DecodedGamma_Inv_Skew", "DecodedGamma_Inv_Raw", "DecodedLogRidge_Inv",
    "FixedZeroBaseline", "DiagQ_4State_Skew", "TargetOnlyOAK_Skew",
)
_COMMON = (
    "Legacy3_Raw", "Legacy3_Skew", "FullQ_3State_Skew", "FullQ_3State_Cal_Skew",
    "DiagQ_3State_Fixed_Skew", "DiagQ_3State_Cal_Skew",
    "DiagQ_4State_Skew", "DiagQ_4State_InterceptSkew", "DiagQ_4State_CenteredSkew",
    "Protected_4State_Skew", "GlobalWarmCold_Skew", "GlobalCalibrated_Skew",
    "GlobalCalibrated2_Skew", "GlobalProtected_Cal_Skew", "Bayesian2SlopeGamma_Skew",
    "UnconditionalPool_Skew", "Signed2SlopeGamma", "Signed2SlopeGammaReg",
    "ScreenedPerPairGammaRidge_Skew", "DiagRE_Gamma_Skew",
    "TargetOnlyOAK_Skew", "TargetOnlyOAK_Raw", "LogVarGaussian_OAK_4State",
    "PooledConstBaseline", "FixedZeroBaseline",
)
METHODS_B = (*_COMMON, "OracleSupport_Gamma_Skew")
METHODS_C = (*_COMMON, "ArchiveOnlyBaseline",
             "SKIMFA_Gamma_Skew", "DSP_Het_Gamma_Skew", "BlockOracle_DiagQ_Skew")
METHODS_D = ("FixedZeroBaseline", *(name + "_Skew" for name in SPECTRAL_CONTROLS),
             "rand_rot_decay_Skew", "DCT8_Skew", "FPCA8_Skew", "RandRot8_Skew")
_PROTECTED = {"Protected_4State_Skew": (MASKS_4, PRIOR_4),
              "GlobalProtected_Cal_Skew": (controls.GlobalCalibrated.masks,
                                          controls.GlobalCalibrated.prior)}
_Q = {"DiagQ_4State_Skew": 4, "DiagQ_3State_Cal_Skew": 3}


def cells(experiment: str, smoke: bool = False) -> list[dict]:
    """A smoke cell is an actual design cell with the same stream and full ladder."""
    if experiment == EXPERIMENTS[0]:
        return [dict(B=B, n_s=B // rs, r_s=rs, polarity="random_sign", b=b,
                     scale_regime=scale, N=16, r=2)
                for B, b, scale, rs in product((64, 128), AMPLITUDES, SCALES, (2, 4, 8, 16, 32))
                if not smoke or (B == 128 and b == .25 and rs in (8, 16))]
    if experiment == EXPERIMENTS[1]:
        return [dict(B=B, n_s=ns, r_s=rs, b=b, N=N, r=r)
                for b, (B, ns, rs), (N, r) in product(AMPLITUDES, ARCHIVE_BUDGETS, TARGET_BUDGETS)
                if not smoke or dict(B=B, n_s=ns, r_s=rs, b=b) == STRONG_ARM_B]
    if experiment == EXPERIMENTS[2]:
        partial = [dict(part="partial_transfer", regime=regime, N=N, r=r)
                   for regime, (N, r) in product(REGIMES, TARGET_BUDGETS)
                   if not smoke or (regime == REGIMES[-1] and r == 4)]
        contamination = [dict(part="contamination", kind=kind, rho=rho, N=16, r=2)
                         for kind, rho in product(CONTAMINATION, RATES)
                         if not smoke or (kind == "coherent_adversarial" and rho == 1.)]
        return partial + contamination
    if experiment == EXPERIMENTS[3]:
        return [dict(frequency=frequency, negative_control=True, N=28, r=4)
                for frequency in ("low", "high")]
    raise ValueError("unknown Phase-0.5 experiment")


COUNT = {exp: len(cells(exp)) for exp in EXPERIMENTS}


def _streams(block: int, experiment: int, *indices: int) -> tuple[np.random.Generator, ...]:
    # Index by the actual design, never by a worker ID or a filtered cell position.
    seed = np.random.SeedSequence([505197, experiment, block, *indices])
    return tuple(np.random.default_rng(child) for child in seed.spawn(5))


def _target_hash(target: Target) -> str:
    h = sha256()
    for matrix in (target.X, target.Y, target.test):
        h.update(np.asarray(matrix.shape, "<i8").tobytes())
        h.update(np.ascontiguousarray(matrix, dtype="<f8").tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class _ArchivePool:
    """Independent site and replicate indices shared by every allocation in one block."""
    X_pool: Float
    Z_pool: Float
    alpha_z: Float
    signs: Float

    @classmethod
    def draw(cls, design, noise, levels, d: int, signs: Float) -> _ArchivePool:
        return cls(cube(design, M * 64, d).reshape(M, 64, d),
                   noise.normal(size=(M, 64, 32)), levels.normal(size=M), signs)

    def tasks(self, n: int, r: int, b: float, scale: float, pairs: np.ndarray,
              mains: np.ndarray | None = None) -> list[Task]:
        X, Z = self.X_pool[:, :n, :], self.Z_pool[:, :n, :r]
        terms = X[:, :, pairs].prod(axis=-1)
        g = scale * self.alpha_z[:, None] + b * (terms * self.signs.reshape(M, 1, -1)).sum(axis=-1)
        if mains is not None:
            g += .15 * X[:, :, mains].sum(axis=-1)
        Y = np.exp(g[:, :, None] / 2) * Z
        return [(x, sample_variance(y), r) for x, y in zip(X, Y)]


def _term(X: Float, pair: tuple[int, int]) -> Float:
    return X[:, pair[0]] * X[:, pair[1]]


def _allocation(block: int, grid: list[dict]) -> Iterator[dict]:
    latent, design, noise, panel, levels = _streams(block, 1)
    truth = tuple(sorted(map(int, latent.choice(60, 2, replace=False))))
    signs = latent.choice([-1., 1.], M)
    X, z, test = cube(design, 16, 60), noise.normal(size=(16, 2)), cube(panel, N_EVAL, 60)
    pool = _ArchivePool.draw(design, noise, levels, 60, signs)
    targets = {}
    for cell in grid:
        b, n, r = cell["b"], cell["n_s"], cell["r_s"]
        if b not in targets:
            target = Target(X, np.exp(b * _term(X, truth)[:, None] / 2) * z, test)
            args = target.contrasts
            cold = controls.TargetOnlyOAK(skew_correct=True, merge_duplicates=True).predict(*args)
            targets[b] = target, args, cold
        target, args, cold = targets[b]
        scale = 1.0 if cell["scale_regime"] == "unknown_scale" else 0.0
        tasks = pool.tasks(n, r, b, scale, np.array([truth]))
        known, inv = decode_pair(tasks, b, 0.), decode_pair_invariant(tasks, b, 0.)
        src = fit_source_archive(tasks)
        model = BlockwiseGammaTransfer(src, MASKS_4, structure_mode="diag_Q", merge_duplicates=True)
        pred = {"DiagQ_4State_Skew": model.predict_eb(*args, skew_correct=True).mean,
                "TargetOnlyOAK_Skew": cold,
                "FixedZeroBaseline": controls.FixedZeroBaseline().predict(*args)}
        for suffix, pair in (("", known), ("_Inv", inv)):
            phi, fresh = _term(X, pair), _term(test, pair)
            raw, skew = fit_gamma_laplace_1d_skew(args[1], 2, phi)
            pred[f"DecodedGamma{suffix}_Raw"] = raw.mode * fresh
            pred[f"DecodedGamma{suffix}_Skew"] = skew * fresh
            pred[f"DecodedLogRidge{suffix}"] = controls.DecodedLogRidge(phi, args[1], 2, fresh)
        row = dict(cell=cell, archive_hash=bench._digest(tasks), target_hash=_target_hash(target),
                   recovered_known=int(known == truth), recovered_inv=int(inv == truth),
                   screen_recall=int(truth in set(map(tuple, src.pair.indices))),
                   scale_invariant_info=scale_invariant_info(n, r, b))
        bench._record_losses(row, pred, b * _term(test, truth), 2 * b)
        row["rmse"] = {m: sqrt(v) for m, v in row["mse"].items()}
        yield row


def _predict(src: SourceArchive, target: Target, L: float
             ) -> tuple[dict[str, Float], dict[str, SequentialResult], dict]:
    """Shared deployable ladder. Inputs exclude supports, truth, cell labels and seeds."""
    args = target.contrasts
    legacy = BlockwiseGammaTransfer(src, merge_duplicates=True)
    full = BlockwiseGammaTransfer(src, structure_mode="full_Q", merge_duplicates=True)
    full_cal = BlockwiseGammaTransfer(src, MASKS_3_CAL, structure_mode="full_Q", merge_duplicates=True)
    diag_fixed = BlockwiseGammaTransfer(src, structure_mode="diag_Q", merge_duplicates=True)
    nested = BlockwiseGammaTransfer(src, MASKS_3_CAL, structure_mode="diag_Q", merge_duplicates=True)
    four = BlockwiseGammaTransfer(src, MASKS_4, structure_mode="diag_Q", merge_duplicates=True)
    cal = controls.GlobalCalibrated(src, skew_correct=True, merge_duplicates=True)
    eb3 = nested.predict_eb(*args, skew_correct=True)
    eb4 = four.predict_eb(*args, skew_correct=True)
    q = {"DiagQ_3State_Cal_Skew": eb3.q.tolist(), "DiagQ_4State_Skew": eb4.q.tolist()}
    pred = {
        "Legacy3_Raw": legacy.predict_eb(*args).mean,
        "Legacy3_Skew": legacy.predict_eb(*args, skew_correct=True).mean,
        "FullQ_3State_Skew": full.predict_eb(*args, skew_correct=True).mean,
        "FullQ_3State_Cal_Skew": full_cal.predict_eb(*args, skew_correct=True).mean,
        "DiagQ_3State_Fixed_Skew": diag_fixed.predict_eb(*args, skew_correct=True).mean,
        "DiagQ_3State_Cal_Skew": eb3.mean,
        "DiagQ_4State_Skew": eb4.mean,
        "LogVarGaussian_OAK_4State": four.predict_eb(*args, gaussian=True).mean,
        "GlobalCalibrated_Skew": cal.predict(*args),
        "TargetOnlyOAK_Raw": controls.TargetOnlyOAK(merge_duplicates=True).predict(*args),
    }
    for name, mode in (("Intercept", "intercept_only"), ("Centered", "centered_only")):
        pred[f"DiagQ_4State_{name}Skew"] = four.predict_eb(
            *args, skew_correct=True, skew_mode=mode).mean
    for cls in (controls.GlobalWarmCold, controls.GlobalCalibrated2, controls.UnconditionalPool,
                controls.TargetOnlyOAK):
        pred[cls.__name__ + "_Skew"] = cls(src, skew_correct=True, merge_duplicates=True).predict(*args)
    for cls in (controls.Bayesian2SlopeGamma, controls.ScreenedPerPairGammaRidge, controls.DiagRE_Gamma):
        pred[cls.__name__ + "_Skew"] = cls(src, skew_correct=True).predict(*args)
    for cls in (controls.Signed2SlopeGamma, controls.Signed2SlopeGammaReg,
                controls.PooledConstBaseline, controls.FixedZeroBaseline):
        pred[cls.__name__] = cls(src).predict(*args)
    prequential = dict(L=L, a_max=(args[2] - 1) / 2, skew_correct=True)
    seq = {"Protected_4State_Skew": four.predict_protected_sequential(*args, **prequential),
           "GlobalProtected_Cal_Skew": cal.predict_protected_sequential(*args, **prequential)}
    pred.update({m: s.mean for m, s in seq.items()})
    return pred, seq, q


def _mean(X: Float) -> Float:
    return .20 * X[:, -1] + .10 * X[:, -2]


def _score(target: Target, surface: bench.Surface, pred: dict[str, Float],
           seq: dict[str, SequentialResult], L: float) -> dict:
    """Truth enters only after every method has delivered forecasts on the same sites."""
    truth = surface(target.test[:N_EVAL])
    errors = {m: g[:N_EVAL] - truth for m, g in pred.items()}
    menu = target.test[-MENU:]
    row = dict(target_hash=_target_hash(target),
               level_bias={m: float(e.mean()) for m, e in errors.items()},
               spatial_mse={m: float(e.var()) for m, e in errors.items()},
               regret=bench._var_regret(pred, target, surface(menu), _mean(menu)),
               protected={m: s.diagnostics(surface(target.X), target.Y.shape[1], expanded=True)
                          for m, s in seq.items()})
    bench._record_losses(row, pred, truth, L)
    return row


def _pair_subspace_mse(src: SourceArchive, target: Target, pred: dict[str, Float],
                       pairs: np.ndarray, theta: Float) -> dict[str, float]:
    """Exact population loss on the three orthonormal active interactions.

    Before fresh-site clipping each method is a quadratic Walsh polynomial. Its
    span consists of all mains, explicit pairs and one cold pair section per training row.
    Recover coordinates from predictions alone using an overdetermined identity,
    then read off Walsh coefficients. No empirical correlations with truth enter.
    """
    X, Z = target.X, target.test
    interactions = np.unique(np.vstack((src.pair.indices, pairs)), axis=0)
    cross = Z @ X.T
    # ((z.x)^2 - d)/2 = sum_{j<k} z_j z_k x_j x_k.
    basis = np.column_stack((np.ones(len(Z)), Z, Z[:, interactions].prod(axis=2),
                             (cross**2 - X.shape[1]) / 2))
    values = np.column_stack(list(pred.values()))
    coef, _, rank, _ = np.linalg.lstsq(basis, values, rcond=None)
    if rank != basis.shape[1] or not np.allclose(basis @ coef, values, atol=1e-10, rtol=1e-10):
        raise ArithmeticError("unidentified or non-quadratic pre-clipping predictions")
    index = {tuple(pair): j for j, pair in enumerate(interactions, start=1 + X.shape[1])}
    explicit = coef[[index[tuple(pair)] for pair in pairs]]
    cold = X[:, pairs].prod(axis=2).T @ coef[-len(X):]
    loss = np.sum((explicit + cold - theta[:, None])**2, axis=0)
    return dict(zip(pred, map(float, loss)))


def _multipair(block: int, grid: list[dict]) -> Iterator[dict]:
    latent, design, noise, panel, menu = _streams(block, 2)
    active = latent.choice(98, 9, replace=False)  # last two coordinates reserved for the mean
    mains, pairs = active[:3], np.sort(active[3:].reshape(3, 2), axis=1)
    signs = latent.choice([-1., 1.], (M, 3))
    X_all, z = cube(design, 16, 100), noise.normal(size=(16, 4))
    test = np.vstack((cube(panel, N_EVAL, 100), cube(menu, MENU, 100)))
    # Preserve B's original latent order: task signs, nuisance levels, then target signs.
    pool = _ArchivePool.draw(design, noise, latent, 100, signs)
    target_signs = latent.choice([-1., 1.], 3)

    def features(x):
        return np.column_stack((x[:, mains], x[:, pairs].prod(axis=2)))

    def group(cell):
        return cell["b"], cell["B"], cell["n_s"], cell["r_s"]

    targets = {}
    for (b, _, ns, rs), budgets in groupby(grid, group):
        def surface(x):
            return .15 * x[:, mains].sum(axis=1) + b * (x[:, pairs].prod(axis=2) @ target_signs)

        tasks = pool.tasks(ns, rs, b, .5, pairs, mains)
        src = fit_source_archive(tasks)
        digest = bench._digest(tasks)
        recall = dict(main=len(set(mains) & set(src.main.indices[:, 0])) / 3,
                      pair=len(set(map(tuple, pairs)) & set(map(tuple, src.pair.indices))) / 3)
        for cell in budgets:
            N, r = cell["N"], cell["r"]
            if (b, N, r) not in targets:
                X = X_all[:N]
                Y = _mean(X)[:, None] + np.exp(surface(X)[:, None] / 2) * z[:N, :r]
                targets[b, N, r] = Target(X, Y, test)
            target = targets[b, N, r]
            X, Y = target.X, target.Y
            L = 3.3  # fixed before choosing b, covers 3 * (.15 + .40) in either direction
            pred, seq, q = _predict(src, target, L)
            # Diagnostic only. Supply unsigned columns, never active signs or amplitudes.
            pred["OracleSupport_Gamma_Skew"] = controls.predict_gamma_basis(
                features(X), sample_variance(Y), r, features(test), skew_correct=True)
            row = _score(target, surface, pred, seq, L)
            for costs in row["regret"].values():
                del costs["fitted_known_support"]
            linear = {**pred, **{m: s.unclipped_mean for m, s in seq.items()}}
            pair_loss = _pair_subspace_mse(src, target, linear, pairs, b * target_signs)
            yield dict(cell=cell, archive_hash=digest, screen_recall=recall, q=q,
                       empty_blocks=_empty_blocks(src),
                       pair_subspace_mse=pair_loss, rank1_lower_bound=rank1_multipair_lower_bound(3, b),
                       **row)


def _empty_blocks(src: SourceArchive) -> dict[str, bool]:
    return dict(main_empty=len(src.main.indices) == 0, pair_empty=len(src.pair.indices) == 0)


def _confirmation_row(src: SourceArchive, target: Target, surface: bench.Surface,
                      L: float, mask: Mask) -> dict:
    pred, seq, q = _predict(src, target, L)
    args = target.contrasts
    for cls in (controls.SKIMFA_Gamma, controls.DSP_Het_Gamma):
        pred[cls.__name__ + "_Skew"] = cls(src, skew_correct=True).predict(*args)
    pred["ArchiveOnlyBaseline"] = controls.ArchiveOnlyBaseline(src).predict(*args)
    # A separate diagnostic receives the prespecified block mask only.
    pred["BlockOracle_DiagQ_Skew"] = controls.BlockOracle(
        src, mask, skew_correct=True, structure_mode="diag_Q", merge_duplicates=True).predict(*args)
    return dict(q=q, empty_blocks=_empty_blocks(src), **_score(target, surface, pred, seq, L))


def _confirmation(block: int, grid: list[dict]) -> Iterator[dict]:
    """Replay the original archive laws and stream indices on fresh blocks."""
    for j, regime in enumerate(REGIMES):
        budgets = {(c["N"], c["r"]): c for c in grid if c.get("regime") == regime}
        if not budgets:
            continue
        source, design, noise, panel, menu = bench._streams(bench.EXPERIMENTS[1], block, j)
        count = 3 if j >= 2 else 2
        tasks = bench._partial_tasks(source, count, j == 2)
        src = fit_source_archive(tasks)
        recall = bench._screen_diagnostics(src, count, 10 if j == 3 else 0)["screen_recall"]
        signs = design.choice([-1., 1.], count) if j == 2 else np.full(count, -1. if j == 0 else 1.)
        mask = (("signed", "structure"), ("structure", "signed"),
                ("signed", "structure"), ("signed", "cold"))[j]

        def partial(x):
            if j == 3:
                return .15 * x[:, :3].sum(axis=1) + bench._effects(x, 0, signs, shift=10)
            return bench._effects(x, -1 if j == 1 else 1, signs)

        candidates = cube(menu, MENU, 100)
        # Draw in the original order even when an intermediate budget is omitted.
        for N, r in bench.BUDGETS:
            X = cube(design, N, 100)
            Y = bench._raw(noise, partial(X), r, _mean(X))
            test = np.vstack((cube(panel, N_EVAL, 100), candidates))
            if (N, r) in budgets:
                row = _confirmation_row(src, Target(X, Y, test), partial, 2.4, mask)
                yield dict(cell=budgets[N, r], archive_hash=bench._digest(tasks),
                           screen_recall=recall, **row)

    def clean(x):
        return bench._effects(x, 1, np.ones(2))

    _, design, noise, panel, menu = bench._streams(bench.EXPERIMENTS[3], block, 1)
    X = cube(design, 16, 100)
    test = np.vstack((cube(panel, N_EVAL, 100), cube(menu, MENU, 100)))
    target = Target(X, bench._raw(noise, clean(X), 2, _mean(X)), test)
    for cell in grid:
        if cell["part"] != "contamination":
            continue
        kind, rho = cell["kind"], cell["rho"]
        index = CONTAMINATION.index(kind) * len(RATES) + RATES.index(rho)
        source, *_ = bench._streams(bench.EXPERIMENTS[3], block, index + 1)
        tasks = bench._contamination_tasks(source, kind, rho)
        src = fit_source_archive(tasks)
        state = ("signed" if not rho else
                 "structure" if kind in ("indep_sign_flip", "coherent_adversarial") else "cold")
        row = _confirmation_row(src, target, clean, 1.9, (state, state))
        yield dict(cell=cell, archive_hash=bench._digest(tasks),
                   screen_recall=bench._screen_diagnostics(src, 2)["screen_recall"], **row)


def _spectral_grams(scores: Float, n: int, rotation: Float) -> dict[str, Float]:
    """Matched decay weights and equal-rank linear controls, scaled on training sites."""
    raw = idct(scores, type=2, axis=1, norm="ortho")
    centered = raw - raw[:n].mean(axis=0)
    _, _, vt = np.linalg.svd(centered[:n], full_matrices=False)
    rotated = raw @ rotation
    grams = {name: 4 + spectral_kernel(raw, raw[:n], name) for name in SPECTRAL_CONTROLS}
    weights = spectral_weights(raw.shape[1], "dct_decay")
    grams["rand_rot_decay"] = 4 + weighted_spectral_kernel(rotated, rotated[:n], weights)
    for name, features in (("DCT8", scores[:, :8]), ("FPCA8", centered @ vt[:8].T),
                           ("RandRot8", rotated[:, :8])):
        energy = np.mean(np.sum(features[:n]**2, axis=1))
        grams[name] = 4 + features @ features[:n].T / energy
    return grams


def _spectral(block: int, grid: list[dict]) -> Iterator[dict]:
    """Negative control only. The two frequency truths share one noise and design draw."""
    basis, design, noise, panel, _ = _streams(block, 4)
    n, r, d = 28, 4, 64
    scores = np.vstack((design.uniform(-1, 1, (n, d)), panel.uniform(-1, 1, (N_EVAL, d))))
    Q, R = np.linalg.qr(basis.standard_normal((d, d)))
    rotation = Q * np.sign(np.diag(R))  # Haar orthogonal, independent of sites and outcomes
    grams = _spectral_grams(scores, n, rotation)
    z = noise.standard_normal((n, r))
    for cell in grid:
        g = .6 * scores[:, 0 if cell["frequency"] == "low" else -1]
        Y = np.exp(g[:n, None] / 2) * z
        y = sample_variance(Y)
        pred = {name + "_Skew": controls.predict_gamma_kernel(
            K[:n], y, r, K[n:], skew_correct=True) for name, K in grams.items()}
        pred["FixedZeroBaseline"] = np.zeros(N_EVAL)
        target = Target(scores[:n], Y, scores[n:])
        row = dict(cell=cell, target_hash=_target_hash(target))
        bench._record_losses(row, pred, g[n:], 1.2)
        yield row


def run_block(experiment: str, block: int, smoke: bool = False) -> list[dict]:
    if type(block) is not int or block < 0:
        raise ValueError("invalid block")
    grid = cells(experiment, smoke)
    generate = (_allocation, _multipair, _confirmation, _spectral)[EXPERIMENTS.index(experiment)]
    return list(generate(block, grid))


# Keep the Phase-0 schema, checksums and filenames independent of this design.
def filename(experiment: str, block: int, smoke: bool) -> str:
    return f"phase05_{experiment}_{'smoke' if smoke else 'full'}_{block:06d}.json"


@lru_cache(maxsize=12)
def _row_schema(experiment: str, main_empty: bool = False, pair_empty: bool = False) -> dict:
    methods = (METHODS_A, METHODS_B, METHODS_C, METHODS_D)[EXPERIMENTS.index(experiment)]
    losses = dict.fromkeys(methods, "loss")
    schema = dict(cell="cell", target_hash="digest", mse=losses, mse_clipped=losses)
    if experiment == EXPERIMENTS[3]:
        return schema
    schema["archive_hash"] = "digest"
    if experiment == EXPERIMENTS[0]:
        return dict(**schema, recovered_known="bit", recovered_inv="bit", screen_recall="bit",
                    scale_invariant_info=dict.fromkeys(scale_invariant_info(2, 2, .25), "number"),
                    rmse=losses)

    means = MEAN_MODELS if experiment == EXPERIMENTS[2] else ("fitted_full_d", "oracle")
    protected = {}
    for m, lattice in _PROTECTED.items():
        masks, _ = merge_effective_masks(*lattice, main_empty=main_empty, pair_empty=pair_empty)
        protected[m] = dict(kl="loss", expert_kl=["loss"] * len(masks), bounds=["loss"] * len(masks),
                            gap="number", eta="loss", max_mgf="loss", max_curvature="number",
                            L="loss", penalty_min="loss", excess_over_cold="number",
                            max_possible_kl="loss", nonvacuous="bool")
    schema.update(q={m: [["number"] * width] * 2 for m, width in _Q.items()},
                  empty_blocks=dict(main_empty="bool", pair_empty="bool"),
                  protected=protected, screen_recall=dict(main="fraction", pair="fraction"),
                  regret={m: dict.fromkeys(means, "loss") for m in methods},
                  level_bias=dict.fromkeys(methods, "number"), spatial_mse=losses)
    if experiment == EXPERIMENTS[1]:
        schema.update(pair_subspace_mse=losses, rank1_lower_bound="loss")
    return schema


@lru_cache(maxsize=8)
def _schema(experiment: str, smoke: bool) -> tuple[set[str], dict]:
    return {encode(c) for c in cells(experiment, smoke)}, _row_schema(experiment)


def phase05_config_fingerprint(experiment: str, smoke: bool = False,
                               provenance: dict | None = None) -> str:
    grid, schema = _schema(experiment, smoke)
    producer = code_provenance() if provenance is None else provenance
    return shards._digest(dict(version=PHASE05_VERSION, experiment=experiment, smoke=smoke,
                               n_eval=N_EVAL, menu=MENU, sources=M, cells=sorted(grid), schema=schema,
                               producer_fingerprint=producer_fingerprint(producer)))


def pack(experiment: str, block: int, smoke: bool, rows: list[dict],
         provenance: dict | None = None) -> dict:
    producer = code_provenance() if provenance is None else provenance.copy()
    fingerprint = phase05_config_fingerprint(experiment, smoke, producer)
    data = dict(version=PHASE05_VERSION, experiment=experiment, block=block, smoke=smoke,
                n_eval=N_EVAL, provenance=producer, config_fingerprint=fingerprint, rows=rows)
    data["sha256"] = shards._digest(data)
    return data


def _validate_provenance(p: dict) -> None:
    strings = set(shards.PRODUCER_FIELDS) - {"git_dirty"}
    if (not isinstance(p, dict) or p.keys() != strings | {"git_dirty"}
            or any(not isinstance(p[k], str) or not p[k] for k in strings)
            or (p["git_dirty"] is not None and type(p["git_dirty"]) is not bool)
            or not re.fullmatch(r"unknown|[0-9a-f]{4,64}", p["git_commit"])
            or p["solver_version"] != "newton2d_v1_skew_v1"):
        raise ValueError("invalid Phase-0.5 provenance")
    if p["source_digest"] != shards.source_digest():
        raise ValueError("mixed or stale provenance.source_digest")
    manifest = shards.producer_manifest(p["source_digest"])
    if manifest and any(p[key] != manifest[key] for key in ("git_dirty", "git_commit")):
        raise ValueError("producer does not match PRODUCER_MANIFEST.json")


def _validate_scores(row: dict) -> None:
    c = row["cell"]
    for m, loss in row["mse"].items():
        if row["mse_clipped"][m] > loss + 1e-12:
            raise ValueError(f"clipping increased MSE for {m}")
        if c.get("negative_control"):
            continue
        expected = (row["rmse"][m]**2 if "rmse" in row else
                    row["level_bias"][m]**2 + row["spatial_mse"][m])
        if not isclose(loss, expected, rel_tol=1e-11, abs_tol=1e-12):
            raise ValueError(f"inconsistent MSE components for {m}")
    if c.get("negative_control"):
        return
    if "scale_regime" in c:
        expected = scale_invariant_info(c["n_s"], c["r_s"], c["b"])
        if (row["scale_invariant_info"] != expected
                or not isclose(row["mse"]["FixedZeroBaseline"], c["b"]**2)):
            raise ValueError("incorrect allocation reference")
        return
    if "b" in c and row["rank1_lower_bound"] != rank1_multipair_lower_bound(3, c["b"]):
        raise ValueError("incorrect multi-pair reference")
    for q in row["q"].values():
        if any(min(v) < 0 or abs(sum(v) - 1) > 1e-12 for v in q):
            raise ValueError("invalid state marginals")
        for v, key in zip(q, ("main_empty", "pair_empty")):
            if row["empty_blocks"][key] and any(v[1:]):
                raise ValueError("transfer mass on an empty block")
    for name, d in row["protected"].items():
        L = 3.3 if "b" in c else (2.4 if "regime" in c else 1.9)
        a = (c["r"] - 1) / 2
        maximum = c["N"] * a * (np.expm1(L) - L)
        eta = .5 * np.exp(-L) / max(1., a)
        _, prior = merge_effective_masks(*_PROTECTED[name], **row["empty_blocks"])
        penalties = -np.log(prior) / eta
        if (d["L"] != L or not isclose(d["eta"], eta)
                or not isclose(d["max_possible_kl"], maximum)
                or d["nonvacuous"] != (min(d["bounds"]) < d["max_possible_kl"])
                or not isclose(d["penalty_min"], min(penalties))
                or not np.allclose(d["bounds"], np.asarray(d["expert_kl"]) + penalties,
                                   rtol=1e-12, atol=1e-12)
                or not isclose(d["gap"], d["kl"] - min(d["bounds"]), abs_tol=1e-12)
                or not isclose(d["excess_over_cold"], d["kl"] - d["expert_kl"][0], abs_tol=1e-12)):
            raise ValueError("inconsistent protected diagnostics")


def _sharing_keys(c: dict) -> dict[str, tuple]:
    """Keys for the exact archive and paid target that each design reuses."""
    if c.get("negative_control"):
        return dict(target_hash=(c["frequency"],))
    if "scale_regime" in c:
        return dict(archive_hash=(c["B"], c["b"], c["scale_regime"], c["r_s"]),
                    target_hash=(c["b"],))
    if "b" in c:
        return dict(archive_hash=(c["b"], c["B"], c["r_s"]), target_hash=(c["b"], c["N"], c["r"]))
    if "regime" in c:
        return dict(archive_hash=(c["regime"],), target_hash=(c["regime"], c["N"], c["r"]))
    return dict(archive_hash=(c["kind"], c["rho"]), target_hash=("contamination",))


def validate(shard: dict) -> None:
    if not isinstance(shard, dict) or shard.keys() != {
        "version", "experiment", "block", "smoke", "n_eval", "provenance",
        "config_fingerprint", "rows", "sha256"
    }:
        raise ValueError("invalid Phase-0.5 shard keys")
    if shard["sha256"] != shards._digest({k: v for k, v in shard.items() if k != "sha256"}):
        raise ValueError("invalid Phase-0.5 checksum")
    exp, block, smoke = shard["experiment"], shard["block"], shard["smoke"]
    if (type(block) is not int or block < 0 or type(smoke) is not bool or exp not in EXPERIMENTS
            or type(shard["version"]) is not int or shard["version"] != PHASE05_VERSION
            or type(shard["n_eval"]) is not int or shard["n_eval"] != N_EVAL):
        raise ValueError("incompatible Phase-0.5 metadata")
    _validate_provenance(shard["provenance"])
    if shard["config_fingerprint"] != phase05_config_fingerprint(exp, smoke, shard["provenance"]):
        raise ValueError("stale Phase-0.5 config_fingerprint")
    grid, schema = _schema(exp, smoke)
    rows = shard["rows"]
    if not isinstance(rows, list) or len(rows) != len(grid):
        raise ValueError("incomplete Phase-0.5 block")
    remaining = grid.copy()
    shared = {"archive_hash": {}, "target_hash": {}}
    for row in rows:
        key = encode(row.get("cell")) if isinstance(row, dict) else None
        if key not in remaining:
            raise ValueError(f"unexpected or duplicate cell {key}")
        remaining.remove(key)
        if "empty_blocks" in schema:
            flags = row.get("empty_blocks")
            shards._check(flags, schema["empty_blocks"], key)
            schema = _row_schema(exp, **flags)
        shards._check(row, schema, key)
        _validate_scores(row)
        for name, group in _sharing_keys(row["cell"]).items():
            if shared[name].setdefault(group, row[name]) != row[name]:
                raise ValueError(f"mismatched shared {name} for {key}")
    for name, groups in shared.items():
        if len(set(groups.values())) != len(groups):
            raise ValueError(f"unexpected reuse of {name}")


def load(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=shards._unique_keys)
        validate(data)
        if filename(data["experiment"], data["block"], data["smoke"]) != path.name:
            raise ValueError("filename does not match shard metadata")
    except (ValueError, OverflowError, RecursionError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
    return data


def validated_shards(inputs: Iterable[dict | Path]) -> Iterator[dict]:
    """Check both logical block IDs and reuse of identical data under different IDs."""
    seen, draws, producers, modes = set(), set(), set(), set()
    for item in inputs:
        if isinstance(item, Path):
            data = load(item)
        else:
            validate(item)
            data = item
        key = data["experiment"], data["block"]
        producers.add(encode(data["provenance"]))
        modes.add(data["smoke"])
        if key in seen:
            raise ValueError(f"duplicate experiment and block {key}")
        if len(producers) > 1 or len(modes) > 1:
            raise ValueError("mixed producer provenance or smoke/full shards")
        current = {(key[0], field, row[field]) for field in ("archive_hash", "target_hash")
                   for row in data["rows"] if field in row}
        if draws.intersection(current):
            raise ValueError(f"overlapping data across independent blocks at {key}")
        draws.update(current)
        seen.add(key)
        yield data


def load_shards(directory: Path) -> Iterator[dict]:
    if any(directory.rglob(".phase05_*.json.lock")):
        raise RuntimeError("active shard claim, wait for publication to finish")
    yield from validated_shards(p for p in sorted(directory.rglob("phase05_*.json"))
                                if p.name != "phase05_summary.json")
