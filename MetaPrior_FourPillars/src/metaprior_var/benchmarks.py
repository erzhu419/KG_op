"""Independent simulation blocks. Only the evaluator receives truth and scenario labels."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Callable, Iterator

import numpy as np
from numpy.random import Generator
from scipy.fft import idct

from . import baselines as controls
from .archive import Float, SourceArchive, Task
from .kernels import SPECTRAL_CONTROLS, spectral_kernel
from .likelihood import (
    _solve_sites, corrected_log_variance, fit_gamma_laplace, fit_gamma_laplace_1d,
    fit_joint_normal_gamma_1d,
    quadrature_gamma_evidence_1d, sample_variance,
)
from .theory import decode_pair, theorem1, theorem2, walsh_statistics
from .transfer import BlockwiseGammaTransfer, Mask, fit_source_archive

EXPERIMENTS = ("sign_reversal", "partial_transfer", "allocation_sqrt2b",
               "spectral_and_contamination")
BUDGETS = ((16, 2), (8, 4), (28, 2), (14, 4))
REVERSAL_BUDGETS = BUDGETS + ((16, 4), (28, 4))
REVERSAL_AMPLITUDES = (0.05, 0.4)
ALLOCATIONS = {32: ((16, 2), (8, 4), (4, 8), (2, 16), (1, 32)),
               64: ((32, 2), (16, 4), (8, 8), (4, 16), (2, 32)),
               128: ((64, 2), (32, 4), (16, 8), (8, 16), (4, 32))}
REGIMES = ("main_signed_pair_flipped", "main_flipped_pair_signed",
           "main_signed_pair_support_random_sign", "support_shift_matched_var")
CONTAMINATION = ("indep_sign_flip", "coherent_adversarial", "wrong_support", "random_outliers")
RATES = (0., 0.25, 0.5, 1.)
M, N_EVAL, MENU = 24, 256, 200
Surface = Callable[[Float], Float]
COMPARATORS = (
    controls.PooledConstBaseline, controls.ArchiveOnlyBaseline, controls.TargetOnlyOAK,
    controls.UnconditionalPool, controls.GlobalWarmCold, controls.Signed1SlopeGamma,
    controls.Signed2SlopeGamma, controls.Signed1SlopeGammaReg, controls.Signed2SlopeGammaReg,
    controls.SKIMFA_Gamma, controls.LogVarGaussian_OAK, controls.DSP_Het_Gamma,
    controls.Isotropic_Gamma,
)
SPECTRAL_KERNELS = (*SPECTRAL_CONTROLS, "raw_oak_depnorm")
MEAN_MODELS = ("fitted_full_d", "fitted_known_support", "oracle")


def allocation_cells() -> Iterator[dict]:
    """Append sensitivities after the original 40 cells to preserve their RNG streams."""
    for budgets, amplitudes, laws in (
        ((32, 64), (0.25, 0.45), ("signed", "random_sign")),
        ((32, 64), (0.26,), ("signed", "random_sign")),
        ((128,), (0.25,), ("signed", "random_sign")),
        ((32, 64, 128), (0.10,), ("random_sign",)),
    ):
        for B in budgets:
            for n, r in ALLOCATIONS[B]:
                for law in laws:
                    for b in amplitudes:
                        yield dict(B=B, n_s=n, r_s=r, polarity=law, b=b, N=16, r=2)


def _streams(experiment: str, block: int, cell: int) -> tuple[Generator, ...]:
    """Use disjoint source, target-design, response, panel and menu streams."""
    seq = np.random.SeedSequence([97183, EXPERIMENTS.index(experiment), block, cell])
    return tuple(np.random.default_rng(child) for child in seq.spawn(5))


def cube(rng: Generator, n: int, d: int) -> Float:
    return rng.choice([-1., 1.], size=(n, d))


def _raw(rng: Generator, g: Float, r: int, f: Float | float = 0.) -> Float:
    return np.asarray(f)[..., None] + np.exp(g[:, None] / 2) * rng.normal(size=(len(g), r))


def _source(rng: Generator, d: int, surface: Surface, n: int = 16, r: int = 4) -> Task:
    X = cube(rng, n, d)
    return X, sample_variance(_raw(rng, surface(X), r)), r


def archive_bytes(tasks: list[Task]) -> bytes:
    """Canonical input bytes, independent of filenames, panel and target polarity."""
    data = bytearray()
    for X, y, r in tasks:
        data.extend(np.asarray(X.shape, "<i8").tobytes())
        for v in (X, y, np.broadcast_to(r, y.shape)):
            data.extend(np.ascontiguousarray(v, dtype="<f8").tobytes())
    return bytes(data)


def _digest(tasks: list[Task]) -> str:
    return hashlib.sha256(archive_bytes(tasks)).hexdigest()


def _phi(X: Float) -> Float:
    return X[:, 0] * X[:, 1]


@dataclass(frozen=True)
class Target:
    """The only target payload passed to estimators."""
    X: Float
    Y: Float
    test: Float

    @property
    def contrasts(self) -> tuple[Float, Float, int, Float]:
        return self.X, sample_variance(self.Y), self.Y.shape[1], self.test


def reversal_archive(block: int, b: float) -> list[Task]:
    source, *_ = _streams(EXPERIMENTS[0], block, REVERSAL_AMPLITUDES.index(b))
    return [_source(source, 150, lambda x: b * _phi(x)) for _ in range(M)]


def sign_reversal_pair(block: int, b: float, N: int, r: int) -> tuple[Target, Target]:
    """Shared balanced design, independent draws in randomized order.

    The first returned object in the target tuple is positive for scoring only.
    """
    _, design, noise, panel, _ = _streams(EXPERIMENTS[0], block, REVERSAL_AMPLITUDES.index(b))
    if (N, r) not in REVERSAL_BUDGETS:
        raise ValueError("unknown reversal budget")
    # The budget ID is public and the target sign is never a seed component.
    index = REVERSAL_BUDGETS.index((N, r))
    design, noise, panel = (np.random.default_rng([int(rng.integers(2**62)), index])
                            for rng in (design, noise, panel))
    X, test = cube(design, N, 150), cube(panel, N_EVAL, 150)
    X[:, 1] = X[:, 0] * design.permutation(np.repeat([-1., 1.], N // 2))
    targets = {}
    for polarity in noise.permutation([1, -1]):
        targets[polarity] = Target(X, _raw(noise, polarity * b * _phi(X), r), test)
    return targets[1], targets[-1]


def _linear_alpha(y: Float, r: int, K: Float) -> Float:
    """Exact finite Gaussian coefficient kernel, possibly rank deficient at sites."""
    return _solve_sites(y, np.full(len(y), (r - 1) / 2), np.zeros(len(y)), K).alpha


def _predict(src: SourceArchive, target: Target, L: float,
             oracle: Mask) -> tuple[dict[str, Float], dict, dict]:
    """The oracle's mask is isolated from all deployable methods."""
    args = target.contrasts
    transfer = BlockwiseGammaTransfer(src)
    eb = transfer.predict_eb(*args)
    pred = {"GammaEB": eb.mean}
    seq = {"Protected": transfer.predict_protected_sequential(*args, L=L),
           "GlobalProtected": controls.GlobalWarmCold(src).predict_protected_sequential(*args, L)}
    pred.update({name: result.mean for name, result in seq.items()})
    for cls in COMPARATORS:
        pred[cls.__name__] = cls(src).predict(*args)
    pred["BlockOracle"] = controls.BlockOracle(src, oracle).predict(*args)
    # Matched source-selected Walsh basis with a fixed, equal ridge penalty.
    X, y, r, test = args
    A, B = (np.column_stack((src.main.features(x), src.pair.features(x))) for x in (X, test))
    scale = 1 / max(1, A.shape[1])
    alpha = _linear_alpha(y, r, 4 + scale * (A @ A.T))
    pred["BasisGammaRidge"] = (4 + scale * (B @ A.T)) @ alpha
    return pred, seq, {"q": eb.q.tolist(), "oracle_mask": list(oracle)}


def _losses(pred: dict[str, Float], truth: Float) -> dict[str, float]:
    return {m: float(np.mean((g[:len(truth)] - truth)**2)) for m, g in pred.items()}


def _record_losses(row: dict, pred: dict[str, Float], truth: Float, L: float) -> None:
    """Score each forecast as delivered and with the same public range on fresh sites."""
    clipped = {m: np.clip(g[:len(truth)], -L / 2, L / 2) for m, g in pred.items()}
    row.setdefault("mse", {}).update(_losses(pred, truth))
    row.setdefault("mse_clipped", {}).update(_losses(clipped, truth))


def _evaluate(src: SourceArchive, target: Target, surface: Surface, L: float,
              oracle: Mask) -> tuple[dict, dict[str, Float]]:
    pred, seq, info = _predict(src, target, L, oracle)
    truth = surface(target.X)
    info["protected"] = {
        m: v.diagnostics(truth, target.Y.shape[1], legacy_zero_floor=True) for m, v in seq.items()
    }
    _record_losses(info, pred, surface(target.test[:N_EVAL]), L)
    return info, pred


def _reversal(block: int, smoke: bool) -> Iterator[dict]:
    for b in (REVERSAL_AMPLITUDES[-1:] if smoke else REVERSAL_AMPLITUDES):
        tasks = reversal_archive(block, b)
        src = fit_source_archive(tasks)
        digest = _digest(tasks)
        for N, r in (REVERSAL_BUDGETS[:1] if smoke else REVERSAL_BUDGETS):
            worlds = sign_reversal_pair(block, b, N, r)
            for sign, target in zip((1, -1), worlds):
                def surface(X):
                    return sign * b * _phi(X)

                # Same oracle mask and width in both worlds. No oracle sign input.
                row, _ = _evaluate(src, target, surface, 2 * b, ("cold", "structure"))
                X, y, _, test = target.contrasts
                phi = _phi(X)
                ref = quadrature_gamma_evidence_1d(y, r, phi)
                lap = fit_gamma_laplace_1d(y, r, phi)
                raw = fit_joint_normal_gamma_1d(target.Y, phi)
                truth = surface(test)
                extra = {"FactorLaplace": lap.mode, "FactorQuadrature": ref.mean,
                         "JointRaw": raw.mode}
                checks = {}
                for full, label in ((False, "contrast"), (True, "raw")):
                    q = r if full else r - 1
                    T = (target.Y**2).sum(axis=1) if full else q * y
                    llr = phi @ (np.sinh(b) * T - q * b)
                    extra["BayesRaw" if full else "BayesContrast"] = b * np.tanh(llr / 2)
                    checks[label] = dict(**theorem2(N, r, b, raw=full),
                                         mistake=int(sign * llr < 0))
                forecasts = {m: value * _phi(test) for m, value in extra.items()}
                forecasts["FixedZeroBaseline"] = controls.FixedZeroBaseline().predict(X, y, r, test)
                _record_losses(row, forecasts, truth, 2 * b)
                discrepancy = {"log_Z": abs(lap.log_Z - ref.log_Z), "mean": abs(lap.mode - ref.mean)}
                yield dict(cell=dict(b=b, N=N, r=r, world="plus" if sign > 0 else "minus"),
                           archive_hash=digest, theorem2=checks, quadrature=discrepancy, **row)


def _effects(X: Float, main: float, pairs: Float, shift: int = 0) -> Float:
    count = len(pairs)
    mi = np.arange(3) + shift
    pi = np.arange(3, 3 + 2 * count, 2) + shift
    return 0.15 * main * X[:, mi].sum(axis=1) + 0.25 * ((X[:, pi] * X[:, pi + 1]) @ pairs)


def _screen_diagnostics(src: SourceArchive, count: int, pair_shift: int = 0) -> dict:
    """Score the frozen source screen against the clean target's active coordinates."""
    mains = [(j,) for j in range(3)]
    pairs = [(j + pair_shift, j + pair_shift + 1) for j in range(3, 3 + 2 * count, 2)]
    recall, ranks = {}, {}
    for name, block, terms in (("main", src.main, mains), ("pair", src.pair, pairs)):
        selected = set(map(tuple, block.indices))
        recall[name] = len(selected.intersection(terms)) / len(terms)
        ranks[name] = [int(block.ranks[u]) for u in terms]
    return dict(screen_recall=recall, screen_ranks=ranks)


def _partial_tasks(source: Generator, count: int, random_signs: bool) -> list[Task]:
    tasks = []
    for _ in range(M):
        signs = source.choice([-1., 1.], count) if random_signs else np.ones(count)
        tasks.append(_source(source, 100, lambda X: _effects(X, 1, signs)))
    return tasks


def _partial_cases(block: int) -> Iterator[tuple[SourceArchive, Target, Surface, Mask, dict]]:
    """Yield the Phase-0 inputs independently of which predictors are replayed."""
    for j, regime in enumerate(REGIMES):
        source, design, noise, panel, _ = _streams(EXPERIMENTS[1], block, j)
        count = 3 if j >= 2 else 2
        tasks = _partial_tasks(source, count, j == 2)
        src = fit_source_archive(tasks)
        screen = _screen_diagnostics(src, count, pair_shift=10 if j == 3 else 0)
        main = -1 if j == 1 else 1
        pairs = design.choice([-1., 1.], count) if j == 2 else np.full(count, -1. if j == 0 else 1.)
        mask = (("signed", "structure"), ("structure", "signed"),
                ("signed", "structure"), ("signed", "cold"))[j]

        def surface(X, j=j, main=main, pairs=pairs):
            if j == 3:
                # Keep all three mains and move the three pairs, preserving energy.
                return 0.15 * X[:, :3].sum(axis=1) + _effects(X, 0, pairs, shift=10)
            return _effects(X, main, pairs)

        for N, r in BUDGETS:
            X = cube(design, N, 100)
            target = Target(X, _raw(noise, surface(X), r), cube(panel, N_EVAL, 100))
            meta = dict(cell=dict(regime=regime, N=N, r=r), archive_hash=_digest(tasks), **screen)
            yield src, target, surface, mask, meta


def _partial(block: int, smoke: bool) -> Iterator[dict]:
    for src, target, surface, mask, meta in _partial_cases(block):
        row, _ = _evaluate(src, target, surface, 2.4, mask)
        yield dict(**meta, **row)
        if smoke:
            return


def _allocation(block: int, smoke: bool) -> Iterator[dict]:
    for index, cell in enumerate(allocation_cells()):
        n, r, b = cell["n_s"], cell["r_s"], cell["b"]
        tau = int(cell["polarity"] == "signed")
        source, design, noise, panel, _ = _streams(EXPERIMENTS[2], block, index)
        truth = tuple(sorted(map(int, source.choice(60, size=2, replace=False))))

        def term(X, pair=truth):
            return X[:, pair[0]] * X[:, pair[1]]

        tasks = []
        for _ in range(M):
            sign = 1 if tau else source.choice([-1., 1.])
            tasks.append(_source(source, 60, lambda x: sign * b * term(x), n, r))
        decoded = decode_pair(tasks, b, tau)
        signed_stat, pair_stat = walsh_statistics(tasks, b)
        statistic = signed_stat if tau else pair_stat
        selected = np.column_stack(np.triu_indices(60, 1))[np.argmax(statistic)]
        src = fit_source_archive(tasks)
        X, test = cube(design, 16, 60), cube(panel, N_EVAL, 60)
        y = sample_variance(_raw(noise, b * term(X), 2))
        args = X, y, 2, test
        factor = fit_gamma_laplace_1d(y, 2, term(X, decoded))
        log_coef = term(X, decoded) @ corrected_log_variance(y, 2)[0] / len(X)
        pred = {"GammaEB": BlockwiseGammaTransfer(src).predict_eb(*args).mean,
                "TargetOnlyOAK": controls.TargetOnlyOAK().predict(*args),
                "DecodedGamma": factor.mode * term(test, decoded),
                "DecodedLog": term(test, decoded) * log_coef}
        info = theorem1(n, r, b, tau)
        info.update(recovered=int(truth == decoded), statistic_recovered=int(tuple(selected) == truth),
                    screened=int(any(tuple(u) == truth for u in src.pair.indices)))
        row = dict(cell=cell, theorem1=info, archive_hash=_digest(tasks))
        _record_losses(row, pred, b * term(test), 2 * b)
        yield row
        if smoke:
            return


def _spectral(block: int) -> Iterator[dict]:
    _, design, noise, panel, _ = _streams(EXPERIMENTS[3], block, 0)
    N, d, r = 28, 64, 4
    scores = np.vstack([design.uniform(-1, 1, (N, d)), panel.uniform(-1, 1, (N_EVAL, d))])
    raw = idct(scores, type=2, axis=1, norm="ortho")
    centered = raw - raw[:N].mean(axis=0)
    _, _, vt = np.linalg.svd(centered[:N], full_matrices=False)
    gram = {name: 4 + spectral_kernel(raw, raw[:N], name) for name in SPECTRAL_KERNELS}
    for name, features in (("DCT8", scores[:, :8]), ("FPCA8", centered @ vt[:8].T)):
        gram[name] = 4 + features @ features[:N].T / np.mean(np.sum(features[:N]**2, axis=1))

    for label, j in (("low", 0), ("high", d - 1)):
        g = 0.6 * scores[:, j]
        y = sample_variance(_raw(noise, g[:N], r))
        pred = {}
        for name, K in gram.items():
            if name in SPECTRAL_KERNELS:
                alpha = fit_gamma_laplace(y, r, 0., K[:N]).alpha
            else:
                alpha = _linear_alpha(y, r, K[:N])
            pred[name] = K[N:] @ alpha
        row = dict(cell=dict(part="spectral", frequency=label, N=N, r=r))
        _record_losses(row, pred, g[N:], 1.2)
        yield row


def _var_decisions(pred: dict[str, Float], target: Target, f: Float) -> dict:
    """Share each menu mean across methods. Only the oracle sees the true mean."""
    X, menu = target.X, target.test[-MENU:]
    y = target.Y.mean(axis=1)
    # Dual form of unit ridge on all slopes with an unpenalized intercept.
    center = X.mean(axis=0)
    centered = X - center
    alpha = np.linalg.solve(centered @ centered.T + np.eye(len(X)), y - y.mean())
    full = y.mean() + (menu - center) @ (centered.T @ alpha)
    # Preserve the legacy two-coordinate fit (including its intercept penalty).
    A = np.column_stack([np.ones(len(X)), X[:, -2:]])
    known = np.column_stack([np.ones(MENU), menu[:, -2:]]) @ np.linalg.solve(
        A.T @ A + np.eye(3), A.T @ y)
    means = dict(zip(MEAN_MODELS, (full, known, f)))
    result = {}
    for name, estimate in pred.items():
        premium = 1.64485 * np.exp(estimate[-MENU:] / 2)
        result[name] = {key: int(np.argmin(mu + premium)) for key, mu in means.items()}
    return result


def _var_regret(pred: dict[str, Float], target: Target, g: Float, f: Float) -> dict:
    decisions = _var_decisions(pred, target, f)
    cost = f + 1.64485 * np.exp(g / 2)
    return {name: {key: float(cost[index] - cost.min()) for key, index in choices.items()}
            for name, choices in decisions.items()}


def _contamination_tasks(source: Generator, kind: str, rho: float) -> list[Task]:
    """Preserve the Phase-0 corruption ordering, random draws and final shuffle."""
    def clean(X):
        return _effects(X, 1, np.ones(2))

    tasks = []
    for s in range(M):
        if s >= int(M * rho):
            surface = clean
        elif kind == "coherent_adversarial":
            surface = lambda X: -clean(X)
        elif kind == "wrong_support":
            surface = lambda X: _effects(X, 1, np.ones(2), shift=10)
        elif kind == "indep_sign_flip":
            polarities = source.choice([-1., 1.], 5)
            surface = lambda X: (0.15 * X[:, :3] @ polarities[:3]
                                 + 0.25 * (X[:, 3:7:2] * X[:, 4:7:2]) @ polarities[3:])
        else:
            surface = lambda X: source.normal(0, 1.0, size=len(X))
        tasks.append(_source(source, 100, surface))
    source.shuffle(tasks)
    return tasks


def _contamination_cases(block: int) -> Iterator[tuple[SourceArchive, Target, Surface, Mask, dict, Float]]:
    N, r, d = 16, 2, 100

    def clean(X):
        return _effects(X, 1, np.ones(2))

    def f(X):
        return 0.20 * X[:, -1] + 0.10 * X[:, -2]

    # Fix the paid target, independent panel and menu across all archive corruptions.
    _, design, noise, panel, menu = _streams(EXPERIMENTS[3], block, 1)
    X = cube(design, N, d)
    candidates = cube(menu, MENU, d)
    test = np.vstack((cube(panel, N_EVAL, d), candidates))
    target = Target(X, _raw(noise, clean(X), r, f(X)), test)
    for index, (kind, rho) in enumerate((k, p) for k in CONTAMINATION for p in RATES):
        source, *_ = _streams(EXPERIMENTS[3], block, index + 1)
        tasks = _contamination_tasks(source, kind, rho)
        src = fit_source_archive(tasks)
        state = ("signed" if not rho else
                 "structure" if kind in ("indep_sign_flip", "coherent_adversarial") else "cold")
        meta = dict(cell=dict(part="contamination", kind=kind, rho=rho, N=N, r=r),
                    archive_hash=_digest(tasks), **_screen_diagnostics(src, 2))
        yield src, target, clean, (state, state), meta, f(candidates)


def _contamination(block: int) -> Iterator[dict]:
    for src, target, clean, mask, meta, mean in _contamination_cases(block):
        row, pred = _evaluate(src, target, clean, 1.9, mask)
        row["regret"] = _var_regret(pred, target, clean(target.test[-MENU:]), mean)
        yield dict(**meta, **row)


def run_block(experiment: str, block: int, smoke: bool = False) -> list[dict]:
    if block < 0 or experiment not in EXPERIMENTS:
        raise ValueError("invalid experiment or block")
    if experiment == EXPERIMENTS[3]:
        return [next(_spectral(block))] if smoke else [*_spectral(block), *_contamination(block)]
    return list((_reversal, _partial, _allocation)[EXPERIMENTS.index(experiment)](block, smoke))
