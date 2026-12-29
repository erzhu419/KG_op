"""Kenneth French daily industry returns and a cross-margin liquidation desk."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, replace
from datetime import date, datetime
from functools import lru_cache
from itertools import combinations, product
from math import comb
from pathlib import Path
from typing import BinaryIO
from zipfile import ZipFile

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr

from . import TaskSuite, validate_draws, validate_rank


KF49_FILENAME = "49_Industry_Portfolios_daily_CSV.zip"
KF49_SHA256 = "40f34cf571d1f6ae4aed9474ef4445adfdd06a34f6bd826b5830853d50d68353"
_DEFAULT_DIR = "/home/erzhu419/.cache/metaprior_hedging_data"
_DEV_START, _DEV_END = date(1999, 1, 1), date(2010, 12, 31)
_INDUSTRIES = tuple(
    "Agric Food Soda Beer Smoke Toys Fun Books Hshld Clths Hlth MedEq Drugs Chems "
    "Rubbr Txtls BldMt Cnstr Steel FabPr Mach ElcEq Autos Aero Ships Guns Gold Mines "
    "Coal Oil Util Telcm PerSv BusSv Hardw Softw Chips LabEq Paper Boxes Trans Whlsl "
    "Rtail Meals Banks Insur RlEst Fin Other".split()
)

# Equal gross exposure on each leg of technology/industrial, financial/defensive,
# commodity/processor and consumer/distribution spreads.
_BOOKS = (
    ("Hardw Softw Chips LabEq BusSv Telcm", "Mach Autos ElcEq Aero Ships Trans"),
    ("Banks Insur RlEst Fin", "Util Food Drugs Hshld MedEq Hlth Beer"),
    ("Mines Coal Oil Steel Chems Gold", "Paper Boxes BldMt Rubbr Whlsl Txtls Other"),
    ("Rtail Meals Fun Clths Trans Telcm", "PerSv Books Toys Txtls Whlsl BusSv Other"),
)
_ROTATED_BOOKS = (
    ("Aero Ships Guns", "Cnstr BldMt Steel"),
    ("Drugs Hlth MedEq", "Beer Food Smoke"),
    ("Agric Soda", "Gold Oil"),
    ("Autos Rubbr", "Toys Fun"),
)
_STRIKE, _MARGIN, _BUFFER = 1.20, 1.70, 1.05
_PAIRS = np.array([np.isin(np.arange(4), p) for p in combinations(range(4), 2)], float)
_POLARITIES = np.array(list(product((-1.0, 1.0), repeat=4)))


@dataclass(frozen=True)
class KF49Data:
    """Daily simple returns in decimal units, with original industry ordering."""

    returns: np.ndarray
    industries: tuple[str, ...]
    sha256: str | None
    covariance: np.ndarray
    L_std: np.ndarray
    V_true: np.ndarray
    V_adv: np.ndarray
    pca: np.ndarray


def _value_weighted(archive: BinaryIO, start: date, end: date) -> np.ndarray:
    first, last = (d.strftime("%Y%m%d").encode() for d in (start, end))
    rows = []
    with ZipFile(archive) as zf, zf.open("49_Industry_Portfolios_Daily.csv") as stream:
        # The value-weighted block comes first. Stop after the requested date
        # instead of loading the full time series and masking it afterwards.
        header = next(line for line in stream if line.startswith(b","))
        if tuple(header.decode("ascii").strip().split(",")[1:]) != _INDUSTRIES:
            raise ValueError("Unexpected KF49 column ordering")
        for line in stream:
            day = line[:8]
            if not day.isdigit() or day > b"20101231" or day > last:
                break
            if day >= b"19990101" and day >= first:
                row = np.fromstring(line[9:], sep=",")
                if row.size != 49:
                    raise ValueError("Invalid daily KF49 record")
                if not np.any((row == -99.99) | (row == -999.0)):
                    rows.append(row)
            if day == last:
                break
    if len(rows) <= 49:
        raise ValueError("Too few complete observations for a 49-dimensional covariance")
    return np.asarray(rows) / 100.0


def _spread(long: str, short: str) -> np.ndarray:
    def basket(names: str) -> np.ndarray:
        members = names.split()
        return np.isin(_INDUSTRIES, members) / len(members)

    return basket(long) - basket(short)


def _stream_sha256(handle) -> str:
    """Compute SHA-256 over a binary stream (Python 3.10+ compatible)."""
    hasher = hashlib.sha256()
    for chunk in iter(lambda: handle.read(1 << 20), b""):
        hasher.update(chunk)
    return hasher.hexdigest()


def load_kf49(
    data_dir: str | os.PathLike | None = None,
    *,
    start_date: str | date = "1999-01-01",
    end_date: str | date = "2010-12-31",
    allow_sealed_confirmation: bool = False,
    use_fixture: bool = False,
) -> KF49Data:
    """Load the checked ZIP, or an explicitly requested synthetic unit-test fixture."""
    def parse_date(value):
        # Python 3.10's fromisoformat accepts dashed dates only.
        text = str(value)
        if len(text) == 8 and text.isdigit():
            return datetime.strptime(text, "%Y%m%d").date()
        return datetime.fromisoformat(text).date()

    start, end = parse_date(start_date), parse_date(end_date)
    if allow_sealed_confirmation or min(start, end) < _DEV_START or max(start, end) > _DEV_END:
        raise PermissionError("KF49 development is restricted to 1999-01-01 through 2010-12-31")
    if start > end:
        raise ValueError("start_date must precede or equal end_date")

    if use_fixture:
        rng = np.random.default_rng(49)
        daily = 0.01 * (rng.normal(size=(3000, 49)) + rng.normal(size=(3000, 1)))
        digest = None
    else:
        folder = data_dir if data_dir is not None else os.getenv("KF49_DATA_DIR", _DEFAULT_DIR)
        # Authenticate the compressed container on the same handle used
        # for bounded CSV access. Never materialize a full return series.
        with (Path(folder) / KF49_FILENAME).open("rb") as archive:
            digest = _stream_sha256(archive)
            if digest != KF49_SHA256:
                raise ValueError("KF49 ZIP failed SHA-256 verification")
            archive.seek(0)
            daily = _value_weighted(archive, start, end)

    covariance = np.cov(daily, rowvar=False)
    L_std = np.linalg.cholesky(covariance)
    # A negative portfolio return is a positive stress. Normalize after
    # mapping the physical spread through the original Cholesky factor.
    V = -np.stack([_spread(*legs) for legs in _BOOKS]) @ L_std
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    rotated = -np.stack([_spread(*legs) for legs in _ROTATED_BOOKS]) @ L_std
    # These empirical stresses are disjoint from the population exposures.
    # Fitted-basis controls below have a separate, realized complement.
    V_adv = np.linalg.qr(np.vstack((V, rotated)).T)[0][:, 4:].T
    # Right singular vectors map industry PCA scores into standard-normal space.
    pca = np.linalg.svd(L_std, full_matrices=False)[2].T
    return KF49Data(daily, _INDUSTRIES, digest, covariance, L_std, V, V_adv, pca)


def _independent_tail(vol: float, cutoff: float) -> tuple[float, float]:
    """Return P(N >= 2, S > cutoff) and E[1{N >= 2} (S - cutoff)+].

    N counts margin calls. S sums squared positive excesses above strike over four independent
    normal books. Start with all paths with at least two calls, then subtract
    paths inside the cutoff by deterministic Gaussian moment integration.
    """
    def tail_moment(t):
        # E[(X - strike)^2 1{X > t}] for X ~ N(0, vol^2), t >= strike.
        pdf = np.exp(-0.5 * (t / vol) ** 2) / np.sqrt(2 * np.pi)
        return (vol**2 + _STRIKE**2) * ndtr(-t / vol) + vol * (t - 2 * _STRIKE) * pdf

    p = ndtr(-_MARGIN / vol)
    risk = 6 * p**2 - 8 * p**3 + 3 * p**4
    # A given book contributes whenever at least two of the other three call,
    # or if exactly one other calls and this book itself calls.
    call_moment = tail_moment(_MARGIN)
    moment = 4 * (tail_moment(_STRIKE) * (3 * p**2 - 2 * p**3) + call_moment * 3 * p * (1 - p)**2)
    nodes, weights = np.polynomial.legendre.leggauss(24)
    gap = _MARGIN - _STRIKE
    for calls in range(2, 5):
        for mild in range(5 - calls):
            ways = comb(4, calls) * comb(4 - calls, mild)
            mass = np.array([ways * ndtr(_STRIKE / vol) ** (4 - calls - mild)])
            budget = np.array([cutoff])
            # The minimum cutoff, 1.05, exceeds four times the squared
            # margin gap. Integrate mild excesses first, then all but one call.
            for remaining in range(mild + calls - 1, 0, -1):
                if remaining >= calls:
                    lo, hi = 0.0, gap
                else:
                    # Reserve at least gap² per outstanding margin call.
                    lo, hi = gap, np.sqrt(budget[:, None] - remaining * gap**2)
                width = (hi - lo) / 2
                x = lo + width * (1 + nodes)
                pdf = np.exp(-0.5 * ((x + _STRIKE) / vol) ** 2) / (np.sqrt(2 * np.pi) * vol)
                mass = (mass[:, None] * pdf * width * weights).ravel()
                budget = (budget[:, None] - x**2).ravel()
            # The final call must fall between the margin and this cap.
            cap = _STRIKE + np.sqrt(budget)
            clear = p - ndtr(-cap / vol)
            risk -= mass @ clear
            moment -= mass @ ((cutoff - budget) * clear + call_moment - tail_moment(cap))
    return float(risk), float(moment - cutoff * risk)


def _independent_probability(vol: float) -> float:
    return _independent_tail(vol, _BUFFER)[0]


@lru_cache(maxsize=4)
def _null_volatility(p: float) -> float:
    return brentq(lambda v: _independent_probability(v) - p, 0.8, 1.3, xtol=1e-14)


@lru_cache(maxsize=3)
def _null_cvar(p: float) -> float:
    """The unhedged unit-scale control has a zero atom and loss 1 + S - buffer on hits."""
    vol = _null_volatility(p)
    if p <= 0.01:
        return (p + _independent_tail(vol, _BUFFER)[1]) / 0.01
    cutoff = brentq(lambda s: _independent_tail(vol, s)[0] - 0.01, _BUFFER, 8.0, xtol=1e-14)
    return 1.0 + cutoff - _BUFFER + _independent_tail(vol, cutoff)[1] / 0.01


@dataclass(frozen=True)
class KF49Task:
    task_id: str
    data: KF49Data
    signs: np.ndarray
    scale: float
    bg_w: np.ndarray
    near_tie: bool = False
    p_null: float | None = None
    shift_volatility: float | None = None

    domain = "kf49"
    d = 49
    gamma = 0.0

    @property
    def is_exact_null(self) -> bool:
        return self.p_null is not None

    @property
    def shift_kind(self) -> str:
        if self.shift_volatility is not None:
            return "empirical_shift"
        return "exact_null" if self.is_exact_null else "aligned"

    def analytical_truth(self) -> dict | None:
        if not self.is_exact_null:
            return None
        return dict(p_true=self.p_null, cvar_99_true=_null_cvar(self.p_null))

    @property
    def V_true(self) -> np.ndarray:
        return self.data.V_true

    @property
    def V_adv(self) -> np.ndarray:
        return self.data.V_adv

    @property
    def call_threshold(self) -> float:
        vol = _null_volatility(self.p_null) if self.is_exact_null else self.shift_volatility or 1.0
        return float(_MARGIN / vol)

    @property
    def book_normals(self) -> np.ndarray:
        """Unsigned unit normals in standard Gaussian coordinates."""
        normals = (self.V_true if self.shift_kind == "aligned" else self.V_adv).view()
        normals.flags.writeable = False
        return normals

    @property
    def book_signs(self) -> np.ndarray:
        signs = self.signs.view()
        signs.flags.writeable = False
        return signs

    @property
    def trigger_normals(self) -> np.ndarray:
        return self.book_signs[:, None] * self.book_normals

    @property
    def trigger_thresholds(self) -> np.ndarray:
        return np.full(4, self.call_threshold)

    def omc_halfspaces(self) -> tuple[np.ndarray, np.ndarray]:
        return self.trigger_normals, self.trigger_thresholds

    def zerosim_proxy_subspace(self, k: int) -> np.ndarray:
        return self.data.pca[:, : validate_rank(k, self.d)].copy()

    def _losses(self, Z: np.ndarray, hedge: np.ndarray) -> np.ndarray:
        Z = validate_draws(Z, self.d)
        directions, thresholds = self.omc_halfspaces()
        scores = Z @ directions.T
        # Policies can only reduce stress. Compute residuals only on paths
        # with two or more unhedged calls and use the same paths for every book.
        mask = (scores > thresholds).sum(axis=1) >= 2
        result = np.zeros((len(Z), len(hedge)))
        stress = scores[mask, None, :] * (_MARGIN / thresholds)
        residual = stress * (1 - 0.28 * hedge)
        gamma = (1 - 0.45 * hedge) * np.maximum(residual - _STRIKE, 0.0) ** 2
        excess = gamma.sum(axis=2) - _BUFFER
        liquidate = ((residual > _MARGIN).sum(axis=2) >= 2) & (excess > 0.0)
        # The background book is sold only in liquidation. Its downside
        # affects severity, never the trigger. It is flat for null controls.
        background = np.maximum(-Z[mask] @ (self.bg_w @ self.data.L_std), 0.0)
        severity = self.scale * (1.0 + excess + 0.5 * background[:, None])
        result[mask] = np.where(liquidate, severity, 0.0)
        return result

    def evaluate(self, Z: np.ndarray) -> np.ndarray:
        return self._losses(Z, np.zeros((1, 4)))[:, 0]

    def evaluate_policies(self, Z: np.ndarray) -> np.ndarray | None:
        """Allocate collateral and gamma hedges to each of six desk pairs."""
        if self.is_exact_null:
            validate_draws(Z, self.d)
            return None
        # In the sensitivity regime, allocate most of the same budget equally.
        hedge = 0.49 + 0.02 * _PAIRS if self.near_tie else _PAIRS
        # Fixed carry quotes per unit notional, in the same order as _BOOKS.
        carry = self.scale * (hedge @ np.array([0.035, 0.015, 0.030, 0.010]))
        return self._losses(Z, hedge) + carry


def make_kf49_suite(
    seed: int = 2026,
    n_archive: int = 12,
    n_targets: int = 12,
    *,
    data_dir: str | os.PathLike | None = None,
    use_fixture: bool = False,
    near_tie: bool = False,
    archive_basis: np.ndarray | None = None,
) -> TaskSuite:
    """Use even parity for archives and odd parity for unseen targets."""
    if n_archive < 0 or n_targets < 0:
        raise ValueError("Task counts must be nonnegative")
    data = load_kf49(data_dir, use_fixture=use_fixture)
    archive_seed, target_seed = np.random.SeedSequence(seed).spawn(2)

    def regimes(label: str, count: int, stream: np.random.SeedSequence) -> list[KF49Task]:
        rng = np.random.default_rng(stream)
        parity = 1 if label == "archive" else -1
        patterns = _POLARITIES[_POLARITIES.prod(axis=1) == parity]
        tasks = []
        for i in range(count):
            if i % len(patterns) == 0:
                order = rng.permutation(patterns)
            bg_w = rng.standard_normal(49)
            bg_w /= np.linalg.norm(bg_w @ data.L_std)
            tasks.append(
                KF49Task(
                    f"kf49_{label}_{i:02d}",
                    data,
                    order[i % len(patterns)],
                    rng.uniform(0.5, 3.0),
                    bg_w,
                    near_tie,
                )
            )
        return tasks

    shifts = [
        KF49Task(f"kf49_shift_{p:.3f}", data, np.ones(4), 1.0, np.zeros(49),
                 shift_volatility=_null_volatility(p))
        for p in (0.005, 0.010, 0.018)
    ]
    # The population complement above need not be orthogonal to a fitted
    # basis. Four orthonormal residuals preserve the calibrated Gaussian law.
    Q = np.linalg.qr(data.V_true.T)[0] if archive_basis is None else np.asarray(archive_basis, float)
    if (
        Q.ndim != 2 or Q.shape[0] != 49 or Q.shape[1] > 45
        or not np.allclose(Q.T @ Q, np.eye(Q.shape[1]), rtol=0, atol=1e-12)
    ):
        raise ValueError("Expected an orthonormal KF49 basis with four residual dimensions")
    residual = np.linalg.qr(Q, mode="complete")[0][:, Q.shape[1] :]
    controls = replace(data, V_adv=residual[:, :4].T)
    nulls = [
        KF49Task(f"kf49_null_{p:.3f}", controls, np.ones(4), 1.0, np.zeros(49), p_null=p)
        for p in (0.005, 0.010, 0.020)
    ]
    return TaskSuite(
        regimes("archive", n_archive, archive_seed),
        regimes("target", n_targets, target_seed),
        shifts,
        nulls,
    )
