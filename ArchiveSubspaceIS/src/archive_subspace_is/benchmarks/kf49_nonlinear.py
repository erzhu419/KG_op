"""Kenneth French daily industry returns and a cross-margin liquidation desk."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from datetime import date, datetime
from functools import lru_cache
from io import BytesIO
from itertools import combinations, product
from math import comb
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr

from . import TaskSuite, validate_draws, validate_rank


KF49_FILENAME = "49_Industry_Portfolios_daily_CSV.zip"
KF49_SHA256 = "40f34cf571d1f6ae4aed9474ef4445adfdd06a34f6bd826b5830853d50d68353"
_DEFAULT_DIR = "/home/erzhu419/.cache/metaprior_hedging_data"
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


def _value_weighted(raw: bytes, start: date, end: date) -> np.ndarray:
    first, last = (d.strftime("%Y%m%d").encode() for d in (start, end))
    rows = []
    with ZipFile(BytesIO(raw)) as zf, zf.open("49_Industry_Portfolios_Daily.csv") as stream:
        # The value-weighted block comes first. Stop after the requested date
        # instead of loading the full time series and masking it afterwards.
        header = next(line for line in stream if line.startswith(b","))
        if tuple(header.decode("ascii").strip().split(",")[1:]) != _INDUSTRIES:
            raise ValueError("Unexpected KF49 column ordering")
        for line in stream:
            day = line[:8]
            if not day.isdigit() or day > last:
                break
            if day >= first:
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


def load_kf49(
    data_dir: str | os.PathLike | None = None,
    *,
    start_date: str | date = "1999-01-01",
    end_date: str | date = "2010-12-31",
    allow_sealed_confirmation: bool = False,
    use_fixture: bool = False,
) -> KF49Data:
    """Load the checked ZIP, or an explicitly requested synthetic unit-test fixture."""
    start, end = (datetime.fromisoformat(str(d)).date() for d in (start_date, end_date))
    if not allow_sealed_confirmation and max(start, end) >= date(2011, 1, 1):
        raise PermissionError("KF49 dates from 2011-01-01 are sealed")
    if start > end:
        raise ValueError("start_date must precede or equal end_date")

    if use_fixture:
        rng = np.random.default_rng(49)
        daily = 0.01 * (rng.normal(size=(3000, 49)) + rng.normal(size=(3000, 1)))
        digest = None
    else:
        folder = data_dir if data_dir is not None else os.getenv("KF49_DATA_DIR", _DEFAULT_DIR)
        raw = (Path(folder) / KF49_FILENAME).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != KF49_SHA256:
            raise ValueError("KF49 ZIP failed SHA-256 verification")
        daily = _value_weighted(raw, start, end)

    covariance = np.cov(daily, rowvar=False)
    L_std = np.linalg.cholesky(covariance)
    # A negative portfolio return is a positive stress. Normalize after
    # mapping the physical spread through the original Cholesky factor.
    V = -np.stack([_spread(*legs) for legs in _BOOKS]) @ L_std
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    rotated = -np.stack([_spread(*legs) for legs in _ROTATED_BOOKS]) @ L_std
    # Only the control uses orthogonalization. Its four rows are independent
    # standard normals in the Gaussian complement of all archive exposures.
    V_adv = np.linalg.qr(np.vstack((V, rotated)).T)[0][:, 4:].T
    # Right singular vectors map industry PCA scores into standard-normal space.
    pca = np.linalg.svd(L_std, full_matrices=False)[2].T
    return KF49Data(daily, _INDUSTRIES, digest, covariance, L_std, V, V_adv, pca)


def _independent_probability(vol: float) -> float:
    """Integrate the liquidation probability of four independent N(0, vol²) books.

    Subtract the probability inside the equity buffer from the binomial
    probability of two or more calls. Partition by counts above the margin
    and between strike and margin. Integrate the latter first, then all but
    the last call by Gauss-Legendre quadrature, and the final call by its CDF.
    """
    p = ndtr(-_MARGIN / vol)
    risk = 6 * p**2 - 8 * p**3 + 3 * p**4
    nodes, weights = np.polynomial.legendre.leggauss(16)
    gap = _MARGIN - _STRIKE
    for calls in range(2, 5):
        for mild in range(5 - calls):
            ways = comb(4, calls) * comb(4 - calls, mild)
            mass = np.array([ways * ndtr(_STRIKE / vol) ** (4 - calls - mild)])
            budget = np.array([_BUFFER])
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
            risk -= mass @ (ndtr((_STRIKE + np.sqrt(budget)) / vol) - ndtr(_MARGIN / vol))
    return float(risk)


@lru_cache(maxsize=3)
def _null_volatility(p: float) -> float:
    return brentq(lambda v: _independent_probability(v) - p, 0.8, 1.3, xtol=1e-14)


@dataclass(frozen=True)
class KF49Task:
    task_id: str
    data: KF49Data
    signs: np.ndarray
    scale: float
    bg_w: np.ndarray
    near_tie: bool = False
    p_null: float | None = None

    domain = "kf49"
    d = 49
    gamma = 0.0

    @property
    def is_exact_null(self) -> bool:
        return self.p_null is not None

    @property
    def shift_kind(self) -> str:
        return "exact_null" if self.is_exact_null else "aligned"

    @property
    def V_true(self) -> np.ndarray:
        return self.data.V_true

    @property
    def V_adv(self) -> np.ndarray:
        return self.data.V_adv

    def omc_halfspaces(self) -> tuple[np.ndarray, np.ndarray]:
        directions = self.V_adv if self.is_exact_null else self.V_true
        vol = _null_volatility(self.p_null) if self.is_exact_null else 1.0
        return self.signs[:, None] * directions, np.full(4, _MARGIN / vol)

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
) -> TaskSuite:
    """Stratify independent book polarities over their 16 possible configurations."""
    if n_archive < 0 or n_targets < 0:
        raise ValueError("Task counts must be nonnegative")
    data = load_kf49(data_dir, use_fixture=use_fixture)
    archive_seed, target_seed = np.random.SeedSequence(seed).spawn(2)

    def regimes(label: str, count: int, stream: np.random.SeedSequence) -> list[KF49Task]:
        rng = np.random.default_rng(stream)
        tasks = []
        for i in range(count):
            if i % 16 == 0:
                patterns = rng.permutation(_POLARITIES)
            bg_w = rng.standard_normal(49)
            bg_w /= np.linalg.norm(bg_w @ data.L_std)
            tasks.append(
                KF49Task(
                    f"kf49_{label}_{i:02d}",
                    data,
                    patterns[i % 16],
                    rng.uniform(0.5, 3.0),
                    bg_w,
                    near_tie,
                )
            )
        return tasks

    nulls = [
        KF49Task(f"kf49_null_{p:.3f}", data, np.ones(4), 1.0, np.zeros(49), p_null=p)
        for p in (0.005, 0.010, 0.018)
    ]
    return TaskSuite(
        regimes("archive", n_archive, archive_seed),
        regimes("target", n_targets, target_seed),
        [],
        nulls,
    )
