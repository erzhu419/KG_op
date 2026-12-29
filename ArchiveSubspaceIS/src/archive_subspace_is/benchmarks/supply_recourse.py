"""Capacitated three-echelon flow with weather and port disruptions.

Each coast has five regions. A region has two suppliers, two hubs and four
markets. Each supplier has a dedicated arc to its local hub and a capacity-
limited bypass to the other. Both hubs can serve all four markets. One coast
is winterized and always clears. Moving that protection to the opposite
coast changes all vulnerable corridors at once.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from typing import ClassVar, Literal

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr, roots_hermitenorm

from . import TaskSuite, validate_draws, validate_rank


def _weather_model() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return node correlation, its Cholesky factor and standardized route loads."""
    # Original node order is 20 suppliers, 20 hubs, 40 markets. Each of the
    # four routes in a region shares a port with a particular market.
    facilities = np.column_stack((np.arange(20).reshape(10, 2), np.arange(20, 40).reshape(10, 2)))
    markets = np.arange(40, 80).reshape(10, 4)
    factors = np.zeros((80, 2 + 10 + 40))
    for nodes in (facilities, markets):
        factors[nodes, np.arange(10)[:, None] // 5] = 0.36  # coastal weather
        factors[nodes, 2 + np.arange(10)[:, None]] = 0.45  # regional storm
        factors[nodes, 12 + np.arange(40).reshape(10, 4)] = 0.46  # port
    corr = factors @ factors.T
    corr += np.diag(1.0 - corr.diagonal())  # independent local shocks
    chol = np.linalg.cholesky(corr)

    # Exposure to own facility, destination and coast-wide freight congestion.
    freight = chol[markets].reshape(2, 20, 80).mean(axis=1)
    routes = (
        0.60 * chol[facilities] + 0.30 * chol[markets] + 0.10 * freight[np.arange(10) // 5, None]
    )
    routes /= np.linalg.norm(routes, axis=2, keepdims=True)
    for array in (corr, chol, routes):
        array.setflags(write=False)
    return corr, chol, routes


_CORR, _CHOL, _ROUTES = _weather_model()
_TRIGGER = 1.33


def unmet_fraction(capacity: np.ndarray, bypass: np.ndarray) -> np.ndarray:
    """Solve the recourse LP via its four nontrivial regional cuts.

    Capacities are fractions of total regional demand. The last axis lists
    supplier A, supplier B, hub A, hub B. Cutting a dedicated arc or all
    market arcs costs at least one. The remaining cuts cross both suppliers,
    both hubs, or opposite facilities plus one directed bypass. This gives
    exact fractional unmet demand even for simultaneous asymmetric outages.
    """
    a, b, c, d = np.moveaxis(capacity, -1, 0)
    flow = np.minimum(np.minimum(a + b, c + d), np.minimum(a + d, b + c) + bypass)
    return np.maximum(1.0 - flow, 0.0)


@lru_cache(maxsize=3)
def _severe_threshold(p: float) -> float:
    """Calibrate the binary port-closure control by Gaussian quadrature.

    Route scores have one correlation within each region and a smaller
    correlation between regions. Given the coast and region factors, the
    four residuals are independent. A region clears if and only if at least
    one supplier and one hub escape severe closure.
    """
    coast = _ROUTES[5, 0] @ _ROUTES[6, 0]
    region = _ROUTES[5, 0] @ _ROUTES[5, 1]
    x, weights = roots_hermitenorm(64)
    weights /= np.sqrt(2 * np.pi)
    mean = np.sqrt(coast) * x[:, None] + np.sqrt(region - coast) * x

    def probability_error(level: float) -> float:
        q = ndtr((mean - level) / np.sqrt(1.0 - region))
        # Integrate over each regional storm before combining the five
        # regions, which are independent only conditional on coast weather.
        clear = ((1.0 - q**2) ** 2) @ weights
        return 1.0 - weights @ (clear**5) - p

    return brentq(probability_error, _TRIGGER, 6.0)


def _reserves(near_tie: bool) -> np.ndarray:
    # Fraction of regional demand held on each supplier, hub and bypass.
    # Bypass capacity costs half as much as staffed processing capacity.
    reserves = np.array(
        [
            [0.080, 0.000, 0.000],
            [0.055, 0.012, 0.026],
            [0.036, 0.024, 0.040],
        ]
    )
    if near_tie:
        reserves[1] = (0.079, 0.001, 0.000)
    return np.vstack((reserves, reserves[::-1, [1, 0, 2]]))


@dataclass(frozen=True)
class SupplyTask:
    """Operating data for the five vulnerable regions on the exposed coast.

    A route starts losing capacity at 1.33 standard deviations. A further
    2.13 standard deviations at nominal sensitivity derates that route by
    half a region's demand. A region's polarity distinguishes risks from
    positive and negative anomalies, such as flood and drought.
    """

    domain: ClassVar[str] = "supply80"
    d: ClassVar[int] = 80
    gamma: ClassVar[float] = 0.0
    Corr_supply: ClassVar[np.ndarray] = _CORR
    L_supply: ClassVar[np.ndarray] = _CHOL

    task_id: str
    shift_kind: Literal["aligned", "empirical_shift", "exact_null"]
    demand: np.ndarray
    capacity: np.ndarray
    bypass: np.ndarray
    polarity: np.ndarray
    scale: np.ndarray
    near_tie: bool = False
    p_null: float | None = None

    @property
    def is_exact_null(self) -> bool:
        return self.shift_kind == "exact_null"

    @property
    def active_regions(self) -> slice:
        return slice(0, 5) if self.shift_kind == "aligned" else slice(5, 10)

    def omc_halfspaces(self) -> tuple[np.ndarray, np.ndarray]:
        routes = _ROUTES[self.active_regions] * self.polarity[:, None, None]
        return routes.reshape(20, self.d), np.full(20, _TRIGGER)

    def zerosim_proxy_subspace(self, k: int) -> np.ndarray:
        """Principal route exposures weighted by nominal flow and utilization."""
        k = validate_rank(k, self.d)
        routes, _ = self.omc_halfspaces()
        flow = 0.5 * self.demand[:, None]
        weights = flow * (0.5 / self.capacity)
        _, _, vt = np.linalg.svd(weights.reshape(-1, 1) * routes, full_matrices=True)
        return vt[:k].T

    def _remaining(self, Z: np.ndarray) -> np.ndarray:
        routes, _ = self.omc_halfspaces()
        scores = (validate_draws(Z, self.d) @ routes.T).reshape(-1, 5, 4)
        depth = np.clip((scores - _TRIGGER) * self.scale[:, None], 0.0, 1.0)
        if self.p_null is not None:
            # Under the control capacities (0.80 each and 0.10 bypass),
            # even one closure plus an ordinary derating leaves enough flow.
            severe = scores > _severe_threshold(self.p_null)
            return self.capacity - np.where(severe, 0.34, 0.20 * depth)
        # At least 2 * 0.77 - 0.50 > 1 survives any single disruption.
        return self.capacity - 0.50 * depth

    def evaluate(self, Z: np.ndarray) -> np.ndarray:
        return unmet_fraction(self._remaining(Z), self.bypass) @ self.demand

    def evaluate_policies(self, Z: np.ndarray) -> np.ndarray | None:
        if self.is_exact_null:
            validate_draws(Z, self.d)
            return None
        capacity = self._remaining(Z)
        losses = np.empty((len(capacity), 6))
        for j, (supplier, hub, link) in enumerate(_reserves(self.near_tie)):
            protected = capacity + [supplier, supplier, hub, hub]
            unmet = unmet_fraction(protected, self.bypass + link)
            # Book two units per tier at a daily rate of 0.1% per unit.
            carry = 0.002 * self.demand.sum() * (supplier + hub + 0.5 * link)
            losses[:, j] = carry + unmet @ self.demand
        return losses


def make_supply80_suite(
    seed: int = 2026,
    n_archive: int = 12,
    n_targets: int = 12,
    *,
    near_tie: bool = False,
) -> TaskSuite:
    """Generate seasonal regimes, paired coast shifts and independent controls.

    Both kinds of stress test use Gaussian coordinates disjoint from the
    archive because the shores share neither facilities nor factors.
    Only the calibrated binary port-closure controls enter the null tests.
    """
    if n_archive < 0 or n_targets < 0:
        raise ValueError("Task counts must be nonnegative")
    # A change in the number of archived days must leave the targets fixed.
    archive_rng, target_rng = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))

    def regime(rng: np.random.Generator, name: str, i: int) -> SupplyTask:
        # Peak season alternates between supply and handling bottlenecks.
        tier = [0.77, 0.90] if i % 2 == 0 else [0.90, 0.77]
        return SupplyTask(
            task_id=f"supply80-{name}-{i:02d}",
            shift_kind="aligned",
            demand=rng.uniform(90, 110, 5),
            capacity=np.tile(np.repeat(tier, 2), (5, 1)),
            bypass=rng.uniform(0.05, 0.07, 5),
            polarity=rng.choice([-1.0, 1.0], size=5),
            scale=rng.uniform(0.97, 1.03, 5) / 2.13,
            near_tie=near_tie,
        )

    archive = [regime(archive_rng, "archive", i) for i in range(n_archive)]
    targets = [regime(target_rng, "target", i) for i in range(n_targets)]
    shifts = [
        replace(task, task_id=f"supply80-shift-{i:02d}", shift_kind="empirical_shift")
        for i, task in enumerate(targets)
    ]
    nulls = [
        SupplyTask(
            task_id=f"supply80-null-{p:.3f}",
            shift_kind="exact_null",
            demand=np.full(5, 100.0),
            capacity=np.full((5, 4), 0.80),
            bypass=np.full(5, 0.10),
            polarity=np.ones(5),
            scale=np.full(5, 1.0 / 2.13),
            p_null=p,
        )
        for p in (0.005, 0.010, 0.015)
    ]
    return TaskSuite(archive, targets, shifts, nulls)
