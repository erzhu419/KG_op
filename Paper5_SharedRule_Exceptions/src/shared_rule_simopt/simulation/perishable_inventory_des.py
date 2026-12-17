"""Periodic-review event simulation with integer lots, FEFO and lost sales or backlog.

A lead is the number of full intervening demand periods after closing dispatch.
Zero delivers at close. A positive lead d arrives at opening t+d+1, having
aged d times in transit. The supplier makes to order and holds no stock.
The receiving node owns goods from dispatch, including any transit spoilage.

1. Update the two-state supplier chain and receive shipments.
2. Serve old backlog then new demand, oldest usable cohort first.
3. Assess residual stock for holding, age all lots and discard expired units.
4. Order up to inventory position targets, ration outbound capacity, expedite
   if eligible, then produce. Zero-lead production can cross-dock at close.
5. Accrue costs for measured periods only and credit terminal stock once.

Centered accounting v1 uses integer ticks at the common denominator of the
financial rates. Binary floating prices denote their shortest round-trip
decimals, with no rounding to cents. Rational inputs stay exact. Demand
means are the actual binary64 Poisson parameters (private plus shared).
No changes to the Phase 0 demand generator or physical event law are needed.
"""

from dataclasses import dataclass, field
from fractions import Fraction
from functools import cached_property
from hashlib import sha256
from math import isfinite, lcm
from operator import index
from time import perf_counter, process_time

import numpy as np
from scipy.stats import poisson

from ..contracts.rule_contract import Number, exact_number

Cohorts = tuple[int, ...]  # youngest first
Shipment = tuple[int, int, int]  # arrival period, age, units
Seed = int | tuple[int, int, int, int]
PILOT_ROOT_SEED = 20261217


def _counts(values):
    return all(type(x) is int and x >= 0 for x in values)


def _nonnegative_float(value: Number, *, probability: bool = False) -> float:
    """Validate before conversion to a finite binary64 parameter or display."""
    amount = exact_number(value)
    if amount < 0 or (probability and amount > 1):
        raise ValueError("Invalid probability, demand mean or cost")
    return _finite_float(amount)


def _finite_float(amount: Number) -> float:
    try:
        value = float(amount)
    except OverflowError as exc:
        raise ValueError("Expected a finite cost or model parameter") from exc
    if not isfinite(value):
        raise ValueError("Expected a finite cost or model parameter")
    return value


def _financial_input(value: Number) -> float | Fraction:
    """Keep the frozen catalog's native floats and preserve exact input rates."""
    _nonnegative_float(value)
    if type(value) is float:
        return value
    if isinstance(value, np.floating):
        return Fraction(np.format_float_scientific(value, unique=True, trim="-"))
    return exact_number(value)


def _rate(value: float | Fraction) -> Fraction:
    return Fraction(str(value)) if isinstance(value, float) else value


@dataclass(frozen=True)
class Network:
    """The first row of initial_stock is the DC. Empty means start at fresh targets."""

    demand_means: tuple[float, ...]
    penalties: tuple[Number, ...]
    shelf_life: int
    horizon: int
    warmup: int = 0
    supplier_capacity: int | None = None  # None means unconstrained
    dc_capacity: int | None = None
    supplier_leads: tuple[int, ...] = (0,)
    retail_leads: tuple[int, ...] = (0,)
    disruption_probability: float = 0.0
    recovery_probability: float = 1.0
    disrupted_fraction: Number = 0.5
    disruption_delay: int = 1
    common_fraction: float = 0.0  # fraction of the smallest Poisson mean shared
    backlog: bool = False
    expedite_capacity: int = 0  # per store and period
    holding_cost: Number = 1.0
    spoilage_cost: Number = 1.0
    transport_cost: Number = 0.0
    expedite_cost: Number = 10.0
    terminal_credit: Number = 0.0  # per usable unit on hand or in transit
    initial_stock: tuple[Cohorts, ...] = ()

    def __post_init__(self):
        if not self.demand_means or len(self.penalties) != self.stores:
            raise ValueError("Require a demand mean and penalty for each store")
        if not self.supplier_leads or not self.retail_leads:
            raise ValueError("Empty lead distribution")
        if not _counts((self.shelf_life, self.horizon, self.warmup, self.disruption_delay,
                        self.expedite_capacity, *self.supplier_leads, *self.retail_leads)):
            raise ValueError("Periods, leads and capacities must be nonnegative integers")
        if not self.shelf_life or not self.horizon:
            raise ValueError("Shelf life and measurement horizon must be positive")
        if not _counts(x for x in (self.supplier_capacity, self.dc_capacity) if x is not None):
            raise ValueError("Invalid capacity")
        if not 0 <= self._disrupted_share <= 1:
            raise ValueError("Invalid disrupted fraction")
        for name in ("disruption_probability", "recovery_probability", "common_fraction"):
            object.__setattr__(self, name, _nonnegative_float(getattr(self, name), probability=True))
        object.__setattr__(self, "demand_means", tuple(map(_nonnegative_float, self.demand_means)))
        object.__setattr__(self, "penalties", tuple(map(_financial_input, self.penalties)))
        for name in ("holding_cost", "spoilage_cost", "transport_cost", "expedite_cost",
                     "terminal_credit"):
            object.__setattr__(self, name, _financial_input(getattr(self, name)))
        if self.initial_stock and (len(self.initial_stock) != self.stores + 1 or any(
            len(row) != self.shelf_life or not _counts(row) for row in self.initial_stock
        )):
            raise ValueError("Invalid initial age profile")

    @property
    def stores(self):
        return len(self.demand_means)

    @property
    def periods(self):
        return self.warmup + self.horizon

    @cached_property
    def cost_rates(self) -> tuple[Fraction, ...]:
        return tuple(map(_rate, (self.holding_cost, self.spoilage_cost, self.transport_cost,
                                 self.expedite_cost, self.terminal_credit)))

    @cached_property
    def penalty_rates(self) -> tuple[Fraction, ...]:
        return tuple(map(_rate, self.penalties))

    @cached_property
    def _cost_ticks(self):
        rates = (*self.cost_rates, *self.penalty_rates)
        scale = lcm(*(p.denominator for p in rates))
        return scale, tuple(p.numerator * (scale // p.denominator) for p in rates)

    @cached_property
    def expected_shortage_b0(self) -> Fraction:
        shared = min(self.demand_means) * self.common_fraction
        expected = sum(p * (Fraction(mu - shared) + Fraction(shared))
                       for p, mu in zip(self.penalty_rates, self.demand_means))
        return self.horizon * expected

    @cached_property
    def _disrupted_share(self) -> Fraction:
        """Read each floating type's shortest decimal spelling. Preserve exact rationals."""
        rate = self.disrupted_fraction
        if isinstance(rate, (float, np.floating)):
            # Keep the floor independent of process-wide NumPy print options.
            return Fraction(np.format_float_scientific(rate, unique=True, trim="-"))
        return exact_number(rate)

    @cached_property
    def disrupted_capacity(self) -> int | None:
        """Floor the configured decimal share, e.g. 35/100 in the frozen law."""
        if self.supplier_capacity is None:
            return None
        share = self._disrupted_share
        return (self.supplier_capacity * share.numerator) // share.denominator


@dataclass(frozen=True)
class Policy:
    targets: tuple[int, ...]
    dc_target: int = 0
    allocation: str = "proportional_shortfall"
    expedite_thresholds: tuple[int, ...] = ()

    def __post_init__(self):
        if self.allocation not in ("proportional_shortfall", "priority_high_penalty"):
            raise ValueError("Unknown allocation rule")
        if not _counts((*self.targets, self.dc_target, *self.expedite_thresholds)):
            raise ValueError("Invalid inventory target")
        if self.expedite_thresholds and len(self.expedite_thresholds) != len(self.targets):
            raise ValueError("Provide one expedite threshold per store")


@dataclass(frozen=True)
class Path:
    demand: tuple[tuple[int, ...], ...]
    disrupted: tuple[bool, ...]
    supplier_leads: tuple[int, ...]  # realized, including any disruption delay
    retail_leads: tuple[tuple[int, ...], ...]

    @cached_property
    def fingerprint(self) -> bytes:
        """Bind every exogenous event without retaining a full path in each result."""
        return sha256(repr(self).encode("ascii")).digest()


def _validate_seed(seed: Seed) -> None:
    scalar = type(seed) is int
    words = (seed,) if scalar else seed
    if (type(words) is not tuple or len(words) != (1 if scalar else 4)
            or any(type(x) is not int or not 0 <= x < 2**32 for x in words)):
        raise ValueError("Require a uint32 seed or a tuple of four uint32 fields")


def _block_sequence(seed: Seed) -> np.random.SeedSequence:
    """Separate scalar seeds from (root, network, intervention, draw) tuples.

    NumPy zero-pads short entropy inputs. Keep the legacy space for the frozen
    pilot tuples and all other scalar roots. The opposite uses of each root
    get a separate spawn-key namespace. Fixed uint32 fields prevent splitting
    an oversized field into the same words as multiple smaller fields.
    """
    _validate_seed(seed)
    if type(seed) is int:
        namespace = (1,) if seed == PILOT_ROOT_SEED else ()
    else:
        namespace = () if seed[0] == PILOT_ROOT_SEED else (2,)
    return np.random.SeedSequence(seed, spawn_key=namespace)


def sample_path(net: Network, block_seed: Seed) -> Path:
    """Draw all exogenous events, even for routes a policy will leave idle."""
    demand, state, supplier, retail = map(
        np.random.default_rng, _block_sequence(block_seed).spawn(4)
    )
    shape = net.periods, net.stores
    shared = min(net.demand_means) * net.common_fraction
    draws = demand.poisson(np.asarray(net.demand_means) - shared, size=shape)
    if shared:
        draws += demand.poisson(shared, size=(net.periods, 1))
    disrupted = False
    states = []
    leads = supplier.choice(net.supplier_leads, net.periods).tolist()
    for t, u in enumerate(state.random(net.periods).tolist()):
        disrupted = u >= net.recovery_probability if disrupted else u < net.disruption_probability
        states.append(disrupted)
        if disrupted:
            leads[t] += net.disruption_delay
    routes = retail.choice(net.retail_leads, shape)
    return Path(tuple(map(tuple, draws.tolist())), tuple(states), tuple(leads),
                tuple(map(tuple, routes.tolist())))


def exact_newsvendor_expected_cost(target: int, demand_mean: float, holding_cost: float,
                                   penalty: float, spoilage_cost: float) -> float:
    """One-period Poisson loss using truncated first moments, without simulation."""
    if not _counts((target,)):
        raise ValueError("Invalid newsvendor inputs")
    demand_mean, holding_cost, penalty, spoilage_cost = map(
        _nonnegative_float, (demand_mean, holding_cost, penalty, spoilage_cost)
    )
    # E[D 1{D <= k}] = mean * P(D <= k-1). Use survival functions for the right tail.
    left = (target * float(poisson.cdf(target - 1, demand_mean))
            - demand_mean * float(poisson.cdf(target - 2, demand_mean)))
    right = (demand_mean * float(poisson.sf(target - 1, demand_mean))
             - target * float(poisson.sf(target, demand_mean)))
    return (holding_cost + spoilage_cost) * left + penalty * right


@dataclass(frozen=True)
class Balance:
    """Cumulative unit ledger through close, including warm-up."""

    initial: int
    entered: int
    transferred: int
    fulfilled: int
    spoiled: int
    on_hand: int
    in_transit: int
    backlog: int

    @property
    def conservation_error(self):
        outflows = (self.transferred, self.fulfilled, self.spoiled, self.on_hand, self.in_transit)
        return index(self.initial) + index(self.entered) - sum(map(index, outflows))


@dataclass(frozen=True)
class Period:
    """Optional audit trace. Node vectors start at the DC, store vectors at store 0."""

    disrupted: bool
    opening: tuple[Cohorts, ...]  # after arrivals
    demand: tuple[int, ...]
    sales: tuple[int, ...]
    orders: tuple[int, ...]
    allocation: tuple[int, ...]
    expedited: tuple[int, ...]
    produced: int
    expired_in_transit: tuple[int, ...]
    closing: tuple[Cohorts, ...]
    pipelines: tuple[tuple[Shipment, ...], ...]
    balances: tuple[Balance, ...]
    cost: float  # zero during warm-up, excludes terminal credit


@dataclass(frozen=True)
class UnitLedger:
    """Measured counts only. Node vectors include the DC at index zero."""

    holding_units_by_node: tuple[int, ...]
    spoilage_units_by_node: tuple[int, ...]
    transport_units_by_store: tuple[int, ...]
    expedite_units_by_store: tuple[int, ...]
    fulfilled_units_by_store: tuple[int, ...]
    demand_units_by_store: tuple[int, ...]
    opening_backlog_by_store: tuple[int, ...]
    terminal_units: int

    @property
    def holding_units(self):
        return sum(self.holding_units_by_node)

    @property
    def spoilage_units(self):
        return sum(self.spoilage_units_by_node)

    @property
    def transport_units(self):
        return sum(self.transport_units_by_store)

    @property
    def expedite_units(self):
        return sum(self.expedite_units_by_store)


def exact_centered_cost_from_ledger(network: Network, ledger: UnitLedger) -> Fraction:
    """Independent rational replay, including Phase 0 backlog and terminal charges."""
    for row, length in (
        (ledger.holding_units_by_node, network.stores + 1),
        (ledger.spoilage_units_by_node, network.stores + 1),
        (ledger.transport_units_by_store, network.stores),
        (ledger.expedite_units_by_store, network.stores),
        (ledger.fulfilled_units_by_store, network.stores),
        (ledger.demand_units_by_store, network.stores),
        (ledger.opening_backlog_by_store, network.stores),
        ((ledger.terminal_units,), 1),
    ):
        if len(row) != length or not _counts(row):
            raise ValueError("Invalid measured unit ledger")
    if not network.backlog and (any(ledger.opening_backlog_by_store) or any(
            f > d for f, d in zip(ledger.fulfilled_units_by_store, ledger.demand_units_by_store))):
        raise ValueError("Inconsistent lost-sales ledger")
    h, spoil, transport, rush, credit = network.cost_rates
    sales = sum(p * (f - b) for p, f, b in zip(
        network.penalty_rates, ledger.fulfilled_units_by_store, ledger.opening_backlog_by_store
    ))
    return (h * ledger.holding_units + spoil * ledger.spoilage_units
            + transport * ledger.transport_units + rush * ledger.expedite_units
            - sales - credit * ledger.terminal_units)


@dataclass(frozen=True)
class Result:
    cost: float
    cpu_sec: float
    wall_sec: float
    events_processed: int
    fill_rate: float
    spoilage_rate: float
    expedite_rate: float
    conservation_error: int
    balances: tuple[Balance, ...]
    trace: tuple[Period, ...]
    trajectories: int = 1
    centered_cost: Fraction | None = None
    shortage_baseline_b0_realized: Fraction | None = None
    expected_shortage_b0: Fraction | None = None
    unit_ledger: UnitLedger | None = None
    _inputs: tuple[Network, bytes] | None = field(default=None, repr=False)

    def __post_init__(self):
        for value in (self.cost, self.cpu_sec, self.wall_sec, self.fill_rate,
                      self.spoilage_rate, self.expedite_rate, self.centered_cost,
                      self.shortage_baseline_b0_realized, self.expected_shortage_b0):
            if value is not None:
                _finite_float(value)

    @property
    def raw_cost(self) -> Fraction:
        """Exact operating cost. The legacy cost field is its float display."""
        if self.centered_cost is None:
            return exact_number(self.cost)
        return self.centered_cost + self.shortage_baseline_b0_realized

    @property
    def unbiased_cost(self) -> Fraction:
        if self.centered_cost is None or self.expected_shortage_b0 is None:
            raise ValueError("Missing centered observations")
        return self.centered_cost + self.expected_shortage_b0


@dataclass(frozen=True)
class PairedBlock:
    keep: Result
    change: Result
    cpu_sec: float
    wall_sec: float

    def __post_init__(self):
        _finite_float(self.cpu_sec)
        _finite_float(self.wall_sec)
        if (self.keep._inputs != self.change._inputs
                or self.keep.expected_shortage_b0 != self.change.expected_shortage_b0
                or self.keep.shortage_baseline_b0_realized != self.change.shortage_baseline_b0_realized):
            raise ValueError("Both arms require one common network and exogenous path")

    @property
    def paired_centered_contrast(self) -> Fraction:
        """Positive D favors change. Never use raw floating totals here."""
        if self.keep.centered_cost is None or self.change.centered_cost is None:
            raise ValueError("Missing centered observations")
        return self.keep.centered_cost - self.change.centered_cost

    def materiality_contrast(self, s: int) -> Fraction:
        """A positive mean favors departing from the fitted action s."""
        if type(s) is not int or s not in (-1, 1):
            raise ValueError("The fitted sign must be +1 or -1")
        return -s * self.paired_centered_contrast - self.keep.unbiased_cost / 100

    def evaluation_cost(self, action: int) -> Fraction:
        """Unbiased per-window score for a locked action on an independent pair."""
        if type(action) is not int or action not in (0, 1):
            raise ValueError("Use action 0 for keep or 1 for change")
        return self.keep.unbiased_cost - action * self.paired_centered_contrast

    @property
    def contrast(self):
        """Float view of D. Phase 0 also accepts externally supplied raw costs."""
        if all(a.centered_cost is not None and a.cost == float(a.raw_cost)
               for a in (self.keep, self.change)):
            return _finite_float(self.paired_centered_contrast)
        return _finite_float(exact_number(self.keep.cost) - exact_number(self.change.cost))

    @property
    def events_processed(self):
        return index(self.keep.events_processed) + index(self.change.events_processed)

    @property
    def trajectories(self):
        return index(self.keep.trajectories) + index(self.change.trajectories)


class _Node:
    def __init__(self, stock):
        self.stock = list(stock)
        self.pipeline: list[Shipment] = []
        self.initial = sum(stock)
        self.entered = self.transferred = self.fulfilled = self.spoiled = self.backlog = 0

    def balance(self):
        return Balance(self.initial, self.entered, self.transferred, self.fulfilled,
                       self.spoiled, sum(self.stock), self.transit(), self.backlog)

    def transit(self):
        return sum(lot[2] for lot in self.pipeline) if self.pipeline else 0

    def position(self):
        return sum(self.stock) + self.transit() - self.backlog

    def receive(self, t):
        if not self.pipeline:
            return 0
        pending = []
        for due, age, units in self.pipeline:
            if due == t:
                self.stock[age] += units
            else:
                pending.append((due, age, units))
        arrivals = len(self.pipeline) - len(pending)
        self.pipeline = pending
        return arrivals

    def dispatch_to(self, t, lead, age, units):
        self.entered += units
        if lead:
            self.pipeline.append((t + lead + 1, age, units))
        else:
            self.stock[age] += units

    def issue(self, units, destination=None, t=0, lead=0, min_life=0):
        """One FEFO implementation for sales and age-preserving DC transfers."""
        remaining = units
        for age in range(len(self.stock) - 1 - min_life, -1, -1):
            if not remaining:
                break
            if self.stock[age]:
                take = min(remaining, self.stock[age])
                self.stock[age] -= take
                remaining -= take
                if destination is not None:
                    destination.dispatch_to(t, lead, age, take)
        sent = units - remaining
        if destination is None:
            self.fulfilled += sent
        else:
            self.transferred += sent
        return sent

    def age(self):
        expired = self.stock.pop()
        self.stock.insert(0, 0)
        transit_loss = 0
        if self.pipeline:
            pending = []
            for due, age, units in self.pipeline:
                if age + 1 == len(self.stock):
                    transit_loss += units
                else:
                    pending.append((due, age + 1, units))
            self.pipeline = pending
        self.spoiled += expired + transit_loss
        return expired + transit_loss, transit_loss


def _allocate(orders, available, penalties, start):
    """Largest remainders within penalty tiers. Rotate equal claims by period."""
    if available >= sum(orders):
        return orders
    n = len(orders)
    shares = [0] * n
    for tier in sorted(set(penalties), reverse=True):
        members = [i for i in range(n) if penalties[i] == tier and orders[i]]
        total = sum(orders[i] for i in members)
        if total <= available:
            for i in members:
                shares[i] = orders[i]
            available -= total
        else:
            for i in members:
                shares[i] = orders[i] * available // total
            members.sort(key=lambda i: (-(orders[i] * available % total), (i - start) % n))
            for i in members[:available - sum(shares[i] for i in members)]:
                shares[i] += 1
            break
    return shares


def simulate(net: Network, policy: Policy, block_seed: Seed = 0, *,
             path: Path | None = None, trace: bool = False) -> Result:
    """Run one trajectory. An explicit exogenous path supports deterministic audits."""
    cpu, wall = process_time(), perf_counter()
    path = _resolve_path(net, block_seed, path)
    result = _run(net, policy, path, trace, cpu, wall)
    if not net.backlog and not net.terminal_credit:
        from .des_bounds import assert_within_support, arm_bounds
        assert_within_support(result.centered_cost, arm_bounds(net, policy), "centered cost")
    return result


def _resolve_path(net, block_seed, path):
    if path is None:
        return sample_path(net, block_seed)
    series = path.demand, path.disrupted, path.supplier_leads, path.retail_leads
    if (any(len(values) != net.periods for values in series)
            or any(type(state) is not bool for state in path.disrupted)
            or not _counts(path.supplier_leads)
            or any(len(row) != net.stores or not _counts(row)
                   for row in (*path.demand, *path.retail_leads))
            or any(min(row) < min(net.retail_leads) for row in path.retail_leads)):
        raise ValueError("Invalid exogenous path")
    return path


def _replenish(net, policy, priorities, dc, stores, t, disrupted, lead, routes):
    # Reserve genuine same-close supply for cross-docking if available.
    orders = [max(0, target - store.position()) for target, store in zip(policy.targets, stores)]
    capacity = net.supplier_capacity
    if capacity is None:
        capacity = policy.dc_target + sum(orders)
    elif disrupted:
        capacity = net.disrupted_capacity
    # The supplier quotes its lead at review. Actual truck delays are unknown
    # at loading. Exclude lots that cannot survive even the fastest route.
    minimum = min(net.retail_leads)
    usable = sum(dc.stock[:max(0, net.shelf_life - minimum)])
    available = usable + (capacity if lead == 0 and minimum < net.shelf_life else 0)
    if net.dc_capacity is not None:
        available = min(available, net.dc_capacity)
    allocation = _allocate(orders, available, priorities, t)
    shipped = sum(allocation)
    # Use the DC inventory position after committed issues. Only zero lead
    # allows unstocked items to pass straight from production to the truck.
    crossdock = max(0, shipped - usable)
    production = min(capacity, max(crossdock, policy.dc_target + shipped - usable - dc.transit()))
    extra = [0] * len(stores)
    if disrupted and policy.expedite_thresholds:
        for i, store in enumerate(stores):
            deficit = policy.expedite_thresholds[i] + store.backlog - sum(store.stock)
            extra[i] = min(net.expedite_capacity, max(0, deficit))
            if extra[i]:
                store.dispatch_to(t, 0, 0, extra[i])
    if production:
        dc.dispatch_to(t, lead, 0, production)
    # Rotate truck loading so the same store does not always get the oldest lots.
    for offset in range(len(stores)):
        i = (t + offset) % len(stores)
        units = allocation[i]
        if units and dc.issue(units, stores[i], t, routes[i], minimum) != units:
            raise ArithmeticError("Unfunded DC allocation")
    return orders, allocation, extra, production


def _run(net, policy, path, trace, cpu, wall):
    n = net.stores
    if len(policy.targets) != n:
        raise ValueError("Provide one base-stock target per store")
    initial = net.initial_stock or tuple(
        (s,) + (0,) * (net.shelf_life - 1) for s in (policy.dc_target, *policy.targets)
    )
    nodes = [_Node(row) for row in initial]
    dc, *stores = nodes
    priorities = net.penalties if policy.allocation == "priority_high_penalty" else (0,) * n
    history = []
    events = demanded = filled = spoiled = supplied = expedited = regular = 0
    scale, (hold, spoil, transport, fee, credit, *prices) = net._cost_ticks
    centered = baseline = 0
    held_units, spoiled_units = [0] * (n + 1), [0] * (n + 1)
    shipped_units, rush_units = [0] * n, [0] * n
    fulfilled_units, demand_units, opening_backlog = [0] * n, [0] * n, [0] * n
    external = sum(node.initial for node in nodes)

    for t in range(net.periods):
        # 1. State and arrivals. Count one chain update and each arriving lot.
        disrupted = path.disrupted[t]
        events += 1
        for node in nodes:
            events += node.receive(t)
        if t == net.warmup:
            supplied = sum(node.position() + node.backlog for node in nodes)
        if trace:
            opening = tuple(tuple(node.stock) for node in nodes)

        # 2. Old claims precede fresh demand. Only same-period service counts for fill.
        demand = path.demand[t]
        sales = []
        measured = t >= net.warmup
        demand_charge = sales_credit = 0
        for i, (store, requested, penalty) in enumerate(zip(stores, demand, prices)):
            due = store.backlog + requested
            sold = store.issue(due)
            sales.append(sold)
            if measured:
                demanded += requested
                filled += max(0, sold - store.backlog)
                demand_units[i] += requested
                fulfilled_units[i] += sold
                opening_backlog[i] += store.backlog
                demand_charge += requested * penalty
                sales_credit += (sold - store.backlog) * penalty
            store.backlog = due - sold if net.backlog else 0

        # 3. A unit left after service incurs holding even on its last usable day.
        held = losses = 0
        transit_losses = []
        for i, node in enumerate(nodes):
            residual = sum(node.stock)
            held += residual
            expired, in_transit = node.age()
            if measured:
                held_units[i] += residual
                spoiled_units[i] += expired
            losses += expired
            transit_losses.append(in_transit)
            events += int(expired > 0)

        # 4. Use the state observed at opening and the current dispatch leads only.
        orders, allocation, extra, production = _replenish(
            net, policy, priorities, dc, stores, t, disrupted, path.supplier_leads[t],
            path.retail_leads[t],
        )
        shipped = sum(allocation)
        # One demand event and review per store, plus each nonempty dispatch.
        events += 2 * n + bool(production) + sum(map(bool, allocation)) + sum(map(bool, extra))

        # 5. Check every node at every close, independently of tracing or warm-up.
        rush = sum(extra)
        external += production + rush
        accounted = 0
        for node in nodes:
            units = node.fulfilled + node.spoiled + sum(node.stock) + node.transit()
            if node.initial + node.entered != node.transferred + units:
                raise ArithmeticError(f"Inventory imbalance in period {t}")
            accounted += units
        if external != accounted:
            raise ArithmeticError(f"Network imbalance in period {t}")
        cost = 0.0
        if measured:
            supplied += production + rush
            spoiled += losses
            regular += shipped
            expedited += rush
            for i in range(n):
                shipped_units[i] += allocation[i]
                rush_units[i] += extra[i]
            period_centered = (held * hold + losses * spoil + shipped * transport
                               + rush * fee - sales_credit)
            centered += period_centered
            baseline += demand_charge
            if trace:
                cost = _finite_float(Fraction(period_centered + demand_charge, scale))
        if trace:
            history.append(Period(
                disrupted, opening, demand, tuple(sales), tuple(orders), tuple(allocation),
                tuple(extra), production, tuple(transit_losses),
                tuple(tuple(node.stock) for node in nodes),
                tuple(tuple(node.pipeline) for node in nodes),
                tuple(node.balance() for node in nodes), cost,
            ))

    balances = tuple(node.balance() for node in nodes)
    terminal = sum(b.on_hand + b.in_transit for b in balances)
    centered -= credit * terminal
    ledger = UnitLedger(tuple(held_units), tuple(spoiled_units), tuple(shipped_units),
                        tuple(rush_units), tuple(fulfilled_units), tuple(demand_units),
                        tuple(opening_backlog), terminal)
    return Result(
        _finite_float(Fraction(centered + baseline, scale)),
        process_time() - cpu, perf_counter() - wall, events,
        filled / demanded if demanded else 1.0, spoiled / supplied if supplied else 0.0,
        expedited / (regular + expedited) if regular + expedited else 0.0,
        max(abs(b.conservation_error) for b in balances), balances, tuple(history),
        centered_cost=Fraction(centered, scale),
        shortage_baseline_b0_realized=Fraction(baseline, scale),
        expected_shortage_b0=net.expected_shortage_b0, unit_ledger=ledger,
        _inputs=(net, path.fingerprint),
    )


def paired_block(net: Network, keep: Policy, change: Policy, block_seed: Seed = 0, *,
                 path: Path | None = None, trace: bool = False) -> PairedBlock:
    """Seal the policy pair before generating one shared path. Return complete pairs only."""
    cpu, wall = process_time(), perf_counter()
    path = _resolve_path(net, block_seed, path)
    a = _run(net, keep, path, trace, process_time(), perf_counter())
    b = _run(net, change, path, trace, process_time(), perf_counter())
    pair = PairedBlock(a, b, process_time() - cpu, perf_counter() - wall)
    if not net.backlog and not net.terminal_credit:
        from .des_bounds import paired_contrast_and_materiality_bounds
        paired_contrast_and_materiality_bounds(net, keep, change).check(pair)
    return pair


def paired_batch(net: Network, keep: Policy, change: Policy,
                 seeds: tuple[Seed, ...]) -> tuple[PairedBlock, ...]:
    """Dispatch complete, ordered batches. The caller owns the stream and paid cap."""
    seeds = tuple(seeds)
    for seed in seeds:
        _validate_seed(seed)
    if len(seeds) not in (1, 4, 16) or len(set(seeds)) != len(seeds):
        raise ValueError("Require 1, 4 or 16 distinct block seeds")
    return tuple(paired_block(net, keep, change, seed) for seed in seeds)
