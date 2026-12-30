"""Gaussian information loss and clustered prediction inference for Study 2C."""
import numpy as np
from scipy.stats import rankdata

from .scoring_v3 import DENOM_ZERO_TOL, _paired_mse, _replay_indices, _summary

ANGLES = (0, 15, 30, 45, 60, 75, 90)
INTERMEDIATE = ANGLES[1:-1]


def union_basis(U_R, U_A):
    u, singular, _ = np.linalg.svd(np.column_stack((U_R, U_A)), full_matrices=False)
    return u[:, singular > 1e-10]


def coefficients(theta):
    if theta not in ANGLES:
        raise ValueError("Unregistered angle")
    if theta == 0:
        return 1., 0.
    if theta == 90:
        return 0., 1.
    return np.cos(np.deg2rad(theta)), np.sin(np.deg2rad(theta))


def rotate(Z, xi, S, theta):
    """Map row vectors. Proposal weights are always evaluated on the original Z."""
    rho, sine = coefficients(theta)
    if Z.ndim != 2 or S.shape[0] != Z.shape[1] or xi.shape != (len(Z), S.shape[1]):
        raise ValueError("Incompatible innovation dimensions")
    if theta == 0:
        return Z
    Y = Z @ S
    return (Z - Y @ S.T) + (rho * Y + sine * xi) @ S.T


class AngleTask:
    """Reset the two auxiliary streams per arm, using common prefixes across arms."""

    def __init__(self, task, S, theta, seed):
        self.task, self.S, self.theta = task, S, theta
        self.d = task.d
        pilot, integration = np.random.SeedSequence(seed).spawn(2)
        self._pilot = np.random.default_rng(pilot)
        self._integration = np.random.default_rng(integration)

    def _map(self, Z, rng):
        return rotate(Z, rng.standard_normal((len(Z), self.S.shape[1])), self.S, self.theta)

    def evaluate_pilot(self, Z):
        return self.task.evaluate(self._map(Z, self._pilot))

    def evaluate(self, Z):
        return self.task.evaluate(self._map(Z, self._integration))

    def evaluate_policies(self, Z):
        return self.task.evaluate_policies(self._map(Z, self._integration))


def prediction_row(task, angle, auto, mc, truth, *, seed=0):
    """Freeze replay-zero features and jointly resample later replays and banks."""
    if len(auto) != len(mc) or len(mc) < 2:
        raise ValueError("Missing label replays")
    truth = np.atleast_1d(np.asarray(truth, float))
    if truth.ndim != 1 or not len(truth):
        raise ValueError("Invalid angle reference bank")

    # Every angle of this task uses the same later-replay indices and bank rows.
    rng = np.random.default_rng([seed, 92, task])
    indices = _replay_indices(rng, len(truth) - 1, len(mc) - 1)
    later = np.array([[row["cvar_99"] for row in arm[1:]] for arm in (mc, auto)])
    base, model = _paired_mse(later, truth, indices).T
    valid = (base > DENOM_ZERO_TOL) & (model > 0) & np.isfinite(base) & np.isfinite(model)
    labels = np.where(valid, base > model, -1).astype(np.int8)
    n0, H = auto[0]["n0"], auto[0]["H"]
    return dict(task=task, angle=angle, H=H, n0=n0, score=H / n0 if n0 else 0.,
                predicted=bool(H >= 4), vrf=float(base[0] / model[0]) if valid[0] else None,
                label=bool(labels[0] == 1), bank_labels=labels[1:], label_replays=[1, len(auto) - 1])


def _auc(score, positive):
    n = len(score)
    k = int(positive.sum())
    if not 0 < k < n:
        return None
    return float((rankdata(score)[positive].sum() - k * (k + 1) / 2) / (k * (n - k)))


def _metrics(rows):
    score = np.array([r["score"] for r in rows])
    label = np.array([r["label"] for r in rows], bool)
    binary = np.array([r["predicted"] for r in rows], bool)
    angle = np.array([r["angle"] for r in rows])
    within = {str(a): _auc(score[angle == a], label[angle == a]) for a in INTERMEDIATE}
    return dict(pooled_auc=_auc(score, label), by_angle=within,
                within_angle=None if None in within.values() else np.mean(list(within.values())),
                binary_balanced_accuracy=_auc(binary, label), angle_only_auc=_auc(-angle, label),
                confusion=dict(tp=sum(label & binary), fp=sum(~label & binary),
                               tn=sum(~label & ~binary), fn=sum(label & ~binary)), n=len(rows))


def angle_inference(rows, seed, draws=2000):
    """Resample intact base tasks separately from fixed-task label uncertainty."""
    rows = sorted((r for r in rows if r["angle"] in INTERMEDIATE),
                  key=lambda r: (r["task"], r["angle"]))
    tasks = sorted({r["task"] for r in rows})
    if not tasks or [(r["task"], r["angle"]) for r in rows] != [
            (task, a) for task in tasks for a in INTERMEDIATE]:
        raise ValueError("Expected a complete matched task by angle panel")
    if any(r["vrf"] is None or not np.isfinite(r["vrf"]) for r in rows):
        return dict(status="inconclusive", reason="undefined VRF", passed=False,
                    within_lcl95=None, pooled_lcl95=None)
    if any(np.shape(r.get("bank_labels")) != (draws,) for r in rows):
        raise ValueError("Incomplete bank labels for angle inference")
    report = _metrics(rows)
    report["near_unit_excluded"] = _metrics([r for r in rows if abs(r["vrf"] - 1) > .10])
    report["reversals"] = [t for t in tasks if np.any(np.diff(
        [int(r["label"]) for r in rows if r["task"] == t]) > 0)]
    if report["within_angle"] is None:
        return dict(report, status="inconclusive", passed=False, within_lcl95=None)
    # The same cluster counts multiply both sides of every pairwise comparison.
    counts = np.random.default_rng(seed).multinomial(
        len(tasks), np.full(len(tasks), 1 / len(tasks)), size=draws)
    counts = np.vstack((np.ones(len(tasks), dtype=int), counts))

    def bootstrap(panel):
        scores = np.array([r["score"] for r in panel])
        labels = np.vstack(([r["label"] for r in panel],
                            np.array([r["bank_labels"] for r in panel]).T))
        left, right = scores[:, None], scores[None, :]
        wins = (left > right).astype(float) + .5 * (left == right)
        weights = np.repeat(counts, len(panel) // len(tasks), axis=1)
        # Cluster multiplicities apply only to the observed labels. Resampled
        # labels always enter once per original task at each matched angle.
        w1 = np.stack((weights * (labels[0] == 1), labels == 1))
        w0 = np.stack((weights * (labels[0] == 0), labels == 0))
        den = w1.sum(axis=-1) * w0.sum(axis=-1)
        num = ((w1 @ wins) * w0).sum(axis=-1)
        # Score one-class resamples at zero. Undefined MSEs invalidate the bound.
        values = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
        values[1, np.any(labels < 0, axis=1)] = np.nan
        return values, den == 0

    pooled, missing = bootstrap(rows)
    within = []
    for angle in INTERMEDIATE:
        values, absent = bootstrap([r for r in rows if r["angle"] == angle])
        within.append(values)
        missing |= absent
    average = np.mean(within, axis=0)
    average[missing & np.isfinite(average)] = 0.
    within_summary, pooled_summary = _summary(average), _summary(pooled)
    lo = within_summary["lcl95"]
    return dict(report, status="estimated" if lo is not None else "inconclusive",
                within_angle_inference=within_summary, pooled_auc_inference=pooled_summary,
                within_lcl95=lo, pooled_lcl95=pooled_summary["lcl95"],
                degenerate_draws=int(missing[0].sum()),
                conditional_degenerate_draws=int(missing[1].sum()),
                passed=bool(report["pooled_auc"] >= .80 and lo is not None and lo > .50))
