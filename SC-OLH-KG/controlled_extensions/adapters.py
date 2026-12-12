"""Local function bindings for a future sealed worker. No runner or file writes."""

import hashlib
import inspect
import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from types import FunctionType

import numpy as np

from v2_or.acquisition import verification_kg as kg
from v2_or.priors import debiased_spectral_prior as spectral

from . import contract as c


def _bind(fn, **bindings):
    """Rebind only the named dependencies in this function's private globals."""
    if not bindings.keys() <= set(fn.__code__.co_names):
        raise ValueError("Frozen dependency missing")
    local = FunctionType(fn.__code__, {**fn.__globals__, **bindings}, fn.__name__,
                         fn.__defaults__, fn.__closure__)
    local.__kwdefaults__ = fn.__kwdefaults__
    return local


def _guard():
    c.require_seal()
    for module in (kg, spectral):
        if Path(module.__file__).resolve().parents[2] != c.ROOT:
            raise RuntimeError("Imported v2_or outside the sealed tree")


def _raw(z):
    raw = spectral._build_raw_dictionary(z)
    if raw.shape[1] != 52 or np.shape(z)[1] != 12:
        raise ValueError("Expected the 12-coordinate dictionary")
    return raw


def unary(z):
    return _raw(z)[:, :36].copy()


def triples(z):
    raw = _raw(z)
    # Frozen interaction order is i=0..3, j=8..11. Add the disjoint factor 4+i.
    raw[:, 36:] *= np.repeat(np.clip(z[:, 4:8], -4., 4.), 4, axis=1)
    return raw


Base = spectral.DebiasedSpectralMetaPrior


class UnaryPrior(Base):
    fit = _bind(Base.fit, _build_raw_dictionary=unary)
    transform_exposures = _bind(Base.transform_exposures, _build_raw_dictionary=unary)
    transform_pruned_features = _bind(Base.transform_pruned_features, _build_raw_dictionary=unary)


class TriplePrior(Base):
    fit = _bind(Base.fit, _build_raw_dictionary=triples)
    transform_exposures = _bind(Base.transform_exposures, _build_raw_dictionary=triples)
    transform_pruned_features = _bind(Base.transform_pruned_features, _build_raw_dictionary=triples)


def _template(arm):
    if arm == "Unary36":
        return UnaryPrior()
    if arm == c.OPTIONAL:
        return TriplePrior()
    switch = {"NoWhitening": "enable_orthogonalization", "NoPruning": "enable_sparse_pruning",
              "NoLowpass": "enable_lowpass"}[arm]
    return Base(**{switch: False})


def prior_inputs(arm, family):
    """Return an unfitted control and verified source records for a missing fit only."""
    _guard()
    digest = c.ARCHIVES[family]
    u3 = c.ROOT / "paper_artifacts/v2_or_u3_confirm_v1"
    receipt = json.loads((u3 / "stages/source_archive/completion.json").read_bytes())
    if (receipt["status"] != "complete" or
            receipt["execution_code_sha256"] != c.manifest()["reuse_source_execution_code_sha256"] or
            receipt["prior_diagnostics"][family]["archive_sha256"] != digest):
        raise ValueError("Missing or mismatched U3 source completion")
    archive = c.checked(u3 / "source_bundles" / family / "archive.json", digest)
    return _template(arm), [spectral.LegacyTrajectoryRecord(**r) for r in json.loads(archive)["records"]]


@dataclass(frozen=True)
class BoundPrior:
    arm: str
    family: str
    archive_sha256: str
    model: Base

    def checked_model(self, arm, family):
        expected = _template(arm)
        if ((self.arm, self.family, self.archive_sha256) != (arm, family, c.ARCHIVES[family])
                or type(self.model) is not type(expected) or not self.model.is_fitted
                or any(getattr(self.model, k) != v for k, v in vars(expected).items()
                       if not k.endswith("_") and k != "is_fitted")):
            raise ValueError("Wrong prior source or configuration")
        return self.model


def bind_fitted(arm, family, model):
    """Cross-check source identity before the worker seals a new or reused fit."""
    _, records = prior_inputs(arm, family)
    bound = BoundPrior(arm, family, c.ARCHIVES[family], model)
    bound.checked_model(arm, family)
    psi = np.asarray([r.psi for r in records], dtype=float)
    if (not np.array_equal(model.psi_mean_, psi.mean(axis=0)) or
            not np.array_equal(model.psi_std_, np.maximum(psi.std(axis=0, ddof=1), 1e-4))):
        raise ValueError("Fitted exposure statistics differ from the U3 archive")
    return bound


def select_single(scores, stage_a):
    """Use Cascade's fallback only when Single's own maximum fails the same cutoff."""
    raw = np.asarray(scores, dtype=float)
    if raw.ndim != 1 or not raw.size or not np.isfinite(raw).all():
        raise ValueError("Invalid Single scores")
    triggered = float(raw.max()) <= 1e-14
    used = np.asarray(stage_a(), dtype=float) if triggered else raw
    if used.shape != raw.shape or not np.isfinite(used).all():
        raise ValueError("Invalid fallback scores")
    return used, dict(raw_max=float(raw.max()), raw_query=int(raw.argmax()),
                      fallback=triggered, chosen_query=int(used.argmax()))


def _query_ids(model, candidates, diag):
    """Keep the immutable candidate order, including duplicate vectors and rounded keys."""
    result = {}
    for role in ("raw", "chosen"):
        x = np.asarray(candidates[diag[role+"_query"]], dtype=float)
        exact = json.dumps(x.tolist(), separators=(",", ":"), allow_nan=False).encode()
        result[role+"_policy_sha"] = hashlib.sha256(exact).hexdigest()
        result[role+"_model_sha"] = hashlib.sha256(model._policy_key(x)).hexdigest()
    return result


# With no outer fantasies, slot_ptr has width zero and every contender is skipped.
# Frozen EC-KG then returns its masked Stage A tie-break (diagnostics must be off).
_fallback = _bind(kg.score_eligible_cascade_kg, _ECKG_OUTER_32=kg._ECKG_OUTER_32[:0])


def _engine(shared, steps):
    def stop(**kwargs):
        raise _TerminalInputs(kwargs)

    def forbidden(*args, **kwargs):
        raise RuntimeError("Verification is a separate stage")

    hooks = dict(build_feasible_aware_shortlist=stop, verify_and_deploy_shortlist=forbidden)
    if shared:
        context, stage_a = None, _fallback

        def pool(problem, model, *args, **kw):
            nonlocal context
            cands, exps = kg.generate_dynamic_candidate_pool(problem, model, *args, **kw)
            context = (model, cands, exps)
            return cands, exps

        def single(pred, *, common_target_screen, **kw):
            if common_target_screen or not context:
                raise ValueError("Unexpected Single branch")
            raw = kg.score_gate_power_vkg(pred, common_target_screen=False, **kw)
            used, diag = select_single(raw, lambda: stage_a(pred, *context, **kw))
            if len(used) != len(context[1]):
                raise ValueError("Single scores and candidates disagree")
            diag.update(_query_ids(context[0], context[1], diag))
            steps.append(diag)
            return used

        hooks.update(generate_dynamic_candidate_pool=pool, score_gate_power_vkg=single)
    return _bind(kg.run_tls_olh_kg, **hooks)


class _TerminalInputs(Exception):
    """Deliberate stop immediately before the frozen final nomination."""


def _settings(arm):
    if arm not in (*c.STRUCTURE, c.OPTIONAL, *c.FALLBACK):
        raise ValueError("Refusing unregistered arm")
    warm, cold = arm == c.FALLBACK[0], arm == c.FALLBACK[1]
    return dict(method_label=arm, n_online_steps=60, n0_init=8, batch_reps=2, pool_size=160,
                model_mode="target_only" if cold else "tempered_sure_release",
                init_mode="balanced_warmstart" if warm else "cold_dct",
                proposal_mode="adaptive_release" if warm else "local_dct_only",
                use_source_basis=not cold, use_source_coef_prior=not cold, use_source_hvd_prior=warm,
                use_empirical_r_perp=True, nomination_mode="cascade_bellman_3slot", gate_mode="auto",
                acquisition_type="gate_power_vkg" if warm or cold else "eligible_cascade_kg")


def search_only(cell, arm, *, roster, prior=None, plan_b=None):
    """One externally authorized, new search. Return terminal inputs, never verify."""
    _guard()
    settings = _settings(arm)
    shared = arm in c.FALLBACK
    c.check_roster(c.FAC if shared else c.META, roster)
    if cell not in roster:
        raise ValueError("Mismatched task or stream")
    if shared:
        c.checked(plan_b.__file__, "c2f062bf24a59c276eda29469d6e1a641214bd60f8bd0da51d8690974a1c01c0")
        c.checked(inspect.getfile(plan_b.SimOptFacilitySizingBenchmark),
                  "40f900f47421a01c941eaea4ea6bbd10c6b222c9f923bcf1908527c6add5fa16")
        exposure = plan_b.SimOptFacilitySizingBenchmark.nominal_exposure.__globals__["compute_generic_blackbox_exposure"]
        c.checked(inspect.getfile(exposure), "e44526a738dad07febf570251fb3fccd0a82d910fe58703d611ee2dde26f0923")
        stream = next(s for s in plan_b.build_roster()
                      if (s["target_idx"], s["rep_seed"]) == (cell.index, cell.rep_seed))
        problem = plan_b._make_problem(stream)
        if (prior is not None or stream["cell_seed"] != cell.seed or
                plan_b._facsize_fingerprint(problem) != cell.fingerprint):
            raise ValueError("Wrong FACSIZE input")
        if arm == c.FALLBACK[0]:
            path = c.ROOT / "paper_artifacts/v2_or_rev10_or_complete_v1/facsize_prior_default.pkl"
            prior = pickle.loads(c.checked(path, c.FAC_PRIOR))
    else:
        for path, digest in c.EXTERNAL.get(cell.family, {}).items():
            c.checked(c.ROOT / path, digest)
        from v2_or.dispatch.campaign_runner import build_family_tasks
        if type(prior) is not BoundPrior:
            raise ValueError("Expected a sealed control prior")
        prior = prior.checked_model(arm, cell.family)
        family = next(f for f in c.manifest()["families"] if f["name"] == cell.family)
        problem = build_family_tasks(family, "target")[cell.index]
    if (problem.task_id != cell.task_id or problem.alpha != .05 or problem.is_gaussian_constraint_noise or
            problem.search_calls or problem.verification_calls or problem.audit_calls):
        raise ValueError("Expected a fresh matching exact-binomial task")
    steps = []
    problem.call_limits = {"search": 136, "verification": 0, "audit": 0}
    try:
        _engine(shared, steps)(problem, prior, seed=cell.seed, **settings)
    except _TerminalInputs as terminal:
        if ((problem.search_calls, problem.verification_calls, problem.audit_calls) != (136, 0, 0)
                or (shared and len(steps) != 60)):
            raise RuntimeError("Search metering mismatch")
        return terminal.args[0], steps
    raise RuntimeError("Search bypassed terminal-input barrier")
