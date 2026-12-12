"""One sealed scientific operation per call. No CLI, dispatch or persistent writes.

The execution layer owns authorization, immutable artifact hashes, prior reuse,
stage barriers, cache locking and the append-only attempt ledger. Only pass
validated parents. Each paid block has a write-ahead intent and an outcome
from the physical counters. Receipt counts also cover verified cache hits.
"""

import hashlib
import inspect
import json
import math

import numpy as np

from . import adapters as a
from . import contract as c
from . import stages


def _remote():
    from .execution import _scheduled
    _scheduled()


def _check(cell, arm, previous=None, stage=None):
    _remote()
    a._guard()
    arms = c.FALLBACK if cell.family == "FACSIZE-Ext" else c.STRUCTURE
    if arm not in arms or cell.seed != cell.rep_seed + 10_007 * cell.index or cell.index < 0:
        raise ValueError("Invalid main-plan stream")
    if stage and (previous["stage"], previous["cell"], previous["arm"]) != (stage, cell, arm):
        raise ValueError("Wrong parent stage, task or control")


def step_changes(row):
    """Distinguish candidate order, exact normalized policy and model grouping."""
    index, policy, model = (row[f"raw_{field}"] != row[f"chosen_{field}"]
                            for field in ("query", "policy_sha", "model_sha"))
    if (not math.isfinite(row["raw_max"]) or row["fallback"] is not (row["raw_max"] <= 1e-14)
            or any(type(row[k]) is not int or not 0 <= row[k] < 160 for k in ("raw_query", "chosen_query"))
            or any(not stages.SHA.fullmatch(row[f"{role}_{field}_sha"])
                   for role in ("raw", "chosen") for field in ("policy", "model"))
            or (index and not row["fallback"]) or (policy and not index) or (model and not policy)):
        raise ValueError("Inconsistent Single fallback telemetry")
    return index, policy, model


def _packet(cell, arm, stage, counts, previous=None, physical=None, **fields):
    # Check the draw and stopping rules here. The executor fills the actual
    # parent and output digests only after serializing the complete artifact.
    def draft(name, values):
        return stages.Receipt(arm, cell, name, "", "", "pending", **values)
    last = draft(previous["stage"], previous["counts"]) if previous else None
    stages._counts(draft(stage, counts), last)
    steps = previous["steps"] if previous is not None else fields.pop("steps")
    if type(steps) is not list or len(steps) != (60 if arm in c.FALLBACK else 0):
        raise ValueError("Incomplete or unexpected Single fallback trace")
    for row in steps:
        step_changes(row)
    fees = physical if physical is not None else counts
    billed = {k: fees.get(k, 0) for k in ("search", "verification", "operating", "law")}
    return dict(cell=cell, arm=arm, stage=stage, counts=counts, fees=billed, steps=steps, **fields)


def _journal(meter):
    intent = callable(getattr(meter, "intent", None))
    if intent != callable(getattr(meter, "outcome", None)):
        raise TypeError("Both intent and outcome are required")
    return intent


def _request(problem, meter, kind, n, invoke, *, grid_audit=False):
    """One physical request. Incomplete attempts are not confirmed draws."""
    split = "audit" if kind in ("operating", "law") else kind
    field = split + "_calls"
    before = getattr(problem, field)
    previous = 0 if grid_audit else problem.attempted_calls.get(split, 0)
    n = int(n)
    meter.intent(kind, n)
    try:
        return invoke()
    finally:
        completed = int(getattr(problem, field) - before)
        # Sealed Grid bypasses simulate_replications during audits. It commits
        # audit_calls only at the end, so a failure leaves the block unresolved.
        attempted = n if grid_audit else int(problem.attempted_calls.get(split, 0) - previous)
        meter.outcome(kind, n, completed, attempted)


class _Batches:
    """Forward unchanged arguments to the original problem without patching it."""

    def __init__(self, problem, meter, kind):
        self.problem, self.meter, self.kind = problem, meter, kind

    def __getattr__(self, name):
        return getattr(self.problem, name)

    def simulate_replications(self, x_norm, reps, rng, *, split="search"):
        if split != self.kind:
            raise ValueError("Unexpected simulation split")
        return _request(self.problem, self.meter, split, reps,
                        lambda: self.problem.simulate_replications(x_norm, reps, rng, split=split))


def _online(problem, meter, kind, fn, *args, **kwargs):
    if _journal(meter):
        return fn(_Batches(problem, meter, kind), *args, **kwargs)
    # Compatibility for simple counter callbacks. Do not charge twice.
    try:
        return fn(problem, *args, **kwargs)
    finally:
        draws = int(getattr(problem, kind + "_calls"))
        if meter is not None and draws:
            meter(**{kind: draws})


def fit_control(arm, family, *, meter=None):
    """For a verified missing fit only. This stage has zero simulation cost."""
    if arm not in c.STRUCTURE or family not in c.ARCHIVES:
        raise ValueError("Not a main-plan structural control")
    _remote()
    template, records = a.prior_inputs(arm, family)
    return a.bind_fitted(arm, family, template.fit(records))


def search(cell, arm, roster, prior, plan_b, *, meter=None):
    _check(cell, arm)

    def metered_engine(shared, steps):
        engine = a._engine(shared, steps)

        def run(problem, *args, **kwargs):
            return _online(problem, meter, "search", engine, *args, **kwargs)
        return run

    isolated = a._bind(a.search_only, _engine=metered_engine)
    inputs, steps = isolated(cell, arm, roster=roster, prior=prior, plan_b=plan_b)
    return _packet(cell, arm, "search", dict(search=136), inputs=inputs, steps=steps)


def _policy(policy):
    x = np.asarray(policy, dtype=float)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all() or np.any((x < 0.) | (x > 1.)):
        raise ValueError("Invalid normalized policy")
    return x


def _nomination_counts(shortlist):
    roles = [r for r, _ in shortlist]
    keys = {np.round(_policy(x), 5).tobytes() for _, x in shortlist}
    incumbents = {"empirical_feasible_incumbent", "safe_initial_incumbent"}
    guard = len(roles) >= 2 and roles[1] in incumbents
    if (not 1 <= len(roles) <= 3 or len(keys) != len(roles) or roles[0] != "posterior_primary"
            or any(r != "conservative_posterior_interior" for r in roles[2 if guard else 1:])):
        raise ValueError("Invalid ordered shortlist")
    return dict(slots=len(roles), guard=guard)


def nominate(cell, arm, search_output):
    _check(cell, arm, search_output, "search")
    inputs = search_output["inputs"]
    pool, records = inputs["candidate_pool"], inputs["initial_records"]
    if (inputs["nomination_mode"] != "cascade_bellman_3slot" or inputs["alpha"] != .05
            or search_output["counts"] != {"search": 136} or not records
            or sum(r.n_reps for r in records) != 136 or len(pool) != len(records)
            or any(not np.array_equal(_policy(x), r.x_norm) for x, r in zip(pool, records))):
        raise ValueError("Search pool does not match evaluated records")
    shortlist = tuple(a.kg.build_feasible_aware_shortlist(**inputs))
    if any(not any(np.array_equal(x, y) for y in pool) for _, x in shortlist):
        raise ValueError("Unevaluated nominee")
    return _packet(cell, arm, "terminal", _nomination_counts(shortlist), search_output,
                   shortlist=shortlist)


def _problem(cell, plan_b):
    """Use the same pinned factories as adapters.search_only, with fresh counters."""
    if cell.family == "FACSIZE-Ext":
        c.checked(plan_b.__file__, "c2f062bf24a59c276eda29469d6e1a641214bd60f8bd0da51d8690974a1c01c0")
        cls = plan_b.SimOptFacilitySizingBenchmark
        c.checked(inspect.getfile(cls), "40f900f47421a01c941eaea4ea6bbd10c6b222c9f923bcf1908527c6add5fa16")
        exposure = cls.nominal_exposure.__globals__["compute_generic_blackbox_exposure"]
        c.checked(inspect.getfile(exposure), "e44526a738dad07febf570251fb3fccd0a82d910fe58703d611ee2dde26f0923")
        stream = next(s for s in plan_b.build_roster()
                      if (s["target_idx"], s["rep_seed"]) == (cell.index, cell.rep_seed))
        problem = plan_b._make_problem(stream)
        if ((stream["cell_seed"], stream["audit_seed"]) != (cell.seed, cell.audit_seed)
                or plan_b._facsize_fingerprint(problem) != cell.fingerprint):
            raise ValueError("FACSIZE stream mismatch")
    else:
        for path, digest in c.EXTERNAL.get(cell.family, {}).items():
            c.checked(c.ROOT / path, digest)
        from v2_or.dispatch.campaign_runner import build_family_tasks
        family = next(f for f in c.manifest()["families"] if f["name"] == cell.family)
        if (cell.rep_seed not in family["target_eval_seeds"]
                or cell.audit_seed != family["audit_seed_base"] + 997 * cell.index):
            raise ValueError("Wrong seed")
        problem = build_family_tasks(family, "target")[cell.index]
    if (problem.task_id != cell.task_id or problem.alpha != .05 or problem.is_gaussian_constraint_noise
            or problem.search_calls or problem.verification_calls or problem.audit_calls):
        raise ValueError("Expected a fresh matching exact-binomial task")
    return problem


def _decision(receipt, shortlist):
    slots = len(shortlist)
    fractions = {1: (1.,), 2: (.625, .375), 3: (.50, .30, .20)}[slots]
    certs = receipt.certificates
    if (not 1 <= len(certs) <= slots or receipt.familywise_delta != .05
            or receipt.slot_budgets_configured != (112, 128, 140)[:slots]
            or receipt.slot_deltas_configured != tuple(f * .05 for f in fractions)
            or tuple(receipt.shortlist_roles) != tuple(r for r, _ in shortlist)
            or len(receipt.shortlist_policies) != slots
            or any(not np.array_equal(x, y) for (_, x), y in zip(shortlist, receipt.shortlist_policies))
            or not np.array_equal(receipt.primary_policy, shortlist[0][1])):
        raise ValueError("Wrong primary, level or certificate count")
    for i, cert in enumerate(certs):
        if (cert.slot_index != i or cert.role != shortlist[i][0] or cert.method != "exact_binomial"
                or cert.n_samples != (112, 128, 140)[i] or cert.delta_allocated != fractions[i] * .05
                or cert.critical_k != 1 or not 0 <= cert.observed_violations <= cert.n_samples
                or cert.certified != (cert.observed_violations <= 1)
                or not 0. <= cert.p_value_or_margin <= 1.
                or cert.certified != (cert.p_value_or_margin <= cert.delta_allocated)
                or cert.observed_violation_rate != cert.observed_violations / cert.n_samples
                or not math.isfinite(cert.sample_mean_obj)):
            raise ValueError("Wrong slot certificate")
    winners = [i for i, cert in enumerate(certs) if cert.certified]
    # If both guarded slots pass, lower sample cost wins with primary first on ties.
    chosen = min(winners, key=lambda i: certs[i].sample_mean_obj, default=None)
    if (receipt.selected_slot != chosen or receipt.certified != bool(winners)
            or (chosen is None) != (receipt.deployed_policy is None)
            or (chosen is not None and (not np.array_equal(receipt.deployed_policy, shortlist[chosen][1])
                                        or receipt.selected_role != shortlist[chosen][0]))):
        raise ValueError("Inconsistent certification or tie-break")
    return dict(verification=int(receipt.verification_calls_used), certified=bool(winners),
                selected=chosen, passed=tuple(bool(cert.certified) for cert in certs))


def verify(cell, arm, nomination, plan_b, *, meter=None):
    _check(cell, arm, nomination, "terminal")
    shortlist = nomination["shortlist"]
    if nomination["counts"] != _nomination_counts(shortlist):
        raise ValueError("Shortlist changed before verification")
    problem = _problem(cell, plan_b)
    problem.call_limits = {"search": 0, "verification": 380, "audit": 0}
    receipt = _online(problem, meter, "verification", a.kg.verify_and_deploy_shortlist,
                      shortlist, seed=cell.seed + 200_007, gate_mode="auto")
    counts = _decision(receipt, shortlist)
    if (problem.search_calls, problem.verification_calls, problem.audit_calls) != (0, counts["verification"], 0):
        raise ValueError("Physical verification meter mismatch")
    anchor = _policy(problem.domain_heuristic_anchor()).tolist()
    return _packet(cell, arm, "verification", counts, nomination, receipt=receipt,
                   anchor_policy=anchor, request_keys=_request_keys(cell, receipt, anchor))


def audit_request(cell, policy, split):
    """Identity of an audit draw block, shared across arms and optimizer seeds."""
    grid = cell.family == "OPSD_EuroGrid"
    if split != "audit" and not (grid and split == "verification"):
        raise ValueError("Unexpected audit distribution")
    body = dict(family=cell.family, index=cell.index, task_id=cell.task_id,
                fingerprint=cell.fingerprint, policy=_policy(policy).tolist(), split=split,
                n_eval=8000 if grid else 2000,
                seed=cell.audit_seed + (500_009 if split == "verification" else 0))
    encoded = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return dict(body, key=hashlib.sha256(encoded).hexdigest())


def _request_keys(cell, receipt, anchor):
    """Seal requests from actual nomination vectors before any truth is read."""
    def key(x, split="audit"):
        return audit_request(cell, x, split)["key"]

    keys = {"anchor": key(anchor), "primary": key(receipt.shortlist_policies[0])}
    if key(receipt.primary_policy) != keys["primary"]:
        raise ValueError("Wrong primary audit policy")
    if receipt.certified:
        chosen = receipt.shortlist_policies[receipt.selected_slot]
        keys["deployed"] = key(chosen)
        if key(receipt.deployed_policy) != keys["deployed"]:
            raise ValueError("Wrong deployment audit policy")
        if cell.family == "OPSD_EuroGrid":
            keys["law"] = key(chosen, "verification")
    return keys


def verified_keys(cell, arm, verification):
    """Independently recheck the sealed verification payload at truth and reduction."""
    receipt = verification["receipt"]
    shortlist = tuple(zip(receipt.shortlist_roles, receipt.shortlist_policies, strict=True))
    if ((verification["stage"], verification["cell"], verification["arm"]) != ("verification", cell, arm)
            or verification["counts"] != _decision(receipt, shortlist)):
        raise ValueError("Verification handoff mismatch")
    stages._counts(stages.Receipt(arm, cell, "verification", "", "", "pending", **verification["counts"]),
                   stages.Receipt(arm, cell, "terminal", "", "", "pending", **_nomination_counts(shortlist)))
    keys = _request_keys(cell, receipt, verification["anchor_policy"])
    if keys != verification["request_keys"]:
        raise ValueError("Audit identity differs from verification")
    return keys


def _validated_audit(value, request, *, cache_hit=False):
    objective = value["mc_objective_mean"]
    omitted = (cache_hit and request["split"] == "verification"
               and value.get("objective_not_retained") is True and objective is None)
    if (value.get("n_audit_samples", request["n_eval"]) != request["n_eval"]
            or value.get("audit_split", request["split"]) != request["split"]
            or (not omitted and (objective is None or not math.isfinite(objective)))
            or not 0 <= value["mc_violation_prob"] <= 1):
        raise ValueError("Invalid audit or distribution")
    return dict(value)


def truth(cell, arm, verification, plan_b, *, anchor, resolve, meter=None):
    """Resolve a sealed anchor and up to three audits, after the global barrier.

    resolve(request, compute) returns (verified audit, cache_hit). The resolver
    must enforce request identity and acquire a unique claim before compute().
    No callback is made for the known operating anchor.
    """
    _check(cell, arm, verification, "verification")
    receipt = verification["receipt"]
    keys = verified_keys(cell, arm, verification)
    problem = _problem(cell, plan_b)
    x0 = problem.domain_heuristic_anchor()
    req0 = audit_request(cell, x0, "audit")
    if not (req0["key"] == keys["anchor"] == anchor.get("request_key")):
        raise ValueError("Anchor audit identity mismatch")
    anchor = _validated_audit(anchor, req0)
    n = req0["n_eval"]
    counts = dict(operating=n if receipt.selected_slot in (None, 0) else 2*n,
                  law=n if cell.family == "OPSD_EuroGrid" and receipt.certified else 0)
    problem.call_limits = dict(search=0, verification=0, audit=sum(counts.values()))
    physical = dict(operating=0, law=0)
    requests = []

    def audit(role, x, split="audit"):
        req = audit_request(cell, x, split)
        bucket = "operating" if split == "audit" else "law"
        expected = keys[role if split == "audit" else "law"]
        if req["key"] != expected:
            raise ValueError("Requested audit differs from verification")
        if req["key"] == req0["key"]:
            requests.append(dict(req, role=role, cache_hit=True, source="anchor",
                                 evaluated_key=anchor["request_key"]))
            return anchor
        used = False
        evaluated_key = None

        def compute():
            nonlocal used
            if used or physical[bucket] + n > counts[bucket]:
                raise RuntimeError("Repeated or excess audit")
            used = True
            # Sealed Grid increments audit_calls for both distributions.
            before = problem.audit_calls
            journal = _journal(meter)

            def invoke():
                nonlocal evaluated_key
                evaluated_key = audit_request(cell, x, split)["key"]
                if evaluated_key != expected:
                    raise ValueError("Policy changed before audit")
                return problem.audit_ground_truth(x, n_eval=n, seed=req["seed"], split=split)

            try:
                result = (_request(problem, meter, bucket, n, invoke, grid_audit=cell.family == "OPSD_EuroGrid")
                          if journal else invoke())
            finally:
                delta = problem.audit_calls - before
                physical[bucket] += delta
                if not journal and meter is not None and delta:
                    meter(**{bucket: int(delta)})
            if delta != n:
                raise ValueError("Wrong physical audit count")
            return _validated_audit(result, req)

        submitted = dict(req, policy=req["policy"].copy())
        value, hit = resolve(submitted, compute)
        if submitted != req or audit_request(cell, x, split)["key"] != expected:
            raise ValueError("Audit request changed during resolution")
        if type(hit) is not bool or hit == used:
            raise ValueError("Contradictory audit reuse")
        # On cache hits the resolver verifies the persisted request against
        # submitted and binds its digest to the execution receipt.
        requests.append(dict(req, role=role, cache_hit=hit, source="cache" if hit else "new",
                             evaluated_key=submitted["key"] if hit else evaluated_key))
        return _validated_audit(value, req, cache_hit=hit)

    primary = audit("primary", receipt.primary_policy)
    deployed = law = None
    if receipt.certified:
        if keys["deployed"] == keys["primary"]:
            deployed = primary
        else:
            deployed = audit("deployed", receipt.deployed_policy)
        if counts["law"]:
            law = audit("deployed", receipt.deployed_policy, "verification")
    if (problem.search_calls, problem.verification_calls, problem.audit_calls) != (0, 0, sum(physical.values())):
        raise ValueError("Physical audit meter mismatch")
    operating = deployed if deployed is not None else anchor
    return _packet(
        cell, arm, "truth", counts, verification, physical=physical, requests=requests,
        anchor_audit=anchor, primary_audit=primary, deployed_audit=deployed, verification_law_audit=law,
        status_quo_loss=operating["mc_objective_mean"], operating_viol_prob=operating["mc_violation_prob"],
        certified=receipt.certified, selected_slot=receipt.selected_slot, selected_role=receipt.selected_role,
        safety_audit_class=(deployed.get("safety_audit_class") if deployed else "abstained_not_deployed"),
        deployed_mc_viol_prob=deployed["mc_violation_prob"] if deployed else None,
        verif_law_mc_viol_prob=law["mc_violation_prob"] if law else None,
        primary_slot0_mc_obj=primary["mc_objective_mean"], anchor_mc_obj=anchor["mc_objective_mean"],
        certified_deployed_mc_obj=deployed["mc_objective_mean"] if deployed else None,
        anchor_mc_viol_prob=anchor["mc_violation_prob"])
