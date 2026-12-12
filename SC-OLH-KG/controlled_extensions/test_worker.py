"""Only stubs, fixed policy vectors and synthetic receipts. No task construction."""

from dataclasses import replace
import pickle
from types import SimpleNamespace as Stub
import unittest
from unittest.mock import patch

import numpy as np

from . import contract as c
from . import worker as w


GRID = c.Cell("OPSD_EuroGrid", 0, "grid-stub", 101, 101, 301)
FAC = c.Cell("FACSIZE-Ext", 0, "facility-stub", 102, 102, 302, "stub")
ARM = c.STRUCTURE[0]
POINTS = (np.array([.1, .4]), np.array([.6, .5]), np.array([.3, .9]))
ROLES = ("posterior_primary", "empirical_feasible_incumbent", "conservative_posterior_interior")
ANCHOR = dict(mc_objective_mean=4., mc_violation_prob=.2)


class Journal:
    def __init__(self):
        self.log = []

    def intent(self, kind, n):
        self.log.append(("intent", kind, n))

    def outcome(self, kind, n, completed, attempted):
        self.log.append(("outcome", kind, n, completed, attempted))

    def __call__(self, **delta):
        raise AssertionError("Journaled batches must not also use the legacy fee callback")


def _step(i):
    return dict(raw_max=0., raw_query=0, fallback=True, chosen_query=i,
                raw_policy_sha='0'*64, raw_model_sha='0'*64,
                chosen_policy_sha=str(i)*64, chosen_model_sha=str(i)*64)


def _stub_search(cell, arm, **kwargs):
    # The worker privately binds this name to its metered engine wrapper.
    inputs, _ = _engine(False, [])(Stub(search_calls=0))
    return inputs, ([_step(i % 3) for i in range(60)] if arm in c.FALLBACK else [])


def _engine(*args):
    raise AssertionError("Missing private engine binding")


def _verification(passed, selected, means=(3., 2., 1.)):
    certs = tuple(Stub(slot_index=i, role=ROLES[i], method="exact_binomial", n_samples=(112, 128, 140)[i],
                       delta_allocated=(.5, .3, .2)[i] * .05, critical_k=1, observed_violations=0 if ok else 2,
                       observed_violation_rate=0. if ok else 2 / (112, 128, 140)[i],
                       p_value_or_margin=.001 if ok else .1,
                       sample_mean_obj=means[i], certified=ok) for i, ok in enumerate(passed))
    return Stub(certificates=certs, certified=any(passed), selected_slot=selected, familywise_delta=.05,
                slot_budgets_configured=(112, 128, 140), slot_deltas_configured=(.025, .015, .2 * .05),
                selected_role=ROLES[selected] if selected is not None else "abstained_uncertified",
                verification_calls_used=sum(q.n_samples for q in certs), primary_policy=POINTS[0],
                deployed_policy=POINTS[selected] if selected is not None else None,
                shortlist_roles=ROLES, shortlist_policies=POINTS)


class Wiring(unittest.TestCase):
    def setUp(self):
        self.requests = []
        self.charges = []
        self.anchor = np.array([.7, .2])
        self.verdict = _verification((True, True), 1)
        self.kg = Stub(build_feasible_aware_shortlist=lambda **kw: zip(ROLES, POINTS),
                       verify_and_deploy_shortlist=self.verify_stub)
        self.adapters = Stub(_guard=lambda: None, _bind=w.a._bind, kg=self.kg,
                             search_only=_stub_search, _engine=lambda *args: self.search_stub)
        for name, stub in (("_remote", lambda: None), ("a", self.adapters), ("_problem", self.problem_stub)):
            binding = patch.object(w, name, stub)
            binding.start()
            self.addCleanup(binding.stop)

    def meter(self, **delta):
        self.charges.append(delta)

    def anchor_receipt(self, cell=GRID):
        return dict(ANCHOR, request_key=w.audit_request(cell, self.anchor, "audit")["key"])

    def problem_stub(self, cell, plan_b):
        p = Stub(search_calls=0, verification_calls=0, audit_calls=0, attempted_calls={},
                 domain_heuristic_anchor=lambda: self.anchor)

        def audit(x, *, n_eval, seed, split):
            self.assertFalse(np.array_equal(x, self.anchor) and split == "audit")
            self.requests.append((split, seed, n_eval))
            if cell.family != "OPSD_EuroGrid":
                p.attempted_calls[split] = p.attempted_calls.get(split, 0) + n_eval
            p.audit_calls += n_eval
            return dict(mc_objective_mean=2., mc_violation_prob=.02, audit_split=split,
                        n_audit_samples=n_eval, safety_audit_class="confidently_safe")
        p.audit_ground_truth = audit
        return p

    def search_stub(self, p):
        p.search_calls += 136
        recs = [Stub(x_norm=x, n_reps=n) for x, n in zip(POINTS, (130, 2, 4))]
        return dict(initial_records=recs, candidate_pool=POINTS,
                    nomination_mode="cascade_bellman_3slot", alpha=.05), []

    def verify_stub(self, p, shortlist, *, seed, gate_mode):
        self.assertIn(seed, (GRID.seed + 200007, FAC.seed + 200007))
        self.assertEqual(gate_mode, "auto")
        self.assertEqual(p.call_limits, dict(search=0, verification=380, audit=0))
        p.verification_calls = self.verdict.verification_calls_used
        return self.verdict

    def through_verification(self, cell=GRID, arm=ARM):
        first = w.search(cell, arm, (cell,), None, None, meter=self.meter)
        self.assertEqual(first["fees"]["search"], 136)
        second = w.nominate(cell, arm, pickle.loads(pickle.dumps(first)))
        self.assertEqual(second["counts"], dict(slots=3, guard=True))
        return w.verify(cell, arm, second, None, meter=self.meter)

    def test_only_new_fit(self):
        sentinel = object()
        self.adapters.prior_inputs = lambda arm, family: (Stub(fit=lambda records: records), sentinel)
        self.adapters.bind_fitted = lambda arm, family, model: model
        self.assertIs(w.fit_control(ARM, GRID.family, meter=self.meter), sentinel)
        self.assertEqual(self.charges, [])
        for arm in (c.OPTIONAL, c.REFERENCES[0], c.FALLBACK[0]):
            with self.assertRaises(ValueError):
                w.fit_control(arm, GRID.family)

    def test_grid_guard_and_cached_audit(self):
        self.anchor = POINTS[0]
        out = self.through_verification()
        self.assertEqual(out["counts"], dict(verification=240, certified=True, selected=1, passed=(True, True)))
        cache = {}

        def resolve(req, compute):
            if req["key"] in cache:
                return cache[req["key"]], True
            cache[req["key"]] = compute()
            return cache[req["key"]], False

        report = w.truth(GRID, ARM, out, None, anchor=self.anchor_receipt(), resolve=resolve, meter=self.meter)
        self.assertEqual(report["counts"], dict(operating=16000, law=8000))
        self.assertEqual(report["steps"], [])
        self.assertEqual(report["fees"]["operating"], 8000)
        self.assertEqual(report["requests"][0]["source"], "anchor")
        self.assertEqual(self.requests, [("audit", 301, 8000), ("verification", 500310, 8000)])
        cached = w.truth(GRID, ARM, out, None, anchor=self.anchor_receipt(), resolve=resolve, meter=self.meter)
        self.assertEqual(sum(cached["fees"].values()), 0)
        self.assertEqual(report["counts"], cached["counts"])
        self.assertEqual(self.charges, [dict(search=136), dict(verification=240), dict(operating=8000),
                                        dict(law=8000)])

    def test_abstention_reuses_anchor(self):
        self.verdict = _verification((False, False, False), None)
        out = self.through_verification()
        result = w.truth(GRID, ARM, out, None, anchor=self.anchor_receipt(), resolve=lambda r, f: (f(), False))
        self.assertEqual(result["counts"], dict(operating=8000, law=0))
        self.assertEqual(result["status_quo_loss"], 4.)
        self.assertEqual(result["operating_viol_prob"], .2)
        self.assertIsNone(result["deployed_audit"])
        self.assertEqual(self.requests, [("audit", 301, 8000)])

    def test_near_anchor_costs_a_distinct_operating_audit(self):
        self.anchor = POINTS[0]+1e-11
        self.verdict = _verification((False, False, False), None)
        out = self.through_verification()
        result = w.truth(GRID, ARM, out, None, anchor=self.anchor_receipt(), resolve=lambda r, f: (f(), False))
        req, = result["requests"]
        self.assertEqual(req["source"], "new")
        self.assertNotEqual(req["key"], out["request_keys"]["anchor"])
        self.assertEqual(req["evaluated_key"], out["request_keys"]["primary"])
        self.assertEqual(result["fees"]["operating"], 8000)
        self.assertEqual(result["status_quo_loss"], ANCHOR["mc_objective_mean"])

    def test_near_primary_winner_charged_exact_operating_and_law(self):
        midpoint = np.array([.400005, .4000005])
        points = (midpoint-2e-11, midpoint+2e-11, POINTS[2])
        self.assertTrue(np.allclose(points[0], points[1], atol=1e-10, rtol=0.))
        for places in (5, 6):
            self.assertFalse(np.array_equal(np.round(points[0], places), np.round(points[1], places)))
        self.verdict.shortlist_policies = points
        self.verdict.primary_policy, self.verdict.deployed_policy = points[:2]
        with patch(__name__+".POINTS", points):
            out = self.through_verification()
        result = w.truth(GRID, ARM, out, None, anchor=self.anchor_receipt(), resolve=lambda r, f: (f(), False))
        expected = [out["request_keys"][r] for r in ("primary", "deployed", "law")]
        self.assertEqual(len(set(expected)), 3)
        self.assertEqual([r["key"] for r in result["requests"]], expected)
        self.assertEqual([r["evaluated_key"] for r in result["requests"]], expected)
        self.assertEqual([r["policy"] for r in result["requests"][1:]], [points[1].tolist()]*2)
        self.assertEqual(result["fees"], dict(search=0, verification=0, operating=16000, law=8000))

    def test_anchor_and_verified_policy_drift_rejected_before_draw(self):
        out = self.through_verification()
        refuse = lambda *_: self.fail("audit dispatched on mismatched identity")
        with self.assertRaisesRegex(ValueError, "Anchor audit identity"):
            w.truth(GRID, ARM, out, None, anchor=dict(self.anchor_receipt(), request_key="0"*64), resolve=refuse)
        out["request_keys"]["primary"] = "1"*64
        with self.assertRaisesRegex(ValueError, "differs from verification"):
            w.truth(GRID, ARM, out, None, anchor=self.anchor_receipt(), resolve=refuse)
        self.assertEqual(self.requests, [])

    def test_fac_tie_reuses_primary(self):
        self.verdict = _verification((True, True), 0, means=(2., 2., 9.))
        arm = c.FALLBACK[1]
        out = self.through_verification(FAC, arm)
        report = w.truth(FAC, arm, out, None, anchor=self.anchor_receipt(FAC), resolve=lambda r, f: (f(), False))
        self.assertIs(report["primary_audit"], report["deployed_audit"])
        self.assertEqual(report["steps"], [_step(i % 3) for i in range(60)])
        self.assertEqual(self.requests, [("audit", 302, 2000)])
        self.assertEqual(report["counts"], dict(operating=2000, law=0))

    def test_refuse_wrong_winner_and_invalid_guard_prefix(self):
        for verdict in (_verification((True, True), 0), _verification((True,), 0)):
            self.verdict = verdict
            with self.assertRaises(ValueError):
                self.through_verification()

    def test_refuse_unevaluated_and_stale_parent(self):
        out = w.search(GRID, ARM, (GRID,), None, None)
        with self.assertRaises(ValueError):
            w.nominate(GRID, ARM, dict(out, stage="verification"))
        with self.assertRaises(ValueError):
            w.nominate(GRID, ARM, dict(out, steps=[{}]))
        self.kg.build_feasible_aware_shortlist = lambda **kw: [(ROLES[0], self.anchor)]
        with self.assertRaises(ValueError):
            w.nominate(GRID, ARM, out)

    def test_cache_identity_and_wrong_split(self):
        req = w.audit_request(GRID, POINTS[0], "audit")
        other = replace(GRID, rep_seed=230, seed=230)
        self.assertEqual(req, w.audit_request(other, POINTS[0].tolist(), "audit"))
        self.assertNotEqual(req["key"], w.audit_request(GRID, POINTS[0] + 1e-11, "audit")["key"])
        self.assertNotEqual(req["key"], w.audit_request(GRID, POINTS[0], "verification")["key"])
        with self.assertRaises(ValueError):
            w.audit_request(FAC, POINTS[0], "verification")
        out = self.through_verification()
        for bad in (dict(ANCHOR, audit_split="verification"), dict(ANCHOR, n_audit_samples=1)):
            with self.assertRaises(ValueError):
                w.truth(GRID, ARM, out, None, anchor=self.anchor_receipt(), resolve=lambda r, f: (bad, True))
        missing = dict(mc_objective_mean=None, mc_violation_prob=.018, objective_not_retained=True)
        law = w.audit_request(GRID, POINTS[1], "verification")
        self.assertEqual(w._validated_audit(missing, law, cache_hit=True), missing)
        for request, hit, flagged in ((law, False, True), (req, True, True), (law, True, False)):
            with self.assertRaises(ValueError):
                w._validated_audit(dict(missing, objective_not_retained=flagged), request, cache_hit=hit)
        result = w.truth(GRID, ARM, out, None, anchor=self.anchor_receipt(),
                         resolve=lambda r, f: (missing if r["split"] == "verification" else ANCHOR, True))
        self.assertEqual(result["verif_law_mc_viol_prob"], .018)
        self.assertEqual(sum(result["fees"].values()), 0)

    def test_failed_attempt_counts_completed_calls(self):
        def broken(p):
            p.search_calls = 18
            raise OSError("simulated storage failure")
        self.adapters._engine = lambda *args: broken
        with self.assertRaises(OSError):
            w.search(GRID, ARM, (GRID,), None, None, meter=self.meter)
        self.assertEqual(self.charges, [dict(search=18)])

    def test_failed_verification_charges_completed_prefix(self):
        def interrupted(p, shortlist, **kwargs):
            p.verification_calls = 112
            raise OSError("synthetic second-slot failure")
        self.kg.verify_and_deploy_shortlist = interrupted
        with self.assertRaises(OSError):
            self.through_verification()
        self.assertEqual(self.charges[-1], dict(verification=112))

    def test_wrong_level_and_unearned_cache_credit(self):
        self.verdict.certificates[1].delta_allocated = .025
        with self.assertRaises(ValueError):
            self.through_verification()
        self.verdict = _verification((True, True), 1)
        out = self.through_verification()
        with self.assertRaises(ValueError):
            w.truth(GRID, ARM, out, None, anchor=self.anchor_receipt(), resolve=lambda r, f: (ANCHOR, False))
        self.assertEqual(self.requests, [])

    def test_refuse_repeated_cache_miss(self):
        out = self.through_verification()
        with self.assertRaises(RuntimeError):
            w.truth(GRID, ARM, out, None, anchor=self.anchor_receipt(), resolve=lambda r, f: (f(), f()), meter=self.meter)
        self.assertEqual(self.requests, [("audit", 301, 8000)])
        self.assertEqual(self.charges[-1], dict(operating=8000))

    def test_journal_failed_search_batch_and_argument_identity(self):
        journal = Journal()
        p = self.problem_stub(FAC, None)
        rng = object()

        def batch(x, n, supplied_rng, *, split):
            self.assertEqual(journal.log[-1], ("intent", "search", 2))
            self.assertIs(x, POINTS[0])
            self.assertIs(supplied_rng, rng)
            p.attempted_calls[split] = p.attempted_calls.get(split, 0) + n
            if p.search_calls:
                raise OSError("second batch failed after counter advance")
            p.search_calls += n
            return x

        def run(view):
            for _ in range(2):
                self.assertIs(view.simulate_replications(POINTS[0], 2, rng, split="search"), POINTS[0])

        def handoff(cell, arm, **kwargs):
            return _engine(False, [])(p)

        p.simulate_replications = batch
        self.adapters._engine = lambda *args: run
        self.adapters.search_only = handoff
        with self.assertRaises(OSError):
            w.search(GRID, ARM, (GRID,), None, None, meter=journal)
        self.assertIs(p.simulate_replications, batch)
        self.assertEqual(journal.log, [("intent", "search", 2), ("outcome", "search", 2, 2, 2),
                                       ("intent", "search", 2), ("outcome", "search", 2, 0, 2)])

    def test_journal_individual_verification_slots(self):
        journal = Journal()
        p = self.problem_stub(GRID, None)
        def batch(x, n, rng, *, split):
            p.attempted_calls[split] = p.attempted_calls.get(split, 0) + n
            p.verification_calls += n
        def verify(view, nominees, **kwargs):
            for i, n in enumerate((112, 128)):
                view.simulate_replications(nominees[i][1], n, None, split="verification")
            return self.verdict
        p.simulate_replications = batch
        self.kg.verify_and_deploy_shortlist = verify
        nomination = w.nominate(GRID, ARM, w.search(GRID, ARM, (GRID,), None, None))
        with patch.object(w, "_problem", return_value=p):
            packet = w.verify(GRID, ARM, nomination, None, meter=journal)
        self.assertEqual(packet["fees"]["verification"], 240)
        self.assertEqual(journal.log, [
            ("intent", "verification", 112), ("outcome", "verification", 112, 112, 112),
            ("intent", "verification", 128), ("outcome", "verification", 128, 128, 128)])

    def test_journal_sealed_grid_failure_leaves_law_block_unresolved(self):
        journal = Journal()
        self.anchor = POINTS[0]
        out = self.through_verification()
        p = self.problem_stub(GRID, None)
        operating = p.audit_ground_truth
        def audit(x, **kwargs):
            if kwargs["split"] == "verification":
                raise OSError("interrupted before sealed Grid commits its block")
            return operating(x, **kwargs)
        p.audit_ground_truth = audit
        with patch.object(w, "_problem", return_value=p), self.assertRaises(OSError):
            w.truth(GRID, ARM, out, None, anchor=self.anchor_receipt(), resolve=lambda req, f: (f(), False), meter=journal)
        self.assertEqual(journal.log, [
            ("intent", "operating", 8000), ("outcome", "operating", 8000, 8000, 8000),
            ("intent", "law", 8000), ("outcome", "law", 8000, 0, 8000)])

    def test_journal_cache_hit_and_failed_operating_block(self):
        journal = Journal()
        arm = c.FALLBACK[0]
        out = self.through_verification(FAC, arm)
        p = self.problem_stub(FAC, None)
        def audit(x, *, n_eval, split, **kwargs):
            p.attempted_calls[split] = n_eval
            raise RuntimeError("failed operating audit")
        p.audit_ground_truth = audit
        def resolve(request, compute):
            if request["policy"] == POINTS[0].tolist():
                return ANCHOR, True
            return compute(), False
        with patch.object(w, "_problem", return_value=p), self.assertRaisesRegex(RuntimeError, "failed operating"):
            w.truth(FAC, arm, out, None, anchor=self.anchor_receipt(FAC), resolve=resolve, meter=journal)
        self.assertEqual(journal.log, [
            ("intent", "operating", 2000), ("outcome", "operating", 2000, 0, 2000)])

    def test_no_draw_before_persisted_intent(self):
        journal = Journal()
        p = self.problem_stub(FAC, None)
        def rejected(*args):
            raise OSError("journal unavailable")
        journal.intent = rejected
        with self.assertRaises(OSError):
            w._request(p, journal, "search", 2, lambda: self.fail("draw before journal intent"))
        self.assertEqual(journal.log, [])
