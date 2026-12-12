"""Small synthetic history joins. Never read raw scientific records."""

from dataclasses import replace
import unittest

from . import contract as c
from . import earlier as h


FAC = c.Cell(h.FAC, 0, "facility", 101, 101, 970000, "network")
GRID = c.Cell(h.GRID, 0, "market", 102, 102, 400)
ART = "archive/stages/stage2/items/test.json"


class Index:
    def __init__(self):
        self.results = []

    def check_anchor(self, cell, obj, prob):
        if (obj, prob) != (5., .08):
            raise ValueError("Wrong anchor")

    def check_alias(self, cell, policy):
        if policy == [.9999999999999]:
            raise ValueError("Approximate historical alias")

    def add(self, *args):
        self.results.append(args)


def _policy(x):
    return dict(certified=True, selected_role="chosen", deployed_policy=[x])


def _audit(x, **fields):
    return dict(certified=True, selected_role="chosen", sq_loss=1.234567891234567,
                operating_viol=.03, deployed_viol=.03, verif_viol=x, **fields)


class Earlier(unittest.TestCase):
    def test_projection_rounds_only_for_comparison(self):
        original = dict(runs=[dict(_policy(.123456789012345), objective=1.234567891234567)])
        compact = h._projection(original, 10)
        self.assertNotIn("deployed_policy", compact["runs"][0])
        self.assertEqual(compact["runs"][0]["objective"], 1.234567891234567)
        self.assertEqual(h._projection(original, 13)["runs"][0]["objective"], 1.23456789123)
        self.assertEqual(original["runs"][0]["deployed_policy"], [.123456789012345])

    def test_grid_modes_and_missing_law_objective(self):
        for revision, joint in ((12, "joint_nom_verif_a03"), (13, "joint_aligned_a03")):
            index = Index()
            policies = {"pure_verif_a03": _policy(.1), joint: _policy(.2)}
            audits = {"pure_verif_a03": _audit(.05, task_id=GRID.task_id),
                      joint: _audit(.06, task_id=GRID.task_id)}
            if revision == 12:
                h._join(index, GRID, {"runs": {}}, {"audited_runs": {}, "opsd_drift_audit": audits},
                        ART, revision, drift=policies)
            else:
                h._join(index, GRID, policies, {"modes": audits}, ART, revision)
            self.assertEqual(len(index.results), 4)
            self.assertEqual(index.results[0], (GRID, [.1], "audit", 1.234567891234567, .03, ART))
            self.assertEqual(index.results[3], (GRID, [.2], "verification", None, .06, ART))
        with self.assertRaises(ValueError):
            h._join(Index(), GRID, policies, {"modes": {}}, ART, 13)

    def test_rev10_drift_and_abstention(self):
        index = Index()
        row = dict(_policy(.2), anchor_obj=5., anchor_viol=.08, sq_loss=2.1, operating_viol=.02,
                   deployed_viol=.02, verif_pool_viol=.04)
        h._join(index, GRID, {"runs": {}}, {"audited_runs": {}, "opsd_drift_hardened": row},
                ART, 10, drift=_policy(.2))
        self.assertEqual(index.results[-1], (GRID, [.2], "verification", None, .04, ART))
        no = dict(certified=False, deployed_policy=None)
        h._add(index, GRID, no, dict(no, sq_loss=5., operating_viol=.08), ART, 10)
        self.assertEqual(len(index.results), 2)
        for bad in (dict(row, deployed_policy=[.3]), dict(row, anchor_obj=6.),
                    dict(row, certified=False), dict(row, operating_viol=.5)):
            with self.assertRaises(ValueError):
                h._add(index, GRID, _policy(.2), bad, ART, 10)

    def test_fac_network_and_seed(self):
        first = dict(target_idx=0, task_id=FAC.task_id, rep_seed=101, cell_seed=101, n_fac=18,
                     task_seed=950000, task_fingerprint=FAC.fingerprint)
        last = dict(first, audit_seed=970000)
        h._stream(FAC, first, last, 13, {})
        for revision, candidate in ((12, first), (10, dict(first, task_seed=910000)),
                                    (13, dict(first, task_fingerprint="other"))):
            with self.assertRaises(ValueError):
                h._stream(FAC, candidate, last, revision, {})
        with self.assertRaises(ValueError):
            h._stream(replace(FAC, audit_seed=777), first, last, 13, {})
        run = dict(_policy(.1), task_id=FAC.task_id, seed=FAC.seed, method_name="arm")
        audit = _audit(.03, anchor_obj=5., anchor_viol=.08)
        index = Index()
        h._join(index, FAC, {"runs": {"arm": run}}, {"audited_runs": {"arm": audit}}, ART, 13)
        self.assertEqual(index.results, [(FAC, [.1], "audit", 1.234567891234567, .03, ART)])

    def test_grid_design_guard(self):
        spec = dict(target_eval_seeds=[102], audit_seed_base=400, audit_replications=8000)
        fields = dict(target_idx=0, task_id=GRID.task_id, rep_seed=102, cell_seed=102)
        h._stream(GRID, fields, fields, 13, {h.GRID: spec})
        for change in (dict(audit_replications=2000), dict(audit_seed_base=401), dict(target_eval_seeds=[123])):
            with self.assertRaises(ValueError):
                h._stream(GRID, fields, fields, 13, {h.GRID: dict(spec, **change)})
