# Post-Verification Protocol Amendment V1 (`TRUTH_AMENDMENT_V1`)

**Status**: Frozen prior to any Stage-5 (`truth`) simulation draw on `paper_artifacts/v2_or_controlled_ab_v1/`
**Scope**: Supplemental controlled study (`784` new streams + `708` historical streams = `1,492` streams) accompanying Paper 1 (*Certification-Aligned Search for Chance-Constrained Simulation Optimization*, *Operations Research*).
**Original Boundary Modified**: `RUNBOOK.md` (lines 54, 74) and `controlled_extensions/historical.py:600` originally prohibited re-evaluating any truth-audit key matching a single-source historical record marked `quarantined=True`. This amendment explicitly documents and constrains a bounded, prospectively gated supplemental resolution without modifying any of the 57 frozen release modules (`RELEASE.sha256`) or any completed stage artifact.

---

## 1. Immutable Pinned Campaign Bindings

The Stage-5 execution controller and `controlled_extensions/truth_unblocked.py` enforce the exact pinned campaign identity across pre-import deployment, store opening, preflight (`describe`), execution (`run`), sealing (`seal`), and analysis (`analyze`): `TruthStore.__init__` pins `RELEASE`, `run_sha`, `verification_seal`, `historical_index_sha`, and `audit_index_sha` (`truth_sha`) on every CLI command; `describe`, `seal`, and `analyze` additionally re-verify the full 57-file `RELEASE.sha256` manifest, stage-seal chain, and amended inventory (`_live()` also runs on `describe`, `run`, `seal`, and `analyze` to require original `run/truth` and `run/audits` to exist as empty non-symlink directories); the pre-import cluster launcher independently checks `RELEASE.sha256` and `truth_unblocked.py` SHA-256 on every participating node before Python import; and `test_truth_unblocked.py` pins `controlled_evidence/provenance.json` against `QUARANTINED_PROFILE`:

| Artifact | Pinned SHA-256 |
|---|---|
| `controlled_extensions/RELEASE.sha256` (57 files, untouched) | `e6bdf33701b97d43c9604bd2f6dcca7ed0d3f36ee9558836efd1cabe87760c41` |
| `v2_or` execution snapshot (`SEALED`) | `fe8df9098424907147128161afda75d752cc0a8ab47e4357251f05da6206462b` |
| Campaign `run/manifest.json` (`run_sha`) | `b57e5607ced8134b421607c9fe65cf1ea1e5feac7def0273ccb4ff5301ce304a` |
| Stage 1 `source_fit` seal (16/16 models, 9 reused, 7 new fits, 0 calls) | `b69f203907ea71c3b24cc11d1d5c39437bd9364eeaf843ea2deab5d27b95179b` |
| Stage 2 `search` seal (784/784 streams, 106,624 calls) | `5b32611fa800212f8e5088074b1977ace992da704b7a20d522ae7d750bb51be8` |
| Stage 3 `terminal` seal (784/784 nominations, 0 calls) | `7bb8fa0af05997890ad0ff04e8bc7c82d2c9da634e5582d319d4936bc445e974` |
| Stage 4 `verification` seal (784/784 streams, 194,304 calls -> 727 certified, 57 abstained) | `cf2f1e6664ee707f1977b11d8601db6c639b1fe93cb183a6998623067f73b2ce` |
| `history/historical.json` (`historical_index_sha`) | `8f64f93938ceed8887b1b7618ee6d2ba551320c3ec4ec5b050362e3eb43c3f7f` |
| `history/audit-index.json` (`truth_sha`) | `488362569e65a3b7c849c92718ca16adc669a9f2a316f6542a08f0c573c75e11` |
| `controlled_evidence/provenance.json` | `f1540a7a4d79966561bfcb96330c380da6b281d884a4a8c596886a11dbb2f588` |

---

## 2. Exact Authorized Inventory, Exception Scope, and Zero Prior Expenditure

1. **Zero Prior Truth Expenditure**: Original `run/truth` and `run/audits` MUST be empty (zero competing original truth claims or draws). All Stage-5 outputs live exclusively in the unique canonical sibling directory `truth_resolved/`.
2. **Exact Non-Anchor Key Partition (`1,133` unique non-anchor keys)**:
   - `1,093` brand-new keys -> fresh deterministic evaluation via frozen `v2_or` (`controlled_extensions.worker.truth`).
   - `32` corroborated historical keys (`quarantined == False`) -> verified read-only reuse (`0` physical draws).
   - `8` exceptional quarantined keys across `7` streams -> treated as cache misses and evaluated freshly and deterministically via frozen `v2_or` at exact pinned task, policy vector, sampling distribution, draw count, and `audit_seed` (`1,101` total fresh unique key evaluations).
   - Anchors -> verified read-only reuse via `historical.anchor(cell)` (`0` physical draws).
3. **Exact 8-Key Exceptional Profile (Bound in Code)**:
   1. `FACSIZE-Ext` | `SingleSharedFallback-Trace` | `audit` | roles `("deployed",)` | `2,000` draws
   2. `FACSIZE-Ext` | `SingleSharedFallback-Trace` | `audit` | roles `("deployed", "primary")` | `2,000` draws
   3. `FACSIZE-Ext` | `SingleSharedFallback-Trace` | `audit` | roles `("deployed", "primary")` | `2,000` draws
   4. `OPSD_EuroGrid` | `NoLowpass` | `audit` | roles `("deployed", "primary")` | `8,000` draws
   5. `OPSD_EuroGrid` | `NoLowpass` | `verification` | roles `("law",)` | `8,000` draws *(same stream as #4; historical `mc_objective_mean` intentionally unretained per `historical.py:108`)*
   6. `Traffic_Ingolstadt` | `NoLowpass` | `audit` | roles `("primary",)` | `2,000` draws
   7. `Traffic_Ingolstadt` | `NoWhitening` | `audit` | roles `("primary",)` | `2,000` draws
   8. `Traffic_Ingolstadt` | `Unary36` | `audit` | roles `("deployed",)` | `2,000` draws
   - Total exceptional draws: **`28,000`** (`20,000` operating + `8,000` verification-law).
4. **Draw Exposure & Frozen Ceiling**:
   - Logical exposure: `1,200` logical blocks (`249` Grid × `8,000` + `951` non-Grid × `2,000` = **`3,894,000`** logical draws).
   - Analytical physical draw bounds across `1,101` unique fresh keys: **`[3,102,000, 3,696,000]`** (exact figure locked in `truth_resolved/manifest.json` by `describe` prior to `run`), strictly below the frozen `5,376,000` aggregate cap (Structure `<= 4,992,000`, FACSIZE `<= 384,000`).

---

## 3. Pre-Specified Fail-Closed Reconciliation Decision Rule

Because same-seed deterministic reproduction checks numerical equivalence rather than historical chain-of-custody, every one of the 8 freshly evaluated quarantined keys is compared prospectively against its archived `audit-index.json` entry in `truth_resolved/quarantined_reconciliation.json`:

1. **Always Preserve Receipts & Evidence**: `seal()` ALWAYS retains all 784 receipts, exact physical fee journals, and the complete `quarantined_reconciliation.json` record regardless of discrepancy outcome.
2. **Comparable vs. Non-Comparable Fields**:
   - Where the historical archive intentionally omitted an unsupported Grid verification-law objective (`mc_objective_mean is None`, per `historical.py:108`), that field is explicitly classified as `not_comparable` (`matches["mc_objective_mean"] = None`) without imputation and does **not** count as a mismatch.
   - Comparable fields are checked strictly:
     - `mc_violation_count` and `safety_audit_class`: **exact equality required** (zero tolerance).
     - `mc_violation_prob` and (when retained) `mc_objective_mean`: **exact equality logged** (`comparable_exact_match`) and **tolerance check `abs(fresh - historical) <= 1e-12`** (`comparable_within_tolerance`).
3. **Fail-Closed Gate Before Official Inference (`analyze()`)**:
   - If `material_discrepancies > 0` (`gate_passed == False`), `analyze()` **withholds official Holm-4 cost inference** and refuses to publish `status="complete"`. Any unexplained material disagreement triggers forensic investigation of shared historical policy identities without selecting the more favorable measurement, deleting streams, or altering seeds.
4. **Unchanged Statistical Design**:
   - Upon `gate_passed == True`, `analyze()` invokes the untouched pinned reducer (`controlled_extensions.analysis._completed`, `_history`, `_report`) over all `784` new + `708` historical = `1,492` streams across both separately Holm-4-corrected families (Family 1: 86 structural tasks, anchor-SD normalized; Family 2: 24 `FACSIZE-Ext` networks, native 12-sigfig cost + 8-decimal CSV sensitivity).
   - Interpretation remains strictly supplemental controlled evidence on previously studied tasks and does not replace independent confirmation or establish equivalence from nonsignificance.
