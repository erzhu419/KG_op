# Final launch-gate verdict: needs_targeted_fix

**Both V2 P0 defects are closed. Four of the five V2 P1 groups are closed. One execution-blocking P1 remains within V2-P1-1: pre-gate work does not enter the durable admission ledger, and the gate can authorize confirmation despite missing settlement for completed source work.**

Accordingly:

- **p0_count: 0**
- **p1_count: 1**
- **study2_confirmation_go: false**

This is a narrower objection than the previous review. The remaining fix concerns accounting before the cohort-selection gate. The scientific design, OptSet proof, comparator corrections, target identities, and statistical edge-case repairs can be signed off.

I verified that all **six supplied attachments match the Git blob hashes at 6fd5f0d93a624c07fa4579519805774870c816cb**. I inspected the source and performed solver-free checks using extracted functions, synthetic statistical inputs, fake clocks, and accounting fixtures. I ran no scientific solves or confirmation instances. Your complete 14 passed result remains reported evidence; I did not independently rerun the solver-dependent suite.

---

## 1. Item-by-item closure

| V2 finding | Verdict | Verification |
| --- | --- | --- |
| **V2-P0-1 — canonical target/reference identity** | **CLOSED** | The manifest rejects noncanonical archive counts. Tier-B filters the canonical block list while preserving target indices 360..431. Foreign source references are rejected before evaluation. |
| **V2-P0-2 — NaN interaction/Holm rejection** | **CLOSED** | Equal constant savings produce $p=1$; component validation occurs before both IUT maxima and Holm adjustment. NaN, Inf, and out-of-range $p$-values are rejected. |
| **V2-P1-1 — dispatch, paid budget, durable settlement** | **PARTIAL: one blocking gap** | Post-gate dispatch, shared locking, duplicate protection, reservation arithmetic, and settlement are implemented. Pre-gate attempts still lack durable admission records, and their settlement coverage is not checked. |
| **V2-P1-2 — deadlines and CS prefix qualification** | **CLOSED** | Post-build and post-setup deadline checks address the reproduced stale-budget paths. The CS guarantee is explicitly conditional on the common-prefix premise, with the limited spot-check scope accurately stated. |
| **V2-P1-3 — pre-target cohort lock and complete-grid analysis** | **CLOSED for the scientific cohort contract** | Target solves are separated from source work. Canonical block identities, archive counts, arm sets, target ordering, and gate identity are checked. The accounting-completeness issue is counted once under P1-1. |
| **V2-P1-4 — symmetric LP fallback and provenance** | **CLOSED** | LP calibration now receives the verified-witness fallback. Service costs and probe outcomes are recorded. Predictor, grid, and development-variant differences are disclosed. |
| **V2-P1-5 — exact acceptance and theoretical contracts** | **CLOSED** | Positive objective-acceptance slack is removed. The proof uses ideal-index dominance; the $k=n+1$ convention and marginal false-issuance contract are explicit. |

### Independent checks supporting these closures

**Reference identity.** For both families, filtering to two archives produces 144 evaluation blocks while retaining target indices 360..431. Calling build_confirmation_manifest(..., n_archives=2) raises an error. Supplying archive-2 training item 0 as the first target’s reference raises a seed-mismatch error. Missing evaluation blocks, unbalanced target vectors, and swapped target identities are also rejected. See [runner:151–158](https://github.com/erzhu419/KG_op/blob/6fd5f0d93a624c07fa4579519805774870c816cb/Bidirectional_Meta_Pruner/experiments/run_optionc_study2_confirmation.py#L151-L158), [runner:397–415](https://github.com/erzhu419/KG_op/blob/6fd5f0d93a624c07fa4579519805774870c816cb/Bidirectional_Meta_Pruner/experiments/run_optionc_study2_confirmation.py#L397-L415), and [runner:1690–1741](https://github.com/erzhu419/KG_op/blob/6fd5f0d93a624c07fa4579519805774870c816cb/Bidirectional_Meta_Pruner/experiments/run_optionc_study2_confirmation.py#L1690-L1741).

**Statistical edge cases.** The previous 48-target identical-profile counterexample now yields:

纯文本

`interaction_diff_s: 0.0
p_one_sided_t: 1.0
holm_adj_p: 1.0
reject_at_alpha: false`

Both IUT and Holm reject NaN, Inf, negative values, and values exceeding one. This closes the previous false-confirmation path. See [runner:1888–1910](https://github.com/erzhu419/KG_op/blob/6fd5f0d93a624c07fa4579519805774870c816cb/Bidirectional_Meta_Pruner/experiments/run_optionc_study2_confirmation.py#L1888-L1910) and [study2_audit.py:501–534](https://github.com/erzhu419/KG_op/blob/6fd5f0d93a624c07fa4579519805774870c816cb/Bidirectional_Meta_Pruner/src/baselines/study2_audit.py#L501-L534).

**Deadlines.** Fake-clock checks confirm that all four affected LP/feature helpers refuse to start a solve when construction crosses the deadline and reject late LP outputs. The ordinary recorder also avoids expired-entry model construction and cleans callbacks when setup crosses the deadline or execution raises an exception. See [study2_audit.py:250–309](https://github.com/erzhu419/KG_op/blob/6fd5f0d93a624c07fa4579519805774870c816cb/Bidirectional_Meta_Pruner/src/baselines/study2_audit.py#L250-L309), [mcnf_localization.py:87–103](https://github.com/erzhu419/KG_op/blob/6fd5f0d93a624c07fa4579519805774870c816cb/Bidirectional_Meta_Pruner/src/stalactite/mcnf_localization.py#L87-L103), and [conformal_early_stopping.py:236–254](https://github.com/erzhu419/KG_op/blob/6fd5f0d93a624c07fa4579519805774870c816cb/Bidirectional_Meta_Pruner/src/baselines/conformal_early_stopping.py#L236-L254).

**OptSet acceptance and fallback.** The original $L_{\mathrm{ref}}=1,\ U=1.0100005$ counterexample is rejected; $U=1.0099995$ is accepted. With every restricted probe mocked as unresolved, LP calibration correctly returns its verified-witness index, or the full-domain index when no verified witness is available. See [mcnf_localization.py:1006–1105](https://github.com/erzhu419/KG_op/blob/6fd5f0d93a624c07fa4579519805774870c816cb/Bidirectional_Meta_Pruner/src/stalactite/mcnf_localization.py#L1006-L1105) and [mcnf_localization.py:1203–1245](https://github.com/erzhu419/KG_op/blob/6fd5f0d93a624c07fa4579519805774870c816cb/Bidirectional_Meta_Pruner/src/stalactite/mcnf_localization.py#L1203-L1245).

Your checklist’s “minus rejected / plus accepted” wording is consistent with the test: it varies the **acceptance threshold while holding the incumbent fixed**.

---

## 2. The sole blocking finding: pre-gate attempts can disappear from paid accounting

### 2.1 Where the wiring stops

The two post-gate commands are wrapped in admission and settlement:

- stage1-targets: lines **2403–2418**.
- stage3-eval: lines **2439–2456**.

But all six pre-gate branches call their worker functions directly:

| Pre-gate command | Exact runner lines |
| --- | --- |
| stage1-sources | **2401–2402** |
| stage2a-train-loc | **2419–2420** |
| stage1b-warm | **2421–2422** |
| stage2b-fit-lstm | **2423–2424** |
| stage2c-cal | **2425–2426** |
| stage2d-finalize | **2427–2428** |

See the fixed-commit [dispatch chain](https://github.com/erzhu419/KG_op/blob/6fd5f0d93a624c07fa4579519805774870c816cb/Bidirectional_Meta_Pruner/experiments/run_optionc_study2_confirmation.py#L2401-L2456).

For source work specifically, individual artifacts are written at lines **503–509**, while the accounting receipt is written later in finally at lines **513–535**. A process or node failure between those operations can leave usable source artifacts with **neither a paid receipt nor a pending admission record**. except BaseException and finally handle Python unwinding; they do not make an unrecorded attempt recoverable after process termination or node loss. See [runner:480–535](https://github.com/erzhu419/KG_op/blob/6fd5f0d93a624c07fa4579519805774870c816cb/Bidirectional_Meta_Pruner/experiments/run_optionc_study2_confirmation.py#L480-L535).

### 2.2 Why the gate accepts that state

The gate checks:

1. Expected artifact counts.
2. At least one successful receipt **for each stage name**.

It does not check whether successful receipts cover all canonical source items or archive-training jobs. It then sums only receipts that exist.

The relevant checks are [runner:1160–1171](https://github.com/erzhu419/KG_op/blob/6fd5f0d93a624c07fa4579519805774870c816cb/Bidirectional_Meta_Pruner/experiments/run_optionc_study2_confirmation.py#L1160-L1171), with paid-cost summation at [lines 1185–1187](https://github.com/erzhu419/KG_op/blob/6fd5f0d93a624c07fa4579519805774870c816cb/Bidirectional_Meta_Pruner/experiments/run_optionc_study2_confirmation.py#L1185-L1187).

The source receipt currently contains a shard name and item counts, but no canonical item-range or item-ID binding. Adding only a check on the sum of n_items would therefore be insufficient: duplicate coverage can conceal missing coverage.

### 2.3 Reproduced accounting counterexample

I reran a solver-free fixture against the actual extracted check_budget_gate function.

The fixture has:

- All 360 MMCN source artifacts.
- A successful source receipt covering only 180 of them.
- Correct artifact and receipt item counts for every other stage.
- The other 180 MMCN artifacts modeled as surviving an interruption before receipt writing.

The function returns:

JSON

```
{
  "mmcn_source_artifacts": 360,
  "mmcn_source_items_in_settled_receipts": 180,
  "gate_decision": "AUTHORIZED_BALANCED_TIER_B_2_ARCHIVES",
  "recorded_pre_gate_paid_hours": 23.0,
  "authorized_post_gate_reserve_hours": 31.9,
  "unreceipted_source_attempt_hours": 7.5,
  "actual_paid_plus_authorized_reserve_hours": 62.4
}
```

The synthetic missing charge is:

$$
36\ \text{workers}
\times5\ \text{waves}
\times150\ \text{s}
/3600
=
7.5\ \text{core-hours}.
$$

The gate sees

$$
23.0+31.9=54.9\text{ h},
$$

while the paid exposure plus its authorized reservation is

$$
23.0+7.5+31.9=\boxed{62.4\text{ h}}.
$$

The correct pre-gate total would be $30.5$ h, exceeding the $28.1$ h Tier-B threshold. The gate should deny confirmation.

**This is a synthetic fault-injection result, not evidence that your cluster has already overspent.** It establishes that the present code does not close the promised missing-settlement failure case.

Pre-gate commands also lack cumulative admission checks while they are running. A check after all source/calibration computation finishes cannot itself enforce the study-wide spending cap during those stages.

---

## 3. What is signed off in the budget implementation

The new **post-gate** mechanism is a substantial repair. The following checks passed independently:

纯文本

`Concurrent overlapping admissions through copied gates: one accepted, one blocked
Settlement without a matching durable receipt: refused
Settlement with a durable receipt: accepted
Duplicate completed range: blocked
Admission exceeding the cumulative cap: blocked`

The revised reservation arithmetic is also correct for the frozen worker plan:

$$
C_{\mathrm{post},3}=6.50+37.60=44.10\text{ h},
$$

$$
C_{\mathrm{post},2}=6.50+25.40=31.90\text{ h}.
$$

Therefore:

$$
C_{\mathrm{pre}}\le15.90\text{ h}
\quad\Rightarrow\quad
\text{three archives eligible},
$$

$$
15.90<C_{\mathrm{pre}}\le28.10\text{ h}
\quad\Rightarrow\quad
\text{two archives eligible}.
$$

These match the source and preregistration. Your expected $C_{\mathrm{pre}}\approx20$ h therefore implies **Tier-B under the frozen policy**. That is a planned outcome, not an inconsistency. See [runner:1189–1229](https://github.com/erzhu419/KG_op/blob/6fd5f0d93a624c07fa4579519805774870c816cb/Bidirectional_Meta_Pruner/experiments/run_optionc_study2_confirmation.py#L1189-L1229).

I am **not adding a hard OS-kill requirement**. The remaining objection concerns durable recording and reconciliation of dispatched work. Your document now accurately distinguishes operational headroom from an absolute OS runtime limit.

---

## 4. Minimal final repair

Extend the existing admission/settlement discipline to the pre-gate stages.

1. **Create the canonical study ledger before the first paid source job.**
Each pre-gate attempt must durably record its family, stage, canonical item IDs or archive IDs, unique attempt ID, workers, and reservation before dispatch.
2. **Apply cumulative admission to pre-gate work.**
Check settled charges plus outstanding reservations plus the requested allocation against the study cap. For the current plan, you can additionally protect the minimum confirmation reserve of **31.90 h**, making **28.10 h** the effective pre-gate spending ceiling.
3. **Leave interrupted attempts unresolved until reconciled.**
Use the scheduler’s paid allocation/wall record or a verified conservative charge. A retry receives a new attempt ID and retains its predecessor’s charge.
4. **Make check-budget-gate require both settlement and canonical coverage.**
It must reject unresolved pre-gate admissions and verify that settled successful attempts cover the required source items and archive jobs. Stage-name presence and aggregate counts are insufficient.
5. **Add three focused accounting regressions.**
  - Artifacts survive, but the corresponding paid receipt is absent: **gate denied**.
  - Reconciliation followed by retry: both attempts remain charged, coverage is correct.
  - Concurrent pre-gate admissions near the cap: collective over-admission is rejected.

These are source/mock changes. **No development experiment, confirmation target, benchmark change, or additional theoretical result is needed.**

---

## 5. Scientific and statistical sign-off carried forward

The revised OptSet statement now has the correct basis:

$$
\bar m_i\ge m_i^\star
\quad\Longrightarrow\quad
\bar m_{(k)}\ge m^\star_{(k)},
$$

and, for the frozen calibration size,

$$
k=58,\qquad
\Pr(\text{set retention}\mid\mathcal H_{\mathrm{trn}})
\ge\frac{58}{61}.
$$

The composition with $\varepsilon_R=1/102$ correctly gives the marginal contract

$$
\Pr\{\mathrm{issued}\land U>1.02z^\star
\mid\mathcal H_{\mathrm{trn}}\}\le0.05.
$$

The symmetric LP witness fallback, continuous-versus-grid disclosure, secondary status of the Witness comparison, capped discovery estimand, profile-interaction interpretation, and approximate-$t$-inference qualification are all acceptable for confirmation. See the revised [preregistration, §2–§4](https://github.com/erzhu419/KG_op/blob/6fd5f0d93a624c07fa4579519805774870c816cb/Bidirectional_Meta_Pruner/workflow/optionc_study2_preregistration.md#L30-L106).

One nonblocking implementation detail should remain accurately described: an offline restricted probe may use a valid final witness returned after its nominal solver limit, with the full wall time recorded. This preserves conservative calibration under the ideal-index proof. It is distinct from the strict online deadline contract and does not create an additional launch blocker.

**My disagreement with the local go verdict is confined to the reproduced pre-gate accounting gap. The remaining requested closure is one contained engineering patch.**

YAML

```
verdict: needs_targeted_fix
audited_commit: 6fd5f0d93a624c07fa4579519805774870c816cb
study2_confirmation_go: false
p0_count: 0
p1_count: 1

remaining_findings:
  - id: V2-P1-1
    severity: P1
    status: PARTIAL
    issue: pre_gate_attempts_lack_durable_admission_and_settlement_coverage
    file: Bidirectional_Meta_Pruner/experiments/run_optionc_study2_confirmation.py
    locations:
      - "480-535: artifacts precede final receipt without pre-gate admission"
      - "1160-1171: completeness checks stage presence rather than canonical coverage"
      - "1185-1187: paid total includes only existing receipts"
      - "2401-2402, 2419-2428: pre-gate dispatch bypasses admission"
    required_fix: >
      Extend the shared durable admission and settlement ledger to all pre-gate
      attempts; reject unresolved attempts and incomplete canonical receipt
      coverage before cohort authorization; retain all failure and retry charges.

closed:
  - V2-P0-1
  - V2-P0-2
  - V2-P1-2
  - V2-P1-3
  - V2-P1-4
  - V2-P1-5

post_gate_budget_wiring: verified
new_scientific_experiments_required: false
sealed_study1_and_round9_results: preserve_unchanged
```
