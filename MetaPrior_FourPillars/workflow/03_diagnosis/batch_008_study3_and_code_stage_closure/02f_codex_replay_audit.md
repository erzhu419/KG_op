# Round 8 — Independent post-run forensic audit

**Study 3 replay passes. The release manifest fails.** I found 26 P0 findings under the requested zero-discrepancy standard, including factual errors, incorrect numerical rounding, and unsupported provenance claims.

**Withhold `code_stage_complete = true`.** The saved Study 3 results remain valid. No additional simulation is required to address these findings.

## 1. Official read-only replay — PASS

I executed the exact requested `--verify-only` command twice. Both executions returned exit code `0` with identical output.

```text
Study 3: 32 shard(s), 16384 draws, 29 risks, 0 failed draws
```

The cluster scheduler independently confirms successful execution of `summarize_study3.py --verify-only` under task `t231890`.

### Byte-for-byte artifact identity

All three staged files match their local counterparts using both SHA-256 and direct byte comparison.

| Artifact | SHA-256 | Result |
|---|---|---|
| `study3_summary.json` | `428d581df44d2998df1d4687249e06e2c250ba575a17a524d862fca11916ad53` | PASS |
| `study3_report.md` | `8cf99ca2a8d4a073da82e89cf9cdf9e71ea5e33f1899c097745021c2f37314c5` | PASS |
| `code_check.json` | `62f67b76f51e26557fe9548dff2c80183f66cda501bbbd33a051c4c91d2c70ae` | PASS |

## 2. Independent reconstruction — PASS

I independently parsed the raw records, reconstructed their canonical checksums, regenerated keyed hidden states, and recalculated the statistical results without using the production summarizer.

| Mandatory check | Independently verified result |
|---|---|
| Official shards | 32/32 completed |
| Freeze and input checksums | All matched |
| Execution mode | `official` |
| Smoke and dirty flags | Both `false` |
| Producer commit | `fceb0cc16f372409a094aada56deffe818d939b8` |
| Coverage | Exactly `[0,16384)`, no gaps or overlaps |
| Failed draws | 0 |
| Stochastic risks | Exactly 29 |
| Simulator calls | 163,053,568 |
| Ordered regret bits | 475,136/475,136 matched reconstructed truth |
| Simultaneous Hoeffding half-width | `0.014674378368306725…` |
| Advance-access rows | 240/240 matched |
| Delayed-access rows | 240/240 matched |
| Primary comparisons | 2/2 matched |
| Decoder verification | 512/512 independently regenerated outcomes matched |
| Exact rational Lemma 4 scores | 30/30 matched |

### Recomputed stochastic error counts

Each entry has denominator 16,384.

| L | C | Balanced | Adaptive | Two-stage |
|---:|---:|---:|---:|---:|
| 8 | 800 | 1 | 0 | 1 |
| 8 | 224 | 844 | 107 | 844 |
| 8 | 32 | 5,700 | 4,628 | 5,700 |
| 32 | 800 | 2,661 | 75 | 880 |
| 32 | 224 | 6,511 | 2,573 | 4,854 |
| 32 | 32 | 8,014 | 7,219 | 7,621 |
| 128 | 800 | 7,653 | 3,009 | 6,592 |
| 128 | 224 | 8,144 | 6,652 | 7,700 |
| 128 | 32 | 8,216 | 8,055 | 8,147 |

The two cube controls produced 686 errors for `cube_iid_map` and 632 for `cube_greedy_sign_balance`.

### Primary decisions

At \(M=48,L=128,H=64,C=224,\rho=0.9\), the reconstructed transfer interval is `[0.10894593364648175, 0.10894593364648177]`.

| Quantity | Menu-only | Unrestricted |
|---|---:|---:|
| Best named control | `adaptive_likelihood` | `cube_greedy_sign_balance` |
| Risk | 0.406005859375 | 0.03857421875 |
| Simultaneous lower endpoint | 0.39133148100669324 | 0.023899840381693273 |
| Simultaneous upper endpoint | 0.42068023774330676 | 0.05324859711830673 |
| \(\rho^\star\) | 0.2042671244695923 | 1.064814945808879 |
| Crossing lower endpoint | 0.16989881499881695 | 1.0304466363381033 |
| Crossing upper endpoint | 0.23863543394036763 | 1.0991832552796543 |
| Decision | **`material_gain`** | **`material_loss`** |

The complete advance grid retains 48 gains, 77 losses and 115 unresolved comparisons.

### Scalar reference replay

I re-executed **all 29 risks** at draws 0, 8192 and 16383. All 87 choice bytes and regret bits matched, covering 29,856 scalar calls.

I also independently implemented the five primary-cell policies and reproduced the same results. Each entry below is `hex choice / regret bit`.

| Draw | Balanced | Adaptive | Two-stage | Cube IID | Cube greedy |
|---:|---|---|---|---|---|
| 0 | `6e/1` | `65/0` | `6a/1` | `65/0` | `3e/1` |
| 8192 | `39/1` | `39/1` | `5e/1` | `55/0` | `55/0` |
| 16383 | `55/1` | `1f/1` | `40/1` | `76/0` | `76/0` |

**Bit-for-bit agreement throughout.**

### Analytical controls, economics and decoder

- \(e=0.066248522588818581585\ldots\).
- \(U_{48}=1.593212569450988\times10^{-19}\) and \(U_{12}=0.0007558249460471151\).
- Theorem 3 crossing brackets `[2,156]` and `[27,220]` verified.
- All 60 delayed \(L=2\) rows, including all 10 infinite-horizon rows, preserve the exact zero gain upper endpoint and infinite payback.
- Primary delayed payback `[3,3]` named and `[3,4]` analytical verified.
- Independent archive MAP decoding reproduced `0/256` errors at both archive sizes, with `code_verification_only=true`. These outcomes provide no evidence of bound tightness.

The independently convolved rational Lemma 4 table produced the following winners.

| Distribution | B=64 | B=128 | B=256 |
|---|---:|---:|---:|
| Gaussian | 8 | 8 | 16 |
| Standardized Laplace | 4 | 8 | 8 |

## 3. Cryptographic, Git and test ledger

All five full commit hashes resolve to actual Git commits in the current history.

All full-length digest values in the manifest matched independent computation. I also reconstructed the producer digests from their pinned Git blobs.

| Digest | Result |
|---|---|
| `metaprior_var.shards.source_digest()` | `320e4ad9af14f196bb5faf1a52b6b105027640ffec0a4c3375abbdee3b80c972` |
| `metaprior_mmlib.dev_gate.producer_digest()` | `92847d382736886dbdd3433e07b9a287bc859a753abeb475702fa2b3404439ce` |
| `study3_producer_digest()` | `cb8a5f347d029f9fcccbd32c605216d5c54c4be08d83cb01835a4ae8cedeadbb` |
| `protocol_sha256()` | `7343ee428fee5b50ec65966ad396efae1229393da4a50069aa4ed5baf8d37424` |
| Run manifest | `e1c16cb0ab8f2faf444745ded054848d40e88dd11e2d12b6895663cde451c3d1` |
| Freeze checksum | `190314259a05413a004dcfdc73d6dd3e8f4a9cfb25478fbc1936e5abf55da865` |

The cached original MMLIB release ZIP and embedded `MMLIB100.zip` also matched their recorded SHA-256 digests. No confirmation outcome evaluation was performed.

### Independent test execution

I ran the current and historical suites in disposable RAM filesystems with read-only repository mounts and networking disabled.

| Revision | Expected | Actual |
|---|---:|---:|
| `0665d06e` | 184 | **184 passed** |
| `a55a4e03` | 289 | **289 passed** |
| `4ce12e63` | 290 | **290 passed** |
| `fceb0cc1` | 489 | **489 passed** |

The release counts of 238 test functions, 17 modules, 57/132 theory functions/cases and 36/138 Study 3 functions/cases are correct.

Historical and release proof counts of 683 lines/64,353 bytes and 973 lines/96,796 bytes are correct. Preregistration contains exactly 205 lines.

### MMLIB100 gate receipt

The immutable gate fields and recomputed lock digest match. The independently calculated calibration percentile is `14878.636080306023 ms`, giving a locked cap of `14879 ms`.

All 17 Student upper limits and both projected power calculations reproduced the saved outcome.

```text
joint_gate_eligible          = True
ineligibility_reasons       = []
joint_gate_passed           = False
power_adequate_78class      = False
power_adequate_25comp       = False
confirmation_release_ready  = False
```

The permanent confirmation seal remains intact.

## 4. P0 release-manifest discrepancy ledger

All line numbers below refer to [docs/code_stage_release_manifest.md](docs/code_stage_release_manifest.md). I count each numbered finding once, grouping repeated instances of the same reporting defect.

### A. Study 3 numerical and execution claims — 7 P0

The [preregistration, line 154](docs/study3_preregistration.md#L154) explicitly requires outward interval rounding, upward point and gain cutoffs, and downward loss cutoffs.

| ID | Line | Discrepancy and required correction |
|---|---:|---|
| P0-01 | 90 | **Unsupported `284.2s` wall clock.** Scheduler tasks `t231885–t231890` establish 45.092 seconds from first shard start to last shard completion, 107.849 seconds through verification, and 133.400 seconds from first submission through verification. Supply a separate timing receipt for 284.2 seconds or replace the claim with a defined scheduler interval. |
| P0-02 | 95, 97 | Transfer lower endpoints rounded inward. The true lower endpoint is `0.06624852258881858…`. Use `[0.0662485225, 0.0662485226]` and `[0.0662485225, 0.0665737814]` at the displayed precision. The first published singleton also contradicts the stated positive width. |
| P0-03 | 99 | Menu Hoeffding CI must be `[0.391331, 0.420681]`. The crossing CI must be `[0.1698, 0.2387]`. |
| P0-04 | 100 | Greedy CI must be `[0.023899, 0.053249]`. IID CI must be `[0.027195, 0.056545]`. The upward-rounded crossing point is `1.0649`. |
| P0-05 | 102–104 | The three upward-rounded grid crossing points are `0.3354`, `0.7768`, and `0.7251`. |
| P0-06 | 105 | The claim that break-even horizons shift down exactly fourfold exceeds the evidence. The archive cost falls fourfold and the first sampled material-gain horizons move from 16 to 4 and 64 to 16. Exact break-even horizons remain unidentified. |
| P0-07 | 107 | Delayed net-value intervals round inward. Use `[0.219380, 0.707897]Δ` analytical and `[0.642861, 0.707897]Δ` named. |

These corrections preserve both primary decisions.

### B. Provenance, digest and artifact mapping — 5 P0

| ID | Line | Discrepancy and required correction |
|---|---:|---|
| P0-08 | 17–18 | Digest coverage is inaccurately described. Study 1 hashes 12 package sources plus two scripts. Study 2 hashes nine MMLIB package files, `scripts/run_mmlib_dev_gate.py` and `src/metaprior_var/likelihood.py`, with the split digest as seed. |
| P0-09 | 119 | **Incorrect abbreviated SHA-256.** Replace `92847d38...43ce` with `92847d38...39ce`. The complete digest on line 18 is correct. |
| P0-10 | 19, 28 | The split snapshot's historical clean-worktree assertion and Study 2's exact Python patch version lack direct independent receipts. The scheduler confirms the executable path, and the gate records NumPy/SciPy. Qualify these historical assertions or supply the missing receipts. |
| P0-11 | 33–36 | **“Compact Summaries Committed Locally” is false.** `.gitignore:6–7` excludes the Study 1 and Study 2 result directories. Study 3 results are untracked. Scheduler records support the remote production paths, while current remote retention remains unverified. Also distinguish the 1,546,510 bytes of raw Study 3 inputs from the 2,431,681 bytes including generated reports. |
| P0-12 | 118 | `scripts/run_phase05.py` does not exist at the historical pin or HEAD. The correct runner is `scripts/run_phase05_study.py`. |

The producer scope is independently established by [shards.py](src/metaprior_var/shards.py) and [dev_gate.py](src/metaprior_mmlib/dev_gate.py#L39).

### C. MMLIB100 statistical and structural claims — 6 P0

| ID | Line | Discrepancy and required correction |
|---|---:|---|
| P0-13 | 53 | The structural counts conflate DAGs with components. The 76 shared exact DAGs occur in 11 nonsingleton components. There are 33 components overall. The preliminary split crossed 26 exact DAGs and seven components. |
| P0-14 | 64 | The complete range of the 12 defined all-source sign fractions is `0.9992478375329071–1.0`. The stated `0.999498–0.999533` describes only several cells. The null calculation also requires independent continuous fair signs. |
| P0-15 | 66 | The third ordinary sunk gap is `0.07940645775822519`, which rounds directly to `+0.079406` at six decimals. The manifest inherits the ruling's double-rounded `+0.079407`. |
| P0-16 | 74 | `750,909` is the rounded mean number of TimedRace calls per decision. Mean elapsed time is `14.868046680788199 s`. The quoted `14.879 s` is the locked cap. |
| P0-17 | 82 | The joint gate uses 17 class-level one-sided Student upper limits. Bootstrap and DAG-component calculations are sensitivities. Three point checks passed, while zero upper-limit checks passed. |
| P0-18 | 83 | The primary's `4,096` calls include \(12B_s\) source calls. Its online target budgets are `3,328`, `2,560`, and `1,024`. Calling the entire 4,096 online is incorrect. |

Direct supporting evidence includes the [MMLIB summary](workflow/03_diagnosis/batch_007_mmlib100_dev_gate_execution/mmlib_dev_results/mmlib_dev_summary.json#L42314), [gate definition](workflow/03_diagnosis/batch_007_mmlib100_dev_gate_execution/mmlib_dev_results/mmlib_dev_report.md#L35), [online budget accounting](workflow/03_diagnosis/batch_007_mmlib100_dev_gate_execution/mmlib_dev_results/mmlib_dev_report.md#L200), and [original sign-disagreement qualification](workflow/03_diagnosis/batch_007_mmlib100_dev_gate_execution/attachments/Paper4_R7_Ruling.md#L164).

### D. Study 1 claims — 4 P0

| ID | Line | Discrepancy and required correction |
|---|---:|---|
| P0-19 | 72 | Spectral DCT/FPCA was a negative-control diagnostic explicitly excluded from the Phase-0.5 materiality gate. Preserve its retirement while correcting the stated reason. |
| P0-20 | 80 | Phase 0.5 used conditionally Gaussian replicates and prescribed log-scale distributions. The claimed heavy-tailed replicate arm and arbitrary simulated task scales are unsupported. |
| P0-21 | 81 | The saved study reports ordinary and clipped log-variance MSE and Gaussian 95% **VaR** regret. The manifest incorrectly describes normalized MSE and CVaR regret. |
| P0-22 | 83, 118, 155 | The `0.1017` versus `0.8321` advance-menu comparison was a separate post hoc experiment. It is absent from the indexed `phase05_summary.json`. Index the exploratory evidence separately and preserve the independent replay's `0.1034` result. |

See the [Phase-0.5 endpoint definition](workflow/03_diagnosis/batch_005_phase05_confirmation_results/phase05_results/phase05_report.md#L9), [spectral exclusion](workflow/03_diagnosis/batch_005_phase05_confirmation_results/phase05_results/phase05_report.md#L301), [Gaussian generator](src/metaprior_var/benchmarks.py#L73), [exploratory direct comparator](workflow/03_diagnosis/batch_005_phase05_confirmation_results/03_web_diagnosis.md#L162), and [independent comparison receipt](workflow/03_diagnosis/batch_005_phase05_confirmation_results/04_triage_decision.md#L23).

### E. Equation map and audit disposition — 4 P0

| ID | Line | Discrepancy and required correction |
|---|---:|---|
| P0-23 | 135 | The equal-prior expression is a **lower bound**, \(P_{\rm err}\ge(1-\sqrt{1-c^2})/2\). The rank-one formula additionally requires a nonzero frozen direction independent of the fair signs. |
| P0-24 | 144 | All 14 historical prior-art rows were retained, but only rows 1–8 changed. Rows 9–14 are byte-identical to the historical pin. Row 15 was added. All 15 mandated URLs are present. Correct the claim that every historical row was expanded. |
| P0-25 | 154–155 | The supposedly complete disposition ledger omits the distinct Round 2 implementation audit and Round 4 repair audit. Round 2 recorded three P0, six P1 and one P2. Round 4 recorded eight P0, eight P1 and four P2, followed by two additional P2 findings. Add their clearance references. |
| P0-26 | 156 | The ledger compresses three separately reported follow-up P0 regressions into two boundary edges. Record the exact-deadline defect, live-Git precedence defect and Git-status-timeout defect individually, with their final dispositions. |

Supporting records include [Theorem 2](docs/theory_proofs_v1.md#L661), [Round 2 triage](workflow/03_diagnosis/batch_002_phase0_variance_transfer_build/04_triage_decision.md#L5), [Round 4 audit](workflow/03_diagnosis/batch_004_phase05_repair_and_build/02_codex_audit.md), and the Round 6 [deadline](workflow/03_diagnosis/batch_006_mmlib100_dev_and_theory_proofs/02c_codex_pass.md), [precedence](workflow/03_diagnosis/batch_006_mmlib100_dev_and_theory_proofs/02d_codex_pass.md), and [timeout](workflow/03_diagnosis/batch_006_mmlib100_dev_and_theory_proofs/02e_codex_pass.md) findings.

## 5. Final disposition

| Release requirement | Status |
|---|---|
| Official read-only replay | **PASS** |
| Independent raw-shard reconstruction | **PASS** |
| Scalar bit-for-bit verification | **PASS** |
| Analytical and rational reconstruction | **PASS** |
| Historical and current test counts | **PASS** |
| MMLIB100 gate receipt and permanent seal | **PASS** |
| Release-manifest factual accuracy | **FAIL** |
| `code_stage_complete` authorization | **WITHHOLD** |

Audited release-manifest SHA-256:

```text
3e77a577a3944d8da1263d3a641be204873697b6902df457d2b14a3381b60a55
```

The local replay interpreter was Python 3.10.12 with NumPy 2.2.6 and SciPy 1.15.3. The frozen Study 3 production receipt records Python 3.10.14. The independent replay and sampled scalar choices agree despite that patch-version difference.

No repository files or staged evidence were modified. No new official production run was launched. The previously dispositioned extreme-input issues were excluded from this audit.

**VERDICT: FAIL (P0=26)**