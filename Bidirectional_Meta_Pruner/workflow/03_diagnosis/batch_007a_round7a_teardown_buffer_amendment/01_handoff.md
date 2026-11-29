# Round-7A Engineering Teardown-Buffer Amendment Handoff (`phase1b_stage3_go` Fast Sign-Off)

> **Audit Scope**: Narrow engineering amendment ONLY — **11 / 12** Round-7 signed core modules (`c97c89ae`) and the historic scientific manifest (`c4967481...` / `3099742f...`) are **100% byte-for-byte unchanged**.  
> **GitHub Branch**: `https://github.com/erzhu419/KG_op/tree/paper2/bidirectional-meta-pruner`  
> **Commit 7A-Code (Fixed Execution Snapshot)**: `23d74a8057858202526b7c5e568592ad88d28add`  
> **Commit 7A-Binding (Launch Binding + Handoff)**: see git `HEAD` on `paper2/bidirectional-meta-pruner` (only adds `experiments/phase1b_tracka_launch_binding.json` and this handoff on top of `23d74a80`).  
> **Prior Sign-Off**: Round 7 `phase1b_go` (`reviews/20261129_1228_round7_phase1b_go_gpt6pro_review.md`, `c97c89ae` / `0819d090`).

---

## 1. Live Cluster Execution Report & Early Health-Gate Catch (`phase1b_tracka_v1`)

Following Round 7 `phase1b_go`, we synced `c97c89ae` to `node001–node006` (`12/12` `verify-binding` PASSED on all 6 nodes, `torch_threads == 1`, `paper1_untouched: true`) and executed Stages 1A, 1B, and 2 with **zero failures**:

| Stage | Items | Shards / Receipts | Failures | Budget Contract Failures | Reserved (h) | Actual Billable (h) | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| Stage 1A (`stage1-archive`) | `960 / 960` | `6 / 6` | `0` | `0` | `16.1333` | `7.29533558` | **COMPLETE & REUSABLE** |
| Stage 1B (`stage1-target-ref`) | `288 / 288` | `6 / 6` | `0` | `0` | `4.8400` | `2.78301053` | **COMPLETE & REUSABLE** |
| Stage 2 (`stage2-fit-cal`) | `8 / 8` | `5 / 5` (`24` split `.pkl`) | `0` | `0` | `0.4044` | `0.05027896` | **COMPLETE & REUSABLE** |
| **Pre-Stage-3 Subtotal** | — | **`17 / 17`** | **`0`** | **`0`** | **`21.3778`** | **`10.12862507`** | **100% VALID & FROZEN** |

### Stage 3 Attempt 1 Early Catch (`budget_contract_failure_latch.json` Worked Exactly As Designed)

During early monitoring of Stage 3 Attempt 1 (`t227237`, `t227238`, `t227240` running; `t227239` still queued), our Round-7 `R6-P1-2` run-scoped **`budget_contract_failure_latch.json`** tripped immediately upon the first pre-$B_0$ boundary violations. We immediately cancelled queued `t227239` (`0.0000h` spent) and, with explicit user stop-loss approval, terminated running `t227237`, `t227238`, and `t227240` at **`1,200 / 11,520`** arm-runs (`478` across the 4 $B_0$-protected arms), saving `~70 core-hours` that would otherwise have burned on an already health-gate-failed run.

#### Empirical Live Cluster Timing Distribution (`n = 1,200` arm-runs; `478` $B_0$-protected arms on `node002/node003/node004`, live load `65–71/96`)

Under Round 6's `LEARNING_TEARDOWN_BUFFER_SEC = 0.50s` (`learning_work_cutoff = 23.50s`):
- **Non-$B_0$ arms (`n = 722`)**: **`0 / 722`** `budget_contract_failed` (`max observed_wall_sec = 30.5453s`, safely quarantined by `R5-1` atomic $S_{\le D}$ snapshot).
- **$B_0$-protected arms (`n = 478`)**: **`10 / 478` (`2.09%`)** triggered `b0_6s_reservation_violated_before_start` (`b0_start_rel_sec ∈ [24.0023s, 24.3696s]`), and `433 / 478` landed in `(23.50s, 24.37s]`:
  - **Overshoot past `23.50s` cutoff (`b0_start_rel_sec - 23.50s`)**:
    - Median: **`+0.1025s`** | P75: **`+0.1680s`** | P90: **`+0.2389s`** | P95: **`+0.2811s`** | P99: **`+0.6293s`** | **Max: `+0.8696s`** (`24.3696s`).

| $B_0$-Protected Arm | Completed (`n`) | Violated `> 24.0s` | Median `b0_start` (s) | P95 (s) | P99 (s) | Max (s) |
|---|---:|---:|---:|---:|---:|---:|
| `CutGen-Portfolio` | `119` | `2` | `23.6001` | `23.7570` | `23.7811` | `24.3696` |
| `Dynamic-RstarQ` | `120` | `3` | `23.6413` | `23.8396` | `24.1054` | `24.1879` |
| `EpochMatched-Static-RstarQ` | `116` | `5` | `23.6280` | `23.9324` | `24.0168` | `24.1774` |
| `Monolithic-Static-RstarQ` | `123` | `0` | `23.5687` | `23.6655` | `23.8189` | `23.9971` |
| **Total ($B_0$ arms)** | **`478`** | **`10` (`2.09%`)** | **`23.6025`** | **`23.7811`** | **`24.1293`** | **`24.3696`** |

- **Root Cause (100% pure HiGHS solver teardown jitter under cluster load; ZERO algorithmic or deadline-plumbing defects)**: Every violating arm passed `rem_milp = 23.50 - now` cleanly into `solve_milp_with_discovery`; HiGHS `h.run()` checks `time_limit` only at solver checkpoints and performs postsolve/teardown after `time_limit`, which under cluster load (`65–71/96`) routinely adds `0.10–0.35s` and up to `0.87s` — exceeding the local-calibrated `0.50s` buffer.
- **Archived Attempt-1 Forensic Evidence Committed in Repo**:
  - `experiments/phase1b_tracka_v1_attempt1_aborted_ledger.json` (permanently settled `status = "failed_health_gate"`, `n_budget_contract_failures = 10`, `health_gate_halted = true`).
  - `experiments/phase1b_tracka_v1_attempt1_failure_latch.json` (verbatim remote latch snapshot).

---

## 2. Exact Surgical Code Amendment (`Commit 7A-Code = 23d74a8057858202526b7c5e568592ad88d28add`)

### 2.1 Single Constant Change Across All 12 Core Modules

- **Modified Core Module (`1 / 12`)**: `Bidirectional_Meta_Pruner/src/rendezvous/tracka_dynamic_protocol.py` (line 95):
  - `LEARNING_TEARDOWN_BUFFER_SEC: float = 0.50` $\rightarrow$ **`2.00`**
  - New SHA-256: `e73fa39d8182e99c06d6e5a9e6e2051d484b71cf1bee90e44e709a550e59ac01` (was `5ff441604b264212c52e423734628017f292cd4abd5696a76b68bcdfb2f3973c`).
  - **Safety Margin**: `2.00s` (`learning_work_cutoff = 22.00s`) is **`2.30x`** the empirical cluster max overshoot (`0.8696s`), **`3.18x`** the P99 (`0.6293s`), and **`19.5x`** the median (`0.1025s`). Across all `478` live cluster trajectories, `478 / 478` would have started $B_0$ at $\le 22.87\text{s} \ll 24.00\text{s}$ (`0` violations, $\ge 1.13\text{s}$ spare margin).
  - **Strict Protocol Symmetry & Scientific Invariance**:
    - Applied identically to ALL four $B_0$-protected arms (`Dynamic-RstarQ`, `EpochMatched-Static-RstarQ`, `Monolithic-Static-RstarQ`, `CutGen-Portfolio`) via `DynamicProtocolConfig.teardown_buffer_sec`.
    - `TOTAL_HORIZON_SEC = 30.0s`, `LEARNING_CAP_SEC = 24.0s`, `PROTECTED_B0_SEC = 6.0s` (full `6.0s` $B_0$ preserved!), `R_star = "YA"`, `r_cut = 0.01`, `r_target = 0.02`, epoch boundaries `(0, 4), (4, 12), (12, 24)` (with Epoch 2 / Monolithic / Portfolio Half-2 strictly clamped by `learning_work_cutoff = 22.00s`), frozen scorer/generator/manifest, and Welch–Satterthwaite -> IUT -> Holm tests are **100% UNCHANGED**.
- **Unchanged Core Modules (`11 / 12` BYTE-FOR-BYTE IDENTICAL to Round 7 `c97c89ae`)**:
  - `experiments/dispatch_phase1b_tracka.py`: `bcce01c6aae79ee31b460743ac0443321f1c1b01438e1aa210ee79637a940bb5` (`SAME`)
  - `experiments/phase1b_tracka_manifest_spec.py`: `b2a059fe9f6a502c333c7fea819a5418239d49ca121f2fefd34355bfbeff8dbe` (`SAME`)
  - `experiments/run_phase1a_tracka_cluster.py`: `6606ac5c7b142dea66f78e3d453374890c6b64ad7c2687028d5c6b2dfab0f943` (`SAME`)
  - `experiments/run_phase1b_tracka_cluster.py`: `51dc8bdcbe8165f719af80075243d66bb0b6a2aa2046f152f99b52e6b97e8b5e` (`SAME`)
  - `src/benchmarks/track_a_2sp_cflp.py`: `7038e130513d8c12858cef4bd9a170e481f56e316f61fc434c7c7b5de4ce0c5c` (`SAME`)
  - `src/benchmarks/track_a_phase1a_adapter.py`: `f310891c807a6b336c3178bc2b71a33468fd30e086185870839ab97dc9da43bf` (`SAME`)
  - `src/stalactite/calibration.py`: `55d16616dd06a94208c69ce5ccbf20757fb07344fd3612bdec647cdef11774f8` (`SAME`)
  - `src/stalactite/explicit_cuts.py`: `32f0b330dbfe1eedf707568ea5d18d8d8a3f893473e77add7457dd56590a0bc8` (`SAME`)
  - `src/stalactite/monotone_relaxation.py`: `0f642d60085a82f9e5ac807419c64a052602a324a1215fe6f83e2b88703551af` (`SAME`)
  - `src/stalagmite/l1_parametric_law.py`: `8991861d6879de2b2dfc5d9f1758838ee89d734784b3f3c601a8a4b85857f5cb` (`SAME`)
  - `src/stalagmite/l2_neural_cfm.py`: `e7139bd8a1f306f648f07aa25dd1ab67055eb83d2aa7d99cfb4bdf496a9daf40` (`SAME`)
- **Historic Scientific Manifest (`experiments/phase1b_tracka_frozen_manifest.json`)**: **100% UNCHANGED** (`c49674814f8ad2e92b50853395a8c69ca39b4f9da96a24ea83158d44514348f5`, content `3099742f03a57b91e173b2ccaf549b50599cfe582874fc1cf15227c229723b7b`).

### 2.2 Updated Launch-Binding Receipt & Verification

Regenerated cleanly on top of clean Commit 7A-Code (`23d74a8057858202526b7c5e568592ad88d28add`, `working_tree_has_round6_patches: false`):

| Object | Verified Value |
|---|---|
| `launch_binding_file_sha256` | `0c6a7de0d168da75c2380da2e850fe6b73b1c5e504fe271faf015b69f12e32ed` (`25,152 B < 100 KB`) |
| `binding_body_sha256` | `f0a8af8a6f8159482488b23ec93dfb0a9342783061f98f4915475b9841df34b4` |
| `combined_core_modules_sha256` | `36a263218afa06eb9c32d7d726e50fd71a8a8f4137031dabf4b190da696d45bd` (`12/12` verified) |
| `canonical_11520_keys_sha256` | `0985b824adbfe1cd5472148bf931250da3c4e92aab93763b529ec82fbe36dbf0` (UNCHANGED) |
| `canonical_11520_plan_sha256` | `499779483aa5d44785efada726a9a53ae2acc7cd205af9e03179973a8a1092bb` (UNCHANGED) |

- **Tests**: Added 2 parametrized regression tests in `tests/test_round6_r5_1_and_r5_2.py` (`test_round7a_default_2p0s_teardown_buffer_symmetric_across_all_4_arms` at `22.20s` and `23.95s`); `119/120` passed before regenerating `phase1b_tracka_launch_binding.json` (sole failure was the pre-regeneration hash guard catching `tracka_dynamic_protocol.py`), and after Commit `23d74a80` + `--write-launch-binding`, `dispatch_phase1b_tracka.py verify-binding` passed **`12/12`** and all `tests/test_round6_r5_1_and_r5_2.py` tests passed (`100%`).

---

## 3. Complete Aborted-Cost Accounting & Clean Stage-3 Relaunch Governance (`phase1b_tracka_v2`)

Per `AGENTS.md` and `R6-P1-3` (*preserve completed work, failures, and fees; never hide or zero aborted costs; never mix heterogeneous Stage-3 timing regimes*):

### 3.1 Exact Aborted Attempt-1 Wall-Clock Costs (`t227237/t227238/t227240`, `t227239` queued-cancelled)

| Task ID | Node | Shard Range | Elapsed Wall (s) | Effective Workers (`min(w,16)`) | Exact R6-P1-3 Billable (`eff*wall`, h) | Conservative Declared Slots (`decl*wall`, h) |
|---|---|---|---:|---:|---:|---:|
| `t227237` | `node002` | `[0, 381)` | `977.932` | `16` (decl `39`) | `4.34636311` | `10.59426008` |
| `t227238` | `node004` | `[381, 732)` | `1005.217` | `16` (decl `36`) | `4.46763116` | `10.05217011` |
| `t227240` | `node003` | `[1142, 1152)` | `1033.384` | `1` (decl `1`) | `0.28705098` | `0.28705098` |
| `t227239` | — (cancelled `queued`) | `[732, 1142)` | `0.000` | `0` | `0.00000000` | `0.00000000` |
| **Attempt-1 Total** | — | — | — | — | **`9.10104525 h`** | **`20.93348117 h`** |

### 3.2 Clean Relaunch Isolation (`phase1b_tracka_v1` Archived Read-Only $\rightarrow$ `phase1b_tracka_v2` Clean Stage 3)

1. **`phase1b_tracka_v1` stays 100% read-only archived on the cluster** (preserving its `1,200` Attempt-1 arm-runs, `budget_contract_failure_latch.json`, and `failed_health_gate` ledger permanently).
2. **`phase1b_tracka_v2` reuses completed, 0-failure Stage 1A (`960/960`), Stage 1B (`288/288`), Stage 2 (`8/8` archives + 24 split `.pkl`), and the 17 Stage 1A/1B/2 shard receipts verbatim** (server-side copy/link; ZERO scientific rerun of Stages 1A/1B/2!).
3. **`phase1b_tracka_v2` runs ALL `1,152` Stage-3 target blocks (`11,520` arm-runs) cleanly from scratch** under the single uniform `LEARNING_TEARDOWN_BUFFER_SEC = 2.00s` (ZERO mixing of `0.50s` and `2.00s` Stage-3 results!).
4. **Full Campaign Budget Reconciliation Strictly Inside `130.0 core-hours`** (carrying forward BOTH Stage 1A/1B/2 AND Attempt-1 aborted Stage-3 cost into `phase1b_tracka_v2`'s `Phase1BAdmissionGate` ledger before submitting Stage 3!):
   - **Under exact R6-P1-3 `eff_workers * wall` carryover (`9.10104525 h`)**:
     - Prior carried spend: `10.12862507 + 9.10104525 = 19.22967032 h`
     - Plus worst-case Stage-3 reservation (`97.6000 h`): **`116.82967032 h <= 130.0 h`** (`13.17 h` reservation headroom!)
     - Empirical projected actual Stage-3 cost (`11,520` arm-runs at measured `26.64 core-sec/arm-run` $\approx$ `85.2 h`): projected grand total **`~104.4 h <= 130.0 h`** (`~25.6 h` actual headroom!).
   - **Even under ultra-conservative declared-slot carryover (`20.93348117 h`)**:
     - Prior carried spend: `10.12862507 + 20.93348117 = 31.06210624 h`
     - Plus worst-case Stage-3 reservation (`97.6000 h`): **`128.66210624 h <= 130.0 h`** (`1.34 h` reservation headroom; projected actual grand total `~116.3 h <= 130.0 h`!).
   - Note also: carrying Attempt-1 aborted cost into `phase1b_tracka_v2`'s `spent_core_hours` guarantees `ledger_spent_ch >= shard_billable_ch` by $\ge 9.10\text{h}$, so `aggregate_phase1b_results` automatically reports the full campaign total (including Attempt 1!) in `authoritative_total_core_hours` AND avoids Round 7's non-blocking P2 `1e-8` rounding discrepancy!

---

## 4. Narrow Sign-Off Request for ChatGPT `6 Pro` Max

No re-litigation of the 11 untouched Round-7 signed modules or the frozen scientific manifest is needed. Please confirm ONLY these three narrow points:

1. **Engineering Buffer Amendment**: Is `LEARNING_TEARDOWN_BUFFER_SEC: 0.50s -> 2.00s` (`learning_work_cutoff = 22.00s` symmetrically across all 4 $B_0$-protected arms; Commit `23d74a8057858202526b7c5e568592ad88d28add`, updated launch binding `0c6a7de0d168da75c2380da2e850fe6b73b1c5e504fe271faf015b69f12e32ed`) accepted as a valid engineering calibration with zero scientific bias?
2. **Stage-3 Relaunch & Accounting Basis**: Do you approve reusing Stage 1A/1B/2 verbatim in clean `phase1b_tracka_v2` (archiving `phase1b_tracka_v1` read-only, ZERO mixing of `0.50s` and `2.00s` Stage-3 runs), and which Attempt-1 aborted-cost carryover basis do you prefer recorded in `phase1b_tracka_v2`'s `Phase1BAdmissionGate` ledger (`9.10104525 h` exact `eff_workers * wall_sec` matching R6-P1-3 shard receipts, or `20.93348117 h` conservative scheduler declared-slot upper bound — both fit strictly $\le 130.0\text{ h}$)?
3. **Verdict**: Please emit explicit YAML `verdict: phase1b_stage3_go` (`phase1b_launch_authorized: true`) so we can immediately re-sync `23d74a80` to `node001–node006` and execute clean Stage 3 (`1,152` blocks / `11,520` arm-runs).
