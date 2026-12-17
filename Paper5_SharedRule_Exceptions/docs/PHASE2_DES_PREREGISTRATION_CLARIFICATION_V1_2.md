# Paper 5 · Study 2 · Pre-Confirmation Release Clarification v1.2

**Status:** Frozen pre-confirmation release record (`0` confirmation outcomes simulated; both `--unlock-confirm-opt` and `--unlock-confirm-eval` remain unused at issuance)  
**Date:** 18 December 2026  
**Parent specifications:** `docs/PHASE2_DES_PREREGISTRATION_DRAFT.md` (7a8e4fd7), `docs/PHASE2_DES_PREREGISTRATION_AMENDMENT_V1_1.md` (493c1023)  
**Frozen code commit:** `17f6415256e95506bbe75556fb34994c1694c907` (`source_sha256 = 6b78d9c7e9fd6e9c30de22eed870a48e9ef2348317d94b04586275b87f661360`)  
**Bound development freeze manifest:** `study2_dev_freeze_manifest.json` (`dev_freeze_digest = 87a48eccc063d718359cb596d3b0edaa7012d7ddbfc4b5d38de0de0c57defc93`, `R_opt = 64`, `N_eval = 4,096`, `worst_precision_ratio = 0.122653`)

This versioned pre-confirmation clarification formally resolves the single preregistration ambiguity (`P0-1`) and three reporting/budget disclosures (`P1-1..P1-3`, `P2-1..P2-4`) surfaced by the independent Tier-1 read-only release audit (`workflow/03_diagnosis/batch_006_phase2-des-core-and-dev-calibration/02_tier1_p2_freeze_audit.md`) WITHOUT modifying any frozen simulation code, rerunning the completed 11,042,816-pair development calibration, or accessing any confirmation outcome.

---

## 1. Resolution of P0-1: Exposure-Specific Shared Fitting Budget (`f`)

- **Prior ambiguity:** Amendment v1.1 §5 line 90 stated *"Tune one $f$ per intervention, library and batch on dev, held common across fitted inspectors"*, whereas §5 lines 88 and 123 prescribed re-optimizing adaptive policies when the price-to-exposure ratio $c_j / F$ changes and ranking candidates by mean total cost at the declared deployment exposure $H_{\text{deploy}} \in \{365, 3650, 36500\}$.
- **Adopted pre-confirmation rule:** Each `(intervention, library, batch_size, H_deploy)` cell selects its single frozen fitting budget $f \in \{4, 16, 32\}$ (rounded up to a full batch) via 2-fold whole-tranche development validation ranked by `FitOnly` mean total cost at that cell's exposure $H_{\text{deploy}}$. Within every cell, `FitOnly` and all fitted inspectors (`SharedRule-Inspect-Certified`, `SharedRule-Inspect-EB-CS`, `SharedRule-Inspect-VA`, `SimultaneousReuse-Certified`) share the **exact same $f$ and physical fit prefix**.
- **Exact frozen differences across horizons (7 of 18 `(intervention, library, batch)` triples in `87a48ecc...`):**
  - `B-dev-b1`, `B-dev-b4`: `f = 4` at `H = 365, 3650`; `f = 16` at `H = 36500`.
  - `E-original-b1`, `E-original-b4`: `f = 4` at `H = 365`; `f = 16` at `H = 3650, 36500`.
  - `P-original-b1`, `P-original-b4`: `f = 4` at `H = 365`; `f = 16` at `H = 3650`; `f = 32` at `H = 36500`.
  - `P-original-b16`: `f = 4` at `H = 365, 3650`; `f = 32` at `H = 36500`.
  - On the **primary cell (`B-dev-b4-H3650`)**, `f = 4` agrees identically with `H = 365`.

---

## 2. Resolution of P1-3: Pooled Comparator Inspection-Cap Scope

- **Adopted pre-confirmation rule:** All sampling policies strictly obey the common `2,080`-pair per-network total maximum (`TOTAL_CAP = 2080`). The heuristic economic spending cap $n^{\text{cap}}_j = b\lfloor\min(2048, F\cdot 0.01 K_{\text{size}}/c_j)/b\rfloor$ governs the shared-rule and transfer-plus-inspection arms (`SharedRule-Inspect-*`, `BestDevRule-Inspect-*`, `SimultaneousReuse-Certified`). Like `DirectLocal-*` and `ContextualRS-DES`, `PooledPlusLocalOverride-DES` is explicitly **exempt** from $n^{\text{cap}}_j$ and may spend up to the common `2,080`-pair per-network cap so that it serves as an uncrippled, strong pooled benchmark.

---

## 3. Resolution of P1-1, P1-2, P2-1..P2-4: Enriched Reporting & Portability Record

1. **Statistical Protection Scope (`P1-1`), Reuse Overshoot (`P2-2`), and Distinct vs. Oriented Site Counts (`P2-3`):** Preserving frozen commit `17f64152`'s `source_sha256` intact, all confirmation analyses will be paired with the read-only enriched reporter `scripts/study2_enriched_report.py`, which reads the immutable sealed decision files and `study2_confirm_report.json` to emit:
   - explicit `target` (`raw_D_positive` vs `materiality_Z_s_positive`), `protection_scope` (`conditional_on_fit`, `unconditional_over_fit_and_inspection`, `local_per_site`, `none`), `statistical_status`, and `alpha_j` alongside every scored arm;
   - separate `within_crossing_batch_overshoot = (-first_crossing) % batch_size` and `mandatory_fit_tail` for `SimultaneousReuse-Certified`;
   - separate `distinct_network_intervention_sites` alongside oriented `(network, intervention, sign)` site counts.
2. **Development Power-Audit Report (`P1-2`):** Generated directly from the archived 32-network development evaluation bank (`393,216` pairs, zero new simulations) and committed as `docs/STUDY2_DEV_POWER_AUDIT_17f64152.md` (covering all 80 eligible dev sites: original Lemma 3 & tightened Lemma 3A $D$ ratios, both oriented $Z_s$ scales, zero-variance flags, and Lemma 3B power ceilings across $H \in \{365, 3650, 36500\}$).
3. **Cross-glibc 1-ULP Informational Portability (`P2-1`) & Measured Runtime (`P2-4`):** Confirmed benign across all `5,760` screening entries (`0` decision discrepancies, minimum margin `0.071567` from `0.5`; cluster homogeneous `verify_freeze(production=True)` checked across `node001–node006`). Cluster scheduling uses measured dev speed (`18.00 ms/pair`, `55.22 CPU-hrs` for `11.04M` pairs) while holding normalized economic reference prices (`c_* = 6.12654...`) strictly unchanged.
