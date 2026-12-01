# Verdict: needs_targeted_fix

**I do not authorize the Study 2 confirmation run at commit b69ce6c40d31a3ca7c6936a1d21b30f71f4d6615.**

The revised study is worth conducting, and the central **OptSet conservative-upper-bound argument is valid**. The reasons for withholding authorization are concrete:

1. **The two-archive fallback loads reference bounds from the wrong instances.**
2. **An undefined interaction-test $p$-value can be converted into a significant Holm rejection.**
3. The launch command, paid-budget enforcement, deadline handling, and complete-cohort validation still have execution gaps.
4. The calibrated LP comparator does not receive the same available witness fallback as the proposed method.
5. Several development claims describe a different algorithm or predictor configuration from the frozen confirmation method.

These findings form **two new P0 defects and five finite P1 closure groups**. They do not require another benchmark search, another development screening campaign, or changes to sealed Study 1 and Round-9 results.

## Audit basis and limits

I inspected the fixed-commit versions of all five requested code/test files, the associated development-probe scripts, and the seed manifests. The five supplied attachments match their corresponding committed contents.

I checked the **120 arm-by-split aggregate rows** in the four development summaries. I found no internal contradictions in the counts, endpoint ordering, delivery rates, or reference-discovery inequalities. Those summaries do not contain the raw paired observations needed to independently recompute development significance.

I also reproduced the blocking reference-index and statistical defects using extracted source functions and synthetic inputs. **I ran no scientific solver experiments and touched no confirmation seeds.** I did not independently rerun the complete nine-test suite: the inspection environment lacks highspy and PyTorch. Your reported nine passes therefore remain reported execution evidence, supplemented here by independent source inspection and solver-free counterexamples.

---

# 1. Closure of the original P0s and P1 groups

The claim that **all nine groups are fully closed** is not supported by this snapshot. Several important repairs are correct and should be signed off; others remain partial.

| Original item | Status | Source-level assessment |
| --- | --- | --- |
| **P0-1 — discrete ties and zero threshold** | **RESOLVED** | Statistical stopping now requires kappa > 0.0 and strict g_hat < kappa. The plateau counterexample no longer triggers. |
| **P0-2 — calibration/deployment monitoring mismatch** | **PARTIAL** | Shared live monitoring, preprocessing, causal replay, and conservative discovery logging are implemented. The stronger assertion that 120-second calibration and 30-second deployment have an identical monitored prefix remains an assumption requiring an explicit execution contract; the supplied tests do not establish the claimed “bit-for-bit” invariance. I classify this remaining qualification as P1, not a newly reproduced P0. |
| **P0-3 — backdated decisions and post-stop incumbent substitution** | **RESOLVED** | Prior-state replay, inference-completion timestamps, immutable receipts, and atomic stop-state preservation close the old counterexample. |
| **P1-1 — clocks, preprocessing, diagnostics, gap denominator** | **PARTIAL** | The gap-denominator conversion and post-arm diagnostic separation are correct. Several LP helpers still pass a residual budget calculated **before model construction**, permitting a new solve after the absolute deadline. |
| **P1-2 — endpoint/reference uncertainty/OOD/B0 semantics** | **RESOLVED** | GOOD/BAD/AMBIGUOUS, the penalized primary endpoint, immutable first-receipt evaluation, and forward-only B0 handling are implemented coherently. |
| **P1-3 — comparator fairness and attribution** | **PARTIAL** | The new confirmation arms correctly share the EB ensemble. However, the LP comparator lacks the same verified-witness fallback, and the Witness arm uses continuous thresholds while OptSet uses a coarse grid. |
| **P1-4 — estimands, IUTs, multiplicity, statistical unit** | **PARTIAL** | The four-hypothesis structure and target-level averaging are substantially correct. The new NaN/Holm defect is P0; missing-cohort acceptance and test-dependent tier selection also remain. |
| **P1-5 — paid budget and seed discipline** | **UNRESOLVED as an execution guarantee** | The explicit seeds are correct and disjoint. The gate reserves nominal arm-seconds rather than actual paid allocation, accepts missing receipts, is not consumed by Stage 3, and does not safely settle failures/retries. |
| **P1-6 — LR padding, equivariance, nonemptiness, taxonomy** | **RESOLVED for the original findings** | The earlier qualifications are present. The newly introduced OptSet theorem needs the separate precision and probability-contract corrections below. |

The repaired CS trigger is at [conformal_early_stopping.py:904–905](https://github.com/erzhu419/KG_op/blob/b69ce6c40d31a3ca7c6936a1d21b30f71f4d6615/Bidirectional_Meta_Pruner/src/baselines/conformal_early_stopping.py#L904-L905). Its causal replay and atomic-state handling are at lines 950–972 and 1108–1112. The revised endpoint evaluation is in [study2_audit.py:133–221](https://github.com/erzhu419/KG_op/blob/b69ce6c40d31a3ca7c6936a1d21b30f71f4d6615/Bidirectional_Meta_Pruner/src/baselines/study2_audit.py#L133-L221).

**The original repairs deserve credit. They do not establish correctness of the newly added confirmation orchestration.**

---

# 2. Two new P0 defects

## V2-P0-1 — Tier-B silently binds targets to unrelated source-instance references

### Exact cause

Stage 1 builds the default **three-archive** manifest. Its target records begin at item index 360.

Stage 3 instead executes:

Python

`mf = build_confirmation_manifest(family, n_archives=n_archives)`

When n_archives=2, the rebuilt target indices begin at **240**. _eval_block then loads the Stage-1 reference by this new index.

The relevant locations are:

- Manifest indexing: [run_optionc_study2_confirmation.py:146–228](https://github.com/erzhu419/KG_op/blob/b69ce6c40d31a3ca7c6936a1d21b30f71f4d6615/Bidirectional_Meta_Pruner/experiments/run_optionc_study2_confirmation.py#L146-L228).
- Stage-1 manifest: line 333.
- Reference lookup: lines 787–790.
- Tier-dependent reconstruction: [lines 1048–1051](https://github.com/erzhu419/KG_op/blob/b69ce6c40d31a3ca7c6936a1d21b30f71f4d6615/Bidirectional_Meta_Pruner/experiments/run_optionc_study2_confirmation.py#L1048-L1051).

### Reproduced mapping

| Family | Target being evaluated under Tier-B | Reference actually loaded |
| --- | --- | --- |
| MCNF | Seed 41100000, reassigned item 240 | Seed 41002000, archive 2, training item 0 |
| MMCN | Seed 42100000, reassigned item 240 | Seed 42002000, archive 2, training item 0 |

This contaminates $L_{\mathrm{ref}}$, $U_{\mathrm{ref}}$, GOOD/BAD classification, $Y_{\mathrm{primary}}$, discovery times, witness retention, and reference-based diagnostic gaps.

**This is a scientific P0, not a bookkeeping imperfection.**

### Minimal repair

Use **one immutable canonical manifest**. Tier-B may filter evaluation blocks to archives $\{0,1\}$; it must never renumber targets or change their reference keys.

On every reference load, assert at least:

Python

`ref["item"]["seed"] == target_item["seed"]
ref["item"]["instance_id"] == target_item["instance_id"]
ref["item"]["role"] == "target"`

Bind family and manifest identity as well. A deliberate foreign-reference fixture must fail before an arm executes.

---

## V2-P0-2 — NaN can become a significant Holm rejection

### Exact cause

The interaction test calls Welch’s test without handling the zero-variance case:

Python

`res = stats.ttest_ind(s3, s2, equal_var=False, alternative="greater")`

The resulting $p$-value is passed to holm_step_down, whose adjustment contains:

Python

`p_adj = min(1.0, max(running_max, (m - rank) * float(p_values[name])))`

With NaN as the second argument, Python’s max can retain running_max. An undefined $p$-value therefore inherits a preceding small adjusted value.

Sources:

- Welch interaction: [run_optionc_study2_confirmation.py:1270–1293](https://github.com/erzhu419/KG_op/blob/b69ce6c40d31a3ca7c6936a1d21b30f71f4d6615/Bidirectional_Meta_Pruner/experiments/run_optionc_study2_confirmation.py#L1270-L1293).
- Holm implementation: [study2_audit.py:481–499](https://github.com/erzhu419/KG_op/blob/b69ce6c40d31a3ca7c6936a1d21b30f71f4d6615/Bidirectional_Meta_Pruner/src/baselines/study2_audit.py#L481-L499).

### Reproduced counterexample

I supplied 48 synthetic targets per profile:

- Every relevant full-domain baseline has $Y=20$.
- OptSet EB and Equiv have $Y=5$.
- Localized discovery is 1 second; full-domain discovery is 10 seconds.
- These values are identical across the two profiles.

Thus the three Profile-III hypotheses have positive effects, but the interaction is exactly zero:

$$
s_{\mathrm{III},b}=15,\qquad
s_{\mathrm{II},b}=15,\qquad
\overline s_{\mathrm{III},b}-\overline s_{\mathrm{II},b}=0.
$$

The actual extracted code produced:

纯文本

`H_cross:
  interaction_diff_s: 0.0
  p_one_sided_t: NaN
  holm_adj_p: 0.0
  reject_at_alpha: true`

**The runner can declare the preregistered interaction confirmed when the observed interaction is exactly zero.**

### Minimal repair

1. Handle degenerate interaction samples explicitly. Equal constant savings imply **no rejection**, with $p=1$.
2. Validate every component $p$-value as finite and in $[0,1]$, **before both IUT aggregation and Holm**.
3. Treat unexpected nonfinite values as an analysis failure requiring investigation.
4. Serialize diagnostic infinities with an explicit status/null representation; never allow a nonfinite statistical value to pass silently through the confirmation decision.
5. Add the identical-profile counterexample and direct nonfinite-input tests.

Do not repair this by dropping H_cross from the family.

---

# 3. Theorem 2(b): the central construction passes, with precise amendments

## 3.1 The conservative minimum is valid

Let the frozen, measurable nested domains satisfy

$$
R_0(C)\subseteq \cdots\subseteq R_{M-1}(C)
=\{0,1\}^{d_b}.
$$

Assume $0<z^\star(C)<\infty$, and define $f(y;C)$ as the full recourse value, with $+\infty$ for an infeasible binary configuration. Let

$$
\mathcal K(C;r_c)
=
\{y:f(y;C)\le(1+r_c)z^\star(C)\},
$$

and

$$
m^\star(C)
=
\min\{m:\mathcal K(C;r_c)\cap R_m(C)\neq\varnothing\}.
$$

If a restricted probe produces an original-problem feasible witness with

$$
U_i\le(1+r_c)L_{\mathrm{ref},i},
\qquad
L_{\mathrm{ref},i}\le z^\star(C_i),
$$

then its returned index satisfies

$$
m_i^{\mathrm{probe}}\ge m_i^\star.
$$

A verified reference witness gives another upper bound,

$$
m_i^{\mathrm{wit}}\ge m_i^\star.
$$

Consequently,

$$
\boxed{
\bar m_i
=
\min\{m_i^{\mathrm{probe}},m_i^{\mathrm{wit}}\}
\ge m_i^\star.
}
$$

When neither route supplies a smaller certified domain, returning $M-1$ is safe.

**This requires neither a unique optimum nor monotonic finite-time solver success.**

A failed probe at index $m$ does not prove that a tighter domain would also fail within its cap. Binary search can therefore miss a tighter successful domain. That affects efficiency, not validity: the returned index remains supported by an actual accepted witness or the conservative fallback.

The production search has this structure in [mcnf_localization.py:1077–1118](https://github.com/erzhu419/KG_op/blob/b69ce6c40d31a3ca7c6936a1d21b30f71f4d6615/Bidirectional_Meta_Pruner/src/stalactite/mcnf_localization.py#L1077-L1118).

## 3.2 Replace the proof’s unnecessary computational exchangeability assertion

The preregistration currently argues that wall-time-capped computed scores are deterministic functions of $(C_i,\mathcal H_{\mathrm{trn}})$, hence exchangeable. Runtime jitter and execution-dependent truncation make that assertion unnecessarily fragile.

Use the stronger proof based on **ideal-score dominance**.

Conditional on frozen training information, suppose

$$
m_1^\star,\ldots,m_n^\star,m_{\mathrm{new}}^\star
$$

are exchangeable. Since every computed calibration index satisfies $\bar m_i\ge m_i^\star$,

$$
\bar m_{(k)}\ge m^\star_{(k)}.
$$

Therefore,

$$
\begin{aligned}
\Pr\!\left(
\mathcal K(C_{\mathrm{new}};r_c)
\cap R_{\bar m_{(k)}}(C_{\mathrm{new}})
\neq\varnothing
\mid\mathcal H_{\mathrm{trn}}
\right)
&=
\Pr\!\left(
m^\star_{\mathrm{new}}\le\bar m_{(k)}
\mid\mathcal H_{\mathrm{trn}}
\right)\\
&\ge
\Pr\!\left(
m^\star_{\mathrm{new}}\le m^\star_{(k)}
\mid\mathcal H_{\mathrm{trn}}
\right)\\
&\ge\frac{k}{n+1}.
\end{aligned}
$$

This proof does **not** require exchangeability of the computational upper bounds themselves. Their validity is pathwise.

For the planned $n=60,\delta=0.05$,

$$
k=\lceil61(0.95)\rceil=58,
\qquad
\frac{58}{61}\approx0.95082.
$$

Discrete ties are harmless because the retention event uses the inclusive inequality $m^\star_{\mathrm{new}}\le\hat m$. For the general theorem, explicitly define $k=n+1$ to mean full-domain fallback.

## 3.3 The acceptance predicate currently violates the exact 1% premise

The implementation uses:

Python

`thresh = (1.0 + r_cut) * l_ref + 1e-6`

at [mcnf_localization.py:1022](https://github.com/erzhu419/KG_op/blob/b69ce6c40d31a3ca7c6936a1d21b30f71f4d6615/Bidirectional_Meta_Pruner/src/stalactite/mcnf_localization.py#L1022). The reference-witness flag similarly permits R_CUT + 1e-9 at confirmation-runner line 316.

A mocked execution of the actual helper accepts

$$
L_{\mathrm{ref}}=z^\star=1,\qquad U=1.0100005,
$$

although the exact 1% threshold is $1.01$.

This is a **localized P1 precision defect**. I am not claiming a material empirical effect at your cost scales; I am saying the implemented predicate does not imply the stated theorem premise.

Use one consistent conservative comparison:

$$
U^{\mathrm{upper}}
\le
(1+r_c)L_{\mathrm{ref}}^{\mathrm{lower}}.
$$

Remove positive acceptance slack, or explicitly propagate a justified numerical allowance through both the retention and final-quality contracts.

## 3.4 The final contract is a marginal false-issuance bound

For the restricted solver’s upper-bound-denominator gap,

$$
\frac{U-L_R}{U}\le\varepsilon_R,
$$

the composition is correct:

$$
U
\le\frac{L_R}{1-\varepsilon_R}
\le\frac{z_R^\star}{1-\varepsilon_R}
\le\frac{1+r_c}{1-\varepsilon_R}z^\star.
$$

Thus

$$
\varepsilon_R
=
\frac{r_t-r_c}{1+r_t}
=
\frac1{102}
$$

gives $r_c=1\%$, $r_t=2\%$.

But replace “guarantee whenever issued” with the precise statement

$$
\boxed{
\Pr\!\left(
\mathrm{issued}
\ \land\
U>(1+r_t)z^\star
\mid\mathcal H_{\mathrm{trn}}
\right)
\le\delta_{\mathrm{cut}}.
}
$$

It does not generally imply a 5% error probability **conditional on issuance**.

## 3.5 Theorem 4 remains defensible within its stated scope

The revised capped discovery-floor result is sound. It constrains stopping rules applied to a fixed incumbent trajectory. Localization changes that trajectory and therefore can improve discovery without contradicting the theorem.

One remaining wording correction: an issued certificate’s time is bounded below by its own qualifying discovery time **on the event that the certificate is correct**. A statistical false certificate can precede true-quality discovery.

Theorem 2(b) is a useful **constructive calibration result**. Its mathematical validity is an order-statistic dominance argument closely related to your existing conservative-witness theorem. Present its novelty through the practical oracle, handling of alternative near-optimal configurations, cost, and controlled empirical contribution.

---

# 4. Execution and budget: finite repairs still required

## 4.1 stage3-eval currently does nothing

The CLI registers stage3-eval, but main() has no corresponding dispatch branch.

- Registration: confirmation runner lines 1339–1348.
- Dispatch chain: [lines 1373–1397](https://github.com/erzhu419/KG_op/blob/b69ce6c40d31a3ca7c6936a1d21b30f71f4d6615/Bidirectional_Meta_Pruner/experiments/run_optionc_study2_confirmation.py#L1373-L1397).

A solver-free stub invocation parses successfully, exits successfully, and records **zero calls to run_stage3_eval**.

Add the dispatch together with mandatory launch-receipt validation. Merely adding an elif would leave the budget authorization bypass intact.

## 4.2 The claimed 60-hour reservation is not a paid-allocation bound

The gate reserves

$$
3\times72\times10\times2\times30/3600=36\text{ h}.
$$

That is the sum of nominal arm budgets. Your accounting contract charges allocated workers times elapsed wall time.

Consider the runner’s default 16 workers, one shard per family, and 216 blocks per family. Even with exactly 300 seconds per block and zero overhead,

$$
C_{\mathrm{paid,family}}
=
16\left\lceil\frac{216}{16}\right\rceil
\frac{300}{3600}
=
18.6667\text{ h}.
$$

Two families require **37.3333 h**, not 36 h. At the permitted offline boundary of 24 h, the gate can authorize **61.3333 h**.

Furthermore, lines 975–978 execute a post-arm diagnostic LP for each of three coordinate arms. Their ten-second limits permit another **3.6 nominal core-hours** over 432 blocks, before model construction and allocation inefficiency. Separating these diagnostics from the endpoint timer is correct; omitting them from a worst-case paid reservation is not.

The gate and charging code are at [runner:733–775](https://github.com/erzhu419/KG_op/blob/b69ce6c40d31a3ca7c6936a1d21b30f71f4d6615/Bidirectional_Meta_Pruner/experiments/run_optionc_study2_confirmation.py#L733-L775) and lines 1048–1079.

A valid reservation must use the actual shard plan, for example

$$
C_{\mathrm{reserve}}
\ge
\sum_s
W_s
\left\lceil\frac{N_s}{W_s}\right\rceil
\frac{T_{\mathrm{block,max}}}{3600}
+
C_{\mathrm{startup/settlement}},
$$

with an enforceable block/shard bound and separately reserved diagnostics.

### Other defects in the same budget group

- Two nonexistent work directories produce zero receipts and authorize the full cohort.
- Stage 3 never reads the gate receipt.
- --time-limit can differ from the 30 seconds assumed by the gate.
- Fixed receipt filenames are overwritten on retries.
- Exceptions before settlement can consume allocation without producing a receipt.
- Stage 2D has no receipt.
- The offline stages themselves lack a complete admission/settlement mechanism enforcing the overall cap.

**Minimal closure:** reuse the reservation, failure-latch, and append-only settlement discipline already developed for Phase 1B. Bind code, manifest, archive IDs, arms, time limits, shard plan, and remaining budget. Missing or inconsistent receipts must deny dispatch.

## 4.3 Residual LP deadlines are stale

The affected helpers include:

- [study2_audit.py:249–253, 266–270, 293–297](https://github.com/erzhu419/KG_op/blob/b69ce6c40d31a3ca7c6936a1d21b30f71f4d6615/Bidirectional_Meta_Pruner/src/baselines/study2_audit.py#L249-L297).
- mcnf_localization.py:83–95, which has the same pre-build residual-budget pattern.
- conformal_early_stopping.py:160–198, which can build a model before checking an already-expired deadline.

The reproduced helper sequence is:

纯文本

`entry time:       29.9
absolute deadline:30.0
model build:       0.2
LP starts:        30.1
LP time limit:     0.1
result returns:   30.2`

The outer receipt logic prevents this example from becoming a false in-budget certificate. It remains a paid-time and execution-contract defect.

Recompute remaining time **after model construction and immediately before solver execution**, and reject late service outputs. Charge all elapsed allocation honestly.

## 4.4 Bind the CS common-prefix premise accurately

Using one controller repairs the previous unmonitored-replay defect. It does not prove that changing preprocessing and HiGHS time limits from 120 to 30 seconds leaves the monitored trajectory unchanged.

The longer calibration horizon is not intrinsically invalid: under a common trajectory, its longer running minimum is conservative. The unresolved point is the **common trajectory**.

Before launch, either:

- bind a horizon-independent underlying solver/preprocessing procedure with external truncation; or
- use the same monitored horizon for calibration and deployment, recording unsuccessful calibration discovery conservatively.

If you retain the current engineering arrangement, state the prefix condition explicitly and provide the claimed validation receipt with its limited scope. Remove the unconditional “bit-for-bit identical” assertion. A finite validation cannot establish universal solver prefix invariance.

---

# 5. Four-hypothesis Holm family: sound architecture, incomplete implementation safeguards

## 5.1 The IUT composition is correct

For valid component $p$-values, the specified hypotheses are implemented coherently:

| Hypothesis | Components |
| --- | --- |
| $H_{\mathrm{III},1}$ | Three 25% margin comparisons against Cold, Nearest-Context, and calibrated LP |
| $H_{\mathrm{III},2}$ | Two 25% margin comparisons against CS, plus two discovery comparisons |
| $H_{\mathrm{III},3}$ | Four 25% margin comparisons for the Equiv method |
| $H_{\mathrm{cross}}$ | Two between-profile comparisons of within-target savings |

Taking

$$
p_H=\max_j p_{H,j}
$$

is correct for each intersection alternative. Holm across these four $p_H$ values is appropriate and does not require independence among hypotheses.

The percentage-margin estimand is also correctly implemented:

$$
D_t=0.75\,\overline Y_{t,b}-\overline Y_{t,a}.
$$

The source is [runner:1245–1311](https://github.com/erzhu419/KG_op/blob/b69ce6c40d31a3ca7c6936a1d21b30f71f4d6615/Bidirectional_Meta_Pruner/experiments/run_optionc_study2_confirmation.py#L1245-L1311).

## 5.2 Freeze the cohort before seeing confirmation-target costs

The present offline total includes reference solves for all confirmation targets. That total selects two versus three archives.

Thus the analysis tier is a function of the confirmation sample’s collective solver costs. “We did not inspect objectives” does not make this independent of the test sample.

**The cleanest repair is to lock the archive count before confirmation-target computation.** If a resource-dependent rule is retained, base the decision on information independent of the confirmation sample and reserve target-reference work separately. Avoid selecting the deployed archive collection using its calibration outcomes as well.

## 5.3 Refuse incomplete or unbalanced confirmation data

aggregate_family globs available blocks, and _target_averaged_vectors averages whatever archives are present. The current functions do not enforce the frozen complete grid.

Relevant source: [runner:1087–1113](https://github.com/erzhu419/KG_op/blob/b69ce6c40d31a3ca7c6936a1d21b30f71f4d6615/Bidirectional_Meta_Pruner/experiments/run_optionc_study2_confirmation.py#L1087-L1113).

Before calculating confirmation statistics, require:

- Exact target identities: 48 ID and 12 targets in each OOD slice.
- Exactly the authorized archive IDs for every target.
- All ten arms in every block.
- No duplicates or foreign references.
- The same authorized tier across both families.
- Explicit target IDs retained alongside vectors.

Missing blocks must not silently change the estimand.

## 5.4 Three interpretation corrections

**First, H_cross tests an interaction, not a sign reversal.** Savings of $+8$ seconds in MMCN and $+2$ seconds in MCNF can satisfy it while OptSet wins in both profiles. Call it a **profile interaction** unless you add explicit sign conditions before confirmation.

**Second, the discovery comparison concerns capped expectations.** The code caps discovery at 30 seconds before testing. Write the hypothesis using

$$
E[\min(T_{\mathrm{disc}}^{L_{\mathrm{ref}}},30)]
<
E[\min(T_{\mathrm{disc}}^{U_{\mathrm{ref}}},30)].
$$

It does not establish a per-instance inequality or an uncapped expectation comparison.

**Third, distinguish nominal inference from distribution-free guarantees.** Paired and Welch $t$-tests on 48 capped observations supply conventional approximate inference. Holm preserves validity when its input $p$-values are valid; it cannot make approximate component tests finite-sample distribution-free. The bootstrap tail fractions should remain sensitivity analyses, with no opportunity to select whichever analysis gives a favorable verdict.

---

# 6. Comparator fairness and development evidence

## 6.1 The LP comparator needs the same verified-witness fallback

The proposed coordinate calibration accepts y_ref and verified_1pct, then uses the minimum of the probe and witness bounds.

The LP calibration accepts neither:

- Coordinate method: mcnf_localization.py:1077–1118.
- LP method: [lines 1121–1141](https://github.com/erzhu419/KG_op/blob/b69ce6c40d31a3ca7c6936a1d21b30f71f4d6615/Bidirectional_Meta_Pruner/src/stalactite/mcnf_localization.py#L1121-L1141).
- Confirmation call: runner lines 617–628.

This does not invalidate LP coverage. It can unnecessarily force the comparator to full domain despite an already available qualifying witness.

For the LP family, compute

$$
m_i^{\mathrm{wit,LP}}
=
\min\{m:y_{\mathrm{ref},i}\in R_m^{\mathrm{LP}}(C_i)\},
$$

and use the same conservative minimum. This requires no extra scientific solves.

Also rename “zero-archive calibrated LP” to **training-free LP ranking with calibration**. It uses a calibration archive and should bear that cost.

The ten-second probe cap is **per restricted subproblem**, not per complete calibration item. A coordinate search can call several restricted solves. Document and charge the complete service cost.

## 6.2 The Witness comparison currently changes the threshold grid

Witness-Coord-EB calibrates a continuous gamma score, while OptSet calibrates an index on the frozen grid.

The theorem implies domination relative to the **grid-rounded witness bound**, not necessarily the deployed continuous Witness arm.

For example, a continuous witness threshold just above 3.7 can become 3.8 on the OptSet grid when probes fail. A target coordinate of weight 3.75 can then remain free under OptSet but be fixed by Witness.

Choose one of two honest designs:

1. Use the same grid for a pure calibration-oracle ablation; or
2. Keep the stronger continuous Witness comparator and explicitly acknowledge the additional discretization difference.

Either is defensible. Do not claim pathwise nesting against the continuous comparator, and do not infer solver-time monotonicity from domain nesting.

## 6.3 The reported MCNF self-abstention is not evidence for the new minimum rule

The development OptSet script uses a **probe-only** search. It does not implement the new witness minimum.

The supplied MCNF summary reports

$$
\gamma_{\mathrm{Eq}}=\infty,\qquad
\gamma_{\mathrm{EB}}=\infty,
$$

but also

$$
\gamma_{\mathrm{Witness,Eq}}=2.7349222775680744.
$$

On those same Eq calibration scores, adding the witness fallback would bound the calibrated grid threshold by **2.9**. It therefore cannot reproduce the reported infinite-threshold abstention.

This is visible in [probe_optset_conformal_dev.py:197–247](https://github.com/erzhu419/KG_op/blob/b69ce6c40d31a3ca7c6936a1d21b30f71f4d6615/Bidirectional_Meta_Pruner/experiments/probe_optset_conformal_dev.py#L197-L247) and the [MCNF OptSet summary](https://github.com/erzhu419/KG_op/blob/b69ce6c40d31a3ca7c6936a1d21b30f71f4d6615/Bidirectional_Meta_Pruner/experiments/probe_optset_mcnf_summary.json).

The required correction is documentary:

> Development evaluated the probe-only variant. Confirmation evaluates the conservative minimum of probe and witness bounds; its Profile-II behavior and profile interaction remain untested.

There is no need to reopen development selection to make the desired abstention reappear.

## 6.4 The strongest reported EB separation is not yet a matched-predictor comparison

The selection probe uses a **single EB model** for Coord-Loc-EB and CS-WarmLocPred. The OptSet probe uses a **three-model EB ensemble**.

Therefore these development comparisons change two things:

$$
13.77\text{ s Witness-EB}
\quad\text{versus}\quad
5.77\text{ s OptSet-EB},
$$

and

$$
20.16\text{ s CS-WarmLocPred}
\quad\text{versus}\quad
5.77\text{ s OptSet-EB}.
$$

They do not isolate the OptSet oracle or establish the promised same-ensemble CS comparison.

The supplied MMCN OptSet summary does contain an already matched Equiv-ensemble comparison:

| Method | ID $Y_{\mathrm{primary}}$ |
| --- | --- |
| Witness-Coord-Equiv-Ens | 8.1397 s |
| OptSet-Coord-Equiv | 8.2125 s |

That comparison does **not** show an OptSet speed gain.

The new confirmation runner correctly shares ens_eb across the relevant arms. Preserve that repair and allow confirmation to determine whether the set-level oracle contributes additional value. Sources: [selection probe](https://github.com/erzhu419/KG_op/blob/b69ce6c40d31a3ca7c6936a1d21b30f71f4d6615/Bidirectional_Meta_Pruner/experiments/run_optionc_dev_selection_probe.py#L431-L432), [OptSet probe](https://github.com/erzhu419/KG_op/blob/b69ce6c40d31a3ca7c6936a1d21b30f71f4d6615/Bidirectional_Meta_Pruner/experiments/probe_optset_conformal_dev.py#L337-L338), and [MMCN OptSet summary](https://github.com/erzhu419/KG_op/blob/b69ce6c40d31a3ca7c6936a1d21b30f71f4d6615/Bidirectional_Meta_Pruner/experiments/probe_optset_mmcn_summary.json).

## 6.5 LP fallback counts do not prove structural non-retention

The 11/60 and 20/60 counts mean that the procedure returned full-domain fallback under its finite probe rule. The Boolean result conflates:

- A qualifying witness not found before timeout.
- A proven exclusion.
- No incumbent.
- Other unresolved probe outcomes.

Replace “FAIL 1% optimality” with **“failed to certify a qualifying restricted witness within the probe budget.”**

Likewise, zero LP values having no internal ranking resolution is a plausible structural explanation; these counts alone do not establish that it caused every fallback. Store found/proven-excluded/unresolved status, bounds, and service time for confirmation calibration.

Finally, $0/48$ BAD across a mixture of ID and two OOD distributions is not a single-distribution validation of a 5% risk contract. The OOD results remain useful diagnostics.

---

# 7. OR originality: promising design, but the principal kill-argument survives

**My current assessment is high originality kill-risk for a submission resting on this development packet.** A successful, correctly matched confirmation could reduce that to **medium**. The execution bugs are repairable; the originality assessment rests on the scientific evidence.

The prospective distinction from Clarke–Stellato is meaningful: their method learns a stopping decision from solver state, while your localized search can change the trajectory on which good incumbents are discovered. The published CS formulation indeed centers on learned gap prediction and calibrated early stopping. [proceedings.mlr.press](https://proceedings.mlr.press/v306/clarke26a.html?utm_source=chatgpt.com)

Your strongest potential contribution is therefore:

> A practical, conservative set-level calibration oracle that preserves at least one near-optimal configuration, coupled with evidence that domain restriction improves discovery under a matched quality-risk contract and matched predictive information.

That is a viable research proposition. The current packet has not yet established its most important empirical increment.

### The hostile referee’s strongest remaining argument

> The manuscript’s new theoretical result is a conservative order-statistic construction built on the existing set-retention principle. Its largest claimed development improvement changes both the predictor ensemble and the calibration oracle. The genuinely matched Equiv comparison shows no oracle gain. The calibrated LP comparator receives a weaker fallback procedure, and the claimed second-profile abstention comes from a different algorithm. Consequently, the evidence presently supports useful learned localization on one selected network family, but does not isolate the proposed optimality-set calibration as the source of the advance.

The ten-arm confirmation design can answer much of this criticism after the finite repairs.

However, **OptSet versus matched Witness remains secondary in the four-hypothesis family**. Even rejection of all four primary hypotheses would not, by itself, confirm that the new OptSet oracle improves on single-witness calibration.

Before launch, choose the claim accordingly:

- Keep this comparison secondary and present OptSet as a valid constructive oracle whose incremental computational benefit may be small; or
- If superiority over Witness is central to the OR contribution, include that contrast as a preregistered IUT component within an existing hypothesis.

This needs no additional arm or scientific computation. It changes what the study is entitled to claim.

Preserve the sealed negative CFLP evidence. Preserve the repaired strong baselines. Preserve the possibility that the matched Witness arm wins. Those outcomes are essential to an honest OR paper.

---

# 8. Finite prelaunch closure specification

I would require the following bounded changes before authorization:

| ID | Required closure |
| --- | --- |
| **V2-P0-1** | Canonical target/reference identities across tiers; reject foreign reference records. |
| **V2-P0-2** | Degenerate interaction handling; finite component-$p$ validation before IUT/Holm; no NaN-to-rejection path. |
| **V2-P1-1** | Connect Stage-3 dispatch; enforce a bound launch receipt, actual paid-allocation reservation, complete receipts, and append-only failure/retry settlement. |
| **V2-P1-2** | Close stale LP deadlines and expired-entry work; accurately bind the CS calibration/deployment prefix contract. |
| **V2-P1-3** | Lock the cohort independently of confirmation-target computation; refuse incomplete, duplicated, or unbalanced analysis grids. |
| **V2-P1-4** | Give LP calibration the same verified-witness fallback; resolve or qualify the Witness-grid difference; correct development-variant attribution. |
| **V2-P1-5** | Implement the exact witness acceptance premise; use ideal-index dominance in the proof; state marginal false-issuance and capped-discovery contracts precisely. |

The associated acceptance checks should target these counterexamples. They can be performed with manifest fixtures, fake clocks/services, and synthetic statistical inputs. **Another scientific development campaign is not needed to close this list.**

For the promised break-even analysis, also record calibration-service costs separately now. A combined Stage-2C wall-time total cannot later identify the incremental OptSet-oracle cost without additional assumptions.

The MCNF diagnostic JSON’s Infinity values are a minor portability issue: encode them explicitly in future strict JSON outputs. That issue is not included in the P0 count.

YAML

`verdict: needs_targeted_fix
audited_commit: b69ce6c40d31a3ca7c6936a1d21b30f71f4d6615
study2_confirmation_go: false

p0_count: 2
p0_findings:
  - id: V2-P0-1
    issue: tier_b_targets_load_unrelated_archive_reference_records
  - id: V2-P0-2
    issue: nan_interaction_p_value_can_become_a_significant_holm_rejection

execution_blocking_p1_groups:
  - id: V2-P1-1
    issue: stage3_dispatch_paid_budget_binding_and_complete_settlement
  - id: V2-P1-2
    issue: absolute_deadlines_and_cs_shared_prefix_contract
  - id: V2-P1-3
    issue: pretarget_cohort_lock_and_complete_balanced_analysis_grid
  - id: V2-P1-4
    issue: matched_lp_witness_fallback_and_comparator_provenance
  - id: V2-P1-5
    issue: exact_witness_acceptance_and_theorem_contract_precision

original_findings:
  P0-1: RESOLVED
  P0-2: PARTIAL
  P0-3: RESOLVED
  P1-1: PARTIAL
  P1-2: RESOLVED
  P1-3: PARTIAL
  P1-4: PARTIAL
  P1-5: UNRESOLVED
  P1-6: RESOLVED

theory:
  optset_conservative_minimum_sound: true
  finite_time_solver_monotonicity_required: false
  unique_optimum_required: false
  proof_patch: ideal_index_order_statistic_dominance
  exact_acceptance_predicate_patch_required: true
  guarantee_type: marginal_false_issuance_bound
  four_hypothesis_iut_holm_architecture: sound_subject_to_valid_component_p_values
  h_cross_interpretation: profile_interaction_not_required_sign_reversal

or_originality_kill_risk_after_optionc_v2: high
risk_if_correctly_matched_confirmation_succeeds: medium
new_benchmark_search_required: false
additional_development_selection_campaign_required: false
sealed_study1_and_round9_results: preserve_unchanged

required_prelaunch_fixes:
  - freeze_canonical_reference_keys_and_assert_instance_identity
  - reject_nonfinite_p_values_and_handle_zero_variance_interactions
  - bind_stage3_to_complete_paid_budget_authorization
  - settle_all_attempts_failures_retries_and_diagnostics
  - enforce_service_deadlines_after_model_construction
  - document_and_bind_the_cs_common_monitored_prefix
  - lock_archive_count_before_confirmation_target_computation
  - validate_the_exact_target_archive_arm_grid_before_analysis
  - apply_verified_witness_fallback_to_lp_calibration
  - align_or_qualify_witness_grid_and_development_variant_comparisons
  - synchronize_exact_rcut_acceptance_and_probability_contracts

next_action: submit_a_bounded_source_and_mock_regression_patch_for_launch_signoff`
