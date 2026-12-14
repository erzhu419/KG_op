# When Is a Simulation Archive Worth Acquiring?

**Operations Research · Simulation area · Round 3 independent pre-submission assessment**

## Area Editor decision

**Ready to submit.** The disclosure blocker and five substantive Round 2 requests close. The most consequential improvement is Proposition 4. The observed reversal now has a deterministic explanation that survives optimization over how the buyer uses the specified archive. A simple correction in a supplementary example and the journal’s table placement instruction can be handled in the final production pass. I would close scientific review here and leave the 390 reserved scheduling templates untouched.

The result depends on the purchase contract. At 64 deployments and 90 percent inheritance, declining the 48-task archive frees 192 extra calls per deployment. A direct client can then spend 224 calls on unrestricted probes. Declining the 12-task offer frees only 48 extra calls, making the corresponding direct total 80. The two offers give opposite purchase decisions. This is the reason to name the 48-task archive in the abstract.

## Round 2 disposition

Line numbers refer to the supplied text bundle, including its file separators.

| Request | Decision | Evidence in Round 3 |
|---|---|---|
| R2-P0-01 | Closed | L88 names ChatGPT, Codex and Gemini, describes analytical, scripting and editorial help, and accepts author responsibility. This addresses the tool and assistance disclosures in [INFORMS Policy 13.8, p. 38](https://www.informs.org/content/download/425687/4763331/file/Section-13-%20Publications.pdf#page=38). The independent-verification statement is an author attestation. |
| R2-01 | Closed | §6.2, L490–506 and EC.2, L814–868. The directed Fano decimal, finite Jensen bound with the infinite tail, four-bin upper bound and archive lower bound check out. |
| R2-02 | Closed | §§1, 3.2–3.3, 6, 8 and EC.2, EC.5. Information isolation is explicit. Equation (15) gives a strict decision threshold. Fixed offers, online budgets, controls, paired draws and preliminary exposures are distinguished. |
| R2-03 | Closed | L336, 378, 419–451, 537–549, 596 and Tables 3 and 5. The count comparisons, scale information, response-law qualifications and empirical objectives agree. |
| R2-04 | Closed | §7.2, EC.5 L977–985 and Table EC.3. The scheduler, exposure, shock law, costing, scenario pairing and power assumptions address the original reproducibility objections. |
| R2-05 | Closed in substance | The 190-word text-only abstract and notation-free introduction meet the editorial objective. Figure 1 is verbal. Table 5 distinguishes the study-specific units. L91 identifies the anonymous supplement and README. A production detail remains below. |

## Referee 1 · Theory and methodology

**The optimal-archive upgrade is valid.** At the primary point, let the optimal archive class include any use of the specified history with at most 32 adaptive hypercube probes. The 224-call direct witness still returns a menu action. Here are the values of the bounding expressions, rounded for display. They are not estimates of the unknown optima.

| Quantity | Value | Direction |
|---|---:|---|
| Adaptive menu comparison at 224 calls | 0.33089997156224 | Lower bound |
| Fixed archive at 90 percent inheritance, 48 tasks | 0.10894593364648 | Both ends agree to shown digits |
| Redraw branch with extra information | 0.35944306482292 | Lower bound |
| Known-support branch, 64-grid recursion | 0.04385090762513 | Lower bound |
| All 48-task buyers with 32 target probes | 0.07541012334491 | Lower bound |
| Paley witness with four bins | 0.05458838343453 | Upper bound |
| Archive lower bound minus direct upper bound | 0.02082173991038 | Guaranteed separation |

**Why the directions work.** For the menu comparison, the common null supplies expected pull counts whose sum is at most the budget. Joint convexity controls the uniform-support average. For the direct witness, all 8,128 column pairs have 56 rows in each sign combination. For each rival separately, agreement and disagreement sums use disjoint observations. Independence across rivals is unnecessary. On the adverse contrast bin starting at the cut t, the agreement sum must exceed or equal 52 + t. Using the left endpoint therefore gives an upper bound.

The archive lower bound conditions on the inheritance coin. Chance matches of an independent redraw remain in the redraw branch. Revealing the support on a copy only helps the buyer. On a redraw, the archive supplies independent randomization under the common null. Conditional second moments are bounded by the same factor for either probe character, even with adaptive actions. The terminal choice events partition the sample space. Hence Cauchy–Schwarz gives the stated success cap. On a copy, the Bayes error is an infimum over affine policy risks in the prior and is concave. Interpolating lower values by chords, integrating with nonnegative weights, and taking the minimum over reflected probe orientations preserve a lower bound. The known-sign endpoints have value zero at every horizon. The two branches combine with weights 0.9 and 0.1.

**Consequences.** The 32-call menu lower bound is 0.46183408819. The reverse-sign upper bound on unconditional risk is 0.52643046433, uniformly over individual policies after averaging over the hidden group. Even twice the largest possible gain falls short of unit price. Three times the smallest gain exceeds it. This establishes exact three-use delayed payback under the stated price and menu restriction.

The 17-bin Jensen upper sums are 0.03679593126623 and 0.03631024769624. Conditioning on the history, the chosen probe and the positive sign makes the mixture calculation applicable at every step. The Fano slack at conditional error 0.27 is 0.00084091044720 nats. The basic and improved 80-call risk lower bounds are 0.11488360554898 and 0.13507201494094. The corrected strict inequality above 0.11488360 is safe. The fixed-policy first-win brackets under full inheritance remain [2, 11] and [65, 193]. They do not locate an exact first winning horizon.

## Referee 2 · Empirical design and operational claims

**Study 3.** Equation (15) gives a sufficient group-error tolerance of 0.57307419 when the conservative menu benchmark 0.330899 is inserted. The cube witness makes the threshold negative. The pooled experiment also checks. The two bit-error expressions are 0.22785702 and 0.23281180. The union bound on support error is 0.003038793. Using 0.003039 gives a pooled upper bound of approximately 0.016368970, below the 32-call floor of 0.021078492. Coupling to the true-bit schedule avoids treating reused observations as independent conditional on successful decoding. The two-group raw-square risks are 0.05994250 with equal allocation and 0.05651313 for the one-group likelihood-ratio design. Neither is identified as the optimum. The unresolved five eight-group cells remain correctly qualified.

**Study 1.** At 128 source calls and depth eight, the two 32/32 results and the 6/32 misspecified result compare distinct information regimes. The 15/32 versus 14/32 contrast at 64 calls correctly separates observed recovery from the theoretical maximum. The 11/32 versus 20/32 result prevents a general parity claim. The pooled RMSE and multi-pair VaR results refer to different targets. The uniform-replicate calculation gives aV = 0.475 at depth eight, so the leading uncorrected shift is positive. Common-shift cancellation holds with the stated fixed inputs.

**Study 2.** The revised simulator agrees with the [parser](https://github.com/erzhu419/KG_op/blob/2e27f5d3d84ced4edcfccc96272a8b588fdf2318/MetaPrior_FourPillars/src/metaprior_mmlib/parser.py#L81-L82), [event-driven scheduler](https://github.com/erzhu419/KG_op/blob/2e27f5d3d84ced4edcfccc96272a8b588fdf2318/MetaPrior_FourPillars/src/metaprior_mmlib/scheduler_c.c#L20-L138) and [sampling routines](https://github.com/erzhu419/KG_op/blob/2e27f5d3d84ced4edcfccc96272a8b588fdf2318/MetaPrior_FourPillars/src/metaprior_mmlib/dev_gate.py#L275-L366). The direct regression budget is 4 × (64 + 832) + 512 = 4,096. Tuning, timing calibration and warmup are separately priced. All 51 upper limits in Table EC.3 agree with the [frozen development report](https://github.com/erzhu419/KG_op/blob/2e27f5d3d84ced4edcfccc96272a8b588fdf2318/MetaPrior_FourPillars/workflow/03_diagnosis/batch_007_mmlib100_dev_gate_execution/attachments/mmlib_dev_report.md#L29-L89) after upward rounding. The bootstrap exception in check 17 cannot change the prespecified Student decision. The development evidence warrants stopping. It establishes neither population dominance nor zero true confirmation power.

## Referee 3 · Final editorial pass

These local edits require no new evidence.

1. **EC.2, L874, single-row example.** Replace the conditional-hit clause with “Write F for the probability that a low-variance group loses a pairwise comparison with a high-variance group. Conditional on sampling the special group, the two sign-specific error probabilities are bounded by 7F and F. Their average is at most 4F.” Here F is the displayed F distribution function at the given argument. The special low group can lose to any of seven rivals. A special high group must beat one specified rival to win. The existing total already equals (120/128)(1/2) + (8/128)(4F), approximately 0.47354450966. The printed 8F is loose and does not explain the next step. This item lies outside Proposition 4.
2. **Abstract L69 and §1 L129.** Use “the 48-task archive” in the 64-deployment comparison. In L127 use “reduces the leading replication depth by about 42 percent.” At L468 replace “preliminary wiring checks” with “preliminary runs” and leave the stream details in EC.5.
3. **Table 3, L1131.** Write “computed separately from MAP on the same data.” The distinction concerns procedures, without an independence assertion.
4. **EC.2 L875 and EC.5 L985, optional replication detail.** For a zero-bit voter retain 32 of 48 positive draws in a fixed order and add 32 negative draws. For a one-bit voter retain all 48 and add eight of each sign. Each of four nonvoters takes 32 of each sign after decoding. Separately, the 25-component power sensitivity uses the larger of the class SD and the class-weighted cluster standard error multiplied by the square root of eight. Table EC.3’s component summaries weight components equally.
5. **Submission layout.** Main tables are included at L415, 474, 534, 567 and 588. The [journal guidelines](https://pubsonline.informs.org/page/opre/submission-guidelines) mention tables in the main sections in the outline, but the specific Tables paragraph asks for grouping after the references. Follow that instruction for the upload copy, retain embedded figures and recount the nonreference pages including main tables. The reported 30 main and 22 companion pages satisfy the length rule if retained.

## Verification scope

The reviewed source is the Round 3 text, SHA-256 `b7fa3e9e4e10f9740eb62bf791e9ec20efa14824039f523a5a9d0610bcf056f4`. It has 96 distinct labels, 81 distinct referenced targets and 38 cited bibliography keys, with no missing targets or keys found. I checked the mathematics and selected frozen implementation details. I did not rerun the studies or access reserved outcomes. The PDF, compiler log and distributed supplement were unavailable for inspection. The available branch pointed to the earlier code release. The separate 85-digit author script was unavailable there. The companion reviewer script independently reconstructs the bounds using 52-decimal interval arithmetic and integer checks. All 37 checks passed. It requires Python 3.10 or newer and mpmath 1.3.0. It reads no experimental data. Keep this review and its repository links outside the blind submission.

```text
VERDICT: ready_to_submit
P0_COUNT: 0
P1_COUNT: 0
```
