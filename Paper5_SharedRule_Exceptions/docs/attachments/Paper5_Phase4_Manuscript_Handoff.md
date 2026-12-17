# Paper 5 | Phase 4 manuscript handoff

**The Price of Finding Exceptions to Shared Decision Rules in Simulation Optimization**

**Tier-2 decision**  |  PASS for code closure and drafting. Freeze both studies. Keep the optional proposer study closed. No further confirmation simulation, method selection or outcome-dependent budget change is warranted. This handoff is editorial guidance with new analytical and descriptive suggestions. It does not change the registered record.

## 1. Evidence and version discipline

Use [the reporting revision](https://github.com/erzhu419/KG_op/tree/9164de6386080a51f452841c08da7fa782496c42/Paper5_SharedRule_Exceptions) for the corrected Study 1 dossier, proofs, Study 2 dossier, development figure, reporting scripts and checksums. Use [the production revision](https://github.com/erzhu419/KG_op/tree/17f6415256e95506bbe75556fb34994c1694c907/Paper5_SharedRule_Exceptions) for the Study 2 analysis package. The runner validates its deployment identity. Keep the two revisions in separate worktrees. Preserve Study 1 execution at 1712dd6c and the analytical additions at 44e762da. The roadmap describes progress and contains superseded numbers.

The score replay starts with sealed decisions and independent evaluation tapes. Task t235130 attests to byte-exact scoring and report regeneration. The code fingerprint covers ten named source files. The repository comparison separately establishes no source changes in the two later commits. For referee replication, supply the development freeze, decision manifest and sealed rows, seed index, evaluation tapes with headers, provenance, report JSONs, environment lock, checksums, exact commands and the two audit notes cited in the dossier. Document which parts require the larger optimization archive. A private filesystem path alone is insufficient.

## 2. Abstract and opening

**Question.** When a public rule nearly resolves a portfolio of decisions, how much information should be bought to protect against a small number of costly exceptions?

**Suggested abstract core.** A shared rule can make a portfolio inexpensive to solve in the absence of exceptions. We characterize the minimax cost of protecting against sparse departures under finite deployment exposure and paid scalar simulation. A policy that limits expenditure in clean instances can incur large loss under a single departure. We compare the resulting bounds to an exact coordinatewise benchmark and study how statistical protection changes the economics of inspection. In a fixed inventory portfolio, a practical inspector reduced estimated cost relative to a static transferred rule and a fitted rule. Applying the same inspector to the transferred rule was cheaper than refitting and inspecting, so the combined prespecified claim failed. The comparison identifies the value of inspection separately from the value of learning a new shared rule. Formal local certification was limited by support assumptions and available simulation budgets.

Keep the abstract free of project phases, software audits, cluster identifiers, LLM references and internal solver nicknames.

## 3. Main-text architecture

| Section | Main question | Evidence and display |
|---|---|---|
| 1. Economic decision | Why pay to search when a rule already performs well? | Introduce transfer, refit and local inspection. Figure 1 contrasts clean expenditure and single-exception loss. |
| 2. Experiment and information | What is observed and what is charged? | Table 1 defines information rights, loss, fixed inputs, error targets and the difference between economic action and certification. |
| 3. Price of exceptions | What is the optimal order of risk? | Theorem 1 with both bounds, followed by Theorem 2 and Corollary 2.1. State all separation and gap assumptions beside the result. |
| 4. Finite comparisons | Can sharing beat a strong local policy? | Proposition 3 and Theorem 1B. Table 2 distinguishes uniform bounds, binary risk and empirical means. Include the registered M=16 failure and its later existence corollary. |
| 5. Study 1 | Where does a protected implementation lose? | Figure 2 gives matched binary comparisons and reversals. Table 3 gives all four primary results and failed full-vector sensitivity. Distinguish analytical selection sensitivity from evaluation. Include the weak-gap cliff. |
| 6. Unknown gaps and protection | What can be certified under the inventory observation law? | Centered-cost identity, Lemmas 3A and 3B, plus the optional spending corollary below. Figure 3 shows development support and planning ceilings. |
| 7. Study 2 | Is the value in fitting, inspection, or both? | Table 4 gives the primary family. Figure 4 compares the two marginal costs of refitting. Table 5 gives raw-gain comparators, paid quantities, coverage scope and repricing. |
| 8. Managerial implications and limits | Which decision should a practitioner revisit? | Explain the roles of transfer quality, inspection cost, materiality and information rights. Avoid universal prescriptions. |

Place the general lifetime evidence machinery, coupled diagnostic LP, paid group search, budget-displacement and renewal extensions in the electronic companion unless an extension is essential to the main proof. Preserve all negative calibrations, the full 150-cell and 54-cell reports, and the separate validation fixtures there. Use unambiguous theorem numbering in the article.

## 4. Exact distinctions that must survive editing

Under the known-gap scalar experiment, $x=H\Delta^3/c$, $y=xr/M^2$, pairwise distance is at least $\eta M$ and $r<\eta M/4$. The minimax order is

$$
\min\{x,\log K+\log(1+x)\}+M\log(1+y)
$$

up to separation-dependent constants. The threshold in the constructive proof does not identify an empirical indifference point. At $M=64,x=M^3,\Delta=0.2$, Corollary 2.1 forces one-flip risk at least 1,797.835 for the same policy spending at most 25.96 in clean risk. A different protected policy, allowed to spend more when clean, has a uniform upper bound 232.928 versus 316.557 for the genuinely coordinatewise class. Neither number describes the unrestricted pooled optimum.

At $M=64,128$ binary equal-weight risk reductions versus the local benchmark are 37.2% and 41.8%. The one-flip reductions are 31.6% and 37.6%. The registered linear policy has binary risks 654.187 and 662.448 at 64. Use the corrected dossier. Study 1 passed zero of four full empirical robustness gates. The post-evaluation pooled grid member (1, 2, 0.5) wins eight of eight conditional binary-model comparisons. The original shorter-size failure, the shortened-fit existence calculation, weak-gap failure of protection despite termination, and the conservative fitting cost all belong in the paper.

The inventory study changes both the law and the estimand. For safety buffer, the expanded library has $d_{\min}=8$. Assigning change to all nonnegative evaluation point estimates yields Hamming distances 22, 10, 16 and 14 from B0–B3. The theorem would permit an integer radius at most one. Even the nearest estimated sign vector is far outside that illustration. These are noisy descriptive signs. Three point-estimated material departures from B1 constitute a different object. The DES tests the decision decomposition under unknown gaps and does not verify the minimax law.

## 5. Study 2 primary and secondary displays

The primary cell is B with the expanded library, batch four and exposure 3,650. Economic differences are fitted VA minus comparator in normalized cost units. Report approximate 98.333% marginal Bonferroni intervals targeting 95% family coverage.

| Comparator | Difference | Adjusted interval | Decision |
|---|---:|---:|---|
| Transfer | −25,800.834 | [−26,610.952, −24,760.746] | Favorable |
| Fit only | −27,334.501 | [−27,940.291, −26,757.943] | Favorable |
| Transfer with the same inspector | +1,333.789 | [+784.197, +2,263.911] | Unfavorable |

The combined support criterion failed. The positive difference comprises 784.197 fitting, 175.899 inspection and 373.693 operating cost. Only 3 of 64 roots changed the fitted rule. A bootstrap sample omits all three with probability $(61/64)^{64}=0.04630$, putting mass at the fee. Explain the shared lower endpoints and preserve the rare-event caveat. The zero-event limit does not apply to these three occurrences. About 94.7% of the 6.44-basis-point saving over static transfer comes from tranche two.

**Post hoc display from frozen cost means.** Let $T,F,TI,FI$ denote static transfer, fit only, transfer with inspection and refit with inspection. Define $J=(FI-TI)-(F-T)$. Negative differences favor the first option. Values below use batch four, exposure 3,650 and the expanded library.

| Portfolio | $F-T$ | $FI-F$ | $TI-T$ | $FI-TI$ | $J$ |
|---|---:|---:|---:|---:|---:|
| B | +1,534 | −27,335 | −27,135 | +1,334 | −200 |
| E | +784 | +2,199 | +2,199 | +784 | 0 |
| P | −621,848 | −180,544 | −798,371 | −4,022 | +617,827 |

For P, matching inspectors absorbs 99.35% of the static refit saving in point estimates. The nominal interval for the remaining difference includes zero. Original-library P1 transfer with inspection costs 39,417,205 versus 39,418,817 for expanded-library fitted inspection. Report all three original-library rows and all horizons in the companion. Emphasize that the policies were retuned by exposure. No temporal drift was experimentally induced.

For E the 2,984 excess includes the fit. For B, inspection can help even if fitting adds expense. Across all 54 dependent cells, fitted VA is cheaper than static transfer in 42, FitOnly in 43, matched inspected transfer in six and cheapest overall in zero. These are design counts.

## 6. A post hoc accounting check on the seven submaterial sites

At B, the ten negative estimated raw gaps comprise three material and seven submaterial opportunities. Their partition is defined using evaluation point estimates, so it is descriptive. Let $G_a$ be gross estimated operating savings relative to B1, excluding simulation fees. The transferred B1 inspector switched three sites in every root. On the 61 B1-fit roots it coincides with fitted VA. The reported orientation and studentized diagnostics imply these three are the material sites. Confirm their IDs (11, 20, 22) in the archived action table before typesetting.

Let $S_a$ denote the gain captured by policy $a$ from the other seven. No policy can exceed the transferred inspector's gross contribution from the material three, and gains from the remaining 22 relative to B1 are nonpositive. Thus

$$
S_a\ge G_a-G_{TI}=G_a-G_{FI}-373.693.
$$

Recover the gross difference for a fixed pair from the reference signed cost difference $d$ and its fixed-policy break-even exposure $H^*$ through $G_a-G_{FI}=d\,3650/(3650-H^*)$. This yields about 21,194 for Contextual and 23,553 for Pooled. Their estimated contributions from the seven must therefore be at least approximately 20,820 and 23,180 respectively, out of 24,224.753. Use exact operating columns and actions for final numbers. No new simulation or new significance test is needed.

A second check uses the archived one-extra-root sensitivity. The implied total negative raw opportunity is approximately $[64(11,604.257)-(40,725,786.258-40,090,021.159)]/2=53,453.67$. Removing the seven yields about 29,228.92. Verify these identities against the unrounded bank.

This localizes the gains on the observed portfolio. Changing only the hurdle was never isolated. Comparators also differ in allocation, priors, stopping, evidence reuse and inspection caps. The fitted VA minus Pooled comparison goes from +8,371 normalized to +8,123 including controller CPU to −25,887 with measured simulation and controller CPU. These are fixed-policy sensitivities. The 2,352.7 break-even exposure implies about 1.55 times the reference block price with actions fixed. At the actual short-exposure policy, fitted VA still trails Pooled by 59.216. Contextual retains its lead under repricing.

## 7. Optional analytical bridge to check before submission

These are proposed deductions from Lemma 3B, outside the locked empirical protocol. Condition on a fixed fit. A local test must control rejection at level $\alpha$ for every i.i.d. mean-nonpositive law on $[-B,U]$, with $B>0$. No ancillary information may distinguish the laws. Under $P$ let $g=E_P Z>0$.

**Pointwise sharpness.** Fix $g\le U$ and $n$ before observing data. A null $Q$ has $Q(Z\ge g)\le B/(B+g)$. At the single time $n$, reject only when all draws are at least $g$, and then with independent probability $\min\{1,\alpha(1+g/B)^n\}$. This test is valid and attains the bound for the alternative concentrated at $g$. This proves attainability over tests and alternatives at each specified pair. It makes no assertion of joint attainability or DES-specific power.

**Economic necessity.** Let $A$ be a certified switch, $p=P(A)>0$ and $N$ the local number of paid draws through stopping. The null $Q=(BP+g\delta_{-B})/(B+g)$ and the disjoint stopped switch events imply

$$
\alpha\ge E_P[1_A(1+g/B)^{-N}]
\ge p\exp\{-\log(1+g/B)E_P[N\mid A]\}.
$$

Hence $E_P N\ge p[\log(p/\alpha)]_+/\log(1+g/B)$. With deployment multiplier $F_H$, expected raw switch benefit per window $d=-sE[D]$, independent deployment and pair cost $c_j$, positive incremental value relative to retention at $p>\alpha$ requires

$$
F_H d>c_j\,\frac{\log(p/\alpha)}{\log(1+g/B)}.
$$

Material excess $g$ and raw operating benefit $d$ are distinct. Use the result as a necessary condition. Do not apply it automatically to the unscreened, simultaneously funded fit-reuse policy.

## 8. Figure and final copy checks

- Plot support radius $W=\max(|D_{\min}|,|D_{\max}|)$ divided by paired SD. The 112–588 values are intervention medians. The development ceiling panel uses the larger directional ceiling per site. At 3,650 its maxima are 0.2464, 0.1289, 0.4928 for B, E, P. The corresponding confirmation B maximum is 0.100328. Use equivalent exposure on the horizontal axis.
- Standard fitted Certified and EB-CS return fitted actions. Both pay exactly the FitOnly count in 42 cells. In 12 long-exposure cells they inspect without patching. At the primary reference cell ungated diagnostics spend 32,448 extra pairs per root without patches. Report this as a realized comparison.
- Simultaneous reuse is unscreened and unconditionally protected over two directions. It produces 1,615 crossings over 20 cells, no fit crossing and 4,760 overshoot blocks. The incremental effect of reuse cannot be isolated.
- The independent 160-orientation materiality audit uses an intersection of Hoeffding and terminal empirical-Bernstein bounds with the per-orientation error split in half. Counts are 24 supported, 34 contradicted, 102 unresolved. All 199 primary fitted VA patches are unresolved under that audit. Seven repeated contradictions represent two oriented sites. A contradiction under materiality need not be a raw-sign mistake.
- Use ordinary simulation cost units. No currency, steady-state, market-price, external population, universal impossibility or generalized superiority claim is licensed.
