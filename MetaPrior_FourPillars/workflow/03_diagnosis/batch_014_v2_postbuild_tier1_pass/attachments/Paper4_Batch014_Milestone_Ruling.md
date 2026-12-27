# Paper 4 | Batch 014 independent milestone ruling

**28 December 2026 · Operations Research, Simulation · STOP the registered v2 upgrade. Proceed with frozen v1.**

The registered proposal had one opportunity to earn a place in the paper. EMS failed its simulator screen. The hedging method failed against direct methods under both timings, including the long horizon. I recommend submitting the acquisition economics paper on the strength of its existing results. A revised hedging method could justify a separate, bounded research exercise. It should have no effect on the submission timetable.

| Decision | Ruling |
|---|---|
| Q1 · EMS | Retire this staffing, dispatch and menu specification. Leave 2023 and 2024 closed. |
| Q2A · Hedging | Honor `futility16`. No continuation to `dev80`, retimed replacement result or confirmation. B1 is exploratory. |
| Q2B · Replacement | No new domain in this submission. One optional future experiment with a cheap upper bound is specified below. |
| Q3 · Submission | Use the unchanged scientific record at `62310b4b`. Keep the negative v2 study in a dated research record. If discussed, confine the disclosure to evidence of scope. |

## Evidence and verification

The [pushed branch](https://github.com/erzhu419/KG_op/commit/67449e3ddb1935149ead2b92e6742bdb0af694a8) matched the requested pin when checked. The [tag-to-HEAD comparison](https://github.com/erzhu419/KG_op/compare/paper4-v1-or-ready-20261214...67449e3ddb1935149ead2b92e6742bdb0af694a8) resolves the fallback to `62310b4ba4e88292cceeeedd88841d703304b42c` and contains no changed paths in the v1 manuscript or the three v1 source packages. The [execution-to-HEAD comparison](https://github.com/erzhu419/KG_op/compare/f04b5d9bc3b6a7bfd28b2b3962d18d90d392203b...67449e3ddb1935149ead2b92e6742bdb0af694a8) leaves the SIVAR and hedging sources unchanged.

The three uploaded Markdown documents matched the Git blobs. I independently checked [EMS G0](https://github.com/erzhu419/KG_op/blob/67449e3ddb1935149ead2b92e6742bdb0af694a8/MetaPrior_FourPillars/workflow/03_diagnosis/batch_014_v2_postbuild_tier1_pass/ems_g0_official_v3.json), [hedging G0](https://github.com/erzhu419/KG_op/blob/67449e3ddb1935149ead2b92e6742bdb0af694a8/MetaPrior_FourPillars/workflow/03_diagnosis/batch_014_v2_postbuild_tier1_pass/hedging_g0_f04b5d9b.json) and the [16-replay G1 summary](https://github.com/erzhu419/KG_op/blob/67449e3ddb1935149ead2b92e6742bdb0af694a8/MetaPrior_FourPillars/workflow/03_diagnosis/batch_014_v2_postbuild_tier1_pass/hedging_futility16.json) against selected code paths. The companion script reads those three reports and performs deterministic calculations. The files do not include the complete cluster checkpoints, B1 implementation, fold manifests, per-origin B1 losses or a raw fleet-sweep ledger. The additional [diagnosis](https://github.com/erzhu419/KG_op/blob/67449e3ddb1935149ead2b92e6742bdb0af694a8/MetaPrior_FourPillars/workflow/03_diagnosis/batch_014_v2_postbuild_tier1_pass/hedging_futility16_diagnosis.md), [handoff](https://github.com/erzhu419/KG_op/blob/67449e3ddb1935149ead2b92e6742bdb0af694a8/MetaPrior_FourPillars/workflow/03_diagnosis/batch_014_v2_postbuild_tier1_pass/01_handoff.md) and [integrity table](https://github.com/erzhu419/KG_op/blob/67449e3ddb1935149ead2b92e6742bdb0af694a8/MetaPrior_FourPillars/workflow/03_diagnosis/batch_014_v2_postbuild_tier1_pass/05_plan_fidelity_and_integrity_audit.md) supply reported evidence. I did not replicate the 139 tests, performance measurements or cluster runs. No confirmation outcomes were accessed. Historical non-access is an author/custodian attestation. The pinned build contains explicit guards.

## 1. EMS retirement

**The registered simulator fails. The broader hypothesis of zero achievable improvement remains unresolved.** At 264 units the quarter's median, p90 and p95 relative errors are 59.62%, 231.68% and 303.09%. Demand error is 3.26%. The [G0 decision](https://github.com/erzhu419/KG_op/blob/67449e3ddb1935149ead2b92e6742bdb0af694a8/MetaPrior_FourPillars/src/metaprior_ems/g0_audit.py#L345-L383) separates validity from the advisory 15-second screen. Calibration failure alone closes this version.

The [search procedure](https://github.com/erzhu419/KG_op/blob/67449e3ddb1935149ead2b92e6742bdb0af694a8/MetaPrior_FourPillars/src/metaprior_ems/g0_audit.py#L249-L279) examines 64 proxy leaders and 64 other policies from 2,048. It spends 128 selection shifts per policy and evaluates its chosen candidate with fresh panels. Mean conservative gain over nominal is **4.016 seconds**. The four origins are January 1, April 1, July 1 and October 1, 2022, two Saturdays and two Fridays. No Monday or Thursday is represented. A weak selected policy can have negative gain while the menu contains a much better alternative. This search supplies no upper bound on the latter.

Only **440 and 480** pass the reported sweep tolerances. At 360 the p90 and p95 errors are 23.8% and 34.3%. At 400 they are 16.5% and 25.4%. For the passing fleets the four-origin, 512-row diagnostics are +1.61 and +0.09 seconds. The comparison is exploratory after inspecting Q4. It neither requalifies the original fleet nor establishes the true optimal fleet. Omitting operational work from the staffing approximation is a plausible contributor to the congestion. The sweep does not isolate it from service, geography, availability and return-leg assumptions.

I averaged the four registered mutual-aid ranking results with equal weights.

| Held-out CVaR statistic | Physical graph | Main effects | Rewired graph |
|---|---:|---:|---:|
| Spearman across the test sites | .7478 | .7476 | .7454 |
| Spearman near the proxy leaders | .0477 | .0546 | .0338 |
| Top-quartile precision near the proxy leaders | .2031 | .2656 | .2031 |

The physical graph adds essentially nothing where the shortlist matters. There is no reason to shrink the fleet, introduce shocks, weaken coverage or lower the business margin. Preserve the unused dates.

**Suggested record.** “The prespecified EMS simulator failed response-time calibration. At source-only staffing sensitivities meeting the reported calibration tolerances, partial search yielded mean gains below two seconds against the coverage proxy. We stopped before development.”

## 2A. Hedging and the original stop

### Fixed calls already decide the issue

The [implemented rule](https://github.com/erzhu419/KG_op/blob/67449e3ddb1935149ead2b92e6742bdb0af694a8/MetaPrior_FourPillars/src/metaprior_hedging/phase0.py#L65-L84) stops if any defined upper limit on a required conservative G1 contrast is below its margin. The [score](https://github.com/erzhu419/KG_op/blob/67449e3ddb1935149ead2b92e6742bdb0af694a8/MetaPrior_FourPillars/src/metaprior_sivar/metrics.py#L140-L156) uses the competitor's within-panel RU minimum minus the buyer's crossed RU evaluation, with zero for identical choices. Positive favors the buyer. The score is conservative in expectation under independent truth panels. An upper limit on this score is a futility device. It does not bound the best attainable economic improvement.

| Access | Calls for direct, 128 / 256 | Mean / 99% upper at 128, bp | Mean / 99% upper at 256, bp | Margin |
|---|---:|---:|---:|---:|
| Delayed vs cold | 128 / 256 | −12.10 / −3.12 | −7.59 / +1.89 | 6.25 |
| Advance, 64 uses vs cold | 224 / 352 | −17.78 / −8.06 | −12.05 / −5.27 | 5.00 |
| Advance, four uses vs cold | 1,664 / 1,792 | −38.04 / −30.47 | −28.54 / −20.51 | 5.00 |

The posted summary has 108 of 160 cells below margin, 36 other defined cells and 16 undefined limits. Removing all clock cells leaves **45 of 74** below margin, including 10 of 24 delayed, 15 of 24 advance-64 and 20 of 26 advance-four. These are correlated components of one stop rule. They are not 45 independent significance tests. At 256 the upper limit against nominal alone is +6.69, so it would be inaccurate to say that every relevant comparison failed. The cold comparator suffices at both budgets.

### The +24.12 bp figure does not cap a new method

The [coded G0 diagnostic](https://github.com/erzhu419/KG_op/blob/67449e3ddb1935149ead2b92e6742bdb0af694a8/MetaPrior_FourPillars/src/metaprior_hedging/g0_audit.py#L256-L324) selects with 160 paths from the union of 64 proxy leaders, every 32nd ID and the static policy. Deduplication leaves 118–122 candidates. Its own report expressly disavows an upper bound. The 24 source observations differ from the 28 development origins. The +25.66 bp figure is a development **ordinary gain** of a named method. The +24.12 bp figure is a source **conservative gain** of a different search. Their numerical proximity cannot prove saturation. Even on identical origins the best candidate found provides evidence of achievable gain. Establishing a ceiling requires a different calculation.

| Recalculation from the 24 G0 source cases | Conservative gain in bp |
|---|---:|
| Mean, all | +24.124 |
| Median, all | −3.270 |
| Six high-volatility cases | +148.220 |
| Eighteen ordinary cases | −17.242 |
| Omit 2009 | +0.769 |
| Omit 2009–2010 | −12.620 |

Only 10 of 24 gains are positive. These deletions diagnose influence. Retain every case for the estimand. The overall mean can be economically relevant for a buyer who faces infrequent severe episodes. Establish the incidence and duration of those episodes before extrapolating the mean.

**A legitimate ceiling if ever needed.** For each matched origin let $D$ be the locked direct decision and $R$ be population CVaR under the same simulator law. Choose $D$ independently of fresh evaluation paths. Let $c_x$ be each action's within-panel empirical RU minimum and $c_D^\times$ the crossed evaluation of $D$. For any feasible policy $A$,

$$
E[R_D-R_A]\le E[R_D-\min_x R_x]
\le E[c_D^\times-\min_{x\in\mathcal M}c_x].
$$

The second inequality uses $E c_D^\times\ge E R_D$ and $E\min_x c_x\le\min_x E c_x\le\min_x R_x$ conditional on origin. Score **all** actions or supply a valid lower bound on optimal risk. Averaging over matched origins and then forming a justified upper confidence limit below 5 bp would exclude the required material advantage for that menu and law. A noisy empirical minimum may make the bound loose. No such experiment is necessary to honor the registered stop.

### The strongest new diagnostic costs no simulation

The [pre-origin risk flag](https://github.com/erzhu419/KG_op/blob/67449e3ddb1935149ead2b92e6742bdb0af694a8/MetaPrior_FourPillars/src/metaprior_hedging/phase0.py#L147-L151) uses the trailing 60-session book volatility and source cutoff 0.0121852384. Any legal direct method can condition its decision to spend on the same flag. Consider running a direct method only in high volatility and otherwise returning nominal. Use the reported subgroup averages, with high fraction $q$.

| Source comparison at 256 | High | Ordinary | Mixture at $q=1/4$ |
|---|---:|---:|---:|
| B1 as reported | 55.51 | −2.41 | 12.07 |
| Direct ES-25 as reported | 55.23 | −5.57 | 9.63 |
| Direct ES-25 high only | 55.23 | 0 | 13.8075 |
| B1 high only | 55.51 | 0 | 13.8775 |

The last two rows are **post-hoc arithmetic**. They require identical regime definitions and permit spending less than budget. They do not constitute new executions or confidence estimates. The high-only rule was proposed after looking at the results. For future evaluation, both sides must get the rule.

* B1 versus ordinary ES-25 has advantage $3.16-2.88q$ bp. Even before the new control, its maximum point estimate across mixtures is 3.16 bp.
* B1 versus high-only ES-25 gives $-2.41+2.69q$ bp, at most .28 bp for every mixture of these point estimates. Giving both the gate leaves $.28q$, or **.07 bp** in the reported source mix. This is far below the 6.25 bp delayed margin. At 128, B1 versus high-only cold gives $-1.79-23.92q$, negative throughout.
* Merely reweighting the source estimates to $q=4/28$ gives B1 **+5.86 bp** and high-only ES-25 **+7.89 bp**. This calculation tests sensitivity to the composition of the sample. In the **separate development** table, high-only cold would have ordinary gains of about +7.28 and +11.99 bp, using 128 and 256 calls respectively when active. Do not subtract a source result from a development result.

The real question is whether the simulation archive improves an already volatility-aware buyer's choice. Neither B1's recovery versus a failed incumbent algorithm nor the difference from a randomly chosen feature set answers that question.

### Which mechanisms survive scrutiny

**1. Source design.** The [decoder](https://github.com/erzhu419/KG_op/blob/67449e3ddb1935149ead2b92e6742bdb0af694a8/MetaPrior_FourPillars/src/metaprior_sivar/decoder.py#L124-L149) centers features on the whole menu. Within a sampled half its statistic equals

$$
Z=\bar\phi+\frac{\sum_i(\phi_i-\bar\phi)(v_i-\bar v)}{\sum_i v_i}.
$$

The random half mean adds noise under a constant-variance null. With 16 iid sites and a standardized feature it has SD .25. For two independent halves averaged over 24 independent simulated tasks the equal-weight null product score has SD $1/(16\sqrt{24})=.01276$. Under iid Gaussian homoscedastic noise with eight replications the variance proportions are Dirichlet with shape 3.5 and the product-score SD is $(4.5/57)/\sqrt{24}=.01612$. The reported $.1182^2=.01397$ is squared coefficient of variation. A formal decoder SNR requires the signal and noise of the same statistic. The 45 distinct features compare to 44.40 expected under independent uniform four-subsets. This supports an instability diagnosis without establishing randomness. Within-half CRN and within-half centering deserve a test. I retract the earlier implication that whole-menu centering alone made this projection a satisfactory operational default.

**2. The B1 target.** At eight and four scalar paths empirical RU 95%-CVaR equals the maximum exactly. Thus the new archive detects associations with $E[\max_{1:8}Y]-P$, while the target fits a four-path maximum residual relative to proxy $P$. A large stable feature can be produced by the proxy subtraction itself, even when it has little association with true tail corrections. Describe B1 as a proxy-anchored small-sample screening heuristic with independent CVaR verification. Do not import the Gaussian variance-support theorem. For a closer link to CVaR, test a fixed past-only proxy quantile $z_i$ with response $z_i+20\,\overline{(Y_i-z_i)_+}-P_i$. Its expectation is a fixed-threshold RU objective minus the proxy. Its excess over true CVaR is a threshold approximation error. With rare exceedances its variance may be prohibitive. Treat this as a separate research idea. Keep it outside the proposed decision rule.

**3. Mean distortion and support.** The [ridge fit](https://github.com/erzhu419/KG_op/blob/67449e3ddb1935149ead2b92e6742bdb0af694a8/MetaPrior_FourPillars/src/metaprior_sivar/sivar_race.py#L192-L211) has an intercept. A common additive shock shifts every predicted value equally. Heterogeneous betas times the realized market factor, or other policy-dependent reactions, can change ranks. [Changing support changes the design sites too](https://github.com/erzhu419/KG_op/blob/67449e3ddb1935149ead2b92e6742bdb0af694a8/MetaPrior_FourPillars/src/metaprior_sivar/sivar_race.py#L275-L317). Zero clamping rules out that specific problem on the inspected draws. It does not isolate the mean model. In the [OOF table](https://github.com/erzhu419/KG_op/blob/67449e3ddb1935149ead2b92e6742bdb0af694a8/MetaPrior_FourPillars/workflow/03_diagnosis/batch_014_v2_postbuild_tier1_pass/hedging_futility16_diagnosis.md#L64-L82), B1 uses $z=0$ and random-support B5 uses $z=.5$. Their +9.94 bp difference is confounded. At 128 the difference is −2.14 bp. Publish both thresholds crossed with both supports and the same design. Also report the natural end-to-end design change separately.

**4. Duel and timing.** The +4.04 bp ordinary change to `duel96` jointly removes the first challenger race and increases final depth. It does not identify a false-promotion probability. Estimate the frequency and severity of selecting independently verified worse challengers on fixed nominations. The [runner](https://github.com/erzhu419/KG_op/blob/67449e3ddb1935149ead2b92e6742bdb0af694a8/MetaPrior_FourPillars/src/metaprior_sivar/phase0.py#L157-L206) explicitly adds pre-duel nominees to the truth set for primary/256 and random. Require the coverage count or separate truth receipts for the other nominees before using their cross-method means. Rejected challengers missing from the cache can bias that comparison.

The [canary](https://github.com/erzhu419/KG_op/blob/67449e3ddb1935149ead2b92e6742bdb0af694a8/MetaPrior_FourPillars/src/metaprior_hedging/planning.py#L58-L85) includes setup and the [dispatch code](https://github.com/erzhu419/KG_op/blob/67449e3ddb1935149ead2b92e6742bdb0af694a8/MetaPrior_FourPillars/src/metaprior_sivar/phase0.py#L107-L139) debits common setup once. The evidence points to a nonportable reference cap. The reported setup p95 of 45.06 ms already exceeds both caps. A p95 benchmark is poorly matched to a 1% deadline-miss veto. The original outcomes remain in the record. A new design needs an operational deadline fixed independently of the desired winner, representative source origins across all nodes, a separate setup and decision profile, and equal total timing with vectorization and reuse. If no defensible deadline exists, publish performance against elapsed time and label call-count results accordingly. A quarterly decision with a 39 ms allowance needs a customer explanation.

### A fair v2.1 experiment, if pursued separately

The following is a proposed new protocol. None of its tests has passed.

**A. First make the direct buyer competent.** The [nominal score](https://github.com/erzhu419/KG_op/blob/67449e3ddb1935149ead2b92e6742bdb0af694a8/MetaPrior_FourPillars/src/metaprior_hedging/whitebox_controls.py#L96-L144) uses raw historical moments. The [generator](https://github.com/erzhu419/KG_op/blob/67449e3ddb1935149ead2b92e6742bdb0af694a8/MetaPrior_FourPillars/src/metaprior_hedging/data_custodian.py#L349-L378) rescales those rows with a past-only EWMA filter. Recompute direct analytical scores using the filtered moments on the **same** 2,048 policies, without changing the incumbent's menu. Include a beta/concentration classifier, an outcome-free low-rank feature basis, and a direct residual ridge using the same four CRN paths, sites, nomination and duel as B1. Give all methods the same trailing-volatility gate, the option to spend less, the same timing rights and the same public inputs. Charge any learned paid simulation component symmetrically.

The source reference has **one basket of 38 industries and eleven singletons**. The 78 retained feature columns have median reference-scaled effective rank **10.22**, range **5.46–23.41**. A stable market-beta feature can reflect cheap portfolio geometry. The [generator of candidate policies](https://github.com/erzhu419/KG_op/blob/67449e3ddb1935149ead2b92e6742bdb0af694a8/MetaPrior_FourPillars/src/metaprior_hedging/menu_and_features.py#L51-L88) also fixes the space-filling stratum across origins. Policy 1600 appears repeatedly among large G0 wins. Because historical identities can recur, include a simple same-cost transfer of previous winning actions or a shrinkage rank table. Do not handpick that ID and present it as a free prospective heuristic.

The white-box `hist_enum` uses 21 nonoverlapping raw historical windows, about 1.05 nominal tail observations, against a filtered target process. The +57.03 bp in the pinned G1 summary favors the timed buyer against that control, with the 256 timed buyer falling back to nominal. It is a crossed contrast. The loss could reflect distribution mismatch, maximization over noisy scores, or both. It does not establish overfitting as the sole cause or rule out strong white-box competition.

**B. One low-cost mechanism experiment.** Keep the mandate, menu, 24-by-256 offer and 256-call online budget fixed. Treat 128 as a reported boundary under this explicitly new, narrower claim. The original two-budget verdict stays closed. On a common menu and paired scenario rows compare centered variance, centered maximum residual, proxy-only support, permuted labels, random support, full ridge and a public-feature low-rank basis. Use a common $z=0$ for the attribution contrast. If a promotion hurdle is studied, cross it with all controls using a predetermined scale and selection rule. Under CRN, keep the two source halves independent and use shared keys within each half. A 16-by-8 half still costs 128 path outputs. Record the actual number of distinct market scenarios. Compare nomination, survival and final value. Report negative transfers as well as wins.

Only after hard support shows incremental information would I try one prespecified soft prior. For instance estimate a regularized covariance of residual slope vectors across source tasks using cross-products of independent halves, symmetrize, project to the positive semidefinite cone and shrink toward a diagonal. Freeze rank and shrinkage entirely inside training. Compare against the same construction on public features and an isotropic ridge. With only 24 tasks there is no basis to estimate an unrestricted 78-by-78 covariance reliably. This soft prior belongs to future research if the single B1 study succeeds. Defer both recursive proposals.

**C. Define a real buyer.** Four quarterly uses remain the reference advance purchase. A 64-use comparison is a sensitivity unless a documented deployment has 64 genuinely distinct mandates within a credible archive life, such as 16 separately serviced books across four quarters. Repeating the identical book, simulating more paths or counting 64 random seeds does not create 64 purchases. When direct clients can pool information or reuse common paths and computations, let them. Quantify any refresh cost. For delayed access the buyer needs a real constraint making advance direct calls nontransferable. Late menu arrival alone is insufficient if most of the menu and simulator can be reconstructed early.

For a fixed offer costing $F$ loss-equivalent bp across $H$ uses, the delayed decision margin is $5+F/H$ bp against the strongest registered named direct controls. Report the price frontier $F_{max}=H(\min_d G_d-5)$ for a stable marginal gain $G_d$ and the corresponding cumulative sum under nonstationarity. A negative ceiling means there is no nonnegative acceptable price at that margin. For advance access use $B_t+\lfloor6144/H\rfloor$ direct calls and the 5 bp margin. Do not deduct the full price again. The observed ordinary gap to ES-25 at 256 already misses 5 bp when $F=0$.

**D. Statistical custody.**

1. Preserve the stopped run and all negative controls. Archive the B1 script, G0 and OOF inputs, fold assignments, budgets, normalization, seeds, support and gate parameters, nominee-truth coverage and all attempted variants. The reports say “source only” for the new fits. The choice of the repair was informed by development failures. Label this process exploratory.
2. Three disjoint folds spanning all 24 source tasks cannot each train only on earlier members of that set, since the earliest member has none. Require an explicit training history. A conservative replacement uses the earliest 8 as warm-up, then trains on 8, 12, 16 and 20 to predict the next four each time. Refit all estimated cutoffs and response transformations within those histories. Report changing archive prices and the 16 target origins. The fixed 1990–1997 feature reference can stay fixed. Lock a complete 24-task offer for the subsequent development evaluation. Keep the five-session embargo and purge unfinished forward labels.
3. **Spend limit for the optional source screen.** Use one candidate, one named buyer and 256 calls. Use 40 fresh paired whole-calendar replays on the 16 forward targets with two independent 4,096-path truth panels. Retain the full 6,144-call offer price and direct resource entitlement as a conservative hurdle even for the smaller training prefixes. Also disclose the actual smaller prefix costs. Advance to revised development only if each mean conservative difference clears the buyer’s economic margin against every mandatory direct control, including the volatility-gated ones, and both matched attribution contrasts are positive. A miss ends the project. This is a proposed engineering screen conditional on already studied source years. It conveys no confirmatory significance. The full paid archive is evaluated at development.
4. Reusing 2011–2017 for development is legitimate. Mark every comparison selected with those years as development. A new random seed supplies Monte Carlo precision and cannot restore independence of the historical period. Permit one immutable revised design, no promotion during the 16-replay look and no adaptive return to development after confirmation. If the new program lacks a genuine buyer or fails its source feasibility screen, stop before a further development run.
5. For a concrete new development gate retain 80 independent whole-calendar replays, each rebuilding the archive once. Pair all methods within replay. Compute one equal-origin mean per replay, with two fresh shared 4,096-path panels per distinct decision. Require one-sided 97.5% Student lower limits above the registered economic margin for every direct contrast in the primary deployment contract and time comparison. Require a positive lower limit versus the matched cold residual and same-$z$ random support, stable signs under whole-replay bootstrap sensitivity, and the original harm and timeout vetoes. Report the four-use and 64-use results regardless of direction. Freeze one primary contract in advance. If claiming success under any of multiple contracts or methods, adjust that family or use independent evidence. A conjunction requires all mandatory contrasts. These are approximate simulation tests conditional on fixed origins.
6. Only after a fresh development pass, freeze the entire pipeline and one release decision. A custodian can evaluate the 32 locked 2018–2025 origins once with causal sequential windows, no human feedback, no retries for scientific failure, and all arms reported. Repeat the same 80-replay paired design, lower-bound rule and vetoes at confirmation. Keep the independent source, online and evaluation streams. Adjacent origins share 1,260-day histories. Provide yearly and leave-one-year-out diagnostics. Monte Carlo inference on the 32 fixed forecast laws cannot establish that future crisis frequencies or realized-market tail savings generalize. Eight calendar years remain eight years. A clean seal is valuable but cannot provide a blanket guarantee of statistical validity.

**Calibration scope.** The [G0 checks](https://github.com/erzhu419/KG_op/blob/67449e3ddb1935149ead2b92e6742bdb0af694a8/MetaPrior_FourPillars/src/metaprior_hedging/g0_audit.py#L61-L113) establish pooled volatility and mean absolute daily return tolerances for an unhedged book. The 2.14% and 6.00% errors refer to mean block length 10. All three block lengths passed. The same 1999–2000 record gives a simulated 60-day loss p95 of 9.03% versus 3.18% observed across only eight realized windows. This discrepancy justifies caution about the tail. It cannot decisively validate or invalidate the conditional hedged CVaR law. The 1998 generator refinement and the overlap of the held-forward dates with later source work should remain disclosed.

## 2B. One future replacement with a cheap rejection test

A candidate is **time-varying traffic engineering on the SNDlib Abilene network**. The [catalogue](https://sndlib.put.poznan.pl/abilene.overview.action) provides 12 nodes, 15 links, 132 directed demands and 48,096 five-minute matrices. The [data notes](https://sndlib.put.poznan.pl/download/abilene-rm.txt) describe the accounting data, inferred destinations and missing dates. Take only topology and installed capacities from the [static network record](https://sndlib.put.poznan.pl/download/sndlib-networks-native/abilene.txt). Its default demand is scaled from the six-month peak and would contaminate a chronological experiment.

Propose one route review every 15 minutes, including the option to hold, so 64 review opportunities occur in 16 continuous hours. The menu contains feasible limited path changes with unsplittable flows, common route-change and stretch limits, and causal recourse only at scheduled boundaries. Score the upper-tail mean of peak maximum link utilization over the three five-minute intervals. Use contiguous windows, never bridge a missing date. Predefine whether routes carry over and give every policy the same initial-state information. Let direct methods carry state where permitted. A real operating cadence and price must still be justified.

**Before building any stochastic simulator**, compute a pathwise lower bound for each observed matrix. Over the $2^{12}-2=4{,}094$ directed nontrivial cuts, maximize traffic that must exit the cut divided by installed capacity exiting it. The maximum of these bounds over three intervals is $L$. A clairvoyant splittable multicommodity min-congestion LP without change restrictions can tighten it. Every feasible route trajectory has peak congestion at least $L$. CVaR is monotone. With $P>0$ the strongest causal free proxy's risk under a common law, the largest attainable relative risk reduction satisfies

$$
1-\frac{R^\star}{P}\ \le\ 1-\frac{\mathrm{CVaR}_{.95}(L)}{P}.
$$

Use the same conditional-risk aggregation for both terms. The inequality holds exactly for a common empirical scenario law. For population claims propagate joint uncertainty in the two quantities. If an upper limit on this optimistic improvement fails to clear 15%, retire the candidate. If the ceiling clears it, require an actual feasible policy with a lower confidence limit above zero on $.85P-R_{\rm feasible}$ on fresh source data before proceeding. Then test against a demand-aware LP rounding policy, a persistent direct learner, an optimized batched simulator and the 352-call advance direct benchmark. A weak proxy or a loose fractional bound cannot establish purchase value. A 15% relative threshold is a proposed design choice, unrelated to the EMS 15-second threshold. I have not measured headroom on this network.

## 3. Editorial comparison and release

| Path | Scientific upside | Cost and risk | Decision |
|---|---|---|---|
| 1. Separate v2.1 hedging study | Could identify a useful link between conditional risk, sparse transfer and abstention | Strong volatility-gated rivals, unresolved independence of folds, weak evidence for incremental value, changed method and buyer | One source-only falsification experiment at most, contingent on a credible buyer. No delay to Paper 4. |
| 2. Frozen v1 | Existing replication-design laws, economic crossover and full-class separation answer one coherent acquisition question | Realistic negative illustration limits the scope and is already disclosed | **Highest editorial confidence. Submit this version after ordinary production checks.** |
| 3. New domain | Frequent decisions and a low-cost upper bound on possible improvement | Extra selection layer, new validity study and substantial scope | Separate future project only. |

The analytical question in v1 is when information changes the purchase decision under specified permissions and prices. A direct method winning in the observed regimes does not exhibit a two-sided real-world crossover. It does not independently validate Theorem 3. Avoid that claim. Keep the signed-off scientific text intact unless a disclosure is appropriate for the submission. Keep the research ledger available for transparency. The separate assessment of readiness does not imply a journal acceptance probability.

**Optional short disclosure for a production copy or a separate research record**

> In subsequent development screens, an EMS simulator failed its prespecified calibration criteria. A hedging simulator passed its source checks, but the archive-guided rule stopped at the planned 16-replay futility analysis against direct alternatives. Neither study progressed to confirmation. These results delimit the tested procedures and do not estimate an optimal acquisition frontier.

**Final disposition.** No new benchmark search, archive variant, timing adjustment or LLM proposer should be used to reverse the registered result. The best-supported contribution remains the conditional economics of acquiring simulation information.

