# Paper 4 v2 | Pre-build editorial ruling and proposed Phase-0 contract

**27 December 2026 · Operations Research, Simulation · Decision — REVISE_PLAN**

**Keep the fallback. Run both development screens in parallel after the locks below. Make static SIVAR-Race the sole primary method.** The case for buying an archive depends on whether it identifies a better challenger than the best direct use of the same information and resources. An archive that recovers support yet cannot improve that choice has failed the economic test.

This is a design review. All cutoffs, dates within the proposed splits, simulator parameters, and resource limits below are my proposed pre-data choices unless identified as sourced. They have no observed pass rates. No benchmark code was written, no benchmark outcomes were inspected, and no confirmation data were opened.

## Executive decision record

| Priority | Finding | Decision before implementation |
|---|---|---|
| P0.1 | With scalar paths the first 16-way elimination is a maximum contest at every proposed budget. | Count one complete policy–scenario path per call. Protect one incumbent until a fresh final duel. Drop the first elimination at 128 and below. |
| P0.2 | The operational model has no proved link from the variance decoder to CVaR order. | Price transfer mismatch, tail approximation, rank loss, and winner selection separately. Use the constructive test in §2 as a mathematical benchmark. |
| P0.3 | A finite menu and public simulator permit much smarter direct competitors. | Require the matched cold method, a domain proxy with local corrections, batched white-box direct computation, and a capable archive alternative. Freeze information and timing rights. |
| P0.4 | Neither historical data set identifies the entire proposed simulator. | Define forecast information, generator, path loss, validation, costs and operational decision before any method comparison. |
| P0.5 | Repeated paths cannot manufacture independent years. A cheap historical backtest may eliminate the economic premise. | Use a fixed-origin conditional simulation estimand. Report temporal sensitivity separately. Shorten the financial purchase horizon and price refreshes. |
| P0.6 | Gate feedback used to generate the next hypothesis spends the holdout. | Keep all synthesis inside Build. If studied, run R1 in a separate, costed experiment. Lock the candidate before Gate. Defer R2. |

### Evidence and custody

GitHub resolved the [v1 tag](https://github.com/erzhu419/KG_op/tree/paper4-v1-or-ready-20261214) and fallback branch to [62310b4b](https://github.com/erzhu419/KG_op/commit/62310b4ba4e88292cceeeedd88841d703304b42c). The [v2 branch and requested commit](https://github.com/erzhu419/KG_op/commit/1c5f30a795467ad1d3021a5b4f9095af210c16bc) matched. The [one-commit comparison](https://github.com/erzhu419/KG_op/compare/62310b4ba4e88292cceeeedd88841d703304b42c...1c5f30a795467ad1d3021a5b4f9095af210c16bc) contains the plan and roadmap only. All three uploaded documents matched the pinned Git blobs. The [Hegel reference](https://github.com/erzhu419/Assumption-Agent/commit/de4a7f672ece3610d95b51704c03e23274ee141b) is an audit-documentation commit. It motivates the idea but does not establish that a reusable proposer works here.

I checked the pinned [acquisition model](https://github.com/erzhu419/KG_op/blob/62310b4ba4e88292cceeeedd88841d703304b42c/MetaPrior_FourPillars/paper/sections/03_acquisition_economics.tex), [replication theorems](https://github.com/erzhu419/KG_op/blob/62310b4ba4e88292cceeeedd88841d703304b42c/MetaPrior_FourPillars/paper/sections/04_replication_design.tex), [statistical boundaries](https://github.com/erzhu419/KG_op/blob/62310b4ba4e88292cceeeedd88841d703304b42c/MetaPrior_FourPillars/paper/sections/05_statistical_boundaries.tex), [Study 3](https://github.com/erzhu419/KG_op/blob/62310b4ba4e88292cceeeedd88841d703304b42c/MetaPrior_FourPillars/paper/sections/06_study3_acquisition_interior.tex) and [Studies 1–2](https://github.com/erzhu419/KG_op/blob/62310b4ba4e88292cceeeedd88841d703304b42c/MetaPrior_FourPillars/paper/sections/07_studies1_and_2.tex). The plan’s “1C” means `thm:fixed_signal`. Use labels throughout drafting because the pinned manuscript numbers theorems in appearance order.

The Round 3 assessment is an independent readiness opinion. It did not rerun the paper or constitute a journal decision. Maintain a read prohibition on all 390 reserved templates. Cite the existing development aggregate only. The 0/17 finding supports stopping that package. The five proposed explanations are hypotheses, and 85.71% is the fraction of fitting calls, versus 66.67% of all online calls in the stated cell. A 16-call-per-policy average does not ensure a reliable tail comparison. No claim that R1 would have abstained on MMLIB100 is licensed.

## 1. Editorial architecture

**One paper, one purchase decision.** Keep the five v1 theorems and all three studies in the scientific record. Compress their presentation. The claim is about an archive-informed choice under a stated tariff. The main finding, conditional on confirmation, should name the information contract, one reference budget, the actual direct challenger, uncertainty in physical units, and the price or horizon that reverses the recommendation. Use “real-data-calibrated simulators” until there is independent evidence for real deployment outcomes.

| Regular manuscript allocation, including figures and main tables | Pages |
|---|---:|
| Abstract, managerial question, contributions, closest literature | 3 |
| Timing, information sets, observation model, cost frontier and sign floor | 4 |
| Replication laws in one comparison, assumptions and compact Study 1 | 3 |
| Constructive crossover, Proposition 4 and Study 3 in one illustration | 3 |
| Static algorithm, new guarantee, matched-CRN witness and limits | 6 |
| Benchmark validity, controls, estimands, protocol and measurement | 3 |
| Main Study 2A with named contrasts, time, mechanisms and economics | 5 |
| Second track disposition and frozen Study 2B negative boundary | 1 |
| Limitations, decision rule, conclusion and layout reserve | 2 |
| **Total excluding references** | **30** |

The [journal instructions](https://pubsonline.informs.org/page/opre/submission-guidelines) cap a regular manuscript at 30 pages excluding references and the companion at the manuscript length. Group main tables after references and count them. Keep the abstract text-only within 200 words and the introduction equation-free. With the reported 22-page v1 companion, additions require replacement. Target 28–29 companion pages, for example 15 for condensed prior proofs, 5 for the new proof and checks, 5 for simulator validation, 4 for second-track and sensitivity evidence. Put executable manifests and exhaustive tables in the replication package. Keep arguments essential for validity in the article or companion. If the page test fails, remove peripheral joint-mode expansions before removing the economic comparison or the contrary study.

Predeclare EMS as lead **if both confirm**. Otherwise lead with the sole confirming track. State the other result and all failed gates in the article. A two-domain headline requires both. Never choose the headline by largest observed standardized effect.

## 2. The theoretical contribution worth building

### 2.1 Why the original bound is incomplete

For upper-tail probability $\tau=.05$, empirical Rockafellar–Uryasev (RU) risk averages the largest $n\tau$ observations with a fractional boundary weight. For $n\le20$ this is exactly the maximum, including ties. With $B_1=B_t/4$ and 16 finalists, even spending **all** remaining calls on the first round allows only 3, 6 or 12 paths per policy. At 12 iid continuous draws the chance of seeing no value above the true 95th percentile is $.95^{12}=.54036$. With two survivors' scores computed on the same CRN panels, pairing may help or hurt. It cannot supply missing tail observations.

A simple reversal illustrates the issue. An action with unit loss with probability .05 and zero otherwise has true CVaR 1. A constant .6 competitor wins in population. With 12 draws the risky action wins the empirical contest with probability .54036. More generally for losses of range $L$, the largest possible downward bias of the empirical RU minimum is

$$
L(1-\tau)\Pr\{\mathrm{Bin}(n-1,\tau)=\lfloor n\tau\rfloor\}.
$$

For a scalar loss write $S(t)=\Pr(Y>t)$ and $h(s)=\min(1,s/\tau)$. Its exact bias is the integral of $h(S(t))-E h(\mathrm{Bin}(n,S(t))/n)$ over $t$. This follows by integrating the survival representation of the population and sample tail means, subtracting the common negative-axis offset. The integrand increases to $\tau$ and then decreases by monotonicity and the $1/\tau$ Lipschitz constant of the binomial averaging operator on this function. The binomial truncated first moment gives the display at $\tau$. A two-point distribution attains it. At 64 paths this bound still equals .21725 times the range.

Three more issues matter.

* **Support transport.** In v1 the active source pair is uniform, signs are fair, sites are iid Walsh rows with independent Gaussian innovations, and MAP error averages over designs. Elimination of a common scale remains algebraically true for nonzero sums in other distributions. The scaled Dirichlet likelihood and the error exponent require the stated observation law. Lemma 4 is a true-column moment SNR result under additional moments. It does not handle false-column competition or decide operational depth.
* **Tail shape.** The v1 two-world moment counterexample survives perfect support and sign estimation. A shortlist may exclude the optimum forever. A common multiplier can rank actions only up to a measurable approximation residual.
* **Probe law.** Paired CRN changes the experiment. In the ideal zero-mean common-factor limit $Y_\pm=e^{\pm\sigma b/2} Z$, one paired absolute ratio reveals the sign almost surely. The independent-probe sign floor cannot be carried into that experiment.

### 2.2 Proposed theorem — conditional rank loss with protected actions

Let $R_i$ be population risk conditional on the target, $V(A)=\min_{i\in A}R_i$, and use nested retained sets $A_0,\ldots,A_J$ ending in a singleton. Condition on latent problem parameters and the complete past before each fresh stage. All expectations below average over the indicated randomization. For that stage, fix a best $j$ of the current set, $\Delta_i=R_i-R_j$, and mandatory retained set $P$. Retain the $h\ge1$ best remaining scores. Define $g=V(P)-R_j$ or $\max_i\Delta_i$ if $P$ is empty. When $j\in P$ the stage loss is zero.

For $0\le u<g$, among unprotected actions with $\Delta_i>u$, sort upper bounds on conditional inversion probabilities $\Pr(\widehat s_i\le\widehat s_j)$ as $p_{(1)}\ge\cdots$. Put

$$
T_h(u)=\min\left(1,\min_{0\le l<h}\frac{\sum_{k>l}p_{(k)}}{h-l}\right),
\qquad L(A)=\int_0^g T_h(u)\,du.
$$

Use zero when there are fewer than $h$ such actions. Let $E$ be the event that the archive supplies a target-compatible support, measurable before calibration given the latent state. Then

$$
E[R_{\rm out}-V(A_0)]
\le E[1_{E^c}g_0]+E[1_E L(A_0)]
+\sum_{r=1}^{J-1} E L(A_r).
$$

**Proof.** Loss increments $V(A_{r+1})-V(A_r)$ telescope exactly. An increment above $u$ requires $h$ bad competitors to outrank $j$. After discarding any $l<h$ events, at least $h-l$ inversions remain. Bound that count by its expectation divided by $h-l$, discard the largest marginals, then integrate the tail. Protected actions cap the increment. On an incompatible archive charge that cap for screening only. Later conditional losses still apply on every branch. No independence across policies or multiplication of unconditional survival probabilities is used.

The count inequality is the classical Rüger–Morgenstern bound, summarized in [Padmanabhan and Natarajan](https://doi.org/10.1287/ijoo.2019.0038). Credit that result. The proposed contribution combines it with conditional regret increments, paired estimation errors and a purchase separation. The per-threshold bound is sharp given only the individual upper probabilities. For $q=T_h(u)>0$, $\sum_i\min(p_i,q)\ge hq$. Reduce these capacities to sum $hq$ and divide by $q$. The resulting vector lies in the convex hull of indicators of $h$-subsets. On an event of mass $q$ randomize over those subsets, elsewhere activate none. This attains the count bound. Joint sharpness over every threshold and stage is not asserted. For example $p=(1,.02,.02)$, $h=2$ gives .04 versus .52 from the simple expected count divided by two.

In the exact copy/redraw single-pair experiment, with $D$ labels and the prescribed MAP rule,

$$
\Pr(E^c)=\rho P_e+(1-\rho)(1-1/D).
$$

This prices chance matches correctly. Use a uniform bound on $g_0$ before multiplying by that probability, or keep the weighted expectation. An operational compatibility error must be independently justified. The proof also accommodates an incumbent protected through multiple stages. There is no such cap relative to nominal in an unprotected final choice.

### 2.3 A computable Stage-1 term

Freeze the design conditional on the past, including any nominal features. For mean and variance use separate ridge designs with unpenalized intercept and linear weights $w_i^\mu,w_i^v$ on the $n_1$ observed site means and unbiased sample variances. For a design matrix $X$ and query $\phi_i$ the weight is $X(X^\top X+\Lambda)^{-1}\phi_i$. Here $\Lambda$ uses the same objective normalization as the implementation. A fixed offset can be subtracted and restored for the mean. Use $r_1$ iid **vectors** of paired outcomes. With a frozen multiplier $q$ the score is $\widehat\mu_i+q\sqrt{(\widehat v_i)_+}$. This is a screening score only.

Assume finite fourth moments and $v_i>0$ for this corollary. Set $d_i=R_i-\mu_i-q\sqrt{v_i}$, $c_i=q/(2\sqrt{v_i})$, $e_i=\widehat\mu_i-\mu_i+c_i(\widehat v_i-v_i)$. For rival $i$ versus best $j$ use

$$
a=\Delta_i-(d_i-d_j)+E(e_i-e_j),\quad
v=\operatorname{Var}(e_i-e_j),\quad
b_R=\sum_{\ell\in\{i,j\}}\frac{|q|E(\widehat v_\ell-v_\ell)^2}{2v_\ell^{3/2}}.
$$

The global square-root linearization remainder is bounded by $\delta^2/(2v_i^{3/2})$, also when $v_i+\delta<0$. Thus the score difference is at least $a+W-U$ with centered $W$, variance $v$, $U\ge0$, $EU\le b_R$. For an inversion of probability $p$, Cauchy–Schwarz on its centered indicator gives $ap\le\sqrt{vp(1-p)}+b_R$. Consequently use

$$
p_i\le\begin{cases}
\displaystyle\frac{v+2ab_R+\sqrt{v[v+4b_R(a-b_R)]}}{2(a^2+v)}, & a>b_R,\\
1,&a\le b_R.
\end{cases}
$$

This exposes sign estimation, scale, approximation and ridge bias together. For centered CRN coordinates $X_s,X_t$ in a single scenario with covariance $\sigma_{st}$, write $m_{ab}=E X_s^a X_t^b$. The mean–mean, mean–variance and variance–variance covariance entries of site statistics are respectively

$$
\sigma_{st}/r_1,\qquad m_{12}/r_1,\qquad
(m_{22}-v_sv_t)/r_1+2\sigma_{st}^2/[r_1(r_1-1)].
$$

Sandwich this block covariance by the contrast weights. This gives the explicit $n_1,r_1,k_S$ dependence through actual leverage, residuals, and replication. Dimension alone gives no rate for an ill-conditioned menu. A fitted target multiplier would add uncertainty terms. Deterministic zero-variance actions can instead use the exact score distribution.

### 2.4 A paired finite-sample Stage-2 term

With fresh iid scenario vectors and fixed finalists let $D_n=\widehat R_i-\widehat R_j$ be the **paired** empirical RU score contrast. Write $b_i(n)=R_i-E\widehat R_i$, $d=\Delta_i-b_i(n)+b_j(n)$ and $v_n=\operatorname{Var}(D_n)$. A deterministic score hurdle for either action is added to $d$ with its sign. With finite second moments use the exact inversion probability if available, otherwise

$$
p_i\le v_n/(v_n+d^2)\quad(d>0),\qquad p_i\le1\quad(d\le0).
$$

This is Cantelli's sharp bound given a mean and variance. Compute $b_i$ from the survival integral. To compute $v_n$, integrate the covariance kernel of $h(\widehat S_i(t))-h(\widehat S_j(t))$ over two thresholds $t,s$. Each cross term uses the two exceedance counts from a four-cell multinomial with probabilities supplied by the paired law. Equivalently use $(n/2)E(D_n-D_n^{(1)})^2$ as an upper bound by replacing a whole paired row independently (Efron–Stein). With common location shifts paired variances and differential optimism can both vanish. Arbitrary CRN need not reduce variance. Without these moments or a defensible tail envelope the rank theorem still holds with true inversion probabilities but may yield only a trivial upper bound.

These are population inequalities. Unknown moments estimated on the same race are not certificates. The useful operational outputs are the observed screening gaps, paired inversion rates, and where the bound becomes vacuous. Use fresh panels in both rounds. Pooling after adaptive survival requires a separate analysis.

### 2.5 A nonvacuous purchase theorem under matched CRN

This constructive corollary is the strongest reason to proceed. It gives an actual separation under a changed observation law. It is deliberately stylized. The operational screen in §6 is a different implementation.

* Take $D=K=2{,}048$ disjoint Walsh pairs in $d=4{,}096$ with the v1 one-negative-product menu. Each label is special for exactly one action. Use $b=.4$, $\rho=.9$, $M=24$, $B_s=256$, $r_s=8$, $B_t=256$, $H=64$. Source rows and innovations satisfy the v1 invariant MAP theorem. It gives $P_e\le 7.251\times10^{-8}$ from $(D-1)[2e^{1/8}(1+2b\sqrt{112})((1+\cosh(b)^{-3.5})/2)^{32}]^{24}$. The resulting target-label miss probability is below .1.
* In each fresh online scenario all actions share standardized Gaussian correlation $c=.8$, for instance $\sqrt c Z+\sqrt{1-c}\epsilon_i$ with independent normals. Their marginal scales are $e^{\pm b/2}$ per v1. Each purchased policy output costs one call. Neither side observes latent shocks or an entire scenario vector for free. Allow direct methods to choose which scenarios to share. Normalize regret by the high-minus-low population CVaR gap.
* Call the predicted special action A. Choose distinct other actions B, C, D by a fixed rule. Spend $2\times32$ on A and B, a saturated balanced design for the two levels. When A has smaller sample variance, admit A and B to the challenger race. Otherwise admit B and D. Keep C as a protected reference. Spend $2\times32$ fresh calls to pick a challenger by empirical CVaR and $2\times64$ fresh calls for its duel against C. Total cost is 256. There is no assumption of a special free proxy in this witness.

**Calibration.** On a support match, the probability of reversing the sample variance order equals
$F_{31,31}((r-g)/(r+g))<.00031$, where $F$ denotes the F CDF, $g=e^b-e^{-b}$ and $r=\sqrt{g^2+4(1-c^2)}$. To see this, remove the sample means by orthogonal projection. Each of the 31 residual coordinates contributes a Gaussian quadratic difference with eigenvalues $(g\pm r)/2$. Summing gives the ratio of two independent chi-squares.

**Race.** Let $X,Y$ be the paired standardized low- and high-scale samples. The empirical upper-tail functional $C_n$ is the maximum weighted average with weights in $[0,1/(n\tau)]$ summing to one. Write $w_X$ for its optimizer on $X$. A misranking implies
$w_X^\top Y\le C_n(Y)\le e^{-b} C_n(X)$. Conditional on $X$, the left side is normal with mean $c C_n(X)$ and variance $(1-c^2)\|w_X\|^2$. With $k=\lceil n\tau\rceil$,

$$
\|w_X\|^2=\frac{k-1+(n\tau-k+1)^2}{(n\tau)^2},\qquad
a_n=\frac{c-e^{-b}}{\sqrt{1-c^2}\|w_X\|}>0.
$$

Since $C_n(X)$ exceeds or equals the $k$th largest standardized observation $X_{[k]}$, the paired error is bounded by $E\Phi(-a_n X_{[k]})$. Its elementary upper sum uses $F_n(x)=\Pr\{\mathrm{Bin}(n,1-\Phi(x))\le k-1\}$, $x_j=-2+j/4$, $j=0,\ldots,24$, $x_{25}=\infty$.

$$
e_n\le F_n(-2)+\sum_{j=0}^{24}\Phi(-a_n x_j)[F_n(x_{j+1})-F_n(x_j)].
$$

The resulting upper bounds are .326877 and .281691 at 32 and 64. Charge all support and sign errors at unit regret. With correct sign and support the special-low branch must survive both races. The special-high branch contains only low actions after screening. By the fair sign and fresh panels,

$$
r_A\le .1+.9\{.00031+\tfrac12[.327+(1-.327).282]\}
=.3328327.
$$

**Direct lower bound.** With probability one half the special action is the unique low one. Couple to a null transcript in which all actions are high with the same CRN structure. Until the special label is probed all outputs agree pathwise. Under that null the uniform hidden label is independent of the queried set plus the terminal guess, of size at most $C_H+1$. Consequently every menu-confined direct policy at $C_H=352$ satisfies

$$
r_{\rm direct}\ge\tfrac12[1-(352+1)/2048]=.413818359375.
$$

This establishes strict advantage at a finite horizon even with matched CRN. It requires uninformative labels, restricted probes, the special-action structure, and the specified stochastic law. No $1-B_t/K$ floor holds for structured menus in general. A free covariate that identifies the optimum makes the floor zero. The v1 two-group case supplies a second warning. A separate proof is needed for an unrestricted probe class.

**Check file.** The accompanying deterministic Python script uses 60-digit mpmath arithmetic, no observations. It checks the upper sums, sign CDF, offline bound, rank formula on finite grids, tail-bias identities, and call arithmetic. A second calculation encloses the witness constants with 52-digit interval arithmetic. It integrates a Taylor expansion with a remainder bound for the normal CDF and bounds the geometric remainder in a series for the incomplete beta integral. The unrounded transfer upper expression is enclosed below .332661. These checks verify numerical inequalities in the proposed proof. They are independent of the operational dossiers.

## 3. Track 1 — NYC EMS

### 3.1 Data and estimand

The [FDNY data description and fields](https://data.cityofnewyork.us/Public-Safety/EMS-Incident-Dispatch-Data/76xm-jjuj) describe an incident-level CAD record with geography deliberately aggregated. Initial severity, creation, first assignment and response milestones can support a demand and timing model. The incident file alone cannot establish a unit-level origin–destination matrix, staffing, completion of handoff, or hospital service capacity. Do not turn the close time into return-to-service time. Derive a road proxy from a dated [NYC LION network](https://www.nyc.gov/assets/planning/download/pdf/data-maps/open-data/lion_metadata.pdf?r=21a) with traffic direction, water crossings and shortest paths. Lock the receiving-site file, receiving eligibility and vintage separately. If missing, use explicit synthetic receiving nodes and label them.

Use high-priority **initial** severity 1–3 as a study definition. Collect time from CAD creation to first eligible simulated unit on scene, in seconds. Preserve all generated arrivals, including those whose historical timing fields are invalid or absent for fitting. Use validity flags when calibrating durations. Separate assignment delay from turnout and driving. Fit a combined assignment-to-arrival distribution if turnout cannot be identified. No second turnout draw in that case. Report invalid, missing, duplicate and cancelled records and freeze their treatment before comparing algorithms.

For a patient-level claim the primary risk of policy $x$ at an origin is

$$
R_x=\inf_z\left[z+\frac{E\sum_{a=1}^{N}(T_{xa}-z)_+}{.05\,E N}\right],
$$

where $N$ counts exogenous high-priority incidents in the scored shift. The common denominator must not change with service, dispatch, censoring or abandonment. Charge one **whole shift per policy**, including initialization and drain. For an empirical shift library sample shift traces with probability proportional to $N$ and use their within-shift average hinge. A uniformly tagged high-priority patient within that trace has exactly the desired scalar law. Use this tagged patient, shared across policies, for the scalar variance decoder and the Stage-1 theorem. Also test using all patients for calibration as a resource-matched improvement. Give every method the full trace.

For racing and truth panels use all eligible incidents with per-trace weight $1/N$, averaged over the size-biased traces. This integrates out tag randomness. Zero-count traces have zero weight. The independent sampling unit is the complete trace. If every trace is reused from a small empirical library, report its effective number of distinct days. Independent sampling from that library only supports a conditional claim. A rival may enumerate the entire library on the time track. The rank theorem and paired contrast apply to this generalized RU score, but the scalar binomial bias formula is exact only with one tagged outcome. For the all-patient estimator replace its binomial law by the trace-average exceedance law. Its expected downward bias is no larger than for random tags by conditional concavity of the RU minimum. The scalar budget warning is exact for finance. It does not imply that a six-shift all-patient EMS estimate equals a maximum. Separately report shift-level congestion and ordinary-priority harm under the original, unweighted shift law.

### 3.2 Proposed physics to freeze

| Component | Primary prescription |
|---|---|
| Geography and operations | 24 fixed contiguous zones formed from source ZIP areas, with borough constraints, source load balancing and deterministic tie rules. Use 08:00–16:00 local time, 8 hours of common incumbent warm-up, retain queues and busy vehicles. Resolve daylight saving in elapsed time. Keep dispatching until all scored incidents receive service. |
| Demand | Bootstrap complete marked day traces from the past 336 days ending 28 days before origin, same weekday and holiday class, retaining simultaneous spatial peaks. If fewer than 12 eligible days, pool the same weekday then the same weekday/weekend class. Record fallback. Resample marks together. Forecast surge by an as-of predictor only. |
| Fleet | Source-only fixed $U=\max(48,\lceil\bar W/(480\times.75)\rceil)$ for mean 8-hour busy ambulance-minutes $\bar W$ from a prespecified workload model. Estimate workload by summing expected travel, scene, transport, offload and recovery minutes over arrivals, excluding waiting for assignment. Minimum one base unit per zone. Keep $U$ fixed across methods. Validate ±10% fleet stresses. This is an assumed staffing model. |
| Dispatch | One server per unit. Priority queue by initial segment then creation time then incident ID. Send earliest predicted available eligible unit on the network. Ordinary calls respect integer local reserves until a 10-minute waiting override, high-priority calls ignore reserves. Allow an idle unit from any reachable zone when local supply is exhausted. No interruption of active care. Idle relocations can be diverted with travel already incurred charged. |
| Spillover and relocation | Primary search across all connected zones with deterministic travel-time tie break. Reposition at 30-minute reviews to reduce forecast reserve deficits, at most one outbound idle unit per donor per review, no teleporting. Charge return legs. Test restricted mutual aid separately. |
| Travel and service | Use source-calibrated hour and area travel multipliers with shared corridor shocks and incident residuals. Use initial mark–conditioned scene and transport draws. Route transported patients to nearest eligible receiving node. Use FCFS offload servers, then release. In the absence of identified offload data use an explicit scenario with lognormal service mean 25 min, CV .5, servers sized to .80 source traffic intensity rounded up. Stress means 15 and 40 min and unlimited servers. |
| CRN | Key randomness by origin, replication, incident, type of draw, corridor and time block. Share shocks even when policies change event order. Never key all draws to the next dispatched vehicle. Test that changing policy evaluation order preserves each policy path. |

Apply a 28-day release lag throughout the source replay. Use the available part of 2021 for geometry and input calibration, 1st and 15th of each 2022 month for 24 historical source contexts. Use the first two Mondays and first two Thursdays each month of 2023 (48 development origins), then the first four Mondays and first four Thursdays each month of 2024 (96 confirmation origins). This is a fixed weekday study. Define forecast load as the mean high-priority count of the pre-origin eligible days. Mark forecast upper-quartile load using a 2022-source-frozen threshold as a stress stratum, and include all scheduled origins in the primary estimand. If the goal is a pure surge study, define and validate an ex-ante alert before freezing the dates. Ex-post severe days cannot serve as a prospective trigger.

### 3.3 Menu, basis and reasons to stop

Create 2,048 distinct, feasible policies before any outcome query. Include 512 workload-proportional perturbations, 512 expected-coverage/queue-proxy solutions, 512 local swap and reserve neighbors of good proxy solutions and 512 constrained space-filling policies. Include the best analytical solution and plausible status quo exactly. Enforce minimum coverage and common fleet, integer reserves bounded by local stock and legal relocation thresholds. Deduplicate by action parameters and replenish within family by a fixed sequence. A second evaluation restricted to a strong proxy neighborhood tests whether the advantage comes only from excluding obvious bad policies.

Use 24 workload-adjusted coverage slacks, 24 reserve shares, products on 32 fixed physical links (a connected 23-edge travel tree plus nine strongest ex-ante flow links), and eight scalars, totaling 88 raw columns. The scalars are weighted nearest and second-nearest coverage, weighted uncovered demand at 8 and 12 minutes, two largest zone deficits, cross-zone backup capacity and relocation trigger. Supply the features to all controls. Remove exact dependencies, including fleet-sum constraints. Residualize products against their parents in a frozen reference measure. Log rank, leverage and effective singular dimension. A 24-zone model with 88 derived columns has fewer than 88 independent decision dimensions.

Validate using source-only held-forward dates before method comparisons. Proposed tolerances on aggregate untouched validation blocks are ≤15% relative error for mean high-priority arrivals and response median, ≤20% for the response 90th percentile, and ≤25% for the 95th. Compare borough disparity and peak co-occurrence too. Use 2021 Q4 for this check after Q1–Q3 fitting. For origins with fewer than 336 prior days, truncate on the left to 1 January 2021. A historical lag is an assumption for retrospective replay unless archival release times support it. Keep approximate service parameters separate from calibrated quantities. If offload sensitivity reverses the result, scope the claim to the specified queue model. If it destroys the only credible calibration, withdraw the real-world interpretation.

Measure the gap from nominal to good policies, effective policy diversity, cross-zone recourse frequency, and held-out improvement in both variance and tail ranking over main effects, a degree-matched rewired graph, and disabled mutual aid. Report precision among plausible top candidates. A large global fit can coexist with no improvement there. No branch may choose $U$, corridors, demand inflation or the action distribution to maximize transfer.

## 4. Track 2 — a defensible financial simulation

### 4.1 What is genuinely nonconvex

A single admissible flat-continuation path can settle the narrow question. Let current drift be .02. Pay a fixed fee $F>0$ when a band is crossed and the position resets. The loss component is $F\,1\{b<.02\}$. At bands .010, .0175 and .025 the losses are $F,F,0$. The middle is the midpoint and costs more than the average. On a degenerate path law CVaR equals that loss. The example can use equal terminal values absent fees and identical terminal liquidation conventions. It rules out blanket convexity in the policy parameters. Mandatory liquidation, discrete fees and state-dependent trade sizes can give the same obstruction.

Multi-period trading admits [convex formulations](https://web.stanford.edu/~boyd/papers/cvx_portfolio.html). Proportional and convex quadratic trading costs alone do not establish nonconvexity. A fixed-strike option's payoff is linear in its notional on each given path. [Fixed fees](https://web.stanford.edu/~boyd/papers/portfolio.html) change the continuous formulation, yet mixed-integer representations, batch enumeration, piecewise threshold enumeration, cached state transitions and convex approximations remain viable. After a scenario matrix has been computed one can simply choose the lowest of 2,048 empirical risks. The operational question is how expensive it is to construct useful comparisons.

### 4.2 Lock a simulation with an actual mandate

* Use the daily value-weighted total-return panel of [49 French industries](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_49_ind_port.html). Treat returns as research indices. Align market factors and RF by common observed trading dates. Market excess return plus RF yields the market total return. The five-factor series supplies state variables. It is not a menu of costless traded hedge contracts.
* Start with a non-saleable 49-industry buy-and-hold book, equal initial weights and NAV 1. Hedge it with a financed short overlay of 12 source-frozen industry baskets. Use disclosed synthetic total-return instruments and a fixed bank of 12 cluster memberships from deterministic average-linkage clustering of 1990–1997 daily returns at distance one minus correlation. Cut at 12, break ties by the first French industry index, equal-weight within basket and freeze the map. Report the memberships. Include a no-discretion benchmark with the same mandate. Require initial gross hedge .50 NAV and a common permitted voluntary target interval [.40,.60] with per-basket cap .10. No conversion of the whole book to cash. No uncharged option or collar.
* A policy selects 12 target shares, 12 rebalance bands between .25 and 2 percentage points of NAV, 12 partial reset fractions in [.25,1] and a drawdown stop in [5%,20%]. Fix the balance sheet, liability, collateral reserve, financing formula and maintenance test across policies. On first crossing of the trailing peak-to-current total wealth drawdown threshold, reduce the overlay to .40 of NAV at the next legal execution and maintain that lower target thereafter. A voluntary drawdown stop and a contractual margin breach have different event records. Freeze the order of marking, interest, mandatory closeout, voluntary orders and terminal liquidation. At close $t$, mark previously held positions, settle cash, check maintenance, compute signals using observations available through $t$ and execute voluntary orders at the next scheduled price. Never use day $t+1$ returns in a day $t$ trade.
* One explicit **scenario** is segregated collateral .15 initial NAV, maintenance .20 times gross overlay, collateral earning lagged RF plus marked overlay gains less carry and charges, mandatory closeout on a deficiency with 50 bp additional slippage, and no re-entry after mandatory closeout. Charge each nonzero basket order .1 bp of initial NAV plus 5 bp of amount and $10^{-3}$ times squared trade in initial-NAV units. Use a 50 bp annual borrow spread on short exposure, charged daily at 1/252. Include entry, mandatory trades and terminal unwind. Finance collateral at lagged RF plus 50 bp annually. Include the offsetting initial funding liability in net wealth. For a return swap on a basket, pay its total return and receive lagged RF on short notional. Do not count the collateral as extra initial wealth. If wealth becomes nonpositive, close out, book the deficit and terminate. Stress costs at half and twice the base and stress the maintenance requirement. These prices are modeling assumptions and need economic calibration before investability claims.
* Minimize 95%-CVaR of 60-session **net terminal loss in basis points of initial NAV**. Keep maximum drawdown, turnover, mean P&L, margin frequency and shortfall versus the mandate as separate safeguards. Do not select the terminal versus drawdown objective after screening. Generate four equal menu strata from proxy-efficient policies, band/stop perturbations, near-optimal neighbors and feasible space-filling policies. Preserve a mandate-compliant static reference. Use an 80-column dictionary of 36 per-basket controls, 12 ex-ante risk contributions, 12 volatility-to-band ratios, 12 selected cross-basket exposures and 8 global exposure, cost and trigger summaries. Detect redundant columns and trajectories.
* For each trigger, report how often it binds overall and in the tail, and how often it changes the best policies. Compare trade and liquidation fingerprints on common paths, the overlap of top proxy candidates with near-optima, a projected convex tracking solution, and the same simulator with fees and forced liquidation disabled. A model can be formally nonconvex and effectively one-dimensional. If an economically legitimate endpoint dominates, retain it and let the track fail.

The [French library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) reconstructs historical series as files update. It documents missing values −99.99 and −999 and the FIZ/CIZ transition beginning with the January 2025 release. Decode sentinels **before** unit conversion. Validate dates, sign conventions, missingness and portfolio coverage, freeze file vintage and checksums and provide retrieval instructions and aggregate checks. Its terms prohibit redistribution. Sequester the full ZIP inside a data custodian and expose only date-filtered tables. A revised snapshot is retrospective even with correct chronological indexing. FF5 data for early dates are reconstructed research variables. Do not imply that those series were then publicly available.

Use [EIA](https://www.eia.gov/petroleum/data.php#prices) only as an auxiliary past-available state variable with recorded publication time and revision policy. Drop it from primary signals if the as-of history cannot be established. Use differences scaled by past volatility for a series that can be nonpositive. Spot prices do not finance a rolled futures strategy. The [EIA NYMEX futures table](https://www.eia.gov/dnav/pet/PET_PRI_FUT_S1_D.htm) explicitly ends after April 5, 2024. No backfilling the gap or adding imaginary option quotes.

### 4.3 Time, conditioning and inference

| Period | Fixed role |
|---|---|
| 1990–1998 | Warm-up, data QA, features, common proxy specification and nuisance validation. |
| 1999–2010 | Two source origins each year at trading sessions 1 and 121, giving $M=24$. |
| 2011–2017 | Development origins at sessions 1, 61, 121 and 181 each year. 28 disjoint forward windows. |
| 2018–2025 | Same rule. 32 confirmation windows. Reject a calendar that cannot supply the full 60 sessions per window. |

At the open of session $s$, restrict all model fitting, preprocessing, regime estimation and resampling to observed and released data strictly earlier than $s$. Use 1,260 complete past trading vectors with a fixed five-session embargo plus any longer actual availability lag. Sample rows jointly across industries, RF, factors and eligible energy variables. Use stationary bootstrap with geometric block mean 10 sessions, sensitivity 5 and 20. Start uniformly on this past-only circular array and restart with probability .1. Do not wrap across its outside boundary into future observations. Apply a forecast-volatility filter estimated from that window only if specified before the run. For a simple base case use unfiltered blocks and call the model rolling historical resampling. A calendar label does not create a regime-switching model.

Do not select blocks from the target's subsequent 60 realized days. That is hindsight. Earlier confirmation history may enter later origin windows via a sealed automatic replay, with no method changes or human feedback. Purge labels and incomplete positions crossing every split. Archive and target windows can share lagged market data. That is legitimate information reuse if available to both sides and a reason origins are dependent. The [stationary bootstrap](https://doi.org/10.1080/01621459.1994.10476870) was developed for stationary weak dependence. Its use as a path generator cannot validate stationarity, future crises or the inferential unit.

Measure conditional generator risk on fresh paths. Separately show the **one** realized forward outcome per origin, calibration of volatility, drawdown and exceedance rates, and leave-one-year-out results. Even a pooled set of 32 forward returns has only 1.6 nominal tail observations. Never call that an estimate of 32 conditional 95% CVaRs. At four decisions per year, $H=64$ assumes 16 years of service, $H=256$ assumes 64. Require a one-year horizon of four decisions unless a documented multi-client contract justifies something different.

## 5. The competitor most likely to invalidate the method

**Mandate a nominal-seeded, cross-fitted residual-risk race.** A direct method can exploit the combination of a competent proxy and cheap local correction. Its strongest version may choose to spend nothing on regression. Give it that option without letting it see truth panels.

1. Compute a domain reference over all 2,048 actions. For EMS use expected covering with busy fractions, second coverage and queue delay. For hedging use projected convex tracking with costs and a covariance or historical downside proxy. Return the top feasible policy as incumbent. Price every actual full policy rollout. Computing a deterministic feature does not make a disguised backtest free.
2. Use the top 64 by proxy plus 64 greedy farthest-feature representatives outside that set as a calibration pool. Add protected reference and mandatory feasible endpoints. Use half the sites locally and half for regularized maximum leverage coverage on the full feature basis. Score the entire menu. Start from the same $B_1$ as the primary, then test a variant with no calibration and a variant with twice the Stage-1 fraction.
3. Regress on residuals from the domain reference. Include full ridge mean/scale, and a two-fold quantile/ES version. Keep all observations sharing one scenario in a single fold. For an out-of-fold quantile $\widehat z$ the second-stage response is $\widehat z+(Y-\widehat z)_+/.05$. Shrink its residual toward the proxy. Use exactly the same weighted hinge for EMS. Lock one proxy-only configuration without requiring a successful tail regression. For the .25, .50 and zero screening fractions, allocate the remaining calls to the same 1:2 total challenger-to-duel split at 256 or above and to a duel below 256, flooring to full paired rows. Within a nonzero fraction use four rows per site and a minimum of four sites. At large budgets permit additional direct racers with more breadth or depth. For an entrant restricted to 128 calibration candidates, cap distinct sites at 128 and spend any remaining calibration calls on full paired rows. Give the incumbent the benefit of ties. Log unused calls. No assumption of efficient ES regression with four independent shocks.
4. Nominate challengers by predicted risk and one diversity alternative when two slots exist. Carry the incumbent to the same fresh duel. At larger $C_H$, allow higher depth, wider allocation and direct finalists instead of constraining the entrant to a small-budget design. Tune a finite dispatch rule on training data only or retain each fixed configuration as a separate rival. Never select the lower truth-panel loss per origin as a deployable method.

### Required comparison set

| Family | Actual test |
|---|---|
| Zero-call | Best coverage/queue heuristic or mandate-constrained proxy. Charge elapsed time. |
| Straight direct | Uniform subset SAA, top-proxy adaptive CRN race, a pure incumbent-versus-neighbor duel and the residual-risk entrant above. Include an otherwise identical cold ridge screen on all features. |
| Structured direct | Regularized optimal-design linear elimination adapted for the score, and one competently tuned OAK or dimension-scaled GP with adaptive replication. Include the same final risk race where appropriate. |
| White-box | A legal off-menu calibration variant returning an on-menu action if the buyer can probe outside the list. EMS coverage optimization and batched event simulation. Finance projected convex MPC, vectorized historical scenario scoring and full enumeration when time permits. Under fixed calls price all path outputs, and under time allow shared computation and vectorization. |
| Strong offline | Same archive calls for a task-standardized multi-task ridge or rank ensemble with task-specific recalibration, and a joint mean/variance feature selector. Include direct learning from permitted previous targets in the sequential use case. |
| Mechanism controls | Common-scale, centered-log, signed pooling, no support, mean-only support, degree-matched scrambled support, frozen sign, no race, no protection and all replication depths. Match selection, ridge and resource rules except for the tested switch. |

Use the best locked non-archive method in each case and keep every registered direct challenger in G1. If a client can learn from earlier decisions, include a persistent direct learner that carries earlier allowed results and compare on the whole horizon. Report the v1 information-isolated experiment separately. Spatial dispatchers and quarterly investors rarely face a natural ban on learning. Side information shared with direct methods includes all the historical raw **inputs**, generator, features, forecast and feasible-set geometry. Any simulations required to train a deployment-specific selector are archive costs. No archive output or estimated support goes to a cold method.

**Literature repairs.** Correct the [SKIM-FA article link](https://www.jmlr.org/papers/v24/21-1403.html). [OAK](https://proceedings.mlr.press/v162/lu22b.html) and [dimension-scaled priors](https://proceedings.mlr.press/v235/hvarfner24a.html) motivate controls. [ERAHBO](https://rlj.cs.umass.edu/2026/papers/Paper150.html) treats performance and variability in AutoRL. [HyperBO](https://www.jmlr.org/papers/v25/23-0269.html) and [RGPE](https://ml.informatik.uni-freiburg.de/wp-content/uploads/papers/18-AUTOML-RGPE.pdf) are materially different from signed pooling. Restore [fixed-budget CVaR identification](https://www.mdpi.com/1911-8074/15/4/172), [optimal-design linear identification](https://arxiv.org/abs/2105.13017) and [ES regression](https://academic.oup.com/jrsssb/article/85/4/1223/7198207) as near neighbors. Differentiate [offline fixed-confidence identification](https://proceedings.mlr.press/v286/yang25b.html) by observation model, objective and resource contract. Remove predictions of failure and generic state-of-the-art claims. A modified implementation should be named as an adaptation.

## 6. Phase-0 contract to sign before development

### 6.1 Static method and exact calls

**Primary portfolio.** Use $K=2{,}048$, $M=24$, $B_s=256$, $A=6{,}144$ for each track, $r_s\in\{2,4,8,16,32\}$, primary $r_s=8$ (32 sites). Budget per static offer is fixed. Separate control archives are research expenditure. Selecting the best depth after buying all five costs all five if required for deployment. At $B_s=256$ the exact weak-signal invariant coefficient on this grid peaks at 16. The fixed-signal $b=.4$ v1 upper bound is best at 8 for the checked case. Eight is a prespecified compromise, never an assumed operational optimum.

**What the archive is allowed to transfer.** Freeze a selection rule and feature map, then release only the support and common feature definitions. Evaluate the support against a cold method allowed to use all features with shrinkage. Larger market volatility or a larger arrival rate does not imply a common multiplicative variance scale. Correlation reversals between industries need not reverse the coefficients of policy-loss variance. Estimate per-source log-variance contrasts on replicated common reference policies. Use independent splits to check whether between-source sign changes exceed within-source sign uncertainty. The raw number of mixed signs is weak evidence. With 12 independent fair noise signs its null probability is $1-2^{-11}$. Do not assert the proposed 2–4 or 3–6 scale ranges without data.

**Source decoder.** Use a frozen source reference for units, parent residualization, scaling and feature identities. Evaluate the same physical functions in later menus. Do not rotate a new basis independently per task. Drop constants and exact identities by deterministic order, reject residual norm below $10^{-6}$ of original norm and condition numbers above $10^6$ before inversion. Avoid inverse amplification of near-null components. A dense extension uses more than $O(k_S)$ storage. Charge its real size and runtime. Orthogonal features under one reference need not be orthogonal under a new menu.

Here is a concrete multi-feature extension to lock in place of an unspecified “likelihood / energy” choice. Draw independent uniform source sites with replacement, with independent replications across sites. Split sites into two iid halves of equal size. Center each feature on its own full menu, keep the common orientation and normalize its RMS when positive. If a column is locally constant give it zero score. For each task $s$, half $a$ and coordinate $j$ compute

$$
Z_{saj}=\frac{\sum_{i\in a}\phi_{sij} S^2_{si}}{\sum_{i\in a} S^2_{si}},\qquad
Q_j=M^{-1}\sum_s Z_{s1j}Z_{s2j}.
$$

Record a zero denominator, use zero for that half and report the incidence. Rank descending $Q_j$ with a fixed feature-ID tie rule. The paired product removes the positive noise floor of a squared single fit. Conditional on fixed inputs its expectation within task equals $(E Z_{s1j})^2$ by independence, and task scale cancels exactly. This is an unsigned projection criterion. The expectation of a ratio need not equal a ratio of expectations. The product can still reflect tail shape, correlated columns or aliasing. A sign change in a nonlinear response need not simply negate $E Z$. Compare to the full-data normalized likelihood or quasi-likelihood and centered log-variance methods. A claim about the **specific** v1 likelihood requires implementing it on its valid submodel and benchmarking an explicit operational extension.

An optional finite operational bound uses the population top $k$ of $E Q_j$ as the target of **source** selection. For true top $j$ and outside $l$, let $\mu_{jl}=E(Q_j-Q_l)>0$ and $s^2_{jl}=\operatorname{Var}(Q_j-Q_l)$. Cantelli bounds their reversal by $s^2_{jl}/(s^2_{jl}+\mu_{jl}^2)$, with variance obtained from independent source simulation streams conditional on input histories. If the scientific event requires $d$ or more omitted coordinates, at least $d^2$ cross-boundary inversions occur. Apply the rank-count argument with threshold $d^2$. Even perfect population source selection still requires separate target compatibility. Use two independent half-archive fits, source sign replication beyond a permutation null, and an equal-capacity graph shuffle as diagnostics.

| $B_t$ | Status | $\alpha_1$ | $n_1\times r_1$ | Max $k_S$ | $m$ incl. protected | $m_{\rm safe}$ | Challenger round | Fresh duel | Total |
|---:|---|---:|---:|---:|---:|---:|---|---|---:|
| 64 | Boundary | .25 | 4 × 4 | 1 | 2 | 1 | None | 2 × 24 | 64 |
| 128 | Required small budget | .25 | 8 × 4 | 2 | 2 | 1 | None | 2 × 48 | 128 |
| 256 | Main | .25 | 16 × 4 | 4 | 3 | 1 | 2 × 32 → 1 | 2 × 64 | 256 |

The 128 procedure is a screened duel. An adaptive two-round claim applies only at 256. For scalar paths the tail masses are 1.6 and 3.2 observations for the two 256 rounds, still noisy. Test a single 96-row duel after 64 fitting calls as a serious rival and ablation. Keep 64 descriptive. A 16-way two-round race with even five nominal tail observations per policy in each round needs $16(100)+4(100)=2{,}000$ race calls alone.

**Calibration implementation.** Start with the best legal proxy action. Use the same reference for the zero-call policy and the protected slot. Greedily add sites by regularized log-determinant on the union of intercept, proxy and selected features. Use information matrix $10^{-3}I+\sum_i \phi_i\phi_i^\top$ for the greedy criterion, without replacement. Fix row and column order. Select the proxy incumbent before any path calls. Fit an intercept and standardized proxy plus up to two fixed mean effects (largest deficit and second coverage for EMS, expected turnover and market beta for hedging) and an intercept plus the active features for variance, dropping trailing slopes to keep no more than half as many columns as sites (rounded up). Use average squared loss and ridge .1 on standardized slopes, no intercept penalty. Raw variance may be negative after regression. Clamp to zero before taking the square root. Use $q=2$ as a fixed score weight, a declared heuristic, and keep $q=0$ and an archive-free tail regression as controls. Fit no new 95% multiplier from four shocks. Use CRN across sites with four independent rows. Select distinct challengers by score, incumbent held outside the pool. Return the empirical RU winner of the final fresh comparison, ties to incumbent. Invalid design, timeout or failed fit returns incumbent and stays in all denominators. Log every such event.

The above rule needs $O(Kk_S)$ to score after the fit, with additional work for design, feature construction and selection. A basic greedy rank-one implementation can use $O(n_1 K k^2)$ work for $k$ design columns. Measure this rather than assuming 20 ms. A reserved slot protects eligibility only. A distribution-free guarantee of never choosing a worse action would require a valid one-sided decision certificate or abstaining whenever it fails. G3 below is a finite test of harm.

### 6.2 Costing and contracts

Use $H\in\{1,4,16,64,256,\infty\}$. For direct methods make the following maximum numbers of policy paths available. Allow stopping, including ignoring unhelpful extra calls.

| $H$ | 1 | 4 | 16 | 64 | 256 | $\infty$ |
|---|---:|---:|---:|---:|---:|---:|
| $B_t=128$ | 6,272 | 1,664 | 512 | 224 | 152 | 128 |
| $B_t=256$ | 6,400 | 1,792 | 640 | 352 | 280 | 256 |

The delayed experiment locks arrival of the task-specific state, feasible menu and simulator access. Both sides have $B_t$ calls. Earlier access to raw public history is symmetrical. In advance, give direct methods $B_t+\lfloor A/H\rfloor$ calls, plus any preassigned remainder. Reprice unequal source and target runtimes in CPU-seconds as a sensitivity. In a genuinely public, vectorizable setting give buyers the same sandbox for caching and preparation and compare persistent direct learning as well. A black-box tariff alone cannot justify operational value if exact replay is cheap.

Use two clock comparisons. First set an equal online cap from a frozen source-only canary, defined as the 95th percentile time for a compiled, batched direct $B_t$-call kernel including common setup, over 200 timed trials after 20 warm-ups. Second allow the same total amortized computing resources in advance, adding actual archive CPU time divided by $H$ to the direct allowance. Use the same pinned CPU core class, threads, compiler settings, warm/cold state, memory and parallelism. Block-randomize method order by node. Charge feature generation, data movement, fitting and all fallbacks. Do not cap a fast competitor's calls in the clock experiment. A winning time-matched method may simulate far more paths. Use the 50 ms goal only as a reported overhead target.

Let $G_d$ be decision gain against **named** direct method $d$. If fixed acquisition cost is $F$ in the same units, delayed strict payback for a constant positive gain is $1+\lfloor F/G_d\rfloor$. Ceiling gives weak payback and fails at exact multiples for strict preference. For $G_d\le0$ no strict payback occurs with nonnegative cost. Report price ceiling per call $p^*(H)=H\min_d G_d/A$ and its lower confidence bound, deducting fixed non-call costs before dividing. For drift, discounting or refresh, use the actual cumulative sum of gains minus dated costs instead. Each forecast refresh that requires paid simulations belongs in the ledger.

For Phase-0 set the reference life $H_0=64$ for EMS and 4 for finance. The material margin $\delta$ is **15 seconds** for EMS and **5 bp** for the 60-day hedging risk. My explicit benchmark price is $F_0=H_0\delta/4$ for the full purchase, or 240 seconds and 5 bp respectively, aggregated across deployments. This is a stress price and a transparent decision convention. Use measured charge or a documented buyer value when available, with a sensitivity from zero to the break-even price. The tests support a conditional willingness-to-pay claim. Without a credible conversion from seconds of tail response to cost, avoid dollar savings, social benefit and procurement claims.

### 6.3 Inference and feasibility

1. **Lock the estimand.** For the finite listed origins, average risk equally across origins, conditional on the documented input history and frozen generators, and average over archive simulation, online randomization and test paths. Rebuild the archive once in each independent full replay and share it over that replay's origins. This estimates performance of the acquisition procedure. Report variation conditional on individual archive draws. A single bought archive is a separate conditional estimand.
2. **Use 80 independent full replays per development or confirmation track.** Pair inputs, calibration opportunities and evaluation paths across methods within a replay. Give each replay independent archive, online and evaluation streams. Average over origins first. Use the 80 paired portfolio means as the simulation units. This supports simulation inference at the fixed origins. It does not give 80 independent financial histories. Report calendar-month blocks for EMS, whole-year blocks for finance, temporal leave-one-block-out results and adjacent-block sensitivity. Rolling windows overlap. Avoid population-of-future-years claims on seven or eight annual blocks.
3. **Truth scoring.** For each distinct returned policy use two independent shared truth panels A and B, 4,096 paths each, excluded from selection. Cache identical policy outcomes within an origin/replay. Do not share scored outputs across independent replays. Write $\ell_D(i,z)$ for the RU objective on panel $D$, $z_D^i$ its lower minimizer, $\bar c_i$ the average of within-panel minima. For primary $P$ and comparator $d$ define gain

$$
g^-_d=\bar c_d-\tfrac12[\ell_B(P,z_A^P)+\ell_A(P,z_B^P)],\qquad
g^{ord}_d=\bar c_d-\bar c_P.
$$

Set both to zero for identical decisions. This is minus the pinned $\delta_{\rm cons}$ and $\delta_{\rm ord}$, respectively. $g^-\le g^{ord}$ pathwise. Independence implies $E g^-\le R_d-R_P$ because minimization depresses the comparator and evaluating the primary at an independent threshold inflates its expectation. Neither difference is generally unbiased. For EMS use the fixed-denominator size-biased trace scheme, also for evaluation. Report both and between-panel disagreement.

4. **Power and cost before promotion.** A single unique decision per origin on the 96-origin EMS confirmation already requires 62,914,560 truth paths at this replication count. Twenty distinct outputs multiply that by twenty. Do a source-only throughput and storage audit including truth panels and a minimum detectable gain calculation before cluster launch. At the one planned futility look after 16 full development replays, stop a track if its best plausible gain is below the margin (one-sided 99% Student upper bound on any required G1 contrast below its margin). No early success. No sequential confirmation looks. If infeasible, amend before any target runs or leave the track closed.
5. **Decision rule.** Compute a one-sided 97.5% Student lower limit $L=\bar g-t_{.975,79}s/\sqrt{80}$ for each required gain, and the symmetric upper limit for harm or cost. Equality fails. Zero spread is unresolved unless the contrast is analytically deterministic, in which case compare its fixed value with the margin. Student calibration here is a Monte Carlo approximation under independent whole replays and finite variance. It offers no distribution-free finite-sample guarantee. Use the same paired resampling indices across all contrasts in 10,000 whole-replay bootstrap replicates as a prespecified sensitivity. Check calendar deletion and severe skew. If the primary conclusion flips under the corresponding percentile lower limits, hold for insufficient precision. Never count policies, shifts within a trace, scenarios or overlapping years as independent market samples.
6. **Multiplicity.** The track claim is a conjunction. Test every constituent at one-sided .025 and require **all** to clear their own margins, equivalently take the largest component p-value for an intersection–union test. Allocate .025 to each of two tracks even if only one advances. This gives a familywise .05 rule to the extent the component tests are calibrated. Individual superiority labels beyond the conjunction require Holm adjustment within the prespecified secondary family at .025 per track. Do not pick favorable budgets, depth, simulator law or stress subsets. Development is for a frozen decision to advance. Only untouched confirmation establishes a positive result.
7. **Joint power.** Before release, resample complete centered development contrast vectors 10,000 times with 80 draws each. For lower-bound tests add the required margin plus half the observed positive margin excess to each centered vector. Reverse signs first for upper-bound tests. Recompute the joint Student decisions and require at least 80% projected joint success for the required continuous contrasts as a design screen. This planning scenario conditions on stable variance. Separately report the probability of the zero-event rule below over a grid of rare-event rates. For example, an independent 1% per-replay event probability gives only $.99^{80}=.448$ probability of clearing the zero-event rule. The continuous-contrast projection alone is insufficient for a claim of 80% joint power for every veto. A zero observed count does not estimate power. Do not infer the lack of a real effect from a failed power check.

### 6.4 Gates and disposition

**G0 — validity screen before costly comparisons.** Freeze and hash the simulator, costs, feature dictionary, time budget, control roster, deployment/research ledgers, data-vintage and column manifest, validation dates, seeds, splits, action generators, tie handling and analysis rule. Unit-test call conservation, forecast prefix invariance, origin-time state and counterfactual coupling. Verify source-only simulator calibration, nontrivial trigger use and distinct candidate behavior. For financial inputs check the held-forward 1998 panel against past-only block forecasts. Require realized annualized volatility of the common long book and mean absolute daily return within 25% of simulated counterparts, report tail discrepancies, and verify book/cash conservation to numerical tolerance on deterministic ledgers. These are minimum plausibility screens. No claims of accurate rare-crisis frequencies follow.

Before spending on the full matrix, test whether even a strong favorable reference can beat the best proxy materially on a small prespecified source-only case set. Use independent selection and scoring paths. If a diagnostic subset yields no headroom, record a futility recommendation. To establish a hard stop from nominal headroom would require a valid upper bound on $R_{nom}-\min_i R_i$ below the material margin. The best of a partial search gives a lower bound on that headroom and cannot establish impossibility. Report rank spectra and distinct trade or dispatch fingerprints. In a redundant menu, describe a large menu of low-dimensional strategies honestly. Neither feature expansion nor $K$ certifies high dimension.

**G1 — economically material dominance over named direct methods.**

* At **both 128 and 256**, require $L(g^-_d)>\delta+F_0/H_0$ at delayed access for every prespecified legal direct method, including nominal. This is 18.75 seconds or 6.25 bp. For advance at $H=64$ require $L(g^-_d)>\delta$ for every such rival. Require the same at $H=4$ for finance. No double charging the archive in advance. Require the corresponding timed comparisons to pass with the same respective margins, including white-box direct computation. In deployments with sequential history sharing, include the persistent direct policy at the reference horizon.
* Keep one full archive for the static price comparison. At each reference horizon, reset the persistent direct method at the start of each successive block of $H_0$ origins and allow it to retain all prior online information within that block. Use a shorter final block when necessary and charge its actual use count in a cumulative cost sensitivity. The reference price must be disclosed. For an actual purchase recommendation require the same inequalities at documented cost. Failing advance while passing delayed permits a descriptive delayed-only result under this contract. It fails the proposed flagship gate.

**G2 — the archive must earn the credit.** At 256 delayed, require $L(g^-_d)>\delta/4$ against (i) the otherwise identical full-feature cold fit, (ii) mean-only archive support, (iii) a size-matched random support drawn before simulation and (iv) cost-matched signed pooling. Also require $L(g^-_d)>0$ against a capable standardized, recalibrated archive competitor and against spending the full 256 calls on the same single-stage screening family (16 sites by 16 rows, pick the best fitted action). For a stronger test of whether the extra challenger round earns its cost, require $L(g^-_d)>0$ against the identical archive screen followed by the 96-row single duel at 256. If the duel wins, the evidence supports screening rather than adaptive elimination. Record this as a failure for the proposed race headline.

To separate screening from luck in the final comparison, log admission of high-quality challengers and pre-duel quality. Independently score the actual nominated challenger and corresponding matched ablation challenger, ignoring their subsequent duel result. Require $L(g^-)>0$ for the nominated challenger versus the random-support version. Evaluate the sign and variance support diagnostics on independent source draws with the same semantic columns. A high frequency of mixed fitted signs is unsurprising even for pure noise.

Preserve unit-scale, common-scale estimated globally, centered log variance, fitted per-task scale, frozen sign, no protection and $r_s=2,4,16,32$ as a secondary family. Separate a genuinely different selector from a relabeling. With the split projection score, changing the same global scalar denominator for every task leaves the ranking identical. Use unnormalized task projections as the control for the effect of unequal task weights. Reserve the unit-scale likelihood contrast for an actual likelihood implementation. Train the unit-scale model in common predeclared units, so changing seconds to minutes cannot manufacture superiority. Use Holm for named claims of mechanism necessity. To claim both depth extremes lose, require both adjusted contrasts positive. To claim scale invariance or the particular likelihood is necessary, beat the corresponding strong normalized alternatives too. Do not require universal depth separation for the method headline. In the pinned v1 example even changing 4, 8 and 16 can change the fixed-policy risk by less than $3.14\times10^{-12}$. A scientifically honest null depth contrast is possible.

**G3 — adverse shifts, reliability and the purchase boundary.**

* At 128 and 256 define EMS stresses as the source-threshold high-load stratum, 10% fewer vehicles, and a 40-minute offload mean. For hedging use the top quartile of trailing 60-day book volatility using a threshold frozen from the 24 source origins, double costs, and a .25 maintenance fraction. Apply one at a time. Include a fixed seeded permutation of transferred support on both tracks. This intervention on supplied information does not identify a real $\rho=0$ market. If a required stratum has no origins, mark it unresolved. For each stress require an upper limit on mean primary-minus-nominal CVaR harm below 30 seconds or 10 bp, computed by reversing the sign of the conservative gain. Require ordinary-priority mean delay harm below 30 seconds in EMS and mean net return deterioration below 10 bp in finance, using corresponding paired upper bounds.
* Define a separate observable catastrophic event as a conservative truth-panel harm above 120 seconds or 50 bp. Within each replay use a single uniformly pre-drawn origin per nonempty stress and budget, with the event equal to any exceedance across that fixed battery. Require zero of 80 independently generated replay events. The one-sided .025 exact binomial upper limit is $1-.025^{1/80}=.045064$. This bounds the probability of this observable battery under the fixed replay design. It covers neither all possible shifts nor the latent true-risk exceedance probability. Publish worst observed outcomes over **all** origins and veto promotion if any ordinary panel contrast breaches the catastrophic threshold. Count timeouts as actual incumbent choices. Require at most 1% timeouts on each primary timed method cell. A degenerate zero observed contrast from identical incumbent choices may be used as a zero harm only when the action identity is structural. Otherwise report a bound on the nonzero event rate or leave the stress test unresolved.
* Record direct and archive risk at every $H$, especially $H=1$. Report the earliest tested horizon after which all tested larger horizons clear the margin, together with the last observed loss and any recrossings. No interpolation to an exact crossover. Do not require a loss at one use or empirical monotonicity. The theoretical monotonicity is for an optimum over nested direct classes. A fixed buyer's risk against nominal is horizon-invariant when its online procedure is unchanged. Only the direct opportunity cost moves.

**Disposition.** A failed G0 blocks that benchmark. Failure of **any** of G1–G3, insufficient power or an unresolved timing comparison blocks that track's confirmation. A pass authorizes a single sealed run under unchanged code, never automatic publication. One pass advances one track. Two passes advance both. If neither passes, close this upgrade and retain v1. If a confirmed result fails, disclose it and retire that positive claim. Do not treat an unsuccessful confirmation as development. No outcome under this contract can release MMLIB100.

## 7. Recursive synthesis

**Decision.** Static first. Permit R1 as a separately priced secondary study only after the static G1–G3 decision and before any confirmation exposure if its own protocol has been signed. If the same historical tasks have informed the static study, the R1 experiment must be precommitted before that exposure and run with distinct sealed simulation streams. Otherwise use a new disjoint source gate or defer the experiment. No R1 rescue of a failed static arm. R2 belongs in a separate research project. Open-ended proposal search requires a frozen model, prompts, cost and provenance study and its own novelty case.

The plan's most important selective-inference flaw is that the worst Gate residuals determine the next operator. Even a deterministic program learns from those results. A three-look alpha budget cannot turn tests of hypotheses fitted to the same holdout into valid p-values. See [Dwork et al. on adaptive holdout reuse](https://doi.org/10.1126/science.aaa9375).

1. **Build.** Order the 24 archive contexts chronologically. Give the first 16 to Build, the last 8 to Gate. Inside Build only, use expanding folds of 8→4 and 12→4 for residual attribution. Freeze initial dictionary, four operator types, source quartile hinge knots, canonical expressions, deterministic tie order, a maximum of 12 additions per round, at most 120 total columns, at most four active terms at the main budget and three rounds. Prune dependent or unsupported terms. A signed split alongside its parent is linearly dependent. Residualize and retain one new direction. Keep rare threshold activation visible. All proposals, counterexamples, tuning and stopping use Build alone.
2. **Seal.** Use inner-fold paired economic performance to choose exactly one recursive candidate, including its code and coefficients. Freeze a strong static 16-task counterpart, one-shot grammar-union selector, matched random expansion and no-pruning variant. No Gate information, normalization, signs, early returns or task-specific residuals may enter this choice.
3. **One Gate decision.** Run the frozen candidates once on the 8 Gate contexts as pseudo-targets, with fresh paid online and truth draws. On 80 independent paired simulation replays of those fixed contexts require the .025 one-sided lower gains against static and the strongest direct rule to exceed incremental costs per deployment plus $\delta/4$ and $\delta$, respectively. Use an intersection–union rule. If this is framed as inference over new historical tasks, eight fixed contexts are inadequate. Treat it as an economic selection filter and rely on later disjoint target evidence. If retaining multiple precomputed candidates instead, adjust across all of them before selecting, or use disjoint fresh gates for adaptively proposed candidates. No Gate feedback into synthesis or refit on Gate. Each replay repeats the same frozen selection procedure with independent streams. One aggregate result is released after all replays.
4. **Abstain and account.** A failed recursive offer routes to direct in the R1 policy. Charge all screening and gate costs even on abstention. To fall back to static instead, specify and price that different composite policy in advance. An unsupported claim of free economic abstention would be fatal. A Gate based on eight contexts, two 4,096-path panels and one unique policy per context already needs 65,536 evaluation paths in one pass. Just one eight-context, 256-call Gate run for three methods requires another 6,144 calls before evaluation. Repeated verification required by the buyer is part of the purchase price. If only research uses the gate, identify the deployed artifact and its actual acquisition contract.
5. **Ablate on independent targets.** Pair R1 with the Build-matched static method to estimate synthesis, with the one-shot union at equal search cost to estimate recursion itself, and with the full 24-task static offer and the cost-equivalent direct solution to estimate purchase value. Give the same menus, feature inputs, calls, sign calibration, challenger slots, CRN schedules and time. Report all abstentions and incremental cost, never condition on acceptance. Require positive net lower limits exceeding $\delta/4$ versus both static variants and the union, plus G3. Adjust separate secondary claims for multiplicity. Without separate untouched confirmation this is exploratory only.

**Bottom line.** A successful v2 would show that an affordable variance archive identifies a better challenger under specific deployment constraints. It should quantify when a direct buyer can recover the advantage. The sharpest reason to test the method is the matched-CRN separation in §2.5. The sharpest reason to stop is a direct method that matches its shortlists or beats it on time. Neither the number of derived features nor the recursive proposal mechanism can settle that comparison.

