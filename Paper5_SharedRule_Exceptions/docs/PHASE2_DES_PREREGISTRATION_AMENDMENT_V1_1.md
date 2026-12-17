# Paper 5 · Study 2 · Proposed preregistration amendment v1.1

**Decision status**  |  Development specification for review. Confirmation remains on hold. All choices below are proposals.

**Parent draft**  |  [7a8e4fd7, Phase 2 DES](https://github.com/erzhu419/KG_op/blob/7a8e4fd7011b58c5a8ab577f25e823e315ac5407/Paper5_SharedRule_Exceptions/docs/PHASE2_DES_PREREGISTRATION_DRAFT.md). Retain its law, intervention definitions, three streams, two nested libraries, control arms and logging requirements unless superseded below.

## 1. What this study will estimate

The target portfolio is the fixed set of 32 confirmation networks. The aim is to value paying for a shared rule and inspecting it for material local departures. Each action is a binary operational change to the incumbent. Treat safety buffer (B), disruption expediting (E) and priority allocation (P) as three separate portfolios over overlapping networks. Do not add the intervention savings. Statements about new populations require replication on newly sampled catalogs.

Use B as primary. P tests transfer in the asymmetric subset. Keep its 16 structural ties in all 32-network economic totals, assign incumbent without paid inspection, and omit those ties from the eligible patch family. E is a predicted low-headroom case. A genuine exception is possible. Report E spending and departures regardless of outcome. Use the one-store fast control for B timing and separate price sensitivity only.

Lock the public projections, eligibility, equivalence classes, distances and deterministic ties before outcome access. Retain all original identifiers. Use the lowest original rule index for a score tie. Give equivalent projections one vote per distinct vector when scoring a probability mixture, splitting that mass across aliases. Publish results for both libraries. Do not infer actual sparsity, a protected radius, unique thresholds, a group signal or a joint observation channel from these projections.

## 2. Simulator release gate before development calibration

Use the frozen lost-sales law with zero terminal credit. Poisson shocks have unbounded support and light tails. The centered contrasts are bounded. The measurement window has $h=56$ periods, or 8 for the short control. Each paid block is a complete CRN pair with frozen actions. Use positive $D$ to favor change.

$$
B_0(\omega)=\sum_{t,i}p_i d_{it},\quad
b_0=h\sum_i p_i\lambda_i,\quad
C'_a=K_a-\sum_{t,i}p_iF^a_{it},\qquad D=C'_k-C'_c .
$$

Here $k,c$ denote keep and change. $K_a$ includes all measured nonshortage charges. Set $s=+1$ when the fitted rule recommends change and $s=-1$ otherwise. A material departure has positive mean for

$$
Z_s=(-s-0.01)C'_k+s C'_c-0.01b_0 .
$$

Accumulate $C'_a$ directly from unit counts and sales every measured period. The raw operating cost can be logged separately. Never recover $C'_a$ from a subtraction of large floating totals. Retain the exact ledger of units by cost category and store. Declare the financial decimal convention and the demand-law mean used. Compare the production arithmetic to a rational or outward-rounded reference including $b_0$, endpoints and threshold crossings. If rounding changes the law or costs, version it. Near a boundary certify only a provable crossing. Fail closed on nonfinite values.

Before calibration, pass conservation and initial-stock checks, common path and unequal-demand negative fixtures, the extreme-demand cancellation fixture, warm-up exclusion, expiry in transit, final-close costs, symmetric P identities, both signs of $Z_s$, near-zero materiality, all-zero paired observations, batch overrun, resume equivalence, and disjoint seed tests. Check that the optimizer and evaluator both consume centered output. Keep $C'_a+b_0$ available as an unbiased cost estimate. Use $D$ directly for contrasts.

## 3. Proved support and a development power audit

Retain the original Lemma 3 interval as a reference. The following outer bound is proposed for the 56-period networks with 14 warm-up periods, $L\le12$, no backlog and regular retail leads of at least one **full intervening period**. Use the original conservative bound on the short control.

In each arm let $T_i$ be the retail target, $\theta_i$ the emergency threshold, and $e_i=\min(\theta_i,\text{emergency capacity})$. Set both emergency quantities to zero when the arm has no emergency option. Write $E=\sum_i e_i$, $m=\max(c_{\rm normal},c_{\rm disrupted}+E)$ using the exact floored disrupted capacity, and $A=(L+h-1)m$. With outbound DC limit $c_D$, set

$$
U=0.35hLm+2.65A+0.25h c_D+7hE,\quad
R=\min\left\{p_{\max}A,\frac h2\sum_i p_i(T_i+\theta_i+e_i)\right\}.
$$

Then $-R\le C'_a\le U$. At most $m$ external units enter per close because rush is possible only under disruption. All initial units have aged out by the first measurement. Opening stock and pipeline contain at most $Lm$ units because aging includes transit. Only $h-1$ further closing inflows can be sold or expire. Final-close transfers and rush still cost money. Regular orders cannot raise the regular pipeline above $T_i$. Without a rush the post-order position cannot exceed the larger of the old position and $T_i$. With a rush, on-hand rises at most to $\theta_i$, so opening position never exceeds $T_i+\theta_i$. Initial positions satisfy this inequality. In a pair of consecutive days, the only additional supply available for sale after the first opening is first-close rush of at most $e_i$. Partition the even horizon into disjoint pairs. These facts bound sales credit and charges separately. No claim of sharpness is required.

Use $D\in[-R_k-U_c,U_k+R_c]$. For each sign compute $[\ell_s,u_s]$ by signed interval arithmetic on $Z_s$ including the offset. Intersect all independently proved intervals. Report $\max(|D_{\min}|,|D_{\max}|)/\widehat{\sigma}_D$ and both one-sided $Z$ scales. Flag zero variance separately. A violation of support stops the affected study pending a documented investigation. Never widen the bound after inspecting confirmation results and silently continue.

An optional stronger calculation truncates each common demand to $\max_a(T_{ai}+\theta_{ai})$ **only for computing centered extrema**. Excess demand is lost and invisible to future decisions. Preserve the exact untruncated $b_0$. Optimize both copies on the same paths with common disruption and lead variables. Use only proved outer bounds via enumeration, a verified relaxation or certified solver bounds. Test on exhaustive small instances. A feasible maximizer gives the wrong direction of guarantee for an upper endpoint.

For a single site with lower support $-B<0$, local level $\alpha$ and post-fit mean $g>0$, any test valid for every i.i.d. distribution on this interval with mean at most zero obeys

$$
P_g(\tau\le n)\le\min\{1,\alpha(1+g/B)^n\}.
$$

Indeed $Q=(BP+g\,\delta_{-B})/(B+g)$ is a mean-zero null, and its first $n$ observations come entirely from $P$ with probability $(1+g/B)^{-n}$. Apply this argument conditionally to the fresh local tape. It need not apply to tests exploiting a smaller proved model or extra informative observations. Plot this ceiling at planning signals and paid caps. No inference about the unknown confirmation gap follows.

## 4. Paid evidence and candidate methods

Condition on a locked fit and the full history of completed blocks. Use a separate fresh inspection tape by network and root. For a proposed patch, test $H_{j,s}:E[Z_{j,s}]\le0$. Each certified deployment allocates $\alpha_j=0.05/m_e$ over its $m_e$ eligible networks, including those never queried. No restarts or refunds. Distinguish per-deployment control from a joint claim across interventions, methods and price scenarios. If deploying multiple portfolios jointly, split 0.05 across them in advance. A fit error, retention, sign mistake and false material patch are different events.

**Certified.** A reference construction uses $X_t=Z_t/B$ with $B=-\ell_s$ and a nonnegative mixture of products $\prod_{i\le t}(1+\lambda_i X_i)$. Use equal starting weights on constant fractions $0.1,0.5,0.9,0.99$ and one decreasing fraction $1/\sqrt{i+1}$. Every fraction is predictable and below one. For a nonpositive conditional mean each product is a nonnegative supermartingale. Patch only at wealth at least $1/\alpha_j$. For $u_s\le0$ skip. For $\ell_s>0$ log deterministic certification. For $\ell_s=0<u_s$ test by the first strictly positive observation, since the null implies a zero observation almost surely. Use verified log-domain arithmetic. Pair original and tightened bounds in the B reference cell as an engineering sensitivity.

**EB-CS.** If claiming empirical-Bernstein validity, rescale by the proved endpoints and use a published time-uniform construction, for example [Waudby-Smith and Ramdas, Theorem 2](https://arxiv.org/abs/2010.09686). Use its two-sided predictable plug-in sequence at $\alpha_j$ with equation (15), cap $1/2$ and patch only if the lower endpoint in original units is positive. Freeze the exact recursion and first-step convention. This secondary comparison retains support dependence.

**VA.** This practical economic policy may use a regularized studentized mean of $Z$ at declared batch looks. It has no finite-sample anytime or FWER label. For a reproducible reference, let $v_0$ be the median positive development variance of $Z_s$ in the same intervention and size, with a pooled fallback and finally one squared cost unit. Use $\widetilde v_n=[4v_0+(n-1)\widehat v_n]/(4+n-1)$ with zero residual term at the first visit. Start looks at the first batch end with $n\ge8$. Patch if $\sqrt n\,\bar Z_n/\sqrt{\widetilde v_n}\ge t$, retain early if the statistic is at most $-t$, otherwise continue to the paid cap and retain if unresolved. Tune $t$ in $\{2,3,4\}$ on development only. Do not transfer the certified guarantee to VA.

For all methods schedule complete batches of $b\in\{1,4,16\}$ at a single network. No information from within an unfinished batch affects dispatch. At its end process outcomes in a prespecified order and record the first eligible crossing, charging the entire dispatched batch. VA uses batch-end checks only. Record unspent allowance, paid overshoot, stopping reason, fallback action and the timing of every decision. Distinguish formal noncrossing from a claim of no exceptions.

## 5. Economic scale, stopping and matched controls

Set $F=H_{\rm deploy}/h$ with $H_{\rm deploy}\in\{365,3650,36500\}$. This is exposure to repeated versions of the same measured window after warm-up. It does not estimate a continuous 100-year trajectory or steady state. For a method with paid paired counts $N_j$ and change indicators $a_j$, estimate

$$
L=\sum_j c_jN_j+F\sum_j(\bar C'_{k,j}+b_{0j}-a_j\bar D_j).
$$

Record all fit and inspection blocks, including discarded work. Use two physical trajectories per paid pair. Algorithmic overhead, archive costs, development and independent scoring are separate ledgers. Report an all-in computing sensitivity by including algorithm CPU in the same units. Charge identical information and price schedules to all methods, including cached prefixes. Never promote evaluation labels, simulator timings or random states into free side observations.

**Proposed reference price.** Unless an external, defensible exchange rate is frozen before development, identify this as a normalized scenario. Use the archived B pilot median incumbent window cost $K_*=9625.215625$ and mean ordinary block CPU time $\tau_*=6.3409725$ ms (rounded). Set

$$
c_*=(3650/56)\,0.01K_*/1024=6.12654\ldots,\qquad c_j=c_*\,\tau_{\rm size}/\tau_* .
$$

This assumption buys 1,024 reference blocks for a 1% gain at medium exposure. The pilot size times in ms are 4.919165 for six stores, 7.762780 for twelve, and 0.330760 for the control. Use ratios as frozen inputs and publish actual measured times separately. Multiplying all prices by ten at a fixed horizon changes the decision problem exactly as dividing that horizon by ten when the policy depends only on $c_j/F$. Deduplicate identical scenarios. For a fixed policy pair publish the deployment exposure at which additional simulation charges break even, or state that no positive crossover exists. Recompute adaptive policies when the price ratio changes. Vary price on identical ordinary networks to isolate cost. Never require that a cheaper physical simulation induce abstention.

**Budgets.** These proposed defaults permit a bounded, reproducible dry run. Use a common per-network maximum of 2,080 paid pairs, including fitting, for any sampling method. Fit the shared rule with a common balanced sample of $f\in\{4,16,32\}$ per eligible site rounded up to the next complete batch, counting all observations. Choose the rule maximizing $\sum_j a_j\bar D_j$ and let FitOnly return it. Tune one $f$ per intervention, library and batch on dev, held common across fitted inspectors. On a zero-fit transfer baseline use the rule maximizing the same sum over development, frozen before optimization. Charge zero confirmation blocks for transfer.

For a concrete economic spending limit on inspection use $K_{\rm size}=7377.09375$ for six stores and $11755.0015625$ for twelve, the archived B pilot medians. For the fast control fix a separate positive incumbent scale in development. Let

$$
n^{\rm cap}_j=b\left\lfloor\frac{\min\{2048,\ F\,0.01K_{\rm size}/c_j\}}{b}\right\rfloor .
$$

This is a spending convention. Actual possible benefits can be larger. If the cap is below a method's first look, decline that inspection and retain the rule. For the certified and EB-CS implementations add a prespecified feasibility screen. Skip an uncertain site with lower support $-B<0$ if

$$
\alpha_j(1+g_*/B)^{n^{\rm cap}_j}<0.5,\qquad g_*=0.01K_{\rm size}.
$$

Here $g_*$ is **excess** above materiality. Report separately when the planning signal exceeds the upper support. The screen asks whether 50% power is possible at a reference signal. It supplies no optimality guarantee. If $u_s>0$ and smaller than $g_*$, substitute $u_s$ as the screen signal. Record the reason and also run a paired ungated, capped diagnostic on the B reference cell to separate screening from inability to cross. Report how often a certified policy reduces identically to FitOnly. Do not count that equality as evidence that inspection works. Never silently truncate an advertised unbounded policy.

**Known feasibility warning.** Under the proposed constants and the Section 3 tightened boxes, a metadata-only calculation on the archived development design passes zero sites in B, E and P for either sign at 365 and 3,650. At 36,500 the numbers passing for change/keep are 4/5 in B, 4/3 in E and 4/4 in P. These are consequences of a conservative policy design. They describe feasibility under the stated defaults only. Include both the screened and unscreened capped reference results even if every screening decision is to decline.

**Comparator matrix**

| Arm | Question isolated |
|---|---|
| Incumbent, AlwaysChange, BestDevRule for both sets, each public singleton rule at zero price | Is any paid method worth deploying? |
| FitOnly with the exact same fit prefix, tune and tie rule | What is the incremental net value of inspection? |
| BestDevRule plus the identical inspector, no fit, same inspection tape and cap | What is the incremental net value of fitting on the new portfolio? |
| DirectLocal betting and practical local racing with the common total cap | Does access to a shared rule help beyond local screening? |
| SharedRule-Inspect-Certified, VA, and secondary EB-CS | What does finite-sample protection cost? |
| PooledPlusLocalOverride-DES reusing paid fit observations, plus contextual R&S | Does the procedure improve on competent reuse or probabilistic pooling? |

Give the direct local policies the incumbent fallback and report a matched dev-rule fallback as the no-fit comparison. Allow direct local controls to spend any unused fit allowance under the common total cap. Include at least one asymmetric low-retain/high-switch threshold in the pooled grid, together with skip, partial and full fit and symmetric thresholds. Preserve all original candidates and log actual tuning ranks, stability over dev roots and cold-start cost. Reserve no post-selection FWER credit for unfunded reuse.

As an optional valid reuse control, open both signs' materiality tests before block one at $0.05/(2m_e)$ each. Feed the paid local fit samples to both and continue on paid new data. Act only on the selected sign's crossing. Simultaneous unconditional protection applies even after choosing the sign. Conditional-on-fit protection need not hold.

Before development begins pin each comparator's full grid and decision code including prior, posterior update, allocation, batch pricing, stopping, fallback and ties. Use two-fold validation by whole 16-network development tranche, swapping roles. Train transferable quantities on one tranche and score simulated optimization on the other with independent dev-only scoring draws. Give each candidate the same paired root schedule, 64 roots per fold, 4,096 fresh shared scoring blocks per network and intervention, and identical observable features. Rank by mean total cost at the declared exposure, then fewer paid pairs, then a stable identifier. For a shared fit size rank by FitOnly performance. Use all 32 dev networks to refit transfer quantities after choosing settings. Publish full grids, validation scores and computational charges. The original and expanded libraries are a matched access comparison. No configuration selection is allowed on confirmation.

## 6. Replication, inference and decisions

**Primary cell.** B, expanded library, $b=4$, $H_{\rm deploy}=3650$, reference price. The primary family has three signed comparisons, VA minus BestDevRule, VA minus FitOnly and VA minus BestDevRule with the identical VA inspector. This tests the economic value of the practical policy. Report both nominal intervals and simultaneous two-sided intervals at $1-0.05/3$ per contrast. Run the parallel Certified and EB-CS comparisons as mandatory feasibility and cost analyses. Keep them descriptive along with all other cells. Positive VA results carry no certified error guarantee. A negative adjusted upper endpoint supports the corresponding economic claim subject to adequate precision. Require all three primary comparisons for the combined claim that paid refitting and inspection add value. Compare the method to the strongest local and pooled benchmarks in the same table. Winning this primary family gives no blanket superiority claim.

**Default allocation.** Prespecify 64 independent paired optimization roots per complete portfolio, shared across methods. Use one independent evaluation tape per network and intervention of 4,096 complete pairs shared across every frozen action and root. A structural P tie can instead be evaluated once per block using the incumbent for both arms with an explicit identity proof and ledger. Even with ties counted as full pairs, the common evaluation bank totals 393,216 blocks. Freeze all decisions and ledgers before making any evaluation data visible to analysis.

For a pre-confirmation precision check, use dev-only pseudo-portfolios at the reference cell. Define the planning half-width $\varepsilon=0.001F\sum_j K_{{\rm size}(j)}$ in portfolio cost units. For each primary contrast estimate the two variance contributions below. Require the projected simultaneous half-width (normal planning multiplier) to be at most $\varepsilon$. Increase the dominant source first on the grids $R\in\{64,128,256\}$ and $N\in\{4096,8192,16384\}$. Check the result on each development fold using its own portfolio sum. Publish projections and final immutable counts. This illustrative planning target offers no power guarantee. If the target is infeasible, reduce exploratory replication before weakening the primary question. If still infeasible, predeclare descriptive inference or revise the design before confirmation. Never extend based on a confirmation sign.

**Paired estimand.** For methods A and C, set $q_{rj}=a_{C,rj}-a_{A,rj}$ and $d_r=\sum_j c_j(N_{A,rj}-N_{C,rj})$. With independent eval tapes by network, use

$$
\widehat\Delta=\bar d+F\sum_j\bar q_j\bar D_j,\qquad
\widehat V_{\rm plan}=
\frac{\widehat{\rm Var}_r(d_r+F\sum_j q_{rj}\bar D_j)}R+
F^2\sum_j\bar q_j^2\frac{\widehat{\rm Var}(D_j)}{N_j^{\rm eval}} .
$$

The plug-in planning variance includes a small duplicate interaction in expectation. If shared exogenous shocks are used across networks, keep their entire block vector together and use covariance terms. Report both components and the realized coefficient of every disagreement.

Use 50,000 paired crossed bootstrap replicates from a fixed independent namespace. Draw complete matched optimization roots with replacement. Independently draw evaluation blocks within network with replacement, always retaining the CRN pair. For each replicate reuse the one resampled evaluation bank across every method, root and comparison. Recompute total cost including paid counts and report percentile intervals. Do not resample networks for this fixed-catalog target. Do not multiply the number of independent evaluation draws by the number of optimization roots. Bootstrap inference is approximate. Report influential roots and networks, disagreement counts and leave-one-root sensitivity. Zero or very few disagreements require an explicit rare-event sensitivity. For zero instances in $R$ independent roots give the one-sided 95% binomial upper limit $1-0.05^{1/R}$ and a cost-scale stress scenario. Never infer equivalence from identical sample actions.

**Patch accounting.** On independent eval, construct simultaneous intervals for both signs' mean $Z$ over the 80 eligible network–intervention pairs, using 160 two-sided bounded intervals at $1-0.05/160$ for a finite-sample audit. Use a validated fixed-time bounded or empirical-Bernstein method with the same proved endpoints. Separately show approximate studentized paired estimates and uncertainty. Classify a reported patch as supported if its lower endpoint exceeds zero, contradicted if its upper endpoint is at most zero, otherwise unresolved. Report sign errors separately from submaterial gains. Provide counts by unique site and by root, any contradicted patch per root, unresolved fractions, retention and decline. Statistical classifications remain uncertain. Economic scoring uses all actions including unresolved ones.

## 7. Reproducibility, resource limits and release

1. Lock the dev design, cost normalization, calibration grid, code, tests and stop rules. No confirmation outcomes are needed for public catalog projection. Validate coded law and evidence arithmetic before launching development.
2. Freeze after dev the exact configurations, screening and budget tables, root counts, common tapes, method order, primary estimands and analysis script. Implement a versioned seed derivation into the simulator's four uint32 fields. Test namespace separation, collision handling, identical-prefix replay, disjoint fit and inspection streams, crash recovery and blind scoring. Index physical blocks by stream, root if applicable, network, intervention, phase and visit. Exclude the solver from common-block keys and use separate keys for private randomness.
3. Budget by unique simulated prefixes and separately by counterfactual charges. At 6.341 ms per ordinary pair, 64 roots with at most 32 unique fit pairs plus 2,048 unique inspection pairs at each of 80 eligible sites would consume 18.76 CPU-hours at full utilization if every arm fits inside those two shared prefixes. Separate tapes, additional prefixes, optimization overhead, dev work and I/O can increase this. Dry-run measured cache reuse and actual controller overhead on development. Archive the full resource calculation before release.
4. Unlock optimization only after independent review of the signed freeze. Lock all action vectors, charges and diagnostics before scoring. No root substitution, silent timeouts or ex post tuning. Publish decision hashes, run manifests, failures, planned and realized costs, and exact report checksums. A valid decline or negative comparison is a scientific result.
