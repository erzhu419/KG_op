# Round-2 verification verdict: strategic_fork

**The two original P0 defects are resolved. The revised manuscript is substantially more defensible, but the handoff’s claim that every issue is completely closed with zero new defects is not correct.**

My findings are:

- **No remaining P0 that overturns the principal retention or certification guarantees, invalidates the frozen experiments, or requires a new computational campaign.**
- **Six mandatory P1 correction groups remain.** One contains a genuine mathematical error: the homogeneous-cluster specialization of Corollary 2 is false under its stated assumptions. The general economic-margin result remains correct.
- The remaining technical work is a **targeted manuscript revision**, not a research redesign.
- **OR submission readiness remains unresolved for a separate reason: originality and demonstrated incremental value.** Correcting these defects will not, by itself, establish why the proposed localization methodology offers a sufficiently important advantage over retrieval or existing conformal approaches.

I reviewed the 39-page revised manuscript, its proofs and tables, and the relevant sources at [commit b7afe3fc9552eb5e35bbec955557b98717b7b8f4](https://github.com/erzhu419/KG_op/tree/b7afe3fc9552eb5e35bbec955557b98717b7b8f4/Bidirectional_Meta_Pruner). I also checked the implementation’s binary-closure convention against the mathematical definition. **No new solver runs are needed for the corrections below.**

Here, **P1 means mandatory before submission**, not cosmetic. I classify the Corollary 2 error as P1 because the incorrect specialization is local: its parent result, the principal guarantees, and the frozen evidence survive unchanged.

---

## 1. Item-by-item closure of the Round-1 findings

| Round-1 item | Round-2 status | Verification and remaining issue |
| --- | --- | --- |
| **P0-1 — Unconditional $4^m$-to-$2^m$ separation** | **RESOLVED** | Theorem 2(b) now includes the missing radius condition for $R_Y$, the coordinate radius for $R_{YA}$, pair thresholds, and the total-cardinality condition. The counterexample is acknowledged. The newly added Corollary 2 has a separate, local error discussed below. |
| **P0-2 — Invalid delivery-rate guarantee** | **RESOLVED** | Theorem 3(a) now bounds the joint event of delivery and an invalid certificate, distinguishes conditional error among delivered solutions, and explicitly disclaims a delivery-probability guarantee. |
| **P1-1 — Measurability, witness randomness, and tie-breaking** | **Original probability-space defect RESOLVED; extension needs small repairs** | Measurability, attained finite ideal scores, and the augmented offline sigma-field are now explicit. Corollary 1 needs the inherited $+\infty$ convention. The manuscript’s binary tie rule still differs from the implementation. |
| **P1-2 — Stationary cost model and $\kappa=\rho$ boundary** | **RESOLVED** | Proposition 1 correctly uses jointly i.i.d. augmented trials, allows within-trial cost–success correlation, and states the complete trichotomy and screening-cost term. |
| **P1-3 — Bound scope, historical evidence, realized $B_0$, sequential verification** | **PARTIAL: principal results repaired** | The historical statistical envelope, realized-baseline floor, and sequential risk proof are sound. The statement’s “never valid” language is false as a universal assertion; the proof already uses the correct “not guaranteed” formulation. |
| **P1-4 — Connecting exact-one geometry to the observed mechanism** | **PARTIAL: original attribution withdrawn** | The manuscript now reports that **0/8 archives** satisfy the idealized exact-one condition. Some remaining sentences still identify the total-cardinality row as the cause of the speedup, although adding that block also changes joint calibration. |
| **P1-5 — LP tightness versus automatic root certification** | **RESOLVED in substance** | Eq. (25), the separation outlier, reference-relative gap labeling, and the absence of nearest-context/node-gap traces are now correctly disclosed. Add $L_0>0$ explicitly to Eq. (25). |
| **P1-6 — Numerical tables, service tiers, and offline cost accounting** | **PARTIAL** | The substantive numerical and ledger corrections are present. However, the reported 11.9–45.0 seconds remains incorrectly described in two main-text locations as YA-specific fitting/calibration time, whereas EC.3 identifies it as the whole Stage 2, including both generator fits. |
| **P1-7 — Confirmatory versus exploratory claims and statistical interpretation** | **PARTIAL** | The Dynamic-only hypothesis family and exploratory contrasts are separated. Residual phrases still imply equivalence or exact post-selection interval coverage. |
| **P1-8 — Literature, Paper 1 boundary, positioning** | **PARTIAL** | The main distinctions are now substantially fairer. Table 1 still overstates the formal guarantee attributed to Maragno et al. The independent OR contribution question remains open. |

**I would not reopen the original two P0 findings.** Conversely, I would not sign the statement “all issues closed, zero new defects” while the Corollary 2 specialization and the remaining inconsistencies are still printed.

---

## 2. Deep verification of the revised theory

### 2.1 Theorem 1 and Corollary 1: the central argument is valid

**Locations:** pp. 10–11; EC.1.1, pp. ec1–ec2.

The repaired probability argument now has the right structure.

For a frozen scorer, let

$$
S_i^\star=\min_{x\in X_{r_{\mathrm{cut}}}(C_i)}S(C_i,x).
$$

Measurability, finiteness, and attainment are explicitly assumed. Hence

$$
X_{r_{\mathrm{cut}}}(C_{n+1})
\cap R_\lambda^{\mathrm{raw}}(C_{n+1})\neq\varnothing
\quad\Longleftrightarrow\quad
S_{n+1}^\star\le \lambda.
$$

For every legal witness procedure,

$$
\overline S_i\ge S_i^\star
\quad\Longrightarrow\quad
\overline S_{(k)}\ge S_{(k)}^\star
$$

pathwise. The conformal rank argument applies to the **ideal scores**, not to the potentially asymmetric approximate witness scores.

This distinction is correct and valuable. It permits uneven computational effort, adaptive witness allocation, and different legal witness solvers without requiring their outputs to be exchangeable. **Do not reintroduce an unnecessary requirement that every calibration instance receive identical time or an identically distributed approximate solve.**

The PAC argument also now correctly conditions on

$$
\mathcal A
=\sigma\!\left(
\mathcal H_{\mathrm{trn}},
\mathcal H_{\mathrm{cal}},
\Omega_{\mathrm{witness}}
\right).
$$

Under the additional conditional i.i.d. assumption and the stipulated independence from the future task, the inner probability equals $F^\star(\widehat q_{\mathrm{PAC}})$. The binomial-tail argument handles atoms and ties; continuity of the score distribution is not needed.

#### Corollary 1: why no extra risk budget is required

For every refinement stage $t$,

$$
q_t\ge q^\star:=S^\star_{(k)}.
$$

Therefore,

$$
\{S^\star_{n+1}\le q^\star\}
\subseteq
\bigcap_{t\in\mathbb N}
\{S^\star_{n+1}\le q_t\}.
$$

This is a **single common-event argument**. It is not a union bound over refinement stages. Consequently:

- Adaptive computational allocation is allowed.
- Data-dependent offline stopping is allowed.
- The sequence $q_t$ need not itself be monotone.
- No additional $\delta_{\mathrm{cut}}$ expenditure is needed.

The PAC extension follows from the same domination of the fixed ideal order statistic.

#### Required local repair: inherit the infinite-threshold convention

Corollary 1 directly writes $S^\star_{(k)}$ and $S^\star_{(k_{\mathrm{PAC}})}$, although these are undefined when $k>n_{\mathrm{cal}}$ or no admissible PAC rank exists.

Add to the statement and proof:

> All observed and ideal quantiles use the $+\infty$ fallback conventions of Theorem 1. If the required marginal rank exceeds the calibration size, or no PAC rank exists, the corresponding quantiles equal $+\infty$ at every refinement stage.

Then those cases are trivial. Eq. (7) should be stated for a valid finite rank and finite target $q_0$.

**Verdict:** Theorem 1 passes; Corollary 1 passes after this definition repair. The frozen-scorer restriction remains essential. Selecting a new scorer using calibration outcomes is not covered by this proof.

---

### 2.2 Theorem 2: the counting and conditional separation results now hold

**Locations:** p. 12; EC.1.2, pp. ec2–ec3.

#### Part (a): generating-function enumeration

With the **final** coordinate sets and integer aggregate bounds, define

$$
n_{ks}
=
\#\left\{
(b_1,b_2)\in B_{2k-1}\times B_{2k}:
b_1+b_2=s,\ l_k\le s\le u_k
\right\},
$$

and

$$
P_k(t)=n_{k0}+n_{k1}t+n_{k2}t^2.
$$

Because the pairs are disjoint and exhaust the binary coordinates,

$$
|R_{YA,\mathrm{bin}}|
=
\sum_{h=L}^{U}[t^h]\prod_{k=1}^{m}P_k(t).
$$

The coefficient expansion proves the count directly. It remains valid when some pair or joint domain is empty: the resulting count is zero.

The $O(m^2)$ claim is defensible as an **arithmetic-operation count** for polynomial convolution. It is not a bound on MILP complexity, branch-and-bound nodes, or bit complexity. The revised manuscript appropriately separates the binary candidate count from original-model feasibility.

#### Part (b): conditional $4^m$-to-$2^m$ separation

The revised proof now establishes each needed implication:

$$
r_Y,\ q_{\mathrm{ind}}\ge \frac12+\epsilon
\quad\Longrightarrow\quad
B_j^Y=B_j^{YA}=\{0,1\}.
$$

The pair conditions imply

$$
0<\widehat\mu_k^{\mathrm{pair}}-q_{\mathrm{pair}}
\le 1
\le
\widehat\mu_k^{\mathrm{pair}}+q_{\mathrm{pair}}<2.
$$

Thus integer closure gives $l_k=u_k=1$, and each pair contributes $P_k(t)=2t$. The total-cardinality condition admits degree $m$, yielding

$$
|R_{Y,\mathrm{bin}}|=4^m,
\qquad
|R_{YA,\mathrm{bin}}|=2^m.
$$

**The original counterexample is now excluded by an explicit assumption. This closes the old P0.**

#### Part (c): LP separation

The logic is correct:

- A new row separates a particular LP optimum if that optimum violates the row.
- Excluding one optimum need not improve the optimal LP objective.
- A strict improvement requires exclusion of the entire original optimal face.

These are geometric statements. They do not establish faster branch-and-bound, and the manuscript now says so.

#### Required implementation-alignment repair: binary ties

**Manuscript:** p. 11, §3.2; 03_theory_and_contracts.tex:70.

**Implementation:** [explicit_cuts.py:356](https://github.com/erzhu419/KG_op/blob/b7afe3fc9552eb5e35bbec955557b98717b7b8f4/Bidirectional_Meta_Pruner/src/stalactite/explicit_cuts.py#L356), particularly the tie handling at line 365 and its use at line 1461.

The manuscript defines closure using

$$
B_j=B_j^{\mathrm{raw}}
\cup\{\mathbb I[\widehat p_j\ge 1/2]\}.
$$

At $\widehat p_j=1/2$, this inserts only $1$. The implementation inserts **both nearest binary values**, including numerical ties within its fixed tolerance.

This changes the represented domain. For example, take one pair, predictions $(1/2,1/2)$, and zero radii:

- The printed coordinate rule yields $B_1=B_2=\{1\}$.
- The pair bound requires $y_1+y_2=1$.
- The printed joint domain is empty.
- The implementation retains $(0,1)$ and $(1,0)$.

Use instead

$$
N_j(\widehat p_j)
=
\arg\min_{b\in D_j}|b-\widehat p_j|,
\qquad
B_j=B_j^{\mathrm{raw}}\cup N_j(\widehat p_j),
$$

where $D_j$ is the physically allowed binary set. Document the implementation’s fixed numerical tie tolerance separately, or incorporate it explicitly into $N_j$.

Also limit the non-emptiness claim to **individual coordinate or aggregate sets**. Their intersection need not be nonempty. For example, predictions $(0.4,0.4)$, coordinate radius $0.1$, and pair radius $0.01$ can produce closed coordinate sets $\{0\},\{0\}$ but a closed pair sum of $1$.

Neither issue invalidates the generating-function identity or retention through outward enlargement. They prevent the stronger claim that the printed definition already agrees exactly with the implementation.

---

### 2.3 Corollary 2: the general result is correct; the homogeneous specialization is false

**Locations:** p. 13, Corollary 2; EC.1.2, p. ec3.

**Source anchors:** 03_theory_and_contracts.tex:117; 09_electronic_companion.tex:70.

This is the most important remaining mathematical correction.

For cluster $k$, the optimal costs with zero, one, and two facilities open are

$$
\pi_k\mathbb E[D_k],\qquad
F_k+c_k\mathbb E[D_k],\qquad
2F_k+c_k\mathbb E[D_k].
$$

Consequently,

$$
\Delta_k
=
\min\!\left\{
F_k,\,
(\pi_k-c_k)\mathbb E[D_k]-F_k
\right\},
$$

and the cheapest solution violating exact-one in at least one cluster costs

$$
z^\star+\min_k\Delta_k.
$$

Therefore the general statement

$$
\boxed{
\text{Every \(r_{\mathrm{cut}}\)-near-optimal solution is exact-one}
\iff
r_{\mathrm{cut}}z^\star<\min_k\Delta_k
}
$$

is correct. The strict inequality is necessary because equality admits a violating solution into the near-optimal set.

The error occurs in the next sentence:

> For homogeneous clusters with $F_k=F$ and $c_k=0$, the condition reduces to $r_{\mathrm{cut}}<1/m$.

It does not. That condition is only necessary under the current assumptions.

#### Explicit counterexample

Take

$$
m=1,\quad F=1,\quad c=0,\quad D=1,\quad \pi=1.005,
\quad r_{\mathrm{cut}}=0.01.
$$

All stated assumptions hold, including $\pi\mathbb E[D]>F$. The costs are:

| Open facilities | Cost |
| --- | --- |
| 0 | $1.005$ |
| 1 | $1$ |
| 2 | $2$ |

Thus $z^\star=1$, and the zero-open solution satisfies

$$
1.005\le 1.01=(1+r_{\mathrm{cut}})z^\star.
$$

It is near-optimal and violates exact-one, even though $r_{\mathrm{cut}}<1/m$.

#### Exact replacement

For fully homogeneous clusters,

$$
\boxed{
r_{\mathrm{cut}}
<
\frac1m
\min\!\left\{
1,\frac{\pi\mathbb E[D]}{F}-1
\right\}.
}
$$

The simplification

$$
r_{\mathrm{cut}}<1/m
$$

is equivalent only under the additional condition

$$
\pi\mathbb E[D]\ge 2F.
$$

If only $F_k=F$ and $c_k=0$ are common, retain the minimum over cluster-specific penalty margins.

The proof currently uses $\Delta_k\le F$ to obtain a necessary condition, then treats it as equivalent. Replace that final proof sentence with the exact expression above.

**What survives unchanged:** the general iff result and the conclusion that fixed positive $r_{\mathrm{cut}}$ cannot preserve exact-one for all sufficiently large $m$. This correction requires no new data.

---

### 2.4 Theorem 3(a): false-certification control is now correctly scoped

**Locations:** pp. 13–14; EC.1.3, p. ec3.

On the retention event $\mathcal E_{\mathrm{ret}}$,

$$
L_R
\le
\min_{x\in\mathcal F\cap R^{(0)}}J(x)
\le
(1+r_{\mathrm{cut}})z^\star.
$$

If delivery requires

$$
J(x_{\mathrm{cert}})
\le
\frac{1+r_{\mathrm{target}}}{1+r_{\mathrm{cut}}}L_R,
$$

then

$$
J(x_{\mathrm{cert}})
\le
(1+r_{\mathrm{target}})z^\star
$$

on $\mathcal E_{\mathrm{ret}}$. Therefore,

$$
D_\tau\cap B_\tau\subseteq\mathcal E_{\mathrm{ret}}^c,
\qquad
\Pr(D_\tau\cap B_\tau\mid\mathcal H_{\mathrm{trn}})
\le\delta_{\mathrm{cut}}.
$$

The conditional-on-delivery bound is also correct:

$$
\Pr(B_\tau\mid D_\tau,\mathcal H_{\mathrm{trn}})
\le
\min\!\left\{
1,
\frac{\delta_{\mathrm{cut}}}
{\Pr(D_\tau\mid\mathcal H_{\mathrm{trn}})}
\right\}.
$$

The revised result does **not** promise delivery with probability $1-\delta_{\mathrm{cut}}$, nor error at most $\delta_{\mathrm{cut}}$ conditional on delivery. It also does not automatically cover OOD tasks.

**Verdict: pass.**

---

### 2.5 Theorem 3(b): historical statistical evidence is valid; the deterministic-scope wording is not

**Locations:** p. 14; EC.1.3, p. ec3.

The historical-envelope argument is sound. If every online domain contains the initial region, then on the same event $\mathcal E_{\mathrm{ret}}$,

$$
L^{(k)}(s)
\le
\min_{x\in\mathcal F\cap R^{(k)}}J(x)
\le
(1+r_{\mathrm{cut}})z^\star
$$

for every issued bound. Hence

$$
\boxed{
\underline L_{\mathrm{stat}}(t)
=
\sup_{(k,s)\in\mathcal I_t}
\frac{L^{(k)}(s)}{1+r_{\mathrm{cut}}}
\le z^\star
}
$$

simultaneously on that common event.

There is no additional multiplicity charge for adaptively choosing among these bounds. Their validity comes from the common retained witness, not from independent probability statements about each epoch.

This is an important correction to the previous overly restrictive “discard everything after expansion” interpretation. Retaining the historical bounds **with statistical scope and origin tags** is legitimate. The sealed implementation’s reset policy is conservative; the new theorem does not imply that the frozen implementation used this stronger envelope.

Two edits remain.

**First, replace the universal negative.** The statement says a restricted bound is “never valid” for a wider domain. The proof correctly says it is **not guaranteed** to remain valid.

For example, let $J(x)=1+x$, $R_{\mathrm{old}}=[1,2]$, and $R_{\mathrm{new}}=[0,2]$. A restricted lower bound of $1$ is valid on both domains. Restricted provenance does not logically imply numerical invalidity on the larger domain.

Use:

> A lower bound justified only on a restricted domain cannot be transferred as a deterministic bound to a wider domain without an independent validity argument.

**Second, define the index set of issued records.** The expression $\max_{k,s\le t}$ currently has neither an empty-set convention nor an attainment assumption. Use the supremum over measurable issued records, with $\sup\varnothing=-\infty$, or a maximum over a locally finite record set. Apply the same convention to $\underline L_{\mathrm{det}}$.

**Verdict: core theorem passes after scope and notation repairs.**

---

### 2.6 Theorem 3(c)–(d): both arguments pass

**Locations:** p. 14; EC.1.3, pp. ec3–ec4.

For the realized protected branch,

$$
J_{\mathrm{out}}
=
\min\{J_{\mathrm{learn}},J_{B_0,\mathrm{actual}}\}
\le J_{B_0,\mathrm{actual}}.
$$

The $+\infty$ convention handles branches without incumbents. This is correctly a guarantee relative to the **executed baseline branch**, not an independent counterfactual cold solve or a full-budget oracle.

For stochastic verification,

$$
\Pr\!\left(\bigcup_j E_{\mathrm{FC},j}\right)
\le
\sum_j
\mathbb E\!\left[
\Pr(E_{\mathrm{FC},j}\mid\mathcal F_{j-1})
\right]
\le
\mathbb E\!\left[\sum_j\delta_j\right]
\le\delta_{\mathrm{verify}}.
$$

Independence among verification tests is unnecessary. Conditional validity under the stated filtration is necessary. Combining with retention gives the stated bound $\delta_{\mathrm{cut}}+\delta_{\mathrm{verify}}$.

**Verdict: pass.**

---

### 2.7 Proposition 1: the repaired stationary economics is correct

**Locations:** p. 15; EC.1.4, p. ec4.

The proof now uses the right independence:

$$
\{N\ge i\}
$$

depends on previous trials and is independent of trial $i$. It does not require $C_i$ and $H_i$ to be independent within the same trial. Thus

$$
\mathbb E[T_{\mathrm{gen}}]
=
\sum_{i\ge1}\Pr(N\ge i)\mathbb E[C_i]
=
\frac{c_G+\bar c_V}{p}.
$$

Similarly,

$$
\frac{\mathbb E[T_{\mathrm{cond}}]}
{\mathbb E[T_{\mathrm{gen}}]}
=
\frac{\rho(c_R+\bar c_{V\mid R})}
{\kappa(c_G+\bar c_V)}.
$$

Under the rejection-sampling specialization,

$$
\mathbb E[T_{\mathrm{cond}}]-\mathbb E[T_{\mathrm{gen}}]
=
\frac{(1-\kappa)c_G+(\rho-\kappa)c_V}{\kappa p}.
$$

The three boundary cases are now correct:

- $\kappa<\rho$: verification attempts and total cost increase.
- $\kappa=\rho<1$: verification attempts are unchanged; generation overhead increases.
- $\kappa=\rho=1$: costs agree.

Adding the per-raw-proposal screening cost produces the correct threshold:

$$
(\kappa-\rho)c_V>(1-\kappa)c_G+c_F.
$$

Make finite, nonnegative expected costs explicit in the proposition statement, as already used in its proof. Retain the exclusions for finite retrieval pools, adaptive epochs, projection, and capped MILP solving.

**Verdict: pass.**

---

### 2.8 Eq. (25): correct, with one missing domain condition

**Location:** p. 27, §7.1.

Write explicitly

$$
0<L_0\le z^\star\le U.
$$

Then

$$
g_L=\frac{z^\star-L_0}{z^\star},
\qquad
g_U=\frac{U-z^\star}{z^\star}
$$

gives

$$
\frac{U-L_0}{L_0}
=
\frac{g_U+g_L}{1-g_L}
\le r
\iff
\boxed{g_U\le r-(1+r)g_L}.
$$

The $L_0>0$ condition makes the division and inequality transformation legitimate. At $r=0.02$ and $g_L=0.013$, the bound $g_U\le0.00674$ is correct.

The revised empirical interpretation is also appropriately narrower:

- LP tightness alone does not imply immediate certification.
- Both the incumbent and lower bound must arrive within budget.
- The $1.93$ versus $22.15$ second outlier is disclosed.
- The diagnostic did not execute nearest-context or record node-gap trajectories.

**Verdict: pass after adding the positivity condition. The old automatic-root argument is closed.**

---

## 3. Remaining claim, cost, and literature corrections

These complete the six P1 groups; they do not call for new experiments.

### 3.1 R2-P1-4: calibrate causal and statistical language

| Location | Remaining problem | Required replacement |
| --- | --- | --- |
| **p. 4 contribution statement; pp. 13, 22–23; p. 29 conclusion** | “Adding the global total-cardinality cut drives” the speedup attributes the effect to an isolated row. YP-to-YA also changes the joint calibrated threshold and therefore other bounds. | “The YA screening comparison is consistent with total-cardinality-assisted primal discovery, but does not isolate that constraint’s contribution from joint recalibration.” |
| **p. 25, §7 opening** | Retrieval “matches” YA certification speed contradicts the correct non-equivalence caveat on p. 24. | “Retrieval remains competitive with YA, with no detected pooled mean-time difference in this cohort.” |
| **p. 24 mechanism heading; p. 29 conclusion** | “Primarily an epoch-scheduling artifact” is stronger than the matched-control evidence strictly establishes. | “The apparent dynamic gain is largely accounted for by the restart-matched static comparison within this protocol; the remaining dynamic–static difference is not statistically confirmed.” |
| **p. 27, §7.2; p. ec6, EC.5** | “Exact Student-$t_7$ intervals” overstates coverage, especially for a generator selected using the same eight ID targets. An exact critical value does not confer exact post-selection coverage. | “Nominal $t$-based descriptive intervals using $t_{7,0.975}=2.3646$, without adjustment for in-sample generator selection.” |
| **p. 27, §7.2** | “Additions remained undominated” is not synonymous with failing to dominate the baseline or receiving “Not dom.” break-even status. | State the actual criterion: “The additions did not meet the prespecified conditions for finite break-even counts,” wherever that is what the archived table records. |

The principal conclusions survive these edits. You have evidence that the **YA package** improves over cold and coordinate-only controls. You do not have an isolated causal estimate for the total-cardinality row.

Likewise, the failed superiority tests remain meaningful negative findings. They do not prove equivalence, or prove that all dynamic approaches lack value.

The comparison of one failure among 12 development instances with the $3/60$ calibration-degeneracy threshold on p. 27 should remain a **warning about calibration feasibility**, not an estimate that a future 60-task archive must degenerate.

### 3.2 R2-P1-5: correct the incremental setup-cost attribution

**Locations:** p. 20, §5.3; p. 24, offline-cost discussion; compare p. ec5, EC.3/Table EC.1.

EC.3 explicitly identifies 11.9–45.0 seconds as **whole Stage 2 wall time**, including:

- Scorer fitting.
- Calibration.
- Both generator fits.

The main text describes those same numbers as incremental fitting/calibration for YA. That is not an isolated YA service cost.

Use this replacement in both locations:

> We conservatively charge the entire recorded Stage 2 setup time, 11.9–45.0 seconds per archive, to Agg-Loc (YA). This includes both generator fits and is an upper bound on its separately attributable setup cost, not an isolated YA-only timing.

Then qualify the single-digit incremental break-even statement:

> Single-digit incremental break-even counts under this conservative whole-Stage-2 charge.

This preserves the existing calculations without inventing an unmeasured component timing.

The corrected ledger distinction—completed-item worker time, shard-level billed allocation, and aborted-attempt carryover—is now clear. **Do not add completed-item time to shard time; those are different accounts of overlapping computation.** The revised presentation avoids that error.
*(pp. 19–20; EC.4, pp. ec5–ec6.)*

### 3.3 R2-P1-6: repair Table 1’s Maragno guarantee cell

**Location:** p. 6, Table 1; 02_literature.tex:18.

The entry “Out-of-sample fidelity & ensemble robustness” appears under **Formal Guarantee**. It suggests a specified out-of-sample guarantee that the table does not identify.

The official paper describes learned unknown constraints/objectives, a convex-hull restriction to control extrapolation, and ensemble-based safeguards. Those are the appropriate objects to report. [Operations Research](https://pubsonline.informs.org/doi/10.1287/opre.2021.0707?utm_source=chatgpt.com)

Replace the cell with:

> Convex-hull extrapolation restriction; ensemble-based robustness.

If the column is intended specifically for statistical coverage guarantees, say that no conformal coverage guarantee is being claimed in this comparison.

The surrounding text now correctly distinguishes **learning unknown model relations** from **localizing the search of a known MILP**. Keep that repaired distinction.

---

## 4. Updated hostile OR kill argument — 200 words

The following is the strongest editorial objection **even after the targeted technical corrections**:

> The revision substantially improves correctness and transparency, but I still recommend rejection from Operations Research. The central difficulty is contribution, not experimental integrity. Conservative witness dominance and its anytime extension follow from a common order-statistic domination event; the generating-function enumeration is elementary; the economic-margin result assumes separable clusters; and the certification envelopes formalize consequences of retaining one near-optimal solution. These results are useful, but the manuscript does not demonstrate a substantive advance in optimization methodology. Its idealized exponential separation conditions hold in none of the eight confirmation archives. The empirical benefit instead appears associated with total-cardinality restrictions, whose contribution is not independently isolated in the confirmation design. Meanwhile, nonparametric retrieval supplies stronger deterministic certificates with no detected mean-time disadvantage, and the preregistered dynamic superiority hypotheses remain unconfirmed. The structural follow-up correctly stops after failing to identify the intended dual-bottleneck regime, but this does not establish where localization offers a distinctive operational benefit. The acknowledged absence of a matched-risk stopping comparison leaves that competitive question unresolved. Thousands of repeated runs within one constructed model family cannot replace either a structural advantage theorem or compelling independent evidence of practical incremental value. Further editorial refinement cannot by itself supply this missing central contribution.

---

## 5. Editorial readiness and venue fit

### 5.1 The remaining concern is narrower and more serious than “the manuscript needs polishing”

The revised paper has a coherent subject: **what set-level conformal localization can guarantee, what approximate offline computation preserves, and when these guarantees fail to produce operational advantage.**

That is a defensible research subject. The manuscript also has unusually useful controls: a strong retrieval baseline, a restart-matched static comparator, separated certificate tiers, and a respected hard-stop rule.

However, its strongest current empirical conclusion is:

> In the investigated CFLP family, aggregate localization improves markedly over cold and coordinate-only search, while simple retrieval remains competitive and supplies stronger deterministic certification.

That conclusion limits the case for adopting the proposed method. It does not automatically make the paper unpublishable. It does mean that the theoretical or methodological contribution must carry more weight.

OR’s stated mission permits innovation supported by proofs, data, software, or computation; there is no rule that every paper must beat every baseline or contain a deep complexity theorem. The relevant question is whether the work advances methodological knowledge or practical decision making sufficiently. **My judgment is that the current evidence leaves a substantial gap on that question.** [pubsonline.informs.org](https://pubsonline.informs.org/page/opre/editorial-statement?utm_source=chatgpt.com)

### 5.2 The nearest-neighbor result is a contribution test, not a mathematical refutation

A simple baseline winning is not a theorem against conformal localization.

It is nevertheless damaging to the current adoption argument because retrieval provides:

1. Competitive observed certification time.
2. Faster observed primal discovery.
3. Deterministic full-domain certification, without a task-exchangeability requirement for certificate validity.
4. No requirement that calibration instances supply verified near-optimal witnesses.

Your revised text correctly distinguishes certificate validity from retrieval speed: low-quality archives can still hurt retrieval speed. But the frozen cohort does not establish a compensating operational advantage for localization.
*(pp. 23–25.)*

Do not answer this objection by citing the number of arm-runs. The repeated runs improve precision within the design; they do not expand the structural scope of the investigated family.

### 5.3 The literature distinctions are now largely fair

**Clarke–Stellato, conformal early stopping.** Their method learns a gap estimate from solver state and calibrates stopping on an unchanged full-domain search. Your object is pre-search set localization with conservative witnesses. This is a legitimate difference in learning object and intervention. It does not establish superiority under matched risk, which the revised paper appropriately leaves open. [proceedings.mlr.press](https://proceedings.mlr.press/v306/clarke26a.html?utm_source=chatgpt.com)

Their hierarchical optimization work also explicitly includes a nearest-neighbor baseline with feasibility projection. The revised recognition of this fact is correct. Retrieval should remain a serious methodological comparator, not be presented as a baseline uniquely introduced by this paper. [arxiv.org](https://arxiv.org/html/2512.03547v1?utm_source=chatgpt.com)

**Cheng–Basu.** The revision now correctly separates LP-proxy misalignment, root-cut RHS sensitivity, and branching/tie-breaking sensitivity. These results justify caution about inferring runtime from local geometry. They do not provide a positive complexity theorem for your localization method. [proceedings.mlr.press](https://proceedings.mlr.press/v306/cheng26a.html?utm_source=chatgpt.com)

**Paper 1.** The revised boundary is materially better. The current Track B discussion identifies a warm single-slot prototype and admits that full multi-slot cascade lookahead and archive-free Thompson sampling were not executed. It therefore supports a limited residual diagnostic, not a comprehensive exhaustion of Paper 1’s baselines. The present manuscript does not need to rebrand $\psi$, archive priors, or terminal binomial certification as new Paper 2 contributions.
*(p. 5; pp. 27–28; EC.5, p. ec6.)*

I do not see Paper 1 overlap as the dominant remaining rejection risk. **The dominant risk is insufficient independent methodological weight after the empirical advantage has narrowed.**

### 5.4 Highest-leverage revision under the zero-new-compute constraint

I recommend a finite revision, not another experimental escalation:

1. **Make the retention-to-certificate chain the theoretical spine.** Present conservative witnesses, anytime refinement, and historical statistical evidence as one connected argument about what remains valid under computational approximation and adaptive use.
2. **Keep the aggregate counting result in its proper role.** It is an exact structural diagnostic and an idealized illustration. It is not the established explanation of the confirmation speedup.
3. **Use the corrected economic margin to expose a limitation.** The dependence on both $m$ and the shortage penalty makes the exact-one regime more informative than the current erroneous $1/m$ specialization.
4. **Make the negative comparative finding explicit.** The present family supports retrieval as an operationally strong default. The paper’s value must come from the transferable methodology and lessons, not from obscuring that outcome.
5. **Remove causal verbs where the design identifies only a package or association.** This improves credibility without sacrificing any measured effect.

These changes can make the paper technically clean and intellectually more focused. **They cannot manufacture an OR-level advantage that the frozen evidence did not show.**

After these corrections, the authors have a genuine choice:

- Submit the honest, narrowed manuscript to OR while accepting **high editorial rejection risk**.
- Reposition it for a venue whose readership places greater weight on computational methodology and carefully established experimental limitations.

I would not require new cluster runs merely to close this audit, and I would not promise that another small theorem will remove the venue-fit problem.

### 5.5 One administrative correction: the page-limit statement

The handoff’s “32-page OR cap including references” is incorrect under the current submission guidance.

For a regular manuscript, the published limit is **30 pages excluding references**. Your current PDF has main material on pp. 1–30, references on pp. 31–32, and seven EC pages, so its **current page count fits that rule**. A focused technical paper has a different limit and requires proofs in the published portion; it is not simply a shorter version with the current proofs left in the EC. [Operations Research](https://pubsonline.informs.org/page/opre/submission-guidelines?utm_source=chatgpt.com)

---

## 6. Structured convergence verdict

The re-audit is complete. In the block below, goal_achieved refers to **complete closure and OR submission readiness**, not completion of this review.

YAML

`verdict: strategic_fork
or_submission_ready: false
audit_completed: true

technical_revision_scope: targeted_minor_revision
p0_count: 0
p1_count: 6

round1_original_p0_status:
  P0-1: RESOLVED
  P0-2: RESOLVED

new_direction_proposed: false
strategic_fork: true
disagreement_status: >-
  The handoff's complete-closure claim is not accepted.
  The principal retention and certification arguments are valid.
  Six localized correction groups remain, and OR contribution/venue fit
  remains unresolved after those corrections.

goal_achieved: false
new_cluster_runs_required: false
frozen_experimental_reanalysis_required: false

p0_items: []

p1_items:
  - id: R2-P1-1
    issue: >-
      Corollary 2 incorrectly makes r_cut < 1/m equivalent to exact-one
      near-optimality without controlling the shortage-penalty margin.
    anchors:
      - "Main p.13, Corollary 2, final sentence"
      - "EC.1.2, ec3, final sentence of the Corollary 2 proof"
      - "paper/sections/03_theory_and_contracts.tex:117"
      - "paper/sections/09_electronic_companion.tex:70"
    required_fix: >-
      Restore the factor min{1, pi*E[D]/F - 1}/m, or add the condition
      pi*E[D] >= 2F for the homogeneous simplification.

  - id: R2-P1-2
    issue: >-
      The printed binary closure differs from the implementation at ties,
      and individual nonempty closures do not ensure a nonempty joint domain.
    anchors:
      - "Main p.11, Section 3.2 final paragraph"
      - "Main p.12, Section 3.3 domain definition"
      - "paper/sections/03_theory_and_contracts.tex:70"
      - "src/stalactite/explicit_cuts.py:365"
      - "src/stalactite/explicit_cuts.py:1461"
    required_fix: >-
      Use the fixed nearest-value set, document tie tolerance, and restrict
      the nonemptiness assertion to individual sets.

  - id: R2-P1-3
    issue: >-
      Local theorem boundary conventions and deterministic-bound scope
      remain incomplete or overstated.
    anchors:
      - "Main pp.10-11 and EC.1.1 ec2, Corollary 1"
      - "Main p.14 and EC.1.3 ec3, Theorem 3(b)"
      - "Main p.15 and EC.1.4 ec4, Proposition 1"
      - "Main p.27, Section 7.1, Eq. (25)"
    required_fix: >-
      Inherit infinite-quantile fallbacks; replace 'never valid' with
      'not guaranteed without independent justification'; define issued
      bound records and empty-envelope conventions; state finite
      nonnegative costs and 0 < L0 <= z_star <= U.

  - id: R2-P1-4
    issue: >-
      Residual causal, equivalence, post-selection interval, and dominance
      wording exceeds the design or conflicts with other passages.
    anchors:
      - "Main p.4, contribution statement"
      - "Main pp.13 and 22-24, YA and scheduling mechanism claims"
      - "Main p.25, Section 7 opening"
      - "Main p.27, Section 7.2"
      - "Main p.29, conclusion"
      - "EC.5, ec6"
    required_fix: >-
      Attribute results to the calibrated YA package; qualify scheduling
      evidence to this protocol; replace equivalence wording with
      nonrejection; label selected Track B intervals nominal/descriptive;
      distinguish failure to dominate from being undominated.

  - id: R2-P1-5
    issue: >-
      Whole Stage 2 timing is mislabeled as separately measured
      YA incremental fitting/calibration cost.
    anchors:
      - "Main p.20, Section 5.3"
      - "Main p.24, offline-cost discussion"
      - "EC.3, ec5, Table EC.1 and introductory paragraph"
    required_fix: >-
      Label 11.9-45.0 seconds as a conservative whole-Stage-2 charge,
      including both generator fits, and qualify incremental break-even
      counts accordingly.

  - id: R2-P1-6
    issue: >-
      Table 1 attributes an insufficiently specified formal out-of-sample
      fidelity guarantee to Maragno et al.
    anchors:
      - "Main p.6, Table 1, Maragno row"
      - "paper/sections/02_literature.tex:18"
    required_fix: >-
      Describe convex-hull extrapolation restrictions and ensemble-based
      robustness without implying an identified conformal or finite-sample
      fidelity guarantee.

recommended_next_action: >-
  Complete these six zero-compute correction groups, preserve all frozen
  negative findings and the Round-9 hard stop, then make an explicit
  high-risk OR submission versus venue-repositioning decision.`

main_round1.pdfPDF打开文件
