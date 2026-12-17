# The price of finding exceptions to shared decision rules

## Phase 0 proofs, Phase 1 finite comparisons and Phase 2 inventory bounds

All logarithms are natural. Costs are minimized. A structural rejection, a local diagnosis,
an economic recommendation and an action certificate answer different questions. Separate
their error budgets, including the budget for final evaluation. The following results use
a fixed law version, a public library, public weights and fresh paid experiments. There is
no free signal from a seed, duration, proposal, deployment outcome or initial archive.
Changing those rights changes the experiment. No result here asserts novelty or a DES effect.

## Proposition 1. A hidden vertex

Let $d\ge1$, $V=\{0,1\}^d\setminus\{0\}$ and $m=2^d-1$. Set
$f_0(0)=1/2$, $f_0(u)=1/2+\Delta$ on $V$, with $0<\Delta<1/2$.
For $v\in V$ change just $f_v(v)$ to $1/2-\Delta$. The baseline is nondecreasing
in the product order. Every alternative violates the comparison $0\preceq v$,
and indeed an incoming edge at $v$. It has unique minimizer $v$, separated
from the next best point by $\Delta$.

Give the algorithm the same random tape on both functions. Inductively the histories,
including any stopping or output decisions, agree until the first query of $v$.
Write $Q_n$ for the set of distinct points queried under $f_0$ through $n$ calls,
stopping earlier if appropriate. A rejection by $n$ under $f_v$ therefore requires
a baseline rejection by $n$ or $v\in Q_n$. For a level-$\alpha$ test,
$$
\frac1m\sum_{v\in V}P_{f_v}(\text{reject by }n)
\le\alpha+\frac{E_0|Q_n\cap V|}{m}\le\alpha+\frac{n}{2^d-1}.
$$
Thus **some** $v$ satisfies this ceiling for each $n$, with the trivial cap one.
A targeted first query can give power one at a specific vertex. Averaging cannot
give a simultaneous pointwise ceiling. Charge repeats too, even though they do
not increase $|Q_n|$.

For $0\le\epsilon<\Delta$ a single successful output under $f_v$ must equal $v$.
By the same coupling, $1-\delta\le P_0(v\in Q_\infty)+P_0(\hat v=v)$
for every $v$ under uniform success. Sum and use $\sum_v P_0(\hat v=v)\le1$ to get
$$
E_0 N_{\rm distinct}\ \ge\ (1-\delta)(2^d-1)-1 .
$$
For a negative right side use zero. At $\epsilon=\Delta$ always returning zero
suffices. A list of guesses or a probe revealing additional vertices changes the argument.

## Lemma 1. Lifetime strong FWER and power of the calibrated exponential mixture

The lifetime error bound applies to the implemented linear process as well as
to the exponential mixture below. The expected informative-visit bound assumes
the calibrated mixture, weights fixed at birth and continued access to complete
blocks. It gives no power guarantee for arbitrary linear bets (a zero bet never
grows), interrupted streams, a finite horizon or retrospectively chosen weights.
A positive access floor is needed for the stated conversion to rounds.

### Filtration and registration

At a stopping-time birth, freeze the oriented eligible tuples $W_h$, the coefficients
(including the tolerance), the law and the consequences of rejection. Include all
visible earlier results, proposals, jobs, failures, timing signals and predictable
design choices in $\mathcal F_{t-1}$. Distinguish two nulls.

* A **pointwise witness null** requires, for each eligible witness on its visits,
  $$
  E[Z_{w,t}\mid\mathcal F_{t-1},w_t=w]\le0,\qquad Z_{w,t}=a_w^\top Y_t-b_w .
  $$
  Arms and bets may be fixed conditional on the selected witness before observing
  the response. The intersection permits adaptive routing among those witnesses.
* A **population-average null** uses a predictable registered sampling law $Q_t$
  and requires
  $$
  E[Z_t\mid\mathcal F_{t-1},Q_t]\le0 .
  $$
  Integrate over the fresh context draw. Fix the bet and scale before that draw.
  Conditioning on its realization or betting only on selected contexts would
  generally require a stronger null. Sample the reference law or justify the
  conditional mean and range of a reweighted contrast for that law.

One sufficient implementation draws fresh streams independent of all earlier visible
data, with the block contents determined by the precommitted design and those streams.
Seal *all* components and any informative metadata. Release complete blocks in
registration order. Even for jobs dispatched earlier, conditional on all preceding
releases the next unrevealed stream still has its assigned law by independence. Thus
precommitted factors remain valid after enlarging the history by these releases.
A timing leak or a mate revealed before arm selection destroys this argument.
If a block cannot be completed, permanently halt releases from that position
onward. Merely skipping expensive trajectories can select on the sign.
Charge physical blocks, arms, trajectories and batches even on failure.

In the funded implementation a birth owns one persistent linear process.
The simulator adapter reserves each fresh seed together with all readers,
ordered witnesses, coefficients, eligible arms, bets and levels before recording
any arm. A scalar witness uses its own value and an ordered pair uses the first
value minus the second. Both subtract the contract tolerance. Release computes
every increment from the sealed block and commits the increments, wealth and
any dependent revocations together. Standalone arithmetic traces cannot change
this record. A separately funded single-witness marginal registered on the
same block can support its own scoped claim. It grants no new increment to a
later birth. This protocol assumes the adapter uses the declared streams and
the controller cannot read the underlying storage outside the release API.

### Validity

For $L>0$, $|Z|\le L$ and predictable $\lambda_t\in[0,1]$, the increment
$1+\lambda_t Z/L$ lies in $[0,2]$ and has conditional mean at most one under the
null. Start at one at birth, multiply only on subsequent eligible visits and use one
elsewhere. Taking iterated conditional expectations proves the nonnegative
supermartingale property in the global filtration. A factor zero is absorbing.
The linear-bet implementation keeps exact rational wealth and compares
$\alpha_h E_{h,t}$ to one directly. Summing rounded logarithms can otherwise
miss an exact crossing or declare a crossing at the next smaller representable level.
Shared blocks can update several preregistered marginals. For a fair common sign $Z$,
$E(1+Z)^2=2$, so multiplying the two dependent factors would already fail in one step.

**Informative failure.** Let every scheduled block have a latent full outcome
under the registered law, even if completion fails. Assume the conditional null
for that full draw given the history before either its outcome or failure is
revealed. Failure may then depend arbitrarily on the draw. A fair sign with a
unit bet illustrates the danger of retaining visible wealth on timeout. If
exactly $Z=-1$ times out, the displayed next wealth starting at one has mean
$(2+1)/2=1.5$. The displayed process need not be a supermartingale.

Couple to a proof process that uses the latent full increment **including**
the first failed block and then uses one forever. The indicator of no earlier
failure is predictable. Before failure the conditional mean of the full factor
is at most one, and thereafter the factor is one, so this process is a
nonnegative supermartingale. Every released wealth up to the failure agrees
with the coupled process at the corresponding time. Permanent abstention from
the failed position onward makes each reported crossing a crossing on that
latent path. Thus the stopping argument below applies to the coupled process
and bounds the visible crossing event. Retrying after a sign-dependent skip
would destroy this inclusion. Without a latent law one can instead multiply
by zero at failure and halt, provided the conditional mean of the resulting
factor is bounded by one under the specified observation model.

Assign a birth-measurable $\alpha_h>0$ with $\sum_h\alpha_h\le\alpha_F<1$
on **every path**. Zero allocation means no test. The $i$th harmonic allocation
$\alpha_F/[i(i+1)]$ telescopes to a partial sum $\alpha_F(1-1/(i+1))$.
Distinct binary prefix-free words $c_h$ get $\alpha_F2^{-|c_h|}$ because their
dyadic intervals are disjoint. Ordinary tree addresses including ancestors are
not prefix-free. Retirement, restart, relabeling and rollback never refund an allocation.

Given the birth record and a true frozen null, stop at the first crossing of
$1/\alpha_h$ or after $k$ further blocks. The stopped expectation is at most one
by summing conditional increments on predictable continuation events. Nonnegativity
bounds the conditional crossing probability by $\alpha_h$. Let $k\uparrow\infty$.
Truth at birth is determined by the fixed law and the birth record. Index births in
order, assigning zero to nonbirths. A countable union bound and monotone convergence give
$$
P(\text{ever reject a true null})
\le E\sum_h \mathbf 1_{\{H_h\text{ true at birth}\}}\alpha_h\le\alpha_F.
$$
This includes mixed truth configurations. A false parent can have arbitrarily large
evidence while a retained child is true. Transferring that wealth to the child would
give it an unbounded initial expectation. A rejection of an intersection also does
not identify a coordinate. Use fresh child evidence or an already funded simultaneous
event covering the selected claim. Noncrossing grants no deployment rights.
The target is the probability of **any** false rejection. An e-FDR procedure controls
an expected proportion and does not by itself supply that guarantee. No e-FDR
recycling assumption enters the proof.

### Exponential-mixture power, clipping and a finite boundary check

For a variable in $[a,b]$, the second derivative of the conditional log moment
generating function under exponential tilting is the tilted variance. It is at most
$(b-a)^2/4$ by comparison with squared distance to the midpoint. Integrating twice
from zero bounds the centered log moment generating function by
$\lambda^2(b-a)^2/8$. This also proves the conditional Hoeffding inequality used
below by iteration and exponential Markov optimization.

For the pointwise null, condition throughout this power calculation on the
birth record, so the allocated level and the positive weights $\pi_w$ summing
to one are fixed. For an unconditional bound, average the resulting right side
over that record. Mix witness-specific products.
At visits to $w$ multiply its component by
$\exp(\lambda Z-\lambda^2 L^2/2)$, using $\lambda=\Delta_w/L^2$ for a prespecified
$0<\Delta_w\le L$. The preceding bound and the null give mean factor at most one.
Idle components stay fixed, so the mixture is valid without independence across
witnesses. The implementation sums component exponents as exact rationals,
encloses the weighted exponentials with outward high-precision arithmetic and
refines the enclosure near one. Only a lower bound of at least one on
$\alpha_h E_{h,t}$ permits a rejection. The following power calculation
concerns exact crossings with continued access to complete blocks.
On a persistent alternative with conditional drift at least $\Delta_w$,
log growth per visit has conditional mean at least $g=\Delta_w^2/(2L^2)$
and is at most $\Delta_w/L$. Let $N_w$ be the first component crossing in log
space of $u=\log(1/(\alpha_h\pi_w))$. It suffices for mixture rejection.
Assume continued access until that crossing, or consider a continuation after earlier
mixture rejection. For $\sigma=N_w\wedge k$, summing over visits with predictable
indicators of continuation yields
$$
g E\sigma\le E\log E_{w,\sigma}\le u+\Delta_w/L .
$$
The upper bound holds even on noncrossing paths by truncation. Monotone convergence
now gives
$$
E N_w\le\frac{2L^2}{\Delta_w^2}
\left[\log\frac1{\alpha_h\pi_w}+\frac{\Delta_w}{L}\right].
$$
If the conditional probability of a visit before crossing is at least $q_w>0$,
the expected number of visits through round $T\wedge k$ is at least
$q_w E(T\wedge k)$ for crossing round $T$, by the same indicator argument.
It is at most $E N_w$. Let $k$ increase. With $q_w=0$ no round guarantee follows.
Gap tuning after seeing the data needs a new argument, for example a preweighted
scale mixture. A deadline can leave the claim unresolved.

For $Z=1-Y_B$, $Y_B=100$ with probability $0.01$ and zero otherwise, $EZ=0$
yet clipping to $[-2,2]$ gives $0.99-0.02=0.97$. For a registered conditional
$p$-moment bound $E|Z|^p\le C$, $p>1$, the increase in mean from clipping at $T>0$
is at most $E[|Z|\mathbf1_{\{|Z|>T\}}]\le C/T^{p-1}$. Subtract a valid bias
allowance and increase the range accordingly, or explicitly change the estimand.

For a small exact boundary experiment, use two tests of opposite orientations on
seven common fair signs with unit bets and harmonic levels $0.025$ and $0.05/6$.
The first crosses on six initial pluses, the second on seven initial minuses.
The root probability is $3/128$, counting a crossing even after later ruin. For
$n$ independent roots the one-sided $95\%$ Clopper–Pearson upper endpoint after
$k<n$ failures solves $P_p(\mathrm{Bin}(n,p)\le k)=0.05$ and equals one at $k=n$.
Inverting the lower tail gives undercoverage at most $0.05$ by monotonicity.
The fixture enumerates all sign strings and checks the independent-root binomial
calculation separately. For a hypothetical independent panel with $k=3,n=128$
the outward-rounded endpoint is $0.05945880939140506$. Exhaustive paths are not an i.i.d. sample.
For a general one-sided tail $\alpha$ retain $1-\alpha$ exactly before numerical
inversion. For $k<n$ a conservative endpoint $u$ must satisfy
$P_u(\mathrm{Bin}(n,u)\le k)\le\alpha$. Evaluate the shorter binomial tail
exactly at the proposed binary64 rational and its predecessor, bracketing
and bisecting if needed. For $k=n-1$ this reduces to
$u^n\ge 1-\alpha$, giving $2^{-60/128}$ before outward rounding at
$n=128,\ \alpha=1-2^{-60}$.

## Theorem 1. Finite-exposure minimax risk

### Experiment and statement

Let $\mathcal S\subset\{-1,1\}^M$ have $K\ge2$ patterns at pairwise Hamming distance
at least $\eta M$, $0<\eta\le1$. The parameter lies within integer distance
$0\le r<\eta M/4$ of some $s\in\mathcal S$. That prototype is unique by the
triangle inequality. A paid query selects **one** context $j$ and returns just
$Y\in[-1,1]$ with conditional mean $\Delta\theta_j$ given the past and the choice,
$0<\Delta\le1/2$. This contrast is cost of action $-1$ less cost of $+1$.
Allow randomized adaptive policies with finite expected sample size $N$, terminal
sign vector $a$ and no subsequent feedback. Each block costs $c>0$. Total exposure
$H\ge0$ is equally weighted in expectation conditional on the decisions. Assume
known $c,H,\Delta,r$. Put $x=H\Delta^3/c$ and $y=xr/M^2$.

In units of $c/\Delta^2$, the worst-case risk optimized over policies satisfies
$$
R_r^*=\inf_{\rm policies}\sup_{\theta,\rm laws}
\left\{\Delta^2 E N+\frac{x}{M}E d_H(a,\theta)\right\}
\asymp_\eta \min\{x,\log K+\log(1+x)\}+M\log(1+y).
$$
Indeed one wrong sign costs $H\Delta/M$ before scaling. The oracle model omits
library construction and enumeration costs. The theorem allows decision errors.
When $x=0$, take no samples and the risk is exactly zero.

### Lower bound tools

Restrict to fresh binary $Y$ with $P(Y=1\mid j)=(1+\Delta\theta_j)/2$.
Direct summation gives the same KL divergence in either direction on a changed sign,
$$
D=\Delta\log\frac{1+\Delta}{1-\Delta}=\kappa\Delta^2,\qquad
\kappa=2\int_0^1\frac{dt}{1-\Delta^2 t^2}\in[2,2\log 3].
$$
The integrand is increasing in $\Delta$ and the upper endpoint is attained at $1/2$.
For a stopped transcript, randomization, actions, stopping and output use the same
kernels at a given history. Only observation likelihoods remain in the ratio.
Their log increments have absolute value at most $\log 3$, so finite $E_\theta N$
allows exchanging sum and expectation, including the predictable indicator that the
next sample is taken. Consequently
$$
{\rm KL}(P_\theta\Vert P_{\theta'})
=D\sum_{j:\theta_j\ne\theta'_j} E_\theta N_j .
$$

For any event $A$, $P(A)+Q(A^c)\ge1-\mathrm{TV}(P,Q)$.
With densities $p,q$ relative to their sum, the affinity $h=\int\sqrt{pq}$
satisfies $h\ge\exp(-{\rm KL}(P\Vert Q)/2)$ by Jensen under $P$.
Cauchy–Schwarz on $(\sqrt p-\sqrt q)(\sqrt p+\sqrt q)$ yields
$\mathrm{TV}\le\sqrt{1-h^2}$. Thus the testing error sum is at least
$h^2/2\ge e^{-{\rm KL}}/2$ (Bretagnolle–Huber).
We will use the elementary inequality
$$
\log(1+t)\le u+\log(1+t e^{-u})\le u+t e^{-u},\qquad u,t\ge0 .
$$
It follows by multiplying the middle logarithm's argument by $e^u$.

### Pattern price

Restrict first to the clean library and put $z=\Delta^2\sup_s E_sN$. Worst risk
is at least $z$. Decode by the nearest prototype to $a$, breaking ties deterministically.
On every decoding error the triangle inequality gives $d_H(a,s)\ge\eta M/2$.

For a uniform prototype $S$ and transcript $T$, mutual information is the average
KL to the mixture. Convexity of $-\log$ bounds it by average pairwise KL, hence
$I(S;T)\le\kappa z$. If $p_e$ is the decoding error probability, splitting the
conditional entropy according to the binary error indicator gives
$H(S\mid T)\le\log2+p_e\log(K-1)$. Indeed success identifies $S$, and failure
leaves at most $K-1$ candidates. Since $H(S)=\log K$, this proves the Fano bound
$p_e\ge1-(\kappa z+\log2)/\log K$. For $K\ge4$, either
$z\ge\log K/(4\kappa)$ or $p_e\ge1/4$ and average deployment loss is at least
$\eta x/8$. This gives a constant times $\min(x,\log K)$.

For **every** $K\ge2$, decode among two prototypes. The preceding testing bound
gives average error at least $e^{-\kappa z}/4$ and worst risk at least
$\max\{z,\eta x e^{-\kappa z}/8\}$. Hence $\log(1+x)$ is at most
$(\kappa+8/\eta)$ times that risk by the elementary inequality. For $K=2,3$ this
alone suffices. When $x\le1$, $\log(1+x)\ge x/2$ by integration. When $x\ge1$,
$\log K\le(\log3/\log2)\log(1+x)$. For $K\ge4$ use
$\min(x,\log K+\log(1+x))\le\min(x,\log K)+\log(1+x)$ and take the larger
of the two lower bounds. This avoids assuming that sampling and deployment maxima
occur on the same prototype.

### Exception price

For $r=0$ this term vanishes. Otherwise reveal a single fixed prototype for free.
Partition $rm$ coordinates into $r$ groups of size $m=\lfloor M/r\rfloor$.
Leave the remainder unchanged. Independently in each group choose no flip with
probability $1/2$, or one uniformly random flip with probability $1/2$.
The support lies inside the class, including for $r=1$ when $m=M$.

Fix other groups and call the no-flip and flip-$i$ laws $P_0,P_i$ in group $g$.
Write $e_i$ for a mismatch with the original sign at $i$. For $N_g=\sum_{i\in g}N_i$,
the prior mean mistakes in this group, conditional on the others, are at least
$$
\frac1{2m}\sum_{i\in g}\{P_0(e_i)+P_i(e_i^c)\}
\ge \frac1{4m}\sum_{i\in g} e^{-D E_0N_i}
\ge \tfrac14 e^{-D E_0N_g/m}.
$$
The clean term actually has weight $1/2$ per error and was reduced to $1/(2m)$.
On flip paths all other errors were dropped. Apply Jensen again over the other
groups and a uniformly selected group. Under the joint prior,
$\sum_g E[N_g\mid g\text{ clean}]=2\sum_g E[N_g\mathbf1_{\{g\text{ clean}\}}]\le2 E N$.
Since $\lfloor M/r\rfloor\ge M/(2r)$, expected mistakes are at least
$(r/4)\exp(-4D E N/M)$. Now $z=\Delta^2 E N$ is a **prior average**.
The Bayes risk lower bounds the worst risk and is at least
$$
z+\frac{xr}{4M}e^{-4\kappa z/M}
=\frac{M}{4\kappa}\big[u+\kappa y e^{-u}\big],\qquad u=4\kappa z/M .
$$
Its bracket is minimized at $u=0$ for $\kappa y\le1$ and at $\log(\kappa y)$
otherwise, by the derivative $1-\kappa y e^{-u}$. In either case it is at least
$\log(1+y)$ by the elementary inequality. For one policy the maximum of the
two class lower bounds dominates half their sum. Taking the infimum proves necessity.

### Upper bound, fitting and the inspection threshold

No sampling costs at most $x$. It suffices for $x\le1$. Otherwise consider independent
uniform context draws and maximize $\sum_t s_{j_t}Y_t$. For any rival $s'$ the
half-score difference $(s_j-s'_j)Y/2$ lies in $[-1,1]$. Conditional on the past
**before** drawing $j$, its mean is at least
$\Delta(d_H(s,s')-2r)/M\ge\eta\Delta/2$ since each flipped disagreement can
reverse one contribution. By the conditional Hoeffding bound above, the rival ties
or wins with probability at most $\exp(-n\eta^2\Delta^2/8)$. Thus
$$
n=\left\lceil\frac{8\log((K-1)(1+x))}{\eta^2\Delta^2}\right\rceil
$$
suffices for fit error $\le1/(1+x)$ by a union bound. The rounding cost is at
most $\Delta^2\le1/4$ and is absorbed by $\log K$. With two opposite prototypes
the score aligned to the first, oriented toward the true prototype, has mean at
least $\Delta(1-2r/M)$. The sharper sufficient count is
$\lceil2\log(1+x)/[\Delta^2(1-2r/M)^2]\rceil$.

For $y\le1$ keep the fit. Correct decoding leaves loss at most $xr/M=My$,
bounded by $2M\log(1+y)$. Incorrect decoding contributes at most
$x/(1+x)\le\log(1+x)$ by integration. This includes equality $y=1$ and all
$r=0$ cases without division by $r$. A threshold at one is sufficient for the
rate. Exact finite-cost indifference can occur elsewhere.

### Upper bound, fresh asymmetric inspection for $y>1$

Here $r\ge1$, $x>M^2/r$ and $0<a_0=M/(2x)=r/(2My)\le b_0=1/(2y)<1/2$.
Conditional on the fit $\hat s$, start fresh products at one. Use subsequent
observations whose stated conditional means hold given the entire history,
including the fit. Higher moments can depend on that history. Run at each $j$
$$
E_j^-=\prod(1-\Delta\hat s_jY),\qquad E_j^+=\prod(1+\Delta\hat s_jY).
$$
Use the first crossing of $1/a_0$ by the minus product to flip and of $1/b_0$
by the plus product to keep. Both cannot cross together since their product
is $\prod(1-\Delta^2Y^2)\le1$. Under a correct fitted sign the minus factor
has conditional mean $1-\Delta^2$, and under an incorrect sign the plus factor
has that mean. The crossing bound from Lemma 1 gives conditional error probabilities
at most $a_0$ and $b_0$, respectively.
The solver represents each supplied binary float by its exact rational value,
forms both levels by exact division, and multiplies the scaled products
$a_0 E_j^-$ and $b_0 E_j^+$ exactly. Equality with one counts as a crossing.
The logarithms in the cost analysis play no role in these stopping decisions.

For the correct direction put $U=\theta_jY$. Then $E[U\mid\mathrm{past}]=\Delta$.
Since $1-\Delta>0$, concavity gives the pointwise chord
$$
\log(1+\Delta U)\ge
\tfrac{1+U}{2}\log(1+\Delta)+\tfrac{1-U}{2}\log(1-\Delta).
$$
The expected right side is $g(\Delta)$ with $U$ replaced by $\Delta$,
the binary KL to a fair coin. Direct differentiation gives $g(0)=g'(0)=0$ and
$g''(d)=1/(1-d^2)\ge1$, so $g(\Delta)\ge\Delta^2/2$ throughout $(0,1/2]$.
The log overshoot is at most $\log(1+\Delta)$. Up to the earlier crossing or a
deterministic cap $k$, expected log wealth in the correct direction is at least
$\Delta^2 E(T\wedge k)/2$ by predictable continuation and at most the corresponding
log boundary plus this overshoot, even if the wrong product crosses first.
Letting $k$ increase proves finite expected stopping and the scaled cost bounds
$$
B=2[\log(1/b_0)+\log(1+\Delta)],\qquad
A=2[\log(1/a_0)+\log(1+\Delta)]\ge B
$$
for correct and incorrect fitted signs respectively.

On fit success, scaled inspection costs at most $MB+r(A-B)\le MB+rA$ and
expected terminal loss is at most $(x/M)(Ma_0+rb_0)=M$.
On failure, use $MA+x$, weighted by at most $1/(1+x)$. Here
$A=B+2\log(M/r)$, $B\le2\log(3y)=O(\log(1+y))$, and
$r\log(M/r)\le M/e$ since $-t\log t$ peaks at $t=e^{-1}$ on $(0,1]$.
Also $M/(1+x)\le r$ for $y>1$, so even the failure term fits the rate.
These bounds include the single-flip case. In all regions choose the cheaper
of the proved bound and $x$ before sampling. For nonnegative $P,E$ and $C\ge1$,
$\min(x,C(P+E))\le C(\min(x,P)+E)$, which completes the upper bound.

For strong control of false changes in this sweep, replace $a_0$ by
$\min(M/(2x),\alpha_F/M)$ for an available $\alpha_F\in(0,1)$.
Conditional on **any** fit, a union bound over its correct entries gives at most
$\alpha_F$. Only $A$ increases, by $2[\log(M^2/(2x\alpha_F))]_+$.
The extra bound is at most $2(r+M/(1+x))\log(M/\alpha_F)$ in the inspection
region. For fixed level and $r\log(M/\alpha_F)=O(M)$ this is absorbed.
Do not assert absorption for arbitrary dense $r$ or vanishing levels. Split funds
with any other structural tests. Missed exceptions and erroneous fits left in
place remain possible.

## Proposition 3. DirectBinaryMinimax and exact local minimax risk

Use Theorem 1's scalar experiment, loss and integrability condition. Define
$\ell=\log((1+\Delta)/(1-\Delta))$ so that $\kappa=\ell/\Delta$.
On the full sign cube the minimax risk, even allowing adaptive allocation
and pooled decisions, equals
$$
V_{\rm loc}=\min_{h\in\mathbb Z_{\ge0}}
\left[M\Delta h\tanh(\ell h/2)+\frac{x}{1+e^{\ell h}}\right].
$$
On a restricted class admitting a prior with fair marginal signs, this is the
minimax risk among **genuinely coordinatewise** policies. Each coordinate's
sample count and action must be functions only of its own sequential data,
public inputs and exogenous randomness. Allocation, order, time, termination
and budget depletion cannot convey information from other coordinates.
Two opposite prototypes with a common fixed exception mask admit such a prior
by choosing the prototype uniformly. This restricted-class lower bound leaves
open the performance of unrestricted pooling.

**Lower bound.** In the binary submodel put the independent fair prior on the
full cube. Write $S_j=\sum_{t:j_t=j}Y_t$ at termination and $H_j=|S_j|$.
Given the transcript, the likelihood factors by coordinate because the
strategy's randomization, selection, stopping and action kernels cancel as in
Theorem 1. The posterior odds for plus at $j$ are $e^{\ell S_j}$. Thus the
conditional error is at least $1/(1+e^{\ell H_j})$ and the posterior mean
of $\theta_j$ is $\tanh(\ell S_j/2)$. Summing the true-oriented conditional
means on predictable sampling events, then conditioning on the transcript, gives
$$
\Delta E N_j=E[\theta_j S_j]=E[H_j\tanh(\ell H_j/2)] .
$$
Bounded increments and finite expected counts justify this summation. Hence the
Bayes risk dominates the average over $j$ of the expected objective in the
displayed minimum evaluated at $H_j$. Each $H_j$ is a nonnegative integer,
so this average is at least $V_{\rm loc}$. For a genuinely local policy under
the restricted prior, apply the same argument separately to each **local**
transcript. The marginal prior is fair and each local likelihood uses only
that sign. The risks add even when the signs are dependent.

**Attainment.** For $h>0$ stop each walk on first reaching absolute sum $h$
and report its sign. Truncating its length at $k$ gives
$\Delta E(N_j\wedge k)\le h$ by the stopped-sum calculation, so the exit has
finite mean. Unit steps give $H_j=h$ exactly and the decision minimizes posterior
error. Sign symmetry makes the attained risk the same at every vector. At $h=0$
return independent fair signs without sampling. For any admitted bounded law,
privately generate $Z\in\{-1,1\}$ with $P(Z=1\mid Y)=(1+Y)/2$, using $Z=Y$
at the endpoints. Conditional on the past and $j$ the plus probability is
$(1+\Delta\theta_j)/2$ by iteration. Discard $Y$ and use only $Z$ in the walk.
This reproduces the binary law at one paid block per step. Minimizing over $h$
proves both equalities.

**Exact enumeration.** At $\Delta=1/5$ use $t=(2/3)^h$ and evaluate
$[M\Delta h(1-t)+xt]/(1+t)$ by rational arithmetic starting at zero. Retain
only strict improvements, breaking ties toward smaller $h$. The first term
$M\Delta h(1-t)/(1+t)$ increases to infinity, so once it reaches the incumbent
all remaining integers are excluded. For $x=M^3$ this gives

| $M$ | minimizing $h$ | exact $V_{\rm loc}$ | rounded $V_{\rm loc}$ |
|---:|---:|---:|---:|
| 16 | 15 | $32855696/575267$ | 57.113820 |
| 32 | 19 | $792235550752/5813928775$ | 136.265094 |
| 64 | 22 | $764248992128/2414250301$ | 316.557480 |
| 128 | 26 | $1832558716031232/2541932937193$ | 720.931182 |

**Finite counterexample for frozen v1.** Take $M=64$, $x=64^3$, opposite
prototypes, $r=1$, $\alpha_F=1/20$, and deterministic $Y=\theta_j/5$.
The protected v1 plan fits with 665 blocks and inspects all coordinates.
The favorable factor is $26/25$ and the opposing factor is $24/25$.
For a correct fitted entry the first crossing takes
$\lceil\log128/\log(26/25)\rceil=124$ visits, and for a wrong one
$\lceil\log8192/\log(26/25)\rceil=230$. A clean world always fits correctly,
hence costs $(665+64\cdot124)/25=344.04$ for 8,601 blocks. A one-flip path
with correct fit takes $665+63\cdot124+230=8{,}707$ blocks and costs $348.28$.
Both inspections finish without terminal errors. Already the clean loss gives
a worst-case lower bound $344.04>316.56>V_{\rm loc}$ for v1. This finite
comparison is compatible with its rate in Theorem 1.

## Theorem 1B. TwoStageGapTilt with known-gap exponential inspection

Keep Theorem 1's assumptions, fit count and fresh observations. For $y\le1$
retain its policy. For $y>1$ define the change and keep levels
$$
a=\min\{r/x,\alpha_F/M\},\qquad b=1/(2y).
$$
Here $a\le b$ because $2r^2/M^2<1$. Given the fit, write
$U_i=\hat s_jY_i$ on successive fresh visits to coordinate $j$. Change at
the first crossing of $1/a$ by $\exp(-\ell\sum_i U_i)$ or keep at the first
crossing of $1/b$ by $\exp(\ell\sum_i U_i)$, whichever comes first. Their
product is one, excluding simultaneous crossings. For a rational oriented
sum $m/d\ge0$ and level $q$, crossing is equivalent to
$((1+\Delta)/(1-\Delta))^m q^d\ge1$. Equality counts, including for half steps.
The implementation encloses the log threshold by directed division of
outward logarithm bounds. For ambiguous sums it compares rational powers
or refines the bounds after excluding equality. Indeed for coprime $m,d$
an equality of powers forces the reduced base numerator to be a $d$th
power and the reduced target numerator to be an $m$th power, by prime
factorization. Their bit lengths bound the exponents at any possible tie.

Under the opposite-sign null $E[U_i\mid\mathcal F_{i-1}]\le-\Delta$,
convexity on $[-1,1]$ bounds $e^{\ell u}$ above by its chord
$\cosh\ell+u\sinh\ell$. Therefore
$$
E[e^{\ell U_i}\mid\mathcal F_{i-1}]
\le\cosh\ell-\Delta\sinh\ell
=\tfrac12[(1-\Delta)e^\ell+(1+\Delta)e^{-\ell}]=1.
$$
Apply the same argument to $-U_i$ for the reverse null. Thus the conditional
probability of a false change is at most $a$ per correct entry and that of a
miss is at most $b$ per incorrect entry. The union bound gives false-change
probability at most $Ma\le\alpha_F$ even given a bad fit.

The log process oriented to truth has conditional drift
$\ell\Delta=\kappa\Delta^2$ and overshoot at most $\ell$. If $T$ is the
earlier crossing and $q$ is the level for the true direction, its expected log
value at $T\wedge k$ equals $\ell\Delta E(T\wedge k)$ and is bounded above
by $\log(1/q)+\ell$ even when the wrong direction exits first. Monotone
convergence proves finite expected length and bounds scaled cost per incorrect
and correct entry respectively by
$$
A_{\exp}=\frac{\log(1/a)+\ell}{\kappa},\qquad
B_{\exp}=\frac{\log(1/b)+\ell}{\kappa}.
$$
On fit success at most $r$ entries are wrong, giving inspection cost at most
$MB_{\exp}+rA_{\exp}$ and terminal loss at most $(x/M)(Ma+rb)$ in expectation.
Fit failure has probability at most $1/(1+x)$ and costs at most
$MA_{\exp}+x$ in conditional expectation since $A_{\exp}\ge B_{\exp}$.
Including the fit gives the staged bound
$$
U_{\rm tilt}=\Delta^2 n+MB_{\exp}+rA_{\exp}
+\frac{MA_{\exp}}{1+x}+\frac{x}{M}(Ma+rb)+\frac{x}{1+x}.
$$
Before paying for fitting, use the first prototype without sampling if this
bound is at least $x$. The solver and certificate use the same rational
enclosure of the two log thresholds and of $U_{\rm tilt}$. If the enclosure
straddles $x$, multiplying $U_{\rm tilt}-x$ by $\ell$ and exponentiating
reduces equality to a product of rational bases with rational powers equaling
one. Cancel common integer factors with opposite exponents to decide equality.
In the absence of equality, refine the enclosure until the sign is determined.
Forced inspection and fit-only forks are auxiliary
comparisons outside this choice rule.

With two opposite prototypes, $r=1$, $\Delta=1/5$, $\alpha_F=1/20$ and
$x=M^3$, $a=1/x$, $b=1/(2M)$. Substitution gives these six-decimal displays.

| $M$ | fit blocks | $U_{\rm tilt}$ | $V_{\rm loc}$ |
|---:|---:|---:|---:|
| 16 | 544 | 66.631567 | 57.113820 |
| 32 | 592 | 119.058940 | 136.265094 |
| 64 | 665 | 232.928000 | 316.557480 |
| 128 | 752 | 479.168310 | 720.931182 |

The inequalities $119.058940<136.265094$, $232.928000<316.557480$ and
$479.168310<720.931182$ persist before rounding. Thus the protected policy
strictly improves worst-case risk over the entire local class at these three
sizes.

**Pre-evaluation analytical negative calibration at $M=16$.** For the registered
TwoStageGapTilt policy at $x=16^3$, $r=1$, the binary one-flip model below
gives $R_{\rm tilt,1}=60.1965081285>V_{\rm loc}=57.1138201913$ (rounded).
In particular, $n=544$, $a=1/4096$ and $b=1/32$ give integer exit barriers
$(u,l)=(9,21)$ for a correct entry and $(21,9)$ for a wrong one. Conditioning
on a correct fit sets $m=1$ in the risk formula below and still gives
$60.1940727142>57.1138201913$. The unconditional risk averages over admissible
worlds and therefore lower-bounds the policy's worst-case risk. This proves
that the registered tilt policy has worst-case risk strictly above the local
minimax value at $M=16$. The post-evaluation corollary below settles the
existence question for a different fit allocation. The registered campaign
is unchanged.

**Scope.** The known gap is essential. A fair sign under the mean-null
$E[U]\le0$ gives expected factor $\cosh\ell>1$, and by continuity the
violation persists for binary means just below zero. A bounded DES contrast
alone cannot justify this test. It requires independent verification of the
conditional gap assumptions.

### Checking both inspections under binary observations

With equally likely opposite prototypes and $k$ actual flips, each uniform
fit draw agrees with the true prototype with probability
$p_f=[1+\Delta(1-2k/M)]/2$. For $F\sim\mathrm{Bin}(n,p_f)$ the fit error
is $f=P(2F<n)+P(2F=n)/2$, since the first row wins ties. The expected
number of mismatches entering inspection is $m=(1-f)k+f(M-k)$. Index the
conditional mean visits and wrong-exit probabilities by $c$ for a correct
fit entry and $w$ for a wrong one. Fresh binary observations give risk
$$
\Delta^2[n+(M-m)E T_c+m E T_w]
+\frac{x}{M}[(M-m)e_c+m e_w].
$$

Orient the binary steps to truth. For exponential evidence let $u,-l$ be
the integer exit barriers, using the smallest positive integer power of
$e^\ell$ reaching the reciprocal of each level. The upper level is $b$
for a correct entry and $a$ for a wrong one, with the lower levels reversed.
For $t=(1-\Delta)/(1+\Delta)$ and oriented walk $S$, the martingale
$t^{S_{i\wedge T}}$ is bounded by $t^{-l}$. At exit,
$1=(1-e)t^u+e t^{-l}$. The stopped sum gives $\Delta E T=E S_T$, hence
$$
e=\frac{t^l-t^{u+l}}{1-t^{u+l}},\qquad
E T=\frac{u(1-e)-le}{\Delta}.
$$

For linear v1 start survivor mass one at $(i,d)=(0,0)$, indexing visits and
truth-favorable steps. Send fractions $(1+\Delta)/2$ and $(1-\Delta)/2$ to
$(i+1,d+1)$ and $(i+1,d)$. At each new state remove both kinds of first exits
using products $(1+\Delta)^d(1-\Delta)^{i-d}$ and the same with $d,i-d$
interchanged. The surviving counts form a contiguous interval. Only its two
new extremes can cross because every interior state can be reached by a
decreasing step for each respective product. The integer recursion therefore
updates path counts by Pascal's rule and checks just the two edges, with
all path probabilities sharing a denominator at a given time.
Sum wrong exits for $e$ and survival probabilities
$S_i=P(T>i)$ for $E T$. After processing exits through $L$, with visits
summed for $0\le i<L$, the error remainder is at most $S_L$. On survival
the true log wealth is at least $L\log(1-\Delta)$. Restarting the truncated
drift argument of Theorem 1 there gives a visit remainder at most
$$
S_L\,\frac{\log(1/q)+\log(1+\Delta)-L\log(1-\Delta)}{\Delta^2/2},
$$
where $q$ is the true-direction level. Weight both remainders in the risk
formula and continue until the combined scaled uncertainty is below $10^{-5}$.
For the $M=64$ row, tilt has barriers $(u,l)=(12,31)$ for a correct entry
and $(31,12)$ for a wrong one. The table uses a tighter v1 remainder below
$10^{-12}$ to verify the displayed digits. The scaled expectations are rounded
separately. These are model calculations independent of the fixed-seed checks.

| Policy | Actual flips | Sampling cost | Terminal loss | Total risk |
|---|---:|---:|---:|---:|
| Frozen v1 | 0 | 654.187421 | $2.98\times10^{-7}$ | 654.187421 |
| Frozen v1 | 1 | 662.446368 | 0.001341 | 662.447709 |
| TwoStageGapTilt | 0 | 180.198123 | 0.904568 | 181.102691 |
| TwoStageGapTilt | 1 | 183.931900 | 32.459872 | 216.391773 |

### Post-evaluation analytical sensitivity to the pooled grid

Take the same binary anchors, with equally likely opposite prototypes,
$r=1$, $\Delta=1/5$ and $x=M^3$. Consider the registered
PooledPlusLocalOverride candidate that uses the entire fit, enables
overrides and sets the upper and lower multipliers to $2$ and $1/2$.
Its coordinate scores reuse the observations that selected the prototype.
The following calculation keeps that dependence.

Fix $k\in\{0,1\}$ actual flips. Tag a coordinate with exception indicator
$z$ in a stratum of positive size. Among the $n$ uniformly routed fit
observations let $V$ count visits to this coordinate and $A$ count their
truth-aligned signs. Let $B$ count votes for the true **prototype** from
the remaining visits. Conditional on $V$, the two groups of draws are
independent, with
$$
V\sim{\rm Bin}(n,1/M),\quad A\mid V\sim{\rm Bin}(V,3/5),\quad
B\mid V\sim{\rm Bin}\left(n-V,\frac35-\frac{k-z}{5(M-1)}\right).
$$
The prototype wins precisely when $B+(1-z)A+z(V-A)>n/2$, with ties
awarded to the first library row. Averaging over the two orientations gives
half the tie mass to each. The fitted entry is correct on a prototype win
for $z=0$ and on a loss for $z=1$.

The binary retention and override barriers are the least positive integers
$h$ with $\ell h\ge\max\{1/4,c\log(1+x/M)\}$ for the respective
multipliers $c=1/2,2$. In truth orientation take $(u,l)$ in that order
for a correct entry and exchange them for an incorrect entry. Clip
$S=2A-V$ to $s\in[-l,u]$ so an initial crossing costs zero further visits.
Starting the preceding martingale at $(2/3)^s$ and the walk at $s$ gives
$$
e(s)=\frac{(2/3)^{s+l}-(2/3)^{u+l}}{1-(2/3)^{u+l}},\qquad
E[T\mid s,u,l]=\frac{u-(u+l)e(s)-s}{\Delta}.
$$
For each $z$ average $\Delta^2 E[T\mid s,u,l]+(x/M)e(s)$ over the
finite joint law above, including the orientation. Weight these terms by
$M-k$ for $z=0$ and $k$ for $z=1$, and add $\Delta^2 n$ once. Linearity
of expectation suffices even though different sites share a fit.

| $M$ | $n$ | Retain, override | Pooled clean | Pooled one flip | Pooled average | Tilt clean | Tilt one flip | Tilt average |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 544 | 7, 28 | 29.541 | 42.979 | 36.260 | 51.341 | 60.197 | 55.769 |
| 32 | 592 | 9, 35 | 59.092 | 89.311 | 74.202 | 94.929 | 109.656 | 102.293 |
| 64 | 665 | 11, 42 | 140.862 | 194.242 | 167.552 | 181.103 | 216.392 | 198.747 |
| 128 | 752 | 12, 48 | 307.208 | 440.592 | 373.900 | 389.436 | 449.918 | 419.677 |

The fixed pooled candidate has lower scaled risk in all eight conditional
comparisons. The averages weight the two strata equally before rounding.
Theorem 1B's conditional false-change proof uses fresh evidence and does
not cover this reuse. The calculation leaves the development selections
and the four preregistered contrasts intact.

### Corollary to Theorem 1B. Shortened fit at $M=16$

For $x=4096$, $r=1$ and $\Delta=1/5$ with two opposite prototypes,
use 272 fit blocks in place of 544, then inspect on fresh observations
with the same retention and change barriers $9,21$. For bounded
observations use Proposition 3's private binary randomization throughout.
For every admissible history the resulting signs have the binary
conditional probabilities used above.

The worst tie orientation places the true prototype second. For
$k\in\{0,1\}$ this gives fit error and expected mismatches
$$
q_k=P\!\left\{{\rm Bin}\left(272,\frac35-\frac{k}{80}\right)\le136\right\},
\qquad m_k=k+(16-2k)q_k .
$$
Indeed a wrong entry costs more than a correct entry in the fresh Wald
formula, and $16-2k>0$, so risk increases with the fit error. Substituting
$n=272$ and $m=m_k$ gives worst-orientation risks $40.536066$ for a
clean world and $49.584535$ for one flip. The larger is strictly below
$V_{\rm loc}=57.113820$ even before rounding. Conditional on any fit,
the probability of any false change is at most
$16(2/3)^{21}=0.00320777\ldots<0.05$ by the exponential martingale and
a union bound. This establishes existence at $M=16$ while giving up the
original conservative fit-failure bound. The calculation integrates fit
failure directly and leaves the frozen policy unchanged.

## Proposition 3B. Non-termination cliff of fixed-bet linear e-processes vs. universal termination of exponential gap-tilt under gap overestimation

Fix the true signs and condition on the fit. Let $U_i=\hat s_jY_i$ be fresh i.i.d. signs of mean
$\mu$, let $0<\Delta<1$, and stop when either $E_t^\pm=\prod_{i\le t}(1\pm\Delta U_i)$
reaches its fixed barrier, both barriers exceeding $1+\Delta$ as in v1.
With $\ell=\log((1+\Delta)/(1-\Delta))$, the two log drifts are
$$
g_\pm=\tfrac12[\log(1-\Delta^2)\pm\mu\ell].
$$
Thus both are negative exactly when
$|\mu|<\Delta_{\rm crit}=-\log(1-\Delta^2)/\ell$.
In that region the stopping time is infinite with positive probability.
Above the threshold it has finite mean. Exponential inspection in
TwoStageGapTilt has finite mean for **every** true gap $\Delta_j>0$.

**Proof.** The drift formula follows by weighting the two log factors by
$(1\pm\mu)/2$. Below the threshold the strong law sends both unstopped
products to zero almost surely. To rule out a compulsory early exit, start
with $m$ successive pairs $(+1,-1)$. This event has positive probability.
Neither product crosses, and both end at $(1-\Delta^2)^m$. On the independent
remaining tape the maximum of the two product suprema started at one is
finite almost surely. For some finite $m$ it is below $(1-\Delta^2)^{-m}$
with positive probability. On the intersection neither barrier is ever hit.
Positive cost per visit then gives infinite expected cost and risk.

For either rule let $T$ be the first exit and suppose the favorable log
increment has conditional mean $g>0$ and upper bound $c$. If its log
barrier is $h$, predictable continuation gives $g E(T\wedge k)\le h+c$
even on a wrong exit. Above the linear threshold take $g=\max(g_+,g_-)$
and $c=\log(1+\Delta)$. For exponential inspection the favorable increment
is $\ell\theta_jY_i$. It suffices that $|Y_i|\le1$ and
$E[\theta_jY_i\mid\mathcal F_{i-1}]=\Delta_j>0$, giving $g=\ell\Delta_j$
and $c=\ell$. Monotone convergence proves finite mean and almost sure
termination. The fit and number of coordinates are finite. This argument
supplies no exact-gap error guarantee under misspecification.
The linear drift threshold assumes unit-amplitude binary signs and the
uncapped two-barrier rule. The equality case $|\mu|=\Delta_{\rm crit}$
is outside this proposition.

**Weak-site calibration for P5-113.** Conditional on a correct fit in the
clean unequal-gap cell, each weak site has $\mu=1/20$ and Tilt still uses
the nominal $1/5$ barriers $+12,-31$. Substituting the true walk ratio
$(1-\mu)/(1+\mu)=19/21$ gives
$$
e=\frac{(19/21)^{31}-(19/21)^{43}}{1-(19/21)^{43}}
=0.031843369\ldots,\qquad
1-(1-e)^{32}=0.644974151\ldots .
$$
The second expression is the probability of at least one false change
among the 32 independent weak-site inspections, approximately **64.50%**.
Finite expected termination therefore coexists with a large loss of
error protection. A bounded inventory contrast alone does not justify
using exact-gap Tilt in Study 2.

## Theorem 2. Adaptation has a price

Use the **same** strategy, including its initial information and randomization law,
on both classes. Let $R_0$ upper bound worst clean scaled risk and $R_1$ be worst
scaled risk with exactly one exception. Fix any clean prototype $s$ and change
coordinate $j$ only to obtain $s^{(j)}$. On the binary submodel the event
$a_j\ne s_j$ gives
$$
P_s(a_j\ne s_j)+P_{s^{(j)}}(a_j=s_j)\ge \tfrac12 e^{-D E_sN_j}.
$$
The left summands are exactly clean and flipped error probabilities at $j$.
Average over $j$. Jensen lower bounds the right side by
$\tfrac12 e^{-D E_sN/M}\ge\tfrac12 e^{-\kappa R_0/M}$.
For $x>0$ the average clean error is at most $R_0/x$.
The maximum flipped risk dominates $x/M$ times the average flipped coordinate
error, so
$$
R_1\ge\frac{x}{M}\left[\tfrac12 e^{-\kappa R_0/M}-R_0/x\right]_+ .
$$
Use the zero bound at $x=0$. For fixed $K,\eta$ and $x=M^3$, a clean risk
$O(\log M)$ forces the bracket to tend to $1/2$. Thus some single flip costs
$\Omega(M^2)$, whereas knowing the bound $r=1$ allows $O_\eta(M\log M)$ over
both classes. The strategy achieving the latter need not achieve the clean rate.

For a compulsory decision vector correct with probability at least $1-\delta$
in every world, $0<\delta<1/2$, the event $a_j=s_j$ has probabilities
$p\ge1-\delta$ and $q\le\delta$ in that order. Splitting the transcript
likelihood by the event gives binary KL plus two nonnegative conditional KLs.
For $p>q$ the derivatives of binary KL are
$\log(p(1-q)/(q(1-p)))>0$ in $p$ and $(q-p)/(q(1-q))<0$ in $q$.
Thus $D E_sN_j\ge\mathrm{kl}(1-\delta,\delta)
=(1-2\delta)\log((1-\delta)/\delta)$, including endpoint cases by limits.
Summing gives
$$
E_sN\ge M\,\mathrm{kl}(1-\delta,\delta)/D .
$$
At $\delta=0$ a finite expected count is impossible for these overlapping laws.
At $1/2$ this bound is zero. Correctness conditional on issuing a certificate
would require a separate issuance probability bound.

### Reproducible finite separation

Use two opposite prototypes, $x=M^3$, $\Delta=0.20$, $\alpha_F=\delta=0.05$.
For $r=0,1$ use the sharper opposite-pattern counts $n_r$ from Theorem 1.
Set $C=\Delta^2 n_0+x/(1+x)$ and round **upward** to cents for $R_0$.
For the one-flip policy, $y=M$ and the protected sweep gives
$$
U=\Delta^2 n_1+MB+A+MA/(1+x)+(x/M)(Ma_0+b_0)+x/(1+x).
$$
The lower column uses the rounded clean budget. The uniform column is an
expected number of blocks, all other risk columns are scaled. Entries are displayed
to six decimals. Computations use unrounded thresholds.

| $M$ | $n_0$ | $n_1$ | $C$ | $R_0$ | one-flip lower | $U$ | uniform lower |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 416 | 544 | 17.639756 | 17.64 | 12.590762 | 168.389036 | 522.855364 |
| 32 | 520 | 592 | 21.799969 | 21.80 | 127.983361 | 350.146195 | 1045.710727 |
| 64 | 624 | 665 | 25.959996 | 25.96 | 899.495651 | 754.387988 | 2091.421454 |
| 128 | 728 | 752 | 30.120000 | 30.12 | 5083.788449 | 1646.480094 | 4182.842908 |

At $M=64$, $a_0=1/8192$, $b_0=1/128$ and $x=262144$. The inequalities
$C\le25.96$, lower $>899.49$, $U<754.39$ hold before display rounding.
The first two rows give no strict separation by these bounds.
The certificates module also exercises the actual stopping policy on four paired
fixed-seed paths per case with $Y=\pm v$ and
$P(Y=v\mid j)=(1+\Delta\theta_j/v)/2$. The clean and one-flip mean scaled
losses are $380.91,384.37$ for $v=0.5$ and $646.53,655.68$ for $v=1$.
No terminal mistakes occurred in this small unit check. It cannot estimate rare
losses reliably or establish a worst-case guarantee.

## Corollary 2.1. A sharper price of adaptation

Under Theorem 2 take $x>0$ and $z=R_0/x\le1/2$. Draw a uniform coordinate
$J$ hidden from the policy. Let $P,Q$ be the laws of $(J,T)$ for the clean
prototype $s$ and the prototype flipped at $J$, respectively, with $T$ the
full transcript including the terminal vector. Conditioning on $J$ and using
the stopped KL identity of Theorem 1 gives
$$
{\rm KL}(P\Vert Q)=\frac{D}{M}\sum_j E_s N_j\le\kappa R_0/M .
$$
Let $p=P(a_J\ne s_J)$ and $q=Q(a_J=s_J)$. Data processing through the
indicator of $a_J\ne s_J$ gives, with binary entropy $h_2$ in nats,
$$
\frac{\kappa R_0}{M}\ge\operatorname{kl}(p,1-q)
=-h_2(p)-p\log(1-q)-(1-p)\log q
\ge-h_2(p)-(1-p)\log q .
$$
Take endpoint values by continuity. Clean terminal loss gives $p\le z$.
As $h_2$ increases on $[0,1/2]$ and $1-p\ge1-z>0$, we obtain
$$
R_1\ge\frac{x}{M}q\ge\frac{x}{M}
\exp\left[-\frac{\kappa R_0/M+h_2(z)}{1-z}\right].
$$
The first inequality keeps just the flipped-coordinate loss and averages over
the flip location. For $R_0=O(\log M)$ and $x=M^3$ the exponential tends
to one. Using the same upward-rounded clean caps as Theorem 2 gives

| $M$ | $R_0$ | sharper one-flip lower bound, rounded |
|---:|---:|---:|
| 16 | 17.64 | 26.377339 |
| 32 | 21.80 | 255.673527 |
| 64 | 25.96 | 1797.835310 |
| 128 | 30.12 | 10166.203517 |

At $M=32,64,128$ these lower bounds exceed the respective protected tilt
upper bounds. The clean cap constrains the policy in the corollary. The
protected policy is free to spend more in clean worlds.

## Theorem 3A. Information in coupled experiments

Suppose a finite menu of experiments $u$ returns a fresh **joint** law
$P_\theta^u$ conditional on the choice and history at cost $c_u>0$.
Assume finite directed KLs and finite expected total sample size. Include every
visible signal in the joint law. The strategy and initial information are common
across worlds. Let every alternative considered have a required correct answer
disjoint from those at $\theta$, with uniform correctness $1-\delta$ as above.
Applying the stopped chain rule to the event of a correct answer at $\theta$
gives, for each such $\theta'$,
$$
\sum_u E_\theta N_u\,{\rm KL}(P_\theta^u\Vert P_{\theta'}^u)
\ge\mathrm{kl}(1-\delta,\delta).
$$
Indeed finite KL gives integrable log likelihood under the first law since the
negative part integrates to at most $1/e$ by $-t\log t\le1/e$ on $[0,1]$.
The finite menu therefore gives a uniform absolute first moment for each fixed
alternative, justifying the stopped sum. Informative initial data would add their
directed KL to the left. Overlapping acceptable decision sets need their own
separating event.

The vector of expected counts is feasible. The expected cost at $\theta$
is therefore bounded below by the optimum
$$
\min_{n_u\ge0}\sum_u c_u n_u\quad\text{subject to}\quad
\sum_u n_u\,{\rm KL}(P_\theta^u\Vert P_{\theta'}^u)
\ge\mathrm{kl}(1-\delta,\delta)\quad\text{for all such }\theta'.
$$
Counts are real expectations. The numerical LP handles finite alternative lists
with rows indexed by alternatives, using the negated inequalities for linprog.
A zero row makes correctness infeasible. In general a feasible allocation alone
does not supply a stopping rule.

For a numerical lower certificate let $D$ be this joint KL matrix and $y$ the
nonnegative part of the numerical multipliers in the original units. Set
$$
s=\max\left(1,\max_u \frac{\sum_j D_{ju}y_j}{c_u}\right),\qquad
\widetilde y=y/s.
$$
Exact rational arithmetic on the supplied coefficients gives
$D^\top\widetilde y\le c$ componentwise. Weak duality therefore certifies
$\mathrm{kl}(1-\delta,\delta)\sum_j\widetilde y_j$ as a lower bound.
For its reported value, divide $(1-\delta)/\delta$ downward, take the
predecessor of the correctly rounded decimal logarithm and multiply by
$1-2\delta$ and the multiplier sum exactly. Round the final binary display
downward. The primal estimate and absolute numerical gap are diagnostics.
The guarantee concerns the supplied matrix and costs. For a physical
experiment, use **upper** bounds on directed KL coefficients, **lower** bounds
on costs and a **lower** bound on the required binary KL target. These choices
relax the primal constraints and decrease its objective for each allocation,
so a dual lower bound remains valid. Underestimating a KL can inflate the
claimed cost. Justify all input bounds separately.

**Positive example.** Take the full sign cube with $M=32$, $\Delta=0.2$,
$\delta=0.05$. A single binary coordinate costs one. One joint experiment
observes all coordinates independently at price $p=1.5$. Consequently a change
of $k$ signs has joint KL $kD$ and the one-flip constraints imply every multiple
flip constraint. Write $t=\mathrm{kl}(1-\delta,\delta)/D$. Singles alone cost
at least $Mt=1045.710727\ldots$. With $v$ joint probes in expectation the LP
reduces to minimizing $pv+M[t-v]_+$ on $v\ge0$. Since $0<p<M$, the solution
is $v=t$, cost $pt=49.017690\ldots$. For a **constructive** comparison,
$\lceil2\log(M/\delta)/\Delta^2\rceil=324$ joint draws and sign-of-sum
decisions give family error at most $M\exp(-324\Delta^2/2)\le\delta$.
Their cost $486$ is strictly below the singles-only lower bound.

Asymptotic matching here is restricted to this binary product-law menu with
fixed $(M,\Delta,p)$, $0<p<M$, as $\delta\downarrow0$. The general coupled
LP gives only a necessary information bound. Use joint draws until each
coordinate's log likelihood ratio for plus versus minus has first left
$(-b,b)$, $b=\log(M/\delta)$.
Freeze each sign on its own exit. Under each true sign the likelihood ratio
favoring the wrong sign is a mean-one martingale. Crossing and union bounds
give error at most $\delta$. The log ratio oriented to the truth has i.i.d.
increments $\pm\ell$, $\ell=\log((1+\Delta)/(1-\Delta))$, with mean $D$.
For $n\ge (1+\varepsilon)b/D$, failure to finish implies some oriented sum
at $n$ is below $b$ (continue streams hypothetically). Its probability is at most
$M\exp[-n(D\varepsilon/(1+\varepsilon))^2/(2\ell^2)]$ by Hoeffding.
Summing this geometric tail bounds expected time by
$\lceil(1+\varepsilon)b/D\rceil+o(1)$. Since $b/\mathrm{kl}(1-\delta,\delta)\to1$,
letting $\varepsilon\downarrow0$ after taking the limit gives cost ratio one to
the joint LP.

**Negative example.** Observe only the factual cost vector $(U,2U)$ for a fair
bit $U$ in both worlds. The components have correlation one and expected total
cost $1.5$. The unobserved alternative policy costs one or two respectively,
with opposite signed gaps $-0.5,+0.5$. No number of factual blocks distinguishes
the worlds. Their joint KL is zero and the LP is infeasible. Marginal KLs may be
added only under a justified factorization. A shared diagnostic must be priced
and equally available to all controls.

## Theorem 3B. Guarded localization with a paid presence signal

A finite list of guards alone gives no speedup. Even a single guard containing
every context permits an arbitrary hidden flip. Here is a sufficient experiment
that specifies the extra information, resolution and cost of misalignment.

### Public guards and rights

Let $\mathcal H_{\rm cov}$ contain $G=G_{\rm cov}\ge1$ ordered, disjoint,
nonempty cells defined by public covariates, each of size at most $s_{\max}$.
Retain Theorem 1's coordinate sparsity bound $d_H(\theta,s)\le r$ relative
to the true prototype $s$ throughout, including under misalignment. Write
$U=\bigcup_{g=1}^G C_g$. Alignment means
$\{j:\theta_j\ne s_j\}\subseteq U$. Disjointness and coordinate sparsity then
give at most $r$ occupied cells. With full coverage $U=[M]$, alignment is
automatic and outside misalignment cannot be tested. An outside-fallback
experiment requires partial coverage and a valid test on $[M]\setminus U$.
Allow paid queries of a cell, a union in its balanced binary partition tree,
a singleton within a cell, and the entire outside set if nonempty. Given a fitted
pattern and queried set, a fresh $[-1,1]$ diagnostic has conditional mean at
least $\gamma>0$ if **any** fitted sign there is wrong, and at most $-\gamma$
otherwise. This must hold even for a bad fit or an outside exception. Assume
known $\gamma\le1$ and price $c$ per diagnostic block. This paid presence oracle
is a strong diagnostic assumption. A diluted average over a
large group generally fails this assumption. If the signal floor decreases with
group size, the cost below must use the actual floor. Without a validated
diagnostic or outside check, use Theorem 1 directly.

### Algorithm and proof

Decide whether to sample **before** paying for the fit. Consider localization
after fitting only when the sampling plan is cheaper than no sampling and
$y>1$. Define
$$
d_G=\lceil\log_2 G\rceil,\quad Q=2+2r d_G+r s_{\max},\quad
\rho=1/(1+x),\qquad n_g=\left\lceil 2\log(Q/\rho)/\gamma^2\right\rceil .
$$
With a false-patch budget replace $\rho$ by $\min(\rho,\alpha_F/2)$ before
computing $n_g$ and reserve the other half for fallback. Attempt only when
$\Delta^2 Q n_g\le M\log(1+y)$. Otherwise use the original sweep with its full
level. In either case retain Theorem 1's no-inspection branch for $y\le1$.

Call a set positive when its $n_g$ fresh draws sum to more than zero.
Check the outside set first. A positive result triggers fresh ordinary inspection.
Otherwise query the root of the guard tree. Recurse into both children of each
positive internal node, pruning negative subtrees. In a positive leaf check each
member individually (a singleton needs no repeat). Flip exactly the identified
members. A positive subtree with no identified member, more than $r$ proposed
flips, or a request beyond the $Q$-test cap triggers a fresh full sweep, discarding
every tentative flip. All diagnostic work stays charged.

Cell occupancy alone cannot replace coordinate sparsity. For $M=64,r=1$
and one cell $\{0,1\}$ with both coordinates flipped, a correct fit and truthful
diagnostics yield one occupied cell but two proposed flips. This exceeds the
coordinate cap and forces the full sweep. For opposite prototypes, $x=64^3$,
$\Delta=0.2$, $\alpha_F=0.05$ and deterministic $Y=\Delta\theta_j$, that
sweep takes $2\cdot230+62\cdot124=8{,}148$ visits. Such an instance lies
outside the theorem's class.

Conditional on each requested test and its history, the sign error probability is
at most $\exp(-n_g\gamma^2/2)\le\rho/Q$ by the conditional Hoeffding bound,
including a tie in the unfavorable direction. A union bound over positions gives
probability at most $\rho$ of any error given the fit. With correct decoding and
correct tests an outside exception triggers fallback. Otherwise at most $r$
positive nodes occur at each depth since cells are disjoint. The root and outside
test cost at most two tests, children at most $2rd_G$, and terminal checks at
most $r s_{\max}$. Thus the cap suffices, every aligned flip is found, and no
correct sign is changed. Even under a bad fit, correct tests either find the
actual mismatches or force fallback. The chance of a false change by localization
is therefore at most $\rho$ given the fit. Conditional validity of a **fresh**
fallback sweep proves the optional combined false-change bound $\alpha_F$.

For an aligned, correctly fitted instance the diagnostic cost is at most
$\Delta^2 Q n_g$ in scaled units. A test error may incur an additional
$MA+x$ in conditional expected cost by Theorem 1. The same bound applies
after a fit error, using $A$ for the reserved fallback level if applicable.
The aligned total expected risk when attempting is therefore at most
$$
\Delta^2 n+\Delta^2 Q n_g +(\rho+1/(1+x))(MA+x).
$$
The search uses $O(1+r\log G+r s_{\max})$ **group tests**, hence
$O(r\log(2G))$ for bounded cells and $r\ge1$. Each costs
$\lceil2\log(Q/\rho)/\gamma^2\rceil$ blocks. This explicitly prices confidence
and handles $G=1$. A single large guard requires paying for its interior or
additional within-guard search rights.

On misalignment, conditional on a correct fit, any fallback has expected
inspection and terminal cost at most $MB+rA+M$, even after the adaptive
diagnostics. Acceptance with any test error adds at most $\rho x$ in expectation.
Charge the cap, plus at most $(MA+x)/(1+x)$ for a wrong fit. As $\rho x\le1$,
the inspection and residual loss remain $O(M\log(1+y))$ with the same optional
FWER surcharge as in Theorem 1 (using half the level changes $A$ by at most
$2\log2$). This safety statement depends on **valid signals under misalignment**.
No claim is made for an arbitrary unobservable failure of that assumption.

## Proposition 2. Budgeted protection against negative transfer

Fix an isolated direct reference $D$ with available budget $B_0-b$, where
$0\le b\le B_0$. At decision $t$ let $d_t$ be conditional mean excess unit
loss over that reference. Count a nonswitch as zero. Let simultaneous upper
bounds $U_t$ cover all considered differences, including adaptive choices, with
probability at least $1-\beta$. Require nonnegative predictable exposures $h_t$
with $\sum h_t\le H$ pathwise, a unit upper bound $d_t\le B$ with $B\ge0$,
and pathwise excess nondeployment spend $S\le\tau$. Measure $S$ against the
nondeployment spend of the benchmark used for the final comparison, including
proposal, simulation, delay, validation and reference maintenance costs once.
The code accepts a nonnegative upper bound on this excess. Admit switches only if
$\sum_{\rm switched} h_t[U_t]_+\le\Gamma$ for $\Gamma\ge0$.

On coverage the cumulative conditional excess is at most $\Gamma$ by termwise
comparison. On failure it is at most $BH$. Taking expectations gives
$$
E[S+\textstyle\sum h_td_t]\le\tau+\Gamma+\beta BH.
$$
This controls expected loss, without a pathwise realized-noise guarantee.
If $V_D(B')$ is expected deployment loss of the isolated solver funded at $B'$,
comparison with the fully funded solver adds the displacement
$$
V_D(B_0-b)-V_D(B_0).
$$
This is an identity by adding and subtracting the reduced-budget reference.
One may conservatively use its positive part or a justified upper bound. If $S$
was instead computed relative to reduced-budget spend, also add the reduced-minus-full
nondeployment spending difference before comparing with the fully funded method. A small
diagnostic cap alone leaves a possible loss of order $BH$.

### Operational conditions

* G1 keeps measures of points, eligible oriented tuples and downstream exposures
  frozen at the root. A tuple requires every endpoint and retained eligibility.
  Check all three thresholds and preserve protected strata. Repeatedly taking
  $90\%$ of the parent would otherwise allow $0.9^{20}<0.122$ of the root.
* G2 freezes the complete patch-plus-fallback policy and the original reference
  law. For independent fresh paired differences in $[-L,L]$, fixed stratum
  counts $n_j>0$, weights $p_j$ and $k$ protected strata, the weighted
  sample mean has two-sided radius
  $L\sqrt{2\log(2(k+1)/\alpha)\sum_j p_j^2/n_j}$.
  Apply the log moment bound of Lemma 1 to independent terms with coefficients
  $p_j/n_j$, optimize the exponential tail and union bound both tails and
  all $k+1$ claims. For each protected stratum use its own unit weight.
  Require every upper endpoint below or equal to the margin. Missing data or
  intervals straddling the margin cannot establish safety. Repeated proposals require
  fresh tests with their own levels or simultaneous coverage.
  The validation ledger spends its separate level at design registration
  and reserves all paired receipt IDs by stratum before collection. A complete
  panel is consumed once. A failed envelope check invalidates the panel permanently.
  The implementation rounds the confidence radius outward, applying the exact
  loss scale last to preserve small positive differences.
  **Do not deploy selectively on the strength of a portfolio-average G2
  certificate.** For two equally weighted contexts with excess losses $-1,+0.5$ the
  portfolio excess is $-0.25$, yet switching only in the second context
  incurs $+0.5$ there. Deploy the entire validated policy under its registered
  exposure law or obtain simultaneous context-specific bounds covering the
  actual selection procedure. If actions affect subsequent states or exposure,
  validate complete policy trajectories.
* G3 records all births and dispatches permanently. Count width across lifetime
  births at each depth, reserve capacity and charge computation for residual
  models, and account separately for fallback. Rollback removes staged structure
  only. A known zero exposure warrants no dispatch. Forecast-based admission
  carries a forecast label and supplies no deterministic future-exposure guarantee.
  Screening checks G1 against the frozen root. A provisional candidate fixes the
  patch and fallback. Publication requires a matching G2 certificate. Deployment
  additionally requires a recorded transition to decision certification.
  Falsification or retirement removes the published structure and revokes descendants.

For these gates and the signed gaps below, binary floating-point inputs mean
their exact binary rational values. Supply decimal or rational inputs for exact
base-ten quantities. Near-unit reference measures are normalized once by their
exact total before freezing. All threshold comparisons use the resulting rational
weights without a coverage tolerance.

## Lemma 2. Assumption-independent conditional reuse

Suppose an event of probability at least $1-\xi$ places all primitive means in
$C_t$ simultaneously over times and affected contexts without relying on any
revocable rule. Primitive laws must remain invariant. For a feasible incumbent
$a$ and a finite updated feasible set $A'_j$, require
$$
\min_{b\in A'_j\setminus\{a\}}\inf_{\vartheta\in C_t}
[\mu'_j(b;\vartheta)-\mu'_j(a;\vartheta)]>0.
$$
First check that $C_t$ is nonempty and internally consistent. An empty or
inconsistent primitive confidence region, including a box with any lower
endpoint above its upper endpoint, requires abstention or an integrity error.
Verify updated feasibility and the primitive-to-cost mappings for all actions
under consideration. With these checks satisfied, an empty **rival set** has
infimum $+\infty$. For infinite sets use an infimum over rivals as well.
On the simultaneous event, substitution
of the true primitive vector proves strict superiority to **each** rival, even
after data-dependent selection. This is a simultaneous implication. It gives
no generic conditional coverage probability given selection. A missing new rival,
a model-dependent region after its assumptions fail, or a changed primitive law
breaks the implication. An implicit action set needs a certified separation oracle,
otherwise qualify the result by the shortlist. On a global refit recheck all
potentially affected decisions, including those outside a syntactic guard, unless
a valid dependency bound excludes them.

For a box and linear costs, choose each lower endpoint for a nonnegative gap
coefficient and upper endpoint for a negative one to attain the infimum. Reverse
choices for the supremum. For the gap of rival minus incumbent with primitive
intervals $[2.9,3.1]$ and $[-4,-2]$, a public weight $w\in[0,1]$ gives
$[2.9(1-w)-4w,\ 3.1(1-w)-2w]$. In a two-action problem a strictly negative
upper endpoint certifies the rival. Equality at either endpoint requires abstention.

| $w$ | lower | upper | decision using the existing region |
|---:|---:|---:|---|
| 0.2 | 1.52 | 2.08 | retain |
| 0.5 | -0.55 | 0.55 | unresolved |
| 0.8 | -2.62 | -0.98 | switch |

The two definitive cases require zero new blocks. Flat signed recomputation
can attain exactly the same conclusions. A sufficient unsigned margin check is
strict positivity after subtracting a valid absolute change bound. Identical
traces confer no scheduling or indexing credit. Report measured overhead
separately and withhold factorial attribution when an intervention never operates.

Finally, if an unobserved current state is an independent fair sign, any action
measurable before its reveal has conditional mismatch probability $1/2$ even
given the entire past and private randomization. Unit mismatch loss yields
expected regret $T/2$ against an informed zero-loss oracle by iterated expectation.
This obstruction concerns changes outside the stationary model of Theorem 1.

## Lemma 3. Bounded centered costs for the frozen lost-sales DES

Fix a network and the operating law in the [Phase 0 observability
report](PHASE0_DES_OBSERVABILITY_REPORT.md#operating-law-and-checks). Use
the same exogenous demand path in the keep and change arms. Write $D_{it}$
for store demand, $F^a_{it}$ for fulfilled units under action $a$, $p_i$ for
the unit shortage penalty and $p_{\max}=\max_i p_i$. Over the **measured**
periods define
$$
B_0(\omega)=\sum_{t,i}p_iD_{it}(\omega),\qquad C'_a=C_a-B_0(\omega).
$$
Lost sales cost $p_i(D_{it}-F^a_{it})$ and terminal credit is zero. Writing
$K_a$ for all nonshortage charges gives the pathwise identities
$$
C'_a=K_a-\sum_{t,i}p_i F^a_{it},\qquad
D_j^{\rm obs}=C_{\rm keep}-C_{\rm change}
=C'_{\rm keep}-C'_{\rm change}.
$$
This cancels unbounded Poisson demand exactly even with common demand shocks.
Compute the centered cost directly in each measured period from unit counts
and rates. Subtracting two large floating-point totals can change its sign.

Let $I_0$ bound total initial stock with empty pipelines, $c_{\rm sup}$ the
daily normal supply cap and $\bar e_i$ the daily emergency capacity at store $i$.
A common bound on externally introduced units in either arm is
$S=I_0+(w+h)(c_{\rm sup}+\sum_i\bar e_i)$, counting emergency capacity
even if unused. Include all $w=14$ warm-up days and $h=56$ measured days,
or $w=2$ and $h=8$ on the shorter control. Disruptions only reduce
the regular cap. A physical unit can be sold at most once, so the sales
credit is at most $p_{\max}S$. Under FEFO and age tracking through transit
a unit with shelf life $L$ incurs at most $L$ holding charges of $0.35$,
one expiry charge of $2.65$, one regular shipment charge of $0.25$ and one
emergency charge of $7$. Summing these separate maxima is conservative even
when the charges are mutually exclusive. Since $K_a\ge0$, this proves
$$
-p_{\max}S\le C'_a\le(0.35L+2.65+0.25+7)S .
$$

For a public sign $s_j$ with $+1$ recommending change, its adverse mean
contrast less one percent of expected incumbent cost is
$$
-s_j E[D_j^{\rm obs}]-0.01 E[C_{\rm keep}]
=E[-s_j D_j^{\rm obs}-0.01 C'_{\rm keep}]-0.01 b_0.
$$
If $[l,u]$ is the centered-cost interval, the absolute value of the random
contrast inside the expectation is at most $u-l+0.01\max(|l|,|u|)$, and
$b_0=E[B_0]=h\sum_i p_i\lambda_i$ is known from the marginal demand
means $\lambda_i$. In centered accounting v1, financial rates use exact
rational inputs or the shortest round-trip decimal of each floating price.
Each $\lambda_i$ is the exact sum of the binary64 private and shared
Poisson parameters actually passed to the generator. Thus $C'_a+b_0$
is unbiased for expected operating cost. Materiality uses a bounded
contrast and a fixed offset without estimating a noisy denominator.
The envelope establishes neither a common gap nor a sparse exception count.
Backlogging, different terminal credits or changed supply and transit rules
require a new analysis.

## Lemma 3A. Arm-specific tightened finite-horizon inventory bounds

Assume the frozen lost-sales law with zero terminal credit, empty initial
pipelines, $h=56$ measured periods, warm-up $w\ge L$, shelf life $L\le12$,
and every regular retail lead at least one full intervening period. The
argument works for any positive even $h$ under these conditions. Use
Lemma 3 alone on the eight-period control, whose warm-up is too short.

Fix an arm $a$. Write $T_i$ for its retail target, $\theta_i$ for its
emergency threshold and $e_i=\min(\theta_i,\bar e_i)$ for its maximum
rush quantity. Set both $\theta_i$ and $e_i$ to zero if rush is unavailable.
Let $c_N$ be normal supplier capacity, $c_D=\lfloor 0.35c_N\rfloor$
the frozen disrupted capacity with exact decimal flooring, and
$c_{\rm out}$ the outbound DC capacity. Define
$$
E=\sum_i e_i,\qquad m=\max(c_N,c_D+E),\qquad A=(L+h-1)m .
$$
Then $-R_a\le C'_a\le U_a$ with
$$
R_a=\min\left\{p_{\max}A,\frac h2\sum_i p_i(T_i+\theta_i+e_i)\right\},
\qquad
U_a=0.35hLm+2.65A+0.25h c_{\rm out}+7hE .
$$

**Proof.** Rush is available only during disruption, so at most $m$
units enter externally at any close. At the first measured opening every
initial unit has been sold or has expired. All lots age even in transit
and retain their age on transfer. Each measured opening therefore contains
at most $Lm$ units across stock and pipelines. At most $hLm$ holding
charges accrue. Only the first $h-1$ measured closes can introduce units
that sell or expire before the end, bounding each of sales and spoilage by
$A$. All $h$ closes, including the last, can incur transport and rush
charges on at most $c_{\rm out}$ and $E$ units per close respectively.
This proves the charge bound and the first sales-credit bound. The same
unit bounds allow other nonnegative rates by replacing each coefficient
with the corresponding rate and using the configured disrupted capacity.

The regular retail pipeline starts empty. Adding at most the positive
shortfall to $T_i$ keeps that pipeline at most $T_i$. Without rush, the
post-order position cannot exceed the larger of its old value and $T_i$.
With rush, on-hand rises at most to $\theta_i$ while regular shipments
remain in transit. Thus opening position is at most $T_i+\theta_i$ by
induction from the frozen initial positions. Even if initial stock exceeds
this bound, the first regular replenishment or rush restores it, and absent
either event the initial stock ages out before measurement. Over two
consecutive demand periods, a regular dispatch at the first close cannot
arrive in time for the second demand. Only first-close rush can serve
additional demand beyond the first opening position. Summing the resulting
bound $T_i+\theta_i+e_i$ over disjoint pairs gives the second sales-credit
bound. Nonnegativity of charges and credits completes the proof.

Intersect each arm's interval with Lemma 3 and write the resulting endpoints
as $[-R_a,U_a]$. For keep $k$ and change $c$, positive $D$ favors change.
The paired contrast and materiality intervals follow by signed arithmetic,
including the constant offset, with $s=+1$ for a change recommendation and
$s=-1$ for keep.
$$
\begin{aligned}
D=C'_k-C'_c &\in [-R_k-U_c,U_k+R_c],\\
Z_s&=(-s-0.01)C'_k+sC'_c-0.01 b_0,\\
Z_{+1}&\in[-1.01U_k-R_c,\ 1.01R_k+U_c]-0.01b_0,\\
Z_{-1}&\in[-0.99R_k-U_c,\ 0.99U_k+R_c]-0.01b_0 .
\end{aligned}
$$
These outer bounds require no independence between arms. A support
violation calls for stopping and investigating the implementation.

## Lemma 3B. Support-based power ceiling

Condition on a locked fit and use a fresh local tape of i.i.d. observations
in $[-B,U]$ with $B>0$. Let $\tau$ be the rejection time of a sequential
test with ever-rejection probability at most $\alpha$ under every i.i.d.
law on this support with nonpositive mean. Under any alternative $P$ with
mean $g>0$, for every integer $n\ge0$,
$$
P_g(\tau\le n)\le\min\{1,\alpha(1+g/B)^n\}.
$$

**Proof.** Set $Q=\frac{B}{B+g}P+\frac{g}{B+g}\delta_{-B}$, an admissible mean-zero null.
Under $Q$ all first $n$ draws come from the $P$ component with probability $(1+g/B)^{-n}$.
Hence $\alpha\ge Q(\tau\le n)\ge(1+g/B)^{-n}P_g(\tau\le n)$.
Rearrange and cap the bound at one.

This argument may fail for procedures using extra informative observations
or a narrower proved null class. For a development planning example, the
archived buffer pilot on **dev_network_12** gives
$\widehat g=121.93125-0.01(2534.8625)=96.582625$ for $s=+1$.
At $\alpha=0.05/32$ and $n=512$ paid inspection blocks, the original
and tightened negative support magnitudes for $Z_{+1}$ are approximately
$68{,}464.46$ and $15{,}734.81$, giving ceilings of **0.32%** and
**3.59%**. These plug-in calculations concern a planning signal only.
They establish neither the true gap nor power on confirmation networks.

## Corollary 3B.1. Pointwise sharpness of the support-based power ceiling

Under the setting of Lemma 3B, fix $0 < g \le U$, an integer horizon $n \ge 1$, and a level $\alpha \in (0, 1]$. Among all randomized tests valid at level $\alpha$ under every i.i.d. distribution supported on $[-B, U]$ with nonpositive mean, the maximum attainable rejection probability by time $n$ over alternatives supported on $[-B, U]$ with mean $g$ is exactly
$$
\min\{1,\, \alpha (1 + g/B)^n\}.
$$

**Proof.** Lemma 3B gives the upper bound. For attainability, let $Q$ be any distribution on $[-B, U]$ with $\mathbb{E}_Q[Z] \le 0$. Then
$$
0 \ge \mathbb{E}_Q[Z] \ge g\,Q(Z \ge g) - B\,[1 - Q(Z \ge g)] = (B+g)\,Q(Z \ge g) - B,
$$
so $Q(Z \ge g) \le B/(B+g) = (1+g/B)^{-1}$. Consider the randomized test that waits until observation $n$ and rejects if and only if $Z_1 \ge g, \dots, Z_n \ge g$ and an independent Bernoulli($\rho$) draw equals $1$, where $\rho = \min\{1, \alpha(1+g/B)^n\}$. Under any admissible i.i.d. null $Q$, the rejection probability is $\rho\,Q(Z \ge g)^n \le \rho(1+g/B)^{-n} \le \alpha$. Under the degenerate alternative $P = \delta_g$, all $n$ observations equal $g$ almost surely, so the rejection probability equals $\rho$. $\square$

This establishes pointwise sharpness at each prespecified $(g, n, \alpha)$ over the distribution-free support-bounded experiment. The achieving test depends on $(g, n)$ and uses the extremal point mass $\delta_g$; the corollary does not assert simultaneous optimality across unknown signals or nondegenerate simulation laws.

## Corollary 3B.2. Economic necessity under support-bounded local certification

Condition on a locked fit and let $Z_1, Z_2, \dots \in [-B, U]$ ($B > 0$) be a fresh i.i.d. local materiality stream with positive mean $g = \mathbb{E}_P[Z_1] > 0$, independent of post-decision deployment outcomes conditional on the selected action. Let $\tau$ be a stopping time with respect to the local filtration $\{\mathcal{F}_t\}_{t \ge 0}$, let $N \ge \tau$ denote total paid local paired observations (accommodating complete-batch dispatch), and let $A \in \mathcal{F}_\tau$ be a certified switch event satisfying $Q(A) \le \alpha$ for every i.i.d. law $Q$ on $[-B, U]$ with nonpositive mean. Writing $p = P(A)$, we have
$$
\mathbb{E}_P[N] \ge \frac{p\,[\log(p/\alpha)]_+}{\log(1 + g/B)}.
$$
Moreover, let $F_H > 0$ be the equivalent deployment exposure multiplier, $d = -s\mathbb{E}[D]$ the expected raw operating gain per measured window from reversing the fallback action, and $c_j > 0$ the charge per paid paired observation. For any certified switching power $p > \alpha$, strictly positive expected incremental economic value relative to retaining the locked fallback action ($p F_H d - c_j \mathbb{E}_P[N] > 0$) requires
$$
F_H d > c_j\,\frac{\log(p/\alpha)}{\log(1 + g/B)}.
$$

**Proof.** If $p \le \alpha$, the expected sample bound is $0 \le \mathbb{E}_P[N]$. Assume $p > \alpha$ and define the admissible mean-zero null $Q = \frac{B}{B+g}P + \frac{g}{B+g}\delta_{-B}$. Decompose $A = \bigsqcup_{t=0}^{\infty} E_t$ with $E_t = A \cap \{\tau = t\} \in \mathcal{F}_t$. For each $t \ge 0$, the event that the first $t$ draws from $Q$ all come from the $P$-component and fall in $E_t$ has $Q$-probability $(1+g/B)^{-t}P(E_t)$. Summing over $t \ge 0$ and using $N \ge \tau$ gives
$$
\alpha \ge Q(A) = \sum_{t=0}^{\infty} Q(E_t) \ge \sum_{t=0}^{\infty} (1+g/B)^{-t} P(E_t) = \mathbb{E}_P\!\left[\mathbf{1}_A (1+g/B)^{-\tau}\right] \ge \mathbb{E}_P\!\left[\mathbf{1}_A (1+g/B)^{-N}\right].
$$
Dividing by $p > 0$ and applying Jensen's inequality to the convex map $u \mapsto \exp(-u\log(1+g/B))$ under $P(\cdot \mid A)$ yields
$$
\frac{\alpha}{p} \ge \mathbb{E}_P\!\left[\exp\!\big(-N\log(1+g/B)\big) \mid A\right] \ge \exp\!\big(-\log(1+g/B)\,\mathbb{E}_P[N \mid A]\big).
$$
Taking logarithms and using $\mathbb{E}_P[N] \ge p\,\mathbb{E}_P[N \mid A]$ establishes $\mathbb{E}_P[N] \ge p\log(p/\alpha)/\log(1+g/B)$. Substituting this lower bound into $p F_H d - c_j \mathbb{E}_P[N] > 0$ and dividing by $p > 0$ yields the economic necessity inequality. $\square$

Notice that raw operating gain $d$ and excess materiality $g$ play distinct roles: a stricter materiality threshold reduces $g$ without raising $d$, tightening the required exposure-to-price ratio. The corollary applies to fresh post-fit local certification over the broad bounded mean-null class; it does not directly govern unscreened, unconditionally funded fit-reuse procedures.
