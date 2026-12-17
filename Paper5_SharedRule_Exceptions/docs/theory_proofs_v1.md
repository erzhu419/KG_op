# The price of finding exceptions to shared decision rules

## Phase 0 proof audit, version 1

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

## Lemma 1. Lifetime strong FWER and power conditional on access

### Filtration and registration

At a stopping-time birth, freeze the oriented eligible tuples $W_h$, the coefficients
(including the tolerance), the law and the consequences of rejection. The test concerns
the intersection, over eligible $w$, of
$$
E[Z_{w,t}\mid\mathcal F_{t-1},\text{design}_t]\le0,\qquad
Z_{w,t}=a_w^\top Y_t-b_w .
$$
Here design includes the chosen witness, arms, weights, betting fractions and any
randomized routing **before** observing the block. Include all visible earlier results,
proposals, running jobs, failures and timing signals in the filtration. For a population
average null, sample its reference law or justify the weighting and bound anew. A
conditional inequality for an adaptively chosen subpopulation need not follow from
a population inequality.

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

### Power, clipping and a finite boundary check

For a variable in $[a,b]$, the second derivative of the conditional log moment
generating function under exponential tilting is the tilted variance. It is at most
$(b-a)^2/4$ by comparison with squared distance to the midpoint. Integrating twice
from zero bounds the centered log moment generating function by
$\lambda^2(b-a)^2/8$. This also proves the conditional Hoeffding inequality used
below by iteration and exponential Markov optimization.

Condition throughout this power calculation on the birth record, so the allocated
level and the positive weights $\pi_w$ summing to one are fixed. For an unconditional
bound, average the resulting right side over that record. Mix witness-specific products.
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
the endpoint is $0.05945880939140505$. Exhaustive paths are not an i.i.d. sample.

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
The guarantee concerns the supplied matrix and costs. Approximating a
physical experiment's KLs requires separate conservative input bounds.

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

There is even asymptotic matching for this menu with fixed $M,\Delta,p$ as
$\delta\downarrow0$. Use joint draws until each coordinate's log likelihood
ratio for plus versus minus has first left $(-b,b)$, $b=\log(M/\delta)$.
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
to the true prototype $s$ throughout, including under misalignment. Alignment
also requires every exceptional coordinate to belong to the union of at most
$r$ cells. Misaligned exceptions may occur outside that union.
Allow paid queries of a cell, a union in its balanced binary partition tree,
a singleton within a cell, and the entire outside set if nonempty. Given a fitted
pattern and queried set, a fresh $[-1,1]$ diagnostic has conditional mean at
least $\gamma>0$ if **any** fitted sign there is wrong, and at most $-\gamma$
otherwise. This must hold even for a bad fit or an outside exception. Assume
known $\gamma\le1$ and price $c$ per diagnostic block. A diluted average over a
large group generally fails this assumption. If the signal floor decreases with
group size, the cost below must use the actual floor. Without a validated
diagnostic or outside check, use Theorem 1 directly.

### Algorithm and proof

After the ordinary fit, only consider localization when the sampling plan is
cheaper than no sampling and $y>1$. Define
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
An empty rival set has infimum $+\infty$. For infinite sets use an infimum over
rivals as well. On the simultaneous event, substitution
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
