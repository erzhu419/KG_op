# When Is a Simulation Archive Worth Acquiring? Replication Design under Sign and Scale Uncertainty

**Theory and verification, version 2 (Round-8 amendments, Theorem 3, and conditional-design corollary)**

An archive can reveal which interactions affect simulation variance even if their signs change from task to task. We first price replication in units of statistical information. The optimal depth depends on which limit is taken first and on whether nuisance scales are removed. We then price the archive in target calls. This second calculation requires a decision loss, a competitive direct policy and a specification of when the action menu becomes available.

## 1. Model setup and notation

| Symbol | Meaning |
|---|---|
| $M,s$ | Number of independent source tasks and task index |
| $n,i,r,B$ | Sites per task, site index, equal replications per site and calls per task $B=nr$ |
| $a,T$ | Gamma shape $(r-1)/2$ and total shape $na$ |
| $d,D,J$ | Dimension, dictionary size $\binom d2$ and common active pair |
| $X_{si},\chi_J$ | Observed sign row and Walsh character $\chi_{\{j,k\}}(x)=x_jx_k$ |
| $v,w$ | Two candidate columns, e.g. $v_i=\chi_J(X_{si})$ with task index suppressed |
| $\lambda_s,\sigma_s,b,\tau$ | Positive task scale, task polarity, nonnegative log-variance amplitude and mean polarity |
| $\nu_{si},Y_{si},R_{si}$ | Population variance, unbiased sample variance $S_{si}^2$ and ratio $S_{si}^2/\nu_{si}$ |
| $\kappa,V,\gamma$ | Standardized replicate fourth moment, variance of $R$ and **excess** kurtosis of $R$ |
| $S_{\rm tot},p,P$ | Sum of observed site variances in one task, their proportions and centering matrix $I-\mathbf1\mathbf1^\top/n$ |
| $h,q,u,c$ | Allocation coordinates $1/r,\,r/B=1/n,\,1/T,\,r/\sqrt B$ in Section 2 |
| $\mathcal A(f,g)$ | Hellinger affinity $\int\sqrt{fg}$ relative to a common dominating measure |
| $t,c_t$ | Latent Gaussian variance and limiting intercept shift in Section 5 |
| $K,B_s,B_t,H$ | Menu size, archive calls per source, online calls per deployment and number of deployments |

Use $\nu_i$ for the site variance sometimes written $v_i$ in $R_i=S_i^2/v_i$. This leaves $v_i$ available for the binary regressor. All logs are natural. Gamma parameters are shape and **rate**.

Take $M\ge1$, $r\ge2$, $n\ge1$ integral, $d\ge3$. One can also use a prespecified subset of $D\ge2$ distinct pairs. Rows are independent uniform draws from $\{-1,1\}^d$ across sites and tasks, observed by the decoder. Independently of the design and support, the polarities are independent with $\Pr(\sigma_s=\epsilon)=(1+\epsilon\tau)/2$ for $\epsilon=\pm1$ and $|\tau|\le1$. A single draw applies to an entire task. The fixed scales are arbitrary positive numbers common to the hypotheses. Write

$$
\nu_{si}=\lambda_s\exp\{\sigma_s b\chi_J(X_{si})\},\qquad
Y_{si}=\nu_{si}R_{si}.
$$

Replicate $\ell$ at site $i$ of task $s$ is $\mu_{si}+\sqrt{\nu_{si}}\,\varepsilon_{si\ell}$ for arbitrary location $\mu_{si}$. The standardized innovations are iid with mean zero and variance one. They are mutually independent across sites, tasks and replicates and independent of the design, support and task polarities. Sections 2–3 assume Gaussian variables and use the sample variances. An orthogonal rotation with first row $\mathbf1^\top/\sqrt r$ preserves the standard normal density and removes the location from the other $r-1$ entries. Their squared sum is $(r-1)R_i$. Its moment generating function is $(1-2z)^{-(r-1)/2}$ by the Gaussian integral. Hence $R_i\sim\mathrm{Gamma}(a,a)$, with mean one. The non-Gaussian extension specifies its own moment assumptions in Section 4.

**Row independence lemma.** For nonempty $J$, flipping one coordinate of $J$ changes the sign of $\chi_J$ and preserves the row law. For $J\ne J'$, $\chi_J\chi_{J'}=\chi_{J\triangle J'}$ has mean zero by the same argument. Thus for $e,f\in\{\pm1\}$ the probability of signs $(e,f)$ is $E[(1+e\chi_J)(1+f\chi_{J'})]/4=1/4$. This includes pairs sharing a coordinate. Consequently any two distinct columns are independent Rademacher vectors. Joint independence of the whole dictionary is unnecessary and can fail.

Affinities and errors below include the design distribution unless we condition on the design explicitly. The known-scale experiment observes $Y_i/\lambda_s$. The invariant experiment observes the design and the proportions within each task. MAP means minimum average zero-one support loss for a uniform prior in the specified experiment. Maximizing the posterior pointwise minimizes that loss, including at ties. No prior on the nuisance scales is needed.

## 2. Theorems 1 and 1B. Weak-signal allocation

**Statements.** Use equal depth $r$ at $n=B/r$ sites in each task. Draw the common support $J$ uniformly from the fixed dictionary, independently of the iid uniform Walsh rows observed by the decoder. Draw one independent fair polarity per task ($\tau=0$), independent of $J$ and the rows. Removing each task total restricts the statistical experiment to the design and within-task proportions. Arbitrary unknown scales alone do not establish minimax optimality of this restriction. For distinct supports the one-task affinity at fixed $B$ satisfies
$$
1-\mathcal A=\frac{b^4}{8}F+O_B(b^6),\qquad b\downarrow0.
$$
For **Theorem 1** (known scale), $F_{\rm known}=n(n-1)a^2$. For **Theorem 1B** (invariant),
$$
\boxed{\frac{4F_{\rm inv}}{B^2}
=(1-h)^2(1-q)
\frac{1-2q+2q^2+u(2+2q-6q^2)+u^2}{(1+u)(1+2u)(1+3u)}.}
\tag{1}
$$
With $M$ fixed, independent tasks multiply affinities, hence multiply the leading deficit by $M$ by the binomial expansion. Take **weak signal first** ($b\downarrow0$ at fixed $B$), **budget second** ($B\to\infty$). The depths maximizing the leading coefficients $F_{\rm known}$ and $F_{\rm inv}$ are asymptotic to $\sqrt{2B}$ and $\sqrt{2B/3}$ respectively in the real relaxation $2\le r\le B/2$. On the actual integer grid these equivalents require feasible competitors at the corresponding scales (§2.3). The balanced orthogonal fixed-column counterexample in §2.4 belongs alongside both results in the main text, since design control changes the recommendation.

Biased polarities ($\tau\ne0$), growing dictionaries ($D\to\infty$) and simultaneous limits $b=b_B$ require a fresh check of leading terms and rates. In particular the fixed-budget remainder $O_B(b^6)$ gives no transition point at a specific finite $b\sqrt B$.

### 2.1. Removing one scale per task

On the positive orthant write $y_i=l p_i$, $l=\sum y_i$, $p_n=1-\sum_{i<n}p_i$. Common multiplication leaves $p$ fixed. Equal $p$ implies $y'=(l'/l)y$, so the statistic separates the orbits and is maximal. For multiple tasks the group acts separately. The scaled Dirichlet density, common-rate rescaling invariance and normalized Gamma representation are established results, see [Chow (2022), equations (2.4)–(2.6)](https://arxiv.org/pdf/2201.11013#page=5) with power parameter one. We derive the specialization to keep track of the discarded total. The discrimination calculation starts with mixing the signs.

Given a polarity $\epsilon$, the rates are $\beta_i=(a/\lambda_s)e^{-\epsilon b v_i}$. The Jacobian has modulus $l^{n-1}$, since factoring $l$ from each proportion column leaves columns $e_i-e_n$ and $p$, whose determinant has modulus $\sum p_i=1$. With $m=\sum_i\beta_i p_i$, the joint density is
$$
\frac{\prod_i\beta_i^a p_i^{a-1}}{\Gamma(a)^n}l^{T-1}e^{-ml}.
$$
Integrating the last factor over $l>0$ gives $\Gamma(T)m^{-T}$. Thus $S_{\rm tot}\mid p,X,\epsilon$ has law $\mathrm{Gamma}(T,m)$, and at $b=0$ the marginal law of $p$ is $\mathrm{Dirichlet}(a,\ldots,a)$. Dividing by this null density gives the scaled Dirichlet likelihood ratio
$$
L_{v,\epsilon}=e^{-a\epsilon b\sum_i v_i}\left(\sum_i p_i e^{-\epsilon b v_i}\right)^{-T}.
\tag{2}
$$
This is $L_{v,s}$ when the sign is written $s=\epsilon$. The common rate factor cancels. At $n=1$ the simplex is a point and (2) equals one. At known scale put $x_i=Y_i/\lambda_s$. Direct division of Gamma densities gives
$$
L^{\rm known}_{v,\epsilon}=
\exp\left[-a\epsilon b\sum_i v_i-a\sum_i x_i(e^{-\epsilon b v_i}-1)\right].
\tag{3}
$$
At one site the fair mixture of (3) also loses all support information.

### 2.2. Mixture, remainder and leading deficit

In each experiment let $L_v=(L_{v,+}+L_{v,-})/2$ and $G_v=\sqrt{L_v}$. Taking the square root after mixing is essential. With $E_0$ over design and null observations, $E_0 L_v=1$ and
$$
1-\mathcal A=\tfrac12 E_0(G_v-G_w)^2.
\tag{4}
$$
We show $G_v=1+b^2 C_v/2+O_{L^2}(b^4)$ where $C_v=L_v''(0)/2$. For (2) on $|b|\le b_0$ the denominator base lies in $[e^{-b_0},e^{b_0}]$. Continuity on the closed simplex and the finite sign space bounds the likelihood away from zero and bounds all derivatives through order four. This remains true for $G_v$.

For (3) set $L_\epsilon=\exp(\ell_\epsilon)$, $X_+=\sum x_i$. For $1\le k\le4$, $|\ell_\epsilon^{(k)}|\le a(n+e^{b_0}X_+)$. Repeated product differentiation gives $|L_\epsilon^{(k)}|\le C_B L_\epsilon(1+X_+)^k$ since each term is a product of at most $k$ log derivatives times $L_\epsilon$. The same bound holds for the mixture by positivity. Each term of $G_v^{(k)}$ is a constant times $G_v$ times products of $L_v^{(j)}/L_v$ of total order $k$, by differentiating the power $1/2$. Its squared envelope is bounded by
$$
C_B(1+X_+)^{8}\exp\{an b_0+a(1-e^{-b_0})X_+\}.
$$
This is integrable since $X_+$ has Gamma rate $a$ and $a(1-e^{-b_0})<a$. Fix, for example, $b_0=1$. Taylor's theorem through order three with fourth derivative envelope, evenness and $L_v(0)=1$ now give the asserted $L^2$ expansion in both experiments. Constants can be maximized over finitely many allocations at fixed $B$. Cauchy–Schwarz bounds the cross term in (4) by $O_B(b^6)$ and the squared remainder by $O_B(b^8)$. Therefore
$$
F=E_0(C_v-C_w)^2.
\tag{5}
$$

For a component with log likelihood $\ell$, $L''(0)=\ell''(0)+\ell'(0)^2$. In (3) the derivatives are $\epsilon a\sum_i(x_i-1)v_i$ and $-a\sum x_i$. In (2), writing $d_v=p^\top v$, they are $\epsilon\sum_i(Tp_i-a)v_i$ and $-T(1-d_v^2)$, by differentiating the log of the weighted sum. The second derivatives of the likelihood agree for both signs at zero. Using $v_i^2=1$ gives
$$
C_v=C_0+\sum_{i<j}c_{ij}v_iv_j,\qquad
c_{ij}=\begin{cases}
a^2(x_i-1)(x_j-1)&\text{known},\\
T(T+1)p_i p_j-aT(p_i+p_j)+a^2&\text{invariant}.
\end{cases}
$$
Here $C_0$ collects terms independent of the column. Conditional on null observations the two columns are independent. Each pair product has mean zero. Two different pairs leave at least one unpaired centered sign in their product, giving covariance zero. Thus (5) equals $2\binom n2 E_0 c_{12}^2$ for $n\ge2$. In the known case independence and $\operatorname{Var}(x_i)=1/a$ give $E_0 c_{12}^2=a^2$.

**Biased polarities.** For fixed $\tau\ne0$ replace the mixing weights by $(1\pm\tau)/2$. The first derivative of $G_v$ at zero is $\tau\sum_i d_i v_i/2$, where $d_i=a(x_i-1)$ or $Tp_i-a$. The envelopes just proved still apply even for a single component. The averaged affinity is even because simultaneous negation of the two columns preserves their joint law and reverses $b$. Taylor expansion in (4) through the cubic term therefore gives a deficit $b^2\tau^2\sum_i E_0 d_i^2/4+O_B(b^4)$. The sums are $na$ and $na(T-a)/(T+1)$ respectively, the latter by the moments below. The fair-sign quartic allocation cannot be applied to this quadratic term.

### 2.3. Dirichlet algebra and localization

Write $(x)_k=x(x+1)\cdots(x+k-1)$ with $(x)_0=1$. Shifting the powers in the normalized simplex density and dividing the two normalizers gives
$$
E_0\prod p_i^{k_i}=\frac{\prod(a)_{k_i}}{(T)_{\sum k_i}}.
$$
For $x=p_1,y=p_2$, the moments of $x+y,xy,(x+y)^2,(x+y)xy,x^2y^2$ respectively are
$$
\frac{2a}{T},\quad\frac{a^2}{(T)_2},\quad
\frac{2a(2a+1)}{(T)_2},\quad\frac{2a^2(a+1)}{(T)_3},\quad
\frac{a^2(a+1)^2}{(T)_4}.
$$
Expanding $(a^2-aT(x+y)+T(T+1)xy)^2$ and collecting yields
$$
\begin{aligned}
\frac{E_0c_{12}^2}{a^2}
&=a^2-4a^2+2a^2+\frac{2a(2a+1)T}{T+1}
-\frac{4a(a+1)T}{T+2}+\frac{(a+1)^2T(T+1)}{(T+2)(T+3)}\\
&=\frac{T^3+(2-2a)T^2+(2a^2+2a+1)T-6a^2}{(T+1)(T+2)(T+3)} .
\end{aligned}
$$
Divide numerator and denominator by $T^3$, substitute $a/T=q$, and use $4n(n-1)a^2/B^2=(1-h)^2(1-q)$. This proves (1).

Denote the last rational factor of (1) by $\Psi(q,u)$. On $0\le q\le1/2$ the numerator is positive since $1-2q+2q^2\ge1/2$ and $2+2q-6q^2\ge3/2$. Denominator minus numerator is
$$
2q(1-q)+(4-2q+6q^2)u+10u^2+6u^3\ge0.
$$
Thus $\Psi\le1$. For $B\ge4$ both continuous objectives attain a maximum by compactness. At $r_0=\sqrt{2B/3}$, feasible for all sufficiently large $B$, $h,q=O(B^{-1/2})$, $u=2/[B(1-h)]=O(B^{-1})$. The displayed difference and denominator at least one imply $1-\Psi=O(B^{-1/2})$. Hence $4F/B^2\ge1-C/\sqrt B$ at every maximizer for a fixed $C$, also for the known case where $\Psi=1$. But
$$
4F/B^2\le (1-h)^2(1-q)\le\min(1-h,1-q).
$$
It follows that $h,q\le C/\sqrt B$ simultaneously, so $1/C\le c=r/\sqrt B\le C$. This excludes both endpoints before expanding the optimum.

On any such compact positive interval let $\eta=B^{-1/2}$. Then $h=\eta/c$, $q=c\eta$, $u\le4\eta^2$ for large $B$. Products of two of $h,q$ are uniformly $O(\eta^2)$. Subtracting $(1-2q)$ times the denominator from the numerator of $\Psi$ leaves $2q^2$ and terms bounded by a constant times $u+u^2+u^3$. Therefore
$$
\frac{4F}{B^2}=1-\eta(2/c+jc)+O(\eta^2),\qquad
j=3\text{ invariant},\quad j=1\text{ known}.
\tag{6}
$$
The loss $2/c+jc$ has derivative $-2/c^2+j$ and second derivative $4/c^3>0$, hence unique minimizer $c_j=\sqrt{2/j}$. Enlarge the compact interval to include it. Comparing any maximizer to $c_j$ in (6) gives loss gap $O(\eta)$. Outside every neighborhood of $c_j$ on the interval the gap has a strictly positive minimum, proving convergence of **every** maximizer. For known scale, differentiating $\log[(1-1/r)^2(1-r/B)]$ gives $2/[r(r-1)]-1/(B-r)$, so the exact optimum is $(\sqrt{1+8B}-1)/2$ clipped to the feasible interval.

**Integer corollary.** Let $\mathcal R_B\subseteq\{r\in\mathbb N: r\mid B,\ 2\le r\le B/2\}$. If there is a competitor $\tilde r_B/\sqrt B\to c_j$, use it in the localization bound and then in (6). Its loss tends to the minimum, so the same conclusion holds on $\mathcal R_B$. At fixed $B$ on a finite grid, a positive gap in $F$ dominates the $O_B(b^6)$ remainder for small $b$. Any limiting maximizer of the deficit therefore maximizes $F$, with possible ties. Without the competitor condition one must maximize the exact coefficient on the grid. For instance $B=2p$ with $p$ an odd prime permits only $2,p$ under these restrictions. One-site fair-sign designs, when included, have zero coefficient.

### 2.4. Design-aliasing remark

The following balanced-column formula applies only to the scale-invariant observation experiment (2), which retains the design and proportions $p$ and discards the task total. Hold fixed two balanced binary columns $v,w$ and put $\rho=v^\top w/n$. Then $C_v-C_w=T(T+1)(d_v^2-d_w^2)/2$. To compute the fourth moments let independent $G_i\sim\mathrm{Gamma}(a,1)$, $L=\sum G_i$, $p_i=G_i/L$. Section 2.1 gives independence of $p,L$ and $E L^4=(T)_4$. For $U=\sum v_i G_i$, $W=\sum w_i G_i$ the log moment generating function near zero is
$$
-a\sum_i\log(1-xv_i-yw_i)=a\sum_{k\ge1}\sum_i(xv_i+yw_i)^k/k .
$$
The series converges absolutely for $|x|+|y|<1$, and balance removes degree one. Hence degree four of the exponential is the degree-four term plus half the square of $T(x^2+2\rho xy+y^2)/2$. Taking $4!$ times the $x^4$ coefficient and $2!2!$ times the $x^2y^2$ coefficient gives $E U^4=3T^2+6T$ and $E U^2 W^2=T^2(1+2\rho^2)+6T$, since $v_i^2=w_i^2=1$. Divide by $(T)_4$ and use symmetry of the fourth moments to obtain
$$
F_{\rm balanced}=\frac{T^2(T+1)^2}{4}\frac{4T^2(1-\rho^2)}{(T)_4}
=\frac{T^3(T+1)(1-\rho^2)}{(T+2)(T+3)}.
$$
At $|\rho|=1$ the columns agree up to sign and the mixtures coincide exactly. At $\rho=0$ the logarithmic derivative in $T$ is $3/T+1/(T+1)-1/(T+2)-1/(T+3)>0$. Since $T=B(1-1/r)/2$ increases with $r$, balanced orthogonal designs prefer the deepest admissible depth preserving those properties. Theorem 1B is a result for iid uniform designs.

## 3. Theorem 1C. Fixed signal and noncommuting allocation limits

**Theorem 1C.** Fix $b>0$, $M\ge1$, $D\ge2$, fair polarities, a uniform support prior and the iid designs of Section 1. Let $P_e$ be the MAP support error **averaged over random designs** as well as support, signs and responses. Conditioning on a typical realized design can reverse the fixed-depth recommendation even under this same iid law (Appendix A). Define
$$
A_0=\frac{1+\cosh(b)^{-a}}2,\qquad
K_T=2e^{1/8}(1+2b\sqrt T).
$$
For either known-scale or invariant MAP error,
$$
\frac{D-1}{D} A_0^{nM}\exp\{-\sqrt{2nM(A_0^{-1}-1)}\}
\le P_e\le\min\{1,(D-1)[K_T A_0^n]^M\}.
\tag{7}
$$
In particular at fixed integer $r\ge2$ as $n\to\infty$,
$$
-\frac{\log P_e}{MB}\longrightarrow
g_b(r)=\frac1r\log\frac2{1+\cosh(b)^{-(r-1)/2}}.
\tag{8}
$$

### 3.1. Upper bound. Cost of eliminating the total and the signs

Let $f_g$ be the Gamma density with shape $a$ and rate $a e^{-g}$. For equal shape $k$ and rates $d_1,d_2>0$, integrating the geometric mean gives
$$
\frac{(d_1d_2)^{k/2}}{\Gamma(k)}
\int_0^\infty x^{k-1}e^{-(d_1+d_2)x/2}\,dx
=\left(\frac{2\sqrt{d_1d_2}}{d_1+d_2}\right)^k
=\operatorname{sech}^k\!\left(\tfrac12\log(d_1/d_2)\right).
\tag{9}
$$
Fix two supports and arbitrary fixed polarities $\epsilon,\epsilon'$. Rescale the first baseline to one and shift the second to $e^z$. In this subsection let $h(x)=(\sqrt{f_b(x)}+\sqrt{f_{-b}(x)})/2$. The operator $U_z h(x)=e^{-z/2}h(e^{-z}x)$ on $L^2(\mathbb R_+,dx)$ has inverse $U_{-z}$ and preserves the squared norm by $y=e^{-z}x$. Also $\sqrt{f_{g+z}}=U_z\sqrt{f_g}$. By the row lemma, $\epsilon v_i,\epsilon' w_i$ are independent fair signs. Averaging the product of the roots over this *observed random row* factors at each $x$. Hence the joint row affinity and its bound are
$$
\rho(z)=\langle h,U_z h\rangle
\le\|h\|_2^2=\rho(0)=\tfrac14(2+2\operatorname{sech}^a b)=A_0
$$
by Cauchy–Schwarz and (9). Conditional on the fixed polarities, independence makes the full task affinity $\rho(z)^n$.

Denote the joint densities of $(X,p)$ by $m_0,m_1$ with respect to design probability times simplex measure. Both are independent of $z$ by (2). Write $d_v=\sum_i p_i e^{-\epsilon b v_i}$, $d_w=\sum_i p_i e^{-\epsilon' b w_i}$. The conditional total rates are $a d_v$ and $a e^{-z}d_w$. Each sum is in $[e^{-b},e^b]$, so $\delta=\log(d_w/d_v)$ satisfies $|\delta|\le2b$. Factoring the two densities and using (9) conditionally gives
$$
\rho(z)^n=\int\sqrt{m_0m_1}\,
\operatorname{sech}^{T}((z-\delta)/2)\,d(X,p).
$$
Integrate over $I=[-2b-T^{-1/2},2b+T^{-1/2}]$. For each $(X,p)$ this contains $[\delta-T^{-1/2},\delta+T^{-1/2}]$. Since $(\log\cosh x)''=\operatorname{sech}^2 x\le1$ and both value and derivative vanish at zero, $\log\cosh x\le x^2/2$. On the smaller interval the integrand factor is at least $\exp[-T(z-\delta)^2/8]\ge e^{-1/8}$. Tonelli applies by nonnegativity. Thus
$$
\frac{2e^{-1/8}}{\sqrt T}\mathcal A(m_0,m_1)
\le\int_I\rho(z)^n\,dz
\le(4b+2/\sqrt T)A_0^n .
$$
Division gives $e^{1/8}(1+2b\sqrt T)A_0^n$ for each fixed sign pair. This also bounds the known-scale affinity $A_0^n$ at $z=0$.

For the actual two mixtures, $\sqrt{(\sum f_\epsilon)(\sum g_{\epsilon'})}/2\le\sum_{\epsilon,\epsilon'}\sqrt{f_\epsilon g_{\epsilon'}}/2$ by subadditivity of the square root. Four terms cost a factor two. Independence across tasks gives pairwise affinity at most $(K_T A_0^n)^M$. If hypothesis $i$ is true and MAP errs, some $j\ne i$ has density $p_j\ge p_i$. Integrating $p_i\mathbf1_{\{p_j\ge p_i\}}\le\sqrt{p_i p_j}$ and summing over the $D-1$ rivals proves the upper bound, with any tie rule.

### 3.2. Lower bound. Overlap under a geometric-mean law

Reveal the scales and realized polarities. Any original rule can be applied after discarding this extra information, so the minimum error of this experiment is a lower bound. Condition on the revealed variables, whose law is common to all supports. After rescaling, the rows are independent and every pair has row affinity $A_0$.

For two positive row densities $f,g$ let $Q_1$ have density $\sqrt{fg}/A_0$. The row log ratio $\ell=\log(f/g)$ is symmetric under $Q_1$. Indeed the uniform sign-pair probabilities are all $1/4$, and interchanging the two signs preserves the weight $\sqrt{f_{\epsilon b v_i}(x)f_{\epsilon b w_i}(x)}$ while negating $\ell$. To justify its moments, put $u=\log\sqrt{f/g}$. The nonnegative even terms in the power series for $\cosh$ give $u^2\le2(\cosh u-1)$, whence
$$
\ell^2=4u^2\le4\left(\sqrt{f/g}+\sqrt{g/f}-2\right),\qquad
E_{Q_1}\ell^2\le4(1+1-2A_0)/A_0=8(A_0^{-1}-1).
$$
It follows that $E_{Q_1}\ell=0$. For a pair of full densities $p_0,p_1$, $Q$ with density $\sqrt{p_0p_1}/A_0^{nM}$ is the product of these normalized row laws. The log ratio $L$ is a sum of $nM$ independent centered terms, so $E_Q L^2\le8nM(A_0^{-1}-1)$. Pointwise the smaller density equals the geometric mean times $e^{-|L|/2}$. Convexity of $x\mapsto e^{-x/2}$, then Cauchy–Schwarz, gives
$$
\int\min(p_0,p_1)=A_0^{nM}E_Q e^{-|L|/2}
\ge A_0^{nM}e^{-E_Q|L|/2}
\ge A_0^{nM}e^{-\sqrt{2nM(A_0^{-1}-1)}}=:C .
$$

**Exact averaging factor.** At any observation sort the $D$ densities $p_{(1)}\ge\cdots\ge p_{(D)}$. The uniform Bayes error is $D^{-1}\int\sum_{k=2}^D p_{(k)}$. One pair alone gives $C/D$, since deleting the largest density leaves at least the smaller of that pair. For all pairs,
$$
\sum_{i<j}\min(p_i,p_j)=\sum_{k=2}^D(k-1)p_{(k)}
\le \frac D2\sum_{k=2}^D p_{(k)} .
$$
For the inequality, pair positions $k$ and $D+2-k$. The weights minus $D/2$ are opposites, the earlier one nonpositive and multiplied by the larger density. A middle term has weight difference zero. Integrating yields
$$
P_e^{\rm revealed}\ge\frac{2}{D^2}\binom D2 C=\frac{D-1}{D}C .
$$
This multiplier is sharp **given only common pairwise overlap** at least $C$. Give each law mass $C$ at one shared atom and $1-C$ at a private atom. The only errors occur at the shared atom with conditional probability $(D-1)/D$. This example leaves open whether the additional structure of the Walsh family allows a stronger bound. Both $1/D$ and $(D-1)/(2D)$ are valid weaker multipliers. The bound holds for every revealed sign vector, so averaging proves (7).

### 3.3. Uniform exponent, unique continuous optimum and integer qualifications

Taking logs of (7) gives
$$
g_b(r)-\frac{\log(D-1)+M\log K_T}{MB}
\le\frac{-\log P_e}{MB}
\le g_b(r)+\frac{\log(D/(D-1))+\sqrt{2nM(A_0^{-1}-1)}}{MB}.
\tag{10}
$$
Here $T\le B/2$, $n\le B/2$ and $1/2\le A_0\le1$. At fixed $b,M,D$ the two errors are respectively $O(\log B/B)$ and $O(B^{-1/2})$, uniformly over all admissible depths. This proves (8) and justifies optimizing the limit on a moving grid subject to the qualifications below.

Put $k=\log\cosh(b)/2>0$, $x=k(r-1)$ and $f(x)=\log 2-\log(1+e^{-x})$. Then $g_b=f(x)/r$, $f'=1/(1+e^x)$, $f''=-e^x/(1+e^x)^2<0$ and
$$
r^2g_b'(r)=N(x)=(x+k)f'(x)-f(x),\qquad N'(x)=(x+k)f''(x)<0.
$$
At $r=2$, $x=k$. As $x\to\infty$, $(x+k)f'(x)\to0$, so $N\to-\log2$. If $N(k)\le0$ the unique maximizer is $2$ and the function strictly decreases thereafter. Otherwise it strictly increases up to the unique root and strictly decreases after it. This proves unimodality including the boundary case. The integer maximum on all depths is attained at one or both adjacent integers. On a restricted grid compare the nearest available depth on either side, retaining any tie.

The exact interior answer is $1+x^\star/k$ for the root above. The following brackets use the sign of $N(k(r-1))$ at the two endpoints.

| $b$ | Bracket for $r^\star$ | Endpoint signs | Continuous depth | Integer depth | $g_b(r^\star)$ |
|---|---|---|---:|---:|---:|
| 0.25 | $(16.166654,16.166656)$ | $+,-$ | 16.1667 | 16 | 0.0068297591 |
| 0.40 | $(10.256600,10.256602)$ | $+,-$ | 10.2566 | 10 | 0.0160103917 |

For reproducible bounds on the rounding, evaluate $\cosh b$ by averaging exponentials and use $f=\log(2/(1+e^{-x}))$. In these brackets all exponential arguments have modulus below one. The degree-20 exponential polynomial has error at most $3/21!$ by Taylor's theorem. For positive $y$ in these logarithms use $u=(y-1)/(y+1)$ and $2\sum_{j=0}^{20}u^{2j+1}/(2j+1)$ with error at most $2|u|^{43}/[43(1-u^2)]$ by the integrated geometric series. Bounding each positive quotient by opposite interval endpoints gives $10^9 N$ in $(1.03,1.04),(-0.88,-0.87)$ on the first row and $(3.51,3.53),(-4.03,-4.01)$ on the second. Comparing $g_b$ at the adjacent integers gives the tabulated decisions.

**Bounded depth.** We have $g_b(2)>0$ because $\cosh b>1$, and $g_b(r)\le\log(2)/r\to0$. Suppose depth 2 is feasible, as on even budgets with the full divisor grid. Choose $L>2\log(2)/g_b(2)$. For $r>L$ the limiting gap to depth 2 exceeds $g_b(2)/2$. Once each uniform error in (10) is below $g_b(2)/4$, no such depth minimizes $P_e$. The same proof works with any fixed eventually feasible benchmark. Thus $\limsup_B r^\star(B;b)<\infty$ on these sequences. If a unique best integer $r_b$ is eventually available, the minimum positive gap to all its competitors in the remaining finite set and (10) imply
$$
\lim_{B\to\infty}r^\star(B;b)=r_b<\infty .
$$
If two global integer optima tie and one is eventually available, every eventual optimizer belongs to that pair. These conclusions also hold if unused calls are allowed and $n=\lfloor B/r\rfloor$ for $2\le r\le B/2$. Indeed $nr>B-r\ge B/2$, so the errors still vanish uniformly, and replacing $(nr/B)g_b(r)$ by $g_b(r)$ costs at most $\log 2/B$.

An unqualified limit over exact divisors would be false. For $b=.25$, $B=2p$ with $p$ an increasing odd prime forces eventual optimum $2$ while $B=16p$ permits the unique best integer $16$. Prime budgets have no admissible two-site design. Feasibility is part of the allocation problem.

### 3.4. Noncommutativity with a common objective

To compare the two orders **on the same criterion**, let $r_{\mathcal A}(B,b)$ minimize the pairwise affinity over admissible integer depths. Revealing signs and scale gives pair affinity $A_0^{nM}$ by (9). Marginalization can only increase affinity, since $\int\sqrt{fg}\,dy\le\sqrt{\int f\,dy\int g\,dy}$ for the discarded coordinates $y$. Section 3.1 therefore sandwiches the original affinity between $A_0^{nM}$ and $(K_T A_0^n)^M$. Its negative log divided by $MB$ converges uniformly to (8) by the left error in (10). Thus $r_{\mathcal A}$ also remains bounded for every fixed $b>0$ along even budgets.

Use the full divisor grid and $B=6m^2$ for invariant observations or $B=2m^2$ for known scale, $m\to\infty$. Both admit $2$ and $2m=c_j\sqrt B$. Section 2 implies that, for each fixed $B$, all sufficiently small positive $b$ select among the maximizers of $F$. Consequently, for **either** inner upper or lower limit,
$$
\begin{aligned}
\lim_{b\downarrow0}\lim_{m\to\infty}\frac{r_{\mathcal A}(B,b)}{\sqrt B}&=0,\\
\lim_{m\to\infty}\limsup_{b\downarrow0}\frac{r_{\mathcal A}(B,b)}{\sqrt B}
=\lim_{m\to\infty}\liminf_{b\downarrow0}\frac{r_{\mathcal A}(B,b)}{\sqrt B}&=c_j>0 .
\end{aligned}
$$
In particular the invariant weak-signal maximizing depth grows as $\sqrt{2B/3}$. At $b=0$ itself all supports tie. The fixed-signal MAP exponent agrees with the affinity exponent. Neither that exponent nor the weak-signal affinity expansion alone establishes finite-budget MAP optimality of a depth, optimal downstream screening or a CVaR optimum.

## 4. Lemma 4. Non-Gaussian centered moment-score allocation

Assume $n\ge2$, and retain the iid random design with one true column $v$. In each task $Y_i=\lambda_s e^{\sigma_s b v_i}R_i$ where the $R_i$ are iid positive, independent of the design and polarity, with $E R=1$, $\operatorname{Var}R=V>0$ and $E(R-1)^4=(3+\gamma)V^2$. For the allocation result use a common standardized replicate law with kurtosis $\kappa>1$ and finite eighth moment. The exact score moments need only the stated moments of $R$. They extend to $R\ge0$ by the same algebra. Discrete outputs can give $R=0$ even with all moments finite. Strict positivity in Section 5 is an additional assumption. Define
$$
U_s=\sum_{i<j}v_i v_j(PY)_i(PY)_j,\qquad
A_n=1-2/n+2/n^2,\qquad
D_n=1-2/n+3/n^2+\gamma(2/n^2-3/n^3).
$$
Then
$$
E_b U_s=\lambda_s^2\binom n2\sinh^2(b) A_n,\qquad
\operatorname{Var}_0 U_s=\lambda_s^4\binom n2 V^2 D_n .
\tag{11}
$$

### 4.1. Replicate moments and uniformity in depth

Let $W_j$ be iid centered, variance one, with $E W_j^4=\kappa$. The unbiased variance of $r$ standardized replicates satisfies
$$
R-1=\frac1r\sum_j(W_j^2-1)-\frac{2}{r(r-1)}\sum_{j<k}W_jW_k .
\tag{12}
$$
This follows by expanding $\sum(W_j-\bar W)^2/(r-1)$. Both sums are centered. In any cross product of the first and second sums at least one centered factor occurs alone. Two distinct pairs in the second sum also leave a singleton. Thus the variances add and
$$
V=\frac{\kappa-1}{r}+\frac{4\binom r2}{r^2(r-1)^2}
=\frac{\kappa-1+2/(r-1)}r .
\tag{13}
$$
For uniform control, multiply (12) by $r-1$ to obtain $\sum_j(W_j^2-1)-(\sum_j W_j)^2/r+1$. For the fourth power of the first sum only one index repeated four times or two pairs survive, giving $rE(W_1^2-1)^4+3r(r-1)(\kappa-1)^2=O(r^2)$. In $E(\sum W_j)^8$ each surviving monomial has at most four distinct indices by centering. There are at most $\sum_{m=1}^4 r^m m^8$ such terms and each absolute expectation is bounded by $E|W_1|^8$ by Hölder. Hence the fourth moment of $(\sum W_j)^2/r$ is $O(1)$. Using $|x+y+z|^4\le27(|x|^4+|y|^4+|z|^4)$ gives $E(R-1)^4=O(r^{-2})$. Since $V\ge(\kappa-1)/r$, $\gamma$ is uniformly bounded. For a sequence of abstract $R$ laws with (13) this uniformity must be assumed separately.

### 4.2. Counting the surviving terms

For $i<j$ expand the expectation as $\sum_{k,l}P_{ik}P_{jl}E[v_i v_jY_kY_l]$. Given the polarity, $e^{\sigma_s b v_k}=\cosh b+\sigma_s v_k\sinh b$. A nonzero term must involve both $i$ and $j$ because either missing sign has mean zero. Hence $k,l$ must be the two permutations of $i,j$, and both linear terms must be taken. Independence gives $E R_i R_j=1$ and $\sigma_s^2=1$. The coefficient is $P_{ii}P_{jj}+P_{ij}P_{ji}=(1-1/n)^2+1/n^2=A_n$. Summing proves the mean independently of the polarity probabilities.

At the null $PY=\lambda_s P\xi$, $\xi_i=R_i-1$, independent of $v$. Thus $E_0 U_s=0$ and only identical sign pairs survive in $E_0 U_s^2$. For rows $x,y$ of $P$ at distinct indices, expand
$$
E[(x^\top\xi)^2(y^\top\xi)^2]
=V^2\left[\|x\|^2\|y\|^2+2(x^\top y)^2+\gamma\sum_k x_k^2 y_k^2\right].
$$
Indeed, the three pairings give the first two terms. A fourfold coincidence was counted three times with weight $V^2$ each, leaving exactly $\gamma V^2$ to add. Every other index pattern has a singleton. Since $P=P^\top=P^2$, the squared norms are $1-1/n$ and $x^\top y=-1/n$. The last sum is $2(1-1/n)^2/n^2+(n-2)/n^4=2/n^2-3/n^3$. These substitutions give $D_n$ and the variance in (11).

### 4.3. From exact score moments to the optimum

The criterion divides the squared alternative mean at the **true column** by its null variance. It excludes competition among false columns, so its maximizer need neither maximize support recovery nor improve a tail decision. Independence across tasks, including independent designs, gives the squared signal-to-noise ratio
$$
\frac{(E_b\sum_s U_s)^2}{\operatorname{Var}_0(\sum_s U_s)}
=\underbrace{\frac{(\sum_s\lambda_s^2)^2}{\sum_s\lambda_s^4}}_{M_{\rm eff}}
\binom n2\frac{\sinh^4 b}{V^2}\frac{A_n^2}{D_n}.
$$
Here $1\le M_{\rm eff}\le M$ by positivity and Cauchy–Schwarz. A single dominant scale can drive this factor toward one. Centering removes a constant level but the score retains scale weighting. For fixed scales and $b>0$ normalize by $M_{\rm eff}B^2\sinh^4(b)/[2(\kappa-1)^2]$ to obtain
$$
\mathcal S=(1-q)\frac{A_n^2}{D_n}
\left(1+\frac{2}{(\kappa-1)(r-1)}\right)^{-2},\qquad q=1/n.
\tag{14}
$$
At $b=0$ use (14) only as a continuous extension. The unnormalized ratio is zero.

For $0<q\le1/2$, Jensen applied to $\xi^2$ implies $\gamma\ge-2$, and $2q^2-3q^3\ge0$. Consequently
$$
D_n-A_n^2\ge q(2-9q+14q^2-4q^3)
\ge q(2-9q+12q^2)>0
$$
since the last quadratic has discriminant $81-96<0$. This proves positive variance and $A_n^2/D_n\le1$. For $r=c\sqrt B$ on a compact positive $c$ interval, bounded $\gamma$ gives $D_n=1-2q+O(q^2)$, $A_n^2=1-4q+O(q^2)$ and $A_n^2/D_n=1-2q+O(q^2)$ by subtraction with denominator bounded away from zero. With $x=2/[(\kappa-1)(r-1)]$ use $(1+x)^{-2}=1-2x+O(x^2)$, whose Taylor remainder is at most $3x^2$ for $x\ge0$. Also $1/(r-1)-1/r=1/[r(r-1)]$. The cross products are $O(B^{-1})$ uniformly, giving
$$
\mathcal S=1-\frac{3r}{B}-\frac{4}{(\kappa-1)r}+O(B^{-1}).
\tag{15}
$$

To establish global localization, take a feasible competitor with $r/\sqrt B\to c_0=\sqrt{4/[3(\kappa-1)]}$. At a maximizer $\mathcal S\ge1-C/\sqrt B$ by (15), whereas (14) bounds it above by both $1-q$ and $(1+x)^{-2}$. Thus $q\le C/\sqrt B$ and $x\le(1-C/\sqrt B)^{-1/2}-1=O(B^{-1/2})$ by bounded derivative on $[0,1/2]$ of $y\mapsto(1-y)^{-1/2}$. This puts every maximizing $r/\sqrt B$ in a compact positive interval. The leading loss $3c+4/[(\kappa-1)c]$ has derivative $3-4/[(\kappa-1)c^2]$ and strictly positive second derivative. The gap argument of Section 2.3 proves
$$
r^\star_{\rm moment}\sim\sqrt{4B/[3(\kappa-1)]}.
$$
This is uniqueness of the limiting ratio, conditional on the stated admissibility. It recovers $\sqrt{2B/3}$ at $\kappa=3$. With arbitrary fixed grids use (14) and the actual depth-specific excess kurtosis. Heterogeneous standardized laws, estimated scale weights and constrained menus change the calculation. This is a moment-score result. Theorem 1B instead analyzes the likelihood of a maximal invariant.

### 4.4. Exact finite-depth rational verification

On $\{2,4,8,16,32\}$ the exact maximizers of (14) are

| Replicate law | $\kappa$ | $B=64$ | $B=128$ | $B=256$ |
|---|---:|---:|---:|---:|
| Standard normal | 3 | 8 | 8 | 16 |
| Standardized Laplace | 6 | 4 | 8 | 8 |

For Laplace at $B=128$, depths 4 and 8 score $1613742975/2379481984\approx0.678191$ and $1642412625/2419153808\approx0.678920$. The margin is too small to make a noisy empirical argmax a pass condition.

**Verification contract.** Locally put $U=\sum_j W_j^2$, $V=\sum_j W_j$ and $m_k=EW^k$. Convolve the bivariate moments of $(W^2,W)$ in rational arithmetic by raising
$$
\sum_{2i+j\le8}\frac{m_{2i+j}}{i!j!}x^i y^j
$$
to power $r$ by squaring, discarding weights $2i+j>8$ after each product. Independence and the binomial theorem give coefficient $EU^iV^j/(i!j!)$ at each retained index. Expanding $R=(U-V^2/r)/(r-1)$ through its fourth power uses at most raw degree eight. The even moments through eight are $(1,1,3,15,105)$ and $(1,1,6,90,2520)$ respectively, with odd moments zero. The checker retains all rational grid scores, verifies $ER=1$ and (12)–(13), recovers $\gamma_R$ from the fourth central moment, and cross-checks the normalized ratio from (11) against (14) and its floating-point implementation. This deterministic verification concerns the finite criterion. Field transfer and robustness to a misspecified Gamma likelihood remain separate questions.

## 5. Proposition 1 and the non-Gaussian and decision boundaries

### 5.1. Population equation for a joint mode

**Experiment.** In this section use $m$ independent sites, $g_i=\alpha_0+\sqrt t Z_i$, $Z_i\sim N(0,1)$, $Y_i=S_i^2=e^{g_i}R_i$, where the iid $R_i>0$ are independent of $Z_i$ with $E R=1$. Fix $a=(r-1)/2>0$ and known $t>0$. In the correctly specified experiment $R\sim\mathrm{Gamma}(a,a)$. Otherwise fit the same working Gamma model. Write the fitted log variance as $\alpha+u_i$ and give $u_i$ independent $N(0,t)$ penalties. Allow intercept penalty $\pi_m(\alpha-\alpha_p)^2/2$ with fixed center $\alpha_p$, $\pi_m\ge0$ and $\pi_m/m\to0$, including the flat case.

Ignoring terms independent of the fitted parameters, minimize the joint negative log density
$$
\mathcal L=\sum_{i=1}^m\left[a(\alpha+u_i)+aY_i e^{-\alpha-u_i}
+\frac{u_i^2}{2t}\right]+\tfrac12\pi_m(\alpha-\alpha_p)^2 .
$$
For $w_i=aY_i e^{-\alpha-u_i}$ the quadratic form of its Hessian in direction $(d_0,d_1,\ldots,d_m)$ is $\sum_i w_i(d_0+d_i)^2+\sum_i d_i^2/t+\pi_m d_0^2>0$ for every nonzero direction. The site equation is $u_i=t(w_i-a)$. Substituting $\alpha=\alpha_0+c$ gives
$$
w=aR\exp\{\sqrt t Z-c+t(a-w)\},\qquad
w=\frac1t W\!\left(taR e^{\sqrt t Z-c+ta}\right)
=\frac1t\Omega(\log(taR)+\sqrt t Z-c+ta).
\tag{16}
$$
Here $W(x)e^{W(x)}=x$ is the positive real Lambert branch, unique because $y e^y$ increases from zero to infinity for $y\ge0$, and $\Omega(x)=W(e^x)$ is Wright Omega. Implicit differentiation gives $w_c=-w/(1+tw)<0$. As $c$ runs from $-\infty$ to $+\infty$, each $w$ decreases continuously from infinity to zero. Thus the intercept score
$$
m^{-1}\sum_i(w_i-a)-(\pi_m/m)(\alpha_0+c-\alpha_p)
$$
has exactly one zero. Strict convexity identifies the joint mode.

For $|c|\le C$, $0\le t\le t_0$, use $W(x)\le x$ to bound $w\le aR\exp(\sqrt{t_0}|Z|+C+t_0a)$, defining $w(0,c)=aRe^{-c}$. This envelope has finite mean by independence and the normal moment generating function. Dominated convergence gives continuity of $Ew$ and permits differentiation in $c$ since $|w_c|\le w$. As $c\to+\infty$ dominated convergence gives zero, and as $c\to-\infty$ monotone convergence gives infinity. Thus
$$
Ew(t,c_t)=a
\tag{17}
$$
defines a unique **persistent limiting intercept shift**. For each rational $\epsilon>0$, the strong law at $c_t\pm\epsilon$ and the vanishing normalized penalty give opposite empirical score signs eventually, almost surely. Intersect these countably many probability-one events. Monotonicity traps the empirical root $c_m$ between the two points, proving almost sure convergence to $c_t$. Throughout §§5.1–5.4 the site limit $m\to\infty$ at fixed $t>0$ precedes any expansion as $t\downarrow0$. We establish convergence of expected bias in §5.4.

### 5.2. Strict negative shift for every positive latent variance

At the true intercept in the Gamma experiment, condition on $Y=y>0$. The posterior density of $u$ is proportional to
$$
\exp[-a u-a y e^{-\alpha_0-u}-u^2/(2t)].
$$
It is positive on the line, nondegenerate, and vanishes at both endpoints. Its derivative is integrable since the Gaussian factor dominates any fixed linear exponential there. Integrate that derivative and put $W_y(u)=a y e^{-\alpha_0-u}$, $\bar w_y=E[W_y(u)\mid y]$. This gives $E[u\mid y]=t(\bar w_y-a)$. Strict convexity of $e^{-u}$ gives
$$
\bar w_y>a y e^{-\alpha_0-E[u\mid y]}
=a y e^{-\alpha_0+t(a-\bar w_y)} .
$$
The right side as a function of $\bar w_y$ strictly decreases and intersects the identity at the mode curvature $w(t,0)$ for that $y$. Hence $\bar w_y>w(t,0)$. Under the true joint law $W_Y(u)=aR$ has expectation $a$. The tower property gives $Ew(t,0)<a$. By strict decrease in $c$, the root satisfies **$c_t<0$ for every $t>0$**.

The integrated likelihood uses the conditional mean score $\bar w_y-a$ at the true intercept, which has expectation zero. Differentiating the marginal integral is justified for $\alpha$ in any compact neighborhood by the same Gaussian times linear-exponential envelope at fixed $y$. The proof above is specific to a joint mode, known $t$, fixed shape and independent effects. Estimating $t$, correlated latent effects or a nonnegligible intercept penalty entails different equations.

### 5.3. Controlled expansion of the population root

The log link is noncanonical for a Gamma response. Our expansion treats this fixed-shape experiment separately from the canonical-link GLMM results of [Breslow and Lin (1995)](https://academic.oup.com/biomet/article-abstract/82/1/81/255361). The unbounded argument in (16) requires a remainder estimate valid outside a neighborhood of the origin.

Put $X=aR e^{\sqrt t Z-c+ta}$. At zero the derivative of $y e^y$ is one. The implicit function theorem gives a smooth inverse near zero. Equating coefficients in $W+W^2+W^3/2+W^4/6=x+O(x^5)$ gives successively the linear coefficient one and
$$
d_2+1=0,\quad d_3+2d_2+1/2=0,\quad
d_4+2d_3+d_2^2+3d_2/2+1/6=0 .
$$
To control the remainder globally, $W'(x)=e^{-W}/(1+W)$ and by differentiation
$$
W^{(j)}(x)=\frac{e^{-jW}P_j(W)}{(1+W)^{2j-1}},\quad P_1=1,\quad
P_{j+1}(y)=(1+y)(P_j'(y)-jP_j(y))-(2j-1)P_j(y).
$$
This follows by applying $[e^{-y}/(1+y)]\,d/dy$ at $y=W(x)$. Each derivative is bounded on $[0,\infty)$ since the denominator is at least one and $y^k e^{-jy}\le(k/(ej))^k$ for $k>0$, by elementary maximization. With $C_j=\sup_{x\ge0}|W^{(j)}(x)|/j!$, Taylor's theorem yields
$$
w=X-tX^2+\tfrac32 t^2 X^3-\tfrac83 t^3 X^4+\mathcal E,\qquad
|\mathcal E|\le C_5 t^4 X^5.
\tag{18}
$$
Equivalently, for the log-argument representation $\Omega'=\Omega/(1+\Omega)$ and $\Omega''=\Omega/(1+\Omega)^3$. Further derivatives apply $[y/(1+y)]\,d/dy$ to the preceding rational function, which preserves boundedness on $y\ge0$ because there is no pole there and the numerator degree stays at most the denominator degree. The bound in (18) also controls the division by $t$.

For each positive integer $k$ with $ER^k<\infty$,
$$
E X^k=a^k E R^k\,\exp[(ka+k^2/2)t-kc].
\tag{19}
$$
This follows by completing the normal square. In particular $E|\mathcal E|\le C_5t^4 a^5 ER^5 e^{(5a+25/2)t_0+5C}$ uniformly on the compact set in Section 5.1. This avoids interchanging an infinite power series with an expectation. For Gamma $R$, $a^k ER^k=(a)_k$ by the ratio of Gamma integrals.

At $t=0$, $Ew(0,c)-a=a(e^{-c}-1)$ has a simple zero at zero. Continuity gives opposite signs at $\pm\epsilon$ for small $t$, hence $c_t\to0$. The derivative in $c$ converges jointly as $(t,c)\to(0,0)$ to $-a$ by the envelope in Section 5.1, so its magnitude is at least $a/2$ nearby. For any trial polynomial $p(t)\to0$ the mean value theorem now gives
$$
|c_t-p(t)|\le(2/a)|Ew(t,p(t))-a|
\tag{20}
$$
for small positive $t$. This one-sided implicit-root argument requires no extension of $\sqrt t$ to negative $t$.

By (18)–(19), to first order the normalized score at $c=c_1t$ is $(a+1/2-c_1-(a+1))t+O(t^2)$, forcing $c_1=-1/2$. Write $A=a+1$, $p(t)=-t/2+d t^2+f t^3$, $z=d t^2+f t^3$. Substituting in (18)–(19) gives
$$
\begin{aligned}
Ew/a={}&e^{At-z}-At\, e^{(2A+1)t-2z}
+\tfrac32 A(A+1)t^2 e^{(3A+3)t-3z}\\
&-\tfrac83 A(A+1)(A+2)t^3 e^{(4A+6)t-4z}+O(t^4).
\end{aligned}
$$
In each exponential the argument has magnitude bounded by $C t$ for fixed $a,d,f$ and $0<t\le1$. After degree $j$ its absolute remainder is at most $e^{Ct}(Ct)^{j+1}/(j+1)!$. Keeping through total degree three therefore costs $O(t^4)$. The quadratic coefficient is
$$
A^2/2-d-A(2A+1)+3A(A+1)/2=A/2-d.
$$
At $d=A/2$ the cubic coefficient is
$$
\begin{aligned}
&A^3/6-Ad-f-A[(2A+1)^2/2-2d]\\
&\quad+\tfrac32 A(A+1)(3A+3)-\tfrac83 A(A+1)(A+2)
=-A(3A+8)/6-f .
\end{aligned}
$$
Setting this to zero and applying (20) proves
$$
\boxed{c_t=-\tfrac12 t+\tfrac{a+1}{2}t^2
-\tfrac{(a+1)(3a+11)}6 t^3+O(t^4).}
\tag{21}
$$

### 5.4. Leading skew update and double-order cancellation

We specify the **one-step** correction precisely. The general use of a cubic Gaussian tilt to correct Laplace approximation is prior work, see [Katsevich (2023)](https://arxiv.org/abs/2306.07262). Here we calculate its intercept component and its population bias. No small-error assertion for an entire growing-dimensional posterior is required.

At the joint mode let $H_m$ be the Hessian, $s_i=e_0+e_i$ the loading of $\alpha+u_i$ and $h\sim N(0,H_m^{-1})$. The third derivative of the negative log likelihood in direction $h$ is $-\sum_i w_i(s_i^\top h)^3$. Define the leading correction by multiplying the Gaussian density by the signed polynomial $1+\sum_i w_i(s_i^\top h)^3/6$. Only the polynomial is integrated. Exponentiating an isolated nonzero cubic would make the integral diverge along a cone on which it dominates the Gaussian decay. The additive mean update is
$$
\frac16\sum_i w_i E[h(s_i^\top h)^3]
=\frac12\sum_i w_i H_m^{-1}s_i(s_i^\top H_m^{-1}s_i).
$$
The signed weight integrates to one by oddness. For the numerator, differentiating $E e^{z s_i^\top h}=\exp(z^2s_i^\top H_m^{-1}s_i/2)$ with a vector linear perturbation gives $E[h e^{z s_i^\top h}]=zH_m^{-1}s_i\exp(z^2s_i^\top H_m^{-1}s_i/2)$. Take the third derivative at zero. The Gaussian has all these exponential moments. The formula defines the update even if higher Laplace terms are appreciable.

The site block of $H_m$ is diagonal with entries $w_i+1/t$, the intercept diagonal is $\pi_m+\sum w_i$ and the off-diagonal vector is $(w_i)_i$. Complete squares in the Hessian form to write it as
$$
J_m d_0^2+\sum_i(w_i+1/t)\left(d_i+\frac{tw_i}{1+tw_i}d_0\right)^2,\qquad
J_m=\pi_m+\sum_i\frac{w_i}{1+tw_i}.
$$
Under the corresponding centered Gaussian, the shifted coordinates are independent of each other and $h_0$. Thus
$$
e_0^\top H_m^{-1}s_i=\frac{1}{J_m(1+tw_i)},\qquad
s_i^\top H_m^{-1}s_i=\frac{t}{1+tw_i}+\frac{1}{J_m(1+tw_i)^2}.
$$
The intercept update equals
$$
\Delta_m=\frac{t}{2J_m}\sum_i\frac{w_i}{(1+tw_i)^2}
+\frac{1}{2J_m^2}\sum_i\frac{w_i}{(1+tw_i)^3}.
$$
For fixed $t>0$ the functions $w/(1+tw)^k$ for $k=1,2,3$ are bounded by $1/t$, and their $w$ derivatives are bounded in magnitude by $1+k$ by the product rule. Since $|w_c|\le1/t$, replacing the empirical root by $c_t$ changes each average by $o(1)$ almost surely. The strong law then gives $J_m/m\to E[w/(1+tw)]>0$. The second term is at most $1/(2J_m)$ and vanishes. The first converges to
$$
\Delta_t=\frac t2\frac{E[w/(1+tw)^2]}{E[w/(1+tw)]},\qquad w=w(t,c_t).
\tag{22}
$$

**Finite-sample expected bias in the Gamma model.** To justify taking expectations, couple all sample sizes by one iid sequence at fixed $t$. Put $Q_i=R_i e^{\sqrt t Z_i}$, $c_p=\alpha_p-\alpha_0$ and let $c_m^0$ be the flat empirical root. At this root $\bar w=a$. Averaging the logarithm of (16) and applying Jensen gives
$$
\overline{\log Q}-c_m^0
=\overline{\log(w_i/a)}\le\log(\bar w/a)=0.
$$
In levels, $w_i\le aQ_i e^{-c_m^0+ta}$, so averaging gives $1\le\bar Q e^{-c_m^0+ta}$. Together,
$$
\overline{\log Q}\le c_m^0\le ta+\log\bar Q .
$$
Both $Q$ and $\log Q$ have finite second moments by the Gaussian exponential moments and the integrability of $x^{a-1}(\log x)^2$ near zero under the Gamma law. The negative part of $c_m^0$ is bounded by $\overline{|\log Q|}$ and its positive part by $ta+\bar Q$. Jensen applied to the squares gives a uniform second-moment bound and hence uniform integrability. The penalized score is decreasing and has opposite weak signs at $c_m^0$ and $c_p$, so $c_m$ lies between them and inherits uniform integrability.

Write $S_m(c)=\sum_i w_i(c)$, $S=S_m(c_m)$. Since $1/(1+tw_i)\ge1/(1+tS)$ at the fit, $J_m\ge S/(1+tS)$, and therefore
$$
J_m^{-1}\le t+1/S,\qquad
S\ge\min\{ma,S_m(c_p)\}.
$$
The second inequality follows by monotonicity between $c_m^0$ and $c_p$, using $S_m(c_m^0)=ma$. Fix an integer $\ell>1/a$. For $m\ge\ell$, AM–GM gives
$$
\frac1{S_m(c_p)}
\le\frac1{\sum_{i=1}^\ell w_i(c_p)}
\le\frac1\ell\prod_{i=1}^{\ell}w_i(c_p)^{-1/\ell}.
$$
Indeed $W(x)\ge\min(x/e,1)$ for $x>0$, since $W(x)<1$ implies $W(x)=x e^{-W(x)}\ge x/e$. By (16), $w_i(c_p)^{-1/\ell}$ is bounded by a constant times $1+R_i^{-1/\ell}e^{-\sqrt t Z_i/\ell}$. This has finite mean because $a-1/\ell>0$ in the Gamma integral and $Z_i$ is independent. Independence across sites makes the displayed product integrable.

The two nonnegative terms of $\Delta_m$ are bounded respectively by $t/2$ and $1/(2J_m)$, since each sum is at most $J_m$. Thus for $m\ge\ell$ their sum is dominated by
$$
t+\frac{1}{2\ell a}+\frac1{2\ell}\prod_{i=1}^{\ell}w_i(c_p)^{-1/\ell}.
$$
Uniform integrability for the roots and dominated convergence for the updates now give convergence in mean, in particular $E c_m\to c_t$ and $E\Delta_m\to\Delta_t$. The corrected limiting expected bias is $c_t+\Delta_t$.

To expand (22), (18) truncated after $-tX^2$ has error at most $C_3t^2X^3$ and $|w-X|\le C_2tX^2$. Thus
$|w^2-X^2+2tX^3|\le(2C_3+C_2^2)t^2X^4$ by writing $w^2=X^2+2X(w-X)+(w-X)^2$.
Also $|w^3-X^3|\le3C_2tX^4$ since $0\le w\le X$. By (19) and (21),
$$
\begin{aligned}
Ew^2/a&=A[1+(2A+1)t]-2tA(A+1)+O(t^2)=A(1-t)+O(t^2),\\
Ew^3/a&=A(A+1)+O(t),\qquad Ew^4=O(1).
\end{aligned}
$$
For $y\ge0$ the Taylor error of $(1+y)^{-k}$ after degree two is bounded by $k(k+1)(k+2)y^3/6$ from its third derivative. Multiply by $w$, put $y=tw$ and apply $Ew=a$. The numerator and denominator of the ratio, each divided by $a$, become
$$
1-2At+A(3A+5)t^2+O(t^3),\qquad
1-At+A(A+2)t^2+O(t^3).
$$
Multiplying the second by $1-At+A(A+3)t^2$ recovers the first up to $O(t^3)$, and the second tends to one. Thus
$$
\Delta_t=t/2-At^2/2+A(A+3)t^3/2+O(t^4),\qquad
\boxed{c_t+\Delta_t=\frac{a+1}{6}t^3+O(t^4).}
\tag{23}
$$
The signed cubic update, applied once after fitting, cancels two orders locally. This establishes neither an exact posterior mean nor improved rankings, and gives no all-$t$ sign for the residual in a fitted correlated GP.

### 5.5. Non-Gaussian kurtosis restoration

**Theorem.** Retain the independent effects and use any positive $R$ with $E R=1$, $\operatorname{Var} R=V$, $ER^3<\infty$. For the same working shape and skew update,
$$
c_{\rm raw}=(1/2-aV)t+O(t^2),\qquad
c_{\rm corr}=(1-aV)t+O(t^2).
\tag{24}
$$
Indeed, (18) truncated after $-tX^2$ and (19) give, uniformly at $c=O(t)$,
$$
Ew/a=e^{(a+1/2)t-c}-ta(1+V)e^{(2a+2)t-2c}+O(t^2)
=1-c+(1/2-aV)t+O(t^2).
$$
The remainder is bounded by $C_3t^2 E X^3/a$ before the exponential expansions. Equation (20) proves the first formula. For $k=1,2$, $0\le 1-(1+y)^{-k}\le ky$ for $y\ge0$ by the derivative bound. Hence $E[w/(1+tw)^k]=a+O(t)$ by $Ew^2\le E X^2=O(1)$. Equation (22) adds $t/2+O(t^2)$, proving the second formula.

For the sample-variance specialization require iid ratios $R>0$ almost surely, $ER=1$, $ER^3<\infty$ and independence from the latent effects. These conditions hold for iid standardized replicates independent of the effects with an atomless law and finite sixth raw moment. Indeed the replicates almost surely do not all coincide, the sample variance is unbiased, and $R^3\le(\sum_j W_j^2)^3/(r-1)^3$ is integrable. With replicate kurtosis $\kappa$, (13) gives
$$
1-aV=1-\frac{(r-1)(\kappa-1)+2}{2r}
=-\frac{r-1}{2r}(\kappa-3).
$$
Thus $\kappa\ne3$ restores first-order corrected bias. A uniform variable on $[-\sqrt3,\sqrt3]$ has fourth moment $9/5$ by integration. For a centered Laplace variable with scale $1/\sqrt2$, the absolute value has exponential rate $\sqrt2$, hence fourth moment $4!/(\sqrt2)^4=6$. The corresponding slopes are positive and negative respectively. A Gaussian has $\kappa=3$ by the fourth derivative of $e^{z^2/2}$ at zero.

A non-Gaussian law can have $\kappa=3$ and a different second-order coefficient. For example, multiply the standardized uniform variable by an independent positive factor whose square is $1\pm\sqrt{2/3}$ with equal probabilities. The second, fourth and sixth moments become $1,3,81/7$, respectively. For $r=2$, $R=(W_1-W_2)^2/2$, so symmetry gives $ER^3=(2EW^6+30\kappa)/8$, different from the Gaussian value with $EW^6=15$. In (18)–(20) the coefficient of $t^2$ in the root contains $\tfrac32 a^2 ER^3$, with all remaining terms fixed by the first two moments of $R$. The update (22) through $t^2$ depends only on those first two moments, by expanding its ratio to first order. Thus the difference persists after correction.

The numerical solver accepts weighted positive nodes for $R$ and reports which reference law, if any, supplied the higher moments. It normalizes the nodes to weighted mean one. Comparison to the analytic slope requires their variance to match (13). The Gaussian reference uses quadrature in $\log R$, while the uniform and Laplace references use seeded Monte Carlo for $R$. All three use normal quadrature for $Z$.

Mean and variance estimation can also be coupled. For iid raw outputs $Y_j^{\rm raw}$ with mean $\mu$, variance $\nu$ and finite third absolute moment, put $X_j=Y_j^{\rm raw}-\mu$, $\mu_3=EX_j^3$. In $\bar X\sum_j X_j^2$ only coincident indices contribute, giving expectation $\mu_3$. In $\bar X^3$ only three coincident indices contribute, giving $\mu_3/r^2$. Thus
$$
\operatorname{Cov}(\bar Y^{\rm raw},S^2)
=E[\bar X(\sum X_j^2-r\bar X^2)]/(r-1)
=\mu_3/r .
$$
Action-dependent standardized shapes need their own laws and need not share either slope.

### 5.6. Decision-boundary theorem. Location cancellation and day-one tail reversal

Use upper-tail expected shortfall for integrable losses, with $0\le\alpha<1$,
$$
\operatorname{CVaR}_\alpha(L)=\inf_{z\in\mathbb R}
\left\{z+\frac{E(L-z)_+}{1-\alpha}\right\}.
$$
This is the [Rockafellar–Uryasev formulation](https://sites.math.washington.edu/~rtr/papers/rtr187-CVaR2.pdf). For a discrete law the right and left derivatives are $1-\Pr(L>z)/(1-\alpha)$ and $1-\Pr(L\ge z)/(1-\alpha)$ by taking slopes of each hinge. A minimizer has $\Pr(L>z)\le1-\alpha\le\Pr(L\ge z)$ by convexity. Substitution assigns all mass above $z$ and just enough mass at $z$ to fill the upper $1-\alpha$ fraction. This includes empirical ties.

At $\alpha=0$ the objective is $EL+E(z-L)_+$. Its infimum is $EL$ by dominated convergence as $z\to-\infty$. For a loss unbounded below no finite threshold attains it.

**Location cancellation.** For fixed out-of-fold means form residuals $z_{ij}=(Y_{ij}^{\rm raw}-\hat\mu_{-i}(x_i))e^{-\hat g_{-i}(x_i)/2}$. Let $\hat q$ be their empirical CVaR and rank the menu by $\hat\mu(x)+\hat q e^{\hat g(x)/2}$. A common additive shift $c$ in all fold and final log variances multiplies every residual by $d=e^{-c/2}>0$. Substituting $z=d u$ in the infimum, using $(dL-du)_+=d(L-u)_+$, proves positive homogeneity. Recalibration thus yields
$$
\hat q'=e^{-c/2}\hat q,\qquad
\hat q'e^{(\hat g(x)+c)/2}=\hat q e^{\hat g(x)/2}
$$
for every action, pathwise. The result assumes the same folds, weights and means, with a separately recalibrated multiplier for each method. Varying shifts by site or fold, changing the means or fixing a common external multiplier can change the decision.

**Day-one impossibility with oracle moments.** Let $T_A$ equal $99,101$ with probability $1/2$ each. Its mean is $100$, variance one. Let $T_B$ equal $99.9-1/\sqrt{19},99.9+\sqrt{19}$ with probabilities $19/20,1/20$. Its offsets have mean $(-19/\sqrt{19}+\sqrt{19})/20=0$ and second moment $(19/19+19)/20=1$. For every common real multiplier, mean plus multiplier times standard deviation strictly prefers B. Yet the worst five percent of each law lie at its upper atom, so
$$
\operatorname{CVaR}_{.95}(T_A)=101
<99.9+\sqrt{19}=104.2588989435\ldots=\operatorname{CVaR}_{.95}(T_B).
$$
For the stronger identification statement, keep A and replace B by equal masses at $98.9,100.9$. Its moments are unchanged and now B is optimal. Any rule observing only the two mean–variance pairs receives identical inputs in these two worlds and cannot always choose the better action. An archive improving variance estimates alone cannot resolve this ambiguity.

**Two-world moment-only minimax regret theorem.** Any randomized rule based on the oracle moments chooses B with the same probability $p\in[0,1]$ in both worlds. Relative to the world-specific optimum, choosing B in the first world costs $d_B=99.9+\sqrt{19}-101=3.2588989435\ldots$, while choosing A in the second costs $101-100.9=0.1$. Hence worst-case expected regret over any class containing both worlds is at least
$$
\max\{d_B p,\,0.1(1-p)\}
=\max\{3.2588989435\ldots\,p,\,0.1(1-p)\}\ge0.09702283.
$$
On the two worlds the maximum is exact. Its increasing and decreasing branches meet at $p^\star=0.1/(d_B+0.1)=0.1/(3.3588989435\ldots)\approx0.02977166$. Randomizing at this probability attains the minimum $0.1(1-p^\star)=0.0970228339\ldots$. This prices the missing tail information even with zero moment estimation error.

## 6. Theorem 2 and Proposition 2. Sign reversal and acquisition economics

### 6.1. The price of reversal protection

**Theorem 2.** Consider two target worlds with the same archive law, same known support $\chi$, same baseline log variance $g_0$ and same conditional means, with $g_\pm(x)=g_0(x)\pm b\chi(x)$, $|\chi(x)|=1$. At each of $N$ steps an arbitrary policy chooses a site using the observed past and independent randomness. Its conditional action kernel at a given history is the same in both worlds. Observations are fresh Gaussian batches. Write $q_{\rm obs}=r$ for raw batches with common mean ($r\ge1$) or $r-1$ for sample-variance contrasts ($r\ge2$). In the contrast-only experiment both the adaptive policy and the final predictor may use only the archive, independent randomization, chosen sites and observed within-batch sample variances. Their histories exclude the raw observations and raw sample means, whose distributions also depend on the variance. For any common predictor $\hat g$ and probability measure $\pi$ on the test design, put
$$
R_\pm=(E_\pm\|\hat g-g_\pm\|_{L^2(\pi)}^2)^{1/2}.
$$
Then
$$
\boxed{R_++R_-\ge2b(\cosh b)^{-Nq_{\rm obs}/2}.}
\tag{25}
$$

For one raw observation with common mean and variances $v_+,v_-$, integration of the two normal roots by completing the square gives $(2\sqrt{v_+v_-}/(v_++v_-))^{1/2}$. Indeed the exponent is $-(y-\mu)^2(v_+^{-1}+v_-^{-1})/4$ and the prefactor $(2\pi)^{-1/2}(v_+v_-)^{-1/4}$. Substitution gives $(\cosh b)^{-1/2}$ regardless of site. Multiply for $r$ observations. For sample variances use (9) with rate ratio $e^{\pm2b}$ and shape $(r-1)/2$. Either batch has affinity $d_b=(\cosh b)^{-q_{\rm obs}/2}$. Integrating over the common action kernel at a fixed history preserves this constant. Factor the path likelihoods conditionally and integrate the last action and observation first. This multiplies the preceding affinity by $d_b$ at each step. The archive and policy randomness start with affinity one, so the path affinity is $d_b^N$. Any extra estimator randomness can likewise be included with the same conditional kernel.

At every history the triangle inequality gives $\|\hat g-g_+\|+\|\hat g-g_-\|\ge\|g_+-g_-\|=2b$. Multiply by the path density roots' product and integrate. Cauchy–Schwarz bounds the first term by $(\int p_+\|\hat g-g_+\|^2)^{1/2}(\int p_-)^{1/2}=R_+$ and the other by $R_-$. This proves (25), trivially also for infinite risk. No balancing restriction enters this bound. Different archive laws revealing the reversal would change the initial affinity.

**Equal-prior sign decision.** Write $c=(\cosh b)^{-Nq_{\rm obs}/2}$ for the path affinity. Cauchy–Schwarz on the difference and sum of the density roots gives
$$
\operatorname{TV}(p_+,p_-)
=\tfrac12\int|\sqrt{p_+}-\sqrt{p_-}|(\sqrt{p_+}+\sqrt{p_-})
\le\tfrac12\sqrt{(2-2c)(2+2c)}=\sqrt{1-c^2}.
$$
Any rule has error at least $\tfrac12\int\min(p_+,p_-)=(1-\operatorname{TV})/2$. Thus
$$
P_{\rm err}\ge\frac{1-\sqrt{1-c^2}}{2}.
$$
For a **balanced two-site variance comparison** with a common baseline, opposite characters and $k$ residual degrees of freedom per side, the specific rule choosing the smaller sample variance has exact error $F_{k,k}(e^{-2b})$. Indeed the high-to-low sample variance ratio is $e^{2b}$ times the ratio of independent $\chi^2_k/k$ variables. Error means the ratio of sample variances is below one, and $F_{k,k}$ denotes the CDF of the standardized ratio. The preceding affinity inequality applies to all rules with the stipulated histories and fixed call count.

**Rank-one floor.** In a possibly larger orthonormal Walsh dictionary let $S$ be the active set with $|S|=q_{\rm pair}$. Set $\theta_j=b e_j$ on $S$ for independent fair signs $e_j$, and $\theta_j=0$ elsewhere. Condition on a frozen direction $v$ independent of the signs. Even an oracle choosing the scalar after seeing $\theta$ has, for $v\ne0$,
$$
E_e\min_\beta\|\theta-\beta v\|^2
=E_e\left[\|\theta\|^2-\frac{(v^\top\theta)^2}{\|v\|^2}\right]
=b^2\left(q_{\rm pair}-\frac{\|v_S\|^2}{\|v\|^2}\right)
\ge(q_{\rm pair}-1)b^2 .
$$
The minimizer is $v^\top\theta/\|v\|^2$ by completing the square and $E_e(v^\top\theta)^2=b^2\|v_S\|^2$ by independence. Equality in the floor requires $v$ supported on $S$ for $b>0$. For $v=0$ the loss is $q_{\rm pair}b^2$. Orthogonality follows from Section 1 under uniform test design, so coefficient loss equals squared prediction loss in this span. A direction refitted to target signs need not satisfy the floor.

### 6.2. Proposition 2. Archive acquisition break-even conditions

**Decision model.** A fixed archive costs $A_{\rm off}=M B_s$ simulator calls once. The buyer serves $H\ge1$ future deployments, each with $B_t$ online calls and a menu of $K\ge2$ actions. Menus can be random. In a deployment with population losses $L_1,\ldots,L_K$ (for example, action CVaRs), use integrable regret $L_{\hat k}-\min_k L_k$. Take expectations over tasks, training, menus, the archive and any policy randomization. With stationary deployment marginals and a fixed transfer policy with no cross-deployment adaptation, denote its per-deployment regret by $R_A$. Linearity of expectation makes its total regret $H R_A$ even when the shared archive correlates decisions.

Let $D_K(C)$ be the minimum expected regret of an admissible target-only policy using at most $C$ direct menu calls with the same information at decision time apart from archive data. Fix the direct policy class and task distribution before comparing. Assume the minimum is attained or compare to the infimum as a frontier, in which case equality need not identify an attaining policy. With nested feasible classes, ignoring extra calls proves $D_K$ is nonincreasing. A particular nonmonotone screening rule can be evaluated via the best prespecified truncation at budgets up to $C$. The policy class must allow the screening, allocation and final selection steps it is charged for. All costs here count simulator calls equally. Wall-time or monetary comparisons require their own constraints.

**Information across deployments.** Both transfer and direct competitors must operate with **no sharing of online target histories across deployments**. Transfer can reuse its initial archive. With sharing, direct can learn a common support over time, so $H D_K(C_H)$ need no longer price its best performance.

For any feasible race with population regret $R_{\rm race}(C)$,
$$
D_K(C)\le R_{\rm race}(C).
$$
If $R_A>R_{\rm race}(B_t)$, then $D_K(C)\le D_K(B_t)<R_A$ for every $C\ge B_t$, ruling out a strict transfer advantage at any horizon. A win against the race alone cannot certify a win over the infimum. Optimizing transfer over a class including every online rule that ignores the archive gives online regret at most $D_K(B_t)$. A fixed fitted transfer policy can lose. For an unattained frontier, equality compares values only.

**Advance menu access.** Suppose calls are freely transferable to each revealed target menu and the direct budget is the same integer for every deployment. The largest such budget satisfying $H C\le H B_t+A_{\rm off}$ is
$$
C_H=B_t+\lfloor A_{\rm off}/H\rfloor .
\tag{26}
$$
The remainder $A_{\rm off}\bmod H$ is unused under this common-budget convention. The archive strictly earns its cost in regret at matched capacity exactly when
$$
R_A<D_K(C_H)
\quad\Longleftrightarrow\quad
\underbrace{D_K(B_t)-R_A}_{\text{gain over online only}}
>\underbrace{D_K(B_t)-D_K(C_H)}_{\text{value of extra direct calls}}.
\tag{27}
$$
This follows by subtracting both risks from $D_K(B_t)$. Equality is break-even. To use every leftover call, let $j=A_{\rm off}\bmod H$. Assign the $j$ extra calls **ex ante** to distinct deployments, independently of revealed menu difficulty and all task information. Each group then retains the stationary deployment law, so the direct risk in the first inequality becomes $[(H-j)D_K(C_H)+jD_K(C_H+1)]/H$. Assigning extra calls adaptively after seeing the menus can improve this risk, even if budgets still differ by at most one.

**Critical horizons including ties.** Define the additional direct calls required to match or beat transfer by
$$
m_{\le}=\min\{m\in\mathbb Z_{\ge0}:D_K(B_t+m)\le R_A\},\qquad
m_{<}=\min\{m\in\mathbb Z_{\ge0}:D_K(B_t+m)< R_A\},
$$
with empty minimum $+\infty$. Define the integer threshold
$$
H^\star(m)=
\begin{cases}
+\infty &m=0,\\
1+\lfloor A_{\rm off}/m\rfloor &0<m<\infty,\\
1 &m=\infty .
\end{cases}
\tag{28}
$$
For finite positive $m$, $\lfloor A_{\rm off}/H\rfloor\ge m$ iff $H m\le A_{\rm off}$ iff $H<H^\star(m)$. For $m=0$ the condition always holds, for $m=\infty$ it never holds. Monotonicity makes each defining set an upper interval and $m_{\le}\le m_{<}$. Therefore for finite horizons

| Range | Decision at the common call budget |
|---|---|
| $H<H^\star(m_{<})$ | Direct screening strictly dominates. |
| $H^\star(m_{<})\le H<H^\star(m_{\le})$ | The policies tie in expected regret. |
| $H\ge H^\star(m_{\le})$ | Transfer strictly dominates. |

In particular, if transfer cannot beat $D_K(B_t)$, no amount of reuse gives a strict advantage. A strict online advantage suffices eventually because $H>A_{\rm off}$ leaves zero additional direct calls. At $H=\infty$ use the sunk-archive comparison $C_\infty=B_t$ directly. The thresholds require the risk curve and transfer risk. Budgets and menu size alone cannot determine which policy wins.

**An explicit screening frontier.** For example, suppose two actions have means $+\theta\Delta/2,-\theta\Delta/2$ with $\theta$ a fair sign, known gap $\Delta>0$ and independent Gaussian noise of known standard deviation $s_0>0$. Multiply the second action's observations by $-1$. Every transformed call, conditionally on the past and $\theta$, has the same $N(\theta\Delta/2,s_0^2)$ law, so even adaptive sampling yields an iid experiment. Action choices themselves carry no additional likelihood factor because the policy kernel is common. The log likelihood ratio is $\Delta/s_0^2$ times the transformed sum. Choosing its sign gives error $\Phi(-\sqrt C\,\Delta/(2s_0))$ by standardizing that normal sum, with random guessing at $C=0$. Wrong choice costs $\Delta$, including for CVaR because the two noise laws agree up to translation and substituting $z=\mu+u$ in the CVaR formula adds $\mu$ to the value. Thus $D_2(C)=\Delta\Phi(-\sqrt C\,\Delta/(2s_0))$. For $0<R_A<\Delta/2$, put $x=[2s_0\Phi^{-1}(1-R_A/\Delta)/\Delta]^2$. Inverting the decreasing curve gives
$$
m_{\le}=\max(0,\lceil x\rceil-B_t),\qquad
m_{<}=\max(0,\lfloor x\rfloor+1-B_t).
$$
Substitution in (28) provides a closed-form horizon with the equality case intact.

**Delayed menu access.** Suppose the offline capacity expires before menu arrival and cannot be saved, sold for later online calls or used to simulate those target actions. Direct screening is then constrained to $B_t$. An archive offers a strict decision benefit exactly when $G=D_K(B_t)-R_A>0$, irrespective of $H$. This compares performance under the timing constraint. If unused offline capacity has economic value, a positive gain alone need not pay for acquisition. In common loss units let $p\ge0$ be the incremental price per offline call, with identical online charges cancelling. Net benefit is $H G-p A_{\rm off}$ by subtraction of total expected losses. Weak payback is equivalent to $H G\ge p A_{\rm off}$. For $G>0$ strict payback starts at $1+\lfloor p A_{\rm off}/G\rfloor$, and for $G\le0$ it is impossible. This priced comparison charges offline calls once. In (27) those calls are already priced by the direct opportunity forgone.

If target regimes vary with probabilities $\omega_j$, replace each policy risk by its corresponding mixture $\sum_j\omega_j R_j$ for the information actually available to that policy. This follows by conditioning, with no permission to optimize separately by an unobserved regime. With learning or drift across deployments replace $H R_A$ by $\sum_h R_{A,h}$ and likewise for the direct policy. The cost inequalities remain exact but a single monotone horizon need no longer exist. Neither theorem on information implies a favorable empirical sign for (27).

## 7. Theorem 3. Constructive two-sided acquisition crossover and matched zero-value falsifier

### 7.1. A common archive and two menu geometries

Take $K=D=128$ and prespecify the disjoint Walsh pairs $\{2j-1,2j\}$ in $d=256$, writing $\chi_j$ for their products. Draw $J$ uniformly. The buyer purchases $M=48$ source tasks from Theorem 1C, each with $B_s=256$ calls, $r_s=8$, $n=32$, $b=0.4$, an arbitrary positive scale, an independent fair task sign and iid observed uniform rows. The buyer observes within-task proportions of sample variances. The archive costs $A_{\rm off}=12{,}288$ calls.

Let $g$ partition the pairs and $h$ the actions into $L\ge2$ equal groups, with $L$ dividing 128. Both partitions are public and independent of the hidden state. Construct menu rows $x_k\in\{-1,1\}^{256}$ satisfying
$$
\chi_j(x_k)=1-2\mathbf1\{g(j)=h(k)\}.
$$
Choose a distinct 128-bit sign vector for the first bits of the pairs in each row, possible since $2^{128}\ge K$. Multiply each first bit by the prescribed product to obtain the second bit. Disjointness satisfies all constraints simultaneously. Distinct actions in the same group have identical response laws.

Each deployment inherits $J'=J$ with probability $\rho\in[0,1]$ and otherwise draws $J'$ independently and uniformly, allowing coincidence. A fresh fair sign $\sigma$ is independent of everything drawn so far. At any permitted probe $x$ a target call returns
$$
Y\sim N\!\left(0,\exp[\sigma b\chi_{J'}(x)]\right)
$$
with independent innovations, including across repeated probes. Both competitors know the model. Neither receives any other deployment's target history. Transfer gets $B_t=32$ raw target calls. In the advance comparison direct gets $C_H$ from (26). We distinguish direct probes confined to the menu from unrestricted probes on the whole cube. The final action always belongs to the menu.

Let $G=g(J')$ be the special group. Under $\sigma=+1$ it alone has low variance, and under $\sigma=-1$ it alone has high variance. With $\phi,\Phi$ the standard normal density and CDF, integration of $z\phi(z)=-\phi'(z)$ above $\Phi^{-1}(.95)$ gives the high-minus-low CVaR gap
$$
\Delta=\frac{\phi(\Phi^{-1}(0.95))}{0.05}\left(e^{b/2}-e^{-b/2}\right)>0 .
$$
Thus normalized regret is the probability of returning a high-variance action. The marginal $J'$ is uniform at every $\rho$.

**Theorem 3.** At $L=128,\rho=1$, direct strictly beats every archive-assisted rule at $H=1$. The fixed transfer rule below strictly beats every menu-only and every unrestricted direct rule at $H=256$. Its first strict wins under (28) satisfy
$$
2\le H^\star_{\rm menu}(m_{\le})\le156,\qquad
27\le H^\star_{\rm cube}(m_{\le})\le220
$$
with the matching direct frontier used in each $m_{\le}$. At $L=2$ the same archive has zero optimal incremental decision value at equal online capacity for every $\rho$ and $H$. These are existence and equivalence results under the specified observation laws.

### 7.2. Exact regret of a fixed archive policy

Decode $\hat J$ by scale-invariant support MAP with a fixed tie rule. Set the first group to $g(\hat J)$, draw the second uniformly among the $L-1$ others, and take 16 independent draws at one representative of each. Return the representative with smaller unbiased sample variance. Put $P_g=\Pr\{g(\hat J)\ne g(J)\}$. The first group misses $G$ with probability $\rho P_g+(1-\rho)(1-1/L)$ by conditioning on inheritance.

If the first group is right, the second is ordinary and the two variances are opposite levels. If the first is wrong and the second right, the same comparison has its labels interchanged. In both cases, for either sign, §6.1 gives error
$$
e=F_{15,15}(e^{-0.8})=0.06624852258\ldots\approx0.066248523.
$$
If both groups miss, both representatives are high for the positive sign and low for the negative sign. The event of missing both is independent of $\sigma$, giving conditional error $1/2$. Given a first miss the second misses with probability $(L-2)/(L-1)$. Hence
$$
\boxed{\frac{R_A}{\Delta}
=e+\left(\frac12-e\right)\frac{L-2}{L-1}
\left[\rho P_g+(1-\rho)\left(1-\frac1L\right)\right].}
\tag{29}
$$

For $L=128,\rho=1$, $a=7/2$, $T=112$ and $K_T A_0^n=0.366903165246\ldots<0.366903166$. Group error implies support error, so (7) gives
$$
P_g\le P_e\le127(K_T A_0^n)^{48}
<127(0.366903166)^{48}<1.60\times10^{-19}.
$$
In particular (29) gives $R_A/\Delta\le0.066249$. This uses a design-averaged archive guarantee. It makes no promise for each realized archive.

### 7.3. Direct wins at one use, even against a revealed support

Reveal $J'$ to transfer. The archive and revealed support have the same joint law under either fresh sign. Knowing $G$, returning $G$ declares $\sigma=+1$ and returning any other group declares $\sigma=-1$. The error event is exactly positive regret. Even adaptive raw probes have path affinity $c=\operatorname{sech}(0.4)^{16}$ by Theorem 2 with $N=32$, $q_{\rm obs}=1$. A rule using fewer calls can be padded with ignored observations. Removing the revelation cannot improve the optimum. Thus every archive-assisted rule satisfies
$$
\frac{R_{\rm any}}{\Delta}\ge
\frac{1-\sqrt{1-\operatorname{sech}(0.4)^{32}}}{2}
=0.02107849235\ldots>0.021078 .
\tag{30}
$$

Direct has $C_1=12{,}320$ calls. Spend $96$ per action, leave 32 unused and choose the smallest sample variance. For $\sigma=+1$ error requires at least one of 127 bad actions to beat the unique good one. The union bound gives $127F_{95,95}(e^{-0.8})$. For $\sigma=-1$ the unique bad action must beat even a particular fixed good action, giving at most $F_{95,95}(e^{-0.8})$. The fair-sign average is at most
$$
64 F_{95,95}(e^{-0.8})\approx0.00396050<0.021078.
$$
This feasible menu policy also belongs to the cube class. The comparison is strict even against optimal use of the purchased archive.

**Numerical verification.** For independent $\chi^2_k$ energies the first energy divided by their sum has the $\mathrm{Beta}(k/2,k/2)$ law by the Gamma change of variables in §2.1. The comparison error is its probability below $1/(1+e^{2b})$. For odd $k$ one can check both CDF values by a finite recurrence. Substitute $x=(1-\sin\theta)/2$ in the beta integral and put $I_m(z)=\int_z^{\pi/2}\cos^m\theta\,d\theta$. Then
$$
F_{k,k}(e^{-2b})=\frac{I_{k-1}(\arcsin(\tanh b))}{2I_{k-1}(0)},\qquad
I_m(z)=\frac{(m-1)I_{m-2}(z)-\sin z\cos^{m-1}z}{m}.
$$
The recursion follows by parts for $m\ge2$ with $I_0(z)=\pi/2-z$. It gives $0.06624852<e<0.06624853$ and $0.00396049<64F_{95,95}(e^{-0.8})<0.00396050$. The checker also accepts a two-call target budget. In that boundary case it uses $Y^2$ at each group, unbiased because the target mean is known to be zero, with one degree of freedom per side.

### 7.4. Repeated use against adaptive menu search

Condition on $\sigma=+1$, even allowing direct to know this sign. Then $G$ is uniform over $L$ groups. Run the policy with its own randomization on an auxiliary simulator that returns independent $N(0,e^b)$ draws everywhere. The entire auxiliary path, including its final choice, is independent of $G$. Couple real and auxiliary draws by common standard normals until the first query to $G$. Before this time both histories and hence actions agree. If $G$ lies outside the union of queried groups and the final guess on the auxiliary path, the real path agrees throughout and fails. Conditional on that path at most $C+1$ groups are covered. Dropping the nonnegative error for the negative sign gives, with $[x]_+=\max(x,0)$,
$$
\frac{D_K(C)}{\Delta}\ge\frac12\left[1-\frac{C+1}{L}\right]_+ .
\tag{31}
$$
At $L=128$ the bound is $0.18359375$ at $H=256$ ($C=80$) and $0.06640625$ at $H=156$ ($C=110$). Both exceed $0.066249$. Equations (26)–(28) and the strict one-use comparison now give $2\le H^\star_{\rm menu}(m_\le)\le156$.

### 7.5. Unrestricted cube probes

**An information bound.** Continue with $L=K=128$ and reveal $\sigma=+1$ to direct. A correct menu choice identifies $J'$ exactly. Let $\mathcal H_{t-1}$ be the history before probe $X_t$, including any independent seed. At any realized history and probe $x$, let $Z=b\chi_{J'}(x)$ have its current conditional law. The observation has conditional mean zero and variance $E e^Z$. A Gaussian maximizes differential entropy at that variance, as follows by nonnegativity of relative entropy to the matching Gaussian (Jensen applied to the log density ratio). Given $J'$ the entropy is $\tfrac12\log(2\pi e)+Z/2$. Subtracting its conditional expectation gives
$$
I(J';Y_t\mid\mathcal H_{t-1},X_t=x)
\le\tfrac12(\log E e^Z-EZ)\le b^2/4 .
$$
The last step is Hoeffding's lemma. Indeed $f(u)=\log E e^{uZ}$ has $f(0)=0$, $f'(0)=EZ$, and $f''(u)$ equal to the variance under the exponential tilt. Since $Z^2=b^2$, this variance is at most $b^2$. Integrating twice up to $u=1$ bounds $f(1)-f'(0)$ by $b^2/2$.

The action kernel contributes $I(J';X_t\mid\mathcal H_{t-1})=0$. The seed is independent and the chain rule gives $I(J';\mathcal H_C)\le Cb^2/4$. Include final randomization in the seed. If $p_+$ is conditional error for the positive sign, adjoining the error indicator costs at most $\log 2$ in entropy. On success the decision determines $J'$ and on failure at most $K-1$ alternatives remain. Thus Fano's inequality gives
$$
\log K-I(J';\mathcal H_C)=\operatorname{Ent}(J'\mid\mathcal H_C)
\le \log 2+p_+\log(K-1)\le\log 2+p_+\log K .
$$
Restoring the sign probability and dropping the other sign's error yields
$$
\frac{D_K^{\rm cube}(C)}{\Delta}\ge
\frac12\left[1-\frac{C b^2/4+\log 2}{\log K}\right]_+ .
\tag{32}
$$
For grouped menus the same argument targets $G$ with entropy $\log L$ since $I(G;\mathcal H_C)\le I(J';\mathcal H_C)$. At $L=128$, (32) gives $0.09881256$ at $H=256$ ($C=80$) and $0.06995866$ at $H=220$ ($C=87$), to eight decimal places. Both strictly exceed the fixed policy's upper bound.

**A constructive direct upper bound.** Take $C$ iid uniform cube rows, observe them and their raw responses, decode the full signed support by MAP under its uniform prior and return any optimal action for that hypothesis. A wrong action requires a decoding error. Write $u=\operatorname{sech}(0.4)^{1/2}$. For the same support and opposite sign each probe has affinity $u$ by §6.1. For a different support with either sign, the observed characters agree after signing with probability $1/2$ by the row lemma. The conditional affinities are one on agreement and $u$ on disagreement, averaging to $(1+u)/2$. Independence raises each affinity to power $C$. The likelihood comparison bound of §3.1, summed over one opposite sign and $2(D-1)=254$ other candidates, gives
$$
\frac{D_K^{\rm cube}(C)}{\Delta}
\le u^C+254\left(\frac{1+u}{2}\right)^C .
\tag{33}
$$
At $H=26$ ($C=504$) the right side is $0.0151598922\ldots\le0.015160<0.021078$, below (30). Monotonicity and the $H=220$ lower bound establish $27\le H^\star_{\rm cube}(m_\le)\le220$. Neither bracket identifies an exact optimum. Shared random shocks across probes, online learning across clients or additional target information would require new bounds.

### 7.6. Inheritance, timing and a cheaper archive

For any $L$, define the zero-inheritance risk in gap units by
$$
a_0(L)=e+\left(\tfrac12-e\right)\frac{L-2}{L}.
$$
At $L=128$, write $a_0=a_0(128)$. Then (29) is affine in inheritance,
$$
\frac{R_A(\rho)}{\Delta}=a_0-s\rho,\qquad
a_0(128)\approx0.4932226332,\qquad
s=\left(\tfrac12-e\right)\frac{126}{127}\left(\frac{127}{128}-P_g\right).
$$
The archive bound gives $s>0$. A direct rule testing two uniformly chosen distinct groups with the same comparison has risk $a_0$ in gap units. All direct risks for fixed rules are independent of $\rho$ by the marginal target law. Against normalized direct risk $d$, transfer wins exactly when $\rho>(a_0-d)/s$, with equality a tie and $\rho$ confined to $[0,1]$. Substituting the upper bound on $P_g$ gives a lower bound on $s$. With the respective direct lower bounds at $H=256$ the resulting sufficient strict cutoffs are approximately $0.72517016$ and $0.92373299$. Thus $\rho\ge0.726$ suffices for menu probes and $\rho\ge0.924$ for cube probes.

For delayed access let offline capacity expire before the independent menu reveal and suppose no target simulation is available until then. Take $p A_{\rm off}=\Delta$, $\rho=1$. Uniform guessing costs $0.5\Delta$ on average by sign symmetry, so even eliminating all direct regret in one use cannot recover the price. In four uses (31) at $C=B_t=32$ gives $D_K(32)/\Delta\ge0.37109375$. Using (29) with the conservative bound from §7.2, net value in units of $\Delta$ is at least
$$
4\left[0.37109375-e-\left(\tfrac12-e\right)\frac{126}{127}(1.60\times10^{-19})\right]-1
\ge0.21938.
$$
This prices expiring capacity separately from the advance-access comparison.

For a cheaper advance-access witness take $M=12$, still at $L=128,\rho=1$. Then $A_{\rm off}=3072$ and $C_{64}=80$. Substituting $127(K_T A_0^n)^{12}<0.000756$ for the group error bound in (29) gives $R_A/\Delta\le0.066574<0.067005$, below both direct lower bounds at $C=80$. The 48-source construction makes no claim of optimal archive size.

### 7.7. Matched two-group falsifier

Keep $K=D=128$, $B_t=32$, $M=48$, $B_s=256$, $r_s=8$, $b=0.4$ and any $\rho\in[0,1]$. Set $L=2$ and fix a representative $x_1$ of the first group. Every pair has opposite characters in the two groups. Write $U=\sigma\chi_{J'}(x_1)$. The fresh fair sign makes $U$ fair and independent of the joint archive and $J'$. The menu log variances are $(bU,-bU)$ by group. Thus conditional on any archive, the full menu response law, including independent repetitions and the identity of the optimal group, is unchanged.

A direct menu rule can simulate an independent archive as internal randomization and run any archive-assisted menu rule. Conditional on $U$, the action and response kernels match successively at every history. This reproduces the joint law of decision and loss. The invariant archive law is free of the nuisance scales.

Even an archive rule using cube probes can be matched. Simulate the archive and a synthetic target support $\widetilde J'$ jointly from their marginal law, independently of the real $U$. For each requested $x$, make one real call to the first group if $\chi_{\widetilde J'}(x)\chi_{\widetilde J'}(x_1)=1$ and to the second otherwise. The returned log variance is $bU\chi_{\widetilde J'}(x)\chi_{\widetilde J'}(x_1)$, exactly the law required with synthetic sign $U\chi_{\widetilde J'}(x_1)$. This sign is fair conditional on the synthetic archive and support. Fresh innovations reproduce the transcript by induction, and the optimal menu group still depends only on $U$.

Consequently direct at $B_t$ is at least as good as any archive-assisted rule. Transfer can ignore the archive, so optimal incremental information value at equal online capacity is exactly zero. The fixed rule has $R_A/\Delta=a_0(2)=e$ by (29), without requiring that this rule be optimal. Since $C_H\ge B_t$, strict acquisition advantage is impossible at every horizon, including sunk capacity. This completes the proof.

## 8. Prior-art differentiation matrix

The comparison is by statistical experiment, estimand and decision constraint. It makes no priority claim for a distribution, correction technique, scheduling objective or regression method.

**Profiling and invariance.** For a fixed polarity the full likelihood at task scale $\lambda$ is proportional to
$$
\lambda^{-T}\exp\left(-a\epsilon b\sum_i v_i-\frac a\lambda\sum_i y_i e^{-\epsilon b v_i}\right).
$$
Its maximum at $\hat\lambda_\epsilon=n^{-1}\sum_i y_i e^{-\epsilon b v_i}$ gives (2) up to a factor independent of the column and polarity. Thus the invariant likelihood coincides up to factors with profiling at fixed polarity. A sum of profile likelihoods need not equal the profile of the mixture. When the two unique maximizing scales differ, no single scale maximizes both components, and profiling their fair mixture gives a strictly smaller value than averaging their maxima.

| Reference | Established object or method | Specific result here and its boundary |
|---|---|---|
| [Breslow & Lin (1995)](https://doi.org/10.1093/biomet/82.1.81), [Lee & Nelder (1996, JRSS-B)](https://academic.oup.com/jrsssb/article/58/4/619/7027935), [Ning, Hui & Welsh (Statistica Sinica, preprint SS-2023-0343)](https://www3.stat.sinica.edu.tw/statistica/fp/SS-2023-0343.html) | Small-dispersion bias under canonical links, hierarchical likelihood, and penalized quasi-likelihood asymptotics with growing cluster counts and sizes. | Proposition 1 fixes one variance observation per site and known latent variance. For the fixed-shape Gamma log link the limiting joint-mode intercept shift is strictly negative for every $t>0$, including in mean. |
| [Katsevich (2023)](https://arxiv.org/abs/2306.07262) | High-dimensional Laplace error analysis and a general skew correction. | The joint Hessian gives a specific intercept correction with residual $(a+1)t^3/6+O(t^4)$ after the site limit. Kurtosis mismatch can restore a linear term. |
| [Chow (2022)](https://arxiv.org/abs/2201.11013), [equations (2.4)–(2.6)](https://arxiv.org/pdf/2201.11013#page=5) | Scaled Dirichlet family, common scaling invariance and normalized Gamma construction. | Theorem 1B calculates the fair-sign mixture deficit and its localized optimum. Theorem 1C bounds the cost of discarding the total. The profiling identity above is componentwise. |
| [Wang & Chen (2016)](https://www.informs-sim.org/wsc16papers/029.pdf), [Goos, Tack & Vandebroek (2001, JSPI)](https://doi.org/10.1016/S0378-3758(00)00156-7) | Smoothed variance estimates and simulation allocation for stochastic kriging prediction, and optimal designs using sample variances to estimate a variance function. | Theorems 1 and 1B discriminate a common Walsh support under random task polarity and quantify the leading penalty for removing each task scale. |
| [Binois, Huang, Gramacy & Ludkovski (2019)](https://arxiv.org/abs/1710.03206), [Sun, Apley & Staum (2011, Operations Research)](https://ideas.repec.org/a/inm/oropre/v59y2011i4p998-1007.html) | Lookahead choice between new sites and replicates for GP emulation, and bounded inner replication for estimating the variance of a conditional expectation. | Under a common pair-affinity criterion, equal depth on iid rows has two distinct limit orders. Fixed-column aliasing and conditioning on realized rows delimit the result. |
| [Lanteri, Leorato, López-Fidalgo & Tommasi (JRSS-B, 2023)](https://academic.oup.com/jrsssb/article/85/2/315/7056753), [Li, Liu & Ying (2016 revision, Annals of Statistics 2018)](https://doi.org/10.1214/16-AOS1532) | Discrimination designs for detecting heteroscedasticity via local test power, and composite Chernoff indices for tests between parametric families. | Here both rivals have active variance supports. The fixed-signal proof controls the polarity mixture and the cost of eliminating scale explicitly, including a uniform finite-budget bound. |
| [Hong, Fan & Luo (2021)](https://link.springer.com/article/10.1007/s42524-021-0152-6), [Hong & Jiang (2019, APJOR)](https://ideas.repec.org/a/wsi/apjorx/v36y2019i06ns0217595919400153.html) | Fixed-precision and fixed-budget ranking and selection, and offline simulation for online decisions. | Proposition 2 treats competitive direct selection as the opportunity cost of reusable data and states the menu timing needed to spend those calls. |
| [Hu, Xu, Chen & Hu (EJOR, online 2024, issue 2025)](https://doi.org/10.1016/j.ejor.2024.11.049), [Liu et al. (2022, IISE Transactions)](https://doi.org/10.1080/24725854.2021.2018739), [Keslin et al. (2023 submission, Operations Research 2025)](https://doi.org/10.1287/opre.2023.0378) | GP-based optimal computing budget allocation for correct selection, offline simulation with constrained online use, and contextual selection from offline designs. | Proposition 2 fixes the direct class. Theorem 3 bounds its infimum for both menu and cube probes, with the same online information across deployments. |
| [Goh & Hall (2013)](https://doi.org/10.1287/mnsc.1120.1653) | Robust satisficing for project cost control and crashing with partial duration information and tail-risk criteria. | Our economic comparison concerns buying simulation information for a future menu. It assumes a specified loss and policy class. |
| Bertsimas, Natarajan & Teo (2006), [order statistics](https://doi.org/10.1017/S0269964806060414) and [persistence](https://doi.org/10.1007/s10107-006-0710-z) | Moment bounds on expected order statistics and a marginal-moment model for inclusion in optimal solutions. Their [project scheduling report (2002)](https://dspace.mit.edu/entities/publication/f9fcc1eb-1296-45e0-a2d9-99a4ee47880e) bounds expected completion and tardiness. | Section 5 constructs two explicit worlds with the same action moments and opposite optimal tail decisions. It makes no extremal moment-bound claim. |
| [Peng & Chen (2026)](https://www.sciencedirect.com/science/article/abs/pii/S0926580526001986) | Deep prediction and guided evolutionary search over expected makespan, energy and makespan CVaR. | Our decision boundary compares historical and direct simulation budgets. The allocation results alone give no scheduling-performance guarantee. |
| [Khayyer, Kennedy & Vinel (TOP, online 2025, issue 2026)](https://doi.org/10.1007/s11750-025-00702-5) | Stochastic kriging predicts CVaR across inputs using extreme value estimates of tail risk and estimation variance. | Section 5.6 isolates the ambiguity of tail decisions based only on action means and variances. Direct tail observations can distinguish the two worlds. |
| [Troop, Godin & Yu (JRFM, 2022)](https://doi.org/10.3390/jrfm15040172) | Fixed-budget best-arm identification by CVaR uses extreme value estimation with automated threshold selection. | Proposition 2 separates advance from delayed menu access, which determines how many calls a target-only selection rule can spend. |
| Two-step expected shortfall (ES) regression, [Barendse](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2937665), [He, Tan & Zhou (2023), §2.2](https://academic.oup.com/jrsssb/article/85/4/1223/7198207), [Patton, Ziegel & Chen (2019)](https://arxiv.org/abs/1707.05108), [Dimitriadis & Bayer (2019)](https://arxiv.org/abs/1704.02213) | Barendse's quantile step followed by orthogonal-score ES estimation and its robust extensions are distinct from the related joint quantile–ES models of Patton and coauthors and Dimitriadis and Bayer. | Section 5 proves cancellation for a recalibrated **single residual multiplier** and exhibits its tail-shape failure. Direct conditional ES regression is a relevant competitor. |
| **Acquisition economics**. [Offline best-arm identification (2023)](https://arxiv.org/abs/2306.09048), [Yang et al. (2025, biased offline data)](https://proceedings.mlr.press/v286/yang25b.html), [Active anomaly detection (2014)](https://arxiv.org/abs/1403.1023), [Expected Net Benefit of Sampling (ENBS, 2020)](https://doi.org/10.1016/j.jval.2020.01.004) | Offline data for arm identification, possible bias in that data, adaptive search for an anomalous location, and the value of sample information net of research costs. | Theorem 3 couples common-support recovery to a fresh polarity and a priced deployment frontier. A fixed policy's gain can be negative. Optimally used information has nonnegative gross value at equal online capacity because the buyer can ignore it. |

## Appendix A. Conditional-design fixed-signal rate corollary

**Corollary.** In Theorem 1C fix $b>0$, integer $r\ge2$, $M\ge1$ and $D\ge2$. For each task use successive prefixes of one infinite iid sequence of uniform design rows, independent across tasks. Let $P_e(X)$ be the minimum support error conditional on the observed designs, averaging over the uniform support, independent fair task polarities and responses. For either known-scale or scale-invariant observations, almost surely,
$$
\boxed{\lim_{n\to\infty}\frac{-\log P_e(X)}{Mnr}
=\frac{r-1}{4r}\log\cosh b .}
\tag{A.1}
$$

**A common design event.** For every task, every distinct pair of characters $v,w$ and every fixed $\epsilon,\epsilon'\in\{-1,1\}$, the four joint values of $(\epsilon v_i,\epsilon'w_i)$ have frequencies tending to $1/4$ by the row lemma and the strong law. There are finitely many such events. Fix any design in their probability-one intersection. In particular each task has $n/2+o(n)$ mismatches and $n/4+o(n)$ of each mismatch orientation. All subsequent probabilities condition on this design.

**Error lower bound.** Reveal the scales and realized task signs, taking the same revealed sign under both support hypotheses in each task. Any original decision can still be implemented. For any two supports let $p_0,p_1$ be the resulting product densities, with known scales divided out. A matching row contributes affinity one and a mismatch contributes $\operatorname{sech}^{a}b$ by (9). Thus
$$
\mathcal A_X=\int\sqrt{p_0p_1}
=\exp\{-Mna\log\cosh(b)/2+o(n)\}.
$$
Under the geometric-mean law $Q$ with density $\sqrt{p_0p_1}/\mathcal A_X$ the rows remain independent. Matching rows have zero log ratio. On either mismatch, the rescaled observation $Y$ has tilted law $\mathrm{Gamma}(a,a\cosh b)$ by multiplying the roots. The two log ratios are $\pm2a(Y\sinh b-b)$, with opposite means $\pm2a(\tanh b-b)$ and common finite variance $4a\tanh^2 b$. Their count difference is $o(n)$ per task. Since $M$ is fixed, the total log ratio $L=\log(p_0/p_1)$ satisfies
$$
E_Q L=o(n),\qquad \operatorname{Var}_Q L=O(n),\qquad
E_Q|L|\le |E_Q L|+\sqrt{\operatorname{Var}_Q L}=o(n).
$$
As in §3.2, $\int\min(p_0,p_1)=\mathcal A_X E_Q e^{-|L|/2}\ge\mathcal A_X e^{-E_Q|L|/2}$. The finite sets of hypotheses and signs allow a common $o(n)$ bound. Applying the ordering inequality of §3.2 and averaging over the revealed signs yields
$$
P_e(X)\ge\frac{D-1}{D}\exp\{-Mna\log\cosh(b)/2-o(n)\}.
$$

**Error upper bound.** For one task and any two fixed signs (now possibly different), shift the second log scale by $z$ as in §3.1. Write $A_{n,X}(z)$ for the full fixed-sign product affinity. By (9),
$$
\frac1n\log A_{n,X}(z)
=-\frac a n\sum_{i=1}^n
\log\cosh\!\left(\frac{z+b(\epsilon'w_i-\epsilon v_i)}{2}\right).
$$
On $[-2b-1,2b+1]$ this expression is a linear combination of four bounded continuous functions with the four empirical frequencies as coefficients. The sup norm of its difference from the limit is bounded by the sum of their sup norms times the absolute frequency errors. Hence convergence is uniform to
$$
f(z)=-\frac a2\log\cosh(z/2)
-\frac a4\log\cosh(z/2+b)-\frac a4\log\cosh(z/2-b).
$$
This function is even and strictly concave since $(\log\cosh x)''=\operatorname{sech}^2 x>0$. Its unique maximum is $f(0)=-(a/2)\log\cosh b$. Known scale uses $z=0$. For the invariant experiment factor the conditional Gamma total as in §3.1 with $X$ fixed. The bound $|\delta|\le2b$ holds for every proportion vector. For $I=[-2b-T^{-1/2},2b+T^{-1/2}]$ the same integration gives
$$
\mathcal A_X^{\rm inv}
\le \frac{e^{1/8}\sqrt T}{2}\int_I A_{n,X}(z)\,dz
\le e^{1/8}(1+2b\sqrt T)\exp\{n f(0)+o(n)\},
$$
where $I$ lies in the compact interval for all sufficiently large $n$. The $O(\sqrt T)$ factor costs $O(\log n)=o(n)$ in log units. Mixing the two signs costs at most a factor two per task, multiplying independent tasks adds the exponents, and the MAP union bound costs at most $D-1$. These fixed factors give
$$
P_e(X)\le\exp\{-Mna\log\cosh(b)/2+o(n)\}.
$$
The bounds agree after taking negative logs and dividing by $Mnr$, since $a/(2r)=(r-1)/(4r)$. This proves (A.1).

**Design control.** Across fixed depths the conditional rate strictly increases with $r$, while the design average in (8) can favor a shallower depth. Indeed $(1+\operatorname{sech}^a b)/2>\operatorname{sech}^{a/2} b$ by the strict arithmetic–geometric mean inequality, so (8) is strictly smaller than (A.1). To see the role of rare poor designs, choose a rate $c$ strictly between the two. By (A.1), $\Pr_X\{P_e(X)>e^{-Mnrc}\}\to0$. The remaining designs contribute at most $e^{-Mnrc}$ to $E_X P_e(X)$, a vanishing fraction of that expectation by (8). The fixed-$r$ proof supplies no optimizer for growing $r$. A buyer must specify whether rows are drawn afresh with performance priced before the draw, already realized and observed, or subject to deliberate design as in §2.4.
