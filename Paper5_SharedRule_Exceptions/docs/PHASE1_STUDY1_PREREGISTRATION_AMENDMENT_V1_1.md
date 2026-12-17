# Study 1 preregistration amendment v1.1

**Frozen before evaluation on 17 December 2026, with 0 `eval` roots executed.**
This amends only the treatment of one stress control under Sections 2 and 6 of
the [v1.0 preregistration](PHASE1_STUDY1_PREREGISTRATION.md).

## Dry preflight and decision

At commit `259f6cf88d4341160301aa172c8fdf2d971b0781` the eight-root-per-cell
dry preflight on `node001`–`node006` completed 148/150 cells in about two minutes.
Only Panel D `unequal` cells `P5-113` (zero flips) and `P5-115` (one flip)
failed to finish. Both stalled in the unbounded `TwoStageExceptionSolver-v1`
inspection. The finite preflight identifies the symptom. The model calculation
below establishes divergence of expected cost.

**Frozen rule.** Exactly when `panel == "D" and noise == "unequal"`, replace
stochastic execution of `TwoStageExceptionSolver-v1` by its analytical result
on every root. Require a certificate that both upper log-drift endpoints are
strictly negative before doing so. No timeout, cap, partial path, imputation
or replacement root is permitted. The frozen solver and `study1_prereg.py`
remain unchanged. The matrix retains 150 cells, 125,952 cell–root pairs and SHA-256
`911ad42d0a54f2649f8c5cc9e8e5ce35866704e505f09069a1e52e29cfc8fc98`.
Each affected cell retains 512 evaluation roots, for 1,024 analytical arm
records in total. All other cells, tuning rules and primary contrasts stand.

On the same preregistered seeds, execute all eleven other arms normally,
including `TwoStageGapTilt`, `DirectBinaryMinimax`, `DirectAdaptiveRaceCRN`,
`DirectAdaptiveRaceCRN-unrounded`, `PooledPlusLocalOverride`, `ContextualRS`,
`FitOnly`, `CleanOnly`, `ZeroSampleFirst`, `ZeroSampleFair` and `BestDevFixed`.
Keep the nominal sampling cost $\Delta^2$ per block and terminal loss
$(x/M)\sum_j(\Delta_j/\Delta)\mathbf1_{\{a_j\ne\theta_j\}}$.
The unequal-gap results remain stress controls without exact-gap guarantees.

## Why the linear sweep can run forever

Here $M=64$, $r=1$, $x=64^3$, $\Delta=1/5$ and $\alpha_F=1/20$.
The v1 gate selects a 665-block fit followed by inspection at $y=xr/M^2=64$.
The true binary gaps alternate between $1/20$ and $7/20$ before relabeling,
leaving 32 weak coordinates in every world. Given the world and any fit, fresh
signs $U_i=\hat s_jY_i$ have mean $\mu=\pm\Delta_j$ and are i.i.d. at site $j$.
Starting at one, $E_t^\pm=\prod_{i\le t}(1\pm\Delta U_i)$ stop at the first
$a_0 E_t^-\ge1$ or $b_0 E_t^+\ge1$, where
$a_0=\min(M/(2x),\alpha_F/M)=1/8192$ and $b_0=1/(2y)=1/128$.
Weighting the two outcomes gives
$$
g_\pm=E\log(1\pm\Delta U)
=\tfrac{1\pm\mu}{2}\log(1+\Delta)+\tfrac{1\mp\mu}{2}\log(1-\Delta)
=\tfrac12[\log(1-\Delta^2)\pm\mu\ell],\qquad
\ell=\log\frac{1+\Delta}{1-\Delta}>0.
$$
Thus $\max(g_+,g_-)<0$ exactly when
$$
|\mu|<\Delta_{\rm crit}(\Delta)=\frac{-\log(1-\Delta^2)}{\log((1+\Delta)/(1-\Delta))}.
$$
At $1/5$ this is $-\log(24/25)/\log(3/2)=0.1006794264\ldots>1/20$.
The following outward decimal endpoints are exact rational bounds for
$\mu=1/20$. Reversing the fitted sign interchanges the drifts.

| Quantity | Lower | Upper |
|---|---:|---:|
| $\Delta_{\rm crit}$ | 0.1006794264264169 | 0.1006794264264170 |
| $g_+$ | -0.01027436955742346 | -0.01027436955742345 |
| $g_-$ | -0.03054762496283168 | -0.03054762496283167 |

The strong law sends both unstopped products to zero almost surely.
To bound early exits, each square-root product is a nonnegative supermartingale.
Its mean multiplier is at most $(21\sqrt{6/5}+19\sqrt{4/5})/40<1$,
since $4090+798\sqrt{24}<8000$ using $\sqrt{24}<4.899$.
Ville's inequality and a union bound give conditional probability of either
exit at most $\sqrt{a_0}+\sqrt{b_0}<0.1$ on each fresh weak coordinate.
Iterating over the 32 required weak exits gives completion probability
strictly below $10^{-32}$. Thus the policy has positive probability of infinite sampling,
infinite expected blocks and infinite expected risk. Individual paths can
still exit. For example, exactly 234 truth-favorable signs in the first 384
give $(6/5)^{234}(4/5)^{150}>8192$ and force exit by then, an event of
probability $\binom{384}{234}21^{234}19^{150}/40^{384}>10^{-4}$.
The single-coordinate non-exit probability therefore lies strictly between
$0.9$ and $0.9999$.

## Scope of the exception

In `binary` (including the `near` geometry), $V=\theta_jY$ has mean $\Delta$.
For `pair28`, `pair52` and `pair76`, take $\nu=0.28,0.52,0.76$ respectively.
The masses at $+1,-1$ are $(\nu+\Delta)/2,(\nu-\Delta)/2$ with the rest at zero. For `ampHalf`
and `hetero` the masses at $\pm v$ are $(1\pm\Delta/v)/2$ with $v=1/2$ or $1$.
All six laws give $|V|\le1$ and conditional mean $\Delta$. Concavity places
$\log(1+\Delta V)$ above its endpoint chord, so its conditional mean is at least
$f(\Delta)=[(1+\Delta)\log(1+\Delta)+(1-\Delta)\log(1-\Delta)]/2$.
Since $f(0)=f'(0)=0$ and $f''(d)=1/(1-d^2)\ge1$, favorable drift is at least
$\Delta^2/2>0$. The stronger unequal coordinates also have positive favorable
drift since $7/20>\Delta_{\rm crit}$.

For default `TwoStageGapTilt` the true-direction log increment is $\ell V$,
bounded above by $\ell$ with conditional mean $\ell\Delta_j>0$ for every
positive gap. If $T$ is the first exit and $q$ the true-direction level,
the decision to take visit $i$ precedes its draw. Hence
$$
\ell\Delta_j E(T\wedge k)
=E\sum_{i=1}^k\mathbf1_{\{T\ge i\}}\ell V_i
\le\log(1/q)+\ell
$$
for every $k$, including wrong exits. Monotone convergence gives finite
expected time and almost sure termination over the finite sweep and fit.
See also [Proposition 3B](theory_proofs_v1.md).

## Reporting

Every affected root, cell summary and study report identifies v1 with
`status="analytically_nonterminating"`, `analytical_expected_risk="inf"`,
`delta_nominal="1/5"`, `delta_true_min="1/20"`, `delta_crit_lower_bound`
and the enclosed drifts above in `drift_certificate`. The reason is
`fixed_linear_bet_negative_drift_both_barriers`. Per-root blocks, costs, loss and risk are
`null`. Zero method timers denote omitted execution. Exclude this arm from
sample means and minimum ties. `nonterminating_roots` counts analytical
records, never observed failures. Both profile and full reports expose
`analytical_nonterminating_arms`. Keep pre-amendment artifacts separate
because the runner and certificate hashes participate in run and tuning IDs.
