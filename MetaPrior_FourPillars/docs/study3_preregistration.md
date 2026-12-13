# Study 3 preregistration — When is an archive worth acquiring?

**Study ID** `metaprior_paper4_study3_v1`

At a fixed menu size and online budget, how much shared structure must survive for the fixed archive procedure to beat the best named direct rule that knows the observation law? The [Round 7 ruling](../workflow/03_diagnosis/batch_007_mmlib100_dev_gate_execution/attachments/Paper4_R7_Ruling.md) §§9–13 and §15 items 4–5 fix this final bounded study. Equation numbers below refer to the [theory proofs](theory_proofs_v1.md).

**Primary comparison.** Advance access, menu-only queries, $M=48$, $L=128$, $H=64$, $C=224$, $\rho=0.9$. Compare the archive risk bracket with the simultaneous interval for the best named menu control. Report one unrestricted-probe sensitivity at exactly the same point. The risk curve and uncertainty remain the scientific result if the primary is unresolved. Only the analytical bounds below support conclusions about all admissible direct policies.

## Experiment and loss

There are $K=128$ menu actions, $D=128$ prespecified disjoint Walsh pairs and $d=256$ coordinates. For $x\in\{-1,+1\}^{256}$ and $0\le j<128$, set $\chi_j(x)=x_{2j}x_{2j+1}$. Draw the archive pair $J$ uniformly. A target inherits $J'=J$ with probability $\rho$ and otherwise draws $J'$ independently and uniformly, allowing coincidence. Draw a fresh independent fair sign $\sigma\in\{+1,-1\}$ once per target. Each paid query returns an independent raw observation conditional on the hidden state and query,

$$
Y\mid J',\sigma,x\sim N(0,\exp[\sigma b\chi_{J'}(x)]),\qquad b=0.4.
$$

Both competitors know the law, the zero mean and the revealed menu. Neither receives any other deployment's target history. Each deployment starts with a fresh target oracle and policy state.

Use $L\in\{2,8,32,128\}$. For every draw, permute pairs and menu actions independently and reduce modulo $L$ to obtain balanced maps $g,h$ to $0,\ldots,L-1$. Each class has $128/L$ members. At $L=128$ relabel both maps by $g^{-1}$ so a class index is its physical pair. Encode the seven bits of action $k$ as signs in the first coordinates of the first seven pairs, with remaining first coordinates $+1$. Set

$$
x_{k,2j+1}=x_{k,2j}\big(1-2\mathbf1\{g(j)=h(k)\}\big).
$$

Verify row distinctness and all pair products. Collapse equal character vectors into exactly the $L$ classes of $h$ **before** menu selection. Direct rules can query representatives of these classes. Both competitors may return any menu group, including an untested one. A cube probe can be any binary sign vector, but the final choice remains on the menu.

Write $j^\star=g(J')$. With $\sigma=+1$, only $j^\star$ has low variance $e^{-b}$. With $\sigma=-1$, only $j^\star$ has high variance $e^b$. The two Gaussian 95% CVaRs differ by

$$
\Delta=\frac{\phi(\Phi^{-1}(.95))}{.05}\big(e^{b/2}-e^{-b/2}\big).
$$

Report risks in units of $\Delta$. Each draw's regret is 1 if the returned group has high variance and 0 otherwise. The marginal $J'$ is uniform for every $\rho$. Estimate each direct risk once and reuse it for the full inheritance curve.

## Archive policy and analytical integration

Use independent source tasks with common support $J$, independent fair task signs, iid uniform observed cube designs and arbitrary positive task scales. Each source costs $B_s=256$ calls at replication depth $r_s=8$, so $n=32$, $a=(r_s-1)/2=3.5$ and $T=na=112$. Pay $A_{\rm off}=MB_s=12{,}288$ for $M=48$. Retain the cheaper $M=12$ reference at $A_{\rm off}=3{,}072$ by equation (7).

Decode one pair by invariant MAP using unbiased sample variances. For each task divide its variances by their sum to get proportions $p_i$. For candidate column $v_i=\chi_j(x_i)$, mix the two **whole-task** likelihoods from equation (2) with equal weights,

$$
L_{v,\epsilon}=\exp(-a\epsilon b\textstyle\sum_i v_i)
  \left(\textstyle\sum_i p_i e^{-\epsilon b v_i}\right)^{-T},
\qquad \epsilon\in\{+1,-1\}.
$$

Sum log mixture likelihoods across tasks. Multiplying each task's variances by its own positive factor cancels in the proportions. After menu reveal, spend $B_t=32$ raw target calls, 16 in the predicted group and 16 in a uniformly chosen distinct group. Choose the smaller unbiased sample variance.

Let $F_{\nu,\nu}$ be the F CDF and define

$$
e=F_{15,15}(e^{-0.8}),\quad f_L=(1/2-e)\frac{L-2}{L-1},\quad
u_L=1-1/L,\quad a_0(L)=e+f_Lu_L .
$$

If either tested group is special, the comparison error is $e$. Given a wrong first group, the second also misses with probability $(L-2)/(L-1)$ and then the fair sign gives average regret $1/2$. Thus for archive group error $P_g=\Pr\{g(\widehat J)\ne g(J)\}$ the exact normalized risk is

$$
r_A(\rho,P_g)=R_A/\Delta=e+f_L[\rho P_g+(1-\rho)u_L]
             =a_0(L)-f_L(u_L-P_g)\rho .
$$

Use the random-design upper bound of Theorem 1C, equation (7), for **each** archive size,

$$
A_0=\frac{1+\cosh(b)^{-a}}2,\qquad K_T=2e^{1/8}(1+2b\sqrt T),\qquad
0\le P_g\le P_e\le U_M=\min\{1,(D-1)[K_T A_0^n]^M\}.
$$

The transfer bracket is $[r_A(\rho,0),r_A(\rho,U_M)]$. Integrate over archive uncertainty this way throughout. The decoder check contributes no estimates to the bracket.

## Access, costs and prespecified cells

Use $\rho\in\{0,0.5,0.75,0.9,1\}$ and the continuous crossing calculation below. With advance access the direct rule can spend $C_H=B_t+\lfloor A_{\rm off}/H\rfloor$ calls per deployment. Discard the remainder. At infinite horizon the increment vanishes.

| $H$ | 1 | 4 | 16 | 64 | 256 | $\infty$ |
|---|---:|---:|---:|---:|---:|---:|
| $C_H$ for $M=48$ | 12,320 | 3,104 | 800 | 224 | 80 | 32 |
| $C_H$ for $M=12$ | 3,104 | 800 | 224 | 80 | 44 | 32 |

Report the full advance grid. Apply analytical bounds at every horizon. Leave unsolved cells as intervals. The cheaper reference uses its own capacity and the same direct evidence wherever $(L,C)$ coincides. It creates no new simulation cells.

**Delayed access.** Finish constructing the archive before drawing an independent random balanced partition and assigning the action labels. No target simulator is available before this reveal. Offline capacity expires. Both competitors have 32 target calls. Use the $C=32$ evidence for this **one coupled timing calculation**. Relabeling the balanced classes leaves the marginal direct experiment unchanged.

Let $D_K(C)$ denote the optimal expected direct regret. At delayed access report $G=D_K(32)-R_A$, the per-offline-call price ceiling $HG/A_{\rm off}$ and net value $HG-pA_{\rm off}$. For a sunk archive $p=0$. For the illustration $pA_{\rm off}=\Delta$, normalized net value is $H(G/\Delta)-1$. A positive $G$ gives weak payback at $\lceil\Delta/G\rceil$ deployments and strict payback at $\lfloor\Delta/G\rfloor+1$. If $G\le0$, no finite positive-price payback exists. Propagate the risk bounds through the economics, using the larger gain for earliest possible payback and the smaller for guaranteed payback. The best named rule gives an upper bound on the optimum. Its risk alone cannot certify a gain over the optimum.

## Direct controls and observation discipline

Include `matched_target_only` in every comparison. Choose two distinct groups uniformly, draw 16 times per group and use the smaller unbiased sample variance. Ignore extra capacity. Its risk is exactly $a_0(L)$ with zero Monte Carlo error.

The stochastic family contains **29 risks**. At each of the nine menu cells $L\in\{8,32,128\}$ crossed with $C\in\{800,224,32\}$, evaluate the three menu rules below. At $L=128,C=224$ evaluate the two additional cube rules. The unrestricted comparison takes the minimum over **all six** controls, using the same three menu risks and exact control. There is no other stochastic comparison.

For each cell use 16,384 independent outer draws indexed by $w=0,\ldots,16383$. Pair the rules within each draw on the hidden state, menu and frozen tie order. The cell ID `L{L}_C{C}` is shared by menu and cube at `L128_C224`. Shard membership, visit order across groups and Python's process hash have no role.

Hash the five-field address `[study_id, mode, cell_id, outer_draw, stream_type]` as a compact UTF-8 JSON array with SHA-256, using an integer draw index and no spaces between fields. Use the first 16 bytes as a little-endian Philox key and the query index as the counter. The only modes are `smoke` for wiring and test helpers and `official` for the frozen execution and its replay. The mode separates every stream, including menus, hidden states, tie orders and both decoder sizes.

**Pre-audit disclosure.** The local wiring check used the superseded four-element draft address `[study_id, cell_id, outer_draw, stream_type]`. It exposed the first 32 draft outcomes for each of the 29 risks and all 256 draft decoder outcomes for each archive size. The new five-field addresses separate both modes from that draft. Zero draws in the official namespace have been evaluated before the frozen cluster run. The full prespecified schedule remains unchanged.

Each observation uses one block of four 64-bit words. For a normal take $\Phi^{-1}((z+1/2)/2^{52})$, with $z$ the top 52 bits of the first word. A cube step uses the 256 bits of its policy block in little-endian order for iid probes or the first 128 bits indexed by pair for greedy ties, mapping 0 to $-1$ and 1 to $+1$.

* For the $t$-th visit to group $m$ starting at zero, use standard normal `menu_group_{m}` at index $t$. Every rule gets the same prefix for that group. Scale by $\exp[\sigma b(1-2\mathbf1\{m=j^\star\})/2]$.
* For both cube rules use `cube_obs` at step $t$, scaled by $\exp[\sigma b\chi_{J'}(x_t)/2]$. Use independent `cube_iid_probes` and `cube_greedy_tiebits` streams for policy randomness.
* Generate `group_order` as a uniform permutation from `tie_order` at index 0, independent of truth and observations. Freeze it for the draw. Resolve group ties in that order, after the explicit count tie-break for adaptive sampling. Treat differences within $10^{-14}$ as ties for probability comparisons only.
* Charge every call exactly once. No two calls within a policy share a shock. Reject call $C+1$. The five fixed policies use only public experiment parameters, the revealed menu or collapsed classes, the order, their own randomization and paid responses. Batched policies process response vectors with separate histories for each row. Behavioral tests vary hidden truth while holding paid responses fixed, poison unqueried draws and perturb other deployments. Python closures retain simulator state and provide no runtime sandbox against arbitrary custom code.

Use the uniform prior on all $2L$ hypotheses $(j,s)$, with signs $+1,-1$ in that order. For raw observation $y$ use

$$
\ell_{\rm low}=\tfrac12 b-\tfrac12y^2e^b,\qquad
\ell_{\rm high}=-\tfrac12 b-\tfrac12y^2e^{-b}.
$$

For a menu query of group $m$, the positive row uses $\ell_{\rm high}$ except at $j=m$, where it uses $\ell_{\rm low}$. Interchange the increments for the negative row. Both implementations keep the count $n_j$ and sum of squares $S_j$ for each group and totals $n,S$ for the deployment. Subtract the common all-high log likelihood. The two rows are $\delta_j=n_j b-S_j\sinh b$ and $nb-S\sinh b-\delta_j$, respectively. This gives identical log weights for identical group histories regardless of visit times.

For a cube query add $-sb\chi_j(x)/2-y^2e^{-sb\chi_j(x)}/2$ to each log weight. Normalize the whole array by log-sum-exp. For posterior masses $p_{j,s}$ the probability of low variance is

$$
q_m=\sum_jp_{j,-}+p_{m,+}-p_{m,-}.
$$

All five rules return an $\arg\max_m q_m$ over **every** group. Untested groups with identical histories have equal posterior probability.

1. `balanced_likelihood` visits `group_order[t % L]` for $0\le t<C$, truncating the last round.
2. `adaptive_likelihood` minimizes $|q_m-1/2|$ before each call. Prefer the fewest previous calls on a tie, then the frozen order. Update counts and posterior immediately.
3. `two_stage_race` spends $C_1=\lfloor C/2\rfloor$ calls as in the balanced rule. Rank by decreasing $q_m$ and retain the top $F=\min(8,L)$. Restart round-robin at the first finalist, in rank order, for $C-C_1$ calls. Carry forward the full posterior using all $C$ observations. The finalist list constrains only sampling.
4. `cube_iid_map` uses 224 iid uniform probes in $\{-1,+1\}^{256}$ and updates the full 256-hypothesis posterior. Its final decision maximizes the menu probability $q_m$.
5. `cube_greedy_sign_balance` updates the same posterior for 224 probes. Before each probe compute $d_j=p_{j,+}-p_{j,-}$. Sort by decreasing $|d_j|$, treating magnitudes at most $10^{-15}$ as zero for ordering and using the frozen order for ties. Start $z=0$. Choose $\chi_j=+1$ if $|z+d_j|$ is smaller than $|z-d_j|$ by more than $10^{-15}$ and $-1$ for the reverse. Otherwise use a fresh independent fair sign. Update $z\gets z+d_j\chi_j$. Set each pair to $(1,\chi_j)$ and verify all products before querying.

## Simultaneous uncertainty and decisions

Divide each control's error count by $N=16{,}384$. For each stochastic risk form the clipped interval $[\max(0,\widehat d-h),\min(1,\widehat d+h)]$ with simultaneous two-sided Hoeffding half-width

$$
h=\sqrt{\frac{\log(2\cdot29/0.05)}{2N}}<0.014675 .
$$

For each named class take the minimum of the point risks and the separate minima of lower and upper endpoints, including $[a_0,a_0]$. Denote the resulting bounds by $[d_-,d_+]$ and transfer by $[r_-,r_+]$. Use strict inequalities in gap units, before display rounding.

| Decision | Condition |
|---|---|
| `material_gain` | $d_- - r_+ > 0.02$ |
| `material_loss` | $r_- - d_+ > 0.02$ |
| `unresolved` | All remaining cases, including equality at the tolerance |

For slope $s=f_L(u_L-P_g)>0$, transfer beats risk $d$ exactly when $\rho>\rho^\star=(a_0-d)/s$. For a named class evaluate the point crossing at the minimum point risk and the optimistic endpoint $P_g=0$. No archive error is estimated. Use $(d_+,0)$ for the earliest crossing and $(d_-,U_M)$ for the latest, with arguments $(d,P_g)$. Sufficient conditions are

$$
\rho>\frac{a_0-d_-+0.02}{f_L(u_L-U_M)}\quad\text{for material gain},\qquad
\rho<\frac{a_0-d_+-0.02}{f_Lu_L}\quad\text{for material loss}.
$$

Leave thresholds unclipped. A gain threshold at or above 1 gives no strict gain on $[0,1]$. At zero slope compare risks directly. For the optimal frontier report bounds only.

Use 80-digit decimal arithmetic for the analytical risks, Hoeffding width, endpoint minima, strict decisions, continuous crossings and economics. Evaluate the F tail as $I_{\operatorname{sech}^2 b}(\nu/2,1/2)/2$ with a positive series and guard digits. Treat the registered grid as exact decimals and preserve the exact value of a supplied binary64 continuous $\rho$. Compute weak and strict integer payback from the ratio of integers representing the decimal gain. Round published interval endpoints outward, gain and point cutoffs upward and loss cutoffs downward. Retain the transfer width separately because it can be smaller than one binary64 spacing. Display rounding never enters a decision.

## Analytical controls, reported separately without p-values

**Positive control, $L=128,\rho=1,M=48$.** Theorem 3 gives a normalized transfer upper bound below $0.066249$. Even with the correct support revealed, every archive-assisted rule with 32 target calls has risk at least $(1-\sqrt{1-\operatorname{sech}(b)^{32}})/2>0.021078$. At $H=1$, direct can take 96 calls per action and choose the smallest unbiased sample variance. The union bound gives $64F_{95,95}(e^{-0.8})\approx0.00396050$.

At every horizon the menu lower bound is $\tfrac12[1-(C+1)/L]_+$. Bound the optimum above by $a_0(L)$ and, for $\nu=\lfloor C/L\rfloor-1\ge1$, take the minimum with $(L/2)F_{\nu,\nu}(e^{-0.8})$. The latter averages $L-1$ comparisons when one group is good and one comparison when one is bad.

At $L=128$ the unrestricted lower bound is $\tfrac12[1-(Cb^2/4+\log 2)/\log K]_+$. An analytical iid-probe signed-support MAP upper bound is $u^C+254[(1+u)/2]^C$ for $u=\operatorname{sech}(b)^{1/2}$. At $H=256$, $C=80$ gives lower bounds $0.18359375$ and approximately $0.09881256$, respectively. The sufficient horizon brackets are $[2,156]$ for the menu and $[27,220]$ for arbitrary probes. These brackets leave the exact crossings open.

**Negative control, $L=2$.** The two groups have opposite orientations. The fresh fair polarity absorbs any choice of archive pair, leaving the conditional target menu response law unchanged. Direct can simulate archive randomization and match any archive policy at equal online capacity. The archive information has zero decision value at every $\rho$. The fixed policy and matched control both have risk $e$ exactly. This identity does not assert that $e$ is the optimal direct risk with extra calls.

## Independent verification and unconditional closure

**CODE VERIFICATION ONLY.** Use 256 independent decoder draws for each of $M=48,12$. Index sources from zero, $s=0,\dots,M-1$, with $\lambda_s=\exp[0.5(-1)^s]$, giving $e^{0.5},e^{-0.5},\dots$. Check invariant MAP and report errors separately with `code_verification_only=True`. Zero errors permit **no inference about bound tightness**. These draws never enter the stochastic family, transfer estimate or decisions.

**Deterministic Lemma 4 check.** For Gaussian and standardized Laplace replicates $W$, convolve joint moments of $(W^2,W)$ exactly through raw degree eight. Expand $R=(\sum W_i^2-(\sum W_i)^2/r)/(r-1)$ through the fourth moment. Check equations (11)–(14) with $\kappa=3,6$ respectively and the actual depth-specific excess kurtosis of $R$. Retain exact rational and six-decimal scores for every $r\in\{2,4,8,16,32\}$ at budgets $64,128,256$. The winning depths in budget order must be $8,8,16$ for Gaussian and $4,8,8$ for Laplace. This checks the finite criterion only.

**Pre-outcome freeze.** Independently review the assumptions, bounds and corrected producer before any official evaluation. Record the exact Python, NumPy and SciPy versions from the intended cluster environment. From a clean checkout create a separate freeze file once. Keep it and the output directory outside the checkout. The three version options default to the local versions when the freezing and production environments match.

```bash
python3 scripts/run_study3.py --freeze-manifest "$FREEZE" --num-shards 32 \
  --python-version "$PYTHON_VERSION" --numpy-version "$NUMPY_VERSION" --scipy-version "$SCIPY_VERSION"
```

The protocol hash covers this document. The producer digest binds it to the five package files and both scripts. The run manifest hash covers the study ID, official mode, both source hashes, full Git revision, clean status, runtime versions, approved short hostnames, shard and draw counts, ordered risk family, family size, $\alpha$ and materiality. The outer checksum also covers the run manifest hash. Independently approve and retain this freeze and its checksum before dispatch. Supply that same trusted file to every producer and reviewer. Input records cannot establish their own approval.

**Execution.** Run only on `node001`–`node006` with single-threaded numerical libraries. Before evaluation, both producer commands require the matching clean revision, source hashes, runtime versions and approved host. Only deployments without a Git checkout may supply revision metadata in `src/metaprior_study3/PRODUCER_MANIFEST.json` with matching `study3_producer_digest`, full `git_commit` and Boolean `git_dirty`. This metadata alone cannot authorize a run.

Use a dedicated input directory. Shard $k$ of $S$ covers $[\lfloor kN/S\rfloor,\lfloor (k+1)N/S\rfloor)$ in every cell. Run the shard command once per zero-based index, here 32 shards of 512 draws per cell. Run the decoder command once for both sizes, writing `code_check.json`.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 scripts/run_study3.py --manifest "$FREEZE" --out-dir DIR --shard-index "$k" --num-shards 32
python3 scripts/run_study3.py --manifest "$FREEZE" --out-dir DIR --run-code-check
python3 scripts/summarize_study3.py --manifest "$FREEZE" --in-dir DIR
python3 scripts/summarize_study3.py --manifest "$FREEZE" --in-dir DIR --verify-only
```

Both jobs exclusively reserve their final record as `in_progress` before opening any draw. Only the reserving job replaces it atomically on completion or failure. A shard draw counts as complete after all 29 risks finish. A decoder index counts after both archive sizes finish. Exceptions retain the error and completed and failed counts. An abrupt interruption leaves the incomplete reservation. Every existing record blocks a retry. Preserve every attempted run.

**Replay.** Require complete nonoverlapping coverage, exact successful record schemas, matching official mode and frozen provenance, and zero failed draws. Independently match the current protocol and producer to the freeze. Check every choice, encoded as one hex byte, against its keyed target and ordered regret bit. Verify call totals and the two decoder rows. Retain the freeze checksum as `freeze_manifest_sha256` and each complete input checksum in `input_checksums`. Each receipt hashes the entire record apart from its own checksum using SHA-256 over compact, key-sorted UTF-8 JSON. The read-only command recomputes the tables, thresholds and decisions and compares both saved reports byte for byte. Preserve the analytical controls, primary and sensitivity, grid, delayed economics, decoder check and deterministic table separately in `study3_summary.json` and `study3_report.md`.

**Local wiring only.** Use a separate temporary directory and explicitly select `--smoke` at every step. This uses 32 outer draws and writes `smoke_shard_00000.json` and `smoke_code_check.json`. Smoke evidence is ineligible for official replay.

```bash
python3 scripts/run_study3.py --smoke --run-code-check --out-dir "$SMOKE_DIR"
python3 scripts/summarize_study3.py --smoke --in-dir "$SMOKE_DIR"
python3 scripts/summarize_study3.py --smoke --in-dir "$SMOKE_DIR" --verify-only
```

**Report once and close unconditionally.** Retain all values, losses, nulls and inconclusive comparisons. There is no success requirement. No extra seeds, adaptive grid, replacement policies or new application after inspection. This study leaves the closed operational gate and confirmation seal unchanged.
