# Neon Surgical Harness Prompt — Option 3: SNDlib Abilene Pre-Build Cut/LP Optimistic Ceiling & Feasibility Audit

You are implementing a **fast, mathematically exact, zero-simulator pre-build optimistic ceiling & feasible-routing audit** (`gpt-6.3-astra @ ultra`, `workspace-write`) inside isolated worktree `/home/erzhu419/.local/state/kg-op/paper4-wt-option3-abilene` (branch `work/option3-abilene-ceiling`). Respond strictly in **English**.

## 0. Context & Strict Scope (Per `Paper4_Batch014_Milestone_Ruling.md` §2B)
- Before investing in any stochastic simulator for **SNDlib Abilene dynamic traffic engineering**, we MUST compute the exact pathwise lower bound $L$ (both $2^{12}-2 = 4{,}094$ directed cuts AND exact clairvoyant splittable multicommodity-flow min-congestion LP) and compare against the **strongest causal zero-simulation unsplittable proxies $P$**, testing:
  1. **Optimistic Ceiling Gate**: $1 - \mathrm{CVaR}_{0.95}(L_{\text{LP}}) / \mathrm{CVaR}_{0.95}(P_{\text{best causal}}) > 15\%$ (if even this fails, retire Abilene immediately!).
  2. **Feasible Unsplittable Policy Gate**: Whether an actual feasible unsplittable routing policy (respecting stretch and route-change limits, selected strictly causally on past source data!) achieves `> 15%` relative CVaR$_{0.95}$ reduction over $P_{\text{best causal}}$ on held-forward contiguous source blocks.
- **Allowed edits ONLY (new files ONLY — ZERO edits to existing v1/v2 code!)**:
  - `MetaPrior_FourPillars/src/metaprior_abilene/__init__.py`
  - `MetaPrior_FourPillars/src/metaprior_abilene/data_and_bounds.py`
  - `MetaPrior_FourPillars/scripts/run_abilene_ceiling.py`
  - `MetaPrior_FourPillars/tests/test_abilene_ceiling.py`
- **FORBIDDEN (ZERO edits)**: Do NOT edit ANY existing file in `src/metaprior_*`, `paper/`, `scripts/`, or existing tests.

## 1. Real Official Data Already Staged Locally & on Cluster
- Local WSL cache: `/home/erzhu419/.cache/metaprior_abilene_data/`
  - `abilene.txt` (`SHA-256: cf951d6a6c...`, SNDlib native format: 12 nodes, 15 links — 14 × `9920.00` MBit/s + `ATLAng_IPLSng` `2480.00` MBit/s).
  - `abilene-rm.txt` (`SHA-256: 2864b26d74...`).
  - `directed-abilene-zhang-5min-over-6months-ALL.tgz` (`SHA-256: 74b144fd94...`, 53.76 MB, XML 5-minute traffic matrices from `2004-03-01 00:00` to `2004-09-10 23:55` with documented missing date gaps).
- **STRICT ANTI-LEAKAGE & GAP RULES**:
  1. Read ONLY `NODES` and `LINKS` (topology & pre-installed capacities) from `abilene.txt`. **NEVER** parse or use `abilene.txt`'s `DEMANDS` section (which is a 6-month scaled peak matrix!).
  2. Parse timestamps and directed demands `(source, target, demandValue)` directly from the XML files inside `directed-abilene-zhang-5min-over-6months-ALL.tgz` (cache parsed `(timestamps_epoch_s, demands[T, 12, 12], node_names)` into `data_dir/.cache/abilene_parsed_<sha16>.npz` keyed on exact SHA-256 of `abilene.txt` + `.tgz` for `< 0.1s` reload!).
  3. **NEVER bridge any missing gap**: identify every gap `> 300s` between consecutive timestamps and partition the series into strictly contiguous 5-minute runs. Log all gap intervals and verify they cover the documented `abilene-rm.txt` outages (`2004-03-15..04-01`, `04-16..04-21`, `04-29..04-30`, `08-20`).
  4. **Chronological Source Custody Split**: Partition chronologically at `2004-06-15T00:00:00` (first ~50% = **Source** for this pre-build ceiling audit; `>= 2004-06-15` = **Sealed Future Reserve**, hard-guarded with `PermissionError` in this pre-build screen!).

## 2. Exact Mathematical Components to Implement

### A. Contiguous 15-Minute Epochs & 16-Hour (64-Epoch) Contiguous Windows
- Inside each gap-free 5-minute run of the Source period (`< 2004-06-15`), group into disjoint contiguous 15-minute epochs (`3` consecutive 5-minute matrices: `k=0, 1, 2`, exact spacing `300s`).
- Also identify all maximal non-overlapping contiguous **16-hour blocks** (`64` consecutive 15-minute epochs = `192` consecutive 5-minute steps, strictly gap-free!).
- Support BOTH link-capacity models (report both side by side!):
  - **`directed` (primary backbone full-duplex)**: each undirected link `{u, v}` has two directed arcs `(u->v)` and `(v->u)`, each with capacity `C_{uv}` (`9920` or `2480` MBit/s).
  - **`undirected` (sensitivity shared capacity)**: total traffic `flow(u->v) + flow(v->u) <= C_{uv}`.

### B. Exact Pathwise Lower Bounds $L$ (Zero Simulator)
1. **Exact $2^{12}-2 = 4{,}094$ Directed Cut Lower Bound** (`cut_lower_bound(D_batch, cap_matrix)`):
   - Precompute the `4094 × 12` binary indicator matrix `M` (`S` vs `V \ S`), precompute `cut_cap[c] = sum_{u in S, v not in S} C[u, v]` (and for undirected, same formula since `C` is symmetric!), and vectorize `cut_demand = einsum` over all `T` matrices in pure NumPy -> exact $L_{\text{cut}}(D_t) = \max_{c=1..4094} \text{demand}(S_c, \bar S_c) / \text{cap}(S_c, \bar S_c)$!
   - Verify on small synthetic graphs that `L_cut <= L_LP` ALWAYS holds to numerical precision (`<= 1e-9`)!
2. **Exact Clairvoyant Splittable Multicommodity-Flow Min-Congestion LP Lower Bound** (`mcf_lp_lower_bound(D, cap_matrix)`):
   - Aggregate commodities by **source node** $s \in \{0..11\}$ (12 source-aggregated commodities × 30 directed arcs = **360 flow variables** + 1 scalar $\lambda$ = **361 variables**, 144 flow-conservation equalities, 30 (or 15) link capacity inequalities $\sum_s f^s_e \le \lambda C_e$)!
   - Note: source-aggregated MCF LP is **100% mathematically equivalent** to the 132-OD MCF LP (by flow decomposition theorem!) and is **11× smaller & faster**! Verify equivalence against the 132-OD LP on 5 random matrices in unit tests!
   - Solve with `scipy.optimize.linprog(..., method="highs")`.
   - For each 15-minute epoch $e$ (`3` 5-min matrices), compute exact pathwise epoch lower bounds:
     $$L^{\text{cut}}(e) = \max_{k \in \{0,1,2\}} L_{\text{cut}}(D_{e,k}), \qquad L^{\text{LP}}(e) = \max_{k \in \{0,1,2\}} L_{\text{LP}}(D_{e,k}).$$
   - Also compute the **exact 15-minute single-routing-for-3-intervals LP bound** $L^{\text{LP-const}}(e)$ (one fixed fractional routing held constant across all 3 five-minute matrices of epoch $e$ — even tighter valid lower bound for any policy fixed during a 15-min epoch!!).

### C. Strongest Causal Zero-Simulation Unsplittable Proxies $P$ (Strictly Past-Only!)
- Precompute for each of the 132 directed ODs all loopless simple paths with hop count $\le \text{min\_hops} + 2$ (typically 3–8 candidate paths per OD on this 12-node, 15-link graph!).
- Given any unsplittable routing `pi` (1 chosen simple path per OD, represented as a sparse binary `30 × 132` routing matrix `R`), the peak max link utilization over a 15-min epoch's 3 matrices is computed in microseconds via matrix multiply `max((R @ D_epoch_3) / cap)`!
- Implement **6 strictly causal zero-simulation unsplittable proxies** (evaluated ONLY on epochs with a complete gap-free trailing lookback window, e.g. trailing `96` epochs = 24 hours; zero future leakage!):
  1. **`ospf_min_hop`**: Static shortest-hop path (deterministic tie-break).
  2. **`ospf_inv_cap`**: Static shortest path under link weight $1 / C_e$ (avoids `ATLAng-IPLSng` `2480` MBit/s bottleneck!).
  3. **`causal_last_epoch_greedy`**: Take the immediately preceding observed 15-minute epoch $e-1$ (3 matrices), initialize from `ospf_inv_cap` (or LP-rounded fractional flow on $e-1$), and run deterministic greedy steepest-descent single-OD path swaps to minimize peak max-link utilization on $e-1$!
  4. **`causal_trailing_mean_greedy`**: Same LP-rounded + greedy unsplittable minimization on the trailing 24-hour (96-epoch) past mean demand matrix.
  5. **`causal_trailing_p95_greedy`**: Same LP-rounded + greedy unsplittable minimization on the trailing 24-hour elementwise 95th-percentile demand matrix (strongest risk-aware static proxy!).
  6. **`causal_trailing_cvar_greedy`**: Starting from `ospf_inv_cap`, run deterministic greedy single-OD path swaps directly minimizing the **empirical 95%-CVaR of peak max-link utilization** over the trailing 24-hour (`96` past observed epochs)!! (This is a genuinely formidable causal demand-aware routing baseline!).
- **Route-Change Constrained Sensitivity**: Also evaluate `causal_last_epoch_greedy` and `causal_trailing_cvar_greedy` under a route-change budget (at most `M_chg = 16` OD path changes per 15-min epoch from the previous epoch's routing!).

### D. Optimistic Ceiling & Feasible-Improvement Diagnostics
Using the exact RU `cvar(..., tau=0.05)` from `metaprior_sivar.metrics` (exact same functional!):
1. Over all eligible Source contiguous epochs (`< 2004-06-15`, with full 24h trailing history) AND over each disjoint contiguous 16-hour (`64`-epoch) Source window:
   - Compute `CVaR_0.95(P)` for every causal proxy $P$ and identify `P_best = min_proxy CVaR_0.95(P)`.
   - Compute `CVaR_0.95(L_cut)`, `CVaR_0.95(L_LP)`, and `CVaR_0.95(L_LP_const)`.
   - Compute exact **Optimistic Relative Improvement Ceilings**:
     - `ceiling_cut = 1 - CVaR_0.95(L_cut) / CVaR_0.95(P_best)`
     - `ceiling_lp = 1 - CVaR_0.95(L_LP) / CVaR_0.95(P_best)`
     - `ceiling_lp_const = 1 - CVaR_0.95(L_LP_const) / CVaR_0.95(P_best)`
   - Compute block-bootstrap 95% upper confidence limit (over disjoint 16-hour / daily contiguous source blocks!) on `ceiling_lp` and `ceiling_lp_const`.
2. **Data Sanity & Traffic Scale Report**:
   - Report actual peak link utilization distribution (median, p90, p95, max) under `ospf_inv_cap` and `P_best` (note: check whether raw Abilene utilization is e.g. `10%–50%` or `> 100%`, and note that **relative improvement** `(P - R)/P` is scale-invariant under uniform traffic scaling!).
   - Report exact count of total matrices, gap intervals, contiguous 15-min epochs, contiguous 16-hour (`64`-epoch) blocks, and runtime.
3. **Clear Decision Verdict in Output JSON**:
   - `PASS_CEILING_15PCT` iff `ceiling_lp_const > 0.15` (against `P_best` across ALL causal zero-simulation proxies including `causal_trailing_cvar_greedy`!). Otherwise `RETIRE_CEILING_BELOW_15PCT`.

## 3. Verification & Execution Required
1. Write thorough unit tests in `MetaPrior_FourPillars/tests/test_abilene_ceiling.py`:
   - Verify `abilene.txt` parser ignores `DEMANDS` and loads exact 12 nodes, 15 links (`14 × 9920`, `1 × 2480`);
   - Verify `source-only` custody guard raises `PermissionError` for any request `>= 2004-06-15`;
   - Verify `0 <= L_cut <= L_LP <= L_LP_const <= R_unsplittable` on random synthetic traffic matrices AND verify source-aggregated MCF LP matches full 132-OD MCF LP to `< 1e-9`;
   - Verify gap detection never bridges missing timestamps.
2. Run `pytest -p no:cacheprovider -q MetaPrior_FourPillars/tests/test_abilene_ceiling.py`.
3. Run `scripts/run_abilene_ceiling.py --data-dir /home/erzhu419/.cache/metaprior_abilene_data --output /tmp/abilene_ceiling_report.json` on the **REAL staged SNDlib Abilene Source data** (using single-thread `OMP/MKL/OPENBLAS=1` — fast enough to run locally in ~30–60s, or use `--max-lp-epochs` only if needed; check actual speed first! Remember 12-node LP takes ~0.5 ms so ~15,000 epochs = ~10 seconds!) and report the exact ceiling numbers in your summary!
4. Keep `git status` strictly confined to the 4 new files. Do NOT commit or push.
