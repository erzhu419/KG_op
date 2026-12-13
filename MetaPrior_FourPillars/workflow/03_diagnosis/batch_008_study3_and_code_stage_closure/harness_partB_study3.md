# Neon Surgical Harness Prompt — Round 8 Part B: Pre-Registered Bounded Study 3 (`src/metaprior_study3/`)

## 1. Mission & Alignment with `workflow/ROADMAP.md`
You are executing **Round 8 Part B** for Paper 4 (`MetaPrior_FourPillars`), building the **pre-registered, bounded Study 3** authorized in `workflow/03_diagnosis/batch_007_mmlib100_dev_gate_execution/attachments/Paper4_R7_Ruling.md` (§§9–13, §15 item 4–5).

Read `Paper4_R7_Ruling.md` §§9–13 and §15 completely before writing a single line of code. Every parameter, control policy, random-stream rule, Hoeffding half-width, clipping rule, decision tolerance, delayed-access reveal rule, and unit-test requirement MUST match `Paper4_R7_Ruling.md` **verbatim**.

## 2. Strict File Whitelist & Frozen-Digest Guardrails
- **ONLY create/edit these brand-new files**:
  1. `MetaPrior_FourPillars/docs/study3_preregistration.md`
  2. `MetaPrior_FourPillars/src/metaprior_study3/__init__.py`
  3. `MetaPrior_FourPillars/src/metaprior_study3/protocol.py`
  4. `MetaPrior_FourPillars/src/metaprior_study3/controls.py`
  5. `MetaPrior_FourPillars/src/metaprior_study3/runner.py`
  6. `MetaPrior_FourPillars/src/metaprior_study3/summary.py`
  7. `MetaPrior_FourPillars/scripts/run_study3.py`
  8. `MetaPrior_FourPillars/scripts/summarize_study3.py`
  9. `MetaPrior_FourPillars/tests/test_study3.py`
- **HARD ZERO-TOUCH BAN**:
  - Do NOT touch ANY file in `src/metaprior_var/`, `src/metaprior_mmlib/`, `docs/theory_proofs_v1.md`, `tests/test_theory_proofs.py`, `scripts/run_mmlib_dev_gate.py`, `scripts/summarize_mmlib_dev.py`, `data/`, or `workflow/`.
  - `src/metaprior_study3/` must be a completely self-contained sibling package (zero imports from `metaprior_var` or `metaprior_mmlib` so both frozen producer digests stay 100% untouched and independent!).
  - Do NOT run the full 16,384-draw experiment locally (`AGENTS.md` requires meaningful computation to run on `node001–node006`). Run only unit tests, `--smoke` small wiring tests (`N=32` or `64`), and a tiny 1-shard local benchmark check (e.g. `N=256`) to verify performance!

## 3. Exact Study 3 Protocol & Mathematical Specification (`Paper4_R7_Ruling.md` §§9–13)

### 3.1 Immutable Study Parameters (`STUDY_ID = "metaprior_paper4_study3_v1"`)
- $K = D = 128$ prespecified disjoint Walsh pairs in $d = 256$: pair $j \in \{0,\dots,127\}$ uses coordinates $(2j, 2j+1)$, so $\chi_j(x) = x_{2j} x_{2j+1} \in \{-1, +1\}$ for $x \in \{-1, +1\}^{256}$.
- $b = 0.4$, $B_t = 32$, $B_s = 256$, $r_s = 8$ ($n = 32, a = 3.5, T = 112$), $M = 48$ ($A_{\mathrm{off}} = 12,288$).
- Cheaper prespecified reference: $M = 12$ ($A_{\mathrm{off}} = 3,072$), evaluated analytically via Theorem 1C eq. (7).
- Group counts: $L \in \{2, 8, 32, 128\}$ (each divides $K = 128$, group size $K / L$).
- Inheritance grid: $\rho \in \{0.0, 0.5, 0.75, 0.9, 1.0\}$, plus continuous threshold $\rho^\star$.
- Horizon grid (advance menu access): $H \in \{1, 4, 16, 64, 256, \infty\}$ with paid direct capacities $C_H = B_t + \lfloor A_{\mathrm{off}}/H \rfloor \in \{12320, 3104, 800, 224, 80, 32\}$.
- **Primary interior comparison**: $L = 128, H = 64$ ($C = 224$), $\rho = 0.9$, **menu-only** (plus unrestricted-cube sensitivity at the exact same point $L = 128, C = 224, \rho = 0.9$).
- **Exact 29 stochastic risks**:
  1. Menu-only simulated grid: $L \in \{8, 32, 128\} \times C \in \{800, 224, 32\}$ (9 cells) $\times$ 3 stochastic controls (`balanced_likelihood`, `adaptive_likelihood`, `two_stage_race`) = **27 stochastic risks**.
  2. Unrestricted cube sensitivity at $L = 128, C = 224$ ($H = 64$): 2 additional stochastic controls (`cube_iid_map`, `cube_greedy_sign_balance`) = **2 stochastic risks**.
  3. Total stochastic family size $m_{\mathrm{fam}} = \mathbf{29}$!
  4. **Exact analytical control included in EVERY comparison**: `matched_target_only` with exact zero-MC-error risk $a_0(L) = e + (1/2 - e)\frac{L-2}{L-1}(1 - 1/L)$, $e = F_{15,15}(e^{-0.8}) \approx 0.066248523$.
  5. Note for unrestricted sensitivity at $(L=128, C=224)$: *"Include the menu-only rules in this richer class as well"* — so the best named unrestricted control takes the minimum across ALL 6 controls (`matched_target_only`, the 3 menu-only rules, and the 2 cube rules)!
  6. Unsimulated cells ($H \in \{1, 4, 256\}$ for $L \in \{8, 32, 128\}$) are reported as exact analytical Theorem 3 intervals (`[menu_lb(C), min(a0, ...)]` or exact $H=1$ UB $64 F_{95,95}(e^{-0.8})$ at $L=128$, and exact $L=2$ zero-value equivalence everywhere!).

### 3.2 Exact Response Law, Menu Construction & Duplicate Collapse
- For a given $L$, partition pairs and menu actions into $L$ equal groups via balanced maps $g: \{0,\dots,127\} \to \{0,\dots,L-1\}$ and $h: \{0,\dots,127\} \to \{0,\dots,L-1\}$.
- Construct distinct menu rows $X_{\mathrm{menu}} \in \{-1, +1\}^{128 \times 256}$ satisfying $\chi_j(x_k) = x_{k, 2j} x_{k, 2j+1} = 1 - 2\mathbf{1}\{g(j) = h(k)\}$ by assigning distinct first-bit patterns $x_{k, 2j}$ per action $k$ (e.g. deterministic binary/seeded first bits making all 128 rows pairwise distinct!) and setting $x_{k, 2j+1} = x_{k, 2j} \cdot (1 - 2\mathbf{1}\{g(j) = h(k)\})$.
- **Duplicate group collapse**: Verify explicitly in code that menu actions with equal character vectors $\chi_\cdot(x_k)$ are collapsed into their $L$ unique equivalence classes (groups) BEFORE menu-only selection runs! Each menu-only policy queries groups in $\{0,\dots,L-1\}$ (representing a unique action class) and may return ANY group in $\{0,\dots,L-1\}$.
- Under hidden special group $j^\star = g(J') \in \{0,\dots,L-1\}$ (uniform) and fresh fair polarity $\sigma \in \{-1, +1\}$ (independent uniform):
  - Querying menu group $m$ yields $Y \sim N(0, \exp[\sigma b (1 - 2\mathbf{1}\{m = j^\star\})])$:
    - When $\sigma = +1$: group $j^\star$ has LOW variance $e^{-b}$ (1 good group); all $m \ne j^\star$ have HIGH variance $e^{+b}$.
    - When $\sigma = -1$: group $j^\star$ has HIGH variance $e^{+b}$ (1 bad group); all $m \ne j^\star$ have LOW variance $e^{-b}$.
  - Querying arbitrary cube vector $x \in \{-1, +1\}^{256}$ at $L = 128$ yields $Y \sim N(0, \exp[\sigma b \chi_{J'}(x)])$ where $\chi_{J'}(x) = x_{2 J'} x_{2 J' + 1}$.
  - Normalized regret of returning group $\hat m$ (or menu action $k$ with $h(k) = \hat m$):
    - $0$ if group $\hat m$ has variance $e^{-b}$ (i.e., $(\sigma = +1 \land \hat m = j^\star)$ or $(\sigma = -1 \land \hat m \ne j^\star)$);
    - $1$ if group $\hat m$ has variance $e^{+b}$ (i.e., $(\sigma = +1 \land \hat m \ne j^\star)$ or $(\sigma = -1 \land \hat m = j^\star)$).

### 3.3 Exact Costed Random-Stream Architecture & Zero-Leakage Isolation
- Key EVERY random draw deterministically via SHA-256 / Philox (independent of Python `hash()`) from `(study_id, cell_id, outer_draw, stream_type, query_index)` (and `action_id` for per-action menu streams!).
- **Strict requirements**:
  1. **Zero target-history pooling across deployments**: Each outer draw $w \in \{0,\dots,16383\}$ instantiates a fresh oracle and fresh policy state.
  2. **Independent costed streams per action/group with common prefixes for paired rules**: For menu-only policies on draw $w$, the $t$-th query ($t = 0, 1, \dots$) to group $m$ ALWAYS draws the exact same standard normal $Z_{w, m, t}$ keyed by `(study_id, cell_id, w, f"menu_group_{m}", t)` regardless of which policy calls it or in what order it visits other groups, and scales it by $\sqrt{\exp(\sigma b (1 - 2\mathbf{1}\{m = j^\star\}))}$.
  3. **Zero hidden-draw access**: Wrap observation delivery in a `CostedTargetOracle` object that enforces `calls_used <= C` (raises `BudgetExceededError` if exceeded), exposes ONLY `(L, b, C, group_order)` (or `(K, d, b, C, menu_matrix, group_order)` for cube) and the `query_group(m)` / `query_cube(x)` methods, and NEVER exposes `true_group`, `true_sign`, or unqueried draws!
  4. **No shared shocks within a policy**: Every call inside a policy uses a distinct `(stream_type, query_index)` standard normal. For the two cube policies on draw $w$, step $t$ draws standard normal $Z_{w, t}$ keyed by `(study_id, cell_id, w, "cube_obs", t)` (paired across `cube_iid_map` and `cube_greedy_sign_balance`, independent across $t = 0,\dots,C-1$); policy internal randomization (`cube_iid_probes`, `cube_greedy_tiebits`) uses separate streams independent of truth and observations.
  5. **Frozen random tie-break order**: Each outer draw $w$ generates a uniform random permutation `group_order` of `{0,\dots,L-1}` from `(study_id, cell_id, w, "tie_order", 0)`, independent of `(true_group, true_sign)`. All ties in action selection and final choice break using `group_order`!

### 3.4 Exact Implementation of All 5 Stochastic Direct Controls
All posterior updates use the EXACT $2L$ hypotheses $(j, s) \in \{0,\dots,L-1\} \times \{+1, -1\}$ with uniform prior and known raw Gaussian log-likelihood (dropping $-\frac{1}{2}\log(2\pi)$):
- $\ell_{\mathrm{low}}(y) = +\frac{1}{2} b - \frac{1}{2} y^2 e^{b}$, $\ell_{\mathrm{high}}(y) = -\frac{1}{2} b - \frac{1}{2} y^2 e^{-b}$.
- For menu observation $y$ at group $m$:
  - `log_post[+1, :] += ll_high`; `log_post[+1, m] += (ll_low - ll_high)`
  - `log_post[-1, :] += ll_low`;  `log_post[-1, m] += (ll_high - ll_low)`
- Posterior normalization via `logsumexp`: `post = exp(log_post - logsumexp(log_post))` with shape `(2, L)` (`0 -> s=+1`, `1 -> s=-1`).
- Exact low-variance probability of group $m$:
  $$q_m = P(\text{group } m \text{ is low-var} \mid \text{data}) = p_{m,+} + \sum_{j \ne m} p_{j,-} = P(s=-1 \mid \text{data}) + (p_{m,+} - p_{m,-}).$$
  Notice that untested groups receive bit-for-bit identical `log_post` updates, hence bit-for-bit identical $q_m$! When comparing floats for ties, snap differences within `1e-14` (only for tie-breaking!) or use exact tolerance `1e-14` before falling back to `counts` and `group_order` so floating-point noise never breaks mathematical ties arbitrarily! (Test explicitly on hand-enumerable symmetric cases!).
- **Control 1 — `balanced_likelihood`**: Spend $C$ calls in round-robin order `group_order[t % L]` for $t = 0,\dots,C-1$ (truncating final round). Return $\arg\max_{m \in \{0,\dots,L-1\}} q_m$ (including untested groups!), breaking ties by `group_order`.
- **Control 2 — `adaptive_likelihood`**: At each step $t = 0,\dots,C-1$, compute $q_m$ for all $m \in \{0,\dots,L-1\}$, select $m_t$ minimizing $|q_m - 0.5|$, breaking ties first by fewest calls `counts[m]`, then by `group_order`. Query $m_t$, update `counts[m_t]` and exact $2L$ posterior. Return $\arg\max_m q_m$ over all $L$ groups (including untested groups), breaking ties by `group_order`.
- **Control 3 — `two_stage_race`**:
  - Stage 1: Spend $C_1 = C // 2$ calls in balanced round-robin order `group_order[t % L]`, updating exact $2L$ posterior.
  - Retain top $F = \min(8, L)$ groups ranked by decreasing Stage-1 $q_m$, breaking ties by `group_order`.
  - Stage 2: Spend remaining $C_2 = C - C_1$ calls in round-robin order over those $F$ finalists (`finalists[t % F]`), continuing to update the SAME exact $2L$ posterior using ALL $C_1 + C_2 = C$ observations.
  - Final decision: permit ANY of the $L$ groups (not restricted to finalists!), returning $\arg\max_{m \in \{0,\dots,L-1\}} q_m$, breaking ties by `group_order`.
- **Control 4 — `cube_iid_map`** (at $L = 128, C = 224$):
  - At each step $t = 0,\dots,223$, sample iid uniform probe $x_t \in \{-1, +1\}^{256}$ from stream `"cube_iid_probes"`, compute $\chi_j = x_{t, 2j} x_{t, 2j+1}$, query `oracle.query_cube(x_t)`, update exact 256-hypothesis posterior using $\ell(y \mid j, s) = -\frac{1}{2} s b \chi_j - \frac{1}{2} y^2 e^{-s b \chi_j}$.
  - Return menu group $\arg\max_m q_m$, breaking ties by `group_order`.
- **Control 5 — `cube_greedy_sign_balance`** (at $L = 128, C = 224$):
  - At each step $t = 0,\dots,223$, compute $d_j = p_{j,+} - p_{j,-}$ for $j=0,\dots,127$.
  - Sort $j \in \{0,\dots,127\}$ by decreasing $|d_j|$ (breaking ties with `group_order`, snapping $|d_j| \le 10^{-15}$ to 0 for tie stability).
  - Iterate through sorted $j$ with `running = 0.0`: compare `abs(running + d_j)` vs `abs(running - d_j)`: if strictly smaller by $> 10^{-15}$ pick $\chi_j = +1$; if strictly larger by $> 10^{-15}$ pick $\chi_j = -1$; else draw an independent fair bit $\chi_j \in \{-1, +1\}$ from stream `"cube_greedy_tiebits"`. Update `running += d_j * chi_j`.
  - Construct $x_t \in \{-1, +1\}^{256}$ from disjoint pairs ($x_{t, 2j} = +1$ or independent fair bit, $x_{t, 2j+1} = x_{t, 2j} \chi_j$), verify $x_{t, 2j} x_{t, 2j+1} == \chi_j$, query `oracle.query_cube(x_t)`, update exact 256-hypothesis posterior.
  - Return menu group $\arg\max_m q_m$, breaking ties by `group_order`.

### 3.5 Performance, Sharding, Provenance & Replay Integrity
- **Speed target**: Vectorize or optimize cleanly in NumPy (single-thread `OMP/MKL/OpenBLAS=1`) so that running ALL 10 cells (9 menu-only + 1 unrestricted cube) × `16,384` draws across cluster shards on `node001–node006` completes comfortably in **a few minutes or less**!
  - Hint: Keep BOTH a clean scalar reference `CostedTargetOracle` path (used in unit tests, hand-enumerable checks, and exact cross-verification!) AND a fast batched/NumPy-accelerated shard path (or optimize the scalar/batched loops cleanly) — and write a strict unit test proving the fast runner produces **bit-for-bit identical** decisions & regrets to the scalar `CostedTargetOracle` on a test slice!
- **Sharding (`scripts/run_study3.py`)**:
  - Support `--out-dir <dir> --shard-index <k> --num-shards <S>` (e.g., `S = 32` shards of `512` outer draws each per cell, OR flat job table of `(cell_id, block_idx)` shards) plus `--run-code-check` (runs the independent 256-draw archive MAP decoder code check at $M=48$ and $M=12$ using $\lambda_s = \exp[0.5 (-1)^s]$, explicitly labeled `code_verification_only=True`!) and `--smoke` (fast end-to-end 32-draw run into a temp dir).
  - Each shard writes an atomic JSON file containing full provenance (`study_id`, `protocol_sha256`, `study3_producer_digest`, `git_commit`, `git_dirty`, `numpy_version`, `scipy_version`), exact draw range `[draw_start, draw_end)`, `failed_draws == 0`, per-control exact error counts, total calls verified, AND compact bit/string per-draw regrets (`"01001..."`) so independent post-run replay can verify every single draw, pairing, count, interval, and decision!
  - Support `src/metaprior_study3/PRODUCER_MANIFEST.json` (strictly gated on `not has_git`, identical to `metaprior_mmlib/dev_gate.py`) for clean source-only cluster deployment!
- **Summarizer (`scripts/summarize_study3.py`)**:
  - Fail-closed validator verifying:
    - All expected shards present with exact coverage `[0, 16384)` (or configured `n_draws`), zero duplicate/missing draws, zero failed draws, matching `study_id`, `protocol_sha256`, `study3_producer_digest`, clean `git_dirty == False` (for official release).
    - Exact 29 stochastic risks counted, simultaneous two-sided Hoeffding half-width $\sqrt{\log(2 \cdot 29 / 0.05) / (2 N)}$ (`0.0146743822` at $N=16,384$), clipped to $[0, 1]$.
    - Best named control bounds = `[min_c LB_c, min_c UB_c]` including exact `matched_target_only` ($a_0(L)$), and including all 3 menu-only rules inside the unrestricted sensitivity class at $(L=128, C=224)$.
    - Transfer exact bracket $[R_A^{\mathrm{LB}}(\rho), R_A^{\mathrm{UB}}(\rho)]$ using $0 \le P_g \le P_e^{\mathrm{UB}}$ from Theorem 1C eq. (7) for BOTH $M=48$ and prespecified $M=12$ reference!
    - Decision labels using materiality `0.02` gap units:
      - `material_gain` iff `best_ctrl_lb - transfer_ub > 0.02`
      - `material_loss` iff `transfer_lb - best_ctrl_ub > 0.02`
      - `unresolved` otherwise.
    - Continuous $\rho$ crossing thresholds (point estimate, lower bound, upper bound, and materiality-adjusted threshold).
    - **Separate clearly labeled sections** in BOTH `study3_summary.json` and `study3_report.md`:
      1. Exact analytical Theorem 3 endpoints (positive $L=128, \rho=1$ & negative $L=2$ zero-value controls — NO p-values attached!).
      2. Primary pre-registered interior comparison ($L=128, H=64, \rho=0.9$, menu-only + unrestricted sensitivity).
      3. Full advance-access grid ($L \in \{2, 8, 32, 128\}$, $H \in \{1, 4, 16, 64, 256, \infty\}$, $\rho \in \{0, 0.5, 0.75, 0.9, 1\}$, plus $M=12$ cheaper reference).
      4. Delayed-access economic table ($C=32$, independent random balanced partition reveal after archive construction, $G = D_K(32) - R_A$, price ceiling $H G / A_{\mathrm{off}}$, and $p A_{\mathrm{off}} = \Delta$ net value & payback horizon; explicitly noting sunk $p=0$ and coupled timing calculation).
      5. Independent archive MAP decoder code check (`CODE VERIFICATION ONLY` — explicitly stating zero-error counts permit NO inference on bound tightness!).
      6. Deterministic exact rational Lemma 4 kurtosis table (`Gaussian: 8, 8, 16`; `Laplace: 4, 8, 8` with exact rational & 6-digit float scores).

### 3.6 Pre-Registration Document (`docs/study3_preregistration.md`)
Write a thorough, crystal-clear pre-registration protocol document covering:
- Immutable `study_id`, exact mathematical setup, primary interior endpoint (`L=128, H=64, rho=0.9`), all 29 stochastic risks + exact `matched_target_only` control, exact definitions of all 5 stochastic controls, random stream keying & zero-leakage/zero-pooling rules, delayed-access random partition reveal after archive construction, simultaneous Hoeffding CI (`< 0.014675`), `0.02` materiality decision rule, exact unconditional closure commitment (no extra seeds, no adaptive grid, no replacement policies, accept whatever outcome occurs), and explicit separation of analytical controls, predeclared interior results, code check, and deterministic exact rational Lemma 4 check.

### 3.7 Exhaustive Unit Tests (`tests/test_study3.py`)
MUST include hand-enumerable & invariant tests for EVERY item in `Paper4_R7_Ruling.md` §15 item 4:
1. Both signs ($\sigma = +1$ and $\sigma = -1$) exact regret, exact likelihood updates, and exact $q_m$ computation checked by hand against brute-force enumeration on small $L = 2, 4$.
2. Duplicate group collapse: construct full $128 \times 256$ menu matrix for $L \in \{2, 8, 32, 128\}$, assert all 128 rows are pairwise distinct, assert $\chi_j(x_k) = 1 - 2\mathbf{1}\{g(j)=h(k)\}$ for all $j, k$, and assert collapsing identical character vectors yields exactly $L$ groups matching $h$.
3. Posterior normalization: verify $\sum_{j,s} p_{j,s} = 1$ to `1e-14`, verify $q_m \in [0, 1]$, verify untested groups have bit-exact equal posterior mass, and verify posterior returns an untested group when tested groups look bad under $\sigma = +1$ (and avoids a bad tested group under $\sigma = -1$).
4. Budget truncation: verify `balanced_likelihood`, `adaptive_likelihood`, `two_stage_race` work cleanly when $C < L$ (e.g. $C=32, L=128$ leaving 96 missing/untested groups!), when $C$ is odd (`two_stage_race` $C_1 = \lfloor C/2 \rfloor, C_2 = C - C_1$), and when $C \bmod L \ne 0$; verify `CostedTargetOracle` raises `BudgetExceededError` on call $C+1$.
5. Delayed-access reveal: verify random balanced partition $(g, h)$ is drawn independently of archive data and menu actions are assigned strictly after archive construction.
6. Zero hidden-draw leakage: corrupt/poison all unqueried `(group, t)` draws and verify every policy produces **byte-identical** query sequences and final choices; verify common prefix pairing across `balanced_likelihood`, `adaptive_likelihood`, and `two_stage_race`.
7. Zero target-history pooling: verify draw $w$'s outputs are completely invariant to modifying or running any other draw $w' \ne w$.
8. Exact $L=2$ zero-value check: verify $R_A(\rho)/\Delta == a_0(2) == e$ for all $\rho \in [0, 1]$, and verify that conditional on any archive pair $J$, target menu response laws under $L=2$ are invariant to $J$.
9. Cube controls checks: verify `cube_greedy_sign_balance` reduces $|\sum d_j \chi_j|$ properly, breaks ties with independent fair bits, realizes every $\chi$ via disjoint pairs in $\{-1,+1\}^{256}$, and uses exact 256-hypothesis likelihood.
10. Fast vs scalar equivalence test + `--smoke` end-to-end run + summarizer fail-closed checks (rejects missing shard, duplicate draw, dirty git, mismatched protocol hash, failed draw).
11. Archive MAP decoder code-check unit test verifying $\lambda_s = \exp[0.5 (-1)^s]$ scale invariance (multiplying all task variances by arbitrary positive factors yields bit-exact identical MAP scores!).

## 4. Mandatory Verification Before Returning
Run ALL of the following and report exact outputs:
1. `pytest -p no:cacheprovider -q tests/test_study3.py` and full `pytest -p no:cacheprovider -q tests/` (100% PASS).
2. Run `--smoke` end-to-end (`run_study3.py --smoke` + `summarize_study3.py`) into a temporary directory (and clean up temp dir afterward) + time a small single-core (`OMP_NUM_THREADS=1`) 256-draw slice across the slowest cell (`L=128, C=800` and `L=128, C=224` cube) to project total cluster wall-clock!
3. Verify BOTH frozen digests are 100% untouched:
   - `metaprior_var.shards.source_digest() == "320e4ad9af14f196bb5faf1a52b6b105027640ffec0a4c3375abbdee3b80c972"`
   - `metaprior_mmlib.dev_gate.producer_digest() == "92847d382736886dbdd3433e07b9a287bc859a753abeb475702fa2b3404439ce"`
4. Print `git status --short`, `study3_producer_digest()`, `protocol_sha256()`, and exact test count.
