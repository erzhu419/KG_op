# Neon Surgical Harness Prompt — Round 8 Part A Repair (Clear ALL 8 P0 + 3 P1 + 1 P2 from `02a_codex_audit_proofs.md`)

Read `workflow/03_diagnosis/batch_008_study3_and_code_stage_closure/02a_codex_audit_proofs.md` completely first. All mathematical proofs in `docs/theory_proofs_v1.md` PASSED; this surgical repair fixes EVERY numerical/edge-case P0 (P0-01 through P0-08), all 3 P1s (P1-01 through P1-03), and the 1 P2 (P2-01).

## Strict File Whitelist & Frozen-Digest Guardrails
- **ONLY edit**:
  1. `MetaPrior_FourPillars/docs/theory_proofs_v1.md` (ONLY for P2-01: define $a_0(L)=e+(\tfrac12-e)\frac{L-2}{L}$ once clearly in §7.6 so reuse at $L=2$ in §7.7 is completely explicit; do NOT alter any passing proofs!)
  2. `MetaPrior_FourPillars/src/metaprior_mmlib/theory_ext.py`
  3. `MetaPrior_FourPillars/tests/test_theory_proofs.py`
- **HARD ZERO-TOUCH BAN**: Do NOT touch `src/metaprior_var/*`, the 11 hashed `metaprior_mmlib` producer files, `src/metaprior_study3/*`, `scripts/*`, `workflow/*`, or `data/*`.

## Exact Fixes Required

1. **P0-01 (`F_{1,1}(e^{-2b})` premature underflow at large `b` e.g. `b=355, B_t=2`)**:
   - For $k = 1$ residual degree of freedom (in BOTH the transfer comparison $k = B_t/2 - 1$ when $B_t > 2$ or $k = 1$ when $B_t = 2$, AND the one-use direct comparison when `df == 1`): evaluate exact tail expression $F_{1,1}(e^{-2b}) = \frac{2}{\pi}\arctan(e^{-b})$ (using `2 * atan(exp(-b)) / pi`, and for very small $b$ keep exact complementary advantage $\frac{1}{2} - F_{1,1}(e^{-2b}) = \frac{2}{\pi}\arctan(\tanh(b/2))$!). Verify `theorem3_acquisition_bounds(b=355., B_t=2, L=2)` returns `e ≈ 4.259308012845735e-155` and `R_A_ub >= genie_lb`!

2. **P0-02 (`betainc` exceeds 1 for huge degrees of freedom e.g. `b=1e-9, B_t=10**18`) & P0-03 (weak-signal cancellation destroying `s_ub`/`s_lb` at `b=1e-20`)**:
   - Implement a dedicated helper `_balanced_f_error_and_advantage(k: int, b: float) -> tuple[float, float]` returning `(e, half_minus_e)` accurately across ALL finite $k \ge 1$ and $b > 0$ without ever violating $0 \le e \le 0.5$ or cancelling `0.5 - e`:
     - Exact identity for $F_{k,k}(e^{-2b})$ with $x = \tanh^2 b \in (0, 1)$ and $s = k/2$:
       - $\frac{1}{2} - e = \frac{1}{2} I_x(1/2, s) = \frac{1}{2}\operatorname{betainc}(0.5, s, x)$
       - $e = \frac{1}{2} \operatorname{betaincc}(0.5, s, x)$ (wait: check both central region AND deep tail! When $x$ is close to 1, i.e. $b$ large so $1 - x = \operatorname{sech}^2 b$ is tiny, $1 - x$ loses precision in `tanh(b)**2`, so use `1 - x = sech(b)**2 = 4 * exp(-2*b) / (1 + exp(-2*b))**2` and $\operatorname{betainc}(s, 0.5, \operatorname{sech}^2 b) / 2$ directly, which stays exact down to underflow and handles $k=1$ via `2 * atan(exp(-b)) / pi`!).
       - And for huge $s$ where SciPy `betainc(0.5, s, x)` or `betaincc(0.5, s, x)` could overflow/misbehave (check `b=1e-9, B_t=10**18`, where $s \approx 2.5\times 10^{17}$, $x = \tanh^2 b \approx 10^{-18}$, $s x \approx 0.25$ — test SciPy `betainc(0.5, 2.5e17, 1e-18)` and `betaincc(0.5, 2.5e17, 1e-18)` directly in Python! Notice as $s \to \infty$ with $u = s x$ moderate, $\mathrm{Beta}(1/2, s)$ scaled by $s$ converges to $\mathrm{Gamma}(1/2, 1) = \frac{1}{2}\chi^2_1$, so $I_x(1/2, s) \to \operatorname{erf}(\sqrt{s x})$ / `gammainc(0.5, s*x)`! Check directly in Python whether `betaincc(0.5, s, x)` works at `s=2.5e17, x=1e-18`, and for ultra-small $b$ where `tanh(b)**2` underflows to 0 while `b` is still positive, preserve the exact linear term $\frac{1}{2} - e = \frac{\Gamma(s + 1/2)}{\sqrt{\pi}\Gamma(s)} b + O(b^3)$ using `exp(gammaln(s + 0.5) - gammaln(s) - 0.5*log(pi)) * b` or asymptotic $\sqrt{s/\pi}\,b$ for huge $s$!).
     - Use the retained `adv = half_minus_e` directly to compute `a0`, `s_lb`, `s_ub`, `R_A_lb`, `R_A_ub` (never `0.5 - e`!). Validate `0.0 <= e <= 0.5` and `0.0 <= adv <= 0.5`!
     - Test ALL three audit reproducers directly in Python:
       - `(b=355., B_t=2, L=2)` -> `e ≈ 4.259308012845735e-155`
       - `(b=1e-9, B_t=10**18)` -> `e ≈ 0.2397500610934767`, `s_ub ≈ 0.2561835336111089`, `R_A_lb ≈ 0.2397500610934767`
       - `(b=1e-20)` -> `s_ub ≈ 1.4958338707378134e-20`, `s_lb ≈ -1.1778219454628452e-22` (exact sign and magnitude!)

3. **P0-04 (Genie lower bound rounding above attainable risk at `b=1e-16, B_t=2, L=2`)**:
   - Near `log_c2 = -B_t * _log_cosh(b)` close to 0 (e.g. `abs(log_c2) < 0.5`), evaluate `genie_lb = 0.5 * (1.0 - sqrt(-expm1(log_c2)))` (and when `-expm1(log_c2)` would underflow for tiny `b` while `b > 0`, note `log_c2 ≈ -B_t * b^2 / 2`, so `sqrt(-expm1(log_c2)) ≈ b * sqrt(B_t / 2)`). Retain the rationalized formula `0.5 * exp(log_c2) / (1.0 + sqrt(-expm1(log_c2)))` for large negative `log_c2` where `exp(log_c2)` is small. Verify `genie_lb <= R_A_ub` at `b=1e-16, B_t=2, L=2`!

4. **P0-05 (Positive CVaR gap silently becomes zero at `b=5e-324`)**:
   - Convert `b = float(b)` and validate `isfinite(b) and b > 0` AFTER conversion (rejecting positive `Fraction` that underflows to `0.0` in float!).
   - Evaluate `e^{b/2} - e^{-b/2}` cleanly without `b/2` underflow: for small `b` (e.g. `b < 1e-4`), use `b * (1.0 + b*b/24.0)` (exact to `< 1e-16` relative error and avoids `b/2` subnormal underflow at `b=5e-324`!), otherwise `exp(b/2) * (-expm1(-b))`! Verify `theorem3_acquisition_bounds(b=5e-324)["cvar_gap_delta"] ≈ 1e-323 > 0`!

5. **P0-06 (`per_task` corrupted when `A0` rounds to `1.0` at `b=1e-8, B_s=2*10**18, r_s=2, M=1, H=10**18`)**:
   - Compute `log_per_task = log(KT) - n * _information(_rate(b) * (r_s - 1))` and `per_task = exp(log_per_task)` (also use `log_per_task` consistently for `log_Pe_ub = log(D - 1) + M * log_per_task`). Verify `per_task ≈ 0.000127885973512101` matches `Pe_ub / (D - 1)`!

6. **P0-07 (`cube_map_ub` underflows before multiplication by `2*(D-1)` at `M=151, H=1`)**:
   - Compute `rate = _rate(b)`, `log_term1 = -rate * C_H`, `log_term2 = log(2 * (D - 1)) - _information(rate) * C_H`, `cube_map_ub = exp(log_term1) + exp(log_term2)` (and also expose `log_cube_map_ub = float(logaddexp(log_term1, log_term2))`!). Verify `theorem3_acquisition_bounds(M=151, H=1)["cube_map_ub"] ≈ 1.4189885279910688e-322`!

7. **P0-08 (`exact_rational_lemma4_table(budgets=(10**155,), depths=(2,))` OverflowError)**:
   - In `moment_score_snr` (lines 177–178), short-circuit `snr = 0.0` when `b == 0` BEFORE forming `n * (n - 1) / 2` (or compute `normalized` directly in float using `q = 1 / n` without overflowing `n * (n - 1)`!), so `exact_rational_lemma4_table(budgets=(10**155,), depths=(2,))` cleanly returns exact `Fraction(1, 4)` and `0.25` without `OverflowError`!

8. **All 3 P1s + P2-01**:
   - **P1-01**: In `exact_rational_sample_variance_moments`, check necessary exact moment feasibility (Hamburger / Cauchy–Schwarz moment matrix PSD / Hankel determinants for `(m0, m2, m4, m6, m8)`, e.g. `m4 >= m2**2`, `m6 >= m4**2 / m2`, `m8 >= m6**2 / m4`, and resulting `gamma_R >= -2`) and raise `ValueError` for impossible moment sequences such as `(1,0,1,0,3,0,0,0,0)`!
   - **P1-02**: Validate `H` type strictly BEFORE checking `H == inf`: accept ONLY `isinstance(H, Integral) and not isinstance(H, bool) and H >= 1`, OR `(isinstance(H, Real) and not isinstance(H, bool) and H == inf)` — rejecting `complex(inf, 0)` and 0-d numpy arrays containing `inf`!
   - **P1-03**: Add strong independent regression tests in `tests/test_theory_proofs.py` for ALL 8 P0s + P1-01 + P1-02 (using relative tolerances with `abs=0` for representable tiny probabilities so `0.0` can never silently pass!) AND add a finite reduced-model enumeration test of the §7.7 $L=2$ cube-probe coupling!
   - **P2-01**: Define $a_0(L) = e + (\frac{1}{2} - e)\frac{L-2}{L}$ cleanly once in §7.6 of `docs/theory_proofs_v1.md` and reference it at $L=128$ and $L=2$.

## Verification Before Returning
Run `pytest -p no:cacheprovider -q tests/test_theory_proofs.py` (100% PASS), verify BOTH frozen digests (`320e4ad9...c972` and `92847d38...43ce`) match verbatim, and print exact outputs for all 8 P0 reproducers!
