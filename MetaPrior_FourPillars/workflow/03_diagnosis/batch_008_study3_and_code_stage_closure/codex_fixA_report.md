**Round 8 Part A repair completed.** All eight numerical defects, three P1 findings, and P2-01 were addressed within the three-file whitelist.

### Verification

- **132 tests passed** in 2.72 seconds.
- 17,200 additional parameter combinations passed.
- Both frozen digests match verbatim.
- All files outside the whitelist remain unchanged.
- The passing mathematical proofs remain intact.

### All eight P0 reproducer outputs

| ID | Actual output |
|---|---|
| P0-01 | `e = R_A_ub = 4.259308012845735e-155`, `genie_lb = 4.476286225675145e-309` |
| P0-02 | `e = R_A_lb = 0.2397500610934767`, `s_ub = 0.2561835336111089` |
| P0-03 | `s_ub = 1.4958338707378135e-20`, `s_lb = -1.1778219454628454e-22` |
| P0-04 | `genie_lb = R_A_ub = 0.49999999999999994` |
| P0-05 | `cvar_gap_delta = 1e-323` |
| P0-06 | `per_task = 0.00012788597351210077`, `Pe_ub = 0.016241518636036796` |
| P0-07 | `cube_map_ub = 1.43e-322`, `log_cube_map_ub = -741.0824556305106` |
| P0-08 | `scores_float[2] = 0.25`, `winner = 2`, `snr = 0.0` |

**One mathematical clarification for P0-08.** Equation (14) gives an exact finite-budget rational score approximately `1.5e-155` below `1/4`. I preserved that exact rational result. Its binary64 representation is exactly `0.25`, and `Fraction(0.25) == Fraction(1, 4)`.

### Frozen digests

| Function | Result |
|---|---|
| `source_digest()` | ✅ `320e4ad9af14f196bb5faf1a52b6b105027640ffec0a4c3375abbdee3b80c972` |
| `producer_digest()` | ✅ `92847d382736886dbdd3433e07b9a287bc859a753abeb475702fa2b3404439ce` |

The regression suite now includes exact moment-feasibility checks, strict horizon validation, tiny-probability comparisons with `abs=0`, and the finite §7.7 cube-probe coupling enumeration.