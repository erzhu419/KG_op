# MMLIB100 development results

Mode `full_45cell` with 150/150 templates, 30/30 classes and 8/8 DAG components. Seed 0.

Scheduler `c_compiled` on Intel(R) Xeon(R) Platinum 9242 CPU @ 2.30GHz with gcc (GCC) 9.2.0, NumPy 2.2.6 and SciPy 1.15.3. Commit `4ce12e63c8ee8c4d9b154f61e42ce35e43924745`, dirty flag False, producer digest `92847d382736886dbdd3433e07b9a287bc859a753abeb475702fa2b3404439ce`.

The development point checks fail to clear the joint gate. The upper limits fail to clear the joint gate.

**The confirmation release check did not pass.** Release requires an eligible, passing joint gate and at least 80% projected joint power at the planning alternatives for 78 classes. The 25-component calculation is a separate sensitivity check.

| Power adequate for 78 classes | Power adequate for 25 DAG components | Power adequate under both models |
|---|---|---|
| False | False | False |


## Development penalty locks

The lock uses 150 templates across 30 classes and 1,612,800 independent tuning calls in `dev_penalty_tune`. Evaluation budgets exclude these calls. Equal validation losses favor the larger penalty.

DirectESRegression selects its penalty by squared error against the cross-fitted Rockafellar–Uryasev pseudo-response ẑ(x) + 20(T − ẑ(x))₊. Under quantile misspecification this surrogate differs from population CVaR squared error.

| Penalty | Mean MSE | Quantile pinball | ES surrogate MSE | Selected for |
|---|---|---|---|---|
| 0.01 | 0.232376 | 0.0767035 | 17.3596 |  |
| 0.1 | 0.226683 | 0.0651637 | 16.9322 |  |
| 1 | 0.216275 | 0.0632637 | 16.0597 | mean, quantile |
| 10 | 0.216704 | 0.0633383 | 15.8161 | es |

## Seventeen development checks

Differences are primary minus comparator in units of each template's minimum nominal duration. Check 14 uses the timed primary. Negative favors transfer. Each template averages its applicable regimes and source budgets equally. Classes average siblings, and DAG components average their member classes. The main analysis weights classes equally. Component estimates weight components equally.

Check 7 uses Depth_2_8, selected by class-average final CVaR with smaller source then target depth breaking ties. The fast grid only tests target depth four. The full grid tests depths two, four and eight.

U is the one-sided 95% Student upper limit on conservative differences. Boot U uses 10,000 class bootstrap resamples. Holm adjusts the 17 individual one-sided tests. The conjunction requires every class U below its margin. Development checks are exploratory. Dashes indicate unavailable quantities.

| ID | Comparator | Margin | Class Δ | Ordinary | Class SD | U | DAG Δ | Ordinary | DAG SD | DAG U | Boot U | Holm p | U passes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Depth_2_4 | 0 | 0.00169755 | 0.00166064 | 0.0101779 | 0.0048549 | 0.00196234 | 0.00191101 | 0.00462025 | 0.00505714 | 0.00486017 | 1 | False |
| 2 | Depth_4_4 | 0 | 0.000440122 | 0.000400619 | 0.0101249 | 0.00358102 | 0.00079632 | 0.000737612 | 0.0111781 | 0.00828383 | 0.00343503 | 1 | False |
| 3 | Depth_8_4 | 0 | -0.000618663 | -0.000640466 | 0.00853145 | 0.00202793 | -0.00115279 | -0.0011644 | 0.00261839 | 0.000601105 | 0.00206375 | 1 | False |
| 4 | Depth_16_4 | 0 | 0.000152858 | 0.000129717 | 0.00567073 | 0.00191201 | -0.000254337 | -0.000285286 | 0.001833 | 0.000973468 | 0.00183707 | 1 | False |
| 5 | Depth_32_4 | 0 | -0.00167595 | -0.0017223 | 0.0088142 | 0.00105836 | -0.00073366 | -0.000789898 | 0.00207451 | 0.000655919 | 0.000778683 | 1 | False |
| 6 | KnownScale | 0 | 0.000166434 | 0.000152805 | 0.00630089 | 0.00212107 | 0.00013601 | 0.000114736 | 0.0011853 | 0.000929968 | 0.0019444 | 1 | False |
| 7 | Depth_2_8 | 0 | 0.0147931 | 0.0143367 | 0.0327628 | 0.0249567 | 0.0208797 | 0.0204668 | 0.0332998 | 0.0431851 | 0.0246012 | 1 | False |
| 8 | FullBudgetCold | -0.01 | 0.00109249 | 0.000791904 | 0.0333109 | 0.0114261 | 0.010532 | 0.0102214 | 0.0244946 | 0.0269393 | 0.0110579 | 1 | False |
| 9 | DirectSAA | -0.01 | 0.0725539 | 0.0719957 | 0.0370282 | 0.0840407 | 0.0783921 | 0.0777779 | 0.0498534 | 0.111786 | 0.0839895 | 1 | False |
| 10 | DirectAdaptiveRace | -0.01 | 0.0776365 | 0.0770826 | 0.0386334 | 0.0896213 | 0.0808404 | 0.0803196 | 0.0513889 | 0.115262 | 0.0894334 | 1 | False |
| 11 | QuantileRegression | -0.01 | 0.0662968 | 0.0658354 | 0.0401638 | 0.0787563 | 0.0633096 | 0.062825 | 0.0556847 | 0.100609 | 0.0784589 | 1 | False |
| 12 | DirectESRegression | -0.01 | 0.0550481 | 0.0545559 | 0.0420779 | 0.0681013 | 0.0617029 | 0.0612211 | 0.0605841 | 0.102284 | 0.0678515 | 1 | False |
| 13 | NominalSchedule | -0.01 | 0.036799 | 0.0362255 | 0.0614302 | 0.0558557 | 0.0513644 | 0.0507459 | 0.0688923 | 0.0975108 | 0.054779 | 1 | False |
| 14 | TimedRace | -0.01 | 0.075142 | 0.074641 | 0.0367684 | 0.0865481 | 0.0820136 | 0.0814569 | 0.0424334 | 0.110437 | 0.0861515 | 1 | False |
| 15 | DirectAdaptiveRace (regime 1) | 0.005 | 0.0993661 | 0.0987809 | 0.0958271 | 0.129093 | 0.111415 | 0.110731 | 0.141912 | 0.206472 | 0.129822 | 1 | False |
| 16 | DirectAdaptiveRace (regime 2) | 0.005 | 0.0619445 | 0.0614311 | 0.064237 | 0.0818719 | 0.0574525 | 0.0571305 | 0.0611534 | 0.0984152 | 0.0811937 | 1 | False |
| 17 | IncrementalCold | 0 | -0.00293092 | -0.00296918 | 0.00970865 | 8.08687e-05 | -0.00356165 | -0.00361439 | 0.00708529 | 0.00118432 | -0.000174345 | 0.926625 | False |

## Projected power for 78 held-out classes

A one-sided .05 noncentral t calculation assumes independent Gaussian class differences with the development SD. The planning alternative places the true difference .010 below each margin, one extra day on a 100-day project. This is a sensitivity assumption. The development mean is a separate extrapolation.

Single and sufficient joint 80% power require standardized distances 0.2840 and 0.4466 below each margin. The latter targets marginal power 0.98824 by the union bound. At the planning alternative the respective maximum class SDs are 0.03521 and 0.02239.

The joint power lower bounds are 0 at the planning alternatives and 0 at the development means.

| ID | Alternative | Power there | Power at dev mean | Gap for 80% | Gap for joint 80% |
|---|---|---|---|---|---|
| 1 | -0.01 | 1 | 0.000951171 | 0.00289097 | 0.00454579 |
| 2 | -0.01 | 1 | 0.0214125 | 0.00287591 | 0.00452211 |
| 3 | -0.01 | 1 | 0.156241 | 0.00242331 | 0.00381044 |
| 4 | -0.01 | 1 | 0.0299969 | 0.00161074 | 0.00253274 |
| 5 | -0.01 | 1 | 0.507844 | 0.00250363 | 0.00393673 |
| 6 | -0.01 | 1 | 0.0303208 | 0.00178973 | 0.0028142 |
| 7 | -0.01 | 0.847791 | 1.08296e-08 | 0.0093061 | 0.014633 |
| 8 | -0.02 | 0.837207 | 2.55333e-06 | 0.0094618 | 0.0148778 |
| 9 | -0.02 | 0.764007 | 1.20733e-85 | 0.0105177 | 0.0165381 |
| 10 | -0.02 | 0.732709 | 0 | 0.0109736 | 0.017255 |
| 11 | -0.02 | 0.70357 | 2.79185e-65 | 0.0114083 | 0.0179385 |
| 12 | -0.02 | 0.668421 | 0 | 0.011952 | 0.0187934 |
| 13 | -0.02 | 0.413011 | 4.56267e-17 | 0.0174489 | 0.0274369 |
| 14 | -0.02 | 0.76912 | 0 | 0.0104439 | 0.0164221 |
| 15 | -0.005 | 0.232296 | 4.87837e-25 | 0.0272192 | 0.0427997 |
| 16 | -0.005 | 0.388945 | 2.54343e-21 | 0.0182462 | 0.0286905 |
| 17 | -0.01 | 1 | 0.840811 | 0.00275769 | 0.00433622 |

## Class-weighted DAG uncertainty and power

The cluster bootstrap uses 10,000 paired resamples. Sample dev DAGs uniformly with replacement, weight each copy by its class count and divide by the total sampled class count. The Student upper limit uses the cluster standard error of the class mean with one fewer degree of freedom than dev components. Only eight DAGs are available in the complete development set.

The conservative sensitivity uses 25 independent DAG units. Planning SD is the larger of the class SD and the class-weighted cluster SE times the square root of the dev component count. This sensitivity assumes similar clustering in confirmation. The corresponding single and sufficient joint 80% standardized distances are 0.5119 and 0.8053. Joint power lower bounds are 0 at the planning alternatives and 0 at the development means.

| ID | Cluster SE | U | Boot SE | Boot U | Planning SD | Power at alternative | Power at dev mean | Gap for 80% | Gap for joint 80% |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.00168796 | 0.00489553 | 0.00188072 | 0.00369656 | 0.0101779 | 0.999107 | 0.00702787 | 0.00521045 | 0.0081965 |
| 2 | 0.00156924 | 0.00341318 | 0.00220996 | 0.00335474 | 0.0101249 | 0.99918 | 0.0317143 | 0.00518331 | 0.0081538 |
| 3 | 0.000462911 | 0.000258359 | 0.000625371 | -7.69599e-05 | 0.00853145 | 0.999974 | 0.0981102 | 0.00436758 | 0.00687059 |
| 4 | 0.000742557 | 0.00155969 | 0.000814306 | 0.000912854 | 0.00567073 | 1 | 0.0378754 | 0.00290307 | 0.00456678 |
| 5 | 0.000919495 | 6.61012e-05 | 0.0011001 | 0.000146402 | 0.0088142 | 0.999943 | 0.2355 | 0.00451233 | 0.0070983 |
| 6 | 0.000121113 | 0.000395891 | 0.000203364 | 0.000431196 | 0.00630089 | 1 | 0.0380928 | 0.00322567 | 0.00507427 |
| 7 | 0.00630166 | 0.0267321 | 0.00811174 | 0.0329626 | 0.0327628 | 0.435697 | 6.11864e-05 | 0.0167726 | 0.0263847 |
| 8 | 0.00357495 | 0.00786551 | 0.00606172 | 0.0165357 | 0.0333109 | 0.426113 | 0.000548397 | 0.0170532 | 0.0268261 |
| 9 | 0.00613041 | 0.0841684 | 0.00951583 | 0.0883613 | 0.0370282 | 0.369703 | 0 | 0.0189562 | 0.0298197 |
| 10 | 0.00613641 | 0.0892624 | 0.00940845 | 0.0917796 | 0.0386334 | 0.349326 | 0 | 0.019778 | 0.0311125 |
| 11 | 0.00752295 | 0.0805496 | 0.0107213 | 0.0784172 | 0.0401638 | 0.331765 | 5.11979e-28 | 0.0205614 | 0.0323449 |
| 12 | 0.0067766 | 0.0678869 | 0.0110387 | 0.0735578 | 0.0420779 | 0.312047 | 2.19158e-20 | 0.0215413 | 0.0338864 |
| 13 | 0.00770563 | 0.0513979 | 0.0135175 | 0.0644245 | 0.0614302 | 0.19662 | 4.33324e-08 | 0.0314485 | 0.0494714 |
| 14 | 0.00505054 | 0.0847106 | 0.00819404 | 0.0900251 | 0.0367684 | 0.373206 | 2.0645e-36 | 0.0188232 | 0.0296106 |
| 15 | 0.0138809 | 0.125665 | 0.0240259 | 0.143426 | 0.0958271 | 0.127629 | 5.9975e-11 | 0.0490576 | 0.077172 |
| 16 | 0.00936094 | 0.0796796 | 0.0126551 | 0.0751787 | 0.064237 | 0.187186 | 1.25948e-09 | 0.0328854 | 0.0517317 |
| 17 | 0.00181427 | 0.000506362 | 0.00211917 | -0.000714869 | 0.00970865 | 0.999601 | 0.429325 | 0.00497024 | 0.00781862 |

## Policies and finalist ranking

Calls are per decision. Zero-call schedules leave all 4,096 paths unused. The oracle selects using 4,096 independent scenarios from `oracle_selection_panel` before evaluation on panels A and B. A positive ranking gain means fresh paired finalist ranking reduced CVaR relative to the unrefined choice.

| Policy | Calls | CVaR | Unrefined CVaR | Gain | Class Δ | Ordinary | DAG Δ | Ordinary | Fallbacks |
|---|---|---|---|---|---|---|---|---|---|
| BalancedDesign | 4096 | 2.23595 | 2.47806 | 0.242111 | -0.0338837 | -0.0345487 | -0.0401882 | -0.0408384 | 0 |
| Cold_OAK_Skew | 2304 | 2.20437 | 2.38589 | 0.181522 | -0.00293092 | -0.00296918 | -0.00356165 | -0.00361439 | 0 |
| Depth_16_2 | 4096 | 2.22522 | 2.43556 | 0.210336 | -0.0233263 | -0.0238229 | -0.0290158 | -0.0295015 | 0 |
| Depth_16_4 | 4096 | 2.20127 | 2.38251 | 0.18124 | 0.000152858 | 0.000129717 | -0.000254337 | -0.000285286 | 0 |
| Depth_16_8 | 4096 | 2.18763 | 2.32308 | 0.13545 | 0.0142279 | 0.0137711 | 0.0218466 | 0.0214265 | 0 |
| Depth_2_2 | 4096 | 2.22538 | 2.43557 | 0.210193 | -0.0234782 | -0.0239816 | -0.0288091 | -0.0293035 | 0 |
| Depth_2_4 | 4096 | 2.19974 | 2.38376 | 0.18402 | 0.00169755 | 0.00166064 | 0.00196234 | 0.00191101 | 0 |
| Depth_2_8 | 4096 | 2.18706 | 2.32745 | 0.140391 | 0.0147931 | 0.0143367 | 0.0208797 | 0.0204668 | 0 |
| Depth_32_2 | 4096 | 2.225 | 2.43368 | 0.208682 | -0.0231036 | -0.0236042 | -0.0288532 | -0.0293523 | 0 |
| Depth_32_4 | 4096 | 2.20312 | 2.38719 | 0.184065 | -0.00167595 | -0.0017223 | -0.00073366 | -0.000789898 | 0 |
| Depth_32_8 | 4096 | 2.18996 | 2.32879 | 0.138829 | 0.011904 | 0.0114384 | 0.020871 | 0.0204568 | 0 |
| Depth_4_2 | 4096 | 2.2227 | 2.43316 | 0.210457 | -0.020805 | -0.0213027 | -0.0273903 | -0.0278726 | 0 |
| Depth_4_4 | 4096 | 2.201 | 2.38175 | 0.180756 | 0.000440122 | 0.000400619 | 0.00079632 | 0.000737612 | 0 |
| Depth_4_8 | 4096 | 2.1878 | 2.33108 | 0.14328 | 0.0140513 | 0.0135943 | 0.0200249 | 0.0196059 | 0 |
| Depth_8_2 | 4096 | 2.22393 | 2.43248 | 0.208543 | -0.0220356 | -0.0225352 | -0.0273214 | -0.0278083 | 0 |
| Depth_8_4 | 4096 | 2.20204 | 2.37955 | 0.177511 | -0.000618663 | -0.000640466 | -0.00115279 | -0.0011644 | 0 |
| Depth_8_8 | 4096 | 2.18728 | 2.32809 | 0.140819 | 0.0145812 | 0.0141236 | 0.0209287 | 0.0205309 | 0 |
| DiagRE_Gamma_Skew | 4096 | 2.25035 | 2.45802 | 0.207677 | -0.0483824 | -0.0489482 | -0.0455923 | -0.0461585 | 0 |
| DirectAdaptiveRace | 4096 | 2.12432 | — | — | 0.0776365 | 0.0770826 | 0.0808404 | 0.0803196 | 0 |
| DirectESRegression | 4096 | 2.14684 | 2.2302 | 0.0833588 | 0.0550481 | 0.0545559 | 0.0617029 | 0.0612211 | 0 |
| DirectSAA | 4096 | 2.1294 | — | — | 0.0725539 | 0.0719957 | 0.0783921 | 0.0777779 | 0 |
| FullBudgetCold | 4096 | 2.20061 | 2.35607 | 0.155465 | 0.00109249 | 0.000791904 | 0.010532 | 0.0102214 | 0 |
| GlobalCalibrated_Skew | 4096 | 2.19261 | 2.35702 | 0.164419 | 0.00883743 | 0.00879312 | 0.0060992 | 0.00606077 | 0 |
| GlobalWarmCold_Raw | 4096 | 2.20406 | 2.38579 | 0.181729 | -0.00262261 | -0.00265747 | 2.35237e-05 | -1.29443e-05 | 0 |
| GlobalWarmCold_Skew | 4096 | 2.2014 | 2.37926 | 0.177859 | 0 | 0 | 0 | 0 | 0 |
| IncrementalCold | 2304 | 2.20437 | 2.38589 | 0.181522 | -0.00293092 | -0.00296918 | -0.00356165 | -0.00361439 | 0 |
| KnownScale | 4096 | 2.20125 | 2.37993 | 0.178686 | 0.000166434 | 0.000152805 | 0.00013601 | 0.000114736 | 0 |
| NominalSchedule | 0 | 2.16517 | — | — | 0.036799 | 0.0362255 | 0.0513644 | 0.0507459 | 0 |
| OracleMomentDiagnostic | 0 | 2.12194 | — | — | 0.0800263 | 0.0794557 | 0.0844719 | 0.0838804 | 0 |
| PrecedenceCP | 0 | 2.24154 | — | — | -0.0393707 | -0.0401461 | -0.0207043 | -0.0214119 | 0 |
| Primary | 4096 | 2.2014 | 2.37926 | 0.177859 | 0 | 0 | 0 | 0 | 0 |
| QuantileRegression | 4096 | 2.13556 | 2.16168 | 0.0261209 | 0.0662968 | 0.0658354 | 0.0633096 | 0.062825 | 0 |
| Race_H1 | 4096 | 2.12432 | — | — | 0.0776365 | 0.0770826 | 0.0808404 | 0.0803196 | 0 |
| Race_H16 | 2416 | 2.12725 | — | — | 0.0747295 | 0.0741521 | 0.0799766 | 0.0793597 | 0 |
| Race_H4 | 2752 | 2.12542 | — | — | 0.0765391 | 0.0759756 | 0.0812456 | 0.0806217 | 0 |
| Race_H64 | 2330.67 | 2.12663 | — | — | 0.0753507 | 0.0747728 | 0.0792685 | 0.0786224 | 0 |
| Race_Hinf | 2304 | 2.12732 | — | — | 0.0746554 | 0.074082 | 0.079098 | 0.0784612 | 0 |
| TimedPrimary | 4007.25 | 2.19617 | — | — | 0.00535104 | 0.00522764 | 0.00299038 | 0.00289311 | 235 |
| TimedRace | 750909 | 2.12153 | — | — | 0.075142 | 0.074641 | 0.0820136 | 0.0814569 | 0 |
| UnconditionalPool_Skew | 4096 | 2.23031 | 2.41944 | 0.189131 | -0.0284504 | -0.0289137 | -0.0234486 | -0.0238527 | 0 |

## Wall-time comparison

Both policies received the same locked 14879 ms cap for 1350 randomized comparisons. The cap rounds up the 95th percentile of 1350 warmed end-to-end primary times in `dev_timing_calibration` with 5,529,600 calibration calls and 614,400 warmup calls. Common pool and menu preprocessing averaged 87.610 ms per calibration template and 78.502 ms per evaluation template. The primary clock includes regression features, whitening and the cold Gram matrix. This setup averaged 4393.656 ms per calibration decision and 5383.119 ms per evaluation decision.

| Policy | Ran first | Mean seconds | Nominal fallbacks |
|---|---|---|---|
| TimedPrimary | 696 | 9.35073 | 235 |
| TimedRace | 654 | 14.868 | 0 |

## Advance-menu reuse horizons

The race can spend B_t + floor(12B_s/H) calls. At H = ∞ the archive is sunk.

An empirical dev-grid crossing is the first tested advance-menu horizon with nonpositive class-average conservative difference. These noisy race comparisons can be nonmonotone and do not establish the Proposition 2 frontier.

| Source budget | H | Race budget | Calls | Class Δ | Ordinary | DAG Δ |
|---|---|---|---|---|---|---|
| 64 | 1 | 4096 | 4096 | 0.0715769 | 0.0710451 | 0.0723234 |
| 128 | 1 | 4096 | 4096 | 0.0745627 | 0.0739985 | 0.0705119 |
| 256 | 1 | 4096 | 4096 | 0.08677 | 0.0862042 | 0.0996858 |
| 64 | 4 | 3520 | 3520 | 0.0710326 | 0.0704883 | 0.0738969 |
| 128 | 4 | 2944 | 2944 | 0.0742306 | 0.0736584 | 0.0721168 |
| 256 | 4 | 1792 | 1792 | 0.084354 | 0.08378 | 0.0977232 |
| 64 | 16 | 3376 | 3376 | 0.0714676 | 0.0709164 | 0.0741239 |
| 128 | 16 | 2656 | 2656 | 0.0710238 | 0.0704029 | 0.0699972 |
| 256 | 16 | 1216 | 1216 | 0.0816972 | 0.081137 | 0.0958087 |
| 64 | 64 | 3340 | 3336 | 0.0711166 | 0.0705438 | 0.0720706 |
| 128 | 64 | 2584 | 2584 | 0.0720628 | 0.0714798 | 0.0694192 |
| 256 | 64 | 1072 | 1072 | 0.0828729 | 0.0822948 | 0.0963155 |
| 64 | inf | 3328 | 3328 | 0.0702467 | 0.0697187 | 0.0736346 |
| 128 | inf | 2560 | 2560 | 0.0737236 | 0.0731208 | 0.0696201 |
| 256 | inf | 1024 | 1024 | 0.0799959 | 0.0794065 | 0.0940394 |

| Source budget | Empirical dev-grid crossing H |
|---|---|
| pooled | — |
| 64 | — |
| 128 | — |
| 256 | — |

## Delayed-menu comparison

Offline capacity expires before the menu is revealed and cannot finance later calls or simulate the target menu. The race has only the online budget B_t = 4096 − 12B_s for any horizon. Its draws coincide with the sunk-archive race at H = ∞, so these estimates reuse that decision. Economic payback also depends on the offline price.

| Source budget | Online budget | Calls | Class Δ | Ordinary |
|---|---|---|---|---|
| 64 | 3328 | 3328 | 0.0702467 | 0.0697187 |
| 128 | 2560 | 2560 | 0.0737236 | 0.0731208 |
| 256 | 1024 | 1024 | 0.0799959 | 0.0794065 |

## Aliasing and sign reversals

Design values average templates except for the maximum canonical correlation. Smoke uses a subset of active groups for canonical correlations.

| Design quantity | Value |
|---|---|
| active_groups | 5049.65 |
| canonical_groups | 5049.65 |
| dropped_fraction | 0.00515567 |
| effective_rank | 1554.01 |
| main_columns | 197.407 |
| max_canonical_correlation | 1 |
| mean_canonical_correlation | 0.0726779 |
| pair_columns | 19699.5 |

Rectangle counts pool templates. Two or more source tasks must observe all four corners to estimate a contrast. Reversals are conditional on estimability.

| Budget_depth | Mean rank | Feasible | Estimable | Reversing | Estimable in all 12 | Reversing among these |
|---|---|---|---|---|---|---|
| 64_2 | 29.15 | 6196747 | 0.931159 | 0.985815 | 0.271848 | 0.999498 |
| 64_4 | 14.5194 | 6196747 | 0.886456 | 0.924253 | 0.000858192 | 0.999248 |
| 64_8 | 6.94389 | 6196747 | 0.292718 | 0.599085 | 6.455e-07 | 1 |
| 64_16 | 2.99056 | 6196747 | 0.00137895 | 0.512346 | 0 | — |
| 64_32 | 0.998889 | 6196747 | 0 | — | 0 | — |
| 128_2 | 40.0261 | 6196747 | 0.954316 | 0.991114 | 0.831885 | 0.999515 |
| 128_4 | 28.6317 | 6196747 | 0.931159 | 0.985842 | 0.271848 | 0.999533 |
| 128_8 | 14.6256 | 6196747 | 0.886456 | 0.923963 | 0.000858192 | 0.999624 |
| 128_16 | 6.95278 | 6196747 | 0.292718 | 0.599322 | 6.455e-07 | 1 |
| 128_32 | 2.99778 | 6196747 | 0.00137895 | 0.519134 | 0 | — |
| 256_2 | 40.1239 | 6196747 | 0.970123 | 0.993261 | 0.897001 | 0.999515 |
| 256_4 | 39.2344 | 6196747 | 0.954316 | 0.991075 | 0.831885 | 0.999497 |
| 256_8 | 28.6522 | 6196747 | 0.931159 | 0.985794 | 0.271848 | 0.999501 |
| 256_16 | 14.5778 | 6196747 | 0.886456 | 0.924129 | 0.000858192 | 0.999248 |
| 256_32 | 6.93444 | 6196747 | 0.292718 | 0.598598 | 6.455e-07 | 1 |

## Depth and regime diagnostics

Depth labels give source and target replication counts. Each Δ compares the primary to that depth within the indicated source budget.

| Source budget | Primary CVaR | Depth_16_2 | Depth_16_4 | Depth_16_8 | Depth_2_2 | Depth_2_4 | Depth_2_8 | Depth_32_2 | Depth_32_4 | Depth_32_8 | Depth_4_2 | Depth_4_4 | Depth_4_8 | Depth_8_2 | Depth_8_4 | Depth_8_8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 64 | 2.19536 | -0.0255956 | -4.07256e-05 | 0.00594402 | -0.0275621 | -0.00145707 | 0.00638844 | -0.025184 | -0.00140567 | 0.0063734 | -0.0229045 | 0.000673111 | 0.00926835 | -0.0254142 | 0 | 0.00809545 |
| 128 | 2.19831 | -0.0201986 | 0.000499301 | 0.0155693 | -0.021143 | 0.000867438 | 0.0160575 | -0.0221587 | -0.00142639 | 0.0139646 | -0.0188488 | -0.000454157 | 0.0137876 | -0.0193295 | 0 | 0.0157489 |
| 256 | 2.21052 | -0.0241848 | 0 | 0.0211705 | -0.0217296 | 0.00568228 | 0.0219334 | -0.0219681 | -0.00219581 | 0.015374 | -0.0206616 | 0.00110141 | 0.0190978 | -0.021363 | -0.00185599 | 0.0198991 |

The next contrasts compare primary decisions at two archive budgets in the same regime. Negative values favor the smaller archive.

| Source budgets | Class Δ | Ordinary | DAG Δ | Ordinary |
|---|---|---|---|---|
| 64 − 128 | -0.00275771 | -0.00295338 | 0.00210956 | 0.0018485 |
| 64 − 256 | -0.014796 | -0.0151591 | -0.0269374 | -0.0273153 |
| 128 − 256 | -0.0118529 | -0.0122057 | -0.0287576 | -0.0291638 |

The fitted score is measured at the unrefined first choice. Congestion is the selected schedule's nominal duration minus its precedence length, divided by D. The descriptive low group includes the regime median of primary congestion.

| Regime | (ζ, p) | Primary CVaR | Median congestion | Low score | High score |
|---|---|---|---|---|---|
| 0 | (0.0, 0.02) | 1.89705 | 0 | 1.81387 | 1.72731 |
| 1 | (0.45, 0.02) | 2.49481 | 0 | 2.43802 | 2.24035 |
| 2 | (-0.45, 0.075) | 2.21233 | 0 | 2.30955 | 2.16125 |
