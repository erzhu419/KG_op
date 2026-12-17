# Phase 0 inventory DES observability

This development screen measures which policy decisions can be distinguished. Positive D favors change.
Each estimate uses 16 independent paired blocks on one network. The smaller panel
is a prefix of the larger one. Each context has equal weight. No confirmation outcome was sampled.

## What the signs support

| Intervention | M | Resolved | All zero | Keep | Change | Guard | Misses | Material r/M | Median ρ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| raise_safety_buffer | 16 | 13/16 (81.2%) | 0 | 3 | 10 | 7 | 6 | 3/16 | 0.9946 |
| priority_allocation | 16 | 6/16 (37.5%) | 8 | 2 | 4 | 3 | 3 | 2/16 | 0.9883 |
| disruption_expediting | 16 | 16/16 (100.0%) | 0 | 8 | 8 | 12 | 4 | 4/16 | 0.8540 |
| raise_safety_buffer | 32 | 26/32 (81.2%) | 0 | 3 | 23 | 11 | 15 | 8/32 | 0.9920 |
| priority_allocation | 32 | 12/32 (37.5%) | 16 | 5 | 7 | 6 | 6 | 5/32 | 0.9930 |
| disruption_expediting | 32 | 30/32 (93.8%) | 0 | 16 | 14 | 23 | 7 | 7/32 | 0.8267 |

Keep, Change and Guard count correct calls among resolved signs only. All zero counts contexts with
zero contrast in every sampled block. These stay unresolved. Median ρ includes all nonconstant arm pairs.
In the full panel the 16 equal-penalty networks give identical allocations under both rules.
Such ties provide no evidence for a benefit from prioritization.

- The **raise_safety_buffer** guard made 12 fewer correct calls than the better constant.
- The **priority_allocation** guard made 1 fewer correct call than the better constant.
- The **disruption_expediting** guard made 7 more correct calls than the better constant.

### Patterns noticed after measurement

These full-panel comparisons are exploratory. They did not change the guards or the exception counts.

- Always raising the buffer led to 1 material miss. The buffer guard had 8.
- Priority helped in 7 of 7 resolved longer-life cases and 0 of 5 resolved cases below six days.
- Comparing the mean penalty with the rush fee alone matched 30 of 30 resolved expediting signs. The onset threshold can exclude profitable responses to rare disruptions.
- Expediting had negative CRN correlation on network 26 (-0.314). Pairing can increase variance.
- The largest material loss from always raising the buffer was on network 12 (121.93 cost units). Its mean fill rate moved from 83.8% to 87.9% and spoilage from 11.4% to 12.7%.

## Fixed rules and local departures

| Intervention | Predict change when this condition holds |
|---|---|
| raise_safety_buffer | Mean penalty ≥ 2 × (holding + spoilage) and shelf life ≥ 6 |
| priority_allocation | Unequal store penalties and expected daily demand above DC capacity |
| disruption_expediting | Daily disruption onset ≥ 5% and mean penalty above the rush fee |

D is the mean paired difference in total 56-day network cost (keep minus change). SE is the sample
standard deviation of paired differences divided by the square root of the block count. A sign resolves
when |D| > 2 SE. A miss is a resolved sign opposite the specified guard. We count it in r when its
estimated gap Δ = |D| reaches 1% of mean incumbent cost. This explicit economic screen uses point
estimates. Rows appear once across nested panels. The ID gives the suffix of the development network.
DC load is expected daily demand divided by outbound capacity. The penalty ratio divides mean store
penalty by unit holding plus spoilage cost.

| Intervention | Dev ID | Signed D | SE | Gap / keep | Life | Penalty ratio | DC load | Onset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| raise_safety_buffer | 07 | +802.32 | 118.89 | 1.8% | 4 | 4.0 | 0.80 | 12.0% |
| raise_safety_buffer | 08 | +189.32 | 36.43 | 2.7% | 5 | 1.5 | 0.79 | 12.0% |
| raise_safety_buffer | 16 | +1918.75 | 221.12 | 4.4% | 4 | 10.0 | 0.79 | 1.5% |
| raise_safety_buffer | 19 | +2112.83 | 134.82 | 21.3% | 5 | 10.0 | 0.80 | 1.5% |
| raise_safety_buffer | 23 | +1214.05 | 158.76 | 3.4% | 4 | 4.0 | 0.80 | 1.5% |
| raise_safety_buffer | 25 | +93.20 | 12.69 | 1.7% | 12 | 1.5 | 1.17 | 1.5% |
| raise_safety_buffer | 30 | +348.61 | 21.83 | 6.8% | 8 | 1.5 | 0.80 | 1.5% |
| raise_safety_buffer | 31 | +140.52 | 38.79 | 1.2% | 4 | 1.5 | 0.80 | 12.0% |
| priority_allocation | 03 | +226.06 | 67.66 | 2.9% | 12 | 10.0 | 0.80 | 1.5% |
| priority_allocation | 11 | +1169.00 | 167.51 | 10.7% | 8 | 4.0 | 0.79 | 12.0% |
| priority_allocation | 28 | +65.47 | 17.82 | 1.7% | 12 | 4.0 | 0.79 | 1.5% |
| priority_allocation | 29 | -1123.93 | 146.30 | 7.9% | 4 | 0.5 | 1.17 | 12.0% |
| priority_allocation | 32 | +2828.07 | 496.96 | 13.2% | 8 | 10.0 | 0.79 | 12.0% |
| disruption_expediting | 01 | +193.84 | 96.69 | 2.0% | 12 | 4.0 | 1.16 | 1.5% |
| disruption_expediting | 03 | +340.16 | 138.84 | 4.3% | 12 | 10.0 | 0.80 | 1.5% |
| disruption_expediting | 15 | +2962.88 | 758.23 | 5.8% | 4 | 10.0 | 1.16 | 1.5% |
| disruption_expediting | 16 | +1744.29 | 495.44 | 4.1% | 4 | 10.0 | 0.79 | 1.5% |
| disruption_expediting | 18 | +1566.14 | 378.75 | 5.7% | 5 | 10.0 | 1.17 | 1.5% |
| disruption_expediting | 19 | +384.73 | 157.03 | 3.9% | 5 | 10.0 | 0.80 | 1.5% |
| disruption_expediting | 23 | +1070.86 | 348.51 | 2.9% | 4 | 4.0 | 0.80 | 1.5% |

The signs are exploratory. No multiple-testing adjustment, independent decision evaluation or
certification was performed. Unresolved contexts could hide additional misses. These counts depend
on the guard and threshold. They cannot establish a true sparse exception class, attribute a cause
to one covariate, or establish economic superiority over a direct race.

## Measured work

| Network | Blocks | Mean CPU ms | Mean wall ms | Median wall ms | Events/block | Total events |
|---|---:|---:|---:|---:|---:|---:|
| fast_control | 16 | 0.331 | 0.331 | 0.320 | 131.5 | 2,104 |
| medium_6store | 768 | 4.919 | 4.920 | 4.416 | 3786.8 | 2,908,271 |
| large_12store | 768 | 7.763 | 7.764 | 7.391 | 7199.8 | 5,529,444 |

One process ran 1,552 fresh CRN blocks, 3,104 simulated arms and the same
number of trajectories, one per arm. No batching or delays. The control uses only the buffer pair.
Block clocks include path generation and both policies. The simulator processed 8,439,819
events in 9.745 CPU seconds and 9.746 wall seconds. Events count state
updates, arriving lots, demand and review per store, node-periods with expiry and nonempty dispatches
per route. The largest absolute conservation error was **0 units**.

Pilot elapsed time was 9.793 s (9.792 CPU s). Rule projection took
0.26 ms, summaries and scoring 17.60 ms, and
setup, dispatch and accounting 29.02 ms. Peak process RSS was
94.0 MiB. These clocks exclude module imports and report I/O. No optimization,
surrogate fitting, scheduler or external ledger ran. The fast control changes both size and horizon.

## Operating law and checks

- The supplier starts normal, with no pipeline or backlog anywhere. The DC and stores start with
  fresh incumbent targets in both arms. Normal capacity is 135% of expected demand, rounded up.
  Disruption retains 35% rounded down and adds a period of delay. Daily recovery probability is 35%.
- Store demand is Poisson with an optional shared Poisson component. The supplier quotes a lead
  of zero or one before the disruption increment. Truck leads are one or two with probabilities
  0.75 and 0.25. A positive lead counts full intervening demand periods. Zero delivers at close.
- Each day updates supply and receives arrivals, serves demand by FEFO, ages stock and transit,
  allocates orders, expedites and replenishes, then charges cost. Outbound FEFO excludes lots
  certain to expire on the fastest trip. A longer trip can still cause expiry. The DC rations
  proportionally within equal-penalty tiers. Priority serves expensive tiers first.
- The buffer step adds half a protection-period demand standard deviation rounded up. In disruption,
  emergency delivery restores up to one day of on-hand cover, capped per store. It ignores incoming
  trucks, so a rushed unit can become surplus. All three changes are separate.
- The full networks use 14 warm-up days and 56 measured days. The fast control uses 2 and 8.
  Daily costs include 0.35 per residual on-hand unit before aging, 2.65 per expiry, store-specific
  lost-sale penalties, 0.25 per regular shipment unit and 7 per emergency unit. Terminal credit is
  zero, including transit. Service is priced through lost sales with no separate fill constraint.
- The integrity suite checks every node and age cohort, FEFO traces, transit expiry, backlog,
  terminal credit, path replay and the exact one-day Poisson Newsvendor reduction. The split test
  reads only network specifications. The simulator and catalogs were frozen in `e30c93cb`.
- At that freeze, all 4,096 Newsvendor cycles matched the pathwise loss for target 7, Poisson
  mean 6, holding 0.5, spoilage 1.5 and penalty 9. With seed 412, mean cost was 8.502930
  (SE 0.159514), 1.4574 SE from the exact 8.270458. A separate 48-block two-store test
  gave ρ = 0.990252 and contrast variance 179.33 versus 17,282.77 with independent seeds.

## Reproduction

Run from the package root with Python 3.10.12 and NumPy 2.2.6.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src python3 -m pytest -W error -v -s tests/test_phase0_des_integrity.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src python3 -m shared_rule_simopt.experiments.run_phase0_des_pilot
```

The [JSON summary](phase0_des_pilot_summary.json) records the design digest, features, paired estimates,
rates in keep/change order, guard patterns, duplicates and Hamming distances. Fill is immediate service
divided by demand. Spoilage uses opening measured stock including transit plus new supply as its
denominator. The rush share uses all shipments to stores. The law is
`inventory-periodic-v1`. SeedSequence uses (20261217, network number, zero-based intervention index,
zero-based block index), with network zero reserved for the control. Timings and memory vary by run.
