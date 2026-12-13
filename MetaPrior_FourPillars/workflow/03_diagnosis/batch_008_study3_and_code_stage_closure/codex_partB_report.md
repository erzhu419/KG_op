Implemented Round 8 Part B across **exactly nine new files**. All 353 tests passed, both frozen digests remain unchanged, and the full 16,384-draw experiment was not run.

The [preregistration](docs/study3_preregistration.md) and [Study 3 package](src/metaprior_study3/) cover all five stochastic controls, 29 risks, costed observation streams, analytical bounds, delayed-access economics, rational Lemma 4 checks, sharding, and read-only replay.

## Verification

| Check | Result |
|---|---|
| `pytest -p no:cacheprovider -q tests/test_study3.py` | **63 passed in 28.17s** |
| `pytest -p no:cacheprovider -q tests/` | **353 passed in 141.53s (0:02:21)** |
| Scalar versus batched decisions and regrets | Bit-identical across all 10 cells |
| Smoke run and read-only replay | Passed |
| Frozen producer digests | Both matched |

The full suite ran in a byte-verified temporary copy because this checkout lacks three existing MMLIB development fixtures. I linked only those checksum-verified development fixtures from the existing workspace. The repository's `data/` directory remained untouched.

### Smoke output

```text
SMOKE ONLY: 1 shard(s), 32 draws, 29 risks, 0 failed draws
SMOKE ONLY: 1 shard(s), 32 draws, 29 risks, 0 failed draws
Total calls: 318464
CODE VERIFICATION ONLY: [(48, 0, 256), (12, 0, 256)]
Report sections: 6
Grid rows (advance, delayed, Lemma 4): 240 240 30
Temporary directory removed: True
```

The decoder's zero errors permit no inference about bound tightness.

### Single-thread benchmark

| Cell | Draws | Wall time |
|---|---:|---:|
| Menu, L=128, C=800 | 256 | 7.816988 s |
| Cube, L=128, C=224 | 256 | 3.184767 s |

Projected cluster wall time is **147.075 seconds** with 32 concurrent 512-draw shards, conservatively charging all nine menu cells at the slowest measured menu rate. This excludes startup, I/O, and replay.

## Digests

```text
metaprior_var.shards.source_digest()
320e4ad9af14f196bb5faf1a52b6b105027640ffec0a4c3375abbdee3b80c972

metaprior_mmlib.dev_gate.producer_digest()
92847d382736886dbdd3433e07b9a287bc859a753abeb475702fa2b3404439ce

study3_producer_digest()
2dd03ea0306e50a9d44e8c9a656d30e415da35b03342e849753824a356d731bb

protocol_sha256()
0a39a9f5f5985a46c9348af0141166d9bf2d3934f3be82d18e1df60d1db01db8
```

## Git status

```text
 M workflow/loop_active.json
 M workflow/loop_state_code.json
?? docs/study3_preregistration.md
?? scripts/run_study3.py
?? scripts/summarize_study3.py
?? src/metaprior_study3/
?? tests/test_study3.py
```

Both workflow modifications predated this task and remain untouched.

## Numerical disclosures

- The ruling's exact Hoeffding formula evaluates to `0.014674378368306725`, slightly different from the prompt's decimal approximation. The implementation uses the formula.
- Continuous crossing point estimates use the optimistic \(P_g=0\) endpoint. Both uncertainty bounds are retained.
- Archive scale-invariance tests pass byte-for-byte using extended-precision products. Arbitrarily pre-rounded binary64 inputs can still introduce last-bit differences.
- The positive \(M=48\) transfer bracket width falls below binary64 resolution. The report retains its width separately.

**Ready for independent pre-run audit.** Official cluster execution and code-stage closure remain pending.