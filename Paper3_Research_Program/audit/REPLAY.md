# Deterministic replay of the public control records

The old comparison checked a historical receipt. That byte hash included process time, so an identical run in a fresh directory could not pass it. The verifier now pins the public inputs, the canonical content of each reduced file, the index for all 32 runs, the hashes of stderr files and the final 144 source rows with DZN hashes. CPU time and full file hashes are separate receipts for each execution. Never replace an old receipt with the hash from a later run.

Use the five files from [Zenodo 18663551](https://doi.org/10.5281/zenodo.18663551) in one directory named by PUBLIC, and use the unchanged ZIP from [Zenodo 20044686](https://doi.org/10.5281/zenodo.20044686) as CHECKER. The five files are unl.csv, scheduling.csv, unl.gourd.csv, unl-logs.tar.xz and scheduling-cuts.csv. CODE denotes this directory of scripts. Use absolute paths. Run in a new writable working directory with Python 3.10 and assertions enabled.

```bash
set -e
python3 -B "$CODE/public_records.py" "$PUBLIC" 0 3 1
python3 -B "$CODE/test_index.py" records/2.json
python3 -B "$CODE/verify_lifting.py" "$PUBLIC" records "$CHECKER" 0 1 1
python3 -B "$CODE/test_index.py" records/2.json verification.json
```

The first command also supports three separate ranges 0 1, 1 2 and 2 3 in the same fresh directory. Keep the barrier before validation. Content is SHA-256 of the rows object only, with string run IDs and UTF-8 JSON using sorted keys, compact separators and Python's default ASCII escaping. The CLI outputs both the content hash and that execution's receipt hash. Metadata CPU time is excluded only from the former. This is an integrity comparison with a known release, not authentication of a self-reported runtime or a new solver run.

## Checks

* New CPU time, reordered keys and whitespace pass the input contract. A different stage, dropped run or altered stderr fingerprint each fails. The initial repair used numeric run IDs before encoding, sorting them numerically. That attempt failed solely on the archive stage. The correction converts them to strings before sorting and includes a regression for the conversion.
* The CSV extraction paths verified 5 and 51 matched groups. Both completed before the run-key repair. Their code paths did not change. The archive-only retry in a new directory and the subsequent lifting verification passed. All four canonical hashes agree with the initial study. This tested the staged path, without another solve, and retained the failed attempt.
* The historical 32-run full receipt had SHA-256 d929ec8a8f16bba68b012fc49b3aebb138d4a7d43c477d807a9ec1c997dc0469. The new receipt has SHA-256 52a1ed288082110302896eb9375ee7ff594d216f020b32491a580e04f6375ddb. Both canonical index hashes are d9f56b98b9401e0b1b58b2224f349322a051c54315a2d21613867c2fe9b26a0f. The verified result content hash is 6c84e49c1c8005eaf744e516d7d854b3bfe201acb7f809a31d1293e019bfe18f.
* Numerical results, original thresholds and scope from comparisons.md are unchanged. The medians of comparisons retaining the original controls are all zero. The comparison with only the public column omits those controls and has medians 21.5 and 183.5 on the two groups.

### Output order

The previous repair accepted permuted index keys but iterated them in serialization order. For that revision, reversing the index could change the order of the 80 stderr rows and invalidate the final digest. The new version checks the entire index first, then iterates its 32 decimal run IDs in numerical order. This agrees with the manifest line order on the pinned release. The last command above projects existing verified rows through original, 181/336-swapped, lexicographic and reversed indices. It checks row order and exact digest preservation without revalidating raw traces. The canonical JSON used to hash the index itself still sorts string keys lexicographically.
