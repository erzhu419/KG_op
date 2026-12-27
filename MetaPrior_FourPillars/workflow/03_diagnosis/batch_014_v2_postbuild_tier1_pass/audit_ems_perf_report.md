| Severity | File:line | Finding |
|---|---|---|
| P1 | `src/metaprior_ems/shift.c:534–537,599` | Skipping blocked zones changes deadline polling. Reproduced a 1 ms deadline where HEAD timed out with zero completed calls, while the optimized kernel charged one after approximately 2.7 ms. |
| P1 | `src/metaprior_ems/data_custodian.py:585–589,632–638` | Cache integrity relies on a self-contained checksum. An altered, internally consistent cache can supply different fitted values or unauthorized trace dates without detection. |
| P1 | `src/metaprior_ems/data_custodian.py:626,654,671` | Hashing and parsing reopen monthly files separately. Reproduced cached responses of 390 seconds under the verified digest of original 330-second observations. |
| P1 | `src/metaprior_ems/data_custodian.py:620,628–632,642` | The roads digest is never compared against `roads_manifest.json`. Reproduced acceptance of a same-vintage road modification that changed the fitted travel matrix. |