p0_count: 0  
p1_count: 0  
verdict: pass

All four gates passed at `13b23c8e1b49b21951874eb9299513ca09654074`.

- Both read-only `--verify-only` runs exited `0`, including under `-O`. The AST contained zero `assert` statements.
- All 29 in-memory mutations raised the expected `ValueError`, including independent checks of all 18 populated EC.3 `N_BE_full` cells and all four displayed EC.6 epoch-zero certification rates.
- All 23 package files had zero anonymity-marker hits. No `__pycache__` directories were present. The manifest matched the pinned SHA-256 and preserved all 2,131 content digests verbatim, with exactly the 12 documented receipt filename substitutions.
- The `paper/` diff against `e6149cb` was empty. The 43-page PDF and all 12 `.tex` and `.bib` files are unchanged.