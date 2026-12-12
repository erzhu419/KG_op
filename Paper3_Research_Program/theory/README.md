# When do moment relaxations detect an impossible binary subspace?

This is a standalone mathematical manuscript. Its tests concern one cubic objective on a deterministic incidence structure. The inequalities in Theorems 2 and 4 do not claim matching constructions at every level. The exact values in Theorem 3 concern the stated joint tests.

## Reproduction

Use pdfLaTeX with amsmath, amsthm, fancyhdr, geometry, hyperref, microtype and booktabs. Run the following in an empty build directory containing these files.

```bash
pdflatex -interaction=nonstopmode -halt-on-error -no-shell-escape binary_moments.tex
pdflatex -interaction=nonstopmode -halt-on-error -no-shell-escape binary_moments.tex
python3 -B check_rank.py
python3 -B check_loss.py
python3 -B check_anchors.py
python3 -B check_energy.py
python3 -B check_fano.py
python3 -B check_cg.py
python3 -B check_dimension.py
python3 -B check_dense.py
python3 -B check_sections.py
```

The arithmetic checks use Python 3 and SymPy. Leave assertions enabled. They require no optimizer, data or internet connection.

| Check | Scope |
|---|---|
| check_rank.py | Subspace identities, small parameter checks, exceptional four-bit atoms and the integer table |
| check_loss.py | Prefix square, constants and strengthened finite bounds on selected cardinalities |
| check_anchors.py | Symbolic signed-event tables, endpoint packing and the order-two determinant |
| check_energy.py | Boolean and correlation identities for the order-three obstruction |
| check_fano.py | Two seven-point Boolean squares and the affine cancellation of unknown masses in Section 11.4 |
| check_cg.py | Rooted cube-tree identity, averaging and the two-direction refinement in Section 12 |
| check_dimension.py | Full-rank contradiction, negative kernel direction and sharp matrix dimension |
| check_dense.py | Complement identities and all five classes of perturbation |
| check_sections.py | Both anchor signs, their pair orbits, and lifting along linear sections |

These checks guard against algebraic and transcription errors. The mathematical proofs in the manuscript are required for the general results.

## Scope of the dimension results

Theorem 5 gives the exact ambient dimension threshold for the matrix test. Theorem 6 characterizes the dense interval, including the failure at order two when at least two points are missing. Theorem 7 gives necessary and sufficient conditions at one and two anchors and a sufficient condition above that. These results concern one deterministic family. No solver timing or general benchmark claim follows.
