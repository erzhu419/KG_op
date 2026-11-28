"""Stalagmite conditional solution generators (v1.2.1).

Exposes:
- L1ParametricLaw: Equivariant item+global parametric law + capped low-rank residual subspace.
- L2AnalyticGMM: Direct regularized Conditional GMM p(z | phi(C)) (Langevin off by default).
- L2NeuralCFM: Single-threaded CPU PyTorch Conditional Flow Matching with explicit space_mode.
"""

from src.stalagmite.l1_parametric_law import L1ParametricLaw
from src.stalagmite.l2_analytic_gmm import L2AnalyticGMM
from src.stalagmite.l2_neural_cfm import L2NeuralCFM

__all__ = [
    "L1ParametricLaw",
    "L2AnalyticGMM",
    "L2NeuralCFM",
]
