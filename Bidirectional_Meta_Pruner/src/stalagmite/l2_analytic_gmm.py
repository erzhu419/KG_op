"""L2-Analytic Stalagmite: Direct regularized Conditional GMM p(z | phi(C)).

Implements v1.2.1 contracts (P0-4):
- Primary mode fits regularized joint Gaussian Mixture over (phi(C), z) with frozen ridge
  regularization `cov_reg` and eigenvalue floor `eig_floor`, then samples directly and
  analytically from p(z | phi(C)) via exact Schur-complement conditional means/covariances
  and exact conditional mixture responsibilities.
- `mode="base"` emits `SamplingSemantics.BASE_GENERATOR` (NEVER claims conditioning on R(C)).
- Only exact rejection against `cut_domain` emits `SamplingSemantics.EXACT_CONDITIONAL_REJECTION`.
- Optional Langevin refinement (`use_langevin=False` by default) tags
  `SamplingSemantics.APPROXIMATE_CONDITIONAL_MCMC`.
"""

from __future__ import annotations
from dataclasses import replace

import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from src.core.interfaces import (
    CostBreakdown,
    CutDomain,
    RepairResult,
    SampleResult,
    SamplingSemantics,
    StalagmiteModel,
    StructuredContext,
)
from src.stalagmite.l1_parametric_law import (
    L1ParametricLaw,
    apply_sampling_mode,
    extract_invariant_context_features,
)


def _regularize_spd(
    cov: np.ndarray, cov_reg: float, eig_floor: float
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Symmetrize covariance, add ridge `cov_reg`, enforce `eig_floor`, return (cov_spd, chol, logdet)."""
    sym = 0.5 * (cov + cov.T) + cov_reg * np.eye(cov.shape[0], dtype=np.float64)
    eigvals, eigvecs = np.linalg.eigh(sym)
    clamped = np.maximum(eigvals, eig_floor)
    spd = (eigvecs * clamped[None, :]) @ eigvecs.T
    spd = 0.5 * (spd + spd.T)
    chol = np.linalg.cholesky(spd)
    logdet = float(np.sum(np.log(clamped)))
    return spd, chol, logdet


def _log_gaussian_chol(x: np.ndarray, mean: np.ndarray, chol: np.ndarray, logdet: float) -> float:
    """Compute exact log N(x | mean, chol @ chol.T) for a single vector x."""
    diff = x - mean
    sol = np.linalg.solve(chol, diff)
    d = float(x.size)
    return float(-0.5 * (d * np.log(2.0 * np.pi) + logdet + float(np.dot(sol, sol))))


def _log_gaussian_batch(X: np.ndarray, mean: np.ndarray, chol: np.ndarray, logdet: float) -> np.ndarray:
    """Compute exact log N(X[i] | mean, chol @ chol.T) for batch X of shape (N, D)."""
    diff = (X - mean[None, :]).T  # (D, N)
    sol = np.linalg.solve(chol, diff)  # (D, N)
    quad = np.sum(sol ** 2, axis=0)
    d = float(X.shape[1])
    return -0.5 * (d * np.log(2.0 * np.pi) + logdet + quad)


@dataclass
class _ConditionalGMMComponent:
    prior_weight: float
    mu_phi: np.ndarray
    chol_phi: np.ndarray
    logdet_phi: float
    mu_z: np.ndarray
    gain_z_given_phi: np.ndarray  # Sigma_{z,phi} Sigma_{phi,phi}^{-1}
    cov_z_given_phi: np.ndarray
    chol_z_given_phi: np.ndarray
    prec_z_given_phi: np.ndarray
    logdet_z_given_phi: float


@dataclass
class _OnlineGMMTargetState:
    elite_mean_z: np.ndarray
    elite_chol_z: np.ndarray
    blend_weight: float
    effective_n: float
    variance_ratio: float
    collapse_warning: float


class L2AnalyticGMM(StalagmiteModel):
    """Direct regularized Conditional GMM p(z | phi(C)) via joint (phi(C), z) conditioning."""

    name: str = "L2_AnalyticGMM"

    def __init__(
        self,
        n_components: int = 3,
        cov_reg: float = 1e-3,
        eig_floor: float = 1e-4,
        max_ctx_dim: int = 8,
        em_iters: int = 40,
        em_tol: float = 1e-5,
        use_langevin: bool = False,
        langevin_steps: int = 15,
        langevin_step_size: float = 0.03,
        online_shrinkage: float = 0.45,
        temperature: float = 1.0,
        max_rejection_factor: int = 64,
    ) -> None:
        if n_components < 1:
            raise ValueError(f"n_components must be >= 1, got {n_components}")
        if cov_reg <= 0.0 or eig_floor <= 0.0:
            raise ValueError("cov_reg and eig_floor must be strictly positive")
        self.n_components = int(n_components)
        self.cov_reg = float(cov_reg)
        self.eig_floor = float(eig_floor)
        self.max_ctx_dim = int(max_ctx_dim)
        self.em_iters = int(em_iters)
        self.em_tol = float(em_tol)
        self.use_langevin = bool(use_langevin)
        self.langevin_steps = int(langevin_steps)
        self.langevin_step_size = float(langevin_step_size)
        self.online_shrinkage = float(online_shrinkage)
        self.temperature = float(temperature)
        self.max_rejection_factor = int(max_rejection_factor)

        self._fitted: bool = False
        self._use_custom_codec: bool = False
        self._encode_fn: Optional[Callable[[StructuredContext, np.ndarray], np.ndarray]] = None
        self._decode_fn: Optional[
            Callable[[StructuredContext, np.ndarray, np.random.Generator], np.ndarray]
        ] = None
        self._canonicalize_items: bool = False
        self.effective_components: int = 0

        # Context feature standardization + optional frozen PCA compression
        self._phi_mean: Optional[np.ndarray] = None
        self._phi_std: Optional[np.ndarray] = None
        self._phi_proj: Optional[np.ndarray] = None  # (raw_phi_dim, d_phi)

        # Latent z standardization
        self._z_mean: Optional[np.ndarray] = None
        self._z_std: Optional[np.ndarray] = None

        self._components: List[_ConditionalGMMComponent] = []
        self._prior_trace_var: float = 1.0
        self._online_states: Dict[str, _OnlineGMMTargetState] = {}

    def _encode_phi(self, context: StructuredContext) -> np.ndarray:
        assert self._phi_mean is not None and self._phi_std is not None and self._phi_proj is not None
        raw = extract_invariant_context_features(context)
        norm = (raw - self._phi_mean) / self._phi_std
        return norm @ self._phi_proj

    def _init_kmeans_pp(
        self, U: np.ndarray, k: int, rng: np.random.Generator
    ) -> np.ndarray:
        """Deterministic-by-rng k-means++ initialization on joint matrix U (N, D)."""
        n, d = U.shape
        centers = np.empty((k, d), dtype=np.float64)
        first_idx = int(rng.integers(0, n))
        centers[0] = U[first_idx]
        closest_sq = np.sum((U - centers[0:1]) ** 2, axis=1)
        for c_idx in range(1, k):
            total = float(np.sum(closest_sq))
            if total <= 1e-14:
                pick = int(rng.integers(0, n))
            else:
                probs = closest_sq / total
                pick = int(rng.choice(n, p=probs))
            centers[c_idx] = U[pick]
            dist_sq = np.sum((U - centers[c_idx : c_idx + 1]) ** 2, axis=1)
            closest_sq = np.minimum(closest_sq, dist_sq)
        return centers

    def fit(
        self,
        contexts: List[StructuredContext],
        solutions: List[np.ndarray],
        encode_fn: Optional[Callable[[StructuredContext, np.ndarray], np.ndarray]] = None,
        rng: Optional[np.random.Generator] = None,
        decode_fn: Optional[
            Callable[[StructuredContext, np.ndarray, np.random.Generator], np.ndarray]
        ] = None,
    ) -> CostBreakdown:
        t0 = time.perf_counter()
        if len(contexts) != len(solutions) or len(contexts) == 0:
            raise ValueError("contexts and solutions must be non-empty and equal length")

        local_rng = rng if rng is not None else np.random.default_rng(0)
        n_train = len(contexts)
        self._online_states.clear()
        self._use_custom_codec = encode_fn is not None
        self._encode_fn = encode_fn
        if decode_fn is not None:
            self._decode_fn = decode_fn

        if self._use_custom_codec:
            self._canonicalize_items = False
            Z_raw = np.stack(
                [np.asarray(encode_fn(c, s), dtype=np.float64).ravel() for c, s in zip(contexts, solutions)],  # type: ignore[misc]
                axis=0,
            )
        else:
            all_aligned = all(L1ParametricLaw._is_item_aligned(c) for c in contexts)
            self._canonicalize_items = all_aligned
            Z_raw = np.stack(
                [
                    L1ParametricLaw._native_to_latent(c, s, canonicalize_items=all_aligned)
                    for c, s in zip(contexts, solutions)
                ],
                axis=0,
            )

        # Standardize context features and project to frozen low-dim subspace so joint covariance stays well-posed
        Phi_raw = np.stack([extract_invariant_context_features(c) for c in contexts], axis=0)
        self._phi_mean = np.mean(Phi_raw, axis=0)
        self._phi_std = np.maximum(np.std(Phi_raw, axis=0), 1e-6)
        Phi_norm = (Phi_raw - self._phi_mean) / self._phi_std

        d_phi = min(self.max_ctx_dim, Phi_norm.shape[1], max(1, n_train - 1))
        if d_phi < Phi_norm.shape[1] and n_train > 1:
            _, _, vt = np.linalg.svd(Phi_norm, full_matrices=False)
            self._phi_proj = vt[:d_phi, :].T
        else:
            self._phi_proj = np.eye(Phi_norm.shape[1], d_phi, dtype=np.float64)
        Phi = Phi_norm @ self._phi_proj  # (n_train, d_phi)

        # Standardize Z
        self._z_mean = np.mean(Z_raw, axis=0)
        self._z_std = np.maximum(np.std(Z_raw, axis=0), 0.05)
        Z = (Z_raw - self._z_mean) / self._z_std
        d_z = Z.shape[1]

        U = np.concatenate([Phi, Z], axis=1)  # (n_train, d_phi + d_z)
        d_joint = U.shape[1]

        # Cap effective components so even M_trn = 4 is numerically well-posed while allowing multimodality
        k_eff = min(self.n_components, max(1, n_train // 2)) if n_train >= 2 else 1
        self.effective_components = int(k_eff)

        means = self._init_kmeans_pp(U, k_eff, local_rng)
        weights = np.full(k_eff, 1.0 / k_eff, dtype=np.float64)
        base_cov = np.cov(U, rowvar=False) if n_train > 1 else np.eye(d_joint, dtype=np.float64)
        if base_cov.ndim == 0:
            base_cov = np.array([[float(base_cov)]], dtype=np.float64)
        covs: List[np.ndarray] = []
        chols: List[np.ndarray] = []
        logdets: List[float] = []
        for _ in range(k_eff):
            spd, ch, ld = _regularize_spd(base_cov, self.cov_reg, self.eig_floor)
            covs.append(spd)
            chols.append(ch)
            logdets.append(ld)

        prev_ll = -np.inf
        for _ in range(self.em_iters):
            log_resp = np.empty((n_train, k_eff), dtype=np.float64)
            for j in range(k_eff):
                log_resp[:, j] = np.log(max(weights[j], 1e-12)) + _log_gaussian_batch(
                    U, means[j], chols[j], logdets[j]
                )
            max_lr = np.max(log_resp, axis=1, keepdims=True)
            lse = max_lr + np.log(np.sum(np.exp(log_resp - max_lr), axis=1, keepdims=True))
            ll = float(np.mean(lse))
            resp = np.exp(log_resp - lse)

            nk = np.maximum(np.sum(resp, axis=0), 1e-8)
            weights = nk / float(n_train)
            weights = np.maximum(weights, 1e-6)
            weights /= np.sum(weights)

            for j in range(k_eff):
                w_col = resp[:, j : j + 1] / nk[j]
                means[j] = np.sum(w_col * U, axis=0)
                diff = U - means[j : j + 1]
                emp_cov = (diff * w_col).T @ diff
                spd, ch, ld = _regularize_spd(emp_cov, self.cov_reg, self.eig_floor)
                covs[j] = spd
                chols[j] = ch
                logdets[j] = ld

            if abs(ll - prev_ll) < self.em_tol:
                break
            prev_ll = ll

        # Precompute exact conditional Gaussian blocks p(z | phi) for every component
        self._components = []
        cond_traces: List[float] = []
        for j in range(k_eff):
            mu_phi = means[j, :d_phi].copy()
            mu_z = means[j, d_phi:].copy()
            sig_pp = covs[j][:d_phi, :d_phi]
            sig_pz = covs[j][:d_phi, d_phi:]
            sig_zp = covs[j][d_phi:, :d_phi]
            sig_zz = covs[j][d_phi:, d_phi:]

            sig_pp_spd, chol_pp, logdet_pp = _regularize_spd(sig_pp, self.cov_reg, self.eig_floor)
            # Exact gain: Sigma_{z,phi} Sigma_{phi,phi}^{-1}
            gain = np.linalg.solve(sig_pp_spd, sig_zp.T).T
            raw_cond_cov = sig_zz - gain @ sig_pz
            cond_spd, chol_cond, logdet_cond = _regularize_spd(
                raw_cond_cov, self.cov_reg, self.eig_floor
            )
            prec_cond = np.linalg.inv(cond_spd)
            cond_traces.append(float(np.mean(np.diag(cond_spd))))

            self._components.append(
                _ConditionalGMMComponent(
                    prior_weight=float(weights[j]),
                    mu_phi=mu_phi,
                    chol_phi=chol_pp,
                    logdet_phi=logdet_pp,
                    mu_z=mu_z,
                    gain_z_given_phi=gain,
                    cov_z_given_phi=cond_spd,
                    chol_z_given_phi=chol_cond,
                    prec_z_given_phi=prec_cond,
                    logdet_z_given_phi=logdet_cond,
                )
            )

        # Baseline marginal variance in standardized z-space is O(1); avoid tiny conditional floor denominator
        self._prior_trace_var = float(max(np.mean(cond_traces), 0.25))
        self._fitted = True
        fit_sec = time.perf_counter() - t0
        return CostBreakdown(wall_sec=fit_sec, offline_fit_sec=fit_sec)

    def conditional_distribution(
        self, context: StructuredContext
    ) -> Tuple[np.ndarray, List[np.ndarray], List[np.ndarray], List[np.ndarray], List[float]]:
        """Return exact conditional mixture (weights, cond_means, cond_chols, cond_precs, cond_logdets) in standardized z-space."""
        phi = self._encode_phi(context)
        k = len(self._components)
        log_w = np.empty(k, dtype=np.float64)
        cond_means: List[np.ndarray] = []
        cond_chols: List[np.ndarray] = []
        cond_precs: List[np.ndarray] = []
        cond_logdets: List[float] = []

        for j, comp in enumerate(self._components):
            log_w[j] = np.log(max(comp.prior_weight, 1e-12)) + _log_gaussian_chol(
                phi, comp.mu_phi, comp.chol_phi, comp.logdet_phi
            )
            cond_means.append(comp.mu_z + comp.gain_z_given_phi @ (phi - comp.mu_phi))
            cond_chols.append(comp.chol_z_given_phi)
            cond_precs.append(comp.prec_z_given_phi)
            cond_logdets.append(comp.logdet_z_given_phi)

        log_w -= np.max(log_w)
        w = np.exp(log_w)
        w /= np.sum(w)

        online = self._online_states.get(context.instance_id)
        if online is not None and online.blend_weight > 0.0:
            lam = online.blend_weight
            w = np.append((1.0 - lam) * w, lam)
            cond_means.append(online.elite_mean_z)
            cond_chols.append(online.elite_chol_z)
            elite_cov = online.elite_chol_z @ online.elite_chol_z.T
            cond_precs.append(np.linalg.inv(elite_cov))
            cond_logdets.append(2.0 * float(np.sum(np.log(np.diag(online.elite_chol_z)))))

        return w, cond_means, cond_chols, cond_precs, cond_logdets

    def _score_z(
        self,
        z: np.ndarray,
        weights: np.ndarray,
        means: List[np.ndarray],
        chols: List[np.ndarray],
        precs: List[np.ndarray],
        logdets: List[float],
    ) -> np.ndarray:
        """Compute exact score grad_z log p(z | phi(C)) for optional Langevin refinement."""
        k = weights.size
        log_comp = np.empty(k, dtype=np.float64)
        grads = np.empty((k, z.size), dtype=np.float64)
        for j in range(k):
            log_comp[j] = np.log(max(weights[j], 1e-12)) + _log_gaussian_chol(
                z, means[j], chols[j], logdets[j]
            )
            grads[j] = -precs[j] @ (z - means[j])
        log_comp -= np.max(log_comp)
        post = np.exp(log_comp)
        post /= np.sum(post)
        return np.sum(post[:, None] * grads, axis=0)

    def sample(
        self,
        context: StructuredContext,
        n: int,
        rng: np.random.Generator,
        cut_domain: Optional[CutDomain] = None,
        mode: str = "base",
        decode_fn: Optional[
            Callable[[StructuredContext, np.ndarray, np.random.Generator], np.ndarray]
        ] = None,
        repair_fn: Optional[Callable[[StructuredContext, np.ndarray, float], RepairResult]] = None,
    ) -> SampleResult:
        sample_start = time.perf_counter()
        if not self._fitted:
            raise RuntimeError("L2AnalyticGMM must be fitted before sample()")
        eff_decode_fn = decode_fn if decode_fn is not None else self._decode_fn
        if self._use_custom_codec and eff_decode_fn is None:
            raise ValueError("decode_fn must be provided when L2AnalyticGMM was fitted with encode_fn")

        assert self._z_mean is not None and self._z_std is not None
        w, cond_means, cond_chols, cond_precs, cond_logdets = self.conditional_distribution(context)
        d_z = self._z_mean.size
        norm_mode = mode.strip().lower()
        run_mcmc = self.use_langevin or norm_mode in (
            "mcmc",
            "langevin",
            "approximate_conditional_mcmc",
        )

        def _draw_standardized_z(k: int, local_rng: np.random.Generator) -> np.ndarray:
            comp_idx = local_rng.choice(w.size, size=k, p=w)
            eps = local_rng.standard_normal((k, d_z))
            out_z = np.empty((k, d_z), dtype=np.float64)
            for idx in range(k):
                cj = int(comp_idx[idx])
                out_z[idx] = cond_means[cj] + cond_chols[cj] @ eps[idx]
            return out_z

        def _decode_batch(z_std_batch: np.ndarray, local_rng: np.random.Generator) -> np.ndarray:
            z_unnorm = z_std_batch * self._z_std[None, :] + self._z_mean[None, :]  # type: ignore[index]
            if eff_decode_fn is not None:
                return np.stack([eff_decode_fn(context, row, local_rng) for row in z_unnorm], axis=0)
            return np.stack(
                [
                    L1ParametricLaw._latent_to_latent_or_native(context, row, local_rng, self._canonicalize_items)
                    if hasattr(L1ParametricLaw, "_latent_to_latent_or_native")
                    else L1ParametricLaw._latent_to_native(
                        context,
                        row,
                        local_rng,
                        canonicalize_items=self._canonicalize_items
                        and L1ParametricLaw._is_item_aligned(context),
                        stochastic_binary=True,
                    )
                    for row in z_unnorm
                ],
                axis=0,
            )

        if run_mcmc:
            z_cur = _draw_standardized_z(n, rng)
            dt = self.langevin_step_size
            noise_scale = np.sqrt(2.0 * dt)
            for _ in range(self.langevin_steps):
                for i in range(n):
                    grad = self._score_z(
                        z_cur[i], w, cond_means, cond_chols, cond_precs, cond_logdets
                    )
                    z_prop = z_cur[i] + dt * np.clip(grad, -25.0, 25.0) + noise_scale * rng.standard_normal(d_z)
                    if cut_domain is not None:
                        x_prop = _decode_batch(z_prop[None, :], rng)[0]
                        if cut_domain.contains(x_prop):
                            z_cur[i] = z_prop
                        else:
                            # Soft pullback toward conditional mode if outside cut_domain
                            z_cur[i] = 0.85 * z_cur[i] + 0.15 * z_prop
                    else:
                        z_cur[i] = z_prop
            samples = _decode_batch(z_cur, rng)
            wall = time.perf_counter() - sample_start
            n_ret = int(samples.shape[0])
            return SampleResult(
                samples=samples,
                sampling_semantics=SamplingSemantics.APPROXIMATE_CONDITIONAL_MCMC,
                wall_sec=wall,
                accepted_ratio=None,
                metadata={
                    "model": self.name,
                    "effective_components": int(w.size),
                    "langevin_steps": self.langevin_steps,
                    "effective_cost_per_returned_sample": (
                        wall / float(n_ret) if n_ret > 0 else float(np.inf)
                    ),
                },
            )

        result = apply_sampling_mode(
            raw_draw_fn=lambda k, local_rng: _decode_batch(
                _draw_standardized_z(k, local_rng), local_rng
            ),
            context=context,
            n=n,
            rng=rng,
            cut_domain=cut_domain,
            mode=mode,
            repair_fn=repair_fn,
            max_rejection_factor=self.max_rejection_factor,
            extra_metadata={
                "model": self.name,
                "effective_components": int(w.size),
                "conditional_weights": w.tolist(),
                "cov_reg": self.cov_reg,
                "eig_floor": self.eig_floor,
            },
        )
        total_wall = time.perf_counter() - sample_start
        synced_meta = dict(result.metadata)
        n_ret = int(result.samples.shape[0])
        synced_meta["effective_cost_per_returned_sample"] = (
            total_wall / float(n_ret) if n_ret > 0 else float(np.inf)
        )
        return replace(result, wall_sec=total_wall, metadata=synced_meta)

    def update_online(
        self,
        context: StructuredContext,
        verified_solutions: List[np.ndarray],
        objectives: List[float],
        encode_fn: Optional[Callable[[StructuredContext, np.ndarray], np.ndarray]] = None,
    ) -> Dict[str, float]:
        if not self._fitted:
            raise RuntimeError("L2AnalyticGMM must be fitted before update_online()")
        if len(verified_solutions) != len(objectives):
            raise ValueError("verified_solutions and objectives must have the same length")
        if len(verified_solutions) == 0:
            return {"effective_n": 0.0, "variance_ratio": 1.0, "collapse_warning": 0.0}

        assert self._z_mean is not None and self._z_std is not None
        eff_encode_fn = encode_fn if encode_fn is not None else self._encode_fn
        if eff_encode_fn is not None:
            Z_raw = np.stack(
                [np.asarray(eff_encode_fn(context, x), dtype=np.float64).ravel() for x in verified_solutions],
                axis=0,
            )
        else:
            Z_raw = np.stack(
                [
                    L1ParametricLaw._native_to_latent(
                        context,
                        x,
                        canonicalize_items=self._canonicalize_items
                        and L1ParametricLaw._is_item_aligned(context),
                    )
                    for x in verified_solutions
                ],
                axis=0,
            )

        obj_arr = np.asarray(objectives, dtype=np.float64)
        finite_mask = np.isfinite(obj_arr)
        if not np.any(finite_mask):
            return {"effective_n": 0.0, "variance_ratio": 1.0, "collapse_warning": 1.0}

        Z_std = (Z_raw[finite_mask] - self._z_mean[None, :]) / self._z_std[None, :]
        obj_arr = obj_arr[finite_mask]

        shifted = obj_arr - np.min(obj_arr)
        scale = max(float(np.std(obj_arr)), 1e-6) * max(self.temperature, 1e-6)
        log_w = -shifted / scale
        log_w -= np.max(log_w)
        w = np.exp(log_w)
        w /= np.sum(w)

        effective_n = float(1.0 / max(np.sum(w ** 2), 1e-12))
        elite_mean = np.sum(w[:, None] * Z_std, axis=0)
        diff = Z_std - elite_mean[None, :]
        emp_cov = (diff * w[:, None]).T @ diff
        elite_spd, elite_chol, _ = _regularize_spd(
            emp_cov, max(self.cov_reg, 0.02), max(self.eig_floor, 0.01)
        )

        lam = float(self.online_shrinkage * (effective_n / (effective_n + 4.0)))
        elite_trace = float(np.mean(np.diag(elite_spd)))
        variance_ratio = float(
            ((1.0 - lam) * self._prior_trace_var + lam * elite_trace)
            / max(self._prior_trace_var, 1e-12)
        )
        collapse_flag = (
            1.0
            if (len(obj_arr) >= 2 and effective_n < 1.5) or variance_ratio < 0.08
            else 0.0
        )

        self._online_states[context.instance_id] = _OnlineGMMTargetState(
            elite_mean_z=elite_mean,
            elite_chol_z=elite_chol,
            blend_weight=lam,
            effective_n=effective_n,
            variance_ratio=variance_ratio,
            collapse_warning=collapse_flag,
        )
        return {
            "effective_n": effective_n,
            "variance_ratio": variance_ratio,
            "collapse_warning": collapse_flag,
        }

    def reset_online(self, instance_id: Optional[str] = None) -> None:
        if instance_id is None:
            self._online_states.clear()
        else:
            self._online_states.pop(instance_id, None)
