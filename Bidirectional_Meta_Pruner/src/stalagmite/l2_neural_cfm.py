"""L2-Neural Stalagmite: Single-threaded CPU PyTorch Conditional Flow Matching (CFM).

Implements v1.2.1 contracts (P0-4, P0-7):
- Strictly single-threaded CPU execution (`torch.set_num_threads(1)`, `device="cpu"`, `vram=0`).
- Explicit `space_mode: Literal["latent_r", "full_d"]` attribute so full-d flow matching is
  NEVER conflated with low-rank r-dimensional manifold covering theorems (Theorem 2'.1).
- Euler or Heun ODE integration from t=0 to t=1 with exact `SamplingSemantics` and
  `CostBreakdown` timing.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace
from typing import Callable, Dict, List, Literal, Optional

import numpy as np
import torch
import torch.nn as nn

from src.core.interfaces import (
    CostBreakdown,
    CutDomain,
    RepairResult,
    SampleResult,
    StalagmiteModel,
    StructuredContext,
)
from src.stalagmite.l1_parametric_law import (
    L1ParametricLaw,
    apply_sampling_mode,
    extract_invariant_context_features,
)


def _enforce_cpu_single_thread() -> torch.device:
    torch.set_num_threads(1)
    return torch.device("cpu")


class _SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.dim = int(dim)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(1000.0) * torch.arange(half, dtype=torch.float32, device=t.device) / max(half - 1, 1)
        )
        args = t * freqs[None, :]
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class _ConditionalVelocityMLP(nn.Module):
    def __init__(self, flow_dim: int, cond_dim: int, hidden_dim: int = 64, time_dim: int = 16) -> None:
        super().__init__()
        self.time_embed = _SinusoidalTimeEmbedding(time_dim)
        in_dim = flow_dim + cond_dim + time_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, flow_dim),
        )

    def forward(self, z_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_embed(t)
        inp = torch.cat([z_t, cond, t_emb], dim=-1)
        return self.net(inp)


@dataclass
class _OnlineCFMAdapter:
    prior_center_flow: np.ndarray
    target_mean_flow: np.ndarray
    scale_multiplier: float
    blend_weight: float
    effective_n: float
    variance_ratio: float
    collapse_warning: float


class L2NeuralCFM(StalagmiteModel):
    """Single-threaded CPU Conditional Flow Matching with explicit space_mode."""

    name: str = "L2_NeuralCFM"

    def __init__(
        self,
        space_mode: Literal["latent_r", "full_d"] = "latent_r",
        latent_r: int = 6,
        hidden_dim: int = 64,
        n_epochs: int = 120,
        lr: float = 3e-3,
        weight_decay: float = 1e-4,
        ode_solver: Literal["euler", "heun"] = "heun",
        ode_steps: int = 16,
        sigma_min: float = 0.02,
        online_shrinkage: float = 0.45,
        temperature: float = 1.0,
        max_rejection_factor: int = 64,
    ) -> None:
        if space_mode not in ("latent_r", "full_d"):
            raise ValueError(f"space_mode must be 'latent_r' or 'full_d', got {space_mode!r}")
        if ode_solver not in ("euler", "heun"):
            raise ValueError(f"ode_solver must be 'euler' or 'heun', got {ode_solver!r}")
        if ode_steps < 1:
            raise ValueError(f"ode_steps must be >= 1, got {ode_steps}")

        _enforce_cpu_single_thread()
        self.space_mode: Literal["latent_r", "full_d"] = space_mode
        self.latent_r = int(latent_r)
        self.hidden_dim = int(hidden_dim)
        self.n_epochs = int(n_epochs)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.ode_solver: Literal["euler", "heun"] = ode_solver
        self.ode_steps = int(ode_steps)
        self.sigma_min = float(sigma_min)
        self.online_shrinkage = float(online_shrinkage)
        self.temperature = float(temperature)
        self.max_rejection_factor = int(max_rejection_factor)
        self.device = torch.device("cpu")
        self.vram_bytes: int = 0

        self._fitted: bool = False
        self._use_custom_codec: bool = False
        self._encode_fn: Optional[Callable[[StructuredContext, np.ndarray], np.ndarray]] = None
        self._decode_fn: Optional[
            Callable[[StructuredContext, np.ndarray, np.random.Generator], np.ndarray]
        ] = None
        self._canonicalize_items: bool = False
        self.flow_dim: int = 0
        self.raw_dim: int = 0

        self._phi_mean: Optional[np.ndarray] = None
        self._phi_std: Optional[np.ndarray] = None
        self._z_mean: Optional[np.ndarray] = None
        self._z_std: Optional[np.ndarray] = None
        self._basis_r: Optional[np.ndarray] = None  # (raw_dim, flow_dim) when space_mode == 'latent_r'

        self._velocity_net: Optional[_ConditionalVelocityMLP] = None
        self._online_adapters: Dict[str, _OnlineCFMAdapter] = {}

    @property
    def uses_latent_flow(self) -> bool:
        return self.space_mode == "latent_r"

    @property
    def low_rank_manifold_theorem_applicable(self) -> bool:
        return False  # assumptions require an explicit check

    def check_covering_assumptions(self, *, fixed_discrete_mode: bool, uses_discontinuous_rounding: bool, compact_latent: bool, lipschitz_decoder: bool) -> bool:
        return bool(self._fitted and self.uses_latent_flow and fixed_discrete_mode and not uses_discontinuous_rounding and compact_latent and lipschitz_decoder)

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
        device = _enforce_cpu_single_thread()
        if len(contexts) != len(solutions) or len(contexts) == 0:
            raise ValueError("contexts and solutions must be non-empty and equal length")

        local_rng = rng if rng is not None else np.random.default_rng(0)
        torch_seed = int(local_rng.integers(0, 2**31 - 1))
        torch_gen = torch.Generator(device="cpu")
        torch_gen.manual_seed(torch_seed)
        torch.manual_seed(torch_seed)

        n_train = len(contexts)
        self._online_adapters.clear()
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

        self.raw_dim = int(Z_raw.shape[1])
        self._z_mean = np.mean(Z_raw, axis=0)
        self._z_std = np.maximum(np.std(Z_raw, axis=0), 0.05)
        Z_std = (Z_raw - self._z_mean) / self._z_std

        if self.space_mode == "latent_r":
            r_eff = min(self.latent_r, self.raw_dim, max(1, n_train))
            if n_train > 1 and r_eff < self.raw_dim:
                _, _, vt = np.linalg.svd(Z_std, full_matrices=False)
                self._basis_r = vt[:r_eff, :].T  # (raw_dim, r_eff)
            else:
                self._basis_r = np.eye(self.raw_dim, r_eff, dtype=np.float64)
            Z_flow = Z_std @ self._basis_r
            self.flow_dim = int(r_eff)
        else:
            self._basis_r = None
            Z_flow = Z_std
            self.flow_dim = int(self.raw_dim)

        Phi_raw = np.stack([extract_invariant_context_features(c) for c in contexts], axis=0)
        self._phi_mean = np.mean(Phi_raw, axis=0)
        self._phi_std = np.maximum(np.std(Phi_raw, axis=0), 1e-6)
        Phi_norm = (Phi_raw - self._phi_mean) / self._phi_std

        cond_t = torch.tensor(Phi_norm, dtype=torch.float32, device=device)
        z1_t = torch.tensor(Z_flow, dtype=torch.float32, device=device)

        net = _ConditionalVelocityMLP(
            flow_dim=self.flow_dim,
            cond_dim=Phi_norm.shape[1],
            hidden_dim=self.hidden_dim,
        ).to(device)
        optimizer = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        net.train()
        # Replicate small training sets in mini-batches for variance-reduced OT-CFM matching
        rep = max(1, min(16, 64 // max(n_train, 1)))
        cond_rep = cond_t.repeat((rep, 1))
        z1_rep = z1_t.repeat((rep, 1))
        batch_n = cond_rep.shape[0]

        for _ in range(self.n_epochs):
            z0 = torch.randn((batch_n, self.flow_dim), generator=torch_gen, dtype=torch.float32, device=device)
            t_sample = torch.rand((batch_n, 1), generator=torch_gen, dtype=torch.float32, device=device)
            # OT-CFM path: z_t = (1 - (1 - sigma_min) t) z_0 + t z_1
            coeff0 = 1.0 - (1.0 - self.sigma_min) * t_sample
            z_t = coeff0 * z0 + t_sample * z1_rep
            target_v = z1_rep - (1.0 - self.sigma_min) * z0

            pred_v = net(z_t, t_sample, cond_rep)
            loss = torch.mean((pred_v - target_v) ** 2)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            optimizer.step()

        net.eval()
        self._velocity_net = net
        self._fitted = True
        fit_sec = time.perf_counter() - t0
        return CostBreakdown(wall_sec=fit_sec, offline_fit_sec=fit_sec)

    def _integrate_flow_from_z0(
        self, context: StructuredContext, z0_np: np.ndarray
    ) -> np.ndarray:
        """Integrate learned velocity field on 1 CPU thread from t=0 to t=1 given initial z0."""
        assert (
            self._velocity_net is not None
            and self._phi_mean is not None
            and self._phi_std is not None
        )
        _enforce_cpu_single_thread()
        k = int(z0_np.shape[0])
        phi = (extract_invariant_context_features(context) - self._phi_mean) / self._phi_std
        cond = torch.tensor(np.broadcast_to(phi[None, :], (k, phi.size)).copy(), dtype=torch.float32)

        z = torch.tensor(np.asarray(z0_np, dtype=np.float32), dtype=torch.float32)
        dt = 1.0 / float(self.ode_steps)

        with torch.no_grad():
            for step in range(self.ode_steps):
                t_val = float(step) * dt
                t_cur = torch.full((k, 1), t_val, dtype=torch.float32)
                v1 = self._velocity_net(z, t_cur, cond)
                if self.ode_solver == "euler":
                    z = z + dt * v1
                else:
                    z_euler = z + dt * v1
                    t_next = torch.full((k, 1), min(1.0, t_val + dt), dtype=torch.float32)
                    v2 = self._velocity_net(z_euler, t_next, cond)
                    z = z + 0.5 * dt * (v1 + v2)

        return z.numpy().astype(np.float64)

    def _integrate_ode(
        self, context: StructuredContext, k: int, local_rng: np.random.Generator
    ) -> np.ndarray:
        """Integrate learned velocity field on 1 CPU thread from t=0 to t=1."""
        assert self._z_mean is not None and self._z_std is not None
        z0_np = local_rng.standard_normal((k, self.flow_dim)).astype(np.float32)
        z_flow_np = self._integrate_flow_from_z0(context, z0_np)

        adapter = self._online_adapters.get(context.instance_id)
        if adapter is not None:
            lam = adapter.blend_weight
            # Deterministic context-conditioned prior center (independent of sampling batch size k).
            ref_mean = adapter.prior_center_flow[None, :]
            centered = (z_flow_np - ref_mean) * adapter.scale_multiplier
            blended_center = (1.0 - lam) * ref_mean + lam * adapter.target_mean_flow[None, :]
            z_flow_np = blended_center + centered

        if self.space_mode == "latent_r":
            assert self._basis_r is not None
            z_std = z_flow_np @ self._basis_r.T
        else:
            z_std = z_flow_np

        return z_std * self._z_std[None, :] + self._z_mean[None, :]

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
            raise RuntimeError("L2NeuralCFM must be fitted before sample()")
        eff_decode_fn = decode_fn if decode_fn is not None else self._decode_fn
        if self._use_custom_codec and eff_decode_fn is None:
            raise ValueError("decode_fn must be provided when L2NeuralCFM was fitted with encode_fn")

        def _raw_draw(k: int, local_rng: np.random.Generator) -> np.ndarray:
            z_unnorm = self._integrate_ode(context, k, local_rng)
            if eff_decode_fn is not None:
                return np.stack([eff_decode_fn(context, row, local_rng) for row in z_unnorm], axis=0)
            return np.stack(
                [
                    L1ParametricLaw._latent_to_native(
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

        res = apply_sampling_mode(
            raw_draw_fn=_raw_draw,
            context=context,
            n=n,
            rng=rng,
            cut_domain=cut_domain,
            mode=mode,
            repair_fn=repair_fn,
            max_rejection_factor=self.max_rejection_factor,
            extra_metadata={
                "model": self.name,
                "space_mode": self.space_mode,
                "flow_dim": self.flow_dim,
                "raw_dim": self.raw_dim,
                "uses_latent_flow": self.uses_latent_flow,
                "low_rank_manifold_theorem_applicable": self.low_rank_manifold_theorem_applicable,
                "ode_solver": self.ode_solver,
                "ode_steps": self.ode_steps,
                "torch_num_threads": int(torch.get_num_threads()),
                "device": "cpu",
                "vram": 0,
            },
        )
        total_wall = time.perf_counter() - sample_start
        synced_meta = dict(res.metadata)
        n_ret = int(res.samples.shape[0])
        synced_meta["effective_cost_per_returned_sample"] = (
            total_wall / float(n_ret) if n_ret > 0 else float(np.inf)
        )
        return replace(res, wall_sec=total_wall, metadata=synced_meta)

    def update_online(
        self,
        context: StructuredContext,
        verified_solutions: List[np.ndarray],
        objectives: List[float],
        encode_fn: Optional[Callable[[StructuredContext, np.ndarray], np.ndarray]] = None,
    ) -> Dict[str, float]:
        if not self._fitted:
            raise RuntimeError("L2NeuralCFM must be fitted before update_online()")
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
        Z_flow = Z_std @ self._basis_r if self.space_mode == "latent_r" and self._basis_r is not None else Z_std
        obj_arr = obj_arr[finite_mask]

        shifted = obj_arr - np.min(obj_arr)
        scale = max(float(np.std(obj_arr)), 1e-6) * max(self.temperature, 1e-6)
        log_w = -shifted / scale
        log_w -= np.max(log_w)
        w = np.exp(log_w)
        w /= np.sum(w)

        effective_n = float(1.0 / max(np.sum(w ** 2), 1e-12))
        target_mean = np.sum(w[:, None] * Z_flow, axis=0)
        target_var = float(np.mean(np.sum(w[:, None] * ((Z_flow - target_mean[None, :]) ** 2), axis=0)))

        lam = float(self.online_shrinkage * (effective_n / (effective_n + 4.0)))
        blended_var = (1.0 - lam) * 1.0 + lam * max(target_var, 0.0)
        collapse_flag = (
            1.0
            if (len(obj_arr) >= 2 and effective_n < 1.5) or blended_var < 0.08
            else 0.0
        )
        clamped_var = max(blended_var, 0.12 if collapse_flag > 0.5 else 0.05)

        prior_center = self._integrate_flow_from_z0(
            context, np.zeros((1, self.flow_dim), dtype=np.float32)
        )[0]
        self._online_adapters[context.instance_id] = _OnlineCFMAdapter(
            prior_center_flow=prior_center,
            target_mean_flow=target_mean,
            scale_multiplier=float(np.sqrt(clamped_var)),
            blend_weight=lam,
            effective_n=effective_n,
            variance_ratio=clamped_var,
            collapse_warning=collapse_flag,
        )
        return {
            "effective_n": effective_n,
            "variance_ratio": float(clamped_var),
            "collapse_warning": collapse_flag,
        }

    def reset_online(self, instance_id: Optional[str] = None) -> None:
        if instance_id is None:
            self._online_adapters.clear()
        else:
            self._online_adapters.pop(instance_id, None)
