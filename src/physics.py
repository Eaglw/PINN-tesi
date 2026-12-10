from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from src.config import Config
from src.data import weighted_mse


def inverse_softplus(y, min_val: float = 1e-8, device: Optional[torch.device] = None) -> torch.Tensor:
    """Numerically stable inverse of Softplus."""
    if isinstance(y, (float, int)):
        y = torch.tensor([float(y)], device=device)
    y_clamped = torch.clamp(y, min=min_val)
    return torch.where(y_clamped > 20.0, y_clamped, torch.log(torch.expm1(y_clamped)))


def inverse_sigmoid(y, eps: float = 1e-7, device: Optional[torch.device] = None) -> torch.Tensor:
    """Numerically stable logit (inverse Sigmoid)."""
    if isinstance(y, (float, int)):
        y = torch.tensor([float(y)], device=device)
    y_clamped = torch.clamp(y, min=eps, max=1.0 - eps)
    return torch.log(y_clamped / (1.0 - y_clamped))


class Physics(nn.Module):
    """Nondimensional viscoelastic PDEs and boundary conditions (direct & inverse)."""

    def __init__(
        self,
        U_ref: float,
        H_ref: float,
        H_coord: float = 0.05,
        var_weights: Optional[dict] = None,
        inverse_mode: bool = True,
        tau_scale=1.0,
        p_scale: float = 50.0,
        use_roll_stress_bc: Optional[bool] = None,
        w_roll_stress: Optional[float] = None,
        eta_0: Optional[float] = None,
        ptt_form: Optional[str] = None,
        cfg: Optional[Config] = None,
    ):
        super().__init__()
        cfg = cfg or Config.from_builtins()
        device = cfg.device

        self.U_ref = U_ref
        self.H_ref = H_ref
        self.H_coord = H_coord
        self.var_weights = var_weights
        self.inverse_mode = inverse_mode
        self.p_scale = p_scale
        self.use_roll_stress_bc = cfg.use_roll_stress_bc if use_roll_stress_bc is None else use_roll_stress_bc
        self.w_roll_stress = cfg.w_roll_stress if w_roll_stress is None else w_roll_stress
        self.ptt_form = str(ptt_form if ptt_form is not None else cfg.ptt_form).lower()

        self.rho = float(cfg.rho)
        self.alpha_true = float(cfg.alpha_true)
        self.eps_true = float(cfg.eps_true)
        self.w_momentum_default = float(cfg.w_momentum)
        self.w_constitutive_default = float(cfg.w_constitutive)

        if not isinstance(tau_scale, torch.Tensor):
            vals = list(tau_scale) if isinstance(tau_scale, (list, tuple)) else [float(tau_scale)] * 3
            t_scale = torch.tensor(vals, dtype=torch.float32)
        else:
            t_scale = tau_scale.clone().detach().float()
        if t_scale.numel() == 1:
            t_scale = t_scale.repeat(3)
        self.register_buffer("tau_scale", t_scale.view(1, 3))

        eta_0_val = float(eta_0 if eta_0 is not None else cfg.eta_0)
        self.register_buffer("eta_0", torch.tensor(eta_0_val, device=device, dtype=torch.float32))
        self.register_buffer("guess_lam", torch.tensor(float(cfg.guess_lam), device=device, dtype=torch.float32))
        self.register_buffer("guess_mu_p", torch.tensor(float(cfg.guess_mu_p), device=device, dtype=torch.float32))
        self.register_buffer("guess_mu_s", torch.tensor(float(cfg.guess_mu_s), device=device, dtype=torch.float32))

        self.use_mu_tot_param = False
        self.register_buffer("guess_mu_tot", torch.tensor(float(cfg.guess_mu_tot), device=device, dtype=torch.float32))
        self.register_parameter("_raw_mu_tot", nn.Parameter(torch.zeros(1, device=device, dtype=torch.float32), requires_grad=False))

        self.register_parameter("_raw_lam", nn.Parameter(torch.zeros(1, device=device, dtype=torch.float32)))
        self.register_parameter("_raw_mu_p", nn.Parameter(torch.zeros(1, device=device, dtype=torch.float32)))
        self.register_parameter("_raw_mu_s", nn.Parameter(torch.zeros(1, device=device, dtype=torch.float32), requires_grad=False))
        self.register_parameter("_raw_mu_s_phase2", nn.Parameter(torch.zeros(1, device=device, dtype=torch.float32), requires_grad=False))

        guess_alpha = cfg.guess_alpha if cfg.guess_alpha > 0.0 else 0.25
        guess_eps = cfg.guess_eps if cfg.guess_eps > 0.0 else 0.25

        val_alpha = float(np.clip(guess_alpha if inverse_mode else self.alpha_true, 1e-6, 0.499))
        raw_alpha = float(inverse_sigmoid(val_alpha / 0.5, device=device).item())

        val_eps = float(max(guess_eps if inverse_mode else self.eps_true, 1e-6))
        raw_eps = float(inverse_softplus(val_eps, device=device).item())

        self.register_parameter("_raw_alpha", nn.Parameter(torch.tensor([raw_alpha], device=device, dtype=torch.float32)))
        self.register_parameter("_raw_eps", nn.Parameter(torch.tensor([raw_eps], device=device, dtype=torch.float32)))

        if not inverse_mode:
            for p in (self._raw_lam, self._raw_mu_p, self._raw_mu_s, self._raw_alpha, self._raw_eps):
                p.requires_grad_(False)

    @property
    def scale_mom(self) -> torch.Tensor:
        return torch.tensor(1.0, device=self.eta_0.device, dtype=self.eta_0.dtype)

    @property
    def lam(self) -> torch.Tensor:
        return self.guess_lam * torch.exp(self._raw_lam).squeeze()

    @property
    def mu_p(self) -> torch.Tensor:
        return self.guess_mu_p * torch.exp(self._raw_mu_p).squeeze()

    @property
    def mu_p_nd(self) -> torch.Tensor:
        return self.mu_p / self.eta_0

    @property
    def mu_s(self) -> torch.Tensor:
        if self.use_mu_tot_param:
            return self.guess_mu_s * torch.exp(self._raw_mu_s_phase2).squeeze()
        return self.guess_mu_s * torch.exp(self._raw_mu_s).squeeze()

    @property
    def mu_s_nd(self) -> torch.Tensor:
        return self.mu_s / self.eta_0

    @property
    def mu_tot(self) -> torch.Tensor:
        if self.use_mu_tot_param:
            return self.mu_p.detach() + self.mu_s
        return self.mu_s + self.mu_p

    @property
    def beta(self) -> torch.Tensor:
        return self.mu_s / (self.mu_tot + 1e-12)

    @property
    def beta_poly(self) -> torch.Tensor:
        return self.mu_p / (self.mu_tot + 1e-12)

    @property
    def Re_scale(self) -> torch.Tensor:
        return self.rho * self.U_ref * self.H_ref / self.eta_0

    @property
    def Re_phys(self) -> torch.Tensor:
        return self.rho * self.U_ref * self.H_ref / (self.mu_tot + 1e-12)

    @property
    def eps(self) -> torch.Tensor:
        if not self.inverse_mode and self.eps_true == 0.0:
            return torch.tensor(0.0, device=self._raw_lam.device, dtype=self._raw_lam.dtype)
        return torch.nn.functional.softplus(self._raw_eps).squeeze()

    @property
    def alpha(self) -> torch.Tensor:
        if not self.inverse_mode and self.alpha_true == 0.0:
            return torch.tensor(0.0, device=self._raw_lam.device, dtype=self._raw_lam.dtype)
        return 0.5 * torch.sigmoid(self._raw_alpha).squeeze()

    def enable_phase2_mu_tot(self) -> None:
        """Freeze Phase-1 rheology and train mu_s in log-space so mu_tot = mu_p + mu_s >= mu_p."""
        self.use_mu_tot_param = True
        for name in ("_raw_mu_p", "_raw_lam", "_raw_mu_s", "_raw_alpha", "_raw_eps"):
            p = getattr(self, name, None)
            if isinstance(p, nn.Parameter):
                p.requires_grad_(False)
        self._raw_mu_s_phase2.data = self._raw_mu_s_phase2.data.to(
            device=self._raw_mu_p.device, dtype=self._raw_mu_p.dtype
        )
        self._raw_mu_s_phase2.requires_grad_(True)

    def set_trainable(self, name: str, trainable: bool = True) -> None:
        if self.use_mu_tot_param and name in ("mu_s", "mu_tot"):
            self._raw_mu_s_phase2.requires_grad_(trainable)
            return
        raw_param = getattr(self, f"_raw_{name}", None)
        if isinstance(raw_param, nn.Parameter):
            raw_param.requires_grad_(trainable)

    def get_phase2_params(self) -> list[nn.Parameter]:
        raw = self._raw_mu_s_phase2 if self.use_mu_tot_param else self._raw_mu_s
        return [raw] if isinstance(raw, nn.Parameter) else []

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        raw_beta_key = prefix + "_raw_beta"
        raw_mup_key = prefix + "_raw_mu_p"
        if raw_beta_key in state_dict and raw_mup_key not in state_dict:
            raw_beta = state_dict.pop(raw_beta_key)
            beta_val = 0.99 * torch.sigmoid(raw_beta)
            mu_s_val = self.guess_mu_s * torch.exp(state_dict.get(prefix + "_raw_mu_s", torch.zeros(1)))
            mu_p_val = mu_s_val * (1.0 - beta_val) / (beta_val + 1e-12)
            state_dict[raw_mup_key] = torch.log(mu_p_val / self.guess_mu_p)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)

    def _grad(self, y: torch.Tensor, x: torch.Tensor, create_graph: bool = True, retain_graph: bool = True) -> torch.Tensor:
        return (
            torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y), create_graph=create_graph, retain_graph=retain_graph)[0]
            * (self.H_ref / self.H_coord)
        )

    def get_velocity(self, model, x: torch.Tensor, create_graph: bool = True):
        if not x.requires_grad:
            x = x.clone().requires_grad_(True)
        psi = model.model_psi(x) * (self.H_coord / self.H_ref)
        p = model.pressure(x) if hasattr(model, "pressure") else (model.model_p(x) * model.p_scale)
        tau = model.tau(x) if hasattr(model, "tau") else (model.model_tau(x) * model.tau_scale)
        grad_psi = self._grad(psi, x, create_graph=create_graph)
        u, v = grad_psi[:, 1:2], -grad_psi[:, 0:1]
        return u, v, p, tau

    def _nondim(self):
        mu_p_nd = self.mu_p / self.eta_0
        mu_s_nd = self.mu_s / self.eta_0
        Re_scale = self.rho * self.U_ref * self.H_ref / self.eta_0
        Wi = self.lam * self.U_ref / self.H_ref
        return Re_scale, Wi, mu_s_nd, mu_p_nd, self.eps, self.alpha

    def compute_residuals(
        self,
        x: torch.Tensor,
        u: torch.Tensor,
        v: torch.Tensor,
        p: torch.Tensor,
        tau: torch.Tensor,
        w_momentum: float = 1.0,
        w_constitutive: float = 1.0,
        frozen_velocity: bool = False,
        precomputed_div_tau=None,
    ):
        Re_scale, Wi, mu_s_nd, mu_p_nd, eps, alpha = self._nondim()
        tau_xx, tau_xy, tau_yy = tau[:, 0:1], tau[:, 1:2], tau[:, 2:3]

        grad_u = self._grad(u, x)
        u_x, u_y = grad_u[:, 0:1], grad_u[:, 1:2]
        grad_v = self._grad(v, x)
        v_x, v_y = grad_v[:, 0:1], -u_x  # Incompressibility from stream function

        if (w_momentum > 0.0 or w_constitutive > 0.0) and precomputed_div_tau is None:
            cg = w_constitutive > 0.0
            g_txx = self._grad(tau_xx, x, create_graph=cg, retain_graph=True)
            g_txy = self._grad(tau_xy, x, create_graph=cg, retain_graph=True)
            g_tyy = self._grad(tau_yy, x, create_graph=cg)
            tau_xx_x, tau_xx_y = g_txx[:, 0:1], g_txx[:, 1:2]
            tau_xy_x, tau_xy_y = g_txy[:, 0:1], g_txy[:, 1:2]
            tau_yy_x, tau_yy_y = g_tyy[:, 0:1], g_tyy[:, 1:2]
            if not cg:
                tau_xx_x, tau_xx_y = tau_xx_x.detach(), tau_xx_y.detach()
                tau_xy_x, tau_xy_y = tau_xy_x.detach(), tau_xy_y.detach()
                tau_yy_x, tau_yy_y = tau_yy_x.detach(), tau_yy_y.detach()
        else:
            tau_xx_x = tau_xx_y = tau_xy_x = tau_xy_y = tau_yy_x = tau_yy_y = None

        if w_momentum > 0.0:
            cg_vel = not frozen_velocity
            grad_p = self._grad(p, x)
            p_x, p_y = grad_p[:, 0:1], grad_p[:, 1:2]
            u_xx = self._grad(u_x, x, create_graph=cg_vel)[:, 0:1]
            grad_u_y = self._grad(u_y, x, create_graph=cg_vel)
            u_yx, u_yy = grad_u_y[:, 0:1], grad_u_y[:, 1:2]
            v_xx = self._grad(v_x, x, create_graph=cg_vel)[:, 0:1]
            v_yy = -u_yx

            if precomputed_div_tau is not None:
                div_tau_x, div_tau_y = precomputed_div_tau
            else:
                div_tau_x, div_tau_y = tau_xx_x + tau_xy_y, tau_xy_x + tau_yy_y

            f_u = Re_scale * (u * u_x + v * u_y) + p_x - mu_s_nd * (u_xx + u_yy) - div_tau_x
            f_v = Re_scale * (u * v_x + v * v_y) + p_y - mu_s_nd * (v_xx + v_yy) - div_tau_y
        else:
            f_u = f_v = torch.zeros_like(u)

        if w_constitutive > 0.0:
            if self.ptt_form in ("exp", "exponential", "eptt"):
                f_PTT = torch.exp(torch.clamp((eps * Wi / mu_p_nd) * (tau_xx + tau_yy), max=50.0))
            else:
                f_PTT = 1.0 + (eps * Wi / mu_p_nd) * (tau_xx + tau_yy)

            upper_xx = u * tau_xx_x + v * tau_xx_y - 2 * u_x * tau_xx - 2 * u_y * tau_xy
            upper_yy = u * tau_yy_x + v * tau_yy_y - 2 * v_x * tau_xy - 2 * v_y * tau_yy
            upper_xy = u * tau_xy_x + v * tau_xy_y - u_x * tau_xy - u_y * tau_yy - tau_xx * v_x - tau_xy * v_y

            f_txx = f_PTT * tau_xx + Wi * upper_xx + (alpha * Wi / mu_p_nd) * (tau_xx**2 + tau_xy**2) - 2.0 * mu_p_nd * u_x
            f_tyy = f_PTT * tau_yy + Wi * upper_yy + (alpha * Wi / mu_p_nd) * (tau_xy**2 + tau_yy**2) - 2.0 * mu_p_nd * v_y
            f_txy = f_PTT * tau_xy + Wi * upper_xy + (alpha * Wi / mu_p_nd) * tau_xy * (tau_xx + tau_yy) - mu_p_nd * (u_y + v_x)

            s_xx, s_xy, s_yy = self.tau_scale.view(-1)
            f_txx, f_txy, f_tyy = f_txx / s_xx, f_txy / s_xy, f_tyy / s_yy
        else:
            f_txx = f_tyy = f_txy = torch.zeros_like(u)

        return f_u, f_v, f_txx, f_tyy, f_txy

    def compute_pde_losses(self, x, u, v, p, tau, w_momentum=1.0, w_constitutive=1.0, frozen_velocity=False, precomputed_div_tau=None):
        f_u, f_v, f_txx, f_tyy, f_txy = self.compute_residuals(
            x, u, v, p, tau, w_momentum, w_constitutive, frozen_velocity=frozen_velocity, precomputed_div_tau=precomputed_div_tau
        )
        loss_m = (f_u**2 + f_v**2).mean() / 2.0
        loss_c = (f_txx**2 + f_tyy**2 + f_txy**2).mean() / 3.0
        return loss_m, loss_c

    def pde_loss_weighted(self, x, u, v, p, tau, w_momentum, w_constitutive, frozen_velocity=False):
        loss_m, loss_c = self.compute_pde_losses(x, u, v, p, tau, w_momentum, w_constitutive, frozen_velocity=frozen_velocity)
        return w_momentum * loss_m + w_constitutive * loss_c

    def pde_loss(self, x, u, v, p, tau):
        return self.pde_loss_weighted(x, u, v, p, tau, self.w_momentum_default, self.w_constitutive_default)

    def data_loss(self, u, v, uv_target, var_w):
        return 0.5 * (weighted_mse(u, uv_target[:, 0:1], var_w["u"]) + weighted_mse(v, uv_target[:, 1:2], var_w["v"]))

    def drift_loss(self, u, v, u_ckpt, v_ckpt):
        delta_sq = (u - u_ckpt) ** 2 + (v - v_ckpt) ** 2
        norm_sq = (u_ckpt**2 + v_ckpt**2).mean() + 1e-6
        return delta_sq.mean() / norm_sq

    def boundary_loss(self, model, bc_data: dict, var_w: dict, active_bcs=None) -> torch.Tensor:
        first_param = next(model.parameters())
        total_loss = torch.tensor(0.0, device=first_param.device, dtype=first_param.dtype)

        for group_name, gd in bc_data.items():
            x_bc = gd["xy"].clone().requires_grad_(True)
            u, v, p, tau = self.get_velocity(model, x_bc)
            g_loss = 0.0

            if group_name == "Walls":
                if active_bcs is None or "u" in active_bcs:
                    g_loss += weighted_mse(u, torch.zeros_like(u), var_w["u"])
                if active_bcs is None or "v" in active_bcs:
                    g_loss += weighted_mse(v, torch.zeros_like(v), var_w["v"])

            elif group_name in ("Roll1", "Roll2", "Roll3", "Roll4"):
                if active_bcs is None or "u" in active_bcs:
                    g_loss += weighted_mse(u, gd["fields"]["u"], var_w["u"])
                if active_bcs is None or "v" in active_bcs:
                    g_loss += weighted_mse(v, gd["fields"]["v"], var_w["v"])

                if self.use_roll_stress_bc:
                    g_stress = 0.0
                    for idx, cname in enumerate(("tau_xx", "tau_xy", "tau_yy")):
                        if active_bcs is None or cname in active_bcs:
                            g_stress += weighted_mse(tau[:, idx : idx + 1], gd["fields"][cname], var_w[cname])
                    g_loss += self.w_roll_stress * (2.0 / 3.0) * g_stress

            elif group_name == "PressurePoint" and not getattr(model, "hard_anchor", False):
                if active_bcs is None or "p" in active_bcs:
                    g_loss += weighted_mse(p, gd["fields"]["p"], var_w["p"])

            total_loss = total_loss + g_loss

        return total_loss

    def clamp_params(self) -> None:
        pass

    def log_params(self) -> dict[str, float]:
        return {
            "beta": self.beta.item(),
            "mu_s": self.mu_s.item(),
            "mu_p": self.mu_p.item(),
            "mu_tot": self.mu_tot.item(),
            "mu_s_nd": self.mu_s_nd.item(),
            "mu_p_nd": self.mu_p_nd.item(),
            "lam": self.lam.item(),
            "eps": self.eps.item(),
            "alpha": self.alpha.item(),
            "eta_0": self.eta_0.item(),
            "Re_scale": self.Re_scale.item(),
            "Re_phys": self.Re_phys.item(),
        }

    def compute_identifiability_index(self, model, coords, lam_tik: float = 1e-8, return_dict: bool = False):
        """Compute Leray identifiability index rho_id = ||P_perp Delta u|| / ||Delta u||."""
        model.eval()
        _dtype = next(model.parameters()).dtype
        _device = next(model.parameters()).device

        with torch.enable_grad():
            x_req = coords.to(device=_device, dtype=_dtype).clone().detach().requires_grad_(True)
            u, v, _, _ = self.get_velocity(model, x_req)
            gu = self._grad(u, x_req, create_graph=True)
            gv = self._grad(v, x_req, create_graph=True)
            u_x, u_y = gu[:, 0:1], gu[:, 1:2]
            v_x = gv[:, 0:1]

            u_xx = self._grad(u_x, x_req, create_graph=False)[:, 0:1]
            u_yy = self._grad(u_y, x_req, create_graph=False)[:, 1:2]
            v_xx = self._grad(v_x, x_req, create_graph=False)[:, 0:1]
            v_yy = -self._grad(u_x, x_req, create_graph=False)[:, 0:1]

            a = torch.cat([u_xx + u_yy, v_xx + v_yy], dim=0).detach()

            F = model.model_p.network[:-1](x_req)
            M = F.shape[1]
            dF_x, dF_y = [], []
            for j in range(M):
                g_fj = self._grad(F[:, j : j + 1], x_req, create_graph=False)
                dF_x.append(g_fj[:, 0:1])
                dF_y.append(g_fj[:, 1:2])
            Phi = torch.cat([torch.cat(dF_x, dim=1), torch.cat(dF_y, dim=1)], dim=0).detach() * model.p_scale

            G = Phi.T @ Phi + lam_tik * torch.eye(M, device=Phi.device, dtype=Phi.dtype)
            Pa = Phi @ torch.linalg.solve(G, Phi.T @ a)
            schur = ((a - Pa) ** 2).sum()
            a_norm_sq = (a**2).sum()
            rho_id = torch.sqrt(schur / (a_norm_sq + 1e-30)).item()

        if return_dict:
            return {"rho_id": rho_id, "a_norm": torch.sqrt(a_norm_sq).item(), "a_perp_norm": torch.sqrt(schur).item()}
        return rho_id


def evaluate_final_losses(model, physics: Physics, data: dict, cfg: Optional[Config] = None, chunk_size: int = 2000) -> dict:
    """Evaluate chunked final losses across the full domain."""
    cfg = cfg or Config.from_builtins()
    model.eval()
    _dtype = next(model.parameters()).dtype
    _cast = lambda v: v.to(_dtype) if torch.is_tensor(v) else v

    xy_all = _cast(data["coords"])
    uv_all = _cast(data["uv_data"])
    var_w = data["var_weights"]
    bc_data_typed = {
        gname: {
            "xy": _cast(gd["xy"]),
            "norm": _cast(gd["norm"]),
            "fields": {k: _cast(v) for k, v in gd["fields"].items()},
        }
        for gname, gd in data["boundary_groups"].items()
    }

    metrics = {k: 0.0 for k in ("d_loss", "loss_m", "loss_c", "abs_fu", "abs_fv", "abs_ftxx", "abs_ftxy", "abs_ftyy")}
    bc_vals = {"u": 0.0, "v": 0.0, "p": 0.0, "tau": 0.0}

    with torch.set_grad_enabled(True):
        total_points = xy_all.shape[0]
        for i in range(0, total_points, chunk_size):
            xc = xy_all[i : i + chunk_size]
            yc = uv_all[i : i + chunk_size]
            w = xc.shape[0] / total_points

            xph = xc.clone().requires_grad_(True)
            u, v, p, tau = physics.get_velocity(model, xph)
            metrics["d_loss"] += physics.data_loss(u, v, yc, var_w).item() * w

            f_u, f_v, f_txx, f_tyy, f_txy = physics.compute_residuals(xph, u, v, p, tau)
            metrics["loss_m"] += (0.5 * (f_u**2 + f_v**2).mean()).item() * w
            metrics["loss_c"] += ((f_txx**2 + f_tyy**2 + f_txy**2).mean() / 3.0).item() * w
            metrics["abs_fu"] += f_u.abs().mean().item() * w
            metrics["abs_fv"] += f_v.abs().mean().item() * w
            metrics["abs_ftxx"] += f_txx.abs().mean().item() * w
            metrics["abs_ftxy"] += f_txy.abs().mean().item() * w
            metrics["abs_ftyy"] += f_tyy.abs().mean().item() * w

        for group_name, gd in bc_data_typed.items():
            x_bc = gd["xy"].clone().requires_grad_(True)
            u, v, p, tau = physics.get_velocity(model, x_bc)
            if group_name == "Walls":
                bc_vals["u"] += weighted_mse(u, torch.zeros_like(u), var_w["u"]).item()
                bc_vals["v"] += weighted_mse(v, torch.zeros_like(v), var_w["v"]).item()
            elif group_name in ("Roll1", "Roll2", "Roll3", "Roll4"):
                bc_vals["u"] += weighted_mse(u, gd["fields"]["u"], var_w["u"]).item()
                bc_vals["v"] += weighted_mse(v, gd["fields"]["v"], var_w["v"]).item()
                if physics.use_roll_stress_bc:
                    g_stress = sum(
                        weighted_mse(tau[:, idx : idx + 1], gd["fields"][cname], var_w[cname])
                        for idx, cname in enumerate(("tau_xx", "tau_xy", "tau_yy"))
                    )
                    bc_vals["tau"] += (physics.w_roll_stress * (2.0 / 3.0) * g_stress).item()
            elif group_name == "PressurePoint":
                bc_vals["p"] += weighted_mse(p, gd["fields"]["p"], var_w["p"]).item()

    b_loss_val = sum(bc_vals.values())
    pde_loss_val = cfg.w_momentum * metrics["loss_m"] + cfg.w_constitutive * metrics["loss_c"]
    total_loss_val = cfg.w_data_2 * metrics["d_loss"] + cfg.w_bc_2 * b_loss_val + pde_loss_val

    return {
        "Data Loss": metrics["d_loss"],
        "Boundary Loss": b_loss_val,
        "BC_u": bc_vals["u"],
        "BC_v": bc_vals["v"],
        "BC_p": bc_vals["p"],
        "BC_tau": bc_vals["tau"],
        "Momentum Loss": metrics["loss_m"],
        "Constitutive Loss": metrics["loss_c"],
        "Total PDE Loss": pde_loss_val,
        "Total Loss": total_loss_val,
        "data_loss": metrics["d_loss"],
        "bc_loss": b_loss_val,
        "pde_loss": pde_loss_val,
        "total_loss": total_loss_val,
        "momentum_loss": metrics["loss_m"],
        "constitutive_loss": metrics["loss_c"],
        "Mean Abs f_u": metrics["abs_fu"],
        "Mean Abs f_v": metrics["abs_fv"],
        "Mean Abs f_txx": metrics["abs_ftxx"],
        "Mean Abs f_txy": metrics["abs_ftxy"],
        "Mean Abs f_tyy": metrics["abs_ftyy"],
    }


def compute_l2_errors(model, physics: Physics, data: dict, chunk_size: int = 7000) -> dict[str, float]:
    """Compute vectorized relative L2 errors across all fields using chunked inference."""
    model.eval()
    _dtype = next(model.parameters()).dtype
    errors: dict[str, float] = {}

    xi_all = data["coords"].to(_dtype)
    total_points = xi_all.shape[0]
    u_list, v_list, p_list, tau_list = [], [], [], []
    compute_stretch = data.get("true_stretch") is not None
    pred_stretch_list = [] if compute_stretch else None

    with torch.set_grad_enabled(True):
        for i in range(0, total_points, chunk_size):
            xi = xi_all[i : i + chunk_size].clone().requires_grad_(True)
            u_p, v_p, p_p, tau_p = physics.get_velocity(model, xi, create_graph=compute_stretch)
            u_list.append(u_p.detach())
            v_list.append(v_p.detach())
            p_list.append(p_p.detach())
            tau_list.append(tau_p.detach())

            if compute_stretch:
                gu = torch.autograd.grad(u_p.sum(), xi, create_graph=False, retain_graph=True)[0]
                gv = torch.autograd.grad(v_p.sum(), xi, create_graph=False)[0]
                d_xx, d_xy, d_yy = gu[:, 0], 0.5 * (gu[:, 1] + gv[:, 0]), gv[:, 1]
                pred_stretch_list.append(torch.sqrt(d_xx**2 + 2 * d_xy**2 + d_yy**2).detach())

    tau_full = torch.cat(tau_list, dim=0)
    preds = {
        "u": torch.cat(u_list, dim=0),
        "v": torch.cat(v_list, dim=0),
        "p": torch.cat(p_list, dim=0),
        "tau_xx": tau_full[:, 0:1],
        "tau_xy": tau_full[:, 1:2],
        "tau_yy": tau_full[:, 2:3],
    }
    exacts = {k: data[k].to(_dtype) for k in preds}

    def _rel_l2(pred: torch.Tensor, exact: torch.Tensor, mask=None) -> float:
        pf, ef = pred.detach().view(-1), exact.view(-1)
        if mask is not None:
            pf, ef = pf[mask], ef[mask]
        norm_e = torch.norm(ef, 2)
        return (torch.norm(pf - ef, 2) / norm_e).item() if norm_e > 1e-10 else 0.0

    for key in preds:
        errors[key] = _rel_l2(preds[key], exacts[key])

    tau_mag = torch.sqrt(exacts["tau_xx"] ** 2 + exacts["tau_xy"] ** 2 + exacts["tau_yy"] ** 2)
    mask = (tau_mag >= 0.05 * torch.max(tau_mag).item()).view(-1)
    if not mask.any():
        mask = torch.ones_like(mask, dtype=torch.bool)
    for key in ("tau_xx", "tau_xy", "tau_yy"):
        errors[f"{key}_masked"] = _rel_l2(preds[key], exacts[key], mask=mask)

    if compute_stretch:
        pred_stretch = torch.cat(pred_stretch_list, dim=0).view(-1)
        true_stretch = data["true_stretch"].to(_dtype).view(-1)
        norm_str = torch.norm(true_stretch, 2)
        errors["stretch"] = (torch.norm(pred_stretch - true_stretch, 2) / norm_str).item() if norm_str > 1e-10 else 0.0

    return errors
