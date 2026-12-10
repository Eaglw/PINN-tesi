from __future__ import annotations

import os
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from src.config import Config
from src.data import convert_to_fp32, convert_to_fp64
from src.io_utils import get_optimal_chunk_size
from src.physics import compute_l2_errors
from src.plotting import SimpleHistory


class FCN(nn.Module):
    """Fully Connected Network."""

    def __init__(self, n_input: int, n_output: int, hidden_layers: list[int], activation=nn.Tanh):
        super().__init__()
        sizes = [n_input] + list(hidden_layers) + [n_output]
        layers = []
        for i in range(len(sizes) - 1):
            layers.append(nn.Linear(sizes[i], sizes[i + 1]))
            if i < len(sizes) - 2:
                layers.append(activation())
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class CombinedModel(nn.Module):
    """Stream function psi (1), pressure p (1) with optional hard anchor, and stress tau (3)."""

    def __init__(
        self,
        p_scale: float = 1.0,
        tau_scale=1.0,
        x_anchor=None,
        p_ref=0.0,
        hidden_layers: Optional[list[int]] = None,
        activation=None,
        cfg: Optional[Config] = None,
    ):
        super().__init__()
        cfg = cfg or Config()
        hl = list(hidden_layers if hidden_layers is not None else cfg.hidden_layers)
        act = activation if activation is not None else cfg.activation

        self.model_psi = FCN(2, 1, hl, activation=act)
        self.model_p = FCN(2, 1, hl, activation=act)
        self.model_tau = FCN(2, 3, hl, activation=act)
        self.p_scale = p_scale

        if not isinstance(tau_scale, torch.Tensor):
            vals = list(tau_scale) if isinstance(tau_scale, (list, tuple)) else [float(tau_scale)] * 3
            t_scale = torch.tensor(vals, dtype=torch.get_default_dtype())
        else:
            t_scale = tau_scale.clone().detach()
        if t_scale.numel() == 1:
            t_scale = t_scale.repeat(3)
        self.register_buffer("tau_scale", t_scale.view(1, 3))

        if x_anchor is not None:
            x_anc = (
                x_anchor.clone().detach()
                if isinstance(x_anchor, torch.Tensor)
                else torch.tensor(x_anchor, dtype=torch.get_default_dtype())
            )
            p_r = (
                p_ref.clone().detach().view(1, 1)
                if isinstance(p_ref, torch.Tensor)
                else torch.tensor([[float(p_ref)]], dtype=torch.get_default_dtype())
            )
            self.register_buffer("x_anchor", x_anc.view(1, 2))
            self.register_buffer("p_ref", p_r)
            self.hard_anchor = True
        else:
            self.register_buffer("x_anchor", None)
            self.register_buffer("p_ref", None)
            self.hard_anchor = False

    def pressure(self, x: torch.Tensor) -> torch.Tensor:
        p_raw = self.model_p(x)
        if self.hard_anchor and self.x_anchor is not None:
            return self.p_scale * (p_raw - self.model_p(self.x_anchor)) + self.p_ref
        return self.p_scale * p_raw

    def tau(self, x: torch.Tensor) -> torch.Tensor:
        return self.model_tau(x) * self.tau_scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.model_psi(x), self.pressure(x), self.tau(x)], dim=1)


def initialize_last_layer_zero(model: nn.Module) -> None:
    """Zero-initialize the final linear layer of a network."""
    last_linear = None
    for module in model.modules():
        if isinstance(module, nn.Linear):
            last_linear = module
    if last_linear is not None:
        nn.init.zeros_(last_linear.weight)
        if last_linear.bias is not None:
            nn.init.zeros_(last_linear.bias)


def init_weights_xavier(m: nn.Module, activation_name="tanh") -> None:
    """Xavier Normal initialization adapted to the activation function."""
    if isinstance(m, nn.Linear):
        name = activation_name if isinstance(activation_name, str) else activation_name.__name__
        name = "relu" if name.lower() == "silu" else name.lower()
        nn.init.xavier_normal_(m.weight, gain=nn.init.calculate_gain(name))
        if m.bias is not None:
            nn.init.zeros_(m.bias)


def precompute_stress_divergence(model, physics, points: torch.Tensor, chunk_size: int = 8192):
    """Precompute stress divergence (div tau) for frozen model_tau in Phase 2."""
    model.eval()
    dx_list, dy_list = [], []
    for i in range(0, points.shape[0], chunk_size):
        xph = points[i : i + chunk_size].clone().requires_grad_(True)
        tau = model(xph)[:, 2:5]
        g_xx = physics._grad(tau[:, 0:1], xph, create_graph=False)
        g_xy = physics._grad(tau[:, 1:2], xph, create_graph=False)
        g_yy = physics._grad(tau[:, 2:3], xph, create_graph=False)
        dx_list.append((g_xx[:, 0:1] + g_xy[:, 1:2]).detach())
        dy_list.append((g_xy[:, 0:1] + g_yy[:, 1:2]).detach())
    return torch.cat(dx_list, dim=0), torch.cat(dy_list, dim=0)


def compute_velocity_cache(model, physics, points: torch.Tensor, chunk_size: int = 8192):
    """Chunked velocity evaluation for Phase-2 anti-drift reference (prevents FP64 OOM)."""
    model.eval()
    u_list, v_list = [], []
    with torch.enable_grad():
        for i in range(0, points.shape[0], chunk_size):
            x_in = points[i : i + chunk_size].clone().requires_grad_(True)
            u_c, v_c, _, _ = physics.get_velocity(model, x_in, create_graph=False)
            u_list.append(u_c.detach().clone())
            v_list.append(v_c.detach().clone())
    return torch.cat(u_list, dim=0), torch.cat(v_list, dim=0)


def compute_psi_grad_balance(model, physics, xy_all, uv_all, var_w, w_data: float, w_mom: float, precomputed_div_tau):
    """Estimate gradient norms on model_psi from data vs momentum terms (Phase-2 diagnostic)."""
    with torch.enable_grad():
        s_pts = xy_all[:3000].clone().requires_grad_(True)
        s_lbl = uv_all[:3000] if uv_all is not None else None
        u_s, v_s, p_s, tau_s = physics.get_velocity(model, s_pts, create_graph=True)

        if s_lbl is not None:
            l_d_s = physics.data_loss(u_s, v_s, s_lbl, var_w)
            g_d = torch.autograd.grad(w_data * l_d_s, model.model_psi.parameters(), retain_graph=True, allow_unused=True)
            g_d_norm = sum(g.norm(2).item() ** 2 for g in g_d if g is not None) ** 0.5
        else:
            g_d_norm = 0.0

        s_div = (precomputed_div_tau[0][:3000], precomputed_div_tau[1][:3000]) if precomputed_div_tau is not None else None
        lm_s, _ = physics.compute_pde_losses(s_pts, u_s, v_s, p_s, tau_s, w_momentum=1.0, w_constitutive=0.0, precomputed_div_tau=s_div)
        g_m = torch.autograd.grad(w_mom * lm_s, model.model_psi.parameters(), allow_unused=True)
        g_m_norm = sum(g.norm(2).item() ** 2 for g in g_m if g is not None) ** 0.5
        ratio = (g_m_norm / (g_d_norm + 1e-12)) if g_d_norm > 0 else 0.0
    return g_d_norm, g_m_norm, ratio


def _compute_and_backward_losses(
    model,
    physics,
    bc_data: dict,
    var_w: dict,
    w_data: float,
    w_bc: float,
    w_mom: float,
    w_con: float,
    active_bcs,
    points: torch.Tensor,
    labels: Optional[torch.Tensor],
    chunk_size: int,
    frozen_velocity: bool = False,
    precomputed_div_tau=None,
    u_ckpt: Optional[torch.Tensor] = None,
    v_ckpt: Optional[torch.Tensor] = None,
    w_drift: float = 0.0,
):
    d_loss_accum = p_loss_accum = loss_m_val = loss_c_val = 0.0
    n_pts = points.shape[0]

    for i in range(0, n_pts, chunk_size):
        xc = points[i : i + chunk_size]
        yc = labels[i : i + chunk_size] if labels is not None else None
        w_chunk = xc.shape[0] / n_pts

        xph = xc.clone().requires_grad_(True)
        u, v, p, tau = physics.get_velocity(model, xph)
        chunk_total_loss = 0.0

        if yc is not None:
            dl = physics.data_loss(u, v, yc, var_w)
            d_loss_accum += dl.item() * w_chunk
            if w_data > 0.0:
                chunk_total_loss = chunk_total_loss + w_data * dl * w_chunk

        if u_ckpt is not None and v_ckpt is not None and w_drift > 0.0:
            drl = physics.drift_loss(u, v, u_ckpt[i : i + chunk_size], v_ckpt[i : i + chunk_size])
            chunk_total_loss = chunk_total_loss + w_drift * drl * w_chunk

        chunk_div_tau = (precomputed_div_tau[0][i : i + chunk_size], precomputed_div_tau[1][i : i + chunk_size]) if precomputed_div_tau is not None else None
        lm, lc = physics.compute_pde_losses(xph, u, v, p, tau, w_mom, w_con, frozen_velocity=frozen_velocity, precomputed_div_tau=chunk_div_tau)
        loss_m_val += lm.item() * w_chunk
        loss_c_val += lc.item() * w_chunk
        pl = (w_mom * lm) + (w_con * lc)
        p_loss_accum += pl.item() * w_chunk
        chunk_total_loss = chunk_total_loss + pl * w_chunk

        if isinstance(chunk_total_loss, torch.Tensor):
            chunk_total_loss.backward()

    b_loss = physics.boundary_loss(model, bc_data, var_w, active_bcs=active_bcs)
    b_loss_val = b_loss.item()
    if w_bc > 0.0 and isinstance(b_loss, torch.Tensor):
        (w_bc * b_loss).backward()

    tot_loss = (w_data * d_loss_accum) + (w_bc * b_loss_val) + p_loss_accum
    return tot_loss, d_loss_accum, b_loss_val, p_loss_accum, loss_m_val, loss_c_val


def _log_step(
    *,
    phase: int,
    opt_name: str,
    step_label: str,
    global_step: int,
    log_l2: bool,
    losses: tuple[float, float, float, float, float, float],
    model,
    physics,
    data: dict,
    history: SimpleHistory,
    cfg: Config,
    save_dir: Optional[str],
    tb_writer,
    optimizer=None,
    scheduler=None,
    best_l2_p: float = float("inf"),
    is_phase_end: bool = False,
    end_ckpt_name: Optional[str] = None,
    w_data: float = 1.0,
    w_mom: float = 1.0,
    precomputed_div_tau=None,
) -> float:
    tot_loss, d_loss, b_loss, p_loss, m_loss, c_loss = losses
    params = physics.log_params()

    loss_dict = {
        "total": tot_loss,
        "data": d_loss,
        "bc": b_loss,
        "pde": p_loss,
        "loss_momentum": m_loss,
        "loss_constitutive": c_loss,
        "param_beta": params["beta"],
        "param_mu_tot": params["mu_tot"],
        "param_mu_s": params["mu_s"],
        "param_mu_s_nd": params["mu_s_nd"],
        "param_mu_p": params["mu_p"],
        "param_mu_p_nd": params["mu_p_nd"],
        "param_lam": params["lam"],
        "param_eps": params["eps"],
        "param_alpha": params["alpha"],
        "param_eta0": params["eta_0"],
    }

    l2_errs = None
    psi_balance = None
    if log_l2:
        print(f"\n[{step_label}] Loss: {tot_loss:.4e} | Data: {d_loss:.4e} | BC: {b_loss:.4e} | PDE: {p_loss:.4e}")
        if phase == 2 and physics.inverse_mode:
            print(
                f"  Params -> mu_tot: {params['mu_tot']:.6f} Pa*s | mu_s: {params['mu_s']:.6f} Pa*s | "
                f"beta: {params['beta']:.6f} | mu_p: {params['mu_p']:.6f} Pa*s"
            )
        was_training = model.training
        model.eval()
        with torch.no_grad():
            l2_errs = compute_l2_errors(model, physics, data)
        print(f"  L2 Errors -> u: {l2_errs['u']:.4e} | v: {l2_errs['v']:.4e} | p: {l2_errs['p']:.4e}")
        print(f"               tau_xx: {l2_errs['tau_xx']:.4e} | tau_xy: {l2_errs['tau_xy']:.4e} | tau_yy: {l2_errs['tau_yy']:.4e}")

        if phase == 2:
            psi_balance = compute_psi_grad_balance(
                model, physics, data["coords"], data["uv_data"], data["var_weights"], w_data, w_mom, precomputed_div_tau
            )
            print(f"  G_data(psi): {psi_balance[0]:.4e} | G_mom(psi): {psi_balance[1]:.4e} | Ratio (G_mom/G_data): {psi_balance[2]:.4f}")
        if was_training:
            model.train()

        for k in ("u", "v", "p", "tau_xx", "tau_xy", "tau_yy"):
            loss_dict[f"l2_{k}"] = l2_errs[k]
        if opt_name == "L-BFGS":
            for k in ("tau_xx_masked", "tau_xy_masked", "tau_yy_masked"):
                loss_dict[f"l2_{k}"] = l2_errs[k]

    history.update(global_step, loss_dict)

    if log_l2 and save_dir is not None:
        state = {
            "epoch": global_step,
            "model_state_dict": model.state_dict(),
            "physics_state_dict": physics.state_dict(),
            "history_state_dict": history.state_dict(),
        }
        if optimizer is not None:
            state["optimizer_state_dict"] = optimizer.state_dict()
        if scheduler is not None:
            state["scheduler_state_dict"] = scheduler.state_dict()

        chk_path = os.path.join(save_dir, "checkpoint.pth")
        torch.save(state, chk_path)
        if opt_name == "Adam":
            print(f"  [Checkpoint] Salvato in: {chk_path}")

        if phase == 2 and l2_errs["p"] < best_l2_p:
            best_l2_p = l2_errs["p"]
            best_p_path = os.path.join(save_dir, "checkpoint_best_p.pth")
            torch.save(state, best_p_path)
            print(f"  [Best Checkpoint p] Record L2(p) = {best_l2_p:.4e} ({best_l2_p * 100:.2f}%)! Salvato in: {best_p_path}")

        if is_phase_end and end_ckpt_name is not None:
            end_path = os.path.join(save_dir, end_ckpt_name)
            torch.save(state, end_path)
            print(f"  [Checkpoint {end_ckpt_name}] Salvato in: {end_path}")

    if tb_writer is not None:
        tb_writer.add_scalar("Loss/Total", tot_loss, global_step)
        tb_writer.add_scalar("Loss/Data", d_loss, global_step)
        tb_writer.add_scalar("Loss/BC", b_loss, global_step)
        tb_writer.add_scalar("Loss/PDE", p_loss, global_step)
        tb_writer.add_scalar("Loss/Momentum", m_loss, global_step)
        tb_writer.add_scalar("Loss/Constitutive", c_loss, global_step)

        if physics.inverse_mode:
            for name in ("beta", "mu_tot", "mu_s", "mu_p", "lam", "eps", "alpha", "eta_0"):
                if name in params:
                    tb_writer.add_scalar(f"Params/{name}", params[name], global_step)

        if log_l2 and l2_errs is not None:
            for k in ("u", "v", "p", "tau_xx", "tau_xy", "tau_yy"):
                tb_writer.add_scalar(f"L2_Error/{k}", l2_errs[k], global_step)
            if psi_balance is not None:
                tb_writer.add_scalar("GradNorm/Psi_Data", psi_balance[0], global_step)
                tb_writer.add_scalar("GradNorm/Psi_Momentum", psi_balance[1], global_step)
                tb_writer.add_scalar("GradRatio/Mom_over_Data", psi_balance[2], global_step)

        if opt_name == "Adam":
            gnorms = {"Psi": 0.0, "Pressure": 0.0, "Stress": 0.0}
            for name, param in model.named_parameters():
                if param.grad is not None:
                    n2 = param.grad.data.norm(2).item() ** 2
                    if name.startswith("model_psi"):
                        gnorms["Psi"] += n2
                    elif name.startswith("model_p"):
                        gnorms["Pressure"] += n2
                    elif name.startswith("model_tau"):
                        gnorms["Stress"] += n2
            for sm, val in gnorms.items():
                if val > 0:
                    tb_writer.add_scalar(f"GradNorm/{sm}", val**0.5, global_step)
        tb_writer.flush()

    return best_l2_p


def _configure_stage(model, physics, cfg: Config, phase: int, start_local: int = 0) -> dict:
    """Set parameter trainability, loss weights, and active BCs for Phase 1 or Phase 2."""
    for p in model.parameters():
        p.requires_grad = not cfg.staged_training

    if phase == 1:
        if cfg.staged_training:
            for p in model.model_psi.parameters():
                p.requires_grad = True
            for p in model.model_tau.parameters():
                p.requires_grad = True
            active_bcs = ["u", "v", "tau_xx", "tau_xy", "tau_yy"]
            w_mom, w_con = 0.0, cfg.w_constitutive
        else:
            active_bcs, w_mom, w_con = None, cfg.w_momentum, cfg.w_constitutive

        trainable_names = ["lam", "mu_p"]
        if cfg.train_alpha and hasattr(physics, "_raw_alpha"):
            trainable_names.append("alpha")
        if cfg.train_eps and hasattr(physics, "_raw_eps"):
            trainable_names.append("eps")

        if physics.inverse_mode:
            unlocked = start_local >= cfg.warmup_unlock_epoch
            for pname in ("beta", "mu_tot", "mu_s", "mu_p", "lam", "eps", "alpha"):
                physics.set_trainable(pname, (pname in trainable_names) and unlocked)

        return {
            "w_data": cfg.w_data_1,
            "w_bc": cfg.w_bc_1,
            "w_mom": w_mom,
            "w_con": w_con,
            "active_bcs": active_bcs,
            "trainable_names": trainable_names,
            "w_drift": 0.0,
        }

    # Phase 2: model_p + model_psi trainable (model_psi NEVER frozen), model_tau frozen
    if cfg.staged_training:
        for p in model.model_p.parameters():
            p.requires_grad = True
        for p in model.model_psi.parameters():
            p.requires_grad = True
        active_bcs, w_mom, w_con = ["p", "u", "v"], cfg.w_momentum, 0.0
    else:
        active_bcs, w_mom, w_con = None, cfg.w_momentum, cfg.w_constitutive

    if cfg.use_mu_tot_param and physics.inverse_mode and not physics.use_mu_tot_param:
        physics.enable_phase2_mu_tot()
        print("  [Proposta AC] Parametrizzazione mu_tot con softplus per mu_s abilitata.")

    train_name = "mu_tot" if physics.use_mu_tot_param else "mu_s"
    if physics.inverse_mode:
        physics.set_trainable(train_name, start_local >= cfg.warmup_phase2_epochs)
        physics.set_trainable("mu_p", False)
        physics.set_trainable("lam", False)

    return {
        "w_data": cfg.w_data_2,
        "w_bc": cfg.w_bc_2,
        "w_mom": w_mom,
        "w_con": w_con,
        "active_bcs": active_bcs,
        "trainable_names": [train_name],
        "w_drift": cfg.w_drift,
    }


def _run_adam_phase(
    *,
    phase: int,
    model,
    physics,
    data: dict,
    cfg: Config,
    total_epochs: int,
    local_start: int,
    global_offset: int,
    history: SimpleHistory,
    save_dir: Optional[str],
    tb_writer,
    loaded_opt_state=None,
    loaded_sch_state=None,
    u_ckpt_cache=None,
    v_ckpt_cache=None,
    best_l2_p: float = float("inf"),
):
    title = "Cinematica e Reologia" if phase == 1 else "Idrodinamica - Pressione & Solvente"
    print(f"\n{'=' * 60}\nFASE {phase} ADAM ({title}): {total_epochs} epoche\n{'=' * 60}")

    convert_to_fp32(model, physics, data)
    xy_all = data.get("train_coords", data["coords"])
    uv_all = data.get("train_uv_data", data["uv_data"])
    var_w, bc_data = data["var_weights"], data["boundary_groups"]
    model.zero_grad(set_to_none=True)

    if phase == 2:
        if u_ckpt_cache is None and cfg.w_drift > 0.0:
            u_ckpt_cache, v_ckpt_cache = compute_velocity_cache(model, physics, xy_all)
        if u_ckpt_cache is not None:
            u_ckpt_cache = u_ckpt_cache.float()
            v_ckpt_cache = v_ckpt_cache.float()
        try:
            from src.debug import diagnose_identifiability

            diagnose_identifiability(model, physics, xy_all)
        except Exception as e:
            print(f"  [Diagnostica AE] Avviso calcolo rho_id: {e}")

    stage = _configure_stage(model, physics, cfg, phase=phase, start_local=local_start)
    precomputed_div_tau = None
    if phase == 2:
        print("\n[Optimization] Precalcolo divergenza sforzi in corso per la Fase 2 (Adam)...")
        precomputed_div_tau = precompute_stress_divergence(model, physics, xy_all)
        print("[Optimization] Divergenza sforzi precalcolata.")

    print(f"  Pesi Fase {phase}: W_DATA={stage['w_data']}, W_BC={stage['w_bc']}, W_MOM={stage['w_mom']}, W_CON={stage['w_con']}")

    chunk_adam = get_optimal_chunk_size(
        phase=phase,
        default_cpu_chunk=cfg.default_cpu_chunk,
        explicit_chunk=cfg.chunk_size,
        model=model,
        test_closure=lambda c: _compute_and_backward_losses(
            model,
            physics,
            bc_data,
            var_w,
            stage["w_data"],
            stage["w_bc"],
            stage["w_mom"],
            stage["w_con"],
            stage["active_bcs"],
            xy_all[:c],
            uv_all[:c] if uv_all is not None else None,
            chunk_size=c,
            precomputed_div_tau=(precomputed_div_tau[0][:c], precomputed_div_tau[1][:c]) if precomputed_div_tau else None,
            u_ckpt=u_ckpt_cache[:c] if u_ckpt_cache is not None else None,
            v_ckpt=v_ckpt_cache[:c] if v_ckpt_cache is not None else None,
            w_drift=stage["w_drift"],
        ),
    )

    # Optimizer & scheduler setup
    if phase == 1:
        net_params = [p for p in model.parameters() if p.requires_grad]
        groups = [{"params": net_params, "lr": cfg.base_lr, "eps": cfg.adam_eps}]
        if physics.inverse_mode:
            phys_params = [getattr(physics, f"_raw_{n}") for n in stage["trainable_names"] if hasattr(physics, f"_raw_{n}")]
            groups.append({"params": phys_params, "lr": cfg.base_lr * cfg.param_lr_factor, "eps": cfg.adam_eps_phys})
        optimizer = torch.optim.Adam(groups, eps=cfg.adam_eps)
        steps_rem = max(total_epochs - local_start, 1)

        if cfg.warmup_unlock_epoch == 0:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps_rem, eta_min=cfg.eta_min)
        else:
            warmup_ep = cfg.warmup_unlock_epoch
            min_ratio_net = cfg.eta_min / cfg.base_lr
            min_ratio_phys = cfg.eta_min / max(cfg.base_lr * cfg.param_lr_factor, 1e-12)

            def _net_cos(step):
                prog = min(step / steps_rem, 1.0)
                return float(min_ratio_net + 0.5 * (1.0 - min_ratio_net) * (1.0 + np.cos(np.pi * prog)))

            def _phys_warm_cos(step):
                if step < warmup_ep:
                    return 0.0
                active_tot = max(total_epochs - warmup_ep, 1)
                prog = min((step - warmup_ep) / active_tot, 1.0)
                return float(min_ratio_phys + 0.5 * (1.0 - min_ratio_phys) * (1.0 + np.cos(np.pi * prog)))

            lambdas = [_net_cos, _phys_warm_cos] if physics.inverse_mode else [_net_cos]
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambdas)
    else:
        p_params = [p for p in model.model_p.parameters() if p.requires_grad]
        psi_params = [p for p in model.model_psi.parameters() if p.requires_grad]
        groups = [
            {"params": p_params, "lr": cfg.base_lr, "eps": cfg.adam_eps},
            {"params": psi_params, "lr": cfg.base_lr * 0.1, "eps": cfg.adam_eps},
        ]
        if physics.inverse_mode:
            groups.append({"params": physics.get_phase2_params(), "lr": cfg.base_lr * cfg.param_lr_factor, "eps": cfg.adam_eps_phys})
        optimizer = torch.optim.Adam(groups, eps=cfg.adam_eps)

        steps_rem = max(total_epochs - local_start, 1)
        warmup_ph2 = cfg.warmup_phase2_epochs
        active_phys = max(total_epochs - warmup_ph2, 1)
        warmup_ramp = int(0.20 * active_phys)

        def _net_lambda(step):
            prog = min(step / steps_rem, 1.0)
            return float(0.5 * (1.0 + np.cos(np.pi * prog)) * 0.999 + 0.001)

        def _phys_lambda(step):
            if step < warmup_ph2:
                return 0.05
            s_act = step - warmup_ph2
            if warmup_ramp > 0 and s_act < warmup_ramp:
                return float(0.05 + 0.95 * (s_act / warmup_ramp))
            prog = min((s_act - warmup_ramp) / max(active_phys - warmup_ramp, 1), 1.0)
            return float(0.5 * (1.0 + np.cos(np.pi * prog)) * 0.999 + 0.001)

        lambdas = [_net_lambda, _net_lambda] + ([_phys_lambda] if physics.inverse_mode else [])
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambdas)

    if loaded_opt_state is not None:
        try:
            optimizer.load_state_dict(loaded_opt_state)
            if loaded_sch_state is not None:
                scheduler.load_state_dict(loaded_sch_state)
        except Exception as e:
            print(f"[Checkpoint] Avviso: Impossibile ripristinare optimizer state: {e}")

    pbar = tqdm(range(local_start, total_epochs), desc=f"Adam Fase {phase}", mininterval=2.0)
    for epoch_idx in pbar:
        global_step = global_offset + epoch_idx

        if phase == 1 and physics.inverse_mode and cfg.warmup_unlock_epoch > 0 and epoch_idx == cfg.warmup_unlock_epoch:
            print(f"\n  [Warmup Stage 1] Sblocco parametri reologici {stage['trainable_names']} (epoca {epoch_idx})")
            for pname in stage["trainable_names"]:
                physics.set_trainable(pname, True)
        elif phase == 2 and physics.inverse_mode and cfg.warmup_phase2_epochs > 0 and epoch_idx == cfg.warmup_phase2_epochs:
            print(f"\n  [Warmup Stage 2] Sblocco {stage['trainable_names'][0]} (epoca {epoch_idx})")
            physics.set_trainable(stage["trainable_names"][0], True)

        model.train()
        optimizer.zero_grad(set_to_none=True)

        losses = _compute_and_backward_losses(
            model,
            physics,
            bc_data,
            var_w,
            stage["w_data"],
            stage["w_bc"],
            stage["w_mom"],
            stage["w_con"],
            stage["active_bcs"],
            xy_all,
            uv_all,
            chunk_size=chunk_adam,
            precomputed_div_tau=precomputed_div_tau,
            u_ckpt=u_ckpt_cache,
            v_ckpt=v_ckpt_cache,
            w_drift=stage["w_drift"],
        )

        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
        if physics.inverse_mode:
            phys_clip = [p for p in physics.parameters() if p.requires_grad]
            if phys_clip:
                torch.nn.utils.clip_grad_norm_(phys_clip, cfg.param_clip_norm)

        optimizer.step()
        scheduler.step()

        log_l2 = ((epoch_idx + 1) % max(1, total_epochs // 40) == 0) or (epoch_idx == local_start) or ((epoch_idx + 1) == total_epochs)
        log_loss = ((epoch_idx + 1) % 10 == 0) or log_l2

        if log_loss:
            best_l2_p = _log_step(
                phase=phase,
                opt_name="Adam",
                step_label=f"Epoch {global_step + 1}",
                global_step=global_step,
                log_l2=log_l2,
                losses=losses,
                model=model,
                physics=physics,
                data=data,
                history=history,
                cfg=cfg,
                save_dir=save_dir,
                tb_writer=tb_writer,
                optimizer=optimizer,
                scheduler=scheduler,
                best_l2_p=best_l2_p,
                is_phase_end=((epoch_idx + 1) == total_epochs),
                end_ckpt_name=f"checkpoint_phase{phase}_adam.pth",
                w_data=stage["w_data"],
                w_mom=stage["w_mom"],
                precomputed_div_tau=precomputed_div_tau,
            )

        pf = {
            "Loss": f"{losses[0]:.2e}",
            "Data": f"{losses[1]:.2e}",
            "BC": f"{losses[2]:.2e}",
            "PDE": f"{losses[3]:.2e}",
            "LR": f"{optimizer.param_groups[0]['lr']:.2e}",
        }
        if phase == 2 and physics.inverse_mode and log_loss:
            p_pf = physics.log_params()
            pf["mu_tot"] = f"{p_pf['mu_tot']:.4f}"
            pf["mu_s"] = f"{p_pf['mu_s']:.4f}"
        pbar.set_postfix(pf)

    pbar.close()
    return best_l2_p, u_ckpt_cache, v_ckpt_cache


def _run_lbfgs_phase(
    *,
    phase: int,
    model,
    physics,
    data: dict,
    cfg: Config,
    total_iters: int,
    local_start: int,
    global_offset: int,
    history: SimpleHistory,
    save_dir: Optional[str],
    tb_writer,
    u_ckpt_cache=None,
    v_ckpt_cache=None,
    best_l2_p: float = float("inf"),
):
    title = "Psi + Tau" if phase == 1 else "Psi + Pressione"
    print(f"\n{'=' * 60}\nFASE L-BFGS {phase} ({title}): {total_iters} iterazioni (FP64)\n{'=' * 60}")

    convert_to_fp64(model, physics, data)
    xy_all = data.get("train_coords", data["coords"])
    uv_all = data.get("train_uv_data", data["uv_data"])
    var_w, bc_data = data["var_weights"], data["boundary_groups"]
    model.zero_grad(set_to_none=True)

    if phase == 2 and u_ckpt_cache is not None:
        u_ckpt_cache = u_ckpt_cache.double()
        v_ckpt_cache = v_ckpt_cache.double()

    stage = _configure_stage(model, physics, cfg, phase=phase, start_local=10**9)
    precomputed_div_tau = None
    if phase == 2:
        print("\n[Optimization] Precalcolo divergenza sforzi in corso per la Fase 2 (L-BFGS, FP64)...")
        precomputed_div_tau = precompute_stress_divergence(model, physics, xy_all)
        print("[Optimization] Divergenza sforzi precalcolata.")

    print(f"  Pesi L-BFGS Fase {phase}: W_DATA={stage['w_data']}, W_BC={stage['w_bc']}, W_MOM={stage['w_mom']}, W_CON={stage['w_con']}")

    chunk_lbfgs = get_optimal_chunk_size(
        phase=3,
        default_cpu_chunk=cfg.default_cpu_chunk,
        explicit_chunk=cfg.chunk_size,
        model=model,
        test_closure=lambda c: _compute_and_backward_losses(
            model,
            physics,
            bc_data,
            var_w,
            stage["w_data"],
            stage["w_bc"],
            stage["w_mom"],
            stage["w_con"],
            stage["active_bcs"],
            xy_all[:c],
            uv_all[:c] if uv_all is not None else None,
            chunk_size=c,
            precomputed_div_tau=(precomputed_div_tau[0][:c], precomputed_div_tau[1][:c]) if precomputed_div_tau else None,
            u_ckpt=u_ckpt_cache[:c] if u_ckpt_cache is not None else None,
            v_ckpt=v_ckpt_cache[:c] if v_ckpt_cache is not None else None,
            w_drift=stage["w_drift"],
        ),
    )

    all_params = [p for p in model.parameters() if p.requires_grad] + [p for p in physics.parameters() if p.requires_grad]
    step_block = max(1, int(cfg.lbfgs_step_iters))
    optimizer_lbfgs = torch.optim.LBFGS(
        all_params,
        lr=1.0,
        max_iter=step_block,
        max_eval=max(20, step_block * 2),
        tolerance_grad=1e-16,
        tolerance_change=1e-16,
        history_size=300,
        line_search_fn="strong_wolfe",
    )

    device = next(model.parameters()).device
    last_losses = [0.0] * 6

    def closure():
        optimizer_lbfgs.zero_grad(set_to_none=True)
        res = _compute_and_backward_losses(
            model,
            physics,
            bc_data,
            var_w,
            stage["w_data"],
            stage["w_bc"],
            stage["w_mom"],
            stage["w_con"],
            stage["active_bcs"],
            xy_all,
            uv_all,
            chunk_size=chunk_lbfgs,
            precomputed_div_tau=precomputed_div_tau,
            u_ckpt=u_ckpt_cache,
            v_ckpt=v_ckpt_cache,
            w_drift=stage["w_drift"],
        )
        for idx, val in enumerate(res):
            last_losses[idx] = val
        return torch.tensor(res[0], device=device, dtype=torch.float64)

    pbar = tqdm(total=total_iters, initial=local_start, desc=f"L-BFGS Phase {phase}", mininterval=2.0)
    it = local_start
    log_every = max(1, total_iters // 40)
    while it < total_iters:
        cur_block = min(step_block, total_iters - it)
        optimizer_lbfgs.param_groups[0]["max_iter"] = cur_block
        loss_step = optimizer_lbfgs.step(closure)
        step_loss_val = loss_step.item() if isinstance(loss_step, torch.Tensor) else float(loss_step)

        prev_it = it
        it += cur_block
        global_step = global_offset + it - 1
        pbar.update(cur_block)

        pf = {"Loss": f"{step_loss_val:.2e}"}
        if phase == 2 and physics.inverse_mode:
            p_pf = physics.log_params()
            pf["mu_tot"] = f"{p_pf['mu_tot']:.4f}"
            pf["mu_s"] = f"{p_pf['mu_s']:.4f}"
        pbar.set_postfix(pf)

        crossed_log = (it // log_every) > (prev_it // log_every)
        log_l2 = (prev_it == local_start) or (it == total_iters) or crossed_log or (step_block > 1)
        if log_l2:
            best_l2_p = _log_step(
                phase=phase,
                opt_name="L-BFGS",
                step_label=f"L-BFGS Phase {phase} - Iter {it}/{total_iters}",
                global_step=global_step,
                log_l2=True,
                losses=tuple(last_losses),
                model=model,
                physics=physics,
                data=data,
                history=history,
                cfg=cfg,
                save_dir=save_dir,
                tb_writer=tb_writer,
                best_l2_p=best_l2_p,
                is_phase_end=(it == total_iters),
                end_ckpt_name=f"checkpoint_lbfgs_phase{phase}.pth",
                w_data=stage["w_data"],
                w_mom=stage["w_mom"],
                precomputed_div_tau=precomputed_div_tau,
            )

    pbar.close()
    return best_l2_p


def train(
    model,
    physics,
    data: dict,
    cfg: Optional[Config] = None,
    resume_checkpoint=None,
    save_dir=None,
    tb_writer=None,
) -> SimpleHistory:
    """Full staged training pipeline: Adam F1 (FP32) -> L-BFGS F1 (FP64) -> Adam F2 (FP32) -> L-BFGS F2 (FP64)."""
    cfg = cfg or Config()
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    history = SimpleHistory()
    start_epoch = 0
    loaded_opt_state = None
    loaded_sch_state = None
    best_l2_p = float("inf")
    device = next(model.parameters()).device

    if resume_checkpoint is not None:
        if os.path.exists(resume_checkpoint):
            print(f"\n[Checkpoint] Caricamento da: {resume_checkpoint}")
            chk = torch.load(resume_checkpoint, map_location=device)
            model.load_state_dict(chk["model_state_dict"], strict=False)
            physics.load_state_dict(chk["physics_state_dict"], strict=False)
            loaded_opt_state = chk.get("optimizer_state_dict")
            loaded_sch_state = chk.get("scheduler_state_dict")
            if "epoch" in chk:
                start_epoch = chk["epoch"] + 1
                if "history_state_dict" in chk:
                    history.load_state_dict(chk["history_state_dict"])
                print(f"[Checkpoint] Ripresa in-flight dall'epoca {start_epoch}")
            else:
                print("[Checkpoint] Pesi rete e parametri fisici ripristinati per nuova sessione.")
        else:
            print(f"\n[ATTENZIONE] Checkpoint specificato inesistente: {resume_checkpoint}. Riparto da zero.")

    iters_ph1 = int(cfg.lbfgs_iters_phase1) if cfg.use_lbfgs_phase1 else 0
    iters_ph2 = int(cfg.lbfgs_iters_phase2) if cfg.use_lbfgs_phase2 else 0
    end_adam1 = cfg.adam_epochs_phase1
    end_lbfgs1 = end_adam1 + iters_ph1
    end_adam2 = end_lbfgs1 + cfg.adam_epochs_phase2
    end_lbfgs2 = end_adam2 + iters_ph2

    u_ckpt_cache = None
    v_ckpt_cache = None
    save_dir_str = str(save_dir) if save_dir is not None else None

    if start_epoch < end_adam1:
        best_l2_p, _, _ = _run_adam_phase(
            phase=1,
            model=model,
            physics=physics,
            data=data,
            cfg=cfg,
            total_epochs=cfg.adam_epochs_phase1,
            local_start=start_epoch,
            global_offset=0,
            history=history,
            save_dir=save_dir_str,
            tb_writer=tb_writer,
            loaded_opt_state=loaded_opt_state,
            loaded_sch_state=loaded_sch_state,
            best_l2_p=best_l2_p,
        )
        start_epoch = end_adam1
        loaded_opt_state = loaded_sch_state = None

    if iters_ph1 > 0 and start_epoch < end_lbfgs1:
        best_l2_p = _run_lbfgs_phase(
            phase=1,
            model=model,
            physics=physics,
            data=data,
            cfg=cfg,
            total_iters=iters_ph1,
            local_start=max(0, start_epoch - end_adam1),
            global_offset=end_adam1,
            history=history,
            save_dir=save_dir_str,
            tb_writer=tb_writer,
            best_l2_p=best_l2_p,
        )
        if cfg.w_drift > 0.0 and (end_adam2 > end_lbfgs1 or iters_ph2 > 0):
            u_ckpt_cache, v_ckpt_cache = compute_velocity_cache(model, physics, data.get("train_coords", data["coords"]))
            print("  [Checkpoint Reologico] Cache cinematica per soft anti-drift loss inizializzata.")
        start_epoch = end_lbfgs1

    if start_epoch < end_adam2:
        best_l2_p, u_ckpt_cache, v_ckpt_cache = _run_adam_phase(
            phase=2,
            model=model,
            physics=physics,
            data=data,
            cfg=cfg,
            total_epochs=cfg.adam_epochs_phase2,
            local_start=max(0, start_epoch - end_lbfgs1),
            global_offset=end_lbfgs1,
            history=history,
            save_dir=save_dir_str,
            tb_writer=tb_writer,
            loaded_opt_state=loaded_opt_state,
            loaded_sch_state=loaded_sch_state,
            u_ckpt_cache=u_ckpt_cache,
            v_ckpt_cache=v_ckpt_cache,
            best_l2_p=best_l2_p,
        )
        start_epoch = end_adam2

    if iters_ph2 > 0 and start_epoch < end_lbfgs2:
        _run_lbfgs_phase(
            phase=2,
            model=model,
            physics=physics,
            data=data,
            cfg=cfg,
            total_iters=iters_ph2,
            local_start=max(0, start_epoch - end_adam2),
            global_offset=end_adam2,
            history=history,
            save_dir=save_dir_str,
            tb_writer=tb_writer,
            u_ckpt_cache=u_ckpt_cache,
            v_ckpt_cache=v_ckpt_cache,
            best_l2_p=best_l2_p,
        )

    return history
