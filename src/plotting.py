from __future__ import annotations

from typing import Optional

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import torch

from src.config import Config


class SimpleHistory:
    """Minimal tracker for training losses, physical parameters, and L2 errors."""

    def __init__(self):
        self.epochs: list[int] = []
        self.losses: dict[str, list] = {}

    def state_dict(self) -> dict:
        return {"epochs": self.epochs, "losses": self.losses}

    def load_state_dict(self, state_dict: dict) -> None:
        self.epochs = state_dict["epochs"]
        self.losses = state_dict["losses"]

    def update(self, epoch: int, loss_dict: dict) -> None:
        self.epochs.append(epoch)
        for k, v in loss_dict.items():
            if k not in self.losses:
                self.losses[k] = [None] * (len(self.epochs) - 1)
            self.losses[k].append(v.item() if isinstance(v, torch.Tensor) else v)
        for k in self.losses:
            if k not in loss_dict:
                self.losses[k].append(None)

    def plot_losses(self, save_path: str) -> None:
        fig, ax = plt.subplots(figsize=(10, 5))
        colors = {
            "total": "black",
            "data": "blue",
            "bc": "green",
            "pde": "red",
            "loss_momentum": "purple",
            "loss_constitutive": "orange",
        }
        for k, color in colors.items():
            if k not in self.losses:
                continue
            valid = [(e, v) for e, v in zip(self.epochs, self.losses[k]) if v is not None and v > 0]
            if valid:
                ep, vv = zip(*valid)
                ax.plot(ep, vv, label=k, color=color, linewidth=2.0 if k == "total" else 1.2, alpha=0.85)
        ax.set_yscale("log")
        ax.set_xlabel("Epoch / Iter")
        ax.set_ylabel("Loss")
        ax.set_title("Training Loss History (4rollmill)")
        ax.legend()
        ax.grid(True, ls="--", alpha=0.5)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close(fig)

    def plot_params(self, save_path: str, cfg: Optional[Config] = None) -> None:
        cfg = cfg or Config.from_builtins()
        param_keys = [
            ("param_beta", cfg.beta_true, r"$\beta = \frac{\eta_s}{\eta_s + \eta_p}$"),
            ("param_mu_tot", cfg.mu_tot_true, r"$\eta_{tot} = \eta_s + \eta_p$ [Pa·s]"),
            ("param_mu_p", cfg.mu_p_true, r"$\mu_p$ [Pa·s]"),
            ("param_mu_s", cfg.mu_s_true, r"$\mu_s$ [Pa·s]"),
            ("param_lam", cfg.lam_true, r"$\lambda$ [s]"),
            ("param_alpha", cfg.alpha_true, r"$\alpha$ (Giesekus mobility)"),
            ("param_eps", cfg.eps_true, r"$\varepsilon$ (PTT extensibility)"),
        ]
        active = [(k, t, lbl) for k, t, lbl in param_keys if k in self.losses]
        if not active:
            return

        fig, axs = plt.subplots(len(active), 1, figsize=(10, 3.5 * len(active)), sharex=True)
        if len(active) == 1:
            axs = [axs]

        for ax, (k, true_val, label) in zip(axs, active):
            valid = [(e, v) for e, v in zip(self.epochs, self.losses[k]) if v is not None]
            if valid:
                ep, vv = zip(*valid)
                ax.plot(ep, vv, linewidth=2, label="Learned")
                if abs(max(vv) - min(vv)) < 1e-5:
                    ax.set_ylim((true_val * 0.8, true_val * 1.2) if abs(true_val) > 1e-5 else (-0.02, 0.1))

            ax.axhline(true_val, color="k", linestyle="--", linewidth=2, label="True")
            ax.yaxis.get_major_formatter().set_useOffset(False)
            ax.yaxis.get_major_formatter().set_scientific(False)
            ax.set_title(label)
            ax.grid(True, ls="--", alpha=0.5)
            ax.legend()

        axs[-1].set_xlabel("Epoch / Iter")
        fig.suptitle(r"Physical Parameters Evolution ($\beta = \frac{\eta_s}{\eta_s + \eta_p}$)", fontsize=14)
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.savefig(save_path, dpi=150)
        plt.close(fig)

    def plot_l2_errors(self, save_path: str) -> None:
        fig, ax = plt.subplots(figsize=(10, 5))
        colors = {
            "l2_u": "blue",
            "l2_v": "deepskyblue",
            "l2_p": "green",
            "l2_tau_xx": "red",
            "l2_tau_xy": "orange",
            "l2_tau_yy": "purple",
        }
        for k, color in colors.items():
            if k not in self.losses:
                continue
            valid = [(e, v) for e, v in zip(self.epochs, self.losses[k]) if v is not None]
            if valid:
                ep, vv = zip(*valid)
                ax.plot(ep, vv, label=k.replace("l2_", ""), color=color, alpha=0.85)
        ax.set_yscale("log")
        ax.set_xlabel("Epoch / Iter")
        ax.set_ylabel("L2 Relative Error")
        ax.set_title("L2 Relative Error History")
        ax.legend()
        ax.grid(True, ls="--", alpha=0.5)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close(fig)


def _to_np(val) -> np.ndarray:
    if torch.is_tensor(val):
        return val.detach().cpu().view(-1).numpy().astype(np.float64)
    return np.asarray(val).reshape(-1).astype(np.float64)


def generate_all_diagnostics(model, physics, data: dict, save_dir: str, chunk_size: int = 7000) -> None:
    """Run chunked inference once and generate 2D field & high-stress diagnostic plots."""
    model.eval()
    _dtype = next(model.parameters()).dtype
    print("\n  [DIAGNOSTICA] Esecuzione inferenza e generazione grafici in corso...")

    x_in_all = data["coords"].to(_dtype)
    u_list, v_list, p_list, tau_list = [], [], [], []
    with torch.set_grad_enabled(True):
        for i in range(0, x_in_all.shape[0], chunk_size):
            x_in = x_in_all[i : i + chunk_size].clone().requires_grad_(True)
            u_p, v_p, p_p, tau_p = physics.get_velocity(model, x_in, create_graph=False)
            u_list.append(u_p.detach())
            v_list.append(v_p.detach())
            p_list.append(p_p.detach())
            tau_list.append(tau_p.detach())

    tau_full = torch.cat(tau_list, dim=0)
    predictions = {
        "u": torch.cat(u_list, dim=0),
        "v": torch.cat(v_list, dim=0),
        "p": torch.cat(p_list, dim=0),
        "tau_xx": tau_full[:, 0],
        "tau_xy": tau_full[:, 1],
        "tau_yy": tau_full[:, 2],
    }
    plot_fields(predictions, data, save_path=f"{save_dir}/global_fields.png")
    plot_high_stress_regions(predictions, data, save_path=f"{save_dir}/high_stress.png")
    print("  [DIAGNOSTICA] Pipeline visiva completata con successo.")


def plot_fields(predictions: dict, data: dict, save_path: str) -> None:
    """Contour comparison between COMSOL ground truth and PINN predictions."""
    field_names = ["u", "v", "p", "tau_xx", "tau_xy", "tau_yy"]
    preds = {fn: _to_np(predictions[fn]) for fn in field_names}
    exacts = {fn: _to_np(data[fn]) for fn in field_names}

    x_np, y_np = _to_np(data["coords"][:, 0]), _to_np(data["coords"][:, 1])
    triang = mtri.Triangulation(x_np, y_np)

    try:
        rollers = []
        for rname in ("Roll1", "Roll2", "Roll3", "Roll4"):
            if rname in data["boundary_groups"]:
                rxy = data["boundary_groups"][rname]["xy"].cpu().numpy()
                rcenter = np.mean(rxy, axis=0)
                rradius = np.mean(np.hypot(rxy[:, 0] - rcenter[0], rxy[:, 1] - rcenter[1]))
                rollers.append((rcenter, rradius * 0.98))
        if rollers:
            cx = np.mean(x_np[triang.triangles], axis=1)
            cy = np.mean(y_np[triang.triangles], axis=1)
            mask = np.zeros(len(triang.triangles), dtype=bool)
            for rcenter, rradius in rollers:
                mask |= np.hypot(cx - rcenter[0], cy - rcenter[1]) < rradius
            if mask.any():
                triang.set_mask(mask)
    except Exception as e:
        print(f"  [WARNING] Errore nel masking geometrico per il plotting: {e}")

    cmaps = {"u": "inferno", "v": "inferno", "p": "viridis", "tau_xx": "plasma", "tau_xy": "plasma", "tau_yy": "plasma"}
    abs_err, rel_cls, rel_rng = {}, {}, {}
    for fn in field_names:
        ex, pr = exacts[fn], preds[fn]
        ae = np.abs(ex - pr)
        abs_err[fn] = ae

        rc = np.zeros_like(ex)
        thr = max(0.05 * np.max(np.abs(ex)), 1e-8)
        m = np.abs(ex) > thr
        if m.any():
            rc[m] = (ae[m] / np.abs(ex[m])) * 100.0
        rel_cls[fn] = rc

        rng = np.max(ex) - np.min(ex)
        rel_rng[fn] = (ae / rng) * 100.0 if rng > 1e-8 else np.zeros_like(ex)

    grp_abs, grp_cls, grp_rng = {}, {}, {}
    for group in (["u", "v"], ["p"], ["tau_xx", "tau_xy", "tau_yy"]):
        va = max(max(abs_err[f].max() for f in group), 1e-8)
        vc = max(max(rel_cls[f].max() for f in group), 1e-8)
        vr = max(max(rel_rng[f].max() for f in group), 1e-8)
        for f in group:
            grp_abs[f], grp_cls[f], grp_rng[f] = va, vc, vr

    fig, axs = plt.subplots(len(field_names), 5, figsize=(30, 4 * len(field_names)))
    for i, fn in enumerate(field_names):
        ex, pr = exacts[fn], preds[fn]
        vmin, vmax = min(ex.min(), pr.min()), max(ex.max(), pr.max())
        levels = 50 if vmin == vmax else np.linspace(vmin, vmax, 51)
        cmap = cmaps[fn]

        panels = [
            (ex, f"{fn} (COMSOL)", cmap, vmin, vmax, levels, ""),
            (pr, f"{fn} (PINN)", cmap, vmin, vmax, levels, ""),
            (abs_err[fn], f"{fn} Abs. Error (|COMSOL - PINN|)", cmap, 0.0, grp_abs[fn], 50, ""),
            (rel_cls[fn], f"{fn} Rel. Error % (|COMSOL - PINN|/|COMSOL|)", "jet", 0.0, grp_cls[fn], 50, "%"),
            (rel_rng[fn], f"{fn} Range-Rel. Error % (|COMSOL - PINN|/Range)", "jet", 0.0, grp_rng[fn], 50, "%"),
        ]
        for col, (arr, title, cm, cmin, cmax, lvl, cbl) in enumerate(panels):
            im = axs[i, col].tricontourf(triang, arr, levels=lvl, cmap=cm, vmin=cmin, vmax=cmax)
            axs[i, col].set_title(title)
            axs[i, col].set_aspect("equal")
            plt.colorbar(im, ax=axs[i, col], label=cbl)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"    -> Contour fields salvati in {save_path}")


def plot_high_stress_regions(predictions: dict, data: dict, save_path: str) -> None:
    """Scatter plot of predicted vs true stress restricted to high-stress regions (>50% max)."""
    tau_true = data["tau_data"].cpu().numpy() if torch.is_tensor(data["tau_data"]) else np.asarray(data["tau_data"])
    tau_pred = np.column_stack([_to_np(predictions[k]) for k in ("tau_xx", "tau_xy", "tau_yy")])

    mag_true = np.linalg.norm(tau_true, axis=1)
    mask = mag_true > 0.5 * mag_true.max()
    if not mask.any():
        print("    -> [SKIPPED] Nessun punto supera il 50% dello stress massimo per il plot locale.")
        return

    x_np, y_np = _to_np(data["coords"][:, 0])[mask], _to_np(data["coords"][:, 1])[mask]
    t_true_m, t_pred_m = tau_true[mask], tau_pred[mask]

    fig, axs = plt.subplots(3, 3, figsize=(18, 12))
    for i, fn in enumerate(("tau_xx", "tau_xy", "tau_yy")):
        ex, pr = t_true_m[:, i], t_pred_m[:, i]
        ratio = np.zeros_like(ex)
        valid = np.abs(ex) > 1e-5
        ratio[valid] = pr[valid] / ex[valid]

        panels = [
            (ex, f"{fn} True (High Stress)", "plasma", None, None, ""),
            (pr, f"{fn} Pred (High Stress)", "plasma", None, None, ""),
            (ratio, f"{fn} Pred/True Ratio", "bwr", -1.0, 3.0, "Ratio"),
        ]
        for col, (arr, title, cm, cmin, cmax, cbl) in enumerate(panels):
            sc = axs[i, col].scatter(x_np, y_np, c=arr, cmap=cm, vmin=cmin, vmax=cmax, s=5)
            axs[i, col].set_title(title)
            axs[i, col].set_aspect("equal")
            plt.colorbar(sc, ax=axs[i, col], label=cbl)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"    -> High-stress scatter salvato in {save_path}")
