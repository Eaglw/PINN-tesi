from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil

import matplotlib

matplotlib.use("Agg")
import torch

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    SummaryWriter = None

from src.config import Config, setup_environment
from src.data import load_data, parse_dataset_metadata, resolve_dataset_path
from src.debug import debug_physics_magnitudes, test_random_points
from src.io_utils import launch_tensorboard_server, print_stdout_to_file, save_run_config, update_inverse_benchmarks_database
from src.physics import Physics, compute_l2_errors, evaluate_final_losses
from src.plotting import generate_all_diagnostics
from src.train import CombinedModel, init_weights_xavier, initialize_last_layer_zero, train

BASE_DIR = Path(__file__).resolve().parent


def _format_iters(n: int) -> str:
    if n == 0:
        return "0"
    if n % 1000 == 0:
        return f"{n // 1000}k"
    return f"{n / 1000:.1f}k"


def build_arg_parser(default_profile: str = "default") -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="PINN 4-Roll Mill Viscoelastic Solver")
    p.add_argument("--profile", choices=("default", "mauri"), default=default_profile)
    p.add_argument("--device", default="auto", help="Target device: auto, cpu, cuda, cuda:0, mps")
    p.add_argument("--dataset", default=None, help="Dataset tag or filename matching L-P-S-A-E_M convention")
    p.add_argument("--mesh", default=None)
    p.add_argument("--lam", type=float, default=None)
    p.add_argument("--mu-p", type=float, default=None)
    p.add_argument("--mu-s", type=float, default=None)
    p.add_argument("--alpha", type=float, default=None)
    p.add_argument("--eps", type=float, default=None)
    p.add_argument("--ptt-form", default=None)
    p.add_argument("--adam1", type=int, default=None)
    p.add_argument("--lbfgs1", type=int, default=None)
    p.add_argument("--adam2", type=int, default=None)
    p.add_argument("--lbfgs2", type=int, default=None)
    p.add_argument("--no-lbfgs1", action="store_true")
    p.add_argument("--use-lbfgs2", action="store_true")
    p.add_argument("--warmup", type=int, default=None)
    p.add_argument("--warmup2", type=int, default=None)
    p.add_argument("--transfer", "--transfer-ckpt", dest="transfer", default=None)
    p.add_argument("--resume", default=None)
    p.add_argument("--chunk-size", type=int, default=None)
    p.add_argument("--smoke-test", action="store_true", help="2-iter smoke test covering Phase 1 & Phase 2")
    p.add_argument("--no-tb", action="store_true", help="Do not launch TensorBoard web server")
    p.add_argument("--debug", action="store_true")
    p.add_argument("--center-coords", action="store_true", help="Center coordinates in [-1, 1] instead of [0, 1]")
    p.add_argument("--lbfgs-block", type=int, default=1, help="Iterations per L-BFGS step block (default 1)")
    p.add_argument("--blind-scale", action="store_true", help="Disable COMSOL-max output scaling")
    p.add_argument("--roi-box", type=float, nargs=4, metavar=("X0", "X1", "Y0", "Y1"), default=None, help="Inner ROI rectangle in physical meters (default: roller centers -0.01 0.01 -0.01 0.01)")
    p.add_argument("--no-roi", action="store_true", help="Disable ROI sampling and train on all mesh points")
    p.add_argument("--roi-fraction", type=float, default=0.85, help="Fraction of interior points sampled inside roi-box (default 0.85)")
    p.add_argument("--n-points", type=int, default=None, help="Optional total interior points to sample")
    return p


def parse_config(argv=None, default_profile: str = "default") -> Config:
    args = build_arg_parser(default_profile=default_profile).parse_args(argv)
    cfg = Config(profile=args.profile, device_spec=args.device)

    if cfg.profile == "mauri":
        cfg.mesh_tag = "52k"
        cfg.warmup_phase2_epochs = 0
        cfg.w_drift = 0.1

    if args.dataset is not None:
        meta = parse_dataset_metadata(args.dataset)
        cfg.lam_true = meta["lam_true"]
        cfg.mu_p_true = meta["mu_p_true"]
        cfg.mu_s_true = meta["mu_s_true"]
        cfg.alpha_true = meta["alpha_true"]
        cfg.eps_true = meta["eps_true"]
        cfg.mesh_tag = meta["mesh_tag"]
        if "ptt_form" in meta:
            cfg.ptt_form = meta["ptt_form"]

    for attr, val in (
        ("mesh_tag", args.mesh),
        ("lam_true", args.lam),
        ("mu_p_true", args.mu_p),
        ("mu_s_true", args.mu_s),
        ("alpha_true", args.alpha),
        ("eps_true", args.eps),
        ("ptt_form", args.ptt_form.lower() if args.ptt_form else None),
        ("warmup_unlock_epoch", args.warmup),
        ("warmup_phase2_epochs", args.warmup2),
        ("transfer_ckpt_path", args.transfer),
        ("chunk_size", args.chunk_size),
    ):
        if val is not None:
            setattr(cfg, attr, val)

    if args.transfer is not None:
        cfg.adam_epochs_phase1 = 20000
        cfg.lbfgs_iters_phase1 = 5000
    if args.adam1 is not None:
        cfg.adam_epochs_phase1 = args.adam1
    if args.lbfgs1 is not None:
        cfg.lbfgs_iters_phase1 = args.lbfgs1
    if args.no_lbfgs1:
        cfg.use_lbfgs_phase1 = False
        cfg.lbfgs_iters_phase1 = 0
    if args.adam2 is not None:
        cfg.adam_epochs_phase2 = args.adam2
    if args.lbfgs2 is not None:
        cfg.lbfgs_iters_phase2 = args.lbfgs2
    if args.use_lbfgs2 or (args.lbfgs2 is not None and args.lbfgs2 > 0):
        cfg.use_lbfgs_phase2 = True

    if args.smoke_test:
        cfg.adam_epochs_phase1 = 2
        cfg.use_lbfgs_phase1 = True
        cfg.lbfgs_iters_phase1 = 2
        cfg.adam_epochs_phase2 = 2
        cfg.use_lbfgs_phase2 = True
        cfg.lbfgs_iters_phase2 = 2
        cfg.launch_tb = False

    if args.no_tb:
        cfg.launch_tb = False
    if args.debug:
        cfg.debug_mode = True
    if args.resume is not None:
        cfg.resume_checkpoint = Path(args.resume)
    cfg.center_coords = args.center_coords
    cfg.lbfgs_step_iters = max(1, args.lbfgs_block)
    cfg.blind_scaling = args.blind_scale
    if args.no_roi:
        cfg.roi_box = None
    elif args.roi_box is not None:
        cfg.roi_box = tuple(args.roi_box)
    cfg.roi_fraction = args.roi_fraction
    cfg.n_interior_samples = args.n_points

    if args.dataset is not None and Path(args.dataset).is_file():
        cfg.dataset_path = Path(args.dataset)
    else:
        cfg.dataset_path = resolve_dataset_path(BASE_DIR / "Datasets" / "4roll" / "Datasets", cfg.param_tag)

    return cfg


def _build_output_dir(cfg: Config) -> Path:
    if cfg.resume_checkpoint is not None and cfg.resume_checkpoint.exists():
        return cfg.resume_checkpoint.parent

    tl_prefix = "TL_" if cfg.transfer_ckpt_path is not None else ""
    if cfg.profile == "mauri":
        budget_tag = (
            f"{tl_prefix}Ph1_{_format_iters(cfg.adam_epochs_phase1)}+{_format_iters(cfg.lbfgs_iters_phase1)}"
            f"_Ph2_{_format_iters(cfg.adam_epochs_phase2)}+{_format_iters(cfg.lbfgs_iters_phase2)}"
        )
    elif cfg.adam_epochs_phase2 > 0 or cfg.use_lbfgs_phase2:
        budget_tag = (
            f"Ph2_{_format_iters(cfg.adam_epochs_phase2)}+{_format_iters(cfg.lbfgs_iters_phase2)}"
            f"_Warmup{_format_iters(cfg.warmup_phase2_epochs)}"
        )
    else:
        budget_tag = f"{tl_prefix}Ph1_{_format_iters(cfg.adam_epochs_phase1)}+{_format_iters(cfg.lbfgs_iters_phase1)}"

    if cfg.warmup_unlock_epoch > 0:
        budget_tag += f"_Warmup{_format_iters(cfg.warmup_unlock_epoch)}"

    mode_tag = "INV" if cfg.inverse_problem else "DIR"
    model_tag = "[ePTT]" if cfg.ptt_form in ("exp", "exponential", "eptt") else ""
    prof_tag = "[mauri]" if cfg.profile == "mauri" else ""
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M")
    out_dir = BASE_DIR / "output" / f"[{ts}][{mode_tag}][{cfg.param_tag}]{model_tag}[{budget_tag}]{prof_tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def _load_transfer_weights(model, physics, cfg: Config, device: torch.device) -> None:
    p = Path(cfg.transfer_ckpt_path)
    for cand in (p, BASE_DIR / p, BASE_DIR / "output" / p):
        if cand.exists():
            p = cand
            break
    if not p.exists():
        matches = list((BASE_DIR / "output" / "checkpoints").rglob(p.name))
        if matches:
            p = matches[0]
    if not p.exists():
        raise FileNotFoundError(f"[Transfer Learning] Checkpoint donatore non trovato: {cfg.transfer_ckpt_path}")

    print(f"\n[Transfer Learning] Caricamento pesi pre-addestrati da:\n  {p}")
    chk = torch.load(str(p), map_location=device)
    model_dict = model.state_dict()
    src_state = chk.get("model_state_dict", chk.get("model_state", {}))
    pretrained = {k: v for k, v in src_state.items() if k in model_dict and v.shape == model_dict[k].shape}
    model.load_state_dict(pretrained, strict=False)
    print(f"[Transfer Learning] Caricati {len(pretrained)}/{len(model_dict)} tensori; parametri fisici ai valori di Guess:")
    print(f"  - lam={physics.lam.item():.4f} | mu_p={physics.mu_p.item():.4f} | alpha={physics.alpha.item():.4f} | eps={physics.eps.item():.4f}")


def _save_metrics_and_archive(cfg: Config, params: dict, final_losses: dict, errors: dict, data: dict, output_dir: Path) -> None:
    err_lam_pct = 100.0 * (params["lam"] - cfg.lam_true) / (cfg.lam_true + 1e-12)
    err_mup_pct = 100.0 * (params["mu_p"] - cfg.mu_p_true) / (cfg.mu_p_true + 1e-12)
    err_alpha_pct = 100.0 * (params["alpha"] - cfg.alpha_true) / (cfg.alpha_true + 1e-12) if cfg.alpha_true > 0.0 else None
    err_eps_pct = 100.0 * (params["eps"] - cfg.eps_true) / (cfg.eps_true + 1e-12) if cfg.eps_true > 0.0 else None
    avg_l2_uv = 0.5 * (errors.get("u", 0.0) + errors.get("v", 0.0))
    avg_l2_diag = 0.5 * (errors.get("tau_xx", 0.0) + errors.get("tau_yy", 0.0))
    n_pts = int(len(data.get("coords", [])))

    summary = {
        "mesh_tag": cfg.mesh_tag,
        "param_tag": cfg.param_tag,
        "n_points": n_pts,
        "lambda_estimated": float(params["lam"]),
        "lambda_true": float(cfg.lam_true),
        "lambda_error_pct": float(err_lam_pct),
        "mu_p_estimated": float(params["mu_p"]),
        "mu_p_true": float(cfg.mu_p_true),
        "mu_p_error_pct": float(err_mup_pct),
        "alpha_estimated": float(params["alpha"]),
        "alpha_true": float(cfg.alpha_true),
        "alpha_error_pct": float(err_alpha_pct) if err_alpha_pct is not None else None,
        "eps_estimated": float(params["eps"]),
        "eps_true": float(cfg.eps_true),
        "eps_error_pct": float(err_eps_pct) if err_eps_pct is not None else None,
        "l2_u": float(errors.get("u", 0.0)),
        "l2_v": float(errors.get("v", 0.0)),
        "l2_uv_mean": float(avg_l2_uv),
        "l2_tau_xx": float(errors.get("tau_xx", 0.0)),
        "l2_tau_xy": float(errors.get("tau_xy", 0.0)),
        "l2_tau_yy": float(errors.get("tau_yy", 0.0)),
        "l2_tau_diag_mean": float(avg_l2_diag),
        "final_loss_total": float(final_losses.get("total_loss", 0.0)),
        "final_loss_data": float(final_losses.get("data_loss", 0.0)),
        "final_loss_bc": float(final_losses.get("bc_loss", 0.0)),
        "final_loss_pde": float(final_losses.get("pde_loss", 0.0)),
    }
    summary_path = output_dir / "metrics_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    update_inverse_benchmarks_database()

    print(f"\n{'=' * 75}\n  >>> BENCHMARK METRICS SUMMARY [{cfg.mesh_tag}] <<<\n{'=' * 75}")
    print(f"  Mesh:               {cfg.mesh_tag} ({n_pts:,} nodi)")
    print(f"  Final Loss Totale:  {summary['final_loss_total']:.6e}")
    print(f"  Errore L2 (u, v):   {avg_l2_uv * 100:.4f}% (u: {errors.get('u', 0.0) * 100:.4f}%, v: {errors.get('v', 0.0) * 100:.4f}%)")
    print(f"  Errore L2 tau_xy:   {errors.get('tau_xy', 0.0) * 100:.4f}%")
    print(f"  Errore L2 tau_diag: {avg_l2_diag * 100:.4f}% (xx: {errors.get('tau_xx', 0.0) * 100:.4f}%, yy: {errors.get('tau_yy', 0.0) * 100:.4f}%)")
    print(f"  Parametro lambda:   {params['lam']:.6f} s   [True: {cfg.lam_true:.4f} s | Err: {err_lam_pct:+.2f}%]")
    print(f"  Parametro mu_p:     {params['mu_p']:.6f} Pa·s [True: {cfg.mu_p_true:.4f} Pa·s | Err: {err_mup_pct:+.2f}%]")
    if err_alpha_pct is not None:
        print(f"  Parametro alpha:    {params['alpha']:.6f}     [True: {cfg.alpha_true:.4f} | Err: {err_alpha_pct:+.2f}%]")
    if err_eps_pct is not None:
        print(f"  Parametro eps:      {params['eps']:.6f}     [True: {cfg.eps_true:.4f} | Err: {err_eps_pct:+.2f}%]")
    print(f"  [JSON Salvato]: {summary_path}\n{'=' * 75}\n")

    f1_ckpt = output_dir / "checkpoint_lbfgs_phase1.pth"
    if f1_ckpt.exists():
        subfolder = "giesekus" if cfg.alpha_true > 0 else ("ptt" if cfg.eps_true > 0 else "oldroyd")
        err_tau_xy_pct = errors.get("tau_xy", 0.0) * 100.0
        err_uv_pct = avg_l2_uv * 100.0
        if abs(err_lam_pct) <= 10.5 and abs(err_mup_pct) <= 10.5 and err_tau_xy_pct <= 8.0 and err_uv_pct <= 5.0:
            tl_prefix = "TL_" if cfg.transfer_ckpt_path is not None else ""
            f1_tag = f"{tl_prefix}Ph1_{_format_iters(cfg.adam_epochs_phase1)}+{_format_iters(cfg.lbfgs_iters_phase1)}"
            dest_dir = BASE_DIR / "output" / "checkpoints" / subfolder
            dest_dir.mkdir(parents=True, exist_ok=True)
            f1_dest = dest_dir / f"checkpoint_inverso_fase1_{cfg.param_tag}_{f1_tag}.pth"
            shutil.copy2(f1_ckpt, f1_dest)
            cfg_json = output_dir / "config.json"
            if cfg_json.exists():
                shutil.copy2(cfg_json, f1_dest.with_suffix(".json"))
            print(f"[Quality Gate: SUPERATO] Checkpoint archiviato in:\n  -> {f1_dest}")
        else:
            print(
                f"[Quality Gate: NON SUPERATO] |Err lam|={abs(err_lam_pct):.2f}%, |Err mu_p|={abs(err_mup_pct):.2f}%, "
                f"Err tau_xy={err_tau_xy_pct:.2f}%, Err uv={err_uv_pct:.2f}%"
            )


def main(argv=None, default_profile: str = "default") -> None:
    cfg = parse_config(argv, default_profile=default_profile)
    device = setup_environment(cfg)
    output_dir = _build_output_dir(cfg)

    with print_stdout_to_file(output_dir / "train_log.txt"):
        print(f"Profile: {cfg.profile} | Device: {device} | Dtype: {torch.get_default_dtype()}")
        print(f"Dataset: {cfg.dataset_path}\nOutput:  {output_dir}\n{'=' * 60}")

        data = load_data(cfg)
        save_run_config(cfg, data, output_dir / "config.json")
        model = CombinedModel(
            p_scale=data["p_scale"],
            tau_scale=data["tau_scale_vec"],
            x_anchor=data.get("x_anchor"),
            p_ref=data.get("p_ref", 0.0),
            cfg=cfg,
        ).to(device)
        for submodel in (model.model_psi, model.model_p, model.model_tau):
            submodel.apply(lambda m: init_weights_xavier(m, activation_name=cfg.activation))
        initialize_last_layer_zero(model.model_p)
        initialize_last_layer_zero(model.model_tau)

        physics = Physics(
            U_ref=data["U_ref"],
            H_ref=data["H"],
            H_coord=data["H_coord"],
            var_weights=data["var_weights"],
            inverse_mode=cfg.inverse_problem,
            tau_scale=data["tau_scale_vec"],
            p_scale=data["p_scale"],
            cfg=cfg,
            spatial_scaler=data.get("spatial_scaler"),
        ).to(device)

        if cfg.transfer_ckpt_path is not None:
            _load_transfer_weights(model, physics, cfg, device)

        total_params = sum(p.numel() for p in model.parameters())
        print(f"\nModello: {total_params:,} parametri | Budget F1: {cfg.adam_epochs_phase1} Adam + {cfg.lbfgs_iters_phase1} L-BFGS")
        if cfg.adam_epochs_phase2 > 0 or cfg.use_lbfgs_phase2:
            print(f"Budget F2: {cfg.adam_epochs_phase2} Adam + {cfg.lbfgs_iters_phase2} L-BFGS")

        if cfg.launch_tb:
            launch_tensorboard_server(output_dir.parent)
        tb_writer = None
        if SummaryWriter is not None:
            tb_dir = output_dir / "tb_logs"
            tb_dir.mkdir(parents=True, exist_ok=True)
            tb_writer = SummaryWriter(log_dir=str(tb_dir))

        history = train(
            model,
            physics,
            data,
            cfg=cfg,
            resume_checkpoint=cfg.resume_checkpoint,
            save_dir=output_dir,
            tb_writer=tb_writer,
        )
        if tb_writer is not None:
            tb_writer.close()

        params = physics.log_params()
        print(f"\n{'=' * 60}\nRISULTATI FINALI PARAMETRI FISICI\n{'=' * 60}")
        for label, key, true_v in (
            ("mu_p  [Pa·s]", "mu_p", cfg.mu_p_true),
            ("mu_s  [Pa·s]", "mu_s", cfg.mu_s_true),
            ("mu_tot[Pa·s]", "mu_tot", cfg.mu_tot_true),
            ("beta        ", "beta", cfg.beta_true),
            ("lam   [s]   ", "lam", cfg.lam_true),
            ("eps   (PTT) ", "eps", cfg.eps_true),
            ("alpha (Gies)", "alpha", cfg.alpha_true),
        ):
            print(f"  {label}: {params[key]:.6f}  (true: {true_v:.6f})")

        final_losses = evaluate_final_losses(model, physics, data, cfg=cfg)
        errors = compute_l2_errors(model, physics, data)
        print("\nL2 Relative Errors:")
        for fn, err in errors.items():
            print(f"  {fn:>14s}: {err:.6f} ({err * 100:.2f}%)")

        history.plot_losses(str(output_dir / "loss_history.png"))
        history.plot_params(str(output_dir / "params_evolution.png"), cfg=cfg)
        history.plot_l2_errors(str(output_dir / "l2_errors_history.png"))
        generate_all_diagnostics(model, physics, data, str(output_dir))

        if cfg.debug_mode:
            test_random_points(model, physics, data, num_points=10)
            debug_physics_magnitudes(model, physics, data, num_points=2000)

        _save_metrics_and_archive(cfg, params, final_losses, errors, data, output_dir)
        print(f"\n[OK] Esecuzione terminata. Output in: {output_dir}")


if __name__ == "__main__":
    main()
