from __future__ import annotations

import builtins
from contextlib import contextmanager
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
from typing import Callable, Optional

import torch


@contextmanager
def print_stdout_to_file(log_path: Optional[Path]):
    """Mirror stdout prints to a log file cleanly for the active run."""
    if log_path is None:
        yield
        return

    orig_print = builtins.print
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def _tee_print(*args, **kwargs):
        orig_print(*args, **kwargs)
        sep = kwargs.get("sep", " ")
        end = kwargs.get("end", "\n")
        text = sep.join(map(str, args)) + end
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(text)

    builtins.print = _tee_print
    try:
        yield
    finally:
        builtins.print = orig_print


def get_optimal_chunk_size(
    phase: int = 1,
    safety_factor: float = 0.80,
    default_cpu_chunk: int = 5000,
    min_chunk: int = 1000,
    max_chunk: int = 200000,
    model: Optional[torch.nn.Module] = None,
    test_closure: Optional[Callable[[int], None]] = None,
    device: Optional[torch.device] = None,
    explicit_chunk: Optional[int] = None,
) -> int:
    """Select an optimal chunk size for the active device (CPU shortcut or CUDA probe)."""
    if explicit_chunk is not None:
        return max(1, int(explicit_chunk))

    if device is None and model is not None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = None
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device.type != "cuda":
        print(f"  [Chunk Check] Device {device.type.upper()}: uso chunk size {default_cpu_chunk}")
        return default_cpu_chunk

    try:
        _, total_vram = torch.cuda.mem_get_info(device)
        target_vram = total_vram * safety_factor

        if model is not None and test_closure is not None:
            print(
                f"  [VRAM Check Fase {phase}] VRAM Totale: {total_vram / 1024**3:.1f} GB | "
                f"Target ({safety_factor * 100:.1f}%): {target_vram / 1024**3:.2f} GB"
            )
            c, best_chunk = min_chunk, min_chunk
            steps_to_try = [5000, 2000, 1000]
            step_idx = 0

            while c <= max_chunk and step_idx < len(steps_to_try):
                model.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                exceeded, res = False, 0
                try:
                    test_closure(c)
                    res = torch.cuda.memory_reserved(device)
                except RuntimeError as e:
                    if "out of memory" in str(e).lower():
                        exceeded = True
                    else:
                        raise
                if res > target_vram:
                    exceeded = True

                if exceeded:
                    if c == min_chunk:
                        print(f"  [VRAM Check Fase {phase}] OOM sfiorato al min_chunk ({min_chunk}).")
                        break
                    step_idx += 1
                    if step_idx < len(steps_to_try):
                        c = best_chunk + steps_to_try[step_idx]
                        continue
                    break
                best_chunk = c
                print(f"  [VRAM Check] Testato c={c} -> Reserved: {res / 1024**3:.2f} GB")
                c += steps_to_try[step_idx]

            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            print(f"  [VRAM Check Fase {phase}] Chunk ottimale sicuro: {best_chunk}")
            return best_chunk

        bytes_per_point = {1: 245000, 2: 490000}.get(phase, 1500000)
        optimal_chunk = max(min_chunk, min(int(target_vram / bytes_per_point), max_chunk))
        print(f"  [VRAM Check Fase {phase}] (Statico) Chunk: {optimal_chunk}")
        return optimal_chunk
    except Exception as e:
        print(f"  [WARNING] Probe VRAM fallito ({e}). Uso fallback: {default_cpu_chunk}")
        return default_cpu_chunk


def launch_tensorboard_server(log_dir: Path | str) -> None:
    """Start TensorBoard on port 6006 if free and open the browser."""
    import webbrowser

    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind(("127.0.0.1", 6006))
        port_free = True
    except OSError:
        port_free = False
    finally:
        s.close()

    if port_free:
        print("\n[TensorBoard] Avvio del server TensorBoard in corso...")
        venv_bin = Path(sys.executable).parent
        tb_exe = next(
            (cand for cand in (venv_bin / "tensorboard", venv_bin / "tensorboard.exe") if cand.exists()),
            None,
        )
        cmd = [str(tb_exe) if tb_exe else "tensorboard", "--logdir", str(log_dir), "--port", "6006"]
        try:
            subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            time.sleep(2)
            print("[TensorBoard] Server avviato sulla porta 6006.")
        except Exception as e:
            print(f"[TensorBoard] Avviso: impossibile avviare il server ({e}).")
            return
    else:
        print("\n[TensorBoard] Server già attivo o porta 6006 occupata. Utilizzo istanza esistente.")

    print("[TensorBoard] Apertura del browser su http://localhost:6006 ...")
    webbrowser.open("http://localhost:6006")


def _get_git_metadata() -> dict:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL).strip())
        return {"commit": commit, "branch": branch, "dirty": dirty}
    except Exception:
        return {"commit": "unknown", "branch": "unknown", "dirty": None}


def save_run_config(cfg, data: dict, dest_path: Path) -> dict:
    """Save complete run metadata (git commit, seed, epochs, domain bounds, weights, physics) to JSON."""
    scaler = data.get("spatial_scaler")
    meta = {
        "git": _get_git_metadata(),
        "profile": cfg.profile,
        "device": str(cfg.device),
        "seed": cfg.seed,
        "dataset_path": str(cfg.dataset_path) if cfg.dataset_path else None,
        "param_tag": cfg.param_tag,
        "inverse_problem": cfg.inverse_problem,
        "staged_training": cfg.staged_training,
        "architecture": {"hidden_layers": cfg.hidden_layers, "activation": cfg.activation.__name__},
        "epochs": {
            "adam_phase1": cfg.adam_epochs_phase1,
            "use_lbfgs_phase1": cfg.use_lbfgs_phase1,
            "lbfgs_iters_phase1": cfg.lbfgs_iters_phase1,
            "adam_phase2": cfg.adam_epochs_phase2,
            "use_lbfgs_phase2": cfg.use_lbfgs_phase2,
            "lbfgs_iters_phase2": cfg.lbfgs_iters_phase2,
            "warmup_unlock_epoch": cfg.warmup_unlock_epoch,
            "warmup_phase2_epochs": cfg.warmup_phase2_epochs,
            "lbfgs_step_iters": cfg.lbfgs_step_iters,
        },
        "domain_bounds": scaler.to_dict() if scaler is not None else {"H_coord": data.get("H_coord")},
        "sampling": data.get("sampling_info"),
        "reference_scales": {
            "H": data.get("H"),
            "U_ref": data.get("U_ref"),
            "p_scale": data.get("p_scale"),
            "eta_0": cfg.eta_0,
        },
        "loss_weights": {
            "w_data_1": cfg.w_data_1,
            "w_bc_1": cfg.w_bc_1,
            "w_constitutive": cfg.w_constitutive,
            "w_data_2": cfg.w_data_2,
            "w_bc_2": cfg.w_bc_2,
            "w_momentum": cfg.w_momentum,
            "w_drift": cfg.w_drift,
            "use_roll_stress_bc": cfg.use_roll_stress_bc,
            "w_roll_stress": cfg.w_roll_stress,
            "variance_eps": cfg.variance_eps,
        },
        "physical_params": {
            "lam_true": cfg.lam_true,
            "mu_p_true": cfg.mu_p_true,
            "mu_s_true": cfg.mu_s_true,
            "alpha_true": cfg.alpha_true,
            "eps_true": cfg.eps_true,
            "rho": cfg.rho,
            "ptt_form": cfg.ptt_form,
            "guess_factor": cfg.guess_factor,
            "guess_lam": cfg.guess_lam,
            "guess_mu_p": cfg.guess_mu_p,
            "guess_mu_s": cfg.guess_mu_s,
            "guess_alpha": cfg.guess_alpha,
            "guess_eps": cfg.guess_eps,
        },
    }
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    dest_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def update_inverse_benchmarks_database() -> None:
    """Refresh output/inverse_runs.csv and output/inverse_runs.md."""
    try:
        root_dir = Path(__file__).resolve().parent.parent
        if str(root_dir) not in sys.path:
            sys.path.insert(0, str(root_dir))
        import sync_inverse_runs

        sync_inverse_runs.export_database()
    except Exception as e:
        print(f"[Warning] Impossibile aggiornare inverse_runs.csv automaticamente: {e}")
