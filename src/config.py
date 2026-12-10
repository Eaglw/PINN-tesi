from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn


def resolve_device(spec: str = "auto") -> torch.device:
    """Resolve 'auto', 'cpu', 'cuda[:idx]', or 'mps' cleanly."""
    key = (spec or "auto").strip().lower()
    if key == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if key == "cpu":
        return torch.device("cpu")
    if key.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"Requested device '{spec}', but CUDA is not available.")
        return torch.device(key)
    if key == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("Requested device 'mps', but MPS is not available.")
        return torch.device("mps")
    return torch.device(spec)


@dataclass
class Config:
    """Centralized configuration for 4-Roll Mill PINN training and evaluation."""

    # Runtime & hardware
    device_spec: str = "auto"
    seed: int = 123
    profile: str = "default"
    launch_tb: bool = True
    debug_mode: bool = False

    # Problem mode
    inverse_problem: bool = True
    staged_training: bool = True

    # Physical ground truth & dataset
    lam_true: float = 0.7
    mu_p_true: float = 0.5
    mu_s_true: float = 0.5
    alpha_true: float = 0.35
    eps_true: float = 0.0
    rho: float = 1000.0
    eta_0: float = 2.0
    ptt_form: str = "linear"
    mesh_tag: str = "12k"
    dataset_path: Optional[Path] = None

    # Inverse parameter initialization
    guess_factor: float = 0.80
    guess_alpha: float = 0.25
    guess_eps: float = 0.25
    guess_lam_override: Optional[float] = None
    guess_mu_p_override: Optional[float] = None
    guess_mu_s_override: Optional[float] = None
    train_alpha: bool = True
    train_eps: bool = True
    use_mu_tot_param: bool = True

    # Neural architecture
    hidden_layers: list[int] = field(default_factory=lambda: [128] * 8)
    activation: type[nn.Module] = nn.SiLU

    # Optimization budget
    adam_epochs_phase1: int = 40000
    use_lbfgs_phase1: bool = True
    lbfgs_iters_phase1: int = 10000
    adam_epochs_phase2: int = 0
    use_lbfgs_phase2: bool = False
    lbfgs_iters_phase2: int = 0
    warmup_unlock_epoch: int = 0
    warmup_phase2_epochs: int = 5000

    # Optimizer hyperparameters
    base_lr: float = 2.5e-3
    eta_min: float = 2.5e-6
    adam_eps: float = 1e-8
    adam_eps_phys: float = 1e-15
    param_lr_factor: float = 1.0
    grad_clip_norm: float = 5.0
    param_clip_norm: float = 1.0

    # Chunking
    default_cpu_chunk: int = 5000
    chunk_size: Optional[int] = None

    # Boundary conditions & loss weights
    use_roll_stress_bc: bool = True
    w_roll_stress: float = 1.0
    w_data_1: float = 1.0
    w_bc_1: float = 5.0
    w_constitutive: float = 1.0
    w_data_2: float = 20.0
    w_bc_2: float = 5.0
    w_momentum: float = 1.0
    w_drift: float = 0.0
    variance_eps: float = 1e-4

    # Checkpoints
    resume_checkpoint: Optional[Path] = None
    transfer_ckpt_path: Optional[str] = None

    # Optional Phase-B numerical improvements (off by default for 1:1 parity with main)
    center_coords: bool = False
    lbfgs_step_iters: int = 1
    blind_scaling: bool = False

    # Interior ROI sampling (default: box spanning the 4 roller centers, 85% inside / 15% outside)
    roi_box: Optional[tuple[float, float, float, float]] = (-0.010, 0.010, -0.010, 0.010)
    roi_fraction: float = 0.85
    n_interior_samples: Optional[int] = None

    @property
    def device(self) -> torch.device:
        return resolve_device(self.device_spec)

    @property
    def mu_tot_true(self) -> float:
        return self.mu_s_true + self.mu_p_true

    @property
    def beta_true(self) -> float:
        return self.mu_s_true / self.mu_tot_true if self.mu_tot_true > 0 else 0.0

    @property
    def guess_lam(self) -> float:
        if self.guess_lam_override is not None:
            return self.guess_lam_override
        return self.lam_true * self.guess_factor

    @property
    def guess_mu_p(self) -> float:
        if self.guess_mu_p_override is not None:
            return self.guess_mu_p_override
        return self.mu_p_true * self.guess_factor

    @property
    def guess_mu_s(self) -> float:
        if self.guess_mu_s_override is not None:
            return self.guess_mu_s_override
        return self.mu_s_true * self.guess_factor

    @property
    def guess_mu_tot(self) -> float:
        return self.guess_mu_s + self.guess_mu_p

    @property
    def guess_beta(self) -> float:
        tot = self.guess_mu_tot
        return self.guess_mu_s / tot if tot > 0 else 0.0

    @property
    def param_tag(self) -> str:
        return (
            f"L{self.lam_true:g}-P{self.mu_p_true:g}-S{self.mu_s_true:g}"
            f"-A{self.alpha_true:g}-E{self.eps_true:g}_M{self.mesh_tag}"
        )


def setup_environment(cfg: Config) -> torch.device:
    """Configure PyTorch dtype, determinism, and CPU/CUDA flags safely."""
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    torch.set_default_dtype(torch.float32)

    device = cfg.device
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False

    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)
    return device
