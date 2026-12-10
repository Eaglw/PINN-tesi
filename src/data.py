from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Optional

import numpy as np
import torch

from src.config import Config

# Analytical 4-Roll Mill geometry [m]
ROLL_RADIUS = 0.005
ROLL_CENTERS = {
    "Roll1": (0.010, 0.010),
    "Roll2": (-0.010, 0.010),
    "Roll3": (-0.010, -0.010),
    "Roll4": (0.010, -0.010),
}
BOUNDARY_TOL = 1e-6


@dataclass
class SpatialScaler:
    """Domain-agnostic coordinate normalizer with exact chain-rule derivative factors."""

    x_min: float
    x_max: float
    y_min: float
    y_max: float
    offset_x: float
    offset_y: float
    scale_x: float
    scale_y: float
    center_coords: bool = False

    @classmethod
    def from_bounds(
        cls, x_min: float, x_max: float, y_min: float, y_max: float, center_coords: bool = False
    ) -> "SpatialScaler":
        if center_coords:
            ox = 0.5 * (x_min + x_max)
            oy = 0.5 * (y_min + y_max)
            sx = 0.5 * max(x_max - x_min, 1e-9)
            sy = 0.5 * max(y_max - y_min, 1e-9)
        else:
            ox, oy = x_min, y_min
            h_raw = max(y_max - y_min, 1e-9)
            sx = sy = h_raw
        return cls(
            x_min=float(x_min),
            x_max=float(x_max),
            y_min=float(y_min),
            y_max=float(y_max),
            offset_x=float(ox),
            offset_y=float(oy),
            scale_x=float(sx),
            scale_y=float(sy),
            center_coords=center_coords,
        )

    def transform_np(self, x_raw: np.ndarray, y_raw: np.ndarray) -> np.ndarray:
        x_hat = (x_raw - self.offset_x) / self.scale_x
        y_hat = (y_raw - self.offset_y) / self.scale_y
        return np.column_stack([x_hat, y_hat])

    def grad_scale(self, H_ref: float) -> list[float]:
        return [H_ref / self.scale_x, H_ref / self.scale_y]

    def to_dict(self) -> dict:
        return {
            "center_coords": self.center_coords,
            "x_min": self.x_min,
            "x_max": self.x_max,
            "y_min": self.y_min,
            "y_max": self.y_max,
            "offset": [self.offset_x, self.offset_y],
            "scale": [self.scale_x, self.scale_y],
        }


def assert_fp64_integrity(model, physics, data=None) -> None:
    """Verify every floating-point parameter, buffer, and data tensor is float64."""
    for owner_name, owner in (("model", model), ("physics", physics)):
        for name, p in owner.named_parameters():
            if p.is_floating_point():
                assert p.dtype == torch.float64, (
                    f"[FP64 GUARD] Parametro {owner_name} '{name}' ha dtype {p.dtype}, atteso torch.float64"
                )
        for name, b in owner.named_buffers():
            if b.is_floating_point():
                assert b.dtype == torch.float64, (
                    f"[FP64 GUARD] Buffer {owner_name} '{name}' ha dtype {b.dtype}, atteso torch.float64"
                )

    def _assert_dict_fp64(d, prefix="data"):
        for k, v in d.items():
            if isinstance(v, torch.Tensor) and v.is_floating_point():
                assert v.dtype == torch.float64, (
                    f"[FP64 GUARD] Tensore '{prefix}.{k}' ha dtype {v.dtype}, atteso torch.float64"
                )
            elif isinstance(v, dict):
                _assert_dict_fp64(v, prefix=f"{prefix}.{k}")

    if data is not None:
        _assert_dict_fp64(data)


def _cast_float_tensors_in_dict(d: dict, to_double: bool) -> None:
    """Recursively cast only floating-point tensors (never integer index tensors)."""
    for key, value in d.items():
        if isinstance(value, torch.Tensor) and value.is_floating_point():
            d[key] = value.double() if to_double else value.float()
        elif isinstance(value, dict):
            _cast_float_tensors_in_dict(value, to_double=to_double)


def convert_to_fp64(model, physics, data=None) -> None:
    """Convert model, physics, and floating-point data tensors to FP64."""
    if isinstance(model, dict) and data is not None:
        data, model, physics = model, physics, data
    if data is not None:
        _cast_float_tensors_in_dict(data, to_double=True)
    model.double()
    physics.double()
    assert_fp64_integrity(model, physics, data)


def convert_to_fp32(model, physics, data=None) -> None:
    """Convert model, physics, and floating-point data tensors to FP32."""
    if data is not None:
        _cast_float_tensors_in_dict(data, to_double=False)
    model.float()
    physics.float()


def weighted_mse(pred: torch.Tensor, target: torch.Tensor, var: float) -> torch.Tensor:
    """Normalized MSE weighted by target field variance."""
    return torch.mean(((pred - target) ** 2) / var)


def build_dataset_tag(lam, mu_p, mu_s, alpha=0.0, eps=0.0, mesh="125k") -> str:
    """Build canonical dataset tag: L{lam}-P{mu_p}-S{mu_s}-A{alpha}-E{eps}_M{mesh}."""
    return f"L{lam:g}-P{mu_p:g}-S{mu_s:g}-A{alpha:g}-E{eps:g}_M{mesh}"


def parse_dataset_metadata(path_or_filename) -> dict:
    """Strictly extract rheological parameters and mesh tag from dataset name/tag."""
    name = Path(path_or_filename).name
    pattern = (
        r"^(?:4_roll_mill_)?L([0-9.]+)-P([0-9.]+)-S([0-9.]+)"
        r"-A([0-9.]+)-E([0-9.]+)(?:-([a-zA-Z0-9]+))?[_-]M([0-9a-zA-Z]+)(?:\.csv)?$"
    )
    m = re.match(pattern, name)
    if not m:
        raise ValueError(
            f"[STRICT DATASET ERROR] Il nome file o tag '{name}' non rispetta la convenzione obbligatoria:\n"
            f"  Formato atteso: 4_roll_mill_L{{lambda}}-P{{eta_p}}-S{{eta_s}}-A{{alpha}}-E{{eps}}_M{{mesh}}.csv\n"
            f"  Esempio valido: 4_roll_mill_L0.05-P0.5-S0.5-A0-E0_M125k.csv"
        )
    model_tag = m.group(6)
    meta = {
        "lam_true": float(m.group(1)),
        "mu_p_true": float(m.group(2)),
        "mu_s_true": float(m.group(3)),
        "alpha_true": float(m.group(4)),
        "eps_true": float(m.group(5)),
        "mesh_tag": m.group(7),
    }
    if model_tag:
        meta["model_tag"] = model_tag
        if model_tag.lower() in ("eptt", "exp", "exponential"):
            meta["ptt_form"] = "exp"
    return meta


def resolve_dataset_path(directory, param_tag: str) -> Path:
    """Strictly resolve dataset CSV matching param_tag (no silent fallback)."""
    dir_path = Path(directory)
    if (dir_path / "Datasets").is_dir():
        dir_path = dir_path / "Datasets"
    elif (dir_path / "Dataset").is_dir():
        dir_path = dir_path / "Dataset"

    expected_file = dir_path / f"4_roll_mill_{param_tag}.csv"
    if expected_file.exists():
        return expected_file

    alt_tag = param_tag.replace("_M", "-M") if "_M" in param_tag else param_tag.replace("-M", "_M")
    alt_file = dir_path / f"4_roll_mill_{alt_tag}.csv"
    if alt_file.exists():
        return alt_file

    sep = "_M" if "_M" in param_tag else "-M"
    base_prefix, mesh_part = param_tag.split(sep, 1)
    for cand in dir_path.glob(f"*{base_prefix}*{mesh_part}*.csv"):
        if cand.is_file():
            return cand

    existing_csvs = sorted(dir_path.glob("*.csv"))
    file_list_str = "\n".join(f"    - {f.name}" for f in existing_csvs) if existing_csvs else "    (nessun file .csv)"
    raise FileNotFoundError(
        f"\n[STRICT DATASET ERROR] Dataset COMSOL non trovato: '{expected_file}'\n"
        f"  PARAM_TAG richiesto: '{param_tag}'\n"
        f"  Directory: '{dir_path.resolve()}'\n"
        f"  File .csv disponibili:\n{file_list_str}"
    )


def _sample_interior_points(
    x_raw: np.ndarray,
    y_raw: np.ndarray,
    boundary_groups: dict,
    cfg: Config,
) -> tuple[Optional[np.ndarray], Optional[dict]]:
    """Sample interior points with optional ROI box split (e.g. 85% inside, 15% outside)."""
    if cfg.roi_box is None and cfg.n_interior_samples is None:
        return None, None

    n_total_mesh = len(x_raw)
    is_boundary = np.zeros(n_total_mesh, dtype=bool)
    for name, gd in boundary_groups.items():
        if name != "PressurePoint":
            is_boundary[gd["indices"].cpu().numpy()] = True

    rng = np.random.default_rng(cfg.seed)
    interior_mask = ~is_boundary

    if cfg.roi_box is None:
        idx_int = np.flatnonzero(interior_mask)
        n_pick = min(len(idx_int), int(cfg.n_interior_samples))
        chosen = np.sort(rng.choice(idx_int, size=n_pick, replace=False))
        info = {
            "roi_box": None,
            "roi_fraction": None,
            "n_in": n_pick,
            "n_out": 0,
            "n_total": n_pick,
            "n_boundary": int(is_boundary.sum()),
        }
        return chosen, info

    rx0, rx1, ry0, ry1 = cfg.roi_box
    frac = float(cfg.roi_fraction)
    if not (0.0 < frac < 1.0):
        raise ValueError(f"roi_fraction deve essere in (0, 1), ricevuto: {frac}")

    in_mask = interior_mask & (x_raw >= rx0) & (x_raw <= rx1) & (y_raw >= ry0) & (y_raw <= ry1)
    out_mask = interior_mask & (~in_mask)
    idx_in = np.flatnonzero(in_mask)
    idx_out = np.flatnonzero(out_mask)

    if len(idx_in) == 0 or len(idx_out) == 0:
        raise ValueError(
            f"ROI box {cfg.roi_box} non valida: punti interni={len(idx_in)}, esterni={len(idx_out)}"
        )

    if cfg.n_interior_samples is not None:
        n_target = int(cfg.n_interior_samples)
        n_in = min(len(idx_in), int(round(n_target * frac)))
        n_out = min(len(idx_out), n_target - n_in)
    else:
        max_total = min(int(len(idx_in) / frac), int(len(idx_out) / (1.0 - frac)))
        n_in = min(len(idx_in), int(round(max_total * frac)))
        n_out = min(len(idx_out), max_total - n_in)

    chosen_in = rng.choice(idx_in, size=n_in, replace=False)
    chosen_out = rng.choice(idx_out, size=n_out, replace=False)
    chosen = np.sort(np.concatenate([chosen_in, chosen_out]))
    info = {
        "roi_box": [rx0, rx1, ry0, ry1],
        "roi_fraction": frac,
        "n_in": int(n_in),
        "n_out": int(n_out),
        "n_total": int(len(chosen)),
        "n_boundary": int(is_boundary.sum()),
    }
    print(
        f"  [ROI Sampling] Box={info['roi_box']} | Interno: {n_in} ({100.0 * n_in / len(chosen):.1f}%) | "
        f"Esterno: {n_out} ({100.0 * n_out / len(chosen):.1f}%) | Totale interni: {len(chosen)} (+ {info['n_boundary']} boundary)"
    )
    return chosen, info


def load_data(
    cfg: Optional[Config] = None,
    filepath=None,
    use_fp64: bool = False,
    eta_0: Optional[float] = None,
    device: Optional[torch.device] = None,
) -> dict:
    """Load COMSOL CSV, nondimensionalize, extract boundary groups, and build tensors."""
    cfg = cfg or Config()
    target_path = Path(filepath) if filepath is not None else cfg.dataset_path
    if target_path is None:
        raise ValueError("DATASET_PATH non specificato! Fornire un percorso valido al dataset (.csv).")

    target_device = device if device is not None else cfg.device
    eta_0_val = float(eta_0 if eta_0 is not None else cfg.eta_0)
    pt_dtype = torch.float64 if use_fp64 else torch.float32

    print("=" * 60)
    print(f"Caricamento dataset COMSOL: {target_path}")

    data_np = np.loadtxt(str(target_path), dtype=np.float64, delimiter=",", comments="%")
    assert data_np.shape[1] >= 8, f"Attese almeno 8 colonne, trovate {data_np.shape[1]}"
    N = data_np.shape[0]

    x_raw, y_raw = data_np[:, 0], data_np[:, 1]
    u_raw, v_raw = data_np[:, 2], data_np[:, 3]
    p_raw = data_np[:, 4]
    txx_raw, txy_raw, tyy_raw = data_np[:, 5], data_np[:, 6], data_np[:, 7]

    y_min, y_max = float(y_raw.min()), float(y_raw.max())
    x_min, x_max = float(x_raw.min()), float(x_raw.max())
    H = 0.005  # Raggio dei rulli come lunghezza caratteristica [m]
    U_ref = max(float(np.max(np.sqrt(u_raw**2 + v_raw**2))), 1e-9)
    p_ref = eta_0_val * U_ref / H
    tau_ref = eta_0_val * U_ref / H

    scaler = SpatialScaler.from_bounds(x_min, x_max, y_min, y_max, center_coords=cfg.center_coords)
    H_coord = scaler.scale_y
    coords_np = scaler.transform_np(x_raw, y_raw)

    fields_nd = {
        "u": u_raw / U_ref,
        "v": v_raw / U_ref,
        "p": p_raw / p_ref,
        "tau_xx": txx_raw / tau_ref,
        "tau_xy": txy_raw / tau_ref,
        "tau_yy": tyy_raw / tau_ref,
    }

    coords = torch.tensor(coords_np, dtype=pt_dtype, device=target_device)
    tensors = {
        name: torch.tensor(arr, dtype=pt_dtype, device=target_device).reshape(-1, 1)
        for name, arr in fields_nd.items()
    }

    if cfg.blind_scaling:
        p_scale = 1.0
        s_xx = s_xy = s_yy = 1.0
    else:
        p_scale = max(float(np.abs(fields_nd["p"]).max()), 1e-6)
        s_xx = max(float(np.abs(fields_nd["tau_xx"]).max()), 1e-6)
        s_xy = max(float(np.abs(fields_nd["tau_xy"]).max()), 1e-6)
        s_yy = max(float(np.abs(fields_nd["tau_yy"]).max()), 1e-6)

    tau_scale_vec = torch.tensor([s_xx, s_xy, s_yy], dtype=pt_dtype, device=target_device).reshape(1, 3)
    tau_scale = max(s_xx, s_xy, s_yy)

    var_weights = {
        name: max(t.var().item(), cfg.variance_eps) for name, t in tensors.items()
    }

    print(f"  Punti totali: {N}")
    print(f"  H={H:.6e}, H_coord={H_coord:.6e}, U_ref={U_ref:.6e}, p_ref={p_ref:.6e}, tau_ref={tau_ref:.6e}")
    print(
        f"  eta_0={eta_0_val:.4f}, Re_0={cfg.rho * U_ref * H / eta_0_val:.4f}, "
        f"Wi_true={cfg.lam_true * U_ref / H:.4f}"
    )
    print(f"  [Output Scaling] p_scale={p_scale:.4f}, tau_scale_vec=[{s_xx:.4f}, {s_xy:.4f}, {s_yy:.4f}]")

    boundary_groups = _extract_boundary_groups(
        coords=coords,
        x_raw=x_raw,
        y_raw=y_raw,
        fields=tensors,
        pt_dtype=pt_dtype,
        device=target_device,
    )

    uv_data = torch.cat([tensors["u"], tensors["v"]], dim=1)
    sample_idx, sampling_info = _sample_interior_points(x_raw, y_raw, boundary_groups, cfg)
    if sample_idx is not None:
        idx_t = torch.tensor(sample_idx, dtype=torch.long, device=target_device)
        train_coords = coords[idx_t]
        train_uv_data = uv_data[idx_t]
    else:
        train_coords = coords
        train_uv_data = uv_data

    x_anchor = None
    p_ref_anchor = None
    if "PressurePoint" in boundary_groups:
        x_anchor = boundary_groups["PressurePoint"]["xy"][0:1]
        if "p" in boundary_groups["PressurePoint"]["fields"]:
            p_ref_anchor = boundary_groups["PressurePoint"]["fields"]["p"][0:1]
            print(f"  [Ancoraggio Pressione] x_anchor={x_anchor.cpu().numpy().tolist()}, p_ref={p_ref_anchor.item():.4f}")

    print("=" * 60)

    return {
        "coords": coords,
        "train_coords": train_coords,
        "train_uv_data": train_uv_data,
        "sampling_info": sampling_info,
        **tensors,
        "uv_data": uv_data,
        "tau_data": torch.cat([tensors["tau_xx"], tensors["tau_xy"], tensors["tau_yy"]], dim=1),
        "var_weights": var_weights,
        "boundary_groups": boundary_groups,
        "U_ref": U_ref,
        "H": H,
        "H_coord": H_coord,
        "spatial_scaler": scaler,
        "eta_0": eta_0_val,
        "p_ref": p_ref_anchor if p_ref_anchor is not None else torch.zeros((1, 1), dtype=pt_dtype, device=target_device),
        "p_ref_dim": p_ref,
        "tau_ref": tau_ref,
        "p_scale": p_scale,
        "tau_scale": tau_scale,
        "tau_scale_vec": tau_scale_vec,
        "x_anchor": x_anchor,
    }


def _extract_boundary_groups(
    coords: torch.Tensor,
    x_raw: np.ndarray,
    y_raw: np.ndarray,
    fields: dict[str, torch.Tensor],
    pt_dtype: torch.dtype = torch.float32,
    device: Optional[torch.device] = None,
    tol: float = BOUNDARY_TOL,
) -> dict:
    """Identify Walls, Roll1..4, and PressurePoint analytically from raw physical coordinates."""
    target_device = device if device is not None else coords.device
    x_min, x_max = float(x_raw.min()), float(x_raw.max())
    y_min, y_max = float(y_raw.min()), float(y_raw.max())

    masks = {
        "Walls": (
            (np.abs(x_raw - x_min) <= tol)
            | (np.abs(x_raw - x_max) <= tol)
            | (np.abs(y_raw - y_min) <= tol)
            | (np.abs(y_raw - y_max) <= tol)
        )
    }
    for rname, (cx, cy) in ROLL_CENTERS.items():
        masks[rname] = np.abs(np.hypot(x_raw - cx, y_raw - cy) - ROLL_RADIUS) <= tol

    boundary_groups = {}
    for label, mask in masks.items():
        global_idx = np.flatnonzero(mask)
        if len(global_idx) == 0:
            continue
        idx_t = torch.tensor(global_idx, dtype=torch.long, device=target_device)
        boundary_groups[label] = {
            "indices": idx_t,
            "xy": coords[idx_t].to(device=target_device, dtype=pt_dtype),
            "fields": {k: v[idx_t].to(device=target_device, dtype=pt_dtype) for k, v in fields.items()},
        }
        print(f"  Boundary '{label}': {len(global_idx)} nodi identificati (analitico)")

    if boundary_groups:
        first_name = next(iter(boundary_groups))
        fg = boundary_groups[first_name]
        boundary_groups["PressurePoint"] = {
            "indices": fg["indices"][0:1],
            "xy": fg["xy"][0:1],
            "fields": {k: v[0:1] for k, v in fg["fields"].items()},
        }
        print(f"  [INFO] Creato 'PressurePoint' automatico usando 1 nodo da '{first_name}'.")
    else:
        idx0 = torch.tensor([0], dtype=torch.long, device=target_device)
        boundary_groups["PressurePoint"] = {
            "indices": idx0,
            "xy": coords[idx0].to(device=target_device, dtype=pt_dtype),
            "fields": {k: v[idx0].to(device=target_device, dtype=pt_dtype) for k, v in fields.items()},
        }
        print("  [INFO] Creato 'PressurePoint' automatico sul nodo 0.")

    return boundary_groups
