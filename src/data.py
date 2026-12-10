from __future__ import annotations

from pathlib import Path
import re
from typing import Optional

import numpy as np
import torch

from src.config import Config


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


def _knn_query(ref_pts_np: np.ndarray, query_pts_np: np.ndarray, k: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Nearest-neighbor lookup via scipy cKDTree with chunked PyTorch fallback."""
    try:
        from scipy.spatial import cKDTree

        return cKDTree(ref_pts_np).query(query_pts_np, k=k)
    except ImportError:
        ref_t = torch.from_numpy(np.asarray(ref_pts_np, dtype=np.float64))
        qry_t = torch.from_numpy(np.asarray(query_pts_np, dtype=np.float64))
        dists_chunks, idx_chunks = [], []
        chunk = 1024
        for i in range(0, qry_t.shape[0], chunk):
            dmat = torch.cdist(qry_t[i : i + chunk], ref_t)
            vals, inds = torch.topk(dmat, k=k, dim=1, largest=False)
            dists_chunks.append(vals)
            idx_chunks.append(inds)
        dists = torch.cat(dists_chunks, dim=0).numpy()
        inds = torch.cat(idx_chunks, dim=0).numpy()
        if k == 1:
            return dists[:, 0], inds[:, 0]
        return dists, inds


def load_data(
    cfg: Optional[Config] = None,
    filepath=None,
    use_fp64: bool = False,
    eta_0: Optional[float] = None,
    device: Optional[torch.device] = None,
) -> dict:
    """Load COMSOL CSV, nondimensionalize, extract boundary groups, and build tensors."""
    cfg = cfg or Config.from_builtins()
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

    y_min, y_max = y_raw.min(), y_raw.max()
    x_min, _ = x_raw.min(), x_raw.max()
    H_coord_raw = max(y_max - y_min, 1e-9)
    H = 0.005  # Raggio dei rulli come lunghezza caratteristica [m]
    U_ref = max(float(np.max(np.sqrt(u_raw**2 + v_raw**2))), 1e-9)
    p_ref = eta_0_val * U_ref / H
    tau_ref = eta_0_val * U_ref / H

    if cfg.center_coords:
        x_nd = 2.0 * (x_raw - x_min) / H_coord_raw - 1.0
        y_nd = 2.0 * (y_raw - y_min) / H_coord_raw - 1.0
        H_coord = H_coord_raw / 2.0
    else:
        x_nd = (x_raw - x_min) / H_coord_raw
        y_nd = (y_raw - y_min) / H_coord_raw
        H_coord = H_coord_raw

    fields_nd = {
        "u": u_raw / U_ref,
        "v": v_raw / U_ref,
        "p": p_raw / p_ref,
        "tau_xx": txx_raw / tau_ref,
        "tau_xy": txy_raw / tau_ref,
        "tau_yy": tyy_raw / tau_ref,
    }

    coords = torch.tensor(np.column_stack([x_nd, y_nd]), dtype=pt_dtype, device=target_device)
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
        H_coord_raw=H_coord_raw,
        fields=tensors,
        pt_dtype=pt_dtype,
        device=target_device,
        dataset_path=target_path,
        center_coords=cfg.center_coords,
    )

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
        **tensors,
        "uv_data": torch.cat([tensors["u"], tensors["v"]], dim=1),
        "tau_data": torch.cat([tensors["tau_xx"], tensors["tau_xy"], tensors["tau_yy"]], dim=1),
        "var_weights": var_weights,
        "boundary_groups": boundary_groups,
        "U_ref": U_ref,
        "H": H,
        "H_coord": H_coord,
        "eta_0": eta_0_val,
        "p_ref": p_ref_anchor if p_ref_anchor is not None else torch.zeros((1, 1), dtype=pt_dtype, device=target_device),
        "p_ref_dim": p_ref,
        "tau_ref": tau_ref,
        "p_scale": p_scale,
        "tau_scale": tau_scale,
        "tau_scale_vec": tau_scale_vec,
        "x_anchor": x_anchor,
    }


def _resolve_mphtxt_path(ds_path: Path) -> str:
    """Find matching COMSOL .mphtxt geometry file for the dataset."""
    try:
        mesh_tag = parse_dataset_metadata(ds_path).get("mesh_tag")
    except Exception:
        mesh_tag = None

    candidates = []
    if mesh_tag:
        candidates.extend([
            ds_path.parent / "Geom" / f"4_roll_mill_geom_{mesh_tag}.mphtxt",
            ds_path.parent.parent / "Geom" / f"4_roll_mill_geom_{mesh_tag}.mphtxt",
            ds_path.parent / f"4_roll_mill_geom_{mesh_tag}.mphtxt",
        ])
    candidates.extend([
        ds_path.parent / "Geom" / "4_roll_mill_geom_125k.mphtxt",
        ds_path.parent.parent / "Geom" / "4_roll_mill_geom_125k.mphtxt",
        ds_path.parent / "4_roll_mill_geom.mphtxt",
        ds_path.parent.parent / "4_roll_mill_geom.mphtxt",
        ds_path.with_suffix(".mphtxt"),
    ])

    for cand in candidates:
        if cand.is_file():
            return str(cand)

    raise FileNotFoundError(
        f"\n[STRICT MESH ERROR] File mesh .mphtxt non trovato per {ds_path} (mesh_tag: {mesh_tag})\n"
        f"  Percorsi verificati:\n" + "\n".join(f"    - {c}" for c in candidates)
    )


def _extract_boundary_groups(
    coords: torch.Tensor,
    H_coord_raw: float,
    fields: dict[str, torch.Tensor],
    pt_dtype: torch.dtype = torch.float32,
    device: Optional[torch.device] = None,
    dataset_path: Optional[Path] = None,
    center_coords: bool = False,
) -> dict:
    """Parse COMSOL .mphtxt mesh topology to extract boundary groups and outward normals."""
    target_device = device if device is not None else coords.device
    ds_path = Path(dataset_path) if dataset_path is not None else Path("Datasets/4roll/Datasets/4_roll_mill.csv")
    mphtxt_path = _resolve_mphtxt_path(ds_path)

    with open(mphtxt_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f]

    def find_section(keyword: str) -> int:
        for i, line in enumerate(lines):
            if keyword in line:
                return i
        return -1

    def parse_elements(start_keyword: str):
        start_idx = find_section(start_keyword)
        if start_idx == -1:
            return [], []
        num_elems, elem_idx, entity_idx = 0, -1, -1
        for i in range(start_idx, len(lines)):
            if "# number of elements" in lines[i]:
                num_elems = int(lines[i].split("#")[0].strip())
            elif "# Elements" in lines[i]:
                elem_idx = i + 1
            elif "# Geometric entity indices" in lines[i]:
                entity_idx = i + 1
                break
        elements = [[int(p) for p in lines[elem_idx + i].split()[:3]] for i in range(num_elems)] if elem_idx != -1 else []
        entities = [int(lines[entity_idx + i].strip()) for i in range(num_elems)] if entity_idx != -1 else []
        return elements, entities

    v_start = find_section("# Mesh vertex coordinates") + 1
    num_vertices = int(lines[find_section("# number of mesh vertices")].split("#")[0].strip())
    vertices_raw = np.array([[float(x) for x in lines[v_start + i].split()] for i in range(num_vertices)])

    edg_elements, edg_entity_indices = parse_elements("edg")
    tri_elements, _ = parse_elements("tri")

    selections = {}
    for idx, line in enumerate(lines):
        if "Selection # class" in line:
            label = lines[idx + 2].split("#")[0].strip().split()[-1]
            num_ent = int(lines[idx + 5].split("#")[0].strip())
            ent_start = idx + 7
            selections[label] = [int(lines[i]) for i in range(ent_start, ent_start + num_ent)]

    if not selections:
        selections = {
            "Walls": [0, 1, 2, 3],
            "Roll1": [14, 15, 18, 19],
            "Roll2": [6, 7, 10, 11],
            "Roll3": [4, 5, 8, 9],
            "Roll4": [12, 13, 16, 17],
        }

    node_to_tri: dict[int, list[int]] = {}
    for t_idx, tri in enumerate(tri_elements):
        for nid in tri:
            node_to_tri.setdefault(nid, []).append(t_idx)

    edge_to_nodes: dict[int, set[int]] = {}
    for edg, eid in zip(edg_elements, edg_entity_indices):
        edge_to_nodes.setdefault(eid, set()).update(edg[:2])

    coords_np = coords.detach().cpu().numpy()
    x_min_mesh, y_min_mesh = vertices_raw[:, 0].min(), vertices_raw[:, 1].min()
    vx_nd = (vertices_raw[:, 0] - x_min_mesh) / H_coord_raw
    vy_nd = (vertices_raw[:, 1] - y_min_mesh) / H_coord_raw
    if center_coords:
        vx_nd = 2.0 * vx_nd - 1.0
        vy_nd = 2.0 * vy_nd - 1.0
    vertices_nd = np.column_stack([vx_nd, vy_nd])

    dists_nearest, _ = _knn_query(coords_np, coords_np, k=2)
    tol_match = max(float(np.median(dists_nearest[:, 1])) * 0.5, 1e-6)

    boundary_groups = {}
    for label, entities in selections.items():
        sel_nodes = sorted({nid for eid in entities if eid in edge_to_nodes for nid in edge_to_nodes[eid]})
        if not sel_nodes:
            continue

        group_normals = np.zeros((num_vertices, 2))
        eset = set(entities)
        for edg, eid in zip(edg_elements, edg_entity_indices):
            if eid not in eset:
                continue
            ga, gb = edg[0], edg[1]
            common_tris = set(node_to_tri.get(ga, [])).intersection(node_to_tri.get(gb, []))
            if not common_tris:
                continue
            tri = tri_elements[next(iter(common_tris))]
            opp = [nid for nid in tri if nid not in (ga, gb)]
            if not opp:
                continue
            pa, pb, po = vertices_raw[ga], vertices_raw[gb], vertices_raw[opp[0]]
            tangent = pb - pa
            length = np.linalg.norm(tangent)
            if length > 0:
                t_unit = tangent / length
                n_cand = np.array([t_unit[1], -t_unit[0]])
                if np.dot(n_cand, po - 0.5 * (pa + pb)) > 0:
                    n_cand = -n_cand
                group_normals[ga] += n_cand
                group_normals[gb] += n_cand

        sel_arr = np.asarray(sel_nodes, dtype=np.int64)
        dists, cidxs = _knn_query(coords_np, vertices_nd[sel_arr], k=1)
        valid_mask = dists < tol_match
        if np.any(valid_mask):
            valid_nids = sel_arr[valid_mask]
            global_idx = cidxs[valid_mask].tolist()
            raw_norms = group_normals[valid_nids]
            mags = np.linalg.norm(raw_norms, axis=1, keepdims=True)
            safe_norms = np.where(mags > 1e-9, raw_norms / np.maximum(mags, 1e-12), raw_norms)

            boundary_groups[label] = {
                "indices": torch.tensor(global_idx, dtype=torch.long, device=target_device),
                "xy": coords[global_idx].to(device=target_device, dtype=pt_dtype),
                "norm": torch.tensor(safe_norms, dtype=pt_dtype, device=target_device),
                "fields": {k: v[global_idx].to(device=target_device, dtype=pt_dtype) for k, v in fields.items()},
            }
            print(f"  Boundary '{label}': {len(global_idx)} nodi identificati")

    if not any("pressure" in k.lower() for k in boundary_groups):
        print("\n  [WARNING] Nessun gruppo 'PressurePoint' trovato nei boundary groups.")
        if boundary_groups:
            first_name = next(iter(boundary_groups))
            fg = boundary_groups[first_name]
            boundary_groups["PressurePoint"] = {
                "indices": fg["indices"][0:1],
                "xy": fg["xy"][0:1],
                "norm": fg["norm"][0:1],
                "fields": {k: v[0:1] for k, v in fg["fields"].items()},
            }
            print(f"  [INFO] Creato 'PressurePoint' automatico usando 1 nodo da '{first_name}'.")

    return boundary_groups
