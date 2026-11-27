# Postprocessing and Evaluation

## Overview
The standalone post-processing protocol (`postprocess_run.py`) provides an autonomous and resilient mechanism for evaluating completed or interrupted Physics-Informed Neural Network (PINN) experiments. It decoupling post-training diagnostic analysis, parameter reporting, field visualization, and metric aggregation from the main training execution loop.

## Technical Implementation & Architecture

### 1. State Restoration & Dynamic Resolution
The post-processing framework loads PyTorch checkpoint binaries (`.pth`) saved during or at the conclusion of training stages (such as Phase 1 L-BFGS or Phase 2 L-BFGS).
- **State Dict Ingestion**: Restores model parameters (`model_state_dict`), physical model states (`physics_state_dict`), and historical loss/parameter trajectories (`history_state_dict`).
- **Auto-Detection Strategy**: 
  - **Checkpoint**: When launched without arguments, it scans `output_4rollmill/`, selects the directory with the latest modification timestamp (`st_mtime`), and selects the optimal available checkpoint file in order of priority (`checkpoint_lbfgs_phase2.pth`, `checkpoint.pth`, etc.).
  - **Dataset Resolution**: Auto-deduces the matching dataset `.csv` from `COMSOL/` by matching the run folder name (or accepts an explicit dataset path via positional arg or `--dataset-path`).

> [!WARNING] Current Codebase Limitations of `postprocess_run.py`
> `final_roll/postprocess_run.py` has not yet been fully synchronized with the latest `L-P-S-A-E_M` and Phase 2 reforms (`tau_scale_vec`, `x_anchor`/`p_ref` hard anchor, dynamic `MU_S_TRUE`/`MU_P_TRUE`/`LAM_TRUE` parsing): it still uses hardcoded fallback truth constants (`0.1/0.9/1.0`), scalar `tau_scale`, and `strict=True` loading, which can raise mismatches on recent checkpoints unless updated.
- **Terminal Summary Output**: Prominently prints the exact checkpoint and dataset path used prior to evaluation:

```text
======================================================================
 POST-PROCESSING E VALUTAZIONE RUN
======================================================================
 Cartella Run : output_4rollmill/...
 CHECKPOINT   : output_4rollmill/.../checkpoint_lbfgs_phase2.pth
 DATASET      : COMSOL/4_roll_mill_lambda1.csv
======================================================================
```

### 2. Resilient Environment & Constant Safe-Guarding (`src/train.py` & `postprocess_run.py`)
To prevent runtime crashes during plot generation (such as `NameError` due to missing `builtins` or uninitialized global constants), `SimpleHistory.plot_params()` (`final_roll/src/train.py`) safely fetches ground truth reference values ($\eta_s, \eta_p, \lambda, \epsilon, \alpha, \beta$) via dynamic module injection and fallbacks (while `postprocess_run.py` injects global constants via `inject_global_constants()`):

$$\beta = \frac{\eta_s}{\eta_s + \eta_p}$$

```python
mod_globals = globals()
mu_s_true = getattr(builtins, "MU_S_TRUE", mod_globals.get("MU_S_TRUE", 0.1))
mu_p_true = getattr(builtins, "MU_P_TRUE", mod_globals.get("MU_P_TRUE", 0.9))
tot_visc = mu_s_true + mu_p_true
default_beta = mu_s_true / tot_visc if tot_visc > 0 else 0.1
beta_true = getattr(builtins, "BETA_TRUE", mod_globals.get("BETA_TRUE", default_beta))
```

### 3. Metric Aggregation & Diagnostic Outputs
The evaluation protocol reuses core functions from `src/physics.py` and `src/utils.py`:
- **Physical Parameters Log**: Displays learned values versus ground truth for inverse problems.
- **Detailed Loss Breakdown**: Evaluates PDE residual losses, boundary condition losses, and data losses via `evaluate_final_losses`.
- **L2 Relative Errors**: Computes relative $L_2$ errors for velocity $(u, v)$, pressure $p$, and extra-stress tensor components $(\tau_{xx}, \tau_{xy}, \tau_{yy})$ via `compute_l2_errors`.
- **Plot Generation**:
  - `loss_history.png`: PDE, BC, data, and total loss evolution (saved both in the run root and in `postprocess_plots/`).
  - `params_evolution.png`: Convergence of physical parameters over epochs/iterations (saved both in the run root and in `postprocess_plots/`).
  - `l2_errors_history.png`: Global relative $L_2$ error histories across fields (saved both in the run root and in `postprocess_plots/`).
  - `generate_all_diagnostics` (`src/utils.py`): generates `global_fields.png` (2D contour plots, absolute, masked relative, and range-scaled error maps) and `high_stress.png` (high-stress scatter diagnostics) inside `postprocess_plots/`.

## CLI Usage

```powershell
# Auto-detect latest run in output_4rollmill/ and process:
.\venv\Scripts\python final_roll/postprocess_run.py

# Process a specific run directory (optional 2nd positional arg or --dataset-path for CSV):
.\venv\Scripts\python final_roll/postprocess_run.py <run_dir> [<dataset_csv>]

# Process a specific checkpoint and dataset via flags:
.\venv\Scripts\python final_roll/postprocess_run.py --checkpoint <path_to_ckpt.pth> --dataset-path <path_to_csv>
```

## References & Back-links
- [[Viscoelastic_Metrics]]
- [[Loss_History_Tracking]]
- [[Viscoelastic_Training]]
- [[Staged_Training_Procedure]]
- [[ViscoelasticNet]]
