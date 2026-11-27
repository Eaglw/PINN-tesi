# System: Viscoelastic Training Experiment

## Overview
This document serves as the technical, architectural, and operational specification for the Viscoelastic PINN solver applied to the Four-Roll Mill geometry (`final_roll/train_4roll_main.py`, `final_roll/train_4roll_main_mauri.py`, `final_roll/train_direct_kaggle.py`, and `final_roll/src/`). It covers the unified inverse identification of **Oldroyd-B, Giesekus, Linear PTT, and Exponential PTT (`ePTT`)** constitutive models, as well as the optional Phase 2 hydrodynamic reconstruction and monolithic direct mode.

---

## Neural Network Architecture

The solver decouples physical fields using three independent FCN heads inside `CombinedModel` (`final_roll/src/train.py`):

### 1. Sub-Network Definitions
- **Topology**: All three networks are constant-width **FCNs** with `HIDDEN_LAYERS = [128] * 8` (8 hidden layers $\times$ 128 neurons) and `nn.SiLU` activations ([[FCN]], [[Activation_Functions]]).
- **Stream Function (`model_psi`, $2 \to 1$)**: Takes normalized coordinates $(x, y) \in [0, 1]^2$ and predicts scalar $\psi$. Dimensionless velocity components are computed via exact automatic differentiation with the double length-scale factor $H_{\text{coord}} / H_{\text{ref}}$:
  $$u^* = \frac{\partial \psi^*}{\partial y^*}, \qquad v^* = -\frac{\partial \psi^*}{\partial x^*}$$
  This satisfies $\nabla^* \cdot \mathbf{u}^* \equiv 0$ analytically by construction.
- **Pressure (`model_p`, $2 \to 1$)**: Predicts scalar pressure with **algebraic hard anchoring** inside `CombinedModel.pressure(x)` (`hard_anchor=True`):
  $$p^*(\mathbf{x}) = p_{\text{scale}} \left( p_{\text{raw}}(\mathbf{x}) - p_{\text{raw}}(\mathbf{x}_0) \right) + p_{\text{ref}}^*$$
  guaranteeing $p^*(\mathbf{x}_0) \equiv p_{\text{ref}}^*$ identically (see [[Pressure_Point_Anchoring]]).
- **Polymeric Stress (`model_tau`, $2 \to 3$)**: Predicts $(\tau_{xx}^*, \tau_{xy}^*, \tau_{yy}^*)$ scaled by per-component vector buffer `tau_scale_vec = [s_xx, s_xy, s_yy]` (shape `(1, 3)`).

### 2. Initialization, Numerical Hygiene & Parameterization
- **Zero Initialization**: Final linear layers of `model_p` and `model_tau` are zero-initialized (`initialize_last_layer_zero()`).
- **TF32 Disabled**: `torch.backends.cuda.matmul.allow_tf32 = False` and `torch.backends.cudnn.allow_tf32 = False` in both FP32 and FP64 to prevent 10-bit Tensor Core mantissa truncation noise.
- **Fixed Reference Scale (`ETA_0`)**: `eta_0` is a **constant non-trainable buffer** (`ETA_0 = 2.0` in inverse mains, `1.0` in `train_direct_kaggle.py`). There is no dynamic EMA update of $\eta_0$ in `final_roll/`.
- **Physical Parameterization (`final_roll/src/physics.py`)**:
  - Linear parameters ($\lambda, \mu_p, \mu_s$) use unconstrained log-space:
    $$\lambda = \lambda_{\text{guess}} e^{r_\lambda}, \qquad \mu_p = \mu_{p,\text{guess}} e^{r_p}, \qquad \mu_s = \mu_{s,\text{guess}} e^{r_s}$$
    initialized at **`GUESS_FACTOR = 0.80`** of ground truth (`GUESS_LAM = LAM_TRUE * 0.80`, etc.).
  - Nonlinear constitutive parameters use **blind `0.25` initial guesses**:
    $$\alpha = 0.5 \cdot \sigma(r_\alpha) \in [0, 0.5], \qquad \varepsilon = \operatorname{softplus}(r_\varepsilon) \ge 0$$
  - PTT formulation toggle: `--ptt-form linear` (default) or `--ptt-form exp` (`ePTT`).

---

## Staged Training Orchestration (`final_roll/`)

In `train_4roll_main.py` and `train_4roll_main_mauri.py`, training follows a decoupled 2-phase architecture (`STAGED_TRAINING = True`; coupled Phase 3 is **deprecated**). **By default in current production runs, Phase 1 is active and Phase 2 is OFF (`ADAM_EPOCHS_PHASE2 = 0`, `USE_LBFGS_PHASE2 = False`)**, because $\mu_s$ is structurally non-identifiable from kinematics/stress alone ([[Solvent_Viscosity_Non_Identifiability]]).

```mermaid
graph TD
    A["Phase 1 (Active Default): Kinematics & Rheology<br>Adam FP32: 40k (20k TL) + L-BFGS FP64: 10k (5k TL)<br>Active: psi, tau, r_lambda, r_p, r_alpha, r_eps | Frozen: p, r_s<br>Loss: Data(u,v) + BC(u,v,tau_roll) + Constitutive<br>eta_0 = 2.0 Pa s fixed"] --> B["Phase 2 (Optional / Default OFF 0+0): Hydrodynamics & Pressure<br>Active: p (BASE_LR), psi (0.1*BASE_LR) | Frozen: tau, lam, mu_p, alpha, eps<br>Loss: Data(u,v) + BC(u,v) + Momentum + Optional Drift<br>Hard Pressure Anchor | Optional _raw_mu_s_phase2"]
    B --> C["Post-Training Evaluation<br>L2 errors (6 fields), metrics_summary.json,<br>sync_inverse_runs.py -> inverse_runs.csv/md"]
```

### Phase 1: Kinematics & Rheology (Default Active)
- **Active**: `model_psi`, `model_tau`, $r_\lambda, r_p, r_\alpha, r_\varepsilon$ (`model_p` and $r_s$ frozen).
- **Budget**:
  - **From scratch (default)**: `40,000` Adam epochs (FP32) + `10,000` L-BFGS steps (FP64, `history_size=300`, `strong_wolfe`).
  - **Transfer Learning (`--transfer-ckpt`)**: `20,000` Adam epochs + `5,000` L-BFGS steps (loading validated Phase 1 donor checkpoints from `final_roll/checkpoints/{oldroyd,giesekus,ptt}/`).
- **Active Loss** (`w_mom = 0.0`):
  $$\mathcal{L}_{\text{Phase 1}} = W_{\text{DATA},1} \mathcal{L}_{\text{data}}(u, v) + W_{\text{BC},1} \mathcal{L}_{\text{BC}}(u, v, \boldsymbol{\tau}_{\text{roll}}) + W_{\text{CONST}} \mathcal{L}_{\text{constitutive}}$$
  with default weights `W_DATA_1 = 1.0`, `W_BC_1 = 5.0` (`W_ROLL_STRESS = 1.0` scaled by `2/3`), `W_CONSTITUTIVE = 1.0`. Data/BC losses use variance-normalized `weighted_mse` (`VARIANCE_EPS = 1e-4`), and constitutive residuals are normalized per-component by `tau_scale_vec`.
- **Optimizer & Scheduling**:
  - Adam FP32 with differentiated epsilon (`ADAM_EPS = 1e-8` for networks, `ADAM_EPS_PHYS = 1e-15` for physical scalars), `GRAD_CLIP_NORM = 5.0`, `PARAM_CLIP_NORM = 1.0`.
  - Synchronized [[Cosine_Annealing_LR]] (`BASE_LR = 2.5e-3` $\to$ `ETA_MIN = 2.5e-6`, `PARAM_LR_FACTOR = 1.0`). Optional `--warmup N` freezes physical parameters for the first $N$ epochs.

### Phase 2: Hydrodynamics & Pressure Reconstruction (Optional — Default `0+0`)
When enabled (`ADAM_EPOCHS_PHASE2 > 0` or `USE_LBFGS_PHASE2 = True`), Phase 2 acts primarily as a differential pressure solver for a nominal solvent viscosity $\mu_s$ (since $\mu_s$ is non-identifiable without pressure/torque data; see [[Solvent_Viscosity_Non_Identifiability]]):
- **Active**: `model_p` (`LR = BASE_LR = 2.5e-3`, algebraic hard anchor), `model_psi` (`LR = 0.1 * BASE_LR = 2.5e-4`), and optionally `_raw_mu_s_phase2` (`USE_MU_TOT_PARAM = True`, `mu_tot = mu_p.detach() + mu_s`).
- **Frozen**: `model_tau` (divergence $\nabla \cdot \boldsymbol{\tau}$ precomputed once via `precompute_stress_divergence()`), $\lambda, \mu_p, \alpha, \varepsilon$.
- **Active Loss** (`w_con = 0.0`):
  $$\mathcal{L}_{\text{Phase 2}} = W_{\text{DATA},2} \mathcal{L}_{\text{data}}(u, v) + W_{\text{BC},2} \mathcal{L}_{\text{BC}}(u, v) + W_{\text{MOM}} \mathcal{L}_{\text{momentum}} + W_{\text{DRIFT}} \mathcal{L}_{\text{drift}}$$
  with `W_DATA_2 = 20.0`, `W_BC_2 = 5.0`, `W_MOMENTUM = 1.0`, `W_DRIFT = 0.0` (`main`) or `0.1` (`mauri`), using `LambdaLR` (warmup + 20% linear ramp + cosine decay) and [[Soft_Anti_Drift]] + [[Pressure_Stress_Decoupling|Helmholtz-Hodge]] stabilization.

### Direct Coupled Mode (`final_roll/train_direct_kaggle.py`)
For forward simulations with known rheological parameters, `train_direct_kaggle.py` runs monolithic coupled training (`STAGED_TRAINING = False`, `INVERSE_PROBLEM = False`, `W_DATA = 0.0`, `W_BC = 50.0`, `USE_ROLL_STRESS_BC = False`, `ETA_0 = 1.0`).

---

## Diagnostic Monitoring & Active Learning Frontier

1. **Logged Metrics (`src/train.py`, `src/physics.py`, `src/utils.py`)**:
   - Physical parameters: $\lambda, \mu_p, \mu_s, \mu_{\text{tot}}, \beta, \alpha, \varepsilon, Re_{\text{phys}}, Wi$.
   - 6-field relative $L_2$ errors (`u, v, p, tau_xx, tau_xy, tau_yy`) + masked high-stress $L_2$ ($|\boldsymbol{\tau}| \ge 5\%\max$) + `G_data(psi)`, `G_mom(psi)`, and Hodge-Leray projection `rho_id` in Phase 2.
   - Database sync: `final_roll/sync_inverse_runs.py` aggregates all runs into `final_roll/output_4rollmill/inverse_runs.{csv,md}`.
2. **Autonomous Frontier Exploration ([[Active_Learning_DoE]])**:
   - `active_learning/suggest_batch.py` fits a 7D Matérn 5/2 ARD Gaussian Process to `final_roll/output_4rollmill/inverse_runs.csv` and uses the **Straddle** heuristic ($a(\mathbf{x}) = 1.96\sigma(\mathbf{x}) - |\mu(\mathbf{x}) - 1.0|$) + **Kriging Believer** to propose batches of 3 new experiments near the $10\%$ parameter error boundary.

---

## Related Wiki Links
- **Theory & Physics**: [[Solvent_Viscosity_Non_Identifiability]], [[Viscoelastic_Fluids]], [[Viscoelastic_Parameter_Identifiability]], [[Pressure_Stress_Decoupling]], [[Nondimensionalization]], [[High_Weissenberg_Number_Problem]]
- **Methods**: [[ViscoelasticNet]], [[Staged_Training_Procedure]], [[Staged_Precision_Strategy]], [[Numerical_Hygiene_and_Phase2_Reforms]], [[Soft_Anti_Drift]], [[Adaptive_Nondimensionalization]], [[Active_Learning_DoE]]
