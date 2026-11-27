# Method: Staged Training Procedure

## Overview
The **Staged Training Procedure** (Decoupled 2-Phase Training) isolates kinematic/rheological learning (Phase 1) from hydrodynamic pressure reconstruction (Phase 2), avoiding destructive gradient competition across differential orders. Global coupled Phase 3 is **strictly deprecated**.

> [!IMPORTANT] Current Production Configuration (`final_roll/train_4roll_main*.py`)
> Because solvent viscosity $\mu_s$ is structurally non-identifiable from velocity/stress data alone in the Four-Roll Mill ([[Solvent_Viscosity_Non_Identifiability]]), **Phase 1 is active by default** (`40k Adam + 10k L-BFGS` from scratch, or `20k + 5k` with `--transfer-ckpt`), while **Phase 2 is OFF by default** (`ADAM_EPOCHS_PHASE2 = 0`, `USE_LBFGS_PHASE2 = False`). When enabled, Phase 2 operates primarily as a hydrodynamic pressure solver for a nominal $\mu_s$.

---

## Two-Phase Decoupled Architecture

```mermaid
graph TD
    subgraph Phase 1: Rheology & Kinematics [Default Active]
        A1["Adam FP32: 40,000 Ep (20k TL)<br>Active: psi, tau, lam, mu_p, alpha, eps<br>Frozen: p, mu_s | eta_0 = 2.0 fixed<br>Loss: Data(u,v) + BC + Constitutive"] --> A2["L-BFGS FP64: 10,000 Steps (5k TL)<br>Physical Precision Refinement"]
    end
    A2 -->|Optional Checkpoint Transition| B1
    subgraph Phase 2: Hydrodynamics & Pressure [Default OFF 0+0]
        B1["Adam FP32: Optional<br>Active: p (BASE_LR), psi (0.1*BASE_LR), opt. mu_s<br>Frozen: tau, lam, mu_p, alpha, eps<br>Loss: Data(u,v) + BC + Momentum + Drift"] --> B2["L-BFGS FP64<br>High-Precision Pressure Reconstruction"]
    end
```

---

### Phase 1: Kinematics & Rheology (Stress & Constitutive Discovery)
- **Active Networks**: `model_psi`, `model_tau`
- **Frozen Networks**: `model_p` (zero-initialized, inactive)
- **Active Trainable Parameters**:
  - Relaxation time $\lambda$ and polymeric viscosity $\mu_p$ (log-space around `0.80 * TRUE` initial guesses).
  - Non-linear constitutive parameters: Giesekus mobility $\alpha = 0.5\cdot\sigma(r_\alpha) \in [0, 0.5]$ and PTT extensibility $\varepsilon = \operatorname{softplus}(r_\varepsilon) \ge 0$, both initialized at blind **`0.25`** (see [[ViscoelasticNet]]).
- **Frozen Parameters**: $\mu_s$ (deferred to Phase 2).
- **Active Loss Functions** (`*` = dimensionless, `w_mom = 0.0`, `ETA_0 = 2.0` fixed buffer):
  - Data loss on interior velocities $(u, v)$ (`W_DATA_1 = 1.0`, variance-normalized `weighted_mse`).
  - Boundary conditions (`W_BC_1 = 5.0`): velocity Dirichlet on `Walls` and `Roll1–4`, plus roll stress Dirichlet $\boldsymbol{\tau}_{\text{roll}}$ (`USE_ROLL_STRESS_BC = True`, `W_ROLL_STRESS = 1.0` $\times 2/3$).
  - Unified Constitutive PDE residual (`W_CONSTITUTIVE = 1.0`, Oldroyd-B / `lPTT` / `ePTT` / Giesekus, normalized per-component by `tau_scale_vec`):
    $$ f_{\text{PTT}}^*(\boldsymbol{\tau}^*) \boldsymbol{\tau}^* + Wi \overset{\triangledown}{\boldsymbol{\tau}^*} + \frac{\alpha Wi}{\mu_p^*} (\boldsymbol{\tau}^* \cdot \boldsymbol{\tau}^*) - 2 \mu_p^* \mathbf{D}^* = \mathbf{0} $$
- **Optimization Schedule**:
  1. **Adam @ FP32** (`40,000` epochs from scratch, `20,000` with `--transfer-ckpt`) with synchronized [[Cosine_Annealing_LR]] (`BASE_LR = 2.5e-3` $\to$ `ETA_MIN = 2.5e-6`, `PARAM_LR_FACTOR = 1.0`).
  2. **L-BFGS @ FP64** (`10,000` steps from scratch, `5,000` with `--transfer-ckpt`, `history_size=300`, `strong_wolfe`).

---

### Phase 2: Hydrodynamics & Pressure Field Reconstruction (Optional — Default OFF)
> [!NOTE]
> **Scopo Fisico di Fase 2 alla Luce della Non-Identificabilità di $\mu_s$**:
> Come dimostrato in **[[Solvent_Viscosity_Non_Identifiability]]**, $\mu_s$ non è identificabile da soli dati cinematici/tensoriali nel Four-Roll Mill. La Fase 2 opera pertanto primariamente come **solutore idrodinamico per $p(x,y)$** a $\mu_s$ noto/nominale (pur mantenendo in `train.py` la possibilità di attivare `_raw_mu_s_phase2` quando `USE_MU_TOT_PARAM=True`).

- **Active Networks**:
  - `model_p`: `LR = BASE_LR` (`2.5e-3`) with algebraic [[Pressure_Point_Anchoring]] (`hard_anchor=True`).
  - `model_psi`: **Crucially mobile** with `LR = 0.1 * BASE_LR` (`2.5e-4`) and optional [[Soft_Anti_Drift]] to resolve the [[Pressure_Stress_Decoupling#Helmholtz-Hodge Decomposition|Helmholtz-Hodge limit]]. (`model_psi` is **never frozen** in Phase 2).
- **Frozen Networks**: `model_tau` (precomputation of $\nabla^* \cdot \boldsymbol{\tau}^*$ once at Phase 2 entry via `precompute_stress_divergence()`), plus $\lambda, \mu_p, \alpha, \varepsilon$.
- **Active Loss Functions** (`w_con = 0.0`):
  - Velocity Data (`W_DATA_2 = 20.0`) and Boundary Conditions (`W_BC_2 = 5.0` on `Walls`/`Roll1–4`).
  - Direct Momentum PDE (`W_MOMENTUM = 1.0`, `scale_mom = 1.0`): $Re_{\text{scale}} (\mathbf{u}^* \cdot \nabla^* \mathbf{u}^*) + \nabla^* p^* - \mu_s^* \nabla^{*2} \mathbf{u}^* - \nabla^* \cdot \boldsymbol{\tau}^* = \mathbf{0}$.
  - Kinematic regularization: [[Soft_Anti_Drift]] loss $\mathcal{L}_{\text{drift}}$ (`W_DRIFT = 0.0` in `main`, `0.1` in `mauri`).
- **Schedule**: `LambdaLR` over 3 groups (`model_p`, `model_psi`, `phys_params_ph2` with warmup + linear ramp + cosine decay) followed by L-BFGS @ FP64. *(Note: No dynamic EMA update of $\eta_0$ is performed in `final_roll/`.)*

---

## Deprecation Notice: Phase 3 Joint Training
> [!WARNING]
> **Phase 3 Joint Coupled Optimization is Deprecated**: Unfreezing all networks simultaneously propagates momentum residuals into `model_tau`, corrupting stress topology and parameters.

---

## Related Concepts
- **Methods**: [[Soft_Anti_Drift]], [[Adaptive_Nondimensionalization]], [[Staged_Precision_Strategy]], [[ViscoelasticNet]], [[Numerical_Hygiene_and_Phase2_Reforms]]
- **Topics**: [[Solvent_Viscosity_Non_Identifiability]], [[Viscoelastic_Parameter_Identifiability]], [[Pressure_Stress_Decoupling]], [[Nondimensionalization]]
- **Systems**: [[Viscoelastic_Training]]
