# Method: ViscoelasticNet (Unified Multi-Head PINN Framework)

## Overview
**ViscoelasticNet** (inspired by [[Thakur_et_al_ViscoelasticNet]] and evolved in `final_roll/src/`) is a multi-head Physics-Informed Neural Network framework for solving direct and inverse 2D steady viscoelastic flows (**Oldroyd-B, Linear PTT, Exponential PTT, and Giesekus**) on the Four-Roll Mill geometry.

---

## 1. Multi-Head Neural Architecture (`CombinedModel` in `final_roll/src/train.py`)
To prevent destructive gradient interference between velocity, pressure, and stress fields, `CombinedModel` uses **three independent constant-width FCN heads** (`HIDDEN_LAYERS = [128] * 8`, `nn.SiLU`, Xavier initialization, [[FCN]]):
1. **`model_psi` ($2 \to 1$)**: Predicts scalar stream function $\psi(x, y)$ over normalized coordinates $(x, y) \in [0, 1]^2$, guaranteeing exact incompressibility ($\nabla \cdot \mathbf{u} \equiv 0$):
   $$u^* = \frac{\partial \psi^*}{\partial y^*}, \qquad v^* = -\frac{\partial \psi^*}{\partial x^*}$$
   *(incorporating the double length-scale factor $H_{\text{coord}}/H_{\text{ref}}$).*
2. **`model_p` ($2 \to 1$)**: Zero-initialized final layer (`initialize_last_layer_zero()`) with **algebraic hard anchoring** (`hard_anchor=True`, [[Pressure_Point_Anchoring]]):
   $$p^*(\mathbf{x}) = p_{\text{scale}} \left( p_{\text{raw}}(\mathbf{x}) - p_{\text{raw}}(\mathbf{x}_0) \right) + p_{\text{ref}}^*$$
3. **`model_tau` ($2 \to 3$)**: Zero-initialized final layer predicting $(\tau_{xx}^*, \tau_{xy}^*, \tau_{yy}^*)$ scaled by per-component vector buffer `tau_scale_vec = [s_xx, s_xy, s_yy]` (shape `(1, 3)`).

---

## 2. Unified Constitutive Formulation (`final_roll/src/physics.py`)
*(Convention: `*` ALWAYS denotes dimensionless quantities; $(\nabla\mathbf{u})_{ij} = \partial u_i/\partial x_j$.)*

In `Physics.compute_residuals()`, the unified dimensionless constitutive law is:
$$f_{\text{PTT}}^*(\boldsymbol{\tau}^*) \boldsymbol{\tau}^* + Wi \overset{\triangledown}{\boldsymbol{\tau}^*} + \frac{\alpha Wi}{\mu_p^*} (\boldsymbol{\tau}^* \cdot \boldsymbol{\tau}^*) - 2 \mu_p^* \mathbf{D}^* = \mathbf{0}$$
where $Wi = \lambda \frac{U_{\text{ref}}}{H_{\text{ref}}}$, $\mu_p^* = \frac{\mu_p}{\eta_0}$ (`ETA_0 = 2.0` fixed buffer in inverse mode), and:
- **Oldroyd-B**: $\alpha = 0, \varepsilon = 0$
- **Giesekus**: $\alpha \in [0, 0.5]$
- **Linear PTT (`--ptt-form linear`, default)**: $f_{\text{PTT}}^* = 1 + \frac{\varepsilon Wi}{\mu_p^*} \operatorname{tr}(\boldsymbol{\tau}^*)$
- **Exponential PTT (`--ptt-form exp`)**: $f_{\text{PTT}}^* = \exp\!\left(\operatorname{clamp}\!\left(\frac{\varepsilon Wi}{\mu_p^*} \operatorname{tr}(\boldsymbol{\tau}^*), \max=50.0\right)\right)$

Each scalar constitutive residual (`f_txx, f_txy, f_tyy`) is normalized by its corresponding component scale `[s_xx, s_xy, s_yy]` (`Proposta [C]`, [[Viscoelastic_Residual_Scaling]]).

---

## 3. Parameterization & Inverse Discovery (`final_roll/src/physics.py`)
- **Linear parameters ($\lambda, \mu_p, \mu_s$)**: Optimized in log-space (`guess * exp(_raw)` with `GUESS_FACTOR = 0.80` of ground truth). In optional Phase 2 (`USE_MU_TOT_PARAM=True`), `enable_phase2_mu_tot()` optimizes `_raw_mu_s_phase2` in log-space and derives $\mu_{\text{tot}} = \mu_p^{\text{frozen}} + \mu_s$.
- **Nonlinear parameters ($\alpha, \varepsilon$)**: Initialized at blind **`0.25`** with bounded parameterizations:
  $$\alpha = 0.5 \cdot \sigma(\text{raw\_alpha}) \in [0, 0.5], \qquad \varepsilon = \operatorname{softplus}(\text{raw\_eps}) \ge 0$$
  *(Note: the experimental `--eps-param exp` ablation flag was later removed, keeping `softplus` as the single parameterization.)*

---

## 4. Loss Balancing, Staged Training & Tracking (`final_roll/`)
- **Training Orchestration**: Decoupled two-phase [[Staged_Training_Procedure]] (Phase 1 active by default: `40k Adam + 10k L-BFGS`, or `20k+5k` TL; Phase 2 optional/OFF by default `0+0`; coupled Phase 3 deprecated). Direct forward mode uses `train_direct_kaggle.py`.
- **Loss Normalization**: Data and BC terms use per-variable variance-normalized `weighted_mse` (`VARIANCE_EPS = 1e-4`, `utils.py`); PDE residuals use `scale_mom = 1.0` and per-component `tau_scale_vec`. Roll stress BCs use `(2/3) * W_ROLL_STRESS`.
- **Tracking**: `SimpleHistory` (7-subplot `plot_params()`, `plot_losses()`, `plot_l2_errors()`), TensorBoard (`tb_logs/`), `metrics_summary.json`, and `sync_inverse_runs.py` $\to$ `inverse_runs.{csv,md}`.

> [!NOTE] Legacy Prototypes (`Prep-tests/`)
> Early Poiseuille/1D prototypes used `ViscoelasticCombinedModel`, `Goal 1 semi_inverse`, `dynamic_weighting`, `history_tracker.py` (5-subplot parameter plots + EMA), and `results.csv`. All of those have been superseded by `final_roll/`.

## References & Back-links
- [[Thakur_et_al_ViscoelasticNet]]
- [[Viscoelastic_Training]]
- [[Viscoelastic_Fluids]]
- [[Pressure_Stress_Decoupling]]
- [[Staged_Training_Procedure]]
- [[Viscoelastic_Parameter_Identifiability]]
- [[High_Weissenberg_Number_Problem]]
- [[Upper_Convected_Time_Derivative]]
