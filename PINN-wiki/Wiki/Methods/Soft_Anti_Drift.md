# Method: Soft Anti-Drift Regularization

## Overview
**Soft Anti-Drift Regularization** stabilizes the optional **Phase 2** training of Viscoelastic PINNs (`final_roll/src/physics.py`, `src/train.py`). It resolves the conflict between the **Helmholtz-Hodge pressure inference limit** (which causes pressure divergence if `model_psi` is frozen) and unconstrained velocity drift (which corrupts the Phase 1 kinematics).

Instead of a rigid *hard freeze* or unconstrained unfreezing, `model_psi` stays mobile at **`0.1 * BASE_LR`** (`2.5e-4` when `BASE_LR = 2.5e-3`) alongside strong velocity supervision (`W_DATA_2 = 20.0`, `W_BC_2 = 5.0`) and an optional drift penalty $\mathcal{L}_{\text{drift}}$.

---

## Mathematical Formulation

The soft anti-drift loss $\mathcal{L}_{\text{drift}}$ (`Physics.soft_anti_drift_loss()` in `final_roll/src/physics.py`) is the normalized mean squared deviation of $(u, v)$ from the Phase 1 checkpoint cache $(u_{\text{ph1}}, v_{\text{ph1}})$:
$$\mathcal{L}_{\text{drift}} = \frac{\frac{1}{N}\sum_{i=1}^N \left( (u^{(i)} - u_{\text{ph1}}^{(i)})^2 + (v^{(i)} - v_{\text{ph1}}^{(i)})^2 \right)}{\frac{1}{N}\sum_{i=1}^N \left( (u_{\text{ph1}}^{(i)})^2 + (v_{\text{ph1}}^{(i)})^2 \right) + \epsilon}$$
where $\epsilon = 10^{-6}$ prevents division by zero.

---

## Physical Rationale: Overcoming the Helmholtz-Hodge Bottleneck

In Phase 2, momentum balances pressure gradient against frozen stress and viscous forces (`*` = dimensionless):
$$\nabla^* p^* = - Re_{\text{scale}} (\mathbf{u}^* \cdot \nabla^* \mathbf{u}^*) + \mu_s^* \nabla^{*2} \mathbf{u}^* + \nabla^* \cdot \boldsymbol{\tau}^* \equiv \mathbf{f}(\mathbf{u}^*, \boldsymbol{\tau}^*)$$
Because `model_p` can only represent gradient fields ($\nabla^* \times \nabla^* p^* \equiv \mathbf{0}$), any rotational/harmonic residual $\mathbf{g}_{\text{tot}}$ induced by tiny errors in third-order derivatives of a frozen $\psi$ creates an irreducible bottleneck ([[Pressure_Stress_Decoupling]]). Keeping `model_psi` mobile at `0.1 * BASE_LR` allows micro-adjustments ($\Delta u / u \ll 0.1\%$) to eliminate $\mathbf{g}_{\text{tot}}$ without destroying the kinematic profile.

---

## Phase 2 Hyperparameters & Scheduling (`final_roll/src/train.py`)

When Phase 2 is enabled (`ADAM_EPOCHS_PHASE2 > 0`; note default is `0+0` in current inverse mains):
- **`model_p`**: `BASE_LR = 2.5e-3` with algebraic [[Pressure_Point_Anchoring]].
- **`model_psi`**: `0.1 * BASE_LR = 2.5e-4`.
- **`model_tau`**: Rigidly frozen ($\nabla^*\cdot\boldsymbol{\tau}^*$ precomputed once).
- **Physical parameter**: `_raw_mu_s_phase2` (if `USE_MU_TOT_PARAM=True`, `LR = BASE_LR * PARAM_LR_FACTOR = 2.5e-3` via `LambdaLR` warmup + ramp + cosine decay; note [[Solvent_Viscosity_Non_Identifiability]] establishes $\mu_s$ is structurally non-identifiable without pressure/torque data, so Phase 2 mainly reconstructs $p$).
- **Loss**:
  $$\mathcal{L}_{\text{Phase 2}} = W_{\text{DATA},2}\mathcal{L}_{\text{data}}(u,v) + W_{\text{BC},2}\mathcal{L}_{\text{BC}}(u,v) + W_{\text{MOM}}\mathcal{L}_{\text{momentum}} + W_{\text{DRIFT}}\mathcal{L}_{\text{drift}}$$
  with `W_DATA_2 = 20.0`, `W_BC_2 = 5.0`, `W_MOMENTUM = 1.0`, `W_DRIFT = 0.0` (`train_4roll_main.py`) or `0.1` (`train_4roll_main_mauri.py`).

---

## Diagnostic Monitoring (`final_roll/src/train.py`, `src/physics.py`)
In `final_roll/`, Phase 2 monitors gradient competition on `model_psi` and Hodge-Leray identifiability directly:
- `G_data(psi)` vs `G_mom(psi)` and `Ratio (G_mom/G_data)` (ensuring momentum does not overpower data anchoring on `model_psi`).
- Hodge-Leray projection `rho_id` (`compute_hodge_leray_identifiability()` in `src/physics.py`).

---

## References & Back-links
- [[Pressure_Stress_Decoupling]]
- [[Staged_Training_Procedure]]
- [[Solvent_Viscosity_Non_Identifiability]]
- [[Viscoelastic_Training]]
