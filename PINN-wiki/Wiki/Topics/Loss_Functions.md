# Topic: Loss Functions

The loss function balances observational data fidelity, boundary conditions, and governing PDE residuals.

## General Structure
$$ L_{\text{total}} = w_{\text{data}} L_{\text{data}} + w_{\text{BC}} L_{\text{BC}} + w_{\text{PDE}} L_{\text{PDE}} + w_{\text{init}} L_{\text{init}} $$

## Production Implementation (`final_roll/`)
In the Four-Roll Mill solver (`final_roll/src/physics.py`, `src/train.py`):
- **Static Phase Weights**: `W_DATA_1=1.0, W_BC_1=5.0, W_CONSTITUTIVE=1.0` in Phase 1 (`w_mom=0`); `W_DATA_2=20.0, W_BC_2=5.0, W_MOMENTUM=1.0` in optional Phase 2 (`w_con=0`).
- **Per-Variable Variance Normalization**: `weighted_mse` (`src/utils.py`, `VARIANCE_EPS = 1e-4`) normalizes velocity Data and BC losses by reference variance; roll stress BCs are balanced by `(2/3) * W_ROLL_STRESS`.
- **Per-Component Stress Scaling**: Constitutive PDE residuals are divided componentwise by `tau_scale_vec = [s_xx, s_xy, s_yy]` ([[Viscoelastic_Residual_Scaling]]).
- **Hard Pressure Anchoring**: Pressure gauge fixing is algebraic in `CombinedModel.pressure()`, eliminating soft point-anchor losses ([[Pressure_Point_Anchoring]]).

## Literature / Legacy Strategies *(Not Active in `final_roll/`)*
- **Dynamic Weighting** ([[Dynamic_Weighting]]): Gradient-based LR annealing / ReLoBRaLo used only in `Prep-tests/`.
- **Integral Scaling** ([[Integral_Loss_Scaling]]): Theoretical domain-measure scaling from [[Sharma_et_al_Hyperparameter_Selection]].

## References
- [[PINN_Fundamentals]], [[Viscoelastic_Training]], [[Klaudio_Peqini_PINNs]], [[Sharma_et_al_Hyperparameter_Selection]]
