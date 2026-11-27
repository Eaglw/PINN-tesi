# [LEGACY — `Prep-tests/`] System: Heat2D Analysis

> [!NOTE] Benchmark Storico (`Prep-tests/`)
> Studio propedeutico preliminare sull'equazione di Laplace 2D, archiviato in `Prep-tests/` (note storiche in `PINN-wiki/archive/early_notes/Note_03_Heat2D.md`).

## Overview & Historical Results (`Prep-tests/Heat2D/`)
- **Baseline**: $L_2$ error $\sim 0.14$ $\to$ **Historical Best**: $L_2$ error $< 0.007$.

## Key Takeaways Applied to Later Work
1. **Coordinate Scaling**: Mapping domain from `[0, 1]` to `[-1, 1]` (or `[0, 1]` normalized) stabilized gradient flow.
2. **Nondimensionalization**: Reformulating equations in dimensionless form ([[Hazra_et_al_Convective_Heat_Transfer]]).
3. **Anchor Points**: Supervised internal points ($\lambda_{\text{data}} = 10.0$) helped break error plateaus.
4. **Boundary Density**: High edge density (`num_bc = 400`) anchored boundary values.
5. **Tapered Architecture**: Funnel layout `[120, 120, 100, 80, 60, 40, 20]` was used in Heat2D (later superseded by constant `[128] * 8` in `final_roll/`, see [[FCN]]).
6. **Optimization**: 2500 epochs Adam $\to$ 1500 iterations L-BFGS with `SiLU`.
