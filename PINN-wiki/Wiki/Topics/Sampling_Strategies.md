# [LEGACY / LITERATURE] Sampling Strategies

> [!NOTE] Stato nel Codebase (`final_roll/`)
> Le strategie Sobol/Halton/SAR/`torch.cdist` documentate qui riguardano i primi prototipi in `Prep-tests/` (`Heat2D/`) e la letteratura ([[Sharma_et_al_Hyperparameter_Selection]]). Il solver di produzione Four-Roll Mill (`final_roll/src/utils.py`) **non** usa campionamento quasi-casuale: utilizza direttamente il **100% dei nodi della mesh FEM COMSOL** (da `5k` a `125k`) con matching dei contorni via `cKDTree`.

## Quasi-random Sampling (Sobol / Halton) & SAR (`Prep-tests/`)
- **Sobol / Halton sequences**: Low-discrepancy sequences used in `Prep-tests/Heat2D/` for uniform interior coverage.
- **Spatially Adaptive Refinement (SAR)**: Dynamic sampling increasing collocation density where PDE residuals are largest.
- **Overlap Management**: `torch.unique` and `torch.cdist` distance checks on synthetic boundary points.

## References
- [[Sharma_et_al_Hyperparameter_Selection]], [[Mesh_Convergence_Protocol]]
