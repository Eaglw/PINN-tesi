# [LEGACY — `Prep-tests/`] System: CSTR Modeling

> [!NOTE] Benchmark Storico (`Prep-tests/`)
> Studio propedeutico preliminare su reattore CSTR non isotermo, archiviato in `Prep-tests/` (note storiche in `PINN-wiki/archive/early_notes/Note_02_CSTR.md`). Non fa parte della pipeline attiva Four-Roll Mill (`final_roll/`).

## Overview
- **Direct & Inverse Problems**: Predicting concentration/temperature over time and estimating kinetic reaction parameters.
- **Coupled PINN**: Dual networks (`ConcentrationNet`, `TemperatureNet`) coupled through the Arrhenius law $k(T) = k_0 e^{-E/RT}$.
- **Training**: Warmup ($\lambda_{\text{phys}} = 0$ for ~1000 steps to stabilize temperature) followed by Adam + L-BFGS.
