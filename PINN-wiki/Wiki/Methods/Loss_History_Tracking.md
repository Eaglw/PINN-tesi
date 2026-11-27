# Method: Loss History Tracking

## Overview
Sistema di monitoraggio, logging e visualizzazione della convergenza per il solver PINN viscoelastico (`final_roll/src/train.py`, `src/utils.py`, `sync_inverse_runs.py`).

---

## Active Implementation in `final_roll/`

- **Class `SimpleHistory` (`final_roll/src/train.py`)**: Registra le serie storiche di loss (`total`, `data`, `bc`, `constitutive`, `momentum`, `pde`, `drift`), le traiettorie dei parametri fisici ($\lambda, \mu_p, \mu_s, \mu_{\text{tot}}, \beta, \alpha, \varepsilon, Re_{\text{phys}}, Wi$) e gli errori relativi $L_2$ sui 6 campi. Viene salvata nei checkpoint `.pth` come `history_state_dict`.
- **Plot di Convergenza**: `SimpleHistory.plot_losses()`, `plot_params()` (7 subplot) e `plot_l2_errors()` generano `loss_history.png`, `params_evolution.png` e `l2_errors_history.png` (con linee verticali di demarcazione tra Adam FP32 e L-BFGS FP64 e tra Fase 1 e Fase 2).
- **TensorBoard Live (`SummaryWriter` + `launch_tensorboard_server` in `src/utils.py`)**: Scrive in `tb_logs/` e traccia in tempo reale `Loss/*`, parametri fisici, `L2_Error/*`, `GradNorm/Psi`, `GradNorm/Pressure`, `GradNorm/Stress` e `GradRatio/Mom_over_Data`.
- **Console & Database delle Run**:
  - Tutti i `print()` sono salvati in `train_log.txt` nella cartella della run.
  - Le metriche finali sono esportate in `metrics_summary.json`.
  - `final_roll/sync_inverse_runs.py` aggiorna automaticamente il registro consolidato `final_roll/output_4rollmill/inverse_runs.csv` e `inverse_runs.md`.

---

## [LEGACY — `Prep-tests/` Only] `TrainingHistory`, `history.csv` & EMA Smoothing
Nei primi prototipi in `Prep-tests/` (`Prep-tests/func/history_tracker.py` e `logging_utils.py`):
- La classe si chiamava `TrainingHistory` e salvava i log in `results.csv` / `history.csv`.
- Applicava una **Exponential Moving Average (EMA)** per smussare il rumore dei mini-batch stocastici nei plot delle loss:
  $$ S_t = \alpha \cdot Y_t + (1 - \alpha) \cdot S_{t-1} $$
  (con $\alpha \approx 0.05\text{--}0.1$). Nel codice attuale `final_roll/` il training è deterministico full-epoch e `SimpleHistory` **non** usa EMA smoothing.

## References
- [[Viscoelastic_Metrics]]
- [[Postprocessing_and_Evaluation]]
- [[Viscoelastic_Training]]
