# Method: Viscoelastic Metrics

## Overview
La valutazione dei sistemi viscoelastici nel Four-Roll Mill richiede il monitoraggio simultaneo di **6 campi fisici interconnessi**: velocità $(u, v)$, pressione $p$ e componenti dell'extra-stress $(\tau_{xx}, \tau_{xy}, \tau_{yy})$ (più lo stretch polimerico opzionale `stretch` quando presente).

---

## Active Implementation (`compute_l2_errors` in `final_roll/src/physics.py`)

### 1. Errori Relativi $L_2$ Globali (6 Campi)
Per ciascun campo $f \in \{u, v, p, \tau_{xx}, \tau_{xy}, \tau_{yy}\}$, valutati a blocchi (`chunk_size=7000`) sull'intero dominio:
$$ L_{2,f} = \frac{\|f_{\text{pred}} - f_{\text{exact}}\|_2}{\|f_{\text{exact}}\|_2 + 10^{-12}} $$
*(Nei main script `train_4roll_main*.py`, vengono inoltre aggregate le medie `l2_uv_mean` e `l2_tau_diag_mean`.)*

### 2. Metriche $L_2$ Mascherate ad Alto Stress (Masked L2 $\ge 5\%$)
Nelle geometrie complesse (es. Four-Roll Mill), vaste porzioni del dominio presentano extra-stress quasi nulli mentre i gradienti intensi si concentrano attorno ai rulli e al punto di ristagno. `compute_l2_errors` costruisce un'**unica maschera condivisa** basata sulla norma euclidea del tensore degli sforzi:
$$ \|\boldsymbol{\tau}_{\text{exact}}(\mathbf{x})\| = \sqrt{\tau_{xx}^2 + \tau_{xy}^2 + \tau_{yy}^2} $$
$$ \Omega_{\text{high}} = \left\{ \mathbf{x} \in \Omega \;\middle|\; \|\boldsymbol{\tau}_{\text{exact}}(\mathbf{x})\| \ge 0.05 \cdot \max_{\mathbf{x} \in \Omega} \|\boldsymbol{\tau}_{\text{exact}}(\mathbf{x})\| \right\} $$
Su $\Omega_{\text{high}}$ viene valutato l'errore relativo mascherato separatamente per $\tau_{xx}, \tau_{xy}, \tau_{yy}$ (chiavi `tau_xx_masked`, `tau_xy_masked`, `tau_yy_masked`). *(Nota: la prima differenza di sforzi normali $N_1 = \tau_{xx} - \tau_{yy}$ **non** viene calcolata in `compute_l2_errors`.)*

### 3. Mappe di Errore nei Plot Diagnostici (`final_roll/src/utils.py`)
In `generate_all_diagnostics()` (`global_fields.png` e `high_stress.png`), per ciascuno dei 6 campi vengono visualizzati:
- **Errore Assoluto**: $|f_{\text{pred}} - f_{\text{exact}}|$
- **Errore Relativo Classico (cutoff 5%)**: calcolato dove $|f_{\text{exact}}| \ge 0.05 \max |f_{\text{exact}}|$
- **Errore Relativo Range-Scaled**: $|f_{\text{pred}} - f_{\text{exact}}| / (\max f_{\text{exact}} - \min f_{\text{exact}})$

---

## [LEGACY — `Prep-tests/` Only] Metriche Aggregate Storiche (`L2_avg`, `Max_global`, `Max_f`)
Nei vecchi prototipi Poiseuille (`Prep-tests/Viscoelastic/Viscoelastic_main.py` e `Prep-tests/FourRollMill/Viscoelastic_main.py`, log 2026-05-10) venivano calcolati `Max_f`, la media globale `L2_avg` (su 5 campi senza `v` distinto) e `Max_global` in `results.csv`. Tali metriche **non** esistono in `final_roll/`.

## References
- [[Postprocessing_and_Evaluation]]: Standalone metric evaluation and diagnostic plots.
- [[Loss_History_Tracking]]: Logging and plotting pipeline.
- [[Viscoelastic_Training]]: Main experiment guide for viscoelastic fluid flows.
- [[Viscoelastic_Fluids]]: Non-Newtonian stress discovery physics.
