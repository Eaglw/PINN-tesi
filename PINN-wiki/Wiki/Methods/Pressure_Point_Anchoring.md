# Method: Pressure Point Anchoring

## Overview
Nelle Physics-Informed Neural Networks (PINNs) applicate alla fluidodinamica incomprimibile (Navier-Stokes o flussi viscoelastici), la pressione $p$ è determinata matematicamente solo a meno di una costante additiva ($\nabla p$). Per eliminare il modo nullo di gauge è necessario ancorare la pressione ad un valore noto in almeno un punto del dominio (**Pressure Point**).

## Technical Implementation & Physical Details

Nel framework `final_roll/`, la definizione di `x_anchor` / `p_ref` avviene in `load_data()` tramite `_extract_boundary_groups()` (`final_roll/src/utils.py`), mentre l'imposizione del vincolo avviene algebricamente in `CombinedModel` (`final_roll/src/train.py`).

### 1. Selezione del Punto di Ancoraggio (COMSOL vs Fallback)
Il punto $\mathbf{x}_0$ viene estratto in `_extract_boundary_groups()` (`final_roll/src/utils.py`):
1. **Da Selezione Esplicita**: se nel file mesh `.mphtxt` è presente un'etichetta `"PressurePoint"`, ne viene mappato il nodo esatto via `cKDTree`.
2. **Meccanismo di Fallback Automatico**: qualora `"PressurePoint"` non sia presente nel `.mphtxt`, il codice seleziona automaticamente il primo nodo del primo gruppo al contorno disponibile (`list(boundary_groups.keys())[0]`, tipicamente `Walls` sulla parete esterna).

### 2. Meccanismo di Ancoraggio Algebrico Rigoroso (Hard Anchor)
Nel modello in produzione (`CombinedModel.pressure()` in `final_roll/src/train.py`, `hard_anchor=True`), la condizione al punto $\mathbf{x}_0$ **non è imposta come soft loss**, ma algebricamente nella forward pass:
$$ p^*(\mathbf{x}) = p_{\text{scale}} \left( p_{\text{raw}}(\mathbf{x}) - p_{\text{raw}}(\mathbf{x}_0) \right) + p_{\text{ref}}^* $$
dove (`*` = adimensionale):
* $\mathbf{x}_0 = \text{x\_anchor}$ è il buffer registrato con le coordinate normalizzate in $[0, 1]^2$ del punto di gauge.
* $p_{\text{raw}}(\mathbf{x})$ è l'output non scalato di `model_p`.
* $p_{\text{ref}}^*$ è il valore **adimensionale** di pressione COMSOL nel punto $\mathbf{x}_0$ (già diviso per $p_{\text{ref,dim}} = \eta_0 U_{\text{ref}} / H_{\text{ref}}$; default `0.0` solo se non passato).
* $p_{\text{scale}}$ è il fattore di scala massimo della pressione adimensionale nel dataset.

#### Vantaggi Rispetto alla Soft Loss:
1. **Soddisfazione Esatta $\forall \boldsymbol{\theta}$**: $p^*(\mathbf{x}_0) \equiv p_{\text{ref}}^*$ vale identicamente ad ogni epoca, azzerando la varianza di gauge (in `Physics.boundary_loss`, il termine soft su `PressurePoint` viene saltato quando `hard_anchor=True`).
2. **Eliminazione di Pesi Iperparametrici**: Rimuove i gradient conflicts tra l'ancoraggio puntuale (misura nulla) e il gradiente $\nabla^* p^*$.

### 3. Validazione Sperimentale dell'Ancoraggio Singolo
La run storica `[2026-09-08_15-49][DIR][PHASE2_MLS_SCALED][Ph2_20k+2k]` (Run Kaggle #22) ha dimostrato empiricamente che **1 solo PressurePoint è sufficiente a vincolare la costante di gauge e a far convergere l'intero campo di pressione 2D** fino a un errore minimo $L_2(p) = 4.91\%$ (vedi [[MLS_Derivatives_Pressure]]).

## References & Back-links
- [[00_Index]]
- [[COMSOL_Boundary_Extraction]]
- [[Viscoelastic_Training]]
- [[Numerical_Hygiene_and_Phase2_Reforms]]
- [[MLS_Derivatives_Pressure]]
