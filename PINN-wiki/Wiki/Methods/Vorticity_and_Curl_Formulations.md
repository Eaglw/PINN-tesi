# [ARCHIVED / ABANDONED] Vorticity & Curl Formulations

> [!WARNING] Metodo Abbandonato e Rimosso dalla Produzione (`final_roll/`)
> Questa pagina consolida i tre tentativi storici basati sull'equazione della vorticità / rotore del momentum ($\nabla \times \mathbf{F} = \mathbf{0}$) per eliminare la pressione o ancorare $\eta_s$ senza stress BC sui rulli:
> 1. **Vorticity Inversion for Solvent Viscosity (`train_4roll_main_curl.py`, `compute_curl_loss`)** — *rimosso dal codebase*.
> 2. **Vorticity Regularization in Phase 1** — *proposta teorica mai implementata*.
> 3. **Zero-Stress-BC Compatibility in Phase 1** — *esperimento abbandonato; in produzione inversa `USE_ROLL_STRESS_BC = True`*.
>
> Come dimostrato successivamente in **[[Solvent_Viscosity_Non_Identifiability]]**, nel Four-Roll Mill in creeping flow a basso $Wi$ il Laplaciano della vorticità $\Delta\omega_z \approx 0$ nel bulk è assorbito dal gradiente di pressione: i campi $(\mathbf{u}, \boldsymbol{\tau})$ sono praticamente invarianti rispetto a $\eta_s$, rendendo qualsiasi inversione di $\eta_s$ basata su $\nabla\times\mathbf{F}=0$ **strutturalmente mal condizionata / non identificabile** senza misure esterne di coppia o pressione differenziale.

---

## 1. Formulazione a Rotore per $\eta_s$ in Fase 2 (`Vorticity Inversion`, Agosto 2026)

### Idea Originale
Eliminare il gradiente di pressione ($\nabla \times \nabla p \equiv \mathbf{0}$) prendendo il rotore scalare 2D del residuo di Navier-Stokes (`*` = adimensionale):
$$\nabla^* \times \mathbf{F}^* = \mu_s^* \nabla^* \times (\nabla^{*2} \mathbf{u}^*) + \nabla^* \times \left(\nabla^* \cdot \boldsymbol{\tau}^* - Re_{\text{scale}}(\mathbf{u}^* \cdot \nabla^*)\mathbf{u}^*\right) = 0$$
usando la identità biarmonica $\nabla^2 \omega_z = -\nabla^4 \psi$ (derivate parziali del 4° ordine su `model_psi`).

### Esito Sperimentale e Autopsia
- In un test su `train_4roll_main_curl.py` (~6.000 epoche Adam da `guess_mu_s = 0.080`), $\mu_s$ si fermò a `0.097955` (`~2%` dal target `0.100`) con `model_psi` mobile.
- **Perché fu abbandonata**:
  1. Le derivate del 4° ordine amplificano il rumore numerico ad alta frequenza e richiedono VRAM/tempo elevati.
  2. Come dimostrato in [[Solvent_Viscosity_Non_Identifiability]], il risultato apparente derivava dalla vicinanza del guess `0.080` e da residui locali ai bordi, non da vera identificabilità globale di $\mu_s$ ($\Delta\omega_z$ è trascurabile nel bulk).
  3. Nel codice attuale (`final_roll/src/physics.py`), `compute_curl_loss` e `train_4roll_main_curl.py` sono stati rimossi (restano solo piccoli hook inutilizzati `USE_CURL_CONSTRAINT` in `train.py`).

---

## 2. Vorticity Regularization in Fase 1 (Proposta Mai Implementata)

### Idea Originale
Per prevenire il limite rotazionale di Helmholtz-Hodge in Fase 2 (quando `model_psi` veniva congelata e $L_2(p)$ bloccava al `154%`, con correlazione $\nabla^2 u$ PINN vs MLS pari a `-0.375`), si ipotizzò di aggiungere l'equazione di trasporto della vorticità in Fase 1:
$$Re_{\text{scale}} (\mathbf{u}^* \cdot \nabla^* \omega_z^*) = \mu_s^* \nabla^{*2}\omega_z^* + \nabla^* \times (\nabla^* \cdot \boldsymbol{\tau}^*)$$

### Motivo dell'Abbandono
1. Richiede $\mu_s$ nota in Fase 1 (impossibile nel problema inverso cieco) e derivate del 4° ordine su $\psi$.
2. L'ostruzione di Helmholtz-Hodge in Fase 2 è stata risolta in modo molto più semplice ed efficace mantenendo `model_psi` **mobile** con micro-LR (`0.1 * BASE_LR`) e [[Soft_Anti_Drift]].

---

## 3. Zero-Stress-BC Compatibility in Fase 1 (Full-PIV — Abbandonata)

### Idea Originale
Sostituire le BC di stress $\boldsymbol{\tau}$ sui 4 rulli (`USE_ROLL_STRESS_BC = False`) con il vincolo di rotore $\nabla \times \mathbf{F} = 0$ in Fase 1, sperando di ancorare la scala di $\boldsymbol{\tau}$ e $\mu_p$ tramite $\mu_s \operatorname{curl}(\nabla^2\mathbf{u})$ per applicazioni Full-PIV senza dati di stress al contorno.

### Motivo dell'Abbandono
1. Richiede che $\mu_s$ sia noto a priori e che $\operatorname{curl}(\nabla^2\mathbf{u})$ abbia segnale non trascurabile rispetto al rumore di 4° ordine (condizione violata nel bulk del Four-Roll Mill in creeping flow).
2. In tutta la pipeline inversa di produzione (`final_roll/train_4roll_main.py`, `train_4roll_main_mauri.py`), `USE_ROLL_STRESS_BC = True` è attivo; solo il solver diretto accoppiato `train_direct_kaggle.py` usa `USE_ROLL_STRESS_BC = False` perché risolve il sistema accoppiato con parametri noti.

---

## References & Back-links
- [[Solvent_Viscosity_Non_Identifiability]]
- [[Pressure_Stress_Decoupling]]
- [[Soft_Anti_Drift]]
- [[Staged_Training_Procedure]]
