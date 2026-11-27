# [LITERATURE ONLY — NOT IMPLEMENTED] Log-Conformation Tensor (LCT)

> [!NOTE] Stato nel Codebase (`final_roll/`)
> Il **Log-Conformation Tensor** ($\mathbf{S} = \log\mathbf{C}$) è documentato qui come riferimento teorico/letterario (Fattal & Kupferman 2004; [[Owens_Phillips_Computational_Rheology]]; [[Thakur_et_al_ViscoelasticNet]]). Il solver `final_roll/` **non** usa LCT: `model_tau` predice direttamente le componenti cartesiane $(\tau_{xx}, \tau_{xy}, \tau_{yy})$ scalate per componente tramite `tau_scale_vec`.

## Overview & Mathematical Formulation
Per mitigare il [[High_Weissenberg_Number_Problem]] (crescita esponenziale degli sforzi e perdita di positività del tensore di conformazione $\mathbf{C}$), LCT sostituisce $\boldsymbol{\tau} = \frac{\mu_p}{\lambda}(\mathbf{C} - \mathbf{I})$ con il suo logaritmo matriciale $\mathbf{S} = \log(\mathbf{C})$:
- La crescita esponenziale diventa lineare nello spazio di $\mathbf{S}$.
- La ricostruzione $\mathbf{C} = \exp(\mathbf{S})$ garantisce per costruzione che $\mathbf{C}$ rimanga simmetrico definito positivo.

## Related
- [[Viscoelastic_Fluids]], [[High_Weissenberg_Number_Problem]], [[Thakur_et_al_ViscoelasticNet]], [[Owens_Phillips_Computational_Rheology]]
