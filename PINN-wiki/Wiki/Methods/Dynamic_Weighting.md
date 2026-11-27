# [LEGACY — `Prep-tests/` Only] Dynamic Weighting

> [!NOTE] Stato nel Codebase (`final_roll/`)
> Il dynamic weighting (Learning Rate Annealing di Wang et al. e ReLoBRaLo) **non è usato** nel solver di produzione `final_roll/` (che usa pesi statici per fase, `weighted_mse` normalizzata per varianza e `tau_scale_vec` per-componente). L'implementazione `dynamic_weighting` risiede esclusivamente nei vecchi prototipi in `Prep-tests/`.

Dynamic weighting refers to algorithms that automatically adjust scalar weights ($\omega$) in the PINN loss function during training.

## Techniques
- **Learning Rate Annealing (Wang et al.)**: Balances loss terms by monitoring gradient statistics during backpropagation ([[Wang_et_al_Gradient_Pathologies]]):
  $$ \lambda_{\text{phys}} = (1 - \alpha) \lambda_{\text{phys}} + \alpha \frac{\max_{\boldsymbol{\theta}} \{ |\nabla_{\boldsymbol{\theta}} \mathcal{L}_{\text{phys}}| \}}{\overline{|\nabla_{\boldsymbol{\theta}} \mathcal{L}_{\text{bc}}}|}} $$
- **Relative Loss Balancing - ReLoBRaLo ([[Bischof_Kraus_Multi_Objective_Loss_Balancing]])**: Gradient-free adaptive balancing using relative loss progress and random lookbacks.
- **Staged Weighting**: Warmup phases setting $\lambda_{\text{phys}} = 0$ before enforcing physics.

## Related
- **Literature**: [[Wang_et_al_Gradient_Pathologies]], [[Bischof_Kraus_Multi_Objective_Loss_Balancing]]
- **Topics**: [[Loss_Functions]], [[PINN_Fundamentals]], [[Spectral_Bias]]
- **Methods**: [[GPU_Optimization]], [[VRAM_Optimization]], [[Viscoelastic_Residual_Scaling]]
