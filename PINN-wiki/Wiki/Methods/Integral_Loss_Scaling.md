# [THEORY / LITERATURE — NOT IMPLEMENTED] Integral Loss Scaling

> [!NOTE] Stato nel Codebase (`final_roll/`)
> Formulazione teorica dalla letteratura ([[Sharma_et_al_Hyperparameter_Selection]]), **non implementata** in `final_roll/` (dove le loss usano medie discrete e pesi statici per fase).

Integral scaling multiplies each loss term by the measure (volume/area/length) of its domain so interior points do not overwhelm boundary terms:
$$ L_{\text{total}} = k_{\text{PDE}} \int_\Omega |f|^2 d\Omega + k_{\text{BC}} \int_{\partial\Omega} |g|^2 ds $$

## References
- Discussed in [[Sharma_et_al_Hyperparameter_Selection]] and [[Loss_Functions]].
