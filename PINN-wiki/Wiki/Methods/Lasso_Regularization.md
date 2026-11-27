# [PROPOSED — NOT IMPLEMENTED] Lasso Regularization for Constitutive Model Discovery

> [!NOTE] Stato nel Codebase (`final_roll/`)
> La regolarizzazione $L_1$ (Lasso) è una **proposta teorica non implementata** nel codebase attuale (`final_roll/src/physics.py` e `src/train.py` non contengono alcun termine `loss_lasso`). Negli esperimenti di produzione su Giesekus/Oldroyd-B, il modello è stato in grado di sopprimere spontaneamente i parametri parassiti ($\alpha, \varepsilon < 10^{-3}$) senza penalità $L_1$ esplicita, mentre in PTT ad alto $Wi$ con sole BC sui rulli $\varepsilon \to 0$ già per degenerazione strutturale ([[Viscoelastic_Parameter_Identifiability]]).

## Overview
Lasso ($L_1$) regularization applies an absolute penalty to parameter weights in Physics-Informed Neural Networks (PINNs). In viscoelastic fluid mechanics and rheological inverse problems, it enables **autonomous model discovery** and **parsimony** (Occam's razor) by driving superfluous non-linear parameters (such as the PTT parameter $\epsilon$ or the Giesekus parameter $\alpha$) to **exact zero** when the underlying flow behavior is governed by simpler constitutive laws (such as Oldroyd-B).

## Mathematical Formulation
In a unified viscoelastic PINN framework, the total loss function is augmented with an $L_1$ penalty on selected constitutive parameters:

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{data}} + w_{\text{bc}} \mathcal{L}_{\text{bc}} + w_{\text{pde}} \mathcal{L}_{\text{pde}} + w_{\text{lasso}} \left( |\epsilon| + |\alpha| \right)$$

where:
- $\epsilon \ge 0$: Linear PTT non-linear mobility parameter.
- $\alpha \ge 0$: Giesekus non-linear anisotropic drag parameter.
- $w_{\text{lasso}}$: Regularization hyperparameter controlling the strength of the parsimony prior.

### Comparison: $L_1$ (Lasso) vs. $L_2$ (Ridge) Regularization
- **$L_2$ Regularization ($\mathcal{L}_{reg} = w \epsilon^2$):** The gradient $\frac{\partial \mathcal{L}_{reg}}{\partial \epsilon} = 2w\epsilon$ approaches zero as $\epsilon \to 0$. As a consequence, parameter values shrink towards zero but remain infinitesimally non-zero (dense parameters).
- **$L_1$ Regularization ($\mathcal{L}_{reg} = w |\epsilon|$):** The subgradient $\partial |\epsilon| = \text{sign}(\epsilon)$ provides a **constant restoring force** towards zero regardless of how small the parameter becomes. This yields exact sparsity ($\epsilon = 0$, $\alpha = 0$).

## Conceptual Implementation in Viscoelastic PINNs *(Not Implemented)*
1. **Bounded Parameter Transformations (Codebase Actual)**: In `final_roll/src/physics.py`, $\varepsilon \ge 0$ is parameterized via `softplus(_raw_eps)`, whereas $\alpha \in [0, 0.5]$ uses a bounded sigmoid **`0.5 * torch.sigmoid(_raw_alpha)`** (not `softplus`).
2. **Conceptual Loss Integration**:
```python
# Proposed / not implemented in final_roll/
loss_lasso = w_lasso * (torch.abs(physics.eps) + torch.abs(physics.alpha))
total_loss = total_loss + loss_lasso
```
3. **Staged Model Selection Workflow**:
   - **Step 1 (Parsimonious Exploration)**: Train with active $L_1$ penalty on $(\varepsilon, \alpha)$ alongside free $(\lambda, \mu_p)$.
   - **Step 2 (Hard Pruning)**: If $\varepsilon < \delta_{\text{tol}}$ and $\alpha < \delta_{\text{tol}}$, freeze $\varepsilon=0$ and $\alpha=0$ and refine $(\lambda, \mu_p)$ with L-BFGS.

## Related Concepts
- **Topics**: [[Inverse_Problems]], [[Viscoelasticity]], [[Viscoelastic_Parameter_Identifiability]]
- **Methods**: [[ViscoelasticNet]], [[Staged_Training_Procedure]]
