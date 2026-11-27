# Pressure Scaling Issues in Momentum Equation

## The Pitfall of Scaling Momentum by $p_{scale}$
A common mistake in Physics-Informed Neural Networks (PINNs) applied to fluid dynamics is attempting to normalize the Momentum equation residuals by dividing them by the pressure scale factor ($p_{scale}$). 

*(Notation convention: bare symbols denote **dimensional** quantities; asterisks `*` denote **dimensionless** quantities.)*

In our framework, the dimensionless pressure is parameterized as:
$$ p^* = p_{\text{net}} \cdot p_{\text{scale}} $$
where $p_{\text{net}}$ is the normalized output of the neural network (ideally $\mathcal{O}(1)$), and $p_{\text{scale}}$ is the maximum absolute dimensionless pressure in the domain.

The dimensionless Momentum residual vector is a balance of forces:
$$ \mathbf{f}_{\text{mom}} = Re_{\text{scale}} (\mathbf{u}^* \cdot \nabla^* \mathbf{u}^*) + \nabla^* p^* - \mu_s^* \nabla^{*2} \mathbf{u}^* - \nabla^* \cdot \boldsymbol{\tau}^* $$
Substituting the parameterized pressure, we get:
$$ \mathbf{f}_{\text{mom}} = Re_{\text{scale}} (\mathbf{u}^* \cdot \nabla^* \mathbf{u}^*) + p_{\text{scale}} \nabla^* p_{\text{net}} - \mu_s^* \nabla^{*2} \mathbf{u}^* - \nabla^* \cdot \boldsymbol{\tau}^* $$

If we divide the entire equation by $p_{\text{scale}}$ to "normalize" it, we obtain:
$$ \frac{\mathbf{f}_{\text{mom}}}{p_{\text{scale}}} = \frac{Re_{\text{scale}} (\mathbf{u}^* \cdot \nabla^* \mathbf{u}^*) - \mu_s^* \nabla^{*2} \mathbf{u}^* - \nabla^* \cdot \boldsymbol{\tau}^*}{p_{\text{scale}}} + \nabla^* p_{\text{net}} $$

### The "Lazy Network" Effect (Gradient Starvation)
In complex geometries (e.g., the 4-roll mill), pressure singularities near walls or stagnation points cause $p_{\text{scale}}$ to be large. 
By dividing by a massive $p_{\text{scale}}$, all the kinematic and rheological terms (velocity gradients, viscous dissipation, polymeric stress divergence) are artificially shrunk to near-zero. 

The equation effectively becomes:
$$ \frac{\mathbf{f}_{\text{mom}}}{p_{\text{scale}}} \approx \mathbf{0} + \nabla^* p_{\text{net}} $$

To minimize this loss, the neural network will take the easiest mathematical path: it will learn a completely flat pressure field ($p_{\text{net}} = \text{const} \implies \nabla^* p_{\text{net}} = \mathbf{0}$). Since the other physics terms have been mathematically suppressed by the division, the overall loss evaluates to a tiny number (e.g., $10^{-4}$). The optimizer is "satisfied" and stops learning, completely ignoring the true fluid dynamics. The physical coupling is destroyed.

---

## The Correct Solution: Intrinsic Dimensionless Momentum Balance ($\text{scale}_{mom} = 1.0$)

Rather than relying on heuristic ad-hoc divisors such as dividing by $p_{\text{scale}}$ (which causes gradient starvation) or dividing by `tau_scale * shear_max`, the production framework adopts a **rigorous global viscous nondimensionalization** (see [[Nondimensionalization]]):
$$ \tau_{\text{ref}} = \frac{\eta_0 U_{\text{ref}}}{H_{\text{ref}}}, \qquad p^* = \frac{p}{\tau_{\text{ref}}}, \qquad \boldsymbol{\tau}^* = \frac{\boldsymbol{\tau}}{\tau_{\text{ref}}}, \qquad \mathbf{u}^* = \frac{\mathbf{u}}{U_{\text{ref}}}, \qquad \mathbf{x}^* = \frac{\mathbf{x}}{H_{\text{ref}}}, \qquad \mu_s^* = \frac{\eta_s}{\eta_0} $$

Under these definitions, the Cauchy momentum equation transforms into:
$$ Re_{\text{scale}} (\mathbf{u}^* \cdot \nabla^* \mathbf{u}^*) + \nabla^* p^* - \mu_s^* \nabla^{*2} \mathbf{u}^* - \nabla^* \cdot \boldsymbol{\tau}^* = \mathbf{0} $$

### Key Theoretical Advantages:
1. **Natural $\mathcal{O}(1)$ Conditioning**: The dominant viscous, pressure-gradient, and elastic divergence terms remain on a balanced dimensionless scale without needing any artificial scalar denominator (while the convective term scales naturally with $Re_{\text{scale}} \approx 0.021$ in the creeping-flow 4-roll mill).
2. **Preservation of Force Coupling**: Setting $\text{scale}_{mom} = 1.0$ (`final_roll/src/physics.py`) guarantees that $\nabla p$ is directly coupled to $\nabla \cdot \boldsymbol{\tau}$ and viscous diffusion, completely avoiding the flat-pressure degenerate attractor.
3. **Algebraic Hard Anchoring**: Gauge indeterminacy is resolved via exact hard anchoring in the forward pass rather than through penalty loss terms (see [[Pressure_Point_Anchoring]]).

## References
- [[Nondimensionalization]]
- [[Pressure_Point_Anchoring]]
- [[Viscoelastic_Residual_Scaling]]
- [[Numerical_Hygiene_and_Phase2_Reforms]]
