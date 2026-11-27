# Topic: Nondimensionalization

## Overview
Nondimensionalization is the mathematical process of removing physical units from governing equations by scaling independent and dependent variables with characteristic physical constants of the system. 

In Physics-Informed Neural Networks (PINNs), training directly on variables with physical units (which can span several orders of magnitude, e.g., coordinate fields in millimeters vs. pressures in Pascals) introduces severe numerical challenges:
- **Ill-conditioned Hessian matrices**, which degrade optimization performance.
- **Gradient imbalance** across different loss components (e.g., boundary conditions vs. physical residuals).
- **Slow convergence** or entrapment in poor local minima.

Scaling all input coordinates and physical variables to dimensionless ranges of $O(1)$ (typically within $[0, 1]$ or $[-1, 1]$) ensures a balanced, well-behaved loss landscape and enhances training stability.

---

## Technical Implementation & Physical Details

The Viscoelastic PINN framework implements a rigorous nondimensionalization strategy across momentum, constitutive, and geometric domains.

### 1. Navier-Stokes (Momentum Conservation) & Scale Decoupling
*(Notation convention: bare symbols denote **dimensional** physical quantities; asterisks `*` denote **dimensionless** quantities.)*

The dimensional, steady-state Cauchy momentum equation for an incompressible viscoelastic fluid (neglecting gravity) is:
$$ \rho (\mathbf{u} \cdot \nabla \mathbf{u}) = -\nabla p + \eta_s \nabla^2 \mathbf{u} + \nabla \cdot \boldsymbol{\tau} $$

#### Decoupled Viscous Scaling (Used in Both Direct & Inverse `Physics` Solver)
When identifying unknown viscosities $(\eta_s, \eta_p)$, defining $Re$ with a trainable $\eta_{\text{tot}}$ creates an artificial degree of freedom ($\eta_{\text{tot}} \downarrow \implies Re \uparrow$), contributing to optimization degeneracy (observed in Run 010).
To eliminate this, `final_roll/src/physics.py` defines a **fixed reference viscosity scale** $\eta_0$ (e.g. `ETA_0 = 2.0` in the inverse mains, `1.0` in `train_direct_kaggle.py`; never updated dynamically during training):
$$ \mu_s^* = \frac{\eta_s}{\eta_0}, \qquad \mu_p^* = \frac{\eta_p}{\eta_0}, \qquad Re_{\text{scale}} = \frac{\rho U_{\text{ref}} H_{\text{ref}}}{\eta_0} $$
Using the characteristic viscous stress scale $p_{\text{ref}} = \tau_{\text{ref}} = \frac{\eta_0 U_{\text{ref}}}{H_{\text{ref}}}$, the resulting dimensionless momentum equation is:
$$ Re_{\text{scale}} (\mathbf{u}^* \cdot \nabla^* \mathbf{u}^*) + \nabla^* p^* - \mu_s^* \nabla^{*2} \mathbf{u}^* - \nabla^* \cdot \boldsymbol{\tau}^* = \mathbf{0} $$
Here, $Re_{\text{scale}}$ is a constant numerical scale factor (not a trainable variable), and the true physical Reynolds number $Re_{\text{phys}} = \frac{\rho U_{\text{ref}} H_{\text{ref}}}{\eta_s + \eta_p}$ is evaluated strictly a posteriori. *(See [[Adaptive_Nondimensionalization]] for the gauge invariance analysis and the unimplemented periodic EMA proposal.)*

---

### 2. Constitutive Equations (Oldroyd-B / PTT / Giesekus)
The dimensional non-linear constitutive equation coupling Oldroyd-B, Phan-Thien-Tanner (PTT), and Giesekus models is:
$$ f_{\text{PTT}}(\boldsymbol{\tau}) \boldsymbol{\tau} + \lambda \overset{\triangledown}{\boldsymbol{\tau}} + \alpha \frac{\lambda}{\eta_p} (\boldsymbol{\tau} \cdot \boldsymbol{\tau}) = 2 \eta_p \mathbf{D} $$
where:
* $\lambda$ is the relaxation time, $\alpha$ is the Giesekus mobility parameter, and $\mathbf{D} = \frac{1}{2}(\nabla \mathbf{u} + \nabla \mathbf{u}^T)$ (with $(\nabla\mathbf{u})_{ij} = \partial u_i / \partial x_j$).
* $f_{\text{PTT}}(\boldsymbol{\tau}) = 1 + \varepsilon \frac{\lambda}{\eta_p} \operatorname{tr}(\boldsymbol{\tau})$ for **Linear PTT** (`--ptt-form linear`, default), or $\exp\!\left(\varepsilon \frac{\lambda}{\eta_p} \operatorname{tr}(\boldsymbol{\tau})\right)$ for **Exponential PTT** (`--ptt-form exp`).

Scaling by $\tau_{\text{ref}} = \frac{\eta_0 U_{\text{ref}}}{H_{\text{ref}}}$ and using $\mu_p^* = \frac{\eta_p}{\eta_0}$ yields the dimensionless form:
$$ f_{\text{PTT}}^*(\boldsymbol{\tau}^*) \boldsymbol{\tau}^* + Wi \overset{\triangledown}{\boldsymbol{\tau}^*} + \alpha \frac{Wi}{\mu_p^*} (\boldsymbol{\tau}^* \cdot \boldsymbol{\tau}^*) = 2 \mu_p^* \mathbf{D}^* $$
where $Wi = \lambda \frac{U_{\text{ref}}}{H_{\text{ref}}}$ is the **Weissenberg Number**, $f_{\text{PTT}}^* = 1 + \frac{\varepsilon Wi}{\mu_p^*} \operatorname{tr}(\boldsymbol{\tau}^*)$ (lPTT) or $\exp\!\left(\frac{\varepsilon Wi}{\mu_p^*} \operatorname{tr}(\boldsymbol{\tau}^*)\right)$ (ePTT).

---

### 3. Physical Scaling vs. Coordinate Normalization (Double Length-Scale Adimensionalization)

In confined geometries (like the 4-roll mill), the domain size $H_{\text{domain}} = 0.05 \text{ m}$ is often much larger than the local characteristic feature size, such as the roll radius $H_{\text{ref}} = R = 0.005 \text{ m}$.
To keep neural network inputs bounded in $[0, 1]^2$ while evaluating dimensionless numbers on local feature scales ($H_{\text{ref}} = 0.005 \text{ m}$):

1. **Coordinate Normalization**: Coordinates are scaled in the dataset by the domain height:
   $$ x_{\text{net}} = \frac{x_{\text{raw}} - x_{\text{min}}}{H_{\text{coord}}} \quad \in [0, 1] $$
   where $H_{\text{coord}} = 0.05 \text{ m}$.

2. **Physical Nondimensionalization**: Equations are scaled by the physical characteristic length scale:
   $$ x_{\text{phys}} = \frac{x_{\text{raw}} - x_{\text{min}}}{H_{\text{ref}}} \quad \in [0, 10] $$
   where $H_{\text{ref}} = 0.005 \text{ m}$.

3. **Stream Function Scaling**:
   $$ \psi_{\text{phys}} = \psi_{\text{net}} \cdot \left(\frac{H_{\text{coord}}}{H_{\text{ref}}}\right) $$

4. **Gradient Scaling**:
   $$ \nabla_{\text{phys}} = \nabla_{\text{net}} \cdot \left(\frac{H_{\text{ref}}}{H_{\text{coord}}}\right) = 0.1 \cdot \nabla_{\text{net}} $$

---

## References & Back-links
- [[Solvent_Viscosity_Non_Identifiability]] (Non-identifiability of eta_s and post-hoc evaluation of Re_phys)
- [[Adaptive_Nondimensionalization]] (Block-wise adaptive scaling protocol)
- [[Viscoelastic_Parameter_Identifiability]] (Parameter sensitivity and Run 010 autopsy)
- [[ViscoelasticNet]] (Unified rheological implementation)
- [[Viscoelastic_Fluids]] (Physical systems and domain dynamics)
- [[Viscoelastic_Residual_Scaling]] (Detailed PDE residual scaling and balancing analysis)
