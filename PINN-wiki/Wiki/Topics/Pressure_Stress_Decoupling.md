# Topic: Pressure-Stress Decoupling

## Overview
In the fluid dynamics of complex and viscoelastic fluids, the total Cauchy stress tensor $\boldsymbol{\sigma}$ at any point is decomposed into isotropic and deviatoric components:

$$ \boldsymbol{\sigma} = -p \mathbf{I} + \mathbf{T} $$

1. **Isotropic (Spherical) Part**: $-p \mathbf{I}$, where $p$ is the hydrostatic (or thermodynamic) pressure and $\mathbf{I}$ is the identity tensor. This component acts uniformly in all directions and only affects volume change (compression or expansion) without changing the shape.
2. **Deviatoric (Extra-Stress) Part**: $\mathbf{T}$, representing shear stresses and normal stress differences. It is responsible for the deformation of shape (shear/flow).

For complex fluids, the extra-stress $\mathbf{T}$ is split into a Newtonian solvent contribution and a polymeric elastic contribution $\boldsymbol{\tau}$:

$$ \mathbf{T} = 2\eta_s \mathbf{D} + \boldsymbol{\tau} $$

where $\mathbf{D} = \frac{1}{2} \left( \nabla \mathbf{u} + (\nabla \mathbf{u})^T \right)$ is the rate-of-strain tensor and $\eta_s$ is the solvent viscosity.

### Physical and Mathematical Decoupling
The decoupling of the pressure $p$ and the polymeric stress $\boldsymbol{\tau}$ arises from the **incompressibility assumption** ($\nabla \cdot \mathbf{u} = 0$).

In an incompressible fluid:
- The pressure $p$ loses its thermodynamic connection to density (there is no equation of state linking them) and acts strictly as a **Lagrange multiplier** to enforce the divergence-free velocity constraint.
- The polymeric stress $\boldsymbol{\tau}$ depends entirely on the deformation history of the fluid. The constitutive equations (such as Oldroyd-B, Giesekus, or Phan-Thien-Tanner) govern the evolution of $\boldsymbol{\tau}$ as a function of the velocity gradient $\nabla \mathbf{u}$. **The pressure $p$ never appears in these constitutive equations.**

---

## Technical Implementation & Physical Details
In Physics-Informed Neural Networks (PINNs) such as [[ViscoelasticNet]], this physical decoupling is directly translated into the neural architecture and loss formulation to structure and stabilize the learning process:

* **Separate Outputs**: The neural network outputs separate fields for pressure $p$ and the independent components of the polymeric stress tensor $\boldsymbol{\tau}$ (e.g., $\tau_{xx}, \tau_{xy}, \tau_{yy}$).
* **Constitutive Loss**: The rheological/constitutive loss (e.g., Giesekus or Oldroyd-B residuals) penalizes the network based strictly on the relationship between $\boldsymbol{\tau}$ and velocity $\mathbf{u}$. This part of the optimization is entirely independent of $p$.
* **Momentum Conservation Loss**: The momentum conservation equation (generalized Navier-Stokes) is the only place where $p$ and $\boldsymbol{\tau}$ couple, as the gradient of the isotropic pressure must balance the divergence of the extra-stress and the inertial/viscous forces:

$$ \rho \frac{D\mathbf{u}}{Dt} = -\nabla p + \eta_s \nabla^2 \mathbf{u} + \nabla \cdot \boldsymbol{\tau} $$

This separation isolates the viscoelastic rheological response of the fluid from the isotropic pressure force balances, improving convergence and parameter identification.

---

## The Helmholtz-Hodge Pressure Inference Limit

In an incompressible flow, pressure $p$ is governed by the momentum equation:
$$ \nabla p = - Re_{\text{scale}} (\mathbf{u} \cdot \nabla \mathbf{u}) + \tilde{\eta}_s \nabla^2 \mathbf{u} + \nabla \cdot \boldsymbol{\tau} \equiv \mathbf{f}(\mathbf{u}, \boldsymbol{\tau}) $$

For a scalar field $p$ to exist such that the momentum residual is exactly zero, the vector field $\mathbf{f}$ must be conservative (irrotational). Mathematically, this requires:
$$ \nabla \times \mathbf{f} = 0 \quad \iff \quad \frac{\partial f_y}{\partial x} - \frac{\partial f_x}{\partial y} = 0 $$

### Helmholtz-Hodge Decomposition
According to the Helmholtz-Hodge theorem on a bounded, multi-connected domain $\Omega$ (the 5-connected Four-Roll Mill cavity with 4 internal cylinders), any vector field $\mathbf{f}$ can be orthogonally decomposed into a curl-free gradient, a divergence-free field tangent to the boundary ($\mathbf{g} \cdot \mathbf{n} = 0$ on $\partial\Omega$), and a harmonic component $\mathbf{h}$ ($\nabla\cdot\mathbf{h}=0, \nabla\times\mathbf{h}=0, \mathbf{h}\cdot\mathbf{n}=0$):
$$ \mathbf{f} = \nabla p_{\text{true}} + \mathbf{g} + \mathbf{h}, \quad \text{with } \nabla \cdot \mathbf{g} = 0 \text{ in } \Omega, \; \mathbf{g}\cdot\mathbf{n}=0 \text{ on } \partial\Omega $$
*(Without $\mathbf{g}\cdot\mathbf{n}=0$ on $\partial\Omega$, integration by parts leaves a non-zero boundary flux $\int_{\partial\Omega} p (\mathbf{g}\cdot\mathbf{n})\,dS$ and $L^2$-orthogonality fails.)*

Grouping $\mathbf{g}_{\text{tot}} = \mathbf{g} + \mathbf{h}$ (the non-gradient residual orthogonal to $\nabla p$), the momentum loss minimized by the PINN is:
$$ L_{\text{momentum}} = \frac{1}{2} \int_\Omega \|\nabla p - \mathbf{f}\|^2 d\Omega = \frac{1}{2} \int_\Omega \|\nabla(p - p_{\text{true}})\|^2 d\Omega + \frac{1}{2} \int_\Omega \|\mathbf{g}_{\text{tot}}\|^2 d\Omega $$

Since the pressure network `model_p` can only represent a gradient field ($\nabla \times \nabla p \equiv 0$), it can at best fit the conservative part $p_{\text{true}}$, reducing the first term to zero. The second term, representing the non-conservative component $\|\mathbf{g}_{\text{tot}}\|^2$, remains as a **constant residual bottleneck** as long as velocity $\mathbf{u}$ and stress $\boldsymbol{\tau}$ are rigidly frozen.

### Noise Amplification in Frozen Training
When $\mathbf{u}$ (or stream function $\psi$) and $\boldsymbol{\tau}$ are predicted by frozen, pre-trained neural networks, they inevitably contain small approximation errors (typically $0.5\% - 1\%$ L2 error). 
Because the term $\mathbf{f}$ contains high-order spatial derivatives (up to second-order derivatives of velocity $\mathbf{u}$, which translate to **third-order derivatives** of $\psi$):
* Numerical differentiation acts as a high-pass filter.
* Even tiny, smooth errors in $\psi$ are amplified dramatically in its third derivatives.
* This creates a substantial non-zero rotational component $\mathbf{g}$.
* Since `model_p` cannot fit this rotational noise, the momentum loss hits an artificial plateau. *(Note: in historical Run 010, the catastrophic $L_2(p) \approx 258\%$ failure resulted from a combination of frozen $\psi$ rotational mismatch, trainable $\eta_{\text{tot}}$ gauge-shortcut collapse $\eta_{\text{tot}}\downarrow \implies Re\uparrow$, and the structural non-identifiability of $\eta_s$; see [[Solvent_Viscosity_Non_Identifiability]].)*

### Resolution: Soft Anti-Drift vs Hard Freeze
To resolve the Helmholtz-Hodge bottleneck without allowing unconstrained velocity drift (when Phase 2 is enabled):
1. `model_psi` is unlocked in Phase 2 with a reduced learning rate (`0.1 * BASE_LR`, i.e., $LR_\psi = 2.5\times 10^{-4}$ for `BASE_LR = 2.5e-3`).
2. The network can be constrained by the [[Soft_Anti_Drift]] loss $\mathcal{L}_{\text{drift}} = \frac{\|\mathbf{u} - \mathbf{u}_{\text{ckpt}}\|^2}{\|\mathbf{u}_{\text{ckpt}}\|^2 + \epsilon}$ (`W_DRIFT` configurable).
3. This allows the micro-adjustments ($\Delta u / u \ll 0.1\%$) necessary to force $\mathbf{g} \to 0$ without destroying the kinematic profile discovered in Phase 1.

---

## References & Back-links
- [[Solvent_Viscosity_Non_Identifiability]] (Structural non-identifiability of $\eta_s$ and Run 010 reconciliation)
- [[Soft_Anti_Drift]] (Kinematic stabilization method)
- [[Viscoelasticity]] (Theoretical foundation)
- [[ViscoelasticNet]] (Multi-head PINN framework)
- [[Viscoelastic_Fluids]] (Physical benchmark systems)
- [[Staged_Training_Procedure]] (Multi-phase training implementation)
- [[Viscoelastic_Training]] (Experiment orchestration guide)
- [[Vorticity_and_Curl_Formulations]] (Archived curl/vorticity regularizer formulations)
