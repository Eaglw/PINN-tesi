# Topic: Viscoelasticity

## Overview
Viscoelasticity is the study of materials (especially polymeric liquids and melts) that exhibit both viscous (dissipative) and elastic (energy-storing) characteristics when undergoing deformation. Unlike purely Newtonian fluids or Hookean solids, viscoelastic liquids exhibit memory effects, normal stress differences ($N_1, N_2$), **creep**, and **stress relaxation**.

Core concepts and dimensionless numbers:
- **Elasticity**: Modeled conceptually as springs (Hooke's Law, shear modulus $G = \eta_p/\lambda$).
- **Viscosity**: Modeled conceptually as dashpots (Newton's Law: $\boldsymbol{\tau}_s = 2\eta_s \mathbf{D}$).
- **Weissenberg Number ($Wi$)**: Ratio of elastic to viscous forces in steady shear/extensional flows:
  $$Wi = \lambda \dot{\gamma}_{\text{ref}} = \lambda \frac{U_{\text{ref}}}{H_{\text{ref}}}$$
- **Deborah Number ($De$)**: Ratio of relaxation time to characteristic process/observation time ($De = \lambda / t_{\text{flow}}$).

### Fundamental Time-Dependent Responses
- **Creep**: Time-dependent strain growth $\gamma(t)$ under an instantaneously applied constant shear stress $\tau_0$. For viscoelastic liquids, creep is quantified via the **shear creep compliance** $J(t) = \gamma(t)/\tau_0$, which shows an instantaneous elastic jump, delayed viscoelastic compliance, and steady-state viscous flow at long times ($t \gg \lambda$).
- **Stress Relaxation**: Time-dependent decay of stress $\tau(t)$ following a sudden step strain $\gamma_0$ held constant ($\dot{\gamma} = 0$ for $t > 0$). For a linear Maxwell element, stress decays exponentially according to the relaxation modulus:
  $$G(t) = \frac{\tau(t)}{\gamma_0} = G_0 e^{-t/\lambda}$$
  where $\lambda$ is the relaxation time.

---

## Constitutive Models in PINNs
In the context of PINNs, viscoelasticity is modeled by incorporating differential constitutive equations into the loss function:
- **Linear (Small-Strain 1D)**: Maxwell, Kelvin-Voigt, and Zener (Standard Linear Solid) models.
- **Quasi-Linear (Frame-Invariant, Linear in $\boldsymbol{\tau}$)**:
  - **UCM (Upper-Convected Maxwell)**: Simplest frame-invariant differential model ($\boldsymbol{\tau} + \lambda \overset{\triangledown}{\boldsymbol{\tau}} = 2\eta_p \mathbf{D}$), assumes zero solvent viscosity and constant shear viscosity.
  - **Oldroyd-B**: Adds a Newtonian solvent stress $\boldsymbol{\tau}_s = 2\eta_s \mathbf{D}$ to a UCM polymeric stress $\boldsymbol{\tau}$, yielding constant shear viscosity $\eta_0 = \eta_s + \eta_p$ and unbounded extensional viscosity at $\dot{\varepsilon} \to 1/(2\lambda)$ (see [[High_Weissenberg_Number_Problem]]).
- **Nonlinear (in $\boldsymbol{\tau}$)**:
  - **Giesekus**: Adds a quadratic stress term $\frac{\alpha\lambda}{\eta_p}(\boldsymbol{\tau}\cdot\boldsymbol{\tau})$ ($\alpha \in [0, 0.5]$) modeling anisotropic drag, shear-thinning, non-zero $N_2$, and bounded extensional viscosity.
  - **Phan-Thien–Tanner (PTT)**: Introduces a trace-dependent relaxation multiplier $f(\operatorname{tr}\boldsymbol{\tau})\boldsymbol{\tau}$ (linear `lPTT` or exponential `ePTT`) capturing polymer network junction destruction and finite extensibility.

The central challenge in PINN implementations (e.g., [[ViscoelasticNet]]) is coupling momentum conservation with these constitutive equations, requiring multi-head architectures to separate velocity ($\psi$), pressure ($p$), and stress ($\boldsymbol{\tau}$) via [[Pressure_Stress_Decoupling]].

---

## References
- [[Bird_Armstrong_Hassager_Dynamics_of_Polymer_Liquids]]
- [[Owens_Phillips_Computational_Rheology]]
- [[Oldroyd_1950_Rheological_Equations_of_State]]
- [[Upper_Convected_Time_Derivative]]
- [[Pressure_Stress_Decoupling]]
- [[High_Weissenberg_Number_Problem]]
- [[Viscoelastic_Fluids]]
- [[Giesekus_Viscosity_Model]]
- [[Viscoelastic_Modeling_Lecture]]
