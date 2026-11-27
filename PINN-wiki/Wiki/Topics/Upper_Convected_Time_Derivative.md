# Topic: Upper-Convected Time Derivative (UCTD)

## Mathematical Definition & Velocity Gradient Convention

For a symmetric second-order extra-stress tensor $\boldsymbol{\tau}$, the **Upper-Convected (Oldroyd) Time Derivative** $\overset{\triangledown}{\boldsymbol{\tau}}$ ensures **material frame indifference (objectivity)**.

Using the **Jacobian convention** adopted in `final_roll/src/physics.py` and in the thesis (`Latex/Chapters/2.Fluid-dynamics.tex`), where:
$$(\nabla \mathbf{u})_{ij} \equiv \frac{\partial u_i}{\partial x_j}$$
the upper-convected time derivative is defined as:
$$\overset{\triangledown}{\boldsymbol{\tau}} = \frac{\partial \boldsymbol{\tau}}{\partial t} + (\mathbf{u} \cdot \nabla)\boldsymbol{\tau} - (\nabla \mathbf{u})\boldsymbol{\tau} - \boldsymbol{\tau}(\nabla \mathbf{u})^T$$
*(Note: In Bird, Armstrong & Hassager's transpose convention $(\nabla \mathbf{u})_{\text{BAH},ij} = \partial u_j / \partial x_i$, the stretching/rotation terms appear algebraically as $-(\nabla\mathbf{u})_{\text{BAH}}^T\boldsymbol{\tau} - \boldsymbol{\tau}(\nabla\mathbf{u})_{\text{BAH}}$; both yield the exact same componentwise Cartesian equations.)*

### Componentwise Expansion in 2D Cartesian Coordinates

For a 2D incompressible velocity field $\mathbf{u} = (u, v)$ and symmetric polymeric extra-stress tensor:
$$\boldsymbol{\tau} = \begin{bmatrix} \tau_{xx} & \tau_{xy} \\ \tau_{xy} & \tau_{yy} \end{bmatrix}$$
the componentwise expressions are:
$$\overset{\triangledown}{\tau}_{xx} = \frac{\partial \tau_{xx}}{\partial t} + u\frac{\partial \tau_{xx}}{\partial x} + v\frac{\partial \tau_{xx}}{\partial y} - 2\frac{\partial u}{\partial x}\tau_{xx} - 2\frac{\partial u}{\partial y}\tau_{xy}$$
$$\overset{\triangledown}{\tau}_{yy} = \frac{\partial \tau_{yy}}{\partial t} + u\frac{\partial \tau_{yy}}{\partial x} + v\frac{\partial \tau_{yy}}{\partial y} - 2\frac{\partial v}{\partial x}\tau_{xy} - 2\frac{\partial v}{\partial y}\tau_{yy}$$
$$\overset{\triangledown}{\tau}_{xy} = \frac{\partial \tau_{xy}}{\partial t} + u\frac{\partial \tau_{xy}}{\partial x} + v\frac{\partial \tau_{xy}}{\partial y} - \frac{\partial u}{\partial x}\tau_{xy} - \frac{\partial u}{\partial y}\tau_{yy} - \frac{\partial v}{\partial x}\tau_{xx} - \frac{\partial v}{\partial y}\tau_{xy}$$
*(Note: Because $\frac{\partial u}{\partial x} + \frac{\partial v}{\partial y} = 0$ is satisfied identically by the stream function $\psi$, the diagonal terms in $\overset{\triangledown}{\tau}_{xy}$ cancel: $-\left(\frac{\partial u}{\partial x} + \frac{\partial v}{\partial y}\right)\tau_{xy} = 0$, though the explicit general form is retained in `physics.py`.)*

---

## Steady-State Implementation in `final_roll/src/physics.py`

In steady-state 2D dimensionless form (`*` denoting dimensionless quantities), $\frac{\partial \boldsymbol{\tau}^*}{\partial t^*} = \mathbf{0}$ and `Physics.compute_residuals()` in `final_roll/src/physics.py` computes (`upper_xx`, `upper_yy`, `upper_xy`):
$$\overset{\triangledown}{\tau}_{xx}^* = u^* \frac{\partial \tau_{xx}^*}{\partial x^*} + v^* \frac{\partial \tau_{xx}^*}{\partial y^*} - 2 u_{x^*}^* \tau_{xx}^* - 2 u_{y^*}^* \tau_{xy}^*$$
$$\overset{\triangledown}{\tau}_{yy}^* = u^* \frac{\partial \tau_{yy}^*}{\partial x^*} + v^* \frac{\partial \tau_{yy}^*}{\partial y^*} - 2 v_{x^*}^* \tau_{xy}^* - 2 v_{y^*}^* \tau_{yy}^*$$
$$\overset{\triangledown}{\tau}_{xy}^* = u^* \frac{\partial \tau_{xy}^*}{\partial x^*} + v^* \frac{\partial \tau_{xy}^*}{\partial y^*} - u_{x^*}^* \tau_{xy}^* - u_{y^*}^* \tau_{yy}^* - v_{x^*}^* \tau_{xx}^* - v_{y^*}^* \tau_{xy}^*$$

Setting $\alpha = 0$ and $\varepsilon = 0$ in the unified constitutive residuals (`f_txx`, `f_tyy`, `f_txy`) recovers the dimensionless Oldroyd-B polymeric equation:
$$\boldsymbol{\tau}^* + Wi \overset{\triangledown}{\boldsymbol{\tau}^*} = 2 \mu_p^* \mathbf{D}^*$$

---

## Why Use the Upper-Convected Time Derivative?

| Property | Physical & Mathematical Benefit |
|---|---|
| **Frame objectivity** | Constitutive law is invariant under time-dependent rigid-body rotation/translation of the observer |
| **Material frame tracking** | Accounts for stretching and rotation of fluid elements under $\nabla \mathbf{u}$ |
| **Polymer physics** | Naturally captures stress advection ($\mathbf{u}\cdot\nabla\boldsymbol{\tau}$) and first normal-stress differences ($N_1$) |

---

## References & Back-links
- [[Oldroyd_1950_Rheological_Equations_of_State]]
- [[Bird_Armstrong_Hassager_Dynamics_of_Polymer_Liquids]]
- [[ViscoelasticNet]]
- [[Viscoelasticity]]
- [[Giesekus_Viscosity_Model]]
- [[Inverse_Problems]]
