# System: Viscoelastic Fluids

Modeling of complex fluids that exhibit both viscous and elastic characteristics.

## Governing Equations
*(Notation convention: `*` ALWAYS denotes dimensionless quantities; bare symbols denote dimensional quantities.)*

The primary production system is the **2D Four-Roll Mill** (`final_roll/`), while **1D Channel Flow** serves as a historical toy model (whose identifiability limitations are documented in [[Analisi geometria in tubo semplice]]).
1. **Conservation of Mass**: Automatically satisfied via the stream function formulation ($\nabla^* \cdot \mathbf{u}^* = 0$).
2. **Conservation of Momentum** (`scale_mom = 1.0`, fixed reference scale $\eta_0$):
   $$ Re_{\text{scale}} (\mathbf{u}^* \cdot \nabla^* \mathbf{u}^*) + \nabla^* p^* = \mu_s^* \nabla^{*2} \mathbf{u}^* + \nabla^* \cdot \boldsymbol{\tau}^* $$
   where $Re_{\text{scale}} = \frac{\rho U_{\text{ref}} H_{\text{ref}}}{\eta_0}$ and $\mu_s^* = \frac{\mu_s}{\eta_0}$.
3. **Unified Constitutive Equations (Oldroyd-B / lPTT / ePTT / Giesekus)**:
   $$ f_{\text{PTT}}^*(\boldsymbol{\tau}^*) \boldsymbol{\tau}^* + Wi \overset{\triangledown}{\boldsymbol{\tau}^*} + \frac{\alpha Wi}{\mu_p^*} (\boldsymbol{\tau}^* \cdot \boldsymbol{\tau}^*) = 2 \mu_p^* \mathbf{D}^* $$
   where $Wi = \lambda \frac{U_{\text{ref}}}{H_{\text{ref}}}$ is the Weissenberg number, $\mu_p^* = \frac{\mu_p}{\eta_0}$, $\alpha \in [0, 0.5]$ is the Giesekus mobility, $\varepsilon \ge 0$ is the PTT extensibility, and:
   - **Linear PTT (`--ptt-form linear`, default)**: $f_{\text{PTT}}^* = 1 + \frac{\varepsilon Wi}{\mu_p^*} \operatorname{tr}(\boldsymbol{\tau}^*)$
   - **Exponential PTT (`--ptt-form exp`)**: $f_{\text{PTT}}^* = \exp\!\left(\frac{\varepsilon Wi}{\mu_p^*} \operatorname{tr}(\boldsymbol{\tau}^*)\right)$ (clamped at exponent `50.0` for numerical safety).

### Component-wise Residuals (2D PINN in `final_roll/src/physics.py`)
For a steady 2D flow field $(u^*, v^*)$ and dimensionless stress components $(\tau_{xx}^*, \tau_{xy}^*, \tau_{yy}^*)$ (with $(\nabla\mathbf{u})_{ij} = \partial u_i/\partial x_j$), the residuals normalized per-component by `tau_scale_vec = [s_xx, s_xy, s_yy]` are:

#### 1. Normal Stress $f_{\tau_{xx}}$:
$$ f_{\tau_{xx}} = \frac{1}{s_{xx}} \left[ f_{\text{PTT}}^* \tau_{xx}^* + Wi \left( u^* \partial_{x^*} \tau_{xx}^* + v^* \partial_{y^*} \tau_{xx}^* - 2 \partial_{x^*} u^* \tau_{xx}^* - 2 \partial_{y^*} u^* \tau_{xy}^* \right) + \frac{\alpha Wi}{\mu_p^*}(\tau_{xx}^{*2} + \tau_{xy}^{*2}) - 2 \mu_p^* \partial_{x^*} u^* \right] $$

#### 2. Shear Stress $f_{\tau_{xy}}$:
$$ f_{\tau_{xy}} = \frac{1}{s_{xy}} \left[ f_{\text{PTT}}^* \tau_{xy}^* + Wi \left( u^* \partial_{x^*} \tau_{xy}^* + v^* \partial_{y^*} \tau_{xy}^* - \partial_{x^*} u^* \tau_{xy}^* - \partial_{y^*} u^* \tau_{yy}^* - \partial_{x^*} v^* \tau_{xx}^* - \partial_{y^*} v^* \tau_{xy}^* \right) + \frac{\alpha Wi}{\mu_p^*}\tau_{xy}^*(\tau_{xx}^* + \tau_{yy}^*) - \mu_p^* ( \partial_{y^*} u^* + \partial_{x^*} v^* ) \right] $$

#### 3. Normal Stress $f_{\tau_{yy}}$:
$$ f_{\tau_{yy}} = \frac{1}{s_{yy}} \left[ f_{\text{PTT}}^* \tau_{yy}^* + Wi \left( u^* \partial_{x^*} \tau_{yy}^* + v^* \partial_{y^*} \tau_{yy}^* - 2 \partial_{x^*} v^* \tau_{xy}^* - 2 \partial_{y^*} v^* \tau_{yy}^* \right) + \frac{\alpha Wi}{\mu_p^*}(\tau_{xy}^{*2} + \tau_{yy}^{*2}) - 2 \mu_p^* \partial_{y^*} v^* \right] $$

## PINN Approach (`final_roll/` Framework)
As inspired by [[Thakur_et_al_ViscoelasticNet]] and substantially evolved in `final_roll/`:
- **Staged Inversion (Default Production = Phase 1 Active, Phase 2 Optional/Off by Default)**: Kinematics and rheological parameters ($\lambda, \mu_p, \alpha, \varepsilon$) are discovered in Phase 1 (`40k Adam + 10k L-BFGS` from scratch, or `20k+5k` via `--transfer-ckpt`) with momentum off (`w_mom = 0`). When Phase 2 is enabled, hydrodynamic pressure $p(x, y)$ is reconstructed with mobile $\psi$ ([[Soft_Anti_Drift]]) and algebraic [[Pressure_Point_Anchoring]], while solvent viscosity $\mu_s$ is structurally non-identifiable from velocity/stress measurements in this geometry (see [[Solvent_Viscosity_Non_Identifiability]]).
- **Direct Coupled Solver (`train_direct_kaggle.py`)**: For forward problems with known parameters, a monolithic coupled solver (`STAGED_TRAINING=False`, `W_DATA=0`, `W_BC=50.0`, `USE_ROLL_STRESS_BC=False`, `ETA_0=1.0`) is available.
- **Autonomous Model Discovery**: Initializing $\alpha_{\text{guess}} = 0.25$ and $\varepsilon_{\text{guess}} = 0.25$ allows the PINN to autonomously collapse or confirm non-linear constitutive terms.

## Primary Benchmark: Four-Roll Mill
The core experimental geometry is the Taylor Four-Roll Mill ($L \times H = 50\text{ mm} \times 50\text{ mm}$, roll radii $H_{\text{ref}} = R = 5\text{ mm}$):
- **Flow Physics**: Steady 2D flow creating a central hyperbolic stagnation point with planar extensional strain surrounded by high-shear regions near the four counter-rotating cylinders.
- **Identifiability Advantage in Phase 1**: Unlike 1D channel flow (where $\lambda$ and $\mu_p$ decouple degenerately due to lack of longitudinal strain), the mixed shear/extensional kinematics provide an SVD condition number $\kappa \approx 1.34$, enabling recovery of $(\lambda, \mu_p)$ (see [[Viscoelastic_Parameter_Identifiability]]).
- **Solvent Viscosity Invariance**: Parametric cutline sweeps prove that varying $\mu_s$ leaves $\mathbf{u}$ and $\boldsymbol{\tau}$ practically invariant at low $Wi$, establishing that $\mu_s$ cannot be identified without external torque or pressure measurements (see [[Solvent_Viscosity_Non_Identifiability]]).
- **Grid Independence**: COMSOL FEM datasets spanning 6 resolutions (`5k, 12k, 29k, 52k, 88k, 125k` nodes) validated via the [[Mesh_Convergence_Protocol]]. Light `5k` meshes yield $<1\%$ parameter error on Oldroyd-B, whereas finer `52k` meshes improve Giesekus quadratic boundary-layer sensitivity ($\alpha$).

## Historical Note: Oldroyd-B Channel Flow
In earlier exploratory stages (`Prep-tests/`), stationary Poiseuille flow was evaluated. As proven in [[Analisi geometria in tubo semplice]], fully developed 1D channel flow makes convective transport zero and leaves $\lambda$ unidentifiable from velocity alone. This led directly to the adoption of the Four-Roll Mill as the definitive scientific benchmark.

## Training Implementation & Architecture
For the complete technical specification of the neural network architectures, staged training orchestration, and boundary conditions, refer to the dedicated experiment guide: [[Viscoelastic_Training]].

## Challenges
- **Numerical Instability (HWNP)**: High Weissenberg numbers and sub-millimetric elastic boundary layers near rotating cylinders create sharp stress gradients ([[High_Weissenberg_Number_Problem]]).
- **Collinearity & Regime Degeneracy**: In boundary-supervised high-$Wi$ PTT flows, $\varepsilon$ collapses toward an equivalent Oldroyd-B fluid with effective relaxation time $\lambda_{\text{eff}}$ along a constant elastic modulus $G = \mu_p/\lambda$ valley.

## Related
- **Literature**: [[Thakur_et_al_ViscoelasticNet]], [[Bird_Armstrong_Hassager_Dynamics_of_Polymer_Liquids]], [[Owens_Phillips_Computational_Rheology]]
- **Topics**: [[Solvent_Viscosity_Non_Identifiability]], [[Viscoelasticity]], [[Fluid_Dynamics]], [[Inverse_Problems]], [[Pressure_Stress_Decoupling]], [[High_Weissenberg_Number_Problem]]
- **Systems/Experiments**: [[Viscoelastic_Training]]
