# Wiki Index

Welcome to the PINN-tesi LLM Wiki. This is a persistent, compounding knowledge base for research on Physics-Informed Neural Networks.

## Core Navigation
- [[01_Log|Activity Log]]
- [[Daily_Logs|Daily Logs Index]]
- [Literature Catalog](#literature-catalog)
- [Thematic Topics](#thematic-topics)
- [Technical Methods](#technical-methods)
- [Physical Systems](#physical-systems)

---

## Daily Logs
- [[2026-09-26]]: Coda Batch Multi-Modello, Studio di Mesh Inverso (Giesekus 5k -> 12k -> 52k) e Resilienza Parametrica Oldroyd-B ad Alto Weissenberg ($\lambda=1.2\,\mathrm{s}, Wi=2.00$)
- [[2026-09-23]]: Degenerazione Strutturale PTT vs Oldroyd-B ad Alto Weissenberg ($Wi=1.67$) e Legge del Tempo di Rilassamento Efficace
- [[2026-09-21]]: Prima Inversione Modello di Giesekus, Sensibilità Parametrica di $\alpha$ e Suite Dataset ad Alta Elasticità
- [[2026-09-20]]: Studio di Convergenza Multi-Mesh PINN e Primato della Mesh Ultraleggera 5k
- [[2026-09-19]]: Parametrizzazione Vincolata e Guess Ottimali ($\alpha=0.25, \varepsilon=0.25$), Cosine Annealing Sincronizzato e Teorema di Non-Identificabilità di $\eta_s$
- [[2026-09-18]]: Studio di Convergenza Mesh (COMSOL vs PINN), Inclusione Modelli Giesekus/PTT e Setup Batch Runner

## Literature Catalog
- [[Bird_Stewart_Lightfoot_Transport_Phenomena]]: Foundational treatise on momentum and transport phenomena
- [[Deen_Analysis_of_Transport_Phenomena]]: Advanced transport analysis, scaling, stream function, and vorticity transport
- [[Bird_Armstrong_Hassager_Dynamics_of_Polymer_Liquids]]: Standard treatise on polymer fluid mechanics and constitutive laws (Oldroyd-B, Giesekus, PTT)
- [[Owens_Phillips_Computational_Rheology]]: Computational methods for viscoelastic flows, HWNP, log-conformation, and 4-roll mill
- [[Oldroyd_1950_Rheological_Equations_of_State]]: Seminal paper on material frame indifference, upper-convected rates, and Oldroyd-B
- [[Thakur_et_al_ViscoelasticNet]]: Stress discovery in viscoelastic flows
- [[Wang_et_al_Gradient_Pathologies]]: Gradient flow pathologies and learning rate annealing in PINNs
- [[Bischof_Kraus_Multi_Objective_Loss_Balancing]]: Multi-objective loss balancing and ReLoBRaLo algorithm
- [[Klaudio_Peqini_PINNs]]: PINN fundamentals presentation
- [[Hazra_et_al_Convective_Heat_Transfer]]: Inverse heat transfer in jet cooling
- [[Sharma_et_al_Hyperparameter_Selection]]: PINN hyperparameter optimization study (including SDF and integral loss scaling)
- [[Giesekus_Viscosity_Model]]: Advanced viscosity model for shear-thinning
- [[Viscoelastic_Modeling_Lecture]]: Comprehensive lecture on non-Newtonian fluids

## Thematic Topics
- [[Activation_Functions]]: SiLU (production), Tanh, GELU, and ReLU second/third-derivative pathologies
- [[PINN_Fundamentals]]: Core theory and loss structure
- [[Sampling_Strategies]]: `[LEGACY / LITERATURE]` Sobol, SAR, and Overlap management
- [[Loss_Functions]]: Static phase weights, variance normalization, `tau_scale_vec`, and legacy strategies
- [[Inverse_Problems]]: Parameter identification and law discovery
- [[Nondimensionalization]]: Viscous scaling (`*` = dimensionless), fixed $\eta_0$, and double length-scale mapping
- [[Fluid_Dynamics]]: Navier-Stokes and complex flow modeling
- [[Viscoelasticity]]: Theory, creep, stress relaxation, and Linear / Quasi-linear (UCM, Oldroyd-B) / Nonlinear (Giesekus, PTT) taxonomy
- [[Pressure_Stress_Decoupling]]: Physical decoupling of pressure and extra-stress and Helmholtz-Hodge decomposition
- [[Spectral_Bias]]: Frequency-dependent learning behavior of DNNs
- [[Pressure_Scaling_Issues]]: Analysis of gradient starvation and why `scale_mom = 1.0` preserves coupling
- [[Viscoelastic_Parameter_Identifiability]]: Parameter sensitivity, SVD conditioning, PTT effective relaxation degeneracy, and HWNP bulk decay
- [[Solvent_Viscosity_Non_Identifiability]]: Practical & structural non-identifiability of solvent viscosity ($\eta_s$) in the Four-Roll Mill
- [[Upper_Convected_Time_Derivative]]: Analytical tensor expansion of the frame-invariant convective rate of stress
- [[High_Weissenberg_Number_Problem]]: Extensional singularities, boundary layer scaling (Oldroyd-B vs Giesekus vs PTT), and inverse PINN smoothing

## Technical Methods
- [[FCN]]: Constant-width `[128]*8` SiLU `CombinedModel` architecture (and legacy tapered heat benchmarks)
- [[Dynamic_Weighting]]: `[LEGACY — Prep-tests]` Learning rate annealing and ReLoBRaLo
- [[Cosine_Annealing_LR]]: Synchronized Phase 1 cosine annealing (`2.5e-3 -> 2.5e-6`) and Phase 2 `LambdaLR`
- [[Staged_Precision_Strategy]]: Hybrid FP32 (TF32 disabled) / FP64 (`convert_to_fp64`) training
- [[Staged_Training_Procedure]]: Decoupled multi-phase training strategy (Phase 1 active default; Phase 2 optional)
- [[Soft_Anti_Drift]]: Mobile `model_psi` stabilization (`0.1 * BASE_LR`) resolving the Helmholtz-Hodge bottleneck
- [[Adaptive_Nondimensionalization]]: Gauge invariance proof, `1e-6` guardrail, and `[PROPOSED — NOT IMPLEMENTED]` EMA block updates
- [[DeepXDE]]: `[LITERATURE ONLY]` Multi-backend PIML library (unused in project)
- [[Sobolev_Regularization]]: Derivative supervision for stream function kinematics
- [[Integral_Loss_Scaling]]: `[THEORY — NOT IMPLEMENTED]` Volume-proportional loss balancing
- [[ViscoelasticNet]]: Unified multi-head constitutive framework (`CombinedModel`, Oldroyd-B / Giesekus / lPTT / ePTT)
- [[Log_Conformation_Tensor]]: `[LITERATURE ONLY]` Variable transformation for high Weissenberg numbers
- [[Mesh_Convergence_Protocol]]: COMSOL grid independence (`5k–125k`), worst-case principle, and full-batch PINN transfer
- [[Viscoelastic_Metrics]]: 6-field $L_2$ evaluation, shared 5% Euclidean norm mask, and diagnostic error maps
- [[Loss_History_Tracking]]: `SimpleHistory`, TensorBoard, `metrics_summary.json`, `inverse_runs.{csv,md}`, and legacy EMA
- [[GPU_Optimization]]: Active `precompute_stress_divergence`, autograd gating, dynamic VRAM chunking, and legacy `Prep-tests/` notes
- [[VRAM_Optimization]]: `get_optimal_chunk_size` 80% probe, chunked gradient accumulation, Schwarz `v_yy = -u_yx`
- [[COMSOL_Boundary_Extraction]]: Explicit Selections (`Walls`, `Roll1–4`, `PressurePoint`) and `.mphtxt` + `cKDTree` extraction
- [[Pressure_Point_Anchoring]]: Algebraic hard pressure anchoring in `CombinedModel.pressure()` and fallback strategy
- [[Viscoelastic_Residual_Scaling]]: Unit momentum scale (`scale_mom = 1.0`) and per-component `tau_scale_vec`
- [[Postprocessing_and_Evaluation]]: Standalone checkpoint restoration, metric evaluation, and diagnostic plot generation
- [[Lasso_Regularization]]: `[PROPOSED — NOT IMPLEMENTED]` $L_1$ regularization for parsimonious model discovery
- [[MLS_Derivatives_Pressure]]: `[ARCHIVED]` Moving Least Squares spatial derivatives with local `[-1, 1]` scaling
- [[Numerical_Hygiene_and_Phase2_Reforms]]: TF32 off, Adam EPS (`1e-8`/`1e-15`), gradient clipping, FP64 guards, hard anchoring, and Leray $\rho_{id}$
- [[Vorticity_and_Curl_Formulations]]: `[ARCHIVED / ABANDONED]` Consolidated curl/vorticity attempts (`train_4roll_main_curl.py`, vorticity reg., zero-stress BC)
- [[Active_Learning_DoE]]: 7D GP-ARD Level Set Estimation (Straddle + Kriging Believer + LOO-CV + cost-aware)

## Physical Systems
- [[Viscoelastic_Fluids]]: Non-Newtonian 4-Roll Mill physics and constitutive equations (`final_roll/`)
- [[Viscoelastic_Training]]: Viscoelastic PINN Training & Architecture (Active Experiment Guide)
- [[Analisi geometria in tubo semplice]]: `[LEGACY — Poiseuille 1D]` Identifiability limits in 1D channel flow
- [[CSTR_Modeling]]: `[LEGACY — Prep-tests]` Non-isothermal reactor analysis
- [[Harmonic_Oscillator]]: `[LEGACY — Prep-tests]` 1D damped oscillator benchmark
- [[Heat2D_Analysis]]: `[LEGACY — Prep-tests]` 2D Laplace heat transfer benchmark
