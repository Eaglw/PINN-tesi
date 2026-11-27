# Method: Fully Connected Network (FCN)

## Overview
A Fully Connected Network (FCN / Multi-Layer Perceptron) maps spatial coordinates $(x, y) \in [0, 1]^2$ to continuous physical fields whose spatial derivatives are evaluated analytically via `torch.autograd`.

---

## Technical Implementation in Production (`final_roll/src/train.py`)
- **Viscoelastic Four-Roll Mill (`CombinedModel`)**: Decouples the physical fields into three independent constant-width FCN sub-networks (`HIDDEN_LAYERS = [128] * 8`, `nn.SiLU` activations, Xavier normal initialization with `'relu'` gain for SiLU):
  - **`model_psi` ($2 \to 1$)**: Scalar stream function $\psi$, yielding $\nabla\cdot\mathbf{u}\equiv 0$ identically.
  - **`model_p` ($2 \to 1$)**: Scalar pressure $p$ with **zero-initialized final layer** (`initialize_last_layer_zero()`) and **algebraic hard anchoring** (`hard_anchor=True`, [[Pressure_Point_Anchoring]]).
  - **`model_tau` ($2 \to 3$)**: Extra-stress components $(\tau_{xx}, \tau_{xy}, \tau_{yy})$ with **zero-initialized final layer** and **per-component vector scaling buffer** `tau_scale` of shape `(1, 3)`.

---

## [LEGACY — `Prep-tests/` Benchmarks]
- **Harmonic Oscillator (`[[Harmonic_Oscillator]]`)**: 1D FCN mapping time $t \to u(t)$ using `nn.GELU` activations and L-BFGS.
- **2D Heat Transfer — Tapered Architectures (`[[Heat2D_Analysis]]`)**: Early Heat2D experiments used **funnel / tapered architectures** (e.g., `[2, 120, 120, 100, 80, 60, 40, 20, 1]`) under the hypothesis of progressive feature compression toward scalar outputs. In the viscoelastic Four-Roll Mill solver (`final_roll/`), tapered widths were replaced by constant-width `[128] * 8` networks to preserve representational capacity for third-order spatial derivatives.

## References
- [[Viscoelastic_Training]]
- [[ViscoelasticNet]]
- [[Activation_Functions]]
- [[Thakur_et_al_ViscoelasticNet]]
