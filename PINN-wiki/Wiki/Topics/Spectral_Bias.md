# Spectral Bias / Frequency Principle

## Overview
**Spectral Bias** (or **Frequency Principle**, Xu et al. 2019; Rahaman et al. 2019) is a fundamental phenomenon in Deep Learning where neural networks trained with gradient descent learn **low-frequency components** of a target function much faster than high-frequency details. In Physics-Informed Neural Networks (PINNs), this directly affects multiscale problems and steep elastic stress boundary layers near rollers ([[High_Weissenberg_Number_Problem]]).

## Theoretical Basis
The smoothness of the activation function governs the decay rate of the Fourier spectrum and the NTK eigenvalue decay: smooth activations penalize high-frequency modes, slowing convergence of sharp spatial gradients, while on inverse viscoelastic benchmarks (`2026-09-20`, `2026-09-26`) spectral bias acts as an implicit low-pass filter that suppresses local boundary spikes while preserving bulk parameter inversion.

## Mitigations in PINN Literature *(Not Implemented in `final_roll/`)*
- **Adaptive Activation Functions (LAA)**: Trainable scaling parameters inside activations to shift effective frequencies.
- **Multi-scale / Fourier Feature Embeddings**: Mapping $(x,y)$ through random Fourier features $\gamma(\mathbf{x}) = [\cos(2\pi B \mathbf{x}), \sin(2\pi B \mathbf{x})]$ to tune frequency bandwidths.
- **Production Approach in `final_roll/`**: Uses smooth `nn.SiLU` `[128] * 8` FCNs combined with two-stage precision (`Adam FP32 -> L-BFGS FP64`), where quasi-Newton curvature refinement mitigates slow high-frequency convergence.

## References
- [[High_Weissenberg_Number_Problem]]
- [[Sharma_et_al_Hyperparameter_Selection]]
- [[Staged_Precision_Strategy]]
