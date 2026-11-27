# [LEGACY — `Prep-tests/`] System: Harmonic Oscillator

> [!NOTE] Benchmark Storico (`Prep-tests/`)
> Studio propedeutico preliminare sull'oscillatore armonico smorzato 1D, archiviato in `Prep-tests/` (note storiche in `PINN-wiki/archive/early_notes/Maurizio_Harmonic_Oscillator.md`).

## Overview
The 1D Damped Harmonic Oscillator is governed by:
$$ m \frac{d^2x}{dt^2} + \mu \frac{dx}{dt} + kx = 0 $$
where $m$ is mass, $\mu$ is the damping coefficient, and $k$ is the spring constant.

## Technical Implementation (`Prep-tests/`)
- **Direct & Inverse Discovery**: Solving from $x(0)=1, \dot{x}(0)=0$ or identifying $(\mu, k)$ from noisy/sparse data.
- **Activation Functions**: `SiLU` and `GELU` preferred over `Tanh`.
- **Underdamped Regularization**: Soft constraint keeping the system underdamped ($\mu < 2\sqrt{mk}$, or $\mu < 2\sqrt{k}$ for unit mass $m=1$):
  $$ \mathcal{L}_{\text{reg}} = \operatorname{relu}\!\left(\mu - 2\sqrt{mk}\right)^2 $$
- **Optimizer Staging**: Adam followed by L-BFGS refinement.

## References
- [[Klaudio_Peqini_PINNs]]
- [[FCN]]
