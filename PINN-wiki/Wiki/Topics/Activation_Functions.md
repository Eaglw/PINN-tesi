# Topic: Activation Functions

The choice of activation function is critical for PINN stability, especially for higher-order derivatives.

## Common Functions
- **Tanh**: Standard for small networks; provides a "natural brake" due to its limited range `[-1, 1]`.
- **GELU**: Highly stable for deep networks; no upper saturation helps gradient flow.
- **SiLU (Swish)**: Often the **best performer** for second- and third-order PDEs (as validated in [[Sharma_et_al_Hyperparameter_Selection]]) due to the $C^\infty$ regularity of its higher derivatives. **Used in production** across all `FCN` heads (`HIDDEN_LAYERS = [128] * 8`) in `final_roll/train_4roll_main.py`.

## Functions to Avoid in Deep PINNs
- **ReLU**: **Primary pathology**: being piecewise linear, $\text{ReLU}''(x) = 0$ almost everywhere, which annihilates second-order diffusive terms ($\nabla^2 \mathbf{u}$) and third-order stream-function derivatives ($\nabla^2 \partial_y\psi$); additionally, its derivative is zero for negative inputs, causing dead neurons.
- **SELU**: Prone to exploding gradients in very deep PINN architectures.

## Learnable Adaptive Activations (LAA)
*(Theoretical / Not implemented in `final_roll/`)*: Introduced in the literature to capture sharp gradients or slow variations via $f(x) = \sigma(a \cdot x)$, where $a$ is a learnable scaling parameter. Not used in the Four-Roll Mill production solver.

## References
- [[FCN]], [[Sharma_et_al_Hyperparameter_Selection]]
