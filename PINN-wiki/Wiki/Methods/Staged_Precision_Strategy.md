# Method: Staged Precision Strategy

A two-precision numerical strategy (executed within each physical training phase) to balance exploration speed and scientific-grade convergence.

## Stage A: Fast Exploration (Adam @ FP32, TF32 Disabled)
- **Optimizer**: Adam (`ADAM_EPS = 1e-8` for network weights, `ADAM_EPS_PHYS = 1e-15` for scalar physical parameters).
- **Precision**: Strict IEEE-754 **FP32** with **TF32 explicitly disabled**.
- **Goal**: Rapid basin discovery and kinematic/rheological convergence.

> [!WARNING]
> **Global TF32 Deactivation**:
> On NVIDIA Ampere/Ada GPUs, TensorFloat-32 (TF32) truncates the FP32 mantissa from 23 bits to **10 bits** by default. Computing 2nd/3rd-order spatial derivatives via Autograd amplifies this truncation into an artificial noise floor of $\sim 10^{-3}$ that stalls inverse convergence.
> Therefore, `final_roll/src/train.py` and `train_4roll_main*.py` globally disable TF32:
> ```python
> torch.backends.cuda.matmul.allow_tf32 = False
> torch.backends.cudnn.allow_tf32 = False
> ```

## Stage B: Physical Refinement (L-BFGS @ FP64)
- **Optimizer**: L-BFGS (`lr=1.0`, `max_iter=1` per outer step, `max_eval=20`, `history_size=300`, `strong_wolfe`, `tolerance_grad=1e-16`, `tolerance_change=1e-16`).
- **Precision**: Scientific-grade **FP64** (`torch.float64`).
- **Goal**: Quasi-Newton convergence to machine-level residual balance and sharp parameter estimation.

## Implementation Details (`final_roll/src/utils.py` & `src/train.py`)
In `final_roll/`, `torch.set_default_dtype` remains `float32`; transitions execute **FP32 $\to$ FP64** before L-BFGS and **FP64 $\to$ FP32** (`convert_to_fp32`) when entering Phase 2 Adam, then back to **FP64** for Phase 2 L-BFGS:
```python
# final_roll/src/utils.py
data, physics = convert_to_fp64(model, physics, data)
# Internally calls model.double(), physics.double(), recursively casts tensors in data,
# and runs assert_fp64_integrity(model, physics, data) to block any silent FP32 downcasting.
```

## References
- [[Numerical_Hygiene_and_Phase2_Reforms]]
- [[Staged_Training_Procedure]]
- [[Viscoelastic_Training]]
