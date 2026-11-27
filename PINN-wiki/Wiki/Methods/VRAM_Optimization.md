# Method: VRAM Optimization

## Overview
Training Viscoelastic PINNs (coupled Navier-Stokes + unified Oldroyd-B/Giesekus/PTT equations) requires evaluating up to **3rd-order spatial derivatives** of the stream function $\psi$ via `torch.autograd.grad(..., create_graph=True)` across meshes of up to **125,456 nodes**. Without explicit memory management, building full-dataset autograd graphs—especially in FP64 during L-BFGS—triggers `CUDA out of memory` (OOM) errors.

---

## Active Technical Implementation in `final_roll/`

### 1. Dynamic Empirical Safe Probe (`get_optimal_chunk_size`)
In `final_roll/src/utils.py`, rather than hardcoding static batch sizes:
- The probe targets **80% of total physical GPU VRAM** (`total_vram * 0.80`).
- When passed a `test_closure`, it runs real forward+backward probes starting from `min_chunk = 1000` up to `max_chunk = 200000` with decreasing step increments (`[5000, 2000, 1000]`), monitoring `torch.cuda.memory_reserved()`.
- If `test_closure` is unavailable, it falls back to a static byte-per-point heuristic. This automatically adapts from 4 GB GPUs (e.g. GTX 1050 Ti) to workstation/cloud GPUs (RTX 3080/4090, T4/P100).

### 2. Full-Epoch Chunked Gradient Accumulation (Adam FP32 & L-BFGS FP64)
In `final_roll/src/train.py`, both Adam and L-BFGS process **100% of dataset nodes** every step by splitting `points` into chunks of size `chunk_size`:
- Each chunk computes its physics loss scaled by the exact sample fraction **`w_chunk = xc.shape[0] / points.shape[0]`** and calls `loss_chunk.backward()`.
- PyTorch accumulates exact full-batch gradients into `.grad` while immediately freeing each chunk's autograd graph, capping peak VRAM at a single chunk.
- Post-L-BFGS evaluation uses `evaluate_final_losses(..., chunk_size=2000)` (`final_roll/src/physics.py`), and L2/diagnostic evaluation (`compute_l2_errors`, `generate_all_diagnostics`) runs in `chunk_size=7000` batches.

### 3. Schwarz's Theorem for Derivative Reduction (`v_yy = -u_yx`)
In `final_roll/src/physics.py`, since $u = \partial_y \psi$ and $v = -\partial_x \psi$ with smooth `SiLU` networks, Schwarz's symmetry of mixed partials gives:
$$v_{yy} = -\frac{\partial^3 \psi}{\partial x \partial y^2} = -u_{yx}, \qquad v_y = -u_x$$
Replacing independent autograd calls with `v_yy = -u_yx` (and `v_y = -u_x`) eliminates redundant 2nd/3rd-order graph branches.

### 4. Phase 2 Stress Divergence Precomputation & Autograd Gating
- In Phase 1 (`w_mom = 0`), velocity 2nd/3rd derivatives and `model_p` graphs are skipped.
- In Phase 2 (`w_con = 0`), `precompute_stress_divergence()` computes $\nabla^* \cdot \boldsymbol{\tau}^*$ once in chunks and detaches `precomputed_div_tau`, zeroing stress autograd overhead across all Phase 2 epochs.

### 5. L-BFGS Optimizer State (`history_size`)
In `final_roll/src/train.py`, L-BFGS uses `history_size=300` hardcoded (for global Poisson curvature in FP64, ~1.68 GB state for ~350k parameters).

---

## [LEGACY — `Prep-tests/` Only (Maggio 2026)]
Nei vecchi prototipi `Prep-tests/Viscoelastic/` e `Prep-tests/FourRollMill/`:
- `os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"` era attivo in `Viscoelastic_main.py` (oggi commentato in `final_roll/train_4roll_main.py`).
- `history_size` veniva ridotto dinamicamente a `50` su GPU $\le 4.5$ GB tramite `IS_1050TI` in `Prep-tests/func/hardware_utils.py`.
- Il `dynamic_weighting` (Wang et al.) riutilizzava `loss_dict` invece di rieseguire un forward pass ogni 100 epoche.
- Il chunking L-BFGS usava un fattore fisso `1/num_chunks` su 5000 punti.

## References
- [[GPU_Optimization]]: Complementary throughput optimizations.
- [[Staged_Precision_Strategy]]: Transitioning from FP32 Adam to FP64 L-BFGS.
- [[Viscoelastic_Training]]: Main experiment guide for the Four-Roll Mill.
- [[Nondimensionalization]]: Scaling and equations derivation.
