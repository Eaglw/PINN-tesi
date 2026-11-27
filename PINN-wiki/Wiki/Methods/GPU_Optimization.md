# Method: GPU Bottleneck Optimization

Techniques and analysis to maximize GPU utilization and throughput for Physics-Informed Neural Networks (PINNs) on CUDA GPUs.

## Overview
When training PINNs on modern CUDA GPUs, throughput is shaped by **CPU-GPU synchronization overhead**, **second/third-order autograd graph memory**, and **batch sizing**.

---

## Active Optimizations in Production (`final_roll/`)

### 1. Precomputation of Stress Divergence in Phase 2 (`precompute_stress_divergence`) — [ACTIVE]
During optional **Phase 2**, `model_tau` is frozen from the Phase 1 checkpoint (`final_roll/src/train.py`, `precompute_stress_divergence()`).
- Evaluating $\nabla^* \cdot \boldsymbol{\tau}^*$ via `torch.autograd.grad` at every Adam/L-BFGS step would redundantly reconstruct `model_tau` graphs.
- Instead, `precompute_stress_divergence` evaluates $\nabla^* \cdot \boldsymbol{\tau}^*$ **once** in chunks at Phase 2 entry and stores it detached as `precomputed_div_tau`, cutting Phase 2 epoch time and VRAM significantly.

### 2. Autograd Phase Gating (`w_mom == 0` / `w_con == 0`) — [ACTIVE]
In `final_roll/src/physics.py` (`compute_residuals`), when `w_mom == 0.0` (Phase 1) third-order velocity derivatives ($\nabla^2 \mathbf{u}$) and pressure gradients are skipped completely; when `w_con == 0.0` (Phase 2) constitutive stress derivatives are skipped completely.

### 3. Dynamic Empirical VRAM Chunking (`get_optimal_chunk_size`) — [ACTIVE]
Rather than small random mini-batches or crashing on 125k-node full-batch graphs, `final_roll/src/utils.py` probes safe peak `torch.cuda.memory_reserved()` up to **80% of total GPU VRAM** and executes deterministic full-epoch gradient accumulation over optimal chunks ([[VRAM_Optimization]]).

### 4. Precision vs Speed Trade-offs — [ACTIVE POLICY]
- **TF32 Disabled (`allow_tf32 = False`)**: Intentionally disabled in both `matmul` and `cuDNN` to preserve 23-bit mantissa precision for 2nd/3rd-order derivatives ([[Numerical_Hygiene_and_Phase2_Reforms]]).
- **AMP (Automatic Mixed Precision) — [REJECTED]**: FP16 casting corrupts higher-order viscoelastic PDE residuals and stalls parameter inversion.

---

## Legacy / Historical Optimizations (`Prep-tests/` Only — NOT in `final_roll/`)

> [!NOTE] Archivio Tecnico (`Prep-tests/` — Maggio 2026)
> Le tecniche seguenti sono state studiate o prototipate sui vecchi script in `Prep-tests/` (`Viscoelastic_physics.py`, `func/hardware_utils.py`, `func/history_tracker.py`), ma **non sono presenti** nel solver di produzione `final_roll/`:

- **TorchScript (`torch.jit.trace`) / `torch.compile` — [LEGACY / NOT IN `final_roll/`]**: `torch.compile` (AOTAutograd) falliva sul double backward (`RuntimeError: does not currently support double backward`). `torch.jit.trace` fu testato sui vecchi prototipi ma non è adottato in `final_roll/`.
- **CUDA Graphs (`CUDAGraphManager`, `IS_1050TI`) — [LEGACY / REMOVED]**: Usati brevemente su `Prep-tests/` (Poiseuille 5k punti) con fallback per `dynamic_weighting`; non supportati con il chunking dinamico fino a 125k nodi di `final_roll/`.
- **Synchronization Reduction (`.item()` / `torch.isnan`)**: Nei prototipi `Prep-tests/` il check `torch.isnan` fu spostato ogni 100 epoche; in `final_roll/src/train.py`, il chunking GPU su 5k–125k nodi domina la latenza Python, per cui `.item()` per il logging a schermo/TensorBoard ha impatto trascurabile.
- **Forward-Mode AutoDiff (`torch.autograd.forward_ad`) — [THEORETICAL / NOT IMPLEMENTED]**: Restano potenzialmente utili in futuro per PDE con 2 input e molti output, ma non sono implementate nel codebase attuale.

## Related
- **Systems**: [[Viscoelastic_Fluids]], [[Viscoelastic_Training]]
- **Methods**: [[VRAM_Optimization]], [[Loss_History_Tracking]], [[Numerical_Hygiene_and_Phase2_Reforms]]
