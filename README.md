# chiplet-signoff-cuda

[![ci](https://github.com/cccjj55/chiplet-signoff-cuda/actions/workflows/ci.yml/badge.svg)](https://github.com/cccjj55/chiplet-signoff-cuda/actions/workflows/ci.yml)

> **Why I built this**: Moving from multiphysics PEM fuel-cell/electrolyzer COMSOL modeling into EDA and GPU solver work, I wanted a real semiconductor workload instead of a uniform toy grid. A 2.5D chiplet package mixes high-power logic hotspots (`3.2 W/mm²`), HBM3 stacks, `87×` silicon-to-TIM thermal resistance trenches, and sparse C4 bump taps — and every solver claim here is forced to beat **NVIDIA `cuSPARSE` + `cuBLAS`** on the exact same CSR matrix, pass **Kirchhoff/energy conservation (`< 2e-11`)**, and show its **`ncu` hardware counters** on RTX 5070 Ti (`CC 12.0`).

![Chiplet Signoff Overview](docs/chiplet_signoff.svg)

---

## 1. Real Physical Model & Invariants (`src/floorplan.hpp`)

Two signoff PDE systems over a `12 mm × 12 mm` 2.5D interposer domain (`512×512 = 262k` nodes and `1024×1024 = 1.05M` nodes, harmonic face conductance across discontinuous materials, standard Matrix Market `.mtx` I/O supported):

- **Thermal Signoff (`--mode thermal`)**: 2 Compute Dies (`k = 130 W/(m·K)`) + 2 HBM3 stacks (`k = 48`) separated by a `1.6 mm` underfill/TIM trench (`k = 1.5`, **87× contrast**), with localized `2.15–3.20 W/mm²` tensor hotspots and Robin TSV/cold-plate heat extraction (`T_amb = 45 °C`).
  - Converged physical field (`1024²`): **`51.25 °C` min → `127.17 °C` hotspot peak**; energy balance $|Q_{\text{extracted}} - Q_{\text{injected}}| / Q_{\text{injected}} \approx 10^{-11}$.
- **PDN IR-Drop Signoff (`--mode ir_drop`)**: `0.85 V` VDD grid with `0.08 Ω/sq` logic mesh, `0.45 Ω/sq` bridge trench, `0.12 Ω` C4 bump taps on a regular pitch, and dynamic current sinks.
  - Converged physical field (`1024²`): **`1.3 mV` min → `69.2 mV` worst-case IR-drop (`8.1%` of VDD)**; Kirchhoff balance $|\sum I_{\text{bump}} - \sum I_{\text{load}}| / \sum I_{\text{load}} \approx 1.8 \times 10^{-11}$.

---

## 2. Measured Performance: CPU OpenMP vs NVIDIA `cuSPARSE` vs Custom CUDA

Hardware: **Intel i7-14650HX (24 logical threads)** + **NVIDIA GeForce RTX 5070 Ti Laptop GPU (`CC 12.0`, 46 SMs)**, CUDA `12.8` (`-arch=sm_120`). Median of 5 runs (`512²`) / 3 runs (`1024²`) after warmup, `tol = 1e-10`.

### `1024 × 1024` (`n = 1,048,576`, `nnz = 5,238,784`, working set spills L2 into GDDR)

| Solver | Mode: Thermal (`iters`) | Thermal Time | Mode: IR-Drop (`iters`) | IR-Drop Time | Residual / Conservation | Speedup vs `cuSPARSE` |
| --- | --- | --- | --- | --- | --- | --- |
| CPU OpenMP Jacobi PCG (24t) | 3,780 | 34,814.3 ms | 2,465 | 15,373.4 ms | `~1e-10` / `< 2e-11` | `0.08×` / `0.12×` |
| CPU OpenMP Sym-RBGS PCG (24t) | 1,894 | 41,085.3 ms | 1,235 | 27,069.2 ms | `~1e-10` / `< 2e-11` | `0.07×` / `0.07×` |
| **NVIDIA `cuSPARSE` + `cuBLAS` Jacobi PCG** | 3,780 | 2,710.7 ms | 2,465 | 1,915.7 ms | `~1e-10` / `< 2e-11` | `1.00×` (vendor baseline) |
| Custom `cuda_fp64_rbgs_pcg` (zero-sync) | 1,905 | 1,670.7 ms | 1,245 | 1,097.3 ms | `~1e-10` / `< 2e-11` | `1.62×` / `1.75×` |
| Custom `cuda_fused_fp64_jacobi` (zero-sync) | 3,780 | 1,590.9 ms | 2,480 | 1,075.4 ms | `~1e-10` / `< 2e-11` | `1.70×` / `1.78×` |
| **Custom `cuda_mixed_fp32_rbgs` (FP32 inner + FP64 IR)** | **5 outer / 2,510** | **1,342.8 ms** | **5 outer / 1,600** | **845.7 ms** | **`1.2e-11` / `3.6e-12`** | **`2.02×` / `2.27×`** |

### `512 × 512` (`n = 262,144`, `nnz = 1,308,672` — Crossover Result!)

| Solver | Thermal Time (`iters`) | IR-Drop Time (`iters`) | Why the ranking flips at `512²` |
| --- | --- | --- | --- |
| CPU OpenMP Sym-RBGS (24t) | 376.1 ms (`928`) | 239.3 ms (`634`) | Fits partially in L3 cache |
| `cusparse_jacobi_pcg` | 489.1 ms (`1,840`) | 330.5 ms (`1,265`) | **`3` host-sync `cublasDdot` calls/iter** make GPU no faster than CPU |
| **`cuda_fused_fp64_jacobi`** | 223.2 ms (`1,840`) | **123.9 ms (`1,280`)** | Only **4 kernels/iter**, zero per-step host sync (**`2.67×` vs `cuSPARSE`**) |
| `cuda_fp64_rbgs_pcg` | **220.4 ms (`930`)** | 154.8 ms (`645`) | Halved iterations offset by 8 launches/iter |
| `cuda_mixed_fp32_rbgs` | 301.4 ms (`5 / 1,290`) | 215.9 ms (`5 / 830`) | **Honest negative result at small scale**: 8 launches/iter × 1,290 restarted steps hits WDDM launch latency before FP32 DRAM savings pay off |

*(Also observable on CPU at `1024²`: despite halving iterations from `3,780` to `1,894`, `cpu_omp_rbgs_pcg` runs slower than `cpu_omp_jacobi_pcg` (`41.1 s` vs `34.8 s`) because stride-2 indirect CSR checkerboard indexing defeats CPU hardware prefetching.)*

---

## 3. Nsight Compute (`ncu 2025.1.0`) Hardware Counter Analysis (`1024 × 1024`)

Captured directly via `ncu --csv` on RTX 5070 Ti (`CC 12.0`), summarized by [scripts/parse_ncu.py](scripts/parse_ncu.py) into [results/ncu_summary.json](results/ncu_summary.json):

| Kernel | Solver | DRAM % | SM % | L1 Hit % | L2 Hit % | Achieved Occ % | DRAM Read / call |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `cusparse` CSR SpMV (FP64) | `cusparse_jacobi_pcg` | 50.3% | 76.6% | 17.0% | 20.9% | 64.1% | `76.1 MB` |
| `cublasDaxpy` | `cusparse_jacobi_pcg` | 54.7% | 35.0% | 30.3% | 33.5% | 82.4% | `16.8 MB` (+ separate `dot`/`scal` passes) |
| `fused_spmv_dot_fp64` | `cuda_fused_fp64` | 56.7% | 43.3% | **64.4%** | 31.6% | **94.3%** | `75.5 MB` (eliminates separate `p·Ap` read) |
| `fused_xr_jacobi_dot_fp64` | `cuda_fused_fp64` | **59.1%** | 61.0% | 16.9% | 25.2% | 89.7% | `42.0 MB` (fuses `x, r, z, r·z, r·r` in 1 pass) |
| `fused_spmv_dot_fp32` | `cuda_mixed_fp32_rbgs` | 57.1% | 20.3% | **72.5%** | 22.2% | **94.6%** | **`50.3 MB` (-33.4% vs FP64 SpMV)** |
| `rbgs_color_sweep_kernel<float>` | `cuda_mixed_fp32_rbgs` | 57.6% | 6.8% | 51.9% | **36.8%** | **94.4%** | `58.7 MB` (0% warp divergence, 2-color coalesced) |

**Why Mixed-Precision Iterative Refinement works numerically**: inner PCG runs in `float` on normalized unit-norm defect vectors (`r32 = r64 / ||r64||_2`), preventing FP32 underflow across arbitrary PDN conductances; outer defect `r64 = b - A_64 * x_64` runs every ~`300–500` inner steps in FP64 so `max|x_gpu - x_cpu|` stays within signoff tolerance (`< 1e-8`).

---

## 4. Build, Test & Reproduce

### Linux / GitHub Actions CI (CPU OpenMP + Physics Tests + `.mtx` I/O)

```bash
mkdir -p build
g++ -O3 -std=c++17 -fopenmp src/cpu_solver.cpp -o build/cpu_solver
./build/cpu_solver --test
./build/cpu_solver --mode thermal --grid 512 --export-mtx build/chiplet_512.mtx
./build/cpu_solver --mtx build/chiplet_512.mtx
python scripts/plot_signoff.py
python tests/test_physics.py
```

### Windows CUDA 12.8 + `cuSPARSE` + `ncu` Profiling

```powershell
# Compile & run all benchmarks + Nsight Compute profiling
.\scripts\run_benchmarks.ps1
```

## Related

- [fem-diffusion-cuda](https://github.com/cccjj55/fem-diffusion-cuda) — 2D P1 FEM 8-color CSR & Jacobi PCG foundation
- [cuda-omp-roofline](https://github.com/cccjj55/cuda-omp-roofline) — `axpy` / `reduce` / `softmax` / `matmul` / `cuBLAS` roofline & `ncu` stall profiling
- [sim-claims-ledger](https://github.com/cccjj55/sim-claims-ledger) — hardware-pinned `MEASURED` / `UPSTREAM` benchmark ledger
