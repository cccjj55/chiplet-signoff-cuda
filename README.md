# 芯粒封装的热斑与压降｜Chiplet thermal & PDN simulation

**散热和供电团队应该优先检查同一个位置吗？** 我给一张 12 × 12 mm 的合成封装布局分别求解稳态温度和直流压降，再按坐标叠加两个场。右侧计算芯粒靠近互连桥的区域值得先查。两场各有 164 个采样点达到各自的第 99 百分位，其中 **126 个重合**，峰值位置相距 **0.210 mm**。

![模拟封装温度、供电压降及两个场的 P99 区域叠加图](docs/hotspots.png)

[布局与有限体积装配](src/floorplan.hpp) · [CUDA 求解](src/gpu_solver.cu) · [坐标与统计](results/hotspots_512.json) · [回归测试](tests/test_physics.py) · [CI](https://github.com/cccjj55/chiplet-signoff-cuda/actions/workflows/ci.yml)

| 512² 网格的抽样结果 | P99 | 采样峰值 | 峰值坐标 (x, y) mm |
| --- | ---: | ---: | ---: |
| [温度](results/field_thermal_512.csv) | 122.87 °C | 127.18 °C | (7.699, 5.543) |
| [压降](results/field_irdrop_512.csv) | 56.48 mV | 66.42 mV | (7.887, 5.637) |

我把 OpenMP 参考解与 CUDA 混合精度解逐点核对。在 CSV 的六位有效数字下，两个场各 16,384 个导出值全部一致。程序沿每个方向每隔 4 个单元取样，故表中峰值可能低于全网格最大值。右图橙色和蓝色各有 38 个点仅落在一个场的高值区，只看热图会漏掉部分压降高点。

**模型边界**　这里使用预设功耗、负载和材料参数。热场与电场独立求解，共用布局。P99 只用于给检查区域排序。模型没有电热反馈、实测校准或工艺签核能力。

```bash
python3 scripts/hotspots.py         # Python standard library, no GPU required
python3 scripts/plot_hotspots.py    # optional, NumPy + Matplotlib
```

## Solver implementation

I assembled two five-point finite-volume systems, implemented fused PCG and mixed-precision
iterative refinement, and compared both with a cuSPARSE + cuBLAS Jacobi-PCG baseline.
At 1024², mixed precision cut measured solve time by factors of **2.02×** for heat and
**2.27×** for voltage drop. At 512² the FP64 variants were faster than mixed precision.
These comparisons include changes in preconditioner, precision and scheduling.

![Chiplet Signoff Overview](docs/chiplet_signoff.svg)

---

## 1. Synthetic layout & physical invariants (`src/floorplan.hpp`)

The model uses a `12 mm × 12 mm` interposer domain with harmonic face conductance across discontinuous materials. The CPU solver supports Matrix Market `.mtx` I/O.

- **Thermal model (`--mode thermal`)** uses 2 compute dies (`k = 130 W/(m·K)`) + 2 HBM3 blocks (`k = 48`) separated by a `1.6 mm` underfill/TIM trench (`k ≈ 1.5`, **87× contrast**), with localized `1.95–3.20 W/mm²` hotspots and Robin TSV/cold-plate heat extraction (`T_amb = 45 °C`).
  - Converged physical field (`1024²`): **`51.25 °C` min → `127.17 °C` hotspot peak**; energy balance $|Q_{\text{extracted}} - Q_{\text{injected}}| / Q_{\text{injected}} \approx 10^{-11}$.
- **DC IR drop (`--mode ir_drop`)** uses a `0.85 V` VDD grid with `0.08 Ω/sq` logic mesh, `0.45 Ω/sq` bridge trench, `0.12 Ω` C4 bump taps on a regular pitch, and prescribed current sinks.
  - Converged physical field (`1024²`): **`1.3 mV` min → `69.2 mV` worst-case IR-drop (`8.1%` of VDD)**; Kirchhoff balance $|\sum I_{\text{bump}} - \sum I_{\text{load}}| / \sum I_{\text{load}} \approx 1.8 \times 10^{-11}$.

---

## 2. Measured Performance: CPU OpenMP vs NVIDIA `cuSPARSE` vs Custom CUDA

The benchmark used an **Intel i7-14650HX (24 logical threads)** and **NVIDIA GeForce RTX 5070 Ti Laptop GPU (`CC 12.0`, 46 SMs)**, CUDA `12.8` (`-arch=sm_120`). GPU timings are medians of 5 runs (`512²`) or 3 runs (`1024²`) after warmup, excluding assembly, output copies and host verification.

The iterative stopping target was `1e-10`. Recomputed relative residuals in the [thermal](results/gpu_thermal_1024.json) and [IR-drop](results/gpu_irdrop_1024.json) records reach `2.114e-10`. The archived GPU regression limits are `5e-10` for residual and `1e-10` for conservation error. Check the JSON before using these timings for a tighter accuracy requirement.

### `1024 × 1024` (`n = 1,048,576`, `nnz = 5,238,784`, working set spills L2 into GDDR)

| Solver | Mode: Thermal (`iters`) | Thermal Time | Mode: IR-Drop (`iters`) | IR-Drop Time | Residual / Conservation | Speedup vs `cuSPARSE` |
| --- | --- | --- | --- | --- | --- | --- |
| CPU OpenMP Jacobi PCG (24t) | 3,780 | 34,814.3 ms | 2,465 | 15,373.4 ms | `~1e-10` / `< 2e-11` | `0.08×` / `0.12×` |
| CPU OpenMP Sym-RBGS PCG (24t) | 1,894 | 41,085.3 ms | 1,235 | 27,069.2 ms | `~1e-10` / `< 2e-11` | `0.07×` / `0.07×` |
| **NVIDIA `cuSPARSE` + `cuBLAS` Jacobi PCG** | 3,780 | 2,710.7 ms | 2,465 | 1,915.7 ms | `~1e-10` / `< 2e-11` | `1.00×` (vendor baseline) |
| Custom `cuda_fp64_rbgs_pcg` | 1,905 | 1,670.7 ms | 1,245 | 1,097.3 ms | `~1e-10` / `< 2e-11` | `1.62×` / `1.75×` |
| Custom `cuda_fused_fp64_jacobi` | 3,780 | 1,590.9 ms | 2,480 | 1,075.4 ms | `~1e-10` / `< 2e-11` | `1.70×` / `1.78×` |
| **Custom `cuda_mixed_fp32_rbgs` (FP32 inner + FP64 IR)** | **5 outer / 2,510** | **1,342.8 ms** | **5 outer / 1,600** | **845.7 ms** | **`≤ 1.22e-11` / `< 2e-11`** | **`2.02×` / `2.27×`** |

### `512 × 512` (`n = 262,144`, `nnz = 1,308,672`)

| Solver | Thermal Time (`iters`) | IR-Drop Time (`iters`) | Implementation notes |
| --- | --- | --- | --- |
| CPU OpenMP Sym-RBGS (24t) | 376.1 ms (`928`) | 239.3 ms (`634`) | CPU reference |
| `cusparse_jacobi_pcg` | 489.1 ms (`1,840`) | 330.5 ms (`1,265`) | Host-synchronized dot products |
| **`cuda_fused_fp64_jacobi`** | 223.2 ms (`1,840`) | **123.9 ms (`1,280`)** | 4 kernels/iteration with periodic checks. **`2.67×` vs `cuSPARSE`** for IR drop |
| `cuda_fp64_rbgs_pcg` | **220.4 ms (`930`)** | 154.8 ms (`645`) | Fewest GPU iterations on both problems |
| `cuda_mixed_fp32_rbgs` | 301.4 ms (`5 / 1,290`) | 215.9 ms (`5 / 830`) | Slower than both FP64 variants at this grid size |

The 1024² CPU thermal run also shows the cost of a heavier preconditioner. Symmetric RB-GS cut iterations from 3,780 to 1,894, yet elapsed time rose from 34.8 s to 41.1 s.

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
| `rbgs_color_sweep_kernel<float>` | `cuda_mixed_fp32_rbgs` | 57.6% | 6.8% | 51.9% | **36.8%** | **94.4%** | `58.7 MB` |

**Mixed-precision refinement** uses FP32 inner PCG on normalized defects (`r32 = r64 / ||r64||_2`). The outer loop recomputes `r64 = b - A_64 * x_64` in FP64. The field check below separately compares exported CPU and GPU samples at CSV precision.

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

### Cross-check exported samples against a fresh CPU solve

```bash
mkdir -p build/cpu
for mode in thermal irdrop; do
  ./build/cpu_solver --mode "$mode" --grid 512 --threads 8 \
    --export-field "build/cpu/field_${mode}_512.csv"
done
python3 scripts/hotspots.py --compare build/cpu
```

The reference files are sampled from the final mixed-precision solve. The comparison checks
both coordinate grids and all corresponding exported values. Absolute limits are
`0.00101 °C` and `0.000101 mV` to allow for printed precision.
P99 uses nearest rank with ties included.

### Windows CUDA 12.8 + `cuSPARSE` + `ncu` Profiling

```powershell
# Compile & run all benchmarks + Nsight Compute profiling
.\scripts\run_benchmarks.ps1
```

## Related

- [fem-diffusion-cuda](https://github.com/cccjj55/fem-diffusion-cuda) — 2D P1 FEM 8-color CSR & Jacobi PCG foundation
- [cuda-omp-roofline](https://github.com/cccjj55/cuda-omp-roofline) — `axpy` / `reduce` / `softmax` / `matmul` / `cuBLAS` roofline & `ncu` stall profiling
- [sim-claims-ledger](https://github.com/cccjj55/sim-claims-ledger) — hardware-pinned `MEASURED` / `UPSTREAM` benchmark ledger
