# Chiplet thermal and power integrity simulation

OpenMP and CUDA solvers compute steady-state temperature and DC voltage drop on the same synthetic 2.5D package. On a 12 × 12 mm layout, **126 of the 164 highest-temperature samples also fell in the top 1% for voltage drop**. The overlap lies near the bridge on the right compute die.

![Temperature, voltage drop and the overlap of their highest percentiles on a synthetic chiplet layout](docs/hotspots.png)

[Layout and assembly](src/floorplan.hpp) · [CUDA solver](src/gpu_solver.cu) · [Sample statistics](results/hotspots_512.json) · [Regression tests](tests/test_physics.py) · [CI](https://github.com/cccjj55/chiplet-signoff-cuda/actions/workflows/ci.yml) · [Build and run](#build-and-run)

## Hotspot analysis

| Field on the 512² grid | 99th percentile | Sampled peak | Peak coordinates (x, y) in mm |
| --- | ---: | ---: | ---: |
| [Temperature](results/field_thermal_512.csv) | 122.87 °C | 127.18 °C | (7.699, 5.543) |
| [Voltage drop](results/field_irdrop_512.csv) | 56.48 mV | 66.42 mV | (7.887, 5.637) |

The two sampled peaks are 0.210 mm apart. Each field has 38 points above its own threshold that fall below the other field's threshold. A thermal map alone would miss those 38 high-drop locations.

The exporter samples every fourth cell along both axes, so a full-grid maximum may exceed the sampled peak. All 16,384 values per field matched the OpenMP reference at the six significant digits stored in the mixed-precision CUDA export.

The layout uses prescribed power, current and material properties. The two solves are independent, with no electrothermal feedback. The percentile ranks guide inspection only. The model has no measured calibration or process signoff qualification.

Recompute the overlap from the archived fields without a GPU.

```bash
python3 scripts/hotspots.py         # Python standard library
python3 scripts/plot_hotspots.py    # optional, NumPy and Matplotlib
```

## Solver implementation

Both fields use five-point finite-volume systems. The CUDA implementations include fused PCG and mixed-precision iterative refinement. At 1024², the mixed-precision solver ran **2.02× faster for heat and 2.27× faster for voltage drop** than the cuSPARSE and cuBLAS Jacobi-PCG baseline. The comparison changes preconditioner, precision and scheduling together. At 512² the FP64 implementations were faster than mixed precision.

![Chiplet solver overview](docs/chiplet_signoff.svg)

## Layout and conservation checks

The model uses a `12 mm × 12 mm` interposer domain with harmonic face conductance across discontinuous materials. The CPU solver supports Matrix Market `.mtx` I/O.

- **Thermal model (`--mode thermal`)** uses 2 compute dies (`k = 130 W/(m·K)`) + 2 HBM3 blocks (`k = 48`) separated by a `1.6 mm` underfill/TIM trench (`k ≈ 1.5`, **87× contrast**), with localized `1.95–3.20 W/mm²` hotspots and Robin TSV/cold-plate heat extraction (`T_amb = 45 °C`).
  - On the 1024² grid, temperatures range from **51.25 °C to 127.17 °C**. The relative energy imbalance is $|Q_{\text{extracted}} - Q_{\text{injected}}| / Q_{\text{injected}} \approx 10^{-11}$.
- **DC IR drop (`--mode ir_drop`)** uses a `0.85 V` VDD grid with `0.08 Ω/sq` logic mesh, `0.45 Ω/sq` bridge trench, `0.12 Ω` C4 bump taps on a regular pitch, and prescribed current sinks.
  - On the 1024² grid, the drop ranges from **1.3 mV to 69.2 mV** (8.1% of VDD at the peak). The relative current imbalance is $|\sum I_{\text{bump}} - \sum I_{\text{load}}| / \sum I_{\text{load}} \approx 1.8 \times 10^{-11}$.

## Solver benchmarks

The benchmark used an **Intel i7-14650HX (24 logical threads)** and **NVIDIA GeForce RTX 5070 Ti Laptop GPU (`CC 12.0`, 46 SMs)**, CUDA `12.8` (`-arch=sm_120`). GPU timings are medians of 5 runs (`512²`) or 3 runs (`1024²`) after warmup, excluding assembly, output copies and host verification.

The iterative stopping target was `1e-10`. Recomputed relative residuals in the [thermal](results/gpu_thermal_1024.json) and [IR-drop](results/gpu_irdrop_1024.json) records reach `2.114e-10`. The archived GPU regression limits are `5e-10` for residual and `1e-10` for conservation error. Check the JSON before using these timings for a tighter accuracy requirement.

### `1024 × 1024` (`n = 1,048,576`, `nnz = 5,238,784`, working set spills L2 into GDDR)

| Solver | Thermal iterations | Thermal time | IR-drop iterations | IR-drop time | Residual / Conservation | Speedup vs `cuSPARSE` |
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

## GPU performance counters at 1024²

Nsight Compute 2025.1.0 captured counters with `ncu --csv` on the RTX 5070 Ti Laptop GPU (CC 12.0). [The parser](scripts/parse_ncu.py) writes the [counter summary](results/ncu_summary.json).

| Kernel | Solver | DRAM % | SM % | L1 Hit % | L2 Hit % | Achieved Occ % | DRAM Read / call |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `cusparse` CSR SpMV (FP64) | `cusparse_jacobi_pcg` | 50.3% | 76.6% | 17.0% | 20.9% | 64.1% | `76.1 MB` |
| `cublasDaxpy` | `cusparse_jacobi_pcg` | 54.7% | 35.0% | 30.3% | 33.5% | 82.4% | `16.8 MB` (+ separate `dot`/`scal` passes) |
| `fused_spmv_dot_fp64` | `cuda_fused_fp64` | 56.7% | 43.3% | **64.4%** | 31.6% | **94.3%** | `75.5 MB` (eliminates separate `p·Ap` read) |
| `fused_xr_jacobi_dot_fp64` | `cuda_fused_fp64` | **59.1%** | 61.0% | 16.9% | 25.2% | 89.7% | `42.0 MB` (fuses `x, r, z, r·z, r·r` in 1 pass) |
| `fused_spmv_dot_fp32` | `cuda_mixed_fp32_rbgs` | 57.1% | 20.3% | **72.5%** | 22.2% | **94.6%** | **`50.3 MB` (-33.4% vs FP64 SpMV)** |
| `rbgs_color_sweep_kernel<float>` | `cuda_mixed_fp32_rbgs` | 57.6% | 6.8% | 51.9% | **36.8%** | **94.4%** | `58.7 MB` |

**Mixed-precision refinement** uses FP32 inner PCG on normalized defects (`r32 = r64 / ||r64||_2`). The outer loop recomputes `r64 = b - A_64 * x_64` in FP64. The field check below separately compares exported CPU and GPU samples at CSV precision.

## Build and run

### CPU solver and physics tests on Linux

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

### CUDA 12.8, cuSPARSE and Nsight Compute on Windows

```powershell
# Compile & run all benchmarks + Nsight Compute profiling
.\scripts\run_benchmarks.ps1
```

## Related

- [fem-diffusion-cuda](https://github.com/cccjj55/fem-diffusion-cuda) for 2D P1 FEM 8-color CSR & Jacobi PCG foundation
- [cuda-omp-roofline](https://github.com/cccjj55/cuda-omp-roofline) for `axpy` / `reduce` / `softmax` / `matmul` / `cuBLAS` roofline & `ncu` stall profiling
- [sim-claims-ledger](https://github.com/cccjj55/sim-claims-ledger) for hardware-pinned `MEASURED` / `UPSTREAM` benchmark ledger
