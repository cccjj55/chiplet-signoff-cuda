# Build, benchmark, and Nsight Compute capture script for Windows (CUDA 12.8 + MSVC 2022)
$ErrorActionPreference = "Stop"

$vcvars = "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
$nvcc   = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\nvcc.exe"
$ncu    = "C:\Program Files\NVIDIA Corporation\Nsight Compute 2025.1.0\target\windows-desktop-win7-x64\ncu.exe"
$root   = Split-Path -Parent $PSScriptRoot

New-Item -ItemType Directory -Force -Path "$root\build", "$root\results" | Out-Null

cmd /c "`"$vcvars`" >nul && cl /O2 /openmp /std:c++17 /EHsc /Fe:`"$root\build\cpu_solver.exe`" `"$root\src\cpu_solver.cpp`""
if ($LASTEXITCODE -ne 0) { throw "CPU build failed" }

cmd /c "`"$vcvars`" >nul && `"$nvcc`" -O3 -std=c++17 -arch=sm_120 -lcublas -lcusparse `"$root\src\gpu_solver.cu`" -o `"$root\build\gpu_solver.exe`""
if ($LASTEXITCODE -ne 0) { throw "GPU build failed" }

& "$root\build\cpu_solver.exe" --test
& "$root\build\gpu_solver.exe" --mode thermal --grid 512  --repeat 5 --warmup 1 --json "$root\results\gpu_thermal_512.json"  --export-field "$root\results\field_thermal_512.csv"
& "$root\build\gpu_solver.exe" --mode ir_drop --grid 512  --repeat 5 --warmup 1 --json "$root\results\gpu_irdrop_512.json"   --export-field "$root\results\field_irdrop_512.csv"
& "$root\build\gpu_solver.exe" --mode thermal --grid 1024 --repeat 3 --warmup 1 --json "$root\results\gpu_thermal_1024.json"
& "$root\build\gpu_solver.exe" --mode ir_drop --grid 1024 --repeat 3 --warmup 1 --json "$root\results\gpu_irdrop_1024.json"

$metrics = "sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed,dram__bytes_read.sum,dram__bytes_write.sum,l1tex__t_sector_hit_rate.pct,lts__t_sector_hit_rate.pct,sm__warps_active.avg.pct_of_peak_sustained_active,smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.pct"
& "$ncu" --csv --launch-skip 12 --launch-count 6  --metrics $metrics "$root\build\gpu_solver.exe" --mode thermal --grid 1024 --solver fused    --repeat 1 --warmup 0 | Out-File -Encoding utf8 "$root\results\ncu_fused_1024.csv"
& "$ncu" --csv --launch-skip 15 --launch-count 10 --metrics $metrics "$root\build\gpu_solver.exe" --mode thermal --grid 1024 --solver mixed    --repeat 1 --warmup 0 | Out-File -Encoding utf8 "$root\results\ncu_mixed_1024.csv"
& "$ncu" --csv --launch-skip 12 --launch-count 8  --metrics $metrics "$root\build\gpu_solver.exe" --mode thermal --grid 1024 --solver cusparse --repeat 1 --warmup 0 | Out-File -Encoding utf8 "$root\results\ncu_cusparse_1024.csv"

python "$root\scripts\parse_ncu.py"
python "$root\scripts\plot_signoff.py"
python "$root\tests\test_physics.py"
