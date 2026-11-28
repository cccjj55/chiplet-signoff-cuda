#!/usr/bin/env python3
"""Physics & benchmark artifact tests (safe for GPU-free Linux CI)."""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_cpu_physics_and_mtx() -> None:
    exe = ROOT / "build" / ("cpu_solver.exe" if sys.platform.startswith("win") else "cpu_solver")
    assert exe.exists(), f"missing compiled CPU binary: {exe}"
    res = subprocess.run([str(exe), "--test"], cwd=ROOT, check=True, capture_output=True, text=True)
    assert "ALL CPU & PHYSICS TESTS PASSED" in res.stdout


def test_committed_artifacts_consistent() -> None:
    res = ROOT / "results"
    for fname in ("gpu_thermal_512.json", "gpu_irdrop_512.json", "gpu_thermal_1024.json", "gpu_irdrop_1024.json"):
        data = json.loads((res / fname).read_text(encoding="utf-8"))
        rows = data["results"]
        assert len(rows) == 4
        sums = [r["sum_x"] for r in rows]
        for r in rows:
            assert r["rel_residual"] <= 5e-10, f"{fname} {r['method']} rel_residual too large"
            assert r["balance_rel_err"] <= 1e-10, f"{fname} {r['method']} Kirchhoff/energy balance broke"
            assert abs(r["sum_x"] - sums[0]) / max(1.0, abs(sums[0])) < 1e-8

    ncu = json.loads((res / "ncu_summary.json").read_text(encoding="utf-8"))
    assert "ncu_fused_1024.csv" in ncu and "ncu_mixed_1024.csv" in ncu and "ncu_cusparse_1024.csv" in ncu
    assert (ROOT / "docs" / "chiplet_signoff.svg").exists()


if __name__ == "__main__":
    test_cpu_physics_and_mtx()
    test_committed_artifacts_consistent()
    print("ALL TESTS PASSED")
