#!/usr/bin/env python3
"""Summarize Nsight Compute (ncu --csv) outputs into results/ncu_summary.json."""
from __future__ import annotations

import csv
import json
import pathlib
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parent.parent


def parse_file(csv_path: pathlib.Path) -> list[dict]:
    lines = [
        line
        for line in csv_path.read_text(encoding="utf-8-sig", errors="ignore").splitlines()
        if line.startswith('"')
    ]
    if not lines:
        return []
    reader = csv.DictReader(lines)
    by_k: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
    for row in reader:
        k = row["Kernel Name"].split("(")[0].removeprefix("void ").strip()
        kid = row["ID"]
        metric = row["Metric Name"]
        val_str = row["Metric Value"].replace(",", "").strip()
        try:
            by_k[(kid, k)][metric] = float(val_str)
        except ValueError:
            pass

    out = []
    seen = set()
    for (_kid, k), m in by_k.items():
        short_k = k[-52:] if len(k) > 52 else k
        if short_k in seen:
            continue
        seen.add(short_k)
        out.append(
            {
                "kernel": short_k,
                "dram_pct": m.get("dram__throughput.avg.pct_of_peak_sustained_elapsed", 0.0),
                "sm_pct": m.get("sm__throughput.avg.pct_of_peak_sustained_elapsed", 0.0),
                "l1_hit_pct": m.get("l1tex__t_sector_hit_rate.pct", 0.0),
                "l2_hit_pct": m.get("lts__t_sector_hit_rate.pct", 0.0),
                "occupancy_pct": m.get("sm__warps_active.avg.pct_of_peak_sustained_active", 0.0),
                "dram_read_mb": m.get("dram__bytes_read.sum", 0.0) / 1e6,
                "dram_write_mb": m.get("dram__bytes_write.sum", 0.0) / 1e6,
            }
        )
    return out


def main() -> None:
    results = ROOT / "results"
    summary: dict[str, list[dict]] = {}
    for fname in ("ncu_cusparse_1024.csv", "ncu_fused_1024.csv", "ncu_mixed_1024.csv"):
        p = results / fname
        if not p.exists():
            continue
        rows = parse_file(p)
        summary[fname] = rows
        print(f"=== {fname} ===")
        for r in rows:
            print(
                f"  {r['kernel']:52s} | DRAM={r['dram_pct']:5.1f}% | SM={r['sm_pct']:5.1f}% | "
                f"L1={r['l1_hit_pct']:5.1f}% | L2={r['l2_hit_pct']:5.1f}% | Occ={r['occupancy_pct']:5.1f}% | "
                f"Rd={r['dram_read_mb']:5.1f}MB Wr={r['dram_write_mb']:5.1f}MB"
            )
    (results / "ncu_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
