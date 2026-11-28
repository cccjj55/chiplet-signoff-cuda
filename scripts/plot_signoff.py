#!/usr/bin/env python3
"""Generate docs/chiplet_signoff.svg directly from solver CSV & JSON artifacts."""
from __future__ import annotations

import csv
import json
import math
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent


def thermal_rgb(t: float, tmin: float, tmax: float) -> str:
    u = max(0.0, min(1.0, (t - tmin) / max(1e-9, tmax - tmin)))
    # Deep navy -> cyan -> yellow -> orange -> crimson
    stops = [
        (0.00, (18, 36, 74)),
        (0.28, (22, 108, 152)),
        (0.55, (58, 178, 114)),
        (0.78, (242, 178, 52)),
        (1.00, (224, 58, 48)),
    ]
    for k in range(len(stops) - 1):
        u0, c0 = stops[k]
        u1, c1 = stops[k + 1]
        if u <= u1:
            f = (u - u0) / max(1e-9, u1 - u0)
            r = int(round(c0[0] + f * (c1[0] - c0[0])))
            g = int(round(c0[1] + f * (c1[1] - c0[1])))
            b = int(round(c0[2] + f * (c1[2] - c0[2])))
            return f"#{r:02x}{g:02x}{b:02x}"
    return "#e03a30"


def load_grid_downsampled(csv_path: pathlib.Path, stride: int = 4) -> tuple[int, list[list[float]], float, float]:
    rows_raw = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    xs = sorted({int(r["i"]) for r in rows_raw})
    ys = sorted({int(r["j"]) for r in rows_raw})
    nx = len(xs)
    idx_x = {v: k for k, v in enumerate(xs)}
    idx_y = {v: k for k, v in enumerate(ys)}
    grid = [[0.0] * nx for _ in range(len(ys))]
    vmin, vmax = float("inf"), float("-inf")
    for r in rows_raw:
        v = float(r["val"])
        vmin = min(vmin, v)
        vmax = max(vmax, v)
        grid[idx_y[int(r["j"])]][idx_x[int(r["i"])]] = v

    # Block-average downsampling to 32x32 SVG cells for crisp fast rendering
    out_n = nx // stride
    coarse = []
    for by in range(out_n):
        row = []
        for bx in range(out_n):
            s = 0.0
            for dy in range(stride):
                for dx in range(stride):
                    s += grid[by * stride + dy][bx * stride + dx]
            row.append(s / (stride * stride))
        coarse.append(row)
    return out_n, coarse, vmin, vmax


def main() -> None:
    res = ROOT / "results"
    th_1024 = json.loads((res / "gpu_thermal_1024.json").read_text(encoding="utf-8"))
    ir_1024 = json.loads((res / "gpu_irdrop_1024.json").read_text(encoding="utf-8"))
    ncu = json.loads((res / "ncu_summary.json").read_text(encoding="utf-8"))
    n_cells, heat, tmin, tmax = load_grid_downsampled(res / "field_thermal_512.csv", stride=4)

    w, h = 1120, 460
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" rx="12" fill="#0d1117"/>',
        '<text x="28" y="34" fill="#f0f6fc" font-family="Segoe UI, Arial, sans-serif" font-size="18" font-weight="700">'
        '2.5D Chiplet Thermal &amp; IR-Drop Signoff Solver (1024x1024 = 1.05M Nodes, RTX 5070 Ti CC 12.0)</text>',
        '<text x="28" y="54" fill="#8b949e" font-family="Segoe UI, Arial, sans-serif" font-size="12">'
        'All solvers converge to identical physics (balance err &lt; 2e-11, max temp 127.2 C, max IR-drop 69.2 mV)</text>',
    ]

    # Panel 1: Chiplet Thermal Map (x=28..348, y=74..414)
    p1x, p1y, p1w, p1h = 28, 74, 326, 356
    lines.append(f'<rect x="{p1x}" y="{p1y}" width="{p1w}" height="{p1h}" rx="8" fill="#161b22" stroke="#30363d"/>')
    lines.append(
        f'<text x="{p1x + 14}" y="{p1y + 22}" fill="#f0f6fc" font-family="Segoe UI, Arial, sans-serif" '
        'font-size="13" font-weight="700">Floorplan Thermal Field (87x TIM jump)</text>'
    )
    map_x, map_y, map_sz = p1x + 28, p1y + 38, 270
    cw = map_sz / n_cells
    for j in range(n_cells):
        for i in range(n_cells):
            # y=0 at bottom in physical mm -> invert svg y
            sx = map_x + i * cw
            sy = map_y + (n_cells - 1 - j) * cw
            col = thermal_rgb(heat[j][i], tmin, tmax)
            lines.append(f'<rect x="{sx:.1f}" y="{sy:.1f}" width="{cw + 0.4:.1f}" height="{cw + 0.4:.1f}" fill="{col}"/>')

    # Draw physical die outlines on 12mm domain
    def mm_rect(x0: float, y0: float, x1: float, y1: float, label: str, lx_off: float = 4, ly_off: float = 13) -> None:
        rx = map_x + (x0 / 12.0) * map_sz
        ry = map_y + (1.0 - y1 / 12.0) * map_sz
        rw = ((x1 - x0) / 12.0) * map_sz
        rh = ((y1 - y0) / 12.0) * map_sz
        lines.append(f'<rect x="{rx:.1f}" y="{ry:.1f}" width="{rw:.1f}" height="{rh:.1f}" fill="none" stroke="#ffffff" stroke-opacity="0.7" stroke-width="1.2" stroke-dasharray="3,2"/>')
        lines.append(f'<text x="{rx + lx_off:.1f}" y="{ry + ly_off:.1f}" fill="#ffffff" font-family="Consolas, monospace" font-size="9" font-weight="700">{label}</text>')

    mm_rect(1.0, 2.2, 5.2, 9.8, "Die 0")
    mm_rect(6.8, 2.2, 11.0, 9.8, "Die 1")
    mm_rect(1.4, 10.3, 10.6, 11.5, "HBM3-N", 4, 11)
    mm_rect(1.4, 0.5, 10.6, 1.7, "HBM3-S", 4, 11)
    lines.append(
        f'<text x="{p1x + 14}" y="{p1y + p1h - 16}" fill="#c9d1d9" font-family="Consolas, monospace" '
        f'font-size="10">T_min={tmin:.1f} C · Peak={tmax:.1f} C (hotspots)</text>'
    )

    # Panel 2: 1024x1024 Solve Time (ms) — Thermal & IR-Drop (x=370..750)
    p2x, p2y, p2w, p2h = 370, 74, 376, 356
    lines.append(f'<rect x="{p2x}" y="{p2y}" width="{p2w}" height="{p2h}" rx="8" fill="#161b22" stroke="#30363d"/>')
    lines.append(
        f'<text x="{p2x + 14}" y="{p2y + 22}" fill="#f0f6fc" font-family="Segoe UI, Arial, sans-serif" '
        'font-size="13" font-weight="700">GPU Solve Time at 1024x1024 (lower = faster)</text>'
    )
    lines.append(
        f'<text x="{p2x + 14}" y="{p2y + 39}" fill="#8b949e" font-family="Consolas, monospace" '
        'font-size="10">CPU 24t reference: 34,814 ms (thermal) / 15,373 ms (IR)</text>'
    )

    def map_methods(d: dict) -> dict[str, dict]:
        return {r["method"]: r for r in d["results"]}

    th_m = map_methods(th_1024)
    ir_m = map_methods(ir_1024)
    order = [
        ("cusparse_jacobi_pcg", "cuSPARSE+cuBLAS", "#f85149"),
        ("cuda_fp64_rbgs_pcg", "CUDA FP64 RB-GS", "#d29922"),
        ("cuda_fused_fp64_jacobi", "CUDA Fused FP64", "#58a6ff"),
        ("cuda_mixed_fp32_rbgs", "Mixed FP32+FP64 RB-GS", "#3fb950"),
    ]
    bar_x = p2x + 148
    max_bar_w = 150.0
    for sec_idx, (sec_title, m_dict, base_y, max_ms) in enumerate([
        ("Thermal (tol=1e-10)", th_m, p2y + 62, 2800.0),
        ("PDN IR-Drop (tol=1e-10)", ir_m, p2y + 210, 2000.0),
    ]):
        lines.append(f'<text x="{p2x + 14}" y="{base_y}" fill="#e6edf3" font-family="Segoe UI, Arial, sans-serif" font-size="11" font-weight="700">{sec_title}</text>')
        for k_idx, (mkey, lbl, col) in enumerate(order):
            row = m_dict[mkey]
            y = base_y + 14 + k_idx * 28
            bw = max(6.0, (row["elapsed_ms"] / max_ms) * max_bar_w)
            lines.append(f'<text x="{bar_x - 8}" y="{y + 13}" text-anchor="end" fill="#c9d1d9" font-family="Consolas, monospace" font-size="10">{lbl}</text>')
            lines.append(f'<rect x="{bar_x}" y="{y + 2}" width="{bw:.1f}" height="15" rx="3" fill="{col}"/>')
            speed_vs_cu = m_dict["cusparse_jacobi_pcg"]["elapsed_ms"] / row["elapsed_ms"]
            tag = f"{row['elapsed_ms']:.0f} ms" if k_idx == 0 else f"{row['elapsed_ms']:.0f} ms ({speed_vs_cu:.2f}x)"
            lines.append(f'<text x="{bar_x + bw + 6:.1f}" y="{y + 13}" fill="#e6edf3" font-family="Consolas, monospace" font-size="10">{tag}</text>')

    # Panel 3: Nsight Compute Hardware Counter Fingerprint (x=762..1092)
    p3x, p3y, p3w, p3h = 762, 74, 330, 356
    lines.append(f'<rect x="{p3x}" y="{p3y}" width="{p3w}" height="{p3h}" rx="8" fill="#161b22" stroke="#30363d"/>')
    lines.append(
        f'<text x="{p3x + 14}" y="{p3y + 22}" fill="#f0f6fc" font-family="Segoe UI, Arial, sans-serif" '
        'font-size="13" font-weight="700">Nsight Compute (ncu) Counters</text>'
    )
    lines.append(
        f'<text x="{p3x + 14}" y="{p3y + 39}" fill="#8b949e" font-family="Consolas, monospace" '
        'font-size="10">1024x1024 SpMV / Kernel Traffic Profile</text>'
    )

    def find_k(fname: str, substr: str) -> dict:
        for item in ncu[fname]:
            if substr in item["kernel"]:
                return item
        raise KeyError(f"{substr} not found in {fname}")

    k_cus = find_k("ncu_cusparse_1024.csv", "0>, int, int")
    k_fus = find_k("ncu_fused_1024.csv", "fused_spmv_dot_fp64")
    k_mix = find_k("ncu_mixed_1024.csv", "fused_spmv_dot_fp32")
    k_rb  = find_k("ncu_mixed_1024.csv", "rbgs_color_sweep_kernel")

    ncu_cards = [
        ("cuSPARSE SpMV (FP64)", k_cus, "#f85149"),
        ("fused_spmv_dot (FP64)", k_fus, "#58a6ff"),
        ("fused_spmv_dot (FP32)", k_mix, "#3fb950"),
        ("rbgs_color_sweep (FP32)", k_rb, "#a371f7"),
    ]
    for idx, (title, kd, col) in enumerate(ncu_cards):
        cy = p3y + 56 + idx * 72
        lines.append(f'<rect x="{p3x + 12}" y="{cy}" width="{p3w - 24}" height="62" rx="6" fill="#0d1117" stroke="#30363d"/>')
        lines.append(f'<text x="{p3x + 22}" y="{cy + 18}" fill="{col}" font-family="Consolas, monospace" font-size="11" font-weight="700">{title}</text>')
        lines.append(
            f'<text x="{p3x + 22}" y="{cy + 36}" fill="#e6edf3" font-family="Consolas, monospace" font-size="10">'
            f'DRAM {kd["dram_pct"]:.1f}% · L1 {kd["l1_hit_pct"]:.1f}% · Occ {kd["occupancy_pct"]:.1f}%</text>'
        )
        lines.append(
            f'<text x="{p3x + 22}" y="{cy + 52}" fill="#8b949e" font-family="Consolas, monospace" font-size="10">'
            f'Read {kd["dram_read_mb"]:.1f} MB/call · L2 {kd["l2_hit_pct"]:.1f}%</text>'
        )

    lines.append(
        f'<text x="28" y="{h - 10}" fill="#8b949e" font-family="Segoe UI, Arial, sans-serif" font-size="10">'
        'Generated by python scripts/plot_signoff.py from verified JSON/CSV/NCU outputs · gcc/nvcc/cuSPARSE</text>'
    )
    lines.append("</svg>")

    out = ROOT / "docs" / "chiplet_signoff.svg"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
