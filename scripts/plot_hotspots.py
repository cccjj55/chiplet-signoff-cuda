"""Render sampled temperature, PDN drop and their overlap. Requires NumPy + Matplotlib."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from hotspots import ROOT, PITCH, GRID, STEP, read_field, summarize


def main():
    fields = [read_field(ROOT / "results", name) for name in ("thermal", "irdrop")]
    report = summarize(fields)
    bg, ink, dim = "#0e1829", "#f1f6ff", "#abc0d7"
    colors = ["#ffa45e", "#58d8ef", "#f5f3d4"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": ink,
                         "xtick.color": dim, "ytick.color": dim, "axes.labelcolor": dim})
    fig = plt.figure(figsize=(14, 6.6), facecolor=bg)
    fig.text(.04, .909, "Where do heat and voltage drop overlap?", weight="bold", size=21)
    fig.text(.04, .842, "Two steady-state solves   /   512 × 512 cells   /   1 in 16 cells sampled   /   Coordinates in mm",
             color=dim, size=12)
    fig.text(.961, .915, "CHIPLET    /    CUDA PCG", color=colors[1], weight="bold", size=12, ha="right")
    coords = (np.arange(0, GRID, STEP) + 0.5) * PITCH
    axes = [fig.add_axes([.04 + i*.32, .18, .28, .28*14/6.6], facecolor="#1d2b40")
            for i in range(3)]
    for ax in axes:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=4, labelsize=10)
    masks = []
    for i, (ax, field, label, cmap, key, unit) in enumerate(zip(
            axes, fields, ("Temperature", "IR drop"), ("inferno", "viridis"),
            ("temperature_C", "drop_mV"), ("°C", "mV"))):
        values = np.array([[field[x, y] for x in range(0, GRID, STEP)]
                           for y in range(0, GRID, STEP)])
        masks.append(values >= report[key]["p99"])
        im = ax.pcolormesh(coords, coords, values, shading="nearest", cmap=cmap)
        ax.add_patch(Rectangle((6.75, 4.5), 2, 2, ec="white", lw=1.6, fill=False))
        ax.set(xticks=[0, 3, 6, 9, 12], yticks=[0, 3, 6, 9, 12])
        ax.set_title(label, loc="left", size=14, weight="bold", pad=9)
        ax.set_title(f'{report[key]["max"]:.2f} {unit}', loc="right", size=13, color=colors[i])
        fig.colorbar(im, cax=fig.add_axes([.04+i*.32, .081, .28, .019]), orientation="horizontal")
    zoom = axes[-1]
    zoom.set_title("P99 overlap", loc="left", size=14, weight="bold", pad=9)
    zoom.set_title(f'{report["shared_samples"]} shared', loc="right", size=13, color=colors[2])
    zoom.set(xlim=(6.75, 8.75), ylim=(4.5, 6.5), xticks=[7, 7.5, 8, 8.5],
             yticks=[4.5, 5, 5.5, 6, 6.5])
    classes = masks[0].astype(int) + 2*masks[1].astype(int)
    for idx, (label, color) in enumerate(zip(("Heat", "Drop", "Both"), colors)):
        js, ix = np.where(classes == idx+1)
        zoom.scatter(coords[ix], coords[js], marker="s", s=80, color=color, linewidth=0)
        fig.text(.68 + idx*.095, .078, f"{label}  {len(ix)}", size=12, weight="bold", color=color)
    fig.text(.68, .029, f'Peak separation   {report["peak_distance_mm"]:.3f} mm', size=11, color=dim)
    fig.savefig(ROOT / "docs" / "hotspots.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    main()
