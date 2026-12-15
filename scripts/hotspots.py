"""Audit co-located thermal and PDN samples on the 512² synthetic layout."""
import argparse
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GRID = 512
STEP = GRID // 128
PITCH = 12 / GRID
KEYS = {(i, j) for j in range(0, GRID, STEP) for i in range(0, GRID, STEP)}


def mm(key):
    return tuple((k + 0.5) * PITCH for k in key)


def read_field(folder, name):
    path = folder / f"field_{name}_512.csv"
    values = {}
    with path.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            key = int(row["i"]), int(row["j"])
            val = float(row["val"])
            if key in values or not math.isfinite(val):
                raise ValueError(f"{path} duplicate or non-finite sample at {key}")
            pos = float(row["x_mm"]), float(row["y_mm"])
            # CSV exports have six significant digits.
            if not all(math.isclose(a, b, abs_tol=5.1e-5) for a, b in zip(pos, mm(key))):
                raise ValueError(f"{path} mismatched coordinates at {key}")
            values[key] = val * (1000 if name == "irdrop" else 1)
    if set(values) != KEYS:
        raise ValueError(f"{path} expected a 128 × 128 sample grid with stride 4")
    return values


def summarize(fields):
    report = {"grid": GRID, "sample_stride": STEP, "sample_count": len(KEYS)}
    top, peaks = [], []
    for name, field in zip(("temperature_C", "drop_mV"), fields):
        ordered = sorted(field.values())
        p99 = ordered[math.ceil(0.99 * len(ordered)) - 1]
        tail = {k for k, val in field.items() if val >= p99}
        peak = max(field, key=field.get)
        top.append(tail)
        peaks.append(mm(peak))
        report[name] = dict(min=ordered[0], p99=p99, max=field[peak], peak_xy_mm=mm(peak),
                            samples_at_or_above_p99=len(tail))
    overlap = top[0] & top[1]
    report.update(shared_samples=len(overlap), peak_distance_mm=math.dist(*peaks),
                  jaccard=len(overlap) / len(top[0] | top[1]))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fields", type=Path, default=ROOT / "results")
    parser.add_argument("--compare", type=Path, help="second directory of exported 512² fields")
    args = parser.parse_args()
    names = ("thermal", "irdrop")
    fields = [read_field(args.fields, name) for name in names]
    report = summarize(fields)
    if args.compare:
        # One last-decimal unit in the exported CSV, expressed as °C or mV.
        for name, values, limit in zip(names, fields, (0.00101, 0.000101)):
            check = read_field(args.compare, name)
            delta = max(abs(values[k]-check[k]) for k in KEYS)
            if delta > limit:
                raise ValueError(f"{name} sample difference {delta} exceeds {limit}")
            report[f"max_delta_{name}"] = delta
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
