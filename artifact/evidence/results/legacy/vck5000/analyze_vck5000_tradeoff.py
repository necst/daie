#!/usr/bin/env python3
"""Summarize VCK5000 MI benchmark timing/accuracy and plot the trade-off.

Reads the 24 repetition CSVs from the updated HPCA data folder and writes a
per-configuration/per-size table plus a PDF and PNG trade-off plot.
"""
from __future__ import annotations

import csv
import glob
import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


INPUT_DIR = Path("/Users/giacomobrunetta/Downloads/HPCA_4_10_dataAccuracy")
OUT_DIR = Path(__file__).resolve().parent / "vck5000"
CONFIG_RE = re.compile(r"DAIE_(.+)_(\d+)_(\d+)\.csv$")


def load_data():
    grouped = defaultdict(list)
    for filename in sorted(glob.glob(str(INPUT_DIR / "DAIE_*.csv"))):
        match = CONFIG_RE.search(os.path.basename(filename))
        if not match:
            continue
        config, rows, cols = match.group(1), int(match.group(2)), int(match.group(3))
        with open(filename, newline="") as source:
            for row in csv.DictReader(source):
                row.update(config=config, rows=rows, cols=cols, image_size=rows * cols)
                for key in ("t_total_ns", "t_kernel_ns", "mi_cpu", "mi_hw", "mi_diff"):
                    row[key] = float(row[key])
                grouped[(config, rows, cols)].append(row)
    return grouped


def main():
    data = load_data()
    if not data:
        raise SystemExit(f"No DAIE CSV inputs found in {INPUT_DIR}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summaries = []
    for (config, rows, cols), records in sorted(data.items()):
        # Exclude the first five runs as warm-up from all timing and accuracy
        # summaries. Repetitions are loaded in CSV order (0 through 99).
        records = records[5:]
        total_ns = np.array([r["t_total_ns"] for r in records])
        kernel_ns = np.array([r["t_kernel_ns"] for r in records])
        summaries.append({
            "config": config,
            "rows": rows,
            "cols": cols,
            "image_pixels": rows * cols,
            "repetitions": len(records),
            "median_total_ms": float(np.median(total_ns) / 1e6),
            "median_kernel_ms": float(np.median(kernel_ns) / 1e6),
            "throughput_megapixels_s": float((rows * cols) / (np.median(total_ns) / 1e9) / 1e6),
            "mi_cpu": float(np.median([r["mi_cpu"] for r in records])),
            "mi_hw": float(np.median([r["mi_hw"] for r in records])),
            "abs_mi_error": float(np.median([abs(r["mi_diff"]) for r in records])),
        })

    csv_path = OUT_DIR / "vck5000_accuracy_performance.csv"
    with csv_path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(summaries[0]))
        writer.writeheader()
        for summary in summaries:
            row = dict(summary)
            row["config"] = row["config"].replace("plus", "+")
            writer.writerow(row)

    # Human-readable LaTeX table, grouped by input size.
    tex_path = OUT_DIR / "vck5000_accuracy_performance.tex"
    with tex_path.open("w") as output:
        output.write("% Median over repetitions. Throughput includes host upload/download.\n")
        output.write("\\begin{tabular}{llrrr}\n\\toprule\n")
        output.write("Image size & Configuration & Total (ms) & MPixel/s & $|\\Delta MI|$ \\\\\n\\midrule\n")
        for s in summaries:
            name = s["config"].replace("plus", "+").replace("_", r"\\_")
            size = f"{s['rows']}\\times{s['cols']}"
            output.write(f"{size} & {name} & {s['median_total_ms']:.3f} & {s['throughput_megapixels_s']:.2f} & {s['abs_mi_error']:.3g} \\\\\n")
        output.write("\\bottomrule\n\\end{tabular}\n")

    # Build a dependency-free SVG. The y axis is logarithmic because the
    # observed absolute MI errors span more than an order of magnitude.
    configs = sorted({s["config"] for s in summaries})
    sizes = sorted({s["image_pixels"] for s in summaries})
    # Okabe-Ito palette (colorblind-safe).
    colors = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9"]
    width, height = 1100, 900
    panel_w, panel_h = 450, 310
    panel_origins = [(80, 65), (610, 65), (80, 445), (610, 445)]
    xs = [s["median_total_ms"] for s in summaries]
    ys = [s["abs_mi_error"] for s in summaries]
    xmin, xmax = 0.1, max(xs) * 1.08
    ymin, ymax = min(ys) / 1.5, max(ys) * 1.7
    logmin, logmax = np.log10(ymin), np.log10(ymax)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<style>text{font-family:Arial,sans-serif;fill:#222}.tick{font-size:10px}.label{font-size:12px}.title{font-size:20px;font-weight:bold}</style>',
           f'<text class="title" x="{width/2}" y="28" text-anchor="middle">VCK5000 performance–accuracy trade-off</text>']
    for panel_idx, size in enumerate(sizes):
        ox, oy = panel_origins[panel_idx]
        left, right, top, bottom = ox + 55, ox + panel_w - 15, oy + 34, oy + panel_h - 48
        def px(x): return left + (x - xmin) / (xmax - xmin) * (right - left)
        def py(y): return bottom - (np.log10(y) - logmin) / (logmax - logmin) * (bottom - top)
        side = int(np.sqrt(size))
        svg.append(f'<text class="label" x="{(left+right)/2}" y="{oy+18}" text-anchor="middle">{side}×{side}</text>')
        for tick in (0.1, 0.5, 1, 2, 5, 10, 15):
            if xmin <= tick <= xmax:
                x = px(tick)
                svg.extend([f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{bottom}" stroke="#ddd"/>',
                            f'<text class="tick" x="{x:.1f}" y="{bottom+15}" text-anchor="middle">{tick:g}</text>'])
        for power in range(int(np.floor(logmin)), int(np.ceil(logmax)) + 1):
            for multiplier in (1, 2, 5):
                tick = multiplier * 10.0**power
                if ymin <= tick <= ymax:
                    y = py(tick)
                    svg.extend([f'<line x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}" stroke="#ddd"/>',
                                f'<text class="tick" x="{left-6}" y="{y+3:.1f}" text-anchor="end">{tick:g}</text>'])
        svg.extend([f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="#333"/>',
                    f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="#333"/>',
                    f'<text class="tick" transform="translate({ox+12} {(top+bottom)/2}) rotate(-90)" text-anchor="middle">Absolute MI error (lower is better)</text>',
                    f'<text class="tick" x="{(left+right)/2}" y="{bottom+34}" text-anchor="middle">End-to-end latency (ms; lower is better)</text>'])
        for i, config in enumerate(configs):
            s = next(p for p in summaries if p["config"] == config and p["image_pixels"] == size)
            x, y = px(s["median_total_ms"]), py(s["abs_mi_error"])
            color = colors[i % len(colors)]
            if config == "1plus1scalarmath":
                svg.append(f'<path d="M{x:.1f},{y-8:.1f} L{x+8:.1f},{y:.1f} L{x:.1f},{y+8:.1f} L{x-8:.1f},{y:.1f} Z" fill="{color}" stroke="#222"/>')
            elif config == "1plus1":
                svg.append(f'<path d="M{x:.1f},{y-7:.1f} L{x+7:.1f},{y+6:.1f} L{x-7:.1f},{y+6:.1f} Z" fill="{color}" stroke="#222"/>')
            else:
                svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="{color}" stroke="#222"/>')
    # Keep the configuration key in its own band below the panels so it
    # cannot collide with data labels or axes.
    svg.append('<text class="label" x="550" y="795" text-anchor="middle">Configuration</text>')
    for i, config in enumerate(configs):
        col, row = i % 3, i // 3
        x, y = 230 + col * 330, 825 + row * 28
        color = colors[i % len(colors)]
        if config == "1plus1scalarmath":
            svg.append(f'<path d="M{x},{y-12} L{x+8},{y-4} L{x},{y+4} L{x-8},{y-4} Z" fill="{color}" stroke="#222"/>')
        elif config == "1plus1":
            svg.append(f'<path d="M{x},{y-11} L{x+7},{y+2} L{x-7},{y+2} Z" fill="{color}" stroke="#222"/>')
        else:
            svg.append(f'<circle cx="{x}" cy="{y-4}" r="6" fill="{color}" stroke="#222"/>')
        display_name = config.replace("plus", "+")
        svg.append(f'<text class="tick" x="{x+12}" y="{y}">{display_name}</text>')
    svg.append('</svg>')
    plot_path = OUT_DIR / "vck5000_accuracy_performance_tradeoff.svg"
    plot_path.write_text("\n".join(svg))
    print(f"Wrote {csv_path}, {tex_path}, and {plot_path} ({len(summaries)} points).")


if __name__ == "__main__":
    main()
