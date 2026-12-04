"""Plot current VCK5000 results with sparse/dense halves of each bar position."""
import csv
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/daie-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parent
CURRENT = ROOT / 'vck5000_sparse_dense'
REGISTRY = json.loads((CURRENT / 'CURRENT.json').read_text())
SOURCE = CURRENT / REGISTRY['summary']
OUT = ROOT / 'plots'
# Power assumptions retained from the archived paper plotting notebook.
# These are build-table values, not sparse/dense power measurements.
BUILDS = [
    ('HEPHAESTUS-bram', 'HEPHAESTUS BRAM', '#ffffff', '///', 36),
    ('HEPHAESTUS-uram', 'HEPHAESTUS URAM', '#ffffff', '...', 36),
    ('1+1scalarmath', 'Scalar 1+1', '#fb8072', '+++', 21),
    ('1+1', 'DAIE 1+1', '#d2b6e8', '..', 21),
    ('1+8', 'DAIE 1+8', '#5abf78', 'oo', 21),
    ('1+16', 'DAIE 1+16', '#f8cf78', '\\\\', 22),
    ('1+32-8-4', 'DAIE 1+32-8-4', '#a77bd2', 'xx', 23),
    ('1+32-16-2', 'DAIE 1+32-16-2', '#2f9f97', '++', 23),
]


def main():
    rows = list(csv.DictReader(SOURCE.open()))
    lookup = {(r['variant'], r['mode'], int(r['size'])): r for r in rows}
    sizes = [512, 1024, 2048, 4096]
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'hatch.linewidth': 0.5, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    width = 0.096
    exported = []
    for i, (variant, label, color, hatch, power) in enumerate(BUILDS):
        base = np.array(to_rgb(color))
        for mode, side in [('sparse', -1), ('dense', 1)]:
            shade = base * 0.42 + 0.58 if mode == 'sparse' else base * 0.78
            x = np.arange(4) + (i - 3.5) * width + side * width / 4
            records = [lookup[(variant, mode, size)] for size in sizes]
            latency = np.array([float(r['t_total_mean_ms']) for r in records])
            std = np.array([float(r['t_total_std_ms']) for r in records])
            error = np.array([abs(float(r['mi_diff'])) for r in records])
            for ax, values, spread in zip(axes, [latency, power * latency, error],
                                          [std, power * std, None]):
                ax.bar(x, values, width=width * 0.46, color=shade,
                       edgecolor='#333333', linewidth=0.5, hatch=hatch,
                       yerr=spread, error_kw={'elinewidth': 0.55, 'capsize': 1.2})
            for r, lat, err in zip(records, latency, error):
                exported.append({'variant': variant, 'mode': mode, 'size': r['size'],
                                 'latency_ms': lat, 'power_assumption_w': power,
                                 'estimated_energy_mj': power * lat,
                                 'absolute_mi_error_bits': err})
    labels = ['(a) Total latency (ms)', '(b) Estimated energy per image (mJ)',
              '(c) Absolute MI error']
    for ax, label in zip(axes, labels):
        ax.set_ylabel(label)
        ax.set_axisbelow(True)
        ax.grid(axis='y', alpha=0.22)
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_xlim(-0.5, 3.5)
    axes[2].set_yscale('log')
    axes[2].set_ylim(7e-7, 0.15)
    axes[2].set_xticks(range(4), [f'{s} × {s}' for s in sizes])
    axes[2].set_xlabel('Image size (pixels)')
    handles = [Patch(facecolor=color, edgecolor='#333333', hatch=hatch, label=label)
               for _, label, color, hatch, _ in BUILDS]
    fig.legend(handles=handles, loc='upper center', ncol=4,
               bbox_to_anchor=(0.5, 0.995), frameon=False)
    fig.legend(handles=[Patch(facecolor='#dedede', edgecolor='#333333', label='Sparse: left / light'),
                        Patch(facecolor='#666666', edgecolor='#333333', label='Dense: right / dark')],
               loc='upper center', bbox_to_anchor=(0.5, 0.927), ncol=2, frameon=False)
    fig.text(0.5, 0.012,
             'Latency: mean ± 1 SD, 95 runs after 5 warm-ups. Energy: fixed build-table power × total latency.\n'
             'Error: final recorded MI versus CPU reference, one input pair per case. URAM v2 excluded.',
             ha='center', va='bottom', fontsize=9)
    fig.subplots_adjust(top=0.865, bottom=0.115, left=0.095, right=0.985, hspace=0.14)
    OUT.mkdir(exist_ok=True)
    stem = OUT / 'sparse_dense_latency_energy_error_bars'
    for suffix in ['pdf', 'svg', 'png']:
        fig.savefig(stem.with_suffix('.' + suffix), dpi=220)
    with stem.with_suffix('.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(exported[0]))
        writer.writeheader()
        writer.writerows(exported)
    print(stem.with_suffix('.pdf'))
    plt.close(fig)
    plot_separate(lookup, sizes, exported)


def plot_separate(lookup, sizes, exported):
    """Use identical scales and implementation styles for both input modes."""
    maxima = [0.0, 0.0]
    minima = [float("inf"), float("inf")]
    for (variant, mode, size), record in lookup.items():
        power = next(b[4] for b in BUILDS if b[0] == variant)
        upper = float(record['t_total_mean_ms']) + float(record['t_total_std_ms'])
        lower = max(float(record["t_total_mean_ms"]) - float(record["t_total_std_ms"]), float(record["t_total_mean_ms"]) * 0.1)
        minima[0] = min(minima[0], lower)
        minima[1] = min(minima[1], lower * power)
        maxima[0] = max(maxima[0], upper)
        maxima[1] = max(maxima[1], upper * power)
    for mode in ['dense', 'sparse']:
        fig, axes = plt.subplots(1, 3, figsize=(24, 7))
        for i, (variant, label, color, hatch, power) in enumerate(BUILDS):
            records = [lookup[(variant, mode, size)] for size in sizes]
            latency = np.array([float(r['t_total_mean_ms']) for r in records])
            std = np.array([float(r['t_total_std_ms']) for r in records])
            error = np.array([abs(float(r['mi_diff'])) for r in records])
            x = np.arange(len(sizes)) + (i - 3.5) * 0.096
            for ax, values, spread in zip(axes, [latency, power * latency, error],
                                          [std, power * std, None]):
                bars = ax.bar(x, values, width=0.088, color=color, hatch=hatch,
                       edgecolor='#333333', linewidth=0.5, yerr=spread,
                       error_kw={'elinewidth': 0.8, 'capsize': 3})
                for j, (bar, value) in enumerate(zip(bars, values)):
                    top = value + (spread[j] if spread is not None else 0)
                    text = f'{value:.1e}' if spread is None else (f'{value:.0f}' if value > 100 else f'{value:.2f}' if value < 1 else f'{value:.1f}')
                    ax.annotate(text, (bar.get_x() + bar.get_width() / 2, top),
                                xytext=(0, 4), textcoords='offset points',
                                ha='center', va='bottom', rotation=90, fontsize=13)
        for ax, label in zip(axes, ['Latency (ms)', 'Energy (mJ)', 'Absolute MI error']):
            ax.set_ylabel(label, fontsize=20, fontweight="bold")
            ax.set_xlabel("Image size", fontsize=20, fontweight="bold")
            ax.set_xticks(range(4), [f"{size} × {size}" for size in sizes])
            ax.tick_params(axis="both", which="major", labelsize=15, width=1.1, length=5)
            ax.set_yscale("log")
            ax.set_axisbelow(True)
            ax.grid(axis='y', alpha=0.22)
            ax.spines[['top', 'right']].set_visible(False)
            ax.set_xlim(-0.5, 3.5)
        for ax, minimum, maximum in zip(axes[:2], minima, maxima):
            ax.set_ylim(minimum * 0.65, maximum * 4)
        axes[2].set_yscale('log')
        axes[2].set_ylim(7e-7, 0.4)
        axes[2].set_xticks(range(4), [f'{s} × {s}' for s in sizes])
        handles = [Patch(facecolor=color, edgecolor='#333333', hatch=hatch, label=label)
                   for _, label, color, hatch, _ in BUILDS]
        fig.legend(handles=handles, loc='upper center', ncol=4,
                   bbox_to_anchor=(0.5, 0.995), fontsize=19, frameon=True,
                   edgecolor='#888888', framealpha=0.94)
        fig.subplots_adjust(top=0.79, bottom=0.16, left=0.045, right=0.99, wspace=0.25)
        stem = OUT / f'{mode}_latency_energy_error_bars'
        for suffix in ['pdf', 'svg', 'png']:
            fig.savefig(stem.with_suffix('.' + suffix), dpi=220)
        with stem.with_suffix('.csv').open('w') as f:
            writer = csv.DictWriter(f, fieldnames=list(exported[0]))
            writer.writeheader()
            writer.writerows(r for r in exported if r['mode'] == mode)
        plt.close(fig)
        print(stem.with_suffix('.pdf'))


if __name__ == '__main__':
    main()
