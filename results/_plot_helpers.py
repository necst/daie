from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
import pandas as pd

try:
    from IPython.display import display
except ImportError:
    display = print

plt.rcParams.update({
    'figure.dpi': 110,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.alpha': 0.25,
    'axes.axisbelow': True,
    'font.size': 11,
    'hatch.linewidth': 0.6,
    'hatch.color': '#222222',
})

REQUIRED_CSVS = ('accuracy.csv', 'softmax_entropy.csv', 'throughput.csv')
SAVE_FIGURES = True


def find_results_dir():
    """Return the results directory whether the notebook is run from repo root or results/."""
    cwd = Path.cwd().resolve()
    candidates = [cwd, cwd / 'results']
    if cwd.name == 'results':
        candidates.append(cwd.parent / 'results')
    for candidate in candidates:
        if all((candidate / name).exists() for name in REQUIRED_CSVS):
            return candidate
    raise FileNotFoundError(
        f"Could not find {REQUIRED_CSVS}; run from the repo root or from results/."
    )


RESULT_DIR = find_results_dir()
PLOT_DIR = RESULT_DIR / 'plots'
PLOT_DIR.mkdir(exist_ok=True)


def load_csv(name, key_cols):
    """Load a result CSV and keep the newest appended row per logical key."""
    df = pd.read_csv(RESULT_DIR / name)
    missing = [col for col in key_cols if col not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing key columns: {missing}")
    return df.drop_duplicates(subset=key_cols, keep='last').reset_index(drop=True)


acc = load_csv(
    'accuracy.csv',
    ['machine', 'isa', 'precision', 'function', 'implementation', 'variant'],
)
se = load_csv(
    'softmax_entropy.csv',
    ['machine', 'isa', 'precision', 'workload', 'implementation', 'variant'],
)
thr = load_csv(
    'throughput.csv',
    ['machine', 'isa', 'precision', 'workload', 'function', 'implementation', 'variant'],
)

FUNCTION_ORDER = ['inv', 'exp2', 'log2']
WORKLOAD_ORDER = ['softmax', 'entropy']
CPU_MODELS = {
    'porthos': 'Ryzen 9 7940HS',
    'stellar': 'Xeon CPU Max 9462',
    'm5': 'Apple M5',
    'sami': 'Neoverse-N1',
}
ISA_LABELS = {'avx512': 'AVX-512', 'neon': 'NEON', 'aie': 'AIE-ML'}
HOST_ORDER = [
    'Xeon CPU Max 9462\nAVX-512',
    'Ryzen 9 7940HS\nAVX-512',
    'Ryzen 9 7940HS\nAIE-ML',
    'Apple M5\nNEON',
    'Neoverse-N1\nNEON',
]
FP32_HOST_ORDER = [host for host in HOST_ORDER if 'AIE-ML' not in host]

VARIANT_ORDER = [
    'scalar libm',
    'native div',
    'SLEEF u35',
    'SLEEF u10',
    'Highway',
    'Highway fast',
    'DAIE CPU safe',
    'DAIE CPU unsafe',
    # AIE implementations kept on the rightmost positions.
    'AIE API',
    'AIE-MLIR LUT',
    'DAIE AIE-ML',
    'DAIE AIE-ML safe',
]
VARIANT_COLORS = {
    # Neutral/reference implementations.
    'scalar libm': '#d9d9d9',
    'native div': '#bdbdbd',
    # SLEEF family: greens.
    'SLEEF u35': '#a8dba8',
    'SLEEF u10': '#5abf78',
    # Highway family: warm amber/orange.
    'Highway': '#f8cf78',
    'Highway fast': '#f2a65a',
    # AIE / MLIR family: purples.
    'AIE API': '#d2b6e8',
    'AIE-MLIR LUT': '#a77bd2',
    'DAIE AIE-ML': '#c49be3',
    'DAIE AIE-ML safe': '#7351b5',
    # DAIE CPU family: teals.
    'DAIE CPU safe': '#8bd6cf',
    'DAIE CPU unsafe': '#2f9f97',
}
VARIANT_HATCH = {
    'scalar libm': '',
    'native div': '++',
    'SLEEF u35': '..',
    'SLEEF u10': 'oo',
    'Highway': '//',
    'Highway fast': '\\\\',
    'AIE API': 'xx',
    'AIE-MLIR LUT': 'OO',
    'DAIE AIE-ML': '**',
    'DAIE AIE-ML safe': '///',
    'DAIE CPU safe': '///',
    'DAIE CPU unsafe': '\\\\\\',
}
BAR_KWARGS = dict(edgecolor='black', linewidth=0.7)


def host_label(row):
    model = CPU_MODELS.get(row['machine'], row['machine'])
    isa = ISA_LABELS.get(row['isa'], str(row['isa']).upper())
    return f"{model}\n{isa}"


def short_variant(row):
    lib = str(row['library']).lower()
    variant = str(row.get('variant', '')).lower()
    impl = str(row.get('implementation', '')).lower()

    if lib == 'libm':
        return 'scalar libm'
    if lib == 'native':
        return 'native div' if variant == 'div' or 'div' in impl else f"native {variant}"
    if lib == 'sleef':
        return 'SLEEF u10' if variant == 'u10' or 'u10' in impl else 'SLEEF u35'
    if lib == 'highway':
        return 'Highway fast' if variant == 'fast' or 'fast' in impl else 'Highway'
    if lib == 'aie_api':
        return 'AIE API'
    if lib == 'aie_runtime':
        return 'AIE-MLIR LUT' if variant == 'lut' or 'lut' in impl else f"AIE-MLIR {variant}"
    if lib == 'daie' and row['isa'] == 'aie':
        if variant == 'safe':
            return 'DAIE AIE-ML safe'
        return 'DAIE AIE-ML'
    if lib == 'daie':
        return 'DAIE CPU unsafe' if variant == 'unsafe' or 'unsafe' in impl else 'DAIE CPU safe'
    return f"{row['library']} {row.get('variant', '')}".strip()


for frame in (acc, se, thr):
    frame['host'] = frame.apply(host_label, axis=1)
    frame['variant_short'] = frame.apply(short_variant, axis=1)


def ordered_present(values, order):
    values = set(values)
    ordered = [item for item in order if item in values]
    ordered.extend(sorted(values - set(ordered)))
    return ordered


def pivot_metric(df, index, columns, values, index_order=None, column_order=None):
    if df.empty:
        return pd.DataFrame()
    pivot = df.pivot_table(index=index, columns=columns, values=values, aggfunc='first')
    if index_order is not None:
        pivot = pivot.reindex([item for item in index_order if item in pivot.index])
    if column_order is not None:
        pivot = pivot.reindex(columns=[item for item in column_order if item in pivot.columns])
    return pivot.dropna(axis=0, how='all').dropna(axis=1, how='all')


def legend_handles(variants):
    return [
        plt.Rectangle(
            (0, 0), 1, 1,
            facecolor=VARIANT_COLORS.get(variant, '#cccccc'),
            hatch=VARIANT_HATCH.get(variant, ''),
            edgecolor='black',
            linewidth=0.7,
            label=variant,
        )
        for variant in variants
    ]


def grouped_bar(ax, pivot, ylabel, title, *, log=False, label_format=None,
                upper_errors=None,
                x_positions=None, na_label=False, label_fontsize=7,
                label_rotation=0, fill=0.9, max_width=0.32):
    """Plot grouped bars from a pivot table with consistent styling.

    fill controls how much of each group's slot the bars occupy (wider bars).
    x_positions overrides the per-group centres (used to pull host groups closer).
    na_label writes 'n/a' where a value is missing instead of leaving a gap.
    """
    if pivot.empty:
        ax.text(0.5, 0.5, 'no data', ha='center', va='center', transform=ax.transAxes)
        ax.set_axis_off()
        return

    pivot = pivot.astype(float)
    if log:
        pivot = pivot.where(pivot > 0)

    labels = list(pivot.index)
    variants = list(pivot.columns)
    n = max(len(variants), 1)
    if x_positions is not None:
        x = np.asarray(x_positions, dtype=float)
        diffs = np.diff(np.sort(x))
        base_gap = float(diffs.min()) if len(diffs) else 1.0
    else:
        x = np.arange(len(labels), dtype=float)
        base_gap = 1.0
    width = min(fill * base_gap / n, max_width * base_gap)
    offsets = (np.arange(n) - (n - 1) / 2) * width

    na_tf = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
    for offset, variant in zip(offsets, variants):
        values = pivot[variant].to_numpy()
        style_variant = variant.removeprefix('CPU ')
        yerr = None
        if upper_errors is not None:
            upper = upper_errors.reindex(index=pivot.index, columns=pivot.columns)[variant]
            upper = upper.to_numpy(dtype=float)
            upper = np.where(np.isfinite(upper), np.maximum(upper, 0), 0)
            yerr = np.vstack([np.zeros_like(upper), upper])
        bars = ax.bar(
            x + offset,
            values,
            width,
            label=variant,
            color=VARIANT_COLORS.get(style_variant, '#cccccc'),
            hatch=VARIANT_HATCH.get(style_variant, ''),
            yerr=yerr,
            capsize=2 if yerr is not None else 0,
            error_kw={'elinewidth': 0.8, 'capthick': 0.8},
            **BAR_KWARGS,
        )
        if label_format is not None:
            labels_for_bars = [label_format(value) if np.isfinite(value) else '' for value in values]
            ax.bar_label(bars, labels=labels_for_bars, padding=2,
                         fontsize=label_fontsize, rotation=label_rotation)
        if na_label:
            for xi, value in zip(x + offset, values):
                if not np.isfinite(value):
                    ax.text(xi, 0.02, 'n/a', transform=na_tf, rotation=90,
                            ha='center', va='bottom', fontsize=label_fontsize,
                            color='#777777')

    ax.set_xticks(x)
    multiline_labels = any('\n' in str(label) for label in labels)
    ax.set_xticklabels(
        labels,
        rotation=0 if multiline_labels else 20,
        ha='center' if multiline_labels else 'right',
    )
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if log:
        ax.set_yscale('log')


def grouped_x_positions(labels, same_gap=0.64, group_gap=1.35):
    """Group centres that pull consecutive 'porthos' hosts close together."""
    positions, cur, prev = [], 0.0, None
    for label in labels:
        if prev is not None:
            same_group = prev.startswith('Ryzen 9 7940HS') and label.startswith('Ryzen 9 7940HS')
            cur += same_gap if same_group else group_gap
        positions.append(cur)
        prev = label
    return positions


def shade_porthos_group(ax, labels, positions, half=0.52):
    """Shade and bracket the two porthos host columns as one super-group."""
    porthos = [p for label, p in zip(labels, positions) if label.startswith('Ryzen 9 7940HS')]
    if len(porthos) < 2:
        return
    lo, hi = min(porthos), max(porthos)
    ax.axvspan(lo - half, hi + half, color='#5b3a8e', alpha=0.07, zorder=0)
    ax.text((lo + hi) / 2, 0.96, 'Ryzen 9 7940HS',
            transform=mtransforms.blended_transform_factory(ax.transData, ax.transAxes),
            ha='center', va='top', fontsize=10, fontweight='bold', color='#5b3a8e',
            bbox=dict(facecolor='white', alpha=0.65, edgecolor='none', pad=1.5))


def finish_figure(fig, filename=None, *, pad=1.08, h_pad=None, w_pad=None, bbox_inches='tight'):
    fig.tight_layout(pad=pad, h_pad=h_pad, w_pad=w_pad)
    if SAVE_FIGURES and filename:
        fig.savefig(PLOT_DIR / filename, bbox_inches=bbox_inches)
    plt.show()


summary = pd.DataFrame({
    'dataset': ['accuracy.csv', 'softmax_entropy.csv', 'throughput.csv'],
    'rows_after_dedup': [len(acc), len(se), len(thr)],
    'hosts': [', '.join(ordered_present(df['host'], HOST_ORDER)) for df in (acc, se, thr)],
})
print(f"results directory: {RESULT_DIR}")
summary

