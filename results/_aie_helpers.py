from pathlib import Path
import os
import re
import tempfile

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'matplotlib-cache'))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from IPython.display import display
except ImportError:
    display = print

plt.rcParams.update({
    'figure.dpi': 120,
    'font.family': 'DejaVu Sans',
    'font.size': 13,
    'axes.titlesize': 18,
    'axes.titleweight': 'bold',
    'axes.labelsize': 15,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 12,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.alpha': 0.25,
    'axes.axisbelow': True,
})

AIE_FILENAME_RE = re.compile(r'^DAIE_(?P<config>.+)_(?P<rows>\d+)_(?P<cols>\d+)\.csv$')
WARMUP_SAMPLES = 5
CONFIG_ALIASES = {
    'Hephaestus-32-32-BRAM': 'hephaestus-b',
    'Hephaestus-32-32-URAM': 'hephaestus-u',
}
CONFIG_LABELS = {
    'hephaestus-b': 'HEPHAESTUS-B',
    'hephaestus-u': 'HEPHAESTUS-U',
    '1plus1': '1x1 AIEEPE',
    '1plus8': '4x2 AIEEPE',
    '1plus16': '8x2 AIEEPE',
    '1plus32-8-4': '8x4 AIEEPE',
    '1plus32-16-2': '16x2 AIEEPE',
}
POWER_W = {
    'hephaestus-b': 36,
    'hephaestus-u': 36,
    '1plus1': 21,
    '1plus8': 21,
    '1plus16': 22,
    '1plus32-8-4': 23,
    '1plus32-16-2': 23,
}
def find_results_aie_dir(results_dir='results_aie'):
    """Find results_aie whether this notebook is run from repo root or results/."""
    cwd = Path.cwd().resolve()
    candidates = [cwd / results_dir, cwd / 'results' / results_dir]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f'Could not find {results_dir!r} from {cwd}')


def natural_sort_key(value):
    """Sort labels with embedded numbers in numeric order."""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r'(\d+)', str(value))]


def parse_aie_filename(path):
    match = AIE_FILENAME_RE.match(Path(path).name)
    if not match:
        raise ValueError(
            f'Unexpected filename {Path(path).name!r}. Expected DAIE_<config>_<rows>_<cols>.csv'
        )
    values = match.groupdict()
    return {
        'config': CONFIG_ALIASES.get(values['config'], values['config']),
        'file_rows': int(values['rows']),
        'file_cols': int(values['cols']),
    }


def make_aie_dataframe(results_dir='results_aie', warmup_samples=WARMUP_SAMPLES):
    """Create one dataframe from all AIE result files in results_dir."""
    results_path = find_results_aie_dir(results_dir)
    csv_paths = sorted(results_path.glob('*.csv'), key=lambda path: natural_sort_key(path.name))
    if not csv_paths:
        raise FileNotFoundError(f'No CSV files found in {results_path}')

    frames = []
    for path in csv_paths:
        meta = parse_aie_filename(path)
        df = pd.read_csv(path)
        if warmup_samples:
            df['repetition'] = pd.to_numeric(df['repetition'], errors='coerce')
            df = df[df['repetition'] >= warmup_samples].copy()
        df = df.assign(source_file=path.name, run_count=1, **meta)
        frames.append(df)

    data = pd.concat(frames, ignore_index=True)

    numeric_columns = [
        'repetition', 'rows', 'cols', 'img_size', 'run_count',
        't_upload_ns', 't_kernel_ns', 't_download_ns', 't_total_ns',
        't_upload_ns_std', 't_kernel_ns_std', 't_download_ns_std', 't_total_ns_std',
        'file_rows', 'file_cols',
    ]
    for column in numeric_columns:
        if column in data.columns:
            data[column] = pd.to_numeric(data[column], errors='coerce')

    data['rows'] = data.get('rows', data['file_rows']).fillna(data['file_rows']).astype(int)
    data['cols'] = data.get('cols', data['file_cols']).fillna(data['file_cols']).astype(int)
    if 'img_size' not in data.columns:
        data['img_size'] = data['rows'] * data['cols']
    data['run_count'] = data.get('run_count', 1).fillna(1).astype(int)

    data['image_shape'] = data['rows'].astype(str) + 'x' + data['cols'].astype(str)
    data['image_pixels'] = data['rows'] * data['cols']

    for column in data.filter(regex=r'^t_.*_ns$').columns:
        data[column.replace('_ns', '_ms')] = data[column] / 1e6
    for column in data.filter(regex=r'^t_.*_ns_std$').columns:
        data[column.replace('_ns_std', '_ms_std')] = data[column] / 1e6

    if {'img_size', 't_total_ns'}.issubset(data.columns):
        data['throughput_mpix_s'] = data['img_size'] / (data['t_total_ns'] / 1e9) / 1e6

    data['power_w'] = data['config'].astype(str).map(POWER_W)
    if data['power_w'].isna().any():
        missing = sorted(data.loc[data['power_w'].isna(), 'config'].astype(str).unique())
        raise ValueError(f'Missing power mapping for config(s): {missing}')
    data['energy_mj'] = data['power_w'] * data['t_total_ms']
    if 't_total_ms_std' in data.columns:
        data['energy_mj_std'] = data['power_w'] * data['t_total_ms_std']

    shape_order = (
        data[['image_shape', 'image_pixels', 'rows', 'cols']]
        .drop_duplicates()
        .sort_values(['image_pixels', 'rows', 'cols'])['image_shape']
        .tolist()
    )
    config_order = sorted(data['config'].dropna().unique(), key=natural_sort_key)
    hephaestus_order = ['hephaestus-b', 'hephaestus-u']
    config_order = [config for config in hephaestus_order if config in config_order] + [
        config for config in config_order if config not in hephaestus_order
    ]
    data['image_shape'] = pd.Categorical(data['image_shape'], categories=shape_order, ordered=True)
    data['config'] = pd.Categorical(data['config'], categories=config_order, ordered=True)

    return data.sort_values(['image_shape', 'config', 'repetition']).reset_index(drop=True)


aie = make_aie_dataframe()
print(f'Loaded {len(aie):,} rows from {aie["source_file"].nunique()} files after dropping the first {WARMUP_SAMPLES} CSV samples')
display(aie.head())








def plot_aie_grouped_bar(
    data,
    metric='t_total_ms',
    agg='mean',
    errorbar='std',
    ylabel=None,
    title=None,
    ax=None,
    yscale='log',
    annotate=True,
    show_legend=True,
):
    """Plot one x-axis group per image size and one bar per config."""
    if metric not in data.columns:
        raise KeyError(f'{metric!r} is not a column in the dataframe')

    grouped = data.groupby(['image_shape', 'config'], observed=True)[metric]
    values = grouped.agg(agg).unstack('config')
    errors = grouped.agg(errorbar).unstack('config') if errorbar else None
    if errorbar == 'std':
        std_column = f'{metric}_std'
        if std_column in data.columns:
            precomputed_errors = (
                data.dropna(subset=[std_column])
                .groupby(['image_shape', 'config'], observed=True)[std_column]
                .mean()
                .unstack('config')
            )
            errors = precomputed_errors if errors is None else errors.combine_first(precomputed_errors)

    image_shapes = list(values.index.astype(str))
    configs = list(values.columns.astype(str))
    x = np.arange(len(image_shapes))
    n_configs = max(len(configs), 1)
    width = min(0.8 / n_configs, 0.22)
    offsets = (np.arange(n_configs) - (n_configs - 1) / 2) * width

    if ax is None:
        fig_width = max(10.5, 1.6 * len(image_shapes) + 0.6 * len(configs))
        _, ax = plt.subplots(figsize=(fig_width, 6.0), constrained_layout=True)

    config_colors = {
        'hephaestus-b': '#bdbdbd',
        'hephaestus-u': '#ffffff',
        '1plus1': '#d2b6e8',
        '1plus8': '#5abf78',
        '1plus16': '#f8cf78',
        '1plus32-8-4': '#a77bd2',
        '1plus32-16-2': '#2f9f97',
    }
    config_hatches = {
        'hephaestus-b': '////',
        'hephaestus-u': '----',
        '1plus1': '..',
        '1plus8': 'oo',
        '1plus16': '\\\\',
        '1plus32-8-4': 'xx',
        '1plus32-16-2': '++',
    }
    fallback_colors = ['#d2b6e8', '#5abf78', '#f8cf78', '#a77bd2', '#2f9f97', '#c49be3']
    fallback_hatches = ['..', 'oo', '\\\\', 'xx', '++', '**']

    def format_latency_label(value):
        if not np.isfinite(value):
            return ''
        if value > 100:
            return f'{value:.0f}'
        if value < 1:
            return f'{value:.2f}'
        if value < 10:
            return f'{value:.1f}'
        return f'{value:.1f}'

    label_tops = []
    for idx, config in enumerate(configs):
        y = values[config].to_numpy(dtype=float)
        yerr = errors[config].to_numpy(dtype=float) if errors is not None else None
        bars = ax.bar(
            x + offsets[idx],
            y,
            width=width,
            label=CONFIG_LABELS.get(config, config),
            color=config_colors.get(config, fallback_colors[idx % len(fallback_colors)]),
            hatch=config_hatches.get(config, fallback_hatches[idx % len(fallback_hatches)]),
            yerr=yerr,
            capsize=3 if yerr is not None else 0,
            linewidth=0.8,
            edgecolor='black',
        )
        for bar_idx, bar in enumerate(bars):
            value = y[bar_idx]
            if not np.isfinite(value) or value <= 0:
                continue
            err = yerr[bar_idx] if yerr is not None and np.isfinite(yerr[bar_idx]) else 0
            label_y = max(value, value + err)
            label_tops.append(label_y)
            if not annotate:
                continue
            ax.annotate(
                format_latency_label(value),
                xy=(bar.get_x() + bar.get_width() / 2, label_y),
                xytext=(0, 4),
                textcoords='offset points',
                ha='center',
                va='bottom',
                rotation=0,
                fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(image_shapes)
    ax.set_xlabel('Image size')
    ax.set_ylabel(ylabel or metric)
    ax.set_yscale(yscale)
    if annotate and label_tops:
        ymin, ymax = ax.get_ylim()
        multiplier = 1.45 if yscale == 'log' else 1.12
        ax.set_ylim(ymin, max(ymax, max(label_tops) * multiplier))
    ax.set_title(title or f'{agg} {metric} by image size and config')
    if show_legend:
        ax.legend(
            title='Configuration',
            ncols=min(len(configs), 4),
            frameon=True,
            edgecolor='#888888',
            framealpha=0.94,
        )
    ax.tick_params(axis='both', which='major', width=1.1, length=5)
    ax.margins(x=0.04)
    display_values = values.rename(columns=CONFIG_LABELS)
    return ax, display_values


ax, total_time_by_size = plot_aie_grouped_bar(
    aie,
    metric='t_total_ms',
    ylabel='Total time (ms)',
    title='AIE total time by image size and configuration',
)
display(total_time_by_size)











# Build the joined AIE dataframe with power + energy columns.
aie = make_aie_dataframe()

