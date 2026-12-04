"""Reproduce archived accelerator bars, replacing only the scalar baseline.

Legacy samples are pooled exactly as in the archived notebook (repetition >= 5).
Both new scalar input modes are exported because historical input mode is unknown.
HEPHAESTUS URAM v2 uses its archived measurements. Energy uses the paper's fixed power values.
"""
from pathlib import Path
import csv
import json
import os
import re

os.environ.setdefault("MPLCONFIGDIR", "/tmp/daie-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from plot_sparse_dense_bars import BUILDS
BUILDS = [(variant, label, color, hatch, 38 if variant == 'HEPHAESTUS-bram' else power)
          for variant, label, color, hatch, power in BUILDS]
BUILDS.insert(2, ('HEPHAESTUS-uram-v2', 'HEPHAESTUS URAM 32-bit', '#ffffff', 'xxx', 36))
PAPER_LABELS = {
    'HEPHAESTUS-bram': r'HEPHAESTUS$_{\mathrm{B-25}}$',
    'HEPHAESTUS-uram': r'HEPHAESTUS$_{\mathrm{U-25}}$',
    'HEPHAESTUS-uram-v2': r'HEPHAESTUS$_{\mathrm{U-32}}$',
    '1+1scalarmath': r'AIE-EPE$_{\mathrm{scalar}}$',
    '1+1': r'AIE-EPE$_{(1,1)}$',
    '1+8': r'AIE-EPE$_{(4,2)}$',
    '1+16': r'AIE-EPE$_{(8,2)}$',
    '1+32-8-4': r'AIE-EPE$_{(8,4)}$',
    '1+32-16-2': r'AIE-EPE$_{(16,2)}$',
}
ROOT = Path(__file__).resolve().parent
AIE_FILENAME_RE = re.compile(r'^DAIE_(?P<config>.+)_(?P<rows>\d+)_(?P<cols>\d+)\.csv$')
HEPHAESTUS_FILENAME_RE = re.compile(
    r'^hephaestus_(?P<variant>bram|uram(?:_v2)?|scalar_1plus1)_'
    r'(?P<rows>\d+)x(?P<cols>\d+)_(?P<repetitions>\d+)rep\.csv$'
)
WARMUP_SAMPLES = 5
CONFIG_ALIASES = {
    'Hephaestus-32-32-BRAM': 'hephaestus-b',
    'Hephaestus-32-32-URAM': 'hephaestus-u-25',
}
CONFIG_LABELS = {
    'hephaestus-b': 'HEPHAESTUS-B',
    'hephaestus-u-25': 'HEPHAESTUS-U (25-bit)',
    'hephaestus-u-32': 'HEPHAESTUS-U (32-bit)',
    'hephaestus-scalar-1plus1': '1x1 AIEEPE (scalar)',
    '1plus1': '1x1 AIEEPE',
    '1plus8': '4x2 AIEEPE',
    '1plus16': '8x2 AIEEPE',
    '1plus32-8-4': '8x4 AIEEPE',
    '1plus32-16-2': '16x2 AIEEPE',
}
POWER_W = {
    'hephaestus-b': 38,
    'hephaestus-u-25': 36,
    'hephaestus-u-32': 36,
    'hephaestus-scalar-1plus1': 21,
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
    """Parse legacy DAIE files and newer HEPHAESTUS result files."""
    filename = Path(path).name
    match = AIE_FILENAME_RE.match(filename)
    if match:
        values = match.groupdict()
        return {
            'config': CONFIG_ALIASES.get(values['config'], values['config']),
            'file_rows': int(values['rows']),
            'file_cols': int(values['cols']),
        }

    match = HEPHAESTUS_FILENAME_RE.match(filename)
    if match:
        values = match.groupdict()
        configs = {
            'bram': 'hephaestus-b',
            'uram': 'hephaestus-u-25',
            'uram_v2': 'hephaestus-u-32',
            'scalar_1plus1': 'hephaestus-scalar-1plus1',
        }
        return {
            'config': configs[values['variant']],
            'file_rows': int(values['rows']),
            'file_cols': int(values['cols']),
            'file_repetitions': int(values['repetitions']),
        }

    return None


def make_aie_dataframe(results_dir='results_aie', warmup_samples=WARMUP_SAMPLES):
    """Create one dataframe from all AIE result files in results_dir."""
    results_path = find_results_aie_dir(results_dir)
    csv_paths = sorted(results_path.glob('*.csv'), key=lambda path: natural_sort_key(path.name))
    if not csv_paths:
        raise FileNotFoundError(f'No CSV files found in {results_path}')

    frames = []
    for path in csv_paths:
        meta = parse_aie_filename(path)
        if meta is None:
            continue
        df = pd.read_csv(path)
        if warmup_samples:
            df['repetition'] = pd.to_numeric(df['repetition'], errors='coerce')
            df = df[df['repetition'] >= warmup_samples].copy()
        df = df.assign(source_file=path.name, run_count=1, **meta)
        frames.append(df)

    if not frames:
        raise FileNotFoundError(f'No recognized AIE CSV files found in {results_path}')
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
    hephaestus_order = [
        'hephaestus-b', 'hephaestus-u-25', 'hephaestus-u-32',
        'hephaestus-scalar-1plus1',
    ]
    config_order = [config for config in hephaestus_order if config in config_order] + [
        config for config in config_order if config not in hephaestus_order
    ]
    data['image_shape'] = pd.Categorical(data['image_shape'], categories=shape_order, ordered=True)
    data['config'] = pd.Categorical(data['config'], categories=config_order, ordered=True)

    return data.sort_values(['image_shape', 'config', 'repetition']).reset_index(drop=True)



def main():
    legacy = make_aie_dataframe(str(ROOT / 'legacy/vck5000/results_aie'))
    aliases = {'HEPHAESTUS-bram': 'hephaestus-b', 'HEPHAESTUS-uram': 'hephaestus-u-25',
               'HEPHAESTUS-uram-v2': 'hephaestus-u-32',
               '1+1': '1plus1', '1+8': '1plus8', '1+16': '1plus16',
               '1+32-8-4': '1plus32-8-4', '1+32-16-2': '1plus32-16-2'}
    registry = json.loads((ROOT / 'vck5000_sparse_dense/CURRENT.json').read_text())
    current_path = ROOT / 'vck5000_sparse_dense' / registry['summary']
    current = list(csv.DictReader(current_path.open()))
    sizes = [512, 1024, 2048, 4096]
    out = ROOT / 'plots'
    out.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'hatch.linewidth': .5, 'pdf.fonttype': 42})
    for mode in ['sparse', 'dense']:
        exported = []
        for variant, label, color, hatch, power in BUILDS:
            for size in sizes:
                if variant == '1+1scalarmath':
                    r = next(r for r in current if r['variant'] == variant and r['mode'] == mode and int(r['size']) == size)
                    mean, std = float(r['t_total_mean_ms']), float(r['t_total_std_ms'])
                    count = int(r['n'])
                    files = str(current_path.relative_to(ROOT))
                    input_mode = mode
                else:
                    samples = legacy[(legacy['config'] == aliases[variant]) & (legacy['rows'] == size)]
                    assert not samples.empty, (variant, size)
                    mean, std = samples['t_total_ms'].mean(), samples['t_total_ms'].std()
                    count = len(samples)
                    files = ';'.join(sorted(samples['source_file'].unique()))
                    input_mode = 'historical-unspecified'
                exported.append(dict(variant=variant, size=size, input_mode=input_mode, n=count,
                                     latency_ms=mean, latency_std_ms=std, power_assumption_w=power,
                                     estimated_energy_mj=mean*power, estimated_energy_std_mj=std*power,
                                     source_files=files))
        fig, axes = plt.subplots(1, 2, figsize=(22, 6))
        for i, (variant, label, color, hatch, power) in enumerate(BUILDS):
            records = [r for r in exported if r['variant'] == variant]
            x = np.arange(4) + (i - (len(BUILDS)-1)/2)*.086
            for ax, metric, spread in zip(axes, ['latency_ms', 'estimated_energy_mj'], ['latency_std_ms', 'estimated_energy_std_mj']):
                values = [r[metric] for r in records]
                errors = [r[spread] for r in records]
                bars = ax.bar(x, values, width=.078, color=color, hatch=hatch, edgecolor='#333333',
                              linewidth=.5, yerr=errors, error_kw={'elinewidth': .8, 'capsize': 3}, label=PAPER_LABELS[variant])
                for bar, value, err in zip(bars, values, errors):
                    text = f'{value:.0f}' if value > 100 else f'{value:.2f}' if value < 1 else f'{value:.1f}'
                    ax.annotate(text, (bar.get_x()+bar.get_width()/2, value+err), xytext=(0,4),
                                textcoords='offset points', ha='center', va='bottom', rotation=90, fontsize=13)
        for ax, label, metric, spread in zip(axes, ['Latency (ms)', 'Energy (mJ)'],
                                            ['latency_ms', 'estimated_energy_mj'], ['latency_std_ms', 'estimated_energy_std_mj']):
            ax.set_yscale('log')
            ax.set_ylim(min(max(r[metric]-r[spread], r[metric]*.1) for r in exported)*.65,
                        max(r[metric]+r[spread] for r in exported)*4)
            ax.set_ylabel(label, fontsize=20, fontweight='bold')
            ax.set_xlabel('Image size', fontsize=20, fontweight='bold')
            ax.set_xticks(range(4), [f'{s} × {s}' for s in sizes])
            ax.tick_params(axis='both', which='major', labelsize=15, width=1.1, length=5)
            ax.set_axisbelow(True)
            ax.grid(axis='y', alpha=.22)
            ax.spines[['top', 'right']].set_visible(False)
            ax.set_xlim(-.5, 3.5)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=9, bbox_to_anchor=(.5,.87),
                   fontsize=17, columnspacing=.6, handlelength=1.5, handletextpad=.4,
                   frameon=True, edgecolor='#888888', framealpha=.94, borderaxespad=0)
        fig.subplots_adjust(top=.87, bottom=.095, left=.055, right=.99, wspace=.2)
        stem = out / f'legacy_new_scalar_{mode}_latency_energy'
        for suffix in ['pdf', 'svg', 'png']:
            fig.savefig(stem.with_suffix('.'+suffix), dpi=180, bbox_inches='tight', pad_inches=.04)
        plt.close(fig)
        with stem.with_suffix('.csv').open('w') as f:
            writer = csv.DictWriter(f, fieldnames=list(exported[0]))
            writer.writeheader()
            writer.writerows(exported)
        print(stem.with_suffix('.pdf'))

if __name__ == '__main__':
    main()
