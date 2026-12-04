#!/usr/bin/env python3
"""Reproducible HEPHAESTUS versus hybrid multi-AIE performance ablation.

The analysis intentionally consumes only the balanced DAIE_*.csv experiment
matrix.  The three lowercase hephaestus_*_50rep.csv files in results_aie are
older, single-size runs and are excluded from the main comparison.
"""

from __future__ import annotations

import argparse
import os
import re
import tempfile
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "hephaestus-mpl-cache")
)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


FILE_RE = re.compile(
    r"^DAIE_(?P<config>.+)_(?P<rows>\d+)_(?P<cols>\d+)\.csv$"
)
TIMING_COLUMNS = [
    "t_upload_ns",
    "t_kernel_ns",
    "t_download_ns",
    "t_total_ns",
]

CONFIG_META = {
    "Hephaestus-32-32-BRAM": {
        "label": "HEPHAESTUS-B",
        "family": "HEPHAESTUS",
        "geometry": "32-32 / BRAM",
        "order": 0,
        "color": "#555555",
    },
    "Hephaestus-32-32-URAM": {
        "label": "HEPHAESTUS-U",
        "family": "HEPHAESTUS",
        "geometry": "32-32 / URAM",
        "order": 1,
        "color": "#999999",
    },
    "1plus1": {
        "label": "1x1 AIEEPE",
        "family": "Hybrid multi-AIE",
        "geometry": "1x1",
        "order": 2,
        "color": "#8c6bb1",
    },
    "1plus8": {
        "label": "4x2 AIEEPE",
        "family": "Hybrid multi-AIE",
        "geometry": "4x2",
        "order": 3,
        "color": "#2ca25f",
    },
    "1plus16": {
        "label": "8x2 AIEEPE",
        "family": "Hybrid multi-AIE",
        "geometry": "8x2",
        "order": 4,
        "color": "#e6ab02",
    },
    "1plus32-8-4": {
        "label": "8x4 AIEEPE",
        "family": "Hybrid multi-AIE",
        "geometry": "8x4",
        "order": 5,
        "color": "#d95f0e",
    },
    "1plus32-16-2": {
        "label": "16x2 AIEEPE",
        "family": "Hybrid multi-AIE",
        "geometry": "16x2",
        "order": 6,
        "color": "#1f78b4",
    },
}

HEPHAESTUS = [
    "Hephaestus-32-32-BRAM",
    "Hephaestus-32-32-URAM",
]
HYBRID = [
    "1plus1",
    "1plus8",
    "1plus16",
    "1plus32-8-4",
    "1plus32-16-2",
]

URAM_WIDTH_FILES = {
    "uram-25": ("hephaestus_uram_512x512_50rep.csv", "URAM 25-bit bins", 25),
    "uram-32": (
        "hephaestus_uram_v2_512x512_50rep.csv",
        "URAM 32-bit bins (v2)",
        32,
    ),
}


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=root / "results_aie",
        help="Directory containing DAIE_*.csv files",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "ablation_aie",
        help="Directory for generated tables, plots, and report",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=5,
        help="Number of initial repetitions discarded from every file",
    )
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=20_000,
        help="Moving-block bootstrap resamples used for 95%% confidence intervals",
    )
    parser.add_argument(
        "--block-length",
        type=int,
        default=10,
        help="Circular moving-bootstrap block length (accounts for serial correlation)",
    )
    return parser.parse_args()


def load_data(input_dir: Path, warmup: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames: list[pd.DataFrame] = []
    quality_rows: list[dict[str, object]] = []

    paths = sorted(input_dir.glob("DAIE_*.csv"))
    if not paths:
        raise FileNotFoundError(f"No DAIE_*.csv files found in {input_dir}")

    for path in paths:
        match = FILE_RE.fullmatch(path.name)
        if match is None:
            raise ValueError(f"Unexpected DAIE filename: {path.name}")
        config = match.group("config")
        rows = int(match.group("rows"))
        cols = int(match.group("cols"))
        if config not in CONFIG_META:
            raise ValueError(f"No metadata defined for configuration {config!r}")

        raw = pd.read_csv(path)
        required = {
            "repetition",
            "rows",
            "cols",
            "img_size",
            *TIMING_COLUMNS,
        }
        missing = required.difference(raw.columns)
        if missing:
            raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
        if raw[list(required)].isna().any().any():
            raise ValueError(f"{path.name} contains missing required values")
        if raw["repetition"].duplicated().any():
            raise ValueError(f"{path.name} contains duplicate repetition IDs")
        if not (raw["rows"].eq(rows).all() and raw["cols"].eq(cols).all()):
            raise ValueError(f"{path.name} contents disagree with its filename shape")
        if not raw["img_size"].eq(rows * cols).all():
            raise ValueError(f"{path.name} has inconsistent img_size values")
        if (raw[TIMING_COLUMNS] <= 0).any().any():
            raise ValueError(f"{path.name} contains non-positive timings")
        if warmup < 0 or warmup >= len(raw):
            raise ValueError(
                f"warmup must be in [0, {len(raw) - 1}] for {path.name}"
            )

        component_sum = raw[
            ["t_upload_ns", "t_kernel_ns", "t_download_ns"]
        ].sum(axis=1)
        component_error = (raw["t_total_ns"] - component_sum).abs()
        relative_error = component_error / raw["t_total_ns"]
        if relative_error.max() > 1e-4:
            raise ValueError(
                f"{path.name} total time is inconsistent with its components"
            )

        retained = raw.loc[raw["repetition"] >= warmup].copy()
        if len(retained) != len(raw) - warmup:
            raise ValueError(
                f"{path.name} repetition IDs do not support a {warmup}-sample warmup"
            )

        warm = raw.loc[raw["repetition"] < warmup, "t_total_ns"]
        retained_total = retained["t_total_ns"]
        lag1 = retained_total.autocorr(lag=1)
        quality_rows.append(
            {
                "source_file": path.name,
                "config_id": config,
                "image_size": f"{rows}x{cols}",
                "raw_repetitions": len(raw),
                "retained_repetitions": len(retained),
                "warmup_samples": warmup,
                "warmup_vs_retained_mean_pct": (
                    100.0 * (warm.mean() / retained_total.mean() - 1.0)
                    if len(warm)
                    else np.nan
                ),
                "retained_total_cv_pct": (
                    100.0 * retained_total.std(ddof=1) / retained_total.mean()
                ),
                "retained_total_lag1_autocorrelation": lag1,
                "max_component_sum_error_ns": component_error.max(),
                "max_component_sum_relative_error": relative_error.max(),
            }
        )

        retained["config_id"] = config
        retained["config_label"] = CONFIG_META[config]["label"]
        retained["family"] = CONFIG_META[config]["family"]
        retained["geometry"] = CONFIG_META[config]["geometry"]
        retained["config_order"] = CONFIG_META[config]["order"]
        retained["source_file"] = path.name
        retained["image_size"] = f"{rows}x{cols}"
        retained["image_pixels"] = rows * cols
        frames.append(retained)

    data = pd.concat(frames, ignore_index=True)
    quality = pd.DataFrame(quality_rows)

    expected = {
        (config, size)
        for config in CONFIG_META
        for size in (512, 1024, 2048, 4096)
    }
    observed = set(zip(data["config_id"], data["rows"]))
    missing_cells = expected.difference(observed)
    extra_cells = observed.difference(expected)
    if missing_cells or extra_cells:
        raise ValueError(
            "The balanced 7x4 experiment matrix is incomplete or unexpected; "
            f"missing={sorted(missing_cells)}, extra={sorted(extra_cells)}"
        )

    return data, quality.sort_values(["image_size", "config_id"])


def bootstrap_means(
    values: np.ndarray,
    resamples: int,
    block_length: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Circular moving-block bootstrap means for one sequential benchmark run."""
    values = np.asarray(values, dtype=float)
    means = np.empty(resamples, dtype=float)
    batch = 2_000
    blocks_per_sample = int(np.ceil(len(values) / block_length))
    offsets = np.arange(block_length)
    for start in range(0, resamples, batch):
        count = min(batch, resamples - start)
        starts = rng.integers(
            0, len(values), size=(count, blocks_per_sample, 1)
        )
        indices = (starts + offsets) % len(values)
        indices = indices.reshape(count, -1)[:, : len(values)]
        means[start : start + count] = values[indices].mean(axis=1)
    return means


def bootstrap_mean_ci(
    values: np.ndarray,
    resamples: int,
    block_length: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    means = bootstrap_means(values, resamples, block_length, rng)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def bootstrap_speedup_ci(
    baseline: np.ndarray,
    candidate: np.ndarray,
    resamples: int,
    block_length: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """CI for speedup = mean(baseline) / mean(candidate)."""
    baseline = np.asarray(baseline, dtype=float)
    candidate = np.asarray(candidate, dtype=float)
    base_means = bootstrap_means(
        baseline, resamples, block_length, rng
    )
    candidate_means = bootstrap_means(
        candidate, resamples, block_length, rng
    )
    ratios = base_means / candidate_means
    low, high = np.quantile(ratios, [0.025, 0.975])
    return float(low), float(high)


def summarize(
    data: pd.DataFrame,
    resamples: int,
    block_length: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (pixels, size, config), group in data.groupby(
        ["image_pixels", "image_size", "config_id"], sort=False
    ):
        total_ms = group["t_total_ns"].to_numpy() / 1e6
        mean_ci = bootstrap_mean_ci(
            total_ms, resamples, block_length, rng
        )
        mean_total = total_ms.mean()
        mean_kernel = group["t_kernel_ns"].mean() / 1e6
        mean_upload = group["t_upload_ns"].mean() / 1e6
        mean_download = group["t_download_ns"].mean() / 1e6
        rows.append(
            {
                "image_pixels": pixels,
                "image_size": size,
                "config_id": config,
                "configuration": CONFIG_META[config]["label"],
                "family": CONFIG_META[config]["family"],
                "geometry": CONFIG_META[config]["geometry"],
                "config_order": CONFIG_META[config]["order"],
                "n": len(group),
                "total_ms_mean": mean_total,
                "total_ms_ci95_low": mean_ci[0],
                "total_ms_ci95_high": mean_ci[1],
                "total_ms_median": np.median(total_ms),
                "total_ms_p95": np.quantile(total_ms, 0.95),
                "total_ms_std": total_ms.std(ddof=1),
                "total_ms_cv_pct": 100.0 * total_ms.std(ddof=1) / mean_total,
                "kernel_ms_mean": mean_kernel,
                "upload_ms_mean": mean_upload,
                "download_ms_mean": mean_download,
                "kernel_share_pct": 100.0 * mean_kernel / mean_total,
                "transfer_share_pct": (
                    100.0 * (mean_upload + mean_download) / mean_total
                ),
                "throughput_mpix_s": pixels / (mean_total * 1e3),
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values(["image_pixels", "config_order"])
        .reset_index(drop=True)
    )


def make_comparisons(
    data: pd.DataFrame,
    summary: pd.DataFrame,
    resamples: int,
    block_length: int,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    comparison_rows: list[dict[str, object]] = []
    memory_rows: list[dict[str, object]] = []
    scaling_rows: list[dict[str, object]] = []

    def samples(size: int, config: str, metric: str) -> np.ndarray:
        return data.loc[
            (data["rows"] == size) & (data["config_id"] == config), metric
        ].to_numpy(dtype=float)

    for size in sorted(data["rows"].unique()):
        size_summary = summary.loc[summary["image_pixels"] == size * size]
        heph_summary = size_summary.loc[
            size_summary["config_id"].isin(HEPHAESTUS)
        ]
        best_heph = heph_summary.loc[
            heph_summary["total_ms_mean"].idxmin(), "config_id"
        ]

        for candidate in HYBRID:
            for baseline_kind, baseline in [
                ("HEPHAESTUS-B", HEPHAESTUS[0]),
                ("HEPHAESTUS-U", HEPHAESTUS[1]),
                ("Best HEPHAESTUS", best_heph),
            ]:
                total_base = samples(size, baseline, "t_total_ns")
                total_candidate = samples(size, candidate, "t_total_ns")
                total_ci = bootstrap_speedup_ci(
                    total_base,
                    total_candidate,
                    resamples,
                    block_length,
                    rng,
                )
                kernel_base = samples(size, baseline, "t_kernel_ns")
                kernel_candidate = samples(size, candidate, "t_kernel_ns")
                kernel_ci = bootstrap_speedup_ci(
                    kernel_base,
                    kernel_candidate,
                    resamples,
                    block_length,
                    rng,
                )
                total_speedup = total_base.mean() / total_candidate.mean()
                kernel_speedup = kernel_base.mean() / kernel_candidate.mean()
                comparison_rows.append(
                    {
                        "image_size": f"{size}x{size}",
                        "image_pixels": size * size,
                        "baseline_kind": baseline_kind,
                        "baseline_id": baseline,
                        "baseline": CONFIG_META[baseline]["label"],
                        "candidate_id": candidate,
                        "candidate": CONFIG_META[candidate]["label"],
                        "total_speedup": total_speedup,
                        "total_speedup_ci95_low": total_ci[0],
                        "total_speedup_ci95_high": total_ci[1],
                        "total_latency_reduction_pct": 100.0
                        * (1.0 - 1.0 / total_speedup),
                        "kernel_speedup": kernel_speedup,
                        "kernel_speedup_ci95_low": kernel_ci[0],
                        "kernel_speedup_ci95_high": kernel_ci[1],
                        "clear_total_improvement_95ci": total_ci[0] > 1.0,
                    }
                )

        bram_total = samples(size, HEPHAESTUS[0], "t_total_ns")
        uram_total = samples(size, HEPHAESTUS[1], "t_total_ns")
        total_ci = bootstrap_speedup_ci(
            bram_total, uram_total, resamples, block_length, rng
        )
        bram_kernel = samples(size, HEPHAESTUS[0], "t_kernel_ns")
        uram_kernel = samples(size, HEPHAESTUS[1], "t_kernel_ns")
        kernel_ci = bootstrap_speedup_ci(
            bram_kernel, uram_kernel, resamples, block_length, rng
        )
        memory_rows.append(
            {
                "image_size": f"{size}x{size}",
                "image_pixels": size * size,
                "comparison": "URAM relative to BRAM",
                "total_speedup": bram_total.mean() / uram_total.mean(),
                "total_speedup_ci95_low": total_ci[0],
                "total_speedup_ci95_high": total_ci[1],
                "kernel_speedup": bram_kernel.mean() / uram_kernel.mean(),
                "kernel_speedup_ci95_low": kernel_ci[0],
                "kernel_speedup_ci95_high": kernel_ci[1],
            }
        )

        scaling_pairs = [
            ("1plus1", "1plus8", "4x2 vs 1x1"),
            ("1plus1", "1plus16", "8x2 vs 1x1"),
            ("1plus1", "1plus32-8-4", "8x4 vs 1x1"),
            ("1plus1", "1plus32-16-2", "16x2 vs 1x1"),
            ("1plus32-16-2", "1plus32-8-4", "8x4 vs 16x2"),
        ]
        for baseline, candidate, name in scaling_pairs:
            base = samples(size, baseline, "t_total_ns")
            cand = samples(size, candidate, "t_total_ns")
            total_ci = bootstrap_speedup_ci(
                base, cand, resamples, block_length, rng
            )
            base_kernel = samples(size, baseline, "t_kernel_ns")
            cand_kernel = samples(size, candidate, "t_kernel_ns")
            kernel_ci = bootstrap_speedup_ci(
                base_kernel,
                cand_kernel,
                resamples,
                block_length,
                rng,
            )
            scaling_rows.append(
                {
                    "image_size": f"{size}x{size}",
                    "image_pixels": size * size,
                    "comparison": name,
                    "baseline_id": baseline,
                    "candidate_id": candidate,
                    "total_speedup": base.mean() / cand.mean(),
                    "total_speedup_ci95_low": total_ci[0],
                    "total_speedup_ci95_high": total_ci[1],
                    "kernel_speedup": base_kernel.mean() / cand_kernel.mean(),
                    "kernel_speedup_ci95_low": kernel_ci[0],
                    "kernel_speedup_ci95_high": kernel_ci[1],
                }
            )

    comparisons = pd.DataFrame(comparison_rows).sort_values(
        ["image_pixels", "baseline_kind", "candidate_id"]
    )
    memory = pd.DataFrame(memory_rows).sort_values("image_pixels")
    scaling = pd.DataFrame(scaling_rows).sort_values(
        ["image_pixels", "comparison"]
    )
    return comparisons, memory, scaling


def analyze_uram_width(
    input_dir: Path,
    warmup: int,
    resamples: int,
    block_length: int,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Analyze the separate 512x512, 50-run URAM bin-width experiment."""
    retained: dict[str, pd.DataFrame] = {}
    summary_rows: list[dict[str, object]] = []
    present = {
        variant: (input_dir / filename).exists()
        for variant, (filename, _, _) in URAM_WIDTH_FILES.items()
    }
    if not any(present.values()):
        return pd.DataFrame(), pd.DataFrame()
    if not all(present.values()):
        missing = [
            URAM_WIDTH_FILES[variant][0]
            for variant, exists in present.items()
            if not exists
        ]
        raise FileNotFoundError(
            f"Incomplete URAM width ablation; missing {missing}"
        )

    for variant, (filename, label, bits) in URAM_WIDTH_FILES.items():
        path = input_dir / filename
        raw = pd.read_csv(path)
        required = {
            "repetition",
            "rows",
            "cols",
            "img_size",
            *TIMING_COLUMNS,
        }
        if missing := required.difference(raw.columns):
            raise ValueError(f"{filename} is missing columns: {sorted(missing)}")
        if not (
            raw["rows"].eq(512).all()
            and raw["cols"].eq(512).all()
            and raw["img_size"].eq(512 * 512).all()
        ):
            raise ValueError(f"{filename} is not a consistent 512x512 run")
        if raw[list(required)].isna().any().any():
            raise ValueError(f"{filename} contains missing required values")
        if (raw[TIMING_COLUMNS] <= 0).any().any():
            raise ValueError(f"{filename} contains non-positive timings")
        run = raw.loc[raw["repetition"] >= warmup].copy()
        if len(run) != len(raw) - warmup:
            raise ValueError(f"{filename} has unexpected repetition IDs")
        retained[variant] = run

        row: dict[str, object] = {
            "variant_id": variant,
            "variant": label,
            "bin_bits": bits,
            "image_size": "512x512",
            "raw_repetitions": len(raw),
            "retained_repetitions": len(run),
            "warmup_samples": warmup,
            "total_lag1_autocorrelation": run["t_total_ns"].autocorr(lag=1),
        }
        for metric in ("upload", "kernel", "download", "total"):
            values = run[f"t_{metric}_ns"].to_numpy(dtype=float) / 1e6
            low, high = bootstrap_mean_ci(
                values, resamples, block_length, rng
            )
            row[f"{metric}_ms_mean"] = values.mean()
            row[f"{metric}_ms_median"] = np.median(values)
            row[f"{metric}_ms_ci95_low"] = low
            row[f"{metric}_ms_ci95_high"] = high
        summary_rows.append(row)

    comparison_rows: list[dict[str, object]] = []
    baseline = retained["uram-25"]
    candidate = retained["uram-32"]
    for metric in ("upload", "kernel", "download", "total"):
        base_values = baseline[f"t_{metric}_ns"].to_numpy(dtype=float)
        candidate_values = candidate[f"t_{metric}_ns"].to_numpy(dtype=float)
        speedup = base_values.mean() / candidate_values.mean()
        low, high = bootstrap_speedup_ci(
            base_values,
            candidate_values,
            resamples,
            block_length,
            rng,
        )
        comparison_rows.append(
            {
                "image_size": "512x512",
                "metric": metric,
                "baseline": "URAM 25-bit bins",
                "candidate": "URAM 32-bit bins (v2)",
                "candidate_speedup": speedup,
                "candidate_speedup_ci95_low": low,
                "candidate_speedup_ci95_high": high,
                "candidate_latency_change_pct": 100.0
                * (candidate_values.mean() / base_values.mean() - 1.0),
                "clear_candidate_improvement_95ci": low > 1.0,
                "clear_candidate_regression_95ci": high < 1.0,
            }
        )

    return (
        pd.DataFrame(summary_rows).sort_values("bin_bits"),
        pd.DataFrame(comparison_rows),
    )


def plot_latency(summary: pd.DataFrame, output_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9), constrained_layout=True)
    sizes = (
        summary[["image_pixels", "image_size"]]
        .drop_duplicates()
        .sort_values("image_pixels")
    )
    x = np.arange(len(sizes))

    for config in CONFIG_META:
        part = summary.loc[summary["config_id"] == config].sort_values(
            "image_pixels"
        )
        meta = CONFIG_META[config]
        is_heph = meta["family"] == "HEPHAESTUS"
        style = "--" if is_heph else "-"
        marker = "s" if is_heph else "o"
        total_err = np.vstack(
            [
                part["total_ms_mean"] - part["total_ms_ci95_low"],
                part["total_ms_ci95_high"] - part["total_ms_mean"],
            ]
        )
        axes[0].errorbar(
            x,
            part["total_ms_mean"],
            yerr=total_err,
            label=meta["label"],
            color=meta["color"],
            linestyle=style,
            marker=marker,
            linewidth=2,
            markersize=5,
            capsize=2,
        )
        axes[1].plot(
            x,
            part["kernel_ms_mean"],
            label=meta["label"],
            color=meta["color"],
            linestyle=style,
            marker=marker,
            linewidth=2,
            markersize=5,
        )

    for ax, title, ylabel in [
        (axes[0], "(a) End-to-end latency", "Mean latency (ms)"),
        (axes[1], "(b) Kernel-only latency", "Mean kernel time (ms)"),
    ]:
        ax.set_yscale("log")
        ax.set_xticks(x, sizes["image_size"])
        ax.set_xlabel("Image size")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold")
        ax.grid(True, which="both", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="outside upper center",
        ncols=4,
        frameon=False,
    )
    fig.savefig(output_dir / "latency_ablation.pdf", bbox_inches="tight")
    fig.savefig(output_dir / "latency_ablation.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def plot_speedup(comparisons: pd.DataFrame, output_dir: Path) -> None:
    primary = comparisons.loc[
        comparisons["baseline_kind"] == "Best HEPHAESTUS"
    ].copy()
    sizes = (
        primary[["image_pixels", "image_size"]]
        .drop_duplicates()
        .sort_values("image_pixels")
    )
    x = np.arange(len(sizes))
    width = 0.15
    offsets = np.arange(len(HYBRID)) - (len(HYBRID) - 1) / 2

    fig, ax = plt.subplots(figsize=(10.8, 5.0), constrained_layout=True)
    for offset, config in zip(offsets, HYBRID):
        part = primary.loc[primary["candidate_id"] == config].sort_values(
            "image_pixels"
        )
        values = part["total_speedup"].to_numpy()
        errors = np.vstack(
            [
                values - part["total_speedup_ci95_low"].to_numpy(),
                part["total_speedup_ci95_high"].to_numpy() - values,
            ]
        )
        ax.bar(
            x + offset * width,
            values,
            width=width,
            yerr=errors,
            capsize=2,
            label=CONFIG_META[config]["label"],
            color=CONFIG_META[config]["color"],
            edgecolor="black",
            linewidth=0.5,
        )

    ax.axhline(1.0, color="black", linewidth=1.2)
    ax.text(
        0.01,
        1.02,
        "faster",
        transform=ax.get_yaxis_transform(),
        fontsize=9,
        va="bottom",
    )
    ax.text(
        0.01,
        0.98,
        "slower",
        transform=ax.get_yaxis_transform(),
        fontsize=9,
        va="top",
    )
    ax.set_xticks(x, sizes["image_size"])
    ax.set_xlabel("Image size")
    ax.set_ylabel("End-to-end speedup vs best HEPHAESTUS")
    ax.set_title("Hybrid multi-AIE ablation", fontweight="bold")
    ax.grid(True, axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(ncols=3, frameon=False, loc="upper left")
    fig.savefig(output_dir / "speedup_vs_best_hephaestus.pdf", bbox_inches="tight")
    fig.savefig(
        output_dir / "speedup_vs_best_hephaestus.png",
        dpi=240,
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_breakdown(summary: pd.DataFrame, output_dir: Path) -> None:
    selected_rows: list[pd.Series] = []
    for pixels, part in summary.groupby("image_pixels"):
        heph = part.loc[part["config_id"].isin(HEPHAESTUS)]
        hybrid = part.loc[part["config_id"].isin(HYBRID)]
        selected_rows.extend(
            [
                heph.loc[heph["total_ms_mean"].idxmin()],
                hybrid.loc[hybrid["total_ms_mean"].idxmin()],
            ]
        )
    selected = pd.DataFrame(selected_rows).sort_values(
        ["image_pixels", "family"], ascending=[True, False]
    )
    labels = [
        f"{row.image_size}\n{row.configuration}"
        for row in selected.itertuples()
    ]
    x = np.arange(len(selected))
    upload = selected["upload_ms_mean"].to_numpy()
    kernel = selected["kernel_ms_mean"].to_numpy()
    download = selected["download_ms_mean"].to_numpy()

    fig, ax = plt.subplots(figsize=(12.4, 5.0), constrained_layout=True)
    ax.bar(x, upload, label="Upload", color="#9ecae1", edgecolor="black", linewidth=0.4)
    ax.bar(
        x,
        kernel,
        bottom=upload,
        label="Kernel",
        color="#fdae6b",
        edgecolor="black",
        linewidth=0.4,
    )
    ax.bar(
        x,
        download,
        bottom=upload + kernel,
        label="Download",
        color="#bcbddc",
        edgecolor="black",
        linewidth=0.4,
    )
    ax.set_yscale("log")
    ax.set_xticks(x, labels, fontsize=9)
    ax.set_ylabel("Mean time (ms)")
    ax.set_title(
        "Time breakdown: fastest HEPHAESTUS and hybrid configuration",
        fontweight="bold",
    )
    ax.grid(True, axis="y", which="both", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(ncols=3, frameon=False)
    fig.savefig(output_dir / "time_breakdown.pdf", bbox_inches="tight")
    fig.savefig(output_dir / "time_breakdown.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def plot_uram_width(
    comparison: pd.DataFrame, output_dir: Path
) -> None:
    if comparison.empty:
        return
    metric_order = ["total", "kernel", "upload", "download"]
    labels = {
        "total": "End-to-end",
        "kernel": "Kernel",
        "upload": "Upload",
        "download": "Download",
    }
    part = comparison.set_index("metric").loc[metric_order].reset_index()
    y = np.arange(len(part))
    values = part["candidate_speedup"].to_numpy()
    errors = np.vstack(
        [
            values - part["candidate_speedup_ci95_low"].to_numpy(),
            part["candidate_speedup_ci95_high"].to_numpy() - values,
        ]
    )

    fig, ax = plt.subplots(figsize=(8.0, 4.2), constrained_layout=True)
    ax.errorbar(
        values,
        y,
        xerr=errors,
        fmt="o",
        color="#1f78b4",
        ecolor="#333333",
        capsize=4,
        markersize=7,
    )
    ax.axvline(1.0, color="black", linewidth=1.2)
    ax.set_yticks(y, [labels[metric] for metric in metric_order])
    ax.invert_yaxis()
    ax.set_xlabel("32-bit v2 speedup vs 25-bit URAM")
    ax.set_title(
        "URAM histogram-bin width ablation (512x512)",
        fontweight="bold",
    )
    ax.grid(True, axis="x", alpha=0.25)
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.savefig(output_dir / "uram_bin_width_ablation.pdf", bbox_inches="tight")
    fig.savefig(
        output_dir / "uram_bin_width_ablation.png",
        dpi=240,
        bbox_inches="tight",
    )
    plt.close(fig)


def fmt_ci(value: float, low: float, high: float) -> str:
    return f"{value:.3f}x [{low:.3f}, {high:.3f}]"


def write_report(
    output_dir: Path,
    input_dir: Path,
    warmup: int,
    resamples: int,
    block_length: int,
    data: pd.DataFrame,
    quality: pd.DataFrame,
    summary: pd.DataFrame,
    comparisons: pd.DataFrame,
    memory: pd.DataFrame,
    scaling: pd.DataFrame,
    uram_width_summary: pd.DataFrame,
    uram_width_comparison: pd.DataFrame,
) -> None:
    primary = comparisons.loc[
        comparisons["baseline_kind"] == "Best HEPHAESTUS"
    ]
    best_rows: list[dict[str, object]] = []
    for pixels, part in summary.groupby("image_pixels"):
        best_heph = part.loc[
            part["config_id"].isin(HEPHAESTUS)
        ].sort_values("total_ms_mean").iloc[0]
        best_hybrid = part.loc[
            part["config_id"].isin(HYBRID)
        ].sort_values("total_ms_mean").iloc[0]
        effect = primary.loc[
            (primary["image_pixels"] == pixels)
            & (primary["candidate_id"] == best_hybrid["config_id"])
        ].iloc[0]
        best_rows.append(
            {
                "size": best_heph["image_size"],
                "heph": best_heph["configuration"],
                "heph_ms": best_heph["total_ms_mean"],
                "hybrid": best_hybrid["configuration"],
                "hybrid_ms": best_hybrid["total_ms_mean"],
                "speedup": effect["total_speedup"],
                "low": effect["total_speedup_ci95_low"],
                "high": effect["total_speedup_ci95_high"],
                "kernel_speedup": effect["kernel_speedup"],
                "transfer_share": best_hybrid["transfer_share_pct"],
            }
        )

    best = pd.DataFrame(best_rows)
    warmup_range = (
        quality["warmup_vs_retained_mean_pct"].min(),
        quality["warmup_vs_retained_mean_pct"].max(),
    )
    cv_max_row = quality.loc[quality["retained_total_cv_pct"].idxmax()]

    memory_sentences = []
    for row in memory.itertuples():
        direction = "faster" if row.total_speedup >= 1 else "slower"
        pct = abs(row.total_speedup - 1) * 100
        memory_sentences.append(
            f"{row.image_size}: URAM is {pct:.1f}% {direction} "
            f"({fmt_ci(row.total_speedup, row.total_speedup_ci95_low, row.total_speedup_ci95_high)})."
        )

    geometry = scaling.loc[scaling["comparison"] == "8x4 vs 16x2"]
    geometry_sentences = []
    for row in geometry.itertuples():
        winner = "8x4" if row.total_speedup >= 1 else "16x2"
        magnitude = abs(row.total_speedup - 1) * 100
        geometry_sentences.append(
            f"{row.image_size}: {winner} leads by about {magnitude:.1f}% "
            f"(8x4/16x2 speedup {row.total_speedup:.3f}x)."
        )

    uram_width_lines: list[str] = []
    if not uram_width_summary.empty:
        width_lookup = uram_width_summary.set_index("bin_bits")
        width_effect = uram_width_comparison.set_index("metric")
        total_effect = width_effect.loc["total"]
        kernel_effect = width_effect.loc["kernel"]
        uram_width_lines = [
            "",
            "## URAM bin-width micro-ablation (512x512)",
            "",
            (
                "This is kept separate from the balanced architecture matrix because "
                "it contains only 50 raw repetitions at one image size. After the "
                f"same {warmup}-sample warm-up, the 25-bit version averages "
                f"{width_lookup.loc[25, 'kernel_ms_mean']:.4f} ms kernel and "
                f"{width_lookup.loc[25, 'total_ms_mean']:.4f} ms end-to-end; v2 "
                f"with 32-bit bins averages "
                f"{width_lookup.loc[32, 'kernel_ms_mean']:.4f} ms and "
                f"{width_lookup.loc[32, 'total_ms_mean']:.4f} ms, respectively."
            ),
            "",
            (
                f"The 32-bit v2 speedup is "
                f"{fmt_ci(kernel_effect['candidate_speedup'], kernel_effect['candidate_speedup_ci95_low'], kernel_effect['candidate_speedup_ci95_high'])} "
                f"for the kernel and "
                f"{fmt_ci(total_effect['candidate_speedup'], total_effect['candidate_speedup_ci95_low'], total_effect['candidate_speedup_ci95_high'])} "
                "end-to-end. Both intervals include 1, so the current data show no "
                "detectable performance difference. The point estimates make v2 "
                f"{kernel_effect['candidate_latency_change_pct']:.1f}% slower in the "
                f"kernel and {total_effect['candidate_latency_change_pct']:.1f}% "
                "slower end-to-end, but these small differences should be reported "
                "as noise-level rather than a regression."
            ),
        ]

    report_lines = [
        "# HEPHAESTUS → hybrid multi-AIE performance ablation",
        "",
        "## Executive result",
        "",
        (
            "The hybrid design has a workload-size crossover. HEPHAESTUS remains "
            f"best at {best.iloc[0]['size']}, where the fastest hybrid reaches "
            f"{best.iloc[0]['speedup']:.3f}x the best HEPHAESTUS performance "
            "(a value below 1 means slower). From 1024x1024 onward, the fastest "
            "hybrid is unambiguously faster under the 95% bootstrap intervals."
        ),
        "",
        "| Image | Best HEPHAESTUS | Total ms | Best hybrid | Total ms | "
        "Speedup vs HEPHAESTUS (95% CI) | Kernel speedup | Hybrid transfer share |",
        "|---:|---|---:|---|---:|---:|---:|---:|",
    ]
    for row in best.itertuples():
        report_lines.append(
            f"| {row.size} | {row.heph} | {row.heph_ms:.3f} | {row.hybrid} | "
            f"{row.hybrid_ms:.3f} | {fmt_ci(row.speedup, row.low, row.high)} | "
            f"{row.kernel_speedup:.3f}x | {row.transfer_share:.1f}% |"
        )

    report_lines.extend(uram_width_lines)
    report_lines.extend(
        [
            "",
            "## What the ablations show",
            "",
            "1. **HEPHAESTUS memory choice (URAM vs BRAM).** "
            + " ".join(memory_sentences),
            "",
            "2. **Adding hybrid AIE parallelism.** Relative to the 1x1 hybrid, "
            "the multi-AIE variants reduce kernel time strongly, but the "
            "end-to-end gain is smaller because transfers do not scale with AIE "
            "parallelism. The complete ratios are in `hybrid_scaling.csv`.",
            "",
            "3. **32-engine geometry (8x4 vs 16x2).** "
            + " ".join(geometry_sentences)
            + " The small and changing lead means that geometry is secondary "
            "to reaching sufficient parallelism; it should not be presented as "
            "a universal winner.",
            "",
            "4. **Kernel versus end-to-end performance.** At large inputs the "
            "hybrid kernel is substantially faster than HEPHAESTUS, while upload "
            "and download account for a majority of the best hybrid's total "
            "latency. This is the main reason end-to-end scaling saturates.",
            "",
            "## Method",
            "",
            f"- Input: `{input_dir}`; {data['source_file'].nunique()} balanced "
            f"`DAIE_*.csv` files, 7 configurations x 4 image sizes.",
            f"- Repetitions: {data.groupby(['config_id', 'image_size']).size().iloc[0]} "
            f"retained per cell after discarding repetitions 0–{warmup - 1}.",
            f"- Warm-up evidence: the removed samples range from "
            f"{warmup_range[0]:.1f}% to {warmup_range[1]:.1f}% relative to each "
            "cell's retained mean. The same fixed rule is applied to every cell.",
            "- Estimator: arithmetic mean latency. Error bars and speedup intervals "
            f"are percentile 95% intervals from {resamples:,} circular moving-block "
            f"bootstrap resamples (block length {block_length}). Baseline and "
            "candidate series are resampled independently; blocks preserve local "
            "serial dependence. No post-warm-up outliers were removed.",
            "- End-to-end time includes host-to-device upload, kernel execution, "
            "and device-to-host download. Kernel-only effects are reported separately.",
            "- Speedup is baseline mean latency divided by candidate mean latency; "
            "values above 1 favor the candidate.",
            "",
            "## Data quality and scope",
            "",
            f"- All balanced files have positive complete timings. Component sums "
            f"agree with totals within {quality['max_component_sum_error_ns'].max():.0f} ns "
            "(CSV rounding).",
            f"- Largest retained end-to-end coefficient of variation: "
            f"{cv_max_row['retained_total_cv_pct']:.1f}% in "
            f"`{cv_max_row['source_file']}`. Means, medians, p95, and CVs are all "
            "available in `summary.csv`.",
            f"- The maximum retained lag-1 timing autocorrelation is "
            f"{quality['retained_total_lag1_autocorrelation'].max():.2f}; this is "
            "why moving-block rather than iid bootstrap intervals are used.",
            "- The three lowercase `hephaestus_*_50rep.csv` files are excluded: "
            "they cover only 512x512 and do not form part of the balanced 7x4 "
            "architecture matrix. The two URAM files are instead used in the "
            "separate bin-width micro-ablation above; the BRAM file is not needed "
            "for that comparison.",
            "- Power/energy is not analyzed. The CSVs contain timing only; power "
            "values elsewhere in the notebook are configuration constants without "
            "measurement provenance in these result files.",
            "- The labels 1x1, 4x2, 8x2, 8x4, and 16x2 follow the mapping already "
            "used by `visualize_results_aie.ipynb`. Confirm these labels against "
            "the hardware build manifests before publication.",
            "- These are repeated executions of one generated image pair per process, "
            "so the confidence intervals quantify run-to-run timing variation, not "
            "variation across image content or independent board sessions.",
            "- “Best” is selected descriptively from the observed mean at each image "
            "size. Use the fixed BRAM and URAM comparisons in "
            "`comparisons_vs_hephaestus.csv` when avoiding per-size selection.",
            "",
            "## Recommended paper claim",
            "",
            (
                f"“After five warm-up executions, the best observed hybrid multi-AIE "
                f"configuration delivers {best.iloc[1]['speedup']:.2f}x, "
                f"{best.iloc[2]['speedup']:.2f}x, and "
                f"{best.iloc[3]['speedup']:.2f}x end-to-end speedup over the faster "
                f"HEPHAESTUS memory variant at 1024x1024, 2048x2048, and 4096x4096, "
                f"respectively. These gains correspond to "
                f"{100 * (1 - 1 / best.iloc[1]['speedup']):.1f}%, "
                f"{100 * (1 - 1 / best.iloc[2]['speedup']):.1f}%, and "
                f"{100 * (1 - 1 / best.iloc[3]['speedup']):.1f}% lower latency. "
                f"HEPHAESTUS remains faster for 512x512. Kernel acceleration is "
                f"larger than end-to-end acceleration because data movement "
                f"dominates the hybrid design at large image sizes.”"
            ),
            "",
            "## Generated artifacts",
            "",
            "- `summary.csv`: descriptive statistics and component shares.",
            "- `comparisons_vs_hephaestus.csv`: each hybrid against BRAM, URAM, "
            "and the faster HEPHAESTUS variant.",
            "- `hephaestus_memory_ablation.csv`: URAM versus BRAM.",
            "- `hybrid_scaling.csv`: multi-AIE scaling and 8x4/16x2 geometry.",
            "- `data_quality.csv`: warm-up and variability diagnostics.",
            "- `uram_bin_width_summary.csv`, `uram_bin_width_comparison.csv`, and "
            "`uram_bin_width_ablation.{pdf,png}`: focused 25-bit versus 32-bit "
            "URAM results.",
            "- `latency_ablation.{pdf,png}`, "
            "`speedup_vs_best_hephaestus.{pdf,png}`, and "
            "`time_breakdown.{pdf,png}`: publication-oriented figures.",
            "",
        ]
    )
    (output_dir / "ablation_report.md").write_text(
        "\n".join(report_lines), encoding="utf-8"
    )


def main() -> None:
    args = parse_args()
    if args.bootstrap < 1_000:
        raise ValueError("--bootstrap must be at least 1000")
    if args.block_length < 1:
        raise ValueError("--block-length must be positive")
    args.output.mkdir(parents=True, exist_ok=True)

    data, quality = load_data(args.input, args.warmup)
    retained_per_cell = data.groupby(["config_id", "image_size"]).size().min()
    if args.block_length > retained_per_cell:
        raise ValueError(
            "--block-length cannot exceed the retained repetitions per cell"
        )
    rng = np.random.default_rng(20260729)
    summary = summarize(data, args.bootstrap, args.block_length, rng)
    comparisons, memory, scaling = make_comparisons(
        data, summary, args.bootstrap, args.block_length, rng
    )
    uram_width_summary, uram_width_comparison = analyze_uram_width(
        args.input,
        args.warmup,
        args.bootstrap,
        args.block_length,
        rng,
    )

    summary.drop(columns=["config_order"]).to_csv(
        args.output / "summary.csv", index=False, float_format="%.8g"
    )
    comparisons.to_csv(
        args.output / "comparisons_vs_hephaestus.csv",
        index=False,
        float_format="%.8g",
    )
    memory.to_csv(
        args.output / "hephaestus_memory_ablation.csv",
        index=False,
        float_format="%.8g",
    )
    scaling.to_csv(
        args.output / "hybrid_scaling.csv", index=False, float_format="%.8g"
    )
    quality.to_csv(
        args.output / "data_quality.csv", index=False, float_format="%.8g"
    )
    if not uram_width_summary.empty:
        uram_width_summary.to_csv(
            args.output / "uram_bin_width_summary.csv",
            index=False,
            float_format="%.8g",
        )
        uram_width_comparison.to_csv(
            args.output / "uram_bin_width_comparison.csv",
            index=False,
            float_format="%.8g",
        )

    plot_latency(summary, args.output)
    plot_speedup(comparisons, args.output)
    plot_breakdown(summary, args.output)
    plot_uram_width(uram_width_comparison, args.output)
    write_report(
        args.output,
        args.input,
        args.warmup,
        args.bootstrap,
        args.block_length,
        data,
        quality,
        summary,
        comparisons,
        memory,
        scaling,
        uram_width_summary,
        uram_width_comparison,
    )

    print(
        f"Analyzed {len(data):,} retained observations from "
        f"{data['source_file'].nunique()} files."
    )
    print(f"Wrote ablation artifacts to {args.output.resolve()}")


if __name__ == "__main__":
    main()
