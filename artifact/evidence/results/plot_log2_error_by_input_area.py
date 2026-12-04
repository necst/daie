#!/usr/bin/env python3
"""Plot log2 error over the single-column-relevant input range, 2^-25 to 2^25."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogFormatterMathtext, LogLocator
import numpy as np
import pandas as pd


RESULTS_DIR = Path(__file__).resolve().parent
AREA_SIZE = 2**23
FLOOR = 2.0**-20
INPUT_EXPONENT_MIN = -25
INPUT_EXPONENT_MAX = 25

STYLES = {
    "SLEEF u35": (0, (7, 2)),
    "SLEEF u10": (0, (2, 2)),
    "Highway": (0, (7, 2, 1.5, 2)),
    "Highway fast": (0, (3, 1, 1, 1)),
    "DAIE safe": "-",
    "DAIE unsafe": ":",
    "DAIE safe (AIE)": (0, (5, 1)),
}
COLORS = {
    "SLEEF u35": "#59A14F",
    "SLEEF u10": "#B07AA1",
    "Highway": "#F28E2B",
    "Highway fast": "#E15759",
    "DAIE safe": "#4E79A7",
    "DAIE unsafe": "#168c86",
    "DAIE safe (AIE)": "#6f42c1",
}
INPUT_CLASS_COLORS = {
    "zero_or_subnormal": "#c7b5e8",
    "inf_or_nan": "#f2a7a7",
}


def short_variant(implementation, library, variant, platform):
    implementation = str(implementation).lower()
    library = str(library).lower()
    variant = str(variant).lower()
    if platform == "AIE":
        return "AIE API" if library == "aie_api" else "DAIE safe (AIE)"
    if library == "sleef":
        return "SLEEF u10" if variant == "u10" or "u10" in implementation else "SLEEF u35"
    if library == "highway":
        return "Highway fast" if variant == "fast" or "fast" in implementation else "Highway"
    if library == "daie":
        return "DAIE unsafe" if variant == "unsafe" or "unsafe" in implementation else "DAIE safe"
    return f"{library} {variant}".strip()


def load_aie_log2():
    """Aggregate AIE result chunks into the same sign/exponent bins as the CPU data."""
    path = RESULTS_DIR / "accuracy_aie" / "logtest_log2_hw.csv"
    if not path.exists():
        return pd.DataFrame()

    raw = pd.read_csv(path)
    rows = []
    for record in raw.to_dict("records"):
        start = int(str(record["start_bits"]), 0)
        count = int(record["count"])
        if start % AREA_SIZE or count % AREA_SIZE:
            raise ValueError(f"{path.name} has a chunk not aligned to exponent bins")
        bins = count // AREA_SIZE
        for offset in range(bins):
            area_index = start // AREA_SIZE + offset
            rows.append(
                {
                    "implementation": record["implementation"],
                    "library": record["library"],
                    "variant": record["variant"],
                    "area_index": area_index,
                    "finite_pairs": float(record["finite_pairs"]) / bins,
                    "ulp_sum": float(record["mean_ulp_finite"])
                    * float(record["finite_pairs"])
                    / bins,
                }
            )

    aie = pd.DataFrame(rows)
    aie = aie.groupby(
        ["implementation", "library", "variant", "area_index"], as_index=False
    ).sum()
    aie["mean_ulp_finite"] = aie["ulp_sum"].div(aie["finite_pairs"])
    area_bits = aie["area_index"].to_numpy(dtype=np.uint64) * AREA_SIZE
    aie["sign"] = ((area_bits >> 31) & 1).astype(int)
    aie["exponent_bits"] = ((area_bits >> 23) & 0xFF).astype(int)
    aie["unbiased_exponent"] = np.select(
        [aie["exponent_bits"].eq(0), aie["exponent_bits"].eq(255)],
        [-126, 128],
        default=aie["exponent_bits"] - 127,
    )
    aie["input_class"] = np.select(
        [aie["exponent_bits"].eq(0), aie["exponent_bits"].eq(255)],
        ["zero_or_subnormal", "inf_or_nan"],
        default="normal",
    )
    aie["platform"] = "AIE"
    return aie


def ordered_positive_areas(frame):
    return (
        frame.loc[
            frame["sign"].eq(0)
            & frame["unbiased_exponent"].between(
                INPUT_EXPONENT_MIN, INPUT_EXPONENT_MAX
            )
        ]
        .sort_values("exponent_bits")
        .reset_index(drop=True)
    )


def shade_input_class(ax, frame, input_class, label):
    """Mark the bins where log2 has non-normal inputs."""
    positions = np.flatnonzero(frame["input_class"].to_numpy() == input_class)
    if not len(positions):
        return
    color = INPUT_CLASS_COLORS[input_class]
    for index, group in enumerate(np.split(positions, np.flatnonzero(np.diff(positions) > 1) + 1)):
        ax.axvspan(group[0] - 0.5, group[-1] + 0.5, facecolor=color, alpha=0.42, linewidth=0, zorder=0)
        center = (group[0] + group[-1]) / 2
        text_x, alignment = center, "center"
        if center < len(frame) * 0.1:
            text_x, alignment = group[-1] + 1.5, "left"
        elif center > len(frame) * 0.9:
            text_x, alignment = group[0] - 1.5, "right"
        ax.text(
            text_x,
            0.82 if input_class == "zero_or_subnormal" else 0.52,
            label,
            transform=ax.get_xaxis_transform(),
            ha=alignment,
            va="center",
            fontsize=12,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.3", "facecolor": color, "edgecolor": "#666666", "alpha": 0.94},
            zorder=4,
            clip_on=False,
        )


def main():
    plt.rcParams.update(
        {
            "figure.dpi": 300,
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "grid.alpha": 0.25,
        }
    )

    cpu = pd.read_csv(RESULTS_DIR / "error_by_input_area.csv")
    cpu = cpu.loc[cpu["function"].eq("log2")].copy()
    cpu["platform"] = "CPU"
    data = pd.concat([cpu, load_aie_log2()], ignore_index=True, sort=False)
    # The unsafe DAIE curve is coincident with the safe one in this range.
    data = data.loc[
        ~(
            data["library"].eq("daie")
            & data["variant"].eq("unsafe")
            & data["platform"].eq("CPU")
        )
    ].copy()
    data = data.loc[
        ~(data["library"].eq("daie") & data["platform"].eq("AIE"))
    ].copy()

    series_columns = ["implementation", "library", "variant", "platform"]
    groups = list(data.groupby(series_columns, sort=False))
    first = ordered_positive_areas(groups[0][1])
    x = np.arange(len(first))

    fig, ax = plt.subplots(figsize=(5.25, 3.5))
    for (implementation, library, variant, platform), frame in groups:
        plot_data = ordered_positive_areas(frame)
        if len(plot_data) != len(first):
            raise ValueError(f"Incomplete exponent bins for {implementation}")
        errors = pd.to_numeric(plot_data["mean_ulp_finite"], errors="coerce")
        finite_pairs = pd.to_numeric(plot_data["finite_pairs"], errors="coerce")
        label = short_variant(implementation, library, variant, platform)
        legend_label = {
            "DAIE safe": "DAIE (our)",
        }.get(label, label)
        ax.plot(
            x,
            errors.where(finite_pairs > 0).clip(lower=FLOOR),
            color=COLORS.get(label, "#666666"),
            linestyle=STYLES.get(label, "-"),
            linewidth=1.8,
            alpha=0.9,
            label=legend_label,
            zorder=2,
        )

    tick_positions = np.flatnonzero(
        (first["exponent_bits"].to_numpy() != 0)
        & (first["exponent_bits"].to_numpy() != 255)
        & (first["unbiased_exponent"].to_numpy() % 5 == 0)
    )
    ax.set_yscale("log", base=10)
    ax.set_ylim(bottom=1.0e-4)
    ax.yaxis.set_major_locator(LogLocator(base=10))
    ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10))
    ax.set_xlim(-0.5, len(first) - 0.5)
    ax.set_xticks(tick_positions)
    ax.set_xticklabels([rf"$+2^{{{int(first.iloc[i].unbiased_exponent)}}}$" for i in tick_positions])
    ax.grid(axis="y", which="both", alpha=0.3, linewidth=0.8)
    ax.tick_params(axis="both", which="major", labelsize=8.5, width=1.0, length=4)
    ax.legend(
        loc="lower right",
        ncol=1,
        fontsize=8.5,
        columnspacing=0.8,
        handlelength=2.4,
        handletextpad=0.5,
        labelspacing=0.3,
        borderpad=0.3,
        framealpha=0.55,
        edgecolor="#888888",
    )
    ax.set_xlabel("Input", fontweight="bold")
    ax.set_ylabel("Average ULP error", fontweight="bold")
    fig.subplots_adjust(left=0.16, right=0.97, bottom=0.19, top=0.98)

    for extension in ("png", "pdf"):
        fig.savefig(RESULTS_DIR / f"error_by_input_area_log2.{extension}")


if __name__ == "__main__":
    main()
