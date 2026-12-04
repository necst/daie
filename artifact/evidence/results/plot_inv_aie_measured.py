#!/usr/bin/env python3
"""Plot only directly recorded AIE inverse accuracy statistics."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogFormatterMathtext, LogLocator, PercentFormatter
import numpy as np
import pandas as pd


RESULTS_DIR = Path(__file__).resolve().parent
AREA_SIZE = 2**23
SOURCES = (
    ("invtest_inv_hw.csv", "DAIE (AIE-ML)", "#B07AA1", (0, (7, 2)), "o"),
    ("invtest_2_inv_hw.csv", "AIE API", "#76B7B2", (0, (2, 2)), "s"),
)


def exponent_from_field(field):
    if field == 0:
        return -126
    if field == 255:
        return None
    return field - 127


def load_measured_chunks():
    rows = []
    for filename, label, _, _, _ in SOURCES:
        path = RESULTS_DIR / "accuracy_aie" / filename
        raw = pd.read_csv(path)
        for record in raw.to_dict("records"):
            start = int(str(record["start_bits"]), 0)
            count = int(record["count"])
            if start >= 0x80000000:
                continue
            if start % AREA_SIZE or count % AREA_SIZE:
                raise ValueError(f"{path.name} contains a non-aligned chunk")

            first_field = (start >> 23) & 0xFF
            last_field = ((start + count - 1) >> 23) & 0xFF
            numeric_exponents = [
                exponent_from_field(field)
                for field in range(first_field, last_field + 1)
                if exponent_from_field(field) is not None
            ]
            if not numeric_exponents or max(numeric_exponents) < -20:
                continue

            rows.append(
                {
                    "label": label,
                    "source": filename,
                    "start_bits": f"0x{start:08x}",
                    "end_bits_exclusive": f"0x{start + count:08x}",
                    "first_unbiased_exponent": min(numeric_exponents),
                    "last_unbiased_exponent": max(numeric_exponents),
                    "plot_exponent": float(np.mean(numeric_exponents)),
                    "total_values": int(record["total_values"]),
                    "finite_pairs": int(record["finite_pairs"]),
                    "mean_ulp_finite": float(record["mean_ulp_finite"]),
                    "max_ulp": int(record["max_ulp"]),
                    "class_mismatches": int(record["class_mismatches"]),
                    "class_mismatch_fraction": (
                        int(record["class_mismatches"]) / int(record["total_values"])
                    ),
                }
            )
    return pd.DataFrame(rows)


def main():
    plt.rcParams.update(
        {
            "figure.dpi": 300,
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
        }
    )

    data = load_measured_chunks()
    data.to_csv(RESULTS_DIR / "inv_aie_measured_by_chunk.csv", index=False)

    fig, (ax_ulp, ax_class) = plt.subplots(
        2,
        1,
        figsize=(6.0, 5.4),
        sharex=True,
        gridspec_kw={"height_ratios": [1.45, 1.0], "hspace": 0.10},
    )

    for _, label, color, linestyle, marker in SOURCES:
        frame = data.loc[data["label"].eq(label)].sort_values("plot_exponent")
        x = frame["plot_exponent"].to_numpy()
        finite = frame["finite_pairs"].to_numpy() > 0
        ax_ulp.plot(
            x[finite],
            frame.loc[finite, "mean_ulp_finite"],
            color=color,
            linestyle=linestyle,
            linewidth=1.9,
            label=label,
        )
        ax_class.plot(
            x,
            frame["class_mismatch_fraction"],
            color=color,
            linestyle=linestyle,
            linewidth=1.9,
            marker=marker,
            markersize=3.0,
            markevery=8,
            label=label,
        )

    for ax in (ax_ulp, ax_class):
        ax.axvspan(125.5, 127.5, facecolor="#c7b5e8", alpha=0.38, linewidth=0)
        ax.grid(axis="y", which="both", alpha=0.30, linewidth=0.8)
        ax.tick_params(axis="both", which="major", width=1.0, length=4)

    ax_ulp.set_yscale("log", base=10)
    ax_ulp.set_ylim(5.0e-2, 1.0)
    ax_ulp.yaxis.set_major_locator(LogLocator(base=10))
    ax_ulp.yaxis.set_major_formatter(LogFormatterMathtext(base=10))
    ax_ulp.set_ylabel("Mean ULP error\n(finite pairs)")
    ax_ulp.set_title("AIE-ML Inverse Accuracy")
    ax_ulp.annotate(
        "No finite-pair ULP recorded",
        xy=(127.0, 0.065),
        xytext=(116.0, 0.075),
        fontsize=8.2,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "linewidth": 0.8, "color": "#555555"},
        ha="right",
    )

    ax_class.set_ylim(-0.025, 0.55)
    ax_class.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    ax_class.set_ylabel("Class mismatches\n(per hardware chunk)")
    ax_class.set_xlabel("Input")
    ax_class.set_xlim(-20.5, 127.5)
    ticks = np.arange(-20, 121, 20)
    ax_class.set_xticks(ticks)
    ax_class.set_xticklabels([rf"$+2^{{{int(value)}}}$" for value in ticks])

    handles, labels = ax_ulp.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.005),
        ncol=2,
        columnspacing=1.4,
        handlelength=3.0,
        handletextpad=0.7,
        borderpad=0.45,
        framealpha=0.94,
        edgecolor="#888888",
    )
    fig.subplots_adjust(left=0.16, right=0.98, bottom=0.18, top=0.92)

    for extension in ("png", "pdf"):
        fig.savefig(
            RESULTS_DIR / f"error_by_input_area_inv_measured.{extension}",
            bbox_inches="tight",
        )


if __name__ == "__main__":
    main()
