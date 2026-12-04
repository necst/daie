"""Plot worst-case ULP loss comparisons from the saved notebook results."""

import json
from io import StringIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DIRECTORY = Path(__file__).parent
OUTPUT = DIRECTORY / "loss_comparison_worst_case_ulp_3x1.pdf"
PLOTS = (
    ("log2", "log_fit.ipynb", r"Logarithm ($\log_2(x)$)"),
    ("exp2", "exp_fit.ipynb", r"Exponential ($2^x$)"),
    ("inverse", "inv.ipynb", r"Reciprocal ($1/x$)"),
)
STYLES = {
    "Standard L2": {"color": "#0072B2", "marker": "o"},
    "Relative Error": {"color": "#D55E00", "marker": "s"},
    "ULP Norm": {"color": "#009E73", "marker": "^"},
    "MinMax ULP": {"color": "#CC79A7", "marker": "D"},
}


def load_saved_metrics(notebook_name: str) -> pd.DataFrame:
    """Load the 36-row loss-comparison table saved in a notebook's outputs."""
    with (DIRECTORY / notebook_name).open() as handle:
        notebook = json.load(handle)
    tables = []
    for cell in notebook["cells"]:
        for output in cell.get("outputs", []):
            html = output.get("data", {}).get("text/html")
            if not html:
                continue
            try:
                table = pd.read_html(StringIO("".join(html)))[0]
            except ValueError:
                continue
            if {"loss", "degree", "max_ulp"}.issubset(table.columns):
                tables.append(table)
    metrics = max(tables, key=len).copy()
    metrics["loss"] = metrics["loss"].str.replace(" (sampled)", "", regex=False)
    return metrics


def main() -> None:
    plt.rcParams.update({
        "axes.titlesize": 15,
        "axes.labelsize": 13,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 3, figsize=(15.3, 4.6), sharex=True)
    handles = []

    for plot_index, (ax, (_, notebook_name, title)) in enumerate(zip(axes, PLOTS)):
        metrics = load_saved_metrics(notebook_name)
        for loss, style in STYLES.items():
            data = metrics[metrics["loss"] == loss]
            (line,) = ax.semilogy(
                data["degree"], np.maximum(data["max_ulp"], 0.5),
                color=style["color"], marker=style["marker"], markersize=5.4,
                markeredgecolor="black", markeredgewidth=0.7, linewidth=2.0,
                label=loss,
            )
            if plot_index == 0:
                handles.append(line)

        ax.axhspan(0.5, 1.0, color="#009E73", alpha=0.10, zorder=0)
        ax.axhspan(1.0, 2**16, color="#E69F00", alpha=0.10, zorder=0)
        ax.axhline(1.0, color="#006400", linewidth=1.2, linestyle="--", zorder=1)
        ax.axhline(2**16, color="#A86500", linewidth=1.2, linestyle="--", zorder=1)
        ax.annotate("1 ULP FP32", xy=(2, 1), xytext=(5, 6),
                    textcoords="offset points", ha="left", va="bottom", fontsize=10.5,
                    bbox={"boxstyle": "round,pad=0.18", "facecolor": "#DCEFD8",
                          "edgecolor": "#006400", "linewidth": 0.7})
        ax.annotate("1 ULP BF16", xy=(10, 2**16), xytext=(-5, -7),
                    textcoords="offset points", ha="right", va="top", fontsize=10.5,
                    bbox={"boxstyle": "round,pad=0.18", "facecolor": "#F8E5B7",
                          "edgecolor": "#A86500", "linewidth": 0.7})
        ax.set_title(title, weight="bold")
        ax.set_xlabel("Polynomial Degree")
        ax.set_ylabel("Maximum ULP Error")
        ax.set_xticks(range(2, 11))
        ax.grid(True, which="major", alpha=0.32, linewidth=0.8)
        ax.grid(True, which="minor", alpha=0.16, linewidth=0.55, linestyle=":")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#777777")

    fig.legend(handles, list(STYLES), loc="upper center", ncol=4, frameon=False,
               fontsize=13, handlelength=2.7, columnspacing=3.0,
               bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.85))
    fig.savefig(OUTPUT, bbox_inches="tight")


if __name__ == "__main__":
    main()
