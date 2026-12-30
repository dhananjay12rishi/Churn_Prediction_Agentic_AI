from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parent.parent

RESULTS_DIR = PROJECT_ROOT / "results"

FIGURES_DIR = RESULTS_DIR / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)


plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 12,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "pdf.fonttype": 42,
    "ps.fonttype": 42
})


def save_figure(fig, filename):

    for extension in ["png", "pdf", "svg"]:

        output_path = FIGURES_DIR / (
            f"{filename}.{extension}"
        )

        fig.savefig(
            output_path,
            dpi=600,
            bbox_inches="tight",
            facecolor="white"
        )

    plt.close(fig)

    print(f"Created: {filename}")


def plot_threshold_performance():

    data = pd.read_csv(
        RESULTS_DIR / "threshold_analysis_oof.csv"
    )

    fig, axes = plt.subplots(
        1, 2,
        figsize=(10, 4.5),
        sharey=True
    )

    models = [
        "Standard LR",
        "Balanced LR"
    ]

    titles = [
        "(a) Standard Logistic Regression",
        "(b) Balanced Logistic Regression"
    ]

    colors = {
        "Precision": "#0072B2",
        "Recall": "#D55E00",
        "F1": "#009E73"
    }

    markers = {
        "Precision": "o",
        "Recall": "s",
        "F1": "^"
    }

    styles = {
        "Precision": "-",
        "Recall": "--",
        "F1": "-."
    }

    for ax, model, title in zip(
        axes, models, titles
    ):

        subset = data[
            data["Model"] == model
        ].sort_values("Threshold")

        for metric in ["Precision", "Recall", "F1"]:

            ax.plot(
                subset["Threshold"],
                subset[metric],
                label=metric,
                color=colors[metric],
                marker=markers[metric],
                linestyle=styles[metric],
                linewidth=2,
                markersize=7
            )

        ax.set_title(title, pad=12)

        ax.set_xlabel("Classification threshold")

        ax.set_xticks(
            [0.30, 0.40, 0.50, 0.60, 0.70]
        )

        ax.set_ylim(0, 1.0)

        ax.grid(
            True,
            linestyle="--",
            alpha=0.3
        )

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Score")

    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        frameon=False
    )

    fig.tight_layout(
        rect=[0, 0.10, 1, 1]
    )

    save_figure(
        fig,
        "threshold_performance_analysis"
    )


def plot_error_comparison():

    data = pd.read_csv(
        RESULTS_DIR / "threshold_test_results.csv"
    )

    labels = [
        f"{model}\n(t = {threshold:.2f})"
        for model, threshold in zip(
            data["Model"],
            data["Threshold"]
        )
    ]

    false_negatives = data[
        "False Negatives"
    ].to_numpy()

    false_positives = data[
        "False Positives"
    ].to_numpy()

    x = np.arange(len(labels))

    width = 0.34

    fig, ax = plt.subplots(
        figsize=(8, 4.8)
    )

    bars_fn = ax.bar(
        x - width / 2,
        false_negatives,
        width,
        label="False negatives",
        color="#0072B2",
        edgecolor="black",
        linewidth=0.5
    )

    bars_fp = ax.bar(
        x + width / 2,
        false_positives,
        width,
        label="False positives",
        color="#E69F00",
        edgecolor="black",
        linewidth=0.5
    )

    ax.bar_label(
        bars_fn,
        padding=4,
        fontsize=11
    )

    ax.bar_label(
        bars_fp,
        padding=4,
        fontsize=11
    )

    ax.set_ylabel("Number of customers")

    ax.set_xticks(x)

    ax.set_xticklabels(labels)

    ax.set_ylim(
        0,
        max(
            false_negatives.max(),
            false_positives.max()
        ) * 1.25
    )

    ax.legend(
        loc="upper center",
        ncol=2,
        frameon=False
    )

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.3
    )

    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()

    save_figure(
        fig,
        "threshold_error_comparison"
    )


if __name__ == "__main__":

    print("=" * 60)

    print("GENERATING THRESHOLD ANALYSIS FIGURES")

    print("=" * 60)

    plot_threshold_performance()

    plot_error_comparison()

    print("\nAll figures generated successfully.")

    print(f"Saved in: {FIGURES_DIR}")