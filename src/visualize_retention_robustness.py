from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from matplotlib.colors import TwoSlopeNorm


BASE_DIR = Path(__file__).resolve().parent.parent

RESULTS_DIR = BASE_DIR / "results" / "agentic"

FIGURES_DIR = BASE_DIR / "results" / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# Publication figure settings

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "axes.linewidth": 0.8,
    "figure.dpi": 120,
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
    "svg.fonttype": "path"
})


BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"

COLORS = [BLUE, ORANGE, GREEN]


def save_figure(fig, filename):

    for extension in ["png", "svg", "pdf"]:

        output_path = (
            FIGURES_DIR / f"{filename}.{extension}"
        )

        fig.savefig(
            output_path,
            bbox_inches="tight",
            facecolor="white",
            dpi=600
        )

    plt.close(fig)

    print(f"Created: {filename}")


def format_axis(ax):

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.grid(
        axis="y",
        linestyle="--",
        linewidth=0.6,
        alpha=0.35
    )

    ax.set_axisbelow(True)


# --------------------------------------------------
# FIGURE 1
# Policy comparison with confidence intervals
# --------------------------------------------------

def plot_policy_confidence_intervals():

    df = pd.read_csv(
        RESULTS_DIR / "agent_comparison_100.csv"
    )

    agent_order = [
        "Rule-Based",
        "Optimization",
        "Contextual Bandit"
    ]

    df = df.set_index("Agent").loc[agent_order]

    labels = [
        "Rule-Based",
        "Optimization",
        "Contextual\nBandit"
    ]

    x = np.arange(len(labels))

    fig, axes = plt.subplots(
        1, 2,
        figsize=(10, 4.3),
        constrained_layout=True
    )

    metrics = [
        (
            "Average Reward",
            "Reward CI Lower",
            "Reward CI Upper",
            "(a) Economic reward",
            "Average reward per customer"
        ),
        (
            "Retention Rate (%)",
            "Retention CI Lower",
            "Retention CI Upper",
            "(b) Simulated retention",
            "Retention rate (%)"
        )
    ]

    for ax, metric in zip(axes, metrics):

        mean_col, lower_col, upper_col, title, ylabel = metric

        means = df[mean_col].to_numpy()

        lower = df[lower_col].to_numpy()

        upper = df[upper_col].to_numpy()

        for i in range(len(x)):

            ax.errorbar(
                x[i],
                means[i],
                yerr=[
                    [means[i] - lower[i]],
                    [upper[i] - means[i]]
                ],
                fmt="o",
                color=COLORS[i],
                markersize=8,
                capsize=6,
                capthick=1.5,
                elinewidth=1.8
            )

            ax.annotate(
                f"{means[i]:.2f}",
                xy=(x[i], upper[i]),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                fontsize=10
            )

        span = max(upper) - min(lower)

        padding = max(span * 0.18, 0.2)

        ax.set_ylim(
            min(lower) - padding,
            max(upper) + padding * 1.6
        )

        ax.set_xlim(-0.5, 2.5)

        ax.set_xticks(x)
        ax.set_xticklabels(labels)

        ax.set_title(title, pad=12)

        ax.set_ylabel(ylabel)

        format_axis(ax)

    save_figure(
        fig,
        "retention_policy_confidence_intervals"
    )


# --------------------------------------------------
# FIGURE 2
# Extended contextual bandit training
# --------------------------------------------------

def plot_extended_bandit_learning():

    df = pd.read_csv(
        RESULTS_DIR / "extended_bandit_summary.csv"
    )

    fig, axes = plt.subplots(
        1, 2,
        figsize=(10, 4.2),
        constrained_layout=True
    )

    metrics = [
        (
            "AverageExpectedReward",
            "(a) Expected economic reward",
            "Expected reward per customer",
            BLUE
        ),
        (
            "ExpectedRetentionPercent",
            "(b) Expected retention",
            "Expected retention rate (%)",
            GREEN
        )
    ]

    for ax, metric in zip(axes, metrics):

        metric_name, title, ylabel, color = metric

        subset = df[
            df["Metric"] == metric_name
        ].sort_values("Episodes")

        episodes = subset[
            "Episodes"
        ].to_numpy(dtype=float)

        means = subset[
            "Mean"
        ].to_numpy(dtype=float)

        lower = subset[
            "CI Lower"
        ].to_numpy(dtype=float)

        upper = subset[
            "CI Upper"
        ].to_numpy(dtype=float)

        ax.plot(
            episodes,
            means,
            color=color,
            marker="o",
            markersize=7,
            linewidth=2,
            label="Mean"
        )

        ax.fill_between(
            episodes,
            lower,
            upper,
            color=color,
            alpha=0.18,
            label="95% CI"
        )

        ax.set_xticks([10, 25, 50, 100])

        ax.set_xlabel("Learning episodes")

        ax.set_ylabel(ylabel)

        ax.set_title(title, pad=12)

        ax.legend(
            frameon=False,
            loc="best"
        )

        ax.margins(x=0.08, y=0.15)

        format_axis(ax)

    save_figure(
        fig,
        "extended_bandit_learning"
    )


# --------------------------------------------------
# FIGURE 3
# Sensitivity analysis heatmap
# --------------------------------------------------

def plot_sensitivity_heatmap():

    df = pd.read_csv(
        RESULTS_DIR / "sensitivity_reward_gain.csv",
        index_col=0
    )

    scenario_order = [
        "Original",
        "No Response",
        "Low Response",
        "High Response",
        "Low Sensitivity",
        "High Sensitivity",
        "Conservative CLV",
        "Optimistic CLV"
    ]

    agent_order = [
        "Rule-Based",
        "Optimization",
        "Contextual Bandit"
    ]

    heatmap_data = df.loc[
        scenario_order,
        agent_order
    ].copy()

    if not np.isfinite(
        heatmap_data.to_numpy()
    ).all():
        raise ValueError(
            "Invalid sensitivity analysis values."
        )

    heatmap_data.columns = [
        "Rule-Based",
        "Optimization",
        "Contextual\nBandit"
    ]

    heatmap_data.index = [
        "Original",
        "No response",
        "Low response",
        "High response",
        "Low sensitivity",
        "High sensitivity",
        "Conservative CLV",
        "Optimistic CLV"
    ]

    heatmap_data.index.name = None
    heatmap_data.columns.name = None

    fig, ax = plt.subplots(
        figsize=(8.5, 5.4)
    )

    values = heatmap_data.to_numpy()

    norm = TwoSlopeNorm(
        vmin=min(values.min(), -1),
        vcenter=0,
        vmax=max(values.max(), 1)
    )

    sns.heatmap(
        heatmap_data,
        annot=True,
        fmt="+.2f",
        cmap="RdBu",
        norm=norm,
        linewidths=0.8,
        linecolor="white",
        annot_kws={
            "fontsize": 11
        },
        cbar_kws={
            "label": "Expected reward gain per customer"
        },
        ax=ax
    )

    ax.set_xlabel("")
    ax.set_ylabel("")

    ax.tick_params(
        axis="x",
        rotation=0,
        labelsize=11
    )

    ax.tick_params(
        axis="y",
        rotation=0,
        labelsize=11
    )

    fig.tight_layout()

    save_figure(
        fig,
        "retention_sensitivity_heatmap"
    )


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

def main():

    print("=" * 70)
    print("RETENTION ROBUSTNESS VISUALIZATION")
    print("=" * 70)

    print("\nGenerating policy confidence intervals...")

    plot_policy_confidence_intervals()

    print("\nGenerating extended bandit learning figure...")

    plot_extended_bandit_learning()

    print("\nGenerating sensitivity analysis heatmap...")

    plot_sensitivity_heatmap()

    print("\n" + "=" * 70)
    print("All three figures generated successfully.")
    print("Total output files: 9")
    print(f"Saved in: {FIGURES_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()