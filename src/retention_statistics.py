from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


BASE_DIR = Path(__file__).resolve().parent.parent

RESULTS_DIR = BASE_DIR / "results" / "agentic"

INPUT_FILE = RESULTS_DIR / "agent_trial_results.csv"

OUTPUT_FILE = RESULTS_DIR / "retention_confidence_intervals.csv"

CONFIDENCE_LEVEL = 0.95


def calculate_statistics(values):
    """Calculate trial-level descriptive statistics and confidence intervals."""

    values = np.asarray(values, dtype=float)

    if len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("Invalid or insufficient trial values.")

    n = len(values)

    mean = np.mean(values)

    std = np.std(values, ddof=1)

    standard_error = std / np.sqrt(n)

    critical_value = stats.t.ppf(
        (1 + CONFIDENCE_LEVEL) / 2,
        df=n - 1
    )

    margin_of_error = critical_value * standard_error

    return {
        "Trials": n,
        "Mean": mean,
        "Std": std,
        "Standard Error": standard_error,
        "CI Lower": mean - margin_of_error,
        "CI Upper": mean + margin_of_error
    }


def run_statistical_analysis():

    print("=" * 70)
    print("RETENTION POLICY STATISTICAL ANALYSIS")
    print("=" * 70)

    df = pd.read_csv(INPUT_FILE)

    print(f"\nDataset shape: {df.shape}")

    expected_agents = {
        "Rule-Based",
        "Optimization",
        "Contextual Bandit"
    }

    if set(df["Agent"]) != expected_agents:
        raise ValueError("Unexpected retention strategies.")

    if df.duplicated(["Agent", "Trial"]).any():
        raise ValueError("Duplicate trial records detected.")

    results = []

    metrics = {
        "AverageRewardPerCustomer": "Average Reward",
        "RetentionRate": "Retention Rate (%)"
    }

    for agent, group in df.groupby("Agent"):

        if set(group["Trial"]) != set(range(1, 21)):
            raise ValueError(
                f"Unexpected trial numbers for {agent}"
            )

        print(f"\nAgent: {agent}")
        print("-" * 60)

        for column, metric_name in metrics.items():

            values = group[column].to_numpy(dtype=float)

            if column == "RetentionRate":
                values = values * 100

            summary = calculate_statistics(values)

            results.append({
                "Agent": agent,
                "Metric": metric_name,
                **summary
            })

            print(f"\n{metric_name}")
            print(f"Trials: {summary['Trials']}")
            print(f"Mean: {summary['Mean']:.4f}")
            print(f"Standard Deviation: {summary['Std']:.4f}")
            print(
                f"Standard Error: "
                f"{summary['Standard Error']:.4f}"
            )
            print(
                f"95% CI: "
                f"[{summary['CI Lower']:.4f}, "
                f"{summary['CI Upper']:.4f}]"
            )

    results_df = pd.DataFrame(results)

    print("\n" + "=" * 70)
    print("FINAL STATISTICAL SUMMARY")
    print("=" * 70)

    print(
        results_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    results_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\nStatistical analysis completed successfully.")
    print(f"Results saved in: {OUTPUT_FILE}")

    return results_df


if __name__ == "__main__":
    run_statistical_analysis()