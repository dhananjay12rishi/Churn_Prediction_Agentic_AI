from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


BASE_DIR = Path(__file__).resolve().parent.parent

RESULTS_DIR = BASE_DIR / "results" / "agentic"

INPUT_FILE = RESULTS_DIR / "agent_trial_results_100.csv"

OUTPUT_FILE = RESULTS_DIR / "retention_significance_tests_100.csv"

ALPHA = 0.05


def holm_correction(p_values):
    """Adjust p-values using the Holm procedure."""

    p_values = np.asarray(p_values, dtype=float)

    order = np.argsort(p_values)

    sorted_p = p_values[order]

    n = len(sorted_p)

    adjusted = np.maximum.accumulate(
        sorted_p * np.arange(n, 0, -1)
    )

    adjusted = np.minimum(adjusted, 1.0)

    original_order = np.empty(n)

    original_order[order] = adjusted

    return original_order


def run_significance_tests():

    print("=" * 70)
    print("PAIRED STATISTICAL SIGNIFICANCE TESTING")
    print("=" * 70)

    df = pd.read_csv(INPUT_FILE)

    if df.duplicated(["Agent", "Trial"]).any():
        raise ValueError("Duplicate trial records detected.")

    comparisons = [
        ("Optimization", "Rule-Based"),
        ("Optimization", "Contextual Bandit"),
        ("Contextual Bandit", "Rule-Based")
    ]

    metrics = {
        "AverageRewardPerCustomer": "Average Reward",
        "RetentionRate": "Retention Rate (percentage points)"
    }

    results = []

    for column, metric_name in metrics.items():

        paired_data = df.pivot(
            index="Trial",
            columns="Agent",
            values=column
        ).sort_index()

        if set(paired_data.index) != set(range(1, 101)):
            raise ValueError("Unexpected trial numbers.")

        if paired_data.isna().any().any():
            raise ValueError("Missing paired observations.")

        if column == "RetentionRate":
            paired_data = paired_data * 100

        for agent_a, agent_b in comparisons:

            values_a = paired_data[agent_a].to_numpy()

            values_b = paired_data[agent_b].to_numpy()

            differences = values_a - values_b

            if not np.isfinite(differences).all():
                raise ValueError("Invalid observations.")

            if np.std(differences, ddof=1) == 0:
                raise ValueError("No variation in paired differences.")

            t_stat, p_value = stats.ttest_rel(
                values_a,
                values_b,
                alternative="two-sided"
            )

            mean_difference = np.mean(differences)

            standard_error = stats.sem(differences)

            critical_value = stats.t.ppf(
                0.975,
                df=len(differences) - 1
            )

            margin = critical_value * standard_error

            results.append({
                "Metric": metric_name,
                "Agent A": agent_a,
                "Agent B": agent_b,
                "Paired Trials": len(differences),
                "Mean Difference": mean_difference,
                "CI Lower": mean_difference - margin,
                "CI Upper": mean_difference + margin,
                "t-statistic": t_stat,
                "p-value": p_value
            })

    results_df = pd.DataFrame(results)

    results_df["Adjusted p-value"] = holm_correction(
        results_df["p-value"].to_numpy()
    )

    results_df["Significant"] = (
        results_df["Adjusted p-value"] < ALPHA
    )

    for _, row in results_df.iterrows():

        print("\n" + "-" * 70)

        print(f"Metric: {row['Metric']}")

        print(
            f"Comparison: "
            f"{row['Agent A']} vs {row['Agent B']}"
        )

        print(
            f"Mean difference: "
            f"{row['Mean Difference']:.4f}"
        )

        print(
            f"95% CI: "
            f"[{row['CI Lower']:.4f}, "
            f"{row['CI Upper']:.4f}]"
        )

        print(f"t-statistic: {row['t-statistic']:.4f}")

        print(f"Raw p-value: {row['p-value']:.6e}")

        print(
            f"Holm adjusted p-value: "
            f"{row['Adjusted p-value']:.6e}"
        )

        print(f"Significant: {row['Significant']}")

    results_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\n" + "=" * 70)
    print("Statistical significance testing completed.")
    print(f"Results saved in: {OUTPUT_FILE}")

    return results_df


if __name__ == "__main__":
    run_significance_tests()