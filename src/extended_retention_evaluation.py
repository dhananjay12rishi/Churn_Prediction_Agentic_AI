from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluate_agents import evaluate_agent
from src.retention_statistics import calculate_statistics


BASE_DIR = Path(__file__).resolve().parent.parent

RESULTS_DIR = BASE_DIR / "results" / "agentic"

N_TRIALS = 100

EXPECTED_CUSTOMERS = 1409


def run_extended_evaluation():

    print("=" * 70)
    print("EXTENDED RETENTION POLICY EVALUATION")
    print("=" * 70)

    decision_files = {
        "Rule-Based": "rule_based_decisions.csv",
        "Optimization": "optimization_decisions.csv",
        "Contextual Bandit": "contextual_bandit_decisions.csv"
    }

    required_columns = [
        "RetentionProbability",
        "CLVProxy",
        "DiscountCost",
        "Discount"
    ]

    all_results = []

    reference_clv = None
    reference_ids = None

    for agent_name, filename in decision_files.items():

        print(f"\nLoading {agent_name} decisions...")

        decisions = pd.read_csv(
            RESULTS_DIR / filename
        )

        if len(decisions) != EXPECTED_CUSTOMERS:
            raise ValueError(
                f"Unexpected customer count for {agent_name}"
            )

        missing = set(required_columns) - set(decisions.columns)

        if missing:
            raise ValueError(
                f"Missing columns: {missing}"
            )

        if not np.isfinite(
            decisions[required_columns].to_numpy(dtype=float)
        ).all():
            raise ValueError("Invalid numerical values.")

        if not decisions["RetentionProbability"].between(
            0, 1
        ).all():
            raise ValueError("Invalid retention probabilities.")

        if reference_clv is None:
            reference_clv = decisions["CLVProxy"].to_numpy()
        else:
            np.testing.assert_allclose(
                decisions["CLVProxy"].to_numpy(),
                reference_clv
            )

        if "customerID" in decisions.columns:

            if reference_ids is None:
                reference_ids = decisions["customerID"].copy()
            elif not decisions["customerID"].equals(
                reference_ids
            ):
                raise ValueError("Customer order mismatch.")

        print(f"Customers: {len(decisions)}")
        print(f"Running {N_TRIALS} stochastic trials...")

        trials = evaluate_agent(
            agent_name,
            decisions,
            n_trials=N_TRIALS
        )

        all_results.append(trials)

        print(f"{agent_name} evaluation completed.")

    results_df = pd.concat(
        all_results,
        ignore_index=True
    )

    print("\nChecking original 20-trial reproducibility...")

    original = pd.read_csv(
        RESULTS_DIR / "agent_trial_results.csv"
    )

    reproduced = results_df[
        results_df["Trial"] <= 20
    ]

    sort_columns = ["Agent", "Trial"]

    original = original.sort_values(
        sort_columns
    ).reset_index(drop=True)

    reproduced = reproduced.sort_values(
        sort_columns
    ).reset_index(drop=True)

    pd.testing.assert_frame_equal(
        original,
        reproduced,
        check_dtype=False,
        check_exact=False,
        rtol=1e-9,
        atol=1e-9
    )

    print("Original 20 trials reproduced successfully.")

    summary = []

    for agent, group in results_df.groupby("Agent"):

        reward_stats = calculate_statistics(
            group["AverageRewardPerCustomer"]
        )

        retention_stats = calculate_statistics(
            group["RetentionRate"] * 100
        )

        summary.append({
            "Agent": agent,
            "Trials": len(group),

            "Average Reward": reward_stats["Mean"],
            "Reward Std": reward_stats["Std"],
            "Reward CI Lower": reward_stats["CI Lower"],
            "Reward CI Upper": reward_stats["CI Upper"],

            "Retention Rate (%)": retention_stats["Mean"],
            "Retention Std": retention_stats["Std"],
            "Retention CI Lower": retention_stats["CI Lower"],
            "Retention CI Upper": retention_stats["CI Upper"],

            "Average Discount Cost":
                group["AverageDiscountCost"].mean(),

            "Average Discount (%)":
                group["AverageDiscountPercent"].mean() * 100
        })

    summary_df = pd.DataFrame(summary)

    print("\n" + "=" * 70)
    print("100-TRIAL STATISTICAL RESULTS")
    print("=" * 70)

    for _, row in summary_df.iterrows():

        print(f"\nAgent: {row['Agent']}")
        print("-" * 60)

        print(f"Trials: {row['Trials']}")

        print(
            f"Average Reward: "
            f"{row['Average Reward']:.4f}"
        )

        print(
            f"Reward 95% CI: "
            f"[{row['Reward CI Lower']:.4f}, "
            f"{row['Reward CI Upper']:.4f}]"
        )

        print(
            f"Retention Rate: "
            f"{row['Retention Rate (%)']:.4f}%"
        )

        print(
            f"Retention 95% CI: "
            f"[{row['Retention CI Lower']:.4f}, "
            f"{row['Retention CI Upper']:.4f}]"
        )

        print(
            f"Average Discount Cost: "
            f"{row['Average Discount Cost']:.4f}"
        )

        print(
            f"Average Discount: "
            f"{row['Average Discount (%)']:.4f}%"
        )

    results_df.to_csv(
        RESULTS_DIR / "agent_trial_results_100.csv",
        index=False
    )

    summary_df.to_csv(
        RESULTS_DIR / "agent_comparison_100.csv",
        index=False
    )

    print("\n" + "=" * 70)
    print("Extended evaluation completed successfully.")
    print(f"Total trial records: {len(results_df)}")
    print(f"Results saved in: {RESULTS_DIR}")

    return results_df, summary_df


if __name__ == "__main__":
    run_extended_evaluation()