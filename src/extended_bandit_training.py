from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd

from src.agentic_ai_models import (
    ContextualBanditAgent,
    classify_risk
)

from src.discount_agent import (
    load_customer_data,
    prepare_agentic_dataset,
    simulate_retention_response,
    calculate_expected_reward,
    DISCOUNT_LEVELS
)

from src.retention_statistics import calculate_statistics


BASE_DIR = Path(__file__).resolve().parent.parent

RESULTS_DIR = BASE_DIR / "results" / "agentic"

CHECKPOINTS = [10, 25, 50, 100]

TRAINING_SEEDS = [42] + list(range(1001, 1020))

MAX_EPISODES = max(CHECKPOINTS)


def evaluate_checkpoint(
    bandit,
    risk_bands,
    churn_probabilities,
    clv
):
    """
    Evaluate a copy of the trained bandit without
    affecting its subsequent learning sequence.
    """

    evaluation_bandit = deepcopy(bandit)

    discounts = np.array([
        evaluation_bandit.select_discount(band)
        for band in risk_bands
    ])

    retention_probabilities = simulate_retention_response(
        churn_probabilities,
        discounts
    )

    expected_rewards = calculate_expected_reward(
        clv,
        retention_probabilities,
        discounts
    )

    discount_costs = discounts * clv

    metrics = {
        "AverageExpectedReward":
            np.mean(expected_rewards),

        "ExpectedRetentionPercent":
            np.mean(retention_probabilities) * 100,

        "AverageDiscountCost":
            np.mean(discount_costs),

        "AverageDiscountPercent":
            np.mean(discounts) * 100
    }

    return metrics, discounts


def train_single_seed(
    seed,
    risk_bands,
    churn_probabilities,
    clv,
    response_table
):
    """Train one independent contextual bandit."""

    bandit = ContextualBanditAgent(
        discounts=DISCOUNT_LEVELS,
        random_state=seed
    )

    discount_indices = {
        float(discount): index
        for index, discount in enumerate(DISCOUNT_LEVELS)
    }

    checkpoint_results = []

    for episode in range(1, MAX_EPISODES + 1):

        for index, band in enumerate(risk_bands):

            discount = bandit.select_discount(band)

            action_index = discount_indices[float(discount)]

            retention_probability = response_table[
                index,
                action_index
            ]

            success = (
                bandit.rng.random()
                < retention_probability
            )

            bandit.update(
                band,
                discount,
                success
            )

        if episode in CHECKPOINTS:

            metrics, discounts = evaluate_checkpoint(
                bandit,
                risk_bands,
                churn_probabilities,
                clv
            )

            if seed == 42 and episode == 10:

                original = pd.read_csv(
                    RESULTS_DIR /
                    "contextual_bandit_decisions.csv"
                )

                np.testing.assert_allclose(
                    discounts,
                    original["Discount"].to_numpy(),
                    rtol=0,
                    atol=1e-12
                )

                print(
                    "Original 10-episode discount decisions "
                    "reproduced successfully."
                )

            checkpoint_results.append({
                "Seed": seed,
                "Episodes": episode,
                "TrainingInteractions":
                    episode * len(risk_bands),
                **metrics
            })

            print(
                f"Seed: {seed} | "
                f"Episodes: {episode} | "
                f"Reward: "
                f"{metrics['AverageExpectedReward']:.4f} | "
                f"Retention: "
                f"{metrics['ExpectedRetentionPercent']:.4f}%"
            )

    return checkpoint_results


def summarize_results(results_df):

    metrics = [
        "AverageExpectedReward",
        "ExpectedRetentionPercent",
        "AverageDiscountCost",
        "AverageDiscountPercent"
    ]

    summary = []

    for episode, group in results_df.groupby("Episodes"):

        if len(group) != len(TRAINING_SEEDS):
            raise ValueError(
                "Unexpected number of training runs."
            )

        for metric in metrics:

            statistics = calculate_statistics(
                group[metric]
            )

            summary.append({
                "Episodes": episode,
                "Metric": metric,
                "Training Seeds": statistics["Trials"],
                "Mean": statistics["Mean"],
                "Std": statistics["Std"],
                "Standard Error":
                    statistics["Standard Error"],
                "CI Lower": statistics["CI Lower"],
                "CI Upper": statistics["CI Upper"]
            })

    return pd.DataFrame(summary)


def run_extended_bandit_training():

    print("=" * 70)
    print("EXTENDED CONTEXTUAL BANDIT TRAINING")
    print("=" * 70)

    customer_data = load_customer_data()

    customer_data = prepare_agentic_dataset(
        customer_data
    )

    if len(customer_data) != 1409:
        raise ValueError("Unexpected customer count.")

    churn_probabilities = customer_data[
        "ChurnProbability"
    ].to_numpy(dtype=float)

    clv = customer_data[
        "CLVProxy"
    ].to_numpy(dtype=float)

    if not np.isfinite(clv).all():
        raise ValueError("Invalid CLV values.")

    if not (
        np.isfinite(churn_probabilities).all()
        and np.all(churn_probabilities >= 0)
        and np.all(churn_probabilities <= 1)
    ):
        raise ValueError("Invalid churn probabilities.")

    risk_bands = [
        classify_risk(probability)
        for probability in churn_probabilities
    ]

    # Precompute response probabilities for efficiency.
    response_table = simulate_retention_response(
        churn_probabilities[:, None],
        DISCOUNT_LEVELS[None, :]
    )

    print(f"\nCustomers: {len(customer_data)}")
    print(f"Training seeds: {len(TRAINING_SEEDS)}")
    print(f"Checkpoints: {CHECKPOINTS}")

    print(
        f"Total training interactions: "
        f"{len(customer_data) * MAX_EPISODES * len(TRAINING_SEEDS):,}"
    )

    all_results = []

    for number, seed in enumerate(TRAINING_SEEDS, start=1):

        print("\n" + "-" * 70)

        print(
            f"Training run {number}/{len(TRAINING_SEEDS)}"
        )

        seed_results = train_single_seed(
            seed,
            risk_bands,
            churn_probabilities,
            clv,
            response_table
        )

        all_results.extend(seed_results)

    results_df = pd.DataFrame(all_results)

    if len(results_df) != 80:
        raise ValueError("Unexpected checkpoint count.")

    summary_df = summarize_results(results_df)

    results_df.to_csv(
        RESULTS_DIR / "extended_bandit_results.csv",
        index=False
    )

    summary_df.to_csv(
        RESULTS_DIR / "extended_bandit_summary.csv",
        index=False
    )

    print("\n" + "=" * 70)
    print("EXTENDED BANDIT STATISTICAL SUMMARY")
    print("=" * 70)

    for episode, group in summary_df.groupby("Episodes"):

        print(f"\nLearning Episodes: {episode}")
        print("-" * 60)

        for _, row in group.iterrows():

            print(
                f"{row['Metric']}: "
                f"{row['Mean']:.4f} | "
                f"95% CI: "
                f"[{row['CI Lower']:.4f}, "
                f"{row['CI Upper']:.4f}]"
            )

    print("\n" + "=" * 70)
    print("Extended bandit training completed successfully.")
    print(f"Total checkpoint records: {len(results_df)}")
    print(f"Results saved in: {RESULTS_DIR}")

    return results_df, summary_df


if __name__ == "__main__":
    run_extended_bandit_training()