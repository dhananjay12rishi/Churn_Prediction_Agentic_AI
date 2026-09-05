import numpy as np
import pandas as pd

from src.discount_agent import (
    load_customer_data,
    prepare_agentic_dataset,
    calculate_expected_reward,
    simulate_retention_response
)

from src.agentic_ai_models import (
    run_rule_based_agent,
    run_optimization_agent,
    run_contextual_bandit_agent
)


RANDOM_STATE = 42
N_TRIALS = 20


def simulate_agent_trial(decisions, rng):
    """
    Simulate stochastic retention outcomes for one
    agent decision set.
    """

    data = decisions.copy()

    retained = []

    for _, row in data.iterrows():

        retention_probability = (
            row["RetentionProbability"]
        )

        retained.append(
            rng.random()
            < retention_probability
        )

    data["Retained"] = retained

    data["RealizedReward"] = np.where(
        data["Retained"],
        data["CLVProxy"] - data["DiscountCost"],
        -data["DiscountCost"]
    )

    return data


def evaluate_agent(
    agent_name,
    decisions,
    n_trials=N_TRIALS
):
    """
    Evaluate one agent over multiple stochastic trials.
    """

    trial_results = []

    for trial in range(1, n_trials + 1):

        rng = np.random.default_rng(
            RANDOM_STATE + trial
        )

        trial_data = simulate_agent_trial(
            decisions,
            rng
        )

        trial_results.append(
            {
                "Agent": agent_name,
                "Trial": trial,
                "AverageRewardPerCustomer":
                    trial_data[
                        "RealizedReward"
                    ].mean(),
                "RetentionRate":
                    trial_data[
                        "Retained"
                    ].mean(),
                "AverageDiscountCost":
                    trial_data[
                        "DiscountCost"
                    ].mean(),
                "AverageDiscountPercent":
                    trial_data[
                        "Discount"
                    ].mean()
            }
        )

    return pd.DataFrame(trial_results)


def main():

    print("\n" + "=" * 70)
    print("THREE-AGENT EVALUATION")
    print("=" * 70)

    customer_data = load_customer_data()

    customer_data = prepare_agentic_dataset(
        customer_data
    )

    print(
        f"\nCustomers evaluated: "
        f"{len(customer_data)}"
    )

    print("\nRunning Rule-Based Agent...")

    rule_based_decisions = (
        run_rule_based_agent(
            customer_data
        )
    )

    print("Running Optimization Agent...")

    optimization_decisions = (
        run_optimization_agent(
            customer_data
        )
    )

    print("Running Contextual Bandit Agent...")

    bandit_decisions, learning_history = (
        run_contextual_bandit_agent(
            customer_data,
            episodes=10
        )
    )

    print("\nRunning stochastic trials...")

    rule_results = evaluate_agent(
        "Rule-Based",
        rule_based_decisions
    )

    optimization_results = evaluate_agent(
        "Optimization",
        optimization_decisions
    )

    bandit_results = evaluate_agent(
        "Contextual Bandit",
        bandit_decisions
    )

    all_results = pd.concat(
        [
            rule_results,
            optimization_results,
            bandit_results
        ],
        ignore_index=True
    )

    summary = (
        all_results
        .groupby("Agent")
        [
            [
                "AverageRewardPerCustomer",
                "RetentionRate",
                "AverageDiscountCost",
                "AverageDiscountPercent"
            ]
        ]
        .mean()
        .reset_index()
    )

    output_directory = "results/agentic"

    rule_based_decisions.to_csv(
        f"{output_directory}/rule_based_decisions.csv",
        index=False
    )

    optimization_decisions.to_csv(
        f"{output_directory}/optimization_decisions.csv",
        index=False
    )

    bandit_decisions.to_csv(
        f"{output_directory}/contextual_bandit_decisions.csv",
        index=False
    )

    all_results.to_csv(
        f"{output_directory}/agent_trial_results.csv",
        index=False
    )

    summary.to_csv(
        f"{output_directory}/agent_comparison.csv",
        index=False
    )

    learning_history.to_csv(
        f"{output_directory}/bandit_learning_history.csv",
        index=False
    )

    print("\n" + "=" * 70)
    print("AGENT COMPARISON")
    print("=" * 70)

    print(
        summary.to_string(
            index=False
        )
    )

    print("\nEvaluation completed successfully.")

    return summary


if __name__ == "__main__":
    main()