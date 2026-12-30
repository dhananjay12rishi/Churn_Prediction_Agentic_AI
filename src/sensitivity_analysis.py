from pathlib import Path

import numpy as np
import pandas as pd

from src.discount_agent import (
    load_customer_data,
    simulate_retention_response,
    calculate_clv_proxy,
    calculate_expected_reward
)


BASE_DIR = Path(__file__).resolve().parent.parent

RESULTS_DIR = BASE_DIR / "results" / "agentic"


SCENARIOS = {
    "Original": (0.35, 8.0, 12, 3),
    "No Response": (0.00, 8.0, 12, 3),
    "Low Response": (0.20, 8.0, 12, 3),
    "High Response": (0.50, 8.0, 12, 3),
    "Low Sensitivity": (0.35, 4.0, 12, 3),
    "High Sensitivity": (0.35, 12.0, 12, 3),
    "Conservative CLV": (0.35, 8.0, 9, 2),
    "Optimistic CLV": (0.35, 8.0, 15, 4)
}


DECISION_FILES = {
    "Rule-Based": "rule_based_decisions.csv",
    "Optimization": "optimization_decisions.csv",
    "Contextual Bandit": "contextual_bandit_decisions.csv"
}


def calculate_scenario_clv(
    monthly_charges,
    tenure,
    initial_months,
    minimum_months
):

    remaining_tenure = np.maximum(
        initial_months - tenure / 6,
        minimum_months
    )

    return monthly_charges * remaining_tenure


def calculate_scenario_retention(
    churn_probability,
    discount,
    response_parameter,
    sensitivity
):

    base_retention = 1.0 - churn_probability

    maximum_lift = (
        response_parameter * churn_probability
    )

    discount_effect = maximum_lift * (
        1.0 - np.exp(-sensitivity * discount)
    )

    return np.clip(
        base_retention + discount_effect,
        0.0,
        1.0
    )


def load_fixed_decisions(customer_data):

    strategies = {
        "No Discount": np.zeros(len(customer_data))
    }

    for agent_name, filename in DECISION_FILES.items():

        data = pd.read_csv(
            RESULTS_DIR / filename
        )

        if len(data) != len(customer_data):
            raise ValueError(
                f"Customer count mismatch: {agent_name}"
            )

        if (
            "customerID" in data.columns
            and "customerID" in customer_data.columns
        ):
            if not data["customerID"].equals(
                customer_data["customerID"]
            ):
                raise ValueError(
                    f"Customer order mismatch: {agent_name}"
                )

        for column in [
            "ChurnProbability",
            "MonthlyCharges",
            "tenure"
        ]:

            np.testing.assert_allclose(
                data[column].to_numpy(dtype=float),
                customer_data[column].to_numpy(dtype=float),
                rtol=1e-9,
                atol=1e-9
            )

        discounts = data["Discount"].to_numpy(
            dtype=float
        )

        valid_discounts = np.array([
            0.00, 0.05, 0.10, 0.15, 0.20
        ])

        if not np.isin(
            discounts,
            valid_discounts
        ).all():
            raise ValueError(
                f"Invalid discounts: {agent_name}"
            )

        strategies[agent_name] = discounts

    return strategies


def run_sensitivity_analysis():

    print("=" * 75)
    print("RETENTION POLICY SENSITIVITY ANALYSIS")
    print("=" * 75)

    customer_data = load_customer_data()

    if len(customer_data) != 1409:
        raise ValueError("Unexpected customer count.")

    churn = customer_data[
        "ChurnProbability"
    ].to_numpy(dtype=float)

    monthly_charges = customer_data[
        "MonthlyCharges"
    ].to_numpy(dtype=float)

    tenure = customer_data[
        "tenure"
    ].to_numpy(dtype=float)

    if not np.isfinite(
        np.column_stack([
            churn,
            monthly_charges,
            tenure
        ])
    ).all():
        raise ValueError("Invalid customer data.")

    if np.any((churn < 0) | (churn > 1)):
        raise ValueError("Invalid churn probabilities.")

    strategies = load_fixed_decisions(
        customer_data
    )

    print(f"\nCustomers: {len(customer_data)}")
    print(f"Scenarios: {len(SCENARIOS)}")
    print(f"Strategies: {len(strategies)}")

    results = []

    for scenario, parameters in SCENARIOS.items():

        (
            response_parameter,
            sensitivity,
            initial_months,
            minimum_months
        ) = parameters

        print("\n" + "=" * 75)
        print(f"Scenario: {scenario}")
        print("=" * 75)

        clv = calculate_scenario_clv(
            monthly_charges,
            tenure,
            initial_months,
            minimum_months
        )

        baseline_retention = 1.0 - churn

        baseline_reward = np.mean(
            baseline_retention * clv
        )

        if scenario == "Original":

            np.testing.assert_allclose(
                clv,
                calculate_clv_proxy(
                    monthly_charges,
                    tenure
                )
            )

        for agent_name, discounts in strategies.items():

            retention = calculate_scenario_retention(
                churn,
                discounts,
                response_parameter,
                sensitivity
            )

            reward = calculate_expected_reward(
                clv,
                retention,
                discounts
            )

            discount_cost = discounts * clv

            if scenario == "Original":

                original_retention = (
                    simulate_retention_response(
                        churn,
                        discounts
                    )
                )

                np.testing.assert_allclose(
                    retention,
                    original_retention
                )

                if agent_name != "No Discount":

                    original_data = pd.read_csv(
                        RESULTS_DIR /
                        DECISION_FILES[agent_name]
                    )

                    np.testing.assert_allclose(
                        reward,
                        original_data[
                            "ExpectedReward"
                        ].to_numpy(dtype=float),
                        rtol=1e-9,
                        atol=1e-9
                    )

            if scenario == "No Response":

                np.testing.assert_allclose(
                    retention,
                    baseline_retention
                )

            average_reward = np.mean(reward)

            retention_percent = (
                np.mean(retention) * 100
            )

            reward_gain = (
                average_reward - baseline_reward
            )

            retention_gain = (
                np.mean(
                    retention - baseline_retention
                ) * 100
            )

            results.append({
                "Scenario": scenario,
                "Agent": agent_name,
                "ResponseParameter": response_parameter,
                "Sensitivity": sensitivity,
                "InitialMonths": initial_months,
                "MinimumMonths": minimum_months,
                "AverageExpectedReward": average_reward,
                "ExpectedRetentionPercent":
                    retention_percent,
                "AverageDiscountCost":
                    np.mean(discount_cost),
                "AverageDiscountPercent":
                    np.mean(discounts) * 100,
                "RewardGainVsNoDiscount":
                    reward_gain,
                "RetentionGainPercentagePoints":
                    retention_gain
            })

            print(
                f"{agent_name:<20} | "
                f"Reward: {average_reward:.4f} | "
                f"Retention: {retention_percent:.4f}% | "
                f"Reward gain: {reward_gain:.4f}"
            )

    results_df = pd.DataFrame(results)

    if len(results_df) != 32:
        raise ValueError("Unexpected result count.")

    reward_summary = results_df.pivot(
        index="Scenario",
        columns="Agent",
        values="AverageExpectedReward"
    ).reindex(list(SCENARIOS))

    retention_summary = results_df.pivot(
        index="Scenario",
        columns="Agent",
        values="ExpectedRetentionPercent"
    ).reindex(list(SCENARIOS))

    reward_gain_summary = results_df.pivot(
        index="Scenario",
        columns="Agent",
        values="RewardGainVsNoDiscount"
    ).reindex(list(SCENARIOS))

    print("\n" + "=" * 75)
    print("EXPECTED ECONOMIC REWARD COMPARISON")
    print("=" * 75)

    print(
        reward_summary.to_string(
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\n" + "=" * 75)
    print("EXPECTED RETENTION RATE COMPARISON (%)")
    print("=" * 75)

    print(
        retention_summary.to_string(
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\n" + "=" * 75)
    print("ECONOMIC REWARD GAIN VS NO DISCOUNT")
    print("=" * 75)

    print(
        reward_gain_summary.to_string(
            float_format=lambda x: f"{x:.4f}"
        )
    )

    results_df.to_csv(
        RESULTS_DIR / "sensitivity_analysis.csv",
        index=False
    )

    reward_summary.to_csv(
        RESULTS_DIR / "sensitivity_reward_summary.csv"
    )

    retention_summary.to_csv(
        RESULTS_DIR / "sensitivity_retention_summary.csv"
    )

    reward_gain_summary.to_csv(
        RESULTS_DIR / "sensitivity_reward_gain.csv"
    )

    print("\n" + "=" * 75)
    print("Sensitivity analysis completed successfully.")
    print("Original simulator calculations verified.")
    print(f"Total experimental combinations: {len(results_df)}")
    print(f"Results saved in: {RESULTS_DIR}")

    return results_df


if __name__ == "__main__":
    run_sensitivity_analysis()