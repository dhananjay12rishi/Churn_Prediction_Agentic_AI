import pandas as pd
import numpy as np

from src.discount_agent import (
    simulate_retention_response,
    calculate_expected_reward,
    DISCOUNT_LEVELS
)


def classify_risk(churn_probability):
    """
    Assign a churn-risk band using fixed thresholds.
    """

    if churn_probability < 0.30:
        return "Low"

    if churn_probability < 0.50:
        return "Medium"

    if churn_probability < 0.70:
        return "High"

    return "Very High"


def rule_based_discount(churn_probability):
    """
    Select a fixed discount based on churn-risk band.
    """

    if churn_probability < 0.30:
        return 0.00

    if churn_probability < 0.50:
        return 0.05

    if churn_probability < 0.70:
        return 0.10

    return 0.20


def run_rule_based_agent(customer_data):
    """
    Apply the rule-based retention strategy
    to every customer.
    """

    data = customer_data.copy()

    data["RiskBand"] = data[
        "ChurnProbability"
    ].apply(classify_risk)

    data["Discount"] = data[
        "ChurnProbability"
    ].apply(rule_based_discount)

    data["RetentionProbability"] = data.apply(
        lambda row: simulate_retention_response(
            row["ChurnProbability"],
            row["Discount"]
        ),
        axis=1
    )

    data["DiscountCost"] = (
        data["Discount"]
        * data["CLVProxy"]
    )

    data["ExpectedReward"] = (
        data["RetentionProbability"]
        * data["CLVProxy"]
        - data["DiscountCost"]
    )

    data["Agent"] = "Rule-Based"

    return data


def run_optimization_agent(customer_data):
    """
    Select the discount that maximizes expected reward
    for each customer.
    """

    data = customer_data.copy()

    best_discounts = []
    best_retentions = []
    best_rewards = []

    for _, row in data.iterrows():

        best_discount = 0.00
        customer_best_retention = 0.00
        customer_best_reward = float("-inf")

        for discount in DISCOUNT_LEVELS:

            retention_probability = (
                simulate_retention_response(
                    row["ChurnProbability"],
                    discount
                )
            )

            reward = calculate_expected_reward(
                row["CLVProxy"],
                retention_probability,
                discount
            )

            if reward > customer_best_reward:
                customer_best_reward = reward
                best_discount = discount
                customer_best_retention = retention_probability

        best_discounts.append(best_discount)
        best_retentions.append(customer_best_retention)
        best_rewards.append(customer_best_reward)

    data["Discount"] = best_discounts
    data["RetentionProbability"] = best_retentions
    data["ExpectedReward"] = best_rewards

    data["DiscountCost"] = (
        data["Discount"] * data["CLVProxy"]
    )

    data["Agent"] = "Optimization"

    return data


class ContextualBanditAgent:
    """
    Thompson Sampling contextual bandit.

    Each risk band maintains Beta-distribution beliefs
    for each available discount action.
    """

    def __init__(self, discounts=None, random_state=42):

        if discounts is None:
            discounts = np.array(
                [0.00, 0.05, 0.10, 0.15, 0.20]
            )

        self.discounts = np.array(discounts)

        self.random_state = random_state
        self.rng = np.random.default_rng(
            random_state
        )

        self.risk_bands = [
            "Low",
            "Medium",
            "High",
            "Very High"
        ]

        self.alpha = {
            band: np.ones(len(self.discounts))
            for band in self.risk_bands
        }

        self.beta = {
            band: np.ones(len(self.discounts))
            for band in self.risk_bands
        }

    def select_discount(self, risk_band):

        sampled_values = self.rng.beta(
            self.alpha[risk_band],
            self.beta[risk_band]
        )

        action_index = np.argmax(
            sampled_values
        )

        return self.discounts[action_index]

    def update(self, risk_band, discount, success):

        action_index = np.where(
            self.discounts == discount
        )[0][0]

        if success:
            self.alpha[risk_band][action_index] += 1
        else:
            self.beta[risk_band][action_index] += 1


def run_contextual_bandit_agent(
    customer_data,
    episodes=10
):
    """
    Train and evaluate the contextual bandit
    using repeated stochastic customer interactions.
    """

    data = customer_data.copy()

    data["RiskBand"] = data[
        "ChurnProbability"
    ].apply(classify_risk)

    bandit = ContextualBanditAgent(
        random_state=42
    )

    learning_history = []

    for episode in range(episodes):

        episode_rewards = []
        episode_successes = []

        for _, row in data.iterrows():

            risk_band = row["RiskBand"]

            discount = bandit.select_discount(
                risk_band
            )

            retention_probability = (
                simulate_retention_response(
                    row["ChurnProbability"],
                    discount
                )
            )

            reward = calculate_expected_reward(
                row["CLVProxy"],
                retention_probability,
                discount
            )

            success = (
                bandit.rng.random()
                < retention_probability
            )

            bandit.update(
                risk_band,
                discount,
                success
            )

            episode_rewards.append(reward)
            episode_successes.append(success)

        learning_history.append(
            {
                "Episode": episode + 1,
                "AverageReward": np.mean(
                    episode_rewards
                ),
                "SuccessRate": np.mean(
                    episode_successes
                )
            }
        )

    # Final decision pass after learning
    final_discounts = []
    final_retentions = []
    final_rewards = []

    for _, row in data.iterrows():

        risk_band = row["RiskBand"]

        sampled_values = bandit.rng.beta(
            bandit.alpha[risk_band],
            bandit.beta[risk_band]
        )

        action_index = np.argmax(
            sampled_values
        )

        discount = bandit.discounts[
            action_index
        ]

        retention_probability = (
            simulate_retention_response(
                row["ChurnProbability"],
                discount
            )
        )

        reward = calculate_expected_reward(
            row["CLVProxy"],
            retention_probability,
            discount
        )

        final_discounts.append(discount)
        final_retentions.append(
            retention_probability
        )
        final_rewards.append(reward)

    data["Discount"] = final_discounts

    data["RetentionProbability"] = (
        final_retentions
    )

    data["ExpectedReward"] = final_rewards

    data["DiscountCost"] = (
        data["Discount"]
        * data["CLVProxy"]
    )

    data["Agent"] = "Contextual Bandit"

    learning_history = pd.DataFrame(
        learning_history
    )

    return data, learning_history