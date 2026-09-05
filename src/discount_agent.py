
import os

import numpy as np

import pandas as pd


PROJECT_ROOT = os.path.dirname(
    os.path.dirname(__file__)
)

AGENTIC_DIR = os.path.join(
    PROJECT_ROOT,
    "results",
    "agentic"
)


DISCOUNT_LEVELS = np.array([
    0.00,
    0.05,
    0.10,
    0.15,
    0.20
])


def calculate_clv_proxy(
    monthly_charges,
    tenure
):
    """
    Calculate a simple CLV proxy.

    This is a heuristic business-value proxy,
    NOT a fitted lifetime-value or survival model.
    """

    assumed_remaining_tenure = np.maximum(
        12 - tenure / 6,
        3
    )

    clv = (
        monthly_charges
        * assumed_remaining_tenure
    )

    return clv


def calculate_base_retention_probability(
    churn_probability
):
    """
    Convert churn probability into baseline
    retention probability.
    """

    return 1.0 - churn_probability


def simulate_retention_response(
    churn_probability,
    discount
):
    """
    Simulate retention probability after applying
    a discount.

    IMPORTANT:
    This is a synthetic response model because the
    dataset does not contain historical
    discount -> retention outcomes.

    Assumption:
        Discounts reduce churn risk with diminishing returns.

    The same hidden response function is used as the
    ground truth for all agents.
    """

    base_retention = (
        1.0 - churn_probability
    )

    maximum_lift = (
        0.35 * churn_probability
    )

    discount_effect = (
        maximum_lift
        * (1.0 - np.exp(-8.0 * discount))
    )

    retention_probability = (
        base_retention
        + discount_effect
    )

    return np.clip(
        retention_probability,
        0.0,
        1.0
    )


def calculate_expected_reward(
    clv,
    retention_probability,
    discount
):
    """
    Calculate expected economic reward.

    Reward =
        expected retained value - discount cost
    """

    retained_value = (
        retention_probability
        * clv
    )

    discount_cost = (
        discount
        * clv
    )

    reward = (
        retained_value
        - discount_cost
    )

    return reward


def prepare_agentic_dataset(
    customer_data
):
    """
    Add CLV and baseline retention information
    to customer data.
    """

    data = customer_data.copy()

    data["CLVProxy"] = calculate_clv_proxy(
        data["MonthlyCharges"],
        data["tenure"]
    )

    data["BaseRetentionProbability"] = (
        calculate_base_retention_probability(
            data["ChurnProbability"]
        )
    )

    return data


def load_customer_data():
    """
    Load the real churn-probability dataset.
    """

    path = os.path.join(
        AGENTIC_DIR,
        "customer_churn_probabilities.csv"
    )

    if not os.path.exists(path):
        raise FileNotFoundError(
            "customer_churn_probabilities.csv not found. "
            "Run main.py first."
        )

    return pd.read_csv(path)
