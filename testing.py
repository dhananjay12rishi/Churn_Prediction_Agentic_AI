import os
import numpy as np
import pandas as pd

from src.preprocess import (
    load_data,
    prepare_data,
    preprocess_train_test
)
from src.ml_models import build_models
from src.discount_agent import (
    DISCOUNT_LEVELS,
    prepare_agentic_dataset
)
from src.agentic_ai_models import (
    run_rule_based_agent,
    run_optimization_agent,
    run_contextual_bandit_agent
)


PROJECT_ROOT = os.path.dirname(__file__)

DATA_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "raw",
    "WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

AGENTIC_PATH = os.path.join(
    PROJECT_ROOT,
    "results",
    "agentic",
    "customer_churn_probabilities.csv"
)


def test_dataset():

    df = load_data()

    assert df.shape == (7043, 21)
    assert df["customerID"].is_unique
    assert df["Churn"].isin(["Yes", "No"]).all()

    print("PASS: Dataset integrity")


def test_preprocessing():

    df = load_data()

    (
        X_train,
        X_test,
        y_train,
        y_test,
        test_customer_info
    ) = prepare_data(df)

    (
        X_train_processed,
        X_test_processed,
        preprocessor
    ) = preprocess_train_test(
        X_train,
        X_test
    )

    assert len(X_train) == 5634
    assert len(X_test) == 1409

    assert X_train_processed.shape == (5634, 31)
    assert X_test_processed.shape == (1409, 31)

    assert not np.isnan(X_train_processed).any()
    assert not np.isnan(X_test_processed).any()

    assert np.isfinite(X_train_processed).all()
    assert np.isfinite(X_test_processed).all()

    assert set(y_train.unique()) == {0, 1}
    assert set(y_test.unique()) == {0, 1}

    assert len(test_customer_info) == 1409
    assert "customerID" in test_customer_info.columns

    print("PASS: Preprocessing")


def test_models():

    models = build_models()

    expected_models = {
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "SVM (RBF)",
        "MLP Neural Network"
    }

    assert set(models.keys()) == expected_models
    assert len(models) == 5

    print("PASS: Five ML models")


def test_saved_models():

    model_names = [
        "logistic_regression.joblib",
        "decision_tree.joblib",
        "random_forest.joblib",
        "svm_rbf.joblib",
        "mlp_neural_network.joblib"
    ]

    for filename in model_names:

        path = os.path.join(
            PROJECT_ROOT,
            "results",
            "models",
            filename
        )

        assert os.path.exists(path)

    print("PASS: Saved model artifacts")


def test_churn_probabilities():

    assert os.path.exists(AGENTIC_PATH)

    df = pd.read_csv(AGENTIC_PATH)

    assert len(df) == 1409

    assert "ChurnProbability" in df.columns

    assert df["ChurnProbability"].between(0, 1).all()

    assert df["customerID"].is_unique

    assert not df["ChurnProbability"].isna().any()

    print("PASS: Churn probabilities")


def test_agents():

    customer_data = pd.read_csv(
        AGENTIC_PATH
    )

    customer_data = prepare_agentic_dataset(
        customer_data
    )

    rule_results = run_rule_based_agent(
        customer_data
    )

    optimization_results = run_optimization_agent(
        customer_data
    )

    bandit_results, learning_history = run_contextual_bandit_agent(
        customer_data,
        episodes=10
    )

    common_columns = {
        "customerID",
        "ChurnProbability",
        "CLVProxy",
        "Discount",
        "RetentionProbability",
        "ExpectedReward",
        "DiscountCost",
        "Agent"
    }

    for results in [
        rule_results,
        optimization_results,
        bandit_results
    ]:

        assert len(results) == 1409
        assert common_columns.issubset(
            results.columns
        )

        assert results["Discount"].isin(
            DISCOUNT_LEVELS
        ).all()

        assert results["RetentionProbability"].between(
            0,
            1
        ).all()

        assert np.isfinite(
            results["ExpectedReward"]
        ).all()

        assert np.isfinite(
            results["DiscountCost"]
        ).all()

    # Risk segmentation is explicitly used by
    # the Rule-Based and Contextual Bandit agents.
    assert "RiskBand" in rule_results.columns
    assert "RiskBand" in bandit_results.columns

    assert len(learning_history) == 10

    print("PASS: Three-agent system")


def test_output_artifacts():

    required_files = [
        "results/agentic/agent_comparison.csv",
        "results/agentic/rule_based_decisions.csv",
        "results/agentic/optimization_decisions.csv",
        "results/agentic/contextual_bandit_decisions.csv",
        "results/agentic/bandit_learning_history.csv",
        "results/agentic/agent_reward_comparison.png",
        "results/agentic/bandit_learning_curve.png",
        "results/agentic/discount_distribution.png"
    ]

    for relative_path in required_files:

        path = os.path.join(
            PROJECT_ROOT,
            relative_path
        )

        assert os.path.exists(path)

    print("PASS: Output artifacts")


def main():

    print("\n" + "=" * 70)
    print("PROJECT TEST SUITE")
    print("=" * 70)

    test_dataset()
    test_preprocessing()
    test_models()
    test_saved_models()
    test_churn_probabilities()
    test_agents()
    test_output_artifacts()

    print("\n" + "=" * 70)
    print("ALL TESTS PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()