
import os

from src.train_models import train_all_models
from src.cross_validation import run_cross_validation
from src.feature_analysis import analyze_feature_importance
from src.visualize_results import generate_visualizations
from src.evaluate_agents import main as evaluate_agents
from src.visualize_agents import main as visualize_agents

from src.preprocess import (
    load_data,
    prepare_data
)


PROJECT_ROOT = os.path.dirname(__file__)

AGENTIC_DIR = os.path.join(
    PROJECT_ROOT,
    "results",
    "agentic"
)


def generate_churn_probabilities(
    trained_models,
    preprocessor,
    test_customer_info
):
    """Generate churn probabilities using the trained Logistic Regression model."""

    selected_model = trained_models[
        "Logistic Regression"
    ]

    df = load_data()

    (
        _,
        X_test,
        _,
        _,
        _
    ) = prepare_data(df)

    X_test_processed = preprocessor.transform(
        X_test
    )

    churn_probabilities = selected_model.predict_proba(
        X_test_processed
    )[:, 1]

    customer_decisions = test_customer_info.copy()

    customer_decisions[
        "ChurnProbability"
    ] = churn_probabilities

    customer_decisions = customer_decisions[
        [
            "customerID",
            "Contract",
            "MonthlyCharges",
            "tenure",
            "Churn",
            "ChurnProbability"
        ]
    ]

    os.makedirs(
        AGENTIC_DIR,
        exist_ok=True
    )

    output_path = os.path.join(
        AGENTIC_DIR,
        "customer_churn_probabilities.csv"
    )

    customer_decisions.to_csv(
        output_path,
        index=False
    )

    return customer_decisions


def main():

    print("\n" + "=" * 70)
    print("TELECOM CHURN — END-TO-END PROJECT")
    print("=" * 70)

    os.makedirs(
        AGENTIC_DIR,
        exist_ok=True
    )

    # STEP 1
    print(
        "\n[1/7] Training and evaluating ML models..."
    )

    (
        results_df,
        confusion_matrices,
        predictions,
        probabilities,
        trained_models,
        preprocessor,
        test_customer_info,
        y_test
    ) = train_all_models()

    print("\nBest ML model by F1:")

    print(
        results_df.iloc[0][
            ["Model", "F1", "ROC-AUC"]
        ].to_string()
    )

    # STEP 2
    print(
        "\n[2/7] Running cross-validation..."
    )

    cv_results = run_cross_validation()

    print("\nCross-validation completed.")

    # STEP 3
    print(
        "\n[3/7] Running feature analysis..."
    )

    feature_analysis = analyze_feature_importance(
        trained_models,
        preprocessor
    )

    print("Feature analysis completed.")

    # STEP 4
    print(
        "\n[4/7] Generating ML visualizations..."
    )

    generate_visualizations(
        results_df,
        probabilities,
        confusion_matrices,
        feature_analysis,
        y_test
    )

    # STEP 5
    print(
        "\n[5/7] Generating churn probabilities..."
    )

    generate_churn_probabilities(
        trained_models,
        preprocessor,
        test_customer_info
    )

    print("Churn probabilities generated.")

    # STEP 6
    print(
        "\n[6/7] Running agentic retention system..."
    )

    agent_comparison = evaluate_agents()

    print("\nAgent comparison:")

    print(
        agent_comparison.to_string(
            index=False
        )
    )

    # STEP 7
    print(
        "\n[7/7] Generating agentic visualizations..."
    )

    visualize_agents()

    # FINAL CONCLUSION

    best_ml_model = results_df.iloc[0]["Model"]

    best_agent = agent_comparison.loc[
        agent_comparison[
            "AverageRewardPerCustomer"
        ].idxmax(),
        "Agent"
    ]

    print("\n" + "=" * 70)
    print("FINAL PROJECT CONCLUSION")
    print("=" * 70)

    print(
        f"\nBest ML model by F1: "
        f"{best_ml_model}"
    )

    print(
        f"Best retention strategy by "
        f"average economic reward: "
        f"{best_agent}"
    )

    print("\nProject outputs available in:")

    print("  results/models/")
    print("  results/predictions/")
    print("  results/figures/")
    print("  results/agentic/")

    print(
        "\nEnd-to-end execution completed successfully."
    )

    return {
        "ml_results": results_df,
        "cv_results": cv_results,
        "agent_comparison": agent_comparison,
        "best_ml_model": best_ml_model,
        "best_agent": best_agent
    }


if __name__ == "__main__":
    main()

