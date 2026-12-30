from pathlib import Path

import pandas as pd

from src.preprocess import (
    load_data,
    prepare_data
)

from src.threshold_analysis import (
    build_lr_pipeline,
    evaluate_threshold
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

RESULTS_DIR = PROJECT_ROOT / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def run_test_evaluation():

    print("=" * 75)
    print("TEST SET THRESHOLD EVALUATION")
    print("=" * 75)

    print("\nLoading dataset...")

    df = load_data()

    (
        X_train,
        X_test,
        y_train,
        y_test,
        _
    ) = prepare_data(df)

    print(f"Training records: {len(X_train)}")
    print(f"Testing records: {len(X_test)}")

    print("\nTest class distribution:")

    print(y_test.value_counts())

    # Load thresholds selected using training OOF predictions
    threshold_file = (
        RESULTS_DIR / "best_thresholds_oof.csv"
    )

    if not threshold_file.exists():
        raise FileNotFoundError(
            "Run threshold_analysis.py first."
        )

    selected_thresholds = pd.read_csv(
        threshold_file
    ).set_index("Model")["Threshold"].to_dict()

    configurations = {
        "Standard LR": None,
        "Balanced LR": "balanced"
    }

    results = []

    for model_name, class_weight in configurations.items():

        print("\n" + "-" * 75)

        print(f"Training {model_name}...")

        pipeline = build_lr_pipeline(
            class_weight=class_weight
        )

        # Fit using the complete training dataset
        pipeline.fit(
            X_train,
            y_train
        )

        # Generate test-set probabilities
        probabilities = pipeline.predict_proba(
            X_test
        )[:, 1]

        selected = selected_thresholds[model_name]

        thresholds = {
            "Default": 0.50,
            "Validation-selected": selected
        }

        for threshold_type, threshold in thresholds.items():

            metrics = evaluate_threshold(
                y_test,
                probabilities,
                threshold
            )

            results.append({
                "Model": model_name,
                "Threshold Type": threshold_type,
                **metrics
            })

            print(
                f"\nThreshold: {threshold:.2f}"
            )

            print(
                f"Accuracy: {metrics['Accuracy']:.4f}"
            )

            print(
                f"Precision: {metrics['Precision']:.4f}"
            )

            print(
                f"Recall: {metrics['Recall']:.4f}"
            )

            print(
                f"F1-score: {metrics['F1']:.4f}"
            )

            print(
                f"False Positives: "
                f"{metrics['False Positives']}"
            )

            print(
                f"False Negatives: "
                f"{metrics['False Negatives']}"
            )

            print(
                f"True Positives: "
                f"{metrics['True Positives']}"
            )

    results_df = pd.DataFrame(results)

    baseline = results_df.loc[
        (results_df["Model"] == "Standard LR")
        & (results_df["Threshold Type"] == "Default")
    ].iloc[0]

    results_df["FN Reduction"] = (
        baseline["False Negatives"]
        - results_df["False Negatives"]
    )

    if baseline["False Negatives"] > 0:

        results_df["FN Reduction (%)"] = (
            results_df["FN Reduction"]
            / baseline["False Negatives"]
            * 100
        )

    results_df["Additional FP"] = (
        results_df["False Positives"]
        - baseline["False Positives"]
    )

    print("\n" + "=" * 75)
    print("FINAL TEST SET COMPARISON")
    print("=" * 75)

    print(
        results_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    output_path = (
        RESULTS_DIR / "threshold_test_results.csv"
    )

    results_df.to_csv(
        output_path,
        index=False
    )

    print("\nTest evaluation completed successfully.")

    print(f"Results saved in: {output_path}")

    return results_df


if __name__ == "__main__":
    run_test_evaluation()