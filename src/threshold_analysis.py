from pathlib import Path

import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict
)

from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from src.preprocess import (
    load_data,
    prepare_data,
    build_preprocessor
)


RANDOM_STATE = 42
N_SPLITS = 5

THRESHOLDS = [0.30, 0.40, 0.50, 0.60, 0.70]

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RESULTS_DIR = PROJECT_ROOT / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def build_lr_pipeline(class_weight=None):
    """
    Create a preprocessing and classification pipeline.
    """

    model = LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE,
        class_weight=class_weight
    )

    pipeline = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", model)
    ])

    return pipeline


def evaluate_threshold(y_true, probabilities, threshold):
    """
    Evaluate classification performance
    at a specified probability threshold.
    """

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "Threshold": threshold,

        "Accuracy": accuracy_score(
            y_true,
            predictions
        ),

        "Precision": precision_score(
            y_true,
            predictions,
            zero_division=0
        ),

        "Recall": recall_score(
            y_true,
            predictions,
            zero_division=0
        ),

        "F1": f1_score(
            y_true,
            predictions,
            zero_division=0
        ),

        "True Negatives": tn,
        "False Positives": fp,
        "False Negatives": fn,
        "True Positives": tp
    }


def run_threshold_analysis():

    print("=" * 70)
    print("THRESHOLD AND CLASS IMBALANCE ANALYSIS")
    print("=" * 70)

    print("\nLoading dataset...")

    df = load_data()

    X_train, _, y_train, _, _ = prepare_data(df)

    print(f"Training dataset: {X_train.shape}")

    print("\nTraining class distribution:")

    print(y_train.value_counts())

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    configurations = {
        "Standard LR": None,
        "Balanced LR": "balanced"
    }

    results = []

    for model_name, class_weight in configurations.items():

        print("\n" + "-" * 70)

        print(f"Evaluating {model_name}")

        pipeline = build_lr_pipeline(
            class_weight=class_weight
        )

        print("Generating out-of-fold probabilities...")

        probabilities = cross_val_predict(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            method="predict_proba",
            n_jobs=1
        )[:, 1]

        for threshold in THRESHOLDS:

            metrics = evaluate_threshold(
                y_train,
                probabilities,
                threshold
            )

            results.append({
                "Model": model_name,
                **metrics
            })

            print(
                f"Threshold: {threshold:.2f} | "
                f"Precision: {metrics['Precision']:.4f} | "
                f"Recall: {metrics['Recall']:.4f} | "
                f"F1: {metrics['F1']:.4f} | "
                f"FN: {metrics['False Negatives']}"
            )

    results_df = pd.DataFrame(results)

    output_path = (
        RESULTS_DIR / "threshold_analysis_oof.csv"
    )

    results_df.to_csv(
        output_path,
        index=False
    )

    print("\n" + "=" * 70)
    print("COMPLETE THRESHOLD ANALYSIS")
    print("=" * 70)

    print(
        results_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    best_indices = results_df.groupby(
        "Model"
    )["F1"].idxmax()

    best_results = results_df.loc[
        best_indices
    ].copy()

    best_results = best_results.sort_values(
        by="F1",
        ascending=False
    )

    print("\n" + "=" * 70)
    print("BEST VALIDATION THRESHOLD FOR EACH MODEL")
    print("=" * 70)

    print(
        best_results.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    best_results.to_csv(
        RESULTS_DIR / "best_thresholds_oof.csv",
        index=False
    )

    print("\nThreshold analysis completed successfully.")

    print(f"Results saved in: {RESULTS_DIR}")

    return results_df, best_results


if __name__ == "__main__":
    run_threshold_analysis()