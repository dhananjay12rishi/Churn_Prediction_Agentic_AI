import pandas as pd

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from src.preprocess import (
    load_data,
    prepare_data,
    build_preprocessor
)

from src.ml_models import build_models


RANDOM_STATE = 42
N_SPLITS = 5


def run_cross_validation():
    """
    Perform stratified five-fold cross-validation
    using only the training dataset.

    Preprocessing is fitted independently within
    each training fold to prevent data leakage.
    """

    print("Loading dataset...")

    df = load_data()

    X_train, _, y_train, _, _ = prepare_data(df)

    print(
        f"Training data for CV: {X_train.shape}"
    )

    # Create stratified cross-validation folds
    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    models = build_models()

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc"
    }

    results = []

    for model_name, model in models.items():

        print(f"\nRunning CV for {model_name}...")

        # Fit preprocessing independently
        # within each training fold
        pipeline = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("classifier", model)
        ])

        cv_results = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            return_train_score=False,
            error_score="raise"
        )

        results.append({
            "Model": model_name,

            "Accuracy Mean": cv_results[
                "test_accuracy"
            ].mean(),

            "Accuracy Std": cv_results[
                "test_accuracy"
            ].std(),

            "Precision Mean": cv_results[
                "test_precision"
            ].mean(),

            "Precision Std": cv_results[
                "test_precision"
            ].std(),

            "Recall Mean": cv_results[
                "test_recall"
            ].mean(),

            "Recall Std": cv_results[
                "test_recall"
            ].std(),

            "F1 Mean": cv_results[
                "test_f1"
            ].mean(),

            "F1 Std": cv_results[
                "test_f1"
            ].std(),

            "ROC-AUC Mean": cv_results[
                "test_roc_auc"
            ].mean(),

            "ROC-AUC Std": cv_results[
                "test_roc_auc"
            ].std(),

            "CV Fit Time Mean": cv_results[
                "fit_time"
            ].mean()
        })

        print(
            f"F1: "
            f"{cv_results['test_f1'].mean():.4f} "
            f"+/- "
            f"{cv_results['test_f1'].std():.4f}"
        )

        print(
            f"ROC-AUC: "
            f"{cv_results['test_roc_auc'].mean():.4f} "
            f"+/- "
            f"{cv_results['test_roc_auc'].std():.4f}"
        )

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="F1 Mean",
        ascending=False
    ).reset_index(drop=True)

    return results_df


if __name__ == "__main__":

    results_df = run_cross_validation()

    print("\n" + "=" * 80)
    print("5-FOLD STRATIFIED CROSS-VALIDATION RESULTS")
    print("=" * 80)

    print(
        results_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print(
        "\nPrimary ranking metric: Mean CV F1"
    )

    results_df.to_csv(
        "results/cross_validation_corrected.csv",
        index=False
    )

    print("\nCorrected CV results saved successfully.")