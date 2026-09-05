import os
import time
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

from src.preprocess import (
    load_data,
    prepare_data,
    preprocess_train_test
)

from src.ml_models import build_models

RANDOM_STATE = 42

PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
MODEL_DIR = os.path.join(PROJECT_ROOT, "results", "models")


def evaluate_model(model, X_train, X_test, y_train, y_test):
    """
    Train one model and calculate all required test metrics.
    """

    start_time = time.perf_counter()

    model.fit(X_train, y_train)

    fit_time = time.perf_counter() - start_time

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test,
            predictions,
            zero_division=0
        ),
        "Recall": recall_score(
            y_test,
            predictions,
            zero_division=0
        ),
        "F1": f1_score(
            y_test,
            predictions,
            zero_division=0
        ),
        "ROC-AUC": roc_auc_score(
            y_test,
            probabilities
        ),
        "Fit Time (seconds)": fit_time
    }

    cm = confusion_matrix(y_test, predictions)

    return model, metrics, cm, predictions, probabilities


def save_model(model, model_name):
    """Save a trained model to results/models."""

    os.makedirs(MODEL_DIR, exist_ok=True)

    filename = (
        model_name
        .lower()
        .replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
        .replace("-", "_")
        + ".joblib"
    )

    path = os.path.join(MODEL_DIR, filename)

    joblib.dump(model, path)

    return path


def train_all_models():
    """
    Run the complete model training and evaluation process.

    Returns:
        results_df
        confusion_matrices
        predictions
        probabilities
        trained_models
        preprocessor
        test_customer_info
        y_test
    """

    print("Loading dataset...")

    df = load_data()

    (
        X_train,
        X_test,
        y_train,
        y_test,
        test_customer_info
    ) = prepare_data(df)

    print("Preprocessing data...")

    (
        X_train_processed,
        X_test_processed,
        preprocessor
    ) = preprocess_train_test(
        X_train,
        X_test
    )

    print(
        f"Training data shape: {X_train_processed.shape}"
    )

    print(
        f"Test data shape: {X_test_processed.shape}"
    )

    models = build_models()

    results = []
    confusion_matrices = {}
    predictions = {}
    probabilities = {}
    trained_models = {}

    for model_name, model in models.items():

        print(f"\nTraining {model_name}...")

        (
            trained_model,
            metrics,
            cm,
            model_predictions,
            model_probabilities
        ) = evaluate_model(
            model,
            X_train_processed,
            X_test_processed,
            y_train,
            y_test
        )

        trained_models[model_name] = trained_model

        results.append({
            "Model": model_name,
            **metrics
        })

        confusion_matrices[model_name] = cm

        predictions[model_name] = model_predictions

        probabilities[model_name] = model_probabilities

        model_path = save_model(
            trained_model,
            model_name
        )

        print(
            f"F1: {metrics['F1']:.4f} | "
            f"ROC-AUC: {metrics['ROC-AUC']:.4f} | "
            f"Fit time: {metrics['Fit Time (seconds)']:.4f}s"
        )

        print(f"Saved: {model_path}")

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="F1",
        ascending=False
    ).reset_index(drop=True)

    return (
        results_df,
        confusion_matrices,
        predictions,
        probabilities,
        trained_models,
        preprocessor,
        test_customer_info,
        y_test
    )


if __name__ == "__main__":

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

    print("\n" + "=" * 70)
    print("MODEL COMPARISON")
    print("=" * 70)

    print(
        results_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nPrimary ranking metric: F1")