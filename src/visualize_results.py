import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import roc_curve


PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))

FIGURES_DIR = os.path.join(
    PROJECT_ROOT,
    "results",
    "figures"
)

PREDICTIONS_DIR = os.path.join(
    PROJECT_ROOT,
    "results",
    "predictions"
)


def save_figure(filename):
    """Save the current matplotlib figure."""

    os.makedirs(
        FIGURES_DIR,
        exist_ok=True
    )

    path = os.path.join(
        FIGURES_DIR,
        filename
    )

    plt.tight_layout()

    plt.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    return path


def plot_metric_comparison(results_df):
    """Create Accuracy, F1 and ROC-AUC comparison."""

    metrics = [
        "Accuracy",
        "F1",
        "ROC-AUC"
    ]

    plot_data = results_df.set_index("Model")[metrics]

    ax = plot_data.plot(
        kind="bar",
        figsize=(10, 6)
    )

    ax.set_title(
        "Model Performance Comparison"
    )

    ax.set_ylabel("Score")
    ax.set_xlabel("Model")
    ax.set_ylim(0, 1)

    plt.xticks(rotation=20)

    return save_figure(
        "model_performance_comparison.png"
    )


def plot_all_metrics(results_df):
    """Create comparison of all classification metrics."""

    metrics = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
        "ROC-AUC"
    ]

    plot_data = results_df.set_index("Model")[metrics]

    ax = plot_data.plot(
        kind="bar",
        figsize=(11, 6)
    )

    ax.set_title(
        "Complete Model Metric Comparison"
    )

    ax.set_ylabel("Score")
    ax.set_xlabel("Model")
    ax.set_ylim(0, 1)

    plt.xticks(rotation=20)

    return save_figure(
        "all_metrics_comparison.png"
    )


def plot_roc_curves(
    probabilities,
    y_test
):
    """Plot ROC curves for all five models."""

    plt.figure(figsize=(9, 6))

    for model_name, model_probabilities in probabilities.items():

        false_positive_rate, true_positive_rate, _ = roc_curve(
            y_test,
            model_probabilities
        )

        plt.plot(
            false_positive_rate,
            true_positive_rate,
            label=model_name
        )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    plt.title("ROC Curves")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()

    return save_figure(
        "roc_curves.png"
    )


def plot_confusion_matrices(
    confusion_matrices
):
    """Create one confusion matrix plot for each model."""

    for model_name, matrix in confusion_matrices.items():

        plt.figure(figsize=(5, 4))

        plt.imshow(matrix)

        plt.title(
            f"Confusion Matrix - {model_name}"
        )

        plt.xlabel("Predicted")
        plt.ylabel("Actual")

        plt.xticks(
            [0, 1],
            ["No Churn", "Churn"]
        )

        plt.yticks(
            [0, 1],
            ["No Churn", "Churn"]
        )

        for row in range(2):
            for column in range(2):

                plt.text(
                    column,
                    row,
                    matrix[row, column],
                    ha="center",
                    va="center"
                )

        save_figure(
            "confusion_matrix_"
            + model_name
            .lower()
            .replace(" ", "_")
            .replace("(", "")
            .replace(")", "")
            .replace("-", "_")
            + ".png"
        )

    return True


def plot_feature_importance(
    feature_analysis
):
    """Plot top 10 features for interpretable models."""

    for model_name, dataframe in feature_analysis.items():

        top_features = dataframe.head(10).copy()

        if model_name == "Logistic Regression":

            values = top_features[
                "Absolute Importance"
            ]

        else:

            values = top_features[
                "Importance"
            ]

        plt.figure(figsize=(9, 6))

        plt.barh(
            top_features["Feature"][::-1],
            values[::-1]
        )

        plt.title(
            f"Top 10 Features - {model_name}"
        )

        plt.xlabel("Importance")
        plt.ylabel("Feature")

        save_figure(
            "feature_importance_"
            + model_name
            .lower()
            .replace(" ", "_")
            .replace("(", "")
            .replace(")", "")
            .replace("-", "_")
            + ".png"
        )

    return True


def load_feature_analysis():
    """Load previously saved feature-analysis files."""

    analysis = {}

    files = {
        "Logistic Regression":
            "logistic_regression_feature_importance.csv",

        "Decision Tree":
            "decision_tree_feature_importance.csv",

        "Random Forest":
            "random_forest_feature_importance.csv"
    }

    for model_name, filename in files.items():

        path = os.path.join(
            PREDICTIONS_DIR,
            filename
        )

        analysis[model_name] = pd.read_csv(
            path
        )

    return analysis


def generate_visualizations(
    results_df,
    probabilities,
    confusion_matrices,
    feature_analysis,
    y_test
):
    """
    Generate all ML visualization artifacts.

    Uses already-computed ML results and does not
    retrain any models.
    """

    print("\n" + "=" * 70)
    print("ML VISUALIZATION")
    print("=" * 70)

    print("\nCreating performance charts...")

    metric_path = plot_metric_comparison(
        results_df
    )

    all_metrics_path = plot_all_metrics(
        results_df
    )

    print("Creating ROC curves...")

    roc_path = plot_roc_curves(
    probabilities,
    y_test
    )

    print("Creating confusion matrices...")

    plot_confusion_matrices(
        confusion_matrices
    )

    print("Creating feature importance charts...")

    plot_feature_importance(
        feature_analysis
    )

    print("\nVisualization completed successfully.")

    return {
        "metric_comparison": metric_path,
        "all_metrics": all_metrics_path,
        "roc_curves": roc_path
    }