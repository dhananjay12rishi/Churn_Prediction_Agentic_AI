import os
import pandas as pd


PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))

PREDICTIONS_DIR = os.path.join(
    PROJECT_ROOT,
    "results",
    "predictions"
)


def get_feature_names(preprocessor):
    """Return feature names produced by the preprocessor."""

    return preprocessor.get_feature_names_out()


def clean_feature_names(feature_names):
    """Make transformed feature names easier to read."""

    cleaned = []

    for name in feature_names:
        name = name.replace("numeric__", "")
        name = name.replace("binary__", "")
        name = name.replace("multiclass__", "")
        name = name.replace("encoder__", "")

        cleaned.append(name)

    return cleaned


def analyze_feature_importance(
    trained_models,
    preprocessor
):
    """
    Extract feature importance information from
    interpretable trained models.
    """

    feature_names = get_feature_names(preprocessor)
    feature_names = clean_feature_names(feature_names)

    analysis = {}

    # Logistic Regression
    logistic_model = trained_models["Logistic Regression"]

    logistic_importance = pd.DataFrame({
        "Feature": feature_names,
        "Coefficient": logistic_model.coef_[0],
        "Absolute Importance": abs(
            logistic_model.coef_[0]
        )
    })

    analysis["Logistic Regression"] = (
        logistic_importance
        .sort_values(
            by="Absolute Importance",
            ascending=False
        )
        .reset_index(drop=True)
    )

    # Decision Tree
    tree_model = trained_models["Decision Tree"]

    tree_importance = pd.DataFrame({
        "Feature": feature_names,
        "Importance": tree_model.feature_importances_
    })

    analysis["Decision Tree"] = (
        tree_importance
        .sort_values(
            by="Importance",
            ascending=False
        )
        .reset_index(drop=True)
    )

    # Random Forest
    forest_model = trained_models["Random Forest"]

    forest_importance = pd.DataFrame({
        "Feature": feature_names,
        "Importance": forest_model.feature_importances_
    })

    analysis["Random Forest"] = (
        forest_importance
        .sort_values(
            by="Importance",
            ascending=False
        )
        .reset_index(drop=True)
    )

    return analysis


def save_feature_analysis(analysis):
    """Save feature-analysis results."""

    os.makedirs(
        PREDICTIONS_DIR,
        exist_ok=True
    )

    paths = {}

    for model_name, dataframe in analysis.items():

        filename = (
            model_name
            .lower()
            .replace(" ", "_")
            .replace("(", "")
            .replace(")", "")
            .replace("-", "_")
            + "_feature_importance.csv"
        )

        path = os.path.join(
            PREDICTIONS_DIR,
            filename
        )

        dataframe.to_csv(
            path,
            index=False
        )

        paths[model_name] = path

    return paths