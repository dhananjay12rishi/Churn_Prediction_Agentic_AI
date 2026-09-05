import os
import pandas as pd
import streamlit as st


PROJECT_ROOT = os.path.dirname(__file__)

RESULTS_DIR = os.path.join(
    PROJECT_ROOT,
    "results"
)

FIGURES_DIR = os.path.join(
    RESULTS_DIR,
    "figures"
)

PREDICTIONS_DIR = os.path.join(
    RESULTS_DIR,
    "predictions"
)

AGENTIC_DIR = os.path.join(
    RESULTS_DIR,
    "agentic"
)


st.set_page_config(
    page_title="Telecom Churn — ML & Agentic AI",
    page_icon="📊",
    layout="wide"
)


st.title("Telecom Customer Churn")
st.caption(
    "Comparison of 5 ML models and 3 agentic AI retention strategies"
)


page = st.sidebar.radio(
    "Navigate",
    [
        "Overview",
        "ML Model Comparison",
        "Agentic AI Comparison",
        "Results"
    ]
)


if page == "Overview":

    st.header("Project Overview")

    st.write(
        """
        This project compares five machine learning models for telecom
        customer churn prediction and then uses the selected model's churn
        probabilities to evaluate three retention strategies.
        """
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Customers", "7,043")
    col2.metric("ML Models", "5")
    col3.metric("Retention Agents", "3")

    st.subheader("Pipeline")

    st.write(
        """
        **Customer Data → Preprocessing → 5 ML Models → Best Model →
        Churn Probability → 3 Retention Agents → Economic Comparison**
        """
    )

    st.info(
        "Agentic retention results are simulator-based evaluations, "
        "not measured real-world customer outcomes."
    )


elif page == "ML Model Comparison":

    st.header("ML Model Comparison")

    comparison_path = os.path.join(
        PREDICTIONS_DIR,
        "model_comparison.csv"
    )

    if os.path.exists(comparison_path):

        comparison = pd.read_csv(
            comparison_path
        )

        st.dataframe(
            comparison,
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Model Performance")

        performance_image = os.path.join(
            FIGURES_DIR,
            "model_performance_comparison.png"
        )

        if os.path.exists(performance_image):
            st.image(
                performance_image,
                use_container_width=True
            )

        st.subheader("All Metrics")

        metrics_image = os.path.join(
            FIGURES_DIR,
            "all_metrics_comparison.png"
        )

        if os.path.exists(metrics_image):
            st.image(
                metrics_image,
                use_container_width=True
            )

        st.subheader("ROC Curves")

        roc_image = os.path.join(
            FIGURES_DIR,
            "roc_curves.png"
        )

        if os.path.exists(roc_image):
            st.image(
                roc_image,
                use_container_width=True
            )

    else:
        st.warning(
            "ML result files are not available. Run main.py first."
        )

    st.subheader("Feature Importance")

    feature_files = {
        "Logistic Regression":
            "logistic_regression_feature_importance.csv",
        "Decision Tree":
            "decision_tree_feature_importance.csv",
        "Random Forest":
            "random_forest_feature_importance.csv"
    }

    selected_feature_model = st.selectbox(
        "Select model",
        list(feature_files.keys())
    )

    feature_csv = os.path.join(
        PREDICTIONS_DIR,
        feature_files[selected_feature_model]
    )

    feature_image_name = (
        "feature_importance_"
        + selected_feature_model.lower()
        .replace(" ", "_")
        + ".png"
    )

    feature_image = os.path.join(
        FIGURES_DIR,
        feature_image_name
    )

    if os.path.exists(feature_csv):

        features = pd.read_csv(
            feature_csv
        )

        st.dataframe(
            features.head(10),
            use_container_width=True,
            hide_index=True
        )

    if os.path.exists(feature_image):

        st.image(
            feature_image,
            use_container_width=True
        )

    st.subheader("Confusion Matrices")

    confusion_files = {
        "Logistic Regression":
            "confusion_matrix_logistic_regression.png",
        "Decision Tree":
            "confusion_matrix_decision_tree.png",
        "Random Forest":
            "confusion_matrix_random_forest.png",
        "SVM (RBF)":
            "confusion_matrix_svm_rbf.png",
        "MLP Neural Network":
            "confusion_matrix_mlp_neural_network.png"
    }

    selected_confusion_model = st.selectbox(
        "Select model",
        list(confusion_files.keys())
    )

    confusion_path = os.path.join(
        FIGURES_DIR,
        confusion_files[selected_confusion_model]
    )

    if os.path.exists(confusion_path):

        st.image(
            confusion_path,
            use_container_width=True
        )


elif page == "Agentic AI Comparison":

    st.header("Agentic AI Retention Strategies")

    comparison_path = os.path.join(
        AGENTIC_DIR,
        "agent_comparison.csv"
    )

    if os.path.exists(comparison_path):

        comparison = pd.read_csv(
            comparison_path
        )

        st.dataframe(
            comparison,
            use_container_width=True,
            hide_index=True
        )

        best_agent = comparison.loc[
            comparison["AverageRewardPerCustomer"].idxmax(),
            "Agent"
        ]

        best_reward = comparison[
            "AverageRewardPerCustomer"
        ].max()

        col1, col2 = st.columns(2)

        col1.metric(
            "Best Agent",
            best_agent
        )

        col2.metric(
            "Average Reward / Customer",
            f"{best_reward:.2f}"
        )

    else:
        st.warning(
            "Agent results are not available. Run main.py first."
        )

    st.subheader("Agent Reward Comparison")

    reward_image = os.path.join(
        AGENTIC_DIR,
        "agent_reward_comparison.png"
    )

    if os.path.exists(reward_image):
        st.image(
            reward_image,
            use_container_width=True
        )

    st.subheader("Bandit Learning")

    bandit_image = os.path.join(
        AGENTIC_DIR,
        "bandit_learning_curve.png"
    )

    if os.path.exists(bandit_image):
        st.image(
            bandit_image,
            use_container_width=True
        )

    st.subheader("Discount Distribution")

    discount_image = os.path.join(
        AGENTIC_DIR,
        "discount_distribution.png"
    )

    if os.path.exists(discount_image):
        st.image(
            discount_image,
            use_container_width=True
        )

    st.info(
        "Retention and reward evaluations use the project's documented "
        "stochastic simulator because historical offer-response data "
        "is not available."
    )


elif page == "Results":

    st.header("Project Results")

    st.write(
        "These are the generated artifacts stored in the repository."
    )

    sections = {
        "ML Predictions": PREDICTIONS_DIR,
        "Agentic Results": AGENTIC_DIR
    }

    for section_name, directory in sections.items():

        st.subheader(section_name)

        if os.path.exists(directory):

            files = sorted(
                os.listdir(directory)
            )

            for filename in files:

                path = os.path.join(
                    directory,
                    filename
                )

                if filename.lower().endswith(".csv"):

                    st.write(filename)

                    dataframe = pd.read_csv(
                        path
                    )

                    st.dataframe(
                        dataframe.head(20),
                        use_container_width=True,
                        hide_index=True
                    )

                elif filename.lower().endswith(".png"):

                    st.write(filename)

                    st.image(
                        path,
                        use_container_width=True
                    )