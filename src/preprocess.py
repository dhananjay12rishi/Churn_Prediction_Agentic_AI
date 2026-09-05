import os
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


RANDOM_STATE = 42
TEST_SIZE = 0.20

DATA_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "data",
    "raw",
    "WA_Fn-UseC_-Telco-Customer-Churn.csv"
)


def load_data():
    """Load the raw telecom churn dataset."""
    return pd.read_csv(DATA_PATH)


def clean_and_engineer_data(df):
    """
    Clean raw data and create the engineered feature AvgMonthlyCharge.

    TotalCharges contains whitespace-only values for zero-tenure customers.
    These are treated as 0 because the customer has accumulated no charges.
    """

    data = df.copy()

    # Clean TotalCharges
    data["TotalCharges"] = data["TotalCharges"].astype(str).str.strip()
    data["TotalCharges"] = pd.to_numeric(
        data["TotalCharges"],
        errors="coerce"
    )

    # Zero-tenure customers with blank TotalCharges
    zero_tenure_blank = (
        data["TotalCharges"].isna()
        & (data["tenure"] == 0)
    )

    data.loc[zero_tenure_blank, "TotalCharges"] = 0.0

    # Safety check: unexpected invalid TotalCharges values
    if data["TotalCharges"].isna().any():
        raise ValueError(
            "Unexpected missing/invalid values found in TotalCharges."
        )

    # Feature engineering
    data["AvgMonthlyCharge"] = 0.0

    non_zero_tenure = data["tenure"] > 0

    data.loc[non_zero_tenure, "AvgMonthlyCharge"] = (
        data.loc[non_zero_tenure, "TotalCharges"]
        / data.loc[non_zero_tenure, "tenure"]
    )

    return data


def prepare_data(df):
    """
    Prepare features and target, then create a stratified train/test split.

    Returns:
        X_train
        X_test
        y_train
        y_test
        test_customer_info
    """

    data = clean_and_engineer_data(df)

    # Target encoding
    data["Churn"] = data["Churn"].map({
        "No": 0,
        "Yes": 1
    })

    if data["Churn"].isna().any():
        raise ValueError("Unexpected values found in Churn column.")

    # Keep customer-level information for Part 2
    test_customer_info = data[
        [
            "customerID",
            "Contract",
            "MonthlyCharges",
            "tenure",
            "Churn"
        ]
    ].copy()

    # Remove target and identifier from model features
    X = data.drop(columns=["Churn", "customerID"])
    y = data["Churn"].astype(int)

    # Stratified 80/20 split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE
    )

    # Keep only information belonging to the test set
    test_customer_info = test_customer_info.loc[X_test.index].copy()

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        test_customer_info
    )


def build_preprocessor():
    """
    Build the preprocessing pipeline.

    Numeric features:
        StandardScaler

    True binary categorical features:
        Ordinal encoding

    Multi-class categorical features:
        One-hot encoding with first category dropped
    """

    numeric_features = [
        "SeniorCitizen",
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
        "AvgMonthlyCharge"
    ]

    binary_features = [
        "gender",
        "Partner",
        "Dependents",
        "PhoneService",
        "PaperlessBilling"
    ]

    multiclass_features = [
        "MultipleLines",
        "InternetService",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
        "Contract",
        "PaymentMethod"
    ]

    numeric_pipeline = Pipeline([
        ("scaler", StandardScaler())
    ])

    binary_pipeline = Pipeline([
        (
            "encoder",
            OrdinalEncoder(
                categories=[
                    ["Female", "Male"],
                    ["No", "Yes"],
                    ["No", "Yes"],
                    ["No", "Yes"],
                    ["No", "Yes"]
                ]
            )
        )
    ])

    multiclass_pipeline = Pipeline([
        (
            "encoder",
            OneHotEncoder(
                drop="first",
                handle_unknown="ignore",
                sparse_output=False
            )
        )
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("binary", binary_pipeline, binary_features),
            ("multiclass", multiclass_pipeline, multiclass_features)
        ],
        remainder="drop"
    )

    return preprocessor


def preprocess_train_test(X_train, X_test):
    """
    Fit preprocessing only on training data and transform both
    training and test data.
    """

    preprocessor = build_preprocessor()

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    return (
        X_train_processed,
        X_test_processed,
        preprocessor
    )


if __name__ == "__main__":
    print("Loading dataset...")

    df = load_data()

    print(f"Original shape: {df.shape}")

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

    print(f"Training rows: {X_train.shape[0]}")
    print(f"Test rows: {X_test.shape[0]}")
    print(f"Processed training shape: {X_train_processed.shape}")
    print(f"Processed test shape: {X_test_processed.shape}")

    print("\nClass distribution:")
    print("Training:")
    print(y_train.value_counts().sort_index())

    print("\nTest:")
    print(y_test.value_counts().sort_index())

    print("\nPreprocessing completed successfully.")