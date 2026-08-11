import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

from proposed_algorithm import create_proposed_algorithm


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INPUT_FILE = os.path.join(
    BASE_DIR,
    "data1",
    "processed",
    "cleaned_dataset.csv"
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models"
)

MODEL_FILE = os.path.join(
    MODEL_DIR,
    "trained_model.pkl"
)

TARGET = "Did you seek any specialist for a treatment?"


def train_model():

    print("Loading cleaned dataset...")

    df = pd.read_csv(INPUT_FILE)

    print("Dataset shape:", df.shape)

    if TARGET not in df.columns:
        raise ValueError(
            f"Target column not found: {TARGET}"
        )

    X = df.drop(columns=[TARGET])
    y = df[TARGET].astype(int)

    categorical_columns = X.select_dtypes(
        include=["object"]
    ).columns.tolist()

    numerical_columns = X.select_dtypes(
        exclude=["object"]
    ).columns.tolist()

    print("Categorical columns:", categorical_columns)
    print("Numerical columns:", numerical_columns)

    # Preprocessing
    numeric_transformer = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        )
    ])

    categorical_transformer = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore"
            )
        )
    ])

    preprocessor = ColumnTransformer([
        (
            "numeric",
            numeric_transformer,
            numerical_columns
        ),
        (
            "categorical",
            categorical_transformer,
            categorical_columns
        )
    ])

    # Proposed Random Forest model
    classifier = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced"
    )

    model = Pipeline([
        (
            "preprocessor",
            preprocessor
        ),
        (
            "classifier",
            classifier
        )
    ])

    # Check class distribution
    print("\nTarget distribution:")
    print(y.value_counts())

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("\nTraining samples:", len(X_train))
    print("Testing samples:", len(X_test))

    # Train
    print("\nTraining model...")

    model.fit(
        X_train,
        y_train
    )

    # Create models directory
    os.makedirs(
        MODEL_DIR,
        exist_ok=True
    )

    # Save model
    joblib.dump(
        model,
        MODEL_FILE
    )

    # Save test data for evaluation
    test_file = os.path.join(
        BASE_DIR,
        "data1",
        "processed",
        "test_data.csv"
    )

    test_df = X_test.copy()
    test_df[TARGET] = y_test.values

    test_df.to_csv(
        test_file,
        index=False
    )

    print("\nModel training completed.")
    print("Model saved:", MODEL_FILE)
    print("Test data saved:", test_file)


if __name__ == "__main__":
    train_model()