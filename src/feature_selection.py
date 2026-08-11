import os
import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INPUT_FILE = os.path.join(
    BASE_DIR,
    "data1",
    "processed",
    "cleaned_dataset.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "data1",
    "processed"
)

OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "selected_features.csv"
)


TARGET = "Did you seek any specialist for a treatment?"


def select_features():

    print("Loading cleaned dataset...")

    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(
            f"Cleaned dataset not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    print("Dataset shape:", df.shape)

    if TARGET not in df.columns:
        raise ValueError(
            f"Target column not found: {TARGET}"
        )

    # Separate features and target
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    # Convert categorical variables into numerical variables
    categorical_columns = X.select_dtypes(
        include=["object"]
    ).columns.tolist()

    numerical_columns = X.select_dtypes(
        exclude=["object"]
    ).columns.tolist()

    print("Categorical features:")
    print(categorical_columns)

    print("Numerical features:")
    print(numerical_columns)

    transformer = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                ),
                categorical_columns
            ),
            (
                "numerical",
                "passthrough",
                numerical_columns
            )
        ]
    )

    X_encoded = transformer.fit_transform(X)

    feature_names = transformer.get_feature_names_out()

    X_encoded = pd.DataFrame(
        X_encoded,
        columns=feature_names
    )

    # Add target
    X_encoded[TARGET] = y.values

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    X_encoded.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("Feature selection/encoding completed.")
    print("Final feature shape:", X_encoded.shape)
    print("Saved:", OUTPUT_FILE)


if __name__ == "__main__":
    select_features()