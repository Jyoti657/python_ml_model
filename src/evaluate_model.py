import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_FILE = os.path.join(
    BASE_DIR,
    "models",
    "trained_model.pkl"
)

TEST_FILE = os.path.join(
    BASE_DIR,
    "data1",
    "processed",
    "test_data.csv"
)

RESULTS_DIR = os.path.join(
    BASE_DIR,
    "results"
)

TARGET = "Did you seek any specialist for a treatment?"


def evaluate_model():

    print("Loading trained model...")

    if not os.path.exists(MODEL_FILE):
        raise FileNotFoundError(
            f"Model not found: {MODEL_FILE}"
        )

    if not os.path.exists(TEST_FILE):
        raise FileNotFoundError(
            f"Test data not found: {TEST_FILE}"
        )

    model = joblib.load(MODEL_FILE)

    test_df = pd.read_csv(TEST_FILE)

    X_test = test_df.drop(
        columns=[TARGET]
    )

    y_test = test_df[TARGET].astype(int)

    # Predictions
    y_pred = model.predict(X_test)

    # Metrics
    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )

    print("\n" + "=" * 50)
    print("MODEL EVALUATION")
    print("=" * 50)

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            zero_division=0
        )
    )

    # Create results directory
    os.makedirs(
        RESULTS_DIR,
        exist_ok=True
    )

    # Save metrics
    metrics = pd.DataFrame({
        "Metric": [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score"
        ],
        "Score": [
            accuracy,
            precision,
            recall,
            f1
        ]
    })

    metrics_file = os.path.join(
        RESULTS_DIR,
        "accuracy.csv"
    )

    metrics.to_csv(
        metrics_file,
        index=False
    )

    # Confusion matrix
    cm = confusion_matrix(
        y_test,
        y_pred
    )

    plt.figure(
        figsize=(6, 5)
    )

    plt.imshow(cm)

    plt.title(
        "Confusion Matrix"
    )

    plt.xlabel(
        "Predicted"
    )

    plt.ylabel(
        "Actual"
    )

    plt.colorbar()

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j,
                i,
                cm[i, j],
                ha="center",
                va="center"
            )

    plt.tight_layout()

    confusion_file = os.path.join(
        RESULTS_DIR,
        "confusion_matrix.png"
    )

    plt.savefig(
        confusion_file
    )

    plt.close()

    print("\nResults saved:")
    print(metrics_file)
    print(confusion_file)


if __name__ == "__main__":
    evaluate_model()