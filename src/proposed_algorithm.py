import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.pipeline import Pipeline


def create_proposed_algorithm():

    """
    Proposed algorithm:
    
    1. Feature selection using Mutual Information
    2. Classification using Random Forest
    """

    model = Pipeline([
        (
            "feature_selection",
            SelectKBest(
                score_func=mutual_info_classif,
                k="all"
            )
        ),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                class_weight="balanced"
            )
        )
    ])

    return model


if __name__ == "__main__":

    model = create_proposed_algorithm()

    print("Proposed algorithm created successfully.")
    print(model)