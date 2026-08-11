import os
import pandas as pd


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INPUT_FILE = os.path.join(
    BASE_DIR,
    "data1",
    "raw",
    "dataset.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "data1",
    "processed"
)

OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "cleaned_dataset.csv"
)


def preprocess_data():

    print("Loading dataset...")
    print("Input:", INPUT_FILE)

    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    print("Original shape:", df.shape)

    # Remove completely empty rows
    df = df.dropna(how="all")

    # Remove duplicate rows
    df = df.drop_duplicates()

    # Remove unnecessary timestamp column
    if "Timestamp" in df.columns:
        df = df.drop(columns=["Timestamp"])

    # Clean column names
    df.columns = df.columns.str.strip()

    # Clean string values
    for column in df.select_dtypes(include="object").columns:
        df[column] = df[column].astype(str).str.strip()

    # Convert Yes/No columns to 1/0
    yes_no_columns = [
        "Marital status",
        "Do you have Depression?",
        "Do you have Anxiety?",
        "Do you have Panic attack?",
        "Did you seek any specialist for a treatment?"
    ]

    for column in yes_no_columns:
        if column in df.columns:
            df[column] = (
                df[column]
                .map({"Yes": 1, "No": 0})
            )

    # Normalize study year
    if "Your current year of Study" in df.columns:
        df["Your current year of Study"] = (
            df["Your current year of Study"]
            .astype(str)
            .str.lower()
            .str.replace("year ", "", regex=False)
        )

    # Convert CGPA range to numerical midpoint
    if "What is your CGPA?" in df.columns:

        def convert_cgpa(value):
            try:
                value = str(value).strip()

                if "-" in value:
                    parts = value.split("-")

                    low = float(parts[0])
                    high = float(parts[1])

                    return (low + high) / 2

                return float(value)

            except:
                return None

        df["What is your CGPA?"] = (
            df["What is your CGPA?"]
            .apply(convert_cgpa)
        )

    # Convert age to numeric
    if "Age" in df.columns:
        df["Age"] = pd.to_numeric(
            df["Age"],
            errors="coerce"
        )

    # Remove rows with missing target
    target = "Did you seek any specialist for a treatment?"

    if target in df.columns:
        df = df.dropna(subset=[target])

    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Save cleaned dataset
    df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("Cleaned shape:", df.shape)
    print("Saved cleaned dataset:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    preprocess_data()