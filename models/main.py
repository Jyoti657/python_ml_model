import subprocess
import sys


def run_step(script):
    print("\n" + "=" * 60)
    print("Running:", script)
    print("=" * 60)

    result = subprocess.run(
        [sys.executable, script],
        capture_output=True,
        text=True
    )

    if result.stdout:
        print(result.stdout)

    if result.stderr:
        print(result.stderr)

    if result.returncode != 0:
        print("ERROR: Step failed!")
        print("Return code:", result.returncode)
        return False

    print("Step completed successfully.")
    return True


if __name__ == "__main__":

    steps = [
        "src/data_preprocessing.py",
        "src/feature_selection.py",
        "src/train_model.py",
        "src/evaluate_model.py"
    ]

    for step in steps:

        success = run_step(step)

        if not success:
            print("\nPipeline stopped because a step failed.")
            break

    else:
        print("\n" + "=" * 60)
        print("COMPLETE ML PIPELINE EXECUTED SUCCESSFULLY")
        print("=" * 60)
        