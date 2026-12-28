
from pathlib import Path
import subprocess
import sys
import csv
import re


PROJECT_ROOT = Path(__file__).resolve().parent.parent

LANGUAGES = [
    "english",
    "french",
    "german",
    "spanish"
]

TRAINING_SCRIPT = (
    PROJECT_ROOT / "training" / "train_cross_lingual.py"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "models" / "checkpoints" / "cross_lingual"
)

RESULTS_FILE = OUTPUT_DIR / "all_zero_shot_results.csv"



def extract_metric(output, metric):
    # Only search inside the final target-language test section.
    marker = "ZERO-SHOT CROSS-LINGUAL RESULTS"

    if marker not in output:
        return None

    test_section = output.rsplit(marker, 1)[-1]

    pattern = rf"{re.escape(metric)}\s*:\s*([0-9.]+)"
    match = re.search(pattern, test_section)

    if match:
        return float(match.group(1))

    return None


def run_experiment(source, target):
    print("\n" + "=" * 65)
    print(f"EXPERIMENT: {source.upper()} -> {target.upper()}")
    print("=" * 65)

    command = [
        sys.executable,
        "-m",
        "training.train_cross_lingual",
        "--source",
        source,
        "--target",
        target
    ]

    result = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True
    )

    output = result.stdout + "\n" + result.stderr
    print(output)

    if result.returncode != 0:
        print(f"FAILED: {source} -> {target}")

        return {
            "source": source,
            "target": target,
            "status": "FAILED",
            "test_loss": None,
            "accuracy": None,
            "precision": None,
            "recall": None,
            "f1": None
        }

    metrics = {
        "source": source,
        "target": target,
        "status": "SUCCESS",
        "test_loss": extract_metric(output, "Test loss"),
        "accuracy": extract_metric(output, "Accuracy"),
        "precision": extract_metric(output, "Precision"),
        "recall": extract_metric(output, "Recall"),
        "f1": extract_metric(output, "F1-score")
    }

    print("\nExtracted results:")
    print(metrics)

    return metrics


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results = []

    total = len(LANGUAGES) * (len(LANGUAGES) - 1)
    experiment_number = 0

    for source in LANGUAGES:
        for target in LANGUAGES:

            if source == target:
                continue

            experiment_number += 1

            print(
                f"\nExperiment {experiment_number}/{total}"
            )

            result = run_experiment(source, target)
            results.append(result)

            # Save results after every experiment.
            # This preserves completed results if a later run fails.
            with open(
                RESULTS_FILE,
                "w",
                newline=""
            ) as file:

                writer = csv.DictWriter(
                    file,
                    fieldnames=[
                        "source",
                        "target",
                        "status",
                        "test_loss",
                        "accuracy",
                        "precision",
                        "recall",
                        "f1"
                    ]
                )

                writer.writeheader()
                writer.writerows(results)

    print("\n\nALL EXPERIMENTS COMPLETED")
    print("=" * 65)

    for result in results:
        if result["status"] == "SUCCESS":
            print(
                f'{result["source"]:10} -> '
                f'{result["target"]:10} | '
                f'F1: {result["f1"]:.4f}'
            )
        else:
            print(
                f'{result["source"]:10} -> '
                f'{result["target"]:10} | FAILED'
            )

    print("\nResults saved to:")
    print(RESULTS_FILE)


if __name__ == "__main__":
    main()
