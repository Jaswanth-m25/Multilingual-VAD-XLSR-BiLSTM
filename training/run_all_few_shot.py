
from pathlib import Path
import subprocess
import sys
import csv


PROJECT_ROOT = Path(__file__).resolve().parent.parent

LANGUAGES = [
    "english",
    "french",
    "german",
    "spanish"
]

OUTPUT_DIR = (
    PROJECT_ROOT / "models" / "checkpoints" / "few_shot"
)

MASTER_CSV = OUTPUT_DIR / "all_pairs_few_shot_results.csv"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_results = []
    failed_pairs = []

    pairs = [
        (source, target)
        for source in LANGUAGES
        for target in LANGUAGES
        if source != target
    ]

    for number, (source, target) in enumerate(pairs, start=1):
        print("\n" + "=" * 70)
        print(f"PAIR {number}/{len(pairs)}: {source} -> {target}")
        print("=" * 70)

        command = [
            sys.executable,
            "-m",
            "training.few_shot_adaptation",
            "--source", source,
            "--target", target
        ]

        result = subprocess.run(
            command,
            cwd=PROJECT_ROOT
        )

        if result.returncode != 0:
            print(f"FAILED: {source} -> {target}")
            failed_pairs.append((source, target))
            continue

        pair_csv = (
            OUTPUT_DIR /
            f"{source}_to_{target}_few_shot_results.csv"
        )

        if not pair_csv.exists():
            print("Results CSV missing:", pair_csv)
            failed_pairs.append((source, target))
            continue

        with open(pair_csv, newline="") as file:
            reader = csv.DictReader(file)
            all_results.extend(list(reader))

        # Save progress after each completed pair.
        if all_results:
            with open(MASTER_CSV, "w", newline="") as file:
                writer = csv.DictWriter(
                    file,
                    fieldnames=list(all_results[0].keys())
                )
                writer.writeheader()
                writer.writerows(all_results)

    print("\n" + "=" * 70)
    print("ALL PAIR EXPERIMENTS FINISHED")
    print("=" * 70)

    print("Successful pairs:", len(pairs) - len(failed_pairs))
    print("Failed pairs:", len(failed_pairs))

    if failed_pairs:
        print("\nPairs requiring rerun:")
        for source, target in failed_pairs:
            print(f"{source} -> {target}")

    print("\nMaster results saved to:")
    print(MASTER_CSV)


if __name__ == "__main__":
    main()
