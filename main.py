import argparse
import subprocess
import sys
import time
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"


def run_inspection(script_name, title):

    script_path = SRC_DIR / script_name

    if not script_path.is_file():
        raise FileNotFoundError(
            f"Script not found: {script_path}"
        )

    print("\n" + "=" * 70, flush=True)
    print(title, flush=True)
    print("=" * 70, flush=True)

    start_time = time.perf_counter()

    subprocess.run(
        [sys.executable, str(script_path)],
        cwd=ROOT_DIR,
        check=True
    )

    elapsed = time.perf_counter() - start_time

    print(
        f"\nExecution time: {elapsed:.2f} seconds"
    )


def main():

    parser = argparse.ArgumentParser(
        description="CAD-to-Real Component Inspection System"
    )

    parser.add_argument(
        "--mode",
        choices=["reference", "direct", "all"],
        default="all",
        help="Select the inspection mode"
    )

    args = parser.parse_args()

    start_time = time.perf_counter()

    print("=" * 70)
    print("CAD-REAL COMPONENT INSPECTION SYSTEM")
    print("=" * 70)

    print(f"Inspection mode: {args.mode}")

    try:

        if args.mode in ["reference", "all"]:

            run_inspection(
                "presence_detection.py",
                "TEST CASE 1 - REFERENCE-BASED INSPECTION"
            )

        if args.mode in ["direct", "all"]:

            run_inspection(
                "direct_inspection.py",
                "TEST CASE 2 - DIRECT CAD-TO-REAL INSPECTION"
            )

    except (FileNotFoundError, subprocess.CalledProcessError) as error:

        print(f"\nInspection failed: {error}")
        sys.exit(1)

    total_time = time.perf_counter() - start_time

    print("\n" + "=" * 70)
    print("INSPECTION COMPLETED SUCCESSFULLY")
    print("=" * 70)

    print(f"Total execution time: {total_time:.2f} seconds")

    print("\nResults saved in:")

    if args.mode in ["reference", "all"]:
        print("outputs/presence_detection/")

    if args.mode in ["direct", "all"]:
        print("outputs/direct_inspection/")


if __name__ == "__main__":
    main()
