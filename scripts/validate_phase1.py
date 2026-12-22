#!/usr/bin/env python3
"""Read-only validation for the Phase 1 project setup."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    required_dirs = [
        "src/wifall_svm",
        "tests",
        "scripts",
        "outputs/figures",
        "outputs/metrics",
        "report",
        "config",
    ]
    required_files = [
        "pyproject.toml",
        "requirements.txt",
        "README.md",
        "config/project.toml.example",
        "phases.md",
    ]

    missing = [path for path in required_dirs if not (ROOT / path).is_dir()]
    missing += [path for path in required_files if not (ROOT / path).is_file()]

    dataset = ROOT / "WiFall"
    csv_count = len(list(dataset.rglob("*.csv"))) if dataset.is_dir() else 0

    print("project_root:", ROOT)
    print("missing_paths:", missing)
    print("dataset_csv_count:", csv_count)

    if missing:
        print("Phase 1 validation: FAILED")
        return 1
    if not dataset.is_dir():
        print("Phase 1 validation: FAILED")
        return 1
    if csv_count != 928:
        print("Phase 1 validation: FAILED")
        return 1

    print("Phase 1 validation: PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
