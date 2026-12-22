from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_project_structure_exists():
    for directory in (
        "src/wifall_svm",
        "tests",
        "scripts",
        "outputs/figures",
        "outputs/metrics",
        "report",
        "config",
    ):
        assert (ROOT / directory).is_dir()


def test_environment_files_exist():
    for filename in (
        "pyproject.toml",
        "requirements.txt",
        "README.md",
        "config/project.toml.example",
    ):
        assert (ROOT / filename).is_file()


def test_raw_dataset_is_available_read_only():
    csv_files = list((ROOT / "WiFall").rglob("*.csv"))
    assert len(csv_files) == 928
