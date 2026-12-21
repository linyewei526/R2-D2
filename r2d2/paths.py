"""Keep model, data and output trees outside this checkout."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def external(value):
    path = Path(value).expanduser().resolve()
    if path.is_relative_to(ROOT):
        raise ValueError(f"Please choose a location outside {ROOT}: {path}")
    return path


def model_path(value):
    root = external(value)
    if not (root / "config.json").is_file() or not any(root.glob("*.safetensors")):
        raise ValueError(f"Expected config.json and Safetensors in {root}")
    return root
