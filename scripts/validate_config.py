"""Simple validator to ensure the main config parses and required keys exist."""

from pathlib import Path

import yaml

CONFIG_PATH = Path("configs/local.yaml")
REQUIRED_TOP_LEVEL_KEYS = {
    "seed",
    "paths",
    "cv",
    "targets",
    "model",
    "tta",
    "blend",
}


def main() -> None:
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"Missing config at {CONFIG_PATH}")

    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    missing = REQUIRED_TOP_LEVEL_KEYS - set(config.keys())
    if missing:
        raise ValueError(f"Missing top-level keys in config: {sorted(missing)}")

    print(f"Config loaded successfully from {CONFIG_PATH}")
    print("Top-level keys:", sorted(config.keys()))


if __name__ == "__main__":
    main()
