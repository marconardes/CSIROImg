import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))


def _ensure_folds(config: dict) -> Path:
    from scripts import make_folds

    folds_path = Path(config["paths"]["artifacts_dir"]) / "folds.csv"
    if not folds_path.exists():
        make_folds.main()
    return folds_path


def test_groupkfold_by_image_path():
    config_path = ROOT_DIR / "configs" / "local.yaml"
    config = yaml.safe_load(config_path.read_text())
    folds_path = _ensure_folds(config)

    folds = pd.read_csv(folds_path)
    assert not folds.empty

    n_splits = config["cv"]["n_splits"]
    target_names = set(config["targets"]["names"])

    # cada image_path deve aparecer em apenas um fold
    assert (folds.groupby("image_path")["fold"].nunique() == 1).all()

    # verificar quantidade de folds únicos
    assert folds["fold"].nunique() == n_splits

    # todas as targets esperadas presentes
    assert target_names.issubset(set(folds["target_name"]))
