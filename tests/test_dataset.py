from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
import yaml
import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.data.csiro_dataset import CsiroImageDataset


def test_dataset_shapes_and_targets():
    config = yaml.safe_load((ROOT_DIR / "configs" / "local.yaml").read_text())
    target_names = config["targets"]["names"]

    train_df = pd.read_csv(config["paths"]["train_csv"])
    sample_rows = (
        train_df.pivot_table(
            index=["sample_id", "image_path"],
            columns="target_name",
            values="target",
        )
        .reindex(columns=target_names)
        .reset_index()
    )
    sample_rows = sample_rows.dropna().reset_index(drop=True)
    if sample_rows.empty:
        pytest.skip("Sem linhas completas para testar dataset.")
    sample_rows = sample_rows.head(3)

    dataset = CsiroImageDataset(
        sample_rows,
        image_root=Path(config["paths"]["train_images"]),
        target_columns=target_names,
    )

    sample = dataset[0]
    image = sample["image"]
    target = sample["target"]

    assert isinstance(image, torch.Tensor)
    assert image.shape[0] == 3
    assert target.shape[0] == len(target_names)
    assert not np.isnan(target.numpy()).any()
