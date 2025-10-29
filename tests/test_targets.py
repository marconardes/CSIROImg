import numpy as np
import yaml
from pathlib import Path


def test_transform_inverse_consistency():
    config = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "local.yaml").read_text())
    transform_name = config["targets"].get("transform")
    inverse_name = config["targets"].get("inverse_transform")

    values = np.array([0.0, 1.5, 10.0, 100.0, 250.0], dtype=np.float32)

    if transform_name == "log1p":
        transformed = np.log1p(values)
    else:
        transformed = values

    if inverse_name == "expm1":
        recovered = np.expm1(transformed)
    elif inverse_name == "exp":
        recovered = np.exp(transformed)
    else:
        recovered = transformed

    assert np.allclose(values, recovered, atol=1e-6)
