import numpy as np
import pandas as pd
import pytest
from tsbench.extra.m4 import SPEC


@pytest.fixture
def fake_cache(tmp_path, monkeypatch):
    monkeypatch.setitem(SPEC, "Quarterly", (8, 4))
    rng = np.random.default_rng(0)
    lens = [30, 22, 40]
    tr = pd.DataFrame([[f"Q{i}"] + list(50 + rng.random(n) + np.tile([0, 3, 1, 2], 10)[:n]) +
                       [np.nan] * (40 - n) for i, n in enumerate(lens)],
                      columns=["V1"] + [f"V{j}" for j in range(2, 42)])
    te = pd.DataFrame([[f"Q{i}"] + list(50 + rng.random(8)) for i in range(3)],
                      columns=["V1"] + [f"V{j}" for j in range(2, 10)])
    (tmp_path / "Train").mkdir(); (tmp_path / "Test").mkdir()
    tr.to_csv(tmp_path / "Train" / "Quarterly-train.csv", index=False)
    te.to_csv(tmp_path / "Test" / "Quarterly-test.csv", index=False)
    return tmp_path