import pandas as pd
from pathlib import Path
from .config import ETT_URL, ETT_NAMES, TARGET, TEST_END

def load_ett(name="ETTh1", cache_dir="data/raw") -> pd.Series:
    """Return OT as a float Series with hourly DatetimeIndex, rows [0, TEST_END) only."""
    if name not in ETT_NAMES:
        raise ValueError(f"unknown dataset {name}")
    path = Path(cache_dir) / f"{name}.csv"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.read_csv(ETT_URL.format(name=name)).to_csv(path, index=False)
    df = pd.read_csv(path, parse_dates=["date"]).set_index("date")
    s = df[TARGET].astype(float).iloc[:TEST_END]
    s.index = pd.DatetimeIndex(s.index, freq="h")
    s.name = name
    return s
