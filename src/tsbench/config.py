"""Frozen decisions (v1). Do not change without bumping DECISIONS_VERSION."""
DECISIONS_VERSION = 1
ETT_URL = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/{name}.csv"
ETT_NAMES = ("ETTh1", "ETTh2")
TARGET = "OT"
FREQ = "h"
SEASON = 24
HORIZONS = {"1d": 24, "7d": 168, "30d": 720}
H_MAX = max(HORIZONS.values())
TRAIN_END, VAL_END, TEST_END = 8640, 11520, 14400   # exclusive row bounds
STRIDE = 240
SEEDS_DEEP = (0, 1, 2)
LEVELS = (80, 95)
