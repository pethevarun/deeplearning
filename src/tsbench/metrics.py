import numpy as np
from .config import SEASON

def mase_scale(train, m=SEASON):
    train = np.asarray(train, float)
    return float(np.mean(np.abs(train[m:] - train[:-m])))

def mase(y, f, scale):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(f))) / scale)

def smape(y, f):
    y, f = np.asarray(y, float), np.asarray(f, float)
    return float(100 * np.mean(2 * np.abs(y - f) / (np.abs(y) + np.abs(f) + 1e-8)))

def rmse(y, f):
    y, f = np.asarray(y, float), np.asarray(f, float)
    return float(np.sqrt(np.mean((y - f) ** 2)))

def coverage(y, lo, hi):
    y = np.asarray(y)
    return float(np.mean((y >= np.asarray(lo)) & (y <= np.asarray(hi))))

def width(lo, hi):
    return float(np.mean(np.asarray(hi) - np.asarray(lo)))
