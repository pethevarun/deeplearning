from .config import TRAIN_END, VAL_END, TEST_END, STRIDE, H_MAX

def get_origins(dataset="ETTh1", stride=STRIDE, h_max=H_MAX):
    """Row positions of the FIRST forecast point. Training data = rows [0, origin).
    Test origins: VAL_END .. TEST_END - h_max inclusive, so every window stays in the test block."""
    return list(range(VAL_END, TEST_END - h_max + 1, stride))

def get_val_origins(stride=STRIDE, h_max=H_MAX, start=None):
    """Validation origins (for tuning / conformal calibration). Windows end inside val block."""
    start = start if start is not None else TRAIN_END
    return list(range(start, VAL_END - h_max + 1, stride))

def train_slice(series, origin):
    """The only way to get training data for an origin."""
    return series.iloc[:origin]
