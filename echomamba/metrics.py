import numpy as np


def accuracy(reference, prediction):
    y, p = np.asarray(reference, dtype=float), np.asarray(prediction, dtype=float)
    if y.ndim != 1 or p.shape != y.shape or len(y) < 2 or not np.isfinite([y, p]).all():
        raise ValueError("Expected paired finite predictions for at least two videos")
    error = p - y
    bias = error.mean()
    spread = 1.96 * error.std(ddof=1)
    ss = ((y - y.mean()) ** 2).sum()
    return dict(mae=float(np.abs(error).mean()), rmse=float(np.sqrt(np.mean(error ** 2))),
                r2=float(1 - (error ** 2).sum() / ss) if ss else None,
                pearson_r=float(np.corrcoef(y, p)[0, 1]) if np.ptp(y) and np.ptp(p) else None,
                bias=float(bias), loa_lower=float(bias - spread), loa_upper=float(bias + spread),
                within_5_pp_pct=float(100 * np.mean(np.abs(error) <= 5)))
