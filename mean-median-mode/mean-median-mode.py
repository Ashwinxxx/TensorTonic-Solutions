
import numpy as np

def mean_median_mode(x):
    arr = np.asarray(x, dtype=float)
    mean = np.mean(arr)
    median = np.median(arr)
    values, counts = np.unique(arr, return_counts=True)
    mode = values[np.argmax(counts)]
    return {
        "mean": float(mean),
        "median": float(median),
        "mode": float(mode)
    }
