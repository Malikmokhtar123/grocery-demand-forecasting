"""Simple baselines: seasonal naive and 28-day moving average."""
import numpy as np

from data import HORIZON


def seasonal_naive(Y, origin, season=7):
    """Repeat the last 7 observed days four times."""
    last = Y[:, origin - season:origin]
    reps = int(np.ceil(HORIZON / season))
    return np.tile(last, reps)[:, :HORIZON].astype(np.float64)


def moving_average(Y, origin, window=28):
    """Flat line at the mean of the last 28 days."""
    m = Y[:, origin - window:origin].mean(1, keepdims=True)
    return np.repeat(m, HORIZON, axis=1).astype(np.float64)
