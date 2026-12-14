"""Workload predictors. All predict demand H steps ahead (H=3 -> 15 minutes,
roughly the time a new VM needs to boot and join)."""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from traces import DAY

H = 3
LAGS = 12
WEEK = 7 * DAY


def features(x, scale):
    """Feature rows for every t where all inputs exist; row t predicts x[t+H].
    Values are divided by the service's scale so one model fits all services."""
    n = len(x)
    t = np.arange(WEEK + 1, n - H)
    z = x / scale
    cols = [z[t - k] for k in range(LAGS)]
    cs = np.concatenate([[0.0], np.cumsum(z)])
    cols.append((cs[t + 1] - cs[t + 1 - LAGS]) / LAGS)          # mean of the last hour
    for off in (-1, 0, 1):
        cols.append(z[t + H - DAY + off])
    cols.append(z[t + H - WEEK])
    hod = ((t + H) % DAY) / DAY
    cols += [np.sin(2 * np.pi * hod), np.cos(2 * np.pi * hod), (((t + H) // DAY) % 7 >= 5).astype(float)]
    X = np.stack(cols, axis=1)
    y = z[t + H]
    return t, X, y


class Naive:
    name = "Last value"
    def fit(self, X, y): return self
    def predict(self, X): return X[:, 0]


class SeasonalNaive:
    name = "Same time yesterday"
    def fit(self, X, y): return self
    def predict(self, X): return X[:, LAGS + 2]


class MovingAvg:
    name = "Moving average (1 h)"
    def fit(self, X, y): return self
    def predict(self, X): return X[:, LAGS]


class RidgeModel:
    name = "Ridge regression"
    def fit(self, X, y):
        self.m = Ridge(alpha=1.0).fit(X, y)
        return self
    def predict(self, X): return self.m.predict(X)


class GBM:
    name = "Gradient boosting"
    def fit(self, X, y):
        self.m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.08, random_state=0).fit(X, y)
        return self
    def predict(self, X): return self.m.predict(X)


class GBMQuantile:
    name = "Gradient boosting (95% quantile)"
    def fit(self, X, y):
        self.m = HistGradientBoostingRegressor(loss="quantile", quantile=0.95, max_iter=200,
                                               learning_rate=0.08, random_state=0).fit(X, y)
        return self
    def predict(self, X): return self.m.predict(X)


MODELS = [Naive, SeasonalNaive, MovingAvg, RidgeModel, GBM, GBMQuantile]
