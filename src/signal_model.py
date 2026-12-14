"""Order flow signal: predict the next bar's return from bars that have already closed."""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


def features(ofi: np.ndarray, close: np.ndarray, trades: np.ndarray) -> np.ndarray:
    """Row t uses bars t, t-1 and t-2 only, so it is known when bar t closes."""
    lag = lambda x, k: np.concatenate([np.zeros(k), x[:-k]])
    ret = np.concatenate([[0.0], np.diff(np.log(close))]) * 1e4
    return np.column_stack([ofi, lag(ofi, 1), lag(ofi, 2), ret, lag(ret, 1), np.log(trades)])


def next_return(close: np.ndarray) -> np.ndarray:
    """Return over bar t+1 in basis points. The last row has no answer."""
    return np.concatenate([np.diff(np.log(close)), [np.nan]]) * 1e4


class OrderFlowModel:
    def fit(self, x: np.ndarray, y: np.ndarray) -> "OrderFlowModel":
        ok = np.isfinite(y)
        self.scale = StandardScaler().fit(x[ok])
        self.model = Ridge(alpha=1.0).fit(self.scale.transform(x[ok]), y[ok])
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict(self.scale.transform(x))
