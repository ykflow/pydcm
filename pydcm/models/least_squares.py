import numpy as np
from numpy.linalg import pinv as inv


class OLS:
    def __init__(self, y: np.array, X: np.array, h:int=None):
        self.y = y
        self.X = X
        self._n, self._p = X.shape
        self.h = np.floor(0.75 * self._n ** (1/3)).astype(int) if h is None else h

    def compute_newey_west_standard_errors(self):
        W = np.zeros((self.h + 1, self._p, self._p))
        XSX = np.zeros((self._p, self._p))

        W[0] = self.X.T @ (np.square(self._eps) * self.X)
        for i in range(1, self.h + 1):
            Ri = self._eps[:-i] * self._eps[i:]
            Ui = self.X[i:, ]
            Vi = self.X[:-i, ]
            W[i] = Vi.T @ (Ri * Ui) + Ui.T @ (Ri * Vi)

        for i in range(self.h + 1):
            XSX += (self._n / (self._n - self._p)) * (1 - i / (self.h + 1)) * W[i]

        VCV = inv(self.X.T @ self.X) @ XSX @ inv(self.X.T @ self.X)
        return VCV


    def fit(self):
        self._beta = inv(self.X.T @ self.X) @ self.X.T @ self.y
        self._eps = self.y - self.X @ self._beta
        self._cov_beta = self.compute_newey_west_standard_errors()
        self._se = np.sqrt(np.diag(self._cov_beta)).reshape(self._p, 1)

        RSS = (self._eps.T @ self._eps).flatten()[0]
        TSS = np.square(self.y - self.y.mean()).sum().flatten()[0]
        self._r2 = 1 - RSS/TSS
        self._adj_r2 = 1 - (1 - self._r2) * (self._n - 1) / (self._n - self._p)
        self._RSS = RSS

