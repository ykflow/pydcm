import numpy as np
from scipy.interpolate import interp1d


class ConfigMonteCarloExperiment:
    def __init__(self, sticky_bonds: bool=False, range_nobs_zv: list=None):
        self.sticky_bonds = sticky_bonds
        self.range_nobs_zv = range_nobs_zv
        self._tau_min = 0
        self._tau_mid = 5
        self._tau_mid = 15

        self._n = 3000
        self._burn_in = 500
        self._n_total = self._n + self._burn_in
        self._target_tenors = np.array([0.5, 1, 3, 5, 7, 10]).reshape(6,1)
        self._variance_pillars = np.array([0.5, 1, 3, 5, 7, 10]).reshape(6,1)
        self._pillar_variances_cds = np.array([4, 2, 1, 5, 2, 1]).reshape(6,1)
        self._pillar_variances_zv = np.array([4, 2, 1, 5, 2, 1]).reshape(6,1)
        self._target_labels = [r'$f_{c}$', r'$f_{b}$', 'b(6M)', 'b(1Y)', 'b(3Y)', 'b(5Y)', 'b(7Y)', 'b(10Y)']

        self._sigma2_cds_func = interp1d(x=self._variance_pillars.flatten(), y=self._pillar_variances_cds.flatten(), bounds_error=False, fill_value='extrapolate')
        self._sigma2_zv_func = interp1d(x=self._variance_pillars.flatten(), y=self._pillar_variances_zv.flatten(), bounds_error=False, fill_value='extrapolate')

        self._ttm_grid = np.concatenate((np.array([1/12, 0.5]), np.arange(1, 13)))
        self._ttm_grid_probability = np.array([2, 3, 7, 12, 15, 16, 10, 8, 7, 7, 7, 4, 2]) / 100
        self._ttm_grid_dense = np.array([])
        self._ttm_grid_dense_probability = np.array([])
        for i in range(len(self._ttm_grid)-1):
            self._ttm_grid_dense = np.concatenate((self._ttm_grid_dense,
                                                   np.linspace(self._ttm_grid[i], self._ttm_grid[i+1], 100)), axis=0)
            self._ttm_grid_dense_probability = np.concatenate((self._ttm_grid_dense_probability,
                                                               np.repeat([self._ttm_grid_probability[i]], 100)), axis=0)
        self._ttm_grid_dense_probability /= 100

        self._lmbda_cds = 1
        self._lmbda_zv = .5

    def _nelson_siegel_regressors(self, tau, lmbda):
        tmp = lmbda * tau
        tmp1 = np.exp(-tmp)
        slope = (1 - tmp1) / tmp
        curvature = slope - tmp1
        return np.concatenate((slope, curvature), axis=2)

    def compute_targets(self):
        p = len(self._target_tenors)
        ttm = self._target_tenors.reshape(1, p, 1)
        ones = np.ones((p,1))
        zeros = np.zeros((p,2))
        Z_fixed_cds = np.concatenate((ones, ones), axis=1)
        Z_fixed_zv = np.concatenate((ones, -ones), axis=1)
        Z_cds = np.concatenate((Z_fixed_cds, self._nelson_siegel_regressors(tau=ttm, lmbda=self._lmbda_cds)[0], zeros), axis=1)
        Z_zv = np.concatenate((Z_fixed_zv, zeros, self._nelson_siegel_regressors(tau=ttm, lmbda=self._lmbda_zv)[0]), axis=1)

        basis = np.zeros((self._n,p,1))
        for t in range(self._n):
            basis[t] = (Z_cds - Z_zv) @ self._alpha[t]

        self._targets = np.concatenate((self._alpha[:, :2].reshape(self._n, 2), basis.reshape(self._n, p)), axis=1)

    def _sim_common_states(self):
        T = np.diag(np.array([0.99, 0.98]))
        Q = np.diag(np.array([9, 4]))
        sqrtQ = np.sqrt(Q)
        c = np.array([[1.5, 0]]).reshape(2,1)
        np.random.seed(7)
        eta = np.random.normal(size=(self._n_total,2,1))
        alpha = np.zeros((self._n_total,2,1))
        for t in range(self._n_total-1):
            alpha[t+1] = c + T @ alpha[t] + sqrtQ @ eta[t]

        self._alpha_c = alpha[self._burn_in:]

    def _sim_correlated_states(self, c: np.array, seed: int):
        T = np.diag(np.array([0.95, 0.95]))
        Q = np.array([[1, 0.9],
                      [0.9, 1]])
        sqrtQ = np.linalg.cholesky(Q)
        np.random.seed(seed)
        eta = np.random.normal(size=(self._n_total,2,1))
        alpha = np.zeros((self._n_total,2,1))
        for t in range(self._n_total-1):
            alpha[t+1] = c + T @ alpha[t] + sqrtQ @ eta[t]
        return alpha[self._burn_in:]

    def _simulate_all_states(self):
        self._sim_common_states()
        self._alpha_slope = self._sim_correlated_states(c=-np.ones((2,1))*3, seed=0)
        self._alpha_curvature = self._sim_correlated_states(c=-np.ones((2,1))*3, seed=5)
        self._alpha = np.concatenate((self._alpha_c.reshape(self._n, 2),
                                      self._alpha_slope[:, 0], self._alpha_curvature[:, 0],
                                      self._alpha_slope[:, 1], self._alpha_curvature[:, 1]),
                                     axis=1).reshape(self._n,6,1)

    def _simulate_maturity_matrices(self):
        np.random.seed(None)
        p_cds = self._target_tenors.shape[0]
        cds_ttm = np.zeros((self._n, p_cds, 1))
        for t in range(self._n):
            for i in range(p_cds):
                cds_ttm[t, i] = np.random.uniform(low=self._target_tenors[i]*0.9, high=self._target_tenors[i]*1.1)

        if self.sticky_bonds:
            self._nobs_per_cross_section = [1] * self._n
            zv_ttm =  np.zeros((self._n, p_cds, 1))
            for t in range(self._n):
                for i in range(p_cds):
                    zv_ttm[t, i] = np.random.uniform(low=self._target_tenors[i] * 0.9, high=self._target_tenors[i] * 1.1)

        else:
            self._nobs_per_cross_section = []
            for i in self.range_nobs_zv:
                self._nobs_per_cross_section += [i] * int(self._n / 3)
            zv_ttm = np.zeros((self._n, max(self._nobs_per_cross_section), 1)) * np.nan
            for t in range(self._n):
                p = self._nobs_per_cross_section[t]
                if p != 0:
                    zv_ttm[t, :p] = np.random.choice(self._ttm_grid_dense, p=self._ttm_grid_dense_probability, replace=False, size=p).reshape(p,1)

        self._cds_ttm = cds_ttm
        self._zv_ttm = zv_ttm

        self._p_cds = p_cds
        self._p_zv = zv_ttm.shape[1]
        self._p = self._p_cds + self._p_zv

    def simulate(self):
        self._simulate_all_states()
        self._simulate_maturity_matrices()

        y = np.zeros((self._n,self._p,1)) * np.nan
        np.random.seed(None)
        eps = np.random.normal(size=(self._n,self._p,1))
        sigma2_eps = np.concatenate((self._sigma2_cds_func(self._cds_ttm), self._sigma2_cds_func(self._zv_ttm)), axis=1)
        sigma_eps = np.sqrt(sigma2_eps)

        ones = np.ones((self._p, 1))
        ones_basis = ones.copy()
        ones_basis[self._p_cds:] = -1
        Z_fixed = np.kron(np.ones((self._n,1)), np.concatenate((ones, ones_basis), axis=1)).reshape(self._n, self._p, 2)
        ns_cds = self._nelson_siegel_regressors(tau=self._cds_ttm, lmbda=self._lmbda_cds)
        ns_zv = self._nelson_siegel_regressors(tau=self._zv_ttm, lmbda=self._lmbda_zv)
        Z_spline1 = np.concatenate((ns_cds, np.zeros_like(ns_zv)), axis=1)
        Z_spline2 = np.concatenate((np.zeros_like(ns_cds), ns_zv), axis=1)
        Z = np.concatenate((Z_fixed, Z_spline1, Z_spline2), axis=2)

        for t in range(self._n):
            y[t] = Z[t] @ self._alpha[t] + sigma_eps[t] * eps[t]

        self._y = y


# import matplotlib.pyplot as plt
# bcs = ConfigMonteCarloExperiment()
# bcs.simulate()
# bcs.compute_basis()
#
# fig, ax = plt.subplots(figsize=(20,10))
# ax.plot(bcs._y.reshape(3000, 8))
# plt.tight_layout()
# plt.show()
#
#
# fig, ax = plt.subplots(figsize=(20,10))
# ax.plot(bcs._basis.reshape(3000, 7)[:100, :-1])
# plt.tight_layout()
# plt.show()
#
# print(np.nansum(bcs._cds_ttm))
# print(np.nansum(bcs._zv_ttm))