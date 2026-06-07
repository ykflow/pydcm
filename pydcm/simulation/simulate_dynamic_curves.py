import numpy as np
from random import choices
from design_matrices.design_matrix_builder import DesignMatrixBuilder
from filters.kalman_inits import stationary_inits


class SimulateDynamicCurves:
    def __init__(self, n, p_cds, p_rbz, c, phi, sigma_eta, sigma_eps, burn_in=500):
        self.n = n
        self.p = p_cds + p_rbz
        self.p_cds = p_cds
        self.p_rbz = p_rbz
        self.c = c
        self.phi = phi
        self.sigma_eta = sigma_eta
        self.sigma_eps = sigma_eps
        self.burn_in = burn_in
        self._length = self.n + self.burn_in

        self._pillars = np.array([0.5, 1, 3, 5, 7, 10, 15, 20, 30]).reshape(9, 1)

        DAYS = 360
        MONTHS = 12
        self._buckets = [(29/DAYS, 6/MONTHS), (6/MONTHS, 1.),
                            (1., 2.), (2., 3.), (3., 4.),
                            (4., 5.),
                            (5., 6.), (6., 7.), (7., 8.), (8., 9.), (9., 10.),
                            (10., 15.), (15., 20.), (20., 25.), (25., 30.)]

    def generate_maturity_matrices(self):
        self._cds_maturity = np.array(choices(np.array([0.5, 1, 3, 5, 7, 10, 15, 20, 30]),
                                            k=self._length * self.p_cds)).reshape(self._length, self.p_cds)
        self._z_maturity = np.array(choices(np.linspace(1 / 12, 30, 100),
                                            k=self._length * self.p_rbz)).reshape(self._length, self.p_rbz)

    def specify_design(self, nelson_siegel=False, idio_decay=False, cubic_spline=False, seperate_splines=False,
                       add_pw_nearest=False, add_pw_buckets=False, add_pw_linear=False, benchmark_pillar=5.,
                       benchmark_bucket=(4., 5.), lmbda1=0.1, lmbda2=0.1, tau1=1 / 12, tau2=15, tau3=30):

        self._dmb = DesignMatrixBuilder(self._cds_maturity, self._z_maturity)
        self._dmb.specify_design_matrix(nelson_siegel, idio_decay, cubic_spline, seperate_splines, add_pw_nearest,
                                        add_pw_buckets, add_pw_linear, self._pillars, self._buckets, benchmark_pillar,
                                        benchmark_bucket, lmbda1, lmbda2, tau1, tau2, tau3)

    def build_design_matrix(self):
        self._Z = self._dmb.build_design_matrix()

    def simulate_curves(self):
        n, p, m = self._Z.shape
        y = np.zeros((n, p, 1))
        alpha = np.zeros((n, m, 1))

        eta = np.random.normal(size=(n, m, 1)) * self.sigma_eta
        eps = np.random.normal(size=(n, p, 1)) * self.sigma_eps

        ones_c = np.ones((m, 1)) * self.c
        T = np.eye(m) * self.phi
        alpha[0] = self.c + eta[0]

        for t in range(n-1):
            alpha[t+1] = ones_c + T @ alpha[t] + eta[t+1]
            y[t+1] = self._Z[t+1] @ alpha[t+1] + eps[t+1]

        R = np.eye(m)
        Q = np.eye(m) * self.sigma_eta **2
        H = np.eye(p) * self.sigma_eps **2
        a1, P1 = stationary_inits(ones_c, T, Q)
        return alpha[self.burn_in:], y[self.burn_in:], self._Z[self.burn_in:], ones_c, T, R, Q, H, a1, P1




