import numpy as np

class SimpleSpline6FDesignMatrix:
    def __init__(self, tau1: float, tau2: float, tau3: float, cds_maturity_matrix: np.array, z_maturity_matrix: np.array):
        self.tau1 = tau1
        self.tau2 = tau2
        self.tau3 = tau3
        self.cds_maturity_matrix = cds_maturity_matrix
        self.z_maturity_matrix = z_maturity_matrix

    @staticmethod
    def _m_states():
        return 6

    @staticmethod
    def column_wise_stack(A, B):
        A_tmp = np.concatenate((A, np.zeros((B.shape))), axis=1)
        B_tmp = np.concatenate((np.zeros((A.shape)), B), axis=1)
        return np.concatenate((A_tmp, B_tmp), axis=2)

    def compute_spline_regressors(self, ttm):
        n, p = ttm.shape
        z1 = ttm - self.tau1
        z2 = (ttm - self.tau2)**2
        z3 = (ttm - self.tau3)**3
        return np.concatenate((z1.reshape(n, p, 1), z2.reshape(n, p, 1), z3.reshape(n, p, 1)), axis=2)

    def make_design_matrix(self):
        spline_cds = self.compute_spline_regressors(ttm=self.cds_maturity_matrix)
        spline_zv = self.compute_spline_regressors(ttm=self.z_maturity_matrix)
        Z = self.column_wise_stack(spline_cds, spline_zv)
        return Z

# from time import time
# from random import choices
# p = 5
# n = 1
# tau1, tau2, tau3 = 1/12, 15., 30.
# maturity_matrix = np.array(choices(np.linspace(1/13, 31, 10), k=n*p)).reshape(n,p)
# start = time()
# pwcnndm = SimpleSpline6FDesignMatrix(tau1, tau2, tau3, maturity_matrix,maturity_matrix/2)
# Z = pwcnndm.make_design_matrix()
# end = time()
# print(end - start)
# print(Z[0].round())



