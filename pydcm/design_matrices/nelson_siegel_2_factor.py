import numpy as np

class NelsonSiegel2FDesignMatrix:
    def __init__(self, lmbdas: np.array,  cds_maturity_matrix: np.array, z_maturity_matrix: np.array):
        self.lmbdas = lmbdas
        self.cds_maturity_matrix = cds_maturity_matrix
        self.z_maturity_matrix = z_maturity_matrix
        self.maturity_matrix_all = np.concatenate((self.cds_maturity_matrix, self.z_maturity_matrix), axis=1)

    @staticmethod
    def _n_lmbdas():
        return 1

    @staticmethod
    def _m_states():
        return 2

    def accept_lmbdas(self):
        return True

    def make_design_matrix(self):
        n, p = self.maturity_matrix_all.shape
        all_ttm = self.maturity_matrix_all
        all_ttm_shifted = all_ttm - 0.4999

        # COMMON SLOPE AND SHIFTED CURVATURE WITH COMMON LAMBDAS
        lmbda_c = self.lmbdas.flatten()
        slope_c = (1 - np.exp(-lmbda_c * all_ttm)) / (lmbda_c * all_ttm)
        curvature_c = (1 - np.exp(-lmbda_c * all_ttm_shifted)) / (lmbda_c * all_ttm_shifted) - np.exp(-lmbda_c * all_ttm_shifted)
        curvature_c[all_ttm <= 0.4999] = 0
        Z = np.concatenate((slope_c.reshape(n,p,1), curvature_c.reshape(n,p,1)), axis=2)
        return Z

# from random import choices
# p = 10
# n = 1
# lmbdas = np.array([1])
# maturity_matrix = np.array(choices(np.linspace(1/13, 31, 10), k=n*p)).reshape(n,p)
#
# from time import time
# mat = np.linspace(1/13, 31, 10)
# start = time()
# cns = NelsonSiegel2FDesignMatrix(lmbdas, maturity_matrix, maturity_matrix/2 )
# Z = cns.make_design_matrix()
# end = time()
# print(end - start)
# print(Z)


