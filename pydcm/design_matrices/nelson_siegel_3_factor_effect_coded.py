import numpy as np

class NelsonSiegel3FEffectCodedSlope:
    def __init__(self, lmbdas: np.array,  cds_maturity_matrix: np.array, z_maturity_matrix: np.array):
        self.lmbdas = lmbdas
        self.cds_maturity_matrix = cds_maturity_matrix
        self.z_maturity_matrix = z_maturity_matrix
        self.maturity_matrix_all = np.concatenate((self.cds_maturity_matrix, self.z_maturity_matrix), axis=1)

    @staticmethod
    def _n_lmbdas():
        return 2

    @staticmethod
    def _m_states():
        return 3

    def accept_lmbdas(self):
        return True

    @staticmethod
    def row_wise_stack(A, B):
        n, cols_A = A.shape
        n, cols_B = B.shape
        return np.concatenate((A.reshape(n, cols_A, 1), B.reshape(n, cols_B, 1)), axis=1)

    def make_design_matrix(self):
        n, p = self.maturity_matrix_all.shape
        all_ttm = self.maturity_matrix_all
        cds_ttm = self.cds_maturity_matrix
        z_ttm = self.z_maturity_matrix
        all_ttm_shifted = all_ttm #- 0.4999

        lmbda1, lmbda2 = self.lmbdas.flatten()
        slope_c = (1 - np.exp(-lmbda1 * all_ttm)) / (lmbda1 * all_ttm)
        curvature_c = (1 - np.exp(-lmbda1 * all_ttm_shifted)) / (lmbda1 * all_ttm_shifted) - np.exp( -lmbda1 * all_ttm_shifted)
        # curvature_c[all_ttm <= 0.4999] = 0
        slope_cds = (1 - np.exp(-lmbda2 * cds_ttm)) / (lmbda2 * cds_ttm)
        slope_z = (1 - np.exp(-lmbda2 * z_ttm)) / (lmbda2 * z_ttm)
        Z = np.concatenate((slope_c.reshape(n, p, 1), curvature_c.reshape(n, p, 1), self.row_wise_stack(slope_cds, -slope_z)), axis=2)

        return Z

# from random import choices
# p = 1000
# n = 2500
# lmbdas = np.array([1, 2, 3])
# maturity_matrix = np.array(choices(np.linspace(1/13, 31, 10), k=n*p)).reshape(n,p)
#
# from time import time
# mat = np.linspace(1/13, 31, 10)
# start = time()
# cns = CustomNelsonSiegelDesignMatrix(lmbdas, maturity_matrix, maturity_matrix/2 )
# Z = cns.make_design_matrix()
# end = time()
# print(end - start)



