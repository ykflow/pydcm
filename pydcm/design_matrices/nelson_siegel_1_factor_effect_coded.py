import numpy as np

class NelsonSiegel1FEffectCodedSlope:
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
        return 1

    def accept_lmbdas(self):
        return True

    @staticmethod
    def row_wise_stack(A, B):
        n, cols_A = A.shape
        n, cols_B = B.shape
        return np.concatenate((A.reshape(n, cols_A, 1), B.reshape(n, cols_B, 1)), axis=1)

    def make_design_matrix(self):
        cds_ttm = self.cds_maturity_matrix
        z_ttm = self.z_maturity_matrix

        lmbda1 = self.lmbdas.flatten()
        slope_cds = (1 - np.exp(-lmbda1 * cds_ttm)) / (lmbda1 * cds_ttm)
        slope_z = (1 - np.exp(-lmbda1 * z_ttm)) / (lmbda1 * z_ttm)
        Z = self.row_wise_stack(slope_cds, -slope_z)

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



