import numpy as np

class NelsonSiegel4FDesignMatrix:
    def __init__(self, lmbdas: np.array,  cds_maturity_matrix: np.array, z_maturity_matrix: np.array):
        self.lmbdas = lmbdas
        self.cds_maturity_matrix = cds_maturity_matrix
        self.z_maturity_matrix = z_maturity_matrix
        self.maturity_matrix_all = np.concatenate((self.cds_maturity_matrix, self.z_maturity_matrix), axis=1)

    @staticmethod
    def _n_lmbdas():
        return 4

    @staticmethod
    def _m_states():
        return 4

    def accept_lmbdas(self):
        return True

    @staticmethod
    def column_wise_stack(A, B):
        n, cols_A = A.shape
        n, cols_B = B.shape
        tot_cols = cols_A + cols_B
        A_tmp = np.concatenate((A, np.zeros((n, cols_B))), axis=1).reshape(n, tot_cols, 1)
        B_tmp = np.concatenate((np.zeros((n, cols_A)), B), axis=1).reshape(n, tot_cols, 1)
        return np.concatenate((A_tmp, B_tmp), axis=2)

    def make_design_matrix(self):
        n, p = self.maturity_matrix_all.shape
        all_ttm = self.maturity_matrix_all
        cds_ttm = self.cds_maturity_matrix
        z_ttm = self.z_maturity_matrix
        all_ttm_shifted = all_ttm #- 0.4999

        # COMMON SLOPE AND SHIFTED-CURVATURE WITH AN IDIO COMMON SLOPE PLUS IDIO SLOPES
        lmbda_1, lmbda_2, lmbda_cds, lmbda_z = self.lmbdas.flatten()
        slope_c = (1 - np.exp(-lmbda_1 * all_ttm)) / (lmbda_1 * all_ttm)
        curvature_c = (1 - np.exp(-lmbda_2 * all_ttm_shifted)) / (lmbda_2 * all_ttm_shifted) - np.exp(-lmbda_2 * all_ttm_shifted)
        # curvature_c[all_ttm <= 0.4999] = 0
        slope_cds = (1 - np.exp(-lmbda_cds * cds_ttm)) / (lmbda_cds * cds_ttm)
        slope_z = (1 - np.exp(-lmbda_z * z_ttm)) / (lmbda_z * z_ttm)
        Z = np.concatenate((slope_c.reshape(n, p, 1), curvature_c.reshape(n, p, 1), self.column_wise_stack(slope_cds, slope_z)), axis=2)

        # # COMMON SLOPE AND SHIFTED-CURVATURE WITH AN IDIO COMMON SLOPE PLUS IDIO SLOPES
        # lmbda_1 = self.lmbdas.flatten()
        # slope_c = (1 - np.exp(-lmbda_1 * all_ttm)) / (lmbda_1 * all_ttm)
        # curvature_c = (1 - np.exp(-lmbda_1 * all_ttm_shifted)) / (lmbda_1 * all_ttm_shifted) - np.exp(-lmbda_1 * all_ttm_shifted)
        # # curvature_c[all_ttm <= 0.4999] = 0
        # slope_cds = (1 - np.exp(-lmbda_1 * cds_ttm *2)) / (lmbda_1 * cds_ttm *2)
        # slope_z = (1 - np.exp(-lmbda_1 * z_ttm *2)) / (lmbda_1 * z_ttm *2)
        # Z = np.concatenate((slope_c.reshape(n, p, 1), curvature_c.reshape(n, p, 1), self.column_wise_stack(slope_cds, slope_z)), axis=2)


        return Z

# from random import choices
# p = 10
# n = 1
# lmbdas = np.array([1, 2, 3, 4])
# maturity_matrix = np.array(choices(np.linspace(1/13, 2, 10), k=n*p)).reshape(n,p)
#
# from time import time
# mat = np.linspace(1/13, 31, 10)
# start = time()
# cns = NelsonSiegel4FDesignMatrix(lmbdas, maturity_matrix, maturity_matrix/2 )
# Z = cns.make_design_matrix()
# end = time()
# print(end - start)
# print(Z)



