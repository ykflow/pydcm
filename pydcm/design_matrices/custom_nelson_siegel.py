import numpy as np

class CustomNelsonSiegelDesignMatrix:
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
        return 6

    @staticmethod
    def column_wise_stack(A, B):
        n, cols_A = A.shape
        n, cols_B = B.shape
        tot_cols = cols_A + cols_B
        A_tmp = np.concatenate((A, np.zeros((n, cols_B))), axis=1).reshape(n, tot_cols, 1)
        B_tmp = np.concatenate((np.zeros((n, cols_A)), B), axis=1).reshape(n, tot_cols, 1)
        return np.concatenate((A_tmp, B_tmp), axis=2)

    @staticmethod
    def row_wise_stack(A, B):
        n, cols_A = A.shape
        n, cols_B = B.shape
        return np.concatenate((A.reshape(n, cols_A, 1), B.reshape(n, cols_B, 1)), axis=1)

    @staticmethod
    def add_zeros(A, p, below=True):
        n, _ = A.shape
        A_tmp = np.concatenate((A, np.zeros((n, p))), axis=1) if below else np.concatenate((np.zeros((n, p)), A), axis=1)
        n, p = A_tmp.shape
        return A_tmp.reshape(n,p,1)

    def accept_lmbdas(self):
        # lmbda1, lmbda2, lmbda3 = self.lmbdas.flatten()
        # accept = True if (lmbda1 < lmbda2) and (lmbda1 < lmbda3) else False
        # return accept
        return True

    def make_design_matrix(self):
        n, p = self.maturity_matrix_all.shape
        all_ttm = self.maturity_matrix_all
        cds_ttm = self.cds_maturity_matrix
        z_ttm = self.z_maturity_matrix
        all_ttm_shifted = all_ttm  # - 0.4999
        p_c, p_z = cds_ttm.shape[1], z_ttm.shape[1]
        lmbda1 = self.lmbdas.flatten()
        slope_c = (1 - np.exp(-lmbda1 * all_ttm)) / (lmbda1 * all_ttm)
        # curvature_c = (1 - np.exp(-lmbda1 * all_ttm)) / (lmbda1 * all_ttm) - np.exp(-lmbda1 * all_ttm)

        #
        # slope_cds_ec = (1 - np.exp(-lmbda1 * cds_ttm)) / (lmbda1 * cds_ttm)
        # slope_z_ec = (1 - np.exp(-lmbda1 * z_ttm)) / (lmbda1 * z_ttm)

        # curvature_cds_ec = slope_cds_ec - np.exp(-lmbda1 * cds_ttm)
        # curvature_z_ec = slope_z_ec - np.exp(-lmbda1 * z_ttm)

        slope_cds = (1 - np.exp(-lmbda1 * cds_ttm)) / (lmbda1 * cds_ttm)
        # curvature_cds = slope_cds - np.exp(-lmbda2 * cds_ttm)
        #
        slope_z = (1 - np.exp(-lmbda1 * z_ttm)) / (lmbda1 * z_ttm)
        # curvature_z = slope_z - np.exp(-lmbda2* z_ttm)
        ones_c = np.ones((n,p,1))
        ones_cds = np.ones((n,p_c))
        ones_z = np.ones((n,p_z))
        # ones_c = np.concatenate((ones_cds.reshape(n,p_c,1) * beta1, ones_z.reshape(n,p_z,1) * beta2), axis=1)
        # slope_c = np.concatenate((slope_cds.reshape(n, p_c, 1) * beta3, slope_z.reshape(n, p_z, 1) * beta4), axis=1)

        Z = np.concatenate((
            # slope_c.reshape(n,p,1),  #curvature_c.reshape(n,p,1),
            #                  self.row_wise_stack(slope_cds_ec+curvature_cds_ec, -slope_z_ec-curvature_z_ec),
            #                  self.add_zeros(slope_cds, p_z) + self.add_zeros(curvature_cds, p_z)*0,
            #                  self.add_zeros(slope_z, p_c, False) + self.add_zeros(curvature_z, p_c, False) *0,
            #                  self.row_wise_stack(slope_cds_ec, -slope_z_ec),
            # slope_c.reshape(n, p, 1) *0 +1,
            # curvature_c.reshape(n, p, 1),
            # self.column_wise_stack(slope_cds, slope_z) *0 +1,
            # curvature_c.reshape(n,p,1),
            # self.row_wise_stack(slope_cds_ec, -slope_z_ec),
            # self.add_zeros(slope_cds, p_z),
            #                  self.add_zeros(slope_z, p_c, False)
            self.column_wise_stack(ones_cds, ones_z),
            self.column_wise_stack(slope_cds, slope_z),
            ones_c,
            slope_c.reshape(n,p,1)

                             ), axis=2)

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



