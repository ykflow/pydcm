import numpy as np


class PieceWiseLinearEffectCodedKnotsDesignMatrix:
    def __init__(self, pillars: np.array, cds_maturity_matrix: np.array, z_maturity_matrix: np.array,):
        self.pillars = pillars
        self.pillars.sort()
        self.cds_maturity_matrix = cds_maturity_matrix
        self.z_maturity_matrix = z_maturity_matrix
        self._m = self.pillars.shape[0]

    def find_nearest_neigbors_pillars(self, maturity: np.float64):
        if np.isnan(maturity):
            left_tenor = 0.
            right_tenor = 0.
            return left_tenor, right_tenor

        left_pillars = self.pillars[self.pillars <= maturity]
        right_pillars = self.pillars[self.pillars >= maturity]
        if not left_pillars.any():
            left_idx = 1
            right_idx = 0
            tenor_left = self.pillars[left_idx]
            tenor_right = self.pillars[right_idx]
        elif not right_pillars.any():
            left_idx = self.pillars.flatten().shape[0] - 2
            right_idx = self.pillars.flatten().shape[0] - 1
            tenor_left = self.pillars[left_idx]
            tenor_right = self.pillars[right_idx]
        else:
            left_idx = np.nanargmin(np.abs(left_pillars - maturity))
            right_idx = np.nanargmin(np.abs(right_pillars - maturity))
            tenor_left = left_pillars[left_idx]
            tenor_right = right_pillars[right_idx]
        return tenor_left, tenor_right

    def linearly_weighted_row(self, left_tau, right_tau, tau):
        row = np.zeros((1, self.pillars.shape[0]), dtype=np.float64)
        left_idx = np.where(self.pillars == left_tau)[0]
        right_idx = np.where(self.pillars == right_tau)[0]

        if left_tau == right_tau:
            weight = 1.
            row[:, left_idx] += weight
        else:
            left_weight = (right_tau - tau) / (right_tau - left_tau)
            right_weight = (tau - left_tau) / (right_tau - left_tau)
            row[:, left_idx] += left_weight
            row[:, right_idx] += right_weight

        return row

    def make_design_matrix_foreach_t(self, ttm_matrix):
        n, p = ttm_matrix.shape
        Z = np.zeros((n, p, self._m))
        for t in range(n):
            for i in range(p):
                tau = ttm_matrix[t, i]
                left_tau, right_tau = self.find_nearest_neigbors_pillars(maturity=tau)
                Z[t, i] = self.linearly_weighted_row(left_tau, right_tau, tau)
        return Z

    def make_design_matrix(self):
        Z_cds = self.make_design_matrix_foreach_t(self.cds_maturity_matrix)
        Z_zv = self.make_design_matrix_foreach_t(self.z_maturity_matrix)
        Z = np.concatenate((Z_cds, -Z_zv), axis=1)
        return Z



# from random import choices
# p = 5
# n = 1
# pillars = np.array([0.5, 1, 3, 5, 7, 10, 15, 20, 30]).reshape(9,1)
# maturity_matrix = np.array(choices(np.linspace(1/13, 31, 10), k=n*p)).reshape(n,p)
#
# from time import time
# mat = np.array([0.5, 1, 3, 4, 5, 7, 10, 15, 20, 30]).reshape(10,1)
# start = time()
# pwcnndm = PieceWiseLinearEffectCodedKnotsDesignMatrix(pillars, mat.T, mat.T)
# Z = pwcnndm.make_design_matrix()
# end = time()
# print(end - start)
# print(Z[0].round(3))
# #
#
#
#
#
#
#
#
#
#
#
#
# DAYS = 360
# MONTHS = 12
# pillars = np.array([3, 5, 7, 10]).reshape(4,1)
# maturity_matrix_cds = np.array([3+8/DAYS, 5+10/DAYS, 7+15/DAYS]).reshape(3,1)
# maturity_matrix_zv = np.array([2+11*MONTHS/DAYS, 5+7*MONTHS/DAYS, 8+9/DAYS]).reshape(3,1)
#
# from time import time
# start = time()
# pwcnndm = PieceWiseLinearEffectCodedKnotsDesignMatrix(pillars, maturity_matrix_cds.T, maturity_matrix_zv.T)
# Z = pwcnndm.make_design_matrix()
# print(Z[0])
# end = time()
# print(end - start)

