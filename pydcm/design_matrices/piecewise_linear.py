import numpy as np


class PieceWiseLinearDesignMatrix:
    def __init__(self, pillars: np.array, maturity_matrix: np.array, benchmark=5., drop_benchmark:bool=True):
        self.pillars = pillars
        self.pillars.sort()
        self.maturity_matrix = maturity_matrix
        self.benchmark = benchmark
        self.drop_benchmark = drop_benchmark
        self._loc_benchmark = np.argwhere(self.pillars == self.benchmark)[0][0]
        self._m = self.pillars.shape[0] - 1 if self.drop_benchmark else self.pillars.shape[0]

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

        if left_tau == self.benchmark and right_tau == self.benchmark:
            row -= 1.
        elif left_tau == right_tau:
            weight = 1.
            row[:, left_idx] += weight
        elif left_tau == self.benchmark:
            left_weights = - (right_tau - tau) / (right_tau - left_tau)
            right_weight = (2. * tau - left_tau - right_tau) / (right_tau - left_tau)
            row += left_weights
            row[:, right_idx] = right_weight
        elif right_tau == self.benchmark:
            left_weight = (left_tau + right_tau - 2 * tau) / (right_tau - left_tau)
            right_weights = - (tau - left_tau) / (right_tau - left_tau)
            row += right_weights
            row[:, left_idx] = left_weight
        else:
            left_weight = (right_tau - tau) / (right_tau - left_tau)
            right_weight = (tau - left_tau) / (right_tau - left_tau)
            row[:, left_idx] += left_weight
            row[:, right_idx] += right_weight

        row = np.delete(row, self._loc_benchmark, axis=1) if self.drop_benchmark else row
        return row

    def make_design_matrix(self):
        n, p = self.maturity_matrix.shape
        Z = np.zeros((n, p, self._m))
        for t in range(n):
            for i in range(p):
                tau = self.maturity_matrix[t,i]
                left_tau, right_tau = self.find_nearest_neigbors_pillars(maturity=tau)
                Z[t, i] = self.linearly_weighted_row(left_tau, right_tau, tau)
        return Z


#
#
#
#
#
#
#
#
#
# from random import choices
# p = 100
# n = 2500
# pillars = np.array([0.5, 1, 3, 5, 7, 10, 15, 20, 30]).reshape(9,1)
# maturity_matrix = np.array(choices(np.linspace(1/13, 31, 10), k=n*p)).reshape(n,p)
#
# from time import time
# mat =np.linspace(1/13, 31, 10)
# start = time()
# pwcnndm = PieceWiseLinearDesignMatrix(pillars, maturity_matrix)
# Z = pwcnndm.make_design_matrix()
# end = time()
# print(end - start)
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
#
# from random import choices
# p = 16
# n = 1
# DAYS = 360
# MONTHS = 12
# pillars = np.array([3, 5, 7, 10]).reshape(4,1)
# maturity_matrix = np.array([3+8/DAYS, 5+10/DAYS, 7+15/DAYS, 2+11*MONTHS/DAYS, 5+7*MONTHS/DAYS, 8+9/DAYS]).reshape(6,1)
#
# from time import time
# mat = np.linspace(1/13, 31, 10)
# start = time()
# pwcnndm = PieceWiseLinearDesignMatrix(pillars, maturity_matrix)
# Z = pwcnndm.make_design_matrix()
# end = time()
# print(end - start)

