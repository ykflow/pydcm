import numpy as np
import pandas as pd


class PieceWiseConstantNearestNeighborDesignMatrix:
    def __init__(self, pillars: np.array, maturity_matrix: np.array, benchmark: float=5.):
        self.pillars = pillars
        self.maturity_matrix = maturity_matrix
        self.benchmark = benchmark

    def find_nearest_pillar_neigbor(self, maturity_row: np.array):
        nearest_pillars = np.zeros_like(maturity_row) * np.nan
        observed = np.invert(np.isnan(maturity_row))
        idx = np.nanargmin(np.abs(np.subtract.outer(self.pillars.T, maturity_row[observed])[0]), axis=0)
        nearest_pillars[observed] = self.pillars[idx].flatten()
        return nearest_pillars

    def make_design_matrix(self):
        n, p = self.maturity_matrix.shape
        m = self.pillars.shape[0]
        Z = np.zeros((n, p, m-1))
        for t in range(n):
            dummies = pd.get_dummies(self.find_nearest_pillar_neigbor(self.maturity_matrix[t]))
            cols = dummies.columns
            diff = np.setdiff1d(self.pillars, cols)
            dummies[diff] = 0.
            dummies = dummies[self.pillars.flatten()].astype(float)
            idx = dummies[dummies[self.benchmark] == 1].index
            dummies.loc[idx, :] = - 1.
            Z[t] = dummies.drop(self.benchmark, axis=1).values
        return Z



# from random import choices
# p = 100
# n = 2500
# pillars = np.array([0.5, 1, 3, 5, 7, 10, 15, 20, 30]).reshape(9,1)
# maturity_matrix = np.array(choices(range(31), k=n*p)).reshape(n,p)
#
# from time import time
# start = time()
# pwcnndm = PieceWiseConstantNearestNeighborDesignMatrix(pillars, maturity_matrix)
# pwcnndm.make_design_matrix()
# end = time()
# print(end - start)



