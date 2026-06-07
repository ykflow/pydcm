import numpy as np
import pandas as pd


class PieceWiseConstantBuckettedDesignMatrix:
    def __init__(self, maturity_buckets: list, maturity_matrix: np.array, benchmark: tuple=(4., 5.)):
        self.maturity_buckets = maturity_buckets
        self.maturity_buckets_str = [str(x) for x in self.maturity_buckets]
        self.maturity_matrix = maturity_matrix
        self.benchmark = benchmark
        self.benchmark_str = str(benchmark)

    def extract_pillars(self):
        left_pillars = np.array([x[0] for x in self.maturity_buckets])
        right_pillars = np.array([x[1] for x in self.maturity_buckets])
        return left_pillars, right_pillars

    def find_nearest_bucket(self, maturity_row: np.array):
        buckets = []
        for maturity in maturity_row:
            # print(maturity)
            if np.isnan(maturity):
                buckets.append(np.nan)
            else:
                result = [x[0] < maturity and x[1] >= maturity for x in self.maturity_buckets]
                idx = result.index(True)
                buckets.append(self.maturity_buckets[idx])
        return buckets

    def make_design_matrix(self):
        n, p = self.maturity_matrix.shape
        m = len(self.maturity_buckets)
        Z = np.zeros((n, p, m - 1))
        for t in range(n):
            dummies = pd.get_dummies(self.find_nearest_bucket(self.maturity_matrix[t]), prefix_sep="", prefix="")
            cols = dummies.columns
            diff = list(set(self.maturity_buckets_str) - set(cols.to_list()))
            dummies[diff] = 0.
            dummies = dummies[self.maturity_buckets_str].astype(float)
            dummies.columns = self.maturity_buckets
            idx = dummies[dummies[self.benchmark] == 1.].index
            dummies.loc[idx, :] = - 1.
            Z[t] = dummies.drop(self.benchmark, axis=1).values
        return Z

# from random import choices
# p = 10
# n = 2500
#
# DAYS = 365
# MONTHS = 12
# maturity_buckets = [(30/DAYS, 6/MONTHS), (6/MONTHS, 1.),
#                     (1., 2.), (2., 3.), (3., 4.),
#                     (4., 5.),
#                     (5., 6.), (6., 7.), (7., 8.), (8., 9.), (9., 10.),
#                     (10., 15.), (15., 20.), (20., 25.), (25., 30.)]
#
# maturity_matrix = np.array(choices(np.linspace(35/DAYS, 30, 100), k=n*p)).reshape(n,p)
#
# from time import time
# start = time()
# pwcbdm = PieceWiseConstantBuckettedDesignMatrix(maturity_buckets, maturity_matrix)
# pwcbdm.extract_pillars()
# pwcbdm.find_nearest_bucket(maturity_matrix[0])
# Z = pwcbdm.make_design_matrix()
# end = time()
# print(end - start)

