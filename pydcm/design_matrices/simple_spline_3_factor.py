import numpy as np

class SimpleSpline3FDesignMatrix:
    def __init__(self, tau1: float, tau2: float, tau3: float, maturity_matrix: np.array):
        self.tau1 = tau1
        self.tau2 = tau2
        self.tau3 = tau3
        self.maturity_matrix = maturity_matrix

    @staticmethod
    def _m_states():
        return 4

    def compute_spline_regressors(self):
        z1 = self.maturity_matrix - self.tau1
        z2 = (self.maturity_matrix - self.tau2)**2
        z3 = (self.maturity_matrix - self.tau3)**3
        return z1, z2, z3

    def make_design_matrix(self):
        n, p = self.maturity_matrix.shape
        z1, z2, z3 = self.compute_spline_regressors()
        Z = np.concatenate((z1.reshape(n, p, 1), z2.reshape(n, p, 1), z3.reshape(n, p, 1)), axis=2)
        return Z


# from random import choices
# p = 10
# n = 1
# tau1, tau2, tau3 = 1/12, 15., 30.
# maturity_matrix = np.array(choices(np.linspace(1/13, 31, 10), k=n*p)).reshape(n,p)
#
# from time import time
# mat = np.linspace(1/13, 31, 10)
# start = time()
# pwcnndm = SimpleSpline3FDesignMatrix(tau1, tau2, tau3, maturity_matrix)
# Z = pwcnndm.make_design_matrix()
# end = time()
# print(end - start)
# print(Z[0].round())



