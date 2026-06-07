import numpy as np
from numba.experimental import jitclass
from utilities.numba_object_types import type_array_1d, type_array_2d, type_float64, type_int, type_bool


class TransformStaticParametersNelsonSiegelTvpHCustom:
    def __init__(self, m: int, n_variances: int, n_lmbdas: int):

        self.n_variances = n_variances
        self.m = m
        self.n_lmbdas = n_lmbdas
        self.n_c = self.m - 2
        self.n_T = m
        self.n_Q = self.m - 2

        self._k = int(self.n_c + self.n_T + self.n_Q + n_variances + n_lmbdas)

    def from_pos_lb_to_r(self, a: type_array_1d,  lb: type_float64):
        return np.log(a - lb)

    def from_r_to_pos_lb(self, a: type_array_1d,  lb: type_float64):
        return np.exp(a) + lb

    def from_pos_to_r(self, a: type_array_1d):
        return np.log(a)

    def from_r_to_pos(self, a: type_array_1d):
        return np.exp(a)

    def from_min1_plus1_to_r(self, a: type_array_1d):
        return -np.log((1-a)/a) #np.log((1+a)/(1-a))/2

    def from_r_to_min1_plus1(self, a: type_array_1d):
        return np.exp(a)/(1+np.exp(a)) #(np.exp(a) - np.exp(-a))/(np.exp(a) + np.exp(-a))

    def stack(self, c: type_array_2d, T: type_array_2d, Q: type_array_2d, H_variances: type_array_2d, lmbdas: type_array_2d):
        k = int(self._k)
        # Stack parameters
        stacked_params = np.concatenate((c.flatten()[:self.n_c], np.diag(T), np.diag(Q)[:self.n_Q], H_variances.flatten(), lmbdas.flatten()), axis=0).reshape(k, 1)
        return stacked_params

    def unstack(self, stacked_params: type_array_2d):
        m = int(self.m)
        n_variances = int(self.n_variances)
        n_lmbdas = int(self.n_lmbdas)

        # Split stacked param vector
        c = np.concatenate((stacked_params[:self.n_c], np.zeros((2,1))),axis=0).reshape(m,1)
        T = np.diag(stacked_params[self.n_c:(self.n_c+m)].flatten())
        Q = np.diag(np.concatenate((stacked_params[(self.n_c+m):(self.n_c+m+self.n_Q)], np.ones((2,1))), axis=0).flatten())
        H_variances = stacked_params[(self.n_c+m+self.n_Q):(self.n_c+m+self.n_Q + n_variances)].reshape(n_variances)
        lmbdas = stacked_params[(self.n_c+m+self.n_Q + n_variances):].reshape(n_lmbdas, 1)

        return c, T, Q, H_variances, lmbdas

    def transform(self, stacked_params: type_array_2d):
        m = int(self.m)
        k = int(self._k)
        transformed_stacked_params = np.zeros((k,1), dtype=np.float64)

        # transform stacked param vector
        transformed_stacked_params[:self.n_c] = stacked_params[:self.n_c]  # c, no link needed
        transformed_stacked_params[self.n_c:(self.n_c+m)] = self.from_min1_plus1_to_r(stacked_params[self.n_c:(self.n_c+m)])  # diagT
        transformed_stacked_params[(self.n_c+m):] = self.from_pos_to_r(stacked_params[(self.n_c+m):])  # diagQ, H_variances, lmbdas
        return transformed_stacked_params

    def untransform(self, transformed_stacked_params: type_array_2d):
        m = int(self.m)
        k = int(self._k)
        stacked_params = np.zeros((k, 1), dtype=np.float64)

        # untransform stacked param vector
        stacked_params[:self.n_c] = transformed_stacked_params[:self.n_c]  # c, no link needed
        stacked_params[self.n_c:(self.n_c+m)] = self.from_r_to_min1_plus1(transformed_stacked_params[self.n_c:(self.n_c+m)])  # diagT
        stacked_params[(self.n_c+m):] = self.from_r_to_pos(transformed_stacked_params[(self.n_c+m):])  # diagQ, H_variances, lmbdas
        return stacked_params

    def mle_inits(self):
        # Set inits
        scale = 0.25
        c = np.zeros((self.n_c,1), dtype=np.float64)
        diagT = np.ones((self.n_T,1), dtype=np.float64)*0.98
        diagQ = np.ones((self.n_Q,1), dtype=np.float64)*scale*scale
        H_variances = np.ones((self.n_variances, 1), dtype=np.float64) * scale * scale
        lmbdas = np.ones((self.n_lmbdas,1))  #np.arange(1, self.n_lmbdas+1).reshape(self.n_lmbdas,1)

        # Transform inits
        trans_diagT = self.from_min1_plus1_to_r(np.copy(diagT))
        trans_diagQ = self.from_pos_to_r(np.copy(diagQ))
        trans_H_variances = self.from_pos_to_r(np.copy(H_variances))
        trans_lmbdas = self.from_pos_to_r(np.copy(lmbdas))

        # Stack transformed inits
        transformed_stacked_params = np.concatenate((c, trans_diagT, trans_diagQ, trans_H_variances, trans_lmbdas), axis=0)
        return transformed_stacked_params


# n_variances = 5  #DONOTCHTNGE
# m = 3
# n_lmbdas = 3
#
# rsp = TransformStaticParametersNelsonSiegelTvpHCustom(m, n_variances, n_lmbdas)
# inits = rsp.mle_inits()
# untransformed = rsp.untransform(inits)
# transformed = rsp.transform(untransformed)
# unstacked = rsp.unstack(untransformed)
# stacked = rsp.stack(*unstacked)
#
# print(inits)
# print(untransformed)
# print(transformed)
# print(unstacked)
# print(stacked)