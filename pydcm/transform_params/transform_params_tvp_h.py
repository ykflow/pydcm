import numpy as np
from numba.experimental import jitclass
from utilities.numba_object_types import type_array_1d, type_array_2d, type_float64, type_int, type_bool


class_specs = [('n_pillars', type_int),
               ('m', type_int),
               ('_k', type_float64)]

# @jitclass(class_specs)
class TransformStaticParametersTvpH(object):
    def __init__(self, n_pillars: type_int, m: type_int):

        self.n_pillars = n_pillars
        self.m = m
        self._k = int(m + m + m + n_pillars)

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

    def stack(self, c: type_array_2d, T: type_array_2d, Q: type_array_2d, H_pillars: type_array_2d):
        k = int(self._k)
        # Stack parameters
        stacked_params = np.concatenate((c.flatten(), np.diag(T), np.diag(Q), H_pillars.flatten()), axis=0).reshape(k,1)
        return stacked_params

    def unstack(self, stacked_params: type_array_2d):
        n_pillars = int(self.n_pillars)
        m = int(self.m)

        # Split stacked param vector
        c = stacked_params[:m]
        diagT = stacked_params[m:(m+m)]
        diagQ = stacked_params[(m+m):(m+m+m)]
        H_pillars = stacked_params[(m + m + m):(m + m + m + n_pillars)]

        # vectors to matrices
        T = np.zeros((m,m), dtype=np.float64)
        Q = np.zeros((m,m), dtype=np.float64)

        np.fill_diagonal(T, diagT)
        np.fill_diagonal(Q, diagQ)
        c = c.reshape(m,1)
        H_pillars = H_pillars.reshape(n_pillars, 1)
        return c, T, Q, H_pillars

    def transform(self, stacked_params: type_array_2d):
        n_pillars = int(self.n_pillars)
        m = int(self.m)
        k = int(self._k)
        transformed_stacked_params = np.zeros((k,1), dtype=np.float64)

        # transform stacked param vector
        transformed_stacked_params[:m] = stacked_params[:m]  # c, no link needed
        transformed_stacked_params[m:(m+m)] = self.from_min1_plus1_to_r(stacked_params[m:(m+m)])  # diagT
        transformed_stacked_params[(m+m):(m+m+m)] = self.from_pos_to_r(stacked_params[(m+m):(m+m+m)])  # diagQ
        transformed_stacked_params[(m+m+m):(m+m+m+n_pillars)] = self.from_pos_to_r(stacked_params[(m+m+m):(m+m+m+n_pillars)])  # H_pillars
        return transformed_stacked_params

    def untransform(self, transformed_stacked_params: type_array_2d):
        n_pillars = int(self.n_pillars)
        m = int(self.m)
        k = int(self._k)
        stacked_params = np.zeros((k, 1), dtype=np.float64)

        # untransform stacked param vector
        stacked_params[:m] = transformed_stacked_params[:m]  # c, no link needed
        stacked_params[m:(m+m)] = self.from_r_to_min1_plus1(transformed_stacked_params[m:(m+m)])  # diagT
        stacked_params[(m+m):(m+m+m)] = self.from_r_to_pos(transformed_stacked_params[(m+m):(m+m+m)])  # diagQ
        stacked_params[(m+m+m):(m+m+m+n_pillars)] = self.from_r_to_pos(transformed_stacked_params[(m+m+m):(m+m+m+n_pillars)])  # H_pillars
        return stacked_params

    def mle_inits(self):
        n_pillars = int(self.n_pillars)
        m = int(self.m)

        # Set inits
        scale = 0.25
        c = np.zeros((m,1), dtype=np.float64)
        diagT = np.ones((m,1), dtype=np.float64)*0.98
        diagQ = np.ones((m,1), dtype=np.float64)*scale*scale
        H_pillars = np.ones((n_pillars, 1), dtype=np.float64) * scale * scale

        # Transform inits
        trans_diagT = self.from_min1_plus1_to_r(np.copy(diagT))
        trans_diagQ = self.from_pos_to_r(np.copy(diagQ))
        trans_H_pillars = self.from_pos_to_r(np.copy(H_pillars))

        # Stack transformed inits
        transformed_stacked_params = np.concatenate((c, trans_diagT, trans_diagQ, trans_H_pillars), axis=0)
        return transformed_stacked_params

# n_pillars = 2  #DONOTCHTNGE
# m = 2
#
# rsp = TransformStaticParametersTvpH(n_pillars, m)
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