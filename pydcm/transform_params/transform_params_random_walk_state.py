import numpy as np
from numba.experimental import jitclass
from utilities.numba_object_types import type_array_1d, type_array_2d, type_float64, type_int, type_bool

class TransformStaticParametersRandomWalkState(object):
    def __init__(self, p: type_int, m: type_int, phi=1.):
        self.phi = phi
        self.p = p
        self.m = m
        self._k = int(m + p)

    def from_pos_lb_to_r(self, a: type_array_1d,  lb: type_float64):
        return np.log(a - lb)

    def from_r_to_pos_lb(self, a: type_array_1d,  lb: type_float64):
        return np.exp(a) + lb

    def from_pos_to_r(self, a: type_array_1d):
        return np.log(a)

    def from_r_to_pos(self, a: type_array_1d):
        return np.exp(a)

    def from_min1_plus1_to_r(self, a: type_array_1d):
        return -np.log((1-a)/a)  #np.log((1+a)/(1-a))/2

    def from_r_to_min1_plus1(self, a: type_array_1d):
        return np.exp(a)/(1+np.exp(a))  #(np.exp(a) - np.exp(-a))/(np.exp(a) + np.exp(-a))


    def stack(self, c: type_array_2d, T: type_array_2d, Q: type_array_2d, H: type_array_2d, lmbda: type_array_2d):
        k = int(self._k)
        # Stack parameters
        stacked_params = np.concatenate((np.diag(Q), H.flatten()),
                                        axis=0).reshape(k,1)
        return stacked_params

    def unstack(self, stacked_params: type_array_2d):
        p = int(self.p)
        m = int(self.m)

        # Split stacked param vector
        diagQ = stacked_params[:m]
        H_variances = stacked_params[m:].reshape(p,1)

        # vectors to matrices
        c = np.zeros((m,1), dtype=np.float64)
        T = np.eye(m, dtype=np.float64) * self.phi
        Q = np.zeros((m,m), dtype=np.float64)

        np.fill_diagonal(Q, diagQ)
        return c, T, Q, H_variances, np.array([None])

    def transform(self, stacked_params: type_array_2d):
        p = int(self.p)
        m = int(self.m)
        k = int(self._k)
        transformed_stacked_params = np.zeros((k,1), dtype=np.float64)

        # transform stacked param vector
        transformed_stacked_params[:m] = self.from_pos_to_r(stacked_params[:m])  # diagQ
        transformed_stacked_params[m:] = self.from_pos_to_r(stacked_params[m:])  # diagH
        return transformed_stacked_params

    def untransform(self, transformed_stacked_params: type_array_2d):
        p = int(self.p)
        m = int(self.m)
        k = int(self._k)
        stacked_params = np.zeros((k, 1), dtype=np.float64)

        # untransform stacked param vector
        stacked_params[:m] = self.from_r_to_pos(transformed_stacked_params[:m])  # diagQ
        stacked_params[m:] = self.from_r_to_pos(transformed_stacked_params[m:])  # diagH
        return stacked_params

    def mle_inits(self):
        p = int(self.p)
        m = int(self.m)

        # Set inits
        scale = 1
        diagQ = np.ones((m,1), dtype=np.float64)*scale
        diagH = np.ones((p,1), dtype=np.float64)*scale*scale *.5

        # Transform inits
        trans_diagQ = self.from_pos_to_r(np.copy(diagQ))
        trans_diagH = self.from_pos_to_r(np.copy(diagH))

        # Stack transformed inits
        transformed_stacked_params = np.concatenate((trans_diagQ, trans_diagH), axis=0)
        return transformed_stacked_params



# p = 1  #DONOTCHTNGE
# m = 2
#
# rsp = TransformStaticParametersRandomWalkState(p, m, phi=0.98)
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