import numpy as np
from numba.experimental import jitclass
from utilities.numba_object_types import type_array_1d, type_array_2d, type_float64, type_int, type_bool


class_specs = [('p', type_int),
               ('m', type_int),
               ('_k', type_float64)]

@jitclass(class_specs)
class TransformStaticParametersConstState(object):
    def __init__(self, p: type_int, m: type_int):

        self.p = p
        self.m = m
        self._k = int(1)

    def from_pos_lb_to_r(self, a: type_array_1d,  lb: type_float64):
        return np.log(a - lb)

    def from_r_to_pos_lb(self, a: type_array_1d,  lb: type_float64):
        return np.exp(a) + lb

    def from_pos_to_r(self, a: type_array_1d):
        return np.log(a)

    def from_r_to_pos(self, a: type_array_1d):
        return np.exp(a)

    def from_min1_plus1_to_r(self, a: type_array_1d):
        return np.log((1+a)/(1-a))/2

    def from_r_to_min1_plus1(self, a: type_array_1d):
        return (np.exp(a) - np.exp(-a))/(np.exp(a) + np.exp(-a))


    def stack(self, H: type_array_2d):
        p = int(self.p)
        # Stack parameters
        stacked_params = np.diag(H).reshape(p,1)
        return stacked_params

    def unstack(self, stacked_params: type_array_2d):
        p = int(self.p)
        m = int(self.m)
        k = int(self._k)

        # Split stacked param vector
        diagH = stacked_params[:k]

        # vectors to matrices
        c = np.zeros((m,1), dtype=np.float64)
        T = np.eye(m, dtype=np.float64)
        Q = np.zeros((m,m), dtype=np.float64)
        H = np.eye(p, dtype=np.float64) * diagH
        return c, T, Q, H

    def transform(self, stacked_params: type_array_2d):
        k = int(self._k)
        transformed_stacked_params = np.zeros((k,1), dtype=np.float64)

        # transform stacked param vector
        transformed_stacked_params[:k] = self.from_pos_to_r(stacked_params[:k])  # diagH
        return transformed_stacked_params

    def untransform(self, transformed_stacked_params: type_array_2d):
        k = int(self._k)
        stacked_params = np.zeros((k, 1), dtype=np.float64)

        # untransform stacked param vector
        stacked_params[:k] = self.from_r_to_pos(transformed_stacked_params[:k])  # diagH
        return stacked_params

    def mle_inits(self):
        k = int(self._k)
        # Set inits
        scale = 0.25
        diagH = np.ones((k,1), dtype=np.float64)*scale*scale

        # Transform inits
        trans_diagH = self.from_pos_to_r(np.copy(diagH))

        # Stack transformed inits
        transformed_stacked_params = np.copy(trans_diagH)
        return transformed_stacked_params

# p = 5  #DONOTCHTNGE
# m = 2
#
# rsp = TransformStaticParametersConstState(p, m)
# inits = rsp.mle_inits()
# untransformed = rsp.untransform(inits)
# transformed = rsp.transform(untransformed)
# c, T, Q, H = rsp.unstack(untransformed)
# stacked = rsp.stack(H)
#
# print(inits)
# print(untransformed)
# print(transformed)
# print(c, T, Q, H)
# print(stacked)