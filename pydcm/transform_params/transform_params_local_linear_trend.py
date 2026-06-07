import numpy as np
from numba.experimental import jitclass
from utilities.numba_object_types import type_array_1d, type_array_2d, type_float64, type_int, type_bool

class TransformStaticParametersLocalLinearTrendCustom(object):
    def __init__(self, p: type_int, m: type_int, m_fe: type_int, phi:float=1.):

        self.phi = phi
        self.p = p
        self.m = m
        self.m_fe = m_fe
        self.m_act = self.m - self.m_fe
        self.k = int(m + p)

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
        # Stack parameters
        stacked_params = np.concatenate((c.flatten()[self.m_act:], np.diag(Q)[:self.m_act], H.flatten()), axis=0).reshape(self.k, 1)
        return stacked_params

    def unstack(self, stacked_params: type_array_2d):

        # Split stacked param vector
        c = np.concatenate((np.zeros((self.m_act,1)), stacked_params[:self.m_fe]),axis=0).reshape(self.m,1)
        diagQ = np.zeros(self.m)
        diagQ[:self.m_act] = stacked_params[self.m_fe:self.m_fe+self.m_act].flatten()
        H_variances = stacked_params[self.m:].reshape(self.p, 1)

        # vectors to matrices
        diagT = np.zeros(self.m)
        diagT[:] = 1.
        T = np.diag(diagT) * self.phi
        Q = np.diag(diagQ)

        return c, T, Q, H_variances, np.array([None])

    def transform(self, stacked_params: type_array_2d):
        transformed_stacked_params = np.zeros((self.k, 1), dtype=np.float64)

        # transform stacked param vector
        transformed_stacked_params[:self.m_fe] = stacked_params[:self.m_fe]
        transformed_stacked_params[self.m_fe:] = self.from_pos_to_r(stacked_params[self.m_fe:])  # diagQ, diagH
        return transformed_stacked_params

    def untransform(self, transformed_stacked_params: type_array_2d):
        stacked_params = np.zeros((self.k, 1), dtype=np.float64)

        # untransform stacked param vector
        stacked_params[:self.m_fe] = transformed_stacked_params[:self.m_fe:]  # c
        stacked_params[self.m_fe:] = self.from_r_to_pos(transformed_stacked_params[self.m_fe:])  # diagQ, diagH
        return stacked_params

    def mle_inits(self):
        # Set inits
        scale = 1
        diagQ = np.ones((self.m_act, 1), dtype=np.float64) * scale *2
        diagH = np.ones((self.p,1), dtype=np.float64) * scale * scale * 100

        # Transform inits
        trans_diagQ = self.from_pos_to_r(np.copy(diagQ))
        trans_diagH = self.from_pos_to_r(np.copy(diagH))

        # Stack transformed inits
        transformed_stacked_params = np.concatenate((np.zeros((self.m_fe,1)), trans_diagQ, trans_diagH), axis=0)
        return transformed_stacked_params

# p = 6  #DONOTCHTNGE
# m = 5
# m_fe = 3
#
# rsp = TransformStaticParametersLocalLinearTrendCustom(p, m, m_fe, phi=0.98)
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