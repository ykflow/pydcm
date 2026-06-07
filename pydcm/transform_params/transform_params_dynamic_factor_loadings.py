import numpy as np
from numba.experimental import jitclass
from utilities.numba_object_types import type_array_1d, type_array_2d, type_float64, type_int, type_bool

class TransformStaticParametersDynamicFactorModel(object):
    def __init__(self, p: type_int, m: type_int, m_unit: type_int, m_const: int, n_lmbdas: type_int, n_lmbdas_pos: int):

        self.p = p
        self.m = m
        self.m_unit = m_unit
        self.n_lmbdas = n_lmbdas
        self.n_lmbdas_pos = n_lmbdas_pos
        self.m_const = m_const
        self.m_idio = 0
        self.m_T = self.m_idio + self.m_unit
        self.m_Q = self.m_idio
        self.k = int(self.m_const + self.m_T + self.m_Q + self.p + self.n_lmbdas)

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
        if self.m_const > 0:
            stacked_params = np.concatenate((c.flatten()[-self.m_const:], np.diag(T)[:self.m_T], np.diag(Q)[:self.m_Q], H.flatten(), lmbda.flatten()), axis=0).reshape(self.k, 1)
        else:
            stacked_params = np.concatenate((np.diag(T)[:self.m_T], np.diag(Q)[:self.m_Q],H.flatten(), lmbda.flatten()), axis=0).reshape(self.k, 1)

        return stacked_params

    def unstack(self, stacked_params: type_array_2d):

        # Split stacked param vector
        c = np.zeros((self.m,1))
        if self.m_const > 0:
            c[-self.m_const:] = stacked_params[:self.m_const].reshape(self.m_const, 1)

        diagT = np.zeros(self.m)
        diagQ = np.zeros(self.m)

        diagT[:self.m_T] = stacked_params[self.m_const:self.m_const+self.m_T].flatten()
        diagQ[:self.m_Q] = stacked_params[self.m_const+self.m_T: self.m_const+self.m_T+self.m_Q].flatten()
        diagQ[self.m_Q:self.m_Q+self.m_unit] = 1.
        H_variances = stacked_params[self.m_const+self.m_T+self.m_Q:self.m_const+self.m_T+self.m_Q+self.p].reshape(self.p, 1)
        lmbdas = stacked_params[self.m_const+self.m_T+self.m_Q+self.p:].reshape(self.n_lmbdas, 1)
        # vectors to matrices
        T = np.diag(diagT)
        Q = np.diag(diagQ)

        return c, T, Q, H_variances, lmbdas

    def transform(self, stacked_params: type_array_2d):
        transformed_stacked_params = np.zeros((self.k, 1), dtype=np.float64)

        # transform stacked param vector
        transformed_stacked_params[:self.m_const] = stacked_params[:self.m_const]
        transformed_stacked_params[self.m_const:self.m_const+self.m_T] = self.from_min1_plus1_to_r(stacked_params[self.m_const:self.m_const+self.m_T])
        transformed_stacked_params[self.m_const+self.m_T:self.m_const+self.m_T+self.m_Q+self.p] = self.from_pos_to_r(stacked_params[self.m_const+self.m_T:self.m_const+self.m_T+self.m_Q+self.p])  # diagQ, diagH
        transformed_stacked_params[self.m_const+self.m_T+self.m_Q+self.p:] = stacked_params[self.m_const+self.m_T+self.m_Q+self.p:] # lmbdas/betas
        if self.n_lmbdas_pos > 0:
            transformed_stacked_params[-self.n_lmbdas_pos:] = self.from_pos_to_r(stacked_params[-self.n_lmbdas_pos:])  # last lmbda/beta is fixed to be positive

        return transformed_stacked_params

    def untransform(self, transformed_stacked_params: type_array_2d):
        stacked_params = np.zeros((self.k, 1), dtype=np.float64)

        # untransform stacked param vector
        stacked_params[:self.m_const] = transformed_stacked_params[:self.m_const]  # c
        stacked_params[self.m_const:self.m_const+self.m_T] = self.from_r_to_min1_plus1(transformed_stacked_params[self.m_const:self.m_const+self.m_T])  # diagT
        stacked_params[self.m_const+self.m_T:self.m_const+self.m_T+self.m_Q+self.p] = self.from_r_to_pos(transformed_stacked_params[self.m_const+self.m_T:self.m_const+self.m_T+self.m_Q+self.p])  # diagQ, diagH
        stacked_params[self.m_const+self.m_T+self.m_Q+self.p:] = transformed_stacked_params[self.m_const+self.m_T+self.m_Q+self.p:] # lmbdas/betas
        if self.n_lmbdas_pos > 0:
            stacked_params[-self.n_lmbdas_pos:] = self.from_r_to_pos(transformed_stacked_params[-self.n_lmbdas_pos:])  # last lmbda/beta is fixed to be positive
        return stacked_params

    def mle_inits(self):
        # Set inits
        scale = 1
        diagT = np.ones((self.m_T, 1), dtype=np.float64) * 0.98
        diagQ = np.ones((self.m_Q, 1), dtype=np.float64) * scale * 2
        diagH = np.ones((self.p,1), dtype=np.float64) * scale * scale * 10

        # Transform inits
        trans_diagT = self.from_min1_plus1_to_r(np.copy(diagT))
        trans_diagQ = self.from_pos_to_r(np.copy(diagQ))
        trans_diagH = self.from_pos_to_r(np.copy(diagH))

        # Stack transformed inits
        transformed_stacked_params = np.concatenate((np.ones((self.m_const,1))/2, trans_diagT, trans_diagQ, trans_diagH, np.zeros((self.n_lmbdas,1))), axis=0)
        return transformed_stacked_params

# p = 2  #DONOTCHTNGE
# m = 2
# m_const = 0
# m_unit = 2
# n_lmbdas = 4
# n_lmbdas_pos = 1
#
# rsp = TransformStaticParametersDynamicFactorModel(p, m, m_unit, m_const, n_lmbdas, n_lmbdas_pos)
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