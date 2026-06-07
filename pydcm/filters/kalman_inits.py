import numpy as np
from numpy.linalg import inv
from numba import jit

@jit(nopython=True, cache=True)
def stationary_inits(c, T, Q):
    m = T.shape[0]
    eye_m = np.eye(m, dtype=np.float64)
    eye_mm = np.eye(m * m, dtype=np.float64)
    a1 = inv(eye_m - T) @ c
    vecQ = np.copy(Q.reshape(m * m, 1))
    vecP1 = inv(eye_mm - np.kron(T, T)) @ vecQ
    P1 = vecP1.reshape(m, m)
    return a1, P1 #*100


# # @jit(nopython=True, cache=True)
# def stationary_inits(c, T, Q, y, Z):
#     m = T.shape[0]
#     eye_mm = np.eye(m * m, dtype=np.float64)
#     y_mean = np.nanmean(y, axis=0)
#     Z_mean = Z.mean(axis=0)
#     a1 = np.linalg.pinv(Z_mean) @ y_mean
#     vecQ = np.copy(Q.reshape(m * m, 1))
#     vecP1 = inv(eye_mm - np.kron(T, T)) @ vecQ
#     P1 = vecP1.reshape(m, m)
#     return a1, P1


@jit(nopython=True, cache=True)
def diffuse_inits(c, T, Q):
    m = T.shape[0]
    eye_m = np.eye(m, dtype=np.float64)
    a1 = np.zeros((m,1))
    P1 = eye_m * 1e6
    return a1, P1