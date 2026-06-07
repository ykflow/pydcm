import numpy as np
from numpy.linalg import inv, solve
from numba import jit
from numba import typeof
from numba.typed import List
from utilities.special_numba_funcs import logdet, locate_missings


@jit(nopython=True, cache=True)
def fast_kalman_filter(yx, Z, c, T, R, Q, H, a1, P1, n, m, Wx, Ix):
    ## CONFIG
    ########################################
    # Dimensions
    a = np.zeros(shape=(n + 1, m, 1), dtype=np.float64)
    P = np.zeros(shape=(n + 1, m, m), dtype=np.float64)
    a_t = np.zeros(shape=(n + 1, m, 1), dtype=np.float64)
    P_t = np.zeros(shape=(n + 1, m, m), dtype=np.float64)
    LL = np.zeros(shape=(n, 1), dtype=np.float64)

    # Intitalization and connstant/default objects
    a[0], P[0] = a1, P1
    tmp0 = R @ Q @ R.T
    ## FILTER RECURSIONS
    ########################################
    for t in range(n):
        # Prediction error decomposition
        px = yx[t].shape[0]
        Hx = Wx[t] @ H[t] @ Wx[t].T
        invHx = np.diag(1/np.diag(Hx))
        Zx = Wx[t] @ Z[t]

        vx = (yx[t] - Zx @ a[t]) * Ix[t]
        Fx = Zx @ P[t] @ Zx.T + Hx
        # invFx = inv(Fx)
        invP = inv(P[t])
        invFx = invHx - invHx @ Zx @ inv(invP + Zx.T @ invHx @ Zx) @ Zx.T @ invHx  # inv(Fx)
        tmp1 = P[t] @ Zx.T @ invFx

        # Filter step
        a_t[t] = a[t] + tmp1 @ vx
        P_t[t] = P[t] - tmp1 @ Zx @ P[t]

        # Compute log-likelihood
        LL[t] = -0.5 * (px * np.log(2 * np.pi) + logdet(Fx) + vx.T @ invFx @ vx) * Ix[t]

        # Update step
        a[t+1] = c + T @ a_t[t]
        P[t+1] = T @ P_t[t] @ T.T + tmp0
        P[t+1] = (P[t+1] + P[t+1].T) / 2  # Enforce symmetry of predicted covariance matrix

    return a[:n], P[:n], a_t[:n], P_t[:n], LL[:n]



# def ssim_ssm(Z, T, c, R, sigma2H, sigma2Q, n, burn_in=500):
#     p, m = Z.shape
#     size = n + burn_in
#     y = np.zeros((size, p, 1))
#     alpha = np.zeros((size, m, 1))
#     np.random.seed(0)
#     eps = np.random.normal(size=(size, p, 1)) * np.sqrt(sigma2H)
#     np.random.seed(4)
#     eta = np.random.normal(size=(size, m, 1)) * np.sqrt(sigma2Q)
#
#     alpha[0] = eta[0]
#     for t in range(size-1):
#         alpha[t+1] = c + T @ alpha[t] + R @ eta[t+1]
#         y[t+1] = Z @ alpha[t+1] + eps[t+1]
#
#     return alpha[burn_in:], y[burn_in:]


#
#
# import pandas as pd
# import matplotlib.pyplot as plt
# n, p = 2500, 5
# m = 5
#
# c = np.zeros((m,1)) + 1
# sigma2H = 10
# sigma2Q = 5
# T = np.eye(m) * 0.98
# R = np.eye(m)
#
# np.random.seed(9)
# Zt = np.random.normal(size=(p, m-1))
# Z = np.concatenate((np.ones((p, 1)), Zt), axis=1)
#
#
# state, y = ssim_ssm(Z, T, c, R, sigma2H, sigma2Q, n, burn_in=500)
#
# pd.DataFrame(y.reshape(n,p)).plot(figsize=(20,10), legend=False)
# plt.show()
#
# Z = np.kron(np.ones((n,1)), Z).reshape(n,p,m)
# H = np.eye(p) * sigma2H
# Q = np.eye(m) * sigma2Q
#
# a1, P1 = np.zeros((m,1), dtype=np.float64), np.eye(m, dtype=np.float64)*10**7
#
#
# y[500:1500, (0, 2, 4)] = np.nan
#
#
# yx = List()
# Hx = List()
# Ix = np.zeros(n)
# Wx = List()
# zeros_p = np.zeros((p, 1), dtype=np.float64)
# for t in range(n):
#     loc_missing, nobs_missing, loc_complete, nobs_complete = locate_missings(np.copy(y[t]))
#     mask = loc_complete.flatten()
#
#     W = np.eye(p)[mask]
#     y_tmp = np.copy(y[t])
#     y_tmp[loc_missing.flatten()] = 0  # put NA to zero to enable matrix algebra
#
#     # Create star (x) matrices
#     if nobs_complete > 0:
#         Ix[t] = 1.
#         yx.append(W @ y_tmp)
#         Wx.append(W)
#     else:
#         Ix = 0.
#         yx.append(zeros_p)
#         Wx.append(np.eye(p))
#
# H = np.kron(np.ones((n,1)), H).reshape(n,p,p)
#
# results = fast_kalman_filter(yx, Z, c, T, R, Q, H, a1, P1, n, m, Wx, Ix)
# results = fast_kalman_filter(yx, Z, c, T, R, Q, H, a1, P1, n, m, Wx, Ix)
# results = fast_kalman_filter(yx, Z, c, T, R, Q, H, a1, P1, n, m, Wx, Ix)
#
# fig, ax = plt.subplots(figsize=(20,10))
# pd.DataFrame(state.reshape(n,m)).plot(ax=ax, color='gray', legend=False)
# pd.DataFrame(results[2].reshape(n,m)).plot(ax=ax, color='red', legend=False)
# plt.show()
#
#
# from time import time
# start = time()
# M = 50
# for i in range(M):
#     print(i)
#     results = fast_kalman_filter(yx, Z, c, T, R, Q, H, a1, P1, n, m, Wx, Ix)
# end = time()
#
# print('avg time (s)', (end - start)/M)