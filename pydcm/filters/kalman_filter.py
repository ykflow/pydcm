import numpy as np
from numpy.linalg import inv
from numba import jit
from utilities.special_numba_funcs import locate_missings, logdet


@jit(nopython=True, cache=True, )
def kalman_filter(y, Z, c, T, R, Q, H, a1, P1):
    ## CONFIG
    ########################################
    # Dimensions
    n, p, m = Z.shape
    a = np.zeros(shape=(n+1, m, 1), dtype=np.float64)
    P = np.zeros(shape=(n+1, m, m), dtype=np.float64)
    a_t = np.zeros(shape=(n+1, m, 1), dtype=np.float64)
    P_t = np.zeros(shape=(n+1, m, m), dtype=np.float64)
    LL = np.zeros(shape=(n+1, 1, 1), dtype=np.float64)

    # Intitalization and connstant/default objects
    a[0], P[0] = a1, P1
    tmp0 = R @ Q @ R.T
    zeros_p = np.zeros((p, 1), dtype=np.float64)

    ## FILTER RECURSIONS
    ########################################
    for t in range(n):
        # Check for missing observations at time t and prepare for update
        loc_missing, nobs_missing, loc_complete, nobs_complete = locate_missings(np.copy(y[t]))
        mask = loc_complete.flatten()

        W = np.eye(p)[mask]
        y_tmp = np.copy(y[t])
        y_tmp[loc_missing.flatten()] = 0  # put NA to zero to enable matrix algebra

        # Create star (x) matrices
        if nobs_complete > 0:
            Ix = 1.
            yx = W @ y_tmp
            Zx = W @ Z[t]
            Hx = W @ H @ W.T
        else:
            Ix = 0
            yx = zeros_p
            Zx = Z[t]
            Hx = H

        ## Kalman recursions
        ########################################
        # Prediction error decomposition
        vx = (yx - Zx @ a[t]) * Ix
        Fx = Zx @ P[t] @ Zx.T + Hx
        invFx = inv(Fx)
        tmp1 = (P[t] @ Zx.T @ invFx) * Ix
        # Kx = T @ tmp1

        # Filter step
        a_t[t] = a[t] + tmp1 @ vx
        P_t[t] = P[t] - tmp1 @ Zx @ P[t]

        # Compute log-likelihood
        LL[t] = -0.5 * (nobs_complete * np.log(2 * np.pi) + logdet(Fx) + vx.T @ invFx @ vx) * Ix

        # Update step
        a[t+1] = c + T @ a_t[t]
        P[t+1] = T @ P_t[t] @ T.T + tmp0
        P[t+1] = (P[t+1] + P[t+1].T) / 2  # Enforce symmetry of predicted covariance matrix

    return a[:n], P[:n], a_t[:n], P_t[:n], LL[:n]


#  ## Assign estimated elements at right places
# print(t)
# if nobs_missing > 0 and nobs_complete > 0:
#     v[t][mask] = vx
#     invF[t][mask, mask] = invFx
#     K[t][:, mask] = Kx
# else:
#     v[t][mask] = vx
#     invF[t] = invFx
#     K[t] = Kx

#
#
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
# a1, P1 = np.zeros((m,1)), np.eye(m)*10**7
#
#
# y[500:1500, (0, 2, 4)] = np.nan
#
# results = kalman_filter(y, Z, c, T, R, Q, H, a1, P1)
# results = kalman_filter(y, Z, c, T, R, Q, H, a1, P1)
# results = kalman_filter(y, Z, c, T, R, Q, H, a1, P1)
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
#     results = kalman_filter(y, Z, c, T, R, Q, H, a1, P1)
# end = time()
#
# print('avg time (s)', (end - start)/M)