from filters import kalman_filter_missings_05 as kf_cpp
import numpy as np
from utilities.special_numba_funcs import locate_missings

def ssim_ssm(Z, T, c, R, sigma2H, sigma2Q, n, burn_in=500):
    p, m = Z.shape
    size = n + burn_in
    y = np.zeros((size, p, 1))
    alpha = np.zeros((size, m, 1))
    np.random.seed(0)
    eps = np.random.normal(size=(size, p, 1)) * np.sqrt(sigma2H)
    np.random.seed(4)
    eta = np.random.normal(size=(size, m, 1)) * np.sqrt(sigma2Q)

    alpha[0] = eta[0]
    for t in range(size-1):
        alpha[t+1] = c + T @ alpha[t] + R @ eta[t+1]
        y[t+1] = Z @ alpha[t+1] + eps[t+1]

    return alpha[burn_in:], y[burn_in:]




import pandas as pd
import matplotlib.pyplot as plt
n, p = 2500, 5
m = 5

c = np.zeros((m,1)) + 1
sigma2H = 10
sigma2Q = 5
T = np.eye(m) * 0.98
R = np.eye(m)

np.random.seed(9)
Zt = np.random.normal(size=(p, m-1))
Zt = np.concatenate((np.ones((p, 1)), Zt), axis=1)


state, y = ssim_ssm(Zt, T, c, R, sigma2H, sigma2Q, n, burn_in=500)

pd.DataFrame(y.reshape(n,p)).plot(figsize=(20,10), legend=False)
plt.show()

Ht = np.eye(p) * sigma2H
Q = np.eye(m) * sigma2Q

a1, P1 = np.zeros((m,1), dtype=np.float64), np.eye(m, dtype=np.float64)*10**7


y[500:1500, (0, 2, 4)] = np.nan


yx = list()
Ix = list()
Wx = list()
H = list()
Z = list()
zeros_p = np.zeros((p, 1), dtype=np.float64)
for t in range(n):
    loc_missing, nobs_missing, loc_complete, nobs_complete = locate_missings(np.copy(y[t]))
    mask = loc_complete.flatten()

    W = np.eye(p, dtype=np.float32)[mask]
    y_tmp = np.copy(y[t])
    y_tmp[loc_missing.flatten()] = 0  # put NA to zero to enable matrix algebra

    # Create star (x) matrices
    if nobs_complete > 0:
        Ix.append(1)
        yx.append(W @ y_tmp)
        Wx.append(W)
    else:
        Ix.append(0)
        yx.append(zeros_p)
        Wx.append(np.eye(p))

    H.append(Ht)
    Z.append(Zt)


results = kf_cpp.kalman_filter_missings(yx, Z, c, T, R, Q, H, a1, P1, Wx, Ix)


fig, ax = plt.subplots(figsize=(20,10))
pd.DataFrame(state.reshape(n,m)).plot(ax=ax, color='gray', legend=False)
pd.DataFrame(np.array(results[2]).reshape(n,m)).plot(ax=ax, color='red', legend=False)
plt.show()


from time import time
start = time()
M = 50
for i in range(M):
    print(i)
    results = kf_cpp.kalman_filter_missings(yx, Z, c, T, R, Q, H, a1, P1, Wx, Ix)
end = time()

print('avg time (s)', (end - start)/M)


