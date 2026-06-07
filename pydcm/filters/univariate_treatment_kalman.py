import numpy as np
from numba import jit

jit(nopython=True, cache=True)
def UniFilter(a1, p1, Z, H, vD, mT, mQ, Y, sizes):
    '''
    a1: initial state mean
    p1: initial state variance
    Z:  measurement loading, 3d numpy array
    H:  measurement disturbance covariance, 3d numpy array
    vD: vector of state constant
    mT: transition matrix
    mQ: state disturbance matrix
    Y:  3d numpy array of measurements
    sizes: dimension of Y at each time t
    '''

    r = a1.shape[0]
    N, M = Y.shape[0], Y.shape[1]

    # allocate memory and initialize
    aF = np.zeros((r, N), dtype=np.float64)
    pF = np.zeros((N, r, r), dtype=np.float64)
    aP = np.zeros((r, N + 1), dtype=np.float64)
    pP = np.zeros((N + 1, r, r), dtype=np.float64)

    aP[:, 0] = a1.ravel().copy()
    pP[0] = p1.copy()

    a = a1
    p = p1
    v = np.zeros((M, N), dtype=np.float64)
    F = np.zeros((M, N), dtype=np.float64)
    K = np.zeros((N, r, M), dtype=np.float64)

    # Time filtering
    for i in range(N):
        mY, mZ, mH = Y[i].ravel(), Z[i], H[i].ravel()
        m = sizes[i]

        # Observation filtering
        for j in range(m):
            mZp = mZ[j, :]
            v[j, i] = mY[j] - np.dot(mZp, a)
            F[j, i] = mZp @ p @ mZp.T + mH[j]
            K[i][:, j] = ((p @ mZp.T) / F[j, i]).ravel()
            if F[j, i] > 0:
                a = a + K[i][:, j] * v[j, i]
                p = p - F[j, i] * np.outer(K[i][:, j], K[i][:, j])
        aF[:, i] = a.ravel()
        pF[i] = p
        a = mT @ a + vD
        p = mT @ p @ mT.T + mQ

        aP[:, i + 1] = a.ravel()
        pP[i + 1] = p

    return aF, pF, aP[:, 1:], pP[1:]


def genStates(vD, mT, mQ, N):
    eta = np.random.multivariate_normal(vD, mQ, [N])

    f = np.zeros_like(eta)
    for i in range(1, N - 1):
        f[i + 1] = vD + mT @ f[i] + eta[i]
    return f


def genMeasure(mZ, mH, f):
    N = f.shape[0]
    M = mZ.shape[0]
    y = np.zeros([M, N])
    eps = np.random.multivariate_normal(np.zeros(M), mH, [N])
    # y = np.zeros_like(eps).T
    for i in range(1, N - 1):
        y[:, i] = mZ @ f[i] + eps[i]
    return y


N = 2500
r = 5
m = 5
mZ = np.random.rand(m, r)
mH = np.diag(np.random.normal(0, 1, m) ** 2)

vD = np.zeros(r)
mT = np.eye(r) * 0.98
mQ = np.random.normal(0, 1, [r, r])
mQ = mQ.T @ mQ

f = genStates(vD, mT, mQ, N)
y = genMeasure(mZ, mH, f)


a1 = np.zeros(r)
p1 = np.eye(r)
Z = np.zeros([N,m,r])
H = np.zeros([N,m,m])
Y = np.zeros([N,m,1])
for i in range(N):
    Z[i], H[i],Y[i] = mZ,mH,y[:,[i]]
sizes = np.ones(N,dtype=np.int32)*r



# Filtering
aF,pF,aP,pP = UniFilter(a1, p1, Z, H, vD, mT, mQ, Y, sizes)