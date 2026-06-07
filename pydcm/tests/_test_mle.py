import numpy as np
from models.dynamic_curve_models import DynamicCurveModels
from simulation.simulate_dynamic_curves import SimulateDynamicCurves
from filters.kalman_filter import kalman_filter
from filters.kalman_inits import stationary_inits
from plotting_tools.set_plotting_theme import set_theme, colors
import matplotlib.pyplot as plt
from time import time


def sim_ssm(n, p, c, phi, sigma_eta, sigma_eps, burn_in=500):
    length = n + burn_in
    y = np.zeros((length, p, 1))
    alpha = np.zeros((length, p, 1))
    eta = np.random.normal(size=(length, p, 1)) * sigma_eta
    eps = np.random.normal(size=(length, p, 1)) * sigma_eps

    ones_c = np.ones((p,1)) * c
    T = np.eye(p) * phi
    alpha[0] = c + eta[0]

    for t in range(length-1):
        alpha[t+1] = ones_c + T @ alpha[t] + eta[t+1]
        y[t+1] = alpha[t+1] + eps[t+1]

    return alpha[burn_in:], y[burn_in:]


set_theme()
# n = 2500
# p = 5
# Z = np.kron(np.ones((n,1)), np.eye(p)).reshape(n,p,p)
# time = np.ones((1,p)) * np.arange(n).reshape(n,1)
# alpha, y = sim_ssm(n=n, p=p, c=0.15, phi=0.98, sigma_eta=0.5, sigma_eps=1)
#
# y[500:1000, 0] = np.nan
# y[500:1000, 2] = np.nan
# y[500:1000, 4] = np.nan
#
# fig, ax = plt.subplots(figsize=(20,10))
# ax.plot(alpha.reshape(n,p), color=colors[2])
# ax.scatter(time, y.reshape(n,p), color=colors[5])
# plt.tight_layout()
# plt.show()
#
# model = DynamicCurveModels(y, Z)
# model.specify_design()
# model.fit()
# print(model._mle._mle_optim_results)


sdm = SimulateDynamicCurves(n=2500, p_cds=3, p_rbz=3, c=0.1, phi=0.99, sigma_eta=1, sigma_eps=2)
sdm.generate_maturity_matrices()
sdm.specify_design(nelson_siegel=True, add_pw_linear=False, lmbda1=0.1, lmbda2=0.2, idio_decay=True)
sdm.build_design_matrix()
alpha, y, Z, c, T, R, Q, H, a1, P1 = sdm.simulate_curves()
n, p, m = Z.shape

y[500:1000, 0] = np.nan
y[500:1000, 2] = np.nan
y[500:1000, 4] = np.nan

a, P, a_t, P_t, LL = kalman_filter(y, Z, c, T, R, Q, H, a1, P1)

fig, ax = plt.subplots(figsize=(20,10))
ax.plot(y.reshape(n,p))
plt.tight_layout()
plt.show()

cds_maturities = sdm._cds_maturity[500:]
z_maturities = sdm._z_maturity[500:]
variance_pillars = np.array([1/12, 30]).reshape(2,1)

maturities = np.concatenate((cds_maturities, z_maturities), axis=1)
model = DynamicCurveModels(y, Z=None)
model.specify_design_matrix(cds_maturities=cds_maturities, z_maturities=z_maturities,
                            nelson_siegel=True, add_pw_linear=False, pillars=sdm._pillars, idio_decay=True)
model.specify_maturity_dependent_measurement_noise(variance_pillars_cds=variance_pillars, variance_pillars_z=variance_pillars)
start = time()
model.fit()

if model._FLAG_SUCCESS:
    print(np.concatenate((model._estimates, model._standard_errors), axis=1))
    end = time()
    print(end-start)
    model.run_filter()
    print(model._variance_curves)

    for i in range(m):
        fig, ax = plt.subplots(figsize=(20,10))
        ax.plot(alpha[:, i].flatten(), label=r'$\alpha_t$')
        ax.plot(a_t[:, i].flatten(), color=colors[1], linestyle='dotted', label=r'$a_{t|t}$ (TRUE)')
        ax.plot(model._a_t[:, i].flatten(), color=colors[2], linestyle='dotted', label=r'$a_{t|t} (MLE)$')
        plt.tight_layout()
        plt.legend()
        plt.show()
