import os
from pathlib import Path
import numpy as np
from numpy.linalg import pinv as inv
import pandas as pd
import matplotlib.pyplot as plt
from plotting_tools.set_plotting_theme import set_theme, colors
from design_matrices.design_matrix_builder import DesignMatrixBuilder
from design_matrices.piecewise_linear import PieceWiseLinearDesignMatrix
from design_matrices.simple_spline_3_factor import SimpleSpline3FDesignMatrix
from scipy.optimize import minimize, approx_fprime
from config.config_utils import import_train_test_spread_data
from config.config import import_spread_args, add_variance_curves, curve_tenors, min_ttm, max_ttm, cds_tenors
from config.config import effect_coded_tenor, variance_pillars_cds, variance_pillars_z, maturity_buckets, effect_coded_bucket


### CONFIG
set_theme()
thisfolder = Path(os.path.dirname(os.path.realpath(__file__)))
basefolder = thisfolder .parent
datafolder = os.path.join(basefolder, 'data_storage')
plotfolder = os.path.join(basefolder, 'plot_folder')
HUNDRED = 100

n_ttm = 1000
ttm = np.linspace(0.01, 30, n_ttm).reshape(1, n_ttm)
fig, ax = plt.subplots(ncols=4, nrows=3, figsize=(20*1.5,10*1.5), sharex=True, sharey=True)
i = 0
firm_names = ['Bk of America Corp', 'Goldman Sachs Gp Inc', 'JPMorgan Chase & Co', 'Morgan Stanley']
for firm_name in firm_names:
    ### IMPORT AND FILTER
    df_cds, df_cds_ttm, df_zv, df_zv_ttm = import_train_test_spread_data(firm_name, *import_spread_args)

    y_cds = df_cds.values.flatten()
    loc_not_na_cds = np.invert(np.isnan(y_cds))
    y_cds = y_cds[loc_not_na_cds]
    p_cds = y_cds.shape[0]
    y_cds = y_cds.reshape(p_cds,1)
    ttm_cds = df_cds_ttm.values.flatten()[loc_not_na_cds].reshape(p_cds,1)
    pwl_builder = PieceWiseLinearDesignMatrix(curve_tenors, ttm_cds)
    X_cds = pwl_builder.make_design_matrix()[:, 0, :]
    X_cds = np.concatenate((np.ones((p_cds,1)), X_cds), axis=1)

    y_zv = df_zv.values.flatten()
    loc_not_na_zv = np.invert(np.isnan(y_zv))
    y_zv = y_zv[loc_not_na_zv]
    p_zv = y_zv.shape[0]
    y_zv = y_zv.reshape(p_zv, 1)
    ttm_zv = df_zv_ttm.values.flatten()[loc_not_na_zv].reshape(p_zv, 1)
    # curve_tenors_zv = curve_tenors[(curve_tenors != 15) & (curve_tenors != 20)].reshape(7,1)
    curve_tenors_zv = np.array([0.5, 1, 3, 5, 7, 9, 25]).reshape(7,1)
    pwl_builder = PieceWiseLinearDesignMatrix(curve_tenors_zv, ttm_zv)
    X_zv = pwl_builder.make_design_matrix()[:, 0, :]
    X_zv = np.concatenate((np.ones((p_zv, 1)), X_zv), axis=1)

    X_hat_cds = np.concatenate((np.ones((9, 1)), PieceWiseLinearDesignMatrix(curve_tenors, curve_tenors).make_design_matrix()[:, 0, :]),axis=1)
    X_hat_zv = np.concatenate((np.ones((7, 1)), PieceWiseLinearDesignMatrix(curve_tenors_zv, curve_tenors_zv).make_design_matrix()[:, 0, :]), axis=1)
    cds_betas = np.linalg.pinv(X_cds.T @ X_cds) @ X_cds.T @ y_cds
    zv_betas = np.linalg.pinv(X_zv.T @ X_zv) @ X_zv.T @ y_zv
    avg_cds_curve = X_hat_cds @ cds_betas
    avg_zv_curve = X_hat_zv @ zv_betas

    for j in range(3):
        ax[j, i].axhline(y=0, color='lightgray')
        ax[j, i].axvline(x=0, color='lightgray')
        ax[j, i].scatter(curve_tenors, avg_cds_curve * HUNDRED)
        ax[j, i].scatter(curve_tenors_zv, avg_zv_curve * HUNDRED)
        if j ==0:
            ax[j, i].set_title(firm_name, size=30)


    pillars = curve_tenors_zv[:5].copy()
    ns_builder = DesignMatrixBuilder(cds_maturities=curve_tenors, z_maturities=curve_tenors_zv)
    ns_builder.specify_design_matrix(nelson_siegel=True)
    ns_idio_builder = DesignMatrixBuilder(cds_maturities=curve_tenors, z_maturities=curve_tenors_zv)
    ns_idio_builder.specify_design_matrix(nelson_siegel=True, idio_decay=True)
    ns_idio_linear_builder = DesignMatrixBuilder(cds_maturities=curve_tenors, z_maturities=curve_tenors_zv)
    ns_idio_linear_builder.specify_design_matrix(nelson_siegel=True, idio_decay=True, add_pw_linear=True, pillars=pillars)
    builders = [ns_builder, ns_idio_builder, ns_idio_linear_builder]

    y = np.concatenate((avg_cds_curve, avg_zv_curve), axis=0)
    p = y.shape[0]
    for j in range(3):
        builder = builders[j]
        idio_decay = builder._idio_decay
        add_pw_linear = builder._add_pw_linear
        n_params = 2 + 1 + 1
        n_params += 1 if idio_decay else 0
        n_params += pillars.shape[0] - 1 if add_pw_linear else 0

        def objf(params, y, pillars, idio_decay, add_pw_linear, return_loss=True):
            loglmbda1 = params[-1]
            loglmbda2 = params[-2] if idio_decay else 0

            builder = DesignMatrixBuilder(cds_maturities=curve_tenors.T, z_maturities=curve_tenors_zv.T)
            builder.specify_design_matrix(nelson_siegel=True, idio_decay=idio_decay, add_pw_linear=add_pw_linear,
                                          lmbda1=np.exp(loglmbda1), lmbda2=np.exp(loglmbda2), pillars=pillars)
            Z = builder.build_design_matrix()[0]
            n, k = Z.shape
            alpha = params[:-2].reshape(k, 1) if idio_decay else params[:-1].reshape(k, 1)
            loss = np.square(y - Z @ alpha).mean()
            if return_loss:
                return loss
            else:
                return builder, alpha, Z

        func = lambda params: objf(params, y, pillars, idio_decay, add_pw_linear)
        grad = lambda params: approx_fprime(params, func, 6.5e-7)

        inits = np.log(np.ones(n_params) * np.exp(-1.5))
        fit = minimize(func, inits, jac=grad, method='L-BFGS-B', options={'maxiter': 500})
        builder, alpha, Z = objf(fit.x, y, pillars, idio_decay, add_pw_linear, return_loss=False)

        builder.overwrite_maturities(overwrite_cds_maturities=ttm, overwrite_z_maturities=ttm)
        Z_predict = builder.build_design_matrix()[0]
        y_hat = Z_predict @ alpha
        y_hat_cds = y_hat[:n_ttm]
        y_hat_z = y_hat[n_ttm:]

        ax[j, i].plot(ttm.T, y_hat_cds * HUNDRED)
        ax[j, i].plot(ttm.T, y_hat_z * HUNDRED)

    i += 1

plt.tight_layout()
plt.show()



