import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from plotting_tools.set_plotting_theme import set_theme, colors
from scipy.interpolate import UnivariateSpline
from numpy.linalg import inv
from scipy.optimize import minimize, approx_fprime
from design_matrices.construction_design_matrices import DesignMatrixConstruction

### HELPER FUNCTIONS
def filter_on_dates(df, start, end):
    df['Date'] = pd.to_datetime(df['Date'], format='%Y-%m-%d')
    df.set_index('Date', inplace=True)
    df = df[df.index >= start]
    df = df[df.index < end]
    return df

def duplicates(arr):
    result, uniques = [], []
    for elem in arr:
        if elem in uniques:
            result.append(True)
        else:
            result.append(False)
            uniques.append(elem)
    return result

### CONFIG
set_theme()
thisfolder = Path(os.path.dirname(os.path.realpath(__file__)))
basefolder = thisfolder .parent
datafolder = os.path.join(basefolder, 'data_storage')
plotfolder = os.path.join(basefolder, 'plot_folder')

start = '2011'
end = '2021'
# name = 'ING Groep NV'
name = 'JPMorgan Chase & Co'
df_cds = filter_on_dates(pd.read_csv(os.path.join(datafolder, 'CDS', f'{name}.csv'), sep=';'), start, end).drop(['Region', 'Sector', 'Rating'], axis=1)
df_bzs = filter_on_dates(pd.read_csv(os.path.join(datafolder, 'ZSpreads', f'{name}_ZSpreads.csv'), sep=';'), start, end)
df_bzs_ttm = filter_on_dates(pd.read_csv(os.path.join(datafolder, 'ZSpreads', f'{name}_MaturityYears.csv'), sep=';'), start, end).fillna(0)

loc = df_bzs_ttm < 1/12
df_bzs[loc] = np.nan
loc = df_bzs_ttm > 30
df_bzs[loc] = np.nan

df_bzs.dropna(axis=1, thresh=100, inplace=True)
cols = df_bzs.columns
df_bzs_ttm = df_bzs_ttm[cols]

date = '20190201'

plot_index = 1

p_cds = df_cds.shape[1]
p_bzs = df_bzs.shape[1]
p = p_cds + p_bzs

cds_tenors = np.array([0.5, 1, 3, 5, 7, 10, 15, 20, 30]).reshape(p_cds,1)
cds_spreads = df_cds[df_cds.index == date].values.reshape(p_cds,1)

z_spreads_ttm = df_bzs_ttm[df_bzs_ttm.index == date].values.reshape(p_bzs, 1)
z_spreads = df_bzs[df_bzs.index == date].values.reshape(p_bzs, 1)

fig, ax = plt.subplots(figsize=(20,10))
ax.scatter(z_spreads_ttm, z_spreads*100, label='RBZ (True)', color=colors[0])
ax.scatter(cds_tenors, cds_spreads*100, label='CDS (True)', color=colors[-2])
ax.axhline(y=0, color='lightgray')
ax.axvline(x=0, color='lightgray')
ax.legend(loc='upper left')
ax.set_title(f'{name} Spreads on {date}', size=35)
ax.set_xlabel('Time to Maturity (Years)')
ax.set_ylabel('Spreads (bp)')
plt.tight_layout()
# plt.show()
plt.savefig(os.path.join(plotfolder, f'fig{plot_index}_{date}.pdf'))
plot_index += 1

loc = np.invert(np.isnan(z_spreads)).flatten()
index = z_spreads_ttm[loc].flatten().argsort()
z_ttm = z_spreads_ttm[loc][index]
dup = duplicates(z_ttm)
z_ttm = z_ttm[np.invert(dup)].flatten()
z = z_spreads[loc][index][np.invert(dup)].flatten()

m = 1000
maturity = np.linspace(1/12, 30, m)
cds_spline = UnivariateSpline(cds_tenors.flatten(), cds_spreads.flatten(), k=3)
rbz_spline = UnivariateSpline(z_ttm, z, k=3, ext=3)

fig, ax = plt.subplots(figsize=(20,10))
ax.axhline(y=0, color='lightgray')
ax.axvline(x=0, color='lightgray')
ax.fill_between(maturity, cds_spline(maturity)*100 -rbz_spline(maturity)*100, color=colors[2], alpha=0.5, label='Smoothed Cubic Spline Basis')
ax.scatter(z_spreads_ttm, z_spreads*100, label='RBZ', color=colors[0])
ax.plot(maturity, rbz_spline(maturity)*100, label='Smoothed Cubic Spline RBZ', color=colors[0])
ax.scatter(cds_tenors, cds_spreads*100, label='CDS', color=colors[-2])
ax.plot(maturity, cds_spline(maturity)*100, label='Smoothed Cubic Spline CDS', color=colors[-2])
ax.legend(loc='center right')
ax.set_title(f'{name} Spreads on {date}', size=35)
ax.set_xlabel('Time to Maturity (Years)')
ax.set_ylabel('Spreads (bp)')
plt.tight_layout()
# plt.show()
plt.savefig(os.path.join(plotfolder, f'fig{plot_index}_{date}.pdf'))
plot_index += 1

DAYS = 365
MONTHS = 12

maturity_buckets = [(30/DAYS,  6/MONTHS), (6/MONTHS, 1),
                    (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7),
                    #(7, 8),
                    #(8, 9),
                    (7, 10),
                    (10, 15), (15, 20), (20, 25), (25, 30)]

y = np.concatenate((cds_spreads, z_spreads), axis=0)
loc = np.invert(np.isnan(y)).flatten()
y_dag = y[loc]

# z_spreads_ttm = np.copy(cds_tenors)

dmc_closest = DesignMatrixConstruction(cds_tenors, z_spreads_ttm, linear_interpolation=False, nelson_siegel=False)
dmc_closest_hat = DesignMatrixConstruction(cds_tenors, maturity.reshape(m,1), linear_interpolation=False, nelson_siegel=False)
Z_dag_closest = dmc_closest.make_design()[loc]
Z_hat_bonds_closest = dmc_closest_hat.make_design()[p_cds:, :]

dmc_buckets = DesignMatrixConstruction(cds_tenors, z_spreads_ttm, maturity_buckets, linear_interpolation=False, nelson_siegel=False)
dmc_buckets_hat = DesignMatrixConstruction(cds_tenors, maturity.reshape(m,1), maturity_buckets, linear_interpolation=False, nelson_siegel=False)
Z_dag_buckets = dmc_buckets.make_design()[loc]
Z_hat_bonds_buckets = dmc_buckets_hat.make_design()[p_cds:, :]

dmc_linear = DesignMatrixConstruction(cds_tenors, z_spreads_ttm, nelson_siegel=False)
dmc_linear_hat = DesignMatrixConstruction(cds_tenors, maturity.reshape(m,1), nelson_siegel=False)
Z_dag_linear = dmc_linear.make_design()[loc]
Z_hat_bonds_linear = dmc_linear_hat.make_design()[p_cds:, :]

dmc_spline = DesignMatrixConstruction(cds_tenors, z_spreads_ttm, nelson_siegel=False, linear_interpolation=False, spline=True, seperate=True)
dmc_spline_hat = DesignMatrixConstruction(cds_tenors, maturity.reshape(m,1), nelson_siegel=False, linear_interpolation=False, spline=True, seperate=True)
Z_dag_spline = dmc_spline.make_design()[loc]
Z_hat_bonds_spline = dmc_spline_hat.make_design()[p_cds:, :]

Z_dags = [Z_dag_closest, Z_dag_buckets, Z_dag_linear, Z_dag_spline]
Z_hat_bonds = [Z_hat_bonds_closest, Z_hat_bonds_buckets, Z_hat_bonds_linear, Z_hat_bonds_spline]
labels = ['Nearest Neighbor', 'Bucketed', 'Linear', 'Seperate Spline']
for i in range(len(labels)):
    Z_dag = Z_dags[i]
    Z_hat_bond = Z_hat_bonds[i]
    Z_hat_cds = np.copy(Z_hat_bond)
    Z_hat_cds[:, 1] = 1

    if labels[i] == 'Seperate Spline':
        Z_hat_cds = Z_hat_cds[:, (0,1, 5,6,7, 2,3,4)]


    alpha = inv(Z_dag.T @ Z_dag) @ Z_dag.T @ y_dag
    loss = np.round(np.square(y_dag*100 - 100*Z_dag @ alpha).mean(),3)
    print(loss)

    y_hat_bonds = Z_hat_bond @ alpha * 100
    y_hat_cds = Z_hat_cds @ alpha * 100

    basis = (y_hat_cds - y_hat_bonds).flatten()

    fig, ax = plt.subplots(figsize=(20, 10))
    ax.axhline(y=0, color='lightgray')
    ax.axvline(x=0, color='lightgray')
    ax.fill_between(maturity, cds_spline(maturity) * 100 - rbz_spline(maturity) * 100, color=colors[2], alpha=0.5,
                    label='Smoothed Cubic Spline Basis')
    ax.fill_between(maturity, basis, color=colors[5], alpha=0.5,
                    label=f'{labels[i]} Basis')
    ax.scatter(z_spreads_ttm, z_spreads * 100, label='RBZ', color=colors[0])
    ax.plot(maturity, rbz_spline(maturity) * 100, label='Smoothed Cubic Spline RBZ', color=colors[0])
    ax.plot(maturity, y_hat_bonds, label=f'RBZ {labels[i]}', color=colors[3], linestyle='dotted', linewidth=3)
    ax.scatter(cds_tenors, cds_spreads * 100, label='CDS', color=colors[-2])
    ax.plot(maturity, cds_spline(maturity) * 100, label='Smoothed Cubic Spline CDS', color=colors[-2])
    ax.plot(maturity, y_hat_cds, label=f'CDS {labels[i]}', color=colors[4], linestyle='dashed')

    ax.legend(loc='center right')
    ax.set_title(f'{name} Spreads on {date}', size=35)
    ax.set_xlabel('Time to Maturity (Years)')
    ax.set_ylabel('Spreads (bp)')
    plt.tight_layout()
    plt.text(0.1, 150, f'MSE={loss} bp', fontsize=22)
    # plt.show()
    plt.savefig(os.path.join(plotfolder, f'fig{plot_index}_{date}.pdf'))
    plot_index += 1


method = 'L-BFGS-B'
fscale = 1
dmc_nelson_siegel = DesignMatrixConstruction(cds_tenors, z_spreads_ttm,
                                                 linear_interpolation=False, nelson_siegel=True, idio_decay=False)
def objf(params, y):
    loglmbda = params[-1]
    Z = dmc_nelson_siegel.make_design(loglmbda1=loglmbda)[loc]
    n, k = Z.shape
    alpha = params[:-1].reshape(k,1)
    loss = np.square(y - Z @ alpha).mean()
    return loss
func = lambda params: objf(params, y_dag) * fscale
grad = lambda params: approx_fprime(params, func, 6.5e-7)
inits = np.log(np.ones(5)* np.exp(-1.5))
res_nelson_siegel = minimize(func, inits, jac=grad, method=method, options={'maxiter': 500})
print(res_nelson_siegel)
print('\n')

dmc_nelson_siegel_decay = DesignMatrixConstruction(cds_tenors, z_spreads_ttm,
                                                 linear_interpolation=False, nelson_siegel=True, idio_decay=True)
def objf(params, y):
    loglmbda1 = params[-1]
    loglmbda2 = params[-2]
    Z = dmc_nelson_siegel_decay.make_design(loglmbda1=loglmbda1, loglmbda2=loglmbda2)[loc]
    n, k = Z.shape
    alpha = params[:-2].reshape(k,1)
    loss = np.square(y - Z @ alpha).mean()
    return loss
func = lambda params: objf(params, y_dag) * fscale
grad = lambda params: approx_fprime(params, func, 6.5e-7)
inits = np.log(np.ones(6) * np.exp(-1.5))
res_nelson_siegel_decay = minimize(func, inits, jac=grad, method=method, options={'maxiter': 500})
print(res_nelson_siegel_decay)
print('\n')



dmc_nelson_siegel_decay_linear = DesignMatrixConstruction(cds_tenors, z_spreads_ttm,
                                                 linear_interpolation=True, nelson_siegel=True, idio_decay=True)
def objf(params, y):
    loglmbda1 = params[-1]
    loglmbda2 = params[-2]
    Z = dmc_nelson_siegel_decay_linear.make_design(loglmbda1=loglmbda1, loglmbda2=loglmbda2)[loc]
    n, k = Z.shape
    alpha = params[:-2].reshape(k,1)
    loss = np.square(y - Z @ alpha).mean()
    return loss
func = lambda params: objf(params, y_dag) * fscale
grad = lambda params: approx_fprime(params, func, 6.5e-7)
inits = np.log(np.ones(14)* np.exp(-1.5))
res_nelson_siegel_decay_linear = minimize(func, inits, jac=grad, method=method, options={'maxiter': 500})
print(res_nelson_siegel_decay_linear)
print('\n')

dmc_nelson_siegel_decay_seperate = DesignMatrixConstruction(cds_tenors, z_spreads_ttm,
                                                 linear_interpolation=False, nelson_siegel=True, idio_decay=True,
                                                            seperate=True)
def objf(params, y):
    loglmbda1 = params[-1]
    loglmbda2 = params[-2]
    Z = dmc_nelson_siegel_decay_seperate.make_design(loglmbda1=loglmbda1, loglmbda2=loglmbda2)[loc]
    n, k = Z.shape
    alpha = params[:-2].reshape(k,1)
    loss = np.square(y - Z @ alpha).mean()
    return loss
func = lambda params: objf(params, y_dag) * fscale
grad = lambda params: approx_fprime(params, func, 6.5e-7)
inits = np.log(np.ones(8)* np.exp(-1.5))
res_nelson_siegel_decay_seperate = minimize(func, inits, jac=grad,
                                            method=method, options={'maxiter': 500})
print(res_nelson_siegel_decay_seperate)
print('\n')

labels = ['NS', 'NS + Idio Decay', 'NS + Idio Decay + Linear', 'NS + Idio Decay + Seperate']
for i in range(len(labels)):
    if labels[i] == 'NS':
        params = res_nelson_siegel.x
        loss = np.round(res_nelson_siegel.fun * 100*100, 3)
        loglmbda = params[-1]
        dmc = DesignMatrixConstruction(cds_tenors, maturity.reshape(m,1),
                                       linear_interpolation=False, nelson_siegel=True, idio_decay=False)
        Z_hat_cds = dmc.make_design(loglmbda1=loglmbda)[p_cds:]
        Z_hat_cds[:, 1] = 1
        Z_hat_bonds = dmc.make_design(loglmbda1=loglmbda)[p_cds:]
        n, k = Z_hat_bonds.shape
        alpha = params[:-1].reshape(k, 1)
    elif labels[i] == 'NS + Idio Decay':
        params = res_nelson_siegel_decay.x
        loss = np.round(res_nelson_siegel_decay.fun * 100*100, 3)
        loglmbda1 = params[-1]
        loglmbda2 = params[-2]
        dmc = DesignMatrixConstruction(cds_tenors, maturity.reshape(m, 1),
                                       linear_interpolation=False, nelson_siegel=True, idio_decay=True)
        Z_hat_cds = dmc.make_design(loglmbda1=loglmbda2, loglmbda2=loglmbda1)[p_cds:]
        Z_hat_cds[:, 1] = 1
        Z_hat_bonds = dmc.make_design(loglmbda1=loglmbda1, loglmbda2=loglmbda2)[p_cds:]
        n, k = Z_hat_bonds.shape
        alpha = params[:-2].reshape(k, 1)
    elif labels[i] == 'NS + Idio Decay + Linear':
        params = res_nelson_siegel_decay_linear.x
        loss = np.round(res_nelson_siegel_decay_linear.fun * 100*100, 3)
        loglmbda1 = params[-1]
        loglmbda2 = params[-2]
        dmc = DesignMatrixConstruction(cds_tenors, maturity.reshape(m, 1),
                                       linear_interpolation=True, nelson_siegel=True, idio_decay=True)
        Z_hat_cds = dmc.make_design(loglmbda1=loglmbda2, loglmbda2=loglmbda1)[p_cds:]
        Z_hat_cds[:, 1] = 1
        Z_hat_bonds = dmc.make_design(loglmbda1=loglmbda1, loglmbda2=loglmbda2)[p_cds:]
        n, k = Z_hat_bonds.shape
        alpha = params[:-2].reshape(k, 1)
    else:
        params = res_nelson_siegel_decay_seperate.x
        loss = np.round(res_nelson_siegel_decay_seperate.fun * 100*100, 3)
        loglmbda1 = params[-1]
        loglmbda2 = params[-2]
        dmc = DesignMatrixConstruction(cds_tenors, maturity.reshape(m, 1),
                                       linear_interpolation=False, nelson_siegel=True, idio_decay=True, seperate=True)
        Z_hat_cds = dmc.make_design(loglmbda1=loglmbda2, loglmbda2=loglmbda1)[p_cds:]
        Z_hat_cds[:, 1] = 1
        Z_hat_cds = Z_hat_cds[:, (0,1, 4,5, 2,3)]
        Z_hat_bonds = dmc.make_design(loglmbda1=loglmbda1, loglmbda2=loglmbda2)[p_cds:]
        n, k = Z_hat_bonds.shape
        alpha = params[:-2].reshape(k, 1)

    y_hat_bonds = Z_hat_bonds @ alpha * 100
    y_hat_cds = Z_hat_cds @ alpha * 100

    basis = (y_hat_cds - y_hat_bonds).flatten()

    fig, ax = plt.subplots(figsize=(20, 10))
    ax.axhline(y=0, color='lightgray')
    ax.axvline(x=0, color='lightgray')
    ax.fill_between(maturity, cds_spline(maturity) * 100 - rbz_spline(maturity) * 100, color=colors[2], alpha=0.5,
                    label='Smoothed Cubic Spline Basis')
    ax.fill_between(maturity, basis, color=colors[5], alpha=0.5,
                    label=f'{labels[i]} Basis')
    ax.scatter(z_spreads_ttm, z_spreads * 100, label='RBZ', color=colors[0])
    ax.plot(maturity, rbz_spline(maturity) * 100, label='Smoothed Cubic Spline RBZ', color=colors[0])
    ax.plot(maturity, y_hat_bonds, label=f'RBZ {labels[i]}', color=colors[3], linestyle='dotted', linewidth=3)
    ax.scatter(cds_tenors, cds_spreads * 100, label='CDS', color=colors[-2])
    ax.plot(maturity, cds_spline(maturity) * 100, label='Smoothed Cubic Spline CDS', color=colors[-2])
    ax.plot(maturity, y_hat_cds, label=f'CDS {labels[i]}', color=colors[4], linestyle='dashed')

    ax.legend(loc='center right')
    ax.set_title(f'{name} Spreads on {date}', size=35)
    ax.set_xlabel('Time to Maturity (Years)')
    ax.set_ylabel('Spreads (bp)')
    plt.text(0.1, 150, f'MSE={loss} bp', fontsize=22)
    plt.tight_layout()
    # plt.savefig(os.path.join(plotfolder, f'fig{plot_index}_{date}.pdf'))
    plot_index += 1

plt.show()
