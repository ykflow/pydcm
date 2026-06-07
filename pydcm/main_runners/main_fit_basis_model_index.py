import os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from models.dynamic_curve_models import DynamicCurveModels
from config.config import *
from config.config import effect_coded_tenor, variance_pillars_cds, variance_pillars_z, maturity_buckets
from config.config import effect_coded_bucket
from config.config_utils import import_spread_data
from plotting_tools.set_plotting_theme import set_theme, diverge_map, colors
from calculators.eonia_spread_calculator import RatesReader
from config.config_utils import filter_on_dates
from models.rolling_window_least_squares import RollingWindowLeastSquareAnalysis
from models.least_squares import OLS
import pickle
from joblib import load


def detrend(df: pd.DataFrame):
    n = df.shape[0]
    y = df.values.reshape(n,1).copy()
    trend = np.linspace(1, n, n).reshape(n,1)
    const = np.ones((n,1))
    X = np.concatenate((const, trend), axis=1)

    beta = np.linalg.inv(X.T @ X) @ X.T @ y
    print(beta)
    estimated_trend = trend @ beta[1].reshape(1,1)
    df_detrended = pd.DataFrame(y - estimated_trend, columns=df.columns, index=df.index)
    df_trend = pd.DataFrame(estimated_trend, columns=['Trend'], index=df.index)
    return df_detrended, df_trend


### CONFIG
set_theme()
thisfolder = Path(os.path.dirname(os.path.realpath(__file__)))
basefolder = thisfolder.parent
datafolder = os.path.join(basefolder, 'data_storage')
picklefolder = os.path.join(basefolder, 'pickle_folder')
plotfolder = os.path.join(basefolder, 'plot_folder')
HUNDRED = 100

firm_names =  ['Bankinter S A', 'Bco Bilbao Vizcaya Argentaria S A', 'BNP Paribas', 'BPER Bca SpA', 'CaixaBank SA',
                'Commerzbank AG', 'Cr Agricole SA', 'Deutsche Bk AG', 'Erste Group Bk AG',  'Intesa Sanpaolo SpA',
                'Mediobanca SpA', 'Raiffeisen Bk Intl AG', 'Bco SANTANDER SA', 'Societe Generale', 'UniCredit SpA']

### LOAD DATA
start = '2011'
train_end = '20221208'
end = '20221208'
min_ttm = 1/4
max_ttm = 30.90
min_obs = 1
cds_tenors = np.array([0.5, 1, 3, 5, 7, 10]).reshape(6, 1)
variance_pillars_cds = np.array([.5, 1, 5, 10]).reshape(4, 1)
variance_pillars_z = np.array([.5, 1, 5, 10]).reshape(4, 1)
cds_cols = ['Date',  'Spread6m', 'Spread1y', 'Spread3y', 'Spread5y', 'Spread7y', 'Spread10y',]
import_spread_args = (datafolder, start, train_end, end, min_ttm, max_ttm, min_obs, cds_cols, cds_tenors, remove_negative_zspreads)

euribor_tenors = np.array([0.25, 2, 5, 10,  20, 30]).reshape(6, 1).T
euribor_labels = ['3M', '2Y', '5Y', '10Y', '20Y', '30Y']

rates = pd.read_excel(os.path.join(datafolder, 'Rates/EURIBOR_EONIA.xlsx'))
rates_calculator = RatesReader(rates, ticker='EUR6M')
df_curves_euribor = rates_calculator.build_curves(maturities=euribor_tenors,labels=euribor_labels)
df_curves_euribor = filter_on_dates(df_curves_euribor, start, end) * HUNDRED * HUNDRED


df_level_euribor = pd.DataFrame(df_curves_euribor['10Y'])
df_slope_euribor = pd.DataFrame(df_curves_euribor['3M'] - df_curves_euribor['10Y'])
df_curvature_euribor = pd.DataFrame(2 * df_curves_euribor['2Y'] - df_curves_euribor['3M'] - df_curves_euribor['10Y'])
df_euribor_taylor = pd.concat([df_level_euribor, df_slope_euribor, df_curvature_euribor], axis=1)
df_euribor_taylor_detrended = pd.concat([detrend(df_level_euribor)[0], detrend(df_slope_euribor)[0], detrend(df_curvature_euribor)[0]], axis=1)
df_euribor_taylor.columns = ['EURIBOR_LEVEL', 'EURIBOR_SLOPE', 'EURIBOR_CURVATURE']
df_euribor_taylor_detrended.columns = ['EURIBOR_LEVEL', 'EURIBOR_SLOPE', 'EURIBOR_CURVATURE']

df_cds = pd.DataFrame()
df_cds_ttm = pd.DataFrame()
df_zv = pd.DataFrame()
df_zv_ttm = pd.DataFrame()

for name in firm_names:
    try:
        df_cds_tmp, df_cds_ttm_tmp, df_zv_tmp, df_zv_ttm_tmp, n_train = import_spread_data(name, *import_spread_args)
        df_cds = pd.concat([df_cds, df_cds_tmp],axis=1)
        df_cds_ttm = pd.concat([df_cds_ttm, df_cds_ttm_tmp],axis=1)
        df_zv = pd.concat([df_zv, df_zv_tmp],axis=1)
        df_zv_ttm = pd.concat([df_zv_ttm, df_zv_ttm_tmp],axis=1)
        print(name)
    except:
        pass

# df_cds_ttm = df_cds_ttm.groupby(by=df_cds_ttm.columns, axis=1).mean()[cds_cols[1:]]

df_cds = df_cds.groupby(by=df_cds.columns, axis=1).mean()[cds_cols[1:]]
df_cds.columns = ['6M', '1Y', '3Y', '5Y', '7Y', '10Y']
df_cds *= HUNDRED
df_zv *= HUNDRED

dict_tenor_colors = dict({'6M':0.5/14, '1Y':4/14, '3Y':6/14, '5Y':8/14, '7Y':10/14, '10Y': 13/14})

cm = diverge_map(high=colors[2], low=colors[0])
fig, ax = plt.subplots(ncols=2, figsize=(20,10),  sharey=True, sharex=True)
for ax_ in ax.flatten(): ax_.axhline(y=0, color=colors[5], label='_nolegend_')
df_stacked_zv = pd.DataFrame(df_zv.stack(dropna=False).reset_index(level=1, drop=True))
df_stacked_zv_ttm = pd.DataFrame(df_zv_ttm.stack(dropna=False).reset_index(level=1, drop=True))
for key in dict_tenor_colors.keys():
    ax[0].plot(df_cds.index, df_cds[key], label=key, color=cm(dict_tenor_colors[key]), linewidth=2)
ax[0].set_xlim(df_cds.index.min(), df_cds.index.max())

c = df_stacked_zv_ttm.values.copy()
c[c>1] += 3
plot = ax[1].scatter(df_stacked_zv.index, df_stacked_zv.values, s=5,
                     c=c, cmap=cm, label='_nolegend_', alpha=0.25, vmin=0.2, vmax=14.5)
ax[1].set_xlim(df_stacked_zv.index.min(), df_stacked_zv.index.max())

ax[0].set_xlabel("")
ax[0].set_ylabel('bps', labelpad=10)
ax[0].set_title(f'Average CDS Spreads EU Banks', size=25)
ax[1].set_title(f'Z-Spreads EU Banks', size=25)
ax[0].axvline(x=pd.Timestamp(train_end), color=colors[5], linestyle='dotted')
ax[1].axvline(x=pd.Timestamp(train_end), color=colors[5], linestyle='dotted')
ax[0].legend(ncol=3, loc='upper center', prop={'size': 20})
plt.tight_layout()
plt.show()


df_euribor_taylor_diff = df_euribor_taylor.reindex(df_cds.index).ffill().bfill().copy()
df_euribor_taylor = df_euribor_taylor.reindex(df_cds.index)
dict_tenors = dict({'6M':0.5, '1Y':1, '3Y':3., '5Y':5., '7Y':7., '10Y': 10.})
dict_maturity_range = dict()
dict_maturity_range['6M'] = [0.24, 1]
dict_maturity_range['1Y'] = [0.5, 3]
dict_maturity_range['3Y'] = [1, 5]
dict_maturity_range['5Y'] = [3, 7]
dict_maturity_range['7Y'] = [5, 10]
dict_maturity_range['10Y'] = [7, 15]

dict_Y = dict()
dict_X = dict()
for key in dict_maturity_range:
    dict_Y[key] = pd.DataFrame()
    dict_X[key] = pd.DataFrame()

for t in df_cds.index:
    loc = np.invert(df_zv_ttm.loc[t].isna().values)
    z = df_zv.loc[t][loc]
    z_ttm = df_zv_ttm.loc[t][loc]

    for key in dict_maturity_range.keys():
        lb, ub = dict_maturity_range[key]
        loc = ((lb <= z_ttm) & (z_ttm < ub)).values
        p = loc.sum()
        tmp_z = pd.DataFrame(z[loc].values, index=[t]*p, columns=['Z(tau)'])
        tmp_z_ttm = pd.DataFrame(z_ttm[loc].values, index=[t]*p, columns=['tau'])
        tmp_cds = pd.DataFrame(df_cds.loc[t, key], index=[t]*p, columns=[f'CDS(tau)'])
        tmp_x = pd.concat([tmp_z_ttm, tmp_cds], axis=1)

        for taylor in ['EURIBOR_LEVEL', 'EURIBOR_SLOPE', 'EURIBOR_CURVATURE']:
            tmp_x = pd.concat([tmp_x, pd.DataFrame(df_euribor_taylor.loc[t, taylor], index=[t] * p, columns=[f'{taylor}'])], axis=1)

        dict_Y[key] = pd.concat([dict_Y[key], tmp_z], axis=0)
        dict_X[key] = pd.concat([dict_X[key], tmp_x], axis=0)

df_zv_avg = pd.DataFrame()
for key in dict_Y.keys():
    df_zv_avg = pd.concat([df_zv_avg, dict_Y[key].groupby(by=dict_Y[key].index).mean()], axis=1)
df_zv_avg.columns = ['6M', '1Y', '3Y', '5Y', '7Y', '10Y']

fig, ax = plt.subplots(figsize=(20,10), ncols=2, sharey=True)
for ax_ in ax.flatten(): ax_.axhline(y=0, color=colors[5], label='_nolegend_')
df_stacked_zv = pd.DataFrame(df_zv.stack(dropna=False).reset_index(level=1, drop=True))
df_stacked_zv_ttm = pd.DataFrame(df_zv_ttm.stack(dropna=False).reset_index(level=1, drop=True))
for key in dict_tenor_colors.keys():
    ax[0].plot(df_zv_avg.index, df_zv_avg[key], label=key, color=cm(dict_tenor_colors[key]), linewidth=2)
    ax[1].plot(df_zv_avg.index, df_zv_avg[key].rolling(7).mean(), label=key, color=cm(dict_tenor_colors[key]), linewidth=2)
ax[0].set_xlim(df_cds.index.min(), df_cds.index.max())
ax[1].set_xlim(df_cds.index.min(), df_cds.index.max())
ax[0].legend(ncol=3)
ax[0].set_ylabel('bps', labelpad=10)
ax[0].set_title(f'Average Z-Spreads EU Banks', size=25)
ax[1].set_title(f'Average Z-Spreads EU Banks (Smoothed)', size=25)
plt.tight_layout()
plt.show()


fig, ax = plt.subplots(figsize=(20,10), ncols=2, nrows=3, sharey=True, sharex=True)
axs = ax.flatten()
for ax_ in axs: ax_.axhline(y=0, color=colors[5])
i = 0
for key in dict_Y.keys():
    axs[i].plot(dict_Y[key], label=f'Z({dict_maturity_range[key]})', alpha=0.5)
    axs[i].plot(dict_Y[key].groupby(by=dict_Y[key].index).mean().rolling(3).mean(), label=f'SMT-Z({key})')
    axs[i].plot(df_cds[key], label=f'CDS({key})')
    axs[i].set_xlim(dict_Y[key].index.min(), dict_Y[key].index.max())
    axs[i].legend(prop={'size':16})
    i +=1
plt.tight_layout()
plt.show()


# fig, ax = plt.subplots(figsize=(20,10), ncols=2, sharey=True)
# df_stacked_zv = pd.DataFrame(df_zv.stack(dropna=False).reset_index(level=1, drop=True))
# df_stacked_zv_ttm = pd.DataFrame(df_zv_ttm.stack(dropna=False).reset_index(level=1, drop=True))
# df_basis_emperical = df_zv_avg.rolling(7).mean() - df_cds
# # for key in dict_tenor_colors.keys():
# ax[0].plot(df_basis_emperical.index, df_basis_emperical.mean(axis=1), linewidth=2)
# ax[1].plot(df_euribor_taylor)
# ax[0].set_xlim(df_cds.index.min(), df_cds.index.max())
# ax[1].set_xlim(df_cds.index.min(), df_cds.index.max())
# ax[0].legend(ncol=3)
# # ax.set_ylabel('bps', labelpad=10)
# # ax.set_title(f'Empirical Basis', size=25)
# plt.tight_layout()
# plt.show()

df_basis_emperical = df_zv_avg.rolling(7).mean() - df_cds
df_basis_emperical.plot(figsize=(20,10))
plt.tight_layout()
plt.show()

df_basis_emperical = df_zv_avg.rolling(7).mean() - df_cds
fig, ax = plt.subplots(figsize=(20,10))
ax.plot(df_basis_emperical[['5Y']])
ax.axhline(y=0, color=colors[5])
ax.set_xlim(pd.to_datetime('20150101'), pd.to_datetime('20191231'))
plt.tight_layout()
plt.show()


# fig, ax = plt.subplots(figsize=(20,10), ncols=1, sharey=True)
# df_stacked_zv = pd.DataFrame(df_zv.stack(dropna=False).reset_index(level=1, drop=True))
# df_stacked_zv_ttm = pd.DataFrame(df_zv_ttm.stack(dropna=False).reset_index(level=1, drop=True))
# df_basis_emperical = df_zv_avg.rolling(7).mean() - df_cds
# # for key in dict_tenor_colors.keys():
# ax.plot(df_basis_emperical.index, df_basis_emperical.mean(axis=1), linewidth=2)
# ax.plot(df_euribor_taylor)
# ax.set_xlim(df_cds.index.min(), df_cds.index.max())
# ax.legend(['Avg Basis', 'EUR(10Y)', 'EUR(Slope)', 'EUR(Curv)'])
# # ax.set_ylabel('bps', labelpad=10)
# # ax.set_title(f'Empirical Basis', size=25)
# plt.tight_layout()
# plt.show()


# fig, ax = plt.subplots(figsize=(20,10), ncols=1, sharey=True)
# df_stacked_zv = pd.DataFrame(df_zv.stack(dropna=False).reset_index(level=1, drop=True))
# df_stacked_zv_ttm = pd.DataFrame(df_zv_ttm.stack(dropna=False).reset_index(level=1, drop=True))
# df_basis_emperical = df_zv_avg.rolling(7).mean() - df_cds
# # for key in dict_tenor_colors.keys():
# ax.plot(df_basis_emperical.index, df_basis_emperical.mean(axis=1), linewidth=2)
# ax.plot(df_euribor_taylor_detrended)
# ax.set_xlim(df_cds.index.min(), df_cds.index.max())
# ax.legend(['Avg Basis', 'EUR(10Y)', 'EUR(Slope)', 'EUR(Curv)'])
# # ax.set_ylabel('bps', labelpad=10)
# # ax.set_title(f'Empirical Basis', size=25)
# plt.tight_layout()
# plt.show()




fig, ax = plt.subplots(figsize=(20,10), ncols=2, sharey=True)
for ax_ in ax.flatten(): ax_.axhline(y=0, color=colors[5], label='_nolegend_')
df_stacked_zv = pd.DataFrame(df_zv.stack(dropna=False).reset_index(level=1, drop=True))
df_stacked_zv_ttm = pd.DataFrame(df_zv_ttm.stack(dropna=False).reset_index(level=1, drop=True))
for key in dict_tenor_colors.keys():
    ax[0].plot(df_cds.index, df_cds[key], label=key, color=cm(dict_tenor_colors[key]), linewidth=2)
    ax[1].plot(df_zv_avg.index, df_zv_avg[key].rolling(7).mean(), label=key, color=cm(dict_tenor_colors[key]), linewidth=2)
ax[0].set_xlim(df_cds.index.min(), df_cds.index.max())
ax[1].set_xlim(df_cds.index.min(), df_cds.index.max())
ax[0].legend(ncol=3)
ax[0].set_ylabel('bps', labelpad=10)
ax[0].set_title(f'Average CDS Spreads EU Banks', size=25)
ax[1].set_title(f'Average Z-Spreads EU Banks (Smoothed)', size=25)
plt.tight_layout()
plt.show()


for key in dict_X.keys():
    dict_X[key][f'X0'] = np.ones(dict_X[key].shape[0]) #* dict_X[key]['tau']
    dict_X[key][f'X1'] = dict_X[key][f'CDS(tau)'] * dict_X[key]['tau'] / dict_tenors[key]
    dict_X[key][f'X2'] = dict_X[key]['EURIBOR_SLOPE'] * dict_X[key]['tau']
    # dict_X[key][f'X3'] = dict_X[key]['EURIBOR_CURVATURE'] * dict_X[key]['tau'] * dict_X[key]['tau']
    # dict_X[key][f'X4'] = dict_X[key]['EURIBOR_LEVEL']


regressors = ['X0', 'X1', 'X2']#, 'X3']
fig, ax = plt.subplots(figsize=(20, 10), ncols=2, sharey=True)
for ax_ in ax.flatten(): ax_.axhline(y=0, color=colors[5], label='_nolegend_')
for key in dict_Y.keys():
    X = dict_X[key][regressors].copy()
    X_fixed = pd.concat([
        pd.DataFrame(np.ones(df_cds.shape[0]), columns=['CONST'], index=df_cds.index),
        df_cds[key],
        df_euribor_taylor['EURIBOR_SLOPE'] * dict_tenors[key],
        # df_euribor_taylor['EURIBOR_CURVATURE'] * dict_tenors[key] * dict_tenors[key]
    ], axis=1)

    y = dict_Y[key].copy()
    n, k = X.shape
    betas = (np.linalg.inv(X.T @ X) @ X.T @ y).values.reshape(k,1)
    print(betas.round(3), '\n')
    fit_fixed = X_fixed @ betas

    ax[0].plot(fit_fixed.index,  fit_fixed.values, label=key, color=cm(dict_tenor_colors[key]))
    ax[1].plot(df_zv_avg.index, df_zv_avg[[key]].rolling(7).mean(), label=key, color=cm(dict_tenor_colors[key]))
ax[0].set_title(f'Fitted Z-Spreads (Tenor-wise model)', size=25)
ax[1].set_title(f'Fitted Z-Spreads (Smoothed)', size=25)
ax[0].legend(ncol=3)
plt.tight_layout()
plt.show()

df_betas = pd.DataFrame()
fig, ax = plt.subplots(figsize=(20,10), ncols=2, nrows=3, sharey=True, sharex=True)
axs = ax.flatten()
for ax_ in axs: ax_.axhline(y=0, color=colors[5])
i = 0
for key in dict_Y.keys():
    axs[i].plot(dict_Y[key], label=f'Z({dict_maturity_range[key]})', alpha=0.5)
    axs[i].plot(dict_Y[key].groupby(by=dict_Y[key].index).mean().rolling(3).mean(), label=f'SMT-Z({key})')


    X = dict_X[key][regressors].copy()
    X_fixed = pd.concat([
        pd.DataFrame(np.ones(df_cds.shape[0]), columns=['CONST'], index=df_cds.index),
        df_cds[key],
        df_euribor_taylor['EURIBOR_SLOPE'] * dict_tenors[key],
        # df_euribor_taylor['EURIBOR_CURVATURE'] * dict_tenors[key] * dict_tenors[key]
    ], axis=1)

    y = dict_Y[key].copy()
    n, k = X.shape
    betas = (np.linalg.inv(X.T @ X) @ X.T @ y).values.reshape(k, 1)
    print(betas.round(3), '\n')
    fit_fixed = X_fixed @ betas
    axs[i].plot(df_cds[key], label=f'CDS({key})')
    axs[i].plot(fit_fixed.index, fit_fixed.values, label=f'FIT-Z({key})', color='black')

    df_betas = pd.concat([df_betas, pd.DataFrame(betas, columns=[key], index=['Const', f'CDS(tau)', 'Slope'])], axis=1)

    axs[i].set_xlim(dict_Y[key].index.min(), dict_Y[key].index.max())
    axs[i].legend(prop={'size':16})
    i +=1
plt.tight_layout()
plt.show()


# fig, ax = plt.subplots(figsize=(20,10), ncols=2, sharey=True)
# for ax_ in ax.flatten(): ax_.axhline(y=0, color=colors[5], label='_nolegend_')
# df_stacked_zv = pd.DataFrame(df_zv.stack(dropna=False).reset_index(level=1, drop=True))
# df_stacked_zv_ttm = pd.DataFrame(df_zv_ttm.stack(dropna=False).reset_index(level=1, drop=True))
# for key in dict_tenor_colors.keys():
#     ax[0].plot(df_zv_avg.index, df_zv_avg[key], label=key, color=cm(dict_tenor_colors[key]), linewidth=2)
#     ax[1].plot(df_zv_avg.index, df_zv_avg[key].rolling(7).mean(), label=key, color=cm(dict_tenor_colors[key]), linewidth=2)
# ax[0].set_xlim(df_cds.index.min(), df_cds.index.max())
# ax[1].set_xlim(df_cds.index.min(), df_cds.index.max())
# ax[0].legend(ncol=3)
# ax[0].set_ylabel('bps', labelpad=10)
# ax[0].set_title(f'Average Z-Spreads EU Banks', size=25)
# ax[1].set_title(f'Average Z-Spreads EU Banks (Smoothed)', size=25)
# plt.tight_layout()
# plt.show()


# for key in dict_X.keys():
#     dict_X[key][f'X0({key})'] = np.ones(dict_X[key].shape[0])
#     dict_X[key][f'X1({key})'] = dict_X[key][f'CDS(tau)'] * dict_X[key]['tau'] / dict_tenors[key]
#     dict_X[key][f'X2'] = dict_X[key]['EURIBOR_SLOPE'] * dict_X[key]['tau']
#
# Y = pd.DataFrame()
# X = pd.DataFrame()
# for key in dict_Y.keys():
#     Y = pd.concat([Y, dict_Y[key]], axis=0)
#     X = pd.concat([X, dict_X[key]], axis=0).fillna(0)
#
#
# Y.sort_index(inplace=True)
# X.sort_index(inplace=True)
# X['X0'] = 1
# vars = ['X0', 'X0(6M)', 'X0(1Y)', 'X0(3Y)', 'X0(7Y)', 'X0(10Y)', 'X1(6M)', 'X1(1Y)', 'X1(3Y)', 'X1(5Y)', 'X1(7Y)', 'X1(10Y)']
# X = X[vars]
# betas = np.linalg.inv(X.T @ X) @ X.T @ Y
# print(betas)
#
# df_X_fitted = pd.DataFrame()
# for t in df_cds.index:
#     p = 6
#     tmp0 = pd.DataFrame(np.concatenate((np.ones((p,1)), np.delete(np.eye(p), 3, axis=1)), axis=1), index=[t]*p, columns=['X0', 'X0(6M)', 'X0(1Y)', 'X0(3Y)', 'X0(7Y)', 'X0(10Y)'])
#     tmp1 = pd.DataFrame(np.eye(p) * df_cds[df_cds.index == t].values, index=[t]*p, columns=['X1(6M)', 'X1(1Y)', 'X1(3Y)', 'X1(5Y)', 'X1(7Y)', 'X1(10Y)'])
#     df_X_fitted = pd.concat([df_X_fitted, pd.concat([tmp0, tmp1], axis=1)], axis=0)
#
# df_Z_fitted = df_X_fitted @ betas.values.reshape(df_X_fitted.shape[1],1)
# df_Z_fitted = pd.DataFrame(df_Z_fitted.values.reshape(df_cds.shape), index=df_cds.index, columns=df_cds.columns)
#
# fig, ax = plt.subplots(figsize=(20,10), ncols=2, sharey=True)
# for ax_ in ax.flatten(): ax_.axhline(y=0, color=colors[5], label='_nolegend_')
# for key in dict_tenor_colors.keys():
#     ax[0].plot(df_Z_fitted[key], color=cm(dict_tenor_colors[key]), label=key)
#     ax[1].plot(df_zv_avg[key].rolling(7).mean(), color=cm(dict_tenor_colors[key]), label=key)
#
# ax[0].set_title(f'Fitted Z-Spreads (Curve-wise model)', size=25)
# ax[1].set_title(f'Fitted Bond-CDS Basis (Curve-wise model)', size=25)
# ax[0].legend(ncol=3)
# plt.tight_layout()
# plt.show()

#
#
#
# df_Z_fitted = (betas.values.flatten()[0] + df_cds * betas.values.flatten()[1])
# fig, ax = plt.subplots(figsize=(20,10), ncols=2)
# for ax_ in ax.flatten(): ax_.axhline(y=0, color=colors[5], label='_nolegend_')
# for key in dict_tenor_colors.keys():
#     ax[0].plot(df_Z_fitted[key], color=cm(dict_tenor_colors[key]), label=key)
#     ax[1].plot(df_zv_avg[[key]].rolling(7).mean(), color=cm(dict_tenor_colors[key]), label=key)
#
# ax[0].set_title(f'Fitted Z-Spreads (Curve-wise model)', size=25)
# ax[1].set_title(f'Fitted Z-Spreads (Smoothed)', size=25)
# ax[0].legend(ncol=3)
# plt.tight_layout()
# plt.show()



import statsmodels.api as sm

# h = 21
# regressors = ['X0', 'X1', 'X2', 'X3']
# dict_betas = dict()
# dict_fitted_curves = dict()
# for key in dict_Y.keys():
#     df_betas = pd.DataFrame()
#     df_fit = pd.DataFrame()
#     X = dict_X[key][regressors].copy()
#     y = dict_Y[key].copy()
#     X_fixed = pd.concat([
#         pd.DataFrame(np.ones(df_cds.shape[0]), columns=['CONST'], index=df_cds.index),
#         df_cds[key], df_euribor_taylor_diff['EURIBOR_SLOPE'] * dict_tenors[key],
#                      df_euribor_taylor_diff['EURIBOR_CURVATURE'] * dict_tenors[key] * dict_tenors[key]
#     ], axis=1)
#
#     timeline = X_fixed.index
#     n,  k = X_fixed.shape
#     for t in range(n - h):
#         start, end = timeline[t], timeline[t+h]
#         y_t = y[(y.index >= start) & (y.index < end)]
#         X_t = X[(X.index >= start) & (X.index < end)]
#         X_fixed_t = X_fixed[(X_fixed.index >= start) & (X_fixed.index < end)]
#
#         try:
#
#             betas_t = (np.linalg.inv(X_t.T @ X_t) @ X_t.T @ y_t).values.reshape(k, 1)
#             fit_fixed = X_fixed_t @ betas_t
#             date = X_fixed_t.index[-1]
#
#             df_betas = pd.concat([df_betas, pd.DataFrame(betas_t.T, index=[date], columns=regressors)])
#
#             df_fit = pd.concat([df_fit, pd.DataFrame(np.array([fit_fixed.values[-1], X_fixed_t[[key]].values[-1],
#                                                                fit_fixed.values[-1] - X_fixed_t[[key]].values[-1]
#                                                                ]).reshape(1,3),
#                                                      index=[date], columns=[f'Z({key})', f'CDS({key})', f'Basis({key})'])])
#         except:
#             pass
#
#     dict_betas[key] = df_betas.reindex(df_cds.index)
#     dict_fitted_curves[key] = df_fit.reindex(df_cds.index)
#
#
# for key in dict_fitted_curves.keys():
#     fig, ax = plt.subplots(figsize=(20,10))
#     ax.plot(dict_fitted_curves[key])
#     ax.set_ylim(-250, 500)
#     ax.legend(dict_fitted_curves[key].columns)
#     plt.tight_layout()
#     plt.show()
#
#
# for key in dict_fitted_curves.keys():
#     fig, ax = plt.subplots(figsize=(20,10))
#     ax.plot(dict_betas[key].iloc[:, 1:])
#     ax.legend(dict_betas[key].columns[1:])
#     plt.tight_layout()
#     plt.show()


regressors = ['X1', 'X2',]
dict_betas = dict()
dict_fitted_curves = dict()
fig, ax = plt.subplots(figsize=(20,10))
for key in ['6M', '1Y', '3Y', '5Y']:
    X = dict_X[key][regressors].copy()
    y = dict_Y[key].copy()
    X_fixed = pd.concat([
        pd.DataFrame(np.ones(df_cds.shape[0]), columns=['CONST'], index=df_cds.index),
        df_cds[key], df_euribor_taylor_diff['EURIBOR_SLOPE'] * dict_tenors[key],
                     # df_euribor_taylor_diff['EURIBOR_CURVATURE'] * dict_tenors[key] * dict_tenors[key]
    ], axis=1)
    model = RollingWindowLeastSquareAnalysis(y, X)
    model.fit(rolling=False, standardize_X=False)
    ax.plot(model.betas[['Const']], label=key)
    ax.axhline(y=0, color=colors[5])
    ax.set_xlim(pd.to_datetime('20150101'), pd.to_datetime('20191231'))
ax.legend()
plt.tight_layout()
plt.show()
# y_cds = df_cds.values
# y_zv = df_zv.values
# p_cds = y_cds.shape[1]
# p_zv = y_zv.shape[1]
# cds_ttm = df_cds_ttm.values
# zv_ttm = df_zv_ttm.values
#
# y = np.concatenate((y_cds, y_zv), axis=1)
# n, p = y.shape
#
# pd.DataFrame(y).plot(figsize=(20, 10), style='.', legend=False)
# plt.tight_layout()
# plt.show()
# y = y.reshape(n, p, 1) * HUNDRED
#
# cm = diverge_map(high=colors[2], low=colors[0])
# fig, ax = plt.subplots(figsize=(10,10))
# for i in range(len(df_zv_ttm.columns)):
#     col = df_zv_ttm.columns[i]
#     x = df_zv.index
#     y = df_zv_ttm.iloc[:, i].values.copy()
#     c = y.copy()
#     c[c> 1] += 3
#     ax.scatter(x, y, s=2, c=c, cmap=cm, label='_nolegend_',  vmin=0.5, vmax=30)
#     annotate = np.random.choice([True, False, False, False, False])
#     if annotate and i < 10:
#         idx = np.nanargmax(y)
#         ax.annotate(col, (x[idx], y[idx]))
# # ax.set_xlim(pd.to_datetime('20170101'), pd.to_datetime('20201231'))
# ax.set_ylabel(r'Time-To-Maturity $\tau_t$')
# plt.tight_layout()
# ax.set_title('Daily Bond/Z-Spread Maturities', size=25)
# plt.show()
#
# data_objects = [df_cds, df_cds_ttm, df_zv, df_zv_ttm, n_train, y, y_cds, y_zv, cds_ttm, zv_ttm, curve_tenors, curve_tenors_ec, maturity_buckets, variance_pillars_cds, variance_pillars_z, diffuse_init_dict]

# ## MODELS
# # model_base = DynamicCurveModels(y[:n_train])
# # model_base.specify_design_matrix(cds_maturities=cds_ttm[:n_train], z_maturities=zv_ttm[:n_train])
# # model_nn = DynamicCurveModels(y[:n_train])
# # model_nn.specify_design_matrix(cds_maturities=cds_ttm[:n_train], z_maturities=zv_ttm[:n_train], add_pw_nearest=True, pillars=curve_tenors, benchmark_pillar=effect_coded_tenor)
# # model_pb = DynamicCurveModels(y[:n_train])
# # model_pb.specify_design_matrix(cds_maturities=cds_ttm[:n_train], z_maturities=zv_ttm[:n_train], add_pw_buckets=True, buckets=maturity_buckets, benchmark_bucket=effect_coded_bucket)
# # model_pl = DynamicCurveModels(y[:n_train])
# # model_pl.specify_design_matrix(cds_maturities=cds_ttm[:n_train], z_maturities=zv_ttm[:n_train], add_pw_linear=True, pillars=curve_tenors,  benchmark_pillar=effect_coded_tenor)
# model_ns = DynamicCurveModels(y[:n_train])
# model_ns.specify_design_matrix(cds_maturities=cds_ttm[:n_train], z_maturities=zv_ttm[:n_train], add_ns2f=True)
# # model_pl_id = DynamicCurveModels(y[:n_train])
# # model_pl_id.specify_design_matrix(cds_maturities=cds_ttm[:n_train], z_maturities=zv_ttm[:n_train], add_pw_linear=True, add_pw_linear_ec=True, pillars=curve_tenors, pillars_ec=curve_tenors_ec, benchmark_pillar=effect_coded_tenor)
# # model_ns_id = DynamicCurveModels(y[:n_train])
# # model_ns_id.specify_design_matrix(cds_maturities=cds_ttm[:n_train], z_maturities=zv_ttm[:n_train], add_ns3f_ec=True)
#
# # MODELS W VARIANCE CURVES
# # model_pl_id_vc = DynamicCurveModels(y[:n_train])
# # model_pl_id_vc.specify_design_matrix(cds_maturities=cds_ttm[:n_train], z_maturities=zv_ttm[:n_train], add_pw_linear=True, add_pw_linear_ec=True,  pillars=curve_tenors, pillars_ec=curve_tenors_ec, benchmark_pillar=effect_coded_tenor)
# model_ns_id_vc = DynamicCurveModels(y[:n_train])
# model_ns_id_vc.specify_design_matrix(cds_maturities=cds_ttm[:n_train], z_maturities=zv_ttm[:n_train], add_ns3f_ec=True)
#
# ### GATHER ALL MODELS in DICT
# dict_models = dict()
# # dict_models['Base'] = model_base
# # dict_models['NN'] = model_nn
# # dict_models['PB'] = model_pb
# # dict_models['PL'] = model_pl
# dict_models['NS-VC'] = model_ns
# # dict_models['PL-ID'] = model_pl_id
# # dict_models['NS-ID'] = model_ns_id
# # dict_models['PL-ID-VC'] = model_pl_id_vc
# dict_models['NS-ID-VC'] = model_ns_id_vc
#
# ### FIT MODELS
# fitted_models_params = dict()
# for model_name in dict_models.keys():
#     print(model_name)
#     model = dict_models[model_name]
#     if 'VC' in model_name:
#         model.specify_maturity_dependent_measurement_noise(variance_pillars_cds=variance_pillars_cds,
#                                                            variance_pillars_z=variance_pillars_z)
#     # model.fit(diffuse=diffuse_init_dict[model_name])
#     if model_name in ['Base', 'NN', 'PB', 'PL', 'NS', 'NS-VC', 'PL-ID', 'PL-ID-VC']:
#         model.fit()
#     elif model_name in ['NS-ID',  'NS-ID-VC']:
#         m = 5
#         m_tmp = 4
#         size_H = p if not 'VC' in model_name else variance_pillars_cds.shape[0] + variance_pillars_z.shape[0]
#         inits = fitted_models_params['NS-VC'].x[:]
#         c_inits = np.concatenate((inits[:m_tmp], np.zeros(1)), axis=0)
#         T_inits = np.concatenate((inits[m_tmp:m_tmp * 2], np.array([inits[m_tmp:m_tmp * 2][1]])), axis=0)
#         Q_inits = np.concatenate((inits[m_tmp *2 :m_tmp * 3], np.array([inits[m_tmp*2:m_tmp * 3][1]])), axis=0)
#         H_inits = np.log(np.ones(size_H) * 10)
#         lmbda_inits = inits[-1] * np.ones(2)
#         inits = np.concatenate((c_inits, T_inits, Q_inits, H_inits, lmbda_inits), axis=0)
#         model.fit(mle_inits=inits * 0.98, diffuse=True)
#
#     elif model_name in ['PL-ID-VC']:
#         size_H = p if not 'VC' in model_name else variance_pillars_cds.shape[0] + variance_pillars_z.shape[0]
#         c_T_Q_inits = fitted_models_params['PL-ID'].x[:-p]
#         H_inits = np.log(np.ones(size_H) * 10)
#         inits = np.concatenate((c_T_Q_inits, H_inits,), axis=0)
#         model.fit(mle_inits=inits * 0.98, diffuse=True)
#
#     fitted_models_params[model_name] = model._mle._mle_optim_results
#
#     tenors = np.array([0.25, 0.5, 1, 3, 5, 7, 10, 20, 30]).reshape(9,1).T
#     columns = ['3M', '6M', '1Y', '3Y', '5Y', '7Y', '10Y', '20Y', '30Y']
#     ones = np.ones((n_train,1))
#     Z_cds, Z_zv, y_hat_cds, y_hat_zv, H_cds, H_zv = model.predict(ones*tenors, ones*tenors, state_type='updated')
#     basis_tmp = y_hat_cds - y_hat_zv
#     y_hat_cds_df = pd.DataFrame(y_hat_cds.reshape(n_train, 9), index=df_cds.index[:n_train], columns=columns)
#     y_hat_zv_df = pd.DataFrame(y_hat_zv.reshape(n_train, 9), index=df_cds.index[:n_train],columns=columns)
#     df_basis_model = -y_hat_cds_df + y_hat_zv_df
#     y_hat_cds_df.iloc[350:].plot(figsize=(20, 10)), plt.tight_layout(), plt.show()
#     y_hat_zv_df.iloc[350:].plot(figsize=(20,10)), plt.tight_layout(), plt.show()
#     df_basis_model.iloc[350:].plot(figsize=(20, 10)), plt.tight_layout(), plt.show()
#
#
# # with open(os.path.join(picklefolder, f'{firm_name}_data_objects.pkl'), 'wb') as f:
# #     pickle.dump(data_objects, f)
# #
# # with open(os.path.join(picklefolder, f'{firm_name}_fitted_models.pkl'), 'wb') as f:
# #     pickle.dump(fitted_models_params, f)
#
#
# tenors = np.array([0.25, 0.5, 1, 3, 5, 7, 10, 20, 30]).reshape(9,1).T
# ttm = np.linspace(0.25, 30, 100).reshape(100,1).T
# # columns = ['3M', '6M', '1Y', '3Y', '5Y', '7Y', '10Y', '20Y', '30Y']
# ones = np.ones((n_train,1))
# Z_cds, Z_zv, y_hat_cds, y_hat_zv, H_cds, H_zv = model.predict(ones*ttm, ones*ttm, state_type='updated')
# y_hat_cds_df = pd.DataFrame(y_hat_cds.reshape(n_train, 100), index=df_cds.index[:n_train])
# y_hat_zv_df = pd.DataFrame(y_hat_zv.reshape(n_train, 100), index=df_cds.index[:n_train])
# df_basis_model = -y_hat_cds_df + y_hat_zv_df
#
#
# for date in ['20190806', '20200326', '20210120', '20230920', ]:
#     fig, ax = plt.subplots(figsize=(20,10))
#     ax.axhline(y=0, color=colors[5], label='_nolegend_')
#     ax.axvline(x=0, color=colors[5], label='_nolegend_')
#     ax.scatter(df_cds_ttm.loc[date], df_cds.loc[date]*HUNDRED, label='CDS (True)')
#     ax.scatter(df_zv_ttm.loc[date], df_zv.loc[date]*HUNDRED, label='Z (True)')
#     ax.plot(ttm.flatten(), y_hat_cds_df.loc[date], label='CDS (Fit)')
#     ax.plot(ttm.flatten(), y_hat_zv_df.loc[date], label='Z (Fit)')
#     ax.fill_between(ttm.flatten(), df_basis_model.loc[date], label='Basis (Fit)', alpha=0.5)
#     ax.set_xlim(0, 30)
#     ax.set_title(f't={date}', size=30)
#     ax.set_xlabel('Maturity (years)')
#     ax.set_ylabel('bps')
#     ax.legend()
#     plt.tight_layout()
#     plt.show()