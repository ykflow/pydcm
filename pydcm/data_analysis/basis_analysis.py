import os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from models.dynamic_curve_models import DynamicCurveModels
from config.config import import_spread_args, add_variance_curves, curve_tenors
from config.config import effect_coded_tenor,  variance_pillars_cds, variance_pillars_z, cds_tenors, start, end
from config.config_utils import filter_on_dates, import_spread_data
from calculators.empirical_basis_calculator import EmpiricalBasisCalculator
from calculators.eonia_spread_calculator import RatesReader
from models.least_squares import OLS
from plotting_tools.set_plotting_theme import set_theme


### CONFIG
set_theme()
thisfolder = Path(os.path.dirname(os.path.realpath(__file__)))
basefolder = thisfolder.parent
datafolder = os.path.join(basefolder, 'data_storage')
picklefolder = os.path.join(basefolder, 'pickle_folder')
plotfolder = os.path.join(basefolder, 'plot_folder')

# firm_name = 'BNP Paribas'
firm_name = 'ING Groep NV'
# firm_name = 'JPMorgan Chase & Co'
df_cds, df_cds_ttm, df_zv, df_zv_ttm = import_spread_data(firm_name, *import_spread_args)

y_cds = df_cds.values
y_zv = df_zv.values
p_cds = y_cds.shape[1]
p_zv = y_zv.shape[1]
cds_ttm = df_cds_ttm.values
zv_ttm = df_zv_ttm.values

ebc = EmpiricalBasisCalculator(df_cds, df_cds_ttm, df_zv, df_zv_ttm)
df_empirical_basis = ebc.compute_basis(method='linear', maturities=np.array([1, 3, 5, 7, 9]),
                                       maturity_labels=['1Y', '3Y', '5Y', '7Y', '9Y'])
df_empirical_basis *= 100

y_cds = df_cds.values
y = np.concatenate((y_cds, y_zv), axis=1)
print(np.invert(np.isnan(y)).sum())
n, p = y.shape

pd.DataFrame(y).plot(figsize=(20, 10), style='.', legend=False)
plt.tight_layout()
plt.show()

y = y.reshape(n, p, 1) * 100
print(n, p)

add_pw_linear = False

### MODEL
model_ns_id_pl = DynamicCurveModels(y)
model_ns_id_pl.specify_design_matrix(cds_maturities=cds_ttm, z_maturities=zv_ttm, nelson_siegel=True,
                                     seperate_curves=False,
                                     idio_decay=False, add_pw_nearest=False, pillars=curve_tenors,
                                     benchmark_pillar=effect_coded_tenor)

models = [model_ns_id_pl]
if add_pw_linear:
    model_names = ['ns_id_pl']
    model_names_actual = 'NS+ID+PL'
else:
    model_names = ['ns_id']
    model_names_actual = 'NS+ID'


for model, model_name in zip(models, model_names):
    print(model_name)
    if add_variance_curves:
        model.specify_maturity_dependent_measurement_noise(variance_pillars_cds=variance_pillars_cds,
                                                           variance_pillars_z=variance_pillars_z)
    model.fit()


Z_cds, Z_zv, y_hat_cds, y_hat_zv, H_cds, H_zv = model.predict(cds_maturities=np.array([1, 3, 5, 7, 9]).reshape(1,5)*np.ones((n,1)), z_maturities=np.array([1, 3, 5, 7, 9]).reshape(1,5)*np.ones((n,1)))
df_basis_model = pd.DataFrame((y_hat_cds-y_hat_zv).reshape(n, 5), index=df_cds.index, columns=['1Y', '3Y', '5Y', '7Y', '9Y'])



fig, ax = plt.subplots(figsize=(20,10))
ax.axhline(y=0, color='black')
ax.plot(df_cds.index, model._a_t[:, 0], label=r'$f_c$')
ax.set_title(f'Common Level {firm_name}', size=30)
ax.legend()
plt.tight_layout()
plt.show()


df_empirical_basis = df_empirical_basis.reindex(df_basis_model.index)
fig, ax = plt.subplots(ncols=2, nrows=4, figsize=(20*1.5,10*1.5), sharex=True, sharey=True)
df_empirical_basis.plot(ax=ax[0,0], title=f'Empirical Basis {firm_name}', )
df_basis_model.plot(ax=ax[0,1], title=f'{model_names_actual[0]} Basis {firm_name}')
ax[0,0].legend(ncol=5)
ax[0,1].legend(ncol=5)
ax[0,0].set_title(f'Empirical Basis {firm_name}', size=30)
ax[0,1].set_title(f'{model_names_actual} Basis {firm_name}', size=30)
axs = ax.flatten()
i = 0
for col in df_basis_model.columns:
    df_empirical_basis[[col]].plot(ax=axs[i+2])
    df_basis_model[[col]].plot(ax=axs[i+2])
    axs[i+2].legend(['Empirical', 'Model'], prop={'size':20})
    axs[i+2].set_title(f"{col} Tenor Comparison", size=30)
    i += 1

df_empirical_basis.mean(axis=1).plot(ax=axs[-1])
df_basis_model.mean(axis=1).plot(ax=axs[-1])
pd.DataFrame(model._a_t[:, 1]*2, index=df_basis_model.index, columns=[r"Model's 2$b_t$"]).mean(axis=1).plot(ax=axs[-1])
axs[-1].legend(['Empirical', 'Model', r"Model's $2\times b_t$"], prop={'size':20})
axs[-1].set_title('Cross-Sectional Average Comparison', size=30)
plt.tight_layout()
plt.show()



#
#
#
# if add_pw_linear:
#     fig, ax = plt.subplots(figsize=(20,10))
#     pd.DataFrame(model._a_t[:, 4:].reshape(n,6), index=df_cds.index).plot(ax=ax)
#     # pd.DataFrame(-model._a_t[:, 4:].sum(axis=1), index=df_cds.index).plot(ax=ax)
#     ax.legend(['6M', '1Y', '3Y', '5Y', '7Y', '10Y'])
#     ax.set_title(f'{model_names_actual} Common Tenor Factors {firm_name}', size=30)
#     plt.tight_layout()
#     plt.show()
#
#
# def ns(lmbda, f1, f2, tau):
#     tmp0 = np.exp(-lmbda * tau)
#     tmp1 = (1 - tmp0) / (lmbda * tau)
#     return tmp1*f1 + (tmp1 - tmp0)*f2
#
# ns_terms_cds = ns(model._lmbda1, model._a_t[:, 2], model._a_t[:, 3], cds_tenors.T*np.ones((n,1)))
# ns_terms_zv = ns(model._lmbda2, model._a_t[:, 2], model._a_t[:, 3], cds_tenors.T*np.ones((n,1)))
# ns_term_cds = pd.DataFrame(ns_terms_cds, index=df_cds.index, columns=['6M', '1Y', '3Y', '5Y', '7Y', '10Y'])
# ns_term_zv = pd.DataFrame(ns_terms_zv, index=df_cds.index, columns=['6M', '1Y', '3Y', '5Y', '7Y', '10Y'])
#
# fig, ax = plt.subplots(ncols=3, figsize=(20*1.2,10), sharey=True)
# ax[0].axhline(y=0, color='black')
# ax[1].axhline(y=0, color='black')
# ax[2].axhline(y=0, color='black')
# ns_term_cds.plot(ax=ax[0])
# ns_term_zv.plot(ax=ax[1])
# (ns_term_cds-ns_term_zv).plot(ax=ax[2])
# ax[0].set_title(f'CDS {model_names_actual} Term-Structure', size=25)
# ax[1].set_title(f'Z-Spread {model_names_actual} Term-Structure', size=25)
# ax[2].set_title(f'Basis {model_names_actual} Term-Structure', size=25)
# ax[1].legend([])
# ax[2].legend([])
# plt.tight_layout()
# plt.show()
#
#
#
#
# HUDNRED = 100
# n_ttm = 100
# n_tenors = 6
# ttm = np.linspace(0.01, 30, n_ttm).reshape(n_ttm,1).T
# tenors = np.array([.5, 1, 3, 5, 7, 10]).reshape(n_tenors,1).T
# tenors_str = ['6M', '1Y', '3Y', '5Y', '7Y', '10Y']#, '15Y', '20Y', '30Y']
# eonia_spread_labels = [f'EONIA_SPREAD_{x}' for x in tenors_str]
#
# Z_cds, Z_zv, y_hat_cds, y_hat_zv, H_cds, H_zv = model.predict(cds_maturities=tenors*np.ones((n,1)), z_maturities=tenors*np.ones((n,1)))
# df_basis_model = pd.DataFrame((y_hat_cds-y_hat_zv).reshape(n, n_tenors), index=df_cds.index, columns=tenors_str)
# rates = pd.read_excel(os.path.join(datafolder, 'Rates/EURIBOR_EONIA.xlsx'))
# esc = EoniaSpreadCalculator(rates)
# df_curves_euribor6m, df_curves_eonia, df_eonia_spread = esc.compute_eonia_spread(maturities=tenors, labels=eonia_spread_labels)
# df_eonia_spread = filter_on_dates(df_eonia_spread, start, end) * HUDNRED * HUDNRED
#
# df_slope_eonia_spread = df_eonia_spread['EONIA_SPREAD_6M'] - df_eonia_spread['EONIA_SPREAD_10Y']
# df_curvature_eonia_spread = 2 * df_eonia_spread['EONIA_SPREAD_3Y'] - df_eonia_spread['EONIA_SPREAD_6M'] - df_eonia_spread['EONIA_SPREAD_10Y']
# level_eonia = pd.DataFrame(df_eonia_spread['EONIA_SPREAD_6M']
#                            + df_eonia_spread['EONIA_SPREAD_3Y']
#                            + df_eonia_spread['EONIA_SPREAD_10Y'])
#
# df_vix = pd.read_csv(os.path.join(datafolder, 'Volatility/VIX_History.csv'))[['DATE', 'CLOSE']]
# df_vix.rename(columns={'CLOSE':'VIX'}, inplace=True)
# df_vix['DATE'] = pd.to_datetime(df_vix['DATE'], format='%m/%d/%Y')
# df_vix.set_index('DATE', inplace=True)
#
# df_v2tx = pd.read_csv(os.path.join(datafolder, 'Volatility/V2TX_History.csv'), sep=';')[['Date', 'Indexvalue']]
# df_v2tx.rename(columns={'Indexvalue': 'V2TX'}, inplace=True)
# df_v2tx['Date'] = pd.to_datetime(df_v2tx['Date'], format='%d.%m.%Y')
# df_v2tx.set_index('Date', inplace=True)
#
# df_ted = pd.read_csv(os.path.join(datafolder, 'Rates/TEDRATE.csv'))
# df_ted.rename(columns={'TEDRATE': 'TED'}, inplace=True)
# df_ted['DATE'] = pd.to_datetime(df_ted['DATE'], format='%Y-%m-%d')
# df_ted.set_index('DATE', inplace=True)
# df_ted *= HUDNRED
#
#
# df_stocks = pd.DataFrame()
# for firm_name in [firm_name]:
#     df_tmp = pd.read_csv(os.path.join(datafolder, f'Stocks/{firm_name}.csv'))[['Date', 'Close']]
#     df_tmp.rename(columns={'Close': firm_name}, inplace=True)
#     df_tmp['Date'] = pd.to_datetime(df_tmp['Date'], format='%Y-%m-%d')
#     df_tmp.set_index('Date', inplace=True)
#     df_stocks = pd.concat([df_stocks, df_tmp], axis=1)
#
# df_stocks_returns = np.log(df_stocks).diff() * HUDNRED
# df_stocks_vol = df_stocks_returns ** 2
#
#
# basis_dict = dict()
# basis_dict[firm_name] = df_basis_model
#
# adj_r2_dict = dict()
# for firm_name in basis_dict.keys():
#     print(firm_name)
#     basis = basis_dict[firm_name]
#     years = basis.index.year.unique()
#     n = len(basis)
#     df_one = pd.DataFrame(np.ones(n), columns=['Const'], index=basis.index)
#
#     df_tenor_adj_r2 = pd.DataFrame()
#     for tenor in tenors_str:
#         print(tenor)
#
#         level_eonia.columns = [f'EONIA_SPREAD_{tenor}']
#         data = pd.concat([basis[[tenor]], df_one,
#                           df_vix,
#                           df_ted,
#                           df_stocks_returns[[firm_name]],
#                           df_stocks_vol[[firm_name]],
#                           df_slope_eonia_spread,
#                           df_curvature_eonia_spread,
#                           df_eonia_spread[[f'EONIA_SPREAD_{tenor}']] - level_eonia],
#                          axis=1).dropna()
#
#
#         adj_r2_years = []
#         for year in years:
#             data_tmp = data[data.index.year == year]
#             n, p = data_tmp.shape
#             y = data_tmp[tenor].values.reshape(n,1)
#             X = data_tmp.drop(columns=[tenor]).values.reshape(n,p-1)
#
#             model_ols = OLS(y, X)
#             model_ols.fit()
#             adj_r2_years.append(model_ols._adj_r2)
#
#         df_tenor_adj_r2 = pd.concat([df_tenor_adj_r2,
#                                      pd.DataFrame(np.array([adj_r2_years]), columns=years.values, index=[tenor])],
#                                     axis=0)
#
#     adj_r2_dict[firm_name] = df_tenor_adj_r2
#
#
# for key in adj_r2_dict.keys():
#     print(key)
#     print(adj_r2_dict[key].round(3))
#     print('\n')