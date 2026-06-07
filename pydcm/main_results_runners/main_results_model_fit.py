import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from plotting_tools.set_plotting_theme import set_theme, colors
from plotting_tools.set_plotting_theme import diverge_map
from models.dynamic_curve_models import DynamicCurveModels
from config.config import effect_coded_tenor
from config.config import effect_coded_bucket
from config.config import train_end
from calculators.empirical_basis_calculator import EmpiricalBasisCalculator
from calculators.cds_imm_maturity_calculator import ImmMaturityCalculator
from statistical_tests.model_confidence_set_test import ModelConfidenceSet
from config.config_utils import filter_on_dates
from scipy.interpolate import interp1d
from joblib import load


### CONFIG
set_theme()
thisfolder = Path(os.path.dirname(os.path.realpath(__file__)))
basefolder = thisfolder.parent
datafolder = os.path.join(basefolder, 'data_storage')
picklefolder = os.path.join(basefolder, 'pickle_folder')
plotfolder = os.path.join(basefolder, 'plot_folder')
tablefolder = os.path.join(basefolder, 'table_folder')
start = "2011"
end = "2022"
MONTHS = 12
HUNDRED = 100

firm_name = 'JPMorgan Chase & Co'
ticker ='JPM'

model_names = ['Base', 'NN', 'PB', 'PL', 'NS', 'PL-ID', 'NS-ID', 'PL-ID-VC', 'NS-ID-VC']
tenors = np.array([0.5, 1, 3, 5, 7, 9, 10, 15, 20, 25, 30]).reshape(11,1).T
tenors_str = ['6M', '1Y', '3Y', '5Y', '7Y', '9Y', '10Y', '15Y',  '20Y', '25Y', '30Y']
cds_tenors_str = ['6M', '1Y', '3Y', '5Y', '7Y', '10Y', '15Y',  '20Y', '30Y']
tenors_to_compare = [1, 3, 5, 7, 9, 10, 15, 20, 25]
tenors_to_compare_str = ['1Y', '3Y', '5Y', '7Y', '9Y', '20Y', '25Y']
tenors_to_plot = [1, 3, 5, 10, 15, 30]
tenors_to_plot_str = ['1Y', '3Y', '5Y', '10Y', '15Y', '30Y']
bins = [0.5, 1, 3, 5, 7, 10, 20, 31]
bin_intervals = pd.DataFrame(pd.cut(bins, bins=bins)).iloc[1:, ].values.flatten().tolist()
n_ttm = 100
ttm = np.linspace(0.01, 30, n_ttm).reshape(n_ttm,1).T


def truncate(x, decimals=3):
    return np.floor(x * 10 ** decimals) / 10 ** decimals

## MODELS
models_dict = dict()
model_predicted_curve_tenors_dict = dict()
model_updated_curve_tenors_dict = dict()
model_updated_curve_dict = dict()
data_objects = load(os.path.join(picklefolder, f'{firm_name}_data_objects.pkl'))
df_cds, df_cds_ttm, df_zv, df_zv_ttm, n_train, y, y_cds, y_zv, cds_ttm, zv_ttm, curve_tenors, curve_tenors_ec, maturity_buckets, variance_pillars_cds, variance_pillars_z, diffuse_init_dict = data_objects
time_line = df_cds.index
n, p, _ = y.shape
ones = np.ones((n,1))
ebc = EmpiricalBasisCalculator(df_cds, df_cds_ttm, df_zv, df_zv_ttm)
df_empirical_basis = ebc.compute_basis(method='linear', maturities=tenors.flatten(),
                                       maturity_labels=tenors_str)
df_empirical_basis *= HUNDRED
df_empirical_basis = df_empirical_basis.reindex(time_line)

## MODELS
model_base = DynamicCurveModels(y)
model_base.specify_design_matrix(cds_maturities=cds_ttm, z_maturities=zv_ttm)
model_nn = DynamicCurveModels(y)
model_nn.specify_design_matrix(cds_maturities=cds_ttm, z_maturities=zv_ttm, add_pw_nearest=True,
                               pillars=curve_tenors, benchmark_pillar=effect_coded_tenor)
model_pb = DynamicCurveModels(y)
model_pb.specify_design_matrix(cds_maturities=cds_ttm, z_maturities=zv_ttm, add_pw_buckets=True,
                               buckets=maturity_buckets, benchmark_bucket=effect_coded_bucket)
model_pl = DynamicCurveModels(y)
model_pl.specify_design_matrix(cds_maturities=cds_ttm, z_maturities=zv_ttm, add_pw_linear=True,
                               pillars=curve_tenors, benchmark_pillar=effect_coded_tenor)
model_ns2f = DynamicCurveModels(y)
model_ns2f.specify_design_matrix(cds_maturities=cds_ttm, z_maturities=zv_ttm, add_ns2f=True)
model_pl_id = DynamicCurveModels(y)
model_pl_id.specify_design_matrix(cds_maturities=cds_ttm, z_maturities=zv_ttm,
                                  add_pw_linear=True, add_pw_linear_ec=True,
                                  pillars=curve_tenors, pillars_ec=curve_tenors_ec,
                                  benchmark_pillar=effect_coded_tenor)
model_ns3f = DynamicCurveModels(y)
model_ns3f.specify_design_matrix(cds_maturities=cds_ttm, z_maturities=zv_ttm, add_ns3f_ec=True)
## MODELS W VARIANCE CURVES
model_pl_id_vc = DynamicCurveModels(y)
model_pl_id_vc.specify_design_matrix(cds_maturities=cds_ttm, z_maturities=zv_ttm,
                                     add_pw_linear=True, add_pw_linear_ec=True,
                                     pillars=curve_tenors, pillars_ec=curve_tenors_ec,
                                     benchmark_pillar=effect_coded_tenor)
model_ns3f_id_vc = DynamicCurveModels(y)
model_ns3f_id_vc.specify_design_matrix(cds_maturities=cds_ttm, z_maturities=zv_ttm,
                                       add_ns3f_ec=True)

models_list = [model_base, model_nn, model_pb, model_pl, model_ns2f, model_pl_id, model_ns3f, model_pl_id_vc, model_ns3f_id_vc]
for model, model_name in zip(models_list, model_names):
    print(firm_name, model_name)
    if 'VC' in model_name:
        model.specify_maturity_dependent_measurement_noise(variance_pillars_cds=variance_pillars_cds, variance_pillars_z=variance_pillars_z)

    mle_optim_results = load(os.path.join(picklefolder, f'{firm_name}_fitted_models.pkl'))[model_name]
    model.overwrite_mle(mle_optim_results)
    model.run_filter()
    model_predicted_curve_tenors_dict[model_name] = model.predict(ones*tenors, ones*tenors, state_type='forecast')
    model_updated_curve_tenors_dict[model_name] = model.predict(ones*tenors, ones*tenors, state_type='updated')
    model_updated_curve_dict[model_name] = model.predict(ones*ttm, ones*ttm, state_type='updated')
    models_dict[model_name] = model


df_train_test_stats = pd.DataFrame()
df_stats = pd.DataFrame()
for model_name in model_names:
    model = models_dict[model_name]
    n_fctrs = model._m
    n_params = model._mle._mle_optim_results.x.shape[0]
    train_ll = model._LL[:n_train].sum()
    train_aic = 2*n_params - 2*train_ll
    train_mae_cds = np.nanmean(np.abs(model._v[:n_train, :9]))
    test_mae_cds = np.nanmean(np.abs(model._v[n_train:, :9]))
    train_mae_z = np.nanmean(np.abs(model._v[:n_train, 9:]))
    test_mae_z = np.nanmean(np.abs(model._v[n_train:, 9:]))
    df_stats = pd.concat([df_stats, pd.DataFrame(np.array([n_fctrs, n_params, train_ll, train_aic, train_mae_cds, train_mae_z, test_mae_cds, test_mae_z]),
                                                 columns=[model_name], index=['#Factors', '#Params', 'Train LL', 'Train AIC', 'Train MAE CDS', 'Train MAE Z', 'Test MAE CDS', 'Test MAE Z'])], axis=1)
list_to_int = ['#Factors', '#Params', 'Train LL', 'Train AIC']
df_train_test_stats = pd.concat([df_train_test_stats, df_stats], axis=0).round(3)
df_train_test_stats.loc[list_to_int] = df_train_test_stats.loc[list_to_int].astype(int)
df_stats['Firm'] = ticker
df_train_test_stats.to_latex(os.path.join(tablefolder, 'train_test_stats.tex'))




dict_losses = dict()
dict_accuracy_train = dict()
dict_accuracy_test = dict()
for key in ['cds', 'z', 'basis']:
    dict_accuracy_train[key] = pd.DataFrame()
    dict_accuracy_test[key] = pd.DataFrame()

for model_name in model_names:
    model = models_dict[model_name]

    Z_cds, Z_zv, y_hat_cds, y_hat_zv, H_cds, H_zv = model_predicted_curve_tenors_dict[model_name]
    n, p, _ = y_hat_cds.shape
    basis_tmp = y_hat_cds - y_hat_zv
    df_basis_model = pd.DataFrame((y_hat_cds - y_hat_zv).reshape(n, p), index=time_line, columns=tenors_str)[tenors_to_compare_str]

    df_empirical_error_cds = pd.DataFrame(model._v[:, :9, 0], columns=cds_tenors_str).abs()
    df_empirical_error_zv = pd.DataFrame()
    n, p_zv = df_zv_ttm.shape
    for t in range(n):
        ttm_t = df_zv_ttm.iloc[t].values.reshape(p_zv, 1)
        v_zv_t = model._v[t, 9:].reshape(p_zv, 1)
        tmp = pd.DataFrame(np.concatenate((ttm_t, np.abs(v_zv_t)), axis=1), columns=['TTM', 'Error'])
        tmp['Range'] = pd.cut(tmp['TTM'], bins=bins)
        tmp = tmp.dropna().drop(columns='TTM').groupby(by='Range').mean().T
        tmp.index = [df_zv.index[t]]
        df_empirical_error_zv = pd.concat([df_empirical_error_zv, tmp], axis=0)

    df_empirical_error_basis = (df_empirical_basis - df_basis_model).abs()
    df_empirical_error_basis = df_empirical_error_basis[tenors_to_compare_str]

    df_empirical_error_cds['Average'] = df_empirical_error_cds.mean(axis=1)
    df_empirical_error_zv['Average'] = df_empirical_error_zv.mean(axis=1)
    df_empirical_error_basis['Average'] = df_empirical_error_basis.mean(axis=1)

    list_df_curve_errors = [df_empirical_error_cds, df_empirical_error_zv, df_empirical_error_basis]
    keys = ['cds', 'z', 'basis']
    i = 0
    dict_losses_tmp = dict()
    for df in list_df_curve_errors:
        mae_tmp_train = pd.DataFrame(df.iloc[:n_train].mean()).T
        mae_tmp_test = pd.DataFrame(df.iloc[n_train:].mean()).T
        mae_tmp_train.index = [f"{model_name}"]
        mae_tmp_test.index = [f"{model_name}"]
        dict_accuracy_train[keys[i]] = pd.concat([dict_accuracy_train[keys[i]],  mae_tmp_train], axis=0)
        dict_accuracy_test[keys[i]] = pd.concat([dict_accuracy_test[keys[i]], mae_tmp_test], axis=0)
        dict_losses_tmp[keys[i]] = df.copy()
        i+=1
    dict_losses[f"{model_name}"] = dict_losses_tmp


dict_losses_by_curve = dict()
for curve_key, tenor_type in zip(['cds', 'z', 'basis'], [cds_tenors_str+['Average'], bin_intervals+['Average'], tenors_to_compare_str+['Average']]):
    df_losses = pd.DataFrame()
    dict_losses_by_tenor = dict()
    for tenor in tenor_type:
        for model_name in model_names:
            df_losses = pd.concat([df_losses, pd.DataFrame(dict_losses[model_name][curve_key][tenor].values, columns=[model_name])], axis=1)
            if curve_key == 'z':
                try:
                    tenor = [f'[{i.left}-{i.right})' for i in tenor.tolist()]
                    tenor = tenor[0]
                    print(tenor)
                except:
                    pass
        dict_losses_by_tenor[tenor] = df_losses
        df_losses = pd.DataFrame()
    dict_losses_by_curve[curve_key] = dict_losses_by_tenor


dict_mcs_tables = dict()
alpha, w, B = 0.05, 21, 1000
for curve_key in dict_losses_by_curve.keys():
    dict_losses = dict_losses_by_curve[curve_key]
    df_mcs_pvalue_train = pd.DataFrame(columns=dict_losses.keys(), index=model_names)
    df_mcs_included_train = pd.DataFrame(columns=dict_losses.keys(), index=model_names)
    df_mcs_pvalue_test = pd.DataFrame(columns=dict_losses.keys(), index=model_names)
    df_mcs_included_test = pd.DataFrame(columns=dict_losses.keys(), index=model_names)

    for tau in dict_losses.keys():
        try:
            mcs = ModelConfidenceSet(dict_losses[tau].iloc[:n_train].dropna(), alpha=alpha, w=w, B=B)
            mcs.run()
            for included in mcs.included:
                df_mcs_included_train.loc[included, tau] = '$^{\star}$'
            df_mcs_pvalue_train.loc[:, tau] = r"\tiny{[" + mcs.pvalues.loc[model_names].apply(lambda x: truncate(x)).astype(str) + ']}'
        except:
            pass

    for tau in dict_losses.keys():
        try:
            mcs = ModelConfidenceSet(dict_losses[tau].iloc[n_train:].dropna(), alpha=alpha, w=w, B=B)
            mcs.run()
            for included in mcs.included:
                df_mcs_included_test.loc[included, tau] = '$^{\star}$'
            df_mcs_pvalue_test.loc[:, tau] = r"\tiny{[" + mcs.pvalues.loc[model_names].apply(lambda x: truncate(x)).astype(str) + ']}'
        except:
            pass


    df_mcs_included_train.fillna('$^{}$', inplace=True)
    df_mcs_included_test.fillna('$^{}$', inplace=True)
    df_accuracy_train = dict_accuracy_train[curve_key].round(3).astype(str) + df_mcs_included_train
    df_accuracy_test = dict_accuracy_test[curve_key].round(3).astype(str) + df_mcs_included_test
    df_accuracy_train = pd.concat([df_accuracy_train, df_mcs_pvalue_train], axis=0).loc[model_names]
    df_accuracy_test = pd.concat([df_accuracy_test, df_mcs_pvalue_test], axis=0).loc[model_names]
    df_mcs_mae = pd.concat([df_accuracy_train,df_accuracy_test],axis=0)
    df_mcs_mae.to_latex(os.path.join(tablefolder, f'mcs_mae_{curve_key}.tex'))



fig, ax = plt.subplots(figsize=(20,10), ncols=2, nrows=3, sharex=True, sharey='row')
axs = ax.flatten()
for ax_ in axs: ax_.axhline(y=0, label='_nolegend_', color=colors[5], linewidth=1)
cm = diverge_map(high=colors[2], low=colors[0])
tenor_tmp = [1/2, 1, 3, 7, 15, 25]
color_mapping = np.array(tenor_tmp).copy().astype(float)
color_mapping[1:] +=3
color_mapping /= 33
tenors_to_plot_tmp = ['1Y', '3Y', '5Y',  '7Y', '9Y', '20Y', ]
i = 0
for model_name in ['PL-ID', 'NS-ID-VC']:
    Z_cds, Z_zv, y_hat_cds, y_hat_zv, H_cds, H_zv = model_predicted_curve_tenors_dict[model_name]
    n, p, _ = y_hat_cds.shape
    basis_tmp = y_hat_cds - y_hat_zv
    df_y_hat = pd.DataFrame(y_hat_cds.reshape(n, p), index=time_line, columns=tenors_str)[tenors_to_plot_tmp]
    df_z_hat = pd.DataFrame(y_hat_zv.reshape(n, p), index=time_line, columns=tenors_str)[tenors_to_plot_tmp]
    df_basis_hat = df_y_hat - df_z_hat
    j = 0
    for  tau in  tenors_to_plot_tmp:
        ax[0, i].plot(df_y_hat[tau].iloc[50:], linewidth=1.5, color=cm(color_mapping[j]))
        ax[1, i].plot(df_z_hat[tau].iloc[50:], linewidth=1.5, color=cm(color_mapping[j]))
        ax[2, i].plot(df_basis_hat[tau].iloc[50:], linewidth=1.5, color=cm(color_mapping[j]))
        j+=1
    ax[2, i].set_xlim(df_y_hat.index.min(), df_y_hat.index.max())

    ax[0, i].set_title(f'{model_name} CDS Spreads', size=25)
    ax[1, i].set_title(f'{model_name} Z-Spreads', size=25)
    ax[2, i].set_title(f'{model_name} CDS-Bond Basis', size=25)

    ax[0, i].set_ylim()
    ax[1, i].set_title(f'{model_name} Z-Spreads', size=25)
    ax[2, i].set_title(f'{model_name} CDS-Bond Basis', size=25)

    i += 1
ax[0, 0].legend(tenors_to_plot_tmp, ncol=3, prop={'size':14})
plt.tight_layout()
plt.show()


burn_in = 10
tenor_colors = np.array(tenors_to_plot).copy().astype(float)
tenor_colors[1:] += 3.
tenor_colors /= 33.
model_labels = ['PL-ID',  'PL-ID-VC', 'NS-ID', 'NS-ID-VC']
cm = diverge_map(high=colors[2], low=colors[0])
fig, ax = plt.subplots(nrows=3, ncols=4, figsize=(20 * 1.75, 10 * 1.75), sharex=True, sharey='row')
axs = ax.flatten()
for ax_ in axs:
    ax_.axhline(y=0, color=colors[5], label='_nolegend_')
    ax_.axvline(x=pd.Timestamp(train_end), color=colors[5], linestyle='dotted', label='_nolegend_')

col = 0
for model_name in ['PL-ID',  'PL-ID-VC', 'NS-ID', 'NS-ID-VC']:
    model = models_dict[model_name]

    Z_cds, Z_zv, y_hat_cds, y_hat_zv, H_cds, H_zv = model_predicted_curve_tenors_dict[model_name]
    n, p, _ = y_hat_cds.shape
    basis_tmp = y_hat_cds - y_hat_zv
    y_hat_cds_df = pd.DataFrame(y_hat_cds.reshape(n, p), index=time_line, columns=tenors_str)[tenors_to_plot_str]
    y_hat_zv_df = pd.DataFrame(y_hat_zv.reshape(n, p), index=time_line, columns=tenors_str)[tenors_to_plot_str]
    df_basis_model = y_hat_cds_df - y_hat_zv_df

    for j in range(len(tenors_to_plot)):
        ax[0, col].plot(time_line[burn_in:], y_hat_cds_df.values[burn_in:, j], color=cm(tenor_colors[j]), linewidth=1.5)
        ax[1, col].plot(time_line[burn_in:], y_hat_zv_df.values[burn_in:, j], color=cm(tenor_colors[j]), linewidth=1.5)
        ax[2, col].plot(time_line[burn_in:], df_basis_model.values[burn_in:, j], color=cm(tenor_colors[j]), linewidth=1.5)
    ax[2, col].set_xlim(time_line.min(), time_line.max())

    ax[0, col].set_title(model_labels[col] + ': CDS Spreads', size=25)
    ax[1, col].set_title(model_labels[col] + ': Z-Spreads', size=25)
    ax[2, col].set_title(model_labels[col] + ': CDS-Bond Basis', size=25)
    col += 1

for i in [0, 4, 8]:
    axs[i].set_ylabel('bps')

axs[0].text(pd.Timestamp('2020-09'), 150, 'In', horizontalalignment='center', size=25)
axs[0].text(pd.Timestamp('2021-06'), 150, 'Out', horizontalalignment='center', size=25)
ax[0,0].legend(tenors_to_plot_str, ncol=3, loc='upper center', prop={'size': 20})
plt.tight_layout()
plt.show()
# plt.savefig(os.path.join(plotfolder, 'fig_9.pdf'), bbox_inches='tight')





date = "20161103"
# date = '20120309'
data_objects = load(os.path.join(picklefolder, f'{firm_name}_data_objects.pkl'))
df_cds, df_cds_ttm, df_zv, df_zv_ttm, n_train, y, y_cds, y_zv, cds_ttm, zv_ttm, curve_tenors, curve_tenors_ec, maturity_buckets, variance_pillars_cds, variance_pillars_z, diffuse_init_dict = data_objects
time_line = df_cds.index

fig, ax = plt.subplots(ncols=3, nrows=3, figsize=(20*1.25, 10*1.25), sharex=True, sharey=True)
axs = ax.flatten()
p_cds = df_cds.shape[1]
p_bzs = df_zv.shape[1]
p = p_cds + p_bzs
skip = 2
i = 0

for model_name in models_dict.keys():
    Z_cds, Z_zv, y_hat_cds, y_hat_zv, H_cds, H_zv = model_updated_curve_dict[model_name]
    Sigma_cds = np.zeros((n, n_ttm, n_ttm))
    Sigma_zv = np.zeros((n, n_ttm, n_ttm))
    Sigma_basis = np.zeros((n, n_ttm, n_ttm))
    for t in range(Sigma_cds.shape[0]):
        Z_basis = Z_cds[t] - Z_zv[t]
        Sigma_cds[t] = Z_cds[t] @ models_dict[model_name]._P_t[t] @ Z_cds[t].T  # no measuremnt uncrtainty since we look at nowcasted estimates
        Sigma_zv[t] = Z_zv[t] @ models_dict[model_name]._P_t[t] @ Z_zv[t].T
        Sigma_basis[t] = Z_basis @ models_dict[model_name]._P_t[t] @ Z_basis.T

    basis = y_hat_cds - y_hat_zv
    n, p, _ = y_hat_cds.shape
    cds_hat_df = pd.DataFrame(y_hat_cds.reshape(n,p), index=time_line)
    zv_hat_df = pd.DataFrame(y_hat_zv.reshape(n,p), index=time_line)
    basis_df = pd.DataFrame(basis.reshape(n,p), index=time_line)

    t = np.argwhere(time_line == date).flatten()[0]
    cds_spreads = df_cds[df_cds.index == date].values.reshape(p_cds, 1)
    cds_spreads_ttm = df_cds_ttm[df_cds_ttm.index == date].values.reshape(p_cds, 1).T  # SHAPE == N X P
    z_spreads = df_zv[df_zv.index == date].values.reshape(p_bzs, 1)
    z_spreads_ttm = df_zv_ttm[df_zv_ttm.index == date].values.reshape(p_bzs, 1).T
    loc = np.invert(np.isnan(z_spreads)).flatten()
    z_spreads = z_spreads[loc]
    z_spreads_ttm = z_spreads_ttm[:, loc]

    basis = df_empirical_basis.loc[date, tenors_to_compare_str].values.reshape(7, 1)
    loc = np.invert(np.isnan(basis)).flatten()
    basis_ttm = np.array([1, 3, 5, 7, 9, 20, 25]).reshape(7,1)[loc]
    basis = basis[loc]

    y = np.concatenate((cds_spreads, z_spreads), axis=0)
    px = y.shape[0]
    y = y.reshape(1, px, 1)  # SHAPE == N X P X 1
    axs[i].scatter(cds_spreads_ttm, cds_spreads * HUNDRED, color=colors[0])
    axs[i].scatter(z_spreads_ttm, z_spreads * HUNDRED, color=colors[-2])
    axs[i].scatter(basis_ttm, basis, marker="*", s=90, color=colors[2])

    axs[i].axhline(y=0, color='lightgray', label='_nolegend_')
    axs[i].axvline(x=0, color='lightgray', label='_nolegend_')
    axs[i].set_title(model_name, size=25)

    axs[i].plot(ttm.flatten()[skip:], cds_hat_df.loc[date].values[skip:], color=colors[0], linewidth=2)
    axs[i].plot(ttm.flatten()[skip:], zv_hat_df.loc[date].values[skip:], color=colors[-2], linewidth=2)
    axs[i].plot(ttm.flatten()[skip:], basis_df.loc[date].values[skip:], color=colors[2], linewidth=2)
    axs[i].fill_between(ttm.flatten()[skip:],
                        cds_hat_df.loc[date].values[skip:] - 3 * np.diag(Sigma_cds[t])[skip:] ** .5,
                        cds_hat_df.loc[date].values[skip:] + 3 * np.diag(Sigma_cds[t])[skip:] ** .5, color=colors[0],
                        alpha=0.5, label='_nolegend_')
    axs[i].fill_between(ttm.flatten()[skip:], zv_hat_df.loc[date].values[skip:] - 3 * np.diag(Sigma_zv[t])[skip:] ** .5,
                        zv_hat_df.loc[date].values[skip:] + 3 * np.diag(Sigma_zv[t])[skip:] ** .5, color=colors[-2],
                        alpha=0.5, label='_nolegend_')

    # axs[i].fill_between(ttm.flatten()[skip:], basis_df.loc[date].values[skip:], color=colors[2],
    #                     label=f'Basis', hatch='x', facecolor="none", edgecolor=colors[2], linewidth=1.5, alpha=0.3)

    axs[i].fill_between(ttm.flatten()[skip:],
                        basis_df.loc[date].values[skip:] - 3 * np.diag(Sigma_basis[t])[skip:] ** .5,
                        basis_df.loc[date].values[skip:] + 3 * np.diag(Sigma_basis[t])[skip:] ** .5, color=colors[2],
                        alpha=0.5, label='_nolegend_')
    axs[i].set_xlim(0., 31)
    i += 1

for i in [0, 3, 6]: axs[i].set_ylabel('bps')
fig.legend(labels=['CDS Spread (True)', 'Z-Spread (True)', 'Basis (True)', 'CDS Spread (Fitted)', 'Z-Spread (Fitted)', 'Basis (Fitted)'],
            ncol=6,  loc='lower center', bbox_to_anchor=(0.5,-0.05), bbox_transform=fig.transFigure,prop={'size':20})

for i in [6, 7, 8]:
    axs[i].set_xlabel(r'Maturity $\tau$ (in years)')
plt.tight_layout()
plt.show()
# plt.savefig(os.path.join(plotfolder, 'fig_9.pdf'), bbox_inches='tight')




for model_name in ['PL-ID-VC', 'NS-ID-VC']:
    days = ["20110418", "20120309",  '20131227', "20140930", "20151224",  "20160714", "20170405", #"20180828",
            '20200330', '20210803']
    data_objects = load(os.path.join(picklefolder, f'{firm_name}_data_objects.pkl'))
    df_cds, df_cds_ttm, df_zv, df_zv_ttm, n_train, y, y_cds, y_zv, cds_ttm, zv_ttm, curve_tenors, curve_tenors_ec, maturity_buckets, variance_pillars_cds, variance_pillars_z, diffuse_init_dict = data_objects
    time_line = df_cds.index
    Z_cds, Z_zv, y_hat_cds, y_hat_zv, H_cds, H_zv = model_updated_curve_dict[model_name]
    Sigma_cds = np.empty_like(H_cds)
    Sigma_zv = np.empty_like(H_zv)
    Sigma_basis = np.empty_like(H_zv)
    for t in range(Sigma_cds.shape[0]):
        Z_basis = Z_cds[t] - Z_zv[t]
        Sigma_cds[t] = Z_cds[t] @ models_dict[model_name]._P_t[t] @ Z_cds[t].T  # no measuremnt uncrtainty since we look at nowcasted estimates
        Sigma_zv[t] = Z_zv[t] @ models_dict[model_name]._P_t[t] @ Z_zv[t].T
        Sigma_basis[t] = Z_basis @ models_dict[model_name]._P_t[t] @ Z_basis.T

    basis = y_hat_cds - y_hat_zv
    n, p, _ = y_hat_cds.shape
    cds_hat_df = pd.DataFrame(y_hat_cds.reshape(n,p), index=time_line)
    zv_hat_df = pd.DataFrame(y_hat_zv.reshape(n,p), index=time_line)
    basis_df = pd.DataFrame(basis.reshape(n,p), index=time_line)

    ### EXTRACT CROSS_SECTION
    fig, ax = plt.subplots(ncols=3, nrows=3, figsize=(20*1.25, 10*1.25), sharex=True, sharey=False)
    axs = ax.flatten()
    p_cds = df_cds.shape[1]
    p_bzs = df_zv.shape[1]
    p = p_cds + p_bzs
    skip = 2
    i = 0
    for date in days:
        print(date)
        t = np.argwhere(time_line == date).flatten()[0]
        cds_spreads = df_cds[df_cds.index == date].values.reshape(p_cds, 1)
        cds_spreads_ttm = df_cds_ttm[df_cds_ttm.index == date].values.reshape(p_cds, 1).T  # SHAPE == N X P
        z_spreads = df_zv[df_zv.index == date].values.reshape(p_bzs, 1)
        z_spreads_ttm = df_zv_ttm[df_zv_ttm.index == date].values.reshape(p_bzs, 1).T
        loc = np.invert(np.isnan(z_spreads)).flatten()
        z_spreads = z_spreads[loc]
        z_spreads_ttm = z_spreads_ttm[:, loc]
        y = np.concatenate((cds_spreads, z_spreads), axis=0)
        px = y.shape[0]
        y = y.reshape(1, px, 1)  # SHAPE == N X P X 1

        basis = df_empirical_basis.loc[date, tenors_to_compare_str].values.reshape(7, 1)
        loc = np.invert(np.isnan(basis)).flatten()
        basis_ttm = np.array([1, 3, 5, 7, 9, 20, 25]).reshape(7, 1)[loc]
        basis = basis[loc]

        axs[i].scatter(cds_spreads_ttm, cds_spreads * HUNDRED, color=colors[0])
        axs[i].scatter(z_spreads_ttm, z_spreads * HUNDRED, color=colors[-2])
        axs[i].scatter(basis_ttm, basis, marker="*", s=90, color=colors[2])
        axs[i].axhline(y=0, color='lightgray', label='_nolegend_')
        axs[i].axvline(x=0, color='lightgray', label='_nolegend_')
        axs[i].set_title(r'$t=$' + str(pd.to_datetime(date).strftime('%Y-%m-%d')), size=25)
        axs[i].plot(ttm.flatten()[skip:], cds_hat_df.loc[date].values[skip:], color=colors[0], linewidth=2)
        axs[i].plot(ttm.flatten()[skip:], zv_hat_df.loc[date].values[skip:], color=colors[-2], linewidth=2)
        axs[i].plot(ttm.flatten()[skip:], basis_df.loc[date].values[skip:], color=colors[2], linewidth=2)


        axs[i].fill_between(ttm.flatten()[skip:],
                            cds_hat_df.loc[date].values[skip:] - 3 * np.diag(Sigma_cds[t])[skip:] ** .5,
                            cds_hat_df.loc[date].values[skip:] + 3 * np.diag(Sigma_cds[t])[skip:] ** .5,
                            color=colors[0],
                            alpha=0.5, label='_nolegend_')
        axs[i].fill_between(ttm.flatten()[skip:],
                            zv_hat_df.loc[date].values[skip:] - 3 * np.diag(Sigma_zv[t])[skip:] ** .5,
                            zv_hat_df.loc[date].values[skip:] + 3 * np.diag(Sigma_zv[t])[skip:] ** .5, color=colors[-2],
                            alpha=0.5, label='_nolegend_')

        # axs[i].fill_between(ttm.flatten()[skip:], basis_df.loc[date].values[skip:], color=colors[2],
        #                     label=f'Basis', hatch='x', facecolor="none", edgecolor=colors[2], linewidth=1.5, alpha=0.3)
        axs[i].fill_between(ttm.flatten()[skip:],
                            basis_df.loc[date].values[skip:] - 3 * np.diag(Sigma_basis[t])[skip:] ** .5,
                            basis_df.loc[date].values[skip:] + 3 * np.diag(Sigma_basis[t])[skip:] ** .5, color=colors[2],
                            alpha=0.5, label='_nolegend_')
        axs[i].set_xlim(0., 31)
        i += 1

    for i in [0, 3, 6]: axs[i].set_ylabel('bps')
    fig.legend(labels=['CDS Spread (True)', 'Z-Spread (True)', 'Basis (True)', 'CDS Spread (Fitted)', 'Z-Spread (Fitted)', 'Basis (Fitted)'],
                ncol=6,  loc='lower center', bbox_to_anchor=(0.5,-0.05), bbox_transform=fig.transFigure,  prop={'size':20})
    for i in [6, 7, 8]:
        axs[i].set_xlabel(r'Maturity $\tau$ (in years)')
    plt.tight_layout()
    plt.show()
    # plt.savefig(os.path.join(plotfolder, f'fig_10_{model_name}.pdf'), bbox_inches='tight')


### IMPORT CDS AND Z-SPREAD INDEX DATA
itraxx_name = 'iTraxx Eur Sr Finls'
# itraxx_name = 'CDXNAIG'
iboxx_name = 'iBoxx € Financials A'
cols_to_drop=[#'iBoxx € Financials',
              'iBoxx € Financials A 10+']
itraxx = filter_on_dates(pd.read_csv(os.path.join(datafolder, 'iTraxx', f'{itraxx_name}.csv'), sep=';')[['Date', '5Y', '10Y']], start, end).ffill().bfill()
imm = ImmMaturityCalculator(itraxx.index, tenors=np.array([5, 10]).reshape(2, 1))
itraxx_ttm = imm.compute_time_to_maturity(colnames=itraxx.columns).ffill().bfill()
iboxx = filter_on_dates(pd.read_csv(os.path.join(datafolder, 'iBoxx', f'{iboxx_name}_ZSpreads.csv'), sep=';'), start, end).drop(columns=cols_to_drop).ffill().bfill()
iboxx_ttm = filter_on_dates(pd.read_csv(os.path.join(datafolder, 'iBoxx', f'{iboxx_name}_MaturityYears.csv'), sep=';'), start, end).drop(columns=cols_to_drop).ffill().bfill()

## MAKE EQUAL SIZE
time_line = itraxx.index
iboxx = iboxx[iboxx.index.isin(time_line)].ffill().bfill()
iboxx_ttm = iboxx_ttm[iboxx_ttm.index.isin(time_line)].ffill().bfill()
iboxx = iboxx.reindex(time_line).ffill().bfill()
iboxx_ttm = iboxx_ttm.reindex(time_line).ffill().bfill()

### INTERPOLATE CDS AND Z-SPREAD INDEX DATA
interp_itraxx = pd.DataFrame(index=time_line, columns=['3Y', '5Y', '7Y', '10Y'])
interp_iboxx = pd.DataFrame(index=time_line, columns=['3Y', '5Y', '7Y', '10Y'])
for date in time_line:
    itraxx_tmp, itraxx_ttm_tmp = itraxx[itraxx.index == date].values, itraxx_ttm[itraxx_ttm.index == date].values
    iboxx_tmp, iboxx_ttm_tmp = iboxx[iboxx.index == date].values, iboxx_ttm[iboxx_ttm.index == date].values

    model_itraxx = interp1d(itraxx_ttm_tmp.flatten(), itraxx_tmp.flatten(), fill_value='extrapolate')
    model_iboxx = interp1d(iboxx_ttm_tmp.flatten(), iboxx_tmp.flatten(), fill_value='extrapolate')

    interp_itraxx[interp_itraxx.index == date] = model_itraxx([3, 5, 7, 10]).reshape(1,4)
    interp_iboxx[interp_iboxx.index == date] = model_iboxx([3, 5, 7, 10]).reshape(1,4)

interp_itraxx *= HUNDRED
interp_iboxx *= HUNDRED
interp_basis = interp_itraxx - interp_iboxx

fig, ax = plt.subplots(figsize=(20,10), ncols=2, sharex=True, sharey=True)
for axs in ax.flatten(): axs.axhline(y=0, color=colors[5], label='_nolegend_')
ax[0].plot(interp_basis.index[10:], interp_basis['5Y'].values[10:], label='Index(5Y)')
ax[1].plot(interp_basis.index[10:], interp_basis['10Y'].values[10:], label='Index(10Y)')

model = models_dict['PL-ID-VC']
time_line = df_cds.index
Z_cds, Z_zv, y_hat_cds, y_hat_zv, H_cds, H_zv = model_predicted_curve_tenors_dict[model_name]
n, p, _ = y_hat_cds.shape
basis_tmp = y_hat_cds - y_hat_zv
y_hat_cds_df = pd.DataFrame(y_hat_cds.reshape(n, p), index=time_line, columns=tenors_str)[tenors_to_plot_str]
y_hat_zv_df = pd.DataFrame(y_hat_zv.reshape(n, p), index=time_line, columns=tenors_str)[tenors_to_plot_str]
df_basis_model = (y_hat_cds_df - y_hat_zv_df).iloc[10:, :]
ax[0].plot(time_line[10:], df_basis_model['5Y'], label='JPM(5Y)', linestyle='dotted', color=colors[2])
ax[1].plot(time_line[10:], df_basis_model['10Y'], label='JPM(10Y)', linestyle='dotted', color=colors[2])

for axs in ax.flatten():
    axs.set_xlim(time_line.min(), time_line.max())
    axs.text(pd.Timestamp('2020-09'), -250, 'In', horizontalalignment='center', size=20)
    axs.text(pd.Timestamp('2021-06'), -250, 'Out', horizontalalignment='center', size=20)
    axs.axvline(x=pd.Timestamp(train_end), color=colors[5], linestyle='dotted')
ax[0].set_title('5Y Maturity Comparison',size=25)
ax[1].set_title('10Y Maturity Comparison',size=25)
ax[0].set_ylabel('CDS-Bond Basis (bps)')

ax[0].legend(prop={'size': 20})
ax[1].legend(prop={'size': 20})
plt.tight_layout()
plt.show()
# plt.savefig(os.path.join(plotfolder, 'fig_11.pdf'), bbox_inches='tight')

for model_name in ['PL-ID-VC', 'NS-ID-VC']:
    term_structure_tenors_str = ['6M', '1Y', '3Y', '5Y', '7Y', '10Y', '15Y', '20Y', '30Y']
    color_mapping = np.array([0.5, 1, 3, 5, 7, 10, 15, 20, 30])
    color_mapping[1:] += 3
    color_mapping /= 33
    cm = diverge_map(high=colors[2], low=colors[0])
    fig, ax = plt.subplots(figsize=(10,10))
    ax.axhline(y=0, color=colors[5], label='_nolegend_')
    Z_cds, Z_zv, y_hat_cds, y_hat_zv, H_cds, H_zv = model_predicted_curve_tenors_dict[model_name]
    n, p, _ = y_hat_cds.shape
    basis_tmp = y_hat_cds - y_hat_zv
    df_basis_model = pd.DataFrame((y_hat_cds - y_hat_zv).reshape(n, p), index=time_line, columns=tenors_str)[term_structure_tenors_str]
    n, p = df_basis_model.shape
    for i in range(p):
        ax.plot(time_line[30:], df_basis_model.iloc[30:, i], color=cm(color_mapping[i]), linewidth=1)
    ax.set_xlim(time_line[30:].min(), time_line.max())
    ax.set_title(f'{ticker} CDS-Bond Basis: Filtered History', size=25)
    ax.axvline(x=pd.Timestamp(train_end), color=colors[5], linestyle='dotted')
    ax.text(pd.Timestamp('2020-09'), 45, 'In', horizontalalignment='center', size=20)
    ax.text(pd.Timestamp('2021-06'), 45, 'Out', horizontalalignment='center', size=20)
    ax.set_ylabel(r'bps')
    ax.legend(term_structure_tenors_str, ncol=3,  prop={'size':20})
    plt.tight_layout()
    plt.show()
    # plt.savefig(os.path.join(plotfolder, f'fig_12_{model_name}.pdf'), bbox_inches='tight')

    Z_cds, Z_zv, y_hat_cds, y_hat_zv, H_cds, H_zv = model_updated_curve_dict[model_name]
    basis = (y_hat_cds - y_hat_zv)[30:]
    fig, ax = plt.subplots(figsize=(10,10))
    ax.axhline(y=0, color='black', label='_nolegend_', linewidth=1)
    ax.fill_between(ttm.flatten()[skip:],
                       np.quantile(basis, q=0.16, axis=0).flatten()[skip:], np.quantile(basis, q=0.84, axis=0).flatten()[skip:],
                       alpha=0.5, color=colors[5], label=r'CI68%$(\tau)$')
    # ax.fill_between(ttm.flatten()[skip:],
    #                    np.quantile(basis, q=0.025, axis=0).flatten()[skip:],
    #                    np.quantile(basis, q=0.975, axis=0).flatten()[skip:],
    #                    alpha=0.5, color=colors[5], label=r'CI95%$(\tau)$')
    ax.plot(ttm.flatten()[skip:], basis.mean(axis=0)[skip:], color='red', label=r'Avg$(\tau)$')
    ax.plot(ttm.flatten()[skip:], np.median(basis, axis=0)[skip:], color='blue', label=r'Med$(\tau)$')
    ax.set_xlim(0, 30)
    ax.set_xlabel(r'Maturity $\tau$ (in years)')
    ax.set_ylabel(r'bps')
    ax.set_title(f'{ticker} CDS-Bond Basis: Historical Curve Distribution', size=25)
    ax.legend(loc='upper right', prop={'size': 20})
    plt.tight_layout()
    plt.show()
    # plt.savefig(os.path.join(plotfolder, f'fig_13_{model_name}.pdf'), bbox_inches='tight')



fig, ax = plt.subplots(figsize=(20*1.5,10*1.5), ncols=2, nrows=3, sharex=True)
titles = [r'$f_c$: Long-Term Mean', r'$f_b$: Effect-Coded Long-Term Mean Basis', r'$f^c_{1}$: Common Slope', r'$f^{c}_2$: Common Curvature',
          r'$f^{i.d.}_{3}$: Effect-Coded Idiosyncratic Slope']
axs = ax.flatten()
for i in range(5):
    att = model_ns3f._a_t[:, i].flatten()[30:]
    Ptt = model_ns3f._P_t[:, i, i].flatten()[30:]
    lb = att - Ptt * 2
    ub = att + Ptt * 2
    axs[i].fill_between(time_line[30:], lb, ub, alpha=0.5, label='_nolegend_', color=colors[i])
    axs[i].plot(time_line[30:], att, label=firm_name, color=colors[i])
    axs[i].set_xlim(time_line[30:].min(), time_line.max())

for i in range(5):
    axs[i].set_title(titles[i], size=30)
    axs[i].axhline(y=0, color=colors[5],  label='_nolegend_')
    axs[i].axvline(x=pd.Timestamp(train_end), color=colors[5], linestyle='dotted', label='_nolegend_')
    if i == 0:
        axs[i].text(pd.Timestamp('2020-09'), 50, 'Train', horizontalalignment='center', size=25)
        axs[0].text(pd.Timestamp('2021-06'), 50, 'Out', horizontalalignment='center', size=25)

axs[-1].set_yticks([])
for i in [0, 2, 4]:
    axs[i].set_ylabel('bps')
plt.tight_layout()
plt.show()
# plt.savefig(os.path.join(plotfolder, 'fig_16a.pdf'), bbox_inches='tight')

model = models_dict['NS-ID-VC']
model._compute_standard_errors()

fig, ax = plt.subplots(nrows=1, ncols=2, figsize=(20,10))
axs = ax.flatten()
for ax_ in axs: ax_.axhline(y=0, color=colors[5], label='_nolegend_')
n_variance_pillars_cds = model._variance_pillars_cds.shape[0]
n_variance_pillars_z = model._variance_pillars_z.shape[0]
stnd_errors_variance_curves = model._standard_errors[:25].reshape(5,5)[3:]
for i in range(2):
    axs[i].fill_between(model._variance_curves[0][:, 0].flatten(),
                     np.sqrt(model._variance_curves[i][:, 1].flatten()) - 1.96 * np.sqrt(stnd_errors_variance_curves[i].flatten()),
                     np.sqrt(model._variance_curves[i][:, 1].flatten()) + 1.96 * np.sqrt(stnd_errors_variance_curves[i].flatten()),
                     color=colors[i], alpha=0.4, label='_nolegend_')

    axs[i].plot(model._variance_curves[1][:, 0], np.sqrt(model._variance_curves[i][:, 1]), color=colors[i], marker='o', markersize=10, linewidth=2)
    axs[i].set_xlim(0, 31)
    axs[i].set_ylabel(r'$\sigma(\tau)$ (bps)')
    axs[i].set_xlabel(r'Maturity $\tau$')

axs[0].legend([ r'$\sigma_{CDS}(\tau)$'])
axs[1].legend([r'$\sigma_{Z}(\tau)$'])
axs[0].set_title('CDS Volatility Curve', size=25)
axs[1].set_title('Z-Spread Volatility Curve', size=25)
plt.tight_layout()
# plt.savefig(os.path.join(plotfolder, 'fig_16b.pdf'), bbox_inches='tight')
plt.show()

def truncate(x, decimals=3):
    return np.floor(x * 10 ** decimals) / 10 ** decimals

def add_brackets(x):
    return f'({x})'

def add_signficance_sign(t):
    if (np.abs(t) >= 1.645 and np.abs(t) < 1.96):
        return '$^{*}$'
    elif (np.abs(t) >= 1.96 and np.abs(t) < 2.576):
        return '$^{**}$'
    elif np.abs(t) >= 2.576:
        return '$^{***}$'
    else:
        return ''

labels = ['c', 'T', 'Q', 'H1', 'H2', 'lmbda']
estimates = pd.DataFrame(np.concatenate((model._estimates, np.empty((3,1)) *np.nan)).reshape(6,5), index=labels)
se = pd.DataFrame(np.concatenate((model._standard_errors, np.empty((3,1)) *np.nan)).reshape(6,5), index=labels)
t_stat = estimates/se
estimates = estimates.apply(lambda x: truncate(x)).astype(str) + t_stat.applymap(add_signficance_sign)
estimates = pd.concat([estimates, r"\tiny{(" + se.apply(lambda x: truncate(x)).astype(str) + ')}'], axis=0).loc[labels]
estimates.to_latex(os.path.join(tablefolder, f'estimates_{model_name}.tex'))





