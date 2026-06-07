import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from plotting_tools.set_plotting_theme import set_theme, colors, diverge_map
from joblib import load
from models.rolling_window_least_squares import RollingWindowLeastSquareAnalysis
from scipy.stats import f


def truncate(x, decimals=3):
    return np.floor(x * 10 ** decimals) / 10 ** decimals


### CONFIG
set_theme()
thisfolder = Path(os.path.dirname(os.path.realpath(__file__)))
basefolder = thisfolder.parent
datafolder = os.path.join(basefolder, 'data_storage')
picklefolder = os.path.join(basefolder, 'pickle_folder')
plotfolder = os.path.join(basefolder, 'plot_folder')
tablefolder = os.path.join(basefolder, 'table_folder')
HUNDRED = 100
cm = diverge_map(high=colors[2], low=colors[0])
start = '20110101'
end = '20211231'
covid_high = pd.date_range(pd.to_datetime('2020/03/09'), pd.to_datetime('2020/03/29'))
stress_period1 = pd.date_range(pd.to_datetime('2020/03/01'), pd.to_datetime('2020/06/30'))
stress_period2 = pd.date_range(pd.to_datetime('2020/07/01'), pd.to_datetime('2020/12/31'))
variable_names = ['ML', 'FC', 'FL', 'CR', 'DP', 'IS']
model_names = ['PL-ID-VC', 'NS-ID-VC']
firm_names = ['Bk of America Corp', 'Goldman Sachs Gp Inc', 'JPMorgan Chase & Co', 'Morgan Stanley']
tickers = ['JPM', 'BAC', 'GS', 'MS']
term_names = ['Full', 'Short', 'Medium', 'Long']
#
# ticker = 'JPM'
# titles = ['Market Liquidity', 'Funding Costs', 'Funding Liquidity', 'Counterparty Risk', 'Default Premium', 'Idiosyncratic Sentiment']
# labels = [r'CMDI', [r'LIBOR(30Y)', 'LIBOR(10Y)', 'LIBOR(5Y)', 'LIBOR(1Y)', 'LIBOR(6M)'], 'TED Spread',
#           [r'$\beta^{CR}$(6M)', r'$\beta^{CR}$(1Y)', r'$\beta^{CR}$(5Y)', r'$\beta^{CR}$(10Y)',r'$\beta^{CR}$(30Y)'], r"Moody's Baa$-$Aaa", r'$\sigma^{RV}$']
# ylables = [r'%', 'bps', 'bps', 'bps', 'bps', r'%']
# dict_results = load(os.path.join(picklefolder, f'explained_basis_{ticker}_NS-ID-VC.pkl'))
# fig, ax = plt.subplots(figsize=(20,10), ncols=3, nrows=2, sharex=True)
# axs = ax.flatten()
# for ax_ in axs: ax_.axhline(y=0, color=colors[5], label='_nolegend_')
# i = 0
# for variable in variable_names:
#     if variable == 'FC':
#         variable = [r'LIBOR(30Y)', 'LIBOR(10Y)', 'LIBOR(5Y)', 'LIBOR(1Y)', 'LIBOR(6M)']
#         clrs_list = [30/31, 20/31, 10/31, 5/31, 1./ 31]
#     elif variable == 'CR':
#         variable = [r'\beta^{CR}$(6M)', r'\beta^{CR}$(1Y)', r'\beta^{CR}$(5Y)', r'\beta^{CR}$(10Y)',r'\beta^{CR}$(30Y)']
#         clrs_list = [.1 / 31, 5 / 31, 10 / 31, 20 / 31, 30 / 31]
#     else:
#         variable = [variable]
#     if len(variable) == 1:
#         axs[i].plot(dict_results['X'][variable].dropna(), color=colors[i+1], label=labels[i], linewidth=1)
#     else:
#         for j in range(5):
#             axs[i].plot(dict_results['X'][variable].dropna().iloc[:, j], color=cm(clrs_list[j]), label=labels[i][j], linewidth=1)
#
#     axs[i].set_xlim(dict_results['X'][variable].index.min(), dict_results['X'][variable].index.max())
#     axs[i].set_title(titles[i], size=30)
#     axs[i].set_ylabel(ylables[i])
#     axs[i].legend(prop={'size': 15}, ncols=2, columnspacing=0.5)
#     axs[i].axvline(x=pd.to_datetime('2020-03-01'), color=colors[5], linestyle='dotted', label='_nolegend_')
#     i += 1
# fig.autofmt_xdate(rotation=45)
# plt.tight_layout()
# plt.savefig(os.path.join(plotfolder, f'data_{ticker}.pdf'))
# # plt.show()
#
#
#
# fig, ax = plt.subplots(figsize=(20,10), ncols=3, nrows=2, sharex=True)
# axs = ax.flatten()
# for ax_ in axs: ax_.axhline(y=0, color=colors[5], label='_nolegend_')
# i = 0
# for variable in variable_names:
#     diff = 5 if variable =='IS' else 1
#     if variable == 'FC':
#         variable = [r'LIBOR(30Y)', 'LIBOR(10Y)', 'LIBOR(5Y)', 'LIBOR(1Y)', 'LIBOR(6M)']
#         clrs_list = [30 / 31, 20 / 31, 10 / 31, 5 / 31, 1. / 31]
#     elif variable == 'CR':
#         variable = [r'\beta^{CR}$(6M)', r'\beta^{CR}$(1Y)', r'\beta^{CR}$(5Y)', r'\beta^{CR}$(10Y)',
#                     r'\beta^{CR}$(30Y)']
#         clrs_list = [.1 / 31, 5 / 31, 10 / 31, 20 / 31, 30 / 31]
#     else:
#         variable = [variable]
#     if len(variable) == 1:
#         axs[i].plot(dict_results['X'][variable].dropna().diff(diff), color=colors[i+1], label=labels[i], linewidth=1)
#     else:
#         for j in range(5):
#             axs[i].plot(dict_results['X'][variable].dropna().iloc[:, j].diff(diff), color=cm(clrs_list[j]), label=labels[i][j], linewidth=1)
#
#     axs[i].set_xlim(dict_results['X'][variable].index.min(), dict_results['X'][variable].index.max())
#     axs[i].set_title(titles[i], size=30)
#     axs[i].set_ylabel(ylables[i])
#     axs[i].legend(prop={'size': 15}, ncols=2, columnspacing=0.5)
#     axs[i].axvline(x=pd.to_datetime('2020-03-01'), color=colors[5], linestyle='dotted', label='_nolegend_')
#     i += 1
# fig.autofmt_xdate(rotation=45)
# plt.tight_layout()
# plt.savefig(os.path.join(plotfolder, f'diff_data_{ticker}.pdf'))
# # plt.show()
#
#
#
#
# term_index = 0
# for ticker in ['JPM']:#tickers:
#     for model_name in ['PL-ID-VC']:
#         dict_results = load(os.path.join(picklefolder, f'explained_basis_{ticker}_{model_name}.pkl'))
#         list_models = dict_results['results_daily']
#         fig, ax = plt.subplots(figsize=(20, 10), ncols=3, nrows=2, sharex=True)
#         axs = ax.flatten()
#         for ax_ in axs:
#             ax_.axhline(y=0, color=colors[5], label='_nolegend_')
#             ax_.axvline(x=pd.to_datetime('2020-03-01'), color=colors[5], linestyle='dotted', label='_nolegend_')
#
#         i = 0
#         for variable in variable_names:
#             beta = list_models[term_index].betas.loc[:, variable]
#             lb = beta - 1.645 * list_models[term_index].betas_hac_se.loc[:, variable]
#             ub = beta + 1.645 * list_models[term_index].betas_hac_se.loc[:, variable]
#             axs[i].fill_between(beta.index.values.flatten(), lb.values.flatten().astype(float),
#                                         ub.values.flatten().astype(float), alpha=.5, label='_nolegend_', color=colors[i+1])
#             axs[i].plot(beta, label=fr'$\beta_{i+1}$({term_names[0]})', color=colors[i+1])
#             axs[i].legend(prop={'size': 15})
#             axs[i].set_title(titles[i], size=30)
#             axs[i].set_xlim(beta.index.min(), beta.index.max())
#             i+=1
#
#         axs[0].set_ylabel('bps')
#         axs[3].set_ylabel('bps')
#
#         fig.autofmt_xdate(rotation=45)
#         plt.tight_layout()
#         # plt.show()
#         plt.savefig(os.path.join(plotfolder, f'coeffs_{term_names[term_index]}_{ticker}_{model_name}.pdf'))
#
#
# titles = ['Market Liquidity', 'Funding Costs', 'Funding Liquidity', 'Counterparty Risk', 'Default Premium', 'Idiosyncratic Sentiment']
# for term_index in [0, 1]:
#     for ticker in ['JPM']:#tickers:
#         fig, ax = plt.subplots(figsize=(20, 10), ncols=3, nrows=2, sharex=True)
#         axs = ax.flatten()
#         for ax_ in axs:
#             ax_.axhline(y=0, color=colors[5], label='_nolegend_')
#             ax_.axvline(x=pd.to_datetime('2020-03-01'), color=colors[5], linestyle='dotted', label='_nolegend_')
#
#         j = 0
#         colors_tmp = [colors[0], colors[2]]
#         for model_name in model_names:
#             dict_results = load(os.path.join(picklefolder, f'explained_basis_{ticker}_{model_name}.pkl'))
#             list_models = dict_results['results_daily']
#
#
#             i = 0
#             for variable in variable_names:
#                 beta = list_models[term_index].betas.loc[:, variable]
#                 lb = beta - 1.645 * list_models[term_index].betas_hac_se.loc[:, variable]
#                 ub = beta + 1.645 * list_models[term_index].betas_hac_se.loc[:, variable]
#                 axs[i].fill_between(beta.index.values.flatten(), lb.values.flatten().astype(float),
#                                             ub.values.flatten().astype(float), alpha=.4, label='_nolegend_', color=colors_tmp[j])
#                 axs[i].plot(beta, label=model_name, color=colors_tmp[j], linewidth=1)
#
#                 axs[i].set_title(titles[i]+ fr': $\beta_{i+1}$({term_names[term_index]})', size=25)
#                 axs[i].set_xlim(beta.index.min(), beta.index.max())
#
#                 i+=1
#             j +=1
#
#         axs[0].legend(prop={'size': 15})
#         axs[0].set_ylabel('bps')
#         axs[3].set_ylabel('bps')
#
#         fig.autofmt_xdate(rotation=45)
#         plt.tight_layout()
#         # plt.show()
#         plt.savefig(os.path.join(plotfolder, f'coeffs_{term_names[term_index]}_{ticker}_model_comparision.pdf'))
#
#
#
# titles = ['Market Liquidity', 'Funding Costs', 'Funding Liquidity', 'Counterparty Risk', 'Default Premium', 'Idiosyncratic Sentiment']
# term_index = 0
# for model_name in ['PL-ID-VC']:#model_names:
#     fig, ax = plt.subplots(figsize=(20, 10), ncols=3, nrows=2, sharex=True,)
#     axs = ax.flatten()
#     for ax_ in axs:
#         ax_.axhline(y=0, color=colors[5], label='_nolegend_')
#         ax_.axvline(x=pd.to_datetime('2020-03-01'), color=colors[5], linestyle='dotted', label='_nolegend_')
#
#         i = 0
#         for variable in variable_names:
#             df_betas = pd.DataFrame()
#             for ticker in [ 'BAC', 'GS', 'JPM', 'MS']:
#                 dict_results = load(os.path.join(picklefolder, f'explained_basis_{ticker}_{model_name}.pkl'))
#                 list_models = dict_results['results_daily']
#                 df_betas = pd.concat([df_betas, list_models[term_index].betas.loc[:, variable]], axis=1)
#
#             df_betas.plot(ax=axs[i], linewidth=1, legend=False)
#             df_betas.mean(axis=1).plot(ax=axs[i], color='black', linestyle='dotted', linewidth=1, legend=False)
#             axs[i].set_title(titles[i] + fr': $\beta_{i + 1}$({term_names[term_index]})', size=25)
#             axs[i].set_xlim(df_betas.index.min(), df_betas.index.max())
#
#             i+=1
#
#         axs[0].set_ylabel('bps')
#         axs[3].set_ylabel('bps')
#     axs[0].legend([ 'BAC', 'GS', 'JPM', 'MS'] + ['Avg.'], prop={'size': 15}, loc='lower right', ncol=3)
#     fig.autofmt_xdate(rotation=45)
#     plt.tight_layout()
#     # plt.show()
#     plt.savefig(os.path.join(plotfolder, f'coeffs_{term_names[term_index]}_{model_name}.pdf'))
#
#
# model_name ='PL-ID-VC'
# titles = ['Market Liquidity', 'Funding Costs', 'Funding Liquidity', 'Counterparty Risk', 'Default Premium', 'Idiosyncratic Sentiment']
# fig, ax = plt.subplots(figsize=(20, 20), ncols=3, nrows=6, sharex=True, sharey='row' )
# axs = ax.flatten()
# for ax_ in axs:
#     ax_.axhline(y=0, color=colors[5], label='_nolegend_')
#     ax_.axvline(x=pd.to_datetime('2020-03-01'), color=colors[5], linestyle='dotted', label='_nolegend_')
# for term_index in [1,2,3]:
#
#     i = 0
#     for variable in variable_names:
#         df_betas = pd.DataFrame()
#         for ticker in [ 'BAC', 'GS', 'JPM', 'MS']:
#             dict_results = load(os.path.join(picklefolder, f'explained_basis_{ticker}_{model_name}.pkl'))
#             list_models = dict_results['results_daily']
#             df_betas = pd.concat([df_betas, list_models[term_index].betas.loc[:, variable]], axis=1)
#
#         df_betas.plot(ax=ax[i, term_index-1],  legend=False, linewidth=1.5)
#         df_betas.mean(axis=1).plot(ax=ax[i, term_index-1], color='black', linestyle='dotted', linewidth=2, legend=False)
#
#         ax[i, term_index - 1].set_ylabel(variable_names[i] + fr': $\beta_{i + 1}$ (bps)')
#         ax[i, term_index - 1].set_xlim(df_betas.index.min(), df_betas.index.max())
#
#         print(i, term_index - 1)
#
#         if i ==0:
#             ax[i, term_index - 1].set_title(fr'$B$({term_names[term_index]})', size=25)
#         i+=1
#
#
# axs[0].legend([ 'BAC', 'GS', 'JPM', 'MS'] + ['Avg.'], prop={'size': 15}, loc='lower right', ncol=3)
# fig.autofmt_xdate(rotation=45)
# plt.tight_layout()
# plt.tight_layout()
# # plt.show()
# plt.savefig(os.path.join(plotfolder, f'coeffs_comparison_all_firms_segements_{model_name}.pdf'))
#
#
#
# model_name ='PL-ID-VC'
# titles = ['Market Liquidity', 'Funding Costs', 'Funding Liquidity', 'Counterparty Risk', 'Default Premium', 'Idiosyncratic Sentiment']
# fig, ax = plt.subplots(figsize=(20, 20), ncols=3, nrows=6, sharex=True, sharey='row' )
# axs = ax.flatten()
# for ax_ in axs:
#     ax_.axhline(y=0, color=colors[5], label='_nolegend_')
#     ax_.axvline(x=pd.to_datetime('2020-03-01'), color=colors[5], linestyle='dotted', label='_nolegend_')
# for term_index in [1,2,3]:
#
#     i = 0
#     for variable in variable_names:
#         df_betas = pd.DataFrame()
#         for ticker in [ 'BAC', 'GS', 'JPM', 'MS']:
#             dict_results = load(os.path.join(picklefolder, f'explained_basis_{ticker}_{model_name}.pkl'))
#             list_models = dict_results['results_daily_sign']
#             df_betas = pd.concat([df_betas, list_models[term_index].betas.loc[:, variable]], axis=1)
#
#         df_betas.plot(ax=ax[i, term_index-1],  legend=False, linewidth=1.5)
#         df_betas.mean(axis=1).plot(ax=ax[i, term_index-1], color='black', linestyle='dotted', linewidth=2, legend=False)
#
#         ax[i, term_index - 1].set_ylabel(variable_names[i] + fr': $\beta_{i + 1}$ (bps)')
#         ax[i, term_index - 1].set_xlim(df_betas.index.min(), df_betas.index.max())
#
#         print(i, term_index - 1)
#
#         if i ==0:
#             ax[i, term_index - 1].set_title(fr'$B$({term_names[term_index]})', size=25)
#         i+=1
#
#
# axs[0].legend([ 'BAC', 'GS', 'JPM', 'MS'] + ['Avg.'], prop={'size': 15}, loc='lower right', ncol=3)
# fig.autofmt_xdate(rotation=45)
# plt.tight_layout()
# plt.tight_layout()
# # plt.show()
# plt.savefig(os.path.join(plotfolder, f'coeffs_comparison_all_firms_segements_{model_name}_sign.pdf'))
#
# #
# #
# # for model_name in model_names:
# #     for ticker in ['BAC', 'GS', 'JPM', 'MS']:
# #         dict_results = load(os.path.join(picklefolder, f'explained_basis_{ticker}_{model_name}.pkl'))
# #         list_models = dict_results['results_daily']
# #
# #         fig, ax = plt.subplots(figsize=(20, 10), ncols=3, nrows=2, sharex=True)
# #         axs = ax.flatten()
# #         for ax_ in axs:
# #             ax_.axhline(y=0, color=colors[5], label='_nolegend_')
# #             ax_.axvline(x=pd.to_datetime('2020-03-01'), color=colors[5], linestyle='dotted', label='_nolegend_')
# #
# #             for i in range(1, 4):
# #                 j = 0
# #                 for variable in variable_names:
# #                     axs[j].plot(list_models[i].betas.loc[:, variable], linewidth=1, label=term_names[term_index], color=colors[i-1])
# #                     axs[j].set_title(titles[j] + fr': $\beta_{j + 1}$', size=25)
# #
# #                     j+=1
# #
# #             axs[0].set_ylabel('bps')
# #             axs[3].set_ylabel('bps')
# #         axs[0].legend(term_names[1:], prop={'size': 15}, loc='lower center', ncol=1)
# #         fig.autofmt_xdate(rotation=45)
# #         plt.tight_layout()
# #         # plt.show()
# #         plt.savefig(os.path.join(plotfolder, f'coeffs_comparision_{ticker}_{model_name}.pdf'))
# #
# #
# #
#
# variable_names_all = ['Const'] + variable_names
# for model_name in ['PL-ID-VC']:#model_names:
#     for ticker in ['JPM']:#tickers:
#         dict_results = load(os.path.join(picklefolder, f'explained_basis_{ticker}_{model_name}.pkl'))
#         list_models = dict_results['results_daily']
#         num_cols = len(term_names)
#         m_X = len(variable_names_all)
#         fig1, ax1 = plt.subplots(figsize=(20, 10), ncols=num_cols-1, nrows=m_X-1, sharex=True, sharey='row')
#         for ax_ in ax1.flatten():
#             ax_.axhline(y=0, color=colors[5], label='_nolegend_')
#             ax_.axvline(x=pd.to_datetime('2020-03-01'), color=colors[5], linestyle='dotted', label='_nolegend_')
#         for col in range(1, num_cols):
#             for row in range(1, m_X):
#                 beta = list_models[col].betas.loc[:,variable_names_all[row]]
#                 lb = beta - 1.654 * list_models[col].betas_hac_se.loc[:, variable_names_all[row]]
#                 ub = beta + 1.654 * list_models[col].betas_hac_se.loc[:, variable_names_all[row]]
#                 ax1[row-1, col-1].fill_between(beta.index.values.flatten(), lb.values.flatten().astype(float), ub.values.flatten().astype(float),  alpha=.5, label='_nolegend_', color=colors[row])
#                 ax1[row-1, col-1].plot(beta, color=colors[row], label=fr'$\beta_{{{row+1}}}$({term_names[col]})')
#                 if col-1 == 0:
#                     ax1[row-1, col-1].set_ylabel(f'{variable_names_all[row]}')
#                 if row-1 == 0:
#                     ax1[row-1, col-1].set_title(fr'$B$({term_names[col]})', size=30)
#         for ax in ax1.flatten():
#             ax.set_xlim(beta.index.min(), beta.index.max())
#             ax.legend(prop={'size':15},)
#         fig1.autofmt_xdate(rotation=45)
#         plt.tight_layout()
#         # plt.show()
#         plt.savefig(os.path.join(plotfolder, f'coeffs_{ticker}_{model_name}.pdf'))


for model_name in ['PL-ID-VC','NS-ID-VC']:
    fig, ax = plt.subplots(figsize=(20, 10))
    ax.axhline(y=0, color=colors[5], label='_nolegend_')
    for ticker in tickers:
        for freq_type in ['daily', 'yearly']:
            dict_results = load(os.path.join(picklefolder, f'explained_basis_{ticker}_{model_name}.pkl'))
            list_results = dict_results[f'results_{freq_type}']

            full_chow_test_input = list_results[0].chow_test_input
            short_chow_test_input = list_results[1].chow_test_input
            medium_chow_test_input = list_results[2].chow_test_input
            long_chow_test_input = list_results[3].chow_test_input

            m = 3
            k = list_results[0].betas.shape[1]
            Sc = full_chow_test_input[['SSR']]
            Sr = short_chow_test_input[['SSR']] + medium_chow_test_input[['SSR']] + long_chow_test_input[['SSR']]
            Vc = (m-1) * k
            Vr = short_chow_test_input[['n']] + medium_chow_test_input[['n']] + long_chow_test_input[['n']] - m * k
            chow_test_statistic = (Vr.values / Vc) * ((Sc.values - Sr.values) / Sr.values)
            df_chow_test_statistic = pd.DataFrame(chow_test_statistic, columns=['CT'], index=full_chow_test_input.index)
            df_chow_test_statistic[[r'$\alpha=10\%$', r'$\alpha=5\%$', r'$\alpha=1\%$']] = np.nan
            for t in range(df_chow_test_statistic.shape[0]):
                df_chow_test_statistic.iloc[t, 1] = 1 if df_chow_test_statistic.iloc[t, 0] > f.ppf(1-0.10, dfn=Vc, dfd=Vr.values.flatten()[t]) else 0
                df_chow_test_statistic.iloc[t, 2] = 1 if df_chow_test_statistic.iloc[t, 0] > f.ppf(1-0.05, dfn=Vc, dfd=Vr.values.flatten()[t]) else 0
                df_chow_test_statistic.iloc[t, 3] = 1 if df_chow_test_statistic.iloc[t, 0] > f.ppf(1-0.01, dfn=Vc, dfd=Vr.values.flatten()[t]) else 0

            df_chow_test_statistic[['T']] = 1

            df_chow_test_overview = df_chow_test_statistic.dropna().groupby(by=df_chow_test_statistic.dropna().index.year).sum()[[r'$\alpha=10\%$', r'$\alpha=5\%$', r'$\alpha=1\%$','T']]
            df_chow_test_overview.loc['Total', :] = df_chow_test_overview.sum()
            avg_chow_year = df_chow_test_statistic.dropna().groupby(by=df_chow_test_statistic.dropna().index.year).mean()[['CT']]
            avg_chow_year.loc['Total', 'CT'] = avg_chow_year.mean().values
            df_chow_test_overview = pd.concat([df_chow_test_overview,  avg_chow_year.apply(lambda x: truncate(x))], axis=1)

            for q in [r'$\alpha=10\%$', r'$\alpha=5\%$', r'$\alpha=1\%$']:
                df_chow_test_overview[q] = (df_chow_test_overview[q] / df_chow_test_overview['T'].values *HUNDRED).apply(lambda x: truncate(x))

            df_chow_test_overview = df_chow_test_overview[['T', 'CT', r'$\alpha=10\%$', r'$\alpha=5\%$', r'$\alpha=1\%$']].T
            df_chow_test_overview.to_latex(os.path.join(tablefolder, f'chow_{ticker}_{model_name}_{freq_type}.tex'))

            if freq_type == 'yearly':
                df_chow_test_statistic = df_chow_test_statistic[['CT']].reindex(list_results[0].X.index).bfill()
                ax.plot(df_chow_test_statistic, label='Chow Test Statistic: Yearly', color=colors[2])
            else:
                ax.plot(df_chow_test_statistic[['CT']], label='Chow Test Statistic: Rolling')

    ax.axhline(y=1.508, label=r'Critical Value: 10%', color='black', linestyle='dotted')
    ax.axhline(y=1.696, label=r'Critical Value: 5%', color='black', linestyle='dashed')
    ax.axhline(y=2.089, label=r'Critical Value: 1%', color='black', linestyle='dashdot')
    ax.set_xlim(df_chow_test_statistic[['CT']].index.min(), df_chow_test_statistic[['CT']].index.max())
    ax.legend()
    plt.tight_layout()
    # plt.show()
    plt.savefig(os.path.join(plotfolder, f'chow_test{ticker}_{model_name}.pdf'))