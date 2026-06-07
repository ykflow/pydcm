import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from plotting_tools.set_plotting_theme import set_theme, colors
from models.dynamic_curve_models import DynamicCurveModels
from config.config_utils import filter_on_dates
from config.config import effect_coded_tenor
from calculators.eonia_spread_calculator import RatesReader
from joblib import load
from models.rolling_window_least_squares import RollingWindowLeastSquareAnalysis
from calculators.realized_variance_calculator import RealizedVarianceCalculator
import pickle
from scipy.stats import mstats


### CONFIG
set_theme()
thisfolder = Path(os.path.dirname(os.path.realpath(__file__)))
basefolder = thisfolder.parent
datafolder = os.path.join(basefolder, 'data_storage')
picklefolder = os.path.join(basefolder, 'pickle_folder')
plotfolder = os.path.join(basefolder, 'plot_folder')
tablefolder = os.path.join(basefolder, 'table_folder')
HUNDRED = 100
start = '20110101'
end = '20211231'

stress_period1 = pd.date_range(pd.to_datetime('2020/03/01'), pd.to_datetime('2020/06/30')).to_list()
stress_period2 = pd.date_range(pd.to_datetime('2020/07/01'), pd.to_datetime('2020/12/31')).to_list()

model_names = [ 'PL-ID-VC',
                # 'NS-ID-VC'
                ]
firm_names = [
    # 'Bk of America Corp',
    #           'Goldman Sachs Gp Inc',
              'JPMorgan Chase & Co',
              # 'Morgan Stanley'
              ]
tickers = [
    # 'BAC',
    #        'GS',
           'JPM',
           # 'MS'
]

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


def rolling_beta(x, y, window=261):
    x_name = x.columns.values[0]
    y_name = y.columns.values[0]
    x_diff = x.diff().ffill().bfill().copy()
    y_diff = y.diff().ffill().bfill().copy()
    cov = pd.concat([x_diff, y_diff],axis=1).rolling(window=window).cov().unstack()[x_name][y_name]
    var = y_diff.rolling(window=window).var().T
    beta = (cov/var).T
    # beta = pd.concat([x_diff, y_diff],axis=1).rolling(window=window).corr().unstack()[x_name][[y_name]]
    return beta
    

for model_name in model_names:
    for ticker, firm_name in zip(tickers, firm_names):
        tenors = np.array([0.5, 1, 3, 5, 7, 10, 15, 20, 30]).reshape(9, 1).T
        zero_rates_tenors = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 9, 10, 15, 20, 30]).reshape(12, 1).T
        zero_rate_labels = ['3M', '6M', '1Y', '2Y', '3Y', '5Y', '7Y', '9Y', '10Y', '15Y', '20Y', '30Y']
        tenors_str = ['6M', '1Y', '3Y', '5Y', '7Y', '10Y', '15Y', '20Y', '30Y']
        dealers = ['Barclays Bk plc', 'Bk Nova Scotia', 'BNP Paribas', 'Citigroup Inc',
                   'Daiwa Secs Gp Inc', 'Deutsche Bk AG', 'Bk of America Corp', 'Goldman Sachs Gp Inc',
                   'HSBC Hldgs plc', 'JPMorgan Chase & Co', 'Mizuho Bk Ltd', 'Morgan Stanley',
                   'Nomura Hldgs Inc', 'UBS AG', 'Wells Fargo & Co']
        try:
            dealers.remove(firm_name)
        except:
            pass

        df_mkt_cap = pd.read_excel(os.path.join(datafolder, 'MarketCap/MarketCap.xlsx'))
        df_mkt_cap.set_index('Firm', inplace=True)
        df_mkt_cap = df_mkt_cap.T[dealers]

        df_dealer_cds_index = pd.DataFrame()
        for tenor in tenors_str:
            df_dealer_tenor = pd.DataFrame()
            for dealer in dealers:
                tmp = pd.read_csv(os.path.join(datafolder, f'CDS/{dealer}.csv'), sep=';').drop(
                    columns=['Region', 'Sector', 'Rating'])
                tmp['Date'] = pd.to_datetime(tmp['Date'], format='%Y-%m-%d')
                tmp.set_index('Date', inplace=True)
                label = f'Spread{tenor.lower()}'
                tmp = tmp[[label]].rename(columns={label: dealer})
                df_dealer_tenor = pd.concat([df_dealer_tenor, tmp], axis=1)

            df_weights = pd.DataFrame(df_dealer_tenor.index.year.tolist(), index=df_dealer_tenor.index, columns=['Year'])
            df_weights = pd.merge(df_weights, df_mkt_cap, left_on='Year', right_on=df_mkt_cap.index, how='left').drop(columns=['Year'])
            df_weights *= np.invert(df_dealer_tenor.isna()).astype(int).values
            df_weights /= df_weights.sum(axis=1).values.reshape(len(df_weights),1)
            df_weights.index = df_dealer_tenor.index.copy()

            df_dealer_index_tenor = pd.DataFrame((df_dealer_tenor * df_weights).sum(axis=1)).rename(columns={0:tenor})
            df_dealer_cds_index = pd.concat([df_dealer_cds_index, df_dealer_index_tenor],axis=1)
        df_dealer_cds_index *= HUNDRED
        # filter_on_dates(df_dealer_cds_index, '20100101', end).plot(figsize=(20,10)), plt.tight_layout(), plt.show()

        df_vix = pd.read_csv(os.path.join(datafolder, 'Volatility/VIX_History.csv'))[['DATE', 'CLOSE']]
        df_vix.rename(columns={'CLOSE': 'VIX'}, inplace=True)
        df_vix['DATE'] = pd.to_datetime(df_vix['DATE'], format='%m/%d/%Y')
        df_vix.set_index('DATE', inplace=True)

        df_bond_idx = pd.read_excel(os.path.join(datafolder, 'Bonds/Market CMDI.xlsx'), sheet_name='Index Data')[
            ['Date', 'IG CMDI']]
        df_bond_idx.rename(columns={'IG CMDI': 'ML'}, inplace=True)
        df_bond_idx['Date'] = pd.to_datetime(df_bond_idx['Date'], format='%Y-%m-%d')
        df_bond_idx.set_index('Date', inplace=True)
        df_bond_idx *= HUNDRED

        libor_curve_reader = RatesReader(pd.read_excel(os.path.join(datafolder, 'Rates/LIBOR.xlsx')), ticker='LIB3M')
        df_libor = libor_curve_reader.build_curves(maturities=zero_rates_tenors, labels=zero_rate_labels)
        df_libor *= HUNDRED * HUNDRED
        # df_libor_slope = pd.DataFrame(df_libor['10Y'].values
        #                               # - df_libor['3M'].values
        #                               , index=df_libor.index,
        #                               columns=['Slope'])
        df_libor = df_libor[tenors_str].copy()
        df_libor_slope = df_libor.mean(axis=1)

        # df_yields = pd.read_csv(os.path.join(datafolder, 'Rates/YieldCurveRates.csv'))
        # df_yields.Date = pd.to_datetime(df_yields.Date, format='%m/%d/%y')
        # df_yields.set_index('Date', inplace=True)
        # df_yields *= HUNDRED

        # df_libor_slope = pd.DataFrame(df_yields['5Y'].values
        #                               # - df_yields['3M'].values
        #                               , index=df_yields.index,
        #                               columns=['Slope'])

        # from statsmodels.multivariate.pca import PCA
        # pca_model = PCA(filter_on_dates(df_cpty_risk_betas, start, end).diff().dropna(), standardize=True, missing='fill-em', ncomp=3)
        # filter_on_dates(pca_model.factors, start, end).plot(figsize=(20,10))
        # plt.tight_layout()
        # plt.show()



        df_ted_sprd = pd.read_csv(os.path.join(datafolder, 'Rates', 'TEDRATE.csv'))
        df_ted_sprd['DATE'] = pd.to_datetime(df_ted_sprd['DATE'], format='%Y-%m-%d')
        df_ted_sprd.set_index('DATE', inplace=True)
        df_ted_sprd.interpolate(inplace=True)
        df_ted_sprd *= HUNDRED

        df_moodys_aaa = pd.read_csv(os.path.join(datafolder, 'Indices', 'DAAA.csv')).replace('.', np.nan)
        df_moodys_baa = pd.read_csv(os.path.join(datafolder, 'Indices', 'DBAA.csv')).replace('.', np.nan)
        df_moodys_aaa['DATE'] = pd.to_datetime(df_moodys_aaa['DATE'], format='%Y-%m-%d')
        df_moodys_baa['DATE'] = pd.to_datetime(df_moodys_baa['DATE'], format='%Y-%m-%d')
        df_moodys_aaa.set_index('DATE', inplace=True)
        df_moodys_baa.set_index('DATE', inplace=True)
        df_moodys = df_moodys_baa.astype(float) - df_moodys_aaa.rename(columns={'DAAA': 'DBAA'}).astype(float)
        df_moodys.columns = ["'Moody's"]
        df_moodys = df_moodys.astype(float) * HUNDRED

        window = 21*3*2
        df_cds = pd.read_csv(os.path.join(datafolder, 'CDS', f'{firm_name}.csv'), sep=';').drop(columns=['Region', 'Sector', 'Rating'])
        df_cds['Date'] = pd.to_datetime(df_cds['Date'], format='%Y-%m-%d')
        df_cds.set_index('Date', inplace=True)
        df_cds *= HUNDRED
        
        df_cpty_risk_betas = pd.DataFrame()
        for tenor in tenors_str:
            beta = rolling_beta(df_cds[[f'Spread{tenor.lower()}']].bfill().ffill(), df_dealer_cds_index[[tenor]].bfill().ffill(), window=window)
            df_cpty_risk_betas = pd.concat([df_cpty_risk_betas, beta], axis=1)

        df_cpty_risk_slope = df_cpty_risk_betas.mean(axis=1) #pd.DataFrame(#df_cpty_risk_betas['10Y'].values -
                                          #df_cpty_risk_betas['6M'].values, columns=['CR'], index=df_cpty_risk_betas.index)

        # filter_on_dates(df_cpty_risk_betas, start, end)[['6M', '5Y', '10Y', '15Y', ]].plot(
        #     figsize=(20, 10)), plt.tight_layout(), plt.show()

        df_rv = pd.read_excel(os.path.join(datafolder, 'Volatility', 'RV_andre.xlsx'))
        df_rv['DATE'] = pd.to_datetime(df_rv['DATE'], format='%Y%m%d')
        df_rv.set_index('DATE', inplace=True)
        df_rv_andre = filter_on_dates(df_rv[[ticker]]**.5, start, end)

        # df_stock = pd.read_csv(os.path.join(datafolder, 'Stocks', f'{firm_name}.csv'))[['Date', 'High', 'Low']]
        # df_stock['Date'] = pd.to_datetime(df_stock['Date'], format='%Y-%m-%d')
        # df_stock.set_index('Date', inplace=True)
        # df_stock_hl = (np.log(df_stock['High']) - np.log(df_stock['Low']))**2
        # df_rv = df_stock_hl.rolling(5).mean().copy() / (4*np.log(2))
        # df_rv = df_rv**.5 *HUNDRED
        # filter_on_dates(df_rv, start, end).plot(figsize=(20, 10)), plt.tight_layout(), plt.show()

        # df_rv = np.log(df_stock).diff().rolling(5).std().copy() *HUNDRED

        df_prices_2011_2015 = pd.read_csv(os.path.join(datafolder, 'Volatility', 'CompleteNBBO_5min_daily_2011_2015.csv'))
        df_prices_2015_2024 = pd.read_csv(os.path.join(datafolder, 'Volatility', 'CompleteNBBO_5min_daily_2015_2024.csv'))
        df_prices = pd.concat([df_prices_2011_2015, df_prices_2015_2024], axis=0)

        rv_calculator = RealizedVarianceCalculator(df_prices)
        rv_calculator.compute()
        df_rv = rv_calculator.data['JPM']**.5 * HUNDRED
        filter_on_dates(df_rv, start, end).plot(figsize=(20, 10)), plt.tight_layout(), plt.show()

        fig, ax = plt.subplots(figsize=(20, 10))
        filter_on_dates(df_rv, start, end).diff().plot(ax=ax)
        df_rv_andre.diff().plot(ax=ax)
        plt.tight_layout()
        plt.show()


        ## IMPORT MODEL
        data_objects = load(os.path.join(picklefolder, f'{firm_name}_data_objects.pkl'))
        df_cds, df_cds_ttm, df_zv, df_zv_ttm, n_train, y, y_cds, y_zv, cds_ttm, zv_ttm, curve_tenors, curve_tenors_ec, maturity_buckets, variance_pillars_cds, variance_pillars_z, diffuse_init_dict = data_objects

        n, _, _ = y.shape
        ones = np.ones((n,1))
        basis_model = DynamicCurveModels(y)
        if model_name == 'PL-ID-VC' or model_name == 'PL-ID':
            basis_model.specify_design_matrix(cds_maturities=cds_ttm, z_maturities=zv_ttm,
                                              add_pw_linear=True, add_pw_linear_ec=True,
                                              pillars=curve_tenors, pillars_ec=curve_tenors_ec,
                                              benchmark_pillar=effect_coded_tenor)
        elif model_name == 'NS-ID-VC':
            basis_model.specify_design_matrix(cds_maturities=cds_ttm, z_maturities=zv_ttm, add_ns3f_ec=True)

        if 'VC' in model_name:
            basis_model.specify_maturity_dependent_measurement_noise(variance_pillars_cds=variance_pillars_cds,
                                                                     variance_pillars_z=variance_pillars_z)

        mle_optim_results = load(os.path.join(picklefolder, f'{firm_name}_fitted_models.pkl'))[model_name]
        basis_model.overwrite_mle(mle_optim_results)
        basis_model.run_filter()
        Z_cds, Z_zv, y_hat_cds, y_hat_zv, H_cds, H_zv = basis_model.predict(ones * tenors, ones * tenors, state_type='nowcasting')
        n, p, _ = y_hat_cds.shape
        df_cds_hat = pd.DataFrame(y_hat_cds.reshape(n, p), index=df_cds.index, columns=tenors_str)
        basis = np.concatenate(((y_hat_cds - y_hat_zv).reshape(n, p), basis_model._a_t[:, 1] * 2), axis=1)
        df_basis = pd.DataFrame(basis, index=df_cds.index, columns=tenors_str+['LTM'])
        df_basis = filter_on_dates(df_basis, start, end)
        time_line = df_basis.index

        # if model_name == 'NS-ID-VC':
        df_basis.plot(figsize=(20,10))
        plt.tight_layout()
        plt.show()


        #####
        #### MAKE BASIS DRIVERS
        variable_names = ['ML', r'LIBOR(6M)', 'LIBOR(1Y)', 'LIBOR(5Y)', 'LIBOR(10Y)', 'LIBOR(30Y)', 'FL',
                          r'\beta^{CR}$(6M)', r'\beta^{CR}$(1Y)', r'\beta^{CR}$(5Y)', r'\beta^{CR}$(10Y)',r'\beta^{CR}$(30Y)',
                          'DP',
                          'IS'
                          ]
        variables_all = ['Intercept'] + variable_names
        df_X = filter_on_dates(pd.concat([df_bond_idx,
                                          df_libor[['6M', '1Y', '5Y', '10Y', '30Y']],
                                          df_ted_sprd,
                                          df_cpty_risk_betas[['6M', '1Y', '5Y', '10Y', '30Y']],
                                          df_moodys,
                                          df_rv
                                          ], axis=1), start, end).copy()
        df_X.columns = variable_names.copy()

        # titles = ['Market Liquidity', 'Funding Costs', 'Funding Liquidity', 'Counterparty Risk', 'Default Premium',
        #           'Idiosyncratic Sentiment']
        # labels = [r'CMDI', r'LIBOR(10Y)$-$LIBOR(3M)', 'TED Spread', r'$\beta^{CR}$(10Y)$-\beta^{CR}$(6M)',
        #           r"Moody's Baa$-$Aaa", r'CDS(10Y)$-$CDS(6M)']
        # ylables = [r'%', 'bps', 'bps', 'bps', 'bps', 'bps']
        # fig, ax = plt.subplots(figsize=(20, 10), ncols=3, nrows=2, sharex=True)
        # axs = ax.flatten()
        # for ax_ in axs: ax_.axhline(y=0, color=colors[5], label='_nolegend_')
        # i = 0
        # for variable in variable_names:
        #     axs[i].plot(df_X[[variable]].dropna(), color=colors[i + 1], label=labels[i])
        #     axs[i].set_xlim(df_X[[variable]].index.min(), df_X[[variable]].index.max())
        #     axs[i].set_title(titles[i], size=30)
        #     axs[i].set_ylabel(ylables[i])
        #     axs[i].legend(prop={'size': 20})
        #     i += 1
        # fig.autofmt_xdate(rotation=45)
        # plt.tight_layout()
        # # plt.savefig(os.path.join(plotfolder, f'data_{ticker}.pdf'))
        # plt.show()


        # dict_results = load(os.path.join(picklefolder, f'explained_basis_{ticker}_{model_name}.pkl'))
        # dict_results['X'] = df_X.copy()
        # with open(os.path.join(picklefolder, f'explained_basis_{ticker}_{model_name}.pkl'), 'wb') as f:
        #     pickle.dump(dict_results, f)


        df_mkt_liq = filter_on_dates(df_bond_idx.dropna(), start, end).diff().reindex(df_basis.index).bfill().ffill() ### END OF WEEK VARIABLE SO FIRST BAKCWARDS FILLING
        # df_fund_costs = filter_on_dates(df_libor_slope.dropna(), start, end).diff().reindex(df_basis.index).ffill().bfill()
        df_fund_costs = filter_on_dates(df_libor.dropna(), start, end).diff().reindex(df_basis.index).ffill().bfill()
        df_fund_liq = filter_on_dates(df_ted_sprd.dropna(), start, end).diff().reindex(df_basis.index).ffill().bfill()
        df_cpty_risk = filter_on_dates(df_cpty_risk_betas.dropna(), start, end).diff().reindex(df_basis.index).ffill().bfill()
        # df_cpty_risk = filter_on_dates(df_cpty_risk_slope.dropna(), start, end).diff().reindex(df_basis.index).ffill().bfill()
        df_def_prem = filter_on_dates(df_moodys.dropna(), start, end).diff().reindex(df_basis.index).ffill().bfill()
        df_idio_risk = filter_on_dates(df_rv.dropna(), start, end).diff(5).reindex(df_basis.index).ffill().bfill()

        list_X = [df_mkt_liq,
                  # df_fund_costs,
                  df_fund_liq,
                  # df_cpty_risk,
                  df_def_prem,
                  df_idio_risk]
        variable_names = ['ML', 'FL',  'DP', 'IS' ]
        variables_all = ['Intercept'] + variable_names
        term_tenors = [tenors_str,
                       ['6M', '1Y',
                         '3Y'
                        ],
            ['5Y', '7Y', '10Y'], ['15Y', '20Y', '30Y']
        ]
        term_names = ['Full',
                      'Short',
             'Medium', 'Long'
        ]
        list_results_daily = list()
        list_results_daily_sign = list()
        list_results_yearly = list()
        for tenors in term_tenors:
            df_sign = -np.sign(df_basis[tenors])
            df_y_tmp = df_basis[tenors].diff().ffill().bfill().copy()
            df_X_tmp = pd.concat(list_X, axis=1).reindex(df_y_tmp.index).ffill().bfill()
            df_X_tmp[df_X_tmp==0] = np.nan
            df_X_tmp = df_X_tmp.ffill().bfill().copy()
            df_X_tmp.columns = variable_names

            df_X_tmp = df_X_tmp.clip(df_X_tmp.quantile(0.02, axis=0).values, df_X_tmp.quantile(0.98, axis=0).values).copy()
            df_fund_costs = df_fund_costs.clip(df_fund_costs.quantile(0.02, axis=0).values, df_fund_costs.quantile(0.98, axis=0).values).copy()
            df_cpty_risk = df_cpty_risk.clip(df_cpty_risk.quantile(0.02, axis=0).values, df_cpty_risk.quantile(0.98, axis=0).values).copy()
            df_y_tmp = df_y_tmp.clip(df_y_tmp.quantile(0.02, axis=0).values, df_y_tmp.quantile(0.98, axis=0).values).copy()
            dict_X_term = dict()
            dict_X_term['FC'] = df_fund_costs[tenors]
            dict_X_term['CR'] = df_cpty_risk[tenors]


            ### DAILY W/O SIGN ADJ
            rwlsa1 = RollingWindowLeastSquareAnalysis(df_y_tmp, df_X_tmp, dict_X_term)
            rwlsa1.fit(horizon=261, rolling=True)
            list_results_daily.append(rwlsa1)

            ### YEARLY W/O SIGN ADJ
            rwlsa2 = RollingWindowLeastSquareAnalysis(df_y_tmp, df_X_tmp, dict_X_term)
            rwlsa2.fit(rolling=False, period='Y')
            list_results_yearly.append(rwlsa2)

            ### DAILY WITH SIGN ADJ
            rwlsa3 = RollingWindowLeastSquareAnalysis(df_y_tmp, df_X_tmp, dict_X_term)
            rwlsa3.fit(horizon=261, rolling=True, sign=df_sign)
            list_results_daily_sign.append(rwlsa3)


        # dict_results = load(os.path.join(picklefolder, f'explained_basis_{ticker}_{model_name}.pkl'))
        # list_results = dict_results['regressions']
        # df_basis = dict_results['basis']
        # time_line = df_basis.index
        # variable_names = ['ML', 'FC', 'FL', 'CR', 'DP', 'IS']
        # variables_all = ['Intercept'] + variable_names
        # term_names = ['Full', 'Short', 'Medium', 'Long']

        variables_all = ['Const',
                         'ML', 'FC', 'FL',  'CR',
                          'DP',
                          'IS',
                          ]

        variables_all_r2 = ['All',
                            'ML', 'FC', 'FL', 'CR',
                            'DP',
                            'IS',
                            ]

        num_cols = len(term_names)
        m_X = len(variables_all)
        fig1, ax1 = plt.subplots(figsize=(20, 10*1.2), ncols=num_cols, nrows=m_X, sharex=True, sharey='row')
        for ax_ in ax1.flatten():
            ax_.axhline(y=0, color=colors[5], label='_nolegend_')
            ax_.axvline(x=pd.to_datetime('2020-03-01'), color=colors[5], linestyle='dotted', label='_nolegend_')
        for col in range(num_cols):
            for row in range(m_X):
                beta = list_results_daily[col].betas.loc[:, variables_all[row]]
                lb = beta - 1.654 * list_results_daily[col].betas_hac_se.loc[:, variables_all[row]]
                ub = beta + 1.654 * list_results_daily[col].betas_hac_se.loc[:, variables_all[row]]
                ax1[row, col].fill_between(beta.index.values.flatten(), lb.values.flatten().astype(float), ub.values.flatten().astype(float),  alpha=.5, label='_nolegend_', color=colors[row])
                ax1[row, col].plot(beta, color=colors[row], label=fr'$\beta_{{{row+1}}}$({term_names[col]})')
                if col == 0:
                    ax1[row, col].set_ylabel(f'{variables_all[row]}')
                if row == 0:
                    ax1[row, col].set_title(fr'$B$({term_names[col]})', size=30)
        for ax in ax1.flatten():
            ax.set_xlim(time_line.min(), time_line.max())
            ax.legend(prop={'size':15},)
        fig1.autofmt_xdate(rotation=45)
        plt.tight_layout(h_pad=0, w_pad=0,)
        plt.show()
        # plt.savefig(os.path.join(plotfolder, f'coeffs_{ticker}_{model_name}.pdf'))
        #
        ### PLOT RSQUARED CONTRIBUTIONS
        fig2, ax2 = plt.subplots(figsize=(20, 10 * 1.2), ncols=num_cols, nrows=m_X, sharex=True, sharey='row')
        for ax_ in ax2.flatten():
            ax_.axhline(y=0, color=colors[5], label='_nolegend_')
            ax_.axvline(x=pd.to_datetime('2020-03-01'), color=colors[5], linestyle='dotted', label='_nolegend_')

        for col in range(num_cols):
            for row in range(m_X):
                r2 = list_results_daily[col].r2_adj_and_contributions.loc[:, variables_all_r2[row]] * HUNDRED
                print(col, variables_all_r2[row], r2.mean())
                ax2[row, col].plot(r2, color=colors[row])
                if row ==0:
                    ax2[row, col].set_title(r'$R^2$' + f'({term_names[col]})-All', size=25)
                else:
                    ax2[row, col].set_title(r'$+R^2$' + f'({term_names[col]})-{variables_all[row]}', size=25)

                ax2[row, 0].set_ylabel(r'%')

        for ax in ax2.flatten():
            ax.set_xlim(time_line.min(), time_line.max())
        fig2.autofmt_xdate(rotation=45)
        plt.tight_layout(h_pad=0, w_pad=0)
        ax2[0,0].set_ylim(0, 20)
        # plt.show()
        plt.savefig(os.path.join(plotfolder, f'rsrqd_{ticker}_{model_name}.pdf'))

        variables_all_beta = ['Const',
                         'ML', 'FC', 'FL', 'CR',
                         'DP',
                         'IS',
                         ]

        variables_all_r2= ['All',
                              'ML', 'FC', 'FL', 'CR',
                              'DP',
                              'IS',
                              ]

        df_avg_rw_betas_full_period = pd.DataFrame(columns=term_names, index=variables_all_beta)
        df_avg_rw_betas_hac_se_full_period = pd.DataFrame(columns=term_names, index=variables_all_beta)
        df_avg_rw_r2_full_period = pd.DataFrame(columns=term_names, index=variables_all_r2)

        df_avg_rw_betas_stress_period1 = pd.DataFrame(columns=term_names, index=variables_all_beta)
        df_avg_rw_betas_hac_se_stress_period1 = pd.DataFrame(columns=term_names, index=variables_all_beta)
        df_avg_rw_r2_stress_period1 = pd.DataFrame(columns=term_names, index=variables_all_r2)

        df_avg_rw_betas_stress_period2 = pd.DataFrame(columns=term_names, index=variables_all_beta)
        df_avg_rw_betas_hac_se_stress_period2 = pd.DataFrame(columns=term_names, index=variables_all_beta)
        df_avg_rw_r2_stress_period2 = pd.DataFrame(columns=term_names, index=variables_all_r2)

        i = 0
        for tenor in term_names:
            tmp = list_results_daily[i]
            beta = tmp.betas[variables_all_beta].astype(float)
            beta_se = tmp.betas_hac_se[variables_all_beta].astype(float)
            r2 = tmp.r2_adj_and_contributions[variables_all_r2].astype(float) * HUNDRED

            df_avg_rw_betas_full_period.loc[:, tenor] = beta.mean()
            df_avg_rw_betas_hac_se_full_period.loc[:, tenor] = beta_se.mean()
            df_avg_rw_r2_full_period.loc[:, tenor] = r2.mean()

            df_avg_rw_betas_stress_period1.loc[:, tenor] = beta[beta.index.isin(stress_period1)].mean()
            df_avg_rw_betas_hac_se_stress_period1.loc[:, tenor] = beta_se[beta.index.isin(stress_period1)].mean()
            df_avg_rw_r2_stress_period1.loc[:, tenor] = r2[r2.index.isin(stress_period1)].mean()

            df_avg_rw_betas_stress_period2.loc[:, tenor] = beta[beta.index.isin(stress_period2)].mean()
            df_avg_rw_betas_hac_se_stress_period2.loc[:, tenor] = beta_se[beta.index.isin(stress_period2)].mean()
            df_avg_rw_r2_stress_period2.loc[:, tenor] = r2[r2.index.isin(stress_period2)].mean()

            i+=1


        df_rw_betas_full_period = df_avg_rw_betas_full_period.astype(float)
        df_rw_betas_hac_se_full_period = df_avg_rw_betas_hac_se_full_period.astype(float)
        df_rw_r2_full_period = df_avg_rw_r2_full_period.astype(float)

        df_rw_betas_t_stat_full_period = df_rw_betas_full_period / df_rw_betas_hac_se_full_period
        df_rw_betas_full_period = df_rw_betas_full_period.apply(lambda x: truncate(x))
        df_rw_betas_hac_se_full_period = df_rw_betas_hac_se_full_period.apply(lambda x: truncate(x))
        df_rw_r2_full_period = df_rw_r2_full_period.apply(lambda x: truncate(x))

        df_rw_betas_w_asterix_full_period = df_rw_betas_full_period.astype(str) + df_rw_betas_t_stat_full_period.applymap(add_signficance_sign)
        df_rw_betas_w_asterix_full_period = pd.concat([df_rw_betas_w_asterix_full_period, r'\tiny{(' + df_rw_betas_hac_se_full_period.astype(str) + ')}'], axis=0).loc[variables_all]
        df_rw_betas_w_asterix_full_period = pd.concat([df_rw_betas_w_asterix_full_period, df_rw_r2_full_period])

        df_rw_betas_stress1 = df_avg_rw_betas_stress_period1.astype(float)
        df_rw_betas_hac_se_stress1 = df_avg_rw_betas_hac_se_stress_period1.astype(float)
        df_rw_r2_stress1 = df_avg_rw_r2_stress_period1.astype(float)

        df_rw_betas_stress2 = df_avg_rw_betas_stress_period2.astype(float)
        df_rw_betas_hac_se_stress2 = df_avg_rw_betas_hac_se_stress_period2.astype(float)
        df_rw_r2_stress2 = df_avg_rw_r2_stress_period2.astype(float)

        df_rw_betas_t_stat_stress1 = df_rw_betas_stress1 / df_rw_betas_hac_se_stress1
        df_rw_betas_stress1 = df_rw_betas_stress1.apply(lambda x: truncate(x))
        df_rw_betas_hac_se_stress1 = df_rw_betas_hac_se_stress1.apply(lambda x: truncate(x))
        df_rw_r2_stress1 = df_rw_r2_stress1.apply(lambda x: truncate(x))

        df_rw_betas_t_stat_stress2 = df_rw_betas_stress2 / df_rw_betas_hac_se_stress2
        df_rw_betas_stress2 = df_rw_betas_stress2.apply(lambda x: truncate(x))
        df_rw_betas_hac_se_stress2 = df_rw_betas_hac_se_stress2.apply(lambda x: truncate(x))
        df_rw_r2_stress2 = df_rw_r2_stress2.apply(lambda x: truncate(x))

        df_rw_betas_w_asterix_stress1 = df_rw_betas_stress1.astype(str) + df_rw_betas_t_stat_stress1.applymap(add_signficance_sign)
        df_rw_betas_w_asterix_stress1 = pd.concat([df_rw_betas_w_asterix_stress1, r"\tiny{(" + df_rw_betas_hac_se_stress1.astype(str) + ')}'], axis=0).loc[variables_all]
        df_rw_betas_w_asterix_stress1 = pd.concat([df_rw_betas_w_asterix_stress1, df_rw_r2_stress1])

        df_rw_betas_w_asterix_stress2 = df_rw_betas_stress2.astype(str) + df_rw_betas_t_stat_stress2.applymap(add_signficance_sign)
        df_rw_betas_w_asterix_stress2 = pd.concat([df_rw_betas_w_asterix_stress2, r"\tiny{(" + df_rw_betas_hac_se_stress2.astype(str) + ')}'], axis=0).loc[variables_all]
        df_rw_betas_w_asterix_stress2 = pd.concat([df_rw_betas_w_asterix_stress2, df_rw_r2_stress2])

        latex_table = pd.concat([df_rw_betas_w_asterix_full_period, df_rw_betas_w_asterix_stress1, df_rw_betas_w_asterix_stress2], axis=1)
        latex_table.to_latex(os.path.join(tablefolder, f'avg_coeffs_{ticker}_{model_name}.tex'))


        # calculate the correlation matrix and reshape
        df_X_diff = pd.concat(list_X, axis=1)
        df_X_diff.columns = variable_names
        df_corr = pd.DataFrame()
        for year in df_X_diff.index.year.unique():
            tmp = df_X_diff[df_X_diff.index.year.isin([year])]
            tmp.corr()
            tmp = tmp.corr().stack().reset_index()
            tmp.columns = ['FEATURE_1', 'FEATURE_2', f'{year}']
            mask_dups = (tmp[['FEATURE_1', 'FEATURE_2']].apply(frozenset, axis=1).duplicated()) | (tmp['FEATURE_1']==tmp['FEATURE_2'])
            tmp = tmp[~mask_dups]
            tmp.set_index(['FEATURE_1', 'FEATURE_2'], inplace=True)
            df_corr = pd.concat([df_corr, tmp], axis=1)
        df_corr *= HUNDRED
        df_corr.reset_index(inplace=True)
        df_corr['Avg.'] = df_corr.iloc[:, 2:].mean(axis=1)
        df_corr.round(3).to_latex(os.path.join(tablefolder, f'corrmat_{ticker}.tex'), index=False)

        dict_results = dict()
        dict_results['basis'] = df_basis
        dict_results['results_daily'] = list_results_daily
        dict_results['results_yearly'] = list_results_yearly
        dict_results['results_daily_sign'] = list_results_daily_sign
        dict_results['X'] = df_X.copy()

        # with open(os.path.join(picklefolder, f'explained_basis_{ticker}_{model_name}.pkl'), 'wb') as f:
        #     pickle.dump(dict_results, f)

