import numpy as np
from datetime import datetime
import pandas as pd


class ImmMaturityCalculator:
    def __init__(self, trade_dates: pd.DatetimeIndex, tenors: np.array):
        self.trade_dates = trade_dates
        self.tenors = tenors

        self._MONTHS = 12
        self._DAYS = 360
        self._QUARTERS = 4
        self._MAR = 3
        self._JUN = 6
        self._SEP = 9
        self._DEC = 12
        self._first_roll_new_convention = pd.to_datetime('2015-12-20')
        self._start_first_new_convention_imm_windows = pd.to_datetime('2015-09-20')

        self.start_year = self.trade_dates.min().year -1
        self.end_year = self.trade_dates.max().year
        self.range_years = self.end_year - self.start_year + self.tenors.max() + 1
        self.start_date = datetime(year=self.start_year, day=1, month=1)
        self.imm_dates = (pd.date_range(start=self.start_date, freq='Q', periods=self.range_years * self._QUARTERS)
                          + pd.DateOffset(days=20)
                          - pd.DateOffset(months=1))

        tmp = self.imm_dates.copy()
        roll_dates_old = tmp[(tmp < self._first_roll_new_convention)]
        roll_dates_new = tmp[(tmp >= self._first_roll_new_convention)]
        self.roll_dates = roll_dates_old.union(roll_dates_new[roll_dates_new.month.isin([6, 12])])

    def find_imm_trading_window(self, trade_date):
        window_start = self.imm_dates[self.imm_dates < trade_date][-1]
        window_end = self.imm_dates[self.imm_dates >= trade_date][0] - pd.DateOffset(days=1)
        return window_start, window_end

    def find_maturity_date(self, trade_date: pd.Timestamp, tenor:float):
        use_new_convention = trade_date >= self._first_roll_new_convention
        window_start, window_end = self.find_imm_trading_window(trade_date)
        next_imm_date = self.imm_dates[self.imm_dates >= trade_date][0]
        duration = pd.DateOffset(months=tenor * self._MONTHS)

        if use_new_convention:
            if (window_start.month == self._SEP or window_start.month == self._MAR) and window_start.day >= 20:
                maturity_date = window_end + duration
            else:
                maturity_date = window_start + duration
        else:
            maturity_date = next_imm_date + duration

        ### enforce first window
        if window_start == self._start_first_new_convention_imm_windows:
            maturity_date = self._first_roll_new_convention + duration

        return maturity_date

    def compute_time_to_maturity(self, colnames):
        maturity_matrix = np.zeros((self.trade_dates.shape[0], self.tenors.shape[0]))
        i = 0
        for trade_date in self.trade_dates:
            j = 0
            for tenor in self.tenors.flatten():
                maturity_date = self.find_maturity_date(trade_date, tenor)
                time_to_maturity = ((maturity_date - trade_date).days - 1) / self._DAYS
                maturity_matrix[i, j] = time_to_maturity
                j += 1
            i += 1
        df_maturity = pd.DataFrame(maturity_matrix, index=self.trade_dates)
        df_maturity.columns = colnames
        return df_maturity

#
# ##########################
# t = pd.to_datetime('2016-12-17')
# timeline = pd.DataFrame(index=[t]).index
# tenors = np.array([0.5, 1, 3])
# calculator = ImmMaturityCalculator(timeline, tenors)
# print('IMM TRADING WINDOW:', calculator.find_imm_trading_window(t))
# print('IMM TERMINATION DATE:', calculator.find_maturity_date(t, 3))

# import os
# import matplotlib.pyplot as plt
# from pathlib import Path
# from config.config_utils import filter_on_dates
# ### CONFIG
# thisfolder = Path(os.path.dirname(os.path.realpath(__file__)))
# basefolder = thisfolder .parent
# datafolder = os.path.join(basefolder, 'data_storage')
#
# ### IMPORT CDS AND Z-SPREAD INDEX DATA
# itraxx_name = 'iTraxx Eur Sr Finls'
# # itraxx_name = 'CDXNAIG'
# iboxx_name = 'iBoxx € Financials A'
#
# cols_to_drop=[#'iBoxx € Financials',
#               'iBoxx € Financials A 10+']
# ###
#
# start = '2011'
# end = '2021'
# itraxx = filter_on_dates(pd.read_csv(os.path.join(datafolder, 'iTraxx', f'{itraxx_name}.csv'), sep=';')[['Date', '5Y', '10Y']], start, end).ffill().bfill()
# imm = ImmMaturityCalculatorNew(itraxx.index, tenors=np.array([.5, 5, 30]).reshape(3, 1))
# itraxx_ttm = imm.compute_time_to_maturity(colnames=['~6M', '~5Y', '~30Y']).ffill().bfill()
#
#
#
#
# import numpy as np
# import matplotlib.pyplot as plt
# from plotting_tools.set_plotting_theme import set_theme, colors, diverge_map
# from config.config_utils import import_spread_data
# from config.config import  import_spread_args
# set_theme()
#
# cm = diverge_map(high=colors[2], low=colors[0])
#
# import string
# import random
# def id_generator(size=6, chars=string.ascii_uppercase + string.digits):
#      return ''.join(random.choice(chars) for _ in range(size))
#
# fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10,10), sharex=True)
# fig.subplots_adjust(hspace=0.1)
# ax3.plot(itraxx_ttm.index, itraxx_ttm['~6M'].values, color=cm(0.5/30))
# ax2.plot(itraxx_ttm.index, itraxx_ttm['~5Y'].values, color=cm(5/30))
# ax1.plot(itraxx_ttm.index, itraxx_ttm['~30Y'].values, color=cm(30/30))
#
# ax1.set_ylim(29, 31)  # outliers only
# ax2.set_ylim(4, 6)  # outliers only
# ax3.set_ylim(0, 1)  # most of the data
#
# ax1.spines.bottom.set_visible(False)
# ax2.spines.bottom.set_visible(False)
# ax2.spines.top.set_visible(False)
# ax3.spines.top.set_visible(False)
# ax1.get_xaxis().set_visible(False)
# ax2.get_xaxis().set_visible(False)
#
# d = .5  # proportion of vertical to horizontal extent of the slanted line
# kwargs = dict(marker=[(-1, -d), (1, d)], markersize=12, linestyle="none", color='k', mec='k', mew=1, clip_on=False)
# ax1.plot([0, 1], [0, 0], transform=ax1.transAxes, **kwargs)
# ax2.plot([0, 1], [0, 0], transform=ax2.transAxes, **kwargs)
# ax2.plot([0, 1], [1, 1], transform=ax2.transAxes, **kwargs)
# ax3.plot([0, 1], [1, 1], transform=ax3.transAxes, **kwargs)
# ax3.set_xlim(pd.to_datetime('20110101'),pd.to_datetime('20201231'))
# plt.tight_layout()
# plt.show()
#
#
# df_cds, df_cds_ttm, df_zv, df_zv_ttm, n_train = import_spread_data('Bk of America Corp', *import_spread_args)
# timeline = pd.date_range(start='2009', end='2021', freq='60min')
# bond_ttms = pd.DataFrame(index=timeline)
# n_bonds = 20
# maturities = [.5, 3, 5, 5, 5, 10, 10, 20, 20, 30]
# sample_ttms = np.random.choice(maturities, n_bonds)
# sample_start = np.random.choice(timeline, n_bonds)
# fig, ax = plt.subplots(figsize=(10,10))
# for i in range(len(df_zv_ttm.columns)):
#     ax.scatter(df_zv.index, df_zv_ttm.iloc[:, i], s=2,
#                c=df_zv_ttm.iloc[:, i].values, cmap=cm, label='_nolegend_',  vmin=0., vmax=30)
#
# ax.set_xlim(pd.to_datetime('20110101'),pd.to_datetime('20201231'))
# plt.tight_layout()
# plt.show()
#
#
# timeline = pd.date_range(start='2009', end='2021', freq='60min')
# bond_ttms = pd.DataFrame(index=timeline)
# n_bonds = 20
# maturities = [1, 5, 5, 10, 10, 10, 10, 10, 30]
# sample_ttms = np.random.choice(maturities, n_bonds)
# sample_start = np.random.choice(timeline, n_bonds)
# fig, ax = plt.subplots(figsize=(10,10))
# for i in range(n_bonds):
#     tau = sample_ttms[i]
#     t1 = sample_start[i]
#     tn = t1 + pd.DateOffset(months=tau*12)
#     x = pd.date_range(start=t1, end=tn, freq='60min')
#     y = np.linspace(tau, 0, len(x), endpoint=True)
#     ax.scatter(x, y, s=2, c=y, cmap=cm, label='_nolegend_', vmin=0.5, vmax=30)
#
#     annotate = np.random.choice([True, False, False, False, False])
#     if annotate and i < 10:
#         ax.annotate('ISIN-'+id_generator(3), (x[0], y[0]))
#     i += 1
#
# ax.set_xlim(pd.to_datetime('20110101'),pd.to_datetime('20201231'))
# plt.tight_layout()
# plt.show()
