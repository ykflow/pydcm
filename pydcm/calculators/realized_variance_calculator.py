import numpy as np
from datetime import datetime
import pandas as pd


class RealizedVarianceCalculator:
    def __init__(self, prices: pd.DataFrame):
        self.prices = prices
        self._time_col = 'itime'
        self.data = pd.DataFrame
        self._trading_start = '09:30'
        self._trading_end = '16:00'
        self._drop_days = ['2013-06-06']

    def _process_time_stamps(self):
        self.prices['TIMESTAMP'] = self.prices['DATE'] + ' ' + self.prices[self._time_col]
        self.prices['TIMESTAMP'] = pd.to_datetime(self.prices['TIMESTAMP'], format='%d%b%Y %H:%M:%S')
        self.prices.set_index('TIMESTAMP', inplace=True)

    def _process_prices(self):
        self.prices['MIDPRICE'] = (self.prices['iprice'] + self.prices['oprice'])/2

    def _filter_on_trading_window(self):
        self.prices = self.prices.between_time(self._trading_start, self._trading_end)

    def _pivot_by_tickers(self):
        self.prices = self.prices.pivot(columns='SYMBOL', values='MIDPRICE')

    def _compute_intra_daily_log_returns(self):
        self.prices.sort_index(inplace=True)
        self.prices = np.log(self.prices).groupby(by=self.prices.index.date).diff()

    def _compute_intra_daily_squared_returns(self):
        self.prices.sort_index(inplace=True)
        self.prices = np.square(self.prices).groupby(by=self.prices.index.date).sum()
        self.prices.index = pd.to_datetime(self.prices.index)
        return self.prices[~self.prices.index.isin(self._drop_days)]

    def compute(self):
        self._process_time_stamps()
        self._process_prices()
        self._filter_on_trading_window()
        self._pivot_by_tickers()
        self._compute_intra_daily_log_returns()
        self.data = self._compute_intra_daily_squared_returns()

