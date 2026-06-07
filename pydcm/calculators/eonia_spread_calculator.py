import numpy as np
import pandas as pd
from scipy.interpolate import interp1d


class RatesReader:
    def __init__(self, rates: pd.DataFrame, ticker: str='EONIA'):
        self.rates = rates
        self.ticker = ticker

    def _process_rates(self):
        DAYS = 365
        HUNDRED = 100
        svar_rates = self.rates
        df_rates = svar_rates[svar_rates['Index'] == self.ticker].pivot(index='AsOfDate', columns='Days', values='Rate')

        df_rates.index = pd.to_datetime(df_rates.index, format='%d/%m/%Y')
        df_rates.sort_index(inplace=True)
        df_rates.columns = df_rates.columns.values / DAYS
        self.df_rates = df_rates / HUNDRED

    def _build_curve(self, rates: pd.DataFrame, tenors):
        maturities = rates.columns
        n_tenors = len(tenors)
        df = pd.DataFrame(index=rates.index, columns=tenors)
        for date in df.index:
            rates_tmp = rates[rates.index == date].values.flatten()
            loc = np.invert(np.isnan(rates_tmp))
            interpolator = interp1d(x=maturities[loc], y=rates_tmp[loc])
            df_tmp = pd.DataFrame(interpolator(tenors).reshape(1, n_tenors), index=[date], columns=tenors)
            df = pd.concat([df, df_tmp], axis=0)
        return df

    def build_curves(self, maturities, labels):
        self._process_rates()
        df_curves = self._build_curve(self.df_rates, maturities.flatten()).dropna()
        df_curves.columns = labels
        return df_curves



