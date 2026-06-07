from design_matrices.piecewise_linear import PieceWiseLinearDesignMatrix
from numpy.linalg import pinv


class PiecewiseLinearInterpolationModel:
    def __init__(self, y, x, knots):
        self.y = y
        self.x = x
        self.knots = knots

    def fit(self):
        design = PieceWiseLinearDesignMatrix(pillars=self.knots, maturity_matrix=self.x)
        Z = design.make_design_matrix()
        n, p, _ = Z.shape
        Z = np.concatenate(((np.ones((n, p, 1))), Z), axis=2)
        n, p, m = Z.shape

        self._alpha = np.zeros((n,m,1))
        for t in range(n):
            y_tmp = np.copy(self.y[t])
            is_na = np.isnan(y_tmp).flatten()
            y_tmp[is_na] = 0.
            W = np.eye(p)[np.invert(is_na)]
            yx = W @ y_tmp
            Zx = W @ Z[t]
            self._alpha[t] = pinv(Zx.T @ Zx) @ Zx.T @ yx

    def predict(self, x):
        design = PieceWiseLinearDesignMatrix(pillars=self.knots, maturity_matrix=x)
        Z_hat = design.make_design_matrix()
        n, p, _ = Z_hat.shape
        Z_hat = np.concatenate(((np.ones((n, p, 1))), Z_hat), axis=2)
        n, p, m = Z_hat.shape

        y_hat = np.zeros((n, p, 1))
        for t in range(n):
            y_hat[t] = Z_hat[t] @ self._alpha[t]

        return y_hat



#### TEST
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from plotting_tools.set_plotting_theme import set_theme
from calculators.depreciated.cds_imm_maturity_calculator import ImmMaturityCalculator


### HELPER FUNCTIONS
def filter_on_dates(df, start, end):
    df['Date'] = pd.to_datetime(df['Date'], format='%Y-%m-%d')
    df.set_index('Date', inplace=True)
    df = df[df.index >= start]
    df = df[df.index < end]
    return df

def filter_spreads(df_cds, df_cds_ttm, df_bzs, df_bzs_ttm, ttm_min=1/12, ttm_max=30, min_obs=100, remove_negative=True):
    ## FILTER Z-SPREADS ON TTM
    loc = df_bzs_ttm < ttm_min
    df_bzs[loc] = np.nan
    loc = df_bzs_ttm > ttm_max
    df_bzs[loc] = np.nan

    ## FILTER NEGATIVE Z-SPREAD
    if remove_negative:
        loc = df_bzs < 0.
        df_bzs[loc] = np.nan

    ## ASSERT SAME COLUMN ORDER
    df_bzs.dropna(axis=1, thresh=min_obs, inplace=True)
    cols = df_bzs.columns
    df_bzs = df_bzs[cols]
    df_bzs_ttm = df_bzs_ttm[cols]

    ## PUT NANs AT PLACES in TTMS WHERE SPREADS ARE NANS AND VICE-VERSA
    loc = df_cds.isna()
    df_cds_ttm[loc] = np.nan
    loc = df_cds_ttm.isna()
    df_cds[loc] = np.nan

    loc = df_bzs.isna()
    df_bzs_ttm[loc] = np.nan
    loc = df_bzs_ttm.isna()
    df_bzs[loc] = np.nan

    ## MAKE EQUAL SIZE
    df_bzs = df_bzs.reindex(df_cds.index)
    df_bzs_ttm = df_bzs_ttm.reindex(df_cds.index)
    return df_cds, df_cds_ttm, df_bzs, df_bzs_ttm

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
name = 'ING Groep NV'
# name = 'JPMorgan Chase & Co'

min_ttm = 1/12
max_ttm = 30
min_samples = 100
n_ttm = 1000
ttm = np.linspace(1/12, 30, 1000).reshape(1, n_ttm)

DAYS = 360
MONTHS = 12
pillars = np.array([0.5, 1, 3, 5, 7, 10, 15, 20, 30]).reshape(9, 1)
knots = np.array([1, 5, 10, 15]).reshape(4, 1)
maturity_buckets = [((30-1)/DAYS,  6/MONTHS), (6/MONTHS, 1),
                    (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7),
                    (7, 8),
                    (8, 9),
                    (7, 10),
                    (10, 15), (15, 20), (20, 25), (25, 31)]

z_spread_ttm_correction = 365 / DAYS

### IMPORT AND FILTER
df_cds = filter_on_dates(pd.read_csv(os.path.join(datafolder, 'CDS', f'{name}.csv'), sep=';'), start, end).drop(['Region', 'Sector', 'Rating'], axis=1)
imm = ImmMaturityCalculator(df_cds.index, tenors=pillars)
df_cds_ttm = imm.compute_time_to_maturity(colnames=df_cds.columns)
df_bzs = filter_on_dates(pd.read_csv(os.path.join(datafolder, 'ZSpreads', f'{name}_ZSpreads.csv'), sep=';'), start, end)
df_bzs_ttm = filter_on_dates(pd.read_csv(os.path.join(datafolder, 'ZSpreads', f'{name}_MaturityYears.csv'), sep=';'), start, end) * z_spread_ttm_correction

df_cds, df_cds_ttm, df_bzs, df_bzs_ttm = filter_spreads(df_cds, df_cds_ttm, df_bzs, df_bzs_ttm,
                                                        ttm_min=1/12, ttm_max=30, min_obs=100, remove_negative=True)

y_cds = df_cds.values
y_bzs = df_bzs.values
p_cds = y_cds.shape[1]
p_bzs = y_bzs.shape[1]
cds_ttm = df_cds_ttm.values
bzs_ttm = df_bzs_ttm.values
n = y_cds.shape[0]


model = PiecewiseLinearInterpolationModel(y_cds.reshape(n,p_cds,1)*100, x=cds_ttm, knots=knots)
model.fit()
y_hat = model.predict(x=np.ones((n,1)) * knots.T)

pd.DataFrame(y_hat.reshape(n,knots.shape[0]), columns=knots.flatten()).plot(figsize=(20,10))
plt.show()
