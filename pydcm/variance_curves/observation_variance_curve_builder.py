import numpy as np
from scipy.interpolate import interp1d


class TVPObservationVarianceCurveBuilder:
    def __init__(self, maturities: np.array=None, variance_pillars: np.array=None,
                 cds_maturities: np.array=None, z_maturities: np.array=None,
                 variance_pillars_cds: np.array=None, variance_pillars_z: np.array=None):
        self.maturities = maturities
        self.variance_pillars = variance_pillars
        self.cds_maturities = cds_maturities
        self.z_maturities = z_maturities
        self.variance_pillars_cds = variance_pillars_cds
        self.variance_pillars_z = variance_pillars_z
        self._seperate = False if self.variance_pillars is not None else True
        self._n_pillars = self.variance_pillars.shape[0] if not self._seperate else (self.variance_pillars_cds.shape[0]
                                                                                     + self.variance_pillars_z.shape[0])
        self._variance_curves = None

    @staticmethod
    def diagonalize(A: np.array):
        b = np.zeros((A.shape[0], A.shape[1], A.shape[1]), dtype=np.float64)
        diag = np.arange(A.shape[1])
        b[:, diag, diag] = A
        return b

    def build_tvp_H(self, variances: np.array):
        if self._seperate:
            n_pillars_cds = self.variance_pillars_cds.shape[0]
            n_pillars_z = self.variance_pillars_z.shape[0]
            interpolator_cds = interp1d(self.variance_pillars_cds.flatten(), variances[:n_pillars_cds].flatten(), fill_value='extrapolate')
            interpolator_z = interp1d(self.variance_pillars_z.flatten(), variances[n_pillars_cds:].flatten(), fill_value='extrapolate')
            h_cds = interpolator_cds(self.cds_maturities)
            h_z = interpolator_z(self.z_maturities)
            h = np.concatenate((h_cds, h_z), axis=1)

            self._variance_curves = [np.concatenate((self.variance_pillars_cds, variances[:n_pillars_cds].reshape(n_pillars_cds,1)), axis=1),
                                    np.concatenate((self.variance_pillars_z, variances[n_pillars_cds:].reshape(n_pillars_z,1)), axis=1)]
        else:
            interpolator = interp1d(self.variance_pillars.flatten(), variances.flatten(), fill_value='extrapolate')
            h = interpolator(self.maturities)
            self._variance_curves = [np.concatenate((self.variance_pillars, variances), axis=1)]

        H = self.diagonalize(h)
        return H


# import os
# from pathlib import Path
# import numpy as np
# from numpy.linalg import pinv as inv
# import pandas as pd
# import matplotlib.pyplot as plt
# from plotting_tools.set_plotting_theme import set_theme, colors
# from scipy.interpolate import UnivariateSpline
# from data_utils.cds_imm_maturity_calculator import ImmMaturityCalculator
# from design_matrices.design_matrix_builder import DesignMatrixBuilder
# from models.dynamic_curve_models import DynamicCurveModels
# from scipy.optimize import minimize, approx_fprime
#
#
# ### HELPER FUNCTIONS
# def filter_on_dates(df, start, end):
#     df['Date'] = pd.to_datetime(df['Date'], format='%Y-%m-%d')
#     df.set_index('Date', inplace=True)
#     df = df[df.index >= start]
#     df = df[df.index < end]
#     return df
#
# def filter_spreads(df_cds, df_cds_ttm, df_bzs, df_bzs_ttm, ttm_min=1/12, ttm_max=30, min_obs=100, remove_negative=True):
#     ## FILTER Z-SPREADS ON TTM
#     loc = df_bzs_ttm < ttm_min
#     df_bzs[loc] = np.nan
#     loc = df_bzs_ttm > ttm_max
#     df_bzs[loc] = np.nan
#
#     ## FILTER NEGATIVE Z-SPREAD
#     if remove_negative:
#         loc = df_bzs < 0.
#         df_bzs[loc] = np.nan
#
#     ## ASSERT SAME COLUMN ORDER
#     df_bzs.dropna(axis=1, thresh=min_obs, inplace=True)
#     cols = df_bzs.columns
#     df_bzs = df_bzs[cols]
#     df_bzs_ttm = df_bzs_ttm[cols]
#
#     ## PUT NANs AT PLACES in TTMS WHERE SPREADS ARE NANS AND VICE-VERSA
#     loc = df_cds.isna()
#     df_cds_ttm[loc] = np.nan
#     loc = df_cds_ttm.isna()
#     df_cds[loc] = np.nan
#
#     loc = df_bzs.isna()
#     df_bzs_ttm[loc] = np.nan
#     loc = df_bzs_ttm.isna()
#     df_bzs[loc] = np.nan
#
#     ## MAKE EQUAL SIZE
#     df_bzs = df_bzs.reindex(df_cds.index)
#     df_bzs_ttm = df_bzs_ttm.reindex(df_cds.index)
#     return df_cds, df_cds_ttm, df_bzs, df_bzs_ttm
#
# def duplicates(arr):
#     result, uniques = [], []
#     for elem in arr:
#         if elem in uniques:
#             result.append(True)
#         else:
#             result.append(False)
#             uniques.append(elem)
#     return result
#
# ### CONFIG
# set_theme()
# thisfolder = Path(os.path.dirname(os.path.realpath(__file__)))
# basefolder = thisfolder .parent
# datafolder = os.path.join(basefolder, 'data_storage')
# plotfolder = os.path.join(basefolder, 'plot_folder')
#
# start = '2011'
# end = '2021'
# name = 'ING Groep NV'
# # name = 'JPMorgan Chase & Co'
#
# min_ttm = 1/12
# max_ttm = 30
# min_samples = 100
# n_ttm = 1000
# ttm = np.linspace(1/12, 30, 1000).reshape(1, n_ttm)
#
# DAYS = 360
# MONTHS = 12
# pillars = np.array([0.5, 1, 3, 5, 7, 10, 15, 20, 30]).reshape(9, 1)
# maturity_buckets = [((30-1)/DAYS,  6/MONTHS), (6/MONTHS, 1),
#                     (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7),
#                     (7, 8),
#                     (8, 9),
#                     (7, 10),
#                     (10, 15), (15, 20), (20, 25), (25, 31)]
#
# z_spread_ttm_correction = 365 / DAYS
#
# ### IMPORT AND FILTER
# df_cds = filter_on_dates(pd.read_csv(os.path.join(datafolder, 'CDS', f'{name}.csv'), sep=';'), start, end).drop(['Region', 'Sector', 'Rating'], axis=1)
# imm = ImmMaturityCalculator(df_cds.index, tenors=pillars)
# df_cds_ttm = imm.compute_time_to_maturity(colnames=df_cds.columns)
# df_bzs = filter_on_dates(pd.read_csv(os.path.join(datafolder, 'other', f'{name}_ZSpreads.csv'), sep=';'), start, end)
# df_bzs_ttm = filter_on_dates(pd.read_csv(os.path.join(datafolder, 'other', f'{name}_MaturityYears.csv'), sep=';'), start, end) * z_spread_ttm_correction
#
# df_cds, df_cds_ttm, df_bzs, df_bzs_ttm = filter_spreads(df_cds, df_cds_ttm, df_bzs, df_bzs_ttm,
#                                                         ttm_min=1/12, ttm_max=30, min_obs=100, remove_negative=True)
#
# y_cds = df_cds.values
# y_bzs = df_bzs.values
# p_cds = y_cds.shape[1]
# p_bzs = y_bzs.shape[1]
# cds_ttm = df_cds_ttm.values
# bzs_ttm = df_bzs_ttm.values
#
# y = np.concatenate((y_cds, y_bzs), axis=1)
# n, p = y.shape
#
# pd.DataFrame(y).plot(figsize=(20,10), style='.', legend=False)
# plt.tight_layout()
# plt.show()
#
# y = y.reshape(n,p,1) * 100
#
# pillars_cds = np.array([0.5, 1, 3, 5, 7, 10, 15, 20, 30]).reshape(9, 1)
# pillars_z = np.array([1/12, 0.5, 1, 3, 5, 7, 10, 15, 20, 30]).reshape(10, 1)
# variances = np.arange(1, 20).reshape(19,1)
# tvovb = TimeVaryingObservationVarianceBuilder(cds_maturities=cds_ttm, z_maturities=bzs_ttm,
#                                               pillars_cds=pillars_cds, pillars_z=pillars_z)
# from time import time
# start = time()
# M = 1000
# for i in range(M):
#     tvovb.build_tvp_H(variances)
# end = time()
# print((end-start))
# print((end-start)/M)
#
# pillars = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9]).reshape(9,1)
# tvovb = TimeVaryingObservationVarianceBuilder(maturities=np.concatenate((cds_ttm,bzs_ttm), axis=1)-1,
#                                               pillars=pillars)
# H = tvovb.build_tvp_H(variances[:9])




