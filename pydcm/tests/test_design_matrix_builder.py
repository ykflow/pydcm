import os
from pathlib import Path
import numpy as np
import pandas as pd
from design_matrices.design_matrix_builder import DesignMatrixBuilder
from calculators.depreciated.cds_imm_maturity_calculator import ImmMaturityCalculator


### HELPER FUNCTIONS
def filter_on_dates(df, start, end):
    df['Date'] = pd.to_datetime(df['Date'], format='%Y-%m-%d')
    df.set_index('Date', inplace=True)
    df = df[df.index >= start]
    df = df[df.index < end]
    return df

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
thisfolder = Path(os.path.dirname(os.path.realpath(__file__)))
basefolder = thisfolder .parent
datafolder = os.path.join(basefolder, 'data_storage')
plotfolder = os.path.join(basefolder, 'plot_folder')

start = '2011'
end = '2021'
# name = 'ING Groep NV'
name = 'JPMorgan Chase & Co'
df_cds = filter_on_dates(pd.read_csv(os.path.join(datafolder, 'CDS', f'{name}.csv'), sep=';'), start, end).drop(['Region', 'Sector', 'Rating'], axis=1)
df_bzs = filter_on_dates(pd.read_csv(os.path.join(datafolder, 'ZSpreads', f'{name}_ZSpreads.csv'), sep=';'), start, end)
df_bzs_ttm = filter_on_dates(pd.read_csv(os.path.join(datafolder, 'ZSpreads', f'{name}_MaturityYears.csv'), sep=';'), start, end)

overlapping_index = np.intersect1d(df_cds.index, df_bzs.index)
df_cds = df_cds[df_cds.index.isin(overlapping_index)]
df_bzs = df_bzs[df_bzs.index.isin(overlapping_index)]
df_bzs_ttm = df_bzs_ttm[df_bzs_ttm.index.isin(overlapping_index)]

loc = df_bzs_ttm < 1/12
df_bzs[loc] = np.nan
df_bzs_ttm[loc] = np.nan

loc = df_bzs_ttm > 30
df_bzs[loc] = np.nan
df_bzs_ttm[loc] = np.nan

df_bzs.dropna(axis=1, thresh=100, inplace=True)
cols = df_bzs.columns
df_bzs_ttm = df_bzs_ttm[cols]

date = '20190201'
p_cds = df_cds.shape[1]
p_bzs = df_bzs.shape[1]
p = p_cds + p_bzs

cds_tenors = np.array([0.5, 1, 3, 5, 7, 10, 15, 20, 30]).reshape(p_cds,1).T
cds_spreads = df_cds[df_cds.index == date].values.reshape(p_cds,1)
z_spreads_ttm = df_bzs_ttm[df_bzs_ttm.index == date].values.reshape(p_bzs, 1).T
z_spreads = df_bzs[df_bzs.index == date].values.reshape(p_bzs, 1)

DAYS = 360
MONTHS = 12
maturity_buckets = [((30-1)/DAYS,  6/MONTHS), (6/MONTHS, 1),
                    (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7),
                    (7, 8),
                    (8, 9),
                    (9, 10),
                    (10, 15), (15, 20), (20, 25), (25, 31)]

### NEAREST NEIGHBOR
dmb = DesignMatrixBuilder(cds_spreads, cds_tenors, z_spreads, z_spreads_ttm)
dmb.specify_design_matrix(
    nelson_siegel=True,
                          add_simple_spline_3_factor=True,
                          seperate_curves=True,
                          add_pw_nearest=True,
                          add_pw_buckets=True,
                          add_pw_linear=True,
                          pillars=cds_tenors.T,
                          buckets=maturity_buckets,
                          lmbda1=np.exp(-1.5), lmbda2=np.exp(-1.5),
                          tau1=1/12, tau2=15, tau3=30)
Z = dmb.build_design_matrix()
Z


imm = ImmMaturityCalculator(df_cds.index, tenors=cds_tenors.T)
df_cds_ttm = imm.compute_time_to_maturity(colnames=df_cds.columns)



dmb = DesignMatrixBuilder(df_cds.values, df_cds_ttm.values, df_bzs.values, df_bzs_ttm.values)
dmb.specify_design_matrix(
    nelson_siegel=True,
                          add_simple_spline_3_factor=True,
                          seperate_curves=True,
                          add_pw_nearest=True,
                          add_pw_buckets=True,
                          add_pw_linear=True,
                          pillars=cds_tenors.T,
                          buckets=maturity_buckets,
                          lmbda1=np.exp(-1.5), lmbda2=np.exp(-1.5),
                          tau1=1/12, tau2=15, tau3=30)
Z = dmb.build_design_matrix()
Z


