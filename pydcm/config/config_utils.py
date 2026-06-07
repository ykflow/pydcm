import os
import numpy as np
import pandas as pd
from calculators.cds_imm_maturity_calculator import ImmMaturityCalculator
from models.dynamic_curve_models import DynamicCurveModels


### HELPER FUNCTIONS
def filter_on_dates(df, start, end):
    try:
        df['Date'] = pd.to_datetime(df['Date'], format='%Y-%m-%d')
        df.set_index('Date', inplace=True)
    except:
        pass
    df = df[df.index >= start]
    df = df[df.index < end]
    return df


def has_consecutive_negatives(series, ncons):
    count = 0
    for val in series:
        if val <= 0:
            count +=1
            if count >=ncons:
                return True
        else:
            count = 0
    return False
def filter_spreads(df_cds, df_cds_ttm, df_bzs, df_bzs_ttm, train_end: str, ttm_min=1/12, ttm_max=30., min_obs=100, remove_negative=True, rm_before=False):

    if rm_before:
        ## FILTER NEGATIVE Z-SPREAD
        if remove_negative:
            # erratic_series = df_bzs.apply(has_consecutive_negatives, ncons=3).values
            # erratic_series = (df_bzs < 0.).sum(axis=0) > 2
            erratic_series = (df_bzs < 0.).sum(axis=0) > 0#((df_bzs < 0.).sum(axis=0)/ np.invert(df_bzs.isna()).sum(axis=0))* 100 > 1
            df_bzs.iloc[:, erratic_series] = np.nan

    ## FILTER Z-SPREADS ON TTM
    loc = df_bzs_ttm < ttm_min
    df_bzs[loc] = np.nan
    loc = df_bzs_ttm > ttm_max
    df_bzs[loc] = np.nan

    if not rm_before:
        if remove_negative:
            erratic_series  = (df_bzs < 0.).sum(axis=0) > 0
            df_bzs.iloc[:, erratic_series] = np.nan

    loc = df_bzs <= 0.
    df_bzs[loc] = np.nan

    ## ASSERT SAME COLUMN ORDER
    cols = df_bzs[df_bzs.index < train_end].dropna(axis=1, thresh=min_obs).columns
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

    ## MAKE EQUAL SIZE AND RETURN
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

def remove_erratic_data_point(df, df_ttm, start, end, lower, upper):
    range_cols = np.arange(len(df.columns))
    loc_period = ((df.index >= start) & (df.index <= end))

    loc_cols = range_cols[((df.iloc[loc_period] >= lower) & (df.iloc[loc_period] <= upper)).sum() > 0]
    df.iloc[loc_period, loc_cols] = np.nan
    df_ttm.iloc[loc_period, loc_cols] = np.nan
    return df, df_ttm

def import_spread_data(firm_name: str, datafolder: os.path, start: str, train_end: str, end: str, min_ttm: float,
                       max_ttm: float, min_obs: int, cds_cols: list, cds_tenors: np.array,
                       remove_negative_zspreads: bool):

    z_spread_ttm_correction = 365/360  ## from ACT/365 to ACT/360
    ### IMPORT AND FILTER
    df_cds = filter_on_dates(pd.read_csv(os.path.join(datafolder, 'CDS', f'{firm_name}.csv'), sep=';')[cds_cols], start, end)
    imm = ImmMaturityCalculator(df_cds.index, tenors=cds_tenors)
    df_cds_ttm = imm.compute_time_to_maturity(colnames=df_cds.columns)
    df_zv = filter_on_dates(pd.read_csv(os.path.join(datafolder, 'ZSpreads', f'{firm_name}_ZSpreads.csv'), sep=';'), start, end)
    df_zv_ttm = filter_on_dates(pd.read_csv(os.path.join(datafolder, 'ZSpreads', f'{firm_name}_MaturityYears.csv'), sep=';'), start, end) * z_spread_ttm_correction

    df_cds, df_cds_ttm, df_zv, df_zv_ttm = filter_spreads(df_cds, df_cds_ttm, df_zv, df_zv_ttm, train_end,
                                                          ttm_min=min_ttm,
                                                          ttm_max=max_ttm,
                                                          min_obs=min_obs, remove_negative=remove_negative_zspreads,
                                                          rm_before=True)
    # if firm_name == 'BNP Paribas':
    #     df_zv, df_zv_ttm = remove_erratic_data_point(df_zv, df_zv_ttm, '2011-01', '2011-04', lower=2.5, upper=4, )


    df_zv, df_zv_ttm = remove_erratic_data_point(df_zv, df_zv_ttm, '2015-07-12', '2015-08-20', lower=0, upper=.5, )

    ## remove problematic ISIN codes
    if firm_name == 'Bk of America Corp':
        cols = ['US06051GFZ72']
        df_zv.drop(columns=cols, inplace=True)
        df_zv_ttm.drop(columns=cols, inplace=True)
    if firm_name == 'Goldman Sachs Gp Inc':
        cols = ['US38141GWC40', 'US38145GAG55']
        df_zv.drop(columns=cols, inplace=True)
        df_zv_ttm.drop(columns=cols, inplace=True)
    if firm_name == 'JPMorgan Chase & Co':
        cols = ['US46623EKG34', 'US48128BAB71']
        df_zv.drop(columns=cols, inplace=True)
        df_zv_ttm.drop(columns=cols, inplace=True)

    n_train = df_cds[df_cds.index < train_end].shape[0]

    return df_cds, df_cds_ttm, df_zv, df_zv_ttm, n_train

