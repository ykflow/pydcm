import os
from pathlib import Path
import numpy as np
from joblib import load

### CONFIG
thisfolder = Path(os.path.dirname(os.path.realpath(__file__)))
basefolder = thisfolder.parent
datafolder = os.path.join(basefolder, 'data_storage')
picklefolder = os.path.join(basefolder, 'pickle_folder')
plotfolder = os.path.join(basefolder, 'plot_folder')

start = '2011'
train_end = '2021'
end = '2022'
dates = load(os.path.join(basefolder, 'config', 'dates.pkl'))


min_ttm = 0.5
max_ttm = 30.9
add_variance_curves = True
min_obs = 250
remove_negative_zspreads = True

DAYS = 360
MONTHS = 12

cds_tenors = np.array([0.5, 1, 3, 5, 7, 10, 15, 20, 30]).reshape(9, 1)
cds_cols = ['Date',  'Spread6m', 'Spread1y', 'Spread3y', 'Spread5y', 'Spread7y', 'Spread10y', 'Spread15y', 'Spread20y','Spread30y',]

curve_tenors = np.array([.5, 1, 3, 5, 7, 10, 15, 20, 30]).reshape(9, 1)
curve_tenors_ec = np.array([1, 4, 8, 20]).reshape(4, 1)
curve_tenors_ns = np.array([.5, 1, 3, 5, 7, 10, 15, 20, 30]).reshape(9, 1)
maturity_buckets = [(0.0, 1), (1, 3), (3, 5), (5, 7), (7, 10), (10, 15), (15, 20), (20, 1e9)]
bins = np.concatenate((np.array([0.5]), np.arange(1, max_ttm+1)))

effect_coded_tenor = 5
effect_coded_tenor_ns = 5
effect_coded_bucket = (5, 7)

variance_pillars_cds = np.array([.5, 1, 5, 10, 30]).reshape(5, 1)
variance_pillars_z = np.array([.5, 1, 5, 10, 30]).reshape(5, 1)

import_spread_args = (datafolder, start, train_end, end, min_ttm, max_ttm, min_obs, cds_cols, cds_tenors, remove_negative_zspreads)

diffuse_init_dict = dict({'Base': False, 'NN': False, 'PB': False, 'PL': False, 'NS2F': False,
                          'PL-ID': False, 'NS3F': False, 'PL-ID-VC': False, 'NS3F-PL-VC': True})

