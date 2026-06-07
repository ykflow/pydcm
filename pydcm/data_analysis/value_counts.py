import os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from plotting_tools.set_plotting_theme import set_theme, colors
from config.config import import_spread_args, bins
from config.config_utils import import_spread_data


### CONFIG
set_theme()
thisfolder = Path(os.path.dirname(os.path.realpath(__file__)))
basefolder = thisfolder.parent
datafolder = os.path.join(basefolder, 'data_storage')
plotfolder = os.path.join(basefolder, 'plot_folder')


maturity_frequency_dict = dict()
nobs_cross_section_dict = dict()
firm_names = ['Bk of America Corp', 'Goldman Sachs Gp Inc', 'Morgan Stanley', 'JPMorgan Chase & Co']
for firm_name in firm_names:
    df_cds, df_cds_ttm, df_zv, df_zv_ttm = import_spread_data(firm_name, *import_spread_args)

    zv_ttm_array = df_zv_ttm.values
    zv_ttm_array = zv_ttm_array[np.invert(np.isnan(zv_ttm_array))]
    print(len(zv_ttm_array))

    binned_zv_ttm = pd.value_counts(pd.cut(zv_ttm_array, bins=bins, right=False)).reset_index().sort_values(by='index')
    binned_zv_ttm.columns = ['Bins', 'Frequency']
    nobs = pd.DataFrame(np.invert(df_zv.isna()).sum(axis=1).value_counts().reset_index())
    nobs.columns = ['#Nobs', 'Frequency']
    nobs.sort_values(by='#Nobs', inplace=True)
    maturity_frequency_dict[firm_name] = binned_zv_ttm
    nobs_cross_section_dict[firm_name] = nobs

fig, ax = plt.subplots(figsize=(20,10), ncols=len(firm_names), sharey=True, sharex=True)
axs = ax.flatten()
i = 0
for firm_name in maturity_frequency_dict.keys():
    maturity_frequency_dict[firm_name].plot.barh(x='Bins', y='Frequency', ax=axs[i], legend=False, color=colors[i])
    axs[i].set_title(firm_name, size=30)
    axs[i].set_xlabel('Frequency')
    i += 1
axs[0].set_ylabel('Time-To-Maturity Bins')
plt.tight_layout()
# plt.show()
plt.savefig(os.path.join(plotfolder, f'fig_6a.pdf'), bbox_inches='tight')

fig, ax = plt.subplots(figsize=(20,10), ncols=len(firm_names), sharey=True, sharex=True)
axs = ax.flatten()
i = 0
for firm_name in nobs_cross_section_dict.keys():
    nobs_cross_section_dict[firm_name].plot.bar(x='#Nobs', y='Frequency', ax=axs[i], legend=False, color=colors[i], rot=0)
    axs[i].set_title(firm_name, size=30)
    axs[i].set_xticks(np.arange(0, 22, 2))
    axs[i].set_xlabel('# Observations')
    i += 1
axs[0].set_ylabel('Frequency')
plt.tight_layout()
# plt.show()
plt.savefig(os.path.join(plotfolder, f'fig_6b.pdf'), bbox_inches='tight')


