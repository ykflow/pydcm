import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from plotting_tools.set_plotting_theme import set_theme, colors, diverge_map
from config.config_utils import import_spread_data
from config.config import import_spread_args, max_ttm, train_end, bins
from calculators.empirical_basis_calculator import EmpiricalBasisCalculator


### CONFIG
set_theme()
thisfolder = Path(os.path.dirname(os.path.realpath(__file__)))
basefolder = thisfolder.parent
datafolder = os.path.join(basefolder, 'data_storage')
plotfolder = os.path.join(basefolder, 'plot_folder')
HUNDRED = 100
cm = diverge_map(high=colors[2], low=colors[0])
firm_name = 'JPMorgan Chase & Co'
ticker = 'JPM'

def acf(x, length=20):
    return np.array([1]+[np.corrcoef(x[:-i], x[i:])[0,1]  for i in range(1, length)])

df_cds, df_cds_ttm, df_zv, df_zv_ttm, n_train = import_spread_data(firm_name, *import_spread_args)
fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10,10), sharex=True)
fig.subplots_adjust(hspace=0.1)
ax3.plot(df_cds.index, df_cds_ttm['Spread6m'].values, color=cm(0.5/33))
ax2.plot(df_cds.index, df_cds_ttm['Spread5y'].values, color=cm((5+3)/33))
ax1.plot(df_cds.index, df_cds_ttm['Spread30y'].values, color=cm(32/33))

ax1.set_ylim(29, 31)
ax2.set_ylim(4, 6)
ax3.set_ylim(0, 1)

ax1.spines.bottom.set_visible(False)
ax2.spines.bottom.set_visible(False)
ax2.spines.top.set_visible(False)
ax3.spines.top.set_visible(False)
ax1.get_xaxis().set_visible(False)
ax2.get_xaxis().set_visible(False)

d = .5  # proportion of vertical to horizontal extent of the slanted line
kwargs = dict(marker=[(-1, -d), (1, d)], markersize=12, linestyle="none", color='k', mec='k', mew=1, clip_on=False)
ax1.plot([0, 1], [0, 0], transform=ax1.transAxes, **kwargs)
ax2.plot([0, 1], [0, 0], transform=ax2.transAxes, **kwargs)
ax2.plot([0, 1], [1, 1], transform=ax2.transAxes, **kwargs)
ax3.plot([0, 1], [1, 1], transform=ax3.transAxes, **kwargs)
ax2.set_ylabel(r'Time-To-Maturity $\tau_t$')
ax3.set_xlim(pd.to_datetime('20110101'), pd.to_datetime('20211231'))
axs = [ax1, ax2, ax3]
for ax in axs:
    ax.axvline(x=pd.to_datetime('2015-12-20'), linestyle='dotted', color=colors[5])
ax1.annotate('New Convention', (pd.to_datetime('2016-01-31'), 29.5))
ax2.annotate('Old Convention', (pd.to_datetime('2013-12-15'), 5.5))
ax1.legend([r'$\tau_t=$~30Y'], loc='lower left', prop={'size': 20})
ax2.legend([r'$\tau_t=$~5Y'], loc='lower left', prop={'size': 20})
ax3.legend([r'$\tau_t=$~6M'], loc='lower left', prop={'size': 20})
ax1.set_title('Daily CDS Maturities', size=25)
plt.tight_layout()
plt.show()
# plt.savefig(os.path.join(plotfolder, f'fig_1a.pdf'), bbox_inches='tight')

fig, ax = plt.subplots(figsize=(10,10))
for i in range(len(df_zv_ttm.columns)):
    col = df_zv_ttm.columns[i]
    x = df_zv.index
    y = df_zv_ttm.iloc[:, i].values.copy()
    c = y.copy()
    c[c> 1] += 3
    ax.scatter(x, y, s=2, c=c, cmap=cm, label='_nolegend_',  vmin=0.5, vmax=30)
    annotate = np.random.choice([True, False, False, False, False])
    if annotate and i < 10:
        idx = np.nanargmax(y)
        ax.annotate(col, (x[idx], y[idx]))
ax.set_xlim(pd.to_datetime('20110101'), pd.to_datetime('20211231'))
ax.set_ylabel(r'Time-To-Maturity $\tau_t$')
plt.tight_layout()
ax.set_title('Daily Bond/Z-Spread Maturities', size=25)
plt.show()
# plt.savefig(os.path.join(plotfolder, f'fig_1b.pdf'), bbox_inches='tight')

fig, ax = plt.subplots(ncols=2, figsize=(20,10),  sharey=True, sharex=True)
df_stacked_zv = pd.DataFrame(df_zv.stack(dropna=False).reset_index(level=1, drop=True))
df_stacked_zv_ttm = pd.DataFrame(df_zv_ttm.stack(dropna=False).reset_index(level=1, drop=True))

ax[0].plot(df_cds.index, df_cds['Spread6m']*100, label='~6M', color=cm(0.5/33), linewidth=2)
ax[0].plot(df_cds.index, df_cds['Spread1y']*100, label='~1Y', color=cm(4/33), linewidth=2)
ax[0].plot(df_cds.index, df_cds['Spread3y']*100, label='~3Y', color=cm(6/33), linewidth=2)
ax[0].plot(df_cds.index, df_cds['Spread5y']*100, label='~5Y', color=cm(8/33), linewidth=2)
ax[0].plot(df_cds.index, df_cds['Spread7y']*100, label='~7Y', color=cm(10/33), linewidth=2)
ax[0].plot(df_cds.index, df_cds['Spread10y']*100, label='~10Y', color=cm(13/33), linewidth=2)
ax[0].plot(df_cds.index, df_cds['Spread15y']*100, label='~15Y', color=cm(18/33), linewidth=2)
ax[0].plot(df_cds.index, df_cds['Spread20y']*100, label='~20Y', color=cm(23/33), linewidth=2)
ax[0].plot(df_cds.index, df_cds['Spread30y']*100, label='~30Y', color=cm(32/33), linewidth=2)
ax[0].set_xlim(df_cds.index.min(), df_cds.index.max())
c = df_stacked_zv_ttm.values.copy()
c[c>1] += 3
plot = ax[1].scatter(df_stacked_zv.index, df_stacked_zv.values * 100, s=5,
                     c=c, cmap=cm, label='_nolegend_', alpha=0.25, vmin=0.5, vmax=33)
ax[1].set_xlim(df_stacked_zv.index.min(), df_stacked_zv.index.max())
# cbar = plt.colorbar(plot, pad=0.01, ax=ax[i])
# cbar.ticks = [1, 3, 5, 7, 10]
# cbar.set_alpha(0.9)
# cbar.draw_all()
# cbar.set_label('Time to maturity (years)', rotation=270, labelpad=20)

ax[0].set_xlabel("")
ax[0].set_ylabel('bps', labelpad=10)
ax[0].set_title(f'{ticker} CDS Spreads', size=25)
ax[1].set_title(f'{ticker} Z-Spreads', size=25)
ax[0].axvline(x=pd.Timestamp(train_end), color=colors[5], linestyle='dotted')
ax[1].axvline(x=pd.Timestamp(train_end), color=colors[5], linestyle='dotted')
ax[0].text(pd.Timestamp('2020-09'), 250, 'In', horizontalalignment='center', size=20)
ax[0].text(pd.Timestamp('2021-06'), 250, 'Out', horizontalalignment='center', size=20)
ax[1].text(pd.Timestamp('2020-09'), 250, 'In', horizontalalignment='center', size=20)
ax[1].text(pd.Timestamp('2021-06'), 250, 'Out', horizontalalignment='center', size=20)
ax[0].legend(ncol=3, loc='upper center', prop={'size': 20})
plt.tight_layout()
plt.show()
# plt.savefig(os.path.join(plotfolder, f'fig_5.pdf'), bbox_inches='tight')

df_nobs = pd.DataFrame()
nobs_cds_train = np.invert(df_cds[df_cds.index <train_end].isna()).values.sum()
nobs_cds_test = np.invert(df_cds[df_cds.index >=train_end].isna()).values.sum()
nobs_zv_train = np.invert(df_zv[df_zv.index < train_end].isna()).values.sum()
nobs_zv_test = np.invert(df_zv[df_zv.index >= train_end].isna()).values.sum()
df_nobs = pd.concat([df_nobs, pd.DataFrame([nobs_cds_train, nobs_zv_train, nobs_cds_test, nobs_zv_test,
                                            nobs_cds_train + nobs_zv_train + nobs_cds_test + nobs_zv_test],
                                           columns=[firm_name])], axis=1)
df_nobs.index = ['#CDS', '#Z', '#CDS', '#Z', 'Total']
print(df_nobs.T)


zv_ttm_array = df_zv_ttm.values
zv_ttm_array = zv_ttm_array[np.invert(np.isnan(zv_ttm_array))]

binned_zv_ttm = pd.value_counts(pd.cut(zv_ttm_array, bins=bins, right=False)).reset_index().sort_values(by='index')
binned_zv_ttm.columns = ['Bins', 'Frequency']
nobs = pd.DataFrame(np.invert(df_zv.isna()).sum(axis=1).value_counts().reset_index())
nobs.columns = ['#Nobs', 'Frequency']
nobs.sort_values(by='#Nobs', inplace=True)

tmp9 = 0
tmp6 = 0
tmp3 = 0
tmp = nobs.copy()
tmp9 += tmp[tmp['#Nobs'] < 9]['Frequency'].sum() / tmp['Frequency'].sum() * HUNDRED
tmp6 += tmp[tmp['#Nobs'] < 6]['Frequency'].sum() / tmp['Frequency'].sum() * HUNDRED
tmp3 += tmp[tmp['#Nobs'] < 3]['Frequency'].sum() / tmp['Frequency'].sum() * HUNDRED
print('#Nobs < 9:', tmp9)
print('#Nobs < 6:', tmp6)
print('#Nobs < 3:', tmp3)

fig, ax = plt.subplots(figsize=(10,10))
binned_zv_ttm.plot.barh(x='Bins', y='Frequency', ax=ax, legend=False)
ax.set_xlabel('Frequency')
ax.set_ylabel('Time-To-Maturity Bins')
ax.set_title('Frequency by Maturity', size=25)
plt.tight_layout()
plt.show()
# plt.savefig(os.path.join(plotfolder, f'fig_6a.pdf'), bbox_inches='tight')

fig, ax = plt.subplots(figsize=(10,10))
nobs.plot.bar(x='#Nobs', y='Frequency', ax=ax, legend=False, rot=0, color=colors[1])
ax.set_xticks(np.arange(0, 40, 5))
ax.set_xlabel('#Observations/Day')
ax.set_ylabel('Frequency')
ax.set_title('Histogram of Number of Daily Observations', size=25)
plt.tight_layout()
plt.show()
# plt.savefig(os.path.join(plotfolder, f'fig_6b.pdf'), bbox_inches='tight')

df_missing_train = pd.DataFrame()
df_missing_test = pd.DataFrame()
df_mean = pd.DataFrame()
df_std = pd.DataFrame()
df_std = pd.DataFrame()


labels = ['1Y', '3Y',  '5Y', '7Y', '9Y', '10Y', '15Y', '20Y', '25Y']
ebc = EmpiricalBasisCalculator(df_cds, df_cds_ttm, df_zv, df_zv_ttm)
maturities = np.array([1, 3, 5, 7, 9, 10, 15, 20, 25])
df_empirical_basis = ebc.compute_basis(method='linear', maturities=maturities, maturity_labels=labels)
df_empirical_basis *= HUNDRED
df_empirical_basis = df_empirical_basis.reindex(df_cds.index,)

perc_missing_train = pd.DataFrame(df_empirical_basis.iloc[:n_train].isna().sum(axis=0) / df_empirical_basis.iloc[:n_train].shape[0] * HUNDRED, columns=[firm_name])
perc_missing_test = pd.DataFrame(df_empirical_basis.iloc[n_train:].isna().sum(axis=0) / df_empirical_basis.iloc[n_train:].shape[0] * HUNDRED, columns=[firm_name])
df_missing_train = pd.concat([df_missing_train, perc_missing_train], axis=1)
df_missing_test = pd.concat([df_missing_test, perc_missing_test], axis=1)
df_mean = pd.concat([df_mean, pd.DataFrame(df_empirical_basis.mean(), columns=[firm_name])], axis=1)
df_std = pd.concat([df_std, pd.DataFrame(df_empirical_basis.std(), columns=[firm_name])], axis=1)
tmp = np.zeros((2,len(labels)))
for i in range(len(labels)):
    tmp[:, i] = acf(df_empirical_basis.iloc[:, i].dropna())[[1, 10]]
df_autocorr = pd.DataFrame(tmp.T, columns=[firm_name, firm_name], index=labels)

fig, ax = plt.subplots(ncols=3, nrows=3, figsize=(20,10), sharey=True, sharex=True)
axs = ax.flatten()
for ax_ in axs: ax_.axhline(y=0, color=colors[5], label='_nolegend_')
i=0
for col in df_empirical_basis.columns:
    color = (maturities[i] +3) / 33 if i >1 else maturities[i]/33
    axs[i].plot(df_empirical_basis.index, df_empirical_basis.iloc[:, i].values, color=cm(color))
    axs[i].set_title(r'$b$'+f'({labels[i]})', size=25)
    axs[i].set_xlabel('')
    axs[i].set_xlim(df_empirical_basis.index.min(), df_empirical_basis.index.max())
    for label in axs[i].get_xticklabels():
        label.set_rotation(45)
        label.set_ha('right')
    i+=1

# axs[0].legend(tickers, ncol=4, prop={'size':20}, loc='lower left')
for ax_ in axs: ax_.axvline(x=pd.Timestamp(train_end), color=colors[5], label='_nolegend_',linestyle='dotted')
axs[0].text(pd.Timestamp('2020-09'), -150, 'In', horizontalalignment='center', size=15)
axs[0].text(pd.Timestamp('2021-06'), -150, 'Out', horizontalalignment='center', size=15)
for i in range(3): ax[i,0].set_ylabel('bps')

plt.tight_layout()
plt.show()
# plt.savefig(os.path.join(plotfolder, f'fig_7.pdf'), bbox_inches='tight')

df_stats = pd.concat([df_missing_train.T, df_missing_test.T, df_mean.T, df_std.T, df_autocorr.T], axis=0)
print(df_stats.round(3))


timeline = df_empirical_basis.index
n = len(timeline)
fig, ax = plt.subplots(figsize=(20,10))
y = np.cumsum(np.random.normal(size=n)) + 100
y[500:1000] = np.nan
y[2000:2500] = np.nan
ax.plot(timeline, y, color=colors[2])
ax.set_ylabel('Price')
ax.set_title('Example of Stock Prices with Missing Values', size=30)
ax.set_xlim(timeline.min(), timeline.max())
plt.tight_layout()
# plt.show()
plt.savefig(os.path.join(plotfolder, f'defence_1.pdf'), bbox_inches='tight')