import os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from plotting_tools.set_plotting_theme import set_theme


### CONFIG
set_theme()
thisfolder = Path(os.path.dirname(os.path.realpath(__file__)))
basefolder = thisfolder.parent
datafolder = os.path.join(basefolder, 'data_storage')
picklefolder = os.path.join(basefolder, 'pickle_folder_new')
plotfolder = os.path.join(basefolder, 'plot_folder')
firm_name = 'JPMorgan Chase & Co'
# firm_names = ['Bk of America Corp',
#               'Goldman Sachs Gp Inc',
#                'JPMorgan Chase & Co',
#     'Morgan Stanley'
# ]


df_cds = pd.read_csv(os.path.join(datafolder, 'CDS' , firm_name + '.csv'), sep=';')
df_stock = pd.read_csv(os.path.join(datafolder, 'Stocks', firm_name + '.csv'))

df_cds.Date = pd.to_datetime(df_cds.Date)
df_stock.Date = pd.to_datetime(df_stock.Date)

df_cds.set_index('Date', inplace=True)
df_stock.set_index('Date', inplace=True)
df_cds = df_cds[['Spread6m', 'Spread1y', 'Spread3y', 'Spread5y', 'Spread7y', 'Spread10y']] *100
df_stock  = df_stock[['Open']]

# for alpha in np.linspace(1, 10, 10, endpoint=True)/100:

df_stock_vol = np.log(df_stock).diff().ewm(alpha=0.05).std() * 100 *100
df_data = df_cds.join(df_stock_vol)
df_data.plot(figsize=(20,10)), plt.tight_layout(), plt.show()