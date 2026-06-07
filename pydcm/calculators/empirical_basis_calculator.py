import numpy as np
import pandas as pd
from scipy.interpolate import interp1d


class EmpiricalBasisCalculator:
    def __init__(self, df_cds: pd.DataFrame, df_cds_ttm: pd.DataFrame, df_zv: pd.DataFrame, df_zv_ttm: pd.DataFrame):
        self.df_cds = df_cds
        self.df_cds_ttm = df_cds_ttm
        self.df_zv = df_zv
        self.df_zv_ttm = df_zv_ttm


    # def compute_basis(self, method:str='linear', maturities: np.array=np.array([0.5, 1]), maturity_labels:list=['6M', '1Y']):
    #     df_basis = pd.DataFrame()
    #     dates = self.df_cds.index
    #     for date in dates:
    #         try:
    #             y_cds, x_cds = self.df_cds[self.df_cds.index == date].values.flatten(), self.df_cds_ttm[self.df_cds_ttm.index == date].values.flatten()
    #             y_zv, x_zv = self.df_zv[self.df_zv.index == date].values.flatten(), self.df_zv_ttm[self.df_zv_ttm.index == date].values.flatten()
    #             mask_cds = np.invert(np.isnan(y_cds))
    #             mask_zv = np.invert(np.isnan(y_zv))
    #             interp_cds = interp1d(x=x_cds[mask_cds], y=y_cds[mask_cds], kind=method, bounds_error=False, fill_value='extrapolate')
    #             interp_zv = interp1d(x=x_zv[mask_zv], y=y_zv[mask_zv], kind=method, bounds_error=False, fill_value=np.nan)
    #             basis = interp_cds(maturities.flatten()) - interp_zv(maturities.flatten())
    #             df_basis = pd.concat([df_basis, pd.DataFrame(np.array([basis]), index=[date], columns=maturity_labels)])
    #         except:
    #             pass
    #     df_basis.reindex(self.df_cds.index)
    #     return df_basis



    def compute_basis(self, method:str='linear', maturities: np.array=np.array([0.5, 1]), maturity_labels:list=['6M', '1Y']):
        df_basis = pd.DataFrame()
        dates = self.df_cds.index
        q = 0.26
        range_dict = dict()
        range_dict[0.5] = (0, 1+q)
        range_dict[1] = (0, 3+q)
        range_dict[2] = (1-q, 5+q)
        range_dict[3] = (1-q, 5+q)
        range_dict[5] = (3-q, 7+q)
        range_dict[7] = (5-q, 10+q)
        range_dict[9] = (7-q, 10+q)
        range_dict[10] = (7-q, 15+q)
        range_dict[15] = (10-q, 20)
        range_dict[20] = (15-q, 30+q)
        range_dict[25] = (20-q, 30+q)
        range_dict[30] = (20-q, 30+q)

        for date in dates:
            try:
                y_cds, x_cds = self.df_cds[self.df_cds.index == date].values.flatten(), self.df_cds_ttm[
                    self.df_cds_ttm.index == date].values.flatten()
                y_zv, x_zv = self.df_zv[self.df_zv.index == date].values.flatten(), self.df_zv_ttm[
                    self.df_zv_ttm.index == date].values.flatten()
                mask_cds = np.invert(np.isnan(y_cds))
                mask_zv = np.invert(np.isnan(y_zv))
                interp_cds = interp1d(x=x_cds[mask_cds], y=y_cds[mask_cds], kind=method, bounds_error=False, fill_value='extrapolate')

                x_zv, y_zv = x_zv[mask_zv], y_zv[mask_zv]
                z_tau = np.array([])
                # if date == pd.Timestamp('2012-08-16'):
                #     print(1 + 1)
                for tau in maturities.flatten():
                    lb, ub = range_dict[tau]
                    try:
                        mask_tau = np.where((x_zv >= lb) & (x_zv <= ub))
                        interp_zv = interp1d(x=x_zv[mask_tau], y=y_zv[mask_tau], kind=method, bounds_error=False, fill_value=np.nan)
                        z_tau = np.concatenate((z_tau, np.array([interp_zv(tau)])))
                    except:
                        z_tau = np.concatenate((z_tau, np.array([np.nan])))
                        pass

                basis = interp_cds(maturities.flatten()) - z_tau
                df_basis = pd.concat([df_basis, pd.DataFrame(np.array([basis]), index=[date], columns=maturity_labels)])
            except:
                pass
        df_basis.reindex(self.df_cds.index)
        return df_basis
