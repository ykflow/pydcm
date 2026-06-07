import os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from models.dynamic_curve_models import DynamicCurveModels
from config.config import import_spread_args, curve_tenors, curve_tenors_ec, diffuse_init_dict
from config.config import effect_coded_tenor, variance_pillars_cds, variance_pillars_z, maturity_buckets
from config.config import effect_coded_bucket
from config.config_utils import import_spread_data
from plotting_tools.set_plotting_theme import set_theme
import pickle
from joblib import load


### CONFIG
set_theme()
thisfolder = Path(os.path.dirname(os.path.realpath(__file__)))
basefolder = thisfolder.parent
datafolder = os.path.join(basefolder, 'data_storage')
picklefolder = os.path.join(basefolder, 'pickle_folder_new')
plotfolder = os.path.join(basefolder, 'plot_folder')
# firm_name = 'JPMorgan Chase & Co'
firm_names = ['Bk of America Corp',
              'Goldman Sachs Gp Inc',
               'JPMorgan Chase & Co',
    'Morgan Stanley'
]
HUNDRED = 100
df_isins = pd.DataFrame()
for firm_name in firm_names:
    ### LOAD DATA
    df_cds, df_cds_ttm, df_zv, df_zv_ttm, n_train = import_spread_data(firm_name, *import_spread_args)
    df_isins = pd.concat([df_isins, pd.DataFrame(df_zv.columns, columns=[firm_name])], axis=1)

df_isins
    # y_cds = df_cds.values
    # y_zv = df_zv.values
    # p_cds = y_cds.shape[1]
    # p_zv = y_zv.shape[1]
    # cds_ttm = df_cds_ttm.values
    # zv_ttm = df_zv_ttm.values
    #
    # y = np.concatenate((y_cds, y_zv), axis=1)
    # n, p = y.shape
    #
    # pd.DataFrame(y).plot(figsize=(20, 10), style='.', legend=False)
    # plt.tight_layout()
    # plt.show()
    # y = y.reshape(n, p, 1) * HUNDRED
    #
    # data_objects = [df_cds, df_cds_ttm, df_zv, df_zv_ttm, n_train, y, y_cds, y_zv, cds_ttm, zv_ttm, curve_tenors, curve_tenors_ec, maturity_buckets, variance_pillars_cds, variance_pillars_z, diffuse_init_dict]
    #
    # ## MODELS
    # model_base = DynamicCurveModels(y[:n_train])
    # model_base.specify_design_matrix(cds_maturities=cds_ttm[:n_train], z_maturities=zv_ttm[:n_train])
    # model_nn = DynamicCurveModels(y[:n_train])
    # model_nn.specify_design_matrix(cds_maturities=cds_ttm[:n_train], z_maturities=zv_ttm[:n_train], add_pw_nearest=True, pillars=curve_tenors, benchmark_pillar=effect_coded_tenor)
    # model_pb = DynamicCurveModels(y[:n_train])
    # model_pb.specify_design_matrix(cds_maturities=cds_ttm[:n_train], z_maturities=zv_ttm[:n_train], add_pw_buckets=True, buckets=maturity_buckets, benchmark_bucket=effect_coded_bucket)
    # model_pl = DynamicCurveModels(y[:n_train])
    # model_pl.specify_design_matrix(cds_maturities=cds_ttm[:n_train], z_maturities=zv_ttm[:n_train], add_pw_linear=True, pillars=curve_tenors,  benchmark_pillar=effect_coded_tenor)
    # model_ns = DynamicCurveModels(y[:n_train])
    # model_ns.specify_design_matrix(cds_maturities=cds_ttm[:n_train], z_maturities=zv_ttm[:n_train], add_ns2f=True)
    # model_pl_id = DynamicCurveModels(y[:n_train])
    # model_pl_id.specify_design_matrix(cds_maturities=cds_ttm[:n_train], z_maturities=zv_ttm[:n_train], add_pw_linear=True, add_pw_linear_ec=True, pillars=curve_tenors, pillars_ec=curve_tenors_ec, benchmark_pillar=effect_coded_tenor)
    # model_ns_id = DynamicCurveModels(y[:n_train])
    # model_ns_id.specify_design_matrix(cds_maturities=cds_ttm[:n_train], z_maturities=zv_ttm[:n_train], add_ns3f_ec=True)
    #
    # # MODELS W VARIANCE CURVES
    # model_pl_id_vc = DynamicCurveModels(y[:n_train])
    # model_pl_id_vc.specify_design_matrix(cds_maturities=cds_ttm[:n_train], z_maturities=zv_ttm[:n_train], add_pw_linear=True, add_pw_linear_ec=True,  pillars=curve_tenors, pillars_ec=curve_tenors_ec, benchmark_pillar=effect_coded_tenor)
    # model_ns_id_vc = DynamicCurveModels(y[:n_train])
    # model_ns_id_vc.specify_design_matrix(cds_maturities=cds_ttm[:n_train], z_maturities=zv_ttm[:n_train], add_ns3f_ec=True)
    #
    # ### GATHER ALL MODELS in DICT
    # dict_models = dict()
    # dict_models['Base'] = model_base
    # dict_models['NN'] = model_nn
    # dict_models['PB'] = model_pb
    # dict_models['PL'] = model_pl
    # dict_models['NS'] = model_ns
    # dict_models['PL-ID'] = model_pl_id
    # dict_models['NS-ID'] = model_ns_id
    # dict_models['PL-ID-VC'] = model_pl_id_vc
    # dict_models['NS-ID-VC'] = model_ns_id_vc
    #
    # ### FIT MODELS
    # fitted_models_params = dict()
    # for model_name in dict_models.keys():
    #     print(model_name)
    #     model = dict_models[model_name]
    #     if 'VC' in model_name:
    #         model.specify_maturity_dependent_measurement_noise(variance_pillars_cds=variance_pillars_cds,
    #                                                            variance_pillars_z=variance_pillars_z)
    #     # model.fit(diffuse=diffuse_init_dict[model_name])
    #     if model_name in ['Base', 'NN', 'PB', 'PL', 'NS', 'PL-ID', 'PL-ID-VC']:
    #         model.fit()
    #     elif model_name in ['NS-ID', 'NS-ID-VC']:
    #         m = 5
    #         m_tmp = 4
    #         size_H = p if not 'VC' in model_name else variance_pillars_cds.shape[0] + variance_pillars_z.shape[0]
    #         inits = fitted_models_params['NS'].x[:]
    #         c_inits = np.concatenate((inits[:m_tmp], np.zeros(1)), axis=0)
    #         T_inits = np.concatenate((inits[m_tmp:m_tmp * 2], np.array([inits[m_tmp:m_tmp * 2][1]])), axis=0)
    #         Q_inits = np.concatenate((inits[m_tmp *2 :m_tmp * 3], np.array([inits[m_tmp*2:m_tmp * 3][1]])), axis=0)
    #         H_inits = np.log(np.ones(size_H) * 10)
    #         lmbda_inits = inits[-1] * np.ones(2)
    #         inits = np.concatenate((c_inits, T_inits, Q_inits, H_inits, lmbda_inits), axis=0)
    #         model.fit(mle_inits=inits * 0.98)
    #
    #     elif model_name in ['PL-ID-VC']:
    #         size_H = p if not 'VC' in model_name else variance_pillars_cds.shape[0] + variance_pillars_z.shape[0]
    #         c_T_Q_inits = fitted_models_params['PL-ID'].x[:-p]
    #         H_inits = np.log(np.ones(size_H) * 10)
    #         inits = np.concatenate((c_T_Q_inits, H_inits,), axis=0)
    #         model.fit(mle_inits=inits*0.98)
    #
    #     fitted_models_params[model_name] = model._mle._mle_optim_results
    #
    #     tenors = np.array([0.5, 1, 3, 5, 7, 10, 15, 20, 30]).reshape(9,1).T
    #     ones = np.ones((n_train,1))
    #     Z_cds, Z_zv, y_hat_cds, y_hat_zv, H_cds, H_zv = model.predict(ones*tenors, ones*tenors, state_type='updated')
    #     basis_tmp = y_hat_cds - y_hat_zv
    #     y_hat_cds_df = pd.DataFrame(y_hat_cds.reshape(n_train, 9))
    #     y_hat_zv_df = pd.DataFrame(y_hat_zv.reshape(n_train, 9))
    #     df_basis_model = y_hat_cds_df - y_hat_zv_df.abs()
    #     # y_hat_cds_df.plot(figsize=(20, 10)), plt.tight_layout(), plt.show()
    #     # y_hat_zv_df.plot(figsize=(20,10)), plt.tight_layout(), plt.show()
    #     df_basis_model.plot(figsize=(20, 10)), plt.tight_layout(), plt.show()
    #
    # with open(os.path.join(picklefolder, f'{firm_name}_data_objects.pkl'), 'wb') as f:
    #     pickle.dump(data_objects, f)
    #
    # with open(os.path.join(picklefolder, f'{firm_name}_fitted_models.pkl'), 'wb') as f:
    #     pickle.dump(fitted_models_params, f)









