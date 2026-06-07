import numpy as np
from scipy.optimize import minimize, approx_fprime
from filters.fast_kalman_filter import fast_kalman_filter
from filters.kalman_inits import stationary_inits, diffuse_inits
from design_matrices.design_matrix_builder import DesignMatrixBuilder
from design_matrices.nelson_siegel_2_factor import NelsonSiegel2FDesignMatrix
from design_matrices.nelson_siegel_3_factor import NelsonSiegel3FDesignMatrix
from design_matrices.nelson_siegel_4_factor import NelsonSiegel4FDesignMatrix
from design_matrices.nelson_siegel_3_factor_effect_coded import NelsonSiegel3FEffectCodedSlope
from design_matrices.nelson_siegel_1_factor_effect_coded import NelsonSiegel1FEffectCodedSlope
from design_matrices.custom_nelson_siegel import CustomNelsonSiegelDesignMatrix
from design_matrices.dynamic_factor_loadings import DynamicFactorLoadingsModelMatrixBuilder
from transform_params.transform_params_const_state import TransformStaticParametersConstState
from transform_params.transform_params_random_walk_state import TransformStaticParametersRandomWalkState
from transform_params.transform_params_nelson_siegel_tvp_h import TransformStaticParametersNelsonSiegelTvpH
from transform_params.transform_params_nelson_siegel_tvp_h_custom import TransformStaticParametersNelsonSiegelTvpHCustom
from transform_params.transform_params_sutse_custom import TransformStaticParametersSutseCustom
from transform_params.transform_params_panel import TransformStaticParametersPanelModel
from transform_params.transform_params_local_linear_trend import TransformStaticParametersLocalLinearTrendCustom
from transform_params.transform_params_fixed_var_state import TransformStaticParametersFixedVarStat
from transform_params.transform_params_dynamic_factor_loadings import TransformStaticParametersDynamicFactorModel
from variance_curves.observation_variance_curve_builder import TVPObservationVarianceCurveBuilder
from utilities.numba_object_types import type_array_3d, type_bool, type_float64, type_int
from utilities.special_numba_funcs import locate_missings
from numba.typed import List
from time import time


class MaximumLikelihoodEstimation:
    def __init__(self, y: type_array_3d, Z: type_array_3d=None, Zdns: DesignMatrixBuilder=None,
                 Zright: type_array_3d=None,
                 const_state: type_bool=False, tvph: TVPObservationVarianceCurveBuilder=None,
                 tol_mle: type_float64=1e-7, max_iter_mle: type_int = 500, mle_inits=None, diffuse: bool=False,
                 sutse=False, custom_tsp=False, custom_sutse:bool=False, fixed_var_model: bool=False,
                 panel_model: bool=False, custom_dfm:bool=False, llt:bool=False, m_fe: int=0, fixed_phi: float=1.,
                 p_top: int=0, p_bottom: int=0):

        n, p, _ = y.shape
        self._n = n
        self._p = p
        self.y = y
        self.Z = Z
        self._m_fe = m_fe
        self.fixed_phi = fixed_phi
        self.fixed_var_model = fixed_var_model
        self.p_top = p_top
        self.p_bottom = p_bottom
        self.panel_model = panel_model
        self.custom_dfm = custom_dfm
        self.llt = llt

        self.Zdns = Zdns
        self.Zright = Zright
        self.Zdfm = DynamicFactorLoadingsModelMatrixBuilder(self._n, self.p_top, self.p_bottom)

        self._n_lmbdas = 0
        self._m_ns_states = 0
        if self.Zdns is not None:
            self._model_is_ns_type = self.Zdns._model_is_ns_type
            self._add_custom_nelson_siegel = self.Zdns._add_custom_nelson_siegel
            self._add_ns2f = self.Zdns._add_ns2f
            self._add_ns3f = self.Zdns._add_ns3f
            self._add_ns4f = self.Zdns._add_ns4f
            self._add_ns3f_ec = self.Zdns._add_ns3f_ec
            self._add_ns1f_ec = self.Zdns._add_ns1f_ec

            if self.Zdns._add_custom_nelson_siegel:
                self._n_lmbdas += CustomNelsonSiegelDesignMatrix._n_lmbdas()
                self._m_ns_states += CustomNelsonSiegelDesignMatrix._m_states()
            if self._add_ns2f:
                self._n_lmbdas += NelsonSiegel2FDesignMatrix._n_lmbdas()
                self._m_ns_states += NelsonSiegel2FDesignMatrix._m_states()
            if self._add_ns3f:
                self._n_lmbdas += NelsonSiegel3FDesignMatrix._n_lmbdas()
                self._m_ns_states += NelsonSiegel3FDesignMatrix._m_states()
            if self._add_ns4f:
                self._n_lmbdas += NelsonSiegel4FDesignMatrix._n_lmbdas()
                self._m_ns_states += NelsonSiegel4FDesignMatrix._m_states()
            if self._add_ns3f_ec:
                self._n_lmbdas += NelsonSiegel3FEffectCodedSlope._n_lmbdas()
                self._m_ns_states += NelsonSiegel3FEffectCodedSlope._m_states()
            if self._add_ns1f_ec:
                self._n_lmbdas += NelsonSiegel1FEffectCodedSlope._n_lmbdas()
                self._m_ns_states += NelsonSiegel1FEffectCodedSlope._m_states()
        else:
            self._add_custom_nelson_siegel = False
            self._model_is_ns_type = False

        if self.custom_dfm:
            self._n_lmbdas = self.Zdfm._n_lmbdas()
            self._n_lmbdas_pos = self.Zdfm._n_pos_lmbdas()
            self._m_const = self.Zdfm._m_constants()
            self._m_unit = self.Zdfm._m_unit_states()

        self.const_state = const_state
        self.tvph = tvph
        self._with_variance_curve = True if self.tvph is not None else False
        self._n_variances = self.tvph._n_pillars if self._with_variance_curve else self._p

        self.tol_mle = tol_mle
        self.max_iter_mle = max_iter_mle
        self.mle_inits = mle_inits
        self.diffuse = diffuse
        self.sutse = sutse
        self.custom_tsp = custom_tsp
        self.custom_sutse = custom_sutse
        self.diffuse = True if self.sutse or self.custom_sutse or self.llt or self.custom_sutse else False

        m = 0
        if self.custom_dfm:
            m += self.Zdfm._m_states()
        elif self.Z is not None:
            m += Z.shape[-1]
        elif self._model_is_ns_type:
            m += (2 + self._m_ns_states + Zright.shape[-1])
        self._m = m

        self._R = np.eye(self._m, dtype=np.float64)
        self.ones_n = np.ones((self._n, 1, 1))
        self._burn_in = 10 * self._m if self.diffuse else 2 * self._m  # if self.diffuse else 1
        # self._burn_in = 1 #10 * self._m if self.diffuse else 2 * self._m #if self.diffuse else 1

        if self.const_state:
            self._tsp = TransformStaticParametersConstState(self._p, self._m)
        elif self.sutse:
            self._tsp = TransformStaticParametersRandomWalkState(self._p, self._m, self.fixed_phi)
        elif self.custom_tsp:
            self._tsp = TransformStaticParametersNelsonSiegelTvpHCustom(self._m, self._n_variances, self._n_lmbdas)
        elif self.custom_sutse:
            self._tsp = TransformStaticParametersSutseCustom(self._n_variances, self._m, self._m_fe, self.fixed_phi)
        elif self.panel_model:
            self._tsp = TransformStaticParametersPanelModel(self._n_variances, self._m, self._m_fe)
        elif self.custom_dfm:
            self._tsp = TransformStaticParametersDynamicFactorModel(self._n_variances, self._m, self._m_unit, self._m_const, self._n_lmbdas, self._n_lmbdas_pos)
        elif self.fixed_var_model:
            self._tsp = TransformStaticParametersFixedVarStat(self._n_variances, self._m, phi=self.fixed_phi)
        elif self.llt:
            self._tsp = TransformStaticParametersLocalLinearTrendCustom(self._n_variances, self._m, self._m_fe, self.fixed_phi)
        else:
            self._tsp = TransformStaticParametersNelsonSiegelTvpH(self._m, self._n_variances, self._n_lmbdas)

        self._initialize = diffuse_inits if self.diffuse else stationary_inits
        self._mle_optim_results = None
        self._mle_params = None

    @staticmethod
    def diagonalize(A: np.array):
        b = np.zeros((A.shape[0], A.shape[1], A.shape[1]), dtype=np.float64)
        diag = np.arange(A.shape[1])
        b[:, diag, diag] = A
        return b

    @staticmethod
    def prepare_fixed_input_kf(y):
        n, p, _ = y.shape
        yx = List()
        Ix = np.zeros(n)
        Wx = List()
        zeros_p = np.zeros((p, 1), dtype=np.float64)
        for t in range(n):
            loc_missing, nobs_missing, loc_complete, nobs_complete = locate_missings(np.copy(y[t]))
            mask = loc_complete.flatten()

            W = np.eye(p)[mask]
            y_tmp = np.copy(y[t])
            y_tmp[loc_missing.flatten()] = 0  # put NA to zero to enable matrix algebra

            # Create star (x) matrices
            if nobs_complete > 0:
                Ix[t] = 1.
                yx.append(W @ y_tmp)
                Wx.append(W)
            else:
                Ix[t] = 0.
                yx.append(zeros_p)
                Wx.append(np.eye(p))
        return yx, Ix, Wx

    def config_mle(self):
        # self._filter = kalman_filter_tvp_h if self._with_variance_curve else kalman_filter
        self._filter = fast_kalman_filter
        self.yx, self.Ix, self.Wx = self.prepare_fixed_input_kf(np.copy(self.y))

        if self.mle_inits is None:
            self._mle_inits = self._tsp.mle_inits().flatten()
        else:
            self._mle_inits = self.mle_inits

    def loglike(self, kwargs_ll, sum_loglike=True):
        try:
            Z, c, T, Q, H = kwargs_ll
            a1, P1 = self._initialize(c, T, Q)
            kwargs_kf = (self.yx, Z, c, T, self._R, Q, H, a1, P1, self._n, self._m, self.Wx, self.Ix)
            a, P, a_t, P_t, LL = self._filter(*kwargs_kf)
            if sum_loglike == True:
                return LL[self._burn_in:].sum()
            else:
                return LL[self._burn_in:]
        except:
            if sum_loglike == True:
                return np.ones((1)) * - np.inf
            else:
                return np.ones((self._n, 1))[self._burn_in:] * - np.inf

    def _build_kwargs_kf(self, transformed_params):
        k = transformed_params.shape[0]
        transformed_params = transformed_params.reshape(k, 1)
        untransformed_params = self._tsp.untransform(transformed_params)
        c, T, Q, H_variances, lmbdas = self._tsp.unstack(untransformed_params)

        if self.Z is not None:
            Z = np.copy(self.Z)

        elif self._model_is_ns_type:
            self.Zdns.specify_design_matrix(add_custom_nelson_siegel=self._add_custom_nelson_siegel,
                                            add_ns2f=self._add_ns2f, add_ns3f=self._add_ns3f,
                                            add_ns4f=self._add_ns4f, add_ns3f_ec=self._add_ns3f_ec,
                                            add_ns1f_ec=self._add_ns1f_ec,
                                            lmbdas=lmbdas)
            Zdns_tmp = self.Zdns.build_design_matrix()
            Z = np.concatenate((Zdns_tmp, self.Zright), axis=2)

        elif self.custom_dfm:
            Z = self.Zdfm.make_design_matrix(lmbdas)

        if self._with_variance_curve:
            actual_H = self.tvph.build_tvp_H(H_variances)  # HAS NAN AT MISSING LOCATIONS
            H = np.copy(actual_H)
            H[np.isnan(H)] = 0.  # so put nan to zero to enable matrix operations
        else:
            actual_H = np.copy(np.diag(H_variances.flatten()))
            H = self.ones_n * actual_H

        kwargs_ll = (Z, c, T, Q, H)
        return kwargs_ll, Z, c, T, Q, H, lmbdas, actual_H, untransformed_params

    @staticmethod
    def __print_params(untransformed_params: np.array):
        k = untransformed_params.shape[0]
        try:
            print(untransformed_params.reshape(int(k / 3), 3).round(4))
        except:
            try:
                print(untransformed_params.reshape(int(k / 2), 2).round(4))
            except:
                try:
                    print(untransformed_params.reshape(int(k / 1), 1).round(4))
                except:
                    pass

    def objf(self, transformed_params):
        kwargs_ll, Z, c, T, Q, H, lmbdas, actual_H, untransformed_params = self._build_kwargs_kf(transformed_params)
        # if not self.Zdns._accept_params:
        #     sum_ll = np.ones((1)) * - np.inf
        # else:
        sum_ll = self.loglike(kwargs_ll=kwargs_ll)
        self.__print_params(untransformed_params)
        return sum_ll

    def estimate(self):
        self.config_mle()
        nobs = np.invert(np.isnan(self.y)).sum()
        func = lambda params: - self.objf(params) / nobs
        grad = lambda params: approx_fprime(params, func, 6.5e-6)
        start = time()
        self._mle_optim_results = minimize(fun=func, x0=self._mle_inits, method='SLSQP',
                                           jac=grad,
                                           # tol=self.tol_mle,
                                           options={'maxiter': self.max_iter_mle})
        end = time()
        self._run_time = end - start

    def get_untransformed_params(self):
        transformed_params = self._mle_optim_results.x
        k = transformed_params.shape[0]
        transformed_params = transformed_params.reshape(k, 1)
        untransformed_params = self._tsp.untransform(transformed_params)
        return untransformed_params

    def from_untransformed_params_to_transformed_params(self, untransformed_params):
        transformed_params = self._tsp.transform(untransformed_params)
        return transformed_params

    def gather_results(self):
        print(self._mle_optim_results)
        transformed_estimates = self._mle_optim_results.x
        kwargs_ll, Z, c, T, Q, H, lmbdas, actual_H, untransformed_params = self._build_kwargs_kf(transformed_estimates)

        variance_curves = [None]
        if self._with_variance_curve:
            variance_curves = self.tvph._variance_curves

        a1, P1 = self._initialize(c, T, Q)

        return untransformed_params, lmbdas, variance_curves, self.yx, Z, c, T, self._R, Q, H, a1, P1, self.Wx, self.Ix, actual_H

















