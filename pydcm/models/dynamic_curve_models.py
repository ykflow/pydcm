import numpy as np
from design_matrices.design_matrix_builder import DesignMatrixBuilder
from variance_curves.observation_variance_curve_builder import TVPObservationVarianceCurveBuilder
from estimation.maximum_likelihood_estimation import MaximumLikelihoodEstimation
from utilities.numba_object_types import type_array_3d, type_bool
from scipy.optimize import OptimizeResult


class DynamicCurveModels:
    def __init__(self, y: type_array_3d, Z: type_array_3d=None, const_state: type_bool=False, dfm_type:bool=False):
        self.y = y
        self.Z = Z
        self.const_state = const_state
        self._Z = None
        self._Zright = None
        self._Zdns = None
        self._tvph = None
        self._flag_tvph = False
        self._mle = None
        self._dfm = dfm_type

    def specify_design_matrix(self, cds_maturities: np.array=None, z_maturities: np.array=None,
                              add_custom_nelson_siegel=False, add_ns2f=False, add_ns3f=False, add_ns4f=False,
                              add_ns3f_ec=False, add_ns1f_ec=False,
                              add_simple_spline_3_factor=False, add_simple_spline_6_factor=False,
                              add_pw_nearest=False, add_pw_buckets=False, add_pw_linear=False,
                              add_pw_linear_ec=False,
                              pillars=None, pillars_ec=None, buckets=None, benchmark_pillar=5., benchmark_bucket=(4., 5.),
                              tau1=1 / 12, tau2=15, tau3=30):

        self._cds_maturities = cds_maturities
        self._z_maturities = z_maturities
        if cds_maturities is not None:
            self._maturities = np.concatenate((self._cds_maturities, self._z_maturities), axis=1)

        self._add_custom_nelson_siegel = add_custom_nelson_siegel
        self._add_ns2f = add_ns2f
        self._add_ns3f = add_ns3f
        self._add_ns4f = add_ns4f
        self._add_ns3f_ec = add_ns3f_ec
        self._add_ns1f_ec = add_ns1f_ec
        self._add_simple_spline_3_factor = add_simple_spline_3_factor
        self._add_simple_spline_6_factor = add_simple_spline_6_factor
        self._add_pw_nearest = add_pw_nearest
        self._add_pw_buckets = add_pw_buckets
        self._add_pw_linear = add_pw_linear
        self._ad_pw_linear_ec = add_pw_linear_ec
        self._pillars = pillars
        self._pillars_ec = pillars_ec
        self._buckets = buckets
        self._benchmark_pillar = benchmark_pillar
        self._benchmark_bucket = benchmark_bucket
        self._tau1 = tau1
        self._tau2 = tau2
        self._tau3 = tau3

        model_is_ns_type = True if self._add_custom_nelson_siegel or self._add_ns2f or self._add_ns3f or self._add_ns4f or self._add_ns3f_ec or self._add_ns1f_ec else False
        if self.Z is not None:
            self._Z = np.copy(self.Z)
            print('Design matrix is already specified')
        elif self._dfm:
            self._Z = None
            print('Dynamic Factor Loading model will be fitted')
        else:
            dmb = DesignMatrixBuilder(self._cds_maturities, self._z_maturities)
            dmb.specify_design_matrix(add_custom_nelson_siegel=False, add_ns2f=False, add_ns3f=False, add_ns4f=False,
                                      add_ns3f_ec=False, add_simple_spline_3_factor=self._add_simple_spline_3_factor,
                                      add_simple_spline_6_factor=self._add_simple_spline_6_factor,
                                      add_pw_nearest=self._add_pw_nearest, add_pw_buckets=self._add_pw_buckets,
                                      add_pw_linear=self._add_pw_linear, add_pw_linear_ec=self._ad_pw_linear_ec,
                                      pillars=self._pillars, pillars_ec=self._pillars_ec,
                                      buckets=self._buckets, benchmark_pillar=self._benchmark_pillar,
                                      benchmark_bucket=self._benchmark_bucket,
                                      tau1=self._tau1, tau2=self._tau2, tau3=self._tau3)

            Z_fixed = dmb.build_design_matrix()

            if not model_is_ns_type:
                self._Z = Z_fixed
            else:
                self._Zright = Z_fixed[:, :, 2:]
                self._Zdns = DesignMatrixBuilder(self._cds_maturities, self._z_maturities)
                self._Zdns.specify_design_matrix(add_custom_nelson_siegel=self._add_custom_nelson_siegel,
                                                 add_ns2f=self._add_ns2f, add_ns3f=self._add_ns3f,
                                                 add_ns4f=self._add_ns4f, add_ns3f_ec=self._add_ns3f_ec,
                                                 add_ns1f_ec=self._add_ns1f_ec)

    def specify_maturity_dependent_measurement_noise(self, variance_pillars: np.array=None,
                                                     variance_pillars_cds: np.array=None,
                                                     variance_pillars_z: np.array=None):
        self._variance_pillars = variance_pillars
        self._variance_pillars_cds = variance_pillars_cds
        self._variance_pillars_z = variance_pillars_z
        self._tvph = TVPObservationVarianceCurveBuilder(self._maturities, self._variance_pillars,
                                                        self._cds_maturities, self._z_maturities,
                                                        self._variance_pillars_cds, self._variance_pillars_z)
        self._flag_tvph = True

    def _set_model_params(self, untransformed_params, lmbdas, variance_curves, yx, Z, c, T, R, Q, H,
                          a1, P1, Wx, Ix, actual_H):
        self._untransformed_params = untransformed_params
        self._lmbdas = lmbdas
        self._variance_curves = variance_curves
        self._yx = yx
        self._Z = Z
        self._c = c
        self._T = T
        self._R = R
        self._Q = Q
        self._H = H
        self._a1 = a1
        self._P1 = P1
        self._n, self._p, self._m = self._Z.shape
        self._Wx = Wx
        self._Ix = Ix
        self._actual_H = actual_H

    def overwrite_mle(self, mle_optim_results: OptimizeResult, diffuse:bool=False, sutse:bool=False,
                      custom_tsp:bool=False, custom_sutse:bool=False, fixed_var:bool=False,
                      panel:bool=False, llt:bool=False, custom_dfm:bool=False, m_fixed:int=0, fixed_phi:float=1.,
                      p_top: int=0, p_bottom: int=0):
        self._mle = MaximumLikelihoodEstimation(np.copy(self.y), self._Z, self._Zdns, self._Zright,
                                                self.const_state, self._tvph, mle_inits=None, diffuse=diffuse,
                                                sutse=sutse, custom_tsp=custom_tsp, custom_sutse=custom_sutse,
                                                fixed_var_model=fixed_var, panel_model=panel, llt=llt,
                                                custom_dfm=custom_dfm,
                                                m_fe=m_fixed, fixed_phi=fixed_phi, p_top=p_top, p_bottom=p_bottom)
        self._mle.config_mle()
        self._mle._mle_optim_results = mle_optim_results
        self._set_model_params(*self._mle.gather_results())
        self._estimates = self._mle.get_untransformed_params()


    def fit(self, mle_inits: np.array=None, diffuse:bool=False, sutse:bool=False, custom_tsp:bool=False,
            custom_sutse:bool=False, fixed_var:bool=False, panel:bool=False, custom_dfm:bool=False,
            llt:bool=False, m_fixed:int=0, fixed_phi:float=1., p_top: int=0, p_bottom: int=0):
        self._mle = MaximumLikelihoodEstimation(np.copy(self.y), self._Z, self._Zdns, self._Zright,
                                                self.const_state, self._tvph, mle_inits=mle_inits, diffuse=diffuse,
                                                sutse=sutse, custom_tsp=custom_tsp, custom_sutse=custom_sutse,
                                                fixed_var_model=fixed_var, panel_model=panel, llt=llt,
                                                custom_dfm=custom_dfm,
                                                m_fe=m_fixed, fixed_phi=fixed_phi, p_top=p_top, p_bottom=p_bottom)
        self._mle.estimate()

        self._set_model_params(*self._mle.gather_results())
        self._estimates = self._mle.get_untransformed_params()

        try:
            self.run_filter()
            self._compute_standard_errors()
            self._FLAG_SUCCESS = True
        except:
            self._FLAG_SUCCESS = False
            pass

    def _compute_standard_errors(self):
        if self._mle is None:
            raise('Fit model first!!!')

        n = self._n - self._mle._burn_in
        k = self._estimates.shape[0]
        # eps = self._estimates * 1e-5
        eps = 1e-8 * (np.fabs(self._estimates) + 1e-8)
        eps = np.maximum(eps, 5e-6)


        actual_ll = self._LL[self._mle._burn_in:].flatten()

        scores = np.zeros((n, k), dtype=np.float64)
        for i in range(k):
            # print(f'progress={((i+1)/k)*100}%')
            delta = np.zeros((k,1))
            delta[i] += eps[i]

            params_plus_delta = self._estimates + delta
            params_minus_delta = self._estimates - delta

            kwargs_ll_plus = self._mle._build_kwargs_kf(self._mle.from_untransformed_params_to_transformed_params(params_plus_delta))[0]
            kwargs_ll_minus = self._mle._build_kwargs_kf(self._mle.from_untransformed_params_to_transformed_params(params_minus_delta))[0]

            plus_ll = self._mle.loglike(kwargs_ll=kwargs_ll_plus, sum_loglike=False).flatten()
            minus_ll = self._mle.loglike(kwargs_ll=kwargs_ll_minus, sum_loglike=False).flatten()

            counter_plus_ll = 0 if np.isinf(np.abs(plus_ll)).sum() > 0 else 1
            counter_minus_ll = 0 if np.isinf(np.abs(minus_ll)).sum() > 0 else 1
            counter_total = counter_plus_ll + counter_minus_ll
            h = np.inf if counter_total == 0 else counter_total
            ll_up = plus_ll if counter_plus_ll == 1 else actual_ll
            ll_down = minus_ll if counter_minus_ll == 1 else actual_ll

            scores[:, i] = (ll_up - ll_down) / (h * eps[i])

        opg = (scores.T @ scores)
        self._opg = (opg + opg.T) / 2  # ensure symmetry
        self._standard_errors = np.sqrt(np.diag(np.linalg.pinv(self._opg))).reshape(k,1)


    def run_filter(self):
        if self._mle is None:
            raise('Fit model first!!!')
        a, P, a_t, P_t, LL = self._mle._filter(self._yx, self._Z, self._c, self._T, self._R, self._Q, self._H,
                                               self._a1, self._P1, self._n, self._m, self._Wx, self._Ix)

        self._a = a
        self._P = P
        self._a_t = a_t
        self._P_t = P_t
        self._LL = LL

        n, p, m = self._Z.shape
        v = np.zeros((n,p,1)) * np.nan
        v_t = np.zeros((n, p, 1)) * np.nan
        for t in range(n):
            v[t] = self.y[t] - self._Z[t] @ self._a[t]
            v_t[t] = self.y[t] - self._Z[t] @ self._a_t[t]

        self._v = v
        self._v_t = v_t


    def predict(self, cds_maturities: np.array, z_maturities: np.array, state_type='forecast'):
        if self._mle is None:
            raise('Specify model and/or fit model first!!!')

        dmb = DesignMatrixBuilder(cds_maturities, z_maturities)
        dmb.specify_design_matrix(add_custom_nelson_siegel=self._add_custom_nelson_siegel,
                                  add_ns2f=self._add_ns2f, add_ns3f=self._add_ns3f, add_ns4f=self._add_ns4f,
                                  add_ns3f_ec=self._add_ns3f_ec, add_ns1f_ec=self._add_ns1f_ec,
                                  add_simple_spline_3_factor=self._add_simple_spline_3_factor,
                                  add_simple_spline_6_factor=self._add_simple_spline_6_factor,
                                  add_pw_nearest=self._add_pw_nearest,
                                  add_pw_buckets=self._add_pw_buckets,  add_pw_linear=self._add_pw_linear,
                                  add_pw_linear_ec=self._ad_pw_linear_ec,
                                      pillars=self._pillars, pillars_ec=self._pillars_ec,
                                  buckets=self._buckets,
                                  benchmark_pillar=self._benchmark_pillar, benchmark_bucket=self._benchmark_bucket,
                                  lmbdas=self._lmbdas,
                                  tau1=self._tau1, tau2=self._tau2, tau3=self._tau3)
        Z = dmb.build_design_matrix()
        n, p, m = Z.shape
        p_cds = cds_maturities.shape[1]
        y_hat = np.zeros((n,p,1))
        a = self._a if state_type == 'forecast' else self._a_t
        for t in range(n):
            y_hat[t] = Z[t] @ a[t]

        if self._flag_tvph:
            tvph = TVPObservationVarianceCurveBuilder(None, None,
                                                        cds_maturities, z_maturities,
                                                        self._variance_pillars_cds, self._variance_pillars_z)
            variances = np.concatenate((self._variance_curves[0][:, 1], self._variance_curves[1][:, 1]), axis=0)
            variances = variances.reshape(len(variances),1)
            H = tvph.build_tvp_H(variances=variances)
            return Z[:, :p_cds], Z[:, p_cds:], y_hat[:, :p_cds], y_hat[:, p_cds:], H[:, :p_cds, :p_cds], H[:, p_cds:, p_cds:]
        else:
            return Z[:, :p_cds], Z[:, p_cds:], y_hat[:, :p_cds], y_hat[:, p_cds:], self._H, self._H


    def forecast(self, y: np.array, cds_maturities: np.array=None, z_maturities: np.array=None):
        n, p, _ = y.shape
        dmb = DesignMatrixBuilder(cds_maturities, z_maturities)
        dmb.specify_design_matrix(add_custom_nelson_siegel=self._add_custom_nelson_siegel,
                                  add_ns2f=self._add_ns2f, add_ns3f=self._add_ns3f, add_ns4f=self._add_ns4f,
                                  add_ns3f_ec=self._add_ns3f_ec, add_ns1f_ec=self._add_ns1f_ec,
                                  add_simple_spline_3_factor=self._add_simple_spline_3_factor,
                                  add_simple_spline_6_factor=self._add_simple_spline_6_factor,
                                  add_pw_nearest=self._add_pw_nearest,
                                  add_pw_buckets=self._add_pw_buckets,  add_pw_linear=self._add_pw_linear, add_pw_linear_ec=self._ad_pw_linear_ec,
                                      pillars=self._pillars, pillars_ec=self._pillars_ec, buckets=self._buckets,
                                  benchmark_pillar=self._benchmark_pillar, benchmark_bucket=self._benchmark_bucket,
                                  lmbdas=self._lmbdas,
                                  tau1=self._tau1, tau2=self._tau2, tau3=self._tau3)

        Z = dmb.build_design_matrix()
        yx, Ix, Wx = self._mle.prepare_fixed_input_kf(y)
        if self._flag_tvph:
            tvph = TVPObservationVarianceCurveBuilder(None, None,
                                                        cds_maturities, z_maturities,
                                                        self._variance_pillars_cds, self._variance_pillars_z)
            variances = np.concatenate((self._variance_curves[0][:, 1], self._variance_curves[1][:, 1]), axis=0)
            variances = variances.reshape(len(variances),1)
            H = tvph.build_tvp_H(variances=variances)
            H[np.isnan(H)] = 0.
        else:
            H = np.kron(np.ones((n,1)), self._actual_H).reshape(n,p,p)

        a, P, a_t, P_t, LL = self._mle._filter(yx, Z, self._c, self._T, self._R, self._Q, H, self._a1, self._P1, n, self._m, Wx, Ix)

        v = np.zeros((n, p, 1)) * np.nan
        v_t = np.zeros((n, p, 1)) * np.nan
        for t in range(n):
            v[t] = y[t] - Z[t] @ a[t]
            v_t[t] = y[t] - Z[t] @ a_t[t]

        return a, P, a_t, P_t, LL, v, v_t


    def compute_newey_west_state_covariances(self, lag:int=None, burn_in:int=0):
        h = np.int(self._n**.4) if lag is None else lag
        St = np.zeros((self._n, self._m, self._m))
        Omega0 = np.zeros((self._n, self._m, self._m))
        Omegaj = np.zeros((h+1, self._m, self._m))
        v = self._v.copy()
        v[np.isnan(v)] = 0.
        for l in range(1, h):
            tmp = np.zeros((self._n, self._m, self._m))
            for t in range(l+1+burn_in, self._n):
                tmp[t] = self._Z[t].T @ v[t] @ v[t-l].T @ self._Z[t-l]
            Omegaj[l] = tmp.sum(axis=0)

        Omega = np.zeros((self._m, self._m))
        for l in range(1, h):
            Omega += (1 - l/(h+1)) * (Omegaj[l] + Omegaj[l].T)

        Omega /= (self._n - burn_in -1)

        self._Pnw = np.zeros((self._n, self._m, self._m))
        for t in range(self._n):
            self._Pnw[t] = self._P[t] + np.linalg.inv(Omega)

        return self._Pnw














