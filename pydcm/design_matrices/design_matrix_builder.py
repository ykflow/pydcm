import numpy as np
from design_matrices.piecewise_constant_nearest_neighbor import PieceWiseConstantNearestNeighborDesignMatrix
from design_matrices.piecewise_constant_bucketted import PieceWiseConstantBuckettedDesignMatrix
from design_matrices.piecewise_linear import PieceWiseLinearDesignMatrix
from design_matrices.piecewise_linear_effect_coded import PieceWiseLinearEffectCodedKnotsDesignMatrix
from design_matrices.simple_spline_3_factor import SimpleSpline3FDesignMatrix
from design_matrices.simple_spline_6_factor import SimpleSpline6FDesignMatrix
from design_matrices.nelson_siegel_2_factor import NelsonSiegel2FDesignMatrix
from design_matrices.nelson_siegel_3_factor import NelsonSiegel3FDesignMatrix
from design_matrices.nelson_siegel_4_factor import NelsonSiegel4FDesignMatrix
from design_matrices.nelson_siegel_3_factor_effect_coded import NelsonSiegel3FEffectCodedSlope
from design_matrices.nelson_siegel_1_factor_effect_coded import NelsonSiegel1FEffectCodedSlope
from design_matrices.custom_nelson_siegel import CustomNelsonSiegelDesignMatrix


class DesignMatrixBuilder:
    def __init__(self, cds_maturities: np.array, z_maturities: np.array):
        self.cds_maturities = cds_maturities
        self.z_maturities = z_maturities

    def specify_design_matrix(self, add_custom_nelson_siegel=False, add_ns2f=False, add_ns3f=False, add_ns4f=False,
                              add_ns3f_ec=False, add_ns1f_ec=False,
                              add_simple_spline_3_factor=False, add_simple_spline_6_factor=False,
                              add_pw_nearest=False, add_pw_buckets=False, add_pw_linear=False,
                              add_pw_linear_ec=False,
                              pillars=None, pillars_ec=None, buckets=None, benchmark_pillar=5., benchmark_bucket=(4., 5.),
                              lmbdas=np.array([None]*3), tau1=1/12, tau2=15, tau3=30):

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
        self._lmbdas = lmbdas
        self._tau1 = tau1
        self._tau2 = tau2
        self._tau3 = tau3

        self._model_is_ns_type = True if self._add_custom_nelson_siegel or self._add_ns2f or self._add_ns3f or self._add_ns4f or self._add_ns3f_ec or self._add_ns1f_ec else False
        self._accept_params = False if self._model_is_ns_type else True

    def overwrite_maturities(self, overwrite_cds_maturities: np.array, overwrite_z_maturities: np.array):
        self.cds_maturities = overwrite_cds_maturities
        self.z_maturities = overwrite_z_maturities

    def build_design_matrix(self, overwrite_cds_maturities: np.array=None, overwrite_z_maturities: np.array=None):
        maturities_cds = self.cds_maturities if overwrite_cds_maturities is None else overwrite_cds_maturities
        maturities_z = self.z_maturities if overwrite_z_maturities is None else overwrite_z_maturities
        maturities_all = np.concatenate((maturities_cds, maturities_z), axis=1)
        n_cds, p_cds = maturities_cds.shape
        n_z, p_z = maturities_z.shape
        n, p = maturities_all.shape

        print(f'BUILDING DESIGN MATRIX Z WITH DIMENSIONS ({n} x {p} x {1})...')
        unit = np.ones((n,p,1), dtype=np.float64)
        basis = np.concatenate((np.ones((n,p_cds,1), dtype=np.float64), -np.ones((n,p_z,1), dtype=np.float64)), axis=1)
        Z = np.concatenate((unit, basis), axis=2)
        print('ADDED UNIT VECTOR AND EFFECT-CODED BASIS VECTOR')

        if self._add_custom_nelson_siegel:
            builder = CustomNelsonSiegelDesignMatrix(self._lmbdas, maturities_cds, maturities_z)
            # TODO: DONT FORGET BOTTOM LINE
            # Z = np.concatenate((Z, builder.make_design_matrix()), axis=2)
            Z = builder.make_design_matrix()
            print('BUILD CUSTOM NELSON-SIEGEL REGRESSORS')
            self._accept_params = builder.accept_lmbdas()

        if self._add_ns2f:
            builder = NelsonSiegel2FDesignMatrix(self._lmbdas, maturities_cds, maturities_z)
            Z = np.concatenate((Z, builder.make_design_matrix()), axis=2)
            print('BUILD NS2F')
            self._accept_params = builder.accept_lmbdas()

        if self._add_ns3f:
            builder = NelsonSiegel3FDesignMatrix(self._lmbdas, maturities_cds, maturities_z)
            Z = np.concatenate((Z, builder.make_design_matrix()), axis=2)
            print('BUILD NS3F')
            self._accept_params = builder.accept_lmbdas()

        if self._add_ns4f:
            builder = NelsonSiegel4FDesignMatrix(self._lmbdas, maturities_cds, maturities_z)
            Z = np.concatenate((Z, builder.make_design_matrix()), axis=2)
            print('BUILD NS4F')
            self._accept_params = builder.accept_lmbdas()

        if self._add_ns3f_ec:
            builder = NelsonSiegel3FEffectCodedSlope(self._lmbdas, maturities_cds, maturities_z)
            Z = np.concatenate((Z, builder.make_design_matrix()), axis=2)
            print('BUILD NS3F-EC')
            self._accept_params = builder.accept_lmbdas()

        if self._add_ns1f_ec:
            builder = NelsonSiegel1FEffectCodedSlope(self._lmbdas, maturities_cds, maturities_z)
            Z = np.concatenate((Z, builder.make_design_matrix()), axis=2)
            print('BUILD NS1F-EC')
            self._accept_params = builder.accept_lmbdas()

        if self._add_simple_spline_3_factor:
            builder = SimpleSpline3FDesignMatrix(tau1=self._tau1, tau2=self._tau2, tau3=self._tau3, maturity_matrix=maturities_all)
            Z = np.concatenate((Z, builder.make_design_matrix()), axis=2)
            print('BUILD Simple Spline 3F')

        if self._add_simple_spline_6_factor:
            builder = SimpleSpline6FDesignMatrix(tau1=self._tau1, tau2=self._tau2, tau3=self._tau3,  cds_maturity_matrix=maturities_cds, z_maturity_matrix=maturities_z)
            Z = np.concatenate((Z, builder.make_design_matrix()), axis=2)
            print('BUILD Simple Spline 6F')

        if self._add_pw_nearest:
            print(f'BUILDING PIECEWISE NEAREST NEIGHBOR PILLARS WITH EFFECT-CODED PILLAR {self._benchmark_pillar}...')
            builder = PieceWiseConstantNearestNeighborDesignMatrix(pillars=self._pillars,
                                                                   maturity_matrix=maturities_all,
                                                                   benchmark=self._benchmark_pillar)
            Z = np.concatenate((Z, builder.make_design_matrix()), axis=2)
            print(f'ADDED PIECEWISE NEAREST NEIGHBOR PILLARS WITH EFFECT-CODED PILLAR {self._benchmark_pillar}')
        if self._add_pw_buckets:
            print(f'BUILDING PIECEWISE BUCKETTED PILLARS WITH EFFECT-CODED PILLAR {self._benchmark_bucket}...')
            builder = PieceWiseConstantBuckettedDesignMatrix(maturity_buckets=self._buckets,
                                                             maturity_matrix=maturities_all,
                                                             benchmark=self._benchmark_bucket)
            Z = np.concatenate((Z, builder.make_design_matrix()), axis=2)
            print(f'ADDED PIECEWISE BUCKETTED PILLARS WITH EFFECT-CODED PILLAR {self._benchmark_pillar}')
        if self._add_pw_linear:
            print(f'BUILDING PIECEWISE LINEAR PILLARS WITH EFFECT-CODED PILLAR {self._benchmark_pillar}...')
            builder = PieceWiseLinearDesignMatrix(pillars=self._pillars, maturity_matrix=maturities_all,
                                                  benchmark=self._benchmark_pillar)
            Z = np.concatenate((Z, builder.make_design_matrix()), axis=2)
            print(f'ADDED PIECEWISE LINEAR PILLARS WITH EFFECT-CODED PILLAR {self._benchmark_pillar}')

        if self._ad_pw_linear_ec:
            print(f'BUILDING PIECEWISE LINEAR PILLARS WITH ALL KNOTS EFFECT-CODED...')
            builder = PieceWiseLinearEffectCodedKnotsDesignMatrix(self._pillars_ec, maturities_cds, maturities_z)
            Z = np.concatenate((Z, builder.make_design_matrix()), axis=2)
            print(f'ADDED PIECEWISE LINEAR PILLARS WITH ALL KNOTS EFFECT-CODED ')

        Z[np.isnan(Z)] = 0.  ## SET ALL ROW WITH NANS TO ZERO
        # Z[Z.sum(axis=2) == 0.] = 0.
        print(f'BUILDING COMPLETED OF Z WITH DIMENSIONS {Z.shape}...')
        return Z






