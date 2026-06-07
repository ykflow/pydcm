import numpy as np
import pandas as pd

from monte_carlo.config_monte_carlo_expirement import ConfigMonteCarloExperiment
from models.dynamic_curve_models import DynamicCurveModels


class SingleMonteCarloExperiment:
    def __init__(self, experiment_configurator: ConfigMonteCarloExperiment):
        self.experiment_configurator = experiment_configurator

        self._results_labels = ['ME', 'RMSE', 'TARGETS', 'VARIANCE_CURVES']

    def _experiment(self):
        self.experiment_configurator.simulate()
        self.experiment_configurator.compute_targets()
        targets = self.experiment_configurator._targets
        y = self.experiment_configurator._y.copy()
        n, p, _ = y.shape
        cds_ttm = self.experiment_configurator._cds_ttm.copy()
        zv_ttm = self.experiment_configurator._zv_ttm.copy()
        cds_ttm = cds_ttm.reshape(cds_ttm.shape[:2])
        zv_ttm = zv_ttm.reshape(zv_ttm.shape[:2])
        target_tenors = self.experiment_configurator._target_tenors
        target_tenors = target_tenors.reshape(len(target_tenors), 1)
        target_ttm = np.ones((n, 1)) * target_tenors.T
        variance_pillars = self.experiment_configurator._variance_pillars
        index = self.experiment_configurator._nobs_per_cross_section
        target_labels = self.experiment_configurator._target_labels

        model = DynamicCurveModels(y)
        model.specify_design_matrix(cds_ttm, zv_ttm, nelson_siegel=True, idio_decay=True)
        model.specify_maturity_dependent_measurement_noise(variance_pillars_cds=variance_pillars, variance_pillars_z=variance_pillars)
        model.fit()
        model.run_filter()
        _, _, y_hat_cds, y_hat_zv, _, _ = model.predict(target_ttm, target_ttm)
        basis_hat = y_hat_cds - y_hat_zv
        factors = model._a_t[:, :2].reshape(n,2)
        targets_hat = np.concatenate((factors, basis_hat.reshape(target_ttm.shape)), axis=1)
        error = pd.DataFrame(targets_hat - targets, index=index, columns=target_labels)
        me_by_index = error.groupby(by=error.index).mean()
        rmse_by_index = np.sqrt(np.square(error).groupby(by=error.index).mean())

        results_dict = dict()
        results_dict['ME'] = me_by_index
        results_dict['RMSE'] = rmse_by_index
        results_dict['TARGETS'] = pd.DataFrame(targets_hat, index=index, columns=target_labels)
        results_dict['VARIANCE_CURVES'] = model._variance_curves
        return results_dict

    def _perform(self):
        try:
            results = self._experiment()
            return results
        except:
            return []




