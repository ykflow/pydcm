import numpy as np
import pandas as pd
from monte_carlo.config_monte_carlo_expirement import ConfigMonteCarloExperiment
from monte_carlo.single_monte_carlo_experiment import SingleMonteCarloExperiment
from joblib import Parallel, delayed


class MonteCarloExperiments:
    def __init__(self, sticky_bonds: bool=False, range_nobs_zv: list=None, M: int=100):
        self.sticky_bonds = sticky_bonds
        self.range_nobs_zv = range_nobs_zv
        self.M = M
        self.configurator = ConfigMonteCarloExperiment(self.sticky_bonds, self.range_nobs_zv)
        self.experiment_labels = ['ME', 'RMSE', 'TARGETS', 'VARIANCE_CURVES']

    def _process_experiment_results(self):
        self._mc_results_summary = dict()
        n_results = len(self.experiment_labels)

        for j in range(n_results):
            key = self.experiment_labels[j]
            if key in ['ME', 'RMSE']:
                results = pd.DataFrame()
                for i in range(self.M):
                    results = pd.concat([results, self._mc_results[i][key]], axis=0, ignore_index=False)
                self._mc_results_summary[key] = results.groupby(by=results.index).mean()

            elif key == 'TARGETS':
                target_labels = self.configurator._target_labels
                n_targets = len(target_labels)
                list_target_df = [pd.DataFrame()] * n_targets
                for i in range(self.M):
                    for k in range(n_targets):
                        target_label = target_labels[k]
                        list_target_df[k] = pd.concat([list_target_df[k], self._mc_results[i][key][[target_label]]], axis=1, ignore_index=False)

                for k in range(n_targets):
                    target_label = target_labels[k]
                    df_target = list_target_df[k]
                    df_dist_target = pd.DataFrame(index=df_target.index)
                    df_dist_target['2.5%'] = df_target.quantile(0.025, axis=1)
                    df_dist_target['50%'] = df_target.quantile(0.5, axis=1)
                    df_dist_target['97.5%'] = df_target.quantile(0.975, axis=1)
                    self._mc_results_summary[target_label] = df_dist_target

            elif key == 'VARIANCE_CURVES':
                curve_names = ['CDS', "Z"]
                n_names = len(['CDS', "Z"])
                list_curves_df = [pd.DataFrame()] * n_names
                for i in range(self.M):
                    for k in range(n_names):
                        curve_name = curve_names[k]
                        curve = pd.DataFrame(self._mc_results[i][key][k], columns=['Pillars', curve_name])
                        curve.set_index('Pillars', inplace=True)
                        list_curves_df[k] = pd.concat([list_curves_df[k], curve], axis=1, ignore_index=False)

                for k in range(n_names):
                    curve_name = curve_names[k]
                    df_curves = list_curves_df[k]
                    df_dist_curve = pd.DataFrame(index=df_curves.index)
                    df_dist_curve['2.5%'] = df_curves.quantile(0.025, axis=1)
                    df_dist_curve['50%'] = df_curves.quantile(0.5, axis=1)
                    df_dist_curve['97.5%'] = df_curves.quantile(0.975, axis=1)
                    self._mc_results_summary[curve_name] = df_dist_curve

    def perform_experiments(self, n_jobs: int=-3):
        self._n_jobs = n_jobs
        experiments = []
        for i in range(self.M):
            experiments.append(SingleMonteCarloExperiment(self.configurator))

        # x = experiments[0]._perform()
        self._mc_results = Parallel(n_jobs=n_jobs, verbose=3)(delayed(lambda x: x._perform())(experiment) for experiment in experiments)
        self._process_experiment_results()
